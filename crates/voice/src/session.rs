//! Host-side manager for the warm-resident `Chime --voice-worker` subprocess and per-hold
//! dictation sessions.
//!
//! All audio intake from `AVAudioEngine` is non-blocking (bounded channel); worker IPC and process
//! reaping happen strictly on a dedicated background thread so the IMK main thread and realtime
//! audio callback never block on I/O.

use std::{
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

use serde::Serialize;

use crate::{
    VoiceError, VoiceOutputStyle,
    mel::{SAMPLE_RATE, compute_level},
    protocol::{
        HostMsg, VoiceDebugTrace, WorkerMsg, read_worker_msg, write_json_frame, write_pcm_frame,
    },
};

/// Lifecycle state of a dictation session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceState {
    /// No active dictation.
    Idle,
    /// Microphone audio is being streamed to `--voice-worker`.
    Recording,
    /// Hotkey released; waiting for final punctuated transcript.
    Finishing,
    /// Final transcript ready to commit.
    Done,
    /// Session cancelled by `Esc`, focus loss, or secure input.
    Cancelled,
}

/// UI-facing snapshot serialized across FFI to Swift.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct VoiceSnapshot {
    /// Current lifecycle phase.
    pub state: VoiceState,
    /// Latest live preview or final text.
    pub text: String,
    /// Normalized microphone loudness (`0.0..=1.0`).
    pub level: f32,
    /// Elapsed recorded duration in milliseconds.
    pub elapsed_ms: u64,
    /// Whether the worker is actively decoding.
    pub busy: bool,
    /// Most recent error message, if any.
    pub error: Option<String>,
    /// True if `max_record_secs` automatically ended capture.
    pub limit_reached: bool,
    /// Finalized rolling segments ready for immediate permanent commit (drained once per poll).
    pub commit_chunks: Vec<String>,
    /// True when the model indicates `text` replaces the immediately preceding voice utterance in
    /// place (including pure-voice deletion when `text` is empty).
    pub replace_prev: bool,
    /// True when the model indicates the utterance was aborted (`[NOOP]`): insert nothing and
    /// leave the preceding committed text intact.
    pub noop: bool,
    /// True when the active voice model natively supports `mode: written` or `mode: deliver`
    /// prosodic rewriting (so host-side heuristic filler rules are bypassed).
    pub native_written: bool,
    /// Structured per-utterance flight-recorder telemetry populated on `Done`.
    pub debug: Option<VoiceDebugTrace>,
}

impl Default for VoiceSnapshot {
    fn default() -> Self {
        Self {
            state: VoiceState::Idle,
            text: String::new(),
            level: 0.0,
            elapsed_ms: 0,
            busy: false,
            error: None,
            limit_reached: false,
            commit_chunks: Vec::new(),
            replace_prev: false,
            noop: false,
            native_written: false,
            debug: None,
        }
    }
}

/// Parameters for starting a single hold-to-talk dictation session.
#[derive(Debug, Clone)]
pub struct StartSessionRequest {
    /// Path to `Chime.app/Contents/MacOS/Chime` (invoked with `--voice-worker`).
    pub executable_path: PathBuf,
    /// Directory containing the verified offline MLX voice pack.
    pub model_dir: PathBuf,
    /// Optional read-only context / personal entity bias prompt.
    pub system_prompt: String,
    /// Optional immediately preceding voice commit eligible for pure-voice `[REPLACE]` repair.
    pub prev_commit: String,
    /// Enable streaming live preview while speaking.
    pub live_preview: bool,
    /// Maximum utterance duration in seconds.
    pub max_record_secs: u64,
    /// Post-processing style (`raw`, `light_clean`, `written_polish`).
    pub output_style: VoiceOutputStyle,
}

enum OutboundCmd {
    Start {
        req: StartSessionRequest,
        session_id: u64,
    },
    Pcm {
        session_id: u64,
        samples: Vec<f32>,
    },
    Flush {
        session_id: u64,
    },
    Cancel {
        session_id: u64,
    },
    ShutdownWorker,
}

#[derive(Debug)]
struct SharedState {
    session_id: u64,
    snapshot: VoiceSnapshot,
    samples_accepted: usize,
    sample_limit: usize,
    /// Guarantees `Flush` delivery even if the bounded PCM channel was temporarily full when
    /// `stop()` or `max_record_secs` triggered.
    pending_flush_sid: u64,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Thread-safe coordinator managing one warm `--voice-worker` subprocess and active dictation
/// state.
#[derive(Debug)]
pub struct VoiceCoordinator {
    tx: mpsc::SyncSender<OutboundCmd>,
    shared: Arc<Mutex<SharedState>>,
}

impl Default for VoiceCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceCoordinator {
    /// Spawns the lightweight host I/O supervisor thread (does NOT spawn `--voice-worker` until
    /// the user actually begins a dictation).
    #[must_use]
    pub fn new() -> Self {
        let (tx, rx) = mpsc::sync_channel::<OutboundCmd>(256);
        let shared = Arc::new(Mutex::new(SharedState {
            session_id: 0,
            snapshot: VoiceSnapshot::default(),
            samples_accepted: 0,
            sample_limit: SAMPLE_RATE * 600,
            pending_flush_sid: 0,
        }));
        let bg_shared = Arc::clone(&shared);
        let _ = thread::Builder::new()
            .name("chime-voice-host".into())
            .spawn(move || supervisor_loop(&rx, &bg_shared));
        Self { tx, shared }
    }

    /// Starts a new hold-to-talk dictation session (cancelling any prior unfinished session).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::InvalidPack`] if required model files are missing on disk.
    pub fn start_session(&self, req: StartSessionRequest) -> Result<(), VoiceError> {
        for required in [
            "model.safetensors",
            "voice_config.json",
            "vocab.json",
            "merges.txt",
        ] {
            if !req.model_dir.join(required).is_file() {
                return Err(VoiceError::InvalidPack(format!(
                    "本地语音模型缺少 {required}，请在「偏好设置 → 语音输入」重新下载"
                )));
            }
        }
        if !req.executable_path.is_file() {
            return Err(VoiceError::InvalidPack(format!(
                "找不到语音推理程序：{}",
                req.executable_path.display()
            )));
        }

        let max_secs = req.max_record_secs.clamp(10, 1800);
        let sid = {
            let mut g = lock(&self.shared);
            g.session_id = g.session_id.wrapping_add(1).max(1);
            g.samples_accepted = 0;
            g.sample_limit = usize::try_from(max_secs).unwrap_or(600) * SAMPLE_RATE;
            g.pending_flush_sid = 0;
            g.snapshot = VoiceSnapshot {
                state: VoiceState::Recording,
                text: String::new(),
                level: 0.0,
                elapsed_ms: 0,
                busy: true,
                error: None,
                limit_reached: false,
                commit_chunks: Vec::new(),
                replace_prev: false,
                noop: false,
                native_written: false,
                debug: None,
            };
            g.session_id
        };

        let _ = self.tx.try_send(OutboundCmd::Start {
            req,
            session_id: sid,
        });
        Ok(())
    }

    /// Non-blocking PCM intake called from `AVAudioEngine`'s realtime tap thread.
    pub fn push_pcm(&self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let (sid, take, hit_limit) = {
            let mut g = lock(&self.shared);
            if g.snapshot.state != VoiceState::Recording {
                return;
            }
            let room = g.sample_limit.saturating_sub(g.samples_accepted);
            let take = room.min(samples.len());
            g.samples_accepted += take;
            g.snapshot.level = compute_level(&samples[..take]);
            g.snapshot.elapsed_ms =
                (g.samples_accepted as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
            let hit_limit = g.samples_accepted >= g.sample_limit;
            if hit_limit {
                g.snapshot.limit_reached = true;
                g.snapshot.state = VoiceState::Finishing;
                g.snapshot.busy = true;
                g.snapshot.level = 0.0;
                g.pending_flush_sid = g.session_id;
            }
            (g.session_id, take, hit_limit)
        };

        if take > 0 {
            let _ = self.tx.try_send(OutboundCmd::Pcm {
                session_id: sid,
                samples: samples[..take].to_vec(),
            });
        }
        if hit_limit {
            let _ = self.tx.try_send(OutboundCmd::Flush { session_id: sid });
        }
    }

    /// Stops recording and requests the final punctuated transcript.
    pub fn stop(&self) {
        let sid = {
            let mut g = lock(&self.shared);
            if g.snapshot.state != VoiceState::Recording {
                return;
            }
            g.snapshot.state = VoiceState::Finishing;
            g.snapshot.busy = true;
            g.snapshot.level = 0.0;
            g.pending_flush_sid = g.session_id;
            g.session_id
        };
        let _ = self.tx.try_send(OutboundCmd::Flush { session_id: sid });
    }

    /// Cancels the active dictation and discards uncommitted text.
    pub fn cancel(&self) {
        let sid = {
            let mut g = lock(&self.shared);
            if matches!(g.snapshot.state, VoiceState::Idle | VoiceState::Cancelled) {
                return;
            }
            g.snapshot.state = VoiceState::Cancelled;
            g.snapshot.text.clear();
            g.snapshot.busy = false;
            g.snapshot.level = 0.0;
            g.session_id
        };
        let _ = self.tx.try_send(OutboundCmd::Cancel { session_id: sid });
    }

    /// Resets session snapshot back to `Idle` after commit without killing the warm worker.
    pub fn end(&self) {
        let mut g = lock(&self.shared);
        g.snapshot = VoiceSnapshot::default();
    }

    /// Terminates the warm `--voice-worker` subprocess immediately (called when the user disables
    /// voice input or deletes the local model pack so 100% of unified memory is reclaimed).
    pub fn shutdown_worker(&self) {
        self.cancel();
        let _ = self.tx.try_send(OutboundCmd::ShutdownWorker);
    }

    /// Returns the latest UI snapshot without draining pending `commit_chunks`.
    #[must_use]
    pub fn snapshot(&self) -> VoiceSnapshot {
        lock(&self.shared).snapshot.clone()
    }

    /// Returns the latest UI snapshot and atomically drains any newly finalized rolling
    /// `commit_chunks` so each committed paragraph is inserted into the host app exactly once.
    #[must_use]
    pub fn take_snapshot(&self) -> VoiceSnapshot {
        let mut g = lock(&self.shared);
        let mut snap = g.snapshot.clone();
        snap.commit_chunks = std::mem::take(&mut g.snapshot.commit_chunks);
        snap
    }
}

impl Drop for VoiceCoordinator {
    fn drop(&mut self) {
        let _ = self.tx.try_send(OutboundCmd::ShutdownWorker);
    }
}

struct LiveWorker {
    child: Child,
    stdin: ChildStdin,
    dead: Arc<AtomicBool>,
}

impl LiveWorker {
    fn spawn(executable: &PathBuf, shared: Arc<Mutex<SharedState>>) -> Result<Self, VoiceError> {
        let mut child = Command::new(executable)
            .arg("--voice-worker")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| VoiceError::Protocol("missing worker stdin".into()))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| VoiceError::Protocol("missing worker stdout".into()))?;

        let dead = Arc::new(AtomicBool::new(false));
        let dead_flag = Arc::clone(&dead);
        // Apply worker replies directly into `SharedState` as soon as the JSON frame arrives on
        // stdout (0 ms latency instead of waiting on `supervisor_loop`'s 25 ms `recv_timeout`).
        let _ = thread::Builder::new()
            .name("chime-voice-stdout".into())
            .spawn(move || {
                loop {
                    if let Ok(Some(msg)) = read_worker_msg(&mut stdout) {
                        apply_worker_msg(msg, &shared);
                    } else {
                        dead_flag.store(true, Ordering::Release);
                        let mut g = lock(&shared);
                        if matches!(
                            g.snapshot.state,
                            VoiceState::Recording | VoiceState::Finishing
                        ) {
                            g.snapshot.error = Some("语音推理进程已退出，请重试".into());
                            g.snapshot.state = VoiceState::Done;
                            g.snapshot.busy = false;
                            g.snapshot.level = 0.0;
                        }
                        break;
                    }
                }
            });

        Ok(Self { child, stdin, dead })
    }

    fn is_alive(&mut self) -> bool {
        !self.dead.load(Ordering::Acquire) && matches!(self.child.try_wait(), Ok(None))
    }

    fn shutdown(mut self) {
        let _ = write_json_frame(&mut self.stdin, &HostMsg::Shutdown);
        drop(self.stdin);
        for _ in 0..10 {
            if !matches!(self.child.try_wait(), Ok(None)) {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn apply_worker_msg(msg: WorkerMsg, shared: &Mutex<SharedState>) {
    match msg {
        WorkerMsg::Ready { native_written } => {
            let mut g = lock(shared);
            if g.snapshot.state == VoiceState::Recording {
                g.snapshot.busy = false;
                g.snapshot.native_written = native_written;
            }
        }
        WorkerMsg::Partial { text, replace_prev } => {
            let mut g = lock(shared);
            if g.snapshot.state == VoiceState::Recording {
                g.snapshot.text = text;
                g.snapshot.replace_prev = replace_prev;
            }
        }
        WorkerMsg::CommitSegment { text } => {
            let mut g = lock(shared);
            if matches!(
                g.snapshot.state,
                VoiceState::Recording | VoiceState::Finishing
            ) {
                if !text.is_empty() {
                    g.snapshot.commit_chunks.push(text);
                }
                g.snapshot.text.clear();
                g.snapshot.replace_prev = false;
            }
        }
        WorkerMsg::Final {
            text,
            replace_prev,
            noop,
            debug,
        } => {
            let mut g = lock(shared);
            if matches!(
                g.snapshot.state,
                VoiceState::Recording | VoiceState::Finishing
            ) {
                g.snapshot.text = text;
                g.snapshot.replace_prev = replace_prev;
                g.snapshot.noop = noop;
                g.snapshot.debug = debug;
                g.snapshot.state = VoiceState::Done;
                g.snapshot.busy = false;
                g.snapshot.level = 0.0;
            }
        }
        WorkerMsg::Error { message } => {
            let mut g = lock(shared);
            if matches!(
                g.snapshot.state,
                VoiceState::Recording | VoiceState::Finishing
            ) {
                g.snapshot.error = Some(message);
                g.snapshot.state = VoiceState::Done;
                g.snapshot.busy = false;
                g.snapshot.level = 0.0;
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn supervisor_loop(rx: &mpsc::Receiver<OutboundCmd>, shared: &Arc<Mutex<SharedState>>) {
    let mut worker: Option<LiveWorker> = None;
    let mut active_sid: u64 = 0;

    loop {
        if worker
            .as_ref()
            .is_some_and(|w| w.dead.load(Ordering::Acquire))
            && let Some(dead) = worker.take()
        {
            dead.shutdown();
        }

        let cmd = match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(c) => c,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Guaranteed delivery for `Flush` if `try_send` raced with a full PCM queue!
                let pending_flush = {
                    let mut g = lock(shared);
                    if g.pending_flush_sid != 0 && g.pending_flush_sid == active_sid {
                        g.pending_flush_sid = 0;
                        Some(active_sid)
                    } else {
                        None
                    }
                };
                if let Some(flush_sid) = pending_flush {
                    if let Some(w) = worker.as_mut() {
                        if write_json_frame(&mut w.stdin, &HostMsg::Flush).is_err() {
                            if let Some(dead) = worker.take() {
                                dead.shutdown();
                            }
                            let mut g = lock(shared);
                            if g.session_id == flush_sid {
                                g.snapshot.state = VoiceState::Done;
                                g.snapshot.busy = false;
                            }
                        }
                    } else {
                        let mut g = lock(shared);
                        if g.session_id == flush_sid {
                            g.snapshot.state = VoiceState::Done;
                            g.snapshot.busy = false;
                        }
                    }
                    continue;
                }
                // Reap worker cleanly if it exited on its own after the 120s idle timeout.
                if let Some(w) = worker.as_mut()
                    && !w.is_alive()
                    && let Some(dead) = worker.take()
                {
                    dead.shutdown();
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };

        match cmd {
            OutboundCmd::ShutdownWorker => {
                if let Some(w) = worker.take() {
                    w.shutdown();
                }
                active_sid = 0;
            }
            OutboundCmd::Start { req, session_id } => {
                active_sid = session_id;
                let alive = worker.as_mut().is_some_and(LiveWorker::is_alive);
                if !alive {
                    if let Some(old) = worker.take() {
                        old.shutdown();
                    }
                    match LiveWorker::spawn(&req.executable_path, Arc::clone(shared)) {
                        Ok(w) => worker = Some(w),
                        Err(e) => {
                            let mut g = lock(shared);
                            if g.session_id == session_id {
                                g.snapshot.error = Some(format!("无法启动语音子进程：{e}"));
                                g.snapshot.state = VoiceState::Done;
                                g.snapshot.busy = false;
                            }
                            continue;
                        }
                    }
                }
                if let Some(w) = worker.as_mut() {
                    let init_msg = HostMsg::Init {
                        model_dir: req.model_dir.to_string_lossy().into_owned(),
                        system_prompt: req.system_prompt,
                        live_preview: req.live_preview,
                        max_record_secs: req.max_record_secs,
                        output_style: req.output_style,
                        prev_commit: req.prev_commit,
                    };
                    if let Err(e) = write_json_frame(&mut w.stdin, &init_msg) {
                        let mut g = lock(shared);
                        if g.session_id == session_id {
                            g.snapshot.error = Some(format!("发送语音初始化失败：{e}"));
                            g.snapshot.state = VoiceState::Done;
                            g.snapshot.busy = false;
                        }
                        if let Some(dead) = worker.take() {
                            dead.shutdown();
                        }
                    }
                }
            }
            OutboundCmd::Pcm {
                session_id,
                samples,
            } => {
                if session_id != active_sid {
                    continue;
                }
                if let Some(w) = worker.as_mut()
                    && write_pcm_frame(&mut w.stdin, &samples).is_err()
                {
                    if let Some(dead) = worker.take() {
                        dead.shutdown();
                    }
                    let mut g = lock(shared);
                    if g.session_id == session_id && g.snapshot.state == VoiceState::Recording {
                        g.snapshot.error = Some("语音音频通道中断，请重试".into());
                        g.snapshot.state = VoiceState::Done;
                        g.snapshot.busy = false;
                    }
                }
            }
            OutboundCmd::Flush { session_id } => {
                if session_id != active_sid {
                    continue;
                }
                {
                    let mut g = lock(shared);
                    if g.pending_flush_sid == session_id {
                        g.pending_flush_sid = 0;
                    }
                }
                if let Some(w) = worker.as_mut() {
                    if write_json_frame(&mut w.stdin, &HostMsg::Flush).is_err() {
                        if let Some(dead) = worker.take() {
                            dead.shutdown();
                        }
                        let mut g = lock(shared);
                        if g.session_id == session_id {
                            g.snapshot.state = VoiceState::Done;
                            g.snapshot.busy = false;
                        }
                    }
                } else {
                    let mut g = lock(shared);
                    if g.session_id == session_id {
                        g.snapshot.state = VoiceState::Done;
                        g.snapshot.busy = false;
                    }
                }
            }
            OutboundCmd::Cancel { session_id } => {
                if session_id != active_sid {
                    continue;
                }
                if let Some(w) = worker.as_mut()
                    && write_json_frame(&mut w.stdin, &HostMsg::Cancel).is_err()
                    && let Some(dead) = worker.take()
                {
                    dead.shutdown();
                }
            }
        }
    }

    if let Some(w) = worker.take() {
        w.shutdown();
    }
}
