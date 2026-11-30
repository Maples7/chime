//! Isolated `Chime --voice-worker` subprocess main loop.
//!
//! Runs MLX `Qwen3-ASR-0.6B` completely out-of-process from the IMK daemon so:
//! - Idle exit (default 120s) returns 100% of Metal unified memory to macOS.
//! - Any Metal/OOM fault can never crash keyboard typing.
//! - Consecutive dictations within the warm window reuse resident weights with ~0 ms load time.

use std::{
    io,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use crate::{
    VoiceError, VoiceOutputStyle,
    mel::{SAMPLE_RATE, find_low_energy_split, has_speech_energy},
    model::{Qwen3AsrEngine, StreamCache},
    postprocess::clean_transcript_with_style,
    protocol::{HostMsg, InboundHostFrame, WorkerMsg, read_host_frame, write_json_frame},
};

/// Default idle warm-residency timeout (`120` seconds) before the worker exits to reclaim RAM.
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 120;
/// Minimum interval between incremental streaming preview decodes (`140 ms`, enabled by
/// `LocalAgreement-2` stable-prefix parallel prefill).
const STREAM_PREVIEW_INTERVAL: Duration = Duration::from_millis(140);
/// Minimum newly captured audio (`0.14 s`) before triggering another live preview decode.
const STREAM_MIN_NEW_SAMPLES: usize = (SAMPLE_RATE * 14) / 100;
/// Minimum captured audio (`0.40 s`) before firing the very first preview so keydown pre-roll
/// breath/clicks never trigger a silence prompt-echo hallucination.
const FIRST_PREVIEW_MIN_SAMPLES: usize = (SAMPLE_RATE * 40) / 100;
/// Maximum active audio window (`16 s`) before committing a low-energy prefix chunk.
const MAX_ACTIVE_WINDOW_SAMPLES: usize = SAMPLE_RATE * 16;
/// Minimum prefix chunk length when rolling a long utterance (`10 s`).
const ROLL_MIN_SAMPLES: usize = SAMPLE_RATE * 10;
/// Maximum split search point (`14 s`).
const ROLL_MAX_SAMPLES: usize = SAMPLE_RATE * 14;

struct ActiveUtterance {
    system_prompt: String,
    live_preview: bool,
    output_style: VoiceOutputStyle,
    max_samples: usize,
    total_samples: usize,
    committed_prefix: String,
    active_pcm: Vec<f32>,
    last_preview_samples: usize,
    last_preview_at: Instant,
    last_emitted: String,
    stream_cache: StreamCache,
}

impl ActiveUtterance {
    fn new(
        system_prompt: String,
        live_preview: bool,
        output_style: VoiceOutputStyle,
        max_record_secs: u64,
    ) -> Self {
        let clamped_secs = max_record_secs.clamp(10, 1800);
        let max_samples = usize::try_from(clamped_secs).unwrap_or(600) * SAMPLE_RATE;
        Self {
            system_prompt,
            live_preview,
            output_style,
            max_samples,
            total_samples: 0,
            committed_prefix: String::new(),
            active_pcm: Vec::with_capacity(SAMPLE_RATE * 10),
            last_preview_samples: 0,
            last_preview_at: Instant::now()
                .checked_sub(STREAM_PREVIEW_INTERVAL)
                .unwrap_or_else(Instant::now),
            last_emitted: String::new(),
            stream_cache: StreamCache::default(),
        }
    }

    fn effective_prompt(&self, native_written: bool) -> String {
        if native_written && self.output_style == VoiceOutputStyle::WrittenPolish {
            if self.system_prompt.trim().is_empty() {
                "mode: written".to_string()
            } else {
                format!("mode: written\n{}", self.system_prompt)
            }
        } else {
            self.system_prompt.clone()
        }
    }

    fn effective_postprocess_style(&self, native_written: bool) -> VoiceOutputStyle {
        if native_written && self.output_style == VoiceOutputStyle::WrittenPolish {
            // Native Wave 2/3 model already performs holistic spoken->written cleanup from audio
            // prosody; keep `LightClean` only as a conservative safety net for stray hesitation
            // interjections (`呃`/`嗯呐`/`啊`) and pause-induced mid-clause periods without
            // stripping semantic `那个`/`其实`.
            VoiceOutputStyle::LightClean
        } else {
            self.output_style
        }
    }

    fn join_with_prefix(&self, tail: &str) -> String {
        let tail = tail.trim();
        if self.committed_prefix.is_empty() {
            tail.to_owned()
        } else if tail.is_empty() {
            self.committed_prefix.clone()
        } else {
            let needs_space = self
                .committed_prefix
                .chars()
                .last()
                .is_some_and(|c| c.is_ascii_alphanumeric())
                && tail
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
            if needs_space {
                format!("{} {tail}", self.committed_prefix)
            } else {
                format!("{}{tail}", self.committed_prefix)
            }
        }
    }
}

/// Entry point invoked by `Chime --voice-worker`. Reads frames from `stdin`, writes replies to
/// `stdout`, and exits cleanly on `Shutdown`, EOF, or `idle_timeout`.
///
/// # Errors
///
/// Returns [`VoiceError`] on fatal I/O errors.
#[allow(clippy::too_many_lines)]
pub fn run_stdio_worker(idle_timeout: Duration) -> Result<(), VoiceError> {
    let (tx, rx) = mpsc::channel::<Result<InboundHostFrame, VoiceError>>();
    let _reader = thread::Builder::new()
        .name("chime-voice-stdin".into())
        .spawn(move || {
            let mut stdin = io::stdin().lock();
            loop {
                let frame = read_host_frame(&mut stdin);
                let stop = matches!(&frame, Ok(InboundHostFrame::Eof) | Err(_));
                if tx.send(frame).is_err() || stop {
                    break;
                }
            }
        });

    let mut stdout = io::stdout().lock();
    let mut loaded_dir: Option<PathBuf> = None;
    let mut engine: Option<Qwen3AsrEngine> = None;
    let mut current: Option<ActiveUtterance> = None;

    loop {
        let frame_res = if current.is_some() {
            match rx.recv_timeout(Duration::from_secs(30)) {
                Ok(f) => f,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv_timeout(idle_timeout) {
                Ok(f) => f,
                Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                    // Idle timeout elapsed: exit cleanly so OS reclaims 100% of Metal memory.
                    break;
                }
            }
        };

        let frame = match frame_res {
            Ok(f) => f,
            Err(e) => {
                let _ = write_json_frame(
                    &mut stdout,
                    &WorkerMsg::Error {
                        message: e.to_string(),
                    },
                );
                break;
            }
        };

        match frame {
            InboundHostFrame::Eof | InboundHostFrame::Control(HostMsg::Shutdown) => break,
            InboundHostFrame::Control(HostMsg::Cancel) => {
                current = None;
            }
            InboundHostFrame::Control(HostMsg::Init {
                model_dir,
                system_prompt,
                live_preview,
                max_record_secs,
                output_style,
            }) => {
                let dir_path = PathBuf::from(&model_dir);
                let needs_load =
                    loaded_dir.as_deref() != Some(dir_path.as_path()) || engine.is_none();
                if needs_load {
                    match Qwen3AsrEngine::load_from_dir(Path::new(&model_dir)) {
                        Ok(loaded) => {
                            engine = Some(loaded);
                            loaded_dir = Some(dir_path);
                        }
                        Err(e) => {
                            write_json_frame(
                                &mut stdout,
                                &WorkerMsg::Error {
                                    message: e.to_string(),
                                },
                            )?;
                            current = None;
                            continue;
                        }
                    }
                }
                current = Some(ActiveUtterance::new(
                    system_prompt,
                    live_preview,
                    output_style,
                    max_record_secs,
                ));
                write_json_frame(&mut stdout, &WorkerMsg::Ready)?;
                if needs_load && let Some(eng) = engine.as_ref() {
                    // Pre-compile Metal shaders immediately after Ready while the user is still
                    // speaking their first ~250 ms syllable.
                    eng.warmup();
                }
            }
            InboundHostFrame::Control(HostMsg::AudioChunk) => {}
            InboundHostFrame::Pcm(mut samples) => {
                // Drain any additional queued PCM chunks so preview always reflects the freshest
                // audio without falling behind on long dictations.
                let mut pending_control: Option<HostMsg> = None;
                while let Ok(Ok(next)) = rx.try_recv() {
                    match next {
                        InboundHostFrame::Pcm(more) => samples.extend_from_slice(&more),
                        InboundHostFrame::Control(c) => {
                            pending_control = Some(c);
                            break;
                        }
                        InboundHostFrame::Eof => return Ok(()),
                    }
                }

                if let (Some(eng), Some(utt)) = (engine.as_ref(), current.as_mut()) {
                    let room = utt.max_samples.saturating_sub(utt.total_samples);
                    let take = room.min(samples.len());
                    utt.active_pcm.extend_from_slice(&samples[..take]);
                    utt.total_samples += take;

                    // Keep active decode window bounded on long continuous dictations and
                    // immediately emit finalized rolling segments for permanent commit so long
                    // utterances never build a giant fragile `markedText` buffer.
                    if utt.active_pcm.len() >= MAX_ACTIVE_WINDOW_SAMPLES {
                        let split = find_low_energy_split(
                            &utt.active_pcm,
                            ROLL_MIN_SAMPLES,
                            ROLL_MAX_SAMPLES,
                        );
                        let head = &utt.active_pcm[..split];
                        let native_written = eng.supports_written_style();
                        let eff_prompt = utt.effective_prompt(native_written);
                        let eff_style = utt.effective_postprocess_style(native_written);
                        if has_speech_energy(head)
                            && let Ok(seg_text) = eng.transcribe(head, &eff_prompt, 192)
                        {
                            let cleaned = clean_transcript_with_style(&seg_text, eff_style);
                            if !cleaned.is_empty() {
                                write_json_frame(
                                    &mut stdout,
                                    &WorkerMsg::CommitSegment { text: cleaned },
                                )?;
                            }
                        }
                        utt.active_pcm.drain(..split);
                        utt.last_preview_samples = 0;
                        utt.last_emitted.clear();
                        utt.stream_cache.reset();
                    }

                    // Emit incremental streaming preview when live_preview is enabled and no
                    // Flush/Cancel arrived yet.
                    let min_required_samples = if utt.last_preview_samples == 0 {
                        FIRST_PREVIEW_MIN_SAMPLES
                    } else {
                        utt.last_preview_samples + STREAM_MIN_NEW_SAMPLES
                    };
                    if pending_control.is_none()
                        && utt.live_preview
                        && utt.active_pcm.len() >= min_required_samples
                        && utt.last_preview_at.elapsed() >= STREAM_PREVIEW_INTERVAL
                        && has_speech_energy(&utt.active_pcm)
                    {
                        utt.last_preview_samples = utt.active_pcm.len();
                        utt.last_preview_at = Instant::now();
                        let approx_secs = utt.active_pcm.len().div_ceil(SAMPLE_RATE);
                        let preview_budget = (approx_secs * 10 + 12).clamp(24, 160);
                        let native_written = eng.supports_written_style();
                        let eff_prompt = utt.effective_prompt(native_written);
                        let eff_style = utt.effective_postprocess_style(native_written);
                        match eng.transcribe_streaming(
                            &utt.active_pcm,
                            &eff_prompt,
                            preview_budget,
                            &mut utt.stream_cache,
                            false,
                        ) {
                            Ok(tail) => {
                                let combined = clean_transcript_with_style(
                                    &utt.join_with_prefix(&tail),
                                    eff_style,
                                );
                                if combined != utt.last_emitted {
                                    utt.last_emitted.clone_from(&combined);
                                    write_json_frame(
                                        &mut stdout,
                                        &WorkerMsg::Partial { text: combined },
                                    )?;
                                }
                            }
                            Err(e) => {
                                write_json_frame(
                                    &mut stdout,
                                    &WorkerMsg::Error {
                                        message: e.to_string(),
                                    },
                                )?;
                            }
                        }
                    }
                }

                if let Some(ctrl) = pending_control {
                    match ctrl {
                        HostMsg::Flush => {
                            finish_utterance(engine.as_ref(), current.take(), &mut stdout)?;
                        }
                        HostMsg::Cancel => {
                            current = None;
                        }
                        HostMsg::Shutdown => break,
                        HostMsg::Init { .. } | HostMsg::AudioChunk => {}
                    }
                }
            }
            InboundHostFrame::Control(HostMsg::Flush) => {
                finish_utterance(engine.as_ref(), current.take(), &mut stdout)?;
            }
        }
    }

    Ok(())
}

fn finish_utterance<W: io::Write>(
    engine: Option<&Qwen3AsrEngine>,
    utt: Option<ActiveUtterance>,
    stdout: &mut W,
) -> Result<(), VoiceError> {
    let Some(mut utt) = utt else {
        write_json_frame(
            stdout,
            &WorkerMsg::Final {
                text: String::new(),
            },
        )?;
        return Ok(());
    };
    let Some(eng) = engine else {
        write_json_frame(
            stdout,
            &WorkerMsg::Error {
                message: "voice model is not loaded".into(),
            },
        )?;
        return Ok(());
    };

    if utt.active_pcm.is_empty() || !has_speech_energy(&utt.active_pcm) {
        write_json_frame(
            stdout,
            &WorkerMsg::Final {
                text: clean_transcript_with_style(&utt.committed_prefix, utt.output_style),
            },
        )?;
        return Ok(());
    }

    // Pad 200 ms of trailing silence for clean end-of-utterance punctuation.
    let mut final_pcm = utt.active_pcm.clone();
    final_pcm.resize(final_pcm.len() + SAMPLE_RATE / 5, 0.0);
    let native_written = eng.supports_written_style();
    let eff_prompt = utt.effective_prompt(native_written);
    let eff_style = utt.effective_postprocess_style(native_written);

    // For native `mode: written` models, run an unconstrained full-utterance decode on release
    // (skipping `StreamCache`'s locked mid-sentence preview prefix) so the model can holistically
    // rewrite thinking backtracks (`三点，不对，四点` -> `四点`) and drop mid-clause pause periods
    // (`北宋。徽宗` -> `北宋徽宗`). Still completes in ~100-170 ms on Apple Silicon!
    let decode_res = if native_written && utt.output_style == VoiceOutputStyle::WrittenPolish {
        eng.transcribe(&final_pcm, &eff_prompt, 384)
    } else {
        eng.transcribe_streaming(&final_pcm, &eff_prompt, 384, &mut utt.stream_cache, true)
    };
    match decode_res {
        Ok(tail) => {
            let combined =
                clean_transcript_with_style(&utt.join_with_prefix(&tail), eff_style);
            write_json_frame(stdout, &WorkerMsg::Final { text: combined })?;
        }
        Err(e) => {
            write_json_frame(
                stdout,
                &WorkerMsg::Error {
                    message: e.to_string(),
                },
            )?;
        }
    }
    Ok(())
}
