//! Dedicated actor thread owning the non-`Send` `mlx_rs::Array` Metal GPU reranker + `Multi-LoRA`
//! sidecar adapters, communicating strictly via `flume` channels.

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use flume::{Receiver, Sender, TrySendError};

use crate::{
    LoraMountSpec, ModelConfig, NeuralBeamCandidate, NeuralError, SafetensorsReranker, ScoringMode,
    Tier2Config,
};

/// Request for Route A (Pinyin-constrained autoregressive neural beam search + exact-lexicon
/// Bayesian fusion) dispatched to the dedicated Metal GPU actor thread.
#[derive(Debug, Clone)]
pub struct RouteADecodeRequest {
    /// Active `macOS` host application bundle identifier (for `Multi-LoRA` dynamic routing).
    pub app_bundle_id: String,
    /// Left context string before the cursor.
    pub left_context: String,
    /// Raw preedit keystroke buffer.
    pub raw_input: String,
    /// Active keyboard scheme (`Full` or Shuangpin).
    pub scheme: ShuangpinScheme,
    /// Active fuzzy Pinyin configuration.
    pub fuzzy: FuzzyConfig,
    /// Whether to apply Pangu spacing around English tokens.
    pub pangu_spacing: bool,
    /// Scoring mode (`ClosedSentence` vs `OpenContextual`).
    pub scoring_mode: ScoringMode,
    /// Autoregressive beam width (typically `8`).
    pub beam_width: usize,
    /// Optional full-span Stage-1 lexicon / `.imepack` / fuzzy / typo proposals `(surface,
    /// acoustic_channel_cost, is_exact)` scored strictly on the exact same Bayesian
    /// `log P_LM(Y | C) + channel_cost` scale (zero static unigram bias).
    pub extra_stage1_candidates: Vec<(String, f32, bool)>,
    /// Recently committed cross-window session entities (`2..=6` chars, RAM-only) boosted cleanly
    /// on exact-pinyin matches without polluting Transformer `left_context`.
    pub session_entities: Vec<String>,
    /// Personal/session entities `(compact_pinyin, surface, boost)` injected directly as
    /// multi-token span edges inside Route A neural beam search so rare names and project
    /// codenames survive early pruning inside long sentences.
    pub dynamic_entities: Vec<(String, String, f32)>,
}

/// Asynchronous rerank job dispatched off the synchronous keystroke hot path.
#[derive(Debug, Clone)]
pub struct RerankJob {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic keystroke generation ID.
    pub generation_id: u64,
    /// Active `macOS` host application bundle identifier (for `Multi-LoRA` dynamic routing).
    pub app_bundle_id: String,
    /// Left context string before the cursor.
    pub left_context: String,
    /// Candidate surface strings from Stage 1.
    pub candidate_texts: Vec<String>,
    /// Scoring mode (closed sentence vs mid-sentence open contextual continuation).
    pub scoring_mode: ScoringMode,
    /// Timestamp when the keystroke arrived.
    pub dispatched_at: Instant,
}

/// Completed Stage-2 rerank scores delivered back to the session coordinator.
#[derive(Debug, Clone)]
pub struct RerankResult {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic keystroke generation ID.
    pub generation_id: u64,
    /// Additive neural score deltas aligned with `candidate_texts`.
    pub bonus_scores: Vec<f32>,
    /// End-to-end elapsed time in milliseconds since `dispatched_at`.
    pub elapsed_ms: u64,
}

/// Completed asynchronous Route A neural beam decode delivered back to the session coordinator
/// whenever a keystroke's GPU beam search exceeds the frame-0 synchronous budget.
#[derive(Debug, Clone)]
pub struct RouteAResult {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic keystroke generation ID.
    pub generation_id: u64,
    /// Ranked Route A neural beam candidates.
    pub candidates: Vec<NeuralBeamCandidate>,
    /// End-to-end elapsed time in milliseconds since `dispatched_at`.
    pub elapsed_ms: u64,
}

/// Asynchronous post-commit neural ghost suggestion job (`SmartPunctHead` + `EagleGhostHead`),
/// strictly lowest priority so it never delays active keystroke decoding.
#[derive(Debug, Clone)]
pub struct GhostJob {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic session generation ID (drops stale ghost if user starts typing).
    pub generation_id: u64,
    /// Trailing committed context ending at cursor.
    pub left_context: String,
    /// Whether `EAGLE-1L` multi-char phrase continuation is enabled.
    pub enable_eagle: bool,
    /// Whether `SmartPunctHead` punctuation prediction is enabled.
    pub enable_smart_punct: bool,
}

/// Completed asynchronous post-commit ghost suggestion delivered back to the coordinator.
#[derive(Debug, Clone)]
pub struct GhostResult {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic session generation ID.
    pub generation_id: u64,
    /// High-confidence ghost text (`⇥ Tab` to accept).
    pub ghost_text: String,
}

enum ActorCmd {
    Async(RerankJob),
    TimedOrAsync {
        job: RerankJob,
        sync_reply_tx: Sender<Vec<f32>>,
    },
    Sync {
        left_context: String,
        app_bundle_id: String,
        candidate_texts: Vec<String>,
        scoring_mode: ScoringMode,
        reply_tx: Sender<Vec<f32>>,
    },
    MeanCharLogProb {
        left_context: String,
        candidate_texts: Vec<String>,
        reply_tx: Sender<Vec<Option<f32>>>,
    },
    RouteADecode {
        req: RouteADecodeRequest,
        reply_tx: Sender<Vec<NeuralBeamCandidate>>,
    },
    RouteATimedOrAsync {
        session_id: u64,
        generation_id: u64,
        dispatched_at: Instant,
        req: RouteADecodeRequest,
        sync_reply_tx: Sender<Vec<NeuralBeamCandidate>>,
    },
    Ghost(GhostJob),
    ConfigureTier2 {
        model_dir: Option<PathBuf>,
        config: Tier2Config,
        reply_tx: Sender<Result<bool, String>>,
    },
}

/// Thread-safe (`Send + Sync`) handle to the dedicated MLX Metal GPU actor thread.
#[derive(Debug, Clone)]
pub struct AsyncRerankHandle {
    cmd_tx: Sender<ActorCmd>,
    result_rx: Receiver<RerankResult>,
    route_a_result_rx: Receiver<RouteAResult>,
    ghost_result_rx: Receiver<GhostResult>,
    config: ModelConfig,
    lora_count: usize,
    has_constrained_decoder: bool,
    has_neural_ghost: bool,
    tier2_active: Arc<AtomicBool>,
    worker_busy: Arc<AtomicBool>,
}

impl AsyncRerankHandle {
    /// Spawns a dedicated actor thread that loads `model_dir` onto Metal GPU and owns the
    /// `SafetensorsReranker` exclusively without locks.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading or validating the model inside the worker thread fails.
    pub fn spawn_from_dir(model_dir: &Path) -> Result<Self, NeuralError> {
        Self::spawn_from_dir_with_loras(model_dir, Vec::new())
    }

    /// Spawns a dedicated actor thread loading `model_dir` plus zero or more `Multi-LoRA` sidecar
    /// adapters onto Metal GPU.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading the base model fails.
    #[allow(clippy::too_many_lines)]
    pub fn spawn_from_dir_with_loras(
        model_dir: &Path,
        loras: Vec<LoraMountSpec>,
    ) -> Result<Self, NeuralError> {
        let dir_owned = model_dir.to_path_buf();
        let (init_tx, init_rx) =
            flume::bounded::<Result<(ModelConfig, usize, bool, bool), NeuralError>>(1);
        let (cmd_tx, cmd_rx) = flume::bounded::<ActorCmd>(16);
        let (result_tx, result_rx) = flume::bounded::<RerankResult>(16);
        let (route_a_result_tx, route_a_result_rx) = flume::bounded::<RouteAResult>(16);
        let (ghost_result_tx, ghost_result_rx) = flume::bounded::<GhostResult>(8);
        let tier2_active = Arc::new(AtomicBool::new(false));
        let tier2_flag = Arc::clone(&tier2_active);
        let worker_busy = Arc::new(AtomicBool::new(false));
        let busy_flag = Arc::clone(&worker_busy);

        std::thread::spawn(move || {
            let mut reranker = match SafetensorsReranker::load_dir_with_loras(&dir_owned, &loras) {
                Ok(r) => {
                    let _ = init_tx.send(Ok((
                        r.config().clone(),
                        r.lora_count(),
                        r.has_constrained_decoder(),
                        r.has_smart_punct() || r.has_eagle_ghost(),
                    )));
                    r
                }
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };

            let idle_limit = Duration::from_mins(5);
            let mut tier2_saved_spec: Option<(PathBuf, Tier2Config)> = None;
            let mut tier2_last_used = Instant::now();
            let mut pending_cmd: Option<ActorCmd> = None;
            loop {
                struct BusyGuard<'a>(&'a AtomicBool);
                impl Drop for BusyGuard<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let cmd = if let Some(c) = pending_cmd.take() {
                    c
                } else if reranker.has_tier2() {
                    let elapsed = tier2_last_used.elapsed();
                    if elapsed >= idle_limit {
                        reranker.detach_tier2();
                        continue;
                    }
                    match cmd_rx.recv_timeout(idle_limit.saturating_sub(elapsed)) {
                        Ok(c) => c,
                        Err(flume::RecvTimeoutError::Timeout) => {
                            // Auto-unload optional Tier-2 after 5 min typing idle to return 1-2.3
                            // GB of unified memory; lazily re-attached on the next paused
                            // escalation!
                            reranker.detach_tier2();
                            continue;
                        }
                        Err(flume::RecvTimeoutError::Disconnected) => break,
                    }
                } else if let Ok(c) = cmd_rx.recv() {
                    c
                } else {
                    break;
                };
                busy_flag.store(true, Ordering::Release);
                let _busy_guard = BusyGuard(&busy_flag);
                let step_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    match cmd {
                        ActorCmd::Async(mut job) => {
                            // Coalesce burst async keystrokes to the newest queued job!
                            while let Ok(ActorCmd::Async(newer)) = cmd_rx.try_recv() {
                                job = newer;
                            }
                            let bonuses = reranker.score_candidates_with_scoring_mode(
                                &job.left_context,
                                &job.app_bundle_id,
                                &job.candidate_texts,
                                job.scoring_mode,
                            );
                            let elapsed_ms = u64::try_from(job.dispatched_at.elapsed().as_millis())
                                .unwrap_or(u64::MAX);
                            let _ = result_tx.try_send(RerankResult {
                                session_id: job.session_id,
                                generation_id: job.generation_id,
                                bonus_scores: bonuses,
                                elapsed_ms,
                            });
                        }
                        ActorCmd::TimedOrAsync {
                            mut job,
                            mut sync_reply_tx,
                        } => {
                            // Coalesce burst keystrokes in `TimedOrAsync` mode: if newer keystrokes
                            // are already queued, skip superseded jobs so the Metal GPU thread
                            // never builds a FIFO backlog that causes the final keystroke to miss
                            // its frame budget!
                            while let Ok(next_cmd) = cmd_rx.try_recv() {
                                match next_cmd {
                                    ActorCmd::TimedOrAsync {
                                        job: newer_job,
                                        sync_reply_tx: newer_tx,
                                    } => {
                                        job = newer_job;
                                        sync_reply_tx = newer_tx;
                                    }
                                    ActorCmd::Async(newer_job) => {
                                        job = newer_job;
                                        let (dead_tx, _) = flume::bounded(0);
                                        sync_reply_tx = dead_tx;
                                    }
                                    ActorCmd::Sync {
                                        left_context,
                                        app_bundle_id,
                                        candidate_texts,
                                        scoring_mode,
                                        reply_tx,
                                    } => {
                                        let bonuses = reranker.score_candidates_with_scoring_mode(
                                            &left_context,
                                            &app_bundle_id,
                                            &candidate_texts,
                                            scoring_mode,
                                        );
                                        let _ = reply_tx.send(bonuses);
                                    }
                                    ActorCmd::MeanCharLogProb {
                                        left_context,
                                        candidate_texts,
                                        reply_tx,
                                    } => {
                                        let scores = reranker.score_mean_char_logprob(
                                            &left_context,
                                            &candidate_texts,
                                        );
                                        let _ = reply_tx.send(scores);
                                    }
                                    ActorCmd::RouteADecode { req, reply_tx } => {
                                        let out = run_route_a_request(&mut reranker, &req);
                                        let _ = reply_tx.send(out);
                                    }
                                    ActorCmd::RouteATimedOrAsync {
                                        session_id,
                                        generation_id,
                                        dispatched_at,
                                        req,
                                        sync_reply_tx: ra_tx,
                                    } => {
                                        let out = run_route_a_request(&mut reranker, &req);
                                        if ra_tx.send(out.clone()).is_err() {
                                            let elapsed_ms =
                                                u64::try_from(dispatched_at.elapsed().as_millis())
                                                    .unwrap_or(u64::MAX);
                                            let _ = route_a_result_tx.try_send(RouteAResult {
                                                session_id,
                                                generation_id,
                                                candidates: out,
                                                elapsed_ms,
                                            });
                                        }
                                    }
                                    ActorCmd::ConfigureTier2 {
                                        model_dir,
                                        config,
                                        reply_tx,
                                    } => {
                                        apply_configure_tier2(
                                            &mut reranker,
                                            &tier2_flag,
                                            &mut tier2_saved_spec,
                                            &mut tier2_last_used,
                                            model_dir.as_deref(),
                                            config,
                                            &reply_tx,
                                        );
                                    }
                                    ActorCmd::Ghost(_) => {}
                                }
                            }
                            let bonuses = reranker.score_candidates_with_scoring_mode(
                                &job.left_context,
                                &job.app_bundle_id,
                                &job.candidate_texts,
                                job.scoring_mode,
                            );
                            // Deliver synchronously if caller is still within its frame budget;
                            // otherwise seamlessly fall back to async `result_tx`!
                            if sync_reply_tx.send(bonuses.clone()).is_err() {
                                let elapsed_ms =
                                    u64::try_from(job.dispatched_at.elapsed().as_millis())
                                        .unwrap_or(u64::MAX);
                                let _ = result_tx.try_send(RerankResult {
                                    session_id: job.session_id,
                                    generation_id: job.generation_id,
                                    bonus_scores: bonuses,
                                    elapsed_ms,
                                });
                            }
                        }
                        ActorCmd::Sync {
                            left_context,
                            app_bundle_id,
                            candidate_texts,
                            scoring_mode,
                            reply_tx,
                        } => {
                            let bonuses = reranker.score_candidates_with_scoring_mode(
                                &left_context,
                                &app_bundle_id,
                                &candidate_texts,
                                scoring_mode,
                            );
                            let _ = reply_tx.send(bonuses);
                        }
                        ActorCmd::MeanCharLogProb {
                            left_context,
                            candidate_texts,
                            reply_tx,
                        } => {
                            let scores =
                                reranker.score_mean_char_logprob(&left_context, &candidate_texts);
                            let _ = reply_tx.send(scores);
                        }
                        ActorCmd::RouteADecode {
                            mut req,
                            mut reply_tx,
                        } => {
                            // Coalesce burst keystrokes in Route A mode so rapid typing always
                            // evaluates the latest keystroke immediately with zero FIFO backlog!
                            while let Ok(next_cmd) = cmd_rx.try_recv() {
                                match next_cmd {
                                    ActorCmd::RouteADecode {
                                        req: newer_req,
                                        reply_tx: newer_tx,
                                    } => {
                                        req = newer_req;
                                        reply_tx = newer_tx;
                                    }
                                    ActorCmd::Sync {
                                        left_context,
                                        app_bundle_id,
                                        candidate_texts,
                                        scoring_mode,
                                        reply_tx: s_tx,
                                    } => {
                                        let bonuses = reranker.score_candidates_with_scoring_mode(
                                            &left_context,
                                            &app_bundle_id,
                                            &candidate_texts,
                                            scoring_mode,
                                        );
                                        let _ = s_tx.send(bonuses);
                                    }
                                    ActorCmd::MeanCharLogProb {
                                        left_context,
                                        candidate_texts,
                                        reply_tx: m_tx,
                                    } => {
                                        let scores = reranker.score_mean_char_logprob(
                                            &left_context,
                                            &candidate_texts,
                                        );
                                        let _ = m_tx.send(scores);
                                    }
                                    ActorCmd::ConfigureTier2 {
                                        model_dir,
                                        config,
                                        reply_tx: t2_tx,
                                    } => {
                                        apply_configure_tier2(
                                            &mut reranker,
                                            &tier2_flag,
                                            &mut tier2_saved_spec,
                                            &mut tier2_last_used,
                                            model_dir.as_deref(),
                                            config,
                                            &t2_tx,
                                        );
                                    }
                                    ActorCmd::Async(_)
                                    | ActorCmd::TimedOrAsync { .. }
                                    | ActorCmd::RouteATimedOrAsync { .. }
                                    | ActorCmd::Ghost(_) => {}
                                }
                            }
                            let out = run_route_a_request(&mut reranker, &req);
                            let _ = reply_tx.send(out);
                        }
                        ActorCmd::RouteATimedOrAsync {
                            mut session_id,
                            mut generation_id,
                            mut dispatched_at,
                            mut req,
                            mut sync_reply_tx,
                        } => {
                            // Coalesce rapid keystrokes so burst typing NEVER queues stale Route A
                            // GPU passes behind earlier keystrokes!
                            while let Ok(next_cmd) = cmd_rx.try_recv() {
                                match next_cmd {
                                    ActorCmd::RouteATimedOrAsync {
                                        session_id: next_session,
                                        generation_id: next_gen,
                                        dispatched_at: next_at,
                                        req: next_req,
                                        sync_reply_tx: next_tx,
                                    } => {
                                        session_id = next_session;
                                        generation_id = next_gen;
                                        dispatched_at = next_at;
                                        req = next_req;
                                        sync_reply_tx = next_tx;
                                    }
                                    ActorCmd::RouteADecode {
                                        req: r_req,
                                        reply_tx: r_tx,
                                    } => {
                                        let out = run_route_a_request(&mut reranker, &r_req);
                                        let _ = r_tx.send(out);
                                    }
                                    ActorCmd::Sync {
                                        left_context,
                                        app_bundle_id,
                                        candidate_texts,
                                        scoring_mode,
                                        reply_tx: s_tx,
                                    } => {
                                        let bonuses = reranker.score_candidates_with_scoring_mode(
                                            &left_context,
                                            &app_bundle_id,
                                            &candidate_texts,
                                            scoring_mode,
                                        );
                                        let _ = s_tx.send(bonuses);
                                    }
                                    ActorCmd::MeanCharLogProb {
                                        left_context,
                                        candidate_texts,
                                        reply_tx: m_tx,
                                    } => {
                                        let scores = reranker.score_mean_char_logprob(
                                            &left_context,
                                            &candidate_texts,
                                        );
                                        let _ = m_tx.send(scores);
                                    }
                                    ActorCmd::ConfigureTier2 {
                                        model_dir,
                                        config,
                                        reply_tx: t2_tx,
                                    } => {
                                        apply_configure_tier2(
                                            &mut reranker,
                                            &tier2_flag,
                                            &mut tier2_saved_spec,
                                            &mut tier2_last_used,
                                            model_dir.as_deref(),
                                            config,
                                            &t2_tx,
                                        );
                                    }
                                    ActorCmd::Async(_)
                                    | ActorCmd::TimedOrAsync { .. }
                                    | ActorCmd::Ghost(_) => {}
                                }
                            }
                            // Phase 1: emit fast Tier-1 Route A candidates immediately (0 ms Tier-2
                            // blocking while typing!).
                            let mut out = run_route_a_tier1_only(&mut reranker, &req);
                            if sync_reply_tx.send(out.clone()).is_err() {
                                let elapsed_ms = u64::try_from(dispatched_at.elapsed().as_millis())
                                    .unwrap_or(u64::MAX);
                                let _ = route_a_result_tx.try_send(RouteAResult {
                                    session_id,
                                    generation_id,
                                    candidates: out.clone(),
                                    elapsed_ms,
                                });
                            }
                            // Phase 2 (Two-Tier typing-pause debounce + lazy wake after idle
                            // unload): if optional Tier-2 is configured and Tier-1 is uncertain,
                            // wait briefly (80 ms) for a typing pause. If the user keeps typing,
                            // skip Tier-2 on the stale prefix immediately!
                            let can_tier2 = if reranker.has_tier2() {
                                reranker.should_escalate_tier2(&out)
                            } else if let Some((_, cfg)) = tier2_saved_spec.as_ref() {
                                out.len() >= 2
                                    && (out[0].score - out[1].score) < cfg.margin_threshold
                            } else {
                                false
                            };
                            if can_tier2 {
                                match cmd_rx.recv_timeout(Duration::from_millis(80)) {
                                    Ok(next_cmd) => {
                                        pending_cmd = Some(next_cmd);
                                    }
                                    Err(flume::RecvTimeoutError::Timeout) => {
                                        if !reranker.has_tier2()
                                            && let Some((ref dir, cfg)) = tier2_saved_spec
                                        {
                                            let _ = reranker.attach_tier2(dir, cfg);
                                        }
                                        tier2_last_used = Instant::now();
                                        let prev_top = out.first().map(|c| c.text.clone());
                                        if reranker.rerank_with_tier2(
                                            &req.left_context,
                                            &req.raw_input,
                                            req.scheme,
                                            req.scoring_mode,
                                            &mut out,
                                        ) && out.first().map(|c| c.text.as_str())
                                            != prev_top.as_deref()
                                        {
                                            let elapsed_ms =
                                                u64::try_from(dispatched_at.elapsed().as_millis())
                                                    .unwrap_or(u64::MAX);
                                            let _ = route_a_result_tx.try_send(RouteAResult {
                                                session_id,
                                                generation_id,
                                                candidates: out,
                                                elapsed_ms,
                                            });
                                        }
                                    }
                                    Err(flume::RecvTimeoutError::Disconnected) => return true,
                                }
                            }
                        }
                        ActorCmd::Ghost(mut job) => {
                            // Lowest-priority post-commit ghost prediction: coalesce to latest
                            // Ghost job, and immediately yield to any real typing command!
                            let mut preempted = false;
                            while let Ok(next_cmd) = cmd_rx.try_recv() {
                                match next_cmd {
                                    ActorCmd::Ghost(newer) => job = newer,
                                    other => {
                                        pending_cmd = Some(other);
                                        preempted = true;
                                        break;
                                    }
                                }
                            }
                            if !preempted
                                && let Some(ghost_text) = reranker.predict_post_commit_ghost(
                                    &job.left_context,
                                    job.enable_eagle,
                                    job.enable_smart_punct,
                                )
                            {
                                let _ = ghost_result_tx.try_send(GhostResult {
                                    session_id: job.session_id,
                                    generation_id: job.generation_id,
                                    ghost_text,
                                });
                            }
                        }
                        ActorCmd::ConfigureTier2 {
                            model_dir,
                            config,
                            reply_tx,
                        } => {
                            apply_configure_tier2(
                                &mut reranker,
                                &tier2_flag,
                                &mut tier2_saved_spec,
                                &mut tier2_last_used,
                                model_dir.as_deref(),
                                config,
                                &reply_tx,
                            );
                        }
                    }
                    false
                }));
                match step_result {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(_) => {
                        eprintln!("chime-neural: recovered from panic inside MLX GPU worker step");
                    }
                }
            }
        });

        let (config, lora_count, has_constrained_decoder, has_neural_ghost) = init_rx
            .recv()
            .map_err(|e| NeuralError::Safetensors(format!("worker init channel closed: {e}")))??;

        Ok(Self {
            cmd_tx,
            result_rx,
            route_a_result_rx,
            ghost_result_rx,
            config,
            lora_count,
            has_constrained_decoder,
            has_neural_ghost,
            tier2_active,
            worker_busy,
        })
    }

    /// Returns `true` while the dedicated Metal GPU worker thread is actively executing a command.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.worker_busy.load(Ordering::Acquire)
    }

    /// Returns `true` when either `SmartPunctHead` or `EagleGhostHead` is loaded on the worker.
    #[must_use]
    pub const fn has_neural_ghost(&self) -> bool {
        self.has_neural_ghost
    }

    /// Enqueues a non-blocking, lowest-priority post-commit ghost suggestion job.
    #[must_use]
    pub fn try_submit_ghost(&self, job: GhostJob) -> bool {
        if !self.has_neural_ghost {
            return false;
        }
        self.cmd_tx.try_send(ActorCmd::Ghost(job)).is_ok()
    }

    /// Drains all completed post-commit ghost suggestions from the Metal GPU worker.
    #[must_use]
    pub fn drain_ghost_results(&self) -> Vec<GhostResult> {
        let mut out = Vec::new();
        while let Ok(res) = self.ghost_result_rx.try_recv() {
            out.push(res);
        }
        out
    }

    /// Hot-mounts or unloads an optional local Tier-2 MLX reranker (`Qwen3-1.7B/4B-Base` 4-bit) on
    /// the dedicated Metal GPU worker thread.
    ///
    /// # Errors
    ///
    /// Returns an error string if loading the Tier-2 model fails or the worker is disconnected.
    pub fn configure_tier2(
        &self,
        model_dir: Option<&Path>,
        config: Tier2Config,
    ) -> Result<bool, String> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send(ActorCmd::ConfigureTier2 {
                model_dir: model_dir.map(Path::to_path_buf),
                config,
                reply_tx,
            })
            .map_err(|e| format!("worker channel closed: {e}"))?;
        reply_rx
            .recv()
            .map_err(|e| format!("tier2 reply channel closed: {e}"))?
    }

    /// Returns `true` when an optional local Tier-2 reranker is currently mounted.
    #[must_use]
    pub fn has_tier2(&self) -> bool {
        self.tier2_active.load(Ordering::Relaxed)
    }

    /// Returns true if the loaded model bundle includes `token_pinyin.json` and supports Route A
    /// constrained autoregressive neural beam decoding.
    #[must_use]
    pub const fn has_constrained_decoder(&self) -> bool {
        self.has_constrained_decoder
    }

    /// Returns true if the loaded model bundle uses full-sentence Pinyin lookahead conditioning
    /// (`pinyin_char_v1`).
    #[must_use]
    pub fn is_pinyin_conditioned(&self) -> bool {
        self.config.is_pinyin_conditioned()
    }

    /// Runs Route A constrained autoregressive neural beam search (+ pure-Bayesian exact-lexicon
    /// hypothesis fusion) on the Metal GPU worker within `budget`.
    #[must_use]
    pub fn decode_route_a_with_budget(
        &self,
        req: RouteADecodeRequest,
        budget: Duration,
    ) -> Option<Vec<NeuralBeamCandidate>> {
        if !self.has_constrained_decoder {
            return None;
        }
        let (reply_tx, reply_rx) = flume::bounded(1);
        if matches!(
            self.cmd_tx
                .try_send(ActorCmd::RouteADecode { req, reply_tx }),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_))
        ) {
            return None;
        }
        reply_rx.recv_timeout(budget).ok()
    }

    /// Runs Route A on the Metal GPU worker with a short frame-0 `budget` (e.g. `12 ms`).
    /// If it finishes within `budget`, returns `Some(candidates)` synchronously; otherwise returns
    /// `None` immediately (keeping keystrokes ultra-snappy!) and delivers the finished candidates
    /// asynchronously via [`Self::drain_route_a_results`].
    #[must_use]
    pub fn decode_route_a_timed_or_async(
        &self,
        session_id: u64,
        generation_id: u64,
        req: RouteADecodeRequest,
        budget: Duration,
    ) -> Option<Vec<NeuralBeamCandidate>> {
        if !self.has_constrained_decoder {
            return None;
        }
        let (sync_reply_tx, sync_reply_rx) = flume::bounded(1);
        if matches!(
            self.cmd_tx.try_send(ActorCmd::RouteATimedOrAsync {
                session_id,
                generation_id,
                dispatched_at: Instant::now(),
                req,
                sync_reply_tx,
            }),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_))
        ) {
            return None;
        }
        if budget.is_zero() {
            return None;
        }
        sync_reply_rx.recv_timeout(budget).ok()
    }

    /// Polls any completed asynchronous Route A decode results without blocking.
    #[must_use]
    pub fn drain_route_a_results(&self) -> Vec<RouteAResult> {
        self.route_a_result_rx.try_iter().collect()
    }

    /// Returns the loaded model hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Returns the number of mounted `Multi-LoRA` sidecar adapters.
    #[must_use]
    pub const fn lora_count(&self) -> usize {
        self.lora_count
    }

    /// Enqueues a Stage-2 rerank job without ever blocking the UI thread.
    #[must_use]
    pub fn submit(&self, job: RerankJob) -> bool {
        !matches!(
            self.cmd_tx.try_send(ActorCmd::Async(job)),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_))
        )
    }

    /// Submits a rerank job and waits up to `budget` (e.g., `10ms`) for an immediate Metal GPU
    /// result so 99% of keystrokes render Stage-2 contextually reranked candidates on frame 0!
    /// If the GPU exceeds `budget`, returns `None` and delivers the result asynchronously via
    /// [`Self::drain_results`].
    #[must_use]
    pub fn submit_with_budget(&self, job: RerankJob, budget: Duration) -> Option<Vec<f32>> {
        let (sync_reply_tx, sync_reply_rx) = flume::bounded(1);
        if matches!(
            self.cmd_tx
                .try_send(ActorCmd::TimedOrAsync { job, sync_reply_tx }),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_))
        ) {
            return None;
        }
        sync_reply_rx.recv_timeout(budget).ok()
    }

    /// Synchronously scores a candidate batch via the dedicated MLX Metal worker (used by CLI
    /// `eval`).
    #[must_use]
    pub fn score_sync(&self, left_context: &str, candidate_texts: &[String]) -> Vec<f32> {
        self.score_sync_with_app(left_context, "", candidate_texts)
    }

    /// Synchronously scores a candidate batch with `app_bundle_id` `Multi-LoRA` routing.
    #[must_use]
    pub fn score_sync_with_app(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
    ) -> Vec<f32> {
        self.score_sync_mode_with_timeout(left_context, app_bundle_id, candidate_texts, false, None)
    }

    /// Scores an open mid-sentence prefix batch (without right-boundary punctuation closure),
    /// optionally bounded by `timeout`.
    #[must_use]
    pub fn score_sync_mode_with_timeout(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        open_prefix: bool,
        timeout: Option<Duration>,
    ) -> Vec<f32> {
        let mode = if open_prefix {
            ScoringMode::BeamPrefixGuidance
        } else {
            ScoringMode::ClosedSentence
        };
        self.score_sync_scoring_mode(left_context, app_bundle_id, candidate_texts, mode, timeout)
    }

    /// Synchronously scores a candidate batch under an explicit [`ScoringMode`], optionally
    /// bounded by `timeout`.
    #[must_use]
    pub fn score_sync_scoring_mode(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        scoring_mode: ScoringMode,
        timeout: Option<Duration>,
    ) -> Vec<f32> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        let cmd = ActorCmd::Sync {
            left_context: left_context.to_string(),
            app_bundle_id: app_bundle_id.to_string(),
            candidate_texts: candidate_texts.to_vec(),
            scoring_mode,
            reply_tx,
        };
        if let Some(dur) = timeout {
            if self.cmd_tx.try_send(cmd).is_err() {
                return vec![0.0; candidate_texts.len()];
            }
            reply_rx
                .recv_timeout(dur)
                .unwrap_or_else(|_| vec![0.0; candidate_texts.len()])
        } else {
            if self.cmd_tx.send(cmd).is_err() {
                return vec![0.0; candidate_texts.len()];
            }
            reply_rx
                .recv()
                .unwrap_or_else(|_| vec![0.0; candidate_texts.len()])
        }
    }

    /// Synchronously computes exact length-normalized per-character mean log-probabilities
    /// (`log P(text | left_context) / char_len`) via the warm `BI-12L` Metal worker.
    #[must_use]
    pub fn score_mean_char_logprob_sync(
        &self,
        left_context: &str,
        candidate_texts: &[String],
        timeout: Option<Duration>,
    ) -> Vec<Option<f32>> {
        if candidate_texts.is_empty() {
            return Vec::new();
        }
        let (reply_tx, reply_rx) = flume::bounded(1);
        let cmd = ActorCmd::MeanCharLogProb {
            left_context: left_context.to_string(),
            candidate_texts: candidate_texts.to_vec(),
            reply_tx,
        };
        if let Some(dur) = timeout {
            if self.cmd_tx.try_send(cmd).is_err() {
                return vec![None; candidate_texts.len()];
            }
            reply_rx
                .recv_timeout(dur)
                .unwrap_or_else(|_| vec![None; candidate_texts.len()])
        } else {
            if self.cmd_tx.send(cmd).is_err() {
                return vec![None; candidate_texts.len()];
            }
            reply_rx
                .recv()
                .unwrap_or_else(|_| vec![None; candidate_texts.len()])
        }
    }

    /// Polls any completed Stage-2 rerank results without blocking.
    #[must_use]
    pub fn drain_results(&self) -> Vec<RerankResult> {
        self.result_rx.try_iter().collect()
    }
}

fn apply_configure_tier2(
    reranker: &mut SafetensorsReranker,
    flag: &AtomicBool,
    saved_spec: &mut Option<(PathBuf, Tier2Config)>,
    last_used: &mut Instant,
    model_dir: Option<&Path>,
    config: Tier2Config,
    reply_tx: &Sender<Result<bool, String>>,
) {
    let res = if let Some(dir) = model_dir {
        match reranker.attach_tier2(dir, config) {
            Ok(()) => {
                *saved_spec = Some((dir.to_path_buf(), config));
                *last_used = Instant::now();
                flag.store(true, Ordering::Relaxed);
                Ok(true)
            }
            Err(e) => {
                if !reranker.has_tier2() {
                    *saved_spec = None;
                }
                flag.store(reranker.has_tier2(), Ordering::Relaxed);
                Err(e.to_string())
            }
        }
    } else {
        reranker.detach_tier2();
        *saved_spec = None;
        flag.store(false, Ordering::Relaxed);
        Ok(false)
    };
    let _ = reply_tx.send(res);
}

fn run_route_a_request(
    reranker: &mut SafetensorsReranker,
    req: &RouteADecodeRequest,
) -> Vec<NeuralBeamCandidate> {
    let dyn_ents = reranker.prepare_dynamic_entities(&req.dynamic_entities);
    let mut out = reranker.decode_constrained_with_proposals_and_entities(
        &req.left_context,
        &req.app_bundle_id,
        &req.raw_input,
        req.scheme,
        req.fuzzy,
        req.pangu_spacing,
        req.scoring_mode,
        req.beam_width,
        &req.extra_stage1_candidates,
        &dyn_ents,
    );
    crate::apply_session_entity_bonus(&req.session_entities, &mut out);
    out
}

fn run_route_a_tier1_only(
    reranker: &mut SafetensorsReranker,
    req: &RouteADecodeRequest,
) -> Vec<NeuralBeamCandidate> {
    let dyn_ents = reranker.prepare_dynamic_entities(&req.dynamic_entities);
    let mut out = reranker.decode_constrained_with_proposals_and_entities_tier1_only(
        &req.left_context,
        &req.app_bundle_id,
        &req.raw_input,
        req.scheme,
        req.fuzzy,
        req.pangu_spacing,
        req.scoring_mode,
        req.beam_width,
        &req.extra_stage1_candidates,
        &dyn_ents,
    );
    crate::apply_session_entity_bonus(&req.session_entities, &mut out);
    out
}
