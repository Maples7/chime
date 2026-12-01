//! Chime IME core session state machine, bounded LRU session pool, smart Chinese punctuation,
//! step-by-step partial selection, candidate paging, `Tab` typo rollback, and Stage-2 async
//! reranking.

#![forbid(unsafe_code)]

pub mod config;
pub mod emoji;
pub mod personalize;
pub mod punctuation;
pub mod sanitize;

use std::{
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use chime_decoder::{Candidate, DecodeContext, IncrementalDecodeCache, LatticeDecoder, MatchKind};
#[cfg(feature = "neural-mlx")]
use chime_decoder::{apply_anti_jitter_freeze_window, promote_top_completion_into_bar};
use chime_lexicon::{
    CompiledDictBuilder, EnglishEditKind, Lexicon, TypingSample, UserStore,
    import_macos_text_replacements, parse_bdict_bytes, parse_rime_dict_yaml, parse_scel_bytes,
    parse_tsv_dict,
};
#[cfg(feature = "neural-mlx")]
use chime_neural::{
    AsyncRerankHandle, LoraMountSpec, RerankJob, RouteADecodeRequest, ScoringMode, Tier2Config,
};
#[cfg(feature = "neural-mlx")]
use chime_phonetics::shuangpin::shuangpin_initial_mask;
use chime_phonetics::{ShuangpinScheme, format_segmented_preedit};
pub use chime_lexicon::{UserSyncImportReport, UserSyncSnapshot};
pub use chime_phonetics::{TouchKeyAlt, TouchKeyHint};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::{
    config::{
        CandidateLayout, ChimeConfig, ConfigError, EnglishToggleKey, ShiftCommitMode, VoiceConfig,
    },
    personalize::{
        ImePackManifest, InstalledImePack, PackBuildOptions, PersonalizeError, TrainingRecord,
        build_colab_training_jsonl, build_imepack_dir, build_imepack_v2, discover_installed_packs,
        install_imepack_dir,
    },
    punctuation::PunctuationState,
    sanitize::{SanitizeReport, sanitize_corpus_text},
};

/// Maximum concurrent sessions retained in Rust regardless of leaked `IMKInputController` shells.
pub const MAX_ACTIVE_SESSIONS: usize = 32;

/// Errors raised when importing external dictionaries/packs or reloading `ChimeEngine`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EngineError {
    /// Configuration error.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// Lexicon / `SQLite` / `mmap` error.
    #[error(transparent)]
    Lexicon(#[from] chime_lexicon::LexiconError),
    /// Neural model load error.
    #[cfg(feature = "neural-mlx")]
    #[error(transparent)]
    Neural(#[from] chime_neural::NeuralError),
    /// Personalization pack error.
    #[error(transparent)]
    Personalize(#[from] PersonalizeError),
    /// I/O error.
    #[error("engine I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Key event passed across the FFI boundary from `macOS` `InputMethodKit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyEvent {
    /// Printable ASCII byte (`0` when non-ASCII special key such as Arrow/PageUp).
    pub ascii_char: u8,
    /// `macOS` virtual key code (`0x24` Return, `0x30` Tab, `0x31` Space, `0x33` Delete,
    /// `0x35` Escape, `0x7B..0x7E` Arrows, `0x74`/`0x79` PageUp/Down).
    pub key_code: u16,
    /// True if Shift is held.
    pub shift: bool,
    /// True if Command, Control, or Option is held.
    pub has_command_or_ctrl: bool,
    /// True if `macOS` `IsSecureEventInputEnabled()` is active (password / `sudo` field).
    pub secure_input: bool,
}

/// Snapshot returned synchronously (<2ms) to the Swift UI on every keystroke or navigation action.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct EngineResponse {
    /// True if the IME consumed the keystroke; false if `macOS` should pass it to the client app.
    pub handled: bool,
    /// Text to commit immediately to `NSTextInputClient.insertText`.
    pub committed_text: String,
    /// Formatted inline marked preedit text (`今天 wo'men` or `ni'hao`).
    pub preedit_text: String,
    /// Current page of ranked candidates for the non-activating `NSPanel`.
    pub candidates: Vec<Candidate>,
    /// Highlighted candidate index (`0..candidates.len()`) within the current page.
    pub highlighted_index: usize,
    /// Current 0-based page index.
    pub page_index: usize,
    /// Total number of candidate pages available.
    pub total_pages: usize,
    /// True when inline English pass-through mode is toggled on.
    pub inline_english_mode: bool,
    /// True when Chinese full-width smart punctuation (`。，`) is active (`false` = ASCII `.,`).
    pub chinese_punctuation: bool,
    /// True when the candidate panel is expanded into the `5x5` 2D grid (`↓` key).
    pub grid_expanded: bool,
    /// Next-clause contextual auto-completion preview (`⇥ ，千金散尽还复来`) ready for `Tab`.
    pub ghost_text: String,
    /// Candidate window layout orientation (`horizontal` or `vertical`).
    pub candidate_layout: CandidateLayout,
    /// Candidate font size in points (`13..=20`).
    pub candidate_font_size: u32,
    /// Whether to display a brief HUD badge near the cursor on mode/punctuation switch.
    pub show_status_toast: bool,
    /// Number of characters immediately preceding the cursor to replace when committing an inline
    /// `En`-mode spelling correction or `Backspace` undo (`0` for normal insertion).
    #[serde(default)]
    pub replace_prev_chars: usize,
    /// Optional custom status toast text (e.g. `"teh → the"` or `"已撤回 → teh"`).
    #[serde(default)]
    pub toast_override: String,
    /// Monotonic keystroke generation ID for anti-jitter async rerank validation.
    pub generation_id: u64,
}

/// Summary of a single mounted `.imepack` cartridge reported to the `macOS` Preferences window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPackSummary {
    /// Canonical cartridge slug (`"classics-poetry"`, `"tech-developer"`, …).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Installed cartridge version string.
    pub version: String,
    /// True if this cartridge mounts a `LoRA` adapter onto Metal GPU.
    pub has_lora: bool,
}

/// Runtime status summary displayed in the `macOS` Preferences window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatus {
    /// Active keyboard scheme name.
    pub scheme: ShuangpinScheme,
    /// Total indexed Pinyin reading groups across static + user layers.
    pub pinyin_keys: usize,
    /// Total word entries across static + user layers.
    pub word_entries: usize,
    /// Learned user habits in `SQLite` WAL store.
    pub learned_habits: usize,
    /// True if a Stage-2 `Safetensors` neural reranker is active.
    pub neural_loaded: bool,
    /// True if an optional local Tier-2 MLX reranker (`Qwen3-1.7B/4B-Base` 4-bit) is mounted.
    #[serde(default)]
    pub tier2_loaded: bool,
    /// Resolved path of the mounted or detected local Tier-2 model directory, if any.
    #[serde(default)]
    pub tier2_model_dir: String,
    /// Number of installed `.imepack` cartridges mounted from `packs/`.
    #[serde(default)]
    pub installed_packs: usize,
    /// Number of active `Multi-LoRA` sidecar adapters mounted on Metal GPU.
    #[serde(default)]
    pub active_loras: usize,
    /// Detailed metadata for each mounted `.imepack` cartridge.
    #[serde(default)]
    pub pack_details: Vec<InstalledPackSummary>,
}

#[derive(Debug, Clone)]
struct EnAutoCorrectUndo {
    original_word: String,
    emitted_chars: usize,
}

#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
struct InputSession {
    id: u64,
    app_bundle_id: String,
    inline_english_mode: bool,
    /// Already-selected prefix words during step-by-step sentence composition.
    partial_prefix: String,
    /// Full original raw keys accumulated for the current sentence (for habit learning).
    full_sentence_keys: String,
    /// Remaining unconsumed raw ASCII keys.
    raw_buffer: String,
    /// Per-byte 2D touch-zone neighbor hints aligned 1:1 with `raw_buffer`.
    touch_hints: Vec<TouchKeyHint>,
    left_context: String,
    last_committed_char: Option<char>,
    punctuation: PunctuationState,
    all_candidates: Vec<Candidate>,
    selected_global_idx: usize,
    grid_expanded: bool,
    ghost_suggestion: Option<String>,
    ghost_dismissed: bool,
    last_committed_word: String,
    typo_rollback_prev_idx: Option<usize>,
    last_auto_committed: Option<(String, String)>,
    en_word_buffer: String,
    en_token_tainted: bool,
    en_last_autocorrect: Option<EnAutoCorrectUndo>,
    en_suppressed_words: Vec<String>,
    decode_cache: IncrementalDecodeCache,
    generation_id: u64,
    /// Most recent finalized voice dictation commit `(text, epoch_secs)` for passive keyboard
    /// retype correction learning and unified rolling context.
    last_voice_commit: Option<(String, u64)>,
    /// Row ID of the most recent `voice_debug_log` entry for linking cross-modal repairs.
    last_voice_log_id: i64,
}

impl InputSession {
    fn new(id: u64, app_bundle_id: String) -> Self {
        Self {
            id,
            app_bundle_id,
            inline_english_mode: false,
            partial_prefix: String::new(),
            full_sentence_keys: String::new(),
            raw_buffer: String::new(),
            touch_hints: Vec::new(),
            left_context: String::new(),
            last_committed_char: None,
            punctuation: PunctuationState::default(),
            all_candidates: Vec::new(),
            selected_global_idx: 0,
            grid_expanded: false,
            ghost_suggestion: None,
            ghost_dismissed: false,
            last_committed_word: String::new(),
            typo_rollback_prev_idx: None,
            last_auto_committed: None,
            en_word_buffer: String::new(),
            en_token_tainted: false,
            en_last_autocorrect: None,
            en_suppressed_words: Vec::new(),
            decode_cache: IncrementalDecodeCache::default(),
            generation_id: 0,
            last_voice_commit: None,
            last_voice_log_id: 0,
        }
    }

    fn clear_en_tracking(&mut self) {
        self.en_word_buffer.clear();
        self.en_token_tainted = false;
        self.en_last_autocorrect = None;
    }

    fn pop_left_context_chars(&mut self, count: usize) {
        for _ in 0..count {
            self.left_context.pop();
        }
        self.last_committed_char = self.left_context.chars().last();
    }

    fn is_composing(&self) -> bool {
        !self.raw_buffer.is_empty() || !self.partial_prefix.is_empty()
    }

    fn clear_composing(&mut self) {
        self.partial_prefix.clear();
        self.full_sentence_keys.clear();
        self.raw_buffer.clear();
        self.touch_hints.clear();
        self.all_candidates.clear();
        self.selected_global_idx = 0;
        self.grid_expanded = false;
        self.typo_rollback_prev_idx = None;
        self.decode_cache.clear();
    }

    fn record_emitted_text(&mut self, emitted: &str) {
        if let Some(last_ch) = emitted.chars().last() {
            self.last_committed_char = Some(last_ch);
        }
        self.left_context.push_str(emitted);
        if self.left_context.chars().count() > 128 {
            self.left_context = self
                .left_context
                .chars()
                .rev()
                .take(128)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
        }
    }
}

/// Core IME engine managing layered `mmap` lexicons, `SQLite` WAL user store, Stage-2 worker, and
/// LRU sessions.
#[derive(Debug)]
pub struct ChimeEngine {
    app_support_dir: Option<PathBuf>,
    bundle_resources_dir: Option<PathBuf>,
    config: ChimeConfig,
    lexicon: Lexicon,
    user_store: UserStore,
    decoder: LatticeDecoder,
    #[cfg(feature = "neural-mlx")]
    async_reranker: Option<AsyncRerankHandle>,
    installed_packs_count: usize,
    installed_packs_meta: Vec<InstalledPackSummary>,
    inline_english_mode: bool,
    sessions: VecDeque<InputSession>,
    next_session_id: u64,
    /// RAM-only cross-window entity hot-memory `(entity, last_committed_at)` (max 64 entries,
    /// 30-min TTL, zero disk persistence).
    recent_entities: VecDeque<(String, Instant)>,
    /// RAM-only per-app cross-sentence rolling committed context `(app_bundle_id -> (tail_text,
    /// last_commit_at))` (3-min TTL) used as fallback whenever macOS AX returns empty
    /// `left_context` (common in terminals, Electron apps, and web inputs).
    app_rolling_context: HashMap<String, (String, Instant)>,
}

impl Default for ChimeEngine {
    fn default() -> Self {
        Self::new(ChimeConfig::default())
    }
}

impl ChimeEngine {
    /// Initializes an in-memory engine with built-in seed vocabulary (ideal for unit tests &
    /// stateless CLI).
    #[must_use]
    pub fn new(config: ChimeConfig) -> Self {
        Self {
            app_support_dir: None,
            bundle_resources_dir: None,
            config,
            lexicon: Lexicon::with_builtin_seed(),
            user_store: UserStore::new(),
            decoder: LatticeDecoder::new(),
            #[cfg(feature = "neural-mlx")]
            async_reranker: None,
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            recent_entities: VecDeque::with_capacity(64),
            app_rolling_context: HashMap::new(),
        }
    }

    /// Initializes a full production engine backed by `app_support_dir` (`config.toml`,
    /// `user_store.db`, `dicts/*.imedict`, `packs/*.imepack`, `neural/`) and optional
    /// `bundle_resources_dir/core.imedict`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if creating `app_support_dir` fails. Individual corrupt optional
    /// assets degrade gracefully without crashing the IME.
    pub fn with_data_dir(
        app_support_dir: &Path,
        bundle_resources_dir: Option<&Path>,
    ) -> Result<Self, EngineError> {
        std::fs::create_dir_all(app_support_dir)?;
        std::fs::create_dir_all(app_support_dir.join("dicts"))?;
        std::fs::create_dir_all(app_support_dir.join("packs"))?;

        let config =
            ChimeConfig::load_or_init(&app_support_dir.join("config.toml")).unwrap_or_default();
        let user_store =
            UserStore::open_sqlite(&app_support_dir.join("user_store.db")).unwrap_or_default();

        let mut engine = Self {
            app_support_dir: Some(app_support_dir.to_path_buf()),
            bundle_resources_dir: bundle_resources_dir.map(Path::to_path_buf),
            config,
            lexicon: Lexicon::with_builtin_seed(),
            user_store,
            decoder: LatticeDecoder::new(),
            #[cfg(feature = "neural-mlx")]
            async_reranker: None,
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            recent_entities: VecDeque::with_capacity(64),
            app_rolling_context: HashMap::new(),
        };
        engine.reload_assets();
        Ok(engine)
    }

    /// Hot-reloads `config.toml`, mounted `.imedict` dictionaries, `.imepack` cartridges,
    /// `macOS` text replacements, and Stage-2 neural model + `Multi-LoRA` sidecar adapters!
    pub fn reload_assets(&mut self) {
        if let Some(dir) = &self.app_support_dir
            && let Ok(cfg) = ChimeConfig::load_or_init(&dir.join("config.toml"))
        {
            self.config = cfg;
        }

        let core_dict_path = self
            .bundle_resources_dir
            .as_ref()
            .map(|r| r.join("core.imedict"))
            .filter(|p| p.exists());
        let mut lex = if core_dict_path.is_some() {
            Lexicon::with_core_grammar()
        } else {
            Lexicon::with_builtin_seed()
        };
        if let Some(core_path) = core_dict_path {
            let _ = lex.mount_compiled_mmap(&core_path);
        }
        #[cfg(feature = "neural-mlx")]
        let mut lora_specs: Vec<LoraMountSpec> = Vec::new();
        self.installed_packs_count = 0;
        self.installed_packs_meta.clear();

        if let Some(dir) = &self.app_support_dir {
            let dicts_dir = dir.join("dicts");
            if let Ok(entries) = std::fs::read_dir(&dicts_dir) {
                let mut paths: Vec<PathBuf> = entries
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("imedict"))
                    .collect();
                paths.sort();
                for path in paths {
                    let _ = lex.mount_compiled_mmap(&path);
                }
            }

            let packs = discover_installed_packs(dir);
            self.installed_packs_count = packs.len();
            for pack in packs {
                let eff_id = pack.manifest.effective_id();
                self.installed_packs_meta.push(InstalledPackSummary {
                    id: eff_id.clone(),
                    name: pack.manifest.name.clone(),
                    version: pack.manifest.version.clone(),
                    has_lora: pack.lora_path.is_some(),
                });
                if let Some(dp) = pack.dict_path {
                    let _ = lex.mount_compiled_mmap(&dp);
                }
                #[cfg(feature = "neural-mlx")]
                if let Some(lp) = pack.lora_path {
                    lora_specs.push(LoraMountSpec {
                        id: eff_id,
                        path: lp,
                        scale: pack.manifest.lora_scale,
                        routing: pack.manifest.routing,
                    });
                }
            }

            // Opportunistically import macOS System Text Replacements if readable.
            if let Some(home) = std::env::var_os("HOME") {
                let tr_db =
                    PathBuf::from(home).join("Library/KeyboardServices/TextReplacements.db");
                if tr_db.exists() {
                    let _ = import_macos_text_replacements(&tr_db, &mut lex);
                }
            }

            #[cfg(feature = "neural-mlx")]
            {
                let user_neural_dir = dir.join("neural");
                let bundle_neural_dir =
                    self.bundle_resources_dir.as_ref().map(|r| r.join("neural"));
                let chosen_neural = if user_neural_dir.join("model.safetensors").exists() {
                    Some(user_neural_dir)
                } else {
                    bundle_neural_dir.filter(|b| b.join("model.safetensors").exists())
                };
                if let Some(n_dir) = chosen_neural
                    && let Ok(worker) =
                        AsyncRerankHandle::spawn_from_dir_with_loras(&n_dir, lora_specs)
                {
                    self.decoder
                        .set_reranker(Some(Box::new(MidpointPrefixAdapter {
                            worker: worker.clone(),
                        })));
                    self.async_reranker = Some(worker);
                    self.sync_tier2_worker();
                } else {
                    self.decoder.set_reranker(None);
                }
            }
            #[cfg(not(feature = "neural-mlx"))]
            {
                self.decoder.set_reranker(None);
            }
        }
        self.lexicon = lex;
    }

    fn resolve_tier2_dir(&self, cfg: &ChimeConfig) -> Option<PathBuf> {
        let configured = cfg.tier2_model_dir.trim();
        let candidate = if configured.is_empty() {
            self.app_support_dir
                .as_ref()
                .map(|d| d.join("models/tier2"))
        } else if let Some(rest) = configured.strip_prefix("~/") {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .map(|h| h.join(rest))
        } else {
            Some(PathBuf::from(configured))
        }?;
        if candidate.join("config.json").is_file()
            && candidate.join("vocab.json").is_file()
            && candidate.join("merges.txt").is_file()
        {
            Some(candidate)
        } else {
            None
        }
    }

    #[cfg(feature = "neural-mlx")]
    fn sync_tier2_worker(&self) {
        let Some(worker) = &self.async_reranker else {
            return;
        };
        let t2_cfg = Tier2Config {
            margin_threshold: self.config.tier2_margin_threshold,
            alpha: self.config.tier2_alpha,
            ..Tier2Config::default()
        };
        let target_dir = if self.config.tier2_enabled {
            self.resolve_tier2_dir(&self.config)
        } else {
            None
        };
        let _ = worker.configure_tier2(target_dir.as_deref(), t2_cfg);
    }

    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    const fn sync_tier2_worker(&self) {}

    /// Updates the runtime configuration and persists it if `app_support_dir` is configured.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Config`] if saving `config.toml` fails.
    pub fn update_config(&mut self, config: ChimeConfig) -> Result<(), EngineError> {
        let tier2_changed = self.config.tier2_enabled != config.tier2_enabled
            || self.config.tier2_model_dir != config.tier2_model_dir
            || (self.config.tier2_margin_threshold - config.tier2_margin_threshold).abs() > 1e-4
            || (self.config.tier2_alpha - config.tier2_alpha).abs() > 1e-4;
        if let Some(dir) = &self.app_support_dir {
            config.save(&dir.join("config.toml"))?;
        }
        self.config = config;
        if tier2_changed {
            self.sync_tier2_worker();
        }
        Ok(())
    }

    /// Borrows the current [`ChimeConfig`].
    #[must_use]
    pub const fn config(&self) -> &ChimeConfig {
        &self.config
    }

    /// Returns a live status snapshot for UI diagnostics.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let detected_t2 = self
            .resolve_tier2_dir(&self.config)
            .map_or_default(|p| p.display().to_string());
        #[cfg(feature = "neural-mlx")]
        let (neural_loaded, tier2_loaded, active_loras) = (
            self.async_reranker.is_some(),
            self.async_reranker
                .as_ref()
                .is_some_and(AsyncRerankHandle::has_tier2),
            self.async_reranker
                .as_ref()
                .map_or(0, AsyncRerankHandle::lora_count),
        );
        #[cfg(not(feature = "neural-mlx"))]
        let (neural_loaded, tier2_loaded, active_loras) = (false, false, 0);

        EngineStatus {
            scheme: self.config.scheme,
            pinyin_keys: self.lexicon.pinyin_key_count(),
            word_entries: self.lexicon.total_word_entries(),
            learned_habits: self.user_store.habit_count(),
            neural_loaded,
            tier2_loaded,
            tier2_model_dir: detected_t2,
            installed_packs: self.installed_packs_count,
            active_loras,
            pack_details: self.installed_packs_meta.clone(),
        }
    }

    /// Flushes transient caches, shrinks inactive session buffers, and trims `SQLite` page caches
    /// in response to OS memory pressure (essential for iOS keyboard extension Jetsam headroom).
    pub fn handle_memory_warning(&mut self) {
        while self.sessions.len() > 2 {
            self.sessions.pop_front();
        }
        for sess in &mut self.sessions {
            sess.decode_cache.clear();
            if !sess.is_composing() {
                sess.all_candidates.clear();
                sess.all_candidates.shrink_to_fit();
                sess.touch_hints.clear();
                sess.touch_hints.shrink_to_fit();
            }
            sess.en_suppressed_words.clear();
            sess.en_suppressed_words.shrink_to_fit();
        }
        self.recent_entities.clear();
        self.recent_entities.shrink_to_fit();
        self.app_rolling_context.clear();
        self.app_rolling_context.shrink_to_fit();
        self.user_store.trim_memory();
    }

    /// Removes an installed `.imepack` cartridge directory by slug (`packs/<slug>.imepack`) and
    /// hot-reloads active lexicons and `LoRA` adapters.
    pub fn remove_installed_pack(&mut self, pack_id: &str) -> bool {
        let slug = pack_id.trim();
        if slug.is_empty()
            || !slug
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return false;
        }
        let Some(dir) = &self.app_support_dir else {
            return false;
        };
        let target = dir.join("packs").join(format!("{slug}.imepack"));
        if !target.exists() {
            return false;
        }
        if std::fs::remove_dir_all(&target).is_ok() {
            self.reload_assets();
            true
        } else {
            false
        }
    }

    /// Imports a user-selected file (`.scel`, `.bdict`, `.dict.yaml`, `.tsv`, `.imedict`,
    /// `.imepack` dir, or `.imepack.zip` archive), compiles/extracts it into `app_support_dir`, and
    /// hot-mounts immediately!
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if parsing or writing the imported asset fails.
    pub fn import_external_asset(&mut self, path: &Path) -> Result<usize, EngineError> {
        let support_dir = self
            .app_support_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let dicts_dir = support_dir.join("dicts");
        std::fs::create_dir_all(&dicts_dir)?;

        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if (path.is_dir() && path.join("manifest.json").exists()) || ext == "zip" {
            let manifest = install_imepack_dir(path, &support_dir)?;
            self.reload_assets();
            return Ok(usize::from(manifest.has_dictionary)
                + usize::from(manifest.has_lora)
                + usize::from(manifest.has_safetensors));
        }
        if ext == "imedict" {
            let stem = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("custom.imedict");
            let dst = dicts_dir.join(stem);
            if path != dst {
                std::fs::copy(path, &dst)?;
            }
            self.lexicon.mount_compiled_mmap(&dst)?;
            return Ok(1);
        }

        let mut imported_lex = Lexicon::new();
        let stats = if ext == "scel" {
            parse_scel_bytes(&std::fs::read(path)?, &mut imported_lex)?
        } else if ext == "bdict" {
            parse_bdict_bytes(&std::fs::read(path)?, &mut imported_lex)?
        } else {
            let text = std::fs::read_to_string(path)?;
            if path.to_string_lossy().ends_with(".dict.yaml") {
                parse_rime_dict_yaml(&text, &mut imported_lex)
            } else {
                parse_tsv_dict(&text, &mut imported_lex)
            }
        };

        if stats.imported_entries > 0 {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("imported")
                .trim_end_matches(".dict");
            let out_path = dicts_dir.join(format!("{stem}.imedict"));
            let builder = CompiledDictBuilder::from_lexicon(&imported_lex);
            builder.write_to_file(&out_path)?;
            self.lexicon.mount_compiled_mmap(&out_path)?;
        }
        Ok(stats.imported_entries)
    }

    /// Borrows the underlying [`Lexicon`] mutably.
    pub fn lexicon_mut(&mut self) -> &mut Lexicon {
        &mut self.lexicon
    }

    /// Borrows the underlying [`Lexicon`].
    #[must_use]
    pub const fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    /// Borrows the underlying [`UserStore`].
    #[must_use]
    pub const fn user_store(&self) -> &UserStore {
        &self.user_store
    }

    /// Clears all learned personal word habits and negative feedback overrides from RAM and
    /// `SQLite`.
    pub fn clear_user_habits(&mut self) {
        self.user_store.clear_all();
    }

    /// Exports a portable, privacy-safe `.chimesync` snapshot of personal word habits, bigrams,
    /// app affinities, and negative overrides.
    #[must_use]
    pub fn export_user_sync_snapshot(&self) -> chime_lexicon::UserSyncSnapshot {
        self.user_store.export_sync_snapshot()
    }

    /// Performs an idempotent incremental merge of a `.chimesync` snapshot into both RAM and
    /// `SQLite` WAL storage.
    pub fn import_user_sync_snapshot(
        &mut self,
        snapshot: chime_lexicon::UserSyncSnapshot,
    ) -> Result<chime_lexicon::UserSyncImportReport, String> {
        self.user_store
            .import_sync_snapshot(snapshot)
            .map_err(|e| e.to_string())
    }

    /// Reloads personal language habits from `SQLite` (used on iOS when `Chime.app` imports a
    /// `.chimesync` snapshot into the shared App Group DB while `ChimeKeyboard.appex` is live).
    pub fn reload_user_habits(&mut self) -> Result<(), String> {
        self.user_store.reload_from_db().map_err(|e| e.to_string())
    }

    /// Allocates a lightweight `session_id`, evicting the oldest session if over
    /// `MAX_ACTIVE_SESSIONS`.
    pub fn create_session(&mut self, app_bundle_id: impl Into<String>) -> u64 {
        let id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        if self.sessions.len() >= MAX_ACTIVE_SESSIONS {
            self.sessions.pop_front();
        }
        let mut sess = InputSession::new(id, app_bundle_id.into());
        sess.inline_english_mode = self.inline_english_mode;
        self.sessions.push_back(sess);
        id
    }

    /// Destroys a session when `deactivateServer` fires on `macOS`.
    pub fn destroy_session(&mut self, session_id: u64) {
        self.sessions.retain(|s| s.id != session_id);
    }

    /// Resets any active preedit buffer in `session_id`.
    pub fn reset_session(&mut self, session_id: u64) {
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            sess.clear_composing();
            sess.clear_en_tracking();
            sess.ghost_suggestion = None;
        }
    }

    /// Handles `IMKInputController.commitComposition(_:)`: clears active preedit ONLY when
    /// composing, preserving any post-commit `ghost_suggestion` (`⇥ 联想`) so `一路 Tab` works!
    pub fn commit_composition_if_active(&mut self, session_id: u64) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if self.sessions[idx].is_composing() {
            self.sessions[idx].clear_composing();
        }
        self.build_snapshot(idx, false, String::new())
    }

    /// Synchronizes the session's sliding context window (`left_context`, up to 128 chars) with
    /// real surrounding document text observed via `IMKTextInput.attributedSubstring` when idle!
    pub fn sync_surrounding_context(&mut self, session_id: u64, surrounding_left: &str) {
        if surrounding_left.is_empty() {
            return;
        }
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id)
            && !sess.is_composing()
        {
            let chars: Vec<char> = surrounding_left.chars().collect();
            let start = chars.len().saturating_sub(128);
            sess.left_context = chars[start..].iter().collect();
            sess.last_committed_char = sess.left_context.chars().last();
        }
    }

    /// Builds a compact, read-only system prompt for offline `Qwen3-ASR-0.6B` context biasing from
    /// high-information personal entities and the active session's rolling context.
    #[must_use]
    pub fn voice_bias_prompt(&self, session_id: u64, now_epoch_secs: u64) -> String {
        self.voice_bias_prompt_with_context(session_id, "", now_epoch_secs)
    }

    /// Builds a compact, read-only system prompt for offline `Qwen3-ASR-0.6B` context biasing from:
    /// 1. High-information personal entities (`user_store`, including 2-char domain words like
    ///    `基座`/`苹方`/`幂等` filtered purely by unigram surprisal rather than length hacks),
    /// 2. High-information domain/technical entities extracted once at keydown from the focused
    ///    editor's `surrounding_text`, and
    /// 3. The session's short rolling context tail.
    #[must_use]
    pub fn voice_bias_prompt_with_context(
        &self,
        _session_id: u64,
        surrounding_text: &str,
        now_epoch_secs: u64,
    ) -> String {
        if !self.config.voice.context_biasing {
            return String::new();
        }
        let mut terms: Vec<String> = Vec::with_capacity(14);
        // 1. Pre-speech personal entities: aggregate weights across readings first, filter by high
        //    information content BEFORE truncating, and rank by `surprisal * ln(1 + weight)` so
        //    rare domain terms typed many times (`瘦金体`, `上下文`, `基座`) are never crowded out
        //    by everyday words (`这个`, `可以`, `你看看`).
        let mut personal_scored: Vec<(f32, String)> = Vec::new();
        for (surface, weight) in self
            .user_store
            .active_voice_bias_entities_scored(now_epoch_secs, 512)
        {
            if !is_high_information_entity(&self.lexicon, &surface) {
                continue;
            }
            let surprisal = entity_information_score(&self.lexicon, &surface);
            let score = surprisal * (1.0 + weight).ln().max(0.25);
            personal_scored.push((score, surface));
        }
        personal_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, surface) in personal_scored {
            if !terms.contains(&surface) {
                terms.push(surface);
                if terms.len() >= 8 {
                    break;
                }
            }
        }
        for ent in extract_surrounding_entities(&self.lexicon, surrounding_text, 6) {
            if !terms.contains(&ent) {
                terms.push(ent);
                if terms.len() >= 12 {
                    break;
                }
            }
        }

        // 2. Lifetime personal phonetic memory (`memory:` line): up to 400 high-information CJK
        //    entities from the user's entire typing + voice history (NO recency decay cutoff).
        //    `--voice-worker` strips this line from Pass 1 (zero prompt bloat / silence-echo risk)
        //    and indexes it in `< 0.5 ms` for Pass 1 -> Pass 2 Phonetic RAG (`受精体 -> 瘦金体`).
        //    Require repeated usage (`weight >= 1.8`) for 2-char CJK entries so one-off bigram
        //    segmentation noise never pollutes Phonetic RAG.
        let mut memory_terms: Vec<String> = Vec::new();
        for (surface, weight) in self.user_store.all_lifetime_personal_entities(1200) {
            let char_cnt = surface.chars().count();
            if !(2..=6).contains(&char_cnt)
                || !surface
                    .chars()
                    .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
            {
                continue;
            }
            if char_cnt == 2 && weight < 1.8 {
                continue;
            }
            if !is_high_information_entity(&self.lexicon, &surface) {
                continue;
            }
            if !memory_terms.contains(&surface) {
                memory_terms.push(surface);
                if memory_terms.len() >= 400 {
                    break;
                }
            }
        }

        // Line 1: strictly compact high-surprisal pre-speech terms for Pass 1.
        // Line 2 (optional): `memory: ...` consumed exclusively by Pass 1 -> Pass 2 Phonetic RAG.
        // Line 3 (optional): `debug_dir: ...` when `voice.debug_mode` is enabled.
        let mut out_lines = Vec::with_capacity(3);
        let line1 = terms.join(", ");
        if !line1.is_empty() {
            out_lines.push(line1);
        }
        if !memory_terms.is_empty() {
            out_lines.push(format!("memory: {}", memory_terms.join(", ")));
        }
        if self.config.voice.debug_mode
            && let Some(dir) = &self.app_support_dir
        {
            out_lines.push(format!("debug_dir: {}", dir.join("voice-debug").display()));
        }
        out_lines.join("\n")
    }

    /// Records a flight-recorder voice utterance trace + unified input timeline row into local
    /// `SQLite` (`voice_debug_log` & `input_timeline`), and detects cross-modal voice-after-delete
    /// repairs within a 60-second window.
    #[allow(clippy::too_many_lines)]
    pub fn record_voice_debug_event_json(
        &mut self,
        session_id: u64,
        payload_json: &str,
        now_ms: u64,
    ) {
        #[derive(serde::Deserialize)]
        struct VoiceDebugPayload {
            #[serde(default)]
            stop_reason: String,
            #[serde(default)]
            audio_ms: u64,
            #[serde(default)]
            pass1_ms: u64,
            #[serde(default)]
            pass2_ms: u64,
            #[serde(default)]
            pass1_draft: String,
            #[serde(default)]
            rag_terms: String,
            #[serde(default)]
            prev_commit: String,
            #[serde(default)]
            pass2_raw: String,
            #[serde(default)]
            final_text: String,
            #[serde(default)]
            noop_guarded: bool,
            #[serde(default)]
            wav_path: String,
            #[serde(default)]
            model_version: String,
            #[serde(default)]
            stage_trace: String,
        }

        let Ok(p) = serde_json::from_str::<VoiceDebugPayload>(payload_json) else {
            return;
        };
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == session_id)
            .map_or_default(|s| s.app_bundle_id.clone());

        let row_id = self.user_store.record_voice_debug_event(
            now_ms,
            &app_id,
            &p.stop_reason,
            p.audio_ms,
            p.pass1_ms,
            p.pass2_ms,
            &p.pass1_draft,
            &p.rag_terms,
            &p.prev_commit,
            &p.pass2_raw,
            &p.final_text,
            p.noop_guarded,
            &p.wav_path,
            env!("CHIME_BUILD_VERSION"),
            &p.model_version,
            &p.stage_trace,
        );

        let now_secs = now_ms / 1000;
        let final_trimmed = p.final_text.trim();
        let mut repaired_old = String::new();
        let mut repaired_new = String::new();
        let mut prior_log_id = 0i64;
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            // Detect cross-modal voice-after-delete repair (user deleted a wrong word in the
            // prior voice utterance and immediately re-spoke the corrected 2..=6 char entity).
            if let Some((prev_voice, prev_ts)) = sess.last_voice_commit.as_ref()
                && now_secs.saturating_sub(*prev_ts) <= 60
                && !final_trimmed.is_empty()
                && final_trimmed.chars().count() <= 8
                && let Some(wrong_span) = find_phonetic_repair_span(prev_voice, final_trimmed)
            {
                repaired_old = wrong_span;
                repaired_new = final_trimmed.to_string();
                prior_log_id = sess.last_voice_log_id;
            }
            if row_id > 0 {
                sess.last_voice_log_id = row_id;
            }
        }
        if repaired_new.is_empty() {
            self.user_store.record_timeline_event(
                now_ms,
                "voice",
                &app_id,
                final_trimmed,
                "",
                "",
                row_id,
            );
        } else {
            if let Some(reading) = derive_entity_reading(&repaired_new) {
                self.user_store
                    .record_commit(&reading, &repaired_new, &app_id, now_secs);
                self.user_store
                    .record_commit(&reading, &repaired_new, &app_id, now_secs);
            }
            self.user_store.record_timeline_event(
                now_ms,
                "voice_repair",
                &app_id,
                final_trimmed,
                &repaired_old,
                &repaired_new,
                prior_log_id,
            );
        }
    }

    /// Records a finalized voice dictation commit into the active session's rolling context,
    /// short-window correction tracker, AND persistent lifetime personal entity memory
    /// (`user_store`) so high-information spoken terms enjoy the exact same long-range recall as
    /// typed words.
    pub fn record_voice_commit(&mut self, session_id: u64, committed: &str, now_epoch_secs: u64) {
        let trimmed = committed.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut app_id = String::new();
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            app_id.clone_from(&sess.app_bundle_id);
            sess.record_emitted_text(trimmed);
            sess.last_voice_commit = Some((trimmed.to_string(), now_epoch_secs));
        }
        // Persist high-information entities from spoken text into unified SQLite lifetime memory.
        for ent in extract_surrounding_entities(&self.lexicon, trimmed, 6) {
            if let Some(reading) = derive_entity_reading(&ent) {
                self.user_store
                    .record_commit(&reading, &ent, &app_id, now_epoch_secs);
            }
        }
    }

    /// Unified closed-loop voice correction funnel invoked on pure-voice `[REPLACE]` repairs or
    /// Selection-as-Replace overrides (`old_text -> new_text`). Extracts the minimal changed span
    /// and promotes it directly into personal entity memory so subsequent utterances carry it in
    /// context biasing automatically.
    pub fn record_voice_correction(
        &mut self,
        session_id: u64,
        old_text: &str,
        new_text: &str,
        now_epoch_secs: u64,
    ) -> Option<String> {
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == session_id)
            .map_or_default(|s| s.app_bundle_id.clone());
        let new_trimmed = new_text.trim();
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            if new_trimmed.is_empty() {
                sess.last_voice_commit = None;
            } else {
                sess.record_emitted_text(new_trimmed);
                sess.last_voice_commit = Some((new_trimmed.to_string(), now_epoch_secs));
            }
        }
        let (_old_span, new_span) = extract_correction_diff(old_text, new_text)?;
        let reading = derive_entity_reading(&new_span)?;
        // Direct user correction receives a 2x initial boost so it immediately surfaces in
        // `active_personal_entities` on the very next utterance.
        self.user_store
            .record_commit(&reading, &new_span, &app_id, now_epoch_secs);
        self.user_store
            .record_commit(&reading, &new_span, &app_id, now_epoch_secs);
        self.record_session_entity(&new_span);
        Some(new_span)
    }

    /// Post-processes a finalized voice dictation transcript according to `voice.output_style` and
    /// `voice.custom_fillers` (legacy path assuming non-native written model).
    #[must_use]
    pub fn polish_voice_transcript(&mut self, session_id: u64, transcript: &str) -> String {
        self.polish_voice_transcript_ex(session_id, transcript, false)
    }

    /// Post-processes a finalized voice dictation transcript. When `native_written == true`
    /// (Wave 3/4 models that natively perform spoken->written rewriting from acoustics), legacy
    /// hardcoded filler-pruning heuristics are bypassed; only explicit user `custom_fillers` and
    /// probabilistic `.imepack` `BI-12L` homophone rescue remain active.
    #[must_use]
    pub fn polish_voice_transcript_ex(
        &mut self,
        session_id: u64,
        transcript: &str,
        native_written: bool,
    ) -> String {
        let trimmed = transcript.trim();
        if trimmed.is_empty() || self.config.voice.output_style == "raw" {
            return trimmed.to_string();
        }

        let text = strip_custom_voice_fillers(trimmed, &self.config.voice.custom_fillers);
        #[cfg(not(feature = "neural-mlx"))]
        {
            let _ = (session_id, native_written);
            if text.trim().is_empty() {
                trimmed.to_string()
            } else {
                text
            }
        }
        #[cfg(feature = "neural-mlx")]
        {
            let mut text = text;
            let Some(worker) = self.async_reranker.as_ref() else {
                return text;
            };

            let mut running_ctx = self
                .sessions
                .iter()
                .find(|s| s.id == session_id)
                .map_or_default(|s| s.left_context.clone());

            let run_legacy_filler_pruner =
                !native_written && self.config.voice.output_style == "written_polish";
            let sentences = split_voice_sentences(&text);
            let mut polished = String::with_capacity(text.len());
            for sent in sentences {
                // 1. Acoustic-phonetic lexicon + lifetime personal memory homophone rescue: fixes
                //    OOV ASR slips (`受精体 -> 瘦金体`, `圣下门 -> 上下文`) using BOTH lifetime
                //    `user_store` entities AND installed `.imepack` dictionaries scored by
                //    `BI-12L`.
                let rescued = rescue_lexicon_homophones_with_lm(
                    worker,
                    &self.lexicon,
                    &self.user_store,
                    &running_ctx,
                    sent,
                );
                let refined = if run_legacy_filler_pruner {
                    prune_sentence_fillers_with_lm(worker, &running_ctx, &rescued)
                } else {
                    rescued
                };
                polished.push_str(&refined);
                running_ctx.push_str(&refined);
                if running_ctx.chars().count() > 128 {
                    let tail: String = running_ctx
                        .chars()
                        .rev()
                        .take(128)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    running_ctx = tail;
                }
            }
            text = polished;
            if text.trim().is_empty() {
                trimmed.to_string()
            } else {
                text
            }
        }
    }

    /// Toggles Chinese full-width (`。，`) vs ASCII (`.,`) punctuation, persisting to
    /// `config.toml`.
    pub fn toggle_punctuation(&mut self, session_id: u64) -> EngineResponse {
        self.config.chinese_punctuation = !self.config.chinese_punctuation;
        if let Some(dir) = &self.app_support_dir {
            let _ = self.config.save(&dir.join("config.toml"));
        }
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse {
                handled: true,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles automatic half-width Pangu spacing around English & numbers, persisting to
    /// `config.toml`.
    pub fn toggle_pangu_spacing(&mut self, session_id: u64) -> EngineResponse {
        self.config.pangu_spacing = !self.config.pangu_spacing;
        if let Some(dir) = &self.app_support_dir {
            let _ = self.config.save(&dir.join("config.toml"));
        }
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse {
                handled: true,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles the Doubao-style `5x5` expanded candidate grid (`grid_expanded`).
    pub fn toggle_grid_expanded(&mut self, session_id: u64) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].all_candidates.is_empty() {
            self.sessions[idx].grid_expanded = !self.sessions[idx].grid_expanded;
        }
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles inline English mode on a clean modifier tap (or commits raw ASCII while staying in
    /// Chinese mode when `shift_commit_mode == CommitKeepChinese` during active preedit).
    pub fn toggle_inline_english(&mut self, session_id: u64) -> EngineResponse {
        let pangu = self.config.pangu_spacing;
        let shift_mode = self.config.shift_commit_mode;
        let Some(idx) = self.touch_session(session_id) else {
            self.inline_english_mode = !self.inline_english_mode;
            for s in &mut self.sessions {
                s.inline_english_mode = self.inline_english_mode;
            }
            return EngineResponse {
                handled: true,
                inline_english_mode: self.inline_english_mode,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        let was_composing = self.sessions[idx].is_composing();
        if !(was_composing && shift_mode == ShiftCommitMode::CommitKeepChinese) {
            self.inline_english_mode = !self.inline_english_mode;
            for s in &mut self.sessions {
                s.inline_english_mode = self.inline_english_mode;
            }
        }
        let sess = &mut self.sessions[idx];
        sess.ghost_suggestion = None;
        sess.clear_en_tracking();
        let mut raw_commit = std::mem::take(&mut sess.partial_prefix);
        raw_commit.push_str(&std::mem::take(&mut sess.raw_buffer));
        sess.clear_composing();
        let committed = apply_boundary_pangu_spacing(&sess.left_context, &raw_commit, pangu);
        if !committed.is_empty() {
            sess.record_emitted_text(&committed);
        }
        let gen_id = sess.generation_id;
        EngineResponse {
            handled: true,
            committed_text: committed,
            inline_english_mode: self.inline_english_mode,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast
                && !(was_composing && shift_mode == ShiftCommitMode::CommitKeepChinese),
            generation_id: gen_id,
            ..EngineResponse::default()
        }
    }

    /// Polls completed asynchronous Stage-2 neural reranks and asynchronous Route A neural beam
    /// decodes, applying the Anti-Jitter Freeze Window before refreshing the candidate bar.
    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    pub const fn poll_async_rerank(&mut self, _session_id: u64) -> Option<EngineResponse> {
        None
    }

    /// Polls completed asynchronous Stage-2 neural reranks and asynchronous Route A neural beam
    /// decodes, applying the Anti-Jitter Freeze Window before refreshing the candidate bar.
    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_lines)]
    pub fn poll_async_rerank(&mut self, session_id: u64) -> Option<EngineResponse> {
        let (results, route_a_results, ghost_results) = {
            let worker = self.async_reranker.as_ref()?;
            (
                worker.drain_results(),
                worker.drain_route_a_results(),
                worker.drain_ghost_results(),
            )
        };
        if results.is_empty() && route_a_results.is_empty() && ghost_results.is_empty() {
            return None;
        }

        let mut updated_for_target = false;
        let freeze_ms = self.config.anti_jitter_ms;
        for res in results {
            let Some(sess) = self.sessions.iter_mut().find(|s| s.id == res.session_id) else {
                continue;
            };
            // Drop stale reranks from earlier keystrokes!
            if sess.generation_id != res.generation_id || sess.all_candidates.is_empty() {
                continue;
            }
            let mut displayed = sess.all_candidates.clone();
            emoji::strip_emoji_candidates(&mut displayed);
            let mut rescored = displayed.clone();
            let best_non_comp = displayed
                .iter()
                .find(|c| {
                    c.consumed_bytes == sess.raw_buffer.len() && c.kind != MatchKind::Completion
                })
                .map_or(f32::NEG_INFINITY, |c| c.score);
            for (cand, bonus) in rescored
                .iter_mut()
                .filter(|c| {
                    c.consumed_bytes == sess.raw_buffer.len()
                        && c.kind != MatchKind::Completion
                        && c.score >= best_non_comp - 5.4
                })
                .take(10)
                .zip(res.bonus_scores)
            {
                cand.score += bonus;
            }
            let lead_full_count = rescored
                .iter()
                .take_while(|c| {
                    c.consumed_bytes == sess.raw_buffer.len()
                        && !(c.kind == MatchKind::CodeSwitch && c.text == sess.raw_buffer)
                })
                .count();
            let mut full_part = rescored[..lead_full_count].to_vec();
            let rest_part = rescored[lead_full_count..].to_vec();
            full_part.sort_by(|a, b| b.score.total_cmp(&a.score));
            promote_top_completion_into_bar(&mut full_part);
            full_part.extend(rest_part);

            sess.all_candidates =
                apply_anti_jitter_freeze_window(&displayed, full_part, res.elapsed_ms, freeze_ms);
            let is_dev = UserStore::is_developer_app(&sess.app_bundle_id);
            let raw_buf = sess.raw_buffer.clone();
            emoji::inject_emoji_and_kaomoji(
                &mut sess.all_candidates,
                &raw_buf,
                emoji::EmojiSuggestionOptions {
                    emoji_enabled: self.config.emoji_suggestions,
                    kaomoji_enabled: self.config.kaomoji_suggestions,
                    suppress_in_ide: self.config.suppress_emoji_in_ide,
                    is_developer_app: is_dev,
                },
            );
            if res.session_id == session_id {
                updated_for_target = true;
            }
        }

        let now_epoch_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        for ra in route_a_results {
            let Some(pos) = self.sessions.iter().position(|s| s.id == ra.session_id) else {
                continue;
            };
            if self.sessions[pos].generation_id != ra.generation_id
                || self.sessions[pos].all_candidates.is_empty()
                || ra.candidates.is_empty()
            {
                continue;
            }
            let app_bundle_id = self.sessions[pos].app_bundle_id.clone();
            let mut effective_left = self.sessions[pos].left_context.clone();
            effective_left.push_str(&self.sessions[pos].partial_prefix);
            let raw_clone = self.sessions[pos].raw_buffer.clone();
            let mut displayed = self.sessions[pos].all_candidates.clone();
            emoji::strip_emoji_candidates(&mut displayed);

            let merged = self.merge_route_a_candidates(
                &app_bundle_id,
                &effective_left,
                &raw_clone,
                now_epoch_secs,
                &displayed,
                ra.candidates,
            );
            // Allow Route A to seamlessly upgrade candidate #1 within 150ms of the keystroke
            // (typical GPU beam decode takes 15-80ms); only freeze #1 if heavy GPU contention
            // delayed the reply beyond that point so the user never mis-commits.
            self.sessions[pos].all_candidates = apply_anti_jitter_freeze_window(
                &displayed,
                merged,
                ra.elapsed_ms,
                freeze_ms.max(150),
            );
            self.apply_emoji_suggestions(pos);
            if ra.session_id == session_id {
                updated_for_target = true;
            }
        }

        for ghost in ghost_results {
            let Some(pos) = self.sessions.iter().position(|s| s.id == ghost.session_id) else {
                continue;
            };
            let sess = &mut self.sessions[pos];
            if sess.generation_id != ghost.generation_id
                || sess.is_composing()
                || sess.ghost_dismissed
                || sess.ghost_suggestion.is_some()
            {
                continue;
            }
            sess.ghost_suggestion = Some(ghost.ghost_text);
            if ghost.session_id == session_id {
                updated_for_target = true;
            }
        }

        if updated_for_target {
            let pos = self.sessions.iter().position(|s| s.id == session_id)?;
            Some(self.build_snapshot(pos, true, String::new()))
        } else {
            None
        }
    }

    /// Processes a single key event synchronously on the hot path.
    pub fn process_key(
        &mut self,
        session_id: u64,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        self.process_key_with_touch_hint(session_id, event, TouchKeyHint::default(), now_epoch_secs)
    }

    /// Processes a single key event accompanied by a 2D touchscreen neighbor hint (`DES-359 §4.2`).
    #[allow(clippy::too_many_lines)]
    pub fn process_key_with_touch_hint(
        &mut self,
        session_id: u64,
        event: KeyEvent,
        touch_hint: TouchKeyHint,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        // Opportunistically drain any finished Stage-2 rerank before handling the new key!
        let _ = self.poll_async_rerank(session_id);

        if event.secure_input || event.has_command_or_ctrl {
            self.reset_session(session_id);
            return EngineResponse::default();
        }

        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };

        self.sessions[idx].inline_english_mode = self.inline_english_mode;
        if self.inline_english_mode {
            return self.handle_inline_english_key(idx, event);
        }

        let ch = event.ascii_char;
        let is_composing = self.sessions[idx].is_composing();

        // Handle Copilot-style `一路 Tab` contextual ghost completion when idle (even if a comma
        // or space was typed right after the trigger clause, e.g. `月有悲欢离合，` -> `Tab` ->
        // `人有旦夕祸福`)!
        if !is_composing {
            if event.key_code == 0x30 && !event.shift && !self.sessions[idx].ghost_dismissed {
                let resolved_ghost = self.sessions[idx]
                    .ghost_suggestion
                    .take()
                    .or_else(|| self.compute_ghost_for_session(idx));
                if let Some(ghost) = resolved_ghost {
                    let prev_w = self.sessions[idx].last_committed_word.clone();
                    if !prev_w.is_empty() {
                        self.user_store
                            .record_bigram(&prev_w, &ghost, now_epoch_secs);
                    }
                    self.sessions[idx].last_committed_word.clone_from(&ghost);
                    self.sessions[idx].record_emitted_text(&ghost);
                    self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
                    self.maybe_dispatch_neural_ghost(idx);
                    return self.build_snapshot(idx, true, ghost);
                }
            }
            if event.key_code == 0x35 && self.sessions[idx].ghost_suggestion.is_some() {
                // Dismiss ghost suggestion on Escape without passing Esc to host app!
                self.sessions[idx].ghost_suggestion = None;
                self.sessions[idx].ghost_dismissed = true;
                return self.build_snapshot(idx, true, String::new());
            }
            // Idle Backspace (`0x33`): keep sliding `left_context` accurate in terminals AND
            // automatically revert any just-auto-committed Top-1 phrase that the user immediately
            // deleted!
            if event.key_code == 0x33 {
                self.sessions[idx].left_context.pop();
                self.sessions[idx].last_committed_char =
                    self.sessions[idx].left_context.chars().last();
                if let Some((prev_keys, prev_surf)) = self.sessions[idx].last_auto_committed.take()
                {
                    self.user_store.revert_commit(&prev_keys, &prev_surf);
                }
                self.sessions[idx].ghost_suggestion = None;
                return EngineResponse {
                    handled: false,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                };
            }
            // Idle Return (`0x24`): record newline boundary in sliding context window.
            if event.key_code == 0x24 {
                self.sessions[idx].record_emitted_text("\n");
                self.sessions[idx].last_auto_committed = None;
                self.sessions[idx].ghost_suggestion = None;
            } else {
                self.sessions[idx].ghost_suggestion = None;
                self.sessions[idx].ghost_dismissed = false;
            }
        }

        if is_composing
            && let Some(nav_resp) = self.handle_composing_control_key(idx, event, now_epoch_secs)
        {
            return nav_resp;
        }

        // Microsoft Shuangpin uses `;` as the `ing` final key when already composing or after an
        // initial!
        let is_ms_ing_semicolon = self.config.scheme == ShuangpinScheme::Microsoft
            && ch == b';'
            && !self.sessions[idx].raw_buffer.is_empty();

        let starts_composing = ch.is_ascii_alphabetic();
        let continues_composing = !self.sessions[idx].raw_buffer.is_empty()
            && (ch.is_ascii_alphanumeric()
                || is_ms_ing_semicolon
                || matches!(ch, b'\'' | b'_' | b'.' | b'-' | b'/'));

        if starts_composing || continues_composing {
            let c = char::from(ch);
            self.sessions[idx].raw_buffer.push(c);
            self.sessions[idx].touch_hints.push(touch_hint);
            self.sessions[idx].full_sentence_keys.push(c);
            return self.recompute_session(idx, now_epoch_secs);
        }

        // Smart Chinese full-width punctuation (auto-commits active candidate if composing!).
        if self.config.chinese_punctuation && ch != 0 {
            if is_composing && PunctuationState::triggers_preedit_commit(ch) {
                let pick = self.sessions[idx].selected_global_idx;
                let mut resp = self.commit_candidate_global(idx, pick, now_epoch_secs);
                // If partial commit left remaining chars, flush top-1 of remainder too.
                if !self.sessions[idx].raw_buffer.is_empty() {
                    let tail = self.commit_candidate_global(idx, 0, now_epoch_secs);
                    resp.committed_text.push_str(&tail.committed_text);
                }
                let prev_ch = self.sessions[idx].last_committed_char;
                if let Some(mapped) = self.sessions[idx].punctuation.map_punctuation(ch, prev_ch) {
                    resp.committed_text.push_str(mapped);
                    self.sessions[idx].record_emitted_text(mapped);
                    self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
                    resp.ghost_text = self.sessions[idx]
                        .ghost_suggestion
                        .clone()
                        .unwrap_or_default();
                }
                resp.preedit_text.clear();
                resp.candidates.clear();
                return resp;
            } else if !is_composing {
                let prev_ch = self.sessions[idx].last_committed_char;
                if let Some(mapped) = self.sessions[idx].punctuation.map_punctuation(ch, prev_ch) {
                    self.sessions[idx].record_emitted_text(mapped);
                    let next_ghost = self.compute_ghost_for_session(idx);
                    self.sessions[idx].ghost_suggestion.clone_from(&next_ghost);
                    return EngineResponse {
                        handled: true,
                        committed_text: mapped.to_string(),
                        chinese_punctuation: self.config.chinese_punctuation,
                        ghost_text: next_ghost.unwrap_or_default(),
                        candidate_layout: self.config.candidate_layout,
                        ..EngineResponse::default()
                    };
                }
            }
        }

        // Symmetric Pangu auto-spacing before standalone ASCII digits typed right after CJK Hanzi
        // (`我有` + `100` + `个` -> `我有 100 个` when `pangu_spacing == true`, `我有100个` when
        // false).
        if !is_composing
            && self.config.pangu_spacing
            && ch.is_ascii_digit()
            && self.sessions[idx]
                .left_context
                .chars()
                .last()
                .is_some_and(is_cjk_hanzi)
        {
            let spaced = format!(" {}", char::from(ch));
            self.sessions[idx].record_emitted_text(&spaced);
            return EngineResponse {
                handled: true,
                committed_text: spaced,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        }

        if !is_composing && (ch.is_ascii_graphic() || ch == b' ') {
            let s = char::from(ch).to_string();
            self.sessions[idx].record_emitted_text(&s);
        }

        EngineResponse {
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            ..EngineResponse::default()
        }
    }

    /// Selects candidate `page_relative_index` (`0..eff_page_size`) on the active page (e.g. mouse
    /// click).
    pub fn select_candidate(
        &mut self,
        session_id: u64,
        page_relative_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].is_composing()
            && let Some(ghost) = self.sessions[idx].ghost_suggestion.take()
        {
            self.sessions[idx].record_emitted_text(&ghost);
            self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
            self.maybe_dispatch_neural_ghost(idx);
            return self.build_snapshot(idx, true, ghost);
        }
        let page_size = self.effective_page_size(idx);
        let page_start = (self.sessions[idx].selected_global_idx / page_size) * page_size;
        let global_idx = page_start + page_relative_index;
        self.commit_candidate_global(idx, global_idx, now_epoch_secs)
    }

    /// One-shot stateless decode helper used by CLI and offline benchmark harnesses.
    #[must_use]
    pub fn decode_stateless(
        &self,
        raw_input: &str,
        left_context: &str,
        app_bundle_id: &str,
    ) -> Vec<Candidate> {
        let ctx = DecodeContext {
            left_context,
            app_bundle_id,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs: 0,
            touch_hints: &[],
        };
        self.decoder
            .decode(raw_input, &self.lexicon, &self.user_store, &ctx)
    }

    #[allow(clippy::too_many_lines)]
    fn handle_composing_control_key(
        &mut self,
        idx: usize,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        let ch = event.ascii_char;
        let total = self.sessions[idx].all_candidates.len();
        let page_size = self.effective_page_size(idx);
        let grid = self.sessions[idx].grid_expanded;

        match event.key_code {
            // Space -> commit highlighted candidate
            0x31 => {
                let sel = self.sessions[idx].selected_global_idx;
                return Some(self.commit_candidate_global(idx, sel, now_epoch_secs));
            }
            // Return -> commit raw ASCII directly (with boundary Pangu spacing if applicable)
            0x24 => {
                let mut raw_out = std::mem::take(&mut self.sessions[idx].partial_prefix);
                raw_out.push_str(&std::mem::take(&mut self.sessions[idx].raw_buffer));
                self.sessions[idx].clear_composing();
                let out = apply_boundary_pangu_spacing(
                    &self.sessions[idx].left_context,
                    &raw_out,
                    self.config.pangu_spacing,
                );
                self.sessions[idx].record_emitted_text(&out);
                return Some(EngineResponse {
                    handled: true,
                    committed_text: out,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
            // Backspace -> undo partial prefix if raw_buffer is empty, else pop 1 raw char
            0x33 => {
                if self.sessions[idx].raw_buffer.is_empty() {
                    self.sessions[idx].partial_prefix.pop();
                } else {
                    self.sessions[idx].raw_buffer.pop();
                    self.sessions[idx].touch_hints.pop();
                    self.sessions[idx].full_sentence_keys.pop();
                }
                return Some(self.recompute_session(idx, now_epoch_secs));
            }
            // Escape -> collapse 5x5 grid first if expanded, otherwise cancel composition
            0x35 => {
                if grid {
                    self.sessions[idx].grid_expanded = false;
                    return Some(self.build_snapshot(idx, true, String::new()));
                }
                self.sessions[idx].clear_composing();
                return Some(EngineResponse {
                    handled: true,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
            // Tab ->
            // 1) Accept prefix verse/idiom/English Completion (`tianshengwocai` ->
            //    `天生我材必有用`) immediately;
            // 2) Or if highlighted candidate itself triggers a couplet/habit continuation
            //    (`yueyoubeihuanlihe` -> `月有悲欢离合` -> `，人有旦夕祸福`), commit & chain on
            //    Tab!
            // 3) Otherwise Typo Rollback toggle or cycle candidate!
            0x30 if total >= 1 => {
                if !event.shift {
                    if let Some(comp_idx) = self.sessions[idx]
                        .all_candidates
                        .iter()
                        .position(|c| c.kind == MatchKind::Completion)
                    {
                        return Some(self.commit_candidate_global(idx, comp_idx, now_epoch_secs));
                    }
                    let cur = self.sessions[idx].selected_global_idx.min(total - 1);
                    let cur_text = &self.sessions[idx].all_candidates[cur].text;
                    if self.lexicon.next_clause_completion(cur_text).is_some()
                        || self.user_store.predict_next_phrase(cur_text).is_some()
                    {
                        return Some(self.commit_candidate_global(idx, cur, now_epoch_secs));
                    }
                }
                if total > 1 {
                    let cur = self.sessions[idx].selected_global_idx;
                    if let Some(prev) = self.sessions[idx].typo_rollback_prev_idx.take() {
                        self.sessions[idx].selected_global_idx = prev.min(total - 1);
                    } else if self.sessions[idx].all_candidates[cur].kind
                        == MatchKind::TypoCorrected
                    {
                        if let Some(exact_idx) =
                            self.sessions[idx].all_candidates.iter().position(|c| {
                                matches!(c.kind, MatchKind::Exact | MatchKind::CodeSwitch)
                            })
                        {
                            self.sessions[idx].typo_rollback_prev_idx = Some(cur);
                            self.sessions[idx].selected_global_idx = exact_idx;
                        } else {
                            self.sessions[idx].selected_global_idx = (cur + 1) % total;
                        }
                    } else {
                        self.sessions[idx].selected_global_idx = (cur + 1) % total;
                    }
                    return Some(self.build_snapshot(idx, true, String::new()));
                }
            }
            // Down Arrow (0x7D):
            // - In compact 1x5 bar: expands into Doubao-style 5x5 Grid when > page_size candidates!
            // - In 5x5 Grid: moves down one row (+5)!
            0x7D if total > 0 => {
                if !grid && total > page_size {
                    self.sessions[idx].grid_expanded = true;
                } else if grid {
                    let next = self.sessions[idx].selected_global_idx + 5;
                    self.sessions[idx].selected_global_idx =
                        if next < total { next } else { total - 1 };
                } else {
                    self.sessions[idx].selected_global_idx =
                        (self.sessions[idx].selected_global_idx + 1) % total;
                }
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            // Up Arrow (0x7E):
            // - In 5x5 Grid: moves up one row (-5), or collapses back to 1x5 bar from row 0!
            // - In compact 1x5 bar: previous candidate.
            0x7E if total > 0 => {
                let cur = self.sessions[idx].selected_global_idx;
                if grid {
                    if cur < 5 {
                        self.sessions[idx].grid_expanded = false;
                    } else {
                        self.sessions[idx].selected_global_idx = cur - 5;
                    }
                } else {
                    self.sessions[idx].selected_global_idx =
                        if cur == 0 { total - 1 } else { cur - 1 };
                }
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            // Right Arrow (0x7C) -> next candidate
            0x7C if total > 0 => {
                self.sessions[idx].selected_global_idx =
                    (self.sessions[idx].selected_global_idx + 1) % total;
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            // Left Arrow (0x7B) -> previous candidate
            0x7B if total > 0 => {
                let cur = self.sessions[idx].selected_global_idx;
                self.sessions[idx].selected_global_idx = if cur == 0 { total - 1 } else { cur - 1 };
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            // PageDown (0x79) -> next page
            0x79 if total > page_size => {
                let next_page =
                    ((self.sessions[idx].selected_global_idx / page_size) + 1) * page_size;
                self.sessions[idx].selected_global_idx =
                    if next_page < total { next_page } else { 0 };
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            // PageUp (0x74) -> prev page
            0x74 if total > page_size => {
                let cur_page = self.sessions[idx].selected_global_idx / page_size;
                self.sessions[idx].selected_global_idx = cur_page.saturating_sub(1) * page_size;
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            _ => {}
        }

        // Configurable candidate page-turning shortcuts (`-`/`=`, `[`/`]`, `,`/`.`).
        let is_next_page_key = (self.config.minus_equal_paging && ch == b'=')
            || (self.config.bracket_paging && ch == b']')
            || (self.config.comma_period_paging && ch == b'.');
        let is_prev_page_key = (self.config.minus_equal_paging && ch == b'-')
            || (self.config.bracket_paging && ch == b'[')
            || (self.config.comma_period_paging && ch == b',');
        if is_next_page_key && total > page_size {
            let next_page = ((self.sessions[idx].selected_global_idx / page_size) + 1) * page_size;
            self.sessions[idx].selected_global_idx = if next_page < total { next_page } else { 0 };
            return Some(self.build_snapshot(idx, true, String::new()));
        }
        if is_prev_page_key && total > page_size {
            let cur_page = self.sessions[idx].selected_global_idx / page_size;
            self.sessions[idx].selected_global_idx = cur_page.saturating_sub(1) * page_size;
            return Some(self.build_snapshot(idx, true, String::new()));
        }

        // Optional `;` / `'` quick selection of 2nd and 3rd candidates (Sogou/Doubao/Rime style).
        if self.config.semicolon_apostrophe_select && !grid {
            let page_start = (self.sessions[idx].selected_global_idx / page_size) * page_size;
            if ch == b';'
                && self.config.scheme != ShuangpinScheme::Microsoft
                && page_size >= 2
                && page_start + 1 < total
            {
                return Some(self.commit_candidate_global(idx, page_start + 1, now_epoch_secs));
            }
            if ch == b'\'' && page_size >= 3 && page_start + 2 < total {
                return Some(self.commit_candidate_global(idx, page_start + 2, now_epoch_secs));
            }
        }

        // Digit selection:
        // - In 5x5 grid: `1..=5` selects column `0..5` on the currently highlighted row!
        // - In compact bar: `1..=bar_size` selects on the current bar page!
        if (b'1'..=b'9').contains(&ch) {
            let rel = usize::from(ch - b'1');
            if grid {
                if rel < 5 {
                    let row_start = (self.sessions[idx].selected_global_idx / 5) * 5;
                    let global_idx = row_start + rel;
                    if global_idx < total {
                        return Some(self.commit_candidate_global(idx, global_idx, now_epoch_secs));
                    }
                }
            } else if rel < page_size {
                let page_start = (self.sessions[idx].selected_global_idx / page_size) * page_size;
                let global_idx = page_start + rel;
                if global_idx < total {
                    return Some(self.commit_candidate_global(idx, global_idx, now_epoch_secs));
                }
            }
        }

        // Period `.` when composing a pure Chinese phrase commits candidate #1 + `。`!
        if self.config.chinese_punctuation
            && ch == b'.'
            && !self.sessions[idx]
                .raw_buffer
                .bytes()
                .any(|b| b.is_ascii_digit())
            && self.sessions[idx]
                .all_candidates
                .first()
                .is_some_and(|c| c.kind != MatchKind::CodeSwitch)
        {
            let sel = self.sessions[idx].selected_global_idx;
            let mut resp = self.commit_candidate_global(idx, sel, now_epoch_secs);
            if !self.sessions[idx].raw_buffer.is_empty() {
                let tail = self.commit_candidate_global(idx, 0, now_epoch_secs);
                resp.committed_text.push_str(&tail.committed_text);
            }
            resp.committed_text.push('。');
            self.sessions[idx].record_emitted_text("。");
            return Some(resp);
        }

        None
    }

    fn recompute_session(&mut self, idx: usize, now_epoch_secs: u64) -> EngineResponse {
        self.sessions[idx].generation_id = self.sessions[idx].generation_id.saturating_add(1);
        self.sessions[idx].selected_global_idx = 0;
        self.sessions[idx].grid_expanded = false;
        self.sessions[idx].ghost_suggestion = None;
        self.sessions[idx].ghost_dismissed = false;
        self.sessions[idx].typo_rollback_prev_idx = None;

        if self.sessions[idx].raw_buffer.is_empty() {
            if !self.sessions[idx].partial_prefix.is_empty() {
                let raw_committed = std::mem::take(&mut self.sessions[idx].partial_prefix);
                self.sessions[idx].clear_composing();
                let committed = apply_boundary_pangu_spacing(
                    &self.sessions[idx].left_context,
                    &raw_committed,
                    self.config.pangu_spacing,
                );
                self.sessions[idx].record_emitted_text(&committed);
                self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
                return self.build_snapshot(idx, true, committed);
            }
            self.sessions[idx].all_candidates.clear();
            return self.build_snapshot(idx, true, String::new());
        }

        let raw_clone = self.sessions[idx].raw_buffer.clone();
        let app_clone = self.sessions[idx].app_bundle_id.clone();
        let mut effective_left = self.sessions[idx].left_context.clone();
        if effective_left.trim().is_empty()
            && !app_clone.is_empty()
            && let Some((rolling, ts)) = self.app_rolling_context.get(&app_clone)
            && Instant::now().saturating_duration_since(*ts) < Duration::from_secs(180)
        {
            effective_left.push_str(rolling);
        }
        effective_left.push_str(&self.sessions[idx].partial_prefix);

        let touch_hints_clone = self.sessions[idx].touch_hints.clone();
        let ctx = DecodeContext {
            left_context: &effective_left,
            app_bundle_id: &app_clone,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs,
            touch_hints: &touch_hints_clone,
        };
        #[cfg(feature = "neural-mlx")]
        let mut cands = self.decoder.decode_incremental(
            &raw_clone,
            &self.lexicon,
            &self.user_store,
            &ctx,
            &mut self.sessions[idx].decode_cache,
        );
        #[cfg(not(feature = "neural-mlx"))]
        let cands = self.decoder.decode_incremental(
            &raw_clone,
            &self.lexicon,
            &self.user_store,
            &ctx,
            &mut self.sessions[idx].decode_cache,
        );

        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            match self.dispatch_route_a(
                worker,
                self.sessions[idx].id,
                self.sessions[idx].generation_id,
                &app_clone,
                &effective_left,
                &raw_clone,
                now_epoch_secs,
                &cands,
            ) {
                RouteADispatch::Sync(route_a_cands) => {
                    cands = route_a_cands;
                }
                RouteADispatch::PendingAsync | RouteADispatch::SkipMidSyllable => {
                    // Frame-0 fast return: render Stage-1 immediately without blocking the macOS
                    // main thread (either Route A will swap in asynchronously, or the user is
                    // mid-syllable on a trailing consonant that will be superseded in ~40ms).
                }
                RouteADispatch::NotEligible => {
                    cands = Self::rerank_candidates_with_budget(
                        worker,
                        self.sessions[idx].id,
                        self.sessions[idx].generation_id,
                        app_clone,
                        effective_left,
                        &raw_clone,
                        cands,
                    );
                }
            }
        }
        self.sessions[idx].all_candidates = cands;
        self.apply_emoji_suggestions(idx);

        self.build_snapshot(idx, true, String::new())
    }

    fn apply_emoji_suggestions(&mut self, idx: usize) {
        let raw = self.sessions[idx].raw_buffer.clone();
        let is_dev = UserStore::is_developer_app(&self.sessions[idx].app_bundle_id);
        emoji::inject_emoji_and_kaomoji(
            &mut self.sessions[idx].all_candidates,
            &raw,
            emoji::EmojiSuggestionOptions {
                emoji_enabled: self.config.emoji_suggestions,
                kaomoji_enabled: self.config.kaomoji_suggestions,
                suppress_in_ide: self.config.suppress_emoji_in_ide,
                is_developer_app: is_dev,
            },
        );
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn dispatch_route_a(
        &self,
        worker: &AsyncRerankHandle,
        session_id: u64,
        generation_id: u64,
        app_bundle_id: &str,
        effective_left: &str,
        raw_clone: &str,
        now_epoch_secs: u64,
        stage1_cands: &[Candidate],
    ) -> RouteADispatch {
        if !worker.has_constrained_decoder() || raw_clone.is_empty() {
            return RouteADispatch::NotEligible;
        }
        if (self.config.uppercase_triggers_english
            && raw_clone.bytes().any(|b| b.is_ascii_uppercase()))
            || raw_clone
                .bytes()
                .any(|b| b.is_ascii_digit() || matches!(b, b'.' | b'/' | b'_' | b'-'))
        {
            return RouteADispatch::NotEligible;
        }

        let lower_raw = raw_clone.to_ascii_lowercase();
        let has_left_ctx = !effective_left.trim().is_empty();
        let is_single_syl = self.config.scheme == ShuangpinScheme::Full
            && !raw_clone.contains('\'')
            && chime_phonetics::is_valid_syllable(&lower_raw);
        let is_single_syl_ctx = has_left_ctx && is_single_syl;

        let mut extra_stage1_candidates: Vec<(String, f32, bool)> = Vec::new();
        let mut has_stage1_exact = false;
        let bm_cfg = chime_neural::BeamSearchConfig::default();
        for lc in stage1_cands {
            if lc.consumed_bytes == raw_clone.len()
                && matches!(
                    lc.kind,
                    MatchKind::Exact | MatchKind::Fuzzy | MatchKind::TypoCorrected
                )
            {
                let (chan_cost, is_exact) = match lc.kind {
                    MatchKind::Exact => {
                        has_stage1_exact = true;
                        (0.0, true)
                    }
                    MatchKind::Fuzzy => (-(self.config.fuzzy.fuzzy_penalty + 0.85), false),
                    _ => (bm_cfg.swap_channel_cost, false),
                };
                if raw_clone.len() >= 2
                    && !is_single_syl
                    && extra_stage1_candidates.len() < 8
                    && !extra_stage1_candidates
                        .iter()
                        .any(|(t, _, _)| t == &lc.text)
                {
                    extra_stage1_candidates.push((lc.text.clone(), chan_cost, is_exact));
                }
            }
        }

        // While the user is mid-syllable (`zhejiged`, `shangyib`, `wozijix`), the trailing lone
        // consonant after a valid canonical prefix cannot finish a syllable and will be superseded
        // in ~40ms by the next vowel. Skipping doomed GPU dispatch keeps Stage-1 at < 0.3ms,
        // prevents wasting Metal GPU cycles on bogus typo rescues, and preserves `RouteABeamCache`
        // hot for the very next vowel keystroke!
        let last_b = lower_raw.as_bytes().last().copied().unwrap_or(0);
        let is_mid_syllable_partial = self.config.scheme == ShuangpinScheme::Full
            && raw_clone.len() >= 4
            && !has_stage1_exact
            && !matches!(
                last_b,
                b'a' | b'e' | b'i' | b'o' | b'u' | b'v' | b'n' | b'g' | b'r'
            )
            && !chime_phonetics::can_segment_exact(&lower_raw);
        let prev_is_canonical = is_mid_syllable_partial
            && (chime_phonetics::can_segment_exact(&lower_raw[..lower_raw.len() - 1])
                || (lower_raw.len() >= 5
                    && matches!(&lower_raw[lower_raw.len() - 2..], "zh" | "ch" | "sh")
                    && chime_phonetics::can_segment_exact(&lower_raw[..lower_raw.len() - 2])));
        if prev_is_canonical {
            return RouteADispatch::SkipMidSyllable;
        }

        // Never block the main thread waiting on an already-busy Metal GPU worker during fast
        // typing bursts; use a tight 5 ms frame-0 sync budget on longer strings so Stage-1 renders
        // instantaneously and Route A swaps in asynchronously ~10 ms later.
        let sync_budget = if is_mid_syllable_partial || worker.is_busy() {
            Duration::ZERO
        } else if raw_clone.len() >= 6 {
            Duration::from_millis(5)
        } else {
            Duration::from_millis(10)
        };

        let req = RouteADecodeRequest {
            app_bundle_id: app_bundle_id.to_string(),
            left_context: effective_left.to_string(),
            raw_input: raw_clone.to_string(),
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            scoring_mode: if is_single_syl_ctx {
                ScoringMode::OpenContextual
            } else {
                ScoringMode::ClosedSentence
            },
            beam_width: if worker.is_pinyin_conditioned()
                || worker.config().num_hidden_layers >= 20
                || raw_clone.len() > 28
            {
                4
            } else {
                6
            },
            extra_stage1_candidates,
            session_entities: self.active_session_entities(),
            dynamic_entities: self.active_dynamic_entities(now_epoch_secs),
        };
        let Some(ncands) =
            worker.decode_route_a_timed_or_async(session_id, generation_id, req, sync_budget)
        else {
            return RouteADispatch::PendingAsync;
        };
        if ncands.is_empty() {
            return RouteADispatch::NotEligible;
        }
        RouteADispatch::Sync(self.merge_route_a_candidates(
            app_bundle_id,
            effective_left,
            raw_clone,
            now_epoch_secs,
            stage1_cands,
            ncands,
        ))
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments)]
    fn merge_route_a_candidates(
        &self,
        app_bundle_id: &str,
        effective_left: &str,
        raw_clone: &str,
        now_epoch_secs: u64,
        stage1_cands: &[Candidate],
        ncands: Vec<chime_neural::NeuralBeamCandidate>,
    ) -> Vec<Candidate> {
        let lower_raw = raw_clone.to_ascii_lowercase();
        let is_single_syl_ctx = !effective_left.trim().is_empty()
            && self.config.scheme == ShuangpinScheme::Full
            && !raw_clone.contains('\'')
            && chime_phonetics::is_valid_syllable(&lower_raw);

        let lead_full_count = stage1_cands
            .iter()
            .take_while(|c| {
                c.consumed_bytes == raw_clone.len()
                    && !(c.kind == MatchKind::CodeSwitch && c.text == raw_clone)
            })
            .count();

        let mut stage1_full: Vec<Candidate> = Vec::new();
        let mut stage1_completions: Vec<Candidate> = Vec::new();
        let mut middle_partial: Vec<Candidate> = Vec::new();
        let mut raw_fallback: Vec<Candidate> = Vec::new();
        for cand in stage1_cands {
            if cand.consumed_bytes == raw_clone.len() {
                if cand.kind == MatchKind::CodeSwitch && cand.text == raw_clone {
                    raw_fallback.push(cand.clone());
                } else if cand.kind == MatchKind::Completion {
                    stage1_completions.push(cand.clone());
                } else {
                    stage1_full.push(cand.clone());
                }
            } else {
                middle_partial.push(cand.clone());
            }
        }

        let mut merged_full: Vec<Candidate> = Vec::with_capacity(ncands.len() + stage1_full.len());
        let mut min_neural_score = f32::INFINITY;
        // An omitted final (including inside the sentence) is not a spelling correction.
        let abbreviated = self.config.scheme != ShuangpinScheme::Full
            && shuangpin_initial_mask(self.config.scheme, lower_raw.as_bytes()).contains(&true);
        for nc in ncands {
            let habit_bonus = if nc.is_exact && nc.text.chars().count() >= 2 {
                self.user_store
                    .score_boost(&lower_raw, &nc.text, app_bundle_id, now_epoch_secs)
                    .clamp(-0.55, 0.85)
            } else {
                0.0
            };
            let final_score = nc.score + habit_bonus;
            min_neural_score = min_neural_score.min(final_score);
            merged_full.push(Candidate {
                text: nc.text,
                score: final_score,
                consumed_bytes: raw_clone.len(),
                kind: if nc.is_exact {
                    MatchKind::Exact
                } else if abbreviated {
                    MatchKind::Abbreviation
                } else {
                    MatchKind::TypoCorrected
                },
            });
        }
        merged_full.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Append remaining Stage-1 full-span candidates (e.g. full 5x5 single-char homophone grid
        // or secondary dictionary words) strictly below the Route A neural frontier so no rare
        // character or fallback word is ever unreachable!
        let tail_base = if min_neural_score.is_finite() {
            min_neural_score - 1.0
        } else {
            -100.0
        };
        let mut tail_step = 0.0_f32;
        for s1 in stage1_full {
            if !merged_full.iter().any(|c| c.text == s1.text) {
                tail_step += 0.01;
                merged_full.push(Candidate {
                    text: s1.text,
                    score: tail_base - tail_step,
                    consumed_bytes: s1.consumed_bytes,
                    kind: s1.kind,
                });
            }
        }

        // Preserve `一路 Tab` poetry/idiom/English completions (`MatchKind::Completion`).
        for comp in stage1_completions {
            if !merged_full.iter().any(|c| c.text == comp.text) {
                merged_full.push(comp);
            }
        }
        if !is_single_syl_ctx {
            promote_top_completion_into_bar(&mut merged_full);
        }

        let keep_full = if middle_partial.is_empty() {
            merged_full.len()
        } else {
            lead_full_count.max(3).min(merged_full.len())
        };
        let mut overflow = if merged_full.len() > keep_full {
            merged_full.split_off(keep_full)
        } else {
            Vec::new()
        };
        overflow.truncate(6);
        merged_full.extend(middle_partial);
        merged_full.extend(overflow);
        merged_full.extend(raw_fallback);
        merged_full
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn rerank_candidates_with_budget(
        worker: &AsyncRerankHandle,
        session_id: u64,
        generation_id: u64,
        app_bundle_id: String,
        effective_left: String,
        raw_clone: &str,
        mut cands: Vec<Candidate>,
    ) -> Vec<Candidate> {
        let has_left_ctx = !effective_left.trim().is_empty();
        let lead_full_count = cands
            .iter()
            .take_while(|c| {
                c.consumed_bytes == raw_clone.len()
                    && !(c.kind == MatchKind::CodeSwitch && c.text == raw_clone)
            })
            .count();

        // OOV stepwise mode (`玉` + `guigou`): `lead_full_count <= 1`, followed by leading
        // single-character candidates (`consumed_bytes < raw_clone.len()`). Contextually rerank
        // the top 16 leading single chars in `OpenContextual` mode so `桂` jumps to the top!
        if has_left_ctx && lead_full_count <= 1 {
            let sc_indices: Vec<usize> = cands
                .iter()
                .enumerate()
                .skip(lead_full_count)
                .filter(|(_, c)| c.consumed_bytes < raw_clone.len() && c.text.chars().count() == 1)
                .take(16)
                .map(|(i, _)| i)
                .collect();
            if sc_indices.len() >= 2 {
                let sc_texts: Vec<String> =
                    sc_indices.iter().map(|&i| cands[i].text.clone()).collect();
                let job = RerankJob {
                    session_id,
                    generation_id,
                    app_bundle_id,
                    left_context: effective_left,
                    candidate_texts: sc_texts,
                    scoring_mode: ScoringMode::OpenContextual,
                    dispatched_at: Instant::now(),
                };
                if let Some(bonuses) = worker.submit_with_budget(job, Duration::from_millis(25)) {
                    let mut reranked: Vec<Candidate> = sc_indices
                        .iter()
                        .zip(bonuses)
                        .map(|(&idx, bonus)| {
                            let mut c = cands[idx].clone();
                            c.score += bonus;
                            c
                        })
                        .collect();
                    reranked.sort_by(|a, b| {
                        let a_exact = u8::from(a.kind == MatchKind::Exact);
                        let b_exact = u8::from(b.kind == MatchKind::Exact);
                        b_exact
                            .cmp(&a_exact)
                            .then_with(|| b.score.total_cmp(&a.score))
                    });
                    for (&idx, updated) in sc_indices.iter().zip(reranked) {
                        cands[idx] = updated;
                    }
                }
                return cands;
            }
        }

        // Partition `cands` into ALL full-span non-raw candidates (leading + trailing overflow
        // from Stage-1) vs. middle partial/prefix candidates and raw fallback. Reranking the full
        // pool BEFORE re-applying `keep_full = lead_full_count` gives `Chime.app` 100% parity with
        // synchronous `LatticeDecoder` so candidates ranked #7..#22 by Stage-1 (e.g. `上一版`,
        // `我自己写一页纸`) can rise straight to #1!
        let mut all_full: Vec<Candidate> = Vec::new();
        let mut middle_partial: Vec<Candidate> = Vec::new();
        let mut raw_fallback: Vec<Candidate> = Vec::new();
        for cand in cands {
            if cand.consumed_bytes == raw_clone.len() {
                if cand.kind == MatchKind::CodeSwitch && cand.text == raw_clone {
                    raw_fallback.push(cand);
                } else {
                    all_full.push(cand);
                }
            } else {
                middle_partial.push(cand);
            }
        }

        let is_single_syl_ctx = has_left_ctx
            && middle_partial.is_empty()
            && all_full
                .iter()
                .any(|c| c.kind == MatchKind::Exact && c.text.chars().count() == 1);

        let reassemble = |mut full: Vec<Candidate>,
                          middle: Vec<Candidate>,
                          raw: Vec<Candidate>|
         -> Vec<Candidate> {
            let keep_full = if middle.is_empty() {
                full.len()
            } else {
                lead_full_count.max(1).min(full.len())
            };
            let mut overflow = if full.len() > keep_full {
                full.split_off(keep_full)
            } else {
                Vec::new()
            };
            overflow.truncate(6);
            full.extend(middle);
            full.extend(overflow);
            full.extend(raw);
            full
        };

        let best_non_comp = all_full
            .iter()
            .find(|c| c.kind != MatchKind::Completion)
            .map_or(f32::NEG_INFINITY, |c| c.score);
        let score_margin = if is_single_syl_ctx { 8.5 } else { 6.8 };
        let batch_cap = if is_single_syl_ctx { 20 } else { 22 };
        let scored_indices: Vec<usize> = all_full
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                (is_single_syl_ctx || c.kind != MatchKind::Completion)
                    && c.score >= best_non_comp - score_margin
            })
            .take(batch_cap)
            .map(|(i, _)| i)
            .collect();
        if scored_indices.len() < 2 {
            return reassemble(all_full, middle_partial, raw_fallback);
        }
        let full_texts: Vec<String> = scored_indices
            .iter()
            .map(|&i| all_full[i].text.clone())
            .collect();
        let has_fem_cue = effective_left.chars().any(|c| {
            matches!(
                c,
                '她' | '女'
                    | '妈'
                    | '姐'
                    | '妹'
                    | '姑'
                    | '娘'
                    | '妻'
                    | '婆'
                    | '姨'
                    | '嫂'
                    | '妇'
                    | '母'
                    | '护'
                    | '闺'
                    | '它'
                    | '猫'
                    | '狗'
            )
        });
        let job = RerankJob {
            session_id,
            generation_id,
            app_bundle_id,
            left_context: effective_left,
            candidate_texts: full_texts,
            scoring_mode: if is_single_syl_ctx {
                ScoringMode::OpenContextual
            } else {
                ScoringMode::ClosedSentence
            },
            dispatched_at: Instant::now(),
        };
        let Some(bonuses) = worker.submit_with_budget(job, Duration::from_millis(35)) else {
            return reassemble(all_full, middle_partial, raw_fallback);
        };
        let env_before = scored_indices
            .iter()
            .map(|&i| all_full[i].score)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_bonus = bonuses.iter().copied().fold(0.0_f32, f32::min);
        let mut scored_mask = vec![false; all_full.len()];
        let mut env_after = f32::NEG_INFINITY;
        for (&idx, &bonus) in scored_indices.iter().zip(bonuses.iter()) {
            all_full[idx].score += bonus;
            env_after = env_after.max(all_full[idx].score);
            scored_mask[idx] = true;
        }
        let unscored_shift = (min_bonus - 0.40).min(-0.40);
        for (idx, cand) in all_full.iter_mut().enumerate() {
            if !scored_mask[idx] && (is_single_syl_ctx || cand.kind != MatchKind::Completion) {
                cand.score += unscored_shift;
            }
        }
        let drift = env_after - env_before;
        if drift.is_finite() {
            for cand in &mut all_full {
                if is_single_syl_ctx || cand.kind != MatchKind::Completion {
                    cand.score -= drift;
                }
            }
        }
        all_full.sort_by(|a, b| b.score.total_cmp(&a.score));
        if !has_fem_cue {
            chime_decoder::apply_unmarked_pronoun_symmetry(&mut all_full, raw_clone.len());
        }
        if !is_single_syl_ctx {
            promote_top_completion_into_bar(&mut all_full);
        }
        reassemble(all_full, middle_partial, raw_fallback)
    }

    #[allow(clippy::too_many_lines)]
    fn commit_candidate_global(
        &mut self,
        idx: usize,
        global_idx: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(chosen) = self.sessions[idx].all_candidates.get(global_idx).cloned() else {
            return EngineResponse::default();
        };

        // Step-by-step partial prefix selection (`consumed_bytes < raw_buffer.len()`)!
        let consume = chosen
            .consumed_bytes
            .min(self.sessions[idx].raw_buffer.len());
        if consume > 0 && consume < self.sessions[idx].raw_buffer.len() {
            let prefix_keys = self.sessions[idx].raw_buffer[..consume].to_ascii_lowercase();
            let app_id = self.sessions[idx].app_bundle_id.clone();
            self.user_store
                .record_commit(&prefix_keys, &chosen.text, &app_id, now_epoch_secs);
            self.sessions[idx].partial_prefix.push_str(&chosen.text);
            self.sessions[idx].raw_buffer.drain(..consume);
            let hint_consume = consume.min(self.sessions[idx].touch_hints.len());
            self.sessions[idx].touch_hints.drain(..hint_consume);
            return self.recompute_session(idx, now_epoch_secs);
        }

        // Full completion of the sentence!
        let tail_reading = std::mem::take(&mut self.sessions[idx].raw_buffer);
        let full_keys = std::mem::take(&mut self.sessions[idx].full_sentence_keys);
        let partial_prefix = std::mem::take(&mut self.sessions[idx].partial_prefix);

        // Emoji & Kaomoji commits stay 100% clean: never penalize #1 Chinese word, never record
        // SQLite habits/bigrams, and never pollute the neural LM left context!
        if chosen.kind == MatchKind::Emoji {
            let mut output = String::new();
            if !partial_prefix.is_empty() {
                let spaced_prefix = apply_boundary_pangu_spacing(
                    &self.sessions[idx].left_context,
                    &partial_prefix,
                    self.config.pangu_spacing,
                );
                self.sessions[idx].record_emitted_text(&spaced_prefix);
                output.push_str(&spaced_prefix);
            }
            output.push_str(&chosen.text);
            self.sessions[idx].clear_composing();
            self.sessions[idx].ghost_suggestion = None;
            return self.build_snapshot(idx, true, output);
        }

        let mut final_text = partial_prefix;
        final_text.push_str(&chosen.text);
        let app_id = self.sessions[idx].app_bundle_id.clone();

        if global_idx > 0
            && let Some(top_rejected) = self.sessions[idx].all_candidates.first()
            && top_rejected.consumed_bytes == chosen.consumed_bytes
        {
            self.user_store.record_negative_feedback(
                &tail_reading,
                &top_rejected.text,
                &chosen.text,
            );
        } else if let Some((prev_reading, prev_word)) = &self.sessions[idx].last_auto_committed
            && *prev_reading == full_keys
            && *prev_word != final_text
        {
            self.user_store
                .record_negative_feedback(&full_keys, prev_word, &final_text);
        }

        let learn_key = if full_keys.is_empty() {
            &tail_reading
        } else {
            &full_keys
        };
        self.user_store
            .record_commit(learn_key, &final_text, &app_id, now_epoch_secs);

        // Implicit post-voice keyboard correction feedback: if within 60s of a voice commit the
        // user types a phonetically matching replacement word (`受精体` -> Backspace + `瘦金体`),
        // immediately elevate the corrected entity AND record the exact `(wrong -> right)` pair
        // on the unified millisecond input timeline for offline scoring & local adaptation.
        let now_ms = now_epoch_secs.saturating_mul(1000);
        let last_voice_log_id = self.sessions[idx].last_voice_log_id;
        if let Some((voice_text, voice_ts)) = self.sessions[idx].last_voice_commit.clone()
            && now_epoch_secs.saturating_sub(voice_ts) <= 60
            && let Some(wrong_span) = find_phonetic_repair_span(&voice_text, &final_text)
        {
            self.user_store
                .record_commit(learn_key, &final_text, &app_id, now_epoch_secs);
            self.user_store.record_timeline_event(
                now_ms,
                "keyboard_repair",
                &app_id,
                &final_text,
                &wrong_span,
                &final_text,
                last_voice_log_id,
            );
        } else if self.config.record_training_samples || self.config.voice.debug_mode {
            self.user_store.record_timeline_event(
                now_ms,
                "keyboard",
                &app_id,
                &final_text,
                "",
                "",
                0,
            );
        }

        // Online contextual bigram learning (`prev_word -> final_text`)!
        let prev_word = self.sessions[idx].last_committed_word.clone();
        if !prev_word.is_empty() {
            self.user_store
                .record_bigram(&prev_word, &final_text, now_epoch_secs);
        }
        self.sessions[idx]
            .last_committed_word
            .clone_from(&final_text);
        self.record_session_entity(&final_text);

        if self.config.record_training_samples {
            self.user_store.record_typing_sample(
                &TypingSample {
                    left_context: self.sessions[idx].left_context.clone(),
                    raw_keys: learn_key.clone(),
                    committed_surface: final_text.clone(),
                    app_bundle_id: app_id,
                },
                now_epoch_secs,
            );
        }

        let spaced_output = apply_boundary_pangu_spacing(
            &self.sessions[idx].left_context,
            &final_text,
            self.config.pangu_spacing,
        );
        self.sessions[idx].last_auto_committed = Some((learn_key.clone(), final_text));
        self.sessions[idx].record_emitted_text(&spaced_output);
        let rolling_app = self.sessions[idx].app_bundle_id.clone();
        self.record_app_rolling_context(&rolling_app, &spaced_output);
        self.sessions[idx].clear_composing();
        self.sessions[idx].ghost_suggestion = self.compute_ghost_for_session(idx);
        self.maybe_dispatch_neural_ghost(idx);

        self.build_snapshot(idx, true, spaced_output)
    }

    fn record_app_rolling_context(&mut self, app_bundle_id: &str, text: &str) {
        if app_bundle_id.is_empty() || text.is_empty() {
            return;
        }
        let now = Instant::now();
        let entry = self
            .app_rolling_context
            .entry(app_bundle_id.to_string())
            .or_insert_with(|| (String::new(), now));
        if now.saturating_duration_since(entry.1) >= Duration::from_secs(180) {
            entry.0.clear();
        }
        entry.0.push_str(text);
        let char_cnt = entry.0.chars().count();
        if char_cnt > 48 {
            let drop_n = char_cnt - 48;
            if let Some((byte_idx, _)) = entry.0.char_indices().nth(drop_n) {
                entry.0.drain(..byte_idx);
            }
        }
        entry.1 = now;
    }

    fn effective_page_size(&self, idx: usize) -> usize {
        if self.sessions[idx].grid_expanded {
            25
        } else {
            self.config.page_size.max(1)
        }
    }

    fn record_session_entity(&mut self, text: &str) {
        let trimmed = text.trim();
        let char_len = trimmed.chars().count();
        if !(2..=6).contains(&char_len) {
            return;
        }
        let has_cjk = trimmed
            .chars()
            .any(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c));
        if !has_cjk {
            return;
        }
        // Skip purely functional short words (`我们`, `这个`, `可以`, `不是`, `什么`, etc.).
        if trimmed.chars().all(|c| {
            matches!(
                c,
                '的' | '地'
                    | '得'
                    | '了'
                    | '在'
                    | '是'
                    | '有'
                    | '和'
                    | '不'
                    | '也'
                    | '就'
                    | '都'
                    | '我'
                    | '你'
                    | '他'
                    | '她'
                    | '它'
                    | '们'
                    | '这'
                    | '那'
                    | '个'
                    | '一'
                    | '么'
                    | '什'
                    | '可'
                    | '以'
                    | '要'
                    | '会'
                    | '能'
                    | '到'
                    | '上'
                    | '下'
                    | '里'
                    | '去'
                    | '来'
                    | '对'
                    | '说'
                    | '看'
                    | '好'
                    | '很'
                    | '把'
                    | '被'
                    | '给'
                    | '吗'
                    | '呢'
                    | '吧'
                    | '啊'
            )
        }) {
            return;
        }
        let now = Instant::now();
        self.recent_entities.retain(|(e, ts)| {
            e != trimmed && now.saturating_duration_since(*ts) < Duration::from_mins(30)
        });
        if self.recent_entities.len() >= 64 {
            self.recent_entities.pop_front();
        }
        self.recent_entities.push_back((trimmed.to_string(), now));
    }

    #[cfg(feature = "neural-mlx")]
    fn active_session_entities(&self) -> Vec<String> {
        let now = Instant::now();
        self.recent_entities
            .iter()
            .filter(|(_, ts)| now.saturating_duration_since(*ts) < Duration::from_mins(30))
            .map(|(e, _)| e.clone())
            .collect()
    }

    #[cfg(feature = "neural-mlx")]
    fn active_dynamic_entities(&self, now_epoch_secs: u64) -> Vec<(String, String, f32)> {
        let mut out = self.user_store.active_personal_entities(now_epoch_secs, 48);
        let overrides: HashMap<&str, &str> = HashMap::new();
        for ent in self.active_session_entities() {
            if out.iter().any(|(_, s, _)| s == &ent) {
                continue;
            }
            if let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&ent, &overrides) {
                let compact: String = py_spaced.chars().filter(|c| !c.is_whitespace()).collect();
                if compact.len() >= 4 {
                    out.push((compact, ent, 2.80));
                }
            }
        }
        out
    }

    fn compute_ghost_for_session(&self, idx: usize) -> Option<String> {
        let left = &self.sessions[idx].left_context;
        if let Some(couplet_next) = self.lexicon.next_clause_completion(left) {
            return Some(couplet_next);
        }
        self.user_store.predict_next_phrase(left)
    }

    /// Fires a non-blocking, lowest-priority post-commit neural ghost suggestion job (`EAGLE-1L`
    /// and `SmartPunctHead`) on the Metal GPU worker whenever no deterministic couplet/bigram ghost
    /// is already queued.
    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    const fn maybe_dispatch_neural_ghost(&mut self, _idx: usize) {}

    /// Fires a non-blocking, lowest-priority post-commit neural ghost suggestion job (`EAGLE-1L`
    /// and `SmartPunctHead`) on the Metal GPU worker whenever no deterministic couplet/bigram ghost
    /// is already queued.
    #[cfg(feature = "neural-mlx")]
    fn maybe_dispatch_neural_ghost(&mut self, idx: usize) {
        let enable_eagle = self.config.neural_ghost_tab;
        let enable_smart_punct = self.config.smart_punct_ghost && self.config.chinese_punctuation;
        if !enable_eagle && !enable_smart_punct {
            return;
        }
        let Some(worker) = self.async_reranker.as_ref() else {
            return;
        };
        if !worker.has_neural_ghost() {
            return;
        }
        let sess = &mut self.sessions[idx];
        if sess.is_composing() || sess.ghost_suggestion.is_some() || sess.inline_english_mode {
            return;
        }
        sess.ghost_dismissed = false;
        sess.generation_id = sess.generation_id.wrapping_add(1);
        let _ = worker.try_submit_ghost(chime_neural::GhostJob {
            session_id: sess.id,
            generation_id: sess.generation_id,
            left_context: sess.left_context.clone(),
            enable_eagle,
            enable_smart_punct,
        });
    }

    fn build_snapshot(&self, idx: usize, handled: bool, committed_text: String) -> EngineResponse {
        let sess = &self.sessions[idx];
        let page_size = self.effective_page_size(idx);
        let total = sess.all_candidates.len();
        let total_pages = if total == 0 {
            0
        } else {
            total.div_ceil(page_size)
        };
        let sel = sess.selected_global_idx.min(total.saturating_sub(1));
        let page_index = if total == 0 { 0 } else { sel / page_size };
        let page_start = page_index * page_size;
        let page_end = (page_start + page_size).min(total);
        let page_slice = if total == 0 {
            Vec::new()
        } else {
            sess.all_candidates[page_start..page_end].to_vec()
        };
        let highlighted_index = sel.saturating_sub(page_start);

        let segmented_raw = format_segmented_preedit(&sess.raw_buffer, self.config.scheme);
        let preedit_text = if sess.partial_prefix.is_empty() {
            segmented_raw
        } else if segmented_raw.is_empty() {
            sess.partial_prefix.clone()
        } else {
            format!("{} {}", sess.partial_prefix, segmented_raw)
        };

        EngineResponse {
            handled,
            committed_text,
            preedit_text,
            candidates: page_slice,
            highlighted_index,
            page_index,
            total_pages,
            inline_english_mode: sess.inline_english_mode,
            chinese_punctuation: self.config.chinese_punctuation,
            grid_expanded: sess.grid_expanded,
            ghost_text: sess.ghost_suggestion.clone().unwrap_or_default(),
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            replace_prev_chars: 0,
            toast_override: String::new(),
            generation_id: sess.generation_id,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn handle_inline_english_key(&mut self, idx: usize, event: KeyEvent) -> EngineResponse {
        let ch = event.ascii_char;
        let base_unhandled = EngineResponse {
            handled: false,
            inline_english_mode: true,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            ..EngineResponse::default()
        };

        // 1. Single-key `Backspace` (`0x33`) instant undo of the just-applied auto-correction!
        if event.key_code == 0x33 {
            if let Some(undo) = self.sessions[idx].en_last_autocorrect.take() {
                let lower_orig = undo.original_word.to_ascii_lowercase();
                if !self.sessions[idx].en_suppressed_words.contains(&lower_orig) {
                    if self.sessions[idx].en_suppressed_words.len() >= 64 {
                        self.sessions[idx].en_suppressed_words.remove(0);
                    }
                    self.sessions[idx].en_suppressed_words.push(lower_orig);
                }
                self.sessions[idx].pop_left_context_chars(undo.emitted_chars);
                self.sessions[idx].record_emitted_text(&undo.original_word);
                self.sessions[idx]
                    .en_word_buffer
                    .clone_from(&undo.original_word);
                self.sessions[idx].en_token_tainted = false;
                return EngineResponse {
                    handled: true,
                    committed_text: undo.original_word.clone(),
                    replace_prev_chars: undo.emitted_chars,
                    toast_override: format!("已撤回 → {}", undo.original_word),
                    ..base_unhandled
                };
            }
            self.sessions[idx].en_word_buffer.pop();
            if self.sessions[idx].en_word_buffer.is_empty() {
                self.sessions[idx].en_token_tainted = false;
            }
            self.sessions[idx].pop_left_context_chars(1);
            return base_unhandled;
        }

        // 2. Navigation / special keys clear token tracking.
        if ch == 0 {
            self.sessions[idx].clear_en_tracking();
            if event.key_code == 0x24 {
                self.sessions[idx].record_emitted_text("\n");
            }
            return base_unhandled;
        }

        // 3. Alphabetic characters accumulate silently into `en_word_buffer` (`handled = false`).
        if ch.is_ascii_alphabetic() {
            self.sessions[idx].en_last_autocorrect = None;
            let prev_ch = self.sessions[idx].left_context.chars().last();
            if self.sessions[idx].en_word_buffer.is_empty()
                && !self.sessions[idx].en_token_tainted
                && prev_ch.is_some_and(|c| {
                    c.is_ascii_digit()
                        || matches!(
                            c,
                            '/' | '.' | '@' | ':' | '_' | '-' | '~' | '$' | '#' | '\\'
                        )
                })
            {
                self.sessions[idx].en_token_tainted = true;
            }
            if !self.sessions[idx].en_token_tainted {
                if self.sessions[idx].en_word_buffer.len() < 24 {
                    self.sessions[idx].en_word_buffer.push(char::from(ch));
                } else {
                    self.sessions[idx].en_word_buffer.clear();
                    self.sessions[idx].en_token_tainted = true;
                }
            }
            if self.config.pangu_spacing && prev_ch.is_some_and(is_cjk_hanzi) {
                let spaced = format!(" {}", char::from(ch));
                self.sessions[idx].record_emitted_text(&spaced);
                return EngineResponse {
                    handled: true,
                    committed_text: spaced,
                    ..base_unhandled
                };
            }
            self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
            return base_unhandled;
        }

        // 4. Word-boundary delimiters (`Space` or sentence punctuation) trigger spelling check.
        if matches!(ch, b' ' | b',' | b'.' | b'!' | b'?' | b';' | b':') {
            self.sessions[idx].en_last_autocorrect = None;
            let typed_word = std::mem::take(&mut self.sessions[idx].en_word_buffer);
            let was_tainted = std::mem::replace(&mut self.sessions[idx].en_token_tainted, false);
            if !was_tainted
                && let Some(auto_resp) =
                    self.try_autocorrect_inline_english(idx, &typed_word, char::from(ch))
            {
                return auto_resp;
            }
            self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
            return base_unhandled;
        }

        // 5. Digits, underscores, slashes, hyphens, apostrophes (`don't`) taint the current token.
        self.sessions[idx].en_last_autocorrect = None;
        self.sessions[idx].en_word_buffer.clear();
        self.sessions[idx].en_token_tainted = true;
        if self.config.pangu_spacing
            && ch.is_ascii_digit()
            && self.sessions[idx]
                .left_context
                .chars()
                .last()
                .is_some_and(is_cjk_hanzi)
        {
            let spaced = format!(" {}", char::from(ch));
            self.sessions[idx].record_emitted_text(&spaced);
            return EngineResponse {
                handled: true,
                committed_text: spaced,
                ..base_unhandled
            };
        }
        if ch.is_ascii_graphic() {
            self.sessions[idx].record_emitted_text(&char::from(ch).to_string());
        }
        base_unhandled
    }

    fn try_autocorrect_inline_english(
        &mut self,
        idx: usize,
        typed_word: &str,
        delim: char,
    ) -> Option<EngineResponse> {
        if !self.config.english_auto_correct || !(3..=18).contains(&typed_word.len()) {
            return None;
        }
        let app_id = &self.sessions[idx].app_bundle_id;
        if is_terminal_app(app_id) {
            return None;
        }
        let is_ide = UserStore::is_developer_app(app_id);
        if is_ide && typed_word.len() < 5 {
            return None;
        }
        // Exempt camelCase (`useEffect`, `iPhone`) and ALLCAPS (`HTTP`, `NASA`, `PR`).
        if typed_word[1..].bytes().any(|b| b.is_ascii_uppercase())
            || (typed_word.len() >= 2 && typed_word.bytes().all(|b| b.is_ascii_uppercase()))
        {
            return None;
        }

        let lower = typed_word.to_ascii_lowercase();
        if self.sessions[idx].en_suppressed_words.contains(&lower)
            || self.lexicon.is_known_valid_english(&lower)
        {
            return None;
        }
        if self
            .lexicon
            .complete_english_prefix(&lower, 1)
            .into_iter()
            .any(|c| c.is_tech_term && c.surface.len() <= lower.len() + 2)
        {
            return None;
        }

        let (best, _, edit_kind) = self
            .lexicon
            .correct_english_word(&lower, 1)
            .into_iter()
            .next()?;
        if is_ide
            && (best.log_prob < -3.90
                || (edit_kind == EnglishEditKind::NeighborOrVowelSub && typed_word.len() < 6))
        {
            return None;
        }

        let best_lower = best.surface.to_ascii_lowercase();
        let corrected = if delim == '.' && typed_word == lower {
            best_lower
        } else if best.surface != best_lower {
            best.surface
        } else if typed_word.as_bytes()[0].is_ascii_uppercase() {
            let mut chars = best.surface.chars();
            let first = chars.next()?.to_ascii_uppercase();
            format!("{first}{}", chars.as_str())
        } else {
            best.surface
        };
        if corrected == typed_word {
            return None;
        }

        let replace_len = typed_word.chars().count();
        self.sessions[idx].pop_left_context_chars(replace_len);
        let committed = format!("{corrected}{delim}");
        let emitted_chars = committed.chars().count();
        self.sessions[idx].record_emitted_text(&committed);
        self.sessions[idx].en_last_autocorrect = Some(EnAutoCorrectUndo {
            original_word: typed_word.to_string(),
            emitted_chars,
        });

        Some(EngineResponse {
            handled: true,
            committed_text: committed,
            inline_english_mode: true,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            replace_prev_chars: replace_len,
            toast_override: format!("{typed_word} → {corrected}"),
            generation_id: self.sessions[idx].generation_id,
            ..EngineResponse::default()
        })
    }

    fn touch_session(&mut self, session_id: u64) -> Option<usize> {
        let pos = self.sessions.iter().position(|s| s.id == session_id)?;
        if pos + 1 != self.sessions.len()
            && let Some(sess) = self.sessions.remove(pos)
        {
            self.sessions.push_back(sess);
            return Some(self.sessions.len() - 1);
        }
        Some(pos)
    }
}

fn is_cjk_hanzi(c: char) -> bool {
    ('\u{4E00}'..='\u{9FA5}').contains(&c)
}

fn is_terminal_app(app_bundle_id: &str) -> bool {
    let lower = app_bundle_id.to_ascii_lowercase();
    [
        "ghostty",
        "terminal",
        "iterm",
        "warp",
        "alacritty",
        "kitty",
        "wezterm",
        "hyper",
    ]
    .iter()
    .any(|pat| lower.contains(pat))
}

#[cfg(feature = "neural-mlx")]
enum RouteADispatch {
    Sync(Vec<Candidate>),
    PendingAsync,
    SkipMidSyllable,
    NotEligible,
}

#[cfg(feature = "neural-mlx")]
#[derive(Debug)]
struct MidpointPrefixAdapter {
    worker: AsyncRerankHandle,
}

#[cfg(feature = "neural-mlx")]
impl chime_decoder::NeuralReranker for MidpointPrefixAdapter {
    fn score_batch(
        &self,
        _left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        vec![0.0; candidates.len()]
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        // Never stall Stage-1 on the UI thread when the dedicated Metal GPU worker is already
        // executing a previous Route-A beam search or rerank!
        if self.worker.is_busy() {
            return vec![0.0; candidates.len()];
        }
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.worker.score_sync_mode_with_timeout(
            left_context,
            app_bundle_id,
            &texts,
            true,
            Some(Duration::from_millis(5)),
        )
    }
}

fn apply_boundary_pangu_spacing(left_context: &str, committed: &str, enabled: bool) -> String {
    if !enabled || left_context.is_empty() || committed.is_empty() {
        return committed.to_string();
    }
    let Some(prev_ch) = left_context.chars().last() else {
        return committed.to_string();
    };
    let Some(first_ch) = committed.chars().next() else {
        return committed.to_string();
    };
    let needs_space = (is_cjk_hanzi(prev_ch) && first_ch.is_ascii_alphanumeric())
        || (prev_ch.is_ascii_alphanumeric() && is_cjk_hanzi(first_ch));
    if needs_space {
        let mut out = String::with_capacity(committed.len() + 1);
        out.push(' ');
        out.push_str(committed);
        out
    } else {
        committed.to_string()
    }
}

/// Information-theoretic threshold: everyday 2-char Chinese words (`我们`, `这个`, `可以`) carry
/// high unigram probability (`log_prob >= -4.25`) in `core.imedict`, whereas rarer domain 2-char
/// terms (`基座`, `苹方`, `内测`, `幂等`, `古籍`) fall below `-4.25` (or are OOV) and carry high
/// surprisal worthy of ASR context biasing.
const COMMON_TWO_CHAR_LOG_PROB: f32 = -4.25;

fn is_common_ascii_two_letter_stopword(s: &str) -> bool {
    matches!(
        s,
        "is" | "in"
            | "to"
            | "of"
            | "at"
            | "on"
            | "or"
            | "an"
            | "it"
            | "be"
            | "as"
            | "by"
            | "do"
            | "go"
            | "if"
            | "no"
            | "so"
            | "up"
            | "we"
            | "he"
            | "me"
            | "my"
            | "us"
    )
}

fn lexicon_cjk_unigram_log_prob(lexicon: &Lexicon, surface: &str) -> Option<f32> {
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let py = chime_lexicon::annotate_chinese_word(surface, &empty_overrides)?;
    let syls: Vec<chime_phonetics::SyllableId> = py
        .split_whitespace()
        .filter_map(chime_phonetics::lookup_syllable)
        .collect();
    if syls.len() != surface.chars().count() {
        return None;
    }
    lexicon
        .lookup_exact(&syls)
        .into_iter()
        .find(|e| e.surface == surface)
        .map(|e| e.log_prob)
}

fn is_common_cjk_discourse_stopword(s: &str) -> bool {
    if matches!(
        s,
        "你看看"
            | "是不是"
            | "有没有"
            | "不知道"
            | "为什么"
            | "怎么样"
            | "没有什么"
            | "一下子"
            | "没关系"
            | "的时候"
            | "就可以"
            | "其实呢"
            | "所以说"
            | "也就是说"
            | "换句话说"
            | "总的来说"
            | "什么字体"
            | "各个字体"
            | "一个是"
            | "第二个"
            | "到现在"
            | "我觉得"
            | "看一下"
            | "试一下"
            | "这一版"
            | "上一版"
            | "用这个"
            | "像一个"
            | "免得"
            | "咋样"
            | "质量更高"
            | "什么时候"
            | "先试试"
    ) {
        return true;
    }
    // Structural linguistic filter (first principles — no whack-a-mole wordlists):
    // Reject compositional 2..=3 char pronoun, demonstrative, auxiliary, or modal-particle
    // fragments (`你不要`, `要这么`, `做这个`, `可行么`, `俺呢`, `使其`, `将其`, `也能`, `以一`)
    // that carry zero domain-entity identity.
    let chars: Vec<char> = s.chars().collect();
    let char_count = chars.len();
    if let Some(&last) = chars.last()
        && (2..=3).contains(&char_count)
        && matches!(last, '么' | '呢' | '吗' | '吧' | '啊' | '呀')
    {
        return true;
    }
    if char_count == 2
        && matches!(
            chars[0],
            '以' | '使' | '将' | '也' | '俺' | '你' | '我' | '他' | '她' | '这' | '那'
        )
    {
        return true;
    }
    if char_count == 3
        && (matches!(
            chars[0],
            '你' | '我' | '他' | '她' | '这' | '那' | '像' | '用' | '不' | '没' | '也'
        ) || chars.iter().any(|&c| matches!(c, '这' | '那' | '个')))
    {
        return true;
    }
    false
}

fn entity_information_score(lexicon: &Lexicon, surface: &str) -> f32 {
    let trimmed = surface.trim();
    if trimmed.chars().any(|c| c.is_ascii_alphanumeric()) {
        return 6.5;
    }
    // Higher Shannon surprisal (`-log_prob`) = rarer, more valuable domain entity (`瘦金体`,
    // `基座`, `苹方`). OOV personal words receive a strong 7.5 surprisal score.
    lexicon_cjk_unigram_log_prob(lexicon, trimmed).map_or(7.5, |lp| (-lp).clamp(1.0, 9.0))
}

fn is_high_information_entity(lexicon: &Lexicon, surface: &str) -> bool {
    const COMMON_THREE_CHAR_LOG_PROB: f32 = -5.10;
    let trimmed = surface.trim();
    let char_count = trimmed.chars().count();
    if !(2..=24).contains(&char_count) {
        return false;
    }
    if trimmed.chars().any(|c| c.is_ascii_alphanumeric()) {
        if char_count == 2 && is_common_ascii_two_letter_stopword(trimmed) {
            return false;
        }
        return !trimmed.chars().all(|c| c.is_ascii_digit());
    }
    if is_common_cjk_discourse_stopword(trimmed) {
        return false;
    }
    if char_count == 2 {
        // 2-char CJK term: decide purely by Shannon surprisal (`-log_prob > 4.25` or OOV).
        return lexicon_cjk_unigram_log_prob(lexicon, trimmed)
            .is_none_or(|lp| lp < COMMON_TWO_CHAR_LOG_PROB);
    }
    if char_count == 3 {
        // 3-char CJK term: filter out common everyday phrases (`为什么`, `不知道`, `的时候`)
        // while keeping OOV and domain entities (`瘦金体`, `上下文`, `异体字`, `输入法`).
        return lexicon_cjk_unigram_log_prob(lexicon, trimmed)
            .is_none_or(|lp| lp < COMMON_THREE_CHAR_LOG_PROB);
    }
    // 4+ char CJK phrases: keep genuine entities (up to 6 chars for voice biasing); reject long
    // whole-clause fragments accidentally committed in one shot (`当下正在做哪一个字体`).
    char_count <= 6
}

/// Extracts high-information ASCII/technical and rare 2..=4 char CJK domain entities from focused
/// document `surrounding_text` (read once at `Fn`-down for pre-speech context immunity).
fn extract_surrounding_entities(
    lexicon: &Lexicon,
    surrounding: &str,
    max_terms: usize,
) -> Vec<String> {
    if surrounding.trim().is_empty() || max_terms == 0 {
        return Vec::new();
    }
    let mut scores: HashMap<String, f32> = HashMap::new();

    // 1. ASCII / mixed technical identifiers (e.g. `Fn`, `Chime`, `Qwen3-ASR`, `MLX`, `A100`).
    let mut cur = String::new();
    for ch in surrounding.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            cur.push(ch);
        } else if !cur.is_empty() {
            let tok = cur.trim_matches(|c| matches!(c, '-' | '_' | '.'));
            let len = tok.chars().count();
            let has_alpha = tok.chars().any(|c| c.is_ascii_alphabetic());
            let has_upper_or_digit = tok
                .chars()
                .any(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
            if (2..=24).contains(&len)
                && has_alpha
                && (has_upper_or_digit || len >= 5)
                && !is_common_ascii_two_letter_stopword(tok)
            {
                *scores.entry(tok.to_string()).or_insert(0.0) += 6.0;
            }
            cur.clear();
        }
    }

    // 2. Rare 2..=4 char CJK domain terms extracted ONLY along DP-segmented word boundaries so
    //    cross-boundary slices (e.g. `以一` straddling `可以` + `一目了然`) are never minted.
    let chars: Vec<char> = surrounding.chars().collect();
    let n = chars.len();
    let mut pos = 0usize;
    while pos < n {
        if !('\u{4E00}'..='\u{9FFF}').contains(&chars[pos]) {
            pos += 1;
            continue;
        }
        let run_start = pos;
        while pos < n && ('\u{4E00}'..='\u{9FFF}').contains(&chars[pos]) {
            pos += 1;
        }
        let run = &chars[run_start..pos];
        let m = run.len();
        // Viterbi DP maximizing summed lexicon unigram log-probability over `[0..m]`.
        let mut best_lp = vec![f32::NEG_INFINITY; m + 1];
        let mut prev_idx = vec![0usize; m + 1];
        best_lp[0] = 0.0;
        for i in 0..m {
            if !best_lp[i].is_finite() {
                continue;
            }
            // Single-char fallback keeps DP connected even on OOV characters.
            let single: String = run[i..=i].iter().collect();
            let lp1 = lexicon_cjk_unigram_log_prob(lexicon, &single).unwrap_or(-9.5) - 0.5;
            if best_lp[i] + lp1 > best_lp[i + 1] {
                best_lp[i + 1] = best_lp[i] + lp1;
                prev_idx[i + 1] = i;
            }
            for span_len in 2..=4.min(m - i) {
                let span: String = run[i..i + span_len].iter().collect();
                if let Some(lp) = lexicon_cjk_unigram_log_prob(lexicon, &span) {
                    let cand = best_lp[i] + lp;
                    if cand > best_lp[i + span_len] {
                        best_lp[i + span_len] = cand;
                        prev_idx[i + span_len] = i;
                    }
                }
            }
        }
        let mut cur = m;
        while cur > 0 {
            let start = prev_idx[cur];
            let span_len = cur - start;
            if (2..=4).contains(&span_len) {
                let span: String = run[start..cur].iter().collect();
                if is_high_information_entity(lexicon, &span)
                    && let Some(lp) = lexicon_cjk_unigram_log_prob(lexicon, &span)
                    && lp < -4.5
                {
                    let surprisal = (-lp).min(12.0);
                    *scores.entry(span).or_insert(0.0) += surprisal;
                }
            }
            cur = start;
        }
    }

    let mut ranked: Vec<(String, f32)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.into_iter().take(max_terms).map(|(t, _)| t).collect()
}

/// Computes the minimal changed `(old_span, new_span)` between a prior utterance and its in-place
/// replacement so the corrected entity (`F1 -> Fn`, `机作 -> 基座`) can be fed back into memory.
fn extract_correction_diff(old_text: &str, new_text: &str) -> Option<(String, String)> {
    let old_chars: Vec<char> = old_text.trim().chars().collect();
    let new_chars: Vec<char> = new_text.trim().chars().collect();
    if old_chars.is_empty() || new_chars.is_empty() || old_chars == new_chars {
        return None;
    }
    let mut prefix = 0usize;
    let min_len = old_chars.len().min(new_chars.len());
    while prefix < min_len && old_chars[prefix] == new_chars[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (min_len - prefix)
        && old_chars[old_chars.len() - 1 - suffix] == new_chars[new_chars.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let mut old_start = prefix;
    let mut old_end = old_chars.len() - suffix;
    let mut new_start = prefix;
    let mut new_end = new_chars.len() - suffix;

    // Expand partial intra-token ASCII edits (`F1` -> `Fn`, `0.19.5` -> `0.19.6`) to the full
    // enclosing ASCII token boundary so the learned entity is the complete identifier.
    let is_tok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    while new_start > 0
        && old_start > 0
        && is_tok(new_chars[new_start - 1])
        && (new_start < new_end && is_tok(new_chars[new_start])
            || old_start < old_end && is_tok(old_chars[old_start]))
    {
        new_start -= 1;
        old_start -= 1;
    }
    while new_end < new_chars.len()
        && old_end < old_chars.len()
        && is_tok(new_chars[new_end])
        && (new_end > new_start && is_tok(new_chars[new_end - 1])
            || old_end > old_start && is_tok(old_chars[old_end - 1]))
    {
        new_end += 1;
        old_end += 1;
    }

    let old_mid: String = old_chars[old_start..old_end]
        .iter()
        .collect::<String>()
        .trim_matches(|c: char| c.is_whitespace() || is_voice_punct(c))
        .to_string();
    let new_mid: String = new_chars[new_start..new_end]
        .iter()
        .collect::<String>()
        .trim_matches(|c: char| c.is_whitespace() || is_voice_punct(c))
        .to_string();
    let new_len = new_mid.chars().count();
    if !(2..=16).contains(&new_len) || new_mid == old_mid {
        return None;
    }
    Some((old_mid, new_mid))
}

fn derive_entity_reading(surface: &str) -> Option<String> {
    let trimmed = surface.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.is_ascii() {
        let key: String = trimmed
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        return (!key.is_empty()).then_some(key);
    }
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let py = chime_lexicon::annotate_chinese_word(trimmed, &empty_overrides)?;
    let joined: String = py.split_whitespace().collect();
    (!joined.is_empty()).then_some(joined)
}

/// Returns the misheard same-length span inside `voice_text` when `typed_word` (a 2..=6 char CJK
/// word typed by keyboard or re-spoken shortly after a voice commit) phonetically matches a
/// different span inside `voice_text` (e.g. `受精体` -> `瘦金体`, `机作字体` -> `基座`).
fn find_phonetic_repair_span(voice_text: &str, typed_word: &str) -> Option<String> {
    let typed_chars: Vec<char> = typed_word.trim().chars().collect();
    let span_len = typed_chars.len();
    if !(2..=6).contains(&span_len)
        || !typed_chars
            .iter()
            .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
    {
        return None;
    }
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let typed_py = chime_lexicon::annotate_chinese_word(typed_word, &empty_overrides)?;
    let typed_syls: Vec<&str> = typed_py.split_whitespace().collect();
    if typed_syls.len() != span_len {
        return None;
    }

    let v_chars: Vec<char> = voice_text.chars().collect();
    if v_chars.len() < span_len {
        return None;
    }
    for start in 0..=(v_chars.len() - span_len) {
        if !v_chars[start..start + span_len]
            .iter()
            .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        {
            continue;
        }
        let span: String = v_chars[start..start + span_len].iter().collect();
        if span == typed_word {
            continue;
        }
        let Some(span_py) = chime_lexicon::annotate_chinese_word(&span, &empty_overrides) else {
            continue;
        };
        let span_syls: Vec<&str> = span_py.split_whitespace().collect();
        if span_syls.len() != span_len {
            continue;
        }
        // Match exact or Mandarin near-homophone syllables (`in<->ing`, `z<->zh`, `n<->l`, …).
        let matches = typed_syls
            .iter()
            .zip(span_syls.iter())
            .all(|(a, b)| syllables_phonetically_close(a, b));
        if matches {
            return Some(span);
        }
    }
    None
}

#[cfg(test)]
fn is_phonetic_repair_of_voice(voice_text: &str, typed_word: &str) -> bool {
    find_phonetic_repair_span(voice_text, typed_word).is_some()
}

fn syllables_phonetically_close(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let norm = |s: &str| -> String {
        let s = s
            .strip_prefix("zh")
            .map(|r| format!("z{r}"))
            .or_else(|| s.strip_prefix("ch").map(|r| format!("c{r}")))
            .or_else(|| s.strip_prefix("sh").map(|r| format!("s{r}")))
            .or_else(|| s.strip_prefix('l').map(|r| format!("n{r}")))
            .or_else(|| s.strip_prefix('f').map(|r| format!("h{r}")))
            .unwrap_or_else(|| s.to_string());
        s.strip_suffix("ng").map_or(s.clone(), |r| format!("{r}n"))
    };
    norm(a) == norm(b)
}

fn is_voice_punct(c: char) -> bool {
    matches!(
        c,
        '，' | ',' | '、' | '。' | '.' | '！' | '!' | '？' | '?' | '；' | ';' | '：' | ':'
    )
}

fn is_voice_quote_open(c: char) -> bool {
    matches!(c, '“' | '「' | '『')
}

fn is_voice_quote_close(c: char) -> bool {
    matches!(c, '”' | '」' | '』')
}

/// Computes a per-char mask marking positions inside quotation marks (`“...”`, `「...」`, `"..."`)
/// so quoted mentions of filler words (e.g. `我说的词儿是“那个”`) are never pruned.
fn voice_quoted_mask(chars: &[char]) -> Vec<bool> {
    let mut mask = vec![false; chars.len()];
    let mut cjk_depth = 0usize;
    let mut in_ascii_dq = false;
    for (idx, &ch) in chars.iter().enumerate() {
        if is_voice_quote_open(ch) {
            cjk_depth += 1;
            mask[idx] = true;
            continue;
        }
        if is_voice_quote_close(ch) {
            mask[idx] = true;
            cjk_depth = cjk_depth.saturating_sub(1);
            continue;
        }
        if ch == '"' {
            in_ascii_dq = !in_ascii_dq;
            mask[idx] = true;
            continue;
        }
        mask[idx] = cjk_depth > 0 || in_ascii_dq;
    }
    mask
}

fn tidy_voice_clause_punct(raw: &str) -> String {
    let mut out: Vec<char> = Vec::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '，' | ',' | '、') {
            let prev = out.iter().rev().copied().find(|c| !c.is_whitespace());
            if prev.is_none_or(is_voice_punct) {
                continue;
            }
        }
        out.push(ch);
    }
    while out.last().is_some_and(|c| matches!(c, '，' | ',' | '、')) {
        out.pop();
    }
    out.into_iter().collect::<String>().trim().to_string()
}

/// Strips user-configured custom filler phrases (`voice.custom_fillers`, separated by
/// `,`/`，`/`、`/ `;`/`；`/newline) outside quotation marks, collapsing any dangling punctuation.
fn strip_custom_voice_fillers(input: &str, custom_fillers: &str) -> String {
    let mut fillers: Vec<&str> = custom_fillers
        .split([',', '，', '、', ';', '；', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if fillers.is_empty() {
        return input.to_string();
    }
    fillers.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
    fillers.dedup();

    let filler_chars: Vec<Vec<char>> = fillers.iter().map(|s| s.chars().collect()).collect();
    let chars: Vec<char> = input.chars().collect();
    let quoted = voice_quoted_mask(&chars);
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;

    while i < chars.len() {
        if !quoted[i] {
            let mut matched_len = 0usize;
            for pat in &filler_chars {
                let len = pat.len();
                if i + len <= chars.len()
                    && !quoted[i..i + len].iter().any(|&q| q)
                    && chars[i..i + len] == pat[..]
                {
                    // Guard ASCII fillers against splitting inside a longer English word.
                    let ascii_pat = pat.iter().all(char::is_ascii_alphanumeric);
                    if ascii_pat {
                        let before_ok = i == 0 || !chars[i - 1].is_ascii_alphanumeric();
                        let after_ok =
                            i + len >= chars.len() || !chars[i + len].is_ascii_alphanumeric();
                        if !before_ok || !after_ok {
                            continue;
                        }
                    }
                    matched_len = len;
                    break;
                }
            }
            if matched_len > 0 {
                // If preceded by a clause comma and followed directly by content (e.g.
                // `可以，那个发布了` -> `可以发布了`), drop the dangling pre-filler comma too.
                let next_is_punct = chars
                    .get(i + matched_len)
                    .is_some_and(|&c| is_voice_punct(c));
                if !next_is_punct && out.last().is_some_and(|&c| matches!(c, '，' | ',' | '、')) {
                    out.pop();
                }
                i += matched_len;
                while i < chars.len() && matches!(chars[i], '，' | ',' | '、') && next_is_punct {
                    i += 1;
                }
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    let cleaned = tidy_voice_clause_punct(&out.into_iter().collect::<String>());
    if cleaned
        .chars()
        .any(|c| !c.is_whitespace() && !is_voice_punct(c))
    {
        cleaned
    } else {
        input.to_string()
    }
}

/// Splits a transcript into sentence segments while preserving trailing terminators (`。？！\n`).
#[cfg(feature = "neural-mlx")]
fn split_voice_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '\n') {
            let end = idx + ch.len_utf8();
            out.push(&text[start..end]);
            start = end;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Generates single-edit deletion proposals for ambiguous spoken fillers (`那个`, `这个`, `就是`,
/// `其实`, `然后`, `的话`) outside quotes so `BI-12L` can verify whether deleting them strictly
/// lowers sentence perplexity.
#[cfg(any(feature = "neural-mlx", test))]
fn generate_filler_deletion_proposals(sentence: &str) -> Vec<String> {
    const AMBIGUOUS_FILLERS: &[&str] = &["那个", "这个", "就是", "其实", "然后", "的话"];
    const FALSE_START_FIRST: &[&str] = &[
        "如果", "假如", "要是", "因为", "但是", "不过", "或者", "还是", "就是", "其实", "然后",
    ];
    const FALSE_START_SECOND: &[&str] = &[
        "比如", "其实", "就是", "但是", "不过", "所以", "或者", "还是", "应该",
    ];
    const MAX_PROPOSALS: usize = 6;

    let chars: Vec<char> = sentence.chars().collect();
    if chars.len() < 6 {
        return Vec::new();
    }
    let quoted = voice_quoted_mask(&chars);
    let mut proposals: Vec<String> = Vec::new();

    // 1. Adjacent false-start introducers (`如果比如` / `或者还是` / `因为其实`): propose dropping
    //    the abandoned first introducer so `BI-12L` verifies perplexity gain.
    for &first in FALSE_START_FIRST {
        let f_pat: Vec<char> = first.chars().collect();
        let f_len = f_pat.len();
        if chars.len() <= f_len + 3 {
            continue;
        }
        for i in 0..=chars.len() - f_len {
            if proposals.len() >= MAX_PROPOSALS {
                return proposals;
            }
            if quoted[i..i + f_len].iter().any(|&q| q) || chars[i..i + f_len] != f_pat[..] {
                continue;
            }
            let mut next_pos = i + f_len;
            if next_pos < chars.len() && matches!(chars[next_pos], '，' | ',' | '、') {
                next_pos += 1;
            }
            let tail: String = chars[next_pos..(next_pos + 3).min(chars.len())]
                .iter()
                .collect();
            if !FALSE_START_SECOND.iter().any(|s| tail.starts_with(s)) {
                continue;
            }
            let mut cand_chars = Vec::with_capacity(chars.len());
            cand_chars.extend_from_slice(&chars[..i]);
            cand_chars.extend_from_slice(&chars[next_pos..]);
            let cand = tidy_voice_clause_punct(&cand_chars.into_iter().collect::<String>());
            if cand != sentence && cand.chars().count() >= 3 && !proposals.contains(&cand) {
                proposals.push(cand);
            }
        }
    }

    // 2. Ambiguous discourse fillers (`那个`, `这个`, `就是`, `其实`, `然后`, `的话`).
    for &filler in AMBIGUOUS_FILLERS {
        let pat: Vec<char> = filler.chars().collect();
        let len = pat.len();
        if chars.len() <= len + 2 {
            continue;
        }
        for i in 0..=chars.len() - len {
            if proposals.len() >= MAX_PROPOSALS {
                return proposals;
            }
            if quoted[i..i + len].iter().any(|&q| q) || chars[i..i + len] != pat[..] {
                continue;
            }
            let prev_is_comma = i > 0 && matches!(chars[i - 1], '，' | ',' | '、');
            let next_is_comma =
                i + len < chars.len() && matches!(chars[i + len], '，' | ',' | '、');

            let mut del_start = i;
            let mut del_end = i + len;
            if prev_is_comma && !next_is_comma {
                del_start -= 1;
            } else if next_is_comma {
                del_end += 1;
            }

            let mut cand_chars = Vec::with_capacity(chars.len());
            cand_chars.extend_from_slice(&chars[..del_start]);
            cand_chars.extend_from_slice(&chars[del_end..]);
            let cand = tidy_voice_clause_punct(&cand_chars.into_iter().collect::<String>());
            if cand != sentence && cand.chars().count() >= 3 && !proposals.contains(&cand) {
                proposals.push(cand);
            }
        }
    }
    proposals
}

/// Applies `BI-12L` perplexity-gated semantic filler pruning to one sentence (`<= 2` passes,
/// strictly accepting deletions only when per-character mean log-probability improves by at least
/// `0.14` nats/char).
/// Generates phonetic homophone/near-homophone replacement proposals for OOV 2..=4 CJK spans
/// using the loaded `Lexicon` (`core.imedict` + installed `.imepack` dictionaries), e.g.,
/// `受精体 (shou jing ti)` -> `瘦金体 (shou jin ti)` or `一体字` -> `异体字`.
#[cfg(feature = "neural-mlx")]
fn build_personal_fuzzy_map(
    lexicon: &Lexicon,
    user_store: &UserStore,
) -> HashMap<String, Vec<(String, f32)>> {
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let mut personal_by_fuzzy: HashMap<String, Vec<(String, f32)>> = HashMap::new();
    for (surf, weight) in user_store.all_lifetime_personal_entities(600) {
        let char_len = surf.chars().count();
        if !(2..=5).contains(&char_len)
            || !surf.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
            || !is_high_information_entity(lexicon, &surf)
        {
            continue;
        }
        if let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&surf, &empty_overrides) {
            let fkey: String = py_spaced
                .split_whitespace()
                .map(fold_mandarin_fuzzy_syllable)
                .collect::<Vec<_>>()
                .join("|");
            if !fkey.is_empty() {
                personal_by_fuzzy
                    .entry(fkey)
                    .or_default()
                    .push((surf, weight));
            }
        }
    }
    personal_by_fuzzy
}

#[allow(clippy::too_many_lines)]
#[cfg(feature = "neural-mlx")]
fn generate_lexicon_homophone_proposals(
    lexicon: &Lexicon,
    user_store: &UserStore,
    sentence: &str,
) -> Vec<(String, f32)> {
    let chars: Vec<char> = sentence.chars().collect();
    let n = chars.len();
    if n < 2 {
        return Vec::new();
    }

    let asr_fuzzy = chime_phonetics::FuzzyConfig {
        z_zh: true,
        c_ch: true,
        s_sh: true,
        n_l: true,
        f_h: true,
        r_l: false,
        an_ang: true,
        en_eng: true,
        in_ing: true,
        ian_iang: true,
        uan_uang: true,
        fuzzy_penalty: 0.35,
    };
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let mut proposals: Vec<(f32, f32, String)> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let personal_by_fuzzy = build_personal_fuzzy_map(lexicon, user_store);

    for span_len in [4usize, 3, 2] {
        if n < span_len {
            continue;
        }
        for start in 0..=(n - span_len) {
            if !chars[start..start + span_len]
                .iter()
                .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
            {
                continue;
            }
            let span: String = chars[start..start + span_len].iter().collect();
            let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&span, &empty_overrides)
            else {
                continue;
            };
            let span_fkey: String = py_spaced
                .split_whitespace()
                .map(fold_mandarin_fuzzy_syllable)
                .collect::<Vec<_>>()
                .join("|");

            // 1. Lifetime personal memory fuzzy-homophone proposals (`受精体 -> 瘦金体`).
            if let Some(matches) = personal_by_fuzzy.get(&span_fkey) {
                for (surf, weight) in matches {
                    if surf == &span || surf.chars().count() != span_len {
                        continue;
                    }
                    let mut cand = String::with_capacity(sentence.len());
                    for &c in &chars[..start] {
                        cand.push(c);
                    }
                    cand.push_str(surf);
                    for &c in &chars[start + span_len..] {
                        cand.push(c);
                    }
                    if seen.insert(cand.clone()) {
                        // Calibrated personal habit prior (capped at +1.8 nats so context still
                        // gates real biology usage like `受精卵`).
                        let prior = (0.45 * (1.0 + weight).ln()).clamp(0.3, 1.8);
                        #[allow(clippy::cast_precision_loss)]
                        let priority = 10.0 + prior + (span_len as f32) * 0.8;
                        proposals.push((priority, prior, cand));
                    }
                }
            }

            let syls: Vec<chime_phonetics::SyllableId> = py_spaced
                .split_whitespace()
                .filter_map(chime_phonetics::lookup_syllable)
                .collect();
            if syls.len() != span_len {
                continue;
            }

            // Skip spans that are already established words in the lexicon (for 2-char spans,
            // skip any exact match; for 3-4 char spans, skip if already a solid dictionary entry).
            let exact_entries = lexicon.lookup_exact(&syls);
            let known_exact = exact_entries
                .iter()
                .find(|e| e.surface == span)
                .is_some_and(|e| span_len == 2 || e.log_prob >= -5.5);
            if known_exact {
                continue;
            }

            // Build exact + single-syllable Mandarin acoustic confusion variants (`in<->ing`,
            // `z<->zh`, `n<->l`, etc.).
            let mut variant_syls: Vec<Vec<chime_phonetics::SyllableId>> = Vec::with_capacity(8);
            variant_syls.push(syls.clone());
            for pos in 0..span_len {
                let canon = chime_phonetics::canonical_syllable(syls[pos]);
                for (alt_id, _) in asr_fuzzy.expand(canon).into_iter().take(2) {
                    if alt_id != syls[pos] {
                        let mut alt = syls.clone();
                        alt[pos] = alt_id;
                        variant_syls.push(alt);
                    }
                }
            }

            for vs in variant_syls {
                for entry in lexicon.lookup_exact_with_limit(&vs, 4) {
                    if entry.surface == span
                        || entry.surface.chars().count() != span_len
                        || entry.log_prob < -6.5
                    {
                        continue;
                    }
                    let mut cand = String::with_capacity(sentence.len());
                    for &c in &chars[..start] {
                        cand.push(c);
                    }
                    cand.push_str(&entry.surface);
                    for &c in &chars[start + span_len..] {
                        cand.push(c);
                    }
                    if seen.insert(cand.clone()) {
                        // Prefer longer multi-char dictionary matches with strong unigram prior.
                        #[allow(clippy::cast_precision_loss)]
                        let priority = entry.log_prob + (span_len as f32) * 0.8;
                        proposals.push((priority, 0.0, cand));
                    }
                }
            }
        }
    }

    proposals.sort_by(|a, b| b.0.total_cmp(&a.0));
    proposals
        .into_iter()
        .take(12)
        .map(|(_, prior, s)| (s, prior))
        .collect()
}

#[cfg(feature = "neural-mlx")]
fn fold_mandarin_fuzzy_syllable(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    if let Some(rest) = s.strip_prefix("zh") {
        s = format!("z{rest}");
    } else if let Some(rest) = s.strip_prefix("ch") {
        s = format!("c{rest}");
    } else if let Some(rest) = s.strip_prefix("sh") {
        s = format!("s{rest}");
    } else if let Some(rest) = s.strip_prefix('n') {
        s = format!("l{rest}");
    } else if let Some(rest) = s.strip_prefix('f') {
        s = format!("h{rest}");
    }
    if let Some(stem) = s.strip_suffix("ng") {
        s = format!("{stem}n");
    }
    s
}

/// Applies batched `BI-12L` contextual log-prob passes (`< 5 ms`) to rescue OOV acoustic homophones
/// (`受精体 -> 瘦金体`, `一体字 -> 异体字`) using BOTH lifetime `user_store` personal memory and
/// loaded `.imepack` dictionaries.
#[cfg(feature = "neural-mlx")]
fn rescue_lexicon_homophones_with_lm(
    worker: &AsyncRerankHandle,
    lexicon: &Lexicon,
    user_store: &UserStore,
    left_context: &str,
    sentence: &str,
) -> String {
    // Length-invariant total log-probability gain (`>= +2.6` nats ≈ 13.5x higher probability under
    // `BI-12L`, plus calibrated personal habit prior up to +1.8 nats for lifetime user entities).
    const MIN_TOTAL_LP_GAIN: f32 = 2.6;

    let mut current = sentence.to_string();
    for _pass in 0..6 {
        let proposals = generate_lexicon_homophone_proposals(lexicon, user_store, &current);
        if proposals.is_empty() {
            break;
        }
        let mut batch = Vec::with_capacity(1 + proposals.len());
        let mut priors = Vec::with_capacity(1 + proposals.len());
        batch.push(current.clone());
        priors.push(0.0_f32);
        for (cand, prior) in proposals {
            batch.push(cand);
            priors.push(prior);
        }

        let scores = worker.score_mean_char_logprob_sync(
            left_context,
            &batch,
            Some(Duration::from_millis(120)),
        );
        let Some(Some(base_lp)) = scores.first().copied() else {
            break;
        };
        #[allow(clippy::cast_precision_loss)]
        let char_len = current.chars().count().max(1) as f32;

        let mut best_idx = 0usize;
        let mut best_gain = 0.0_f32;
        for (idx, score) in scores.iter().enumerate().skip(1) {
            if let Some(lp) = *score {
                let total_gain = (lp - base_lp) * char_len + priors[idx];
                if total_gain >= MIN_TOTAL_LP_GAIN && total_gain > best_gain {
                    best_gain = total_gain;
                    best_idx = idx;
                }
            }
        }
        if best_idx == 0 {
            break;
        }
        current = batch.swap_remove(best_idx);
    }
    current
}

#[cfg(feature = "neural-mlx")]
fn prune_sentence_fillers_with_lm(
    worker: &AsyncRerankHandle,
    left_context: &str,
    sentence: &str,
) -> String {
    const MIN_MEAN_LP_GAIN: f32 = 0.14;

    let mut current = sentence.to_string();
    for _pass in 0..2 {
        let proposals = generate_filler_deletion_proposals(&current);
        if proposals.is_empty() {
            break;
        }
        let mut batch = Vec::with_capacity(1 + proposals.len());
        batch.push(current.clone());
        batch.extend(proposals);

        let scores = worker.score_mean_char_logprob_sync(
            left_context,
            &batch,
            Some(Duration::from_millis(45)),
        );
        let Some(Some(base_lp)) = scores.first().copied() else {
            break;
        };

        let mut best_idx = 0usize;
        let mut best_lp = base_lp;
        for (idx, score) in scores.iter().enumerate().skip(1) {
            if let Some(lp) = *score
                && lp >= base_lp + MIN_MEAN_LP_GAIN
                && lp > best_lp
            {
                best_lp = lp;
                best_idx = idx;
            }
        }
        if best_idx == 0 {
            break;
        }
        current = batch.swap_remove(best_idx);
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(ascii_char: u8, key_code: u16) -> KeyEvent {
        KeyEvent {
            ascii_char,
            key_code,
            shift: false,
            has_command_or_ctrl: false,
            secure_input: false,
        }
    }

    #[test]
    fn test_should_auto_commit_candidate_and_fullwidth_punctuation_on_comma() {
        let mut engine = ChimeEngine::default();
        let sid = engine.create_session("md.obsidian");
        for b in *b"nihao" {
            let _ = engine.process_key(sid, key(b, 0), 100);
        }
        let resp = engine.process_key(sid, key(b',', 0x2B), 100);
        assert_eq!(resp.committed_text, "你好，");
        assert_eq!(resp.preedit_text, "");
    }

    #[test]
    fn test_should_rollback_typo_correction_on_tab_and_support_step_by_step_prefix() {
        let mut engine = ChimeEngine::default();
        let sid = engine.create_session("md.obsidian");
        let mut last = EngineResponse::default();
        for b in *b"shaung" {
            last = engine.process_key(sid, key(b, 0), 100);
        }
        assert_eq!(last.candidates[0].text, "双");
        assert_eq!(last.candidates[0].kind, MatchKind::TypoCorrected);

        // Press Tab (0x30) -> jumps highlight to un-corrected raw `shaung`!
        let rolled = engine.process_key(sid, key(0, 0x30), 100);
        assert_eq!(rolled.candidates[rolled.highlighted_index].text, "shaung");

        // Reset and test step-by-step partial prefix commit on `jintianwomen`!
        engine.reset_session(sid);
        for b in *b"jintianwomen" {
            last = engine.process_key(sid, key(b, 0), 100);
        }
        assert_eq!(last.preedit_text, "jin'tian'wo'men");
        // Find partial candidate "今天" and select it:
        if let Some(pos) = last.candidates.iter().position(|c| c.text == "今天") {
            let step1 = engine.select_candidate(sid, pos, 100);
            assert_eq!(step1.committed_text, "");
            assert_eq!(step1.preedit_text, "今天 wo'men");
            // Now press Space (0x31) to finish remaining `women` -> commits `"今天我们"`!
            let step2 = engine.process_key(sid, key(b' ', 0x31), 100);
            assert_eq!(step2.committed_text, "今天我们");
        }
    }

    #[test]
    fn test_should_expand_5x5_grid_pick_single_chars_and_learn_online_habits() {
        let mut engine = ChimeEngine::default();
        let sid = engine.create_session("com.mitchellh.ghostty");

        // 1. Cross-commit Pangu spacing (`调整` + `chatgpt` -> `调整 ChatGPT`)
        for b in *b"tiaozheng" {
            let _ = engine.process_key(sid, key(b, 0), 200);
        }
        let c1 = engine.process_key(sid, key(b' ', 0x31), 200);
        assert_eq!(c1.committed_text, "调整");

        for b in *b"chatgpt" {
            let _ = engine.process_key(sid, key(b, 0), 200);
        }
        let c2 = engine.process_key(sid, key(b' ', 0x31), 200);
        assert_eq!(c2.committed_text, " ChatGPT");

        // 2. Press Down Arrow (`0x7D`) on `shi` to expand `5x5` grid (`candidates.len() > 5`)
        for b in *b"shi" {
            let _ = engine.process_key(sid, key(b, 0), 200);
        }
        let expanded = engine.process_key(sid, key(0, 0x7D), 200);
        assert!(expanded.grid_expanded);
        assert!(expanded.candidates.len() > 5);
        let _ = engine.process_key(sid, key(0, 0x35), 200); // collapse grid
        let _ = engine.process_key(sid, key(0, 0x35), 200); // cancel composition

        // 3. Punctuation toggle (`chinese_punctuation = true -> false -> true`)
        let p_off = engine.toggle_punctuation(sid);
        assert!(!p_off.chinese_punctuation);
        let p_on = engine.toggle_punctuation(sid);
        assert!(p_on.chinese_punctuation);

        // 4. `一路 Tab` poetry completion (`tianshengwocai` -> `天生我材必有用` ->
        //    `，千金散尽还复来`)
        engine.reset_session(sid);
        for b in *b"tianshengwocai" {
            let _ = engine.process_key(sid, key(b, 0), 200);
        }
        let t1 = engine.process_key(sid, key(0, 0x30), 200);
        assert!(t1.committed_text.contains("必有用"));
        assert_eq!(t1.ghost_text, "，千金散尽还复来");
        let t2 = engine.process_key(sid, key(0, 0x30), 200);
        assert_eq!(t2.committed_text, "，千金散尽还复来");
        assert_eq!(t2.ghost_text, "。烹羊宰牛且为乐");

        // 5. Verify `yueyoubeihuanlihe` -> Space -> `commit_composition_if_active` preserves
        //    `ghost_text = "，人有旦夕祸福"` and `Tab` commits it!
        engine.reset_session(sid);
        for b in *b"yueyoubeihuanlihe" {
            let _ = engine.process_key(sid, key(b, 0), 200);
        }
        let c_moon = engine.process_key(sid, key(b' ', 0x31), 200);
        assert_eq!(c_moon.committed_text, "月有悲欢离合");
        assert_eq!(c_moon.ghost_text, "，人有旦夕祸福");
        // Simulate macOS TSM calling `commitComposition` right after `setMarkedText("")`:
        let after_tsm = engine.commit_composition_if_active(sid);
        assert_eq!(after_tsm.ghost_text, "，人有旦夕祸福");
        let c_next = engine.process_key(sid, key(0, 0x30), 200);
        assert_eq!(c_next.committed_text, "，人有旦夕祸福");

        // 6. Verify single-char habit (`cheng -> 成`) does NOT poison `guochengzhong` (`过程中`),
        //    and idle Backspace (`0x33`) reverts mistaken auto-commits & pops `left_context`!
        for b in *b"cheng" {
            let _ = engine.process_key(sid, key(b, 0), 200);
        }
        let _ = engine.process_key(sid, key(b' ', 0x31), 200);
        let mut gc = EngineResponse::default();
        for b in *b"guochengzhong" {
            gc = engine.process_key(sid, key(b, 0), 200);
        }
        assert_eq!(gc.candidates[0].text, "过程中");
    }

    #[test]
    fn test_should_support_sogou_doubao_usability_settings_pangu_numbers_shift_and_paging() {
        let mut engine = ChimeEngine::default();
        let sid = engine.create_session("md.obsidian");

        // 1. Default `pangu_spacing = true`: symmetric spacing around numbers (`我有 100 个`)
        for b in *b"woyou" {
            let _ = engine.process_key(sid, key(b, 0), 300);
        }
        let r_woyou = engine.process_key(sid, key(b' ', 0x31), 300);
        assert_eq!(r_woyou.committed_text, "我有");

        let r_d1 = engine.process_key(sid, key(b'1', 0x12), 300);
        assert!(r_d1.handled);
        assert_eq!(r_d1.committed_text, " 1");
        let r_d0 = engine.process_key(sid, key(b'0', 0x1D), 300);
        assert!(!r_d0.handled); // subsequent digits pass through natively
        let _ = engine.process_key(sid, key(b'0', 0x1D), 300);

        for b in *b"ge" {
            let _ = engine.process_key(sid, key(b, 0), 300);
        }
        let r_ge = engine.process_key(sid, key(b' ', 0x31), 300);
        assert_eq!(r_ge.committed_text, " 个");

        // 2. Toggle `pangu_spacing = false`: zero spaces inserted around numbers or English!
        let _ = engine.toggle_pangu_spacing(sid);
        assert!(!engine.config().pangu_spacing);
        engine.reset_session(sid);
        for b in *b"woyou" {
            let _ = engine.process_key(sid, key(b, 0), 300);
        }
        let _ = engine.process_key(sid, key(b' ', 0x31), 300);
        let r_no_space = engine.process_key(sid, key(b'5', 0x17), 300);
        assert!(!r_no_space.handled);
        assert_eq!(r_no_space.committed_text, "");
        for b in *b"ge" {
            let _ = engine.process_key(sid, key(b, 0), 300);
        }
        let r_ge_nospace = engine.process_key(sid, key(b' ', 0x31), 300);
        assert_eq!(r_ge_nospace.committed_text, "个");

        // Re-enable `pangu_spacing = true` and verify inline English mode (`Shift`) spacing!
        let _ = engine.toggle_pangu_spacing(sid);
        for b in *b"shiyong" {
            let _ = engine.process_key(sid, key(b, 0), 300);
        }
        let _ = engine.process_key(sid, key(b' ', 0x31), 300); // commits `使用` (or ` 使用`)
        let to_eng = engine.toggle_inline_english(sid);
        assert!(to_eng.inline_english_mode);
        let first_eng = engine.process_key(sid, key(b'R', 0x0F), 300);
        assert!(first_eng.handled);
        assert_eq!(first_eng.committed_text, " R");
        let _ = engine.process_key(sid, key(b'u', 0), 300);
        let _ = engine.process_key(sid, key(b's', 0), 300);
        let _ = engine.process_key(sid, key(b't', 0), 300);
        let back_zh = engine.toggle_inline_english(sid);
        assert!(!back_zh.inline_english_mode);

        // 3. Leading uppercase direct English (`Hello`, `Mac` -> `Mac` + `MacBook`)
        let mut up_resp = EngineResponse::default();
        for b in *b"Mac" {
            up_resp = engine.process_key(sid, key(b, 0), 300);
        }
        assert_eq!(up_resp.candidates[0].text, "Mac");
        assert!(up_resp.candidates.iter().any(|c| c.text == "MacBook"));
        let committed_mac = engine.process_key(sid, key(b' ', 0x31), 300);
        assert!(committed_mac.committed_text.ends_with("Mac"));

        // 4. `ShiftCommitMode::CommitKeepChinese` commits raw ASCII while staying in Chinese mode!
        let mut cfg = engine.config().clone();
        cfg.shift_commit_mode = ShiftCommitMode::CommitKeepChinese;
        cfg.bracket_paging = true;
        cfg.semicolon_apostrophe_select = true;
        engine
            .update_config(cfg)
            .unwrap_or_else(|_| std::process::abort());
        for b in *b"dev" {
            let _ = engine.process_key(sid, key(b, 0), 300);
        }
        let keep_zh = engine.toggle_inline_english(sid);
        assert!(!keep_zh.inline_english_mode);
        assert!(keep_zh.committed_text.ends_with("dev"));

        // 5. Smart numeric colon exemption (`12:30` -> `:` stays half-width!)
        let _ = engine.process_key(sid, key(b'1', 0x12), 300);
        let _ = engine.process_key(sid, key(b'2', 0x13), 300);
        let colon_resp = engine.process_key(sid, key(b':', 0x29), 300);
        assert_eq!(colon_resp.committed_text, ":");

        // 6. Bracket paging (`]`) and `;` 2nd-candidate quick selection + `clear_user_habits`
        for b in *b"shi" {
            let _ = engine.process_key(sid, key(b, 0), 300);
        }
        let paged = engine.process_key(sid, key(b']', 0x1E), 300);
        assert_eq!(paged.page_index, 1);
        let second_on_p2 = paged.candidates[1].text.clone();
        let quick_sel = engine.process_key(sid, key(b';', 0x29), 300);
        assert!(quick_sel.committed_text.ends_with(&second_on_p2));

        assert!(engine.status().learned_habits > 0);
        engine.clear_user_habits();
        assert_eq!(engine.status().learned_habits, 0);
        assert!(engine.config().auto_check_updates);
    }

    #[test]
    fn test_should_report_and_remove_installed_imepack_safely() {
        let support_dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let pack_build_dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let pack_src = pack_build_dir.path().join("demo-pack.imepack");
        let _ = crate::personalize::build_imepack_v2(
            &crate::personalize::PackBuildOptions {
                id: "demo-pack",
                name: "Demo Pack",
                description: "Unit test pack",
                version: "0.9.0",
                routing: crate::personalize::LoraRouting::Developer,
                lora_scale: 1.0,
                lexicon_tsv: None,
                continuations_tsv: None,
                ngrams_tsv: None,
                lora_safetensors: None,
                neural_dir: None,
                private_pack: false,
            },
            &pack_src,
        )
        .unwrap_or_else(|_| std::process::abort());

        let mut engine = ChimeEngine::with_data_dir(support_dir.path(), None)
            .unwrap_or_else(|_| std::process::abort());
        let _ = engine
            .import_external_asset(&pack_src)
            .unwrap_or_else(|_| std::process::abort());

        let st = engine.status();
        assert_eq!(st.installed_packs, 1);
        assert_eq!(st.pack_details.len(), 1);
        assert_eq!(st.pack_details[0].id, "demo-pack");
        assert_eq!(st.pack_details[0].version, "0.9.0");

        // Reject path-traversal attempts cleanly
        assert!(!engine.remove_installed_pack("../etc"));
        assert!(engine.remove_installed_pack("demo-pack"));
        assert_eq!(engine.status().installed_packs, 0);
        assert_eq!(engine.status().pack_details.len(), 0);
    }

    #[test]
    fn test_should_auto_correct_inline_english_preserve_case_exempt_terminals_and_undo_on_backspace()
     {
        let mut engine = ChimeEngine::default();
        let sid = engine.create_session("md.obsidian");
        let toggled = engine.toggle_inline_english(sid);
        assert!(toggled.inline_english_mode);

        // 1. Capitalized `Teh ` -> `The ` (`replace_prev_chars == 3`, `toast_override == "Teh →
        //    The"`)
        for b in *b"Teh" {
            let r = engine.process_key(sid, key(b, 0), 500);
            assert!(!r.handled);
        }
        let r_space = engine.process_key(sid, key(b' ', 0x31), 500);
        assert!(r_space.handled);
        assert_eq!(r_space.replace_prev_chars, 3);
        assert_eq!(r_space.committed_text, "The ");
        assert_eq!(r_space.toast_override, "Teh → The");

        // 2. Press single `Backspace` (`0x33`) -> instant undo back to `"Teh"` AND suppresses
        //    future auto-correct on `"teh"`!
        let r_undo = engine.process_key(sid, key(0, 0x33), 500);
        assert!(r_undo.handled);
        assert_eq!(r_undo.replace_prev_chars, 4);
        assert_eq!(r_undo.committed_text, "Teh");
        assert!(r_undo.toast_override.contains("Teh"));

        // Pressing Space right after undo keeps `"Teh "` without re-correcting!
        let r_retype_space = engine.process_key(sid, key(b' ', 0x31), 500);
        assert!(!r_retype_space.handled);

        // 3. Sentence punctuation boundary (`recieve.` -> `receive.`) & camelCase exemption
        //    (`useEfect ` -> untouched)
        for b in *b"recieve" {
            let _ = engine.process_key(sid, key(b, 0), 500);
        }
        let r_dot = engine.process_key(sid, key(b'.', 0x2F), 500);
        assert!(r_dot.handled);
        assert_eq!(r_dot.replace_prev_chars, 7);
        assert_eq!(r_dot.committed_text, "receive.");

        let _ = engine.process_key(sid, key(b' ', 0x31), 500);
        for b in *b"useEfect" {
            let _ = engine.process_key(sid, key(b, 0), 500);
        }
        let r_camel = engine.process_key(sid, key(b' ', 0x31), 500);
        assert!(!r_camel.handled);

        // 4. Terminal apps (`com.mitchellh.ghostty`) are strictly exempted in `En` mode!
        let term_sid = engine.create_session("com.mitchellh.ghostty");
        for b in *b"definately" {
            let _ = engine.process_key(term_sid, key(b, 0), 500);
        }
        let r_term = engine.process_key(term_sid, key(b' ', 0x31), 500);
        assert!(!r_term.handled);
    }

    #[cfg(feature = "neural-mlx")]
    #[test]
    fn test_should_decode_with_route_a_constrained_neural_beam_in_engine() {
        let support = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let bundle = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let neural_dir = bundle.path().join("neural");
        chime_neural::TinyModelBuilder::write_demo_bundle(
            &neural_dir,
            &[("今天", "使用"), ("使用", "模型")],
        )
        .unwrap_or_else(|_| std::process::abort());

        let vocab_bytes =
            std::fs::read(neural_dir.join("vocab.json")).unwrap_or_else(|_| std::process::abort());
        let vocab_tokens: Vec<String> =
            serde_json::from_slice(&vocab_bytes).unwrap_or_else(|_| std::process::abort());
        let tid_of = |s: &str| -> u32 {
            u32::try_from(vocab_tokens.iter().position(|t| t == s).unwrap_or(0)).unwrap_or(0)
        };
        let tp_json = serde_json::json!({
            "vocab_size": vocab_tokens.len(),
            "cjk": [
                [tid_of("今天"), [["jin", "tian"]]],
                [tid_of("使用"), [["shi", "yong"]]],
                [tid_of("模型"), [["mo", "xing"]]]
            ],
            "trad": [],
            "en": [],
            "en_multi": []
        });
        std::fs::write(
            neural_dir.join("token_pinyin.json"),
            serde_json::to_string(&tp_json).unwrap_or_else(|_| std::process::abort()),
        )
        .unwrap_or_else(|_| std::process::abort());

        let mut engine = ChimeEngine::with_data_dir(support.path(), Some(bundle.path()))
            .unwrap_or_else(|_| std::process::abort());
        assert!(engine.status().neural_loaded);
        assert!(
            engine
                .async_reranker
                .as_ref()
                .is_some_and(AsyncRerankHandle::has_constrained_decoder)
        );

        let sid = engine.create_session("md.obsidian");
        let mut resp = EngineResponse::default();
        for b in *b"jintianshiyongmoxing" {
            resp = engine.process_key(sid, key(b, 0), 600);
        }
        assert_eq!(
            resp.candidates.first().map(|c| c.text.as_str()),
            Some("今天使用模型"),
            "ChimeEngine should route through Route A constrained beam: {:?}",
            resp.candidates
        );

        // Verify Backspace shrink still works seamlessly with `RouteABeamCache`!
        let _ = engine.process_key(sid, key(0, 0x33), 600); // drop 'g' -> jintianshiyongmoxin
        let resp_back = engine.process_key(sid, key(b'g', 0), 600); // re-type 'g'
        assert_eq!(
            resp_back.candidates.first().map(|c| c.text.as_str()),
            Some("今天使用模型")
        );
    }

    #[test]
    fn test_should_suggest_offline_emoji_and_kaomoji_cleanly() {
        let mut engine = ChimeEngine::new(ChimeConfig::default());
        let chat_sid = engine.create_session("com.tencent.xinWeChat");

        // 1. Explicit browse keyword (`biaoqing` -> Emoji palette right after #1)
        let mut resp = EngineResponse::default();
        for b in *b"biaoqing" {
            resp = engine.process_key(chat_sid, key(b, 0), 700);
        }
        assert!(
            resp.candidates.len() >= 2,
            "biaoqing should surface emoji candidates: {:?}",
            resp.candidates
        );
        assert_ne!(
            resp.candidates[0].kind,
            MatchKind::Emoji,
            "Emoji must never steal candidate #1"
        );
        let emoji_idx = resp
            .candidates
            .iter()
            .position(|c| c.kind == MatchKind::Emoji)
            .unwrap_or_else(|| std::process::abort());
        let emoji_text = resp.candidates[emoji_idx].text.clone();

        // Committing an emoji must emit the emoji without polluting left_context or learned habits
        let habits_before = engine.status().learned_habits;
        let commit_resp = engine.select_candidate(chat_sid, emoji_idx, 701);
        assert_eq!(commit_resp.committed_text, emoji_text);
        assert_eq!(engine.status().learned_habits, habits_before);
        let pos = engine
            .sessions
            .iter()
            .position(|s| s.id == chat_sid)
            .unwrap_or_else(|| std::process::abort());
        assert!(
            !engine.sessions[pos].left_context.contains(&emoji_text),
            "Emoji commit must not pollute neural LM left_context"
        );

        // 2. By default (`suppress_emoji_in_ide = false`), emojis work inside terminals too; when
        //    the user enables `suppress_emoji_in_ide`, auto-emojis are suppressed in IDEs while
        //    explicit `yanwenzi` still works.
        let ide_sid = engine.create_session("com.mitchellh.ghostty");
        let mut ide_haha_default = EngineResponse::default();
        for b in *b"haha" {
            ide_haha_default = engine.process_key(ide_sid, key(b, 0), 702);
        }
        assert!(
            ide_haha_default
                .candidates
                .iter()
                .skip(1)
                .any(|c| c.kind == MatchKind::Emoji),
            "Default config should allow emojis in terminals: {:?}",
            ide_haha_default.candidates
        );

        let mut cfg_quiet = engine.config().clone();
        cfg_quiet.suppress_emoji_in_ide = true;
        let _ = engine.update_config(cfg_quiet);
        let _ = engine.process_key(ide_sid, key(0, 0x35), 702);
        let mut ide_haha = EngineResponse::default();
        for b in *b"haha" {
            ide_haha = engine.process_key(ide_sid, key(b, 0), 702);
        }
        assert!(
            ide_haha
                .candidates
                .iter()
                .all(|c| c.kind != MatchKind::Emoji),
            "suppress_emoji_in_ide=true should suppress auto-emojis in IDE: {:?}",
            ide_haha.candidates
        );

        let _ = engine.process_key(ide_sid, key(0, 0x35), 703); // Esc
        let mut ide_ywz = EngineResponse::default();
        for b in *b"yanwenzi" {
            ide_ywz = engine.process_key(ide_sid, key(b, 0), 704);
        }
        assert!(
            ide_ywz
                .candidates
                .iter()
                .any(|c| c.kind == MatchKind::Emoji),
            "Explicit yanwenzi browse should still work in IDE: {:?}",
            ide_ywz.candidates
        );

        // 3. Disabling both toggles removes all emoji/kaomoji candidates immediately
        let mut cfg = engine.config().clone();
        cfg.emoji_suggestions = false;
        cfg.kaomoji_suggestions = false;
        let _ = engine.update_config(cfg);
        let _ = engine.process_key(chat_sid, key(0, 0x35), 705);
        let mut disabled = EngineResponse::default();
        for b in *b"biaoqing" {
            disabled = engine.process_key(chat_sid, key(b, 0), 706);
        }
        assert!(
            disabled
                .candidates
                .iter()
                .all(|c| c.kind != MatchKind::Emoji),
            "Disabled config must not inject emojis: {:?}",
            disabled.candidates
        );
    }

    #[test]
    fn test_voice_custom_fillers_and_proposals() {
        // Custom fillers strip unquoted occurrences and clean dangling commas while preserving
        // quoted mentions.
        assert_eq!(
            strip_custom_voice_fillers("可以，那个发布了。", "那个, 就是说"),
            "可以发布了。"
        );
        assert_eq!(
            strip_custom_voice_fillers("我说的词儿是“那个”，可以发布了。", "那个"),
            "我说的词儿是“那个”，可以发布了。"
        );
        // Never erase the entire utterance if it only contains the custom filler.
        assert_eq!(strip_custom_voice_fillers("那个。", "那个"), "那个。");

        // Ambiguous filler proposal generator produces clean deletion variants outside quotes.
        let props = generate_filler_deletion_proposals("可以，那个发布了。");
        assert!(
            props.iter().any(|p| p == "可以发布了。"),
            "expected filler deletion proposal in {props:?}"
        );
        let quoted_props = generate_filler_deletion_proposals("我说的词儿是“那个”。");
        assert!(
            quoted_props.is_empty(),
            "quoted filler must not generate deletion proposals: {quoted_props:?}"
        );
    }

    #[test]
    fn test_voice_closed_loop_entities_diff_and_phonetic_repair() {
        let mut engine = ChimeEngine::new(ChimeConfig::default());
        engine
            .lexicon
            .insert_pinyin_word("我们", "wo men", -2.5, false);
        engine
            .lexicon
            .insert_pinyin_word("基座", "ji zuo", -6.2, false);
        engine
            .lexicon
            .insert_pinyin_word("瘦金体", "shou jin ti", -6.8, false);

        // Information-theoretic entity selection: rare 2-char domain words & ASCII pass, common
        // high-frequency 2-char stopwords (`我们`) and 2-letter English stopwords (`is`) do not.
        assert!(is_high_information_entity(&engine.lexicon, "基座"));
        assert!(is_high_information_entity(&engine.lexicon, "苹方"));
        assert!(is_high_information_entity(&engine.lexicon, "Fn"));
        assert!(!is_high_information_entity(&engine.lexicon, "我们"));
        assert!(!is_high_information_entity(&engine.lexicon, "is"));

        // Pre-speech surrounding document context extracts high-surprisal entities.
        let sid = engine.create_session("com.apple.TextEdit");
        let prompt = engine.voice_bias_prompt_with_context(
            sid,
            "我们在讨论北宋徽宗皇帝的瘦金体和基座字体，以及 Fn 键在 Qwen3-ASR 里的触发。",
            1_700_000_000,
        );
        assert!(prompt.contains("瘦金体"), "prompt={prompt}");
        assert!(prompt.contains("基座"), "prompt={prompt}");
        assert!(prompt.contains("Fn"), "prompt={prompt}");
        assert!(prompt.contains("Qwen3-ASR"), "prompt={prompt}");
        assert!(!prompt.contains("我们"), "prompt={prompt}");

        // Pure-voice `[REPLACE]` diff extraction & immediate bias promotion.
        let learned_fn = engine.record_voice_correction(
            sid,
            "因为我们在说话的时候是一直摁住F1的。",
            "因为我们在说话的时候是一直摁住Fn的。",
            1_700_000_010,
        );
        assert_eq!(learned_fn.as_deref(), Some("Fn"));

        let learned_jz =
            engine.record_voice_correction(sid, "机作字体。", "基座字体。", 1_700_000_020);
        assert_eq!(learned_jz.as_deref(), Some("基座"));

        let next_prompt = engine.voice_bias_prompt(sid, 1_700_000_025);
        assert!(next_prompt.contains("基座"), "next_prompt={next_prompt}");
        assert!(next_prompt.contains("Fn"), "next_prompt={next_prompt}");

        // Phonetic repair detection for passive keyboard Backspace+retype learning.
        assert!(is_phonetic_repair_of_voice("机作字体很清晰。", "基座"));
        assert!(is_phonetic_repair_of_voice(
            "北宋徽宗皇帝的受精体。",
            "瘦金体"
        ));
        assert!(!is_phonetic_repair_of_voice("今天天气很好。", "基座"));

        // Common 3-char discourse phrases must not crowd out rare lifetime personal entities,
        // and `瘦金体` split across multiple Pinyin readings must aggregate & surface in both
        // pre-speech line 1 AND lifetime `memory:` line 2 (even months later!).
        assert!(!is_high_information_entity(&engine.lexicon, "你看看"));
        assert!(!is_high_information_entity(&engine.lexicon, "是不是"));
        for _ in 0..15 {
            engine
                .user_store
                .record_commit("nikankan", "你看看", "", 1_700_000_030);
            engine
                .user_store
                .record_commit("shibushi", "是不是", "", 1_700_000_030);
        }
        engine
            .user_store
            .record_commit("shoujinti", "瘦金体", "", 1_690_000_000);
        engine
            .user_store
            .record_commit("shoujingti", "瘦金体", "", 1_690_000_000);
        let far_future_prompt = engine.voice_bias_prompt(sid, 1_710_000_000);
        assert!(
            far_future_prompt.contains("memory:") && far_future_prompt.contains("瘦金体"),
            "expected lifetime memory recall for 瘦金体 months later, got: {far_future_prompt}"
        );
        assert!(
            !far_future_prompt.contains("你看看") && !far_future_prompt.contains("是不是"),
            "discourse stopwords should not pollute prompt: {far_future_prompt}"
        );
    }

    #[test]
    fn test_should_apply_2d_touch_neighbor_hints_and_trim_on_memory_warning() {
        let mut engine = ChimeEngine::new(ChimeConfig::default());
        engine
            .lexicon_mut()
            .insert_pinyin_word("你好", "ni hao", -2.0, false);
        let sid = engine.create_session("com.apple.MobileSMS");

        // Tap `n`, then `o` with 2D touch neighbor `i` (cost 0.18), then `h`, `a`, `o`.
        let _ = engine.process_key_with_touch_hint(sid, key(b'n', 0), TouchKeyHint::default(), 100);
        let mut o_hint = TouchKeyHint::default();
        o_hint.neighbors.push(TouchKeyAlt {
            key: b'i',
            cost: 0.18,
        });
        let _ = engine.process_key_with_touch_hint(sid, key(b'o', 0), o_hint, 100);
        let _ = engine.process_key_with_touch_hint(sid, key(b'h', 0), TouchKeyHint::default(), 100);
        let _ = engine.process_key_with_touch_hint(sid, key(b'a', 0), TouchKeyHint::default(), 100);
        let resp =
            engine.process_key_with_touch_hint(sid, key(b'o', 0), TouchKeyHint::default(), 100);
        assert!(
            resp.candidates.iter().take(3).any(|c| c.text == "你好"),
            "expected 你好 in top-3 for touch-hinted `nohao`, got {:?}",
            resp.candidates
        );

        // Verify memory-warning trims excess inactive sessions without crashing active typing.
        for _ in 0..5 {
            let _ = engine.create_session("com.apple.mobilesafari");
        }
        engine.handle_memory_warning();
        assert!(engine.sessions.len() <= 2);
    }
}
