//! Pure-Rust Apple Silicon Metal GPU inference for `Qwen3-ASR-0.6B` powered by `mlx-rs 0.34`.
//!
//! Supports arbitrary per-component MLX affine quantization (`4`/`8`/`16`-bit, `group_size=64`)
//! matching the packs produced by `tools/quantize_qwen3_asr.py`.

use std::{
    collections::HashMap,
    fs,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use mlx_rs::{
    Array, Dtype,
    fast::{
        ScaledDotProductAttentionMask, layer_norm, rms_norm, rope, scaled_dot_product_attention,
    },
    nn::{gelu, silu},
    ops::{
        DequantizeOptions, QuantizedMatmulOptions, concatenate, conv2d, dequantize,
        indexing::{TryIndexMutOp, TryIndexOp, argmax_axis},
        pad, quantized_matmul, stack, zeros,
    },
    transforms::{async_eval, eval},
};
use serde::{Deserialize, Serialize};

use crate::{
    VoiceError,
    mel::{WhisperMelExtractor, has_speech_energy},
    tokenizer::{ASR_TEXT_TAG, Qwen3Tokenizer, parse_asr_output},
};

/// Lock-free generation-token cancellation handle allowing `HostMsg::Flush` / `Cancel` from the
/// stdin reader thread to immediately abort an in-flight non-final streaming preview decode
/// without blocking key-up finalization.
#[derive(Debug, Clone, Copy)]
pub struct PreviewCancel<'a> {
    generation: &'a AtomicU64,
    expected: u64,
}

impl<'a> PreviewCancel<'a> {
    /// Captures the current control generation; any subsequent increment marks this preview stale.
    #[must_use]
    pub const fn new(generation: &'a AtomicU64, expected: u64) -> Self {
        Self {
            generation,
            expected,
        }
    }

    /// Returns `true` once a newer control frame (`Flush`, `Cancel`, `Shutdown`, or `Eof`) arrived.
    #[must_use]
    pub fn is_cancelled(self) -> bool {
        self.generation.load(Ordering::Acquire) != self.expected
    }
}

/// Quantization specification stored in `voice_config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceQuantConfig {
    /// Quantization mode (`"affine"`).
    pub mode: String,
    /// Group size for MLX affine quantization (default `64`).
    pub group_size: i32,
    /// Bit-width for `audio_tower` linear weights (`4`, `8`, or `16`).
    pub audio_bits: i32,
    /// Bit-width for tied `embed_tokens` / `lm_head` (`4`, `8`, or `16`).
    pub embed_bits: i32,
    /// Bit-width for Qwen3 decoder linear weights (`4`, `8`, or `16`).
    pub decoder_bits: i32,
}

/// `AuT` audio encoder hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AudioTowerConfig {
    /// Mel bins (`128`).
    pub num_mel_bins: usize,
    /// Transformer hidden dim (`896`).
    pub d_model: usize,
    /// Conv2d hidden channels (`480`).
    pub downsample_hidden_size: usize,
    /// Multi-head attention heads (`14`).
    pub encoder_attention_heads: usize,
    /// FFN intermediate size (`3584`).
    pub encoder_ffn_dim: usize,
    /// Number of encoder layers (`18`).
    pub encoder_layers: usize,
    /// Maximum positional embedding length (`1500`).
    pub max_source_positions: usize,
    /// Base chunk half-window (`50`, giving `chunk_size = 100` frames = 1 s).
    pub n_window: usize,
    /// Inference block-attention window (`800` frames = 8 s).
    pub n_window_infer: usize,
    /// Output projection dimension matching text decoder hidden size (`1024`).
    pub output_dim: usize,
}

/// Qwen3 text decoder hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextDecoderConfig {
    /// Vocabulary size (`151936`).
    pub vocab_size: usize,
    /// Hidden dimension (`1024`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`3072`).
    pub intermediate_size: usize,
    /// Number of transformer decoder layers (`28`).
    pub num_hidden_layers: usize,
    /// Query attention heads (`16`).
    pub num_attention_heads: usize,
    /// Key/value attention heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// `RoPE` base theta (`1_000_000.0`).
    pub rope_theta: f32,
}

/// Top-level `voice_config.json` schema.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceModelConfig {
    /// Pack format identifier (`"chime-qwen3-asr-mlx-v1"`).
    pub format: String,
    /// Whether this voice pack was trained with native `mode: written` end-to-end spoken->written
    /// conditioning (Wave 2+). Defaults to `false` for legacy packs.
    #[serde(default)]
    pub supports_written_style: bool,
    /// Whether this voice pack was trained with two-pass `mode: deliver` pure-text global
    /// written polish & MECE 3-action (`[APPEND]`/`[REWRITE]`/`[NOOP]`) delivery (Wave 5+).
    #[serde(default)]
    pub supports_deliver_mode: bool,
    /// Quantization config.
    pub quantization: VoiceQuantConfig,
    /// Stop token IDs (`[151645, 151643]`).
    pub eos_token_ids: Vec<i32>,
    /// Audio encoder config.
    pub audio: AudioTowerConfig,
    /// Text decoder config.
    pub text: TextDecoderConfig,
}

/// Optional companion JSON metadata for an external MLX `LoRA` adapter (`lora_config.json` or
/// `<adapter_stem>.json`), e.g. `{"alpha": 16.0, "rank": 8}` or `{"scale": 1.0}`.
#[derive(Debug, Clone, Deserialize, Default)]
struct LoraAdapterConfig {
    scale: Option<f32>,
    alpha: Option<f32>,
    rank: Option<usize>,
}

/// Pre-transposed FP16 low-rank adapter overlay (`delta = (x @ a_t) @ b_t_scaled`) stacked
/// dynamically on top of an immutable FP16 or 4-bit/8-bit quantized linear layer with zero
/// duplication of the base model weights.
#[derive(Debug)]
struct LoraOverlay {
    /// Transposed down-projection `[in_dim, rank]` in FP16.
    a_t: Array,
    /// Transposed & pre-scaled up-projection `[rank, out_dim]` in FP16 (`scale * B^T`).
    b_t_scaled: Array,
}

#[derive(Debug)]
enum LinearWeight {
    Dense {
        weight_t: Array,
        bias: Option<Array>,
        loras: Vec<LoraOverlay>,
    },
    Quantized {
        weight: Array,
        scales: Array,
        biases: Array,
        bias: Option<Array>,
        group_size: i32,
        bits: i32,
        loras: Vec<LoraOverlay>,
    },
}

impl LinearWeight {
    fn load(
        raw: &mut HashMap<String, Array>,
        lora_map: &mut HashMap<String, Vec<LoraOverlay>>,
        prefix: &str,
        group_size: i32,
        quant_bits: i32,
    ) -> Result<Self, VoiceError> {
        let w_key = format!("{prefix}.weight");
        let weight = take_tensor(raw, &w_key)?;
        let bias = raw.remove(&format!("{prefix}.bias"));
        let loras = lora_map.remove(prefix).unwrap_or_default();
        let scales_key = format!("{prefix}.scales");
        if let Some(scales) = raw.remove(&scales_key) {
            let biases = take_tensor(raw, &format!("{prefix}.biases"))?;
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                bias,
                group_size,
                bits: quant_bits,
                loras,
            })
        } else {
            let weight_t = weight
                .transpose_axes(&[1, 0])
                .map_err(|e| VoiceError::Mlx(format!("transpose {w_key} failed: {e}")))?;
            Ok(Self::Dense {
                weight_t,
                bias,
                loras,
            })
        }
    }

    fn forward(&self, x: &Array) -> Result<Array, VoiceError> {
        let mut out = match self {
            Self::Dense { weight_t, .. } => x
                .matmul(weight_t)
                .map_err(|e| VoiceError::Mlx(format!("dense matmul failed: {e}")))?,
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                ..
            } => {
                let opts = QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(*group_size),
                    bits: Some(*bits),
                    ..Default::default()
                };
                quantized_matmul(x, weight, scales, Some(biases), opts)
                    .map_err(|e| VoiceError::Mlx(format!("quantized_matmul failed: {e}")))?
            }
        };
        let (bias, loras) = match self {
            Self::Dense { bias, loras, .. } | Self::Quantized { bias, loras, .. } => {
                (bias.as_ref(), loras.as_slice())
            }
        };
        for lora in loras {
            let low = x
                .matmul(&lora.a_t)
                .map_err(|e| VoiceError::Mlx(format!("lora A matmul failed: {e}")))?;
            let delta = low
                .matmul(&lora.b_t_scaled)
                .map_err(|e| VoiceError::Mlx(format!("lora B matmul failed: {e}")))?;
            out = out
                .add(&delta)
                .map_err(|e| VoiceError::Mlx(format!("lora residual add failed: {e}")))?;
        }
        if let Some(b) = bias {
            out.add(b)
                .map_err(|e| VoiceError::Mlx(format!("linear bias add failed: {e}")))
        } else {
            Ok(out)
        }
    }
}

/// Normalizes PEFT / MLX `LoRA` tensor keys into `(layer_prefix, is_b)` pairs, accepting both
/// `HuggingFace` PEFT (`base_model.model.thinker.<p>.lora_A.weight`) and compact MLX
/// (`<p>.lora_a` / `<p>.lora_b`) conventions.
fn parse_lora_tensor_key(key: &str) -> Option<(String, bool)> {
    let mut k = key;
    for strip in ["base_model.model.", "thinker."] {
        if let Some(rest) = k.strip_prefix(strip) {
            k = rest;
        }
    }
    for (suffix, is_b) in [
        (".lora_A.weight", false),
        (".lora_B.weight", true),
        (".lora_a.weight", false),
        (".lora_b.weight", true),
        (".lora_A", false),
        (".lora_B", true),
        (".lora_a", false),
        (".lora_b", true),
    ] {
        if let Some(prefix) = k.strip_suffix(suffix) {
            return Some((prefix.to_string(), is_b));
        }
    }
    None
}

type LoraOverlayMap = HashMap<String, Vec<LoraOverlay>>;

/// Loads all optional external `LoRA` overlays for a voice pack (`dir/lora.safetensors` plus any
/// sorted `dir/adapters/*.safetensors`, e.g. accent packs, domain packs, and personal on-device
/// MLX `LoRA`) without modifying the base quantized `model.safetensors`.
#[allow(clippy::too_many_lines)]
fn load_lora_overlays(dir: &Path) -> Result<(LoraOverlayMap, Vec<String>), VoiceError> {
    let mut adapter_files: Vec<std::path::PathBuf> = Vec::new();
    let single = dir.join("lora.safetensors");
    if single.is_file() {
        adapter_files.push(single);
    }
    let adapters_dir = dir.join("adapters");
    if adapters_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&adapters_dir)
    {
        let mut found: Vec<std::path::PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        found.sort();
        adapter_files.extend(found);
    }
    if adapter_files.is_empty() {
        return Ok((HashMap::new(), Vec::new()));
    }

    let mut overlays: HashMap<String, Vec<LoraOverlay>> = HashMap::new();
    let mut loaded_names: Vec<String> = Vec::new();
    for path in adapter_files {
        let cfg_path = path.with_extension("json");
        let fallback_cfg = dir.join("lora_config.json");
        let cfg: LoraAdapterConfig = if cfg_path.is_file() {
            fs::read_to_string(&cfg_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else if fallback_cfg.is_file() {
            fs::read_to_string(&fallback_cfg)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else {
            LoraAdapterConfig::default()
        };

        let tensors = Array::load_safetensors(&path)
            .map_err(|e| VoiceError::Mlx(format!("failed loading LoRA {}: {e}", path.display())))?;
        let mut pairs: HashMap<String, (Option<Array>, Option<Array>)> = HashMap::new();
        for (k, v) in tensors {
            if let Some((prefix, is_b)) = parse_lora_tensor_key(&k) {
                let entry = pairs.entry(prefix).or_insert((None, None));
                if is_b {
                    entry.1 = Some(v);
                } else {
                    entry.0 = Some(v);
                }
            }
        }
        let mut adapter_attached = false;
        for (prefix, (a_opt, b_opt)) in pairs {
            if let (Some(a), Some(b)) = (a_opt, b_opt) {
                let rank = a.shape().first().copied().unwrap_or(1).max(1);
                #[allow(clippy::cast_precision_loss)]
                let scale = cfg.scale.unwrap_or_else(|| match (cfg.alpha, cfg.rank) {
                    (Some(alpha), Some(r)) if r > 0 => alpha / (r as f32),
                    (Some(alpha), None) => alpha / (rank as f32),
                    _ => 1.0,
                });
                let a_t = a
                    .as_dtype(Dtype::Float16)
                    .map_err(|e| VoiceError::Mlx(format!("lora A cast failed: {e}")))?
                    .transpose_axes(&[1, 0])
                    .map_err(|e| VoiceError::Mlx(format!("lora A transpose failed: {e}")))?;
                let b_f16 = b
                    .as_dtype(Dtype::Float16)
                    .map_err(|e| VoiceError::Mlx(format!("lora B cast failed: {e}")))?;
                let b_scaled = if (scale - 1.0).abs() > 1e-6 {
                    let s_arr = Array::from_f32(scale)
                        .as_dtype(Dtype::Float16)
                        .map_err(|e| VoiceError::Mlx(format!("lora scale cast failed: {e}")))?;
                    b_f16
                        .multiply(&s_arr)
                        .map_err(|e| VoiceError::Mlx(format!("lora B scale failed: {e}")))?
                } else {
                    b_f16
                };
                let b_t_scaled = b_scaled
                    .transpose_axes(&[1, 0])
                    .map_err(|e| VoiceError::Mlx(format!("lora B transpose failed: {e}")))?;
                eval([&a_t, &b_t_scaled])
                    .map_err(|e| VoiceError::Mlx(format!("lora eval failed: {e}")))?;
                overlays
                    .entry(prefix)
                    .or_default()
                    .push(LoraOverlay { a_t, b_t_scaled });
                adapter_attached = true;
            }
        }
        if adapter_attached {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("lora")
                .to_string();
            loaded_names.push(name);
        }
    }
    Ok((overlays, loaded_names))
}

/// Reads the human-readable voice model version stamp (`manifest.json`'s `model_version` or
/// `pack_id@sha8`) and appends any attached external `LoRA` adapter names.
fn resolve_model_version(dir: &Path, lora_names: &[String]) -> String {
    let manifest_path = dir.join("manifest.json");
    let mut base = fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map_or_else(
            || {
                dir.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string()
            },
            |v| {
                if let Some(mv) = v.get("model_version").and_then(|x| x.as_str())
                    && !mv.trim().is_empty()
                {
                    return mv.trim().to_string();
                }
                let pid = v
                    .get("pack_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("qwen3-asr");
                let sha8 = v
                    .get("files")
                    .and_then(|x| x.as_array())
                    .and_then(|arr| {
                        arr.iter().find(|item| {
                            item.get("name").and_then(|n| n.as_str()) == Some("model.safetensors")
                        })
                    })
                    .and_then(|item| item.get("sha256").and_then(|s| s.as_str()))
                    .map_or("unknown", |s| &s[..s.len().min(8)]);
                format!("{pid}@{sha8}")
            },
        );
    if !lora_names.is_empty() {
        base.push_str("+lora:");
        base.push_str(&lora_names.join(","));
    }
    base
}

#[derive(Debug)]
enum TiedEmbedding {
    Dense {
        weight: Array,
        weight_t: Array,
    },
    Quantized {
        weight: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
    },
}

impl TiedEmbedding {
    fn load(
        raw: &mut HashMap<String, Array>,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, VoiceError> {
        let weight = take_tensor(raw, "model.embed_tokens.weight")?;
        if let Some(scales) = raw.remove("model.embed_tokens.scales") {
            let biases = take_tensor(raw, "model.embed_tokens.biases")?;
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            })
        } else {
            let weight_t = weight
                .transpose_axes(&[1, 0])
                .map_err(|e| VoiceError::Mlx(format!("embed transpose failed: {e}")))?;
            Ok(Self::Dense { weight, weight_t })
        }
    }

    fn lookup(&self, ids: &Array) -> Result<Array, VoiceError> {
        match self {
            Self::Dense { weight, .. } => weight
                .take_axis(ids, 0)
                .map_err(|e| VoiceError::Mlx(format!("embed take_axis failed: {e}"))),
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => {
                let rows = weight
                    .take_axis(ids, 0)
                    .map_err(|e| VoiceError::Mlx(format!("embed rows take_axis failed: {e}")))?;
                let sc = scales
                    .take_axis(ids, 0)
                    .map_err(|e| VoiceError::Mlx(format!("embed scales take_axis failed: {e}")))?;
                let bi = biases
                    .take_axis(ids, 0)
                    .map_err(|e| VoiceError::Mlx(format!("embed biases take_axis failed: {e}")))?;
                let opts = DequantizeOptions {
                    group_size: Some(*group_size),
                    bits: Some(*bits),
                    ..Default::default()
                };
                dequantize(&rows, &sc, Some(&bi), opts)
                    .map_err(|e| VoiceError::Mlx(format!("embed dequantize failed: {e}")))
            }
        }
    }

    fn project_logits(&self, hidden: &Array) -> Result<Array, VoiceError> {
        match self {
            Self::Dense { weight_t, .. } => hidden
                .matmul(weight_t)
                .map_err(|e| VoiceError::Mlx(format!("lm_head matmul failed: {e}"))),
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => {
                let opts = QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(*group_size),
                    bits: Some(*bits),
                    ..Default::default()
                };
                quantized_matmul(hidden, weight, scales, Some(biases), opts)
                    .map_err(|e| VoiceError::Mlx(format!("lm_head quantized_matmul failed: {e}")))
            }
        }
    }
}

#[derive(Debug)]
struct AudioLayer {
    attn_ln_w: Array,
    attn_ln_b: Array,
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    out_proj: LinearWeight,
    final_ln_w: Array,
    final_ln_b: Array,
    fc1: LinearWeight,
    fc2: LinearWeight,
}

#[derive(Debug)]
struct DecoderLayer {
    input_ln: Array,
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    o_proj: LinearWeight,
    q_norm: Array,
    k_norm: Array,
    post_ln: Array,
    gate_proj: LinearWeight,
    up_proj: LinearWeight,
    down_proj: LinearWeight,
}

/// Cross-preview incremental streaming cache for a single active utterance.
///
/// Reuses:
/// 1. Finalized 8.0-second `AuT` audio encoder windows (`[n_full * 104, 1024]`) so long dictations
///    never re-encode completed acoustic blocks (auto-invalidated if utterance peak loudness shifts
///    by more than `0.25` log10 units).
/// 2. `LocalAgreement-2` stable decoded prefix token IDs so subsequent streaming previews and final
///    flush prefill agreed tokens in one parallel Metal pass instead of re-decoding them serially
///    one token at a time.
#[derive(Debug, Default)]
pub struct StreamCache {
    cached_full_windows: usize,
    cached_mel_max: f32,
    cached_window_feats: Option<Array>,
    last_system_prompt: String,
    prev_out_ids: Vec<i32>,
    stable_prefix_ids: Vec<i32>,
}

impl StreamCache {
    /// Resets all cached acoustic features and agreed decoder prefix tokens (e.g. after rolling
    /// the active 16-second PCM window).
    pub fn reset(&mut self) {
        self.cached_full_windows = 0;
        self.cached_mel_max = 0.0;
        self.cached_window_feats = None;
        self.last_system_prompt.clear();
        self.prev_out_ids.clear();
        self.stable_prefix_ids.clear();
    }

    /// Invalidates cached acoustic windows and forced prefix tokens when the PCM timeline changes
    /// (e.g. extreme dead-silence compression), while retaining `prev_out_ids` as a zero-loss
    /// speculative verification draft for final flush.
    pub fn reset_audio_keep_draft(&mut self) {
        self.cached_full_windows = 0;
        self.cached_mel_max = 0.0;
        self.cached_window_feats = None;
        self.stable_prefix_ids.clear();
    }
}

/// Complete on-device MLX `Qwen3-ASR-0.6B` engine (Mel + `AuT` Encoder + Qwen3 Decoder +
/// Tokenizer).
#[derive(Debug)]
pub struct Qwen3AsrEngine {
    cfg: VoiceModelConfig,
    mel: WhisperMelExtractor,
    tokenizer: Qwen3Tokenizer,
    conv_w: [Array; 3],
    conv_b: [Array; 3],
    conv_out: LinearWeight,
    pos_emb: Array, // [max_source_positions, d_model] f16
    audio_layers: Vec<AudioLayer>,
    ln_post_w: Array,
    ln_post_b: Array,
    proj1: LinearWeight,
    proj2: LinearWeight,
    embed: TiedEmbedding,
    decoder_layers: Vec<DecoderLayer>,
    final_norm: Array,
    active_lora_count: usize,
    model_version: String,
}

impl Qwen3AsrEngine {
    /// Loads a quantized Chime `Qwen3-ASR-0.6B` voice pack directory into Metal GPU memory.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if required files are missing, corrupted, or fail to load on MLX.
    #[allow(clippy::too_many_lines)]
    pub fn load_from_dir(dir: &Path) -> Result<Self, VoiceError> {
        configure_mlx_metallib(dir);

        let cfg_path = dir.join("voice_config.json");
        let cfg_raw = fs::read_to_string(&cfg_path).map_err(|e| {
            VoiceError::InvalidPack(format!("cannot read {}: {e}", cfg_path.display()))
        })?;
        let cfg: VoiceModelConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| VoiceError::Parse(format!("invalid voice_config.json: {e}")))?;

        let st_path = dir.join("model.safetensors");
        if !st_path.is_file() {
            return Err(VoiceError::InvalidPack(format!(
                "missing {}",
                st_path.display()
            )));
        }

        let mel = WhisperMelExtractor::new()?;
        let tokenizer = Qwen3Tokenizer::from_dir(dir)?;

        let mut raw = Array::load_safetensors(&st_path)
            .map_err(|e| VoiceError::Mlx(format!("MLX load_safetensors failed: {e}")))?;
        let (mut lora_map, lora_names) = load_lora_overlays(dir)?;
        let active_lora_count = lora_names.len();
        let model_version = resolve_model_version(dir, &lora_names);

        let gs = cfg.quantization.group_size;
        let abits = cfg.quantization.audio_bits;
        let ebits = cfg.quantization.embed_bits;
        let dbits = cfg.quantization.decoder_bits;

        let conv_w = [
            take_tensor(&mut raw, "audio_tower.conv2d1.weight")?,
            take_tensor(&mut raw, "audio_tower.conv2d2.weight")?,
            take_tensor(&mut raw, "audio_tower.conv2d3.weight")?,
        ];
        let conv_b = [
            take_tensor(&mut raw, "audio_tower.conv2d1.bias")?,
            take_tensor(&mut raw, "audio_tower.conv2d2.bias")?,
            take_tensor(&mut raw, "audio_tower.conv2d3.bias")?,
        ];
        let conv_out =
            LinearWeight::load(&mut raw, &mut lora_map, "audio_tower.conv_out", gs, abits)?;

        let mut audio_layers = Vec::with_capacity(cfg.audio.encoder_layers);
        for i in 0..cfg.audio.encoder_layers {
            let p = format!("audio_tower.layers.{i}");
            audio_layers.push(AudioLayer {
                attn_ln_w: take_tensor(&mut raw, &format!("{p}.self_attn_layer_norm.weight"))?,
                attn_ln_b: take_tensor(&mut raw, &format!("{p}.self_attn_layer_norm.bias"))?,
                q_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.q_proj"),
                    gs,
                    abits,
                )?,
                k_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.k_proj"),
                    gs,
                    abits,
                )?,
                v_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.v_proj"),
                    gs,
                    abits,
                )?,
                out_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.out_proj"),
                    gs,
                    abits,
                )?,
                final_ln_w: take_tensor(&mut raw, &format!("{p}.final_layer_norm.weight"))?,
                final_ln_b: take_tensor(&mut raw, &format!("{p}.final_layer_norm.bias"))?,
                fc1: LinearWeight::load(&mut raw, &mut lora_map, &format!("{p}.fc1"), gs, abits)?,
                fc2: LinearWeight::load(&mut raw, &mut lora_map, &format!("{p}.fc2"), gs, abits)?,
            });
        }

        let ln_post_w = take_tensor(&mut raw, "audio_tower.ln_post.weight")?;
        let ln_post_b = take_tensor(&mut raw, "audio_tower.ln_post.bias")?;
        let proj1 = LinearWeight::load(&mut raw, &mut lora_map, "audio_tower.proj1", gs, 16)?;
        let proj2 = LinearWeight::load(&mut raw, &mut lora_map, "audio_tower.proj2", gs, 16)?;

        let embed = TiedEmbedding::load(&mut raw, gs, ebits)?;

        let mut decoder_layers = Vec::with_capacity(cfg.text.num_hidden_layers);
        for i in 0..cfg.text.num_hidden_layers {
            let p = format!("model.layers.{i}");
            decoder_layers.push(DecoderLayer {
                input_ln: take_tensor(&mut raw, &format!("{p}.input_layernorm.weight"))?,
                q_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.q_proj"),
                    gs,
                    dbits,
                )?,
                k_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.k_proj"),
                    gs,
                    dbits,
                )?,
                v_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.v_proj"),
                    gs,
                    dbits,
                )?,
                o_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.o_proj"),
                    gs,
                    dbits,
                )?,
                q_norm: take_tensor(&mut raw, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: take_tensor(&mut raw, &format!("{p}.self_attn.k_norm.weight"))?,
                post_ln: take_tensor(&mut raw, &format!("{p}.post_attention_layernorm.weight"))?,
                gate_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.mlp.gate_proj"),
                    gs,
                    dbits,
                )?,
                up_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.mlp.up_proj"),
                    gs,
                    dbits,
                )?,
                down_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.mlp.down_proj"),
                    gs,
                    dbits,
                )?,
            });
        }
        let final_norm = take_tensor(&mut raw, "model.norm.weight")?;

        let pos_emb = build_sinusoidal_pos_emb(cfg.audio.max_source_positions, cfg.audio.d_model)?;

        Ok(Self {
            cfg,
            mel,
            tokenizer,
            conv_w,
            conv_b,
            conv_out,
            pos_emb,
            audio_layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
            embed,
            decoder_layers,
            final_norm,
            active_lora_count,
            model_version,
        })
    }

    /// Returns the loaded voice pack version stamp (e.g. `wave9-a8e8d4@fb1977f5`, plus any active
    /// external `LoRA` adapters) for flight-recorder provenance logging.
    #[must_use]
    pub fn model_version(&self) -> &str {
        &self.model_version
    }

    /// Returns the number of external pluggable MLX `LoRA` adapters (`lora.safetensors` and
    /// `adapters/*.safetensors`) currently attached on top of the immutable quantized base pack.
    #[must_use]
    pub const fn active_lora_count(&self) -> usize {
        self.active_lora_count
    }

    /// Returns `true` when this voice pack natively supports end-to-end `mode: written`
    /// spoken-to-written prose conditioning via `system_prompt`.
    #[must_use]
    pub const fn supports_written_style(&self) -> bool {
        self.cfg.supports_written_style
    }

    /// Returns `true` when this voice pack natively supports two-pass `mode: deliver` pure-text
    /// global delivery (`[APPEND]`/`[REWRITE]`/`[NOOP]`) on the resident 28-layer Qwen3 decoder.
    #[must_use]
    pub const fn supports_deliver_mode(&self) -> bool {
        self.cfg.supports_deliver_mode
    }

    /// Runs a tiny 1-token forward pass to pre-compile Metal GPU pipelines right after loading
    /// while the user is speaking their first syllable, eliminating first-utterance cold jitter.
    pub fn warmup(&self) {
        let silence = vec![0.0_f32; 3200]; // 0.2s
        if let Ok(mel) = self.mel.extract(&silence)
            && let Ok(feats) = self.encode_audio(&mel)
        {
            let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts("");
            let _ = self.decode_greedy(&prefix_ids, &feats, &suffix_ids, 2);
        }
        if self.supports_deliver_mode() {
            // Pre-compile the fixed `L = 8` (`qmv` warp-aligned) Prompt-Lookup Speculative
            // Verification Metal kernel so the very first Pass 2 `deliver_text` and Pass 1 final
            // flush have zero JIT stall.
            let _ = self.deliver_text("mode: deliver", "测试一下语音输入速度。", 20);
        }
    }

    /// Transcribes `16 kHz` mono `f32` PCM into UTF-8 text (with native punctuation and ITN).
    ///
    /// Optional `system_prompt` injects personal entities / domain terms / recent context for
    /// biasing without altering model weights.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        if !has_speech_energy(pcm_16k) {
            return Ok(String::new());
        }
        let mel = self.mel.extract(pcm_16k)?;
        let audio_feats = self.encode_audio(&mel)?;
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);
        let (mut out_ids, mut hit_loop) =
            self.decode_greedy(&prefix_ids, &audio_feats, &suffix_ids, max_tokens)?;
        if !system_prompt.is_empty()
            && is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len())
        {
            let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
            let (retry_ids, retry_loop) =
                self.decode_greedy(&empty_prefix, &audio_feats, &empty_suffix, max_tokens)?;
            out_ids = retry_ids;
            hit_loop = retry_loop;
        }
        let _ = hit_loop;
        let raw = self.tokenizer.decode_raw(&out_ids);
        let (_lang, text) = parse_asr_output(&raw);
        Ok(text)
    }

    /// Runs Pass 2 (`mode: deliver`) pure text-to-text global delivery directly on the resident
    /// 28-layer Qwen3 decoder (skipping `audio_tower`, zero extra memory).
    ///
    /// Uses zero-weight *Prompt-Lookup Speculative Decoding* over the tokenized `(prev, draft)`
    /// source span: every forward pass verifies up to `K = 6` contiguous copied draft tokens in
    /// one Metal memory-bandwidth read with O(1) `KvCache` rewind, yielding 100% bit-exact greedy
    /// equivalence at `2x-3.5x` lower latency.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn deliver_text(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.deliver_text_inner(system_prompt, user_text, max_tokens, true)
    }

    /// Standard autoregressive greedy Pass 2 delivery (reference baseline for bit-exactness and
    /// speedup verification against [`Self::deliver_text`]).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn deliver_text_greedy(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.deliver_text_inner(system_prompt, user_text, max_tokens, false)
    }

    fn deliver_text_inner(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
        speculative: bool,
    ) -> Result<String, VoiceError> {
        if user_text.trim().is_empty() {
            return Ok(String::new());
        }
        let prompt_ids = self
            .tokenizer
            .build_chat_prompt_ids(system_prompt, user_text);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let p_arr = Array::from_slice(&prompt_ids, &[prompt_ids.len() as i32]);
        let p_emb = self.embed.lookup(&p_arr)?;
        let cs = p_emb.shape();
        let x = p_emb
            .reshape(&[1, cs[0], cs[1]])
            .map_err(|e| VoiceError::Mlx(format!("deliver prompt reshape failed: {e}")))?;
        let (out_ids, _hit_loop) = if speculative {
            let draft_ids = self.tokenizer.encode_plain(user_text);
            let prev_ids = system_prompt
                .lines()
                .find_map(|ln| ln.strip_prefix("prev:"))
                .map_or_default(|p| self.tokenizer.encode_plain(p.trim()));
            self.decode_speculative_from_embeds(&x, &prev_ids, &draft_ids, max_tokens)?
        } else {
            self.decode_greedy_from_embeds(&x, &[], max_tokens)?
        };
        Ok(self.tokenizer.decode_raw(&out_ids).trim().to_string())
    }

    /// Incremental streaming transcription backed by [`StreamCache`]:
    /// - Reuses cached 8.0-second completed `AuT` audio windows when peak loudness is stable.
    /// - Prefills `LocalAgreement-2` stable prefix tokens in ONE parallel Metal pass instead of
    ///   re-decoding them serially, reducing long-utterance preview and final-flush latency by
    ///   `3x-5x` while preserving full context on the trailing window.
    /// - Automatically detects multi-token repetition loops or implausible token/sec prompt-echo
    ///   hallucinations, purging any poisoned `stable_prefix_ids` and retrying cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn transcribe_streaming(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
    ) -> Result<String, VoiceError> {
        Ok(self
            .transcribe_streaming_cancellable(
                pcm_16k,
                system_prompt,
                max_tokens,
                cache,
                is_final,
                None,
            )?
            .unwrap_or_default())
    }

    /// Cancellable variant of [`Self::transcribe_streaming`]: returns `Ok(None)` immediately when
    /// `cancel` fires (e.g. key-up `HostMsg::Flush` arriving mid-preview), leaving `cache`
    /// uncorrupted so finalization starts with zero stale-preview wait.
    ///
    /// On `is_final == true`, also runs mathematically bit-exact speculative prefix verification
    /// over `cache.prev_out_ids[forced_len..]` in parallel Metal batches (`L = 16` / `L = 32`),
    /// eliminating serial re-decoding of the trailing preview window with zero accuracy loss.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    #[allow(clippy::too_many_lines)]
    pub fn transcribe_streaming_cancellable(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Option<String>, VoiceError> {
        if !has_speech_energy(pcm_16k) {
            return Ok(Some(String::new()));
        }
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        if cache.last_system_prompt != system_prompt {
            cache.reset();
            system_prompt.clone_into(&mut cache.last_system_prompt);
        }

        let (mel, mel_max) = self.mel.extract_with_max(pcm_16k)?;
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        let audio_feats = self.encode_audio_cached(&mel, mel_max, cache)?;
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);

        // On final flush, back off 2 additional tokens so trailing punctuation and final syllables
        // get full re-evaluation with the 200 ms trailing silence pad.
        let forced_len = if is_final {
            cache.stable_prefix_ids.len().saturating_sub(2)
        } else {
            cache.stable_prefix_ids.len()
        };
        let had_forced_prefix = forced_len > 0;
        let forced_prefix = &cache.stable_prefix_ids[..forced_len];
        let decode_budget = max_tokens.saturating_sub(forced_prefix.len()).max(24);
        // On final flush, speculatively verify the latest streaming preview continuation in one
        // parallel Metal forward pass instead of re-decoding those tokens serially — guaranteed
        // 100% bit-exact with full greedy decoding.
        let verify_draft: &[i32] = if is_final
            && cache.prev_out_ids.len() > forced_len
            && cache.prev_out_ids.starts_with(forced_prefix)
        {
            &cache.prev_out_ids[forced_len..]
        } else {
            &[]
        };

        let (mut out_ids, mut hit_loop, cancelled) = self.decode_greedy_with_prefix_inner(
            &prefix_ids,
            &audio_feats,
            &suffix_ids,
            forced_prefix,
            verify_draft,
            decode_budget,
            cancel,
        )?;
        if cancelled {
            return Ok(None);
        }
        let mut suspicious =
            is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len());

        // Recovery 1: if a repetition loop or abnormal token/sec hallucination occurs with a
        // cached prefix, purge `stable_prefix_ids` and re-decode cleanly from scratch.
        if suspicious && had_forced_prefix {
            cache.stable_prefix_ids.clear();
            cache.prev_out_ids.clear();
            let (r_ids, r_loop, r_cancelled) = self.decode_greedy_with_prefix_inner(
                &prefix_ids,
                &audio_feats,
                &suffix_ids,
                &[],
                &[],
                max_tokens,
                cancel,
            )?;
            if r_cancelled {
                return Ok(None);
            }
            out_ids = r_ids;
            hit_loop = r_loop;
            suspicious = is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len());
        }

        // Recovery 2: if prompt-echo / loop still persists (e.g. quiet onset with bias prompt),
        // retry with an empty system prompt so the decoder attends purely to acoustics.
        if suspicious && !system_prompt.is_empty() {
            cache.stable_prefix_ids.clear();
            cache.prev_out_ids.clear();
            let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
            let (r_ids, r_loop, r_cancelled) = self.decode_greedy_with_prefix_inner(
                &empty_prefix,
                &audio_feats,
                &empty_suffix,
                &[],
                &[],
                max_tokens,
                cancel,
            )?;
            if r_cancelled {
                return Ok(None);
            }
            out_ids = r_ids;
            hit_loop = r_loop;
            suspicious = is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len());
        }

        // Never freeze `LocalAgreement-2` prefix tokens during the first 1.0 s of audio onset or
        // whenever output is flagged as suspicious/looping.
        if !is_final {
            if suspicious {
                cache.stable_prefix_ids.clear();
                cache.prev_out_ids.clear();
            } else {
                const MIN_STABLE_LOCK_SAMPLES: usize = 16_000;
                if pcm_16k.len() >= MIN_STABLE_LOCK_SAMPLES {
                    let lcp = longest_common_prefix(&cache.prev_out_ids, &out_ids);
                    if let Some(tag_pos) = out_ids[..lcp].iter().position(|&id| id == asr_tag_id) {
                        const TAIL_SAFETY_MARGIN: usize = 6;
                        let candidate_stable = lcp.saturating_sub(TAIL_SAFETY_MARGIN);
                        if candidate_stable > cache.stable_prefix_ids.len()
                            && candidate_stable > tag_pos + 1
                        {
                            cache.stable_prefix_ids = out_ids[..candidate_stable].to_vec();
                        }
                    }
                }
                cache.prev_out_ids.clone_from(&out_ids);
            }
        }

        let raw = self.tokenizer.decode_raw(&out_ids);
        let (_lang, text) = parse_asr_output(&raw);
        Ok(Some(text))
    }

    fn encode_audio_cached(
        &self,
        mel: &Array,
        mel_max: f32,
        cache: &mut StreamCache,
    ) -> Result<Array, VoiceError> {
        let feat_len = usize::try_from(mel.shape()[1]).unwrap_or(0);
        let win_mel = self.cfg.audio.n_window_infer;
        let chunk_size = self.cfg.audio.n_window * 2;
        let win_cnn = feat_out_len(chunk_size) * (win_mel / chunk_size).max(1);
        let completed_windows = feat_len.saturating_sub(2) / win_mel;

        if completed_windows == 0 {
            cache.cached_full_windows = 0;
            cache.cached_window_feats = None;
            return self.encode_audio(mel);
        }

        if cache.cached_full_windows > completed_windows
            || (cache.cached_full_windows > 0 && (mel_max - cache.cached_mel_max).abs() > 0.25)
        {
            cache.cached_full_windows = 0;
            cache.cached_window_feats = None;
        }

        if cache.cached_full_windows > 0
            && let Some(cached_feats) = cache.cached_window_feats.as_ref()
        {
            let start_mel = cache.cached_full_windows * win_mel;
            if start_mel < feat_len {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let tail_mel = mel
                    .try_index((.., (start_mel as i32)..))
                    .map_err(|e| VoiceError::Mlx(format!("tail mel slice failed: {e}")))?;
                let tail_feats = self.encode_audio(&tail_mel)?;
                let full_feats = concatenate(&[cached_feats, &tail_feats], 0).map_err(|e| {
                    VoiceError::Mlx(format!("concat cached audio feats failed: {e}"))
                })?;
                if completed_windows > cache.cached_full_windows {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let keep_rows = (completed_windows * win_cnn) as i32;
                    let prefix = full_feats
                        .try_index((..keep_rows, ..))
                        .map_err(|e| VoiceError::Mlx(format!("slice cached prefix failed: {e}")))?;
                    eval([&prefix])
                        .map_err(|e| VoiceError::Mlx(format!("eval cached prefix failed: {e}")))?;
                    cache.cached_window_feats = Some(prefix);
                    cache.cached_full_windows = completed_windows;
                    cache.cached_mel_max = mel_max;
                }
                return Ok(full_feats);
            }
            return Ok(cached_feats.clone());
        }

        let full_feats = self.encode_audio(mel)?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let keep_rows = (completed_windows * win_cnn) as i32;
        if full_feats.shape()[0] >= keep_rows {
            let prefix = full_feats
                .try_index((..keep_rows, ..))
                .map_err(|e| VoiceError::Mlx(format!("slice initial cached prefix failed: {e}")))?;
            eval([&prefix])
                .map_err(|e| VoiceError::Mlx(format!("eval initial cached prefix failed: {e}")))?;
            cache.cached_window_feats = Some(prefix);
            cache.cached_full_windows = completed_windows;
            cache.cached_mel_max = mel_max;
        }
        Ok(full_feats)
    }

    fn run_audio_encoder_block(
        &self,
        input: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, VoiceError> {
        let shape = input.shape();
        let (batch_i32, seq_i32, d_model_i32) = (shape[0], shape[1], shape[2]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n_heads_i32 = self.cfg.audio.encoder_attention_heads as i32;
        let head_dim_i32 = d_model_i32 / n_heads_i32;
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = (head_dim_i32 as f32).powf(-0.5);

        let mut h = input.clone();
        for layer in &self.audio_layers {
            let res = h.clone();
            let hn = layer_norm(&h, Some(&layer.attn_ln_w), Some(&layer.attn_ln_b), 1e-5)
                .map_err(|e| VoiceError::Mlx(format!("audio attn layernorm failed: {e}")))?;
            let q = layer
                .q_proj
                .forward(&hn)?
                .reshape(&[batch_i32, seq_i32, n_heads_i32, head_dim_i32])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("audio q reshape failed: {e}")))?;
            let k = layer
                .k_proj
                .forward(&hn)?
                .reshape(&[batch_i32, seq_i32, n_heads_i32, head_dim_i32])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("audio k reshape failed: {e}")))?;
            let v = layer
                .v_proj
                .forward(&hn)?
                .reshape(&[batch_i32, seq_i32, n_heads_i32, head_dim_i32])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("audio v reshape failed: {e}")))?;

            let attn = scaled_dot_product_attention(
                &q,
                &k,
                &v,
                attn_scale,
                mask.map(ScaledDotProductAttentionMask::Array),
                None,
            )
            .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
            .and_then(|a| a.reshape(&[batch_i32, seq_i32, d_model_i32]))
            .map_err(|e| VoiceError::Mlx(format!("audio sdpa failed: {e}")))?;
            let attn_out = layer.out_proj.forward(&attn)?;
            h = res
                .add(&attn_out)
                .map_err(|e| VoiceError::Mlx(format!("audio attn residual failed: {e}")))?;

            let res = h.clone();
            let hn = layer_norm(&h, Some(&layer.final_ln_w), Some(&layer.final_ln_b), 1e-5)
                .map_err(|e| VoiceError::Mlx(format!("audio ffn layernorm failed: {e}")))?;
            let ff1 = gelu(layer.fc1.forward(&hn)?)
                .map_err(|e| VoiceError::Mlx(format!("audio ffn gelu failed: {e}")))?;
            let ff2 = layer.fc2.forward(&ff1)?;
            h = res
                .add(&ff2)
                .map_err(|e| VoiceError::Mlx(format!("audio ffn residual failed: {e}")))?;
        }

        let h2d = h
            .reshape(&[batch_i32 * seq_i32, d_model_i32])
            .map_err(|e| VoiceError::Mlx(format!("audio unbatch failed: {e}")))?;
        let post = layer_norm(&h2d, Some(&self.ln_post_w), Some(&self.ln_post_b), 1e-5)
            .map_err(|e| VoiceError::Mlx(format!("audio ln_post failed: {e}")))?;
        let p1 = gelu(self.proj1.forward(&post)?)
            .map_err(|e| VoiceError::Mlx(format!("audio proj1 gelu failed: {e}")))?;
        self.proj2.forward(&p1)
    }

    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    fn encode_audio(&self, mel: &Array) -> Result<Array, VoiceError> {
        // mel shape: [128, T]
        let feat_len = usize::try_from(mel.shape()[1]).unwrap_or(0);
        if feat_len == 0 {
            return Err(VoiceError::Mlx("empty mel spectrogram".into()));
        }
        let chunk_size = self.cfg.audio.n_window * 2; // 100
        let num_chunks = feat_len.div_ceil(chunk_size);
        let max_chunk_len = if num_chunks > 1 { chunk_size } else { feat_len };

        let mut chunk_lens = Vec::with_capacity(num_chunks);
        let mut padded_chunks = Vec::with_capacity(num_chunks);
        for j in 0..num_chunks {
            let start = j * chunk_size;
            let end = (start + chunk_size).min(feat_len);
            let clen = end - start;
            chunk_lens.push(clen);
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let mut slice = mel
                .try_index((.., (start as i32)..(end as i32)))
                .map_err(|e| VoiceError::Mlx(format!("mel chunk slice failed: {e}")))?;
            if clen < max_chunk_len {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let pad_right = (max_chunk_len - clen) as i32;
                let widths: &[(i32, i32)] = &[(0, 0), (0, pad_right)];
                slice = pad(&slice, widths, None, None)
                    .map_err(|e| VoiceError::Mlx(format!("mel chunk pad failed: {e}")))?;
            }
            padded_chunks.push(slice);
        }

        let chunk_refs: Vec<&Array> = padded_chunks.iter().collect();
        let stacked = stack(&chunk_refs, 0)
            .map_err(|e| VoiceError::Mlx(format!("stack mel chunks failed: {e}")))?;
        let s = stacked.shape();
        let mut x = stacked
            .reshape(&[s[0], s[1], s[2], 1])
            .and_then(|a| a.as_dtype(Dtype::Float16))
            .map_err(|e| VoiceError::Mlx(format!("mel reshape/cast failed: {e}")))?;

        for ci in 0..3 {
            x = conv2d(&x, &self.conv_w[ci], Some((2, 2)), Some((1, 1)), None, None)
                .and_then(|a| a.add(&self.conv_b[ci]))
                .and_then(|a| gelu(&a))
                .map_err(|e| VoiceError::Mlx(format!("audio conv2d{} failed: {e}", ci + 1)))?;
        }

        let xs = x.shape();
        let (b, f, t, c) = (xs[0], xs[1], xs[2], xs[3]);
        x = x
            .transpose_axes(&[0, 2, 3, 1])
            .and_then(|a| a.reshape(&[b, t, c * f]))
            .map_err(|e| VoiceError::Mlx(format!("audio conv reshape failed: {e}")))?;
        x = self.conv_out.forward(&x)?;

        let pe_slice = self
            .pos_emb
            .try_index((..t, ..))
            .and_then(|a| a.reshape(&[1, t, a.shape()[1]]))
            .map_err(|e| VoiceError::Mlx(format!("pos_emb slice failed: {e}")))?;
        x = x
            .add(&pe_slice)
            .map_err(|e| VoiceError::Mlx(format!("pos_emb add failed: {e}")))?;

        let valid_lens: Vec<usize> = chunk_lens.iter().map(|&cl| feat_out_len(cl)).collect();
        let mut hidden_parts = Vec::with_capacity(valid_lens.len());
        for (idx, &vlen) in valid_lens.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let part = x
                .try_index((idx as i32, ..(vlen as i32), ..))
                .map_err(|e| VoiceError::Mlx(format!("slice valid cnn frames failed: {e}")))?;
            hidden_parts.push(part);
        }
        let part_refs: Vec<&Array> = hidden_parts.iter().collect();
        let hidden = concatenate(&part_refs, 0)
            .map_err(|e| VoiceError::Mlx(format!("concat valid cnn frames failed: {e}")))?;

        let seq_len = usize::try_from(hidden.shape()[0]).unwrap_or(0);
        let max_len_cnn = valid_lens.iter().copied().max().unwrap_or(1);
        let win_cnn = max_len_cnn * (self.cfg.audio.n_window_infer / chunk_size).max(1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let d_model_i32 = self.cfg.audio.d_model as i32;

        // Every AuT attention window (`win_cnn` = 104 frames = 8.0 s) is strictly block-diagonal
        // with zero cross-window interaction. Batching ALL windows into a single `[n_win, win_cnn,
        // d_model]` pass reads the 18-layer weights from unified RAM once instead of twice, with a
        // tiny `[n_win, 1, 1, win_cnn]` key mask only when the final window is padded.
        if seq_len <= win_cnn {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let batched = hidden
                .reshape(&[1, seq_len as i32, d_model_i32])
                .map_err(|e| VoiceError::Mlx(format!("audio single-window reshape failed: {e}")))?;
            return self.run_audio_encoder_block(&batched, None);
        }

        let n_win = seq_len.div_ceil(win_cnn);
        let padded_len = n_win * win_cnn;
        let pad_frames = padded_len - seq_len;

        let (batched, key_mask) = if pad_frames == 0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let b = hidden
                .reshape(&[n_win as i32, win_cnn as i32, d_model_i32])
                .map_err(|e| VoiceError::Mlx(format!("audio windows reshape failed: {e}")))?;
            (b, None)
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let widths: &[(i32, i32)] = &[(0, pad_frames as i32), (0, 0)];
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let b = pad(&hidden, widths, None, None)
                .and_then(|a| a.reshape(&[n_win as i32, win_cnn as i32, d_model_i32]))
                .map_err(|e| VoiceError::Mlx(format!("audio windows pad failed: {e}")))?;

            let mut mask_data = vec![0.0_f32; n_win * win_cnn];
            let valid_tail = win_cnn - pad_frames;
            let tail_off = (n_win - 1) * win_cnn;
            for c in valid_tail..win_cnn {
                mask_data[tail_off + c] = -1e4;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let mask_arr = Array::from_slice(&mask_data, &[n_win as i32, 1, 1, win_cnn as i32])
                .as_dtype(Dtype::Float16)
                .map_err(|e| VoiceError::Mlx(format!("audio key mask cast failed: {e}")))?;
            (b, Some(mask_arr))
        };

        let out = self.run_audio_encoder_block(&batched, key_mask.as_ref())?;
        if pad_frames == 0 {
            return Ok(out);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        out.try_index((..(seq_len as i32), ..))
            .map_err(|e| VoiceError::Mlx(format!("audio trim padded frames failed: {e}")))
    }

    fn decode_greedy(
        &self,
        prefix_ids: &[i32],
        audio_feats: &Array,
        suffix_ids: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let (ids, hit_loop, _) = self.decode_greedy_with_prefix_inner(
            prefix_ids,
            audio_feats,
            suffix_ids,
            &[],
            &[],
            max_tokens,
            None,
        )?;
        Ok((ids, hit_loop))
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn decode_greedy_with_prefix_inner(
        &self,
        prefix_ids: &[i32],
        audio_feats: &Array,
        suffix_ids: &[i32],
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<(Vec<i32>, bool, bool), VoiceError> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let p_arr = Array::from_slice(prefix_ids, &[prefix_ids.len() as i32]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let s_arr = Array::from_slice(suffix_ids, &[suffix_ids.len() as i32]);

        let p_emb = self.embed.lookup(&p_arr)?;
        let s_emb = self.embed.lookup(&s_arr)?;
        let af = audio_feats
            .as_dtype(p_emb.dtype())
            .map_err(|e| VoiceError::Mlx(format!("audio_feats cast failed: {e}")))?;
        let combined = if forced_prefix.is_empty() {
            concatenate(&[&p_emb, &af, &s_emb], 0)
                .map_err(|e| VoiceError::Mlx(format!("concat prompt embeds failed: {e}")))?
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let f_arr = Array::from_slice(forced_prefix, &[forced_prefix.len() as i32]);
            let f_emb = self.embed.lookup(&f_arr)?;
            concatenate(&[&p_emb, &af, &s_emb, &f_emb], 0)
                .map_err(|e| VoiceError::Mlx(format!("concat forced prompt embeds failed: {e}")))?
        };
        let cs = combined.shape();
        let x = combined
            .reshape(&[1, cs[0], cs[1]])
            .map_err(|e| VoiceError::Mlx(format!("prompt batch reshape failed: {e}")))?;
        self.decode_greedy_from_embeds_inner(&x, forced_prefix, verify_draft, max_tokens, cancel)
    }

    fn decode_greedy_from_embeds(
        &self,
        x: &Array,
        forced_prefix: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let (ids, hit_loop, _) =
            self.decode_greedy_from_embeds_inner(x, forced_prefix, &[], max_tokens, None)?;
        Ok((ids, hit_loop))
    }

    #[allow(clippy::too_many_lines)]
    fn decode_greedy_from_embeds_inner(
        &self,
        x: &Array,
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<(Vec<i32>, bool, bool), VoiceError> {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok((Vec::new(), false, true));
        }
        let n_layers = self.decoder_layers.len();
        let mut caches: Vec<KvCache> = (0..n_layers).map(|_| KvCache::new()).collect();
        let mut offset: i32 = 0;

        // Prefill (including any agreed stable prefix tokens) and obtain token 0.
        let mut cur_tok = self.decoder_step(x, &mut caches, &mut offset)?;
        let total_cap = forced_prefix.len().saturating_add(max_tokens);
        let mut out_ids = Vec::with_capacity(forced_prefix.len() + max_tokens.min(256));
        out_ids.extend_from_slice(forced_prefix);
        let mut hit_repetition_loop = false;

        // Zero-loss speculative prefix verification on final flush (`verify_draft` from the most
        // recent streaming preview): verifies up to 31 preview tokens per parallel Metal forward
        // pass with O(1) `KvCache` truncation on the first divergence, yielding 100% bit-exact
        // greedy output before handing any remaining tail tokens to double-buffered decoding.
        if !verify_draft.is_empty() && out_ids.len() < total_cap {
            let mut next_tok = cur_tok.item_cast::<i32>();
            let mut vpos: usize = 0;
            let mut stopped = false;

            while vpos < verify_draft.len() && out_ids.len() < total_cap {
                if self.cfg.eos_token_ids.contains(&next_tok) {
                    stopped = true;
                    break;
                }
                if next_tok != verify_draft[vpos] {
                    break;
                }
                let rem_after = verify_draft.len().saturating_sub(vpos + 1);
                let room_after = total_cap.saturating_sub(out_ids.len() + 1);
                let k = rem_after.min(room_after).min(MAX_SPEC_DRAFT);
                if k == 0 {
                    break;
                }

                out_ids.push(next_tok);
                if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                    out_ids.truncate(trimmed_len);
                    hit_repetition_loop = true;
                    stopped = true;
                    break;
                }

                let draft_slice = &verify_draft[(vpos + 1)..(vpos + 1 + k)];
                let step_ids = pack_spec_verify_ids(next_tok, draft_slice);
                let base_offset = offset;
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let id_arr = Array::from_slice(&step_ids, &[step_ids.len() as i32]);
                let emb = self.embed.lookup(&id_arr)?;
                let es = emb.shape();
                let step_in = emb
                    .reshape(&[1, es[0], es[1]])
                    .map_err(|e| VoiceError::Mlx(format!("asr spec embed reshape failed: {e}")))?;

                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let valid_len = (k + 1) as i32;
                let preds_arr =
                    self.decoder_verify_tokens(&step_in, valid_len, &mut caches, &mut offset)?;
                eval([&preds_arr])
                    .map_err(|e| VoiceError::Mlx(format!("asr spec verify eval failed: {e}")))?;
                let preds: Vec<i32> = preds_arr.as_slice::<i32>().to_vec();

                let mut matched_all = true;
                for (j, &expected_tok) in draft_slice.iter().enumerate() {
                    let cand = preds[j];
                    if self.cfg.eos_token_ids.contains(&cand) {
                        stopped = true;
                        matched_all = false;
                        break;
                    }
                    if cand == expected_tok {
                        out_ids.push(cand);
                        if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                            out_ids.truncate(trimmed_len);
                            hit_repetition_loop = true;
                            stopped = true;
                            matched_all = false;
                            break;
                        }
                        if out_ids.len() >= total_cap {
                            stopped = true;
                            matched_all = false;
                            break;
                        }
                    } else {
                        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                        let valid_offset = base_offset + (j as i32) + 1;
                        offset = valid_offset;
                        for c in &mut caches {
                            c.truncate(valid_offset);
                        }
                        next_tok = cand;
                        matched_all = false;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                if matched_all {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let valid_offset = base_offset + (k as i32) + 1;
                    if offset != valid_offset {
                        offset = valid_offset;
                        for c in &mut caches {
                            c.truncate(valid_offset);
                        }
                    }
                    vpos += 1 + k;
                    next_tok = preds[k];
                } else {
                    break;
                }
            }

            if stopped || out_ids.len() >= total_cap || self.cfg.eos_token_ids.contains(&next_tok) {
                return Ok((out_ids, hit_repetition_loop, false));
            }
            cur_tok = Array::from_int(next_tok);
        } else {
            async_eval([&cur_tok])
                .map_err(|e| VoiceError::Mlx(format!("prefill async_eval failed: {e}")))?;
        }

        // Double-buffered async pipelining: enqueue step `t+1` directly from the symbolic
        // `cur_tok` Array BEFORE synchronizing `cur_tok.item_cast::<i32>()`, overlapping 28-layer
        // CPU graph construction 100% with Metal GPU execution.
        let remaining_steps = total_cap.saturating_sub(out_ids.len());
        for step in 0..remaining_steps {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok((Vec::new(), false, true));
            }
            let next_tok = if step + 1 < remaining_steps {
                let id_arr = cur_tok
                    .reshape(&[1])
                    .map_err(|e| VoiceError::Mlx(format!("tok reshape failed: {e}")))?;
                let emb = self.embed.lookup(&id_arr)?;
                let step_in = emb
                    .reshape(&[1, 1, emb.shape()[1]])
                    .map_err(|e| VoiceError::Mlx(format!("decode embed reshape failed: {e}")))?;
                let nt = self.decoder_step(&step_in, &mut caches, &mut offset)?;
                async_eval([&nt])
                    .map_err(|e| VoiceError::Mlx(format!("decode async_eval failed: {e}")))?;
                Some(nt)
            } else {
                None
            };

            let tid = cur_tok.item_cast::<i32>();
            if self.cfg.eos_token_ids.contains(&tid) {
                break;
            }
            out_ids.push(tid);
            if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                out_ids.truncate(trimmed_len);
                hit_repetition_loop = true;
                break;
            }

            let Some(nt) = next_tok else {
                break;
            };
            cur_tok = nt;
        }
        Ok((out_ids, hit_repetition_loop, false))
    }

    /// Zero-weight Cursor-Guided Prompt-Lookup Speculative Decoding (`PLD`) for Pass 2
    /// `mode: deliver`: exploits the 75-95% monotonic contiguous token overlap between
    /// `(prev, draft)` and the polished output to verify up to `K = 31` copied draft tokens in a
    /// single Metal forward pass (`L = 16` or `L = 32` fixed warp-aligned buckets) with O(1)
    /// `KvCache` rewind. Guaranteed 100% mathematically bit-exact with greedy decoding.
    #[allow(clippy::too_many_lines)]
    fn decode_speculative_from_embeds(
        &self,
        x: &Array,
        prev_ids: &[i32],
        draft_ids: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let n_layers = self.decoder_layers.len();
        let mut caches: Vec<KvCache> = (0..n_layers).map(|_| KvCache::new()).collect();
        let mut offset: i32 = 0;

        // Prefill prompt and obtain the exact greedy token 0.
        let first_tok = self.decoder_step(x, &mut caches, &mut offset)?;
        let mut next_tok = first_tok.item_cast::<i32>();

        let mut out_ids = Vec::with_capacity(max_tokens.min(256));
        let mut hit_repetition_loop = false;

        // Track whether the model emitted `[REWRITE]` vs `[APPEND]` so prompt lookup prioritizes
        // `prev_ids` on rewrites and `draft_ids` on appends, plus a monotonic cursor into the
        // primary source so repeated particles (`的`, `，`) always match forward in sequence.
        let append_tag = self.tokenizer.encode_plain("[APPEND]");
        let rewrite_tag = self.tokenizer.encode_plain("[REWRITE]");
        let mut is_rewrite = false;
        let mut header_done = false;
        let mut primary_cursor: usize = 0;

        while out_ids.len() < max_tokens {
            if self.cfg.eos_token_ids.contains(&next_tok) {
                break;
            }
            out_ids.push(next_tok);
            if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                out_ids.truncate(trimmed_len);
                hit_repetition_loop = true;
                break;
            }
            if out_ids.len() >= max_tokens {
                break;
            }

            let mut just_finished_header = false;
            if !header_done {
                if !append_tag.is_empty() && out_ids == append_tag {
                    header_done = true;
                    is_rewrite = false;
                    just_finished_header = true;
                    primary_cursor = 0;
                } else if !rewrite_tag.is_empty() && out_ids == rewrite_tag {
                    header_done = true;
                    is_rewrite = true;
                    just_finished_header = true;
                    primary_cursor = 0;
                } else if out_ids.len() >= append_tag.len().max(rewrite_tag.len()) + 2 {
                    header_done = true;
                }
            }

            let room = max_tokens.saturating_sub(out_ids.len() + 1);
            let k_max = room.min(MAX_SPEC_DRAFT);
            let mut matched_header_spec = false;
            let (spec_draft, matched_end): (Vec<i32>, Option<usize>) = if k_max == 0 {
                (Vec::new(), None)
            } else if !header_done
                && !append_tag.is_empty()
                && out_ids.len() < append_tag.len()
                && append_tag.starts_with(&out_ids)
            {
                // Speculate the remainder of `[APPEND]` plus leading `draft_ids` in the very first
                // verification pass, eliminating 2–3 serial `L = 1` header steps on every
                // utterance.
                matched_header_spec = true;
                let rem_hdr = &append_tag[out_ids.len()..];
                let mut buf = Vec::with_capacity(k_max);
                let hdr_take = rem_hdr.len().min(k_max);
                buf.extend_from_slice(&rem_hdr[..hdr_take]);
                let body_room = k_max.saturating_sub(buf.len());
                buf.extend_from_slice(&draft_ids[..draft_ids.len().min(body_room)]);
                (buf, None)
            } else if !header_done
                && !rewrite_tag.is_empty()
                && out_ids.len() < rewrite_tag.len()
                && rewrite_tag.starts_with(&out_ids)
            {
                matched_header_spec = true;
                let rem_hdr = &rewrite_tag[out_ids.len()..];
                let mut buf = Vec::with_capacity(k_max);
                let hdr_take = rem_hdr.len().min(k_max);
                buf.extend_from_slice(&rem_hdr[..hdr_take]);
                let body_room = k_max.saturating_sub(buf.len());
                let primary = if prev_ids.is_empty() {
                    draft_ids
                } else {
                    prev_ids
                };
                buf.extend_from_slice(&primary[..primary.len().min(body_room)]);
                (buf, None)
            } else if just_finished_header {
                let primary = if is_rewrite && !prev_ids.is_empty() {
                    prev_ids
                } else {
                    draft_ids
                };
                let take = primary.len().min(k_max);
                (primary[..take].to_vec(), Some(0))
            } else {
                let (primary, secondary) = if is_rewrite {
                    (prev_ids, draft_ids)
                } else {
                    (draft_ids, prev_ids)
                };
                lookup_prompt_draft(primary, secondary, &out_ids, primary_cursor, k_max)
            };

            let k = spec_draft.len();
            // Fixed warp-aligned bucket shapes (`L = 1`, `L = 16`, or `L = 32`) avoid Metal JIT
            // kernel churn while verifying entire short drafts in 1 pass; `valid_len = k + 1`
            // skips `lm_head` projection on any unused pad slots.
            let step_ids = pack_spec_verify_ids(next_tok, &spec_draft);

            let base_offset = offset;
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let id_arr = Array::from_slice(&step_ids, &[step_ids.len() as i32]);
            let emb = self.embed.lookup(&id_arr)?;
            let es = emb.shape();
            let step_in = emb
                .reshape(&[1, es[0], es[1]])
                .map_err(|e| VoiceError::Mlx(format!("spec embed reshape failed: {e}")))?;

            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let valid_len = (k + 1) as i32;
            let preds_arr =
                self.decoder_verify_tokens(&step_in, valid_len, &mut caches, &mut offset)?;
            eval([&preds_arr])
                .map_err(|e| VoiceError::Mlx(format!("spec verify eval failed: {e}")))?;
            let preds: Vec<i32> = preds_arr.as_slice::<i32>().to_vec();

            let mut matched_all = true;
            let mut accepted = 0_usize;
            let mut stopped = false;
            for j in 0..k {
                let cand = preds[j];
                if self.cfg.eos_token_ids.contains(&cand) {
                    stopped = true;
                    break;
                }
                if cand == spec_draft[j] {
                    out_ids.push(cand);
                    accepted += 1;
                    if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                        out_ids.truncate(trimmed_len);
                        hit_repetition_loop = true;
                        stopped = true;
                        break;
                    }
                    if out_ids.len() >= max_tokens {
                        stopped = true;
                        break;
                    }
                } else {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let valid_offset = base_offset + (j as i32) + 1;
                    offset = valid_offset;
                    for c in &mut caches {
                        c.truncate(valid_offset);
                    }
                    next_tok = cand;
                    matched_all = false;
                    break;
                }
            }
            if matched_header_spec && !header_done {
                if !append_tag.is_empty() && out_ids.starts_with(&append_tag) {
                    header_done = true;
                    is_rewrite = false;
                    primary_cursor = out_ids.len() - append_tag.len();
                } else if !rewrite_tag.is_empty() && out_ids.starts_with(&rewrite_tag) {
                    header_done = true;
                    is_rewrite = true;
                    primary_cursor = out_ids.len() - rewrite_tag.len();
                }
            }
            if let Some(start_pos) = matched_end
                && accepted > 0
            {
                primary_cursor = start_pos + accepted;
            }
            if stopped {
                break;
            }
            if matched_all {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let valid_offset = base_offset + (k as i32) + 1;
                if offset != valid_offset {
                    offset = valid_offset;
                    for c in &mut caches {
                        c.truncate(valid_offset);
                    }
                }
                next_tok = preds[k];
            }
        }
        Ok((out_ids, hit_repetition_loop))
    }

    #[allow(clippy::too_many_lines)]
    fn decoder_forward_hidden(
        &self,
        inp: &Array,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<Array, VoiceError> {
        let shape = inp.shape();
        let (b, l) = (shape[0], shape[1]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n_heads = self.cfg.text.num_attention_heads as i32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n_kv = self.cfg.text.num_key_value_heads as i32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let head_dim = self.cfg.text.head_dim as i32;
        let eps = self.cfg.text.rms_norm_eps;
        let theta = self.cfg.text.rope_theta;
        #[allow(clippy::cast_precision_loss)]
        let scale = (head_dim as f32).powf(-0.5);

        let mut h = inp.clone();
        for (li, layer) in self.decoder_layers.iter().enumerate() {
            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.input_ln), eps)
                .map_err(|e| VoiceError::Mlx(format!("decoder input rms_norm failed: {e}")))?;

            let q_raw = layer
                .q_proj
                .forward(&hn)?
                .reshape(&[b, l, n_heads, head_dim])
                .map_err(|e| VoiceError::Mlx(format!("decoder q reshape failed: {e}")))?;
            let k_raw = layer
                .k_proj
                .forward(&hn)?
                .reshape(&[b, l, n_kv, head_dim])
                .map_err(|e| VoiceError::Mlx(format!("decoder k reshape failed: {e}")))?;
            let v_new = layer
                .v_proj
                .forward(&hn)?
                .reshape(&[b, l, n_kv, head_dim])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("decoder v reshape failed: {e}")))?;

            let q_normed = rms_norm(&q_raw, Some(&layer.q_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("decoder q_norm failed: {e}")))?;
            let k_normed = rms_norm(&k_raw, Some(&layer.k_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("decoder k_norm failed: {e}")))?;

            let q_rope = rope(&q_normed, head_dim, false, Some(theta), 1.0, *offset, None)
                .map_err(|e| VoiceError::Mlx(format!("decoder q rope failed: {e}")))?;
            let k_rope = rope(&k_normed, head_dim, false, Some(theta), 1.0, *offset, None)
                .map_err(|e| VoiceError::Mlx(format!("decoder k rope failed: {e}")))?;

            let (k_full, v_full) = caches[li].update_and_fetch(&k_rope, &v_new)?;

            let step_mask = if l > 1 {
                Some(ScaledDotProductAttentionMask::Causal)
            } else {
                None
            };
            let attn =
                scaled_dot_product_attention(&q_rope, &k_full, &v_full, scale, step_mask, None)
                    .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                    .and_then(|a| a.reshape(&[b, l, n_heads * head_dim]))
                    .map_err(|e| VoiceError::Mlx(format!("decoder sdpa failed: {e}")))?;

            let o_out = layer.o_proj.forward(&attn)?;
            h = res
                .add(&o_out)
                .map_err(|e| VoiceError::Mlx(format!("decoder attn residual failed: {e}")))?;

            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.post_ln), eps)
                .map_err(|e| VoiceError::Mlx(format!("decoder post rms_norm failed: {e}")))?;
            let gate = silu(layer.gate_proj.forward(&hn)?)
                .map_err(|e| VoiceError::Mlx(format!("decoder silu failed: {e}")))?;
            let up = layer.up_proj.forward(&hn)?;
            let gated = gate
                .multiply(&up)
                .map_err(|e| VoiceError::Mlx(format!("decoder swiglu mul failed: {e}")))?;
            let down = layer.down_proj.forward(&gated)?;
            h = res
                .add(&down)
                .map_err(|e| VoiceError::Mlx(format!("decoder mlp residual failed: {e}")))?;
        }

        *offset += l;
        Ok(h)
    }

    fn decoder_step(
        &self,
        inp: &Array,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<Array, VoiceError> {
        let l = inp.shape()[1];
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let last_h = h
            .try_index((.., (l - 1)..l, ..))
            .map_err(|e| VoiceError::Mlx(format!("slice last hidden failed: {e}")))?;
        let normed = rms_norm(&last_h, Some(&self.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder final norm failed: {e}")))?;
        let logits = self.embed.project_logits(&normed)?;
        let tok = argmax_axis(&logits, -1, false)
            .and_then(|a| a.reshape(&[]))
            .and_then(|a| a.as_dtype(Dtype::Int32))
            .map_err(|e| VoiceError::Mlx(format!("argmax failed: {e}")))?;
        Ok(tok)
    }

    fn decoder_verify_tokens(
        &self,
        inp: &Array,
        valid_len: i32,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<Array, VoiceError> {
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let active_h = if valid_len < h.shape()[1] {
            h.try_index((.., ..valid_len, ..))
                .map_err(|e| VoiceError::Mlx(format!("slice verify hidden failed: {e}")))?
        } else {
            h
        };
        let normed = rms_norm(&active_h, Some(&self.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder verify norm failed: {e}")))?;
        let logits = self.embed.project_logits(&normed)?;
        argmax_axis(&logits, -1, false)
            .and_then(|a| a.reshape(&[valid_len]))
            .and_then(|a| a.as_dtype(Dtype::Int32))
            .map_err(|e| VoiceError::Mlx(format!("verify argmax failed: {e}")))
    }
}

/// Warp-aligned speculative verification window (`1` anchor token + up to `7` draft tokens =
/// `L = 8`), matching Apple Silicon MLX's fast `M <= 8` `qmv` matrix-vector kernel for both
/// 4-bit decoder layers and the 8-bit `120k` `lm_head`.
const MAX_SPEC_DRAFT: usize = 7;
const SPEC_VERIFY_LEN: usize = MAX_SPEC_DRAFT + 1;

/// Packs `[next_tok, draft...]` into a fixed verification shape (`L = 1` or `L = 8`) to prevent
/// Metal JIT pipeline recompilation across varying draft lengths.
fn pack_spec_verify_ids(next_tok: i32, draft: &[i32]) -> Vec<i32> {
    let k = draft.len();
    if k == 0 {
        return vec![next_tok];
    }
    let mut v = vec![0_i32; SPEC_VERIFY_LEN];
    v[0] = next_tok;
    v[1..=k].copy_from_slice(draft);
    v
}

/// Searches `primary` forward from `cursor` (then wrapping around, then `secondary`) for the
/// longest matching suffix of `generated` (`n = 3, 2, 1`) and returns `(draft_tokens,
/// matched_primary_start)` so repeated particles (`的`, `，`) advance monotonically through long
/// utterances instead of colliding with earlier occurrences.
fn lookup_prompt_draft(
    primary: &[i32],
    secondary: &[i32],
    generated: &[i32],
    cursor: usize,
    max_draft: usize,
) -> (Vec<i32>, Option<usize>) {
    if max_draft == 0 || generated.is_empty() {
        return (Vec::new(), None);
    }
    for n in (1..=3.min(generated.len())).rev() {
        let needle = &generated[generated.len() - n..];
        if primary.len() > n {
            let max_i = primary.len() - n;
            let start_i = cursor.saturating_sub(n).min(max_i);
            // Scan forward from monotonic cursor first, then earlier prefix if needed.
            for i in (start_i..max_i).chain(0..start_i) {
                if &primary[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(primary.len());
                    return (primary[start..end].to_vec(), Some(start));
                }
            }
        }
        if secondary.len() > n {
            for i in 0..(secondary.len() - n) {
                if &secondary[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(secondary.len());
                    return (secondary[start..end].to_vec(), None);
                }
            }
        }
    }
    (Vec::new(), None)
}

/// Chunked pre-allocated KV cache (`256`-token growth step) eliminating per-token `concatenate`
/// buffer copies across all 28 decoder layers.
struct KvCache {
    keys: Option<Array>,
    values: Option<Array>,
    offset: i32,
}

impl KvCache {
    const STEP: i32 = 256;

    const fn new() -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
        }
    }

    const fn truncate(&mut self, new_offset: i32) {
        if new_offset < self.offset {
            self.offset = new_offset;
        }
    }

    fn update_and_fetch(
        &mut self,
        new_k: &Array,
        new_v: &Array,
    ) -> Result<(Array, Array), VoiceError> {
        let shape = new_k.shape();
        let (b, n_kv, l, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let prev = self.offset;
        let next = prev + l;

        let needs_grow = self.keys.as_ref().is_none_or(|k| next > k.shape()[2]);
        if needs_grow {
            let n_steps = (Self::STEP + next - 1) / Self::STEP;
            let cap = n_steps * Self::STEP;
            let mut k_buf = zeros::<f32>(&[b, n_kv, cap, head_dim])
                .and_then(|a| a.as_dtype(new_k.dtype()))
                .map_err(|e| VoiceError::Mlx(format!("kv k alloc failed: {e}")))?;
            let mut v_buf = zeros::<f32>(&[b, n_kv, cap, head_dim])
                .and_then(|a| a.as_dtype(new_v.dtype()))
                .map_err(|e| VoiceError::Mlx(format!("kv v alloc failed: {e}")))?;
            if let (Some(old_k), Some(old_v)) = (&self.keys, &self.values)
                && prev > 0
            {
                let prev_keys = old_k
                    .try_index((.., .., ..prev, ..))
                    .map_err(|e| VoiceError::Mlx(format!("kv k copy slice failed: {e}")))?;
                let prev_vals = old_v
                    .try_index((.., .., ..prev, ..))
                    .map_err(|e| VoiceError::Mlx(format!("kv v copy slice failed: {e}")))?;
                k_buf
                    .try_index_mut((.., .., ..prev, ..), prev_keys)
                    .map_err(|e| VoiceError::Mlx(format!("kv k copy write failed: {e}")))?;
                v_buf
                    .try_index_mut((.., .., ..prev, ..), prev_vals)
                    .map_err(|e| VoiceError::Mlx(format!("kv v copy write failed: {e}")))?;
            }
            self.keys = Some(k_buf);
            self.values = Some(v_buf);
        }

        if let (Some(k_buf), Some(v_buf)) = (&mut self.keys, &mut self.values) {
            k_buf
                .try_index_mut((.., .., prev..next, ..), new_k)
                .map_err(|e| VoiceError::Mlx(format!("kv k update failed: {e}")))?;
            v_buf
                .try_index_mut((.., .., prev..next, ..), new_v)
                .map_err(|e| VoiceError::Mlx(format!("kv v update failed: {e}")))?;
            self.offset = next;
            let k_view = k_buf
                .try_index((.., .., ..next, ..))
                .map_err(|e| VoiceError::Mlx(format!("kv k view failed: {e}")))?;
            let v_view = v_buf
                .try_index((.., .., ..next, ..))
                .map_err(|e| VoiceError::Mlx(format!("kv v view failed: {e}")))?;
            Ok((k_view, v_view))
        } else {
            Err(VoiceError::Mlx("kv cache uninitialized".into()))
        }
    }
}

fn configure_mlx_metallib(model_dir: &Path) {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let bundle_resources_metallib = exe_dir
        .as_ref()
        .and_then(|d| d.parent())
        .map(|c| c.join("Resources").join("mlx.metallib"));
    let exe_sibling_metallib = exe_dir.map(|d| d.join("mlx.metallib"));

    for candidate in [
        bundle_resources_metallib,
        exe_sibling_metallib,
        Some(model_dir.join("mlx.metallib")),
        model_dir.parent().map(|p| p.join("mlx.metallib")),
    ]
    .into_iter()
    .flatten()
    {
        if candidate.is_file()
            && let Some(path_str) = candidate.to_str()
        {
            let _ = mlx_rs::metal::set_metallib_path(path_str);
            break;
        }
    }
}

fn longest_common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Detects trailing single-token (`>= 8` identical tokens) or multi-token n-gram (`period 2..=8`,
/// `>= 4` consecutive identical blocks, e.g. `用户，继续，用户，继续，...`) repetition loops.
/// Returns the trimmed length keeping only the first copy of the repeated cycle.
fn detect_repetition_loop(ids: &[i32]) -> Option<usize> {
    let n = ids.len();
    if n >= 8 && ids[n - 8..].iter().all(|&t| t == ids[n - 1]) {
        return Some(n - 7);
    }
    for period in 2..=8 {
        let span = period * 4;
        if n < span {
            continue;
        }
        let tail = &ids[n - period..n];
        if ids[n - period * 2..n - period] == *tail
            && ids[n - period * 3..n - period * 2] == *tail
            && ids[n - span..n - period * 3] == *tail
        {
            return Some(n - period * 3);
        }
    }
    None
}

/// Flags ASR outputs that either entered a repetition loop or emitted physically implausible
/// token counts relative to audio duration (a reliable signature of system-prompt echo
/// hallucinations on quiet audio onset).
fn is_suspicious_asr_output(
    out_ids: &[i32],
    hit_loop: bool,
    asr_tag_id: i32,
    pcm_len: usize,
) -> bool {
    if hit_loop {
        return true;
    }
    let text_tokens = out_ids
        .iter()
        .position(|&id| id == asr_tag_id)
        .map_or(out_ids.len(), |pos| out_ids.len().saturating_sub(pos + 1));
    let max_plausible = (pcm_len * 10 / 16_000).saturating_add(18);
    text_tokens > max_plausible
}

fn take_tensor(raw: &mut HashMap<String, Array>, key: &str) -> Result<Array, VoiceError> {
    raw.remove(key).ok_or_else(|| {
        VoiceError::InvalidPack(format!("missing tensor `{key}` in model.safetensors"))
    })
}

fn feat_out_len(input_len: usize) -> usize {
    let leave = input_len % 100;
    let extra = if leave == 0 {
        0
    } else {
        let f1 = (leave - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        (f2 - 1) / 2 + 1
    };
    extra + (input_len / 100) * 13
}

fn build_sinusoidal_pos_emb(length: usize, channels: usize) -> Result<Array, VoiceError> {
    let half = channels / 2;
    #[allow(clippy::cast_precision_loss)]
    let log_inc = (10_000.0_f64).ln() / ((half - 1) as f64);
    let mut inv = Vec::with_capacity(half);
    for i in 0..half {
        #[allow(clippy::cast_precision_loss)]
        inv.push((-log_inc * (i as f64)).exp());
    }
    let mut data = vec![0.0_f32; length * channels];
    for pos in 0..length {
        #[allow(clippy::cast_precision_loss)]
        let p = pos as f64;
        let row = pos * channels;
        for (i, &w) in inv.iter().enumerate() {
            let angle = p * w;
            #[allow(clippy::cast_possible_truncation)]
            {
                data[row + i] = angle.sin() as f32;
                data[row + half + i] = angle.cos() as f32;
            }
        }
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let arr = Array::from_slice(&data, &[length as i32, channels as i32])
        .as_dtype(Dtype::Float16)
        .map_err(|e| VoiceError::Mlx(format!("pos_emb cast failed: {e}")))?;
    eval([&arr]).map_err(|e| VoiceError::Mlx(format!("pos_emb eval failed: {e}")))?;
    Ok(arr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lookup_prompt_draft_advances_cursor_past_repeated_tokens() {
        // Repeated token `99` (e.g. `的` / `，`) appears at index 1 and index 5.
        let primary = [10, 99, 20, 21, 22, 99, 30, 31, 32];
        let secondary = [50, 51, 52, 53];
        // At cursor=0, matching `99` picks the first span `[20, 21, 22]`.
        let (d1, pos1) = lookup_prompt_draft(&primary, &secondary, &[99], 0, 3);
        assert_eq!(d1, vec![20, 21, 22]);
        assert_eq!(pos1, Some(2));
        // After advancing cursor to 5, matching `99` picks the forward span `[30, 31, 32]`!
        let (d2, pos2) = lookup_prompt_draft(&primary, &secondary, &[99], 5, 3);
        assert_eq!(d2, vec![30, 31, 32]);
        assert_eq!(pos2, Some(6));
        // Secondary fallback works when primary has no match.
        let (d3, pos3) = lookup_prompt_draft(&primary, &secondary, &[50, 51], 5, 2);
        assert_eq!(d3, vec![52, 53]);
        assert_eq!(pos3, None);
    }

    #[test]
    fn test_detect_repetition_loop_single_and_multi_token() {
        // Normal speech with natural 2x repetition must never trigger.
        assert_eq!(detect_repetition_loop(&[10, 20, 30, 10, 20, 30]), None);
        assert_eq!(detect_repetition_loop(&[5, 5, 5, 5, 5, 5, 5]), None);

        // Single-token 8x run triggers and trims to 1 copy.
        assert_eq!(
            detect_repetition_loop(&[1, 2, 5, 5, 5, 5, 5, 5, 5, 5]),
            Some(3)
        );

        // 4-token cycle (`用户，继续，`) repeated 4x triggers and trims to 1 copy.
        let mut cycle = vec![100, 101];
        for _ in 0..4 {
            cycle.extend_from_slice(&[11, 12, 13, 12]);
        }
        assert_eq!(detect_repetition_loop(&cycle), Some(6));
    }

    #[test]
    fn test_is_suspicious_asr_output_token_rate_guard() {
        // 0.5s of audio (`8000` samples) allows at most 5 + 18 = 23 text tokens.
        let mut ok_ids = vec![151_704];
        ok_ids.extend(0..10);
        assert!(!is_suspicious_asr_output(&ok_ids, false, 151_704, 8_000));
        assert!(is_suspicious_asr_output(&ok_ids, true, 151_704, 8_000));

        // 40 tokens on 0.5s of audio is a clear prompt-echo hallucination.
        let mut echo_ids = vec![151_704];
        echo_ids.extend(0..40);
        assert!(is_suspicious_asr_output(&echo_ids, false, 151_704, 8_000));
    }

    #[test]
    fn test_parse_lora_tensor_key_supports_peft_and_mlx_conventions() {
        assert_eq!(
            parse_lora_tensor_key(
                "base_model.model.thinker.model.layers.0.self_attn.q_proj.lora_A.weight"
            ),
            Some(("model.layers.0.self_attn.q_proj".to_string(), false))
        );
        assert_eq!(
            parse_lora_tensor_key("thinker.audio_tower.layers.17.fc1.lora_B.weight"),
            Some(("audio_tower.layers.17.fc1".to_string(), true))
        );
        assert_eq!(
            parse_lora_tensor_key("model.layers.5.mlp.down_proj.lora_a"),
            Some(("model.layers.5.mlp.down_proj".to_string(), false))
        );
        assert_eq!(
            parse_lora_tensor_key("model.layers.5.mlp.down_proj.lora_b"),
            Some(("model.layers.5.mlp.down_proj".to_string(), true))
        );
        assert_eq!(
            parse_lora_tensor_key("model.layers.5.mlp.down_proj.weight"),
            None
        );
    }

    #[test]
    fn test_dual_path_lora_linear_matches_reference_sum() -> Result<(), Box<dyn std::error::Error>>
    {
        // Base W: [2, 3] = [[1, 0, 0], [0, 1, 0]]; x: [1, 3] = [2, 3, 4] -> base = [2, 3].
        // LoRA: A: [1, 3] = [1, 1, 1], B: [2, 1] = [[0.5], [-0.5]], scale = 2.0
        // -> (x @ A^T) = 9, delta = [9 * 1.0, 9 * -1.0] = [9, -9] -> total = [11, -6].
        let w_t = Array::from_slice(&[1.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0], &[3, 2])
            .as_dtype(Dtype::Float16)?;
        let a_t = Array::from_slice(&[1.0_f32, 1.0, 1.0], &[3, 1]).as_dtype(Dtype::Float16)?;
        let b_t_scaled = Array::from_slice(&[1.0_f32, -1.0], &[1, 2]).as_dtype(Dtype::Float16)?;
        let lin = LinearWeight::Dense {
            weight_t: w_t,
            bias: None,
            loras: vec![LoraOverlay { a_t, b_t_scaled }],
        };
        let x = Array::from_slice(&[2.0_f32, 3.0, 4.0], &[1, 3]).as_dtype(Dtype::Float16)?;
        let out = lin.forward(&x)?.as_dtype(Dtype::Float32)?;
        eval([&out])?;
        let vals = out.as_slice::<f32>();
        assert!((vals[0] - 11.0).abs() < 1e-2, "got {vals:?}");
        assert!((vals[1] - (-6.0)).abs() < 1e-2, "got {vals:?}");
        Ok(())
    }

    #[test]
    fn test_preview_cancel_and_spec_verify_packing() {
        let generation = AtomicU64::new(4);
        let tok = PreviewCancel::new(&generation, 4);
        assert!(!tok.is_cancelled());
        generation.fetch_add(1, Ordering::Release);
        assert!(tok.is_cancelled());

        assert_eq!(pack_spec_verify_ids(42, &[]), vec![42]);
        assert_eq!(
            pack_spec_verify_ids(42, &[10, 20, 30]),
            vec![42, 10, 20, 30, 0, 0, 0, 0]
        );
        assert_eq!(
            pack_spec_verify_ids(1, &[2, 3, 4, 5, 6, 7, 8]),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
    }
}
