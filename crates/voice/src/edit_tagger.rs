//! Non-autoregressive Bidirectional Edit-Tagging Pass 2 (`BidirEditTagger`, 6-layer Qwen3-0.6B
//! Full-BPE, 4-bit MLX Metal, `< 10 ms`).
//!
//! Replaces unconstrained free-form autoregressive Pass 2 rewriting for all `[APPEND]` utterances:
//! every draft atom is tagged in ONE unmasked bidirectional Metal forward pass with bounded
//! operations (`KEEP`, `DEL`, `SUB_B`, `SUB_I`), a 7-class trailing-punctuation head, and an
//! open-vocabulary bilinear entity pointer over retrieved `rag_terms`.
//!
//! Because reconstruction can ONLY copy or delete original draft atoms, insert from 6 fixed
//! punctuation marks, or substitute an exact string from `rag_terms`, LLM question-answering
//! fabrication (`#445`), English script wipeout (`#424`), and premature EOS truncation (`#446`,
//! `#411`, `#52`) are structurally impossible.

use std::{fs, path::Path};

use chime_mlx::{
    ByteLevelBpe, Embedding, Linear, QuantConfig, configure_metallib, eval_batch, mlx_dim,
    take_tensor, transpose_2d,
};
use mlx_rs::{
    Array, Dtype as MlxDtype,
    fast::{rms_norm, rope, scaled_dot_product_attention},
    nn::silu,
    ops::indexing::{TryIndexOp, argmax_axis, take_axis},
    transforms::eval,
};
use serde::Deserialize;

use crate::{VoiceError, phonetic_rag::PhoneticMemoryIndex};

const PUNCT_CHARS: [&str; 7] = ["", "，", "。", "？", "！", "、", "；"];
/// Default `train_v29_bidir_edit_tagger.py` `punct_head` training class weights that were NOT
/// baked into the `v0.25.0` safetensors bias (`bayes_action_prior_weights` was baked, while
/// `punct_head` kept its `5.14x` comma-over-NONE odds skew). Subtracting `ln(w)` restores exact
/// Bayes posteriors at zero extra download cost.
const LEGACY_V25_PUNCT_PRIOR_WEIGHTS: [f32; 7] = [0.35, 1.8, 2.0, 2.5, 2.5, 2.2, 2.2];
/// Minimum logit margin `logit(DEL) - logit(KEEP)` required to delete a known spoken hesitation
/// filler (`呃`/`嗯`/`啊`/`额`/`um`/`uh`).
const FILLER_DEL_MIN_MARGIN: f32 = 0.60;
/// Minimum logit margin `logit(DEL) - logit(KEEP)` required to delete an ordinary non-filler
/// content atom (`P(DEL) >= 90%`). Because non-autoregressive tagging scores each character
/// independently, moderate-confidence `DEL` near a filler (`"希望呃，就是"` -> `"希"`, `"看一下呃"`
/// -> `"看一"`) rips two-character words in half unless content deletions require high confidence.
const CONTENT_DEL_MIN_MARGIN: f32 = 2.20;
const ACT_KEEP: i32 = 0;

fn is_spoken_hesitation_atom(atom: &str) -> bool {
    matches!(
        atom.to_ascii_lowercase().as_str(),
        "呃" | "嗯" | "啊" | "额" | "唉" | "唔" | "哦" | "um" | "uh" | "er" | "erm"
    )
}

fn has_explicit_self_correction_cue(draft: &str) -> bool {
    const CUES: [&str; 10] = [
        "不对",
        "说错",
        "重说",
        "不是",
        "等等",
        "改成",
        "换成",
        "算了",
        "scratch that",
        "actually no",
    ];
    let low = draft.to_ascii_lowercase();
    CUES.iter().any(|cue| low.contains(cue))
}

/// Prevents non-autoregressive `DEL` runs from silently wiping multi-atom non-filler content spans
/// (e.g. `"UI的话，我"` before `"呃，就是"`) when the utterance contains neither an explicit
/// self-correction cue (`不对`/`说错`/`重说`) nor an immediate stutter repetition of the next span.
fn guard_non_filler_content_deletions(draft: &str, atoms: &[String], acts: &mut [i32]) {
    if has_explicit_self_correction_cue(draft) {
        return;
    }
    let n = atoms.len().min(acts.len());
    let mut i = 0;
    while i < n {
        if acts[i] != ACT_DEL {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && acts[i] == ACT_DEL {
            i += 1;
        }
        let end = i;
        let non_filler_indices: Vec<usize> = (start..end)
            .filter(|&k| {
                let a = atoms[k].as_str();
                let is_p = a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char);
                !is_p && !is_spoken_hesitation_atom(a)
            })
            .collect();
        if non_filler_indices.len() < 2 {
            continue;
        }
        // Allow genuine stutter deletions where the deleted non-filler span repeats immediately
        // after `end` (e.g. `这个 这个` or `然后 然后`).
        let del_seq: Vec<&str> = non_filler_indices
            .iter()
            .map(|&k| atoms[k].as_str())
            .collect();
        let next_seq: Vec<&str> = (end..n)
            .filter(|&k| acts[k] != ACT_DEL)
            .map(|k| atoms[k].as_str())
            .filter(|a| {
                let is_p = a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char);
                !is_p && !is_spoken_hesitation_atom(a)
            })
            .take(del_seq.len())
            .collect();
        if del_seq == next_seq {
            continue;
        }
        // Restore every non-filler content atom (and any internal punctuation inside the span),
        // while still keeping hesitation fillers inside the run deleted.
        for k in start..end {
            if !is_spoken_hesitation_atom(&atoms[k]) {
                acts[k] = ACT_KEEP;
            }
        }
    }
}
const ACT_DEL: i32 = 1;
const ACT_SUB_B: i32 = 2;
const ACT_SUB_I: i32 = 3;

const UTT_ABORT: i32 = 1;
const UTT_REWRITE: i32 = 2;

const MAX_SEQ_LEN: usize = 384;
const MAX_ENTITIES: usize = 16;

/// Decision produced by [`BidirEditTagger::edit_draft`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditTagDecision {
    /// Cleaned text produced exclusively via bounded copy/delete/punct/entity-sub edits.
    Append(String),
    /// Utterance-level abort/cancel (`"算了"` / pure hesitation fillers).
    AbortNoop,
    /// Explicit cross-sentence rewrite intent (only emitted when `has_prev == true`).
    RewritePrev,
}

#[derive(Debug, Deserialize)]
struct EditTaggerQuantConfig {
    bits: i32,
    group_size: i32,
    #[serde(default)]
    embed_bits: Option<i32>,
    #[serde(default)]
    embed_group_size: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct EditTaggerConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default)]
    quantization: Option<EditTaggerQuantConfig>,
    /// Present when `action_head.2.bias` already had `-ln(w)` baked during export (`v0.25.0+`).
    #[serde(default)]
    bayes_action_prior_weights: Option<Vec<f32>>,
    /// Present when `punct_head.2.bias` already had `-ln(w)` baked during export (`v2+`).
    #[serde(default)]
    bayes_punct_prior_weights: Option<Vec<f32>>,
}

const fn default_rms_eps() -> f32 {
    1e-6
}

const fn default_rope_theta() -> f32 {
    1_000_000.0
}

#[derive(Debug)]
struct BidirLayer {
    in_norm: Array,
    qkv_proj: Linear,
    q_norm: Array,
    k_norm: Array,
    o_proj: Linear,
    post_norm: Array,
    gate_up_proj: Linear,
    down_proj: Linear,
}

#[derive(Debug)]
struct MlpHead {
    w0_t: Array,
    b0: Array,
    w2_t: Array,
    b2: Array,
}

impl MlpHead {
    fn load(
        raw: &mut std::collections::HashMap<String, Array>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let w0_t = transpose_2d(&take_tensor(raw, &format!("{prefix}.0.weight"))?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let b0 = take_tensor(raw, &format!("{prefix}.0.bias"))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let w2_t = transpose_2d(&take_tensor(raw, &format!("{prefix}.2.weight"))?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let b2 = take_tensor(raw, &format!("{prefix}.2.bias"))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        Ok(Self { w0_t, b0, w2_t, b2 })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.w0_t);
        out.push(&self.b0);
        out.push(&self.w2_t);
        out.push(&self.b2);
    }

    fn forward(&self, x: &Array) -> Result<Array, VoiceError> {
        let h1 = silu(
            &x.matmul(&self.w0_t)
                .and_then(|v| v.add(&self.b0))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?,
        )
        .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        h1.matmul(&self.w2_t)
            .and_then(|v| v.add(&self.b2))
            .map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}

#[derive(Debug)]
struct DenseLinearF32 {
    w_t: Array,
    b: Array,
}

impl DenseLinearF32 {
    fn load(
        raw: &mut std::collections::HashMap<String, Array>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let w_t = transpose_2d(&take_tensor(raw, &format!("{prefix}.weight"))?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let b = take_tensor(raw, &format!("{prefix}.bias"))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        Ok(Self { w_t, b })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.w_t);
        out.push(&self.b);
    }

    fn forward(&self, x: &Array) -> Result<Array, VoiceError> {
        x.matmul(&self.w_t)
            .and_then(|v| v.add(&self.b))
            .map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}

/// 6-layer Bidirectional Qwen3-0.6B Edit-Tagging Pass 2 engine (`< 10 ms` on Apple Silicon Metal).
#[derive(Debug)]
pub struct BidirEditTagger {
    cfg: EditTaggerConfig,
    bpe: ByteLevelBpe,
    bos_id: u32,
    embed: Embedding,
    layers: Vec<BidirLayer>,
    norm_w: Array,
    action_head: MlpHead,
    punct_head: MlpHead,
    ent_q: DenseLinearF32,
    ent_k: DenseLinearF32,
    utt_head: MlpHead,
}

impl BidirEditTagger {
    /// Loads a `BidirEditTagger` directory containing `config.json`, `vocab.json`, `merges.txt`,
    /// and `model.safetensors` (4-bit MLX) or `edit_tagger_fp16.safetensors`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if any weight, config, or tokenizer file is missing or malformed.
    #[allow(clippy::too_many_lines)]
    pub fn load_from_dir(dir: &Path) -> Result<Self, VoiceError> {
        configure_metallib(dir);
        let cfg_bytes = fs::read(dir.join("config.json"))?;
        let cfg: EditTaggerConfig = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| VoiceError::Mlx(format!("edit_tagger config.json parse failed: {e}")))?;
        let bpe = ByteLevelBpe::from_dir(dir)?;
        let bos_id = bpe
            .raw_token_id("<|endoftext|>")
            .or_else(|| bpe.raw_token_id("<|im_start|>"))
            .unwrap_or(151_643);

        let st_path = [
            dir.join("model.safetensors"),
            dir.join("edit_tagger_fp16.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            VoiceError::Mlx(format!(
                "missing edit_tagger safetensors in {}",
                dir.display()
            ))
        })?;

        let mut raw = Array::load_safetensors(&st_path)
            .map_err(|e| VoiceError::Mlx(format!("edit_tagger load_safetensors failed: {e}")))?;

        let layer_qcfg = cfg.quantization.as_ref().map(|q| QuantConfig {
            bits: q.bits,
            group_size: q.group_size,
        });
        let embed_qcfg = cfg.quantization.as_ref().map(|q| QuantConfig {
            bits: q.embed_bits.unwrap_or(q.bits),
            group_size: q.embed_group_size.unwrap_or(q.group_size),
        });

        let embed = Embedding::load(&mut raw, "model.embed_tokens", embed_qcfg)?;
        let norm_w = take_tensor(&mut raw, "model.norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let in_norm = take_tensor(&mut raw, &format!("{p}.input_layernorm.weight"))?;
            let q = Linear::load(&mut raw, &format!("{p}.self_attn.q_proj"), layer_qcfg)?;
            let k = Linear::load(&mut raw, &format!("{p}.self_attn.k_proj"), layer_qcfg)?;
            let v = Linear::load(&mut raw, &format!("{p}.self_attn.v_proj"), layer_qcfg)?;
            let qkv_proj = Linear::concat_outputs_lazy(&[&q, &k, &v])?;
            let q_norm = take_tensor(&mut raw, &format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = take_tensor(&mut raw, &format!("{p}.self_attn.k_norm.weight"))?;
            let o_proj = Linear::load(&mut raw, &format!("{p}.self_attn.o_proj"), layer_qcfg)?;
            let post_norm = take_tensor(&mut raw, &format!("{p}.post_attention_layernorm.weight"))?;
            let gate = Linear::load(&mut raw, &format!("{p}.mlp.gate_proj"), layer_qcfg)?;
            let up = Linear::load(&mut raw, &format!("{p}.mlp.up_proj"), layer_qcfg)?;
            let gate_up_proj = Linear::concat_outputs_lazy(&[&gate, &up])?;
            let down_proj = Linear::load(&mut raw, &format!("{p}.mlp.down_proj"), layer_qcfg)?;
            layers.push(BidirLayer {
                in_norm,
                qkv_proj,
                q_norm,
                k_norm,
                o_proj,
                post_norm,
                gate_up_proj,
                down_proj,
            });
        }

        let action_head = MlpHead::load(&mut raw, "action_head")?;
        let mut punct_head = MlpHead::load(&mut raw, "punct_head")?;
        // Legacy `v0.25.0` exports baked `-ln(w)` into `action_head.2.bias` (indicated by
        // `bayes_action_prior_weights`) but omitted `-ln(w)` on `punct_head.2.bias`, inflating
        // comma odds `5.14x` over `NONE` and injecting stray commas into short utterances
        // (`"继续吧。"` -> `"继，续，吧。"`). Apply exact Bayes prior correction at load time
        // whenever `bayes_punct_prior_weights` is not already baked.
        if cfg.bayes_action_prior_weights.is_some() && cfg.bayes_punct_prior_weights.is_none() {
            let neg_log_w: Vec<f32> = LEGACY_V25_PUNCT_PRIOR_WEIGHTS
                .iter()
                .map(|w| -w.ln())
                .collect();
            let adj = Array::from_slice(&neg_log_w, &[7]);
            punct_head.b2 = punct_head.b2.add(&adj).map_err(|e| {
                VoiceError::Mlx(format!("punct_head Bayes prior shift failed: {e}"))
            })?;
        }
        let ent_q = DenseLinearF32::load(&mut raw, "ent_q")?;
        let ent_k = DenseLinearF32::load(&mut raw, "ent_k")?;
        let utt_head = MlpHead::load(&mut raw, "utt_head")?;

        let mut to_eval: Vec<&Array> = Vec::with_capacity(layers.len() * 14 + 24);
        to_eval.push(&norm_w);
        for l in &layers {
            to_eval.push(&l.in_norm);
            l.qkv_proj.collect_arrays(&mut to_eval);
            to_eval.push(&l.q_norm);
            to_eval.push(&l.k_norm);
            l.o_proj.collect_arrays(&mut to_eval);
            to_eval.push(&l.post_norm);
            l.gate_up_proj.collect_arrays(&mut to_eval);
            l.down_proj.collect_arrays(&mut to_eval);
        }
        action_head.collect_arrays(&mut to_eval);
        punct_head.collect_arrays(&mut to_eval);
        ent_q.collect_arrays(&mut to_eval);
        ent_k.collect_arrays(&mut to_eval);
        utt_head.collect_arrays(&mut to_eval);
        eval_batch(&to_eval)?;

        let tagger = Self {
            cfg,
            bpe,
            bos_id,
            embed,
            layers,
            norm_w,
            action_head,
            punct_head,
            ent_q,
            ent_k,
            utt_head,
        };
        // Warm up bidirectional Metal kernels on a tiny synthetic draft.
        let _ = tagger.edit_draft("今天天气不错。", &["天气".to_string()], false);
        Ok(tagger)
    }

    /// Runs ONE unmasked bidirectional Metal forward pass to tag `draft` against `entities`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if Metal execution fails.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    pub fn edit_draft(
        &self,
        draft: &str,
        entities: &[String],
        has_prev: bool,
    ) -> Result<EditTagDecision, VoiceError> {
        let atoms = split_edit_atoms(draft);
        if atoms.is_empty() {
            return Ok(EditTagDecision::AbortNoop);
        }
        let capped_ents: &[String] = &entities[..entities.len().min(MAX_ENTITIES)];
        let (ids, atom_pos, ent_pos) = self.encode_input(&atoms, capped_ents);
        let h_all = self.forward_hidden(&ids)?; // [1, S, D]

        // Gather atom hidden states `[A, D]` and `<bos>` hidden state `[1, D]`.
        let atom_idx_i32: Vec<i32> = atom_pos
            .iter()
            .map(|&p| mlx_dim("atom_pos", p))
            .collect::<Result<_, _>>()?;
        let atom_idx = Array::from_slice(&atom_idx_i32, &[mlx_dim("atoms", atom_idx_i32.len())?]);
        let h_atoms = take_axis(&h_all, &atom_idx, 1)
            .and_then(|a| a.squeeze_axes(&[0]))
            .and_then(|a| a.as_dtype(MlxDtype::Float32))
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;

        let bos_idx = Array::from_slice(&[0_i32], &[1]);
        let h_bos = take_axis(&h_all, &bos_idx, 1)
            .and_then(|a| a.squeeze_axes(&[0]))
            .and_then(|a| a.as_dtype(MlxDtype::Float32))
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;

        let act_lg = self.action_head.forward(&h_atoms)?; // [A, 4]
        let pnc_lg = self.punct_head.forward(&h_atoms)?; // [A, 7]
        let utt_lg = self.utt_head.forward(&h_bos)?; // [1, 3]

        let pnc_pred = argmax_axis(&pnc_lg, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("punct argmax failed: {e}")))?;
        let utt_pred = argmax_axis(&utt_lg, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("utt argmax failed: {e}")))?;

        let (act_pred, ptr_pred) = if ent_pos.is_empty() {
            // Structurally forbid SUB_B / SUB_I when no entities are supplied (`KEEP`/`DEL` only).
            let keep_del = act_lg
                .try_index((.., ..2))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let ap = argmax_axis(&keep_del, -1, false)
                .map_err(|e| VoiceError::Mlx(format!("act argmax failed: {e}")))?;
            (ap, None)
        } else {
            let ent_idx_i32: Vec<i32> = ent_pos
                .iter()
                .map(|&p| mlx_dim("ent_pos", p))
                .collect::<Result<_, _>>()?;
            let ent_idx = Array::from_slice(&ent_idx_i32, &[mlx_dim("ents", ent_idx_i32.len())?]);
            let h_ents = take_axis(&h_all, &ent_idx, 1)
                .and_then(|a| a.squeeze_axes(&[0]))
                .and_then(|a| a.as_dtype(MlxDtype::Float32))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let q_e = self.ent_q.forward(&h_atoms)?; // [A, 256]
            let k_e = self.ent_k.forward(&h_ents)?; // [E, 256]
            let k_e_t = transpose_2d(&k_e)?; // [256, E]
            let ptr_lg = q_e
                .matmul(&k_e_t)
                .map_err(|e| VoiceError::Mlx(format!("entity pointer matmul failed: {e}")))?;
            let ap = argmax_axis(&act_lg, -1, false)
                .map_err(|e| VoiceError::Mlx(format!("act argmax failed: {e}")))?;
            let pp = argmax_axis(&ptr_lg, -1, false)
                .map_err(|e| VoiceError::Mlx(format!("ptr argmax failed: {e}")))?;
            (ap, Some(pp))
        };

        if let Some(ref pp) = ptr_pred {
            eval([&act_lg, &act_pred, &pnc_pred, &utt_pred, pp])
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        } else {
            eval([&act_lg, &act_pred, &pnc_pred, &utt_pred])
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        }

        let utt_cls = utt_pred.as_slice::<u32>()[0].cast_signed();
        if utt_cls == UTT_ABORT {
            return Ok(EditTagDecision::AbortNoop);
        }
        if utt_cls == UTT_REWRITE && has_prev {
            return Ok(EditTagDecision::RewritePrev);
        }

        let act_logits = act_lg.as_slice::<f32>();
        let pncs: Vec<i32> = pnc_pred
            .as_slice::<u32>()
            .iter()
            .map(|&v| v.cast_signed())
            .collect();
        let mut acts: Vec<i32> = act_pred
            .as_slice::<u32>()
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let act = v.cast_signed();
                if act == ACT_DEL {
                    let atom_str = atoms.get(i).map_or("", String::as_str);
                    let is_punct = atom_str.chars().count() == 1
                        && atom_str.chars().next().is_some_and(is_punct_char);
                    if !is_punct
                        && let (Some(&k_lg), Some(&d_lg)) =
                            (act_logits.get(i * 4), act_logits.get(i * 4 + 1))
                    {
                        let min_margin = if is_spoken_hesitation_atom(atom_str) {
                            FILLER_DEL_MIN_MARGIN
                        } else {
                            CONTENT_DEL_MIN_MARGIN
                        };
                        if d_lg - k_lg < min_margin {
                            return ACT_KEEP;
                        }
                    }
                }
                act
            })
            .collect();
        guard_non_filler_content_deletions(draft, &atoms, &mut acts);
        // Multi-modal prosody boundary invariant: Pass-1 ASR hears rising intonation & pauses,
        // whereas text-only `BidirEditTagger` does not. Deleting an acoustic sentence boundary
        // (`？`/`！`/`。`) into ZERO punctuation (when the preceding kept content atom has
        // `pncs[prev] == 0`) destroys prosodic structure (`是吗？就只有这两个。` ->
        // `是吗就只有这两个。`). Preserve `?`/`!` whenever the preceding clause survives, and
        // require `CONTENT_DEL_MIN_MARGIN` before deleting `。`/`.` to nothing.
        for i in 0..acts.len() {
            if acts[i] != ACT_DEL {
                continue;
            }
            let atom_str = atoms.get(i).map_or("", String::as_str);
            let mut ch_iter = atom_str.chars();
            let Some(ch) = ch_iter.next() else {
                continue;
            };
            if ch_iter.next().is_some() || crate::postprocess::punct_precedence(ch) < 3 {
                continue;
            }
            let prev_kept = (0..i).rev().find(|&j| acts[j] != ACT_DEL);
            let Some(prev_idx) = prev_kept else {
                continue;
            };
            let prev_re_puncts = pncs.get(prev_idx).copied().unwrap_or(0) > 0;
            if prev_re_puncts {
                continue;
            }
            let prev_is_content = atoms.get(prev_idx).is_some_and(|a| {
                !(a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char))
            });
            if !prev_is_content {
                continue;
            }
            if matches!(ch, '？' | '！' | '?' | '!') {
                acts[i] = ACT_KEEP;
            } else if let (Some(&k_lg), Some(&d_lg)) =
                (act_logits.get(i * 4), act_logits.get(i * 4 + 1))
                && d_lg - k_lg < CONTENT_DEL_MIN_MARGIN
            {
                acts[i] = ACT_KEEP;
            }
        }
        let ptrs: Vec<i32> = match ptr_pred {
            Some(pp) => pp
                .as_slice::<u32>()
                .iter()
                .map(|&v| v.cast_signed())
                .collect(),
            None => vec![0; acts.len()],
        };
        let reconstructed = apply_structural_post_invariants(
            draft,
            &atoms,
            reconstruct_from_tags(&atoms, &acts, &pncs, &ptrs, capped_ents),
        );
        Ok(EditTagDecision::Append(reconstructed))
    }

    fn encode_input(
        &self,
        atoms: &[String],
        entities: &[String],
    ) -> (Vec<u32>, Vec<usize>, Vec<usize>) {
        let mut ids: Vec<u32> = Vec::with_capacity(atoms.len() * 2 + entities.len() * 4 + 8);
        ids.push(self.bos_id);
        let mut atom_pos = Vec::with_capacity(atoms.len());
        for a in atoms {
            atom_pos.push(ids.len());
            let toks = self.bpe.encode_u32(a);
            if toks.is_empty() {
                ids.push(self.bos_id);
            } else {
                ids.extend(toks);
            }
        }
        let mut ent_pos = Vec::with_capacity(entities.len());
        for (idx, ent) in entities.iter().take(MAX_ENTITIES).enumerate() {
            ent_pos.push(ids.len());
            ids.extend(self.bpe.encode_u32(&format!("|{}:", idx + 1)));
            ids.extend(self.bpe.encode_u32(ent));
        }
        if ids.len() > MAX_SEQ_LEN {
            ids.truncate(MAX_SEQ_LEN);
        }
        let last_i = ids.len().saturating_sub(1);
        for p in &mut atom_pos {
            if *p > last_i {
                *p = last_i;
            }
        }
        for p in &mut ent_pos {
            if *p > last_i {
                *p = last_i;
            }
        }
        (ids, atom_pos, ent_pos)
    }

    #[allow(clippy::cast_precision_loss)]
    fn forward_hidden(&self, token_ids: &[u32]) -> Result<Array, VoiceError> {
        let seq_i32 = mlx_dim("seq_len", token_ids.len())?;
        let d_model = mlx_dim("hidden_size", self.cfg.hidden_size)?;
        let n_heads = mlx_dim("num_attention_heads", self.cfg.num_attention_heads)?;
        let n_kv = mlx_dim("num_key_value_heads", self.cfg.num_key_value_heads)?;
        let head_dim = mlx_dim("head_dim", self.cfg.head_dim)?;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let inter = mlx_dim("intermediate_size", self.cfg.intermediate_size)?;
        let scale = 1.0_f32 / (self.cfg.head_dim as f32).sqrt();
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;

        let ids_arr = Array::from_slice(token_ids, &[seq_i32]);
        let mut h = self
            .embed
            .lookup_ids(&ids_arr)?
            .reshape(&[1, seq_i32, d_model])
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;

        for layer in &self.layers {
            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.in_norm), eps)
                .map_err(|e| VoiceError::Mlx(format!("edit_tagger in_norm failed: {e}")))?;
            let qkv = layer.qkv_proj.forward(&hn)?;
            let q_raw = qkv
                .try_index((.., .., ..q_dim))
                .and_then(|a| a.reshape(&[1, seq_i32, n_heads, head_dim]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let k_raw = qkv
                .try_index((.., .., q_dim..q_dim + kv_dim))
                .and_then(|a| a.reshape(&[1, seq_i32, n_kv, head_dim]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let v = qkv
                .try_index((.., .., q_dim + kv_dim..))
                .and_then(|a| a.reshape(&[1, seq_i32, n_kv, head_dim]))
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;

            let q_normed = rms_norm(&q_raw, Some(&layer.q_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let k_normed = rms_norm(&k_raw, Some(&layer.k_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;

            let q_rope = rope(&q_normed, head_dim, false, Some(theta), 1.0, 0, None)
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let k_rope = rope(&k_normed, head_dim, false, Some(theta), 1.0, 0, None)
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;

            // Unmasked full bidirectional self-attention (`mask = None`).
            let attn = scaled_dot_product_attention(&q_rope, &k_rope, &v, scale, None, None)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .and_then(|a| a.reshape(&[1, seq_i32, q_dim]))
                .map_err(|e| VoiceError::Mlx(format!("edit_tagger sdpa failed: {e}")))?;

            let o_out = layer.o_proj.forward(&attn)?;
            h = res
                .add(&o_out)
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;

            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.post_norm), eps)
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let gate_up = layer.gate_up_proj.forward(&hn)?;
            let gate = gate_up
                .try_index((.., .., ..inter))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let up = gate_up
                .try_index((.., .., inter..))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let ff = silu(&gate)
                .and_then(|g| g.multiply(&up))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let down = layer.down_proj.forward(&ff)?;
            h = res.add(&down).map_err(|e| VoiceError::Mlx(e.to_string()))?;
        }

        rms_norm(&h, Some(&self.norm_w), eps).map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}')
}

fn is_punct_char(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。' | '？' | '！' | '、' | '；' | '：' | ',' | '.' | '?' | '!' | ';' | ':'
    )
}

fn is_ascii_word_char(ch: char) -> bool {
    ch.is_ascii()
        && (ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '+' | '-' | '/' | '#' | '@'))
}

/// Deterministic atom splitter matching `tools/train_v29_bidir_edit_tagger.py::split_edit_atoms`
/// bit-for-bit.
#[must_use]
pub fn split_edit_atoms(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut atoms = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if is_cjk(ch) || is_punct_char(ch) {
            atoms.push(ch.to_string());
            i += 1;
            continue;
        }
        if is_ascii_word_char(ch) {
            let mut j = i + 1;
            while j < chars.len() && is_ascii_word_char(chars[j]) {
                j += 1;
            }
            let mut word: String = chars[i..j].iter().collect();
            let mut trail = Vec::new();
            while word.len() > 1
                && word
                    .chars()
                    .last()
                    .is_some_and(|c| matches!(c, '.' | ',' | '?' | '!' | ';' | ':'))
            {
                if let Some(tp) = word.pop() {
                    trail.push(tp);
                }
            }
            atoms.push(word);
            for tp in trail.into_iter().rev() {
                atoms.push(tp.to_string());
            }
            i = j;
            continue;
        }
        atoms.push(ch.to_string());
        i += 1;
    }
    atoms
}

fn needs_ascii_space(prev: &str, nxt: &str) -> bool {
    let Some(p_end) = prev.chars().last() else {
        return false;
    };
    let Some(n_beg) = nxt.chars().next() else {
        return false;
    };
    p_end.is_ascii_alphanumeric() && n_beg.is_ascii_alphanumeric()
}

/// General cross-script acoustic grounding invariant for `SUB_B..SUB_I` entity replacement:
/// prevents a pure-CJK span (e.g. demonstrative `"那个"`) from being overwritten by an unrelated
/// pure-ASCII entity (e.g. `"postmortem"`) unless the span actually shares cross-lingual phonetic
/// grounding with that entity (e.g. `"卡购"` <-> `"cargo"`, `"可拉得"` <-> `"clade"`).
fn is_sub_span_grounded(span_atoms: &[String], entity: &str) -> bool {
    let span_has_ascii = span_atoms
        .iter()
        .any(|a| a.chars().any(|c| c.is_ascii_alphanumeric()));
    let entity_has_cjk = entity.chars().any(is_cjk);
    if span_has_ascii || entity_has_cjk {
        return true;
    }
    let joined: String = span_atoms.iter().map(String::as_str).collect();
    if joined.is_empty() {
        return false;
    }
    !PhoneticMemoryIndex::from_terms([entity])
        .retrieve_for_draft(&joined, 1)
        .is_empty()
}

fn single_punct_char(s: &str) -> Option<char> {
    let mut it = s.chars();
    let ch = it.next()?;
    if it.next().is_none() && is_punct_char(ch) {
        Some(ch)
    } else {
        None
    }
}

/// Emits a punctuation token under the universal [`crate::postprocess::punct_precedence`] lattice:
/// - Drops leading punctuation (when filler deletion removed everything before it).
/// - Collapses ANY adjacent punctuation collision (`？` + `，` -> `？`, `，` + `。` -> `。`, `，` +
///   `，` -> `，`, `？` + `。` -> `？`), making consecutive punctuation impossible.
fn push_punct_with_precedence<'a>(out: &mut Vec<&'a str>, punct: &'a str) {
    let Some(new_ch) = single_punct_char(punct) else {
        out.push(punct);
        return;
    };
    if out.is_empty() {
        return;
    }
    if let Some(&prev) = out.last()
        && let Some(prev_ch) = single_punct_char(prev)
    {
        if crate::postprocess::punct_precedence(new_ch)
            > crate::postprocess::punct_precedence(prev_ch)
        {
            out.pop();
            out.push(punct);
        }
        return;
    }
    out.push(punct);
}

/// Deterministic reconstruction matching
/// `tools/train_v29_bidir_edit_tagger.py::reconstruct_from_tags` bit-for-bit, upgraded with the
/// universal punctuation precedence lattice so filler deletion can never create adjacent marks.
#[must_use]
pub fn reconstruct_from_tags(
    atoms: &[String],
    actions: &[i32],
    puncts: &[i32],
    ent_ptrs: &[i32],
    entities: &[String],
) -> String {
    let mut out: Vec<&str> = Vec::with_capacity(atoms.len() * 2);
    let mut in_active_sub = false;
    let n = atoms.len();
    for i in 0..n {
        let act = actions.get(i).copied().unwrap_or(ACT_KEEP);
        let p_id = puncts.get(i).copied().unwrap_or(0);
        if act == ACT_DEL {
            in_active_sub = false;
            continue;
        }
        if act == ACT_SUB_B {
            let mut span_end = i + 1;
            while span_end < n && actions.get(span_end).copied().unwrap_or(ACT_KEEP) == ACT_SUB_I {
                span_end += 1;
            }
            let is_single_atom_sub = span_end == i + 1;
            // General self-identity invariant: if a single-atom span ALREADY matches an entity in
            // `entities` verbatim (case-insensitively), keep that exact entity rather than letting
            // a noisy pointer overwrite it with a distractor (e.g. `ML` -> `Colab`).
            let exact_self = if is_single_atom_sub {
                entities
                    .iter()
                    .find(|e| e.eq_ignore_ascii_case(&atoms[i]))
                    .map(String::as_str)
            } else {
                None
            };
            let ptr = ent_ptrs.get(i).copied().unwrap_or(-1);
            let matched = exact_self.or_else(|| {
                if ptr >= 0 {
                    usize::try_from(ptr)
                        .ok()
                        .and_then(|idx| entities.get(idx))
                        .map(String::as_str)
                        .filter(|ent| is_sub_span_grounded(&atoms[i..span_end], ent))
                } else {
                    None
                }
            });
            in_active_sub = matched.is_some();
            let piece = matched.unwrap_or(atoms[i].as_str());
            if let Some(&prev) = out.last()
                && needs_ascii_space(prev, piece)
            {
                out.push(" ");
            }
            out.push(piece);
        } else if act == ACT_SUB_I {
            if !in_active_sub {
                let piece = atoms[i].as_str();
                if let Some(&prev) = out.last()
                    && needs_ascii_space(prev, piece)
                {
                    out.push(" ");
                }
                out.push(piece);
            }
        } else {
            in_active_sub = false;
            let piece = atoms[i].as_str();
            if single_punct_char(piece).is_some() {
                push_punct_with_precedence(&mut out, piece);
                continue;
            }
            if let Some(&prev) = out.last()
                && needs_ascii_space(prev, piece)
            {
                out.push(" ");
            }
            out.push(piece);
        }

        let is_span_end = act == ACT_KEEP
            || (matches!(act, ACT_SUB_B | ACT_SUB_I)
                && (i + 1 >= n || actions.get(i + 1).copied().unwrap_or(ACT_KEEP) != ACT_SUB_I));
        if is_span_end && (1..7).contains(&p_id) {
            let mut nxt_is_kept_p = false;
            for (j, nxt_atom) in atoms.iter().enumerate().skip(i + 1) {
                if actions.get(j).copied().unwrap_or(ACT_KEEP) != ACT_DEL {
                    nxt_is_kept_p = single_punct_char(nxt_atom).is_some();
                    break;
                }
            }
            if !nxt_is_kept_p
                && let Ok(idx) = usize::try_from(p_id)
                && let Some(&p_str) = PUNCT_CHARS.get(idx)
            {
                push_punct_with_precedence(&mut out, p_str);
            }
        }
    }
    out.concat()
}

/// Applies structural punctuation & tail-integrity invariants after tag reconstruction:
/// 1. Preserves terminal sentence punctuation (`。`/`？`/`！`) when the Pass-1 acoustic draft
///    already ended with one and the tagger downgraded it to a dangling trailing comma
///    (`，`/`、`/`；`).
/// 2. Guards ultra-short utterances (`<= 4` content atoms with no internal punctuation in the
///    original draft) from stray mid-word comma injection.
fn apply_structural_post_invariants(
    draft: &str,
    atoms: &[String],
    reconstructed: String,
) -> String {
    let mut text = reconstructed;
    let draft_trim = draft.trim();
    let draft_terminal = draft_trim
        .chars()
        .last()
        .filter(|&c| matches!(c, '。' | '？' | '！' | '.' | '?' | '!'));

    // Guard 1: preserve terminal sentence punctuation (`。`/`？`/`！`) when the Pass-1 acoustic
    // draft already ended with one — never downgrade it to a dangling comma or silently drop it.
    if let Some(term) = draft_terminal
        && !text.is_empty()
    {
        match text.chars().last() {
            Some('，' | ',' | '、' | '；' | ';') => {
                text.pop();
                text.push(term);
            }
            Some(c) if !matches!(c, '。' | '？' | '！' | '.' | '?' | '!') => {
                text.push(term);
            }
            _ => {}
        }
    }

    // Guard 2: ultra-short utterance (`<= 4` non-punct atoms, no internal punct in draft) must not
    // have internal commas injected between adjacent characters (e.g. `"继续吧。"` ->
    // `"继，续，吧。"`).
    let content_atoms = atoms
        .iter()
        .filter(|a| !(a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char)))
        .count();
    let draft_body = draft_terminal.map_or(draft_trim, |t| {
        draft_trim.strip_suffix(t).unwrap_or(draft_trim)
    });
    let draft_has_internal_punct = draft_body.chars().any(is_punct_char);
    if content_atoms <= 4 && !draft_has_internal_punct {
        let mut cleaned = String::with_capacity(text.len());
        let chars: Vec<char> = text.chars().collect();
        for (idx, &ch) in chars.iter().enumerate() {
            let is_last = idx + 1 == chars.len();
            if !is_last && matches!(ch, '，' | ',' | '、' | '；' | ';') {
                continue;
            }
            cleaned.push(ch);
        }
        text = cleaned;
    }

    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_edit_atoms_preserves_identifiers_and_detaches_trailing_punct() {
        assert_eq!(
            split_edit_atoms("检查一下agents.md和v0.24，再看debug."),
            vec![
                "检",
                "查",
                "一",
                "下",
                "agents.md",
                "和",
                "v0.24",
                "，",
                "再",
                "看",
                "debug",
                "."
            ]
        );
    }

    #[test]
    fn reconstruct_from_tags_handles_entity_sub_filler_del_and_spacing() {
        let atoms = split_edit_atoms("a一百，呃，如果要用post mortem写到clade里面。");
        // [a, 一, 百, ，, 呃, ，, 如, 果, 要, 用, post, mortem, 写, 到, clade, 里, 面, 。]
        let mut acts = vec![ACT_KEEP; atoms.len()];
        let pncs = vec![0; atoms.len()];
        let mut ptrs = vec![0; atoms.len()];
        // a一百 -> A100 (slot 0)
        acts[0] = ACT_SUB_B;
        acts[1] = ACT_SUB_I;
        acts[2] = ACT_SUB_I;
        ptrs[0] = 0;
        // 呃， -> DEL
        acts[4] = ACT_DEL;
        acts[5] = ACT_DEL;
        // post mortem -> postmortem (slot 1)
        acts[10] = ACT_SUB_B;
        acts[11] = ACT_SUB_I;
        ptrs[10] = 1;

        let ents = vec!["A100".to_string(), "postmortem".to_string()];
        let out = reconstruct_from_tags(&atoms, &acts, &pncs, &ptrs, &ents);
        assert_eq!(out, "A100，如果要用postmortem写到clade里面。");
    }

    #[test]
    fn post_invariants_prevent_short_comma_spam_and_terminal_downgrade() {
        let draft1 = "继续吧。";
        let atoms1 = split_edit_atoms(draft1);
        assert_eq!(
            apply_structural_post_invariants(draft1, &atoms1, "继，续，吧。".to_string()),
            "继续吧。"
        );

        let draft2 = "比如这个。";
        let atoms2 = split_edit_atoms(draft2);
        assert_eq!(
            apply_structural_post_invariants(draft2, &atoms2, "比如这，个，".to_string()),
            "比如这个。"
        );

        let draft3 = "我在输一些短字的时候，它会加太多的标点。";
        let atoms3 = split_edit_atoms(draft3);
        assert_eq!(
            apply_structural_post_invariants(
                draft3,
                &atoms3,
                "我在输一些短字的时候，它会加太多的标点，".to_string()
            ),
            "我在输一些短字的时候，它会加太多的标点。"
        );
        assert_eq!(
            apply_structural_post_invariants(
                draft3,
                &atoms3,
                "我在输一些短字的时候，它会加太多的标点".to_string()
            ),
            "我在输一些短字的时候，它会加太多的标点。"
        );

        let draft4 = "UI的话，我希望呃，就是content的部分应该铺满整个screen。";
        let atoms4 = split_edit_atoms(draft4);
        let mut acts4 = vec![ACT_KEEP; atoms4.len()];
        // Simulate bogus DEL across "UI的话，我" and "呃"
        for a in acts4.iter_mut().take(5) {
            *a = ACT_DEL;
        }
        acts4[7] = ACT_DEL; // 呃
        guard_non_filler_content_deletions(draft4, &atoms4, &mut acts4);
        assert_eq!(acts4[0], ACT_KEEP);
        assert_eq!(acts4[4], ACT_KEEP);
        assert_eq!(acts4[7], ACT_DEL);
    }

    #[test]
    fn punct_precedence_lattice_prevents_any_consecutive_or_leading_punct() {
        // Live regression: `怎么办？呃，我觉得` with `DEL(呃)` must collapse `？,` -> `？`
        let atoms1 = split_edit_atoms("未来怎么办？呃，我觉得应该存下来。");
        let mut acts1 = vec![ACT_KEEP; atoms1.len()];
        let del_idx = atoms1.iter().position(|a| a == "呃").unwrap_or(0);
        assert_eq!(atoms1[del_idx], "呃");
        acts1[del_idx] = ACT_DEL;
        let out1 = reconstruct_from_tags(
            &atoms1,
            &acts1,
            &vec![0; atoms1.len()],
            &vec![0; atoms1.len()],
            &[],
        );
        assert_eq!(out1, "未来怎么办？我觉得应该存下来。");

        // Stronger sentence terminator replaces weaker clause comma (`好的，呃。` -> `好的。`)
        let atoms2 = split_edit_atoms("好的，呃。");
        let mut acts2 = vec![ACT_KEEP; atoms2.len()];
        acts2[3] = ACT_DEL; // 呃
        let out2 = reconstruct_from_tags(
            &atoms2,
            &acts2,
            &vec![0; atoms2.len()],
            &vec![0; atoms2.len()],
            &[],
        );
        assert_eq!(out2, "好的。");

        // Leading punctuation left behind after deleting initial filler (`呃，注意看。` ->
        // `注意看。`)
        let atoms3 = split_edit_atoms("呃，注意看。");
        let mut acts3 = vec![ACT_KEEP; atoms3.len()];
        acts3[0] = ACT_DEL; // 呃
        let out3 = reconstruct_from_tags(
            &atoms3,
            &acts3,
            &vec![0; atoms3.len()],
            &vec![0; atoms3.len()],
            &[],
        );
        assert_eq!(out3, "注意看。");
    }
}
