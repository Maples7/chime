#!/usr/bin/env python3
"""
Chime P3: On-Device Qwen3-ASR Distillation + Group-64 Affine QAT
(`Qwen3-ASR-1.7B` Teacher -> `BI-12L` 76.9K-Vocab Student, ~304 MB in MLX `a4e8d4`).

Pipeline:
  0. Empirical Block-Influence (`1 - cos(h_in, h_out)`) scan across the 28 decoder layers of
     `Qwen3-ASR-0.6B` on held-in bilingual speech; locks layers {0, 27} and retains top-10 interior
     layers (`BI-12L`, 12/28 decoder layers = 2.33x shallower decoder, preserving full 18L AuT).
  1. Lossless 76.9K ZH+EN vocabulary compaction using `vocab_map.json` (matching Chime P2).
  2. Bilingual training corpus (google/fleurs cmn_hans_cn + en_us + carlot/aishell1 +
     openslr/librispeech_asr) with `Qwen3-ASR-1.7B` teacher relabeling for crisp punctuation/ITN.
  3. Phase 1 (BF16 online distillation from frozen `Qwen3-ASR-1.7B` projected onto the exact
     76.9K vocabulary: `0.70 * KL(T=1.5) + 0.30 * CE`; first 300 steps freeze AuT, then full).
  4. Phase 2 (exact MLX-matching Group-64 Affine STE QAT: 4-bit AuT/Decoder + 8-bit tied embed).
  5. Periodic Champion-vs-Challenger CER evaluation on held-out FLEURS + Chime's 7 real WAVs.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
from safetensors.torch import save_file

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def fake_quant_mlx_affine(w: torch.Tensor, bits: int = 4, group_size: int = 64) -> torch.Tensor:
    """Exact mirror of MLX group-wise affine quantization with Straight-Through Estimator."""
    orig_shape = w.shape
    w_f = w.float()
    w_g = w_f.reshape(-1, group_size)
    w_min = w_g.amin(dim=-1, keepdim=True)
    w_max = w_g.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = (w_max - w_min).clamp_min(1e-6) / qmax
    q = torch.round((w_g - w_min) / scale).clamp(0.0, qmax)
    w_dq = (q * scale + w_min).reshape(orig_shape).to(w.dtype)
    return w + (w_dq - w).detach()


class QatLinearWrapper(nn.Module):
    def __init__(self, orig: nn.Linear, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.bits = bits
        self.group_size = group_size
        self.qat_enabled = False
        self._eval_q_weight: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._eval_q_weight is not None:
            w = self._eval_q_weight
        elif self.qat_enabled:
            w = fake_quant_mlx_affine(self.weight, self.bits, self.group_size)
        else:
            w = self.weight
        return F.linear(x, w.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)


class QatTiedEmbedding(nn.Module):
    def __init__(self, orig: nn.Embedding, bits: int = 8, group_size: int = 64) -> None:
        super().__init__()
        self.weight = orig.weight
        self.padding_idx = orig.padding_idx
        self.bits = bits
        self.group_size = group_size
        self.qat_enabled = False
        self._eval_q_weight: Optional[torch.Tensor] = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._eval_q_weight is not None:
            w = self._eval_q_weight
        elif self.qat_enabled:
            w = fake_quant_mlx_affine(self.weight, self.bits, self.group_size)
        else:
            w = self.weight
        return F.embedding(input_ids, w, padding_idx=self.padding_idx)


class QatTiedLmHead(nn.Module):
    def __init__(self, shared_embed: QatTiedEmbedding) -> None:
        super().__init__()
        self.shared_embed = shared_embed

    @property
    def weight(self) -> nn.Parameter:
        return self.shared_embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shared_embed._eval_q_weight is not None:
            w = self.shared_embed._eval_q_weight
        elif self.shared_embed.qat_enabled:
            w = fake_quant_mlx_affine(
                self.shared_embed.weight, self.shared_embed.bits, self.shared_embed.group_size
            )
        else:
            w = self.shared_embed.weight
        return F.linear(x, w.to(x.dtype))


def wrap_module_for_qat(thinker: nn.Module, audio_bits: int = 4, embed_bits: int = 8, decoder_bits: int = 4, group_size: int = 64) -> List[nn.Module]:
    """Replaces quantized linear & tied-embed layers with QAT-capable wrappers."""
    qat_modules: List[nn.Module] = []

    # 1. Tied embed_tokens & lm_head (8-bit).
    qat_emb = QatTiedEmbedding(thinker.model.embed_tokens, bits=embed_bits, group_size=group_size)
    thinker.model.embed_tokens = qat_emb
    thinker.lm_head = QatTiedLmHead(qat_emb)
    qat_modules.append(qat_emb)

    # 2. Audio tower linear weights (`conv_out` + `layers.*`).
    if isinstance(thinker.audio_tower.conv_out, nn.Linear) and thinker.audio_tower.conv_out.in_features % group_size == 0:
        w = QatLinearWrapper(thinker.audio_tower.conv_out, bits=audio_bits, group_size=group_size)
        thinker.audio_tower.conv_out = w
        qat_modules.append(w)

    for layer in thinker.audio_tower.layers:
        for parent, attr in [
            (layer.self_attn, "q_proj"),
            (layer.self_attn, "k_proj"),
            (layer.self_attn, "v_proj"),
            (layer.self_attn, "out_proj"),
            (layer, "fc1"),
            (layer, "fc2"),
        ]:
            mod = getattr(parent, attr, None)
            if isinstance(mod, nn.Linear) and mod.in_features % group_size == 0:
                w = QatLinearWrapper(mod, bits=audio_bits, group_size=group_size)
                setattr(parent, attr, w)
                qat_modules.append(w)

    # 3. Decoder layers (4-bit).
    for layer in thinker.model.layers:
        for parent, attr in [
            (layer.self_attn, "q_proj"),
            (layer.self_attn, "k_proj"),
            (layer.self_attn, "v_proj"),
            (layer.self_attn, "o_proj"),
            (layer.mlp, "gate_proj"),
            (layer.mlp, "up_proj"),
            (layer.mlp, "down_proj"),
        ]:
            mod = getattr(parent, attr, None)
            if isinstance(mod, nn.Linear) and mod.in_features % group_size == 0:
                w = QatLinearWrapper(mod, bits=decoder_bits, group_size=group_size)
                setattr(parent, attr, w)
                qat_modules.append(w)

    return qat_modules


def set_qat_enabled(qat_modules: List[nn.Module], enabled: bool) -> None:
    for m in qat_modules:
        m.qat_enabled = enabled


@torch.no_grad()
def freeze_qat_eval_cache(qat_modules: List[nn.Module]) -> None:
    """Materializes fake-quantized BF16 weights ONCE before autoregressive eval (~100x faster)."""
    for m in qat_modules:
        m._eval_q_weight = fake_quant_mlx_affine(m.weight.detach(), m.bits, m.group_size).to(torch.bfloat16)


def clear_qat_eval_cache(qat_modules: List[nn.Module]) -> None:
    for m in qat_modules:
        m._eval_q_weight = None


def normalize_for_cer(s: str) -> str:
    s = re.sub(r"<asr_text>", "", s)
    s = re.sub(r"^language\s+\w+", "", s.strip(), flags=re.I)
    s = re.sub(r"[\s，。！？、；：“”‘’（）()\[\],.!?;:'\"-]+", "", s.lower())
    return s


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def compute_cer(hyps: List[str], refs: List[str]) -> float:
    tot_err = 0
    tot_len = 0
    for h, r in zip(hyps, refs):
        hn = normalize_for_cer(h)
        rn = normalize_for_cer(r)
        tot_err += edit_distance(hn, rn)
        tot_len += max(1, len(rn))
    return tot_err / max(1, tot_len)


def resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
    return arr.astype(np.float32, copy=False)


def build_prompt_text(processor: Qwen3ASRProcessor, system_prompt: str = "", response: Optional[str] = None) -> str:
    base = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if response is not None:
        return base + response + "<|im_end|>"
    return base


def extract_asr_body(raw: str) -> str:
    if "<asr_text>" in raw:
        return raw.split("<asr_text>", 1)[1].replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


@torch.no_grad()
def greedy_transcribe_batch(
    model: Qwen3ASRForConditionalGeneration,
    processor: Qwen3ASRProcessor,
    audios: List[np.ndarray],
    prompts: List[str],
    id_remap_fwd: Optional[torch.Tensor] = None,
    id_remap_inv: Optional[List[int]] = None,
    eos_ids: Optional[List[int]] = None,
    max_new_tokens: int = 160,
) -> List[str]:
    model.eval()
    device = next(model.parameters()).device
    results: List[str] = []
    for wav, sp in zip(audios, prompts):
        text_prompt = build_prompt_text(processor, system_prompt=sp, response=None)
        inputs = processor(text=[text_prompt], audio=[wav], return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        input_features = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
        feature_attention_mask = inputs["feature_attention_mask"].to(device)

        if id_remap_fwd is not None:
            input_ids = id_remap_fwd[input_ids]

        eos_set = set(eos_ids or [151645, 151643])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.thinker(
                input_ids=input_ids,
                attention_mask=attention_mask,
                input_features=input_features,
                feature_attention_mask=feature_attention_mask,
                use_cache=True,
            )
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen: List[int] = []
            last_tid = -1
            rep = 0
            for _ in range(max_new_tokens):
                tid = int(next_tok.item())
                if tid in eos_set:
                    break
                if tid == last_tid:
                    rep += 1
                    if rep >= 8:
                        break
                else:
                    last_tid = tid
                    rep = 0
                gen.append(tid)
                out = model.thinker(
                    input_ids=next_tok,
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        if id_remap_inv is not None:
            gen = [id_remap_inv[t] for t in gen]
        raw = processor.tokenizer.decode(gen, skip_special_tokens=False)
        results.append(raw)
    return results


@torch.no_grad()
def scan_block_influence(
    model_06: Qwen3ASRForConditionalGeneration,
    processor: Qwen3ASRProcessor,
    samples: List[Tuple[np.ndarray, str]],
    keep_n: int = 12,
) -> List[int]:
    """Computes ShortGPT Block Influence `1 - cos(h_l, h_{l+1})` over decoder layers."""
    model_06.eval()
    device = next(model_06.parameters()).device
    n_layers = len(model_06.thinker.model.layers)
    bi_sum = torch.zeros(n_layers, dtype=torch.float64)
    count = 0

    for wav, resp in samples:
        text = build_prompt_text(processor, "", response=resp)
        inputs = processor(text=[text], audio=[wav], return_tensors="pt", padding=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model_06.thinker(
                input_ids=inputs["input_ids"].to(device),
                attention_mask=inputs["attention_mask"].to(device),
                input_features=inputs["input_features"].to(device=device, dtype=torch.bfloat16),
                feature_attention_mask=inputs["feature_attention_mask"].to(device),
                output_hidden_states=True,
                use_cache=False,
            )
        hs = out.hidden_states  # tuple of (n_layers + 1) tensors [1, T, D]
        for l in range(n_layers):
            h_in = hs[l][0].float()
            h_out = hs[l + 1][0].float()
            cos = F.cosine_similarity(h_in, h_out, dim=-1).mean().item()
            bi_sum[l] += 1.0 - cos
        count += 1

    bi_scores = (bi_sum / max(1, count)).tolist()
    print("[BI Scan] Per-layer Block Influence (higher = more important):", flush=True)
    for idx, sc in enumerate(bi_scores):
        print(f"  layer {idx:2d}: BI = {sc:.5f}", flush=True)

    # Always keep layer 0 and final layer (n_layers - 1), pick top (keep_n - 2) interior layers.
    interior = list(range(1, n_layers - 1))
    interior.sort(key=lambda i: bi_scores[i], reverse=True)
    selected = sorted([0, n_layers - 1] + interior[: keep_n - 2])
    print(f"[BI Scan] Selected {keep_n}/{n_layers} layers: {selected}", flush=True)
    return selected


def load_bilingual_corpora(
    max_fleurs_zh: int = 2400,
    max_fleurs_en: int = 1600,
    max_aishell: int = 4000,
    max_libri: int = 1500,
    eval_fleurs_zh: int = 40,
    eval_fleurs_en: int = 20,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Loads compact, clean bilingual audio samples in memory (float32 16 kHz, 1.0s..15.0s)."""
    train_items: List[Dict[str, Any]] = []
    eval_items: List[Dict[str, Any]] = []

    def ingest(ds_name: str, cfg: Optional[str], split: str, audio_key: str, text_key: str, lang_tag: str, limit: int, target_list: List[Dict[str, Any]], needs_teacher_relabel: bool) -> None:
        t0 = time.perf_counter()
        added = 0
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            for row in ds:
                a = row[audio_key]
                wav = resample_to_16k(a["array"], int(a["sampling_rate"]))
                dur = len(wav) / 16000.0
                if dur < 1.0 or dur > 15.0:
                    continue
                txt = str(row.get(text_key, "")).strip()
                if not txt:
                    continue
                target_list.append({
                    "audio": wav,
                    "raw_text": txt,
                    "lang": lang_tag,
                    "relabel": needs_teacher_relabel,
                })
                added += 1
                if added >= limit:
                    break
        except Exception as e:
            print(f"[Data] Warning loading {ds_name}/{cfg}/{split}: {e}", flush=True)
        print(f"[Data] Loaded {added} clips from {ds_name} ({cfg or 'default'}:{split}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Held-out eval split first (FLEURS test).
    ingest("google/fleurs", "cmn_hans_cn", "test", "audio", "raw_transcription", "Chinese", eval_fleurs_zh, eval_items, False)
    ingest("google/fleurs", "en_us", "test", "audio", "raw_transcription", "English", eval_fleurs_en, eval_items, False)

    # Train splits (FLEURS already has native punctuation; relabel AISHELL-1 & LibriSpeech with 1.7B).
    ingest("google/fleurs", "cmn_hans_cn", "train", "audio", "raw_transcription", "Chinese", max_fleurs_zh, train_items, False)
    ingest("google/fleurs", "en_us", "train", "audio", "raw_transcription", "English", max_fleurs_en, train_items, False)
    ingest("carlot/aishell1", None, "train", "audio", "transcription", "Chinese", max_aishell, train_items, True)
    ingest("openslr/librispeech_asr", "clean", "train.100", "audio", "text", "English", max_libri, train_items, True)

    random.Random(42).shuffle(train_items)
    print(f"[Data] Total train={len(train_items)}, held-out eval={len(eval_items)}", flush=True)
    return train_items, eval_items


@torch.no_grad()
def relabel_with_teacher(
    teacher: Qwen3ASRForConditionalGeneration,
    processor: Qwen3ASRProcessor,
    items: List[Dict[str, Any]],
    batch_size: int = 12,
) -> None:
    """Uses batched Qwen3-ASR-1.7B greedy generation to emit clean punctuated targets (~10x faster)."""
    t0 = time.perf_counter()
    device = next(teacher.parameters()).device
    teacher.eval()
    to_relabel: List[int] = []
    for idx, item in enumerate(items):
        if not item.get("relabel", False):
            item["target_raw"] = f"language {item['lang']}<asr_text>{item['raw_text']}"
        else:
            to_relabel.append(idx)

    if not to_relabel:
        return

    # Sort relabel indices by audio duration to minimize padding waste in batched generation.
    to_relabel.sort(key=lambda idx: len(items[idx]["audio"]))
    orig_pad_side = getattr(processor.tokenizer, "padding_side", "right")
    processor.tokenizer.padding_side = "left"
    done = 0
    try:
        for start in range(0, len(to_relabel), batch_size):
            batch_idxs = to_relabel[start : start + batch_size]
            wavs = [items[i]["audio"] for i in batch_idxs]
            prompts = [build_prompt_text(processor, "", response=None) for _ in batch_idxs]
            inputs = processor(text=prompts, audio=wavs, return_tensors="pt", padding=True)
            input_ids = inputs["input_ids"].to(device)
            attn_mask = inputs["attention_mask"].to(device)
            in_feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
            feat_mask = inputs["feature_attention_mask"].to(device)

            bsz = len(batch_idxs)
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)
            gens: List[List[int]] = [[] for _ in range(bsz)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = teacher.thinker(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    input_features=in_feats,
                    feature_attention_mask=feat_mask,
                    use_cache=True,
                )
                past = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur_mask = attn_mask
                for _ in range(96):
                    tids = next_tok.squeeze(-1).tolist()
                    for bi, tid in enumerate(tids):
                        if not finished[bi]:
                            if tid in (151645, 151643):
                                finished[bi] = True
                            else:
                                gens[bi].append(int(tid))
                    if bool(finished.all().item()):
                        break
                    cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=device)], dim=1)
                    out = teacher.thinker(
                        input_ids=next_tok,
                        attention_mask=cur_mask,
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            for bi, item_idx in enumerate(batch_idxs):
                raw = processor.tokenizer.decode(gens[bi], skip_special_tokens=False).strip()
                if "<asr_text>" in raw and len(extract_asr_body(raw)) > 0:
                    items[item_idx]["target_raw"] = raw
                else:
                    it = items[item_idx]
                    items[item_idx]["target_raw"] = f"language {it['lang']}<asr_text>{it['raw_text']}"

            done += len(batch_idxs)
            if done % 480 < batch_size or done == len(to_relabel):
                print(f"[Relabel 1.7B batched] {done}/{len(to_relabel)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    finally:
        processor.tokenizer.padding_side = orig_pad_side


def export_student_safetensors(
    student: Qwen3ASRForConditionalGeneration,
    out_dir: Path,
    selected_layers: List[int],
    vocab_map: dict,
    src_cfg: dict,
) -> None:
    """Exports clean FP16 safetensors (without `thinker.` prefix, tied lm_head omitted) ready for
    `tools/quantize_qwen3_asr.py`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}

    for k, v in student.thinker.state_dict().items():
        if k.startswith("lm_head.") or ".shared_embed." in k:
            continue
        # Map QatLinearWrapper/QatTiedEmbedding parameter names cleanly (they keep `.weight`/`.bias`).
        sd[k] = v.detach().to(torch.float16).cpu().contiguous()

    save_file(sd, str(out_dir / "model.safetensors"))

    cfg = json.loads(json.dumps(src_cfg))
    tcfg = cfg["thinker_config"]["text_config"]
    tcfg["num_hidden_layers"] = len(selected_layers)
    tcfg["vocab_size"] = int(vocab_map["new_vocab_size"])
    tcfg["tie_word_embeddings"] = True
    sp = vocab_map["specials"]
    cfg["thinker_config"]["audio_start_token_id"] = int(sp["<|audio_start|>"])
    cfg["thinker_config"]["audio_end_token_id"] = int(sp["<|audio_end|>"])
    cfg["thinker_config"]["audio_token_id"] = int(sp["<|audio_pad|>"])
    cfg["selected_decoder_layers"] = selected_layers
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Export] Wrote {len(sd)} FP16 tensors to {out_dir / 'model.safetensors'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chime P3 Qwen3-ASR-1.7B -> BI-12L QAT Distillation")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/chime_asr"))
    parser.add_argument("--vocab-map", type=Path, default=Path("/content/chime_asr/vocab_map.json"))
    parser.add_argument("--eval-wavs", type=Path, default=Path("/content/chime_asr/eval_wavs"))
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--steps", type=int, default=2600)
    parser.add_argument("--qat-start-step", type=int, default=2000)
    parser.add_argument("--freeze-audio-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--kl-alpha", type=float, default=0.70)
    parser.add_argument("--max-fleurs-zh", type=int, default=2200)
    parser.add_argument("--max-fleurs-en", type=int, default=1200)
    parser.add_argument("--max-aishell", type=int, default=3500)
    parser.add_argument("--max-libri", type=int, default=1200)
    parser.add_argument("--eval-every", type=int, default=400)
    args = parser.parse_args()

    device = torch.device("cuda")
    vocab_map = json.loads(args.vocab_map.read_text(encoding="utf-8"))
    keep_ids: List[int] = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab = int(vocab_map["orig_vocab_size"])
    new_vocab = int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    student_eos = [int(sp["<|im_end|>"]), int(sp["<|endoftext|>"])]

    # Build O(1) GPU lookup table mapping original 151K token ID -> pruned 77K token ID.
    # Any dropped rare non-ZH/EN ID maps to space/unk fallback (safe guard, filtered out of loss).
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for new_i, old_i in enumerate(keep_ids):
        old_to_new_cpu[old_i] = new_i
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)

    print(f"[Init] Loading Qwen3-ASR-0.6B & 1.7B on {torch.cuda.get_device_name(0)}...", flush=True)
    from huggingface_hub import snapshot_download
    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    src_cfg = json.loads((p06 / "config.json").read_text(encoding="utf-8"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p06))

    # Load Chime's 7 real benchmark WAVs for direct progress tracking.
    chime_eval_cases = [
        ("zh_daily.wav", ""),
        ("mix_dev2.wav", "Pull Request, main, cargo test, swift build"),
        ("mix_ai.wav", "Qwen3-ASR, Apple Silicon"),
        ("zh_long.wav", ""),
        ("zh_itn.wav", ""),
        ("entity.wav", "Chime, Apple Silicon, Qwen3"),
    ]
    chime_wavs: List[Tuple[str, np.ndarray, str]] = []
    for fname, sprompt in chime_eval_cases:
        fpath = args.eval_wavs / fname
        if fpath.is_file():
            wav, sr = sf.read(str(fpath), dtype="float32")
            chime_wavs.append((fname, resample_to_16k(wav, sr), sprompt))
    print(f"[Init] Loaded {len(chime_wavs)} Chime real eval WAVs", flush=True)

    # 1. Load bilingual train + held-out FLEURS eval corpora.
    train_items, eval_items = load_bilingual_corpora(
        max_fleurs_zh=args.max_fleurs_zh,
        max_fleurs_en=args.max_fleurs_en,
        max_aishell=args.max_aishell,
        max_libri=args.max_libri,
    )

    # 2. Load Teacher (Qwen3-ASR-1.7B, frozen BF16) + baseline eval + relabeling.
    teacher = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    print("[Eval] Benchmarking Teacher Qwen3-ASR-1.7B on held-out FLEURS + Chime WAVs...", flush=True)
    eval_audios = [x["audio"] for x in eval_items]
    eval_refs = [x["raw_text"] for x in eval_items]
    t_eval_raw = greedy_transcribe_batch(teacher, processor, eval_audios, [""] * len(eval_audios))
    t_cer = compute_cer([extract_asr_body(r) for r in t_eval_raw], eval_refs)
    print(f"[Baseline] Teacher 1.7B held-out FLEURS CER = {t_cer * 100:.2f}%", flush=True)

    t_chime_raw = greedy_transcribe_batch(
        teacher, processor, [w for _, w, _ in chime_wavs], [p for _, _, p in chime_wavs]
    )
    for (fn, _, _), r in zip(chime_wavs, t_chime_raw):
        print(f"  [1.7B Teacher] {fn:12s}: {extract_asr_body(r)}", flush=True)

    # Relabel training set with 1.7B teacher (cached to disk so restarts skip relabeling).
    cache_labels_path = args.work_dir / f"teacher_labels_{len(train_items)}.json"
    if cache_labels_path.is_file():
        cached_labels = json.loads(cache_labels_path.read_text(encoding="utf-8"))
        if len(cached_labels) == len(train_items):
            for it, lab in zip(train_items, cached_labels):
                it["target_raw"] = lab
            print(f"[Relabel] Loaded {len(cached_labels)} cached 1.7B teacher labels", flush=True)
        else:
            relabel_with_teacher(teacher, processor, train_items)
            cache_labels_path.write_text(json.dumps([x["target_raw"] for x in train_items], ensure_ascii=False), encoding="utf-8")
    else:
        relabel_with_teacher(teacher, processor, train_items)
        cache_labels_path.write_text(json.dumps([x["target_raw"] for x in train_items], ensure_ascii=False), encoding="utf-8")

    # 3. Load 0.6B base -> baseline eval + Block-Influence scan -> prune to BI-12L + 76.9K vocab.
    student = Qwen3ASRForConditionalGeneration.from_pretrained(str(p06), dtype=torch.bfloat16).to(device)
    b06_eval_raw = greedy_transcribe_batch(student, processor, eval_audios, [""] * len(eval_audios))
    b06_cer = compute_cer([extract_asr_body(r) for r in b06_eval_raw], eval_refs)
    print(f"[Baseline] Original 0.6B (28L, 151K) held-out FLEURS CER = {b06_cer * 100:.2f}%", flush=True)

    bi_samples = [(x["audio"], x["target_raw"]) for x in train_items[:64]]
    selected_layers = scan_block_influence(student, processor, bi_samples, keep_n=args.num_layers)

    # Prune decoder layers in-place and re-index layer_idx.
    kept_blocks = nn.ModuleList([student.thinker.model.layers[i] for i in selected_layers])
    for new_idx, blk in enumerate(kept_blocks):
        if hasattr(blk, "self_attn") and hasattr(blk.self_attn, "layer_idx"):
            blk.self_attn.layer_idx = new_idx
    student.thinker.model.layers = kept_blocks
    student.thinker.config.text_config.num_hidden_layers = args.num_layers

    # Prune tied embed_tokens & lm_head to 76.9K vocab in FP32 master weights for stable QAT.
    with torch.no_grad():
        pruned_emb_w = student.thinker.model.embed_tokens.weight.data[keep_ids_gpu].float().clone()
    new_emb = nn.Embedding(new_vocab, pruned_emb_w.shape[1], device=device, dtype=torch.float32)
    new_emb.weight = nn.Parameter(pruned_emb_w)
    student.thinker.model.embed_tokens = new_emb
    student.thinker.config.text_config.vocab_size = new_vocab
    student.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
    student.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    student.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    # Convert student parameters to FP32 master weights (AMP BF16 autocast during forward).
    student = student.float()
    qat_modules = wrap_module_for_qat(student.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    print(f"[Student] BI-{args.num_layers}L ({new_vocab} vocab) ready with {len(qat_modules)} QAT modules", flush=True)

    # Remap lookup tensor on GPU (fallback unmapped token to 0, masked out in loss).
    old_to_new_gpu = old_to_new_cpu.clamp_min(0).to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0

    # Filter out any training sample whose target contains an out-of-76.9K token (rare foreign script).
    filtered_train = []
    for it in train_items:
        tids = processor.tokenizer.encode(it["target_raw"], add_special_tokens=False)
        if tids and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids):
            filtered_train.append(it)
    print(f"[Data] Filtered train items 100% covered by 76.9K vocab: {len(filtered_train)}/{len(train_items)}", flush=True)

    # Optimizer with separate LR group for audio_tower (0.25x) vs decoder+embed (1.0x).
    audio_params = list(student.thinker.audio_tower.parameters())
    audio_ids = {id(p) for p in audio_params}
    dec_params = [p for p in student.thinker.parameters() if id(p) not in audio_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": audio_params, "lr": args.lr * 0.25, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        warmup = 100
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Freeze audio_tower initially so 12L decoder aligns first.
    for p in audio_params:
        p.requires_grad_(False)
    print(f"[Train] Phase 1: Audio tower frozen for first {args.freeze_audio_steps} steps; QAT starts at step {args.qat_start_step}", flush=True)

    asr_tag_orig = 151704
    best_cer = 999.0
    rng = random.Random(2026)
    t_train_start = time.perf_counter()
    running_loss = running_kl = running_ce = 0.0
    log_n = 0
    eval_history = []

    for step in range(1, args.steps + 1):
        if step == args.freeze_audio_steps + 1:
            for p in audio_params:
                p.requires_grad_(True)
            print(f"[Train] Step {step}: Unfroze 18L audio_tower (0.25x LR)", flush=True)

        if step == args.qat_start_step + 1:
            set_qat_enabled(qat_modules, True)
            print(f"[Train] Step {step}: Entered Phase 2 exact Group-64 Affine STE QAT (a4e8d4)!", flush=True)

        student.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = step_kl = step_ce = 0.0

        for _ in range(args.grad_accum):
            batch = [filtered_train[rng.randrange(len(filtered_train))] for _ in range(args.batch_size)]
            texts = [build_prompt_text(processor, "", response=b["target_raw"]) for b in batch]
            wavs = [b["audio"] for b in batch]

            inputs = processor(text=texts, audio=wavs, return_tensors="pt", padding=True)
            orig_ids = inputs["input_ids"].to(device)
            attn_mask = inputs["attention_mask"].to(device)
            in_feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
            feat_mask = inputs["feature_attention_mask"].to(device)

            # Locate `<asr_text>` boundary per row so loss applies ONLY to assistant response tokens.
            bsz, seqlen = orig_ids.shape
            resp_mask = torch.zeros((bsz, seqlen), dtype=torch.bool, device=device)
            for bi in range(bsz):
                row_ids = orig_ids[bi]
                # Find `<|im_start|>assistant\n` or `<asr_text>` start; supervise language header + body + <|im_end|>.
                im_starts = (row_ids == 151644).nonzero(as_tuple=True)[0]
                if len(im_starts) >= 3:
                    # Supervise right after `<|im_start|>assistant\n` (3 tokens: im_start, assistant, \n).
                    start_pos = int(im_starts[2].item()) + 3
                    valid_end = int(attn_mask[bi].sum().item())
                    if start_pos < valid_end:
                        resp_mask[bi, start_pos:valid_end] = True
                else:
                    tag_pos = (row_ids == asr_tag_orig).nonzero(as_tuple=True)[0]
                    if len(tag_pos) > 0:
                        start_pos = int(tag_pos[0].item())
                        valid_end = int(attn_mask[bi].sum().item())
                        resp_mask[bi, start_pos:valid_end] = True

            # Shift masks for next-token prediction (`logits[:, :-1]` predicts `ids[:, 1:]`).
            shift_mask = resp_mask[:, 1:]
            if shift_mask.sum().item() == 0:
                continue

            student_ids = old_to_new_gpu[orig_ids]
            student_targets = student_ids[:, 1:][shift_mask]

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_out = teacher.thinker(
                    input_ids=orig_ids,
                    attention_mask=attn_mask,
                    input_features=in_feats,
                    feature_attention_mask=feat_mask,
                    use_cache=False,
                )
                t_logits_sel = t_out.logits[:, :-1, :][shift_mask][:, keep_ids_gpu].float()
                t_probs = F.softmax(t_logits_sel / args.kl_temp, dim=-1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = student.thinker(
                    input_ids=student_ids,
                    attention_mask=attn_mask,
                    input_features=in_feats,
                    feature_attention_mask=feat_mask,
                    use_cache=False,
                )
                s_logits_sel = s_out.logits[:, :-1, :][shift_mask].float()
                loss_ce = F.cross_entropy(s_logits_sel, student_targets)
                loss_kl = F.kl_div(
                    F.log_softmax(s_logits_sel / args.kl_temp, dim=-1),
                    t_probs,
                    reduction="batchmean",
                ) * (args.kl_temp ** 2)
                loss = ((1.0 - args.kl_alpha) * loss_ce + args.kl_alpha * loss_kl) / args.grad_accum

            loss.backward()
            step_loss += loss.item()
            step_kl += loss_kl.item() / args.grad_accum
            step_ce += loss_ce.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        running_loss += step_loss
        running_kl += step_kl
        running_ce += step_ce
        log_n += 1

        if step % 50 == 0 or step == 1:
            elapsed = time.perf_counter() - t_train_start
            lr_now = optimizer.param_groups[0]["lr"]
            phase = "QAT" if step > args.qat_start_step else ("FRZ" if step <= args.freeze_audio_steps else "BF16")
            print(
                f"[Step {step:4d}/{args.steps} | {phase:4s}] loss={running_loss/log_n:.4f} "
                f"kl={running_kl/log_n:.4f} ce={running_ce/log_n:.4f} lr={lr_now:.2e} ({elapsed:.0f}s)",
                flush=True,
            )
            running_loss = running_kl = running_ce = 0.0
            log_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            # Evaluate BOTH BF16 and simulated-QAT (`a4e8d4` with pre-materialized weights) on
            # held-out FLEURS + Chime WAVs!
            prev_qat = step > args.qat_start_step
            clear_qat_eval_cache(qat_modules)
            set_qat_enabled(qat_modules, False)
            bf16_raw = greedy_transcribe_batch(
                student, processor, eval_audios, [""] * len(eval_audios),
                id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos,
                max_new_tokens=96,
            )
            bf16_cer = compute_cer([extract_asr_body(r) for r in bf16_raw], eval_refs)

            freeze_qat_eval_cache(qat_modules)
            qat_raw = greedy_transcribe_batch(
                student, processor, eval_audios, [""] * len(eval_audios),
                id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos,
                max_new_tokens=96,
            )
            qat_cer = compute_cer([extract_asr_body(r) for r in qat_raw], eval_refs)

            chime_raw = greedy_transcribe_batch(
                student, processor, [w for _, w, _ in chime_wavs], [p for _, _, p in chime_wavs],
                id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos,
                max_new_tokens=128,
            )
            clear_qat_eval_cache(qat_modules)
            set_qat_enabled(qat_modules, prev_qat)

            print(
                f"=== [Eval Step {step}] FLEURS CER: BF16={bf16_cer*100:.2f}% | "
                f"Sim-a4e8d4={qat_cer*100:.2f}% (Ref: 0.6B-28L={b06_cer*100:.2f}%, 1.7B={t_cer*100:.2f}%) ===",
                flush=True,
            )
            for (fn, _, _), r in zip(chime_wavs, chime_raw):
                print(f"  [BI-12L a4e8d4] {fn:12s}: {extract_asr_body(r)}", flush=True)

            eval_history.append({
                "step": step,
                "bf16_cer": round(bf16_cer * 100, 3),
                "qat_cer": round(qat_cer * 100, 3),
                "baseline_06b_cer": round(b06_cer * 100, 3),
                "teacher_17b_cer": round(t_cer * 100, 3),
            })

            if qat_cer < best_cer or step == args.steps:
                if qat_cer < best_cer:
                    best_cer = qat_cer
                    export_student_safetensors(
                        student, args.work_dir / "out_bi12l_best", selected_layers, vocab_map, src_cfg
                    )
                if step == args.steps:
                    export_student_safetensors(
                        student, args.work_dir / "out_bi12l_final", selected_layers, vocab_map, src_cfg
                    )

            (args.work_dir / "eval_summary.json").write_text(
                json.dumps(
                    {
                        "selected_layers": selected_layers,
                        "vocab_size": new_vocab,
                        "best_qat_cer_pct": round(best_cer * 100, 3),
                        "baseline_06b_cer_pct": round(b06_cer * 100, 3),
                        "teacher_17b_cer_pct": round(t_cer * 100, 3),
                        "history": eval_history,
                    },
                    indent=2,
                    ensure_ascii=False,
                ) + "\n",
                encoding="utf-8",
            )

    print(f"TRAINING_COMPLETE best_qat_cer={best_cer*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
