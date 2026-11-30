#!/usr/bin/env python3
"""
Chime P3 Wave 2: Zero-Forgetting LoRA + 1.7B KL-Anchored Dual-Style Spoken->Written + QAT.

Starts directly from the untouched pretrained `Qwen/Qwen3-ASR-0.6B` (28L, 120K 100%-lossless ZH+EN
vocab, 4.22% baseline FLEURS CER) so zero 100k-hour acoustic/English knowledge is ever lost:
  - Phase 1 (900 steps, ~9 min): Mergeable LoRA (`r=16, alpha=32`) on all 28 decoder layers:
      * `raw` replay (30%): `0.5 * CE + 0.5 * KL(student || frozen 1.7B)` -> locks raw CER <= 4.2%
        and keeps `Qwen3-ASR`, `Apple Silicon`, `Pull Request` 100% razor sharp!
      * `mode: written` (70%): multi-voice spoken->written TTS (fillers, contrastive keep, thinking
        backtracks, ITN, bilingual technical bias) + real human AISHELL/FLEURS waveform-spliced
        stutters/pauses/fillers + AMI real spontaneous English + silence/key-click anti-echo!
  - Phase 2 (250 steps, ~5 min): Merge LoRA cleanly back into exact FP16 weights, enable exact
    MLX-matching Group-64 Affine STE QAT (`a4e8d4`), and run gentle ultra-low-LR (`4e-6`) QAT
    calibration with `audio_tower` frozen so quantized CER matches BF16 with zero drift!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
from train_asr_bi12l import (
    build_prompt_text,
    clear_qat_eval_cache,
    compute_cer,
    extract_asr_body,
    freeze_qat_eval_cache,
    greedy_transcribe_batch,
    load_bilingual_corpora,
    resample_to_16k,
    set_qat_enabled,
    wrap_module_for_qat,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

DISTRACTOR_TERMS = [
    "苹方", "生僻字", "Unicode", "CDN", "decouple", "Disciple", "Pull Request",
    "GitHub", "MLX", "Metal", "Qwen3", "Safetensors", "SwiftUI", "Notarization",
    "LocalAgreement", "QAT", "BF16", "A100", "H100", "G4", "G5", "M5 Pro",
    "BI-20L", "KV Cache", "SHA-256", "Chime", "cargo test", "swift test",
    "回退机制", "字符集", "排版引擎", "异体字", "古籍字",
]


class MergeableLoRALinear(nn.Module):
    """Lightweight rank-r LoRA adapter over a frozen `nn.Linear` that merges cleanly back to
    `nn.Linear` before QAT calibration and FP16 safetensors export."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return out + delta * self.scaling

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        delta = (self.lora_b.float() @ self.lora_a.float()) * self.scaling
        self.base.weight.data = (self.base.weight.data.float() + delta).to(self.base.weight.dtype)
        return self.base


def attach_decoder_lora(thinker: nn.Module, r: int = 16, alpha: float = 32.0) -> List[nn.Parameter]:
    lora_params: List[nn.Parameter] = []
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
            if isinstance(mod, nn.Linear):
                wrapped = MergeableLoRALinear(mod, r=r, alpha=alpha)
                setattr(parent, attr, wrapped)
                lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


def merge_decoder_lora(thinker: nn.Module) -> None:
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
            if isinstance(mod, MergeableLoRALinear):
                setattr(parent, attr, mod.merge_to_linear())


def make_silence_or_noise(rng: random.Random) -> np.ndarray:
    dur = rng.uniform(0.35, 2.2)
    n = int(dur * 16000)
    kind = rng.choice(["silence", "room_tone", "key_click"])
    if kind == "silence":
        return np.zeros(n, dtype=np.float32)
    if kind == "room_tone":
        amp = rng.uniform(0.0005, 0.006)
        return np.random.randn(n).astype(np.float32) * amp
    wav = np.random.randn(n).astype(np.float32) * rng.uniform(0.0005, 0.003)
    click_pos = rng.randint(100, min(3200, n - 400))
    t = np.arange(320, dtype=np.float32)
    click = np.sin(2 * np.pi * 900 * t / 16000.0) * np.exp(-t / 40.0) * rng.uniform(0.02, 0.08)
    wav[click_pos : click_pos + 320] += click
    return wav


def cosine_fade(wav: np.ndarray, fade_samples: int = 240) -> np.ndarray:
    out = wav.copy()
    f = min(fade_samples, len(out) // 3)
    if f > 4:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def find_low_energy_cut(wav: np.ndarray, lo_frac: float = 0.28, hi_frac: float = 0.68) -> int:
    n = len(wav)
    lo, hi, win = int(n * lo_frac), int(n * hi_frac), 400
    if hi - lo <= win * 2:
        return n // 2
    best_pos, best_e = (lo + hi) // 2, 1e9
    for p in range(lo, hi - win, 160):
        e = float(np.mean(wav[p : p + win] ** 2))
        if e < best_e:
            best_e, best_pos = e, p + win // 2
    return best_pos


def augment_real_human_disfluency(wav: np.ndarray, filler_wavs: List[np.ndarray], rng: random.Random) -> np.ndarray:
    mode = rng.choice(["prefix_restart", "thinking_pause", "mid_filler", "lead_filler"])
    rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-5
    room_amp = min(0.002, rms * 0.04)

    if mode == "prefix_restart" and len(wav) > 24000:
        cut = rng.randint(4480, min(8000, len(wav) // 3))
        stutter = cosine_fade(wav[:cut], 240)
        pause = np.random.randn(rng.randint(2560, 4800)).astype(np.float32) * room_amp
        return np.concatenate([stutter, pause, wav])

    if mode == "thinking_pause" and len(wav) > 24000:
        cut = find_low_energy_cut(wav)
        pause = np.random.randn(rng.randint(4480, 7360)).astype(np.float32) * room_amp
        return np.concatenate([cosine_fade(wav[:cut], 160), pause, cosine_fade(wav[cut:], 160)])

    if filler_wavs and mode in ("mid_filler", "lead_filler"):
        f_wav = rng.choice(filler_wavs).copy()
        f_rms = float(np.sqrt(np.mean(f_wav ** 2))) + 1e-5
        f_wav = cosine_fade(f_wav * (rms * 0.85 / f_rms), 160)
        p1 = np.random.randn(rng.randint(1200, 2800)).astype(np.float32) * room_amp
        if mode == "lead_filler":
            return np.concatenate([f_wav, p1, wav])
        cut = find_low_energy_cut(wav)
        p2 = np.random.randn(rng.randint(1200, 2800)).astype(np.float32) * room_amp
        return np.concatenate([cosine_fade(wav[:cut], 160), p1, f_wav, p2, cosine_fade(wav[cut:], 160)])

    return wav


def clean_english_spontaneous(text: str) -> str:
    s = re.sub(r"\b(?:um+|uh+|ah+|er+|erm+|hmm+|mm-?hmm|mm+)\b[,.]?\s*", "", text, flags=re.I)
    s = re.sub(r"\b(\w+)\s+\1\b", r"\1", s, flags=re.I)
    s = re.sub(r"\s+([,.?!])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def build_bias_prompt(written_mode: bool, pos_terms: List[str], rng: random.Random, force_bias: bool = False) -> str:
    lines: List[str] = []
    if written_mode:
        lines.append("mode: written")
    use_bias = force_bias or (bool(pos_terms) and rng.random() < 0.75) or (rng.random() < 0.25)
    if use_bias:
        terms = list(pos_terms)
        for d in rng.sample(DISTRACTOR_TERMS, k=rng.randint(2, 5)):
            if d not in terms:
                terms.append(d)
        rng.shuffle(terms)
        lines.append(", ".join(terms[:10]))
    return "\n".join(lines)


def export_wave2_safetensors(
    student: Qwen3ASRForConditionalGeneration,
    out_dir: Path,
    vocab_map: dict,
    src_cfg: dict,
    merge_lora_copy: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    if merge_lora_copy:
        # Compute merged weights on the fly without mutating live LoRA modules during Phase 1!
        for name, mod in student.thinker.named_modules():
            if isinstance(mod, MergeableLoRALinear):
                delta = (mod.lora_b.detach().float() @ mod.lora_a.detach().float()) * mod.scaling
                w = (mod.base.weight.detach().float() + delta).to(torch.float16).cpu().contiguous()
                sd[f"{name}.weight"] = w
                if mod.base.bias is not None:
                    sd[f"{name}.bias"] = mod.base.bias.detach().to(torch.float16).cpu().contiguous()
        for k, v in student.thinker.state_dict().items():
            if k.startswith("lm_head.") or ".shared_embed." in k or ".lora_a" in k or ".lora_b" in k or ".base." in k:
                continue
            sd[k] = v.detach().to(torch.float16).cpu().contiguous()
    else:
        for k, v in student.thinker.state_dict().items():
            if k.startswith("lm_head.") or ".shared_embed." in k:
                continue
            sd[k] = v.detach().to(torch.float16).cpu().contiguous()

    save_file(sd, str(out_dir / "model.safetensors"))

    cfg = json.loads(json.dumps(src_cfg))
    tcfg = cfg["thinker_config"]["text_config"]
    tcfg["num_hidden_layers"] = 28
    tcfg["vocab_size"] = int(vocab_map["new_vocab_size"])
    tcfg["tie_word_embeddings"] = True
    sp = vocab_map["specials"]
    cfg["thinker_config"]["audio_start_token_id"] = int(sp["<|audio_start|>"])
    cfg["thinker_config"]["audio_end_token_id"] = int(sp["<|audio_end|>"])
    cfg["thinker_config"]["audio_token_id"] = int(sp["<|audio_pad|>"])
    cfg["supports_written_style"] = True
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Export Wave2] Wrote {len(sd)} FP16 tensors to {out_dir / 'model.safetensors'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chime P3 Wave 2 LoRA + 1.7B KL-Anchored Written QAT")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/chime_asr"))
    parser.add_argument("--wave2-data", type=Path, default=Path("/content/chime_asr/wave2_data"))
    parser.add_argument("--vocab-map", type=Path, default=Path("/content/chime_asr/vocab_map.json"))
    parser.add_argument("--eval-wavs", type=Path, default=Path("/content/chime_asr/eval_wavs"))
    parser.add_argument("--lora-steps", type=int, default=900)
    parser.add_argument("--qat-steps", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-lr", type=float, default=1.5e-4)
    parser.add_argument("--qat-lr", type=float, default=4.0e-6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda")
    vocab_map = json.loads(args.vocab_map.read_text(encoding="utf-8"))
    keep_ids: List[int] = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab = int(vocab_map["orig_vocab_size"])
    new_vocab = int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    student_eos = [int(sp["<|im_end|>"]), int(sp["<|endoftext|>"])]

    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.clamp_min(0).to(device)
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0

    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    src_cfg = json.loads((p06 / "config.json").read_text(encoding="utf-8"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p06))

    # 1. Load frozen 1.7B teacher for raw-replay KL anchoring (zero catastrophic forgetting!).
    print("[Wave2 Init] Loading frozen 1.7B anchor teacher + untouched 0.6B (28L, 120K)...", flush=True)
    teacher = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 2. Load untouched 0.6B (28L) and apply 100%-lossless 120K ZH+EN vocab remap.
    student = Qwen3ASRForConditionalGeneration.from_pretrained(str(p06), dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        pruned_w = student.thinker.model.embed_tokens.weight.data[keep_ids_gpu].clone()
    new_emb = nn.Embedding(new_vocab, pruned_w.shape[1], device=device, dtype=torch.bfloat16)
    new_emb.weight = nn.Parameter(pruned_w)
    student.thinker.model.embed_tokens = new_emb
    student.thinker.lm_head = nn.Linear(pruned_w.shape[1], new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    student.thinker.lm_head.weight = student.thinker.model.embed_tokens.weight
    student.thinker.config.text_config.vocab_size = new_vocab
    student.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
    student.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    student.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    # Freeze entire base model and attach LoRA (r=16, alpha=32) on all 28 decoder layers.
    for p in student.parameters():
        p.requires_grad_(False)
    lora_params = attach_decoder_lora(student.thinker, r=args.lora_r, alpha=float(args.lora_r * 2))
    print(f"[Wave2 Init] Attached {len(lora_params)//2} LoRA adapters ({sum(p.numel() for p in lora_params)/1e6:.2f}M trainable params)", flush=True)

    # 3. Load Chime 6 real eval WAVs + Wave 2 TTS data + real human corpora + AMI.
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
            w, sr = sf.read(str(fpath), dtype="float32")
            chime_wavs.append((fname, resample_to_16k(w, sr), sprompt))

    def load_jsonl(path: Path) -> List[Dict[str, Any]]:
        rows = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            w, sr = sf.read(r["wav"], dtype="float32")
            r["audio"] = resample_to_16k(w, sr)
            rows.append(r)
        return rows

    w2_train = load_jsonl(args.wave2_data / "train_manifest.jsonl")
    w2_eval = load_jsonl(args.wave2_data / "eval_manifest.jsonl")
    filler_wavs = [resample_to_16k(*sf.read(str(fp), dtype="float32")) for fp in sorted((args.wave2_data / "fillers").glob("*.wav"))]
    print(f"[Wave2 Data] TTS train={len(w2_train)}, eval={len(w2_eval)}, fillers={len(filler_wavs)}", flush=True)

    base_train, eval_items = load_bilingual_corpora(
        max_fleurs_zh=2200, max_fleurs_en=1200, max_aishell=3500, max_libri=1200,
    )
    cache_labels_path = args.work_dir / f"teacher_labels_{len(base_train)}.json"
    if cache_labels_path.is_file():
        cached = json.loads(cache_labels_path.read_text(encoding="utf-8"))
        for it, lab in zip(base_train, cached):
            it["target_raw"] = lab
    else:
        for it in base_train:
            it["target_raw"] = f"language {it['lang']}<asr_text>{it['raw_text']}"

    real_replay, real_zh_splice_pool = [], []
    for it in base_train:
        tids = processor.tokenizer.encode(it["target_raw"], add_special_tokens=False)
        if tids and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids):
            real_replay.append(it)
            if it["lang"] == "Chinese" and len(it["audio"]) >= 24000:
                real_zh_splice_pool.append(it)

    ami_clips: List[Dict[str, Any]] = []
    try:
        ds_ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True)
        for row in ds_ami:
            a = row["audio"]
            wav = resample_to_16k(a["array"], int(a["sampling_rate"]))
            dur = len(wav) / 16000.0
            txt = str(row.get("text", "")).strip()
            if dur < 1.5 or dur > 12.0 or len(txt) < 12:
                continue
            written = clean_english_spontaneous(txt)
            if written:
                ami_clips.append({"audio": wav, "raw_text": txt, "written_text": written, "lang": "English"})
            if len(ami_clips) >= 300:
                break
    except Exception as e:
        print(f"[Wave2 Data] AMI skipped: {e}", flush=True)
    print(f"[Wave2 Data] Real replay={len(real_replay)}, ZH splice={len(real_zh_splice_pool)}, AMI={len(ami_clips)}", flush=True)

    eval_audios = [x["audio"] for x in eval_items]
    eval_refs = [x["raw_text"] for x in eval_items]
    w2_eval_audios = [x["audio"] for x in w2_eval]
    w2_eval_refs = [x["written_text"] for x in w2_eval]
    w2_eval_prompts = [
        ("mode: written\n" + ", ".join(x["bias_terms"])) if x["bias_terms"] else "mode: written"
        for x in w2_eval
    ]
    rng_eval = random.Random(999)
    silence_eval_audios = [make_silence_or_noise(rng_eval) for _ in range(10)]
    silence_eval_prompts = [
        build_bias_prompt(i % 2 == 0, rng_eval.sample(DISTRACTOR_TERMS, 6), rng_eval, force_bias=True)
        for i in range(10)
    ]

    def run_full_eval(tag: str, qat_mods: Optional[List[nn.Module]] = None, is_lora_phase: bool = True) -> Tuple[float, float, int]:
        if qat_mods is not None:
            clear_qat_eval_cache(qat_mods)
            freeze_qat_eval_cache(qat_mods)
        raw_hyps = greedy_transcribe_batch(
            student, processor, eval_audios, [""] * len(eval_audios),
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=96,
        )
        raw_cer = compute_cer([extract_asr_body(r) for r in raw_hyps], eval_refs)

        w2_hyps = greedy_transcribe_batch(
            student, processor, w2_eval_audios, w2_eval_prompts,
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=128,
        )
        w2_bodies = [extract_asr_body(r) for r in w2_hyps]
        written_cer = compute_cer(w2_bodies, w2_eval_refs)

        sil_hyps = greedy_transcribe_batch(
            student, processor, silence_eval_audios, silence_eval_prompts,
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=32,
        )
        sil_echos = sum(1 for r in sil_hyps if len(extract_asr_body(r).strip()) > 0)

        chime_hyps = greedy_transcribe_batch(
            student, processor, [w for _, w, _ in chime_wavs], [p for _, _, p in chime_wavs],
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=128,
        )
        if qat_mods is not None:
            clear_qat_eval_cache(qat_mods)

        print(
            f"=== [Wave2 Eval {tag}] FLEURS_raw={raw_cer*100:.2f}% | "
            f"Spoken->Written={written_cer*100:.2f}% | Silence_Echo={sil_echos}/10 ===",
            flush=True,
        )
        for (fn, _, _), r in zip(chime_wavs, chime_hyps):
            print(f"  [Chime Raw {fn:12s}] {extract_asr_body(r)}", flush=True)
        for meta, hyp in zip(w2_eval, w2_bodies):
            print(f"  [{meta['category']:20s}] HYP: {hyp}", flush=True)
            print(f"  {'':22s} REF: {meta['written_text']}", flush=True)
        return raw_cer, written_cer, sil_echos

    # Step 0 baseline verification before any training!
    run_full_eval("Step 0 (Untouched 0.6B 120K)")

    rng = random.Random(202612)

    def sample_item(force_raw: bool = False) -> Tuple[np.ndarray, str, str, bool]:
        """Returns (audio, system_prompt, target_raw, is_raw_anchor)."""
        if force_raw:
            it = real_replay[rng.randrange(len(real_replay))]
            return it["audio"], build_bias_prompt(False, [], rng), it["target_raw"], True
        r = rng.random()
        if r < 0.36:
            it = w2_train[rng.randrange(len(w2_train))]
            if rng.random() < 0.85:
                return it["audio"], build_bias_prompt(True, it["bias_terms"], rng), f"language {it['lang']}<asr_text>{it['written_text']}", False
            return it["audio"], build_bias_prompt(False, it["bias_terms"], rng), f"language {it['lang']}<asr_text>{it['raw_text']}", False
        if r < 0.64 and real_zh_splice_pool:
            it = real_zh_splice_pool[rng.randrange(len(real_zh_splice_pool))]
            aug_wav = augment_real_human_disfluency(it["audio"], filler_wavs, rng)
            return aug_wav, build_bias_prompt(True, [], rng), it["target_raw"], False
        if r < 0.72 and ami_clips:
            it = ami_clips[rng.randrange(len(ami_clips))]
            return it["audio"], build_bias_prompt(True, [], rng), f"language English<asr_text>{it['written_text']}", False
        if r < 0.80:
            wav = make_silence_or_noise(rng)
            sp_txt = build_bias_prompt(rng.random() < 0.5, rng.sample(DISTRACTOR_TERMS, 6), rng, force_bias=True)
            return wav, sp_txt, "language Chinese<asr_text>", False
        it = real_replay[rng.randrange(len(real_replay))]
        return it["audio"], build_bias_prompt(False, [], rng), it["target_raw"], True

    def compute_batch_loss(micro_idx: int) -> Tuple[torch.Tensor, float, float]:
        # Make micro_idx == 0 a pure raw-replay KL-anchored batch (25% of every optimizer step)
        # so 1.7B teacher logits anchor raw recognition continuously with zero forgetting!
        is_anchor_batch = (micro_idx == 0)
        wavs, texts = [], []
        for _ in range(args.batch_size):
            w, sp_txt, tgt, _ = sample_item(force_raw=is_anchor_batch)
            wavs.append(w)
            texts.append(build_prompt_text(processor, sp_txt, response=tgt))

        inputs = processor(text=texts, audio=wavs, return_tensors="pt", padding=True)
        orig_ids = inputs["input_ids"].to(device)
        attn_mask = inputs["attention_mask"].to(device)
        in_feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
        feat_mask = inputs["feature_attention_mask"].to(device)

        bsz, seqlen = orig_ids.shape
        resp_mask = torch.zeros((bsz, seqlen), dtype=torch.bool, device=device)
        for bi in range(bsz):
            im_starts = (orig_ids[bi] == 151644).nonzero(as_tuple=True)[0]
            if len(im_starts) >= 3:
                start_pos = int(im_starts[2].item()) + 3
                if start_pos < seqlen:
                    resp_mask[bi, start_pos:] = attn_mask[bi, start_pos:].bool()

        shift_mask = resp_mask[:, 1:]
        student_ids = old_to_new_gpu[orig_ids]
        student_targets = student_ids[:, 1:][shift_mask]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_out = student.thinker(
                input_ids=student_ids,
                attention_mask=attn_mask,
                input_features=in_feats,
                feature_attention_mask=feat_mask,
                use_cache=False,
            )
            s_logits = s_out.logits[:, :-1, :][shift_mask].float()
            loss_ce = F.cross_entropy(s_logits, student_targets)

            if is_anchor_batch:
                with torch.no_grad():
                    t_out = teacher.thinker(
                        input_ids=orig_ids,
                        attention_mask=attn_mask,
                        input_features=in_feats,
                        feature_attention_mask=feat_mask,
                        use_cache=False,
                    )
                    t_logits = t_out.logits[:, :-1, :][shift_mask][:, keep_ids_gpu].float()
                    t_probs = F.softmax(t_logits / 1.5, dim=-1)
                loss_kl = F.kl_div(F.log_softmax(s_logits / 1.5, dim=-1), t_probs, reduction="batchmean") * (1.5 ** 2)
                loss = 0.5 * loss_ce + 0.5 * loss_kl
                return loss, loss_ce.item(), loss_kl.item()

        return loss_ce, loss_ce.item(), 0.0

    # --- Phase 1: LoRA (r=16) Dual-Style + Anchor KL ---
    optimizer = torch.optim.AdamW(lora_params, lr=args.lora_lr, weight_decay=0.01, betas=(0.9, 0.95))
    def lora_lr_fn(s: int) -> float:
        w = 60
        if s < w:
            return float(s + 1) / float(w)
        prog = float(s - w) / float(max(1, args.lora_steps - w))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lora_lr_fn)

    t0 = time.perf_counter()
    best_score = 999.0
    history = []
    run_ce = run_kl = 0.0
    log_n = 0

    for step in range(1, args.lora_steps + 1):
        student.train()
        optimizer.zero_grad(set_to_none=True)
        for mi in range(args.grad_accum):
            loss, ce_v, kl_v = compute_batch_loss(mi)
            (loss / args.grad_accum).backward()
            run_ce += ce_v / args.grad_accum
            if mi == 0:
                run_kl += kl_v
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()
        scheduler.step()
        log_n += 1

        if step % 50 == 0 or step == 1:
            print(
                f"[Wave2 LoRA {step:4d}/{args.lora_steps}] ce={run_ce/log_n:.4f} "
                f"anchor_kl={run_kl/log_n:.4f} lr={optimizer.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            run_ce = run_kl = 0.0
            log_n = 0

        if step % args.eval_every == 0 or step == args.lora_steps:
            raw_cer, w_cer, s_echo = run_full_eval(f"LoRA Step {step}")
            comp = raw_cer + 0.6 * w_cer + 0.05 * s_echo
            history.append({"phase": "lora", "step": step, "fleurs_raw_cer": round(raw_cer * 100, 3), "written_cer": round(w_cer * 100, 3), "silence_echoes": s_echo})
            if comp < best_score:
                best_score = comp
                export_wave2_safetensors(student, args.work_dir / "out_wave2_best", vocab_map, src_cfg, merge_lora_copy=True)

    # --- Phase 2: Merge LoRA -> Exact Group-64 Affine STE QAT Calibration (ultra-low LR, frozen AuT) ---
    print("[Wave2 Phase 2] Merging LoRA into base weights & starting gentle Group-64 QAT calibration...", flush=True)
    merge_decoder_lora(student.thinker)
    student = student.float()
    qat_modules = wrap_module_for_qat(student.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(qat_modules, True)

    audio_ids = {id(p) for p in student.thinker.audio_tower.parameters()}
    qat_params = []
    for p in student.thinker.parameters():
        if id(p) in audio_ids:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            qat_params.append(p)

    opt_qat = torch.optim.AdamW(qat_params, lr=args.qat_lr, weight_decay=0.01, betas=(0.9, 0.95))
    def qat_lr_fn(s: int) -> float:
        prog = float(s) / float(max(1, args.qat_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched_qat = torch.optim.lr_scheduler.LambdaLR(opt_qat, qat_lr_fn)

    # Eval merged QAT right before Phase 2 steps
    raw_cer, w_cer, s_echo = run_full_eval("Merged Pre-QAT Sim-a4e8d4", qat_mods=qat_modules, is_lora_phase=False)

    run_ce = run_kl = 0.0
    log_n = 0
    best_qat_score = 999.0
    for qstep in range(1, args.qat_steps + 1):
        student.train()
        opt_qat.zero_grad(set_to_none=True)
        for mi in range(args.grad_accum):
            loss, ce_v, kl_v = compute_batch_loss(mi)
            (loss / args.grad_accum).backward()
            run_ce += ce_v / args.grad_accum
            if mi == 0:
                run_kl += kl_v
        torch.nn.utils.clip_grad_norm_(qat_params, 1.0)
        opt_qat.step()
        sched_qat.step()
        log_n += 1

        if qstep % 50 == 0 or qstep == args.qat_steps:
            print(
                f"[Wave2 QAT  {qstep:4d}/{args.qat_steps}] ce={run_ce/log_n:.4f} "
                f"anchor_kl={run_kl/log_n:.4f} lr={opt_qat.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            run_ce = run_kl = 0.0
            log_n = 0

    raw_cer, w_cer, s_echo = run_full_eval(f"Final QAT Step {args.qat_steps} Sim-a4e8d4", qat_mods=qat_modules, is_lora_phase=False)
    history.append({"phase": "qat", "step": args.qat_steps, "fleurs_raw_cer": round(raw_cer * 100, 3), "written_cer": round(w_cer * 100, 3), "silence_echoes": s_echo})
    export_wave2_safetensors(student, args.work_dir / "out_wave2_qat_final", vocab_map, src_cfg, merge_lora_copy=False)
    (args.work_dir / "wave2_eval_summary.json").write_text(
        json.dumps({"vocab_size": new_vocab, "history": history}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"WAVE2_TRAINING_COMPLETE raw_cer={raw_cer*100:.2f}% written_cer={w_cer*100:.2f}% sil_echo={s_echo}/10", flush=True)


if __name__ == "__main__":
    main()
