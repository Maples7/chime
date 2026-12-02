#!/usr/bin/env python3
"""
Chime v0.31 Direction B — Frozen Golden `Pro 1.7B S2.2` + `Rank-24` Pure Pass-1 Acoustic LoRA:

Keeps Golden `Pro 1.7B S2.2` 100% BIT-FROZEN (with `a4e6d3-g64` STE QAT ALWAYS ON) and trains
a compact `~18 MB` `Rank-24` (`alpha=24.0`, `scale=1.0`) pure acoustic Pass-1 LoRA overlay
compatible natively with `crates/voice/src/model.rs::load_lora_overlays`:
  - Audio Encoder top 8 layers: `audio_tower.layers.{16..23}.self_attn.{q_proj,k_proj,v_proj,out_proj}`
  - Decoder attention:          `model.layers.{0..27}.self_attn.{q_proj,v_proj,o_proj}`

Objective:
  1. Pure Pass-1 acoustic ASR (NO Pass-2 editing prompts) over `ASCEND` (code-switching) +
     `FLEURS + AISHELL + LibriSpeech` (bilingual punctuated speech).
  2. On-the-fly realistic acoustic augmentation on 65% of training clips:
     - Speed perturbation (`0.90x – 1.12x`),
     - Additive pink / fan / room noise (`SNR 8 – 25 dB`) + subtle click transients,
     - Microphone gain jitter (`-10 dB` to `+6 dB`) + leading/trailing silence jitter.
  3. **Noisy-Student / Clean-Speech KL Anchor (`0.35 * TopK-KL(LoRA || Frozen Pro S2.2 clean)`)**:
     Toggles LoRA OFF (`set_lora_enabled(False)`) on the SAME single model to obtain exact
     Frozen Pro S2.2 logits on the clean waveform — zero extra VRAM, zero clean-speech drift!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import time
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=HF_REPO,
        repo_type="model",
    )
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path}", flush=True)


class LoraAdapterLinear(nn.Module):
    """Wraps a FROZEN (possibly QAT-wrapped) linear layer with a toggleable `Rank-R` LoRA overlay."""

    def __init__(self, base: nn.Module, rank: int = 24, alpha: float = 24.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        w = getattr(base, "weight", None)
        if w is None and hasattr(base, "linear"):
            w = base.linear.weight
        assert w is not None and w.ndim == 2, f"Cannot infer Linear shape from {type(base)}"
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / float(rank)
        self.enabled = True
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, device=w.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=w.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        dx = F.linear(self.drop(x), self.lora_A.to(x.dtype))
        delta = F.linear(dx, self.lora_B.to(x.dtype))
        return out + delta * self.scale


def attach_pass1_acoustic_loras(
    thinker: nn.Module, rank: int = 24, alpha: float = 24.0, dropout: float = 0.05
) -> Dict[str, LoraAdapterLinear]:
    """Attaches LoRAs to top-8 audio layers + decoder q/v/o projections matching `crates/voice/src/model.rs`."""
    attached: Dict[str, LoraAdapterLinear] = {}

    # 1. Audio Encoder top 8 layers (`audio_tower.layers.{16..23}.self_attn.{q,k,v,out}_proj`)
    audio_layers = thinker.audio_tower.layers
    n_aud = len(audio_layers)
    start_aud = max(0, n_aud - 8)
    for i in range(start_aud, n_aud):
        attn = audio_layers[i].self_attn
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            if hasattr(attn, name):
                wrapped = LoraAdapterLinear(getattr(attn, name), rank=rank, alpha=alpha, dropout=dropout)
                setattr(attn, name, wrapped)
                attached[f"audio_tower.layers.{i}.self_attn.{name}"] = wrapped

    # 2. Decoder attention (`model.layers.{0..27}.self_attn.{q,v,o}_proj`)
    dec_layers = thinker.model.layers
    for i in range(len(dec_layers)):
        attn = dec_layers[i].self_attn
        for name in ("q_proj", "v_proj", "o_proj"):
            if hasattr(attn, name):
                wrapped = LoraAdapterLinear(getattr(attn, name), rank=rank, alpha=alpha, dropout=dropout)
                setattr(attn, name, wrapped)
                attached[f"model.layers.{i}.self_attn.{name}"] = wrapped

    return attached


def set_lora_enabled(loras: Dict[str, LoraAdapterLinear], on: bool) -> None:
    for m in loras.values():
        m.enabled = on


def export_lora_safetensors(
    loras: Dict[str, LoraAdapterLinear], out_path: pathlib.Path, rank: int, alpha: float
) -> None:
    """Exports exact `crates/voice/src/model.rs::parse_lora_tensor_key` FP16 tensors + JSON sidecar."""
    sd: Dict[str, torch.Tensor] = {}
    for prefix, mod in loras.items():
        a = mod.lora_A.detach().to(torch.float16).cpu().contiguous()
        b = mod.lora_B.detach().to(torch.float16).cpu().contiguous()
        assert torch.isfinite(a.float()).all().item() and torch.isfinite(b.float()).all().item(), f"NaN in {prefix}"
        sd[f"{prefix}.lora_A.weight"] = a
        sd[f"{prefix}.lora_B.weight"] = b
    save_file(sd, str(out_path))
    cfg = {
        "rank": rank,
        "alpha": alpha,
        "scale": alpha / float(rank),
        "target_modules": sorted(loras.keys()),
    }
    out_path.with_suffix(".json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def generate_pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Fast 1/f-like room/fan noise via FFT spectral shaping (zero extra deps)."""
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / 16000.0).astype(np.float32)
    # Emphasize low-mid room/HVAC frequencies (60 Hz – 2 kHz)
    shaping = 1.0 / np.sqrt(np.maximum(freqs, 40.0))
    shaped = np.fft.irfft(spec * shaping, n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(shaped * shaped) + 1e-12))
    return shaped / rms


def augment_waveform(
    wav: np.ndarray, rng: np.random.Generator, force_eval_noisy: bool = False
) -> np.ndarray:
    """Applies realistic microphone/room/speed perturbations to 16 kHz mono float32 PCM."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < 1600:
        return x

    # 1. Speed perturbation (0.90x – 1.12x)
    if force_eval_noisy:
        speed = 1.08 if (int(x.size) % 2 == 0) else 0.92
    elif rng.random() < 0.70:
        speed = float(rng.uniform(0.90, 1.12))
    else:
        speed = 1.0
    if abs(speed - 1.0) > 1e-3:
        new_len = max(1600, int(round(x.size / speed)))
        t_old = np.linspace(0.0, 1.0, x.size, dtype=np.float32)
        t_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        x = np.interp(t_new, t_old, x).astype(np.float32)

    # 2. Additive pink/fan + white noise (SNR 8–25 dB; fixed 12 dB for eval)
    if force_eval_noisy or rng.random() < 0.80:
        sig_rms = float(np.sqrt(np.mean(x * x) + 1e-10))
        snr_db = 12.0 if force_eval_noisy else float(rng.uniform(8.0, 25.0))
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        pink = generate_pink_noise(x.size, rng)
        white = rng.standard_normal(x.size).astype(np.float32)
        mix = 0.78 * pink + 0.22 * white
        mix = mix / float(np.sqrt(np.mean(mix * mix) + 1e-12))
        x = x + mix * noise_rms

    # 3. Subtle transient click (keyboard/desk tap) on 20% of training clips
    if (not force_eval_noisy) and rng.random() < 0.20 and x.size > 4000:
        pos = int(rng.integers(800, x.size - 800))
        click_len = int(rng.integers(40, 140))
        env = np.exp(-np.linspace(0.0, 6.0, click_len, dtype=np.float32))
        click = rng.standard_normal(click_len).astype(np.float32) * env * float(rng.uniform(0.02, 0.08))
        x[pos : pos + click_len] += click

    # 4. Random mic gain jitter (-10 dB to +6 dB)
    if not force_eval_noisy and rng.random() < 0.70:
        gain_db = float(rng.uniform(-10.0, 6.0))
        x = x * (10.0 ** (gain_db / 20.0))

    # 5. Optional leading/trailing ambient pad (0–320 ms)
    if not force_eval_noisy and rng.random() < 0.35:
        lead = int(rng.integers(0, 3200))
        trail = int(rng.integers(0, 4800))
        pad_l = rng.standard_normal(lead).astype(np.float32) * 0.0015
        pad_r = rng.standard_normal(trail).astype(np.float32) * 0.0015
        x = np.concatenate([pad_l, x, pad_r])

    return np.clip(x, -0.98, 0.98).astype(np.float32)


def topk_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, k: int = 32, temp: float = 1.5) -> torch.Tensor:
    s_f = student_logits.float()
    t_f = teacher_logits.float()
    t_vals, t_idx = torch.topk(t_f, k=min(k, t_f.shape[-1]), dim=-1)
    s_vals = s_f.gather(-1, t_idx)
    return F.kl_div(
        F.log_softmax(s_vals / temp, dim=-1),
        F.softmax(t_vals / temp, dim=-1),
        reduction="batchmean",
    ) * (temp * temp)


def run_local_smoke_test() -> None:
    torch.manual_seed(0)
    base = nn.Linear(64, 32, bias=False)
    lora = LoraAdapterLinear(base, rank=8, alpha=8.0, dropout=0.05)
    x = torch.randn(2, 10, 64)
    lora.enabled = False
    y_base = lora(x)
    lora.enabled = True
    y_init = lora(x)
    assert torch.allclose(y_base, y_init, atol=1e-6), "Zero-init LoRA MUST equal base at step 0!"
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y = lora(x)
        loss = y.float().pow(2).mean() + topk_kl_loss(y, y_base.detach(), k=8, temp=1.5)
    assert torch.isfinite(loss).item()
    loss.backward()
    assert lora.lora_B.grad is not None and lora.base.weight.grad is None

    rng = np.random.default_rng(42)
    wav = np.sin(np.linspace(0, 80, 16000, dtype=np.float32)) * 0.2
    aug = augment_waveform(wav, rng)
    assert np.isfinite(aug).all() and aug.size >= 1600

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "test_lora.safetensors"
        export_lora_safetensors({"model.layers.0.self_attn.q_proj": lora}, p, rank=8, alpha=8.0)
        sd = load_file(str(p))
        assert "model.layers.0.self_attn.q_proj.lora_A.weight" in sd
        assert sd["model.layers.0.self_attn.q_proj.lora_A.weight"].shape == (8, 64)
        assert sd["model.layers.0.self_attn.q_proj.lora_B.weight"].shape == (32, 8)
        assert p.with_suffix(".json").is_file()
    print(f"[V31_PRO_S22_ACOUSTIC_LORA_SMOKE_OK] loss={loss.item():.4f} aug_len={aug.size}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr/out_v31_pro_s22_acoustic_lora"))
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=24.0)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--seed", type=int, default=20261312)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.work_dir))
    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor  # type: ignore[import-not-found]
    from train_asr_bi12l import (  # type: ignore[import-not-found]
        build_prompt_text,
        load_bilingual_corpora,
        set_qat_enabled,
        wrap_module_for_qat,
    )
    from train_asr_punct_cure import restore_missing_punctuation  # type: ignore[import-not-found]
    from train_v28_voice_ascend_and_eagle4b import load_ascend_manifest  # type: ignore[import-not-found]

    golden_ckpt = args.work_dir / "out_pro_17b_s2_2_q3" / "model.safetensors"
    if not golden_ckpt.is_file():
        golden_ckpt = pathlib.Path(
            hf_hub_download(HF_REPO, "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors", local_dir=str(args.work_dir / "hf_cache"))
        )
    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text("utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    new_vocab = int(vocab_map.get("new_vocab_size", len(keep_ids)))
    sp = vocab_map["specials"]
    eos_new = int(sp["<|endoftext|>"])
    audio_pad_new = int(sp["<|audio_pad|>"])

    p17 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = proc.tokenizer
    orig_vocab = max(len(tok), max(keep_ids) + 1)
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        if 0 <= oi < orig_vocab:
            old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0

    # 1. Load datasets (strictly held-out val = 24 ASCEND + 48 FLEURS)
    ascend_raw = load_ascend_manifest(args.work_dir / "wave14_combined_audio_manifest.jsonl")
    base_train, heldout_fleurs = load_bilingual_corpora()
    punct_cache = args.work_dir / "punct_cure_cache.json"
    if punct_cache.is_file():
        restore_missing_punctuation(base_train, punct_cache, batch_size=64)
        restore_missing_punctuation(heldout_fleurs, punct_cache, batch_size=64)

    def keep_valid(items: List[dict]) -> List[dict]:
        out = []
        for it in items:
            if "target_raw" not in it:
                it["target_raw"] = f"language {it.get('lang', 'Chinese')}<asr_text>{str(it['raw_text']).strip()}"
            tids = tok.encode(it["target_raw"], add_special_tokens=False)
            if tids and all(t < orig_vocab and bool(valid_vocab_mask_cpu[t]) for t in tids):
                out.append(it)
        return out

    general_pool = keep_valid(base_train)
    ascend_pool = keep_valid(ascend_raw)
    fleurs_val = keep_valid(heldout_fleurs)
    val_spoken = ascend_pool[:24] + fleurs_val[:48]
    ascend_train = ascend_pool[24:]
    general_train = general_pool[:7500]
    assert len(val_spoken) >= 60 and len(ascend_train) >= 400 and len(general_train) >= 2000

    # Pre-build deterministic noisy evaluation waveforms once (fair A/B across all steps!)
    eval_rng = np.random.default_rng(20269999)
    val_noisy_wavs = [augment_waveform(it["audio"], eval_rng, force_eval_noisy=True) for it in val_spoken]
    print(
        f"[Data Gate] ascend_train={len(ascend_train)} general_train={len(general_train)} "
        f"strictly_heldout_val={len(val_spoken)} (24 ASCEND + 48 FLEURS)",
        flush=True,
    )

    # 2. Load 100% BIT-FROZEN Golden Pro S2.2 + `a4e6d3-g64` STE QAT ALWAYS ON
    model = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    ew = model.thinker.model.embed_tokens.weight.detach().index_select(0, keep_ids_gpu).clone()
    ne = nn.Embedding(new_vocab, ew.shape[1], device=device, dtype=torch.bfloat16)
    ne.weight = nn.Parameter(ew)
    model.thinker.model.embed_tokens = ne
    model.thinker.lm_head = nn.Linear(ew.shape[1], new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    model.thinker.lm_head.weight = model.thinker.model.embed_tokens.weight
    model.thinker.config.text_config.vocab_size = new_vocab
    model.thinker.config.audio_token_id = audio_pad_new
    model.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    model.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    sd = load_file(str(golden_ckpt), device=str(device))
    clean_sd = {k: v.to(dtype=torch.bfloat16) for k, v in sd.items() if not k.startswith("lm_head.")}
    miss, unexp = model.thinker.load_state_dict(clean_sd, strict=False)
    assert not unexp and len(miss) <= 2, f"Unexpected load mismatch: miss={miss} unexp={unexp}"
    for p in model.parameters():
        p.requires_grad_(False)

    # Enable exact production `a4e6d3-g64` STE QAT on frozen base BEFORE wrapping with LoRA!
    qm = wrap_module_for_qat(model.thinker, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(qm, True)
    for p in model.parameters():
        p.requires_grad_(False)

    loras = attach_pass1_acoustic_loras(model.thinker, rank=args.rank, alpha=args.alpha, dropout=0.05)
    trainable = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    n_train = sum(p.numel() for p in trainable)
    print(
        f"[LoRA Attached] modules={len(loras)} rank={args.rank} alpha={args.alpha} "
        f"trainable_params={n_train/1e6:.2f}M ({n_train*2/1e6:.1f} MB FP16)",
        flush=True,
    )

    def encode_batch(sub: List[dict], wavs: List[np.ndarray]):
        texts = [build_prompt_text(proc, "", response=it["target_raw"]) for it in sub]
        bi = proc(text=texts, audio=wavs, return_tensors="pt", padding=True)
        oids = bi["input_ids"].to(device)
        am = bi["attention_mask"].to(device)
        mapped = old_to_new_gpu[oids.clamp(0, orig_vocab - 1)]
        s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))
        feats = bi["input_features"].to(device=device, dtype=torch.bfloat16)
        fam = bi["feature_attention_mask"].to(device)
        labels = torch.full_like(s_ids, -100)
        for ri in range(oids.shape[0]):
            im_s = (oids[ri] == 151644).nonzero(as_tuple=True)[0]
            if len(im_s) < 3:
                continue
            cut = int(im_s[2].item()) + 2
            end = int(am[ri].sum().item())
            if end > cut:
                labels[ri, cut:end] = s_ids[ri, cut:end]
        return s_ids, am, feats, fam, labels

    @torch.no_grad()
    def eval_split(use_noisy: bool, lora_on: bool) -> Tuple[float, float]:
        model.eval()
        set_lora_enabled(loras, lora_on)
        nll_sum = 0.0
        tok_ok = tok_tot = 0
        for st in range(0, len(val_spoken), 4):
            sub = val_spoken[st : st + 4]
            wavs = val_noisy_wavs[st : st + 4] if use_noisy else [it["audio"] for it in sub]
            s_ids, am, feats, fam, labels = encode_batch(sub, wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.thinker(
                    input_ids=s_ids, attention_mask=am, input_features=feats, feature_attention_mask=fam, use_cache=False
                )
            shift_lg = out.logits[:, :-1, :].float()
            shift_lb = labels[:, 1:]
            mask = shift_lb != -100
            if mask.any():
                nll_sum += F.cross_entropy(shift_lg[mask], shift_lb[mask], reduction="sum").item()
                tok_ok += int((shift_lg[mask].argmax(-1) == shift_lb[mask]).sum().item())
                tok_tot += int(mask.sum().item())
        return nll_sum / max(1, tok_tot), 100.0 * tok_ok / max(1, tok_tot)

    # Step-0 Frozen Pro S2.2 baseline (BOTH clean and noisy!)
    base_clean_nll, base_clean_acc = eval_split(use_noisy=False, lora_on=False)
    base_noisy_nll, base_noisy_acc = eval_split(use_noisy=True, lora_on=False)
    print(
        f"[Step 0 Frozen Pro S2.2 QAT] CLEAN: nll={base_clean_nll:.4f} acc={base_clean_acc:.2f}% | "
        f"NOISY(12dB+speed): nll={base_noisy_nll:.4f} acc={base_noisy_acc:.2f}%",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    warmup = min(100, args.steps // 10)
    best_score = -1e9
    best_step = 0
    best_metrics = {}
    out_lora_path = args.out_dir / f"pass1_acoustic_r{args.rank}_v1.safetensors"

    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr_mult = step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * lr_mult
        opt.zero_grad(set_to_none=True)

        step_ce = step_kl = 0.0
        for _ in range(args.grad_accum):
            sub = []
            for _b in range(args.batch_size):
                if rng.random() < 0.38:
                    sub.append(ascend_train[rng.randrange(len(ascend_train))])
                else:
                    sub.append(general_train[rng.randrange(len(general_train))])

            clean_wavs = [it["audio"] for it in sub]
            aug_wavs = [
                augment_waveform(w, np_rng, force_eval_noisy=False) if rng.random() < 0.65 else w
                for w in clean_wavs
            ]

            # A) Teacher pass on CLEAN waveform with LoRA OFF (exact Frozen Pro S2.2 anchor!)
            with torch.no_grad():
                model.eval()
                set_lora_enabled(loras, False)
                s_ids_c, am_c, feats_c, fam_c, labels_c = encode_batch(sub, clean_wavs)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    t_out = model.thinker(
                        input_ids=s_ids_c,
                        attention_mask=am_c,
                        input_features=feats_c,
                        feature_attention_mask=fam_c,
                        use_cache=False,
                    )
                t_mask = labels_c[:, 1:] != -100
                t_logits_flat = t_out.logits[:, :-1, :][t_mask].detach()

            # B) Student pass on AUGMENTED/CLEAN waveform with LoRA ON
            model.train()
            set_lora_enabled(loras, True)
            s_ids_a, am_a, feats_a, fam_a, labels_a = encode_batch(sub, aug_wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = model.thinker(
                    input_ids=s_ids_a,
                    attention_mask=am_a,
                    input_features=feats_a,
                    feature_attention_mask=fam_a,
                    use_cache=False,
                )
            s_mask = labels_a[:, 1:] != -100
            s_logits_flat = s_out.logits[:, :-1, :][s_mask]
            s_labels_flat = labels_a[:, 1:][s_mask]

            l_ce = F.cross_entropy(s_logits_flat.float(), s_labels_flat)
            # Token-aligned KL anchor (identical transcript token counts even after audio speed jitter!)
            if s_logits_flat.shape[0] == t_logits_flat.shape[0] and s_logits_flat.shape[0] > 0:
                l_kl = topk_kl_loss(s_logits_flat, t_logits_flat, k=32, temp=1.5)
            else:
                l_kl = torch.zeros((), device=device)

            loss = (0.65 * l_ce + 0.35 * l_kl) / float(args.grad_accum)
            assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
            loss.backward()
            step_ce += l_ce.item() / float(args.grad_accum)
            step_kl += l_kl.item() / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step % 100 == 0 or step == 50:
            print(
                f"[Step {step:4d}/{args.steps}] ce={step_ce:.4f} kl={step_kl:.4f} "
                f"lr={opt.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

        if step % 200 == 0 or step == args.steps:
            c_nll, c_acc = eval_split(use_noisy=False, lora_on=True)
            n_nll, n_acc = eval_split(use_noisy=True, lora_on=True)
            dc_nll = c_nll - base_clean_nll
            dn_nll = n_nll - base_noisy_nll
            # Composite score rewards BOTH noisy gain and clean improvement, penalizing clean drift!
            score = -dn_nll - 1.5 * max(0.0, dc_nll) - 0.5 * dc_nll
            print(
                f"[EVAL {step:4d}/{args.steps}] CLEAN: nll={c_nll:.4f} ({dc_nll:+.4f}) acc={c_acc:.2f}% | "
                f"NOISY: nll={n_nll:.4f} ({dn_nll:+.4f}) acc={n_acc:.2f}% | score={score:+.4f} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            if dc_nll <= 0.020 and score > best_score:
                best_score = score
                best_step = step
                best_metrics = {
                    "step": step,
                    "base_clean_nll": round(base_clean_nll, 4),
                    "base_clean_acc": round(base_clean_acc, 2),
                    "base_noisy_nll": round(base_noisy_nll, 4),
                    "base_noisy_acc": round(base_noisy_acc, 2),
                    "lora_clean_nll": round(c_nll, 4),
                    "lora_clean_acc": round(c_acc, 2),
                    "lora_noisy_nll": round(n_nll, 4),
                    "lora_noisy_acc": round(n_acc, 2),
                }
                export_lora_safetensors(loras, out_lora_path, rank=args.rank, alpha=args.alpha)
                print(f"  -> Saved new best Pass-1 Acoustic LoRA (step={step}, score={score:+.4f})", flush=True)

    if not out_lora_path.is_file():
        export_lora_safetensors(loras, out_lora_path, rank=args.rank, alpha=args.alpha)

    meta_path = args.out_dir / "metrics.json"
    meta_path.write_text(json.dumps(best_metrics, indent=2) + "\n", encoding="utf-8")

    remote_dir = f"voice/loras/pass1_acoustic_r{args.rank}_v1"
    for fp in (out_lora_path, out_lora_path.with_suffix(".json"), meta_path):
        if fp.is_file():
            hf_push(fp, f"{remote_dir}/{fp.name}")

    print(
        f"V31_PRO_S22_ACOUSTIC_LORA_DONE best_step={best_step} metrics={best_metrics} "
        f"elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
