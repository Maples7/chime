#!/usr/bin/env python3
"""Chime v0.24 Voice Robustness + iOS-Micro 0.6B (`a8e6d3-g32`, ~345 MiB after 51.6K shrink).

Clean-Teacher -> Noisy/Fast-Student Knowledge Distillation:
  - Frozen BF16 `Pro 1.7B S2.1` teacher always listens to CLEAN audio, while students receive
    dynamically augmented audio on 45% of clips (pure NumPy/Torch DSP, zero external downloads):
      * +/-15% speed perturbation (fast coarticulated speech like `已合入 main`)
      * Synthetic keyboard-click transient bursts
      * Pink/babble ambient noise (`SNR 8..22 dB`) + light room reverb
  - Stage 1: `Pro 1.7B S2.4` (`a4e6d3-g32`, ~876 MiB) Noise & Fast-Speech Robustness polish.
  - Stage 2: `iOS-Micro 0.6B` (`a8e6d3-g32`, ~345 MiB after 51.6K shrink — 8-bit AuT ears intact
    + 6-bit embed + 3-bit group-32 decoder for iPhone memory budgets!).
  - Evaluates BOTH Clean Gate-P AND Noisy-12dB FLEURS CER after immediately pushing weights to HF!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.optimization import Adafactor

WORK = Path("/content/chime_asr")
HF_REPO = "mlpupil/chime-models"


def augment_speech_np(wav: np.ndarray, rng: random.Random, snr_override: float | None = None) -> np.ndarray:
    """Pure-NumPy zero-dependency acoustic robustness augmentation (speed +/-15%, pink noise, clicks, reverb)."""
    x = np.asarray(wav, dtype=np.float32)
    n = len(x)
    if n < 1600:
        return x

    # 1. Speed perturbation (+/-15%, only during training when snr_override is None)
    if snr_override is None and rng.random() < 0.45:
        rate = rng.uniform(0.87, 1.15)
        new_n = max(1600, int(round(n / rate)))
        idx = np.linspace(0.0, n - 1.0, new_n, dtype=np.float32)
        x = np.interp(idx, np.arange(n, dtype=np.float32), x).astype(np.float32)
        n = len(x)

    # 2. Light single-tap room reverb (15-40 ms delay)
    if snr_override is None and rng.random() < 0.35:
        delay = rng.randint(240, 640)
        decay = rng.uniform(0.12, 0.28)
        if delay < n:
            y = x.copy()
            y[delay:] += decay * x[:-delay]
            x = y

    # 3. Pink / colored ambient noise at controlled SNR
    sig_rms = float(np.sqrt(np.mean(x * x) + 1e-8))
    if snr_override is not None or rng.random() < 0.70:
        snr_db = float(snr_override) if snr_override is not None else rng.uniform(8.0, 22.0)
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        white = np_rng.standard_normal(n).astype(np.float32)
        # 1-pole low-pass approximates pink/cafe rumble cleanly without scipy
        pink = np.empty_like(white)
        acc = 0.0
        for k in range(0, n, 256):
            # Vectorized chunk smoothing
            seg = white[k : k + 256]
            cs = np.cumsum(seg)
            pink[k : k + len(seg)] = 0.7 * seg + 0.3 * (cs / max(1.0, float(len(seg)))) + 0.1 * acc
            acc = float(pink[k + len(seg) - 1])
        noise_rms = float(np.sqrt(np.mean(pink * pink) + 1e-8))
        target_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        x = x + pink * (target_rms / noise_rms)

    # 4. Synthetic mechanical keyboard click transients
    if snr_override is None and rng.random() < 0.40:
        n_clicks = rng.randint(1, 5)
        for _ in range(n_clicks):
            pos = rng.randint(0, max(0, n - 120))
            t = np.arange(80, dtype=np.float32)
            click = np.exp(-t / 12.0) * np.sin(2.0 * math.pi * rng.uniform(1800.0, 4200.0) * t / 16000.0)
            amp = sig_rms * rng.uniform(0.4, 1.4)
            end = min(n, pos + len(click))
            x[pos:end] += (amp * click[: end - pos]).astype(np.float32)

    return np.clip(x, -1.0, 1.0).astype(np.float32, copy=False)


def run_local_smoke_test() -> None:
    """Gate-3 local CPU smoke test exercising DSP augmentation, group_size=32 3-bit QAT, & clean export."""
    import tempfile

    rng = random.Random(42)
    t = np.linspace(0.0, 1.5, 24000, dtype=np.float32)
    clean_wav = 0.25 * np.sin(2.0 * math.pi * 220.0 * t)
    aug_train = augment_speech_np(clean_wav, rng)
    aug_12db = augment_speech_np(clean_wav, rng, snr_override=12.0)
    assert np.isfinite(aug_train).all() and np.isfinite(aug_12db).all()
    assert len(aug_12db) == len(clean_wav)
    assert float(np.abs(aug_12db - clean_wav).mean()) > 1e-3

    # Verify group_size=32 3-bit STE QAT backward + clean export without lm_head.*
    lin = nn.Linear(64, 32, bias=False)
    wg = lin.weight.float().reshape(-1, 32)
    wmin, wmax = wg.amin(dim=-1, keepdim=True), wg.amax(dim=-1, keepdim=True)
    sc = (wmax - wmin).clamp_min(1e-6) / 7.0
    dq = (torch.round((wg - wmin) / sc).clamp(0.0, 7.0) * sc + wmin).reshape(lin.weight.shape)
    wq = lin.weight + (dq - lin.weight).detach()
    loss = F.linear(torch.randn(2, 4, 64), wq).pow(2).mean()
    loss.backward()
    assert lin.weight.grad is not None and torch.isfinite(loss).item()

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.safetensors"
        save_file({"proj.weight": lin.weight.detach().half().contiguous()}, str(p))
        assert "proj.weight" in load_file(str(p))
    print(f"[V24_VOICE_ROBUST_SMOKE_OK] clean={len(clean_wav)} aug={len(aug_train)} loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--pro-steps", type=int, default=260)
    ap.add_argument("--ios-steps", type=int, default=280)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    import soundfile as sf
    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    sys.path.insert(0, str(args.work_dir))
    from train_asr_bi12l import (
        build_prompt_text,
        clear_qat_eval_cache,
        compute_cer,
        freeze_qat_eval_cache,
        load_bilingual_corpora,
        resample_to_16k,
        set_qat_enabled,
        wrap_module_for_qat,
    )
    from train_asr_pro_s23_g32_and_wave17 import BALANCED_POLISH_PAIRS
    from train_asr_punct_cure import (
        STRIP_DELIVER_PUNCT_RE,
        clean_cjk_spaces,
        has_cjk_space_leak,
        has_punctuation,
        restore_missing_punctuation,
    )
    from train_asr_wave2_written import build_bias_prompt, make_silence_or_noise
    from train_asr_wave5_deliver import build_deliver_prompt_text, extract_deliver_action
    from train_asr_wave15_distill import char_error_rate, hf_push, topk_kd_loss

    device = torch.device("cuda")
    t_all = time.perf_counter()

    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text(encoding="utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab = int(vocab_map["orig_vocab_size"])
    new_vocab = int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    im_end_new = int(sp["<|im_end|>"])
    eos_new = int(sp["<|endoftext|>"])
    student_eos = [im_end_new, eos_new]

    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = processor.tokenizer

    def enc(text: str) -> List[int]:
        raw = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in raw if 0 <= i < orig_vocab and int(old_to_new_cpu[i]) >= 0]

    def dec(ids: List[int]) -> str:
        raw = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in (im_end_new, eos_new)]
        return tok.decode(raw, skip_special_tokens=True).strip()

    def load_28l(base_path: Path, dtype: torch.dtype, local_ckpt: Path, hf_fb: str):
        m = Qwen3ASRForConditionalGeneration.from_pretrained(str(base_path), dtype=dtype).to(device)
        with torch.no_grad():
            pw = m.thinker.model.embed_tokens.weight.data[keep_ids_gpu].clone()
        ne = nn.Embedding(new_vocab, pw.shape[1], device=device, dtype=dtype)
        ne.weight = nn.Parameter(pw)
        m.thinker.model.embed_tokens = ne
        m.thinker.lm_head = nn.Linear(pw.shape[1], new_vocab, bias=False, device=device, dtype=dtype)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        m.thinker.config.text_config.vocab_size = new_vocab
        m.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
        m.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
        m.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])
        ckpt = local_ckpt if local_ckpt.is_file() else Path(
            hf_hub_download(HF_REPO, hf_fb, local_dir=str(args.work_dir / "hf_cache"))
        )
        sd = load_file(str(ckpt), device=str(device))
        clean_sd = {k: v.to(dtype=dtype) for k, v in sd.items() if not k.startswith("lm_head.")}
        miss, unexp = m.thinker.load_state_dict(clean_sd, strict=False)
        assert not unexp, f"Unexpected keys in {ckpt}: {unexp[:8]}"
        assert all(k == "lm_head.weight" for k in miss), f"Missing keys in {ckpt}: {miss[:8]}"
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        return m

    def export_clean_fp16(model, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_sd = {}
        for k, v in model.thinker.state_dict().items():
            ck = k.replace(".inner.", ".").replace(".orig.", ".")
            if ck.endswith("_q_cache") or ".lora_" in ck or ck.startswith("lm_head."):
                continue
            clean_sd[ck] = v.detach().to(torch.float16).cpu().contiguous()
        st_path = out_dir / "model.safetensors"
        save_file(clean_sd, str(st_path))
        print(f"[Clean Export] {len(clean_sd)} tensors -> {st_path} ({st_path.stat().st_size/1e9:.2f} GB)", flush=True)
        return st_path

    def read_jsonl(p: Path) -> List[Dict]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

    base_train, fleurs_eval = load_bilingual_corpora()
    extra_audio: List[Dict] = []
    asc_manifest = args.work_dir / "wave14_combined_audio_manifest.jsonl"
    if asc_manifest.is_file():
        for r in read_jsonl(asc_manifest):
            wp = Path(r.get("audio_path") or r.get("wav") or "")
            if not wp.is_file():
                continue
            w, sr = sf.read(str(wp), dtype="float32")
            extra_audio.append(
                {
                    "audio": resample_to_16k(w, sr),
                    "raw_text": str(r["raw_text"]).strip(),
                    "lang": str(r.get("lang", "Chinese")),
                    "bias_terms": list(r.get("bias_terms", [])),
                }
            )
    restore_missing_punctuation(base_train + extra_audio, args.work_dir / "punct_cure_cache.json", batch_size=64)

    real_audio_pool = [
        it
        for it in base_train
        if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids)
    ]
    extra_audio_pool = [
        it
        for it in extra_audio
        if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids)
    ]
    r_pr = sum(has_punctuation(x["raw_text"]) for x in real_audio_pool) / max(1, len(real_audio_pool))
    e_pr = sum(has_punctuation(x["raw_text"]) for x in extra_audio_pool) / max(1, len(extra_audio_pool))
    leaks = sum(has_cjk_space_leak(x["raw_text"]) for x in real_audio_pool + extra_audio_pool)
    print(f"[Data Gate] real={len(real_audio_pool)} ({100*r_pr:.1f}%) extra={len(extra_audio_pool)} ({100*e_pr:.1f}%) leaks={leaks}", flush=True)
    assert r_pr >= 0.995 and e_pr >= 0.995 and leaks == 0

    deliver_train = read_jsonl(args.work_dir / "wave7_deliver_data/train_deliver.jsonl")
    deliver_train.extend(read_jsonl(args.work_dir / "wave14_combined_deliver.jsonl"))
    for _ in range(12):
        for prev_t, draft_t, terms, tgt_t in BALANCED_POLISH_PAIRS:
            deliver_train.append({"prev": prev_t, "draft": draft_t, "terms": terms, "target": tgt_t})

    deliver_eval = read_jsonl(args.work_dir / "wave7_deliver_data/eval_deliver.jsonl")
    asc_eval = read_jsonl(args.work_dir / "wave14_ascend_audio/eval_manifest.jsonl")
    for r in asc_eval:
        w, sr = sf.read(r["audio_path"], dtype="float32")
        r["audio"] = resample_to_16k(w, sr)
    noisy_rng = random.Random(2026)
    fleurs_noisy_12db = [augment_speech_np(x["audio"], noisy_rng, snr_override=12.0) for x in fleurs_eval]

    teacher = load_28l(p17, torch.bfloat16, args.work_dir / "out_pro_17b_s2_1_punct/model.safetensors", "voice/pro-1.7b/s2_1_punct_fp16/model.safetensors")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    rng = random.Random(args.seed)
    zh_2c_stress = ["骨架", "基座", "词库", "语料", "标点", "语音", "量化", "模型"]
    silence_pool = ["Qwen3", "MLX", "Chime", "A100", "LoRA", "DPO", "GRPO", "Rust"]

    def train_robust_kd(student, stu_qat, steps: int, lr_dec: float, lr_aud: float, tag: str) -> None:
        audio_ids = {id(p) for p in student.thinker.audio_tower.parameters()}
        aud_p = [p for p in student.thinker.parameters() if id(p) in audio_ids]
        dec_p = [p for p in student.thinker.parameters() if id(p) not in audio_ids]
        for p in aud_p + dec_p:
            p.requires_grad_(True)
        opt = Adafactor(
            [{"params": dec_p, "lr": lr_dec}, {"params": aud_p, "lr": lr_aud}],
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            weight_decay=0.01,
        )

        def audio_robust_step(pool: List[Dict], bsz: int) -> torch.Tensor:
            clean_wavs, stu_wavs, texts = [], [], []
            for _ in range(bsz):
                if rng.random() < 0.18:
                    wav = make_silence_or_noise(rng)
                    sp_txt = build_bias_prompt(
                        rng.random() < 0.5,
                        rng.sample(zh_2c_stress, 3) + rng.sample(silence_pool, 3),
                        rng,
                        force_bias=True,
                    )
                    clean_wavs.append(wav)
                    stu_wavs.append(wav)
                    texts.append(build_prompt_text(processor, sp_txt, response="language Chinese<asr_text>"))
                else:
                    it = pool[rng.randrange(len(pool))]
                    has_t = bool(it.get("bias_terms"))
                    sp_txt = build_bias_prompt(False, it.get("bias_terms", []), rng, force_bias=has_t and rng.random() < 0.85)
                    cw = it["audio"]
                    sw = augment_speech_np(cw, rng) if rng.random() < 0.45 else cw
                    clean_wavs.append(cw)
                    stu_wavs.append(sw)
                    texts.append(build_prompt_text(processor, sp_txt, response=it["target_raw"]))

            def prep(wav_list):
                inp = processor(text=texts, audio=wav_list, return_tensors="pt", padding=True)
                oid = inp["input_ids"].to(device)
                att = inp["attention_mask"].to(device)
                fts = inp["input_features"].to(device=device, dtype=torch.bfloat16)
                fat = inp["feature_attention_mask"].to(device)
                b, seqlen = oid.shape
                rm = torch.zeros((b, seqlen), dtype=torch.bool, device=device)
                for bi in range(b):
                    ims = (oid[bi] == 151644).nonzero(as_tuple=True)[0]
                    if len(ims) >= 3:
                        pos = int(ims[2].item()) + 3
                        if pos < seqlen:
                            rm[bi, pos:] = att[bi, pos:].bool()
                mp = old_to_new_gpu[oid.clamp(0, orig_vocab - 1)]
                vt = mp >= 0
                sids = torch.where(vt, mp, torch.full_like(mp, eos_new))
                sm = rm[:, 1:] & vt[:, 1:]
                return sids, att, fts, fat, sm

            t_ids, t_att, t_fts, t_fat, t_sm = prep(clean_wavs)
            s_ids, s_att, s_fts, s_fat, s_sm = prep(stu_wavs)
            targets = s_ids[:, 1:][s_sm]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_lg = teacher.thinker(
                    input_ids=t_ids, attention_mask=t_att, input_features=t_fts, feature_attention_mask=t_fat, use_cache=False
                ).logits[:, :-1, :][t_sm]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_lg = student.thinker(
                    input_ids=s_ids, attention_mask=s_att, input_features=s_fts, feature_attention_mask=s_fat, use_cache=False
                ).logits[:, :-1, :][s_sm].float()
            ce = F.cross_entropy(s_lg, targets)
            # Only apply token-aligned KD when response token count matches cleanly (always true since texts are identical!)
            if t_lg.shape[0] == s_lg.shape[0] and s_lg.shape[0] > 0:
                return 0.30 * ce + 0.70 * topk_kd_loss(s_lg, t_lg, temperature=1.4, topk=64)
            return ce

        def deliver_step(bsz: int) -> torch.Tensor:
            total = torch.tensor(0.0, device=device)
            valid = 0
            for _ in range(bsz):
                row = deliver_train[rng.randrange(len(deliver_train))]
                draft_t = clean_cjk_spaces(row["draft"])
                tgt_t = clean_cjk_spaces(row["target"].strip())
                if rng.random() < 0.20 and extract_deliver_action(tgt_t) == "[APPEND]":
                    st = STRIP_DELIVER_PUNCT_RE.sub("", draft_t).strip()
                    if st:
                        draft_t = st
                p_ids = enc(build_deliver_prompt_text(row.get("prev", ""), row.get("terms", []), draft_t))
                c_ids = enc(tgt_t) + [im_end_new]
                if not p_ids or len(c_ids) < 2 or len(p_ids) + len(c_ids) > 460:
                    continue
                full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                pl = len(p_ids)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    t_lg = teacher.thinker.lm_head(teacher.thinker.model(input_ids=full, use_cache=False).last_hidden_state)[
                        0, pl - 1 : pl + len(c_ids) - 1, :
                    ]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_lg = student.thinker.lm_head(student.thinker.model(input_ids=full, use_cache=False).last_hidden_state)[
                        0, pl - 1 : pl + len(c_ids) - 1, :
                    ]
                tgt_ids = full[0, pl:]
                ce_v = F.cross_entropy(s_lg.float(), tgt_ids, reduction="none")
                w = torch.ones_like(ce_v)
                w[: min(3, w.shape[0])] = 4.0
                total = total + (0.50 * (ce_v * w).sum() / w.sum() + 0.50 * topk_kd_loss(s_lg, t_lg, temperature=1.4, topk=64))
                valid += 1
            return total / max(1, valid)

        t0 = time.perf_counter()
        student.train()
        for step in range(1, steps + 1):
            clear_qat_eval_cache(stu_qat)
            prog = (step - 1) / max(1, steps - 1)
            sc = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = lr_dec * sc
            opt.param_groups[1]["lr"] = lr_aud * sc
            opt.zero_grad(set_to_none=True)
            l1 = audio_robust_step(real_audio_pool, bsz=3)
            (0.35 * l1).backward()
            l2 = audio_robust_step(extra_audio_pool, bsz=3)
            (0.35 * l2).backward()
            ld = deliver_step(bsz=4)
            (0.30 * ld).backward()
            torch.nn.utils.clip_grad_norm_(student.thinker.parameters(), 1.0)
            opt.step()
            if step % 40 == 0 or step == steps:
                print(f"[{tag} {step:3d}/{steps}] real={l1.item():.3f} asc={l2.item():.3f} deliv={ld.item():.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        del opt

    # --- Stage 1: Pro 1.7B S2.4 Noise/Fast-Speech Robust (`a4e6d3-g64`, 851 MiB, fast MLX tile) ---
    print(f"\n=== [Voice v0.24 1/2] Pro 1.7B S2.4 Noise/Fast-Speech Robust a4e6d3-g64 ({args.pro_steps} steps) ===", flush=True)
    pro = load_28l(p17, torch.float32, args.work_dir / "out_pro_17b_s2_2_q3/model.safetensors", "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors")
    pro.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pro_mods = wrap_module_for_qat(pro.thinker, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(pro_mods, True)
    train_robust_kd(pro, pro_mods, args.pro_steps, lr_dec=1.0e-5, lr_aud=5.0e-6, tag="Pro-S2.4-Robust")
    pro_st = export_clean_fp16(pro, args.work_dir / "out_pro_17b_s2_4_robust")
    hf_push(pro_st, "voice/pro-1.7b/s2_4_robust_q3_g64_fp16/model.safetensors")
    del pro, pro_mods
    gc.collect()
    torch.cuda.empty_cache()

    # --- Stage 2: iOS-Micro 0.6B (`a8e6d3-g64`, ~315 MiB after 51.6K shrink!) ---
    print(f"\n=== [Voice v0.24 2/2] iOS-Micro 0.6B a8e6d3-g64 ({args.ios_steps} steps) ===", flush=True)
    ios = load_28l(p06, torch.float32, args.work_dir / "out_wave17_a8e8d4/model.safetensors", "voice/checkpoints/wave17_a8e8d4_fp16/model.safetensors")
    ios.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ios_mods = wrap_module_for_qat(ios.thinker, audio_bits=8, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(ios_mods, True)
    train_robust_kd(ios, ios_mods, args.ios_steps, lr_dec=1.8e-5, lr_aud=5.0e-6, tag="iOS-Micro-0.6B")
    ios_st = export_clean_fp16(ios, args.work_dir / "out_ios_micro_06b_q3_g64")
    hf_push(ios_st, "voice/ios-micro-0.6b/s1_a8e6d3_g64_fp16/model.safetensors")
    del ios, ios_mods, teacher
    gc.collect()
    torch.cuda.empty_cache()

    def eval_both(base_path: Path, ckpt: Path, hf_fb: str, ab: int, eb: int, db: int, gs: int, label: str) -> Dict:
        m = load_28l(base_path, torch.float32, ckpt, hf_fb)
        qm = wrap_module_for_qat(m.thinker, audio_bits=ab, embed_bits=eb, decoder_bits=db, group_size=gs)
        set_qat_enabled(qm, True)
        freeze_qat_eval_cache(qm)
        m.eval()

        def run_p1(audio, sp_txt: str = "") -> str:
            txt = f"<|im_start|>system\n{sp_txt}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
            inp = processor(text=[txt], audio=[audio], return_tensors="pt", padding=True)
            mp = old_to_new_gpu[inp["input_ids"].to(device).clamp(0, orig_vocab - 1)]
            sids = torch.where(mp >= 0, mp, torch.full_like(mp, eos_new))
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = m.thinker.generate(
                    input_ids=sids,
                    attention_mask=inp["attention_mask"].to(device),
                    input_features=inp["input_features"].to(device=device, dtype=torch.bfloat16),
                    feature_attention_mask=inp["feature_attention_mask"].to(device),
                    max_new_tokens=96,
                    do_sample=False,
                    eos_token_id=student_eos,
                    pad_token_id=eos_new,
                )
            h = dec(o[0, sids.shape[1] :].tolist())
            return h.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in h else h

        def run_p2(draft: str, prev: str = "", terms=None) -> str:
            pids = enc(build_deliver_prompt_text(prev=prev, terms=terms or [], draft=draft))
            inp = torch.tensor([pids], dtype=torch.long, device=device)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = m.thinker.generate(
                    input_ids=inp,
                    max_new_tokens=max(48, len(draft) * 2 + 24),
                    do_sample=False,
                    eos_token_id=student_eos,
                    pad_token_id=eos_new,
                )
            return dec(o[0, len(pids) :].tolist())

        fl_h = [run_p1(x["audio"]) for x in fleurs_eval]
        fl_n_h = [run_p1(w) for w in fleurs_noisy_12db]
        asc_h = [run_p1(r["audio"]) for r in asc_eval]
        del_h = [run_p2(r["draft"], r.get("prev", ""), r.get("terms", [])) for r in deliver_eval]
        del_r = [r["target"].strip() for r in deliver_eval]
        act_ok = sum(1 for r, h in zip(del_r, del_h) if extract_deliver_action(r) == extract_deliver_action(h))
        row = {
            "label": label,
            "bits": f"a{ab}e{eb}d{db}-g{gs}",
            "fleurs_clean_cer": round(compute_cer(fl_h, [x["raw_text"] for x in fleurs_eval]) * 100.0, 3),
            "fleurs_noisy12db_cer": round(compute_cer(fl_n_h, [x["raw_text"] for x in fleurs_eval]) * 100.0, 3),
            "fleurs_punct_pct": round(100.0 * sum(has_punctuation(h) for h in fl_h) / max(1, len(fl_h)), 1),
            "ascend_cer_nopunct": round(char_error_rate(asc_h, [r["raw_text"] for r in asc_eval], strip_punct=True), 3),
            "ascend_punct_pct": round(100.0 * sum(has_punctuation(h) for h in asc_h) / max(1, len(asc_h)), 1),
            "cjk_space_leak_pct": round(100.0 * sum(has_cjk_space_leak(h) for h in fl_h + asc_h) / max(1, len(fl_h) + len(asc_h)), 1),
            "deliver_cer": round(compute_cer(del_h, del_r) * 100.0, 3),
            "act_acc": f"{act_ok}/{len(deliver_eval)}",
        }
        print(f"V24_VOICE_EVAL {label}: {json.dumps(row, ensure_ascii=False)}", flush=True)
        del m, qm
        gc.collect()
        torch.cuda.empty_cache()
        return row

    res = {
        "pro_s2_4_robust": eval_both(p17, pro_st, "voice/pro-1.7b/s2_4_robust_q3_g64_fp16/model.safetensors", 4, 6, 3, 64, "pro_s2_4_robust_a4e6d3_g64"),
        "ios_micro_06b": eval_both(p06, ios_st, "voice/ios-micro-0.6b/s1_a8e6d3_g64_fp16/model.safetensors", 8, 6, 3, 64, "ios_micro_06b_a8e6d3_g64"),
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    ep = args.work_dir / "v24_voice_robust_eval.json"
    ep.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    hf_push(ep, "voice/evals/v24_voice_robust_eval.json")
    print("V24_VOICE_ROBUST_ALL_DONE", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
