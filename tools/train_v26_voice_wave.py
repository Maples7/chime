#!/usr/bin/env python3
"""Chime v0.26 Voice Mega Wave (#1, #2, #5):
  - #1: iOS-Micro 0.6B (`a8e6d3-g64`, ~315 MiB) Teacher-LCP Streaming Distillation -> HF
        (followed by dedicated `EAGLE-3 2L TTT-4` via `train_asr_eagle_draft.py`).
  - #2: Pro 1.7B S2.6 Code-Switch + 8 kHz Bluetooth Narrowband + Accent/Quiet-Speech Master
        (`a4e6d3-g64`, ~851 MiB, 3x ASCEND upsampling + Clean-Teacher Top-K KD) -> HF.
  - #5: Pluggable Rank-8 QLoRA `voice_edit_pro_17b_r8` (`mode: edit` for spoken rewrite/translate/
        condense commands with 40% plain-append negatives, Rust `LoraAdapterConfig` compatible).

Follows all 5 `ml-training` quality gates (`--strict` 0 errors/warnings + CPU `--smoke-test` +
startup data hygiene assertions + immediate HF Hub push before tail eval).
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
from typing import Dict, List, Tuple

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


def augment_codeswitch_and_narrowband(wav: np.ndarray, rng: random.Random) -> np.ndarray:
    """Applies realistic Bluetooth 8 kHz narrowband, speed perturbation, quiet-speech & noise."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < 1600:
        return x
    # 1. Speed perturbation (0.88x - 1.18x, biased slightly faster for rapid dictation)
    if rng.random() < 0.55:
        rate = rng.uniform(0.88, 1.18)
        n_new = max(1600, int(round(len(x) / rate)))
        idx = np.linspace(0.0, len(x) - 1, n_new, dtype=np.float32)
        x = np.interp(idx, np.arange(len(x), dtype=np.float32), x).astype(np.float32)
    # 2. 8 kHz Bluetooth HFP narrowband simulation (2x box-decimate + linear upsample -> ~3.8 kHz LPF)
    if rng.random() < 0.35 and len(x) >= 3200:
        half = x[: (len(x) // 2) * 2].reshape(-1, 2).mean(axis=1)
        idx = np.linspace(0.0, len(half) - 1, len(x), dtype=np.float32)
        x = np.interp(idx, np.arange(len(half), dtype=np.float32), half).astype(np.float32)
    # 3. Quiet-speech / mic distance gain variation (-14 dB to +4 dB)
    if rng.random() < 0.50:
        gain = 10.0 ** (rng.uniform(-14.0, 4.0) / 20.0)
        x = (x * gain).astype(np.float32)
    # 4. Additive pink-ish noise + optional mechanical keyboard taps
    if rng.random() < 0.55:
        rms = float(np.sqrt(np.mean(x * x) + 1e-9))
        snr_db = rng.uniform(10.0, 24.0)
        white = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(len(x)).astype(np.float32)
        # 1-pole lowpass approximation of pink office noise
        noise = np.convolve(white, np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32), mode="same")
        n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-9))
        x = x + noise * (rms / (n_rms * (10.0 ** (snr_db / 20.0))))
    if rng.random() < 0.25 and len(x) > 8000:
        rms = float(np.sqrt(np.mean(x * x) + 1e-9))
        for _ in range(rng.randint(2, 6)):
            pos = rng.randrange(0, len(x) - 320)
            decay = np.exp(-np.arange(320, dtype=np.float32) / 45.0)
            click = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(320).astype(np.float32) * decay
            x[pos : pos + 320] += click * (rms * rng.uniform(0.3, 1.1))
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def longest_common_prefix(a: str, b: str) -> str:
    n = min(len(a), len(b))
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return a[:k].rstrip("，。！？,.!? ")


def build_voice_edit_prompt(prev: str, instruction: str) -> str:
    lines = ["mode: edit"]
    if prev.strip():
        lines.append("prev: " + prev.strip())
    sys_txt = "\n".join(lines)
    return (
        f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
        f"<|im_start|>user\n{instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


VOICE_EDIT_SEEDS: List[Tuple[str, str, str]] = [
    ("我们明天下午三点开个会聊一下这个版本。", "把刚才那句翻译成地道一点的英文", "[REWRITE]Let's meet tomorrow at 3 PM to discuss this release."),
    ("这个bug我查出来了，是缓存没清干净导致的。", "把刚才那句改成更正式的邮件语气", "[REWRITE]我已定位到该问题的根因，系缓存未能完整清理所致。"),
    ("今天有三个事：\n1. 发版；\n2. 写复盘；\n3. 更新文档。", "把第二点删掉", "[REWRITE]今天有两个事：\n1. 发版；\n2. 更新文档。"),
    ("我们决定把发布时间推迟到周五。", "改成下周一上午十点", "[REWRITE]我们决定把发布时间推迟到下周一上午 10 点。"),
    ("这个方案太慢了，根本跑不动。", "说得委婉一点", "[REWRITE]这个方案目前的性能表现还有较大优化空间，建议进一步评估。"),
    ("本周完成了三比特量化和语音抗噪训练，下周准备接进客户端发版。", "整理成简洁的周报要点", "[REWRITE]- 本周进展：完成 3-bit 量化与语音抗噪训练；\n- 下周计划：集成至客户端并推进发版。"),
    ("Please check the PR #35 and merge it when CI is green.", "翻译成自然的中文", "[REWRITE]请帮忙看一下 PR #35，CI 通过后可以直接合并。"),
    ("麻烦帮我看下这个接口为什么一直报错。", "改成英文发给老外同事", "[REWRITE]Could you please help check why this API endpoint keeps returning errors?"),
    # Negative plain-append examples (MUST stay [APPEND] when user is simply dictating new content!)
    ("我们明天下午三点开个会。", "顺便把测试同学也拉进来吧", "[APPEND]顺便把测试同学也拉进来吧。"),
    ("这个版本体积降到了八百五十三兆。", "而且推理速度比四比特还快了百分之四点四", "[APPEND]而且推理速度比 4-bit 还快了 4.4%。"),
    ("", "今天天气真不错，适合出去走走", "[APPEND]今天天气真不错，适合出去走走。"),
    ("刚把代码合进主分支了。", "接下来准备跑一轮全量回归测试", "[APPEND]接下来准备跑一轮全量回归测试。"),
]


def run_local_smoke_test() -> None:
    """Gate-3 CPU smoke test verifying narrowband augmentation, LCP, and edit prompt formatting."""
    rng = random.Random(42)
    wav = np.sin(np.linspace(0.0, 20.0 * math.pi, 16000, dtype=np.float32)) * 0.25
    aug = augment_codeswitch_and_narrowband(wav, rng)
    assert aug.dtype == np.float32 and aug.ndim == 1 and len(aug) >= 1600
    assert np.isfinite(aug).all() and float(np.max(np.abs(aug))) <= 1.0
    assert longest_common_prefix("今天下午开会讨论", "今天下午开会讨论发版。") == "今天下午开会讨论"
    p = build_voice_edit_prompt("你好。", "翻译成英文")
    assert "mode: edit" in p and "prev: 你好。" in p
    print(f"[V26_VOICE_WAVE_SMOKE_OK] aug_len={len(aug)} edit_seeds={len(VOICE_EDIT_SEEDS)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--ios-stream-steps", type=int, default=200)
    ap.add_argument("--pro-cs-steps", type=int, default=280)
    ap.add_argument("--edit-lora-steps", type=int, default=240)
    ap.add_argument("--seed", type=int, default=20261240)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    import soundfile as sf
    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    from train_asr_punct_cure import clean_cjk_spaces, has_cjk_space_leak, has_punctuation, restore_missing_punctuation
    from train_asr_wave2_written import build_bias_prompt
    from train_asr_wave5_deliver import build_deliver_prompt_text, extract_deliver_action
    from train_asr_wave15_distill import char_error_rate, hf_push, topk_kd_loss
    from train_v25_voice_frontier import attach_decoder_lora, detach_decoder_lora, export_lora_bundle

    device = torch.device("cuda")
    rng = random.Random(args.seed)
    t_all = time.perf_counter()

    # --- Shared vocab & corpora ---
    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text(encoding="utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab, new_vocab = int(vocab_map["orig_vocab_size"]), int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    im_end_new, eos_new = int(sp["<|im_end|>"]), int(sp["<|endoftext|>"])
    student_eos = [im_end_new, eos_new]

    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = processor.tokenizer

    def enc(text: str) -> List[int]:
        raw = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in raw if 0 <= i < orig_vocab and int(old_to_new_cpu[i]) >= 0]

    def dec(ids: List[int]) -> str:
        raw = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in (im_end_new, eos_new)]
        return tok.decode(raw, skip_special_tokens=True).strip()

    def load_asr(base_dir: Path, dtype: torch.dtype, local_ckpt: Path, hf_fb: str):
        m = Qwen3ASRForConditionalGeneration.from_pretrained(str(base_dir), dtype=dtype).to(device)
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
        ckpt = local_ckpt if local_ckpt.is_file() else Path(hf_hub_download(HF_REPO, hf_fb, local_dir=str(args.work_dir / "hf_cache")))
        sd = load_file(str(ckpt), device=str(device))
        clean_sd = {k: v.to(dtype=dtype) for k, v in sd.items() if not k.startswith("lm_head.")}
        miss, unexp = m.thinker.load_state_dict(clean_sd, strict=False)
        assert not unexp and all(k == "lm_head.weight" for k in miss)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        return m

    def export_clean_fp16(model: nn.Module, out_path: Path, hf_repo_path: str) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = {
            ck: v.detach().to(torch.float16).cpu().contiguous()
            for k, v in model.thinker.state_dict().items()
            if not ((ck := k.replace(".inner.", ".").replace(".orig.", ".")).endswith("_q_cache") or ".lora_" in ck or ck.startswith("lm_head."))
        }
        save_file(sd, str(out_path))
        print(f"[Clean Export] {len(sd)} tensors -> {out_path} ({out_path.stat().st_size/1e9:.2f} GB)", flush=True)
        hf_push(out_path, hf_repo_path)

    def load_ascend_split(path: Path) -> List[Dict]:
        rows = []
        if not path.is_file():
            return rows
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            ap_f = Path(r["audio_path"])
            if not ap_f.is_file():
                continue
            wav, sr = sf.read(str(ap_f), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = resample_to_16k(wav, sr)
            if len(wav) < 1600 or len(wav) > 16000 * 18:
                continue
            txt = clean_cjk_spaces(r["text"])
            rows.append({"audio": wav, "raw_text": txt, "target_raw": f"language Chinese<asr_text>{txt}", "lang": "Chinese"})
        return rows

    base_train, fleurs_eval = load_bilingual_corpora()
    restore_missing_punctuation(base_train, args.work_dir / "punct_cure_cache.json", batch_size=64)
    asc_train = load_ascend_split(args.work_dir / "ascend_local/train.jsonl")
    asc_eval = load_ascend_split(args.work_dir / "ascend_local/test.jsonl")[:60]
    restore_missing_punctuation(asc_train, args.work_dir / "punct_cure_cache.json", batch_size=64)

    def ok_vocab(it: Dict) -> bool:
        tids = tok.encode(it["target_raw"], add_special_tokens=False)
        return bool(tids) and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids)

    real_pool = [it for it in base_train if ok_vocab(it)]
    asc_pool = [it for it in asc_train if ok_vocab(it)]
    long_pool = [it for it in real_pool if len(it["audio"]) >= 48000]
    pr_r = sum(has_punctuation(x["raw_text"]) for x in real_pool) / max(1, len(real_pool))
    pr_a = sum(has_punctuation(x["raw_text"]) for x in asc_pool) / max(1, len(asc_pool))
    leaks = sum(has_cjk_space_leak(x["raw_text"]) for x in real_pool) + sum(has_cjk_space_leak(x["raw_text"]) for x in asc_pool)
    print(f"[v0.26 Data Gate] real={len(real_pool)} ({100*pr_r:.1f}%) asc={len(asc_pool)} ({100*pr_a:.1f}%) long={len(long_pool)} leaks={leaks}", flush=True)
    assert pr_r >= 0.995 and (not asc_pool or pr_a >= 0.99) and leaks == 0

    def read_jsonl(p: Path) -> List[Dict]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

    deliver_train = read_jsonl(args.work_dir / "wave7_deliver_data/train_deliver.jsonl")
    deliver_eval = read_jsonl(args.work_dir / "wave7_deliver_data/eval_deliver.jsonl")

    # Shared Frozen Full-Precision Pro 1.7B S2.1 Teacher (reused for #1 and #2!)
    teacher = load_asr(p17, torch.bfloat16, args.work_dir / "out_pro_17b_s2_1_punct/model.safetensors", "voice/pro-1.7b/s2_1_punct_fp16/model.safetensors")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Precompute 420 Teacher-LCP streaming pairs (~10s on A100)
    p1_prompt = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
    stream_pairs: List[Tuple[Dict, np.ndarray, str]] = []
    cand_items = rng.sample(long_pool, min(420, len(long_pool)))
    for i in range(0, len(cand_items), 16):
        chunk = cand_items[i : i + 16]
        p_wavs = [it["audio"][: max(19200, int(len(it["audio"]) * rng.uniform(0.45, 0.72)))] for it in chunk]
        inp = processor(text=[p1_prompt] * len(chunk), audio=p_wavs, return_tensors="pt", padding=True)
        mp = old_to_new_gpu[inp["input_ids"].to(device).clamp(0, orig_vocab - 1)]
        sids = torch.where(mp >= 0, mp, torch.full_like(mp, eos_new))
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_g = teacher.thinker.generate(
                input_ids=sids,
                attention_mask=inp["attention_mask"].to(device),
                input_features=inp["input_features"].to(device=device, dtype=torch.bfloat16),
                feature_attention_mask=inp["feature_attention_mask"].to(device),
                max_new_tokens=72,
                do_sample=False,
                eos_token_id=student_eos,
                pad_token_id=eos_new,
            )
        il = sids.shape[1]
        for bi, (it, pw) in enumerate(zip(chunk, p_wavs)):
            hyp = dec(out_g[bi, il:].tolist())
            hyp = hyp.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in hyp else hyp
            lcp = longest_common_prefix(hyp, it["raw_text"])
            if len(lcp) >= 3:
                stream_pairs.append((it, pw, lcp))
    print(f"[v0.26 LCP Gate] Built {len(stream_pairs)}/{len(cand_items)} zero-noise Teacher-LCP streaming pairs", flush=True)
    assert len(stream_pairs) >= 100

    def audio_kd_step(stu: nn.Module, wavs_stu, wavs_tea, txts, mask_eos: bool = False) -> torch.Tensor:
        inp_s = processor(text=txts, audio=wavs_stu, return_tensors="pt", padding=True)
        inp_t = inp_s if wavs_stu is wavs_tea else processor(text=txts, audio=wavs_tea, return_tensors="pt", padding=True)
        oid = inp_s["input_ids"].to(device)
        att = inp_s["attention_mask"].to(device)
        fts_s = inp_s["input_features"].to(device=device, dtype=torch.bfloat16)
        fat_s = inp_s["feature_attention_mask"].to(device)
        b, seqlen = oid.shape
        rm = torch.zeros((b, seqlen), dtype=torch.bool, device=device)
        for bi in range(b):
            ims = (oid[bi] == 151644).nonzero(as_tuple=True)[0]
            if len(ims) >= 3:
                pos = int(ims[2].item()) + 3
                if pos < seqlen:
                    end_p = max(pos + 1, int(att[bi].sum().item()) - 1) if mask_eos else seqlen
                    rm[bi, pos:end_p] = att[bi, pos:end_p].bool()
        mp = old_to_new_gpu[oid.clamp(0, orig_vocab - 1)]
        vt = mp >= 0
        sids = torch.where(vt, mp, torch.full_like(mp, eos_new))
        sm = rm[:, 1:] & vt[:, 1:]
        tgts = sids[:, 1:][sm]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            slg = stu.thinker(input_ids=sids, attention_mask=att, input_features=fts_s, feature_attention_mask=fat_s, use_cache=False).logits[:, :-1, :][sm].float()
        ce = F.cross_entropy(slg, tgts)
        oid_t = inp_t["input_ids"].to(device)
        att_t = inp_t["attention_mask"].to(device)
        fts_t = inp_t["input_features"].to(device=device, dtype=torch.bfloat16)
        fat_t = inp_t["feature_attention_mask"].to(device)
        b_t, sl_t = oid_t.shape
        rm_t = torch.zeros((b_t, sl_t), dtype=torch.bool, device=device)
        for bi in range(b_t):
            ims = (oid_t[bi] == 151644).nonzero(as_tuple=True)[0]
            if len(ims) >= 3:
                pos = int(ims[2].item()) + 3
                if pos < sl_t:
                    end_p = max(pos + 1, int(att_t[bi].sum().item()) - 1) if mask_eos else sl_t
                    rm_t[bi, pos:end_p] = att_t[bi, pos:end_p].bool()
        mp_t = old_to_new_gpu[oid_t.clamp(0, orig_vocab - 1)]
        vt_t = mp_t >= 0
        sids_t = torch.where(vt_t, mp_t, torch.full_like(mp_t, eos_new))
        sm_t = rm_t[:, 1:] & vt_t[:, 1:]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tlg = teacher.thinker(input_ids=sids_t, attention_mask=att_t, input_features=fts_t, feature_attention_mask=fat_t, use_cache=False).logits[:, :-1, :][sm_t]
        if slg.shape[0] != tlg.shape[0]:
            return ce
        return 0.30 * ce + 0.70 * topk_kd_loss(slg, tlg, temperature=1.4, topk=64)

    # =========================================================================
    # JOB #1: iOS-Micro 0.6B S2-Stream (`a8e6d3-g64`, ~315 MiB)
    # =========================================================================
    print(f"\n=== [v0.26 Voice #1] iOS-Micro 0.6B S2-Stream Teacher-LCP KD ({args.ios_stream_steps} steps) ===", flush=True)
    ios = load_asr(p06, torch.float32, args.work_dir / "out_ios_micro_06b/model.safetensors", "voice/ios-micro-0.6b/s1_a8e6d3_g64_fp16/model.safetensors")
    ios.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    q_ios = wrap_module_for_qat(ios.thinker, audio_bits=8, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(q_ios, True)
    opt_ios = Adafactor(
        [{"params": list(ios.thinker.parameters()), "lr": 1.0e-5}],
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )
    t1 = time.perf_counter()
    ios.train()
    for step in range(1, args.ios_stream_steps + 1):
        clear_qat_eval_cache(q_ios)
        prog = (step - 1) / max(1, args.ios_stream_steps - 1)
        opt_ios.param_groups[0]["lr"] = 1.0e-5 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt_ios.zero_grad(set_to_none=True)
        fw, ft, pw_l, pt_l = [], [], [], []
        for _ in range(3):
            it, pw, lcp = stream_pairs[rng.randrange(len(stream_pairs))]
            fw.append(it["audio"])
            ft.append(build_prompt_text(processor, "", response=it["target_raw"]))
            pw_l.append(pw)
            pt_l.append(build_prompt_text(processor, "", response=f"language {it.get('lang', 'Chinese')}<asr_text>{lcp}"))
        lf = audio_kd_step(ios, fw, fw, ft, mask_eos=False)
        (0.60 * lf).backward()
        lp = audio_kd_step(ios, pw_l, pw_l, pt_l, mask_eos=True)
        (0.40 * lp).backward()
        torch.nn.utils.clip_grad_norm_(ios.thinker.parameters(), 1.0)
        opt_ios.step()
        if step % 50 == 0 or step == args.ios_stream_steps:
            print(f"[iOS-Micro-S2-Stream {step:3d}/{args.ios_stream_steps}] full={lf.item():.3f} pref={lp.item():.3f} ({time.perf_counter()-t1:.0f}s)", flush=True)

    ios_out = args.work_dir / "out_ios_micro_06b_s2_stream/model.safetensors"
    export_clean_fp16(ios, ios_out, "voice/ios-micro-0.6b/s2_stream_a8e6d3_g64_fp16/model.safetensors")
    del ios, q_ios, opt_ios
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # JOB #2: Pro 1.7B S2.6 Code-Switch + Narrowband 8kHz + Quiet/Accent Master
    # =========================================================================
    print(f"\n=== [v0.26 Voice #2] Pro 1.7B S2.6 Code-Switch + 8kHz Narrowband Master ({args.pro_cs_steps} steps) ===", flush=True)
    pro_init = args.work_dir / "out_pro_17b_s2_5_stream/model.safetensors"
    pro_hf = "voice/pro-1.7b/s2_5_stream_q3_g64_fp16/model.safetensors"
    if not pro_init.is_file():
        pro_init = args.work_dir / "out_pro_17b_s2_4_robust/model.safetensors"
        pro_hf = "voice/pro-1.7b/s2_4_robust_q3_g64_fp16/model.safetensors"
    pro = load_asr(p17, torch.float32, pro_init, pro_hf)
    pro.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    q_pro = wrap_module_for_qat(pro.thinker, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(q_pro, True)
    opt_pro = Adafactor(
        [{"params": list(pro.thinker.parameters()), "lr": 8.0e-6}],
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )
    t2 = time.perf_counter()
    pro.train()
    for step in range(1, args.pro_cs_steps + 1):
        clear_qat_eval_cache(q_pro)
        prog = (step - 1) / max(1, args.pro_cs_steps - 1)
        opt_pro.param_groups[0]["lr"] = 8.0e-6 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt_pro.zero_grad(set_to_none=True)

        # 3x Code-Switch (ASCEND) + 8kHz Narrowband/Noise Clean-Teacher KD + Deliver anchor
        r_items = [real_pool[rng.randrange(len(real_pool))] for _ in range(3)]
        r_clean = [it["audio"] for it in r_items]
        r_aug = [augment_codeswitch_and_narrowband(it["audio"], rng) if rng.random() < 0.70 else it["audio"] for it in r_items]
        r_txts = [build_prompt_text(processor, "", response=it["target_raw"]) for it in r_items]
        l_real = audio_kd_step(pro, r_aug, r_clean, r_txts)
        (0.45 * l_real).backward()

        l_asc_v = 0.0
        if asc_pool:
            a_items = [asc_pool[rng.randrange(len(asc_pool))] for _ in range(3)]
            a_clean = [it["audio"] for it in a_items]
            a_aug = [augment_codeswitch_and_narrowband(it["audio"], rng) if rng.random() < 0.65 else it["audio"] for it in a_items]
            a_txts = [build_prompt_text(processor, "", response=it["target_raw"]) for it in a_items]
            l_asc = audio_kd_step(pro, a_aug, a_clean, a_txts)
            (0.40 * l_asc).backward()
            l_asc_v = float(l_asc.item())

        # Deliver Pass-2 anchor (prevent any Pass 2 drift)
        l_del_v = 0.0
        if deliver_train:
            d_loss = torch.tensor(0.0, device=device)
            dc = 0
            for _ in range(3):
                r = deliver_train[rng.randrange(len(deliver_train))]
                p_ids = enc(build_deliver_prompt_text(r.get("prev", ""), r.get("terms", []), r["draft"]))
                c_ids = enc(r["target"].strip()) + [im_end_new]
                if not p_ids or len(c_ids) < 2 or len(p_ids) + len(c_ids) > 480:
                    continue
                full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                pl = len(p_ids)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = pro.thinker.lm_head(pro.thinker.model(input_ids=full, use_cache=False).last_hidden_state)[0, pl - 1 : pl + len(c_ids) - 1, :]
                d_loss = d_loss + F.cross_entropy(lg.float(), full[0, pl:])
                dc += 1
            if dc > 0:
                (0.15 * (d_loss / dc)).backward()
                l_del_v = float((d_loss / dc).item())

        torch.nn.utils.clip_grad_norm_(pro.thinker.parameters(), 1.0)
        opt_pro.step()
        if step % 40 == 0 or step == args.pro_cs_steps:
            print(f"[Pro-S2.6-CS {step:3d}/{args.pro_cs_steps}] real={l_real.item():.3f} asc={l_asc_v:.3f} deliv={l_del_v:.3f} ({time.perf_counter()-t2:.0f}s)", flush=True)

    pro_out = args.work_dir / "out_pro_17b_s2_6_codeswitch/model.safetensors"
    export_clean_fp16(pro, pro_out, "voice/pro-1.7b/s2_6_codeswitch_master_q3_g64_fp16/model.safetensors")

    # Quick eval on FLEURS + ASCEND + 8 kHz Narrowband FLEURS
    freeze_qat_eval_cache(q_pro)
    pro.eval()

    def gen_p1(wav) -> str:
        inp = processor(text=[p1_prompt], audio=[wav], return_tensors="pt", padding=True)
        mp = old_to_new_gpu[inp["input_ids"].to(device).clamp(0, orig_vocab - 1)]
        sids = torch.where(mp >= 0, mp, torch.full_like(mp, eos_new))
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = pro.thinker.generate(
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

    fl_h = [gen_p1(x["audio"]) for x in fleurs_eval]
    fl_cer = compute_cer(fl_h, [x["raw_text"] for x in fleurs_eval]) * 100.0
    fl_punct = 100.0 * sum(has_punctuation(h) for h in fl_h) / max(1, len(fl_h))
    nb_h = []
    for x in fleurs_eval:
        w = x["audio"]
        half = w[: (len(w) // 2) * 2].reshape(-1, 2).mean(axis=1)
        nb = np.interp(np.linspace(0.0, len(half) - 1, len(w), dtype=np.float32), np.arange(len(half), dtype=np.float32), half).astype(np.float32)
        nb_h.append(gen_p1(nb))
    nb_cer = compute_cer(nb_h, [x["raw_text"] for x in fleurs_eval]) * 100.0
    asc_h = [gen_p1(x["audio"]) for x in asc_eval]
    asc_cer = compute_cer(asc_h, [x["raw_text"] for x in asc_eval]) * 100.0 if asc_eval else 0.0
    leaks_ev = 100.0 * sum(has_cjk_space_leak(h) for h in fl_h + asc_h) / max(1, len(fl_h) + len(asc_h))
    print(
        "V26_PRO_S2_6_EVAL",
        json.dumps(
            {
                "fleurs_clean_cer": round(fl_cer, 3),
                "fleurs_8khz_bt_cer": round(nb_cer, 3),
                "ascend_cer": round(asc_cer, 3),
                "fleurs_punct_pct": round(fl_punct, 1),
                "cjk_space_leak_pct": round(leaks_ev, 1),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    del pro, q_pro, opt_pro, teacher
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # JOB #5: Voice-Edit Command LoRA (`voice_edit_pro_17b_r8`, ~16.7 MiB FP16)
    # =========================================================================
    print(f"\n=== [v0.26 Voice #5] Voice-Edit Command QLoRA ({args.edit_lora_steps} steps) ===", flush=True)
    edit_cache = args.work_dir / "v26_synth_voice_edit.json"
    if edit_cache.is_file():
        synth_edit = json.loads(edit_cache.read_text(encoding="utf-8"))
    else:
        q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        q_tok.padding_side = "left"
        if q_tok.pad_token_id is None:
            q_tok.pad_token_id = q_tok.eos_token_id
        q_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="auto").eval()
        themes = [
            "翻译成地道英文", "把英文翻译成自然中文", "改成更正式的商务邮件语气",
            "把口语改成简洁的周报要点", "删掉刚才那句里的某一条", "修改时间数字或负责人名称",
            "把刚才那句润色得更委婉专业", "压缩成一句话总结",
        ]
        prompts = [f"Theme: {t}. Generate 5 diverse realistic Chinese voice-editing command pairs." for t in themes * 4]
        sys_p = 'Generate 5 JSONL lines per request: {"prev":"<previous committed sentence>","instruction":"<spoken Chinese voice edit command like 把刚才那句...>","target":"[REWRITE]<exact rewritten result>"}. Output ONLY raw JSONL lines.'
        synth_edit = []
        for i in range(0, len(prompts), 16):
            chunk = prompts[i : i + 16]
            txts = [
                q_tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for u in chunk
            ]
            eb = q_tok(txts, return_tensors="pt", padding=True).to(q_mod.device)
            with torch.inference_mode():
                g = q_mod.generate(**eb, max_new_tokens=320, do_sample=True, temperature=0.8, top_p=0.92, pad_token_id=q_tok.pad_token_id)
            il = eb["input_ids"].shape[1]
            for j in range(len(chunk)):
                for ln in q_tok.decode(g[j, il:], skip_special_tokens=True).splitlines():
                    ln = ln.strip().lstrip("-* ")
                    if not ln.startswith("{"):
                        continue
                    try:
                        obj = json.loads(ln)
                        if isinstance(obj, dict) and obj.get("instruction") and obj.get("target"):
                            tgt = str(obj["target"]).strip()
                            if not tgt.startswith(("[REWRITE]", "[APPEND]")):
                                tgt = "[REWRITE]" + tgt
                            synth_edit.append({"prev": str(obj.get("prev", "")).strip(), "instruction": str(obj["instruction"]).strip(), "target": tgt})
                    except Exception:
                        continue
        del q_mod, q_tok
        gc.collect()
        torch.cuda.empty_cache()
        edit_cache.write_text(json.dumps(synth_edit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[v0.26 Edit Synth] Generated {len(synth_edit)} voice-edit pairs", flush=True)

    pro_f = load_asr(p17, torch.bfloat16, pro_out, "voice/pro-1.7b/s2_6_codeswitch_master_q3_g64_fp16/model.safetensors")
    qm_e = wrap_module_for_qat(pro_f.thinker, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(qm_e, True)
    freeze_qat_eval_cache(qm_e)
    pro_f.eval()
    for p in pro_f.parameters():
        p.requires_grad_(False)

    edit_pool = (
        list(synth_edit)
        + [{"prev": pr, "instruction": ins, "target": tgt} for pr, ins, tgt in VOICE_EDIT_SEEDS] * 10
        + [{"prev": r.get("prev", ""), "instruction": r["draft"], "target": r["target"]} for r in deliver_train[:200] if extract_deliver_action(r["target"]) == "[APPEND]"]
    )
    wrapped = attach_decoder_lora(pro_f.thinker, rank=8, alpha=16.0)
    lora_params = [p for lw in wrapped.values() for p in (lw.lora_A, lw.lora_B)]
    opt_e = torch.optim.AdamW(lora_params, lr=2.5e-4, weight_decay=0.01)
    t3 = time.perf_counter()
    for step in range(1, args.edit_lora_steps + 1):
        prog = (step - 1) / max(1, args.edit_lora_steps - 1)
        opt_e.param_groups[0]["lr"] = 2.5e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt_e.zero_grad(set_to_none=True)
        tot_l = torch.tensor(0.0, device=device)
        cnt = 0
        for _ in range(4):
            r = edit_pool[rng.randrange(len(edit_pool))]
            p_ids = enc(build_voice_edit_prompt(r["prev"], r["instruction"]))
            c_ids = enc(r["target"].strip()) + [im_end_new]
            if not p_ids or len(c_ids) < 2 or len(p_ids) + len(c_ids) > 480:
                continue
            full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            pl = len(p_ids)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = pro_f.thinker.lm_head(pro_f.thinker.model(input_ids=full, use_cache=False).last_hidden_state)[0, pl - 1 : pl + len(c_ids) - 1, :]
            tot_l = tot_l + F.cross_entropy(lg.float(), full[0, pl:])
            cnt += 1
        if cnt > 0:
            (tot_l / cnt).backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt_e.step()
        if step % 60 == 0 or step == args.edit_lora_steps:
            print(f"[LoRA-voice_edit {step:3d}/{args.edit_lora_steps}] loss={(tot_l/max(1,cnt)).item():.4f} ({time.perf_counter()-t3:.0f}s)", flush=True)

    st_e, cfg_e = export_lora_bundle(wrapped, args.work_dir / "out_lora_voice_edit", "voice_edit_r8", rank=8, alpha=16.0)
    hf_push(st_e, f"voice/loras/voice_edit_pro_17b_r8/{st_e.name}")
    hf_push(cfg_e, f"voice/loras/voice_edit_pro_17b_r8/{cfg_e.name}")
    detach_decoder_lora(pro_f.thinker)
    print(f"V26_VOICE_WAVE_ALL_DONE elapsed={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
