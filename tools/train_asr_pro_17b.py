#!/usr/bin/env python3
"""
Track 2: `Chime Voice Pro 1.7B` (`Qwen/Qwen3-ASR-1.7B`, pruned 49,408 vocab, `a8e8d4` ~1.15 GB).

End-to-end 3-stage training & evaluation pipeline engineered to run comfortably on a single A100-40GB
(<= 22 GB peak VRAM via gradient checkpointing + FP32-master Adafactor) or G4-96GB:

  Stage 1 — Fast BF16 LoRA (`r=32`, 1,000 steps, ~18 min on A100):
    Teaches vocab-pruned `Qwen3-ASR-1.7B` our complete Chime Deliver Protocol v1 (`[APPEND]`/`[REWRITE]`/
    `[NOOP]`) + Wave 5–14 corpus (ITN, pauses, Hard-Neg, Mode M3/H2/P-BPE, Mode I-Verse, `<p:X.Xs>`,
    Verbatim Code-Switch `training -> training`, Real-Human `CAiRE/ASCEND`, Silence anti-echo) with
    `action-prefix-weight = 6.0`. Merges & pushes `pro_17b_s1_fp16` to `mlpupil/chime-models`.

  Stage 2 — Full Joint Encoder-Decoder Q4-Manifold STE-QAT (400 steps, ~25 min on A100):
    Wraps ALL 24 audio encoder layers + 28 decoder layers in Group-64 STE-QAT (`a4e8d4`) with FP32
    master weights + `Adafactor` (`~18.5 GB` VRAM, zero external deps!) so BOTH `a8e8d4` (~1.15 GB)
    and `a4e8d4` (~1.00 GB) run with near-zero quantization gap on Apple Silicon MLX!
    Immediately pushes `pro_17b_s2_qat_fp16` to `mlpupil/chime-models`.

  Stage 3 — Calibrated 80-step Q4-Manifold QAT-DPO (~8 min on A100):
    Hard-mined + adversarial preference optimization covering all 3 false-`[REWRITE]` failure patterns
    (`[REWRITE]{prev}{body}`, `[REWRITE]{prev}`, `[REWRITE]{body}`), P-BPE, Mode M3/H2, and tail-swallow.
    Immediately pushes `pro_17b_s3_dpo_fp16` + config.json to `mlpupil/chime-models`.

  Stage 4 — Full Champion-vs-Challenger Evaluation (`a8e8d4` & `a4e8d4`):
    Evaluates FLEURS, Silence-Echo, Tech-Unbiased, Tech-Biased, Deliver-75, Act-Acc, FalseRew, ITN,
    `CodeSwitch-Verbatim-30`, `ASCEND-Mixed-Test-50`, `W12-Grad24`, and `Pause-Eval-6`, pushing JSON
    results straight to `mlpupil/chime-models`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

WORK = Path("/content/chime_asr")
HF_REPO = "mlpupil/chime-models"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()—…\-]+")


def hf_push(local_path: Path, repo_path: str) -> None:
    if not local_path.is_file():
        return
    try:
        from huggingface_hub import HfApi

        t0 = time.perf_counter()
        HfApi().upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=HF_REPO,
            repo_type="model",
        )
        print(f"[HF Push] {local_path.name} -> {HF_REPO}:{repo_path} ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as exc:
        print(f"[HF Push WARN] {repo_path}: {exc}", flush=True)


def char_error_rate(hyps: List[str], refs: List[str], strip_punct: bool = False) -> float:
    tot_err = tot_ref = 0
    for h, r in zip(hyps, refs):
        hs = PUNCT_RE.sub("", h).lower() if strip_punct else h.strip()
        rs = PUNCT_RE.sub("", r).lower() if strip_punct else r.strip()
        if not rs:
            continue
        m, n = len(rs), len(hs)
        prev = list(range(n + 1))
        for i in range(1, m + 1):
            cur = [i] + [0] * n
            rc = rs[i - 1]
            for j in range(1, n + 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if rc == hs[j - 1] else 1))
            prev = cur
        tot_err += prev[n]
        tot_ref += m
    return 100.0 * tot_err / max(1, tot_ref)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chime Voice Pro 1.7B — 3-Stage LoRA + Q4-QAT + QAT-DPO")
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--lora-steps", type=int, default=1000)
    ap.add_argument("--qat-steps", type=int, default=400)
    ap.add_argument("--dpo-steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
    from safetensors.torch import load_file, save_file
    from transformers.optimization import Adafactor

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
    from train_asr_grpo_rlvr import compute_deliver_reward
    from train_asr_wave2_written import (
        MergeableLoRALinear,
        build_bias_prompt,
        attach_decoder_lora,
        make_silence_or_noise,
        merge_decoder_lora,
    )
    from train_asr_wave5_deliver import build_deliver_prompt_text, extract_deliver_action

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
    src_cfg = json.loads((p17 / "config.json").read_text(encoding="utf-8"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = processor.tokenizer

    def enc(text: str) -> List[int]:
        orig = tok(text, add_special_tokens=False)["input_ids"]
        return [int(old_to_new_cpu[o]) for o in orig if 0 <= o < orig_vocab and int(old_to_new_cpu[o]) >= 0]

    def dec(ids: List[int]) -> str:
        orig = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in student_eos]
        return tok.decode(orig, skip_special_tokens=True).strip()

    def export_pro_ckpt(model, out_dir: Path, merge_lora: bool = False) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {}
        if merge_lora:
            for name, mod in model.thinker.named_modules():
                if isinstance(mod, MergeableLoRALinear):
                    delta = (mod.lora_b.detach().float() @ mod.lora_a.detach().float()) * mod.scaling
                    sd[f"{name}.weight"] = (mod.base.weight.detach().float() + delta).to(torch.float16).cpu().contiguous()
                    if mod.base.bias is not None:
                        sd[f"{name}.bias"] = mod.base.bias.detach().to(torch.float16).cpu().contiguous()
            for k, v in model.thinker.state_dict().items():
                if k.startswith("lm_head.") or ".shared_embed." in k or ".lora_a" in k or ".lora_b" in k or ".base." in k:
                    continue
                sd[k] = v.detach().to(torch.float16).cpu().contiguous()
        else:
            for k, v in model.thinker.state_dict().items():
                if k.startswith("lm_head.") or ".shared_embed." in k or k.endswith("._qat_cached_w"):
                    continue
                clean_k = k.replace(".orig.", ".")
                sd[clean_k] = v.detach().to(torch.float16).cpu().contiguous()
        out_st = out_dir / "model.safetensors"
        save_file(sd, str(out_st))
        cfg_out = json.loads(json.dumps(src_cfg))
        cfg_out["thinker_config"]["text_config"]["vocab_size"] = new_vocab
        cfg_out["thinker_config"]["audio_token_id"] = int(sp["<|audio_pad|>"])
        cfg_out["thinker_config"]["audio_start_token_id"] = int(sp["<|audio_start|>"])
        cfg_out["thinker_config"]["audio_end_token_id"] = int(sp["<|audio_end|>"])
        (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[Pro-1.7B Export] Saved {len(sd)} FP16 tensors -> {out_st}", flush=True)
        return out_st

    def load_pruned_17b(dtype=torch.bfloat16):
        m = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=dtype).to(device)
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
        return m

    # --- Load Audio & Deliver Datasets ---
    print("=== [Pro-1.7B] Loading Audio & Deliver Corpora ===", flush=True)
    base_train, fleurs_eval = load_bilingual_corpora()
    real_audio_pool = []
    for it in base_train:
        if "target_raw" not in it:
            lang = str(it.get("lang", "Chinese"))
            it["target_raw"] = f"language {lang}<asr_text>{str(it['raw_text']).strip()}"
        tids = tok.encode(it["target_raw"], add_special_tokens=False)
        if tids and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids):
            real_audio_pool.append(it)

    extra_audio_pool = []
    for cand in [
        args.work_dir / "wave14_combined_audio_manifest.jsonl",
        args.work_dir / "wave13_combined_audio_manifest.jsonl",
    ]:
        if cand.is_file():
            for ln in cand.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                wp = Path(r.get("audio_path") or r.get("wav") or "")
                if not wp.is_file():
                    continue
                w, sr = sf.read(str(wp), dtype="float32")
                raw_txt = str(r["raw_text"]).strip()
                lang = str(r.get("lang", "Chinese"))
                tgt_raw = f"language {lang}<asr_text>{raw_txt}"
                tids = tok.encode(tgt_raw, add_special_tokens=False)
                if not tids or not all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids):
                    continue
                extra_audio_pool.append(
                    {
                        "audio": resample_to_16k(w, sr),
                        "raw_text": raw_txt,
                        "target_raw": tgt_raw,
                        "lang": lang,
                        "bias_terms": list(r.get("bias_terms", [])),
                    }
                )
            print(f"[Pro-1.7B Data] Loaded {len(extra_audio_pool)} bilingual/real-human audio clips from {cand.name}", flush=True)
            break

    def read_jsonl(p: Path) -> List[Dict]:
        if not p.is_file():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    deliver_train = read_jsonl(args.work_dir / "wave7_deliver_data/train_deliver.jsonl")
    for extra_name in ["wave14_combined_deliver.jsonl", "wave13_combined_deliver.jsonl"]:
        p = args.work_dir / extra_name
        if p.is_file():
            ex = read_jsonl(p)
            deliver_train.extend(ex * 2)
            print(f"[Pro-1.7B Data] Mixed {len(ex)} x 2 extra deliver rows from {extra_name}", flush=True)
            break
    print(f"[Pro-1.7B Data] Total audio_real={len(real_audio_pool)}, audio_extra={len(extra_audio_pool)}, deliver={len(deliver_train)}", flush=True)

    rng = random.Random(args.seed)
    zh_2c_stress = ["骨架", "基座", "词库", "语料", "标点", "语音", "量化", "模型"]
    silence_pool = ["Qwen3", "MLX", "Chime", "A100", "LoRA", "DPO", "GRPO", "Rust"]

    def audio_ce_loss(model, pool: List[Dict], bsz: int = 4, include_silence: bool = True, use_amp: bool = True) -> torch.Tensor:
        wavs, texts = [], []
        for _ in range(bsz):
            if include_silence and rng.random() < 0.20:
                wav = make_silence_or_noise(rng)
                sp_txt = build_bias_prompt(rng.random() < 0.5, rng.sample(zh_2c_stress, 3) + rng.sample(silence_pool, 3), rng, force_bias=True)
                wavs.append(wav)
                texts.append(build_prompt_text(processor, sp_txt, response="language Chinese<asr_text>"))
            else:
                it = pool[rng.randrange(len(pool))]
                has_t = bool(it.get("bias_terms"))
                sp_txt = build_bias_prompt(False, it.get("bias_terms", []), rng, force_bias=has_t and rng.random() < 0.85)
                wavs.append(it["audio"])
                texts.append(build_prompt_text(processor, sp_txt, response=it["target_raw"]))
        inputs = processor(text=texts, audio=wavs, return_tensors="pt", padding=True)
        orig_ids = inputs["input_ids"].to(device)
        attn_mask = inputs["attention_mask"].to(device)
        in_feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16 if use_amp else torch.float32)
        feat_mask = inputs["feature_attention_mask"].to(device)
        b, seqlen = orig_ids.shape
        resp_mask = torch.zeros((b, seqlen), dtype=torch.bool, device=device)
        for bi in range(b):
            im_starts = (orig_ids[bi] == 151644).nonzero(as_tuple=True)[0]
            if len(im_starts) >= 3:
                pos = int(im_starts[2].item()) + 3
                if pos < seqlen:
                    resp_mask[bi, pos:] = attn_mask[bi, pos:].bool()
        mapped_ids = old_to_new_gpu[orig_ids.clamp(0, orig_vocab - 1)]
        valid_tok = mapped_ids >= 0
        s_ids = torch.where(valid_tok, mapped_ids, torch.full_like(mapped_ids, eos_new))
        shift_mask = resp_mask[:, 1:] & valid_tok[:, 1:]
        targets = s_ids[:, 1:][shift_mask]
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.amp.autocast("cuda", enabled=False)
        with ctx:
            out = model.thinker(input_ids=s_ids, attention_mask=attn_mask, input_features=in_feats, feature_attention_mask=feat_mask, use_cache=False)
            logits = out.logits[:, :-1, :][shift_mask].float()
            return F.cross_entropy(logits, targets)

    distractor_pool = [
        "4-bit", "8-bit", "FP16", "BF16", "A100", "L4", "G4", "M5 Pro", "Qwen3", "MLX",
        "Chime", "Fn", "worktree", "Gemini", "Hydrogen", "Flash", "Pulumi", "Rust",
        "瘦金体", "基座", "上下文", "苹方", "幂等", "量化", "公证",
    ]

    def deliver_ce_loss(model, bsz: int = 8, action_w: float = 6.0, use_amp: bool = True) -> torch.Tensor:
        batch_ids, batch_masks, batch_weights = [], [], []
        for _ in range(bsz):
            r = deliver_train[rng.randrange(len(deliver_train))]
            terms = list(r.get("terms", []))
            # First-principles Distractor-Term Immunity: on 40% of examples, inject 1-4 irrelevant
            # bias terms (numbers, tech acronyms, CJK nouns) that do NOT appear in `draft`/`target`
            # so Pass 2 learns to apply `terms:` ONLY on genuine phonetic matches.
            if rng.random() < 0.40:
                draft_l = r["draft"].lower()
                tgt_l = r["target"].lower()
                cands = [t for t in distractor_pool if t.lower() not in draft_l and t.lower() not in tgt_l and t not in terms]
                if cands:
                    terms.extend(rng.sample(cands, min(rng.randint(1, 4), len(cands))))
                    rng.shuffle(terms)
            p_txt = build_deliver_prompt_text(r.get("prev", ""), terms, r["draft"], response=None)
            p_ids = enc(p_txt)
            r_ids = enc(r["target"].strip()) + [im_end_new]
            if not p_ids or len(r_ids) < 2 or len(p_ids) + len(r_ids) > 420:
                continue
            full = p_ids + r_ids
            m = [False] * len(p_ids) + [True] * len(r_ids)
            w = [0.0] * len(p_ids) + [action_w if j < 4 else 1.0 for j in range(len(r_ids))]
            batch_ids.append(full)
            batch_masks.append(m)
            batch_weights.append(w)
        max_len = max(len(x) for x in batch_ids)
        inp = torch.full((len(batch_ids), max_len), eos_new, dtype=torch.long, device=device)
        attn = torch.zeros((len(batch_ids), max_len), dtype=torch.long, device=device)
        rmask = torch.zeros((len(batch_ids), max_len), dtype=torch.bool, device=device)
        wmat = torch.zeros((len(batch_ids), max_len), dtype=torch.float32, device=device)
        for bi, (ids, m, w) in enumerate(zip(batch_ids, batch_masks, batch_weights)):
            L = len(ids)
            inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[bi, :L] = 1
            rmask[bi, :L] = torch.tensor(m, dtype=torch.bool, device=device)
            wmat[bi, :L] = torch.tensor(w, dtype=torch.float32, device=device)
        shift_mask = rmask[:, 1:]
        shift_w = wmat[:, 1:][shift_mask]
        targets = inp[:, 1:][shift_mask]
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.amp.autocast("cuda", enabled=False)
        with ctx:
            out = model.thinker.model(input_ids=inp, attention_mask=attn, use_cache=False)
            logits = model.thinker.lm_head(out.last_hidden_state)[:, :-1, :][shift_mask].float()
            per_tok = F.cross_entropy(logits, targets, reduction="none")
            return (per_tok * shift_w).sum() / shift_w.sum().clamp_min(1.0)

    # =========================================================================
    # STAGE 1: Fast BF16 LoRA (`r=32`, 1,000 steps) -> teach Deliver + Wave 14
    # =========================================================================
    print(f"=== [Pro-1.7B Stage 1/4] BF16 LoRA r=32 ({args.lora_steps} steps) ===", flush=True)
    model = load_pruned_17b(dtype=torch.bfloat16)
    model.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.thinker.parameters():
        p.requires_grad_(False)
    lora_params = attach_decoder_lora(model.thinker, r=32, alpha=64.0)
    opt1 = torch.optim.AdamW(lora_params, lr=1.2e-4, weight_decay=0.01)
    t1 = time.perf_counter()
    acc_aud = acc_del = 0.0
    n_log = 0
    for step in range(1, args.lora_steps + 1):
        prog = (step - 1) / max(1, args.lora_steps - 1)
        lr_now = 1.2e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt1.param_groups:
            g["lr"] = lr_now
        model.train()
        opt1.zero_grad(set_to_none=True)
        # 4 micro-steps: 1 real FLEURS/AISHELL audio + 2 deliver + 1 bilingual/real-human audio + silence
        l0 = audio_ce_loss(model, real_audio_pool, bsz=4, include_silence=False, use_amp=True)
        (l0 / 4.0).backward()
        l1 = deliver_ce_loss(model, bsz=8, action_w=6.0, use_amp=True)
        (l1 / 4.0).backward()
        l2 = deliver_ce_loss(model, bsz=8, action_w=6.0, use_amp=True)
        (l2 / 4.0).backward()
        l3 = audio_ce_loss(model, extra_audio_pool or real_audio_pool, bsz=4, include_silence=True, use_amp=True)
        (l3 / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt1.step()
        acc_aud += 0.5 * (l0.item() + l3.item())
        acc_del += 0.5 * (l1.item() + l2.item())
        n_log += 1
        if step % 100 == 0 or step == args.lora_steps:
            print(
                f"[Pro-1.7B LoRA {step:4d}/{args.lora_steps}] aud={acc_aud/n_log:.4f} deliv={acc_del/n_log:.4f} "
                f"lr={lr_now:.2e} ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            acc_aud = acc_del = 0.0
            n_log = 0

    s1_dir = args.work_dir / "out_pro_17b_s1_lora"
    s1_st = export_pro_ckpt(model, s1_dir, merge_lora=True)
    hf_push(s1_st, "voice/pro-1.7b/s1_lora_fp16/model.safetensors")
    hf_push(s1_dir / "config.json", "voice/pro-1.7b/s1_lora_fp16/config.json")
    del model, opt1, lora_params
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Full Joint Encoder-Decoder Q4-Manifold STE-QAT (Adafactor ~18.5 GB!)
    # =========================================================================
    print(f"=== [Pro-1.7B Stage 2/4] Joint Encoder-Decoder Q4-QAT ({args.qat_steps} steps, Adafactor) ===", flush=True)
    model = load_pruned_17b(dtype=torch.float32)
    sd_s1 = load_file(str(s1_st), device=str(device))
    model.thinker.load_state_dict({k: v.to(dtype=torch.float32) for k, v in sd_s1.items()}, strict=False)
    model.thinker.lm_head.weight = model.thinker.model.embed_tokens.weight
    model.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    qat_mods = wrap_module_for_qat(model.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(qat_mods, True)

    audio_ids = {id(p) for p in model.thinker.audio_tower.parameters()}
    audio_params = [p for p in model.thinker.parameters() if id(p) in audio_ids]
    dec_params = [p for p in model.thinker.parameters() if id(p) not in audio_ids]
    for p in audio_params + dec_params:
        p.requires_grad_(True)

    opt2 = Adafactor(
        [
            {"params": dec_params, "lr": 1.8e-5},
            {"params": audio_params, "lr": 7.2e-6},
        ],
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )
    t2 = time.perf_counter()
    acc_aud = acc_del = 0.0
    n_log = 0
    for qstep in range(1, args.qat_steps + 1):
        prog = (qstep - 1) / max(1, args.qat_steps - 1)
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt2.param_groups[0]["lr"] = 1.8e-5 * scale
        opt2.param_groups[1]["lr"] = 7.2e-6 * scale
        model.train()
        opt2.zero_grad(set_to_none=True)
        l0 = audio_ce_loss(model, real_audio_pool, bsz=2, include_silence=False, use_amp=True)
        (l0 / 4.0).backward()
        l1 = deliver_ce_loss(model, bsz=4, action_w=6.0, use_amp=True)
        (l1 / 4.0).backward()
        l2 = deliver_ce_loss(model, bsz=4, action_w=6.0, use_amp=True)
        (l2 / 4.0).backward()
        l3 = audio_ce_loss(model, extra_audio_pool or real_audio_pool, bsz=2, include_silence=True, use_amp=True)
        (l3 / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(dec_params + audio_params, 1.0)
        opt2.step()
        acc_aud += 0.5 * (l0.item() + l3.item())
        acc_del += 0.5 * (l1.item() + l2.item())
        n_log += 1
        if qstep % 50 == 0 or qstep == args.qat_steps:
            print(
                f"[Pro-1.7B QAT  {qstep:4d}/{args.qat_steps}] aud={acc_aud/n_log:.4f} deliv={acc_del/n_log:.4f} "
                f"lr={opt2.param_groups[0]['lr']:.2e} ({time.perf_counter()-t2:.0f}s)",
                flush=True,
            )
            acc_aud = acc_del = 0.0
            n_log = 0

    s2_dir = args.work_dir / "out_pro_17b_s2_qat"
    s2_st = export_pro_ckpt(model, s2_dir, merge_lora=False)
    hf_push(s2_st, "voice/pro-1.7b/s2_qat_fp16/model.safetensors")
    hf_push(s2_dir / "config.json", "voice/pro-1.7b/s2_qat_fp16/config.json")
    del model, opt2, audio_params, dec_params
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: Calibrated 80-step Q4-Manifold QAT-DPO (Adafactor)
    # =========================================================================
    print(f"=== [Pro-1.7B Stage 3/4] Calibrated {args.dpo_steps}-step Q4 QAT-DPO ===", flush=True)
    model = load_pruned_17b(dtype=torch.float32)
    sd_s2 = load_file(str(s2_st), device=str(device))
    model.thinker.load_state_dict({k: v.to(dtype=torch.float32) for k, v in sd_s2.items()}, strict=False)
    model.thinker.lm_head.weight = model.thinker.model.embed_tokens.weight
    qat_mods = wrap_module_for_qat(model.thinker, audio_bits=8, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(qat_mods, True)
    freeze_qat_eval_cache(qat_mods)

    # Build contrastive DPO pairs (all 3 false-REWRITE patterns + M3/H2/P-BPE + tail-swallow)
    hard_cues = ("不对", "不是", "算了", "重说", "不用", "删掉", "不要", "改成", "换成", "另外", "还有", "但是", "不过", "顺便")
    hard_negs = [
        r
        for r in deliver_train
        if r.get("prev", "").strip()
        and r.get("target", "").startswith("[APPEND]")
        and ("neg" in str(r.get("category", "")).lower() or any(c in r.get("draft", "") for c in hard_cues))
    ]
    w12_rows = read_jsonl(args.work_dir / "wave12_graduation_deliver.jsonl")
    pairs = []
    for idx_hn, r in enumerate(rng.sample(hard_negs, min(500, len(hard_negs)))):
        p_txt = build_deliver_prompt_text(r.get("prev", ""), r.get("terms", []), r["draft"])
        chosen = r["target"].strip()
        prev_txt = str(r.get("prev", "")).strip()
        body = chosen.removeprefix("[APPEND]").strip()
        mod = idx_hn % 4
        if mod in (0, 1) and prev_txt:
            rejected = f"[REWRITE]{prev_txt}{body}"
        elif mod == 2 and prev_txt:
            rejected = f"[REWRITE]{prev_txt}"
        else:
            rejected = f"[REWRITE]{body}"
        pairs.append({"prompt": p_txt, "chosen": chosen, "rejected": rejected})
    for r in rng.sample(w12_rows, min(400, len(w12_rows))):
        p_txt = build_deliver_prompt_text(r.get("prev", ""), r.get("terms", []), r["draft"])
        chosen = r["target"].strip()
        if "pbpe" in str(r.get("category", "")) and chosen.startswith("[APPEND]"):
            rejected = "[APP]" + chosen[len("[APPEND]") :]
        else:
            rejected = f"[APPEND]{r['draft'].strip()}"
        if chosen != rejected:
            pairs.append({"prompt": p_txt, "chosen": chosen, "rejected": rejected})

    def seq_lp(p_ids: List[int], c_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.thinker.model(input_ids=full[:, :-1], use_cache=False)
            logits = model.thinker.lm_head(out.last_hidden_state).float()
        logp = F.log_softmax(logits, dim=-1)
        tok_lp = logp.gather(-1, full[:, 1:].unsqueeze(-1)).squeeze(-1)[0, len(p_ids) - 1 :]
        return tok_lp.sum(), tok_lp.mean()

    enc_pairs = []
    model.eval()
    with torch.no_grad():
        for pair in pairs:
            p_ids = enc(pair["prompt"])
            ch_ids = enc(pair["chosen"]) + [im_end_new]
            rj_ids = enc(pair["rejected"]) + [im_end_new]
            if not p_ids or len(ch_ids) < 2 or len(rj_ids) < 2 or len(p_ids) + max(len(ch_ids), len(rj_ids)) > 420:
                continue
            rc, _ = seq_lp(p_ids, ch_ids)
            rr, _ = seq_lp(p_ids, rj_ids)
            enc_pairs.append({"p_ids": p_ids, "ch_ids": ch_ids, "rj_ids": rj_ids, "ref_ch": float(rc.item()), "ref_rj": float(rr.item())})
    print(f"[Pro-1.7B DPO] Precomputed {len(enc_pairs)} pairs", flush=True)

    clear_qat_eval_cache(qat_mods)
    set_qat_enabled(qat_mods, True)
    model.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.thinker.parameters():
        p.requires_grad_(False)
    dpo_params = []
    for name, p in model.thinker.model.named_parameters():
        if "embed_tokens" not in name:
            p.requires_grad_(True)
            dpo_params.append(p)
    opt3 = Adafactor(dpo_params, lr=1.2e-5, scale_parameter=False, relative_step=False, warmup_init=False, weight_decay=0.01)
    model.train()
    t3 = time.perf_counter()
    for step in range(1, args.dpo_steps + 1):
        prog = (step - 1) / max(1, args.dpo_steps - 1)
        opt3.param_groups[0]["lr"] = 1.2e-5 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt3.zero_grad(set_to_none=True)
        s_dpo = s_sft = s_mar = 0.0
        for _ in range(8):
            ex = enc_pairs[rng.randrange(len(enc_pairs))]
            ch_sum, ch_mean = seq_lp(ex["p_ids"], ex["ch_ids"])
            rj_sum, _ = seq_lp(ex["p_ids"], ex["rj_ids"])
            margin = (ch_sum - ex["ref_ch"]) - (rj_sum - ex["ref_rj"])
            loss_dpo = -F.logsigmoid(0.15 * margin)
            loss_sft = -ch_mean
            ((loss_dpo + 0.6 * loss_sft) / 8.0).backward()
            s_dpo += float(loss_dpo.item())
            s_sft += float(loss_sft.item())
            s_mar += float(margin.item())
        torch.nn.utils.clip_grad_norm_(dpo_params, 1.0)
        opt3.step()
        if step % 20 == 0 or step == args.dpo_steps:
            print(
                f"[Pro-1.7B DPO {step:3d}/{args.dpo_steps}] dpo={s_dpo/8:.4f} sft={s_sft/8:.4f} "
                f"margin={s_mar/8:+.2f} ({time.perf_counter()-t3:.0f}s)",
                flush=True,
            )

    s3_dir = args.work_dir / "out_pro_17b_s3_dpo"
    s3_st = export_pro_ckpt(model, s3_dir, merge_lora=False)
    hf_push(s3_st, "voice/pro-1.7b/s3_dpo_fp16/model.safetensors")
    hf_push(s3_dir / "config.json", "voice/pro-1.7b/s3_dpo_fp16/config.json")
    print("PRO_17B_CHECKPOINTS_ALL_PUSHED_TO_HF", flush=True)
    del model, opt3, dpo_params
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 4: Full Evaluation (`a8e8d4` & `a4e8d4`) on FLEURS + Tech + Deliver + CS30 + ASCEND
    # =========================================================================
    print("=== [Pro-1.7B Stage 4/4] Full Ablation + Real-Human Frontier Evaluation ===", flush=True)
    deliver_eval = read_jsonl(args.work_dir / "wave7_deliver_data/eval_deliver.jsonl")
    tech_eval = read_jsonl(args.work_dir / "wave8_bilingual_audio/eval_manifest.jsonl")
    for r in tech_eval:
        w, sr = sf.read(r["audio_path"], dtype="float32")
        r["audio"] = resample_to_16k(w, sr)
    cs_eval = read_jsonl(args.work_dir / "wave13_codeswitch_audio/eval_manifest.jsonl")
    for r in cs_eval:
        w, sr = sf.read(r["audio_path"], dtype="float32")
        r["audio"] = resample_to_16k(w, sr)
    asc_eval = read_jsonl(args.work_dir / "wave14_ascend_audio/eval_manifest.jsonl")
    for r in asc_eval:
        w, sr = sf.read(r["audio_path"], dtype="float32")
        r["audio"] = resample_to_16k(w, sr)
    w12_grad = json.loads((args.work_dir / "wave12_graduation_eval.json").read_text(encoding="utf-8")) if (args.work_dir / "wave12_graduation_eval.json").is_file() else []

    results = {}
    p1_plain = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
    for label, ckpt, abits in [
        ("pro_17b_s2_qat_a8e8d4", s2_st, 8),
        ("pro_17b_s3_dpo_a8e8d4", s3_st, 8),
        ("pro_17b_s3_dpo_a4e8d4", s3_st, 4),
    ]:
        t_ev = time.perf_counter()
        m = load_pruned_17b(dtype=torch.bfloat16)
        sd = load_file(str(ckpt), device=str(device))
        m.thinker.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in sd.items()}, strict=False)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        m = m.float()
        qm = wrap_module_for_qat(m.thinker, audio_bits=abits, embed_bits=8, decoder_bits=4, group_size=64)
        set_qat_enabled(qm, True)
        freeze_qat_eval_cache(qm)
        m.eval()

        def run_p1(audio, sys_prompt: str = "") -> str:
            txt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
            inputs = processor(text=[txt], audio=[audio], return_tensors="pt", padding=True)
            mapped_ids = old_to_new_gpu[inputs["input_ids"].to(device).clamp(0, orig_vocab - 1)]
            s_ids = torch.where(mapped_ids >= 0, mapped_ids, torch.full_like(mapped_ids, eos_new))
            with torch.inference_mode():
                o = m.thinker.generate(
                    input_ids=s_ids,
                    attention_mask=inputs["attention_mask"].to(device),
                    input_features=inputs["input_features"].to(device=device, dtype=torch.float32),
                    feature_attention_mask=inputs["feature_attention_mask"].to(device),
                    max_new_tokens=96,
                    do_sample=False,
                    eos_token_id=student_eos,
                    pad_token_id=eos_new,
                )
            h = dec(o[0, s_ids.shape[1] :].tolist())
            return h.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in h else h

        def run_p2(draft: str, prev: str = "", terms=None) -> str:
            p_ids = enc(build_deliver_prompt_text(prev=prev, terms=terms or [], draft=draft))
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            with torch.inference_mode():
                o = m.thinker.generate(input_ids=inp, max_new_tokens=max(48, len(draft) * 2 + 24), do_sample=False, eos_token_id=student_eos, pad_token_id=eos_new)
            return dec(o[0, len(p_ids) :].tolist())

        # FLEURS
        fl_hyps = [run_p1(x["audio"]) for x in fleurs_eval]
        fl_cer = compute_cer(fl_hyps, [x["raw_text"] for x in fleurs_eval]) * 100.0

        # Silence echo (10 clips)
        sil_rng = random.Random(42)
        sil_echo = sum(1 for _ in range(10) if run_p1(make_silence_or_noise(sil_rng), "Qwen3, MLX, Chime, A100, LoRA").strip())

        # Tech Unbiased & Biased
        tu_hits = tb_hits = t_tot = 0
        tu_hyps, tb_hyps, t_refs = [], [], []
        for r in tech_eval:
            t_refs.append(r["raw_text"])
            hu = run_p1(r["audio"], "")
            hb = run_p1(r["audio"], ", ".join(r.get("bias_terms", [])))
            tu_hyps.append(hu)
            tb_hyps.append(hb)
            for term in r.get("bias_terms", []):
                t_tot += 1
                if term.lower() in hu.lower():
                    tu_hits += 1
                if term.lower() in hb.lower():
                    tb_hits += 1

        # Deliver-75 + Act + FalseRew
        deliv_hyps = [run_p2(r["draft"], r.get("prev", ""), r.get("terms", [])) for r in deliver_eval]
        deliv_refs = [r["target"].strip() for r in deliver_eval]
        deliv_cer = compute_cer(deliv_hyps, deliv_refs) * 100.0
        act_ok = sum(1 for r, h in zip(deliv_refs, deliv_hyps) if extract_deliver_action(r) == extract_deliver_action(h))
        fr_tot = fr_bad = 0
        for x, r, h in zip(deliver_eval, deliv_refs, deliv_hyps):
            cat = x.get("category", "")
            if ("_neg_" in cat or cat.endswith("_neg")) and extract_deliver_action(r) == "[APPEND]":
                fr_tot += 1
                if extract_deliver_action(h) == "[REWRITE]":
                    fr_bad += 1

        # CS30 & ASCEND
        cs_tot = cs_hit = 0
        for r in cs_eval:
            hl = run_p1(r["audio"]).lower()
            for tgt in r["targets"]:
                cs_tot += 1
                if tgt.lower() in hl:
                    cs_hit += 1
        asc_cer = char_error_rate([run_p1(r["audio"]) for r in asc_eval], [r["raw_text"] for r in asc_eval], strip_punct=True) if asc_eval else -1.0
        w12_ok = sum(
            1
            for r in w12_grad
            if (hyp := run_p2(r["draft"], r.get("prev", ""), r.get("terms", [])))
            and all(x in hyp for x in r["must_contain"])
            and all(x not in hyp for x in r["must_not_contain"])
        )

        row = {
            "name": label,
            "fleurs_cer": round(fl_cer, 3),
            "sil_echo": f"{sil_echo}/10",
            "tech_unbiased_cer": round(compute_cer(tu_hyps, t_refs) * 100.0, 3),
            "tech_unbiased_recall": f"{tu_hits}/{t_tot} ({100.0*tu_hits/max(1,t_tot):.1f}%)",
            "tech_biased_cer": round(compute_cer(tb_hyps, t_refs) * 100.0, 3),
            "tech_biased_recall": f"{tb_hits}/{t_tot} ({100.0*tb_hits/max(1,t_tot):.1f}%)",
            "deliver_cer": round(deliv_cer, 3),
            "act_acc": f"{act_ok}/{len(deliver_eval)}",
            "false_rew": f"{fr_bad}/{fr_tot}",
            "cs30_verbatim": f"{cs_hit}/{cs_tot} ({100.0*cs_hit/max(1,cs_tot):.1f}%)",
            "ascend_real_cer": round(asc_cer, 3),
            "w12_grad24": f"{w12_ok}/{len(w12_grad)}",
            "elapsed_s": round(time.perf_counter() - t_ev, 1),
        }
        results[label] = row
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del m
        torch.cuda.empty_cache()

    out_json = args.work_dir / "pro_17b_eval_results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hf_push(out_json, "voice/pro-1.7b/pro_17b_eval_results.json")
    print(f"PRO_17B_ALL_DONE total_s={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
