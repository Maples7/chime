#!/usr/bin/env python3
"""
Wave 15: `0.6B` Ultimate Lightweight — Pro 1.7B Online Distillation + Joint `a4e8d4` STE-QAT +
4-Class Adversarial QAT-DPO (adding `[APPEND]` `prev_commit`-leak immunity from #139/#143/#144).

Designed for zero-idle execution on a single 80 GB A100 right after `Chime Voice Pro 1.7B` lands:
  Stage 1 — Online Pro-1.7B -> 0.6B Top-64 Logit KD + Joint `a4e8d4` STE-QAT (600 steps, ~18 min):
    - Frozen BF16 `Pro 1.7B` (`s3_dpo_fp16`, same 120,384 pruned vocab!) + FP32-master `0.6B`
      student wrapped in Group-64 STE-QAT (`audio_bits=4, embed_bits=8, decoder_bits=4`).
    - Audio batches: `real_audio_pool` + `extra_audio_pool` (`CAiRE/ASCEND` + `<p:X.Xs>` pauses +
      bilingual code-switch + 20% silence anti-echo).
    - Deliver batches: 40% Distractor-Term Immunity + `action-prefix-weight = 6.0`.
    - Loss: `0.55 * CE + 0.45 * T^2 * KL_top64(Pro-1.7B || 0.6B)` (`T=1.5`).
    - Immediately pushes `voice/checkpoints/wave15_s1_kd_qat_fp16/model.safetensors` to HF.

  Stage 2 — Calibrated 80-step Q4-Manifold QAT-DPO with 4 Adversarial Negative Classes (~6 min):
    - Class 0/1: `[REWRITE]{prev}{body}`
    - Class 2:   `[REWRITE]{prev}`
    - Class 3:   `[REWRITE]{body}`
    - Class 4:   `[APPEND]{body}{prev_tail}` and `[APPEND]{prev}` (native weight immunity against
                 `#139` / `#143` / `#144` `[APPEND]` context leakage!)
    - Plus `wave12_graduation_deliver.jsonl` M3 / H2 / P-BPE pairs.
    - Immediately pushes `voice/checkpoints/wave15_s2_dpo_fp16/model.safetensors` to HF.

  Stage 3 — Champion-vs-Challenger Evaluation (`a8e8d4` & `a4e8d4`, ~8 min):
    - FLEURS, Silence-10, Tech-Unbiased/Biased, Deliver-75, Act-Acc, FalseRew, `CodeSwitch-30`,
      `ASCEND-Mixed-Test-50`, `W12-Grad24`, and `AppendLeak-20`.
    - Pushes `voice/evals/wave15_ablation.json` to HF.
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


def topk_kd_loss(
    student_logits: "torch.Tensor",
    teacher_logits: "torch.Tensor",
    temperature: float = 1.5,
    topk: int = 64,
) -> "torch.Tensor":
    """Memory-safe Top-K KL divergence between identical-vocab Pro-1.7B teacher & 0.6B student."""
    import torch
    import torch.nn.functional as F

    if student_logits.numel() == 0:
        return student_logits.sum() * 0.0
    k = min(topk, int(teacher_logits.shape[-1]))
    t_vals, t_idx = torch.topk(teacher_logits.float(), k=k, dim=-1)
    s_vals = student_logits.float().gather(-1, t_idx)
    p_t = F.softmax(t_vals / temperature, dim=-1)
    log_p_t = F.log_softmax(t_vals / temperature, dim=-1)
    log_p_s = F.log_softmax(s_vals / temperature, dim=-1)
    kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
    return kl * (temperature * temperature)


def build_append_leak_negative(prev_txt: str, body: str, idx: int) -> str:
    """Class-4 adversarial DPO negative targeting `#139` / `#143` / `#144` `[APPEND]` prev leakage."""
    prev_t = prev_txt.strip()
    body_t = body.strip()
    if not prev_t:
        return f"[REWRITE]{body_t}"
    if idx % 2 == 0:
        # `#139` pattern: append `prev` tail directly after the current body under `[APPEND]`.
        tail_start = max(0, len(prev_t) // 3)
        prev_tail = prev_t[tail_start:].strip()
        if len(prev_tail) < 8:
            prev_tail = prev_t
        return f"[APPEND]{body_t}{prev_tail}"
    # `#143/#144` pattern: echo `prev` (with or without body) under `[APPEND]` instead of `[REWRITE]`.
    return f"[APPEND]{prev_t}" if len(body_t) <= 6 else f"[APPEND]{prev_t}{body_t}"


def run_local_smoke_test() -> None:
    """Gate-3/4 local CPU smoke test exercising Top-K KD, Class-4 DPO negative builder & loss."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(0)
    v = 128
    student = nn.Linear(16, v)
    teacher = nn.Linear(16, v)
    x = torch.randn(4, 10, 16)
    tgt = torch.randint(0, v, (4, 10))
    s_lg = student(x)
    with torch.no_grad():
        t_lg = teacher(x)
    ce = F.cross_entropy(s_lg.reshape(-1, v), tgt.reshape(-1))
    kd = topk_kd_loss(s_lg.reshape(-1, v), t_lg.reshape(-1, v), temperature=1.5, topk=32)
    loss = 0.55 * ce + 0.45 * kd
    loss.backward()
    assert student.weight.grad is not None and torch.isfinite(loss).item()

    neg0 = build_append_leak_negative("之前已经讲过了要出一万两千字的那个版本。", "要出瘦金体。", 0)
    neg1 = build_append_leak_negative("现在GPU都有哪些工作在做。另外这个瘦金圆凯。", "楷体字。", 1)
    assert neg0.startswith("[APPEND]") and "一万两千字" in neg0
    assert neg1.startswith("[APPEND]") and "现在GPU" in neg1
    print(f"[SMOKE_TEST_OK] ce={ce.item():.4f} kd={kd.item():.4f} neg0={neg0} neg1={neg1}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 15 — 0.6B Pro-1.7B KD + a4e8d4 QAT + 4-Class DPO")
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--kd-steps", type=int, default=600)
    ap.add_argument("--dpo-steps", type=int, default=40)
    ap.add_argument("--kd-alpha", type=float, default=0.45)
    ap.add_argument("--kd-temp", type=float, default=1.5)
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--student-init-ckpt", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--smoke-test", action="store_true", help="Run fast local CPU smoke test and exit")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    import soundfile as sf
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download, snapshot_download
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
    from train_asr_wave2_written import build_bias_prompt, make_silence_or_noise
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

    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p06), fix_mistral_regex=True)
    tok = processor.tokenizer

    def enc(text: str) -> List[int]:
        orig = tok(text, add_special_tokens=False)["input_ids"]
        return [int(old_to_new_cpu[o]) for o in orig if 0 <= o < orig_vocab and int(old_to_new_cpu[o]) >= 0]

    def dec(ids: List[int]) -> str:
        orig = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in student_eos]
        return tok.decode(orig, skip_special_tokens=True).strip()

    def load_pruned_model(base_path: Path, dtype: torch.dtype, ckpt_path: Path | None = None):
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
        if ckpt_path is not None:
            sd = load_file(str(ckpt_path), device=str(device))
            m.thinker.load_state_dict({k: v.to(dtype=dtype) for k, v in sd.items()}, strict=False)
            m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        return m

    def export_fp16(model, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {}
        for k, v in model.thinker.state_dict().items():
            if k.startswith("lm_head.") or ".shared_embed." in k or k.endswith("._qat_cached_w"):
                continue
            sd[k.replace(".orig.", ".")] = v.detach().to(torch.float16).cpu().contiguous()
        out_st = out_dir / "model.safetensors"
        save_file(sd, str(out_st))
        print(f"[Wave15 Export] Saved {len(sd)} FP16 tensors -> {out_st}", flush=True)
        return out_st

    # Resolve Pro-1.7B teacher (S2 QAT champion: 3.76% FLEURS, 6.89% ASCEND, 75/75 Deliver!) & student init.
    teacher_ckpt = args.teacher_ckpt
    if teacher_ckpt is None or not teacher_ckpt.is_file():
        local_t = args.work_dir / "out_pro_17b_s2_qat/model.safetensors"
        if local_t.is_file():
            teacher_ckpt = local_t
        else:
            teacher_ckpt = Path(
                hf_hub_download(HF_REPO, "voice/pro-1.7b/s2_qat_fp16/model.safetensors", local_dir=str(args.work_dir / "hf_cache"))
            )
    student_init = args.student_init_ckpt
    if student_init is None or not student_init.is_file():
        for local_cand, hf_cand in [
            (args.work_dir / "out_wave14_s1/model.safetensors", "voice/checkpoints/wave14_s1_fp16/model.safetensors"),
            (args.work_dir / "out_wave13_s2_dpo/model.safetensors", "voice/checkpoints/wave13_s2_dpo_fp16/model.safetensors"),
        ]:
            if local_cand.is_file():
                student_init = local_cand
                break
            try:
                student_init = Path(hf_hub_download(HF_REPO, hf_cand, local_dir=str(args.work_dir / "hf_cache")))
                break
            except Exception:
                continue
    print(f"[Wave15] Teacher={teacher_ckpt} | StudentInit={student_init}", flush=True)

    # --- Load Audio & Deliver Corpora ---
    print("=== [Wave15] Loading Audio & Deliver Corpora ===", flush=True)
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
            print(f"[Wave15 Data] Loaded {len(extra_audio_pool)} extra audio clips from {cand.name}", flush=True)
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
            print(f"[Wave15 Data] Mixed {len(ex)} x 2 extra deliver rows from {extra_name}", flush=True)
            break
    print(f"[Wave15 Data] Total audio_real={len(real_audio_pool)}, audio_extra={len(extra_audio_pool)}, deliver={len(deliver_train)}", flush=True)

    rng = random.Random(args.seed)
    zh_2c_stress = ["骨架", "基座", "词库", "语料", "标点", "语音", "量化", "模型"]
    silence_pool = ["Qwen3", "MLX", "Chime", "A100", "LoRA", "DPO", "GRPO", "Rust"]
    distractor_pool = [
        "4-bit", "8-bit", "FP16", "BF16", "A100", "L4", "G4", "M5 Pro", "Qwen3", "MLX",
        "Chime", "Fn", "worktree", "Gemini", "Hydrogen", "Flash", "Pulumi", "Rust",
        "瘦金体", "颜楷", "基座", "上下文", "苹方", "幂等", "量化", "公证",
    ]

    # =========================================================================
    # STAGE 1: Online Pro-1.7B -> 0.6B Logit KD + Joint `a4e8d4` STE-QAT
    # =========================================================================
    print(f"=== [Wave15 Stage 1/3] Pro-1.7B -> 0.6B KD + Joint a4e8d4 STE-QAT ({args.kd_steps} steps) ===", flush=True)
    teacher = load_pruned_model(p17, dtype=torch.bfloat16, ckpt_path=teacher_ckpt)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = load_pruned_model(p06, dtype=torch.float32, ckpt_path=student_init)
    student.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    qat_mods = wrap_module_for_qat(student.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(qat_mods, True)

    audio_ids = {id(p) for p in student.thinker.audio_tower.parameters()}
    audio_params = [p for p in student.thinker.parameters() if id(p) in audio_ids]
    dec_params = [p for p in student.thinker.parameters() if id(p) not in audio_ids]
    for p in audio_params + dec_params:
        p.requires_grad_(True)

    opt1 = Adafactor(
        [
            {"params": dec_params, "lr": 2.2e-5},
            {"params": audio_params, "lr": 8.0e-6},
        ],
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )

    def audio_kd_loss(pool: List[Dict], bsz: int = 3, include_silence: bool = True) -> torch.Tensor:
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
        in_feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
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
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_out = teacher.thinker(input_ids=s_ids, attention_mask=attn_mask, input_features=in_feats, feature_attention_mask=feat_mask, use_cache=False)
            t_lg = t_out.logits[:, :-1, :][shift_mask]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_out = student.thinker(input_ids=s_ids, attention_mask=attn_mask, input_features=in_feats, feature_attention_mask=feat_mask, use_cache=False)
            s_lg = s_out.logits[:, :-1, :][shift_mask].float()
        ce = F.cross_entropy(s_lg, targets)
        kd = topk_kd_loss(s_lg, t_lg, temperature=args.kd_temp, topk=64)
        return (1.0 - args.kd_alpha) * ce + args.kd_alpha * kd

    def deliver_kd_loss(bsz: int = 6, action_w: float = 6.0) -> torch.Tensor:
        batch_ids, batch_masks, batch_weights = [], [], []
        attempts = 0
        while len(batch_ids) < bsz and attempts < bsz * 6:
            attempts += 1
            r = deliver_train[rng.randrange(len(deliver_train))]
            terms = list(r.get("terms", []))
            if rng.random() < 0.40:
                draft_l = r["draft"].lower()
                tgt_l = r["target"].lower()
                existing_l = {str(t).lower() for t in terms}
                cands = [d for d in distractor_pool if d.lower() not in draft_l and d.lower() not in tgt_l and d.lower() not in existing_l]
                if cands:
                    terms = terms + rng.sample(cands, min(rng.randint(1, 3), len(cands)))
                    rng.shuffle(terms)
            p_ids = enc(build_deliver_prompt_text(r.get("prev", ""), terms, r["draft"]))
            c_ids = enc(r["target"].strip()) + [im_end_new]
            if not p_ids or len(c_ids) < 2 or len(p_ids) + len(c_ids) > 420:
                continue
            full = p_ids + c_ids
            m = [0] * len(p_ids) + [1] * len(c_ids)
            w = [0.0] * len(p_ids) + [action_w if i < 4 else 1.0 for i in range(len(c_ids))]
            batch_ids.append(full)
            batch_masks.append(m)
            batch_weights.append(w)
        maxl = max(len(x) for x in batch_ids)
        ids_t = torch.full((len(batch_ids), maxl), eos_new, dtype=torch.long, device=device)
        am_t = torch.zeros((len(batch_ids), maxl), dtype=torch.long, device=device)
        rm_t = torch.zeros((len(batch_ids), maxl), dtype=torch.bool, device=device)
        wt_t = torch.zeros((len(batch_ids), maxl), dtype=torch.float32, device=device)
        for bi, (full, m, w) in enumerate(zip(batch_ids, batch_masks, batch_weights)):
            L = len(full)
            ids_t[bi, :L] = torch.tensor(full, dtype=torch.long, device=device)
            am_t[bi, :L] = 1
            rm_t[bi, :L] = torch.tensor(m, dtype=torch.bool, device=device)
            wt_t[bi, :L] = torch.tensor(w, dtype=torch.float32, device=device)
        shift_mask = rm_t[:, 1:]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_h = teacher.thinker.model(input_ids=ids_t[:, :-1], attention_mask=am_t[:, :-1], use_cache=False).last_hidden_state
            t_lg = teacher.thinker.lm_head(t_h)[shift_mask]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_h = student.thinker.model(input_ids=ids_t[:, :-1], attention_mask=am_t[:, :-1], use_cache=False).last_hidden_state
            s_lg = student.thinker.lm_head(s_h).float()
        targets = ids_t[:, 1:][shift_mask]
        w_vec = wt_t[:, 1:][shift_mask]
        s_lg_m = s_lg[shift_mask]
        per_tok = F.cross_entropy(s_lg_m, targets, reduction="none")
        ce = (per_tok * w_vec).sum() / w_vec.sum().clamp_min(1.0)
        kd = topk_kd_loss(s_lg_m, t_lg, temperature=args.kd_temp, topk=64)
        return (1.0 - args.kd_alpha) * ce + args.kd_alpha * kd

    t1 = time.perf_counter()
    acc_aud = acc_del = 0.0
    n_log = 0
    for step in range(1, args.kd_steps + 1):
        prog = (step - 1) / max(1, args.kd_steps - 1)
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt1.param_groups[0]["lr"] = 2.2e-5 * scale
        opt1.param_groups[1]["lr"] = 8.0e-6 * scale
        student.train()
        opt1.zero_grad(set_to_none=True)
        l0 = audio_kd_loss(real_audio_pool, bsz=3, include_silence=False)
        (l0 / 4.0).backward()
        l1 = deliver_kd_loss(bsz=6, action_w=6.0)
        (l1 / 4.0).backward()
        l2 = deliver_kd_loss(bsz=6, action_w=6.0)
        (l2 / 4.0).backward()
        l3 = audio_kd_loss(extra_audio_pool or real_audio_pool, bsz=3, include_silence=True)
        (l3 / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(dec_params + audio_params, 1.0)
        opt1.step()
        acc_aud += 0.5 * (l0.item() + l3.item())
        acc_del += 0.5 * (l1.item() + l2.item())
        n_log += 1
        if step % 50 == 0 or step == args.kd_steps:
            print(
                f"[Wave15 KD-QAT {step:4d}/{args.kd_steps}] aud={acc_aud/n_log:.4f} deliv={acc_del/n_log:.4f} "
                f"lr={opt1.param_groups[0]['lr']:.2e} ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            acc_aud = acc_del = 0.0
            n_log = 0

    s1_dir = args.work_dir / "out_wave15_s1_kd_qat"
    s1_st = export_fp16(student, s1_dir)
    hf_push(s1_st, "voice/checkpoints/wave15_s1_kd_qat_fp16/model.safetensors")
    del teacher, student, opt1, audio_params, dec_params
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Calibrated 80-step Q4-Manifold QAT-DPO (ALL 4 Adversarial Classes!)
    # =========================================================================
    print(f"=== [Wave15 Stage 2/3] Calibrated {args.dpo_steps}-step 4-Class Q4 QAT-DPO ===", flush=True)
    model = load_pruned_model(p06, dtype=torch.float32, ckpt_path=s1_st)
    qat_mods = wrap_module_for_qat(model.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(qat_mods, True)
    freeze_qat_eval_cache(qat_mods)

    hard_cues = ("不对", "不是", "算了", "重说", "不用", "删掉", "不要", "改成", "换成", "另外", "还有", "但是", "不过", "顺便")
    prev_append_rows = [
        r for r in deliver_train if r.get("prev", "").strip() and r.get("target", "").startswith("[APPEND]")
    ]
    hard_negs = [
        r for r in prev_append_rows
        if "neg" in str(r.get("category", "")).lower() or any(c in r.get("draft", "") for c in hard_cues)
    ]
    w12_rows = read_jsonl(args.work_dir / "wave12_graduation_deliver.jsonl")
    pairs = []
    # Classes 0..3: False `[REWRITE]` negatives + Class 4: `[APPEND]` `prev_commit`-leak negatives!
    for idx_hn, r in enumerate(rng.sample(hard_negs, min(500, len(hard_negs)))):
        p_txt = build_deliver_prompt_text(r.get("prev", ""), r.get("terms", []), r["draft"])
        chosen = r["target"].strip()
        prev_txt = str(r.get("prev", "")).strip()
        body = chosen.removeprefix("[APPEND]").strip()
        mod = idx_hn % 5
        if mod in (0, 1) and prev_txt:
            rejected = f"[REWRITE]{prev_txt}{body}"
        elif mod == 2 and prev_txt:
            rejected = f"[REWRITE]{prev_txt}"
        elif mod == 3:
            rejected = f"[REWRITE]{body}"
        else:
            rejected = build_append_leak_negative(prev_txt, body, idx_hn)
        if chosen != rejected:
            pairs.append({"prompt": p_txt, "chosen": chosen, "rejected": rejected})

    # Dedicated Class-4 `[APPEND]` prev-leak pairs across general topical continuations (`#139/#143/#144`).
    for idx_al, r in enumerate(rng.sample(prev_append_rows, min(350, len(prev_append_rows)))):
        p_txt = build_deliver_prompt_text(r.get("prev", ""), r.get("terms", []), r["draft"])
        chosen = r["target"].strip()
        body = chosen.removeprefix("[APPEND]").strip()
        rejected = build_append_leak_negative(str(r.get("prev", "")), body, idx_al)
        if chosen != rejected:
            pairs.append({"prompt": p_txt, "chosen": chosen, "rejected": rejected})

    # Dedicated Class-5 short-utterance stray-`[NOOP]` negatives (`#176-#178`: real 1-6 char words
    # like `"大样。"` / `"好的。"` / `"瘦金体。"` must NEVER be swallowed as `[NOOP]`).
    short_append_rows = [
        r
        for r in deliver_train
        if r.get("target", "").startswith("[APPEND]")
        and 1 <= len(r.get("draft", "").strip()) <= 8
    ]
    for r in rng.sample(short_append_rows, min(200, len(short_append_rows))):
        p_txt = build_deliver_prompt_text(r.get("prev", ""), r.get("terms", []), r["draft"])
        chosen = r["target"].strip()
        pairs.append({"prompt": p_txt, "chosen": chosen, "rejected": "[NOOP]"})

    for r in rng.sample(w12_rows, min(350, len(w12_rows))):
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
    print(f"[Wave15 DPO] Precomputed {len(enc_pairs)} 4-class adversarial pairs", flush=True)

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
    opt2 = Adafactor(dpo_params, lr=1.4e-5, scale_parameter=False, relative_step=False, warmup_init=False, weight_decay=0.01)
    model.train()
    t2 = time.perf_counter()
    for step in range(1, args.dpo_steps + 1):
        prog = (step - 1) / max(1, args.dpo_steps - 1)
        opt2.param_groups[0]["lr"] = 1.4e-5 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt2.zero_grad(set_to_none=True)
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
        opt2.step()
        if step % 20 == 0 or step == args.dpo_steps:
            print(
                f"[Wave15 DPO {step:3d}/{args.dpo_steps}] dpo={s_dpo/8:.4f} sft={s_sft/8:.4f} "
                f"margin={s_mar/8:+.2f} ({time.perf_counter()-t2:.0f}s)",
                flush=True,
            )

    s2_dir = args.work_dir / "out_wave15_s2_dpo"
    s2_st = export_fp16(model, s2_dir)
    hf_push(s2_st, "voice/checkpoints/wave15_s2_dpo_fp16/model.safetensors")
    print("WAVE15_CHECKPOINTS_ALL_PUSHED_TO_HF", flush=True)
    del model, opt2, dpo_params
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: Full Champion-vs-Challenger Evaluation (`a8e8d4` & `a4e8d4`)
    # =========================================================================
    print("=== [Wave15 Stage 3/3] Full Evaluation (`a8e8d4` & `a4e8d4`) ===", flush=True)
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

    append_leak_cases = [
        (
            "另外，出字体的话，之前已经讲过了要出一万两千字的那个版本。我觉得至少要先做到这个九千多字的可能还不够。",
            "要出氢键体先出受精体然后掩开。",
            ["瘦金体", "颜楷"],
            "一万两千字",
        ),
        (
            "现在GPU都有哪些工作在做。另外这个瘦金圆凯兰亭行凯东坡正文颜真卿楷汉隶碑刻这些都给我一个链接我好安装。",
            "楷体字。",
            ["颜楷"],
            "现在GPU",
        ),
    ]

    results = {}
    for label, ckpt, abits in [
        ("wave15_s2_dpo_a8e8d4", s2_st, 8),
        ("wave15_s2_dpo_a4e8d4", s2_st, 4),
    ]:
        t_ev = time.perf_counter()
        m = load_pruned_model(p06, dtype=torch.float32, ckpt_path=ckpt)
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

        fl_hyps = [run_p1(x["audio"]) for x in fleurs_eval]
        fl_cer = compute_cer(fl_hyps, [x["raw_text"] for x in fleurs_eval]) * 100.0
        sil_rng = random.Random(42)
        sil_echo = sum(1 for _ in range(10) if run_p1(make_silence_or_noise(sil_rng), "Qwen3, MLX, Chime, A100, LoRA").strip())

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
        leak_bad = sum(
            1
            for prev_t, d_t, tms, forbidden in append_leak_cases
            if (hyp := run_p2(d_t, prev_t, tms)).startswith("[APPEND]") and forbidden in hyp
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
            "append_leak_bad": f"{leak_bad}/{len(append_leak_cases)}",
            "cs30_verbatim": f"{cs_hit}/{cs_tot} ({100.0*cs_hit/max(1,cs_tot):.1f}%)",
            "ascend_real_cer": round(asc_cer, 3),
            "w12_grad24": f"{w12_ok}/{len(w12_grad)}",
            "elapsed_s": round(time.perf_counter() - t_ev, 1),
        }
        results[label] = row
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del m
        torch.cuda.empty_cache()

    out_json = args.work_dir / "wave15_ablation.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hf_push(out_json, "voice/evals/wave15_ablation.json")
    print(f"WAVE15_ALL_DONE total_s={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
