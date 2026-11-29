#!/usr/bin/env python3
"""
Chime v0.17 Self-Normalizing LM Head (SNLM) Fine-Tuner for Tier-1 BI-18L (36,864 vocab).

Freezes a copy of the shipped `BI-18L` checkpoint as an exact probability anchor (`teacher`) and
fine-tunes a cloned `student` on `blocks.pt` with:
  1. Full-vocab KL anchor `KL(p_teacher || p_student)` (preserves 95.31%/92.28% calibration).
  2. Homophone-subspace KL anchor over `homophone_table.pt` (locks `{的, 地, 得}` & confusables).
  3. Variance-minimizing Self-Normalizing penalty `lambda * E[(logsumexp(logits) - c)^2]` around a
     learned scalar `c` (`snlm_log_z`).

At inference time in Rust Metal (`MlxTransformer`), when `snlm_log_z` is present in `config.json`,
beam search can skip the full `[B, 36864]` `lm_head` matmul + `logsumexp` completely and gather
only the ~16-64 valid pinyin-trie candidate rows from `embed_tokens` (`h @ E_sub^T - c`), cutting
Tier-1 per-keystroke bandwidth by ~25-35%.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

# Reuse exact Qwen3Student & evaluation helpers from distill_v15_cached.py
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import (  # noqa: E402
    CompactTokenizer,
    Qwen3Student,
    build_rope_cache,
    evaluate_probes,
    evaluate_val_nll,
)


@torch.no_grad()
def evaluate_snlm_metrics(
    student: Qwen3Student,
    teacher: Qwen3Student,
    val_blocks: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    snlm_c: float,
    device: torch.device,
    max_blocks: int = 256,
) -> dict[str, float]:
    student.eval()
    teacher.eval()
    all_logz: list[torch.Tensor] = []
    kl_sum = 0.0
    n_tok = 0
    sn_nll_sum = 0.0
    ex_nll_sum = 0.0
    n_use = min(max_blocks, int(val_blocks.shape[0]))
    bs = 16
    for start in range(0, n_use, bs):
        batch = val_blocks[start : start + bs].to(device, dtype=torch.long)
        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_h = student(inp, cos_cache, sin_cache)
            t_h = teacher(inp, cos_cache, sin_cache)
            s_logits = F.linear(s_h, student.embed_weight.to(s_h.dtype))
            t_logits = F.linear(t_h, teacher.embed_weight.to(t_h.dtype))
        s_f = s_logits.float()
        t_f = t_logits.float()
        s_logz = torch.logsumexp(s_f, dim=-1)
        all_logz.append(s_logz.reshape(-1).cpu())

        s_logp = s_f - s_logz.unsqueeze(-1)
        t_logp = F.log_softmax(t_f, dim=-1)
        kl = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1)
        kl_sum += float(kl.sum().item())

        tgt_flat = tgt.reshape(-1)
        s_flat = s_f.reshape(-1, s_f.shape[-1])
        s_logp_flat = s_logp.reshape(-1, s_f.shape[-1])
        ex_nll = -s_logp_flat[torch.arange(tgt_flat.shape[0], device=device), tgt_flat]
        sn_nll = -(s_flat[torch.arange(tgt_flat.shape[0], device=device), tgt_flat] - snlm_c)
        ex_nll_sum += float(ex_nll.sum().item())
        sn_nll_sum += float(sn_nll.sum().item())
        n_tok += int(tgt_flat.shape[0])

    logz_cat = torch.cat(all_logz)
    mean_z = float(logz_cat.mean().item())
    std_z = float(logz_cat.std().item())
    abs_err = (logz_cat - snlm_c).abs()
    p95_err = float(torch.quantile(abs_err, 0.95).item())
    p99_err = float(torch.quantile(abs_err, 0.99).item())
    student.train()
    return {
        "mean_logz": mean_z,
        "std_logz": std_z,
        "p95_abs_err": p95_err,
        "p99_abs_err": p99_err,
        "kl_to_orig": kl_sum / max(1, n_tok),
        "exact_nll": ex_nll_sum / max(1, n_tok),
        "snlm_nll": sn_nll_sum / max(1, n_tok),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=pathlib.Path, required=True, help="FP16 BI-18L dir")
    ap.add_argument("--corpus-dir", type=pathlib.Path, required=True, help="Dir with blocks.pt + homophone_table.pt")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--embed-lr-mult", type=float, default=1.5)
    ap.add_argument("--snlm-lambda", type=float, default=0.5)
    ap.add_argument("--ce-weight", type=float, default=0.10)
    ap.add_argument("--hom-weight", type=float, default=0.35)
    ap.add_argument("--val-blocks", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orig_cfg = json.loads((args.ckpt_dir / "config.json").read_text("utf-8"))
    vocab_strings: list[str] = json.loads((args.ckpt_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab_strings)

    num_layers = int(orig_cfg["num_hidden_layers"])
    selected_layers = list(range(num_layers))
    raw_st = load_file(str(args.ckpt_dir / "student_fp16.safetensors"))
    embed_init = raw_st["model.embed_tokens.weight"].float().contiguous()

    student = Qwen3Student(raw_st, embed_init.clone(), selected_layers, orig_cfg, None).to(device)
    teacher = Qwen3Student(raw_st, embed_init.clone(), selected_layers, orig_cfg, None).to(device)
    del raw_st, embed_init
    gc.collect()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    cos_cache, sin_cache = build_rope_cache(
        512, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1_000_000.0)), device
    )

    packed = torch.load(args.corpus_dir / "blocks.pt", weights_only=True)
    hom = torch.load(args.corpus_dir / "homophone_table.pt", weights_only=True)
    group_ids_gpu = hom["group_ids"].to(device)
    group_mask_gpu = hom["group_mask"].to(device)
    group_weight_gpu = hom["group_weight"].to(device)

    val_blocks = packed[: args.val_blocks]
    train_blocks = packed[args.val_blocks :]
    n_train = int(train_blocks.shape[0])

    # Measure baseline empirical logZ mean & std
    m0 = evaluate_snlm_metrics(student, teacher, val_blocks, cos_cache, sin_cache, 0.0, device)
    init_c = m0["mean_logz"]
    snlm_c = nn.Parameter(torch.tensor(init_c, device=device, dtype=torch.float32))
    m0 = evaluate_snlm_metrics(student, teacher, val_blocks, cos_cache, sin_cache, init_c, device)
    p0_ok, p0_tot = evaluate_probes(student, c_tok, cos_cache, sin_cache, device)
    nll0, hom0 = evaluate_val_nll(student, val_blocks, group_ids_gpu, group_mask_gpu, cos_cache, sin_cache, device)
    print(
        f"=== [SNLM BI-18L] GPU={torch.cuda.get_device_name(0)} | steps={args.steps} "
        f"bs={args.batch_size}x{args.grad_accum} lr={args.lr} lambda={args.snlm_lambda} ===",
        flush=True,
    )
    print(
        f"[step 0] probes={p0_ok}/{p0_tot} val_nll={nll0:.4f} val_hom={hom0:.2f}% "
        f"| logZ mean={m0['mean_logz']:.4f} std={m0['std_logz']:.4f} "
        f"p95_err={m0['p95_abs_err']:.4f} p99_err={m0['p99_abs_err']:.4f}",
        flush=True,
    )

    matrix_params = [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim >= 2]
    norm_params = [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": matrix_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": norm_params, "lr": args.lr * 2.0, "weight_decay": 0.0},
            {"params": [student.embed_weight], "lr": args.lr * args.embed_lr_mult, "weight_decay": 0.0},
            {"params": [snlm_c], "lr": args.lr * 20.0, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    warmup = min(200, max(30, args.steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    student.train()
    best_score = float("inf")
    rng = torch.Generator().manual_seed(42)
    step_t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        lam_now = args.snlm_lambda * min(1.0, step / max(1, warmup))

        acc_kl = 0.0
        acc_sn = 0.0
        acc_hom = 0.0
        acc_ce = 0.0

        for _ in range(args.grad_accum):
            idx = torch.randint(0, n_train, (args.batch_size,), generator=rng)
            batch = train_blocks[idx].to(device, dtype=torch.long)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_h = teacher(inp, cos_cache, sin_cache)
                t_logits = F.linear(t_h, teacher.embed_weight.to(t_h.dtype))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_h = student(inp, cos_cache, sin_cache)
                s_logits = F.linear(s_h, student.embed_weight.to(s_h.dtype))

            s_f = s_logits.float()
            t_f = t_logits.float()

            s_logz = torch.logsumexp(s_f, dim=-1)
            sn_loss = (s_logz - snlm_c).pow(2).mean()

            s_logp = s_f - s_logz.unsqueeze(-1)
            t_logp = F.log_softmax(t_f, dim=-1)
            kl_loss = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean()

            ce_loss = F.nll_loss(s_logp.reshape(-1, s_logp.shape[-1]), tgt.reshape(-1))

            # Homophone subspace KL anchor
            tgt_flat = tgt.reshape(-1)
            g_ids = group_ids_gpu[tgt_flat]
            g_mask = group_mask_gpu[tgt_flat]
            g_w = group_weight_gpu[tgt_flat]
            valid_hom = g_mask.sum(dim=-1) >= 2
            if valid_hom.any():
                s_sub = s_f.reshape(-1, s_f.shape[-1])[valid_hom].gather(1, g_ids[valid_hom])
                t_sub = t_f.reshape(-1, t_f.shape[-1])[valid_hom].gather(1, g_ids[valid_hom])
                m_sub = g_mask[valid_hom]
                s_sub = s_sub.masked_fill(~m_sub, -1e9)
                t_sub = t_sub.masked_fill(~m_sub, -1e9)
                s_sub_lp = F.log_softmax(s_sub, dim=-1)
                t_sub_lp = F.log_softmax(t_sub, dim=-1)
                hom_kl_tok = (t_sub_lp.exp() * (t_sub_lp - s_sub_lp)).sum(dim=-1)
                w_sub = g_w[valid_hom]
                hom_loss = (hom_kl_tok * w_sub).sum() / w_sub.sum().clamp_min(1.0)
            else:
                hom_loss = torch.zeros((), device=device)

            loss = (kl_loss + lam_now * sn_loss + args.hom_weight * hom_loss + args.ce_weight * ce_loss) / args.grad_accum
            loss.backward()

            acc_kl += float(kl_loss.item()) / args.grad_accum
            acc_sn += float(sn_loss.item()) / args.grad_accum
            acc_hom += float(hom_loss.item()) / args.grad_accum
            acc_ce += float(ce_loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            ms = dt / step * 1000.0
            eta_m = (args.steps - step) * (dt / step) / 60.0
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"[step {step:5d}/{args.steps}] kl={acc_kl:.4f} sn_mse={acc_sn:.4f} "
                f"hom={acc_hom:.4f} ce={acc_ce:.3f} c={snlm_c.item():.3f} lr={lr_now:.2e} "
                f"| {ms:.1f}ms/step ETA={eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            c_val = float(snlm_c.item())
            m = evaluate_snlm_metrics(student, teacher, val_blocks, cos_cache, sin_cache, c_val, device)
            p_ok, p_tot = evaluate_probes(student, c_tok, cos_cache, sin_cache, device)
            val_nll, val_hom = evaluate_val_nll(
                student, val_blocks, group_ids_gpu, group_mask_gpu, cos_cache, sin_cache, device
            )
            print(
                f"  >> [eval {step}] probes={p_ok}/{p_tot} val_nll={val_nll:.4f} val_hom={val_hom:.2f}% "
                f"| kl_orig={m['kl_to_orig']:.4f} logZ_mean={m['mean_logz']:.4f} "
                f"logZ_std={m['std_logz']:.4f} p95_err={m['p95_abs_err']:.4f} "
                f"p99_err={m['p99_abs_err']:.4f} sn_nll={m['snlm_nll']:.4f}",
                flush=True,
            )
            # Composite quality: want tiny KL drift AND tiny logZ_std
            score = m["kl_to_orig"] + 0.5 * m["std_logz"]
            if score < best_score and val_hom >= hom0 - 0.5:
                best_score = score
                out_cfg = dict(orig_cfg)
                out_cfg["snlm_log_z"] = round(m["mean_logz"], 6)
                out_cfg["snlm_meta"] = {
                    "step": step,
                    "logz_mean": round(m["mean_logz"], 6),
                    "logz_std": round(m["std_logz"], 6),
                    "p95_abs_err": round(m["p95_abs_err"], 6),
                    "kl_to_orig": round(m["kl_to_orig"], 6),
                    "val_hom": round(val_hom, 4),
                    "probes": f"{p_ok}/{p_tot}",
                }
                (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", "utf-8")
                (args.out_dir / "vocab.json").write_text(
                    json.dumps(vocab_strings, ensure_ascii=False), "utf-8"
                )
                student.export_safetensors(args.out_dir / "student_fp16.safetensors")
                print(
                    f"  >> Saved BEST SNLM checkpoint (score={score:.4f}, logZ_std={m['std_logz']:.4f}, "
                    f"snlm_log_z={m['mean_logz']:.4f}) -> {args.out_dir}",
                    flush=True,
                )

    print(f"=== [SNLM BI-18L] DONE in {(time.perf_counter() - t0) / 60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
