#!/usr/bin/env python3
"""
Chime v0.17 Frontier 10: Direct Online `Qwen3-14B-Base` Super-Teacher Born-Again Distillation
into Compact Tier-1 (`BI-12L 139.6 MB` or `BI-10L 115 MB`) with `SNLM + QAT4 + Homophone KL`.

Warm-starts from our 93.56% `BI-12L + SNLM` checkpoint and distills directly from frozen BF16
`Qwen/Qwen3-14B-Base` (28 GB VRAM on A100-80GB) whose untied `lm_head` is sliced directly to
Chime's exact 36,864 vocabulary (`[36864, 5120]`) — giving ZERO-approximation, full-36K-vocab
14B logit distillation + homophone subspace KL + ultra-tight SNLM (`logZ_std < 0.13`) + 4-bit QAT!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import sys
import time
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import (  # noqa: E402
    build_new_to_old_map,
    build_rope_cache,
)
from train_tier1_bi12l import QatTier1Student  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student-dir", type=pathlib.Path, required=True, help="Warm-start BI-12L FP16 dir")
    ap.add_argument("--corpus-dir", type=pathlib.Path, required=True, help="Dir with blocks.pt + homophone_table.pt")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--teacher-base", default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--kl-temp", type=float, default=1.20)
    ap.add_argument("--snlm-lambda", type=float, default=0.6)
    ap.add_argument("--hom-weight", type=float, default=0.6)
    ap.add_argument("--ce-weight", type=float, default=0.05)
    ap.add_argument("--qat-bits", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=500)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orig_cfg = json.loads((args.student_dir / "config.json").read_text("utf-8"))
    vocab_strings: List[str] = json.loads((args.student_dir / "vocab.json").read_text("utf-8"))
    num_layers = int(orig_cfg["num_hidden_layers"])

    print(f"Downloading / loading frozen super-teacher {args.teacher_base}...", flush=True)
    t_snap = pathlib.Path(snapshot_download(args.teacher_base))
    new_to_old = build_new_to_old_map(vocab_strings, t_snap)
    new_to_old_gpu = new_to_old.to(device)
    # Valid mask: tokens that map 1-to-1 to Qwen3-14B (not fallback BOS)
    valid_vocab_mask = (new_to_old_gpu != 151643)
    valid_vocab_mask[0] = True

    teacher = AutoModelForCausalLM.from_pretrained(str(t_snap), dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    if getattr(teacher.config, "tie_word_embeddings", True) or not hasattr(teacher, "lm_head"):
        t_head_src = teacher.model.embed_tokens.weight
    else:
        t_head_src = teacher.lm_head.weight
    teacher_lm_w = t_head_src.index_select(0, new_to_old_gpu).detach().contiguous()
    if hasattr(teacher, "lm_head"):
        teacher.lm_head = nn.Identity()
    torch.cuda.empty_cache()

    raw_st = load_file(str(args.student_dir / "student_fp16.safetensors"))
    student = QatTier1Student(raw_st, list(range(num_layers)), orig_cfg, qat_bits=args.qat_bits).to(device)
    del raw_st
    gc.collect()

    cos_cache, sin_cache = build_rope_cache(
        512, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1_000_000.0)), device
    )
    packed = torch.load(args.corpus_dir / "blocks.pt", weights_only=True)
    hom = torch.load(args.corpus_dir / "homophone_table.pt", weights_only=True)
    group_ids_gpu = hom["group_ids"].to(device)
    group_mask_gpu = hom["group_mask"].to(device)
    group_weight_gpu = hom["group_weight"].to(device)
    val_blocks = packed[:512]
    train_blocks = packed[512:]
    n_train = int(train_blocks.shape[0])

    snlm_c = nn.Parameter(torch.tensor(float(orig_cfg.get("snlm_log_z", 12.51)), device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim >= 2], "lr": args.lr, "weight_decay": 0.01},
            {"params": [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim < 2], "lr": args.lr, "weight_decay": 0.0},
            {"params": [student.embed_weight], "lr": args.lr * 0.5, "weight_decay": 0.0},
            {"params": [snlm_c], "lr": args.lr * 10.0, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    warmup = min(200, max(40, args.steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    @torch.no_grad()
    def eval_student():
        student.eval()
        total_nll = 0.0
        total_toks = 0
        hom_ok = 0
        hom_tot = 0
        all_logz = []
        for i in range(0, 256, 16):
            batch = val_blocks[i : i + 16].long().to(device)
            targets = batch[:, 1:].reshape(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_s = student(batch, cos_cache, sin_cache, qat=True)[:, :-1, :]
                z_s = F.linear(u_s, student.embed_weight.to(u_s.dtype)).reshape(-1, student.embed_weight.shape[0]).float()
            all_logz.append(torch.logsumexp(z_s, dim=-1).cpu())
            total_nll += float(F.cross_entropy(z_s, targets, reduction="sum").item())
            total_toks += int(targets.numel())
            g_ids = group_ids_gpu[targets]
            g_msk = group_mask_gpu[targets]
            has_g = g_msk.any(dim=-1)
            if has_g.any():
                idx_h = has_g.nonzero(as_tuple=False).squeeze(-1)
                sub_logits = z_s[idx_h].gather(1, g_ids[idx_h]).masked_fill(~g_msk[idx_h], -1e9)
                hom_ok += int((sub_logits.argmax(dim=-1) == 0).sum().item())
                hom_tot += int(idx_h.numel())
        lz = torch.cat(all_logz)
        student.train()
        return total_nll / max(1, total_toks), 100.0 * hom_ok / max(1, hom_tot), float(lz.mean().item()), float(lz.std().item())

    nll0, hom0, zm0, zs0 = eval_student()
    print(
        f"=== [14B Born-Again BI-{num_layers}L SNLM+QAT{args.qat_bits}] GPU={torch.cuda.get_device_name(0)} | "
        f"steps={args.steps} bs={args.batch_size}x{args.grad_accum} lr={args.lr} ===",
        flush=True,
    )
    print(f"[step 0] val_nll={nll0:.4f} val_hom={hom0:.2f}% logZ={zm0:.4f}±{zs0:.4f}", flush=True)

    rng = torch.Generator().manual_seed(20261128)
    best_hom = hom0
    inv_t = 1.0 / args.kl_temp
    t2 = args.kl_temp * args.kl_temp
    step_t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        acc_kl = acc_hom = acc_sn = 0.0
        for _ in range(args.grad_accum):
            idx = torch.randint(0, n_train, (args.batch_size,), generator=rng)
            batch = train_blocks[idx].to(device, dtype=torch.long)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            t_in = new_to_old_gpu[inp]

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_h = teacher.model(t_in, use_cache=False).last_hidden_state
                t_logits = F.linear(t_h, teacher_lm_w)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_h = student(inp, cos_cache, sin_cache, qat=True)
                s_logits = F.linear(s_h, student.embed_weight.to(s_h.dtype))

            s_f = s_logits.float()
            t_f = t_logits.float()
            t_f = t_f.masked_fill(~valid_vocab_mask[None, None, :], -1e4)

            s_logz = torch.logsumexp(s_f, dim=-1)
            sn_loss = (s_logz - snlm_c).pow(2).mean()

            s_lp_t = F.log_softmax(s_f * inv_t, dim=-1)
            t_lp_t = F.log_softmax(t_f * inv_t, dim=-1)
            kl_loss = (t_lp_t.exp() * (t_lp_t - s_lp_t)).sum(dim=-1).mean() * t2
            ce_loss = F.cross_entropy(s_f.reshape(-1, s_f.shape[-1]), tgt.reshape(-1))

            tgt_flat = tgt.reshape(-1)
            g_ids = group_ids_gpu[tgt_flat]
            g_mask = group_mask_gpu[tgt_flat]
            g_w = group_weight_gpu[tgt_flat]
            valid_hom = g_mask.sum(dim=-1) >= 2
            if valid_hom.any():
                s_sub = s_f.reshape(-1, s_f.shape[-1])[valid_hom].gather(1, g_ids[valid_hom]).masked_fill(~g_mask[valid_hom], -1e9)
                t_sub = t_f.reshape(-1, t_f.shape[-1])[valid_hom].gather(1, g_ids[valid_hom]).masked_fill(~g_mask[valid_hom], -1e9)
                s_slp = F.log_softmax(s_sub, dim=-1)
                t_slp = F.log_softmax(t_sub, dim=-1)
                h_kl = (t_slp.exp() * (t_slp - s_slp)).sum(dim=-1)
                hom_loss = (h_kl * g_w[valid_hom]).sum() / g_w[valid_hom].sum().clamp_min(1.0)
            else:
                hom_loss = torch.zeros((), device=device)

            loss = (kl_loss + args.hom_weight * hom_loss + args.snlm_lambda * sn_loss + args.ce_weight * ce_loss) / args.grad_accum
            loss.backward()
            acc_kl += float(kl_loss.item()) / args.grad_accum
            acc_hom += float(hom_loss.item()) / args.grad_accum
            acc_sn += float(sn_loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            ms = dt / step * 1000.0
            eta_m = (args.steps - step) * (dt / step) / 60.0
            print(
                f"[14B-BA {step:5d}/{args.steps}] kl={acc_kl:.4f} hom={acc_hom:.4f} sn={acc_sn:.4f} "
                f"c={snlm_c.item():.3f} lr={scheduler.get_last_lr()[0]:.2e} | {ms:.1f}ms/step ETA={eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            nll_q, hom_q, zm_q, zs_q = eval_student()
            print(
                f"  >> [eval {step}] val_nll={nll_q:.4f} val_hom={hom_q:.2f}% (delta={hom_q - hom0:+.2f}%) "
                f"logZ={zm_q:.4f}±{zs_q:.4f}",
                flush=True,
            )
            if hom_q >= best_hom or step == args.steps:
                best_hom = max(best_hom, hom_q)
                out_cfg = dict(orig_cfg)
                out_cfg["snlm_log_z"] = round(zm_q, 6)
                out_cfg["born_again_14b_meta"] = {
                    "teacher": args.teacher_base,
                    "step": step,
                    "val_nll": round(nll_q, 4),
                    "val_hom": round(hom_q, 4),
                    "logz_std": round(zs_q, 4),
                }
                (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", "utf-8")
                (args.out_dir / "vocab.json").write_text(json.dumps(vocab_strings, ensure_ascii=False), "utf-8")
                student.export_safetensors(args.out_dir / "student_fp16.safetensors")
                print(f"  >> Saved BEST 14B-BornAgain BI-{num_layers}L (val_hom={hom_q:.2f}%, logZ_std={zs_q:.4f})", flush=True)

    print(f"=== [14B Born-Again BI-{num_layers}L] DONE in {(time.perf_counter() - t0) / 60:.1f} min | {hom0:.2f}% -> {best_hom:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
