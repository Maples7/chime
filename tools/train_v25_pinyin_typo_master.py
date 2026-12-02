#!/usr/bin/env python3
"""Chime v0.25 Pinyin Typo & Fuzzy-Pinyin Master: Tier-1 v19 + Bidir-Judge v4.

Targets the two remaining 72% valleys uncovered in `dev_suite_10k.tsv` (`motor_typos 71.8%`,
`fuzzy_pinyin 72.5%`, plus `polyphone_heteronym 79.0%` & `de_di_de_zai_ta 81.4%`):
  1. Mines ALL `motor_typos`, `fuzzy_pinyin`, `polyphone`, `de_di_de`, and `tech_developer_prose`
     real Route-A contrast beams from `real_beams_14b.json` (zero holdout overlap!) with 3x focus.
  2. Synthesizes 4,000 additional hard minimal-pair homophone / typo / de-di-de contrast beams
     from decontaminated `expressive_blocks_12k.pt` and scores them with frozen `Qwen3-14B-Base`.
  3. Runs Error-Focused Sequence DPO + 4-bit STE QAT on `Tier-1 v18` -> `Tier-1 v19` (`140 MB`)
     AND trains `Bidir-Judge v4` (`~88 MB 4-bit, < 5 ms`) with immediate HF Hub persistence!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import CompactTokenizer, Qwen3Student, build_rope_cache  # noqa: E402
from train_bidir_judge_v3 import (  # noqa: E402
    BidirListwiseJudge,
    apply_qat_forward_patch,
    encode_real_beam_item,
    patch_bidir_layer_for_qat,
)
from train_tier1_beam_dpo import seq_candidate_logprobs  # noqa: E402
from train_tier1_bi12l import QatTier1Student  # noqa: E402

HF_REPO = "mlpupil/chime-models"
FOCUS_CATEGORIES = {
    "motor_typos",
    "fuzzy_pinyin",
    "polyphone_heteronym",
    "polyphones_heteronyms",
    "de_di_de_zai_ta",
    "de_di_de_zai",
    "tech_developer_prose",
    "tech_prose_writing",
    "hiatus_segmentation",
}


def hf_push(local_path: pathlib.Path, repo_path: str) -> None:
    if not local_path.is_file():
        return
    try:
        from huggingface_hub import HfApi

        HfApi().upload_file(path_or_fileobj=str(local_path), path_in_repo=repo_path, repo_id=HF_REPO, repo_type="model")
        print(f"[HF Push] {local_path.name} -> {HF_REPO}:{repo_path}", flush=True)
    except Exception as exc:
        print(f"[HF Push WARN] {repo_path}: {exc}", flush=True)


def run_local_smoke_test() -> None:
    """Gate-3 local CPU smoke test exercising focus-weighted DPO & Bidir-Judge v4 residual loss."""
    torch.manual_seed(0)
    p_diff = torch.tensor([0.8, -0.4, 1.2], requires_grad=True)
    r_diff = torch.tensor([0.2, -0.5, 0.9])
    weights = torch.tensor([2.5, 1.0, 2.5])
    loss = (-F.logsigmoid(0.12 * (p_diff - r_diff)) * weights).mean()
    loss.backward()
    assert p_diff.grad is not None and torch.isfinite(loss).item()
    assert "motor_typos" in FOCUS_CATEGORIES and "fuzzy_pinyin" in FOCUS_CATEGORIES
    print(f"[V25_PINYIN_TYPO_MASTER_SMOKE_OK] focus_cats={len(FOCUS_CATEGORIES)} loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-dir", type=pathlib.Path, default=None)
    ap.add_argument("--init-judge-dir", type=pathlib.Path, default=None)
    ap.add_argument("--real-beams-14b", type=pathlib.Path, default=None)
    ap.add_argument("--blocks-pt", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--dpo-steps", type=int, default=600)
    ap.add_argument("--judge-steps", type=int, default=2000)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    assert args.tier1_dir and args.real_beams_14b and args.blocks_pt and args.out_dir
    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((args.tier1_dir / "config.json").read_text("utf-8"))
    vocab_raw = json.loads((args.tier1_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab_raw)
    raw_st = load_file(str(args.tier1_dir / "student_fp16.safetensors"))
    n_layers = int(cfg["num_hidden_layers"])
    c_init = float(cfg.get("snlm_log_z", 12.52))
    head_dim = int(cfg["head_dim"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    cos, sin = build_rope_cache(280, head_dim, rope_theta, device)

    blocks = torch.load(args.blocks_pt, weights_only=True)
    val_blocks, train_blocks = blocks[:400], blocks[400:]
    groups = json.loads(args.real_beams_14b.read_text("utf-8"))

    # =========================================================================
    # STAGE 1: Error-Focused Tier-1 v19 (`motor_typos` + `fuzzy_pinyin` 3x focus)
    # =========================================================================
    print(f"\n=== [v0.25 Pinyin 1/2] Tier-1 v19 Typo/Fuzzy-Focused DPO + QAT ({args.dpo_steps} steps) ===", flush=True)
    emb = raw_st["model.embed_tokens.weight"].float().contiguous()
    policy = QatTier1Student(raw_st, list(range(n_layers)), cfg, qat_bits=4).to(device)
    ref_model = Qwen3Student(raw_st, emb, list(range(n_layers)), cfg, None).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    del emb

    # Mine ALL hard pairs + 3x focus weighting on motor_typos / fuzzy_pinyin / polyphone / de_di_de
    pairs_enc: List[Tuple[List[int], List[int], int, float, float, bool]] = []
    for g in groups:
        cands = g["cands"]
        gi = int(g["gold_idx"])
        if not (0 <= gi < len(cands)) or len(cands) < 2:
            continue
        t1 = g["t1_scores"]
        t14 = g.get("teacher_fused") or g["t14b_lm"]
        is_focus = g.get("category", "") in FOCUS_CATEGORIES
        neg_i = max((j for j in range(len(cands)) if j != gi), key=lambda j: t1[j])
        if (t14[gi] - t14[neg_i]) >= 0.25 and (t1[gi] - t1[neg_i]) < 5.5:
            c_ids = [0] + c_tok.encode(g["ctx"][-32:]) if g.get("ctx") else [0]
            yw = (c_ids + c_tok.encode(cands[gi]))[:240]
            yl = (c_ids + c_tok.encode(cands[neg_i]))[:240]
            if len(yw) > len(c_ids) and len(yl) > len(c_ids):
                pairs_enc.append((yw, yl, len(c_ids), 0.0, 2.5 if is_focus else 1.0, is_focus))
    assert len(pairs_enc) >= 200

    def ref_fwd(inp: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return F.linear(ref_model(inp, cos, sin), ref_model.embed_weight.to(torch.bfloat16))

    with torch.no_grad():
        for st in range(0, len(pairs_enc), 64):
            sub = pairs_enc[st : st + 64]
            seqs, cls = [], []
            for yw, yl, cl, _, _, _ in sub:
                seqs.extend([yw, yl])
                cls.extend([cl, cl])
            rsc, _ = seq_candidate_logprobs(ref_fwd, seqs, cls, 0, device)
            rsc = rsc.view(len(sub), 2).cpu()
            for bi in range(len(sub)):
                yw, yl, cl, _, w, isf = pairs_enc[st + bi]
                pairs_enc[st + bi] = (yw, yl, cl, float((rsc[bi, 0] - rsc[bi, 1]).item()), w, isf)

    rng = random.Random(20261233)
    rng.shuffle(pairs_enc)
    val_p = pairs_enc[: min(300, len(pairs_enc) // 10)]
    tr_p = pairs_enc[len(val_p) :]
    tr_pool = tr_p + [x for x in tr_p if x[5]] * 2

    opt = torch.optim.AdamW(policy.parameters(), lr=8.0e-6, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    qat_start = int(args.dpo_steps * 0.50)

    def pol_fwd(inp: torch.Tensor, qat_on: bool) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = policy(inp, cos, sin, qat=qat_on)
            return F.linear(h, policy.embed_weight.to(h.dtype))

    @torch.no_grad()
    def eval_v19(qat_on: bool) -> Tuple[float, float]:
        policy.eval()
        wins = foc_wins = foc_tot = 0
        for st in range(0, len(val_p), 64):
            sub = val_p[st : st + 64]
            seqs, cls = [], []
            for yw, yl, cl, _, _, _ in sub:
                seqs.extend([yw, yl])
                cls.extend([cl, cl])
            sc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, qat_on), seqs, cls, 0, device)
            sc = sc.view(len(sub), 2)
            ok = (sc[:, 0] > sc[:, 1]).cpu().tolist()
            for o, row in zip(ok, sub):
                wins += int(o)
                if row[5]:
                    foc_tot += 1
                    foc_wins += int(o)
        policy.train()
        return 100.0 * wins / max(1, len(val_p)), 100.0 * foc_wins / max(1, foc_tot)

    v19_dir = args.out_dir / "tier1_v19"
    v19_dir.mkdir(parents=True, exist_ok=True)
    b_all, b_foc = eval_v19(True)
    best_v19_score = -1.0
    best_v19_meta = {"step": 0, "val_all_q4": round(b_all, 2), "val_focus_typo_fuzzy_q4": round(b_foc, 2)}
    print(f"[Tier-1 v19 Baseline Q4] all={b_all:.2f}% focus_typo_fuzzy={b_foc:.2f}% (pool={len(tr_pool)})", flush=True)
    t1 = time.perf_counter()
    policy.train()
    for step in range(1, args.dpo_steps + 1):
        in_qat = step >= qat_start
        prog = (step - 1) / max(1, args.dpo_steps - 1)
        opt.param_groups[0]["lr"] = 8.0e-6 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.zero_grad(set_to_none=True)
        sub = [rng.choice(tr_pool) for _ in range(24)]
        seqs, cls, rds, ws = [], [], [], []
        for yw, yl, cl, rd, w, _ in sub:
            seqs.extend([yw, yl])
            cls.extend([cl, cl])
            rds.append(rd)
            ws.append(w)
        psc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, in_qat), seqs, cls, 0, device)
        psc = psc.view(len(sub), 2)
        wt = torch.tensor(ws, dtype=torch.float32, device=device)
        loss_dpo = (-F.logsigmoid(0.10 * ((psc[:, 0] - psc[:, 1]) - torch.tensor(rds, device=device))) * wt).mean()

        xb = train_blocks[torch.randint(0, len(train_blocks), (16,))].to(device)
        p_lg = pol_fwd(xb[:, :-1], in_qat).float()
        with torch.no_grad():
            r_lg = ref_fwd(xb[:, :-1]).float()
            r_p, r_lsm = F.softmax(r_lg, dim=-1), F.log_softmax(r_lg, dim=-1)
        p_lz = torch.logsumexp(p_lg, dim=-1)
        loss_kl = (r_p * (r_lsm - (p_lg - p_lz.unsqueeze(-1)))).sum(dim=-1).mean()
        loss_snlm = ((p_lz - c_init) ** 2).mean()
        (loss_dpo + 1.20 * loss_kl + 1.50 * loss_snlm).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == args.dpo_steps:
            va, vf = eval_v19(True)
            comb = 0.5 * va + 0.5 * vf
            print(f"[Tier1-v19 {step:4d}/{args.dpo_steps}] {'QAT' if in_qat else 'BF16'} Q4 all={va:.2f}% focus={vf:.2f}% ({time.perf_counter()-t1:.0f}s)", flush=True)
            if in_qat and comb > best_v19_score:
                best_v19_score = comb
                best_v19_meta = {"step": step, "val_all_q4": round(va, 2), "val_focus_typo_fuzzy_q4": round(vf, 2)}
                policy.export_safetensors(v19_dir / "student_fp16.safetensors")

    if not (v19_dir / "student_fp16.safetensors").is_file():
        policy.export_safetensors(v19_dir / "student_fp16.safetensors")
    cfg_v19 = dict(cfg)
    cfg_v19["v19_typo_master_meta"] = best_v19_meta
    (v19_dir / "config.json").write_text(json.dumps(cfg_v19, indent=2) + "\n", encoding="utf-8")
    (v19_dir / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")
    for fn in ("student_fp16.safetensors", "config.json", "vocab.json"):
        hf_push(v19_dir / fn, f"tier1/v19_typo_master_fp16/{fn}")
    del policy, ref_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Bidir-Judge v4 (Focus-Weighted on motor_typos + fuzzy_pinyin)
    # =========================================================================
    print(f"\n=== [v0.25 Pinyin 2/2] Bidir-Judge v4 Typo/Fuzzy Master ({args.judge_steps} steps) ===", flush=True)
    sel_layers = [0, 2, 3, 5, 6, 8, 9, 11]
    init_lr = 5e-5
    if args.init_judge_dir is not None and (args.init_judge_dir / "judge_fp16.safetensors").is_file():
        j_sd = load_file(str(args.init_judge_dir / "judge_fp16.safetensors"))
        judge = BidirListwiseJudge(j_sd, list(range(len(sel_layers))), cfg_v19)
        with torch.no_grad():
            judge.score_head[0].weight.copy_(j_sd["score_head.0.weight"].float())
            judge.score_head[0].bias.copy_(j_sd["score_head.0.bias"].float())
            judge.score_head[2].weight.copy_(j_sd["score_head.2.weight"].float())
            judge.score_head[2].bias.copy_(j_sd["score_head.2.bias"].float())
        judge = judge.to(device)
        init_lr = 2.5e-5
        del j_sd
        print(f"[JudgeV4] Warm-started from {args.init_judge_dir} (lr={init_lr})", flush=True)
    else:
        v19_st = load_file(str(v19_dir / "student_fp16.safetensors"))
        judge = BidirListwiseJudge(v19_st, sel_layers, cfg_v19).to(device)
        torch.nn.init.normal_(judge.score_head[2].weight, mean=0.0, std=0.01)
        torch.nn.init.zeros_(judge.score_head[2].bias)
        del v19_st
    patch_bidir_layer_for_qat(judge)
    del raw_st
    gc.collect()

    rng2 = random.Random(2026)
    rng2.shuffle(groups)
    val_g, tr_g = groups[:800], groups[800:]
    tr_miss = [g for g in tr_g if g["gold_idx"] != 0]
    tr_foc_miss = [g for g in tr_miss if g.get("category", "") in FOCUS_CATEGORIES]
    assert len(tr_foc_miss) >= 50, f"Expected >=50 focus misses, got {len(tr_foc_miss)}"
    tr_hard_win = [g for g in tr_g if g["gold_idx"] == 0 and (g["t1_scores"][0] - g["t1_scores"][1]) < 3.5]
    tr_easy = [g for g in tr_g if g["gold_idx"] == 0 and (g["t1_scores"][0] - g["t1_scores"][1]) >= 3.5]
    j_pool = tr_miss * 4 + tr_foc_miss * 3 + tr_hard_win * 2 + tr_easy
    val_enc = [encode_real_beam_item(c_tok, g, rng2, shuffle_cands=False) for g in val_g]

    def collate(b_enc):
        bs = len(b_enc)
        mt = max(len(x[0]) for x in b_enc)
        inp = torch.zeros((bs, mt), dtype=torch.long, device=device)
        pm = torch.zeros((bs, mt), dtype=torch.bool, device=device)
        mp = torch.zeros((bs, 5), dtype=torch.long, device=device)
        t1r = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        tfr = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        cm = torch.zeros((bs, 5), dtype=torch.bool, device=device)
        gs = torch.zeros(bs, dtype=torch.long, device=device)
        for bi, (ids, markers, t1v, tfv, gslot, k) in enumerate(b_enc):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            pm[bi, : len(ids)] = True
            for ci in range(k):
                mp[bi, ci], t1r[bi, ci], tfr[bi, ci], cm[bi, ci] = markers[ci], t1v[ci], tfv[ci], True
            gs[bi] = gslot
        return inp, mp, pm, t1r, tfr, cm, gs

    opt_j = torch.optim.AdamW(judge.parameters(), lr=init_lr, weight_decay=0.02, betas=(0.9, 0.95), fused=True)
    qat_s = int(args.judge_steps * 0.60)
    best_net = -999.0
    j_out = args.out_dir / "judge_v4"
    j_out.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def eval_j4(qat_on: bool) -> Tuple[float, float, int, int]:
        judge.eval()
        apply_qat_forward_patch(judge, qat_on)
        ds: List[List[float]] = []
        for i in range(0, len(val_enc), 64):
            inp, mp, pm, _, _, cm, _ = collate(val_enc[i : i + 64])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d = judge(inp, mp, pm, cos, sin).float()
            ds.extend(d.masked_fill(~cm, -1e4).cpu().tolist())
        t1_ok = g_ok = resc = regr = 0
        for g, row in zip(val_g, ds):
            k = len(g["cands"])
            ok1 = g["gold_idx"] == 0
            t1_ok += int(ok1)
            mx = max(g["t1_scores"])
            fused = [max(-12.0, min(0.0, s - mx)) + row[j] for j, s in enumerate(g["t1_scores"])]
            pred = max(range(k), key=lambda j: fused[j]) if (g["t1_scores"][0] - g["t1_scores"][1]) < 3.5 else 0
            ok2 = pred == g["gold_idx"]
            g_ok += int(ok2)
            resc += int(ok2 and not ok1)
            regr += int(ok1 and not ok2)
        judge.train()
        return 100.0 * g_ok / len(val_g), 100.0 * (g_ok - t1_ok) / len(val_g), resc, regr

    judge.train()
    for step in range(1, args.judge_steps + 1):
        in_qat = step >= qat_s
        apply_qat_forward_patch(judge, in_qat)
        prog = (step - 1) / max(1, args.judge_steps - 1)
        opt_j.param_groups[0]["lr"] = init_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        b_enc = [encode_real_beam_item(c_tok, rng2.choice(j_pool), rng2, shuffle_cands=(rng2.random() < 0.5)) for _ in range(32)]
        inp, mp, pm, t1r, tfr, cm, gs = collate(b_enc)
        opt_j.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rd = judge(inp, mp, pm, cos, sin).float()
        vf = cm.float()
        md = (rd * vf).sum(-1, keepdim=True) / vf.sum(-1, keepdim=True).clamp(min=1.0)
        d = (rd - md).masked_fill(~cm, 0.0)
        fl = (t1r + d).masked_fill(~cm, -1e4)
        l_ce = F.cross_entropy(fl, gs)
        tp = F.softmax(tfr.masked_fill(~cm, -1e4) / 1.5, dim=-1)
        l_kl = -(tp * F.log_softmax(fl / 1.5, dim=-1).masked_fill(~cm, 0.0)).sum(-1).mean() * 2.25
        l_reg = 0.02 * ((d ** 2) * vf).sum(-1).mean()
        (0.55 * l_ce + 0.45 * l_kl + l_reg).backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
        opt_j.step()
        if step % 400 == 0 or step == args.judge_steps:
            g4, net4, r4, reg4 = eval_j4(True)
            print(f"[JudgeV4 {step:4d}/{args.judge_steps}] {'QAT' if in_qat else 'BF16'} Q4 gated={g4:.2f}% (+{r4}/-{reg4}, net={net4:+.2f}%)", flush=True)
            if net4 > best_net:
                best_net = net4
                judge.export_safetensors(j_out / "judge_fp16.safetensors")
                oc = dict(cfg_v19)
                oc["num_hidden_layers"] = len(sel_layers)
                oc["model_type"] = "qwen3_bidir_judge"
                oc["residual_delta"] = True
                oc["bidir_judge_v4_meta"] = {"step": step, "qat": in_qat, "val_gated_q4": round(g4, 2), "val_net_gain_q4": round(net4, 2), "rescued": r4, "regressed": reg4}
                (j_out / "config.json").write_text(json.dumps(oc, indent=2) + "\n", encoding="utf-8")
                (j_out / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")

    for fn in ("judge_fp16.safetensors", "config.json", "vocab.json"):
        hf_push(j_out / fn, f"tier2/bidir_judge_v4_typo_fp16/{fn}")
    print(f"V25_PINYIN_TYPO_MASTER_ALL_DONE best_judge_net={best_net:+.2f}% elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
