#!/usr/bin/env python3
"""Quantize Bidir-Judge v3 -> 4-bit MLX (~88.8 MB) and evaluate residual delta reranking on real Route A Top-5."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_bidir_judge import MlxBidirJudge, is_pure_de_di_de, quantize_judge_mlx


def eval_residual(judge: MlxBidirJudge, dump_path: pathlib.Path, label: str) -> None:
    rows = [json.loads(ln) for ln in dump_path.read_text("utf-8").splitlines() if ln.strip()]
    if rows:
        _ = judge.score_item(rows[0]["left_ctx"], rows[0]["keys"], [c["text"] for c in rows[0]["cands"][:5]])

    scored = []
    latencies = []
    t1_hits = 0
    for r in rows:
        cands = r["cands"][:5]
        expected = set(r["expected"])
        if cands and cands[0]["text"] in expected:
            t1_hits += 1
        if len(cands) >= 2:
            raw_d, ms = judge.score_item(r["left_ctx"], r["keys"], [c["text"] for c in cands])
            mean_d = sum(raw_d) / len(raw_d)
            deltas = [v - mean_d for v in raw_d]
            latencies.append(ms)
        else:
            deltas = [0.0] * len(cands)
        scored.append((r, cands, deltas))

    n = len(rows)
    p50_ms = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0
    print(f"\n=== [{label}] n={n} | Tier-1 Solo: {t1_hits}/{n} ({100*t1_hits/n:.2f}%) | Judge p50={p50_ms:.2f}ms p95={p95_ms:.2f}ms ===")

    best = (-1.0, "")
    for tau in (2.2, 3.0, 4.0, 6.0, 99.0):
        for scale in (0.5, 0.75, 1.0, 1.25, 1.5):
            hits = 0
            mrr = 0.0
            esc = 0
            resc = 0
            regr = 0
            for r, cands, deltas in scored:
                expected = set(r["expected"])
                if not cands:
                    continue
                t1_ok = cands[0]["text"] in expected
                if len(cands) < 2 or (cands[0]["score"] - cands[1]["score"] >= tau):
                    order = list(range(len(cands)))
                elif is_pure_de_di_de(cands[0]["text"], cands[1]["text"]):
                    order = list(range(len(cands)))
                else:
                    esc += 1
                    t1_max = max(c["score"] for c in cands)
                    t1_rel = [max(-12.0, min(0.0, c["score"] - t1_max)) for c in cands]
                    fused = [t1_rel[i] + scale * deltas[i] for i in range(len(cands))]
                    order = sorted(range(len(cands)), key=lambda i: fused[i], reverse=True)
                    if is_pure_de_di_de(cands[0]["text"], cands[order[0]]["text"]):
                        order = list(range(len(cands)))
                ok = cands[order[0]]["text"] in expected
                if ok:
                    hits += 1
                if ok and not t1_ok:
                    resc += 1
                elif t1_ok and not ok:
                    regr += 1
                for rank_i, ci in enumerate(order):
                    if cands[ci]["text"] in expected:
                        mrr += 1.0 / (rank_i + 1)
                        break
            acc = 100.0 * hits / n
            summary = f"tau={tau:<4} scale={scale:<4} -> Acc@1={acc:.2f}% ({hits}/{n}) MRR={mrr/n:.4f} esc={100*esc/n:.1f}% +{resc}/-{regr}"
            if acc > best[0]:
                best = (acc, summary)
            if tau in (3.0, 6.0, 99.0) and scale in (0.75, 1.0, 1.25):
                print("  " + summary)
    print("  BEST: " + best[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-dir", type=pathlib.Path, required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--dev-dump", type=pathlib.Path, required=True)
    ap.add_argument("--holdout-dump", type=pathlib.Path, required=True)
    args = ap.parse_args()

    q4_dir = quantize_judge_mlx(args.judge_dir, args.work_dir / "judge_v3_q4", bits=4, group_size=64, embed_bits=4)
    fp16_dir = quantize_judge_mlx(args.judge_dir, args.work_dir / "judge_v3_fp16", bits=16, group_size=64, embed_bits=16)

    for name, d in [("Bidir-Judge-v3 FP16", fp16_dir), ("Bidir-Judge-v3 Q4 (~88.8MB)", q4_dir)]:
        judge = MlxBidirJudge(d)
        eval_residual(judge, args.dev_dump, f"{name} DEV-1258")
        eval_residual(judge, args.holdout_dump, f"{name} HOLDOUT-1010")


if __name__ == "__main__":
    main()
