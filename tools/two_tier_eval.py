#!/usr/bin/env python3
"""Evaluate confidence-gated Two-Tier Local MLX Reranking on Chime Tier-1 Top-K dumps.

Zero changes to Tier-1 phonetic/channel costs: Tier-2 computes exact conditional
log-likelihood log P_Tier2(cand | prefix) + closure bonus in a single batched
MLX Metal forward pass over K=5 candidates, then fuses with Tier-1 channel cost
and optional ensemble alpha.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_lm import load


CLOSURE_CHARS = ("。", "，", "！", "？", "\n")
CLOSURE_WEIGHT = 0.25


def is_hit(text: str, expected_alts: list[str]) -> bool:
    return text in expected_alts


def build_prefix_str(left_ctx: str) -> str:
    trimmed = left_ctx.strip()
    if trimmed:
        sliced = trimmed[-96:]
        return sliced if sliced.startswith("。") else "。" + sliced
    return "。，"


def is_open_contextual(left_ctx: str, keys: str, scheme: str) -> bool:
    if not left_ctx.strip():
        return False
    # Matches Chime's `contextual_short_phrase_max_bytes = 12` / single-syllable open mode.
    return len(keys) <= 12


def score_batch_mlx(
    model,
    tokenizer,
    closure_ids: list[int],
    prefix_str: str,
    cand_texts: list[str],
    use_closure: bool,
) -> tuple[list[float], float]:
    """Scores `cand_texts` in ONE batched MLX forward pass. Returns `(lps, elapsed_ms)`."""
    t0 = time.perf_counter()
    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    if not prefix_ids:
        bos = getattr(tokenizer, "bos_token_id", None) or 151643
        prefix_ids = [bos]

    seqs: list[list[int]] = []
    cand_lens: list[int] = []
    for txt in cand_texts:
        full_ids = tokenizer.encode(prefix_str + txt, add_special_tokens=False)
        # Align prefix boundary robustly (if BPE merged across boundary, fall back to separate encode)
        if len(full_ids) > len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
            seq = full_ids
            clen = len(full_ids) - len(prefix_ids)
        else:
            c_ids = tokenizer.encode(txt, add_special_tokens=False)
            seq = prefix_ids + c_ids
            clen = len(c_ids)
        seqs.append(seq)
        cand_lens.append(clen)

    k = len(seqs)
    max_len = max(len(s) for s in seqs)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None) or 0

    padded = [s + [pad_id] * (max_len - len(s)) for s in seqs]
    inp = mx.array(padded, dtype=mx.int32)
    logits = model(inp)  # [K, max_len, V]
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    # Gather per-candidate exact token log-probs & optional closure log-prob.
    p_len = len(prefix_ids)
    out_lps: list[float] = []
    # Pull only the tiny required slices to CPU after a single mx.eval.
    gathered_exprs = []
    closure_exprs = []
    for i in range(k):
        clen = cand_lens[i]
        seq = seqs[i]
        if clen <= 0:
            gathered_exprs.append(mx.array(0.0))
            closure_exprs.append(mx.array(0.0))
            continue
        pos_idx = mx.arange(p_len - 1, p_len - 1 + clen, dtype=mx.int32)
        tok_idx = mx.array(seq[p_len : p_len + clen], dtype=mx.int32)
        row_lps = log_probs[i, pos_idx, tok_idx]
        gathered_exprs.append(mx.sum(row_lps))
        if use_closure and closure_ids:
            last_pos = p_len + clen - 1
            c_idx = mx.array(closure_ids, dtype=mx.int32)
            c_lps = log_probs[i, last_pos, c_idx]
            closure_exprs.append(mx.clip(mx.logsumexp(c_lps), -9.5, 0.0))
        else:
            closure_exprs.append(mx.array(0.0))

    stacked = mx.stack(gathered_exprs)
    c_stacked = mx.stack(closure_exprs)
    mx.eval(stacked, c_stacked)
    base_vals = stacked.tolist()
    clos_vals = c_stacked.tolist()
    for b_v, c_v in zip(base_vals, clos_vals):
        out_lps.append(float(b_v) + (CLOSURE_WEIGHT * float(c_v) if use_closure else 0.0))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out_lps, elapsed_ms


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo or local path for MLX 4-bit model")
    ap.add_argument("--dump", required=True, help="JSONL candidate dump from chime bench")
    ap.add_argument("--top-k", type=int, default=5, help="Number of Tier-1 candidates to rerank")
    ap.add_argument("--label", default="", help="Display label for this suite")
    ap.add_argument("--show-categories", action="store_true", help="Print per-category gain at best config")
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in Path(args.dump).read_text("utf-8").splitlines() if ln.strip()]
    print(f"Loaded {len(rows)} rows from {args.dump} (label={args.label})")

    t_load = time.perf_counter()
    model, tokenizer = load(args.model)
    print(f"Loaded {args.model} in {time.perf_counter() - t_load:.2f}s")

    closure_ids: list[int] = []
    for ch in CLOSURE_CHARS:
        ids = tokenizer.encode(ch, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in closure_ids:
            closure_ids.append(ids[0])

    # Warm up Metal shaders with 3 dummy passes
    for _ in range(3):
        score_batch_mlx(model, tokenizer, closure_ids, "。，", ["今天天气不错", "今天天气不差"], True)

    # Pre-score ALL rows with Tier-2 so we can sweep `(tau, alpha)` instantaneously with exact latencies!
    t2_lps_all: list[list[float]] = []
    t2_ms_all: list[float] = []
    for idx, row in enumerate(rows):
        cands = row["cands"][: args.top_k]
        if len(cands) <= 1:
            t2_lps_all.append([0.0] * len(cands))
            t2_ms_all.append(0.0)
            continue
        prefix_str = build_prefix_str(row["left_ctx"])
        use_clos = not is_open_contextual(row["left_ctx"], row["keys"], row["scheme"])
        lps, ms = score_batch_mlx(
            model, tokenizer, closure_ids, prefix_str, [c["text"] for c in cands], use_clos
        )
        t2_lps_all.append(lps)
        t2_ms_all.append(ms)
        if (idx + 1) % 250 == 0:
            print(f"  scored {idx + 1}/{len(rows)} (recent t2 p50={percentile(t2_ms_all[-250:], 0.5):.1f} ms)", flush=True)

    # Compute Tier-1 baseline & Oracle@K
    n = len(rows)
    t1_hits = 0
    ora_hits = 0
    for row in rows:
        exp = row["expected"]
        cands = row["cands"][: args.top_k]
        if cands and is_hit(cands[0]["text"], exp):
            t1_hits += 1
        if any(is_hit(c["text"], exp) for c in cands):
            ora_hits += 1
    t1_acc = 100.0 * t1_hits / n
    ora_acc = 100.0 * ora_hits / n
    t1_p50 = percentile([r["latency_us"] / 1000.0 for r in rows], 0.5)
    t1_p95 = percentile([r["latency_us"] / 1000.0 for r in rows], 0.95)
    print(
        f"\n=== {args.label or args.dump} | Model: {args.model} | Top-{args.top_k} ===\n"
        f"Tier-1 Baseline: Acc@1={t1_acc:.2f}% ({t1_hits}/{n}) | Oracle@{args.top_k}={ora_acc:.2f}% ({ora_hits}/{n}) | "
        f"Tier-1 p50={t1_p50:.1f}ms p95={t1_p95:.1f}ms | Tier-2 solo p50={percentile(t2_ms_all, 0.5):.1f}ms p95={percentile(t2_ms_all, 0.95):.1f}ms"
    )

    print(
        f"\n{'tau':>6s} {'trig%':>6s} {'alpha':>6s} {'Acc@1':>7s} {'Delta':>7s} {'MRR':>7s} {'comb_p50':>9s} {'comb_p95':>9s}"
    )
    print("-" * 68)

    best_key = (-1.0, 0.0, 0.0)
    best_cfg = (3.5, 0.85)
    for tau in (1.5, 2.5, 3.5, 5.0, 8.0, 999.0):
        for alpha in (0.65, 0.85, 1.0):
            hits = 0
            mrr_sum = 0.0
            trig = 0
            comb_ms: list[float] = []
            for row, t2_lps, t2_ms in zip(rows, t2_lps_all, t2_ms_all):
                exp = row["expected"]
                cands = row["cands"][: args.top_k]
                t1_ms = row["latency_us"] / 1000.0
                margin = (cands[0]["score"] - cands[1]["score"]) if len(cands) >= 2 else 999.0
                if len(cands) >= 2 and margin < tau:
                    trig += 1
                    comb_ms.append(t1_ms + t2_ms)
                    rescored = []
                    for c, lp2 in zip(cands, t2_lps):
                        extra = c["score"] - (c["lm"] + c["chan"])
                        s_new = (1.0 - alpha) * c["lm"] + alpha * lp2 + c["chan"] + extra
                        rescored.append((s_new, c["text"]))
                    rescored.sort(key=lambda x: x[0], reverse=True)
                    ranked = [t for _, t in rescored]
                else:
                    comb_ms.append(t1_ms)
                    ranked = [c["text"] for c in cands]

                if ranked and is_hit(ranked[0], exp):
                    hits += 1
                for r_i, txt in enumerate(ranked, 1):
                    if is_hit(txt, exp):
                        mrr_sum += 1.0 / r_i
                        break

            acc = 100.0 * hits / n
            delta = acc - t1_acc
            mrr = mrr_sum / n
            trig_pct = 100.0 * trig / n
            cp50 = percentile(comb_ms, 0.5)
            cp95 = percentile(comb_ms, 0.95)
            tau_s = "ALL" if tau >= 999.0 else f"{tau:.1f}"
            print(
                f"{tau_s:>6s} {trig_pct:5.1f}% {alpha:6.2f} {acc:6.2f}% {delta:+6.2f}% {mrr:7.4f} {cp50:8.1f}ms {cp95:8.1f}ms"
            )
            if (acc, -trig_pct) > (best_key[0], best_key[1]):
                best_key = (acc, -trig_pct, mrr)
                best_cfg = (tau, alpha)

    if args.show_categories:
        tau, alpha = best_cfg
        print(f"\n--- Per-category breakdown at best config (tau={tau}, alpha={alpha}) ---")
        cat_stats = defaultdict(lambda: [0, 0, 0])  # [n, t1_hit, t2_hit]
        for row, t2_lps in zip(rows, t2_lps_all):
            cat = row["category"]
            exp = row["expected"]
            cands = row["cands"][: args.top_k]
            cat_stats[cat][0] += 1
            if cands and is_hit(cands[0]["text"], exp):
                cat_stats[cat][1] += 1
            margin = (cands[0]["score"] - cands[1]["score"]) if len(cands) >= 2 else 999.0
            if len(cands) >= 2 and margin < tau:
                rescored = []
                for c, lp2 in zip(cands, t2_lps):
                    extra = c["score"] - (c["lm"] + c["chan"])
                    s_new = (1.0 - alpha) * c["lm"] + alpha * lp2 + c["chan"] + extra
                    rescored.append((s_new, c["text"]))
                rescored.sort(key=lambda x: x[0], reverse=True)
                top1 = rescored[0][1]
            else:
                top1 = cands[0]["text"] if cands else ""
            if is_hit(top1, exp):
                cat_stats[cat][2] += 1
        for cat in sorted(cat_stats):
            cn, h1, h2 = cat_stats[cat]
            a1 = 100.0 * h1 / cn
            a2 = 100.0 * h2 / cn
            if h1 != h2:
                print(f"  {cat:28s} ({cn:3d}): {a1:6.2f}% -> {a2:6.2f}% ({a2 - a1:+6.2f}%, {h2 - h1:+d})")


if __name__ == "__main__":
    main()
