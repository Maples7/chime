#!/usr/bin/env python3
"""
Apple Silicon Unified-Memory Speculative Drafting Bandwidth Gate (Paper H10).

Before launching any GPU training run for a Pass-1 ASR speculative draft head (`EAGLE-3`), run this
accounting check to guarantee the proposed draft head satisfies the Edge Speculative Bandwidth
Inequality:

    (draft_block_bytes + draft_head_bytes) * K_steps  <<  (E[accepted] - 1) * target_step_bytes

Why this exists (Paper H10):
  An FP16 2-layer EAGLE-3 head (`117 MB`) with full 151K/51K `lm_head` reached `2.744 tok/verify`
  on A100 yet REGRESSED Apple Silicon latency from `164 ms` to `216-345 ms` because reading
  `~788 MB` of draft + head weights across 4 steps exceeded the memory traffic saved on the
  quantized target decoder. A 4-bit QAT 1L/2L head with a Top-4K short-vocab head (`< 15 MB`)
  flips the inequality cleanly positive.
"""

from __future__ import annotations

import argparse
import sys


def compute_mb(params: float, bits: float, group_size: int = 64) -> float:
    if bits >= 16:
        return params * (bits / 8.0) / (1024 * 1024)
    # Packed weights + FP16 scale & bias per group
    bytes_per_param = (bits / 8.0) + (4.0 / group_size)
    return params * bytes_per_param / (1024 * 1024)


def main() -> int:
    ap = argparse.ArgumentParser(description="H10 Edge Speculative Bandwidth Inequality Check")
    ap.add_argument("--target-mb", type=float, default=560.0, help="Target decoder weights read per token (MB)")
    ap.add_argument("--draft-layers", type=int, default=1, help="Number of draft transformer layers")
    ap.add_argument("--d-model", type=int, default=2048, help="Hidden dimension (1024 for 0.6B, 2048 for 1.7B)")
    ap.add_argument("--d-ff", type=int, default=4096, help="Draft FFN intermediate dimension")
    ap.add_argument("--draft-bits", type=float, default=4.0, help="Draft block weight precision (bits)")
    ap.add_argument("--head-vocab", type=int, default=4096, help="Short-vocabulary head size (e.g. 4096)")
    ap.add_argument("--head-bits", type=float, default=4.0, help="Draft LM head precision (bits)")
    ap.add_argument("--k-steps", type=int, default=4, help="Speculative draft steps per verify")
    ap.add_argument("--expected-accept", type=float, default=2.3, help="Expected accepted tokens per verify (>= 1.0)")
    ap.add_argument("--mem-bw-gbs", type=float, default=273.0, help="Apple Silicon unified memory BW (GB/s)")
    args = ap.parse_args()

    # Transformer layer params: QKV (~3*d^2) + O (d^2) + SwiGLU (3*d*d_ff) + fc fusion (2*d^2 on layer 0)
    per_layer_params = 4.0 * args.d_model * args.d_model + 3.0 * args.d_model * args.d_ff
    draft_block_params = args.draft_layers * per_layer_params + 2.0 * args.d_model * args.d_model
    head_params = args.head_vocab * args.d_model

    draft_block_mb = compute_mb(draft_block_params, args.draft_bits)
    head_mb = compute_mb(head_params, args.head_bits)
    draft_total_mb = draft_block_mb + head_mb
    draft_traffic_mb = draft_total_mb * args.k_steps

    # Target verification reads target weights once for `(1 + K)` tokens instead of `expected_accept` times.
    baseline_traffic_mb = args.expected_accept * args.target_mb
    spec_traffic_mb = args.target_mb + draft_traffic_mb
    net_speedup = baseline_traffic_mb / spec_traffic_mb
    saved_mb = baseline_traffic_mb - spec_traffic_mb

    print(f"Draft footprint    : {draft_total_mb:6.2f} MB (blocks={draft_block_mb:.2f} MB, top-{args.head_vocab} head={head_mb:.2f} MB)")
    print(f"Draft traffic (K={args.k_steps}): {draft_traffic_mb:6.2f} MB / verify step")
    print(f"Baseline traffic   : {baseline_traffic_mb:6.2f} MB for {args.expected_accept:.2f} tokens")
    print(f"Speculative total  : {spec_traffic_mb:6.2f} MB (net delta={saved_mb:+.2f} MB)")
    print(f"Predicted BW ratio : {net_speedup:.2f}x (est. @ {args.mem_bw_gbs:.0f} GB/s)")

    if net_speedup < 1.25:
        print("[VETO / H10] Insufficient bandwidth margin (< 1.25x). Shrink draft bits or head vocab before training!")
        return 1
    print("[PASS / H10] Bandwidth-safe for Apple Silicon unified memory.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
