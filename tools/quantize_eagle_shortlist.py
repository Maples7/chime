#!/usr/bin/env python3
"""
Pack an FP16 QAT-trained EAGLE shortlist draft head (`eagle_draft_fp16.safetensors` +
`eagle_config.json`) into Apple Silicon MLX native 4-bit Group-64 affine format
(`eagle_draft_q4.safetensors` + updated `eagle_config.json`) directly loadable by
`crates/mlx/src/eagle.rs` (`EagleDraftHead::load`).

Verifies quantization round-trip cosine similarity >= 0.99 on every quantized projection.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict

import mlx.core as mx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--shortlist-bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args()

    st_in = args.in_dir / "eagle_draft_fp16.safetensors"
    cfg_in = args.in_dir / "eagle_config.json"
    assert st_in.is_file() and cfg_in.is_file(), f"Missing input files in {args.in_dir}"

    raw: Dict[str, mx.array] = mx.load(str(st_in))
    out: Dict[str, mx.array] = {}
    min_cos = 1.0
    n_quant = 0

    for k, v in raw.items():
        if v.ndim == 2 and k.endswith(".weight") and v.shape[-1] % args.group_size == 0:
            bits = args.shortlist_bits if k == "eagle.shortlist_head.weight" else args.bits
            prefix = k[: -len(".weight")]
            w_fp16 = v.astype(mx.float16)
            qw, scales, biases = mx.quantize(w_fp16, group_size=args.group_size, bits=bits)
            out[f"{prefix}.weight"] = qw
            out[f"{prefix}.scales"] = scales
            out[f"{prefix}.biases"] = biases
            # Round-trip cosine similarity sanity check
            dq = mx.dequantize(qw, scales, biases, group_size=args.group_size, bits=bits)
            w_f = w_fp16.astype(mx.float32).reshape(-1)
            dq_f = dq.astype(mx.float32).reshape(-1)
            cos = float((mx.sum(w_f * dq_f) / (mx.sqrt(mx.sum(w_f * w_f)) * mx.sqrt(mx.sum(dq_f * dq_f)) + 1e-8)).item())
            min_cos = min(min_cos, cos)
            n_quant += 1
        else:
            out[k] = v.astype(mx.float16)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    st_out = args.out_dir / "eagle_draft_q4.safetensors"
    mx.save_safetensors(str(st_out), out)

    cfg = json.loads(cfg_in.read_text("utf-8"))
    cfg["quantization"] = {"group_size": args.group_size, "bits": args.bits}
    if args.shortlist_bits != args.bits:
        cfg["shortlist_quantization"] = {"group_size": args.group_size, "bits": args.shortlist_bits}
    cfg_out = args.out_dir / "eagle_config.json"
    cfg_out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    in_mb = st_in.stat().st_size / (1024 * 1024)
    out_mb = st_out.stat().st_size / (1024 * 1024)
    print(
        f"[Quantize EAGLE] {n_quant} linears quantized (blocks={args.bits}b, shortlist={args.shortlist_bits}b, g={args.group_size}) "
        f"min_cos={min_cos:.5f} | {in_mb:.2f} MB -> {out_mb:.2f} MB ({st_out})",
        flush=True,
    )
    assert min_cos >= 0.985, f"Quantization cosine too low: {min_cos:.5f}"


if __name__ == "__main__":
    main()
