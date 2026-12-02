#!/usr/bin/env python3
"""Quantize Bidir-Judge v2 FP16 -> 4-bit MLX (~95 MB) and evaluate both FP16 & 4-bit on dumped Route A Top-5 JSONL."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, "/Users/tchen/projects/mycode/rust/chime/tools")
from distill_v15_cached import CompactTokenizer  # noqa: E402


def quantize_judge_mlx(in_dir: pathlib.Path, out_dir: pathlib.Path, bits: int = 4, group_size: int = 64, embed_bits: int = 4) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((in_dir / "config.json").read_text("utf-8"))
    st_path = in_dir / "judge_fp16.safetensors"
    if not st_path.exists():
        st_path = in_dir / "model.safetensors"
    st = load_file(str(st_path))
    num_layers = int(cfg["num_hidden_layers"])

    mlx_q: Dict[str, mx.array] = {}
    embed = mx.array(st["model.embed_tokens.weight"].to(torch.float16).numpy())
    if embed_bits == 16:
        mlx_q["model.embed_tokens.weight"] = embed
    else:
        wq, sc, bi = mx.quantize(embed, group_size=group_size, bits=embed_bits)
        mlx_q["model.embed_tokens.weight"] = wq
        mlx_q["model.embed_tokens.scales"] = sc
        mlx_q["model.embed_tokens.biases"] = bi

    for k in (
        "model.norm.weight",
        "score_head.0.weight",
        "score_head.0.bias",
        "score_head.2.weight",
        "score_head.2.bias",
    ):
        mlx_q[k] = mx.array(st[k].to(torch.float16).numpy())

    for li in range(num_layers):
        p = f"model.layers.{li}"
        for suf in (
            "input_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "post_attention_layernorm.weight",
        ):
            mlx_q[f"{p}.{suf}"] = mx.array(st[f"{p}.{suf}"].to(torch.float16).numpy())
        for proj in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            arr = mx.array(st[f"{p}.{proj}.weight"].to(torch.float16).numpy())
            if bits == 16:
                mlx_q[f"{p}.{proj}.weight"] = arr
            else:
                wq, sc, bi = mx.quantize(arr, group_size=group_size, bits=bits)
                mlx_q[f"{p}.{proj}.weight"] = wq
                mlx_q[f"{p}.{proj}.scales"] = sc
                mlx_q[f"{p}.{proj}.biases"] = bi

    out_st = out_dir / "model.safetensors"
    mx.save_safetensors(str(out_st), mlx_q)
    cfg_out = dict(cfg)
    cfg_out["model_type"] = "qwen3_bidir_judge"
    cfg_out["quantization"] = {"bits": bits, "group_size": group_size, "embed_bits": embed_bits, "embed_group_size": group_size}
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2), "utf-8")
    (out_dir / "vocab.json").write_text((in_dir / "vocab.json").read_text("utf-8"), "utf-8")
    mb = out_st.stat().st_size / (1024 * 1024)
    print(f"Exported Bidir-Judge ({bits}b / embed {embed_bits}b, g={group_size}) -> {out_dir} ({mb:.2f} MB)")
    return out_dir


class MlxBidirJudge:
    def __init__(self, model_dir: pathlib.Path) -> None:
        self.cfg = json.loads((model_dir / "config.json").read_text("utf-8"))
        self.vocab = json.loads((model_dir / "vocab.json").read_text("utf-8"))
        self.tok = CompactTokenizer(self.vocab)
        self.w = mx.load(str(model_dir / "model.safetensors"))
        self.n_layers = int(self.cfg["num_hidden_layers"])
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.n_kv = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(self.cfg.get("rope_theta", 1e6))
        qcfg = self.cfg.get("quantization", {})
        self.bits = int(qcfg.get("bits", 16))
        self.gs = int(qcfg.get("group_size", 64))
        self.embed_bits = int(qcfg.get("embed_bits", self.bits))
        self.embed_gs = int(qcfg.get("embed_group_size", self.gs))
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def _linear(self, x: mx.array, prefix: str) -> mx.array:
        if f"{prefix}.scales" in self.w:
            return mx.quantized_matmul(
                x,
                self.w[f"{prefix}.weight"],
                self.w[f"{prefix}.scales"],
                self.w[f"{prefix}.biases"],
                transpose=True,
                group_size=self.gs,
                bits=self.bits,
            )
        return x @ self.w[f"{prefix}.weight"].T

    def _embed(self, ids: mx.array) -> mx.array:
        w = self.w["model.embed_tokens.weight"]
        if "model.embed_tokens.scales" in self.w:
            wq = w[ids]
            sc = self.w["model.embed_tokens.scales"][ids]
            bi = self.w["model.embed_tokens.biases"][ids]
            return mx.dequantize(wq, sc, bi, group_size=self.embed_gs, bits=self.embed_bits)
        return w[ids]

    def score_item(self, left_ctx: str, keys: str, cands: List[str]) -> Tuple[List[float], float]:
        ids: List[int] = [0]
        if left_ctx:
            ids.extend(self.tok.encode(left_ctx[-24:]))
        ids.extend(self.tok.encode("|" + keys[:48]))
        markers: List[int] = []
        for idx, c in enumerate(cands):
            markers.append(len(ids))
            ids.extend(self.tok.encode(f"|{idx + 1}:"))
            ids.extend(self.tok.encode(c))
        ids = ids[:250]
        markers = [min(p, len(ids) - 1) for p in markers]

        t0 = time.perf_counter()
        id_arr = mx.array([ids], dtype=mx.int32)
        x = self._embed(id_arr)  # [1, T, D]
        b, t, _ = x.shape

        for li in range(self.n_layers):
            p = f"model.layers.{li}"
            h = mx.fast.rms_norm(x, self.w[f"{p}.input_layernorm.weight"], self.eps)
            q = self._linear(h, f"{p}.self_attn.q_proj").reshape(b, t, self.n_heads, self.head_dim)
            k = self._linear(h, f"{p}.self_attn.k_proj").reshape(b, t, self.n_kv, self.head_dim)
            v = self._linear(h, f"{p}.self_attn.v_proj").reshape(b, t, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rms_norm(q, self.w[f"{p}.self_attn.q_norm.weight"], self.eps).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(k, self.w[f"{p}.self_attn.k_norm.weight"], self.eps).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            # Full bidirectional attention (mask=None)!
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
            attn = attn.transpose(0, 2, 1, 3).reshape(b, t, self.n_heads * self.head_dim)
            x = x + self._linear(attn, f"{p}.self_attn.o_proj")

            h2 = mx.fast.rms_norm(x, self.w[f"{p}.post_attention_layernorm.weight"], self.eps)
            gate = self._linear(h2, f"{p}.mlp.gate_proj")
            up = self._linear(h2, f"{p}.mlp.up_proj")
            mlp = self._linear(nn.silu(gate) * up, f"{p}.mlp.down_proj")
            x = x + mlp

        x = mx.fast.rms_norm(x, self.w["model.norm.weight"], self.eps)
        m_arr = mx.array(markers, dtype=mx.int32)
        cand_h = x[0, m_arr, :]  # [K, D]
        h_s = nn.silu(cand_h @ self.w["score_head.0.weight"].T + self.w["score_head.0.bias"])
        logits = (h_s @ self.w["score_head.2.weight"].T + self.w["score_head.2.bias"]).squeeze(-1)
        mx.eval(logits)
        ms = (time.perf_counter() - t0) * 1000.0
        return [float(v) for v in logits.tolist()], ms


def is_pure_de_di_de(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    diffs = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            if ca in "的地得" and cb in "的地得":
                diffs += 1
            else:
                return False
    return diffs > 0


def evaluate(judge: MlxBidirJudge, dump_path: pathlib.Path, label: str) -> None:
    rows = [json.loads(ln) for ln in dump_path.read_text("utf-8").splitlines() if ln.strip()]
    # Warmup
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
            j_logits, ms = judge.score_item(r["left_ctx"], r["keys"], [c["text"] for c in cands])
            latencies.append(ms)
        else:
            j_logits = [0.0] * len(cands)
        scored.append((r, cands, j_logits))

    n = len(rows)
    p50_ms = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0
    print(f"\n=== [{label}] n={n} | Tier-1 Solo: {t1_hits}/{n} ({100*t1_hits/n:.2f}%) | Judge p50={p50_ms:.2f}ms p95={p95_ms:.2f}ms ===")

    # Sweep gating margin & fusion weight beta (T1_score + beta * judge_log_softmax or raw judge logit)
    best = (0.0, "")
    for tau in (1.5, 2.2, 3.0, 4.0, 99.0):
        for beta in (0.5, 1.0, 1.5, 2.5, 4.0, 100.0):
            hits = 0
            mrr = 0.0
            esc = 0
            rescued = 0
            regressed = 0
            for r, cands, j_logits in scored:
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
                    # Normalize judge logits via log_softmax
                    mx_j = max(j_logits)
                    lse = mx_j + math.log(sum(math.exp(v - mx_j) for v in j_logits))
                    j_lsm = [v - lse for v in j_logits]
                    if beta >= 50.0:
                        fused = j_lsm
                    else:
                        fused = [cands[i]["score"] + beta * j_lsm[i] for i in range(len(cands))]
                    order = sorted(range(len(cands)), key=lambda i: fused[i], reverse=True)
                    if is_pure_de_di_de(cands[0]["text"], cands[order[0]]["text"]):
                        order = list(range(len(cands)))
                top1 = cands[order[0]]["text"]
                ok = top1 in expected
                if ok:
                    hits += 1
                if ok and not t1_ok:
                    rescued += 1
                elif t1_ok and not ok:
                    regressed += 1
                for rank_i, ci in enumerate(order):
                    if cands[ci]["text"] in expected:
                        mrr += 1.0 / (rank_i + 1)
                        break
            acc = 100.0 * hits / n
            summary = f"tau={tau:<4} beta={beta:<5} -> Acc@1={acc:.2f}% ({hits}/{n}) MRR={mrr/n:.4f} esc={100*esc/n:.1f}% +{rescued}/-{regressed}"
            if acc > best[0]:
                best = (acc, summary)
            if (tau in (2.2, 3.0) and beta in (1.0, 1.5, 2.5, 100.0)) or (tau == 99.0 and beta == 100.0):
                print("  " + summary)
    print("  BEST: " + best[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-fp16-dir", type=pathlib.Path, required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--dev-dump", type=pathlib.Path, required=True)
    ap.add_argument("--holdout-dump", type=pathlib.Path, required=True)
    args = ap.parse_args()

    q4_dir = quantize_judge_mlx(args.judge_fp16_dir, args.work_dir / "judge_q4_g64", bits=4, group_size=64, embed_bits=4)
    q8e4l_dir = quantize_judge_mlx(args.judge_fp16_dir, args.work_dir / "judge_e8l4_g64", bits=4, group_size=64, embed_bits=8)
    fp16_dir = quantize_judge_mlx(args.judge_fp16_dir, args.work_dir / "judge_fp16", bits=16, group_size=64, embed_bits=16)

    for name, d in [("Bidir-Judge-v2 FP16", fp16_dir), ("Bidir-Judge-v2 e8_l4", q8e4l_dir), ("Bidir-Judge-v2 q4 (~95MB)", q4_dir)]:
        judge = MlxBidirJudge(d)
        evaluate(judge, args.dev_dump, f"{name} DEV-1258")
        evaluate(judge, args.holdout_dump, f"{name} HOLDOUT-1010")


if __name__ == "__main__":
    main()
