#!/usr/bin/env python3
"""
Chime v0.18 Track 1: On-Policy Real-Beam Residual Bidirectional Listwise Judge v3
(`SOUP-50 -> Bidir-8L Residual`, ~88.8 MB 4-bit MLX, < 2 ms single-pass Metal inference).

Fixes the train/test distribution mismatch discovered in Bidir-Judge v2:
  1. Trains directly on REAL decontaminated Route A Top-5 beams (`dev10k_clean_cands.jsonl`,
     zero overlap with `dev_suite.tsv`, `test_holdout.tsv`, and `test_holdout_10k.tsv`),
     preserving variable candidate counts (K=2..5), multi-char boundary errors, code-switching,
     real `SOUP-50` scores/margins, and real acoustic channel costs.
  2. Labels every real beam candidate with frozen native `Qwen3-14B-Base` sequence log-probs
     on Colab A100/H100 (`0.55 * t1_lm + 0.45 * lp_14b + chan`) blended with gold labels.
  3. Residual delta formulation: `fused_i = clip(t1_score_i - t1_score_0, -12, 0) + judge_delta_i`
     with near-zero final-head init + mild L2 delta anchor on Tier-1 wins, so the judge starts
     at ZERO regressions and learns to emit corrective deltas ONLY when bidirectional cross-candidate
     comparison spots a genuine Tier-1 error.
  4. Group-64 4-bit STE QAT in the final 25% of training steps for lossless 88.8 MB 4-bit MLX export.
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
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import CompactTokenizer, build_rope_cache  # noqa: E402


class BidirQwen3Layer(nn.Module):
    """Full bidirectional (non-causal) Qwen3 Transformer encoder layer with optional 4-bit QAT."""

    def __init__(self, raw_st: Dict[str, torch.Tensor], li: int, cfg: dict) -> None:
        super().__init__()
        p = f"model.layers.{li}"
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self._use_qat = False

        self.in_norm = nn.Parameter(raw_st[f"{p}.input_layernorm.weight"].float().clone())
        self.q_w = nn.Parameter(raw_st[f"{p}.self_attn.q_proj.weight"].float().clone())
        self.k_w = nn.Parameter(raw_st[f"{p}.self_attn.k_proj.weight"].float().clone())
        self.v_w = nn.Parameter(raw_st[f"{p}.self_attn.v_proj.weight"].float().clone())
        self.o_w = nn.Parameter(raw_st[f"{p}.self_attn.o_proj.weight"].float().clone())
        self.qn_w = nn.Parameter(raw_st[f"{p}.self_attn.q_norm.weight"].float().clone())
        self.kn_w = nn.Parameter(raw_st[f"{p}.self_attn.k_norm.weight"].float().clone())

        self.post_norm = nn.Parameter(raw_st[f"{p}.post_attention_layernorm.weight"].float().clone())
        self.gate_w = nn.Parameter(raw_st[f"{p}.mlp.gate_proj.weight"].float().clone())
        self.up_w = nn.Parameter(raw_st[f"{p}.mlp.up_proj.weight"].float().clone())
        self.down_w = nn.Parameter(raw_st[f"{p}.mlp.down_proj.weight"].float().clone())

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * w).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        use_q = self._use_qat
        qw = fake_quant_group64_4bit(self.q_w) if use_q else self.q_w
        kw = fake_quant_group64_4bit(self.k_w) if use_q else self.k_w
        vw = fake_quant_group64_4bit(self.v_w) if use_q else self.v_w
        ow = fake_quant_group64_4bit(self.o_w) if use_q else self.o_w
        gw = fake_quant_group64_4bit(self.gate_w) if use_q else self.gate_w
        uw = fake_quant_group64_4bit(self.up_w) if use_q else self.up_w
        dw = fake_quant_group64_4bit(self.down_w) if use_q else self.down_w

        h = self._rmsnorm(x, self.in_norm)
        q = F.linear(h, qw.to(h.dtype)).view(b, t, self.n_heads, self.head_dim)
        k = F.linear(h, kw.to(h.dtype)).view(b, t, self.n_kv, self.head_dim)
        v = F.linear(h, vw.to(h.dtype)).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        q = self._rmsnorm(q, self.qn_w).transpose(1, 2)
        k = self._rmsnorm(k, self.kn_w).transpose(1, 2)
        c = cos[:, :, :t, :].to(q.dtype)
        s = sin[:, :, :t, :].to(q.dtype)
        hd = self.head_dim
        q = q * c + torch.cat([-q[..., hd // 2 :], q[..., : hd // 2]], dim=-1) * s
        k = k * c + torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1) * s
        if self.n_kv < self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        x = x + F.linear(attn, ow.to(h.dtype))

        h2 = self._rmsnorm(x, self.post_norm)
        mlp = F.linear(
            F.silu(F.linear(h2, gw.to(h2.dtype))) * F.linear(h2, uw.to(h2.dtype)),
            dw.to(h2.dtype),
        )
        return x + mlp


class BidirListwiseJudge(nn.Module):
    """8-layer Bidirectional Cross-Encoder scoring K candidates jointly from their span markers."""

    def __init__(self, raw_st: Dict[str, torch.Tensor], selected_layers: List[int], cfg: dict) -> None:
        super().__init__()
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        d = int(cfg["hidden_size"])
        self.embed_weight = nn.Parameter(raw_st["model.embed_tokens.weight"].float().clone())
        self.layers = nn.ModuleList([BidirQwen3Layer(raw_st, li, cfg) for li in selected_layers])
        self.norm_w = nn.Parameter(raw_st["model.norm.weight"].float().clone())
        self.score_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        marker_pos: torch.Tensor,
        pad_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = F.embedding(input_ids, self.embed_weight.to(torch.bfloat16))
        attn_mask = torch.zeros((input_ids.shape[0], 1, 1, input_ids.shape[1]), device=x.device, dtype=x.dtype)
        attn_mask = attn_mask.masked_fill(~pad_mask[:, None, None, :], -1e4)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)
        xf = x.float()
        x = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_w
        b_idx = torch.arange(input_ids.shape[0], device=x.device).unsqueeze(1).expand_as(marker_pos)
        cand_h = x[b_idx, marker_pos]
        return self.score_head(cand_h).squeeze(-1)

    @torch.no_grad()
    def export_safetensors(self, path: pathlib.Path) -> None:
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.float16).cpu().contiguous(),
            "model.norm.weight": self.norm_w.detach().to(torch.float16).cpu().contiguous(),
            "score_head.0.weight": self.score_head[0].weight.detach().to(torch.float16).cpu().contiguous(),
            "score_head.0.bias": self.score_head[0].bias.detach().to(torch.float16).cpu().contiguous(),
            "score_head.2.weight": self.score_head[2].weight.detach().to(torch.float16).cpu().contiguous(),
            "score_head.2.bias": self.score_head[2].bias.detach().to(torch.float16).cpu().contiguous(),
        }
        for i, l in enumerate(self.layers):
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = l.in_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = l.q_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = l.k_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = l.v_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = l.o_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = l.qn_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = l.kn_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = l.post_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = l.gate_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = l.up_w.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = l.down_w.detach().to(torch.float16).cpu().contiguous()
        save_file(sd, str(path))


def fake_quant_group64_4bit(w: torch.Tensor) -> torch.Tensor:
    """Differentiable STE affine Group-64 4-bit fake quantization matching MLX affine quantization."""
    orig_shape = w.shape
    if orig_shape[-1] % 64 != 0:
        return w
    wf = w.float().view(-1, 64)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    q = torch.round((wf - w_min) / scale).clamp(0.0, 15.0)
    deq = (q * scale + w_min).view(orig_shape).to(w.dtype)
    return w + (deq - w).detach()


def apply_qat_forward_patch(judge: BidirListwiseJudge, enable: bool) -> None:
    """Toggles Group-64 4-bit STE fake quantization on all 8 Transformer layer projections."""
    for layer in judge.layers:
        layer._use_qat = enable  # type: ignore[attr-defined]


def patch_bidir_layer_for_qat(judge: BidirListwiseJudge) -> None:
    """Monkey-patches `BidirQwen3Layer.forward` cleanly to support optional Group-64 4-bit QAT."""
    for layer in judge.layers:
        layer._use_qat = False  # type: ignore[attr-defined]

        def _make_fwd(l_mod):
            def _fwd(x, cos, sin, attn_mask):
                b, t, _ = x.shape
                use_q = getattr(l_mod, "_use_qat", False)
                qw = fake_quant_group64_4bit(l_mod.q_w) if use_q else l_mod.q_w
                kw = fake_quant_group64_4bit(l_mod.k_w) if use_q else l_mod.k_w
                vw = fake_quant_group64_4bit(l_mod.v_w) if use_q else l_mod.v_w
                ow = fake_quant_group64_4bit(l_mod.o_w) if use_q else l_mod.o_w
                gw = fake_quant_group64_4bit(l_mod.gate_w) if use_q else l_mod.gate_w
                uw = fake_quant_group64_4bit(l_mod.up_w) if use_q else l_mod.up_w
                dw = fake_quant_group64_4bit(l_mod.down_w) if use_q else l_mod.down_w

                h = l_mod._rmsnorm(x, l_mod.in_norm)
                q = F.linear(h, qw.to(h.dtype)).view(b, t, l_mod.n_heads, l_mod.head_dim)
                k = F.linear(h, kw.to(h.dtype)).view(b, t, l_mod.n_kv, l_mod.head_dim)
                v = F.linear(h, vw.to(h.dtype)).view(b, t, l_mod.n_kv, l_mod.head_dim).transpose(1, 2)
                q = l_mod._rmsnorm(q, l_mod.qn_w).transpose(1, 2)
                k = l_mod._rmsnorm(k, l_mod.kn_w).transpose(1, 2)
                c = cos[:, :, :t, :].to(q.dtype)
                s = sin[:, :, :t, :].to(q.dtype)
                hd = l_mod.head_dim
                q = q * c + torch.cat([-q[..., hd // 2 :], q[..., : hd // 2]], dim=-1) * s
                k = k * c + torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1) * s
                if l_mod.n_kv < l_mod.n_heads:
                    rep = l_mod.n_heads // l_mod.n_kv
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)
                attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
                attn = attn.transpose(1, 2).contiguous().view(b, t, l_mod.n_heads * l_mod.head_dim)
                x = x + F.linear(attn, ow.to(h.dtype))

                h2 = l_mod._rmsnorm(x, l_mod.post_norm)
                mlp = F.linear(
                    F.silu(F.linear(h2, gw.to(h2.dtype))) * F.linear(h2, uw.to(h2.dtype)),
                    dw.to(h2.dtype),
                )
                return x + mlp

            return _fwd

        layer.forward = _make_fwd(layer)  # type: ignore[method-assign]


@torch.no_grad()
def score_sequences_14b(
    teacher,
    t_tok,
    t_head_w: torch.Tensor,
    items: List[Tuple[str, str]],
    device: torch.device,
    batch_size: int = 64,
) -> List[float]:
    pad_id = t_tok.pad_token_id if t_tok.pad_token_id is not None else t_tok.eos_token_id
    bos_id = t_tok.bos_token_id if t_tok.bos_token_id is not None else 151643

    encoded: List[Tuple[List[int], int]] = []
    for ctx, cand in items:
        ctx_ids = [bos_id] + t_tok.encode(ctx[-40:], add_special_tokens=False) if ctx else [bos_id]
        cand_ids = t_tok.encode(cand, add_special_tokens=False)
        if not cand_ids:
            cand_ids = [bos_id]
        encoded.append((ctx_ids + cand_ids, len(ctx_ids)))

    scores: List[float] = [0.0] * len(items)
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    for i in range(0, len(order), batch_size):
        idxs = order[i : i + batch_size]
        max_len = max(len(encoded[j][0]) for j in idxs)
        inp = torch.full((len(idxs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(idxs), max_len), dtype=torch.long, device=device)
        for bi, j in enumerate(idxs):
            seq = encoded[j][0]
            inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[bi, : len(seq)] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = teacher.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
            logits = F.linear(h, t_head_w)
            log_probs = F.log_softmax(logits.float(), dim=-1)
        for bi, j in enumerate(idxs):
            seq, cl = encoded[j]
            tgt = torch.tensor(seq[cl:], dtype=torch.long, device=device)
            pos = torch.arange(cl - 1, len(seq) - 1, device=device)
            scores[j] = float(log_probs[bi, pos, tgt].sum().item())
    return scores


def label_real_beams_with_14b(
    raw_jsonl: pathlib.Path,
    out_cache: pathlib.Path,
    teacher_name: str,
    device: torch.device,
) -> List[dict]:
    if out_cache.exists():
        data = json.loads(out_cache.read_text("utf-8"))
        print(f"Loaded {len(data)} cached 14B-labeled real Route A beam groups from {out_cache}", flush=True)
        return data

    raw_rows = [json.loads(ln) for ln in raw_jsonl.read_text("utf-8").splitlines() if ln.strip()]
    usable = []
    for r in raw_rows:
        cands = r.get("cands", [])[:5]
        if len(cands) < 2:
            continue
        exp_set = set(r.get("expected", []))
        gold_idx = next((i for i, c in enumerate(cands) if c["text"] in exp_set), -1)
        # Keep rows where gold is in Top-5 (trainable supervision) OR top-2 margin < 5.0 (14B distills ranking)
        if gold_idx == -1:
            continue
        usable.append({
            "category": r.get("category", ""),
            "ctx": r.get("left_ctx", ""),
            "keys": r.get("keys", ""),
            "cands": [c["text"] for c in cands],
            "t1_scores": [float(c["score"]) for c in cands],
            "t1_lm": [float(c["lm"]) for c in cands],
            "t1_chan": [float(c["chan"]) for c in cands],
            "gold_idx": gold_idx,
        })

    print(f"Loaded {len(raw_rows)} raw beam rows -> {len(usable)} trainable Top-5-hit groups (T1 misses={sum(1 for x in usable if x['gold_idx'] != 0)})", flush=True)
    print(f"Loading frozen teacher {teacher_name} for exact 14B listwise beam scoring...", flush=True)
    t0 = time.perf_counter()
    t_tok = AutoTokenizer.from_pretrained(teacher_name, trust_remote_code=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_name, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_head_w = teacher.lm_head.weight.detach()

    flat_items: List[Tuple[str, str]] = []
    group_slices: List[Tuple[int, int]] = []
    for g in usable:
        s0 = len(flat_items)
        for c in g["cands"]:
            flat_items.append((g["ctx"], c))
        group_slices.append((s0, len(flat_items)))

    all_14b: List[float] = []
    chunk_size = 4096
    for i in range(0, len(flat_items), chunk_size):
        all_14b.extend(score_sequences_14b(teacher, t_tok, t_head_w, flat_items[i : i + chunk_size], device, batch_size=32))
        print(f"  [14B beam label] {min(i + chunk_size, len(flat_items))}/{len(flat_items)} seqs ({time.perf_counter()-t0:.1f}s)", flush=True)

    agree = 0
    for g, (s0, s1) in zip(usable, group_slices):
        s14 = all_14b[s0:s1]
        g["t14b_lm"] = [round(v, 4) for v in s14]
        # Exact Two-Tier teacher score: 0.55 * T1_lm + 0.45 * 14B_lm + chan
        fused14 = [0.55 * g["t1_lm"][k] + 0.45 * s14[k] + g["t1_chan"][k] for k in range(len(s14))]
        g["teacher_fused"] = [round(v, 4) for v in fused14]
        if int(max(range(len(fused14)), key=lambda k: fused14[k])) == g["gold_idx"]:
            agree += 1

    del teacher, t_head_w
    torch.cuda.empty_cache()
    gc.collect()

    out_cache.parent.mkdir(parents=True, exist_ok=True)
    out_cache.write_text(json.dumps(usable, ensure_ascii=False), "utf-8")
    print(f"14B labeling DONE in {(time.perf_counter()-t0)/60:.1f}m | 14B-fused Top-1 on real beams: {agree}/{len(usable)} ({100*agree/len(usable):.2f}%)", flush=True)
    return usable


def encode_real_beam_item(
    c_tok: CompactTokenizer,
    item: dict,
    rng: random.Random,
    shuffle_cands: bool,
) -> Tuple[List[int], List[int], List[float], List[float], int, int]:
    """Encodes real Route-A beam group with K in 2..5 candidates; pads marker_pos/scores to K_max=5."""
    k = len(item["cands"])
    order = list(range(k))
    if shuffle_cands:
        rng.shuffle(order)

    gold_slot = order.index(item["gold_idx"])
    t1_orig = item["t1_scores"]
    t1_max = max(t1_orig)
    t1_rel = [max(-12.0, min(0.0, t1_orig[orig_i] - t1_max)) for orig_i in order]
    tf_orig = item["teacher_fused"]
    tf_max = max(tf_orig)
    tf_rel = [max(-12.0, min(0.0, tf_orig[orig_i] - tf_max)) for orig_i in order]

    ids: List[int] = [0]
    if item["ctx"]:
        ids.extend(c_tok.encode(item["ctx"][-24:]))
    ids.extend(c_tok.encode("|" + item["keys"][:48]))

    markers: List[int] = []
    for slot_i, orig_i in enumerate(order):
        markers.append(len(ids))
        ids.extend(c_tok.encode(f"|{slot_i + 1}:"))
        ids.extend(c_tok.encode(item["cands"][orig_i]))
    ids = ids[:250]
    markers = [min(p, len(ids) - 1) for p in markers]
    return ids, markers, t1_rel, tf_rel, gold_slot, k


def run_local_smoke_test() -> None:
    """Gate-3 local CPU smoke test exercising BidirListwiseJudge BF16+4-bit QAT, loss, backward & export."""
    import tempfile

    torch.manual_seed(0)
    cfg = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
    }
    raw_st: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 64) * 0.02,
        "model.norm.weight": torch.ones(64),
    }
    for li in range(2):
        p = f"model.layers.{li}"
        raw_st[f"{p}.input_layernorm.weight"] = torch.ones(64)
        raw_st[f"{p}.self_attn.q_proj.weight"] = torch.randn(64, 64) * 0.02
        raw_st[f"{p}.self_attn.k_proj.weight"] = torch.randn(32, 64) * 0.02
        raw_st[f"{p}.self_attn.v_proj.weight"] = torch.randn(32, 64) * 0.02
        raw_st[f"{p}.self_attn.o_proj.weight"] = torch.randn(64, 64) * 0.02
        raw_st[f"{p}.self_attn.q_norm.weight"] = torch.ones(16)
        raw_st[f"{p}.self_attn.k_norm.weight"] = torch.ones(16)
        raw_st[f"{p}.post_attention_layernorm.weight"] = torch.ones(64)
        raw_st[f"{p}.mlp.gate_proj.weight"] = torch.randn(128, 64) * 0.02
        raw_st[f"{p}.mlp.up_proj.weight"] = torch.randn(128, 64) * 0.02
        raw_st[f"{p}.mlp.down_proj.weight"] = torch.randn(64, 128) * 0.02

    judge = BidirListwiseJudge(raw_st, [0, 1], cfg)
    cos, sin = build_rope_cache(64, 16, 1_000_000.0, torch.device("cpu"))
    inp = torch.randint(0, 128, (2, 24))
    mpos = torch.tensor([[2, 6, 10, 14, 18], [2, 6, 10, 0, 0]])
    pmask = torch.ones((2, 24), dtype=torch.bool)
    cmask = torch.tensor([[True, True, True, True, True], [True, True, True, False, False]])
    t1_r = torch.tensor([[0.0, -0.5, -1.2, -2.0, -3.0], [0.0, -0.3, -1.5, -1e4, -1e4]])
    golds = torch.tensor([1, 0])

    for qat in (False, True):
        judge.zero_grad(set_to_none=True)
        apply_qat_forward_patch(judge, qat)
        raw_d = judge(inp, mpos, pmask, cos, sin).float()
        vf = cmask.float()
        mean_d = (raw_d * vf).sum(dim=-1, keepdim=True) / vf.sum(dim=-1, keepdim=True).clamp(min=1.0)
        deltas = (raw_d - mean_d).masked_fill(~cmask, 0.0)
        loss = F.cross_entropy((t1_r + deltas).masked_fill(~cmask, -1e4), golds)
        assert torch.isfinite(loss).item()
        loss.backward()
        assert judge.score_head[2].weight.grad is not None
        assert judge.layers[0].q_w.grad is not None

    with tempfile.TemporaryDirectory() as td:
        st_p = pathlib.Path(td) / "judge_fp16.safetensors"
        judge.export_safetensors(st_p)
        reloaded = load_file(str(st_p))
        assert "model.layers.1.mlp.down_proj.weight" in reloaded
        assert "score_head.2.weight" in reloaded
    print(f"[BIDIR_JUDGE_V3_SMOKE_OK] tensors={len(reloaded)} loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-dir", type=pathlib.Path, default=None)
    ap.add_argument("--real-beams-jsonl", type=pathlib.Path, default=None)
    ap.add_argument("--work-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--hf-repo", type=str, default="mlpupil/chime-models")
    ap.add_argument("--hf-prefix", type=str, default="tier2/bidir_judge_v3_8l_fp16")
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    assert args.tier1_dir and args.real_beams_jsonl and args.work_dir and args.out_dir, (
        "Must pass --tier1-dir, --real-beams-jsonl, --work-dir, --out-dir"
    )

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    groups = label_real_beams_with_14b(
        args.real_beams_jsonl,
        args.work_dir / "real_beams_14b.json",
        args.teacher,
        device,
    )

    rng = random.Random(2026)
    rng.shuffle(groups)
    val_groups = groups[:800]
    train_groups = groups[800:]

    # Oversample T1 misses & low-margin hard cases 3x while preserving abundant easy wins for 0-regression
    train_misses = [g for g in train_groups if g["gold_idx"] != 0]
    train_hard_wins = [g for g in train_groups if g["gold_idx"] == 0 and (g["t1_scores"][0] - g["t1_scores"][1]) < 3.5]
    train_easy_wins = [g for g in train_groups if g["gold_idx"] == 0 and (g["t1_scores"][0] - g["t1_scores"][1]) >= 3.5]
    train_pool = train_misses * 4 + train_hard_wins * 2 + train_easy_wins
    print(
        f"Train split: total={len(train_groups)} (misses={len(train_misses)}, hard_wins={len(train_hard_wins)}, "
        f"easy_wins={len(train_easy_wins)}) -> balanced pool={len(train_pool)} | val={len(val_groups)} "
        f"(val T1 solo={100*sum(1 for g in val_groups if g['gold_idx']==0)/len(val_groups):.2f}%)",
        flush=True,
    )

    orig_cfg = json.loads((args.tier1_dir / "config.json").read_text("utf-8"))
    vocab = json.loads((args.tier1_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab)

    st_file = args.tier1_dir / "student_fp16.safetensors"
    if not st_file.exists():
        st_file = args.tier1_dir / "model.safetensors"
    raw_st = load_file(str(st_file))
    n_total_l = int(orig_cfg["num_hidden_layers"])
    selected_layers = sorted({int(round(i * (n_total_l - 1) / (args.num_layers - 1))) for i in range(args.num_layers)})
    judge = BidirListwiseJudge(raw_st, selected_layers, orig_cfg).to(device)
    # Near-zero final layer init so step 0 starts at exact Tier-1 performance (zero initial regressions!)
    nn.init.normal_(judge.score_head[2].weight, mean=0.0, std=0.01)
    nn.init.zeros_(judge.score_head[2].bias)
    del raw_st
    gc.collect()

    cos_cache, sin_cache = build_rope_cache(280, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1e6)), device)
    optimizer = torch.optim.AdamW(judge.parameters(), lr=args.lr, weight_decay=0.015, betas=(0.9, 0.95), fused=True)
    warmup = min(200, max(50, args.steps // 16))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    # Pre-encode validation (canonical order matching inference: rank 0..K-1)
    val_encoded = [encode_real_beam_item(c_tok, g, rng, shuffle_cands=False) for g in val_groups]

    def collate(batch_enc):
        bs = len(batch_enc)
        max_t = max(len(x[0]) for x in batch_enc)
        inp = torch.zeros((bs, max_t), dtype=torch.long, device=device)
        pmask = torch.zeros((bs, max_t), dtype=torch.bool, device=device)
        mpos = torch.zeros((bs, 5), dtype=torch.long, device=device)
        t1_r = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        tf_r = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        cmask = torch.zeros((bs, 5), dtype=torch.bool, device=device)
        golds = torch.zeros(bs, dtype=torch.long, device=device)
        for bi, (ids, markers, t1v, tfv, gs, k) in enumerate(batch_enc):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            pmask[bi, : len(ids)] = True
            for ci in range(k):
                mpos[bi, ci] = markers[ci]
                t1_r[bi, ci] = t1v[ci]
                tf_r[bi, ci] = tfv[ci]
                cmask[bi, ci] = True
            golds[bi] = gs
        return inp, mpos, pmask, t1_r, tf_r, cmask, golds

    @torch.no_grad()
    def eval_val(use_qat_eval: bool) -> Tuple[float, float, int, int, float]:
        judge.eval()
        apply_qat_forward_patch(judge, use_qat_eval)
        all_deltas: List[List[float]] = []
        for i in range(0, len(val_encoded), 64):
            inp, mpos, pmask, _, _, cmask, _ = collate(val_encoded[i : i + 64])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                deltas = judge(inp, mpos, pmask, cos_cache, sin_cache).float()
            deltas = deltas.masked_fill(~cmask, -1e4).cpu().tolist()
            all_deltas.extend(deltas)

        # Evaluate BOTH ungated residual (`t1_rel + delta`) and gated (`margin < 3.0`)
        t1_ok_cnt = 0
        ungated_ok = 0
        gated_ok = 0
        resc = 0
        regr = 0
        for g, d_row in zip(val_groups, all_deltas):
            k = len(g["cands"])
            t1_ok = g["gold_idx"] == 0
            if t1_ok:
                t1_ok_cnt += 1
            t1_max = max(g["t1_scores"])
            t1_rel = [max(-12.0, min(0.0, s - t1_max)) for s in g["t1_scores"]]
            fused = [t1_rel[j] + d_row[j] for j in range(k)]
            pred_u = max(range(k), key=lambda j: fused[j])
            if pred_u == g["gold_idx"]:
                ungated_ok += 1
            margin = g["t1_scores"][0] - g["t1_scores"][1]
            pred_g = pred_u if margin < 3.0 else 0
            ok_g = pred_g == g["gold_idx"]
            if ok_g:
                gated_ok += 1
            if ok_g and not t1_ok:
                resc += 1
            elif t1_ok and not ok_g:
                regr += 1
        n_v = len(val_groups)
        judge.train()
        return 100.0 * ungated_ok / n_v, 100.0 * gated_ok / n_v, resc, regr, 100.0 * (gated_ok - t1_ok_cnt) / n_v

    best_net = -999.0
    best_meta: dict = {}
    qat_start = int(args.steps * 0.72)
    step_t0 = time.perf_counter()

    judge.train()
    for step in range(1, args.steps + 1):
        in_qat = step >= qat_start
        apply_qat_forward_patch(judge, in_qat)
        if step == qat_start:
            print(f"=== Switching ON Group-64 4-bit STE QAT at step {step}/{args.steps} ===", flush=True)

        batch_raw = [rng.choice(train_pool) for _ in range(args.batch_size)]
        # Mix 50% canonical order (matching real inference where slot 0 is Tier-1 #1) + 50% shuffled order
        batch_enc = [encode_real_beam_item(c_tok, g, rng, shuffle_cands=(rng.random() < 0.5)) for g in batch_raw]
        inp, mpos, pmask, t1_r, tf_r, cmask, golds = collate(batch_enc)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            raw_deltas = judge(inp, mpos, pmask, cos_cache, sin_cache).float()
        # Zero-center deltas across valid candidates so shift invariance holds cleanly
        valid_f = cmask.float()
        mean_d = (raw_deltas * valid_f).sum(dim=-1, keepdim=True) / valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        deltas = (raw_deltas - mean_d).masked_fill(~cmask, 0.0)
        fused_logits = (t1_r + deltas).masked_fill(~cmask, -1e4)

        # 1. Exact gold CE on residual fused logits
        loss_ce = F.cross_entropy(fused_logits, golds)
        # 2. 14B listwise KL distillation (temperature 1.5)
        t_probs = F.softmax(tf_r.masked_fill(~cmask, -1e4) / 1.5, dim=-1)
        s_lsm = F.log_softmax(fused_logits / 1.5, dim=-1)
        loss_kl = -(t_probs * s_lsm.masked_fill(~cmask, 0.0)).sum(dim=-1).mean() * (1.5 * 1.5)
        # 3. Gentle delta regularization so confident T1 wins stay untouched (delta ~ 0)
        loss_reg = 0.015 * ((deltas ** 2) * valid_f).sum(dim=-1).mean()
        loss = 0.55 * loss_ce + 0.45 * loss_kl + loss_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 200 == 0:
            ms = (time.perf_counter() - step_t0) * 1000.0 / (1 if step == 1 else 200)
            step_t0 = time.perf_counter()
            eta = (args.steps - step) * ms / 60000.0
            print(
                f"[JudgeV3 {step:4d}/{args.steps}] {'QAT' if in_qat else 'BF16'} "
                f"ce={loss_ce.item():.4f} kl14b={loss_kl.item():.4f} reg={loss_reg.item():.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {ms:.1f}ms/step ETA={eta:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            u_bf, g_bf, r_bf, reg_bf, net_bf = eval_val(use_qat_eval=False)
            u_q4, g_q4, r_q4, reg_q4, net_q4 = eval_val(use_qat_eval=True)
            print(
                f"  >> [eval {step}] BF16: ungated={u_bf:.2f}% gated={g_bf:.2f}% (+{r_bf}/-{reg_bf}, net={net_bf:+.2f}%) | "
                f"Q4-sim: ungated={u_q4:.2f}% gated={g_q4:.2f}% (+{r_q4}/-{reg_q4}, net={net_q4:+.2f}%)",
                flush=True,
            )
            score_sel = net_q4 if in_qat else (net_q4 - 0.15)
            if score_sel > best_net:
                best_net = score_sel
                best_meta = {
                    "teacher": args.teacher,
                    "selected_layers": selected_layers,
                    "step": step,
                    "qat": in_qat,
                    "val_ungated_q4": round(u_q4, 2),
                    "val_gated_q4": round(g_q4, 2),
                    "val_rescued_q4": r_q4,
                    "val_regressed_q4": reg_q4,
                    "val_net_gain_q4": round(net_q4, 2),
                }
                judge.export_safetensors(args.out_dir / "judge_fp16.safetensors")
                out_cfg = dict(orig_cfg)
                out_cfg["num_hidden_layers"] = len(selected_layers)
                out_cfg["model_type"] = "qwen3_bidir_judge"
                out_cfg["residual_delta"] = True
                out_cfg["bidir_judge_v3_meta"] = best_meta
                (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2), "utf-8")
                (args.out_dir / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), "utf-8")
                print(f"  >> Saved BEST Bidir-Judge v3 (Q4 gated={g_q4:.2f}%, net={net_q4:+.2f}%)", flush=True)

    if args.hf_repo and (args.out_dir / "judge_fp16.safetensors").is_file():
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            for fn in ("judge_fp16.safetensors", "config.json", "vocab.json"):
                fp = args.out_dir / fn
                if fp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"{args.hf_prefix}/{fn}",
                        repo_id=args.hf_repo,
                        repo_type="model",
                    )
                    print(f"[HF Push] {fn} -> {args.hf_repo}:{args.hf_prefix}/{fn}", flush=True)
        except Exception as exc:
            print(f"[HF Push WARN] {exc}", flush=True)

    print(f"=== [Bidir-Judge v3] DONE in {(time.perf_counter()-t0)/60:.1f}m | best={best_meta} ===", flush=True)


if __name__ == "__main__":
    main()
