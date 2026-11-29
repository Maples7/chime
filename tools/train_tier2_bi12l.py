#!/usr/bin/env python3
"""
Chime v0.17 Compact Tier-2 Distillation + 3-bit QAT (`Qwen3-1.7B-Base -> BI-12L 44.7K e4_l3`).

Produces a ~315 MB pure-Rust-compatible Tier-2 local reranker (3.1x smaller than 984 MB 1.7B,
7.4x smaller than 2.27 GB 4B, < 15 ms escalation on Apple Silicon) by:
  1. Lossless 44.7K CJK+EN vocabulary pruning (100% Qwen3 CJK + Chime vocab + 256 byte fallbacks
     + `<|endoftext|>` + transitive BPE merge closure).
  2. Data-driven Block Influence (`1 - cos(h_in, h_out)`) selection keeping 12/28 layers of
     BF16 `Qwen3-1.7B-Base` (always locking layers 0 & 27).
  3. Phase 1 (first 70% steps): Online BF16 logit distillation from frozen `Qwen3-4B-Base` projected
     onto the exact same 44.7K vocabulary (`0.75 * KL(T=1.25) + 0.25 * CE`) over balanced Chinese
     Wikipedia + FineWeb-Edu-Chinese + BelleGroup prose.
  4. Phase 2 (final 30% steps): Exact MLX-matching Group-64 Affine Straight-Through Estimator (STE)
     QAT (`bits=3` on all 12 transformer blocks, `bits=4` on tied embeddings -> `e4_l3`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse exact lossless BPE-closed vocabulary pruner from shrink_tier2_mlx.py
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from shrink_tier2_mlx import build_gpt2_byte_encoder, build_pruned_vocab  # noqa: E402


def fake_quant_mlx_affine(w: torch.Tensor, bits: int = 3, group_size: int = 64) -> torch.Tensor:
    """Exact mirror of MLX group-wise affine quantization with Straight-Through Estimator."""
    orig_shape = w.shape
    w_f = w.float()
    w_g = w_f.reshape(-1, group_size)
    w_min = w_g.amin(dim=-1, keepdim=True)
    w_max = w_g.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = (w_max - w_min).clamp_min(1e-6) / qmax
    q = torch.round((w_g - w_min) / scale).clamp(0.0, qmax)
    w_dq = (q * scale + w_min).reshape(orig_shape).to(w.dtype)
    return w + (w_dq - w).detach()


def build_rope_cache(max_seq_len: int, head_dim: int, theta: float, device: torch.device):
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    angles = pos * inv_freq
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).view(1, 1, max_seq_len, head_dim)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).view(1, 1, max_seq_len, head_dim)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    hd = x.shape[-1]
    t = x.shape[2]
    c = cos[:, :, :t, :].to(x.dtype)
    s = sin[:, :, :t, :].to(x.dtype)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
    return x * c + torch.cat([-x2, x1], dim=-1) * s


class QatRMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.float().clone())
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight).to(x.dtype)


class QatLinear(nn.Module):
    def __init__(self, weight: torch.Tensor, bits: int = 3, group_size: int = 64) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.float().clone())
        self.bits = bits
        self.group_size = group_size

    def forward(self, x: torch.Tensor, qat_enabled: bool) -> torch.Tensor:
        w = fake_quant_mlx_affine(self.weight, self.bits, self.group_size) if qat_enabled else self.weight
        return F.linear(x, w.to(x.dtype))


class QatQwen3Layer(nn.Module):
    def __init__(self, raw_st: Dict[str, torch.Tensor], orig_layer: int, cfg: dict, qat_bits: int, gs: int) -> None:
        super().__init__()
        p = f"model.layers.{orig_layer}"
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])

        self.input_layernorm = QatRMSNorm(raw_st[f"{p}.input_layernorm.weight"], eps)
        self.q_proj = QatLinear(raw_st[f"{p}.self_attn.q_proj.weight"], qat_bits, gs)
        self.k_proj = QatLinear(raw_st[f"{p}.self_attn.k_proj.weight"], qat_bits, gs)
        self.v_proj = QatLinear(raw_st[f"{p}.self_attn.v_proj.weight"], qat_bits, gs)
        self.o_proj = QatLinear(raw_st[f"{p}.self_attn.o_proj.weight"], qat_bits, gs)
        self.q_norm = QatRMSNorm(raw_st[f"{p}.self_attn.q_norm.weight"], eps)
        self.k_norm = QatRMSNorm(raw_st[f"{p}.self_attn.k_norm.weight"], eps)

        self.post_attention_layernorm = QatRMSNorm(raw_st[f"{p}.post_attention_layernorm.weight"], eps)
        self.gate_proj = QatLinear(raw_st[f"{p}.mlp.gate_proj.weight"], qat_bits, gs)
        self.up_proj = QatLinear(raw_st[f"{p}.mlp.up_proj.weight"], qat_bits, gs)
        self.down_proj = QatLinear(raw_st[f"{p}.mlp.down_proj.weight"], qat_bits, gs)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qat_enabled: bool
    ) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h, qat_enabled).view(b, t, self.n_heads, self.head_dim)
        k = self.k_proj(h, qat_enabled).view(b, t, self.n_kv, self.head_dim)
        v = self.v_proj(h, qat_enabled).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        if self.n_kv < self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        x = x + self.o_proj(attn, qat_enabled)

        h2 = self.post_attention_layernorm(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2, qat_enabled)) * self.up_proj(h2, qat_enabled), qat_enabled)
        return x + mlp


class QatQwen3Tier2(nn.Module):
    def __init__(
        self,
        raw_st: Dict[str, torch.Tensor],
        embed_pruned: torch.Tensor,
        selected_layers: List[int],
        cfg: dict,
        qat_bits: int = 3,
        embed_qat_bits: int = 4,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.embed_weight = nn.Parameter(embed_pruned.float().clone())
        self.embed_qat_bits = embed_qat_bits
        self.group_size = group_size
        self.layers = nn.ModuleList(
            [QatQwen3Layer(raw_st, li, cfg, qat_bits, group_size) for li in selected_layers]
        )
        self.norm = QatRMSNorm(raw_st["model.norm.weight"], float(cfg.get("rms_norm_eps", 1e-6)))

    def forward(
        self, input_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qat_enabled: bool = False
    ) -> torch.Tensor:
        emb_w = (
            fake_quant_mlx_affine(self.embed_weight, self.embed_qat_bits, self.group_size)
            if qat_enabled
            else self.embed_weight
        )
        x = F.embedding(input_ids, emb_w.to(torch.bfloat16))
        for layer in self.layers:
            x = layer(x, cos, sin, qat_enabled)
        x = self.norm(x)
        return F.linear(x, emb_w.to(x.dtype))

    @torch.no_grad()
    def export_safetensors(self, path: pathlib.Path) -> None:
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.float16).cpu().contiguous(),
            "model.norm.weight": self.norm.weight.detach().to(torch.float16).cpu().contiguous(),
        }
        for idx, layer in enumerate(self.layers):
            p = f"model.layers.{idx}"
            sd[f"{p}.input_layernorm.weight"] = layer.input_layernorm.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = layer.q_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = layer.k_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = layer.v_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = layer.o_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = layer.q_norm.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = layer.k_norm.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = layer.gate_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = layer.up_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = layer.down_proj.weight.detach().to(torch.float16).cpu().contiguous()
        save_file(sd, str(path))


def load_hf_safetensors(snap: pathlib.Path) -> Dict[str, torch.Tensor]:
    single = snap / "model.safetensors"
    if single.exists():
        return load_file(str(single))
    idx = json.loads((snap / "model.safetensors.index.json").read_text("utf-8"))
    st: Dict[str, torch.Tensor] = {}
    for shard in sorted(set(idx["weight_map"].values())):
        st.update(load_file(str(snap / shard)))
    return st


def pack_bilingual_corpus(
    tok,
    old_to_new: Dict[int, int],
    byte_to_new: Dict[int, int],
    bos_new_id: int,
    total_blocks: int,
    seq_len: int,
    cache_path: pathlib.Path,
) -> torch.Tensor:
    if cache_path.exists():
        print(f"Loaded cached corpus blocks from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=True)

    sources = [
        ("wikimedia/wikipedia", "20231101.zh", "train", ["text"], int(total_blocks * 0.35)),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], int(total_blocks * 0.40)),
        ("BelleGroup/train_0.5M_CN", None, "train", ["instruction", "output"], total_blocks - int(total_blocks * 0.75)),
    ]
    blocks: List[List[int]] = []
    for repo, subset, split, fields, target_n in sources:
        t_s = time.perf_counter()
        ds = (
            load_dataset(repo, subset, split=split, streaming=True)
            if subset
            else load_dataset(repo, split=split, streaming=True)
        )
        buf: List[int] = [bos_new_id]
        got = 0
        for row in ds:
            parts = [str(row.get(f, "")).strip() for f in fields if row.get(f)]
            txt = "\n".join(p for p in parts if p)
            if len(txt) < 24:
                continue
            old_ids = tok.encode(txt, add_special_tokens=False)
            for oid in old_ids:
                nid = old_to_new.get(oid)
                if nid is not None:
                    buf.append(nid)
                else:
                    piece = tok.decode([oid], skip_special_tokens=True)
                    for b in piece.encode("utf-8"):
                        buf.append(byte_to_new[b])
            buf.append(bos_new_id)
            while len(buf) >= seq_len:
                blocks.append(buf[:seq_len])
                buf = buf[seq_len:]
                got += 1
                if got >= target_n:
                    break
            if got >= target_n:
                break
        print(f"Packed {got}/{target_n} blocks from {repo} in {time.perf_counter() - t_s:.1f}s", flush=True)

    tensor = torch.tensor(blocks, dtype=torch.int32)
    perm = torch.randperm(tensor.shape[0], generator=torch.Generator().manual_seed(2026))
    tensor = tensor[perm].contiguous()
    torch.save(tensor, cache_path)
    print(f"Saved {tensor.shape[0]} blocks ({tensor.numel() / 1e6:.1f}M tokens) -> {cache_path}", flush=True)
    return tensor


@torch.no_grad()
def select_bi_layers(
    base_snap: pathlib.Path,
    keep_ids_gpu: torch.Tensor,
    calib_blocks: torch.Tensor,
    num_keep: int,
    device: torch.device,
) -> List[int]:
    print(f"Running Block Influence (BI) analysis on {base_snap.name} ({calib_blocks.shape[0]} blocks)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(str(base_snap), torch_dtype=torch.bfloat16).to(device)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    bi_sums = torch.zeros(n_layers, dtype=torch.float64)
    counts = 0

    for start in range(0, calib_blocks.shape[0], 16):
        new_ids = calib_blocks[start : start + 16].to(device, dtype=torch.long)
        old_ids = keep_ids_gpu[new_ids]
        out = model(old_ids, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states  # len = n_layers + 1
        for l_idx in range(n_layers):
            h_in = hs[l_idx].float()
            h_out = hs[l_idx + 1].float()
            cos = F.cosine_similarity(h_in, h_out, dim=-1).mean().item()
            bi_sums[l_idx] += 1.0 - cos
        counts += 1

    del model
    torch.cuda.empty_cache()
    gc.collect()

    bi_scores = (bi_sums / max(1, counts)).tolist()
    middle = [(bi_scores[i], i) for i in range(1, n_layers - 1)]
    middle.sort(reverse=True)
    chosen = sorted([0, n_layers - 1] + [idx for _, idx in middle[: num_keep - 2]])
    print("BI scores (layer: score):", " ".join(f"{i}:{bi_scores[i]:.3f}" for i in range(n_layers)), flush=True)
    print(f"Selected {len(chosen)}/{n_layers} layers: {chosen}", flush=True)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab-ref", type=pathlib.Path, required=True, help="Chime dist/base_neural/vocab.json")
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--student-base", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--teacher-base", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--corpus-blocks", type=int, default=200000, help="200K x 256 = 51.2M tokens")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-weight", type=float, default=0.75)
    ap.add_argument("--kl-temp", type=float, default=1.25)
    ap.add_argument("--qat-bits", type=int, default=3)
    ap.add_argument("--qat-start-frac", type=float, default=0.70)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.student_base} & {args.teacher_base} snapshots...", flush=True)
    s_snap = pathlib.Path(snapshot_download(args.student_base))
    t_snap = pathlib.Path(snapshot_download(args.teacher_base))

    s_cfg = json.loads((s_snap / "config.json").read_text("utf-8"))
    src_vocab: Dict[str, int] = json.loads((s_snap / "vocab.json").read_text("utf-8"))
    raw_merges = (s_snap / "merges.txt").read_text("utf-8").splitlines()
    header = raw_merges[0] if raw_merges and raw_merges[0].startswith("#version:") else "#version: 0.2"
    merges: List[Tuple[str, str]] = []
    for ln in raw_merges:
        if ln and not ln.startswith("#version:"):
            parts = ln.split(" ")
            if len(parts) == 2:
                merges.append((parts[0], parts[1]))

    ref_tokens: List[str] = json.loads(args.vocab_ref.read_text("utf-8"))
    bos_old = int(s_cfg.get("bos_token_id", 151643))
    eos_old = int(s_cfg.get("eos_token_id", bos_old))
    special_ids = {"<|endoftext|>": bos_old}
    if eos_old != bos_old:
        special_ids["<|im_end|>"] = eos_old
    keep_ids, new_vocab, new_merges, new_specials = build_pruned_vocab(src_vocab, merges, ref_tokens, special_ids)
    old_to_new = {oid: nid for nid, oid in enumerate(keep_ids)}
    enc = build_gpt2_byte_encoder()
    byte_to_new = {b: new_vocab[enc[b]] for b in range(256)}
    bos_new = new_specials["<|endoftext|>"]
    print(f"Pruned Tier-2 vocab: {len(src_vocab)} -> {len(keep_ids)} tokens, merges={len(new_merges)}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(s_snap))
    blocks = pack_bilingual_corpus(
        tok,
        old_to_new,
        byte_to_new,
        bos_new,
        args.corpus_blocks,
        args.seq_len,
        args.work_dir / f"tier2_blocks_{args.corpus_blocks}_{args.seq_len}.pt",
    )
    val_blocks = blocks[:512]
    train_blocks = blocks[512:]
    n_train = int(train_blocks.shape[0])

    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)

    bi_file = args.work_dir / f"bi_layers_{args.num_layers}.json"
    if bi_file.exists():
        selected_layers = json.loads(bi_file.read_text("utf-8"))
    else:
        selected_layers = select_bi_layers(s_snap, keep_ids_gpu, val_blocks[:128], args.num_layers, device)
        bi_file.write_text(json.dumps(selected_layers), "utf-8")

    # Build QatQwen3Tier2 student from BF16 1.7B weights
    raw_st = load_hf_safetensors(s_snap)
    embed_pruned = raw_st["model.embed_tokens.weight"].index_select(0, torch.tensor(keep_ids, dtype=torch.long)).float().contiguous()
    student = QatQwen3Tier2(raw_st, embed_pruned, selected_layers, s_cfg, qat_bits=args.qat_bits, embed_qat_bits=4, group_size=64).to(device)
    del raw_st, embed_pruned
    gc.collect()

    # Write tokenizer + config.json for pure-Rust Tier2Reranker compatibility
    out_cfg = dict(s_cfg)
    out_cfg["vocab_size"] = len(keep_ids)
    out_cfg["num_hidden_layers"] = len(selected_layers)
    out_cfg["bos_token_id"] = bos_new
    out_cfg["eos_token_id"] = new_specials.get("<|im_end|>", bos_new)
    out_cfg["tie_word_embeddings"] = True
    out_cfg["chime_tier2_meta"] = {
        "student_base": args.student_base,
        "teacher_base": args.teacher_base,
        "selected_layers": selected_layers,
        "qat_bits": args.qat_bits,
        "embed_qat_bits": 4,
    }
    (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", "utf-8")
    (args.out_dir / "vocab.json").write_text(json.dumps(new_vocab, ensure_ascii=False) + "\n", "utf-8")
    (args.out_dir / "merges.txt").write_text(
        header + "\n" + "\n".join(f"{a} {b}" for a, b in new_merges) + "\n", "utf-8"
    )

    # Load frozen teacher (4B or 14B in BF16) and slice its true LM head to keep_ids!
    print(f"Loading frozen teacher {args.teacher_base} in BF16...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(str(t_snap), torch_dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    if getattr(teacher.config, "tie_word_embeddings", True) or not hasattr(teacher, "lm_head"):
        t_head_src = teacher.model.embed_tokens.weight
    else:
        t_head_src = teacher.lm_head.weight
    teacher_lm_w = t_head_src.index_select(0, keep_ids_gpu).detach().contiguous()
    if hasattr(teacher, "lm_head"):
        teacher.lm_head = nn.Identity()
    torch.cuda.empty_cache()

    cos_cache, sin_cache = build_rope_cache(
        args.seq_len + 16, int(s_cfg["head_dim"]), float(s_cfg.get("rope_theta", 1_000_000.0)), device
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim >= 2], "lr": args.lr, "weight_decay": 0.01},
            {"params": [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim < 2], "lr": args.lr, "weight_decay": 0.0},
            {"params": [student.embed_weight], "lr": args.lr * 0.5, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    warmup = min(300, max(50, args.steps // 20))
    qat_start_step = int(args.steps * args.qat_start_frac)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    @torch.no_grad()
    def eval_val(qat_flag: bool) -> Tuple[float, float]:
        student.eval()
        ce_sum = 0.0
        kl_sum = 0.0
        n_tok = 0
        eval_bs = max(1, min(args.batch_size, 8))
        for st_i in range(0, 256, eval_bs):
            batch = val_blocks[st_i : st_i + eval_bs].to(device, dtype=torch.long)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            t_in = keep_ids_gpu[inp]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_h = teacher.model(t_in, use_cache=False).last_hidden_state
                t_logits = F.linear(t_h, teacher_lm_w)
                s_logits = student(inp, cos_cache, sin_cache, qat_enabled=qat_flag)
            s_lp = F.log_softmax(s_logits.float(), dim=-1)
            t_lp = F.log_softmax(t_logits.float(), dim=-1)
            ce = F.nll_loss(s_lp.reshape(-1, s_lp.shape[-1]), tgt.reshape(-1), reduction="sum")
            kl = (t_lp.exp() * (t_lp - s_lp)).sum()
            ce_sum += float(ce.item())
            kl_sum += float(kl.item())
            n_tok += int(tgt.numel())
        student.train()
        return ce_sum / max(1, n_tok), kl_sum / max(1, n_tok)

    ce0, kl0 = eval_val(False)
    ce0_q, kl0_q = eval_val(True)
    print(
        f"=== [BI-{args.num_layers}L Tier-2 QAT] GPU={torch.cuda.get_device_name(0)} | "
        f"steps={args.steps} qat_start={qat_start_step} bs={args.batch_size}x{args.grad_accum} ===",
        flush=True,
    )
    print(
        f"[step 0] bf16: val_ce={ce0:.4f} val_kl={kl0:.4f} | e4_l{args.qat_bits}_qat: val_ce={ce0_q:.4f} val_kl={kl0_q:.4f}",
        flush=True,
    )

    rng = torch.Generator().manual_seed(1337)
    step_t0 = time.perf_counter()
    best_qat_kl = float("inf")
    inv_t = 1.0 / args.kl_temp
    t2 = args.kl_temp * args.kl_temp

    for step in range(1, args.steps + 1):
        qat_on = step > qat_start_step
        if step == qat_start_step + 1:
            print(f">>> Entering Phase 2: {args.qat_bits}-bit Group-64 Affine QAT (e4_l{args.qat_bits}) at step {step}!", flush=True)
            student.export_safetensors(args.out_dir / "student_preqat_fp16.safetensors")

        optimizer.zero_grad(set_to_none=True)
        acc_kl = 0.0
        acc_ce = 0.0
        for _ in range(args.grad_accum):
            idx = torch.randint(0, n_train, (args.batch_size,), generator=rng)
            batch = train_blocks[idx].to(device, dtype=torch.long)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            t_in = keep_ids_gpu[inp]

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_h = teacher.model(t_in, use_cache=False).last_hidden_state
                t_logits = F.linear(t_h, teacher_lm_w)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = student(inp, cos_cache, sin_cache, qat_enabled=qat_on)

            s_f = s_logits.float()
            t_f = t_logits.float()
            ce_loss = F.cross_entropy(s_f.reshape(-1, s_f.shape[-1]), tgt.reshape(-1))
            s_lp_t = F.log_softmax(s_f * inv_t, dim=-1)
            t_lp_t = F.log_softmax(t_f * inv_t, dim=-1)
            kl_loss = (t_lp_t.exp() * (t_lp_t - s_lp_t)).sum(dim=-1).mean() * t2

            loss = (args.kl_weight * kl_loss + (1.0 - args.kl_weight) * ce_loss) / args.grad_accum
            loss.backward()
            acc_kl += float(kl_loss.item()) / args.grad_accum
            acc_ce += float(ce_loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            ms = dt / step * 1000.0
            eta_m = (args.steps - step) * (dt / step) / 60.0
            phase = f"QAT{args.qat_bits}" if qat_on else "BF16"
            print(
                f"[{phase} {step:5d}/{args.steps}] kl={acc_kl:.4f} ce={acc_ce:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {ms:.1f}ms/step ETA={eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            v_ce, v_kl = eval_val(False)
            v_ce_q, v_kl_q = eval_val(True)
            print(
                f"  >> [eval {step}] bf16: ce={v_ce:.4f} kl={v_kl:.4f} | "
                f"e4_l{args.qat_bits}_qat: ce={v_ce_q:.4f} kl={v_kl_q:.4f}",
                flush=True,
            )
            if v_kl_q < best_qat_kl:
                best_qat_kl = v_kl_q
                student.export_safetensors(args.out_dir / "student_fp16.safetensors")
                print(f"  >> Saved BEST e4_l{args.qat_bits} checkpoint (qat_kl={v_kl_q:.4f})", flush=True)

        if step % args.save_every == 0:
            student.export_safetensors(args.out_dir / "student_latest_fp16.safetensors")

    print(
        f"=== [BI-{args.num_layers}L Tier-2 QAT] DONE in {(time.perf_counter() - t0) / 60:.1f} min | "
        f"best_qat_kl={best_qat_kl:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
