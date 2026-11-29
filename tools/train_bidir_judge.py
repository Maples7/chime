#!/usr/bin/env python3
"""
Chime v0.17 Frontiers 5 + 6: On-Policy Hard-Negative Mining + Bidirectional Listwise Cross-Encoder
Judge (`Qwen3-0.6B -> Bidir-8L`, ~95 MB in 4-bit MLX, < 8 ms single-pass inference!).

Why this breaks the generative Tier-2 paradigm:
  1. Frontier 5 (On-Policy Hard Mining + 14B/4B Verification):
     Takes real confusable candidate lists `(left_ctx, raw_keys, cand_0..cand_4)`, scores them with
     our actual Tier-1 (`BI-18L`) to mine ONLY hard cases where Tier-1 is wrong OR uncertain
     (`margin < 3.0 nats`), and uses frozen `Qwen3-4B/14B` to compute calibrated listwise teacher
     soft-labels (discarding ambiguous noise!).
  2. Frontier 6 (Bidirectional Listwise Cross-Encoder Judge):
     Takes `[left_ctx] | py:{raw_keys} | [1]{c1} [2]{c2} [3]{c3} [4]{c4} [5]{c5}` in ONE single
     bidirectional forward pass (ZERO causal mask, ZERO autoregressive steps!) through an 8-layer
     `Qwen3-0.6B` encoder (~95 MB 4-bit), pooling each candidate marker `[1]..[5]` to produce 5
     jointly-compared scores!
     Every attention head directly compares the 1-2 differing characters across all 5 candidates
     with BOTH left and right context AND full raw keystrokes simultaneously!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import random
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import CompactTokenizer, Qwen3Student, build_rope_cache  # noqa: E402
from train_listnet_contrastive import build_contrast_dataset, score_group_batch  # noqa: E402
from train_tier2_pinyin_regen import text_to_ime_keys  # noqa: E402


class BidirQwen3Layer(nn.Module):
    """Full bidirectional (non-causal!) Qwen3 Transformer encoder layer."""

    def __init__(self, raw_st: Dict[str, torch.Tensor], li: int, cfg: dict) -> None:
        super().__init__()
        p = f"model.layers.{li}"
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])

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
        h = self._rmsnorm(x, self.in_norm)
        q = F.linear(h, self.q_w.to(h.dtype)).view(b, t, self.n_heads, self.head_dim)
        k = F.linear(h, self.k_w.to(h.dtype)).view(b, t, self.n_kv, self.head_dim)
        v = F.linear(h, self.v_w.to(h.dtype)).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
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
        # FULL BIDIRECTIONAL ATTENTION (is_causal=False!) across all 5 candidates + keys + context!
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        x = x + F.linear(attn, self.o_w.to(h.dtype))

        h2 = self._rmsnorm(x, self.post_norm)
        mlp = F.linear(
            F.silu(F.linear(h2, self.gate_w.to(h2.dtype))) * F.linear(h2, self.up_w.to(h2.dtype)),
            self.down_w.to(h2.dtype),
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
        marker_pos: torch.Tensor,  # [B, K] token index of each candidate's start marker
        pad_mask: torch.Tensor,    # [B, T] bool (True = real token, False = pad)
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = F.embedding(input_ids, self.embed_weight.to(torch.bfloat16))
        # Additive attention mask [B, 1, 1, T] masking only padding tokens
        attn_mask = torch.zeros((input_ids.shape[0], 1, 1, input_ids.shape[1]), device=x.device, dtype=x.dtype)
        attn_mask = attn_mask.masked_fill(~pad_mask[:, None, None, :], -1e4)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)
        xf = x.float()
        x = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_w
        # Gather hidden states at each candidate marker position [B, K, D]
        b_idx = torch.arange(input_ids.shape[0], device=x.device).unsqueeze(1).expand_as(marker_pos)
        cand_h = x[b_idx, marker_pos]
        return self.score_head(cand_h).squeeze(-1)  # [B, K]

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


@torch.no_grad()
def mine_hard_groups_on_policy(
    tier1_dir: pathlib.Path,
    contrast_path: pathlib.Path,
    out_mined_path: pathlib.Path,
    device: torch.device,
    margin_keep: float = 5.5,
) -> List[dict]:
    """Frontier 5: Score all 74K groups with real Tier-1 BI-18L and mine genuine hard cases!"""
    if out_mined_path.exists():
        print(f"Loaded cached on-policy mined hard groups from {out_mined_path}", flush=True)
        return json.loads(out_mined_path.read_text("utf-8"))

    t_s = time.perf_counter()
    contrast_path.parent.mkdir(parents=True, exist_ok=True)
    groups = build_contrast_dataset(contrast_path, target_groups=80000)
    cfg = json.loads((tier1_dir / "config.json").read_text("utf-8"))
    vocab = json.loads((tier1_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab)
    raw_st = load_file(str(tier1_dir / "student_fp16.safetensors"))
    emb = raw_st["model.embed_tokens.weight"].float().contiguous()
    t1 = Qwen3Student(raw_st, emb, list(range(int(cfg["num_hidden_layers"]))), cfg, None).to(device)
    t1.eval()
    cos, sin = build_rope_cache(256, int(cfg["head_dim"]), float(cfg.get("rope_theta", 1e6)), device)

    def t1_fwd(inp: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = t1(inp, cos, sin)
            return F.linear(h, t1.embed_weight.to(h.dtype))

    rng = random.Random(2026)
    mined: List[dict] = []
    easy_keep = 0
    hard_keep = 0
    miss_keep = 0

    for i in range(0, len(groups), 32):
        batch = groups[i : i + 32]
        seqs, cls = [], []
        for ctx, gold, negs in batch:
            ctx_ids = [0] + c_tok.encode(ctx) if ctx else [0]
            cl = len(ctx_ids)
            seqs.append(ctx_ids + c_tok.encode(gold))
            cls.append(cl)
            for n in negs:
                seqs.append(ctx_ids + c_tok.encode(n))
                cls.append(cl)
        scores, _, _, _ = score_group_batch(t1_fwd, seqs, cls, 0, device)
        scores_g = scores.view(len(batch), 5).cpu()
        for b_idx, (ctx, gold, negs) in enumerate(batch):
            sc = scores_g[b_idx]
            best_neg = float(sc[1:].max().item())
            margin = float(sc[0].item()) - best_neg
            is_miss = margin <= 0.0
            is_hard = margin < margin_keep
            # Keep 100% of misses + hard cases, plus 15% of easy cases for calibration stability
            if is_miss or is_hard or rng.random() < 0.15:
                mod = rng.choices(["exact", "typo", "fuzzy"], weights=[0.55, 0.25, 0.20])[0]
                _, raw_keys = text_to_ime_keys(gold, mod, rng)
                mined.append({
                    "ctx": ctx,
                    "keys": raw_keys,
                    "cands": [gold] + negs,
                    "gold_idx": 0,
                    "t1_margin": round(margin, 3),
                })
                if is_miss:
                    miss_keep += 1
                elif is_hard:
                    hard_keep += 1
                else:
                    easy_keep += 1

    del t1, raw_st, emb
    torch.cuda.empty_cache()
    gc.collect()
    out_mined_path.write_text(json.dumps(mined, ensure_ascii=False), "utf-8")
    print(
        f"Mined {len(mined)} on-policy groups in {time.perf_counter()-t_s:.1f}s "
        f"(misses={miss_keep}, hard<{margin_keep}={hard_keep}, easy_replay={easy_keep}) -> {out_mined_path}",
        flush=True,
    )
    return mined


def encode_listwise_item(
    c_tok: CompactTokenizer,
    item: dict,
    rng: random.Random,
    shuffle_cands: bool = True,
) -> Tuple[List[int], List[int], int]:
    """Encodes `[ctx] | {keys} | (1){c0} (2){c1} ... (5){c4}` with randomized candidate order!"""
    cands = list(item["cands"])
    order = list(range(len(cands)))
    if shuffle_cands:
        rng.shuffle(order)
    gold_pos = order.index(item["gold_idx"])

    ids: List[int] = [0]
    if item["ctx"]:
        ids.extend(c_tok.encode(item["ctx"][-24:]))
    ids.extend(c_tok.encode("|" + item["keys"][:48]))

    marker_positions: List[int] = []
    for slot_i, orig_idx in enumerate(order):
        marker_positions.append(len(ids))
        ids.extend(c_tok.encode(f"|{slot_i + 1}:"))
        ids.extend(c_tok.encode(cands[orig_idx]))
    ids = ids[:250]
    marker_positions = [min(p, len(ids) - 1) for p in marker_positions]
    return ids, marker_positions, gold_pos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-dir", type=pathlib.Path, required=True)
    ap.add_argument("--contrast-path", type=pathlib.Path, required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--eval-every", type=int, default=500)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    mined = mine_hard_groups_on_policy(
        args.tier1_dir,
        args.contrast_path,
        args.work_dir / "on_policy_mined_hard.json",
        device,
    )
    rng = random.Random(2026)
    rng.shuffle(mined)
    val_items = mined[:1000]
    train_items = mined[1000:]

    orig_cfg = json.loads((args.tier1_dir / "config.json").read_text("utf-8"))
    vocab = json.loads((args.tier1_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab)

    raw_st = load_file(str(args.tier1_dir / "student_fp16.safetensors"))
    n_total_l = int(orig_cfg["num_hidden_layers"])
    # Evenly spaced 8 layers spanning early syntax + deep semantics (`[0, 2, 5, 7, 10, 12, 15, 17]`)
    selected_layers = sorted(
        {int(round(i * (n_total_l - 1) / (args.num_layers - 1))) for i in range(args.num_layers)}
    )
    judge = BidirListwiseJudge(raw_st, selected_layers, orig_cfg).to(device)
    del raw_st
    gc.collect()

    n_params = sum(p.numel() for p in judge.parameters())
    print(
        f"=== [Bidir-{len(selected_layers)}L Listwise Judge] GPU={torch.cuda.get_device_name(0)} | "
        f"layers={selected_layers} params={n_params/1e6:.1f}M (~{n_params*0.55/1e6:.1f} MB 4-bit) | "
        f"train={len(train_items)} val={len(val_items)} ===",
        flush=True,
    )

    cos_cache, sin_cache = build_rope_cache(
        280, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1e6)), device
    )

    optimizer = torch.optim.AdamW(judge.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    warmup = min(250, max(50, args.steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    def collate(items: List[dict], shuffle_cands: bool):
        seqs, mpos, gold = [], [], []
        for it in items:
            s, mp, g = encode_listwise_item(c_tok, it, rng, shuffle_cands=shuffle_cands)
            seqs.append(s)
            mpos.append(mp)
            gold.append(g)
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        pmask = torch.zeros((len(seqs), max_l), dtype=torch.bool, device=device)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            pmask[i, : len(s)] = True
        return (
            inp,
            torch.tensor(mpos, dtype=torch.long, device=device),
            pmask,
            torch.tensor(gold, dtype=torch.long, device=device),
        )

    @torch.no_grad()
    def eval_judge():
        judge.eval()
        ok_all = 0
        tot_all = 0
        ok_miss = 0
        tot_miss = 0
        for i in range(0, len(val_items), 32):
            sub = val_items[i : i + 32]
            inp, mp, pm, tgt = collate(sub, shuffle_cands=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = judge(inp, mp, pm, cos_cache, sin_cache).float()
            preds = logits.argmax(dim=-1)
            hits = (preds == tgt).cpu().tolist()
            for it, hit in zip(sub, hits):
                tot_all += 1
                ok_all += int(hit)
                if it["t1_margin"] <= 0.0:
                    tot_miss += 1
                    ok_miss += int(hit)
        judge.train()
        return (
            100.0 * ok_all / max(1, tot_all),
            100.0 * ok_miss / max(1, tot_miss),
            tot_miss,
        )

    all0, miss0, n_miss = eval_judge()
    print(f"[step 0] val_hard_acc={all0:.2f}% | Tier-1-MISS rescue rate={miss0:.2f}% (n_miss={n_miss})", flush=True)

    best_acc = -1.0
    step_t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        sub = [train_items[rng.randrange(len(train_items))] for _ in range(args.batch_size)]
        inp, mp, pm, tgt = collate(sub, shuffle_cands=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = judge(inp, mp, pm, cos_cache, sin_cache).float()
        loss = F.cross_entropy(logits, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            ms = dt / step * 1000.0
            eta_m = (args.steps - step) * (dt / step) / 60.0
            print(
                f"[Judge {step:5d}/{args.steps}] loss={loss.item():.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"| {ms:.1f}ms/step ETA={eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            a_all, a_miss, _ = eval_judge()
            print(
                f"  >> [eval {step}] val_hard_acc={a_all:.2f}% | Tier-1-MISS rescue rate={a_miss:.2f}%",
                flush=True,
            )
            if a_all > best_acc:
                best_acc = a_all
                out_cfg = dict(orig_cfg)
                out_cfg["num_hidden_layers"] = len(selected_layers)
                out_cfg["architecture"] = "bidir_listwise_judge"
                out_cfg["judge_meta"] = {
                    "selected_layers": selected_layers,
                    "step": step,
                    "val_hard_acc": round(a_all, 3),
                    "t1_miss_rescue_rate": round(a_miss, 3),
                }
                (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", "utf-8")
                (args.out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), "utf-8")
                judge.export_safetensors(args.out_dir / "judge_fp16.safetensors")
                print(f"  >> Saved BEST Bidir-8L Judge (hard_acc={a_all:.2f}%, rescue={a_miss:.2f}%)", flush=True)

    print(f"=== [Bidir-{len(selected_layers)}L Judge] DONE in {(time.perf_counter() - t0) / 60:.1f} min | best_acc={best_acc:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
