#!/usr/bin/env python3
"""
Chime v0.17 Research Track 4: Offline Neural Ghost-Text Tab Completion Head (Medusa-4).

Freezes the shipped Tier-1 `BI-18L` (`hidden_size=1024`, `vocab_size=36864`) backbone and trains
4 lightweight residual projection heads (`~4.2 MB` total in FP16, `< 2 ms` inference overhead
sharing the exact last-token hidden state already computed on commit!) that predict tokens
`t+1, t+2, t+3, t+4` in parallel — enabling Cursor-style 100% offline, zero-privacy-leak neural
Tab phrase completion across every macOS app.

Architecture per head `k in {1, 2, 3, 4}` (zero extra attention layers, tied to `embed_tokens`!):
    h_k = RMSNorm(h + down_k(SiLU(up_k(h))))       # bottleneck rank r = 256 -> only ~525K params/head!
    logits_k = h_k @ E^T                            # reuses existing tied `embed_tokens`!
Total parameters across 4 heads: 4 * (1024*256 + 256*1024 + 1024) = 2.10M params = 4.20 MB FP16
(or 2.1 MB in 8-bit / 1.1 MB in 4-bit MLX!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import (  # noqa: E402
    CompactTokenizer,
    Qwen3Student,
    build_rope_cache,
)


class GhostHeadBlock(nn.Module):
    """Lightweight residual bottleneck adapter predicting `h_{t+k}` in tied embedding space."""

    def __init__(self, hidden_size: int = 1024, bottleneck: int = 256, eps: float = 1e-6) -> None:
        super().__init__()
        self.up = nn.Linear(hidden_size, bottleneck, bias=False)
        self.down = nn.Linear(bottleneck, hidden_size, bias=False)
        self.norm_weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        # Start near identity so head k=1 immediately inherits base model accuracy!
        nn.init.normal_(self.up.weight, std=0.02)
        nn.init.zeros_(self.down.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        delta = self.down(F.silu(self.up(h)))
        x = (h + delta).float()
        normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.norm_weight).to(h.dtype)


class MedusaGhostHeads(nn.Module):
    def __init__(self, num_heads: int = 4, hidden_size: int = 1024, bottleneck: int = 256) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.bottleneck = bottleneck
        self.heads = nn.ModuleList(
            [GhostHeadBlock(hidden_size, bottleneck) for _ in range(num_heads)]
        )

    def forward(self, h: torch.Tensor) -> list[torch.Tensor]:
        return [head(h) for head in self.heads]

    @torch.no_grad()
    def export_safetensors(self, path: pathlib.Path) -> None:
        sd: dict[str, torch.Tensor] = {}
        for i, head in enumerate(self.heads):
            p = f"ghost_heads.{i}"
            sd[f"{p}.up.weight"] = head.up.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.down.weight"] = head.down.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.norm.weight"] = head.norm_weight.detach().to(torch.float16).cpu().contiguous()
        save_file(sd, str(path))


@torch.no_grad()
def evaluate_ghost_heads(
    backbone: Qwen3Student,
    ghost: MedusaGhostHeads,
    val_blocks: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    c_tok: CompactTokenizer,
    device: torch.device,
) -> dict[str, float]:
    backbone.eval()
    ghost.eval()
    k_max = ghost.num_heads
    top1_hits = [0] * k_max
    top5_hits = [0] * k_max
    nll_sums = [0.0] * k_max
    counts = [0] * k_max

    emb_w = backbone.embed_weight.to(torch.bfloat16)
    n_use = min(256, int(val_blocks.shape[0]))
    for start in range(0, n_use, 16):
        batch = val_blocks[start : start + 16].to(device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_all = backbone(batch[:, :-k_max], cos_cache, sin_cache)
            preds_h = ghost(h_all)
        for k in range(k_max):
            # Head k (0-indexed) predicts token at offset +(k+1)
            tgt = batch[:, (k + 1) : (batch.shape[1] - k_max + k + 1)].reshape(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = F.linear(preds_h[k], emb_w).reshape(-1, emb_w.shape[0]).float()
            nll = F.cross_entropy(logits, tgt, reduction="sum")
            nll_sums[k] += float(nll.item())
            top5 = logits.topk(5, dim=-1).indices
            top1_hits[k] += int((top5[:, 0] == tgt).sum().item())
            top5_hits[k] += int((top5 == tgt.unsqueeze(-1)).any(dim=-1).sum().item())
            counts[k] += int(tgt.numel())

    # Print 5 qualitative greedy 4-token neural Tab completions!
    samples = [
        "今天下午我们开会讨论",
        "不好意思刚才在开会",
        "这个项目的核心难点在于",
        "如果明天不下雨的话",
        "我已经把最新的代码提交",
    ]
    print("  >> Qualitative 4-token Ghost Tab completions:", flush=True)
    for prompt in samples:
        ids = [0] + c_tok.encode(prompt)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_last = backbone(inp, cos_cache, sin_cache)[:, -1:, :]
            hs = ghost(h_last)
            toks = []
            for k in range(k_max):
                lg = F.linear(hs[k], emb_w)[0, 0].float()
                lg[0] = -1e9
                lg[1] = -1e9
                tid = int(lg.argmax().item())
                toks.append(c_tok.vocab[tid])
        print(f"     {prompt}  ==>  [{''.join(toks)}]", flush=True)

    ghost.train()
    out: dict[str, float] = {}
    for k in range(k_max):
        out[f"h{k+1}_top1"] = 100.0 * top1_hits[k] / max(1, counts[k])
        out[f"h{k+1}_top5"] = 100.0 * top5_hits[k] / max(1, counts[k])
        out[f"h{k+1}_nll"] = nll_sums[k] / max(1, counts[k])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=pathlib.Path, required=True, help="FP16 BI-18L dir")
    ap.add_argument("--corpus-dir", type=pathlib.Path, required=True, help="Dir with blocks.pt")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--bottleneck", type=int, default=256)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orig_cfg = json.loads((args.ckpt_dir / "config.json").read_text("utf-8"))
    vocab_strings: list[str] = json.loads((args.ckpt_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab_strings)

    num_layers = int(orig_cfg["num_hidden_layers"])
    raw_st = load_file(str(args.ckpt_dir / "student_fp16.safetensors"))
    embed_init = raw_st["model.embed_tokens.weight"].float().contiguous()
    backbone = Qwen3Student(raw_st, embed_init, list(range(num_layers)), orig_cfg, None).to(device)
    del raw_st, embed_init
    gc.collect()
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    ghost = MedusaGhostHeads(
        num_heads=args.num_heads,
        hidden_size=int(orig_cfg["hidden_size"]),
        bottleneck=args.bottleneck,
    ).to(device)

    n_params = sum(p.numel() for p in ghost.parameters())
    print(
        f"=== [Medusa-{args.num_heads} Ghost Head] GPU={torch.cuda.get_device_name(0)} | "
        f"bottleneck={args.bottleneck} params={n_params/1e6:.2f}M ({n_params*2/1e6:.2f} MB FP16) | "
        f"steps={args.steps} bs={args.batch_size} lr={args.lr} ===",
        flush=True,
    )

    cos_cache, sin_cache = build_rope_cache(
        512, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1_000_000.0)), device
    )
    packed = torch.load(args.corpus_dir / "blocks.pt", weights_only=True)
    val_blocks = packed[:512]
    train_blocks = packed[512:]
    n_train = int(train_blocks.shape[0])

    # Head loss weights: emphasize near-term coherence while still training lookahead t+2..t+4
    head_weights = [0.8 ** k for k in range(args.num_heads)]
    w_sum = sum(head_weights)
    head_weights = [w / w_sum for w in head_weights]

    optimizer = torch.optim.AdamW(ghost.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    warmup = min(300, max(50, args.steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    emb_w = backbone.embed_weight.to(torch.bfloat16)
    k_max = args.num_heads
    rng = torch.Generator().manual_seed(777)
    best_avg_nll = float("inf")
    step_t0 = time.perf_counter()

    m0 = evaluate_ghost_heads(backbone, ghost, val_blocks, cos_cache, sin_cache, c_tok, device)
    print(
        "[step 0] "
        + " | ".join(f"h{k+1}: top1={m0[f'h{k+1}_top1']:.1f}% nll={m0[f'h{k+1}_nll']:.3f}" for k in range(k_max)),
        flush=True,
    )

    ghost.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randint(0, n_train, (args.batch_size,), generator=rng)
        batch = train_blocks[idx].to(device, dtype=torch.long)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_all = backbone(batch[:, :-k_max], cos_cache, sin_cache)

        total_loss = torch.zeros((), device=device)
        per_head_nll = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds_h = ghost(h_all)
            for k in range(k_max):
                tgt = batch[:, (k + 1) : (batch.shape[1] - k_max + k + 1)].reshape(-1)
                logits = F.linear(preds_h[k], emb_w).reshape(-1, emb_w.shape[0])
                # Compute CE in float32 for numerical stability
                loss_k = F.cross_entropy(logits.float(), tgt)
                total_loss = total_loss + head_weights[k] * loss_k
                per_head_nll.append(float(loss_k.item()))

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(ghost.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            ms = dt / step * 1000.0
            eta_m = (args.steps - step) * (dt / step) / 60.0
            h_str = " ".join(f"h{k+1}={per_head_nll[k]:.3f}" for k in range(k_max))
            print(
                f"[step {step:5d}/{args.steps}] loss={total_loss.item():.4f} ({h_str}) "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {ms:.1f}ms/step ETA={eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate_ghost_heads(backbone, ghost, val_blocks, cos_cache, sin_cache, c_tok, device)
            avg_nll = sum(m[f"h{k+1}_nll"] for k in range(k_max)) / k_max
            print(
                f"  >> [eval {step}] avg_nll={avg_nll:.4f} | "
                + " | ".join(
                    f"h{k+1}: top1={m[f'h{k+1}_top1']:.1f}% top5={m[f'h{k+1}_top5']:.1f}% nll={m[f'h{k+1}_nll']:.3f}"
                    for k in range(k_max)
                ),
                flush=True,
            )
            if avg_nll < best_avg_nll:
                best_avg_nll = avg_nll
                out_path = args.out_dir / "ghost_heads_fp16.safetensors"
                ghost.export_safetensors(out_path)
                meta = {
                    "num_heads": args.num_heads,
                    "hidden_size": int(orig_cfg["hidden_size"]),
                    "bottleneck": args.bottleneck,
                    "step": step,
                    "metrics": {k: round(v, 4) for k, v in m.items()},
                }
                (args.out_dir / "ghost_config.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
                print(
                    f"  >> Saved BEST Ghost Head ({out_path.stat().st_size / 1e6:.2f} MB) -> {out_path}",
                    flush=True,
                )

    print(f"=== [Medusa-{args.num_heads} Ghost Head] DONE in {(time.perf_counter() - t0) / 60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
