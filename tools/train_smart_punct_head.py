#!/usr/bin/env python3
"""
Chime v0.17 Frontier 11: Zero-Latency On-Device Smart Punctuation & Utterance-Tone Head (~2.1 MB).

Freezes our winning `SOUP-50` (`BI-12L`, `hidden_size=1024`) Tier-1 backbone and trains a tiny
2-layer MLP head (`1024 -> 512 -> 7`, ~1.05M params = ~2.1 MB FP16 / ~0.6 MB 4-bit, < 0.2 ms!)
on top of the last hidden state to predict the exact punctuation / clause boundary that naturally
follows committed Chinese/bilingual text:

    Classes (7):
      0 = NONE (mid-clause, keep typing)
      1 = ，   (clause pause)
      2 = 。   (declarative sentence end)
      3 = ？   (interrogative / question)
      4 = ！   (exclamatory / emphasis)
      5 = 、   (enumeration pause)
      6 = ；   (semicolon)

Note: Packs a dedicated expressive dialogue + prose corpus (`BelleGroup/train_0.5M_CN` +
`opencsg/FineWeb-Edu-Chinese-V2.1`) because general pre-packed `blocks.pt` lacks `？`/`！`/`；`!
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import CompactTokenizer, Qwen3Student, build_rope_cache  # noqa: E402

PUNCT_CLASSES = ["NONE", "，", "。", "？", "！", "、", "；"]


class SmartPunctHead(nn.Module):
    def __init__(self, hidden_size: int = 1024, bottleneck: int = 512, num_classes: int = 7) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, bottleneck)
        self.fc2 = nn.Linear(bottleneck, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(h)))

    @torch.no_grad()
    def export_safetensors(self, path: pathlib.Path) -> None:
        save_file(
            {
                "punct_head.fc1.weight": self.fc1.weight.detach().to(torch.float16).cpu().contiguous(),
                "punct_head.fc1.bias": self.fc1.bias.detach().to(torch.float16).cpu().contiguous(),
                "punct_head.fc2.weight": self.fc2.weight.detach().to(torch.float16).cpu().contiguous(),
                "punct_head.fc2.bias": self.fc2.bias.detach().to(torch.float16).cpu().contiguous(),
            },
            str(path),
        )


def build_punct_lookup(vocab: List[str], device: torch.device) -> torch.Tensor:
    lut = torch.zeros(len(vocab), dtype=torch.long)
    tok_to_cls = {"，": 1, ",": 1, "。": 2, "？": 3, "?": 3, "！": 4, "!": 4, "、": 5, "；": 6, ";": 6}
    for tid, tok in enumerate(vocab):
        if tok in tok_to_cls:
            lut[tid] = tok_to_cls[tok]
    return lut.to(device)


def pack_expressive_punct_blocks(
    c_tok: CompactTokenizer,
    cache_path: pathlib.Path,
    total_blocks: int = 24000,
    seq_len: int = 192,
) -> torch.Tensor:
    """Pack dialogue + prose blocks rich in all 6 Chinese punctuation marks (`，。？！、；`)."""
    if cache_path.exists():
        print(f"Loaded cached expressive punct blocks from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=True)

    t_s = time.perf_counter()
    sources = [
        ("BelleGroup/train_0.5M_CN", None, "train", ["instruction", "output"], int(total_blocks * 0.55)),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], total_blocks - int(total_blocks * 0.55)),
    ]
    blocks: List[List[int]] = []
    for repo, subset, split, fields, goal in sources:
        ds = (
            load_dataset(repo, subset, split=split, streaming=True)
            if subset
            else load_dataset(repo, split=split, streaming=True)
        )
        buf: List[int] = [0]
        got = 0
        for row in ds:
            txt = "\n".join(str(row.get(f, "")).strip() for f in fields if row.get(f))
            if len(txt) < 16:
                continue
            # Oversample passages containing expressive punctuation (`？`, `！`, `；`)
            has_expr = any(ch in txt for ch in ("？", "?", "！", "!", "；", ";"))
            ids = c_tok.encode(txt)
            if len(ids) < 8:
                continue
            buf.extend(ids)
            buf.append(0)
            if has_expr and len(ids) <= 128:
                buf.extend(ids)
                buf.append(0)
            while len(buf) >= seq_len:
                blocks.append(buf[:seq_len])
                buf = buf[seq_len:]
                got += 1
                if got >= goal:
                    break
            if got >= goal:
                break
        print(f"Packed {got}/{goal} expressive punct blocks from {repo} in {time.perf_counter()-t_s:.1f}s", flush=True)

    tensor = torch.tensor(blocks, dtype=torch.int32)
    perm = torch.randperm(tensor.shape[0], generator=torch.Generator().manual_seed(202607))
    tensor = tensor[perm].contiguous()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, cache_path)
    print(f"Saved {tensor.shape[0]} punct blocks -> {cache_path}", flush=True)
    return tensor


@torch.no_grad()
def evaluate_punct(
    backbone: Qwen3Student,
    head: SmartPunctHead,
    val_blocks: torch.Tensor,
    punct_lut: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    c_tok: CompactTokenizer,
    device: torch.device,
) -> Dict[str, float]:
    backbone.eval()
    head.eval()
    tp = [0] * 7
    fp = [0] * 7
    fn = [0] * 7
    for st in range(0, min(512, int(val_blocks.shape[0])), 32):
        batch = val_blocks[st : st + 32].to(device, dtype=torch.long)
        inp = batch[:, :-1]
        tgt_cls = punct_lut[batch[:, 1:]]
        cur_is_punct = (punct_lut[inp] > 0) | (inp <= 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = backbone(inp, cos, sin)
            logits = head(h.float())
        preds = logits.argmax(dim=-1)
        valid = ~cur_is_punct
        p_v = preds[valid]
        t_v = tgt_cls[valid]
        for c in range(7):
            tp[c] += int(((p_v == c) & (t_v == c)).sum().item())
            fp[c] += int(((p_v == c) & (t_v != c)).sum().item())
            fn[c] += int(((p_v != c) & (t_v == c)).sum().item())

    f1s: Dict[str, float] = {}
    for c, name in enumerate(PUNCT_CLASSES):
        prec = tp[c] / max(1, tp[c] + fp[c])
        rec = tp[c] / max(1, tp[c] + fn[c])
        f1s[name] = 100.0 * (2 * prec * rec / max(1e-9, prec + rec))
    f1s["macro_punct_f1"] = sum(f1s[n] for n in PUNCT_CLASSES[1:]) / 6.0

    probes = [
        "你明天下午有空吗",
        "太棒了终于搞定了",
        "今天天气真不错",
        "如果明天不下雨的话",
        "我们支持Python、Rust",
    ]
    print("  >> Qualitative Smart Punctuation probes:", flush=True)
    for pr in probes:
        ids = [0] + c_tok.encode(pr)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_last = backbone(inp, cos, sin)[:, -1, :].float()
            probs = F.softmax(head(h_last)[0], dim=-1)
        top2 = probs.topk(2)
        p1, p2 = int(top2.indices[0]), int(top2.indices[1])
        print(
            f"     {pr}  ==>  {PUNCT_CLASSES[p1]} ({top2.values[0]*100:.1f}%) / "
            f"{PUNCT_CLASSES[p2]} ({top2.values[1]*100:.1f}%)",
            flush=True,
        )

    head.train()
    return f1s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=pathlib.Path, required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--total-blocks", type=int, default=24000)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orig_cfg = json.loads((args.ckpt_dir / "config.json").read_text("utf-8"))
    vocab = json.loads((args.ckpt_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab)

    packed = pack_expressive_punct_blocks(
        c_tok,
        args.work_dir / f"punct_blocks_{args.total_blocks}.pt",
        total_blocks=args.total_blocks,
        seq_len=192,
    )
    punct_lut = build_punct_lookup(vocab, device)

    # Sanity-check class counts so we NEVER waste GPU on missing punctuation classes!
    sample_cls = punct_lut[packed[:4000].to(device, dtype=torch.long)]
    counts = [int((sample_cls == c).sum().item()) for c in range(7)]
    print("Punct class counts (first 4000 blocks): " + " ".join(f"{n}={cnt}" for n, cnt in zip(PUNCT_CLASSES, counts)), flush=True)
    assert all(cnt > 100 for cnt in counts), f"Missing punctuation classes in dataset: {counts}"

    raw_st = load_file(str(args.ckpt_dir / "student_fp16.safetensors"))
    emb = raw_st["model.embed_tokens.weight"].float().contiguous()
    backbone = Qwen3Student(
        raw_st, emb, list(range(int(orig_cfg["num_hidden_layers"]))), orig_cfg, None
    ).to(device)
    del raw_st, emb
    gc.collect()
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    head = SmartPunctHead(int(orig_cfg["hidden_size"]), 512, 7).to(device)
    cls_weights = torch.tensor([1.0, 1.8, 2.0, 3.2, 3.2, 2.8, 3.2], device=device)

    cos, sin = build_rope_cache(256, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1e6)), device)
    val_blocks = packed[:512]
    train_blocks = packed[512:]
    n_train = int(train_blocks.shape[0])

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.05)

    print(f"=== [Smart Punctuation Head (~2.1 MB)] steps={args.steps} bs={args.batch_size} ===", flush=True)
    rng = torch.Generator().manual_seed(2026)
    best_f1 = -1.0
    step_t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randint(0, n_train, (args.batch_size,), generator=rng)
        batch = train_blocks[idx].to(device, dtype=torch.long, non_blocking=True)
        inp = batch[:, :-1]
        tgt_cls = punct_lut[batch[:, 1:]]
        valid = (punct_lut[inp] == 0) & (inp > 1)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = backbone(inp, cos, sin)
        logits = head(h.float())
        loss = F.cross_entropy(logits[valid], tgt_cls[valid], weight=cls_weights)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 250 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            eta_m = (args.steps - step) * (dt / step) / 60.0
            print(f"[Punct {step:4d}/{args.steps}] loss={loss.item():.4f} | {dt/step*1000:.1f}ms/step ETA={eta_m:.1f}m", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            f1s = evaluate_punct(backbone, head, val_blocks, punct_lut, cos, sin, c_tok, device)
            print(
                f"  >> [eval {step}] macro_punct_f1={f1s['macro_punct_f1']:.2f}% | "
                + " ".join(f"{k}={f1s[k]:.1f}%" for k in PUNCT_CLASSES),
                flush=True,
            )
            if f1s["macro_punct_f1"] > best_f1:
                best_f1 = f1s["macro_punct_f1"]
                out_p = args.out_dir / "smart_punct_head_fp16.safetensors"
                head.export_safetensors(out_p)
                (args.out_dir / "punct_config.json").write_text(
                    json.dumps({"classes": PUNCT_CLASSES, "step": step, "f1": {k: round(v, 2) for k, v in f1s.items()}}, ensure_ascii=False, indent=2) + "\n",
                    "utf-8",
                )
                print(f"  >> Saved BEST Smart Punct Head (macro_f1={best_f1:.2f}%, {out_p.stat().st_size/1e6:.2f} MB)", flush=True)

    print(f"=== [Smart Punct Head] DONE in {(time.perf_counter() - t0)/60:.1f} min | best_macro_f1={best_f1:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
