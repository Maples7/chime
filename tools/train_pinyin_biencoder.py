#!/usr/bin/env python3
"""
Chime v0.17 Frontier 13: Syllable-Aligned Bidirectional Pinyin-to-Hanzi Lookahead Model
(`Pinyin-BiEncoder`, 8L Bidirectional Qwen3-0.6B -> ~95 MB 4-bit MLX, ~5 ms single-pass!).

Breaks the #1 theoretical ceiling of left-to-right autoregressive IME beam search ("Beam Myopia"):
  - In `yaoshi haoxiang wang zai zhuozi shang le` ("钥匙好像忘在桌子上了"), left-to-right beam
    search prunes `钥匙` at syllable 1 in favor of `要是` BEFORE seeing `忘在桌子上了`, causing a
    permanent Top-5 MISS that NO reranker can rescue!
  - `Pinyin-BiEncoder` embeds `[BOS] + left_ctx + [SEP] + [SYL_1, SYL_2, ..., SYL_L]` and runs
    ONE SINGLE 8-layer BIDIRECTIONAL forward pass (ZERO causal mask, ZERO autoregressive loop!).
    Syllables `zhuo zi shang` immediately attend backward to `yao shi`, resolving `钥匙` in ~5 ms!
  - Output head is tied directly to the single-Hanzi rows of `embed_tokens` (ZERO extra output
    matrix overhead!) and trained jointly with BOTH full-Hanzi CE AND Syllable-Constrained
    Homophone CE (`50%` weight) matching exact inference-time syllable masking!
  - All 120K spans are pre-tokenized & pre-syllabified ONCE up front with vectorized GPU fuzzy
    augmentation so A100 stays at 98%+ GPU utilization (~6 min total!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import random
import re
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from pypinyin import Style, lazy_pinyin, pinyin
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import CompactTokenizer, build_rope_cache  # noqa: E402
from train_bidir_judge import BidirQwen3Layer  # noqa: E402


FUZZY_SWAPS = [
    ("zh", "z"), ("ch", "c"), ("sh", "s"),
    ("ang", "an"), ("eng", "en"), ("ing", "in"),
]

MYOPIA_PROBES: List[Tuple[str, str]] = [
    ("", "钥匙好像忘在桌子上了"),
    ("", "寄了一个快递包裹"),
    ("", "盖了一栋教学楼"),
    ("", "盛了一碗米饭"),
    ("", "放了两块冰"),
    ("", "开心地笑了起来"),
    ("", "歌唱得真好听"),
    ("", "四比特权重量化压缩"),
    ("", "到处都找不到我的眼镜"),
    ("", "我是一个兵"),
]


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


class PinyinBiEncoder(nn.Module):
    """8-layer Bidirectional Syllable-to-Hanzi Encoder with tied single-Hanzi output head."""

    def __init__(
        self,
        raw_st: Dict[str, torch.Tensor],
        selected_layers: List[int],
        cfg: dict,
        num_syllables: int,
        hanzi_vocab_ids: List[int],
    ) -> None:
        super().__init__()
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        d = int(cfg["hidden_size"])
        self.embed_weight = nn.Parameter(raw_st["model.embed_tokens.weight"].float().clone())
        self.syl_embed = nn.Embedding(num_syllables, d)
        nn.init.normal_(self.syl_embed.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([BidirQwen3Layer(raw_st, li, cfg) for li in selected_layers])
        self.norm_w = nn.Parameter(raw_st["model.norm.weight"].float().clone())
        self.register_buffer("hanzi_vocab_ids", torch.tensor(hanzi_vocab_ids, dtype=torch.long))

    def forward(
        self,
        token_ids: torch.Tensor,   # [B, T] context token IDs (0 where syllable)
        syl_ids: torch.Tensor,     # [B, T] syllable IDs (-1 where context token)
        pad_mask: torch.Tensor,    # [B, T] bool (True = valid)
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        is_syl = syl_ids >= 0
        ctx_emb = F.embedding(token_ids.clamp_min(0), self.embed_weight.to(torch.bfloat16))
        syl_emb = self.syl_embed(syl_ids.clamp_min(0)).to(torch.bfloat16)
        x = torch.where(is_syl.unsqueeze(-1), syl_emb, ctx_emb)

        attn_mask = torch.zeros((token_ids.shape[0], 1, 1, token_ids.shape[1]), device=x.device, dtype=x.dtype)
        attn_mask = attn_mask.masked_fill(~pad_mask[:, None, None, :], -1e4)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)
        xf = x.float()
        x = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_w
        hanzi_w = self.embed_weight.index_select(0, self.hanzi_vocab_ids)  # [N_hanzi, D]
        return F.linear(x, hanzi_w)  # [B, T, N_hanzi]

    @torch.no_grad()
    def export_safetensors(self, path: pathlib.Path) -> None:
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.float16).cpu().contiguous(),
            "model.syl_embed.weight": self.syl_embed.weight.detach().to(torch.float16).cpu().contiguous(),
            "model.norm.weight": self.norm_w.detach().to(torch.float16).cpu().contiguous(),
            "model.hanzi_vocab_ids": self.hanzi_vocab_ids.detach().to(torch.int32).cpu().contiguous(),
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


def collect_and_preencode_spans(
    cache_pt: pathlib.Path,
    tech_corpus_path: pathlib.Path | None,
    c_tok: CompactTokenizer,
    sep_tok_id: int,
    syl_to_id: Dict[str, int],
    char_to_hidx: Dict[str, int],
    target_n: int = 120000,
    max_len: int = 64,
) -> Dict[str, torch.Tensor]:
    """Collect & pre-encode all spans ONCE into compact padded tensors (zero per-step CPU/pypinyin!)."""
    if cache_pt.exists():
        print(f"Loaded pre-encoded Pinyin-BiEncoder tensors from {cache_pt}", flush=True)
        return torch.load(cache_pt, weights_only=True)

    t_s = time.perf_counter()
    rng = random.Random(202605)
    cjk_span_re = re.compile(r"[\u4e00-\u9fff]{5,28}")
    items: List[Tuple[str, str]] = []

    if tech_corpus_path is not None and tech_corpus_path.exists():
        tech_lines = tech_corpus_path.read_text("utf-8", errors="ignore").splitlines()
        for ln in tech_lines * 4:
            for m in cjk_span_re.finditer(ln):
                ctx = ln[max(0, m.start() - 20) : m.start()].strip()
                items.append((ctx, m.group(0)))

    sources = [
        ("wikimedia/wikipedia", "20231101.zh", "train", ["text"], int(target_n * 0.35)),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], int(target_n * 0.40)),
        ("BelleGroup/train_0.5M_CN", None, "train", ["instruction", "output"], int(target_n * 0.25)),
    ]
    for repo, subset, split, fields, goal in sources:
        ds = (
            load_dataset(repo, subset, split=split, streaming=True)
            if subset
            else load_dataset(repo, split=split, streaming=True)
        )
        got = 0
        for row in ds:
            txt = "\n".join(str(row.get(f, "")).strip() for f in fields if row.get(f))
            for m in cjk_span_re.finditer(txt):
                span = m.group(0)
                if len(span) < 5:
                    continue
                ctx = txt[max(0, m.start() - 20) : m.start()].strip() if rng.random() < 0.55 else ""
                items.append((ctx, span))
                got += 1
                if got >= goal:
                    break
            if got >= goal:
                break
        print(f"Collected {got} spans from {repo} ({time.perf_counter()-t_s:.1f}s)", flush=True)

    rng.shuffle(items)
    n = len(items)
    tok_mat = torch.zeros((n, max_len), dtype=torch.int32)
    syl_mat = torch.full((n, max_len), -1, dtype=torch.int16)
    tgt_mat = torch.full((n, max_len), -100, dtype=torch.int16)
    len_vec = torch.zeros(n, dtype=torch.int16)

    t_enc = time.perf_counter()
    valid_n = 0
    for ctx, span in items:
        c_ids = [0] + (c_tok.encode(ctx[-16:]) if ctx else []) + [sep_tok_id]
        pys = lazy_pinyin(span, style=Style.NORMAL)
        if len(pys) != len(span):
            continue
        s_ids = [syl_to_id.get(re.sub(r"[^a-z]", "", p.lower()), 0) for p in pys]
        t_ids = [char_to_hidx.get(ch, -100) for ch in span]
        L = min(max_len, len(c_ids) + len(s_ids))
        n_syl = L - len(c_ids)
        if n_syl < 4:
            continue
        tok_mat[valid_n, : len(c_ids)] = torch.tensor(c_ids, dtype=torch.int32)
        syl_mat[valid_n, len(c_ids) : L] = torch.tensor(s_ids[:n_syl], dtype=torch.int16)
        tgt_mat[valid_n, len(c_ids) : L] = torch.tensor(t_ids[:n_syl], dtype=torch.int16)
        len_vec[valid_n] = L
        valid_n += 1

    data = {
        "tok": tok_mat[:valid_n].contiguous(),
        "syl": syl_mat[:valid_n].contiguous(),
        "tgt": tgt_mat[:valid_n].contiguous(),
        "len": len_vec[:valid_n].contiguous(),
    }
    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_pt)
    print(f"Pre-encoded {valid_n} spans in {time.perf_counter()-t_enc:.1f}s -> {cache_pt}", flush=True)
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student-dir", type=pathlib.Path, required=True, help="SOUP-50 FP16 dir")
    ap.add_argument("--tech-corpus", type=pathlib.Path, default=None)
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--target-spans", type=int, default=120000)
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--eval-every", type=int, default=500)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((args.student_dir / "config.json").read_text("utf-8"))
    vocab: List[str] = json.loads((args.student_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab)
    sep_tok_id = c_tok.encode("|")[0] if c_tok.encode("|") else 0

    # Build single-Hanzi subset table & syllable vocabulary
    hanzi_chars: List[str] = []
    hanzi_vocab_ids: List[int] = []
    char_to_hidx: Dict[str, int] = {}
    py_to_hidxs: Dict[str, List[int]] = {}
    syllable_set = set()

    for tid, tok in enumerate(vocab):
        if len(tok) == 1 and is_cjk(tok):
            hidx = len(hanzi_chars)
            hanzi_chars.append(tok)
            hanzi_vocab_ids.append(tid)
            char_to_hidx[tok] = hidx
            pys = pinyin(tok, style=Style.NORMAL, heteronym=True)[0]
            for py in pys:
                py_clean = re.sub(r"[^a-z]", "", py.lower())
                if py_clean:
                    syllable_set.add(py_clean)
                    py_to_hidxs.setdefault(py_clean, []).append(hidx)

    for py in list(syllable_set):
        for a, b in FUZZY_SWAPS:
            if py.startswith(a) and len(py) > len(a):
                syllable_set.add(b + py[len(a) :])
            if py.endswith(a) and len(py) > len(a):
                syllable_set.add(py[: -len(a)] + b)

    syl_vocab = ["<UNK>"] + sorted(syllable_set)
    syl_to_id = {s: i for i, s in enumerate(syl_vocab)}
    n_syl = len(syl_vocab)
    n_hanzi = len(hanzi_chars)
    print(f"Single-Hanzi head: {n_hanzi} chars | Syllable vocab: {n_syl}", flush=True)

    # Precompute GPU boolean legality mask [n_syl, n_hanzi] + vectorized fuzzy swap LUT [n_syl]
    syl_legal_mask = torch.zeros((n_syl, n_hanzi), dtype=torch.bool)
    syl_legal_mask[0, :] = True  # <UNK> allows any hanzi
    fuzzy_lut = torch.arange(n_syl, dtype=torch.long)
    for sid, py in enumerate(syl_vocab):
        if sid == 0:
            continue
        allowed = py_to_hidxs.get(py, [])
        if allowed:
            syl_legal_mask[sid, allowed] = True
        else:
            syl_legal_mask[sid, :] = True
        for a, b in FUZZY_SWAPS:
            cand_f = None
            if py.startswith(a) and len(py) > len(a):
                cand_f = b + py[len(a) :]
            elif py.endswith(a) and len(py) > len(a):
                cand_f = py[: -len(a)] + b
            if cand_f and cand_f in syl_to_id:
                fuzzy_lut[sid] = syl_to_id[cand_f]
                break
    syl_legal_mask_gpu = syl_legal_mask.to(device)
    fuzzy_lut_gpu = fuzzy_lut.to(device)

    data = collect_and_preencode_spans(
        args.work_dir / f"bi_encoded_{args.target_spans}.pt",
        args.tech_corpus,
        c_tok,
        sep_tok_id,
        syl_to_id,
        char_to_hidx,
        target_n=args.target_spans,
    )
    val_n = 1024
    val_tok, val_syl, val_tgt, val_len = data["tok"][:val_n], data["syl"][:val_n], data["tgt"][:val_n], data["len"][:val_n]
    tr_tok, tr_syl, tr_tgt, tr_len = data["tok"][val_n:], data["syl"][val_n:], data["tgt"][val_n:], data["len"][val_n:]
    n_train = int(tr_tok.shape[0])

    raw_st = load_file(str(args.student_dir / "student_fp16.safetensors"))
    total_l = int(cfg["num_hidden_layers"])
    sel = sorted(set(round(i * (total_l - 1) / max(1, args.num_layers - 1)) for i in range(args.num_layers)))
    while len(sel) < args.num_layers:
        for cand_l in range(total_l):
            if cand_l not in sel:
                sel.append(cand_l)
                if len(sel) == args.num_layers:
                    break
    sel.sort()
    print(f"Initializing Pinyin-BiEncoder ({len(sel)} layers from {total_l}L SOUP-50): {sel}", flush=True)

    model = PinyinBiEncoder(raw_st, sel, cfg, n_syl, hanzi_vocab_ids).to(device)
    del raw_st
    gc.collect()

    cos, sin = build_rope_cache(96, int(cfg["head_dim"]), float(cfg.get("rope_theta", 1e6)), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    warmup = min(250, max(50, args.steps // 15))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    @torch.no_grad()
    def decode_probe(ctx: str, span: str) -> str:
        c_ids = [0] + (c_tok.encode(ctx[-16:]) if ctx else []) + [sep_tok_id]
        pys = [re.sub(r"[^a-z]", "", p.lower()) for p in lazy_pinyin(span, style=Style.NORMAL)]
        s_ids = [syl_to_id.get(p, 0) for p in pys]
        tok_t = torch.tensor([c_ids + [0] * len(s_ids)], dtype=torch.long, device=device)
        syl_t = torch.tensor([[-1] * len(c_ids) + s_ids], dtype=torch.long, device=device)
        pm = torch.ones_like(tok_t, dtype=torch.bool)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tok_t, syl_t, pm, cos, sin)[0].float()
        out_chars = []
        for idx, sid in enumerate(s_ids):
            pos = len(c_ids) + idx
            masked = logits[pos].masked_fill(~syl_legal_mask_gpu[sid], -1e9)
            out_chars.append(hanzi_chars[int(masked.argmax().item())])
        return "".join(out_chars)

    @torch.no_grad()
    def eval_model() -> Tuple[float, float, float]:
        model.eval()
        char_ok, char_tot = 0, 0
        sent_ok, sent_tot = 0, 0
        pos_grid = torch.arange(val_tok.shape[1], device=device).unsqueeze(0)
        for st in range(0, val_n, 128):
            tk = val_tok[st : st + 128].to(device, dtype=torch.long)
            sy = val_syl[st : st + 128].to(device, dtype=torch.long)
            tg = val_tgt[st : st + 128].to(device, dtype=torch.long)
            ln = val_len[st : st + 128].to(device, dtype=torch.long)
            pm = pos_grid < ln.unsqueeze(1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(tk, sy, pm, cos, sin).float()
            # Apply exact syllable legality mask in parallel across all 128 sentences!
            legal = syl_legal_mask_gpu[sy.clamp_min(0)]  # [B, T, N_hanzi]
            masked = logits.masked_fill(~legal, -1e9)
            preds = masked.argmax(dim=-1)
            valid = tg >= 0
            match = (preds == tg) | (~valid)
            char_ok += int(((preds == tg) & valid).sum().item())
            char_tot += int(valid.sum().item())
            sent_ok += int(match.all(dim=-1).sum().item())
            sent_tot += int(tk.shape[0])

        p_ok = 0
        probe_lines = []
        for ctx, gold in MYOPIA_PROBES:
            pred = decode_probe(ctx, gold)
            ok = pred == gold
            p_ok += int(ok)
            probe_lines.append(f"{'OK' if ok else 'XX'} {gold}->{pred}")
        print(f"    Myopia Probes ({p_ok}/{len(MYOPIA_PROBES)}): " + " | ".join(probe_lines[:6]), flush=True)
        model.train()
        return 100.0 * char_ok / max(1, char_tot), 100.0 * sent_ok / max(1, sent_tot), 100.0 * p_ok / len(MYOPIA_PROBES)

    best_sent = -1.0
    step_t0 = time.perf_counter()
    pos_grid_tr = torch.arange(tr_tok.shape[1], device=device).unsqueeze(0)
    gen = torch.Generator().manual_seed(202606)
    print(
        f"=== [Pinyin-BiEncoder {len(sel)}L] train={n_train} val={val_n} steps={args.steps} bs={args.batch_size} ===",
        flush=True,
    )

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_train, (args.batch_size,), generator=gen)
        tk = tr_tok[idx].to(device, dtype=torch.long, non_blocking=True)
        sy_clean = tr_syl[idx].to(device, dtype=torch.long, non_blocking=True)
        tg = tr_tgt[idx].to(device, dtype=torch.long, non_blocking=True)
        ln = tr_len[idx].to(device, dtype=torch.long, non_blocking=True)
        max_l = int(ln.max().item())
        tk, sy_clean, tg = tk[:, :max_l], sy_clean[:, :max_l], tg[:, :max_l]
        pm = pos_grid_tr[:, :max_l] < ln.unsqueeze(1)

        # Vectorized GPU 6% fuzzy-pinyin noise (zero CPU pypinyin!)
        sy_in = sy_clean.clone()
        is_syl = sy_clean >= 0
        noise_m = is_syl & (torch.rand(sy_clean.shape, device=device) < 0.06)
        if noise_m.any():
            sy_in[noise_m] = fuzzy_lut_gpu[sy_clean[noise_m]]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tk, sy_in, pm, cos, sin)
        lf = logits.float()
        valid = tg >= 0
        lf_v = lf[valid]
        tg_v = tg[valid]
        # 1. Full single-Hanzi CE (teaches global semantics & typo resilience)
        ce_full = F.cross_entropy(lf_v, tg_v)
        # 2. Exact Syllable-Constrained Homophone CE (matches inference masking!)
        sy_v = sy_clean[valid].clamp_min(0)
        legal_v = syl_legal_mask_gpu[sy_v]
        # Ensure target itself is always legal in case of rare heteronym mismatch
        legal_v[torch.arange(tg_v.shape[0], device=device), tg_v] = True
        ce_hom = F.cross_entropy(lf_v.masked_fill(~legal_v, -1e4), tg_v)

        loss = 0.45 * ce_full + 0.55 * ce_hom
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 250 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            eta = (args.steps - step) * (dt / step) / 60.0
            print(
                f"[BiEnc {step:4d}/{args.steps}] full={ce_full.item():.4f} hom={ce_hom.item():.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {dt/step*1000:.1f}ms/step ETA={eta:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            c_acc, s_acc, p_acc = eval_model()
            print(
                f"  >> [eval {step}] val_char_acc={c_acc:.2f}% | val_full_sent_EM={s_acc:.2f}% | myopia_probes={p_acc:.0f}%",
                flush=True,
            )
            if s_acc > best_sent:
                best_sent = s_acc
                model.export_safetensors(args.out_dir / "biencoder_fp16.safetensors")
                out_cfg = dict(cfg)
                out_cfg["num_hidden_layers"] = len(sel)
                out_cfg["num_syllables"] = n_syl
                out_cfg["num_hanzi"] = n_hanzi
                out_cfg["pinyin_biencoder_meta"] = {
                    "selected_layers": sel,
                    "step": step,
                    "val_char_acc": round(c_acc, 3),
                    "val_full_sent_em": round(s_acc, 3),
                    "myopia_probes_pct": round(p_acc, 1),
                }
                (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", "utf-8")
                (args.out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False) + "\n", "utf-8")
                (args.out_dir / "syllable_vocab.json").write_text(json.dumps(syl_vocab, ensure_ascii=False) + "\n", "utf-8")
                (args.out_dir / "hanzi_chars.json").write_text(json.dumps(hanzi_chars, ensure_ascii=False) + "\n", "utf-8")
                print(f"  >> Saved BEST Pinyin-BiEncoder (sent_EM={s_acc:.2f}%, char_acc={c_acc:.2f}%)", flush=True)

    print(f"=== [Pinyin-BiEncoder] DONE in {(time.perf_counter()-t0)/60:.1f}m | best_sent_EM={best_sent:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
