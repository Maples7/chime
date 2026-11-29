#!/usr/bin/env python3
"""
Chime v0.17 Research Track 1: Same-Pinyin / Confusable Hard-Negative ListNet Alignment.

Directly bridges the generative-vs-discriminative IME gap with ZERO extra latency, ZERO extra
model size, and ZERO inference code changes:
  - Synthesizes ~100K hard Chinese contrast groups `(left_ctx, y_gold, y_neg_1..4)` from clean
    Wikipedia + FineWeb-Edu-Chinese + BelleGroup prose using 4 linguistic confusers:
      (A) Exact same-pinyin word/character substitution
      (B) Critical grammar & pronoun clusters (`的/地/得`, `在/再`, `他/她/它`, `做/作/坐`, ...)
      (C) Dialect fuzzy-pinyin substitution (`z/zh`, `c/ch`, `s/sh`, `n/l`, `in/ing`, `en/eng`, `an/ang`)
      (D) Multi-char homophone / re-segmentation confusables
  - Optimizes exact sequence-level ListNet margin over `[y_gold, y_neg_1..4]` jointly with a
    frozen-base KL anchor (and preserves 3-bit Group-64 QAT for Tier-2 BI-12L, or SNLM variance
    regularization for Tier-1 BI-18L!).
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
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from pypinyin import Style, lazy_pinyin
from safetensors.torch import load_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import (  # noqa: E402
    CRITICAL_CONFUSABLE_CLUSTERS,
    CompactTokenizer,
    Qwen3Student,
    build_rope_cache,
)
from shrink_tier2_mlx import build_gpt2_byte_encoder  # noqa: E402
from train_tier2_bi12l import QatQwen3Tier2  # noqa: E402

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
SENT_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")

EXTRA_CLUSTERS: List[List[str]] = [
    ["的", "地", "得"],
    ["在", "再"],
    ["他", "她", "它"],
    ["做", "作", "坐", "座"],
    ["那", "哪"],
    ["以", "已"],
    ["像", "象"],
    ["须", "需"],
    ["即", "既"],
    ["常", "长"],
    ["带", "代", "待"],
    ["备", "倍", "背"],
    ["度", "渡"],
    ["决", "绝"],
    ["建", "健", "件", "见"],
    ["计", "记", "纪", "技", "既"],
    ["期", "其", "起", "气"],
    ["实", "时", "事", "是", "式", "市", "试"],
    ["话", "画", "化", "划"],
    ["形", "型", "行"],
]

FUZZY_PAIRS = [
    ("zh", "z"),
    ("ch", "c"),
    ("sh", "s"),
    ("ang", "an"),
    ("eng", "en"),
    ("ing", "in"),
]


def is_pure_cjk(s: str) -> bool:
    return bool(s) and all("\u4e00" <= c <= "\u9fff" for c in s)


def fuzzy_variants(py: str) -> List[str]:
    out = []
    for a, b in FUZZY_PAIRS:
        if py.startswith(a):
            out.append(b + py[len(a) :])
        elif py.startswith(b) and not py.startswith(a):
            out.append(a + py[len(b) :])
        if py.endswith(a):
            out.append(py[: -len(a)] + b)
        elif py.endswith(b) and not py.endswith(a):
            out.append(py[: -len(b)] + a)
    if py.startswith("n") and len(py) > 1:
        out.append("l" + py[1:])
    elif py.startswith("l") and len(py) > 1:
        out.append("n" + py[1:])
    elif py.startswith("f") and len(py) > 1:
        out.append("h" + py[1:])
    elif py.startswith("h") and len(py) > 1:
        out.append("f" + py[1:])
    return [x for x in out if x != py]


def build_confuser_tables(
    sentences: List[str],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, List[str]]]:
    """Build frequency-ranked 1-char and 2-char same-pinyin lookup tables from training prose."""
    char_cnt: Counter[str] = Counter()
    bigram_cnt: Counter[str] = Counter()
    for s in sentences:
        for span in CJK_RE.findall(s):
            for ch in span:
                char_cnt[ch] += 1
            for i in range(len(span) - 1):
                bigram_cnt[span[i : i + 2]] += 1

    py1: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for ch, cnt in char_cnt.most_common(5500):
        if cnt < 3:
            continue
        p = lazy_pinyin(ch, style=Style.NORMAL)[0]
        if p.isalpha():
            py1[p].append((cnt, ch))

    py2: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for bg, cnt in bigram_cnt.most_common(45000):
        if cnt < 4:
            continue
        ps = lazy_pinyin(bg, style=Style.NORMAL)
        if len(ps) == 2 and all(x.isalpha() for x in ps):
            py2[ps[0] + "'" + ps[1]].append((cnt, bg))

    py1_clean = {k: [w for _, w in sorted(v, reverse=True)[:18]] for k, v in py1.items() if len(v) >= 2}
    py2_clean = {k: [w for _, w in sorted(v, reverse=True)[:12]] for k, v in py2.items() if len(v) >= 2}

    cluster_map: Dict[str, List[str]] = {}
    for cl in list(CRITICAL_CONFUSABLE_CLUSTERS) + EXTRA_CLUSTERS:
        for ch in cl:
            others = [x for x in cl if x != ch]
            if ch in cluster_map:
                for o in others:
                    if o not in cluster_map[ch]:
                        cluster_map[ch].append(o)
            else:
                cluster_map[ch] = others
    return py1_clean, py2_clean, cluster_map


def synthesize_negatives(
    gold: str,
    py1: Dict[str, List[str]],
    py2: Dict[str, List[str]],
    cluster_map: Dict[str, List[str]],
    rng: random.Random,
    num_negs: int = 4,
) -> List[str]:
    chars = list(gold)
    n = len(chars)
    pys = lazy_pinyin(gold, style=Style.NORMAL)
    if len(pys) != n:
        return []

    negs: List[str] = []
    seen = {gold}

    def try_add(cand: str) -> None:
        if cand not in seen and len(cand) == n:
            seen.add(cand)
            negs.append(cand)

    # 1. Critical grammar/confusable single-char swap (highest priority!)
    crit_positions = [i for i, ch in enumerate(chars) if ch in cluster_map]
    rng.shuffle(crit_positions)
    for pos in crit_positions[:2]:
        alts = cluster_map[chars[pos]]
        if alts:
            c = chars[:]
            c[pos] = rng.choice(alts)
            try_add("".join(c))

    # 2. Same-pinyin 2-char bigram substitution
    bg_positions = [
        i for i in range(n - 1)
        if is_pure_cjk(chars[i]) and is_pure_cjk(chars[i + 1]) and (pys[i] + "'" + pys[i + 1]) in py2
    ]
    rng.shuffle(bg_positions)
    for pos in bg_positions[:3]:
        key = pys[pos] + "'" + pys[pos + 1]
        alts = [w for w in py2[key] if w != gold[pos : pos + 2]]
        if alts:
            c = chars[:]
            rep = rng.choice(alts[:6])
            c[pos], c[pos + 1] = rep[0], rep[1]
            try_add("".join(c))
            if len(negs) >= num_negs:
                return negs[:num_negs]

    # 3. Fuzzy-pinyin substitution (dialect confusion)
    cjk_positions = [i for i in range(n) if is_pure_cjk(chars[i]) and pys[i].isalpha()]
    rng.shuffle(cjk_positions)
    for pos in cjk_positions[:4]:
        fvs = fuzzy_variants(pys[pos])
        rng.shuffle(fvs)
        for fv in fvs:
            alts = [w for w in py1.get(fv, []) if w != chars[pos]]
            if alts:
                c = chars[:]
                c[pos] = rng.choice(alts[:6])
                try_add("".join(c))
                break
        if len(negs) >= num_negs:
            return negs[:num_negs]

    # 4. Exact same-pinyin 1-char substitution (1 or 2 positions)
    for pos in cjk_positions:
        alts = [w for w in py1.get(pys[pos], []) if w != chars[pos]]
        if alts:
            c = chars[:]
            c[pos] = rng.choice(alts[:8])
            try_add("".join(c))
            if len(negs) >= num_negs:
                return negs[:num_negs]

    return negs[:num_negs]


def build_contrast_dataset(cache_path: pathlib.Path, target_groups: int = 80000) -> List[Tuple[str, str, List[str]]]:
    if cache_path.exists():
        print(f"Loaded cached ListNet contrast groups from {cache_path}", flush=True)
        return json.loads(cache_path.read_text("utf-8"))

    t_s = time.perf_counter()
    raw_pairs: List[Tuple[str, str]] = []
    sources = [
        ("wikimedia/wikipedia", "20231101.zh", "train", ["text"], int(target_groups * 0.40)),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], int(target_groups * 0.40)),
        ("BelleGroup/train_0.5M_CN", None, "train", ["instruction", "output"], int(target_groups * 0.30)),
    ]
    for repo, subset, split, fields, cap in sources:
        ds = (
            load_dataset(repo, subset, split=split, streaming=True)
            if subset
            else load_dataset(repo, split=split, streaming=True)
        )
        got = 0
        for row in ds:
            txt = "\n".join(str(row.get(f, "")).strip() for f in fields if row.get(f))
            sents = [s.strip() for s in SENT_SPLIT_RE.split(txt) if 8 <= len(s.strip()) <= 34]
            for i, sent in enumerate(sents):
                cjk_n = sum(1 for c in sent if "\u4e00" <= c <= "\u9fff")
                if cjk_n < len(sent) * 0.78:
                    continue
                ctx = sents[i - 1][-28:] + "。" if (i > 0 and random.random() < 0.65) else ""
                raw_pairs.append((ctx, sent))
                got += 1
                if got >= cap:
                    break
            if got >= cap:
                break
        print(f"Collected {got} candidate clauses from {repo}", flush=True)

    py1, py2, cluster_map = build_confuser_tables([s for _, s in raw_pairs])
    print(f"Confuser tables ready: py1={len(py1)} syllables, py2={len(py2)} bigrams", flush=True)

    rng = random.Random(20261128)
    rng.shuffle(raw_pairs)
    groups: List[Tuple[str, str, List[str]]] = []
    for ctx, gold in raw_pairs:
        negs = synthesize_negatives(gold, py1, py2, cluster_map, rng, num_negs=4)
        if len(negs) == 4:
            groups.append((ctx, gold, negs))
            if len(groups) >= target_groups:
                break

    cache_path.write_text(json.dumps(groups, ensure_ascii=False), "utf-8")
    print(f"Synthesized {len(groups)} ListNet contrast groups in {time.perf_counter() - t_s:.1f}s -> {cache_path}", flush=True)
    return groups


class SimpleHfBpeEncoder:
    """Fast exact mirror of Chime's Rust `HfBpeTokenizer` for pruned 44.7K Tier-2 vocab."""

    def __init__(self, model_dir: pathlib.Path) -> None:
        self.vocab: Dict[str, int] = json.loads((model_dir / "vocab.json").read_text("utf-8"))
        self.merges: Dict[Tuple[str, str], int] = {}
        rank = 0
        for ln in (model_dir / "merges.txt").read_text("utf-8").splitlines():
            if not ln or ln.startswith("#version:"):
                continue
            parts = ln.split(" ")
            if len(parts) == 2:
                self.merges[(parts[0], parts[1])] = rank
                rank += 1
        self.byte_enc = build_gpt2_byte_encoder()
        self.bos_id = int(self.vocab.get("<|endoftext|>", 0))
        self._word_cache: Dict[str, List[int]] = {}

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        # Fast chunking by CJK / ASCII runs
        out: List[int] = []
        for chunk in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+|[^\u4e00-\u9fffA-Za-z0-9]+", text):
            cached = self._word_cache.get(chunk)
            if cached is not None:
                out.extend(cached)
                continue
            word = [self.byte_enc[b] for b in chunk.encode("utf-8")]
            while len(word) >= 2:
                best_r = 10**9
                best_i = -1
                for i in range(len(word) - 1):
                    r = self.merges.get((word[i], word[i + 1]))
                    if r is not None and r < best_r:
                        best_r = r
                        best_i = i
                if best_i < 0:
                    break
                a, b = word[best_i], word[best_i + 1]
                ab = a + b
                nxt = []
                i = 0
                while i < len(word):
                    if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                        nxt.append(ab)
                        i += 2
                    else:
                        nxt.append(word[i])
                        i += 1
                word = nxt
            ids = [self.vocab[p] for p in word if p in self.vocab]
            if len(self._word_cache) < 200000:
                self._word_cache[chunk] = ids
            out.extend(ids)
        return out


def score_group_batch(
    model_fn,
    seqs: List[List[int]],
    ctx_lens: List[int],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes exact sum of target log-probs over candidate span `[ctx_len .. seq_len)`."""
    max_len = max(len(s) for s in seqs)
    b = len(seqs)
    inp = torch.full((b, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((b, max_len - 1), dtype=torch.float32, device=device)
    for i, (s, cl) in enumerate(zip(seqs, ctx_lens)):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        # Target positions correspond to predicting token index `cl .. len(s)-1` (shifted by -1)
        start_pos = max(0, cl - 1)
        end_pos = max(start_pos, len(s) - 1)
        mask[i, start_pos:end_pos] = 1.0

    logits = model_fn(inp[:, :-1])  # [B, T-1, V]
    logits_f = logits.float()
    logz = torch.logsumexp(logits_f, dim=-1)  # [B, T-1]
    logp = logits_f - logz.unsqueeze(-1)
    tgt = inp[:, 1:]
    tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
    seq_scores = (tok_lp * mask).sum(dim=-1)  # [B]
    return seq_scores, logp, logz, mask


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tier1", "tier2"], required=True)
    ap.add_argument("--ckpt-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--cache-path", type=pathlib.Path, required=True)
    ap.add_argument("--groups", type=int, default=80000)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-groups", type=int, default=8, help="Groups per micro-step (x5 seqs = 40 seqs)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--beta", type=float, default=0.85, help="ListNet sharpness")
    ap.add_argument("--kl-weight", type=float, default=0.35)
    ap.add_argument("--snlm-weight", type=float, default=0.40, help="Tier-1 SNLM preservation weight")
    ap.add_argument("--eval-every", type=int, default=250)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)

    groups = build_contrast_dataset(args.cache_path, target_groups=args.groups)
    val_groups = groups[:1000]
    train_groups = groups[1000:]

    orig_cfg = json.loads((args.ckpt_dir / "config.json").read_text("utf-8"))
    raw_st = load_file(str(args.ckpt_dir / "student_fp16.safetensors"))
    embed_init = raw_st["model.embed_tokens.weight"].float().contiguous()
    num_layers = int(orig_cfg["num_hidden_layers"])
    selected_layers = list(range(num_layers))

    if args.mode == "tier2":
        enc = SimpleHfBpeEncoder(args.ckpt_dir)
        bos_id = enc.bos_id
        student = QatQwen3Tier2(raw_st, embed_init.clone(), selected_layers, orig_cfg, qat_bits=3, embed_qat_bits=4, group_size=64).to(device)
        anchor = QatQwen3Tier2(raw_st, embed_init.clone(), selected_layers, orig_cfg, qat_bits=3, embed_qat_bits=4, group_size=64).to(device)
        snlm_c = None
    else:
        vocab_strings = json.loads((args.ckpt_dir / "vocab.json").read_text("utf-8"))
        enc = CompactTokenizer(vocab_strings)
        bos_id = 0
        student = Qwen3Student(raw_st, embed_init.clone(), selected_layers, orig_cfg, None).to(device)
        anchor = Qwen3Student(raw_st, embed_init.clone(), selected_layers, orig_cfg, None).to(device)
        snlm_c = float(orig_cfg["snlm_log_z"]) if "snlm_log_z" in orig_cfg else None

    del raw_st, embed_init
    gc.collect()
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    cos_cache, sin_cache = build_rope_cache(
        256, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1_000_000.0)), device
    )

    def encode_group(ctx: str, gold: str, negs: List[str]) -> Tuple[List[List[int]], List[int]]:
        ctx_ids = [bos_id] + enc.encode(ctx) if ctx else [bos_id]
        cl = len(ctx_ids)
        seqs = [ctx_ids + enc.encode(gold)] + [ctx_ids + enc.encode(n) for n in negs]
        return seqs, [cl] * len(seqs)

    def student_fwd(inp: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if args.mode == "tier2":
                return student(inp, cos_cache, sin_cache, qat_enabled=True)
            h = student(inp, cos_cache, sin_cache)
            return F.linear(h, student.embed_weight.to(h.dtype))

    @torch.no_grad()
    def anchor_fwd(inp: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if args.mode == "tier2":
                return anchor(inp, cos_cache, sin_cache, qat_enabled=True)
            h = anchor(inp, cos_cache, sin_cache)
            return F.linear(h, anchor.embed_weight.to(h.dtype))

    @torch.no_grad()
    def eval_listnet() -> Tuple[float, float, float]:
        student.eval()
        ok = 0
        tot = 0
        margin_sum = 0.0
        logz_errs: List[torch.Tensor] = []
        for i in range(0, len(val_groups), 16):
            batch_g = val_groups[i : i + 16]
            all_seqs: List[List[int]] = []
            all_cls: List[int] = []
            for ctx, gold, negs in batch_g:
                ss, cls = encode_group(ctx, gold, negs)
                all_seqs.extend(ss)
                all_cls.extend(cls)
            scores, _, logz, mask = score_group_batch(student_fwd, all_seqs, all_cls, bos_id, device)
            scores_g = scores.view(len(batch_g), 5)
            preds = scores_g.argmax(dim=-1)
            ok += int((preds == 0).sum().item())
            tot += len(batch_g)
            best_neg = scores_g[:, 1:].max(dim=-1).values
            margin_sum += float((scores_g[:, 0] - best_neg).sum().item())
            if snlm_c is not None:
                valid_z = logz[mask > 0.5]
                logz_errs.append((valid_z - snlm_c).detach().cpu())
        student.train()
        z_std = float(torch.cat(logz_errs).std().item()) if logz_errs else 0.0
        return 100.0 * ok / max(1, tot), margin_sum / max(1, tot), z_std

    acc0, m0, z0 = eval_listnet()
    print(
        f"=== [ListNet {args.mode}] GPU={torch.cuda.get_device_name(0)} | steps={args.steps} "
        f"bs_groups={args.batch_groups}x{args.grad_accum} lr={args.lr} beta={args.beta} snlm_c={snlm_c} ===",
        flush=True,
    )
    print(f"[step 0] val_top1={acc0:.2f}% avg_margin={m0:.3f} logz_std={z0:.4f}", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim >= 2], "lr": args.lr, "weight_decay": 0.01},
            {"params": [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim < 2], "lr": args.lr, "weight_decay": 0.0},
            {"params": [student.embed_weight], "lr": args.lr * 0.5, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    warmup = min(150, max(30, args.steps // 15))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    rng = random.Random(2026)
    best_acc = acc0
    step_t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        acc_ln = 0.0
        acc_kl = 0.0
        acc_sn = 0.0

        for _ in range(args.grad_accum):
            batch_g = [train_groups[rng.randrange(len(train_groups))] for _ in range(args.batch_groups)]
            all_seqs: List[List[int]] = []
            all_cls: List[int] = []
            for ctx, gold, negs in batch_g:
                ss, cls = encode_group(ctx, gold, negs)
                all_seqs.extend(ss)
                all_cls.extend(cls)

            scores, s_lp, s_logz, mask = score_group_batch(student_fwd, all_seqs, all_cls, bos_id, device)
            scores_g = scores.view(args.batch_groups, 5) * args.beta
            targets = torch.zeros(args.batch_groups, dtype=torch.long, device=device)
            ln_loss = F.cross_entropy(scores_g, targets)

            # Anchor KL on gold sequences only (indices 0, 5, 10, ...) to lock base calibration!
            gold_idx = torch.arange(0, args.batch_groups * 5, 5, device=device)
            gold_seqs = [all_seqs[i] for i in range(0, args.batch_groups * 5, 5)]
            gold_cls = [all_cls[i] for i in range(0, args.batch_groups * 5, 5)]
            _, a_lp, _, a_mask = score_group_batch(anchor_fwd, gold_seqs, gold_cls, bos_id, device)
            t_len = a_lp.shape[1]
            s_gold_lp = s_lp[gold_idx, :t_len, :]
            kl_tok = (a_lp.exp() * (a_lp - s_gold_lp)).sum(dim=-1)
            kl_loss = (kl_tok * a_mask).sum() / a_mask.sum().clamp_min(1.0)

            sn_loss = torch.zeros((), device=device)
            if snlm_c is not None and args.snlm_weight > 0.0:
                valid_z = s_logz[mask > 0.5]
                sn_loss = (valid_z - snlm_c).pow(2).mean()

            loss = (ln_loss + args.kl_weight * kl_loss + args.snlm_weight * sn_loss) / args.grad_accum
            loss.backward()
            acc_ln += float(ln_loss.item()) / args.grad_accum
            acc_kl += float(kl_loss.item()) / args.grad_accum
            acc_sn += float(sn_loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            ms = dt / step * 1000.0
            eta_m = (args.steps - step) * (dt / step) / 60.0
            print(
                f"[ListNet-{args.mode} {step:5d}/{args.steps}] ln={acc_ln:.4f} kl={acc_kl:.4f} "
                f"sn={acc_sn:.4f} lr={scheduler.get_last_lr()[0]:.2e} | {ms:.1f}ms/step ETA={eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            v_acc, v_m, v_z = eval_listnet()
            print(
                f"  >> [eval {step}] val_top1={v_acc:.2f}% (delta={v_acc - acc0:+.2f}%) "
                f"avg_margin={v_m:.3f} logz_std={v_z:.4f}",
                flush=True,
            )
            if v_acc >= best_acc:
                best_acc = v_acc
                out_cfg = dict(orig_cfg)
                out_cfg["listnet_meta"] = {
                    "mode": args.mode,
                    "step": step,
                    "val_top1_before": round(acc0, 3),
                    "val_top1_after": round(v_acc, 3),
                    "avg_margin": round(v_m, 4),
                }
                (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", "utf-8")
                (args.out_dir / "vocab.json").write_text((args.ckpt_dir / "vocab.json").read_text("utf-8"), "utf-8")
                if (args.ckpt_dir / "merges.txt").exists():
                    (args.out_dir / "merges.txt").write_text((args.ckpt_dir / "merges.txt").read_text("utf-8"), "utf-8")
                student.export_safetensors(args.out_dir / "student_fp16.safetensors")
                print(f"  >> Saved BEST ListNet-{args.mode} checkpoint (val_top1={v_acc:.2f}%)", flush=True)

    print(f"=== [ListNet {args.mode}] DONE in {(time.perf_counter() - t0) / 60:.1f} min | {acc0:.2f}% -> {best_acc:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
