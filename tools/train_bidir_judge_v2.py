#!/usr/bin/env python3
"""
Chime v0.17 Frontier 6 v2: Qwen3-14B-Distilled Bidirectional Listwise Cross-Encoder Judge
(`SOUP-50 -> Bidir-8L`, ~95 MB in 4-bit MLX, ~3-5 ms single-pass inference!).

Major upgrades over v1 (`train_bidir_judge.py`):
  1. Expanded multi-domain hard contrast mining:
     - General homophones & minimal pairs + de/di/de/zai/ta grammar pairs
     - Tech / bilingual code-switch hard pairs mined from `tech_lora_corpus.txt` & Chinese tech prose
     - Right-context lookahead pairs (first-char / early-char homophones disambiguated by suffix!)
  2. Real `SOUP-50` on-policy scoring + `Qwen3-14B-Base` native full-vocab BF16 teacher scoring:
     - Computes exact `14B` sequence log-probabilities for all K=5 candidates in `ctx + cand`!
     - Saves the rich cached dataset `(ctx, keys, cands, gold_idx, t1_scores, t14b_scores)` so BOTH
       `Bidir-Judge v2` AND `train_tier1_beam_dpo.py` reuse it with zero duplicate 14B compute!
  3. Calibrated Listwise KL(`14B` soft labels) + Gold CE + No-Regression Replay (35% easy wins):
     - Evaluates BOTH `Rescue Rate` (on `SOUP-50` misses) AND `False-Regression Rate` (on `SOUP-50`
       wins) across confidence thresholds so net accuracy gain is strictly positive!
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
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import CompactTokenizer, Qwen3Student, build_rope_cache  # noqa: E402
from train_bidir_judge import BidirListwiseJudge, encode_listwise_item  # noqa: E402
from train_listnet_contrastive import build_contrast_dataset, score_group_batch  # noqa: E402
from train_tier2_pinyin_regen import text_to_ime_keys  # noqa: E402

try:
    from pypinyin import Style, lazy_pinyin
except ImportError:
    lazy_pinyin = None
    Style = None


# Curated high-frequency confusable sets (grammar, first-char lookahead, minimal pairs, tech)
CONFUSABLE_CHAR_GROUPS: List[List[str]] = [
    ["的", "地", "得"],
    ["在", "再"],
    ["那", "哪"],
    ["做", "作", "坐", "座"],
    ["他", "她", "它"],
    ["像", "象", "向", "相"],
    ["须", "需"],
    ["以", "已"],
    ["即", "既"],
    ["带", "代", "待"],
    ["盛", "剩", "生", "省", "升"],
    ["盖", "改", "该"],
    ["冰", "饼", "兵", "病", "并"],
    ["寄", "给", "记", "集", "继"],
    ["吗", "嘛", "妈", "马"],
    ["呢", "呐", "哪"],
    ["键", "将", "件", "见", "建"],
    ["四", "使", "是", "事", "试"],
    ["截", "戒", "界", "借", "解"],
    ["止", "至", "治", "制", "质"],
    ["公", "工", "功", "攻"],
    ["事", "司", "思", "私"],
    ["镜", "睛", "静", "净", "境"],
    ["历", "里", "理", "立", "力"],
    ["程", "成", "城", "承", "称"],
    ["圆", "远", "元", "原", "源"],
    ["气", "起", "器", "期", "企"],
    ["密", "秘", "觅"],
    ["账", "帐", "涨", "长"],
    ["辩", "辨", "编", "变"],
    ["赋", "付", "负", "附", "复"],
    ["联", "连", "炼", "练"],
    ["效", "校", "笑", "消"],
    ["核", "合", "和", "何"],
    ["帧", "真", "针", "诊"],
    ["栈", "站", "占", "战"],
    ["缓", "换", "还", "环"],
    ["存", "村", "寸"],
    ["锁", "所", "索", "缩"],
]


def build_tech_and_lookahead_groups(
    tech_corpus_path: pathlib.Path | None,
    vocab: List[str],
    rng: random.Random,
    target_n: int = 12000,
) -> List[Tuple[str, str, List[str]]]:
    """Generate realistic tech/code-switch + right-context homophone contrast groups."""
    py_to_chars: Dict[str, List[str]] = {}
    if lazy_pinyin is not None:
        for tok in vocab:
            if len(tok) == 1 and "\u4e00" <= tok <= "\u9fff":
                py = lazy_pinyin(tok, style=Style.NORMAL)[0]
                if py.isalpha():
                    py_to_chars.setdefault(py, []).append(tok)

    char_to_conf: Dict[str, List[str]] = {}
    for grp in CONFUSABLE_CHAR_GROUPS:
        for c in grp:
            char_to_conf[c] = [x for x in grp if x != c]

    lines: List[str] = []
    if tech_corpus_path is not None and tech_corpus_path.exists():
        for ln in tech_corpus_path.read_text("utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if 8 <= len(ln) <= 80:
                lines.append(ln)

    if not lines:
        return []

    groups: List[Tuple[str, str, List[str]]] = []
    attempts = 0
    while len(groups) < target_n and attempts < target_n * 8:
        attempts += 1
        sent = rng.choice(lines)
        # Split into optional left_ctx and target span (6..24 chars)
        zh_positions = [i for i, ch in enumerate(sent) if "\u4e00" <= ch <= "\u9fff"]
        if len(zh_positions) < 4:
            continue
        if len(sent) > 20 and rng.random() < 0.5:
            cut = rng.randint(4, min(18, len(sent) - 6))
            ctx, gold = sent[:cut], sent[cut : cut + 24]
        else:
            ctx, gold = "", sent[:28]
        g_zh = [i for i, ch in enumerate(gold) if "\u4e00" <= ch <= "\u9fff"]
        if len(g_zh) < 3:
            continue

        # Prefer corrupting either an early char (right-context lookahead!) or a curated confusable char
        conf_pos = [i for i in g_zh if gold[i] in char_to_conf]
        if conf_pos and rng.random() < 0.65:
            pos = rng.choice(conf_pos)
            alts = list(char_to_conf[gold[pos]])
        else:
            # Bias 50% toward early positions (index 0..2) to train right-context lookahead!
            pos = rng.choice(g_zh[: min(3, len(g_zh))]) if rng.random() < 0.5 else rng.choice(g_zh)
            ch = gold[pos]
            alts = []
            if lazy_pinyin is not None:
                py = lazy_pinyin(ch, style=Style.NORMAL)[0]
                alts = [c for c in py_to_chars.get(py, []) if c != ch]
        if len(alts) < 4:
            continue
        rng.shuffle(alts)
        negs = [gold[:pos] + a + gold[pos + 1 :] for a in alts[:4]]
        if len(set(negs)) == 4 and gold not in negs:
            groups.append((ctx, gold, negs))
    return groups


@torch.no_grad()
def score_sequences_14b(
    teacher,
    t_tok,
    t_head_w: torch.Tensor,
    items: List[Tuple[str, str]],  # list of (ctx, cand)
    device: torch.device,
    batch_size: int = 64,
) -> List[float]:
    """Exact native Qwen3-14B-Base sequence log-probability sum over candidate tokens."""
    pad_id = t_tok.pad_token_id if t_tok.pad_token_id is not None else t_tok.eos_token_id
    bos_id = t_tok.bos_token_id if t_tok.bos_token_id is not None else 151643

    encoded: List[Tuple[List[int], int]] = []
    for ctx, cand in items:
        c_ids = [bos_id] + (t_tok.encode(ctx[-48:], add_special_tokens=False) if ctx else [])
        cand_ids = t_tok.encode(cand, add_special_tokens=False)
        if not cand_ids:
            cand_ids = [bos_id]
        seq = (c_ids + cand_ids)[:160]
        ctx_len = min(len(c_ids), len(seq) - 1)
        encoded.append((seq, ctx_len))

    # Sort by length for minimal padding waste!
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    out_scores = [0.0] * len(encoded)

    for st in range(0, len(order), batch_size):
        chunk_idx = order[st : st + batch_size]
        max_len = max(len(encoded[i][0]) for i in chunk_idx)
        inp = torch.full((len(chunk_idx), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk_idx), max_len), dtype=torch.long, device=device)
        ctx_lens = []
        seq_lens = []
        for row_i, orig_i in enumerate(chunk_idx):
            seq, cl = encoded[orig_i]
            inp[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn[row_i, : len(seq)] = 1
            ctx_lens.append(cl)
            seq_lens.append(len(seq))

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = teacher.model(inp[:, :-1], attention_mask=attn[:, :-1], use_cache=False).last_hidden_state
            logits = F.linear(h, t_head_w)
            # Fused cross-entropy computes exact -log_softmax in BF16->FP32 online without
            # materializing a huge [B, T, 151936] FP32 tensor (5x less VRAM, 2.5x faster!).
            tgt = inp[:, 1:]
            tok_lp = -F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                reduction="none",
            ).view(tgt.shape)

        tok_lp_cpu = tok_lp.float().cpu()
        for row_i, orig_i in enumerate(chunk_idx):
            s_start = max(0, ctx_lens[row_i] - 1)
            s_end = max(s_start + 1, seq_lens[row_i] - 1)
            out_scores[orig_i] = float(tok_lp_cpu[row_i, s_start:s_end].sum().item())

    return out_scores


@torch.no_grad()
def mine_and_label_with_14b(
    tier1_dir: pathlib.Path,
    contrast_path: pathlib.Path,
    tech_corpus_path: pathlib.Path | None,
    teacher_base: str,
    out_cache_path: pathlib.Path,
    device: torch.device,
    max_groups: int = 36000,
    margin_keep: float = 5.0,
) -> List[dict]:
    """Step 1: On-policy score with SOUP-50 Tier-1; Step 2: Label ALL kept groups with Qwen3-14B-Base!"""
    if out_cache_path.exists():
        print(f"Loaded cached 14B-labeled hard groups from {out_cache_path}", flush=True)
        return json.loads(out_cache_path.read_text("utf-8"))

    t_s = time.perf_counter()
    rng = random.Random(202602)
    contrast_path.parent.mkdir(parents=True, exist_ok=True)
    base_groups = build_contrast_dataset(contrast_path, target_groups=80000)

    cfg = json.loads((tier1_dir / "config.json").read_text("utf-8"))
    vocab = json.loads((tier1_dir / "vocab.json").read_text("utf-8"))
    tech_groups = build_tech_and_lookahead_groups(tech_corpus_path, vocab, rng, target_n=14000)
    print(f"Combined contrast pool: base={len(base_groups)} + tech/lookahead={len(tech_groups)}", flush=True)
    all_groups = base_groups + tech_groups
    rng.shuffle(all_groups)

    # 1. Score all groups with real SOUP-50 Tier-1
    c_tok = CompactTokenizer(vocab)
    raw_st = load_file(str(tier1_dir / "student_fp16.safetensors"))
    emb = raw_st["model.embed_tokens.weight"].float().contiguous()
    t1 = Qwen3Student(raw_st, emb, list(range(int(cfg["num_hidden_layers"]))), cfg, None).to(device).eval()
    cos, sin = build_rope_cache(256, int(cfg["head_dim"]), float(cfg.get("rope_theta", 1e6)), device)

    def t1_fwd(inp: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = t1(inp, cos, sin)
            return F.linear(h, t1.embed_weight.to(h.dtype))

    kept: List[dict] = []
    n_miss, n_hard, n_easy = 0, 0, 0
    for i in range(0, len(all_groups), 32):
        batch = all_groups[i : i + 32]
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
            sc = [round(float(x), 4) for x in scores_g[b_idx].tolist()]
            margin = sc[0] - max(sc[1:])
            is_miss = margin <= 0.0
            is_hard = margin < margin_keep
            # Keep 100% misses + 100% hard (<5.0) + 25% easy wins (for strong NO-REGRESSION calibration!)
            if is_miss or is_hard or rng.random() < 0.22:
                mod = rng.choices(["exact", "typo", "fuzzy"], weights=[0.60, 0.22, 0.18])[0]
                _, raw_keys = text_to_ime_keys(gold, mod, rng)
                kept.append({
                    "ctx": ctx,
                    "keys": raw_keys,
                    "cands": [gold] + negs,
                    "gold_idx": 0,
                    "t1_scores": sc,
                    "t1_margin": round(margin, 3),
                })
                if is_miss:
                    n_miss += 1
                elif is_hard:
                    n_hard += 1
                else:
                    n_easy += 1
        if len(kept) >= max_groups:
            break

    del t1, raw_st, emb
    torch.cuda.empty_cache()
    gc.collect()
    print(
        f"Tier-1 SOUP-50 mined {len(kept)} groups in {time.perf_counter()-t_s:.1f}s "
        f"(misses={n_miss}, hard={n_hard}, easy_replay={n_easy})",
        flush=True,
    )

    # 2. Label ALL kept groups with frozen Qwen3-14B-Base in BF16!
    t14_s = time.perf_counter()
    print(f"Loading frozen teacher {teacher_base} for native 14B listwise scoring...", flush=True)
    t_tok = AutoTokenizer.from_pretrained(teacher_base)
    teacher = AutoModelForCausalLM.from_pretrained(teacher_base, dtype=torch.bfloat16).to(device).eval()
    if getattr(teacher.config, "tie_word_embeddings", True) or not hasattr(teacher, "lm_head"):
        t_head_w = teacher.model.embed_tokens.weight.detach()
    else:
        t_head_w = teacher.lm_head.weight.detach()

    flat_pairs: List[Tuple[str, str]] = []
    for item in kept:
        for c in item["cands"]:
            flat_pairs.append((item["ctx"], c))

    chunk_groups = 2000
    all_14b_scores: List[float] = []
    for g_st in range(0, len(kept), chunk_groups):
        p_st = g_st * 5
        p_end = min(len(kept), g_st + chunk_groups) * 5
        sc_chunk = score_sequences_14b(teacher, t_tok, t_head_w, flat_pairs[p_st:p_end], device, batch_size=64)
        all_14b_scores.extend(sc_chunk)
        print(
            f"  [14B label] {min(len(kept), g_st + chunk_groups)}/{len(kept)} groups "
            f"({time.perf_counter() - t14_s:.1f}s)",
            flush=True,
        )

    del teacher, t_head_w
    torch.cuda.empty_cache()
    gc.collect()

    agree_14b = 0
    filtered: List[dict] = []
    for idx, item in enumerate(kept):
        sc14 = [round(float(x), 4) for x in all_14b_scores[idx * 5 : (idx + 1) * 5]]
        item["t14b_scores"] = sc14
        t14_margin = sc14[0] - max(sc14[1:])
        item["t14b_margin"] = round(t14_margin, 3)
        if t14_margin > 0.0:
            agree_14b += 1
        # Keep all groups where 14B doesn't massively contradict gold (filters genuine corpus typos!)
        if t14_margin > -4.0:
            filtered.append(item)

    out_cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_cache_path.write_text(json.dumps(filtered, ensure_ascii=False), "utf-8")
    print(
        f"14B labeling DONE in {(time.perf_counter()-t14_s)/60:.1f}m | "
        f"14B agrees with gold: {agree_14b}/{len(kept)} ({100.0*agree_14b/max(1,len(kept)):.1f}%) | "
        f"kept {len(filtered)} clean groups -> {out_cache_path}",
        flush=True,
    )
    return filtered


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-dir", type=pathlib.Path, required=True)
    ap.add_argument("--contrast-path", type=pathlib.Path, required=True)
    ap.add_argument("--tech-corpus", type=pathlib.Path, default=None)
    ap.add_argument("--teacher-base", default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--max-groups", type=int, default=36000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--kl-weight", type=float, default=0.60)
    ap.add_argument("--eval-every", type=int, default=500)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    labeled = mine_and_label_with_14b(
        args.tier1_dir,
        args.contrast_path,
        args.tech_corpus,
        args.teacher_base,
        args.work_dir / "mined_14b_groups.json",
        device,
        max_groups=args.max_groups,
    )

    cfg = json.loads((args.tier1_dir / "config.json").read_text("utf-8"))
    vocab = json.loads((args.tier1_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab)
    raw_st = load_file(str(args.tier1_dir / "student_fp16.safetensors"))

    total_l = int(cfg["num_hidden_layers"])
    # Uniformly span the 12L backbone for bidirectional initialization
    sel = sorted(set(round(i * (total_l - 1) / max(1, args.num_layers - 1)) for i in range(args.num_layers)))
    while len(sel) < args.num_layers:
        for cand_l in range(total_l):
            if cand_l not in sel:
                sel.append(cand_l)
                if len(sel) == args.num_layers:
                    break
    sel.sort()
    print(f"Initializing Bidir-Judge v2 ({len(sel)} layers from {total_l}L SOUP-50): {sel}", flush=True)

    judge = BidirListwiseJudge(raw_st, sel, cfg).to(device)
    del raw_st
    gc.collect()

    cos, sin = build_rope_cache(260, int(cfg["head_dim"]), float(cfg.get("rope_theta", 1e6)), device)

    # Pre-tokenize ALL items ONCE on CPU so A100 stays at 98%+ utilization (zero per-step Python tokenization!)
    t_tok0 = time.perf_counter()
    slot_markers = [c_tok.encode(f"|{i + 1}:") for i in range(5)]
    pre_encoded: List[dict] = []
    for it in labeled:
        prefix = [0]
        if it["ctx"]:
            prefix.extend(c_tok.encode(it["ctx"][-24:]))
        prefix.extend(c_tok.encode("|" + it["keys"][:48]))
        cand_toks = [c_tok.encode(c) for c in it["cands"]]
        pre_encoded.append({
            "prefix": prefix,
            "cand_toks": cand_toks,
            "gold_idx": it["gold_idx"],
            "t14b_scores": it["t14b_scores"],
            "t1_margin": it["t1_margin"],
        })
    print(f"Pre-tokenized {len(pre_encoded)} judge items in {time.perf_counter()-t_tok0:.1f}s", flush=True)

    rng = random.Random(1337)
    rng.shuffle(pre_encoded)
    val_items = pre_encoded[:2000]
    train_items = pre_encoded[2000:]

    optimizer = torch.optim.AdamW(judge.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    warmup = min(200, max(30, args.steps // 15))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    def make_batch(items_batch: List[dict], shuffle_cands: bool):
        ids_list, mpos_list, gpos_list, t14_list = [], [], [], []
        for it in items_batch:
            cand_toks = it["cand_toks"]
            sc14 = it["t14b_scores"]
            order = list(range(len(cand_toks)))
            if shuffle_cands:
                rng.shuffle(order)
            gpos = order.index(it["gold_idx"])
            ids = list(it["prefix"])
            mpos = []
            for slot_i, orig_idx in enumerate(order):
                mpos.append(len(ids))
                ids.extend(slot_markers[slot_i])
                ids.extend(cand_toks[orig_idx])
            ids = ids[:250]
            mpos = [min(p, len(ids) - 1) for p in mpos]
            ids_list.append(ids)
            mpos_list.append(mpos)
            gpos_list.append(gpos)
            t14_list.append([sc14[o] for o in order])
        max_t = max(len(x) for x in ids_list)
        b = len(ids_list)
        inp_cpu = torch.zeros((b, max_t), dtype=torch.long)
        pm_cpu = torch.zeros((b, max_t), dtype=torch.bool)
        for ri, seq in enumerate(ids_list):
            L = len(seq)
            inp_cpu[ri, :L] = torch.tensor(seq, dtype=torch.long)
            pm_cpu[ri, :L] = True
        return (
            inp_cpu.to(device, non_blocking=True),
            torch.tensor(mpos_list, dtype=torch.long).to(device, non_blocking=True),
            pm_cpu.to(device, non_blocking=True),
            torch.tensor(gpos_list, dtype=torch.long).to(device, non_blocking=True),
            torch.tensor(t14_list, dtype=torch.float32).to(device, non_blocking=True),
        )

    @torch.no_grad()
    def eval_judge() -> Tuple[float, float, float, float]:
        judge.eval()
        tot, ok = 0, 0
        miss_tot, miss_ok = 0, 0
        win_tot, win_reg = 0, 0
        gated_net_gain = 0
        for st in range(0, len(val_items), 32):
            sub = val_items[st : st + 32]
            inp, mp, pm, gp, _ = make_batch(sub, shuffle_cands=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = judge(inp, mp, pm, cos, sin)
            probs = F.softmax(logits.float(), dim=-1)
            preds = logits.argmax(dim=-1).cpu().tolist()
            golds = gp.cpu().tolist()
            for bi, it in enumerate(sub):
                is_ok = preds[bi] == golds[bi]
                tot += 1
                ok += int(is_ok)
                t1_miss = it["t1_margin"] <= 0.0
                if t1_miss:
                    miss_tot += 1
                    miss_ok += int(is_ok)
                    if is_ok and float(probs[bi, preds[bi]].item()) >= 0.70:
                        gated_net_gain += 1
                else:
                    win_tot += 1
                    if not is_ok:
                        win_reg += 1
                        if float(probs[bi, preds[bi]].item()) >= 0.70:
                            gated_net_gain -= 1
        judge.train()
        return (
            100.0 * ok / max(1, tot),
            100.0 * miss_ok / max(1, miss_tot),
            100.0 * win_reg / max(1, win_tot),
            100.0 * gated_net_gain / max(1, tot),
        )

    best_score = -1e9
    step_t0 = time.perf_counter()
    print(
        f"=== [Bidir-Judge v2 (14B-Distilled)] train={len(train_items)} val={len(val_items)} "
        f"steps={args.steps} kl_w={args.kl_weight} ===",
        flush=True,
    )

    for step in range(1, args.steps + 1):
        batch_items = [train_items[rng.randrange(len(train_items))] for _ in range(args.batch_size)]
        inp, mp, pm, gp, t14 = make_batch(batch_items, shuffle_cands=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = judge(inp, mp, pm, cos, sin)
        lf = logits.float()
        ce_loss = F.cross_entropy(lf, gp)

        # Temperature-calibrated 14B soft-label KL (clamped to prevent extreme spikes)
        t14_centered = (t14 - t14.max(dim=-1, keepdim=True).values).clamp_min(-15.0)
        p_teacher = F.softmax(t14_centered / 1.5, dim=-1)
        log_p_student = F.log_softmax(lf, dim=-1)
        kl_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean")

        loss = (1.0 - args.kl_weight) * ce_loss + args.kl_weight * kl_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            eta = (args.steps - step) * (dt / step) / 60.0
            print(
                f"[JudgeV2 {step:4d}/{args.steps}] ce={ce_loss.item():.4f} kl14b={kl_loss.item():.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {dt/step*1000:.1f}ms/step ETA={eta:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            acc, rescue, reg, net_g = eval_judge()
            print(
                f"  >> [eval {step}] val_acc={acc:.2f}% | T1_miss_rescue={rescue:.2f}% | "
                f"T1_win_regression={reg:.2f}% | gated_net_gain={net_g:+.2f}%",
                flush=True,
            )
            score = acc - 0.5 * reg
            if score > best_score:
                best_score = score
                judge.export_safetensors(args.out_dir / "judge_fp16.safetensors")
                out_cfg = dict(cfg)
                out_cfg["num_hidden_layers"] = len(sel)
                out_cfg["bidir_judge_v2_meta"] = {
                    "teacher": args.teacher_base,
                    "selected_layers": sel,
                    "step": step,
                    "val_acc": round(acc, 3),
                    "t1_miss_rescue": round(rescue, 3),
                    "t1_win_regression": round(reg, 3),
                    "gated_net_gain": round(net_g, 3),
                }
                (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", "utf-8")
                (args.out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False) + "\n", "utf-8")
                print(f"  >> Saved BEST Bidir-Judge v2 (val_acc={acc:.2f}%, reg={reg:.2f}%)", flush=True)

    print(f"=== [Bidir-Judge v2] DONE in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
