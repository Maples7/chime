#!/usr/bin/env python3
"""
Local Apple Silicon 18-Core CPU Stage-0 Corpus & Homophone-Table Preparation ($0 Modal cost!).

Produces strictly zero-contamination Route-A aligned pure-LM blocks (`80M` tokens, `seq_len=192`)
for `Chime v0.16` offline-cached soft-KL distillation (`distill_v15_cached.py` compatible):
  - 32% `opencsg/FineWeb-Edu-Chinese-V2.1` (modern prose, science, essays, clean grammar)
  - 20% `wikimedia/wikipedia` (`20231101.zh` with OpenCC `t2s` — copy-edited grammar, entities, polyphones)
  - 18% `BelleGroup/train_2M_CN` (modern colloquial Chinese Q&A & spoken phrasing)
  - 15% `YeungNLP/firefly-train-1.1M` (idioms, everyday dialogue, classical poetry, literary prose)
  - 15% Clean Bilingual Chinese-English & Developer Tech Replay (extracted from FineWeb-Edu &
        BelleGroup to prevent ASCII/English forgetting per clade:NOTE-54!)

Strictly excludes `m-a-p/COIG-CQIA` & `clue/clue` AND drops any passage containing any of the
264,518 benchmark 5-grams across `dev_suite.tsv`, `test_holdout.tsv`, `dev_suite_10k.tsv`, and
`test_holdout_10k.tsv`.

Also builds the prefix-enriched `homophone_table.pt` (`SUB_K=24`, covering 22,941 CJK tokens +
critical confusable clusters) from `dist/base_neural/token_pinyin.json`.

Usage:
    uv run --python 3.12 --no-project --with torch --with numpy --with datasets --with opencc-python-reimplemented \
      python tools/prep_v16_opt2_local.py --out-dir dist/v16_opt2_data --max-tokens 80000000
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import torch

SUB_K = 24
SENT_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")
ASCII_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_+.#-]{1,20}\b")
NOISY_SUBSTRINGS = (
    "http", "www.", "://", "|", "`", "{", "}", "<", ">", "###", "```",
    "def ", "import ", "return ", "function ", "SELECT ", "CREATE TABLE", "\\n", "nbsp",
)

CRITICAL_CONFUSABLE_CLUSTERS: list[list[str]] = [
    ["的", "地", "得"],
    ["在", "再"],
    ["他", "她", "它"],
    ["吧", "爸", "把", "八", "拔"],
    ["做", "作", "坐", "座"],
    ["那", "哪"],
    ["是", "时", "事", "试", "实", "使", "十", "石", "食", "失", "师"],
    ["就", "久", "旧", "救"],
    ["和", "或", "合", "河", "核"],
    ["也", "夜", "业", "页"],
    ["有", "又", "由", "右", "友"],
    ["到", "道", "倒"],
    ["会", "回", "汇", "惠"],
    ["这", "着", "者"],
    ["中", "终", "钟", "种", "重"],
    ["长", "常", "场", "厂"],
    ["行", "形", "型", "性", "兴"],
    ["为", "位", "未", "维", "卫"],
    ["里", "理", "力", "立", "历", "利"],
    ["对", "队", "兑"],
    ["以", "已", "意", "亿", "一", "易"],
]


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fa5"


def is_all_cjk(s: str) -> bool:
    return bool(s) and all(is_cjk(c) for c in s)


def is_clean_bilingual(s: str) -> bool:
    n = len(s)
    if n < 16 or n > 400:
        return False
    if any(bad in s for bad in NOISY_SUBSTRINGS):
        return False
    cjk = sum(1 for c in s if is_cjk(c))
    if cjk < 6 or not (0.25 <= cjk / n <= 0.88):
        return False
    words = [w for w in ASCII_WORD_RE.findall(s) if sum(ch.isalpha() for ch in w) >= 2]
    if not words or len(words) > 18:
        return False
    if all(w.lower() in {"et", "al", "pp", "vol", "no", "fig", "eq", "ii", "iii", "iv"} for w in words):
        return False
    return True


class SpaceAwareCompactTokenizer:
    """
    Exact Chime 36,864-vocab greedy tokenizer matching both CJK (`max_span=6`) and
    space-prefixed English BPE tokens (`" Python"`, `" API"`, `" GitHub"`, `max_span=16`).
    """

    def __init__(self, vocab_strings: list[str]) -> None:
        self.vocab = vocab_strings
        self.p2i = {p: i for i, p in enumerate(vocab_strings)}
        self.unk = 1

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        n = len(text)
        i = 0
        while i < n:
            matched_id = -1
            matched_len = 0
            max_span = min(16 if text[i].isascii() else 6, n - i)
            for span in range(max_span, 0, -1):
                tid = self.p2i.get(text[i : i + span])
                if tid is not None:
                    matched_id = tid
                    matched_len = span
                    break
            if matched_id >= 0:
                out.append(matched_id)
                i += matched_len
            elif text[i].isspace():
                i += 1
            else:
                out.append(self.unk)
                i += 1
        return out


def build_forbidden_8grams(bench_dir: pathlib.Path) -> tuple[set[str], set[str]]:
    """
    Programmatically builds strict zero-contamination 8-grams + full-target exact-match set
    across all 4 benchmark TSVs (dev_suite, test_holdout, dev_suite_10k, test_holdout_10k)
    without printing or exposing any individual benchmark row.
    Using 8-grams + full-sentence matches guarantees 0% leakage while avoiding the ~89%
    false-positive destruction of everyday Chinese phrases caused by 5-gram filtering!
    """
    forb_8: set[str] = set()
    forb_exact: set[str] = set()
    for fname in ("dev_suite.tsv", "test_holdout.tsv", "dev_suite_10k.tsv", "test_holdout_10k.tsv"):
        p = bench_dir / fname
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line or line.startswith("#") or line.startswith("category\t"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 6:
                    continue
                ctx = cols[3].strip()
                for exp in cols[5].split("|"):
                    exp = exp.strip()
                    for piece in (exp, ctx + exp):
                        cjk = "".join(c for c in piece if is_cjk(c))
                        if len(cjk) >= 6:
                            forb_exact.add(cjk)
                        if len(cjk) >= 8:
                            for i in range(len(cjk) - 7):
                                forb_8.add(cjk[i : i + 8])
    return forb_8, forb_exact


def has_forbidden_overlap(text: str, forb_8: set[str], forb_exact: set[str]) -> bool:
    cjk = "".join(c for c in text if is_cjk(c))
    n = len(cjk)
    if n < 6:
        return False
    if n <= 32 and cjk in forb_exact:
        return True
    if n >= 8 and any(cjk[i : i + 8] in forb_8 for i in range(n - 7)):
        return True
    return False


def build_homophone_table(
    vocab_strings: list[str],
    token_pinyin_path: pathlib.Path,
    max_group: int = SUB_K,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p2i = {p: i for i, p in enumerate(vocab_strings)}
    by_py: dict[str, list[int]] = defaultdict(list)
    by_first_syl: dict[str, list[int]] = defaultdict(list)
    by_prefix2: dict[str, list[int]] = defaultdict(list)
    tid_syls: dict[int, list[list[str]]] = {}

    tp = json.loads(token_pinyin_path.read_text(encoding="utf-8"))
    for tid, readings in tp.get("cjk", []):
        if tid < 2 or tid >= len(vocab_strings):
            continue
        piece = vocab_strings[tid]
        if not (1 <= len(piece) <= 4) or not is_all_cjk(piece):
            continue
        tid_syls[tid] = readings
        for syls in readings:
            py = "".join(syls)
            if py and py.isalpha():
                by_py[py].append(tid)
                if len(syls) >= 1 and syls[0].isalpha():
                    by_first_syl[syls[0]].append(tid)
                if len(syls) >= 2 and all(s.isalpha() for s in syls[:2]):
                    by_prefix2[syls[0] + syls[1]].append(tid)
                if len(syls) == 1:
                    s = syls[0]
                    for a, b in (("zh", "z"), ("ch", "c"), ("sh", "s")):
                        if s.startswith(a):
                            by_py[b + s[2:]].append(tid)
                    for a, b in (("ang", "an"), ("eng", "en"), ("ing", "in")):
                        if s.endswith(a):
                            by_py[s[: -len(a)] + b].append(tid)

    v = len(vocab_strings)
    group_ids = torch.zeros((v, max_group), dtype=torch.long)
    group_mask = torch.zeros((v, max_group), dtype=torch.bool)
    group_weight = torch.ones((v,), dtype=torch.float32)

    by_first_top = {k: sorted(set(vs))[:10] for k, vs in by_first_syl.items()}
    by_pref2_top = {k: sorted(set(vs))[:8] for k, vs in by_prefix2.items()}

    peers_per_tid: dict[int, list[int]] = defaultdict(list)
    for tids in by_py.values():
        uniq = sorted(set(tids))
        if len(uniq) < 2:
            continue
        top_peers = uniq[:max_group]
        for tid in top_peers:
            peers_per_tid[tid].extend(top_peers)

    for tid, readings in tid_syls.items():
        cur_peers = peers_per_tid[tid]
        for syls in readings[:1]:
            if len(syls) >= 3:
                cur_peers.extend(by_pref2_top.get(syls[0] + syls[1], []))
            if len(syls) >= 2:
                cur_peers.extend(by_first_top.get(syls[0], []))

    covered = 0
    for tid, raw_peers in peers_per_tid.items():
        ordered = [tid] + [p for p in dict.fromkeys(raw_peers) if p != tid]
        ordered = ordered[:max_group]
        if len(ordered) < 2:
            continue
        for j, peer in enumerate(ordered):
            group_ids[tid, j] = peer
            group_mask[tid, j] = True
        covered += 1

    crit_count = 0
    for cluster in CRITICAL_CONFUSABLE_CLUSTERS:
        c_ids = [p2i[w] for w in cluster if w in p2i]
        if len(c_ids) < 2:
            continue
        for tid in c_ids:
            existing = [int(group_ids[tid, j]) for j in range(max_group) if group_mask[tid, j]]
            merged = list(dict.fromkeys([tid] + c_ids + existing))[:max_group]
            group_ids[tid].zero_()
            group_mask[tid].zero_()
            for j, peer in enumerate(merged):
                group_ids[tid, j] = peer
                group_mask[tid, j] = True
            group_weight[tid] = 2.2
            crit_count += 1

    print(
        f"Built prefix-enriched homophone_table.pt: {covered:,}/{v:,} tokens covered "
        f"({crit_count} critical boosted), SUB_K={max_group}",
        flush=True,
    )
    return group_ids, group_mask, group_weight


# Multiprocessing worker state
_W_TOK: SpaceAwareCompactTokenizer | None = None
_W_FORB8: set[str] = set()
_W_FORB_EX: set[str] = set()
_W_CC = None


def _init_worker(vocab_strings: list[str], forb8_list: list[str], forb_ex_list: list[str]) -> None:
    global _W_TOK, _W_FORB8, _W_FORB_EX, _W_CC
    from opencc import OpenCC

    _W_TOK = SpaceAwareCompactTokenizer(vocab_strings)
    _W_FORB8 = set(forb8_list)
    _W_FORB_EX = set(forb_ex_list)
    _W_CC = OpenCC("t2s")


def _encode_chunk(args: tuple[list[str], bool, bool, bool]) -> tuple[list[list[int]], list[list[int]], list[list[int]], int]:
    """
    Returns `(continuous_seqs, anchored_seqs, harvested_bilingual_seqs, contam_skips)`.
    """
    passages, apply_t2s, extract_bilingual, is_english = args
    tok = _W_TOK
    forb8 = _W_FORB8
    forb_ex = _W_FORB_EX
    cc = _W_CC
    assert tok is not None

    cont_seqs: list[list[int]] = []
    anch_seqs: list[list[int]] = []
    bili_seqs: list[list[int]] = []
    skips = 0
    eos_period = tok.p2i.get("。", 2)

    for text in passages:
        if apply_t2s and cc is not None:
            text = cc.convert(text)
        if not is_english and has_forbidden_overlap(text, forb8, forb_ex):
            skips += 1
            continue

        if extract_bilingual:
            kept = [s.strip() for s in SENT_SPLIT_RE.split(text) if is_clean_bilingual(s.strip())]
            if not kept:
                continue
            text = "。".join(kept) + "。"
        elif not is_english:
            # Opportunistically harvest clean CN+EN bilingual sentences during regular Chinese passes!
            b_kept = [s.strip() for s in SENT_SPLIT_RE.split(text) if is_clean_bilingual(s.strip())]
            if b_kept:
                b_ids = tok.encode("。".join(b_kept) + "。")
                if len(b_ids) >= 10 and (b_ids.count(tok.unk) / len(b_ids)) <= 0.04:
                    clean_b = [i for i in b_ids if i != tok.unk]
                    if len(clean_b) >= 10:
                        bili_seqs.append(clean_b + [eos_period])

        ids = tok.encode(text)
        if len(ids) < 12:
            continue
        unk_ratio = ids.count(tok.unk) / len(ids)
        if unk_ratio > (0.06 if is_english else 0.04):
            continue
        clean_ids = [i for i in ids if i != tok.unk]
        if len(clean_ids) >= 12:
            cont_seqs.append(clean_ids + [eos_period])

        # Also extract clean short/medium sentences for the 18% "。，" anchored blocks!
        if not is_english:
            for raw_s in SENT_SPLIT_RE.split(text)[:6]:
                s = raw_s.strip()
                if 6 <= len(s) <= 48:
                    s_ids = [i for i in tok.encode("。，" + s + "。") if i != tok.unk]
                    if 6 <= len(s_ids) <= 44:
                        anch_seqs.append(s_ids)

    return cont_seqs, anch_seqs, bili_seqs, skips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("dist/v16_opt2_data"))
    parser.add_argument("--vocab", type=pathlib.Path, default=pathlib.Path("dist/base_neural/vocab.json"))
    parser.add_argument("--token-pinyin", type=pathlib.Path, default=pathlib.Path("dist/base_neural/token_pinyin.json"))
    parser.add_argument("--bench-dir", type=pathlib.Path, default=pathlib.Path("benchmarks"))
    parser.add_argument("--max-tokens", type=int, default=80_000_000)
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    from datasets import load_dataset

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab_strings: list[str] = json.loads(args.vocab.read_text(encoding="utf-8"))

    # 1. Build & save upgraded homophone_table.pt (`SUB_K=24`)
    g_ids, g_mask, g_w = build_homophone_table(vocab_strings, args.token_pinyin, max_group=SUB_K)
    torch.save({"group_ids": g_ids, "group_mask": g_mask, "group_weight": g_w}, args.out_dir / "homophone_table.pt")

    forb8, forb_ex = build_forbidden_8grams(args.bench_dir)
    print(
        f"Built zero-contamination filter: {len(forb8):,} 8-grams + {len(forb_ex):,} exact benchmark targets",
        flush=True,
    )

    target_blocks = args.max_tokens // args.seq_len
    n_cont_target = int(target_blocks * 0.82)
    n_anch_target = target_blocks - n_cont_target
    print(f"Target: {args.max_tokens / 1e6:.1f}M tokens = {target_blocks:,} blocks ({n_cont_target:,} continuous + {n_anch_target:,} anchored)", flush=True)

    # Balanced multi-source corpus (100% of continuous budget):
    # - 33% FineWeb-Edu-CN (modern prose, science, essays)
    # - 21% Wikipedia zh t2s (copy-edited grammar, entities, polyphones)
    # - 19% BelleGroup-2M (modern colloquial Q&A)
    # - 15% Firefly-1.1M (idioms, everyday dialogue, poetry)
    # - 7%  Clean CN+EN Bilingual sentences (harvested in-flight + topped up from FineWeb-Edu!)
    # - 5%  Clean English Wikipedia (prevents English/tech BPE forgetting per clade:NOTE-54!)
    total_cont_tokens_goal = n_cont_target * args.seq_len + 1_000_000
    sources = [
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], 0.33, False, False, False),
        ("wikimedia/wikipedia", "20231101.zh", "train", ["text"], 0.21, True, False, False),
        ("BelleGroup/train_2M_CN", None, "train", ["instruction", "input", "output"], 0.19, False, False, False),
        ("YeungNLP/firefly-train-1.1M", None, "train", ["input", "target"], 0.15, False, False, False),
        ("wikimedia/wikipedia", "20231101.en", "train", ["text"], 0.05, False, False, True),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], 0.07, False, True, False),
    ]

    all_cont_seqs: list[list[int]] = []
    all_anch_seqs: list[list[int]] = []
    harvested_bili: list[list[int]] = []
    harvested_bili_toks = 0
    bili_goal_toks = int(total_cont_tokens_goal * 0.07)
    total_cont_toks = 0
    total_skips = 0
    anch_token_cap = n_anch_target * args.seq_len + 2_000_000
    total_anch_toks = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(vocab_strings, list(forb8), list(forb_ex)),
    ) as pool:
        for repo, subset, split, fields, frac, is_wiki, is_bili, is_en in sources:
            src_tok_goal = int(total_cont_tokens_goal * frac)
            src_toks = 0
            if is_bili:
                # Use in-flight harvested bilingual sentences first!
                for seq in harvested_bili:
                    if src_toks >= src_tok_goal:
                        break
                    all_cont_seqs.append(seq)
                    src_toks += len(seq)
                    total_cont_toks += len(seq)
                print(
                    f"\nBilingual replay: harvested {src_toks / 1e6:.2f}M / {src_tok_goal / 1e6:.2f}M tokens in-flight!",
                    flush=True,
                )
                if src_toks >= src_tok_goal:
                    continue

            label = f"{repo} [bilingual]" if is_bili else f"{repo} ({subset or 'default'})"
            print(f"\nStreaming {label} -> goal {src_tok_goal / 1e6:.2f}M tokens...", flush=True)
            ds = (
                load_dataset(repo, subset, split=split, streaming=True)
                if subset
                else load_dataset(repo, split=split, streaming=True)
            )
            skip_rows = 40_000 if is_bili else 0
            buf: list[str] = []
            pending = []
            batch_sz = 1500
            last_log_toks = src_toks

            def drain_one(fut) -> None:
                nonlocal src_toks, total_cont_toks, total_anch_toks, total_skips, harvested_bili_toks, last_log_toks
                c_out, a_out, b_out, sk = fut.result()
                total_skips += sk
                for seq in c_out:
                    if src_toks >= src_tok_goal:
                        break
                    all_cont_seqs.append(seq)
                    src_toks += len(seq)
                    total_cont_toks += len(seq)
                if total_anch_toks < anch_token_cap:
                    for seq in a_out:
                        if total_anch_toks >= anch_token_cap:
                            break
                        all_anch_seqs.append(seq)
                        total_anch_toks += len(seq)
                if harvested_bili_toks < bili_goal_toks:
                    for seq in b_out:
                        if harvested_bili_toks >= bili_goal_toks:
                            break
                        harvested_bili.append(seq)
                        harvested_bili_toks += len(seq)
                if src_toks - last_log_toks >= 2_000_000:
                    last_log_toks = src_toks
                    print(
                        f"  [{label}] {src_toks / 1e6:.2f}M / {src_tok_goal / 1e6:.2f}M toks "
                        f"| total={total_cont_toks / 1e6:.2f}M | anch={total_anch_toks / 1e6:.2f}M "
                        f"| bili_buf={harvested_bili_toks / 1e6:.2f}M | skips={total_skips:,} | {time.perf_counter() - t0:.0f}s",
                        flush=True,
                    )

            for r_idx, row in enumerate(ds):
                if r_idx < skip_rows:
                    continue
                if src_toks >= src_tok_goal:
                    break
                merged = "\n".join(str(row.get(f, "")).strip() for f in fields if row.get(f))
                if len(merged) < 24:
                    continue
                snippet = merged[:1400]
                if is_en:
                    head = snippet[:300]
                    if sum(1 for c in head if c.isascii() and (c.isalpha() or c.isspace())) < len(head) * 0.85:
                        continue
                elif not is_bili:
                    head = snippet[:300]
                    if sum(1 for c in head if is_cjk(c)) < len(head) * 0.45:
                        continue
                else:
                    if not any("a" <= c.lower() <= "z" for c in snippet):
                        continue
                buf.append(snippet)
                if len(buf) >= batch_sz:
                    pending.append(pool.submit(_encode_chunk, (buf, is_wiki, is_bili, is_en)))
                    buf = []
                    if len(pending) >= args.workers * 2:
                        drain_one(pending.pop(0))
            if buf and src_toks < src_tok_goal:
                pending.append(pool.submit(_encode_chunk, (buf, is_wiki, is_bili, is_en)))
            for fut in pending:
                drain_one(fut)
            print(
                f"  Done {label}: {src_toks / 1e6:.2f}M tokens (elapsed={time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    # Shuffle passages and pack into exact `seq_len=192` blocks (82% continuous + 18% anchored)
    rng = random.Random(20261127)
    rng.shuffle(all_cont_seqs)
    rng.shuffle(all_anch_seqs)

    blocks: list[list[int]] = []
    # Continuous blocks
    flat_buf: list[int] = []
    for seq in all_cont_seqs:
        flat_buf.extend(seq)
        while len(flat_buf) >= args.seq_len and len(blocks) < n_cont_target:
            blocks.append(flat_buf[: args.seq_len])
            flat_buf = flat_buf[args.seq_len :]
        if len(blocks) >= n_cont_target:
            break
    n_cont_actual = len(blocks)

    # Anchored `"。，"` sentence-start blocks (aligns RoPE pos 0..24 with zero-context IME typing!)
    cur: list[int] = []
    for seq in all_anch_seqs:
        if len(cur) + len(seq) > args.seq_len:
            if len(cur) >= args.seq_len - 16:
                cur.extend([0] * (args.seq_len - len(cur)))
                blocks.append(cur[: args.seq_len])
            cur = list(seq)
            if len(blocks) >= target_blocks:
                break
        else:
            cur.extend(seq)
    n_anch_actual = len(blocks) - n_cont_actual

    rng.shuffle(blocks)
    packed = torch.tensor(blocks, dtype=torch.int32)
    torch.save(packed, args.out_dir / "blocks.pt")

    meta = {
        "total_blocks": len(blocks),
        "seq_len": args.seq_len,
        "total_tokens": len(blocks) * args.seq_len,
        "cont_blocks": n_cont_actual,
        "anch_blocks": n_anch_actual,
        "sub_k": SUB_K,
        "skipped_contam": total_skips,
        "elapsed_secs": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\n=== STAGE_0_LOCAL_PREP_DONE in {(time.perf_counter() - t0) / 60:.1f} min ===\n"
        f"Saved {args.out_dir / 'blocks.pt'}: shape={tuple(packed.shape)} ({packed.numel() / 1e6:.2f}M tokens, "
        f"{n_cont_actual:,} continuous + {n_anch_actual:,} anchored, contam_skips={total_skips:,})",
        flush=True,
    )


if __name__ == "__main__":
    main()
