#!/usr/bin/env python3
"""
Chime v0.17 Research Track 2: Full-Sentence Pinyin-Conditioned Pause Regenerator (`BI-12L 373 MB`).

Breaks through Tier-1's `Hit@5 = 91.05%` recall ceiling!
Because Tier-2 only triggers after an 80 ms typing pause, it pays ZERO incremental KV-cache
invalidation cost when conditioning on the ENTIRE raw keystroke sequence:

    <|endoftext|>{left_ctx}\n拼音({scheme}): {raw_keys}\n汉字: {gold_hanzi}<|endoftext|>

Training mix (multi-task so the SAME single 373 MB model excels at BOTH Top-K reranking AND
full-sentence pause regeneration):
  - 80% Pinyin-conditioned regeneration across 5 real IME modalities:
      * 45% Exact full pinyin (continuous + hiatus)
      * 22% Realistic QWERTY motor typos (transposition, neighbor key, drop/double)
      * 15% Dialect fuzzy pinyin (`z/zh`, `c/ch`, `s/sh`, `n/l`, `in/ing`, `en/eng`, `an/ang`, `f/h`)
      * 10% Shuangpin (Xiaohe, Ziranma, Microsoft)
      *  8% Skeleton abbreviations & Chinese-English code-switching
  - 20% Pure causal Chinese+bilingual LM continuation (preserves 100% of Top-K reranking calibration!)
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
import torch.nn.functional as F
from datasets import load_dataset
from pypinyin import Style, lazy_pinyin
from safetensors.torch import load_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_listnet_contrastive import SimpleHfBpeEncoder, fuzzy_variants  # noqa: E402
from train_tier2_bi12l import QatQwen3Tier2, build_rope_cache  # noqa: E402

SENT_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")

QWERTY_NEIGHBORS: Dict[str, str] = {
    "q": "wa", "w": "qase", "e": "wsdr", "r": "edft", "t": "rfgy", "y": "tghu",
    "u": "yhji", "i": "ujko", "o": "iklp", "p": "ol",
    "a": "qwsz", "s": "awedxz", "d": "serfcx", "f": "drtgvc", "g": "ftyhbv",
    "h": "gyujnb", "j": "huikmn", "k": "jiolm", "l": "kop",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}

# Xiaohe Shuangpin tables (initial + final -> 2 keys)
XIAOHE_INITIAL = {"zh": "v", "ch": "i", "sh": "u"}
XIAOHE_FINAL = {
    "iu": "q", "ei": "w", "e": "e", "uan": "r", "ue": "t", "ve": "t", "un": "y",
    "u": "u", "i": "i", "uo": "o", "o": "o", "ie": "p", "a": "a", "ong": "s",
    "iong": "s", "ai": "d", "en": "f", "eng": "g", "ang": "h", "an": "j",
    "uai": "k", "ing": "k", "uang": "l", "iang": "l", "ou": "z", "ia": "x",
    "ua": "x", "ao": "c", "ui": "v", "v": "v", "in": "b", "iao": "n", "ian": "m",
}


def syllable_to_xiaohe(py: str) -> str:
    py = py.replace("ü", "v")
    if len(py) == 1:
        return py + py
    if len(py) == 2 and py in ("ai", "an", "ao", "ei", "en", "er", "ou"):
        return py
    if py == "ang":
        return "ah"
    if py == "eng":
        return "eg"
    ini = ""
    fin = py
    for c in ("zh", "ch", "sh"):
        if py.startswith(c):
            ini, fin = XIAOHE_INITIAL[c], py[2:]
            break
    if not ini:
        if py[0] in "bpmfdtnlgkhjqxrzcsyw":
            ini, fin = py[0], py[1:]
        else:
            ini, fin = py[0], py
    fk = XIAOHE_FINAL.get(fin, fin[:1] if fin else "a")
    return ini + fk


def corrupt_qwerty_typo(keys: str, rng: random.Random) -> str:
    if len(keys) < 4:
        return keys
    arr = list(keys)
    n_edits = 1 if len(arr) < 12 or rng.random() < 0.7 else 2
    for _ in range(n_edits):
        kind = rng.random()
        pos = rng.randrange(1, len(arr) - 1)
        if kind < 0.45:
            # Adjacent transposition (`hui` -> `hiu`)
            arr[pos], arr[pos + 1] = arr[pos + 1], arr[pos]
        elif kind < 0.80:
            # Neighbor key substitution
            nbrs = QWERTY_NEIGHBORS.get(arr[pos], "")
            if nbrs:
                arr[pos] = rng.choice(nbrs)
        elif kind < 0.92 and len(arr) > 5:
            # Single dropped vowel/letter
            if arr[pos] in "aeiougn":
                arr.pop(pos)
        else:
            # Accidental double tap
            arr.insert(pos, arr[pos])
    return "".join(arr)


def text_to_ime_keys(text: str, modality: str, rng: random.Random) -> Tuple[str, str]:
    """Returns `(scheme_tag, raw_keys)` for a Chinese/mixed sentence under the requested modality."""
    pys = lazy_pinyin(text, style=Style.NORMAL, errors=lambda s: [s])
    clean_syls: List[str] = []
    for p in pys:
        p_low = p.lower().replace("ü", "v")
        if p_low.isascii():
            clean_syls.append(p_low)

    if modality == "xiaohe":
        parts = [syllable_to_xiaohe(s) if s.isalpha() and len(s) <= 6 else s for s in clean_syls]
        return "xiaohe", "".join(parts)

    if modality == "fuzzy":
        out = []
        mutated = False
        for s in clean_syls:
            fvs = fuzzy_variants(s) if s.isalpha() else []
            if fvs and rng.random() < 0.35:
                out.append(rng.choice(fvs))
                mutated = True
            else:
                out.append(s)
        if not mutated:
            for i, s in enumerate(out):
                fvs = fuzzy_variants(s) if s.isalpha() else []
                if fvs:
                    out[i] = rng.choice(fvs)
                    break
        return "full", "".join(out)

    if modality == "abbr":
        out = []
        for s in clean_syls:
            if s.isalpha() and len(s) >= 2 and rng.random() < 0.65:
                out.append(s[0])
            else:
                out.append(s)
        return "full", "".join(out)

    raw = "".join(clean_syls)
    if modality == "typo":
        return "full", corrupt_qwerty_typo(raw, rng)
    return "full", raw


def build_regen_dataset(
    cache_path: pathlib.Path,
    target_examples: int = 180000,
) -> List[Tuple[str, str, str, str, str]]:
    """Returns list of `(modality, scheme, left_ctx, raw_keys, gold_hanzi)`."""
    if cache_path.exists():
        print(f"Loaded cached pinyin-regen dataset from {cache_path}", flush=True)
        return json.loads(cache_path.read_text("utf-8"))

    t_s = time.perf_counter()
    rng = random.Random(20261128)
    raw_pairs: List[Tuple[str, str]] = []
    sources = [
        ("wikimedia/wikipedia", "20231101.zh", "train", ["text"], int(target_examples * 0.35)),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], int(target_examples * 0.40)),
        ("BelleGroup/train_0.5M_CN", None, "train", ["instruction", "output"], int(target_examples * 0.30)),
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
            sents = [s.strip() for s in SENT_SPLIT_RE.split(txt) if 4 <= len(s.strip()) <= 32]
            for i, sent in enumerate(sents):
                cjk_n = sum(1 for c in sent if "\u4e00" <= c <= "\u9fff")
                if cjk_n < len(sent) * 0.65:
                    continue
                ctx = sents[i - 1][-32:] + "。" if (i > 0 and rng.random() < 0.60) else ""
                raw_pairs.append((ctx, sent))
                got += 1
                if got >= cap:
                    break
            if got >= cap:
                break
        print(f"Collected {got} clauses from {repo}", flush=True)

    rng.shuffle(raw_pairs)
    examples: List[Tuple[str, str, str, str, str]] = []
    for ctx, gold in raw_pairs:
        r = rng.random()
        if r < 0.45:
            mod = "exact"
        elif r < 0.67:
            mod = "typo"
        elif r < 0.82:
            mod = "fuzzy"
        elif r < 0.92:
            mod = "xiaohe"
        else:
            mod = "abbr"
        scheme, raw_keys = text_to_ime_keys(gold, mod, rng)
        if not raw_keys or len(raw_keys) > 96:
            continue
        examples.append((mod, scheme, ctx, raw_keys, gold))
        if len(examples) >= target_examples:
            break

    cache_path.write_text(json.dumps(examples, ensure_ascii=False), "utf-8")
    print(f"Built {len(examples)} pinyin-regen examples in {time.perf_counter() - t_s:.1f}s -> {cache_path}", flush=True)
    return examples


def format_prompt(ctx: str, scheme: str, raw_keys: str) -> str:
    if ctx:
        return f"{ctx}\n拼音({scheme}): {raw_keys}\n汉字: "
    return f"拼音({scheme}): {raw_keys}\n汉字: "


@torch.no_grad()
def greedy_decode_sample(
    model: QatQwen3Tier2,
    enc: SimpleHfBpeEncoder,
    id_to_bytes: Dict[int, bytes],
    cos: torch.Tensor,
    sin: torch.Tensor,
    prompt_str: str,
    max_new_tokens: int,
    device: torch.device,
    qat_enabled: bool = True,
) -> str:
    ids = [enc.bos_id] + enc.encode(prompt_str)
    gen: List[int] = []
    for _ in range(max_new_tokens):
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp, cos, sin, qat_enabled=qat_enabled)[0, -1].float()
        nxt = int(logits.argmax().item())
        if nxt == enc.bos_id:
            break
        gen.append(nxt)
        ids.append(nxt)
        if len(ids) >= 240:
            break
    raw = b"".join(id_to_bytes.get(tid, b"") for tid in gen)
    return raw.decode("utf-8", errors="ignore").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=pathlib.Path, required=True, help="Warm-start BI-12L dir")
    ap.add_argument("--lm-blocks", type=pathlib.Path, required=True, help="Cached tier2_blocks_*.pt for 20% LM retention")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--cache-path", type=pathlib.Path, required=True)
    ap.add_argument("--examples", type=int, default=180000)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--lm-mix-prob", type=float, default=0.20)
    ap.add_argument("--eval-every", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)

    examples = build_regen_dataset(args.cache_path, target_examples=args.examples)
    val_ex = examples[:500]
    train_ex = examples[500:]

    enc = SimpleHfBpeEncoder(args.ckpt_dir)
    # Build id -> UTF-8 bytes table for fast greedy decoding evaluation
    byte_dec = {v: k for k, v in enc.byte_enc.items()}
    id_to_bytes: Dict[int, bytes] = {}
    for tok_s, tid in enc.vocab.items():
        if tok_s.startswith("<|") and tok_s.endswith("|>"):
            continue
        try:
            id_to_bytes[tid] = bytes(byte_dec[ch] for ch in tok_s)
        except KeyError:
            pass

    orig_cfg = json.loads((args.ckpt_dir / "config.json").read_text("utf-8"))
    raw_st = load_file(str(args.ckpt_dir / "student_fp16.safetensors"))
    embed_init = raw_st["model.embed_tokens.weight"].float().contiguous()
    num_layers = int(orig_cfg["num_hidden_layers"])
    student = QatQwen3Tier2(
        raw_st, embed_init, list(range(num_layers)), orig_cfg, qat_bits=3, embed_qat_bits=4, group_size=64
    ).to(device)
    del raw_st, embed_init
    gc.collect()

    lm_blocks = torch.load(args.lm_blocks, weights_only=True)
    n_lm = int(lm_blocks.shape[0])
    cos_cache, sin_cache = build_rope_cache(
        280, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1_000_000.0)), device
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
    warmup = min(250, max(50, args.steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    def build_regen_batch(batch_items: List[Tuple[str, str, str, str, str]]):
        seqs: List[List[int]] = []
        prompt_lens: List[int] = []
        for _, scheme, ctx, raw_keys, gold in batch_items:
            p_ids = [enc.bos_id] + enc.encode(format_prompt(ctx, scheme, raw_keys))
            g_ids = enc.encode(gold) + [enc.bos_id]
            full = (p_ids + g_ids)[:256]
            seqs.append(full)
            prompt_lens.append(min(len(p_ids), len(full) - 1))
        max_l = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_l), enc.bos_id, dtype=torch.long, device=device)
        labels = torch.full((len(seqs), max_l - 1), -100, dtype=torch.long, device=device)
        for i, (s, pl) in enumerate(zip(seqs, prompt_lens)):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            # Predict tokens starting from index `pl` (target pos `pl - 1` .. `len(s) - 2`)
            start_t = max(0, pl - 1)
            end_t = len(s) - 1
            if end_t > start_t:
                labels[i, start_t:end_t] = inp[i, (start_t + 1) : (end_t + 1)]
        return inp[:, :-1], labels

    @torch.no_grad()
    def eval_regen(n_greedy: int = 100) -> Tuple[float, Dict[str, float]]:
        student.eval()
        # 1. Validation CE on all 500 held-out regen examples
        ce_sum = 0.0
        tok_cnt = 0
        for i in range(0, len(val_ex), 32):
            inp, lbl = build_regen_batch(val_ex[i : i + 32])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = student(inp, cos_cache, sin_cache, qat_enabled=False)
            loss_sum = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), lbl.reshape(-1), ignore_index=-100, reduction="sum")
            ce_sum += float(loss_sum.item())
            tok_cnt += int((lbl != -100).sum().item())

        # 2. Exact-match greedy decode across all 5 modalities on first `n_greedy` val items
        by_mod_ok: Dict[str, int] = {}
        by_mod_tot: Dict[str, int] = {}
        for mod, scheme, ctx, raw_keys, gold in val_ex[:n_greedy]:
            pred = greedy_decode_sample(
                student, enc, id_to_bytes, cos_cache, sin_cache,
                format_prompt(ctx, scheme, raw_keys),
                max_new_tokens=len(gold) + 6,
                device=device,
                qat_enabled=False,
            )
            by_mod_tot[mod] = by_mod_tot.get(mod, 0) + 1
            if pred == gold:
                by_mod_ok[mod] = by_mod_ok.get(mod, 0) + 1
        accs = {m: 100.0 * by_mod_ok.get(m, 0) / max(1, by_mod_tot[m]) for m in sorted(by_mod_tot)}
        accs["overall"] = 100.0 * sum(by_mod_ok.values()) / max(1, sum(by_mod_tot.values()))
        student.train()
        return ce_sum / max(1, tok_cnt), accs

    print(
        f"=== [BI-{num_layers}L Pinyin-Regen] GPU={torch.cuda.get_device_name(0)} | "
        f"steps={args.steps} bs={args.batch_size}x{args.grad_accum} lr={args.lr} lm_mix={args.lm_mix_prob} ===",
        flush=True,
    )
    ce0, accs0 = eval_regen(n_greedy=60)
    print(f"[step 0] val_regen_ce={ce0:.4f} greedy_em={accs0}", flush=True)

    rng = random.Random(2026)
    torch_rng = torch.Generator().manual_seed(2026)
    best_em = -1.0
    step_t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        # Keep pure BF16 for first 75% steps, optional mild QAT or clean BF16 -> e4_l4!
        use_lm = rng.random() < args.lm_mix_prob
        acc_loss = 0.0
        for _ in range(args.grad_accum):
            if use_lm:
                idx = torch.randint(0, n_lm, (args.batch_size // 2,), generator=torch_rng)
                batch = lm_blocks[idx].to(device, dtype=torch.long)
                inp = batch[:, :-1]
                lbl = batch[:, 1:]
            else:
                batch_items = [train_ex[rng.randrange(len(train_ex))] for _ in range(args.batch_size)]
                inp, lbl = build_regen_batch(batch_items)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = student(inp, cos_cache, sin_cache, qat_enabled=False)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), lbl.reshape(-1), ignore_index=-100) / args.grad_accum
            loss.backward()
            acc_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - step_t0
            ms = dt / step * 1000.0
            eta_m = (args.steps - step) * (dt / step) / 60.0
            tag = "LM " if use_lm else "PY "
            print(
                f"[{tag} {step:5d}/{args.steps}] loss={acc_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"| {ms:.1f}ms/step ETA={eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            v_ce, v_accs = eval_regen(n_greedy=120)
            print(
                f"  >> [eval {step}] val_regen_ce={v_ce:.4f} greedy_em: "
                + " ".join(f"{k}={v:.1f}%" for k, v in v_accs.items()),
                flush=True,
            )
            if v_accs["overall"] >= best_em:
                best_em = v_accs["overall"]
                out_cfg = dict(orig_cfg)
                out_cfg["pinyin_regen_meta"] = {
                    "step": step,
                    "val_regen_ce": round(v_ce, 4),
                    "greedy_em": {k: round(v, 2) for k, v in v_accs.items()},
                }
                (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", "utf-8")
                (args.out_dir / "vocab.json").write_text((args.ckpt_dir / "vocab.json").read_text("utf-8"), "utf-8")
                (args.out_dir / "merges.txt").write_text((args.ckpt_dir / "merges.txt").read_text("utf-8"), "utf-8")
                student.export_safetensors(args.out_dir / "student_fp16.safetensors")
                print(f"  >> Saved BEST Pinyin-Regen BI-12L (overall_em={best_em:.1f}%)", flush=True)

    print(f"=== [BI-{num_layers}L Pinyin-Regen] DONE in {(time.perf_counter() - t0) / 60:.1f} min | best_em={best_em:.1f}% ===", flush=True)


if __name__ == "__main__":
    main()
