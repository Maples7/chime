#!/usr/bin/env python3
"""
Chime v0.16 Option 2 — Stronger-Teacher Offline-Cached Soft-KL Distillation on Modal 1x H100.

Strictly GPU-only on Modal (Stage 0 80M-token corpus prep runs locally on Apple Silicon for $0):
  - Stage 1 (`--stage ceiling`, ~3 min, ~$0.20):
      Side-by-side Teacher Ceiling evaluation on `dev10k_mini` failures comparing
      `Qwen/Qwen3-30B-A3B-Base` vs `Qwen/Qwen3-14B-Base` (exact 36K Chime vocab).
  - Stage 2 (`--stage cache --teacher <repo>`, ~25-35 min, ~$1.65-$2.30):
      One-time resumable bf16 forward cache of 80M tokens (`Top-32 logits + full-vocab lse_t
      at T=1.25 + SUB_K=24 homophone logits`), committed to `chime-train-vol:/v16_opt2/cache/`.
  - Stage 3A (`--stage train --num-layers 18 --steps 30000`, ~30 min, ~$2.00):
      Offline-cached `BI-18L` (`MLP=3072`, 100% compatible with all existing 18L LoRAs!)
      with exact Bucketed Top-32+Tail Soft-KL + Homophone Subspace KL + Zero-WD embeddings.

Usage:
    modal run tools/modal_v16_opt2.py --stage ceiling
    modal run tools/modal_v16_opt2.py --stage cache --teacher Qwen/Qwen3-30B-A3B-Base
    modal run tools/modal_v16_opt2.py --stage train --num-layers 18 --steps 30000
"""

from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import re
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
except ImportError:
    np = None  # type: ignore
    torch = None  # type: ignore
    F = None  # type: ignore
    load_file = None  # type: ignore

import modal

APP_NAME = "chime-v16-opt2-h100"
VOL_NAME = "chime-train-vol"

TOP_K = 32
SUB_K = 24
TEMP_CACHE = 1.25
VAL_BLOCKS = 2000

# Exact BI-18L layer indices from v0.15.0 (preserves 100% Multi-LoRA compatibility!)
BI18L_LAYERS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17, 18, 19, 20, 21, 27]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "transformers>=4.51.3",
        "huggingface_hub>=0.29.0",
        "safetensors>=0.5.0",
        "numpy>=2.0.0",
        "accelerate>=1.5.0",
    )
    .add_local_file("tools/distill_v15_cached.py", remote_path="/root/distill_lib.py")
    .add_local_file("tools/eval_teacher_ceiling.py", remote_path="/root/ceiling_lib.py")
)


def _setup_hf_cache() -> None:
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/vol/hf_cache/hub"
    os.environ["TRANSFORMERS_CACHE"] = "/vol/hf_cache/hub"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ---------------------------------------------------------------------------
# Stage 1: Teacher Ceiling Showdown (`Qwen3-30B-A3B-Base` vs `Qwen3-14B-Base`)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=900,
)
def modal_stage1_ceiling(teachers: list[str] | None = None) -> dict[str, dict[str, float]]:
    _setup_hf_cache()
    import ceiling_lib as cl  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not teachers:
        teachers = ["Qwen/Qwen3-14B-Base", "Qwen/Qwen3-30B-A3B-Base"]

    eval_dir = pathlib.Path("/vol/v16_opt2/eval")
    bench_tsv = eval_dir / "dev10k_mini.tsv"
    fails_tsv = eval_dir / "v15_dev10k_mini_fail.tsv"
    vocab_path = eval_dir / "vocab.json"

    device = torch.device("cuda")
    vocab_strings = json.loads(vocab_path.read_text(encoding="utf-8"))
    c_tok = cl.CompactTokenizer(vocab_strings)

    all_rows = []
    for line in bench_tsv.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line.startswith("category\t"):
            continue
        cols = line.split("\t")
        all_rows.append(
            {
                "cat": cols[0].strip(),
                "scheme": cols[1].strip(),
                "ctx": cols[3].strip(),
                "keys": cols[4].strip(),
                "expected": [x.strip() for x in cols[5].split("|")],
            }
        )

    fail_map: dict[tuple[str, str, str, str], tuple[str, list[str]]] = {}
    for line in fails_tsv.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("category\t"):
            continue
        cols = line.split("\t")
        key = (cols[0].strip(), cols[1].strip(), cols[2].strip(), cols[3].strip())
        rank_str = cols[5].strip()
        cands = [c.strip() for c in cols[6].split(" / ") if c.strip()] if len(cols) > 6 else []
        fail_map[key] = (rank_str, cands)

    pairs: list[tuple[str, str]] = []
    row_pair_slices: dict[int, tuple[list[str], int, int]] = {}
    for idx, r in enumerate(all_rows):
        key = (r["cat"], r["scheme"], r["ctx"], r["keys"])
        if key not in fail_map:
            continue
        _, top5 = fail_map[key]
        exp0 = r["expected"][0]
        pool = list(dict.fromkeys(top5 + [exp0]))
        s_idx = len(pairs)
        for cand in pool:
            pairs.append((r["ctx"], cand))
        row_pair_slices[idx] = (pool, s_idx, len(pairs))

    print(
        f"Loaded {len(all_rows)} rows ({len(fail_map)} student failures, {len(pairs)} candidate pairs)",
        flush=True,
    )

    summary: dict[str, dict[str, float]] = {}
    for teacher_repo in teachers:
        t0 = time.perf_counter()
        print(f"\n=== Evaluating Teacher: {teacher_repo} ===", flush=True)
        hf_tok = AutoTokenizer.from_pretrained(teacher_repo)
        model = AutoModelForCausalLM.from_pretrained(teacher_repo, dtype=torch.bfloat16).to(device).eval()

        bos_id = 151643
        new_to_old = [bos_id, bos_id]
        for piece in vocab_strings[2:]:
            ids = hf_tok.encode(piece, add_special_tokens=False)
            new_to_old.append(ids[0] if len(ids) == 1 else bos_id)
        new_to_old_gpu = torch.tensor(new_to_old, dtype=torch.long, device=device)
        lm_head_36k = model.get_output_embeddings().weight.detach().index_select(0, new_to_old_gpu).contiguous()

        scores_36k = cl.score_batch_36k_vocab(
            model, lm_head_36k, new_to_old_gpu, c_tok, pairs, device, batch_size=24
        )

        # Quick throughput benchmark at bs=32 (matching Stage 2) to measure exact 80M cache ETA & VRAM safety!
        bench_bs = 32
        try:
            dummy = torch.randint(10, 30000, (bench_bs, 192), dtype=torch.long, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model.model(input_ids=dummy, use_cache=False).last_hidden_state
                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                for _ in range(5):
                    h = model.model(input_ids=dummy, use_cache=False).last_hidden_state
                    _ = F.linear(h, lm_head_36k)
                torch.cuda.synchronize()
                tok_per_s = (5 * bench_bs * 191) / max(1e-6, time.perf_counter() - ts0)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bench_bs = 16
            dummy = torch.randint(10, 30000, (bench_bs, 192), dtype=torch.long, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model.model(input_ids=dummy, use_cache=False).last_hidden_state
                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                for _ in range(5):
                    h = model.model(input_ids=dummy, use_cache=False).last_hidden_state
                    _ = F.linear(h, lm_head_36k)
                torch.cuda.synchronize()
                tok_per_s = (5 * bench_bs * 191) / max(1e-6, time.perf_counter() - ts0)
        est_cache_min = 80_000_000 / max(1.0, tok_per_s) / 60.0

        stats = defaultdict(lambda: {"n": 0, "cur1": 0, "hit5": 0, "rr5_36k": 0, "ora_36k": 0})
        for idx, r in enumerate(all_rows):
            cat = r["cat"]
            st = stats[cat]
            st["n"] += 1
            key = (r["cat"], r["scheme"], r["ctx"], r["keys"])
            if key not in fail_map:
                for k in ("cur1", "hit5", "rr5_36k", "ora_36k"):
                    st[k] += 1
                continue
            rank_str, top5 = fail_map[key]
            if rank_str != "MISS" and int(rank_str) <= 5:
                st["hit5"] += 1
            pool, s_lo, s_hi = row_pair_slices[idx]
            s36 = scores_36k[s_lo:s_hi]
            exp_set = set(r["expected"])
            n_top5 = len(top5)
            if n_top5 > 0:
                best_rr = pool[max(range(n_top5), key=lambda i: s36[i])]
                if best_rr in exp_set:
                    st["rr5_36k"] += 1
            best_ora = pool[max(range(len(pool)), key=lambda i: s36[i])]
            if best_ora in exp_set:
                st["ora_36k"] += 1

        tot = defaultdict(int)
        print(f"{'Category':<25} {'N':>4} {'Cur@1':>7} {'Hit@5':>7} {'T36k_RR5':>9} {'T36k_Ora':>9}", flush=True)
        print("-" * 66, flush=True)
        for cat in sorted(stats):
            st = stats[cat]
            n = st["n"]
            for k, v in st.items():
                tot[k] += v
            print(
                f"{cat:<25} {n:>4} {100*st['cur1']/n:6.2f}% {100*st['hit5']/n:6.2f}% "
                f"{100*st['rr5_36k']/n:8.2f}% {100*st['ora_36k']/n:8.2f}%",
                flush=True,
            )
        n = tot["n"]
        rr5 = 100.0 * tot["rr5_36k"] / n
        ora = 100.0 * tot["ora_36k"] / n
        print("-" * 66, flush=True)
        print(
            f"{'OVERALL':<25} {n:>4} {100*tot['cur1']/n:6.2f}% {100*tot['hit5']/n:6.2f}% "
            f"{rr5:8.2f}% {ora:8.2f}% | cache_speed={tok_per_s/1e3:.1f}k tok/s (80M ETA={est_cache_min:.1f} min) "
            f"| elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        summary[teacher_repo] = {
            "rr5_36k": round(rr5, 2),
            "ora_36k": round(ora, 2),
            "bench_bs": bench_bs,
            "cache_ktok_s": round(tok_per_s / 1e3, 1),
            "est_80m_cache_min": round(est_cache_min, 1),
        }

        del model, lm_head_36k
        gc.collect()
        torch.cuda.empty_cache()

    (eval_dir / "ceiling_showdown.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n=== STAGE_1_CEILING_DONE ===\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 2: One-Time Resumable Offline Teacher Cache (`SUB_K=24`, `TOP_K=32`)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=3000,
)
def modal_stage2_cache(
    teacher: str = "Qwen/Qwen3-14B-Base",
    batch_size: int = 64,
    max_train_blocks: int = 208000,
    force: bool = False,
) -> str:
    _setup_hf_cache()
    import distill_lib as dl  # type: ignore
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    data_dir = pathlib.Path("/vol/v16_opt2/data")
    vocab_strings: list[str] = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    packed = torch.load(data_dir / "blocks.pt", weights_only=True)
    hom = torch.load(data_dir / "homophone_table.pt", weights_only=True)
    group_ids_gpu = hom["group_ids"].to(device)
    sub_k = int(group_ids_gpu.shape[1])

    train_blocks = packed[VAL_BLOCKS:]
    if max_train_blocks > 0 and len(train_blocks) > max_train_blocks:
        train_blocks = train_blocks[:max_train_blocks]
    n_shard = len(train_blocks)
    seq_len = int(train_blocks.shape[1])
    pred_len = seq_len - 1

    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", teacher.split("/")[-1].lower())
    cache_dir = pathlib.Path(f"/vol/v16_opt2/cache_{tag}/shard_00_of_01")
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"

    done_blocks = 0
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("complete") and meta.get("n_shard") == n_shard and meta.get("sub_k") == sub_k:
            print(f"Cache already complete ({n_shard:,} blocks) -> {cache_dir}", flush=True)
            return str(cache_dir.parent)
        if meta.get("n_shard") == n_shard and meta.get("sub_k") == sub_k:
            done_blocks = int(meta.get("done_blocks", 0))
            print(f"Resuming cache from block {done_blocks:,}/{n_shard:,}", flush=True)

    mode = "r+" if done_blocks > 0 and (cache_dir / "top_ids.bin").exists() else "w+"
    top_ids_mm = np.memmap(cache_dir / "top_ids.bin", dtype=np.uint16, mode=mode, shape=(n_shard, pred_len, TOP_K))
    top_logits_mm = np.memmap(cache_dir / "top_logits.bin", dtype=np.float16, mode=mode, shape=(n_shard, pred_len, TOP_K))
    lse_t_mm = np.memmap(cache_dir / "lse_t.bin", dtype=np.float16, mode=mode, shape=(n_shard, pred_len))
    sub_logits_mm = np.memmap(cache_dir / "sub_logits.bin", dtype=np.float16, mode=mode, shape=(n_shard, pred_len, sub_k))

    init_snap = pathlib.Path(
        snapshot_download(
            "Qwen/Qwen3-0.6B-Base",
            allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"],
        )
    )
    new_to_old_gpu = dl.build_new_to_old_map(vocab_strings, init_snap).to(device)

    print(
        f"=== Caching {teacher} ({n_shard:,} blocks = {n_shard * pred_len / 1e6:.2f}M pred toks, "
        f"bs={batch_size}, TOP_K={TOP_K}, SUB_K={sub_k}) ===",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(teacher, dtype=torch.bfloat16).to(device).eval()
    teacher_lm_head = model.get_output_embeddings().weight.detach().index_select(0, new_to_old_gpu).contiguous()
    if hasattr(model, "lm_head"):
        del model.lm_head
    torch.cuda.empty_cache()

    inv_t = 1.0 / TEMP_CACHE
    t_loop = time.perf_counter()
    processed = 0

    with torch.no_grad():
        for pos in range(done_blocks, n_shard, batch_size):
            end = min(pos + batch_size, n_shard)
            batch_new = train_blocks[pos:end].long().to(device, non_blocking=True)
            batch_old = new_to_old_gpu[batch_new]
            targets = batch_new[:, 1:]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_t = model.model(input_ids=batch_old, use_cache=False).last_hidden_state[:, :-1, :]
                z_t = F.linear(u_t, teacher_lm_head)

            lse_t = torch.logsumexp(z_t.float() * inv_t, dim=-1).to(torch.float16)
            t_vals, t_idx = torch.topk(z_t, k=TOP_K, dim=-1, sorted=True)
            g_ids = group_ids_gpu[targets]
            s_vals = z_t.gather(-1, g_ids).to(torch.float16)

            top_ids_mm[pos:end] = t_idx.to(torch.int32).cpu().numpy().astype(np.uint16)
            top_logits_mm[pos:end] = t_vals.to(torch.float16).cpu().numpy()
            lse_t_mm[pos:end] = lse_t.cpu().numpy()
            sub_logits_mm[pos:end] = s_vals.cpu().numpy()

            processed += end - pos
            if (end % (batch_size * 100) == 0) or end == n_shard:
                top_ids_mm.flush()
                top_logits_mm.flush()
                lse_t_mm.flush()
                sub_logits_mm.flush()
                meta_path.write_text(
                    json.dumps(
                        {
                            "teacher": teacher,
                            "shard_idx": 0,
                            "num_shards": 1,
                            "s_start": 0,
                            "s_end": n_shard,
                            "n_shard": n_shard,
                            "seq_len": seq_len,
                            "pred_len": pred_len,
                            "top_k": TOP_K,
                            "sub_k": sub_k,
                            "temp": TEMP_CACHE,
                            "done_blocks": end,
                            "complete": end == n_shard,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                if (end % (batch_size * 400) == 0) or end == n_shard:
                    vol.commit()
                dt = max(1e-6, time.perf_counter() - t_loop)
                ktps = (processed * pred_len) / dt / 1e3
                eta = ((n_shard - end) * pred_len) / max(1.0, ktps * 1e3) / 60.0
                print(
                    f"  [Cache] {end:7d}/{n_shard} ({100.0*end/n_shard:5.1f}%) | "
                    f"{ktps:5.1f}k tok/s | ETA {eta:4.1f} min",
                    flush=True,
                )

    del model, teacher_lm_head
    gc.collect()
    torch.cuda.empty_cache()
    vol.commit()
    print(f"=== STAGE_2_CACHE_DONE in {(time.perf_counter()-t0)/60:.1f} min -> {cache_dir.parent} ===", flush=True)
    return str(cache_dir.parent)


# ---------------------------------------------------------------------------
# Stage 3A: Offline-Cached High-Step Student Distillation (`BI-18L`, 30K steps)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=3000,
)
def modal_stage3_train(
    cache_dir_str: str,
    route_name: str = "v16_bi18l_opt2",
    num_layers: int = 18,
    steps: int = 30000,
    batch_size: int = 32,
    grad_accum: int = 1,
    lr: float = 1.6e-4,
    kl_full_w: float = 1.0,
    kl_sub_w: float = 0.65,
    ce_w: float = 0.15,
) -> str:
    _setup_hf_cache()
    import distill_lib as dl  # type: ignore
    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    data_dir = pathlib.Path("/vol/v16_opt2/data")
    cache_dir = pathlib.Path(cache_dir_str)
    out_dir = pathlib.Path(f"/vol/v16_opt2/{route_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_strings: list[str] = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    c_tok = dl.CompactTokenizer(vocab_strings)
    vocab_size = len(vocab_strings)

    hom = torch.load(data_dir / "homophone_table.pt", weights_only=True)
    group_ids_gpu = hom["group_ids"].to(device)
    group_mask_gpu = hom["group_mask"].to(device)
    group_weight_gpu = hom["group_weight"].to(device)
    sub_k = int(group_ids_gpu.shape[1])

    selected_layers = list(range(28)) if num_layers == 28 else list(BI18L_LAYERS)
    if len(selected_layers) != num_layers:
        raise ValueError(f"Unsupported num_layers={num_layers}")

    init_snap = pathlib.Path(
        snapshot_download(
            "Qwen/Qwen3-0.6B-Base",
            allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors"],
        )
    )
    orig_cfg = json.loads((init_snap / "config.json").read_text(encoding="utf-8"))
    idx_cpu = dl.build_new_to_old_map(vocab_strings, init_snap)
    raw_st = load_file(str(init_snap / "model.safetensors"))
    embed_pruned = raw_st["model.embed_tokens.weight"].index_select(0, idx_cpu).float().contiguous()
    student = dl.Qwen3Student(raw_st, embed_pruned, selected_layers, orig_cfg, None).to(device)
    del raw_st
    gc.collect()

    student_cfg = {
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": int(orig_cfg["hidden_size"]),
        "intermediate_size": int(orig_cfg["intermediate_size"]),
        "num_hidden_layers": len(selected_layers),
        "num_attention_heads": int(orig_cfg["num_attention_heads"]),
        "num_key_value_heads": int(orig_cfg["num_key_value_heads"]),
        "head_dim": int(orig_cfg["head_dim"]),
        "rms_norm_eps": float(orig_cfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(orig_cfg.get("rope_theta", 1_000_000.0)),
        "tie_word_embeddings": True,
        "distill_v16_meta": {
            "route_name": route_name,
            "selected_layers": selected_layers,
            "cache_dir": str(cache_dir),
            "steps": steps,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(student_cfg, indent=2), encoding="utf-8")
    (out_dir / "vocab.json").write_text((data_dir / "vocab.json").read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "token_pinyin.json").write_text((data_dir / "token_pinyin.json").read_text(encoding="utf-8"), encoding="utf-8")

    cos_cache, sin_cache = dl.build_rope_cache(512, int(orig_cfg["head_dim"]), float(orig_cfg.get("rope_theta", 1_000_000.0)), device)

    packed = torch.load(data_dir / "blocks.pt", weights_only=True)
    val_blocks = packed[:VAL_BLOCKS]
    vol_shard_dir = cache_dir / "shard_00_of_01"
    meta = json.loads((vol_shard_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta.get("complete"), f"Incomplete cache at {vol_shard_dir}"
    n_s = int(meta["n_shard"])
    pred_len = int(meta["pred_len"])
    train_blocks = packed[VAL_BLOCKS : VAL_BLOCKS + n_s]

    # Stage cache files to local NVMe (/tmp/cache_local) to avoid FUSE random-read stalls across 30K steps!
    t_cp = time.perf_counter()
    shard_dir = pathlib.Path("/tmp/cache_local")
    shard_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("top_ids.bin", "top_logits.bin", "lse_t.bin", "sub_logits.bin"):
        dst = shard_dir / fname
        if not dst.exists() or dst.stat().st_size != (vol_shard_dir / fname).stat().st_size:
            shutil.copy2(vol_shard_dir / fname, dst)
    print(f"Staged 4 cache shards to local NVMe in {time.perf_counter() - t_cp:.1f}s", flush=True)

    top_ids_mm = np.memmap(shard_dir / "top_ids.bin", dtype=np.uint16, mode="r", shape=(n_s, pred_len, TOP_K))
    top_logits_mm = np.memmap(shard_dir / "top_logits.bin", dtype=np.float16, mode="r", shape=(n_s, pred_len, TOP_K))
    lse_t_mm = np.memmap(shard_dir / "lse_t.bin", dtype=np.float16, mode="r", shape=(n_s, pred_len))
    sub_logits_mm = np.memmap(shard_dir / "sub_logits.bin", dtype=np.float16, mode="r", shape=(n_s, pred_len, sub_k))

    def fetch_contiguous(start: int, count: int):
        end = start + count
        return (
            train_blocks[start:end].long().pin_memory(),
            torch.from_numpy(np.array(top_ids_mm[start:end], dtype=np.int64)).pin_memory(),
            torch.from_numpy(np.array(top_logits_mm[start:end], dtype=np.float16)).pin_memory(),
            torch.from_numpy(np.array(lse_t_mm[start:end], dtype=np.float16)).pin_memory(),
            torch.from_numpy(np.array(sub_logits_mm[start:end], dtype=np.float16)).pin_memory(),
        )

    matrix_params = [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim >= 2]
    norm_params = [p for n, p in student.named_parameters() if n != "embed_weight" and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": matrix_params, "lr": lr, "weight_decay": 0.01},
            {"params": norm_params, "lr": lr, "weight_decay": 0.0},
            {"params": [student.embed_weight], "lr": lr * 0.5, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    warmup = min(500, steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))),
    )

    start_step = 0
    best_hom = 0.0
    resume_ckpt = out_dir / "train_state.pt"
    if resume_ckpt.exists():
        ck = torch.load(resume_ckpt, map_location=device, weights_only=False)
        student.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_step = int(ck["step"])
        best_hom = float(ck.get("best_hom", 0.0))
        print(f"[{route_name}] Resumed from step {start_step}/{steps} (best_hom={best_hom:.2f}%)", flush=True)

    p0_ok, p0_tot = dl.evaluate_probes(student, c_tok, cos_cache, sin_cache, device)
    nll0, hom0 = dl.evaluate_val_nll(student, val_blocks, group_ids_gpu, group_mask_gpu, cos_cache, sin_cache, device)
    print(
        f"=== [{route_name}] H100 | {num_layers}L | steps={steps} bs={batch_size}x{grad_accum} lr={lr} "
        f"| baseline probes={p0_ok}/{p0_tot} val_nll={nll0:.4f} val_hom={hom0:.2f}% ===",
        flush=True,
    )
    best_hom = max(best_hom, hom0)

    model_fwd = torch.compile(student)

    def compute_losses(z_s_bf16, targets, t_ids, t_logits, lse_t, sub_t_logits):
        inv_t = 1.0 / TEMP_CACHE
        t_sq = TEMP_CACHE * TEMP_CACHE
        s_scaled = z_s_bf16.float() * inv_t
        lse_s = torch.logsumexp(s_scaled, dim=-1, keepdim=True)

        log_p_t_top = t_logits * inv_t - lse_t.unsqueeze(-1)
        p_t_top = log_p_t_top.exp()
        log_p_s_top = s_scaled.gather(-1, t_ids) - lse_s
        p_s_top = log_p_s_top.exp()

        p_t_tail = (1.0 - p_t_top.sum(dim=-1)).clamp(min=1e-6, max=1.0)
        p_s_tail = (1.0 - p_s_top.sum(dim=-1)).clamp(min=1e-6, max=1.0)
        kl_top = (p_t_top * (log_p_t_top - log_p_s_top)).sum(dim=-1)
        kl_tail = p_t_tail * (p_t_tail.log() - p_s_tail.log())
        kl_full = (kl_top + kl_tail).mean() * t_sq

        s_tgt = s_scaled.gather(-1, targets.unsqueeze(-1)) - lse_s
        ce_loss = (-s_tgt.squeeze(-1)).mean() * TEMP_CACHE

        targets_flat = targets.reshape(-1)
        z_s_flat = z_s_bf16.reshape(-1, vocab_size)
        sub_t_flat = sub_t_logits.reshape(-1, sub_k)
        g_ids = group_ids_gpu[targets_flat]
        g_msk = group_mask_gpu[targets_flat]
        has_g = g_msk.any(dim=-1)
        sub_w = group_weight_gpu[targets_flat] * has_g.float()
        s_sub = z_s_flat.gather(1, g_ids).float().masked_fill(~g_msk, -1e9)
        t_sub = sub_t_flat.masked_fill(~g_msk, -1e9)
        per_tok_kl = F.kl_div(F.log_softmax(s_sub, dim=-1), F.softmax(t_sub, dim=-1), reduction="none").sum(dim=-1)
        kl_sub = (per_tok_kl * sub_w).sum() / sub_w.sum().clamp_min(1.0)
        return kl_full, kl_sub, ce_loss

    loss_fn = torch.compile(compute_losses)

    rng = np.random.default_rng(20261127 + start_step)
    n_chunks = n_s // batch_size
    chunk_order = rng.permutation(n_chunks)
    chunk_offset = int(rng.integers(0, batch_size)) if n_s > batch_size * 2 else 0
    cursor = 0

    def next_start() -> int:
        nonlocal chunk_order, chunk_offset, cursor
        if cursor >= n_chunks - 1:
            chunk_order = rng.permutation(n_chunks)
            chunk_offset = int(rng.integers(0, batch_size)) if n_s > batch_size * 2 else 0
            cursor = 0
        s = int(chunk_order[cursor]) * batch_size + chunk_offset
        cursor += 1
        return min(s, n_s - batch_size)

    pool = ThreadPoolExecutor(max_workers=1)
    next_fut = pool.submit(fetch_contiguous, next_start(), batch_size)

    t_train = time.perf_counter()
    ema = None
    student.train()
    try:
        for step in range(start_step + 1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            acc_loss = acc_kf = acc_ks = acc_ce = 0.0
            for _ in range(grad_accum):
                b_new, t_ids, t_logits, lse_t, sub_t_logits = next_fut.result()
                next_fut = pool.submit(fetch_contiguous, next_start(), batch_size)

                b_new = b_new.to(device, non_blocking=True)
                t_ids = t_ids.to(device, non_blocking=True)
                t_logits = t_logits.to(device, non_blocking=True).float()
                lse_t = lse_t.to(device, non_blocking=True).float()
                sub_t_logits = sub_t_logits.to(device, non_blocking=True).float()
                targets = b_new[:, 1:]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    u_s = model_fwd(b_new, cos_cache, sin_cache)[:, :-1, :]
                    z_s = F.linear(u_s, student.embed_weight)

                kl_full, kl_sub, ce_loss = loss_fn(z_s, targets, t_ids, t_logits, lse_t, sub_t_logits)
                loss = (kl_full_w * kl_full + kl_sub_w * kl_sub + ce_w * ce_loss) / grad_accum
                loss.backward()

                acc_loss += float(loss.item())
                acc_kf += float(kl_full.item()) / grad_accum
                acc_ks += float(kl_sub.item()) / grad_accum
                acc_ce += float(ce_loss.item()) / grad_accum

            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema = acc_loss if ema is None else (0.95 * ema + 0.05 * acc_loss)

            if step in (start_step + 1, start_step + 200) or step % 1000 == 0 or step == steps:
                dt = time.perf_counter() - t_train
                ms_step = dt / max(1, step - start_step) * 1000.0
                eta = (steps - step) * ms_step / 60000.0
                lr_now = scheduler.get_last_lr()[0]
                extra = ""
                if step % 2000 == 0 or step == steps:
                    p_ok, p_tot = dl.evaluate_probes(student, c_tok, cos_cache, sin_cache, device)
                    v_nll, v_hom = dl.evaluate_val_nll(student, val_blocks, group_ids_gpu, group_mask_gpu, cos_cache, sin_cache, device)
                    extra = f" | probes={p_ok}/{p_tot} val_nll={v_nll:.4f} val_hom={v_hom:.2f}%"
                    if v_hom > best_hom:
                        best_hom = v_hom
                        student.export_safetensors(out_dir / "student_best_fp16.safetensors")
                        extra += " [BEST]"
                print(
                    f"[{route_name} {step:5d}/{steps}] loss={acc_loss:.4f} (ema={ema:.4f}) "
                    f"kl_f={acc_kf:.3f} kl_s={acc_ks:.3f} ce={acc_ce:.3f} lr={lr_now:.2e} | "
                    f"{ms_step:.1f}ms/step ETA={eta:.1f}m{extra}",
                    flush=True,
                )

            if step % 5000 == 0 or step == steps:
                student.export_safetensors(out_dir / "student_fp16.safetensors")
                tmp_st = out_dir / "train_state.tmp.pt"
                torch.save(
                    {"step": step, "best_hom": best_hom, "model": student.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
                    tmp_st,
                )
                tmp_st.replace(resume_ckpt)
                vol.commit()
                print(f"  [SAVED checkpoint @ step {step} -> {out_dir}]", flush=True)
    finally:
        pool.shutdown(wait=False)

    print(f"=== STAGE_3_DONE [{route_name}] best_val_hom={best_hom:.2f}% elapsed={(time.perf_counter()-t0)/60:.1f} min ===", flush=True)
    return str(out_dir)


@app.local_entrypoint()
def main(
    stage: str = "ceiling",
    teacher: str = "Qwen/Qwen3-14B-Base",
    cache_dir: str = "",
    route_name: str = "v16_bi18l_opt2",
    num_layers: int = 18,
    steps: int = 30000,
    batch_size: int = 32,
    cache_batch_size: int = 64,
    max_train_blocks: int = 208000,
) -> None:
    if stage == "ceiling":
        res = modal_stage1_ceiling.remote(["Qwen/Qwen3-14B-Base", "Qwen/Qwen3-30B-A3B-Base"])
        print("Stage 1 summary:", res)
    elif stage == "cache":
        out = modal_stage2_cache.remote(
            teacher=teacher,
            batch_size=cache_batch_size,
            max_train_blocks=max_train_blocks,
        )
        print("Stage 2 cache dir:", out)
    elif stage == "train":
        if not cache_dir:
            tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", teacher.split("/")[-1].lower())
            cache_dir = f"/vol/v16_opt2/cache_{tag}"
        out = modal_stage3_train.remote(
            cache_dir_str=cache_dir,
            route_name=route_name,
            num_layers=num_layers,
            steps=steps,
            batch_size=batch_size,
        )
        print("Stage 3 out dir:", out)
    elif stage == "cache_and_train":
        cdir = modal_stage2_cache.remote(
            teacher=teacher,
            batch_size=cache_batch_size,
            max_train_blocks=max_train_blocks,
        )
        out = modal_stage3_train.remote(
            cache_dir_str=cdir,
            route_name=route_name,
            num_layers=num_layers,
            steps=steps,
            batch_size=batch_size,
        )
        print("Cache + Train complete:", out)
