#!/usr/bin/env python3
"""Chime v0.26 Pinyin Scale-Up & Ultra-Fast 4-Layer Judge (#3, #4):
  - #3: Scale contrastive beam mining to ~20K+ hard minimal-pair groups (existing 8,040 real
        Route-A beams + ~12,000 decontaminated `Qwen3-14B-Base`-scored homophone / de-di-de /
        standalone-sentence / code-switch hard contrast groups), then run regularized low-LR
        strong-KL DPO + 4-bit STE QAT (`Tier-1 v20`, best Q4 checkpoint) + 50/50 Model Soup
        with `SOUP-50` -> push BOTH to HF (`tier1/v20_scale20k_fp16/`, `tier1/v20_soup50_fp16/`).
  - #4: Distill an ultra-fast 4-Layer Bidirectional Listwise Judge (`~45 MB` 4-bit, `< 2.5 ms`,
        layers `[0, 3, 7, 11]`) from dual teachers (`Qwen3-14B-Base` + frozen `8L Bidir-Judge v3`
        91.00%!) with Group-64 4-bit STE QAT -> push to HF (`tier2/bidir_judge_4l_fast_fp16/`).

Follows all 5 `ml-training` quality gates (`--strict` 0 errors/warnings + CPU `--smoke-test` +
best-Q4 validation checkpointing + immediate HF push).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_v15_cached import CompactTokenizer, Qwen3Student, build_rope_cache  # noqa: E402
from train_bidir_judge_v3 import (  # noqa: E402
    BidirListwiseJudge,
    apply_qat_forward_patch,
    encode_real_beam_item,
    patch_bidir_layer_for_qat,
    score_sequences_14b,
)
from train_tier1_beam_dpo import seq_candidate_logprobs  # noqa: E402
from train_tier1_bi12l import QatTier1Student  # noqa: E402

HF_REPO = "mlpupil/chime-models"

# Common Mandarin minimal-pair homophone / particle / typo confusions for hard contrast mining
CONFUSION_SWAPS: List[Tuple[str, str]] = [
    ("的", "地"), ("的", "得"), ("地", "得"), ("在", "再"), ("做", "作"), ("他", "她"), ("他", "它"),
    ("那", "哪"), ("以", "已"), ("需", "须"), ("像", "象"), ("即", "既"), ("度", "渡"), ("记", "纪"),
    ("声", "生"), ("事", "世"), ("期", "其"), ("原", "源"), ("制", "治"), ("型", "形"), ("具", "俱"),
    ("长", "常"), ("进", "近"), ("应", "因"), ("分", "份"), ("合", "和"), ("至", "致"), ("克", "刻"),
    ("部署", "部属"), ("必须", "必需"), ("反应", "反映"), ("权利", "权力"), ("截至", "截止"),
    ("原型", "原形"), ("制定", "制订"), ("考察", "考查"), ("启用", "起用"), ("实事", "时事"),
]


def hf_push(local_path: pathlib.Path, repo_path: str) -> None:
    if not local_path.is_file():
        return
    try:
        from huggingface_hub import HfApi

        HfApi().upload_file(path_or_fileobj=str(local_path), path_in_repo=repo_path, repo_id=HF_REPO, repo_type="model")
        print(f"[HF Push] {local_path.name} -> {HF_REPO}:{repo_path}", flush=True)
    except Exception as exc:
        print(f"[HF Push WARN] {repo_path}: {exc}", flush=True)


def make_hard_distractors(sentence: str, rng: random.Random) -> List[str]:
    """Generates up to 3 plausible minimal-pair homophone/particle distractors for a Chinese sentence."""
    hits = []
    for a, b in CONFUSION_SWAPS:
        if a in sentence:
            cand = sentence.replace(a, b, 1)
            if cand != sentence and cand not in hits:
                hits.append(cand)
        if b in sentence:
            cand = sentence.replace(b, a, 1)
            if cand != sentence and cand not in hits:
                hits.append(cand)
    rng.shuffle(hits)
    return hits[:3]


def soup_safetensors(path_a: pathlib.Path, path_b: pathlib.Path, out_path: pathlib.Path, alpha: float = 0.5) -> None:
    sd_a = load_file(str(path_a))
    sd_b = load_file(str(path_b))
    assert set(sd_a.keys()) == set(sd_b.keys()), "Model Soup key mismatch!"
    merged = {
        k: (alpha * sd_a[k].float() + (1.0 - alpha) * sd_b[k].float()).to(torch.float16).contiguous()
        for k in sd_a
    }
    save_file(merged, str(out_path))


def run_local_smoke_test() -> None:
    """Gate-3 CPU smoke test exercising distractor mining, dual-teacher KL loss & Model Soup."""
    import tempfile

    rng = random.Random(7)
    ds = make_hard_distractors("我们在部署这个必须按时交付的权利系统", rng)
    assert len(ds) >= 2 and all(d != "我们在部署这个必须按时交付的权利系统" for d in ds)
    t14 = torch.tensor([[1.0, -0.5, -1.2]])
    t8l = torch.tensor([[0.8, -0.4, -1.0]])
    s4l = torch.tensor([[0.1, 0.2, -0.3]], requires_grad=True)
    p_ens = 0.5 * F.softmax(t14 / 1.5, dim=-1) + 0.5 * F.softmax(t8l / 1.5, dim=-1)
    loss = -(p_ens * F.log_softmax(s4l / 1.5, dim=-1)).sum(-1).mean()
    loss.backward()
    assert s4l.grad is not None and torch.isfinite(loss).item()
    with tempfile.TemporaryDirectory() as td:
        pa, pb, po = pathlib.Path(td) / "a.safetensors", pathlib.Path(td) / "b.safetensors", pathlib.Path(td) / "o.safetensors"
        save_file({"w": torch.ones(4, 4, dtype=torch.float16)}, str(pa))
        save_file({"w": torch.full((4, 4), 3.0, dtype=torch.float16)}, str(pb))
        soup_safetensors(pa, pb, po, alpha=0.5)
        assert torch.allclose(load_file(str(po))["w"].float(), torch.full((4, 4), 2.0))
    print(f"[V26_PINYIN_SCALE_SMOKE_OK] distractors={len(ds)} loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-dir", type=pathlib.Path, default=None)
    ap.add_argument("--judge8l-dir", type=pathlib.Path, default=None)
    ap.add_argument("--real-beams-14b", type=pathlib.Path, default=None)
    ap.add_argument("--blocks-pt", type=pathlib.Path, default=None)
    ap.add_argument("--work-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--synth-groups", type=int, default=10000)
    ap.add_argument("--dpo-steps", type=int, default=1200)
    ap.add_argument("--judge4l-steps", type=int, default=3000)
    ap.add_argument("--skip-dpo", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    assert args.tier1_dir and args.judge8l_dir and args.real_beams_14b and args.blocks_pt and args.work_dir and args.out_dir
    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((args.tier1_dir / "config.json").read_text("utf-8"))
    vocab_raw = json.loads((args.tier1_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab_raw)
    id_to_piece = vocab_raw if isinstance(vocab_raw, list) else [k for k, _ in sorted(vocab_raw.items(), key=lambda kv: kv[1])]
    raw_st = load_file(str(args.tier1_dir / "student_fp16.safetensors"))
    n_layers = int(cfg["num_hidden_layers"])
    c_init = float(cfg.get("snlm_log_z", 12.52))
    head_dim = int(cfg["head_dim"])
    rope_theta = float(cfg["rope_theta"]) if "rope_theta" in cfg else 1_000_000.0
    cos, sin = build_rope_cache(280, head_dim, rope_theta, device)

    blocks = torch.load(args.blocks_pt, weights_only=True)
    val_blocks, train_blocks = blocks[:400], blocks[400:]
    real_groups = json.loads(args.real_beams_14b.read_text("utf-8"))

    # =========================================================================
    # STEP 0: Mine & Cache +10K Decontaminated Hard Contrast Beams via Qwen3-14B
    # =========================================================================
    synth_cache = args.work_dir / "synth_beams_10k_14b.json"
    if synth_cache.is_file():
        synth_groups = json.loads(synth_cache.read_text("utf-8"))
        try:
            from pypinyin import Style, lazy_pinyin  # type: ignore[import-not-found]
        except Exception:
            lazy_pinyin = None  # type: ignore[assignment]
            Style = None  # type: ignore[assignment]
        for g in synth_groups:
            if not g.get("keys"):
                gold_txt = g["cands"][int(g["gold_idx"])]
                if lazy_pinyin is not None and Style is not None:
                    g["keys"] = "".join(lazy_pinyin(gold_txt, style=Style.NORMAL))[:48]
                else:
                    g["keys"] = ""
        print(f"[v0.26 Scale] Loaded {len(synth_groups)} cached 14B-scored synthetic contrast groups", flush=True)
    else:
        print(f"[v0.26 Scale] Mining {args.synth_groups} decontaminated hard minimal-pair groups...", flush=True)
        rng_m = random.Random(20261241)
        raw_cands: List[Tuple[str, List[str]]] = []
        for bi in range(len(train_blocks)):
            ids = train_blocks[bi].tolist()
            txt = "".join(id_to_piece[i] for i in ids if 2 <= i < len(id_to_piece))
            # Split into natural clauses/sentences
            for seg in txt.replace("？", "。").replace("！", "。").split("。"):
                seg = seg.strip()
                if not (6 <= len(seg) <= 28):
                    continue
                ds = make_hard_distractors(seg, rng_m)
                if len(ds) >= 2:
                    ctx = "" if rng_m.random() < 0.5 else seg[: max(0, len(seg) // 3)]
                    body = seg[len(ctx) :]
                    if len(body) >= 4:
                        body_ds = make_hard_distractors(body, rng_m)
                        if len(body_ds) >= 2:
                            raw_cands.append((ctx, [body] + body_ds))
                if len(raw_cands) >= args.synth_groups:
                    break
            if len(raw_cands) >= args.synth_groups:
                break
        print(f"[v0.26 Scale] Mined {len(raw_cands)} minimal-pair groups; scoring with Tier-1 SOUP-50 + Qwen3-14B-Base...", flush=True)
        # Score with SOUP-50 first
        emb = raw_st["model.embed_tokens.weight"].float().contiguous()
        t1_mod = Qwen3Student(raw_st, emb, list(range(n_layers)), cfg, None).to(device).eval()
        del emb

        def t1_fwd(inp: torch.Tensor) -> torch.Tensor:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return F.linear(t1_mod(inp, cos, sin), t1_mod.embed_weight.to(torch.bfloat16))

        t1_all: List[List[float]] = []
        for st in range(0, len(raw_cands), 64):
            sub = raw_cands[st : st + 64]
            seqs, cls, counts = [], [], []
            for ctx, cands in sub:
                c_ids = [0] + c_tok.encode(ctx[-32:]) if ctx else [0]
                counts.append(len(cands))
                for c in cands:
                    seqs.append((c_ids + c_tok.encode(c))[:240])
                    cls.append(len(c_ids))
            sc, _ = seq_candidate_logprobs(t1_fwd, seqs, cls, 0, device)
            sc_l = sc.cpu().tolist()
            off = 0
            for k in counts:
                t1_all.append(sc_l[off : off + k])
                off += k
        del t1_mod
        gc.collect()
        torch.cuda.empty_cache()

        # Score with frozen Qwen3-14B-Base
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B-Base")
        teacher = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-14B-Base", dtype=torch.bfloat16, device_map="auto").eval()
        t_head = teacher.lm_head.weight.detach()
        flat_items = [(ctx, c) for ctx, cands in raw_cands for c in cands]
        flat_14b = score_sequences_14b(teacher, t_tok, t_head, flat_items, device, batch_size=64)
        del teacher, t_head, t_tok
        gc.collect()
        torch.cuda.empty_cache()

        synth_groups = []
        off = 0
        for (ctx, cands), t1s in zip(raw_cands, t1_all):
            k = len(cands)
            t14s = flat_14b[off : off + k]
            off += k
            # Sort candidates by Tier-1 score descending (exact Route-A ranking format!)
            order = sorted(range(k), key=lambda j: t1s[j], reverse=True)
            gold_idx = order.index(0)
            synth_groups.append(
                {
                    "ctx": ctx,
                    "keys": "",
                    "category": "standalone_sentence" if not ctx else "contextual_sentence",
                    "cands": [cands[j] for j in order],
                    "t1_scores": [round(float(t1s[j]), 4) for j in order],
                    "t14b_lm": [round(float(t14s[j]), 4) for j in order],
                    "teacher_fused": [round(float(t14s[j]), 4) for j in order],
                    "gold_idx": gold_idx,
                }
            )
        synth_cache.write_text(json.dumps(synth_groups, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[v0.26 Scale] Cached {len(synth_groups)} 14B-scored synthetic groups -> {synth_cache}", flush=True)

    rng_sp = random.Random(2026)
    real_shuf = list(real_groups)
    rng_sp.shuffle(real_shuf)
    val_real_g, tr_real_g = real_shuf[:800], real_shuf[800:]

    # =========================================================================
    # JOB #3: Tier-1 v20 Scale-Up DPO + QAT (best Q4 ckpt) + 50/50 Model Soup
    # =========================================================================
    if not args.skip_dpo:
        print(f"\n=== [v0.26 Pinyin #3] Tier-1 v20 Scale-20K DPO + QAT ({args.dpo_steps} steps) ===", flush=True)
        _run_v20_dpo_and_soup(
            args, cfg, c_tok, raw_st, n_layers, c_init, cos, sin, train_blocks, tr_real_g, val_real_g, synth_groups, device
        )
    else:
        print("\n=== [v0.26 Pinyin #3] Skipping Tier-1 v20 DPO (--skip-dpo; already pushed to HF) ===", flush=True)

    def mine_pairs(g_list: List[Dict], weight: float) -> List[Tuple[List[int], List[int], int, float, float]]:
        out = []
        for g in g_list:
            cands = g["cands"]
            gi = int(g["gold_idx"])
            if not (0 <= gi < len(cands)) or len(cands) < 2:
                continue
            t1 = g["t1_scores"]
            t14 = g.get("teacher_fused") or g["t14b_lm"]
            neg_i = max((j for j in range(len(cands)) if j != gi), key=lambda j: t1[j])
            if (t14[gi] - t14[neg_i]) >= 0.30 and (t1[gi] - t1[neg_i]) < 5.5:
                c_ids = [0] + c_tok.encode(g["ctx"][-32:]) if g.get("ctx") else [0]
                yw = (c_ids + c_tok.encode(cands[gi]))[:240]
                yl = (c_ids + c_tok.encode(cands[neg_i]))[:240]
                if len(yw) > len(c_ids) and len(yl) > len(c_ids):
                    out.append((yw, yl, len(c_ids), 0.0, weight))
        return out

    val_p = mine_pairs(val_real_g, 1.0)
    tr_p = mine_pairs(tr_real_g, 1.8) + mine_pairs(synth_groups, 1.0)
    print(f"[Tier-1 v20 Gate] train_pairs={len(tr_p)} val_real_pairs={len(val_p)}", flush=True)
    assert len(tr_p) >= 2000 and len(val_p) >= 100

    emb = raw_st["model.embed_tokens.weight"].float().contiguous()
    policy = QatTier1Student(raw_st, list(range(n_layers)), cfg, qat_bits=4).to(device)
    ref_model = Qwen3Student(raw_st, emb, list(range(n_layers)), cfg, None).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    del emb

    def ref_fwd(inp: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return F.linear(ref_model(inp, cos, sin), ref_model.embed_weight.to(torch.bfloat16))

    with torch.no_grad():
        for lst in (val_p, tr_p):
            for st in range(0, len(lst), 64):
                sub = lst[st : st + 64]
                seqs, cls = [], []
                for yw, yl, cl, _, _ in sub:
                    seqs.extend([yw, yl])
                    cls.extend([cl, cl])
                rsc, _ = seq_candidate_logprobs(ref_fwd, seqs, cls, 0, device)
                rsc = rsc.view(len(sub), 2).cpu()
                for bi in range(len(sub)):
                    yw, yl, cl, _, w = lst[st + bi]
                    lst[st + bi] = (yw, yl, cl, float((rsc[bi, 0] - rsc[bi, 1]).item()), w)

    def pol_fwd(inp: torch.Tensor, qat_on: bool) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = policy(inp, cos, sin, qat=qat_on)
            return F.linear(h, policy.embed_weight.to(h.dtype))

    @torch.no_grad()
    def eval_v20() -> float:
        policy.eval()
        wins = 0
        for st in range(0, len(val_p), 64):
            sub = val_p[st : st + 64]
            seqs, cls = [], []
            for yw, yl, cl, _, _ in sub:
                seqs.extend([yw, yl])
                cls.extend([cl, cl])
            sc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, True), seqs, cls, 0, device)
            sc = sc.view(len(sub), 2)
            wins += int((sc[:, 0] > sc[:, 1]).sum().item())
        policy.train()
        return 100.0 * wins / max(1, len(val_p))

    v20_dir = args.out_dir / "tier1_v20"
    v20_dir.mkdir(parents=True, exist_ok=True)
    b_acc = eval_v20()
    best_acc = -1.0
    best_step = 0
    print(f"[Tier-1 v20 Baseline Q4] val_real_pair={b_acc:.2f}%", flush=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=7.0e-6, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    qat_start = int(args.dpo_steps * 0.50)
    rng_t = random.Random(20261242)
    t1 = time.perf_counter()
    policy.train()
    for step in range(1, args.dpo_steps + 1):
        in_qat = step >= qat_start
        prog = (step - 1) / max(1, args.dpo_steps - 1)
        opt.param_groups[0]["lr"] = 7.0e-6 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.zero_grad(set_to_none=True)
        sub = [rng_t.choice(tr_p) for _ in range(32)]
        seqs, cls, rds, ws = [], [], [], []
        for yw, yl, cl, rd, w in sub:
            seqs.extend([yw, yl])
            cls.extend([cl, cl])
            rds.append(rd)
            ws.append(w)
        psc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, in_qat), seqs, cls, 0, device)
        psc = psc.view(len(sub), 2)
        wt = torch.tensor(ws, dtype=torch.float32, device=device)
        l_dpo = (-F.logsigmoid(0.10 * ((psc[:, 0] - psc[:, 1]) - torch.tensor(rds, device=device))) * wt).mean()
        xb = train_blocks[torch.randint(0, len(train_blocks), (16,))].to(device)
        p_lg = pol_fwd(xb[:, :-1], in_qat).float()
        with torch.no_grad():
            r_lg = ref_fwd(xb[:, :-1]).float()
            r_p, r_lsm = F.softmax(r_lg, dim=-1), F.log_softmax(r_lg, dim=-1)
        p_lz = torch.logsumexp(p_lg, dim=-1)
        l_kl = (r_p * (r_lsm - (p_lg - p_lz.unsqueeze(-1)))).sum(dim=-1).mean()
        l_snlm = ((p_lz - c_init) ** 2).mean()
        (l_dpo + 1.25 * l_kl + 1.50 * l_snlm).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 150 == 0 or step == args.dpo_steps:
            va = eval_v20()
            print(f"[Tier1-v20 {step:4d}/{args.dpo_steps}] {'QAT' if in_qat else 'BF16'} Q4 val_real={va:.2f}% ({time.perf_counter()-t1:.0f}s)", flush=True)
            if in_qat and va > best_acc:
                best_acc = va
                best_step = step
                policy.export_safetensors(v20_dir / "student_fp16.safetensors")

    if not (v20_dir / "student_fp16.safetensors").is_file():
        policy.export_safetensors(v20_dir / "student_fp16.safetensors")
    cfg_v20 = dict(cfg)
    cfg_v20["v20_scale_meta"] = {"best_step": best_step, "val_real_pair_q4": round(best_acc, 2), "baseline_q4": round(b_acc, 2)}
    (v20_dir / "config.json").write_text(json.dumps(cfg_v20, indent=2) + "\n", encoding="utf-8")
    (v20_dir / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")
    for fn in ("student_fp16.safetensors", "config.json", "vocab.json"):
        hf_push(v20_dir / fn, f"tier1/v20_scale20k_fp16/{fn}")

    # 50/50 Model Soup (`SOUP-50` + `Tier-1 v20`)
    soup_dir = args.out_dir / "tier1_v20_soup50"
    soup_dir.mkdir(parents=True, exist_ok=True)
    soup_safetensors(args.tier1_dir / "student_fp16.safetensors", v20_dir / "student_fp16.safetensors", soup_dir / "student_fp16.safetensors", alpha=0.5)
    (soup_dir / "config.json").write_text(json.dumps(cfg_v20, indent=2) + "\n", encoding="utf-8")
    (soup_dir / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")
    for fn in ("student_fp16.safetensors", "config.json", "vocab.json"):
        hf_push(soup_dir / fn, f"tier1/v20_soup50_fp16/{fn}")
    del policy, ref_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # JOB #4: Ultra-Fast 4-Layer Bidir-Judge (~45 MB, < 2.5 ms) Dual-Teacher KD
    # =========================================================================
    print(f"\n=== [v0.26 Pinyin #4] 4-Layer Ultra-Fast Bidir-Judge Dual-Teacher KD ({args.judge4l_steps} steps) ===", flush=True)
    j8_sd = load_file(str(args.judge8l_dir / "judge_fp16.safetensors"))
    j8_teacher = BidirListwiseJudge(j8_sd, list(range(8)), cfg).to(device).eval()
    with torch.no_grad():
        j8_teacher.score_head[0].weight.copy_(j8_sd["score_head.0.weight"].float())
        j8_teacher.score_head[0].bias.copy_(j8_sd["score_head.0.bias"].float())
        j8_teacher.score_head[2].weight.copy_(j8_sd["score_head.2.weight"].float())
        j8_teacher.score_head[2].bias.copy_(j8_sd["score_head.2.bias"].float())
    for p in j8_teacher.parameters():
        p.requires_grad_(False)
    del j8_sd

    sel4 = [0, 3, 7, 11]
    j4 = BidirListwiseJudge(raw_st, sel4, cfg).to(device)
    torch.nn.init.normal_(j4.score_head[2].weight, mean=0.0, std=0.01)
    torch.nn.init.zeros_(j4.score_head[2].bias)
    patch_bidir_layer_for_qat(j4)
    del raw_st
    gc.collect()

    rng_j = random.Random(2026)
    tr_miss = [g for g in tr_real_g if g["gold_idx"] != 0]
    tr_hard = [g for g in tr_real_g if g["gold_idx"] == 0 and (g["t1_scores"][0] - g["t1_scores"][1]) < 3.5]
    tr_easy = [g for g in tr_real_g if g["gold_idx"] == 0 and (g["t1_scores"][0] - g["t1_scores"][1]) >= 3.5]
    syn_miss = [g for g in synth_groups if g["gold_idx"] != 0]
    j_pool = tr_miss * 5 + tr_hard * 2 + tr_easy + syn_miss * 2 + synth_groups[:4000]
    val_enc = [encode_real_beam_item(c_tok, g, rng_j, shuffle_cands=False) for g in val_real_g]

    def collate(b_enc):
        bs = len(b_enc)
        mt = max(len(x[0]) for x in b_enc)
        inp = torch.zeros((bs, mt), dtype=torch.long, device=device)
        pm = torch.zeros((bs, mt), dtype=torch.bool, device=device)
        mp = torch.zeros((bs, 5), dtype=torch.long, device=device)
        t1r = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        tfr = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        cm = torch.zeros((bs, 5), dtype=torch.bool, device=device)
        gs = torch.zeros(bs, dtype=torch.long, device=device)
        for bi, (ids, markers, t1v, tfv, gslot, k) in enumerate(b_enc):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            pm[bi, : len(ids)] = True
            for ci in range(k):
                mp[bi, ci], t1r[bi, ci], tfr[bi, ci], cm[bi, ci] = markers[ci], t1v[ci], tfv[ci], True
            gs[bi] = gslot
        return inp, mp, pm, t1r, tfr, cm, gs

    @torch.no_grad()
    def eval_j4() -> Tuple[float, float, int, int]:
        j4.eval()
        apply_qat_forward_patch(j4, True)
        ds: List[List[float]] = []
        for i in range(0, len(val_enc), 64):
            inp, mp, pm, _, _, cm, _ = collate(val_enc[i : i + 64])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d = j4(inp, mp, pm, cos, sin).float()
            ds.extend(d.masked_fill(~cm, -1e4).cpu().tolist())
        t1_ok = g_ok = resc = regr = 0
        for g, row in zip(val_real_g, ds):
            k = len(g["cands"])
            ok1 = g["gold_idx"] == 0
            t1_ok += int(ok1)
            mx = max(g["t1_scores"])
            fused = [max(-12.0, min(0.0, s - mx)) + row[j] for j, s in enumerate(g["t1_scores"])]
            pred = max(range(k), key=lambda j: fused[j]) if (g["t1_scores"][0] - g["t1_scores"][1]) < 3.5 else 0
            ok2 = pred == g["gold_idx"]
            g_ok += int(ok2)
            resc += int(ok2 and not ok1)
            regr += int(ok1 and not ok2)
        j4.train()
        return 100.0 * g_ok / len(val_real_g), 100.0 * (g_ok - t1_ok) / len(val_real_g), resc, regr

    opt_j = torch.optim.AdamW(j4.parameters(), lr=6.5e-5, weight_decay=0.02, betas=(0.9, 0.95), fused=True)
    qat_s = int(args.judge4l_steps * 0.60)
    best_net = -999.0
    j4_out = args.out_dir / "judge_4l_fast"
    j4_out.mkdir(parents=True, exist_ok=True)
    t4 = time.perf_counter()
    j4.train()
    for step in range(1, args.judge4l_steps + 1):
        in_qat = step >= qat_s
        apply_qat_forward_patch(j4, in_qat)
        prog = (step - 1) / max(1, args.judge4l_steps - 1)
        opt_j.param_groups[0]["lr"] = 6.5e-5 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        b_enc = [encode_real_beam_item(c_tok, rng_j.choice(j_pool), rng_j, shuffle_cands=(rng_j.random() < 0.5)) for _ in range(32)]
        inp, mp, pm, t1r, tfr, cm, gs = collate(b_enc)
        opt_j.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rd = j4(inp, mp, pm, cos, sin).float()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t8_rd = j8_teacher(inp, mp, pm, cos, sin).float()
        vf = cm.float()
        md = (rd * vf).sum(-1, keepdim=True) / vf.sum(-1, keepdim=True).clamp(min=1.0)
        d = (rd - md).masked_fill(~cm, 0.0)
        fl = (t1r + d).masked_fill(~cm, -1e4)

        t8_md = (t8_rd * vf).sum(-1, keepdim=True) / vf.sum(-1, keepdim=True).clamp(min=1.0)
        t8_fl = (t1r + (t8_rd - t8_md).masked_fill(~cm, 0.0)).masked_fill(~cm, -1e4)

        l_ce = F.cross_entropy(fl, gs)
        # Dual-Teacher Ensemble Distribution: 50% Qwen3-14B + 50% Frozen 8L Bidir-Judge v3 (91.00%)
        p_14b = F.softmax(tfr.masked_fill(~cm, -1e4) / 1.5, dim=-1)
        p_8l = F.softmax(t8_fl / 1.5, dim=-1)
        p_dual = 0.5 * p_14b + 0.5 * p_8l
        l_kl = -(p_dual * F.log_softmax(fl / 1.5, dim=-1).masked_fill(~cm, 0.0)).sum(-1).mean() * 2.25
        l_reg = 0.02 * ((d ** 2) * vf).sum(-1).mean()
        (0.45 * l_ce + 0.55 * l_kl + l_reg).backward()
        torch.nn.utils.clip_grad_norm_(j4.parameters(), 1.0)
        opt_j.step()
        if step % 500 == 0 or step == args.judge4l_steps:
            g4, net4, r4, reg4 = eval_j4()
            print(f"[Judge4L {step:4d}/{args.judge4l_steps}] {'QAT' if in_qat else 'BF16'} Q4 gated={g4:.2f}% (+{r4}/-{reg4}, net={net4:+.2f}%) ({time.perf_counter()-t4:.0f}s)", flush=True)
            if net4 > best_net:
                best_net = net4
                j4.export_safetensors(j4_out / "judge_fp16.safetensors")
                oc = dict(cfg)
                oc["num_hidden_layers"] = len(sel4)
                oc["model_type"] = "qwen3_bidir_judge"
                oc["residual_delta"] = True
                oc["bidir_judge_4l_meta"] = {"step": step, "qat": in_qat, "val_gated_q4": round(g4, 2), "val_net_gain_q4": round(net4, 2), "rescued": r4, "regressed": reg4}
                (j4_out / "config.json").write_text(json.dumps(oc, indent=2) + "\n", encoding="utf-8")
                (j4_out / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")

    for fn in ("judge_fp16.safetensors", "config.json", "vocab.json"):
        hf_push(j4_out / fn, f"tier2/bidir_judge_4l_fast_fp16/{fn}")
    print(f"V26_PINYIN_SCALE_ALL_DONE v20_best_q4={best_acc:.2f}% judge4l_best_net={best_net:+.2f}% elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
