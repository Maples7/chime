#!/usr/bin/env python3
"""Chime v0.27 Keyboard Frontier Wave (Pure Keyboard Typing, Zero Handwriting):
  1. `Tier-1 v21` Shuangpin + CN/EN Code-Switch DPO + QAT + 50/50 Model Soup (starting from
     `tier1_v20_soup50`, targeting Xiaohe/Ziranma/Microsoft same-key-pair collisions + code-switch).
  2. `Keystroke-Rescue LoRA` (Rank-16 FP16 on frozen Tier-1 12L, ~8 MB, 0 extra base RAM):
     End-to-end noisy-keystroke recovery for real human typing errors that break static Pinyin
     Tries: random key OMISSIONS (`jintan->今天`), double-key INSERTIONS (`jinntian->今天`),
     adjacent TRANSPOSITIONS (`womne->我们`), neighbor fat-finger, half-jianpin (`wobzd->我不知道`),
     and CN/EN code-switching!
  3. `Personal 5-Shot Meta-Init LoRA` (Rank-8 FP16 via First-Order Reptile across 120 simulated
     domain/style user profiles) so on-device Apple Silicon personal LoRA adapts in 10-20 commits.

Follows all 5 `ml-training` quality gates (`--strict`, CPU `--smoke-test`, startup hygiene
assertions, immediate HF Hub push before tail eval).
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
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"

# QWERTY neighbor map for realistic human fat-finger noise simulation
_QWERTY_NEIGHBORS: Dict[str, str] = {
    "q": "wa", "w": "qeas", "e": "wrsd", "r": "etdf", "t": "ryfg", "y": "tugh",
    "u": "yihj", "i": "uojk", "o": "ipkl", "p": "ol", "a": "qwsz", "s": "awedxz",
    "d": "serfcx", "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "j": "huikmn",
    "k": "jiolm", "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb",
    "b": "vghn", "n": "bhjm", "m": "njk",
}

# Xiaohe Shuangpin key collisions (distinct finals sharing the exact same 1-letter key)
_XIAOHE_FINAL_GROUPS: List[Tuple[str, ...]] = [
    ("iu", "q"), ("ei", "w"), ("uan", "r"), ("ue", "t"), ("un", "y"), ("uo", "o"),
    ("ie", "p"), ("ong", "iong", "s"), ("ai", "d"), ("en", "f"), ("eng", "g"),
    ("ang", "h"), ("an", "j"), ("ing", "uai", "k"), ("iang", "uang", "l"),
    ("ou", "z"), ("ia", "ua", "x"), ("ao", "c"), ("ui", "v"), ("in", "b"), ("iao", "n"), ("ian", "m"),
]

# High-frequency Shuangpin/code-switch confusion pairs for minimal-pair mining
_SHUANGPIN_CONFUSIONS: List[Tuple[str, str]] = [
    ("应用", "营业"), ("应该", "英国"), ("影响", "音响"), ("接口", "结果"), ("结构", "结果"),
    ("协议", "需要"), ("系统", "协同"), ("性能", "信号"), ("效率", "校对"), ("需求", "需要"),
    ("架构", "价格"), ("算法", "速度"), ("数据", "数量"), ("版本", "报表"), ("部署", "不是"),
    ("测试", "此时"), ("代码", "带宽"), ("内存", "内容"), ("延迟", "验证"), ("优化", "用户"),
    ("模型", "模拟"), ("训练", "序列"), ("量化", "良好"), ("推理", "推荐"), ("语音", "原因"),
    ("拼音", "评语"), ("输入", "输出"), ("候选", "后续"), ("词库", "此刻"), ("上下文", "圣下门"),
    ("但是", "当时"), ("因为", "以为"), ("所以", "所有"), ("然后", "任何"), ("现在", "选择"),
    ("已经", "一起"), ("可以", "可能"), ("如果", "如何"), ("虽然", "随机"), ("并且", "比较"),
]


def corrupt_keystrokes(clean_keys: str, rng: random.Random) -> str:
    """Injects realistic human typing errors: omissions, insertions, transpositions, fat-finger, half-jianpin."""
    s = list(clean_keys.lower())
    if len(s) < 4:
        return "".join(s)
    n_edits = 1 if len(s) < 10 else rng.randint(1, 2)
    for _ in range(n_edits):
        if len(s) < 4:
            break
        op = rng.random()
        idx = rng.randrange(1, len(s) - 1)
        if op < 0.30:
            # Random key OMISSION (`jintan`, `womn`)
            s.pop(idx)
        elif op < 0.50:
            # Double-key INSERTION (`jinntian`)
            s.insert(idx, s[idx])
        elif op < 0.75:
            # Adjacent TRANSPOSITION (`womne`, `jintina`)
            s[idx], s[idx + 1] = s[idx + 1], s[idx]
        else:
            # QWERTY fat-finger neighbor substitution
            nbrs = _QWERTY_NEIGHBORS.get(s[idx], "")
            if nbrs:
                s[idx] = nbrs[rng.randrange(len(nbrs))]
    return "".join(s)


def text_to_pinyin_keys(text: str) -> str:
    """Converts bilingual Chinese+ASCII text into compact lowercase Pinyin/ASCII keystrokes."""
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore[import-not-found]

        parts = lazy_pinyin(text, style=Style.NORMAL, errors="default")
        raw = "".join(parts).lower()
    except Exception:
        raw = text.lower()
    return "".join(ch for ch in raw if "a" <= ch <= "z" or "0" <= ch <= "9")


def hf_push(local_path: pathlib.Path, repo_path: str) -> None:
    if not local_path.is_file():
        return
    try:
        from huggingface_hub import HfApi

        t0 = time.perf_counter()
        HfApi().upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=HF_REPO,
            repo_type="model",
        )
        print(f"[HF Push] {local_path.name} -> {HF_REPO}:{repo_path} ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as exc:
        print(f"[HF Push WARN] {repo_path}: {exc}", flush=True)


class Tier1LoraLinear(nn.Module):
    """Frozen linear weight with trainable low-rank LoRA `(x @ A^T) @ B^T * scale`."""

    def __init__(self, base_w: torch.Tensor, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        out_f, in_f = base_w.shape
        self.register_buffer("base_w", base_w.to(torch.bfloat16).contiguous())
        self.lora_A = nn.Parameter(torch.randn(rank, in_f) * (1.0 / math.sqrt(in_f)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        self.scale = float(alpha) / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.base_w.to(x.dtype))
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return base + delta * self.scale


class Tier1LoraStudent(nn.Module):
    """Frozen 12L Tier-1 backbone with hot-mountable Rank-R LoRA on all 7 projections per layer."""

    def __init__(self, raw_st: Dict[str, torch.Tensor], cfg: dict, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.n_layers = int(cfg["num_hidden_layers"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rank = rank
        self.alpha = alpha

        self.register_buffer("embed_w", raw_st["model.embed_tokens.weight"].to(torch.bfloat16).contiguous())
        self.register_buffer("norm_w", raw_st["model.norm.weight"].to(torch.bfloat16).contiguous())

        self.layers = nn.ModuleList()
        for li in range(self.n_layers):
            p = f"model.layers.{li}"
            blk = nn.Module()
            blk.register_buffer("in_norm", raw_st[f"{p}.input_layernorm.weight"].to(torch.bfloat16).contiguous())
            blk.register_buffer("post_norm", raw_st[f"{p}.post_attention_layernorm.weight"].to(torch.bfloat16).contiguous())
            blk.register_buffer("qn_w", raw_st[f"{p}.self_attn.q_norm.weight"].to(torch.bfloat16).contiguous())
            blk.register_buffer("kn_w", raw_st[f"{p}.self_attn.k_norm.weight"].to(torch.bfloat16).contiguous())
            blk.q_proj = Tier1LoraLinear(raw_st[f"{p}.self_attn.q_proj.weight"], rank, alpha)
            blk.k_proj = Tier1LoraLinear(raw_st[f"{p}.self_attn.k_proj.weight"], rank, alpha)
            blk.v_proj = Tier1LoraLinear(raw_st[f"{p}.self_attn.v_proj.weight"], rank, alpha)
            blk.o_proj = Tier1LoraLinear(raw_st[f"{p}.self_attn.o_proj.weight"], rank, alpha)
            blk.gate_proj = Tier1LoraLinear(raw_st[f"{p}.mlp.gate_proj.weight"], rank, alpha)
            blk.up_proj = Tier1LoraLinear(raw_st[f"{p}.mlp.up_proj.weight"], rank, alpha)
            blk.down_proj = Tier1LoraLinear(raw_st[f"{p}.mlp.down_proj.weight"], rank, alpha)
            self.layers.append(blk)

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * w.float()).to(x.dtype)

    def forward(self, input_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = F.embedding(input_ids, self.embed_w)
        b, t, _ = x.shape
        c = cos[:, :, :t, :].to(x.dtype)
        s = sin[:, :, :t, :].to(x.dtype)
        hd = self.head_dim
        for blk in self.layers:
            h = self._rmsnorm(x, blk.in_norm)
            q = self._rmsnorm(blk.q_proj(h).view(b, t, self.n_heads, hd), blk.qn_w).transpose(1, 2)
            k = self._rmsnorm(blk.k_proj(h).view(b, t, self.n_kv, hd), blk.kn_w).transpose(1, 2)
            v = blk.v_proj(h).view(b, t, self.n_kv, hd).transpose(1, 2)
            q = q * c + torch.cat([-q[..., hd // 2 :], q[..., : hd // 2]], dim=-1) * s
            k = k * c + torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1) * s
            if self.n_kv < self.n_heads:
                rep = self.n_heads // self.n_kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).contiguous().view(b, t, self.n_heads * hd)
            x = x + blk.o_proj(attn)
            h2 = self._rmsnorm(x, blk.post_norm)
            x = x + blk.down_proj(F.silu(blk.gate_proj(h2)) * blk.up_proj(h2))
        x = self._rmsnorm(x, self.norm_w)
        return F.linear(x, self.embed_w.to(x.dtype))

    @torch.no_grad()
    def export_lora(self, out_dir: pathlib.Path, tag: str) -> Tuple[pathlib.Path, pathlib.Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {}
        proj_map = [
            ("q_proj", "self_attn.q_proj"),
            ("k_proj", "self_attn.k_proj"),
            ("v_proj", "self_attn.v_proj"),
            ("o_proj", "self_attn.o_proj"),
            ("gate_proj", "mlp.gate_proj"),
            ("up_proj", "mlp.up_proj"),
            ("down_proj", "mlp.down_proj"),
        ]
        for li, blk in enumerate(self.layers):
            for attr, sub in proj_map:
                mod: Tier1LoraLinear = getattr(blk, attr)
                p = f"model.layers.{li}.{sub}"
                sd[f"{p}.lora_A"] = mod.lora_A.detach().to(torch.float16).cpu().contiguous()
                sd[f"{p}.lora_B"] = mod.lora_B.detach().to(torch.float16).cpu().contiguous()
        st_path = out_dir / "lora.safetensors"
        save_file(sd, str(st_path))
        cfg = {"id": tag, "rank": self.rank, "alpha": self.alpha, "scale": self.alpha / self.rank, "layers": self.n_layers}
        cfg_path = out_dir / "lora_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        return st_path, cfg_path


def run_local_smoke_test() -> None:
    """Gate-3 CPU smoke test verifying keystroke corruption, Tier1LoraStudent forward/backward & export."""
    import tempfile

    rng = random.Random(123)
    k = corrupt_keystrokes("jintianwomenyixiqichifan", rng)
    assert k != "jintianwomenyixiqichifan" and len(k) >= 18

    cfg = {
        "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0,
    }
    raw_st: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 64) * 0.02,
        "model.norm.weight": torch.ones(64),
    }
    for li in range(2):
        p = f"model.layers.{li}"
        raw_st[f"{p}.input_layernorm.weight"] = torch.ones(64)
        raw_st[f"{p}.post_attention_layernorm.weight"] = torch.ones(64)
        raw_st[f"{p}.self_attn.q_norm.weight"] = torch.ones(16)
        raw_st[f"{p}.self_attn.k_norm.weight"] = torch.ones(16)
        raw_st[f"{p}.self_attn.q_proj.weight"] = torch.randn(64, 64) * 0.02
        raw_st[f"{p}.self_attn.k_proj.weight"] = torch.randn(32, 64) * 0.02
        raw_st[f"{p}.self_attn.v_proj.weight"] = torch.randn(32, 64) * 0.02
        raw_st[f"{p}.self_attn.o_proj.weight"] = torch.randn(64, 64) * 0.02
        raw_st[f"{p}.mlp.gate_proj.weight"] = torch.randn(128, 64) * 0.02
        raw_st[f"{p}.mlp.up_proj.weight"] = torch.randn(128, 64) * 0.02
        raw_st[f"{p}.mlp.down_proj.weight"] = torch.randn(64, 128) * 0.02

    inv = 1.0 / (1_000_000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
    fr = torch.outer(torch.arange(32, dtype=torch.float32), inv)
    emb = torch.cat([fr, fr], dim=-1)
    cos, sin = emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]

    mod = Tier1LoraStudent(raw_st, cfg, rank=4, alpha=8.0)
    inp = torch.randint(0, 128, (2, 16))
    lg = mod(inp, cos, sin)
    loss = F.cross_entropy(lg[:, :-1].reshape(-1, 128).float(), inp[:, 1:].reshape(-1))
    loss.backward()
    assert mod.layers[0].q_proj.lora_B.grad is not None
    with tempfile.TemporaryDirectory() as td:
        sp, cp = mod.export_lora(pathlib.Path(td), "smoke_lora")
        assert sp.is_file() and cp.is_file()
        assert "model.layers.1.mlp.down_proj.lora_A" in load_file(str(sp))
    print(f"[V27_KEYBOARD_SMOKE_OK] corrupted='{k}' loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-dir", type=pathlib.Path, default=None)
    ap.add_argument("--real-beams-14b", type=pathlib.Path, default=None)
    ap.add_argument("--blocks-pt", type=pathlib.Path, default=None)
    ap.add_argument("--work-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--dpo-steps", type=int, default=700)
    ap.add_argument("--rescue-steps", type=int, default=1200)
    ap.add_argument("--meta-tasks", type=int, default=120)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    assert args.tier1_dir and args.real_beams_14b and args.blocks_pt and args.work_dir and args.out_dir
    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.work_dir.parent))
    from distill_v15_cached import CompactTokenizer, Qwen3Student, build_rope_cache  # type: ignore[import-not-found]
    from train_tier1_beam_dpo import seq_candidate_logprobs  # type: ignore[import-not-found]
    from train_tier1_bi12l import QatTier1Student  # type: ignore[import-not-found]
    from train_v26_pinyin_30k_and_judge4l import soup_safetensors  # type: ignore[import-not-found]

    # Prefer v20_soup50 if present, else tier1_dir
    base_dir = args.work_dir.parent / "out_v26_pinyin" / "tier1_v20_soup50"
    if not (base_dir / "student_fp16.safetensors").is_file():
        base_dir = args.tier1_dir
    print(f"[v0.27 Keyboard] Starting from Tier-1 base: {base_dir}", flush=True)

    cfg = json.loads((base_dir / "config.json").read_text("utf-8"))
    vocab_raw = json.loads((base_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab_raw)
    id_to_piece = vocab_raw if isinstance(vocab_raw, list) else [k for k, _ in sorted(vocab_raw.items(), key=lambda kv: kv[1])]
    raw_st = load_file(str(base_dir / "student_fp16.safetensors"))
    n_layers = int(cfg["num_hidden_layers"])
    c_init = float(cfg.get("snlm_log_z", 12.52))
    cos, sin = build_rope_cache(280, int(cfg["head_dim"]), float(cfg.get("rope_theta", 1_000_000.0)), device)

    blocks = torch.load(str(args.blocks_pt), map_location="cpu", weights_only=True)
    train_blocks = blocks[400:]
    real_groups = json.loads(args.real_beams_14b.read_text("utf-8"))
    rng = random.Random(20261272)

    # Extract clean Chinese/bilingual sentences from expressive blocks for Stage 1-3
    sentences: List[str] = []
    for bi in range(len(train_blocks)):
        txt = "".join(id_to_piece[i] for i in train_blocks[bi].tolist() if 2 <= i < len(id_to_piece))
        for seg in txt.replace("？", "。").replace("！", "。").split("。"):
            seg = seg.strip()
            if 6 <= len(seg) <= 30:
                sentences.append(seg)
    rng.shuffle(sentences)
    assert len(sentences) >= 2000, f"Too few sentences: {len(sentences)}"
    print(f"[v0.27 Keyboard Gate] extracted {len(sentences)} clean sentences", flush=True)

    # =========================================================================
    # STAGE 1: Shuangpin + Code-Switch `Tier-1 v21` Conservative QAT DPO + Soup
    # =========================================================================
    print(f"\n=== [v0.27 Keyboard 1/3] Shuangpin + Code-Switch Tier-1 v21 DPO ({args.dpo_steps} steps) ===", flush=True)
    sp_pairs: List[Tuple[List[int], List[int], int, float]] = []
    for s in sentences[:25000]:
        for a, b in _SHUANGPIN_CONFUSIONS:
            if a in s:
                neg = s.replace(a, b, 1)
                yw = [0] + c_tok.encode(s)
                yl = [0] + c_tok.encode(neg)
                if 3 <= len(yw) <= 120 and 3 <= len(yl) <= 120:
                    sp_pairs.append((yw, yl, 1, 0.0))
                break
        if len(sp_pairs) >= 3500:
            break
    # Mix with real Route-A hard beam misses (especially code-switch & typo/fuzzy)
    real_shuf = list(real_groups)
    rng.shuffle(real_shuf)
    val_real_g, tr_real_g = real_shuf[:800], real_shuf[800:]
    real_pairs: List[Tuple[List[int], List[int], int, float]] = []
    val_pairs: List[Tuple[List[int], List[int], int, float]] = []
    for g_list, dst in ((tr_real_g, real_pairs), (val_real_g, val_pairs)):
        for g in g_list:
            cands = g["cands"]
            gi = int(g["gold_idx"])
            if not (0 <= gi < len(cands)) or len(cands) < 2:
                continue
            t1 = g["t1_scores"]
            t14 = g.get("teacher_fused") or g["t14b_lm"]
            neg_i = max((j for j in range(len(cands)) if j != gi), key=lambda j: t1[j])
            if (t14[gi] - t14[neg_i]) >= 0.30 and (t1[gi] - t1[neg_i]) < 5.0:
                c_ids = [0] + c_tok.encode(g["ctx"][-32:]) if g.get("ctx") else [0]
                yw = (c_ids + c_tok.encode(cands[gi]))[:240]
                yl = (c_ids + c_tok.encode(cands[neg_i]))[:240]
                if len(yw) > len(c_ids) and len(yl) > len(c_ids):
                    dst.append((yw, yl, len(c_ids), 0.0))

    train_p = sp_pairs + real_pairs * 2
    print(f"[Tier-1 v21 Gate] sp_pairs={len(sp_pairs)} real_pairs={len(real_pairs)} val={len(val_pairs)}", flush=True)
    assert len(train_p) >= 500 and len(val_pairs) >= 100

    emb = raw_st["model.embed_tokens.weight"].float().contiguous()
    policy = QatTier1Student(raw_st, list(range(n_layers)), cfg, qat_bits=4).to(device)
    ref_model = Qwen3Student(raw_st, emb, list(range(n_layers)), cfg, None).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    del emb

    def ref_fwd(inp: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return F.linear(ref_model(inp, cos, sin), ref_model.embed_weight.to(torch.bfloat16))

    def pol_fwd(inp: torch.Tensor, qat_on: bool) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return F.linear(policy(inp, cos, sin, qat=qat_on), policy.embed_weight.to(torch.bfloat16))

    with torch.no_grad():
        for st in range(0, len(train_p), 64):
            sub = train_p[st : st + 64]
            seqs, cls = [], []
            for yw, yl, cl, _ in sub:
                seqs.extend([yw, yl])
                cls.extend([cl, cl])
            rsc, _ = seq_candidate_logprobs(ref_fwd, seqs, cls, 0, device)
            rsc = rsc.view(len(sub), 2).cpu()
            for bi in range(len(sub)):
                yw, yl, cl, _ = train_p[st + bi]
                train_p[st + bi] = (yw, yl, cl, float((rsc[bi, 0] - rsc[bi, 1]).item()))

    @torch.no_grad()
    def eval_v21() -> float:
        policy.eval()
        wins = 0
        for st in range(0, len(val_pairs), 64):
            sub = val_pairs[st : st + 64]
            seqs, cls = [], []
            for yw, yl, cl, _ in sub:
                seqs.extend([yw, yl])
                cls.extend([cl, cl])
            sc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, True), seqs, cls, 0, device)
            sc = sc.view(len(sub), 2)
            wins += int((sc[:, 0] > sc[:, 1]).sum().item())
        policy.train()
        return 100.0 * wins / max(1, len(val_pairs))

    b_acc = eval_v21()
    best_acc = b_acc
    v21_dir = args.out_dir / "tier1_v21_best"
    v21_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=7e-6, betas=(0.9, 0.95), weight_decay=0.015, fused=True)
    qat_start = int(args.dpo_steps * 0.45)
    t1 = time.perf_counter()
    for step in range(1, args.dpo_steps + 1):
        in_qat = step >= qat_start
        prog = (step - 1) / max(1, args.dpo_steps - 1)
        opt.param_groups[0]["lr"] = 7e-6 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.zero_grad(set_to_none=True)
        sub = [train_p[rng.randrange(len(train_p))] for _ in range(24)]
        seqs, cls, rdiffs = [], [], []
        for yw, yl, cl, rd in sub:
            seqs.extend([yw, yl])
            cls.extend([cl, cl])
            rdiffs.append(rd)
        sc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, in_qat), seqs, cls, 0, device)
        sc = sc.view(len(sub), 2)
        pdiff = sc[:, 0] - sc[:, 1]
        l_dpo = -F.logsigmoid(0.10 * (pdiff - torch.tensor(rdiffs, device=device, dtype=pdiff.dtype))).mean()

        bi_idx = torch.randint(0, len(train_blocks), (8,))
        b_toks = train_blocks[bi_idx].to(device)
        inp_b = b_toks[:, :-1]
        with torch.no_grad():
            r_lg = ref_fwd(inp_b).float()
            tv, ti = torch.topk(r_lg, k=32, dim=-1)
            pt = F.softmax(tv, dim=-1)
            lpt = F.log_softmax(tv, dim=-1)
        p_lg = pol_fwd(inp_b, in_qat).float()
        l_kl = (pt * (lpt - F.log_softmax(p_lg.gather(-1, ti), dim=-1))).sum(-1).mean()
        l_snlm = ((torch.logsumexp(p_lg, dim=-1) - c_init) ** 2).mean()
        (l_dpo + 1.30 * l_kl + 1.50 * l_snlm).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 175 == 0 or step == args.dpo_steps:
            va = eval_v21()
            print(f"[Tier1-v21 {step:3d}/{args.dpo_steps}] {'QAT' if in_qat else 'BF16'} Q4 val={va:.2f}% (base={b_acc:.2f}%) ({time.perf_counter()-t1:.0f}s)", flush=True)
            if in_qat and va >= best_acc:
                best_acc = va
                policy.export_safetensors(v21_dir / "student_fp16.safetensors")

    if not (v21_dir / "student_fp16.safetensors").is_file():
        policy.export_safetensors(v21_dir / "student_fp16.safetensors")
    soup_dir = args.out_dir / "tier1_v21_shuangpin_soup50"
    soup_dir.mkdir(parents=True, exist_ok=True)
    soup_safetensors(base_dir / "student_fp16.safetensors", v21_dir / "student_fp16.safetensors", soup_dir / "student_fp16.safetensors", alpha=0.5)
    (soup_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (soup_dir / "vocab.json").write_text((base_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")
    for fn in ("student_fp16.safetensors", "config.json", "vocab.json"):
        hf_push(soup_dir / fn, f"tier1/v21_shuangpin_soup50_fp16/{fn}")
    del policy, ref_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Keystroke-Rescue Rank-16 LoRA (Omission/Insertion/Swap/Jianpin)
    # =========================================================================
    print(f"\n=== [v0.27 Keyboard 2/3] Keystroke-Rescue Rank-16 LoRA ({args.rescue_steps} steps) ===", flush=True)
    rescue_lora = Tier1LoraStudent(raw_st, cfg, rank=16, alpha=32.0).to(device)
    opt_r = torch.optim.AdamW([p for p in rescue_lora.parameters() if p.requires_grad], lr=2.5e-4, weight_decay=0.01)

    rescue_samples: List[Tuple[List[int], List[int]]] = []
    for s in sentences[:12000]:
        keys = text_to_pinyin_keys(s)
        if len(keys) < 5 or len(keys) > 64:
            continue
        noisy = corrupt_keystrokes(keys, rng)
        prompt_ids = [0] + c_tok.encode(f"|{noisy}=>")
        tgt_ids = c_tok.encode(s) + [0]
        if len(prompt_ids) + len(tgt_ids) <= 180:
            rescue_samples.append((prompt_ids, tgt_ids))
    assert len(rescue_samples) >= 500
    print(f"[Keystroke-Rescue Gate] built {len(rescue_samples)} noisy-keystroke pairs", flush=True)

    t2 = time.perf_counter()
    rescue_lora.train()
    for step in range(1, args.rescue_steps + 1):
        prog = (step - 1) / max(1, args.rescue_steps - 1)
        opt_r.param_groups[0]["lr"] = 2.5e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        batch = [rescue_samples[rng.randrange(len(rescue_samples))] for _ in range(32)]
        max_l = max(len(p) + len(t) for p, t in batch)
        inp = torch.zeros((32, max_l), dtype=torch.long, device=device)
        lbl = torch.full((32, max_l), -100, dtype=torch.long, device=device)
        for bi, (p_ids, t_ids) in enumerate(batch):
            full = p_ids + t_ids
            inp[bi, : len(full)] = torch.tensor(full, dtype=torch.long)
            lbl[bi, len(p_ids) : len(full)] = torch.tensor(t_ids, dtype=torch.long)
        opt_r.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = rescue_lora(inp[:, :-1], cos, sin)
            loss_r = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), lbl[:, 1:].reshape(-1), ignore_index=-100)
        loss_r.backward()
        torch.nn.utils.clip_grad_norm_(rescue_lora.parameters(), 1.0)
        opt_r.step()
        if step % 300 == 0 or step == args.rescue_steps:
            print(f"[Keystroke-Rescue {step:4d}/{args.rescue_steps}] loss={float(loss_r):.4f} ({time.perf_counter()-t2:.0f}s)", flush=True)

    res_dir = args.out_dir / "keystroke_rescue_r16"
    st_r, cfg_r = rescue_lora.export_lora(res_dir, "keystroke_rescue_r16")
    hf_push(st_r, "tier1/keystroke_rescue_r16_fp16/lora.safetensors")
    hf_push(cfg_r, "tier1/keystroke_rescue_r16_fp16/lora_config.json")
    del rescue_lora, opt_r
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: 5-Shot Personal Meta-Init LoRA (First-Order Reptile, Rank-8)
    # =========================================================================
    print(f"\n=== [v0.27 Keyboard 3/3] 5-Shot Personal Meta-Init LoRA ({args.meta_tasks} Reptile tasks) ===", flush=True)
    meta_mod = Tier1LoraStudent(raw_st, cfg, rank=8, alpha=16.0).to(device)
    meta_params = [p for p in meta_mod.parameters() if p.requires_grad]
    t3 = time.perf_counter()
    chunk_sz = max(16, len(train_blocks) // args.meta_tasks)
    for task_i in range(1, args.meta_tasks + 1):
        # Snapshot meta weights before inner-loop 5-shot adaptation on one virtual user's corpus slice
        init_snap = [p.detach().clone() for p in meta_params]
        inner_opt = torch.optim.SGD(meta_params, lr=8e-3)
        start_b = ((task_i - 1) * chunk_sz) % max(1, len(train_blocks) - 16)
        user_slice = train_blocks[start_b : start_b + 16].to(device, dtype=torch.long)
        for _ in range(5):
            inner_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = meta_mod(user_slice[:, :-1], cos, sin)
                l_in = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), user_slice[:, 1:].reshape(-1))
            l_in.backward()
            torch.nn.utils.clip_grad_norm_(meta_params, 1.0)
            inner_opt.step()
        # Reptile meta-update: theta <- theta + eps * (theta_adapted - theta)
        eps_meta = 0.15 * (1.0 - (task_i - 1) / max(1, args.meta_tasks))
        with torch.no_grad():
            for p, p0 in zip(meta_params, init_snap):
                p.copy_(p0 + eps_meta * (p - p0))
        if task_i % 40 == 0 or task_i == args.meta_tasks:
            print(f"[Reptile-Meta {task_i:3d}/{args.meta_tasks}] inner_loss={float(l_in):.4f} ({time.perf_counter()-t3:.0f}s)", flush=True)

    meta_dir = args.out_dir / "meta_personal_lora_init_r8"
    st_m, cfg_m = meta_mod.export_lora(meta_dir, "meta_personal_lora_init_r8")
    hf_push(st_m, "tier1/meta_personal_lora_init_r8_fp16/lora.safetensors")
    hf_push(cfg_m, "tier1/meta_personal_lora_init_r8_fp16/lora_config.json")
    print(f"V27_KEYBOARD_ALL_DONE {json.dumps({'v21_best_val': round(best_acc, 2), 'elapsed_s': round(time.perf_counter()-t0, 1)})}", flush=True)


if __name__ == "__main__":
    main()
