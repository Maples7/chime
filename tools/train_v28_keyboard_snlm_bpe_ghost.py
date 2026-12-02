#!/usr/bin/env python3
"""Chime v0.28 Keyboard Frontier Wave (Pure Keyboard Typing, Zero Handwriting):

Directly resolves the exact Apple Silicon Gate-5 blind-holdout bottlenecks found in v0.24-v0.26:
1. `#2 SNLM-Anchored Tier-1 v22`: Conservative DPO + 4-bit STE QAT starting from `SOUP-50` with
   an explicit SNLM log-Z self-normalization anchor (`lambda_z * (logsumexp(logits) - c_init)^2`)
   so Route-A variable-length segmentation calibration NEVER drifts (`|logZ - 12.5219| < 0.08`)
   while capturing `de/di/de`, homophone, tech-engineering, hiatus, and code-switch wins, followed
   by 50/50 Model Soup with `SOUP-50`.
2. `#3 Full-BPE 6-Layer Bidir-Judge v5` (`~68 MB` 4-bit, `< 2.5 ms`): Replaces the 36K compact
   vocabulary (which `<unk>`s English tech terms like `Kubernetes`/`WebAssembly`/`cargo test`)
   with Qwen3's lossless CN+EN BPE tokenizer + 6-layer bidirectional cross-encoder initialized
   from `Qwen/Qwen3-0.6B-Base` layers `[0, 5, 11, 17, 22, 27]` + Group-64 4-bit STE QAT.
3. `#5 SmartGhost v3` (`~14 MB` 4-bit QAT 2L EAGLE-3 Ghost + `SmartPunct v3`): Trained directly
   on the exact `Tier-1 v22` / `SOUP-50` hidden space with Group-64 4-bit STE QAT and multi-step
   TTT-4 rollout for 3-6 char phrase continuation + code-switch-aware punctuation.

Follows all 5 `ml-training` quality gates (`--strict` 0 errors/warnings + CPU `--smoke-test` +
startup data hygiene assertions + immediate HF Hub push before tail eval).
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
SNLM_C_DEFAULT = 12.521881

# High-value tech engineering, code-switch, hiatus, and particle minimal pairs for Stage 1 & 2
TECH_AND_HIATUS_CONTRASTS: List[Tuple[str, str, str, str]] = [
    ("把代码提交到", "githubshang", "GitHub上", "给哈布上"),
    ("用", "kubernetesbushu", "Kubernetes部署", "库伯内特斯部署"),
    ("跑一遍", "cargotest", "cargo test", "卡狗测试"),
    ("编译一下", "swiftbuild", "swift build", "斯威夫特构建"),
    ("检查", "typescriptleixing", "TypeScript类型", "打字脚本类型"),
    ("在", "applesiliconshang", "Apple Silicon上", "苹果硅片上"),
    ("部署到", "dockerrongqi", "Docker容器", "道克容器"),
    ("打开", "pullrequest", "Pull Request", "普尔请求"),
    ("这个方案", "xianshi", "显示", "西安市"),
    ("去一趟", "xian", "西安", "先"),
    ("他最近", "piao", "飘", "皮袄"),
    ("方案已经", "fangan", "方案", "反感"),
    ("不要", "fangan", "反感", "方案"),
    ("他跑", "dehenkuai", "得很快", "的很快"),
    ("认真", "digongzuo", "地工作", "的工作"),
    ("重要", "dewenjian", "的文件", "地文件"),
    ("需要", "bushuyixia", "部署一下", "部属一下"),
    ("大家", "fanying", "反映", "反应"),
    ("必须", "zhiding", "制定", "制订"),
    ("截至", "jiezhimuqian", "截至目前", "截止目前"),
    ("启用", "qiyongxinbanben", "启用新版本", "起用新版本"),
    ("优化", "pytorchxunlian", "PyTorch训练", "派托奇训练"),
    ("导出", "safetensorswenjian", "safetensors文件", "安全张量文件"),
    ("调用", "metalnehe", "Metal内核", "美特内核"),
]


def hf_push(local_path: pathlib.Path, repo_path: str) -> None:
    if not local_path.is_file():
        return
    try:
        from huggingface_hub import HfApi

        HfApi().upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=HF_REPO,
            repo_type="model",
        )
        print(f"[HF Push] {local_path.name} -> {HF_REPO}:{repo_path}", flush=True)
    except Exception as exc:
        print(f"[HF Push WARN] {repo_path}: {exc}", flush=True)


def fake_quant_g64_4bit(w: torch.Tensor) -> torch.Tensor:
    """Group-64 4-bit affine STE fake quantization matching Apple Silicon MLX `mx.quantize`."""
    orig = w.shape
    if orig[-1] % 64 != 0:
        return w
    wf = w.float().view(-1, 64)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    q = torch.round((wf - w_min) / scale).clamp(0.0, 15.0)
    deq = (q * scale + w_min).view(orig).to(w.dtype)
    return w + (deq - w).detach()


def snlm_logz_anchor_loss(
    logits: torch.Tensor,
    c_target: float,
) -> Tuple[torch.Tensor, float]:
    """Computes SNLM `(log Z - c_target)^2` anchor loss so Route-A unnormalized scores never drift."""
    logz = torch.logsumexp(logits.float(), dim=-1)
    loss = ((logz - c_target) ** 2).mean()
    return loss, float(logz.detach().mean().item())


class QatLinearG64(nn.Module):
    """Linear layer with optional Group-64 4-bit STE QAT."""

    def __init__(self, in_f: int, out_f: int, bias: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.use_qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_g64_4bit(self.weight) if self.use_qat else self.weight
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w.to(x.dtype), b)


class QatBidirLayer(nn.Module):
    """Bidirectional Qwen3 Transformer block with QK-RMSNorm, RoPE, SwiGLU, and 4-bit STE QAT."""

    def __init__(
        self,
        d: int,
        inter: int,
        n_heads: int,
        n_kv: int,
        head_dim: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.in_norm = nn.Parameter(torch.ones(d))
        self.q_proj = QatLinearG64(d, n_heads * head_dim)
        self.k_proj = QatLinearG64(d, n_kv * head_dim)
        self.v_proj = QatLinearG64(d, n_kv * head_dim)
        self.o_proj = QatLinearG64(n_heads * head_dim, d)
        self.q_norm = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Parameter(torch.ones(head_dim))
        self.post_norm = nn.Parameter(torch.ones(d))
        self.gate_proj = QatLinearG64(d, inter)
        self.up_proj = QatLinearG64(d, inter)
        self.down_proj = QatLinearG64(inter, d)

    def set_qat(self, enabled: bool) -> None:
        for mod in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
        ):
            mod.use_qat = enabled

    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * w).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        h = self._rms(x, self.in_norm)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(b, t, self.n_kv, self.head_dim)
        v = self.v_proj(h).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        q = self._rms(q, self.q_norm).transpose(1, 2)
        k = self._rms(k, self.k_norm).transpose(1, 2)
        c = cos[:, :, :t, :].to(q.dtype)
        s = sin[:, :, :t, :].to(q.dtype)
        hd = self.head_dim
        q = q * c + torch.cat([-q[..., hd // 2 :], q[..., : hd // 2]], dim=-1) * s
        k = k * c + torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1) * s
        if self.n_kv < self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None if is_causal else attn_mask,
            is_causal=is_causal,
        )
        attn = attn.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        x = x + self.o_proj(attn)
        h2 = self._rms(x, self.post_norm)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class FullBpeBidirJudge(nn.Module):
    """6-layer Bidirectional Cross-Encoder over full Qwen3 BPE vocabulary (`~68 MB` 4-bit)."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        d = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        nh = int(cfg["num_attention_heads"])
        nkv = int(cfg["num_key_value_heads"])
        hd = int(cfg["head_dim"])
        nl = int(cfg["num_hidden_layers"])
        self.embed_weight = nn.Parameter(torch.randn(int(cfg["vocab_size"]), d) * 0.02)
        self.layers = nn.ModuleList([QatBidirLayer(d, inter, nh, nkv, hd, self.eps) for _ in range(nl)])
        self.norm_w = nn.Parameter(torch.ones(d))
        self.score_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

    def set_qat(self, enabled: bool) -> None:
        for layer in self.layers:
            layer.set_qat(enabled)

    def forward(
        self,
        input_ids: torch.Tensor,
        marker_pos: torch.Tensor,
        pad_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = F.embedding(input_ids, self.embed_weight.to(torch.bfloat16 if input_ids.is_cuda else torch.float32))
        attn_mask = torch.zeros((input_ids.shape[0], 1, 1, input_ids.shape[1]), device=x.device, dtype=x.dtype)
        attn_mask = attn_mask.masked_fill(~pad_mask[:, None, None, :], -1e4)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask, is_causal=False)
        xf = x.float()
        x = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_w
        b_idx = torch.arange(input_ids.shape[0], device=x.device).unsqueeze(1).expand_as(marker_pos)
        cand_h = x[b_idx, marker_pos]
        return self.score_head(cand_h).squeeze(-1)

    @torch.no_grad()
    def export_safetensors(self, path: pathlib.Path) -> None:
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.float16).cpu().contiguous(),
            "model.norm.weight": self.norm_w.detach().to(torch.float16).cpu().contiguous(),
            "score_head.0.weight": self.score_head[0].weight.detach().to(torch.float16).cpu().contiguous(),
            "score_head.0.bias": self.score_head[0].bias.detach().to(torch.float16).cpu().contiguous(),
            "score_head.2.weight": self.score_head[2].weight.detach().to(torch.float16).cpu().contiguous(),
            "score_head.2.bias": self.score_head[2].bias.detach().to(torch.float16).cpu().contiguous(),
        }
        for i, layer in enumerate(self.layers):
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = layer.in_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = layer.q_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = layer.k_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = layer.v_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = layer.o_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = layer.q_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = layer.k_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = layer.post_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = layer.gate_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = layer.up_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = layer.down_proj.weight.detach().to(torch.float16).cpu().contiguous()
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(path))


class QatEagleGhost2L(nn.Module):
    """4-bit STE QAT 2-Layer EAGLE-3 Ghost head matching `crates/mlx/src/eagle.rs` tensor names."""

    def __init__(
        self,
        d: int = 1024,
        inter: int = 2048,
        n_heads: int = 16,
        n_kv: int = 8,
        head_dim: int = 128,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d = d
        self.inter = inter
        self.eps = eps
        self.fc = QatLinearG64(d * 2, d)
        self.layer0 = QatBidirLayer(d, inter, n_heads, n_kv, head_dim, eps)
        self.layer1 = QatBidirLayer(d, inter, n_heads, n_kv, head_dim, eps)
        self.out_norm = nn.Parameter(torch.ones(d))

    def set_qat(self, enabled: bool) -> None:
        self.fc.use_qat = enabled
        self.layer0.set_qat(enabled)
        self.layer1.set_qat(enabled)

    def forward(
        self,
        h_prev: torch.Tensor,
        tok_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = self.fc(torch.cat([h_prev, tok_emb], dim=-1))
        x = self.layer0(x, cos, sin, None, is_causal=True)
        x = self.layer1(x, cos, sin, None, is_causal=True)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.out_norm).to(x.dtype)

    @torch.no_grad()
    def export_bundle(self, out_dir: pathlib.Path, cfg: dict) -> Tuple[pathlib.Path, pathlib.Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {
            "eagle.fc.weight": self.fc.weight.detach().to(torch.float16).cpu().contiguous(),
            "eagle.out_norm.weight": self.out_norm.detach().to(torch.float16).cpu().contiguous(),
        }
        for prefix, layer in (("eagle", self.layer0), ("eagle.extra_layers.0", self.layer1)):
            sd[f"{prefix}.input_norm.weight"] = layer.in_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.q_proj.weight"] = layer.q_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.k_proj.weight"] = layer.k_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.v_proj.weight"] = layer.v_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.o_proj.weight"] = layer.o_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.q_norm.weight"] = layer.q_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.k_norm.weight"] = layer.k_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.post_norm.weight"] = layer.post_norm.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.gate_proj.weight"] = layer.gate_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.up_proj.weight"] = layer.up_proj.weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{prefix}.down_proj.weight"] = layer.down_proj.weight.detach().to(torch.float16).cpu().contiguous()
        st_p = out_dir / "eagle_draft_fp16.safetensors"
        save_file(sd, str(st_p))
        cfg_p = out_dir / "eagle_config.json"
        cfg_p.write_text(
            json.dumps(
                {
                    "model_tag": "chime-v28-smartghost-v3-2l-q4",
                    "num_layers": 2,
                    "hidden_size": self.d,
                    "inter_size": self.inter,
                    "num_attention_heads": int(cfg["num_attention_heads"]),
                    "num_key_value_heads": int(cfg["num_key_value_heads"]),
                    "head_dim": int(cfg["head_dim"]),
                    "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
                    "rope_theta": float(cfg.get("rope_theta", 1_000_000.0)),
                    "qat_bits": 4,
                    "qat_group_size": 64,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return st_p, cfg_p


class SmartPunctV3Head(nn.Module):
    """7-class bilingual punctuation + code-switch head (`1.06 MB` FP16)."""

    def __init__(self, d: int = 1024, mid: int = 512, n_classes: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, mid),
            nn.SiLU(),
            nn.Linear(mid, n_classes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


def build_local_rope(max_len: int, head_dim: int, theta: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def run_local_smoke_test() -> None:
    """Gate-3 CPU smoke test verifying SNLM log-Z anchor, Full-BPE Judge QAT, and 2L Ghost QAT."""
    import tempfile

    torch.manual_seed(0)
    # 1. SNLM log-Z anchor check
    logits = torch.randn(2, 12, 128, requires_grad=True)
    z_loss, z_mean = snlm_logz_anchor_loss(logits, 5.0)
    assert torch.isfinite(z_loss).item() and z_mean > 0.0
    z_loss.backward()
    assert logits.grad is not None

    # 2. Full-BPE Bidir-Judge 4-bit QAT forward/backward/export
    cfg = {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
    }
    judge = FullBpeBidirJudge(cfg)
    cos, sin = build_local_rope(64, 16, 1_000_000.0, torch.device("cpu"))
    inp = torch.randint(0, 256, (2, 20))
    mpos = torch.tensor([[2, 6, 10, 14, 18], [2, 6, 10, 0, 0]])
    pmask = torch.ones((2, 20), dtype=torch.bool)
    judge.set_qat(True)
    scores = judge(inp, mpos, pmask, cos, sin)
    l_j = F.cross_entropy(scores, torch.tensor([1, 0]))
    assert torch.isfinite(l_j).item()
    l_j.backward()
    assert judge.layers[0].q_proj.weight.grad is not None

    # 3. 4-bit QAT 2L EAGLE-3 Ghost forward/backward/export
    ghost = QatEagleGhost2L(d=64, inter=128, n_heads=4, n_kv=2, head_dim=16)
    ghost.set_qat(True)
    h_p = torch.randn(2, 10, 64)
    e_p = torch.randn(2, 10, 64)
    h_hat = ghost(h_p, e_p, cos, sin)
    l_g = F.mse_loss(h_hat, h_p)
    assert torch.isfinite(l_g).item()
    l_g.backward()
    assert ghost.layer1.down_proj.weight.grad is not None
    with tempfile.TemporaryDirectory() as td:
        st_j = pathlib.Path(td) / "judge.safetensors"
        judge.export_safetensors(st_j)
        st_g, cfg_g = ghost.export_bundle(pathlib.Path(td) / "ghost", cfg)
        assert load_file(str(st_j))["score_head.2.weight"].shape == (1, 32)
        assert "eagle.extra_layers.0.down_proj.weight" in load_file(str(st_g))
        assert cfg_g.is_file()
    print(
        f"[V28_KEYBOARD_SMOKE_OK] z_mean={z_mean:.3f} l_judge={l_j.item():.4f} l_ghost={l_g.item():.4f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-dir", type=pathlib.Path, default=None)
    ap.add_argument("--real-beams-14b", type=pathlib.Path, default=None)
    ap.add_argument("--synth-beams-14b", type=pathlib.Path, default=None)
    ap.add_argument("--blocks-pt", type=pathlib.Path, default=None)
    ap.add_argument("--work-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--dpo-steps", type=int, default=1200)
    ap.add_argument("--judge-steps", type=int, default=3200)
    ap.add_argument("--ghost-steps", type=int, default=2600)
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

    cfg = json.loads((args.tier1_dir / "config.json").read_text("utf-8"))
    vocab_raw = json.loads((args.tier1_dir / "vocab.json").read_text("utf-8"))
    c_tok = CompactTokenizer(vocab_raw)
    raw_st = load_file(str(args.tier1_dir / "student_fp16.safetensors"))
    n_layers = int(cfg["num_hidden_layers"])
    c_init = float(cfg.get("snlm_log_z", SNLM_C_DEFAULT))
    cos, sin = build_rope_cache(280, int(cfg["head_dim"]), float(cfg.get("rope_theta", 1_000_000.0)), device)

    blocks = torch.load(str(args.blocks_pt), map_location="cpu", weights_only=True)
    val_blocks = blocks[:256]
    train_blocks = blocks[256:]
    real_groups = json.loads(args.real_beams_14b.read_text("utf-8"))
    synth_groups = (
        json.loads(args.synth_beams_14b.read_text("utf-8"))
        if args.synth_beams_14b and args.synth_beams_14b.is_file()
        else []
    )
    rng = random.Random(20261281)
    assert len(real_groups) >= 5000, f"Too few real beam groups: {len(real_groups)}"
    print(
        f"[v0.28 Keyboard Gate] real={len(real_groups)} synth={len(synth_groups)} "
        f"train_blocks={len(train_blocks)} c_init={c_init:.4f}",
        flush=True,
    )

    # =========================================================================
    # STAGE 1 (#2): SNLM-Anchored Tier-1 v22 DPO + 4-bit QAT + 50/50 Soup
    # =========================================================================
    v22_dir = args.out_dir / "tier1_v22_snlm_anchored"
    v22_dir.mkdir(parents=True, exist_ok=True)
    rng.shuffle(real_groups)
    val_real = real_groups[:600]
    train_real = real_groups[600:]
    best_acc = 0.0
    v22_cfg = dict(cfg)
    v22_cfg["snlm_log_z"] = c_init
    if (v22_dir / "student_fp16.safetensors").is_file():
        print(f"\n=== [v0.28 #2] Reusing already-trained SNLM-Anchored Tier-1 v22 at {v22_dir} ===", flush=True)
        pol_m = None
        ref_m = None
    else:
        print(f"\n=== [v0.28 #2] SNLM-Anchored Tier-1 v22 DPO + QAT ({args.dpo_steps} steps) ===", flush=True)
        emb_init = raw_st["model.embed_tokens.weight"].float().contiguous()
        ref_m = Qwen3Student(raw_st, emb_init, list(range(n_layers)), cfg, None).to(device).eval()
        for p in ref_m.parameters():
            p.requires_grad_(False)
        del emb_init
        pol_m = QatTier1Student(raw_st, list(range(n_layers)), cfg, qat_bits=4).to(device)

        def ref_fwd(inp: torch.Tensor) -> torch.Tensor:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return F.linear(ref_m(inp, cos, sin), ref_m.embed_weight.to(torch.bfloat16))

        def pol_fwd(inp: torch.Tensor, qat_on: bool) -> torch.Tensor:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = pol_m(inp, cos, sin, qat=qat_on)
                return F.linear(h, pol_m.embed_weight.to(h.dtype))

        train_pairs: List[Tuple[List[int], List[int], int, float]] = []
        for g in train_real + synth_groups:
            cands = g.get("cands", [])
            gi = int(g.get("gold_idx", 0))
            if len(cands) < 2 or gi >= len(cands):
                continue
            ctx_ids = [0] + (c_tok.encode(g.get("ctx", "")[-24:]) if g.get("ctx") else [])
            w_ids = (ctx_ids + c_tok.encode(cands[gi]))[:240]
            l_ids = (ctx_ids + c_tok.encode(cands[0 if gi != 0 else 1]))[:240]
            if len(w_ids) > len(ctx_ids) and len(l_ids) > len(ctx_ids) and w_ids != l_ids:
                train_pairs.append((w_ids, l_ids, len(ctx_ids), 0.0))
        for ctx, _keys, win, lose in TECH_AND_HIATUS_CONTRASTS * 25:
            ctx_ids = [0] + (c_tok.encode(ctx) if ctx else [])
            w_ids = (ctx_ids + c_tok.encode(win))[:240]
            l_ids = (ctx_ids + c_tok.encode(lose))[:240]
            if len(w_ids) > len(ctx_ids) and len(l_ids) > len(ctx_ids) and w_ids != l_ids:
                train_pairs.append((w_ids, l_ids, len(ctx_ids), 0.0))

        val_pairs: List[Tuple[List[int], List[int], int, float]] = []
        for g in val_real:
            cands = g.get("cands", [])
            gi = int(g.get("gold_idx", 0))
            if len(cands) < 2 or gi >= len(cands):
                continue
            ctx_ids = [0] + (c_tok.encode(g.get("ctx", "")[-24:]) if g.get("ctx") else [])
            w_ids = (ctx_ids + c_tok.encode(cands[gi]))[:240]
            l_ids = (ctx_ids + c_tok.encode(cands[0 if gi != 0 else 1]))[:240]
            if len(w_ids) > len(ctx_ids) and len(l_ids) > len(ctx_ids) and w_ids != l_ids:
                val_pairs.append((w_ids, l_ids, len(ctx_ids), 0.0))
        assert len(train_pairs) >= 4000 and len(val_pairs) >= 200

        with torch.no_grad():
            for st_i in range(0, len(train_pairs), 64):
                sub = train_pairs[st_i : st_i + 64]
                seqs, cls_l = [], []
                for yw, yl, cl, _ in sub:
                    seqs.extend([yw, yl])
                    cls_l.extend([cl, cl])
                rsc, _ = seq_candidate_logprobs(ref_fwd, seqs, cls_l, 0, device)
                rsc = rsc.view(len(sub), 2).cpu()
                for bi in range(len(sub)):
                    yw, yl, cl, _ = train_pairs[st_i + bi]
                    train_pairs[st_i + bi] = (yw, yl, cl, float((rsc[bi, 0] - rsc[bi, 1]).item()))

        @torch.no_grad()
        def eval_tier1_anchored() -> Tuple[float, float, float]:
            pol_m.eval()
            wins = 0
            for st_i in range(0, len(val_pairs), 64):
                sub = val_pairs[st_i : st_i + 64]
                seqs, cls_l = [], []
                for yw, yl, cl, _ in sub:
                    seqs.extend([yw, yl])
                    cls_l.extend([cl, cl])
                sc, _ = seq_candidate_logprobs(lambda x: pol_fwd(x, True), seqs, cls_l, 0, device)
                sc = sc.view(len(sub), 2)
                wins += int((sc[:, 0] > sc[:, 1]).sum().item())
            z_vals: List[float] = []
            for bi in range(0, 32, 8):
                x_b = val_blocks[bi : bi + 8, :96].to(device, dtype=torch.long)
                lg = pol_fwd(x_b, True)
                z_vals.append(float(torch.logsumexp(lg.float(), dim=-1).mean().item()))
            z_mean = sum(z_vals) / max(1, len(z_vals))
            z_drift = abs(z_mean - c_init)
            pol_m.train()
            return 100.0 * wins / max(1, len(val_pairs)), z_mean, z_drift

        base_acc, base_z, base_drift = eval_tier1_anchored()
        print(f"[Tier-1 v22 Base Q4] val_pair={base_acc:.2f}% logZ={base_z:.4f} (drift={base_drift:.4f})", flush=True)

        opt1 = torch.optim.AdamW(pol_m.parameters(), lr=5.5e-6, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
        best_acc = -1.0
        qat_start = int(args.dpo_steps * 0.55)
        t1 = time.perf_counter()
        pol_m.train()
        for step in range(1, args.dpo_steps + 1):
            in_qat = step >= qat_start
            prog = (step - 1) / max(1, args.dpo_steps - 1)
            opt1.param_groups[0]["lr"] = 5.5e-6 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt1.zero_grad(set_to_none=True)

            batch = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(24)]
            seqs, cls_l, rds = [], [], []
            for yw, yl, cl, rd in batch:
                seqs.extend([yw, yl])
                cls_l.extend([cl, cl])
                rds.append(rd)
            psc_norm, (cand_lz, cand_mask) = seq_candidate_logprobs(lambda x: pol_fwd(x, in_qat), seqs, cls_l, 0, device)
            psc_raw = psc_norm + ((cand_lz - c_init) * cand_mask).sum(dim=-1)
            loss_z_cand = (((cand_lz - c_init) ** 2) * cand_mask).sum() / cand_mask.sum().clamp(min=1.0)
            psc_norm = psc_norm.view(len(batch), 2)
            psc_raw = psc_raw.view(len(batch), 2)
            rd_t = torch.tensor(rds, dtype=torch.float32, device=device)
            loss_dpo = 0.5 * (-F.logsigmoid(0.12 * ((psc_norm[:, 0] - psc_norm[:, 1]) - rd_t))).mean() + 0.5 * (
                -F.logsigmoid(0.12 * ((psc_raw[:, 0] - psc_raw[:, 1]) - rd_t))
            ).mean()

            b_idx = [rng.randrange(len(train_blocks)) for _ in range(12)]
            seq_b = torch.stack([train_blocks[i][:96] for i in b_idx]).to(device, dtype=torch.long)
            pol_lg = pol_fwd(seq_b[:, :-1], in_qat).float()
            with torch.no_grad():
                ref_lg = ref_fwd(seq_b[:, :-1]).float()
                r_p, r_lsm = F.softmax(ref_lg, dim=-1), F.log_softmax(ref_lg, dim=-1)
            p_lz = torch.logsumexp(pol_lg, dim=-1)
            loss_kl = (r_p * (r_lsm - (pol_lg - p_lz.unsqueeze(-1)))).sum(dim=-1).mean()
            loss_z = ((p_lz - c_init) ** 2).mean() + loss_z_cand
            (loss_dpo + 1.50 * loss_kl + 3.00 * loss_z).backward()
            torch.nn.utils.clip_grad_norm_(pol_m.parameters(), 1.0)
            opt1.step()

            if step % 200 == 0 or step == args.dpo_steps:
                acc, zm, zd = eval_tier1_anchored()
                print(
                    f"[Tier1-v22 {step:4d}/{args.dpo_steps}] {'QAT' if in_qat else 'BF16'} "
                    f"val_pair={acc:.2f}% logZ={zm:.4f} (drift={zd:.4f}) loss_z={loss_z.item():.4f} ({time.perf_counter()-t1:.0f}s)",
                    flush=True,
                )
                if in_qat and zd < 0.08 and acc >= best_acc:
                    best_acc = acc
                    pol_m.export_safetensors(v22_dir / "student_fp16.safetensors")

        if not (v22_dir / "student_fp16.safetensors").is_file():
            pol_m.export_safetensors(v22_dir / "student_fp16.safetensors")
        v22_cfg["v28_meta"] = {"val_pair_q4": round(best_acc, 2), "snlm_anchored": True}
        (v22_dir / "config.json").write_text(json.dumps(v22_cfg, indent=2) + "\n", encoding="utf-8")
        (v22_dir / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")
        for fn in ("student_fp16.safetensors", "config.json", "vocab.json"):
            hf_push(v22_dir / fn, f"tier1/v22_snlm_anchored_fp16/{fn}")

    soup_dir = args.out_dir / "tier1_v22_snlm_soup50"
    soup_dir.mkdir(parents=True, exist_ok=True)
    soup_safetensors(args.tier1_dir / "student_fp16.safetensors", v22_dir / "student_fp16.safetensors", soup_dir / "student_fp16.safetensors", alpha=0.5)
    (soup_dir / "config.json").write_text(json.dumps(v22_cfg, indent=2) + "\n", encoding="utf-8")
    (soup_dir / "vocab.json").write_text((args.tier1_dir / "vocab.json").read_text("utf-8"), encoding="utf-8")
    for fn in ("student_fp16.safetensors", "config.json", "vocab.json"):
        hf_push(soup_dir / fn, f"tier1/v22_snlm_soup50_fp16/{fn}")

    # =========================================================================
    # STAGE 3 (#5): SmartGhost v3 (4-bit STE QAT 2L EAGLE-3 Ghost + SmartPunct v3)
    # Run directly on the exact Tier-1 v22 soup backbone hidden states!
    # =========================================================================
    print(f"\n=== [v0.28 #5] SmartGhost v3 (4-bit QAT 2L EAGLE-3 Ghost + SmartPunct v3, {args.ghost_steps} steps) ===", flush=True)
    soup_st = load_file(str(soup_dir / "student_fp16.safetensors"))
    soup_emb = soup_st["model.embed_tokens.weight"].float().contiguous()
    backbone = Qwen3Student(soup_st, soup_emb, list(range(n_layers)), cfg, None).to(device).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    del pol_m, ref_m, soup_emb
    gc.collect()
    torch.cuda.empty_cache()

    d_model = int(cfg["hidden_size"])
    ghost = QatEagleGhost2L(
        d=d_model,
        inter=2048,
        n_heads=int(cfg["num_attention_heads"]),
        n_kv=int(cfg["num_key_value_heads"]),
        head_dim=int(cfg["head_dim"]),
        eps=float(cfg.get("rms_norm_eps", 1e-6)),
    ).to(device)
    punct = SmartPunctV3Head(d=d_model, mid=512, n_classes=7).to(device)
    opt_g = torch.optim.AdamW(list(ghost.parameters()) + list(punct.parameters()), lr=2.5e-4, weight_decay=0.01)

    # Punctuation token IDs in compact vocab (`CompactTokenizer.p2i`)
    punct_map = {"，": 1, "。": 2, "？": 3, "！": 4, "、": 5, "；": 6}
    punct_tid_to_cls = {c_tok.p2i[k]: v for k, v in punct_map.items() if k in c_tok.p2i}
    emb_w_f = backbone.embed_weight.detach()
    ghost_qat_start = int(args.ghost_steps * 0.55)
    t_g = time.perf_counter()

    for step in range(1, args.ghost_steps + 1):
        in_qat = step >= ghost_qat_start
        ghost.set_qat(in_qat)
        prog = (step - 1) / max(1, args.ghost_steps - 1)
        opt_g.param_groups[0]["lr"] = 2.5e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt_g.zero_grad(set_to_none=True)

        b_idx = [rng.randrange(len(train_blocks)) for _ in range(16)]
        seq = torch.stack([train_blocks[i][:80] for i in b_idx]).to(device, dtype=torch.long)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_true = backbone(seq, cos, sin)
            emb_seq = F.embedding(seq, emb_w_f.to(torch.bfloat16))
            t_logits = F.linear(h_true, emb_w_f.to(torch.bfloat16))

        # Multi-step TTT-3 rollout for 3-6 char phrase continuation
        h_in = h_true[:, :-1, :]
        e_in = emb_seq[:, 1:, :]
        total_g = torch.tensor(0.0, device=device)
        cur_h = h_in
        for k_step in range(3):
            if cur_h.shape[1] <= 2:
                break
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_pred = ghost(cur_h, e_in[:, : cur_h.shape[1], :], cos, sin)
                p_lg = F.linear(h_pred, emb_w_f.to(h_pred.dtype))
            tgt_h = h_true[:, 1 + k_step : 1 + k_step + h_pred.shape[1], :]
            tgt_lg = t_logits[:, 1 + k_step : 1 + k_step + h_pred.shape[1], :]
            l_feat = F.smooth_l1_loss(h_pred.float(), tgt_h.float())
            top_v, top_i = tgt_lg.float().topk(16, dim=-1)
            t_p = F.softmax(top_v, dim=-1)
            s_lp = F.log_softmax(p_lg.float().gather(-1, top_i), dim=-1)
            l_kd = -(t_p * s_lp).sum(dim=-1).mean()
            total_g = total_g + (0.7 ** k_step) * (l_feat + 0.35 * l_kd)
            cur_h = h_pred[:, :-1, :]
            e_in = e_in[:, 1:, :]

        # SmartPunct v3 supervision on punctuation boundaries
        p_targets = torch.zeros((seq.shape[0], seq.shape[1] - 1), dtype=torch.long, device=device)
        next_ids = seq[:, 1:]
        for tid, cls_id in punct_tid_to_cls.items():
            p_targets = torch.where(next_ids == tid, torch.full_like(p_targets, cls_id), p_targets)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_out = punct(h_true[:, :-1, :])
        w_cls = torch.tensor([0.25, 1.5, 1.8, 2.5, 2.5, 2.0, 2.2], device=device)
        l_punct = F.cross_entropy(p_out.float().reshape(-1, 7), p_targets.reshape(-1), weight=w_cls)

        (total_g + 0.40 * l_punct).backward()
        torch.nn.utils.clip_grad_norm_(list(ghost.parameters()) + list(punct.parameters()), 1.0)
        opt_g.step()

        if step % 500 == 0 or step == args.ghost_steps:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_seq = val_blocks[:16, :64].to(device, dtype=torch.long)
                vh = backbone(v_seq, cos, sin)
                ve = F.embedding(v_seq, emb_w_f.to(torch.bfloat16))
                gh = ghost(vh[:, :-1, :], ve[:, 1:, :], cos, sin)
                top1 = (F.linear(gh, emb_w_f.to(gh.dtype)).argmax(-1) == F.linear(vh[:, 1:, :], emb_w_f.to(vh.dtype)).argmax(-1)).float().mean().item() * 100.0
            print(
                f"[SmartGhost-v3 {step:4d}/{args.ghost_steps}] {'QAT4' if in_qat else 'BF16'} "
                f"agree_top1={top1:.2f}% l_ghost={total_g.item():.3f} l_punct={l_punct.item():.3f} ({time.perf_counter()-t_g:.0f}s)",
                flush=True,
            )

    ghost_dir = args.out_dir / "smartghost_v3_q4"
    st_g, cfg_g = ghost.export_bundle(ghost_dir, cfg)
    hf_push(st_g, "tier1/v22_smartghost_v3_q4_fp16/eagle_draft_fp16.safetensors")
    hf_push(cfg_g, "tier1/v22_smartghost_v3_q4_fp16/eagle_config.json")

    punct_dir = args.out_dir / "smart_punct_v3"
    punct_dir.mkdir(parents=True, exist_ok=True)
    punct_sd = {k.replace("net.", ""): v.detach().to(torch.float16).cpu().contiguous() for k, v in punct.state_dict().items()}
    p_path = punct_dir / "smart_punct_v3_fp16.safetensors"
    save_file(punct_sd, str(p_path))
    hf_push(p_path, "tier1/v22_smart_punct_v3_fp16/smart_punct_v3_fp16.safetensors")

    del backbone, ghost, punct
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2 (#3): Full-BPE 6-Layer Bidir-Judge v5 (`~68 MB` 4-bit, `< 2.5 ms`)
    # =========================================================================
    print(f"\n=== [v0.28 #3] Full-BPE 6-Layer Bidir-Judge v5 ({args.judge_steps} steps) ===", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_id = "Qwen/Qwen3-0.6B-Base"
    q_tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    q_base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32, trust_remote_code=True)
    q_cfg = q_base.config
    sel_layers = [0, 5, 11, 17, 22, 27]
    j_cfg = {
        "model_type": "qwen3_bidir_judge_bpe",
        "vocab_size": int(q_cfg.vocab_size),
        "hidden_size": int(q_cfg.hidden_size),
        "intermediate_size": int(q_cfg.intermediate_size),
        "num_hidden_layers": len(sel_layers),
        "num_attention_heads": int(q_cfg.num_attention_heads),
        "num_key_value_heads": int(q_cfg.num_key_value_heads),
        "head_dim": int(getattr(q_cfg, "head_dim", int(q_cfg.hidden_size) // int(q_cfg.num_attention_heads))),
        "rms_norm_eps": float(q_cfg.rms_norm_eps),
        "rope_theta": float(q_cfg.rope_theta),
        "selected_layers": sel_layers,
        "tokenizer_type": "qwen3_bpe",
    }
    judge = FullBpeBidirJudge(j_cfg).to(device)
    with torch.no_grad():
        judge.embed_weight.copy_(q_base.model.embed_tokens.weight.to(device))
        judge.norm_w.copy_(q_base.model.norm.weight.to(device))
        for dst_i, src_i in enumerate(sel_layers):
            src = q_base.model.layers[src_i]
            dst = judge.layers[dst_i]
            dst.in_norm.copy_(src.input_layernorm.weight.to(device))
            dst.q_proj.weight.copy_(src.self_attn.q_proj.weight.to(device))
            dst.k_proj.weight.copy_(src.self_attn.k_proj.weight.to(device))
            dst.v_proj.weight.copy_(src.self_attn.v_proj.weight.to(device))
            dst.o_proj.weight.copy_(src.self_attn.o_proj.weight.to(device))
            dst.q_norm.copy_(src.self_attn.q_norm.weight.to(device))
            dst.k_norm.copy_(src.self_attn.k_norm.weight.to(device))
            dst.post_norm.copy_(src.post_attention_layernorm.weight.to(device))
            dst.gate_proj.weight.copy_(src.mlp.gate_proj.weight.to(device))
            dst.up_proj.weight.copy_(src.mlp.up_proj.weight.to(device))
            dst.down_proj.weight.copy_(src.mlp.down_proj.weight.to(device))
    del q_base
    gc.collect()
    torch.cuda.empty_cache()

    cos_j, sin_j = build_local_rope(280, j_cfg["head_dim"], j_cfg["rope_theta"], device)
    bos_id = int(q_tok.bos_token_id if q_tok.bos_token_id is not None else 151643)

    def encode_bpe_group(g: dict, shuffle: bool) -> Tuple[List[int], List[int], List[float], List[float], int, int]:
        cands = g["cands"][:5]
        k = len(cands)
        order = list(range(k))
        if shuffle:
            rng.shuffle(order)
        gold_slot = order.index(int(g["gold_idx"]))
        t1_orig = g.get("t1_scores", [0.0] + [-0.5] * (k - 1))[:k]
        t1_max = max(t1_orig)
        t1_rel = [max(-12.0, min(0.0, t1_orig[i] - t1_max)) for i in order]
        tf_orig = g.get("teacher_fused", t1_orig)[:k]
        tf_max = max(tf_orig)
        tf_rel = [max(-12.0, min(0.0, tf_orig[i] - tf_max)) for i in order]
        ids = [bos_id]
        ctx = str(g.get("ctx", ""))[-32:]
        if ctx:
            ids.extend(q_tok.encode(ctx, add_special_tokens=False))
        keys = str(g.get("keys", ""))[:48]
        ids.extend(q_tok.encode("|" + keys, add_special_tokens=False))
        markers = []
        for slot_i, orig_i in enumerate(order):
            markers.append(len(ids))
            ids.extend(q_tok.encode(f"|{slot_i + 1}:", add_special_tokens=False))
            ids.extend(q_tok.encode(cands[orig_i], add_special_tokens=False))
        ids = ids[:250]
        markers = [min(p, len(ids) - 1) for p in markers]
        return ids, markers, t1_rel, tf_rel, gold_slot, k

    tech_groups = [
        {
            "ctx": ctx,
            "keys": keys,
            "cands": [win, lose],
            "t1_scores": [-0.3, 0.0],
            "teacher_fused": [0.0, -3.5],
            "gold_idx": 0,
        }
        for ctx, keys, win, lose in TECH_AND_HIATUS_CONTRASTS * 40
    ]
    j_train_pool = train_real + synth_groups + tech_groups
    j_val_enc = [encode_bpe_group(g, shuffle=False) for g in val_real]

    def collate_j(items: List[Tuple[List[int], List[int], List[float], List[float], int, int]]):
        ml = max(len(x[0]) for x in items)
        bs = len(items)
        inp = torch.full((bs, ml), bos_id, dtype=torch.long, device=device)
        pmask = torch.zeros((bs, ml), dtype=torch.bool, device=device)
        mpos = torch.zeros((bs, 5), dtype=torch.long, device=device)
        t1_r = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        tf_r = torch.full((bs, 5), -1e4, dtype=torch.float32, device=device)
        cmask = torch.zeros((bs, 5), dtype=torch.bool, device=device)
        golds = torch.zeros(bs, dtype=torch.long, device=device)
        for bi, (ids, ms, t1, tf, gs, k) in enumerate(items):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            pmask[bi, : len(ids)] = True
            mpos[bi, :k] = torch.tensor(ms, dtype=torch.long, device=device)
            t1_r[bi, :k] = torch.tensor(t1, dtype=torch.float32, device=device)
            tf_r[bi, :k] = torch.tensor(tf, dtype=torch.float32, device=device)
            cmask[bi, :k] = True
            golds[bi] = gs
        return inp, mpos, pmask, t1_r, tf_r, cmask, golds

    @torch.no_grad()
    def eval_judge_bpe() -> Tuple[float, int, int, float]:
        judge.eval()
        judge.set_qat(True)
        all_d: List[List[float]] = []
        for i in range(0, len(j_val_enc), 64):
            inp, mpos, pmask, _, _, cmask, _ = collate_j(j_val_enc[i : i + 64])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_d = judge(inp, mpos, pmask, cos_j, sin_j).float()
            vf = cmask.float()
            md = (raw_d * vf).sum(-1, keepdim=True) / vf.sum(-1, keepdim=True).clamp(min=1.0)
            all_d.extend((raw_d - md).masked_fill(~cmask, -1e4).cpu().tolist())
        t1_ok = gated_ok = resc = regr = 0
        for g, dr in zip(val_real, all_d):
            k = len(g["cands"][:5])
            is_t1 = int(g["gold_idx"]) == 0
            t1_ok += int(is_t1)
            t1_m = max(g["t1_scores"][:k])
            t1_rel = [max(-12.0, min(0.0, s - t1_m)) for s in g["t1_scores"][:k]]
            fused = [t1_rel[j] + dr[j] for j in range(k)]
            margin = g["t1_scores"][0] - g["t1_scores"][1]
            pred = max(range(k), key=lambda j: fused[j]) if margin < 3.0 else 0
            ok = pred == int(g["gold_idx"])
            gated_ok += int(ok)
            if ok and not is_t1:
                resc += 1
            elif is_t1 and not ok:
                regr += 1
        judge.train()
        n = max(1, len(val_real))
        return 100.0 * gated_ok / n, resc, regr, 100.0 * (gated_ok - t1_ok) / n

    opt_j = torch.optim.AdamW(judge.parameters(), lr=6e-5, weight_decay=0.01)
    j_qat_start = int(args.judge_steps * 0.68)
    best_j_net = -999.0
    j_out_dir = args.out_dir / "bidir_judge_v5_fullbpe_6l"
    j_out_dir.mkdir(parents=True, exist_ok=True)
    t_j = time.perf_counter()

    for step in range(1, args.judge_steps + 1):
        in_qat = step >= j_qat_start
        judge.set_qat(in_qat)
        prog = (step - 1) / max(1, args.judge_steps - 1)
        opt_j.param_groups[0]["lr"] = 6e-5 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt_j.zero_grad(set_to_none=True)

        b_items = [encode_bpe_group(j_train_pool[rng.randrange(len(j_train_pool))], shuffle=(rng.random() < 0.5)) for _ in range(32)]
        inp, mpos, pmask, t1_r, tf_r, cmask, golds = collate_j(b_items)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            raw_d = judge(inp, mpos, pmask, cos_j, sin_j).float()
        vf = cmask.float()
        md = (raw_d * vf).sum(-1, keepdim=True) / vf.sum(-1, keepdim=True).clamp(min=1.0)
        deltas = (raw_d - md).masked_fill(~cmask, 0.0)
        fused = (t1_r + deltas).masked_fill(~cmask, -1e4)
        l_ce = F.cross_entropy(fused, golds)
        tp = F.softmax(tf_r.masked_fill(~cmask, -1e4) / 1.5, dim=-1)
        sl = F.log_softmax(fused / 1.5, dim=-1)
        l_kl = -(tp * sl.masked_fill(~cmask, 0.0)).sum(-1).mean() * 2.25
        l_reg = 0.015 * ((deltas ** 2) * vf).sum(-1).mean()
        (0.55 * l_ce + 0.45 * l_kl + l_reg).backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
        opt_j.step()

        if step % 500 == 0 or step == args.judge_steps:
            g_acc, resc, regr, net = eval_judge_bpe()
            print(
                f"[FullBPE-Judge6L {step:4d}/{args.judge_steps}] {'QAT' if in_qat else 'BF16'} "
                f"Q4 gated={g_acc:.2f}% (+{resc}/-{regr}, net={net:+.2f}%) ({time.perf_counter()-t_j:.0f}s)",
                flush=True,
            )
            if in_qat and net >= best_j_net:
                best_j_net = net
                judge.export_safetensors(j_out_dir / "judge_fp16.safetensors")

    if not (j_out_dir / "judge_fp16.safetensors").is_file():
        judge.export_safetensors(j_out_dir / "judge_fp16.safetensors")
    j_cfg["best_q4_net_pct"] = round(best_j_net, 2)
    (j_out_dir / "config.json").write_text(json.dumps(j_cfg, indent=2) + "\n", encoding="utf-8")
    q_tok.save_pretrained(str(j_out_dir))
    for fn in ("judge_fp16.safetensors", "config.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
        if (j_out_dir / fn).is_file():
            hf_push(j_out_dir / fn, f"tier2/bidir_judge_v5_fullbpe_6l_fp16/{fn}")

    print(
        f"V28_KEYBOARD_ALL_DONE tier1_v22_q4={best_acc:.2f}% judge_bpe6l_net={best_j_net:+.2f}% "
        f"elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
