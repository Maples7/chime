#!/usr/bin/env python3
"""Chime v0.28.0 iOS M3 Micro-SNLM (`Chime-iOS-4L`) Distillation Pipeline (`DES-370 §1.3`).

Trains a compact 4-layer causal language model designed for Apple Neural Engine (ANE)
execution inside `ChimeKeyboard.appex` under the strict 60 MB iOS Jetsam ceiling:

  - Architecture (`Chime-iOS-4L`):
      hidden_size = 384, num_hidden_layers = 4, num_attention_heads = 6,
      num_key_value_heads = 2 (GQA 3:1), head_dim = 64, intermediate_size = 1024,
      vocab_size = 16,384, tied `embed_tokens`/`lm_head`, RMSNorm + RoPE + SwiGLU.
  - Unique parameters: 12,586,368 (~12.59M).
  - Projected 4-bit CoreML `.mlmodelc` footprint: ~6.5 MB (shared LUT head) to
    ~9.0–9.5 MB (CoreML-materialized untied head + LUT metadata), well under the
    12 MB hard export ceiling.
  - Distillation objective:
      Joint sparse Top-K / dense KL divergence from `Qwen3-14B-Base` + `BI-12L`
      teacher logits, combined with shifted hard next-token CE and an optional
      SNLM `log Z` calibration anchor.

Usage:
  # Local CPU dry-run / self-test (no GPU or dataset required)
  python3 tools/train_ios_micro_snlm.py --self-test
  python3 tools/train_ios_micro_snlm.py --dry-run --output-dir /tmp/chime_ios_4l_dryrun

  # Full GPU distillation from cached teacher Top-K shards
  python3 tools/train_ios_micro_snlm.py \
      --train-cache data/ios_micro_train_topk.pt \
      --val-cache data/ios_micro_val_topk.pt \
      --vocab-json data/vocab_16k.json \
      --output-dir checkpoints/chime_ios_4l \
      --epochs 4 --batch-size 64 --lr 6e-4 --bf16
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors.torch import load_file as safetensors_load_file
    from safetensors.torch import save_file as safetensors_save_file

    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


MODEL_ARCH_NAME = "ChimeIOS4LForCausalLM"
DISALLOWED_EXPORT_KEY_FRAGMENTS = ("lm_head.", "_q_cache", ".orig.", ".inner.", "lora_")
ALLOWED_TIED_MISSING = frozenset({"lm_head.weight"})


@dataclass
class ChimeIOS4LConfig:
    """Exact architectural configuration for `Chime-iOS-4L` (`DES-370 §1.3`)."""

    model_type: str = "chime_ios_4l"
    architectures: Tuple[str, ...] = (MODEL_ARCH_NAME,)
    vocab_size: int = 16384
    hidden_size: int = 384
    num_hidden_layers: int = 4
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    head_dim: int = 64
    intermediate_size: int = 1024
    max_position_embeddings: int = 64
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3

    def validate(self) -> None:
        """Fail fast on any dimensional, GQA, alignment, or embedding-tying mismatch."""
        assert self.vocab_size >= 16, f"vocab_size too small: {self.vocab_size}"
        assert self.hidden_size > 0, f"hidden_size must be positive: {self.hidden_size}"
        assert self.num_hidden_layers >= 1, f"num_hidden_layers must be >= 1: {self.num_hidden_layers}"
        assert self.num_attention_heads >= 1, "num_attention_heads must be >= 1"
        assert self.num_key_value_heads >= 1, "num_key_value_heads must be >= 1"
        assert self.head_dim > 0 and self.head_dim % 2 == 0, (
            f"head_dim must be a positive even integer for RoPE, got {self.head_dim}"
        )
        assert self.hidden_size == self.num_attention_heads * self.head_dim, (
            f"hidden_size ({self.hidden_size}) != num_attention_heads ({self.num_attention_heads}) "
            f"* head_dim ({self.head_dim})"
        )
        assert self.num_attention_heads % self.num_key_value_heads == 0, (
            f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
            f"num_key_value_heads ({self.num_key_value_heads})"
        )
        assert self.intermediate_size > 0, "intermediate_size must be positive"
        assert self.hidden_size % 64 == 0 and self.intermediate_size % 64 == 0, (
            f"hidden_size ({self.hidden_size}) and intermediate_size ({self.intermediate_size}) "
            "must be multiples of 64 for 4-bit group_size=64 CoreML palettization"
        )
        assert self.max_position_embeddings >= 16, "max_position_embeddings must be >= 16"
        assert self.rms_norm_eps > 0.0, "rms_norm_eps must be positive"
        assert self.rope_theta > 0.0, "rope_theta must be positive"
        assert self.tie_word_embeddings is True, (
            "DES-370 §1.3 requires tied embed_tokens/lm_head to stay inside the iOS Jetsam budget"
        )
        for name, tok_id in (
            ("pad_token_id", self.pad_token_id),
            ("bos_token_id", self.bos_token_id),
            ("eos_token_id", self.eos_token_id),
            ("unk_token_id", self.unk_token_id),
        ):
            assert 0 <= tok_id < self.vocab_size, f"{name}={tok_id} out of [0, {self.vocab_size})"

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["architectures"] = list(self.architectures)
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChimeIOS4LConfig":
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "architectures" in filtered and isinstance(filtered["architectures"], list):
            filtered["architectures"] = tuple(filtered["architectures"])
        cfg = cls(**filtered)
        cfg.validate()
        return cfg


def compute_model_budget(cfg: ChimeIOS4LConfig, max_seq_len: int = 64, group_size: int = 64) -> Dict[str, Any]:
    """Compute exact parameter counts, KV cache bytes, and projected 4-bit `.mlmodelc` size."""
    cfg.validate()
    embed_params = cfg.vocab_size * cfg.hidden_size
    q_params = cfg.hidden_size * (cfg.num_attention_heads * cfg.head_dim)
    k_params = cfg.hidden_size * (cfg.num_key_value_heads * cfg.head_dim)
    v_params = cfg.hidden_size * (cfg.num_key_value_heads * cfg.head_dim)
    o_params = (cfg.num_attention_heads * cfg.head_dim) * cfg.hidden_size
    mlp_params = 3 * cfg.hidden_size * cfg.intermediate_size
    layer_norm_params = 2 * cfg.hidden_size
    per_layer_params = q_params + k_params + v_params + o_params + mlp_params + layer_norm_params
    final_norm_params = cfg.hidden_size

    unique_params = embed_params + cfg.num_hidden_layers * per_layer_params + final_norm_params
    # CoreML MIL sometimes materializes `gather` (embed_tokens) and `linear` (lm_head)
    # as separate constant blobs unless weight-sharing fuses both ops.
    coreml_untied_params = unique_params + embed_params

    # 4-bit palettized weights: 0.5 bytes/param + per_grouped_channel FP16 LUT (16 * 2 bytes per group of 64 out-ch)
    norm_params_total = cfg.num_hidden_layers * layer_norm_params + final_norm_params
    quantized_unique_params = unique_params - norm_params_total
    quantized_untied_params = coreml_untied_params - norm_params_total

    def _estimate_lut_overhead_bytes(include_second_head: bool) -> int:
        # 16 FP16 centroids (32 bytes) per group of `group_size` output channels.
        groups = 0
        groups += math.ceil(cfg.vocab_size / group_size) * (2 if include_second_head else 1)
        per_layer_out_channels = [
            cfg.num_attention_heads * cfg.head_dim,
            cfg.num_key_value_heads * cfg.head_dim,
            cfg.num_key_value_heads * cfg.head_dim,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.intermediate_size,
            cfg.hidden_size,
        ]
        for out_c in per_layer_out_channels:
            groups += cfg.num_hidden_layers * math.ceil(out_c / group_size)
        return groups * 16 * 2

    metadata_overhead_bytes = 256 * 1024  # MIL program protobuf + compiled ANE graph metadata
    tied_q4_bytes = (
        math.ceil(quantized_unique_params * 0.5)
        + norm_params_total * 2
        + _estimate_lut_overhead_bytes(include_second_head=False)
        + metadata_overhead_bytes
    )
    untied_q4_bytes = (
        math.ceil(quantized_untied_params * 0.5)
        + norm_params_total * 2
        + _estimate_lut_overhead_bytes(include_second_head=True)
        + metadata_overhead_bytes
    )

    kv_elems_per_tensor = cfg.num_hidden_layers * cfg.num_key_value_heads * max_seq_len * cfg.head_dim
    kv_bytes_per_tensor = kv_elems_per_tensor * 2  # fp16
    kv_bytes_total = kv_bytes_per_tensor * 2  # K + V

    return {
        "unique_params": unique_params,
        "embed_params": embed_params,
        "transformer_params": cfg.num_hidden_layers * per_layer_params,
        "norm_params": norm_params_total,
        "coreml_materialized_untied_params": coreml_untied_params,
        "fp16_unique_bytes": unique_params * 2,
        "projected_q4_tied_bytes": tied_q4_bytes,
        "projected_q4_tied_mb": round(tied_q4_bytes / (1024 * 1024), 2),
        "projected_q4_coreml_bytes": untied_q4_bytes,
        "projected_q4_coreml_mb": round(untied_q4_bytes / (1024 * 1024), 2),
        "kv_cache_shape": [cfg.num_hidden_layers, cfg.num_key_value_heads, max_seq_len, cfg.head_dim],
        "kv_cache_per_tensor_bytes": kv_bytes_per_tensor,
        "kv_cache_per_tensor_kb": round(kv_bytes_per_tensor / 1024.0, 2),
        "kv_cache_total_bytes": kv_bytes_total,
        "kv_cache_total_kb": round(kv_bytes_total / 1024.0, 2),
    }


def seed_everything(seed: int) -> None:
    """Deterministic seeding across Python, NumPy, and PyTorch CPU/CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE cos/sin cache compatible with CoreML static gather."""

    def __init__(self, head_dim: int, max_position_embeddings: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        positions = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_pos, head_dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, T] or [T]
        cos = F.embedding(position_ids, self.cos_cached).to(dtype)
        sin = F.embedding(position_ids, self.sin_cached).to(dtype)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q: [B, H, T, Dh], k: [B, Hkv, T, Dh], cos/sin: [B, 1, T, Dh]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class GroupedQueryAttention(nn.Module):
    """GQA attention (`6 Q heads / 2 KV heads`, `head_dim = 64`) with RoPE."""

    def __init__(self, cfg: ChimeIOS4LConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.num_kv_groups > 1:
            k_exp = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_exp = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_exp, v_exp = k, v

        attn_scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask
        attn_probs = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(attn_probs, v_exp)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network (`384 -> 1024 -> 384`, bias=False)."""

    def __init__(self, cfg: ChimeIOS4LConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ChimeDecoderLayer(nn.Module):
    """Pre-norm Transformer decoder block."""

    def __init__(self, cfg: ChimeIOS4LConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(cfg, layer_idx=layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = residual + self.self_attn(hidden_states, cos, sin, attention_mask)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states


class ChimeIOS4LForCausalLM(nn.Module):
    """4-layer compact causal SNLM with strictly tied `embed_tokens` / `lm_head`."""

    def __init__(self, cfg: ChimeIOS4LConfig) -> None:
        super().__init__()
        cfg.validate()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            theta=cfg.rope_theta,
        )
        self.layers = nn.ModuleList([ChimeDecoderLayer(cfg, layer_idx=i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self._init_weights()
        self.verify_tied_embeddings()

    def _init_weights(self) -> None:
        std = 0.02
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=std)
        residual_std = std / math.sqrt(2.0 * self.config.num_hidden_layers)
        for layer in self.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.mlp.gate_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.up_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)
            nn.init.ones_(layer.input_layernorm.weight)
            nn.init.ones_(layer.post_attention_layernorm.weight)
        nn.init.ones_(self.norm.weight)

    def verify_tied_embeddings(self) -> None:
        """Verify tied `embed_tokens`/`lm_head` invariant with zero duplicate output weights."""
        assert self.config.tie_word_embeddings is True, "tie_word_embeddings must be True"
        param_names = [name for name, _ in self.named_parameters()]
        assert "embed_tokens.weight" in param_names, "missing embed_tokens.weight"
        dup_heads = [name for name in param_names if "lm_head" in name]
        assert not dup_heads, f"unexpected separate lm_head parameter(s): {dup_heads}"
        assert tuple(self.embed_tokens.weight.shape) == (self.config.vocab_size, self.config.hidden_size)

    def _build_causal_mask(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=torch.float32),
            diagonal=1,
        )
        mask = causal.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]
        if attention_mask is not None:
            # attention_mask: [B, T], 1 = valid token, 0 = padding
            key_pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            mask = mask.expand(attention_mask.shape[0], 1, seq_len, seq_len).masked_fill(key_pad, float("-inf"))
        return mask.to(dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"seq_len={seq_len} exceeds max_position_embeddings={self.config.max_position_embeddings}"
            )
        safe_ids = input_ids.clamp(0, self.config.vocab_size - 1)
        hidden = self.embed_tokens(safe_ids)

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        cos, sin = self.rotary_emb(position_ids, dtype=hidden.dtype)
        cos = cos.unsqueeze(1)  # [B, 1, T, Dh]
        sin = sin.unsqueeze(1)

        causal_mask = self._build_causal_mask(
            seq_len=seq_len,
            device=input_ids.device,
            dtype=hidden.dtype,
            attention_mask=attention_mask,
        )
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, causal_mask)
        hidden = self.norm(hidden)
        # Tied projection directly against embed_tokens.weight (zero extra weight storage).
        logits = F.linear(hidden, self.embed_tokens.weight)
        return logits


def extract_clean_state_dict(model: ChimeIOS4LForCausalLM) -> Dict[str, torch.Tensor]:
    """Return a clean CPU state_dict free of duplicate `lm_head.*` or wrapper/cache keys."""
    model.verify_tied_embeddings()
    clean: Dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict().items():
        if any(frag in key for frag in DISALLOWED_EXPORT_KEY_FRAGMENTS):
            raise RuntimeError(f"Disallowed export tensor key detected: {key}")
        clean[key] = tensor.detach().cpu().contiguous()
    return clean


def load_clean_state_dict(model: ChimeIOS4LForCausalLM, state_dict: Dict[str, torch.Tensor]) -> None:
    """Strict state-dict loader that rejects unexpected keys and unauthorized missing weights."""
    # Filter only an explicitly allowed tied lm_head alias if loading an HF-exported dict.
    filtered = {k: v for k, v in state_dict.items() if k != "lm_head.weight"}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    assert not unexpected, f"Unexpected state_dict keys: {unexpected}"
    bad_missing = [k for k in missing if k not in ALLOWED_TIED_MISSING]
    assert not bad_missing, f"Missing required model weights: {bad_missing}"
    model.verify_tied_embeddings()


def save_clean_checkpoint(
    model: ChimeIOS4LForCausalLM,
    output_dir: Path,
    vocab: Dict[str, Any],
    training_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save clean weights (`model.safetensors` or `.pt`), `config.json`, and `vocab.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_sd = extract_clean_state_dict(model)

    if HAS_SAFETENSORS:
        weights_path = output_dir / "model.safetensors"
        safetensors_save_file(clean_sd, str(weights_path))
    else:
        weights_path = output_dir / "model.pt"
        torch.save(clean_sd, str(weights_path))

    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(model.config.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    vocab_path = output_dir / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if training_meta is not None:
        meta_path = output_dir / "training_meta.json"
        meta_path.write_text(json.dumps(training_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return weights_path


def load_checkpoint(checkpoint_dir: Path) -> Tuple[ChimeIOS4LForCausalLM, ChimeIOS4LConfig]:
    """Load `ChimeIOS4LForCausalLM` from a saved checkpoint directory with strict key checks."""
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {checkpoint_dir}")
    cfg = ChimeIOS4LConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    model = ChimeIOS4LForCausalLM(cfg)

    st_path = checkpoint_dir / "model.safetensors"
    pt_path = checkpoint_dir / "model.pt"
    if st_path.is_file():
        if not HAS_SAFETENSORS:
            raise RuntimeError(f"safetensors is required to load {st_path}")
        sd = safetensors_load_file(str(st_path))
    elif pt_path.is_file():
        sd = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"Neither model.safetensors nor model.pt found in {checkpoint_dir}")

    load_clean_state_dict(model, sd)
    return model, cfg


def assert_dataset_hygiene(
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    cfg: ChimeIOS4LConfig,
) -> Dict[str, int]:
    """Gate-0 startup data quality assertions: bounds, finiteness, and train/holdout decontamination."""
    for split_name, split in (("train", train_data), ("val", val_data)):
        assert "input_ids" in split, f"{split_name} missing input_ids"
        input_ids = split["input_ids"]
        assert input_ids.ndim == 2 and input_ids.shape[0] > 0 and input_ids.shape[1] >= 2, (
            f"{split_name} input_ids must have shape [N>=1, T>=2], got {tuple(input_ids.shape)}"
        )
        assert input_ids.shape[1] <= cfg.max_position_embeddings, (
            f"{split_name} seq_len={input_ids.shape[1]} > max_position_embeddings={cfg.max_position_embeddings}"
        )
        valid_ids = input_ids[input_ids >= 0]
        assert valid_ids.numel() > 0, f"{split_name} has zero non-negative token IDs"
        assert int(valid_ids.max().item()) < cfg.vocab_size, (
            f"{split_name} token id {int(valid_ids.max().item())} >= vocab_size {cfg.vocab_size}"
        )

        if "teacher_topk_logprobs" in split:
            lp = split["teacher_topk_logprobs"]
            assert torch.isfinite(lp).all(), f"{split_name} teacher_topk_logprobs contains NaN/Inf"
            assert "teacher_topk_ids" in split, f"{split_name} missing teacher_topk_ids"
            assert split["teacher_topk_ids"].shape == lp.shape, (
                f"{split_name} topk shape mismatch: {split['teacher_topk_ids'].shape} vs {lp.shape}"
            )
        if "teacher_logits" in split:
            tl = split["teacher_logits"]
            assert torch.isfinite(tl).all(), f"{split_name} teacher_logits contains NaN/Inf"
            assert tl.shape[-1] == cfg.vocab_size, (
                f"{split_name} teacher_logits vocab dim {tl.shape[-1]} != {cfg.vocab_size}"
            )

    # Zero train/holdout sequence leakage check via SHA-256 of non-pad token IDs.
    def _row_hashes(ids: torch.Tensor) -> set[str]:
        hashes: set[str] = set()
        for row in ids.cpu().tolist():
            trimmed = [t for t in row if t >= 0 and t != cfg.pad_token_id]
            h = hashlib.sha256(bytes(str(trimmed), "utf-8")).hexdigest()
            hashes.add(h)
        return hashes

    train_hashes = _row_hashes(train_data["input_ids"])
    val_hashes = _row_hashes(val_data["input_ids"])
    overlap = train_hashes & val_hashes
    assert len(overlap) == 0, f"Train/holdout contamination detected: {len(overlap)} shared sequences"

    return {
        "train_samples": int(train_data["input_ids"].shape[0]),
        "val_samples": int(val_data["input_ids"].shape[0]),
        "seq_len": int(train_data["input_ids"].shape[1]),
    }


def compute_distillation_loss(
    student_logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    cfg: ChimeIOS4LConfig,
    teacher_topk_ids: Optional[torch.Tensor] = None,
    teacher_topk_logprobs: Optional[torch.Tensor] = None,
    teacher_logits: Optional[torch.Tensor] = None,
    teacher_logz: Optional[torch.Tensor] = None,
    temperature: float = 2.0,
    alpha_kl: float = 0.85,
    alpha_ce: float = 0.15,
    lambda_logz: float = 0.01,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute shifted causal KD + CE + SNLM log-Z calibration loss with sentinel masking.

    Supports both:
      - Cached sparse Top-K teacher targets (`teacher_topk_ids`, `teacher_topk_logprobs`),
        matching offline `Qwen3-14B-Base` / `BI-12L` logit caches.
      - Full dense `teacher_logits` (`[B, T, V]`) when running online distillation.
    """
    assert temperature > 0.0, "temperature must be positive"
    # Align logits[:, :-1] with next-token targets[:, 1:]
    shift_logits = student_logits[:, :-1, :].float()  # [B, T-1, V]
    shift_targets = input_ids[:, 1:]  # [B, T-1]

    valid_tok = (shift_targets >= 0) & (shift_targets < cfg.vocab_size) & (shift_targets != cfg.pad_token_id)
    if attention_mask is not None:
        valid_tok = valid_tok & (attention_mask[:, 1:] > 0)

    valid_count = valid_tok.sum().clamp_min(1)
    safe_targets = shift_targets.clamp(0, cfg.vocab_size - 1)

    # 1. Hard next-token CE loss on valid positions
    ce_per_tok = F.cross_entropy(
        shift_logits.reshape(-1, cfg.vocab_size),
        safe_targets.reshape(-1),
        reduction="none",
    ).view_as(shift_targets)
    ce_loss = (ce_per_tok * valid_tok.float()).sum() / valid_count.float()

    # 2. Teacher KL divergence loss (sparse Top-K or dense logits)
    kl_loss = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    top1_agree = 0.0
    if teacher_topk_ids is not None and teacher_topk_logprobs is not None:
        # Expect teacher targets aligned to shift positions [B, T-1, K] or full [B, T, K]
        tk_ids = teacher_topk_ids[:, :-1, :] if teacher_topk_ids.shape[1] == input_ids.shape[1] else teacher_topk_ids
        tk_lp = (
            teacher_topk_logprobs[:, :-1, :]
            if teacher_topk_logprobs.shape[1] == input_ids.shape[1]
            else teacher_topk_logprobs
        ).float()

        valid_k = (tk_ids >= 0) & (tk_ids < cfg.vocab_size)
        safe_tk_ids = tk_ids.clamp(0, cfg.vocab_size - 1)

        # Teacher temperature-scaled probabilities over valid top-K support
        masked_teacher_scores = (tk_lp / temperature).masked_fill(~valid_k, -1e9)
        teacher_probs = F.softmax(masked_teacher_scores, dim=-1) * valid_k.float()
        teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # Student log-probabilities over full vocab, gathered at teacher top-K indices
        student_log_probs_full = F.log_softmax(shift_logits / temperature, dim=-1)
        student_topk_log_probs = torch.gather(student_log_probs_full, dim=-1, index=safe_tk_ids)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-8))

        kl_per_tok = (teacher_probs * (teacher_log_probs - student_topk_log_probs) * valid_k.float()).sum(dim=-1)
        kl_loss = ((kl_per_tok * valid_tok.float()).sum() / valid_count.float()) * (temperature * temperature)

        # Top-1 teacher agreement diagnostic
        teacher_top1_pos = masked_teacher_scores.argmax(dim=-1, keepdim=True)
        teacher_top1_id = torch.gather(safe_tk_ids, dim=-1, index=teacher_top1_pos).squeeze(-1)
        student_top1_id = shift_logits.argmax(dim=-1)
        top1_agree = float(((student_top1_id == teacher_top1_id) & valid_tok).sum().item()) / float(valid_count.item())

    elif teacher_logits is not None:
        t_shift = teacher_logits[:, :-1, :].float()
        teacher_probs = F.softmax(t_shift / temperature, dim=-1)
        teacher_log_probs = F.log_softmax(t_shift / temperature, dim=-1)
        student_log_probs = F.log_softmax(shift_logits / temperature, dim=-1)
        kl_per_tok = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
        kl_loss = ((kl_per_tok * valid_tok.float()).sum() / valid_count.float()) * (temperature * temperature)

        teacher_top1_id = t_shift.argmax(dim=-1)
        student_top1_id = shift_logits.argmax(dim=-1)
        top1_agree = float(((student_top1_id == teacher_top1_id) & valid_tok).sum().item()) / float(valid_count.item())

    # 3. Optional SNLM log-Z calibration anchor so unnormalized scores remain well-behaved
    logz_loss = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    if lambda_logz > 0.0:
        student_logz = torch.logsumexp(shift_logits, dim=-1)  # [B, T-1]
        if teacher_logz is not None:
            target_logz = (
                teacher_logz[:, :-1].float() if teacher_logz.shape[1] == input_ids.shape[1] else teacher_logz.float()
            )
        else:
            target_logz = torch.zeros_like(student_logz)
        logz_per_tok = (student_logz - target_logz).pow(2)
        logz_loss = (logz_per_tok * valid_tok.float()).sum() / valid_count.float()

    total_loss = alpha_kl * kl_loss + alpha_ce * ce_loss + lambda_logz * logz_loss
    metrics = {
        "loss": float(total_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "logz_loss": float(logz_loss.detach().item()),
        "top1_agree": float(top1_agree),
        "valid_tokens": int(valid_count.item()),
    }
    return total_loss, metrics


def load_cache_shard(path: Path) -> Dict[str, torch.Tensor]:
    """Load a `.pt` or `.npz` teacher-target shard into a dict of tensors."""
    if not path.is_file():
        raise FileNotFoundError(f"Cache shard not found: {path}")
    if path.suffix == ".pt":
        raw = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(raw, dict):
            raise ValueError(f"Expected dict in {path}, got {type(raw).__name__}")
        return {k: torch.as_tensor(v) for k, v in raw.items()}
    if path.suffix == ".npz":
        with np.load(str(path)) as npz:
            return {k: torch.from_numpy(npz[k]) for k in npz.files}
    raise ValueError(f"Unsupported cache format {path.suffix}; expected .pt or .npz")


def build_synthetic_vocab(vocab_size: int) -> Dict[str, Any]:
    """Build a deterministic test `vocab.json` matching CoreMLMicroReranker's expected schema."""
    token_to_id: Dict[str, int] = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
    }
    sample_tokens = [
        "的", "地", "得", "我", "你", "他", "是", "在", "了", "不",
        "中国", "人工智能", "输入法", "今天", "天气", "不错", "Swift", "Rust", "CoreML", "ANE",
    ]
    next_id = 4
    for tok in sample_tokens:
        if next_id < vocab_size:
            token_to_id[tok] = next_id
            next_id += 1
    while next_id < min(vocab_size, 256):
        token_to_id[f"<tok_{next_id}>"] = next_id
        next_id += 1

    return {
        "format": "chime_ios_micro_vocab_v1",
        "vocab_size": vocab_size,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "unk_token_id": 3,
        "tokens": token_to_id,
    }


def make_synthetic_distill_split(
    num_samples: int,
    seq_len: int,
    vocab_size: int,
    topk: int,
    seed: int,
    id_offset: int = 0,
) -> Dict[str, torch.Tensor]:
    """Generate clean synthetic Top-K teacher targets with realistic padding & `-1` sentinels."""
    gen = torch.Generator().manual_seed(seed)
    # Use disjoint token ranges across splits via id_offset so train/val hashes never overlap.
    low = 4 + id_offset
    high = min(vocab_size, low + 2048)
    input_ids = torch.randint(low, high, (num_samples, seq_len), generator=gen, dtype=torch.long)
    input_ids[:, 0] = 1  # <bos>
    attention_mask = torch.ones((num_samples, seq_len), dtype=torch.long)
    # Mark trailing 2 positions of last sample as padding to test mask handling
    if num_samples >= 2 and seq_len >= 6:
        input_ids[-1, -2:] = 0
        attention_mask[-1, -2:] = 0

    topk_ids = torch.randint(4, vocab_size, (num_samples, seq_len, topk), generator=gen, dtype=torch.long)
    # Place true next token at top-0 slot on shifted positions to make top-1 agreement meaningful
    topk_ids[:, :-1, 0] = input_ids[:, 1:].clamp(0, vocab_size - 1)
    # Inject one `-1` sentinel in last top-k slot of sample 0 to verify Gate-1 sentinel masking
    if topk >= 2:
        topk_ids[0, 0, -1] = -1

    raw_scores = torch.randn((num_samples, seq_len, topk), generator=gen, dtype=torch.float32)
    raw_scores[:, :, 0] += 2.5
    topk_logprobs = F.log_softmax(raw_scores, dim=-1)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "teacher_topk_ids": topk_ids,
        "teacher_topk_logprobs": topk_logprobs,
    }


@torch.no_grad()
def evaluate_holdout(
    model: ChimeIOS4LForCausalLM,
    val_data: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    temperature: float,
    alpha_kl: float,
    alpha_ce: float,
    lambda_logz: float,
) -> Dict[str, float]:
    """Evaluate holdout KL, CE, perplexity, and top-1 teacher agreement."""
    model.eval()
    n = int(val_data["input_ids"].shape[0])
    total_loss = 0.0
    total_kl = 0.0
    total_ce = 0.0
    total_agree = 0.0
    total_toks = 0

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        input_ids = val_data["input_ids"][start:end].to(device)
        attn_mask = val_data["attention_mask"][start:end].to(device) if "attention_mask" in val_data else None
        tk_ids = val_data["teacher_topk_ids"][start:end].to(device) if "teacher_topk_ids" in val_data else None
        tk_lp = val_data["teacher_topk_logprobs"][start:end].to(device) if "teacher_topk_logprobs" in val_data else None
        t_logits = val_data["teacher_logits"][start:end].to(device) if "teacher_logits" in val_data else None
        t_logz = val_data["teacher_logz"][start:end].to(device) if "teacher_logz" in val_data else None

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids=input_ids, attention_mask=attn_mask)

        loss, m = compute_distillation_loss(
            student_logits=logits,
            input_ids=input_ids,
            attention_mask=attn_mask,
            cfg=model.config,
            teacher_topk_ids=tk_ids,
            teacher_topk_logprobs=tk_lp,
            teacher_logits=t_logits,
            teacher_logz=t_logz,
            temperature=temperature,
            alpha_kl=alpha_kl,
            alpha_ce=alpha_ce,
            lambda_logz=lambda_logz,
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite holdout validation loss detected")
        w = m["valid_tokens"]
        total_loss += m["loss"] * w
        total_kl += m["kl_loss"] * w
        total_ce += m["ce_loss"] * w
        total_agree += m["top1_agree"] * w
        total_toks += w

    denom = max(1, total_toks)
    mean_ce = total_ce / denom
    return {
        "val_loss": total_loss / denom,
        "val_kl": total_kl / denom,
        "val_ce": mean_ce,
        "val_ppl": math.exp(min(mean_ce, 20.0)),
        "val_top1_agree": total_agree / denom,
        "val_tokens": total_toks,
    }


def build_optimizer(model: ChimeIOS4LForCausalLM, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "embed_tokens" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if total_steps <= 0:
        return 1.0
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def train_distillation(
    model: ChimeIOS4LForCausalLM,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    vocab: Dict[str, Any],
    output_dir: Path,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    temperature: float,
    alpha_kl: float,
    alpha_ce: float,
    lambda_logz: float,
    seed: int,
    device: torch.device,
    use_bf16: bool,
) -> Dict[str, Any]:
    """Run full KD training with NaN/Inf guards and holdout best-checkpoint selection."""
    seed_everything(seed)
    hygiene = assert_dataset_hygiene(train_data, val_data, model.config)
    print(f"[Gate-0] Data hygiene passed: {hygiene}")

    model.to(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    n_train = int(train_data["input_ids"].shape[0])
    steps_per_epoch = max(1, math.ceil(n_train / max(1, batch_size * grad_accum)))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    best_val_loss = float("inf")
    best_epoch = -1
    global_step = 0
    consecutive_nan = 0
    skipped_nan_steps = 0
    history: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(seed + epoch))
        optimizer.zero_grad(set_to_none=True)
        epoch_loss_sum = 0.0
        epoch_batches = 0

        for micro_idx, start in enumerate(range(0, n_train, batch_size)):
            idx = perm[start : start + batch_size]
            input_ids = train_data["input_ids"][idx].to(device)
            attn_mask = train_data["attention_mask"][idx].to(device) if "attention_mask" in train_data else None
            tk_ids = train_data["teacher_topk_ids"][idx].to(device) if "teacher_topk_ids" in train_data else None
            tk_lp = train_data["teacher_topk_logprobs"][idx].to(device) if "teacher_topk_logprobs" in train_data else None
            t_logits = train_data["teacher_logits"][idx].to(device) if "teacher_logits" in train_data else None
            t_logz = train_data["teacher_logz"][idx].to(device) if "teacher_logz" in train_data else None

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids=input_ids, attention_mask=attn_mask)

            loss, metrics = compute_distillation_loss(
                student_logits=logits,
                input_ids=input_ids,
                attention_mask=attn_mask,
                cfg=model.config,
                teacher_topk_ids=tk_ids,
                teacher_topk_logprobs=tk_lp,
                teacher_logits=t_logits,
                teacher_logz=t_logz,
                temperature=temperature,
                alpha_kl=alpha_kl,
                alpha_ce=alpha_ce,
                lambda_logz=lambda_logz,
            )

            if not torch.isfinite(loss):
                consecutive_nan += 1
                skipped_nan_steps += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"[WARN] Non-finite loss at epoch={epoch} step={global_step} (consecutive={consecutive_nan})")
                if consecutive_nan >= 5:
                    raise RuntimeError("Aborting training: >= 5 consecutive non-finite loss steps")
                continue

            (loss / float(grad_accum)).backward()
            epoch_loss_sum += metrics["loss"]
            epoch_batches += 1

            is_step_boundary = ((micro_idx + 1) % grad_accum == 0) or (start + batch_size >= n_train)
            if is_step_boundary:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                if not torch.isfinite(grad_norm):
                    consecutive_nan += 1
                    skipped_nan_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                    print(f"[WARN] Non-finite grad_norm at epoch={epoch} step={global_step}")
                    if consecutive_nan >= 5:
                        raise RuntimeError("Aborting training: >= 5 consecutive non-finite grad norms")
                    continue

                consecutive_nan = 0
                lr_mult = cosine_lr_multiplier(global_step, warmup_steps, total_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * lr_mult
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        val_metrics = evaluate_holdout(
            model=model,
            val_data=val_data,
            batch_size=batch_size,
            device=device,
            use_bf16=use_bf16,
            temperature=temperature,
            alpha_kl=alpha_kl,
            alpha_ce=alpha_ce,
            lambda_logz=lambda_logz,
        )
        mean_train_loss = epoch_loss_sum / max(1, epoch_batches)
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(mean_train_loss, 5),
            **{k: round(v, 5) if isinstance(v, float) else v for k, v in val_metrics.items()},
            "skipped_nan_steps": skipped_nan_steps,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        history.append(record)
        print(f"[Epoch {epoch}/{epochs}] {json.dumps(record)}")

        # Holdout checkpoint selection: only promote when holdout loss strictly improves.
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            best_epoch = epoch
            save_clean_checkpoint(
                model=model,
                output_dir=output_dir / "best",
                vocab=vocab,
                training_meta={
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "val_metrics": val_metrics,
                    "budget": compute_model_budget(model.config),
                    "seed": seed,
                },
            )

    save_clean_checkpoint(
        model=model,
        output_dir=output_dir / "last",
        vocab=vocab,
        training_meta={"final_epoch": epochs, "history": history, "seed": seed},
    )
    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "skipped_nan_steps": skipped_nan_steps,
        "history": history,
    }


def run_self_test(output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Gate-3 CPU dry-run / self-test verifying exact 4L architecture, KD loss, backward, and round-trip."""
    seed_everything(42)
    cfg = ChimeIOS4LConfig()
    cfg.validate()
    budget = compute_model_budget(cfg, max_seq_len=64, group_size=64)

    model = ChimeIOS4LForCausalLM(cfg)
    model.verify_tied_embeddings()

    actual_unique_params = sum(p.numel() for p in model.parameters())
    assert actual_unique_params == budget["unique_params"], (
        f"Param count mismatch: actual={actual_unique_params} vs budget={budget['unique_params']}"
    )

    # Synthetic train & holdout batches with padding + `-1` sentinels
    train_data = make_synthetic_distill_split(
        num_samples=4, seq_len=16, vocab_size=cfg.vocab_size, topk=8, seed=101, id_offset=0
    )
    val_data = make_synthetic_distill_split(
        num_samples=2, seq_len=16, vocab_size=cfg.vocab_size, topk=8, seed=202, id_offset=4096
    )
    hygiene = assert_dataset_hygiene(train_data, val_data, cfg)

    # 1. Sparse Top-K KD forward + backward + optimizer step
    optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.01)
    model.train()
    logits = model(input_ids=train_data["input_ids"], attention_mask=train_data["attention_mask"])
    assert logits.shape == (4, 16, cfg.vocab_size), f"Unexpected logits shape: {logits.shape}"
    assert torch.isfinite(logits).all(), "Non-finite logits in dry-run"

    loss, metrics = compute_distillation_loss(
        student_logits=logits,
        input_ids=train_data["input_ids"],
        attention_mask=train_data["attention_mask"],
        cfg=cfg,
        teacher_topk_ids=train_data["teacher_topk_ids"],
        teacher_topk_logprobs=train_data["teacher_topk_logprobs"],
        temperature=2.0,
        alpha_kl=0.85,
        alpha_ce=0.15,
        lambda_logz=0.01,
    )
    assert torch.isfinite(loss), f"Non-finite dry-run loss: {loss}"
    loss.backward()

    # Verify every trainable parameter received finite gradients (including tied embed_tokens).
    missing_grads = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_grads, f"Parameters missing gradients: {missing_grads}"
    non_finite_grads = [
        name for name, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not non_finite_grads, f"Non-finite gradients in: {non_finite_grads}"
    assert float(model.embed_tokens.weight.grad.abs().sum().item()) > 0.0, "Zero gradient on tied embed_tokens"

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item())
    assert math.isfinite(grad_norm), f"Non-finite grad norm: {grad_norm}"
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # 2. Verify dense teacher logits branch as well (tiny 1-sample check)
    with torch.no_grad():
        dense_teacher = torch.randn((1, 8, cfg.vocab_size), dtype=torch.float32)
    dense_student = model(input_ids=train_data["input_ids"][:1, :8])
    dense_loss, _ = compute_distillation_loss(
        student_logits=dense_student,
        input_ids=train_data["input_ids"][:1, :8],
        attention_mask=None,
        cfg=cfg,
        teacher_logits=dense_teacher,
    )
    assert torch.isfinite(dense_loss), "Non-finite dense KL loss"

    # 3. Holdout eval check
    val_metrics = evaluate_holdout(
        model=model,
        val_data=val_data,
        batch_size=2,
        device=torch.device("cpu"),
        use_bf16=False,
        temperature=2.0,
        alpha_kl=0.85,
        alpha_ce=0.15,
        lambda_logz=0.01,
    )

    # 4. Save clean checkpoint (`config.json` + `vocab.json` + weights) and verify exact reload round-trip
    vocab = build_synthetic_vocab(cfg.vocab_size)
    tmp_ctx = None
    if output_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="chime_ios_4l_selftest_")
        save_dir = Path(tmp_ctx.name)
    else:
        save_dir = output_dir

    try:
        weights_path = save_clean_checkpoint(
            model=model,
            output_dir=save_dir,
            vocab=vocab,
            training_meta={"mode": "self_test", "budget": budget, "val_metrics": val_metrics},
        )
        assert (save_dir / "config.json").is_file()
        assert (save_dir / "vocab.json").is_file()
        assert weights_path.is_file()

        reloaded, reloaded_cfg = load_checkpoint(save_dir)
        assert reloaded_cfg == cfg
        model.eval()
        reloaded.eval()
        with torch.no_grad():
            probe_ids = val_data["input_ids"][:1, :8]
            out_a = model(probe_ids)
            out_b = reloaded(probe_ids)
            max_abs_diff = float((out_a - out_b).abs().max().item())
        assert max_abs_diff == 0.0, f"Reload parity mismatch: max_abs_diff={max_abs_diff}"
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    report = {
        "status": "PASS",
        "model": MODEL_ARCH_NAME,
        "exact_unique_params": actual_unique_params,
        "coreml_materialized_untied_params": budget["coreml_materialized_untied_params"],
        "projected_q4_mlmodelc_tied_mb": budget["projected_q4_tied_mb"],
        "projected_q4_mlmodelc_mb": budget["projected_q4_coreml_mb"],
        "kv_cache_shape": budget["kv_cache_shape"],
        "kv_cache_per_tensor_kb": budget["kv_cache_per_tensor_kb"],
        "kv_cache_total_kb": budget["kv_cache_total_kb"],
        "hygiene": hygiene,
        "step_metrics": metrics,
        "grad_norm": round(grad_norm, 5),
        "val_metrics": {k: round(v, 5) if isinstance(v, float) else v for k, v in val_metrics.items()},
        "reload_max_abs_diff": max_abs_diff,
        "saved_dir": str(output_dir) if output_dir is not None else "<tempdir-verified-and-cleaned>",
    }
    print("=== Chime-iOS-4L Self-Test Report ===")
    print(f"Unique parameters (tied embed/lm_head) : {actual_unique_params:,}")
    print(f"CoreML materialized params (untied)    : {budget['coreml_materialized_untied_params']:,}")
    print(
        f"Projected 4-bit .mlmodelc size         : ~{budget['projected_q4_tied_mb']:.2f} MB (shared head) / "
        f"~{budget['projected_q4_coreml_mb']:.2f} MB (untied head, target ~8.5–9.5 MB)"
    )
    print(
        f"iOS 18 MLState KV cache (fp16)         : {budget['kv_cache_shape']} = "
        f"{budget['kv_cache_per_tensor_kb']:.1f} KB/tensor ({budget['kv_cache_total_kb']:.1f} KB K+V)"
    )
    print(f"Dry-run KD loss={metrics['loss']:.4f} (KL={metrics['kl_loss']:.4f}, CE={metrics['ce_loss']:.4f})")
    print(f"Reload round-trip max_abs_diff         : {max_abs_diff:.1e}")
    print(json.dumps(report, indent=2))
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill Chime-iOS-4L Micro-SNLM for CoreML ANE reranking.")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic CPU forward/KD/backward/export dry-run.")
    parser.add_argument("--self-test", action="store_true", help="Alias for --dry-run full Gate-3 self-test.")
    parser.add_argument("--smoke-test", action="store_true", help="Alias for --self-test (ml-training Gate 3).")
    parser.add_argument("--train-cache", type=Path, default=None, help="Path to cached train teacher targets (.pt/.npz).")
    parser.add_argument("--val-cache", type=Path, default=None, help="Path to cached holdout teacher targets (.pt/.npz).")
    parser.add_argument("--vocab-json", type=Path, default=None, help="Path to 16,384-token vocab.json.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for checkpoints & metadata.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha-kl", type=float, default=0.85)
    parser.add_argument("--alpha-ce", type=float, default=0.15)
    parser.add_argument("--lambda-logz", type=float, default=0.01)
    parser.add_argument("--max-position-embeddings", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument("--bf16", action="store_true", help="Use BF16 autocast on CUDA.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from an existing Chime-iOS-4L checkpoint dir.")
    return parser.parse_args(argv)


def resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.dry_run or args.self_test or args.smoke_test:
        run_self_test(output_dir=args.output_dir)
        return 0

    if args.train_cache is None or args.val_cache is None:
        raise SystemExit("Provide --train-cache and --val-cache, or run with --dry-run / --self-test.")

    out_dir = args.output_dir or Path("checkpoints/chime_ios_4l")
    device = resolve_device(args.device)
    use_bf16 = bool(args.bf16 and device.type == "cuda")

    if args.resume is not None:
        model, cfg = load_checkpoint(args.resume)
    else:
        cfg = ChimeIOS4LConfig(max_position_embeddings=args.max_position_embeddings)
        cfg.validate()
        model = ChimeIOS4LForCausalLM(cfg)

    vocab = (
        json.loads(args.vocab_json.read_text(encoding="utf-8"))
        if args.vocab_json is not None and args.vocab_json.is_file()
        else build_synthetic_vocab(cfg.vocab_size)
    )
    train_data = load_cache_shard(args.train_cache)
    val_data = load_cache_shard(args.val_cache)

    summary = train_distillation(
        model=model,
        train_data=train_data,
        val_data=val_data,
        vocab=vocab,
        output_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        temperature=args.temperature,
        alpha_kl=args.alpha_kl,
        alpha_ce=args.alpha_ce,
        lambda_logz=args.lambda_logz,
        seed=args.seed,
        device=device,
        use_bf16=use_bf16,
    )
    print(f"[DONE] Best epoch={summary['best_epoch']} val_loss={summary['best_val_loss']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
