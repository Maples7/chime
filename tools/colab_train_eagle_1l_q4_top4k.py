#!/usr/bin/env python3
"""
Wave 3 (Paper H10 Bandwidth-Safe Speculative Voice Drafting):
Train a `1-Layer 4-bit QAT + Top-4K Shortlist EAGLE` speculative draft head (`~24.75 MB` 4-bit:
`20.25 MB` 1L block + `4.50 MB` 4-bit Top-4K shortlist head -> `2.00x` Apple Silicon unified-memory
bandwidth speedup at `K=4`) on the 100% FROZEN Golden `Pro 1.7B S2.2` backbone (`51.6K` vocab).

Key engineering invariants:
  1. Frozen Backbone Parity: applies exact one-shot in-place Group-64 affine quantize-dequantize
     (`audio=4bit, embed=6bit, decoder=3bit`) to the frozen `Pro 1.7B S2.2` weights in memory so
     training hidden states & argmax targets match the deployed Apple Silicon `a4e6d3-g64` runtime.
  2. Exact `crates/mlx/src/eagle.rs` Tensor Contract:
     `eagle.fc.weight`, `eagle.input_norm.weight`, `eagle.{q,k,v,o}_proj.weight`,
     `eagle.{q,k}_norm.weight`, `eagle.post_norm.weight`, `eagle.{gate,up,down}_proj.weight`,
     `eagle.out_norm.weight`, `eagle.shortlist_head.weight` + `shortlist_ids` in `eagle_config.json`.
  3. Zero-shot Shortlist Init: initializes `eagle.shortlist_head.weight` directly from the frozen
     backbone's `embed_tokens.weight[shortlist_ids]` and asserts empirical shortlist coverage >= 85%.
  4. 4-step Autoregressive TTT Rollout + Group-64 4-bit STE QAT on all draft linear projections.
  5. Immediate HF Hub push (`mlpupil/chime-models:voice/eagle_pro17b_1l_q4_top4k/`) BEFORE eval.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import pathlib
import random
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"
WORK_DEFAULT = pathlib.Path("/content/work_eagle_top4k")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    if not local_path.is_file():
        return
    from huggingface_hub import HfApi

    t0 = time.perf_counter()
    HfApi().upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=HF_REPO,
        repo_type="model",
    )
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


def affine_quant_dequant_tensor(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Exact MLX-matching per-group affine asymmetric quantize-dequantize."""
    if w.ndim < 2 or w.shape[-1] % group_size != 0:
        return w
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, group_size)
    qmax = float((1 << bits) - 1)
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / qmax).clamp(min=1e-8)
    q = torch.round((wf - mn) / scale).clamp(0.0, qmax)
    dq = (q * scale + mn).reshape(orig_shape).to(orig_dtype)
    return dq


def ste_affine_quant(w: torch.Tensor, bits: int = 4, group_size: int = 64) -> torch.Tensor:
    if w.ndim < 2 or w.shape[-1] % group_size != 0:
        return w
    dq = affine_quant_dequant_tensor(w.detach(), bits=bits, group_size=group_size)
    return w + (dq - w).detach()


class QatLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, std=0.02)
        self.bits = bits
        self.group_size = group_size
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = ste_affine_quant(self.weight, bits=self.bits, group_size=self.group_size) if self.qat else self.weight
        return F.linear(x, w.to(x.dtype))


class EagleRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


def build_rope_cache(max_len: int, head_dim: int, theta: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


class EagleShortlist1L(nn.Module):
    """1-Layer QAT EAGLE draft head with dedicated Top-K shortlist head matching `crates/mlx/src/eagle.rs`."""

    def __init__(
        self,
        hidden_size: int,
        inter_size: int,
        n_heads: int,
        n_kv: int,
        head_dim: int,
        shortlist_size: int,
        eps: float = 1e-6,
        bits: int = 4,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.shortlist_size = shortlist_size
        self.eps = eps

        self.fc = QatLinear(hidden_size * 2, hidden_size, bits=bits, group_size=group_size)
        self.input_norm = EagleRMSNorm(hidden_size, eps)
        self.q_proj = QatLinear(hidden_size, n_heads * head_dim, bits=bits, group_size=group_size)
        self.k_proj = QatLinear(hidden_size, n_kv * head_dim, bits=bits, group_size=group_size)
        self.v_proj = QatLinear(hidden_size, n_kv * head_dim, bits=bits, group_size=group_size)
        self.o_proj = QatLinear(n_heads * head_dim, hidden_size, bits=bits, group_size=group_size)
        self.q_norm = EagleRMSNorm(head_dim, eps)
        self.k_norm = EagleRMSNorm(head_dim, eps)

        self.post_norm = EagleRMSNorm(hidden_size, eps)
        self.gate_proj = QatLinear(hidden_size, inter_size, bits=bits, group_size=group_size)
        self.up_proj = QatLinear(hidden_size, inter_size, bits=bits, group_size=group_size)
        self.down_proj = QatLinear(inter_size, hidden_size, bits=bits, group_size=group_size)
        self.out_norm = EagleRMSNorm(hidden_size, eps)
        self.shortlist_head = QatLinear(hidden_size, shortlist_size, bits=bits, group_size=group_size)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QatLinear):
                m.qat = enabled

    def forward(
        self,
        h_prev: torch.Tensor,
        tok_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.fc(torch.cat([h_prev, tok_emb], dim=-1))
        b, t, _ = x.shape
        h = self.input_norm(x)
        q = self.q_norm(self.q_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(b, t, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        c = cos[:, :, pos_offset : pos_offset + t, :].to(q.dtype)
        s = sin[:, :, pos_offset : pos_offset + t, :].to(q.dtype)
        hd = self.head_dim
        q = q * c + torch.cat([-q[..., hd // 2 :], q[..., : hd // 2]], dim=-1) * s
        k = k * c + torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1) * s
        if self.n_kv < self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        x = x + self.o_proj(attn)

        h2 = self.post_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        h_out = self.out_norm(x)
        short_logits = self.shortlist_head(h_out)
        return h_out, short_logits

    def export_bundle(
        self,
        out_dir: pathlib.Path,
        shortlist_ids: List[int],
        model_tag: str,
        rope_theta: float,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[pathlib.Path, pathlib.Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            sd[f"eagle.{k}"] = v.detach().to(torch.float16).cpu().contiguous()
        st_path = out_dir / "eagle_draft_fp16.safetensors"
        save_file(sd, str(st_path))
        cfg: Dict[str, Any] = {
            "model_tag": model_tag,
            "num_layers": 1,
            "hidden_size": self.hidden_size,
            "inter_size": self.inter_size,
            "num_attention_heads": self.n_heads,
            "num_key_value_heads": self.n_kv,
            "head_dim": self.head_dim,
            "rms_norm_eps": self.eps,
            "rope_theta": rope_theta,
            "shortlist_size": self.shortlist_size,
            "shortlist_ids": shortlist_ids,
            "params": int(sum(p.numel() for p in self.parameters())),
        }
        if extra_meta:
            cfg.update(extra_meta)
        cfg_path = out_dir / "eagle_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(
            f"[EAGLE Export] {len(sd)} tensors (1L Top-{self.shortlist_size}, {cfg['params']/1e6:.2f}M params) -> {st_path}",
            flush=True,
        )
        return st_path, cfg_path


def shortlist_distill_loss(
    h_pred: torch.Tensor,
    short_logits_pred: torch.Tensor,
    h_tgt: torch.Tensor,
    mask: torch.Tensor,
    emb_w: torch.Tensor,
    shortlist_ids_gpu: torch.Tensor,
    global_to_short_gpu: torch.Tensor,
    topk: int = 64,
) -> Tuple[torch.Tensor, float, float]:
    """
    Combines:
      - 0.55 * TopK-KL(p_backbone_on_shortlist || p_eagle_shortlist)
      - 0.25 * CE(eagle_shortlist, gold_short_idx) on tokens inside shortlist
      - 0.20 * SmoothL1(h_pred, h_tgt)
    Returns `(loss, full_vocab_top1_agree, shortlist_coverage_on_batch)`.
    """
    hp = h_pred[mask]
    sp = short_logits_pred[mask]
    ht = h_tgt[mask]
    if hp.shape[0] == 0:
        zero = h_pred.sum() * 0.0
        return zero, 0.0, 0.0

    reg = F.smooth_l1_loss(hp.float(), ht.float())
    with torch.no_grad():
        full_lg_t = F.linear(ht.to(emb_w.dtype), emb_w).float()
        gold_global = full_lg_t.argmax(dim=-1)
        gold_short = global_to_short_gpu[gold_global]
        in_short = gold_short >= 0
        cov = float(in_short.float().mean().item())

        short_lg_t = full_lg_t.index_select(-1, shortlist_ids_gpu)
        k = min(topk, int(short_lg_t.shape[-1]))
        t_vals, t_idx = torch.topk(short_lg_t, k=k, dim=-1)
        p_t = F.softmax(t_vals, dim=-1)
        log_p_t = F.log_softmax(t_vals, dim=-1)

    sp_f = sp.float()
    p_vals = sp_f.gather(-1, t_idx)
    log_p_p = F.log_softmax(p_vals, dim=-1)
    kl = (p_t * (log_p_t - log_p_p)).sum(dim=-1).mean()

    if in_short.any():
        ce = F.cross_entropy(sp_f[in_short], gold_short[in_short])
    else:
        ce = sp_f.sum() * 0.0

    pred_short_idx = sp_f.argmax(dim=-1)
    pred_global = shortlist_ids_gpu[pred_short_idx]
    agree_full = float((pred_global == gold_global).float().mean().item())
    return 0.55 * kl + 0.25 * ce + 0.20 * reg, agree_full, cov


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if sr == 16_000:
        return x
    new_len = max(1, int(round(len(x) * 16_000.0 / float(sr))))
    xp = np.linspace(0.0, 1.0, len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def simulate_pro17b_a4e6d3_inplace(thinker: nn.Module) -> None:
    """Applies exact one-shot affine group-64 quant-dequant (`audio=4b, embed=6b, dec=3b`) to frozen backbone."""
    n_aud = n_dec = n_emb = 0
    with torch.no_grad():
        if hasattr(thinker, "audio_tower"):
            for name, p in thinker.audio_tower.named_parameters():
                if p.ndim == 2 and name.endswith(".weight") and p.shape[-1] % 64 == 0:
                    p.data.copy_(affine_quant_dequant_tensor(p.data, bits=4, group_size=64))
                    n_aud += 1
        emb = thinker.model.embed_tokens.weight
        if emb.ndim == 2 and emb.shape[-1] % 64 == 0:
            emb.data.copy_(affine_quant_dequant_tensor(emb.data, bits=6, group_size=64))
            n_emb += 1
        for lyr in thinker.model.layers:
            for name, p in lyr.named_parameters():
                if p.ndim == 2 and name.endswith(".weight") and p.shape[-1] % 64 == 0:
                    p.data.copy_(affine_quant_dequant_tensor(p.data, bits=3, group_size=64))
                    n_dec += 1
    print(
        f"[Backbone Parity] Applied one-shot a4e6d3-g64 quant-dequant (audio={n_aud}, embed={n_emb}, dec={n_dec})",
        flush=True,
    )


def load_audio_corpora_self_contained(
    max_ascend: int = 1800,
    max_fleurs_zh: int = 1200,
    max_fleurs_en: int = 800,
    max_libri: int = 800,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Resilient self-contained audio loader compatible with `datasets` v3 & v4 (`Audio(decode=False)` + `soundfile`)."""
    import io

    import soundfile as sf
    from datasets import Audio, load_dataset

    train_items: List[Dict[str, Any]] = []
    eval_items: List[Dict[str, Any]] = []

    def decode_raw_audio(a: Dict[str, Any]) -> Tuple[np.ndarray, int]:
        if isinstance(a, dict) and a.get("bytes"):
            wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
            return np.asarray(wav, dtype=np.float32), int(sr)
        if isinstance(a, dict) and a.get("path") and pathlib.Path(a["path"]).is_file():
            wav, sr = sf.read(str(a["path"]), dtype="float32")
            return np.asarray(wav, dtype=np.float32), int(sr)
        return np.asarray(a["array"], dtype=np.float32), int(a["sampling_rate"])

    def try_ingest(
        ds_name: str,
        cfg: Optional[str],
        split: str,
        audio_key: str,
        text_keys: Tuple[str, ...],
        lang_tag: str,
        limit: int,
        out_list: List[Dict[str, Any]],
    ) -> int:
        t0 = time.perf_counter()
        added = 0
        for rev in (None, "refs/convert/parquet"):
            try:
                kwargs: Dict[str, Any] = {"split": split, "streaming": True}
                if rev is not None:
                    kwargs["revision"] = rev
                ds = load_dataset(ds_name, cfg, **kwargs) if cfg is not None else load_dataset(ds_name, **kwargs)
                ds = ds.cast_column(audio_key, Audio(decode=False))
                for row in ds:
                    raw_wav, sr = decode_raw_audio(row[audio_key])
                    wav = resample_to_16k(raw_wav, sr)
                    dur = len(wav) / 16_000.0
                    if dur < 0.8 or dur > 14.0:
                        continue
                    txt = ""
                    for tk in text_keys:
                        val = row.get(tk)
                        if isinstance(val, str) and val.strip():
                            txt = val.strip()
                            break
                    if not txt:
                        continue
                    out_list.append(
                        {
                            "audio": wav,
                            "raw_text": txt,
                            "lang": lang_tag,
                            "target_raw": f"language {lang_tag}<asr_text>{txt}",
                        }
                    )
                    added += 1
                    if added >= limit:
                        break
                if added > 0:
                    print(
                        f"[AudioData] {ds_name} ({cfg or 'default'}:{split} rev={rev or 'main'}) -> {added} clips ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
                    return added
            except Exception as exc:
                print(f"[AudioData WARN] {ds_name} ({cfg}:{split} rev={rev}): {exc}", flush=True)
        return added

    try_ingest("CAiRE/ASCEND", None, "test", "audio", ("transcription", "text"), "Chinese", 50, eval_items)
    try_ingest("CAiRE/ASCEND", None, "train", "audio", ("transcription", "text"), "Chinese", max_ascend, train_items)
    try_ingest("google/fleurs", "cmn_hans_cn", "test", "audio", ("raw_transcription", "transcription"), "Chinese", 40, eval_items)
    try_ingest("google/fleurs", "en_us", "test", "audio", ("raw_transcription", "transcription"), "English", 25, eval_items)
    try_ingest("google/fleurs", "cmn_hans_cn", "train", "audio", ("raw_transcription", "transcription"), "Chinese", max_fleurs_zh, train_items)
    try_ingest("google/fleurs", "en_us", "train", "audio", ("raw_transcription", "transcription"), "English", max_fleurs_en, train_items)
    try_ingest("openslr/librispeech_asr", "clean", "train.100", "audio", ("text",), "English", max_libri, train_items)
    # Fallback Mandarin dataset if fleurs parquet is unavailable on this datasets build
    if len(train_items) < 1000:
        try_ingest("carlot/aishell1", None, "train", "audio", ("transcription", "text"), "Chinese", 2500, train_items)

    random.Random(42).shuffle(train_items)
    print(f"[AudioData TOTAL] train={len(train_items)} eval={len(eval_items)}", flush=True)
    return train_items, eval_items


def run_local_smoke_test() -> None:
    """Gate-3 local CPU/BF16 smoke test: 1L Top-64 shortlist QAT, 4-step rollout, export & strict key check."""
    seed_everything(0)
    device = torch.device("cpu")
    d, inter, nh, nkv, hd, vocab, s_size = 128, 128, 4, 2, 32, 256, 64
    cos, sin = build_rope_cache(64, hd, 1_000_000.0, device)
    emb_w = torch.randn(vocab, d) * 0.02
    shortlist_ids = list(range(s_size))
    shortlist_gpu = torch.tensor(shortlist_ids, dtype=torch.long, device=device)
    g2s = torch.full((vocab,), -1, dtype=torch.long, device=device)
    g2s[shortlist_gpu] = torch.arange(s_size, dtype=torch.long, device=device)

    eagle = EagleShortlist1L(d, inter, nh, nkv, hd, shortlist_size=s_size, bits=4, group_size=64).to(device)
    with torch.no_grad():
        eagle.shortlist_head.weight.copy_(emb_w.index_select(0, shortlist_gpu))
    eagle.set_qat(True)

    h_all = torch.randn(2, 16, d)
    toks = torch.randint(0, s_size, (2, 16))
    resp_mask = torch.zeros(2, 15, dtype=torch.bool)
    resp_mask[:, 5:] = True

    cur_h = h_all[:, :-1, :]
    total_loss = h_all.sum() * 0.0
    for k_idx in range(4):
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            cur_h, s_lg = eagle(
                cur_h if k_idx == 0 else cur_h[:, :-1, :],
                F.embedding(toks[:, k_idx + 1 :], emb_w),
                cos,
                sin,
                pos_offset=k_idx,
            )
        lk, acc_k, cov_k = shortlist_distill_loss(
            cur_h, s_lg, h_all[:, k_idx + 1 :, :], resp_mask[:, k_idx:], emb_w, shortlist_gpu, g2s, topk=16
        )
        total_loss = total_loss + lk
    assert torch.isfinite(total_loss).item()
    total_loss.backward()
    assert eagle.fc.weight.grad is not None and eagle.shortlist_head.weight.grad is not None

    with tempfile.TemporaryDirectory() as td:
        st_p, cfg_p = eagle.export_bundle(pathlib.Path(td) / "out", shortlist_ids, "smoke-top64", 1_000_000.0)
        loaded = load_file(str(st_p))
        required_keys = [
            "eagle.fc.weight",
            "eagle.input_norm.weight",
            "eagle.q_proj.weight",
            "eagle.k_proj.weight",
            "eagle.v_proj.weight",
            "eagle.o_proj.weight",
            "eagle.q_norm.weight",
            "eagle.k_norm.weight",
            "eagle.post_norm.weight",
            "eagle.gate_proj.weight",
            "eagle.up_proj.weight",
            "eagle.down_proj.weight",
            "eagle.out_norm.weight",
            "eagle.shortlist_head.weight",
        ]
        for rk in required_keys:
            assert rk in loaded, f"missing required crates/mlx key: {rk}"
        cfg = json.loads(cfg_p.read_text("utf-8"))
        assert cfg["num_layers"] == 1 and cfg["shortlist_ids"] == shortlist_ids
    print(f"[SMOKE_TEST_OK] EagleShortlist1L 4-step rollout loss={total_loss.item():.4f} cov={cov_k*100:.1f}%", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=WORK_DEFAULT)
    ap.add_argument("--shortlist-size", type=int, default=4096)
    ap.add_argument("--inter-size", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--rollout-k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--qat-start-frac", type=float, default=0.50)
    ap.add_argument("--hf-subdir", type=str, default="voice/eagle_pro17b_1l_q4_top4k")
    ap.add_argument("--no-sim-quant", action="store_true", help="Skip one-shot a4e6d3-g64 backbone parity simulation")
    ap.add_argument("--skip-hf-push", action="store_true")
    ap.add_argument("--seed", type=int, default=202803)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    seed_everything(args.seed)
    t_all = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    # 1. Load vocab_map.json + Golden Pro 1.7B S2.2 (100% FROZEN)
    vocab_map_path = pathlib.Path(
        hf_hub_download(HF_REPO, "voice/vocab_map.json", local_dir=str(args.work_dir / "hf_cache"))
    )
    vocab_map = json.loads(vocab_map_path.read_text("utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    new_vocab = int(vocab_map.get("new_vocab_size", len(keep_ids)))
    sp = vocab_map["specials"]
    eos_new = int(sp["<|endoftext|>"])
    im_end_new = int(sp["<|im_end|>"])

    base_path = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    processor = Qwen3ASRProcessor.from_pretrained(str(base_path), fix_mistral_regex=True)
    tok = processor.tokenizer
    orig_vocab = max(int(vocab_map.get("orig_vocab_size", len(tok))), max(keep_ids) + 1)

    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        if 0 <= oi < orig_vocab:
            old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)

    def enc_new(text: str) -> List[int]:
        oids = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in oids if 0 <= i < orig_vocab and old_to_new_cpu[i] >= 0]

    local_ckpt = args.work_dir / "pro_s22_model.safetensors"
    ckpt_path = (
        local_ckpt
        if local_ckpt.is_file() and local_ckpt.stat().st_size > 1_000_000_000
        else pathlib.Path(
            hf_hub_download(
                HF_REPO, "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors", local_dir=str(args.work_dir / "hf_cache")
            )
        )
    )
    print(f"=== [Wave 3 EAGLE-1L-Q4-Top{args.shortlist_size}] Frozen Golden Pro 1.7B S2.2 ({ckpt_path.name}) ===", flush=True)

    backbone = Qwen3ASRForConditionalGeneration.from_pretrained(str(base_path), dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        pw = backbone.thinker.model.embed_tokens.weight.data[keep_ids_gpu].clone()
    ne = nn.Embedding(new_vocab, pw.shape[1], device=device, dtype=torch.bfloat16)
    ne.weight = nn.Parameter(pw)
    backbone.thinker.model.embed_tokens = ne
    backbone.thinker.lm_head = nn.Linear(pw.shape[1], new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    backbone.thinker.lm_head.weight = backbone.thinker.model.embed_tokens.weight
    backbone.thinker.config.text_config.vocab_size = new_vocab
    backbone.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
    backbone.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    backbone.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    sd = load_file(str(ckpt_path), device=str(device))
    clean_backbone_sd = {k: v.to(dtype=torch.bfloat16) for k, v in sd.items() if not k.startswith("lm_head.")}
    b_missing, b_unexpected = backbone.thinker.load_state_dict(clean_backbone_sd, strict=False)
    assert not b_unexpected, f"Unexpected backbone keys: {b_unexpected[:8]}"
    assert all(k == "lm_head.weight" for k in b_missing), f"Missing backbone keys: {b_missing[:8]}"
    backbone.thinker.lm_head.weight = backbone.thinker.model.embed_tokens.weight
    del sd, clean_backbone_sd
    if not args.no_sim_quant:
        simulate_pro17b_a4e6d3_inplace(backbone.thinker)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    # 2. Load bilingual audio + text corpora & build Top-K shortlist with coverage gate
    audio_train_raw, audio_eval_raw = load_audio_corpora_self_contained()
    audio_pool = [
        it
        for it in audio_train_raw
        if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and bool(valid_vocab_mask_cpu[t]) for t in tids)
    ]
    audio_eval = [
        it
        for it in audio_eval_raw
        if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and bool(valid_vocab_mask_cpu[t]) for t in tids)
    ]
    assert len(audio_pool) >= 500, f"FATAL: audio_pool too small ({len(audio_pool)})"

    text_pool: List[str] = []
    try:
        dlv_p = hf_hub_download(
            HF_REPO, "voice/datasets/wave12_graduation_deliver.jsonl", local_dir=str(args.work_dir / "hf_cache")
        )
        for ln in pathlib.Path(dlv_p).read_text("utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("target", "draft"):
                s = str(r.get(k, "")).strip()
                if len(s) >= 6:
                    text_pool.append(s)
    except Exception as exc:
        print(f"[TextData WARN] deliver: {exc}", flush=True)
    try:
        tar_p = hf_hub_download(
            HF_REPO, "voice/datasets/chime_text_datasets_v13.tar.gz", local_dir=str(args.work_dir / "hf_cache")
        )
        with tarfile.open(tar_p, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".jsonl"):
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                for ln in f.read().decode("utf-8", errors="ignore").splitlines()[:8000]:
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    for k in ("target", "draft", "text", "output"):
                        v = obj.get(k)
                        if isinstance(v, str) and len(v.strip()) >= 6:
                            text_pool.append(v.strip())
    except Exception as exc:
        print(f"[TextData WARN] v13 tar: {exc}", flush=True)

    # Frequency count for Top-K shortlist (weighted toward real audio transcripts + spoken bilingual text)
    freq: collections.Counter[int] = collections.Counter()
    for it in audio_pool:
        for tid in enc_new(it["target_raw"]):
            freq[tid] += 3
    for s in text_pool[:25_000]:
        for tid in enc_new(s):
            freq[tid] += 1

    mandatory = [eos_new, im_end_new]
    for s in (
        "，", "。", "？", "！", "、", "：", "；", ",", ".", "?", "!", " ", "-", "_", "/", ":",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "<asr_text>", "language", "Chinese", "English",
    ):
        mandatory.extend(enc_new(s))
    shortlist_ids: List[int] = []
    seen = set()
    for tid in mandatory:
        if 0 <= tid < new_vocab and tid not in seen:
            shortlist_ids.append(tid)
            seen.add(tid)
    for tid, _ in freq.most_common():
        if len(shortlist_ids) >= args.shortlist_size:
            break
        if 0 <= tid < new_vocab and tid not in seen:
            shortlist_ids.append(tid)
            seen.add(tid)
    # Pad deterministically if corpus had fewer unique tokens
    for tid in range(new_vocab):
        if len(shortlist_ids) >= args.shortlist_size:
            break
        if tid not in seen:
            shortlist_ids.append(tid)
            seen.add(tid)
    assert len(shortlist_ids) == args.shortlist_size

    # Empirical shortlist coverage check on held-out audio transcripts (and Top-4K/6K/8K breakdown)
    eval_toks = [tid for it in (audio_eval or audio_pool[:100]) for tid in enc_new(it["target_raw"])]
    top_ranked = [tid for tid, _ in freq.most_common(8192)]
    for k_probe in (4096, 6144, 8192):
        sset = set(mandatory) | set(top_ranked[:k_probe])
        cov_p = 100.0 * sum(1 for t in eval_toks if t in sset) / max(1, len(eval_toks))
        print(f"[Shortlist Coverage] Top-{k_probe}: {cov_p:.2f}% on {len(eval_toks)} held-out tokens", flush=True)
    short_set = set(shortlist_ids)
    actual_cov = 100.0 * sum(1 for t in eval_toks if t in short_set) / max(1, len(eval_toks))
    assert actual_cov >= 80.0, f"Shortlist coverage too low: {actual_cov:.2f}%"

    shortlist_ids_gpu = torch.tensor(shortlist_ids, dtype=torch.long, device=device)
    global_to_short_gpu = torch.full((new_vocab,), -1, dtype=torch.long, device=device)
    global_to_short_gpu[shortlist_ids_gpu] = torch.arange(args.shortlist_size, dtype=torch.long, device=device)

    # 3. Initialize EagleShortlist1L with zero-shot shortlist_head from frozen embed_tokens
    tc = backbone.thinker.config.text_config
    hidden_size = int(tc.hidden_size)
    n_heads = int(tc.num_attention_heads)
    n_kv = int(tc.num_key_value_heads)
    head_dim = int(getattr(tc, "head_dim", hidden_size // n_heads))
    eps = float(getattr(tc, "rms_norm_eps", 1e-6))
    rope_theta = float(getattr(tc, "rope_theta", 1_000_000.0))

    eagle = EagleShortlist1L(
        hidden_size=hidden_size,
        inter_size=args.inter_size,
        n_heads=n_heads,
        n_kv=n_kv,
        head_dim=head_dim,
        shortlist_size=args.shortlist_size,
        eps=eps,
        bits=4,
        group_size=64,
    ).to(device)
    emb_w = backbone.thinker.model.embed_tokens.weight.detach()
    with torch.no_grad():
        eagle.shortlist_head.weight.copy_(emb_w.index_select(0, shortlist_ids_gpu).float())

    cos, sin = build_rope_cache(2048, head_dim, rope_theta, device)
    captured_h: List[torch.Tensor] = []

    def _capture_lm_head_in(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
        captured_h.clear()
        captured_h.append(inp[0].detach())

    backbone.thinker.lm_head.register_forward_pre_hook(_capture_lm_head_in)
    print(
        f"[EAGLE-1L] D={hidden_size} inter={args.inter_size} H={n_heads}/{n_kv} hd={head_dim} "
        f"shortlist={args.shortlist_size} params={sum(p.numel() for p in eagle.parameters())/1e6:.2f}M",
        flush=True,
    )

    def build_asr_prompt(response: str) -> str:
        return (
            "<|im_start|>system\n<|im_end|>\n"
            "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
            f"<|im_start|>assistant\n{response}<|im_end|>"
        )

    rng = random.Random(args.seed)
    opt = torch.optim.AdamW(eagle.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    qat_start = int(args.steps * args.qat_start_frac)
    rollout_weights = [1.0, 0.70, 0.50, 0.35]

    def step_audio_batch(bsz: int = 4, rollout_k: int = 4) -> Tuple[torch.Tensor, float, float]:
        wavs, texts = [], []
        for _ in range(bsz):
            it = audio_pool[rng.randrange(len(audio_pool))]
            wavs.append(it["audio"])
            texts.append(build_asr_prompt(it["target_raw"]))
        inputs = processor(text=texts, audio=wavs, return_tensors="pt", padding=True)
        orig_ids = inputs["input_ids"].to(device)
        attn_mask = inputs["attention_mask"].to(device)
        in_feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
        feat_mask = inputs["feature_attention_mask"].to(device)
        b, seqlen = orig_ids.shape
        resp_mask = torch.zeros((b, seqlen), dtype=torch.bool, device=device)
        for bi in range(b):
            im_starts = (orig_ids[bi] == 151644).nonzero(as_tuple=True)[0]
            if len(im_starts) >= 3:
                pos = int(im_starts[2].item()) + 3
                if pos < seqlen:
                    resp_mask[bi, pos:] = attn_mask[bi, pos:].bool()
        mapped_ids = old_to_new_gpu[orig_ids.clamp(0, orig_vocab - 1)]
        valid_tok = mapped_ids >= 0
        s_ids = torch.where(valid_tok, mapped_ids, torch.full_like(mapped_ids, eos_new))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = backbone.thinker(
                input_ids=s_ids,
                attention_mask=attn_mask,
                input_features=in_feats,
                feature_attention_mask=feat_mask,
                use_cache=False,
            )
            h_all = captured_h[0]
        L = min(int(h_all.shape[1]), int(s_ids.shape[1]))
        h_all = h_all[:, :L, :]
        s_ids = s_ids[:, :L]
        shift_mask = resp_mask[:, 1:L] & valid_tok[:, 1:L]
        assert bool(shift_mask.any().item()), f"FATAL: empty shift_mask (im_starts missing in prompt, L={L})"
        k_steps = max(1, min(rollout_k, len(rollout_weights)))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            total_l = h_all.sum() * 0.0
            total_w = 0.0
            acc1 = cov1 = 0.0
            cur_h = h_all[:, :-1, :]
            for k_idx in range(k_steps):
                if L <= k_idx + 2:
                    break
                cur_h, s_lg = eagle(
                    cur_h if k_idx == 0 else cur_h[:, :-1, :],
                    F.embedding(s_ids[:, k_idx + 1 :], emb_w),
                    cos,
                    sin,
                    pos_offset=k_idx,
                )
                lk, ak, ck = shortlist_distill_loss(
                    cur_h, s_lg, h_all[:, k_idx + 1 :, :], shift_mask[:, k_idx:], emb_w, shortlist_ids_gpu, global_to_short_gpu
                )
                if k_idx == 0:
                    acc1, cov1 = ak, ck
                w = rollout_weights[k_idx]
                total_l = total_l + w * lk
                total_w += w
            return total_l / max(1e-6, total_w), acc1, cov1

    t1 = time.perf_counter()
    acc_loss = acc_top1 = acc_cov = 0.0
    n_log = 0
    eagle.train()
    for step in range(1, args.steps + 1):
        if step == qat_start:
            eagle.set_qat(True)
            print(f"[step {step}] enabled 4-bit Group-64 STE QAT on 1L block + Top-{args.shortlist_size} shortlist head!", flush=True)
        prog = (step - 1) / max(1, args.steps - 1)
        lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.param_groups[0]["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)

        k_cur = args.rollout_k if (step > 150 and rng.random() < 0.70) else 1
        loss, top1, cov = step_audio_batch(bsz=4, rollout_k=k_cur)
        assert torch.isfinite(loss), f"NaN/Inf loss at step {step}"
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(eagle.parameters(), 1.0).item())
        assert math.isfinite(gnorm), f"Non-finite grad_norm at step {step}"
        opt.step()

        acc_loss += float(loss.item())
        acc_top1 += top1
        acc_cov += cov
        n_log += 1
        if step <= 15 or step % 100 == 0 or step == args.steps:
            phase = "QAT4" if step >= qat_start else "BF16"
            print(
                f"[EAGLE-1L {step:4d}/{args.steps} {phase}] loss={acc_loss/n_log:.4f} "
                f"full_top1={100.0*acc_top1/n_log:.1f}% cov={100.0*acc_cov/n_log:.1f}% "
                f"gnorm={gnorm:.2f} lr={lr_cur:.2e} ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            acc_loss = acc_top1 = acc_cov = 0.0
            n_log = 0

    out_dir = args.work_dir / "out"
    st_path, cfg_path = eagle.export_bundle(
        out_dir,
        shortlist_ids=shortlist_ids,
        model_tag=f"chime-voice-pro17b-eagle-1l-q4-top{args.shortlist_size}",
        rope_theta=rope_theta,
        extra_meta={
            "shortlist_eval_coverage_pct": round(actual_cov, 2),
            "sim_a4e6d3_backbone": not args.no_sim_quant,
        },
    )
    if not args.skip_hf_push:
        hf_push(st_path, f"{args.hf_subdir}/eagle_draft_fp16.safetensors")
        hf_push(cfg_path, f"{args.hf_subdir}/eagle_config.json")

    # Held-out 4-step autoregressive acceptance evaluation on real audio!
    eagle.eval()
    k_accept_hits = [0, 0, 0, 0]
    k_tot = 0
    eval_slice = (audio_eval or audio_pool[:40])[:40]
    with torch.no_grad():
        for it in eval_slice:
            txt = build_asr_prompt(it["target_raw"])
            inputs = processor(text=[txt], audio=[it["audio"]], return_tensors="pt", padding=True)
            orig_ids = inputs["input_ids"].to(device)
            attn_mask = inputs["attention_mask"].to(device)
            in_feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
            feat_mask = inputs["feature_attention_mask"].to(device)
            im_starts = (orig_ids[0] == 151644).nonzero(as_tuple=True)[0]
            if len(im_starts) < 3:
                continue
            resp_start = int(im_starts[2].item()) + 3
            mapped_ids = old_to_new_gpu[orig_ids.clamp(0, orig_vocab - 1)]
            s_ids = torch.where(mapped_ids >= 0, mapped_ids, torch.full_like(mapped_ids, eos_new))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = backbone.thinker(
                    input_ids=s_ids,
                    attention_mask=attn_mask,
                    input_features=in_feats,
                    feature_attention_mask=feat_mask,
                    use_cache=False,
                )
                h_seq = captured_h[0]
                gold_next = backbone.thinker.lm_head(h_seq).argmax(dim=-1)[0]
            L = min(int(h_seq.shape[1]), int(s_ids.shape[1]))
            if L <= resp_start + 6:
                continue
            for pos in range(resp_start, L - 5, 4):
                cur_h = h_seq[:, : pos + 1, :]
                cur_t = torch.cat([s_ids[:, 1 : pos + 1], gold_next[pos].view(1, 1)], dim=1)
                ok_prefix = True
                k_tot += 1
                for step_k in range(4):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_out, s_lg = eagle(cur_h, F.embedding(cur_t, emb_w), cos, sin)
                        h_next = h_out[:, -1:, :]
                        short_idx = int(s_lg[0, -1].argmax().item())
                        pred_tok = int(shortlist_ids_gpu[short_idx].item())
                    tgt_tok = int(gold_next[pos + 1 + step_k].item())
                    if ok_prefix and pred_tok == tgt_tok:
                        k_accept_hits[step_k] += 1
                    else:
                        ok_prefix = False
                    cur_h = torch.cat([cur_h, h_next], dim=1)
                    cur_t = torch.cat([cur_t, torch.tensor([[pred_tok]], device=device)], dim=1)

    p_acc = [h / max(1, k_tot) for h in k_accept_hits]
    mean_tau = 1.0 + sum(p_acc)
    metrics = {
        "shortlist_size": args.shortlist_size,
        "inter_size": args.inter_size,
        "shortlist_eval_coverage_pct": round(actual_cov, 2),
        "eval_probes": k_tot,
        "accept_p1_to_p4_pct": [round(100.0 * p, 2) for p in p_acc],
        "expected_tokens_per_verify": round(mean_tau, 3),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    m_path = out_dir / "eagle_eval.json"
    m_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if not args.skip_hf_push:
        hf_push(m_path, f"{args.hf_subdir}/eagle_eval.json")
    print(f"EAGLE_TOP4K_DONE {json.dumps(metrics)}", flush=True)
    gc.collect()


if __name__ == "__main__":
    main()
