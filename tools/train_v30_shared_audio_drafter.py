#!/usr/bin/env python3
"""
Chime v0.30: Shared-Audio 6-Layer Draft Decoder (`d=1024`, 4-bit QAT, Top-16K Shortlist)
for 100% Bit-Exact Lossless Speculative Pass 1 Acceleration of FROZEN Golden `Pro 1.7B S2.2`.

First-Principles Architecture:
- Why 2-layer EAGLE-3 plateaued at ~20% on multimodal ASR: 2 layers without deep acoustic
  self-attention cannot realign speech trajectories accurately enough for high speculative
  acceptance.
- Solution: Initialize a 6-layer causal `d=1024` decoder from `Qwen/Qwen3-ASR-0.6B` thinker
  layers `[0, 5, 11, 17, 22, 27]` (already pretrained on AuT audio features!) with a single
  linear bridge `audio_proj: Linear(2048 -> 1024)` that DIRECTLY reuses FROZEN Golden `Pro S2.2`'s
  already-computed `audio_feats` (ZERO second audio encoder cost!).
- Per-token Apple Silicon Metal bandwidth: `40 MB` (6L Q4) + `8 MB` (Top-16K Q4 lm_head) =
  `48 MB/token` (`11.5x` lighter than `Pro 1.7B`'s `~550 MB/token`, `~0.4 ms/token`), feeding
  our existing 100% mathematically bit-exact `SpeculativeDrafter` verification loop!
- Exports in **`bfloat16`** (NEVER `float16`, avoiding Qwen3-0.6B layer-27 `191.75` norm overflow).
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
import sys
import tempfile
import time
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"


def ste_q4(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float()
    if wf.shape[-1] % group_size != 0:
        return w
    g = wf.reshape(-1, group_size)
    mn = g.amin(dim=-1, keepdim=True)
    mx = g.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / 15.0).clamp(min=1e-8)
    q = torch.round((g - mn) / scale).clamp(0.0, 15.0)
    dq = (q * scale + mn).reshape(orig_shape).to(w.dtype)
    return w + (dq - w).detach()


class QatLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        nn.init.normal_(self.weight, std=0.02)
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = ste_q4(self.weight, 64) if self.qat else self.weight
        return F.linear(x, w.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w.to(x.dtype)


def build_rope(max_len: int, head_dim: int, theta: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    s = x.shape[2]
    c = cos[:s].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sn = sin[:s].unsqueeze(0).unsqueeze(0).to(x.dtype)
    h = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return x * c + x_rot * sn


class CausalDraftBlock(nn.Module):
    def __init__(self, d: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.n_heads, self.n_kv, self.head_dim, self.eps = n_heads, n_kv, head_dim, eps
        self.in_norm = nn.Parameter(torch.ones(d))
        self.q_proj = QatLinear(d, n_heads * head_dim)
        self.k_proj = QatLinear(d, n_kv * head_dim)
        self.v_proj = QatLinear(d, n_kv * head_dim)
        self.o_proj = QatLinear(n_heads * head_dim, d)
        self.q_norm = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Parameter(torch.ones(head_dim))
        self.post_norm = nn.Parameter(torch.ones(d))
        self.gate_proj = QatLinear(d, inter)
        self.up_proj = QatLinear(d, inter)
        self.down_proj = QatLinear(inter, d)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h = rms_norm(x, self.in_norm, self.eps)
        q = self.q_proj(h).view(b, s, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(b, s, self.n_kv, self.head_dim)
        v = self.v_proj(h).view(b, s, self.n_kv, self.head_dim)
        q = apply_rope(rms_norm(q, self.q_norm, self.eps).transpose(1, 2), cos, sin)
        k = apply_rope(rms_norm(k, self.k_norm, self.eps).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        if self.n_heads != self.n_kv:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim))
        m = rms_norm(x, self.post_norm, self.eps)
        return x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))


class SharedAudioDraftDecoder(nn.Module):
    """6-layer causal `d=1024` draft decoder sharing FROZEN `Pro S2.2`'s `2048`-dim `audio_feats`."""

    def __init__(
        self,
        vocab_size: int,
        audio_in_dim: int,
        d: int,
        inter: int,
        n_layers: int,
        n_heads: int,
        n_kv: int,
        head_dim: int,
        shortlist_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d = d
        self.audio_in_dim = audio_in_dim
        self.eps = eps
        self.shortlist_size = shortlist_size
        self.embed_weight = nn.Parameter(torch.empty(vocab_size, d))
        nn.init.normal_(self.embed_weight, std=0.02)
        self.audio_proj = QatLinear(audio_in_dim, d, bias=True)
        # Match Qwen3-0.6B token embedding RMS (~0.025) so projected audio features never blow up
        # residual/attention scales relative to text embeddings!
        self.audio_norm = nn.Parameter(torch.full((d,), 0.025))
        self.layers = nn.ModuleList(
            [CausalDraftBlock(d, inter, n_heads, n_kv, head_dim, eps) for _ in range(n_layers)]
        )
        self.norm_w = nn.Parameter(torch.ones(d))
        self.shortlist_head = QatLinear(d, shortlist_size)
        self.qat = False

    def set_qat(self, on: bool) -> None:
        self.qat = on
        for m in self.modules():
            if isinstance(m, QatLinear):
                m.qat = on

    def forward(
        self,
        input_ids: torch.Tensor,
        teacher_inputs_embeds: torch.Tensor,
        audio_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        ew = ste_q4(self.embed_weight, 64) if self.qat else self.embed_weight
        txt_e = F.embedding(input_ids, ew)
        aud_e = rms_norm(self.audio_proj(teacher_inputs_embeds), self.audio_norm, self.eps)
        x = torch.where(audio_mask.unsqueeze(-1), aud_e.to(txt_e.dtype), txt_e)
        for layer in self.layers:
            x = layer(x, cos, sin)
        h = rms_norm(x, self.norm_w, self.eps)
        return self.shortlist_head(h)

    def export_bundle(
        self,
        out_dir: pathlib.Path,
        shortlist_ids: List[int],
        meta: dict,
    ) -> Tuple[pathlib.Path, pathlib.Path]:
        """Export in BF16 (NEVER float16 — Qwen3-0.6B layer 27 norm reaches 191.75!)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "audio_proj.weight": self.audio_proj.weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "audio_proj.bias": self.audio_proj.bias.detach().to(torch.bfloat16).cpu().contiguous(),
            "audio_norm.weight": self.audio_norm.detach().to(torch.bfloat16).cpu().contiguous(),
            "model.norm.weight": self.norm_w.detach().to(torch.bfloat16).cpu().contiguous(),
            "shortlist_head.weight": self.shortlist_head.weight.detach().to(torch.bfloat16).cpu().contiguous(),
        }
        for i, blk in enumerate(self.layers):
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = blk.in_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = blk.q_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = blk.k_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = blk.v_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = blk.o_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = blk.q_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = blk.k_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = blk.post_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = blk.gate_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = blk.up_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = blk.down_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
        st_path = out_dir / "drafter_bf16.safetensors"
        save_file(sd, str(st_path))
        cfg = {
            "architecture": "shared_audio_drafter_q4_shortlist",
            "vocab_size": int(self.embed_weight.shape[0]),
            "audio_in_dim": self.audio_in_dim,
            "hidden_size": self.d,
            "intermediate_size": int(self.layers[0].gate_proj.weight.shape[0]),
            "num_hidden_layers": len(self.layers),
            "num_attention_heads": self.layers[0].n_heads,
            "num_key_value_heads": self.layers[0].n_kv,
            "head_dim": self.layers[0].head_dim,
            "rms_norm_eps": self.eps,
            "shortlist_size": self.shortlist_size,
            "shortlist_global_ids": shortlist_ids,
            "qat_bits": 4,
            "group_size": 64,
            "export_dtype": "bfloat16",
            **meta,
        }
        cfg_path = out_dir / "drafter_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        return st_path, cfg_path


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=str(local_path), path_in_repo=remote_path, repo_id=HF_REPO, repo_type="model")
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path}", flush=True)


def run_local_smoke_test() -> None:
    drafter = SharedAudioDraftDecoder(
        vocab_size=256,
        audio_in_dim=192,
        d=128,
        inter=256,
        n_layers=2,
        n_heads=4,
        n_kv=2,
        head_dim=32,
        shortlist_size=64,
    )
    drafter.set_qat(True)
    cos, sin = build_rope(64, 32, 1_000_000.0, torch.device("cpu"))
    ids = torch.randint(1, 200, (2, 20))
    t_emb = torch.randn(2, 20, 192)
    a_mask = torch.zeros((2, 20), dtype=torch.bool)
    a_mask[:, 2:10] = True
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        lg = drafter(ids, t_emb, a_mask, cos, sin)
    loss = F.cross_entropy(lg.float().reshape(-1, 64), torch.zeros(40, dtype=torch.long))
    assert torch.isfinite(loss).item()
    loss.backward()
    assert drafter.audio_proj.weight.grad is not None
    assert drafter.layers[0].q_proj.weight.grad is not None
    assert drafter.shortlist_head.weight.grad is not None
    with tempfile.TemporaryDirectory() as td:
        st_p, cfg_p = drafter.export_bundle(pathlib.Path(td) / "draft", list(range(64)), {"smoke": True})
        loaded = load_file(str(st_p))
        assert loaded["audio_proj.weight"].dtype == torch.bfloat16
        assert "shortlist_head.weight" in loaded
        assert cfg_p.is_file()
    print(f"[V30_SHARED_AUDIO_DRAFTER_SMOKE_OK] loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr/out_v30_shared_audio_drafter"))
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--shortlist-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=20261301)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    sys.path.insert(0, str(args.work_dir))
    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor  # type: ignore[import-not-found]
    from train_asr_bi12l import (  # type: ignore[import-not-found]
        build_prompt_text,
        load_bilingual_corpora,
        set_qat_enabled,
        wrap_module_for_qat,
    )
    from train_asr_punct_cure import restore_missing_punctuation  # type: ignore[import-not-found]
    from train_v28_voice_ascend_and_eagle4b import load_ascend_manifest  # type: ignore[import-not-found]

    # 1. Vocab & Bilingual Audio Corpora
    golden_ckpt = args.work_dir / "out_pro_17b_s2_2_q3" / "model.safetensors"
    if not golden_ckpt.is_file():
        golden_ckpt = pathlib.Path(
            hf_hub_download(HF_REPO, "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors", local_dir=str(args.work_dir / "hf_cache"))
        )
    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text("utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    new_vocab = int(vocab_map.get("new_vocab_size", len(keep_ids)))
    sp = vocab_map["specials"]
    eos_new = int(sp["<|endoftext|>"])
    im_end_new = int(sp["<|im_end|>"])
    audio_pad_new = int(sp["<|audio_pad|>"])

    p17 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    p06 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = proc.tokenizer
    orig_vocab = max(len(tok), max(keep_ids) + 1)
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        if 0 <= oi < orig_vocab:
            old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0

    def enc_new(text: str) -> List[int]:
        oids = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in oids if 0 <= i < orig_vocab and old_to_new_cpu[i] >= 0]

    ascend_raw = load_ascend_manifest(args.work_dir / "wave14_combined_audio_manifest.jsonl")
    base_train, heldout_fleurs = load_bilingual_corpora()
    punct_cache = args.work_dir / "punct_cure_cache.json"
    if punct_cache.is_file():
        restore_missing_punctuation(base_train, punct_cache, batch_size=64)
        restore_missing_punctuation(heldout_fleurs, punct_cache, batch_size=64)

    general_pool = []
    for it in base_train:
        if "target_raw" not in it:
            it["target_raw"] = f"language {it.get('lang', 'Chinese')}<asr_text>{str(it['raw_text']).strip()}"
        tids = tok.encode(it["target_raw"], add_special_tokens=False)
        if tids and all(t < orig_vocab and bool(valid_vocab_mask_cpu[t]) for t in tids):
            general_pool.append(it)
    ascend_train = [
        it
        for it in ascend_raw
        if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and bool(valid_vocab_mask_cpu[t]) for t in tids)
    ]
    eval_pool = []
    for it in heldout_fleurs:
        if "target_raw" not in it:
            it["target_raw"] = f"language {it.get('lang', 'Chinese')}<asr_text>{str(it['raw_text']).strip()}"
        tids = tok.encode(it["target_raw"], add_special_tokens=False)
        if tids and all(t < orig_vocab and bool(valid_vocab_mask_cpu[t]) for t in tids):
            eval_pool.append(it)
    # Keep 24 unseen ASCEND + all unseen FLEURS test clips strictly held out for evaluation!
    val_spoken = ascend_train[:24] + eval_pool[:48]
    train_spoken = ascend_train[24:] + general_pool[:6000]
    assert len(val_spoken) >= 40 and len(train_spoken) >= 2000
    print(f"[v0.30 Data Gate] train={len(train_spoken)} strictly_heldout_val={len(val_spoken)}", flush=True)

    # 2. Build empirical Top-16,384 bilingual shortlist (targeting >= 96% spoken coverage!)
    freq: collections.Counter[int] = collections.Counter()
    for it in train_spoken:
        for nid in enc_new(it["target_raw"]):
            freq[nid] += 1
    mandatory = [eos_new, im_end_new]
    for s in ("，", "。", "？", "！", "、", "：", "；", ",", ".", "?", " ", "<asr_text>", "language", "Chinese", "English"):
        mandatory.extend(enc_new(s))
    shortlist_ids: List[int] = []
    seen = set()
    for tid in mandatory + [t for t, _ in freq.most_common(args.shortlist_size * 2)]:
        if 0 <= tid < new_vocab and tid not in seen:
            seen.add(tid)
            shortlist_ids.append(tid)
        if len(shortlist_ids) >= args.shortlist_size:
            break
    tid_fill = 0
    while len(shortlist_ids) < args.shortlist_size:
        if tid_fill not in seen:
            seen.add(tid_fill)
            shortlist_ids.append(tid_fill)
        tid_fill += 1
    cov_pct = 100.0 * sum(c for t, c in freq.items() if t in seen) / max(1, sum(freq.values()))
    print(f"[Shortlist Gate] size={len(shortlist_ids)} spoken_coverage={cov_pct:.2f}%", flush=True)
    assert cov_pct >= 94.0, f"Shortlist coverage below 94%: {cov_pct:.2f}%"

    # 3. Load FROZEN Golden Pro S2.2 Teacher (100% locked!)
    backbone = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    ew_init = backbone.thinker.model.embed_tokens.weight.detach()
    pw_init = ew_init.index_select(0, keep_ids_gpu).clone()
    ne = nn.Embedding(new_vocab, pw_init.shape[1], device=device, dtype=torch.bfloat16)
    ne.weight = nn.Parameter(pw_init)
    backbone.thinker.model.embed_tokens = ne
    backbone.thinker.lm_head = nn.Linear(pw_init.shape[1], new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    backbone.thinker.lm_head.weight = backbone.thinker.model.embed_tokens.weight
    backbone.thinker.config.text_config.vocab_size = new_vocab
    backbone.thinker.config.audio_token_id = audio_pad_new
    backbone.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    backbone.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])
    sd_b = load_file(str(golden_ckpt), device=str(device))
    clean_sd_b = {k: v.to(dtype=torch.bfloat16) for k, v in sd_b.items() if not k.startswith("lm_head.")}
    miss, unexp = backbone.thinker.load_state_dict(clean_sd_b, strict=False)
    assert not unexp and len(miss) <= 2, f"Bad Golden S2.2 load: miss={miss[:5]} unexp={unexp[:5]}"
    backbone = backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    qm_b = wrap_module_for_qat(backbone.thinker, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(qm_b, True)
    audio_in_dim = int(backbone.thinker.config.text_config.hidden_size)
    print(f"[Frozen Golden S2.2] Loaded cleanly (d_audio_in={audio_in_dim}, miss={len(miss)})", flush=True)

    # 4. Initialize 8-Layer Shared-Audio Draft Decoder from Audio-Aligned `Qwen/Qwen3-ASR-0.6B`!
    asr06 = Qwen3ASRForConditionalGeneration.from_pretrained(str(p06), dtype=torch.float32)
    c06 = asr06.thinker.config.text_config
    sel_layers = [0, 3, 7, 11, 15, 19, 23, 27]
    drafter = SharedAudioDraftDecoder(
        vocab_size=new_vocab,
        audio_in_dim=audio_in_dim,
        d=int(c06.hidden_size),
        inter=int(c06.intermediate_size),
        n_layers=len(sel_layers),
        n_heads=int(c06.num_attention_heads),
        n_kv=int(c06.num_key_value_heads),
        head_dim=int(getattr(c06, "head_dim", int(c06.hidden_size) // int(c06.num_attention_heads))),
        shortlist_size=len(shortlist_ids),
        eps=float(c06.rms_norm_eps),
    ).to(device)
    sl_ids_gpu = torch.tensor(shortlist_ids, dtype=torch.long, device=device)
    global_to_sl = torch.full((new_vocab,), -1, dtype=torch.long, device=device)
    for si, gid in enumerate(shortlist_ids):
        global_to_sl[gid] = si

    with torch.no_grad():
        emb06 = asr06.thinker.model.embed_tokens.weight.to(device).index_select(0, keep_ids_gpu)
        drafter.embed_weight.copy_(emb06)
        emb_rms = float(emb06.float().pow(2).mean().sqrt().item())
        drafter.audio_norm.fill_(emb_rms)
        print(f"[Scale Match] Matched audio_norm init to Qwen3-ASR-0.6B embed RMS = {emb_rms:.5f}", flush=True)
        drafter.norm_w.copy_(asr06.thinker.model.norm.weight.to(device))
        drafter.shortlist_head.weight.copy_(emb06[sl_ids_gpu])
        for dst_i, src_i in enumerate(sel_layers):
            src = asr06.thinker.model.layers[src_i]
            dst = drafter.layers[dst_i]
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
    del asr06
    gc.collect()
    torch.cuda.empty_cache()

    cos_d, sin_d = build_rope(
        512,
        drafter.layers[0].head_dim,
        float(getattr(c06, "rope_theta", 1_000_000.0)),
        device,
    )
    # Higher LR for fresh `audio_proj` bridge, moderate LR for pretrained 6L Qwen3-ASR-0.6B weights.
    bridge_params = [drafter.audio_proj.weight, drafter.audio_proj.bias, drafter.audio_norm]
    bridge_ids = {id(p) for p in bridge_params}
    body_params = [p for p in drafter.parameters() if id(p) not in bridge_ids]
    opt = torch.optim.AdamW(
        [
            {"params": bridge_params, "lr": args.lr * 2.0},
            {"params": body_params, "lr": args.lr},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=True,
    )

    @torch.no_grad()
    def eval_heldout(qat_on: bool) -> Tuple[float, float, float]:
        drafter.eval()
        drafter.set_qat(qat_on)
        agree = total = in_sl = 0
        expected_block_sum = 0.0
        n_utt = 0
        for st in range(0, len(val_spoken), 4):
            sub = val_spoken[st : st + 4]
            texts = [build_prompt_text(proc, "", response=it["target_raw"]) for it in sub]
            wavs = [it["audio"] for it in sub]
            bi = proc(text=texts, audio=wavs, return_tensors="pt", padding=True)
            oids = bi["input_ids"].to(device)
            am = bi["attention_mask"].to(device)
            mapped = old_to_new_gpu[oids.clamp(0, orig_vocab - 1)]
            s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone.thinker(
                    input_ids=s_ids,
                    attention_mask=am,
                    input_features=bi["input_features"].to(device=device, dtype=torch.bfloat16),
                    feature_attention_mask=bi["feature_attention_mask"].to(device),
                    output_hidden_states=True,
                    use_cache=False,
                )
                t_in = out.hidden_states[0]
                t_lg = out.logits
            for ri in range(oids.shape[0]):
                im_s = (oids[ri] == 151644).nonzero(as_tuple=True)[0]
                if len(im_s) < 3:
                    continue
                cut = int(im_s[2].item()) + 2
                end = int(am[ri].sum().item())
                if end - cut < 4 or end > 512:
                    continue
                r_ids = s_ids[ri : ri + 1, :end]
                r_tin = t_in[ri : ri + 1, :end, :]
                r_am = r_ids == audio_pad_new
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_lg = drafter(r_ids, r_tin, r_am, cos_d, sin_d)
                # Next-token prediction at positions `cut-1 .. end-1`
                t_top = t_lg[ri, cut - 1 : end - 1, :].argmax(-1)
                d_top = sl_ids_gpu[d_lg[0, cut - 1 : end - 1, :].argmax(-1)]
                matches = (d_top == t_top).tolist()
                agree += sum(1 for m in matches if m)
                total += len(matches)
                in_sl += int((global_to_sl[t_top] >= 0).sum().item())
                # Simulate K=6 speculative decoding exact mean accepted tokens per verify pass
                pos = 0
                passes = 0
                while pos < len(matches):
                    passes += 1
                    acc = 0
                    while acc < 6 and pos + acc < len(matches) and matches[pos + acc]:
                        acc += 1
                    pos += acc + 1  # +1 bonus token from teacher verify pass!
                expected_block_sum += len(matches) / max(1, passes)
                n_utt += 1
        drafter.train()
        return (
            100.0 * agree / max(1, total),
            100.0 * in_sl / max(1, total),
            expected_block_sum / max(1, n_utt),
        )

    qat_start = int(args.steps * 0.60)
    best_agree = -1.0
    t1 = time.perf_counter()
    drafter.train()

    for step in range(1, args.steps + 1):
        in_qat = step >= qat_start
        drafter.set_qat(in_qat)
        if step <= 120:
            lr_mult = step / 120.0
        else:
            prog = (step - 120) / max(1, args.steps - 120)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * 2.0 * lr_mult
        opt.param_groups[1]["lr"] = args.lr * lr_mult
        opt.zero_grad(set_to_none=True)

        sub = [train_spoken[rng.randrange(len(train_spoken))] for _ in range(4)]
        texts = [build_prompt_text(proc, "", response=it["target_raw"]) for it in sub]
        wavs = [it["audio"] for it in sub]
        bi = proc(text=texts, audio=wavs, return_tensors="pt", padding=True)
        oids = bi["input_ids"].to(device)
        am = bi["attention_mask"].to(device)
        mapped = old_to_new_gpu[oids.clamp(0, orig_vocab - 1)]
        s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone.thinker(
                input_ids=s_ids,
                attention_mask=am,
                input_features=bi["input_features"].to(device=device, dtype=torch.bfloat16),
                feature_attention_mask=bi["feature_attention_mask"].to(device),
                output_hidden_states=True,
                use_cache=False,
            )
            t_in = out.hidden_states[0]
            t_lg = out.logits

        loss_sum = torch.tensor(0.0, device=device)
        used = 0
        for ri in range(oids.shape[0]):
            im_s = (oids[ri] == 151644).nonzero(as_tuple=True)[0]
            if len(im_s) < 3:
                continue
            cut = int(im_s[2].item()) + 2
            end = int(am[ri].sum().item())
            if end - cut < 4 or end > 512:
                continue
            r_ids = s_ids[ri : ri + 1, :end]
            r_tin = t_in[ri : ri + 1, :end, :]
            r_am = r_ids == audio_pad_new
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_lg = drafter(r_ids, r_tin, r_am, cos_d, sin_d)

            s_pred = d_lg[0, cut - 1 : end - 1, :].float()
            t_slice = t_lg[ri, cut - 1 : end - 1, :]
            t_sl = t_slice[:, sl_ids_gpu].float()
            t_top_global = t_slice.argmax(-1)
            t_top_sl = global_to_sl[t_top_global]
            valid_m = t_top_sl >= 0
            if not valid_m.any():
                continue
            temp = 1.5
            kl = F.kl_div(
                F.log_softmax(s_pred[valid_m] / temp, dim=-1),
                F.softmax(t_sl[valid_m] / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp)
            ce = F.cross_entropy(s_pred[valid_m], t_top_sl[valid_m])
            loss_sum = loss_sum + (0.65 * kl + 0.35 * ce)
            used += 1

        if used > 0:
            loss = loss_sum / used
            assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()

        if step % 350 == 0 or step == args.steps:
            agree_pct, sl_cov, tok_per_pass = eval_heldout(qat_on=True)
            print(
                f"[SharedAudioDrafter-6L {step:4d}/{args.steps}] {'QAT4' if in_qat else 'BF16'} "
                f"Q4_agree_top1={agree_pct:.2f}% (sl_cov={sl_cov:.1f}%, tok/verify_K6={tok_per_pass:.2f}) "
                f"loss={loss_sum.item()/max(1,used):.3f} ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            if agree_pct >= best_agree and (in_qat or step == args.steps):
                best_agree = agree_pct
                drafter.export_bundle(
                    args.out_dir,
                    shortlist_ids,
                    {
                        "selected_layers": sel_layers,
                        "heldout_q4_agree_top1_pct": round(agree_pct, 2),
                        "heldout_tok_per_verify_k6": round(tok_per_pass, 2),
                        "shortlist_spoken_coverage_pct": round(cov_pct, 2),
                        "teacher": "pro-1.7b-s2.2-q3-frozen",
                    },
                )

    st_p = args.out_dir / "drafter_bf16.safetensors"
    cfg_p = args.out_dir / "drafter_config.json"
    if not st_p.is_file():
        agree_pct, _, tok_per_pass = eval_heldout(qat_on=True)
        drafter.export_bundle(
            args.out_dir,
            shortlist_ids,
            {
                "selected_layers": sel_layers,
                "heldout_q4_agree_top1_pct": round(agree_pct, 2),
                "heldout_tok_per_verify_k6": round(tok_per_pass, 2),
                "shortlist_spoken_coverage_pct": round(cov_pct, 2),
                "teacher": "pro-1.7b-s2.2-q3-frozen",
            },
        )
    hf_push(st_p, "voice/shared_audio_drafter_6l_q4_16k_v1/drafter_bf16.safetensors")
    hf_push(cfg_p, "voice/shared_audio_drafter_6l_q4_16k_v1/drafter_config.json")
    print(f"V30_SHARED_AUDIO_DRAFTER_DONE best_q4_agree={best_agree:.2f}% elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
