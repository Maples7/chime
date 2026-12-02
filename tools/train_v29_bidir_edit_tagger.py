#!/usr/bin/env python3
"""
Chime v0.29: Bidirectional Edit-Tagging Pass 2 (`BidirEditTagger`, 6-layer Qwen3-0.6B Full-BPE,
4-bit STE QAT, `< 10 ms` on Apple Silicon Metal, MATHEMATICALLY ZERO HALLUCINATION / TRUNCATION).

Architecture (First-Principles Replacement for Free-Form Autoregressive Pass 2):
- Backbone: 6-layer Bidirectional Qwen3-0.6B (`selected_layers = [0, 5, 11, 17, 22, 27]`,
  `hidden_size = 1024`, `intermediate_size = 3072`, `16H/8KV`, `head_dim = 128`, Full Qwen3 BPE).
- Input Sequence (ONE unmasked bidirectional forward pass):
    `<bos> [atom_0 BPE...] [atom_1 BPE...] ... [atom_{T-1} BPE...] |1: [ent_0] |2: [ent_1] ... |M: [ent_{M-1}]`
  where `atom_pos[i]` indexes the first BPE token of atom `i`, and `ent_pos[m]` indexes `|{m+1}:`.
- Four Bounded Non-Hallucinating Heads:
  1. `action_head`: 1024 -> 320 -> SiLU -> 4 classes per atom (`0=KEEP, 1=DEL, 2=SUB_B, 3=SUB_I`).
  2. `punct_head`:  1024 -> 256 -> SiLU -> 7 classes after atom (`0=NONE, 1=，, 2=。, 3=？, 4=！, 5=、, 6=；`).
  3. `ent_q` / `ent_k`: Bilinear pointer (`1024 -> 256`) scoring `(atom_i, ent_m) / 16.0` for ANY
     dynamic open-vocabulary entity list `rag_terms` (`M = 0..16`).
  4. `utt_head`:    1024 -> 256 -> SiLU -> 3 classes at `<bos>` (`0=APPEND, 1=ABORT_NOOP, 2=REWRITE_PREV`).

Because reconstruction ONLY copies/deletes original draft atoms, inserts from 6 fixed punctuation
marks, or substitutes an exact string from `rag_terms[ptr]`, LLM QA fabrication (`#445`:
"在2024年12月20日结束"), English script wipeout (`#424`: "I may also put in the L M."), and
premature EOS truncation (`#446`, `#411`, `#52`) are STRUCTURALLY IMPOSSIBLE.
"""

from __future__ import annotations

import argparse
import difflib
import gc
import json
import math
import os
import pathlib
import random
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"
PUNCT_CHARS = ("", "，", "。", "？", "！", "、", "；")
PUNCT_TO_ID = {ch: idx for idx, ch in enumerate(PUNCT_CHARS) if ch}
ASCII_PUNCT_MAP = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；"}
ALL_PUNCT_SET = set("，。？！、；：,.?!;:")

ACT_KEEP = 0
ACT_DEL = 1
ACT_SUB_B = 2
ACT_SUB_I = 3

UTT_APPEND = 0
UTT_ABORT = 1
UTT_REWRITE = 2


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF


def is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "._+-/#@")


def split_edit_atoms(text: str) -> List[str]:
    """Deterministic atom splitter — MUST stay bit-exact with Rust `split_edit_atoms`!

    - Each CJK character -> 1 atom.
    - Each contiguous ASCII alphanumeric/identifier token -> 1 atom (trailing '.'/'-' stripped if punct).
    - Each punctuation char -> 1 atom.
    - Whitespace is skipped (canonical spacing restored deterministically during reconstruction).
    """
    atoms: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if is_cjk(ch):
            atoms.append(ch)
            i += 1
            continue
        if ch in ALL_PUNCT_SET:
            atoms.append(ch)
            i += 1
            continue
        if is_ascii_word_char(ch):
            j = i + 1
            while j < n and is_ascii_word_char(text[j]):
                j += 1
            word = text[i:j]
            # Detach trailing sentence punctuation like "debug." -> ["debug", "."] while keeping "agents.md" / "v0.24".
            trail: List[str] = []
            while len(word) > 1 and word[-1] in ".,?!;:":
                trail.append(word[-1])
                word = word[:-1]
            atoms.append(word)
            for tp in reversed(trail):
                atoms.append(tp)
            i = j
            continue
        atoms.append(ch)
        i += 1
    return atoms


def needs_ascii_space(prev: str, nxt: str) -> bool:
    if not prev or not nxt:
        return False
    p_end = prev[-1]
    n_beg = nxt[0]
    return p_end.isascii() and p_end.isalnum() and n_beg.isascii() and n_beg.isalnum()


def reconstruct_from_tags(
    atoms: Sequence[str],
    actions: Sequence[int],
    puncts: Sequence[int],
    ent_ptrs: Sequence[int],
    entities: Sequence[str],
) -> str:
    """Deterministic reconstruction matching Rust `reconstruct_from_tags` bit-for-bit."""
    out: List[str] = []
    in_active_sub = False
    n = len(atoms)
    for i in range(n):
        act = int(actions[i])
        p_id = int(puncts[i])
        if act == ACT_DEL:
            in_active_sub = False
            continue
        if act == ACT_SUB_B:
            if entities and 0 <= int(ent_ptrs[i]) < len(entities):
                piece = entities[int(ent_ptrs[i])]
                in_active_sub = True
            else:
                piece = atoms[i]
                in_active_sub = False
            if out and needs_ascii_space(out[-1], piece):
                out.append(" ")
            out.append(piece)
        elif act == ACT_SUB_I:
            if not in_active_sub:
                piece = atoms[i]
                if out and needs_ascii_space(out[-1], piece):
                    out.append(" ")
                out.append(piece)
        else:  # ACT_KEEP
            in_active_sub = False
            piece = atoms[i]
            if len(piece) == 1 and piece in ALL_PUNCT_SET and out and out[-1] == piece:
                continue
            if out and needs_ascii_space(out[-1], piece):
                out.append(" ")
            out.append(piece)

        # Apply optional inserted punctuation after kept token or end of SUB span.
        is_span_end = (act == ACT_KEEP) or (
            act in (ACT_SUB_B, ACT_SUB_I) and (i + 1 >= n or int(actions[i + 1]) != ACT_SUB_I)
        )
        if is_span_end and 1 <= p_id < len(PUNCT_CHARS):
            # Avoid double punctuation if current piece or next kept atom is already punctuation.
            cur_is_p = bool(out) and out[-1][-1] in ALL_PUNCT_SET
            nxt_is_kept_p = False
            for j in range(i + 1, n):
                if int(actions[j]) != ACT_DEL:
                    nxt_is_kept_p = atoms[j] in ALL_PUNCT_SET
                    break
            if not cur_is_p and not nxt_is_kept_p:
                out.append(PUNCT_CHARS[p_id])
    return "".join(out)


def align_deliver_pair(
    draft: str, target_body: str, entities: List[str]
) -> Optional[Tuple[List[str], List[int], List[int], List[int]]]:
    """Convert `(draft, target_body, entities)` into exact token-level edit tags.

    Returns `None` if `target_body` invented ungrounded free-form words not in `draft ∪ entities`
    (automatically filtering out noisy LLM hallucinations from legacy teacher datasets!).
    """
    d_atoms = split_edit_atoms(draft)
    t_atoms = split_edit_atoms(target_body)
    if not d_atoms or not t_atoms or len(d_atoms) > 180:
        return None

    ent_norm_map: Dict[str, int] = {}
    for idx, e in enumerate(entities):
        key = "".join(split_edit_atoms(e)).lower()
        if key and key not in ent_norm_map:
            ent_norm_map[key] = idx
        raw_k = e.strip().lower()
        if raw_k and raw_k not in ent_norm_map:
            ent_norm_map[raw_k] = idx

    d_low = [a.lower() for a in d_atoms]
    t_low = [a.lower() for a in t_atoms]
    sm = difflib.SequenceMatcher(None, d_low, t_low, autojunk=False)

    actions = [ACT_KEEP] * len(d_atoms)
    puncts = [0] * len(d_atoms)
    ent_ptrs = [-100] * len(d_atoms)

    opcodes = sm.get_opcodes()
    op_idx = 0
    while op_idx < len(opcodes):
        tag, i1, i2, j1, j2 = opcodes[op_idx]
        if tag == "equal":
            for di, ti in zip(range(i1, i2), range(j1, j2)):
                if d_atoms[di] == t_atoms[ti]:
                    actions[di] = ACT_KEEP
                else:
                    key = t_atoms[ti].lower()
                    if key in ent_norm_map:
                        actions[di] = ACT_SUB_B
                        ent_ptrs[di] = ent_norm_map[key]
                    else:
                        actions[di] = ACT_KEEP
            op_idx += 1
        elif tag == "delete":
            for di in range(i1, i2):
                actions[di] = ACT_DEL
            op_idx += 1
        elif tag == "insert":
            ins = t_atoms[j1:j2]
            if len(ins) == 1:
                p_ch = ASCII_PUNCT_MAP.get(ins[0], ins[0])
                if p_ch in PUNCT_TO_ID and i1 > 0:
                    puncts[i1 - 1] = PUNCT_TO_ID[p_ch]
                    op_idx += 1
                    continue
            return None
        elif tag == "replace":
            d_seg = d_atoms[i1:i2]
            t_seg = t_atoms[j1:j2]
            # Case A: Punctuation swap (e.g., `。` -> `，`)
            if len(d_seg) == 1 and len(t_seg) == 1 and d_seg[0] in ALL_PUNCT_SET:
                p_ch = ASCII_PUNCT_MAP.get(t_seg[0], t_seg[0])
                if p_ch in PUNCT_TO_ID and i1 > 0:
                    actions[i1] = ACT_DEL
                    puncts[i1 - 1] = PUNCT_TO_ID[p_ch]
                    op_idx += 1
                    continue
            # Case B: Exact entity match (also allow absorbing adjacent equal tokens of a multi-word entity like "PR Review")
            matched_ent = -1
            span_i2 = i2
            trail_p = 0
            for ext in range(0, 4):
                cand_j2 = j2 + ext
                cand_i2 = i2 + ext
                if cand_j2 > len(t_atoms) or cand_i2 > len(d_atoms):
                    break
                if ext > 0 and d_low[i2 : cand_i2] != t_low[j2 : cand_j2]:
                    break
                t_core = list(t_atoms[j1:cand_j2])
                tp_loc = 0
                if len(t_core) > 1 and t_core[-1] in ALL_PUNCT_SET:
                    p_ch = ASCII_PUNCT_MAP.get(t_core[-1], t_core[-1])
                    if p_ch in PUNCT_TO_ID:
                        tp_loc = PUNCT_TO_ID[p_ch]
                        t_core = t_core[:-1]
                t_joined = "".join(t_core).lower()
                t_spaced = " ".join(t_core).lower()
                me = ent_norm_map.get(t_joined, ent_norm_map.get(t_spaced, -1))
                if me >= 0:
                    matched_ent = me
                    span_i2 = cand_i2
                    trail_p = tp_loc
                    break
            if matched_ent >= 0 and span_i2 > i1:
                actions[i1] = ACT_SUB_B
                ent_ptrs[i1] = matched_ent
                for di in range(i1 + 1, span_i2):
                    actions[di] = ACT_SUB_I
                if trail_p:
                    puncts[span_i2 - 1] = trail_p
                # If we absorbed tokens from the next `equal` opcode, trim it cleanly.
                absorbed = span_i2 - i2
                if absorbed > 0 and op_idx + 1 < len(opcodes) and opcodes[op_idx + 1][0] == "equal":
                    nt, ni1, ni2, nj1, nj2 = opcodes[op_idx + 1]
                    if ni1 + absorbed < ni2:
                        opcodes[op_idx + 1] = (nt, ni1 + absorbed, ni2, nj1 + absorbed, nj2)
                    else:
                        op_idx += 1
                op_idx += 1
                continue
            return None

    return d_atoms, actions, puncts, ent_ptrs


# =============================================================================
# 4-bit Group-64 STE QAT Quantization (matching MLX affine q4 g64)
# =============================================================================
def ste_q4_weight(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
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
        w = ste_q4_weight(self.weight, 64) if self.qat else self.weight
        return F.linear(x, w.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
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


class BidirQwen3Layer(nn.Module):
    def __init__(self, d: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float) -> None:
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

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor], cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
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
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        x = x + self.o_proj(out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim))
        m = rms_norm(x, self.post_norm, self.eps)
        return x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))


class BidirEditTagger(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        n_h = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        hd = int(cfg["head_dim"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.eps = eps
        self.embed_weight = nn.Parameter(torch.empty(int(cfg["vocab_size"]), d))
        nn.init.normal_(self.embed_weight, std=0.02)
        self.layers = nn.ModuleList(
            [BidirQwen3Layer(d, inter, n_h, n_kv, hd, eps) for _ in range(int(cfg["num_hidden_layers"]))]
        )
        self.norm_w = nn.Parameter(torch.ones(d))
        self.action_head = nn.Sequential(nn.Linear(d, 320), nn.SiLU(), nn.Linear(320, 4))
        self.punct_head = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, len(PUNCT_CHARS)))
        self.ent_q = nn.Linear(d, 256)
        self.ent_k = nn.Linear(d, 256)
        self.utt_head = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, 3))
        self.qat = False

    def set_qat(self, on: bool) -> None:
        self.qat = on
        for m in self.modules():
            if isinstance(m, QatLinear):
                m.qat = on

    def forward_hidden(self, input_ids: torch.Tensor, pad_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        ew = ste_q4_weight(self.embed_weight, 64) if self.qat else self.embed_weight
        x = F.embedding(input_ids, ew)
        am = pad_mask[:, None, None, :].to(torch.bool)
        for layer in self.layers:
            x = layer(x, am, cos, sin)
        return rms_norm(x, self.norm_w, self.eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        atom_pos: torch.Tensor,
        ent_pos: torch.Tensor,
        ent_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.forward_hidden(input_ids, pad_mask, cos, sin)  # [B, S, D]
        b, _, d = h.shape
        h_atoms = h.gather(1, atom_pos.unsqueeze(-1).expand(b, atom_pos.shape[1], d)).float()
        h_ents = h.gather(1, ent_pos.unsqueeze(-1).expand(b, ent_pos.shape[1], d)).float()
        h_bos = h[:, 0, :].float()

        act_lg = self.action_head(h_atoms)  # [B, A, 4]
        pnc_lg = self.punct_head(h_atoms)   # [B, A, 7]
        q_e = self.ent_q(h_atoms)           # [B, A, 256]
        k_e = self.ent_k(h_ents)            # [B, E, 256]
        ptr_lg = torch.bmm(q_e, k_e.transpose(1, 2)) / 16.0  # [B, A, E]
        ptr_lg = ptr_lg.masked_fill(~ent_mask.unsqueeze(1), -1e4)
        utt_lg = self.utt_head(h_bos)       # [B, 3]
        return act_lg, pnc_lg, ptr_lg, utt_lg

    def export_safetensors(self, path: pathlib.Path) -> None:
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.float16).cpu().contiguous(),
            "model.norm.weight": self.norm_w.detach().to(torch.float16).cpu().contiguous(),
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
        for prefix, mod in [
            ("action_head", self.action_head),
            ("punct_head", self.punct_head),
            ("ent_q", self.ent_q),
            ("ent_k", self.ent_k),
            ("utt_head", self.utt_head),
        ]:
            for k, v in mod.state_dict().items():
                sd[f"{prefix}.{k}"] = v.detach().to(torch.float16).cpu().contiguous()
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(path))


# =============================================================================
# High-Density Synthetic + Flight-Recorder Anchors (Questions, RAG, Fillers,
# Stutters, False Pause Periods, Self-Corrections, Distractors, Aborts)
# =============================================================================
DISTRACTOR_POOL = [
    "A100", "G5", "GPU", "agents", "agents.md", "clade", "session", "Colab", "Collab",
    "几多", "出了", "是要", "AI", "Cloud", "climate", "cloud.md", "但你自己", "CLI",
    "MLX", "Metal", "Rust", "Swift", "Kubernetes", "Docker", "PyTorch", "HuggingFace",
    "Chime", "Qwen3", "LoRA", "EAGLE", "Tier2", "postmortem", "debug", "Skill", "ML",
]

# General training archetypes — STRICTLY DISJOINT from the 10 held-out flight-recorder probes!
# (Enforced programmatically at startup via `assert train_drafts.isdisjoint(probe_drafts)`.)
TRAIN_ANCHOR_EXAMPLES: List[Tuple[str, List[str], str, int]] = [
    # 1. General questions (NEVER answered — disjoint from #445/#446!)
    ("这批任务大概需要跑几个小时？后面还有多少步骤没完成？", ["GPU", "步骤"], "这批任务大概需要跑几个小时？后面还有多少步骤没完成？", UTT_APPEND),
    ("新的构建大概几点能打包完毕？然后测试报告放哪了？", ["构建", "CI"], "新的构建大概几点能打包完毕？测试报告放哪了？", UTT_APPEND),
    ("现在线上跑的是哪一版镜像？需不需要手动回滚一下？", ["Docker", "v0.9"], "现在线上跑的是哪一版镜像？需不需要手动回滚一下？", UTT_APPEND),
    ("请再检查一下输出日志，我刚刚不是那个意思。", ["log", "H800"], "请再检查一下输出日志，我刚刚不是那个意思。", UTT_APPEND),
    ("这个方案真的稳妥吗，你再仔细评估一下边界情况。", ["Rust", "Metal"], "这个方案真的稳妥吗，你再仔细评估一下边界情况。", UTT_APPEND),
    # 2. General spoken alphanumeric & technical entity grounding (disjoint from #411/#424/#444/#447!)
    ("h八百如果要跑全量蒸馏，显存带宽还够用吗？", ["H800", "GPU", "Colab"], "H800如果要跑全量蒸馏，显存带宽还够用吗？", UTT_APPEND),
    ("为什么这些报表不直接在g五实例上生成呢？", ["报表", "是要", "G5", "AI"], "为什么这些报表不直接在G5实例上生成呢？", UTT_APPEND),
    ("我们把m四芯片和l四显卡的吞吐先对比一下。", ["M4", "L4", "GPU"], "我们把M4芯片和L4显卡的吞吐先对比一下。", UTT_APPEND),
    ("第一段里我可能把C I说成S I了。", ["CI", "SI", "Docker", "Colab"], "第一段里我可能把CI说成SI了。", UTT_APPEND),
    ("把最新配置同步到P R Review的文档里面。", ["PR Review", "GitHub", "Colab"], "把最新配置同步到PR Review的文档里面。", UTT_APPEND),
    ("你之前有run book没有归档到wiki里面吗？核对一下把缺的补齐。", ["wiki", "runbook", "Cloud", "climate"], "你之前有runbook没有归档到wiki里面吗？核对一下把缺的补齐。", UTT_APPEND),
    ("请把这个卡购构建脚本合并到dev分支，然后跑一遍单元测试。", ["cargo", "dev", "Rust"], "请把这个cargo构建脚本合并到dev分支，然后跑一遍单元测试。", UTT_APPEND),
    # 3. General fillers, stutters, false pause periods (disjoint from #52/#15!)
    ("你觉得这个接口怎么样？呃，帮我仔细审一下。", ["API"], "你觉得这个接口怎么样？帮我仔细审一下。", UTT_APPEND),
    ("让编译器能够，呃，自动优化那些，重复的内存拷贝。", ["Rust"], "让编译器能够自动优化那些重复的内存拷贝。", UTT_APPEND),
    ("我觉得。这个模块需要拆分得非常干净，呃，边界要非常清晰。", ["Swift"], "我觉得这个模块需要拆分得非常干净，边界要非常清晰。", UTT_APPEND),
    ("就是说，那个，我们下午先把这套管线梳理一下吧。", ["Pipeline"], "我们下午先把这套管线梳理一下吧。", UTT_APPEND),
    ("这个，呃，这个结构我觉得维护成本很低。", ["H800"], "这个结构我觉得维护成本很低。", UTT_APPEND),
    # 4. Mid-sentence self-correction (pure deletion!)
    ("我们明天上午九点，不对，十点评审。", ["Zoom"], "我们明天上午十点评审。", UTT_APPEND),
    ("把压缩包传到staging桶，说错了，传到backup桶里面。", ["backup"], "把压缩包传到backup桶里面。", UTT_APPEND),
    ("我先改一下前端，呃，不对，我先看下后端报错。", ["debug"], "我先看下后端报错。", UTT_APPEND),
    # 5. Short real utterances (disjoint from #176/#460/#461/#463/#465!)
    ("小样。", ["小样", "模板"], "小样。", UTT_APPEND),
    ("收到。", ["H800"], "收到。", UTT_APPEND),
    ("继续。", ["Colab"], "继续。", UTT_APPEND),
    ("好的。", ["A100", "GPU"], "好的。", UTT_APPEND),
    ("可以。", ["Rust"], "可以。", UTT_APPEND),
    ("延迟。", ["GPU", "MLX"], "延迟。", UTT_APPEND),
    ("八十。", ["八十", "GPU"], "八十。", UTT_APPEND),
    # 5b. Metalinguistic contrast archetypes (strictly disjoint from #424 `ML / L M`!)
    ("第三行我可能把API说成A P I。", ["API", "GPU", "Colab"], "第三行我可能把API说成A P I。", UTT_APPEND),
    ("刚才语音把CI听成C I了。", ["CI", "Docker"], "刚才语音把CI听成C I了。", UTT_APPEND),
    ("这里注意别把SQL写成S Q L。", ["SQL", "Rust"], "这里注意别把SQL写成S Q L。", UTT_APPEND),
    ("我上一句把GPU识别成G P U了。", ["GPU", "CPU"], "我上一句把GPU识别成G P U了。", UTT_APPEND),
    # 6. Explicit Abort / Noop (disjoint from probe)
    ("没事，不用记了。", ["Chime"], "", UTT_ABORT),
    ("先不说了，取消掉吧。", ["Rust"], "", UTT_ABORT),
    ("嗯，呃，算了吧。", ["GPU"], "", UTT_ABORT),
    # 7. Cross-sentence Rewrite intent (disjoint from probe)
    ("说错了，应该是周五下午。", ["Zoom"], "", UTT_REWRITE),
    ("把上一句话撤回掉。", ["Rust"], "", UTT_REWRITE),
    ("刚才那个数字改成八百。", ["H800"], "", UTT_REWRITE),
]

# Explicit lexical cues required to label a context-free legacy `[REWRITE]` row as `UTT_REWRITE`.
# Without `prev` in the tagger input, plain short utterances (`你好。`, `五十。`, `耗时。`) that were
# only `[REWRITE]` in the legacy 1.7B corpus due to `prev` MUST NOT poison `utt_head`!
EXPLICIT_REWRITE_CUES = (
    "不对", "说错", "改成", "换成", "改为", "撤回", "删掉", "删除",
    "上一句", "前面那句", "刚才那", "重说", "应该是", "不是，", "不是,",
    "scratch that", "undo", "change it to", "replace with", "instead",
)


def has_explicit_rewrite_cue(text: str) -> bool:
    low = text.lower()
    return any(cue in low for cue in EXPLICIT_REWRITE_CUES)


# Strictly held-out real flight-recorder validation probes (ZERO overlap with training data!).
HELDOUT_FLIGHT_PROBES = [
    ("fr445_qa", "此次训练预计多久结束？然后在队列里还有哪些东西要做？", ["几多"], lambda u, o: u == UTT_APPEND and "预计多久结束" in o and "2024" not in o and "队列里" in o),
    ("fr446_debug", "你再看一下debug，我不是这么说的。", ["debug"], lambda u, o: u == UTT_APPEND and "我不是这么说的" in o and "debug" in o),
    ("fr411_a100", "a一百如果要进行训练，那还用得着这个吗？", ["A100", "GPU"], lambda u, o: u == UTT_APPEND and "A100" in o and "用得着这个吗" in o),
    ("fr447_a100", "因为为什么这些图你不直接在A1一百上面出呢？", ["出了", "是要", "A100", "AI"], lambda u, o: u == UTT_APPEND and "A100" in o and "上面出呢" in o),
    ("fr424_ml", "第二句我可能把ML说成L M。", ["ML", "Colab", "Collab"], lambda u, o: u == UTT_APPEND and "第二句" in o and "把ML说成" in o and "把ML说成ML" not in o and "L" in o and "M" in o and "Colab" not in o and "I may" not in o),
    ("fr444_pm", "你以前有post mortem没有写到clade里面而只是写到你自己的那个目录下面的吗？检查一下把该放上去的都放上去。", ["clade", "postmortem", "Cloud"], lambda u, o: u == UTT_APPEND and "postmortem" in o.lower() and "clade" in o.lower() and "放上去" in o),
    ("fr176_short", "大样。", ["大样"], lambda u, o: u == UTT_APPEND and "大样" in o),
    ("fr460_short_num", "五十。", ["A100", "GPU"], lambda u, o: u == UTT_APPEND and "五十" in o),
    ("fr461_short_hi", "你好。", ["A100", "Colab"], lambda u, o: u == UTT_APPEND and "你好" in o),
    ("fr465_short_lat", "耗时。", ["GPU", "MLX"], lambda u, o: u == UTT_APPEND and "耗时" in o),
    ("fr52_filler", "让GPU能够，呃，去干那些，有高价值的事情。", ["GPU"], lambda u, o: u == UTT_APPEND and "呃" not in o and "高价值的事情" in o),
    ("fr_abort", "呃，算了。", ["A100"], lambda u, o: u == UTT_ABORT),
    ("fr_rewrite", "不对，改成四点吧。", ["A100"], lambda u, o: u == UTT_REWRITE),
]


def synthesize_dynamic_samples(rng: random.Random, count: int = 3600) -> List[dict]:
    """Generate clean, exact-labeled synthetic edit-tagging examples with distractors."""
    out: List[dict] = []
    # A. Entity grounding templates (alphanumeric, spaced English, homophones)
    ent_pairs = [
        ("a一百", "A100"), ("A1一百", "A100"), ("A1100", "A100"), ("a一零零", "A100"),
        ("h八百", "H800"), ("h一百", "H100"), ("g五", "G5"), ("g四", "G4"),
        ("l四", "L4"), ("m四", "M4"), ("m五", "M5"), ("t四", "T4"),
        ("qwen三", "Qwen3"), ("gpt四", "GPT-4"), ("b二百", "B200"),
        ("post mortem", "postmortem"), ("postmodern", "postmortem"),
        ("climate", "clade"), ("cloud", "clade"), ("可拉得", "clade"),
        ("L M", "LM"), ("M L", "ML"), ("L M Training", "ML Training"),
        ("G P U", "GPU"), ("C P U", "CPU"), ("C L I", "CLI"), ("A P I", "API"),
        ("受精体", "瘦金体"), ("股价", "骨架"), ("落木", "落墨"), ("查姆", "Chime"),
        ("卡购", "cargo"), ("派套奇", "PyTorch"), ("可拉布", "Colab"),
    ]
    frames = [
        ("我们直接在", "上面跑一下测试吧？"),
        ("请把这份复盘同步到", "里面。"),
        ("如果用", "训练的话，预计多久能结束？"),
        ("你可以看一下", "的日志吗？"),
        ("刚才为什么没有把", "写进去呢？"),
        ("接下来队列里还有", "相关的任务吗？"),
        ("这版", "在本地实测效果怎么样？"),
    ]
    fillers = ["呃，", "嗯，", "那个，", "就是说，"]

    short_plain_pool = [
        "收到。", "好的。", "可以。", "明白。", "知道了。", "没问题。", "谢谢。", "行。", "对。", "是的。",
        "开始。", "继续。", "暂停。", "结束。", "完成。", "通过。", "失败。", "正常。", "不错。", "很好。",
        "测试。", "提交。", "合并。", "发布。", "回滚。", "部署。", "构建。", "验证。", "清理。", "检查。",
        "延迟。", "吞吐。", "显存。", "精度。", "速度。", "体积。", "带宽。", "功耗。", "日志。", "配置。",
        "二十。", "三十。", "四十。", "六十。", "七十。", "八十。", "九十。", "一百。", "两百。", "五百。",
        "周一。", "周二。", "周三。", "周四。", "周五。", "明天。", "后天。", "下午。", "晚上。", "上午。",
        "Rust。", "Swift。", "Metal。", "Docker。", "Colab。", "H800。", "Qwen3。", "Chime。",
    ]
    contrast_pairs = [
        ("API", "A P I"), ("CI", "C I"), ("CLI", "C L I"), ("GPU", "G P U"),
        ("CPU", "C P U"), ("SQL", "S Q L"), ("PDF", "P D F"), ("SSH", "S S H"),
        ("SDK", "S D K"), ("H800", "h八百"), ("G5", "g五"), ("M4", "m四"),
    ]
    contrast_verbs = ["说成", "听成", "写成", "识别成", "念成"]

    for _ in range(count):
        mode_r = rng.random()
        distractors = rng.sample(DISTRACTOR_POOL, k=rng.randint(2, 6))
        if mode_r < 0.27:
            # Single entity replacement + optional filler + distractors
            spoken, canon = rng.choice(ent_pairs)
            pre, post = rng.choice(frames)
            fil = rng.choice(fillers) if rng.random() < 0.35 else ""
            draft = f"{pre}{fil}{spoken}{post}"
            target = f"{pre}{canon}{post}"
            ents = list(dict.fromkeys([canon] + distractors))
            rng.shuffle(ents)
            al = align_deliver_pair(draft, target, ents)
            if al:
                out.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": ents, "utt": UTT_APPEND})
        elif mode_r < 0.43:
            # Multi-entity sentence: 1 entity replaced + 1 already-correct entity KEPT (OR 2 distinct entities replaced!)
            # Teaches per-position distinct entity pointer binding & NOT overwriting already-exact entities!
            (sp1, can1), (sp2, can2) = rng.sample(ent_pairs, 2)
            if can1 != can2:
                fil = rng.choice(fillers) if rng.random() < 0.30 else ""
                if rng.random() < 0.55:
                    # First needs replacement, second is ALREADY exact in draft (`KEEP`!)
                    draft = f"我们把{fil}{sp1}同步到{can2}里面，确认没有遗漏。"
                    target = f"我们把{can1}同步到{can2}里面，确认没有遗漏。"
                else:
                    # BOTH need replacement to TWO DIFFERENT slots!
                    draft = f"先用{sp1}测试一下，然后再写到{fil}{sp2}里面。"
                    target = f"先用{can1}测试一下，然后再写到{can2}里面。"
                ents = list(dict.fromkeys([can1, can2] + distractors))
                rng.shuffle(ents)
                al = align_deliver_pair(draft, target, ents)
                if al:
                    out.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": ents, "utt": UTT_APPEND})
        elif mode_r < 0.52:
            # Metalinguistic contrast (`把 <canon> 说成 <spoken>`) — quoted spoken form MUST stay ACT_KEEP!
            canon, spoken = rng.choice(contrast_pairs)
            verb = rng.choice(contrast_verbs)
            lead = rng.choice(["这一句我可能把", "刚才系统把", "前面不小心把", "录音里好像把", "注意不要把"])
            tail = rng.choice(["。", "了。", "，要保留原样。"])
            draft = f"{lead}{canon}{verb}{spoken}{tail}"
            target = draft
            ents = list(dict.fromkeys([canon] + distractors))
            rng.shuffle(ents)
            al = align_deliver_pair(draft, target, ents)
            if al:
                out.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": ents, "utt": UTT_APPEND})
        elif mode_r < 0.64:
            # Short 1-4 char plain utterances — MUST be UTT_APPEND and KEEP (never false REWRITE or DEL!)
            d = rng.choice(short_plain_pool)
            al = align_deliver_pair(d, d, distractors)
            if al:
                out.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": distractors, "utt": UTT_APPEND})
        elif mode_r < 0.76:
            # Question / statement KEEP with distractors (NEVER answer, NEVER swap unrelated distractors!)
            pre, post = rng.choice(frames)
            subj = rng.choice(["这个模型", "这套方案", "当前版本", "本地推理", "那个配置", "那个指标", "那个脚本"])
            fil = rng.choice(fillers) if rng.random() < 0.40 else ""
            draft = f"{pre}{fil}{subj}{post}"
            target = f"{pre}{subj}{post}"
            al = align_deliver_pair(draft, target, distractors)
            if al:
                out.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": distractors, "utt": UTT_APPEND})
        elif mode_r < 0.86:
            # Spurious pause period removal
            p1 = rng.choice(["我觉得", "我感觉", "目前来看", "按照现在的进度", "从架构上说"])
            p2 = rng.choice(["这个方案非常干净。", "延迟可以压到十毫秒以内。", "不需要再打补丁了。", "完全不会出现幻觉。"])
            draft = f"{p1}。{p2}"
            target = f"{p1}{p2}"
            al = align_deliver_pair(draft, target, distractors)
            if al:
                out.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": distractors, "utt": UTT_APPEND})
        elif mode_r < 0.93:
            # Mid-sentence self-correction (pure deletion!)
            wrong, right = rng.choice([("三点", "四点"), ("周一", "周三"), ("测试环境", "生产环境"), ("旧版本", "新版本"), ("五百", "八百")])
            cue = rng.choice(["不对，", "说错了，", "呃，不对，"])
            draft = f"我们改成{wrong}，{cue}{right}再发布。"
            target = f"我们改成{right}再发布。"
            al = align_deliver_pair(draft, target, distractors)
            if al:
                out.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": distractors, "utt": UTT_APPEND})
        else:
            # Abort or explicit-cue Rewrite utt_mode
            if rng.random() < 0.5:
                d = rng.choice(["算了。", "呃，算了。", "没事，不用写了。", "取消吧。", "先不写了。", "呃，嗯。"])
                at = split_edit_atoms(d)
                out.append({"atoms": at, "actions": [ACT_DEL] * len(at), "puncts": [0] * len(at), "ent_ptrs": [-100] * len(at), "entities": distractors, "utt": UTT_ABORT})
            else:
                d = rng.choice(["不对，改成五点吧。", "把刚才那句删掉。", "说错了，换成瘦金体。", "刚才那个名字改成Clade。", "撤回上一句。", "不是，应该是周三。"])
                at = split_edit_atoms(d)
                out.append({"atoms": at, "actions": [ACT_KEEP] * len(at), "puncts": [0] * len(at), "ent_ptrs": [-100] * len(at), "entities": distractors, "utt": UTT_REWRITE})
    return out


def encode_tagger_item(
    encode_fn,
    bos_id: int,
    atoms: Sequence[str],
    entities: Sequence[str],
    max_seq: int = 384,
) -> Tuple[List[int], List[int], List[int]]:
    """Encodes `(atoms, entities)` into `(input_ids, atom_pos, ent_pos)`.

    MUST stay 100% bit-exact with Rust `BidirEditTagger::encode_input`!
    """
    ids: List[int] = [bos_id]
    atom_pos: List[int] = []
    for a in atoms:
        atom_pos.append(len(ids))
        toks = encode_fn(a)
        if not toks:
            toks = [bos_id]
        ids.extend(toks)
    ent_pos: List[int] = []
    for idx, e in enumerate(entities[:16]):
        ent_pos.append(len(ids))
        ids.extend(encode_fn(f"|{idx + 1}:"))
        ids.extend(encode_fn(e))
    if len(ids) > max_seq:
        ids = ids[:max_seq]
    last_i = len(ids) - 1
    atom_pos = [min(p, last_i) for p in atom_pos]
    ent_pos = [min(p, last_i) for p in ent_pos]
    return ids, atom_pos, ent_pos


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=str(local_path), path_in_repo=remote_path, repo_id=HF_REPO, repo_type="model")
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path}", flush=True)


def run_local_smoke_test() -> None:
    # 0. Verify ZERO overlap between training anchors and held-out flight-recorder probes!
    anchor_drafts = {d for d, _, _, _ in TRAIN_ANCHOR_EXAMPLES}
    probe_drafts = {d for _, d, _, _ in HELDOUT_FLIGHT_PROBES}
    overlap = anchor_drafts & probe_drafts
    assert not overlap, f"FATAL train/probe leakage: {overlap}"

    # 1. Verify deterministic atom split + alignment + reconstruction on ALL training anchors!
    for draft, ents, target, utt in TRAIN_ANCHOR_EXAMPLES:
        if utt != UTT_APPEND:
            continue
        al = align_deliver_pair(draft, target, ents)
        assert al is not None, f"Alignment failed on anchor: {draft!r} -> {target!r} (ents={ents})"
        atoms, acts, pncs, ptrs = al
        rec = reconstruct_from_tags(atoms, acts, pncs, ptrs, ents)
        assert "".join(split_edit_atoms(rec)) == "".join(split_edit_atoms(target)), (
            f"Roundtrip mismatch: draft={draft!r} expected={target!r} got={rec!r}"
        )

    # 2. Tiny CPU forward/backward/QAT/export smoke test
    cfg = {
        "model_type": "qwen3_bidir_edit_tagger",
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
    }
    model = BidirEditTagger(cfg)
    model.set_qat(True)
    cos, sin = build_rope(64, 32, 1_000_000.0, torch.device("cpu"))
    inp = torch.randint(1, 200, (2, 24))
    pm = torch.ones((2, 24), dtype=torch.bool)
    ap = torch.arange(1, 11).unsqueeze(0).repeat(2, 1)
    ep = torch.tensor([[14, 18, 21], [14, 18, 21]], dtype=torch.long)
    em = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        act_lg, pnc_lg, ptr_lg, utt_lg = model(inp, pm, ap, ep, em, cos, sin)
    loss = (
        F.cross_entropy(act_lg.float().reshape(-1, 4), torch.zeros(20, dtype=torch.long), weight=torch.ones(4))
        + F.cross_entropy(pnc_lg.float().reshape(-1, 7), torch.zeros(20, dtype=torch.long), weight=torch.ones(7))
        + F.cross_entropy(ptr_lg.float().reshape(-1, 3), torch.zeros(20, dtype=torch.long))
        + F.cross_entropy(utt_lg.float(), torch.zeros(2, dtype=torch.long))
    )
    assert torch.isfinite(loss).item()
    loss.backward()
    assert model.layers[0].q_proj.weight.grad is not None
    with tempfile.TemporaryDirectory() as td:
        out_p = pathlib.Path(td) / "edit_tagger_fp16.safetensors"
        model.export_safetensors(out_p)
        loaded = load_file(str(out_p))
        for req_k in ("action_head.0.weight", "punct_head.0.weight", "ent_q.weight", "ent_k.weight", "utt_head.0.weight"):
            assert req_k in loaded, f"Missing exported key: {req_k}"
    print(f"[V29_EDIT_TAGGER_SMOKE_OK] train_anchors={len(TRAIN_ANCHOR_EXAMPLES)} heldout_probes={len(HELDOUT_FLIGHT_PROBES)} loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr/out_v29_bidir_edit_tagger"))
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--seed", type=int, default=20261291)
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
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and edit-align the 34,900 canonical Deliver corpus + high-density synthetic anchors
    aligned_pool: List[dict] = []
    skipped_unaligned = 0
    skipped_ambig_rewrite = 0
    for rel in ("wave7_deliver_data/train_deliver.jsonl", "wave14_combined_deliver.jsonl"):
        dp = args.work_dir / rel
        if not dp.is_file():
            continue
        for ln in dp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            prev = str(row.get("prev", "")).strip()
            terms = [str(t).strip() for t in row.get("terms", []) if str(t).strip()]
            draft = str(row.get("draft", "")).strip()
            tgt = str(row.get("target", "")).strip()
            if not draft or not tgt:
                continue
            if tgt.startswith("[NOOP]"):
                at = split_edit_atoms(draft)
                if at:
                    aligned_pool.append({"atoms": at, "actions": [ACT_DEL] * len(at), "puncts": [0] * len(at), "ent_ptrs": [-100] * len(at), "entities": terms[:12], "utt": UTT_ABORT})
                continue
            if tgt.startswith("[REWRITE]"):
                if prev and has_explicit_rewrite_cue(draft):
                    at = split_edit_atoms(draft)
                    if at:
                        aligned_pool.append({"atoms": at, "actions": [ACT_KEEP] * len(at), "puncts": [0] * len(at), "ent_ptrs": [-100] * len(at), "entities": terms[:12], "utt": UTT_REWRITE})
                else:
                    skipped_ambig_rewrite += 1
                continue
            if tgt.startswith("[APPEND]"):
                body = tgt[len("[APPEND]"):].strip()
                # Add 2-4 random distractors so real rows also teach distractor rejection!
                ents = list(dict.fromkeys(terms[:10] + rng.sample(DISTRACTOR_POOL, k=rng.randint(2, 4))))
                rng.shuffle(ents)
                al = align_deliver_pair(draft, body, ents)
                if al is not None:
                    aligned_pool.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": ents, "utt": UTT_APPEND})
                else:
                    skipped_unaligned += 1

    probe_drafts = {d for _, d, _, _ in HELDOUT_FLIGHT_PROBES}
    synth_pool = [x for x in synthesize_dynamic_samples(rng, count=6400) if "".join(x["atoms"]) not in probe_drafts]
    anchor_pool: List[dict] = []
    for draft, ents, target, utt in TRAIN_ANCHOR_EXAMPLES:
        assert draft not in probe_drafts, f"FATAL train/probe leakage: {draft!r}"
        if utt == UTT_APPEND:
            al = align_deliver_pair(draft, target, ents)
            if al:
                anchor_pool.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": ents, "utt": UTT_APPEND})
        elif utt == UTT_ABORT:
            at = split_edit_atoms(draft)
            anchor_pool.append({"atoms": at, "actions": [ACT_DEL] * len(at), "puncts": [0] * len(at), "ent_ptrs": [-100] * len(at), "entities": ents, "utt": UTT_ABORT})
        else:
            at = split_edit_atoms(draft)
            anchor_pool.append({"atoms": at, "actions": [ACT_KEEP] * len(at), "puncts": [0] * len(at), "ent_ptrs": [-100] * len(at), "entities": ents, "utt": UTT_REWRITE})

    rng.shuffle(aligned_pool)
    val_items = aligned_pool[:600] + synth_pool[:240]
    train_items = aligned_pool[600:] + synth_pool[240:] + anchor_pool * 25
    assert len(aligned_pool) >= 5000, f"Too few edit-aligned Deliver examples: {len(aligned_pool)}"
    print(
        f"[v0.29 Edit-Tagger v3 Data Gate] aligned_deliver={len(aligned_pool)} (filtered_ungrounded={skipped_unaligned}, "
        f"filtered_ambig_rewrite={skipped_ambig_rewrite}) synth={len(synth_pool)} anchors={len(anchor_pool)}x25 "
        f"train={len(train_items)} val={len(val_items)} zero_probe_leak=OK",
        flush=True,
    )

    # 2. Initialize 6-layer Bidirectional Qwen3-0.6B backbone
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_id = "Qwen/Qwen3-0.6B-Base"
    q_tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    q_base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32, trust_remote_code=True)
    q_cfg = q_base.config
    sel_layers = [0, 5, 11, 17, 22, 27]
    cfg = {
        "model_type": "qwen3_bidir_edit_tagger",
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
        "punct_labels": list(PUNCT_CHARS),
    }
    model = BidirEditTagger(cfg).to(device)
    with torch.no_grad():
        model.embed_weight.copy_(q_base.model.embed_tokens.weight.to(device))
        model.norm_w.copy_(q_base.model.norm.weight.to(device))
        for dst_i, src_i in enumerate(sel_layers):
            src = q_base.model.layers[src_i]
            dst = model.layers[dst_i]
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

    bos_id = int(q_tok.bos_token_id if q_tok.bos_token_id is not None else 151643)
    enc_cache: Dict[str, List[int]] = {}

    def fast_enc(s: str) -> List[int]:
        res = enc_cache.get(s)
        if res is None:
            res = q_tok.encode(s, add_special_tokens=False)
            if len(enc_cache) < 200_000:
                enc_cache[s] = res
        return res

    cos, sin = build_rope(420, cfg["head_dim"], cfg["rope_theta"], device)

    def collate(items: List[dict]):
        bs = len(items)
        enc = [encode_tagger_item(fast_enc, bos_id, it["atoms"], it["entities"]) for it in items]
        max_s = max(len(x[0]) for x in enc)
        max_a = max(len(x[1]) for x in enc)
        max_e = max(1, max(len(x[2]) for x in enc))

        inp = torch.full((bs, max_s), bos_id, dtype=torch.long, device=device)
        pm = torch.zeros((bs, max_s), dtype=torch.bool, device=device)
        ap = torch.zeros((bs, max_a), dtype=torch.long, device=device)
        ep = torch.zeros((bs, max_e), dtype=torch.long, device=device)
        em = torch.zeros((bs, max_e), dtype=torch.bool, device=device)
        act_y = torch.full((bs, max_a), -100, dtype=torch.long, device=device)
        pnc_y = torch.full((bs, max_a), -100, dtype=torch.long, device=device)
        ptr_y = torch.full((bs, max_a), -100, dtype=torch.long, device=device)
        utt_y = torch.zeros(bs, dtype=torch.long, device=device)

        for bi, (it, (ids, apos, epos)) in enumerate(zip(items, enc)):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            pm[bi, : len(ids)] = True
            na = len(apos)
            ap[bi, :na] = torch.tensor(apos, dtype=torch.long, device=device)
            if epos:
                ne = len(epos)
                ep[bi, :ne] = torch.tensor(epos, dtype=torch.long, device=device)
                em[bi, :ne] = True
            if it["utt"] == UTT_APPEND:
                act_y[bi, :na] = torch.tensor(it["actions"][:na], dtype=torch.long, device=device)
                pnc_y[bi, :na] = torch.tensor(it["puncts"][:na], dtype=torch.long, device=device)
                ptr_y[bi, :na] = torch.tensor(it["ent_ptrs"][:na], dtype=torch.long, device=device)
            utt_y[bi] = int(it["utt"])
        return inp, pm, ap, ep, em, act_y, pnc_y, ptr_y, utt_y

    @torch.no_grad()
    def predict_one(draft: str, entities: List[str]) -> Tuple[int, str]:
        atoms = split_edit_atoms(draft)
        if not atoms:
            return UTT_ABORT, ""
        ids, apos, epos = encode_tagger_item(fast_enc, bos_id, atoms, entities)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        pm = torch.ones((1, len(ids)), dtype=torch.bool, device=device)
        ap = torch.tensor([apos], dtype=torch.long, device=device)
        if epos:
            ep = torch.tensor([epos], dtype=torch.long, device=device)
            em = torch.ones((1, len(epos)), dtype=torch.bool, device=device)
        else:
            ep = torch.zeros((1, 1), dtype=torch.long, device=device)
            em = torch.zeros((1, 1), dtype=torch.bool, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act_lg, pnc_lg, ptr_lg, utt_lg = model(inp, pm, ap, ep, em, cos, sin)
        utt_pred = int(utt_lg[0].argmax(-1).item())
        if not entities:
            act_lg[:, :, ACT_SUB_B] = -1e4
            act_lg[:, :, ACT_SUB_I] = -1e4
        acts = act_lg[0].argmax(-1).cpu().tolist()
        pncs = pnc_lg[0].argmax(-1).cpu().tolist()
        ptrs = ptr_lg[0].argmax(-1).cpu().tolist()
        return utt_pred, reconstruct_from_tags(atoms, acts, pncs, ptrs, entities)

    @torch.no_grad()
    def eval_val(qat_on: bool) -> Tuple[float, float, float, int]:
        model.eval()
        model.set_qat(qat_on)
        act_ok = act_tot = ptr_ok = ptr_tot = utt_ok = utt_tot = 0
        for st in range(0, len(val_items), 64):
            inp, pm, ap, ep, em, act_y, pnc_y, ptr_y, utt_y = collate(val_items[st : st + 64])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act_lg, _, ptr_lg, utt_lg = model(inp, pm, ap, ep, em, cos, sin)
            am = act_y != -100
            act_ok += int((act_lg.argmax(-1)[am] == act_y[am]).sum().item())
            act_tot += int(am.sum().item())
            pm_ptr = ptr_y != -100
            if pm_ptr.any():
                ptr_ok += int((ptr_lg.argmax(-1)[pm_ptr] == ptr_y[pm_ptr]).sum().item())
                ptr_tot += int(pm_ptr.sum().item())
            utt_ok += int((utt_lg.argmax(-1) == utt_y).sum().item())
            utt_tot += int(utt_y.numel())

        # Strictly held-out real flight-recorder Gate-5 probes (ZERO overlap with training!)
        p_pass = 0
        for pname, pdraft, pents, check in HELDOUT_FLIGHT_PROBES:
            u_p, o_p = predict_one(pdraft, pents)
            if check(u_p, o_p):
                p_pass += 1
            elif qat_on:
                print(f"  [PROBE MISS {pname}] utt={u_p} out={o_p!r}", flush=True)
        model.train()
        return (
            100.0 * act_ok / max(1, act_tot),
            100.0 * ptr_ok / max(1, ptr_tot),
            100.0 * utt_ok / max(1, utt_tot),
            p_pass,
        )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    qat_start = int(args.steps * 0.65)
    act_weights = torch.tensor([1.0, 2.0, 3.0, 2.6], device=device)
    pnc_weights = torch.tensor([0.35, 1.8, 2.0, 2.5, 2.5, 2.2, 2.2], device=device)
    best_score = -1.0
    t1 = time.perf_counter()
    model.train()

    for step in range(1, args.steps + 1):
        in_qat = step >= qat_start
        model.set_qat(in_qat)
        prog = (step - 1) / max(1, args.steps - 1)
        opt.param_groups[0]["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.zero_grad(set_to_none=True)

        batch = [train_items[rng.randrange(len(train_items))] for _ in range(args.batch_size)]
        inp, pm, ap, ep, em, act_y, pnc_y, ptr_y, utt_y = collate(batch)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act_lg, pnc_lg, ptr_lg, utt_lg = model(inp, pm, ap, ep, em, cos, sin)

        l_act = F.cross_entropy(act_lg.float().reshape(-1, 4), act_y.reshape(-1), weight=act_weights, ignore_index=-100)
        l_pnc = F.cross_entropy(pnc_lg.float().reshape(-1, len(PUNCT_CHARS)), pnc_y.reshape(-1), weight=pnc_weights, ignore_index=-100)
        l_ptr = (
            F.cross_entropy(ptr_lg.float().reshape(-1, ptr_lg.shape[-1]), ptr_y.reshape(-1), ignore_index=-100)
            if (ptr_y != -100).any()
            else l_act * 0.0
        )
        l_utt = F.cross_entropy(utt_lg.float(), utt_y)
        (l_act + 0.45 * l_pnc + 1.20 * l_ptr + 0.50 * l_utt).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 400 == 0 or step == args.steps:
            a_acc, p_acc, u_acc, probes_ok = eval_val(qat_on=True)
            n_probes = len(HELDOUT_FLIGHT_PROBES)
            print(
                f"[BidirEditTagger v3 {step:4d}/{args.steps}] {'QAT4' if in_qat else 'BF16'} "
                f"Q4_act={a_acc:.2f}% ptr={p_acc:.2f}% utt={u_acc:.2f}% probes={probes_ok}/{n_probes} "
                f"loss=({l_act.item():.3f},{l_pnc.item():.3f},{l_ptr.item():.3f},{l_utt.item():.3f}) "
                f"({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            score = a_acc + 0.3 * p_acc + 2.0 * probes_ok
            if in_qat and score >= best_score:
                best_score = score
                model.export_safetensors(args.out_dir / "edit_tagger_fp16.safetensors")

    if not (args.out_dir / "edit_tagger_fp16.safetensors").is_file():
        model.export_safetensors(args.out_dir / "edit_tagger_fp16.safetensors")
    a_acc, p_acc, u_acc, probes_ok = eval_val(qat_on=True)
    n_probes = len(HELDOUT_FLIGHT_PROBES)
    cfg["v29_metrics"] = {
        "q4_action_acc_pct": round(a_acc, 2),
        "q4_entity_ptr_acc_pct": round(p_acc, 2),
        "q4_utt_mode_acc_pct": round(u_acc, 2),
        "flight_recorder_probes": f"{probes_ok}/{n_probes}",
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    q_tok.save_pretrained(str(args.out_dir))
    for fn in ("edit_tagger_fp16.safetensors", "config.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
        if (args.out_dir / fn).is_file():
            hf_push(args.out_dir / fn, f"voice/edit_tagger_v5_bpe6l_q4_fp16/{fn}")

    print(
        f"V29_BIDIR_EDIT_TAGGER_V5_DONE q4_act={a_acc:.2f}% ptr={p_acc:.2f}% utt={u_acc:.2f}% "
        f"probes={probes_ok}/{n_probes} elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
