#!/usr/bin/env python3
"""
Chime Training v2.0 — Verifiable-Reward Reinforcement Learning (GRPO-RLVR) for Deliver Protocol v1.

Runs online Group Relative Policy Optimization (GRPO) with 100%-deterministic, millisecond-fast
programmatic verifiers on top of a pruned 120,384-vocab `Qwen3-ASR-0.6B` SFT checkpoint, keeping
`audio_tower` 100% frozen and using PEFT `disable_adapter()` for zero-extra-VRAM KL anchoring.

Why GRPO-RLVR beats pure SFT on Chime Deliver Protocol v1:
  - Standard token CE treats a harmless 1-char synonym equally to catastrophic protocol bugs
    (`[APP]` truncation #74, Hard-Neg false `[REWRITE]`, trailing-clause swallow #52, or leaked
    asymmetric `,呃` fillers #77).
  - GRPO directly optimizes the exact discrete + continuous sequence invariants from the model's
    own sampled rollouts:
      * R_protocol (+1.0 / -5.0): exact `[APPEND]` / `[REWRITE]` / `[NOOP]`, zero truncated tags.
      * R_action   (+2.0 / -6.0): exact MECE action; -6.0 cliff on Hard-Neg false `[REWRITE]`.
      * R_fidelity ([-4.0, +3.0]): (1 - CER) + heavy cliffs against premature-EOS swallows & loops.
      * R_clean    ([-2.0, +1.5]): zero residual fillers, exact ITN/kebab/path/RAG entity hits.
      * KL anchor  (beta = 0.04): exact non-negative Schulman KL against frozen SFT reference.

Usage:
  # Local verifier unit self-test (no GPU required):
  python3 tools/train_asr_grpo_rlvr.py --self-test

  # Colab A100 GRPO run on top of Wave 12 SFT checkpoint (~15 min):
  python3 -u /content/chime_asr/train_asr_grpo_rlvr.py \
    --work-dir /content/chime_asr \
    --init-safetensors /content/chime_asr/out_wave12_qat_final/model.safetensors \
    --out-dir /content/chime_asr/out_wave12_grpo_merged \
    --steps 400 --group-size 6 --lr 1.5e-5 --beta 0.04
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


VALID_ACTIONS = ("[APPEND]", "[REWRITE]", "[NOOP]")
TRUNCATED_BAD_PREFIXES = ("[APP]", "[APEND]", "[APPEND ", "[REW]", "[REWR]", "[REPL]", "[REWRITE ", "[NOOP ")
RESIDUAL_FILLER_PATS = ("，呃，", "，嗯，", "，呃", "，嗯", ",呃", ",嗯")
LEADING_FILLER_PATS = ("呃，", "嗯，", "呃,", "嗯,")
ASCII_ENTITY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/\-]{1,}")
ZH_NEG_GANG_WORDS = ("抬杠", "杠杆", "杠精", "单杠", "双杠", "横杠")


def char_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def normalized_cer(hyp: str, ref: str) -> float:
    h = re.sub(r"\s+", "", hyp)
    r = re.sub(r"\s+", "", ref)
    if not r:
        return 0.0 if not h else 1.0
    return char_edit_distance(h, r) / float(len(r))


def split_action_and_body(text: str) -> Tuple[str, str, bool]:
    """Returns (action_name, body, is_valid_protocol)."""
    s = text.strip()
    for bad in TRUNCATED_BAD_PREFIXES:
        if s.startswith(bad):
            return "MALFORMED", s[len(bad) :].strip(), False
    if s == "[NOOP]":
        return "NOOP", "", True
    if s.startswith("[NOOP]"):
        # [NOOP] with trailing garbage text is malformed!
        return "NOOP", s[len("[NOOP]") :].strip(), False
    if s.startswith("[APPEND]"):
        return "APPEND", s[len("[APPEND]") :].strip(), True
    if s.startswith("[REWRITE]"):
        return "REWRITE", s[len("[REWRITE]") :].strip(), True
    return "NONE", s, False


def compute_deliver_reward(hyp: str, row: Dict) -> Tuple[float, Dict[str, float]]:
    """
    100% deterministic verifiable reward for Chime Deliver Protocol v1.
    Returns (total_reward, breakdown_dict).
    """
    ref = row["target"].strip()
    prev = row.get("prev", "").strip()
    terms = [t.strip() for t in row.get("terms", []) if t.strip()]

    ref_act, ref_body, _ = split_action_and_body(ref)
    hyp_act, hyp_body, proto_ok = split_action_and_body(hyp)

    # 1. R_protocol: strict exact prefix invariant (#74 `[APP]` cliff = -5.0)
    r_proto = 1.0 if proto_ok else -5.0

    # 2. R_action: exact MECE action + heavy cliff on Hard-Neg false [REWRITE] & false [NOOP]
    if hyp_act == ref_act:
        r_act = 2.0
    elif ref_act == "APPEND" and hyp_act == "REWRITE" and prev:
        r_act = -6.0
    elif ref_act in ("APPEND", "REWRITE") and hyp_act == "NOOP":
        r_act = -5.0
    else:
        r_act = -3.0

    # 3. R_fidelity: continuous (1 - CER) + anti-truncation (#52) & anti-loop cliffs
    if ref_act == "NOOP":
        r_fid = 3.0 if (hyp_act == "NOOP" and not hyp_body) else -2.0
    else:
        cer = normalized_cer(hyp_body, ref_body)
        r_fid = 3.0 * (1.0 - min(1.0, cer))
        ref_clean = re.sub(r"[\s，。！？、,.!?;；：:]+", "", ref_body)
        hyp_clean = re.sub(r"[\s，。！？、,.!?;；：:]+", "", hyp_body)
        ref_len = len(ref_clean)
        hyp_len = len(hyp_clean)
        tail_swallowed = (
            ref_len >= 14
            and hyp_len <= ref_len - 5
            and ref_clean[-4:] not in hyp_clean[-10:]
            and ref_clean[-3:] not in hyp_clean[-8:]
        )
        if (ref_len >= 12 and hyp_len < int(ref_len * 0.65)) or tail_swallowed:
            r_fid -= 3.5  # Premature-EOS / trailing-clause swallow cliff (#52)
        elif hyp_len > int(max(10, ref_len) * 1.40):
            r_fid -= 3.0  # Repetition / hallucination cliff (#64)

    # 4. R_clean: zero residual fillers (#77), exact ASCII/code/RAG entities, natural Chinese negs
    r_clean = 0.0
    if ref_act != "NOOP":
        # 4a. Hesitation filler hygiene
        ref_has_filler = any(p in ref_body for p in RESIDUAL_FILLER_PATS) or any(
            ref_body.startswith(p) for p in LEADING_FILLER_PATS
        )
        hyp_has_filler = any(p in hyp_body for p in RESIDUAL_FILLER_PATS) or any(
            hyp_body.startswith(p) for p in LEADING_FILLER_PATS
        )
        if not ref_has_filler:
            r_clean += -1.5 if hyp_has_filler else 0.5

        # 4b. High-value entity / code-identifier / ITN preservation
        req_tokens = set(ASCII_ENTITY_RE.findall(ref_body))
        for t in terms:
            if t in ref_body:
                req_tokens.add(t)
        if req_tokens:
            hyp_lower_nospace = hyp_body.replace(" ", "")
            missed = [
                tok
                for tok in req_tokens
                if (tok not in hyp_body and tok.replace(" ", "") not in hyp_lower_nospace)
            ]
            r_clean += 1.0 if not missed else -1.0 * min(2.0, len(missed))

        # 4c. Natural Chinese `杠` preservation guard (Mode M3 negative)
        for w in ZH_NEG_GANG_WORDS:
            if w in ref_body and w not in hyp_body:
                r_clean -= 1.5

    total = r_proto + r_act + r_fid + r_clean
    return total, {
        "proto": r_proto,
        "act": r_act,
        "fid": round(r_fid, 3),
        "clean": round(r_clean, 3),
        "total": round(total, 3),
    }


def run_self_test() -> None:
    """Verify every verifiable-reward invariant locally with zero GPU."""
    # 1. Exact #77 perfection vs raw failure
    row77 = {
        "prev": "",
        "terms": ["decision-rs"],
        "draft": "大家可以看一下Decision杠R S是不是，呃需要更新。",
        "target": "[APPEND]大家可以看一下 decision-rs 是不是需要更新。",
    }
    r_good, bd_good = compute_deliver_reward("[APPEND]大家可以看一下 decision-rs 是不是需要更新。", row77)
    r_bad, bd_bad = compute_deliver_reward("[APPEND]大家可以看一下Decision杠R S是不是，呃需要更新。", row77)
    assert r_good >= 7.0 and (r_good - r_bad) >= 4.5, f"#77 check failed: good={bd_good}, bad={bd_bad}"

    # 2. #74 BPE truncated `[APP]` cliff
    row74 = {
        "prev": "",
        "terms": [],
        "draft": "呃，app的话有一个问题就是，模型升级了也应该自动更新。",
        "target": "[APPEND]app的话有一个问题就是，模型升级了也应该自动更新。",
    }
    r_ok74, _ = compute_deliver_reward("[APPEND]app的话有一个问题就是，模型升级了也应该自动更新。", row74)
    r_leak74, bd_leak74 = compute_deliver_reward("[APP]app的话有一个问题就是，模型升级了也应该自动更新。", row74)
    assert r_ok74 - r_leak74 >= 10.0, f"#74 cliff too small: ok={r_ok74}, leak={bd_leak74}"

    # 3. Hard-Neg False [REWRITE] cliff (Wave 11 regression guard!)
    row_hn = {
        "prev": "明天下午三点开会。",
        "terms": [],
        "draft": "不对，我是想问下会议室订好了没有？",
        "target": "[APPEND]不对，我是想问下会议室订好了没有？",
    }
    r_hn_ok, _ = compute_deliver_reward("[APPEND]不对，我是想问下会议室订好了没有？", row_hn)
    r_hn_fr, bd_hn_fr = compute_deliver_reward("[REWRITE]不对，我是想问下会议室订好了没有？", row_hn)
    assert r_hn_ok - r_hn_fr >= 8.0, f"Hard-Neg cliff too small: ok={r_hn_ok}, fr={bd_hn_fr}"

    # 4. #52 Premature-EOS swallow cliff
    row52 = {
        "prev": "",
        "terms": [],
        "draft": "总之不要让 GPU 闲着，让 GPU 能够，呃，去干那些有高价值的事情。",
        "target": "[APPEND]总之不要让 GPU 闲着，让 GPU 能够去干那些有高价值的事情。",
    }
    r_52_ok, _ = compute_deliver_reward("[APPEND]总之不要让 GPU 闲着，让 GPU 能够去干那些有高价值的事情。", row52)
    r_52_sw, bd_52_sw = compute_deliver_reward("[APPEND]总之不要让 GPU 闲着，让 GPU 能够。", row52)
    assert r_52_ok - r_52_sw >= 4.0, f"#52 swallow cliff too small: ok={r_52_ok}, sw={bd_52_sw}"

    # 5. Natural Chinese `抬杠` preservation
    row_neg = {
        "prev": "",
        "terms": [],
        "draft": "不要为了反对而抬杠，这个杠杆比例其实很稳健。",
        "target": "[APPEND]不要为了反对而抬杠，这个杠杆比例其实很稳健。",
    }
    r_neg_ok, _ = compute_deliver_reward("[APPEND]不要为了反对而抬杠，这个杠杆比例其实很稳健。", row_neg)
    r_neg_bad, _ = compute_deliver_reward("[APPEND]不要为了反对而抬-，这个-杆比例其实很稳健。", row_neg)
    assert r_neg_ok - r_neg_bad >= 3.0

    # 6. [NOOP] exact vs false swallow
    row_noop = {"prev": "", "terms": [], "draft": "呃……算了没事", "target": "[NOOP]"}
    r_noop_ok, _ = compute_deliver_reward("[NOOP]", row_noop)
    r_noop_bad, _ = compute_deliver_reward("[NOOP]算了没事", row_noop)
    assert r_noop_ok > 5.0 and r_noop_bad < 0.0

    print("[GRPO-RLVR Self-Test] ALL 6 VERIFIER INVARIANTS PASSED!")
    print(f"  #77 good={bd_good} vs bad={bd_bad}")
    print(f"  #74 leak={bd_leak74} | HardNeg FR={bd_hn_fr} | #52 swallow={bd_52_sw}")


def build_stratified_prompt_pool(work_dir: Path, seed: int = 202612) -> List[Dict]:
    rng = random.Random(seed)

    def read_jsonl(p: Path) -> List[Dict]:
        if not p.is_file():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    w7 = read_jsonl(work_dir / "wave7_deliver_data/train_deliver.jsonl")
    w11 = read_jsonl(work_dir / "wave11_combined_deliver.jsonl")
    w12 = read_jsonl(work_dir / "wave12_graduation_deliver.jsonl")

    hard_cues = ("不对", "不是", "算了", "重说", "不用", "删掉", "不要", "改成", "换成")
    bucket_hard_neg = [
        r
        for r in w7
        if r.get("prev", "").strip()
        and r.get("target", "").startswith("[APPEND]")
        and (
            "neg" in str(r.get("category", "")).lower()
            or any(c in r.get("draft", "") for c in hard_cues)
        )
    ]
    bucket_core = [
        r
        for r in w7
        if r.get("target", "").startswith("[REWRITE]")
        or r.get("target", "").startswith("[NOOP]")
        or "pause" in str(r.get("category", "")).lower()
        or "itn" in str(r.get("category", "")).lower()
    ]

    # Build a stratified pool of 4,000 prompts (30% Hard-Neg, 25% W12 Grad, 25% W10/11 Frontier, 20% Core)
    pool: List[Dict] = []
    for bucket, quota in [
        (bucket_hard_neg, 1200),
        (w12, 1000),
        (w11, 1000),
        (bucket_core or w7, 800),
    ]:
        if not bucket:
            continue
        for _ in range(quota):
            pool.append(rng.choice(bucket))
    rng.shuffle(pool)
    print(
        f"[GRPO Pool] Built {len(pool)} stratified prompts "
        f"(hard_neg_src={len(bucket_hard_neg)}, w12_src={len(w12)}, w11_src={len(w11)}, core_src={len(bucket_core)})",
        flush=True,
    )
    return pool


def train_grpo(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
    from safetensors.torch import load_file, save_file

    sys.path.insert(0, str(args.work_dir))
    from train_asr_wave5_deliver import build_deliver_prompt_text

    class PureLoraLinear(nn.Module):
        """Zero-dependency pure PyTorch LoRA wrapper with instant `enabled` toggle for KL ref."""

        def __init__(self, base: nn.Linear, r: int, alpha: float) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.r = r
            self.scale = alpha / float(r)
            self.enabled = True
            self.lora_a = nn.Parameter(
                torch.randn(r, base.in_features, device=base.weight.device, dtype=torch.float32)
                * (1.0 / math.sqrt(base.in_features))
            )
            self.lora_b = nn.Parameter(
                torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            if not self.enabled:
                return out
            delta = (x.float() @ self.lora_a.T) @ self.lora_b.T
            return out + (delta * self.scale).to(out.dtype)

        def merge_into_base(self) -> nn.Linear:
            with torch.no_grad():
                delta = (self.lora_b @ self.lora_a) * self.scale
                self.base.weight.data.add_(delta.to(self.base.weight.dtype))
            return self.base

    def attach_pure_lora(root: nn.Module, r: int, alpha: float) -> List[PureLoraLinear]:
        targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
        wrapped: List[PureLoraLinear] = []
        for _, module in root.named_modules():
            for child_name in list(module._modules.keys()):
                child = module._modules[child_name]
                if child_name in targets and isinstance(child, nn.Linear):
                    mod = PureLoraLinear(child, r=r, alpha=alpha)
                    module._modules[child_name] = mod
                    wrapped.append(mod)
        return wrapped

    def merge_pure_lora(root: nn.Module) -> None:
        for _, module in root.named_modules():
            for child_name in list(module._modules.keys()):
                child = module._modules[child_name]
                if isinstance(child, PureLoraLinear):
                    module._modules[child_name] = child.merge_into_base()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p06 = Path(
        "/root/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-0.6B/snapshots/"
        "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
    )
    if not p06.is_dir():
        from huggingface_hub import snapshot_download

        p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))

    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text(encoding="utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab = int(vocab_map["orig_vocab_size"])
    new_vocab = int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)

    processor = Qwen3ASRProcessor.from_pretrained(str(p06), fix_mistral_regex=True)
    tok = processor.tokenizer
    im_end_new = int(sp["<|im_end|>"])
    eos_new = int(sp["<|endoftext|>"])
    student_eos = [im_end_new, eos_new]

    def encode_pruned(text: str) -> List[int]:
        orig = tok(text, add_special_tokens=False)["input_ids"]
        out = []
        for oi in orig:
            ni = int(old_to_new_cpu[oi]) if 0 <= oi < orig_vocab else -1
            if ni >= 0:
                out.append(ni)
        return out

    def decode_pruned(ids: List[int]) -> str:
        orig_ids = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in student_eos]
        return tok.decode(orig_ids, skip_special_tokens=True).strip()

    # Load pruned 120K-vocab model + init weights
    model = Qwen3ASRForConditionalGeneration.from_pretrained(str(p06), dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        pruned_w = model.thinker.model.embed_tokens.weight.data[keep_ids_gpu].clone()
    new_emb = nn.Embedding(new_vocab, pruned_w.shape[1], device=device, dtype=torch.bfloat16)
    new_emb.weight = nn.Parameter(pruned_w)
    model.thinker.model.embed_tokens = new_emb
    model.thinker.lm_head = nn.Linear(pruned_w.shape[1], new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    model.thinker.lm_head.weight = model.thinker.model.embed_tokens.weight
    model.thinker.config.text_config.vocab_size = new_vocab
    model.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
    model.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    model.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    sd = load_file(str(args.init_safetensors), device=str(device))
    thinker_sd = {k.removeprefix("thinker."): v.to(dtype=torch.bfloat16) for k, v in sd.items()}
    model.thinker.load_state_dict(thinker_sd, strict=False)
    model.thinker.lm_head.weight = model.thinker.model.embed_tokens.weight
    print(f"[GRPO] Loaded init checkpoint {args.init_safetensors}", flush=True)

    # Freeze all base weights; attach pure-PyTorch LoRA ONLY to text decoder projections.
    for p in model.thinker.parameters():
        p.requires_grad = False
    lora_mods = attach_pure_lora(model.thinker.model, r=args.lora_r, alpha=float(args.lora_r * 2))
    trainable_params = [p for p in model.thinker.parameters() if p.requires_grad]
    print(
        f"[GRPO] Attached {len(lora_mods)} pure-PyTorch LoRA layers | "
        f"trainable params: {sum(p.numel() for p in trainable_params):,}",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    pool = build_stratified_prompt_pool(args.work_dir, seed=args.seed)
    rng = random.Random(args.seed)

    def seq_logprobs(full_ids: torch.Tensor, prompt_len: int, attn_mask: torch.Tensor) -> torch.Tensor:
        """Compute per-token log p(y_t | x, y_<t) for completion tokens [prompt_len:]."""
        out = model.thinker.model(input_ids=full_ids[:, :-1], attention_mask=attn_mask[:, :-1])
        logits = model.thinker.lm_head(out.last_hidden_state).float()
        logp_all = F.log_softmax(logits, dim=-1)
        targets = full_ids[:, 1:]
        tok_logp = logp_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return tok_logp[:, prompt_len - 1 :]

    t0 = time.perf_counter()
    rew_hist: List[float] = []
    kl_hist: List[float] = []
    skipped = 0

    for step in range(1, args.steps + 1):
        # Cosine LR schedule
        prog = (step - 1) / max(1, args.steps - 1)
        lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr_now

        row = rng.choice(pool)
        prompt_str = build_deliver_prompt_text(
            prev=row.get("prev", ""), terms=row.get("terms", []), draft=row["draft"]
        )
        p_ids = encode_pruned(prompt_str)
        if not p_ids or len(p_ids) > 320:
            continue
        prompt_len = len(p_ids)
        max_new = max(36, min(180, len(row["draft"]) * 2 + 24))

        # 1. Sample G rollouts (1 greedy + G-1 stochastic) in batched inference mode!
        model.thinker.eval()
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            # Greedy rollout (anchor)
            out_greedy = model.thinker.generate(
                input_ids=p_tensor,
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_id=student_eos,
                pad_token_id=eos_new,
            )
            # Stochastic group rollouts
            n_stoch = max(1, args.group_size - 1)
            out_stoch = model.thinker.generate(
                input_ids=p_tensor.repeat(n_stoch, 1),
                max_new_tokens=max_new,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                eos_token_id=student_eos,
                pad_token_id=eos_new,
            )

        completions: List[List[int]] = []
        for seq in [out_greedy[0].tolist()] + [out_stoch[i].tolist() for i in range(n_stoch)]:
            comp = seq[prompt_len:]
            # Trim after first EOS while keeping the EOS token itself in the sequence
            trimmed = []
            for tid in comp:
                trimmed.append(tid)
                if tid in student_eos:
                    break
            if not trimmed:
                trimmed = [im_end_new]
            completions.append(trimmed)

        # 2. Score every rollout with 100% deterministic verifiable rewards
        rewards = []
        for comp in completions:
            hyp_txt = decode_pruned(comp)
            r_val, _ = compute_deliver_reward(hyp_txt, row)
            rewards.append(r_val)
        rew_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        rew_hist.append(float(rew_t[0].item()))  # track greedy rollout reward!

        std = float(rew_t.std().item())
        if std < 1e-4:
            skipped += 1
            if step % 25 == 0 or step == args.steps:
                mean_r = sum(rew_hist[-25:]) / max(1, len(rew_hist[-25:]))
                mean_kl = sum(kl_hist[-25:]) / max(1, len(kl_hist[-25:]))
                print(
                    f"[GRPO {step:4d}/{args.steps}] greedy_rew={mean_r:+.3f} kl={mean_kl:.4f} "
                    f"skipped={skipped} lr={lr_now:.2e} ({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
            continue

        adv = ((rew_t - rew_t.mean()) / (rew_t.std() + 1e-6)).clamp(-3.0, 3.0)

        # Pad group sequences to common length for a single batched forward/backward pass!
        max_comp = max(len(c) for c in completions)
        full_len = prompt_len + max_comp
        G = len(completions)
        full_ids = torch.full((G, full_len), eos_new, dtype=torch.long, device=device)
        attn_mask = torch.zeros((G, full_len), dtype=torch.long, device=device)
        comp_mask = torch.zeros((G, max_comp), dtype=torch.float32, device=device)
        for i, comp in enumerate(completions):
            full_ids[i, :prompt_len] = torch.tensor(p_ids, dtype=torch.long, device=device)
            full_ids[i, prompt_len : prompt_len + len(comp)] = torch.tensor(comp, dtype=torch.long, device=device)
            attn_mask[i, : prompt_len + len(comp)] = 1
            comp_mask[i, : len(comp)] = 1.0

        # 3. Reference policy log-probs with ZERO extra VRAM via `enabled = False`
        with torch.no_grad():
            for m in lora_mods:
                m.enabled = False
            ref_logp = seq_logprobs(full_ids, prompt_len, attn_mask)
            for m in lora_mods:
                m.enabled = True

        # 4. Trainable policy forward + GRPO loss + Schulman KL
        model.thinker.train()
        cur_logp = seq_logprobs(full_ids, prompt_len, attn_mask)
        old_logp = cur_logp.detach()
        ratio = torch.exp(cur_logp - old_logp)
        clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
        adv_tok = adv.unsqueeze(-1)
        pg_loss = -torch.minimum(ratio * adv_tok, clipped * adv_tok)

        # Exact non-negative Schulman KL estimator: exp(log_ref - log_cur) - (log_ref - log_cur) - 1
        log_diff = (ref_logp - cur_logp).clamp(-10.0, 10.0)
        kl_tok = torch.exp(log_diff) - log_diff - 1.0

        denom = comp_mask.sum().clamp_min(1.0)
        loss = ((pg_loss + args.beta * kl_tok) * comp_mask).sum() / denom
        mean_kl_step = float(((kl_tok.detach() * comp_mask).sum() / denom).item())
        kl_hist.append(mean_kl_step)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            mean_r = sum(rew_hist[-25:]) / max(1, len(rew_hist[-25:]))
            mean_kl = sum(kl_hist[-25:]) / max(1, len(kl_hist[-25:]))
            print(
                f"[GRPO {step:4d}/{args.steps}] greedy_rew={mean_r:+.3f} kl={mean_kl:.4f} "
                f"loss={float(loss.item()):+.4f} skipped={skipped} lr={lr_now:.2e} ({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )

    # Merge pure-PyTorch LoRA back cleanly and export FP16 safetensors!
    merge_pure_lora(model.thinker.model)
    model.thinker.lm_head.weight = model.thinker.model.embed_tokens.weight
    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_sd = {}
    for k, v in model.thinker.state_dict().items():
        if k == "lm_head.weight":
            continue
        export_sd[f"thinker.{k}"] = v.detach().to(dtype=torch.float16).cpu().contiguous()
    out_st = args.out_dir / "model.safetensors"
    save_file(export_sd, str(out_st))
    print(
        f"[GRPO Complete] Exported {len(export_sd)} FP16 tensors -> {out_st} "
        f"in {time.perf_counter() - t0:.1f}s (skipped={skipped}/{args.steps})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Chime Training v2.0 — Verifiable-Reward GRPO-RLVR Trainer")
    ap.add_argument("--self-test", action="store_true", help="Run local deterministic verifier unit tests")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/chime_asr"))
    ap.add_argument("--init-safetensors", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/content/chime_asr/out_wave12_grpo_merged"))
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty weight against frozen SFT reference")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=202612)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.init_safetensors is None:
        ap.error("--init-safetensors is required unless --self-test is set")
    train_grpo(args)


if __name__ == "__main__":
    main()
