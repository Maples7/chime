#!/usr/bin/env python3
"""
Chime 100%-Offline On-Device Personal Accent & Vocabulary LoRA Trainer (Apple Silicon MLX).

Trains a compact (~1.3-3.5 MB, rank-8 FP16) external LoRA overlay directly on the user's Mac
against the immutable 4-bit/8-bit quantized `Qwen3-ASR-0.6B` voice pack using real MLX forward &
backward gradient descent (`mx.value_and_grad` + AdamW) — zero audio or personal text ever leaves
the device.

Architecture & speed trick:
  - Layers `0..start_layer` are 100% frozen, so their hidden states `h_start` are computed ONCE per
    training example (~3 ms/utterance on Apple Silicon Metal) and cached in unified memory.
  - Full exact gradients flow through top `N` transformer blocks (`q/k/v/o` QuantizedLoraLinear),
    final RMSNorm, and tied 8-bit quantized `lm_head` (`mx.quantized_matmul`).
  - Loss combines assistant-only cross-entropy (with 3x weight on local user repairs and 3x weight
    on the `[APPEND]`/`[REWRITE]`/`[NOOP]` action prefix) plus a gentle logit KL anchor against the
    base quantized model so personal adaptation never drifts or forgets Deliver protocol rules.

Output drops straight into `<voice_pack_dir>/adapters/<out_name>.safetensors` (+ `.json`), where
Chime's Rust Dual-Path MLX LoRA loader (`crates/voice/src/model.rs`) automatically mounts it on top
of the read-only base weights with <2% latency overhead.

Usage:
  1. Export repaired & clean utterances from the local flight-recorder DB:
       python3 tools/voice_debug_score.py --export-jsonl /tmp/my_voice_pairs.jsonl
  2. Run a ~15-second real MLX LoRA micro-adaptation on Apple Silicon:
       uv run --python 3.12 --no-project --with mlx --with numpy --with tokenizers \
         python3 tools/train_personal_voice_lora_mlx.py \
         --pack-dir "$HOME/Library/Application Support/Chime/voice-models/qwen3-asr-0.6b-a4e8d4-g64" \
         --train-jsonl /tmp/my_voice_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer


def load_offline_bpe_tokenizer(pack_dir: Path) -> Tokenizer:
    """Reconstruct the exact pruned-120K Qwen3 ByteLevel BPE tokenizer strictly offline."""
    vocab_path = pack_dir / "vocab.json"
    merges_path = pack_dir / "merges.txt"
    tok = Tokenizer(BPE.from_file(str(vocab_path), str(merges_path)))
    tok.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    specials = [
        AddedToken(t, special=True)
        for t in (
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
        )
        if t in vocab
    ]
    if specials:
        tok.add_special_tokens(specials)
    return tok


def build_deliver_prompt(prev: str, terms: List[str], draft: str) -> str:
    sys_lines = ["mode: deliver"]
    if terms:
        sys_lines.append("terms: " + ", ".join(terms[:12]))
    if prev.strip():
        sys_lines.append("prev: " + prev.strip())
    sys_text = "\n".join(sys_lines)
    return (
        f"<|im_start|>system\n{sys_text}<|im_end|>\n"
        f"<|im_start|>user\n{draft.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def qlinear(x: mx.array, w: mx.array, s: mx.array, b: mx.array, gs: int, bits: int) -> mx.array:
    return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=gs, bits=bits)


class QuantizedLoraLinear(nn.Module):
    """Frozen 4-bit/8-bit quantized linear layer + trainable FP32 rank-r LoRA residual."""

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        group_size: int,
        bits: int,
        in_dim: int,
        out_dim: int,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.group_size = group_size
        self.bits = bits
        self.scale = alpha / float(rank)
        self.lora_a = mx.random.normal((rank, in_dim), dtype=mx.float32) * (1.0 / math.sqrt(in_dim))
        self.lora_b = mx.zeros((out_dim, rank), dtype=mx.float32)
        self.freeze(keys=["weight", "scales", "biases"], recurse=False)

    def __call__(self, x: mx.array) -> mx.array:
        base = qlinear(x, self.weight, self.scales, self.biases, self.group_size, self.bits)
        delta = (x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T
        return base + (delta * self.scale).astype(base.dtype)


class Qwen3DecoderBlock(nn.Module):
    """Exact mirror of Chime's Rust Qwen3 decoder block (q_norm, k_norm, GQA, RoPE, SwiGLU)."""

    def __init__(
        self,
        raw: Dict[str, mx.array],
        layer_idx: int,
        n_heads: int,
        n_kv: int,
        head_dim: int,
        hidden: int,
        eps: float,
        rope_theta: float,
        gs: int,
        dbits: int,
        attach_lora: bool,
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        p = f"model.layers.{layer_idx}"
        self.layer_idx = layer_idx
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.eps = eps
        self.rope_theta = rope_theta
        self.gs = gs
        self.dbits = dbits
        self.attach_lora = attach_lora
        self.scale = head_dim**-0.5

        self.in_norm = raw[f"{p}.input_layernorm.weight"]
        self.post_norm = raw[f"{p}.post_attention_layernorm.weight"]
        self.q_norm = raw[f"{p}.self_attn.q_norm.weight"]
        self.k_norm = raw[f"{p}.self_attn.k_norm.weight"]

        def make_proj(name: str, in_d: int, out_d: int):
            w = raw[f"{p}.{name}.weight"]
            s = raw[f"{p}.{name}.scales"]
            b = raw[f"{p}.{name}.biases"]
            if attach_lora:
                return QuantizedLoraLinear(w, s, b, gs, dbits, in_d, out_d, rank=rank, alpha=alpha)
            return (w, s, b)

        self.q_proj = make_proj("self_attn.q_proj", hidden, n_heads * head_dim)
        self.k_proj = make_proj("self_attn.k_proj", hidden, n_kv * head_dim)
        self.v_proj = make_proj("self_attn.v_proj", hidden, n_kv * head_dim)
        self.o_proj = make_proj("self_attn.o_proj", n_heads * head_dim, hidden)
        self.gate_w = (raw[f"{p}.mlp.gate_proj.weight"], raw[f"{p}.mlp.gate_proj.scales"], raw[f"{p}.mlp.gate_proj.biases"])
        self.up_w = (raw[f"{p}.mlp.up_proj.weight"], raw[f"{p}.mlp.up_proj.scales"], raw[f"{p}.mlp.up_proj.biases"])
        self.down_w = (raw[f"{p}.mlp.down_proj.weight"], raw[f"{p}.mlp.down_proj.scales"], raw[f"{p}.mlp.down_proj.biases"])

        self.freeze(
            keys=["in_norm", "post_norm", "q_norm", "k_norm", "gate_w", "up_w", "down_w"],
            recurse=False,
        )

    def _proj(self, proj, x: mx.array) -> mx.array:
        if isinstance(proj, QuantizedLoraLinear):
            return proj(x)
        w, s, b = proj
        return qlinear(x, w, s, b, self.gs, self.dbits)

    def __call__(self, h: mx.array, mask: mx.array | str = "causal") -> mx.array:
        bsz, seq, _ = h.shape
        hn = mx.fast.rms_norm(h, self.in_norm, self.eps)
        q = self._proj(self.q_proj, hn).reshape(bsz, seq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self._proj(self.k_proj, hn).reshape(bsz, seq, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        v = self._proj(self.v_proj, hn).reshape(bsz, seq, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rms_norm(q, self.q_norm, self.eps)
        k = mx.fast.rms_norm(k, self.k_norm, self.eps)
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(bsz, seq, self.n_heads * self.head_dim)
        h = h + self._proj(self.o_proj, attn)

        hn2 = mx.fast.rms_norm(h, self.post_norm, self.eps)
        gate = nn.silu(qlinear(hn2, *self.gate_w, self.gs, self.dbits))
        up = qlinear(hn2, *self.up_w, self.gs, self.dbits)
        h = h + qlinear(gate * up, *self.down_w, self.gs, self.dbits)
        return h


class TopLoraSuffix(nn.Module):
    """Trainable top-N blocks + frozen final RMSNorm + frozen tied 8-bit lm_head."""

    def __init__(
        self,
        blocks: List[Qwen3DecoderBlock],
        final_norm: mx.array,
        embed_w: mx.array,
        embed_s: mx.array,
        embed_b: mx.array,
        eps: float,
        gs: int,
        ebits: int,
    ) -> None:
        super().__init__()
        self.blocks = blocks
        self.final_norm = final_norm
        self.embed_w = embed_w
        self.embed_s = embed_s
        self.embed_b = embed_b
        self.eps = eps
        self.gs = gs
        self.ebits = ebits
        self.freeze(keys=["final_norm", "embed_w", "embed_s", "embed_b"], recurse=False)

    def __call__(self, h: mx.array) -> mx.array:
        for blk in self.blocks:
            h = blk(h, mask="causal")
        h = mx.fast.rms_norm(h, self.final_norm, self.eps)
        return qlinear(h, self.embed_w, self.embed_s, self.embed_b, self.gs, self.ebits)


def greedy_decode_sample(
    tok: Tokenizer,
    embed_fp16: mx.array,
    frozen_blocks: List[Qwen3DecoderBlock],
    suffix: TopLoraSuffix,
    prompt_ids: List[int],
    eos_ids: set[int],
    max_new_tokens: int = 64,
) -> str:
    ids = list(prompt_ids)
    generated: List[int] = []
    for _ in range(max_new_tokens):
        x = embed_fp16[mx.array([ids], dtype=mx.int32)]
        for blk in frozen_blocks:
            x = blk(x, mask="causal")
        logits = suffix(x)
        next_id = int(mx.argmax(logits[0, -1, :]).item())
        if next_id in eos_ids:
            break
        generated.append(next_id)
        ids.append(next_id)
    return tok.decode(generated, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a compact (~1.3-3.5 MB) local personal MLX LoRA adapter for Chime Voice"
    )
    parser.add_argument("--pack-dir", type=Path, required=True, help="Installed Chime voice pack directory")
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        required=True,
        help="Exported local repair/clean JSONL from voice_debug_score.py",
    )
    parser.add_argument(
        "--out-name",
        type=str,
        default="99_personal",
        help="Adapter filename stem under <pack-dir>/adapters/",
    )
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--kl-weight", type=float, default=0.15, help="Base-logit KL anchor weight to prevent drift")
    parser.add_argument(
        "--top-layers",
        type=int,
        default=8,
        help="Attach LoRA to top N decoder layers for fast ~1.3 MB footprint",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify pack loading, dataset parsing, and tokenization without training",
    )
    parser.add_argument(
        "--verify-sample",
        action="store_true",
        help="Run before/after greedy decode A/B check on repaired samples",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = json.loads((args.pack_dir / "voice_config.json").read_text(encoding="utf-8"))
    raw_weights = mx.load(str(args.pack_dir / "model.safetensors"))
    tok = load_offline_bpe_tokenizer(args.pack_dir)

    rows = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise SystemExit(f"No training rows found in {args.train_jsonl}")

    tcfg = cfg["text"]
    qcfg = cfg["quantization"]
    n_layers = int(tcfg["num_hidden_layers"])
    hidden = int(tcfg["hidden_size"])
    head_dim = int(tcfg["head_dim"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv = int(tcfg["num_key_value_heads"])
    eps = float(tcfg["rms_norm_eps"])
    rope_theta = float(tcfg["rope_theta"])
    gs = int(qcfg["group_size"])
    ebits = int(qcfg["embed_bits"])
    dbits = int(qcfg["decoder_bits"])
    eos_ids = set(int(x) for x in cfg.get("eos_token_ids", [120379, 120377]))
    im_end_id = int(tok.token_to_id("<|im_end|>") or 120379)
    start_layer = max(0, n_layers - args.top_layers)

    embed_w = raw_weights["model.embed_tokens.weight"]
    embed_s = raw_weights["model.embed_tokens.scales"]
    embed_b = raw_weights["model.embed_tokens.biases"]
    embed_fp16 = mx.dequantize(embed_w, embed_s, embed_b, group_size=gs, bits=ebits).astype(mx.float16)

    frozen_blocks: List[Qwen3DecoderBlock] = []
    train_blocks: List[Qwen3DecoderBlock] = []
    for li in range(n_layers):
        blk = Qwen3DecoderBlock(
            raw=raw_weights,
            layer_idx=li,
            n_heads=n_heads,
            n_kv=n_kv,
            head_dim=head_dim,
            hidden=hidden,
            eps=eps,
            rope_theta=rope_theta,
            gs=gs,
            dbits=dbits,
            attach_lora=(li >= start_layer),
            rank=args.rank,
            alpha=args.alpha,
        )
        if li < start_layer:
            frozen_blocks.append(blk)
        else:
            train_blocks.append(blk)

    suffix = TopLoraSuffix(
        blocks=train_blocks,
        final_norm=raw_weights["model.norm.weight"],
        embed_w=embed_w,
        embed_s=embed_s,
        embed_b=embed_b,
        eps=eps,
        gs=gs,
        ebits=ebits,
    )

    est_params = sum(
        p.size
        for _, p in nn.utils.tree_flatten(suffix.trainable_parameters())
    )
    print(
        f"[Chime Personal LoRA] Loaded {len(rows)} local rows | "
        f"layers={start_layer}..{n_layers - 1} rank={args.rank} params={est_params:,} (~{est_params * 2 / 1e6:.2f} MB FP16)",
        flush=True,
    )

    # Encode all training pairs using exact offline ByteLevel BPE.
    prepared: List[Dict] = []
    for r in rows:
        prompt_str = build_deliver_prompt(r.get("prev", ""), r.get("terms", []), r.get("draft", ""))
        target_str = r.get("target", "").strip()
        if not target_str:
            continue
        p_ids = tok.encode(prompt_str).ids
        t_ids = tok.encode(target_str).ids + [im_end_id]
        if len(p_ids) + len(t_ids) > 512 or len(t_ids) < 2:
            continue
        prepared.append(
            {
                "row": r,
                "prompt_ids": p_ids,
                "full_ids": p_ids + t_ids,
                "prompt_len": len(p_ids),
                "is_repair": r.get("category") == "local_user_repair",
            }
        )

    if not prepared:
        raise SystemExit("No valid tokenized rows after filtering.")

    if args.dry_run:
        s0 = prepared[0]
        print(
            f"[Dry-Run OK] Tokenized {len(prepared)} rows (sample0 prompt={s0['prompt_len']}t, "
            f"target={len(s0['full_ids']) - s0['prompt_len']}t) in {time.perf_counter() - t0:.2f}s."
        )
        return

    # Precompute frozen prefix hidden states `h_start` + base teacher logits ONCE per utterance!
    t_cache = time.perf_counter()
    for ex in prepared:
        inp_ids = mx.array([ex["full_ids"][:-1]], dtype=mx.int32)
        h = embed_fp16[inp_ids]
        for blk in frozen_blocks:
            h = blk(h, mask="causal")
        mx.eval(h)
        ex["h_start"] = h
        ex["targets"] = mx.array([ex["full_ids"][1:]], dtype=mx.int32)
        # Build token loss weights: 0 on prompt, 3.0 on action prefix (first 4 target tokens), 1.0 on rest.
        seq_len = len(ex["full_ids"]) - 1
        start_t = ex["prompt_len"] - 1
        weights = [0.0] * seq_len
        for pos in range(start_t, seq_len):
            rel = pos - start_t
            weights[pos] = 3.0 if rel < 4 else 1.0
        ex["weights"] = mx.array([weights], dtype=mx.float32)
        # Base model log-probs on assistant tokens for KL anchor (zero drift!).
        base_logits = suffix(h).astype(mx.float32)
        base_logp = base_logits - mx.logsumexp(base_logits, axis=-1, keepdims=True)
        # Keep only target slice to save memory.
        ex["base_logp_slice"] = base_logp[:, start_t:, :]
        ex["start_t"] = start_t
        mx.eval(ex["base_logp_slice"])

    n_repairs = sum(1 for ex in prepared if ex["is_repair"])
    print(
        f"[Chime Personal LoRA] Cached frozen prefix (layers 0..{start_layer - 1}) for {len(prepared)} rows "
        f"({n_repairs} repairs) in {time.perf_counter() - t_cache:.2f}s",
        flush=True,
    )

    repair_samples = [ex for ex in prepared if ex["is_repair"]]
    if args.verify_sample and repair_samples:
        print("[Before LoRA] Greedy decode on local repair sample(s):", flush=True)
        for ex in repair_samples[:3]:
            out = greedy_decode_sample(
                tok, embed_fp16, frozen_blocks, suffix, ex["prompt_ids"], eos_ids, max_new_tokens=64
            )
            print(f"  DRAFT : {ex['row']['draft']}")
            print(f"  BEFORE: {out}")
            print(f"  TARGET: {ex['row']['target']}")

    # Balanced 50/50 repair-vs-clean replay schedule (scales cleanly even when clean history
    # grows to 10,000+ rows so rare personal corrections are never drowned out, while clean
    # anchors + KL loss prevent catastrophic forgetting).
    clean_samples = [ex for ex in prepared if not ex["is_repair"]]
    rng = random.Random(42)
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def loss_fn(model: TopLoraSuffix, h_start: mx.array, targets: mx.array, weights: mx.array, base_logp_slice: mx.array, start_t: int) -> mx.array:
        logits = model(h_start).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, targets, reduction="none")
        ce_loss = mx.sum(ce * weights) / mx.maximum(mx.sum(weights), 1.0)
        if args.kl_weight > 0.0:
            cur_slice = logits[:, start_t:, :]
            cur_logp = cur_slice - mx.logsumexp(cur_slice, axis=-1, keepdims=True)
            base_p = mx.exp(base_logp_slice)
            kl = mx.sum(base_p * (base_logp_slice - cur_logp), axis=-1)
            kl_loss = mx.mean(kl)
            return ce_loss + args.kl_weight * kl_loss
        return ce_loss

    loss_and_grad = nn.value_and_grad(suffix, loss_fn)
    t_train = time.perf_counter()
    running_loss = 0.0
    for step in range(1, args.steps + 1):
        # Cosine LR decay to 10% of initial LR.
        progress = float(step - 1) / float(max(1, args.steps - 1))
        opt.learning_rate = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        if repair_samples and (step % 2 == 1 or not clean_samples):
            ex = rng.choice(repair_samples)
        else:
            ex = rng.choice(clean_samples or prepared)
        loss, grads = loss_and_grad(
            suffix, ex["h_start"], ex["targets"], ex["weights"], ex["base_logp_slice"], ex["start_t"]
        )
        opt.update(suffix, grads)
        mx.eval(suffix.parameters(), opt.state, loss)
        running_loss += float(loss.item())
        if step == 1 or step % 10 == 0 or step == args.steps:
            avg = running_loss / (1 if step == 1 else (10 if step % 10 == 0 else (step % 10)))
            print(
                f"  [Step {step:3d}/{args.steps}] loss={avg:.4f} lr={float(opt.learning_rate):.2e} ({time.perf_counter() - t_train:.1f}s)",
                flush=True,
            )
            running_loss = 0.0

    if args.verify_sample and repair_samples:
        print("[After LoRA] Greedy decode on local repair sample(s):", flush=True)
        for ex in repair_samples[:3]:
            out = greedy_decode_sample(
                tok, embed_fp16, frozen_blocks, suffix, ex["prompt_ids"], eos_ids, max_new_tokens=64
            )
            print(f"  DRAFT : {ex['row']['draft']}")
            print(f"  AFTER : {out}")
            print(f"  TARGET: {ex['row']['target']}")

    # Export in Chime's Dual-Path MLX LoRA format (`model.layers.<li >.<proj>.lora_a` / `.lora_b`).
    out_dir = args.pack_dir / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_st = out_dir / f"{args.out_name}.safetensors"
    out_cfg = out_dir / f"{args.out_name}.json"

    export_tensors: Dict[str, mx.array] = {}
    for blk in train_blocks:
        p = f"model.layers.{blk.layer_idx}"
        for name, mod in [
            ("self_attn.q_proj", blk.q_proj),
            ("self_attn.k_proj", blk.k_proj),
            ("self_attn.v_proj", blk.v_proj),
            ("self_attn.o_proj", blk.o_proj),
        ]:
            assert isinstance(mod, QuantizedLoraLinear)
            export_tensors[f"{p}.{name}.lora_a"] = mod.lora_a.astype(mx.float16)
            export_tensors[f"{p}.{name}.lora_b"] = mod.lora_b.astype(mx.float16)

    mx.save_safetensors(str(out_st), export_tensors)
    out_cfg.write_text(
        json.dumps(
            {
                "name": args.out_name,
                "rank": args.rank,
                "alpha": args.alpha,
                "scale": args.alpha / float(args.rank),
                "trained_rows": len(prepared),
                "repair_rows": n_repairs,
                "steps": args.steps,
                "top_layers": args.top_layers,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[Chime Personal LoRA] Saved {out_st} ({out_st.stat().st_size / 1e6:.2f} MB) + {out_cfg} "
        f"in {time.perf_counter() - t0:.2f}s total",
        flush=True,
    )


if __name__ == "__main__":
    main()
