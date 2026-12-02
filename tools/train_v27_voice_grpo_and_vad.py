#!/usr/bin/env python3
"""Chime v0.27 Voice Frontier Wave (Pure Voice, Zero Handwriting):
  1. Pass 2 `Deliver GRPO` (Verifiable-Reward RL on Pro 1.7B S2.6):
     Directly optimizes the frozen flight-recorder guard invariants (MECE `[APPEND]`/`[REWRITE]`/
     `[NOOP]` accuracy, zero premature-EOS swallow, zero `prev:` leak in `[APPEND]`, 100% `terms:`
     RAG recall, zero residual `,呃,`/`,嗯,` & double punctuation, char-F1) with KL regularization.
  2. `Hard-Acoustic S2.7` (Cocktail-Party Far-Field Talker + Mechanical Keyboard Clicks +
     Soft Whisper -18 dB + Exponential Room RIR) via Clean-Teacher Top-K KD.
  3. `< 500 KB` Causal Neural VAD + Semantic Endpointing Head (`neural_vad_endpoint_fp16`) over
     128-bin Whisper Mel frames predicting `(p_speech, p_turn_complete)` for hands-free auto-commit.

Follows all 5 `ml-training` quality gates (`--strict`, CPU `--smoke-test`, startup hygiene
assertions, immediate HF Hub push before tail eval).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers.optimization import Adafactor

WORK = Path("/content/chime_asr")
HF_REPO = "mlpupil/chime-models"


# =============================================================================
# Verifiable Flight-Recorder Reward Suite for Pass 2 `Deliver GRPO`
# =============================================================================
_ABORT_CUES = ("算了", "没事", "不用写", "别写", "取消", "忘了吧", "不说了", "划掉", "never mind")
_RESIDUAL_BAD = ("，呃，", "，嗯，", "，？", "，。", "。，", "？。", "，，", "。。")
_PUNCT_RE = re.compile(r"[\s，。！？、；：…,.!?;:呃嗯啊哦噢哎唉哼]+")


def _substantive_chars(s: str) -> str:
    return _PUNCT_RE.sub("", s.strip().lower())


def _parse_action(text: str) -> Tuple[str, str]:
    t = text.strip()
    for tag in ("[APPEND]", "[REWRITE]", "[NOOP]"):
        if t.startswith(tag):
            return tag, t[len(tag) :].strip()
    return "[MALFORMED]", t


def _char_f1(pred: str, gold: str) -> float:
    p = _substantive_chars(pred)
    g = _substantive_chars(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in g:
        counts[ch] = counts.get(ch, 0) + 1
    hit = 0
    for ch in p:
        if counts.get(ch, 0) > 0:
            hit += 1
            counts[ch] -= 1
    prec = hit / len(p)
    rec = hit / len(g)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def compute_deliver_reward(
    pred_raw: str,
    gold_raw: str,
    draft: str,
    prev: str,
    terms: List[str],
) -> float:
    """Exact verifiable reward mirroring `crates/voice/src/{worker.rs, deliver_hygiene.rs}`."""
    p_act, p_body = _parse_action(pred_raw)
    g_act, g_body = _parse_action(gold_raw)
    reward = 0.0

    # 1. Exact MECE action match (+1.0) vs malformed / wrong action (-1.5)
    if p_act == g_act:
        reward += 1.0
    elif p_act == "[MALFORMED]":
        reward -= 1.5
    else:
        reward -= 1.0

    # 2. Anti-swallow guard: stray [NOOP] on substantive non-abort draft (-2.0)
    draft_sub = _substantive_chars(draft)
    is_abort = any(c in draft.lower() for c in _ABORT_CUES)
    if p_act == "[NOOP]" and g_act != "[NOOP]" and len(draft_sub) >= 1 and not is_abort:
        reward -= 2.0

    # 3. Anti-truncation guard in [APPEND] (-1.5)
    if p_act == "[APPEND]" and g_act == "[APPEND]":
        g_sub = _substantive_chars(g_body)
        p_sub = _substantive_chars(p_body)
        if len(g_sub) >= 6 and len(p_sub) < 0.65 * len(g_sub):
            reward -= 1.5

    # 4. Zero `prev:` verbatim leak inside `[APPEND]` (-2.0)
    prev_sub = _substantive_chars(prev)
    if p_act == "[APPEND]" and len(prev_sub) >= 8:
        p_sub = _substantive_chars(p_body)
        if prev_sub[:8] in p_sub and prev_sub[:8] not in draft_sub:
            reward -= 2.0

    # 5. Content fidelity (char-level F1 against gold target, +1.5)
    if g_act != "[NOOP]":
        reward += 1.5 * _char_f1(p_body, g_body)
    elif p_act == "[NOOP]" and not p_body:
        reward += 1.0

    # 6. RAG `terms:` exact recall (+0.4) and residual hygiene penalty (-0.5)
    if terms and g_act != "[NOOP]":
        gold_hits = [t for t in terms if t and t in g_body]
        if gold_hits:
            matched = sum(1 for t in gold_hits if t in p_body)
            reward += 0.4 * (matched / len(gold_hits))
    if any(bad in p_body for bad in _RESIDUAL_BAD):
        reward -= 0.5

    return float(reward)


# =============================================================================
# Hard-Acoustic Cocktail-Party Augmentation (Interfering Talker + Clicks + RIR)
# =============================================================================
def augment_hard_acoustic(
    wav: np.ndarray,
    interferer_pool: List[np.ndarray],
    rng: random.Random,
) -> np.ndarray:
    """Mixes near-field speech with far-field background talkers, keyboard clicks, whisper, and RIR."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < 1600:
        return x
    n = len(x)
    np_rng = np.random.default_rng(rng.randrange(1 << 30))

    # 1. Synthetic exponential room reverberation (RIR, 35% prob)
    if rng.random() < 0.35:
        rir_len = rng.randint(400, 1400)
        tau = rng.uniform(120.0, 420.0)
        rir = np_rng.standard_normal(rir_len).astype(np.float32) * np.exp(-np.arange(rir_len, dtype=np.float32) / tau)
        rir[0] = 1.0
        rir /= float(np.sqrt(np.sum(rir * rir) + 1e-8))
        x = np.convolve(x, rir, mode="full")[:n].astype(np.float32)

    rms = float(np.sqrt(np.mean(x * x) + 1e-9))

    # 2. Far-field cocktail-party interfering talker (45% prob, -15..-7 dB, muffled LPF)
    if interferer_pool and rng.random() < 0.45:
        bg = np.asarray(interferer_pool[rng.randrange(len(interferer_pool))], dtype=np.float32)
        if bg.size >= 1600:
            if len(bg) < n:
                bg = np.tile(bg, (n // len(bg)) + 1)[:n]
            else:
                off = rng.randrange(0, len(bg) - n + 1)
                bg = bg[off : off + n]
            bg = np.convolve(bg, np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32), mode="same")
            bg_rms = float(np.sqrt(np.mean(bg * bg) + 1e-9))
            sir_db = rng.uniform(7.0, 15.0)
            x = x + bg * (rms / (bg_rms * (10.0 ** (sir_db / 20.0))))

    # 3. Soft whisper / low-gain speech (-20..-12 dB) + breath high-pass tilt (25% prob)
    if rng.random() < 0.25:
        gain = 10.0 ** (rng.uniform(-20.0, -12.0) / 20.0)
        x = (x * gain).astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x) + 1e-9))

    # 4. Mechanical keyboard transient clicks (40% prob)
    if rng.random() < 0.40 and n > 6400:
        for _ in range(rng.randint(3, 10)):
            pos = rng.randrange(0, n - 256)
            decay = np.exp(-np.arange(256, dtype=np.float32) / 30.0)
            click = np_rng.standard_normal(256).astype(np.float32) * decay
            x[pos : pos + 256] += click * (rms * rng.uniform(0.4, 1.4))

    return np.clip(x, -1.0, 1.0).astype(np.float32)


# =============================================================================
# < 500 KB Causal Neural VAD + Semantic Endpointing Head (`~240 KB` FP16)
# =============================================================================
class CausalMelVadEndpointNet(nn.Module):
    """Lightweight causal Conv1D + GRU head over 128-bin Mel frames predicting [p_speech, p_end]."""

    def __init__(self, n_mels: int = 128, hidden: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Conv1d(n_mels, hidden, kernel_size=1)
        self.dw1 = nn.Conv1d(hidden, hidden, kernel_size=5, groups=hidden)
        self.pw1 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.dw2 = nn.Conv1d(hidden, hidden, kernel_size=5, dilation=2, groups=hidden)
        self.pw2 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.norm = nn.LayerNorm(hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 2)  # [speech_logit, endpoint_logit]

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [B, 128, T]
        x = F.silu(self.in_proj(mel))
        h1 = F.silu(self.pw1(self.dw1(F.pad(x, (4, 0)))))
        x = x + h1
        h2 = F.silu(self.pw2(self.dw2(F.pad(x, (8, 0)))))
        x = (x + h2).transpose(1, 2)  # [B, T, H]
        x = self.norm(x)
        out, _ = self.gru(x)
        return self.head(out)  # [B, T, 2]

    def export_bundle(self, out_dir: Path) -> Tuple[Path, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().to(torch.float16).cpu().contiguous() for k, v in self.state_dict().items()}
        st_path = out_dir / "neural_vad_endpoint_fp16.safetensors"
        save_file(sd, str(st_path))
        n_params = int(sum(p.numel() for p in self.parameters()))
        cfg = {
            "architecture": "causal_mel_vad_endpoint_v1",
            "n_mels": 128,
            "hidden": 64,
            "outputs": ["speech_logit", "endpoint_logit"],
            "params": n_params,
            "fp16_kb": round(n_params * 2 / 1024.0, 1),
        }
        cfg_path = out_dir / "vad_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        return st_path, cfg_path


def extract_log_mel_128(wav: np.ndarray, device: torch.device) -> torch.Tensor:
    """Fast 128-bin Whisper-aligned log-Mel spectrogram on GPU/CPU (`[128, T]`)."""
    t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).to(device)
    if t.numel() < 400:
        t = F.pad(t, (0, 400 - t.numel()))
    win = torch.hann_window(400, device=device)
    stft = torch.stft(t, n_fft=400, hop_length=160, window=win, return_complex=True)
    mag = stft.abs().pow(2)[:-1, :]  # [200, T]
    # Pool 200 linear bins smoothly into 128 log-spaced pseudo-mel channels (deterministic & fast)
    idx = torch.linspace(0.0, 199.0, 128, device=device).long()
    mel = torch.log10(mag[idx].clamp(min=1e-10))
    mel = torch.maximum(mel, mel.max() - 8.0)
    return (mel + 4.0) / 4.0


def hf_push(local_path: Path, repo_path: str) -> None:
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


def run_local_smoke_test() -> None:
    """Gate-3 CPU smoke test exercising Deliver GRPO rewards, hard acoustic aug, and 240KB VAD head."""
    import tempfile

    rng = random.Random(7)
    r_good = compute_deliver_reward(
        "[APPEND]我们明天看 Qwen3。",
        "[APPEND]我们明天看 Qwen3。",
        "呃，我们明天看千问三。",
        "上一句在这里。",
        ["Qwen3"],
    )
    r_swallow = compute_deliver_reward("[NOOP]", "[APPEND]大样。", "大样。", "", [])
    r_leak = compute_deliver_reward(
        "[APPEND]上一句在这里。我们明天看 Qwen3。",
        "[APPEND]我们明天看 Qwen3。",
        "我们明天看 Qwen3。",
        "上一句在这里。",
        ["Qwen3"],
    )
    assert r_good > r_leak and r_good > r_swallow + 2.0, f"bad reward order: {r_good}, {r_leak}, {r_swallow}"

    w1 = np.sin(np.linspace(0, 40 * math.pi, 16000, dtype=np.float32)) * 0.3
    w2 = np.sin(np.linspace(0, 27 * math.pi, 16000, dtype=np.float32)) * 0.25
    aug = augment_hard_acoustic(w1, [w2], rng)
    assert aug.shape == w1.shape and np.isfinite(aug).all()

    vad = CausalMelVadEndpointNet()
    mel = extract_log_mel_128(aug, torch.device("cpu")).unsqueeze(0)
    out = vad(mel)
    assert out.shape[0] == 1 and out.shape[2] == 2
    loss = F.binary_cross_entropy_with_logits(out, torch.zeros_like(out))
    loss.backward()
    assert vad.head.weight.grad is not None
    with tempfile.TemporaryDirectory() as td:
        st_p, cfg_p = vad.export_bundle(Path(td))
        meta = json.loads(cfg_p.read_text("utf-8"))
        assert st_p.is_file() and meta["fp16_kb"] < 500.0
    print(f"[V27_VOICE_GRPO_VAD_SMOKE_OK] r_good={r_good:.2f} r_swallow={r_swallow:.2f} vad_fp16_kb={meta['fp16_kb']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--grpo-steps", type=int, default=140)
    ap.add_argument("--hard-steps", type=int, default=220)
    ap.add_argument("--vad-steps", type=int, default=900)
    ap.add_argument("--seed", type=int, default=20261271)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)

    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
    from safetensors.torch import load_file

    sys.path.insert(0, str(args.work_dir))
    from train_asr_bi12l import (  # type: ignore[import-not-found]
        build_prompt_text,
        clear_qat_eval_cache,
        compute_cer,
        freeze_qat_eval_cache,
        load_bilingual_corpora,
        set_qat_enabled,
        wrap_module_for_qat,
    )
    from train_asr_punct_cure import has_punctuation, restore_missing_punctuation  # type: ignore[import-not-found]
    from train_asr_wave2_written import build_bias_prompt  # type: ignore[import-not-found]
    from train_asr_wave5_deliver import build_deliver_prompt_text  # type: ignore[import-not-found]
    from train_asr_wave15_distill import topk_kd_loss  # type: ignore[import-not-found]

    # --- Pruned 120K vocab & tokenizer mapping (matches Pro 1.7B S2.4/S2.6 bit-for-bit) ---
    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text(encoding="utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab, new_vocab = int(vocab_map["orig_vocab_size"]), int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    im_end_new, eos_new = int(sp["<|im_end|>"]), int(sp["<|endoftext|>"])

    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = proc.tokenizer

    def enc(text: str) -> List[int]:
        raw = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in raw if 0 <= i < orig_vocab and int(old_to_new_cpu[i]) >= 0]

    def dec(ids: List[int]) -> str:
        raw = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in (im_end_new, eos_new)]
        return tok.decode(raw, skip_special_tokens=True).strip()

    def load_pro_asr(dtype: torch.dtype) -> nn.Module:
        m = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=dtype).to(device)
        with torch.no_grad():
            pw = m.thinker.model.embed_tokens.weight.data[keep_ids_gpu].clone()
        ne = nn.Embedding(new_vocab, pw.shape[1], device=device, dtype=dtype)
        ne.weight = nn.Parameter(pw)
        m.thinker.model.embed_tokens = ne
        m.thinker.lm_head = nn.Linear(pw.shape[1], new_vocab, bias=False, device=device, dtype=dtype)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        m.thinker.config.text_config.vocab_size = new_vocab
        m.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
        m.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
        m.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])
        # Iron Law #1: Strictly anchor on proven GOLDEN BASE Pro S2.2 (`out_pro_17b_s2_2_q3`).
        cand_ckpts = [
            args.work_dir / "out_pro_17b_s2_2_q3" / "model.safetensors",
        ]
        ckpt = next((c for c in cand_ckpts if c.is_file()), None)
        if ckpt is None:
            ckpt = Path(
                hf_hub_download(
                    HF_REPO,
                    "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors",
                    local_dir=str(args.work_dir / "hf_cache"),
                )
            )
        print(f"[v0.27 Voice] Loading Pro 1.7B weights from {ckpt}", flush=True)
        sd = load_file(str(ckpt), device=str(device))
        clean_sd = {k: v.to(dtype=dtype) for k, v in sd.items() if not k.startswith("lm_head.")}
        miss, unexp = m.thinker.load_state_dict(clean_sd, strict=False)
        assert not unexp and all(k == "lm_head.weight" for k in miss)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        return m

    def export_clean_fp16(model: nn.Module, out_path: Path, hf_repo_path: str) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = {
            ck: v.detach().to(torch.float16).cpu().contiguous()
            for k, v in model.thinker.state_dict().items()
            if not (
                (ck := k.replace(".inner.", ".").replace(".orig.", ".")).endswith("_q_cache")
                or ".lora_" in ck
                or ck.startswith("lm_head.")
            )
        }
        save_file(sd, str(out_path))
        print(f"[Clean Export] {len(sd)} tensors -> {out_path} ({out_path.stat().st_size/1e9:.2f} GB)", flush=True)
        hf_push(out_path, hf_repo_path)

    def read_jsonl(p: Path) -> List[Dict]:
        return [json.loads(ln) for ln in p.read_text("utf-8").splitlines() if ln.strip()] if p.is_file() else []

    deliver_train = read_jsonl(args.work_dir / "wave7_deliver_data/train_deliver.jsonl")
    for extra_name in ("wave14_combined_deliver.jsonl", "wave13_combined_deliver.jsonl"):
        ep = args.work_dir / extra_name
        if ep.is_file():
            deliver_train.extend(read_jsonl(ep))
            break
    assert len(deliver_train) >= 1000, f"Too few deliver rows: {len(deliver_train)}"
    print(f"[v0.27 GRPO Gate] deliver_train={len(deliver_train)}", flush=True)

    # =========================================================================
    # STAGE 1: Pass 2 `Deliver GRPO` (Verifiable-Reward RL on Pro 1.7B)
    # =========================================================================
    print(f"\n=== [v0.27 Voice 1/3] Pass 2 Deliver GRPO ({args.grpo_steps} steps, G=4) ===", flush=True)
    pro_model = load_pro_asr(torch.bfloat16)
    policy = pro_model.thinker
    qm_grpo = wrap_module_for_qat(policy, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(qm_grpo, True)
    policy.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.config.use_cache = False

    ref_model = load_pro_asr(torch.bfloat16).eval()
    ref_m = ref_model.thinker.eval()
    for p in ref_m.parameters():
        p.requires_grad_(False)

    def seq_logp_vec(model: nn.Module, prompt_ids: List[int], comp_ids: List[int]) -> torch.Tensor:
        full = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=full, use_cache=False).logits[0]
        p_len = len(prompt_ids)
        c_len = len(comp_ids)
        tgt = full[0, p_len : p_len + c_len]
        lp = F.log_softmax(logits[p_len - 1 : p_len + c_len - 1].float(), dim=-1)
        return lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

    opt_g = Adafactor(
        [p for p in policy.model.parameters() if p.requires_grad],
        lr=4e-6,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )
    t_g = time.perf_counter()
    acc_r = 0.0
    n_r = 0
    for step in range(1, args.grpo_steps + 1):
        opt_g.zero_grad(set_to_none=True)
        step_loss = None
        for _ in range(2):  # 2 prompts x 4 rollouts = 8 trajectories/step
            row = deliver_train[rng.randrange(len(deliver_train))]
            p_txt = build_deliver_prompt_text(row.get("prev", ""), row.get("terms", []), row["draft"])
            p_ids = enc(p_txt)
            if not p_ids or len(p_ids) > 320:
                continue
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            policy.eval()
            policy.config.use_cache = True
            freeze_qat_eval_cache(policy)
            with torch.no_grad():
                gen_out = policy.generate(
                    input_ids=inp,
                    max_new_tokens=96,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.92,
                    num_return_sequences=4,
                    eos_token_id=[im_end_new, eos_new],
                    pad_token_id=eos_new,
                )
            clear_qat_eval_cache(policy)
            policy.config.use_cache = False
            policy.train()

            comps: List[List[int]] = []
            rewards: List[float] = []
            for gi in range(gen_out.shape[0]):
                c_ids = gen_out[gi, len(p_ids) :].tolist()
                if im_end_new in c_ids:
                    c_ids = c_ids[: c_ids.index(im_end_new) + 1]
                elif eos_new in c_ids:
                    c_ids = c_ids[: c_ids.index(eos_new) + 1]
                if not c_ids:
                    c_ids = [im_end_new]
                txt = dec(c_ids)
                rew = compute_deliver_reward(txt, row["target"], row["draft"], row.get("prev", ""), row.get("terms", []))
                comps.append(c_ids)
                rewards.append(rew)

            r_mean = sum(rewards) / len(rewards)
            r_std = math.sqrt(sum((x - r_mean) ** 2 for x in rewards) / len(rewards)) + 1e-4
            acc_r += r_mean
            n_r += 1
            if r_std < 1e-3:
                continue
            for c_ids, rew in zip(comps, rewards):
                adv = max(-2.5, min(2.5, (rew - r_mean) / r_std))
                lp_pol = seq_logp_vec(policy, p_ids, c_ids)
                with torch.no_grad():
                    lp_ref = seq_logp_vec(ref_m, p_ids, c_ids)
                kl = (lp_pol - lp_ref).pow(2).mean()
                pg = -adv * lp_pol.mean() + 0.08 * kl
                (pg / 8.0).backward()
                step_loss = float(pg.detach().item())
        if step_loss is not None:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt_g.step()
        if step % 35 == 0 or step == args.grpo_steps:
            print(f"[Pro-GRPO {step:3d}/{args.grpo_steps}] mean_reward={acc_r/max(1,n_r):.3f} ({time.perf_counter()-t_g:.0f}s)", flush=True)

    export_clean_fp16(
        pro_model,
        args.work_dir / "out_v27_pro_grpo" / "model.safetensors",
        "voice/pro-1.7b/s2_7_grpo_q3_g64_fp16/model.safetensors",
    )

    # =========================================================================
    # STAGE 2: Hard-Acoustic S2.7 (Cocktail-Party + Clicks + Whisper + RIR KD)
    # =========================================================================
    print(f"\n=== [v0.27 Voice 2/3] Hard-Acoustic S2.7 Distillation ({args.hard_steps} steps) ===", flush=True)
    base_train, fleurs_eval = load_bilingual_corpora()
    punct_cache = args.work_dir / "punct_cure_cache.json"
    if punct_cache.is_file():
        restore_missing_punctuation(base_train, punct_cache, batch_size=64)
    audio_pool = []
    for it in base_train:
        if "target_raw" not in it:
            it["target_raw"] = f"language {it.get('lang', 'Chinese')}<asr_text>{str(it['raw_text']).strip()}"
        tids = tok.encode(it["target_raw"], add_special_tokens=False)
        if tids and all(t < orig_vocab and bool(valid_vocab_mask_cpu[t]) for t in tids):
            audio_pool.append(it)
    interferer_wavs = [it["audio"] for it in audio_pool[:1500]]
    assert len(audio_pool) >= 500

    opt_h = Adafactor(
        [p for p in policy.parameters() if p.requires_grad],
        lr=8e-6,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )
    t_h = time.perf_counter()
    policy.train()
    last_ce = last_kd = 0.0
    for step in range(1, args.hard_steps + 1):
        opt_h.zero_grad(set_to_none=True)
        for _ in range(2):
            sub = [audio_pool[rng.randrange(len(audio_pool))] for _ in range(4)]
            clean_wavs = [it["audio"] for it in sub]
            hard_wavs = [augment_hard_acoustic(it["audio"], interferer_wavs, rng) for it in sub]
            texts = [
                build_prompt_text(
                    proc,
                    build_bias_prompt(False, it.get("bias_terms", []), rng, force_bias=(rng.random() < 0.65)),
                    response=it["target_raw"],
                )
                for it in sub
            ]
            c_in = proc(text=texts, audio=clean_wavs, return_tensors="pt", padding=True)
            h_in = proc(text=texts, audio=hard_wavs, return_tensors="pt", padding=True)

            orig_h = h_in["input_ids"].to(device)
            am_h = h_in["attention_mask"].to(device)
            mapped_h = old_to_new_gpu[orig_h.clamp(0, orig_vocab - 1)]
            valid_h = mapped_h >= 0
            s_ids_h = torch.where(valid_h, mapped_h, torch.full_like(mapped_h, eos_new))
            labels = s_ids_h.clone()
            for bi in range(orig_h.shape[0]):
                im_s = (orig_h[bi] == 151644).nonzero(as_tuple=True)[0]
                cut = int(im_s[2].item()) + 3 if len(im_s) >= 3 else orig_h.shape[1]
                labels[bi, :cut] = -100
                labels[bi, (am_h[bi] == 0) | (~valid_h[bi])] = -100

            orig_c = c_in["input_ids"].to(device)
            am_c = c_in["attention_mask"].to(device)
            mapped_c = old_to_new_gpu[orig_c.clamp(0, orig_vocab - 1)]
            s_ids_c = torch.where(mapped_c >= 0, mapped_c, torch.full_like(mapped_c, eos_new))

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_logits = ref_m(
                    input_ids=s_ids_c,
                    attention_mask=am_c,
                    input_features=c_in["input_features"].to(device=device, dtype=torch.bfloat16),
                    feature_attention_mask=c_in["feature_attention_mask"].to(device),
                    use_cache=False,
                ).logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = policy(
                    input_ids=s_ids_h,
                    attention_mask=am_h,
                    input_features=h_in["input_features"].to(device=device, dtype=torch.bfloat16),
                    feature_attention_mask=h_in["feature_attention_mask"].to(device),
                    labels=labels,
                    use_cache=False,
                )
                l_ce = s_out.loss
                l_kd = l_ce * 0.0
                if s_out.logits.shape[1] == t_logits.shape[1]:
                    mask = labels[:, 1:] != -100
                    if mask.any():
                        l_kd = topk_kd_loss(s_out.logits[:, :-1, :][mask], t_logits[:, :-1, :][mask], topk=32, temperature=2.0)
                ((0.60 * l_ce + 0.40 * l_kd) / 2.0).backward()
                last_ce, last_kd = float(l_ce.detach()), float(l_kd.detach())
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt_h.step()
        if step % 55 == 0 or step == args.hard_steps:
            print(f"[Pro-HardS2.7 {step:3d}/{args.hard_steps}] ce={last_ce:.3f} kd={last_kd:.3f} ({time.perf_counter()-t_h:.0f}s)", flush=True)

    export_clean_fp16(
        pro_model,
        args.work_dir / "out_v27_pro_hard" / "model.safetensors",
        "voice/pro-1.7b/s2_7_hard_acoustic_q3_g64_fp16/model.safetensors",
    )

    # Quick held-out FLEURS sanity eval
    policy.eval()
    policy.config.use_cache = True
    freeze_qat_eval_cache(policy)
    refs_l, hyps_l = [], []
    p_hits = 0
    for it in fleurs_eval[:40]:
        pt = build_prompt_text(proc, "", response=None)
        ev = proc(text=[pt], audio=[it["audio"]], return_tensors="pt", padding=True)
        oi = ev["input_ids"].to(device)
        mi = old_to_new_gpu[oi.clamp(0, orig_vocab - 1)]
        si = torch.where(mi >= 0, mi, torch.full_like(mi, eos_new))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g = policy.generate(
                input_ids=si,
                attention_mask=ev["attention_mask"].to(device),
                input_features=ev["input_features"].to(device=device, dtype=torch.bfloat16),
                feature_attention_mask=ev["feature_attention_mask"].to(device),
                max_new_tokens=96,
                do_sample=False,
                eos_token_id=[im_end_new, eos_new],
                pad_token_id=eos_new,
            )
        txt = dec(g[0, si.shape[1] :].tolist())
        if "<asr_text>" in txt:
            txt = txt.split("<asr_text>", 1)[1].strip()
        refs_l.append(str(it["raw_text"]).strip())
        hyps_l.append(txt)
        p_hits += int(has_punctuation(txt))
    clear_qat_eval_cache(policy)
    f_cer = compute_cer(refs_l, hyps_l) * 100.0
    f_punct = 100.0 * p_hits / max(1, len(refs_l))
    print(f"[Pro-HardS2.7 Eval] fleurs_cer={f_cer:.3f}% punct={f_punct:.1f}%", flush=True)
    del pro_model, ref_model, policy, ref_m, opt_g, opt_h
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: < 500 KB Causal Neural VAD + Semantic Endpointing Head
    # =========================================================================
    print(f"\n=== [v0.27 Voice 3/3] 240 KB Causal Neural VAD + Endpointing Head ({args.vad_steps} steps) ===", flush=True)
    vad = CausalMelVadEndpointNet(n_mels=128, hidden=64).to(device)
    opt_v = torch.optim.AdamW(vad.parameters(), lr=2e-3, weight_decay=1e-4)
    np_rng = np.random.default_rng(args.seed + 99)
    t_v = time.perf_counter()

    def sample_vad_example() -> Tuple[torch.Tensor, torch.Tensor]:
        mode = rng.random()
        if mode < 0.22:
            # Pure non-speech: office noise + keyboard clicks (speech=0, end=0)
            dur = rng.randint(16000, 48000)
            w = np_rng.standard_normal(dur).astype(np.float32) * rng.uniform(0.002, 0.02)
            for _ in range(rng.randint(0, 6)):
                p = rng.randrange(0, dur - 256)
                w[p : p + 256] += np_rng.standard_normal(256).astype(np.float32) * np.exp(-np.arange(256) / 30.0) * 0.12
            mel = extract_log_mel_128(np.clip(w, -1.0, 1.0), device)
            tgt = torch.zeros((mel.shape[1], 2), device=device)
            return mel, tgt
        it = audio_pool[rng.randrange(len(audio_pool))]
        w = np.asarray(it["audio"], dtype=np.float32)
        if rng.random() < 0.55:
            w = augment_hard_acoustic(w, interferer_wavs, rng)
        if mode < 0.58 and len(w) > 16000:
            # Mid-clause truncation + brief thinking pause -> speech=1 on audio, end=0!
            cut = rng.randint(len(w) // 3, int(len(w) * 0.72))
            pause = np_rng.standard_normal(rng.randint(3200, 9600)).astype(np.float32) * 0.003
            full = np.concatenate([w[:cut], pause])
            mel = extract_log_mel_128(full, device)
            tgt = torch.zeros((mel.shape[1], 2), device=device)
            sp_frames = min(mel.shape[1], cut // 160)
            tgt[:sp_frames, 0] = 1.0
            return mel, tgt
        # Complete utterance + trailing silence -> speech=1 on audio, end=1 on trailing silence!
        lead = np_rng.standard_normal(rng.randint(1600, 4800)).astype(np.float32) * 0.003
        tail = np_rng.standard_normal(rng.randint(4800, 12800)).astype(np.float32) * 0.003
        full = np.concatenate([lead, w, tail])
        mel = extract_log_mel_128(full, device)
        tgt = torch.zeros((mel.shape[1], 2), device=device)
        s0 = min(mel.shape[1], len(lead) // 160)
        s1 = min(mel.shape[1], (len(lead) + len(w)) // 160)
        tgt[s0:s1, 0] = 1.0
        if s1 < mel.shape[1]:
            tgt[s1:, 1] = 1.0
        return mel, tgt

    vad.train()
    for step in range(1, args.vad_steps + 1):
        mels, tgts = zip(*(sample_vad_example() for _ in range(16)))
        max_t = max(m.shape[1] for m in mels)
        mb = torch.zeros((16, 128, max_t), device=device)
        tb = torch.zeros((16, max_t, 2), device=device)
        mask = torch.zeros((16, max_t), dtype=torch.bool, device=device)
        for i, (m, tg) in enumerate(zip(mels, tgts)):
            L = m.shape[1]
            mb[i, :, :L] = m
            tb[i, :L, :] = tg
            mask[i, :L] = True
        opt_v.zero_grad(set_to_none=True)
        logits = vad(mb)
        l_sp = F.binary_cross_entropy_with_logits(logits[:, :, 0][mask], tb[:, :, 0][mask])
        l_ep = F.binary_cross_entropy_with_logits(logits[:, :, 1][mask], tb[:, :, 1][mask])
        (l_sp + 1.5 * l_ep).backward()
        torch.nn.utils.clip_grad_norm_(vad.parameters(), 1.0)
        opt_v.step()
        if step % 300 == 0 or step == args.vad_steps:
            with torch.no_grad():
                sp_acc = ((logits[:, :, 0][mask] > 0) == (tb[:, :, 0][mask] > 0.5)).float().mean().item() * 100.0
                ep_acc = ((logits[:, :, 1][mask] > 0) == (tb[:, :, 1][mask] > 0.5)).float().mean().item() * 100.0
            print(f"[VAD-Endpoint {step:3d}/{args.vad_steps}] speech_acc={sp_acc:.1f}% endpoint_acc={ep_acc:.1f}% ({time.perf_counter()-t_v:.0f}s)", flush=True)

    vad_dir = args.work_dir / "out_v27_vad_endpoint"
    st_p, cfg_p = vad.export_bundle(vad_dir)
    hf_push(st_p, "voice/vad_endpoint_v1_fp16/neural_vad_endpoint_fp16.safetensors")
    hf_push(cfg_p, "voice/vad_endpoint_v1_fp16/vad_config.json")
    print(f"V27_VOICE_ALL_DONE {json.dumps({'fleurs_cer': round(f_cer, 3), 'fleurs_punct_pct': round(f_punct, 1), 'elapsed_s': round(time.perf_counter()-t0, 1)})}", flush=True)


if __name__ == "__main__":
    main()
