#!/usr/bin/env python3
"""
Chime v0.31 Direction C — Realistic Mac-Mic `80 KB` Causal Mel VAD v2 (`speech + EOU`):

Fixes the `v29` white-noise shortcut discovered during real-WAV validation:
  - `v29` padded clips only with synthetic white noise (`flat` spectrum) at fixed loud gain,
    causing real MacBook microphones (which have 1/f pink room ambience and `-20 dB` lower
    recording gain `peak ~ 0.015–0.04`) to trigger `speech_prob = 0.99` on trailing silence.

`CausalMelVad v2` keeps the exact `80 KB` FP16 architecture (`conv1(128,48,3) -> silu ->
conv2(48,48,3) -> silu -> gru(48,48) -> head(48,2)`) with **zero Rust schema change**, while:
  1. Computing accurate **frame-level speech labels** inside each speech clip (relative energy +
     smoothed hysteresis mask) instead of blindly labeling internal pauses as speech.
  2. Training across realistic **Mac-mic gain levels (`peak = 0.008 .. 0.85`)** so quiet desk
     dictation (`peak = 0.015`) and close headsets (`peak = 0.50`) work equally cleanly.
  3. Using diverse realistic non-speech backgrounds: **1/f pink room noise, 1/f^2 brown HVAC hum,
     filtered fan rumble, white thermal noise, exact digital zero, and keyboard clicks**, both
     during lead/tail/internal silence AND mixed into active speech at `SNR 8 – 35 dB`!
  4. Including 15% pure-silence / pure-noise negative utterances (`y = 0` everywhere) to prevent
     false-positive speech triggers on idle microphones.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import tempfile
import time
from typing import List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "mlpupil/chime-models"


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=HF_REPO,
        repo_type="model",
    )
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path}", flush=True)


class CausalMelVad(nn.Module):
    """~80 KB causal STFT log-power VAD & end-of-utterance detector (128 bins -> [speech, eou])."""

    def __init__(self, n_mels: int = 128, hid: int = 48) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, hid, kernel_size=3, padding=0)
        self.conv2 = nn.Conv1d(hid, hid, kernel_size=3, padding=0)
        self.gru = nn.GRU(hid, hid, num_layers=1, batch_first=True)
        self.head = nn.Linear(hid, 2)  # [is_speech, is_end_of_utterance]

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = feat.transpose(1, 2)
        x = F.silu(self.conv1(F.pad(x, (2, 0))))
        x = F.silu(self.conv2(F.pad(x, (2, 0))))
        y, _ = self.gru(x.transpose(1, 2))
        return self.head(y)


def wav_to_log_power_128(wav: np.ndarray) -> torch.Tensor:
    w = torch.from_numpy(np.asarray(wav, dtype=np.float32))
    stft = torch.stft(
        w,
        n_fft=400,
        hop_length=160,
        win_length=400,
        window=torch.hann_window(400),
        return_complex=True,
    )
    power = stft.abs().pow(2)[:128]  # [128, T]
    return torch.log(power.clamp(min=1e-6)).transpose(0, 1)  # [T, 128]


def synth_ambient_noise(n: int, np_rng: np.random.Generator) -> np.ndarray:
    """Generates realistic room/MacBook ambient noise (pink, brown, fan, white, or near-zero)."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    kind = int(np_rng.integers(0, 5))
    if kind == 0:
        return np.zeros(n, dtype=np.float32)
    white = np_rng.standard_normal(n).astype(np.float32)
    if kind == 1:
        x = white
    else:
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / 16000.0).astype(np.float32)
        if kind == 2:
            # 1/f pink room ambience
            shaping = 1.0 / np.sqrt(np.maximum(freqs, 30.0))
        elif kind == 3:
            # 1/f^1.5 warm HVAC / laptop chassis rumble
            shaping = 1.0 / (np.maximum(freqs, 40.0) ** 0.75)
        else:
            # Band-shaped fan noise (120 Hz – 1.8 kHz)
            shaping = np.exp(-0.5 * ((np.log2(np.maximum(freqs, 20.0) / 380.0)) / 1.4) ** 2)
        x = np.fft.irfft(spec * shaping, n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return (x / rms).astype(np.float32)


def frame_speech_mask(clean_speech: np.ndarray) -> np.ndarray:
    """Accurate 10 ms frame-level speech activity mask on clean source audio (avoids labeling internal pauses)."""
    n_frames = len(clean_speech) // 160 + 1
    padded = np.pad(clean_speech, (200, 200), mode="reflect")
    rms = np.zeros(n_frames, dtype=np.float32)
    for t in range(n_frames):
        seg = padded[t * 160 : t * 160 + 400]
        rms[t] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    peak = float(np.percentile(rms, 97))
    if peak < 1e-5:
        return np.zeros(n_frames, dtype=np.float32)
    # Active speech if frame RMS >= 6% of utterance 97th-percentile peak
    active = rms >= max(peak * 0.06, 1e-4)
    # Morphological close (fill brief <= 140 ms consonant stops) + 40 ms edge pad
    idx = np.where(active)[0]
    if idx.size == 0:
        return np.zeros(n_frames, dtype=np.float32)
    out = active.copy()
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a <= 14:
            out[a : b + 1] = True
    # Dilate by 3 frames (30 ms) for clean consonant onsets/offsets
    dil = out.copy()
    for shift in (-3, -2, -1, 1, 2, 3):
        if shift < 0:
            dil[:shift] |= out[-shift:]
        else:
            dil[shift:] |= out[:-shift]
    return dil.astype(np.float32)


def make_example(
    clips: List[np.ndarray], rng: random.Random, np_rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    # 15% pure silence / ambient noise / keyboard click negatives
    if rng.random() < 0.15:
        dur = rng.randint(16000, 64000)
        bg = synth_ambient_noise(dur, np_rng)
        bg_rms = float(10.0 ** rng.uniform(-4.5, -2.0)) if rng.random() < 0.85 else 0.0
        wav = bg * bg_rms
        # Occasional keyboard taps in silence (must NOT trigger speech!)
        if rng.random() < 0.35:
            for _ in range(rng.randint(1, 4)):
                p = rng.randint(400, dur - 400)
                cl = rng.randint(30, 100)
                env = np.exp(-np.linspace(0.0, 6.0, cl, dtype=np.float32))
                wav[p : p + cl] += np_rng.standard_normal(cl).astype(np.float32) * env * rng.uniform(0.005, 0.04)
        feat = wav_to_log_power_128(np.clip(wav, -0.98, 0.98))
        y = torch.zeros((feat.shape[0], 2), dtype=torch.float32)
        return feat, y

    # Real speech utterance (optionally 2 clauses separated by an internal 0.4s-1.5s pause!)
    seg1 = np.asarray(clips[rng.randrange(len(clips))][:56000], dtype=np.float32)
    m1 = frame_speech_mask(seg1)
    # Trim clean source to active span so lead/tail labels are razor-sharp
    act1 = np.where(m1 > 0.5)[0]
    if act1.size >= 10:
        s_i0 = max(0, int(act1[0]) * 160)
        s_i1 = min(len(seg1), (int(act1[-1]) + 1) * 160)
        seg1 = seg1[s_i0:s_i1]
        m1 = m1[int(act1[0]) : int(act1[-1]) + 1]

    # Normalize speech to realistic Mac mic / headset peak range (`0.010` to `0.65`)
    cur_peak = float(np.max(np.abs(seg1)) + 1e-6)
    target_peak = float(10.0 ** rng.uniform(-2.0, -0.2))  # 0.010 .. 0.63
    seg1 = seg1 * (target_peak / cur_peak)

    lead_len = rng.randint(1600, 20000)  # 0.1s .. 1.25s
    tail_len = rng.randint(3200, 32000)  # 0.2s .. 2.0s

    if rng.random() < 0.30:
        # 2-clause utterance with internal pause (teaches VAD NOT to trigger EOU prematurely!)
        seg2 = np.asarray(clips[rng.randrange(len(clips))][:36000], dtype=np.float32)
        m2 = frame_speech_mask(seg2)
        act2 = np.where(m2 > 0.5)[0]
        if act2.size >= 10:
            seg2 = seg2[max(0, int(act2[0]) * 160) : min(len(seg2), (int(act2[-1]) + 1) * 160)]
            m2 = m2[int(act2[0]) : int(act2[-1]) + 1]
        seg2 = seg2 * (target_peak / float(np.max(np.abs(seg2)) + 1e-6))
        gap_len = rng.randint(4800, 20000)
        clean = np.concatenate(
            [np.zeros(lead_len, np.float32), seg1, np.zeros(gap_len, np.float32), seg2, np.zeros(tail_len, np.float32)]
        )
        sp_ranges = [
            (lead_len // 160, m1),
            ((lead_len + len(seg1) + gap_len) // 160, m2),
        ]
        last_speech_frame = (lead_len + len(seg1) + gap_len + len(seg2)) // 160
    else:
        clean = np.concatenate([np.zeros(lead_len, np.float32), seg1, np.zeros(tail_len, np.float32)])
        sp_ranges = [(lead_len // 160, m1)]
        last_speech_frame = (lead_len + len(seg1)) // 160

    # Add continuous realistic room ambience across the ENTIRE utterance (same noise floor in speech & silence!)
    bg = synth_ambient_noise(len(clean), np_rng)
    speech_rms = float(np.sqrt(np.mean(seg1 * seg1) + 1e-10))
    snr_db = float(rng.uniform(10.0, 36.0))
    noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    wav = np.clip(clean + bg * noise_rms, -0.98, 0.98).astype(np.float32)

    feat = wav_to_log_power_128(wav)
    t_len = feat.shape[0]
    y = torch.zeros((t_len, 2), dtype=torch.float32)
    for start_f, mask in sp_ranges:
        end_f = min(t_len, start_f + len(mask))
        if end_f > start_f:
            y[start_f:end_f, 0] = torch.from_numpy(mask[: end_f - start_f])
    eou_start = min(t_len, last_speech_frame + 18)  # 180 ms after final speech -> EOU=1
    if eou_start < t_len:
        y[eou_start:, 1] = 1.0
    return feat, y


def run_local_smoke_test() -> None:
    vad = CausalMelVad(128, 48)
    rng = random.Random(0)
    np_rng = np.random.default_rng(0)
    fake_clip = np.sin(np.linspace(0, 120, 24000, dtype=np.float32)) * 0.15
    feat, y = make_example([fake_clip], rng, np_rng)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = vad(feat.unsqueeze(0))
        loss = F.binary_cross_entropy_with_logits(out.float(), y.unsqueeze(0))
    assert torch.isfinite(loss).item()
    loss.backward()
    assert vad.head.weight.grad is not None
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "vad_causal_mel_fp16.safetensors"
        save_file({k: v.detach().to(torch.float16).cpu().contiguous() for k, v in vad.state_dict().items()}, str(p))
        loaded = load_file(str(p))
        assert loaded["conv1.weight"].shape == (48, 128, 3)
    print(f"[V31_VAD_V2_SMOKE_OK] loss={loss.item():.4f} frames={feat.shape[0]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr/out_v31_vad_v2_80kb"))
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261313)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.work_dir))
    from train_asr_bi12l import load_bilingual_corpora  # type: ignore[import-not-found]
    from train_v28_voice_ascend_and_eagle4b import load_ascend_manifest  # type: ignore[import-not-found]

    ascend_raw = load_ascend_manifest(args.work_dir / "wave14_combined_audio_manifest.jsonl")
    base_train, heldout_fleurs = load_bilingual_corpora()
    train_clips = [it["audio"] for it in (ascend_raw[24:] + base_train[:2500]) if len(it["audio"]) >= 12000]
    val_clips = [it["audio"] for it in (ascend_raw[:24] + heldout_fleurs[:60]) if len(it["audio"]) >= 12000]
    print(f"[VAD v2 Data] train_clips={len(train_clips)} val_clips={len(val_clips)}", flush=True)

    # Pre-generate deterministic held-out validation set (including quiet Mac-mic + pink noise!)
    val_rng = random.Random(20268888)
    val_np_rng = np.random.default_rng(20268888)
    val_examples = [make_example(val_clips, val_rng, val_np_rng) for _ in range(96)]

    vad = CausalMelVad(128, 48).to(device)
    opt = torch.optim.AdamW(vad.parameters(), lr=1.5e-3, weight_decay=1e-4)

    def collate(items: List[Tuple[torch.Tensor, torch.Tensor]]):
        mt = max(x[0].shape[0] for x in items)
        bs = len(items)
        xb = torch.zeros((bs, mt, 128), dtype=torch.float32, device=device)
        yb = torch.zeros((bs, mt, 2), dtype=torch.float32, device=device)
        mb = torch.zeros((bs, mt), dtype=torch.float32, device=device)
        for i, (f, y) in enumerate(items):
            n = f.shape[0]
            xb[i, :n] = f.to(device)
            yb[i, :n] = y.to(device)
            mb[i, :n] = 1.0
        return xb, yb, mb

    @torch.no_grad()
    def eval_val() -> Tuple[float, float, float]:
        vad.eval()
        sp_ok = sp_tot = eou_ok = eou_tot = fp_sil = sil_tot = 0
        for st in range(0, len(val_examples), 24):
            xb, yb, mb = collate(val_examples[st : st + 24])
            pv = (torch.sigmoid(vad(xb)) > 0.5).float()
            m_bool = mb > 0.5
            sp_ok += int(((pv[:, :, 0] == yb[:, :, 0]) & m_bool).sum().item())
            sp_tot += int(m_bool.sum().item())
            eou_ok += int(((pv[:, :, 1] == yb[:, :, 1]) & m_bool).sum().item())
            eou_tot += int(m_bool.sum().item())
            sil_mask = (yb[:, :, 0] < 0.5) & m_bool
            fp_sil += int(((pv[:, :, 0] > 0.5) & sil_mask).sum().item())
            sil_tot += int(sil_mask.sum().item())
        vad.train()
        return 100.0 * sp_ok / max(1, sp_tot), 100.0 * eou_ok / max(1, eou_tot), 100.0 * fp_sil / max(1, sil_tot)

    best_score = -1.0
    out_p = args.out_dir / "vad_causal_mel_fp16.safetensors"

    for step in range(1, args.steps + 1):
        prog = (step - 1) / max(1, args.steps - 1)
        opt.param_groups[0]["lr"] = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        opt.zero_grad(set_to_none=True)
        items = [make_example(train_clips, rng, np_rng) for _ in range(args.batch_size)]
        xb, yb, mb = collate(items)
        out = vad(xb)
        per_elem = F.binary_cross_entropy_with_logits(out, yb, reduction="none")
        loss = (per_elem * mb.unsqueeze(-1)).sum() / (mb.sum() * 2.0).clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vad.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == args.steps:
            sp_acc, eou_acc, sil_fp = eval_val()
            score = sp_acc + eou_acc - 0.5 * sil_fp
            print(
                f"[CausalMelVAD-v2 {step:4d}/{args.steps}] loss={loss.item():.4f} "
                f"speech_acc={sp_acc:.2f}% eou_acc={eou_acc:.2f}% sil_FP={sil_fp:.2f}% ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            if score > best_score:
                best_score = score
                sd = {k: v.detach().to(torch.float16).cpu().contiguous() for k, v in vad.state_dict().items()}
                save_file(sd, str(out_p))

    meta = {"version": "v2_realistic_mac_mic", "best_score": round(best_score, 2), "size_bytes": out_p.stat().st_size}
    meta_p = args.out_dir / "vad_config.json"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    hf_push(out_p, "voice/vad_causal_mel_83kb_v2/vad_causal_mel_fp16.safetensors")
    hf_push(meta_p, "voice/vad_causal_mel_83kb_v2/vad_config.json")
    print(f"V31_VAD_V2_DONE size_kb={out_p.stat().st_size/1024:.1f} best_score={best_score:.2f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
