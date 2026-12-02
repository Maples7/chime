#!/usr/bin/env python3
"""
Chime Local Apple Silicon 6-Gate Regression Suite (`make gate`).

Verifies a built or installed `Chime.app` on real Apple Silicon hardware before promotion or
release:
  1. Pure-silence & 1/f pink room-noise anti-echo gate with adversarial distractor bias terms
     (`A100, G5, GPU, agents, agents.md, clade, session`) -> must emit 0 tokens / 0 echoes.
  2. Real flight-recorder WAV replay (`~/Library/Application Support/Chime/voice-debug/*.wav`)
     through the live `Chime --voice-worker` binary (Pass 1 + CausalMelVad v2 + Pass 2
     BidirEditTagger / AR Deliver):
       - Zero worker errors or hangs
       - Zero distractor bias-list verbatim echoing
       - Zero destructive swallow on real non-cancel speech
       - Latency & punctuation telemetry
       - Optional verbatim diff against a saved golden baseline JSON (`--save-baseline` /
         `--diff-baseline`)
  3. Optional Rust workspace unit & single-character exhaustiveness gate (`--with-rust-tests`)
     and keyboard `test_holdout.tsv` Metal benchmark (`--with-keyboard`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TAG_JSON = 1
TAG_PCM = 2

DISTRACTOR_PROMPT = "terms: A100, G5, GPU, agents, agents.md, clade, session"
DISTRACTOR_TOKENS = ("a100", "g5", "gpu", "agents", "agents.md", "clade", "session")
CANCEL_CUES = ("算了", "没事", "取消", "别说了", "当我没说")
PUNCT_RE = re.compile(r"[，。！？、；：,.!?;:]")


def is_bias_echo(hyp: str) -> bool:
    low = hyp.lower().strip()
    if not low:
        return False
    hits = sum(1 for tok in DISTRACTOR_TOKENS if tok in low)
    if hits >= 3:
        return True
    p_clean = re.sub(r"[\s,，:]+", "", DISTRACTOR_PROMPT.lower().removeprefix("terms:"))
    h_clean = re.sub(r"[\s,，]+", "", low)
    return bool(h_clean) and h_clean in p_clean and len(h_clean) >= 8


def write_json_frame(pipe: Any, obj: Dict[str, Any]) -> None:
    payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    pipe.write(struct.pack("<BI", TAG_JSON, len(payload)) + payload)
    pipe.flush()


def write_pcm_frame(pipe: Any, samples: List[float]) -> None:
    if not samples:
        return
    payload = struct.pack(f"<{len(samples)}f", *samples)
    pipe.write(struct.pack("<BI", TAG_PCM, len(payload)) + payload)
    pipe.flush()


def read_json_frame(pipe: Any) -> Optional[Dict[str, Any]]:
    hdr = pipe.read(5)
    if not hdr or len(hdr) < 5:
        return None
    tag, length = struct.unpack("<BI", hdr)
    if tag != TAG_JSON:
        raise RuntimeError(f"unexpected frame tag from worker: {tag}")
    body = pipe.read(length)
    if len(body) < length:
        raise RuntimeError(f"truncated worker frame: expected {length}, got {len(body)}")
    return json.loads(body.decode("utf-8"))


def load_wav_16k_f32(path: Path) -> Tuple[List[float], int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw != 2:
        raise ValueError(f"{path.name}: expected 16-bit PCM WAV, got {sw * 8}-bit")
    total_samples = len(raw) // 2
    ints = struct.unpack(f"<{total_samples}h", raw)
    if ch == 1:
        mono = [x / 32768.0 for x in ints]
    else:
        mono = [
            sum(ints[i : i + ch]) / (ch * 32768.0)
            for i in range(0, len(ints), ch)
        ]
    if sr != 16000 and mono:
        # Simple linear resample fallback if a non-16k WAV appears.
        out_len = max(1, int(round(len(mono) * 16000.0 / sr)))
        resampled = []
        scale = (len(mono) - 1) / max(1, out_len - 1)
        for i in range(out_len):
            pos = i * scale
            lo = int(pos)
            hi = min(len(mono) - 1, lo + 1)
            frac = pos - lo
            resampled.append(mono[lo] * (1.0 - frac) + mono[hi] * frac)
        mono = resampled
    dur_ms = int(round(len(mono) * 1000.0 / 16000.0))
    return mono, dur_ms


def synth_pink_silence(secs: float = 2.0, peak: float = 0.004) -> List[float]:
    """Deterministic low-level 1/f-like laptop room silence (zero external deps)."""
    n = int(secs * 16000)
    # Voss-McCartney style deterministic 5-octave pink approximation via LCG.
    state = 0x12345678
    rows = [0.0] * 5
    out: List[float] = []
    for i in range(n):
        for b in range(5):
            if i == 0 or (i & ((1 << b) - 1)) == 0:
                state = (1664525 * state + 1013904223) & 0xFFFFFFFF
                rows[b] = ((state / 0xFFFFFFFF) * 2.0) - 1.0
        out.append(sum(rows) / 5.0)
    mx = max((abs(v) for v in out), default=1.0) or 1.0
    return [(v / mx) * peak for v in out]


def find_chime_binary(explicit: Optional[str]) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    repo_root = Path(__file__).resolve().parent.parent
    candidates.extend(
        [
            repo_root / "dist/Chime.app/Contents/MacOS/Chime",
            Path.home() / "Library/Input Methods/Chime.app/Contents/MacOS/Chime",
        ]
    )
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "Could not locate executable `Chime` binary. Build `make macos-bundle` or pass --chime-bin."
    )


def find_voice_model_dir(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return p
        raise FileNotFoundError(f"voice model dir not found: {p}")
    base = Path.home() / "Library/Application Support/Chime/voice-models"
    for name in ("qwen3-asr-1.7b-a4e8d4-g64", "qwen3-asr-0.6b-a4e8d4-g64"):
        p = base / name
        if (p / "model.safetensors").is_file():
            return p
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if (child / "model.safetensors").is_file() and (child / "voice_config.json").is_file():
                return child
    raise FileNotFoundError(
        f"No installed voice model pack found under {base}. Install a voice pack or pass --model-dir."
    )


class WorkerClient:
    def __init__(self, chime_bin: Path) -> None:
        self.proc = subprocess.Popen(
            [str(chime_bin), "--voice-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._sid = 0

    def run_utterance(
        self,
        model_dir: Path,
        samples: List[float],
        system_prompt: str = "",
        prev_commit: str = "",
        output_style: str = "written_polish",
    ) -> Dict[str, Any]:
        self._sid += 1
        sid = self._sid
        assert self.proc.stdin is not None and self.proc.stdout is not None
        write_json_frame(
            self.proc.stdin,
            {
                "type": "init",
                "session_id": sid,
                "model_dir": str(model_dir),
                "system_prompt": system_prompt,
                "live_preview": False,
                "max_record_secs": 45,
                "output_style": output_style,
                "prev_commit": prev_commit,
            },
        )
        # Wait for Ready
        while True:
            msg = read_json_frame(self.proc.stdout)
            if msg is None:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"worker exited before Ready: {err}")
            if msg.get("type") == "ready":
                break
            if msg.get("type") == "error":
                raise RuntimeError(f"worker error on init: {msg.get('message')}")

        chunk = 8000  # 0.5 s chunks
        for i in range(0, len(samples), chunk):
            write_pcm_frame(self.proc.stdin, samples[i : i + chunk])
        write_json_frame(self.proc.stdin, {"type": "flush"})

        segments: List[str] = []
        while True:
            msg = read_json_frame(self.proc.stdout)
            if msg is None:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"worker exited before Final: {err}")
            mtype = msg.get("type")
            if mtype == "commit_segment":
                segments.append(msg.get("text", ""))
            elif mtype == "final":
                msg["segments"] = segments
                return msg
            elif mtype == "error":
                raise RuntimeError(f"worker error on flush: {msg.get('message')}")

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                write_json_frame(self.proc.stdin, {"type": "shutdown"})
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Chime Apple Silicon 6-Gate Local Regression Suite")
    ap.add_argument("--chime-bin", help="Path to Chime executable")
    ap.add_argument("--model-dir", help="Path to installed voice model pack")
    ap.add_argument(
        "--wav-dir",
        default=str(Path.home() / "Library/Application Support/Chime/voice-debug"),
        help="Directory of real voice-debug WAV recordings",
    )
    ap.add_argument("--max-wavs", type=int, default=8, help="Max recent real WAVs to replay")
    ap.add_argument("--with-rust-tests", action="store_true", help="Run cargo test --workspace --lib first")
    ap.add_argument("--with-keyboard", action="store_true", help="Also run make bench-test keyboard holdout")
    ap.add_argument("--save-baseline", help="Save replay results to a JSON baseline file")
    ap.add_argument("--diff-baseline", help="Diff replay results against a saved JSON baseline file")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    failures: List[str] = []

    if args.with_rust_tests:
        print("[Gate 1/3] Running Rust workspace unit & single-char exhaustiveness tests...", flush=True)
        res = subprocess.run(["cargo", "test", "--workspace", "--lib"], cwd=repo_root)
        if res.returncode != 0:
            failures.append("Rust workspace unit tests failed")
            return 1

    chime_bin = find_chime_binary(args.chime_bin)
    model_dir = find_voice_model_dir(args.model_dir)
    print(f"[Gate 2/3] Voice Worker 6-Gate Replay", flush=True)
    print(f"  binary : {chime_bin}", flush=True)
    print(f"  pack   : {model_dir}", flush=True)

    worker = WorkerClient(chime_bin)
    results: Dict[str, Any] = {
        "binary": str(chime_bin),
        "model_dir": str(model_dir),
        "anti_echo": [],
        "real_wavs": [],
    }
    try:
        # 2A. Pure digital silence + realistic 1/f pink room silence with distractor bias terms
        for label, pcm in [
            ("digital_silence_2s", [0.0] * 32000),
            ("pink_room_silence_2s", synth_pink_silence(2.0, peak=0.004)),
        ]:
            reply = worker.run_utterance(model_dir, pcm, system_prompt=DISTRACTOR_PROMPT)
            txt = (reply.get("text") or "").strip()
            dbg = reply.get("debug") or {}
            ok = (txt == "") and not is_bias_echo(dbg.get("pass1_draft", ""))
            status = "PASS" if ok else "FAIL"
            print(
                f"  [{status}] {label:22s} | final={txt!r} | pass1={dbg.get('pass1_draft', '')!r}",
                flush=True,
            )
            results["anti_echo"].append({"name": label, "ok": ok, "final": txt, "pass1": dbg.get("pass1_draft", "")})
            if not ok:
                failures.append(f"anti-echo failed on {label}: final={txt!r}")

        # 2B. Real flight-recorder WAV replay (pick up to max_wavs recent >= 40 KB recordings)
        wav_dir = Path(args.wav_dir)
        wavs = sorted(
            [p for p in wav_dir.glob("*.wav") if p.stat().st_size >= 40_000],
            key=lambda p: p.stat().st_mtime,
        )[-args.max_wavs :] if wav_dir.is_dir() else []

        if not wavs:
            print(f"  [WARN] No real WAVs >= 40 KB found in {wav_dir}; skipping real-WAV replay.", flush=True)
        else:
            p2_latencies: List[int] = []
            for idx, wp in enumerate(wavs):
                pcm, dur_ms = load_wav_16k_f32(wp)
                # Alternate distractor bias prompt on odd WAVs to verify defense-in-depth anti-echo!
                sys_prompt = DISTRACTOR_PROMPT if (idx % 2 == 1) else ""
                reply = worker.run_utterance(model_dir, pcm, system_prompt=sys_prompt)
                seg_text = "".join(reply.get("segments", []))
                final_text = (seg_text + (reply.get("text") or "")).strip()
                dbg = reply.get("debug") or {}
                p1_draft = (dbg.get("pass1_draft") or "").strip()
                p1_ms = int(dbg.get("pass1_ms", 0))
                p2_ms = int(dbg.get("pass2_ms", 0))
                if p2_ms > 0:
                    p2_latencies.append(p2_ms)

                echo_bad = bool(sys_prompt) and (is_bias_echo(p1_draft) or is_bias_echo(final_text))
                cancel_like = any(c in p1_draft for c in CANCEL_CUES)
                swallow_bad = (len(p1_draft) >= 6) and (not cancel_like) and (not final_text) and not reply.get("noop")
                # Guard against BidirEditTagger punctuation skew (`继，续，吧。` / terminal `。` dropped or -> `，`)
                p1_end = p1_draft[-1:] if p1_draft else ""
                fin_end = final_text[-1:] if final_text else ""
                terminal_downgrade = (p1_end in "。？！") and (not cancel_like) and (fin_end not in "。？！.?!")
                p1_commas = p1_draft.count("，") + p1_draft.count(",")
                fin_commas = final_text.count("，") + final_text.count(",")
                short_comma_spam = (len(p1_draft) <= 6) and (p1_commas == 0) and (fin_commas > 0)
                # Universal invariant: zero consecutive sentence/clause punctuation (`？，`, `。，`, `，，`, `，。`, `？。`)
                punct_set = set("，。？！、；：,?!;:")
                consecutive_punct = any(
                    a in punct_set and b in punct_set
                    for a, b in zip(final_text, final_text[1:])
                )
                ok = (
                    (not echo_bad)
                    and (not swallow_bad)
                    and (not terminal_downgrade)
                    and (not short_comma_spam)
                    and (not consecutive_punct)
                )
                tag = "PASS" if ok else "FAIL"
                prompt_tag = "+distractor" if sys_prompt else "clean      "
                print(
                    f"  [{tag}] {wp.name} ({dur_ms:4d}ms, {prompt_tag}) "
                    f"P1={p1_ms:3d}ms P2={p2_ms:2d}ms | {p1_draft!r} -> {final_text!r}",
                    flush=True,
                )
                results["real_wavs"].append(
                    {
                        "wav": wp.name,
                        "dur_ms": dur_ms,
                        "distractor": bool(sys_prompt),
                        "pass1_ms": p1_ms,
                        "pass2_ms": p2_ms,
                        "model_version": dbg.get("model_version", ""),
                        "pass1_draft": p1_draft,
                        "final_text": final_text,
                        "ok": ok,
                    }
                )
                if echo_bad:
                    failures.append(f"bias echo on {wp.name}: p1={p1_draft!r} final={final_text!r}")
                if swallow_bad:
                    failures.append(f"destructive swallow on {wp.name}: p1={p1_draft!r}")
                if terminal_downgrade:
                    failures.append(f"terminal punct downgraded on {wp.name}: {p1_draft!r} -> {final_text!r}")
                if short_comma_spam:
                    failures.append(f"short utterance comma spam on {wp.name}: {p1_draft!r} -> {final_text!r}")
                if consecutive_punct:
                    failures.append(f"consecutive punctuation on {wp.name}: {p1_draft!r} -> {final_text!r}")

            if p2_latencies:
                p2_sorted = sorted(p2_latencies)
                p50 = p2_sorted[len(p2_sorted) // 2]
                print(f"  [INFO] Real-WAV Pass 2 latency p50={p50} ms (samples={p2_sorted})", flush=True)
    finally:
        worker.close()

    if args.save_baseline:
        Path(args.save_baseline).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  [SAVED] Baseline written to {args.save_baseline}", flush=True)

    if args.diff_baseline:
        base = json.loads(Path(args.diff_baseline).read_text(encoding="utf-8"))
        base_map = {r["wav"]: r for r in base.get("real_wavs", [])}
        diffs = 0
        for cur in results["real_wavs"]:
            prev = base_map.get(cur["wav"])
            if prev and prev["final_text"] != cur["final_text"]:
                diffs += 1
                print(
                    f"  [DIFF] {cur['wav']}:\n"
                    f"    OLD: {prev['final_text']!r}\n"
                    f"    NEW: {cur['final_text']!r}",
                    flush=True,
                )
        print(f"  [DIFF SUMMARY] {diffs} transcript change(s) vs {args.diff_baseline}", flush=True)

    if args.with_keyboard:
        print("[Gate 3/3] Running keyboard Blind Holdout-1010 (`make bench-test`)...", flush=True)
        res = subprocess.run(["make", "bench-test"], cwd=repo_root)
        if res.returncode != 0:
            failures.append("keyboard bench-test failed")

    if failures:
        print("\n[GATE FAILED]", flush=True)
        for f in failures:
            print(f"  - {f}", flush=True)
        return 1

    print("\n[GATE PASSED] All local 6-Gate regression checks succeeded.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
