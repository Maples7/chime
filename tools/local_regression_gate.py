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
import time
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


def find_all_voice_model_dirs(explicit: Optional[str], all_packs: bool) -> List[Path]:
    if explicit:
        return [find_voice_model_dir(explicit)]
    if not all_packs:
        return [find_voice_model_dir(None)]
    base = Path.home() / "Library/Application Support/Chime/voice-models"
    found: List[Path] = []
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if (child / "model.safetensors").is_file() and (child / "voice_config.json").is_file():
                found.append(child)
    if not found:
        return [find_voice_model_dir(None)]
    return found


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
        live_preview: bool = False,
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
                "live_preview": bool(live_preview),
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
            if live_preview:
                # Pace streaming chunks gently so PreviewVerifyDrafter + 22s rolling window execute.
                time.sleep(0.05)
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
        "--golden-dir",
        default=str(Path.home() / "Library/Application Support/Chime/voice-golden"),
        help="Private local frozen golden WAV suite directory (preferred over --wav-dir when present)",
    )
    ap.add_argument("--require-golden", action="store_true", help="Fail if frozen golden manifest is missing")
    ap.add_argument("--all-packs", action="store_true", help="Run voice gate against every installed pack (0.6B + Pro 1.7B)")
    ap.add_argument(
        "--wav-dir",
        default=str(Path.home() / "Library/Application Support/Chime/voice-debug"),
        help="Fallback directory of recent voice-debug WAV recordings",
    )
    ap.add_argument("--max-wavs", type=int, default=8, help="Max recent real WAVs when falling back to --wav-dir")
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
    model_dirs = find_all_voice_model_dirs(args.model_dir, args.all_packs)
    golden_dir = Path(args.golden_dir)
    golden_manifest = golden_dir / "manifest.json"
    use_golden = golden_manifest.is_file()
    if args.require_golden and not use_golden:
        print(f"ERROR: --require-golden set but {golden_manifest} does not exist. Run tools/freeze_golden_voice.py first.", file=sys.stderr)
        return 1

    golden_cases: List[Dict[str, Any]] = []
    if use_golden:
        golden_cases = json.loads(golden_manifest.read_text(encoding="utf-8")).get("cases", [])

    results: Dict[str, Any] = {
        "binary": str(chime_bin),
        "packs": [str(m) for m in model_dirs],
        "anti_echo": [],
        "real_wavs": [],
    }

    for model_dir in model_dirs:
        pack_name = model_dir.name
        is_pro_pack = "1.7b" in pack_name.lower() or "pro" in pack_name.lower()
        print(f"[Gate 2/3] Voice Worker 6-Gate Replay ({pack_name})", flush=True)
        print(f"  binary : {chime_bin}", flush=True)
        print(f"  pack   : {model_dir}", flush=True)
        print(f"  suite  : {'frozen golden (' + str(len(golden_cases)) + ' cases)' if use_golden else 'recent voice-debug'}", flush=True)

        worker = WorkerClient(chime_bin)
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
                    f"  [{status}] {label:26s} | final={txt!r} | pass1={dbg.get('pass1_draft', '')!r}",
                    flush=True,
                )
                results["anti_echo"].append({"pack": pack_name, "name": label, "ok": ok, "final": txt, "pass1": dbg.get("pass1_draft", "")})
                if not ok:
                    failures.append(f"[{pack_name}] anti-echo failed on {label}: final={txt!r}")

            # 2B. Replay either Frozen Golden Suite (preferred) or recent voice-debug WAVs
            replay_specs: List[Dict[str, Any]] = []
            if use_golden:
                for gc in golden_cases:
                    wp = golden_dir / gc["wav"]
                    if wp.is_file():
                        replay_specs.append({**gc, "path": wp})
            else:
                wav_dir = Path(args.wav_dir)
                wavs = sorted(
                    [p for p in wav_dir.glob("*.wav") if p.stat().st_size >= 40_000],
                    key=lambda p: p.stat().st_mtime,
                )[-args.max_wavs :] if wav_dir.is_dir() else []
                for idx, wp in enumerate(wavs):
                    replay_specs.append(
                        {
                            "id": wp.name,
                            "wav": wp.name,
                            "path": wp,
                            "live_preview": False,
                            "distractor": (idx % 2 == 1),
                            "expected_substrings": [],
                            "forbidden_substrings": [],
                            "max_p1_ms": 0,
                        }
                    )

            if not replay_specs:
                print(f"  [WARN] No real WAVs found; skipping real-WAV replay.", flush=True)
            else:
                p2_latencies: List[int] = []
                for spec in replay_specs:
                    wp: Path = spec["path"]
                    cid: str = spec["id"]
                    live_prev = bool(spec.get("live_preview", False))
                    sys_prompt = DISTRACTOR_PROMPT if spec.get("distractor") else ""
                    pcm, dur_ms = load_wav_16k_f32(wp)
                    reply = worker.run_utterance(
                        model_dir,
                        pcm,
                        system_prompt=sys_prompt,
                        live_preview=live_prev,
                    )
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
                    p1_end = p1_draft[-1:] if p1_draft else ""
                    fin_end = final_text[-1:] if final_text else ""
                    terminal_downgrade = (p1_end in "。？！") and (not cancel_like) and (fin_end not in "。？！.?!")
                    p1_commas = p1_draft.count("，") + p1_draft.count(",")
                    fin_commas = final_text.count("，") + final_text.count(",")
                    short_comma_spam = (len(p1_draft) <= 6) and (p1_commas == 0) and (fin_commas > 0)
                    punct_set = set("，。？！、；：,?!;:")
                    consecutive_punct = any(
                        a in punct_set and b in punct_set
                        for a, b in zip(final_text, final_text[1:])
                    )
                    missing_expected = [
                        sub for sub in spec.get("expected_substrings", [])
                        if sub.lower() not in final_text.lower()
                    ]
                    hit_forbidden = [
                        sub for sub in spec.get("forbidden_substrings", [])
                        if sub in final_text
                    ]
                    raw_max_p1 = int(spec.get("max_p1_ms", 0) or 0)
                    # Pro 1.7B has ~2.2x parameter count vs 0.6B; scale latency budget cleanly.
                    eff_max_p1 = int(raw_max_p1 * 2.2) if (raw_max_p1 > 0 and is_pro_pack) else raw_max_p1
                    p1_slow = eff_max_p1 > 0 and p1_ms > eff_max_p1

                    ok = (
                        (not echo_bad)
                        and (not swallow_bad)
                        and (not terminal_downgrade)
                        and (not short_comma_spam)
                        and (not consecutive_punct)
                        and (not missing_expected)
                        and (not hit_forbidden)
                        and (not p1_slow)
                    )
                    tag = "PASS" if ok else "FAIL"
                    mode_tag = "stream" if live_prev else "batch "
                    prompt_tag = "+dist" if sys_prompt else "clean"
                    print(
                        f"  [{tag}] {cid:26s} ({dur_ms:5d}ms {mode_tag} {prompt_tag}) "
                        f"P1={p1_ms:3d}ms P2={p2_ms:2d}ms | {final_text!r}",
                        flush=True,
                    )
                    results["real_wavs"].append(
                        {
                            "pack": pack_name,
                            "wav": cid,
                            "dur_ms": dur_ms,
                            "live_preview": live_prev,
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
                        failures.append(f"[{pack_name}] bias echo on {cid}: final={final_text!r}")
                    if swallow_bad:
                        failures.append(f"[{pack_name}] destructive swallow on {cid}: p1={p1_draft!r}")
                    if terminal_downgrade:
                        failures.append(f"[{pack_name}] terminal punct downgraded on {cid}: {p1_draft!r} -> {final_text!r}")
                    if short_comma_spam:
                        failures.append(f"[{pack_name}] short comma spam on {cid}: {p1_draft!r} -> {final_text!r}")
                    if consecutive_punct:
                        failures.append(f"[{pack_name}] consecutive punctuation on {cid}: {final_text!r}")
                    if missing_expected:
                        failures.append(f"[{pack_name}] missing expected {missing_expected} on {cid}: {final_text!r}")
                    if hit_forbidden:
                        failures.append(f"[{pack_name}] hit forbidden {hit_forbidden} on {cid}: {final_text!r}")
                    if p1_slow:
                        failures.append(f"[{pack_name}] Pass-1 latency regression on {cid}: {p1_ms}ms > {eff_max_p1}ms")

                if p2_latencies:
                    p2_sorted = sorted(p2_latencies)
                    p50 = p2_sorted[len(p2_sorted) // 2]
                    print(f"  [INFO] [{pack_name}] Pass 2 latency p50={p50} ms (samples={p2_sorted})", flush=True)
                    if p50 > 25:
                        failures.append(f"[{pack_name}] Pass-2 p50 latency regression: {p50}ms > 25ms")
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
