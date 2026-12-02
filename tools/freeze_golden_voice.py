#!/usr/bin/env python3
"""Freeze representative real-world bug WAVs from rotating `voice-debug/` into a permanent
private local Golden Voice Suite (`~/Library/Application Support/Chime/voice-golden/`).

Personal voice recordings stay strictly on the local machine (NEVER committed to the public
GitHub repo), while `manifest.json` locks per-utterance regression assertions forever
("Bug-to-Fixture Ratchet").
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_DEBUG_DIR = Path.home() / "Library/Application Support/Chime/voice-debug"
DEFAULT_GOLDEN_DIR = Path.home() / "Library/Application Support/Chime/voice-golden"

# Curated historical real-world bug recordings (from v0.25-v0.26 live flight recorder).
CURATED_CASES: List[Dict[str, Any]] = [
    {
        "id": "short_jixuba",
        "src_wav": "utt_1796220700276.wav",
        "category": "short_comma_spam",
        "description": "v0.25 punct prior skew turned `继续吧。` into `继，续，吧。`",
        "live_preview": False,
        "distractor": False,
        "expected_substrings": ["继续吧"],
        "forbidden_substrings": ["继，", "续，"],
        "max_p1_ms": 400,
    },
    {
        "id": "short_biruzhege",
        "src_wav": "utt_1796220697640.wav",
        "category": "short_comma_spam",
        "description": "v0.25 punct prior skew turned `比如这个。` into `比如这，个，`",
        "live_preview": False,
        "distractor": True,
        "expected_substrings": ["比如这个"],
        "forbidden_substrings": ["这，", "，。"],
        "max_p1_ms": 400,
    },
    {
        "id": "single_char_zhong",
        "src_wav": "utt_1796222766641.wav",
        "category": "single_char",
        "description": "Single-character utterance `中。` must stay clean with terminal punct",
        "live_preview": False,
        "distractor": True,
        "expected_substrings": ["中"],
        "forbidden_substrings": ["，"],
        "max_p1_ms": 400,
    },
    {
        "id": "short_terminal_punct",
        "src_wav": "utt_1796220695077.wav",
        "category": "terminal_punct",
        "description": "Terminal `。` must not be downgraded to trailing `，`",
        "live_preview": False,
        "distractor": False,
        "expected_substrings": ["标点"],
        "forbidden_substrings": [],
        "max_p1_ms": 500,
    },
    {
        "id": "no_tail_swallow",
        "src_wav": "utt_1796220587482.wav",
        "category": "content_del_guard",
        "description": "Prevent bogus content deletion of tail `看看怎么做。` -> `看看怎`",
        "live_preview": False,
        "distractor": False,
        "expected_substrings": ["仔细思考", "怎么做"],
        "forbidden_substrings": [],
        "max_p1_ms": 500,
    },
    {
        "id": "bilingual_filler",
        "src_wav": "utt_1796220707854.wav",
        "category": "bilingual_filler",
        "description": "Remove mid-clause `呃` while keeping bilingual `debug log` intact",
        "live_preview": False,
        "distractor": True,
        "expected_substrings": ["debug log"],
        "forbidden_substrings": ["呃"],
        "max_p1_ms": 500,
    },
    {
        "id": "no_prefix_swallow_21s",
        "src_wav": "utt_1796221480572.wav",
        "category": "content_del_guard",
        "description": "21.3s bilingual utterance must not delete `UI的话，我希望` prefix",
        "live_preview": True,
        "distractor": False,
        "expected_substrings": ["UI", "content", "中文和英文"],
        "forbidden_substrings": ["呃"],
        "max_p1_ms": 600,
    },
    {
        "id": "long_latency_24s",
        "src_wav": "utt_1796221897726.wav",
        "category": "long_streaming_latency",
        "description": "23.9s / 83-char utterance streaming key-up Pass 1 latency regression gate",
        "live_preview": True,
        "distractor": False,
        "expected_substrings": ["设备", "监控"],
        "forbidden_substrings": ["呃"],
        "max_p1_ms": 600,
    },
    {
        "id": "mid_question_mark",
        "src_wav": "utt_1796222669936.wav",
        "category": "prosody_boundary",
        "description": "Acoustic mid-utterance question mark `是吗？就只有这两个。` must not vanish",
        "live_preview": False,
        "distractor": True,
        "expected_substrings": ["是吗？"],
        "forbidden_substrings": ["是吗就"],
        "max_p1_ms": 500,
    },
    {
        "id": "consecutive_punct_q_comma",
        "src_wav": "utt_1796222710380.wav",
        "category": "punct_precedence",
        "description": "Filler deletion in `未来怎么办？呃，我觉得` must collapse `？，` -> `？`",
        "live_preview": False,
        "distractor": False,
        "expected_substrings": ["怎么办？我觉得"],
        "forbidden_substrings": ["？，", "呃"],
        "max_p1_ms": 600,
    },
    {
        "id": "mid_q_filler_collision",
        "src_wav": "utt_1796225378130.wav",
        "category": "punct_precedence",
        "description": "Filler deletion in `需要我重新录吗？呃，现在` must collapse `？，` -> `？`",
        "live_preview": False,
        "distractor": False,
        "expected_substrings": ["重新录吗？现在"],
        "forbidden_substrings": ["？，", "呃"],
        "max_p1_ms": 600,
    },
    {
        "id": "long_streaming_28s",
        "src_wav": "utt_1796225486501.wav",
        "category": "long_streaming_rolling",
        "description": "28.2s bilingual utterance exercising 22s rolling window + segment commit",
        "live_preview": True,
        "distractor": True,
        "expected_substrings": ["regression"],
        "forbidden_substrings": ["呃"],
        "max_p1_ms": 600,
    },
]


def load_manifest(golden_dir: Path) -> Dict[str, Any]:
    mf = golden_dir / "manifest.json"
    if mf.is_file():
        return json.loads(mf.read_text(encoding="utf-8"))
    return {"version": 1, "cases": []}


def save_manifest(golden_dir: Path, data: Dict[str, Any]) -> None:
    golden_dir.mkdir(parents=True, exist_ok=True)
    (golden_dir / "manifest.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Freeze real-world voice bug WAVs into private local golden suite")
    ap.add_argument("--debug-dir", default=str(DEFAULT_DEBUG_DIR), help="Source voice-debug directory")
    ap.add_argument("--golden-dir", default=str(DEFAULT_GOLDEN_DIR), help="Destination private golden directory")
    ap.add_argument("--add", help="Add a single new WAV file to the frozen golden suite")
    ap.add_argument("--id", help="Case ID when using --add")
    ap.add_argument("--category", default="regression", help="Case category when using --add")
    ap.add_argument("--description", default="", help="Bug description when using --add")
    ap.add_argument("--expect", action="append", default=[], help="Expected substring (repeatable)")
    ap.add_argument("--forbid", action="append", default=[], help="Forbidden substring (repeatable)")
    ap.add_argument("--live-preview", action="store_true", help="Enable streaming live_preview on this case")
    ap.add_argument("--distractor", action="store_true", help="Attach distractor bias prompt on this case")
    ap.add_argument("--max-p1-ms", type=int, default=600, help="Max allowed Pass-1 latency (ms)")
    args = ap.parse_args()

    debug_dir = Path(args.debug_dir)
    golden_dir = Path(args.golden_dir)
    golden_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(golden_dir)
    by_id = {c["id"]: c for c in manifest.get("cases", [])}

    if args.add:
        src = Path(args.add)
        if not src.is_file():
            print(f"ERROR: WAV not found: {src}", file=sys.stderr)
            return 1
        cid = args.id or src.stem
        dst_name = f"{cid}.wav"
        shutil.copy2(src, golden_dir / dst_name)
        by_id[cid] = {
            "id": cid,
            "wav": dst_name,
            "category": args.category,
            "description": args.description,
            "live_preview": bool(args.live_preview),
            "distractor": bool(args.distractor),
            "expected_substrings": list(args.expect),
            "forbidden_substrings": list(args.forbid),
            "max_p1_ms": args.max_p1_ms,
        }
        manifest["cases"] = list(by_id.values())
        save_manifest(golden_dir, manifest)
        print(f"[FROZEN] {cid} -> {golden_dir / dst_name} ({len(manifest['cases'])} total golden cases)")
        return 0

    frozen = 0
    missing = 0
    for spec in CURATED_CASES:
        src = debug_dir / spec["src_wav"]
        dst_name = f"{spec['id']}.wav"
        dst = golden_dir / dst_name
        if src.is_file():
            if not dst.is_file():
                shutil.copy2(src, dst)
            entry = {k: v for k, v in spec.items() if k != "src_wav"}
            entry["wav"] = dst_name
            by_id[spec["id"]] = entry
            frozen += 1
        elif dst.is_file():
            entry = {k: v for k, v in spec.items() if k != "src_wav"}
            entry["wav"] = dst_name
            by_id[spec["id"]] = entry
            frozen += 1
        else:
            print(f"[SKIP] source WAV not found: {src}", file=sys.stderr)
            missing += 1

    manifest["cases"] = list(by_id.values())
    save_manifest(golden_dir, manifest)
    print(
        f"[GOLDEN SUITE READY] dir={golden_dir} frozen={frozen} missing={missing} total={len(manifest['cases'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
