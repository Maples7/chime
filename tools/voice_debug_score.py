#!/usr/bin/env python3
"""
Chime Offline Voice Flight-Recorder Scorer & Personal Adaptation Dataset Exporter.

Reads `~/Library/Application Support/Chime/user_store.db` (`voice_debug_log` + `input_timeline`):
  1. Scores swallow/drop rate, premature cutoffs by `stop_reason`, Pass 1 / Pass 2 latency (p50/p95),
     Phonetic RAG hit rate, residual hesitation/fake-period hygiene, and cross-modal user repairs.
  2. Prints the latest utterances with side-by-side `Pass 1 draft -> RAG terms -> Pass 2 -> Final`.
  3. Optionally exports user-repaired & clean utterances (`--export-jsonl <path>`) ready for periodic
     local Apple Silicon MLX LoRA micro-adaptation.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List

DEFAULT_DB = Path.home() / "Library/Application Support/Chime/user_store.db"
RESIDUAL_FILLER_RE = re.compile(r"(，嗯，|，呃，|^嗯，|^呃，|，嗯，就是|，呃，就是)")
FAKE_PERIOD_RE = re.compile(
    r"(。(或者|但是|而且|不过|包括|并且|然后|同时|尤其是)|(但是|而且|不过|因为|所以|如果|的|地|得|不|款)。)"
)
UNNORMALIZED_ALNUM_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:Wave|Lasso|Pass|Qwen|Llama|Claude|GPT)|[A-Z])[零〇二两三四五六七八九十百千]+"
)


def strip_action_prefix(raw: str) -> str:
    s = raw.strip()
    for p in ("[APPEND]", "[REWRITE]", "[REPLACE]", "[NOOP]"):
        if s.startswith(p):
            return s[len(p) :].strip()
    return s


def is_partial_swallow(draft: str, final: str) -> bool:
    d_cjk = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", draft)
    f_cjk = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", final)
    if len(d_cjk) >= 12 and len(f_cjk) < len(d_cjk) * 0.58:
        return True
    for cue in ("不对", "说错了", "应该是", "改成", "换成"):
        pos = draft.rfind(cue)
        if pos != -1:
            post = "".join(re.findall(r"[\u4e00-\u9fff]", draft[pos + len(cue) :]))
            post = re.sub(r"[呃嗯啊吧呢嘛]", "", post)
            if len(post) >= 4 and post[-2:] not in final and post[-3:-1] not in final:
                return True
    return False


def percentile(vals: List[int], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return float(s[idx])


def main() -> None:
    parser = argparse.ArgumentParser(description="Score local Chime voice debug logs and export adaptation data")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--last", type=int, default=20, help="Number of recent utterances to inspect")
    parser.add_argument("--export-jsonl", type=Path, default=None, help="Export user-repaired pairs for local fine-tuning")
    args = parser.parse_args()

    if not args.db.is_file():
        print(f"Database not found: {args.db}")
        return

    conn = sqlite3.connect(str(args.db))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "voice_debug_log" not in tables:
        print("voice_debug_log table not initialized yet. Speak one utterance with updated Chime.app first.")
        return

    rows = cur.execute("SELECT * FROM voice_debug_log ORDER BY id DESC").fetchall()
    repairs = []
    if "input_timeline" in tables:
        repairs = cur.execute(
            "SELECT * FROM input_timeline WHERE modality IN ('keyboard_repair', 'voice_repair') ORDER BY id DESC"
        ).fetchall()

    total = len(rows)
    if total == 0:
        print("No voice_debug_log entries yet. Press Fn to dictate with debug_mode enabled.")
        return

    reasons = Counter(r["stop_reason"] for r in rows)
    swallowed = [
        r for r in rows
        if r["pass1_draft"].strip() and not r["final_text"].strip() and r["stop_reason"] != "esc_cancel"
    ]
    partial_swallows = [
        r for r in rows
        if r["pass1_draft"].strip()
        and r["final_text"].strip()
        and is_partial_swallow(r["pass1_draft"], r["final_text"])
    ]
    noop_guarded = sum(1 for r in rows if r["noop_guarded"])
    rag_hits = sum(1 for r in rows if r["rag_terms"].strip())
    filler_leaks = sum(1 for r in rows if RESIDUAL_FILLER_RE.search(r["final_text"]))
    fake_periods = sum(1 for r in rows if FAKE_PERIOD_RE.search(r["final_text"]))
    alnum_misses = sum(1 for r in rows if UNNORMALIZED_ALNUM_RE.search(r["final_text"]))
    # Model-graduation metric: on single-chunk utterances (`final` doesn't prepend earlier rolling
    # chunks), how often did code scaffolds/guards have to alter Pass 2's raw body?
    single_chunk_rows = [
        r for r in rows
        if r["pass2_raw"].strip()
        and r["final_text"].strip()
        and len(r["final_text"]) <= len(strip_action_prefix(r["pass2_raw"])) + 20
    ]
    scaffold_interventions = sum(
        1 for r in single_chunk_rows
        if strip_action_prefix(r["pass2_raw"]) != r["final_text"].strip()
    )
    p1_ms = [r["pass1_ms"] for r in rows if r["pass1_ms"] > 0]
    p2_ms = [r["pass2_ms"] for r in rows if r["pass2_ms"] > 0]
    with_wav = sum(1 for r in rows if r["wav_path"].strip())

    # Honest composite quality score (0..100)
    swallow_rate = (len(swallowed) + 0.7 * len(partial_swallows)) / max(1, total)
    premature_rate = (reasons.get("focus_lost", 0) + reasons.get("audio_error", 0)) / max(1, total)
    repair_rate = len(repairs) / max(1, total)
    hygiene_err_rate = (filler_leaks + fake_periods + alnum_misses) / max(1, total)
    score = max(
        0.0,
        100.0 * (1.0 - 0.45 * swallow_rate - 0.20 * premature_rate - 0.15 * repair_rate - 0.20 * hygiene_err_rate),
    )

    print("=" * 78)
    print(f"Chime Voice Flight-Recorder Scorecard  |  Total Utterances: {total}  |  Score: {score:.1f}/100")
    print("=" * 78)
    print(f"  Stop Reasons     : {dict(reasons)}")
    print(
        f"  Swallows         : full={len(swallowed)}, partial={len(partial_swallows)}/{total} "
        f"|  Guard Rescues: {noop_guarded}"
    )
    print(f"  Phonetic RAG Hits: {rag_hits}/{total} ({rag_hits/total*100:.1f}%)  |  Saved WAVs: {with_wav}")
    print(
        f"  Hygiene / ITN    : fillers={filler_leaks}, fake_periods={fake_periods}, "
        f"alnum_zh_misses={alnum_misses}  |  User Repairs: {len(repairs)}"
    )
    if single_chunk_rows:
        native_pct = 100.0 * (1.0 - scaffold_interventions / len(single_chunk_rows))
        print(
            f"  Model Graduation : {len(single_chunk_rows) - scaffold_interventions}/{len(single_chunk_rows)} "
            f"({native_pct:.1f}%) Pass-2 native (code scaffold intervened on {scaffold_interventions})"
        )
    if p1_ms:
        print(f"  Pass 1 Latency   : p50={statistics.median(p1_ms):.0f} ms, p95={percentile(p1_ms, 0.95):.0f} ms")
    if p2_ms:
        print(f"  Pass 2 Latency   : p50={statistics.median(p2_ms):.0f} ms, p95={percentile(p2_ms, 0.95):.0f} ms")

    # Per-(model_version, app_version) breakdown for rigorous wave-over-wave A/B comparison.
    by_ver: Dict[tuple[str, str], List[sqlite3.Row]] = {}
    for r in rows:
        mv = (r["model_version"] if "model_version" in r.keys() else "") or "(legacy-unstamped)"
        av = (r["app_version"] if "app_version" in r.keys() else "") or "(legacy-unstamped)"
        by_ver.setdefault((mv, av), []).append(r)
    if len(by_ver) > 1 or any(mv != "(legacy-unstamped)" for mv, _ in by_ver):
        print("\n--- Breakdown by (Model Version, Chime App Version) ---")
        for (mv, av), grp in by_ver.items():
            g_sw = sum(1 for r in grp if r["pass1_draft"].strip() and r["final_text"].strip() and is_partial_swallow(r["pass1_draft"], r["final_text"]))
            g_fp = sum(1 for r in grp if FAKE_PERIOD_RE.search(r["final_text"]))
            g_an = sum(1 for r in grp if UNNORMALIZED_ALNUM_RE.search(r["final_text"]))
            g_gd = sum(1 for r in grp if r["noop_guarded"])
            print(
                f"  model={mv:<28} app={av:<20} n={len(grp):>3} | "
                f"partial_sw={g_sw} guard={g_gd} fake_p={g_fp} alnum_miss={g_an}"
            )

    if repairs:
        print("\n--- Cross-Modal User Repairs (Keyboard / Voice after Delete) ---")
        for rep in repairs[:15]:
            ts = datetime.fromtimestamp(rep["created_ms"] / 1000.0).strftime("%H:%M:%S")
            print(f"  [{ts}] ({rep['modality']}) {rep['diff_old']} -> {rep['diff_new']}  (voice_log_id={rep['voice_log_id']})")

    print(f"\n--- Latest {min(args.last, total)} Utterances ---")
    for r in reversed(rows[: args.last]):
        ts = datetime.fromtimestamp(r["created_ms"] / 1000.0).strftime("%H:%M:%S")
        flag = " [SWALLOWED!]" if (r["pass1_draft"].strip() and not r["final_text"].strip()) else ""
        if r["noop_guarded"]:
            flag += " [NOOP-RESCUED]"
        mv = (r["model_version"] if "model_version" in r.keys() else "") or "unstamped"
        av = (r["app_version"] if "app_version" in r.keys() else "") or "unstamped"
        st_raw = (r["stage_trace"] if "stage_trace" in r.keys() else "") or ""
        print(
            f"#{r['id']} [{ts}] model={mv} app={av} reason={r['stop_reason']} dur={r['audio_ms']}ms "
            f"p1={r['pass1_ms']}ms p2={r['pass2_ms']}ms rag=[{r['rag_terms']}]{flag}"
        )
        print(f"  P1   : {r['pass1_draft']}")
        print(f"  P2   : {r['pass2_raw']}")
        if st_raw:
            print(f"  STAGE: {st_raw}")
        print(f"  FINAL: {r['final_text']}")
        if r["wav_path"]:
            print(f"  WAV  : {r['wav_path']}")

    if args.export_jsonl is not None:
        repairs_by_log: Dict[int, List[sqlite3.Row]] = {}
        for rep in repairs:
            if rep["voice_log_id"] > 0:
                repairs_by_log.setdefault(int(rep["voice_log_id"]), []).append(rep)

        exported = []
        for r in rows:
            draft = r["pass1_draft"].strip()
            final = r["final_text"].strip()
            if not draft or not final:
                continue
            corrected = final
            repaired_terms = [t.strip() for t in r["rag_terms"].split(",") if t.strip()]
            for rep in repairs_by_log.get(int(r["id"]), []):
                if rep["diff_old"] and rep["diff_new"] and rep["diff_old"] in corrected:
                    corrected = corrected.replace(rep["diff_old"], rep["diff_new"])
                    if rep["diff_new"] not in repaired_terms:
                        repaired_terms.insert(0, rep["diff_new"])
            exported.append({
                "id": f"local_utt_{r['id']}",
                "prev": r["prev_commit"],
                "draft": draft,
                "target": f"[APPEND]{corrected}",
                "terms": repaired_terms,
                "category": "local_user_repair" if int(r["id"]) in repairs_by_log else "local_voice_clean",
                "wav_path": r["wav_path"],
            })
        args.export_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.export_jsonl.open("w", encoding="utf-8") as f:
            for item in exported:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"\nExported {len(exported)} local adaptation samples -> {args.export_jsonl}")


if __name__ == "__main__":
    main()
