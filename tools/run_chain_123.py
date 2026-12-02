#!/usr/bin/env python3
"""Zero-idle A100-80GB sequential chain:
  1. Wave 15.1 gentle NLL-anchored DPO polish on Wave 15 S1 KD-QAT (0.6B)
  2. 2-Layer EAGLE-3 TTT-4 speculative draft head for Pro 1.7B S2 QAT
  3. Stage-2 Pinyin Neural Reranker upgrade: BI-12L 44.7K e4_l3 distilled from Qwen3-14B-Base
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

WORK = Path("/content/chime_asr")
HF_REPO = "mlpupil/chime-models"


def run_step(name: str, cmd: list[str]) -> bool:
    t0 = time.perf_counter()
    print(f"\n==================== [CHAIN START] {name} ====================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, check=False).returncode
    dt = time.perf_counter() - t0
    print(f"==================== [CHAIN END] {name} rc={rc} ({dt/60:.1f} min) ====================\n", flush=True)
    return rc == 0


def push_folder(local_dir: Path, repo_prefix: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    for p in sorted(local_dir.iterdir()):
        if p.is_file() and not p.name.endswith("_latest_fp16.safetensors"):
            dest = f"{repo_prefix}/{p.name}"
            print(f"[HF Push] {p} ({p.stat().st_size/1e6:.1f} MB) -> {HF_REPO}:{dest}", flush=True)
            api.upload_file(path_or_fileobj=str(p), path_in_repo=dest, repo_id=HF_REPO, repo_type="model")


def main() -> None:
    t_all = time.perf_counter()

    # Step 1: Wave 15.1 gentle NLL-anchored DPO polish on 0.6B S1 champion
    ok1 = run_step(
        "1/3 Wave 15.1 Gentle NLL-Anchored DPO (0.6B)",
        [
            sys.executable,
            "-u",
            str(WORK / "train_asr_wave15_1_polish.py"),
            "--work-dir",
            str(WORK),
            "--steps",
            "32",
            "--lr",
            "2.5e-6",
            "--beta",
            "0.08",
            "--nll-weight",
            "0.45",
        ],
    )

    # Step 2: 2-Layer EAGLE-3 TTT-4 for Pro 1.7B S2 QAT (warm-started from 1L TTT-4 ckpt)
    init_src = WORK / "out_eagle_1.7b/eagle_draft_fp16.safetensors"
    init_copy = WORK / "eagle_1.7b_1l_ttt4_init.safetensors"
    if init_src.is_file() and not init_copy.is_file():
        shutil.copy2(init_src, init_copy)
    eagle_cmd = [
        sys.executable,
        "-u",
        str(WORK / "train_asr_eagle_draft.py"),
        "--work-dir",
        str(WORK),
        "--model-size",
        "1.7b",
        "--num-layers",
        "2",
        "--rollout-k",
        "4",
        "--steps",
        "1800",
        "--lr",
        "4e-4",
        "--hf-suffix=_2l_ttt4",
        "--backbone-ckpt",
        str(WORK / "out_pro_17b_s2_qat/model.safetensors"),
    ]
    if init_copy.is_file():
        eagle_cmd.extend(["--init-eagle-ckpt", str(init_copy)])
    ok2 = run_step("2/3 2-Layer EAGLE-3 TTT-4 (Pro 1.7B S2)", eagle_cmd)

    # Step 3: Stage-2 Pinyin Reranker BI-12L 44.7K e4_l3 distilled from Qwen3-14B-Base
    t2_work = WORK / "tier2_14b_work"
    t2_out = WORK / "out_tier2_bi12l_14b"
    ok3 = run_step(
        "3/3 Stage-2 Pinyin BI-12L 44.7K e4_l3 (Qwen3-14B-Base Teacher)",
        [
            sys.executable,
            "-u",
            str(WORK / "train_tier2_bi12l.py"),
            "--vocab-ref",
            str(WORK / "tier2_vocab_ref.json"),
            "--work-dir",
            str(t2_work),
            "--out-dir",
            str(t2_out),
            "--student-base",
            "Qwen/Qwen3-1.7B-Base",
            "--teacher-base",
            "Qwen/Qwen3-14B-Base",
            "--num-layers",
            "12",
            "--corpus-blocks",
            "160000",
            "--steps",
            "5000",
            "--batch-size",
            "16",
            "--grad-accum",
            "2",
            "--lr",
            "1.5e-4",
            "--qat-bits",
            "3",
            "--qat-start-frac",
            "0.70",
            "--eval-every",
            "500",
            "--save-every",
            "1000",
        ],
    )
    if ok3 and (t2_out / "student_fp16.safetensors").is_file():
        push_folder(t2_out, "tier2/bi12l_14b_teacher_e4_l3")

    print(
        f"CHAIN_123_ALL_DONE ok1={ok1} ok2={ok2} ok3={ok3} total_min={(time.perf_counter()-t_all)/60:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
