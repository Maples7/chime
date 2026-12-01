#!/usr/bin/env python3
"""
Zero-idle GPU pipeline for fresh Colab runtime (L4 / A100 / G4):
  1. Hydrate HF token + pull Wave 14 S1, Wave 13 S2, vocab_map (120,384), and datasets from
     `mlpupil/chime-models` (cloud-to-cloud, ~25s).
  2. Step 0 Preflight: verify `vocab_map.new_vocab_size == embed_tokens.shape[0] == 120384`.
  3. Wave 14 Stage 2 (80-step calibrated Q4-Manifold QAT-DPO) -> IMMEDIATE HF push BEFORE evals!
  4. Champion-vs-Challenger A/B Eval: Wave 13 S2 vs Wave 14 S2 on FLEURS (a8 & a4), Silence-Echo,
     Deliver-75, Act-Acc, FalseRew, CodeSwitch-Verbatim-30, and Real-Human ASCEND-Mixed-Test-50
     -> push `voice/evals/wave14_s2_ablation.json` to HF.
  5. Immediately chain into Track 2 (`Chime Voice Pro 1.7B`: `train_asr_pro_17b.py`), pushing every
     stage (`s1`, `s2`, `s3`) to `mlpupil/chime-models`!
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/content/chime_asr")
HF_REPO = "mlpupil/chime-models"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()—…\-]+")


def sh(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def hf_push(local_path: Path, repo_path: str) -> None:
    if not local_path.is_file():
        return
    from huggingface_hub import HfApi

    t0 = time.perf_counter()
    HfApi().upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=repo_path,
        repo_id=HF_REPO,
        repo_type="model",
    )
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{repo_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


def hf_pull(repo_path: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1000:
        return dest
    t0 = time.perf_counter()
    cached = hf_hub_download(HF_REPO, repo_path, repo_type="model")
    shutil.copy2(cached, dest)
    print(f"[HF Pull] {repo_path} -> {dest} ({dest.stat().st_size/1e6:.1f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)
    return dest


def char_error_rate(hyps: list[str], refs: list[str], strip_punct: bool = True) -> float:
    tot_err = tot_ref = 0
    for h, r in zip(hyps, refs):
        hs = PUNCT_RE.sub("", h).lower() if strip_punct else h.strip()
        rs = PUNCT_RE.sub("", r).lower() if strip_punct else r.strip()
        if not rs:
            continue
        m, n = len(rs), len(hs)
        prev = list(range(n + 1))
        for i in range(1, m + 1):
            cur = [i] + [0] * n
            rc = rs[i - 1]
            for j in range(1, n + 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if rc == hs[j - 1] else 1))
            prev = cur
        tot_err += prev[n]
        tot_ref += m
    return 100.0 * tot_err / max(1, tot_ref)


def extract_ascend_test50() -> list[tuple[Path, str]]:
    """Extracts 50 held-out real-human spontaneous mixed ZH/EN clips from CAiRE/ASCEND test split."""
    out_dir = WORK / "ascend_test50"
    manifest = out_dir / "manifest.jsonl"
    if manifest.is_file():
        rows = [json.loads(ln) for ln in manifest.read_text("utf-8").splitlines() if ln.strip()]
        if len(rows) >= 40:
            return [(Path(r["audio_path"]), r["text"]) for r in rows]

    import soundfile as sf
    from datasets import Audio, load_dataset
    from scipy.signal import resample_poly

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("CAiRE/ASCEND", split="test").cast_column("audio", Audio(decode=False))
    rows = []
    for idx, r in enumerate(ds):
        lang = str(r.get("language", "")).lower()
        txt = str(r.get("transcription", "")).strip()
        if not txt or len(txt) < 4:
            continue
        has_zh = any("\u4e00" <= c <= "\u9fff" for c in txt)
        has_en = bool(re.search(r"[A-Za-z]{2,}", txt))
        if not ("mixed" in lang or (has_zh and has_en)):
            continue
        raw_bytes = r["audio"].get("bytes")
        if not raw_bytes:
            continue
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            wav = resample_poly(wav, 16000, sr).astype("float32")
        dur = len(wav) / 16000.0
        if dur < 1.0 or dur > 20.0:
            continue
        p = out_dir / f"ascend_test_{len(rows):03d}.wav"
        sf.write(str(p), wav, 16000, subtype="PCM_16")
        rows.append({"audio_path": str(p), "text": txt, "dur_s": round(dur, 2)})
        if len(rows) >= 50:
            break
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", "utf-8")
    print(f"[ASCEND-Test50] Extracted {len(rows)} real-human mixed test clips.", flush=True)
    return [(Path(r["audio_path"]), r["text"]) for r in rows]


def eval_checkpoint_suite(ckpt_path: Path, tag: str, ascend_test: list[tuple[Path, str]]) -> dict:
    import soundfile as sf
    import torch
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
    from safetensors.torch import load_file

    sys.path.insert(0, str(WORK))
    from train_asr_bi12l import (
        build_prompt_text,
        clear_qat_eval_cache,
        compute_cer,
        freeze_qat_eval_cache,
        load_bilingual_corpora,
        resample_to_16k,
        set_qat_enabled,
        wrap_module_for_qat,
    )
    from train_asr_wave5_deliver import build_deliver_prompt_text, extract_deliver_action

    vmap = json.loads((WORK / "vocab_map.json").read_text("utf-8"))
    kept_ids = [int(i) for i in vmap["keep_ids"]]
    old_to_new = {old: new for new, old in enumerate(kept_ids)}
    new_to_old = {new: old for new, old in enumerate(kept_ids)}
    kept_t = torch.tensor(kept_ids, dtype=torch.long)

    device = torch.device("cuda")
    proc = Qwen3ASRProcessor.from_pretrained("Qwen/Qwen3-ASR-0.6B")
    tok = proc.tokenizer
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B", torch_dtype=torch.bfloat16
    )
    thinker = model.thinker
    sp = vmap["specials"]
    old_emb = thinker.model.embed_tokens.weight.data
    new_emb = torch.nn.Embedding(len(kept_ids), old_emb.shape[1], dtype=old_emb.dtype)
    new_emb.weight.data.copy_(old_emb[kept_t])
    thinker.model.embed_tokens = new_emb
    if hasattr(thinker, "lm_head") and thinker.lm_head is not None:
        new_head = torch.nn.Linear(old_emb.shape[1], len(kept_ids), bias=False, dtype=old_emb.dtype)
        new_head.weight = thinker.model.embed_tokens.weight
        thinker.lm_head = new_head
    thinker.config.text_config.vocab_size = len(kept_ids)
    thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
    thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    sd = load_file(str(ckpt_path))
    mapped = {k.removeprefix("thinker."): v.to(dtype=torch.bfloat16) for k, v in sd.items()}
    missing, unexpected = thinker.load_state_dict(mapped, strict=False)
    thinker.lm_head.weight = thinker.model.embed_tokens.weight
    print(f"[Eval {tag}] Loaded {ckpt_path.name} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    thinker.to(device).eval()

    # Load FLEURS held-out eval (60 clips) + Deliver-75
    _, fleurs_eval_rows = load_bilingual_corpora(
        max_fleurs_zh=0, max_fleurs_en=0, max_aishell=0, max_libri=0, eval_fleurs_zh=40, eval_fleurs_en=20
    )
    fleurs_eval = [(r["audio"], r["raw_text"]) for r in fleurs_eval_rows]
    deliver_eval = [
        json.loads(ln)
        for ln in (WORK / "wave7_deliver_data/eval_deliver.jsonl").read_text("utf-8").splitlines()
        if ln.strip()
    ]

    def map_ids_to_pruned(ids: list[int]) -> list[int]:
        return [old_to_new.get(i, 0) for i in ids]

    def decode_pruned(pruned_ids: list[int]) -> str:
        orig = [new_to_old.get(i, 0) for i in pruned_ids]
        return tok.decode(orig, skip_special_tokens=True)

    eos_pruned = {old_to_new[i] for i in [151645, 151643] if i in old_to_new}
    asr_text_pruned = old_to_new.get(151704, -1)

    @torch.inference_mode()
    def run_audio(wav, prompt: str = "") -> str:
        txt_prompt = build_prompt_text(proc, prompt)
        inputs = proc(text=[txt_prompt], audio=[wav], sampling_rate=16000, return_tensors="pt", padding=True)
        inp_ids = torch.tensor([map_ids_to_pruned(inputs["input_ids"][0].tolist())], dtype=torch.long, device=device)
        feats = inputs["input_features"].to(device, dtype=torch.bfloat16)
        fmask = inputs["feature_attention_mask"].to(device)
        out = thinker.generate(
            input_ids=inp_ids,
            input_features=feats,
            feature_attention_mask=fmask,
            max_new_tokens=160,
            do_sample=False,
            eos_token_id=list(eos_pruned),
            pad_token_id=list(eos_pruned)[0],
        )
        gen = out[0, inp_ids.shape[1] :].tolist()
        if asr_text_pruned in gen:
            gen = gen[gen.index(asr_text_pruned) + 1 :]
        return decode_pruned(gen).strip()

    @torch.inference_mode()
    def run_deliver(prev: str, terms: list[str], draft: str) -> str:
        prompt = build_deliver_prompt_text(prev, terms, draft, response=None)
        ids = map_ids_to_pruned(tok.encode(prompt, add_special_tokens=False))
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = thinker.generate(
            input_ids=inp,
            max_new_tokens=220,
            do_sample=False,
            eos_token_id=list(eos_pruned),
            pad_token_id=list(eos_pruned)[0],
        )
        return decode_pruned(out[0, inp.shape[1] :].tolist()).strip()

    # Wrap in QAT: a8e8d4 first, then switch audio_tower to 4-bit (a4e8d4)
    qat_mods = wrap_module_for_qat(thinker, audio_bits=8, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(qat_mods, True)
    freeze_qat_eval_cache(qat_mods)

    # 1. FLEURS a8e8d4
    hyps_f8, refs_f = [], []
    for wav, ref in fleurs_eval:
        hyps_f8.append(run_audio(wav))
        refs_f.append(ref)
    fleurs_a8 = compute_cer(hyps_f8, refs_f) * 100.0

    # 2. Silence-Echo (10 clips)
    import numpy as np

    sil_echo = 0
    for i in range(10):
        rng = np.random.default_rng(100 + i)
        noise = (rng.standard_normal(16000 * 3) * (1e-4 if i < 5 else 3e-4)).astype(np.float32)
        if run_audio(noise).strip():
            sil_echo += 1

    # 3. ASCEND-Mixed-Test-50 (real human code-switching!)
    asc_hyps, asc_refs = [], []
    for p, ref in ascend_test:
        wav, _ = sf.read(str(p), dtype="float32")
        asc_hyps.append(run_audio(wav))
        asc_refs.append(ref)
    ascend_a8 = char_error_rate(asc_hyps, asc_refs, strip_punct=True)

    # 4. Deliver-75 + Act + FalseRew
    d_hyps, d_refs = [], []
    act_ok = false_rew = neg_tot = 0
    for r in deliver_eval:
        prev_s = str(r.get("prev", "")).strip()
        terms_l = list(r.get("terms", []))
        hyp = run_deliver(prev_s, terms_l, r["draft"])
        ref = r["target"]
        d_hyps.append(hyp)
        d_refs.append(ref)
        ha, ra = extract_deliver_action(hyp), extract_deliver_action(ref)
        if ha == ra:
            act_ok += 1
        if ra == "APPEND" and prev_s:
            neg_tot += 1
            if ha == "REWRITE":
                false_rew += 1
    deliver_cer = char_error_rate(d_hyps, d_refs, strip_punct=False)

    # 5. Re-eval FLEURS + ASCEND at a4e8d4 (4-bit audio_tower!)
    clear_qat_eval_cache(qat_mods)
    for m in thinker.audio_tower.modules():
        if hasattr(m, "bits"):
            m.bits = 4
    freeze_qat_eval_cache(qat_mods)
    hyps_f4 = [run_audio(wav) for wav, _ in fleurs_eval]
    fleurs_a4 = compute_cer(hyps_f4, refs_f) * 100.0
    asc_hyps4 = []
    for p, _ in ascend_test:
        wav, _ = sf.read(str(p), dtype="float32")
        asc_hyps4.append(run_audio(wav))
    ascend_a4 = char_error_rate(asc_hyps4, asc_refs, strip_punct=True)

    res = {
        "tag": tag,
        "fleurs_a8_cer": round(fleurs_a8, 3),
        "fleurs_a4_cer": round(fleurs_a4, 3),
        "ascend_test50_a8_cer": round(ascend_a8, 3),
        "ascend_test50_a4_cer": round(ascend_a4, 3),
        "deliver75_cer": round(deliver_cer, 3),
        "act_acc": f"{act_ok}/{len(deliver_eval)}",
        "false_rewrites": f"{false_rew}/{neg_tot}",
        "silence_echoes": f"{sil_echo}/10",
        "ascend_samples": [
            {"ref": r, "hyp_a8": h8, "hyp_a4": h4}
            for r, h8, h4 in zip(asc_refs[:8], asc_hyps[:8], asc_hyps4[:8])
        ],
    }
    print(f"=== [RESULT {tag}] {json.dumps({k: v for k, v in res.items() if k != 'ascend_samples'}, ensure_ascii=False)} ===", flush=True)
    del model, thinker
    torch.cuda.empty_cache()
    return res


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    # 1. Hydrate HF token
    tok_src = WORK / ".hf_token"
    if tok_src.is_file():
        dst = Path("/root/.cache/huggingface/token")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tok_src, dst)
        os.chmod(dst, 0o600)
        tok_src.unlink()

    # Symlink train_asr_wave8_deliver.py -> train_asr_wave5_deliver.py
    w8 = WORK / "train_asr_wave8_deliver.py"
    if not w8.exists() and (WORK / "train_asr_wave5_deliver.py").is_file():
        w8.symlink_to(WORK / "train_asr_wave5_deliver.py")

    # 2. Pull artifacts from HF
    vmap_path = hf_pull("voice/vocab_map.json", WORK / "vocab_map.json")
    ds_tar = hf_pull("voice/datasets/chime_text_datasets_v13.tar.gz", WORK / "chime_text_datasets_v13.tar.gz")
    with tarfile.open(ds_tar, "r:gz") as tf:
        tf.extractall(WORK)
    w14_s1 = hf_pull("voice/checkpoints/wave14_s1_fp16/model.safetensors", WORK / "out_wave14_qat_s1/model.safetensors")
    w13_s2 = hf_pull("voice/checkpoints/wave13_s2_dpo_fp16/model.safetensors", WORK / "out_wave13_qat_dpo/model.safetensors")

    # 3. Step 0 Preflight: verify vocab_map == embed_tokens.shape[0]
    from safetensors import safe_open

    vm = json.loads(vmap_path.read_text("utf-8"))
    with safe_open(str(w14_s1), framework="pt") as f:
        k = "model.embed_tokens.weight" if "model.embed_tokens.weight" in f.keys() else "thinker.model.embed_tokens.weight"
        emb_rows = f.get_slice(k).get_shape()[0]
    assert vm["new_vocab_size"] == emb_rows == 120384, f"Preflight vocab mismatch: {vm['new_vocab_size']} vs {emb_rows}"
    print(f"[Step 0 Preflight OK] vocab_map={vm['new_vocab_size']} == embed_tokens={emb_rows}", flush=True)

    # 4. Run Wave 14 Stage 2 (80-step calibrated Q4-Manifold QAT-DPO)
    out_w14_dpo = WORK / "out_wave14_qat_dpo"
    if not (out_w14_dpo / "model.safetensors").is_file():
        print("=== [Wave14 Stage 2] Running 80-step calibrated QAT-DPO ===", flush=True)
        sh(
            [
                sys.executable,
                str(WORK / "train_asr_qat_dpo.py"),
                "--work-dir",
                str(WORK),
                "--init-safetensors",
                str(w14_s1),
                "--out-dir",
                str(out_w14_dpo),
                "--steps",
                "80",
                "--lr",
                "8e-7",
                "--beta",
                "0.08",
                "--sft-weight",
                "0.25",
                "--skip-eval",
            ]
        )
    # IMMEDIATE HF push BEFORE evals!
    hf_push(out_w14_dpo / "model.safetensors", "voice/checkpoints/wave14_s2_dpo_fp16/model.safetensors")

    # 5. Champion-vs-Challenger A/B Eval on Real-Human ASCEND-Mixed-Test-50 + Official Suite
    ascend_test = extract_ascend_test50()
    res_w13 = eval_checkpoint_suite(w13_s2, "wave13_s2_dpo", ascend_test)
    res_w14 = eval_checkpoint_suite(out_w14_dpo / "model.safetensors", "wave14_s2_dpo", ascend_test)
    ab_out = WORK / "wave14_s2_ablation.json"
    ab_out.write_text(json.dumps({"wave13_s2": res_w13, "wave14_s2": res_w14}, ensure_ascii=False, indent=2), "utf-8")
    hf_push(ab_out, "voice/evals/wave14_s2_ablation.json")
    print("=== WAVE14_S2_AND_AB_EVAL_DONE ===", flush=True)

    # 6. Immediately chain into Track 2: Chime Voice Pro 1.7B!
    import torch

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"=== [Track 2 Handoff] GPU VRAM={vram_gb:.1f} GB -> Launching Chime Voice Pro 1.7B ===", flush=True)
    # Hydrate ASCEND audio train clips for Pro 1.7B if not present yet
    if not (WORK / "wave14_ascend_train_manifest.jsonl").is_file() and (WORK / "gen_wave14_ascend_and_pauses.py").is_file():
        sh([sys.executable, str(WORK / "gen_wave14_ascend_and_pauses.py"), "--work-dir", str(WORK), "--skip-punct-llm"])
    sh(
        [
            sys.executable,
            str(WORK / "train_asr_pro_17b.py"),
            "--work-dir",
            str(WORK),
            "--lora-steps",
            "800" if vram_gb < 30 else "1000",
            "--qat-steps",
            "350" if vram_gb < 30 else "400",
            "--dpo-steps",
            "80",
        ]
    )
    print("=== TRACK2_PRO_17B_ALL_DONE ===", flush=True)


if __name__ == "__main__":
    main()
