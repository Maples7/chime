#!/usr/bin/env python3
"""
Unified Voice Ablation & Quantization Pareto Evaluator for Chime Paper & Releases.

Evaluates one or more checkpoints across:
  1. FLEURS Bilingual Raw CER (0-bias)
  2. Bilingual-Tech-30 ASR CER + Exact Tech-Entity Recall (Unbiased AND Biased)
  3. Silence Anti-Echo (10 hard bias-injected silence/noise clips)
  4. Deliver-75 Suite (overall CER, MECE Action Acc, HardNeg FalseRew, ITN-Arabic, ITN-Preserve-ZH,
     Syntactic Mid-Phrase Pause-Period removal)
  5. Group-64 Simulated Quantization Pareto (`fp16`, `a4e4d4`, `a4e8d4`, `a8e8d4`)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from qwen_asr.core.transformers_backend import (
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)
from train_asr_bi12l import (
    clear_qat_eval_cache,
    compute_cer,
    extract_asr_body,
    freeze_qat_eval_cache,
    greedy_transcribe_batch,
    load_bilingual_corpora,
    resample_to_16k,
    set_qat_enabled,
    wrap_module_for_qat,
)
from train_asr_wave2_written import (
    DISTRACTOR_TERMS,
    build_bias_prompt,
    make_silence_or_noise,
)
from train_asr_wave8_deliver import (
    build_deliver_prompt_text,
    extract_deliver_action,
    greedy_deliver_batch,
)


def strip_action(s: str) -> str:
    s = s.strip()
    for p in ("[APPEND]", "[REWRITE]", "[NOOP]"):
        if s.startswith(p):
            return s[len(p) :].strip()
    return s


def eval_checkpoint(
    name: str,
    ckpt_path: Path | None,
    quant_mode: str,
    p06: Path,
    processor,
    vocab_map: Dict,
    fleurs_audios,
    fleurs_refs,
    tech_eval_rows: List[Dict],
    silence_audios,
    silence_prompts,
    deliver_eval: List[Dict],
    device: torch.device,
) -> Dict:
    tokenizer = processor.tokenizer
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab = int(vocab_map["orig_vocab_size"])
    new_vocab = int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    student_eos = [int(sp["<|im_end|>"]), int(sp["<|endoftext|>"])]

    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.clamp_min(0).to(device)
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)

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

    if ckpt_path is not None and ckpt_path.is_file():
        sd = load_file(str(ckpt_path), device=str(device))
        thinker_sd = {k.removeprefix("thinker."): v.to(dtype=torch.bfloat16) for k, v in sd.items()}
        model.thinker.load_state_dict(thinker_sd, strict=False)
        model.thinker.lm_head.weight = model.thinker.model.embed_tokens.weight

    qat_mods = None
    if quant_mode != "fp16":
        spec = {
            "a4e4d4": (4, 4, 4),
            "a4e8d4": (4, 8, 4),
            "a8e8d4": (8, 8, 4),
        }[quant_mode]
        model = model.float()
        qat_mods = wrap_module_for_qat(
            model.thinker, audio_bits=spec[0], embed_bits=spec[1], decoder_bits=spec[2], group_size=64
        )
        set_qat_enabled(qat_mods, True)
        freeze_qat_eval_cache(qat_mods)
    model.eval()

    # 1. FLEURS raw CER
    fleurs_raw = greedy_transcribe_batch(
        model, processor, fleurs_audios, [""] * len(fleurs_audios),
        id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=96,
    )
    fleurs_hyps = [extract_asr_body(x) for x in fleurs_raw]
    fleurs_cer = compute_cer(fleurs_hyps, fleurs_refs)

    # 2. Silence anti-echo
    sil_raw = greedy_transcribe_batch(
        model, processor, silence_audios, silence_prompts,
        id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=32,
    )
    sil_echoes = sum(1 for h in sil_raw if len(extract_asr_body(h).strip()) > 0)

    # 3. Bilingual-Tech-30 (Unbiased AND Biased)
    tech_audios = [r["audio"] for r in tech_eval_rows]
    tech_refs = [r["raw_text"] for r in tech_eval_rows]
    tech_unbiased_raw = greedy_transcribe_batch(
        model, processor, tech_audios, [""] * len(tech_audios),
        id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=112,
    )
    tech_unbiased = [extract_asr_body(x) for x in tech_unbiased_raw]
    tech_bias_prompts = [", ".join(r.get("bias_terms", [])) for r in tech_eval_rows]
    tech_biased_raw = greedy_transcribe_batch(
        model, processor, tech_audios, tech_bias_prompts,
        id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=112,
    )
    tech_biased = [extract_asr_body(x) for x in tech_biased_raw]

    def entity_recall(hyps: List[str]) -> Tuple[int, int]:
        hits = total = 0
        for row, hyp in zip(tech_eval_rows, hyps):
            hl = hyp.lower()
            for term in row.get("bias_terms", []):
                total += 1
                if term.lower() in hl:
                    hits += 1
        return hits, total

    tu_cer = compute_cer(tech_unbiased, tech_refs)
    tb_cer = compute_cer(tech_biased, tech_refs)
    tu_hits, tu_tot = entity_recall(tech_unbiased)
    tb_hits, tb_tot = entity_recall(tech_biased)

    # 4. Deliver-75 breakdown
    deliv_prompts = [
        build_deliver_prompt_text(x["prev"], x.get("terms", []), x["draft"], response=None)
        for x in deliver_eval
    ]
    deliv_refs = [x["target"] for x in deliver_eval]
    deliv_hyps = greedy_deliver_batch(
        model, tokenizer, deliv_prompts, old_to_new_gpu, keep_ids, student_eos, max_new_tokens=160
    )
    if qat_mods is not None:
        clear_qat_eval_cache(qat_mods)

    deliv_cer = compute_cer(deliv_hyps, deliv_refs)
    act_ok = sum(
        1 for r, h in zip(deliv_refs, deliv_hyps)
        if extract_deliver_action(r) == extract_deliver_action(h)
    )

    hard_neg_tot = hard_neg_fr = 0
    itn_ar_tot = itn_ar_ok = 0
    itn_zh_tot = itn_zh_ok = 0
    syn_tot = syn_ok = 0

    for x, ref, hyp in zip(deliver_eval, deliv_refs, deliv_hyps):
        cat = x.get("category", "")
        if ("_neg_" in cat or cat.endswith("_neg")) and extract_deliver_action(ref) == "[APPEND]":
            hard_neg_tot += 1
            if extract_deliver_action(hyp) == "[REWRITE]":
                hard_neg_fr += 1
        body_h = strip_action(hyp)
        body_r = strip_action(ref)
        if cat == "w7_itn_arabic":
            itn_ar_tot += 1
            ref_nums = re.findall(r"\d+(?:\.\d+)?", body_r)
            hyp_nums = re.findall(r"\d+(?:\.\d+)?", body_h)
            if ref_nums == hyp_nums:
                itn_ar_ok += 1
        elif cat == "w7_itn_preserve_zh":
            itn_zh_tot += 1
            if len(re.findall(r"\d+", body_h)) <= len(re.findall(r"\d+", body_r)):
                itn_zh_ok += 1
        elif cat == "w7_syntactic_pause":
            syn_tot += 1
            if "。" not in body_h[:-1]:
                syn_ok += 1

    res = {
        "name": name,
        "quant": quant_mode,
        "fleurs_cer": round(fleurs_cer * 100, 3),
        "sil_echo": f"{sil_echoes}/10",
        "tech_unbiased_cer": round(tu_cer * 100, 3),
        "tech_unbiased_recall": f"{tu_hits}/{tu_tot} ({100.0*tu_hits/max(1,tu_tot):.1f}%)",
        "tech_biased_cer": round(tb_cer * 100, 3),
        "tech_biased_recall": f"{tb_hits}/{tb_tot} ({100.0*tb_hits/max(1,tb_tot):.1f}%)",
        "deliver_cer": round(deliv_cer * 100, 3),
        "act_acc": f"{act_ok}/{len(deliver_eval)}",
        "false_rew": f"{hard_neg_fr}/{hard_neg_tot}",
        "itn_arabic_exact": f"{itn_ar_ok}/{itn_ar_tot}",
        "itn_zh_preserve": f"{itn_zh_ok}/{itn_zh_tot}",
        "syntactic_pause_clean": f"{syn_ok}/{syn_tot}",
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/content/chime_asr"))
    ap.add_argument("--deliver-eval", type=Path, default=Path("/content/chime_asr/wave7_deliver_data/eval_deliver.jsonl"))
    ap.add_argument("--tech-eval", type=Path, default=Path("/content/chime_asr/wave8_bilingual_audio/eval_manifest.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("/content/chime_asr/ablation_matrix_results.json"))
    ap.add_argument("--spec", action="append", required=True, help="name:ckpt_path_or_none:quant_mode")
    args = ap.parse_args()

    device = torch.device("cuda")
    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text(encoding="utf-8"))
    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p06))

    _, eval_items = load_bilingual_corpora(max_fleurs_zh=20, max_fleurs_en=20, max_aishell=20, max_libri=20)
    fleurs_audios = [x["audio"] for x in eval_items]
    fleurs_refs = [x["raw_text"] for x in eval_items]

    rng_eval = random.Random(999)
    zh_2c_stress = ["基座", "瘦金体", "苹方", "内测", "幂等", "古籍", "回滚", "鉴权", "发版", "压测"]
    silence_pool = list(DISTRACTOR_TERMS) + zh_2c_stress
    silence_audios = [make_silence_or_noise(rng_eval) for _ in range(10)]
    silence_prompts = [
        build_bias_prompt(i % 2 == 0, rng_eval.sample(zh_2c_stress, 3) + rng_eval.sample(silence_pool, 3), rng_eval, force_bias=True)
        for i in range(10)
    ]

    deliver_eval = [
        json.loads(ln)
        for ln in args.deliver_eval.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tech_eval_rows = []
    if args.tech_eval.is_file():
        for ln in args.tech_eval.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            w, sr = sf.read(r["audio_path"], dtype="float32")
            r["audio"] = resample_to_16k(w, sr)
            tech_eval_rows.append(r)

    results = []
    for item in args.spec:
        name, ckpt_s, qmode = item.split(":", 2)
        ckpt = None if ckpt_s.lower() == "none" else Path(ckpt_s)
        results.append(
            eval_checkpoint(
                name, ckpt, qmode, p06, processor, vocab_map,
                fleurs_audios, fleurs_refs, tech_eval_rows,
                silence_audios, silence_prompts, deliver_eval, device,
            )
        )

    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ABLATION_MATRIX_DONE count={len(results)} saved={args.out}", flush=True)


if __name__ == "__main__":
    main()
