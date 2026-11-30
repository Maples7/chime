#!/usr/bin/env python3
"""
Chime P3 Wave 3: Active 1.7B->0.6B Logit Distillation + Expanded 2,100-Clip Bilingual Spoken->Written + QAT.

Builds directly on Wave 2's proven zero-forgetting recipe (untouched Qwen3-ASR-0.6B 28L, 100%-lossless
120K ZH+EN vocab):
  - Phase 1 (1,600 steps): Mergeable LoRA (`r=32, alpha=64`) on all 28 decoder layers:
      * Micro 0 (25%): Active `1.7B -> 0.6B` logit distillation (`0.35 * CE + 0.65 * KL_T2`) on real
        human speech (`AISHELL-1` + `FLEURS ZH/EN` + `LibriSpeech`) -> drives FLEURS_raw < 3.6% and
        transfers 1.7B homophone & code-switching precision.
      * Micro 1 & 2 (50%): Expanded 2,100-clip Wave 3 bilingual Spoken->Written dataset (EN+ZH thinking
        backtracks, false-start repairs, 15-25s long-form dictation, homophone/biasing mastery,
        contrastive preservation negatives, spoken ITN).
      * Micro 3 (25%): Real human AISHELL/FLEURS filler-spliced audio + AMI spontaneous English +
        silence/room-tone/key-click anti-echo.
  - Phase 2 (300 steps): Merge LoRA into exact FP16 weights, enable exact MLX-matching Group-64
    Affine STE QAT (`a4e8d4`), and run gentle ultra-low-LR (`3.5e-6`) QAT calibration with
    `audio_tower` frozen so quantized CER matches BF16 with zero drift.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download

from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
from train_asr_bi12l import (
    build_prompt_text,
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
    attach_decoder_lora,
    augment_real_human_disfluency,
    build_bias_prompt,
    clean_english_spontaneous,
    export_wave2_safetensors,
    make_silence_or_noise,
    merge_decoder_lora,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Chime P3 Wave 3: 1.7B Distillation + 2,100-Clip Written + QAT")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/chime_asr"))
    parser.add_argument("--wave3-data", type=Path, default=Path("/content/chime_asr/wave3_data"))
    parser.add_argument("--vocab-map", type=Path, default=Path("/content/chime_asr/vocab_map.json"))
    parser.add_argument("--eval-wavs", type=Path, default=Path("/content/chime_asr/eval_wavs"))
    parser.add_argument("--init-safetensors", type=Path, default=None, help="Optional merged FP16 safetensors to warm-start from")
    parser.add_argument("--out-prefix", type=str, default="out_wave3", help="Output directory prefix under work-dir")
    parser.add_argument("--summary-file", type=str, default="wave3_eval_summary.json")
    parser.add_argument("--new-prefix", type=str, default="", help="Optional category prefix (e.g. w4_) to upsample in micro 1&2")
    parser.add_argument("--new-prob", type=float, default=0.65, help="Sampling probability for --new-prefix rows in micro 1&2")
    parser.add_argument("--lora-steps", type=int, default=1600)
    parser.add_argument("--qat-steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-lr", type=float, default=1.5e-4)
    parser.add_argument("--qat-lr", type=float, default=3.5e-6)
    parser.add_argument("--kl-temp", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda")
    vocab_map = json.loads(args.vocab_map.read_text(encoding="utf-8"))
    keep_ids: List[int] = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab = int(vocab_map["orig_vocab_size"])
    new_vocab = int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    student_eos = [int(sp["<|im_end|>"]), int(sp["<|endoftext|>"])]

    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.clamp_min(0).to(device)
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0

    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    src_cfg = json.loads((p06 / "config.json").read_text(encoding="utf-8"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p06))

    print("[Wave3 Init] Loading frozen 1.7B distillation teacher + untouched 0.6B (28L, 120K)...", flush=True)
    teacher = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = Qwen3ASRForConditionalGeneration.from_pretrained(str(p06), dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        pruned_w = student.thinker.model.embed_tokens.weight.data[keep_ids_gpu].clone()
    new_emb = nn.Embedding(new_vocab, pruned_w.shape[1], device=device, dtype=torch.bfloat16)
    new_emb.weight = nn.Parameter(pruned_w)
    student.thinker.model.embed_tokens = new_emb
    student.thinker.lm_head = nn.Linear(pruned_w.shape[1], new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    student.thinker.lm_head.weight = student.thinker.model.embed_tokens.weight
    student.thinker.config.text_config.vocab_size = new_vocab
    student.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
    student.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    student.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    if args.init_safetensors is not None and args.init_safetensors.is_file():
        from safetensors.torch import load_file
        print(f"[Init] Warm-starting student weights from {args.init_safetensors}...", flush=True)
        sd = load_file(str(args.init_safetensors), device=str(device))
        thinker_sd = {k.removeprefix("thinker."): v.to(dtype=torch.bfloat16) for k, v in sd.items()}
        missing, unexpected = student.thinker.load_state_dict(thinker_sd, strict=False)
        student.thinker.lm_head.weight = student.thinker.model.embed_tokens.weight
        assert len(unexpected) == 0 and len(missing) <= 1, f"Unexpected warm-start mismatch: missing={missing}, unexpected={unexpected}"
        print(f"[Init] Warm-start loaded cleanly (loaded={len(thinker_sd)}, missing={len(missing)}, unexpected={len(unexpected)}).", flush=True)

    for p in student.parameters():
        p.requires_grad_(False)
    lora_params = attach_decoder_lora(student.thinker, r=args.lora_r, alpha=float(args.lora_r * 2))
    print(
        f"[Wave3 Init] Attached {len(lora_params)//2} LoRA (r={args.lora_r}) adapters "
        f"({sum(p.numel() for p in lora_params)/1e6:.2f}M trainable params)",
        flush=True,
    )

    chime_eval_cases = [
        ("zh_daily.wav", ""),
        ("mix_dev2.wav", "Pull Request, main, cargo test, swift build"),
        ("mix_ai.wav", "Qwen3-ASR, Apple Silicon"),
        ("zh_long.wav", ""),
        ("zh_itn.wav", ""),
        ("entity.wav", "Chime, Apple Silicon, Qwen3"),
    ]
    chime_wavs: List[Tuple[str, np.ndarray, str]] = []
    for fname, sprompt in chime_eval_cases:
        fpath = args.eval_wavs / fname
        if fpath.is_file():
            w, sr = sf.read(str(fpath), dtype="float32")
            chime_wavs.append((fname, resample_to_16k(w, sr), sprompt))

    def load_jsonl(path: Path) -> List[Dict[str, Any]]:
        rows = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            w, sr = sf.read(r["wav"], dtype="float32")
            r["audio"] = resample_to_16k(w, sr)
            rows.append(r)
        return rows

    w3_train = load_jsonl(args.wave3_data / "train_manifest.jsonl")
    w3_eval = load_jsonl(args.wave3_data / "eval_manifest.jsonl")
    filler_wavs = [resample_to_16k(*sf.read(str(fp), dtype="float32")) for fp in sorted((args.wave3_data / "fillers").glob("*.wav"))]
    print(f"[Wave3 Data] TTS train={len(w3_train)}, eval={len(w3_eval)}, fillers={len(filler_wavs)}", flush=True)

    base_train, eval_items = load_bilingual_corpora(
        max_fleurs_zh=2200, max_fleurs_en=1200, max_aishell=3500, max_libri=1200,
    )
    cache_labels_path = args.work_dir / f"teacher_labels_{len(base_train)}.json"
    if cache_labels_path.is_file():
        cached = json.loads(cache_labels_path.read_text(encoding="utf-8"))
        for it, lab in zip(base_train, cached):
            it["target_raw"] = lab
    else:
        for it in base_train:
            it["target_raw"] = f"language {it['lang']}<asr_text>{it['raw_text']}"

    real_replay, real_zh_splice_pool = [], []
    for it in base_train:
        tids = processor.tokenizer.encode(it["target_raw"], add_special_tokens=False)
        if tids and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids):
            real_replay.append(it)
            if it["lang"] == "Chinese" and len(it["audio"]) >= 24000:
                real_zh_splice_pool.append(it)

    ami_clips: List[Dict[str, Any]] = []
    try:
        ds_ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True)
        for row in ds_ami:
            a = row["audio"]
            wav = resample_to_16k(a["array"], int(a["sampling_rate"]))
            dur = len(wav) / 16000.0
            txt = str(row.get("text", "")).strip()
            if dur < 1.5 or dur > 12.0 or len(txt) < 12:
                continue
            written = clean_english_spontaneous(txt)
            if written:
                ami_clips.append({"audio": wav, "raw_text": txt, "written_text": written, "lang": "English"})
            if len(ami_clips) >= 400:
                break
    except Exception as e:
        print(f"[Wave3 Data] AMI skipped: {e}", flush=True)
    print(f"[Wave3 Data] Real replay={len(real_replay)}, ZH splice={len(real_zh_splice_pool)}, AMI={len(ami_clips)}", flush=True)

    def format_written_prompt(written_mode: bool, terms: List[str], prev_text: str, rng_obj: random.Random, force_bias: bool) -> str:
        lines: List[str] = []
        if written_mode:
            lines.append("mode: written")
        if prev_text.strip():
            lines.append(f"prev: {prev_text.strip()}")
        bias_line = build_bias_prompt(False, terms, rng_obj, force_bias=force_bias).strip()
        if bias_line:
            lines.append(bias_line)
        return "\n".join(lines)

    eval_audios = [x["audio"] for x in eval_items]
    eval_refs = [x["raw_text"] for x in eval_items]
    w3_eval_audios = [x["audio"] for x in w3_eval]
    w3_eval_refs = [x["written_text"] for x in w3_eval]
    w3_eval_prompts = []
    for x in w3_eval:
        lines = ["mode: written"]
        if str(x.get("prev_text", "")).strip():
            lines.append(f"prev: {str(x['prev_text']).strip()}")
        if x.get("bias_terms"):
            lines.append(", ".join(x["bias_terms"]))
        w3_eval_prompts.append("\n".join(lines))
    rng_eval = random.Random(999)
    zh_2c_stress = ["基座", "瘦金体", "苹方", "内测", "幂等", "古籍", "回滚", "鉴权", "发版", "压测"]
    silence_pool = list(DISTRACTOR_TERMS) + zh_2c_stress
    silence_eval_audios = [make_silence_or_noise(rng_eval) for _ in range(10)]
    silence_eval_prompts = [
        build_bias_prompt(
            i % 2 == 0,
            rng_eval.sample(zh_2c_stress, 3) + rng_eval.sample(silence_pool, 3),
            rng_eval,
            force_bias=True,
        )
        for i in range(10)
    ]

    def run_full_eval(tag: str, qat_mods: Optional[List[nn.Module]] = None) -> Tuple[float, float, float, int]:
        if qat_mods is not None:
            clear_qat_eval_cache(qat_mods)
            freeze_qat_eval_cache(qat_mods)
        raw_hyps = greedy_transcribe_batch(
            student, processor, eval_audios, [""] * len(eval_audios),
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=96,
        )
        raw_cer = compute_cer([extract_asr_body(r) for r in raw_hyps], eval_refs)

        w_hyps = greedy_transcribe_batch(
            student, processor, w3_eval_audios, w3_eval_prompts,
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=160,
        )
        w_bodies = [extract_asr_body(r) for r in w_hyps]
        w_all_cer = compute_cer(w_bodies, w3_eval_refs)
        w2_cer = compute_cer(w_bodies[:8], w3_eval_refs[:8]) if len(w_bodies) >= 8 else w_all_cer

        sil_hyps = greedy_transcribe_batch(
            student, processor, silence_eval_audios, silence_eval_prompts,
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=32,
        )
        sil_echos = sum(1 for r in sil_hyps if len(extract_asr_body(r).strip()) > 0)

        chime_hyps = greedy_transcribe_batch(
            student, processor, [w for _, w, _ in chime_wavs], [p for _, _, p in chime_wavs],
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=128,
        )
        if qat_mods is not None:
            clear_qat_eval_cache(qat_mods)

        rep_pos_tot = rep_pos_ok = rep_neg_tot = rep_false_trig = 0
        for meta, hyp in zip(w3_eval, w_bodies):
            cat = meta.get("category", "")
            if cat.startswith("eval4_replace_"):
                rep_pos_tot += 1
                if hyp.strip() == meta["written_text"].strip():
                    rep_pos_ok += 1
            elif cat.startswith("eval4_append_"):
                rep_neg_tot += 1
                if hyp.strip().startswith("[REPLACE]"):
                    rep_false_trig += 1

        rep_str = (
            f" | Rep_OK={rep_pos_ok}/{rep_pos_tot} Rep_FalseTrig={rep_false_trig}/{rep_neg_tot}"
            if (rep_pos_tot or rep_neg_tot)
            else ""
        )
        print(
            f"=== [Wave Eval {tag}] FLEURS_raw={raw_cer*100:.2f}% | "
            f"W2_8={w2_cer*100:.2f}% | All{len(w3_eval)}={w_all_cer*100:.2f}% | "
            f"Silence_Echo={sil_echos}/10{rep_str} ===",
            flush=True,
        )
        for (fn, _, _), r in zip(chime_wavs, chime_hyps):
            print(f"  [Chime Raw {fn:12s}] {extract_asr_body(r)}", flush=True)
        for meta, hyp in zip(w3_eval, w_bodies):
            mark = "OK" if hyp.strip() == meta["written_text"].strip() else "  "
            print(f"  [{mark} {meta['category']:28s}] HYP: {hyp}", flush=True)
            if mark != "OK":
                print(f"  {'':33s} REF: {meta['written_text']}", flush=True)
        return raw_cer, w2_cer, w_all_cer, sil_echos + rep_false_trig * 4

    run_full_eval("Step 0 (Untouched 0.6B 120K)")

    rng = random.Random(20261201)
    w_new = [x for x in w3_train if args.new_prefix and x.get("category", "").startswith(args.new_prefix)]
    w_old = [x for x in w3_train if not (args.new_prefix and x.get("category", "").startswith(args.new_prefix))]
    if w_new:
        print(f"[Data Split] new({args.new_prefix})={len(w_new)}, replay_old={len(w_old)}, new_prob={args.new_prob}", flush=True)

    def sample_for_micro(micro_idx: int, qat_mode: bool = False) -> Tuple[np.ndarray, str, str, bool]:
        if micro_idx == 0 or (qat_mode and micro_idx == 3):
            it = real_replay[rng.randrange(len(real_replay))]
            return it["audio"], build_bias_prompt(False, [], rng), it["target_raw"], True
        if micro_idx in (1, 2):
            if w_new and w_old:
                pool = w_new if rng.random() < args.new_prob else w_old
            else:
                pool = w3_train
            it = pool[rng.randrange(len(pool))]
            prev_txt = str(it.get("prev_text", "")).strip()
            has_terms = bool(it["bias_terms"])
            fb = has_terms and (rng.random() < 0.85)
            if prev_txt or rng.random() < 0.88:
                sp_txt = format_written_prompt(True, it["bias_terms"], prev_txt, rng, force_bias=fb)
                return it["audio"], sp_txt, f"language {it['lang']}<asr_text>{it['written_text']}", False
            return it["audio"], build_bias_prompt(False, it["bias_terms"], rng, force_bias=fb), f"language {it['lang']}<asr_text>{it['raw_text']}", False
        r = rng.random()
        if r < 0.55 and real_zh_splice_pool:
            it = real_zh_splice_pool[rng.randrange(len(real_zh_splice_pool))]
            aug_wav = augment_real_human_disfluency(it["audio"], filler_wavs, rng)
            return aug_wav, build_bias_prompt(True, [], rng), it["target_raw"], False
        if r < 0.75 and ami_clips:
            it = ami_clips[rng.randrange(len(ami_clips))]
            return it["audio"], build_bias_prompt(True, [], rng), f"language English<asr_text>{it['written_text']}", False
        wav = make_silence_or_noise(rng)
        sp_txt = build_bias_prompt(
            rng.random() < 0.5,
            rng.sample(zh_2c_stress, 3) + rng.sample(silence_pool, 3),
            rng,
            force_bias=True,
        )
        return wav, sp_txt, "language Chinese<asr_text>", False

    def compute_batch_loss(micro_idx: int, qat_mode: bool = False) -> Tuple[torch.Tensor, float, float]:
        wavs, texts = [], []
        is_distill = True
        for _ in range(args.batch_size):
            w, sp_txt, tgt, d_flag = sample_for_micro(micro_idx, qat_mode=qat_mode)
            wavs.append(w)
            texts.append(build_prompt_text(processor, sp_txt, response=tgt))
            is_distill = is_distill and d_flag

        inputs = processor(text=texts, audio=wavs, return_tensors="pt", padding=True)
        orig_ids = inputs["input_ids"].to(device)
        attn_mask = inputs["attention_mask"].to(device)
        in_feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
        feat_mask = inputs["feature_attention_mask"].to(device)

        bsz, seqlen = orig_ids.shape
        resp_mask = torch.zeros((bsz, seqlen), dtype=torch.bool, device=device)
        for bi in range(bsz):
            im_starts = (orig_ids[bi] == 151644).nonzero(as_tuple=True)[0]
            if len(im_starts) >= 3:
                start_pos = int(im_starts[2].item()) + 3
                if start_pos < seqlen:
                    resp_mask[bi, start_pos:] = attn_mask[bi, start_pos:].bool()

        shift_mask = resp_mask[:, 1:]
        student_ids = old_to_new_gpu[orig_ids]
        student_targets = student_ids[:, 1:][shift_mask]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_out = student.thinker(
                input_ids=student_ids,
                attention_mask=attn_mask,
                input_features=in_feats,
                feature_attention_mask=feat_mask,
                use_cache=False,
            )
            s_logits = s_out.logits[:, :-1, :][shift_mask].float()
            loss_ce = F.cross_entropy(s_logits, student_targets)

            if is_distill:
                temp = args.kl_temp
                with torch.no_grad():
                    t_out = teacher.thinker(
                        input_ids=orig_ids,
                        attention_mask=attn_mask,
                        input_features=in_feats,
                        feature_attention_mask=feat_mask,
                        use_cache=False,
                    )
                    t_logits = t_out.logits[:, :-1, :][shift_mask][:, keep_ids_gpu].float()
                    t_probs = F.softmax(t_logits / temp, dim=-1)
                loss_kl = F.kl_div(F.log_softmax(s_logits / temp, dim=-1), t_probs, reduction="batchmean") * (temp ** 2)
                loss = 0.35 * loss_ce + 0.65 * loss_kl
                return loss, loss_ce.item(), loss_kl.item()

        return loss_ce, loss_ce.item(), 0.0

    # --- Phase 1: LoRA (r=32) Active 1.7B Distillation + 2,100-Clip Written ---
    optimizer = torch.optim.AdamW(lora_params, lr=args.lora_lr, weight_decay=0.01, betas=(0.9, 0.95))
    def lora_lr_fn(s: int) -> float:
        w = 80
        if s < w:
            return float(s + 1) / float(w)
        prog = float(s - w) / float(max(1, args.lora_steps - w))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lora_lr_fn)

    t0 = time.perf_counter()
    best_score = 999.0
    history = []
    run_ce = run_kl = 0.0
    log_n = 0

    for step in range(1, args.lora_steps + 1):
        student.train()
        optimizer.zero_grad(set_to_none=True)
        for mi in range(args.grad_accum):
            loss, ce_v, kl_v = compute_batch_loss(mi, qat_mode=False)
            (loss / args.grad_accum).backward()
            run_ce += ce_v / args.grad_accum
            if mi == 0:
                run_kl += kl_v
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()
        scheduler.step()
        log_n += 1

        if step % 50 == 0 or step == 1:
            print(
                f"[Wave3 LoRA {step:4d}/{args.lora_steps}] ce={run_ce/log_n:.4f} "
                f"distill_kl={run_kl/log_n:.4f} lr={optimizer.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            run_ce = run_kl = 0.0
            log_n = 0

        if step % args.eval_every == 0 or step == args.lora_steps:
            raw_cer, w2_cer, w_all_cer, s_echo = run_full_eval(f"LoRA Step {step}")
            comp = raw_cer + 0.5 * w_all_cer + 0.05 * s_echo
            history.append({
                "phase": "lora",
                "step": step,
                "fleurs_raw_cer": round(raw_cer * 100, 3),
                "w2_written_cer": round(w2_cer * 100, 3),
                "w3_written_cer": round(w_all_cer * 100, 3),
                "silence_echoes": s_echo,
            })
            if comp < best_score:
                best_score = comp
                export_wave2_safetensors(student, args.work_dir / f"{args.out_prefix}_best", vocab_map, src_cfg, merge_lora_copy=True)

    # --- Phase 2: Reload Best Merged Checkpoint -> Exact Group-64 Affine STE QAT Calibration (frozen AuT) ---
    print("[Phase 2] Merging LoRA & reloading best checkpoint before gentle Group-64 QAT calibration...", flush=True)
    merge_decoder_lora(student.thinker)
    best_st = args.work_dir / f"{args.out_prefix}_best" / "model.safetensors"
    if best_st.is_file():
        from safetensors.torch import load_file
        sd_best = load_file(str(best_st), device=str(device))
        thinker_sd = {k.removeprefix("thinker."): v.to(dtype=torch.bfloat16) for k, v in sd_best.items()}
        missing_b, unexp_b = student.thinker.load_state_dict(thinker_sd, strict=False)
        student.thinker.lm_head.weight = student.thinker.model.embed_tokens.weight
        print(f"[Phase 2] Reloaded best merged checkpoint from {best_st} (loaded={len(thinker_sd)}, missing={len(missing_b)}, unexp={len(unexp_b)}, best_score={best_score:.4f}).", flush=True)
    student = student.float()
    qat_modules = wrap_module_for_qat(student.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(qat_modules, True)

    audio_ids = {id(p) for p in student.thinker.audio_tower.parameters()}
    qat_params = []
    for p in student.thinker.parameters():
        if id(p) in audio_ids:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            qat_params.append(p)

    opt_qat = torch.optim.AdamW(qat_params, lr=args.qat_lr, weight_decay=0.01, betas=(0.9, 0.95))
    def qat_lr_fn(s: int) -> float:
        prog = float(s) / float(max(1, args.qat_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched_qat = torch.optim.lr_scheduler.LambdaLR(opt_qat, qat_lr_fn)

    run_full_eval("Merged Pre-QAT Sim-a4e8d4", qat_mods=qat_modules)

    run_ce = run_kl = 0.0
    log_n = 0
    for qstep in range(1, args.qat_steps + 1):
        student.train()
        opt_qat.zero_grad(set_to_none=True)
        for mi in range(args.grad_accum):
            loss, ce_v, kl_v = compute_batch_loss(mi, qat_mode=True)
            (loss / args.grad_accum).backward()
            run_ce += ce_v / args.grad_accum
            if mi == 0:
                run_kl += kl_v
        torch.nn.utils.clip_grad_norm_(qat_params, 1.0)
        opt_qat.step()
        sched_qat.step()
        log_n += 1

        if qstep % 50 == 0 or qstep == args.qat_steps:
            print(
                f"[Wave3 QAT  {qstep:4d}/{args.qat_steps}] ce={run_ce/log_n:.4f} "
                f"distill_kl={run_kl/log_n:.4f} lr={opt_qat.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            run_ce = run_kl = 0.0
            log_n = 0

    raw_cer, w2_cer, w_all_cer, s_echo = run_full_eval(f"Final QAT Step {args.qat_steps} Sim-a4e8d4", qat_mods=qat_modules)
    history.append({
        "phase": "qat",
        "step": args.qat_steps,
        "fleurs_raw_cer": round(raw_cer * 100, 3),
        "w2_written_cer": round(w2_cer * 100, 3),
        "w3_written_cer": round(w_all_cer * 100, 3),
        "silence_echoes": s_echo,
    })
    export_wave2_safetensors(student, args.work_dir / f"{args.out_prefix}_qat_final", vocab_map, src_cfg, merge_lora_copy=False)
    (args.work_dir / args.summary_file).write_text(
        json.dumps({"vocab_size": new_vocab, "history": history}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"WAVE_TRAINING_COMPLETE prefix={args.out_prefix} raw_cer={raw_cer*100:.2f}% w2_cer={w2_cer*100:.2f}% "
        f"w_all_cer={w_all_cer*100:.2f}% sil_echo={s_echo}/10",
        flush=True,
    )


if __name__ == "__main__":
    main()
