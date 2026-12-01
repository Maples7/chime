#!/usr/bin/env python3
"""
Chime Wave 5 Trainer: Same-Model Two-Pass Self-Deliver (`Pass 1 Audio + Pass 2 Text-Only Deliver`) + QAT.

Warm-starts from Wave 4 best (`FLEURS_raw=4.04%`, `Silence_Echo=0/10`) and trains the resident
28-layer `Qwen3-ASR-0.6B` decoder to execute BOTH:
  - Pass 1 (Audio -> Draft): anchored by active 1.7B->0.6B logit distillation + Wave 4 audio/anti-echo
  - Pass 2 (`mode: deliver`, Text -> `[APPEND]` / `[REWRITE]` / `[NOOP]`): pure text-to-text over
    19,000 real-sentence-backed examples (skipping `audio_tower`, 0 MB extra RAM/disk, ~60ms on MLX!)
Followed by exact MLX-matching Group-64 Affine STE QAT (`a4e8d4`) jointly calibrating Pass 1 & Pass 2.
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
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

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
    build_bias_prompt,
    export_wave2_safetensors,
    make_silence_or_noise,
    merge_decoder_lora,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def build_deliver_prompt_text(
    prev: str, terms: List[str], draft: str, response: Optional[str] = None
) -> str:
    """Exact Qwen3 ChatML format mirrored token-for-token in Rust `Qwen3AsrEngine::deliver_text`."""
    sys_lines = ["mode: deliver"]
    if terms:
        sys_lines.append("terms: " + ", ".join(terms))
    if prev.strip():
        sys_lines.append("prev: " + prev.strip())
    sys_txt = "\n".join(sys_lines)
    base = (
        f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
        f"<|im_start|>user\n{draft.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if response is not None:
        return base + response + "<|im_end|>"
    return base


def extract_deliver_action(s: str) -> str:
    t = s.strip()
    for tag in ("[APPEND]", "[REWRITE]", "[NOOP]"):
        if t.startswith(tag):
            return tag
    return "OTHER"


@torch.no_grad()
def greedy_deliver_batch(
    student: Qwen3ASRForConditionalGeneration,
    tokenizer,
    prompts: List[str],
    old_to_new_gpu: torch.Tensor,
    keep_ids: List[int],
    eos_ids: List[int],
    max_new_tokens: int = 160,
    batch_size: int = 16,
) -> List[str]:
    """Text-only batched greedy decode using the resident 28L Qwen3 decoder (skips audio_tower)."""
    student.eval()
    device = next(student.parameters()).device
    eos_set = set(eos_ids)
    results: List[str] = []
    # Tokenizer pad id remapped to student vocab
    orig_pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643
    pad_new = int(old_to_new_gpu[orig_pad].item())

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc_list = [tokenizer.encode(p, add_special_tokens=False) for p in chunk]
        max_len = max(len(x) for x in enc_list)
        bsz = len(chunk)
        # Left-pad for clean causal generation
        input_ids = torch.full((bsz, max_len), pad_new, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for bi, ids in enumerate(enc_list):
            t = torch.tensor(ids, dtype=torch.long, device=device)
            remapped = old_to_new_gpu[t]
            input_ids[bi, max_len - len(ids) :] = remapped
            attn_mask[bi, max_len - len(ids) :] = 1

        gen_tokens: List[List[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        past_key_values = None
        cur_ids = input_ids
        cur_mask = attn_mask

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _step in range(max_new_tokens):
                out = student.thinker.model(
                    input_ids=cur_ids,
                    attention_mask=cur_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = out.past_key_values
                last_h = out.last_hidden_state[:, -1, :]
                logits = student.thinker.lm_head(last_h)
                next_tok = torch.argmax(logits, dim=-1)

                all_done = True
                for bi in range(bsz):
                    if not finished[bi]:
                        tid = int(next_tok[bi].item())
                        if tid in eos_set:
                            finished[bi] = True
                        else:
                            gen_tokens[bi].append(tid)
                            all_done = False
                if all_done:
                    break
                cur_ids = next_tok.unsqueeze(1)
                cur_mask = torch.cat(
                    [cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=1
                )

        for toks in gen_tokens:
            orig_toks = [keep_ids[t] for t in toks if 0 <= t < len(keep_ids)]
            results.append(tokenizer.decode(orig_toks, skip_special_tokens=True).strip())
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Chime Wave 5: Same-Model Two-Pass Self-Deliver + QAT")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/chime_asr"))
    parser.add_argument("--deliver-data", type=Path, default=Path("/content/chime_asr/wave5_deliver_data"))
    parser.add_argument("--wave4-data", type=Path, default=Path("/content/chime_asr/wave4_data"))
    parser.add_argument("--vocab-map", type=Path, default=Path("/content/chime_asr/vocab_map.json"))
    parser.add_argument("--init-safetensors", type=Path, default=Path("/content/chime_asr/out_wave4_best/model.safetensors"))
    parser.add_argument("--out-prefix", type=str, default="out_wave5")
    parser.add_argument("--summary-file", type=str, default="wave5_eval_summary.json")
    parser.add_argument("--lora-steps", type=int, default=1200)
    parser.add_argument("--qat-steps", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-lr", type=float, default=1.2e-4)
    parser.add_argument("--qat-lr", type=float, default=2.5e-6)
    parser.add_argument("--kl-temp", type=float, default=2.0)
    parser.add_argument("--audio-batch-size", type=int, default=4)
    parser.add_argument("--text-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--action-prefix-weight", type=float, default=1.0)
    parser.add_argument("--soup-top-k", type=int, default=1)
    parser.add_argument("--soup-paths", type=str, default="")
    parser.add_argument("--force-soup", action="store_true")
    parser.add_argument("--extra-audio-manifest", type=Path, default=None)
    parser.add_argument("--extra-deliver-jsonl", type=Path, default=None)
    parser.add_argument("--extra-deliver-repeat", type=int, default=1)
    parser.add_argument("--unfreeze-audio-qat", action="store_true")
    parser.add_argument("--audio-qat-lr-scale", type=float, default=0.3)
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
    src_cfg["supports_written_style"] = True
    src_cfg["supports_deliver_mode"] = True
    processor = Qwen3ASRProcessor.from_pretrained(str(p06))
    tokenizer = processor.tokenizer

    print("[Wave5 Init] Loading frozen 1.7B teacher + 0.6B student...", flush=True)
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

    if args.init_safetensors is not None and str(args.init_safetensors).lower() != "none" and args.init_safetensors.is_file():
        sd = load_file(str(args.init_safetensors), device=str(device))
        thinker_sd = {k.removeprefix("thinker."): v.to(dtype=torch.bfloat16) for k, v in sd.items()}
        missing, unexpected = student.thinker.load_state_dict(thinker_sd, strict=False)
        student.thinker.lm_head.weight = student.thinker.model.embed_tokens.weight
        assert len(unexpected) == 0 and len(missing) <= 1, f"Warm-start mismatch: missing={missing}, unexp={unexpected}"
        print(f"[Wave5 Init] Warm-started cleanly from {args.init_safetensors} (loaded={len(thinker_sd)}).", flush=True)
    else:
        print("[Wave5 Init] Starting clean single-run directly from untouched Qwen3-ASR-0.6B (120K vocab).", flush=True)

    for p in student.parameters():
        p.requires_grad_(False)
    lora_params = attach_decoder_lora(student.thinker, r=args.lora_r, alpha=float(args.lora_r * 2))
    print(
        f"[Wave5 Init] Attached {len(lora_params)//2} LoRA (r={args.lora_r}) adapters "
        f"({sum(p.numel() for p in lora_params)/1e6:.2f}M trainable params)",
        flush=True,
    )

    # Load Wave 5 pure-text deliver datasets
    deliver_train = [
        json.loads(ln)
        for ln in (args.deliver_data / "train_deliver.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if args.extra_deliver_jsonl is not None and args.extra_deliver_jsonl.is_file():
        extra_deliv = [
            json.loads(ln)
            for ln in args.extra_deliver_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        rep = max(1, int(args.extra_deliver_repeat))
        deliver_train.extend(extra_deliv * rep)
        print(
            f"[Wave5 Data] Mixed {len(extra_deliv)} x {rep} = {len(extra_deliv) * rep} extra deliver rows from {args.extra_deliver_jsonl}",
            flush=True,
        )
    deliver_eval = [
        json.loads(ln)
        for ln in (args.deliver_data / "eval_deliver.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Filter any rare out-of-120K tokens cleanly
    deliver_train = [
        r for r in deliver_train
        if all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tokenizer.encode(r["target"], add_special_tokens=False))
    ]
    print(f"[Wave5 Data] Deliver text train={len(deliver_train)}, eval={len(deliver_eval)}", flush=True)

    # Load real human audio replay + FLEURS eval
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

    real_replay = []
    for it in base_train:
        tids = tokenizer.encode(it["target_raw"], add_special_tokens=False)
        if tids and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids):
            real_replay.append(it)

    # Load subset of Wave 4 audio rows for Pass 1 biasing & written replay (skip prev_text rows)
    w4_audio_replay: List[Dict[str, Any]] = []
    w4_manifest = args.wave4_data / "train_manifest.jsonl"
    if w4_manifest.is_file():
        raw_rows = [json.loads(ln) for ln in w4_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng_sub = random.Random(77)
        cand_rows = [r for r in raw_rows if not str(r.get("prev_text", "")).strip() and Path(r["wav"]).is_file()]
        rng_sub.shuffle(cand_rows)
        for r in cand_rows[:1800]:
            w, sr = sf.read(r["wav"], dtype="float32")
            r["audio"] = resample_to_16k(w, sr)
            w4_audio_replay.append(r)
    if args.extra_audio_manifest is not None and args.extra_audio_manifest.is_file():
        extra_rows = [
            json.loads(ln)
            for ln in args.extra_audio_manifest.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        loaded_extra = 0
        for r in extra_rows:
            wp = Path(r.get("audio_path") or r.get("wav") or "")
            if not wp.is_file():
                continue
            w, sr = sf.read(str(wp), dtype="float32")
            audio_16k = resample_to_16k(w, sr)
            raw_txt = str(r["raw_text"]).strip()
            lang = str(r.get("lang", "Chinese"))
            tgt_raw = f"language {lang}<asr_text>{raw_txt}"
            tids = tokenizer.encode(tgt_raw, add_special_tokens=False)
            if not tids or not all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids):
                continue
            item = {
                "audio": audio_16k,
                "raw_text": raw_txt,
                "target_raw": tgt_raw,
                "lang": lang,
                "bias_terms": list(r.get("bias_terms", [])),
            }
            w4_audio_replay.append(item)
            # Also mix into real_replay (1.7B acoustic distillation) unless the clip explicitly
            # opts out of teacher KL (e.g. Verbatim Code-Switch clips where the 1.7B teacher
            # itself collapses spoken English `training` into Chinese `训练`).
            if not r.get("no_teacher_kl", False):
                real_replay.append(item)
            loaded_extra += 1
        print(f"[Wave5 Data] Loaded extra bilingual audio clips: {loaded_extra}", flush=True)
    print(f"[Wave5 Data] Real audio replay={len(real_replay)}, W4+extra audio replay={len(w4_audio_replay)}", flush=True)

    eval_audios = [x["audio"] for x in eval_items]
    eval_refs = [x["raw_text"] for x in eval_items]
    deliver_eval_prompts = [
        build_deliver_prompt_text(x["prev"], x.get("terms", []), x["draft"], response=None)
        for x in deliver_eval
    ]
    deliver_eval_refs = [x["target"] for x in deliver_eval]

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

    def run_full_eval(tag: str, qat_mods: Optional[List[nn.Module]] = None) -> Tuple[float, float, int, int, int]:
        if qat_mods is not None:
            clear_qat_eval_cache(qat_mods)
            freeze_qat_eval_cache(qat_mods)

        raw_hyps = greedy_transcribe_batch(
            student, processor, eval_audios, [""] * len(eval_audios),
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=96,
        )
        raw_cer = compute_cer([extract_asr_body(r) for r in raw_hyps], eval_refs)

        sil_hyps = greedy_transcribe_batch(
            student, processor, silence_eval_audios, silence_eval_prompts,
            id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=32,
        )
        sil_echos = sum(1 for r in sil_hyps if len(extract_asr_body(r).strip()) > 0)

        deliv_hyps = greedy_deliver_batch(
            student, tokenizer, deliver_eval_prompts, old_to_new_gpu, keep_ids, student_eos, max_new_tokens=160
        )
        if qat_mods is not None:
            clear_qat_eval_cache(qat_mods)

        deliv_cer = compute_cer(deliv_hyps, deliver_eval_refs)
        act_ok = sum(
            1 for h, r in zip(deliv_hyps, deliver_eval_refs)
            if extract_deliver_action(h) == extract_deliver_action(r)
        )
        neg_tot = sum(1 for m in deliver_eval if "_neg_" in m["category"] or m["category"].endswith("_neg"))
        false_rew = sum(
            1 for m, h in zip(deliver_eval, deliv_hyps)
            if ("_neg_" in m["category"] or m["category"].endswith("_neg")) and extract_deliver_action(h) == "[REWRITE]"
        )

        print(
            f"=== [Wave5 Eval {tag}] FLEURS_raw={raw_cer*100:.2f}% | SilEcho={sil_echos}/10 | "
            f"Deliv_CER={deliv_cer*100:.2f}% | Act_Acc={act_ok}/{len(deliver_eval)} | FalseRew={false_rew}/{neg_tot} ===",
            flush=True,
        )
        for m, h in zip(deliver_eval, deliv_hyps):
            mark = "OK" if h.strip() == m["target"].strip() else "  "
            print(f"  [{mark} {m['category']:30s}] HYP: {h}", flush=True)
            if mark != "OK":
                print(f"  {'':35s} REF: {m['target']}", flush=True)
        return raw_cer, deliv_cer, sil_echos, act_ok, false_rew

    if args.lora_steps > 0:
        run_full_eval("Step 0 (Base/Warm-Start)")

    rng = random.Random(20261205)
    orig_pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643

    def compute_audio_distill_loss() -> Tuple[torch.Tensor, float, float]:
        wavs, texts = [], []
        for _ in range(args.audio_batch_size):
            it = real_replay[rng.randrange(len(real_replay))]
            wavs.append(it["audio"])
            texts.append(build_prompt_text(processor, build_bias_prompt(False, [], rng), response=it["target_raw"]))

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
        temp = args.kl_temp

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

    def compute_audio_replay_loss() -> Tuple[torch.Tensor, float, float]:
        wavs, texts = [], []
        for _ in range(args.audio_batch_size):
            if rng.random() < 0.75 and w4_audio_replay:
                it = w4_audio_replay[rng.randrange(len(w4_audio_replay))]
                has_t = bool(it.get("bias_terms"))
                sp_txt = build_bias_prompt(False, it.get("bias_terms", []), rng, force_bias=has_t and rng.random() < 0.85)
                tgt = f"language {it['lang']}<asr_text>{it['raw_text']}"
                wavs.append(it["audio"])
                texts.append(build_prompt_text(processor, sp_txt, response=tgt))
            else:
                wav = make_silence_or_noise(rng)
                sp_txt = build_bias_prompt(
                    rng.random() < 0.5,
                    rng.sample(zh_2c_stress, 3) + rng.sample(silence_pool, 3),
                    rng,
                    force_bias=True,
                )
                wavs.append(wav)
                texts.append(build_prompt_text(processor, sp_txt, response="language Chinese<asr_text>"))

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
            return loss_ce, loss_ce.item(), 0.0

    def compute_deliver_text_loss() -> Tuple[torch.Tensor, float, float]:
        full_seqs: List[List[int]] = []
        resp_starts: List[int] = []
        for _ in range(args.text_batch_size):
            r = deliver_train[rng.randrange(len(deliver_train))]
            prompt_only = build_deliver_prompt_text(r["prev"], r.get("terms", []), r["draft"], response=None)
            full_text = build_deliver_prompt_text(r["prev"], r.get("terms", []), r["draft"], response=r["target"])
            p_ids = tokenizer.encode(prompt_only, add_special_tokens=False)
            f_ids = tokenizer.encode(full_text, add_special_tokens=False)
            if len(f_ids) <= len(p_ids) or len(f_ids) > 512:
                continue
            full_seqs.append(f_ids)
            resp_starts.append(len(p_ids))

        bsz = len(full_seqs)
        max_len = max(len(x) for x in full_seqs)
        orig_ids = torch.full((bsz, max_len), orig_pad, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        resp_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
        tok_weights = torch.ones((bsz, max_len), dtype=torch.float32, device=device)
        ap_w = float(args.action_prefix_weight)
        for bi, (seq, rs) in enumerate(zip(full_seqs, resp_starts)):
            orig_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[bi, : len(seq)] = 1
            resp_mask[bi, rs : len(seq)] = True
            if ap_w != 1.0:
                tok_weights[bi, rs : min(rs + 3, len(seq))] = ap_w

        shift_mask = resp_mask[:, 1:]
        shift_weights = tok_weights[:, 1:][shift_mask]
        student_ids = old_to_new_gpu[orig_ids]
        student_targets = student_ids[:, 1:][shift_mask]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = student.thinker.model(
                input_ids=student_ids,
                attention_mask=attn_mask,
                use_cache=False,
            )
            logits = student.thinker.lm_head(out.last_hidden_state)[:, :-1, :][shift_mask].float()
            per_tok = F.cross_entropy(logits, student_targets, reduction="none")
            loss_ce = (per_tok * shift_weights).sum() / shift_weights.sum().clamp_min(1.0)
            return loss_ce, loss_ce.item(), 0.0

    def step_loss(mi: int, qat_mode: bool = False) -> Tuple[torch.Tensor, float, float]:
        if mi == 0:
            return compute_audio_distill_loss()
        if mi in (1, 2):
            return compute_deliver_text_loss()
        if qat_mode:
            # Keep 35% audio replay + silence anti-echo during QAT so SilEcho stays 0/10 while
            # 65% active 1.7B distillation pulls quantized FLEURS_raw <= 4.0%!
            if rng.random() < 0.65:
                return compute_audio_distill_loss()
            return compute_audio_replay_loss()
        return compute_audio_replay_loss()

    # --- Phase 1: Joint LoRA (Pass 1 Audio Anchor + Pass 2 Deliver Mastery) ---
    optimizer = torch.optim.AdamW(lora_params, lr=args.lora_lr, weight_decay=0.01, betas=(0.9, 0.95))
    def lora_lr_fn(s: int) -> float:
        w = 60
        if s < w:
            return float(s + 1) / float(w)
        prog = float(s - w) / float(max(1, args.lora_steps - w))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lora_lr_fn)

    t0 = time.perf_counter()
    best_score = 999.0
    soup_candidates: List[Tuple[float, int, Path]] = []
    history = []
    run_aud = run_del = run_kl = 0.0
    log_n = 0

    for step in range(1, args.lora_steps + 1):
        student.train()
        optimizer.zero_grad(set_to_none=True)
        for mi in range(args.grad_accum):
            loss, ce_v, kl_v = step_loss(mi, qat_mode=False)
            (loss / args.grad_accum).backward()
            if mi in (1, 2):
                run_del += ce_v / 2.0
            else:
                run_aud += ce_v / 2.0
            if mi == 0:
                run_kl += kl_v
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()
        scheduler.step()
        log_n += 1

        if step % 50 == 0 or step == 1:
            print(
                f"[Wave5 LoRA {step:4d}/{args.lora_steps}] aud_ce={run_aud/log_n:.4f} "
                f"deliv_ce={run_del/log_n:.4f} kl={run_kl/log_n:.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            run_aud = run_del = run_kl = 0.0
            log_n = 0

        if step % args.eval_every == 0 or step == args.lora_steps:
            raw_cer, deliv_cer, sil_e, act_ok, false_r = run_full_eval(f"LoRA Step {step}")
            comp = raw_cer + 0.6 * deliv_cer + 0.05 * sil_e + 0.15 * false_r
            history.append({
                "phase": "lora",
                "step": step,
                "fleurs_raw_cer": round(raw_cer * 100, 3),
                "deliver_cer": round(deliv_cer * 100, 3),
                "silence_echoes": sil_e,
                "action_acc": f"{act_ok}/{len(deliver_eval)}",
                "false_rewrites": false_r,
            })
            if args.soup_top_k > 1 and sil_e == 0:
                cand_dir = args.work_dir / f"{args.out_prefix}_cand_s{step}"
                export_wave2_safetensors(student, cand_dir, vocab_map, src_cfg, merge_lora_copy=True)
                soup_candidates.append((comp, step, cand_dir / "model.safetensors"))
            if comp < best_score:
                best_score = comp
                export_wave2_safetensors(
                    student, args.work_dir / f"{args.out_prefix}_best", vocab_map, src_cfg, merge_lora_copy=True
                )

    # --- Phase 2: Reload Best Merged Checkpoint (or Same-Basin SOUP-K) -> Joint Group-64 STE QAT ---
    print("[Wave5 Phase 2] Merging LoRA & preparing best checkpoint for joint Group-64 QAT...", flush=True)
    merge_decoder_lora(student.thinker)
    best_st = args.work_dir / f"{args.out_prefix}_best" / "model.safetensors"
    if not best_st.is_file() and args.init_safetensors is not None and args.init_safetensors.is_file():
        best_st = args.init_safetensors

    def load_unwrapped_fp32(st_dict: Dict[str, torch.Tensor]) -> None:
        thinker_sd = {k.removeprefix("thinker."): v.to(device=device, dtype=torch.float32) for k, v in st_dict.items()}
        student.thinker.load_state_dict(thinker_sd, strict=False)
        student.thinker.lm_head.weight = student.thinker.model.embed_tokens.weight

    def copy_into_qat_wrapped(st_dict: Dict[str, torch.Tensor]) -> None:
        # Copy directly into underlying `.weight.data` so QAT wrappers stay intact!
        named_params = dict(student.thinker.named_parameters())
        with torch.no_grad():
            for raw_k, val in st_dict.items():
                k = raw_k.removeprefix("thinker.")
                if k in named_params:
                    named_params[k].data.copy_(val.to(device=device, dtype=named_params[k].dtype))
                else:
                    # Wrapped QatLinear/QatEmbedding stores original weight under `...inner.weight`
                    parts = k.rsplit(".", 1)
                    if len(parts) == 2:
                        alt = f"{parts[0]}.inner.{parts[1]}"
                        if alt in named_params:
                            named_params[alt].data.copy_(val.to(device=device, dtype=named_params[alt].dtype))

    student = student.float()
    best_sd_cpu = load_file(str(best_st), device="cpu")
    load_unwrapped_fp32(best_sd_cpu)
    print(f"[Wave5 Phase 2] Reloaded best checkpoint from {best_st} (best_score={best_score:.4f}).", flush=True)

    qat_modules = wrap_module_for_qat(student.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(qat_modules, True)

    b1_raw, b1_del, b1_sil, b1_act, b1_fr = run_full_eval("Merged Best-1 Pre-QAT Sim-a4e8d4", qat_mods=qat_modules)
    b1_comp = b1_raw + 0.6 * b1_del + 0.05 * b1_sil + 0.15 * b1_fr
    history.append({
        "phase": "pre_qat_best1",
        "step": 0,
        "fleurs_raw_cer": round(b1_raw * 100, 3),
        "deliver_cer": round(b1_del * 100, 3),
        "silence_echoes": b1_sil,
        "action_acc": f"{b1_act}/{len(deliver_eval)}",
        "false_rewrites": b1_fr,
    })

    # Optional Same-Basin Multimodal SOUP-K ablation before QAT!
    explicit_soup = [Path(p.strip()) for p in args.soup_paths.split(",") if p.strip() and Path(p.strip()).is_file()]
    if explicit_soup:
        chosen_paths = explicit_soup
        chosen_label = f"SOUP-{len(chosen_paths)} (explicit)"
    elif args.soup_top_k > 1 and len(soup_candidates) >= 2:
        soup_candidates.sort(key=lambda x: x[0])
        chosen = soup_candidates[: args.soup_top_k]
        chosen_paths = [c[2] for c in chosen]
        chosen_label = f"SOUP-{len(chosen)} steps {[c[1] for c in chosen]}"
    else:
        chosen_paths = []
        chosen_label = ""

    if len(chosen_paths) >= 2:
        print(f"[Wave5 Phase 2] Testing Same-Basin {chosen_label}...", flush=True)
        sds = [load_file(str(p), device="cpu") for p in chosen_paths]
        soup_sd_cpu = {}
        for k in sds[0].keys():
            acc = sds[0][k].float()
            for other in sds[1:]:
                acc = acc + other[k].float()
            soup_sd_cpu[k] = acc / float(len(sds))
        copy_into_qat_wrapped(soup_sd_cpu)
        sp_raw, sp_del, sp_sil, sp_act, sp_fr = run_full_eval(
            f"Same-Basin {chosen_label} Pre-QAT Sim-a4e8d4", qat_mods=qat_modules
        )
        sp_comp = sp_raw + 0.6 * sp_del + 0.05 * sp_sil + 0.15 * sp_fr
        history.append({
            "phase": f"pre_qat_soup{len(chosen_paths)}",
            "step": 0,
            "fleurs_raw_cer": round(sp_raw * 100, 3),
            "deliver_cer": round(sp_del * 100, 3),
            "silence_echoes": sp_sil,
            "action_acc": f"{sp_act}/{len(deliver_eval)}",
            "false_rewrites": sp_fr,
        })
        if args.force_soup or sp_comp <= b1_comp:
            print(f"[Wave5 Phase 2] {chosen_label} SELECTED ({sp_comp:.4f} vs {b1_comp:.4f}, force={args.force_soup})! Proceeding to QAT with SOUP weights.", flush=True)
        else:
            print(f"[Wave5 Phase 2] Best-1 WINS ({b1_comp:.4f} < {sp_comp:.4f}); restoring Best-1 weights for QAT.", flush=True)
            copy_into_qat_wrapped(best_sd_cpu)

    audio_ids = {id(p) for p in student.thinker.audio_tower.parameters()}
    audio_qat_params = []
    dec_qat_params = []
    for p in student.thinker.parameters():
        if id(p) in audio_ids:
            if args.unfreeze_audio_qat:
                p.requires_grad_(True)
                audio_qat_params.append(p)
            else:
                p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            dec_qat_params.append(p)

    qat_params = dec_qat_params + audio_qat_params
    if args.unfreeze_audio_qat:
        audio_lr = args.qat_lr * float(args.audio_qat_lr_scale)
        print(
            f"[Wave5 Phase 2] Joint Encoder-Decoder QAT ENABLED: "
            f"decoder={sum(p.numel() for p in dec_qat_params)/1e6:.2f}M (lr={args.qat_lr:.2e}), "
            f"audio_tower={sum(p.numel() for p in audio_qat_params)/1e6:.2f}M (lr={audio_lr:.2e})",
            flush=True,
        )
        opt_qat = torch.optim.AdamW(
            [
                {"params": dec_qat_params, "lr": args.qat_lr},
                {"params": audio_qat_params, "lr": audio_lr},
            ],
            weight_decay=0.01,
            betas=(0.9, 0.95),
        )
    else:
        opt_qat = torch.optim.AdamW(dec_qat_params, lr=args.qat_lr, weight_decay=0.01, betas=(0.9, 0.95))
    def qat_lr_fn(s: int) -> float:
        prog = float(s) / float(max(1, args.qat_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched_qat = torch.optim.lr_scheduler.LambdaLR(opt_qat, qat_lr_fn)

    run_aud = run_del = run_kl = 0.0
    log_n = 0
    for qstep in range(1, args.qat_steps + 1):
        student.train()
        opt_qat.zero_grad(set_to_none=True)
        for mi in range(args.grad_accum):
            loss, ce_v, kl_v = step_loss(mi, qat_mode=True)
            (loss / args.grad_accum).backward()
            if mi in (1, 2):
                run_del += ce_v / 2.0
            else:
                run_aud += ce_v / 2.0
            if mi == 0:
                run_kl += kl_v
        torch.nn.utils.clip_grad_norm_(qat_params, 1.0)
        opt_qat.step()
        sched_qat.step()
        log_n += 1

        if qstep % 50 == 0 or qstep == args.qat_steps:
            print(
                f"[Wave5 QAT  {qstep:4d}/{args.qat_steps}] aud_ce={run_aud/log_n:.4f} "
                f"deliv_ce={run_del/log_n:.4f} kl={run_kl/log_n:.4f} "
                f"lr={opt_qat.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            run_aud = run_del = run_kl = 0.0
            log_n = 0

    raw_cer, deliv_cer, sil_e, act_ok, false_r = run_full_eval(
        f"Final QAT Step {args.qat_steps} Sim-a4e8d4", qat_mods=qat_modules
    )
    history.append({
        "phase": "qat",
        "step": args.qat_steps,
        "fleurs_raw_cer": round(raw_cer * 100, 3),
        "deliver_cer": round(deliv_cer * 100, 3),
        "silence_echoes": sil_e,
        "action_acc": f"{act_ok}/{len(deliver_eval)}",
        "false_rewrites": false_r,
    })
    export_wave2_safetensors(
        student, args.work_dir / f"{args.out_prefix}_qat_final", vocab_map, src_cfg, merge_lora_copy=False
    )
    (args.work_dir / args.summary_file).write_text(
        json.dumps({"vocab_size": new_vocab, "history": history}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"WAVE5_TRAINING_COMPLETE raw_cer={raw_cer*100:.2f}% deliv_cer={deliv_cer*100:.2f}% "
        f"act_acc={act_ok}/{len(deliver_eval)} false_rew={false_r}/10 sil_echo={sil_e}/10",
        flush=True,
    )


if __name__ == "__main__":
    main()
