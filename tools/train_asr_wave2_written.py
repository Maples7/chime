#!/usr/bin/env python3
"""
Chime P3 Wave 2: Dual-Style End-to-End Acoustic-Aware Spoken->Written + Anti-Echo QAT Fine-Tuning.

Warm-starts directly from a Wave 1 checkpoint (`BI-20L` or `28L`, 120K lossless ZH+EN vocab) and
trains ONE single set of weights to support two styles via `system_prompt`:
  - `raw` mode (no `mode: written` prefix): faithful verbatim transcription (preserves Wave 1 CER).
  - `written` mode (`system_prompt` starts with `mode: written`): end-to-end acoustic-aware written
    prose — uses raw audio prosody + semantics to remove hesitation fillers (`那个`/`就是`/`嗯`/`呃`),
    repair thinking backtracks & self-corrections (`如果比如说是` -> `比如说是`, `古籍，古籍字` -> `古籍字`,
    `周二，哦不对周三` -> `周三`), ignore mid-clause thinking pauses, apply spoken ITN (`P0-P2`,
    `A100`, `0.19.2`), preserve contrastive semantic uses of `那个`/`其实`, and emit ZERO prompt-echo
    hallucinations on silence/quiet onset.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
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
from safetensors.torch import load_file, save_file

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

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

DISTRACTOR_TERMS = [
    "苹方", "生僻字", "Unicode", "CDN", "decouple", "Disciple", "Pull Request",
    "GitHub", "MLX", "Metal", "Qwen3", "Safetensors", "SwiftUI", "Notarization",
    "LocalAgreement", "QAT", "BF16", "A100", "H100", "G4", "G5", "M5 Pro",
    "BI-20L", "KV Cache", "SHA-256", "Chime", "cargo test", "swift test",
    "回退机制", "字符集", "排版引擎", "异体字", "古籍字",
]


def make_silence_or_noise(rng: random.Random) -> np.ndarray:
    """Generates realistic quiet-onset audio (pure silence, room tone, or key-click impulse)."""
    dur = rng.uniform(0.35, 2.2)
    n = int(dur * 16000)
    kind = rng.choice(["silence", "room_tone", "key_click"])
    if kind == "silence":
        return np.zeros(n, dtype=np.float32)
    if kind == "room_tone":
        amp = rng.uniform(0.0005, 0.006)
        return (np.random.randn(n).astype(np.float32) * amp)
    # Key-click impulse + room tone (simulates pressing Fn key before speaking)
    wav = np.random.randn(n).astype(np.float32) * rng.uniform(0.0005, 0.003)
    click_pos = rng.randint(100, min(3200, n - 400))
    t = np.arange(320, dtype=np.float32)
    click = np.sin(2 * np.pi * 900 * t / 16000.0) * np.exp(-t / 40.0) * rng.uniform(0.02, 0.08)
    wav[click_pos : click_pos + 320] += click
    return wav


def cosine_fade(wav: np.ndarray, fade_samples: int = 240) -> np.ndarray:
    out = wav.copy()
    f = min(fade_samples, len(out) // 3)
    if f > 4:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def find_low_energy_cut(wav: np.ndarray, lo_frac: float = 0.28, hi_frac: float = 0.68) -> int:
    n = len(wav)
    lo = int(n * lo_frac)
    hi = int(n * hi_frac)
    win = 400  # 25 ms
    if hi - lo <= win * 2:
        return n // 2
    best_pos = (lo + hi) // 2
    best_e = 1e9
    for p in range(lo, hi - win, 160):
        e = float(np.mean(wav[p : p + win] ** 2))
        if e < best_e:
            best_e = e
            best_pos = p + win // 2
    return best_pos


def augment_real_human_disfluency(
    wav: np.ndarray,
    filler_wavs: List[np.ndarray],
    rng: random.Random,
) -> np.ndarray:
    """Applies realistic waveform-level disfluencies to real human Mandarin audio so `mode: written`
    learns from true human prosody without losing naturalness."""
    mode = rng.choice(["prefix_restart", "thinking_pause", "mid_filler", "lead_filler"])
    rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-5
    room_amp = min(0.002, rms * 0.04)

    if mode == "prefix_restart" and len(wav) > 24000:
        # Repeat first 0.28s..0.50s + 160..300ms pause + full utterance (`古籍，古籍字` -> `古籍字`).
        cut = rng.randint(4480, min(8000, len(wav) // 3))
        stutter = cosine_fade(wav[:cut], 240)
        pause = np.random.randn(rng.randint(2560, 4800)).astype(np.float32) * room_amp
        return np.concatenate([stutter, pause, wav])

    if mode == "thinking_pause" and len(wav) > 24000:
        # Insert a 280..460ms thinking pause at a low-energy intra-sentence point.
        cut = find_low_energy_cut(wav)
        pause = np.random.randn(rng.randint(4480, 7360)).astype(np.float32) * room_amp
        return np.concatenate([cosine_fade(wav[:cut], 160), pause, cosine_fade(wav[cut:], 160)])

    if filler_wavs and mode in ("mid_filler", "lead_filler"):
        f_wav = rng.choice(filler_wavs).copy()
        f_rms = float(np.sqrt(np.mean(f_wav ** 2))) + 1e-5
        f_wav = cosine_fade(f_wav * (rms * 0.85 / f_rms), 160)
        p1 = np.random.randn(rng.randint(1200, 2800)).astype(np.float32) * room_amp
        if mode == "lead_filler":
            return np.concatenate([f_wav, p1, wav])
        cut = find_low_energy_cut(wav)
        p2 = np.random.randn(rng.randint(1200, 2800)).astype(np.float32) * room_amp
        return np.concatenate([cosine_fade(wav[:cut], 160), p1, f_wav, p2, cosine_fade(wav[cut:], 160)])

    return wav


def clean_english_spontaneous(text: str) -> str:
    """Conservative disfluency cleaner for AMI meeting transcripts (strips um/uh/mm/stutters)."""
    s = re.sub(r"\b(?:um+|uh+|ah+|er+|erm+|hmm+|mm-?hmm|mm+)\b[,.]?\s*", "", text, flags=re.I)
    s = re.sub(r"\b(\w+)\s+\1\b", r"\1", s, flags=re.I)
    s = re.sub(r"\s+([,.?!])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def build_bias_prompt(
    written_mode: bool,
    pos_terms: List[str],
    rng: random.Random,
    force_bias: bool = False,
) -> str:
    lines: List[str] = []
    if written_mode:
        lines.append("mode: written")
    use_bias = force_bias or (bool(pos_terms) and rng.random() < 0.75) or (rng.random() < 0.25)
    if use_bias:
        terms = list(pos_terms)
        n_dist = rng.randint(2, 5)
        for d in rng.sample(DISTRACTOR_TERMS, k=n_dist):
            if d not in terms:
                terms.append(d)
        rng.shuffle(terms)
        lines.append(", ".join(terms[:10]))
    return "\n".join(lines)


def export_wave2_safetensors(
    student: Qwen3ASRForConditionalGeneration,
    out_dir: Path,
    selected_layers: List[int],
    vocab_map: dict,
    src_cfg: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    for k, v in student.thinker.state_dict().items():
        if k.startswith("lm_head.") or ".shared_embed." in k:
            continue
        sd[k] = v.detach().to(torch.float16).cpu().contiguous()
    save_file(sd, str(out_dir / "model.safetensors"))

    cfg = json.loads(json.dumps(src_cfg))
    tcfg = cfg["thinker_config"]["text_config"]
    tcfg["num_hidden_layers"] = len(selected_layers)
    tcfg["vocab_size"] = int(vocab_map["new_vocab_size"])
    tcfg["tie_word_embeddings"] = True
    sp = vocab_map["specials"]
    cfg["thinker_config"]["audio_start_token_id"] = int(sp["<|audio_start|>"])
    cfg["thinker_config"]["audio_end_token_id"] = int(sp["<|audio_end|>"])
    cfg["thinker_config"]["audio_token_id"] = int(sp["<|audio_pad|>"])
    cfg["selected_decoder_layers"] = selected_layers
    cfg["supports_written_style"] = True
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Export Wave2] Wrote {len(sd)} FP16 tensors to {out_dir / 'model.safetensors'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chime P3 Wave 2 Dual-Style Spoken->Written QAT")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/chime_asr"))
    parser.add_argument("--init-dir", type=Path, default=Path("/content/chime_asr/out_bi20l_best"))
    parser.add_argument("--wave2-data", type=Path, default=Path("/content/chime_asr/wave2_data"))
    parser.add_argument("--vocab-map", type=Path, default=Path("/content/chime_asr/vocab_map.json"))
    parser.add_argument("--eval-wavs", type=Path, default=Path("/content/chime_asr/eval_wavs"))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--qat-start-step", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-5)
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
    valid_vocab_mask_cpu = old_to_new_cpu >= 0

    init_cfg = json.loads((args.init_dir / "config.json").read_text(encoding="utf-8"))
    selected_layers = init_cfg.get("selected_decoder_layers", list(range(int(init_cfg["thinker_config"]["text_config"]["num_hidden_layers"]))))
    num_layers = len(selected_layers)

    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    src_cfg = json.loads((p06 / "config.json").read_text(encoding="utf-8"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p06))

    # 1. Load Wave 1 student skeleton & restore Wave 1 best weights!
    print(f"[Wave2 Init] Loading Wave 1 {num_layers}L ({new_vocab} vocab) from {args.init_dir}...", flush=True)
    student = Qwen3ASRForConditionalGeneration.from_pretrained(str(p06), dtype=torch.float32).to(device)
    kept_blocks = nn.ModuleList([student.thinker.model.layers[i] for i in selected_layers])
    for ni, blk in enumerate(kept_blocks):
        if hasattr(blk, "self_attn") and hasattr(blk.self_attn, "layer_idx"):
            blk.self_attn.layer_idx = ni
    student.thinker.model.layers = kept_blocks
    student.thinker.config.text_config.num_hidden_layers = num_layers

    new_emb = nn.Embedding(new_vocab, student.thinker.model.embed_tokens.weight.shape[1], device=device, dtype=torch.float32)
    student.thinker.model.embed_tokens = new_emb
    student.thinker.config.text_config.vocab_size = new_vocab
    student.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
    student.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    student.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    init_sd = load_file(str(args.init_dir / "model.safetensors"))
    missing, unexpected = student.thinker.load_state_dict(init_sd, strict=False)
    print(f"[Wave2 Init] Loaded Wave 1 weights (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    qat_modules = wrap_module_for_qat(student.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)

    # 2. Load Wave 2 synthesized spoken->written train + eval + filler splice clips.
    def load_jsonl(path: Path) -> List[Dict[str, Any]]:
        rows = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            wav, sr = sf.read(r["wav"], dtype="float32")
            r["audio"] = resample_to_16k(wav, sr)
            rows.append(r)
        return rows

    w2_train = load_jsonl(args.wave2_data / "train_manifest.jsonl")
    w2_eval = load_jsonl(args.wave2_data / "eval_manifest.jsonl")
    filler_wavs: List[np.ndarray] = []
    for fpath in sorted((args.wave2_data / "fillers").glob("*.wav")):
        w, sr = sf.read(str(fpath), dtype="float32")
        filler_wavs.append(resample_to_16k(w, sr))
    print(f"[Wave2 Data] Loaded TTS pairs: train={len(w2_train)}, eval={len(w2_eval)}, filler_clips={len(filler_wavs)}", flush=True)

    # 3. Load real human bilingual replay + waveform-splice base (reusing cached 1.7B labels!).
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
    real_zh_splice_pool = []
    for it in base_train:
        tids = processor.tokenizer.encode(it["target_raw"], add_special_tokens=False)
        if tids and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids):
            real_replay.append(it)
            if it["lang"] == "Chinese" and len(it["audio"]) >= 24000:
                real_zh_splice_pool.append(it)
    print(f"[Wave2 Data] Real human replay={len(real_replay)}, ZH splice pool={len(real_zh_splice_pool)}", flush=True)

    # 4. Load real spontaneous English AMI clips (ungated, full of real human um/uh/stutters!).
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
            if not written:
                continue
            ami_clips.append({
                "audio": wav,
                "raw_text": txt,
                "written_text": written,
                "lang": "English",
            })
            if len(ami_clips) >= 350:
                break
    except Exception as e:
        print(f"[Wave2 Data] AMI optional load skipped: {e}", flush=True)
    print(f"[Wave2 Data] Loaded {len(ami_clips)} real AMI spontaneous meeting clips", flush=True)

    # Prepare held-out eval sets.
    eval_audios = [x["audio"] for x in eval_items]
    eval_refs = [x["raw_text"] for x in eval_items]
    w2_eval_audios = [x["audio"] for x in w2_eval]
    w2_eval_refs = [x["written_text"] for x in w2_eval]
    w2_eval_prompts = [
        ("mode: written\n" + ", ".join(x["bias_terms"])) if x["bias_terms"] else "mode: written"
        for x in w2_eval
    ]
    rng_eval = random.Random(999)
    silence_eval_audios = [make_silence_or_noise(rng_eval) for _ in range(10)]
    silence_eval_prompts = [
        build_bias_prompt(i % 2 == 0, rng_eval.sample(DISTRACTOR_TERMS, 6), rng_eval, force_bias=True)
        for i in range(10)
    ]

    # Optimizer: gentle LR for decoder + 0.10x for audio_tower so prosody adapts safely without shock.
    audio_params = list(student.thinker.audio_tower.parameters())
    audio_ids = {id(p) for p in audio_params}
    dec_params = [p for p in student.thinker.parameters() if id(p) not in audio_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": audio_params, "lr": args.lr * 0.10, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        warmup = 60
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    rng = random.Random(202612)
    t0 = time.perf_counter()
    running_loss = 0.0
    log_n = 0
    best_score = 999.0
    history = []

    def sample_training_item() -> Tuple[np.ndarray, str, str]:
        """Returns (audio_16k, system_prompt, target_response)."""
        r = rng.random()
        if r < 0.34:
            # 34%: Targeted spoken->written TTS pairs (fillers, contrastive keep, backtracks, ITN, tech)
            it = w2_train[rng.randrange(len(w2_train))]
            if rng.random() < 0.80:
                sp_txt = build_bias_prompt(True, it["bias_terms"], rng)
                tgt = f"language {it['lang']}<asr_text>{it['written_text']}"
            else:
                sp_txt = build_bias_prompt(False, it["bias_terms"], rng)
                tgt = f"language {it['lang']}<asr_text>{it['raw_text']}"
            return it["audio"], sp_txt, tgt
        if r < 0.62 and real_zh_splice_pool:
            # 28%: Real human AISHELL/FLEURS waveform-spliced prefix restarts, thinking pauses, fillers
            it = real_zh_splice_pool[rng.randrange(len(real_zh_splice_pool))]
            aug_wav = augment_real_human_disfluency(it["audio"], filler_wavs, rng)
            sp_txt = build_bias_prompt(True, [], rng)
            return aug_wav, sp_txt, it["target_raw"]
        if r < 0.70 and ami_clips:
            # 8%: Real AMI spontaneous English meeting speech
            it = ami_clips[rng.randrange(len(ami_clips))]
            sp_txt = build_bias_prompt(True, [], rng)
            return it["audio"], sp_txt, f"language English<asr_text>{it['written_text']}"
        if r < 0.78:
            # 8%: Anti-prompt-echo silence/noise negatives -> empty text!
            wav = make_silence_or_noise(rng)
            sp_txt = build_bias_prompt(rng.random() < 0.5, rng.sample(DISTRACTOR_TERMS, 6), rng, force_bias=True)
            return wav, sp_txt, "language Chinese<asr_text>"
        # 22%: Clean raw replay (preserves Wave 1 verbatim CER!)
        it = real_replay[rng.randrange(len(real_replay))]
        sp_txt = build_bias_prompt(False, [], rng)
        return it["audio"], sp_txt, it["target_raw"]

    for step in range(1, args.steps + 1):
        if step == args.qat_start_step + 1:
            set_qat_enabled(qat_modules, True)
            print(f"[Wave2] Step {step}: Entered Phase 2 exact Group-64 Affine STE QAT (a4e8d4)!", flush=True)

        student.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            wavs, texts = [], []
            for _ in range(args.batch_size):
                w, sp_txt, tgt = sample_training_item()
                wavs.append(w)
                texts.append(build_prompt_text(processor, sp_txt, response=tgt))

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
            if shift_mask.sum().item() == 0:
                continue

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
                s_logits_sel = s_out.logits[:, :-1, :][shift_mask].float()
                loss = F.cross_entropy(s_logits_sel, student_targets) / args.grad_accum

            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        running_loss += step_loss
        log_n += 1

        if step % 50 == 0 or step == 1:
            phase = "QAT" if step > args.qat_start_step else "BF16"
            print(
                f"[Wave2 Step {step:4d}/{args.steps} | {phase:4s}] ce={running_loss/log_n:.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            running_loss = 0.0
            log_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            prev_qat = step > args.qat_start_step
            clear_qat_eval_cache(qat_modules)
            freeze_qat_eval_cache(qat_modules)

            raw_hyps = greedy_transcribe_batch(
                student, processor, eval_audios, [""] * len(eval_audios),
                id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=96,
            )
            raw_cer = compute_cer([extract_asr_body(r) for r in raw_hyps], eval_refs)

            w2_hyps = greedy_transcribe_batch(
                student, processor, w2_eval_audios, w2_eval_prompts,
                id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=128,
            )
            w2_bodies = [extract_asr_body(r) for r in w2_hyps]
            written_cer = compute_cer(w2_bodies, w2_eval_refs)

            sil_hyps = greedy_transcribe_batch(
                student, processor, silence_eval_audios, silence_eval_prompts,
                id_remap_fwd=old_to_new_gpu, id_remap_inv=keep_ids, eos_ids=student_eos, max_new_tokens=32,
            )
            sil_echos = sum(1 for r in sil_hyps if len(extract_asr_body(r).strip()) > 0)

            clear_qat_eval_cache(qat_modules)
            set_qat_enabled(qat_modules, prev_qat)

            print(
                f"=== [Wave2 Eval Step {step}] Sim-a4e8d4: FLEURS_raw={raw_cer*100:.2f}% | "
                f"Spoken->Written={written_cer*100:.2f}% | Silence_Echo={sil_echos}/10 ===",
                flush=True,
            )
            for meta, hyp in zip(w2_eval, w2_bodies):
                print(f"  [{meta['category']:20s}] HYP: {hyp}", flush=True)
                print(f"  {'':22s} REF: {meta['written_text']}", flush=True)

            composite = raw_cer + 0.8 * written_cer + 0.05 * sil_echos
            history.append({
                "step": step,
                "fleurs_raw_cer": round(raw_cer * 100, 3),
                "written_cer": round(written_cer * 100, 3),
                "silence_echoes": sil_echos,
            })
            if composite < best_score or step == args.steps:
                if composite < best_score:
                    best_score = composite
                    export_wave2_safetensors(
                        student, args.work_dir / "out_wave2_best", selected_layers, vocab_map, src_cfg
                    )
                if step == args.steps:
                    export_wave2_safetensors(
                        student, args.work_dir / "out_wave2_final", selected_layers, vocab_map, src_cfg
                    )

            (args.work_dir / "wave2_eval_summary.json").write_text(
                json.dumps({"selected_layers": selected_layers, "vocab_size": new_vocab, "history": history}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    print(f"WAVE2_TRAINING_COMPLETE best_composite={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
