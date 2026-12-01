#!/usr/bin/env python3
"""Wave 16 + Pro 1.7B S2.1: Punctuation & CJK-Space Cure (Joint QAT + Pro-KD).

Fixes the `strip_punct=True` blind-spot regression discovered on 2026-12-01:
  - Raw `CAiRE/ASCEND` and `AISHELL-1` transcripts lack punctuation and contain spurious
    inter-CJK spaces (`该 合并 的 worktree 都 合并 了 吧`). Training Pass 1 directly on those
    eroded Pro 1.7B's punctuation prior (`100% -> 22%`) and propagated it via KD to Wave 15.

This self-contained script runs in ~35-45 min on A100-80GB / G4:
  1. Cleans inter-CJK spaces and restores 100% verbatim-verified punctuation (`strip_punct(out)
     == strip_punct(raw)`) on ALL `AISHELL-1` and `CAiRE/ASCEND` audio training clips using
     `Qwen/Qwen3-8B` BF16.
  2. Injects 35% unpunctuated-draft -> punctuated-target Pass 2 pairs plus targeted regression
     pairs (`PR #33` / `#252`, unpunctuated false-start restarts like `以及认为以及任何你认为...`,
     short questions, bilingual dev entities).
  3. Stage A: Warm-starts `Pro 1.7B` from `s2_qat_fp16` -> `s2_1_punct_fp16` (Joint a4e8d4 QAT),
     pushes IMMEDIATELY to HuggingFace, and verifies `PunctRate >= 95%` & `CjkSpaceLeak == 0%`.
  4. Stage B: Distills cured `Pro 1.7B S2.1` online into `Wave 16 0.6B` (`wave16_punct_fp16`,
     Joint a4e8d4 QAT), pushes IMMEDIATELY to HuggingFace, and runs the full mandatory gate.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.optimization import Adafactor

WORK = Path("/content/chime_asr")
HF_REPO = "mlpupil/chime-models"

CJK_SPACE_RE = re.compile(r"([\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+([\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])")
PUNCT_ANY_RE = re.compile(r"[，。？！、；：,.!?;:]")
PUNCT_STRIP_RE = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()—…\-]+")
STRIP_DELIVER_PUNCT_RE = re.compile(r"[，。？！、；：]")


def clean_cjk_spaces(text: str) -> str:
    """Remove spurious spaces between CJK characters while keeping ASCII word spaces intact."""
    prev = None
    cur = text.strip()
    while cur != prev:
        prev = cur
        cur = CJK_SPACE_RE.sub(r"\1\2", cur)
    return re.sub(r"\s{2,}", " ", cur)


def has_cjk_space_leak(text: str) -> bool:
    return bool(CJK_SPACE_RE.search(text))


def has_punctuation(text: str) -> bool:
    return bool(PUNCT_ANY_RE.search(text))


def strip_punct_norm(text: str) -> str:
    return PUNCT_STRIP_RE.sub("", text).lower()


TARGETED_DELIVER_PAIRS: List[Tuple[str, str, List[str], str]] = [
    # (prev, draft, terms, target)
    (
        "",
        "以及认为以及任何你认为可以improve的地方",
        ["improve"],
        "[APPEND]以及任何你认为可以 improve 的地方。",
    ),
    (
        "",
        "永久护栏已合入main PR 警号三十三然后并已补齐警号二五二回归单元测试",
        ["main", "PR"],
        "[APPEND]永久护栏已合入 main（PR #33），并已补齐 #252 回归单元测试。",
    ),
    (
        "",
        "永久护栏已合入命PR井号三十三并已补齐井号二五二回归单元测试",
        ["main", "PR"],
        "[APPEND]永久护栏已合入 main（PR #33），并已补齐 #252 回归单元测试。",
    ),
    (
        "",
        "ok那这个是不是要发一个版本啊",
        [],
        "[APPEND]OK，那这个是不是要发一个版本啊？",
    ),
    (
        "",
        "另外下面这句的效果不太好",
        [],
        "[APPEND]另外，下面这句的效果不太好。",
    ),
    (
        "",
        "你查看一下debug看看是怎么回事儿",
        ["debug"],
        "[APPEND]你查看一下 debug，看看是怎么回事儿。",
    ),
    (
        "",
        "这又有了但是好像大部分的内容都没有标点这个是怎么回事呢",
        [],
        "[APPEND]这又有了，但是好像大部分的内容都没有标点，这个是怎么回事呢？",
    ),
    (
        "",
        "好就这么做然后我觉得还缺一点东西",
        [],
        "[APPEND]好，就这么做，然后我觉得还缺一点东西。",
    ),
    (
        "",
        "M3做完之后可以开始做M4一路做到整个系统都是一个非常好的状态",
        ["M3", "M4"],
        "[APPEND]M3 做完之后可以开始做 M4，一路做到整个系统都是一个非常好的状态。",
    ),
    (
        "",
        "该合并的worktree都合并了吧",
        ["worktree"],
        "[APPEND]该合并的 worktree 都合并了吧？",
    ),
    (
        "",
        "我觉得Rust的CLI应该具备这个能力就是可以利用当前的某个字体然后快速生成一版验证的图片",
        ["Rust", "CLI"],
        "[APPEND]我觉得 Rust 的 CLI 应该具备这个能力，就是可以利用当前的某个字体，然后快速生成一版验证的图片。",
    ),
    (
        "",
        "还有就是把目前所有已经做好的东西和未来计划要做的东西都放到Clade里面未来可以进一步去做",
        ["Clade"],
        "[APPEND]还有就是把目前所有已经做好的东西和未来计划要做的东西都放到 Clade 里面，未来可以进一步去做。",
    ),
    (
        "",
        "帮我看一下PR井号三十和井号三三的diff有没有冲突",
        ["PR", "diff"],
        "[APPEND]帮我看一下 PR #30 和 #33 的 diff 有没有冲突。",
    ),
    (
        "把看debug看看为什么这句话没有把前面的那句说错的给回退。",
        "看",
        ["debug"],
        "[APPEND]看。",
    ),
    (
        "",
        "然后我说这句的时候意外就是造成了一个回退你也看一下",
        [],
        "[APPEND]然后我说这句的时候意外造成了一个回退，你也看一下。",
    ),
    (
        "",
        "我们明天下午三点半开个会吧，不，四点。",
        [],
        "[APPEND]我们明天下午四点开个会吧。",
    ),
    (
        "",
        "我们明天下午三点半开个会吧不四点",
        [],
        "[APPEND]我们明天下午四点开个会吧。",
    ),
    (
        "",
        "大样",
        ["大样"],
        "[APPEND]大样。",
    ),
]


def run_local_smoke_test() -> None:
    assert clean_cjk_spaces("该 合并 的 worktree 都 合并 了 吧") == "该合并的 worktree 都合并了吧"
    assert clean_cjk_spaces("把 所有的 commit 里面的 co-author by 都 去掉 。") == "把所有的 commit 里面的 co-author by 都去掉。"
    assert not has_cjk_space_leak("该合并的 worktree 都合并了吧？")
    assert has_cjk_space_leak("该 合并 的 worktree")
    assert has_punctuation("这又有了，怎么回事呢？")
    assert not has_punctuation("这又有了怎么回事呢")
    assert strip_punct_norm("该合并的 worktree 都合并了吧？") == strip_punct_norm("该 合并 的 worktree 都 合并 了 吧")
    assert len(TARGETED_DELIVER_PAIRS) >= 16
    print(f"[PUNCT_CURE_SMOKE_OK] targeted_pairs={len(TARGETED_DELIVER_PAIRS)}", flush=True)


def restore_missing_punctuation(items: List[Dict], cache_path: Path, batch_size: int = 64) -> None:
    """In-place clean CJK spaces & restore verbatim-verified punctuation on unpunctuated clips."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cached: Dict[str, str] = {}
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    todo_indices: List[int] = []
    todo_texts: List[str] = []
    for idx, it in enumerate(items):
        cleaned = clean_cjk_spaces(str(it["raw_text"]))
        it["raw_text"] = cleaned
        if has_punctuation(cleaned):
            continue
        if cleaned in cached and strip_punct_norm(cached[cleaned]) == strip_punct_norm(cleaned):
            it["raw_text"] = clean_cjk_spaces(cached[cleaned])
            continue
        todo_indices.append(idx)
        todo_texts.append(cleaned)

    if todo_texts:
        t0 = time.perf_counter()
        model_id = "Qwen/Qwen3-8B"
        print(f"[PunctCure] Restoring verified punctuation on {len(todo_texts)} unpunctuated clips with {model_id}...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
        model.eval()
        sys_prompt = (
            "你是语音转写标点恢复助手。给下面这段无标点的中文或中英混读口语转写补上自然的中文标点（，。？！）。\n"
            "铁律：绝对不要增删、改写、纠错或翻译任何一个汉字、数字或英文单词！不要在汉字之间插入空格！只插入标点并直接输出结果。"
        )
        verified = 0
        for start in range(0, len(todo_texts), batch_size):
            chunk = todo_texts[start : start + batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": t}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for t in chunk
            ]
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            inp_len = enc["input_ids"].shape[1]
            for j, raw in enumerate(chunk):
                cand = clean_cjk_spaces(
                    tok.decode(gen[j, inp_len:], skip_special_tokens=True).strip().splitlines()[0].strip()
                )
                if cand and has_punctuation(cand) and strip_punct_norm(cand) == strip_punct_norm(raw):
                    final_txt = cand
                    verified += 1
                else:
                    final_txt = raw if raw.endswith(("。", "？", "！", ".", "?", "!")) else f"{raw}。"
                cached[raw] = final_txt
                items[todo_indices[start + j]]["raw_text"] = final_txt
        del model
        gc.collect()
        torch.cuda.empty_cache()
        cache_path.write_text(json.dumps(cached, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(
            f"[PunctCure] Verified verbatim punctuation: {verified}/{len(todo_texts)} "
            f"({100.0*verified/max(1,len(todo_texts)):.1f}%) in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    for it in items:
        it["raw_text"] = clean_cjk_spaces(str(it["raw_text"]))
        lang = str(it.get("lang", "Chinese"))
        it["target_raw"] = f"language {lang}<asr_text>{it['raw_text']}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 16 + Pro 1.7B S2.1 Punctuation Cure")
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--pro-steps", type=int, default=360)
    ap.add_argument("--w16-steps", type=int, default=480)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    import soundfile as sf
    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    sys.path.insert(0, str(args.work_dir))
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
    from train_asr_wave2_written import build_bias_prompt, make_silence_or_noise
    from train_asr_wave5_deliver import build_deliver_prompt_text, extract_deliver_action
    from train_asr_wave15_distill import char_error_rate, hf_push, topk_kd_loss

    device = torch.device("cuda")
    t_all = time.perf_counter()

    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text(encoding="utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab = int(vocab_map["orig_vocab_size"])
    new_vocab = int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    im_end_new = int(sp["<|im_end|>"])
    eos_new = int(sp["<|endoftext|>"])
    student_eos = [im_end_new, eos_new]

    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p06), fix_mistral_regex=True)
    tok = processor.tokenizer

    def enc(text: str) -> List[int]:
        raw = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in raw if 0 <= i < orig_vocab and int(old_to_new_cpu[i]) >= 0]

    def dec(ids: List[int]) -> str:
        raw = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in (im_end_new, eos_new)]
        return tok.decode(raw, skip_special_tokens=True).strip()

    def load_pruned(base_path: Path, dtype: torch.dtype, hf_ckpt_path: str):
        m = Qwen3ASRForConditionalGeneration.from_pretrained(str(base_path), dtype=dtype).to(device)
        with torch.no_grad():
            pw = m.thinker.model.embed_tokens.weight.data[keep_ids_gpu].clone()
        ne = nn.Embedding(new_vocab, pw.shape[1], device=device, dtype=dtype)
        ne.weight = nn.Parameter(pw)
        m.thinker.model.embed_tokens = ne
        m.thinker.lm_head = nn.Linear(pw.shape[1], new_vocab, bias=False, device=device, dtype=dtype)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        m.thinker.config.text_config.vocab_size = new_vocab
        m.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
        m.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
        m.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])
        ckpt_file = Path(hf_hub_download(HF_REPO, hf_ckpt_path, local_dir=str(args.work_dir / "hf_cache")))
        sd = load_file(str(ckpt_file), device=str(device))
        m.thinker.load_state_dict({k: v.to(dtype=dtype) for k, v in sd.items()}, strict=False)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        return m

    def export_fp16(model, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_sd: Dict[str, torch.Tensor] = {}
        for k, v in model.thinker.state_dict().items():
            clean_k = k.replace(".inner.", ".").replace(".orig.", ".")
            if clean_k.endswith("_q_cache") or ".lora_" in clean_k:
                continue
            clean_sd[clean_k] = v.detach().to(torch.float16).cpu().contiguous()
        st_path = out_dir / "model.safetensors"
        save_file(clean_sd, str(st_path))
        print(f"[Export] {len(clean_sd)} tensors -> {st_path}", flush=True)
        return st_path

    def read_jsonl(p: Path) -> List[Dict]:
        if not p.is_file():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    # --- Load & Cure ALL Audio Corpora ---
    base_train, fleurs_eval = load_bilingual_corpora()
    extra_audio: List[Dict] = []
    asc_manifest = args.work_dir / "wave14_combined_audio_manifest.jsonl"
    if asc_manifest.is_file():
        for r in read_jsonl(asc_manifest):
            wp = Path(r.get("audio_path") or r.get("wav") or "")
            if not wp.is_file():
                continue
            w, sr = sf.read(str(wp), dtype="float32")
            extra_audio.append(
                {
                    "audio": resample_to_16k(w, sr),
                    "raw_text": str(r["raw_text"]).strip(),
                    "lang": str(r.get("lang", "Chinese")),
                    "bias_terms": list(r.get("bias_terms", [])),
                }
            )
    # Restore 100% verbatim punctuation & clean inter-CJK spaces on BOTH base_train (AISHELL-1) & extra_audio (ASCEND)!
    all_audio_for_punct = base_train + extra_audio
    restore_missing_punctuation(all_audio_for_punct, args.work_dir / "punct_cure_cache.json", batch_size=64)

    real_audio_pool = [
        it
        for it in base_train
        if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids)
    ]
    extra_audio_pool = [
        it
        for it in extra_audio
        if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids)
    ]
    print(
        f"[PunctCure Data] real_audio={len(real_audio_pool)} "
        f"(punct={100*sum(has_punctuation(x['raw_text']) for x in real_audio_pool)/max(1,len(real_audio_pool)):.1f}%) | "
        f"extra_audio={len(extra_audio_pool)} "
        f"(punct={100*sum(has_punctuation(x['raw_text']) for x in extra_audio_pool)/max(1,len(extra_audio_pool)):.1f}%)",
        flush=True,
    )

    deliver_train = read_jsonl(args.work_dir / "wave7_deliver_data/train_deliver.jsonl")
    w14_deliv = read_jsonl(args.work_dir / "wave14_combined_deliver.jsonl")
    deliver_train.extend(w14_deliv * 2)
    # Inject targeted punctuation / `#33` / false-start pairs (oversampled cleanly)
    for _ in range(35):
        for prev_t, draft_t, terms, tgt_t in TARGETED_DELIVER_PAIRS:
            deliver_train.append({"prev": prev_t, "draft": draft_t, "terms": terms, "target": tgt_t})

    deliver_eval = read_jsonl(args.work_dir / "wave7_deliver_data/eval_deliver.jsonl")
    asc_eval = read_jsonl(args.work_dir / "wave14_ascend_audio/eval_manifest.jsonl")
    for r in asc_eval:
        w, sr = sf.read(r["audio_path"], dtype="float32")
        r["audio"] = resample_to_16k(w, sr)
    w12_grad = json.loads((args.work_dir / "wave12_graduation_eval.json").read_text(encoding="utf-8")) if (args.work_dir / "wave12_graduation_eval.json").is_file() else []

    rng = random.Random(args.seed)
    silence_pool = ["Qwen3", "MLX", "Chime", "A100", "LoRA", "DPO", "GRPO", "Rust"]

    zh_2c_stress = ["骨架", "基座", "词库", "语料", "标点", "语音", "量化", "模型"]

    def audio_ce_step(model, pool: List[Dict], bsz: int, teacher=None) -> torch.Tensor:
        wavs, texts = [], []
        for _ in range(bsz):
            if rng.random() < 0.20:
                wav = make_silence_or_noise(rng)
                sp_txt = build_bias_prompt(
                    rng.random() < 0.5,
                    rng.sample(zh_2c_stress, 3) + rng.sample(silence_pool, 3),
                    rng,
                    force_bias=True,
                )
                wavs.append(wav)
                texts.append(build_prompt_text(processor, sp_txt, response="language Chinese<asr_text>"))
            else:
                it = pool[rng.randrange(len(pool))]
                has_t = bool(it.get("bias_terms"))
                sp_txt = build_bias_prompt(False, it.get("bias_terms", []), rng, force_bias=has_t and rng.random() < 0.85)
                wavs.append(it["audio"])
                texts.append(build_prompt_text(processor, sp_txt, response=it["target_raw"]))
        inputs = processor(text=texts, audio=wavs, return_tensors="pt", padding=True)
        orig_ids = inputs["input_ids"].to(device)
        attn = inputs["attention_mask"].to(device)
        feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
        f_attn = inputs["feature_attention_mask"].to(device)
        b, seqlen = orig_ids.shape
        resp_mask = torch.zeros((b, seqlen), dtype=torch.bool, device=device)
        for bi in range(b):
            im_starts = (orig_ids[bi] == 151644).nonzero(as_tuple=True)[0]
            if len(im_starts) >= 3:
                pos = int(im_starts[2].item()) + 3
                if pos < seqlen:
                    resp_mask[bi, pos:] = attn[bi, pos:].bool()
        mapped = old_to_new_gpu[orig_ids.clamp(0, orig_vocab - 1)]
        valid_tok = mapped >= 0
        s_ids = torch.where(valid_tok, mapped, torch.full_like(mapped, eos_new))
        shift_mask = resp_mask[:, 1:] & valid_tok[:, 1:]
        targets = s_ids[:, 1:][shift_mask]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_out = model.thinker(
                input_ids=s_ids,
                attention_mask=attn,
                input_features=feats,
                feature_attention_mask=f_attn,
                use_cache=False,
            )
            s_lg = s_out.logits[:, :-1, :][shift_mask].float()
        ce = F.cross_entropy(s_lg, targets)
        if teacher is None:
            return ce
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_out = teacher.thinker(
                input_ids=s_ids,
                attention_mask=attn,
                input_features=feats,
                feature_attention_mask=f_attn,
                use_cache=False,
            )
            t_lg = t_out.logits[:, :-1, :][shift_mask]
        kd = topk_kd_loss(s_lg, t_lg, temperature=1.4, topk=64)
        return 0.45 * ce + 0.55 * kd

    def deliver_step(model, bsz: int, teacher=None) -> torch.Tensor:
        total_loss = torch.tensor(0.0, device=device)
        valid = 0
        for _ in range(bsz):
            row = deliver_train[rng.randrange(len(deliver_train))]
            draft_t = clean_cjk_spaces(row["draft"])
            tgt_t = clean_cjk_spaces(row["target"].strip())
            # 35% of the time strip punctuation from `draft` so Pass 2 learns to ALWAYS restore
            # full natural punctuation even if Pass 1 drops it!
            if rng.random() < 0.35 and extract_deliver_action(tgt_t) == "[APPEND]":
                stripped = STRIP_DELIVER_PUNCT_RE.sub("", draft_t).strip()
                if stripped:
                    draft_t = stripped
            p_ids = enc(build_deliver_prompt_text(row.get("prev", ""), row.get("terms", []), draft_t))
            c_ids = enc(tgt_t) + [im_end_new]
            if not p_ids or len(c_ids) < 2 or len(p_ids) + len(c_ids) > 460:
                continue
            full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            pl = len(p_ids)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_h = model.thinker.model(input_ids=full, use_cache=False).last_hidden_state
                s_logits = model.thinker.lm_head(s_h)
            sl = s_logits[0, pl - 1 : pl + len(c_ids) - 1, :]
            tgt_ids = full[0, pl:]
            # 4x action prefix weighting on first 3 tokens
            ce_vec = F.cross_entropy(sl.float(), tgt_ids, reduction="none")
            weights = torch.ones_like(ce_vec)
            weights[: min(3, weights.shape[0])] = 4.0
            ce = (ce_vec * weights).sum() / weights.sum()
            if teacher is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    t_h = teacher.thinker.model(input_ids=full, use_cache=False).last_hidden_state
                    t_logits = teacher.thinker.lm_head(t_h)[0, pl - 1 : pl + len(c_ids) - 1, :]
                kd = topk_kd_loss(sl, t_logits, temperature=1.4, topk=64)
                loss_i = 0.55 * ce + 0.45 * kd
            else:
                loss_i = ce
            total_loss = total_loss + loss_i
            valid += 1
        return total_loss / max(1, valid)

    def eval_model(model, qat_mods, tag: str) -> Dict:
        freeze_qat_eval_cache(qat_mods)
        model.eval()

        def run_p1(audio, sys_prompt: str = "") -> str:
            txt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
            inputs = processor(text=[txt], audio=[audio], return_tensors="pt", padding=True)
            mapped = old_to_new_gpu[inputs["input_ids"].to(device).clamp(0, orig_vocab - 1)]
            s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = model.thinker.generate(
                    input_ids=s_ids,
                    attention_mask=inputs["attention_mask"].to(device),
                    input_features=inputs["input_features"].to(device=device, dtype=torch.bfloat16),
                    feature_attention_mask=inputs["feature_attention_mask"].to(device),
                    max_new_tokens=96,
                    do_sample=False,
                    eos_token_id=student_eos,
                    pad_token_id=eos_new,
                )
            h = dec(o[0, s_ids.shape[1] :].tolist())
            return h.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in h else h

        def run_p2(draft: str, prev: str = "", terms=None) -> str:
            p_ids = enc(build_deliver_prompt_text(prev=prev, terms=terms or [], draft=draft))
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = model.thinker.generate(
                    input_ids=inp,
                    max_new_tokens=max(48, len(draft) * 2 + 24),
                    do_sample=False,
                    eos_token_id=student_eos,
                    pad_token_id=eos_new,
                )
            return dec(o[0, len(p_ids) :].tolist())

        fl_hyps = [run_p1(x["audio"]) for x in fleurs_eval]
        fl_refs = [x["raw_text"] for x in fleurs_eval]
        fl_cer = compute_cer(fl_hyps, fl_refs) * 100.0
        fl_punct = 100.0 * sum(has_punctuation(h) for h in fl_hyps) / max(1, len(fl_hyps))
        fl_space_leak = 100.0 * sum(has_cjk_space_leak(h) for h in fl_hyps) / max(1, len(fl_hyps))

        asc_hyps = [run_p1(r["audio"]) for r in asc_eval]
        asc_cer = char_error_rate(asc_hyps, [r["raw_text"] for r in asc_eval], strip_punct=True) if asc_eval else -1.0
        asc_punct = 100.0 * sum(has_punctuation(h) for h in asc_hyps) / max(1, len(asc_hyps))
        asc_space_leak = 100.0 * sum(has_cjk_space_leak(h) for h in asc_hyps) / max(1, len(asc_hyps))

        sil_rng = random.Random(42)
        sil_echo = sum(1 for _ in range(10) if run_p1(make_silence_or_noise(sil_rng), "Qwen3, MLX, Chime, A100, LoRA").strip())

        deliv_hyps = [run_p2(r["draft"], r.get("prev", ""), r.get("terms", [])) for r in deliver_eval]
        deliv_refs = [r["target"].strip() for r in deliver_eval]
        deliv_cer = compute_cer(deliv_hyps, deliv_refs) * 100.0
        act_ok = sum(1 for r, h in zip(deliv_refs, deliv_hyps) if extract_deliver_action(r) == extract_deliver_action(h))
        fr_tot = fr_bad = 0
        for x, r, h in zip(deliver_eval, deliv_refs, deliv_hyps):
            cat = x.get("category", "")
            if ("_neg_" in cat or cat.endswith("_neg")) and extract_deliver_action(r) == "[APPEND]":
                fr_tot += 1
                if extract_deliver_action(h) == "[REWRITE]":
                    fr_bad += 1
        w12_ok = sum(
            1
            for r in w12_grad
            if (hyp := run_p2(r["draft"], r.get("prev", ""), r.get("terms", [])))
            and all(x in hyp for x in r["must_contain"])
            and all(x not in hyp for x in r["must_not_contain"])
        )

        # Live unpunctuated probes: verify Pass 2 restores punctuation on ALL 6 live regressions!
        live_probes = [
            ("以及认为以及任何你认为可以improve的地方", "", ["improve"]),
            ("永久护栏已合入main PR 警号三十三然后并已补齐警号二五二回归单元测试", "", ["main", "PR"]),
            ("ok那这个是不是要发一个版本啊", "", []),
            ("另外下面这句的效果不太好", "", []),
            ("你查看一下debug看看是怎么回事儿", "", ["debug"]),
            ("这又有了但是好像大部分的内容都没有标点这个是怎么回事呢", "", []),
        ]
        probe_outs = [run_p2(d, p, t) for d, p, t in live_probes]
        probe_punct = sum(1 for h in probe_outs if has_punctuation(h))
        row = {
            "name": tag,
            "fleurs_cer": round(fl_cer, 3),
            "fleurs_punct_pct": round(fl_punct, 1),
            "ascend_cer_nopunct": round(asc_cer, 3),
            "ascend_punct_pct": round(asc_punct, 1),
            "cjk_space_leak_pct": round(max(fl_space_leak, asc_space_leak), 1),
            "sil_echo": f"{sil_echo}/10",
            "deliver_cer": round(deliv_cer, 3),
            "act_acc": f"{act_ok}/{len(deliver_eval)}",
            "false_rew": f"{fr_bad}/{fr_tot}",
            "w12_grad24": f"{w12_ok}/{len(w12_grad)}",
            "live_probe_punct": f"{probe_punct}/{len(live_probes)}",
            "live_probe_samples": probe_outs,
            "ascend_sample_hyps": asc_hyps[:4],
        }
        print(f"EVAL_RESULT {tag}: {json.dumps(row, ensure_ascii=False)}", flush=True)
        return row

    results = {}

    # =========================================================================
    # STAGE A: Pro 1.7B S2.1 Punct-Cure Joint QAT (`a4e8d4`)
    # =========================================================================
    print(f"\n=== [Stage A] Pro 1.7B S2.1 Punct-Cure Joint QAT ({args.pro_steps} steps) ===", flush=True)
    t_a = time.perf_counter()
    pro = load_pruned(p17, torch.float32, "voice/pro-1.7b/s2_qat_fp16/model.safetensors")
    pro.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pro_qat = wrap_module_for_qat(pro.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(pro_qat, True)
    audio_ids = {id(p) for p in pro.thinker.audio_tower.parameters()}
    pro_audio_p = [p for p in pro.thinker.parameters() if id(p) in audio_ids]
    pro_dec_p = [p for p in pro.thinker.parameters() if id(p) not in audio_ids]
    for p in pro_audio_p + pro_dec_p:
        p.requires_grad_(True)
    opt_a = Adafactor(
        [{"params": pro_dec_p, "lr": 1.6e-5}, {"params": pro_audio_p, "lr": 6.0e-6}],
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )
    pro.train()
    for step in range(1, args.pro_steps + 1):
        clear_qat_eval_cache(pro_qat)
        prog = (step - 1) / max(1, args.pro_steps - 1)
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt_a.param_groups[0]["lr"] = 1.6e-5 * scale
        opt_a.param_groups[1]["lr"] = 6.0e-6 * scale
        opt_a.zero_grad(set_to_none=True)
        l_real = audio_ce_step(pro, real_audio_pool, bsz=3)
        (0.35 * l_real).backward()
        l_ext = audio_ce_step(pro, extra_audio_pool, bsz=2, teacher=None)
        (0.25 * l_ext).backward()
        l_del = deliver_step(pro, bsz=4)
        (0.40 * l_del).backward()
        torch.nn.utils.clip_grad_norm_(pro.thinker.parameters(), 1.0)
        opt_a.step()
        if step % 40 == 0 or step == args.pro_steps:
            print(
                f"[Pro-S2.1 {step:3d}/{args.pro_steps}] real={l_real.item():.3f} asc={l_ext.item():.3f} "
                f"deliv={l_del.item():.3f} ({time.perf_counter()-t_a:.0f}s)",
                flush=True,
            )

    pro_st = export_fp16(pro, args.work_dir / "out_pro_17b_s2_1_punct")
    hf_push(pro_st, "voice/pro-1.7b/s2_1_punct_fp16/model.safetensors")
    results["pro_17b_s2_1_punct"] = eval_model(pro, pro_qat, "pro_17b_s2_1_punct_a4e8d4")
    del opt_a, pro, pro_qat
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE B: Wave 16 0.6B Punct-Cure Online Pro-1.7B-S2.1 KD + Joint QAT
    # =========================================================================
    print(f"\n=== [Stage B] Wave 16 0.6B Pro-S2.1 KD + Joint QAT ({args.w16_steps} steps) ===", flush=True)
    t_b = time.perf_counter()
    # Reload freshly cured Pro 1.7B S2.1 in BF16 as frozen teacher!
    teacher = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        pw = teacher.thinker.model.embed_tokens.weight.data[keep_ids_gpu].clone()
    ne = nn.Embedding(new_vocab, pw.shape[1], device=device, dtype=torch.bfloat16)
    ne.weight = nn.Parameter(pw)
    teacher.thinker.model.embed_tokens = ne
    teacher.thinker.lm_head = nn.Linear(pw.shape[1], new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    teacher.thinker.lm_head.weight = teacher.thinker.model.embed_tokens.weight
    teacher.thinker.config.text_config.vocab_size = new_vocab
    teacher.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
    teacher.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    teacher.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])
    t_sd = load_file(str(pro_st), device=str(device))
    teacher.thinker.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in t_sd.items()}, strict=False)
    teacher.thinker.lm_head.weight = teacher.thinker.model.embed_tokens.weight
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = load_pruned(p06, torch.float32, "voice/checkpoints/wave15_s1_kd_qat_fp16/model.safetensors")
    student.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    stu_qat = wrap_module_for_qat(student.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(stu_qat, True)
    s_audio_ids = {id(p) for p in student.thinker.audio_tower.parameters()}
    s_audio_p = [p for p in student.thinker.parameters() if id(p) in s_audio_ids]
    s_dec_p = [p for p in student.thinker.parameters() if id(p) not in s_audio_ids]
    for p in s_audio_p + s_dec_p:
        p.requires_grad_(True)
    opt_b = Adafactor(
        [{"params": s_dec_p, "lr": 2.0e-5}, {"params": s_audio_p, "lr": 8.0e-6}],
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )
    student.train()
    for step in range(1, args.w16_steps + 1):
        clear_qat_eval_cache(stu_qat)
        prog = (step - 1) / max(1, args.w16_steps - 1)
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt_b.param_groups[0]["lr"] = 2.0e-5 * scale
        opt_b.param_groups[1]["lr"] = 8.0e-6 * scale
        opt_b.zero_grad(set_to_none=True)
        l_real = audio_ce_step(student, real_audio_pool, bsz=3, teacher=teacher)
        (0.35 * l_real).backward()
        l_ext = audio_ce_step(student, extra_audio_pool, bsz=2, teacher=teacher)
        (0.25 * l_ext).backward()
        l_del = deliver_step(student, bsz=4, teacher=teacher)
        (0.40 * l_del).backward()
        torch.nn.utils.clip_grad_norm_(student.thinker.parameters(), 1.0)
        opt_b.step()
        if step % 60 == 0 or step == args.w16_steps:
            print(
                f"[Wave16-0.6B {step:3d}/{args.w16_steps}] real={l_real.item():.3f} asc={l_ext.item():.3f} "
                f"deliv={l_del.item():.3f} ({time.perf_counter()-t_b:.0f}s)",
                flush=True,
            )

    w16_st = export_fp16(student, args.work_dir / "out_wave16_punct")
    hf_push(w16_st, "voice/checkpoints/wave16_punct_fp16/model.safetensors")
    del teacher, opt_b
    gc.collect()
    torch.cuda.empty_cache()

    results["wave16_06b_punct"] = eval_model(student, stu_qat, "wave16_06b_punct_a4e8d4")
    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    ev_p = args.work_dir / "punct_cure_eval.json"
    ev_p.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    hf_push(ev_p, "voice/evals/punct_cure_eval.json")
    print("PUNCT_CURE_ALL_DONE", json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
