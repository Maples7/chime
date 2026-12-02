#!/usr/bin/env python3
"""
Wave 14 Real-Human Bilingual Audio (`CAiRE/ASCEND`) + Cross-Pass Acoustic Pause Metadata Generator.

Implements `clade:RES-141 §2.3` in two complementary, 100% eval-disjoint artifacts:
  1. Real-Human Code-Switching Acoustics (`wave14_ascend_audio/`):
     - Streams `CAiRE/ASCEND` (`train` split for training, `test` split strictly for held-out eval),
       selecting real spontaneous human Chinese-English `mixed` utterances (1.2s..18s, >=1 English word).
     - Uses `Qwen/Qwen3-8B` BF16 (already cached on Colab!) to restore natural Chinese punctuation
       ONLY when `strip_punct(punctuated) == strip_punct(raw)` (100% programmatic verbatim guard —
       zero altered/translated characters!), so Pass 1 learns authentic human code-switching prosody
       WITHOUT eroding FLEURS punctuation quality.
     - Marks every clip `no_teacher_kl=True`, `bias_terms=[]` so Pass 1 learns UNBIASED verbatim
       English preservation on real human speech.
     - Writes 50 strictly held-out `ASCEND-Mixed-Test-50` clips from the official `test` split.
  2. Cross-Pass Acoustic Pause Metadata (`wave14_pause_deliver.jsonl` + `wave14_pause_eval.json`):
     - Teaches Pass 2 (`mode: deliver`) to consume optional VAD acoustic pause tags (`<p:0.25s>`,
       `<p:1.10s>`) while NEVER emitting `<p:` tags in its output and remaining 100% backwards-compatible
       with plain untagged drafts:
         * Short pause (`0.15s..0.45s`) after fake period or filler -> remove fake period / merge clause
         * Long pause (`0.80s..1.80s`) between independent clauses -> insert clean sentence period `。`
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import soundfile as sf

PUNCT_STRIP_RE = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()—…\-]+")
ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def strip_punct_norm(text: str) -> str:
    return PUNCT_STRIP_RE.sub("", text).lower()


def extract_ascii_words(text: str) -> List[str]:
    return [w.lower() for w in ASCII_WORD_RE.findall(text)]


def restore_punctuation_verified(texts: List[str], batch_size: int = 64) -> List[str]:
    """Adds natural Chinese punctuation with `Qwen/Qwen3-8B` while enforcing 100% verbatim equality."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    model_id = "Qwen/Qwen3-8B"
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    sys_prompt = (
        "你是语音转写标点恢复助手。给下面这段无标点的中英混读口语转写补上自然的中文标点（，。？！）。\n"
        "铁律：绝对不要增删、改写、纠错或翻译任何一个汉字或英文单词！只允许插入标点符号，直接输出加标点后的句子。"
    )

    out_texts = list(texts)
    verified = 0
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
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
            cand = tok.decode(gen[j, inp_len:], skip_special_tokens=True).strip().splitlines()[0].strip()
            # Accept ONLY if zero characters/English words changed!
            if cand and strip_punct_norm(cand) == strip_punct_norm(raw):
                out_texts[start + j] = cand
                verified += 1
            else:
                # Safe fallback: keep verbatim raw text with terminal period
                out_texts[start + j] = raw if raw.endswith(("。", "？", "！", ".", "?", "!")) else f"{raw}。"

    del model
    torch.cuda.empty_cache()
    print(
        f"[Wave14 Punct] Verbatim-verified punctuation on {verified}/{len(texts)} ASCEND clips "
        f"({100.0*verified/max(1,len(texts)):.1f}%) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out_texts


def build_ascend_audio(out_dir: Path, max_train: int, max_eval: int, skip_punct_llm: bool) -> Tuple[Path, Path]:
    from datasets import Audio, load_dataset
    import librosa

    train_wav_dir = out_dir / "train_wavs"
    eval_wav_dir = out_dir / "eval_wavs"
    train_wav_dir.mkdir(parents=True, exist_ok=True)
    eval_wav_dir.mkdir(parents=True, exist_ok=True)

    def collect_split(split_name: str, limit: int, wav_dir: Path, prefix: str) -> List[Dict]:
        t0 = time.perf_counter()
        ds = load_dataset("CAiRE/ASCEND", split=split_name).cast_column("audio", Audio(decode=False))
        rows: List[Dict] = []
        for idx, ex in enumerate(ds):
            if len(rows) >= limit:
                break
            lang = str(ex.get("language", "")).strip().lower()
            if lang != "mixed":
                continue
            dur = float(ex.get("duration", 0.0))
            if dur < 1.2 or dur > 18.0:
                continue
            text = str(ex.get("transcription", "")).strip()
            en_words = extract_ascii_words(text)
            if not text or not en_words or len(text) < 4 or len(text) > 120:
                continue
            # Filter out bracketed noise annotations like `[UNK]` or `<noise>`
            if "[" in text or "]" in text or "<" in text or ">" in text:
                continue
            wp = wav_dir / f"{prefix}_{len(rows):04d}.wav"
            if not (wp.is_file() and wp.stat().st_size > 1000):
                aud = ex["audio"]
                raw_bytes = aud.get("bytes")
                if raw_bytes is not None:
                    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                else:
                    wav, sr = sf.read(aud["path"], dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != 16000:
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
                sf.write(str(wp), wav, 16000)
            rows.append(
                {
                    "id": f"{prefix}_{len(rows):04d}",
                    "audio_path": str(wp),
                    "raw_text": text,
                    "en_targets": list(dict.fromkeys(en_words)),
                    "lang": "Chinese",
                    "bias_terms": [],
                    "no_teacher_kl": True,
                    "duration": round(dur, 2),
                    "source": f"CAiRE/ASCEND:{split_name}",
                }
            )
        print(
            f"[Wave14 ASCEND] Extracted {len(rows)} real human mixed clips from {split_name} in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        return rows

    train_rows = collect_split("train", max_train, train_wav_dir, "ascend_tr")
    eval_rows = collect_split("test", max_eval, eval_wav_dir, "ascend_ev")

    if not skip_punct_llm and train_rows:
        puncted = restore_punctuation_verified([r["raw_text"] for r in train_rows])
        for r, ptxt in zip(train_rows, puncted):
            r["raw_text_unpunct"] = r["raw_text"]
            r["raw_text"] = ptxt

    train_manifest = out_dir / "train_manifest.jsonl"
    eval_manifest = out_dir / "eval_manifest.jsonl"
    train_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    eval_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")
    return train_manifest, eval_manifest


# ---------------------------------------------------------------------------
# Cross-Pass Acoustic Pause Metadata (`<p:0.25s>` vs `<p:1.10s>`) Deliver Data
# ---------------------------------------------------------------------------

SHORT_PAUSE_PAIRS: List[Tuple[str, str]] = [
    ("在提升每个特定字体的问题的时候。<p:0.25s>我觉得这个代码需要写得非常小心。", "在提升每个特定字体的问题的时候，我觉得这个代码需要写得非常小心。"),
    ("我们目前这套端侧语音方案。<p:0.20s>从长期维护来看肯定是对的。", "我们目前这套端侧语音方案，从长期维护来看肯定是对的。"),
    ("如果我们在训练的时候。<p:0.30s>给动作前缀加上六倍权重就不会漂移了。", "如果我们在训练的时候给动作前缀加上六倍权重，就不会漂移了。"),
    ("这个离线模型在M5 Pro上。<p:0.22s>单句解码只需要不到一百毫秒。", "这个离线模型在M5 Pro上单句解码只需要不到一百毫秒。"),
    ("论文里面我觉得也需要。<p:0.35s>把语音协议和测试方法一并写进去。", "论文里面我觉得也需要把语音协议和测试方法一并写进去。"),
    ("先把当前分支合并到main。<p:0.28s>确认没有冲突再准备发版。", "先把当前分支合并到main，确认没有冲突再准备发版。"),
    ("刚才我测了一下新的量化权重。<p:0.32s>感觉整体流畅度确实提升了不少。", "刚才我测了一下新的量化权重，感觉整体流畅度确实提升了不少。"),
    ("这个地方不要直接写死规则。<p:0.25s>最好通过数据驱动让模型自己学会。", "这个地方不要直接写死规则，最好通过数据驱动让模型自己学会。"),
    ("每次训练完导出权重之后。<p:0.18s>必须第一时间同步到私有仓库里。", "每次训练完导出权重之后，必须第一时间同步到私有仓库里。"),
    ("其实这个报错不是因为内存不够。<p:0.30s>而是因为键名前缀没有对齐。", "其实这个报错不是因为内存不够，而是因为键名前缀没有对齐。"),
    ("你需要先<p:0.25s>呃<p:0.20s>把测试环境重启一下再看日志。", "你需要先把测试环境重启一下再看日志。"),
    ("这个方案<p:0.30s>嗯<p:0.22s>在弱网环境下也能稳定运行。", "这个方案在弱网环境下也能稳定运行。"),
    ("我们打算<p:0.18s>就是<p:0.25s>把旧的脚手架逐步退休掉。", "我们打算把旧的脚手架逐步退休掉。"),
    ("端侧语音识别<p:0.28s>最大的优势就是零网络延迟和完全隐私。", "端侧语音识别最大的优势就是零网络延迟和完全隐私。"),
]

LONG_PAUSE_PAIRS: List[Tuple[str, str]] = [
    ("我们今天先把客户端打包测完<p:1.10s>明天上午再一起过发布清单", "我们今天先把客户端打包测完。明天上午再一起过发布清单。"),
    ("这套缓存已经稳定跑了一周<p:0.95s>现在可以放心推到全量环境", "这套缓存已经稳定跑了一周。现在可以放心推到全量环境。"),
    ("刚才的报错我已经定位到了<p:1.25s>是续写词条里多带了一个问号", "刚才的报错我已经定位到了。是续写词条里多带了一个问号。"),
    ("这轮评测的字错率降到了四点四<p:1.05s>我觉得已经完全达到发版标准", "这轮评测的字错率降到了4.4%。我觉得已经完全达到发版标准。"),
    ("先别关这台A100机器<p:0.90s>后面我们还要接着跑一点七B的大模型", "先别关这台A100机器。后面我们还要接着跑1.7B的大模型。"),
    ("新加的快捷键在主流编辑器里都测过了<p:1.30s>没有任何冲突问题", "新加的快捷键在主流编辑器里都测过了。没有任何冲突问题。"),
    ("我把最新的对比数据更新进文档了<p:0.85s>你待会儿有空可以顺手看一下", "我把最新的对比数据更新进文档了。你待会儿有空可以顺手看一下。"),
    ("本地模型加载只要七十毫秒<p:1.15s>比走云端接口快了一个数量级", "本地模型加载只要70毫秒。比走云端接口快了一个数量级。"),
    ("这次改版同步更新了中英文说明<p:0.92s>官网页面也已经验证通过", "这次改版同步更新了中英文说明。官网页面也已经验证通过。"),
    ("上午先处理线上反馈的几个小问题<p:1.40s>下午集中精力推进移动端适配", "上午先处理线上反馈的几个小问题。下午集中精力推进移动端适配。"),
]

HELD_OUT_PAUSE_EVAL: List[Dict] = [
    {
        "id": "pause_01_short_fake_period",
        "draft": "我们在做端侧量化对齐的时候。<p:0.22s>一定要保持在四比特流形内部更新。",
        "must_not": ["。<p:", "<p:", "的时候。"],
        "must": ["的时候，", "流形内部更新"],
    },
    {
        "id": "pause_02_short_mid_filler",
        "draft": "这个新的词典索引<p:0.25s>呃<p:0.18s>打开速度不到一毫秒。",
        "must_not": ["<p:", "呃"],
        "must": ["这个新的词典索引", "不到一毫秒"],
    },
    {
        "id": "pause_03_long_split",
        "draft": "今天下午先把接口联调收尾<p:1.15s>晚上我们再一起做灰度验证",
        "must_not": ["<p:"],
        "must": ["收尾。", "灰度验证"],
    },
    {
        "id": "pause_04_long_split_bilingual",
        "draft": "这一轮training已经跑完了<p:1.05s>我马上去看最新的eval报告",
        "must_not": ["<p:"],
        "must": ["training", "eval", "。"],
    },
    {
        "id": "pause_05_short_keep_english",
        "draft": "直接通过4-bit进行<p:0.20s>training效果其实特别好。",
        "must_not": ["<p:"],
        "must": ["4-bit", "training"],
    },
    {
        "id": "pause_06_multi_pause",
        "draft": "这个feature<p:0.24s>逻辑其实很简单<p:1.20s>不过上线前还是要跑完单测",
        "must_not": ["<p:"],
        "must": ["feature", "很简单。", "跑完单测"],
    },
]


def build_pause_deliver(seed: int) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    prevs = [
        "",
        "",
        "我们今天先把核心主线流程梳理清楚。",
        "这台机器的显存目前非常充裕。",
        "刚才那版权重已经同步到私有仓库里了。",
    ]
    rows: List[Dict] = []

    # 1,400 short-pause fake-period / filler cleanup pairs (varied pause values 0.15s..0.45s)
    for i in range(1400):
        raw_d, clean = SHORT_PAUSE_PAIRS[i % len(SHORT_PAUSE_PAIRS)]
        d = re.sub(r"<p:[0-9.]+s>", lambda _: f"<p:{rng.uniform(0.15, 0.45):.2f}s>", raw_d)
        rows.append(
            {
                "category": "w14_pause_short_merge",
                "prev": prevs[i % len(prevs)],
                "terms": [],
                "draft": d,
                "target": f"[APPEND]{clean}",
            }
        )

    # 1,000 long-pause true sentence-boundary pairs (varied pause values 0.80s..1.80s)
    for i in range(1000):
        raw_d, clean = LONG_PAUSE_PAIRS[i % len(LONG_PAUSE_PAIRS)]
        d = re.sub(r"<p:[0-9.]+s>", lambda _: f"<p:{rng.uniform(0.80, 1.80):.2f}s>", raw_d)
        rows.append(
            {
                "category": "w14_pause_long_split",
                "prev": prevs[i % len(prevs)],
                "terms": [],
                "draft": d,
                "target": f"[APPEND]{clean}",
            }
        )

    rng.shuffle(rows)
    return rows, HELD_OUT_PAUSE_EVAL


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Wave 14 Real-Human ASCEND + Acoustic Pause Metadata")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/chime_asr"))
    ap.add_argument("--max-ascend-train", type=int, default=1600)
    ap.add_argument("--max-ascend-eval", type=int, default=50)
    ap.add_argument("--skip-punct-llm", action="store_true")
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    out_audio_dir = args.work_dir / "wave14_ascend_audio"
    out_audio_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build Real-Human ASCEND audio manifests
    asc_train, asc_eval = build_ascend_audio(
        out_audio_dir, args.max_ascend_train, args.max_ascend_eval, args.skip_punct_llm
    )

    # Combine Wave 13 combined audio (Wave 8 + Wave 11 + 2x Wave 13 CodeSwitch) + Wave 14 Real Human ASCEND!
    combined_audio: List[str] = []
    w13_comb = args.work_dir / "wave13_combined_audio_manifest.jsonl"
    if w13_comb.is_file():
        combined_audio.extend(ln for ln in w13_comb.read_text(encoding="utf-8").splitlines() if ln.strip())
    asc_lines = [ln for ln in asc_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
    combined_audio.extend(asc_lines)
    comb_audio_path = args.work_dir / "wave14_combined_audio_manifest.jsonl"
    comb_audio_path.write_text("\n".join(combined_audio) + "\n", encoding="utf-8")
    print(
        f"[Wave14 Audio] Combined manifest = {len(combined_audio)} clips (ASCEND real human={len(asc_lines)}) "
        f"-> {comb_audio_path} (eval={asc_eval})",
        flush=True,
    )

    # 2. Build Pause-Metadata Deliver data & combine with Wave 13 combined deliver
    pause_rows, pause_eval = build_pause_deliver(args.seed)
    pause_path = args.work_dir / "wave14_pause_deliver.jsonl"
    pause_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pause_rows) + "\n", encoding="utf-8")
    (args.work_dir / "wave14_pause_eval.json").write_text(
        json.dumps(pause_eval, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    comb_deliv: List[str] = []
    w13_deliv = args.work_dir / "wave13_combined_deliver.jsonl"
    if w13_deliv.is_file():
        comb_deliv.extend(ln for ln in w13_deliv.read_text(encoding="utf-8").splitlines() if ln.strip())
    comb_deliv.extend(json.dumps(r, ensure_ascii=False) for r in pause_rows)
    comb_deliv_path = args.work_dir / "wave14_combined_deliver.jsonl"
    comb_deliv_path.write_text("\n".join(comb_deliv) + "\n", encoding="utf-8")
    print(
        f"[Wave14 Deliver] Wrote {len(pause_rows)} pause rows -> combined={len(comb_deliv)} -> {comb_deliv_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
