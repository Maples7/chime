#!/usr/bin/env python3
"""
Chime Wave 8 Bilingual Technical Audio Factory (CPU-only async Edge-TTS, 0 GPU VRAM).

Synthesizes natural Chinese-English code-switched technical dictation audio clips across 8 diverse
Mandarin neural voices (`Xiaoxiao`, `Yunxi`, `Yunjian`, `Xiaoyi`, `Yunyang`, `Xiaobei`, `Xiaoni`,
`Yunxia`) covering high-value developer / AI / systems vocabulary that 0.6B acoustic encoders
frequently mishear (`Deliver`, `LoRA`, `QAT`, `MLX`, `Typst`, `arXiv`, `StreamCache`, `Wave 6`,
`v0.20.0`, `GitHub Pages`, `if else`, `building block`, `tokenizer`, `Fn`, `Backspace`, ...).

Produces:
  - `/content/chime_asr/wave8_bilingual_audio/train_manifest.jsonl` (~2,400 train clips)
  - `/content/chime_asr/wave8_bilingual_audio/eval_manifest.jsonl` (30 strictly disjoint eval clips)
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import edge_tts
import librosa
import numpy as np
import soundfile as sf

VOICES = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-liaoning-XiaobeiNeural",
    "zh-CN-shaanxi-XiaoniNeural",
    "zh-CN-YunxiaNeural",
]

RATES = ["-8%", "+0%", "+0%", "+8%", "+15%"]

TECH_ENTITIES = [
    "Deliver", "Chime Deliver Protocol", "LoRA", "QAT", "PTQ", "MLX", "Metal", "Apple Silicon",
    "Qwen3-ASR", "Qwen3-8B", "StreamCache", "LocalAgreement", "SOUP-50", "SNLM", "EAGLE-1L",
    "SmartPunct", "Pull Request", "GitHub Release", "GitHub Pages", "Typst", "arXiv",
    "Rust", "Swift", "Cargo", "Clippy", "FFI", "XPC", "IMK", "CoreAudio", "AVAudioEngine",
    "Fn", "Backspace", "Esc", "A100", "M4 Max", "M5 Pro", "Wave 6", "Wave 7", "v0.20.0",
    "4-bit", "8-bit", "Group-64", "FP16", "BF16", "SDPA", "KvCache", "RoPE", "RMSNorm",
    "building block", "if else", "tokenizer", "pre_tokenize", "BPE", "JSONL", "SQLite",
    "benchmark", "latency", "throughput", "staging", "prod", "rollback", "deploy", "fallback",
    "cache", "timeout", "daemon", "subprocess", "mmap", "notarytool", "Gatekeeper",
    "Speculative Decoding", "Prompt-Lookup", "ITN", "CER", "WER", "RTF", "MRR",
]

TEMPLATES = [
    "今天我们重点优化一下{a}和{b}之间的协同延迟。",
    "刚才在{a}上实测了一遍，{b}的整体表现比预期稳很多。",
    "我觉得这个{a}协议的设计非常干净，特别是配合{b}之后。",
    "在写{a}模块的时候，尽量抽成一个个小的{b}，避免代码里堆满逻辑判断。",
    "发版之前一定要先跑完{a}的端到端测试，再确认{b}没有回归。",
    "我们把{a}的改动合并进main分支后，记得把{b}也同步更新一下。",
    "这轮训练里{a}的指标已经降到历史最低了，接下来重点打磨{b}。",
    "在{a}环境下冷启动加载只需要几十毫秒，{b}的内存占用也控制得很好。",
    "你可以先用{a}生成一批高质量对比样本，再交给{b}做联合微调。",
    "论文里应该把{a}和{b}的完整消融实验都加进去，读者一看就明白。",
    "如果{a}在长语音场景下出现回声，优先检查一下{b}的上下文隔离。",
    "把{a}升级到最新版本之后，{b}的流式预览明显跟手了不少。",
    "我们在{a}里发现了一个隐藏很久的bug，修完之后{b}的速度直接翻倍。",
    "接下来五个小时可以继续在{a}上跑实验，同时把{b}的文档整理出来。",
    "相比传统规则方案，直接把{a}和{b}写进模型权重泛化能力强太多了。",
    "不要跳过{a}的模拟量化评测，不然上线后{b}的边界情况很难第一时间发现。",
    "按住{a}说话的时候，系统会自动从当前文档里提取{b}这类高频专词。",
    "这个版本里{a}已经完全离线运行了，结合{b}可以做到零云端依赖。",
    "刚才排查线上日志发现，{a}的波动主要是因为{b}没有复用缓存。",
    "我们可以在{a}的基础上叠加{b}，看看能不能把延迟再压低一倍。",
    "从长期维护的角度看，把{a}拆成独立组件并在配置里引用{b}扩展性最好。",
    "实测显示开启{a}之后，{b}在15秒长语音上的收尾速度提升了两倍多。",
    "这次更新同步发布了{a}安装包和{b}离线模型压缩包。",
    "你觉得除了{a}之外，还有哪些关于{b}的边界场景值得放进评测集？",
]

DISJOINT_EVAL_SENTENCES: List[Tuple[str, List[str]]] = [
    ("尤其是整个Deliver协议的部分，以及如何利用这个协议去生成数据和测试。", ["Deliver"]),
    ("最好是一个个小的building block，然后在各个配置文件里引用对应的building block。", ["building block"]),
    ("同时不会充斥很多if else，甚至不需要在代码里了解当下正在处理哪一个字体。", ["if else"]),
    ("我们顺便修了一个隐藏很久的tokenizer bug，就是中文在pre_tokenize时被拆成单字。", ["tokenizer", "pre_tokenize"]),
    ("在M4 Max和M5 Pro上实测Qwen3-ASR的4-bit量化模型，冷加载只要61毫秒。", ["M4 Max", "M5 Pro", "Qwen3-ASR", "4-bit"]),
    ("通过StreamCache复用和LocalAgreement前缀缓存，长语音松手加速了两倍多。", ["StreamCache", "LocalAgreement"]),
    ("现在把Chime Deliver Protocol和Wave 6的完整消融实验整理好发到GitHub Pages上。", ["Chime Deliver Protocol", "Wave 6", "GitHub Pages"]),
    ("论文用Typst编译成PDF之后，同步更新arXiv源码包并检查每一页的矢量图排版。", ["Typst", "arXiv"]),
    ("我们在A100上跑了三千步LoRA加八百步Group-64联合QAT，彻底消除了PTQ掉点。", ["A100", "LoRA", "Group-64", "QAT", "PTQ"]),
    ("按住Fn键说一段长话，松手后通过Prompt-Lookup Speculative Decoding瞬间完成润色。", ["Fn", "Prompt-Lookup", "Speculative Decoding"]),
    ("这个Pull Request已经通过Clippy零警告检查，合并后马上打包v0.20.0发布GitHub Release。", ["Pull Request", "Clippy", "v0.20.0", "GitHub Release"]),
    ("开启Same-Basin SOUP-50权重融合之后，SNLM稀疏输出头和EAGLE-1L续写头全部受益。", ["SOUP-50", "SNLM", "EAGLE-1L"]),
    ("我们把CoreAudio的AVAudioEngine初始化挪到了独立队列，彻底消除了主线程卡顿。", ["CoreAudio", "AVAudioEngine"]),
    ("用Rust写好FFI桥接层之后，Swift侧的IMK输入法通过XPC调用几乎零开销。", ["Rust", "FFI", "Swift", "IMK", "XPC"]),
    ("打包签名完成后先跑notarytool公证，再验证Gatekeeper评估状态是否完全通过。", ["notarytool", "Gatekeeper"]),
    ("相比FP16参考模型，a4e8d4把嵌入层保在8-bit而把解码块压到4-bit，体积缩小三倍。", ["FP16", "8-bit", "4-bit"]),
    ("如果在staging环境复现了timeout或latency抖动，先别急着deploy，准备随时rollback。", ["staging", "timeout", "latency", "deploy", "rollback"]),
    ("本地SQLite词库会自动记录Backspace退格纠错和选中替换，形成零云端闭环学习。", ["SQLite", "Backspace"]),
    ("用BF16和SDPA在Qwen3-8B上批量合成两万条ITN对照数据，吞吐量非常稳定。", ["BF16", "SDPA", "Qwen3-8B", "ITN"]),
    ("我们的benchmark同时评测了FLEURS上的CER、静音回声以及Metal端侧的RTF延迟。", ["benchmark", "CER", "Metal", "RTF"]),
    ("把KvCache改成预分配块之后，28层解码器里的RoPE和RMSNorm流水线效率高了很多。", ["KvCache", "RoPE", "RMSNorm"]),
    ("后台daemon通过独立的subprocess运行语音推理，空闲两分钟自动退出释放显存。", ["daemon", "subprocess"]),
    ("SmartPunct标点预测头复用主干隐藏状态，几乎不增加额外延迟就能补齐问号和逗号。", ["SmartPunct"]),
    ("这一批JSONL训练语料覆盖了中英混排技术术语、多句回滚和强负样本保护。", ["JSONL"]),
    ("在prod线上监控里看到异常告警时，系统会自动触发fallback降级逻辑确保可用性。", ["prod", "fallback"]),
    ("按Esc可以随时取消当前录音，不会影响前面已经提交到编辑器里的任何文本。", ["Esc"]),
    ("如果BPE词表把低频外语字符无损裁剪到十二万，模型体积还能再省五十多兆。", ["BPE"]),
    ("这次Wave 7实验重点验证动作前缀加权和语境感知ITN对端侧小模型的真实收益。", ["Wave 7", "ITN"]),
    ("使用mmap零拷贝加载基础词典后，首帧候选在不到一毫秒内就能立刻弹出。", ["mmap"]),
    ("这套纯Rust的MLX推理引擎让整套输入法在苹果芯片上实现了极致的throughput和隐私安全。", ["Rust", "MLX", "throughput"]),
]


async def synth_one(
    sem: asyncio.Semaphore,
    text: str,
    voice: str,
    rate: str,
    out_wav: Path,
) -> Tuple[bool, float]:
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                mp3_buf = bytearray()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        mp3_buf.extend(chunk["data"])
                if len(mp3_buf) < 800:
                    continue
                y, sr = librosa.load(io.BytesIO(bytes(mp3_buf)), sr=16000, mono=True)
                if len(y) < 4000 or len(y) > 16000 * 18:
                    return False, 0.0
                sf.write(str(out_wav), y.astype(np.float32), 16000, subtype="PCM_16")
                return True, len(y) / 16000.0
            except Exception:
                await asyncio.sleep(0.4 * (attempt + 1))
        return False, 0.0


async def run_all(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    out_dir: Path = args.out_dir
    train_wav_dir = out_dir / "train_wavs"
    eval_wav_dir = out_dir / "eval_wavs"
    train_wav_dir.mkdir(parents=True, exist_ok=True)
    eval_wav_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.perf_counter()

    # 1. Build 30 strictly disjoint bilingual technical eval clips first
    eval_records: List[Dict] = []
    eval_tasks = []
    for idx, (text, terms) in enumerate(DISJOINT_EVAL_SENTENCES):
        voice = VOICES[idx % len(VOICES)]
        rate = "+0%"
        wav_path = eval_wav_dir / f"eval_tech_{idx:03d}.wav"
        eval_tasks.append((idx, text, terms, voice, rate, wav_path))

    async def do_eval(item):
        idx, text, terms, voice, rate, wav_path = item
        if wav_path.is_file() and wav_path.stat().st_size > 4000:
            info = sf.info(str(wav_path))
            return {"audio_path": str(wav_path), "raw_text": text, "bias_terms": terms, "lang": "Chinese", "dur": info.duration}
        ok, dur = await synth_one(sem, text, voice, rate, wav_path)
        if ok:
            return {"audio_path": str(wav_path), "raw_text": text, "bias_terms": terms, "lang": "Chinese", "dur": round(dur, 2)}
        return None

    eval_res = await asyncio.gather(*(do_eval(it) for it in eval_tasks))
    eval_records = [r for r in eval_res if r is not None]
    (out_dir / "eval_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_records) + "\n",
        encoding="utf-8",
    )
    print(f"[Wave8 Audio] Synthesized eval set: {len(eval_records)}/30 ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Build N diverse bilingual technical train clips
    train_items = []
    seen = set()
    while len(train_items) < args.n_train:
        a, b = rng.sample(TECH_ENTITIES, 2)
        tmpl = rng.choice(TEMPLATES)
        text = tmpl.format(a=a, b=b)
        if text in seen:
            continue
        seen.add(text)
        idx = len(train_items)
        voice = rng.choice(VOICES)
        rate = rng.choice(RATES)
        wav_path = train_wav_dir / f"train_tech_{idx:05d}.wav"
        train_items.append((idx, text, [a, b], voice, rate, wav_path))

    train_records: List[Dict] = []
    chunk_size = 100
    for c_start in range(0, len(train_items), chunk_size):
        chunk = train_items[c_start : c_start + chunk_size]

        async def do_train(item):
            idx, text, terms, voice, rate, wav_path = item
            if wav_path.is_file() and wav_path.stat().st_size > 4000:
                info = sf.info(str(wav_path))
                return {"audio_path": str(wav_path), "raw_text": text, "bias_terms": terms, "lang": "Chinese", "dur": round(info.duration, 2)}
            ok, dur = await synth_one(sem, text, voice, rate, wav_path)
            if ok:
                return {"audio_path": str(wav_path), "raw_text": text, "bias_terms": terms, "lang": "Chinese", "dur": round(dur, 2)}
            return None

        res = await asyncio.gather(*(do_train(it) for it in chunk))
        train_records.extend(r for r in res if r is not None)
        if (c_start + chunk_size) % 400 == 0 or c_start + chunk_size >= len(train_items):
            print(
                f"[Wave8 Audio] Train progress: {len(train_records)}/{args.n_train} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    (out_dir / "train_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_records) + "\n",
        encoding="utf-8",
    )
    print(
        f"WAVE8_AUDIO_COMPLETE train={len(train_records)} eval={len(eval_records)} elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/chime_asr/wave8_bilingual_audio"))
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261131)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
