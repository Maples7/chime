#!/usr/bin/env python3
"""
Chime P3 Wave 2 Data Builder (CPU + Network only, runs in parallel while Wave 1 trains).

Synthesizes a diverse, strictly faithful spoken-to-written bilingual dataset using multi-voice
neural TTS (`edge-tts`) covering:
  1. Spoken hesitation fillers & discourse hedges (`那个`, `就是`, `嗯`, `呃`, `然后`, `um`, `uh`)
  2. Contrastive NEGATIVES where `那个`/`这个`/`就是`/`其实` are semantic and MUST be preserved
  3. Spoken thinking backtracks & self-corrections (`如果，比如说是...`, `周三，哦不对周四`, `古籍，古籍字`)
  4. Spoken ITN & technical ZH+EN bilingual dictation (`P0到P2`, `A100`, `0.19.2`, `苹方`, `生僻字`, `CDN`, `decouple`, `Unicode`)
  5. Short spoken filler snippets (`嗯`, `呃`, `那个`, `就是`, `然后`) for waveform-splicing into real human AISHELL/FLEURS audio
  6. Disjoint held-out Spoken->Written evaluation suite (strictly unseen templates)

All outputs are saved under `/content/chime_asr/wave2_data/` as 16 kHz mono float32 WAVs + `manifest.jsonl`.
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

ZH_VOICES = [
    "zh-CN-YunxiNeural",
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunyangNeural",
    "zh-TW-HsiaoChenNeural",
]

EN_VOICES = [
    "en-US-AndrewMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
]

RATES = ["-8%", "+0%", "+6%", "+12%"]

# (spoken_for_tts, raw_text, written_text, bias_terms, lang, category)
SampleTuple = Tuple[str, str, str, List[str], str, str]


def build_train_samples() -> List[SampleTuple]:
    rng = random.Random(20261129)
    samples: List[SampleTuple] = []

    # 1. Combinatorial Spoken Fillers & Hedges -> Clean Written (180+ diverse utterances)
    subjects = [
        "我觉得这版输入法", "现在这个离线语音模型", "我们这套端侧推理引擎",
        "最新的量化版本", "这个流式缓存机制", "苹果芯片上的Metal后端",
        "这次的代码重构", "新的依赖解耦方案", "这个四通道更新器",
        "我们的双风格微调模型", "这个上下文偏置功能", "本地词库和神经网络",
    ]
    fillers_mid = ["那个，", "就是，", "嗯，", "呃，", "怎么说呢，", "就是说，", "然后，"]
    predicates = [
        ("速度已经非常快了，可以发布了。", "速度已经非常快了，可以发布了。", []),
        ("整体质量足够高，可以直接上线。", "整体质量足够高，可以直接上线。", []),
        ("延迟降低了一半以上，体验流畅很多。", "延迟降低了一半以上，体验流畅很多。", []),
        ("把模型和输入法decouple之后，升级体积能降到二十兆。", "把模型和输入法decouple之后，升级体积能降到20MB。", ["decouple"]),
        ("在CDN上的分发速度很稳定，不会拖慢下载。", "在CDN上的分发速度很稳定，不会拖慢下载。", ["CDN"]),
        ("对Unicode扩展区的生僻字支持非常完整。", "对Unicode扩展区的生僻字支持非常完整。", ["Unicode", "生僻字"]),
        ("会自动触发苹方字体的回退机制，不会显示方框。", "会自动触发苹方字体的回退机制，不会显示方框。", ["苹方", "回退机制"]),
        ("可以把口语里的废话和改口自动清理干净。", "可以把口语里的废话和改口自动清理干净。", []),
        ("完全离线运行，不需要把任何音频上传到云端。", "完全离线运行，不需要把任何音频上传到云端。", []),
        ("能准确识别Pull Request和GitHub上的技术术语。", "能准确识别Pull Request和GitHub上的技术术语。", ["Pull Request", "GitHub"]),
    ]
    openers = ["那", "呃，", "嗯，", "其实，", "就是，", "那个，", ""]

    for _ in range(180):
        op = rng.choice(openers)
        sub = rng.choice(subjects)
        fm = rng.choice(fillers_mid)
        pred_raw, pred_written, terms = rng.choice(predicates)
        spoken = f"{op}{sub}，{fm}{pred_raw}"
        raw = spoken
        written = f"{sub}{pred_written}" if not pred_written.startswith("，") else f"{sub}{pred_written}"
        samples.append((spoken, raw, written, terms, "Chinese", "filler"))

    # 2. Contrastive NEGATIVES: semantic `那个` / `这个` / `就是` / `其实` MUST BE PRESERVED!
    contrastive = [
        ("我非常喜欢那个方案，就是昨天评审会上讨论的那个。", ["评审会"]),
        ("其实这并不是模型本身的问题，而是缓存失效逻辑的边界条件。", ["缓存"]),
        ("这个功能必须保留，那个旧接口可以下个版本再删。", []),
        ("我说的那个词儿是decouple，不是disciple。", ["decouple", "disciple"]),
        ("其实就是因为词表把低频英文词剪掉了，才导致识别退步。", []),
        ("那如果A100申请不到，我们就先用L4跑一个小实验。", ["A100", "L4"]),
        ("我觉得那个版本在M5 Pro上的延迟表现是最好的。", ["M5 Pro"]),
        ("就是这个原因，所以我们决定把基础模型和App拆分开。", ["App"]),
        ("你看一下那个日志文件，里面记录了每一步的loss和CER。", ["loss", "CER"]),
        ("这个字在苹方字体里没有，但是系统回退到那个扩展字体就能显示。", ["苹方"]),
        ("其实只要把左填充的掩码修好，收敛速度立刻就能提上来。", []),
        ("那个参数不能调太大，否则会把声学编码器的权重打散。", []),
        ("我刚才说的就是这个意思，以后尽量用端到端训练替代零散规则。", []),
        ("那天的会议纪要已经同步到GitHub仓库里了。", ["GitHub"]),
        ("如果用户选了原始转写，就把那个口语原样保留下来。", []),
        ("这个判断条件其实很关键，不能随便去掉。", []),
        ("我们要对比的是那个20层模型和原版28层模型的真实CER。", ["CER"]),
        ("其实就是把热更新通道分成App、基础模型、扩展词包和语音模型四个部分。", ["App"]),
        ("那个按钮放在偏好设置的语音输入页面最合适。", []),
        ("我说的就是刚才测试的那句话，不要把引号里的那个删掉。", []),
    ]
    for text, terms in contrastive:
        # Include each contrastive example twice across different voices to enforce strong preservation.
        for _ in range(3):
            samples.append((text, text, text, terms, "Chinese", "contrastive_keep"))

    # 3. Spoken Thinking Backtracks & Self-Corrections (150+ diverse utterances)
    backtrack_templates = [
        # False-start introducer (`如果，比如说是` -> `比如说是`)
        (
            "如果遇到{a}未收录的极生僻字，如果，比如说是{b}，系统不会显示乱码，而是触发回退机制。",
            "如果遇到{a}未收录的极生僻字，比如说是{b}，系统不会显示乱码，而是触发回退机制。",
            ["苹方", "Unicode", "生僻字", "回退机制"],
        ),
        (
            "关于这个{a}的优化，如果，比如说我们先把{b}做完，再看下一步效果。",
            "关于这个{a}的优化，比如说我们先把{b}做完，再看下一步效果。",
            [],
        ),
        # Cross-comma prefix restart (`古籍，古籍字` -> `古籍字`)
        (
            "这种大量的{a}，{a}{b}，在排版引擎里都需要专门做字体回退处理。",
            "这种大量的{a}{b}，在排版引擎里都需要专门做字体回退处理。",
            ["排版引擎"],
        ),
        (
            "我们在排查{a}，{a}{b}的时候，发现是缓存前缀被静音幻觉污染了。",
            "我们在排查{a}{b}的时候，发现是缓存前缀被静音幻觉污染了。",
            [],
        ),
        # Explicit correction (`不是A，是B` / `A，哦不对，B` / `A，算了直接B`)
        (
            "我们明天下午{a}，哦不对，{b}在三号会议室开产品评审会。",
            "我们明天下午{b}在三号会议室开产品评审会。",
            [],
        ),
        (
            "把{a}，不对，把{b}都先合并到main分支，然后跑一遍完整测试。",
            "把{b}都先合并到main分支，然后跑一遍完整测试。",
            ["main"],
        ),
        (
            "这个Bug是在{a}，呃不是，是在{b}里面触发的。",
            "这个Bug是在{b}里面触发的。",
            ["Bug"],
        ),
        (
            "先申请一张{a}，算了直接申请{b}来跑全量蒸馏吧。",
            "直接申请{b}来跑全量蒸馏吧。",
            ["A100", "H100", "G4"],
        ),
        (
            "这个版本号写成{a}，哦不，应该改成{b}再发布。",
            "这个版本号应该改成{b}再发布。",
            [],
        ),
        (
            "我们一开始打算写一堆{a}，后来觉得，还是直接用{b}端到端解决更彻底。",
            "我们一开始打算写一堆{a}，后来觉得还是直接用{b}端到端解决更彻底。",
            [],
        ),
    ]
    bt_fillers = [
        ("苹方字符集", "Unicode扩展B、C、D、E、F、G"),
        ("基础词库", "CJK扩展区生僻字"),
        ("延迟问题", "P0到P2"),
        ("模型剪枝", "20层蒸馏方案"),
        ("古籍", "字"),
        ("语音", "流式解码器"),
        ("字体", "回退机制"),
        ("模型", "量化权重"),
        ("两点", "三点半"),
        ("周三", "周四"),
        ("P0到P1", "P0到P2"),
        ("十二层模型", "二十层模型"),
        ("前端Swift层", "后端Rust解码器"),
        ("词表裁剪", "左填充掩码"),
        ("T4", "A100"),
        ("G4", "H100"),
        ("零点一九点一", "0.19.2"),
        ("一点零", "0.20.0"),
        ("零散的文本规则", "端到端书面语微调模型"),
        ("临时补丁", "四通道解耦更新架构"),
    ]
    for idx in range(150):
        tmpl_s, tmpl_w, terms = backtrack_templates[idx % len(backtrack_templates)]
        a, b = bt_fillers[(idx * 3 + (idx // 10)) % len(bt_fillers)]
        # Keep slot semantics natural per template family
        t_idx = idx % len(backtrack_templates)
        if t_idx == 0:
            a, b = rng.choice([("苹方字符集", "Unicode扩展B、C、D、E、F、G"), ("默认系统字体", "Unicode扩展区古籍生僻字"), ("常用汉字表", "人名地名里的极生僻字")])
        elif t_idx == 1:
            a, b = rng.choice([("端侧推理速度", "P0到P2"), ("语音后处理", "双风格微调"), ("安装包体积", "四通道解耦")])
        elif t_idx in (2, 3):
            a, b = rng.choice([("古籍", "字"), ("回退", "机制"), ("输入", "法引擎"), ("模型", "量化包"), ("解码", "前缀缓存"), ("字体", "渲染链路")])
        elif t_idx == 4:
            a, b = rng.choice([("两点", "三点半"), ("周三", "周四"), ("上午十点", "下午两点"), ("明天", "后天")])
        elif t_idx == 5:
            a, b = rng.choice([("P0到P1", "P0到P2"), ("旧分支", "新的解耦分支"), ("前两个PR", "这三个PR")])
        elif t_idx == 6:
            a, b = rng.choice([("前端Swift层", "后端Rust解码器"), ("音频采集模块", "流式缓存层"), ("词表映射", "左填充掩码")])
        elif t_idx == 7:
            a, b = rng.choice([("L4", "A100"), ("G4", "H100"), ("T4", "A100")])
        elif t_idx == 8:
            a, b = rng.choice([("零点一九点一", "0.19.2"), ("零点一八点零", "0.20.0"), ("一点零", "1.1.0")])
        else:
            a, b = rng.choice([("文本规则", "端到端语音模型"), ("手动脚本", "自动化流水线"), ("临时补丁", "架构级重构")])
        spoken = tmpl_s.format(a=a, b=b)
        written = tmpl_w.format(a=a, b=b)
        samples.append((spoken, spoken, written, terms, "Chinese", "self_correction"))

    # 4. Spoken ITN + Bilingual Technical Dictation + Context Biasing (140 utterances)
    itn_pairs = [
        ("可以把P零到P二都先做了，如果能申请到G四或者A一百就并行跑P三。", "可以把P0到P2都先做了，如果能申请到G4或者A100就并行跑P3。", ["P0", "P2", "G4", "A100", "P3"]),
        ("如果使用H一百或者G五，比A一百大概会快一点八倍到两点五倍。", "如果使用H100或者G5，比A100大概会快1.8倍到2.5倍。", ["H100", "G5", "A100"]),
        ("我们准备发布零点一九点二版本，安装包体积从一百九十四兆降到了四十四兆。", "我们准备发布0.19.2版本，安装包体积从194MB降到了44MB。", ["0.19.2"]),
        ("现在CDN上新有的这些字体才保留，不在列表里的旧字体都挪掉。", "现在CDN上新有的这些字体才保留，不在列表里的旧字体都挪掉。", ["CDN"]),
        ("可以把模型和输入法彻底decouple开，各自通过版本号独立升级。", "可以把模型和输入法彻底decouple开，各自通过版本号独立升级。", ["decouple"]),
        ("Qwen3 ASR零点六B经过四比特量化之后，在M五Pro上的RTF只有零点零一三。", "Qwen3-ASR-0.6B经过4-bit量化之后，在M5 Pro上的RTF只有0.013。", ["Qwen3-ASR", "M5 Pro", "RTF"]),
        ("这个BI二十L模型保留了十二万词表，中英文覆盖率达到百分之百。", "这个BI-20L模型保留了120K词表，中英文覆盖率达到100%。", ["BI-20L"]),
        ("请把这个Pull Request合并到main分支，然后跑一遍cargo test和swift test。", "请把这个Pull Request合并到main分支，然后跑一遍cargo test和swift test。", ["Pull Request", "main", "cargo test", "swift test"]),
        ("把SHA二五六校验和Developer ID公证签名都写进releases manifest里。", "把SHA-256校验和Developer ID公证签名都写进releases-manifest里。", ["SHA-256", "Developer ID"]),
        ("测试显示缓存松键延迟是一百零二毫秒，冷解码是一百九十二毫秒，提速一点八八倍。", "测试显示缓存松键延迟是102ms，冷解码是192ms，提速1.88倍。", []),
        ("刚才测试了Disciple、CDN、Unicode和decouple这几个英文词，全部识别准确。", "刚才测试了Disciple、CDN、Unicode和decouple这几个英文词，全部识别准确。", ["Disciple", "CDN", "Unicode", "decouple"]),
        ("今天下午三点半开会，不要把时间三点半转成小数，但版本三点五要转成数字。", "今天下午三点半开会，不要把时间三点半转成小数，但版本3.5要转成数字。", []),
        ("我们需要把Group六十四的QAT和BF十六蒸馏结合起来，确保无损压缩。", "我们需要把Group-64的QAT和BF16蒸馏结合起来，确保无损压缩。", ["Group-64", "QAT", "BF16"]),
        ("MLX Metal后端在macOS十四点零以上的Apple Silicon设备上都能原生运行。", "MLX Metal后端在macOS 14.0以上的Apple Silicon设备上都能原生运行。", ["MLX", "Metal", "macOS", "Apple Silicon"]),
    ]
    for rep in range(10):
        for raw_s, written_s, terms in itn_pairs:
            # Randomly inject a spoken filler in half of the repetitions so ITN + filler cleanup co-train!
            if rep % 2 == 1:
                spoken_s = rng.choice(["那", "嗯，", "呃，", "其实，"]) + raw_s
            else:
                spoken_s = raw_s
            samples.append((spoken_s, spoken_s, written_s, terms, "Chinese", "itn_tech"))

    # 5. Bilingual English spontaneous fillers & self-corrections (60 utterances)
    en_pairs = [
        ("Um, I think, uh, we can ship version 0.19.2 today after running the tests.", "I think we can ship version 0.19.2 today after running the tests.", ["0.19.2"]),
        ("So, like, we should decouple the base neural model from the app bundle.", "We should decouple the base neural model from the app bundle.", ["decouple"]),
        ("Uh, let's check the CDN latency, wait no, the Metal GPU latency on M5 Pro.", "Let's check the Metal GPU latency on M5 Pro.", ["CDN", "Metal", "M5 Pro"]),
        ("The pull request is ready, um, you know, all thirteen Swift tests passed.", "The pull request is ready, and all 13 Swift tests passed.", ["Swift"]),
        ("If we use, uh, an A100 instead of L4, training finishes in forty minutes.", "If we use an A100 instead of L4, training finishes in 40 minutes.", ["A100", "L4"]),
        ("Actually, uh, Unicode extension B through G requires system font fallback.", "Unicode extension B through G requires system font fallback.", ["Unicode"]),
    ]
    for _ in range(10):
        for s, w, terms in en_pairs:
            samples.append((s, s, w, terms, "English", "en_spontaneous"))

    return samples


def build_eval_samples() -> List[SampleTuple]:
    """Strictly disjoint held-out Spoken->Written evaluation suite (never seen in train!)."""
    return [
        (
            "呃，我觉得这版语音输入的效果已经很好了，可以，那个直接打包发给内测用户了。",
            "呃，我觉得这版语音输入的效果已经很好了，可以，那个直接打包发给内测用户了。",
            "我觉得这版语音输入的效果已经很好了，可以直接打包发给内测用户了。",
            [], "Chinese", "eval_filler",
        ),
        (
            "如果遇到系统字体不支持的冷门汉字，如果，比如说是古籍，古籍文献里的异体字，就会自动触发回退。",
            "如果遇到系统字体不支持的冷门汉字，如果，比如说是古籍，古籍文献里的异体字，就会自动触发回退。",
            "如果遇到系统字体不支持的冷门汉字，比如古籍文献里的异体字，就会自动触发回退。",
            ["异体字"], "Chinese", "eval_self_correction",
        ),
        (
            "我们下周二，哦不对，下周三上午十点复盘一下CDN和decouple重构方案。",
            "我们下周二，哦不对，下周三上午十点复盘一下CDN和decouple重构方案。",
            "我们下周三上午十点复盘一下CDN和decouple重构方案。",
            ["CDN", "decouple"], "Chinese", "eval_backtrack",
        ),
        (
            "那你把P零到P二的测试脚本先跑一遍，如果A一百空闲就顺手测一下零点一九点二。",
            "那你把P零到P二的测试脚本先跑一遍，如果A一百空闲就顺手测一下零点一九点二。",
            "你把P0到P2的测试脚本先跑一遍，如果A100空闲就顺手测一下0.19.2。",
            ["P0", "P2", "A100", "0.19.2"], "Chinese", "eval_itn",
        ),
        (
            "我非常喜欢那个架构设计，就是把模型和客户端彻底解耦的那个思路。",
            "我非常喜欢那个架构设计，就是把模型和客户端彻底解耦的那个思路。",
            "我非常喜欢那个架构设计，就是把模型和客户端彻底解耦的那个思路。",
            [], "Chinese", "eval_contrastive_keep",
        ),
        (
            "刚才说的那个苹方字体，在显示生僻字的时候不会变成方框。",
            "刚才说的那个苹方字体，在显示生僻字的时候不会变成方框。",
            "刚才说的那个苹方字体，在显示生僻字的时候不会变成方框。",
            ["苹方", "生僻字"], "Chinese", "eval_contrastive_bias",
        ),
        (
            "Um, we should, uh, publish the lightweight app update, wait no, both the full installer and lite zip.",
            "Um, we should, uh, publish the lightweight app update, wait no, both the full installer and lite zip.",
            "We should publish both the full installer and lite zip.",
            [], "English", "eval_en_backtrack",
        ),
        (
            "如果使用嗯H一百来训练，速度大概能比G四快两点二倍。",
            "如果使用嗯H一百来训练，速度大概能比G四快两点二倍。",
            "如果使用H100来训练，速度大概能比G4快2.2倍。",
            ["H100", "G4"], "Chinese", "eval_itn_filler",
        ),
    ]


FILLER_CLIPS = [
    ("en_1", "嗯"),
    ("er_1", "呃"),
    ("nage_1", "那个"),
    ("jiushi_1", "就是"),
    ("ranhou_1", "然后"),
    ("jiushishuo_1", "就是说"),
]


async def synth_one(text: str, voice: str, rate: str, out_wav: Path, sem: asyncio.Semaphore) -> bool:
    if out_wav.is_file() and out_wav.stat().st_size > 1000:
        return True
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text, voice=voice, rate=rate)
                mp3_buf = bytearray()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        mp3_buf.extend(chunk["data"])
                if len(mp3_buf) < 200:
                    continue
                wav, sr = librosa.load(io.BytesIO(bytes(mp3_buf)), sr=16000, mono=True)
                wav = np.asarray(wav, dtype=np.float32)
                if len(wav) < 1600:
                    continue
                sf.write(str(out_wav), wav, 16000, subtype="FLOAT")
                return True
            except Exception:
                await asyncio.sleep(0.5 * (attempt + 1))
    return False


async def main_async(out_dir: Path, concurrency: int) -> None:
    t0 = time.perf_counter()
    wav_dir = out_dir / "wavs"
    filler_dir = out_dir / "fillers"
    wav_dir.mkdir(parents=True, exist_ok=True)
    filler_dir.mkdir(parents=True, exist_ok=True)

    train_samples = build_train_samples()
    eval_samples = build_eval_samples()
    rng = random.Random(42)
    sem = asyncio.Semaphore(concurrency)

    # 1. Synthesize short spoken filler snippets across ZH voices for waveform splicing into real AISHELL/FLEURS audio.
    filler_tasks = []
    for fid, ftext in FILLER_CLIPS:
        for vi, voice in enumerate(ZH_VOICES[:4]):
            out_path = filler_dir / f"{fid}_v{vi}.wav"
            filler_tasks.append(synth_one(ftext, voice, "+4%", out_path, sem))
    await asyncio.gather(*filler_tasks)
    print(f"[Wave2 Prep] Synthesized filler snippets in {filler_dir}", flush=True)

    # 2. Synthesize train + held-out eval WAVs concurrently.
    async def run_split(split_name: str, items: List[SampleTuple]) -> List[Dict]:
        records: List[Dict] = []
        coros = []
        meta = []
        for idx, (spoken, raw, written, terms, lang, cat) in enumerate(items):
            voice = rng.choice(EN_VOICES if lang == "English" else ZH_VOICES)
            rate = rng.choice(RATES)
            wav_path = wav_dir / f"{split_name}_{idx:04d}.wav"
            coros.append(synth_one(spoken, voice, rate, wav_path, sem))
            meta.append((wav_path, raw, written, terms, lang, cat, voice))
        oks = await asyncio.gather(*coros)
        for ok, (wav_path, raw, written, terms, lang, cat, voice) in zip(oks, meta):
            if ok:
                records.append({
                    "wav": str(wav_path),
                    "raw_text": raw,
                    "written_text": written,
                    "bias_terms": terms,
                    "lang": lang,
                    "category": cat,
                    "voice": voice,
                })
        return records

    train_recs = await run_split("train", train_samples)
    eval_recs = await run_split("eval", eval_samples)

    (out_dir / "train_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + "\n",
        encoding="utf-8",
    )
    (out_dir / "eval_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_recs) + "\n",
        encoding="utf-8",
    )
    print(
        f"[Wave2 Prep] Done in {time.perf_counter()-t0:.1f}s: "
        f"train={len(train_recs)}/{len(train_samples)}, eval={len(eval_recs)}/{len(eval_samples)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/content/chime_asr/wave2_data"))
    parser.add_argument("--concurrency", type=int, default=12)
    args = parser.parse_args()
    asyncio.run(main_async(args.out_dir, args.concurrency))


if __name__ == "__main__":
    main()
