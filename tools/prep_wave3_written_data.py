#!/usr/bin/env python3
"""
Chime P3 Wave 3 Data Builder (CPU + Network only, runs in parallel while GPU trains).

Expands Wave 2's 590 clips with ~1,500 new high-diversity bilingual spoken->written utterances
(total ~2,100 train + 16 disjoint held-out eval clips) targeting the remaining Wave 2 edge cases:
  1. English & ZH-EN bilingual thinking backtracks (`wait no`, `actually`, `I mean`, `不是...我是说`, `不对不对`)
  2. Chinese false-start introducers & stutter repairs (`如果比如说是` -> `比如`, repeated clauses, filler hedges)
  3. Long-form 15-25s multi-sentence technical & product dictation with natural hesitations
  4. Domain homophone & context-biasing mastery (`异体字/一体字`, `内测/内侧`, `苹方/平方`, `Chime`, `Clade`, `MLX`)
  5. Strong contrastive preservation negatives (semantic `那个`/`就是`/`其实`/`wait`/`actually` MUST stay!)
  6. Spoken ITN (versions, MB/GB, percentages, HTTP/UTF/SHA, P0-P3, A100/H100/M5 Pro, dates/ratios)

Reuses existing WAVs in `/content/chime_asr/wave2_data/` and writes the combined dataset to
`/content/chime_asr/wave3_data/`.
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
    "zh-CN-liaoning-XiaobeiNeural",
]

EN_VOICES = [
    "en-US-AndrewMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
    "en-US-BrianMultilingualNeural",
    "en-US-AvaMultilingualNeural",
]

RATES = ["-8%", "-2%", "+0%", "+6%", "+12%"]

# (spoken_for_tts, raw_text, written_text, bias_terms, lang, category)
SampleTuple = Tuple[str, str, str, List[str], str, str]


def build_wave3_train_samples() -> List[SampleTuple]:
    rng = random.Random(20261130)
    samples: List[SampleTuple] = []

    # 1. English & Bilingual Thinking Backtracks (320 clips)
    en_backtrack_pairs = [
        ("publish the lightweight app update", "both the full installer and lite zip", ["lite zip"]),
        ("deploy to production right now", "run the staging preview first", ["staging"]),
        ("merge it directly into main", "open a pull request for review", ["pull request"]),
        ("use four-bit quantization for embeddings", "keep embeddings at eight bits", ["quantization"]),
        ("set the timeout to sixty seconds", "increase it to three hundred seconds", []),
        ("ship version zero point nineteen point three", "cut zero point nineteen point four", ["0.19.4"]),
        ("delete the local cache folder", "just reload the model config", []),
        ("train for two hundred steps", "run nine hundred LoRA steps with KL anchoring", ["LoRA", "KL"]),
        ("put the progress bar in the menu bar", "render it inline inside the settings tab", []),
        ("enable voice dictation by default", "keep it opt-in until the model is downloaded", []),
        ("switch to Whisper large", "stick with Qwen3 ASR zero point six B on MLX", ["Qwen3-ASR", "MLX"]),
        ("commit all untracked scripts", "only stage the Swift and Rust changes", ["Swift", "Rust"]),
        ("run the benchmark on CPU", "execute it on Apple Silicon Metal GPU", ["Apple Silicon", "Metal"]),
        ("send the entire transcript at once", "chunk insertText into one hundred twenty characters", ["insertText"]),
        ("stop recording after three minutes", "extend the default limit to ten minutes", []),
        ("prune twelve layers from the decoder", "keep all twenty-eight layers and use LoRA", ["LoRA"]),
        ("overwrite the user config file", "preserve existing custom fillers", []),
        ("call the remote API for polishing", "do all spoken-to-written cleanup offline on device", []),
    ]
    en_openers = ["Um, we should uh ", "So, uh, let's ", "I think we need to ", "Uh, please ", "Can you ", "We want to "]
    en_pivots = [
        ". Wait, no, ",
        ", actually no, ",
        ", sorry, I mean ",
        ", no wait, ",
        ", scratch that, ",
        " — uh, no, let's ",
    ]
    for _ in range(180):
        op = rng.choice(en_openers)
        wrong, right, terms = rng.choice(en_backtrack_pairs)
        piv = rng.choice(en_pivots)
        spoken = f"{op}{wrong}{piv}{right}."
        lead = op.replace("Um, ", "").replace("uh ", "").replace("uh, ", "").replace("So, ", "").strip()
        if not lead:
            lead = "We should"
        lead = lead[0].upper() + lead[1:]
        if piv.endswith("let's "):
            written = f"Let's {right}."
        else:
            written = f"{lead} {right}."
        written = written.replace("zero point nineteen point four", "0.19.4")
        written = written.replace("zero point six B", "0.6B")
        written = written.replace("one hundred twenty", "120")
        written = written.replace("three hundred", "300")
        written = written.replace("nine hundred", "900")
        written = written.replace("twenty-eight", "28")
        written = written.replace("eight bits", "8-bit")
        written = written.replace("ten minutes", "10 minutes")
        samples.append((spoken, spoken, written, terms, "English", "en_backtrack"))

    zh_backtrack_pairs = [
        ("明天上午九点", "后天下午三点", "我们", "一起评审新的语音模型架构。", []),
        ("先发一个零点二零", "先发一个零点一九点四", "建议", "把焦点门控和进度条先上线。", ["0.19.4"]),
        ("用全参数微调", "用LoRA加1.7B蒸馏", "下一轮", "这样完全不会出现灾难性遗忘。", ["LoRA", "1.7B"]),
        ("把缓存放在临时目录", "把权重放在Application Support目录", "我们应该", "避免重启后丢失模型文件。", ["Application Support"]),
        ("在浏览器空白处也触发", "只在可编辑输入框里触发", "按住Fn键", "否则用户说完文字插不进去。", ["Fn"]),
        ("直接把两千字一次塞给IMK", "每十二秒自动分段上屏", "长语音必须", "并且按一百二十字切片防丢字。", ["IMK"]),
        ("只上传完整安装包", "同时提供16MB的轻量更新包", "每次发版", "老用户升级只需要几秒钟。", ["16MB"]),
        ("砍掉八层神经网络", "保留完整的二十八层结构", "实验证明", "再用四比特量化效果最好。", []),
        ("把那个口语词全删掉", "保留有实际语义的那个", "端到端模型要", "只清理真正的停顿废话。", []),
        ("改用云端大模型润色", "完全在端侧MLX离线完成", "Chime坚持", "音频零上传、零落盘。", ["Chime", "MLX"]),
        ("把苹方字体替换掉", "在遇到生僻字和异体字时自动回退", "排版引擎会", "确保绝不出现乱码方框。", ["苹方", "生僻字", "异体字"]),
        ("等下周一再测", "今天晚上就把测试集跑完", "我们", "明天早上直接看盲测报告。", []),
    ]
    zh_pivots = ["，哦不对，", "，不对不对，应该是", "，不是，我是说", "，错了，改成", "，等等，不对，还是"]
    for _ in range(160):
        wrong, right, lead, tail, terms = rng.choice(zh_backtrack_pairs)
        piv = rng.choice(zh_pivots)
        fill = rng.choice(["那个，", "呃，", "嗯，", ""])
        spoken = f"{fill}{lead}{wrong}{piv}{right}，{tail}"
        right_clean = (
            right.replace("零点一九点四", "0.19.4")
            .replace("零点二零", "0.20.0")
            .replace("二十八层", "28层")
            .replace("每十二秒", "每12秒")
        )
        tail_clean = tail.replace("一百二十字", "120字").replace("四比特", "4-bit")
        written = f"{lead}{right_clean}，{tail_clean}"
        samples.append((spoken, spoken, written, terms, "Chinese", "zh_backtrack"))

    # 2. Chinese False-Start Introducers, Hedges & Stutter Repairs (260 clips)
    false_start_pairs = [
        (
            "如果遇到系统字体不支持的冷门汉字，如果比如说是古籍，古籍文献里的异体字，就会自动触发回退。",
            "如果遇到系统字体不支持的冷门汉字，比如古籍文献里的异体字，就会自动触发回退。",
            ["异体字", "古籍"],
        ),
        (
            "就是说在那个，在那个Electron应用里，如果比如说是Antigravity或者VS Code，焦点不在输入框就不应该录音。",
            "在Electron应用里，比如Antigravity或VS Code，焦点不在输入框就不应该录音。",
            ["Electron", "Antigravity", "VS Code"],
        ),
        (
            "那我们，那我们今天主要来看一下，呃，就是说这个量化之后的延迟和准确率的平衡。",
            "我们今天主要来看一下量化之后的延迟和准确率的平衡。",
            [],
        ),
        (
            "我感觉吧，就是说这个，这个端到端的书面语模型，比写一堆，写一堆正则规则要聪明得多。",
            "我感觉这个端到端的书面语模型，比写一堆正则规则要聪明得多。",
            [],
        ),
        (
            "其实你，其实你看那个评测日志，嗯，比如说是FLEURS原始识别率，居然还从4.22降到了4.13。",
            "其实你看评测日志，比如FLEURS原始识别率，居然还从4.22%降到了4.13%。",
            ["FLEURS"],
        ),
        (
            "因为现在，因为现在语音模型和主程序解耦了，所以呢，所以主程序升级的时候不用，不用重下四百八十兆。",
            "因为现在语音模型和主程序解耦了，所以主程序升级的时候不用重下480MB。",
            [],
        ),
        (
            "如果用户，如果用户按住Fn键说，说了五分钟，系统就会，就会边说边分段上屏，绝对不会丢字。",
            "如果用户按住Fn键说了5分钟，系统就会边说边分段上屏，绝对不会丢字。",
            ["Fn"],
        ),
        (
            "在下载，在下载离线语音模型的时候，界面上应该，应该有一个实时的，实时的进度条和百分比。",
            "在下载离线语音模型的时候，界面上应该有一个实时的进度条和百分比。",
            [],
        ),
        (
            "如果说，如果说遇到像比如说是，那个生僻字或者异体字，系统就会自动切到扩展字体。",
            "如果遇到生僻字或异体字，系统就会自动切到扩展字体。",
            ["生僻字", "异体字"],
        ),
        (
            "怎么说呢，我觉得这个，这个方案的优点就是，就是零权限、零遥测，完全在本地跑。",
            "我觉得这个方案的优点就是零权限、零遥测，完全在本地跑。",
            [],
        ),
        (
            "然后呢，我们在，我们在A100上面跑完Wave 3之后，直接，直接拉回本机做a4e8d4量化。",
            "我们在A100上面跑完Wave 3之后，直接拉回本机做a4e8d4量化。",
            ["A100", "Wave 3", "a4e8d4"],
        ),
        (
            "对对对，就是这个意思，把，把口语里的重复词和，和语气词都在解码阶段直接过滤掉。",
            "对，就是这个意思，把口语里的重复词和语气词都在解码阶段直接过滤掉。",
            [],
        ),
    ]
    prefix_noise = ["", "呃，", "嗯，", "那个，", "就是，", "那"]
    for _ in range(260):
        sp, wr, terms = rng.choice(false_start_pairs)
        pn = rng.choice(prefix_noise)
        spoken = f"{pn}{sp}"
        samples.append((spoken, spoken, wr, terms, "Chinese", "false_start"))

    # 3. Long-Form 15-25s Multi-Sentence Technical Dictation (220 clips)
    long_sentences_pool = [
        (
            "呃，今天我们把Chime输入法升到了零点一九点四，主要解决了两个用户反馈最痛的问题。",
            "今天我们把Chime输入法升到了0.19.4，主要解决了两个用户反馈最痛的问题。",
            ["Chime", "0.19.4"],
        ),
        (
            "第一个就是，那个在非输入框的地方按住Fn键，以前还是会弹出录音浮窗，现在已经彻底拦截了。",
            "第一个是在非输入框的地方按住Fn键，以前还是会弹出录音浮窗，现在已经彻底拦截了。",
            ["Fn"],
        ),
        (
            "第二个呢，就是下载四百八十五兆离线语音模型的时候，以前只有转圈，现在加上了精确到兆字节的线性进度条。",
            "第二个是下载485MB离线语音模型的时候，以前只有转圈，现在加上了精确到MB的线性进度条。",
            [],
        ),
        (
            "另外我们在A100上用1.7B教师模型做KL锚定蒸馏，保留了完整二十八层和十二万词表。",
            "另外我们在A100上用1.7B教师模型做KL锚定蒸馏，保留了完整28层和12万词表。",
            ["A100", "1.7B", "KL"],
        ),
        (
            "实测下来，那个FLEURS的通用中文识别错误率不仅没退化，反而降到了百分之四点一三。",
            "实测下来，FLEURS的通用中文识别错误率不仅没退化，反而降到了4.13%。",
            ["FLEURS"],
        ),
        (
            "对于长语音场景，系统每十二到十六秒就会自动提交一段完整标点文本，再也不用担心说到三分钟全丢了。",
            "对于长语音场景，系统每12到16秒就会自动提交一段完整标点文本，再也不用担心说到3分钟全丢了。",
            [],
        ),
        (
            "如果说我们在GitHub上发版，只需要上传一个十六兆的轻量App压缩包，老用户点一下几秒钟就热更新完了。",
            "我们在GitHub上发版时，只需要上传一个16MB的轻量App压缩包，老用户点一下几秒钟就热更新完了。",
            ["GitHub", "App"],
        ),
        (
            "在排查另一个用户的闪退日志时，我们发现是因为语音子进程没有优先加载Bundle里面的mlx.metallib。",
            "在排查另一个用户的闪退日志时，我们发现是因为语音子进程没有优先加载Bundle里面的mlx.metallib。",
            ["mlx.metallib"],
        ),
        (
            "修完之后我们特意把本机开发目录移走做了干净环境验证，确保每一台Apple Silicon Mac都能零配置直接运行。",
            "修完之后我们特意把本机开发目录移走做了干净环境验证，确保每一台Apple Silicon Mac都能零配置直接运行。",
            ["Apple Silicon"],
        ),
        (
            "接下来的Wave 3训练会把双语改口、同音字纠偏和二十秒以上的长段口语全覆盖进去，争取把书面语错误率压到百分之六以内。",
            "接下来的Wave 3训练会把双语改口、同音字纠偏和20秒以上的长段口语全覆盖进去，争取把书面语错误率压到6%以内。",
            ["Wave 3"],
        ),
    ]
    connectors = ["然后，", "嗯，", "那个，", "另外，", ""]
    for _ in range(220):
        picked = rng.sample(long_sentences_pool, k=rng.choice([2, 3]))
        sp_parts, wr_parts, terms = [], [], []
        for idx, (sp, wr, ts) in enumerate(picked):
            conn = rng.choice(connectors) if idx > 0 else ""
            sp_parts.append(f"{conn}{sp}")
            wr_parts.append(wr)
            terms.extend(ts)
        spoken = "".join(sp_parts)
        written = "".join(wr_parts)
        uniq_terms = list(dict.fromkeys(terms))
        samples.append((spoken, spoken, written, uniq_terms, "Chinese", "long_form"))

    # 4. Homophones & Context-Biasing Precision (260 clips)
    homophone_cases = [
        ("请帮我把这版发给内测用户，顺便收集一下他们的反馈。", ["内测"]),
        ("古籍文献里的异体字和生僻字都需要正确的字体回退机制。", ["异体字", "生僻字", "古籍"]),
        ("在macOS上使用苹方字体渲染中文界面非常清晰。", ["macOS", "苹方"]),
        ("刚才我和团队讨论了Clade知识库和Chime输入法的整体架构。", ["Clade", "Chime"]),
        ("这个项目用Rust写核心引擎，用SwiftUI做偏好设置界面，用MLX跑端侧推理。", ["Rust", "SwiftUI", "MLX"]),
        ("先把模型和客户端彻底decouple，然后通过CDN分发静态更新包。", ["decouple", "CDN"]),
        ("用LoRA微调加上Group-64的QAT量化，在M5 Pro上首字延迟不到五十毫秒。", ["LoRA", "QAT", "M5 Pro"]),
        ("记得在GitHub提交Pull Request前先跑一遍cargo test和swift test。", ["GitHub", "Pull Request", "cargo test", "swift test"]),
        ("这批权重导出成Safetensors格式之后，再用SHA-256校验完整性。", ["Safetensors", "SHA-256"]),
        ("如果Pulumi preview显示有意外的replace或delete，必须立即停止部署。", ["Pulumi", "preview"]),
        ("我们把高频词和专名放进SQLite本地词库，完全不需要上传到云端服务器。", ["SQLite"]),
        ("在Ghostty和iTerm2终端里按住Fn键说话，同样可以流畅识别命令和参数。", ["Ghostty", "iTerm2", "Fn"]),
        ("通过Apple Notary Service公证之后，其他用户的电脑就不会弹出Gatekeeper拦截提示。", ["Gatekeeper"]),
        ("把Qwen3-ASR-1.7B的知识蒸馏到0.6B上，可以在不增加内存占用的前提下提升精度。", ["Qwen3-ASR", "1.7B", "0.6B"]),
        ("如果开启了Spotlight或者Raycast浮窗，语音输入依然可以正常把字打进搜索框。", ["Spotlight", "Raycast"]),
        ("这个JSON清单支持向后兼容旧版客户端，升级过程零中断。", ["JSON"]),
    ]
    for _ in range(260):
        text, terms = rng.choice(homophone_cases)
        # Half clean, half with light spoken hesitation so written mode learns both homophone + cleanup
        if rng.random() < 0.55:
            filler = rng.choice(["呃，", "那个，", "嗯，"])
            spoken = f"{filler}{text}"
        else:
            spoken = text
        written = text.replace("五十毫秒", "50毫秒")
        samples.append((spoken, spoken, written, terms, "Chinese", "homophone_bias"))

    # 5. Contrastive Preservation Negatives (240 clips: semantic fillers MUST NEVER be dropped!)
    contrastive_zh = [
        ("我非常喜欢那个架构设计，就是把模型和客户端彻底解耦的那个思路。", []),
        ("其实这并不是模型本身的问题，而是那个左填充掩码写反了。", []),
        ("你看一下那个日志文件，里面记录了每一步的loss和CER。", ["loss", "CER"]),
        ("刚才说的那个苹方字体，在显示生僻字的时候不会变成方框。", ["苹方", "生僻字"]),
        ("我说的就是刚才测试的那句话，不要把引号里的那个删掉。", []),
        ("其实只要保留28层再加LoRA，效果就能稳定超过基线。", ["LoRA"]),
        ("不是模型太慢，而是那个缓存没命中导致重复编码了。", []),
        ("那个按钮放在偏好设置的语音输入页面最合适。", []),
        ("先跑完测试，然后再合并代码，不要跳过那个步骤。", []),
        ("不对的地方我已经标出来了，你按那个列表逐条修就行。", []),
        ("就是因为这个原因，所以我们才把基础模型和App拆分开。", ["App"]),
        ("如果用户选了原始转写，就把那个口语原样保留下来。", []),
        ("我们对比的就是那个1.7B教师模型和0.6B学生模型的输出差异。", ["1.7B", "0.6B"]),
        ("其实我不同意那个方案，因为那个延迟不是硬件造成的。", []),
        ("那天的评审会已经确认了这个边界条件，不能随便改。", []),
        ("这个字在苹方字体里没有，但是系统回退到那个扩展字体就能显示。", ["苹方"]),
    ]
    contrastive_en = [
        ("Wait until the notarization finishes, then actually verify the Gatekeeper signature.", ["Gatekeeper"]),
        ("I mean it when I say that approach actually scales much better.", []),
        ("Do not remove that parameter; it is actually required for Metal alignment.", ["Metal"]),
        ("Wait for five seconds before retrying the connection.", []),
        ("Actually, that benchmark shows the 4-bit model matches BF16 accuracy.", ["BF16"]),
        ("We should keep that flag enabled so Spotlight and Raycast still work.", ["Spotlight", "Raycast"]),
    ]
    for _ in range(180):
        text, terms = rng.choice(contrastive_zh)
        samples.append((text, text, text, terms, "Chinese", "contrastive_keep"))
    for _ in range(60):
        text, terms = rng.choice(contrastive_en)
        samples.append((text, text, text, terms, "English", "contrastive_keep_en"))

    # 6. Spoken ITN (Versions, Units, Percentages, Ratios, Codes) (220 clips)
    itn_cases = [
        ("请把零点一九点四的安装包上传到GitHub，大小只有十六点二兆。", "请把0.19.4的安装包上传到GitHub，大小只有16.2MB。", ["GitHub"]),
        ("如果A一百空闲，就顺手测一下P零到P三的脚本，预期加速二点五倍。", "如果A100空闲，就顺手测一下P0到P3的脚本，预期加速2.5倍。", ["A100"]),
        ("使用H一百训练速度比G四快二点二倍，显存占用大约十点八G。", "使用H100训练速度比G4快2.2倍，显存占用大约10.8GB。", ["H100"]),
        ("这次升级把错误率从百分之二十九点六降到了百分之十二点四。", "这次升级把错误率从29.6%降到了12.4%。", []),
        ("服务器返回了HTTP四零四错误，请检查UTF八编码和SHA二五六校验值。", "服务器返回了HTTP 404错误，请检查UTF-8编码和SHA-256校验值。", ["HTTP", "UTF-8", "SHA-256"]),
        ("离线语音模型体积是四百八十五兆，下载完成率已经达到百分之九十八点五。", "离线语音模型体积是485MB，下载完成率已经达到98.5%。", []),
        ("二零二六年十一月二十九日发布的零点二零点零版本支持端到端书面语输出。", "2026年11月29日发布的0.20.0版本支持端到端书面语输出。", []),
        ("我们在M五Pro上测得端到端延迟只有八十五毫秒，内存峰值一点二G。", "我们在M5 Pro上测得端到端延迟只有85毫秒，内存峰值1.2GB。", ["M5 Pro"]),
        ("单次最长录音上限已经从一百八十秒提高到了六百秒，最高支持一千八百秒。", "单次最长录音上限已经从180秒提高到了600秒，最高支持1800秒。", []),
        ("这次一共跑了九百步LoRA加上两百五十步QAT，学习率设成一点五乘十的负四次方。", "这次一共跑了900步LoRA加上250步QAT，学习率设成1.5e-4。", ["LoRA", "QAT"]),
    ]
    for _ in range(220):
        sp, wr, terms = rng.choice(itn_cases)
        op = rng.choice(["", "那", "呃，", "那个，"])
        samples.append((f"{op}{sp}", f"{op}{sp}", wr, terms, "Chinese", "itn"))

    rng.shuffle(samples)
    return samples


def build_wave3_extra_eval_samples() -> List[SampleTuple]:
    """8 brand-new strictly disjoint unseen eval utterances added on top of Wave 2's 8 eval items."""
    return [
        (
            "So, uh, we should deploy to staging. Wait, no, let's cut v zero point nineteen point four first.",
            "So, uh, we should deploy to staging. Wait, no, let's cut v zero point nineteen point four first.",
            "Let's cut v0.19.4 first.",
            ["0.19.4"],
            "English",
            "eval3_en_backtrack_2",
        ),
        (
            "呃，这个功能不是要在所有窗口生效，不对不对，应该是只在可编辑的输入框里按Fn键才触发。",
            "呃，这个功能不是要在所有窗口生效，不对不对，应该是只在可编辑的输入框里按Fn键才触发。",
            "这个功能应该只在可编辑的输入框里按Fn键才触发。",
            ["Fn"],
            "Chinese",
            "eval3_zh_backtrack_2",
        ),
        (
            "那个，今天我们在M五Pro上测了离线模型，嗯，就是说下载体积四百八十五兆，实测错误率降到了百分之四点一三。",
            "那个，今天我们在M五Pro上测了离线模型，嗯，就是说下载体积四百八十五兆，实测错误率降到了百分之四点一三。",
            "今天我们在M5 Pro上测了离线模型，下载体积485MB，实测错误率降到了4.13%。",
            ["M5 Pro"],
            "Chinese",
            "eval3_long_itn",
        ),
        (
            "Wait until the SHA-256 check passes, then actually install that package.",
            "Wait until the SHA-256 check passes, then actually install that package.",
            "Wait until the SHA-256 check passes, then actually install that package.",
            ["SHA-256"],
            "English",
            "eval3_en_contrastive_keep",
        ),
        (
            "其实不是模型不够好，就是那个上下文窗口里的生僻字和异体字以前没加进词表。",
            "其实不是模型不够好，就是那个上下文窗口里的生僻字和异体字以前没加进词表。",
            "其实不是模型不够好，就是那个上下文窗口里的生僻字和异体字以前没加进词表。",
            ["生僻字", "异体字"],
            "Chinese",
            "eval3_zh_contrastive_homophone",
        ),
        (
            "如果说，如果说在GitHub上发版的话，嗯，比如说是轻量包，大小只有十六点二兆，老用户三秒就能升完。",
            "如果说，如果说在GitHub上发版的话，嗯，比如说是轻量包，大小只有十六点二兆，老用户三秒就能升完。",
            "如果在GitHub上发版轻量包，大小只有16.2MB，老用户3秒就能升完。",
            ["GitHub"],
            "Chinese",
            "eval3_false_start_itn",
        ),
        (
            "刚才我们用Clade查了文档，然后呢，那个把Chime的Rust和Swift测试全跑了一遍，全部通过。",
            "刚才我们用Clade查了文档，然后呢，那个把Chime的Rust和Swift测试全跑了一遍，全部通过。",
            "刚才我们用Clade查了文档，把Chime的Rust和Swift测试全跑了一遍，全部通过。",
            ["Clade", "Chime", "Rust", "Swift"],
            "Chinese",
            "eval3_tech_entities",
        ),
        (
            "接口返回了HTTP五零二，哦不对，HTTP四零四，请确认一下UTF八路径有没有拼错。",
            "接口返回了HTTP五零二，哦不对，HTTP四零四，请确认一下UTF八路径有没有拼错。",
            "接口返回了HTTP 404，请确认一下UTF-8路径有没有拼错。",
            ["HTTP", "UTF-8"],
            "Chinese",
            "eval3_itn_backtrack",
        ),
    ]


async def synth_one(
    text: str,
    voice: str,
    rate: str,
    out_path: Path,
    sem: asyncio.Semaphore,
) -> bool:
    if out_path.is_file() and out_path.stat().st_size > 2000:
        return True
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                mp3_buf = bytearray()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        mp3_buf.extend(chunk["data"])
                if len(mp3_buf) < 400:
                    raise RuntimeError("empty audio")
                wav, _ = librosa.load(io.BytesIO(bytes(mp3_buf)), sr=16000, mono=True)
                wav = np.asarray(wav, dtype=np.float32)
                if len(wav) < 1600:
                    raise RuntimeError("too short")
                sf.write(str(out_path), wav, 16000, subtype="FLOAT")
                return True
            except Exception:
                await asyncio.sleep(0.5 * (attempt + 1))
    return False


async def main_async(wave2_dir: Path, out_dir: Path, concurrency: int) -> None:
    t0 = time.perf_counter()
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Reuse all existing Wave 2 train + eval records without re-synthesizing.
    prev_train: List[Dict] = []
    prev_eval: List[Dict] = []
    w2_train = wave2_dir / "train_manifest.jsonl"
    w2_eval = wave2_dir / "eval_manifest.jsonl"
    if w2_train.is_file():
        prev_train = [json.loads(ln) for ln in w2_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if w2_eval.is_file():
        prev_eval = [json.loads(ln) for ln in w2_eval.read_text(encoding="utf-8").splitlines() if ln.strip()]

    new_train = build_wave3_train_samples()
    new_eval = build_wave3_extra_eval_samples()
    rng = random.Random(20261130)
    sem = asyncio.Semaphore(concurrency)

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

    new_train_recs = await run_split("w3_train", new_train)
    new_eval_recs = await run_split("w3_eval", new_eval)

    all_train = prev_train + new_train_recs
    all_eval = prev_eval + new_eval_recs

    (out_dir / "train_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_train) + "\n",
        encoding="utf-8",
    )
    (out_dir / "eval_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_eval) + "\n",
        encoding="utf-8",
    )
    # Also keep a symlink/reference to wave2's filler clips directory.
    fillers_link = out_dir / "fillers"
    if not fillers_link.exists() and (wave2_dir / "fillers").is_dir():
        fillers_link.symlink_to(wave2_dir / "fillers")

    print(
        f"[Wave3 Prep] Done in {time.perf_counter()-t0:.1f}s: "
        f"reused_w2={len(prev_train)}, new_w3={len(new_train_recs)}/{len(new_train)}, "
        f"total_train={len(all_train)}, total_eval={len(all_eval)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave2-dir", type=Path, default=Path("/content/chime_asr/wave2_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/chime_asr/wave3_data"))
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    asyncio.run(main_async(args.wave2_dir, args.out_dir, args.concurrency))


if __name__ == "__main__":
    main()
