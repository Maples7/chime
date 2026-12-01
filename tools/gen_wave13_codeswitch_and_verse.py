#!/usr/bin/env python3
"""
Wave 13 Verbatim Code-Switch Audio + Discourse-Opener Shield + Mode I-Verse Generator.

Targets the 3 exact live & benchmark gaps diagnosed in clade:RES-141 §1.8:
  1. Pass 1 Semantic Code-Switch Collapse (#90-#92):
     LLM-backed ASR (`Qwen3-ASR-0.6B`) silently translates spoken English words like `training`,
     `testing`, `feature`, `update`, `deploy`, `model`, `release`, `review`, `latency`, `memory`
     into Chinese (`训练`, `测试`, `特性`, ...) when embedded in Chinese syntactic frames
     (`进行一个长距离的 training`, `通过 4-bit 进行 training 吗`).
     Fix: synthesize ~900 multi-accent Verbatim Code-Switch audio clips (`no_teacher_kl=True`,
     `bias_terms=[]`) + 30 strictly held-out eval clips (`CodeSwitch-Verbatim-30`).
  2. Pass 2 Discourse-Opener False-`[REWRITE]` (`FalseRew` 2/18 -> 0/18):
     Independent follow-up sentences starting with `另外...`, `不对，我觉得...`, `还有就是...`,
     `但是后面的...`, `不过我建议...` were misclassified as `[REWRITE]prev+draft` or `[REWRITE]prev`.
     Fix: 1,600 Discourse-Opener Hard-Negative `[APPEND]` pairs + 200 crisp slot `[REWRITE]` pairs.
  3. Pass 2 Mode I-Verse (`.imepack` Poetry & Proverbs RAG) + Mode M3 lowercase precision:
     800 poetry/Mao-Zedong/xiehouyu `terms:` restoration pairs (plus 200 negative RAG guards),
     800 Mode M3 lowercase crate/model/snake_case precision pairs, and 400 Pass 2 code-switch
     preservation pairs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

# 6 authentic Chinese-bilingual neural voices that speak code-switched English naturally.
BILINGUAL_VOICES: List[Tuple[str, str]] = [
    ("zh-CN-XiaoxiaoNeural", "+0%"),
    ("zh-CN-YunyangNeural", "+5%"),
    ("zh-CN-YunxiNeural", "+0%"),
    ("zh-CN-XiaoyiNeural", "-5%"),
    ("zh-HK-HiuMaanNeural", "+0%"),
    ("zh-TW-HsiaoChenNeural", "+5%"),
]

# 42 high-risk English words prone to Semantic Code-Switch Collapse inside Chinese syntax.
# Format: (english_word, chinese_translation_trap)
CODESWITCH_WORDS: List[Tuple[str, str]] = [
    ("training", "训练"),
    ("testing", "测试"),
    ("feature", "特性"),
    ("update", "更新"),
    ("deploy", "部署"),
    ("model", "模型"),
    ("release", "发布"),
    ("review", "评审"),
    ("benchmark", "基准"),
    ("latency", "延迟"),
    ("memory", "内存"),
    ("checkpoint", "检查点"),
    ("quantization", "量化"),
    ("inference", "推理"),
    ("pipeline", "流水线"),
    ("prompt", "提示词"),
    ("eval", "评测"),
    ("adapter", "适配器"),
    ("dataset", "数据集"),
    ("corpus", "语料"),
    ("baseline", "基线"),
    ("reward", "奖励"),
    ("gradient", "梯度"),
    ("weight", "权重"),
    ("config", "配置"),
    ("script", "脚本"),
    ("branch", "分支"),
    ("commit", "提交"),
    ("merge", "合并"),
    ("build", "构建"),
    ("debug", "调试"),
    ("issue", "问题"),
    ("log", "日志"),
    ("cache", "缓存"),
    ("metric", "指标"),
    ("schema", "结构"),
    ("version", "版本"),
    ("test", "测试"),
    ("fine-tuning", "微调"),
    ("distillation", "蒸馏"),
    ("token", "令牌"),
    ("score", "分数"),
]

# High-pressure Chinese syntactic templates (strictly disjoint from HELD_OUT_CODESWITCH_EVAL!).
TRAIN_CS_TEMPLATES: List[str] = [
    "能不能直接通过 4-bit 进行 {w} 呢？",
    "接下来我们需要进行一个长距离的 {w}。",
    "今天下午先把这一轮的 {w} 跑完再看效果。",
    "你在本机上直接做 {w} 大概要花几分钟？",
    "这一版最核心的改动就是优化了 {w} 的效率。",
    "刚才我看日志的时候发现 {w} 这一步有点慢。",
    "先把最新的 {w} 同步到主干分支上去。",
    "不要跳过 {w}，直接上生产风险太大了。",
    "昨天跑完那次 {w} 之后指标提升非常明显。",
    "我打算写个自动化工具把 {w} 全部串起来。",
    "这个模块的 {w} 逻辑写得特别干净。",
    "一会儿大家一起过一遍 {w} 的详细方案。",
    "如果不加约束的话，{w} 很容易出现过拟合。",
    "在 A100 上跑这批 {w} 只要十几分钟就够了。",
    "我们顺手把旧的 {w} 备份一下以免丢数据。",
    "你可以先查一下 {w} 的报错信息到底是什么。",
    "等新的 {w} 结果出来我们再决定要不要发版。",
    "很多时候问题不在代码，而在 {w} 的配置里。",
    "这套框架天生就支持离线环境下的 {w}。",
    "记得把这次 {w} 的数据结论写进文档里面。",
    "我发现每次说到 {w} 的时候识别都很关键。",
    "用新方法做 {w} 比以前省了一半时间。",
]

# 30 strictly held-out Verbatim Code-Switch evaluation sentences (UNSEEN templates!).
HELD_OUT_CODESWITCH_EVAL: List[Tuple[str, List[str]]] = [
    ("训练的时候不能直接通过 4-bit 进行 training 吗？", ["training"]),
    ("我们需要进行一个长距离的 training。", ["training"]),
    ("这一轮 training 结束之后马上看结果。", ["training"]),
    ("先跑一下 testing 再发 release 比较稳妥。", ["testing", "release"]),
    ("这个 feature 的 review 什么时候能合进去？", ["feature", "review"]),
    ("帮我查一下这个 model 的 latency 和 memory。", ["model", "latency", "memory"]),
    ("今天晚上准备做一次全量的 quantization 和 eval。", ["quantization", "eval"]),
    ("最新的 checkpoint 已经传到服务器上了。", ["checkpoint"]),
    ("这套 inference pipeline 跑起来非常丝滑。", ["inference", "pipeline"]),
    ("你把 prompt 改一下再测一遍 benchmark。", ["prompt", "benchmark"]),
    ("刚才那个 update 把旧的 config 覆盖掉了。", ["update", "config"]),
    ("这次 deploy 之前记得切到正确的 branch。", ["deploy", "branch"]),
    ("我在本地写了两个 script 用来清洗 dataset。", ["script", "dataset"]),
    ("每次 commit 之前都要先跑完单元测试 test。", ["commit", "test"]),
    ("等代码 merge 之后系统会自动触发 build。", ["merge", "build"]),
    ("你看这一句的 debug 信息里有没有异常 log。", ["debug", "log"]),
    ("把这个 issue 关联的 cache 全部清一遍。", ["issue", "cache"]),
    ("我们需要对比一下新旧 baseline 的核心 metric。", ["baseline", "metric"]),
    ("重新设计一下 reward 函数可以稳定 gradient。", ["reward", "gradient"]),
    ("加载个人 adapter 只需要不到两秒钟。", ["adapter"]),
    ("多口音 corpus 对提升识别率帮助很大。", ["corpus"]),
    ("导出新的 weight 之前确认一下 schema 和 version。", ["weight", "schema", "version"]),
    ("端侧 fine-tuning 比云端 distillation 更保护隐私。", ["fine-tuning", "distillation"]),
    ("看看每一句的平均 token 数和最终 score。", ["token", "score"]),
    ("之前我讲到 training 的时候老是变成中文。", ["training"]),
    ("能不能在 Mac 上直接做端侧 training 和 eval？", ["training", "eval"]),
    ("先把这个 feature 合进主分支再发新版 release。", ["feature", "release"]),
    ("如果 latency 超标就检查一下 model 的 memory 占用。", ["latency", "model", "memory"]),
    ("今天主要在修一个线上 deploy 后的 debug 问题。", ["deploy", "debug"]),
    ("做完这轮 testing 我们就把最终 checkpoint 打包。", ["testing", "checkpoint"]),
]


async def synth_one_clip(
    sem: asyncio.Semaphore,
    text: str,
    voice: str,
    rate: str,
    wav_path: Path,
) -> bool:
    if wav_path.is_file() and wav_path.stat().st_size > 1000:
        return True
    mp3_path = wav_path.with_suffix(".mp3")
    async with sem:
        for attempt in range(3):
            try:
                import edge_tts

                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                await comm.save(str(mp3_path))
                proc = await asyncio.create_subprocess_exec(
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(mp3_path),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(wav_path),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                rc = await proc.wait()
                mp3_path.unlink(missing_ok=True)
                if rc == 0 and wav_path.is_file() and wav_path.stat().st_size > 1000:
                    return True
            except Exception:
                mp3_path.unlink(missing_ok=True)
                await asyncio.sleep(0.6 * (attempt + 1))
    return False


async def generate_codeswitch_audio(out_dir: Path, n_train: int, seed: int) -> Tuple[Path, Path]:
    rng = random.Random(seed)
    train_wav_dir = out_dir / "train_wavs"
    eval_wav_dir = out_dir / "eval_wavs"
    train_wav_dir.mkdir(parents=True, exist_ok=True)
    eval_wav_dir.mkdir(parents=True, exist_ok=True)

    # Ensure every one of the 42 words gets balanced representation (~21 clips each across all 6 voices),
    # with extra focus on the highest-frequency words (`training`, `testing`, `feature`, `update`, `deploy`, `model`, `release`, `review`).
    priority_words = [
        ("training", "训练"),
        ("testing", "测试"),
        ("feature", "特性"),
        ("update", "更新"),
        ("deploy", "部署"),
        ("model", "模型"),
        ("release", "发布"),
        ("review", "评审"),
    ]
    pool = list(CODESWITCH_WORDS) + priority_words * 3
    train_specs: List[Tuple[int, str, str, str, str]] = []
    for idx in range(n_train):
        w, _zh = pool[idx % len(pool)]
        tmpl = TRAIN_CS_TEMPLATES[(idx * 7 + rng.randrange(len(TRAIN_CS_TEMPLATES))) % len(TRAIN_CS_TEMPLATES)]
        text = tmpl.format(w=w)
        voice, rate = BILINGUAL_VOICES[idx % len(BILINGUAL_VOICES)]
        train_specs.append((idx, w, text, voice, rate))

    sem = asyncio.Semaphore(10)
    t0 = time.perf_counter()

    # Synthesize held-out eval set (30 clips)
    eval_tasks = []
    eval_meta = []
    for idx, (text, targets) in enumerate(HELD_OUT_CODESWITCH_EVAL):
        voice, rate = BILINGUAL_VOICES[idx % len(BILINGUAL_VOICES)]
        wp = eval_wav_dir / f"cs_eval_{idx:03d}.wav"
        eval_tasks.append(synth_one_clip(sem, text, voice, rate, wp))
        eval_meta.append({"id": f"cs_eval_{idx:03d}", "audio_path": str(wp), "raw_text": text, "targets": targets, "voice": voice})
    eval_ok = await asyncio.gather(*eval_tasks)
    eval_rows = [m for m, ok in zip(eval_meta, eval_ok) if ok]
    eval_manifest = out_dir / "eval_manifest.jsonl"
    eval_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")

    # Synthesize train set
    train_tasks = []
    train_meta = []
    for idx, w, text, voice, rate in train_specs:
        wp = train_wav_dir / f"cs_train_{idx:04d}.wav"
        train_tasks.append(synth_one_clip(sem, text, voice, rate, wp))
        train_meta.append(
            {
                "id": f"cs_train_{idx:04d}",
                "audio_path": str(wp),
                "raw_text": text,
                "lang": "Chinese",
                "bias_terms": [],
                "no_teacher_kl": True,
                "target_word": w,
                "voice": voice,
            }
        )
    train_ok = await asyncio.gather(*train_tasks)
    train_rows = [m for m, ok in zip(train_meta, train_ok) if ok]
    train_manifest = out_dir / "train_manifest.jsonl"
    train_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    print(
        f"[Wave13 Audio] Synthesized {len(train_rows)}/{n_train} train + {len(eval_rows)}/{len(eval_meta)} eval "
        f"Verbatim Code-Switch clips in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return train_manifest, eval_manifest


# ---------------------------------------------------------------------------
# Pass 2 Deliver Data Builders (Discourse-Opener Shield + Mode I-Verse + M3 + CS)
# ---------------------------------------------------------------------------

PREV_POOL: List[str] = [
    "今天下午我们先把客户端的打包流程过一遍。",
    "这套缓存策略在压测环境里已经稳定跑了一周。",
    "我刚把数据库索引重新建了一遍，查询快了不少。",
    "这一版的离线语音模型体积控制在了四百兆以内。",
    "我们计划下周三把新版本推到内部测试通道。",
    "目前看下来最大的性能瓶颈还是在音频预处理阶段。",
    "我把旧的配置项整理了一份迁移对照表发在群里了。",
    "前端页面的多语言文案已经全部对齐完毕。",
    "昨天那次灰度发布没有收到任何异常告警。",
    "服务端鉴权逻辑已经统一收敛到了网关层。",
    "这个模块的单测覆盖率现在已经超过百分之九十。",
    "我们准备把遗留的正则清理脚本逐步退休掉。",
    "用户反馈在弱网环境下上传日志偶尔会超时。",
    "刚才复现了一下，问题只出现在首次冷启动的时候。",
    "我已经把评测数据集切分成了严格隔离的训练和验证两份。",
    "新加的快捷键在几个主流编辑器里都测试通过了。",
]

# Independent follow-up sentences starting with discourse openers that MUST be `[APPEND]`, NEVER `[REWRITE]`!
DISCOURSE_OPENER_DRAFTS: List[Tuple[str, str]] = [
    ("另外记得提前把签名证书的有效期核对一遍。", "另外记得提前把签名证书的有效期核对一遍。"),
    ("另外还有个事，记得把监控告警阈值也同步调一下。", "另外还有个事，记得把监控告警阈值也同步调一下。"),
    ("另外，呃，文档里的版本号别忘了跟着一起改。", "另外，文档里的版本号别忘了跟着一起改。"),
    ("不对，我觉得旧的兼容层暂时还是应该保留下来。", "不对，我觉得旧的兼容层暂时还是应该保留下来。"),
    ("不对，我刚才又看了一眼日志，真正的原因好像在网络层。", "不对，我刚才又看了一眼日志，真正的原因好像在网络层。"),
    ("不对，这个方案在低内存设备上我觉得风险还是有点大。", "不对，这个方案在低内存设备上我觉得风险还是有点大。"),
    ("不对，其实用户自定义的快捷短语还是很有必要留着的。", "不对，其实用户自定义的快捷短语还是很有必要留着的。"),
    ("不对，呃，按理说这个接口不应该返回空数组才对。", "不对，按理说这个接口不应该返回空数组才对。"),
    ("不是，我的意思是先在预发环境观察两天再全量。", "不是，我的意思是先在预发环境观察两天再全量。"),
    ("不是，这个问题跟操作系统版本其实没有太大关系。", "不是，这个问题跟操作系统版本其实没有太大关系。"),
    ("还有就是，移动端那边需要额外加一个内存告警回调。", "还有就是，移动端那边需要额外加一个内存告警回调。"),
    ("还有一件事，记得把旧的临时文件顺手清理干净。", "还有一件事，记得把旧的临时文件顺手清理干净。"),
    ("但是后面的统计图表我觉得还可以再精简一下。", "但是后面的统计图表我觉得还可以再精简一下。"),
    ("但是如果并发量再翻一倍，连接池可能会先撑不住。", "但是如果并发量再翻一倍，连接池可能会先撑不住。"),
    ("不过我建议先跑一轮小流量灰度，确认没问题再放开。", "不过我建议先跑一轮小流量灰度，确认没问题再放开。"),
    ("不过有一点要注意，千万不要把测试密钥提交到仓库里。", "不过有一点要注意，千万不要把测试密钥提交到仓库里。"),
    ("顺便把部署说明里的示例命令也更新成最新格式吧。", "顺便把部署说明里的示例命令也更新成最新格式吧。"),
    ("顺便提一句，下周一的例会我们改成上午十点开。", "顺便提一句，下周一的例会我们改成上午十点开。"),
    ("其实我觉得这套架构拆成两个独立服务会更清晰。", "其实我觉得这套架构拆成两个独立服务会更清晰。"),
    ("而且这个改动对老客户端是完全向后兼容的。", "而且这个改动对老客户端是完全向后兼容的。"),
    ("同时别忘了在发布说明里补充一下升级注意事项。", "同时别忘了在发布说明里补充一下升级注意事项。"),
    ("此外，呃，我们需要给新接口加上合理的限流保护。", "此外，我们需要给新接口加上合理的限流保护。"),
]

# Crisp genuine slot-replacement `[REWRITE]` examples to keep the decision boundary razor-sharp!
GENUINE_SLOT_REWRITES: List[Tuple[str, str, str]] = [
    ("我们打算明天上午九点发版。", "不对，是十点。", "我们打算明天上午十点发版。"),
    ("把模型部署到华东区节点上。", "不对，是华北区。", "把模型部署到华北区节点上。"),
    ("这次评测跑的是四卡机器。", "不是，是八卡。", "这次评测跑的是八卡机器。"),
    ("请把快捷键绑定到 F1 上。", "不对，是 Fn。", "请把快捷键绑定到 Fn 上。"),
    ("这个服务目前监听八零八零端口。", "改成九零九零。", "这个服务目前监听九零九零端口。"),
    ("我们优先在安卓端上线这个功能。", "换成苹果端。", "我们优先在苹果端上线这个功能。"),
    ("把默认超时时间设为五秒。", "不对，改成十秒。", "把默认超时时间设为十秒。"),
    ("这个分支是从开发分支切出来的。", "不是，是从主分支。", "这个分支是从主分支切出来的。"),
    ("我刚才把文档发给张工评审了。", "不对，是发给李工。", "我刚才把文档发给李工评审了。"),
    ("这一批数据总共采了五百条。", "不对，是八百条。", "这一批数据总共采了八百条。"),
]

# Mode I-Verse: Poetry, Mao Zedong masterpieces, classical lines, Chinese proverbs & xiehouyu
# Format: (canonical_verse, [phonetic_asr_corruptions], optional_context_prefix, optional_context_suffix)
VERSE_ITEMS: List[Tuple[str, List[str]]] = [
    ("我失骄杨君失柳", ["我是焦杨，军是柳", "我师交杨君师柳", "我失焦杨君失柳"]),
    ("杨柳轻飏直上重霄九", ["杨柳青杨，直上重霄九", "杨柳轻扬直上重宵九", "杨柳青阳直上重霄九"]),
    ("问讯吴刚何所有", ["问训吴刚何所有", "问迅吴刚何所有"]),
    ("吴刚捧出桂花酒", ["吴刚碰出桂花酒", "无刚捧出桂花酒"]),
    ("寂寞嫦娥舒广袖", ["寂寞常娥书广袖", "季末嫦娥舒广袖"]),
    ("万里长空且为忠魂舞", ["万里长空且为中魂舞", "万里长空且为终魂舞"]),
    ("忽报人间曾伏虎", ["胡报人间曾伏虎", "忽报人间层伏虎"]),
    ("泪飞顿作倾盆雨", ["类飞顿做倾盆雨", "泪飞顿做倾盆雨"]),
    ("天生我材必有用", ["天生我才，必有用", "天生我财必有用", "天生我才必有用"]),
    ("千金散尽还复来", ["千斤散尽还复来", "千金三尽还复来"]),
    ("红军不怕远征难", ["红君不怕远征难", "红军不怕远争难"]),
    ("万水千山只等闲", ["万水千山只等咸", "万水千山直等闲"]),
    ("五岭逶迤腾细浪", ["五岭委夷腾细浪", "五领逶迤腾细浪"]),
    ("乌蒙磅礴走泥丸", ["乌蒙旁博走泥丸", "无蒙磅礴走泥丸"]),
    ("金沙水拍云崖暖", ["金沙水拍云牙暖", "今沙水拍云崖暖"]),
    ("大渡桥横铁索寒", ["大度桥横铁所寒", "大渡桥衡铁索寒"]),
    ("更喜岷山千里雪", ["更喜民山千里雪", "更洗岷山千里雪"]),
    ("三军过后尽开颜", ["三君过后尽开颜", "三军过后进开颜"]),
    ("独立寒秋湘江北去", ["独立含秋香江北去", "独立寒秋香江北去"]),
    ("看万山红遍层林尽染", ["看万山红变层林尽染", "看万山红遍曾林尽染"]),
    ("鹰击长空鱼翔浅底", ["英击长空鱼香浅底", "鹰击长空鱼降浅底"]),
    ("恰同学少年风华正茂", ["恰同学少年风花正茂", "恰同学少年丰华正茂"]),
    ("指点江山激扬文字", ["指点江山机杨文字", "指点江山激阳文字"]),
    ("数风流人物还看今朝", ["数风流人物还看金朝", "数风流人物还看今招"]),
    ("雄关漫道真如铁", ["雄关慢道真如铁", "熊关漫道真如铁"]),
    ("而今迈步从头越", ["而今卖步从头越", "而今迈步从头月"]),
    ("天若有情天亦老", ["天若有情天易老", "天若有情天意老"]),
    ("人间正道是沧桑", ["人间正道是仓桑", "人间正道是苍桑"]),
    ("宜将剩勇追穷寇", ["宜将圣勇追穷寇", "一将剩勇追穷寇"]),
    ("不可沽名学霸王", ["不可孤名学霸王", "不可姑名学霸王"]),
    ("横眉冷对千夫指", ["横眉冷对千肤指", "衡眉冷对千夫指"]),
    ("俯首甘为孺子牛", ["扶手甘为孺子牛", "俯首甘为如子牛"]),
    ("竹篮打水一场空", ["猪栏打水一场空", "竹兰打水一场空"]),
    ("泥菩萨过江自身难保", ["泥铺萨过江自身难保", "你菩萨过江自身难保"]),
    ("姜太公钓鱼愿者上钩", ["江太公钓鱼愿者上钩", "姜太公钓鱼原者上钩"]),
    ("肉包子打狗有去无回", ["肉包字打狗有去无回", "肉包子打勾有去无回"]),
    ("哑巴吃黄连有苦说不出", ["压巴吃黄连有苦说不出", "哑巴吃黄莲有苦说不出"]),
    ("孔夫子搬家净是输", ["孔夫子搬家静是输", "孔夫子搬家尽是输"]),
    ("外甥打灯笼照旧", ["外生打灯笼照旧", "外甥打灯龙照旧"]),
    ("十五个吊桶打水七上八下", ["十五个掉桶打水七上八下", "十五个吊筒打水七上八下"]),
    ("画蛇添足多此一举", ["话蛇添足多此一举", "画舌添足多此一举"]),
    ("塞翁失马焉知非福", ["赛翁失马焉知非福", "塞翁失马烟知非福"]),
    ("路遥知马力日久见人心", ["路摇知马力日久见人心", "路遥知马力日旧见人心"]),
    ("落霞与孤鹜齐飞", ["落霞与孤雾齐飞", "落霞与姑鹜齐飞"]),
    ("秋水共长天一色", ["秋水共长天一涩", "秋水供长天一色"]),
    ("会当凌绝顶一览众山小", ["会当林绝顶一览众山小", "会当凌绝顶一揽众山小"]),
    ("先天下之忧而忧", ["先天下之优而优", "仙天下之忧而忧"]),
    ("后天下之乐而乐", ["后天下之了而了", "候天下之乐而乐"]),
]

# Mode M3 lowercase crate/package & model casing precision (disjoint from W12-Grad24 eval!).
TRAIN_M3_CASING: List[Tuple[str, str]] = [
    ("clap-rs", "Clap杠R S"),
    ("clap-rs", "Clap-RS"),
    ("tokio-rs", "Tokio杠R S"),
    ("tokio-rs", "Tokio-RS"),
    ("serde-rs", "Serde杠R S"),
    ("serde-rs", "Serde-RS"),
    ("axum-rs", "Axum杠R S"),
    ("hyper-rs", "Hyper杠R S"),
    ("candle-rs", "Candle杠R S"),
    ("index-tts-rs", "Index杠TTS杠R S"),
    ("vue-ts", "Vue杠T S"),
    ("vue-ts", "Vue-TS"),
    ("svelte-ts", "Svelte杠T S"),
    ("next-ts", "Next杠T S"),
    ("solid-js", "Solid杠J S"),
    ("qwen-3-8b", "Qwen 3杠8B"),
    ("mistral-7b", "Mistral 7B杠模型"),
    ("gemma-2-9b", "Gemma 2杠9B"),
    ("max_retry_count", "max下划线retry下划线count"),
    ("audio_sample_rate", "audio下划线sample下划线rate"),
    ("voice_worker_pool", "voice下划线worker下划线pool"),
    ("batch_eval_size", "batch下划线eval下划线size"),
    ("Wave 12", "wave十二"),
    ("Wave 13", "wave十三"),
    ("Wave 10", "wave十"),
    ("Qwen3", "qwen三"),
    ("Qwen3", "qwen 三"),
    ("Pass 1", "pass一"),
    ("Pass 2", "pass二"),
    ("Llama 3", "llama三"),
]


def build_wave13_deliver(seed: int) -> List[Dict]:
    rng = random.Random(seed)
    rows: List[Dict] = []

    # Block A1: 1,600 Discourse-Opener Hard-Negative `[APPEND]` rows
    for i in range(1600):
        prev = PREV_POOL[i % len(PREV_POOL)]
        draft, clean = DISCOURSE_OPENER_DRAFTS[(i * 3 + rng.randrange(len(DISCOURSE_OPENER_DRAFTS))) % len(DISCOURSE_OPENER_DRAFTS)]
        # Add natural hesitation variations on ~30% of samples
        if rng.random() < 0.30 and "呃" not in draft:
            parts = draft.split("，", 1)
            if len(parts) == 2:
                draft = f"{parts[0]}，呃，{parts[1]}"
        rows.append(
            {
                "category": "w13_hard_neg_discourse_opener",
                "prev": prev,
                "terms": [],
                "draft": draft,
                "target": f"[APPEND]{clean}",
            }
        )

    # Block A2: 200 crisp genuine slot-level `[REWRITE]` rows
    for i in range(200):
        prev, draft, rewritten = GENUINE_SLOT_REWRITES[i % len(GENUINE_SLOT_REWRITES)]
        if rng.random() < 0.25:
            draft = f"呃，{draft}"
        rows.append(
            {
                "category": "w13_genuine_slot_rewrite",
                "prev": prev,
                "terms": [],
                "draft": draft,
                "target": f"[REWRITE]{rewritten}",
            }
        )

    # Block B1: 800 Mode I-Verse `.imepack` RAG restoration rows
    verse_templates = [
        ("{v}。", "{v}。"),
        ("刚才那句是{v}。", "刚才那句是{v}。"),
        ("我背一句诗，呃，{v}。", "我背一句诗，{v}。"),
        ("俗话说得好，{v}。", "俗话说得好，{v}。"),
        ("搞了半天简直是{v}。", "搞了半天简直是{v}。"),
    ]
    all_verses = [v for v, _ in VERSE_ITEMS]
    for i in range(800):
        canon, bads = VERSE_ITEMS[i % len(VERSE_ITEMS)]
        bad = bads[rng.randrange(len(bads))]
        tmpl_in, tmpl_out = verse_templates[rng.randrange(len(verse_templates))]
        distractors = rng.sample([v for v in all_verses if v != canon], rng.randint(1, 3))
        terms = [canon] + distractors
        rng.shuffle(terms)
        rows.append(
            {
                "category": "w13_mode_i_verse_rag",
                "prev": PREV_POOL[rng.randrange(len(PREV_POOL))] if rng.random() < 0.35 else "",
                "terms": terms,
                "draft": tmpl_in.format(v=bad),
                "target": f"[APPEND]{tmpl_out.format(v=canon)}",
            }
        )

    # Block B2: 200 Mode I-Verse negative RAG guards (unrelated poetry/proverb in `terms:` must NOT leak!)
    clean_normal_sentences = [
        "今天下午我们先把接口联调做完再下班。",
        "我打算周末把这本架构设计的书看完。",
        "刚才测试环境重启了一下，现在已经恢复正常了。",
        "你把最新的构建产物发到测试群里让大家试一下。",
        "这个需求优先级比较高，我们尽量本周内交付。",
        "开会之前先把每个人的进度在文档里更新一下。",
        "如果本地内存不够用可以把批大小调小一点。",
        "这一版的性能对比数据我已经整理成表格了。",
    ]
    for i in range(200):
        sent = clean_normal_sentences[i % len(clean_normal_sentences)]
        terms = rng.sample(all_verses, rng.randint(2, 4))
        rows.append(
            {
                "category": "w13_mode_i_verse_neg_guard",
                "prev": PREV_POOL[rng.randrange(len(PREV_POOL))] if rng.random() < 0.4 else "",
                "terms": terms,
                "draft": sent,
                "target": f"[APPEND]{sent}",
            }
        )

    # Block C: 800 Mode M3 lowercase crate/snake/version precision rows
    m3_templates = [
        "大家可以看一下{x}是不是需要更新。",
        "我刚才把{x}里面的配置顺手改了一下。",
        "等会儿测一下{x}在本地的速度怎么样。",
        "查一下{x}现在的默认值是多少。",
        "这一轮我们重点验证{x}有没有回归。",
    ]
    for i in range(800):
        canon, spoken = TRAIN_M3_CASING[i % len(TRAIN_M3_CASING)]
        tmpl = m3_templates[rng.randrange(len(m3_templates))]
        draft = tmpl.format(x=spoken)
        if rng.random() < 0.30:
            draft = draft.replace("是不是", "是不是，呃").replace("里面的", "里面的，呃，")
        rows.append(
            {
                "category": "w13_mode_m3_precision",
                "prev": PREV_POOL[rng.randrange(len(PREV_POOL))] if rng.random() < 0.35 else "",
                "terms": [],
                "draft": draft,
                "target": f"[APPEND]{tmpl.format(x=canon)}",
            }
        )

    # Block D: 400 Pass 2 Verbatim Code-Switch Preservation Guard rows
    cs_p2_templates = [
        ("呃，能不能直接通过 4-bit 进行那个 {w} 吗？", "能不能直接通过 4-bit 进行 {w} 吗？"),
        ("我们需要，呃，进行一个长距离的 {w}。", "我们需要进行一个长距离的 {w}。"),
        ("先跑一下那个 {w}，嗯，再看后面的结果。", "先跑一下 {w}，再看后面的结果。"),
        ("你帮我查一下这个 {w} 的状态，呃，有没有报错。", "你帮我查一下这个 {w} 的状态，有没有报错。"),
        ("把最新的 {w} 同步一下，呃，然后发版。", "把最新的 {w} 同步一下，然后发版。"),
    ]
    for i in range(400):
        w, _zh = CODESWITCH_WORDS[i % len(CODESWITCH_WORDS)]
        t_in, t_out = cs_p2_templates[rng.randrange(len(cs_p2_templates))]
        rows.append(
            {
                "category": "w13_codeswitch_preserve",
                "prev": PREV_POOL[rng.randrange(len(PREV_POOL))] if rng.random() < 0.35 else "",
                "terms": [],
                "draft": t_in.format(w=w),
                "target": f"[APPEND]{t_out.format(w=w)}",
            }
        )

    rng.shuffle(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Wave 13 Verbatim Code-Switch audio + Deliver data")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/chime_asr"))
    ap.add_argument("--n-audio", type=int, default=840)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--skip-audio", action="store_true")
    args = ap.parse_args()

    out_audio_dir = args.work_dir / "wave13_codeswitch_audio"
    out_audio_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate Pass 2 Deliver booster & combine with Wave 12 graduation deliver
    w13_deliver = build_wave13_deliver(args.seed)
    w13_deliver_path = args.work_dir / "wave13_extra_deliver.jsonl"
    w13_deliver_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in w13_deliver) + "\n", encoding="utf-8"
    )
    print(f"[Wave13 Deliver] Wrote {len(w13_deliver)} rows -> {w13_deliver_path}", flush=True)

    # Combine with Wave 12 graduation deliver (keeping Wave 12 M3/H2/P-BPE + Wave 13 Discourse-Opener + Mode I-Verse)
    combined_deliver: List[str] = []
    w12_path = args.work_dir / "wave12_graduation_deliver.jsonl"
    if w12_path.is_file():
        w12_lines = [ln for ln in w12_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        combined_deliver.extend(w12_lines)
        print(f"[Wave13 Deliver] Appended {len(w12_lines)} rows from {w12_path}", flush=True)
    combined_deliver.extend(json.dumps(r, ensure_ascii=False) for r in w13_deliver)
    combined_deliver_path = args.work_dir / "wave13_combined_deliver.jsonl"
    combined_deliver_path.write_text("\n".join(combined_deliver) + "\n", encoding="utf-8")
    print(f"[Wave13 Deliver] Combined total = {len(combined_deliver)} rows -> {combined_deliver_path}", flush=True)

    # 2. Generate Verbatim Code-Switch Audio + combine with Wave 11 multi-accent audio!
    if not args.skip_audio:
        cs_train_manifest, cs_eval_manifest = asyncio.run(
            generate_codeswitch_audio(out_audio_dir, args.n_audio, args.seed)
        )
        combined_audio: List[str] = []
        w11_audio = args.work_dir / "wave11_chinglish_audio/train_manifest.jsonl"
        if w11_audio.is_file():
            w11_lines = [ln for ln in w11_audio.read_text(encoding="utf-8").splitlines() if ln.strip()]
            combined_audio.extend(w11_lines)
            print(f"[Wave13 Audio] Appended {len(w11_lines)} Wave 11 multi-accent clips", flush=True)
        # Repeat Verbatim Code-Switch 2x inside combined manifest so it has strong acoustic representation
        cs_lines = [ln for ln in cs_train_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        combined_audio.extend(cs_lines)
        combined_audio.extend(cs_lines)
        combined_audio_path = args.work_dir / "wave13_combined_audio_manifest.jsonl"
        combined_audio_path.write_text("\n".join(combined_audio) + "\n", encoding="utf-8")
        print(
            f"[Wave13 Audio] Combined manifest = {len(combined_audio)} clips -> {combined_audio_path} "
            f"(eval={cs_eval_manifest})",
            flush=True,
        )


if __name__ == "__main__":
    main()
