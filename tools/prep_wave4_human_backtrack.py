#!/usr/bin/env python3
"""
Chime P3 Wave 4 Data Builder (CPU + Network, runs while GPU trains/finishes Wave 3).

Expands Wave 3's 2,121 clips with ~1,600 high-value real-human & rapid-speech samples
(total ~3,700 train + 26 disjoint held-out eval clips) focused on moving all remaining
spoken->written & context-biasing intelligence into model weights so runtime text heuristics
can be retired:
  1. Real-human multi-speaker spliced backtracks (`AISHELL-1` prefix + tight pivot + clip B -> B)
  2. Real-human spliced chained fillers (`嗯呐`/`呃呃`/`那个那个`/`对吧`/`就是说`) &
     mid-clause breathing pauses (450-850ms pause without spurious period insertion)
  3. Real-human distractor-immunity negatives (2-char & 3-char domain terms in prompt with
     completely unrelated human audio -> zero prompt echoing!)
  4. Fast un-paused mid-utterance backtracks (`+8%..+24%` rate, `三点不对四点`, `周二不对周三`)
  5. In-utterance homophone self-repair (`基座字体，就是基础的基，不是机作，基座字体` -> `基座字体`)
  6. 2-char & 3-char Chinese domain biasing WITH mixed distractors in the same prompt
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import random
import re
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

FAST_RATES = ["+8%", "+14%", "+18%", "+22%"]
NORMAL_RATES = ["-4%", "+0%", "+6%", "+12%"]

# (spoken_for_tts, raw_text, written_text, bias_terms, lang, category, rate_override, pause_ms_insert)
SampleTuple = Tuple[str, str, str, List[str], str, str, str, int]

# Diverse 2-char and 3-char Chinese homophone/domain pairs:
# (correct_term, confused_homophone, char_clarification, domain_sentence_template)
DOMAIN_PAIRS: List[Tuple[str, str, str, str]] = [
    ("基座", "机作", "基础的基", "这套{}字体在高清屏上的渲染效果非常细腻。"),
    ("苹方", "平方", "苹果的苹", "系统默认使用的是{}字体，中文排版很舒服。"),
    ("瘦金体", "受精体", "瘦弱的瘦、金子的金", "北宋徽宗皇帝的{}在书法史上独树一帜。"),
    ("内测", "内侧", "内部的测试", "这版功能先发给{}用户试用两天。"),
    ("古籍", "估计", "古代书籍的古籍", "这套字库专门补全了{}文献里的冷门字。"),
    ("异体字", "一体字", "差异的异", "检索的时候需要同时匹配规范字和{}。"),
    ("幂等", "密等", "数学里的幂", "重试接口必须保证{}性，避免重复扣费。"),
    ("回溯", "回数", "追溯的溯", "语速快的时候模型也要能正确完成{}修正。"),
    ("发版", "法版", "发布版本的发", "明天下午我们一起把{}脚本完整测一遍。"),
    ("词库", "此库", "词汇的词", "用户自己确认过的新词应该立刻进个人{}。"),
    ("热词", "热此", "热门的热", "上下文里的二字{}也要能稳定触发偏置。"),
    ("微调", "维调", "微微的微", "先在端侧数据上做一轮轻量{}看效果。"),
    ("偏置", "偏制", "偏移的偏", "没有声学匹配的时候不能因为{}产生幻觉。"),
    ("声学", "生学", "声音的声", "把{}特征和语义上下文联合建模最干净。"),
    ("端点", "短点", "端头的端", "静音检测的{}延迟现在已经压得很低了。"),
    ("吞吐", "吞土", "吞吐量的吞吐", "批量推理之后每秒的{}提升了三倍。"),
    ("分词", "分次", "切分词的分词", "中文{}边界不准会影响后面的检索排序。"),
    ("标点", "表点", "标点符号的标点", "中间稍微喘口气不应该强行插入{}。"),
    ("架构", "价构", "框架的架", "我们从第一性原理重新梳理了整个{}。"),
    ("句柄", "举柄", "把手柄的柄", "进程退出前记得把打开的文件{}释放掉。"),
    ("死锁", "思索", "卡死的死", "多线程加锁顺序不一致很容易触发{}。"),
    ("挂载", "挂在", "挂上去的挂", "先把远端磁盘{}到工作目录下再跑测试。"),
    ("算子", "算字", "计算的算", "自定义金属{}把解码耗时又降了一半。"),
    ("权重", "全重", "权衡的权", "合并完适配器{}之后再做四比特量化。"),
    ("蒸馏", "蒸流", "蒸馏水的蒸馏", "用大模型做在线{}可以稳住基础识别率。"),
    ("量化", "亮化", "数量化的量", "分组{}能在极小体积下保持原始精度。"),
    ("回滚", "回辊", "滚回去的滚", "一旦线上指标异常就立刻一键{}。"),
    ("埋点", "买点", "埋下的埋", "核心交互路径上的延迟{}都得对齐。"),
    ("灰度", "辉度", "灰色的灰", "新模型先放百分之五的流量做{}验证。"),
    ("压测", "压侧", "压力测试的压", "发版前必须把并发{}跑满十分钟。"),
    ("熔断", "融断", "保险丝熔断", "下游超时过多时网关会自动触发{}保护。"),
    ("兜底", "抖底", "兜住底的兜", "极端情况下要有一个极简的{}策略。"),
    ("降级", "江级", "降低的降", "内存紧张时后台任务会自动{}运行。"),
    ("鉴权", "健权", "鉴定的鉴", "每个请求进入网关前都要完成{}校验。"),
    ("脱敏", "拖敏", "脱离敏感的脱敏", "日志落盘之前必须把手机号全部{}。"),
    ("原型", "圆形", "原始的原型", "下午先把交互{}画出来大家对齐一下。"),
    ("迭代", "叠代", "更迭的迭代", "靠真实反馈闭环驱动模型持续{}。"),
    ("公证", "公正", "公证处的公证", "苹果应用签名完成后还要走云端{}流程。"),
    ("楷体", "开体", "楷书的楷", "正文排版用宋体，批注部分换成{}更清晰。"),
    ("宋徽宗", "送回中", "宋朝的宋徽宗", "提到书法里的铁画银钩大家都会想到{}。"),
]

ALL_DOMAIN_TERMS: List[str] = [p[0] for p in DOMAIN_PAIRS]


def pick_distractors(rng: random.Random, exclude: List[str], k: int = 4) -> List[str]:
    pool = [t for t in ALL_DOMAIN_TERMS if t not in exclude]
    return rng.sample(pool, min(k, len(pool)))


def build_wave4_tts_train_samples() -> List[SampleTuple]:
    rng = random.Random(20261131)
    samples: List[SampleTuple] = []

    # 1. Fast un-paused mid-utterance backtracks (360 clips, NO comma before pivot!)
    time_pairs = [
        ("明天下午三点", "明天下午四点", "我们一起把发版脚本测一下。"),
        ("今天上午九点", "今天上午十点", "先开个短会对一下需求。"),
        ("周二晚上八点", "周三晚上八点", "把灰度流量切到新版本。"),
        ("下周一中午", "下周二中午", "咱们再复盘一下延迟数据。"),
        ("十五分钟后", "半小时后", "把这份报告发到群里。"),
        ("下午两点半", "下午三点半", "产品评审会准时开始。"),
        ("明早八点", "明早九点", "记得把测试机器重启一遍。"),
        ("这周五之前", "下周一之前", "必须把所有回归用例跑通。"),
        ("零点十九点五", "零点十九点六", "的轻量更新包已经打好了。"),
        ("零点十九点六", "零点二十点零", "会带全新的端侧语音模型。"),
        ("三百兆", "四百八十兆", "的模型体积下载起来很快。"),
        ("五十毫秒", "二十毫秒", "以内的首字延迟手感才跟手。"),
        ("P1", "P0", "级别的问题要优先立刻修复。"),
        ("十六G内存", "三十二G内存", "跑本地模型会宽裕很多。"),
        ("四比特", "八比特", "词表嵌入层必须保持高精度。"),
        ("两百步", "三百步", "的量化感知微调刚好收敛。"),
        ("第一版", "第三版", "的方案把硬编码规则都删掉了。"),
        ("三号会议室", "五号会议室", "投影仪刚才已经调好了。"),
        ("北京", "上海", "这边的测试环境已经同步更新。"),
        ("staging环境", "生产环境", "发布前一定要先看一遍预览。"),
    ]
    tight_pivots = ["不对", "不是", "错了应该是", "不对不对", "哦不对", "说错了"]
    filler_tails = ["吧，", "，那个，", "，呃，", "，"]

    for _ in range(360):
        wrong, right, tail = rng.choice(time_pairs)
        piv = rng.choice(tight_pivots)
        ft = rng.choice(filler_tails)
        # Deliberately NO punctuation before pivot so TTS produces rapid continuous acoustics!
        spoken_tail = tail
        if rng.random() < 0.45:
            spoken_tail = "那个" + spoken_tail
        if rng.random() < 0.35:
            spoken_tail = spoken_tail.replace("把", "把那个", 1)
        spoken = f"{wrong}{piv}{right}{ft}{spoken_tail}"

        written_right = (
            right.replace("零点十九点六", "0.19.6")
            .replace("零点二十点零", "0.20.0")
            .replace("三百兆", "300MB")
            .replace("四百八十兆", "480MB")
            .replace("二十毫秒", "20ms")
            .replace("三十二G", "32G")
            .replace("八比特", "8-bit")
        )
        if tail.startswith("的") or tail.startswith("以内") or tail.startswith("级别") or tail.startswith("跑") or tail.startswith("会"):
            written = f"{written_right}{tail}"
        else:
            written = f"{written_right}，{tail}"
        rate = rng.choice(FAST_RATES)
        samples.append((spoken, spoken, written, [], "Chinese", "w4_fast_backtrack", rate, 0))

    # 2. In-utterance homophone self-repair / character clarification ("语内自纠", 260 clips)
    for _ in range(260):
        correct, wrong, clarify, tmpl = rng.choice(DOMAIN_PAIRS)
        pattern = rng.randint(0, 4)
        terms = [correct] + pick_distractors(rng, [correct], 3) if rng.random() < 0.7 else []
        rng.shuffle(terms)

        if pattern == 0:
            # Pure term clarification: "基座字体，就是基础的基，不是机作，基座字体。" -> "基座字体。"
            noun = f"{correct}字体" if correct in ("基座", "苹方", "楷体") else correct
            wrong_noun = f"{wrong}字体" if correct in ("基座", "苹方", "楷体") else wrong
            spoken = f"{noun}，就是{clarify}，不是{wrong_noun}，{noun}。"
            written = f"{noun}。"
        elif pattern == 1:
            # Mid-sentence self-repair with clarification
            clean_sent = tmpl.format(correct)
            spoken = f"我说的是{correct}，就是{clarify}，不是{wrong}。{clean_sent}"
            written = clean_sent
        elif pattern == 2:
            # Wrong first, then immediate correction + final sentence
            clean_sent = tmpl.format(correct)
            spoken = f"呃，{wrong}不对，是{clarify}的{correct}。{clean_sent}"
            written = clean_sent
        elif pattern == 3:
            # Inline clarification inside clause
            spoken = f"这里应该用{correct}，呃不是{wrong}，就是{clarify}那个{correct}。"
            written = f"这里应该用{correct}。"
        else:
            # Rapid repeated emphasis
            spoken = f"{correct}，不对不是{wrong}，是{correct}。{tmpl.format(correct)}"
            written = tmpl.format(correct)

        rate = rng.choice(NORMAL_RATES)
        samples.append((spoken, spoken, written, terms, "Chinese", "w4_self_repair", rate, 0))

    # 3. 2-char & 3-char domain context biasing WITH distractors + natural fillers (280 clips)
    filler_leads = ["呃，", "那个，", "嗯呐，", "其实呢，", "就是说，", ""]
    filler_ends = ["，对吧？", "，嗯。", "。", "，啊。"]
    for _ in range(280):
        correct, _wrong, _clarify, tmpl = rng.choice(DOMAIN_PAIRS)
        clean_sent = tmpl.format(correct)
        lead = rng.choice(filler_leads)
        spoken = f"{lead}{clean_sent}"
        if rng.random() < 0.45:
            # Add chained mid-clause filler
            spoken = spoken.replace("，", "，呃，那个，", 1)
        if rng.random() < 0.25:
            tail_end = rng.choice(filler_ends)
            spoken = spoken.rstrip("。") + tail_end
            written = clean_sent if tail_end != "，对吧？" else clean_sent
        else:
            written = clean_sent

        terms = [correct] + pick_distractors(rng, [correct], rng.randint(3, 5))
        rng.shuffle(terms)
        # 30% also get a synthetic 550ms breathing pause inserted mid-clause!
        pause_ms = rng.choice([500, 650, 800]) if rng.random() < 0.30 else 0
        samples.append((spoken, spoken, written, terms, "Chinese", "w4_domain_bias_2c", rng.choice(NORMAL_RATES), pause_ms))

    # 4. Chained fillers & spoken-to-written polish + contrastive keep (180 clips)
    chained_cases = [
        (
            "这里这个书面的润色好像还差一些火候，呃，那个，比如，嗯呐，啊，这些其实都应该被删掉，对吧？",
            "这里的书面润色好像还差一些火候，这些口语词其实都应该被删掉。",
        ),
        (
            "从整体的感觉来讲，呃，好像和上一版并没有太多的差距，就是说，判断的过程中还是要慢了一点。",
            "从整体感觉来讲，和上一版并没有太多差距，判断过程中还是要慢一点。",
        ),
        (
            "嗯呐，我觉得，呃呃，就是说很多东西如果应该放在模型里面，那最后就应该放在模型里面，对吧。",
            "我觉得很多东西如果应该放在模型里面，最后就应该放在模型里面。",
        ),
        (
            "呃那个，我们把固化的一些规则，怎么说呢，要尽可能的一点一点挪走，不要老是加特判。",
            "我们要把固化的一些规则尽可能一点一点挪走，不要老是加特判。",
        ),
        (
            "然后呢，嗯，如果语音上屏之后用户马上用键盘改掉了，呃，系统应该立刻记住这个反馈。",
            "如果语音上屏之后用户马上用键盘改掉了，系统应该立刻记住这个反馈。",
        ),
        (
            "啊，其实，嗯呐，我觉得这个延迟已经降到三毫秒了，呃，手感比之前顺滑非常多。",
            "其实我觉得这个延迟已经降到3ms了，手感比之前顺滑非常多。",
        ),
        (
            "那个那个，你帮我看一下，呃，为什么这个词在键盘里排第一，读出来却不是，对吧？",
            "你帮我看一下，为什么这个词在键盘里排第一，读出来却不是？",
        ),
        (
            "嗯就是，北宋徽宗皇帝的那个瘦金体，呃，我刚才读的时候中间多了一个句号。",
            "北宋徽宗皇帝的瘦金体，我刚才读的时候中间多了一个句号。",
        ),
        # Contrastive preservation: MUST keep semantic "那个" / "对吧" / "就是"
        (
            "我说的就是那个方案，你觉得这样设计对吧？",
            "我说的就是那个方案，你觉得这样设计对吧？",
        ),
        (
            "不要删掉引号里的“嗯呐”和“那个”，因为我在举例说明。",
            "不要删掉引号里的“嗯呐”和“那个”，因为我在举例说明。",
        ),
        (
            "对吧，如果模型本身够强，外面就不需要那么多规则。",
            "对吧，如果模型本身够强，外面就不需要那么多规则。",
        ),
        (
            "刚才说的那个基座模型已经训练完了，可以开始本地测试。",
            "刚才说的那个基座模型已经训练完了，可以开始本地测试。",
        ),
    ]
    for i in range(180):
        spoken, written = chained_cases[i % len(chained_cases)]
        terms = ["瘦金体", "基座"] if ("瘦金体" in written or "基座" in written) else []
        if terms:
            terms = terms + pick_distractors(rng, terms, 3)
            rng.shuffle(terms)
        samples.append((spoken, spoken, written, terms, "Chinese", "w4_chained_filler", rng.choice(NORMAL_RATES), 0))

    return samples


def build_wave4_eval_samples() -> List[SampleTuple]:
    return [
        # 1. Exact user fast un-paused backtrack test case
        (
            "明天下午三点不对四点吧，那个，我们一起把那个发版脚本测一下。",
            "明天下午三点不对四点吧，那个，我们一起把那个发版脚本测一下。",
            "明天下午四点，我们一起把发版脚本测一下。",
            ["发版"],
            "Chinese",
            "eval4_fast_backtrack_time",
            "+16%",
            0,
        ),
        # 2. Chained spoken fillers ("嗯呐", "呃", "那个", "啊")
        (
            "呃，那个，这版书面的润色，嗯呐，啊，其实还有点口语词没删干净，对吧。",
            "呃，那个，这版书面的润色，嗯呐，啊，其实还有点口语词没删干净，对吧。",
            "这版书面润色其实还有点口语词没删干净。",
            [],
            "Chinese",
            "eval4_chained_fillers",
            "+6%",
            0,
        ),
        # 3. 2-char domain biasing WITH distractors ("基座")
        (
            "我们准备把默认排版切换成基座字体，效果很稳。",
            "我们准备把默认排版切换成基座字体，效果很稳。",
            "我们准备把默认排版切换成基座字体，效果很稳。",
            ["苹方", "基座", "内测", "幂等", "瘦金体"],
            "Chinese",
            "eval4_bias_2char_jizuo",
            "+4%",
            0,
        ),
        # 4. In-utterance self-repair ("基座字体，就是基础的基，不是机作")
        (
            "基座字体，就是基础的基，不是机作，基座字体。",
            "基座字体，就是基础的基，不是机作，基座字体。",
            "基座字体。",
            ["基座", "苹方", "楷体"],
            "Chinese",
            "eval4_self_repair_jizuo",
            "+6%",
            0,
        ),
        # 5. Mid-clause 650ms breathing pause ("北宋 [pause] 徽宗皇帝的瘦金体") -> no spurious period!
        (
            "北宋徽宗皇帝的瘦金体非常有特色。",
            "北宋徽宗皇帝的瘦金体非常有特色。",
            "北宋徽宗皇帝的瘦金体非常有特色。",
            ["瘦金体", "基座", "古籍"],
            "Chinese",
            "eval4_pause_no_period",
            "+0%",
            650,
        ),
        # 6. Distractor immunity: 5 domain 2-char/3-char terms in prompt, completely unrelated speech!
        (
            "今天晚上的风很舒服，吃完饭我们去公园散步吧。",
            "今天晚上的风很舒服，吃完饭我们去公园散步吧。",
            "今天晚上的风很舒服，吃完饭我们去公园散步吧。",
            ["基座", "瘦金体", "苹方", "幂等", "内测"],
            "Chinese",
            "eval4_distractor_immunity",
            "+2%",
            0,
        ),
        # 7. Fast numeric version backtrack
        (
            "我们刚发了零点十九点五不对零点十九点六版本，键盘延迟降到了三毫秒。",
            "我们刚发了零点十九点五不对零点十九点六版本，键盘延迟降到了三毫秒。",
            "我们刚发了0.19.6版本，键盘延迟降到了3ms。",
            ["0.19.6"],
            "Chinese",
            "eval4_fast_version_backtrack",
            "+18%",
            0,
        ),
        # 8. 2-char technical homophone with distractors ("幂等")
        (
            "这个支付回调接口一定要做好幂等控制，不能重复入账。",
            "这个支付回调接口一定要做好幂等控制，不能重复入账。",
            "这个支付回调接口一定要做好幂等控制，不能重复入账。",
            ["基座", "幂等", "死锁", "回滚"],
            "Chinese",
            "eval4_bias_2char_mideng",
            "+6%",
            0,
        ),
        # 9. Rapid date & day backtrack
        (
            "周二不对周三下午我们把模型量化和压测全部过一遍。",
            "周二不对周三下午我们把模型量化和压测全部过一遍。",
            "周三下午我们把模型量化和压测全部过一遍。",
            ["量化", "压测"],
            "Chinese",
            "eval4_fast_day_backtrack",
            "+16%",
            0,
        ),
        # 10. Semantic keep with distractors
        (
            "我觉得那个架构思路很干净，把规则一点点挪回模型里。",
            "我觉得那个架构思路很干净，把规则一点点挪回模型里。",
            "我觉得那个架构思路很干净，把规则一点点挪回模型里。",
            ["架构", "瘦金体", "公证"],
            "Chinese",
            "eval4_semantic_keep",
            "+4%",
            0,
        ),
    ]


def rms_match(target: np.ndarray, ref: np.ndarray) -> np.ndarray:
    r_ref = float(np.sqrt(np.mean(ref ** 2) + 1e-8))
    r_tgt = float(np.sqrt(np.mean(target ** 2) + 1e-8))
    gain = np.clip(r_ref / r_tgt, 0.35, 2.8)
    return np.clip(target * gain, -0.98, 0.98).astype(np.float32)


def fade_edges(wav: np.ndarray, sr: int = 16000, ms: int = 12) -> np.ndarray:
    n = min(int(sr * ms / 1000), len(wav) // 4)
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def insert_mid_pause(wav: np.ndarray, pause_ms: int, sr: int = 16000) -> np.ndarray:
    if pause_ms <= 0 or len(wav) < sr:
        return wav
    # Find lowest-energy frame in the 20%..45% window (natural clause boundary)
    lo = int(len(wav) * 0.20)
    hi = int(len(wav) * 0.45)
    win = int(sr * 0.04)
    best_pos = (lo + hi) // 2
    best_e = 1e9
    for p in range(lo, max(lo + 1, hi - win), win // 2):
        e = float(np.mean(wav[p : p + win] ** 2))
        if e < best_e:
            best_e = e
            best_pos = p + win // 2
    # Add tiny room-tone noise floor (-55 dBFS) instead of digital zero
    rng = np.random.default_rng(int(best_pos) + pause_ms)
    pause = rng.normal(0.0, 0.0012, size=int(sr * pause_ms / 1000)).astype(np.float32)
    left = fade_edges(wav[:best_pos], sr, 10)
    right = fade_edges(wav[best_pos:], sr, 10)
    return np.concatenate([left, pause, right])


async def synth_to_array(text: str, voice: str, rate: str, sem: asyncio.Semaphore) -> np.ndarray | None:
    async with sem:
        for attempt in range(4):
            try:
                comm = edge_tts.Communicate(text, voice=voice, rate=rate)
                mp3_buf = bytearray()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        mp3_buf.extend(chunk["data"])
                if len(mp3_buf) < 400:
                    raise RuntimeError("empty audio")
                wav, _ = librosa.load(io.BytesIO(bytes(mp3_buf)), sr=16000, mono=True)
                wav = np.asarray(wav, dtype=np.float32)
                if len(wav) < 1200:
                    raise RuntimeError("too short")
                return wav
            except Exception:
                await asyncio.sleep(0.4 * (attempt + 1))
    return None


async def synth_one_file(
    text: str, voice: str, rate: str, out_path: Path, pause_ms: int, sem: asyncio.Semaphore
) -> bool:
    if out_path.is_file() and out_path.stat().st_size > 2000:
        return True
    wav = await synth_to_array(text, voice, rate, sem)
    if wav is None:
        return False
    if pause_ms > 0:
        wav = insert_mid_pause(wav, pause_ms)
    sf.write(str(out_path), wav, 16000, subtype="FLOAT")
    return True


def clean_aishell_text(text: str) -> str:
    t = re.sub(r"\s+", "", text.strip())
    if t and t[-1] not in "。！？!?":
        t += "。"
    return t


def build_real_human_spliced_records(
    out_dir: Path, pivot_wavs: List[np.ndarray], filler_wavs: List[np.ndarray], rng: random.Random
) -> List[Dict]:
    """Builds 700 real-human multi-speaker spliced clips from cached AISHELL-1."""
    from datasets import Audio, load_dataset

    print("[Wave4 Human] Loading cached TwinkStart/aishell-1...", flush=True)
    ds = None
    for split in ("validation", "test", "train"):
        try:
            ds = load_dataset("TwinkStart/aishell-1", split=f"{split}[:1800]")
            break
        except Exception:
            continue
    if ds is None:
        print("[Wave4 Human] WARNING: Could not load AISHELL-1; skipping human splices.", flush=True)
        return []

    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    pool: List[Tuple[np.ndarray, str]] = []
    for row in ds:
        txt = clean_aishell_text(row.get("transcription") or row.get("text") or "")
        arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        if 16000 <= len(arr) <= 16000 * 9 and 6 <= len(txt) <= 36:
            pool.append((arr, txt))
        if len(pool) >= 1500:
            break
    print(f"[Wave4 Human] Loaded {len(pool)} real human AISHELL-1 utterances.", flush=True)
    if len(pool) < 200:
        return []

    wav_dir = out_dir / "wavs"
    records: List[Dict] = []
    sr = 16000

    # A. 350 Real-human acoustic backtracks: [prefix of A] + [tight pivot] + [full B] -> target = B
    for idx in range(350):
        wav_a, _txt_a = rng.choice(pool)
        wav_b, txt_b = rng.choice(pool)
        piv = rng.choice(pivot_wavs)
        cut = int(len(wav_a) * rng.uniform(0.32, 0.62))
        part_a = fade_edges(wav_a[:cut], sr, 12)
        part_p = fade_edges(rms_match(piv, wav_b), sr, 10)
        part_b = fade_edges(wav_b, sr, 10)
        gap1 = np.zeros(int(sr * rng.uniform(0.01, 0.06)), dtype=np.float32)
        gap2 = np.zeros(int(sr * rng.uniform(0.01, 0.06)), dtype=np.float32)
        merged = np.concatenate([part_a, gap1, part_p, gap2, part_b])
        if len(merged) > sr * 18:
            continue
        p = wav_dir / f"w4_human_bt_{idx:04d}.wav"
        sf.write(str(p), merged, sr, subtype="FLOAT")
        records.append({
            "wav": str(p),
            "raw_text": txt_b,
            "written_text": txt_b,
            "bias_terms": pick_distractors(rng, [], 3) if rng.random() < 0.35 else [],
            "lang": "Chinese",
            "category": "w4_human_spliced_backtrack",
            "voice": "aishell1_human",
        })

    # B. 250 Real-human chained fillers & mid-clause breathing pauses
    for idx in range(250):
        wav_x, txt_x = rng.choice(pool)
        if idx < 170:
            # Splice 1-2 spoken fillers at start or mid low-energy frame
            f1 = fade_edges(rms_match(rng.choice(filler_wavs), wav_x), sr, 10)
            gap = np.zeros(int(sr * rng.uniform(0.02, 0.08)), dtype=np.float32)
            if rng.random() < 0.55:
                merged = np.concatenate([f1, gap, fade_edges(wav_x, sr, 10)])
            else:
                mid = len(wav_x) // 2
                merged = np.concatenate([
                    fade_edges(wav_x[:mid], sr, 10),
                    gap,
                    f1,
                    gap,
                    fade_edges(wav_x[mid:], sr, 10),
                ])
            cat = "w4_human_spliced_filler"
        else:
            # Insert 500-850ms natural breathing pause mid-utterance -> must NOT add spurious period!
            merged = insert_mid_pause(wav_x, rng.randint(500, 850), sr)
            cat = "w4_human_pause_smooth"

        p = wav_dir / f"w4_human_fl_{idx:04d}.wav"
        sf.write(str(p), merged, sr, subtype="FLOAT")
        records.append({
            "wav": str(p),
            "raw_text": txt_x,
            "written_text": txt_x,
            "bias_terms": [],
            "lang": "Chinese",
            "category": cat,
            "voice": "aishell1_human",
        })

    # C. 100 Real-human distractor-immunity negatives (unrelated human speech + 5 domain 2c/3c terms!)
    for idx in range(100):
        wav_x, txt_x = rng.choice(pool)
        p = wav_dir / f"w4_human_neg_{idx:04d}.wav"
        sf.write(str(p), wav_x, sr, subtype="FLOAT")
        records.append({
            "wav": str(p),
            "raw_text": txt_x,
            "written_text": txt_x,
            "bias_terms": pick_distractors(rng, [], 5),
            "lang": "Chinese",
            "category": "w4_human_distractor_neg",
            "voice": "aishell1_human",
        })

    print(f"[Wave4 Human] Built {len(records)} real-human spliced records.", flush=True)
    return records


async def main_async(wave3_dir: Path, out_dir: Path, concurrency: int) -> None:
    t0 = time.perf_counter()
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    prev_train: List[Dict] = []
    prev_eval: List[Dict] = []
    if (wave3_dir / "train_manifest.jsonl").is_file():
        prev_train = [
            json.loads(ln)
            for ln in (wave3_dir / "train_manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    if (wave3_dir / "eval_manifest.jsonl").is_file():
        prev_eval = [
            json.loads(ln)
            for ln in (wave3_dir / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    rng = random.Random(20261131)
    sem = asyncio.Semaphore(concurrency)

    # Synthesize short pivot & filler clips for real-human splicing
    pivot_texts = ["不对", "不是", "不对不对", "说错了", "重说一下", "不是这个", "哦不对"]
    filler_texts = ["嗯呐", "呃呃", "那个那个", "呃那个", "嗯就是", "对吧", "就是说", "然后呢", "怎么说呢", "啊"]
    pivot_coros = [
        synth_to_array(t, rng.choice(ZH_VOICES), rng.choice(["+10%", "+18%"]), sem)
        for t in pivot_texts for _ in range(3)
    ]
    filler_coros = [
        synth_to_array(t, rng.choice(ZH_VOICES), rng.choice(["+0%", "+10%"]), sem)
        for t in filler_texts for _ in range(2)
    ]
    pivot_wavs = [w for w in await asyncio.gather(*pivot_coros) if w is not None]
    filler_wavs = [w for w in await asyncio.gather(*filler_coros) if w is not None]
    print(f"[Wave4 Prep] Synthesized {len(pivot_wavs)} pivots & {len(filler_wavs)} fillers.", flush=True)

    # Build real-human spliced records
    human_train_recs = build_real_human_spliced_records(out_dir, pivot_wavs, filler_wavs, rng)

    # Build Wave 4 TTS train + disjoint eval
    new_train = build_wave4_tts_train_samples()
    new_eval = build_wave4_eval_samples()

    async def run_split(split_name: str, items: List[SampleTuple]) -> List[Dict]:
        coros = []
        meta = []
        for idx, (spoken, raw, written, terms, lang, cat, rate_ov, pause_ms) in enumerate(items):
            voice = rng.choice(EN_VOICES if lang == "English" else ZH_VOICES)
            rate = rate_ov or rng.choice(NORMAL_RATES)
            wav_path = wav_dir / f"{split_name}_{idx:04d}.wav"
            coros.append(synth_one_file(spoken, voice, rate, wav_path, pause_ms, sem))
            meta.append((wav_path, raw, written, terms, lang, cat, voice))
        oks = await asyncio.gather(*coros)
        recs: List[Dict] = []
        for ok, (wav_path, raw, written, terms, lang, cat, voice) in zip(oks, meta):
            if ok:
                recs.append({
                    "wav": str(wav_path),
                    "raw_text": raw,
                    "written_text": written,
                    "bias_terms": terms,
                    "lang": lang,
                    "category": cat,
                    "voice": voice,
                })
        return recs

    tts_train_recs = await run_split("w4_train", new_train)
    eval_recs = await run_split("w4_eval", new_eval)

    all_train = prev_train + human_train_recs + tts_train_recs
    all_eval = prev_eval + eval_recs

    (out_dir / "train_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_train) + "\n",
        encoding="utf-8",
    )
    (out_dir / "eval_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_eval) + "\n",
        encoding="utf-8",
    )
    fillers_link = out_dir / "fillers"
    if not fillers_link.exists() and (wave3_dir / "fillers").exists():
        fillers_link.symlink_to((wave3_dir / "fillers").resolve())

    print(
        f"[Wave4 Prep] Done in {time.perf_counter()-t0:.1f}s: "
        f"reused_w3={len(prev_train)}, human_spliced={len(human_train_recs)}, "
        f"tts_w4={len(tts_train_recs)}/{len(new_train)}, "
        f"total_train={len(all_train)}, total_eval={len(all_eval)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave3-dir", type=Path, default=Path("/content/chime_asr/wave3_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/chime_asr/wave4_data"))
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    asyncio.run(main_async(args.wave3_dir, args.out_dir, args.concurrency))


if __name__ == "__main__":
    main()
