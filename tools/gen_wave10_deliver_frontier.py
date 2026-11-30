#!/usr/bin/env python3
"""
Chime Wave 10 Frontier Deliver Data Factory (runs on Colab A100-SXM4-40GB).

Generates +14,000 surgical high-signal pairs targeting four real-world desktop dictation bottlenecks
discovered in live Wave 8 testing:
  - Mode H (6,000): Long-form (80-220 char) disfluency, punctuation & clause-rhythm restructuring
    (stacked `，嗯，就是`/`这个`/`那个`, weak-pause fake periods after `就是。`/`里面。`/`。或者`/
    `。包括`/`。但是`, and fragmented comma-spam -> crisp written Chinese cadence).
  - Mode I (4,000): Phonetic-RAG personal entity homophone repair from dynamic `terms:` (with
    unrelated distractors + negative non-replacement cases like biology `受精卵` vs `terms: 瘦金体`).
  - Mode J (2,000): Zero-false-NOOP contrast (short/medium real utterances starting with `嗯`/`哦`/
    `其实`/`算了先看` -> `[APPEND]` vs genuine aborts -> `[NOOP]`).
  - Mode K (2,000): Chinese spoken character-disambiguation gloss resolution & elision (`骨架，
    骨头的骨、架子的架` or `古价骨头的骨架子的架` -> `骨架`, cleanly deleting the spoken gloss!).

Outputs:
  `/content/chime_asr/wave10_deliver_addon.jsonl` (14,000 train rows, zero 8-gram eval overlap)
  `/content/chime_asr/wave10_eval_extra.jsonl` (15 brand-new disjoint Wave 10 eval rows)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gen_wave6_teacher_deliver import generate_batch

# Pairs of `(target_entity, misheard_homophone, domain_context_hint, distractors)`
PHONETIC_RAG_ENTITIES: List[Tuple[str, str, str, List[str]]] = [
    ("瘦金体", "受精体", "书法字体/宋徽宗/笔画/排版", ["苹方", "基座", "上下文"]),
    ("上下文", "圣下门", "大模型/对话/输入法/记忆窗口", ["瘦金体", "幂等", "异体字"]),
    ("上下文", "上下面", "编程/提示词/输入法预测", ["基座", "量化", "词库"]),
    ("基座", "机作", "基座模型/基座字体/架构底座", ["苹方", "异体字", "微调"]),
    ("基座", "记做", "模型训练/底层框架/基础架构", ["量化", "上下文", "词表"]),
    ("异体字", "一体字", "汉字编码/字形/古籍排版", ["瘦金体", "苹方", "笔画"]),
    ("苹方", "平方", "macOS系统字体/界面渲染/中文字体", ["瘦金体", "基座", "字重"]),
    ("幂等", "密等", "分布式接口/重试机制/服务端设计", ["上下文", "缓存", "并发"]),
    ("幂等性", "密等性", "数据库写入/API设计/消息队列", ["基座", "异步", "索引"]),
    ("楷体", "开题", "中文字体/印刷排版/字库设计", ["瘦金体", "宋体", "黑体"]),
    ("宋体", "送体", "正文排版/学术论文/衬线字体", ["苹方", "异体字", "字距"]),
    ("词表", "辞表", "分词器/BPE裁剪/大语言模型", ["量化", "上下文", "基座"]),
    ("字错率", "自错率", "语音识别评测/声学模型/听写指标", ["量化", "延迟", "吞吐"]),
    ("投机解码", "投机解吗", "端侧推理加速/草稿验证/KV缓存", ["量化", "上下文", "词表"]),
    ("仿射量化", "反射量化", "4-bit压缩/MLX金属核/分组缩放", ["基座", "字错率", "词表"]),
    ("字形", "自行", "字体渲染/矢量轮廓/贝塞尔曲线", ["瘦金体", "异体字", "苹方"]),
    ("字重", "自重", "Bold/Regular/字体家族/排版层级", ["苹方", "宋体", "楷体"]),
    ("徽宗", "回宗", "北宋历史/书法艺术/瘦金千字文", ["瘦金体", "楷体", "字形"]),
    ("千字文", "签字文", "书法临摹/启蒙典籍/字体样本", ["瘦金体", "徽宗", "异体字"]),
    ("偏置", "编织", "语音识别实体召回/热词加权/提示词", ["上下文", "字错率", "词表"]),
    ("热词", "热瓷", "语音输入/专有名词召回/个人词库", ["偏置", "上下文", "基座"]),
    ("公证", "公正", "macOS应用发布/Apple签名/安装包", ["热更新", "签名", "构建"]),
    ("热更新", "热根新", "客户端发版/模型包下载/版本校验", ["公证", "签名", "词库"]),
    ("退格", "退哥", "键盘交互/删字重打/隐式纠错", ["热词", "上下文", "偏置"]),
    ("双拼", "双品", "小鹤双拼/自然码/拼音输入法方案", ["全拼", "模糊音", "词库"]),
    ("简拼", "检拼", "首字母缩写/拼音候选/束搜索", ["双拼", "模糊音", "词表"]),
    ("模糊音", "模胡音", "平翘舌/前后鼻音/方言容错", ["双拼", "简拼", "退格"]),
    ("候选词", "候选项", "输入法候选栏/排序重打分/首屏", ["双拼", "简拼", "词库"]),
    ("声学", "生学", "音频编码器/梅尔频谱/语音前端", ["词表", "字错率", "偏置"]),
    ("语料", "预料", "蒸馏数据集/去重清洗/模型训练", ["词表", "字错率", "基座"]),
]

# Spoken character-disambiguation gloss library:
# `(word, misheard_variants, gloss_variants)`
GLOSS_LIBRARY: List[Tuple[str, List[str], List[str]]] = [
    ("骨架", ["古价", "骨架"], ["骨头的骨、架子的架", "骨头的骨架子的架", "骨头的骨，架子的架"]),
    ("瘦金体", ["受精体", "瘦金体"], ["瘦小的瘦、金子的金", "瘦小的瘦金子的金", "胖瘦的瘦、黄金的金"]),
    ("基座", ["机作", "记做", "基座"], ["基础的基、座位的座", "基础的基座位的座", "基本的基、底座的座"]),
    ("幂等", ["密等", "幂等"], ["幂次的幂、相等的等", "幂次的幂相等的等", "乘幂的幂、等于的等"]),
    ("苹方", ["平方", "苹方"], ["苹果的苹、方向的方", "苹果的苹方向的方", "苹果的苹，方块的方"]),
    ("异体字", ["一体字", "异体字"], ["差异的异、字体的体", "不同的异、身体的体"]),
    ("严厉", ["颜力", "严厉"], ["严格的严、厉害的厉", "严肃的严、严厉的厉"]),
    ("张伟", ["章委", "张伟"], ["弓长张、伟大的伟", "弓长张伟大的伟"]),
    ("李明", ["黎鸣", "李明"], ["木子李、光明的明", "木子李光明的明"]),
    ("许愿", ["徐院", "许愿"], ["言午许、愿望的愿", "言午许愿望的愿"]),
    ("陈浩", ["程号", "陈浩"], ["耳东陈、浩大的浩", "耳东陈浩大的浩"]),
    ("吴磊", ["无雷", "吴磊"], ["口天吴、三个石头的磊", "口天吴三石磊"]),
    ("黄涛", ["皇滔", "黄涛"], ["草头黄、波涛的涛", "黄色的黄、海涛的涛"]),
    ("林静", ["临近", "林静"], ["双木林、安静的静", "双木林安静的静"]),
    ("周翔", ["舟降", "周翔"], ["周期的周、飞翔的翔"]),
    ("范式", ["饭食", "范式"], ["模范的范、格式的式", "范围的范、方式的式"]),
    ("矢量", ["实量", "矢量"], ["箭矢的矢、数量的重", "弓矢的矢、测量的量"]),
    ("收敛", ["手脸", "收敛"], ["收获的收、敛财的敛", "收集的收、内敛的敛"]),
    ("蒸馏", ["正流", "蒸馏"], ["蒸气的蒸、蒸馏的馏", "水蒸气的蒸、蒸馏的馏"]),
    ("偏置", ["编织", "偏置"], ["偏心的偏、放置的置", "偏移的偏、设置的置"]),
    ("回溯", ["会速", "回溯"], ["回来的回、追溯的溯", "返回的回、溯源的溯"]),
    ("锚点", ["毛点", "锚点"], ["铁锚的锚、点数的点", "船锚的锚、圆点的点"]),
    ("冗余", ["荣誉", "冗余"], ["冗长的冗、多余的余", "繁冗的冗、剩余的余"]),
    ("契约", ["起约", "契约"], ["默契的契、约定的约"]),
    ("阈值", ["预值", "阈值"], ["门阈的阈、数值的值"]),
    ("梯度", ["替度", "梯度"], ["楼梯的梯、温度的度"]),
    ("权重", ["全中", "权重"], ["权利的权、重量的重"]),
    ("吞吐", ["通途", "吞吐"], ["吞咽的吞、吐气的吐"]),
    ("缓存", ["换存", "缓存"], ["缓慢的缓、存储的存"]),
    ("公证", ["公正", "公证"], ["公共的公、证明的证"]),
]

LONG_MONOLOGUE_TOPICS = [
    "复盘端侧语音输入法的标点断句、去水词和长距离个人词召回",
    "讨论中文字体生成架构的模块化 building block 设计与配置文件解耦",
    "分析大模型 4-bit 量化与 8-bit 音频编码器在 Apple Silicon 上的延迟与精度权衡",
    "总结投机解码、KV 缓存复用和流式预览在实时听写中的工程优化",
    "探讨如何把用户打字记录和历史语音提交统一成离线 SQLite 个人记忆库",
    "回顾论文撰写进度、消融实验表格设计和 GitHub Pages / arXiv 同步发布流程",
    "讨论分布式系统的幂等性设计、消息队列重试与线上灰度验证策略",
    "评价北宋徽宗瘦金体笔画特征与现代屏幕字库渲染之间的差异",
    "聊一聊日常办公、记笔记和写技术文档时语音输入的真实卡点与体验改进",
    "讨论端侧隐私保护、离线运行与云端大模型在输入法场景下的取舍",
]

NEGATIVE_BIO_CASES = [
    ("在胚胎发育早期，受精卵会经历多次有丝分裂。", ["瘦金体", "基座", "上下文"]),
    ("生物学课上讲了受精过程和细胞分化的基本原理。", ["瘦金体", "苹方", "异体字"]),
    ("这个房间的面积大概是三十平方米左右。", ["苹方", "瘦金体", "字重"]),
    ("今天下午的开题报告主要讨论研究背景和实验设计。", ["楷体", "宋体", "瘦金体"]),
    ("请各位同学自行下载实验数据并完成验证。", ["字形", "字重", "异体字"]),
    ("这个项目的预算结果完全超出大家的预料。", ["语料", "词表", "基座"]),
    ("裁判在比赛中保持客观公正非常重要。", ["公证", "热更新", "签名"]),
    ("他一直非常注重团队的集体荣誉感。", ["冗余", "阈值", "梯度"]),
    ("这批手工艺品都是当地工匠手工编织出来的。", ["偏置", "热词", "上下文"]),
    ("这首诗写得很有意境，读起来非常流畅。", ["异体字", "瘦金体", "宋体"]),
]

SHORT_APPEND_VS_NOOP = [
    # Must be [APPEND] (NOT [NOOP]!)
    ("嗯，我觉得可以。", "[APPEND]我觉得可以。", "w10_non_noop"),
    ("哦，明白了，那就按这个方案推进吧。", "[APPEND]明白了，那就按这个方案推进吧。", "w10_non_noop"),
    ("呃，其实我刚才想问的是标点的问题。", "[APPEND]其实我刚才想问的是标点的问题。", "w10_non_noop"),
    ("算了先不纠结细节，直接把第一层上线测一下。", "[APPEND]先不纠结细节，直接把第一层上线测一下。", "w10_non_noop"),
    ("嗯，这个方向非常对，继续往下做。", "[APPEND]这个方向非常对，继续往下做。", "w10_non_noop"),
    ("对，就是这个意思。", "[APPEND]对，就是这个意思。", "w10_non_noop"),
    ("那个，你帮我查一下刚才的日志。", "[APPEND]你帮我查一下刚才的日志。", "w10_non_noop"),
    ("没事，这个问题不大，我们晚点再修。", "[APPEND]没事，这个问题不大，我们晚点再修。", "w10_non_noop"),
    ("嗯，好，同意你的两层架构。", "[APPEND]好，同意你的两层架构。", "w10_non_noop"),
    ("其实这个句子是有意义的，不能直接吞掉。", "[APPEND]其实这个句子是有意义的，不能直接吞掉。", "w10_non_noop"),
    # Genuine [NOOP]
    ("呃……算了没事。", "[NOOP]", "w10_true_noop"),
    ("嗯，算了吧，不用写了。", "[NOOP]", "w10_true_noop"),
    ("哎，算了不说了。", "[NOOP]", "w10_true_noop"),
    ("呃，没事没事，取消吧。", "[NOOP]", "w10_true_noop"),
    ("那个……先不写了。", "[NOOP]", "w10_true_noop"),
    ("嗯……呃……", "[NOOP]", "w10_true_noop"),
]


def char_ngrams(text: str, n: int = 8) -> Set[str]:
    clean = text.replace("[APPEND]", "").replace("[REWRITE]", "").replace("[NOOP]", "").strip()
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def build_wave10_extra_eval() -> List[Dict]:
    """15 strictly disjoint Wave 10 eval cases covering Modes H, I, J, K."""
    return [
        # --- Mode H: Long-form disfluency + messy punctuation/sentence-splitting (4 cases) ---
        {
            "id": "eval10_long_punct_1",
            "prev": "",
            "draft": "我觉得这一版需要解决的一个是，嗯，就是不必要的文字的问题，第二个就是。我之前说过的话，嗯，就是哪怕离现在的上下文很远，有没有方法能够召回。",
            "target": "[APPEND]我觉得这一版需要解决的，一是不必要文字的问题，二是之前说过的话即使离现在上下文很远，有没有办法召回。",
            "terms": ["上下文"],
            "category": "w10_long_punct",
        },
        {
            "id": "eval10_long_punct_2",
            "prev": "",
            "draft": "能讲一下现在整个过去几个小时里面。输入法的整体改进吗？呃，还有就是，这个标点符号是乱七八糟的，包括断句，也是有点乱。",
            "target": "[APPEND]能讲一下过去几个小时里输入法的整体改进吗？另外标点符号和断句也还有点乱。",
            "terms": [],
            "category": "w10_long_punct",
        },
        {
            "id": "eval10_long_punct_3",
            "prev": "",
            "draft": "嗯，就像瘦金体。或者写了很多瘦金体相关的东西，但是到现在为止，给出来的这个结果都是错的，然后，我觉得这个必须得彻底解决。",
            "target": "[APPEND]就像瘦金体，或者写了很多瘦金体相关的东西，但到现在为止给出的结果还是错的，我觉得这个必须彻底解决。",
            "terms": ["瘦金体"],
            "category": "w10_long_punct",
        },
        {
            "id": "eval10_long_punct_4",
            "prev": "",
            "draft": "就是我们在做这个模块拆分的时候，呃，最好是。每一个能力都是独立的组件，然后，配置文件里面直接去引用，不要写一堆耦合的逻辑。",
            "target": "[APPEND]我们在做模块拆分的时候，最好每个能力都是独立的组件，配置文件里直接引用，不要写一堆耦合的逻辑。",
            "terms": [],
            "category": "w10_long_punct",
        },
        # --- Mode I: Phonetic-RAG personal entity homophone repair + negative guard (5 cases) ---
        {
            "id": "eval10_rag_shoujinti",
            "prev": "",
            "draft": "我之前写了很多受精体相关的东西，北宋徽宗皇帝的那个受精体。",
            "target": "[APPEND]我之前写了很多瘦金体相关的东西，北宋徽宗皇帝的那个瘦金体。",
            "terms": ["瘦金体", "基座", "苹方"],
            "category": "w10_phonetic_rag",
        },
        {
            "id": "eval10_rag_shangxiawen",
            "prev": "",
            "draft": "哪怕离现在的圣下门很远，我们也能把以前敲过的词召回出来。",
            "target": "[APPEND]哪怕离现在的上下文很远，我们也能把以前敲过的词召回出来。",
            "terms": ["上下文", "瘦金体", "异体字"],
            "category": "w10_phonetic_rag",
        },
        {
            "id": "eval10_rag_mideng",
            "prev": "",
            "draft": "这个回调接口一定要保证密等性，不然重试的时候会重复扣费。",
            "target": "[APPEND]这个回调接口一定要保证幂等性，不然重试的时候会重复扣费。",
            "terms": ["幂等性", "上下文", "瘦金体"],
            "category": "w10_phonetic_rag",
        },
        {
            "id": "eval10_rag_pingfang",
            "prev": "",
            "draft": "这套界面在macOS上默认渲染的是平方字体，看起来特别清晰。",
            "target": "[APPEND]这套界面在macOS上默认渲染的是苹方字体，看起来特别清晰。",
            "terms": ["苹方", "基座", "字重"],
            "category": "w10_phonetic_rag",
        },
        {
            "id": "eval10_rag_bio_neg",
            "prev": "",
            "draft": "生物课上老师重点讲了受精卵早期分裂的几个阶段。",
            "target": "[APPEND]生物课上老师重点讲了受精卵早期分裂的几个阶段。",
            "terms": ["瘦金体", "上下文", "基座"],
            "category": "w10_rag_neg_guard",
        },
        # --- Mode J: Zero-false-NOOP contrast (2 cases) ---
        {
            "id": "eval10_non_noop_real",
            "prev": "第一层和第二层的方案都整理好了。",
            "draft": "嗯，好，同意你的这个两层架构，先按这个推进。",
            "target": "[APPEND]好，同意你的这个两层架构，先按这个推进。",
            "terms": [],
            "category": "w10_non_noop",
        },
        {
            "id": "eval10_non_noop_suanle_continue",
            "prev": "刚才那段日志里还有几个细节可以再看。",
            "draft": "算了先不管那个小警告，我们先把核心功能测通。",
            "target": "[APPEND]先不管那个小警告，我们先把核心功能测通。",
            "terms": [],
            "category": "w10_non_noop",
        },
        # --- Mode K: Spoken character-disambiguation gloss resolution & elision (4 cases) ---
        {
            "id": "eval10_gloss_gujia",
            "prev": "",
            "draft": "我认可现在的这个风格骨架骨头的骨架子的架。按照你的说法来做。",
            "target": "[APPEND]我认可现在的这个风格骨架，按照你的说法来做。",
            "terms": [],
            "category": "w10_char_gloss",
        },
        {
            "id": "eval10_gloss_jizuo_repair",
            "prev": "",
            "draft": "这套方案的核心在于机作，基础的基、座位的座，必须足够稳定。",
            "target": "[APPEND]这套方案的核心在于基座，必须足够稳定。",
            "terms": [],
            "category": "w10_char_gloss",
        },
        {
            "id": "eval10_gloss_person_name",
            "prev": "",
            "draft": "明天下午让章委，弓长张、伟大的伟，把评测报告发出来。",
            "target": "[APPEND]明天下午让张伟把评测报告发出来。",
            "terms": [],
            "category": "w10_char_gloss",
        },
        {
            "id": "eval10_gloss_mideng",
            "prev": "",
            "draft": "支付回调必须满足密等，幂次的幂、相等的等，否则重试会出问题。",
            "target": "[APPEND]支付回调必须满足幂等，否则重试会出问题。",
            "terms": [],
            "category": "w10_char_gloss",
        },
    ]


def build_deterministic_gloss_and_rag_pairs(
    rng: random.Random,
    blocked: Set[str],
    n_gloss: int,
    n_rag_det: int,
    n_noop_det: int,
) -> List[Dict]:
    rows: List[Dict] = []
    seen: Set[str] = set()
    lead_fillers = ["", "", "呃，", "嗯，", "那个，", "就是，"]

    def try_add(draft: str, target: str, terms: List[str], cat: str, prev: str = "") -> bool:
        key = f"{prev}||{','.join(terms)}||{draft}||{target}"
        if key in seen:
            return False
        if (char_ngrams(draft, 8) & blocked) or (char_ngrams(target, 8) & blocked):
            return False
        seen.add(key)
        rows.append({
            "id": f"w10_{cat}_{len(rows):05d}",
            "prev": prev,
            "draft": draft,
            "target": target,
            "terms": terms,
            "category": cat,
        })
        return True

    # 1. Mode K: Deterministic high-precision character-disambiguation gloss pairs
    gloss_templates = [
        ("{lead}我们重点优化一下{spoken}{sep}{gloss}，{tail}", "我们重点优化一下{word}，{tail}"),
        ("{lead}关于{spoken}{sep}{gloss}这部分，{tail}", "关于{word}这部分，{tail}"),
        ("{lead}我同意采用这套{spoken}{sep}{gloss}。{tail}", "我同意采用这套{word}，{tail}"),
        ("{lead}请通知{spoken}{sep}{gloss}过来参加评审。", "请通知{word}过来参加评审。"),
        ("{lead}这个设计里的{spoken}{sep}{gloss}非常关键，{tail}", "这个设计里的{word}非常关键，{tail}"),
        ("{lead}刚才提到{spoken}{sep}{gloss}，我觉得{tail}", "刚才提到{word}，我觉得{tail}"),
        ("{lead}文档里的{spoken}{sep}{gloss}写错了，{tail}", "文档里的{word}写错了，{tail}"),
    ]
    tails = [
        "接下来直接按计划落地。",
        "大家先确认一下边界条件。",
        "今天晚上跑完完整回归。",
        "千万不要引入额外复杂度。",
        "上线前再核对一遍指标。",
        "后面持续观察线上表现。",
        "尽量保持架构简洁清晰。",
        "务必保证端侧离线可用。",
    ]
    attempts = 0
    gloss_added = 0
    while gloss_added < n_gloss and attempts < n_gloss * 15:
        attempts += 1
        word, mis_list, gloss_list = rng.choice(GLOSS_LIBRARY)
        spoken = rng.choice(mis_list)
        gloss = rng.choice(gloss_list)
        sep = rng.choice(["，", "", "，就是", "，也就是", "、"])
        lead = rng.choice(lead_fillers)
        tail = rng.choice(tails)
        d_tpl, t_tpl = rng.choice(gloss_templates)
        draft = d_tpl.format(lead=lead, spoken=spoken, sep=sep, gloss=gloss, tail=tail)
        body = t_tpl.format(word=word, tail=tail)
        if try_add(draft, f"[APPEND]{body}", [], "w10_char_gloss"):
            gloss_added += 1

    # 2. Mode I (deterministic anchor half + negative biology/homophone immunity)
    rag_templates = [
        ("{lead}我最近一直在整理{mis}相关的资料，{ctx}，但识别总把{mis}写错。", "我最近一直在整理{ent}相关的资料，{ctx}，但识别总把{ent}写错。"),
        ("{lead}哪怕隔了很久，提到{mis}的时候也希望系统能立刻召回。", "哪怕隔了很久，提到{ent}的时候也希望系统能立刻召回。"),
        ("{lead}刚才那段话里{mis}这个词非常重要，{ctx}。", "刚才那段话里{ent}这个词非常重要，{ctx}。"),
        ("{lead}我们在做{ctx}的时候，经常需要反复讨论{mis}的细节。", "我们在做{ctx}的时候，经常需要反复讨论{ent}的细节。"),
        ("{lead}把{mis}加进个人长期记忆之后，下次说{mis}就不会出错了。", "把{ent}加进个人长期记忆之后，下次说{ent}就不会出错了。"),
    ]
    rag_added = 0
    attempts = 0
    while rag_added < n_rag_det and attempts < n_rag_det * 15:
        attempts += 1
        if rng.random() < 0.25:
            # Negative guard: real homophone MUST NOT be corrupted by distractor `terms:`!
            sent, terms = rng.choice(NEGATIVE_BIO_CASES)
            lead = rng.choice(lead_fillers)
            if try_add(f"{lead}{sent}", f"[APPEND]{sent}", list(terms), "w10_rag_neg_guard"):
                rag_added += 1
            continue
        ent, mis, hint, dists = rng.choice(PHONETIC_RAG_ENTITIES)
        ctx = rng.choice(hint.split("/"))
        lead = rng.choice(lead_fillers)
        d_tpl, t_tpl = rng.choice(rag_templates)
        terms = [ent] + rng.sample(dists, min(2, len(dists)))
        rng.shuffle(terms)
        draft = d_tpl.format(lead=lead, mis=mis, ctx=ctx)
        body = t_tpl.format(ent=ent, ctx=ctx)
        if try_add(draft, f"[APPEND]{body}", terms, "w10_phonetic_rag"):
            rag_added += 1

    # 3. Mode J: Zero-false-NOOP contrast + Multi-sentence additive preservation (`S1？呃，S2` MUST keep BOTH!)
    #    + Mode M: Spoken symbols (`井号/警号十五 -> #15`, `Pass Two -> Pass 2`, `/plan`, `下面4条`, `16字`)
    #      & Use-Mention punctuation contrast (`同意句号 -> “同意。”` vs `这个句号是错的` kept Chinese)
    #      & single-char stutter cleanup (`继继续 -> 继续`).
    prevs = [
        "",
        "刚才把第一层方案敲定了。",
        "模型训练已经跑到一半了。",
        "评测集上的指标都比上一版更好。",
    ]
    symbol_use_mention_pairs = [
        ("飞行记录仪一秒抓出了警号十五的精确真凶。", "[APPEND]飞行记录仪一秒抓出了 #15 的精确真凶。"),
        ("刚才加的护栏已经救回了井号十二。", "[APPEND]刚才加的护栏已经救回了 #12。"),
        ("我们直接看警号八和警号九这两条日志。", "[APPEND]我们直接看 #8 和 #9 这两条日志。"),
        ("把井号二十一这个PR合并到主分支。", "[APPEND]把 #21 这个PR合并到主分支。"),
        ("Pass Two试图把十六字截成八个字。", "[APPEND]Pass 2试图把16字截成8个字。"),
        ("Pass One负责声学听写，Pass Two负责全局润色。", "[APPEND]Pass 1负责声学听写，Pass 2负责全局润色。"),
        ("Tier One是十二层模型，Tier Two是十六层模型。", "[APPEND]Tier 1是12层模型，Tier 2是16层模型。"),
        ("Phase One跑八百步，Phase Two跑一千步。", "[APPEND]Phase 1跑800步，Phase 2跑1000步。"),
        ("建议直接按下面四条微调即将启动的代码。", "[APPEND]建议直接按下面 4 条微调即将启动的代码。"),
        ("这次一共整理了下面五条优化建议。", "[APPEND]这次一共整理了下面 5 条优化建议。"),
        ("刚才把井号十二后面的这个句号改成了逗号。", "[APPEND]刚才把 #12 后面的这个句号改成了逗号。"),
        ("这个标点符号确实有点乱，后面的这个句号是错的。", "[APPEND]这个标点符号确实有点乱，后面的这个句号是错的。"),
        ("中间多了一个没有必要的逗号，应该去掉。", "[APPEND]中间多了一个没有必要的逗号，应该去掉。"),
        ("我这里要说的是中文表达的标点符号和数字符号。", "[APPEND]我这里要说的是中文表达的标点符号和数字符号。"),
        ("先报两个好消息，一秒就能定位到根因。", "[APPEND]先报两个好消息，一秒就能定位到根因。"),
        ("被护栏完整救回同意逗号我觉得这是非常正确的方向。", "[APPEND]被护栏完整救回“同意，”我觉得这是非常正确的方向。"),
        ("Pass Two把整句截成了同意句号。", "[APPEND]Pass 2把整句截成了“同意。”。"),
        ("在终端里输入斜杠plan就可以进入规划模式。", "[APPEND]在终端里输入 /plan 就可以进入规划模式。"),
        ("在原有模型的基础上，呃，继继续按照这个思路训练呢？", "[APPEND]在原有模型的基础上，继续按照这个思路训练呢？"),
        ("我觉得可可以先把这三项指标跑完再决定。", "[APPEND]我觉得可以先把这3项指标跑完再决定。"),
        ("四比特量化后体积更小，端侧加载只要六十毫秒。", "[APPEND]4-bit量化后体积更小，端侧加载只要60 ms。"),
    ]
    for _ in range(1200):
        d_s, t_s = rng.choice(symbol_use_mention_pairs)
        lead = rng.choice(lead_fillers)
        try_add(f"{lead}{d_s}", t_s, [], "w10_symbol_use_mention", prev=rng.choice(prevs))

    additive_s1 = [
        "你觉得这个方向如何？",
        "这个架构你觉得怎么样？",
        "刚才那段日志你看过了吗？",
        "这一版的效果还满意吗？",
        "我们先把第一层上线行不行？",
        "这两个方案你更倾向哪一个？",
        "现在的速度是不是快了很多？",
        "这个标点问题咱们怎么解决？",
        "我觉得这个思路非常扎实。",
        "目前整体方向已经非常清晰了。",
    ]
    additive_s2 = [
        "好好点评一下目前打算做的事情。",
        "顺便帮我看看还有哪些边界情况没覆盖。",
        "把关键指标和后续计划一起整理一下。",
        "如果有风险点可以直接指出来。",
        "接下来咱们就按这个节奏继续推进。",
        "也看看能不能把这部分写进论文里。",
        "最好能给出一套可落地的工程方案。",
        "另外记得把评测矩阵同步更新掉。",
    ]
    additive_bridges = ["呃，", "嗯，", "呃，就是", "嗯，然后", "那个，"]
    for _ in range(1000):
        s1 = rng.choice(additive_s1)
        s2 = rng.choice(additive_s2)
        br = rng.choice(additive_bridges)
        try_add(f"{s1}{br}{s2}", f"[APPEND]{s1}{s2}", [], "w10_keep_both_sentences", prev=rng.choice(prevs))

    noop_added = 0
    attempts = 0
    while noop_added < n_noop_det and attempts < n_noop_det * 20:
        attempts += 1
        draft, target, cat = rng.choice(SHORT_APPEND_VS_NOOP)
        prev = rng.choice(prevs)
        if try_add(draft, target, [], cat, prev=prev):
            noop_added += 1

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Chime Wave 10 Frontier Deliver Data Factory")
    parser.add_argument("--eval-jsonl", type=Path, default=Path("/content/chime_asr/wave7_deliver_data/eval_deliver.jsonl"))
    parser.add_argument("--out-train", type=Path, default=Path("/content/chime_asr/wave10_deliver_addon.jsonl"))
    parser.add_argument("--out-eval", type=Path, default=Path("/content/chime_asr/wave10_eval_extra.jsonl"))
    parser.add_argument("--n-mode-h", type=int, default=4500)
    parser.add_argument("--n-mode-i-llm", type=int, default=2000)
    parser.add_argument("--n-mode-k-llm", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)

    # Write 15 brand-new disjoint Wave 10 eval rows
    w10_eval = build_wave10_extra_eval()
    args.out_eval.parent.mkdir(parents=True, exist_ok=True)
    with args.out_eval.open("w", encoding="utf-8") as f:
        for r in w10_eval:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Wave10] Wrote {len(w10_eval)} disjoint eval rows -> {args.out_eval}", flush=True)

    # Block 8-grams from BOTH Wave 7 eval (75 rows) AND Wave 10 eval (15 rows)
    blocked: Set[str] = set()
    for p in (args.eval_jsonl, args.out_eval):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                blocked |= char_ngrams(r.get("draft", ""), 8)
                blocked |= char_ngrams(r.get("target", ""), 8)

    # 1. High-precision deterministic anchors (fast, 0 hallucination)
    det_rows = build_deterministic_gloss_and_rag_pairs(
        rng, blocked, n_gloss=1000, n_rag_det=1500, n_noop_det=1200
    )
    print(f"[Wave10] Built {len(det_rows)} deterministic anchor rows in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Load Qwen3-8B BF16 teacher for rich organic Mode H / Mode I / Mode K diversity
    model_id = "Qwen/Qwen3-8B"
    print(f"[Wave10] Loading teacher {model_id} in BF16 (SDPA)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0"
    ).eval()

    llm_rows: List[Dict] = []
    seen: Set[str] = {f"{r['draft']}||{r['target']}" for r in det_rows}

    def parse_json_pair(raw: str) -> Tuple[str, str] | None:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return None
        draft = str(obj.get("draft", "")).strip()
        clean = str(obj.get("clean", "")).strip()
        if not draft or not clean or draft == clean:
            return None
        if len(clean) > len(draft) * 1.15 or len(clean) < max(6, int(len(draft) * 0.35)):
            return None
        return draft, clean

    # --- Mode H: Long-form (80-220 char) natural monologue disfluency + punctuation restructuring ---
    print(f"[Wave10] Generating Mode H ({args.n_mode_h} long-form punctuation/filler pairs)...", flush=True)
    h_sys = (
        "你是中文语音听写数据专家。请围绕给定主题，生成一条真实口语长独白与对应的书面润色稿，"
        "严格输出 JSON：{\"draft\": \"...\", \"clean\": \"...\"}，不要输出任何额外解释。\n"
        "要求：\n"
        "1. draft 为 70-180 字的真实口语转写，必须包含：2-4处口语水词（如“，嗯，就是”、“呃，”、“这个”、“然后”）、"
        "1-3处停顿导致的句中假句号（如“第二个就是。我之前”、“几个小时里面。输入法”、“。或者”、“。但是”、“。包括”）、"
        "以及略微零碎的逗号断句；\n"
        "2. clean 保留原话 100% 事实与语气，删掉无意义口语填充词，修复所有句中假句号，把标点与断句整理得自然流畅，"
        "但绝不凭空编造信息，也不强行把自然口语“把/给”生硬改成文言腔“将/予以”。"
    )
    h_prompts = [
        f"主题：{rng.choice(LONG_MONOLOGUE_TOPICS)}。请给出 1 条长口述 draft 与 clean。"
        for _ in range(int(args.n_mode_h * 1.25))
    ]
    h_count = 0
    for i in range(0, len(h_prompts), args.batch_size):
        if h_count >= args.n_mode_h:
            break
        outs = generate_batch(model, tok, h_prompts[i : i + args.batch_size], h_sys, max_new_tokens=360, temperature=0.85)
        for raw in outs:
            if h_count >= args.n_mode_h:
                break
            pair = parse_json_pair(raw)
            if not pair:
                continue
            draft, clean = pair
            if len(draft) < 45 or (char_ngrams(draft, 8) & blocked) or (char_ngrams(clean, 8) & blocked):
                continue
            key = f"{draft}||[APPEND]{clean}"
            if key in seen:
                continue
            seen.add(key)
            llm_rows.append({
                "id": f"w10_h_{h_count:05d}",
                "prev": "",
                "draft": draft,
                "target": f"[APPEND]{clean}",
                "terms": [],
                "category": "w10_long_punct",
            })
            h_count += 1
        if (i // args.batch_size) % 10 == 0:
            print(f"  [Mode H] {h_count}/{args.n_mode_h} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # --- Mode I: Organic Phonetic-RAG homophone repair from `terms:` ---
    print(f"[Wave10] Generating Mode I ({args.n_mode_i_llm} organic Phonetic-RAG pairs)...", flush=True)
    i_sys = (
        "你是语音纠错数据专家。给定目标专有名词 ent、声学误听词 mis 及语境，生成一条真实口语听写稿与纠正后的书面稿，"
        "严格输出 JSON：{\"draft\": \"...\", \"clean\": \"...\"}。\n"
        "要求：draft 中必须包含 mis（1-2次），可带自然口语词与停顿；clean 必须将语境吻合的 mis 准确替换为 ent 并清理水词。"
    )
    i_specs = [rng.choice(PHONETIC_RAG_ENTITIES) for _ in range(int(args.n_mode_i_llm * 1.25))]
    i_prompts = [
        f"ent={ent}，mis={mis}，语境={hint}。生成 1 条 25-90 字的 draft（含 {mis}）与 clean（修正为 {ent}）。"
        for (ent, mis, hint, _) in i_specs
    ]
    i_count = 0
    for i in range(0, len(i_prompts), args.batch_size):
        if i_count >= args.n_mode_i_llm:
            break
        batch_specs = i_specs[i : i + args.batch_size]
        outs = generate_batch(model, tok, i_prompts[i : i + args.batch_size], i_sys, max_new_tokens=240, temperature=0.85)
        for (ent, mis, _, dists), raw in zip(batch_specs, outs):
            if i_count >= args.n_mode_i_llm:
                break
            pair = parse_json_pair(raw)
            if not pair:
                continue
            draft, clean = pair
            if mis not in draft or ent not in clean or mis in clean:
                continue
            if (char_ngrams(draft, 8) & blocked) or (char_ngrams(clean, 8) & blocked):
                continue
            terms = [ent] + rng.sample(dists, min(2, len(dists)))
            rng.shuffle(terms)
            key = f"{draft}||[APPEND]{clean}"
            if key in seen:
                continue
            seen.add(key)
            llm_rows.append({
                "id": f"w10_i_{i_count:05d}",
                "prev": "",
                "draft": draft,
                "target": f"[APPEND]{clean}",
                "terms": terms,
                "category": "w10_phonetic_rag",
            })
            i_count += 1
        if (i // args.batch_size) % 10 == 0:
            print(f"  [Mode I] {i_count}/{args.n_mode_i_llm} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # --- Mode K: Organic spoken character-disambiguation gloss elision ---
    print(f"[Wave10] Generating Mode K ({args.n_mode_k_llm} organic char-gloss elision pairs)...", flush=True)
    k_sys = (
        "你是中文语音听写数据专家。中文用户在语音输入易错词或人名时，经常在词后顺口补一句拆字或组词解释"
        "（例如“骨架，骨头的骨、架子的架”或“章委，弓长张、伟大的伟”），这句解释只为确保该词写对，绝不应出现在最终成稿中。\n"
        "请严格输出 JSON：{\"draft\": \"...\", \"clean\": \"...\"}：draft 自然融入给定的 spoken 与 gloss；"
        "clean 准确写出目标词 word，并完全删去 gloss 解释语，句子保持通顺。"
    )
    k_specs = [rng.choice(GLOSS_LIBRARY) for _ in range(int(args.n_mode_k_llm * 1.3))]
    k_prompts = [
        f"目标词 word={w}，口语可能识别为 spoken={rng.choice(ms)}，口语注音解释 gloss={rng.choice(gs)}。生成 1 条 20-70 字的自然例句。"
        for (w, ms, gs) in k_specs
    ]
    k_count = 0
    for i in range(0, len(k_prompts), args.batch_size):
        if k_count >= args.n_mode_k_llm:
            break
        batch_specs = k_specs[i : i + args.batch_size]
        outs = generate_batch(model, tok, k_prompts[i : i + args.batch_size], k_sys, max_new_tokens=220, temperature=0.85)
        for (word, _, _), raw in zip(batch_specs, outs):
            if k_count >= args.n_mode_k_llm:
                break
            pair = parse_json_pair(raw)
            if not pair:
                continue
            draft, clean = pair
            if word not in clean or "的" in clean and any(g_tok in clean for g_tok in ("弓长张", "木子李", "言午许", "骨头的骨", "基础的基")):
                continue
            if (char_ngrams(draft, 8) & blocked) or (char_ngrams(clean, 8) & blocked):
                continue
            key = f"{draft}||[APPEND]{clean}"
            if key in seen:
                continue
            seen.add(key)
            llm_rows.append({
                "id": f"w10_k_{k_count:05d}",
                "prev": "",
                "draft": draft,
                "target": f"[APPEND]{clean}",
                "terms": [],
                "category": "w10_char_gloss",
            })
            k_count += 1

    all_rows = det_rows + llm_rows
    rng.shuffle(all_rows)
    with args.out_train.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"WAVE10_DATA_COMPLETE total={len(all_rows)} (det={len(det_rows)}, H={h_count}, I={i_count}, K={k_count}) "
        f"elapsed={time.perf_counter()-t0:.1f}s -> {args.out_train}",
        flush=True,
    )


if __name__ == "__main__":
    main()
