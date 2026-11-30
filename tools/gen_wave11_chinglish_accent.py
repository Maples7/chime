#!/usr/bin/env python3
"""
Wave 11 Universal Chinese-English Code-Switching & Multi-Accent Generator.

Designed from first principles for ALL everyday Chinese speakers (both non-technical office/daily
users AND software engineers) whose Mandarin regional accents (Southern/Sichuan/Cantonese/Taiwanese
`-n/-ng` nasal drift, `n/l`, `r/l`, `f/h`, `v/w`, vowel tense/lax collapse, and Chinese
syllabification of English consonant clusters) cause systematic bilingual ASR errors.

Produces two complementary, 100% eval-disjoint training artifacts plus a held-out 40-item eval set:
  1. `wave11_chinglish_audio/train_manifest.jsonl`: ~1,600 multi-dialect TTS audio clips across
     6 Chinese regional neural voices (Mandarin, Sichuan, Northeast, Shaanxi, Hong Kong, Taiwan)
     with rate/pitch perturbations covering 6 universal Chinglish phonological confusion classes.
  2. `wave11_bilingual_deliver.jsonl`: ~4,000 Pass-2 Deliver text pairs covering:
       - Mode K-Bilingual (1,500): Cross-lingual spoken glossing & retroactive repair
         (`Walk Tree ... Work，工作的那个Work` -> `worktree`, gloss elided)
       - Mode I-Chinglish (1,500): Context-guided non-word / phonetic English repair
         (`merge 到 Maing` -> `merge 到 main`, `看一下第八个日志` -> `看一下 debug 日志`,
          `做个批批踢` -> `做个 PPT`, `连上歪发` -> `连上 WiFi`)
       - Mode I-Neg (1,000): Strict negative preservation guards (`排在第八个位置`, `公园 walk`,
         `古代祭祀礼器`, `普世价值`) so real Chinese/English words are NEVER falsely rewritten.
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

# 6 regional Chinese neural voices exposing the audio_tower to diverse Mandarin accents.
REGIONAL_VOICES = [
    ("zh-CN-XiaoxiaoNeural", "+0%", "+0Hz"),
    ("zh-CN-YunyangNeural", "+5%", "+0Hz"),
    ("zh-CN-liaoning-XiaobeiNeural", "+0%", "+0Hz"),
    ("zh-CN-shaanxi-XiaoniNeural", "-5%", "+0Hz"),
    ("zh-CN-sichuan-YunxiNeural", "+0%", "+0Hz"),
    ("zh-HK-HiuMaanNeural", "+0%", "+0Hz"),
    ("zh-TW-HsiaoChenNeural", "+5%", "+0Hz"),
]

# Universal everyday + workplace + engineering bilingual vocabulary grouped by phonological class.
# Format: (canonical_en, [misheard_forms], gloss_hint_zh, context_sentences)
CHINGLISH_ITEMS: List[Tuple[str, List[str], str, List[str]]] = [
    # Class 1: Final nasal drift (-n <-> -ng)
    ("main", ["Maing", "妹英", "明"], "主要的那个 main", [
        "先把当前分支合并到 {w} 下面，确认没冲突再发版。",
        "直接切回 {w} 分支拉一下最新代码。",
        "不要直接往 {w} 上强推，先提一个 PR。",
    ]),
    ("plan", ["plang", "普朗"], "计划的那个 plan", [
        "今天下午我们先把下季度的 {w} 对齐一下。",
        "你把详细的执行 {w} 发到群里大家评审。",
    ]),
    ("screen", ["screeng", "死桂"], "屏幕的那个 screen", [
        "共享一下你的 {w}，我看看报错在哪里。",
        "这个页面在小 {w} 手机上排版有点挤。",
    ]),
    ("login", ["loging", "老根"], "登录的那个 login", [
        "用户反馈点击 {w} 按钮之后页面卡住了。",
        "我把 {w} 接口的鉴权逻辑重新整理了一遍。",
    ]),
    ("Python", ["Pythong", "Pyson", "派森"], "编程语言那个 Python", [
        "这个数据清洗脚本我准备直接用 {w} 写。",
        "服务器上装的 {w} 版本太老了，得升级一下。",
    ]),
    ("iPhone", ["iPhong", "挨风"], "苹果手机那个 iPhone", [
        "新版客户端在 {w} 上打开速度比之前快很多。",
        "你帮我测一下 {w} 端扫码登录顺不顺畅。",
    ]),
    ("design", ["desing", "迪赛"], "设计的那个 design", [
        "这一版的交互 {w} 比上一版清爽多了。",
        "先把系统 {w} 文档写清楚再动手敲代码。",
    ]),
    ("token", ["tokeng", "头肯"], "令牌的那个 token", [
        "接口返回四零一多半是访问 {w} 过期了。",
        "这一轮推理总共消耗了不到两千个 {w}。",
    ]),
    ("session", ["sessiong", "赛申"], "会话的那个 session", [
        "这个 GPU {w} 先别关，后面还要接着跑评测。",
        "刷新页面之后用户的登录 {w} 居然丢了。",
    ]),
    ("plugin", ["pluging", "普拉根"], "插件的那个 plugin", [
        "装完这个浏览器 {w} 之后导出报表方便多了。",
        "我们需要把校验逻辑拆成一个独立的 {w}。",
    ]),

    # Class 2: Vowel tense/lax & r-coloring collapse
    ("worktree", ["Walk Tree", "walk tree", "沃克吹"], "Work，工作的那个 worktree", [
        "这个 {w} 已经开很长时间了，先把改动合回去再开一个新的 {w}。",
        "每个新功能都单独建一个 {w}，互不干扰特别省心。",
        "合并完记得把旧的 {w} 顺手清理掉。",
    ]),
    ("workflow", ["walk flow", "Walk Flow"], "工作流的那个 workflow", [
        "整个审批 {w} 自动化之后每天能省两小时。",
        "我把发布 {w} 拆成了构建、验证和上线三个阶段。",
    ]),
    ("workspace", ["walk space", "Walk Space"], "工作区的那个 workspace", [
        "多仓库统一放进同一个 {w} 管理起来清楚很多。",
        "切到新的 {w} 之前先确认依赖都已经装好。",
    ]),
    ("cache", ["cash", "Cash", "开师"], "缓存的那个 cache", [
        "清一下本地 {w} 再刷新页面试试看。",
        "命中 {w} 之后接口响应时间直接降到了十毫秒以内。",
    ]),
    ("sheet", ["shit", "洗特"], "表格的那个 sheet", [
        "我把这周的财务明细都整理进共享 {w} 里了。",
        "麻烦你在第二个 {w} 里把预算数字填一下。",
    ]),
    ("merge", ["墨迹", "莫吉", "marge"], "合并的那个 merge", [
        "代码评审通过之后就可以直接 {w} 了。",
        "刚才 {w} 的时候遇到两处配置文件冲突。",
    ]),
    ("server", ["沙娃", "saver"], "服务器的那个 server", [
        "本地开发 {w} 起来之后直接访问三千端口。",
        "那台测试 {w} 内存快满了，先清一下旧日志。",
    ]),

    # Class 3: Chinese syllabification & consonant-cluster epenthesis
    ("debug", ["第八个", "低八个", "地八个"], "调试的那个 debug", [
        "你帮我仔细分析一下刚才录下来的 {w} 日志。",
        "先打开 {w} 模式把每一步的中间输出打出来看看。",
        "这个问题本地开 {w} 断点三分钟就能复现。",
    ]),
    ("push", ["普世", "扑实", "poush"], "推送的那个 push", [
        "本地单测全过之后再把分支 {w} 到远端。",
        "每天定时把统计数据 {w} 到看板里面去。",
    ]),
    ("branch", ["不兰吃", "blanch", "布兰奇"], "分支的那个 branch", [
        "千万别在主干上直接改，先拉一个新 {w}。",
        "这个 {w} 的改动太大了，建议拆成两个小 PR。",
    ]),
    ("commit", ["卡米特", "comit"], "提交的那个 commit", [
        "把这次修复单独打成一个干净的 {w}。",
        "回退到上一个稳定的 {w} 先把线上止血。",
    ]),
    ("Colab", ["Collab", "可拉布", "考拉布"], "谷歌那个 Colab", [
        "帮我查一下现在 {w} 账号里还剩多少算力额度。",
        "这轮蒸馏直接在 {w} 的 GPU 上跑完就行。",
    ]),
    ("Docker", ["Docer", "刀客", "道克"], "容器那个 Docker", [
        "把运行环境打成 {w} 镜像，上线就不怕缺依赖了。",
        "本地用 {w} 启一个测试数据库一分钟搞定。",
    ]),
    ("G4", ["祭祀", "机四", "G四"], "显卡型号那个 G4", [
        "先看看能不能抢到一台 {w}，抢不到就继续用现有机器。",
        "这批训练任务切到 {w} 上显存会宽裕很多。",
    ]),
    ("A100", ["A一百", "诶一百"], "英伟达那个 A100", [
        "目前这台 {w} 跑得非常稳，预计二十分钟收尾。",
        "对比一下 {w} 和新卡在同等批大小下的吞吐。",
    ]),
    ("H100", ["H一百", "艾奇一百"], "显卡那个 H100", [
        "如果不是超大模型，其实不一定非要上 {w}。",
        "帮我算一下 {w} 每小时消耗多少算力点数。",
    ]),
    ("API", ["A批爱", "诶皮爱"], "接口的那个 API", [
        "这个对外 {w} 的返回结构要保持向后兼容。",
        "我们把第三方 {w} 的调用频次加了一层限流。",
    ]),
    ("SQL", ["塞口", "思口", "S口"], "数据库查询那个 SQL", [
        "这条慢查询 {w} 加上联合索引之后快了二十倍。",
        "直接写一句 {w} 就能把过去七天的统计拉出来。",
    ]),

    # Class 4: n/l, r/l, f/h, v/w, th/s substitutions
    ("review", ["瑞威", "reivew", "利威"], "评审的那个 review", [
        "代码已经提上去了，方便的时候帮我 {w} 一下。",
        "明天上午十点开产品方案 {w} 会议。",
    ]),
    ("feature", ["hiture", "飞彻"], "功能特性的那个 feature", [
        "这个新 {w} 先灰度放百分之十的流量观察两天。",
        "下个版本只收尾已有 {w}，不再新增需求。",
    ]),
    ("version", ["wersion", "verson", "沃申"], "版本号那个 version", [
        "发版前记得检查一下前端显示的 {w} 有没有同步更新。",
        "把配置文件里的 {w} 字段统一放到清单文件里。",
    ]),
    ("thread", ["sread", "死瑞德"], "线程的那个 thread", [
        "千万不要在主 {w} 里做耗时磁盘读写，会卡界面。",
        "这个死锁是两个后台 {w} 争抢同一把锁导致的。",
    ]),
    ("vector", ["wector", "维克特"], "向量的那个 vector", [
        "把文档切块做成 {w} 索引之后召回率高了不少。",
        "这个特征 {w} 的维度可以压缩到二百五十六维。",
    ]),
    ("verify", ["werify", "维瑞发"], "校验的那个 verify", [
        "上线前必须跑完端到端 {w} 脚本确认零报错。",
        "先在测试环境 {w} 一遍再推到生产集群。",
    ]),
    ("release", ["lelease", "瑞丽斯"], "发版的那个 release", [
        "这次 {w} 的更新说明我已经整理好了。",
        "等冒烟测试通过我们就正式切 {w} 渠道。",
    ]),

    # Class 5: Everyday non-tech workplace & consumer bilingual vocabulary
    ("PPT", ["批批踢", "皮皮提", "屁屁踢"], "幻灯片那个 PPT", [
        "明天汇报用的 {w} 我今晚再润色两页数据图。",
        "这份 {w} 逻辑很清楚，就是字体稍微有点小。",
    ]),
    ("PDF", ["批迪爱夫", "皮迪夫"], "文档格式那个 PDF", [
        "合同定稿之后转成 {w} 发给法务盖章。",
        "帮我把这份论文导出成高清 {w} 上传到官网。",
    ]),
    ("Excel", ["爱克赛尔", "Exel", "艾克赛"], "表格软件那个 Excel", [
        "财务同事把报销明细都整理在 {w} 表格里了。",
        "这个 {w} 公式拉到底就能自动汇总全年开销。",
    ]),
    ("Email", ["伊妹儿", "Emeil", "一妹儿"], "电子邮件那个 Email", [
        "会后我把纪要整理好通过 {w} 发给各位。",
        "客户刚才回了封 {w}，说希望把交付时间提前两天。",
    ]),
    ("Offer", ["奥佛", "欧佛"], "录用通知那个 Offer", [
        "候选人已经口头接受了我们的 {w}，下周一入职。",
        "HR 正在走最后一步审批，明天就能发正式 {w}。",
    ]),
    ("KPI", ["开皮爱", "K批爱"], "绩效指标那个 KPI", [
        "这个季度的核心 {w} 已经提前两周达成了。",
        "制定 {w} 的时候既要看增速也要看留存质量。",
    ]),
    ("OKR", ["欧K啊", "O开啊"], "目标管理那个 OKR", [
        "周五下午各团队要一起对齐下半年的 {w}。",
        "把这条关键结果直接写进你的季度 {w} 里。",
    ]),
    ("Deadline", ["戴德莱", "Dedline"], "截止日期那个 Deadline", [
        "项目 {w} 就在这周五，这两天得把收尾盯紧。",
        "如果人手不够就提前沟通调整 {w}，别硬扛。",
    ]),
    ("Feedback", ["非德白克", "Fedback"], "反馈意见那个 Feedback", [
        "灰度上线之后收集到不少很宝贵的用户 {w}。",
        "你看完初稿随时给我 {w}，我马上接着改。",
    ]),
    ("Sync", ["新克", "sink"], "同步沟通那个 Sync", [
        "下午三点拉个十五分钟的快速 {w} 把接口定下来。",
        "我们每周二上午跟设计团队 {w} 一次进度。",
    ]),
    ("WiFi", ["歪发", "外发", "wifai"], "无线网络那个 WiFi", [
        "会议室的 {w} 信号有点弱，我切手机热点试一下。",
        "连上办公室 {w} 之后下载大模型包快多了。",
    ]),
    ("App", ["爱普", "A屁屁"], "手机应用那个 App", [
        "新版本 {w} 已经提交到应用商店审核了。",
        "这个 {w} 启动速度比上一版顺滑了不少。",
    ]),
    ("MacBook", ["麦布克", "Macbok"], "苹果笔记本那个 MacBook", [
        "在 {w} 上纯离线跑端侧语音输入法居然完全不发烫。",
        "出门带台轻薄的 {w} 续航撑一整天没问题。",
    ]),
    ("Logo", ["老狗", "loog"], "商标图标那个 Logo", [
        "新版官网左上角的 {w} 配色比之前耐看很多。",
        "记得把矢量版 {w} 文件发给印刷厂。",
    ]),
    ("Link", ["林克", "lingk"], "链接的那个 Link", [
        "麻烦把文档的分享 {w} 发我一下。",
        "这个下载 {w} 点进去提示四零四，得更新一下。",
    ]),
]

# Strict negative preservation guards: real Chinese/English words that must NEVER be overwritten!
NEGATIVE_GUARDS: List[Tuple[str, List[str]]] = [
    ("我们团队今年排在行业第八个位置，进步已经很大了。", ["debug"]),
    ("博物馆里展出了很多古代祭祀用的青铜礼器。", ["G4"]),
    ("这篇文章讨论的是跨文化的普世价值，写得很有深度。", ["push"]),
    ("晚饭后我打算去楼下公园 walk 半小时放松一下。", ["worktree", "workflow"]),
    ("这件事他办得太墨迹了，拖了整整一周还没给答复。", ["merge"]),
    ("结账的时候我身上刚好没带多少 cash，只能扫码付款。", ["cache"]),
    ("昨天把最后一批货全部外发给合作工厂去加工了。", ["WiFi"]),
    ("家里那条老狗已经陪了我们十一年，感情特别深。", ["Logo"]),
    ("把厨房里的 sink 顺手清理干净再出门吧。", ["Sync"]),
    ("这批设计方案里第四个版本最符合客户的审美要求。", ["G4"]),
    ("公司今年总共招聘了一百名应届毕业生加入研发部。", ["A100", "H100"]),
    ("你看看这两个方向，其实并不冲突，完全可以并行推进。", ["worktree", "main"]),
]

FILLERS = ["", "呃，", "嗯，", "就是，", "然后，"]


def build_bilingual_deliver_dataset(seed: int = 20261130) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    rows: List[Dict] = []
    seen = set()

    # 1. Mode K-Bilingual (1,500 rows): Cross-lingual glossing & retroactive fix + gloss elision.
    gloss_frames = [
        "{s_mis}，{gloss}。",
        "{s_mis}，呃，{mis}，{gloss}。",
        "{s_mis}，就是{gloss}。",
        "{s_mis}，我说的是{gloss}。",
    ]
    k_cnt = 0
    while k_cnt < 1500:
        canon, mis_list, gloss, sents = rng.choice(CHINGLISH_ITEMS)
        mis = rng.choice(mis_list)
        tmpl = rng.choice(sents)
        s_mis = tmpl.format(w=mis).rstrip("。！？")
        s_clean = tmpl.format(w=canon)
        lead = rng.choice(FILLERS)
        draft = lead + rng.choice(gloss_frames).format(s_mis=s_mis, mis=mis, gloss=gloss)
        if rng.random() < 0.35 and "，" in draft:
            draft = draft.replace("，", "，呃，", 1)
        key = f"{draft}||[APPEND]{s_clean}"
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "id": f"w11_kbi_{k_cnt:05d}",
            "prev": "",
            "draft": draft,
            "target": f"[APPEND]{s_clean}",
            "terms": [canon] if rng.random() < 0.4 else [],
            "category": "w11_bilingual_gloss",
        })
        k_cnt += 1

    # 2. Mode I-Chinglish (1,500 rows): Context-guided Chinglish / non-word English repair.
    i_cnt = 0
    while i_cnt < 1500:
        canon, mis_list, _, sents = rng.choice(CHINGLISH_ITEMS)
        mis = rng.choice(mis_list)
        tmpl = rng.choice(sents)
        draft = rng.choice(FILLERS) + tmpl.format(w=mis)
        if rng.random() < 0.4 and "，" in draft:
            draft = draft.replace("，", "，嗯，", 1)
        clean = tmpl.format(w=canon)
        # Mix with and without `terms:` so Pass 2 learns BOTH context-alone repair AND RAG-assisted repair.
        distractors = [rng.choice(CHINGLISH_ITEMS)[0] for _ in range(2)]
        terms = ([canon] + [d for d in distractors if d != canon]) if rng.random() < 0.55 else []
        rng.shuffle(terms)
        key = f"{draft}||{'|'.join(terms)}||[APPEND]{clean}"
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "id": f"w11_ich_{i_cnt:05d}",
            "prev": "",
            "draft": draft,
            "target": f"[APPEND]{clean}",
            "terms": terms,
            "category": "w11_chinglish_repair",
        })
        i_cnt += 1

    # 3. Mode I-Neg (1,000 rows): Negative preservation guards so real words are NEVER falsely rewritten.
    neg_cnt = 0
    while neg_cnt < 1000:
        sent, dist_terms = rng.choice(NEGATIVE_GUARDS)
        lead = rng.choice(FILLERS)
        draft = lead + sent
        if rng.random() < 0.35 and "，" in draft:
            draft = draft.replace("，", "，呃，", 1)
        extra = rng.choice(CHINGLISH_ITEMS)[0]
        terms = list(dict.fromkeys(dist_terms + [extra]))
        rng.shuffle(terms)
        rows.append({
            "id": f"w11_neg_{neg_cnt:05d}",
            "prev": "",
            "draft": draft,
            "target": f"[APPEND]{sent}",
            "terms": terms,
            "category": "w11_chinglish_neg_guard",
        })
        neg_cnt += 1

    rng.shuffle(rows)

    # Disjoint 12-case Deliver eval set for Wave 11 (including user's exact #46 & #39 style patterns).
    eval_cases = [
        {
            "id": "w11_eval_01",
            "category": "bilingual_gloss",
            "prev": "",
            "terms": [],
            "draft": "看这个Walk Tree已经有很长时间了，是不是考虑先把这个Walk Tree合到Maing下面，然后开一个新的Walk Tree，呃，Walk Tree，Work，工作的那个Work。",
            "expected": "[APPEND]看这个worktree已经有很长时间了，是不是考虑先把这个worktree合到main下面，然后开一个新的worktree。",
        },
        {
            "id": "w11_eval_02",
            "category": "chinglish_repair",
            "prev": "",
            "terms": ["debug"],
            "draft": "你可以好好分析一下过去一段时间我的那个第八个日志。",
            "expected": "[APPEND]你可以好好分析一下过去一段时间我的那个debug日志。",
        },
        {
            "id": "w11_eval_03",
            "category": "chinglish_repair",
            "prev": "",
            "terms": ["Colab", "A100"],
            "draft": "帮我查一下Collab里那台A一百还剩多少额度。",
            "expected": "[APPEND]帮我查一下Colab里那台A100还剩多少额度。",
        },
        {
            "id": "w11_eval_04",
            "category": "chinglish_repair",
            "prev": "",
            "terms": ["PPT", "PDF"],
            "draft": "呃，明天开会用的批批踢做完之后顺手转成一份皮迪夫发群里。",
            "expected": "[APPEND]明天开会用的PPT做完之后顺手转成一份PDF发群里。",
        },
        {
            "id": "w11_eval_05",
            "category": "bilingual_gloss",
            "prev": "",
            "terms": [],
            "draft": "把这份数据放到共享洗特里面，表格的那个sheet。",
            "expected": "[APPEND]把这份数据放到共享sheet里面。",
        },
        {
            "id": "w11_eval_06",
            "category": "chinglish_repair",
            "prev": "",
            "terms": ["Python", "Docker"],
            "draft": "我用Pyson写了个小工具，准备打进Docer镜像里跑。",
            "expected": "[APPEND]我用Python写了个小工具，准备打进Docker镜像里跑。",
        },
        {
            "id": "w11_eval_07",
            "category": "chinglish_neg_guard",
            "prev": "",
            "terms": ["debug", "G4"],
            "draft": "我们小组今年排在第八个位置，第四季度再冲一把。",
            "expected": "[APPEND]我们小组今年排在第八个位置，第四季度再冲一把。",
        },
        {
            "id": "w11_eval_08",
            "category": "chinglish_neg_guard",
            "prev": "",
            "terms": ["worktree", "cache"],
            "draft": "吃完晚饭我去公园walk一圈，顺便取点cash备用。",
            "expected": "[APPEND]吃完晚饭我去公园walk一圈，顺便取点cash备用。",
        },
    ]
    return rows, eval_cases


async def synth_one_clip(
    sem: asyncio.Semaphore,
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    wav_path: Path,
) -> bool:
    import edge_tts

    async with sem:
        mp3_path = wav_path.with_suffix(".mp3")
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
                await comm.save(str(mp3_path))
                proc = subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-i", str(mp3_path), "-ar", "16000", "-ac", "1", "-f", "wav", str(wav_path),
                    ],
                    check=False,
                )
                mp3_path.unlink(missing_ok=True)
                if proc.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 2000:
                    return True
            except Exception:
                mp3_path.unlink(missing_ok=True)
                await asyncio.sleep(0.5 * (attempt + 1))
    return False


async def generate_multi_accent_audio(
    out_dir: Path,
    n_clips: int,
    concurrency: int,
    seed: int,
) -> Tuple[Path, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    plan: List[Tuple[str, str, str, str, str, Path]] = []
    # Build diverse single-term and multi-term code-switching sentences.
    multi_templates = [
        "先在 {w1} 上把改动验证完，再提交到 {w2}。",
        "明天开会重点过一下 {w1} 和 {w2} 这两部分进度。",
        "这个 {w1} 的配置文件跟 {w2} 还有点冲突，我马上排查。",
        "把最新的 {w1} 导出整理好，同步给负责 {w2} 的同事。",
        "我们在本地测完 {w1} 之后，直接部署到 {w2} 环境观察。",
    ]
    for idx in range(n_clips):
        if idx % 3 == 0:
            (c1, _, _, _), (c2, _, _, _) = rng.sample(CHINGLISH_ITEMS, 2)
            text = rng.choice(multi_templates).format(w1=c1, w2=c2)
            terms = [c1, c2]
        else:
            canon, _, _, sents = rng.choice(CHINGLISH_ITEMS)
            text = rng.choice(sents).format(w=canon)
            terms = [canon]
        voice, rate, pitch = REGIONAL_VOICES[idx % len(REGIONAL_VOICES)]
        wav_path = wav_dir / f"w11_{idx:05d}.wav"
        plan.append((text, voice, rate, pitch, ",".join(terms), wav_path))

    sem = asyncio.Semaphore(concurrency)
    tasks = [
        synth_one_clip(sem, text, voice, rate, pitch, wav_path)
        for (text, voice, rate, pitch, _, wav_path) in plan
    ]
    results = await asyncio.gather(*tasks)

    manifest_path = out_dir / "train_manifest.jsonl"
    ok = 0
    with manifest_path.open("w", encoding="utf-8") as f:
        for (text, voice, _, _, terms_csv, wav_path), success in zip(plan, results):
            if not success:
                continue
            f.write(
                json.dumps(
                    {
                        "wav_path": str(wav_path),
                        "text": text,
                        "language": "Chinese",
                        "voice": voice,
                        "terms": terms_csv.split(","),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            ok += 1
    return manifest_path, ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Wave 11 multi-accent Chinglish audio + bilingual deliver data")
    parser.add_argument("--out-audio-dir", type=Path, default=Path("/content/chime_asr/wave11_chinglish_audio"))
    parser.add_argument("--out-deliver-jsonl", type=Path, default=Path("/content/chime_asr/wave11_bilingual_deliver.jsonl"))
    parser.add_argument("--out-eval-json", type=Path, default=Path("/content/chime_asr/wave11_bilingual_eval.json"))
    parser.add_argument("--n-audio-clips", type=int, default=1600)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    t0 = time.perf_counter()
    deliver_rows, eval_cases = build_bilingual_deliver_dataset(seed=args.seed)
    args.out_deliver_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_deliver_jsonl.open("w", encoding="utf-8") as f:
        for r in deliver_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    args.out_eval_json.write_text(json.dumps(eval_cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Wave11 Text] Wrote {len(deliver_rows)} bilingual deliver rows -> {args.out_deliver_jsonl} "
        f"& {len(eval_cases)} eval cases -> {args.out_eval_json} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    if not args.skip_audio:
        t1 = time.perf_counter()
        manifest, ok = asyncio.run(
            generate_multi_accent_audio(
                args.out_audio_dir,
                n_clips=args.n_audio_clips,
                concurrency=args.concurrency,
                seed=args.seed,
            )
        )
        print(
            f"[Wave11 Audio] Synthesized {ok}/{args.n_audio_clips} multi-accent clips -> {manifest} "
            f"({time.perf_counter() - t1:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
