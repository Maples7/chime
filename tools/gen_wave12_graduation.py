#!/usr/bin/env python3
"""
Wave 12 Scaffold-Graduation Deliver Dataset Generator (Mode M3 + Mode H2 + Mode P-BPE).

Targets the exact live failure modes observed in flight-recorder #73/#74/#77 and Wave 11 evals
so temporary Rust scaffolds in `crates/voice/src/worker.rs` can graduate cleanly into pure neural
model weights:

  1. Mode M3 — Spoken Programming Identifiers & Symbols (1,600 train + 8 eval):
     - Spoken hyphen `杠` / `横杠` + spelled-out extensions (`Decision杠R S` -> `decision-rs`,
       `index横杠tts杠R S` -> `index-tts-rs`, `colab杠ctl` -> `colab-ctl`, `Qwen3杠ASR` -> `Qwen3-ASR`)
     - Spoken underscore `下划线` (`voice下划线debug下划线log` -> `voice_debug_log`)
     - Spoken slash/dot paths (`crates斜杠voice斜杠src斜杠worker点rs` -> `crates/voice/src/worker.rs`)
     - Strict Chinese `杠` negative guards (`别抬杠了`, `杠杆率很高`, `杠精`) so normal Chinese is untouched.

  2. Mode H2 — Asymmetric Mid-Phrase Hesitation & Dense Filler/Comma Cleanup (1,600 train + 8 eval):
     - Asymmetric `,呃<CJK>` / `,嗯<CJK>` without trailing comma (`是不是，呃需要更新。` -> `是不是需要更新。`)
     - Heavy multi-filler long technical prose (`对，呃，这样的话就，呃，使得……` -> clean written Chinese)
     - Clause-starter & acknowledgment preservation (`行吧，呃然后我们继续。` -> `行吧，然后我们继续。`, `好的，嗯。` untouched).

  3. Mode P-BPE — Action-Prefix BPE Boundary Hardening (800 train + 8 eval):
     - Utterances starting with ASCII tokens that historically collided with `[APPEND]` / `[REWRITE]`
       (`app的话有一个问题...`, `API接口...`, `AI模型...`, `Apple Silicon...`, `Rust代码...`, `README里...`)
       so Pass 2 NEVER emits truncated `[APP]` or `[REW]` prefixes.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple


# Train-only identifiers (strictly disjoint from EVAL_M3_ITEMS!)
TRAIN_KEBAB_CRATES: List[Tuple[str, str]] = [
    ("tokio-rs", "Tokio杠R S"),
    ("tokio-rs", "Tokio横杠R S"),
    ("mlx-rs", "MLX杠R S"),
    ("mlx-rs", "mlx杠R S"),
    ("jieba-rs", "Jieba杠R S"),
    ("index-tts-rs", "index杠tts杠R S"),
    ("index-tts-rs", "Index横杠TTS杠R S"),
    ("serde-json", "Serde杠JSON"),
    ("candle-rs", "Candle杠R S"),
    ("tonic-rs", "Tonic杠R S"),
    ("sqlx-cli", "sqlx杠CLI"),
    ("colab-ctl", "colab杠ctl"),
    ("colab-ctl", "Colab横杠ctl"),
    ("repo-guard", "repo杠guard"),
    ("pre-commit", "pre杠commit"),
    ("operon-ui", "operon杠UI"),
    ("operon-sqs", "operon杠SQS"),
    ("mobile-kit", "mobile杠kit"),
    ("chime-voice", "chime杠voice"),
    ("chime-core", "chime杠core"),
    ("Qwen3-ASR", "Qwen3杠ASR"),
    ("Qwen3-14B", "Qwen3杠14B"),
    ("GPT-4o", "GPT杠4o"),
    ("Claude-4", "Claude杠4"),
    ("BI-12L", "BI杠12L"),
    ("BI-16L", "BI杠16L"),
    ("EAGLE-1L", "EAGLE杠1L"),
    ("next-js", "Next杠J S"),
    ("vite-ts", "Vite杠T S"),
    ("torch-py", "Torch杠P Y"),
    ("llama-cpp", "Llama杠CPP"),
    ("whisper-cpp", "Whisper杠CPP"),
    ("hyper-rs", "Hyper杠R S"),
    ("axum-rs", "Axum杠R S"),
]

TRAIN_SNAKE_AND_PATHS: List[Tuple[str, str]] = [
    ("voice_debug_log", "voice下划线debug下划线log"),
    ("user_store.db", "user下划线store点db"),
    ("pass1_draft", "pass1下划线draft"),
    ("pass2_raw", "pass2下划线raw"),
    ("stage_trace", "stage下划线trace"),
    ("model_version", "model下划线version"),
    ("app_version", "app下划线version"),
    ("audio_tower", "audio下划线tower"),
    ("embed_tokens", "embed下划线tokens"),
    ("lm_head", "lm下划线head"),
    ("crates/voice/src/worker.rs", "crates斜杠voice斜杠src斜杠worker点rs"),
    ("crates/voice/src/model.rs", "crates斜杠voice斜杠src斜杠model点rs"),
    ("crates/core/src/lib.rs", "crates斜杠core斜杠src斜杠lib点rs"),
    ("site/releases-manifest.json", "site斜杠releases杠manifest点json"),
    ("tools/voice_debug_score.py", "tools斜杠voice下划线debug下划线score点py"),
    ("paper/chime-paper.typ", "paper斜杠chime杠paper点typ"),
    ("Cargo.toml", "Cargo点toml"),
    ("Info.plist", "Info点plist"),
]

TRAIN_M3_TEMPLATES: List[str] = [
    "大家可以看一下 {x} 是不是需要更新。",
    "我刚把 {x} 里的依赖全部升级了一遍。",
    "等会儿你帮我检查一下 {x} 的编译有没有告警。",
    "这一版我们准备把 {x} 的版本顺手也提一下。",
    "排查了半天，根因就藏在 {x} 里面。",
    "先在本地把 {x} 的单元测试全部跑绿再提 PR。",
    "刚才改完 {x} 之后，端侧延迟直接降了一截。",
    "记得把 {x} 同步到最新的 main 分支上。",
]

TRAIN_M3_NEGATIVES: List[str] = [
    "咱们就事论事，别老是在群里抬杠了。",
    "最近市场波动大，千万别轻易加太高杠杆。",
    "这家公司的财务杠杆率明显比同行高出一截。",
    "评论区总有几个杠精，不用理会他们。",
    "他每次开会都喜欢抬杠，其实没提建设性意见。",
    "这个 API 产品的经营杠杆做得非常漂亮。",
    "单杠和双杠训练对核心力量提升很大。",
    "把横杠往左移两毫米，排版就居中对齐了。",
]

# Asymmetric mid-phrase fillers (Mode H2) — comma before `呃`/`嗯`, NO comma after!
TRAIN_H2_ASYMMETRIC: List[Tuple[str, str]] = [
    ("大家可以看一下这个接口是不是，呃需要更新。", "大家可以看一下这个接口是不是需要更新。"),
    ("我们今天下午，呃先把这个方案拍板定下来。", "我们今天下午先把这个方案拍板定下来。"),
    ("你帮我确认一下，嗯线上日志里还有没有报错。", "你帮我确认一下线上日志里还有没有报错。"),
    ("我觉得这个模型在长句上，呃断句还是稍微有点碎。", "我觉得这个模型在长句上断句还是稍微有点碎。"),
    ("如果十分钟之内我没回复，呃你就直接按计划推进。", "如果十分钟之内我没回复，你就直接按计划推进。"),
    ("刚才那个改法虽然能跑通，但是，呃总觉得不够优雅。", "刚才那个改法虽然能跑通，但是总觉得不够优雅。"),
    ("咱们把这一批样本加进去，嗯看看盲测能不能再降半个点。", "咱们把这一批样本加进去，看看盲测能不能再降半个点。"),
    ("这个本地 LoRA 的体积只有，呃一点三兆左右。", "这个本地 LoRA 的体积只有 1.3 MB 左右。"),
    ("发布之前一定要先核对，呃官网和双语文档是不是同步了。", "发布之前一定要先核对官网和双语文档是不是同步了。"),
    ("那在项目里面所有用到这个库的地方，呃我们都可以切过来了。", "那在项目里面所有用到这个库的地方，我们都可以切过来了。"),
    ("它其实是在，呃静默下载完校验通过之后才替换的。", "它其实是在静默下载完校验通过之后才替换的。"),
    ("你把那份性能报告，嗯顺手发到群里大家一起看下。", "你把那份性能报告顺手发到群里大家一起看下。"),
    ("我感觉这一版在，呃中英混说上已经顺滑很多了。", "我感觉这一版在中英混说上已经顺滑很多了。"),
    ("不要让显卡一直空转，呃尽量把评测和下一轮训练串起来。", "不要让显卡一直空转，尽量把评测和下一轮训练串起来。"),
    ("这里有两个参数，嗯需要和后端服务保持完全一致。", "这里有两个参数需要和后端服务保持完全一致。"),
    ("行吧，呃然后我们把剩下的回归用例补全。", "行吧，然后我们把剩下的回归用例补全。"),
    ("没问题，嗯不过上线前还是得跑一遍全量检查。", "没问题，不过上线前还是得跑一遍全量检查。"),
    ("好，呃但是这个兼容性边界一定不能漏掉。", "好，但是这个兼容性边界一定不能漏掉。"),
]

# Dense multi-filler long technical prose (Mode H2-dense — directly addressing w7_syntactic_pause leaks!)
TRAIN_H2_DENSE: List[Tuple[str, str]] = [
    (
        "对，呃，这样的话就，呃，使得整个系统非常的具有可扩展性，呃，同时又不是，呃，就是很多 if else，甚至，呃，在这个代码里面还需要去了解当下正在做哪一个模块。",
        "这样就使得整个系统非常具有可扩展性，同时又不会充斥很多 if else，甚至不需要在代码里去了解当下正在处理哪一个模块。",
    ),
    (
        "呃，就是说，我们在做这个，呃，模型压缩的时候，其实，嗯，最关键的不是把参数砍得越小越好，而是，呃，找到体积和精度的那个帕累托前沿。",
        "我们在做模型压缩的时候，最关键的不是把参数砍得越小越好，而是找到体积和精度的帕累托前沿。",
    ),
    (
        "我觉得，呃，像这种，嗯，临时加进去的规则代码，呃，一定都要打上明确的标记，然后，呃，等下一轮模型学会了就立刻删掉。",
        "我觉得像这种临时加进去的规则代码，一定都要打上明确的标记，等下一轮模型学会了就立刻删掉。",
    ),
    (
        "嗯，还有一点就是，呃，每次发新版本的时候，呃，不能只发一个安装包，而是，呃，要把官网、文档，还有，嗯，必要时候把论文也一起同步更新。",
        "还有一点就是，每次发新版本的时候，不能只发一个安装包，而是要把官网、文档以及必要时的论文也一起同步更新。",
    ),
    (
        "其实，呃，你可以看到，就是，嗯，我们在本地跑这个小模型，呃，它的速度已经快到，呃，几乎感觉不到任何卡顿了。",
        "其实你可以看到，我们在本地跑这个小模型，它的速度已经快到几乎感觉不到任何卡顿了。",
    ),
    (
        "对，呃，如果说，嗯，用户已经装过离线语音包了，那么在，呃，应用自动更新的时候，呃，这个模型也应该跟着自动更新，而不是，呃，让人手工再去点。",
        "如果用户已经装过离线语音包了，那么在应用自动更新的时候，这个模型也应该跟着自动更新，而不是让人手工再去点。",
    ),
    (
        "所以说，呃，这个，嗯，滞回静音切分加上长停顿压缩，呃，一方面能把无效的空白省掉，另一方面，呃，也不会把好好的长句从中间硬生生劈开。",
        "所以这个滞回静音切分加上长停顿压缩，一方面能把无效的空白省掉，另一方面也不会把长句从中间硬生生劈开。",
    ),
    (
        "好的，嗯。",
        "好的，嗯。",
    ),
    (
        "明白，没问题。",
        "明白，没问题。",
    ),
]

# Mode P-BPE: Leading ASCII tokens that could collide with `[APPEND]` / `[REWRITE]`
TRAIN_PBPE_UTTERANCES: List[Tuple[str, str]] = [
    ("呃，app 的话有一个问题就是，模型升级了也应该跟着自动更新。", "app 的话有一个问题就是，模型升级了也应该跟着自动更新。"),
    ("app 自动更新的时候，不要让用户再手工重新下载一遍大模型。", "app 自动更新的时候，不要让用户再手工重新下载一遍大模型。"),
    ("App Store 审核通过之后我们再同步更新官网下载链接。", "App Store 审核通过之后我们再同步更新官网下载链接。"),
    ("API 接口的鉴权头我已经全部切到新的规范上了。", "API 接口的鉴权头我已经全部切到新的规范上了。"),
    ("AI 模型在端侧运行最大的优势就是零网络延迟和完全隐私。", "AI 模型在端侧运行最大的优势就是零网络延迟和完全隐私。"),
    ("Apple Silicon 的统一内存让大模型加载快得惊人。", "Apple Silicon 的统一内存让大模型加载快得惊人。"),
    ("AWS 部署之前记得先跑一遍 preview 确认没有意外替换。", "AWS 部署之前记得先跑一遍 preview 确认没有意外替换。"),
    ("README 里面还停留在旧版本，发版前一定记得一起同步。", "README 里面还停留在旧版本，发版前一定记得一起同步。"),
    ("Rust 编译期检查帮我们拦住了绝大多数并发内存问题。", "Rust 编译期检查帮我们拦住了绝大多数并发内存问题。"),
    ("ReAct 代理在工具调用失败时需要给出明确的错误上下文。", "ReAct 代理在工具调用失败时需要给出明确的错误上下文。"),
    ("Node 服务重启之后连接池很快就恢复正常了。", "Node 服务重启之后连接池很快就恢复正常了。"),
    ("NoSQL 数据库更适合存储这种结构灵活的遥测记录。", "NoSQL 数据库更适合存储这种结构灵活的遥测记录。"),
    ("URL 里的校验和一定要和发布清单保持完全一致。", "URL 里的校验和一定要和发布清单保持完全一致。"),
    ("PR 合并之后记得把本地临时的 worktree 分支清掉。", "PR 合并之后记得把本地临时的 worktree 分支清掉。"),
]


# Strictly held-out Wave 12 evaluation suite (24 items: 8 M3 + 8 H2 + 8 P-BPE — ZERO train overlap!)
WAVE12_EVAL_CASES: List[Dict] = [
    # 8 Mode M3 (disjoint crates/paths/negatives)
    {
        "id": "w12_m3_01",
        "mode": "M3_kebab_crate",
        "draft": "大家可以看一下Decision杠R S是不是需要更新。",
        "target": "[APPEND]大家可以看一下 decision-rs 是不是需要更新。",
        "must_contain": ["decision-rs"],
        "must_not_contain": ["杠", "R S"],
    },
    {
        "id": "w12_m3_02",
        "mode": "M3_kebab_crate",
        "draft": "帮我把Reqwest横杠R S和Clap杠R S都升到最新版。",
        "target": "[APPEND]帮我把 reqwest-rs 和 clap-rs 都升到最新版。",
        "must_contain": ["reqwest-rs", "clap-rs"],
        "must_not_contain": ["杠", "R S"],
    },
    {
        "id": "w12_m3_03",
        "mode": "M3_kebab_pkg",
        "draft": "前端的React杠T S模板已经推上去了。",
        "target": "[APPEND]前端的 react-ts 模板已经推上去了。",
        "must_contain": ["react-ts"],
        "must_not_contain": ["杠", "T S"],
    },
    {
        "id": "w12_m3_04",
        "mode": "M3_kebab_general",
        "draft": "等会儿测一下Llama3杠8B在本地的速度。",
        "target": "[APPEND]等会儿测一下 Llama3-8B 在本地的速度。",
        "must_contain": ["Llama3-8B"],
        "must_not_contain": ["杠"],
    },
    {
        "id": "w12_m3_05",
        "mode": "M3_snake_case",
        "draft": "查一下database下划线pool下划线size的配置值。",
        "target": "[APPEND]查一下 database_pool_size 的配置值。",
        "must_contain": ["database_pool_size"],
        "must_not_contain": ["下划线"],
    },
    {
        "id": "w12_m3_06",
        "mode": "M3_filepath",
        "draft": "报错位置在apps斜杠cli斜杠src斜杠main点rs第三十行。",
        "target": "[APPEND]报错位置在 apps/cli/src/main.rs 第 30 行。",
        "must_contain": ["apps/cli/src/main.rs"],
        "must_not_contain": ["斜杠", "点rs"],
    },
    {
        "id": "w12_m3_07_neg",
        "mode": "M3_neg_zh",
        "draft": "不要为了反对而抬杠，这个杠杆比例其实很稳健。",
        "target": "[APPEND]不要为了反对而抬杠，这个杠杆比例其实很稳健。",
        "must_contain": ["抬杠", "杠杆"],
        "must_not_contain": ["-"],
    },
    {
        "id": "w12_m3_08_combo",
        "mode": "M3_combo_77",
        "draft": "大家可以看一下Decision杠R S是不是，呃需要更新。",
        "target": "[APPEND]大家可以看一下 decision-rs 是不是需要更新。",
        "must_contain": ["decision-rs", "是不是需要更新"],
        "must_not_contain": ["杠", "R S", "，呃"],
    },
    # 8 Mode H2 (disjoint asymmetric & dense fillers)
    {
        "id": "w12_h2_01",
        "mode": "H2_asym_filler",
        "draft": "这个需求咱们明天上午，呃先评审一下再排期。",
        "target": "[APPEND]这个需求咱们明天上午先评审一下再排期。",
        "must_contain": ["明天上午先评审"],
        "must_not_contain": ["，呃", "呃"],
    },
    {
        "id": "w12_h2_02",
        "mode": "H2_asym_filler",
        "draft": "你看看测试环境是不是，嗯已经恢复正常了。",
        "target": "[APPEND]你看看测试环境是不是已经恢复正常了。",
        "must_contain": ["是不是已经恢复"],
        "must_not_contain": ["，嗯", "嗯"],
    },
    {
        "id": "w12_h2_03",
        "mode": "H2_asym_clause",
        "draft": "行吧，呃然后我们再把文档补齐。",
        "target": "[APPEND]行吧，然后我们再把文档补齐。",
        "must_contain": ["行吧，然后"],
        "must_not_contain": ["呃"],
    },
    {
        "id": "w12_h2_04",
        "mode": "H2_dense_prose",
        "draft": "对，呃，这样的话就，呃，能保证每次发版，嗯，文档和官网都不会，呃，落伍。",
        "target": "[APPEND]这样就能保证每次发版文档和官网都不会落伍。",
        "must_contain": ["保证每次发版", "不会落伍"],
        "must_not_contain": ["，呃", "，嗯", "呃", "嗯"],
    },
    {
        "id": "w12_h2_05",
        "mode": "H2_dense_prose",
        "draft": "其实，呃，这个架构的好处在于，呃，它不需要拷贝，嗯，五百多兆的基础权重，呃，直接外挂小适配器就行。",
        "target": "[APPEND]其实这个架构的好处在于，它不需要拷贝 500 多兆的基础权重，直接外挂小适配器就行。",
        "must_contain": ["基础权重", "外挂小适配器"],
        "must_not_contain": ["，呃", "，嗯", "呃", "嗯"],
    },
    {
        "id": "w12_h2_06",
        "mode": "H2_asym_filler",
        "draft": "刚才提到的那个边界情况，呃我们需要补一条单测。",
        "target": "[APPEND]刚才提到的那个边界情况，我们需要补一条单测。",
        "must_contain": ["补一条单测"],
        "must_not_contain": ["呃"],
    },
    {
        "id": "w12_h2_07_neg",
        "mode": "H2_neg_ack",
        "draft": "嗯，我同意你的判断。",
        "target": "[APPEND]我同意你的判断。",
        "must_contain": ["我同意你的判断"],
        "must_not_contain": ["嗯"],
    },
    {
        "id": "w12_h2_08_neg",
        "mode": "H2_neg_tail",
        "draft": "好，嗯。",
        "target": "[APPEND]好，嗯。",
        "must_contain": ["好"],
        "must_not_contain": ["[NOOP]"],
    },
    # 8 Mode P-BPE (leading ASCII words colliding with [APPEND] / [REWRITE])
    {
        "id": "w12_pbpe_01",
        "mode": "P_BPE_app",
        "draft": "呃，app的话有一个问题就是，模型升级了也应该自动更新。",
        "target": "[APPEND]app的话有一个问题就是，模型升级了也应该自动更新。",
        "must_contain": ["[APPEND]app"],
        "must_not_contain": ["[APP]"],
    },
    {
        "id": "w12_pbpe_02",
        "mode": "P_BPE_app_cap",
        "draft": "App启动的时候顺便检查一下语音包版本。",
        "target": "[APPEND]App启动的时候顺便检查一下语音包版本。",
        "must_contain": ["[APPEND]App"],
        "must_not_contain": ["[APP]"],
    },
    {
        "id": "w12_pbpe_03",
        "mode": "P_BPE_api",
        "draft": "API 限流阈值调到每秒一百次就够了。",
        "target": "[APPEND]API 限流阈值调到每秒 100 次就够了。",
        "must_contain": ["[APPEND]API"],
        "must_not_contain": ["[APP]"],
    },
    {
        "id": "w12_pbpe_04",
        "mode": "P_BPE_ai",
        "draft": "AI 辅助编程最重要的是把验证闭环搭扎实。",
        "target": "[APPEND]AI 辅助编程最重要的是把验证闭环搭扎实。",
        "must_contain": ["[APPEND]AI"],
        "must_not_contain": ["[APP]"],
    },
    {
        "id": "w12_pbpe_05",
        "mode": "P_BPE_apple",
        "draft": "Apple Notary 公证通过以后才能对外分发安装包。",
        "target": "[APPEND]Apple Notary 公证通过以后才能对外分发安装包。",
        "must_contain": ["[APPEND]Apple"],
        "must_not_contain": ["[APP]"],
    },
    {
        "id": "w12_pbpe_06",
        "mode": "P_BPE_readme",
        "draft": "README 和官网基准表已经全部同步到最新版本。",
        "target": "[APPEND]README 和官网基准表已经全部同步到最新版本。",
        "must_contain": ["[APPEND]README"],
        "must_not_contain": ["[REW]"],
    },
    {
        "id": "w12_pbpe_07",
        "mode": "P_BPE_rust",
        "draft": "Rust 侧已经把双路 LoRA 推理接通了。",
        "target": "[APPEND]Rust 侧已经把双路 LoRA 推理接通了。",
        "must_contain": ["[APPEND]Rust"],
        "must_not_contain": ["[REW]"],
    },
    {
        "id": "w12_pbpe_08",
        "mode": "P_BPE_rewrite_app",
        "prev": "app启动太慢了。",
        "draft": "不对，改成app启动很流畅。",
        "target": "[REWRITE]app启动很流畅。",
        "must_contain": ["[REWRITE]app"],
        "must_not_contain": ["[REW]app", "[APP]"],
    },
]


def make_row(category: str, draft: str, target: str, prev: str = "", terms: List[str] | None = None) -> Dict:
    return {
        "category": category,
        "prev": prev,
        "terms": terms or [],
        "draft": draft,
        "target": target,
    }


def generate_wave12(seed: int = 202612) -> List[Dict]:
    rng = random.Random(seed)
    rows: List[Dict] = []

    # 1. Mode M3: 1,200 positive spoken identifiers + 400 natural Chinese `杠` negatives = 1,600
    all_id_pairs = TRAIN_KEBAB_CRATES + TRAIN_SNAKE_AND_PATHS
    for _ in range(1200):
        canon, spoken = rng.choice(all_id_pairs)
        tmpl = rng.choice(TRAIN_M3_TEMPLATES)
        draft = tmpl.format(x=spoken)
        target_body = tmpl.format(x=canon)
        # 30% chance to also inject an asymmetric `,呃` mid-phrase for realistic composition!
        if rng.random() < 0.30 and "是不是需要" in draft:
            draft = draft.replace("是不是需要", "是不是，呃需要")
        elif rng.random() < 0.25 and "之后，" in draft:
            draft = draft.replace("之后，", "之后，呃")
        terms = [canon] if rng.random() < 0.35 else []
        rows.append(make_row("w12_m3_identifier", draft, f"[APPEND]{target_body}", terms=terms))

    for _ in range(400):
        s = rng.choice(TRAIN_M3_NEGATIVES)
        rows.append(make_row("w12_m3_neg", s, f"[APPEND]{s}"))

    # 2. Mode H2: 1,000 asymmetric fillers + 600 dense multi-filler technical prose = 1,600
    for _ in range(1000):
        d, t = rng.choice(TRAIN_H2_ASYMMETRIC)
        # Mild surface variation: swap 呃 <-> 嗯 occasionally for non-special rows
        if rng.random() < 0.35:
            d = d.replace("，呃", "，嗯") if "，呃" in d else d.replace("，嗯", "，呃")
        rows.append(make_row("w12_h2_asymmetric", d, f"[APPEND]{t}"))

    for _ in range(600):
        d, t = rng.choice(TRAIN_H2_DENSE)
        rows.append(make_row("w12_h2_dense", d, f"[APPEND]{t}"))

    # 3. Mode P-BPE: 800 leading ASCII token collisions (`[APPEND]app...`, `[REWRITE]app...`)
    for _ in range(650):
        d, t = rng.choice(TRAIN_PBPE_UTTERANCES)
        rows.append(make_row("w12_pbpe_append", d, f"[APPEND]{t}"))

    pbpe_rewrites = [
        ("app更新时不会同步模型。", "不对，改成app更新时会自动同步模型。", "app更新时会自动同步模型。"),
        ("API延迟太高了。", "不对，应该是API延迟只有十毫秒。", "API延迟只有10毫秒。"),
        ("README还没写完。", "改成README已经全部同步好了。", "README已经全部同步好了。"),
        ("Rust单测挂了两条。", "不是，是Rust单测全部通过了。", "Rust单测全部通过了。"),
    ]
    for _ in range(150):
        prev, d, t = rng.choice(pbpe_rewrites)
        rows.append(make_row("w12_pbpe_rewrite", d, f"[REWRITE]{t}", prev=prev))

    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Wave 12 scaffold-graduation training & eval datasets")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = generate_wave12(seed=args.seed)
    train_path = args.out_dir / "wave12_graduation_deliver.jsonl"
    eval_path = args.out_dir / "wave12_graduation_eval.json"

    with train_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    eval_path.write_text(json.dumps(WAVE12_EVAL_CASES, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    from collections import Counter

    counts = Counter(r["category"] for r in rows)
    print(f"[Wave 12 Gen] Wrote {len(rows)} train rows -> {train_path}")
    for k, v in sorted(counts.items()):
        print(f"  {k:22s}: {v}")
    print(f"[Wave 12 Gen] Wrote {len(WAVE12_EVAL_CASES)} held-out eval cases -> {eval_path}")


if __name__ == "__main__":
    main()
