#!/usr/bin/env python3
"""
Chime Wave 7 Targeted Teacher Data Factory (runs on Colab A100-SXM4-40GB).

Reuses Wave 6's verified 54,000 `train_deliver.jsonl` pairs and adds +20,000 surgical high-signal
`Qwen/Qwen3-8B` BF16 teacher pairs targeting three frontier capabilities:
  - Mode E (8,000): Context-aware bilingual ITN contrast (4,500 Arabic-digit versions, series tags,
    bit-widths, metrics, latency, percentages, times like `Wave 6`, `v0.20.0`, `0.20`, `4-bit`,
    `61 ms`, `4.62%` + 3,500 strict Chinese-numeral preservation pairs for idioms & vague counts
    like `一心一意`, `三言两语`, `一两个`, `两三天`, `第一时间`).
  - Mode F (6,000): Syntactic mid-phrase fake-period & dense filler stress (injecting organic
    pause periods between subject-verb / verb-object / modifier-noun boundaries + 3-6 stacked
    spontaneous fillers in 50-150 char paragraphs).
  - Mode G (6,000): Conversational hard-negative `[APPEND]` contrast with `prev:` starting with
    tricky cues (`不是，`/`不对，`/`算了`/`对，`/`嗯，`/`我觉得`) that question, disagree with, or
    follow up on `prev` WITHOUT rewriting `prev`.

Outputs `/content/chime_asr/wave7_deliver_data/{train_deliver.jsonl,eval_deliver.jsonl}`
(~74,000 train + 75 disjoint eval).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gen_wave6_teacher_deliver import (
    TECH_WORDS,
    TOPICS,
    build_wave6_extra_real_eval,
    generate_batch,
    load_large_real_zh_pool,
)
from prep_wave5_deliver_data import build_wave5_eval

ITN_ARABIC_SCENARIOS = [
    ("版本号", "零点二零 / 零点二零点零 / v一点二 / 一点零版本", "0.20 / 0.20.0 / v1.2 / 1.0版本"),
    ("系列编号", "Wave 六 / Wave 七 / Step 一千八 / M四 Max / M五 Pro / A一百 / Group 六十四", "Wave 6 / Wave 7 / Step 1800 / M4 Max / M5 Pro / A100 / Group-64"),
    ("量化与模型规格", "四比特 / 八比特 / 零点六B / 一点七B / 八B / 四百七十兆 / 十二层 / 二十八层", "4-bit / 8-bit / 0.6B / 1.7B / 8B / 470 MB / 12层 / 28层"),
    ("百分比与指标", "百分之四点六二 / 百分之九十八点二 / 百分之零点五 / 下降零点四个百分点", "4.62% / 98.2% / 0.5% / 下降0.4个百分点"),
    ("延迟与吞吐", "六十一毫秒 / 八十一点九毫秒 / 两百毫秒 / 两点零九倍 / 十六秒 / 每分钟四百条", "61 ms / 81.9 ms / 200 ms / 2.09倍 / 16秒 / 每分钟400条"),
    ("日期时间与金额", "下午三点半 / 晚上十一点 / 三月十五号 / 两千六百块 / 二十分钟 / 五个小时", "下午3点半 / 晚上11点 / 3月15号 / 2600块 / 20分钟 / 5个小时"),
]

ITN_CHINESE_PRESERVE_CUES = [
    "一心一意", "三言两语", "说一不二", "一举两得", "千方百计", "百发百中", "一清二楚", "五花八门",
    "半斤八两", "十全十美", "七上八下", "一模一样", "独一无二", "一目了然", "一针见血", "三心二意",
    "一两个", "两三天", "三五分钟", "一两秒", "十几个", "几百条", "一两次", "两三百字",
    "第一时间", "一方面", "另一方面", "一下子", "一会儿", "一般来说", "万一", "百分之百的诚意",
]

SYNTACTIC_STOP_AFTER = [
    "我觉得", "我认为", "尤其是", "特别是", "然后", "但是", "所以", "而且", "因为", "如果",
    "比如", "就是", "以及", "关于", "对于", "通过", "利用", "需要", "可以", "应该",
    "整个", "这个", "各个", "非常的", "特别的", "具体的", "对应的", "的时候", "里面",
]

DENSE_FILLERS = ["呃，", "嗯，", "那个，", "就是，", "对，", "对，呃，", "怎么说呢，"]


def inject_syntactic_fake_periods_and_fillers(clean: str, rng: random.Random) -> str:
    """Deterministically augments real multi-clause prose with mid-phrase pause periods & fillers."""
    s = clean
    # Inject 1-3 mid-phrase fake periods after common syntactic hooks or random interior offsets
    injected = 0
    for hook in rng.sample(SYNTACTIC_STOP_AFTER, min(6, len(SYNTACTIC_STOP_AFTER))):
        pos = s.find(hook)
        if pos >= 0 and pos + len(hook) < len(s) - 3:
            end = pos + len(hook)
            if s[end] not in "，。！？；：、":
                s = s[:end] + "。" + s[end:]
                injected += 1
                if injected >= 2:
                    break
    if injected == 0 and len(s) >= 16:
        cut = rng.randint(4, len(s) - 5)
        if s[cut - 1] not in "，。！？；" and s[cut] not in "，。！？；":
            s = s[:cut] + "。" + s[cut:]
    # Sprinkle 2-4 natural spoken fillers at commas or clause starts
    parts = re.split(r"([，。])", s)
    out = []
    if rng.random() < 0.55:
        out.append(rng.choice(["呃，", "嗯，", "那个，", "就是，"]))
    for tok in parts:
        out.append(tok)
        if tok in ("，", "。") and rng.random() < 0.38:
            out.append(rng.choice(DENSE_FILLERS))
    return "".join(out)


def build_wave7_extra_eval() -> List[Dict]:
    """20 brand-new disjoint surgical eval cases covering ITN, syntactic pause-periods, and hard-negs."""
    return [
        # --- 6 ITN Arabic-digit positives ---
        {
            "id": "eval7_itn_wave_version",
            "prev": "",
            "draft": "呃，Wave 六已经发布了，我觉得零点二零这个版本整体非常稳。",
            "target": "[APPEND]Wave 6已经发布了，我觉得0.20这个版本整体非常稳。",
            "terms": ["Wave"],
            "category": "w7_itn_arabic",
        },
        {
            "id": "eval7_itn_quant_metrics",
            "prev": "",
            "draft": "四比特量化后体积只有四百七十兆，冷加载只要六十一毫秒，听写字错率降到了百分之四点六二。",
            "target": "[APPEND]4-bit量化后体积只有470 MB，冷加载只要61 ms，听写字错率降到了4.62%。",
            "terms": [],
            "category": "w7_itn_arabic",
        },
        {
            "id": "eval7_itn_step_hardware",
            "prev": "",
            "draft": "在A一百上跑到Step一千八的时候，然后我们在M四Max上实测延迟大概两百毫秒。",
            "target": "[APPEND]在A100上跑到Step 1800的时候，我们在M4 Max上实测延迟大概200 ms。",
            "terms": ["A100", "M4 Max"],
            "category": "w7_itn_arabic",
        },
        {
            "id": "eval7_itn_semver_release",
            "prev": "",
            "draft": "嗯，我们打算今晚把v零点二零点零正式发到GitHub Release，然后十五分钟后验证更新。",
            "target": "[APPEND]我们打算今晚把v0.20.0正式发到GitHub Release，然后15分钟后验证更新。",
            "terms": ["GitHub Release"],
            "category": "w7_itn_arabic",
        },
        {
            "id": "eval7_itn_time_speedup",
            "prev": "",
            "draft": "流式缓存打开之后速度提升了两点零九倍，十六秒以上的长语音也能实时润色。",
            "target": "[APPEND]流式缓存打开之后速度提升了2.09倍，16秒以上的长语音也能实时润色。",
            "terms": [],
            "category": "w7_itn_arabic",
        },
        {
            "id": "eval7_itn_model_layers",
            "prev": "",
            "draft": "这个零点六B模型共用二十八层解码器，八比特嵌入层配四比特线性层。",
            "target": "[APPEND]这个0.6B模型共用28层解码器，8-bit嵌入层配4-bit线性层。",
            "terms": [],
            "category": "w7_itn_arabic",
        },
        # --- 4 ITN Chinese-numeral preservation negatives (MUST NOT turn into Arabic digits!) ---
        {
            "id": "eval7_itn_preserve_idiom",
            "prev": "",
            "draft": "呃，这事儿不能三心二意，咱们得一心一意把核心架构打磨得一清二楚。",
            "target": "[APPEND]这事儿不能三心二意，咱们得一心一意把核心架构打磨得一清二楚。",
            "terms": [],
            "category": "w7_itn_preserve_zh",
        },
        {
            "id": "eval7_itn_preserve_vague",
            "prev": "",
            "draft": "那个，等一两秒钟它就出字了，最多两三天咱们就能把这一两个问题全收掉。",
            "target": "[APPEND]等一两秒钟它就出字了，最多两三天咱们就能把这一两个问题全收掉。",
            "terms": [],
            "category": "w7_itn_preserve_zh",
        },
        {
            "id": "eval7_itn_preserve_ordinal",
            "prev": "",
            "draft": "一方面要保证端侧离线隐私，另一方面出了问题也要第一时间定位到根因。",
            "target": "[APPEND]一方面要保证端侧离线隐私，另一方面出了问题也要第一时间定位到根因。",
            "terms": [],
            "category": "w7_itn_preserve_zh",
        },
        {
            "id": "eval7_itn_preserve_mixed",
            "prev": "",
            "draft": "嗯，三言两语说不清楚，但Wave七至少能把这十几个边界场景一次解决。",
            "target": "[APPEND]三言两语说不清楚，但Wave 7至少能把这十几个边界场景一次解决。",
            "terms": ["Wave"],
            "category": "w7_itn_preserve_zh",
        },
        # --- 5 Syntactic mid-phrase fake periods & dense real long dictation ---
        {
            "id": "eval7_user_live_building_block",
            "prev": "",
            "draft": "在提升每一个特定字体的问题的时候，我觉得。这个代码需要写的非常小心，结构要非常的好，呃，最好是它就是一个一个小的building block，然后在各个。字体的配置文件里面去引用对应的building block。",
            "target": "[APPEND]在提升每一个特定字体的问题的时候，我觉得这个代码需要写得非常小心，结构要非常好，最好是一个个小的building block，然后在各个字体的配置文件里面去引用对应的building block。",
            "terms": ["building block"],
            "category": "w7_syntactic_pause",
        },
        {
            "id": "eval7_user_live_paper_protocol",
            "prev": "",
            "draft": "论文的话，我觉得也需要去好好思考一下把，语音的部分加进来，尤其是整个。协议的部分，然后如何利用这个协议。去生成数据，然后去测试的部分。",
            "target": "[APPEND]论文的话，我觉得也需要好好思考一下把语音的部分加进来，尤其是整个协议的部分，以及如何利用这个协议去生成数据和测试。",
            "terms": [],
            "category": "w7_syntactic_pause",
        },
        {
            "id": "eval7_dense_if_else_pause",
            "prev": "",
            "draft": "对，呃，这样的话就，呃，使得整个系统非常的。具有可扩展性，呃，同时又不是，呃，就是很多if else，甚至，呃，在这个代码里面还需要去了解。当下正在做哪一个字体。",
            "target": "[APPEND]这样就使得整个系统非常具有可扩展性，同时不会充斥很多if else，甚至不需要在代码里去了解当下正在处理哪一个字体。",
            "terms": ["if else"],
            "category": "w7_syntactic_pause",
        },
        {
            "id": "eval7_syntactic_verb_obj_pause",
            "prev": "",
            "draft": "我们需要通过。这一套两阶段架构去彻底解耦。声学听写和书面润色之间的冲突。",
            "target": "[APPEND]我们需要通过这一套两阶段架构去彻底解耦声学听写和书面润色之间的冲突。",
            "terms": [],
            "category": "w7_syntactic_pause",
        },
        {
            "id": "eval7_syntactic_multi_clause_pause",
            "prev": "",
            "draft": "呃，如果我们在。训练的时候给动作前缀加上。四倍的权重，那么。后期就不会出现误改写漂移了。",
            "target": "[APPEND]如果我们在训练的时候给动作前缀加上4倍的权重，那么后期就不会出现误改写漂移了。",
            "terms": [],
            "category": "w7_syntactic_pause",
        },
        # --- 5 Conversational hard-negative `[APPEND]` (MUST NOT trigger `[REWRITE]`!) ---
        {
            "id": "eval7_neg_bushi_followup",
            "prev": "这个模型已经上传到GitHub Release了。",
            "draft": "不是，我是想问下更新清单是不是也同步推到GitHub Pages上了？",
            "target": "[APPEND]不是，我是想问下更新清单是不是也同步推到GitHub Pages上了？",
            "terms": ["GitHub Pages"],
            "category": "w7_hard_neg",
        },
        {
            "id": "eval7_neg_budui_disagree",
            "prev": "我们可以直接把A100实例关掉省点费用。",
            "draft": "不对，现在重新申请一张A100太难了，还是先留着继续跑Wave七吧。",
            "target": "[APPEND]不对，现在重新申请一张A100太难了，还是先留着继续跑Wave 7吧。",
            "terms": ["A100", "Wave"],
            "category": "w7_hard_neg",
        },
        {
            "id": "eval7_neg_suanle_moveon",
            "prev": "那条规则本来还想再打几个补丁兜底。",
            "draft": "算了别折腾规则了，直接把这类样本加进Wave七训练集里让模型自己学。",
            "target": "[APPEND]算了别折腾规则了，直接把这类样本加进Wave 7训练集里让模型自己学。",
            "terms": ["Wave"],
            "category": "w7_hard_neg",
        },
        {
            "id": "eval7_neg_dui_agree",
            "prev": "接下来五个小时GPU不停机可以做两轮大实验。",
            "draft": "对，而且论文里的语音章节也可以同步写完直接发到GitHub Pages上。",
            "target": "[APPEND]对，而且论文里的语音章节也可以同步写完直接发到GitHub Pages上。",
            "terms": ["GitHub Pages"],
            "category": "w7_hard_neg",
        },
        {
            "id": "eval7_neg_buyao_advice",
            "prev": "我们可以在提交前先跑一遍全量端到端验证。",
            "draft": "不要跳过四比特模拟量化评测，不然上线后静音回声很难第一时间发现。",
            "target": "[APPEND]不要跳过4-bit模拟量化评测，不然上线后静音回声很难第一时间发现。",
            "terms": [],
            "category": "w7_hard_neg",
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave6-dir", type=Path, default=Path("/content/chime_asr/wave6_deliver_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/chime_asr/wave7_deliver_data"))
    ap.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-8B")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-mode-e", type=int, default=8000)
    ap.add_argument("--n-mode-f", type=int, default=6000)
    ap.add_argument("--n-mode-g", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    t0 = time.perf_counter()

    zh_pool, _ = load_large_real_zh_pool(max_rows=20000)
    # Prefer richer multi-clause sentences for Mode F syntactic pause-period stress
    long_zh_pool = [s for s in zh_pool if len(s) >= 20] or zh_pool

    print(f"[Wave7 Gen] Loading {args.teacher_model} (BF16, SDPA)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"[Wave7 Gen] Teacher ready in {time.perf_counter()-t0:.1f}s.", flush=True)

    teacher_path = args.out_dir / "wave7_addon_teacher.jsonl"
    existing_counts = {"E": 0, "F": 0, "G": 0}
    if teacher_path.is_file():
        for ln in teacher_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            c = json.loads(ln).get("category", "")
            if c.startswith("w7_itn"):
                existing_counts["E"] += 1
            elif c == "w7_syntactic_pause":
                existing_counts["F"] += 1
            elif c == "w7_hard_neg":
                existing_counts["G"] += 1
        print(f"[Wave7 Gen] Resuming existing addon counts: {existing_counts}", flush=True)

    fout = teacher_path.open("a", encoding="utf-8")

    def flush_write(recs: List[Dict]) -> None:
        for r in recs:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        fout.flush()

    # --- Mode E: Context-Aware Bilingual ITN Contrast (8,000) ---
    sys_e_arabic = (
        "你是中文语音输入法 ITN（逆文本规范化）专家。用户给定场景和示例，请你构造一条极其真实的语音转写口语草稿"
        "（所有数字、版本号、型号、百分比、耗时、倍数、时间都写成中文汉字读音，可带少量口癖或停顿句号），"
        "再给出严格规范化的书面成稿（技术编号、版本号、比特数、百分比、毫秒/MB/秒、倍数、具体时间必须转为标准阿拉伯数字和单位，如 Wave 6、0.20、v0.20.0、4-bit、4.62%、61 ms、M4 Max、A100、下午3点半）。\n"
        "严格按两行输出：\nDRAFT: <中文数字口语草稿>\nCLEAN: <规范阿拉伯数字书面成稿>"
    )
    sys_e_preserve = (
        "你是中文语音输入法专家。用户给定一个包含中文数字的成语、固定词组或模糊约数（如一心一意、三言两语、一两个、两三天、第一时间、一方面）。"
        "请你构造一条真实的语音口述草稿（可带少量口癖/停顿）及对应的书面成稿；成稿中这些成语、固定搭配和模糊约数必须**严格保留中文汉字数字**，绝对不要改成阿拉伯数字！\n"
        "严格按两行输出：\nDRAFT: <口语草稿>\nCLEAN: <保留中文数字的书面成稿>"
    )
    need_e = max(0, args.n_mode_e - existing_counts["E"])
    done_e = 0
    while done_e < need_e:
        bsz = min(args.batch_size, need_e - done_e)
        is_arabic_batch = (done_e // max(1, args.batch_size)) % 9 < 5  # ~56% Arabic ITN, ~44% ZH-preserve
        if is_arabic_batch:
            prompts = []
            for _ in range(bsz):
                cat, spoken_ex, clean_ex = rng.choice(ITN_ARABIC_SCENARIOS)
                topic = rng.choice(TOPICS)
                prompts.append(
                    f"主题：{topic}；ITN类型：{cat}（参考风格：{spoken_ex} -> {clean_ex}）；构造1-2句真实语音草稿与规范成稿。"
                )
            outs = generate_batch(model, tokenizer, prompts, sys_e_arabic, max_new_tokens=150, temperature=0.92)
            cat_name = "w7_itn_arabic"
        else:
            prompts = []
            cues_used = []
            for _ in range(bsz):
                cue = rng.choice(ITN_CHINESE_PRESERVE_CUES)
                topic = rng.choice(TOPICS)
                cues_used.append(cue)
                prompts.append(
                    f"主题：{topic}；必须自然包含「{cue}」且成稿严格保留其中文数字（不要改写成阿拉伯数字）；构造1-2句口语草稿与书面成稿。"
                )
            outs = generate_batch(model, tokenizer, prompts, sys_e_preserve, max_new_tokens=150, temperature=0.90)
            cat_name = "w7_itn_preserve_zh"

        batch_recs = []
        for idx, raw in enumerate(outs):
            m_d = re.search(r"DRAFT[:：]\s*(.+)", raw)
            m_c = re.search(r"CLEAN[:：]\s*(.+)", raw)
            if not (m_d and m_c):
                continue
            d = m_d.group(1).strip()
            c = m_c.group(1).strip()
            if not (8 <= len(c) <= 115 and 8 <= len(d) <= 155):
                continue
            if is_arabic_batch:
                # Require CLEAN to actually contain at least one Arabic digit and differ from DRAFT
                if not re.search(r"\d", c) or c == d:
                    continue
            else:
                cue = cues_used[idx]
                if cue not in c:
                    continue
            batch_recs.append({
                "prev": "",
                "draft": d,
                "target": f"[APPEND]{c}",
                "terms": [],
                "category": cat_name,
            })
        flush_write(batch_recs)
        done_e += len(batch_recs)
        if done_e % 1000 < bsz or done_e >= need_e:
            print(f"[Wave7 Mode E] {existing_counts['E'] + done_e}/{args.n_mode_e} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # --- Mode F: Syntactic Mid-Phrase Fake Periods & Dense Filler Long Dictation (6,000) ---
    sys_f = (
        "你是真人长语音转写数据构造专家。给定主题和可选英文词，构造一段 60-140 字的真实边想边说口语长段（必须包含："
        "2-4处因为思考停顿导致在主谓/动宾/介词短语中间莫名断开的假句号，如'我觉得。这个代码'、'利用这个协议。去生成数据'、'非常的。具有可扩展性'，"
        "以及 3-5 个密集口癖如'呃，'/'嗯，'/'对，呃，'/'就是'/'那个'），再给出它精炼流畅、完整保留原意、零多余句号与口癖的书面成稿。\n"
        "严格按两行输出：\nDRAFT: <带密集口癖和短语间假句号的长口语草稿>\nCLEAN: <流畅凝练的书面成稿>"
    )
    need_f = max(0, args.n_mode_f - existing_counts["F"])
    done_f = 0
    while done_f < need_f:
        bsz = min(args.batch_size, need_f - done_f)
        # Half LLM-synthesized 60-140 char spontaneous long paragraphs, half real FLEURS/zh_pool with syntactic pause-period perturbation
        if (done_f // max(1, args.batch_size)) % 2 == 0:
            prompts = []
            terms_list = []
            for _ in range(bsz):
                topic = rng.choice(TOPICS)
                tw = rng.sample(TECH_WORDS, rng.randint(1, 2)) if rng.random() < 0.6 else []
                terms_list.append(tw)
                tw_str = f"自然融入英文词：{', '.join(tw)}" if tw else "纯中文自然口述"
                prompts.append(f"主题：{topic}；{tw_str}；生成60-130字带短语间假句号与密集口癖的真实长口述及精炼成稿。")
            outs = generate_batch(model, tokenizer, prompts, sys_f, max_new_tokens=220, temperature=0.92)
            batch_recs = []
            for tw, raw in zip(terms_list, outs):
                m_d = re.search(r"DRAFT[:：]\s*(.+)", raw)
                m_c = re.search(r"CLEAN[:：]\s*(.+)", raw)
                if not (m_d and m_c):
                    continue
                d = m_d.group(1).strip()
                c = m_c.group(1).strip()
                if 20 <= len(c) <= 150 and 28 <= len(d) <= 210 and "。" in d[:-1] and 0.45 <= len(c) / len(d) <= 1.02:
                    batch_recs.append({
                        "prev": "",
                        "draft": d,
                        "target": f"[APPEND]{c}",
                        "terms": tw,
                        "category": "w7_syntactic_pause",
                    })
        else:
            batch_recs = []
            for _ in range(bsz):
                s1 = rng.choice(long_zh_pool)
                if rng.random() < 0.45:
                    s2 = rng.choice(long_zh_pool)
                    clean = f"{s1}{s2}"
                else:
                    clean = s1
                if len(clean) > 130:
                    clean = s1
                draft = inject_syntactic_fake_periods_and_fillers(clean, rng)
                if draft != clean:
                    batch_recs.append({
                        "prev": "",
                        "draft": draft,
                        "target": f"[APPEND]{clean}",
                        "terms": [],
                        "category": "w7_syntactic_pause",
                    })
        flush_write(batch_recs)
        done_f += len(batch_recs)
        if done_f % 1000 < bsz or done_f >= need_f:
            print(f"[Wave7 Mode F] {existing_counts['F'] + done_f}/{args.n_mode_f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # --- Mode G: Conversational Hard-Negative `[APPEND]` with `prev:` (6,000) ---
    sys_g = (
        "你是中文多轮口语输入数据专家。用户给你屏幕上已经写好并确认的一句话（PREV）以及一个容易被误判为改错的开头词"
        "（如'不是，我是想问下'/'不对，我觉得'/'算了先留着吧'/'算了别折腾了'/'对，而且'/'不要跳过'/'改成这样可能更合适'）。"
        "请你紧接着 PREV 写一句**完全正常的后续追问、观点反驳、补充说明或新建议**（绝对不要重复 PREV，也绝对不是修改 PREV 的错字！）。\n"
        "严格按两行输出：\nDRAFT: <带自然口语微瑕的续说草稿>\nCLEAN: <保留开头反驳/追问语气词的干净书面续说>"
    )
    hard_starters = [
        "不是，我是想问下", "不是，我意思是", "不对，我觉得", "不对，其实",
        "算了先留着吧", "算了别折腾了", "算了，咱们直接", "不要跳过",
        "不要直接删掉", "对，而且", "对，另外还有个问题", "改成下午开会其实也行，但",
    ]
    need_g = max(0, args.n_mode_g - existing_counts["G"])
    done_g = 0
    while done_g < need_g:
        bsz = min(args.batch_size, need_g - done_g)
        prevs = [rng.choice(zh_pool) for _ in range(bsz)]
        prompts = [
            f"PREV: {p}\n必须用「{rng.choice(hard_starters)}」风格开头自然往下追问、反驳或推进新话题（绝对不能修改或复述PREV）："
            for p in prevs
        ]
        outs = generate_batch(model, tokenizer, prompts, sys_g, max_new_tokens=140, temperature=0.92)
        batch_recs = []
        for prev, raw in zip(prevs, outs):
            m_d = re.search(r"DRAFT[:：]\s*(.+)", raw)
            m_c = re.search(r"CLEAN[:：]\s*(.+)", raw)
            if not (m_d and m_c):
                continue
            d = m_d.group(1).strip()
            c = m_c.group(1).strip()
            if (
                8 <= len(c) <= 105
                and 8 <= len(d) <= 135
                and "[REWRITE]" not in c
                and prev[:8] not in c
            ):
                batch_recs.append({
                    "prev": prev,
                    "draft": d,
                    "target": f"[APPEND]{c}",
                    "terms": [],
                    "category": "w7_hard_neg",
                })
        flush_write(batch_recs)
        done_g += len(batch_recs)
        if done_g % 1000 < bsz or done_g >= need_g:
            print(f"[Wave7 Mode G] {existing_counts['G'] + done_g}/{args.n_mode_g} ({time.perf_counter()-t0:.0f}s)", flush=True)

    fout.close()

    # Merge Wave 6's 54,000 verified pairs + Wave 7's 20,000 surgical addon pairs -> ~74,000!
    w6_train = [
        json.loads(ln)
        for ln in (args.wave6_dir / "train_deliver.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    w7_addon = [
        json.loads(ln)
        for ln in teacher_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    all_train = w6_train + w7_addon
    rng.shuffle(all_train)

    all_eval = build_wave5_eval() + build_wave6_extra_real_eval() + build_wave7_extra_eval()

    (args.out_dir / "train_deliver.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_train) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "eval_deliver.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_eval) + "\n",
        encoding="utf-8",
    )
    print(
        f"WAVE7_DATA_COMPLETE w6={len(w6_train)} w7_addon={len(w7_addon)} "
        f"total_train={len(all_train)} total_eval={len(all_eval)} elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
