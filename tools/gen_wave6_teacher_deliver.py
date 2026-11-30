#!/usr/bin/env python3
"""
Chime Wave 6 Teacher Data Factory (runs on Colab A100-SXM4-40GB).

Uses a strong local open-weight LLM (`Qwen/Qwen3-8B` BF16, `enable_thinking=False`, SDPA
batched generation at batch_size=64) to generate ~40,000 genuinely natural, zero-template-feel
Chinese & ZH-EN bilingual `mode: deliver` training pairs, then merges with ~20,000 real-corpus
structured multi-sentence rollback / preservation / `[NOOP]` pairs -> ~60,000 total!

4 Teacher Generation Modes:
  - Mode A (20,000): Real written sentences (AISHELL-1 / FLEURS) -> hyper-realistic messy
    colloquial spoken draft (organic pause periods, stacked hedges, implicit restatements,
    spontaneous restarts) with 100% ground-truth target fidelity!
  - Mode B (8,000): Fresh bilingual tech / product / work / daily messy spoken <-> crisp written
    pairs with natural ZH-EN code-switching (`improve`, `deliver`, `Fn`, `latency`, `PR`, ...).
  - Mode C (7,000): Organic human spoken repairs on 1-2 sentence `prev` -> exact `[REWRITE]`.
  - Mode D (5,000): Brutal natural hard-negative continuations with `prev` starting with tricky
    cues (`不对`/`不是`/`算了`/`删掉`/`改成`/`不要`) -> exact `[APPEND]`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prep_wave4_human_backtrack import DOMAIN_PAIRS, pick_distractors
from prep_wave5_deliver_data import build_wave5_eval, build_wave5_train, clean_zh

TOPICS = [
    "AI 模型微调与量化评估", "macOS 输入法与延迟优化", "Rust 与 Swift 工程联调",
    "代码评审与 Pull Request 讨论", "产品需求评审与排期", "语音识别回溯与标点优化",
    "排版字体设计（基座、苹方、瘦金体）", "后端接口幂等与熔断降级", "数据库索引与查询性能",
    "灰度发布与线上监控告警", "CI/CD 构建与发版脚本", "苹果应用签名与公证流程",
    "端侧 MLX Metal 推理加速", "知识库文档与架构设计", "前端交互体验与状态管理",
    "团队周会同步与复盘", "技术方案选型与权衡", "个人日常安排与聚餐约时间",
    "读书笔记与写作润色", "客户反馈排查与线上故障定位", "投资理财与消费决策",
    "旅行计划与航班酒店安排", "健身作息与饮食习惯", "新硬件评测（M4 Max / M5 Pro）",
]

TECH_WORDS = [
    "improve", "deliver", "release", "latency", "PR", "staging", "prod", "Fn", "Backspace",
    "MLX", "A100", "QAT", "LoRA", "API", "cache", "timeout", "benchmark", "diff", "commit",
    "deploy", "debug", "fallback", "prompt", "token", "batch", "streaming", "rollback",
]

MODE_A_STYLES = [
    "加入自然的思考停顿误加句号（例如在主谓、动宾、连词或疑问词后面莫名断开加一个句号，如'还有什么。可以'、'已经。摁住'、'而是说。在最后'），同时带一点轻微口语填充词",
    "加入多层自然的口语起手式或冗余壳（例如'就是你感觉，如果说…'、'比如说，如果。假设…'、'怎么说呢，那个，其实…'、'呃，嗯呐，对吧'），保留原句全部事实",
    "加入一次不带'不对'的隐式换措辞重述（先说半句不够准确的表达，停顿一下直接换更精准的说法继续说完，例如'从整句的角度来讲。从书面表达的角度来讲，…'），不改变原句核心含义",
    "加入一次自然的口误回溯或中途改口（先说错一个时间/数字/词或半句起头，再用'不对'/'不是'/'算了重说'改成原句的正确表达）",
    "改成边想边说的真实长句口语节奏：带1-2处停顿误加句号、1-2个口癖词（呃/那个/嗯/就是/对吧）和轻微重复",
]


def load_large_real_zh_pool(max_rows: int = 35000) -> Tuple[List[str], List[str]]:
    from datasets import load_dataset

    zh_pool: List[str] = []
    en_pool: List[str] = []

    for split in ("train", "validation", "test"):
        try:
            ds = load_dataset("TwinkStart/aishell-1", split=split)
            if "audio" in ds.column_names:
                ds = ds.remove_columns(["audio"])
            for row in ds:
                txt = clean_zh(row.get("transcription") or row.get("text") or "")
                # AISHELL-1 transcripts lack internal commas; keep concise <= 22-char single clauses
                # so we never teach the model to strip commas from long multi-clause sentences.
                if 10 <= len(txt) <= 22:
                    zh_pool.append(txt)
                if len(zh_pool) >= max_rows:
                    break
            if len(zh_pool) >= max_rows:
                break
        except Exception:
            continue

    try:
        ds_fz = load_dataset("google/fleurs", "cmn_hans_cn", split="train")
        if "audio" in ds_fz.column_names:
            ds_fz = ds_fz.remove_columns(["audio"])
        for row in ds_fz:
            # Prefer `raw_transcription` (preserves real Chinese commas/punctuation) over normalized
            # `transcription` (which strips internal punctuation!).
            txt = clean_zh(row.get("raw_transcription") or row.get("transcription") or "")
            if 10 <= len(txt) <= 64 and (len(txt) <= 22 or any(p in txt for p in "，、；！？")):
                zh_pool.append(txt)
    except Exception:
        pass

    try:
        ds_fe = load_dataset("google/fleurs", "en_us", split="train")
        if "audio" in ds_fe.column_names:
            ds_fe = ds_fe.remove_columns(["audio"])
        for row in ds_fe:
            txt = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
            if 20 <= len(txt) <= 140:
                en_pool.append(txt)
    except Exception:
        pass

    zh_pool = list(dict.fromkeys(zh_pool))
    en_pool = list(dict.fromkeys(en_pool))
    print(f"[Wave6 Gen] Loaded real text pools: zh={len(zh_pool)}, en={len(en_pool)}", flush=True)
    return zh_pool, en_pool


def strip_think_and_quotes(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    s = s.strip().strip('"').strip("'").strip("“”").strip()
    # Collapse internal newlines for single-utterance drafts
    return s


@torch.no_grad()
def generate_batch(
    model,
    tokenizer,
    user_prompts: List[str],
    sys_prompt: str,
    max_new_tokens: int = 110,
    temperature: float = 0.85,
) -> List[str]:
    texts = []
    for up in user_prompts:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": up},
        ]
        try:
            t = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        texts.append(t)

    enc = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=512
    ).to(model.device)
    in_len = enc["input_ids"].shape[1]
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=0.92,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen = out[:, in_len:]
    decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
    return [strip_think_and_quotes(d) for d in decoded]


def build_wave6_extra_real_eval() -> List[Dict]:
    """15 additional realistic free-speech eval cases (including user's latest live utterance)."""
    return [
        # Exact latest live utterance from user!
        {
            "prev": "",
            "draft": "这个训练，整个过程和它的结果，你能分析一下吗？就是你感觉，如果说练更多的步数，或者说还有什么。可以进一步去improve这次训练的这个模型的。",
            "target": "[APPEND]你能分析一下这次训练的过程和结果吗？你觉得增加训练步数，或者还有什么方法可以进一步improve这个模型？",
            "terms": ["improve"],
            "category": "eval6_user_live_analysis",
        },
        {
            "prev": "",
            "draft": "就是我刚才试了一下，呃感觉怎么说呢。整体流畅度确实提升了不少，但是有些时候吧，说话停顿一下还是会莫名其妙。多出一个句号来。",
            "target": "[APPEND]我刚才试了一下，整体流畅度确实提升了不少，但有时候说话停顿还是会莫名其妙多出一个句号。",
            "terms": [],
            "category": "eval6_free_pause_multi",
        },
        {
            "prev": "",
            "draft": "我们目前这个方案的话，从开发的角度来看。从长期维护和扩展性的角度来看，把规则挪进模型里面肯定是对的。",
            "target": "[APPEND]从长期维护和扩展性的角度来看，我们目前这个方案把规则挪进模型里肯定是对的。",
            "terms": [],
            "category": "eval6_implicit_restate_free",
        },
        {
            "prev": "",
            "draft": "那个，如果说，假设我们在A100上再多生成个。五六万条数据，然后从头跑一轮干净的训练，效果会不会好很多？",
            "target": "[APPEND]如果我们在A100上再多生成五六万条数据，从头跑一轮干净的训练，效果会不会好很多？",
            "terms": ["A100"],
            "category": "eval6_stacked_conditional_pause",
        },
        {
            "prev": "",
            "draft": "我觉得现在最大的问题不是说模型不够大，而是说。咱们给它的训练素材多样性还不够，对吧？",
            "target": "[APPEND]我觉得现在最大的问题不是模型不够大，而是训练素材的多样性还不够。",
            "terms": [],
            "category": "eval6_ershishuo_pause",
        },
        {
            "prev": "今天先把测试环境部署好。明天上午十点我们一起过一下性能报告。",
            "draft": "呃前面说的十点不太方便，改成下午两点半吧。",
            "target": "[REWRITE]今天先把测试环境部署好。明天下午两点半我们一起过一下性能报告。",
            "terms": [],
            "category": "eval6_rewrite_natural_time",
        },
        {
            "prev": "这套机作模型在端侧跑得特别稳。",
            "draft": "前面那个不是机作啊，是基础的基，基座，另外把量化后的体积也记一下。",
            "target": "[REWRITE]这套基座模型在端侧跑得特别稳。另外把量化后的体积也记一下。",
            "terms": ["基座"],
            "category": "eval6_rewrite_natural_hybrid",
        },
        {
            "prev": "我们先确认一下接口协议。另外记得把旧的缓存目录清理一下。下午还要开个评审会。",
            "draft": "算了最后一句下午开会那个先别写了。",
            "target": "[REWRITE]我们先确认一下接口协议。另外记得把旧的缓存目录清理一下。",
            "terms": [],
            "category": "eval6_rewrite_3sent_drop_last",
        },
        {
            "prev": "今天这版语音延迟已经降得很低了。",
            "draft": "不是，我是想问下在M4 Max上冷启动加载要多少毫秒？",
            "target": "[APPEND]不是，我是想问下在M4 Max上冷启动加载要多少毫秒？",
            "terms": ["M4 Max"],
            "category": "eval6_neg_natural_bushi_q",
        },
        {
            "prev": "我们打算把这套规则代码全部删掉。",
            "draft": "不对，我觉得用户自定义的custom fillers还是应该保留下来。",
            "target": "[APPEND]不对，我觉得用户自定义的custom fillers还是应该保留下来。",
            "terms": ["custom fillers"],
            "category": "eval6_neg_natural_budui",
        },
        {
            "prev": "现在关掉一个Colab实例再重新申请太难了。",
            "draft": "算了先留着吧，后面要跑大规模数据生成正好直接用。",
            "target": "[APPEND]算了先留着吧，后面要跑大规模数据生成正好直接用。",
            "terms": ["Colab"],
            "category": "eval6_neg_natural_suanle",
        },
        {
            "prev": "请帮我把这段日志发给后端同学看一眼。",
            "draft": "呃等一下，算了先不发了没事。",
            "target": "[NOOP]",
            "terms": [],
            "category": "eval6_noop_natural",
        },
        {
            "prev": "",
            "draft": "这个PR里面我们顺便修了一个隐藏很久的tokenizer bug，就是中文在pre_tokenize的时候被拆成了单字。",
            "target": "[APPEND]这个PR里面我们顺便修了一个隐藏很久的tokenizer bug，就是中文在pre_tokenize的时候被拆成了单字。",
            "terms": ["PR", "tokenizer", "pre_tokenize"],
            "category": "eval6_preserve_bilingual_clean",
        },
        {
            "prev": "",
            "draft": "Uh, basically we need to uh benchmark both four-bit and eight-bit audio encoder latency on Apple Silicon.",
            "target": "[APPEND]We need to benchmark both 4-bit and 8-bit audio encoder latency on Apple Silicon.",
            "terms": ["Apple Silicon"],
            "category": "eval6_en_bilingual_clean",
        },
        {
            "prev": "我们已经把核心流程梳理完了。接下来把边界异常补齐就行。",
            "draft": "刚才从接下来开始的都删掉，改成直接进入压测阶段。",
            "target": "[REWRITE]我们已经把核心流程梳理完了。直接进入压测阶段。",
            "terms": [],
            "category": "eval6_rewrite_natural_anchor",
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/chime_asr/wave6_deliver_data"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-mode-a", type=int, default=14000)
    parser.add_argument("--n-mode-b", type=int, default=10000)
    parser.add_argument("--n-mode-c", type=int, default=6000)
    parser.add_argument("--n-mode-d", type=int, default=5000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    teacher_path = args.out_dir / "teacher_generated.jsonl"
    rng = random.Random(20261206)

    zh_pool, en_pool = load_large_real_zh_pool(max_rows=35000)

    print(f"[Wave6 Gen] Loading teacher {args.model} (BF16 + SDPA) on A100...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    model.eval()
    print(f"[Wave6 Gen] Teacher ready in {time.perf_counter()-t0:.1f}s.", flush=True)

    # Support resumable generation if partially written
    existing_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    if teacher_path.is_file():
        for ln in teacher_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            c = json.loads(ln).get("category", "")
            if c == "w6_llm_messy_real":
                existing_counts["A"] += 1
            elif c == "w6_llm_bilingual_pair":
                existing_counts["B"] += 1
            elif c == "w6_llm_natural_rewrite":
                existing_counts["C"] += 1
            elif c == "w6_llm_natural_hard_neg":
                existing_counts["D"] += 1
        print(f"[Wave6 Gen] Resuming with existing counts: {existing_counts}", flush=True)

    fout = teacher_path.open("a", encoding="utf-8")

    def flush_write(recs: List[Dict]) -> None:
        for r in recs:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        fout.flush()

    # --- Mode A: Real written sentence -> Hyper-realistic messy spoken draft (20,000) ---
    sys_a = (
        "你是中文语音识别口语数据模拟专家。用户给你一句干净的书面语和一种口语化要求，"
        "请你把它改写成一段极其自然逼真的真人语音识别原始草稿（ASR直接转写结果）。"
        "严格约束：严禁添加原句中不存在的新观点、新理由、新结论或额外事实！只能围绕原句自身的意思，"
        "加入自然的停顿误加句号、口癖填充、叠词起手、同义换措辞重述或口误回溯。"
        "只输出改写后的口语草稿本身，绝对不要加任何解释、引号或前缀。"
    )
    need_a = max(0, args.n_mode_a - existing_counts["A"])
    done_a = 0
    while done_a < need_a:
        bsz = min(args.batch_size, need_a - done_a)
        cleans = [rng.choice(zh_pool) for _ in range(bsz)]
        prompts = [
            f"书面原句：{c}\n口语化要求：{rng.choice(MODE_A_STYLES)}\n直接输出口语草稿（不得新增原句以外的观点）："
            for c in cleans
        ]
        outs = generate_batch(model, tokenizer, prompts, sys_a, max_new_tokens=88, temperature=0.82)
        batch_recs = []
        for clean, messy in zip(cleans, outs):
            messy = messy.replace("\n", "").strip()
            if (
                messy
                and len(messy) >= len(clean) * 0.90
                and len(messy) <= len(clean) * 2.1 + 16
                and "书面" not in messy[:6]
                and "口语" not in messy[:6]
                and "[APPEND]" not in messy
            ):
                batch_recs.append({
                    "prev": "",
                    "draft": messy,
                    "target": f"[APPEND]{clean}",
                    "terms": [],
                    "category": "w6_llm_messy_real",
                })
        flush_write(batch_recs)
        done_a += len(batch_recs)
        if done_a % 1000 < bsz or done_a >= need_a:
            print(f"[Wave6 Mode A] {existing_counts['A'] + done_a}/{args.n_mode_a} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # --- Mode B: Fresh Bilingual Tech/Product/Daily Messy Spoken <-> Crisp Written (8,000) ---
    sys_b = (
        "你是语音输入法书面润色专家。根据给定主题和可选英文词，虚构一段极其真实的真人语音口述草稿（带自然口癖、"
        "思考停顿误加句号、叠词起手、隐式换措辞重述或中英夹杂），再给出它精炼准确、零篡改原意的书面成稿。\n"
        "严格按两行输出：\nDRAFT: <口语草稿>\nCLEAN: <书面成稿>"
    )
    need_b = max(0, args.n_mode_b - existing_counts["B"])
    done_b = 0
    while done_b < need_b:
        bsz = min(args.batch_size, need_b - done_b)
        prompts = []
        terms_list = []
        for _ in range(bsz):
            topic = rng.choice(TOPICS)
            tw = rng.sample(TECH_WORDS, rng.randint(1, 2)) if rng.random() < 0.65 else []
            terms_list.append(tw)
            tw_str = f"自然融入英文词：{', '.join(tw)}" if tw else "纯中文自然表达"
            prompts.append(f"主题：{topic}；{tw_str}；长度1-2句，带真实思考停顿或口语重述。")
        outs = generate_batch(model, tokenizer, prompts, sys_b, max_new_tokens=160, temperature=0.92)
        batch_recs = []
        for tw, raw in zip(terms_list, outs):
            m_d = re.search(r"DRAFT[:：]\s*(.+)", raw)
            m_c = re.search(r"CLEAN[:：]\s*(.+)", raw)
            if not (m_d and m_c):
                continue
            d = m_d.group(1).strip()
            c = m_c.group(1).strip()
            if 8 <= len(c) <= 110 and 10 <= len(d) <= 160 and 0.40 <= len(c) / len(d) <= 1.05:
                batch_recs.append({
                    "prev": "",
                    "draft": d,
                    "target": f"[APPEND]{c}",
                    "terms": tw,
                    "category": "w6_llm_bilingual_pair",
                })
        flush_write(batch_recs)
        done_b += len(batch_recs)
        if done_b % 1000 < bsz or done_b >= need_b:
            print(f"[Wave6 Mode B] {existing_counts['B'] + done_b}/{args.n_mode_b} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # --- Mode C: Organic Natural Human Spoken Repairs on 1-2 Sentence `prev` -> `[REWRITE]` (7,000) ---
    sys_c = (
        "你是语音原地改错数据构造专家。用户给出屏幕上刚刚上屏的上一句（PREV）和最终希望改成的结果（FIXED）。"
        "请你模拟一个真人在看到屏幕错字或不满意后，再次按下语音键随口说出的简短自然纠错话语（口语化、自然多样，不要机械套话）。"
        "只输出用户随口说出的那句纠错语音草稿本身，不要加任何解释或引号。"
    )
    need_c = max(0, args.n_mode_c - existing_counts["C"])
    done_c = 0
    while done_c < need_c:
        bsz = min(args.batch_size, need_c - done_c)
        metas = []
        prompts = []
        for _ in range(bsz):
            kind = rng.random()
            if kind < 0.45:
                # Homophone entity patch across 1-2 sentences
                correct, wrong, _clarify, tmpl = rng.choice(DOMAIN_PAIRS)
                p_pre = rng.choice(zh_pool) if rng.random() < 0.4 else ""
                prev = f"{p_pre}{tmpl.format(wrong)}"
                fixed = f"{p_pre}{tmpl.format(correct)}"
                terms = [correct] + pick_distractors(rng, [correct], 2)
                prompts.append(f"PREV: {prev}\nFIXED: {fixed}\n模拟用户看到错词后自然口头纠正的话（可解释字义）：")
            elif kind < 0.72:
                # Partial rollback / replace last sentence of 2-sentence prev
                s1, s2 = rng.choice(zh_pool), rng.choice(zh_pool)
                prev = f"{s1}{s2}"
                if rng.random() < 0.5:
                    fixed = s1
                    prompts.append(f"PREV: {prev}\nFIXED: {fixed}\n模拟用户自然口头让删掉最后一句的话：")
                else:
                    s_new = rng.choice(zh_pool)
                    fixed = f"{s1}{s_new}"
                    prompts.append(f"PREV: {prev}\nFIXED: {fixed}\n模拟用户自然口头把最后一句改成新内容的话：")
                terms = []
            elif kind < 0.88:
                # Pause period removal
                s = rng.choice(zh_pool)
                cut = rng.randint(3, max(4, len(s) - 4))
                prev = s[:cut] + "。" + s[cut:]
                fixed = s
                terms = []
                prompts.append(f"PREV: {prev}\nFIXED: {fixed}\n模拟用户自然口头让去掉中间多余句号的话：")
            else:
                # Hybrid fix + continue
                correct, wrong, _clarify, tmpl = rng.choice(DOMAIN_PAIRS)
                cont = rng.choice(zh_pool)
                prev = tmpl.format(wrong)
                fixed = f"{tmpl.format(correct)}{cont}"
                terms = [correct]
                prompts.append(f"PREV: {prev}\nFIXED: {fixed}\n模拟用户一边纠正错词一边接着说下一句的话：")
            metas.append((prev, fixed, terms))

        outs = generate_batch(model, tokenizer, prompts, sys_c, max_new_tokens=96, temperature=0.90)
        batch_recs = []
        for (prev, fixed, terms), spoken in zip(metas, outs):
            spoken = spoken.replace("\n", "").strip()
            if 4 <= len(spoken) <= 100 and "[REWRITE]" not in spoken and "PREV" not in spoken:
                batch_recs.append({
                    "prev": prev,
                    "draft": spoken,
                    "target": f"[REWRITE]{fixed}",
                    "terms": terms,
                    "category": "w6_llm_natural_rewrite",
                })
        flush_write(batch_recs)
        done_c += len(batch_recs)
        if done_c % 1000 < bsz or done_c >= need_c:
            print(f"[Wave6 Mode C] {existing_counts['C'] + done_c}/{args.n_mode_c} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # --- Mode D: Brutal Natural Hard-Negative `[APPEND]` Continuations WITH `prev:` (5,000) ---
    sys_d = (
        "你是中文对话数据专家。用户给你上一句刚说完的文字（PREV）和一个容易误判的开头词（例如'不对'、'不是'、'算了'、'删掉'、'改成'、'不要'）。"
        "请你用这个开头词自然续写下一句新的观点、补充或话题转折（绝对不是修改上一句的错别字，而是正常往下接着聊！）。"
        "严格按两行输出：\nDRAFT: <带自然口语微瑕的续说草稿>\nCLEAN: <对应的干净书面续说>"
    )
    tricky_cues = ["不对", "不是", "算了", "删掉", "改成", "不要", "重说", "其实", "但是", "另外"]
    need_d = max(0, args.n_mode_d - existing_counts["D"])
    done_d = 0
    while done_d < need_d:
        bsz = min(args.batch_size, need_d - done_d)
        prevs = [rng.choice(zh_pool) for _ in range(bsz)]
        prompts = [
            f"PREV: {p}\n必须用「{rng.choice(tricky_cues)}」开头自然往下接着聊（观点反驳或推进新内容，不要改PREV的字）："
            for p in prevs
        ]
        outs = generate_batch(model, tokenizer, prompts, sys_d, max_new_tokens=140, temperature=0.92)
        batch_recs = []
        for prev, raw in zip(prevs, outs):
            m_d = re.search(r"DRAFT[:：]\s*(.+)", raw)
            m_c = re.search(r"CLEAN[:：]\s*(.+)", raw)
            if not (m_d and m_c):
                continue
            d = m_d.group(1).strip()
            c = m_c.group(1).strip()
            if 6 <= len(c) <= 100 and 6 <= len(d) <= 130 and "[REWRITE]" not in c:
                batch_recs.append({
                    "prev": prev,
                    "draft": d,
                    "target": f"[APPEND]{c}",
                    "terms": [],
                    "category": "w6_llm_natural_hard_neg",
                })
        flush_write(batch_recs)
        done_d += len(batch_recs)
        if done_d % 1000 < bsz or done_d >= need_d:
            print(f"[Wave6 Mode D] {existing_counts['D'] + done_d}/{args.n_mode_d} ({time.perf_counter()-t0:.0f}s)", flush=True)

    fout.close()

    # Merge LLM teacher data (~40,000) + structured real-corpus Wave 5 pairs (~19,000) -> ~59,000!
    llm_recs = [
        json.loads(ln)
        for ln in teacher_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    struct_recs = build_wave5_train(zh_pool[:12000], en_pool)
    all_train = llm_recs + struct_recs
    rng.shuffle(all_train)

    all_eval = build_wave5_eval() + build_wave6_extra_real_eval()

    (args.out_dir / "train_deliver.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_train) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "eval_deliver.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_eval) + "\n",
        encoding="utf-8",
    )
    print(
        f"WAVE6_DATA_COMPLETE llm={len(llm_recs)} struct={len(struct_recs)} "
        f"total_train={len(all_train)} total_eval={len(all_eval)} elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
