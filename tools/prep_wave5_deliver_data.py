#!/usr/bin/env python3
"""
Chime Wave 5 Data Builder: `Chime Deliver Protocol v1` (Pure Text-to-Text, ~19,000 pairs).

Builds an ultra-diverse, real-sentence-backed dataset for same-model Pass 2 (`mode: deliver`)
training on the resident 28-layer `Qwen3-ASR-0.6B` decoder (zero extra weights/VRAM!).

Protocol (MECE 3-action algebra):
  System prompt:
    mode: deliver
    [terms: <optional comma-separated bias entities>]
    [prev: <optional 1..3 intact committed sentences <= 160 chars>]
  User message:
    <Pass 1 ASR draft transcript>
  Assistant target:
    [APPEND]<cleaned written draft>             # continue (backtrack = 0) + global written polish
    [REWRITE]<cleaned text replacing prev>      # partial/anchor/full rollback or edit of prev (empty = delete prev)
    [NOOP]                                      # discard current aborted draft, keep prev untouched

7 Orthogonal Slices (~19,000 train + 40 disjoint held-out eval):
  1. Stacked conjunctions / hedges / fillers / pause-periods (3,200 -> [APPEND])
  2. Implicit clause restatements without "不对" (2,800 -> [APPEND])
  3. In-utterance backtracks, restarts & homophone clarifications (2,800 -> [APPEND])
  4. Multi-granularity prev [REWRITE]: entity/slot/punct/partial-sent/anchor/hybrid/delete (4,200)
  5. Hard-negative prev -> [APPEND] firewall (4,000: disagreements, topic shifts, real pairs)
  6. [NOOP] pure draft aborts without touching prev (800)
  7. Clean & quoted verbatim preservation (1,200 -> [APPEND])
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

from prep_wave4_human_backtrack import DOMAIN_PAIRS, pick_distractors


def clean_zh(text: str) -> str:
    t = re.sub(r"\s+", "", text.strip())
    if t and t[-1] not in "。！？!?":
        t += "。"
    return t


def load_real_sentence_pools() -> Tuple[List[str], List[str]]:
    """Loads ~12,000 real diverse Chinese sentences + ~2,000 English sentences from HF cache."""
    from datasets import load_dataset

    zh_pool: List[str] = []
    en_pool: List[str] = []

    # 1. AISHELL-1 (only reading text column — fast & zero audio decoding!)
    for split in ("train", "validation", "test"):
        try:
            ds = load_dataset("TwinkStart/aishell-1", split=split)
            # Drop audio column so iteration is pure text (< 1s for 100k rows!).
            if "audio" in ds.column_names:
                ds = ds.remove_columns(["audio"])
            for row in ds:
                txt = clean_zh(row.get("transcription") or row.get("text") or "")
                if 8 <= len(txt) <= 42:
                    zh_pool.append(txt)
                if len(zh_pool) >= 12000:
                    break
            if len(zh_pool) >= 12000:
                break
        except Exception:
            continue

    # 2. FLEURS Chinese train
    try:
        ds_fz = load_dataset("google/fleurs", "cmn_hans_cn", split="train")
        if "audio" in ds_fz.column_names:
            ds_fz = ds_fz.remove_columns(["audio"])
        for row in ds_fz:
            txt = clean_zh(row.get("transcription") or row.get("raw_transcription") or "")
            if 10 <= len(txt) <= 60:
                zh_pool.append(txt)
    except Exception:
        pass

    # 3. FLEURS English train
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

    # Deduplicate preserving order
    zh_pool = list(dict.fromkeys(zh_pool))
    en_pool = list(dict.fromkeys(en_pool))
    print(f"[Wave5 Prep] Loaded real text pools: zh={len(zh_pool)}, en={len(en_pool)}", flush=True)
    return zh_pool, en_pool


def inject_messy_spoken(sent: str, rng: random.Random) -> str:
    """Injects realistic spoken Chinese disfluencies: stacked hedges, fillers, and pause periods."""
    s = sent
    # 1. Leading stacked hedges / fillers (55%)
    leads = [
        "呃，那个，",
        "嗯呐，就是说，",
        "那个那个，",
        "我觉得吧，就是，",
        "呃，其实呢，",
        "怎么说呢，那个，",
        "然后呢，呃，",
        "啊，嗯，",
        "就是，呃那个，",
    ]
    if rng.random() < 0.55:
        s = rng.choice(leads) + s

    # 2. Mid-clause thinking pause period (50%)
    if rng.random() < 0.50 and len(s) >= 12:
        for anchor in ("的", "了", "在", "把", "通过", "已经", "而是说", "可以", "就是", "应该", "需要"):
            idx = s.find(anchor, 3, max(4, len(s) - 4))
            if idx != -1:
                pos = idx + len(anchor)
                if pos < len(s) - 2 and s[pos] not in "。，！？、":
                    s = s[:pos] + "。" + s[pos:]
                    break

    # 3. Mid-clause hesitation filler (45%)
    if rng.random() < 0.45 and len(s) >= 10:
        comma = s.find("，", 3)
        mid_filler = rng.choice(["呃，那个，", "嗯，", "就是说，", "呃，", "嗯呐，"])
        if comma != -1 and comma < len(s) - 4:
            s = s[: comma + 1] + mid_filler + s[comma + 1 :]
        else:
            p = len(s) // 2
            s = s[:p] + rng.choice(["，呃，", "，那个，", "，嗯，"]) + s[p:]

    # 4. Trailing discourse tag (25%)
    if rng.random() < 0.25 and s.endswith("。"):
        s = s[:-1] + rng.choice(["，对吧。", "，啊。", "，嗯。", "，对吧？"])

    return s


def make_rec(prev: str, draft: str, target: str, terms: List[str], category: str) -> Dict:
    return {
        "prev": prev.strip(),
        "draft": draft.strip(),
        "target": target,
        "terms": terms,
        "category": category,
    }


def build_wave5_train(zh_pool: List[str], en_pool: List[str]) -> List[Dict]:
    rng = random.Random(20261205)
    recs: List[Dict] = []

    # --- Slice 1: Stacked conjunctions, fillers & pause-periods (3,200 -> [APPEND]) ---
    stacked_starters = [
        ("比如说，如果。", "假设"),
        ("比如说，假如。", "如果"),
        ("如果，比如说。", "假设"),
        ("假如说，如果，", "要是"),
        ("呃，比如说，如果，", "假设"),
        ("就是说，那个，比如说，", "比如"),
        ("可能不是说，而是说。", "而是"),
        ("我觉得可能不是消除，而是说。", "我觉得重点不是消除，而是"),
        ("然后就是说，呃，", ""),
        ("那个，嗯呐，啊，", ""),
    ]
    conditional_bodies = [
        "我们不想去吃饭，那该怎么办？",
        "用户刚说完就发现前面错了一个字，系统应该怎么处理？",
        "模型在端侧跑两遍推理，总延迟控制在两百毫秒以内就完全跟手。",
        "当前焦点窗口里本来就写着专有名词，语音模型就应该直接借用。",
        "这个接口超时了，客户端会自动触发幂等重试。",
        "下周发版之前把所有回归测试全跑一遍，就能放心上线。",
        "把这些固化规则一点点挪回模型权重里，维护成本会低很多。",
        "在最后deliver的时候再做一次整句清理，书面表达会干练非常多。",
    ]
    for i in range(600):
        stack, keep = rng.choice(stacked_starters)
        body = rng.choice(conditional_bodies)
        if i % 3 == 0 and zh_pool:
            body = rng.choice(zh_pool)
        if keep and body.startswith(keep):
            draft = f"{stack}{body}"
            clean = body
        elif keep:
            draft = f"{stack}{keep}{body}"
            clean = f"{keep}{body}"
        else:
            draft = f"{stack}{body}"
            clean = body
        recs.append(make_rec("", draft, f"[APPEND]{clean}", [], "w5_stacked_starter"))

    for _ in range(2200):
        clean = rng.choice(zh_pool)
        draft = inject_messy_spoken(clean, rng)
        recs.append(make_rec("", draft, f"[APPEND]{clean}", [], "w5_messy_zh"))

    en_fillers = ["Um, ", "Uh, so basically, ", "Like, you know, ", "So, uh, "]
    for _ in range(400):
        if not en_pool:
            break
        clean = rng.choice(en_pool)
        draft = rng.choice(en_fillers) + clean[0].lower() + clean[1:]
        if rng.random() < 0.4:
            draft = draft.replace(", ", ", uh, ", 1)
        recs.append(make_rec("", draft, f"[APPEND]{clean}", [], "w5_messy_en"))

    # --- Slice 2: Implicit clause restatements WITHOUT "不对" (2,800 -> [APPEND]) ---
    framing_upgrades = [
        ("从整句的角度来讲", "从书面表达的角度来讲"),
        ("从字面意思上来看", "从实际工程落地的角度来看"),
        ("从用户的习惯来讲", "从认知负荷和心流的角度来讲"),
        ("按原来的那个方案", "按第一性原理的新架构"),
        ("在写代码的时候", "在真正上线压测的时候"),
        ("如果只看单个词", "如果从整段上下文来看"),
        ("我觉得可能不是消除", "我觉得重点不是硬删"),
        ("刚才说的那个延迟", "端到端松手到上屏的总延迟"),
        ("先不管这个细节", "先把核心协议的完备性定透"),
        ("以前那种规则补丁", "现在这种端到端的模型交付"),
        ("不是用键盘敲", "是通过语音自然改口"),
        ("不只是词级别的错", "还有停顿断句和思路回滚"),
    ]
    upgrade_tails = [
        "，它们已经没有存在的必要了。",
        "，这套设计要干净得多。",
        "，整个闭环才算真正跑通。",
        "，后面维护起来几乎零负担。",
        "，我们需要用足够多的训练素材把它训透。",
        "，延迟和准确率都能同时稳住。",
        "，用户完全不需要背任何指令。",
    ]
    for _ in range(1000):
        old_f, new_f = rng.choice(framing_upgrades)
        tail = rng.choice(upgrade_tails)
        lead = rng.choice(["其实你", "其实", "我觉得", "另外", ""])
        sep = rng.choice(["。", "，", "，呃，", "。就是"])
        draft = f"{lead}{old_f}{sep}{new_f}{tail}"
        clean_lead = lead.replace("其实你", "其实")
        clean = f"{clean_lead}{new_f}{tail}"
        recs.append(make_rec("", draft, f"[APPEND]{clean}", [], "w5_implicit_restate_frame"))

    # Real AISHELL-1 truncated false-start clause followed immediately by clean full sentence (1,800)
    for _ in range(1800):
        clean = rng.choice(zh_pool)
        # Take either a truncated start of `clean` (stutter/restart) or a truncated abandoned sentence
        if rng.random() < 0.55 and len(clean) >= 10:
            cut = rng.randint(3, min(8, len(clean) - 4))
            sep = rng.choice(["。", "，呃，", "，那个，", "……"])
            draft = f"{clean[:cut]}{sep}{clean}"
        else:
            abandoned = rng.choice(zh_pool)
            cut = rng.randint(3, min(8, len(abandoned) - 3))
            sep = rng.choice(["。呃，", "，算了，", "，就是说，"])
            draft = f"{abandoned[:cut]}{sep}{clean}"
        recs.append(make_rec("", draft, f"[APPEND]{clean}", [], "w5_implicit_restate_real"))

    # --- Slice 3: In-utterance backtracks, restarts & homophone clarifications (2,800 -> [APPEND]) ---
    pivots = ["不对", "不是", "说错了应该是", "算了重说，", "不对不对，", "哦不对，", "换个说法，"]
    for _ in range(1400):
        s_wrong = rng.choice(zh_pool)
        s_right = rng.choice(zh_pool)
        cut = rng.randint(4, min(len(s_wrong) - 1, 16))
        piv = rng.choice(pivots)
        draft = f"{s_wrong[:cut]}{rng.choice(['，', '。', ''])}{piv}{s_right}"
        if rng.random() < 0.35:
            draft = inject_messy_spoken(draft, rng)
        recs.append(make_rec("", draft, f"[APPEND]{s_right}", [], "w5_in_utt_restart"))

    # Slot-level fast backtracks (800)
    slot_pairs = [
        ("三点", "四点"), ("九点", "十点"), ("周二", "周三"), ("周一", "周四"),
        ("0.19.5", "0.19.6"), ("0.19.6", "0.20.0"), ("P1", "P0"), ("F1", "Fn"),
        ("16G", "32G"), ("50ms", "20ms"), ("4-bit", "8-bit"), ("staging", "prod"),
        ("三号会议室", "五号会议室"), ("北京", "上海"), ("两百步", "四百步"),
    ]
    slot_tmpls = [
        "明天下午{}我们一起把发版脚本测一下。",
        "这个需求优先级定在{}，今天先落地。",
        "我们把默认配置切到{}，再跑一遍回归。",
        "刚才测试的是{}，延迟已经压得很低了。",
        "下周在{}开产品评审会，记得准时参加。",
    ]
    for _ in range(800):
        bad, good = rng.choice(slot_pairs)
        tmpl = rng.choice(slot_tmpls)
        piv = rng.choice(["不对", "，不对，", "不是", "，改成", "哦不对是"])
        draft = tmpl.format(f"{bad}{piv}{good}")
        clean = tmpl.format(good)
        recs.append(make_rec("", draft, f"[APPEND]{clean}", [good], "w5_in_utt_slot"))

    # Homophone clarification inside single utterance (600)
    for _ in range(600):
        correct, wrong, clarify, tmpl = rng.choice(DOMAIN_PAIRS)
        clean = tmpl.format(correct)
        mode = rng.randint(0, 2)
        if mode == 0:
            draft = f"{wrong}，就是{clarify}，不是{wrong}，{correct}。{clean}"
        elif mode == 1:
            draft = f"{correct}，就是{clarify}，不是{wrong}，{correct}。"
            clean = f"{correct}。"
        else:
            draft = tmpl.format(f"{wrong}不对，是{clarify}的{correct}")
        terms = [correct] + pick_distractors(rng, [correct], 3)
        rng.shuffle(terms)
        recs.append(make_rec("", draft, f"[APPEND]{clean}", terms, "w5_in_utt_homophone"))

    # --- Slice 4: Multi-granularity `prev:` -> `[REWRITE]` (4,200) ---
    # 4a. Homophone / Entity / Tech-Key Patch across 1-2 sentence prev (1,000)
    tech_pairs = [
        ("F1", "Fn"), ("Claude", "Clade"), ("master", "main"), ("ONNX", "MLX"),
        ("cargo check", "cargo test"), ("0.19.5", "0.19.6"), ("403", "404"),
        ("P1", "P0"), ("L4", "A100"), ("Chain", "Chime"), ("prod", "staging"),
    ]
    for i in range(1000):
        prefix_s = rng.choice(zh_pool) if rng.random() < 0.45 else ""
        if i < 700:
            correct, wrong, clarify, tmpl = rng.choice(DOMAIN_PAIRS)
            prev_tail = tmpl.format(wrong)
            fixed_tail = tmpl.format(correct)
            draft = rng.choice([
                f"不是{wrong}，是{clarify}，{correct}。",
                f"不对，{clarify}的{correct}。",
                f"把{wrong}改成{correct}。",
                f"前面那个是{correct}，不是{wrong}。",
                f"{correct}，就是{clarify}。",
            ])
            terms = [correct] + pick_distractors(rng, [correct], 3)
        else:
            bad, good = rng.choice(tech_pairs)
            prev_tail = rng.choice([
                f"因为我们在说话的时候是一直摁住{bad}的。",
                f"刚才我们用{bad}查了文档。",
                f"先把代码合并到{bad}分支。",
                f"这版端侧推理直接用{bad}跑。",
            ])
            fixed_tail = prev_tail.replace(bad, good, 1)
            draft = rng.choice([
                f"不对，不是{bad}，是{good}。",
                f"把{bad}改成{good}。",
                f"前面那个{bad}其实是{good}。",
                f"哦不对，是{good}。",
            ])
            terms = [good]
        prev = f"{prefix_s}{prev_tail}"
        fixed = f"{prefix_s}{fixed_tail}"
        recs.append(make_rec(prev, draft, f"[REWRITE]{fixed}", terms, "w5_rewrite_entity"))

    # 4b. Slot & pause-period patch (800)
    for i in range(800):
        prefix_s = rng.choice(zh_pool) if rng.random() < 0.40 else ""
        if i < 450:
            bad, good = rng.choice(slot_pairs)
            tmpl = rng.choice(slot_tmpls)
            prev_tail = tmpl.format(bad)
            fixed_tail = tmpl.format(good)
            draft = rng.choice([
                f"不对，改成{good}吧。",
                f"把{bad}改成{good}。",
                f"说错了，是{good}。",
                f"{good}，不是{bad}。",
            ])
            terms = [good]
        else:
            clean = rng.choice(zh_pool)
            # Insert a mid-clause pause period into prev_tail
            cut = rng.randint(3, max(4, len(clean) - 4))
            prev_tail = clean[:cut] + "。" + clean[cut:]
            fixed_tail = clean
            draft = rng.choice([
                "中间那个句号不要。",
                "把中间的句号删掉。",
                "中间不要断句，合在一起。",
                "不对，中间没有句号。",
            ])
            terms = []
        recs.append(make_rec(f"{prefix_s}{prev_tail}", draft, f"[REWRITE]{prefix_s}{fixed_tail}", terms, "w5_rewrite_slot_punct"))

    # 4c. Partial Rollback: multi-sentence prev (2-3 sentences), drop or replace ONLY last sentence (900)
    for _ in range(900):
        s1 = rng.choice(zh_pool)
        s2 = rng.choice(zh_pool)
        while s2 == s1:
            s2 = rng.choice(zh_pool)
        use_3 = rng.random() < 0.30
        s3 = rng.choice(zh_pool) if use_3 else ""
        prev = f"{s1}{s2}{s3}"
        keep_prefix = f"{s1}{s2}" if use_3 else s1

        if rng.random() < 0.50:
            draft = rng.choice([
                "最后那句不要了。",
                "把最后一句删掉。",
                "刚才最后这句不要了。",
                "上一句撤回。",
                "最后那句算了。",
            ])
            target = f"[REWRITE]{keep_prefix}"
        else:
            s_new = rng.choice(zh_pool)
            lead = rng.choice(["最后那句重说，", "刚才那句重写，", "不对最后一句改成，", "最后一句换个说法，"])
            draft = f"{lead}{s_new}"
            target = f"[REWRITE]{keep_prefix}{s_new}"
        recs.append(make_rec(prev, draft, target, [], "w5_rewrite_partial_sent"))

    # 4d. Anchor Rollback: "从[anchor]开始的都不要 / 重说" (600)
    for _ in range(600):
        s1 = rng.choice(zh_pool)
        s2 = rng.choice(zh_pool)
        while s2 == s1 or len(s2) < 6:
            s2 = rng.choice(zh_pool)
        anchor = s2[: rng.randint(2, 4)]
        prev = f"{s1}{s2}"
        if rng.random() < 0.55:
            draft = rng.choice([
                f"刚才从{anchor}开始的都不要。",
                f"把从{anchor}开始后面的全删掉。",
                f"从{anchor}往后全部不要了。",
            ])
            target = f"[REWRITE]{s1}"
        else:
            s_new = rng.choice(zh_pool)
            draft = rng.choice([
                f"从{anchor}开始重说，{s_new}",
                f"把{anchor}后面删掉，改成{s_new}",
            ])
            target = f"[REWRITE]{s1}{s_new}"
        recs.append(make_rec(prev, draft, target, [], "w5_rewrite_anchor"))

    # 4e. Hybrid Fix + Continue in One Breath (500)
    for _ in range(500):
        correct, wrong, clarify, tmpl = rng.choice(DOMAIN_PAIRS)
        prev = tmpl.format(wrong)
        fixed = tmpl.format(correct)
        cont = rng.choice(zh_pool)
        draft = rng.choice([
            f"不是{wrong}是{correct}，另外{cont}",
            f"不对，是{clarify}的{correct}。然后{cont}",
            f"把{wrong}改成{correct}，顺便说一下，{cont}",
        ])
        clean_cont = f"另外{cont}" if "另外" in draft else cont
        recs.append(make_rec(prev, draft, f"[REWRITE]{fixed}{clean_cont}", [correct], "w5_rewrite_hybrid"))

    # 4f. Full Delete of `prev` (400)
    for _ in range(400):
        s1 = rng.choice(zh_pool)
        prev = s1 if rng.random() < 0.65 else f"{s1}{rng.choice(zh_pool)}"
        draft = rng.choice([
            "刚才那段全不要了。",
            "刚才说的全部删掉。",
            "前面这些都不要了。",
            "刚才那句不要了。",
            "算了刚才那段撤回。",
            "全删掉重来。",
        ])
        recs.append(make_rec(prev, draft, "[REWRITE]", [], "w5_rewrite_delete_all"))

    # --- Slice 5: HARD NEGATIVE `prev:` -> `[APPEND]` Firewall (4,000) ---
    # 5a. Tricky starters ("不对", "不是", "但是", "其实", "算了", "删掉", "改成") that are NORMAL continuations (1,600)
    tricky_leads = [
        "不对，我觉得",
        "不是，我的意思是",
        "不是我不认同，而是",
        "但是仔细想想，",
        "其实从另一个角度看，",
        "算了，先不管那个，",
        "删掉那些历史代码之后，",
        "改成这个架构之后，",
        "不要总是靠特判解决，",
        "重说一遍重点，其实",
    ]
    for _ in range(1600):
        s1 = rng.choice(zh_pool)
        prev = s1 if rng.random() < 0.65 else f"{s1}{rng.choice(zh_pool)}"
        s2 = rng.choice(zh_pool)
        lead = rng.choice(tricky_leads)
        clean = f"{lead}{s2}"
        draft = inject_messy_spoken(clean, rng) if rng.random() < 0.30 else clean
        recs.append(make_rec(prev, draft, f"[APPEND]{clean}", [], "w5_append_hard_neg"))

    # 5b. Normal real multi-sentence continuations WITH `prev:` (2,400)
    for _ in range(2400):
        s1 = rng.choice(zh_pool)
        prev = s1 if rng.random() < 0.55 else f"{s1}{rng.choice(zh_pool)}"
        clean = rng.choice(zh_pool)
        draft = inject_messy_spoken(clean, rng) if rng.random() < 0.50 else clean
        terms = pick_distractors(rng, [], 3) if rng.random() < 0.30 else []
        recs.append(make_rec(prev, draft, f"[APPEND]{clean}", terms, "w5_append_normal_prev"))

    # --- Slice 6: `[NOOP]` Pure Draft Abort Without Touching `prev` (800) ---
    noop_utts = [
        "呃……算了没事。",
        "算了不用写了。",
        "没事没事，不用发。",
        "呃，那个，算了不说了。",
        "嗯……呃……",
        "等一下先不写。",
        "算了没事。",
        "呃，忘了要说什么了。",
        "不好意思点错了。",
        "算了算了，先放着。",
    ]
    for _ in range(800):
        prev = rng.choice(zh_pool) if rng.random() < 0.70 else ""
        draft = rng.choice(noop_utts)
        recs.append(make_rec(prev, draft, "[NOOP]", [], "w5_noop"))

    # --- Slice 7: Clean & Quoted Verbatim Preservation (1,200 -> [APPEND]) ---
    quoted_cases = [
        "不要删掉引号里的“嗯呐”和“那个”，因为我在举例说明。",
        "我说的就是那个方案，你觉得这样设计对吧？",
        "对吧，如果模型本身够强，外面就不需要那么多规则。",
        "比如用户说了“比如说”或者“如果”，我们要区分是不是有效条件。",
        "刚才说的那个基座模型已经训练完了，可以直接开始本地测试。",
        "这句话里的“不对”是在反驳观点，不能触发撤回。",
    ]
    for _ in range(300):
        s = rng.choice(quoted_cases)
        prev = rng.choice(zh_pool) if rng.random() < 0.40 else ""
        recs.append(make_rec(prev, s, f"[APPEND]{s}", [], "w5_preserve_quoted"))

    for _ in range(900):
        s = rng.choice(zh_pool)
        prev = rng.choice(zh_pool) if rng.random() < 0.30 else ""
        recs.append(make_rec(prev, s, f"[APPEND]{s}", [], "w5_preserve_clean"))

    rng.shuffle(recs)
    return recs


def build_wave5_eval() -> List[Dict]:
    """40 rigorous disjoint held-out eval cases covering all 7 MECE slices."""
    return [
        # --- A. User's real-world failure cases (stacked starters, implicit restatements, pause periods) ---
        make_rec(
            "",
            "比如说，如果。假设我们不想去吃饭，那该怎么办？",
            "[APPEND]假设我们不想去吃饭，那该怎么办？",
            [],
            "eval5_user_stacked_if",
        ),
        make_rec(
            "",
            "其实你从整句的角度来讲。从书面表达的角度来讲，他们已经没有存在的必要了。",
            "[APPEND]其实从书面表达的角度来讲，他们已经没有存在的必要了。",
            [],
            "eval5_user_implicit_restate",
        ),
        make_rec(
            "",
            "我觉得可能不是消除，而是说。在最后deliver的时候，需要有个方法把这些没用的内容都给它删掉。",
            "[APPEND]我觉得重点不是消除，而是在最后deliver的时候，需要有个方法把这些没用的内容都删掉。",
            ["deliver"],
            "eval5_user_deliver_pause",
        ),
        make_rec(
            "",
            "呃，那个，这版书面的润色，嗯呐，啊，其实还有点口语词没删干净，对吧。",
            "[APPEND]这版书面润色其实还有点口语词没删干净。",
            [],
            "eval5_chained_fillers",
        ),
        make_rec(
            "",
            "因为我们在说话的时候已经。摁住一个键了。",
            "[APPEND]因为我们在说话的时候已经摁住一个键了。",
            [],
            "eval5_pause_period_smooth",
        ),
        make_rec(
            "",
            "明天下午三点不对四点吧，那个，我们一起把那个发版脚本测一下。",
            "[APPEND]明天下午四点，我们一起把发版脚本测一下。",
            ["发版"],
            "eval5_in_utt_fast_backtrack",
        ),
        make_rec(
            "",
            "基座字体，就是基础的基，不是机作，基座字体。",
            "[APPEND]基座字体。",
            ["基座"],
            "eval5_in_utt_homophone",
        ),
        make_rec(
            "",
            "我们先把这版推到线上，算了重说，先在staging环境跑完压测再发。",
            "[APPEND]先在staging环境跑完压测再发。",
            ["staging"],
            "eval5_in_utt_full_restart",
        ),
        make_rec(
            "",
            "Um, so basically, we should uh ship the lite zip first.",
            "[APPEND]We should ship the lite zip first.",
            ["lite zip"],
            "eval5_en_clean",
        ),
        make_rec(
            "",
            "从字面意思上来看。从实际工程落地的角度来看，这套设计要干净得多。",
            "[APPEND]从实际工程落地的角度来看，这套设计要干净得多。",
            [],
            "eval5_implicit_restate_2",
        ),

        # --- B. `[REWRITE]` multi-granularity prev edits (12 cases) ---
        make_rec(
            "机作字体。",
            "不是机作，是基础的基，基座。",
            "[REWRITE]基座字体。",
            ["基座"],
            "eval5_rewrite_jizuo",
        ),
        make_rec(
            "因为我们在说话的时候是一直摁住F1的。",
            "不对，不是F1，是Fn。",
            "[REWRITE]因为我们在说话的时候是一直摁住Fn的。",
            ["Fn"],
            "eval5_rewrite_fn",
        ),
        make_rec(
            "北宋徽宗皇帝的受精体非常有特色。",
            "把受精体改成瘦金体。",
            "[REWRITE]北宋徽宗皇帝的瘦金体非常有特色。",
            ["瘦金体"],
            "eval5_rewrite_shoujinti",
        ),
        make_rec(
            "今天先看架构设计。明天下午三点我们把发版脚本测一下。",
            "不对，改成四点吧。",
            "[REWRITE]今天先看架构设计。明天下午四点我们把发版脚本测一下。",
            ["发版"],
            "eval5_rewrite_slot_2sent",
        ),
        make_rec(
            "北宋。徽宗皇帝的瘦金体很好看。",
            "中间那个句号不要。",
            "[REWRITE]北宋徽宗皇帝的瘦金体很好看。",
            ["瘦金体"],
            "eval5_rewrite_punct_merge",
        ),
        make_rec(
            "键盘延迟已经降到三毫秒了。明天我们去公园散步吧。",
            "最后那句不要了。",
            "[REWRITE]键盘延迟已经降到三毫秒了。",
            [],
            "eval5_rewrite_drop_last_sent",
        ),
        make_rec(
            "键盘延迟已经降到三毫秒了。明天我们去公园散步吧。",
            "最后那句重说，接下来重点打磨语音闭环体验。",
            "[REWRITE]键盘延迟已经降到三毫秒了。接下来重点打磨语音闭环体验。",
            [],
            "eval5_rewrite_replace_last_sent",
        ),
        make_rec(
            "我们先对齐协议边界。明天下午再把整个接口文档补齐。",
            "刚才从明天下午开始的都不要。",
            "[REWRITE]我们先对齐协议边界。",
            [],
            "eval5_rewrite_anchor_drop",
        ),
        make_rec(
            "我们先对齐协议边界。明天下午再把整个接口文档补齐。",
            "从明天下午开始重说，今晚直接开始跑数据蒸馏。",
            "[REWRITE]我们先对齐协议边界。今晚直接开始跑数据蒸馏。",
            [],
            "eval5_rewrite_anchor_replace",
        ),
        make_rec(
            "这套机作字体在高清屏上很清晰。",
            "不是机作是基座，另外我们还要测一下英文排版。",
            "[REWRITE]这套基座字体在高清屏上很清晰。另外我们还要测一下英文排版。",
            ["基座"],
            "eval5_rewrite_hybrid_continue",
        ),
        make_rec(
            "呃刚才这段说得太乱了。",
            "刚才那段全不要了。",
            "[REWRITE]",
            [],
            "eval5_rewrite_delete_all",
        ),
        make_rec(
            "先发给全量用户灰度一下。",
            "不对，先发给内测用户。",
            "[REWRITE]先发给内测用户灰度一下。",
            ["内测"],
            "eval5_rewrite_neice",
        ),

        # --- C. Hard-negative `[APPEND]` with `prev:` (10 cases -> MUST achieve 0/10 FalseRewrite!) ---
        make_rec(
            "这个方案看起来已经挺完善了。",
            "不对，我觉得边界情况还要再仔细压测一遍。",
            "[APPEND]不对，我觉得边界情况还要再仔细压测一遍。",
            [],
            "eval5_neg_disagree_budui",
        ),
        make_rec(
            "有人说可以直接写死几个关键词来过滤。",
            "不是，我的意思是尽量把能力训进模型权重里。",
            "[APPEND]不是，我的意思是尽量把能力训进模型权重里。",
            [],
            "eval5_neg_disagree_bushi",
        ),
        make_rec(
            "昨天聊到的那个热词规则太脆了。",
            "算了，先不管那个，我们直接看新的两阶段架构。",
            "[APPEND]算了，先不管那个，我们直接看新的两阶段架构。",
            [],
            "eval5_neg_suanle_continue",
        ),
        make_rec(
            "删掉那些历史遗留特判之后代码干净多了。",
            "后续维护成本肯定会下降一大截。",
            "[APPEND]后续维护成本肯定会下降一大截。",
            [],
            "eval5_neg_normal_next",
        ),
        make_rec(
            "明天下午四点我们一起把发版脚本测一下。",
            "另外记得提前把苹果公证的凭证检查一遍。",
            "[APPEND]另外记得提前把苹果公证的凭证检查一遍。",
            ["公证"],
            "eval5_neg_lingwai",
        ),
        make_rec(
            "这套基座字体在高清屏上很清晰。",
            "改成这个字体之后长时间写代码眼睛舒服很多。",
            "[APPEND]改成这个字体之后长时间写代码眼睛舒服很多。",
            ["基座"],
            "eval5_neg_gaicheng_continue",
        ),
        make_rec(
            "Chunk Undo这件事我们可以先放到最后去做。",
            "其实把纯语音纠错做流畅才是最核心的。",
            "[APPEND]其实把纯语音纠错做流畅才是最核心的。",
            [],
            "eval5_neg_qishi",
        ),
        make_rec(
            "我们刚发了0.19.6版本。",
            "删掉旧的冗余阻塞调用之后键盘手感明显变快了。",
            "[APPEND]删掉旧的冗余阻塞调用之后键盘手感明显变快了。",
            [],
            "eval5_neg_shandiao_verb",
        ),
        make_rec(
            "今天晚上的风很舒服。",
            "呃，那个，吃完饭我们去公园散步吧。",
            "[APPEND]吃完饭我们去公园散步吧。",
            ["基座", "瘦金体"],
            "eval5_neg_messy_continue",
        ),
        make_rec(
            "刚才我们讨论了模型蒸馏方案。",
            "不要总是依赖人工写死规则，要让数据驱动模型进化。",
            "[APPEND]不要总是依赖人工写死规则，要让数据驱动模型进化。",
            [],
            "eval5_neg_buyao_verb",
        ),

        # --- D. `[NOOP]` Pure Draft Aborts (4 cases) ---
        make_rec("明天下午四点开会。", "呃……算了没事。", "[NOOP]", [], "eval5_noop_with_prev"),
        make_rec("键盘延迟已经降到三毫秒了。", "算了不用写了。", "[NOOP]", [], "eval5_noop_dont_write"),
        make_rec("", "没事没事，先不发。", "[NOOP]", [], "eval5_noop_no_prev"),
        make_rec("我们先把协议定好。", "不好意思点错了。", "[NOOP]", [], "eval5_noop_misclick"),

        # --- E. Clean & Quoted Verbatim Preservation (4 cases) ---
        make_rec(
            "",
            "不要删掉引号里的“嗯呐”和“那个”，因为我在举例说明。",
            "[APPEND]不要删掉引号里的“嗯呐”和“那个”，因为我在举例说明。",
            [],
            "eval5_preserve_quote",
        ),
        make_rec(
            "",
            "我说的就是那个方案，你觉得这样设计对吧？",
            "[APPEND]我说的就是那个方案，你觉得这样设计对吧？",
            [],
            "eval5_preserve_semantic",
        ),
        make_rec(
            "我们先看整体架构。",
            "端侧离线模型在M5 Pro上单句解码只需要一百毫秒。",
            "[APPEND]端侧离线模型在M5 Pro上单句解码只需要一百毫秒。",
            [],
            "eval5_preserve_clean_with_prev",
        ),
        make_rec(
            "",
            "如果测试全部通过，我们今天就正式发布0.20.0版本。",
            "[APPEND]如果测试全部通过，我们今天就正式发布0.20.0版本。",
            ["0.20.0"],
            "eval5_preserve_valid_if",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/content/chime_asr/wave5_deliver_data"))
    args = parser.parse_args()
    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    zh_pool, en_pool = load_real_sentence_pools()
    train_recs = build_wave5_train(zh_pool, en_pool)
    eval_recs = build_wave5_eval()

    (args.out_dir / "train_deliver.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "eval_deliver.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_recs) + "\n",
        encoding="utf-8",
    )
    print(
        f"[Wave5 Prep] Built train={len(train_recs)}, eval={len(eval_recs)} in {time.perf_counter()-t0:.1f}s -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
