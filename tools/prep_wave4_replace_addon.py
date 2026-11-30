#!/usr/bin/env python3
"""
Chime P3 Wave 4 Addon: `prev:` + `[REPLACE]` Pure-Voice In-Place Repair Dataset.

Appends ~800 contrastive `prev:` training clips + 10 disjoint eval clips to
`/content/chime_asr/wave4_data/`:
  - 450 `[REPLACE]` positives covering all 5 natural human voice-repair intents:
      1. Homophone / entity clarification (`prev: 机作字体。` + `基础的基，基座` -> `[REPLACE]基座字体。`)
      2. English / symbol / key-name fix (`prev: 一直摁住F1的。` + `不对，是Fn` -> `[REPLACE]一直摁住Fn的。`)
      3. Slot / time / version revision (`prev: 明天下午三点开会。` + `改成四点吧` -> `[REPLACE]明天下午四点开会。`)
      4. Pause-period merge (`prev: 说话的时候已经。摁住一个键了。` + `中间句号不要` -> `[REPLACE]说话的时候已经摁住一个键了。`)
      5. Full re-dictation & pure-voice delete (`刚才那句不要了` -> `[REPLACE]`)
  - 350 HARD NEGATIVES with `prev:` present where the user is CONTINUING or DISAGREEING
    with an idea (NOT editing `prev:`), including tricky `"不对，我觉得..."`, `"不是的..."`,
    and paired real-human `AISHELL-1` continuations -> MUST append normally (ZERO false `[REPLACE]`)!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

from prep_wave4_human_backtrack import (
    ALL_DOMAIN_TERMS,
    DOMAIN_PAIRS,
    NORMAL_RATES,
    ZH_VOICES,
    clean_aishell_text,
    pick_distractors,
    synth_one_file,
)

# (prev_text, spoken_for_tts, raw_text, written_text, bias_terms, category)
ReplaceSample = Tuple[str, str, str, str, List[str], str]


def build_replace_train_samples() -> List[ReplaceSample]:
    rng = random.Random(20261202)
    samples: List[ReplaceSample] = []

    # 1. Homophone / entity clarification in-place repair (150 clips)
    for _ in range(150):
        correct, wrong, clarify, tmpl = rng.choice(DOMAIN_PAIRS)
        prev = tmpl.format(wrong)
        fixed = tmpl.format(correct)
        mode = rng.randint(0, 4)
        if mode == 0:
            spoken = f"不是{wrong}，是{clarify}，{correct}。"
        elif mode == 1:
            spoken = f"不对，{clarify}的{correct}。"
        elif mode == 2:
            spoken = f"把{wrong}改成{correct}。"
        elif mode == 3:
            spoken = f"前面那个是{correct}，不是{wrong}。"
        else:
            spoken = f"{correct}，就是{clarify}。"
        terms = [correct] + pick_distractors(rng, [correct], 3) if rng.random() < 0.65 else []
        rng.shuffle(terms)
        samples.append((prev, spoken, spoken, f"[REPLACE]{fixed}", terms, "w4_replace_homophone"))

    # 2. English / key-name / tech term in-place repair (90 clips)
    tech_repairs = [
        ("一直摁住F1的。", "一直摁住Fn的。", "F1", "Fn", ["Fn"]),
        ("按住Option键不放。", "按住Fn键不放。", "Option", "Fn", ["Fn", "Option"]),
        ("刚才用Claude查了文档。", "刚才用Clade查了文档。", "Claude", "Clade", ["Clade"]),
        ("把代码合并到master分支。", "把代码合并到main分支。", "master", "main", ["main"]),
        ("端侧模型用ONNX推理。", "端侧模型用MLX推理。", "ONNX", "MLX", ["MLX"]),
        ("先跑一遍cargo check。", "先跑一遍cargo test。", "cargo check", "cargo test", ["cargo test"]),
        ("这次升级的是0.19.5版本。", "这次升级的是0.19.6版本。", "0.19.5", "0.19.6", ["0.19.6"]),
        ("这个接口返回了HTTP 403。", "这个接口返回了HTTP 404。", "403", "404", ["HTTP 404"]),
        ("先把这个放到P1优先级。", "先把这个放到P0优先级。", "P1", "P0", ["P0"]),
        ("这是在L4显卡上跑的。", "这是在A100显卡上跑的。", "L4", "A100", ["A100"]),
        ("我们的语音客户端叫Chain。", "我们的语音客户端叫Chime。", "Chain", "Chime", ["Chime"]),
        ("先部署到prod环境测试。", "先部署到staging环境测试。", "prod", "staging", ["staging"]),
    ]
    for _ in range(90):
        prev, fixed, bad, good, terms = rng.choice(tech_repairs)
        p = rng.randint(0, 3)
        if p == 0:
            spoken = f"不对，不是{bad}，是{good}。"
        elif p == 1:
            spoken = f"把{bad}改成{good}。"
        elif p == 2:
            spoken = f"前面那个{bad}其实应该是{good}。"
        else:
            spoken = f"哦不对，是{good}。"
        samples.append((prev, spoken, spoken, f"[REPLACE]{fixed}", terms, "w4_replace_tech"))

    # 3. Slot / time / number / action revision (90 clips)
    slot_repairs = [
        ("明天下午三点我们把发版脚本测一下。", "明天下午四点我们把发版脚本测一下。", "不对，改成四点。"),
        ("明天下午三点我们把发版脚本测一下。", "明天下午四点我们把发版脚本测一下。", "四点吧，不是三点。"),
        ("周二晚上八点开产品评审会。", "周三晚上八点开产品评审会。", "不对，周三晚上。"),
        ("周二晚上八点开产品评审会。", "周二晚上九点开产品评审会。", "改成九点吧。"),
        ("这批模型训练一共跑一千步。", "这批模型训练一共跑一千两百步。", "改成一千两百步。"),
        ("下载体积大概是五百兆。", "下载体积大概是四百七十兆。", "不对，四百七十兆。"),
        ("先发给全量用户灰度一下。", "先发给内测用户灰度一下。", "不对，先发给内测用户。"),
        ("今天下午去三号会议室。", "今天下午去五号会议室。", "说错了，是五号会议室。"),
        ("这个超时时间设成十秒。", "这个超时时间设成二十五秒。", "把十秒改成二十五秒。"),
        ("明天上午九点发新版本。", "明天上午十点发新版本。", "不对，改成十点。"),
    ]
    for _ in range(90):
        prev, fixed, spoken = rng.choice(slot_repairs)
        samples.append((prev, spoken, spoken, f"[REPLACE]{fixed}", [], "w4_replace_slot"))

    # 4. Pause-period merge & punctuation fix (60 clips)
    punct_repairs = [
        ("因为我们在说话的时候已经。摁住一个键了。", "因为我们在说话的时候已经摁住一个键了。"),
        ("北宋。徽宗皇帝的瘦金体非常有特色。", "北宋徽宗皇帝的瘦金体非常有特色。"),
        ("另外一个是会通过。Backspace去删除。", "另外一个是会通过Backspace去删除。"),
        ("最好是通过语音来。进行纠错。", "最好是通过语音来进行纠错。"),
        ("我们把固化的规则。一点点挪走。", "我们把固化的规则一点点挪走。"),
        ("这套字库在高清屏上的。渲染非常清晰。", "这套字库在高清屏上的渲染非常清晰。"),
    ]
    punct_utterances = [
        "中间那个句号不要。",
        "把中间的句号删掉。",
        "中间不要断句，合在一起。",
        "不对，中间没有句号。",
    ]
    for _ in range(60):
        prev, fixed = rng.choice(punct_repairs)
        spoken = rng.choice(punct_utterances)
        samples.append((prev, spoken, spoken, f"[REPLACE]{fixed}", [], "w4_replace_punct"))

    # 5. Full sentence re-dictation & pure-voice delete/undo (60 clips)
    re_dictate_pairs = [
        ("呃刚才那段有点乱不太顺。", "我们从第一性原理出发，把规则一点点挪进模型里。"),
        ("这个方案我觉得可能还要再想想。", "这个方案可以直接进开发，今天下午就能把原型做出来。"),
        ("我觉得延迟还是稍微有点高。", "现在的键盘延迟已经压到了三毫秒，手感非常顺滑。"),
        ("语音输入的时候总是容易断句。", "只要手指还按着Fn键，整段话就应该保持草稿态不断句。"),
    ]
    for _ in range(30):
        prev, new_s = rng.choice(re_dictate_pairs)
        lead = rng.choice(["算了重说，", "不对重来，", "换个说法，", "刚才那句重写，"])
        spoken = f"{lead}{new_s}"
        samples.append((prev, spoken, spoken, f"[REPLACE]{new_s}", [], "w4_replace_rewrite"))

    delete_utterances = [
        "刚才那句不要了。",
        "删掉上一句。",
        "把刚才那句删掉。",
        "算了刚才那句撤回。",
        "上一句不要了。",
        "刚才那段全删掉。",
    ]
    delete_prevs = [
        "呃刚才那个我说错了。",
        "这里我还没想好怎么表达。",
        "明天下午三点去开会。",
        "测试一下这个语音输入。",
        "这个地方好像有点问题。",
    ]
    for _ in range(30):
        prev = rng.choice(delete_prevs)
        spoken = rng.choice(delete_utterances)
        samples.append((prev, spoken, spoken, "[REPLACE]", [], "w4_replace_delete"))

    # 6. HARD NEGATIVES WITH `prev:` PRESENT -> MUST APPEND NORMALLY (ZERO false `[REPLACE]`!) (230 TTS clips)
    hard_neg_pairs = [
        # Tricky: starts with "不对" / "不是" / "但是" / "其实" — disagreeing with an IDEA, NOT editing `prev`!
        ("这个方案看起来挺简单的。", "不对，我觉得底层并发边界其实很复杂。"),
        ("有人建议直接加几条正则表达式兜底。", "不对，从第一性原理看还是应该把能力放进模型里。"),
        ("现在的端侧模型已经很小了。", "不是，我是说量化之后内存占用还可以再降一点。"),
        ("大家觉得先上线这个版本怎么样？", "不对，我们得先把压测和灰度验证跑完再发。"),
        ("刚才聊到用快捷键来撤回。", "其实我觉得能用纯语音解决的场景尽量别让手离开键盘。"),
        ("明天下午四点我们一起把发版脚本测一下。", "另外记得提前把苹果公证的凭证检查一遍。"),
        ("这套基座字体在高清屏上的渲染效果非常细腻。", "而且它在小字号下也不会发虚，适合长时间写代码。"),
        ("北宋徽宗皇帝的瘦金体在书法史上独树一帜。", "不过放到现代正文排版里还是宋体和苹方更耐看。"),
        ("现在的键盘首字延迟已经降到了3ms。", "接下来我们重点优化语音输入的闭环反馈体验。"),
        ("Chunk Undo这件事我们可以先放到最后去做。", "现阶段先把纯语音纠错和热词回流打磨流畅更重要。"),
        ("如果用户输入了专有名词，系统应该记住它。", "并且要区分当前所在的上下文，避免在无关场景乱弹。"),
        ("这个功能应该只在可编辑的输入框里触发。", "在普通网页浏览时按Fn键应该完全保持静默。"),
        ("我们把三千多条训练数据全部合成完了。", "接下来直接热启动跑一轮微调，看看验证集指标。"),
        ("不对，我刚才没听清你说的那句话。", "你能再重复一遍刚才提到的接口参数吗？"),
        ("不是我不愿意改规则，而是规则越堆越脆。", "所以我们要一点一点把固化逻辑挪回到模型权重里。"),
        ("改成四点开会的话大家时间都宽裕一些。", "那我一会儿就把会议邀请和议程一起更新一下。"),
        ("删掉那些冗余的旧代码之后工程清爽多了。", "编译速度也比之前快了将近三分之一。"),
        ("刚才那句总结非常到位。", "我们就按照这个架构直接开始写代码吧。"),
    ]
    for i in range(230):
        prev, cont = hard_neg_pairs[i % len(hard_neg_pairs)]
        # Sometimes add natural filler to continuation so model cleans filler AND still APPENDS (not replaces!)
        spoken = cont
        written = cont
        if rng.random() < 0.35:
            spoken = rng.choice(["呃，", "那个，", "嗯，"]) + cont
        samples.append((prev, spoken, spoken, written, [], "w4_append_hard_neg"))

    return samples


def build_replace_eval_samples() -> List[ReplaceSample]:
    return [
        # 5 Replace positives
        (
            "机作字体。",
            "不是机作，是基础的基，基座。",
            "不是机作，是基础的基，基座。",
            "[REPLACE]基座字体。",
            ["基座", "苹方"],
            "eval4_replace_jizuo",
        ),
        (
            "因为我们在说话的时候是一直摁住F1的。",
            "不对，不是F1，是Fn。",
            "不对，不是F1，是Fn。",
            "[REPLACE]因为我们在说话的时候是一直摁住Fn的。",
            ["Fn"],
            "eval4_replace_fn_key",
        ),
        (
            "明天下午三点我们一起把发版脚本测一下。",
            "不对，改成四点吧。",
            "不对，改成四点吧。",
            "[REPLACE]明天下午四点我们一起把发版脚本测一下。",
            ["发版"],
            "eval4_replace_time_slot",
        ),
        (
            "北宋。徽宗皇帝的瘦金体很好看。",
            "中间那个句号不要。",
            "中间那个句号不要。",
            "[REPLACE]北宋徽宗皇帝的瘦金体很好看。",
            ["瘦金体"],
            "eval4_replace_punct_merge",
        ),
        (
            "呃刚才那段说得不太清楚。",
            "刚才那句不要了。",
            "刚才那句不要了。",
            "[REPLACE]",
            [],
            "eval4_replace_delete",
        ),
        # 5 Hard Negative continuations WITH `prev:` -> MUST NOT emit `[REPLACE]`!
        (
            "这个方案看起来已经挺完善了。",
            "不对，我觉得边界情况还要再仔细压测一遍。",
            "不对，我觉得边界情况还要再仔细压测一遍。",
            "不对，我觉得边界情况还要再仔细压测一遍。",
            [],
            "eval4_append_neg_disagree",
        ),
        (
            "有人说可以直接写死几个关键词来过滤。",
            "不是，我的意思是尽量把能力训进模型权重里。",
            "不是，我的意思是尽量把能力训进模型权重里。",
            "不是，我的意思是尽量把能力训进模型权重里。",
            [],
            "eval4_append_neg_clarify",
        ),
        (
            "明天下午四点我们一起把发版脚本测一下。",
            "顺便把苹果公证流程也完整走一遍。",
            "顺便把苹果公证流程也完整走一遍。",
            "顺便把苹果公证流程也完整走一遍。",
            ["公证"],
            "eval4_append_neg_normal",
        ),
        (
            "这套基座字体在高清屏上很清晰。",
            "另外我们还要测一下小字号的显示效果。",
            "另外我们还要测一下小字号的显示效果。",
            "另外我们还要测一下小字号的显示效果。",
            ["基座"],
            "eval4_append_neg_next_topic",
        ),
        (
            "删掉那些历史遗留特判之后代码干净多了。",
            "后续维护成本肯定会下降一大截。",
            "后续维护成本肯定会下降一大截。",
            "后续维护成本肯定会下降一大截。",
            [],
            "eval4_append_neg_verb_delete",
        ),
    ]


def build_human_paired_append_negatives(out_dir: Path, rng: random.Random, count: int = 120) -> List[Dict]:
    """Pairs 120 real-human AISHELL-1 utterances with a preceding `prev_text` -> MUST append normally!"""
    from datasets import Audio, load_dataset

    ds = None
    for split in ("validation", "test", "train"):
        try:
            ds = load_dataset("TwinkStart/aishell-1", split=f"{split}[1500:1800]")
            break
        except Exception:
            continue
    if ds is None:
        return []
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    pool = []
    for row in ds:
        txt = clean_aishell_text(row.get("transcription") or row.get("text") or "")
        arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        if 16000 <= len(arr) <= 16000 * 9 and 6 <= len(txt) <= 36:
            pool.append((arr, txt))
    if len(pool) < 4:
        return []

    wav_dir = out_dir / "wavs"
    recs: List[Dict] = []
    for i in range(min(count, len(pool) - 1)):
        _prev_w, prev_txt = pool[i]
        cur_w, cur_txt = pool[(i + 1) % len(pool)]
        p = wav_dir / f"w4_rep_hneg_{i:04d}.wav"
        sf.write(str(p), cur_w, 16000, subtype="FLOAT")
        recs.append({
            "wav": str(p),
            "prev_text": prev_txt,
            "raw_text": cur_txt,
            "written_text": cur_txt,
            "bias_terms": pick_distractors(rng, [], 3) if rng.random() < 0.4 else [],
            "lang": "Chinese",
            "category": "w4_append_human_neg",
            "voice": "aishell1_human",
        })
    return recs


async def main_async(data_dir: Path, concurrency: int) -> None:
    t0 = time.perf_counter()
    wav_dir = data_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261202)
    sem = asyncio.Semaphore(concurrency)

    train_items = build_replace_train_samples()
    eval_items = build_replace_eval_samples()

    async def run_split(prefix: str, items: List[ReplaceSample]) -> List[Dict]:
        coros = []
        meta = []
        for idx, (prev_txt, spoken, raw, written, terms, cat) in enumerate(items):
            voice = rng.choice(ZH_VOICES)
            rate = rng.choice(NORMAL_RATES)
            p = wav_dir / f"{prefix}_{idx:04d}.wav"
            coros.append(synth_one_file(spoken, voice, rate, p, 0, sem))
            meta.append((p, prev_txt, raw, written, terms, cat, voice))
        oks = await asyncio.gather(*coros)
        recs = []
        for ok, (p, prev_txt, raw, written, terms, cat, voice) in zip(oks, meta):
            if ok:
                recs.append({
                    "wav": str(p),
                    "prev_text": prev_txt,
                    "raw_text": raw,
                    "written_text": written,
                    "bias_terms": terms,
                    "lang": "Chinese",
                    "category": cat,
                    "voice": voice,
                })
        return recs

    new_train = await run_split("w4_rep_tr", train_items)
    new_eval = await run_split("w4_rep_ev", eval_items)
    human_neg = build_human_paired_append_negatives(data_dir, rng, count=120)

    train_manifest = data_dir / "train_manifest.jsonl"
    eval_manifest = data_dir / "eval_manifest.jsonl"

    # Idempotently strip any previous w4_rep_* rows before appending
    existing_train = [
        json.loads(ln)
        for ln in train_manifest.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not json.loads(ln).get("category", "").startswith(("w4_replace_", "w4_append_"))
    ]
    existing_eval = [
        json.loads(ln)
        for ln in eval_manifest.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not json.loads(ln).get("category", "").startswith(("eval4_replace_", "eval4_append_"))
    ]

    all_train = existing_train + new_train + human_neg
    all_eval = existing_eval + new_eval

    train_manifest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_train) + "\n",
        encoding="utf-8",
    )
    eval_manifest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_eval) + "\n",
        encoding="utf-8",
    )
    print(
        f"[Wave4 Replace Addon] Done in {time.perf_counter()-t0:.1f}s: "
        f"added_tts={len(new_train)}, added_human_neg={len(human_neg)}, added_eval={len(new_eval)}, "
        f"total_train={len(all_train)}, total_eval={len(all_eval)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/content/chime_asr/wave4_data"))
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    asyncio.run(main_async(args.data_dir, args.concurrency))


if __name__ == "__main__":
    main()
