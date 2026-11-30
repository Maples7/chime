#!/usr/bin/env python3
"""
Wave 9 Surgical Context-Aware ITN Booster (Zero-Hallucination, Zero-Eval-Overlap).

Targets the exact 3 numeric ITN boundaries missed by Wave 7/8 while preserving
100% of spoken wording (no `把->将` over-formalization) and contrastively anchoring
Chinese idioms & vague quantifiers (`一两秒`, `两三天`, `十几个`, `三心二意`):
  1. Bare spoken decimals & semver / model sizes (`零点一八 -> 0.18`, `一点七B -> 1.7B`, `v零点二一点零 -> v0.21.0`)
  2. Bit-width & precision units (`四比特 -> 4-bit`, `八比特 -> 8-bit`, `十六比特 -> 16-bit`, `FP十六 -> FP16`, `INT四 -> INT4`)
  3. Exact counts with duration/layer/step/metric units (`十二秒 -> 12秒`, `十五分钟 -> 15分钟`, `二十四层 -> 24层`, `八百步 -> 800步`, `百分之九十五点三 -> 95.3%`, `两百四十毫秒 -> 240 ms`, `五百一十二兆 -> 512 MB`)
  4. Contrastive same-sentence & standalone Chinese-number preservation (idioms, vague counts, ordinals)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

DIGITS_ZH = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]


def int_to_zh(n: int, rng: random.Random) -> str:
    if n < 0:
        return "负" + int_to_zh(-n, rng)
    if n < 10:
        if n == 2 and rng.random() < 0.35:
            return "两"
        return DIGITS_ZH[n]
    if n < 20:
        rem = n % 10
        return "十" if rem == 0 else f"十{DIGITS_ZH[rem]}"
    if n < 100:
        t, u = divmod(n, 10)
        return f"{DIGITS_ZH[t]}十" + ("" if u == 0 else DIGITS_ZH[u])
    if n < 1000:
        h, rem = divmod(n, 100)
        h_s = ("两" if h == 2 and rng.random() < 0.7 else DIGITS_ZH[h]) + "百"
        if rem == 0:
            return h_s
        if rem < 10:
            return f"{h_s}零{DIGITS_ZH[rem]}"
        t, u = divmod(rem, 10)
        if u == 0 and rng.random() < 0.35:
            return f"{h_s}{DIGITS_ZH[t]}"
        return f"{h_s}{DIGITS_ZH[t]}十" + ("" if u == 0 else DIGITS_ZH[u])
    th, rem = divmod(n, 1000)
    th_s = ("两" if th == 2 and rng.random() < 0.7 else DIGITS_ZH[th]) + "千"
    if rem == 0:
        return th_s
    if rem < 10:
        return f"{th_s}零{DIGITS_ZH[rem]}"
    if rem < 100:
        t, u = divmod(rem, 10)
        return f"{th_s}零{DIGITS_ZH[t]}十" + ("" if u == 0 else DIGITS_ZH[u])
    h, rem2 = divmod(rem, 100)
    if rem2 == 0 and rng.random() < 0.5:
        return f"{th_s}{DIGITS_ZH[h]}"
    return th_s + int_to_zh(rem, rng)


def dec_to_zh(s: str, rng: random.Random) -> str:
    parts = s.split(".")
    head = int_to_zh(int(parts[0]), rng)
    out = [head]
    for p in parts[1:]:
        out.append("".join(DIGITS_ZH[int(ch)] for ch in p))
    return "点".join(out)


LEAD_FILLERS = ["", "", "呃，", "嗯，", "那个，", "就是，", "哎，", "然后，"]
MID_FILLERS = ["", "", "", "，呃，", "，嗯，", "，那个，", "，就是"]

MODEL_NAMES = ["Qwen3", "Chime", "MLX", "Llama", "Whisper", "DeepSeek", "Gemma", "Codex", "Metal", "LoRA"]
TECH_HW = [
    ("M三", "M3"), ("M三 Pro", "M3 Pro"), ("M三 Max", "M3 Max"),
    ("M四", "M4"), ("M四 Pro", "M4 Pro"), ("M五", "M5"), ("M五 Pro", "M5 Pro"),
    ("A八百", "A800"), ("H一百", "H100"), ("H两百", "H200"), ("L四十", "L40"), ("T四", "T4"),
]
IDIOMS = [
    "一心一意", "三心二意", "一清二楚", "三言两语", "一举两得",
    "千方百计", "万无一失", "七上八下", "九牛一毛", "十全十美",
    "一模一样", "一如既往", "独一无二", "五花八门", "百发百中",
]
VAGUE_COUNTS = [
    "一两秒", "两三秒", "一两分钟", "三五分钟", "两三天", "三五天",
    "一两个", "两三个", "三四个", "七八个", "十几个", "几十个",
    "一两百", "两三轮", "一两次", "三五次",
]
PREV_CONTEXTS = [
    "", "", "",
    "今天下午我们主要复盘一下端侧语音和量化精度。",
    "刚才把新模型跑了一遍离线评测，结果已经出来了。",
    "接下来安排一下发布节奏和性能回归测试。",
    "我整理了一下目前已知的边界问题。",
]


def make_version_decimal(rng: random.Random) -> Tuple[str, str, List[str]]:
    ver = f"{rng.choice([0, 0, 0, 1, 2])}.{rng.randint(1, 29):02d}" if rng.random() < 0.65 else f"{rng.randint(0, 3)}.{rng.randint(1, 9)}"
    ver_zh = dec_to_zh(ver, rng)
    sv = f"{rng.choice([0, 0, 1, 2])}.{rng.randint(1, 25)}.{rng.randint(0, 9)}"
    sv_zh = dec_to_zh(sv, rng)
    wave_n = rng.randint(2, 12)
    wave_zh = int_to_zh(wave_n, rng)
    m = rng.choice(MODEL_NAMES)
    lead = rng.choice(LEAD_FILLERS)
    mid = rng.choice(MID_FILLERS)
    tpl = rng.randrange(5)
    if tpl == 0:
        adj = rng.choice(["非常稳定", "跑得很顺畅", "延迟低了很多", "识别很准确", "体验提升很大"])
        d = f"{lead}Wave {wave_zh}刚测完{mid}，我觉得{ver_zh}这一版{adj}。"
        t = f"Wave {wave_n}刚测完，我觉得{ver}这一版{adj}。"
        return d, t, ["Wave"]
    if tpl == 1:
        act = rng.choice(["然后验证一下热更新", "再跑一遍端侧测试", "随后同步到发布页", "并确认安装流程"])
        d = f"{lead}咱们把{m}升到v{sv_zh}{mid}，{act}。"
        t = f"咱们把{m}升到v{sv}，{act}。"
        return d, t, [m]
    if tpl == 2:
        d = f"{lead}当前{ver_zh}版本在端侧表现很顺滑{mid}，没有出现异常回退。"
        t = f"当前{ver}版本在端侧表现很顺滑，没有出现异常回退。"
        return d, t, []
    if tpl == 3:
        mins = rng.choice([3, 5, 8, 10, 12, 15, 20, 25, 30, 45])
        d = f"{lead}我们准备今晚把v{sv_zh}推上去，{int_to_zh(mins, rng)}分钟后跑一遍回归。"
        t = f"我们准备今晚把v{sv}推上去，{mins}分钟后跑一遍回归。"
        return d, t, []
    bsize = rng.choice(["0.5", "0.6", "0.8", "1.5", "1.7", "3", "4", "7", "8", "14", "32"])
    b_zh = dec_to_zh(bsize, rng) if "." in bsize else int_to_zh(int(bsize), rng)
    d = f"{lead}这个{b_zh}B参数量的模型在本地跑起来很快{mid}，显存开销也小。"
    t = f"这个{bsize}B参数量的模型在本地跑起来很快，显存开销也小。"
    return d, t, []


def make_bitwidth_arch(rng: random.Random) -> Tuple[str, str, List[str]]:
    b1 = rng.choice([4, 8, 16, 32])
    b2 = rng.choice([4, 8])
    b1_zh = f"{int_to_zh(b1, rng)}比特" if rng.random() < 0.8 else f"{int_to_zh(b1, rng)}位"
    b2_zh = f"{int_to_zh(b2, rng)}比特"
    layers = rng.choice([6, 8, 12, 14, 16, 18, 20, 24, 28, 32, 36])
    layers_zh = int_to_zh(layers, rng)
    bsize = rng.choice(["0.5", "0.6", "1.2", "1.7", "3", "4", "7", "8", "14"])
    bsize_zh = dec_to_zh(bsize, rng) if "." in bsize else int_to_zh(int(bsize), rng)
    mb = rng.choice([95, 140, 190, 320, 380, 420, 460, 480, 512, 560, 640, 720])
    mb_zh = int_to_zh(mb, rng)
    ms = rng.choice([12, 18, 25, 38, 45, 58, 72, 95, 110, 140, 180, 220])
    ms_zh = int_to_zh(ms, rng)
    pct = f"{rng.randint(1, 98)}.{rng.randint(1, 99):02d}"
    pct_zh = "百分之" + dec_to_zh(pct, rng)
    lead = rng.choice(LEAD_FILLERS)
    mid = rng.choice(MID_FILLERS)
    tpl = rng.randrange(5)
    if tpl == 0:
        part = rng.choice(["网络主干", "语音解码器", "语言主干", "Transformer架构"])
        d = f"{lead}这套{bsize_zh}B的{part}一共{layers_zh}层{mid}，采用{b2_zh}词表配{b1_zh}权重。"
        t = f"这套{bsize}B的{part}一共{layers}层，采用{b2}-bit词表配{b1}-bit权重。"
        return d, t, []
    if tpl == 1:
        metric = rng.choice(["识别错误率", "验证集误差", "测试字错率", "端侧听写误差"])
        d = f"{lead}做完{b1_zh}压缩后包体只有{mb_zh}兆{mid}，启动耗时{ms_zh}毫秒，{metric}压到了{pct_zh}。"
        t = f"做完{b1}-bit压缩后包体只有{mb} MB，启动耗时{ms} ms，{metric}压到了{pct}%。"
        return d, t, []
    if tpl == 2:
        d = f"{lead}音频编码器改成{b2_zh}，解码器保持{b1_zh}{mid}，推理速度完全没掉。"
        t = f"音频编码器改成{b2}-bit，解码器保持{b1}-bit，推理速度完全没掉。"
        return d, t, []
    if tpl == 3:
        g = rng.choice([32, 64, 128])
        d = f"{lead}我们用组大小{int_to_zh(g, rng)}做{b1_zh}仿射量化，{layers_zh}层全压到{mb_zh}兆以内。"
        t = f"我们用组大小{g}做{b1}-bit仿射量化，{layers}层全压到{mb} MB以内。"
        return d, t, []
    d = f"{lead}把FP十六转成INT{int_to_zh(b1, rng)}之后{mid}，吞吐直接翻了一番，只占{mb_zh}兆显存。"
    t = f"把FP16转成INT{b1}之后，吞吐直接翻了一番，只占{mb} MB显存。"
    return d, t, ["FP16", f"INT{b1}"]


def make_duration_speed_hw(rng: random.Random) -> Tuple[str, str, List[str]]:
    hw_zh, hw = rng.choice(TECH_HW)
    step = rng.choice([400, 600, 800, 1000, 1200, 1500, 1600, 2000, 2400, 3000, 3200, 4000])
    step_zh = int_to_zh(step, rng)
    secs = rng.choice([5, 8, 10, 12, 14, 15, 18, 20, 25, 30, 45, 60])
    secs_zh = int_to_zh(secs, rng)
    mins = rng.choice([3, 5, 10, 12, 15, 20, 30, 40, 50])
    mins_zh = int_to_zh(mins, rng)
    sp = f"{rng.randint(1, 5)}.{rng.randint(1, 95):02d}"
    sp_zh = dec_to_zh(sp, rng)
    ms = rng.choice([15, 28, 42, 65, 88, 105, 130, 165, 210, 280])
    ms_zh = int_to_zh(ms, rng)
    lead = rng.choice(LEAD_FILLERS)
    mid = rng.choice(MID_FILLERS)
    tpl = rng.randrange(4)
    if tpl == 0:
        d = f"{lead}在{hw_zh}上跑到Step {step_zh}的时候{mid}，实测延迟大概{ms_zh}毫秒。"
        t = f"在{hw}上跑到Step {step}的时候，实测延迟大概{ms} ms。"
        return d, t, [hw, "Step"]
    if tpl == 1:
        d = f"{lead}投机解码打开之后速度提升了{sp_zh}倍{mid}，{secs_zh}秒以上的长语音也能实时出字。"
        t = f"投机解码打开之后速度提升了{sp}倍，{secs}秒以上的长语音也能实时出字。"
        return d, t, []
    if tpl == 2:
        d = f"{lead}这份脚本跑完大概需要{mins_zh}分钟，超时上限设成{secs_zh}秒就够了。"
        t = f"这份脚本跑完大概需要{mins}分钟，超时上限设成{secs}秒就够了。"
        return d, t, []
    d = f"{lead}刚才测了{secs_zh}秒的音频{mid}，端到端只花了{ms_zh}毫秒，比之前快了{sp_zh}倍。"
    t = f"刚才测了{secs}秒的音频，端到端只花了{ms} ms，比之前快了{sp}倍。"
    return d, t, []


def make_contrastive_zh(rng: random.Random) -> Tuple[str, str, List[str]]:
    idiom = rng.choice(IDIOMS)
    vague = rng.choice(VAGUE_COUNTS)
    lead = rng.choice(LEAD_FILLERS)
    mid = rng.choice(MID_FILLERS)
    tpl = rng.randrange(4)
    if tpl == 0:
        idiom2 = rng.choice([x for x in IDIOMS if x != idiom])
        d = f"{lead}这件事咱们不能{idiom}{mid}，得把逻辑梳理得{idiom2}。"
        t = f"这件事咱们不能{idiom}，得把逻辑梳理得{idiom2}。"
        return d, t, []
    if tpl == 1:
        v2 = rng.choice([x for x in VAGUE_COUNTS if x != vague])
        d = f"{lead}大概等{vague}就能看到结果{mid}，最多花{v2}就把剩下的收尾了。"
        t = f"大概等{vague}就能看到结果，最多花{v2}就把剩下的收尾了。"
        return d, t, []
    if tpl == 2:
        # Mixed same-sentence contrast: keep Chinese idiom/vague AND convert exact Arabic metric!
        b = rng.choice([4, 8])
        layers = rng.choice([12, 16, 24, 28])
        mins = rng.choice([5, 10, 15, 20])
        d = f"{lead}{idiom}讲不完{mid}，但这个{int_to_zh(layers, rng)}层{int_to_zh(b, rng)}比特模型{int_to_zh(mins, rng)}分钟就能解决这{vague}边界问题。"
        t = f"{idiom}讲不完，但这个{layers}层{b}-bit模型{mins}分钟就能解决这{vague}边界问题。"
        return d, t, []
    d = f"{lead}一方面要保证本地隐私，另一方面遇到异常也要第一时间排查，不能半途而废。"
    t = "一方面要保证本地隐私，另一方面遇到异常也要第一时间排查，不能半途而废。"
    return d, t, []


def char_ngrams(text: str, n: int = 8) -> Set[str]:
    clean = text.replace("[APPEND]", "").replace("[REWRITE]", "").replace("[NOOP]", "").strip()
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Wave 9 surgical ITN booster dataset")
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    eval_rows = [
        json.loads(ln)
        for ln in args.eval_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    blocked_ngrams: Set[str] = set()
    for r in eval_rows:
        blocked_ngrams |= char_ngrams(r.get("draft", ""), 8)
        blocked_ngrams |= char_ngrams(r.get("target", ""), 8)

    rng = random.Random(args.seed)
    rows: List[Dict] = []
    seen: Set[str] = set()
    attempts = 0
    while len(rows) < args.count and attempts < args.count * 20:
        attempts += 1
        p = rng.random()
        if p < 0.28:
            draft, body, terms = make_version_decimal(rng)
            cat = "w9_itn_version_decimal"
        elif p < 0.56:
            draft, body, terms = make_bitwidth_arch(rng)
            cat = "w9_itn_bitwidth_arch"
        elif p < 0.78:
            draft, body, terms = make_duration_speed_hw(rng)
            cat = "w9_itn_duration_speed"
        else:
            draft, body, terms = make_contrastive_zh(rng)
            cat = "w9_itn_contrastive_zh"

        key = draft + "||" + body
        if key in seen:
            continue
        if (char_ngrams(draft, 8) & blocked_ngrams) or (char_ngrams(body, 8) & blocked_ngrams):
            continue
        seen.add(key)
        rows.append({
            "id": f"w9_itn_{len(rows):05d}",
            "prev": rng.choice(PREV_CONTEXTS),
            "draft": draft,
            "target": f"[APPEND]{body}",
            "terms": terms,
            "category": cat,
        })

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Generated {len(rows)} zero-eval-overlap Wave 9 ITN rows -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
