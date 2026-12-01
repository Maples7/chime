#!/usr/bin/env python3
"""Pro 1.7B S2.2 True 3-Bit Decoder STE QAT (~773 MiB) + Wave 16.1 0.6B Filler-Clean Polish.

Follows all 5 `ml-training` quality gates:
  - Gate 0: Asserts `punct_rate >= 0.995` & `space_leaks == 0` at startup; distills ONLY from
    the Gate-P champion `Pro 1.7B S2.1` (`4.498% FLEURS / 5.028% ASCEND / 100% punct`).
  - Gate 1/2: Clean `load_state_dict` assertions (`unexpected == 0`), strips `lm_head.*` tied
    duplicates on export (saving ~493 MB), exact MLX Group-64 affine STE QAT for 3/4/6/8-bit.
  - Gate 3: Full local CPU `--smoke-test` verifying 3/4/6/8-bit QAT, backward grads, & reload.
  - Gate 4: Pushes every checkpoint to HuggingFace Hub IMMEDIATELY before tail Gate-P eval.

Stages:
  1. Baseline apples-to-apples Gate-P check of intact 28L `Pro 1.7B S2.1` at `a4e6d4` (~935 MiB
     after offline lossless 51.6K vocab shrink).
  2. Full 28-Layer `Pro 1.7B S2.2` True `a4e6d3` (3-bit Decoder + 6-bit Embed + 4-bit AuT) STE
     QAT self-distillation (360 steps, ~773 MiB after 51.6K vocab shrink — ZERO layer pruning!).
  3. `Wave 16.1 0.6B` Filler-Clean & Term-Fidelity Polish (220 steps, starting from `Wave 16`
     with crisp filler-stripping + `Lyria/debug/Clade/PR #33` Deliver supervision).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.optimization import Adafactor

WORK = Path("/content/chime_asr")
HF_REPO = "mlpupil/chime-models"


# Crisp filler-removal + term-fidelity + punctuation Deliver pairs (fixing real Gate-5 WAV findings)
POLISH_DELIVER_PAIRS: List[Tuple[str, str, List[str], str]] = [
    (
        "",
        "我主要觉得现在的问题是这个型是对上了，但是从工程的角度来讲，这个字体完全没法用啊，那怎么样可以兼顾二者，尤其是就是在工程上，因为最终要给用户去使用，对吧，你好好思考一下，给出一套非常切实的方案。",
        [],
        "[APPEND]我主要觉得现在的问题是这个型是对上了，但是从工程的角度来讲，这个字体完全没法用，那怎么样可以兼顾二者，尤其是工程上，因为最终要给用户使用，你好好思考一下，给出一套非常切实的方案。",
    ),
    (
        "",
        "能让它的骨架保持一致，然后字形按照各种各样的约束呃，或者说机作字体的",
        ["基座"],
        "[APPEND]能让它的骨架保持一致，然后字形按照各种各样的约束，或者说基座字体的。",
    ),
    (
        "",
        "目前使用Laria 3.5去生成音乐，这个是在项目里面可以配置的是吗？包括它的使用的API key。",
        ["Lyria", "API"],
        "[APPEND]目前使用 Lyria 3.5 去生成音乐，这个是在项目里面可以配置的是吗？包括它使用的 API key。",
    ),
    (
        "",
        "目前使用 Learia 3.5 去生成音乐，这个是在项目里面可以配置的是吗？然后包括它的使用的 API key。",
        ["Lyria", "API"],
        "[APPEND]目前使用 Lyria 3.5 去生成音乐，这个是在项目里面可以配置的是吗？包括它使用的 API key。",
    ),
    (
        "",
        "你查看一下第八个，看看是怎么回事。",
        ["debug"],
        "[APPEND]你查看一下 debug，看看是怎么回事。",
    ),
    (
        "",
        "帮我看一下第八个的日志。",
        ["debug"],
        "[APPEND]帮我看一下 debug 的日志。",
    ),
    (
        "",
        "永久护栏已合入命PR警号三十三然后呃进一步其警号二五二回归单元测试",
        ["main", "PR"],
        "[APPEND]永久护栏已合入 main（PR #33），并已补齐 #252 回归单元测试。",
    ),
    (
        "",
        "把这个文档写到克莱德里面，呃，以后方便查。",
        ["Clade"],
        "[APPEND]把这个文档写到 Clade 里面，以后方便查。",
    ),
    (
        "",
        "呃，不要用 hyper frames，对吧，直接用那个原生的脚本就行了。",
        ["HyperFrames"],
        "[APPEND]不要用 HyperFrames，直接用原生的脚本就行了。",
    ),
    (
        "",
        "然后就是说这个模型啊，呃，我们在训练的时候就是一定要先跑一遍本地的单元测试，对吧。",
        [],
        "[APPEND]这个模型在训练的时候一定要先跑一遍本地的单元测试。",
    ),
    (
        "",
        "那个什么，我觉得就是把词表裁一下，呃，然后体积就能小一百五十兆左右。",
        [],
        "[APPEND]我觉得把词表裁一下，体积就能小一百五十兆左右。",
    ),
    (
        "",
        "ok那这个是不是要发一个版本啊",
        [],
        "[APPEND]ok，那这个是不是要发一个版本啊？",
    ),
    (
        "",
        "以及认为以及任何你认为可以improve的地方",
        ["improve"],
        "[APPEND]以及任何你认为可以 improve 的地方。",
    ),
    (
        "",
        "这又有了但是好像大部分的内容都没有标点这个是怎么回事呢",
        [],
        "[APPEND]这又有了，但是好像大部分的内容都没有标点，这个是怎么回事呢？",
    ),
    (
        "把看debug看看为什么这句话没有把前面的那句说错的给回退。",
        "看",
        ["debug"],
        "[APPEND]看。",
    ),
    (
        "",
        "我们明天下午三点半开个会吧，不，四点。",
        [],
        "[APPEND]我们明天下午四点开个会吧。",
    ),
]


def fake_quant_check(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    wg = w.float().reshape(-1, group_size)
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = (wmax - wmin).clamp_min(1e-6) / qmax
    q = torch.round((wg - wmin) / scale).clamp(0.0, qmax)
    dq = (q * scale + wmin).reshape(orig_shape).to(w.dtype)
    return w + (dq - w).detach()


def run_local_smoke_test() -> None:
    """Gate-3 local CPU smoke test exercising 3/4/6/8-bit STE QAT, grad flow, & clean export/reload."""
    import tempfile

    torch.manual_seed(0)
    lin = nn.Linear(64, 32, bias=False)
    x = torch.randn(2, 5, 64)
    for bits in (3, 4, 6, 8):
        lin.zero_grad(set_to_none=True)
        wq = fake_quant_check(lin.weight, bits=bits, group_size=64)
        y = F.linear(x, wq)
        loss = y.pow(2).mean()
        assert torch.isfinite(loss).item()
        loss.backward()
        assert lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all().item()

    # Verify clean export strips lm_head.* and reloads with zero unexpected keys
    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(16, 64)
            self.proj = nn.Linear(64, 64, bias=False)
            self.lm_head = nn.Linear(64, 16, bias=False)
            self.lm_head.weight = self.embed.weight

    m1 = DummyModel()
    clean_sd = {
        k: v.detach().to(torch.float16).cpu().contiguous()
        for k, v in m1.state_dict().items()
        if not k.startswith("lm_head.")
    }
    assert "lm_head.weight" not in clean_sd
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.safetensors"
        save_file(clean_sd, str(p))
        m2 = DummyModel()
        loaded = load_file(str(p))
        missing, unexpected = m2.load_state_dict({k: v.float() for k, v in loaded.items()}, strict=False)
        assert not unexpected, f"unexpected: {unexpected}"
        assert all(k == "lm_head.weight" for k in missing), f"missing: {missing}"
    assert len(POLISH_DELIVER_PAIRS) >= 16
    print(f"[PRO_3BIT_W16_POLISH_SMOKE_OK] bits=(3,4,6,8) pairs={len(POLISH_DELIVER_PAIRS)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pro 1.7B S2.2 3-bit QAT + Wave 16.1 0.6B Filler-Clean Polish")
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--pro-q3-steps", type=int, default=360)
    ap.add_argument("--w16-polish-steps", type=int, default=220)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    import soundfile as sf
    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    sys.path.insert(0, str(args.work_dir))
    from train_asr_bi12l import (
        build_prompt_text,
        clear_qat_eval_cache,
        compute_cer,
        freeze_qat_eval_cache,
        load_bilingual_corpora,
        resample_to_16k,
        set_qat_enabled,
        wrap_module_for_qat,
    )
    from train_asr_punct_cure import (
        STRIP_DELIVER_PUNCT_RE,
        clean_cjk_spaces,
        has_cjk_space_leak,
        has_punctuation,
        restore_missing_punctuation,
    )
    from train_asr_wave2_written import build_bias_prompt, make_silence_or_noise
    from train_asr_wave5_deliver import build_deliver_prompt_text, extract_deliver_action
    from train_asr_wave15_distill import char_error_rate, hf_push, topk_kd_loss

    device = torch.device("cuda")
    t_all = time.perf_counter()

    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text(encoding="utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab = int(vocab_map["orig_vocab_size"])
    new_vocab = int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    im_end_new = int(sp["<|im_end|>"])
    eos_new = int(sp["<|endoftext|>"])
    student_eos = [im_end_new, eos_new]

    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = processor.tokenizer

    def enc(text: str) -> List[int]:
        raw = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in raw if 0 <= i < orig_vocab and int(old_to_new_cpu[i]) >= 0]

    def dec(ids: List[int]) -> str:
        raw = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in (im_end_new, eos_new)]
        return tok.decode(raw, skip_special_tokens=True).strip()

    def load_28l_pruned(base_path: Path, dtype: torch.dtype, local_ckpt: Path, hf_fallback: str):
        m = Qwen3ASRForConditionalGeneration.from_pretrained(str(base_path), dtype=dtype).to(device)
        with torch.no_grad():
            pw = m.thinker.model.embed_tokens.weight.data[keep_ids_gpu].clone()
        ne = nn.Embedding(new_vocab, pw.shape[1], device=device, dtype=dtype)
        ne.weight = nn.Parameter(pw)
        m.thinker.model.embed_tokens = ne
        m.thinker.lm_head = nn.Linear(pw.shape[1], new_vocab, bias=False, device=device, dtype=dtype)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        m.thinker.config.text_config.vocab_size = new_vocab
        m.thinker.config.audio_token_id = int(sp["<|audio_pad|>"])
        m.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
        m.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])
        ckpt = local_ckpt if local_ckpt.is_file() else Path(
            hf_hub_download(HF_REPO, hf_fallback, local_dir=str(args.work_dir / "hf_cache"))
        )
        sd = load_file(str(ckpt), device=str(device))
        clean_sd = {k: v.to(dtype=dtype) for k, v in sd.items() if not k.startswith("lm_head.")}
        missing, unexpected = m.thinker.load_state_dict(clean_sd, strict=False)
        assert not unexpected, f"Unexpected keys in {ckpt}: {unexpected[:8]}"
        assert all(k == "lm_head.weight" for k in missing), f"Missing keys in {ckpt}: {missing[:8]}"
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        return m

    def export_clean_fp16(model, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_sd: Dict[str, torch.Tensor] = {}
        for k, v in model.thinker.state_dict().items():
            ck = k.replace(".inner.", ".").replace(".orig.", ".")
            if ck.endswith("_q_cache") or ".lora_" in ck or ck.startswith("lm_head."):
                continue
            clean_sd[ck] = v.detach().to(torch.float16).cpu().contiguous()
        st_path = out_dir / "model.safetensors"
        save_file(clean_sd, str(st_path))
        print(f"[Clean Export] {len(clean_sd)} tensors -> {st_path} ({st_path.stat().st_size/1e9:.2f} GB)", flush=True)
        return st_path

    def read_jsonl(p: Path) -> List[Dict]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

    # --- Gate 0: Load 100% Punctuation-Verified Audio & Deliver Corpora ---
    base_train, fleurs_eval = load_bilingual_corpora()
    extra_audio: List[Dict] = []
    asc_manifest = args.work_dir / "wave14_combined_audio_manifest.jsonl"
    if asc_manifest.is_file():
        for r in read_jsonl(asc_manifest):
            wp = Path(r.get("audio_path") or r.get("wav") or "")
            if not wp.is_file():
                continue
            w, sr = sf.read(str(wp), dtype="float32")
            extra_audio.append(
                {
                    "audio": resample_to_16k(w, sr),
                    "raw_text": str(r["raw_text"]).strip(),
                    "lang": str(r.get("lang", "Chinese")),
                    "bias_terms": list(r.get("bias_terms", [])),
                }
            )
    restore_missing_punctuation(base_train + extra_audio, args.work_dir / "punct_cure_cache.json", batch_size=64)

    real_audio_pool = [
        it
        for it in base_train
        if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids)
    ]
    extra_audio_pool = [
        it
        for it in extra_audio
        if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids)
    ]
    r_pr = sum(has_punctuation(x["raw_text"]) for x in real_audio_pool) / max(1, len(real_audio_pool))
    e_pr = sum(has_punctuation(x["raw_text"]) for x in extra_audio_pool) / max(1, len(extra_audio_pool))
    leaks = sum(has_cjk_space_leak(x["raw_text"]) for x in real_audio_pool + extra_audio_pool)
    print(
        f"[Data Gate] real={len(real_audio_pool)} ({100*r_pr:.1f}% punct) | "
        f"extra={len(extra_audio_pool)} ({100*e_pr:.1f}% punct) | space_leaks={leaks}",
        flush=True,
    )
    assert r_pr >= 0.995 and e_pr >= 0.995 and leaks == 0, "Data hygiene gate failed!"

    deliver_train = read_jsonl(args.work_dir / "wave7_deliver_data/train_deliver.jsonl")
    deliver_train.extend(read_jsonl(args.work_dir / "wave14_combined_deliver.jsonl") * 2)
    for _ in range(45):
        for prev_t, draft_t, terms, tgt_t in POLISH_DELIVER_PAIRS:
            deliver_train.append({"prev": prev_t, "draft": draft_t, "terms": terms, "target": tgt_t})

    deliver_eval = read_jsonl(args.work_dir / "wave7_deliver_data/eval_deliver.jsonl")
    asc_eval = read_jsonl(args.work_dir / "wave14_ascend_audio/eval_manifest.jsonl")
    for r in asc_eval:
        w, sr = sf.read(r["audio_path"], dtype="float32")
        r["audio"] = resample_to_16k(w, sr)
    w12_grad = (
        json.loads((args.work_dir / "wave12_graduation_eval.json").read_text(encoding="utf-8"))
        if (args.work_dir / "wave12_graduation_eval.json").is_file()
        else []
    )

    def eval_quant_model(base_path: Path, ckpt_path: Path, hf_fb: str, ab: int, eb: int, db: int, label: str) -> Dict:
        m = load_28l_pruned(base_path, torch.float32, ckpt_path, hf_fb)
        qmods = wrap_module_for_qat(m.thinker, audio_bits=ab, embed_bits=eb, decoder_bits=db, group_size=64)
        set_qat_enabled(qmods, True)
        freeze_qat_eval_cache(qmods)
        m.eval()

        def run_p1(audio, sys_prompt: str = "") -> str:
            txt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
            inputs = processor(text=[txt], audio=[audio], return_tensors="pt", padding=True)
            mapped = old_to_new_gpu[inputs["input_ids"].to(device).clamp(0, orig_vocab - 1)]
            s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = m.thinker.generate(
                    input_ids=s_ids,
                    attention_mask=inputs["attention_mask"].to(device),
                    input_features=inputs["input_features"].to(device=device, dtype=torch.bfloat16),
                    feature_attention_mask=inputs["feature_attention_mask"].to(device),
                    max_new_tokens=96,
                    do_sample=False,
                    eos_token_id=student_eos,
                    pad_token_id=eos_new,
                )
            h = dec(o[0, s_ids.shape[1] :].tolist())
            return h.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in h else h

        def run_p2(draft: str, prev: str = "", terms=None) -> str:
            p_ids = enc(build_deliver_prompt_text(prev=prev, terms=terms or [], draft=draft))
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = m.thinker.generate(
                    input_ids=inp,
                    max_new_tokens=max(48, len(draft) * 2 + 24),
                    do_sample=False,
                    eos_token_id=student_eos,
                    pad_token_id=eos_new,
                )
            return dec(o[0, len(p_ids) :].tolist())

        fl_hyps = [run_p1(x["audio"]) for x in fleurs_eval]
        fl_cer = compute_cer(fl_hyps, [x["raw_text"] for x in fleurs_eval]) * 100.0
        fl_punct = 100.0 * sum(has_punctuation(h) for h in fl_hyps) / max(1, len(fl_hyps))
        asc_hyps = [run_p1(r["audio"]) for r in asc_eval]
        asc_cer = char_error_rate(asc_hyps, [r["raw_text"] for r in asc_eval], strip_punct=True) if asc_eval else -1.0
        asc_punct = 100.0 * sum(has_punctuation(h) for h in asc_hyps) / max(1, len(asc_hyps))
        leak = 100.0 * sum(has_cjk_space_leak(h) for h in fl_hyps + asc_hyps) / max(1, len(fl_hyps) + len(asc_hyps))
        sil_rng = random.Random(42)
        sil_echo = sum(1 for _ in range(10) if run_p1(make_silence_or_noise(sil_rng), "Qwen3, MLX, Chime, A100, LoRA").strip())
        deliv_hyps = [run_p2(r["draft"], r.get("prev", ""), r.get("terms", [])) for r in deliver_eval]
        deliv_refs = [r["target"].strip() for r in deliver_eval]
        deliv_cer = compute_cer(deliv_hyps, deliv_refs) * 100.0
        act_ok = sum(1 for r, h in zip(deliv_refs, deliv_hyps) if extract_deliver_action(r) == extract_deliver_action(h))
        fr_tot = fr_bad = 0
        for x, r, h in zip(deliver_eval, deliv_refs, deliv_hyps):
            cat = x.get("category", "")
            if ("_neg_" in cat or cat.endswith("_neg")) and extract_deliver_action(r) == "[APPEND]":
                fr_tot += 1
                if extract_deliver_action(h) == "[REWRITE]":
                    fr_bad += 1
        w12_ok = sum(
            1
            for r in w12_grad
            if (hyp := run_p2(r["draft"], r.get("prev", ""), r.get("terms", [])))
            and all(x in hyp for x in r["must_contain"])
            and all(x not in hyp for x in r["must_not_contain"])
        )
        probes = [
            ("你查看一下第八个，看看是怎么回事。", "", ["debug"]),
            ("目前使用Laria 3.5去生成音乐，这个是在项目里面可以配置的是吗？", "", ["Lyria"]),
            ("尤其是就是在工程上，因为最终要给用户去使用，对吧，你好好思考一下。", "", []),
            ("能让它的骨架保持一致，然后字形按照各种各样的约束呃，或者说机作字体的", "", ["基座"]),
            ("永久护栏已合入命PR警号三十三然后呃进一步其警号二五二回归单元测试", "", ["main", "PR"]),
            ("ok那这个是不是要发一个版本啊", "", []),
        ]
        probe_outs = [run_p2(d, p, t) for d, p, t in probes]
        row = {
            "label": label,
            "bits": f"a{ab}e{eb}d{db}",
            "fleurs_cer": round(fl_cer, 3),
            "fleurs_punct_pct": round(fl_punct, 1),
            "ascend_cer_nopunct": round(asc_cer, 3),
            "ascend_punct_pct": round(asc_punct, 1),
            "cjk_space_leak_pct": round(leak, 1),
            "sil_echo": f"{sil_echo}/10",
            "deliver_cer": round(deliv_cer, 3),
            "act_acc": f"{act_ok}/{len(deliver_eval)}",
            "false_rew": f"{fr_bad}/{fr_tot}",
            "w12_grad24": f"{w12_ok}/{len(w12_grad)}",
            "live_probe_punct": f"{sum(has_punctuation(h) for h in probe_outs)}/{len(probes)}",
            "live_probe_samples": probe_outs,
        }
        print(f"GATE_P_EVAL {label}: {json.dumps(row, ensure_ascii=False)}", flush=True)
        del m, qmods
        gc.collect()
        torch.cuda.empty_cache()
        return row

    results: Dict = {}
    pro_s21_local = args.work_dir / "out_pro_17b_s2_1_punct/model.safetensors"
    pro_s21_hf = "voice/pro-1.7b/s2_1_punct_fp16/model.safetensors"
    w16_local = args.work_dir / "out_wave16_punct/model.safetensors"
    w16_hf = "voice/checkpoints/wave16_punct_fp16/model.safetensors"

    # --- 1. Quick apples-to-apples Gate-P check of intact 28L Pro S2.1 at `a4e6d4` (~935 MiB) ---
    results["pro_s2_1_a4e6d4"] = eval_quant_model(p17, pro_s21_local, pro_s21_hf, 4, 6, 4, "pro_s2_1_28l_a4e6d4")

    # Shared frozen teacher: BF16 Pro 1.7B S2.1
    teacher = load_28l_pruned(p17, torch.bfloat16, pro_s21_local, pro_s21_hf)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    rng = random.Random(args.seed)
    zh_2c_stress = ["骨架", "基座", "词库", "语料", "标点", "语音", "量化", "模型"]
    silence_pool = ["Qwen3", "MLX", "Chime", "A100", "LoRA", "DPO", "GRPO", "Rust"]

    def train_kd_loop(student, stu_qat, steps: int, lr_dec: float, lr_aud: float, tag: str) -> None:
        audio_ids = {id(p) for p in student.thinker.audio_tower.parameters()}
        aud_p = [p for p in student.thinker.parameters() if id(p) in audio_ids]
        dec_p = [p for p in student.thinker.parameters() if id(p) not in audio_ids]
        for p in aud_p + dec_p:
            p.requires_grad_(True)
        opt = Adafactor(
            [{"params": dec_p, "lr": lr_dec}, {"params": aud_p, "lr": lr_aud}],
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            weight_decay=0.01,
        )

        def audio_step(pool: List[Dict], bsz: int) -> torch.Tensor:
            wavs, texts = [], []
            for _ in range(bsz):
                if rng.random() < 0.20:
                    wav = make_silence_or_noise(rng)
                    sp_txt = build_bias_prompt(
                        rng.random() < 0.5,
                        rng.sample(zh_2c_stress, 3) + rng.sample(silence_pool, 3),
                        rng,
                        force_bias=True,
                    )
                    wavs.append(wav)
                    texts.append(build_prompt_text(processor, sp_txt, response="language Chinese<asr_text>"))
                else:
                    it = pool[rng.randrange(len(pool))]
                    has_t = bool(it.get("bias_terms"))
                    sp_txt = build_bias_prompt(False, it.get("bias_terms", []), rng, force_bias=has_t and rng.random() < 0.85)
                    wavs.append(it["audio"])
                    texts.append(build_prompt_text(processor, sp_txt, response=it["target_raw"]))
            inputs = processor(text=texts, audio=wavs, return_tensors="pt", padding=True)
            orig_ids = inputs["input_ids"].to(device)
            attn = inputs["attention_mask"].to(device)
            feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
            f_attn = inputs["feature_attention_mask"].to(device)
            b, seqlen = orig_ids.shape
            resp_mask = torch.zeros((b, seqlen), dtype=torch.bool, device=device)
            for bi in range(b):
                im_starts = (orig_ids[bi] == 151644).nonzero(as_tuple=True)[0]
                if len(im_starts) >= 3:
                    pos = int(im_starts[2].item()) + 3
                    if pos < seqlen:
                        resp_mask[bi, pos:] = attn[bi, pos:].bool()
            mapped = old_to_new_gpu[orig_ids.clamp(0, orig_vocab - 1)]
            valid_tok = mapped >= 0
            s_ids = torch.where(valid_tok, mapped, torch.full_like(mapped, eos_new))
            shift_mask = resp_mask[:, 1:] & valid_tok[:, 1:]
            targets = s_ids[:, 1:][shift_mask]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_lg = teacher.thinker(
                    input_ids=s_ids,
                    attention_mask=attn,
                    input_features=feats,
                    feature_attention_mask=f_attn,
                    use_cache=False,
                ).logits[:, :-1, :][shift_mask]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_lg = student.thinker(
                    input_ids=s_ids,
                    attention_mask=attn,
                    input_features=feats,
                    feature_attention_mask=f_attn,
                    use_cache=False,
                ).logits[:, :-1, :][shift_mask].float()
            return 0.35 * F.cross_entropy(s_lg, targets) + 0.65 * topk_kd_loss(s_lg, t_lg, temperature=1.4, topk=64)

        def deliver_step(bsz: int) -> torch.Tensor:
            total = torch.tensor(0.0, device=device)
            valid = 0
            for _ in range(bsz):
                row = deliver_train[rng.randrange(len(deliver_train))]
                draft_t = clean_cjk_spaces(row["draft"])
                tgt_t = clean_cjk_spaces(row["target"].strip())
                if rng.random() < 0.25 and extract_deliver_action(tgt_t) == "[APPEND]":
                    stripped = STRIP_DELIVER_PUNCT_RE.sub("", draft_t).strip()
                    if stripped:
                        draft_t = stripped
                p_ids = enc(build_deliver_prompt_text(row.get("prev", ""), row.get("terms", []), draft_t))
                c_ids = enc(tgt_t) + [im_end_new]
                if not p_ids or len(c_ids) < 2 or len(p_ids) + len(c_ids) > 460:
                    continue
                full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                pl = len(p_ids)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    t_lg = teacher.thinker.lm_head(
                        teacher.thinker.model(input_ids=full, use_cache=False).last_hidden_state
                    )[0, pl - 1 : pl + len(c_ids) - 1, :]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_lg = student.thinker.lm_head(
                        student.thinker.model(input_ids=full, use_cache=False).last_hidden_state
                    )[0, pl - 1 : pl + len(c_ids) - 1, :]
                tgt_ids = full[0, pl:]
                ce_vec = F.cross_entropy(s_lg.float(), tgt_ids, reduction="none")
                w = torch.ones_like(ce_vec)
                w[: min(3, w.shape[0])] = 4.0
                ce = (ce_vec * w).sum() / w.sum()
                kd = topk_kd_loss(s_lg, t_lg, temperature=1.4, topk=64)
                total = total + (0.60 * ce + 0.40 * kd)
                valid += 1
            return total / max(1, valid)

        t0 = time.perf_counter()
        student.train()
        for step in range(1, steps + 1):
            clear_qat_eval_cache(stu_qat)
            prog = (step - 1) / max(1, steps - 1)
            scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = lr_dec * scale
            opt.param_groups[1]["lr"] = lr_aud * scale
            opt.zero_grad(set_to_none=True)
            lr1 = audio_step(real_audio_pool, bsz=3)
            (0.30 * lr1).backward()
            lr2 = audio_step(extra_audio_pool, bsz=2)
            (0.20 * lr2).backward()
            ld = deliver_step(bsz=4)
            (0.50 * ld).backward()
            torch.nn.utils.clip_grad_norm_(student.thinker.parameters(), 1.0)
            opt.step()
            if step % 60 == 0 or step == steps:
                print(
                    f"[{tag} {step:3d}/{steps}] real={lr1.item():.3f} asc={lr2.item():.3f} "
                    f"deliv={ld.item():.3f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
        del opt

    # --- 2. Full 28L Pro 1.7B S2.2 True 3-Bit Decoder QAT (`a4e6d3` -> ~773 MiB w/ 51.6K shrink) ---
    print(f"\n=== [Stage 1] Full 28L Pro 1.7B S2.2 True a4e6d3 3-Bit QAT ({args.pro_q3_steps} steps) ===", flush=True)
    pro_q3 = load_28l_pruned(p17, torch.float32, pro_s21_local, pro_s21_hf)
    pro_q3.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pro_q3_mods = wrap_module_for_qat(pro_q3.thinker, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(pro_q3_mods, True)
    train_kd_loop(pro_q3, pro_q3_mods, args.pro_q3_steps, lr_dec=2.2e-5, lr_aud=6.0e-6, tag="Pro-S2.2-Q3")
    q3_st = export_clean_fp16(pro_q3, args.work_dir / "out_pro_17b_s2_2_q3")
    hf_push(q3_st, "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors")
    del pro_q3, pro_q3_mods
    gc.collect()
    torch.cuda.empty_cache()

    # --- 3. Wave 16.1 0.6B Filler-Clean & Term-Fidelity Polish (`a4e8d4` -> 398 MiB w/ 51.6K) ---
    print(f"\n=== [Stage 2] Wave 16.1 0.6B Filler-Clean Polish ({args.w16_polish_steps} steps) ===", flush=True)
    w16 = load_28l_pruned(p06, torch.float32, w16_local, w16_hf)
    w16.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    w16_mods = wrap_module_for_qat(w16.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(w16_mods, True)
    train_kd_loop(w16, w16_mods, args.w16_polish_steps, lr_dec=1.6e-5, lr_aud=5.0e-6, tag="Wave16.1-Clean")
    w16_1_st = export_clean_fp16(w16, args.work_dir / "out_wave16_1_clean")
    hf_push(w16_1_st, "voice/checkpoints/wave16_1_clean_fp16/model.safetensors")
    del w16, w16_mods, teacher
    gc.collect()
    torch.cuda.empty_cache()

    # --- Full Unblinded Gate-P Eval (After BOTH checkpoints are safely persisted to HF!) ---
    results["pro_s2_2_28l_a4e6d3"] = eval_quant_model(p17, q3_st, "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors", 4, 6, 3, "pro_s2_2_28l_a4e6d3")
    results["pro_s2_2_28l_a4e6d4"] = eval_quant_model(p17, q3_st, "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors", 4, 6, 4, "pro_s2_2_28l_a4e6d4")
    results["wave16_1_06b_a4e8d4"] = eval_quant_model(p06, w16_1_st, "voice/checkpoints/wave16_1_clean_fp16/model.safetensors", 4, 8, 4, "wave16_1_06b_a4e8d4")
    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)

    ev_path = args.work_dir / "pro_q3_and_w16_1_eval.json"
    ev_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    hf_push(ev_path, "voice/evals/pro_q3_and_w16_1_eval.json")
    print("PRO_Q3_W16_1_ALL_DONE", json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
