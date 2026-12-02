#!/usr/bin/env python3
"""Wave 15.1: Gentle NLL-Anchored DPO + Live Hard-Case Polish on Wave 15 S1 KD-QAT (0.6B).

Starts from the proven Wave 15 S1 champion (`Deliver 75/75`, `ASCEND 8.10%`, `FLEURS 5.30%`),
injects live user hard cases (`瘦金体/颜楷`, `大样/小样`, `语音包` vs `prev=云包`, `iPhone/AirDrop/Chime`,
self-corrections), and runs ultra-gentle NLL-anchored DPO (`lr=2.5e-6`, 30 steps) so Deliver stays
at `75/75 (100%)` while hardening against prev-leak, short-word NOOP, and false rewrites.
"""
from __future__ import annotations

import argparse
import copy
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

WORK = Path("/content/chime_asr")
HF_REPO = "mlpupil/chime-models"


LIVE_HARD_CASES: List[Tuple[str, str, List[str], str, str]] = [
    # (prev, draft, terms, chosen_target, rejected_target)
    (
        "现在的云包效果怎么样？",
        "现在的语音包效果怎么样？",
        ["语音包", "Chime"],
        "[APPEND]现在的语音包效果怎么样？",
        "[APPEND]现在的云包效果怎么样？",
    ),
    (
        "现在的云包效果怎么样？",
        "我说的是语音包。",
        ["语音包"],
        "[APPEND]我说的是语音包。",
        "[REWRITE]现在的云包效果怎么样？",
    ),
    (
        "大样。",
        "小样。",
        ["大样", "小样"],
        "[APPEND]小样。",
        "[REWRITE]这样。",
    ),
    (
        "",
        "大样。",
        ["大样"],
        "[APPEND]大样。",
        "[NOOP]",
    ),
    (
        "",
        "我们明天下午三点半开个会吧，不，四点。",
        [],
        "[APPEND]我们明天下午四点开个会吧。",
        "[APPEND]我们明天下午三点半开个会吧，不，四点。",
    ),
    (
        "另外，出字体的话，之前已经讲过了要出一万两千字的那个版本。",
        "要出氢键体先出受精体然后掩开。",
        ["瘦金体", "颜楷"],
        "[APPEND]要出字体先出瘦金体，然后颜楷。",
        "[APPEND]另外，出字体的话，之前已经讲过了要出一万两千字的那个版本。要出瘦金体然后颜楷。",
    ),
    (
        "",
        "另外这个受精圆凯兰亭行凯东坡正文颜真卿楷汉隶碑刻这些都给我弄一个链接我好装",
        ["瘦金", "颜楷", "兰亭行楷", "东坡正文", "颜真卿楷", "汉隶碑刻"],
        "[APPEND]另外这个瘦金、颜楷、兰亭行楷、东坡正文、颜真卿楷、汉隶碑刻，这些都给我弄一个链接我好装。",
        "[APPEND]另外这个瘦金颜楷汉隶碑刻这些都给我弄一个链接我好装。",
    ),
    (
        "",
        "iphone和mac之间能不能把词库通过airdrop直接同步到chime app里面去",
        ["iPhone", "Mac", "AirDrop", "Chime"],
        "[APPEND]iPhone 和 Mac 之间能不能把词库通过 AirDrop 直接同步到 Chime App 里面去？",
        "[APPEND]iphone和mac之间能不能把词库通过airdrop直接同步到chime app里面去",
    ),
]


def run_local_smoke_test() -> None:
    torch.manual_seed(0)
    lp_c = torch.tensor(-0.4, requires_grad=True)
    lp_r = torch.tensor(-1.2, requires_grad=True)
    ref_c = torch.tensor(-0.5)
    ref_r = torch.tensor(-1.0)
    beta = 0.08
    dpo = -F.logsigmoid(beta * ((lp_c - ref_c) - (lp_r - ref_r)))
    nll = -lp_c
    loss = dpo + 0.45 * nll
    loss.backward()
    assert torch.isfinite(loss).item() and len(LIVE_HARD_CASES) >= 8
    print(f"[WAVE15_1_SMOKE_OK] loss={loss.item():.4f} cases={len(LIVE_HARD_CASES)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 15.1 gentle NLL-anchored DPO polish on Wave 15 S1 KD-QAT")
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-6)
    ap.add_argument("--beta", type=float, default=0.08)
    ap.add_argument("--nll-weight", type=float, default=0.45)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    import soundfile as sf
    from huggingface_hub import snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sys.path.insert(0, str(args.work_dir))

    from train_asr_bi12l import (
        clear_qat_eval_cache,
        compute_cer,
        freeze_qat_eval_cache,
        load_bilingual_corpora,
        resample_to_16k,
        set_qat_enabled,
        wrap_module_for_qat,
    )
    from train_asr_wave2_written import make_silence_or_noise
    from train_asr_wave5_deliver import build_deliver_prompt_text, extract_deliver_action
    from train_asr_wave15_distill import build_append_leak_negative, char_error_rate, hf_push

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
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    im_end_new = int(sp["<|im_end|>"])
    eos_new = int(sp["<|endoftext|>"])
    student_eos = [im_end_new, eos_new]

    p06 = Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p06), fix_mistral_regex=True)
    tok = processor.tokenizer

    def enc(text: str) -> List[int]:
        raw = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in raw if 0 <= i < orig_vocab and int(old_to_new_cpu[i]) >= 0]

    def dec(ids: List[int]) -> str:
        raw = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in (im_end_new, eos_new)]
        return tok.decode(raw, skip_special_tokens=True).strip()

    def load_s1(dtype: torch.dtype):
        m = Qwen3ASRForConditionalGeneration.from_pretrained(str(p06), dtype=dtype).to(device)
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
        ckpt_p = args.work_dir / "out_wave15_s1_kd_qat/model.safetensors"
        if not ckpt_p.is_file():
            from huggingface_hub import hf_hub_download
            ckpt_p = Path(hf_hub_download(HF_REPO, "voice/checkpoints/wave15_s1_kd_qat_fp16/model.safetensors", local_dir=str(args.work_dir / "hf_cache")))
        sd = load_file(str(ckpt_p), device=str(device))
        m.thinker.load_state_dict({k: v.to(dtype=dtype) for k, v in sd.items()}, strict=False)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        return m

    def read_jsonl(p: Path) -> List[Dict]:
        if not p.is_file():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    _, fleurs_eval = load_bilingual_corpora()
    deliver_train = read_jsonl(args.work_dir / "wave7_deliver_data/train_deliver.jsonl")
    deliver_eval = read_jsonl(args.work_dir / "wave7_deliver_data/eval_deliver.jsonl")
    asc_eval = read_jsonl(args.work_dir / "wave14_ascend_audio/eval_manifest.jsonl")
    for r in asc_eval:
        w, sr = sf.read(r["audio_path"], dtype="float32")
        r["audio"] = resample_to_16k(w, sr)
    w12_grad = json.loads((args.work_dir / "wave12_graduation_eval.json").read_text(encoding="utf-8")) if (args.work_dir / "wave12_graduation_eval.json").is_file() else []

    # Build clean balanced DPO pairs: live hard cases (4x) + standard Deliver pairs
    rng = random.Random(20261221)
    dpo_pairs: List[Tuple[List[int], List[int], List[int]]] = []
    for _ in range(6):
        for prev_t, draft_t, terms, chosen_t, rej_t in LIVE_HARD_CASES:
            p_ids = enc(build_deliver_prompt_text(prev_t, terms, draft_t))
            c_ids = enc(chosen_t) + [im_end_new]
            r_ids = enc(rej_t) + [im_end_new]
            if p_ids and c_ids and r_ids:
                dpo_pairs.append((p_ids, c_ids, r_ids))

    for idx, row in enumerate(deliver_train[:400]):
        tgt = row["target"].strip()
        prev_t = row.get("prev", "")
        draft_t = row["draft"]
        terms = row.get("terms", [])
        act = extract_deliver_action(tgt)
        p_ids = enc(build_deliver_prompt_text(prev_t, terms, draft_t))
        c_ids = enc(tgt) + [im_end_new]
        if act == "[APPEND]" and prev_t and len(prev_t) >= 8:
            rej_t = build_append_leak_negative(prev_t, tgt[len("[APPEND]") :], idx)
        elif act == "[APPEND]" and len(draft_t) <= 6:
            rej_t = "[NOOP]"
        elif act == "[REWRITE]":
            rej_t = f"[APPEND]{draft_t}"
        else:
            rej_t = f"[REWRITE]{draft_t}"
        r_ids = enc(rej_t) + [im_end_new]
        if p_ids and c_ids and r_ids and c_ids != r_ids:
            dpo_pairs.append((p_ids, c_ids, r_ids))
    rng.shuffle(dpo_pairs)
    print(f"=== [Wave15.1] Starting gentle NLL-anchored DPO ({args.steps} steps, lr={args.lr}, pairs={len(dpo_pairs)}) ===", flush=True)

    ref_model = load_s1(torch.bfloat16)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    model = load_s1(torch.float32)
    qat_mods = wrap_module_for_qat(model.thinker, audio_bits=4, embed_bits=8, decoder_bits=4, group_size=64)
    set_qat_enabled(qat_mods, True)
    # Keep audio encoder frozen during text Deliver polish so ASR acoustics stay 100% preserved!
    for p in model.parameters():
        p.requires_grad_(False)
    train_params = []
    for layer in model.thinker.model.layers[-10:]:
        for p in layer.parameters():
            p.requires_grad_(True)
            train_params.append(p)
    for p in model.thinker.model.norm.parameters():
        p.requires_grad_(True)
        train_params.append(p)

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=0.01)

    def seq_lp(m, p_ids: List[int], c_ids: List[int], no_grad: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        with ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = m.thinker.lm_head(m.thinker.model(input_ids=full, use_cache=False).last_hidden_state)
        pl = len(p_ids)
        sl = logits[0, pl - 1 : pl + len(c_ids) - 1, :].float()
        tgt_t = full[0, pl:]
        lp = F.log_softmax(sl, dim=-1).gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
        return lp.sum(), lp.mean()

    model.train()
    for step in range(1, args.steps + 1):
        clear_qat_eval_cache(qat_mods)
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        bsz = 4
        for _ in range(bsz):
            p_ids, c_ids, r_ids = dpo_pairs[rng.randrange(len(dpo_pairs))]
            ref_c, _ = seq_lp(ref_model, p_ids, c_ids, no_grad=True)
            ref_r, _ = seq_lp(ref_model, p_ids, r_ids, no_grad=True)
            pol_c, pol_c_mean = seq_lp(model, p_ids, c_ids, no_grad=False)
            pol_r, _ = seq_lp(model, p_ids, r_ids, no_grad=False)
            margin = args.beta * ((pol_c - ref_c) - (pol_r - ref_r))
            loss = (-F.logsigmoid(margin) + args.nll_weight * (-pol_c_mean)) / bsz
            loss.backward()
            acc_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(train_params, 0.5)
        opt.step()
        if step % 8 == 0 or step == args.steps:
            print(f"[Wave15.1 DPO {step:2d}/{args.steps}] loss={acc_loss:.4f}", flush=True)

    del ref_model, opt
    torch.cuda.empty_cache()

    # Export clean FP16 safetensors (unwrapping QAT wrappers)
    out_dir = args.work_dir / "out_wave15_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_sd: Dict[str, torch.Tensor] = {}
    for k, v in model.thinker.state_dict().items():
        if k.endswith(".weight_q_cache") or ".inner." not in k:
            clean_k = k.replace(".inner.", ".")
            if not clean_k.endswith("_q_cache"):
                clean_sd[clean_k] = v.detach().to(torch.float16).cpu().contiguous()
        else:
            clean_k = k.replace(".inner.", ".")
            clean_sd[clean_k] = v.detach().to(torch.float16).cpu().contiguous()
    st_path = out_dir / "model.safetensors"
    save_file(clean_sd, str(st_path))
    print(f"[Wave15.1 Export] {len(clean_sd)} tensors -> {st_path}", flush=True)
    hf_push(st_path, "voice/checkpoints/wave15_1_fp16/model.safetensors")

    # Full eval in a4e8d4
    freeze_qat_eval_cache(qat_mods)
    model.eval()

    def run_p1(audio, sys_prompt: str = "") -> str:
        txt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
        inputs = processor(text=[txt], audio=[audio], return_tensors="pt", padding=True)
        mapped_ids = old_to_new_gpu[inputs["input_ids"].to(device).clamp(0, orig_vocab - 1)]
        s_ids = torch.where(mapped_ids >= 0, mapped_ids, torch.full_like(mapped_ids, eos_new))
        with torch.inference_mode():
            o = model.thinker.generate(
                input_ids=s_ids,
                attention_mask=inputs["attention_mask"].to(device),
                input_features=inputs["input_features"].to(device=device, dtype=torch.float32),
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
        with torch.inference_mode():
            o = model.thinker.generate(
                input_ids=inp,
                max_new_tokens=max(48, len(draft) * 2 + 24),
                do_sample=False,
                eos_token_id=student_eos,
                pad_token_id=eos_new,
            )
        return dec(o[0, len(p_ids) :].tolist())

    fl_cer = compute_cer([run_p1(x["audio"]) for x in fleurs_eval], [x["raw_text"] for x in fleurs_eval]) * 100.0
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
    asc_cer = char_error_rate([run_p1(r["audio"]) for r in asc_eval], [r["raw_text"] for r in asc_eval], strip_punct=True) if asc_eval else -1.0
    w12_ok = sum(
        1
        for r in w12_grad
        if (hyp := run_p2(r["draft"], r.get("prev", ""), r.get("terms", [])))
        and all(x in hyp for x in r["must_contain"])
        and all(x not in hyp for x in r["must_not_contain"])
    )
    live_ok = sum(
        1
        for prev_t, draft_t, terms, chosen_t, _ in LIVE_HARD_CASES
        if extract_deliver_action(run_p2(draft_t, prev_t, terms)) == extract_deliver_action(chosen_t)
    )
    row = {
        "name": "wave15_1_a4e8d4",
        "fleurs_cer": round(fl_cer, 3),
        "sil_echo": f"{sil_echo}/10",
        "deliver_cer": round(deliv_cer, 3),
        "act_acc": f"{act_ok}/{len(deliver_eval)}",
        "false_rew": f"{fr_bad}/{fr_tot}",
        "ascend_real_cer": round(asc_cer, 3),
        "w12_grad24": f"{w12_ok}/{len(w12_grad)}",
        "live_hard8_act": f"{live_ok}/{len(LIVE_HARD_CASES)}",
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    print("WAVE15_1_ALL_DONE", json.dumps(row, ensure_ascii=False), flush=True)
    ev_p = out_dir / "wave15_1_eval.json"
    ev_p.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    hf_push(ev_p, "voice/evals/wave15_1_eval.json")


if __name__ == "__main__":
    main()
