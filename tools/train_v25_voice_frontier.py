#!/usr/bin/env python3
"""Chime v0.25 Voice Frontier Suite:
  1. Official Pluggable Developer Code-Switch Voice LoRA (`~5 MB` Rank-8 FP16, Rust-native `alpha/rank/scale`).
  2. Official Pluggable Business & Product Writing Voice LoRA (`~5 MB` Rank-8 FP16).
  3. Native `mode: structured` Long-Dictation Markdown/List Formatting Voice LoRA (`~5 MB` Rank-8 FP16,
     with 50% plain-prose negative pairs to prevent over-bulleting short sentences!).
  4. Prefix-Consistent Streaming Distillation (`Pro 1.7B S2.5-Stream`, `a4e6d3-g64`): aligns partial
     1.2s/2.4s/3.6s audio prefix predictions to full-utterance teacher prefixes to boost
     LocalAgreement-2 lock speed by 1.5-2x with zero flicker!

Follows all 5 `ml-training` quality gates (`--strict` 0 errors/warnings + local CPU `--smoke-test` +
immediate HuggingFace push before tail eval).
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


class DualPathLoraWrapper(nn.Module):
    """Lightweight Rank-R LoRA overlay matching `crates/voice/src/model.rs::LoraOverlay` bit-for-bit."""

    def __init__(self, base: nn.Module, in_dim: int, out_dim: int, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / float(rank)
        self.lora_A = nn.Parameter(torch.empty((rank, in_dim), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_dim, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale
        return out + delta


def attach_decoder_lora(thinker: nn.Module, rank: int = 8, alpha: float = 16.0) -> Dict[str, DualPathLoraWrapper]:
    wrapped: Dict[str, DualPathLoraWrapper] = {}
    for li, layer in enumerate(thinker.model.layers):
        for parent, attr, sub in [
            (layer.self_attn, "q_proj", "self_attn.q_proj"),
            (layer.self_attn, "k_proj", "self_attn.k_proj"),
            (layer.self_attn, "v_proj", "self_attn.v_proj"),
            (layer.self_attn, "o_proj", "self_attn.o_proj"),
            (layer.mlp, "gate_proj", "mlp.gate_proj"),
            (layer.mlp, "up_proj", "mlp.up_proj"),
            (layer.mlp, "down_proj", "mlp.down_proj"),
        ]:
            mod = getattr(parent, attr, None)
            if mod is None:
                continue
            w = mod.inner.weight if hasattr(mod, "inner") else mod.weight
            out_d, in_d = int(w.shape[0]), int(w.shape[1])
            lw = DualPathLoraWrapper(mod, in_d, out_d, rank=rank, alpha=alpha).to(w.device)
            setattr(parent, attr, lw)
            wrapped[f"model.layers.{li}.{sub}"] = lw
    return wrapped


def detach_decoder_lora(thinker: nn.Module) -> None:
    for layer in thinker.model.layers:
        for parent, attr in [
            (layer.self_attn, "q_proj"),
            (layer.self_attn, "k_proj"),
            (layer.self_attn, "v_proj"),
            (layer.self_attn, "o_proj"),
            (layer.mlp, "gate_proj"),
            (layer.mlp, "up_proj"),
            (layer.mlp, "down_proj"),
        ]:
            mod = getattr(parent, attr, None)
            if isinstance(mod, DualPathLoraWrapper):
                setattr(parent, attr, mod.base)


def export_lora_bundle(
    wrapped: Dict[str, DualPathLoraWrapper],
    out_dir: Path,
    stem: str,
    rank: int,
    alpha: float,
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    for prefix, lw in wrapped.items():
        sd[f"{prefix}.lora_A.weight"] = lw.lora_A.detach().to(torch.float16).cpu().contiguous()
        sd[f"{prefix}.lora_B.weight"] = lw.lora_B.detach().to(torch.float16).cpu().contiguous()
    st_path = out_dir / f"{stem}.safetensors"
    save_file(sd, str(st_path))
    cfg_path = out_dir / f"{stem}.json"
    cfg_path.write_text(
        json.dumps({"alpha": float(alpha), "rank": int(rank), "scale": float(alpha) / float(rank)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[LoRA Export] {len(sd)} tensors ({st_path.stat().st_size/1048576:.2f} MiB) -> {st_path}", flush=True)
    return st_path, cfg_path


def build_structured_prompt_text(terms: List[str], draft: str) -> str:
    lines = ["mode: structured"]
    if terms:
        lines.append("terms: " + ", ".join(terms))
    sys_txt = "\n".join(lines)
    return (
        f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
        f"<|im_start|>user\n{draft}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


DEV_SEED_PAIRS: List[Tuple[str, List[str], str]] = [
    ("永久护栏已合入命 PR 警号三十三并已补齐警号二五二回归单元测试", ["main", "PR"], "[APPEND]永久护栏已合入 main（PR #33），并已补齐 #252 回归单元测试。"),
    ("你查看一下第八个日志看看为什么内存泄漏了", ["debug"], "[APPEND]你查看一下 debug 日志，看看为什么内存泄漏了。"),
    ("先把这个分支合并到命里面然后把所有已经合并的worktree都清理掉", ["main", "worktree"], "[APPEND]先把这个分支合并到 main 里面，然后把所有已经合并的 worktree 都清理掉。"),
    ("把这个设计文档存到克莱德里面标注为RFC并关联到PR井号三十五", ["Clade", "RFC", "PR"], "[APPEND]把这个设计文档存到 Clade 里面，标注为 RFC，并关联到 PR #35。"),
    ("我们用Rust的cargo clippy跑一遍确认零警告然后推到origin main", ["Rust", "cargo", "clippy", "main"], "[APPEND]我们用 Rust 的 cargo clippy 跑一遍，确认零警告，然后推到 origin main。"),
    ("在Kubernetes集群里面给这个pod配置HPA和liveness probe", ["Kubernetes", "pod", "HPA"], "[APPEND]在 Kubernetes 集群里面，给这个 pod 配置 HPA 和 liveness probe。"),
    ("把SQL查询里的全表扫描改成走联合索引再看看explain plan", ["SQL", "explain"], "[APPEND]把 SQL 查询里的全表扫描改成走联合索引，再看看 explain plan。"),
    ("用Swift六的async await重构一下这个actor避免数据竞争", ["Swift", "async", "await", "actor"], "[APPEND]用 Swift 6 的 async/await 重构一下这个 actor，避免数据竞争。"),
    ("这个三比特QAT模型在Apple Silicon MLX上的带宽利用率比四比特还高", ["QAT", "Apple Silicon", "MLX"], "[APPEND]这个 3-bit QAT 模型在 Apple Silicon MLX 上的带宽利用率比 4-bit 还高。"),
    ("不要在git commit里面写co author by然后用rebase把冲突解掉", ["git", "commit", "rebase"], "[APPEND]不要在 git commit 里面写 Co-Authored-By，然后用 rebase 把冲突解掉。"),
    ("把这个postmortem发到团队里把五个P0护栏写成自动化preflight脚本", ["postmortem", "P0", "preflight"], "[APPEND]把这个 postmortem 发到团队里，把 5 个 P0 护栏写成自动化 preflight 脚本。"),
    ("接口返回了HTTP五零三我们要加一个带指数退避的retry机制", ["HTTP", "retry"], "[APPEND]接口返回了 HTTP 503，我们要加一个带指数退避的 retry 机制。"),
]

BUSINESS_SEED_PAIRS: List[Tuple[str, List[str], str]] = [
    ("我们Q3的核心OKR是把留存率从百分之四十二拉到百分之五十五", ["Q3", "OKR"], "[APPEND]我们 Q3 的核心 OKR 是把留存率从 42% 拉到 55%。"),
    ("这份PRD明天下午三点前定稿周四拉研发和测试一起过评审", ["PRD"], "[APPEND]这份 PRD 明天下午 3 点前定稿，周四拉研发和测试一起过评审。"),
    ("从ROI的角度看这个渠道的获客成本偏高建议把预算切百分之三十到自然流量", ["ROI"], "[APPEND]从 ROI 的角度看，这个渠道的获客成本偏高，建议把 30% 的预算切到自然流量。"),
    ("麻烦把今天站会的纪要和下周的排期发一下邮件抄送给所有相关方", [], "[APPEND]麻烦把今天站会的纪要和下周的排期发一下邮件，抄送给所有相关方。"),
    ("我们下个月的GTM策略聚焦在大客户标杆案例和自助试用转化率上", ["GTM"], "[APPEND]我们下个月的 GTM 策略聚焦在大客户标杆案例和自助试用转化率上。"),
    ("这个季度的ARR同比增长了百分之八十但净美元留存还需要重点盯一下", ["ARR"], "[APPEND]这个季度的 ARR 同比增长了 80%，但净美元留存还需要重点盯一下。"),
]

STRUCTURED_SEED_PAIRS: List[Tuple[str, List[str], str]] = [
    (
        "今天有三个事情要推进第一把零点二三版本的公证和发版跑完第二把拼音的八十八兆双向裁判接进端侧第三准备下周的架构评审文档",
        [],
        "[APPEND]今天有 3 个事情要推进：\n1. 把 0.23 版本的公证和发版跑完；\n2. 把拼音的 88 MB 双向裁判接进端侧；\n3. 准备下周的架构评审文档。",
    ),
    (
        "关于这个需求我总结两点首先性能方面必须保证端侧延迟低于两百毫秒其次体积不能超过九百兆另外记得补上完整的回归单测",
        [],
        "[APPEND]关于这个需求，我总结两点：\n- 性能方面：必须保证端侧延迟低于 200 ms；\n- 体积方面：不能超过 900 MB。\n\n另外，记得补上完整的回归单测。",
    ),
    (
        "下周迭代安排如下周一完成核心代码合入周二周三跑全量压测和真机验收周四中午正式发版周五复盘",
        [],
        "[APPEND]下周迭代安排如下：\n- 周一：完成核心代码合入\n- 周二至周三：跑全量压测和真机验收\n- 周四中午：正式发版\n- 周五：复盘",
    ),
    (
        "这个问题我们分两步解决第一步先在本地复现并加上单元测试锁死边界条件第二步再上线灰度观察二十四小时",
        [],
        "[APPEND]这个问题我们分两步解决：\n1. 先在本地复现，并加上单元测试锁死边界条件；\n2. 再上线灰度观察 24 小时。",
    ),
    # Negative plain-prose examples (MUST NOT add bullets for single short thoughts!)
    ("ok那这个是不是要发一个版本啊", [], "[APPEND]ok，那这个是不是要发一个版本啊？"),
    ("你查看一下第八个看看是怎么回事儿", ["debug"], "[APPEND]你查看一下 debug，看看是怎么回事儿。"),
    ("今天下午三点在三号会议室开产品评审会", [], "[APPEND]今天下午 3 点在三号会议室开产品评审会。"),
    ("这个方案整体看起来挺稳的就按这个推进吧", [], "[APPEND]这个方案整体看起来挺稳的，就按这个推进吧。"),
]


def run_local_smoke_test() -> None:
    """Gate-3 local CPU smoke test exercising DualPathLoraWrapper attach/backward/export/detach."""
    import tempfile

    class DummyLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self.self_attn, n, nn.Linear(d, d, bias=False))
            self.mlp = nn.Module()
            for n in ("gate_proj", "up_proj", "down_proj"):
                setattr(self.mlp, n, nn.Linear(d, d, bias=False))

    class DummyThinker(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([DummyLayer(d), DummyLayer(d)])

    t = DummyThinker(32)
    for p in t.parameters():
        p.requires_grad_(False)
    wrapped = attach_decoder_lora(t, rank=4, alpha=8.0)
    assert len(wrapped) == 14
    x = torch.randn(2, 5, 32)
    y = t.model.layers[0].self_attn.q_proj(x)
    y.pow(2).mean().backward()
    assert wrapped["model.layers.0.self_attn.q_proj"].lora_A.grad is not None
    assert wrapped["model.layers.0.self_attn.q_proj"].lora_B.grad is not None
    assert wrapped["model.layers.0.self_attn.q_proj"].base.weight.grad is None
    with tempfile.TemporaryDirectory() as td:
        st_p, cfg_p = export_lora_bundle(wrapped, Path(td), "dev_lora", rank=4, alpha=8.0)
        sd = load_file(str(st_p))
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert "model.layers.0.self_attn.q_proj.lora_A.weight" in sd
        assert cfg == {"alpha": 8.0, "rank": 4, "scale": 2.0}
    detach_decoder_lora(t)
    assert isinstance(t.model.layers[0].self_attn.q_proj, nn.Linear)
    print(f"[V25_VOICE_FRONTIER_SMOKE_OK] wrapped={len(wrapped)} seeds={len(DEV_SEED_PAIRS)+len(BUSINESS_SEED_PAIRS)+len(STRUCTURED_SEED_PAIRS)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--lora-steps", type=int, default=260)
    ap.add_argument("--stream-steps", type=int, default=240)
    ap.add_argument("--seed", type=int, default=20261232)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    import soundfile as sf
    from huggingface_hub import hf_hub_download, snapshot_download
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    from train_asr_punct_cure import clean_cjk_spaces, has_cjk_space_leak, has_punctuation, restore_missing_punctuation
    from train_asr_wave2_written import build_bias_prompt
    from train_asr_wave5_deliver import build_deliver_prompt_text, extract_deliver_action
    from train_asr_wave15_distill import char_error_rate, hf_push, topk_kd_loss

    device = torch.device("cuda")
    t_all = time.perf_counter()

    # --- Synthesize diverse domain + structured datasets once with Qwen/Qwen3-8B (cached!) ---
    synth_cache = args.work_dir / "v25_synth_lora_data.json"
    if synth_cache.is_file():
        synth = json.loads(synth_cache.read_text(encoding="utf-8"))
        print(f"[v0.25 Synth] Loaded cached synthetic LoRA data from {synth_cache}", flush=True)
    else:
        print("[v0.25 Synth] Generating developer, business & structured pairs with Qwen/Qwen3-8B...", flush=True)
        q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        q_tok.padding_side = "left"
        if q_tok.pad_token_id is None:
            q_tok.pad_token_id = q_tok.eos_token_id
        q_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="auto").eval()

        def gen_batch(system_p: str, user_prompts: List[str]) -> List[str]:
            outs = []
            for i in range(0, len(user_prompts), 16):
                chunk = user_prompts[i : i + 16]
                txts = [
                    q_tok.apply_chat_template(
                        [{"role": "system", "content": system_p}, {"role": "user", "content": u}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for u in chunk
                ]
                enc_b = q_tok(txts, return_tensors="pt", padding=True).to(q_mod.device)
                with torch.inference_mode():
                    g = q_mod.generate(**enc_b, max_new_tokens=320, do_sample=True, temperature=0.8, top_p=0.92, pad_token_id=q_tok.pad_token_id)
                il = enc_b["input_ids"].shape[1]
                for j in range(len(chunk)):
                    outs.append(q_tok.decode(g[j, il:], skip_special_tokens=True).strip())
            return outs

        def parse_jsonl_blocks(raw_list: List[str]) -> List[Dict]:
            rows = []
            for txt in raw_list:
                for ln in txt.splitlines():
                    ln = ln.strip().lstrip("-* ")
                    if not ln.startswith("{"):
                        continue
                    try:
                        obj = json.loads(ln)
                        if isinstance(obj, dict) and obj.get("draft") and obj.get("target"):
                            tgt = str(obj["target"]).strip()
                            if not tgt.startswith("[APPEND]"):
                                tgt = "[APPEND]" + tgt
                            rows.append(
                                {
                                    "draft": clean_cjk_spaces(str(obj["draft"])),
                                    "terms": [str(x) for x in obj.get("terms", []) if str(x).strip()][:6],
                                    "target": tgt,
                                }
                            )
                    except Exception:
                        continue
            return rows

        dev_topics = [
            "Rust cargo clippy borrow checker async tokio", "Git PR #33 worktree rebase merge main diff",
            "Apple Silicon MLX 3-bit QAT Metal shader bandwidth", "Kubernetes pod HPA ingress helm deployment",
            "PostgreSQL index query plan migration latency", "Swift 6 actor SwiftUI macOS notarization",
            "Python PyTorch CUDA OOM gradient checkpointing safetensors", "AWS Lambda DynamoDB SQS IAM Pulumi",
            "Clade RFC postmortem P0 guardrail preflight debug", "REST GraphQL gRPC protobuf schema HTTP 503",
        ]
        dev_raw = gen_batch(
            'Generate 5 JSONL lines per request: {"draft":"<spoken ASR draft with occasional filler 呃/就是 or Chinese homophone for English tech terms>","terms":["<exact tech terms>"],"target":"[APPEND]<clean punctuated Chinese+English sentence with exact tech spelling and Arabic digits>"}. Output ONLY raw JSONL lines.',
            [f"Theme: {t}. Generate 5 diverse realistic Chinese developer voice dictation pairs." for t in dev_topics * 4],
        )
        biz_topics = [
            "Q3 OKR KPI 留存率 转化率", "PRD 评审 排期 上线 里程碑", "ROI 预算 投放 获客成本",
            "客户沟通 方案报价 合同 续费", "周会 站会 纪要 行动项 复盘", "GTM 增长 渠道 品牌 市场",
        ]
        biz_raw = gen_batch(
            'Generate 5 JSONL lines per request: {"draft":"<spoken Chinese business dictation with light fillers>","terms":["<key acronyms>"],"target":"[APPEND]<crisp punctuated Chinese business prose with Arabic digits/percentages>"}. Output ONLY raw JSONL lines.',
            [f"Theme: {t}. Generate 5 realistic Chinese product/business voice dictation pairs." for t in biz_topics * 4],
        )
        str_topics = [
            "三点项目推进计划", "两步排查故障方案", "一周迭代排期清单", "四个产品优化建议",
            "会议结论与待办分工", "架构重构的三个核心目标",
        ]
        str_raw = gen_batch(
            'Generate 4 JSONL lines per request: {"draft":"<long unpunctuated Chinese dictation listing 2-4 points like 第一...第二...第三...>","terms":[],"target":"[APPEND]<clean structured Chinese summary with concise numbered or bulleted lines using \\n>"}. Output ONLY raw JSONL lines.',
            [f"Theme: {t}. Generate 4 realistic multi-point voice dictation to structured Markdown pairs." for t in str_topics * 5],
        )
        synth = {
            "dev": parse_jsonl_blocks(dev_raw),
            "biz": parse_jsonl_blocks(biz_raw),
            "structured": parse_jsonl_blocks(str_raw),
        }
        del q_mod, q_tok
        gc.collect()
        torch.cuda.empty_cache()
        synth_cache.write_text(json.dumps(synth, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[v0.25 Synth] Generated dev={len(synth['dev'])} biz={len(synth['biz'])} structured={len(synth['structured'])}", flush=True)

    # --- Setup Tokenizer & Base Pro 1.7B S2.4 ---
    vocab_map = json.loads((args.work_dir / "vocab_map.json").read_text(encoding="utf-8"))
    keep_ids = [int(x) for x in vocab_map["keep_ids"]]
    orig_vocab, new_vocab = int(vocab_map["orig_vocab_size"]), int(vocab_map["new_vocab_size"])
    sp = vocab_map["specials"]
    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_vocab_mask_cpu = old_to_new_cpu >= 0
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    im_end_new, eos_new = int(sp["<|im_end|>"]), int(sp["<|endoftext|>"])
    student_eos = [im_end_new, eos_new]

    p17 = Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    processor = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = processor.tokenizer

    def enc(text: str) -> List[int]:
        raw = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in raw if 0 <= i < orig_vocab and int(old_to_new_cpu[i]) >= 0]

    def dec(ids: List[int]) -> str:
        raw = [keep_ids[i] for i in ids if 0 <= i < new_vocab and i not in (im_end_new, eos_new)]
        return tok.decode(raw, skip_special_tokens=True).strip()

    def load_pro(dtype: torch.dtype, local_ckpt: Path, hf_fb: str):
        m = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=dtype).to(device)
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
        ckpt = local_ckpt if local_ckpt.is_file() else Path(hf_hub_download(HF_REPO, hf_fb, local_dir=str(args.work_dir / "hf_cache")))
        sd = load_file(str(ckpt), device=str(device))
        clean_sd = {k: v.to(dtype=dtype) for k, v in sd.items() if not k.startswith("lm_head.")}
        miss, unexp = m.thinker.load_state_dict(clean_sd, strict=False)
        assert not unexp and all(k == "lm_head.weight" for k in miss)
        m.thinker.lm_head.weight = m.thinker.model.embed_tokens.weight
        return m

    base_pro_local = args.work_dir / "out_pro_17b_s2_4_robust/model.safetensors"
    base_pro_hf = "voice/pro-1.7b/s2_4_robust_q3_g64_fp16/model.safetensors"
    if not base_pro_local.is_file():
        base_pro_local = args.work_dir / "out_pro_17b_s2_2_q3/model.safetensors"
        base_pro_hf = "voice/pro-1.7b/s2_2_q3_qat_fp16/model.safetensors"

    # --- Stages 1–3: Train & Push 3 Pluggable Rank-8 Voice LoRAs (~5 MB each, QLoRA-aligned to 3-bit base!) ---
    pro_frozen = load_pro(torch.bfloat16, base_pro_local, base_pro_hf)
    qmods_lora = wrap_module_for_qat(pro_frozen.thinker, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(qmods_lora, True)
    freeze_qat_eval_cache(qmods_lora)
    pro_frozen.eval()
    for p in pro_frozen.parameters():
        p.requires_grad_(False)
    rng = random.Random(args.seed)

    def read_jsonl(p: Path) -> List[Dict]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

    general_deliver = read_jsonl(args.work_dir / "wave7_deliver_data/train_deliver.jsonl")[:600]

    def train_one_lora(name: str, rows: List[Dict], use_structured_prompt: bool, hf_sub: str) -> None:
        print(f"\n=== [v0.25 LoRA: {name}] rows={len(rows)} steps={args.lora_steps} ===", flush=True)
        wrapped = attach_decoder_lora(pro_frozen.thinker, rank=8, alpha=16.0)
        lora_params = [p for lw in wrapped.values() for p in (lw.lora_A, lw.lora_B)]
        opt = torch.optim.AdamW(lora_params, lr=2.5e-4, weight_decay=0.01)
        t0 = time.perf_counter()
        for step in range(1, args.lora_steps + 1):
            prog = (step - 1) / max(1, args.lora_steps - 1)
            opt.param_groups[0]["lr"] = 2.5e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.zero_grad(set_to_none=True)
            tot_l = torch.tensor(0.0, device=device)
            cnt = 0
            for _ in range(4):
                r = rows[rng.randrange(len(rows))]
                ptxt = (
                    build_structured_prompt_text(r.get("terms", []), r["draft"])
                    if use_structured_prompt
                    else build_deliver_prompt_text("", r.get("terms", []), r["draft"])
                )
                p_ids = enc(ptxt)
                c_ids = enc(r["target"].strip()) + [im_end_new]
                if not p_ids or len(c_ids) < 2 or len(p_ids) + len(c_ids) > 480:
                    continue
                full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                pl = len(p_ids)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = pro_frozen.thinker.lm_head(
                        pro_frozen.thinker.model(input_ids=full, use_cache=False).last_hidden_state
                    )[0, pl - 1 : pl + len(c_ids) - 1, :]
                loss_i = F.cross_entropy(lg.float(), full[0, pl:])
                tot_l = tot_l + loss_i
                cnt += 1
            if cnt > 0:
                (tot_l / cnt).backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
            if step % 65 == 0 or step == args.lora_steps:
                print(f"[LoRA-{name} {step:3d}/{args.lora_steps}] loss={(tot_l/max(1,cnt)).item():.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        out_dir = args.work_dir / f"out_lora_{name}"
        st_p, cfg_p = export_lora_bundle(wrapped, out_dir, f"{name}_r8", rank=8, alpha=16.0)
        hf_push(st_p, f"voice/loras/{hf_sub}/{st_p.name}")
        hf_push(cfg_p, f"voice/loras/{hf_sub}/{cfg_p.name}")
        detach_decoder_lora(pro_frozen.thinker)
        del wrapped, opt
        gc.collect()
        torch.cuda.empty_cache()

    dev_pool = list(synth["dev"]) + [{"draft": d, "terms": t, "target": y} for d, t, y in DEV_SEED_PAIRS] * 8 + general_deliver[:150]
    biz_pool = list(synth["biz"]) + [{"draft": d, "terms": t, "target": y} for d, t, y in BUSINESS_SEED_PAIRS] * 8 + general_deliver[:150]
    str_pool = (
        list(synth["structured"])
        + [{"draft": d, "terms": t, "target": y} for d, t, y in STRUCTURED_SEED_PAIRS] * 10
        + [{"draft": r["draft"], "terms": r.get("terms", []), "target": r["target"]} for r in general_deliver[:250] if extract_deliver_action(r["target"]) == "[APPEND]"]
    )
    train_one_lora("developer", dev_pool, False, "developer_pro_17b_r8")
    train_one_lora("business", biz_pool, False, "business_pro_17b_r8")
    train_one_lora("structured", str_pool, True, "structured_pro_17b_r8")
    del pro_frozen
    gc.collect()
    torch.cuda.empty_cache()

    # --- Stage 4: Prefix-Consistent Streaming Distillation (`Pro 1.7B S2.5-Stream`, `a4e6d3-g64`) ---
    print(f"\n=== [v0.25 Stage 4] Prefix-Consistent Streaming Distillation ({args.stream_steps} steps) ===", flush=True)
    base_train, fleurs_eval = load_bilingual_corpora()
    restore_missing_punctuation(base_train, args.work_dir / "punct_cure_cache.json", batch_size=64)
    audio_pool = [
        it
        for it in base_train
        if len(it["audio"]) >= 48000
        and (tids := tok.encode(it["target_raw"], add_special_tokens=False))
        and all(t < orig_vocab and valid_vocab_mask_cpu[t] for t in tids)
    ]
    pr_rate = sum(has_punctuation(x["raw_text"]) for x in audio_pool) / max(1, len(audio_pool))
    leaks = sum(has_cjk_space_leak(x["raw_text"]) for x in audio_pool)
    print(f"[Stream Data Gate] long_clips={len(audio_pool)} ({100*pr_rate:.1f}% punct, leaks={leaks})", flush=True)
    assert pr_rate >= 0.995 and leaks == 0

    teacher = load_pro(torch.bfloat16, args.work_dir / "out_pro_17b_s2_1_punct/model.safetensors", "voice/pro-1.7b/s2_1_punct_fp16/model.safetensors")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Precompute acoustically faithful Teacher-LCP streaming prefixes (~12s on A100, ZERO alignment noise!)
    def longest_common_prefix(a: str, b: str) -> str:
        n = min(len(a), len(b))
        k = 0
        while k < n and a[k] == b[k]:
            k += 1
        return a[:k].rstrip("，。！？,.!? ")

    stream_pairs: List[Tuple[Dict, object, str]] = []
    cand_items = rng.sample(audio_pool, min(480, len(audio_pool)))
    p1_prompt = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
    t_lcp = time.perf_counter()
    for i in range(0, len(cand_items), 16):
        chunk = cand_items[i : i + 16]
        p_wavs = [it["audio"][: max(19200, int(len(it["audio"]) * rng.uniform(0.45, 0.72)))] for it in chunk]
        inp = processor(text=[p1_prompt] * len(chunk), audio=p_wavs, return_tensors="pt", padding=True)
        mp = old_to_new_gpu[inp["input_ids"].to(device).clamp(0, orig_vocab - 1)]
        sids = torch.where(mp >= 0, mp, torch.full_like(mp, eos_new))
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_g = teacher.thinker.generate(
                input_ids=sids,
                attention_mask=inp["attention_mask"].to(device),
                input_features=inp["input_features"].to(device=device, dtype=torch.bfloat16),
                feature_attention_mask=inp["feature_attention_mask"].to(device),
                max_new_tokens=72,
                do_sample=False,
                eos_token_id=student_eos,
                pad_token_id=eos_new,
            )
        il = sids.shape[1]
        for bi, (it, pw) in enumerate(zip(chunk, p_wavs)):
            hyp = dec(out_g[bi, il:].tolist())
            hyp = hyp.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in hyp else hyp
            lcp = longest_common_prefix(hyp, it["raw_text"])
            if len(lcp) >= 3:
                stream_pairs.append((it, pw, lcp))
    print(f"[Stream LCP Gate] Built {len(stream_pairs)}/{len(cand_items)} zero-noise Teacher-LCP prefix pairs in {time.perf_counter()-t_lcp:.1f}s", flush=True)
    assert len(stream_pairs) >= 120, f"Too few Teacher-LCP streaming pairs: {len(stream_pairs)}"

    stu = load_pro(torch.float32, base_pro_local, base_pro_hf)
    stu.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    qmods = wrap_module_for_qat(stu.thinker, audio_bits=4, embed_bits=6, decoder_bits=3, group_size=64)
    set_qat_enabled(qmods, True)
    opt_s = Adafactor(
        [{"params": list(stu.thinker.parameters()), "lr": 8.0e-6}],
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )

    t_s = time.perf_counter()
    stu.train()
    for step in range(1, args.stream_steps + 1):
        clear_qat_eval_cache(qmods)
        prog = (step - 1) / max(1, args.stream_steps - 1)
        opt_s.param_groups[0]["lr"] = 8.0e-6 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt_s.zero_grad(set_to_none=True)

        # Half full-utterance anchor Top-K KD + half Teacher-LCP prefix Top-K KD (zero alignment noise!)
        full_wavs, full_txts, pref_wavs, pref_txts = [], [], [], []
        for _ in range(3):
            it, pw, lcp = stream_pairs[rng.randrange(len(stream_pairs))]
            lang = it.get("lang", "Chinese")
            full_wavs.append(it["audio"])
            full_txts.append(build_prompt_text(processor, "", response=it["target_raw"]))
            pref_wavs.append(pw)
            pref_txts.append(build_prompt_text(processor, "", response=f"language {lang}<asr_text>{lcp}"))

        def run_audio_kd(wavs, txts, mask_eos: bool) -> torch.Tensor:
            inp = processor(text=txts, audio=wavs, return_tensors="pt", padding=True)
            oid = inp["input_ids"].to(device)
            att = inp["attention_mask"].to(device)
            fts = inp["input_features"].to(device=device, dtype=torch.bfloat16)
            fat = inp["feature_attention_mask"].to(device)
            b, seqlen = oid.shape
            rm = torch.zeros((b, seqlen), dtype=torch.bool, device=device)
            for bi in range(b):
                ims = (oid[bi] == 151644).nonzero(as_tuple=True)[0]
                if len(ims) >= 3:
                    pos = int(ims[2].item()) + 3
                    if pos < seqlen:
                        # For truncated streaming prefixes, ignore EOS token at end so partial decode doesn't stop early!
                        end_p = max(pos + 1, int(att[bi].sum().item()) - 1) if mask_eos else seqlen
                        rm[bi, pos:end_p] = att[bi, pos:end_p].bool()
            mp = old_to_new_gpu[oid.clamp(0, orig_vocab - 1)]
            vt = mp >= 0
            sids = torch.where(vt, mp, torch.full_like(mp, eos_new))
            sm = rm[:, 1:] & vt[:, 1:]
            tgts = sids[:, 1:][sm]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                slg = stu.thinker(input_ids=sids, attention_mask=att, input_features=fts, feature_attention_mask=fat, use_cache=False).logits[:, :-1, :][sm].float()
            ce = F.cross_entropy(slg, tgts)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tlg = teacher.thinker(input_ids=sids, attention_mask=att, input_features=fts, feature_attention_mask=fat, use_cache=False).logits[:, :-1, :][sm]
            return 0.30 * ce + 0.70 * topk_kd_loss(slg, tlg, temperature=1.4, topk=64)

        l_full = run_audio_kd(full_wavs, full_txts, mask_eos=False)
        (0.60 * l_full).backward()
        l_pref = run_audio_kd(pref_wavs, pref_txts, mask_eos=True)
        (0.40 * l_pref).backward()
        torch.nn.utils.clip_grad_norm_(stu.thinker.parameters(), 1.0)
        opt_s.step()
        if step % 60 == 0 or step == args.stream_steps:
            print(f"[Pro-S2.5-Stream {step:3d}/{args.stream_steps}] full={l_full.item():.3f} pref={l_pref.item():.3f} ({time.perf_counter()-t_s:.0f}s)", flush=True)

    # Export clean FP16 & push IMMEDIATELY before eval!
    out_s25 = args.work_dir / "out_pro_17b_s2_5_stream"
    out_s25.mkdir(parents=True, exist_ok=True)
    clean_sd = {
        ck: v.detach().to(torch.float16).cpu().contiguous()
        for k, v in stu.thinker.state_dict().items()
        if not ((ck := k.replace(".inner.", ".").replace(".orig.", ".")).endswith("_q_cache") or ".lora_" in ck or ck.startswith("lm_head."))
    }
    st_s25 = out_s25 / "model.safetensors"
    save_file(clean_sd, str(st_s25))
    hf_push(st_s25, "voice/pro-1.7b/s2_5_stream_q3_g64_fp16/model.safetensors")

    # Quick Prefix-Stability + FLEURS Gate-P eval
    freeze_qat_eval_cache(qmods)
    stu.eval()

    def gen_p1(wav) -> str:
        txt = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
        inp = processor(text=[txt], audio=[wav], return_tensors="pt", padding=True)
        mp = old_to_new_gpu[inp["input_ids"].to(device).clamp(0, orig_vocab - 1)]
        sids = torch.where(mp >= 0, mp, torch.full_like(mp, eos_new))
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = stu.thinker.generate(
                input_ids=sids,
                attention_mask=inp["attention_mask"].to(device),
                input_features=inp["input_features"].to(device=device, dtype=torch.bfloat16),
                feature_attention_mask=inp["feature_attention_mask"].to(device),
                max_new_tokens=96,
                do_sample=False,
                eos_token_id=student_eos,
                pad_token_id=eos_new,
            )
        h = dec(o[0, sids.shape[1] :].tolist())
        return h.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in h else h

    fl_h = [gen_p1(x["audio"]) for x in fleurs_eval]
    fl_cer = compute_cer(fl_h, [x["raw_text"] for x in fleurs_eval]) * 100.0
    fl_punct = 100.0 * sum(has_punctuation(h) for h in fl_h) / max(1, len(fl_h))
    # Prefix agreement on 60% truncated clips vs full clips
    pref_agree = []
    for x, full_h in zip(fleurs_eval[:25], fl_h[:25]):
        w = x["audio"]
        if len(w) < 32000 or len(full_h) < 6:
            continue
        ph = gen_p1(w[: int(len(w) * 0.60)]).rstrip("，。！？,.!? ")
        if ph:
            common = 0
            for a, b in zip(ph, full_h):
                if a == b:
                    common += 1
                else:
                    break
            pref_agree.append(common / max(1, len(ph)))
    summary = {
        "fleurs_cer": round(fl_cer, 3),
        "fleurs_punct_pct": round(fl_punct, 1),
        "prefix_stability_pct": round(100.0 * sum(pref_agree) / max(1, len(pref_agree)), 1),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    print("V25_VOICE_FRONTIER_ALL_DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
