#import "figures.typ": fig-architecture, fig-evolution-and-pareto, fig-scaling-and-transfer, fig-qat-and-heads

#let h10k-t2-acc = "84.58"
#let h10k-t2-hit3 = "90.32"
#let h10k-t2-hit5 = "91.05"
#let h10k-t2-mrr = "0.8762"
#let h10k-t2-p50 = "260.7"
#let h10k-t2-esc = "33.5"

#set document(
  title: "Chime: High-Accuracy On-Device Neural Pinyin Input via Bayesian Beam Search, Self-Normalizing 12-Layer Distillation, and Sub-500 MB Two-Tier Reranking",
  author: "Tian Chen",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.76in, bottom: 0.78in, left: 0.68in, right: 0.68in),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 7.7pt, fill: rgb("#71717a"))
      Chime: On-Device Neural Pinyin Input via Self-Normalizing 12-Layer Distillation & Sub-500 MB Two-Tier Reranking
      #h(1fr)
      Preprint (v3) · 2026
    ]
  },
  numbering: "1",
)

#set text(
  font: ("New Computer Modern", "Noto Serif CJK SC", "Songti SC"),
  size: 9.4pt,
  lang: "en",
)

#show regex("[\p{scx=Han}，。！？；：、《》（）【】]+"): set text(
  font: ("Noto Serif CJK SC", "Songti SC"),
  size: 0.90em,
)
#show raw: set text(
  font: ("PT Mono", "JetBrains Mono NL", "DejaVu Sans Mono"),
  size: 0.90em,
)
#show "—": it => sym.wj + it

#set par(
  justify: true,
  leading: 0.53em,
  spacing: 0.68em,
)

#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")

#show heading.where(level: 1): it => block(above: 1.32em, below: 0.52em, sticky: true)[
  #set par(justify: false, leading: 0.42em)
  #set text(size: 11.8pt, weight: "bold", hyphenate: false)
  #it
]
#show heading.where(level: 2): it => block(above: 1.06em, below: 0.42em, sticky: true)[
  #set par(justify: false, leading: 0.42em)
  #set text(size: 10.3pt, weight: "bold", hyphenate: false)
  #it
]
#show heading.where(level: 3): it => block(above: 0.84em, below: 0.34em, sticky: true)[
  #set par(justify: false, leading: 0.42em)
  #set text(size: 9.5pt, weight: "bold", style: "italic", hyphenate: false)
  #it
]

#show table: set text(size: 7.9pt)
#show table: set par(justify: false, leading: 0.43em)

#show figure.caption: it => context [
  #set text(size: 8.2pt)
  #set par(justify: true, leading: 0.46em)
  *#it.supplement #it.counter.display():* #it.body
]

#let toprule = table.hline(stroke: 0.85pt + black)
#let midrule = table.hline(stroke: 0.45pt + rgb("#3f3f46"))
#let bottomrule = table.hline(stroke: 0.85pt + black)

#let prop-box(label, body) = block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: (left: 2.2pt + rgb("#0f4c5c"), rest: 0.4pt + rgb("#cbd5e1")),
  inset: (x: 8pt, y: 5.5pt),
  radius: (right: 3pt),
)[
  *#label.* #emph[#body]
]

// ─── Title & Abstract (Full-Width Span) ───
#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #align(center)[
    #block(width: 97%)[
      #set par(justify: false, leading: 0.42em)
      #set text(hyphenate: false)
      #text(size: 13.4pt, weight: "bold")[
        Chime: High-Accuracy On-Device Neural Pinyin Input via\
        Bayesian Beam Search, Self-Normalizing 12-Layer Distillation,\
        and Sub-500 MB Two-Tier Reranking
      ]
      #v(6pt)
      #text(size: 10.1pt, weight: "semibold")[Tian Chen]
      #v(2pt)
      #text(size: 8.6pt, fill: rgb("#52525b"))[
        Independent Systems & Machine Learning Research · `tyr.chen@gmail.com` · #link("https://github.com/tyrchen/chime")[`github.com/tyrchen/chime`]
      ]
    ]
  ]
  #v(7.5pt)
  #align(center)[
    #block(
      width: 95%,
      fill: rgb("#fafafa"),
      stroke: 0.5pt + rgb("#e4e4e7"),
      radius: 4pt,
      inset: (x: 12.5pt, y: 8.5pt),
    )[
      #align(center)[#text(size: 9.3pt, weight: "bold")[Abstract]]
      #v(2.5pt)
      #set par(justify: true, leading: 0.48em)
      #set text(size: 8.55pt)
      Deploying Large Language Models (LLMs) inside client-side Chinese Pinyin Input Method Editors (IMEs) exposes a sharp systems trilemma across keystroke latency, resident memory ($<= 160$ MB default bundle, 100% offline), and open-domain whole-sentence accuracy. Earlier hybrid systems that restrict neural models to reranking a statistical Stage-1 lattice saturate at 71.39% blind holdout, whereas our prior 18-layer `BI-18L` student (`v0.16`, 190.3 MB) required an optional 2.27 GB `Qwen3-4B` Tier-2 reranker to reach 94.36%. We present *Chime* (`v0.17`), an open-source Rust and Swift 6 macOS IME running natively on Apple Silicon Metal (`mlx-rs`) that advances every axis of this Pareto frontier simultaneously. First, *Route A Bayesian Pinyin-Constrained Beam Search* pairs exact BPE marginalization (`logaddexp`), Dual-Proposal fusion, localized surprisal-spike typo rescue, and a lossless transition-indexed `RouteABeamCache` with a native Metal *Self-Normalizing LM Head (`SNLM`)* that gathers only the $M$ trie-legal candidate rows from `embed_tokens`, bypassing full 36,864-vocabulary projections and `logsumexp`. Second, *Two-Parent Born-Again 12-Layer Distillation + Same-Basin `SOUP-50`* compresses Tier-1 from 18 layers (190.3 MB) to *12 layers (139.6 MB, $-26.6\%$)* while lifting solo blind holdout by *+1.48* points to *93.76%* (`91.25% Hit@5` on 10,000 blind sentences, `13.1 ms/keystroke p50`, `4.3×` faster `p99`). Third, *Sub-500 MB 4-bit QAT Tier-2 (`14B-BI-16L`, 481.3 MB)* distills `Qwen3-14B-Base` into a 16-layer `44.7K`-vocab student whose Group-64 Affine QAT collapses the 4-bit quantization gap 20× (`0.0986` $arrow.r$ *0.0049 nats*), matching `2.27 GB 4B` at *94.36%* blind holdout (*higher MRR 0.9543*, *96.26%* Dev-1258, *36% faster p50* at `93.4 ms`, only `14.8%` escalation) in *4.7× less memory* with 5-minute idle eviction. Fourth, reusing Tier-1's 12L hidden state asynchronously powers an *8.3 MB 4-bit `EAGLE-1L` Ghost Tab head* (`80.36%` Top-5 agreement, `+28.5%` over parallel Medusa heads) and a *1.1 MB `SmartPunctHead`* (`< 0.2 ms`, 7-class punctuation)—keeping the full Apple-notarized `.pkg` at *154 MB* ($-38$ MB vs. `v0.16`). Finally, we report controlled negative and exploratory findings (Beam-DPO, non-autoregressive Pinyin Bi-Encoder, and a `4.85 ms` 14B-distilled Bidirectional Listwise Judge rescuing `32.6%` of residual Tier-1 errors).
    ]
  ]
  #v(4pt)
]

#show: rest => columns(2, gutter: 0.24in, rest)

= Introduction

Every sentence composed on a desktop or mobile device passes through an Input Method Editor (IME). For Chinese Pinyin-to-Character (P2C) conversion, an IME must solve a real-time noisy-channel inference problem @chen2000new @jia2014joint under extreme domain diversity: full Pinyin, initial-letter abbreviations (`wsm` $arrow.r$ 为什么), three Shuangpin layouts (including omitted trailing/medial finals), regional phonetic mergers (`z`/`zh`, `in`/`ing`), QWERTY motor slips (`shaung` $arrow.r$ `shuang`), unswitched English code-switching (`macOS`, `Cloudflare`), and classical literature.

Bridging modern Large Language Models (LLMs) with OS-resident input methods exposes a four-way *Latency–Memory–Accuracy–Assistance* challenge:

1. *Stage-1 Recall Ceiling in Rerank-Only Designs*: Pairing a sub-millisecond `mmap` word lattice with a compact neural rescorer (our earlier Chime `v0.8` 6-layer 64 MB design) achieves sub-3 ms GPU reranking, yet saturates at *71.39%* on unseen whole sentences because Stage-1 #box[$n$-gram] beam search prunes long-range contextually correct character paths before the neural model ever sees them.
2. *Weak Sample Efficiency of End-to-End P2C Generation*: Recent generative IMEs @tan2022exploring @ding2023geneinput @gui2025attninput @shan2026huoziime feed raw Pinyin prefixes directly into an LLM to generate Chinese text. At client-side scales ($approx 0.2$–$0.3$B), forcing one model to jointly memorize phonetic mappings, Shuangpin layouts, QWERTY typos, and open-domain semantics yields poor convergence and breaks zero-shot transfer whenever a user switches keyboard schemes or types novel bilingual terms.
3. *Full-Vocab Softmax & Gigabytes-Scale Escalation Overhead*: Even with exact Bayesian Route A decoding, our prior `v0.16` `BI-18L` student (190.3 MB) spent substantial Metal compute projecting every beam step across all 36,864 logits + `logsumexp`, and required a *2.27 GB* `Qwen3-4B` Tier-2 model to break past `92.28%` to `94.36%` blind holdout—prohibitive for 16 GB laptops.
4. *Zero-Blocking Predictive Assistance*: Modern writing workflows increasingly expect post-commit phrase continuation and automatic punctuation (`？`/`！`/`，`/`。`), yet running separate autoregressive models on the keystroke thread causes visible cursor jitter.

In this paper, we present *Chime* (`v0.17`), an open-source, 100% offline macOS IME written in Rust and Swift 6 on Apple Silicon Unified Memory @hannun2023mlx (@fig-arch). Chime resolves all four tensions simultaneously, shrinking the entire Apple-notarized `.pkg` from 192 MB (`v0.16`) to *154 MB* while delivering faster decoding, higher solo accuracy, a *sub-500 MB* Tier-2 that ties 2.27 GB 4B, and zero-blocking shared-state predictive heads.

#figure(
  fig-architecture(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    End-to-end architecture of *Chime* (`v0.17`). A $< 0.8$ ms zero-copy `CHIMED02` Fast Path emits instant Frame-0 candidates and Stage-1 proposals $cal(P)_1$. In the background on Apple Silicon Metal, Tier-1 executes exact Bayesian Route A beam search on a *139.6 MB* `BI-12L SOUP-50` student accelerated by a native Metal *Self-Normalizing LM Head (`SNLM`)* sparse row gather, lossless `RouteABeamCache`, and 12L SNLM-anchored Multi-LoRA sidecars (`4.14 MB`). Sharing Tier-1's final hidden state $h_t$, lowest-priority async heads run `EAGLE-1L` Ghost Tab (`8.3 MB`) and `SmartPunctHead` (`1.1 MB`), while an optional *481.3 MB* `14B-BI-16L` 4-bit QAT Tier-2 escalates only 14.8% of uncertain queries ($s_1 - s_2 < 2.2$) with a `{的, 地, 得}` grammatical guard and 5-minute idle eviction.
  ],
) <fig-arch>

Our main contributions are sixfold:
- *Bayesian Route A Beam Search with Native Metal `SNLM` Sparse Gathering & Lossless Caching (§3)*: We factorize P2C into $log P_"LM"(Y | C) + log P_"channel"(X | Y)$ over `TokenPinyinIndex` with exact BPE `logaddexp`, Dual-Proposal fusion, surprisal-spike typo rescue, transition-indexed `RouteABeamCache`, and a self-normalized output head that gathers only the $M$ trie-legal candidate rows—cutting full-sentence latency `~30%` (`13.1 ms/keystroke p50`).
- *Two-Parent Born-Again 12-Layer Distillation & Same-Basin `SOUP-50` (§4)*: Pruning `BI-18L` to 12 layers (`139.6 MB`, $-26.6\%$) via `18L` $arrow.r$ `12L` Born-Again distillation @furlanello2018born + online `Qwen3-14B-Base` $arrow.r$ `12L` distillation + 50/50 shared-basin weight merging (`SOUP-50`) lifts solo Blind Holdout-1010 by *+1.48* points (`92.28%` $arrow.r$ *93.76%*) and Blind Holdout-10K `Hit@5` to *91.25%* (beating `v0.16 + 2.27 GB 4B`'s `91.05%` at `4.3×` faster `p99`).
- *Controlled Negative & Exploratory Analysis (§4.3)*: Beyond proving the `0.32B` single-pass PTQ ceiling (H1–H3), we evaluate Beam-DPO @rafailov2023dpo on `SOUP-50`, an 8-layer non-autoregressive Pinyin Bi-Encoder (`49.02%` EM, revealing a $10 times$ data requirement), and an 8-layer 14B-distilled Bidirectional Listwise Judge (`4.85 ms`, rescuing *32.6%* of real `SOUP-50` Dev errors at `0.11%` regression).
- *12-Layer SNLM-Anchored Rank-Stacked `.imepack` Multi-LoRA Cartridges (§5)*: Co-mounting `pack.imedict` with 12L SNLM-anchored Rank-8 `LoRA`s (`4.14 MB`, $-33\%$) combines *7.60×* Rank-Stacked GEMM speedup with `-0.487 nats` classical and `-0.089 nats` developer NLL reductions while preserving `SNLM` log-partition calibration.
- *Sub-500 MB `14B-BI-16L` 4-bit QAT Tier-2 Matching `2.27 GB 4B` (§6.1)*: Distilling `Qwen3-14B-Base` into a 16-layer `44.7K`-vocab student with two-phase BF16 $arrow.r$ Group-64 Affine QAT @jacob2018quantization collapses the 4-bit KL gap *20×* (`0.0986` $arrow.r$ *0.0049 nats*) in *481.3 MB* ($4.7 times$ smaller than `4B`, $40\%$ smaller than `1.7B`), tying `2.27 GB 4B` at *94.36%* Blind Holdout-1010 with *higher MRR (0.9543)*, *96.26%* Dev-1258, and *36% faster p50* (`93.4 ms`).
- *Zero-Blocking Shared-State `EAGLE-1L` Ghost Tab & `SmartPunctHead` (§6.2)*: Conditioning a single 4-bit Qwen3 transformer layer (`8.27 MB`, @li2024eagle) on Tier-1's cached hidden state achieves *80.36% Top-5* agreement (`+28.5%` over parallel bottleneck heads), paired with a *1.06 MB* 7-class punctuation MLP (`73.95%` `？` F1, `< 0.2 ms`), both preempted instantaneously on any new keystroke.

= Related Work

*Statistical and Graph-Based P2C Decoding.* Classical Pinyin engines model conversion via Viterbi search over word lattices backed by #box[$n$-grams] @chen2000new and double-array tries @yoshinaga1992double. @jia2014joint unified QWERTY typo recovery with lattice P2C. While sub-millisecond, finite-order #box[$n$-grams] fail on long-distance homophones and spoken-register syntax.

*Neural and Generative LLM Input Methods.* @zhang2019open introduced open-vocabulary neural P2C and @xu2022pert pre-trained `PERT` directly on Pinyin sequences. Generative LLM prototypes—including adapted Chinese GPT @tan2022exploring, `GeneInput` @ding2023geneinput, RWKV-based `AttnInput` @gui2025attninput, and personalized `HuoziIME` @shan2026huoziime—map Pinyin to characters via end-to-end conditional generation. Chime instead keeps phonetic, typo, and Shuangpin structure inside a deterministic Bayesian channel and constrains a standard causal LLM (`Qwen3` @yang2025qwen3) directly via syllable-synchronous beam search, preserving zero-shot transfer across input schemes without retraining.

*Self-Normalizing LMs, Compression, QAT & Weight Merging.* Self-Normalizing Neural LMs @devlin2014fast @andreas2015when penalize log-partition variance so unnormalized dot products approximate exact log-probabilities without full-vocabulary softmax—a natural fit for constrained IME decoding where only $M << |V|$ syllable-legal tokens are valid per step. Layer pruning via Block Influence (`ShortGPT` @men2024shortgpt), knowledge distillation @hinton2015distilling @jiao2020tinybert, Born-Again networks @furlanello2018born, post-training quantization @frantar2023gptq @lin2024awq @dettmers2023qlora, Quantization-Aware Training @jacob2018quantization, and linear weight averaging (`Model Soups` @wortsman2022modelsoups) reduce edge cost. Chime shows that *combining* Born-Again pruning, `SNLM`, Group-64 Affine QAT, and same-basin `SOUP-50` breaks past single-pass distillation plateaus at both 12-layer Tier-1 and 16-layer Tier-2 scales.

*Multi-LoRA Serving, Cascades & Speculative Feature Heads.* Cloud multi-adapter systems (`S-LoRA` @sheng2024slora, `PLoRA` @zhang2024plora) serve per-tenant adapters across batches, whereas Chime fuses concurrent adapters for one user stream on unified memory. LLM cascading (`FrugalGPT` @chen2023frugalgpt) routes uncertain queries to stronger models; Chime adapts confidence-gated cascading to client-side IMEs via single-pass batched scoring and compresses the Tier-2 reranker under 500 MB. Finally, `EAGLE` @li2024eagle showed that predicting next-step representations from fused `(token_embed, hidden_state)` dramatically outperforms independent parallel heads; Chime adapts this insight to *asynchronous post-commit Ghost Tab completion* sharing the IME backbone's hidden state.

= Bayesian Pinyin-Constrained Beam Search & Native `SNLM`

== Exact Noisy-Channel Factorization

Given an ASCII keystroke stream $X = k_(1:n)$, sliding left document context $C$ (up to 96 characters), and active host application $a$, Chime solves the exact noisy-channel MAP objective:
$ Y^* = arg max_(Y) [& log P_"LM" (Y | C, a) + log P_"channel" (X | Y) \ & + lambda_"cls" log P_"eos" (Y | C) ] $ <eq-bayes>
where $log P_"LM" (Y | C, a)$ is evaluated autoregressively by the Tier-1 causal Transformer, $log P_"channel" (X | Y) <= 0$ is a deterministic phonetic-keystroke channel cost (`0.0` for exact canonical full/Shuangpin matches; calibrated negative log-penalties for fuzzy mergers, omitted Shuangpin finals, initial-letter abbreviations, and 4 QWERTY motor-typo operators), and $lambda_"cls" = 0.25$ adds optional right-boundary utterance closure in `ClosedSentence` mode.

This factorization cleanly decouples *language modeling* from *input mechanics*: supporting omitted-final Shuangpin across Xiaohe, Ziranma, and Microsoft layouts, adding bilingual developer terms, or refining QWERTY transposition costs requires zero model retraining—every change takes effect immediately via `TokenPinyinIndex`.

== Syllable-Synchronous Trie, Exact BPE Marginalization & Dual-Proposal Fusion

At startup, Chime compiles the 36,864-token vocabulary into `TokenPinyinIndex`, mapping every Chinese character, multi-character BPE token, and curated English word to its valid Pinyin/Shuangpin byte-span transitions $e = (v, Delta b, c_"chan")$. Route A organizes beam hypotheses into byte-position buckets `buckets[0..=n]`:

1. *Lazy Per-Beam KV Advancement & Heterogeneous Step Batching*: Each hypothesis stores `(parent_kv, pending_token)` and advances its KV-cache lazily only if it survives bucket pruning ($B = 8$ offline, $B = 6$ live). Surviving beams at byte offset $p$ are batched into a single Metal forward pass via compact single-barrier sub-KV gathering.
2. *Exact BPE Marginalization (`logaddexp`)*: Because a multi-character surface such as `为什么` can be tokenized either as one BPE piece or as `为 + 什么`, keeping only the Viterbi tokenization systematically penalizes multi-piece paths. Whenever two hypotheses at byte position $p$ emit the identical UTF-8 surface $Y$, Route A merges them via exact probability-space marginalization:
$ log P_"LM" (Y | C) arrow.l "logaddexp"( & log P_"LM"^((1)) (Y | C), \ & log P_"LM"^((2)) (Y | C) ) $ <eq-marginal>
while retaining the highest-scoring canonical tokenization's KV state for downstream continuation.
3. *Early-Sentence Funnel & Surprisal-Spike Rescue*: Ambiguity peaks in the first 6–8 keystrokes before syntactic constraints crystallize. Route A widens the beam by $3 times$ (capped at $18$) during early positions $p <= "clamp"(n/4, 6, 8)$. Moreover, each hypothesis tracks its worst single-step local surprisal spike $s_"spike" = max_(t > 0) (-log P_"LM" (y_t | C, y_(<t)))$. If the winning path exhibits $s_"spike" > 9.8$ nats on a canonical Chinese input (indicating a fluent sentence containing a hidden legal-syllable typo such as `hucihou` $arrow.r$ `huichou`), Chime triggers localized typo rescue and adaptive beam re-expansion around the spike span.
4. *Dual-Proposal Exact Scoring & Session Entity Prior*: Stage-1's $< 0.8$ ms `CHIMED02` lattice (19.7 MB `mmap`) simultaneously produces Frame-0 instant candidates and Stage-1 proposals $cal(P)_1$. Any aligned full-span proposal from $cal(P)_1$ not already in Route A's beam is rescored under the *exact same* Bayesian objective (@eq-bayes) in a single batched pass. A lightweight left-context Cache-LM prior (`+1.10` per repeated non-function entity in $C$, capped at `+2.00`) plus session-level entity memory preserves discourse consistency.

== Native Metal `SNLM` Sparse Candidate Gathering

In standard causal LLM decoding, computing next-token log-probabilities requires projecting the final hidden state $bold(h)_t in bb(R)^d$ ($d = 1024$) against the entire tied vocabulary matrix $bold(E) in bb(R)^(|V| times d)$ ($|V| = 36,864$) followed by a full-vocabulary `logsumexp` reduction:
$ log P_theta (y | bold(h)_t) &= bold(h)_t^top bold(e)_y - log Z_theta (bold(h)_t), \ Z_theta (bold(h)_t) &= sum_(v=1)^(|V|) exp(bold(h)_t^top bold(e)_v) $
Yet in syllable-constrained Route A beam search, at any byte offset $p$ only $M$ trie-legal tokens $cal(V)_p subset.eq V$ (typically $M in [8, 180] << 36,864$) match the upcoming Pinyin prefix! Computing 36,684 unused logits solely to evaluate $log Z_theta (bold(h)_t)$ wastes memory bandwidth on Apple Silicon Metal.

By training Tier-1 with a *Self-Normalizing LM Head (`SNLM`)* objective @devlin2014fast @andreas2015when that anchors $log Z_theta (bold(h)_t) approx c_Z$ ($c_Z = 12.5219$, achieved standard deviation $sigma(log Z) = 0.1323$), Chime's native Rust Metal backend (`mlx_backend.rs`) replaces the full `lm_head` matmul and `logsumexp` with a *sparse candidate row gather*:
$ log hat(P)_theta (y | bold(h)_t) = bold(h)_t^top bold(E)_(cal(V)_p)[y] - c_Z, quad y in cal(V)_p $ <eq-snlm>
Specifically, Chime unions the legal candidate IDs across all active beams at offset $p$ into a deduplicated index vector $cal(U)_p$ ($|cal(U)_p| approx 40$–$250$), gathers only those rows from the 8-bit quantized `embed_tokens` table, dequantizes *solely* the gathered slice on Metal, and performs a tiny `[B, d] × [|U_p|, d]^T` dot product—eliminating `> 99%` of output-head FLOPs and bandwidth. Combined with 12-layer pruning, this reduces per-keystroke incremental `p50` latency to *13.1 ms* and cuts full-sentence blind holdout `p50` from `148.7 ms` (`v0.15.5` 18L) to *91.9 ms* (`-38.2%`).

== Lossless Transition-Indexed Incremental Beam Cache

During interactive typing, a user appends or backspaces one keystroke at a time ($k_(1:m) arrow.r k_(1:m+1)$). Naively caching `buckets[1..=reuse_until]` and resuming search from `reuse_until` introduces a subtle bug we uncovered during `v0.15.4` error forensics:

#prop-box("Proposition 1 (Cross-Boundary Edge Loss in Bucket Caching)")[
  Let a multi-character token edge $e = (v, Delta b)$ start at byte position $p < r = "reuse_until"$ and terminate at $q = p + Delta b >= r$. If incremental caching restores only `buckets[1..=r]` and skips expansion of positions $0..r$, every multi-character word spanning the prefix boundary $[p, q)$ is permanently dropped from the search space.
]

For example, when typing `feikuaidipaoxiang...` after a shared 6-byte prefix, `feikuai` (`0..7`) starts at `0 < 6` and ends at `7 >= 6`, causing a naive bucket cache to miss 飞快 entirely. Chime resolves Proposition 1 with a *lossless transition-indexed `RouteABeamCache`*: (i) caching activates strictly under monotonic append/backspace prefix relations; (ii) every `BeamHyp` records its originating byte offset `src_pos`; and (iii) only *pruned* active hypotheses ($<= B$ per bucket) archive their outgoing transitions into `saved_outgoing[src_pos]`. On prefix reuse up to $r$, Chime replays all `saved_outgoing[p]` with $p < r$ and destination $q >= r$ into `buckets[q]`—guaranteeing *bit-identical* beam search to cold decoding.

= Self-Normalizing 12-Layer Distillation, Same-Basin Soup & Negative Results

== From 6L Reranker to `BI-18L` (`v0.13`–`v0.16`)

Our early architectural trajectory established three structural lessons:
- *`v0.13` (`8L`, 87.8 MB, 36K vocab)*: Switching from Stage-2 reranking (`v0.12`, 75.84% blind holdout) to Route A immediately lifted Blind Holdout-1010 by *+7.82* points (*83.66%*) and Blind Holdout-10K by *+8.86* points (*75.31%*), confirming Stage-1 lattice recall as the primary bottleneck.
- *`v0.14` (`28L`, 256.7 MB, distilled from `Qwen3-14B-Base`)*: Scaling to all 28 layers with load-time fused `qkv_proj` / `gate_up_proj` projections (4.07× Metal speedup) reached *90.00%* Blind-1010 and *79.70%* Blind-10K, but at 256.7 MB and 293.4 ms 10K `p50`.
- *`v0.15` (`BI-18L e8_l4`, 190.3 MB)*: Block-Influence pruning @men2024shortgpt retained 18 layers $cal(I)_18 = \{0..10, 16..21, 27\}$ with 8-bit tied embeddings + 4-bit blocks (`e8_l4`, `group_size=64`), cutting size $-26\%$ and lifting Blind-1010 to *92.28%* after four zero-GPU decoder refinement rounds (`v0.15.5`).

At `v0.16`, controlled negative experiments on `BI-18L` (H1–H3 in @tab-neg) showed that neither end-to-end P2C conditioning (H1), additional single-pass 40M multi-source distillation / FP16 Model Soup (H2), nor upgrading quantization from 4-bit to near-lossless 8-bit (`+135 MB`, H3) broke past `94.4%` Dev / `81.1%` `dev10k_mini` under the `v0.15.2` decoder. That proved `e8_l4` is Pareto-optimal for PTQ and motivated our `v0.17` question: *can progressive Born-Again distillation + native `SNLM` + 4-bit QAT + cross-teacher same-basin merging simultaneously shrink depth from 18L to 12L AND surpass `BI-18L`?*

== Breaking the `BI-18L` Frontier: `BI-12L SOUP-50 + SNLM`

The answer is a decisive *yes*. Starting from our `BI-18L` teacher (post-SNLM and ListNet margin refinement, `val_top1 = 96.5%`), we pruned 6 more redundant middle layers via Block Influence to retain 12 layers $cal(I)_12 = \{0..5, 7, 9, 14..17\}$ (*139.6 MB* in `e8_l4`, $-26.6\%$ vs. `BI-18L`) and trained two complementary students in the *same parameter basin* with a joint distillation + `SNLM` + Group-64 4-bit QAT objective:
$ cal(L)_"SNLM-KD" &= (1 - beta) cal(L)_"CE" + beta cal(L)_"KL" (p_T || p_theta) \ & quad + lambda_Z (log Z_theta (bold(h)) - c_Z)^2 $ <eq-snlm-loss>

1. *Parent A (`18L` $arrow.r$ `12L` Born-Again + SNLM + 4-bit QAT, 8,000 steps)*: Distilling from the domain-calibrated `BI-18L` teacher into 12 layers with QAT yielded ultra-tight log-partition calibration ($sigma(log Z) = 0.1323$, `val_hom = 90.10%`), immediately jumping *+1.28* blind holdout points over its own 18-layer teacher (`92.28%` $arrow.r$ *93.56%*, `Dev = 95.39%`) while cutting `p50` latency from `148.7 ms` to `92.6 ms`!
2. *Parent B (Online `Qwen3-14B-Base` $arrow.r$ `12L` from Parent A, 3,000 steps)*: Continuing from Parent A under an online `Qwen3-14B-Base` teacher pushed `val_hom` to a record *90.76%* (`val_nll = 4.1843`) and hit *100.0%* on blind `science_medical_legal`, `polyphone_context`, `qwerty_typos`, and `shuangpin`. Yet solo Blind-1010 dipped slightly to `93.17%` because `logZ_std` doubled (`0.2574`, introducing mild length-comparison drift across BPE segmentations) and web-centric 14B distillation slightly diluted ListNet-aligned `tech` and colloquial priors.
3. *Same-Basin `SOUP-50` (`50%` Parent A + `50%` Parent B)*: Because Parent B was fine-tuned directly from Parent A in the same optimization basin, linear FP16 weight averaging @wortsman2022modelsoups before `e8_l4` quantization reconciles both teachers' strengths with *zero extra inference cost* (@tab-soup). `SOUP-50` (`snlm_log_z = 12.5219`) reaches *93.76%* solo Blind Holdout-1010 (`947/1010`, `+1.48%` over `BI-18L`), *95.31%* Dev-1258 (`Hit@5 99.05%`, `p50 55.3 ms`), and *82.07%* on Blind Holdout-10K (*`Hit@5` 91.25%*—surpassing `v0.16 + 2.27 GB 4B`'s `91.05%` while cutting `p99` *4.33×* from `3,336 ms` to `769.9 ms`).

#figure(
  table(
    columns: (2.05fr, 0.62fr, 0.72fr, 0.72fr, 0.66fr),
    align: (left, right, right, right, right),
    stroke: none,
    inset: (x: 3.4pt, y: 3.3pt),
    toprule,
    [*Tier-1 `BI-12L` Model Soup & DPO Ablation*], [*Size*], [*Dev-1258*], [*Blind-1010*], [*p50*],
    midrule,
    [`v0.15.5` Baseline (`BI-18L e8_l4`)], [190.3 MB], [95.31%], [92.28%], [148.7 ms],
    [Parent A: `18L` $arrow.r$ `12L` Born-Again (`logZ_std 0.132`)], [139.6 MB], [*95.39%*], [93.56%], [92.6 ms],
    [Parent B: `14B` $arrow.r$ `12L` Online (`logZ_std 0.257`)], [139.6 MB], [94.91%], [93.17%], [*90.5 ms*],
    [`SOUP-35` (65% A + 35% B)], [139.6 MB], [95.23%], [93.56%], [95.0 ms],
    [*`SOUP-50` (50% A + 50% B, shipped `v0.17`)*], [*139.6 MB*], [95.31%], [*93.76%*], [91.9 ms],
    [`SOUP-50` + Beam-DPO (`beta=0.12`, +`16L` T2)], [139.6 MB], [—], [94.16%#super[†]], [94.2 ms],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Same-Basin `BI-12L` Born-Again Soup & Beam-DPO Ablation* (native Rust Metal `chime bench --route-a --beam-width 8`). Merging `18L` $arrow.r$ `12L` (tight `SNLM` calibration) and `14B` $arrow.r$ `12L` (world knowledge) in the shared parameter basin beats both parents and lifts solo Blind-1010 by *+1.48* points over 18-layer `BI-18L` at `-26.6%` footprint. #super[†]Measured with `481 MB 14B-BI-16L` Tier-2 (`94.16%` vs. `94.36%` for clean `SOUP-50` + `16L`).
  ],
) <tab-soup>

== Controlled Negative & Exploratory Results

Rigorous systems ML requires reporting what *failed* alongside what shipped. @tab-neg consolidates both our `v0.16` quantization-ceiling experiments on `BI-18L` (H1–H3) and three `v0.17` architectural probes on `BI-12L` (H4–H6):

#figure(
  table(
    columns: (2.15fr, 0.68fr, 0.80fr, 1.32fr),
    align: (left, right, right, left),
    stroke: none,
    inset: (x: 3.4pt, y: 3.2pt),
    toprule,
    [*Controlled Negative / Exploratory Probe*], [*Size*], [*Key Metric*], [*Diagnosis & Decision*],
    midrule,
    [H1: End-to-end Pinyin$arrow.r$Char `BI-18L` (20M tok)], [190 MB], [#text(fill: rgb("#be123c"))[Regressed]], [Weak scheme/typo transfer; stopped],
    [H2: 40M 6-source 14B Soft-KL + Soup (`BI-18L`)], [190 MB], [94.28% Dev], [Flat vs. 94.44% baseline under PTQ],
    [H3: PTQ sweep (`e8_l4_g32` / `e8_l6` / `mlx8`)], [207–325 MB], [93.7–94.3%], [`+0.0%` Acc\@1 at `+135 MB`; `e8_l4` optimal],
    [H4: On-Policy `14B` Beam-DPO on `SOUP-50`], [140 MB], [92.2% win], [Tech `83.3%`, but chat `-1.4%`; deferred],
    [H5: 8L Non-AR Pinyin Bi-Encoder (120K sent.)], [313 MB], [49.02% EM], [`89.5%` char; memorizes (`loss 0.03`), needs 1M+],
    [H6: 8L `14B` Bidir Listwise Judge (`v2`, 4.85 ms)], [313 / \~95 MB], [*32.6% rescue*], [`99.65%` val, `0.11%` reg; future ultra-light T2],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Controlled Negative & Exploratory Probes across `v0.16`–`v0.17`.* H1–H3 (`BI-18L`, fixed `v0.15.2` decoder) establish `e8_l4` Pareto optimality under single-pass PTQ. H4–H6 (`BI-12L` research suite) diagnose why Beam-DPO was held back, why non-autoregressive Pinyin Bi-Encoders require $10 times$ more unique data, and why a `~95 MB` 4-bit Bidirectional Judge is a high-potential future Tier-2 direction.
  ],
) <tab-neg>

- *H4 (On-Policy `14B` Beam-DPO)*: Fine-tuning `SOUP-50` for 500 steps with DPO @rafailov2023dpo (`beta = 0.12`) on `14B`-preferred vs. Tier-1-confused homophone pairs achieved `92.2%` pairwise win rate and pushed blind `tech_engineering` to *83.33%* (`+3.33%`) and `code_switch_mixed` to *89.83%* (`+1.69%`) when paired with `BI-16L`. However, synthetic single-character substitutions slightly overfit `everyday_chat` (`-1.4%`), yielding `94.16%` overall vs. `94.36%` for clean `SOUP-50`—so we kept clean `SOUP-50` in `v0.17`.
- *H5 (Non-Autoregressive 8-Layer Pinyin Bi-Encoder)*: To test whether a bidirectional syllable encoder could eliminate causal left-to-right myopia in a single non-autoregressive pass, we trained an 8-layer Qwen3-derived bidirectional encoder over 429 Pinyin syllables $arrow.r$ 8,498 Hanzi characters. On 120K sentences (4,500 steps, 6.9 min on A100), it reached *89.46%* character accuracy but only *49.02%* full-sentence exact match (`20%` on myopia probes) as training loss collapsed to `0.03`—proving non-autoregressive phonetic decoding is strongly data-hungry ($>= 1$M unique sentences) compared to Bayesian Route A.
- *H6 (8-Layer `14B`-Distilled Bidirectional Listwise Judge)*: In contrast, training an 8-layer bidirectional listwise cross-encoder (`313 MB` FP16 / `~95 MB` 4-bit) with `Qwen3-14B-Base` listwise teacher supervision on Tier-1 top-$K$ hypotheses achieved *99.65%* validation accuracy, just *0.11%* false-regression rate on Tier-1 wins, and rescued *14/43 (32.6%)* of real `SOUP-50` `dev_suite` errors in *4.85 ms*—marking an exciting sub-100 MB reranker avenue for future releases.

= Rank-Stacked SNLM-Anchored Multi-LoRA `.imepack` Cartridges

To adapt Chime to specialized domains (classical poetry, developer prose, air-gapped personal writing) without duplicating the 139.6 MB base model, `.imepack` v2 cartridges co-mount: (i) `pack.imedict`, a zero-copy `CHIMED02` lexical slice with $O(log C)$ `Tab` continuation chains; (ii) `lora.safetensors`, Rank-8 FP16 adapters across all 7 projections; and (iii) `manifest.json` declaring routing policy (`classical`, `developer`, `always`).

#figure(
  fig-scaling-and-transfer(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *Multi-LoRA Kernel Fusion & Q4-Manifold Alignment.* *(a)* 6-candidate Metal latency (p50, ms) across $K=0..6$ Rank-8 adapters: Rank-Stacked GEMM Fusion + Batched KV-Gather flatten the $O(K)$ launch ramp from 10.74 ms to *1.41 ms* (*7.60× speedup*, $+39.4 thin mu"s"$/adapter). *(b)* Classical validation NLL vs. scale $gamma$: zero-shot mounting of an FP16-trained LoRA onto 4-bit weights overshoots base at $gamma=1.0$ (6.117 vs. 6.041), whereas *Q4-Manifold Aligned LoRA* training directly on dequantized 4-bit weights eliminates overshoot (*−0.301 nats* on 18L; extended to *−0.487 nats* on 12L SNLM-anchored `SOUP-50` in `4.14 MB`).
  ],
) <fig-scaling>

1. *Rank-Stacked GEMM Fusion & Batched KV-Gather*: Pre-transposing and concatenating $K$ mounted adapters along rank $R = 8K$ at mount time collapses sequential per-adapter Metal GEMMs into *two* fused GEMMs per projection:
$ Delta bold(y) = ((bold(x) bold(A)_"cat"^top) circle.tiny bold(g)(C, a)) bold(B)_"cat"^top $ <eq-lora>
cutting $K=6$ adapter latency from 10.74 ms to *1.41 ms* (*7.60× speedup*, @fig-scaling (a)).
2. *Q4-Manifold & `SNLM` Anchoring (12L v2 Packs, `4.14 MB`, $-33\%$)*: Training `LoRA` directly on dequantized runtime weights $hat(bold(W)) = bold(W) + bold(E)_Q$ eliminates zero-shot FP16$arrow.r$INT4 overshoot (@fig-scaling (b)). Crucially, when migrating to our `BI-12L SOUP-50 + SNLM` backbone, unconstrained LoRA fine-tuning can drift $log Z_theta (bold(h))$ away from $c_Z = 12.5219$, breaking sparse candidate calibration. Adding the `SNLM` variance anchor directly into LoRA training preserves `SNLM` calibration while shrinking each adapter by $-33\%$ (`6.2 MB` $arrow.r$ *4.14 MB*) and reducing held-out validation NLL by *−0.487 nats* on classical literature (`5.6989` $arrow.r$ `5.2115`) and *−0.089 nats* on bilingual developer prose (`3.9680` $arrow.r$ `3.8795`, alongside *−0.401 nats* on our air-gapped 815K-char personal essay corpus). Our *Couplet-Aware Simplex Router* projects scales onto $gamma_k <= 0.80, sum_k gamma_k <= 0.90$, preventing written-register superposition drift.

= Sub-500 MB QAT Two-Tier Reranking & Shared-State Predictive Heads

== `14B-BI-16L` 4-bit QAT: Matching `2.27 GB 4B` in `481 MB`

Our error analysis reveals why single-pass batched Tier-2 reranking is uniquely potent for IMEs: *`BI-12L SOUP-50`'s `Hit@5` is already 96.63% on Blind Holdout-1010 and 91.25% on Blind Holdout-10K*—the correct whole sentence is already inside Tier-1's top-5 hypotheses over 91%–96% of the time, needing only stronger world knowledge to rank \#1.

In `v0.16`, mounting an unmodified HuggingFace 4-bit `Qwen3-4B-Base` model (2.27 GB) achieved 94.36% blind holdout, but its 2.27 GB footprint and `147 ms` `p50` latency were heavy for everyday 16 GB MacBooks. In `v0.17`, we replace 2 GB-class rerankers with a purpose-built *`< 500 MB` `14B-BI-16L` 4-bit QAT* student (*481.3 MB*, $4.7 times$ smaller than `4B` and $40\%$ smaller than `805 MB` vocab-pruned `1.7B`):

1. *Architecture & Lossless Vocabulary Pruning*: Starting from `Qwen3-1.7B-Base` (28 layers, 151,936 vocab), we prune 12 redundant middle layers via Block Influence to retain 16 layers $cal(I)_"T2" = \{0..7, 9, 10, 16..20, 27\}$ and prune the vocabulary to a lossless *44,672-token* Chinese-English subset (covering 100% of our BPE merges and punctuation).
2. *Two-Phase Online `14B` Distillation + Group-64 Affine QAT (@fig-qat-heads (a))*: In Phase 1 (steps `1..3200`), we distill online from `Qwen3-14B-Base` in BF16. At step 3,000, the post-training 4-bit quantization gap was substantial: BF16 teacher KL = `0.9024` vs. 4-bit `e4_l4` KL = `1.0010` (*+0.0986 nats* degradation). Entering Phase 2 (steps `3201..4000`) with exact Group-64 4-bit affine Quantization-Aware Training @jacob2018quantization (matching MLX's runtime affine quantizer) collapsed the quantization gap *20×*—from `0.0986` down to *0.0049 nats* (`0.9063` BF16 vs. `0.9112` 4-bit) in just 800 steps!
3. *Calibrated Margin Gating, Linear Fusion & `{的, 地, 得}` Guard*: Tier-2 triggers *if and only if* Tier-1's top-2 score gap falls below a Dev-calibrated threshold:
$ Delta s = s_1 - s_2 < tau quad (tau = 2.2 "default") $ <eq-gate>
When triggered (only *14.8%* of Blind Holdout-1010 and *13.9%* of Dev-1258), Chime runs a pure-Rust BPE tokenizer, prefills $C$ once into a shared `MlxPrefixCache`, evaluates all $K=5$ candidates in a single batched `[5, L_max]` Metal forward pass, and blends log-probabilities linearly:
$ S_"final" (c_i) &= (1 - alpha) ell_"T1" (c_i) + alpha ell_"T2" (c_i) \ & quad + c_"chan" (c_i) + c_"extra" (c_i) $ <eq-blend>
with Dev-calibrated $alpha = 0.45$ (reflecting our stronger `BI-12L SOUP-50` Tier-1 compared to `v0.16`'s $alpha = 0.65$), protected by our `{的, 地, 得}` grammatical guard (preventing web-text particle regressions) and a *5-minute idle auto-unload* timer that reclaims all Tier-2 Metal RAM to 0 MB when not typing.

#figure(
  fig-qat-and-heads(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *Sub-500 MB QAT Tier-2 & Shared-State Predictive Heads.* *(a)* Two-phase online `Qwen3-14B-Base` $arrow.r$ `BI-16L` (481.3 MB) distillation: entering Group-64 4-bit Affine QAT at step 3,201 collapses the BF16-vs-4-bit teacher KL gap *20×* from `+0.0986` down to *0.0049 nats*. *(b)* Reusing Tier-1's final 12L hidden state $h_t$: recurrent `EAGLE-1L` (`8.3 MB`) achieves *80.36% Top-5* agreement (`+28.5%` over 4-head parallel Medusa baseline), while `SmartPunctHead` (`1.1 MB`, `< 0.2 ms`) reaches *96.45%* `NONE` and *73.95%* `？` F1.
  ],
) <fig-qat-heads>

== Zero-Blocking `EAGLE-1L` Ghost Tab & `SmartPunctHead`

Once a user commits a candidate $Y$, Tier-1 has *already computed* the final 12-layer hidden state $bold(h)_t in bb(R)^(1024)$ for the committed context. Chime exploits this free representation to power two post-commit predictive heads at `< 9.4 MB` total disk footprint and *0 ms* impact on active typing:

1. *`EAGLE-1L` Recurrent Ghost Tab (`8.27 MB` 4-bit MLX)*: Rather than independent parallel bottleneck heads (Medusa-style `chime-ghost-head`, 4.0 MB), which achieved only `32.19%` Top-1 / `51.89%` Top-5 agreement on step-1 continuation due to token-to-token feature uncertainty, we follow `EAGLE` @li2024eagle and train a single compact Qwen3 transformer layer ($d = 1024, d_"ff" = 2048$) conditioned on the fused projection $bold(W)_"fc" ["embed"(y_t); bold(h)_t]$ against the frozen `SOUP-50` backbone (3,500 steps), quantized to 4-bit MLX (`8.27 MB`). Recurrent feature conditioning jumps agreement by *+21.3% Top-1* (*53.51%*) and *+28.5% Top-5* (*80.36%*, @fig-qat-heads (b)). At runtime, it decodes up to 4 continuation tokens sharing Tier-1's tied `embed_tokens` under empirically calibrated confidence gates (`p_1 >= 0.12`, `p_step >= 0.20`, `p_avg >= 0.18`) plus repetition/punctuation guards—emitting crisp continuations (e.g., `周末有空的话我们一起` $arrow.r$ `⇥ 出去玩`) while remaining silent on uncertain prefixes.
2. *`SmartPunctHead` (`1.06 MB` FP16, `< 0.2 ms`)*: A 2-layer MLP (`1024` $arrow.r$ `512` $arrow.r$ `7`) predicts `{NONE, ，, 。, ？, ！, 、, ；}` directly from $bold(h)_t$. Importantly, we discovered that formal pre-packed web blocks contained *zero* instances of `？`, `！`, or `；`; training instead on streaming expressive Chinese dialogue + educational prose (`BelleGroup + FineWeb-Edu-Chinese`, 2,500 steps) activated all 7 classes (`NONE 96.45%`, `？ 73.95%`, `， 64.59%`, `。 63.07%`, `、 53.43%`, macro punct F1 `53.97%`, @fig-qat-heads (b)), surfacing high-confidence cues (`你明天下午有空吗` $arrow.r$ `⇥ ？`, `如果明天不下雨的话` $arrow.r$ `⇥ ，`).
3. *Lowest-Priority Async Scheduling & Instant Preemption*: Both heads execute on a lowest-priority post-commit worker hook in `ChimeBridge.swift` (\~12 ms after commit) and check an atomic generation counter so any new keystroke preempts them instantaneously. Each head has an independent toggle in macOS Settings.

= Experiments & Analysis

== Strictly Decontaminated 12,268-Query Evaluation Suite

All measurements run natively in Rust on an Apple M5 Pro (`mlx-rs 0.34`, Metal GPU, single-threaded GPU actor):
- *Dev-1258 (`dev_suite.tsv`)*: 1,258 curated queries across 17 linguistic categories (spoken chat, copula+classifiers, 的/地/得, verbal complements, minimal-pair homophones, polyphones, code-switching, Shuangpin, fuzzy rhymes, QWERTY typos, idioms/poetry).
- *Blind Holdout-1010 (`test_holdout.tsv`)*: 1,010 unseen whole sentences across 16 domains (0% sentence overlap with Dev-1258; all benchmark 5/8-grams excluded from neural training; individual rows never inspected).
- *Blind Holdout-10K (`test_holdout_10k.tsv`)*: 10,000 strictly blind open-domain sentences spanning standalone prose, contextual dialogue, contextual single characters, polyphone heteronyms, and motor typos (plus `dev10k_mini`, a 1,000-row stratified dev split used for fast ablation).

#figure(
  fig-evolution-and-pareto(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *(a)* Longitudinal Top-1 accuracy across Chime generations (`v0.8` $arrow.r$ `v0.17`): adopting Route A (`v0.13`), `BI-18L` (`v0.15`), Two-Tier 4B (`v0.16`), and now *12-layer `SOUP-50 + SNLM` + 481 MB `14B-BI-16L`* (`v0.17`) pushes Dev-1258 to *96.26%* and Blind Holdout-1010 from `71.39%` to *94.36%* (*+22.97* points). *(b)* Blind-1010 Pareto frontier (Acc\@1 vs. median latency `p50` ms): `v0.17` shifts the entire frontier sharply up and left—solo `139.6 MB` `BI-12L` hits *93.76%* at *91.9 ms*, while adding *481 MB* `14B-BI-16L` ties `v0.16 + 2.27 GB 4B` (*94.36%*) at *36% lower p50* (`93.4 ms`) and *4.7× smaller* Tier-2 footprint.
  ],
) <fig-evol>

== Longitudinal & End-to-End Pure-Rust Results

@tab-main summarizes the full nine-generation trajectory measured with our native Rust `chime bench` harness (`beam_width = 8`):

#figure(
  table(
    columns: (2.06fr, 0.80fr, 0.64fr, 0.64fr, 0.62fr, 0.64fr, 0.68fr),
    align: (left, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 3.1pt, y: 3.3pt),
    toprule,
    [], [], table.cell(align: center)[*Dev-1258*], table.cell(colspan: 2, align: center)[*Blind Holdout-1010*], table.cell(colspan: 2, align: center)[*Blind Holdout-10K*],
    [*System / Generation*], [*Size*], [*Acc\@1*], [*Acc\@1*], [*p50*], [*Acc\@1*], [*Hit\@5*],
    midrule,
    [`v0.8` · Stage-1 Lattice Only], [0 MB], [67.41%], [42.87%], [$< 1$ ms], [—], [—],
    [`v0.8` · 6L Stage-2 Rerank + Packs], [64.2 MB], [85.85%], [71.39%], [—], [—], [—],
    [`v0.12` · 8L 36K Stage-2 Rerank], [87.8 MB], [89.51%], [75.84%], [—], [66.45%], [—],
    [`v0.13` · 8L 36K *Route A Beam*], [87.8 MB], [91.49%], [83.66%], [—], [75.31%], [87.58%],
    [`v0.14` · 28L 14B-Distill Route A], [256.7 MB], [93.16%], [90.00%], [\~240 ms], [79.70%], [87.36%],
    [`v0.15.0` · `BI-18L e8_l4` Dual-Prop.], [190.3 MB], [93.80%], [90.59%], [141.6 ms], [80.93%], [90.58%],
    [`v0.15.5` · `BI-18L` + Decoder Fixes], [190.3 MB], [95.31%], [92.28%], [148.7 ms], [81.55%], [91.05%],
    [`v0.16` · `18L` + Two-Tier `4B 4b`], [190M + 2.27G], [95.63%], [94.36%], [147.0 ms], [*#h10k-t2-acc%*], [#h10k-t2-hit5%],
    [*`v0.17` · `BI-12L SOUP-50 + SNLM`*], [*139.6 MB*], [95.31%], [*93.76%*], [*91.9 ms*], [82.07%], [*91.25%*],
    [*`v0.17` · `12L` + `14B-BI-16L` QAT*], [*140M + 481M*], [*96.26%*], [*94.36%*], [*93.4 ms*], [—], [—],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Longitudinal End-to-End Evaluation across 12,268 Decontaminated Queries* (`chime bench --route-a --beam-width 8`, pure Rust + Apple Silicon Metal). Compared against `v0.15.5` (`190.3 MB` 18L), `v0.17` solo `BI-12L SOUP-50 + SNLM` (`139.6 MB`) cuts footprint `-26.6%` and `p50` `-38.2%` (`148.7` $arrow.r$ *91.9 ms*) while jumping *+1.48* points on Blind-1010 (*93.76%*) and achieving a record *91.25% `Hit@5`* on Blind-10K (`p50 90.5 ms`, `p99 769.9 ms` = `4.33×` faster than `v0.16 + 4B`). Adding the *481.3 MB* `14B-BI-16L` Tier-2 lifts Dev-1258 to *96.26%* and ties `v0.16 + 2.27 GB 4B` at *94.36%* Blind-1010 with *higher MRR (0.9543)* and *36% faster p50* (`93.4 ms`).
  ],
) <tab-main>

Key findings from @tab-main and @tab-t2:

1. *Generational Leap in Solo Tier-1 (`190.3 MB 18L` $arrow.r$ `139.6 MB 12L SNLM`)*: Without any Tier-2 model mounted, `v0.17`'s 12-layer `SOUP-50 + SNLM` lifts Blind Holdout-1010 by *+1.48* points (`92.28%` $arrow.r$ *93.76%*, `Hit@5 96.63%`, `MRR 0.9505`), lifts Blind Holdout-10K from `81.55%` to *82.07%* (`Hit@5` *91.25%*, surpassing `v0.16 + 2.27 GB 4B`'s `91.05%`!), and cuts Blind-10K median latency *2.14×* (`193.8 ms` $arrow.r$ *90.5 ms*) and `p99` *3.09×* (`2,381 ms` $arrow.r$ *769.9 ms*; *4.33×* faster than `v0.16 + 4B`'s `3,336 ms`). Per-keystroke incremental `p50` drops to *13.1 ms*.
2. *Sub-500 MB `14B-BI-16L` Matches `2.27 GB 4B` & Beats `1.7B` (@tab-t2)*: With Dev-calibrated $tau = 2.2, alpha = 0.45$ and `guard_de_di_de = true`, `481.3 MB 14B-BI-16L` escalates only *14.8%* of Blind Holdout-1010 queries (adding just *+1.5 ms* to median latency: `91.9 ms` $arrow.r$ *93.4 ms*!), pushing Dev-1258 to a record *96.26%* (`1,211/1,258`, `MRR 0.9760`, `p50 57.0 ms`, `13.9%` escalation) and tying `v0.16 + 2.27 GB 4B` at *94.36%* Blind-1010 while achieving *higher MRR* (*0.9543* vs. `0.9531`), *36% faster `p50`* (`93.4 ms` vs. `147.0 ms`), and *41% faster `p99`* (`429.7 ms` vs. `722.6 ms`). Four blind domains reach *100.00%* (`science_medical_legal`, `polyphone_context`, `idioms_classics`, `shuangpin_schemes`), with `homophone_minimal_pairs` at *98.08%* and `qwerty_motor_typos` / `fuzzy_dialect` at *97.50%*. Even against a reference `1.96 GB` vocab-pruned `Qwen3-4B-44.7K` paired with `SOUP-50` (`94.95%`), `481 MB 14B-BI-16L` sits within just *6/1,010 queries (0.59%)* at one-quarter the footprint.
3. *Gated Ensemble Synergy & Grammatical Guard*: Confirming our `v0.16` synergy result on `dev10k_mini`, confidence-gated fusion strictly dominates 100% standalone 4B replacement (`84.90%` vs. `83.00%`, `+1.90` pts; up to `85.20%` at $tau=3.5$), while `guard_de_di_de = true` prevents web-LLM particle drift (`de_di_de_zai` `93.0%` $arrow.r$ *98.0%* on Dev; `96.0%` on Blind).
4. *Zero-GPU Decoder Refinements Retained*: All `v0.15.1`–`v0.15.5` structural fixes (`en_multi` KV advancement, curated EN split alignment, lossless transition-indexed `RouteABeamCache`, and Stage-1 ghost guard—originally worth `+1.69` blind points at `$0` GPU cost) compose multiplicatively with `BI-12L SNLM`.

#figure(
  table(
    columns: (1.58fr, 0.50fr, 0.54fr, 0.62fr, 0.62fr, 0.78fr),
    align: (left, right, right, right, right, right),
    stroke: none,
    inset: (x: 2.2pt, y: 3.1pt),
    toprule,
    [*Two-Tier Configuration*], [*T2 MB*], [*Esc.%*], [*Blind*], [*MRR*], [*p50*],
    midrule,
    [`18L` Solo (`v0.15.5`)], [0], [0.0%], [92.28%], [0.9409], [148.7 ms],
    [`18L` + `1.7B` ($tau=3.0$)], [984], [18.7%], [93.96%], [0.9525], [155.3 ms],
    [`18L` + `4B` ($tau=3.0$)], [2,270], [18.7%], [94.36%], [0.9531], [147.0 ms],
    [`12L` Solo (`v0.17` `SOUP-50`)], [0], [0.0%], [93.76%], [0.9505], [*91.9 ms*],
    [`12L` + `BI-12L` T2 (4b)], [373], [15.4%], [93.96%], [0.9518], [93.0 ms],
    [*`12L` + `14B-BI-16L` QAT*], [*481*], [*14.8%*], [*94.36%*], [*0.9543*], [*93.4 ms*],
    [_Ref:_ `12L` + `4B-44.7K`], [_1,960_], [_14.8%_], [_94.95%_], [_0.9580_], [_104.6 ms_],
    bottomrule,
  ),
  placement: top,
  caption: [
    *Pure-Rust Two-Tier Matrix on Blind Holdout-1010* (all guarded with `{的, 地, 得}`). `12L SOUP-50 + 481 MB 14B-BI-16L` ($tau=2.2, alpha=0.45$) beats `18L + 984 MB 1.7B` by *+0.40%* at half the Tier-2 size, ties `18L + 2.27 GB 4B` with *higher MRR* (`0.9543`) and *36% faster p50* (`93.4 ms`), and sits within `0.59%` of the `1.96 GB 4B` reference.
  ],
) <tab-t2>

= Discussion, Limitations & Future Work

*From 2.27 GB to Sub-100 MB Tier-2.* Our `v2` preprint identified Tier-2 footprint (`2.27 GB`) as the primary remaining systems barrier. `Chime v0.17` resolves this barrier by compressing a `14B`-distilled Tier-2 into *481.3 MB* via 16-layer Block-Influence pruning, `44.7K` vocabulary pruning, and Group-64 Affine QAT (`0.0049 nats` gap), paired with 5-minute idle eviction. Looking ahead, our exploratory *8-layer 14B-distilled Bidirectional Listwise Judge* (H6: `~95 MB` 4-bit, `4.85 ms`, rescuing *32.6%* of residual `SOUP-50` Dev failures at `0.11%` regression) suggests that a future *sub-100 MB* bidirectional reranker could bring Tier-2 accuracy inside the default bundle itself.

*Long-Sentence Tail Latency, Data Scaling & Personal Entity Recall.* While `BI-12L SNLM` already slashes Blind-10K `p99` latency *3.09×* (`2,381` $arrow.r$ `769.9 ms`) and Fast Path guarantees $< 0.8$ ms Frame-0 display, very long 18+ syllable inputs under widened early funnels still dominate the upper tail; entropy-adaptive funnel narrowing is a natural next optimization. Similarly, our Pinyin Bi-Encoder study (H5) shows that practical non-autoregressive lookahead will require scaling unique training corpora past 1M+ sentences. Remaining Blind-10K errors concentrate in unseen named entities and zero-context standalone single characters; lightweight on-device RAG over user contacts/notes can address them while preserving zero-network privacy.

*Privacy & Ethical Considerations.* Chime enforces zero network entitlement in the IME runtime, bypasses `IsSecureEventInputEnabled()` password fields in hardware, stores typing habits strictly in local SQLite WAL, and runs Tier-1, `EAGLE-1L`, `SmartPunctHead`, Tier-2, and personal `LoRA` fine-tuning 100% offline on Apple Silicon.

= Conclusion

Chime (`v0.17`) demonstrates that a 100% offline, *154 MB* client-side neural IME can be simultaneously *smaller, faster, more accurate, and more helpful* than gigabyte-scale alternatives. By co-designing *Route A Bayesian beam search* with native Metal *`SNLM` sparse candidate gathering*, *two-parent Born-Again 12-layer `SOUP-50` distillation* (`139.6 MB`), *12L SNLM-anchored Rank-Stacked Multi-LoRA cartridges* (`4.14 MB`), *shared-hidden-state `EAGLE-1L` Ghost Tab (`8.3 MB`) and `SmartPunctHead` (`1.1 MB`)*, and a *sub-500 MB `14B-BI-16L` 4-bit QAT Tier-2* (`481.3 MB`, `0.0049 nats` quantization gap), Chime reaches *93.76%* solo and *94.36%* Two-Tier on Blind Holdout-1010 (`MRR 0.9543`, `p50 93.4 ms`), *96.26%* on Dev-1258, and *91.25% `Hit@5`* solo on Blind Holdout-10K—all on everyday Apple Silicon laptops with zero cloud round-trips.

#{
  set text(size: 8.1pt)
  set par(leading: 0.44em, spacing: 0.40em)
  bibliography("refs.bib", title: "References", style: "association-for-computing-machinery")
}
