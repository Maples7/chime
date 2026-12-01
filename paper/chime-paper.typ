#import "figures.typ": fig-architecture, fig-evolution-and-pareto, fig-scaling-and-transfer, fig-qat-and-heads, fig-voice-deliver

#let h10k-t2-acc = "84.58"
#let h10k-t2-hit5 = "91.05"

#set document(
  title: "Chime: Client-Side Neural Pinyin Input via Bayesian Beam Search, Self-Normalizing Distillation, and Quantization-Aligned Adaptation",
  author: "Tian Chen",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.76in, bottom: 0.78in, left: 0.68in, right: 0.68in),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 7.7pt, fill: rgb("#71717a"))
      Chime: Client-Side Neural Pinyin Input via Bayesian Beam Search & Self-Normalizing Distillation
      #h(1fr)
      Preprint · 2026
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
      #text(size: 13.2pt, weight: "bold")[
        Chime: Client-Side Neural Pinyin Input via Bayesian Beam Search,\
        Self-Normalizing Distillation, and Quantization-Aligned Adaptation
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
      Deploying neural language models inside client-side Chinese Pinyin Input Method Editors (IMEs) exposes a sharp trilemma across interactive latency, tight resident memory, and open-domain whole-sentence accuracy. Restricting a neural model to reranking a statistical word lattice saturates at 71.39% blind holdout accuracy due to upstream recall pruning, whereas end-to-end generative Pinyin-to-Character (P2C) models sacrifice sample efficiency and zero-shot transfer across keyboard schemes. We present *Chime*, an open-source on-device neural IME runtime built natively on Apple Silicon Metal that advances every axis of this Pareto frontier through four co-designed techniques. First, *Bayesian Pinyin-Constrained Beam Search with Native `SNLM` Sparse Gathering* couples an exact noisy-channel factorization, BPE probability marginalization (`logaddexp`), dynamic personal-entity spans, and a lossless transition-indexed incremental cache (Proposition 1) with a self-normalizing output head that evaluates only $M << |V|$ trie-legal rows (`>99%` output-head FLOP reduction, `13.1 ms/keystroke` median latency). Second, *Two-Parent Born-Again Distillation, Same-Basin Weight Merging (`SOUP-50`), and Group-64 Affine QAT* compress the primary backbone from 18 to 12 layers (*139.6 MB*, $-26.6\%$) while lifting solo accuracy on a strictly decontaminated 1,010-sentence blind suite to *94.06%* (`MRR 0.9530`), and yield a *481.3 MB* 16-layer QAT Tier-2 reranker that collapses the 4-bit quantization KL gap *20×* (`0.0986` $arrow.r$ *0.0049 nats*) and surpasses a *2.27 GB* 4B cascade (*94.55%* vs. 94.36%, `93.4 ms` p50, `14.5%` escalation). Third, *Q4-Manifold & `SNLM`-Anchored Rank-Stacked Multi-LoRA* eliminates FP16-to-INT4 adapter overshoot while preserving log-partition calibration (`-0.487 nats` classical NLL in `4.14 MB`) and fuses $K=6$ concurrent adapters for a *7.60×* speedup. Fourth, *Shared-Representation Auxiliary Heads, Cross-Modal Mixed-Precision Generalization & Same-Model Two-Pass Voice Self-Deliver* reuse Tier-1's final hidden state for an *8.3 MB* `EAGLE-1L` continuation head (`80.36%` Top-5) and *1.1 MB* punctuation head (`<0.2 ms`), transfer our `8-bit` embedding / `4-bit` block mixed-precision law to a lossless 120K-vocab `Qwen3-ASR-0.6B` runtime (*470.0 MB* `a4e8d4`, `61 ms` load, `RTF 0.0111–0.0143`), and introduce *Chime Deliver Protocol v1*: reusing the exact same resident 28-layer ASR decoder (*0 MB* extra RAM) for a text-only global second pass emitting a MECE three-action algebra (`[APPEND]`, `[REWRITE]`, `[NOOP]`) over 1–3 sentences, accelerated *1.32×–1.91×* (`204.0` $arrow.r$ *107.1 ms* on 163-char dictation) by zero-weight *Cursor-Guided Prompt-Lookup Speculative Decoding* (`100%` bit-exact). Trained via single-run `Qwen3-8B` teacher synthesis (`74K` pairs covering context-aware ITN, syntactic pause-periods, and hard negatives), `4×` action-prefix loss weighting, `2K`-clip bilingual technical audio distillation, and Joint Group-64 Anti-Echo QAT, our quantized voice models reach *75/75 (100%)* MECE action accuracy, *0/18* false rewrites, *0/10* silence echoes, *7.63%* `Deliv-75` CER, and *97.3%* bilingual tech-entity recall (`2.48%` CER and `4.50%` `FLEURS` CER at `559 MB` `a8e8d4`).
    ]
  ]
  #v(4pt)
]

#show: rest => columns(2, gutter: 0.24in, rest)

= Introduction

Every Chinese sentence composed on a desktop or mobile device passes through an Input Method Editor (IME) solving a real-time noisy-channel Pinyin-to-Character (P2C) inference problem @chen2000new @jia2014joint. Practical input streams combine full Pinyin, initial-letter abbreviations (`wsm` $arrow.r$ 为什么), multiple Shuangpin layouts (including omitted trailing finals), regional phonetic mergers (`z`/`zh`, `in`/`ing`), QWERTY motor slips (`shaung` $arrow.r$ `shuang`), unswitched English code-switching (`macOS`, `Cloudflare`), and specialized registers from developer prose to classical poetry.

Bringing modern Large Language Models (LLMs) into an OS-resident, fully offline client IME exposes three fundamental modeling and systems bottlenecks:

1. *Stage-1 Recall Ceiling in Rerank-Only Architectures*: Pairing a sub-millisecond `mmap` word lattice with a neural rescorer (e.g., a 6-layer `64 MB` reranker) achieves sub-3 ms GPU scoring, yet saturates at *71.39%* whole-sentence accuracy on unseen queries because Stage-1 #box[$n$-gram] beam search prunes long-range contextually correct character paths before the neural model ever observes them.
2. *Sample Inefficiency & Scheme Fragility of End-to-End P2C Generation*: Recent generative IMEs @tan2022exploring @ding2023geneinput @gui2025attninput @shan2026huoziime condition an LLM directly on raw Pinyin prefixes to emit Chinese text. At client-side parameter budgets ($approx 0.15$–$0.30$B), forcing a single model to jointly memorize phonetic mappings, Shuangpin layouts, motor-typo patterns, and open-domain syntax degrades convergence and breaks zero-shot transfer whenever the input scheme or user lexicon changes.
3. *Full-Vocabulary Softmax & Gigabyte-Scale Cascade Overhead*: Even under constrained decoding, projecting every beam step across all $|V| = 36,864$ vocabulary logits solely to compute `logsumexp` dominates Metal memory bandwidth, while pushing blind accuracy beyond `92%` previously required escalating uncertain queries to a *2.27 GB* 4-bit 4B reranker—prohibitive for everyday 16 GB laptops.

#figure(
  fig-architecture(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    End-to-end architecture of *Chime*. A $< 0.8$ ms zero-copy `CHIMED02` Fast Path emits instant Frame-0 candidates and Stage-1 proposals $cal(P)_1$. On Apple Silicon Metal, Tier-1 executes exact Bayesian Route A beam search on a *139.6 MB* `BI-12L SOUP-50` student accelerated by a native *Self-Normalizing LM Head (`SNLM`)* sparse row gather ($M << |V|$), exact BPE `logaddexp`, lossless `RouteABeamCache`, dynamic personal-entity spans, and Q4/SNLM-anchored Rank-Stacked Multi-LoRA adapters (`4.14 MB`). Reusing Tier-1's final hidden state $bold(h)_t$ powers async `EAGLE-1L` continuation (`8.3 MB`) and `SmartPunct` (`1.1 MB`), while margin-gated *481.3 MB* `14B-BI-16L` 4-bit QAT Tier-2 escalates only `14.5%` of uncertain queries ($Delta s < 2.2$, `94.55%` blind holdout). The same unified Metal runtime and mixed-precision principle extend to offline `Qwen3-ASR-0.6B` (`a4e8d4`, *470.0 MB* after lossless 120K vocab pruning, `61 ms` load, `RTF 0.012–0.019`) with *Same-Model Two-Pass Self-Deliver* (`0 MB` extra RAM, `22–65 ms`).
  ],
) <fig-arch>

In this work, we present *Chime*, an open-source, 100% offline neural IME runtime implemented natively in Rust on Apple Silicon Unified Memory @hannun2023mlx (@fig-arch). Rather than treating decoding, compression, adaptation, and auxiliary prediction as separate engineering stages, Chime co-designs them around four tightly coupled scientific contributions:

- *Bayesian Constrained Decoding with Native `SNLM` Sparse Gathering & Lossless Caching (§3)*: We factorize P2C into $log P_"LM"(Y | C, a) + log P_"channel"(X | Y)$ over a syllable-synchronous trie (`TokenPinyinIndex`) with exact BPE `logaddexp` marginalization, Dual-Proposal lattice fusion, dynamic personal-entity & code-switch spans, and a transition-indexed `RouteABeamCache` that resolves cross-boundary edge loss (Proposition 1). Training the LM head with a self-normalizing log-partition anchor lets Metal gather and dequantize only $M << |V|$ trie-legal rows per step (`>99%` output-head FLOP reduction, `13.1 ms/keystroke` p50).
- *Two-Parent Born-Again Distillation, Same-Basin `SOUP-50`, and Group-64 Affine QAT (§4.1–§4.2)*: Combining Block-Influence pruning @men2024shortgpt, Born-Again distillation @furlanello2018born, online `Qwen3-14B-Base` distillation, and same-basin weight averaging @wortsman2022modelsoups compresses Tier-1 from 18 to 12 layers (*139.6 MB*, $-26.6\%$) while raising solo Blind Holdout-1010 from `92.28%` to *94.06%* (`MRR 0.9530`, `91.25% Hit@5` on Blind-10K). For Tier-2, two-phase `14B` distillation with Group-64 Affine QAT @jacob2018quantization collapses the 4-bit KL gap *20×* (`0.0986` $arrow.r$ *0.0049 nats*) in *481.3 MB* ($4.7 times$ smaller than `4B`), reaching *94.55%* blind holdout (`MRR 0.9560`, `93.4 ms` p50, `14.5%` escalation). We further isolate *six controlled negative and exploratory probes* (H1–H6, §5.4) characterizing single-pass PTQ ceilings, Beam-DPO trade-offs, non-autoregressive sample complexity, and sub-100 MB bidirectional listwise judges.
- *Q4-Manifold & `SNLM`-Anchored Rank-Stacked Multi-LoRA (§4.3)*: We diagnose FP16$arrow.r$INT4 zero-shot adapter overshoot, eliminate it via Q4-manifold training anchored to the `SNLM` log-partition constant (`-0.487 nats` classical and `-0.089 nats` developer NLL in `4.14 MB`), and fuse $K=6$ concurrent Rank-8 adapters into two batched Metal GEMMs for a *7.60×* speedup (`10.74` $arrow.r$ `1.41 ms`).
- *Shared-Representation Auxiliary Heads, Cross-Modal ASR & Same-Model Two-Pass Self-Deliver (§4.4–§4.5)*: Reusing Tier-1's post-commit hidden state $bold(h)_t$ powers an *8.3 MB* 4-bit `EAGLE-1L` continuation head (`80.36%` Top-5, `+28.5%` over parallel Medusa heads) and a *1.1 MB* 7-class punctuation MLP (`<0.2 ms`) with zero blocking on active typing. Extending our tied-embedding mixed-precision law (`e8_l4`) to on-device bilingual ASR (`Qwen3-ASR-0.6B`, *470.0 MB* after lossless 120,384-token vocab pruning, `RTF 0.0111–0.0143`), we introduce *Chime Deliver Protocol v1*: reusing the resident 28-layer ASR decoder (`0 MB` extra RAM) for a global text-only second pass outputting a MECE three-action algebra (`[APPEND]`, `[REWRITE]`, `[NOOP]`) accelerated *1.32×–1.91×* by zero-weight *Cursor-Guided Prompt-Lookup Speculative Decoding* (`100%` bit-exact) and coupled to closed-loop offline bias learning. Combining `74K` `Qwen3-8B` teacher pairs, `4×` action-prefix loss weighting, `2K`-clip bilingual technical audio distillation, and Joint Group-64 Anti-Echo QAT reaches *75/75 (100%)* action accuracy, *0/18* false rewrites, *0/10* silence echoes, *7.63%* `Deliv-75` CER, and *97.3%* bilingual tech-entity recall (`2.48%` biased tech CER and `4.50%` `FLEURS` CER at `a8e8d4`).

= Related Work

*Statistical and Graph-Based P2C Decoding.* Classical Pinyin engines cast conversion as Viterbi search over word lattices scored by #box[$n$-grams] @chen2000new and double-array tries @yoshinaga1992double, later extended to joint QWERTY typo graphs @jia2014joint. While sub-millisecond, finite-order #box[$n$-grams] fail on long-distance homophones and spoken-register syntax.

*Neural and Generative LLM Input Methods.* @zhang2019open introduced open-vocabulary neural P2C and @xu2022pert pre-trained `PERT` on Pinyin sequences. Generative LLM prototypes—adapted Chinese GPT @tan2022exploring, `GeneInput` @ding2023geneinput, RWKV-based `AttnInput` @gui2025attninput, and personalized `HuoziIME` @shan2026huoziime—map raw Pinyin prefixes to Chinese via conditional generation. Chime instead isolates phonetic, Shuangpin, and typo mechanics inside a deterministic Bayesian channel and constrains a standard causal LLM (`Qwen3` @yang2025qwen3) via syllable-synchronous beam search, preserving zero-shot transfer across input schemes without retraining.

*Self-Normalizing LMs, Compression, QAT & Weight Merging.* Self-Normalizing Neural LMs @devlin2014fast @andreas2015when penalize log-partition variance so unnormalized dot products approximate exact log-probabilities without full-vocabulary softmax—an ideal structural match for constrained IME decoding where only $M << |V|$ tokens are syllable-legal. Layer pruning via Block Influence (`ShortGPT` @men2024shortgpt), knowledge distillation @hinton2015distilling @jiao2020tinybert, Born-Again networks @furlanello2018born, post-training quantization @frantar2023gptq @lin2024awq @dettmers2023qlora, Quantization-Aware Training @jacob2018quantization, and linear weight averaging (`Model Soups` @wortsman2022modelsoups) each reduce edge inference cost. Chime demonstrates that *jointly composing* Born-Again pruning, `SNLM`, Group-64 Affine QAT, and same-basin weight averaging breaks past single-pass PTQ ceilings at both 12-layer Tier-1 and 16-layer Tier-2 scales.

*Multi-LoRA Serving, Cascades, Feature Speculation & Edge ASR.* Cloud multi-adapter engines (`S-LoRA` @sheng2024slora, `PLoRA` @zhang2024plora) multiplex per-tenant LoRAs @hu2022lora across requests, whereas Chime fuses concurrent domain adapters for a single user stream on unified memory @hannun2023mlx. Confidence-gated LLM cascades (`FrugalGPT` @chen2023frugalgpt) route ambiguous queries to stronger models; Chime adapts cascading to client-side IMEs via single-pass batched scoring under a 500 MB budget. `EAGLE` @li2024eagle showed that predicting next-step representations from fused `(token_embed, hidden_state)` outperforms independent parallel heads; we adapt this to asynchronous post-commit completion sharing the IME backbone state. Finally, Whisper-style encoder-decoder ASR @radford2023whisper powers modern bilingual dictation; we show that the tied-embedding 4-bit sensitivity uncovered in our text Pinyin LMs transfers directly to `Qwen3-ASR-0.6B`.

= Bayesian Pinyin-Constrained Decoding & Sparse `SNLM`

== Exact Noisy-Channel Factorization

Given an ASCII keystroke stream $X = k_(1:n)$, sliding left document context $C$ (up to 96 characters), and active host application context $a$, Chime solves the exact noisy-channel MAP objective:
$ Y^* = arg max_(Y) [& log P_"LM" (Y | C, a) + log P_"channel" (X | Y) \ & + lambda_"cls" log P_"eos" (Y | C) ] $ <eq-bayes>
where $log P_"LM" (Y | C, a)$ is evaluated autoregressively by the Tier-1 causal Transformer, $log P_"channel" (X | Y) <= 0$ is a deterministic phonetic-keystroke channel cost (`0.0` for canonical full/Shuangpin matches; calibrated negative log-penalties for fuzzy mergers, omitted Shuangpin finals, initial-letter abbreviations, and 4 QWERTY motor-typo operators), and $lambda_"cls" = 0.25$ provides optional right-boundary utterance closure.

This factorization strictly decouples *language semantics* from *input mechanics*: adding omitted-final Shuangpin across Xiaohe, Ziranma, and Microsoft layouts, extending bilingual lexicons, or refining QWERTY transposition penalties requires zero model retraining—every rule takes effect immediately inside the constraint trie.

== Syllable-Synchronous Beam Search, Exact BPE Marginalization & Dynamic Spans

At initialization, Chime compiles its 36,864-token vocabulary into `TokenPinyinIndex`, mapping every Chinese character, multi-character BPE token, and curated English word to its valid Pinyin/Shuangpin byte-span transitions $e = (v, Delta b, c_"chan")$. Route A organizes beam hypotheses into byte-position buckets `buckets[0..=n]`:

1. *Lazy Per-Beam KV Advancement & Heterogeneous Batching*: Each hypothesis stores `(parent_kv, pending_token)` and advances its KV-cache lazily only if it survives bucket pruning ($B = 8$ offline evaluation, $B = 6$ live). Surviving beams at byte offset $p$ execute in one batched Metal forward pass via single-barrier sub-KV gathering.
2. *Exact BPE Marginalization (`logaddexp`)*: Because a multi-character surface such as `为什么` can be tokenized either as one BPE piece or as `为 + 什么`, keeping only the Viterbi segmentation systematically penalizes multi-piece paths. Whenever two hypotheses at byte offset $p$ emit the identical UTF-8 surface $Y$, Route A merges them in probability space:
$ log P_"LM" (Y | C) arrow.l "logaddexp"( & log P_"LM"^((1)) (Y | C), \ & log P_"LM"^((2)) (Y | C) ) $ <eq-marginal>
while retaining the highest-scoring canonical tokenization's KV state for downstream continuation.
3. *Early-Sentence Funnel & Surprisal-Spike Typo Rescue*: Ambiguity peaks in the first 6–8 keystrokes before syntactic constraints crystallize, so Route A widens the beam by $3 times$ (capped at $18$) for $p <= "clamp"(n/4, 6, 8)$. Furthermore, each hypothesis tracks its worst single-step local surprisal spike $s_"spike" = max_(t > 0) (-log P_"LM" (y_t | C, y_(<t)))$. When the winning path exhibits $s_"spike" > 9.8$ nats on a canonical Chinese stream (signaling a hidden legal-syllable motor slip such as `hucihou` $arrow.r$ `huichou`), Chime triggers localized typo rescue and adaptive beam re-expansion around the spike span.
4. *Dual-Proposal Fusion & Dynamic Personal / Code-Switch Spans*: Stage-1's $< 0.8$ ms `CHIMED02` lattice (`19.7 MB` `mmap`) emits instant Frame-0 candidates and Stage-1 proposals $cal(P)_1$; any full-span proposal absent from Route A's beam is rescored under the exact same Bayesian objective (@eq-bayes) in one batched pass. To handle out-of-vocabulary proper nouns, mixed Full-Pinyin + Jianpin (`半简拼`), and bilingual technical writing without retraining, Route A dynamically injects high-frequency multi-character user entities as multi-token span edges, applies a left-context Cache-LM prior (`+1.10` per repeated non-function entity in $C$, capped at `+2.00`), and performs code-switch boundary splitting with QWERTY recovery—lifting `code_switch_mixed` by *+5.08%* (`88.14%` $arrow.r$ *93.22%*) and pushing solo `139.6 MB` Tier-1 past 94% on Blind Holdout-1010 (*94.06%*).

== Native `SNLM` Sparse Candidate Gathering

Standard causal decoding computes next-token log-probabilities by projecting the final hidden state $bold(h)_t in bb(R)^d$ ($d = 1024$) against the entire tied vocabulary matrix $bold(E) in bb(R)^(|V| times d)$ ($|V| = 36,864$) followed by a full-vocabulary `logsumexp`:
$ log P_theta (y | bold(h)_t) &= bold(h)_t^top bold(e)_y - log Z_theta (bold(h)_t), \ Z_theta (bold(h)_t) &= sum_(v=1)^(|V|) exp(bold(h)_t^top bold(e)_v) $
In syllable-constrained Route A search, however, at any byte offset $p$ only $M$ trie-legal tokens $cal(V)_p subset.eq V$ (typically $M in [8, 180] << 36,864$) match the remaining Pinyin prefix. Evaluating 36,684 illegal logits solely to compute $log Z_theta (bold(h)_t)$ wastes unified-memory bandwidth.

By training Tier-1 with a *Self-Normalizing LM Head (`SNLM`)* penalty @devlin2014fast @andreas2015when anchoring $log Z_theta (bold(h)_t) approx c_Z$ ($c_Z = 12.5219$, achieved standard deviation $sigma(log Z) = 0.1323$), Chime's Metal backend replaces the dense output projection and `logsumexp` with a *sparse candidate row gather*:
$ log hat(P)_theta (y | bold(h)_t) = bold(h)_t^top bold(E)_(cal(V)_p)[y] - c_Z, quad y in cal(V)_p $ <eq-snlm>
Specifically, Chime unions legal candidate IDs across all active beams at offset $p$ into a deduplicated index vector $cal(U)_p$ ($|cal(U)_p| approx 40$–$250$), gathers only those rows from the 8-bit quantized `embed_tokens` table, dequantizes *solely* the gathered slice on Metal, and executes a compact `[B, d] × [|U_p|, d]^T` dot product—eliminating `>99%` of output-head FLOPs and memory traffic. Combined with 12-layer pruning, this reduces per-keystroke incremental `p50` latency to *13.1 ms* and cuts full-sentence Blind-1010 `p50` by `-38.2%` (`148.7` $arrow.r$ *91.9 ms*).

== Lossless Transition-Indexed Incremental Beam Cache

Interactive typing appends or deletes one keystroke at a time ($k_(1:m) arrow.r k_(1:m+1)$). Naively caching `buckets[1..=reuse_until]` and resuming search at `reuse_until` introduces a subtle structural bug:

#prop-box("Proposition 1 (Cross-Boundary Edge Loss in Bucket Caching)")[
  Let a multi-character token edge $e = (v, Delta b)$ originate at byte position $p < r = "reuse_until"$ and terminate at $q = p + Delta b >= r$. If incremental caching restores only `buckets[1..=r]` and skips expansion of positions $0..r$, every multi-character word spanning the prefix boundary $[p, q)$ is permanently dropped from the search space.
]

For instance, when extending a shared 6-byte prefix into `feikuaidipaoxiang...`, the word `feikuai` (`0..7`) starts at `0 < 6` and ends at `7 >= 6`, causing a naive bucket cache to drop 飞快 completely. Chime resolves Proposition 1 with a *lossless transition-indexed `RouteABeamCache`*: (i) caching activates strictly under monotonic append/backspace prefix relations; (ii) every `BeamHyp` tracks its originating offset `src_pos`; and (iii) only surviving hypotheses ($<= B$ per bucket) archive outgoing transitions in `saved_outgoing[src_pos]`. On reuse up to $r$, Chime replays all `saved_outgoing[p]` with $p < r$ and $q >= r$ into `buckets[q]`—guaranteeing *bit-identical* beam trajectories to cold decoding.

= Compression, Quantization-Aligned Adaptation & Representation Sharing

== Two-Parent Born-Again 12-Layer Distillation & Same-Basin `SOUP-50`

Scaling Route A from an 8-layer student (`87.8 MB`, `83.66%` Blind-1010) to a 28-layer `Qwen3-14B-Base` distillate (`256.7 MB`, `90.00%`) and then to an 18-layer Block-Influence-pruned @men2024shortgpt `BI-18L` student (`190.3 MB` in `e8_l4`: 8-bit tied embeddings + 4-bit transformer blocks, `group_size = 64`, `92.28%` Blind-1010) exposed a single-pass post-training quantization (PTQ) ceiling (H1–H3, §5.4): neither 40M extra single-pass distillation tokens nor upgrading blocks to 8-bit (`+135 MB`) moved Acc\@1. This posed a sharper question: *can progressive Born-Again distillation, native `SNLM`, 4-bit QAT, and same-basin merging simultaneously cut depth from 18L to 12L and beat `BI-18L`?*

Starting from the domain-calibrated `BI-18L` teacher (after `SNLM` and ListNet margin refinement, `val_top1 = 96.5%`), we prune 6 additional middle layers via Block Influence to retain 12 layers $cal(I)_12 = \{0..5, 7, 9, 14..17\}$ (*139.6 MB* in `e8_l4`, $-26.6\%$ vs. `BI-18L`), and optimize a joint distillation + `SNLM` + Group-64 4-bit QAT objective:
$ cal(L)_"SNLM-KD" &= (1 - beta) cal(L)_"CE" + beta cal(L)_"KL" (p_T || p_theta) \ & quad + lambda_Z (log Z_theta (bold(h)) - c_Z)^2 $ <eq-snlm-loss>

We train two complementary students inside the *same optimization basin*:
1. *Parent A (`18L` $arrow.r$ `12L` Born-Again @furlanello2018born + `SNLM` + 4-bit QAT, 8,000 steps)*: Distilling from the domain-calibrated `BI-18L` teacher achieves tight log-partition stability ($sigma(log Z) = 0.1323$, `val_hom = 90.10%`), immediately surpassing its own 18-layer teacher by *+1.28* points on Blind-1010 (`92.28%` $arrow.r$ *93.56%*) while dropping `p50` latency from `148.7` to `92.6 ms`.
2. *Parent B (Online `Qwen3-14B-Base` $arrow.r$ `12L` initialized from Parent A, 3,000 steps)*: Continuing under a live `14B` teacher raises `val_hom` to *90.76%* (`val_nll = 4.1843`) and hits *100.0%* on blind scientific/medical/legal, polyphone, typo, and Shuangpin categories. However, solo Blind-1010 dips slightly to `93.17%` because $sigma(log Z)$ widens to `0.2574` (introducing mild cross-length segmentation drift) and web-scale `14B` logits slightly dilute colloquial priors.
3. *Same-Basin `SOUP-50` (`50%` Parent A + `50%` Parent B)*: Because Parent B continues directly from Parent A in the same loss basin, linear FP16 weight averaging @wortsman2022modelsoups prior to `e8_l4` quantization reconciles Parent A's tight `SNLM` calibration ($c_Z = 12.5219$) with Parent B's world knowledge at *zero extra inference cost* (§5.3, @tab-soup), lifting solo Blind-1010 to *93.76%* (*94.06%* with dynamic spans) and Blind-10K `Hit@5` to *91.25%*.

== Sub-500 MB Group-64 Affine QAT Tier-2 (`14B-BI-16L`)

Error forensics explain why single-pass batched Tier-2 reranking is disproportionately effective for IMEs: *`BI-12L SOUP-50`'s `Hit@5` already reaches 96.63% on Blind-1010 and 91.25% on Blind-10K*. Over 91%–96% of target sentences are already inside Tier-1's top-5 beam, needing only richer world knowledge to promote to rank 1. While an off-the-shelf 4-bit `Qwen3-4B-Base` Tier-2 (`2.27 GB`) lifts `BI-18L` to `94.36%`, its gigabyte footprint and `147 ms` `p50` latency strain client memory budgets.

We compress Tier-2 below 500 MB (*481.3 MB*, `4.7×` smaller than `4B`) via three components:
1. *Block-Influence Pruning & Lossless Vocabulary Reduction*: Starting from `Qwen3-1.7B-Base` (28 layers, 151,936 tokens), we retain 16 layers $cal(I)_"T2" = \{0..7, 9, 10, 16..20, 27\}$ and prune the vocabulary to a lossless *44,672-token* Chinese-English subset covering 100% of active BPE merges.
2. *Two-Phase Online `14B` Distillation + Exact Group-64 Affine QAT (@fig-qat-heads (a))*: In Phase 1 (steps `1..3200`), BF16 online distillation from `Qwen3-14B-Base` reaches `0.9024` BF16 KL, but post-training 4-bit quantization degrades KL to `1.0010` (*+0.0986 nats* gap). Entering Phase 2 (steps `3201..4000`) with exact Group-64 4-bit affine QAT @jacob2018quantization (matching MLX's runtime affine quantizer) collapses the 4-bit KL gap *20×*—from `0.0986` down to *0.0049 nats* (`0.9063` BF16 vs. `0.9112` 4-bit) in 800 steps.
3. *Margin-Gated Single-Pass Fusion & Grammatical Guard*: Tier-2 triggers *only* when Tier-1's top-2 score margin falls below a Dev-calibrated threshold:
$ Delta s = s_1 - s_2 < tau quad (tau = 2.2) $ <eq-gate>
On escalation (just *14.5%* of Blind-1010), Chime prefills $C$ once into a shared prefix cache, scores all $K=5$ candidates in one batched `[5, L_max]` Metal forward pass, and blends log-probabilities linearly:
$ S_"final" (c_i) &= (1 - alpha) ell_"T1" (c_i) + alpha ell_"T2" (c_i) \ & quad + c_"chan" (c_i) + c_"extra" (c_i) $ <eq-blend>
with $alpha = 0.45$ and a `{的, 地, 得}` grammatical guard preventing web-LLM particle regressions.

#figure(
  fig-scaling-and-transfer(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *Multi-LoRA Kernel Fusion & Q4-Manifold Alignment.* *(a)* 6-candidate Metal latency (`p50`, ms) across $K=0..6$ Rank-8 adapters: Rank-Stacked GEMM Fusion + Batched KV-Gather flatten the $O(K)$ launch ramp from `10.74 ms` to *1.41 ms* (*7.60× speedup*, $+39.4 thin mu"s"$/adapter). *(b)* Classical validation NLL vs. scale $gamma$: zero-shot mounting of an FP16-trained LoRA onto 4-bit weights overshoots base at $gamma=1.0$ (`6.117` vs. `6.041`), whereas *Q4-Manifold Aligned LoRA* training directly on dequantized runtime weights eliminates overshoot (`-0.301 nats` on 18L; extended to *$-0.487$ nats* on 12L `SNLM`-anchored `SOUP-50` in `4.14 MB`).
  ],
) <fig-scaling>

== Q4-Manifold & `SNLM`-Anchored Rank-Stacked Multi-LoRA

To specialize Chime for classical literature, developer prose, or personal corpora without duplicating the 139.6 MB backbone, modular `.imepack` cartridges pair a zero-copy lexical slice with Rank-8 FP16 LoRA adapters @hu2022lora across all 7 transformer projections:

1. *Rank-Stacked GEMM Fusion*: Concatenating $K$ mounted adapters along the rank axis $R = 8K$ at mount time collapses $O(K)$ sequential kernel launches into *two* batched Metal GEMMs per projection:
$ Delta bold(y) = ((bold(x) bold(A)_"cat"^top) circle.tiny bold(g)(C, a)) bold(B)_"cat"^top $ <eq-lora>
cutting $K=6$ adapter latency from `10.74 ms` to *1.41 ms* (*7.60× speedup*, @fig-scaling (a)).
2. *Q4-Manifold & `SNLM` Anchoring*: Mounting an FP16-trained LoRA directly onto 4-bit quantized base weights causes severe scale overshoot (@fig-scaling (b)) because the adapter never observes quantization noise $bold(E)_Q = hat(bold(W)) - bold(W)$. Training LoRA directly on dequantized runtime weights $hat(bold(W))$ eliminates overshoot. Crucially, under our `SNLM` backbone, unconstrained LoRA fine-tuning drifts $log Z_theta (bold(h))$ away from $c_Z = 12.5219$, corrupting sparse candidate scores. Including the `SNLM` variance anchor during LoRA training preserves log-partition calibration while shrinking each 12-layer adapter by $-33\%$ (`6.2` $arrow.r$ *4.14 MB*) and reducing held-out NLL by *$-0.487$ nats* on classical literature (`5.6989` $arrow.r$ `5.2115`), *$-0.089$ nats* on developer prose (`3.9680` $arrow.r$ `3.8795`), and *$-0.401$ nats* on an 815K-character personal essay corpus. A *Couplet-Aware Simplex Router* bounds concurrent scales to $gamma_k <= 0.80, sum_k gamma_k <= 0.90$ to prevent cross-register superposition drift.

#figure(
  fig-qat-and-heads(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *Sub-500 MB QAT Tier-2 & Shared-State Predictive Heads.* *(a)* Two-phase online `Qwen3-14B-Base` $arrow.r$ `BI-16L` (`481.3 MB`) distillation: entering Group-64 4-bit Affine QAT at step 3,201 collapses the BF16-vs-4-bit teacher KL gap *20×* from `+0.0986` to *0.0049 nats*. *(b)* Reusing Tier-1's final 12L hidden state $bold(h)_t$: recurrent `EAGLE-1L` (`8.3 MB`) reaches *80.36% Top-5* agreement (`+28.5%` over 4-head parallel Medusa), while `SmartPunctHead` (`1.1 MB`, `<0.2 ms`) reaches *96.45%* `NONE` and *73.95%* `？` F1.
  ],
) <fig-qat-heads>

== Shared-Representation Heads & Cross-Modal Mixed-Precision Generalization

*Shared-State Auxiliary Heads (`<9.4 MB`, Zero Keystroke Blocking).* Upon committing candidate $Y$, Tier-1 has already materialized its final 12-layer hidden state $bold(h)_t in bb(R)^(1024)$. Reusing $bold(h)_t$ powers two preemptible post-commit predictive heads with zero overhead on active typing:
- *`EAGLE-1L` Recurrent Continuation (`8.27 MB`, 4-bit)*: Independent parallel Medusa-style bottleneck heads achieved only `32.19%` Top-1 / `51.89%` Top-5 agreement on step-1 continuation due to token-to-token feature uncertainty. Following `EAGLE` @li2024eagle, training a single compact Qwen3 layer ($d = 1024, d_"ff" = 2048$) conditioned on $bold(W)_"fc" lr(["embed"(y_t) ; bold(h)_t])$ against the frozen `SOUP-50` backbone and reusing Tier-1's tied embeddings boosts agreement by *+21.3% Top-1* (*53.51%*) and *+28.5% Top-5* (*80.36%*, @fig-qat-heads (b)), decoding up to 4 tokens under calibrated confidence gates (`p_1 >= 0.12`, `p_step >= 0.20`, `p_avg >= 0.18`).
- *`SmartPunctHead` (`1.06 MB`, FP16, `<0.2 ms`)*: A 2-layer MLP (`1024` $arrow.r$ `512` $arrow.r$ `7`) predicts `{NONE, ，, 。, ？, ！, 、, ；}` directly from $bold(h)_t$. Notably, formal pre-packed web corpora contained *zero* instances of `？`, `！`, or `；`; switching to streaming expressive dialogue and educational prose (`BelleGroup + FineWeb-Edu-Chinese`, 2,500 steps) activated all 7 classes (`NONE 96.45%`, `？ 73.95%`, `， 64.59%`, `。 63.07%`, macro punct F1 `53.97%`, @fig-qat-heads (b)).

*Cross-Modal Generalization to On-Device Bilingual ASR.* To test whether our tied-embedding mixed-precision principle (`e8_l4`) generalizes beyond text Pinyin LMs, we applied the same pure-Rust Metal runtime to `Qwen3-ASR-0.6B`—combining a 128-bin Slaney Whisper log-mel frontend @radford2023whisper, an 18-layer Audio Transformer (`AuT`) with block-diagonal 8.0 s windowed attention (`n_window_infer = 800`), and a 28-layer `Qwen3-0.6B` decoder with tied `embed_tokens/lm_head`. Quantizing the model (`group_size = 64`) revealed the *exact same* rare-token bottleneck (@tab-voice): uniform 4-bit (`a4e4d4`, `449.1 MB`) and even 8-bit encoder + 4-bit embeddings (`a8e4d4`, `539.2 MB`) corrupted rare cross-lingual technical tokens (`Qwen3` $arrow.r$ `鲲`), whereas elevating *solely* the tied embedding table to 8-bit while keeping both encoder and decoder blocks at 4-bit (`a4e8d4`, *526.9 MB*, $-66.3\%$ vs. FP16) restores 100% FP16 transcription parity. Moreover, three Metal execution optimizations—*single-pass batched windowed `AuT`* (reading encoder weights from unified memory once across all 8.0 s windows with key masking on padded tail frames), *256-token chunked pre-allocated `KvCache`* (eliminating $O(N^2)$ concatenation), and *double-buffered `async_eval` pipelining* (overlapping CPU graph construction with Metal GPU execution)—cut end-to-end ASR latency by *19.0%–26.0%* to *`RTF 0.0127–0.0135`* at bit-exact transcript parity (@tab-voice). Pruning non-CJK/Latin unused vocabulary rows losslessly from `151,936` to `120,384` tokens further shrinks the deployed `a4e8d4` voice pack from `526.9 MB` to *470.0 MB* (`61 ms` cold load on Apple Silicon).

== Same-Model Two-Pass Self-Deliver & Closed-Loop Voice Dictation

Raw acoustic ASR is insufficient for real-world desktop dictation: spontaneous speech contains stacked hesitation fillers, mid-clause pause periods, implicit clause restatements (e.g., repairing a phrase without an explicit marker like "不对"), and cross-utterance in-place revisions (e.g., fixing an entity homophone or rolling back the last sentence). Legacy systems pile on brittle regex heuristics (Chime's own early postprocessor exceeded 1,184 lines of hand-crafted rules) or attempt single-pass end-to-end rewriting inside ASR. Both fail due to two structural contradictions:

#prop-box(
  "Design Principle 1 (Decoupled Acoustic–Delivery Self-Reuse)",
  [Single-pass ASR rewriting faces two irreconcilable trade-offs: *(i) Prefix-Lock vs. Global Rewrite*—streaming `LocalAgreement-2` caching freezes early tokens to keep latency low, preventing retrospective edits when a speaker backtracks late in an utterance; and *(ii) Context-Echo Contamination*—injecting prior committed prose (`prev:`) into an audio-conditioned decoder causes silence-onset prompt echoes and copies prior sentences into live dictation. Decoupling pure acoustic transcription (*Pass 1*) from text-only global delivery (*Pass 2*) on the *same* resident 28-layer Qwen3 decoder resolves both trade-offs at *0 MB* extra memory and disk overhead.],
)

#figure(
  fig-voice-deliver(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *Chime Deliver Protocol v1 (Same-Model Two-Pass Self-Deliver).* *Pass 1* runs pure acoustic decoding (`18L AuT` + `28L Decoder`) conditioned *only* on compact high-information bias terms (`terms:`), reusing `LocalAgreement-2` `StreamCache` (`2.09×` flush speedup) with zero prior-sentence leakage. On key-up (and on >16 s rolling long-form segments), *Pass 2* (`mode: deliver`) skips `AuT` entirely and reuses the *same* resident 28L decoder (`0 MB` extra RAM, `22–65 ms`) with full global visibility over `(terms, prev, draft)` to emit a MECE three-action output (`[APPEND]`, `[REWRITE]`, `[NOOP]`) coupled to a 100% offline personal bias loop.
  ],
) <fig-deliver>

*Chime Deliver Protocol v1 & MECE Three-Action Algebra (@fig-deliver).* We replace ad-hoc text heuristics with a compact, mutually exclusive, collectively exhaustive (MECE) protocol executed by the *exact same* resident `Qwen3-ASR-0.6B` weights:
- *Pass 1 (Audio $arrow.r$ Draft, `~82 ms` cached flush)*: Processes 16 kHz PCM conditioned strictly on compact high-information entity hints (`terms:`, never `prev:` or raw document tails). Because Pass 1 outputs raw acoustics rather than in-place rewrites, final key-up flush safely reuses `StreamCache` (cached 8.0 s `AuT` windows and `LocalAgreement-2` stable prefix tokens, `2.09×` faster than cold decoding).
- *Pass 2 (`mode: deliver`, Text $arrow.r$ Action, `22–65 ms`, `0 MB` RAM)*: Skips the 18-layer `AuT` encoder and runs text-only prefill + greedy decode over system prompt `mode: deliver` + optional `terms:` + verified intact `prev:` (rolling 1–3 sentences, $<= 160$ UTF-16 code units within a 25 s window) and user message `draft`. The model emits exactly one prefix:
  1. `[APPEND]<text>`: Clean written continuation (filler removal, pause-period smoothing, implicit restatement collapse, hard-negative protection when speech starts with `"不对"`/`"不是"`/`"算了"` as discourse disagreement rather than repair).
  2. `[REWRITE]<text>`: Replaces `prev` via a zero-flicker *minimal common-prefix UTF-16 suffix edit* (handling entity/homophone patching, slot updates, partial sentence rollback, anchor rollback, hybrid fix+continue, or empty deletion). A host safety invariant downgrades any `[REWRITE]` to `[APPEND]` whenever `prev` is absent.
  3. `[NOOP]`: Discards an aborted draft (`"呃……算了没事"`) silently while keeping `prev` untouched.
- *Long-Form Rolling Delivery & Systems Engineering*: Utterances exceeding 16 s split at low-energy boundaries (`10–14 s`) and pass each rolled segment through *both* Pass 1 and Pass 2 before committing. Four client-side fixes eliminate interaction lag: *(a)* fixing CJK pre-tokenization fragmentation (`is_alphabetic()` in `Qwen3Tokenizer::pre_tokenize`, restoring multi-char Chinese BPE tokens in Pass 2 prompts), *(b)* direct stdout-to-`SharedState` delivery (`0 ms` IPC hop) with `8 ms` `.finishing` polling, *(c)* offloading `AVAudioEngine` HAL spin-up to a dedicated `.userInteractive` queue (`80 ms` `Fn` hold threshold), and *(d)* queuing rapid back-to-back `Fn` presses arriving during `.finishing`.

*Protocol-Driven Teacher Synthesis, Data Hygiene & Joint Anti-Echo QAT.* Rather than relying solely on synthetic templates (Wave 5, `19K` pairs), we build a four-mode `Qwen3-8B` (BF16, SDPA) teacher factory generating `35K` organic Chinese and ZH-EN bilingual pairs—*(Mode A)* real-sentence $arrow.r$ messy spoken draft (`14K`), *(Mode B)* fresh bilingual technical/daily messy $arrow.r$ clean pairs (`10K`), *(Mode C)* organic multi-sentence `[REWRITE]` repairs (`6K`), and *(Mode D)* conversational hard-negative `[APPEND]` continuations (`5K`)—merged with `19K` structured real-corpus pairs (`54K` train + `55` disjoint evals). Early spot-auditing uncovered two critical data-hygiene failure modes: *(1)* unconstrained LLM teachers hallucinate extra clauses during Mode A corruption (eliminated by strict factual-fidelity prompting and length-ratio gating), and *(2)* `FLEURS` `transcription` strips internal commas whereas `raw_transcription` preserves them, while `AISHELL-1` lacks internal commas (resolved by reading `raw_transcription` and capping comma-less `AISHELL-1` inputs at $<= 22$ chars).

During compression, sequential multi-wave LoRA merging (Wave 3 $arrow.r$ 4 $arrow.r$ 5) inflated weight outliers, widening the 4-bit PTQ drop to `+1.14%` (`3.97%` $arrow.r$ `5.11%`), whereas naive 4-bit QAT using only `1.7B` speech distillation suffered *silence-prior forgetting*, regressing silence prompt echoes from `0/10` to `4/10` (@tab-deliver). Training in a *single clean run* from untouched `Qwen3-ASR-0.6B` followed by *Joint Group-64 Anti-Echo QAT* (retaining `35%` audio + silence anti-echo replay alongside `65%` `1.7B` distillation) resolves both failures simultaneously.

*Action-Prefix `4×` Weighting, Context-Aware ITN, Same-Basin Soup & Bilingual Acoustic Distillation (Waves 7–8).* Under uniform token CE (Wave 6), the 1–3 token action prefix (`[APPEND]`/`[REWRITE]`/`[NOOP]`) accounts for $< 5\%$ of sequence loss, causing late-step action drift (`FalseRew` `0/13` $arrow.r$ `4/13` at Step 1,200). Applying *`4×` loss weighting on the first 3 response tokens* while expanding the dataset by `+20K` surgical `Qwen3-8B` pairs (`74K` total + `75` disjoint evals)—spanning *Mode E* (`8K` context-aware bilingual ITN contrast: `Wave 6` / `v0.20.0` / `4-bit` / `61 ms` vs. strictly preserved Chinese idioms `一心一意` and vague counts `一两个`), *Mode F* (`6K` syntactic mid-phrase fake-period & dense filler stress), and *Mode G* (`6K` conversational hard negatives)—locks *75/75 (100%)* action accuracy and *0/18* false rewrites cleanly through QAT. Furthermore, averaging two converged late-basin Wave 7 checkpoints (`SOUP-2` over Steps 1,200 & 2,400) immediately smooths quantization outliers *before any QAT* (`5.18%` $arrow.r$ *4.44%* 4-bit PTQ `FLEURS` CER, `-0.74%`, with `SilEcho` `2/10` $arrow.r$ `0/10`), whereas averaging an unconverged early checkpoint (`s600 + s1200` in Wave 8) degrades (`4.81%` $arrow.r$ `5.42%`)—confirming the same-basin requirement across modalities. Finally, Wave 8 adds `2,000` 8-voice bilingual developer/AI audio clips (`Deliver`, `LoRA`, `QAT`, `StreamCache`, `building block`, `Typst`, `arXiv`) into `1.7B` acoustic distillation and bias replay, lifting biased technical-entity recall on a disjoint 30-clip benchmark from `69.3%` (base BF16) to *97.3%* (`73/75`).

*Zero-Weight Cursor-Guided Prompt-Lookup Speculative Decoding (`PLD`).* Because Pass 2 outputs copy 75–95% of their tokens monotonically from `(prev, draft)`, we implement zero-weight speculative verification directly on the resident decoder (`0 MB` extra RAM). Tracking a monotonic source cursor (preventing repeated high-frequency particles like `的`/`，` from colliding with earlier sentence occurrences), verifying `K = 6` contiguous draft tokens in a single fixed-shape (`L = 7`) Metal forward pass (avoiding JIT shape churn while slicing `lm_head` to active slots), and rewinding `KvCache::offset` in $O(1)$ on mismatch yields *100% bit-exact greedy equivalence* at *1.32×–1.91×* speedup (`204.0` $arrow.r$ *107.1 ms* on 163-char long dictation; `48.6` $arrow.r$ *31.2 ms* on hard-negatives).

*Closed-Loop Offline Personal Voice Bias Memory.* Four zero-cloud feedback channels continuously populate a single local SQLite personal voice bias store (`terms:`): *(1)* token-boundary entity diffs extracted from `[REWRITE]` (`F1` $arrow.r$ `Fn`), *(2)* Selection-as-Replace overrides (`selectedRange.length > 0` at `Fn`-down), *(3)* passive 20 s keyboard Backspace+retype phonetic repairs, and *(4)* single-shot pre-speech extraction of high-information entities (`log P < -4.25` or OOV) from focused document context—replacing arbitrary length heuristics (`len >= 3`) with an information-theoretic threshold.

= Experiments & Analysis

== Strictly Decontaminated 12,268-Query Evaluation Suite

All measurements execute natively in Rust on an Apple M5 Pro (`mlx-rs 0.34`, Metal GPU, single-actor execution, `beam_width = 8`):
- *Dev-1258*: 1,258 curated queries spanning 17 linguistic categories (spoken chat, classifiers, 的/地/得, verbal complements, homophones, polyphones, code-switching, Shuangpin, fuzzy rhymes, QWERTY typos, classical idioms).
- *Blind Holdout-1010*: 1,010 unseen whole sentences across 16 domains (0% sentence overlap with Dev-1258; all benchmark 5/8-grams excluded from neural training; rows never inspected during development).
- *Blind Holdout-10K*: 10,000 strictly blind open-domain sentences covering standalone prose, contextual dialogue, contextual single characters, polyphone heteronyms, and motor typos (paired with a 1,000-row stratified `dev10k_mini` split for fast ablations).

#figure(
  fig-evolution-and-pareto(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *(a)* End-to-end Top-1 accuracy progression across Chime architectural stages: moving from Stage-2 reranking (`6L`/`8L`) to Route A (`8L`/`28L`), `BI-18L`, `18L + 4B`, and finally *`BI-12L SOUP-50 + SNLM` + 481 MB `14B-BI-16L` QAT* lifts Blind Holdout-1010 from `71.39%` to *94.55%* (*+23.16* points). *(b)* Blind-1010 Pareto frontier (Acc\@1 vs. `p50` latency): solo `139.6 MB` `BI-12L SNLM` reaches *94.06%* at *91.9 ms*, while adding *481 MB* `14B-BI-16L` QAT surpasses `18L + 2.27 GB 4B` (*94.55%* vs. `94.36%`) at *36% lower p50* (`93.4 ms`) and *4.7× smaller* Tier-2 footprint.
  ],
) <fig-evol>

== Main Architectural Results

@tab-main and @fig-evol chart the full architectural progression across all three evaluation suites:

#figure(
  table(
    columns: (2.12fr, 0.78fr, 0.62fr, 0.62fr, 0.62fr, 0.62fr, 0.66fr),
    align: (left, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 3.1pt, y: 3.3pt),
    toprule,
    [], [], table.cell(align: center)[*Dev-1258*], table.cell(colspan: 2, align: center)[*Blind Holdout-1010*], table.cell(colspan: 2, align: center)[*Blind Holdout-10K*],
    [*Architectural Configuration*], [*Size*], [*Acc\@1*], [*Acc\@1*], [*p50*], [*Acc\@1*], [*Hit\@5*],
    midrule,
    [Stage-1 `CHIMED02` Lattice Only], [0 MB], [67.41%], [42.87%], [$< 1$ ms], [—], [—],
    [6L Stage-2 Reranker + Packs], [64.2 MB], [85.85%], [71.39%], [—], [—], [—],
    [8L 36K Stage-2 Reranker], [87.8 MB], [89.51%], [75.84%], [—], [66.45%], [—],
    [8L 36K *Route A Bayesian Beam*], [87.8 MB], [91.49%], [83.66%], [—], [75.31%], [87.58%],
    [28L `14B`-Distilled Route A], [256.7 MB], [93.16%], [90.00%], [\~240 ms], [79.70%], [87.36%],
    [`BI-18L` (`e8_l4`) Dual-Proposal], [190.3 MB], [93.80%], [90.59%], [141.6 ms], [80.93%], [90.58%],
    [`BI-18L` + Lossless Cache & Fixes], [190.3 MB], [95.31%], [92.28%], [148.7 ms], [81.55%], [91.05%],
    [`BI-18L` + Two-Tier `4B` (4-bit)], [190M + 2.27G], [95.63%], [94.36%], [147.0 ms], [*#h10k-t2-acc%*], [#h10k-t2-hit5%],
    [`BI-12L SOUP-50 + SNLM` Solo], [139.6 MB], [95.31%], [93.76%], [*91.9 ms*], [82.07%], [*91.25%*],
    [`BI-12L` + `14B-BI-16L` QAT], [140M + 481M], [*96.26%*], [94.36%], [93.4 ms], [—], [—],
    [*`BI-12L` Solo + DynEnt & CS*], [*139.6 MB*], [95.31%], [*94.06%*], [*91.9 ms*], [—], [—],
    [*`BI-12L` + `16L` QAT + DynEnt*], [*140M + 481M*], [96.10%], [*94.55%*], [*93.4 ms*], [—], [—],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *End-to-End Evaluation across 12,268 Strictly Decontaminated Queries* (native Rust + Apple Silicon Metal, `beam_width = 8`). Switching from Stage-2 reranking to Route A yields an immediate `+7.82` point leap (`8L`). Compressing `BI-18L` to `139.6 MB` `BI-12L SOUP-50 + SNLM` cuts footprint `-26.6%` and `p50` `-38.2%` while lifting solo Blind-1010 to *94.06%* (`MRR 0.9530`) and Blind-10K `Hit@5` to *91.25%* (`p99 769.9 ms` = `4.33×` faster than `18L + 4B`). Pairing with *481.3 MB* `14B-BI-16L` QAT reaches a record *94.55%* Blind-1010 (*MRR 0.9560*, `14.5%` escalation) at *36% lower p50* (`93.4 ms`) than `18L + 2.27 GB 4B`.
  ],
) <tab-main>

Three structural takeaways stand out from @tab-main:
1. *Decoding Formulation Dominates Parameter Count*: Replacing Stage-2 reranking with Route A on the *exact same* `87.8 MB` 8-layer model lifts Blind-1010 by *+7.82* points (`75.84%` $arrow.r$ `83.66%`) and Blind-10K by *+8.86* points (`66.45%` $arrow.r$ `75.31%`), confirming that lattice recall—not neural capacity—bottlenecks rerank-only IMEs.
2. *Solo 12-Layer `SNLM` Breaks the 18-Layer Frontier*: Without any Tier-2 model, `139.6 MB` `BI-12L SOUP-50 + SNLM` outperforms `190.3 MB` `BI-18L` by *+1.78* points on Blind-1010 (`92.28%` $arrow.r$ *94.06%*, `MRR 0.9530`, with `code_switch_mixed` climbing *+5.08%* to *93.22%*), beats `18L + 2.27 GB 4B` in Blind-10K `Hit@5` (*91.25%* vs. `91.05%`), and cuts Blind-10K `p50` *2.14×* (`193.8` $arrow.r$ *90.5 ms*) and `p99` *3.09×* (`2,381` $arrow.r$ *769.9 ms*), with incremental per-keystroke `p50` at *13.1 ms*.
3. *Sub-500 MB QAT Cascade Beats `2.27 GB 4B`*: Escalating only *14.5%* of queries (`+1.5 ms` median overhead: `91.9` $arrow.r$ *93.4 ms*), `481.3 MB` `14B-BI-16L` achieves *94.55%* Blind-1010 (*MRR 0.9560* vs. `0.9531` for `18L + 4B`) at *36% lower `p50`* (`93.4` vs. `147.0 ms`) and *41% lower `p99`* (`429.7` vs. `722.6 ms`). Four blind domains reach *100.00%* (`science_medical_legal`, `polyphone_context`, `idioms_classics`, `shuangpin_schemes`), while `homophone_minimal_pairs` reaches *98.08%* and `qwerty_motor_typos` / `fuzzy_dialect` hit *97.50%*.

== Component Ablations: Soup, Two-Tier Gating & Cross-Modal ASR

*Two-Parent Same-Basin Soup (@tab-soup).* Neither parent alone achieves the optimal calibration–knowledge balance: Parent A (`18L` $arrow.r$ `12L`, `logZ_std 0.132`) hits `93.56%` Blind-1010, whereas Parent B (`14B` $arrow.r$ `12L`, `logZ_std 0.257`) trades tighter calibration for world knowledge (`93.17%`). Equal-weight merging (`SOUP-50`) strictly dominates both parents (*93.76%* pre-DynEnt, *94.06%* with dynamic spans) at identical size and latency.

#figure(
  table(
    columns: (2.05fr, 0.62fr, 0.72fr, 0.72fr, 0.66fr),
    align: (left, right, right, right, right),
    stroke: none,
    inset: (x: 3.4pt, y: 3.2pt),
    toprule,
    [*Tier-1 `BI-12L` Born-Again Soup & DPO Ablation*], [*Size*], [*Dev-1258*], [*Blind-1010*], [*p50*],
    midrule,
    [`BI-18L` Baseline (`e8_l4`)], [190.3 MB], [95.31%], [92.28%], [148.7 ms],
    [Parent A: `18L` $arrow.r$ `12L` Born-Again (`logZ_std 0.132`)], [139.6 MB], [*95.39%*], [93.56%], [92.6 ms],
    [Parent B: `14B` $arrow.r$ `12L` Online (`logZ_std 0.257`)], [139.6 MB], [94.91%], [93.17%], [*90.5 ms*],
    [`SOUP-35` (65% A + 35% B)], [139.6 MB], [95.23%], [93.56%], [95.0 ms],
    [*`SOUP-50` (50% A + 50% B, base decoder)*], [*139.6 MB*], [95.31%], [*93.76%*], [91.9 ms],
    [`SOUP-50` + Beam-DPO (`beta=0.12`, +`16L` T2)], [139.6 MB], [—], [94.16%#super[†]], [94.2 ms],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Same-Basin `BI-12L` Born-Again Soup & Beam-DPO Ablation* (native Metal `beam_width = 8`, pre-DynEnt decoder). Merging `18L` $arrow.r$ `12L` (`SNLM` calibration) and `14B` $arrow.r$ `12L` (world knowledge) in a shared basin beats both parents and lifts solo Blind-1010 by `+1.48` points over `BI-18L` at `-26.6%` footprint. #super[†]Evaluated with `481 MB 14B-BI-16L` T2 (`94.16%` vs. `94.36%` for clean `SOUP-50` + `16L`).
  ],
) <tab-soup>

*Two-Tier Cascade Matrix & Gated Synergy (@tab-t2).* Across five Tier-2 backbones, `12L + 481 MB 14B-BI-16L` sits within *0.40%* of a `1.96 GB` vocab-pruned `Qwen3-4B-44.7K` reference (`94.55%` vs. `94.95%`) at one-quarter the footprint. On `dev10k_mini`, confidence-gated blending strictly beats 100% standalone `4B` replacement (`84.90%` vs. `83.00%`, `+1.90` pts; up to `85.20%` at $tau = 3.5$), confirming genuine two-tier ensemble synergy, while the `{的, 地, 得}` grammatical guard lifts `de_di_de_zai` from `93.0%` to *98.0%* on Dev (`96.0%` on Blind).

#figure(
  table(
    columns: (1.58fr, 0.50fr, 0.54fr, 0.62fr, 0.62fr, 0.78fr),
    align: (left, right, right, right, right, right),
    stroke: none,
    inset: (x: 2.2pt, y: 3.1pt),
    toprule,
    [*Two-Tier Configuration*], [*T2 MB*], [*Esc.%*], [*Blind*], [*MRR*], [*p50*],
    midrule,
    [`BI-18L` Solo], [0], [0.0%], [92.28%], [0.9409], [148.7 ms],
    [`BI-18L` + `1.7B` ($tau=3.0$)], [984], [18.7%], [93.96%], [0.9525], [155.3 ms],
    [`BI-18L` + `4B` ($tau=3.0$)], [2,270], [18.7%], [94.36%], [0.9531], [147.0 ms],
    [`BI-12L` Solo (`SOUP-50`)], [0], [0.0%], [93.76%], [0.9505], [*91.9 ms*],
    [`BI-12L` Solo (+ DynEnt)], [0], [0.0%], [94.06%], [0.9530], [*91.9 ms*],
    [`BI-12L` + `14B-BI-16L`], [481], [14.8%], [94.36%], [0.9543], [93.4 ms],
    [*`BI-12L` + `16L` + DynEnt*], [*481*], [*14.5%*], [*94.55%*], [*0.9560*], [*93.4 ms*],
    [_Ref:_ `12L` + `4B-44.7K`], [_1,960_], [_14.8%_], [_94.95%_], [_0.9580_], [_104.6 ms_],
    bottomrule,
  ),
  placement: top,
  caption: [
    *Two-Tier Cascade Matrix on Blind Holdout-1010* (all guarded with `{的, 地, 得}`). `12L + 481 MB 14B-BI-16L` ($tau=2.2, alpha=0.45$) reaches *94.55%* (*MRR 0.9560*)—surpassing `18L + 2.27 GB 4B` at *4.7× smaller* Tier-2 footprint and *36% lower p50*.
  ],
) <tab-t2>

*Cross-Modal ASR Mixed-Precision & Metal Runtime Ablations (@tab-voice).* Both panels of @tab-voice confirm our §4.4 findings: protecting tied embeddings at 8-bit (`a4e8d4`) is necessary and sufficient to preserve rare bilingual tokens (`Qwen3`) at `3.0×` lower weight size than FP16, while batched windowed `AuT`, chunked `KvCache`, and `async_eval` pipelining reduce warm Metal ASR inference latency by *19.0%–26.0%* (`RTF 0.0127–0.0135`, bit-exact parity).

#figure(
  table(
    columns: (1.76fr, 0.72fr, 0.78fr, 0.88fr, 0.96fr),
    align: (left, right, right, right, left),
    stroke: none,
    inset: (x: 4.0pt, y: 3.0pt),
    toprule,
    table.cell(colspan: 5, align: left)[*(a) Tied-Embedding Mixed-Precision Ablation (`Qwen3-ASR-0.6B`, `group_size = 64`)*],
    [*Quantization Scheme*], [*Weights*], [*Peak RAM*], [*Mean RTF*], [*Rare Token (`Qwen3`)*],
    midrule,
    [`fp16` (Reference)], [1,564.9 MB], [1.89 GB], [0.0338], [`Qwen3` (exact)],
    [`a4e4d4` (AuT 4 / Emb 4 / Dec 4)], [449.1 MB], [0.81 GB], [0.0258], [#text(fill: rgb("#be123c"))[Degraded (`鲲`)]],
    [`a8e4d4` (AuT 8 / Emb 4 / Dec 4)], [539.2 MB], [0.90 GB], [0.0276], [#text(fill: rgb("#be123c"))[Degraded (`鲲`)]],
    [*`a4e8d4` (AuT 4 / Emb 8 / Dec 4)*], [*526.9 MB*], [*0.88 GB*], [*0.0277*], [*`Qwen3` (matches FP16)*],
    midrule,
    table.cell(colspan: 5, align: left)[*(b) Pure-Rust Metal Runtime Optimizations (`a4e8d4`, Apple M5 Pro, 100% Token Parity)*],
    [*Utterance Benchmark*], [*Dur.*], [*Baseline*], [*Optimized*], [*Latency Delta*],
    midrule,
    [`mix_dev2` (Bilingual Dev)], [7.5 s], [125.5 ms (`0.0167`)], [*101.6 ms (`0.0135`)*], [*-19.0%*],
    [`mix_ai` (Tech + Context Bias)], [9.2 s], [145.8 ms (`0.0159`)], [*116.4 ms (`0.0127`)*], [*-20.2%*],
    [`zh_long` (Long Chinese Prose)], [19.3 s], [345.6 ms (`0.0180`)], [*255.9 ms (`0.0133`)*], [*-26.0%*],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Cross-Modal Validation on `Qwen3-ASR-0.6B`.* *(a)* Elevating only tied `embed_tokens/lm_head` to 8-bit (`a4e8d4`) mirrors text Pinyin `e8_l4`, eliminating rare-token collapse (`Qwen3` $arrow.r$ `鲲`) even where an 8-bit audio encoder (`a8e4d4`) fails. *(b)* Single-pass batched windowed `AuT`, 256-token chunked `KvCache`, and double-buffered `async_eval` pipelining achieve `RTF 0.0127–0.0135` (`-19.0%` to `-26.0%`, RTF in parentheses).
  ],
) <tab-voice>

== Voice Self-Deliver, Joint Anti-Echo QAT, Bilingual Distillation & Pareto Ablations

@tab-deliver consolidates our complete Wave 5–8 unified ablation matrix across `FLEURS` bilingual raw CER, 10-clip silence anti-echo (`SilEcho`), a strictly disjoint 30-clip `Bilingual-Tech-30` benchmark (75 developer/AI technical entities evaluated both unbiased and with entity biasing), and the full 75-case `Deliver-75` suite (MECE action accuracy, 18 conversational hard negatives, 6 Arabic-digit ITN positives, 4 Chinese-numeral preservation negatives, and 5 syntactic mid-phrase pause-period stress tests), alongside native Apple Silicon Metal runtime latency. Four findings stand out:
1. *Joint Anti-Echo QAT & Action-`4×` Weighting Eliminate Both Quantization Failure Modes*: Stacked Wave 3 $arrow.r$ 4 $arrow.r$ 5 LoRA PTQ degraded `FLEURS` CER to `5.11%`, while naive 4-bit QAT (`100%` `1.7B` distillation) regressed `SilEcho` to `4/10`. Adding `35%` audio/silence replay (Wave 6) restores `0/10` silence echoes, while adding *`4×` action-prefix loss weighting* + `20K` surgical ITN/pause/hard-negative contrast pairs (Wave 7) slashes `Deliver-75` CER by *-3.36%* (`11.89%` $arrow.r$ *8.53%*), locks *75/75 (100%)* action accuracy and *0/18* false rewrites in 4-bit, lifts exact Arabic-digit ITN from `0/6` to *4/6* while preserving *4/4* Chinese idioms/vague counts, and achieves *5/5* mid-phrase pause-period cleanup.
2. *Same-Basin `SOUP-2` Smooths 4-Bit Outliers Prior to QAT*: Averaging two converged Wave 7 checkpoints (`s1200 + s2400`) immediately cuts pre-QAT 4-bit `FLEURS` CER by *-0.74%* (`5.18%` $arrow.r$ *4.44%*) and lowers `SilEcho` (`2/10` $arrow.r$ `0/10`) with zero QAT steps, and subsequent QAT pushes `Deliver-75` CER down to *7.89%* (`75/75`, `0/18`).
3. *Bilingual Technical Audio Distillation & Frozen-Encoder `a8e8d4` Pareto Frontier*: Mixing `2,000` 8-voice bilingual technical speech clips into Wave 8 boosts biased technical-entity recall from `69.3%` (1.56 GB base BF16) and `85.3%` (Waves 6–7) to *97.3% (`73/75`)* even at `380 MB` (`a4e4d4`) and `470 MB` (`a4e8d4`), while slashing `Deliver-75` CER to a series-low *7.59%–7.63%*. Crucially, because `AuT` is frozen during QAT, elevating *only* `AuT` from 4-bit to 8-bit (`a8e8d4`, `559 MB`, `+89 MB`, zero per-token decoder overhead) cuts `FLEURS` CER by *-0.34%* (`4.84%` $arrow.r$ *4.50%*, within `0.28%` of 1.56 GB BF16) and cuts biased bilingual technical CER to *2.48%* (`2.37×` lower error than base BF16's `5.89%`).
4. *Joint Encoder-Decoder QAT, Pro-1.7B Knowledge Distillation & Dual-Tier Voice Frontier (Waves 9–15)*: Unlocking joint `AuT` + decoder Group-64 STE QAT shrinks the 4-bit vs. 8-bit encoder gap by *12×* (`Wave 9–10`, pushing biased `Bilingual-Tech-30` CER to *0.85%* at `98.7%` recall). Scaling the same recipe to *`Qwen3-ASR-1.7B` (`Pro 1.7B` S2 Joint QAT, `1.16 GB` `a4e8d4`)* drives real human Mandarin–English code-switched `ASCEND-Mixed-Test-50` CER down to *5.79%*, `FLEURS` to *4.71%*, `Deliver-75` CER to *5.04%* (*75/75*, *0/18* FR, *0/10* Sil.), and `W12-Grad24` to *24/24*. Distilling that converged `Pro 1.7B` teacher online into `0.6B` (`Wave 15 S1`, `460 MB` `a4e8d4`) cuts real-speech `ASCEND` CER *2.1×* (`17.22%` $arrow.r$ *8.10%*) while locking *75/75 (100%)* `Deliver-75` (`5.58%` CER, `23/24` graduation).
5. *Sub-100 ms Interactive Voice Latency with Zero-Weight Cursor-Guided `PLD` & `EAGLE-3` TTT-4 Draft Heads*: On Apple Silicon Metal (`a4e8d4-g64`), cold load takes *60–63 ms*, `StreamCache` flush reuse accelerates 15 s Pass 1 release *2.09×* (`171.2` $arrow.r$ *81.9 ms*, bit-exact), and zero-weight *Cursor-Guided `PLD`* (`K = 6`, `L = 7`, `0 MB` extra RAM) accelerates Pass 2 *1.32×–1.91×* (`204.0` $arrow.r$ *107.1 ms* on 163-char dictation, `48.6` $arrow.r$ *31.2 ms* on hard negatives) with 100% bit-exact greedy parity. For Pass 1 autoregressive decoding, lightweight 1-layer `EAGLE-3` TTT-4 draft heads (`13.1M` for `0.6B`, `33.6M` for `1.7B`) reach *2.702* (`0.6B`) and *2.165* (`1.7B`) expected accepted tokens per verification step.

#figure(
  table(
    columns: (1.88fr, 0.56fr, 0.56fr, 0.44fr, 0.96fr, 0.56fr, 0.50fr, 0.46fr, 0.46fr),
    align: (left, right, right, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 2.2pt, y: 2.9pt),
    toprule,
    table.cell(colspan: 9, align: left)[*(a) Unified Voice Ablation & Group-64 Quantization Pareto Matrix (`120K`-Vocab `Qwen3-ASR-0.6B`, `Deliver-75` & `Bilingual-Tech-30`)*],
    [*Stage / Quantization*], [*Size*], [*FLEURS*], [*Sil.*], [*Tech Biased CER/Rec*], [*Deliv*], [*Act*], [*FR*], [*ITN*],
    midrule,
    [Base `0.6B` (0-shot BF16)], [1,565M], [4.22%], [0/10], [5.89% / 69.3%], [52.90%], [0/75], [0/18], [0/6],
    [Wave 5 PTQ (stacked LoRA)], [470M], [5.11%], [0/10], [—], [—], [—], [—], [—],
    [Wave 5 Naive QAT (no replay)], [470M], [4.54%], [#text(fill: rgb("#be123c"))[4/10]], [—], [—], [—], [—], [—],
    [Wave 6 Anti-Echo QAT (`a4e8d4`)], [470M], [4.81%], [0/10], [4.03% / 85.3%], [11.89%], [74/75], [1/18], [0/6],
    [Wave 7 `SOUP-2` Pre-QAT (`a4e8d4`)], [470M], [*4.44%*], [0/10], [—], [10.83%], [73/75], [2/18], [—],
    [Wave 7 Best-1 + `Act-4×` QAT], [470M], [4.65%], [0/10], [4.50% / 85.3%], [8.53%], [*75/75*], [*0/18*], [*4/6*],
    [Wave 7 `SOUP-2` + `Act-4×` QAT], [470M], [5.15%], [0/10], [4.50% / 81.3%], [7.89%], [*75/75*], [*0/18*], [*4/6*],
    [Wave 8 + TechAudio (`a4e4d4`)], [*380M*], [4.93%], [0/10], [3.49% / *97.3%*], [*7.59%*], [*75/75*], [*0/18*], [*4/6*],
    [*Wave 8 + TechAudio (`a4e8d4`)*], [*470M*], [4.84%], [*0/10*], [3.41% / *97.3%*], [*7.63%*], [*75/75*], [*0/18*], [*4/6*],
    [*Wave 8 + TechAudio (`a8e8d4`)*], [559M], [*4.50%*], [*0/10*], [2.48% / 96.0%], [7.63%], [*75/75*], [*0/18*], [*4/6*],
    [Wave 10 Joint QAT (`a8e8d4`)], [550M], [4.81%], [*0/10*], [*0.85%* / *98.7%*], [8.48%], [74/75], [*0/18*], [*4/6*],
    [*Wave 15 `0.6B` Pro-KD (`a4e8d4`)*], [*460M*], [5.30%], [*0/10*], [ASCEND *8.10%*], [*5.58%*], [*75/75*], [*0/18*], [23/24],
    [*Mac Pro `1.7B` S2 QAT (`a4e8d4`)*], [1.16G], [*4.71%*], [*0/10*], [ASCEND *5.79%*], [*5.04%*], [*75/75*], [*0/18*], [*24/24*],
    midrule,
    table.cell(colspan: 9, align: left)[*(b) Pure-Rust Metal Runtime Latency (`470.0 MB` `a4e8d4-g64`, Apple Silicon, 100% Bit-Exact Verification)*],
    table.cell(colspan: 4)[*Pass / Workload*], table.cell(colspan: 2, align: right)[*Baseline $arrow.r$ Opt.*], table.cell(colspan: 3, align: left)[#h(6pt)*Speedup & Parity*],
    midrule,
    table.cell(colspan: 4)[Cold Pack Load / Pass 1 `zh_long` (`19.3 s`)], table.cell(colspan: 2, align: right)[*60 ms* / *214 ms*], table.cell(colspan: 3, align: left)[#h(6pt)`RTF 0.0111` (warm worker)],
    table.cell(colspan: 4)[Pass 1: 15 s Stream Preview / Cached Flush], table.cell(colspan: 2, align: right)[`171.2` $arrow.r$ *81.9 ms*], table.cell(colspan: 3, align: left)[#h(6pt)*2.09×* (`67.9 ms` preview, exact)],
    table.cell(colspan: 4)[Pass 2 (`PLD`, `K=6`): Hard-Neg / 2-Sent `[REWRITE]`], table.cell(colspan: 2, align: right)[`48.6` $arrow.r$ *31.2 ms*], table.cell(colspan: 3, align: left)[#h(6pt)*1.56×* / *1.43×* (`64.6` $arrow.r$ `45.1 ms`)],
    table.cell(colspan: 4)[Pass 2 (`PLD`, `K=6`): 163-Char Long Dictation], table.cell(colspan: 2, align: right)[`204.0` $arrow.r$ *107.1 ms*], table.cell(colspan: 3, align: left)[#h(6pt)*1.91×* (`0 MB` RAM, 100% bit-exact)],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Voice Self-Deliver Protocol, Joint Anti-Echo QAT, Bilingual Distillation & Quantization Pareto Matrix.* *(a)* Evaluated uniformly on `FLEURS` raw CER, 10 silence-echo probes (`Sil.`), `Bilingual-Tech-30` (75 technical entities; unbiased CER also drops from `8.61%` base to *6.51%* on Wave 8 `a8e8d4`), and `Deliver-75` (`Deliv` CER, MECE `Act`, hard-negative false rewrites `FR`, Arabic-digit `ITN`; all Waves 6–8 preserve *4/4* Chinese idioms/vague counts and *5/5* mid-phrase pause cleanup). *(b)* Pure-Rust `mlx-rs 0.34` latencies on Apple Silicon; Cursor-Guided `PLD` (`K = 6`, `L = 7`) matches greedy decoding bit-for-bit at `0 MB` extra memory.
  ],
) <tab-deliver>

== Controlled Negative & Exploratory Results (H1–H6)

Reporting negative experiments is essential to clarify where our gains originate. @tab-neg consolidates six controlled probes spanning `BI-18L` (H1–H3) and `BI-12L` (H4–H6):

#figure(
  table(
    columns: (2.15fr, 0.68fr, 0.80fr, 1.32fr),
    align: (left, right, right, left),
    stroke: none,
    inset: (x: 3.4pt, y: 3.2pt),
    toprule,
    [*Controlled Negative / Exploratory Probe*], [*Size*], [*Key Metric*], [*Diagnosis & Outcome*],
    midrule,
    [H1: End-to-end Pinyin$arrow.r$Char `BI-18L` (20M tok)], [190 MB], [#text(fill: rgb("#be123c"))[Regressed]], [Weak scheme/typo transfer; rejected],
    [H2: 40M 6-source `14B` Soft-KL + Soup (`BI-18L`)], [190 MB], [94.28% Dev], [Flat vs. `94.44%` baseline under PTQ],
    [H3: PTQ sweep (`e8_l4_g32` / `e8_l6` / `mlx8`)], [207–325 MB], [93.7–94.3%], [`+0.0%` Acc\@1 at `+135 MB`; `e8_l4` optimal],
    [H4: On-Policy `14B` Beam-DPO on `SOUP-50`], [140 MB], [92.2% win], [Tech `83.3%`, chat `-1.4%`; deferred],
    [H5: 8L Non-AR Pinyin Bi-Encoder (120K sent.)], [313 MB], [49.02% EM], [`89.5%` char; memorizes (`loss 0.03`), needs 1M+],
    [H6: 8L `14B` Bidir Listwise Judge (`4.85 ms`)], [313 / \~95 MB], [*32.6% rescue*], [`99.65%` val, `0.11%` reg; future ultra-light T2],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Controlled Negative & Exploratory Probes (H1–H6).* H1–H3 establish `e8_l4` Pareto optimality under single-pass PTQ on `BI-18L`; H4–H6 diagnose Beam-DPO register trade-offs, non-autoregressive P2C data hunger, and the promise of a `~95 MB` 4-bit Bidirectional Listwise Judge.
  ],
) <tab-neg>

- *H1–H3 (Single-Pass PTQ Ceiling on `BI-18L`)*: End-to-end P2C conditioning (H1) degraded typo/Shuangpin generalization relative to Bayesian factorization; scaling single-pass `14B` distillation to 40M tokens (H2) or upgrading block precision to 6-bit/8-bit (`+135 MB`, H3) yielded zero Acc\@1 gain, establishing that *progressive Born-Again QAT + `SNLM`*—not extra PTQ bits—unlocks the `BI-12L` jump.
- *H4 (On-Policy `14B` Beam-DPO)*: Fine-tuning `SOUP-50` for 500 steps with DPO @rafailov2023dpo (`beta = 0.12`) on `14B`-preferred vs. Tier-1-confused homophone pairs achieved `92.2%` pairwise win rate and boosted blind `tech_engineering` (`+3.33%` to *83.33%*) and `code_switch_mixed` (`+1.69%`), yet synthetic single-character contrast pairs slightly overfit `everyday_chat` (`-1.4%`), yielding `94.16%` overall vs. `94.36%` for clean `SOUP-50`.
- *H5 (Non-Autoregressive 8L Pinyin Bi-Encoder)*: To test single-pass bidirectional decoding without left-to-right myopia, we trained an 8-layer Qwen3-derived encoder mapping 429 Pinyin syllables to 8,498 Hanzi characters on 120K sentences. While character accuracy reached *89.46%*, full-sentence exact match stalled at *49.02%* (`20%` on myopia probes) as training loss collapsed to `0.03`—quantifying a $approx 10 times$ data-efficiency gap versus Bayesian Route A.
- *H6 (8L `14B`-Distilled Bidirectional Listwise Judge)*: In contrast, distilling `Qwen3-14B-Base` listwise scores over Tier-1 top-$K$ hypotheses into an 8-layer bidirectional cross-encoder (`313 MB` FP16 / `~95 MB` 4-bit) reached *99.65%* validation accuracy, *0.11%* false-regression rate on Tier-1 wins, and rescued *14/43 (32.6%)* of residual `SOUP-50` Dev failures in *4.85 ms*—pointing toward sub-100 MB Tier-2 rerankers.

= Discussion & Limitations

*Unified Keyboard–Voice Frontier & Remaining Headroom.* On the keyboard path, compressing Tier-2 from `2.27 GB` to `481.3 MB` (`0.0049 nats` QAT gap) makes high-accuracy cascading viable on 16 GB laptops, and our exploratory H6 Bidirectional Listwise Judge (`~95 MB` 4-bit, `4.85 ms`, `32.6%` error rescue) points toward non-autoregressive Tier-2 reranking. On the voice path, Joint Encoder-Decoder QAT (`Waves 9–15`) closes the 4-bit vs. 8-bit `AuT` gap by `12×` and enables a clean dual-tier deployment (`460 MB` Pro-distilled `Wave 15 0.6B` for mobile/laptops and `1.16 GB` `Pro 1.7B` for flagship Macs), while `EAGLE-3` TTT-4 draft heads (`2.70` / `2.17` tok/verify) bring speculative decoding to Pass 1. Extending both engines to stricter mobile extension memory budgets (sub-60 MB iOS keyboard extensions with background CPU/AMX voice offload) and multi-layer `EAGLE-3` tree verification remain active systems directions.

*Local Privacy & Reproducibility.* Because every inference stage—symbolic lattice, `BI-12L SNLM`, Multi-LoRA personalization, `EAGLE-1L` / `SmartPunct` heads, `14B-BI-16L` Tier-2, `Qwen3-ASR-0.6B` Pass 1/Pass 2 Self-Deliver with Cursor-Guided `PLD`, and closed-loop personal voice bias learning—executes 100% locally on Apple Silicon with zero telemetry or cloud round-trips, strong open-domain accuracy incurs zero privacy trade-off. All code, training and data-synthesis recipes, quantization scripts, and evaluation harnesses are publicly released at `github.com/tyrchen/chime`.

= Conclusion

Chime demonstrates that co-designing constrained decoding, self-normalizing distillation, quantization-aligned adaptation, and weight/representation reuse resolves the latency–memory–accuracy trilemma across both client-side Pinyin typing and offline voice dictation. On the keyboard path, *Bayesian Route A beam search* with native Metal *`SNLM` sparse candidate gathering* and lossless transition-indexed caching, *two-parent Born-Again 12-layer `SOUP-50` distillation* (`139.6 MB`), *Q4-manifold & `SNLM`-anchored Rank-Stacked Multi-LoRA* (`4.14 MB`, `7.60×` speedup), *shared-state `EAGLE-1L` & `SmartPunct` heads*, and a *481.3 MB `14B-BI-16L` Group-64 QAT Tier-2* achieve *94.06%* solo and *94.55%* Two-Tier accuracy on Blind Holdout-1010 (`MRR 0.9560`, `93.4 ms` p50, `13.1 ms/keystroke`), *96.26%* on Dev-1258, and *91.25% `Hit@5`* solo on Blind Holdout-10K. On the voice path, transferring the same tied-embedding mixed-precision law and introducing *Chime Deliver Protocol v1*—reusing the resident `Qwen3-ASR` decoder (*0 MB* extra RAM) accelerated *1.32×–1.91×* by zero-weight *Cursor-Guided `PLD`* (`100%` bit-exact) and trained with `Pro 1.7B` teacher distillation and Joint Encoder-Decoder Group-64 QAT—delivers *75/75 (100%)* MECE action accuracy, *0/18* false rewrites, *0/10* silence echoes, *5.58%* / *5.04%* `Deliver-75` CER, and *8.10%* / *5.79%* real-speech `ASCEND` code-switched CER across dual-tier `460 MB` (`0.6B`) and `1.16 GB` (`1.7B`) 100% offline Apple Silicon runtimes.

#{
  set text(size: 7.9pt)
  set par(leading: 0.42em, spacing: 0.34em)
  bibliography("refs.bib", title: "References", style: "association-for-computing-machinery")
}
