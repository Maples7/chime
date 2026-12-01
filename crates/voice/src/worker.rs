//! Isolated `Chime --voice-worker` subprocess main loop.
//!
//! Runs MLX `Qwen3-ASR-0.6B` completely out-of-process from the IMK daemon so:
//! - Idle exit (default 120s) returns 100% of Metal unified memory to macOS.
//! - Any Metal/OOM fault can never crash keyboard typing.
//! - Consecutive dictations within the warm window reuse resident weights with ~0 ms load time.

use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crate::{
    VoiceError, VoiceOutputStyle,
    mel::{SAMPLE_RATE, compress_long_silences, find_low_energy_split, has_speech_energy},
    model::{Qwen3AsrEngine, StreamCache},
    phonetic_rag::PhoneticMemoryIndex,
    postprocess::clean_transcript_with_style,
    protocol::{
        HostMsg, InboundHostFrame, VoiceDebugTrace, WorkerMsg, read_host_frame, write_json_frame,
    },
};

/// Default idle warm-residency timeout (`120` seconds) before the worker exits to reclaim RAM.
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 120;
/// Minimum interval between incremental streaming preview decodes (`180 ms`, ~5.5 FPS smooth
/// updates via `LocalAgreement-2` stable-prefix parallel prefill with low GPU contention on
/// key-up flush).
const STREAM_PREVIEW_INTERVAL: Duration = Duration::from_millis(180);
/// Minimum newly captured audio (`0.18 s`) before triggering another live preview decode.
const STREAM_MIN_NEW_SAMPLES: usize = (SAMPLE_RATE * 18) / 100;
/// Minimum captured audio (`0.28 s`) before firing the very first preview (guarded by
/// `has_speech_energy` and Wave 5+ `0/10` silence-echo training).
const FIRST_PREVIEW_MIN_SAMPLES: usize = (SAMPLE_RATE * 28) / 100;
/// Maximum active audio window (`36 s`) before committing a low-energy prefix chunk, keeping
/// virtually all natural 15–35 s multi-clause dictations inside one cohesive Pass 2 global
/// delivery pass without mid-sentence chunk-boundary period breaks.
const MAX_ACTIVE_WINDOW_SAMPLES: usize = SAMPLE_RATE * 36;
/// Minimum prefix chunk length when rolling a long utterance (`24 s`).
const ROLL_MIN_SAMPLES: usize = SAMPLE_RATE * 24;
/// Maximum split search point (`32 s`).
const ROLL_MAX_SAMPLES: usize = SAMPLE_RATE * 32;

/// Exact ASCII prefixes for Chime Deliver Protocol v1 (MECE 3-action algebra) and Wave 4
/// single-pass `[REPLACE]` backwards compatibility.
const REPLACE_PREFIX: &str = "[REPLACE]";
const APPEND_PREFIX: &str = "[APPEND]";
const REWRITE_PREFIX: &str = "[REWRITE]";
const NOOP_PREFIX: &str = "[NOOP]";

#[derive(Debug, Clone, PartialEq, Eq)]
enum DeliverAction<'a> {
    Append(&'a str),
    Rewrite(&'a str),
    Noop,
}

/// Parses Pass 2 (`mode: deliver`) MECE 3-action output (`[APPEND]`, `[REWRITE]`, `[NOOP]`).
///
/// Safety invariant: when `allow_rewrite` is `false` (no `prev:` utterance was provided to the
/// model), `[REWRITE]` is downgraded to `Append` so the host can never delete unrelated text.
fn parse_deliver_output(raw: &str, allow_rewrite: bool) -> DeliverAction<'_> {
    let trimmed = raw.trim();
    if trimmed == NOOP_PREFIX || trimmed.starts_with(NOOP_PREFIX) {
        return DeliverAction::Noop;
    }
    if let Some(rest) = trimmed.strip_prefix(REWRITE_PREFIX) {
        let body = rest.trim_start();
        if allow_rewrite {
            return DeliverAction::Rewrite(body);
        }
        return DeliverAction::Append(body);
    }
    if let Some(rest) = trimmed.strip_prefix(APPEND_PREFIX) {
        return DeliverAction::Append(rest.trim_start());
    }
    if let Some(rest) = trimmed.strip_prefix(REPLACE_PREFIX) {
        let body = rest.trim_start();
        if allow_rewrite {
            return DeliverAction::Rewrite(body);
        }
        return DeliverAction::Append(body);
    }
    DeliverAction::Append(trimmed)
}

/// Builds the exact Pass 2 (`mode: deliver`) system prompt mirrored token-for-token with
/// `tools/train_asr_wave5_deliver.py::build_deliver_prompt_text`, optionally prepending lifetime
/// personal entities retrieved via `< 0.5 ms` Phonetic RAG (`Pass 1 -> Pass 2`).
fn build_deliver_system_prompt_with_rag(
    system_prompt: &str,
    rag_terms: &[String],
    prev_commit: &str,
) -> String {
    let mut lines = Vec::with_capacity(3);
    lines.push("mode: deliver".to_string());

    // Merge phonetically retrieved lifetime personal CJK terms FIRST (guaranteed phonetic match
    // against this exact Pass 1 draft), followed ONLY by ASCII / alphanumeric tech terms from line
    // 1 (`Fn`, `Colab`, `worktree`, `A100`). Never inject unrelated pure-CJK global words into
    // Pass 2 when `rag_terms` did not match `draft` — that caused prompt-echo `[REWRITE]`
    // hallucinations on short utterances (flight-recorder #64: `瘦金体。似乎。全跑。越好。`).
    let mut merged: Vec<String> = Vec::with_capacity(14);
    for t in rag_terms {
        let trimmed = t.trim();
        if !trimmed.is_empty() && !merged.iter().any(|x| x == trimmed) {
            merged.push(trimmed.to_string());
        }
    }
    if let Some(first_line) = system_prompt.lines().next().map(str::trim)
        && !first_line.is_empty()
        && !first_line.starts_with("memory:")
    {
        for part in first_line.split(',') {
            let trimmed = part.trim();
            let has_ascii_alnum = trimmed.chars().any(|c| c.is_ascii_alphanumeric());
            if has_ascii_alnum && !merged.iter().any(|x| x == trimmed) {
                merged.push(trimmed.to_string());
                if merged.len() >= 14 {
                    break;
                }
            }
        }
    }
    if !merged.is_empty() {
        let terms_line = merged.join(", ");
        if terms_line.chars().count() <= 160 {
            lines.push(format!("terms: {terms_line}"));
        }
    }
    let prev = prev_commit.trim();
    if !prev.is_empty() {
        lines.push(format!("prev: {prev}"));
    }
    lines.join("\n")
}

/// Counts substantive content characters (excluding hesitation fillers and punctuation) for
/// anti-truncation and anti-swallow guards.
fn count_substantive_chars(text: &str) -> usize {
    text.chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '，' | '。'
                        | '！'
                        | '？'
                        | '、'
                        | '；'
                        | '：'
                        | '…'
                        | ','
                        | '.'
                        | '!'
                        | '?'
                        | ';'
                        | ':'
                        | '呃'
                        | '嗯'
                        | '啊'
                        | '哦'
                        | '噢'
                        | '哎'
                        | '唉'
                        | '哼'
                )
        })
        .count()
}

/// Hard safety guard against Pass 2 accidentally swallowing a meaningful utterance with `[NOOP]`.
///
/// Only permits `[NOOP]` when the draft is very short after stripping hesitation fillers &
/// punctuation (`<= 4` meaningful chars) OR explicitly contains a spoken abort phrase (`算了`,
/// `没事`, `不用写`, `取消`, `别写`, `没啥`, `忘了吧`, `不说了`, `划掉`). Substantive
/// utterances that mistakenly trigger `[NOOP]` fall back cleanly to `[APPEND]`.
fn should_allow_noop(draft: &str) -> bool {
    const ABORT_CUES: &[&str] = &[
        "算了",
        "没事",
        "不用写",
        "别写",
        "取消",
        "没啥",
        "忘了吧",
        "不说了",
        "划掉",
        "先不写",
        "算了吧",
        "不要了",
        "没事了",
    ];
    let trimmed = draft.trim();
    if trimmed.is_empty() {
        return true;
    }
    if ABORT_CUES.iter().any(|cue| trimmed.contains(cue)) {
        return true;
    }
    count_substantive_chars(trimmed) <= 4
}

/// Returns `true` when `draft` contains an explicit mid-sentence self-correction (`不对` /
/// `说错了` / `应该是` / `改成` / `换成`) followed by `>= 4` substantive replacement chars (e.g.
/// flight-recorder #29: `...吞数字，那接下来我会，呃，不对，呃，我不知道它会不会吞，呃，文字。`),
/// yet Pass 2 kept the pre-correction clause and prematurely hit EOS before the correction tail.
fn dropped_self_correction_tail(draft: &str, body: &str) -> bool {
    const SELF_CORRECTION_CUES: &[&str] = &["不对", "说错了", "写错了", "应该是", "改成", "换成"];
    let Some(cue_end) = SELF_CORRECTION_CUES
        .iter()
        .filter_map(|cue| draft.rfind(cue).map(|pos| pos + cue.len()))
        .max()
    else {
        return false;
    };
    let post_chars: Vec<char> = draft[cue_end..]
        .chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '，' | '。'
                        | '！'
                        | '？'
                        | '、'
                        | ','
                        | '.'
                        | '!'
                        | '?'
                        | '呃'
                        | '嗯'
                        | '啊'
                        | '吧'
                        | '呢'
                        | '嘛'
                )
        })
        .collect();
    if post_chars.len() < 4 {
        return false;
    }
    let body_tail: String = body
        .chars()
        .rev()
        .take(post_chars.len().saturating_add(16))
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    let tail_window: &[char] = &post_chars[post_chars.len().saturating_sub(4)..];
    let tail_kept = tail_window
        .iter()
        .filter(|&&c| body_tail.contains(c))
        .count();
    if tail_kept.saturating_mul(100) < tail_window.len().saturating_mul(50) {
        return true;
    }
    // Check contiguous final bigrams (`文字` / `吞文`) so a shared character from the
    // pre-correction phrase (`数字` sharing `字`) cannot mask a swallowed self-correction tail.
    // Skip when the final bigram is purely Chinese numerals that ITN legitimately rewrites to ASCII
    // digits.
    let is_zh_numeral = |c: char| "零一二两三四五六七八九十百千万点".contains(c);
    let last_two: String = post_chars[post_chars.len() - 2..].iter().collect();
    let prev_two: String = post_chars[post_chars.len() - 3..post_chars.len() - 1]
        .iter()
        .collect();
    let last_is_numeral = last_two.chars().all(is_zh_numeral);
    !last_is_numeral && !body_tail.contains(&last_two) && !body_tail.contains(&prev_two)
}

/// Permanent safety circuit breaker (#52): catches premature EOS right at a trailing hesitation
/// (`...让 GPU 能够，呃，去干那些，有高价值的事情。` -> `...让 GPU 能够。`) where overall
/// retention is high (`~88%`) yet the entire final substantive clause (`>= 6` content chars) was
/// silently dropped. Explicitly exempts Mode-K spoken gloss endings (`骨头的骨、架子的架`,
/// `工作的那个Work`) and numeral/ITN endings so native model polish is never blocked.
fn dropped_trailing_clause(draft: &str, body: &str) -> bool {
    const GLOSS_EXEMPT_CUES: &[&str] = &[
        "的那个",
        "那个",
        "的骨",
        "的架",
        "的张",
        "的李",
        "的伟",
        "的基",
        "的座",
        "的字",
        "的帖",
        "的贴",
        "算了",
        "不用了",
        "没事",
        "就是这样",
        "对吧",
        "好吧",
    ];
    let d_chars: Vec<char> = draft
        .chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '，' | '。'
                        | '！'
                        | '？'
                        | '、'
                        | ','
                        | '.'
                        | '!'
                        | '?'
                        | '呃'
                        | '嗯'
                        | '啊'
                        | '吧'
                        | '呢'
                        | '嘛'
                        | '呀'
                        | '哦'
                )
        })
        .collect();
    let b_chars: Vec<char> = body
        .chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(c, '，' | '。' | '！' | '？' | '、' | ',' | '.' | '!' | '?')
        })
        .collect();
    if d_chars.len() < 16 || b_chars.len() + 6 > d_chars.len() {
        return false;
    }
    // Check if the trailing 18 chars of `draft` look like a Mode-K character/bilingual gloss
    // (`X的Y，Z的W` or `工作的那个Work`), which Pass 2 is SUPPOSED to elide.
    let draft_tail_str: String = draft
        .chars()
        .rev()
        .take(20)
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    let de_count = draft_tail_str.chars().filter(|&c| c == '的').count();
    if de_count >= 2 || GLOSS_EXEMPT_CUES.iter().any(|c| draft_tail_str.contains(c)) {
        return false;
    }
    let is_zh_numeral = |c: char| "零一二两三四五六七八九十百千万点".contains(c);
    let last_two: String = d_chars[d_chars.len() - 2..].iter().collect();
    let prev_two: String = d_chars[d_chars.len() - 3..d_chars.len() - 1]
        .iter()
        .collect();
    let earlier_two: String = d_chars[d_chars.len() - 4..d_chars.len() - 2]
        .iter()
        .collect();
    if last_two.chars().any(is_zh_numeral) || last_two.chars().any(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    let body_tail: String = b_chars
        .iter()
        .rev()
        .take(18)
        .copied()
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    !body_tail.contains(&last_two)
        && !body_tail.contains(&prev_two)
        && !body_tail.contains(&earlier_two)
}

/// Returns `true` when Pass 2 `[APPEND]` dropped an implausibly large fraction (`> 42%`) of a
/// substantive draft (`>= 12` content chars) OR silently deleted an entire complete sentence
/// (`>= 6` substantive chars ending in `？`/`！`/`。`, e.g. live flight-recorder #15:
/// `"你觉得这个方向如何？呃，好好点评一下……"` -> `"好好点评一下……"`) without any explicit
/// contradiction/restart cue.
fn is_severe_append_truncation(draft: &str, body: &str) -> bool {
    const FULL_RESTART_CUES: &[&str] = &[
        "重新说，",
        "重说一遍，",
        "删掉重写",
        "算了重新",
        "不对，",
        "不是，",
        "改成",
        "换成",
    ];
    const CONTRADICTION_CUES: &[&str] = &[
        "不对",
        "不是",
        "算了",
        "重说",
        "重新说",
        "删掉",
        "去掉",
        "改成",
        "换成",
        "划掉",
        "写错了",
    ];
    let d_cnt = count_substantive_chars(draft);
    if d_cnt < 12 {
        return false;
    }
    let b_cnt = count_substantive_chars(body);

    // 1. Whole-sentence deletion guard (#15): if `draft` has >= 2 sentences separated by
    //    `？`/`！`/`。` and NO explicit contradiction cue, Pass 2 must never wipe out an entire
    //    substantive sentence (>= 6 content chars) while keeping only the sibling sentence.
    if !CONTRADICTION_CUES.iter().any(|c| draft.contains(c)) {
        let mut sentences: Vec<&str> = Vec::new();
        let mut start = 0usize;
        for (idx, ch) in draft.char_indices() {
            if matches!(ch, '？' | '！' | '。' | '?' | '!') {
                let end = idx + ch.len_utf8();
                let seg = draft[start..end].trim();
                if count_substantive_chars(seg) >= 6 {
                    sentences.push(seg);
                }
                start = end;
            }
        }
        if start < draft.len() {
            let tail = draft[start..].trim();
            if count_substantive_chars(tail) >= 6 {
                sentences.push(tail);
            }
        }
        if sentences.len() >= 2 {
            for seg in sentences {
                let seg_chars: Vec<char> = seg
                    .chars()
                    .filter(|&c| {
                        !c.is_whitespace()
                            && !matches!(
                                c,
                                '，' | '。' | '！' | '？' | ',' | '.' | '!' | '?' | '呃' | '嗯'
                            )
                    })
                    .collect();
                if seg_chars.len() >= 6 {
                    let kept = seg_chars.iter().filter(|&&c| body.contains(c)).count();
                    if kept.saturating_mul(100) < seg_chars.len().saturating_mul(30) {
                        return true;
                    }
                }
            }
        }
    }

    // 2. Self-correction tail swallow guard (#29).
    if dropped_self_correction_tail(draft, body) {
        return true;
    }

    // 3. Premature-EOS trailing-clause swallow guard (#52).
    if dropped_trailing_clause(draft, body) {
        return true;
    }

    // 4. Overall ratio truncation guard (#5, #8, #12).
    if b_cnt.saturating_mul(100) >= d_cnt.saturating_mul(58) {
        return false;
    }
    let lead_prefix: String = body.trim().chars().take(6).collect();
    let is_leading_truncation =
        !lead_prefix.is_empty() && draft.trim_start().starts_with(&lead_prefix);
    if is_leading_truncation {
        return true;
    }
    !FULL_RESTART_CUES.iter().any(|c| draft.contains(c))
}

/// Validates whether a Pass 2 `[REWRITE]` output is a genuine edit of `prev` rather than a false
/// rewrite that silently swallows `draft` (`body == prev`, flight-recorder #9) or erases `prev`
/// on a normal continuation (`#6`).
fn is_valid_rewrite_action(prev: &str, draft: &str, body: &str) -> bool {
    const DELETE_CUES: &[&str] = &[
        "删掉",
        "去掉",
        "撤回",
        "清空",
        "不要了",
        "写错了",
        "刚才那句不要",
        "划掉",
    ];
    const REPAIR_CUES: &[&str] = &[
        "不对",
        "不是",
        "改成",
        "换成",
        "改一下",
        "应该是",
        "写错了",
        "刚才那个",
        "重说",
        "删掉",
        "去掉",
        "撤回",
    ];
    let prev_t = prev.trim();
    let body_t = body.trim();
    if prev_t.is_empty() {
        return false;
    }
    // Never accept a `[REWRITE]` that reproduces `prev` verbatim — that silently drops `draft`!
    if body_t == prev_t && count_substantive_chars(draft) >= 4 {
        return false;
    }
    // Empty deletion requires an explicit delete cue.
    if body_t.is_empty() {
        return DELETE_CUES.iter().any(|c| draft.contains(c));
    }
    // Compute character overlap ratio with `prev`.
    let prev_chars: Vec<char> = prev_t
        .chars()
        .filter(|&c| !c.is_whitespace() && !matches!(c, '，' | '。' | '！' | '？' | ',' | '.'))
        .collect();
    if prev_chars.is_empty() {
        return false;
    }
    let shared = prev_chars.iter().filter(|&&c| body_t.contains(c)).count();
    let overlap_pct = shared.saturating_mul(100) / prev_chars.len();
    // If `< 35%` of `prev` survives in `body` AND the user gave no explicit delete/repair cue,
    // treat it as a normal `[APPEND]` continuation rather than erasing `prev`!
    if overlap_pct < 35 && !REPAIR_CUES.iter().any(|c| draft.contains(c)) {
        return false;
    }
    // Even with a repair cue like `"错了"`, if `< 25%` of `prev` survives AND no explicit delete
    // cue was spoken, it is usually a comment *about* `prev` (`但是后面的这个句号是错的。`), not
    // an instruction to wipe out `prev`.
    if overlap_pct < 25 && !DELETE_CUES.iter().any(|c| draft.contains(c)) {
        return false;
    }
    // Hallucination / prompt-echo grounding invariant (#64): a genuine `[REWRITE]` must be
    // grounded in `prev ∪ draft`. Reject outputs where > 45% of substantive characters appear in
    // NEITHER `prev` NOR `draft` (e.g. `prev="详细越好。"`, `draft="越详细越好。"` hallucinating
    // `[REWRITE]瘦金体。似乎。全跑。越好。` from system prompt `terms:`).
    let body_chars: Vec<char> = body_t
        .chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(c, '，' | '。' | '！' | '？' | '、' | ',' | '.' | '!' | '?')
        })
        .collect();
    if body_chars.len() >= 5 {
        let grounded = body_chars
            .iter()
            .filter(|&&c| prev_t.contains(c) || draft.contains(c))
            .count();
        if grounded.saturating_mul(100) < body_chars.len().saturating_mul(55) {
            return false;
        }
    }
    true
}

/// Repairs a rare 4-bit decoder stutter hallucination where Pass 2 duplicates a CJK character
/// (`XX`, e.g. `大相径径`) that appeared as a distinct bigram `XY` (`大相径庭`) in the Pass 1
/// draft.
fn repair_doubled_char_hallucination(draft: &str, body: &str) -> String {
    let b_chars: Vec<char> = body.chars().collect();
    if b_chars.len() < 3 {
        return body.to_string();
    }
    let mut out = b_chars.clone();
    for i in 1..(b_chars.len() - 1) {
        let ch = b_chars[i];
        if !('\u{4E00}'..='\u{9FFF}').contains(&ch) || b_chars[i + 1] != ch {
            continue;
        }
        // Check if `b_chars[i-1] + ch + ch` does NOT appear in `draft`, whereas `b_chars[i-1] +
        // ch + orig_next` DOES appear in `draft` (e.g. `相径庭` in draft vs `相径径` in body).
        let dup_tri: String = [b_chars[i - 1], ch, ch].iter().collect();
        if draft.contains(&dup_tri) {
            continue;
        }
        let prefix: String = [b_chars[i - 1], ch].iter().collect();
        if let Some(pos) = draft.find(&prefix) {
            let after = &draft[pos + prefix.len()..];
            if let Some(orig_next) = after.chars().next()
                && ('\u{4E00}'..='\u{9FFF}').contains(&orig_next)
                && orig_next != ch
            {
                out[i + 1] = orig_next;
            }
        }
    }
    out.into_iter().collect()
}

/// Permanent systems stitch invariant: when a >36 s continuous dictation rolls an intermediate
/// audio chunk mid-sentence, Qwen3-ASR often appends a synthetic period (`。`) because the cut
/// audio ends abruptly. Strip that synthetic period when the chunk ends on an incomplete phrase
/// modifier (`我其实并不。`, `然后再根据一款。`, `中文表达的。`) or downgrade trailing
/// conjunctions (`但是。` -> `但是，`) so the next chunk stitches seamlessly.
fn strip_rolling_chunk_mid_phrase_period(text: &str) -> String {
    const TRAILING_CONJUNCTIONS: &[&str] = &[
        "但是",
        "而且",
        "不过",
        "因为",
        "所以",
        "如果",
        "虽然",
        "或者",
        "包括",
        "并且",
        "以及",
        "然后",
        "同时",
        "就是",
        "尤其是",
        "比如",
        "例如",
    ];
    const INCOMPLETE_MODIFIERS: &[char] = &[
        '的', '地', '得', '不', '很', '更', '最', '款', '个', '种', '把', '被', '将', '和', '与',
        '跟', '从', '在', '对', '让', '给', '向', '用', '按', '为', '于', '这', '那',
    ];
    let trimmed = text.trim();
    let Some(stem) = trimmed.strip_suffix('。') else {
        return trimmed.to_string();
    };
    if TRAILING_CONJUNCTIONS.iter().any(|c| stem.ends_with(c)) {
        return format!("{stem}，");
    }
    if stem
        .chars()
        .last()
        .is_some_and(|c| INCOMPLETE_MODIFIERS.contains(&c))
    {
        return stem.to_string();
    }
    trimmed.to_string()
}

/// Parses a short Chinese cardinal numeral (`零`..`九千九百九十九`, e.g. `四`, `五`, `十`,
/// `一百`, `两百`, `三点五`? integers only here) into its ASCII decimal string.
fn parse_zh_cardinal_int(s: &str) -> Option<u32> {
    if s.is_empty() {
        return None;
    }
    let digit_val = |c: char| -> Option<u32> {
        match c {
            '零' | '〇' => Some(0),
            '一' => Some(1),
            '二' | '两' => Some(2),
            '三' => Some(3),
            '四' => Some(4),
            '五' => Some(5),
            '六' => Some(6),
            '七' => Some(7),
            '八' => Some(8),
            '九' => Some(9),
            _ => None,
        }
    };
    // Spoken digit-by-digit sequence (`四零九零` -> `4090`, `二零二六` -> `2026`).
    if s.chars().all(|c| digit_val(c).is_some()) {
        let mut acc = 0u32;
        for c in s.chars() {
            acc = acc.checked_mul(10)?.checked_add(digit_val(c)?)?;
        }
        return Some(acc);
    }
    // Standard Chinese positional cardinal (`十`, `十五`, `一百`, `两百`, `三百五十`).
    let mut total = 0u32;
    let mut cur = 0u32;
    let mut saw_unit = false;
    for c in s.chars() {
        if let Some(d) = digit_val(c) {
            cur = d;
        } else {
            let mult = match c {
                '十' => 10,
                '百' => 100,
                '千' => 1000,
                _ => return None,
            };
            let factor = if cur == 0 && mult == 10 && !saw_unit {
                1
            } else {
                cur
            };
            total = total.checked_add(factor.checked_mul(mult)?)?;
            cur = 0;
            saw_unit = true;
        }
    }
    total.checked_add(cur)
}

/// `[MODEL-GRADUATION SCAFFOLD -> Wave 10+ Mode M2]`
/// Deterministically normalizes context-free alphanumeric hardware/model/version codes
/// (`G四 -> G4`, `H一百 -> H100`, `A一百 -> A100`, `L四 -> L4`, `T四 -> T4`, `M五 -> M5`,
/// `V十 -> V10`, `B两百 -> B200`, `Wave九 -> Wave 9`, `Lasso三 -> Lasso 3`, `Qwen三 -> Qwen3`)
/// when Pass 2 leaves Chinese numerals attached to ASCII prefixes.
///
/// Retirement criterion: once Wave 10+ hits >=99% native accuracy on alphanumeric codes and
/// `voice_debug_score.py` reports ~0% scaffold trigger rate across live utterances, delete this
/// scaffold so the neural model owns ITN end-to-end.
fn normalize_context_free_alphanumeric_codes(text: &str) -> String {
    const ZH_NUM_CHARS: &str = "零〇一二两三四五六七八九十百千";
    const CLASSIFIERS_AFTER_ONE: &[char] = &[
        '个', '下', '次', '点', '些', '种', '条', '句', '遍', '样', '直', '起', '定', '般', '切',
        '共', '致', '步', '套', '份', '张', '台', '把', '层',
    ];
    // 1. Named multi-letter product/model prefixes (`Wave九 -> Wave 9`, `Qwen三 -> Qwen3`).
    const NAMED_PREFIXES: &[(&str, &str)] = &[
        ("Wave", " "),
        ("Lasso", " "),
        ("Pass", " "),
        ("Llama", " "),
        ("Claude", " "),
        ("Gemini", " "),
        ("Qwen", ""),
        ("GPT", "-"),
    ];
    let mut work = text.to_string();
    for &(prefix, sep) in NAMED_PREFIXES {
        let mut rebuilt = String::with_capacity(work.len());
        let mut cursor = 0usize;
        while let Some(rel) = work[cursor..].find(prefix) {
            let start = cursor + rel;
            let after_idx = start + prefix.len();
            rebuilt.push_str(&work[cursor..after_idx]);
            let rest = &work[after_idx..];
            let num_len: usize = rest
                .chars()
                .take_while(|&c| ZH_NUM_CHARS.contains(c))
                .map(char::len_utf8)
                .sum();
            if num_len > 0
                && let Some(val) = parse_zh_cardinal_int(&rest[..num_len])
            {
                let next_ch = rest[num_len..].chars().next();
                let skip_one_cls = &rest[..num_len] == "一"
                    && next_ch.is_some_and(|c| CLASSIFIERS_AFTER_ONE.contains(&c));
                if !skip_one_cls {
                    rebuilt.push_str(sep);
                    rebuilt.push_str(&val.to_string());
                    cursor = after_idx + num_len;
                    continue;
                }
            }
            cursor = after_idx;
        }
        rebuilt.push_str(&work[cursor..]);
        work = rebuilt;
    }

    // 2. Single uppercase letter + Chinese numeral (`G四 -> G4`, `H一百 -> H100`, `A一百 -> A100`).
    let chars: Vec<char> = work.chars().collect();
    let mut out = String::with_capacity(work.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let prev_is_ascii_alnum = i > 0 && chars[i - 1].is_ascii_alphanumeric();
        if ch.is_ascii_uppercase() && !prev_is_ascii_alnum && i + 1 < chars.len() {
            let mut j = i + 1;
            while j < chars.len() && ZH_NUM_CHARS.contains(chars[j]) {
                j += 1;
            }
            if j > i + 1 {
                let zh_num: String = chars[i + 1..j].iter().collect();
                let next_ch = chars.get(j).copied();
                let skip_one_cls =
                    zh_num == "一" && next_ch.is_some_and(|c| CLASSIFIERS_AFTER_ONE.contains(&c));
                if !skip_one_cls && let Some(val) = parse_zh_cardinal_int(&zh_num) {
                    out.push(ch);
                    out.push_str(&val.to_string());
                    i = j;
                    continue;
                }
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// `[MODEL-GRADUATION SCAFFOLD -> Wave 10+ Mode H / M]`
/// Lightweight deterministic hygiene pass after Pass 2 `deliver_text` that repairs only
/// indisputable residual artifacts (stray hesitation clusters `,嗯,` / `,呃,`, weak-pause fake
/// periods around coordinating conjunctions, and context-free `[A-Z]+中文数字` codes) without
/// altering substantive wording.
fn clean_deliver_residual_artifacts(text: &str) -> String {
    let mut out = normalize_context_free_alphanumeric_codes(text.trim());
    if out.is_empty() {
        return out;
    }
    for (pat, rep) in [
        ("，嗯，就是", "，就是"),
        ("，呃，就是", "，就是"),
        ("，嗯，", "，"),
        ("，呃，", "，"),
        ("。或者", "，或者"),
        ("。但是", "，但是"),
        ("。而且", "，而且"),
        ("。不过", "，不过"),
        ("。包括", "，包括"),
        ("。并且", "，并且"),
        ("。然后", "，然后"),
        ("。同时", "，同时"),
        ("。尤其是", "，尤其是"),
        ("但是。", "但是，"),
        ("而且。", "而且，"),
        ("不过。", "不过，"),
        ("因为。", "因为，"),
        ("所以。", "所以，"),
        ("如果。", "如果，"),
    ] {
        if out.contains(pat) {
            out = out.replace(pat, rep);
        }
    }
    // Never leave a dangling comma at the very end if a conjunction period was the final char.
    if let Some(stem) = out.strip_suffix("但是，") {
        out = format!("{stem}但是。");
    }
    // Strip isolated leading hesitation filler if one ever leaks past Pass 2.
    for lead in ["嗯，", "呃，", "嗯,", "呃,"] {
        if let Some(rest) = out.strip_prefix(lead)
            && !rest.trim().is_empty()
        {
            out = rest.trim_start().to_string();
        }
    }
    out
}

/// Splits the incoming `HostMsg::Init::system_prompt` payload into:
/// 1. Compact Pass 1 pre-speech bias line (`<= 12` high-surprisal terms, never bloated),
/// 2. Optional `memory:` line carrying lifetime personal entities for `< 0.5 ms` Pass 1 -> Pass 2
///    Phonetic RAG, and
/// 3. Optional `debug_dir:` path enabling local 16 kHz WAV flight-recorder dumps.
fn split_bias_and_memory(raw_prompt: &str) -> (String, PhoneticMemoryIndex, Option<PathBuf>) {
    let mut pass1_lines = Vec::new();
    let mut memory_terms: Vec<&str> = Vec::new();
    let mut debug_dir: Option<PathBuf> = None;
    for line in raw_prompt.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("memory:") {
            for term in rest.split(',') {
                let t = term.trim();
                if !t.is_empty() {
                    memory_terms.push(t);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("debug_dir:") {
            let p = rest.trim();
            if !p.is_empty() {
                debug_dir = Some(PathBuf::from(p));
            }
        } else if !trimmed.is_empty() {
            pass1_lines.push(trimmed);
        }
    }
    (
        pass1_lines.join("\n"),
        PhoneticMemoryIndex::from_terms(memory_terms),
        debug_dir,
    )
}

/// Writes 16 kHz mono `f32` PCM to a standard 16-bit RIFF WAV file inside `dir` and auto-prunes
/// older clips beyond the latest `200` utterances so local debug storage stays bounded.
fn save_debug_wav(dir: &Path, pcm_16k: &[f32]) -> Option<String> {
    if pcm_16k.is_empty() {
        return None;
    }
    fs::create_dir_all(dir).ok()?;
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let path = dir.join(format!("utt_{ts_ms}.wav"));

    let num_samples = u32::try_from(pcm_16k.len()).ok()?;
    let data_bytes = num_samples.checked_mul(2)?;
    let riff_size = data_bytes.checked_add(36)?;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&16_000u32.to_le_bytes()); // 16 kHz
    buf.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits/sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm_16k {
        let clamped = s.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let q = (clamped * 32_767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(&path, &buf).ok()?;

    // Auto-prune oldest WAVs if > 200 files exist.
    if let Ok(entries) = fs::read_dir(dir) {
        let mut wavs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "wav"))
            .collect();
        if wavs.len() > 200 {
            wavs.sort();
            for old in wavs.iter().take(wavs.len() - 200) {
                let _ = fs::remove_file(old);
            }
        }
    }
    Some(path.to_string_lossy().into_owned())
}

/// Parses a single-pass Wave 4 model transcript for the `[REPLACE]` in-place repair signal.
///
/// Safety invariant: when `allow_replace` is `false` (no `prev:` utterance was provided to the
/// model), any accidental `[REPLACE]` prefix is stripped and `replace_prev` is forced `false` so
/// the host can never delete unrelated text.
fn parse_replace_output(raw: &str, allow_replace: bool) -> (bool, &str) {
    let trimmed = raw.trim_start();
    if let Some(rest) = trimmed.strip_prefix(REPLACE_PREFIX) {
        (allow_replace, rest.trim_start())
    } else {
        (false, raw)
    }
}

/// Returns `true` if `raw` is a partial prefix of `"[REPLACE]"` mid-stream (e.g. `"[REP"`), so
/// live preview suppresses flashing raw bracket tokens before the full marker arrives.
fn is_partial_replace_prefix(raw: &str) -> bool {
    let trimmed = raw.trim_start();
    !trimmed.is_empty()
        && trimmed.len() < REPLACE_PREFIX.len()
        && REPLACE_PREFIX.starts_with(trimmed)
}

struct ActiveUtterance {
    system_prompt: String,
    phonetic_memory: PhoneticMemoryIndex,
    debug_dir: Option<PathBuf>,
    prev_commit: String,
    live_preview: bool,
    output_style: VoiceOutputStyle,
    max_samples: usize,
    total_samples: usize,
    committed_prefix: String,
    active_pcm: Vec<f32>,
    last_preview_samples: usize,
    last_preview_at: Instant,
    last_emitted: String,
    last_emitted_replace: bool,
    stream_cache: StreamCache,
}

impl ActiveUtterance {
    fn new(
        system_prompt: &str,
        prev_commit: &str,
        live_preview: bool,
        output_style: VoiceOutputStyle,
        max_record_secs: u64,
    ) -> Self {
        let clamped_secs = max_record_secs.clamp(10, 1800);
        let max_samples = usize::try_from(clamped_secs).unwrap_or(600) * SAMPLE_RATE;
        let (pass1_prompt, phonetic_memory, debug_dir) = split_bias_and_memory(system_prompt);
        Self {
            system_prompt: pass1_prompt,
            phonetic_memory,
            debug_dir,
            prev_commit: prev_commit.trim().to_string(),
            live_preview,
            output_style,
            max_samples,
            total_samples: 0,
            committed_prefix: String::new(),
            active_pcm: Vec::with_capacity(SAMPLE_RATE * 10),
            last_preview_samples: 0,
            last_preview_at: Instant::now()
                .checked_sub(STREAM_PREVIEW_INTERVAL)
                .unwrap_or_else(Instant::now),
            last_emitted: String::new(),
            last_emitted_replace: false,
            stream_cache: StreamCache::default(),
        }
    }

    fn allows_replace(&self, native_written: bool) -> bool {
        native_written
            && self.output_style == VoiceOutputStyle::WrittenPolish
            && !self.prev_commit.is_empty()
            && self.committed_prefix.is_empty()
    }

    fn effective_prompt(&self, native_written: bool) -> String {
        if native_written && self.output_style == VoiceOutputStyle::WrittenPolish {
            let mut lines = Vec::with_capacity(3);
            lines.push("mode: written".to_string());
            if !self.prev_commit.is_empty() {
                lines.push(format!("prev: {}", self.prev_commit));
            }
            let bias = self.system_prompt.trim();
            if !bias.is_empty() {
                lines.push(bias.to_string());
            }
            lines.join("\n")
        } else {
            self.system_prompt.clone()
        }
    }

    fn effective_postprocess_style(&self, native_written: bool) -> VoiceOutputStyle {
        if native_written && self.output_style == VoiceOutputStyle::WrittenPolish {
            // Native Wave 3/4 models perform spoken->written rewriting, backtrack resolution,
            // filler removal, ITN, and pause smoothing end-to-end from acoustics; bypass legacy
            // hardcoded text heuristics in `postprocess.rs`.
            VoiceOutputStyle::Raw
        } else {
            self.output_style
        }
    }

    fn join_with_prefix(&self, tail: &str) -> String {
        let tail = tail.trim();
        if self.committed_prefix.is_empty() {
            tail.to_owned()
        } else if tail.is_empty() {
            self.committed_prefix.clone()
        } else {
            let needs_space = self
                .committed_prefix
                .chars()
                .last()
                .is_some_and(|c| c.is_ascii_alphanumeric())
                && tail
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
            if needs_space {
                format!("{} {tail}", self.committed_prefix)
            } else {
                format!("{}{tail}", self.committed_prefix)
            }
        }
    }
}

/// Runs Pass 2 Chime Deliver Mode (self-correction, filler removal, punctuation & ITN polish) on
/// a single Pass 1 draft for in-process mobile/embedded callers (`chime_voice_inprocess_flush`).
#[must_use]
pub fn deliver_single_utterance(
    eng: &Qwen3AsrEngine,
    raw_draft: &str,
    system_prompt: &str,
    style: VoiceOutputStyle,
) -> String {
    let draft = raw_draft.trim();
    if draft.is_empty() {
        return String::new();
    }
    if style == VoiceOutputStyle::Raw || !eng.supports_deliver_mode() {
        return clean_transcript_with_style(draft, style);
    }
    let deliv_sys = build_deliver_system_prompt_with_rag(system_prompt, &[], "");
    let max_tokens = (draft.chars().count() * 2 + 48).clamp(96, 512);
    let deliv_raw = eng
        .deliver_text(&deliv_sys, draft, max_tokens)
        .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
    match parse_deliver_output(&deliv_raw, false) {
        DeliverAction::Append(body) | DeliverAction::Rewrite(body) => {
            let safe_body = if is_severe_append_truncation(draft, body) {
                clean_transcript_with_style(draft, VoiceOutputStyle::LightClean)
            } else {
                repair_doubled_char_hallucination(draft, body)
            };
            clean_deliver_residual_artifacts(&safe_body)
        }
        DeliverAction::Noop if should_allow_noop(draft) => String::new(),
        DeliverAction::Noop => clean_deliver_residual_artifacts(&clean_transcript_with_style(
            draft,
            VoiceOutputStyle::LightClean,
        )),
    }
}

/// Entry point invoked by `Chime --voice-worker`. Reads frames from `stdin`, writes replies to
/// `stdout`, and exits cleanly on `Shutdown`, EOF, or `idle_timeout`.
///
/// # Errors
///
/// Returns [`VoiceError`] on fatal I/O errors.
#[allow(clippy::too_many_lines)]
pub fn run_stdio_worker(idle_timeout: Duration) -> Result<(), VoiceError> {
    let (tx, rx) = mpsc::channel::<Result<InboundHostFrame, VoiceError>>();
    let _reader = thread::Builder::new()
        .name("chime-voice-stdin".into())
        .spawn(move || {
            let mut stdin = io::stdin().lock();
            loop {
                let frame = read_host_frame(&mut stdin);
                let stop = matches!(&frame, Ok(InboundHostFrame::Eof) | Err(_));
                if tx.send(frame).is_err() || stop {
                    break;
                }
            }
        });

    let mut stdout = io::stdout().lock();
    let mut loaded_dir: Option<PathBuf> = None;
    let mut engine: Option<Qwen3AsrEngine> = None;
    let mut current: Option<ActiveUtterance> = None;

    loop {
        let frame_res = if current.is_some() {
            match rx.recv_timeout(Duration::from_secs(30)) {
                Ok(f) => f,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv_timeout(idle_timeout) {
                Ok(f) => f,
                Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                    // Idle timeout elapsed: exit cleanly so OS reclaims 100% of Metal memory.
                    break;
                }
            }
        };

        let frame = match frame_res {
            Ok(f) => f,
            Err(e) => {
                let _ = write_json_frame(
                    &mut stdout,
                    &WorkerMsg::Error {
                        message: e.to_string(),
                    },
                );
                break;
            }
        };

        match frame {
            InboundHostFrame::Eof | InboundHostFrame::Control(HostMsg::Shutdown) => break,
            InboundHostFrame::Control(HostMsg::Cancel) => {
                current = None;
            }
            InboundHostFrame::Control(HostMsg::Init {
                model_dir,
                system_prompt,
                live_preview,
                max_record_secs,
                output_style,
                prev_commit,
            }) => {
                let dir_path = PathBuf::from(&model_dir);
                let needs_load =
                    loaded_dir.as_deref() != Some(dir_path.as_path()) || engine.is_none();
                if needs_load {
                    match Qwen3AsrEngine::load_from_dir(Path::new(&model_dir)) {
                        Ok(loaded) => {
                            engine = Some(loaded);
                            loaded_dir = Some(dir_path);
                        }
                        Err(e) => {
                            write_json_frame(
                                &mut stdout,
                                &WorkerMsg::Error {
                                    message: e.to_string(),
                                },
                            )?;
                            current = None;
                            continue;
                        }
                    }
                }
                let native_written = engine
                    .as_ref()
                    .is_some_and(|e| e.supports_written_style() || e.supports_deliver_mode());
                current = Some(ActiveUtterance::new(
                    &system_prompt,
                    &prev_commit,
                    live_preview,
                    output_style,
                    max_record_secs,
                ));
                write_json_frame(&mut stdout, &WorkerMsg::Ready { native_written })?;
                if needs_load && let Some(eng) = engine.as_ref() {
                    // Pre-compile Metal shaders immediately after Ready while the user is still
                    // speaking their first ~250 ms syllable.
                    eng.warmup();
                }
            }
            InboundHostFrame::Control(HostMsg::AudioChunk) => {}
            InboundHostFrame::Pcm(mut samples) => {
                // Drain any additional queued PCM chunks so preview always reflects the freshest
                // audio without falling behind on long dictations.
                let mut pending_control: Option<HostMsg> = None;
                while let Ok(Ok(next)) = rx.try_recv() {
                    match next {
                        InboundHostFrame::Pcm(more) => samples.extend_from_slice(&more),
                        InboundHostFrame::Control(c) => {
                            pending_control = Some(c);
                            break;
                        }
                        InboundHostFrame::Eof => return Ok(()),
                    }
                }

                if let (Some(eng), Some(utt)) = (engine.as_ref(), current.as_mut()) {
                    let room = utt.max_samples.saturating_sub(utt.total_samples);
                    let take = room.min(samples.len());
                    utt.active_pcm.extend_from_slice(&samples[..take]);
                    utt.total_samples += take;

                    // Keep active decode window bounded on long continuous dictations and
                    // immediately emit finalized rolling segments for permanent commit so long
                    // utterances never build a giant fragile `markedText` buffer.
                    if utt.active_pcm.len() >= MAX_ACTIVE_WINDOW_SAMPLES {
                        let split = find_low_energy_split(
                            &utt.active_pcm,
                            ROLL_MIN_SAMPLES,
                            ROLL_MAX_SAMPLES,
                        );
                        let head = &utt.active_pcm[..split];
                        let native_written = eng.supports_written_style();
                        let deliver_mode = eng.supports_deliver_mode();
                        let eff_prompt = if deliver_mode {
                            utt.system_prompt.clone()
                        } else {
                            utt.effective_prompt(native_written)
                        };
                        let eff_style =
                            utt.effective_postprocess_style(native_written || deliver_mode);
                        if has_speech_energy(head)
                            && let Ok(seg_text) = eng.transcribe(head, &eff_prompt, 256)
                        {
                            let cleaned = if deliver_mode
                                && utt.output_style == VoiceOutputStyle::WrittenPolish
                            {
                                let draft = seg_text.trim();
                                if draft.is_empty() {
                                    String::new()
                                } else {
                                    let rag_hits = utt.phonetic_memory.retrieve_for_draft(draft, 6);
                                    let deliv_sys = build_deliver_system_prompt_with_rag(
                                        &utt.system_prompt,
                                        &rag_hits,
                                        "",
                                    );
                                    let deliv_raw = eng
                                        .deliver_text(&deliv_sys, draft, 256)
                                        .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
                                    match parse_deliver_output(&deliv_raw, false) {
                                        DeliverAction::Append(body)
                                        | DeliverAction::Rewrite(body) => {
                                            let safe_body =
                                                if is_severe_append_truncation(draft, body) {
                                                    clean_transcript_with_style(
                                                        draft,
                                                        VoiceOutputStyle::LightClean,
                                                    )
                                                } else {
                                                    repair_doubled_char_hallucination(draft, body)
                                                };
                                            clean_deliver_residual_artifacts(&safe_body)
                                        }
                                        DeliverAction::Noop if should_allow_noop(draft) => {
                                            String::new()
                                        }
                                        DeliverAction::Noop => clean_deliver_residual_artifacts(
                                            &clean_transcript_with_style(
                                                draft,
                                                VoiceOutputStyle::LightClean,
                                            ),
                                        ),
                                    }
                                }
                            } else {
                                let (_, seg_body) = parse_replace_output(&seg_text, false);
                                clean_transcript_with_style(seg_body, eff_style)
                            };
                            let cleaned = strip_rolling_chunk_mid_phrase_period(&cleaned);
                            if !cleaned.is_empty() {
                                write_json_frame(
                                    &mut stdout,
                                    &WorkerMsg::CommitSegment { text: cleaned },
                                )?;
                            }
                        }
                        // A multi-segment long dictation is never an in-place short repair of the
                        // prior utterance.
                        utt.prev_commit.clear();
                        utt.active_pcm.drain(..split);
                        utt.last_preview_samples = 0;
                        utt.last_emitted.clear();
                        utt.last_emitted_replace = false;
                        utt.stream_cache.reset();
                    }

                    // Emit incremental streaming preview when live_preview is enabled and no
                    // Flush/Cancel arrived yet.
                    let min_required_samples = if utt.last_preview_samples == 0 {
                        FIRST_PREVIEW_MIN_SAMPLES
                    } else {
                        utt.last_preview_samples + STREAM_MIN_NEW_SAMPLES
                    };
                    if pending_control.is_none()
                        && utt.live_preview
                        && utt.active_pcm.len() >= min_required_samples
                        && utt.last_preview_at.elapsed() >= STREAM_PREVIEW_INTERVAL
                        && has_speech_energy(&utt.active_pcm)
                    {
                        utt.last_preview_samples = utt.active_pcm.len();
                        utt.last_preview_at = Instant::now();
                        let approx_secs = utt.active_pcm.len().div_ceil(SAMPLE_RATE);
                        let preview_budget = (approx_secs * 10 + 12).clamp(24, 160);
                        let native_written = eng.supports_written_style();
                        let deliver_mode = eng.supports_deliver_mode();
                        // For two-pass `mode: deliver` models (Wave 5+), Pass 1 streaming preview
                        // receives ONLY compact bias entities (`system_prompt`) — NEVER `prev:`,
                        // which belongs exclusively to Pass 2 so prior sentences can never leak or
                        // echo into the live input box!
                        let eff_prompt = if deliver_mode {
                            utt.system_prompt.clone()
                        } else {
                            utt.effective_prompt(native_written)
                        };
                        let eff_style =
                            utt.effective_postprocess_style(native_written || deliver_mode);
                        let allow_replace = !deliver_mode && utt.allows_replace(native_written);
                        match eng.transcribe_streaming(
                            &utt.active_pcm,
                            &eff_prompt,
                            preview_budget,
                            &mut utt.stream_cache,
                            false,
                        ) {
                            Ok(tail) => {
                                if is_partial_replace_prefix(&tail) {
                                    // Wait for full `[REPLACE]` token before flashing raw brackets.
                                } else {
                                    let (replace_prev, body) =
                                        parse_replace_output(&tail, allow_replace);
                                    let combined = clean_transcript_with_style(
                                        &utt.join_with_prefix(body),
                                        eff_style,
                                    );
                                    if combined != utt.last_emitted
                                        || replace_prev != utt.last_emitted_replace
                                    {
                                        utt.last_emitted.clone_from(&combined);
                                        utt.last_emitted_replace = replace_prev;
                                        write_json_frame(
                                            &mut stdout,
                                            &WorkerMsg::Partial {
                                                text: combined,
                                                replace_prev,
                                            },
                                        )?;
                                    }
                                }
                            }
                            Err(e) => {
                                write_json_frame(
                                    &mut stdout,
                                    &WorkerMsg::Error {
                                        message: e.to_string(),
                                    },
                                )?;
                            }
                        }
                    }
                }

                if let Some(ctrl) = pending_control {
                    match ctrl {
                        HostMsg::Flush => {
                            finish_utterance(engine.as_ref(), current.take(), &mut stdout)?;
                        }
                        HostMsg::Cancel => {
                            current = None;
                        }
                        HostMsg::Shutdown => break,
                        HostMsg::Init { .. } | HostMsg::AudioChunk => {}
                    }
                }
            }
            InboundHostFrame::Control(HostMsg::Flush) => {
                finish_utterance(engine.as_ref(), current.take(), &mut stdout)?;
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
fn finish_utterance<W: io::Write>(
    engine: Option<&Qwen3AsrEngine>,
    utt: Option<ActiveUtterance>,
    stdout: &mut W,
) -> Result<(), VoiceError> {
    let Some(mut utt) = utt else {
        write_json_frame(
            stdout,
            &WorkerMsg::Final {
                text: String::new(),
                replace_prev: false,
                noop: false,
                debug: None,
            },
        )?;
        return Ok(());
    };
    let Some(eng) = engine else {
        write_json_frame(
            stdout,
            &WorkerMsg::Error {
                message: "voice model is not loaded".into(),
            },
        )?;
        return Ok(());
    };

    let audio_ms = (utt.total_samples as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
    let wav_path = utt
        .debug_dir
        .as_deref()
        .and_then(|dir| save_debug_wav(dir, &utt.active_pcm));

    if utt.active_pcm.is_empty() || !has_speech_energy(&utt.active_pcm) {
        write_json_frame(
            stdout,
            &WorkerMsg::Final {
                text: clean_transcript_with_style(&utt.committed_prefix, utt.output_style),
                replace_prev: false,
                noop: false,
                debug: Some(VoiceDebugTrace {
                    audio_ms,
                    wav_path,
                    model_version: eng.model_version().to_string(),
                    ..VoiceDebugTrace::default()
                }),
            },
        )?;
        return Ok(());
    }

    // WhisperX-inspired VAD silence compression: only rewrite `final_pcm` (and invalidate the
    // streaming audio cache) when the utterance actually contained >= 1.0 s of dead room air /
    // thinking pause, preserving 100% cache hit speed on snappy utterances.
    let mut final_pcm = if utt.active_pcm.len() > SAMPLE_RATE * 5 {
        let compressed = compress_long_silences(&utt.active_pcm);
        if compressed.len() + SAMPLE_RATE <= utt.active_pcm.len() && has_speech_energy(&compressed)
        {
            utt.stream_cache.reset();
            compressed
        } else {
            utt.active_pcm.clone()
        }
    } else {
        utt.active_pcm.clone()
    };
    // Pad 200 ms of trailing silence for clean end-of-utterance punctuation.
    final_pcm.resize(final_pcm.len() + SAMPLE_RATE / 5, 0.0);
    let native_written = eng.supports_written_style();
    let deliver_mode = eng.supports_deliver_mode();
    let eff_style = utt.effective_postprocess_style(native_written || deliver_mode);
    let allow_replace = utt.allows_replace(native_written || deliver_mode);

    // Same-model Two-Pass Self-Deliver (Wave 5+, `written_polish` only):
    //   Pass 1 (Audio -> Draft): pure acoustic transcription with bias terms (maximizes raw WER).
    //   Pass 2 (Text -> Deliver): resident 28L Qwen3 decoder skips `audio_tower` (~60-80ms, 0 MB
    //   extra RAM) with full global visibility over `(prev, draft)` to execute MECE 3-action
    //   `[APPEND]` / `[REWRITE]` / `[NOOP]` + holistic written cleanup.
    if deliver_mode && utt.output_style == VoiceOutputStyle::WrittenPolish {
        // Reuse `utt.stream_cache` (cached 8 s AuT windows + `LocalAgreement-2` parallel-prefill
        // prefix) for Pass 1! Unlike single-pass `mode: written`, Pass 1 is pure acoustic draft
        // with the exact same `system_prompt` as streaming preview, while Pass 2 (`deliver_text`)
        // retains full global visibility over `(prev, draft)` for backtracking and rewriting.
        let t_p1 = Instant::now();
        let pass1_res = eng.transcribe_streaming(
            &final_pcm,
            &utt.system_prompt,
            384,
            &mut utt.stream_cache,
            true,
        );
        let pass1_ms = u64::try_from(t_p1.elapsed().as_millis()).unwrap_or(u64::MAX);
        match pass1_res {
            Ok(raw_tail) => {
                let draft = utt.join_with_prefix(&raw_tail);
                if draft.trim().is_empty() {
                    write_json_frame(
                        stdout,
                        &WorkerMsg::Final {
                            text: String::new(),
                            replace_prev: false,
                            noop: false,
                            debug: Some(VoiceDebugTrace {
                                pass1_ms,
                                audio_ms,
                                wav_path,
                                model_version: eng.model_version().to_string(),
                                ..VoiceDebugTrace::default()
                            }),
                        },
                    )?;
                    return Ok(());
                }
                let rag_hits = utt.phonetic_memory.retrieve_for_draft(&draft, 6);
                let deliv_sys = build_deliver_system_prompt_with_rag(
                    &utt.system_prompt,
                    &rag_hits,
                    if allow_replace { &utt.prev_commit } else { "" },
                );
                let t_p2 = Instant::now();
                let deliv_raw = eng
                    .deliver_text(&deliv_sys, &draft, 384)
                    .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
                let pass2_ms = u64::try_from(t_p2.elapsed().as_millis()).unwrap_or(u64::MAX);
                let mut noop_guarded = false;
                let mut guard_reason = "none";
                let mut post_guard_text = String::new();
                let (text, replace_prev, noop) =
                    match parse_deliver_output(&deliv_raw, allow_replace) {
                        DeliverAction::Append(body) => {
                            if is_severe_append_truncation(&draft, body) {
                                noop_guarded = true;
                                guard_reason = "append_truncation";
                                let pg = clean_transcript_with_style(
                                    &draft,
                                    VoiceOutputStyle::LightClean,
                                );
                                post_guard_text.clone_from(&pg);
                                (clean_deliver_residual_artifacts(&pg), false, false)
                            } else {
                                let fixed = repair_doubled_char_hallucination(&draft, body);
                                if fixed != body {
                                    guard_reason = "doubled_char_repair";
                                }
                                post_guard_text.clone_from(&fixed);
                                (clean_deliver_residual_artifacts(&fixed), false, false)
                            }
                        }
                        DeliverAction::Rewrite(body) => {
                            if is_valid_rewrite_action(&utt.prev_commit, &draft, body) {
                                let cleaned = if body.trim().is_empty() {
                                    String::new()
                                } else {
                                    let fixed = repair_doubled_char_hallucination(&draft, body);
                                    if fixed != body {
                                        guard_reason = "doubled_char_repair";
                                    }
                                    post_guard_text.clone_from(&fixed);
                                    clean_deliver_residual_artifacts(&fixed)
                                };
                                (cleaned, true, false)
                            } else {
                                noop_guarded = true;
                                guard_reason = "false_rewrite_retry";
                                let retry_sys = build_deliver_system_prompt_with_rag(
                                    &utt.system_prompt,
                                    &rag_hits,
                                    "",
                                );
                                let retry_raw = eng
                                    .deliver_text(&retry_sys, &draft, 384)
                                    .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
                                let fallback = match parse_deliver_output(&retry_raw, false) {
                                    DeliverAction::Append(b) | DeliverAction::Rewrite(b)
                                        if !is_severe_append_truncation(&draft, b)
                                            && !b.trim().is_empty() =>
                                    {
                                        repair_doubled_char_hallucination(&draft, b)
                                    }
                                    _ => clean_transcript_with_style(
                                        &draft,
                                        VoiceOutputStyle::LightClean,
                                    ),
                                };
                                post_guard_text.clone_from(&fallback);
                                (clean_deliver_residual_artifacts(&fallback), false, false)
                            }
                        }
                        DeliverAction::Noop if should_allow_noop(&draft) => {
                            (String::new(), false, true)
                        }
                        DeliverAction::Noop => {
                            noop_guarded = true;
                            guard_reason = "stray_noop";
                            let pg =
                                clean_transcript_with_style(&draft, VoiceOutputStyle::LightClean);
                            post_guard_text.clone_from(&pg);
                            (clean_deliver_residual_artifacts(&pg), false, false)
                        }
                    };
                let scaffold_changed = !post_guard_text.is_empty() && post_guard_text != text;
                let stage_trace = serde_json::json!({
                    "guard_reason": guard_reason,
                    "post_guard": post_guard_text,
                    "post_scaffold": text,
                    "scaffold_changed": scaffold_changed,
                })
                .to_string();
                write_json_frame(
                    stdout,
                    &WorkerMsg::Final {
                        text,
                        replace_prev,
                        noop,
                        debug: Some(VoiceDebugTrace {
                            pass1_draft: draft,
                            rag_terms: rag_hits,
                            pass2_raw: deliv_raw,
                            noop_guarded,
                            pass1_ms,
                            pass2_ms,
                            audio_ms,
                            wav_path,
                            model_version: eng.model_version().to_string(),
                            stage_trace,
                        }),
                    },
                )?;
            }
            Err(e) => {
                write_json_frame(
                    stdout,
                    &WorkerMsg::Error {
                        message: e.to_string(),
                    },
                )?;
            }
        }
        return Ok(());
    }

    let eff_prompt = utt.effective_prompt(native_written);
    // For single-pass Wave 3/4 `mode: written` models, run an unconstrained full-utterance decode
    // on release (skipping `StreamCache`'s locked mid-sentence preview prefix).
    let t_p1 = Instant::now();
    let decode_res = if native_written && utt.output_style == VoiceOutputStyle::WrittenPolish {
        eng.transcribe(&final_pcm, &eff_prompt, 384)
    } else {
        eng.transcribe_streaming(&final_pcm, &eff_prompt, 384, &mut utt.stream_cache, true)
    };
    let pass1_ms = u64::try_from(t_p1.elapsed().as_millis()).unwrap_or(u64::MAX);
    match decode_res {
        Ok(tail) => {
            let (replace_prev, body) = parse_replace_output(&tail, allow_replace);
            let combined = clean_transcript_with_style(&utt.join_with_prefix(body), eff_style);
            write_json_frame(
                stdout,
                &WorkerMsg::Final {
                    text: combined,
                    replace_prev,
                    noop: false,
                    debug: Some(VoiceDebugTrace {
                        pass1_draft: tail,
                        pass1_ms,
                        audio_ms,
                        wav_path,
                        model_version: eng.model_version().to_string(),
                        ..VoiceDebugTrace::default()
                    }),
                },
            )?;
        }
        Err(e) => {
            write_json_frame(
                stdout,
                &WorkerMsg::Error {
                    message: e.to_string(),
                },
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_prompt_formats_prev_and_bias_cleanly() {
        let utt = ActiveUtterance::new(
            "基座, Fn",
            "一直摁住F1的。",
            true,
            VoiceOutputStyle::WrittenPolish,
            60,
        );
        assert_eq!(
            utt.effective_prompt(true),
            "mode: written\nprev: 一直摁住F1的。\n基座, Fn"
        );
        assert_eq!(utt.effective_postprocess_style(true), VoiceOutputStyle::Raw);
        assert!(utt.allows_replace(true));
        assert!(!utt.allows_replace(false));
    }

    #[test]
    fn parse_replace_output_respects_safety_guard() {
        assert_eq!(
            parse_replace_output("[REPLACE]基座字体。", true),
            (true, "基座字体。")
        );
        assert_eq!(parse_replace_output("[REPLACE]", true), (true, ""));
        // Safety invariant: when `allow_replace == false`, never emit `replace_prev = true`!
        assert_eq!(
            parse_replace_output("[REPLACE]基座字体。", false),
            (false, "基座字体。")
        );
        assert_eq!(
            parse_replace_output("正常续说下一句。", true),
            (false, "正常续说下一句。")
        );
        assert!(is_partial_replace_prefix("[REP"));
        assert!(!is_partial_replace_prefix("[REPLACE]"));
        assert!(!is_partial_replace_prefix("正常"));
    }

    #[test]
    fn parse_deliver_output_handles_mece_three_actions_and_safety_guard() {
        assert_eq!(
            parse_deliver_output("[APPEND]假设我们不想去吃饭，那该怎么办？", true),
            DeliverAction::Append("假设我们不想去吃饭，那该怎么办？")
        );
        assert_eq!(
            parse_deliver_output("[REWRITE]今天先看架构。明天下午四点测发版。", true),
            DeliverAction::Rewrite("今天先看架构。明天下午四点测发版。")
        );
        assert_eq!(
            parse_deliver_output("[REWRITE]", true),
            DeliverAction::Rewrite("")
        );
        assert_eq!(
            parse_deliver_output("[REWRITE]基座字体。", false),
            DeliverAction::Append("基座字体。")
        );
        assert_eq!(parse_deliver_output("[NOOP]", true), DeliverAction::Noop);
        // Unrelated pure-CJK line-1 terms (`基座`, `瘦金体`) are NOT injected into Pass 2 unless
        // phonetically matched via `rag_terms`, while ASCII tech terms (`Fn`) remain available.
        assert_eq!(
            build_deliver_system_prompt_with_rag("基座, Fn\n上一句上下文", &[], "机作字体。"),
            "mode: deliver\nterms: Fn\nprev: 机作字体。"
        );
        assert_eq!(
            build_deliver_system_prompt_with_rag(
                "基座, Fn",
                &["瘦金体".to_string(), "上下文".to_string()],
                ""
            ),
            "mode: deliver\nterms: 瘦金体, 上下文, Fn"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn noop_anti_swallow_guard_and_residual_hygiene_work() {
        // Explicit abort phrases & trivial grunts permit `[NOOP]`.
        assert!(should_allow_noop("呃……算了没事"));
        assert!(should_allow_noop("不用写了"));
        assert!(should_allow_noop("呃，嗯。"));
        // Substantive sentences must NEVER be silently swallowed by a stray `[NOOP]`.
        assert!(!should_allow_noop(
            "能讲一下现在过去几个小时里面输入法的整体改进吗？"
        ));
        assert!(!should_allow_noop("我觉得这个方案整体非常合理。"));

        // Residual hesitation clusters and obvious weak-pause conjunction periods are cleaned.
        assert_eq!(
            clean_deliver_residual_artifacts(
                "我觉得一个是，嗯，就是不必要的文字，就像瘦金体。或者写了很多。但是。没召回。"
            ),
            "我觉得一个是，就是不必要的文字，就像瘦金体，或者写了很多，但是，没召回。"
        );

        // Live flight-recorder regression guards (#4, #5, #6, #8, #9):
        // 1. Anti-truncation guard catches Pass 2 dropping 80% of #8 and 60% of #5.
        assert!(is_severe_append_truncation(
            "你也看一下飞行记录仪，呃，就是我后面说的这句话，呃，他是被吞掉了，呃，那个，\
             但是最后的这句，呃，然后我又重说了一遍。",
            "你也看一下飞行记录仪。"
        ));
        assert!(is_severe_append_truncation(
            "呃，是，整错了，呃，中间有这个虽然质量很高，但是，呃，就这个但是，\
             后面的这个逗句号是错的。",
            "中间有这个虽然质量很高但是。"
        ));
        assert!(!is_severe_append_truncation(
            "呃，我觉得这个方案整体非常合理。",
            "我觉得这个方案整体非常合理。"
        ));
        // Whole-sentence deletion guard (#15): Pass 2 dropped leading question
        // `你觉得这个方向如何？` before `呃，好好点评一下……` despite 64% overall char retention and
        // zero contradiction cue!
        assert!(is_severe_append_truncation(
            "你觉得这个方向如何？呃，好好点评一下，就是目前打算做的事情。",
            "好好点评一下，就是目前打算做的事情。"
        ));
        // Genuine explicit contradiction restart MUST still be permitted.
        assert!(!is_severe_append_truncation(
            "明天下午三点开会。不对，改成明天下午四点半开会。",
            "明天下午四点半开会。"
        ));
        // Self-correction tail swallow guard (#29): Pass 2 kept the pre-correction clause
        // `吞数字，那接下来我会。` and prematurely hit EOS, swallowing
        // `不对，我不知道它会不会吞文字。`!
        assert!(is_severe_append_truncation(
            "我现在在测试Wave九，呃，我感觉目前似乎跟上一版的差距不是特别的大，\
             我不知道它会不会去吞数字，那接下来我会，呃，不对，呃，我不知道它会不会吞，呃，文字。",
            "我现在在测试Wave \
             9，我感觉目前似乎跟上一版的差距不是特别的大，不知道它会不会去吞数字，那接下来我会。"
        ));
        // Proper in-place self-correction preserving the corrected tail `文字` MUST pass.
        assert!(!is_severe_append_truncation(
            "我现在在测试Wave九，呃，我感觉目前似乎跟上一版的差距不是特别的大，\
             我不知道它会不会去吞数字，那接下来我会，呃，不对，呃，我不知道它会不会吞，呃，文字。",
            "我现在在测试Wave 9，我感觉目前似乎跟上一版的差距不是特别的大，不知道它会不会吞文字。"
        ));
        // Premature-EOS trailing-clause swallow guard (#52): Pass 2 kept 88% of the sentence
        // (`...让 GPU 能够。`) yet silently swallowed `去干那些，有高价值的事情。` after `, 呃,`.
        assert!(is_severe_append_truncation(
            "还是那句话，如果说你有一个想法要在 GPU \
             上去，去做，呃，然后十分钟之内，我还没有给你回复的话，那你就按照这个想法去干，然后，\
             关键是要从里面能够学习到，呃，这条路是否通，是否可以 double \
             down，还是，呃，要换一条路，呃，就，总之不要让 GPU 现着，让 GPU \
             能够，呃，去干那些，有高价值的事情。",
            "还是那句话，如果说你有一个想法要在 GPU \
             上去，去做，然后十分钟之内，我还没有给你回复的话，那你就按照这个想法去干，\
             关键是要从里面能够学习到，这条路是否通，是否可以 double \
             down，还是要换一条路，总之不要让 GPU 现着，让 GPU 能够。"
        ));
        // Mode-K character / bilingual gloss elision at the end MUST remain permitted!
        assert!(!is_severe_append_truncation(
            "我认可现在的这个风格骨架，按照你的说法来做，骨头的骨架子的架。",
            "我认可现在的这个风格骨架，按照你的说法来做。"
        ));
        assert!(!is_severe_append_truncation(
            "先把这个Walk Tree合到Maing下面，然后开一个新的Walk Tree，Work，工作的那个Work。",
            "先把这个worktree合到main下面，然后开一个新的worktree。"
        ));

        // 2. Anti-false-`[REWRITE]` guard rejects #9 (`body == prev`) & #6 (comment about `prev`),
        //    while allowing genuine homophone/slot rewrites (`F1 -> Fn`).
        assert!(!is_valid_rewrite_action(
            "你也看一下飞行记录仪。",
            "这几句都有严重的被吞掉的情况。",
            "你也看一下飞行记录仪。"
        ));
        assert!(!is_valid_rewrite_action(
            "中间有这个虽然质量很高但是。",
            "但是后面的这个句号是错的。",
            "但是后面的这个句号是错的。"
        ));
        assert!(is_valid_rewrite_action(
            "因为我们在说话的时候是一直摁住F1的。",
            "不对，是Fn。",
            "因为我们在说话的时候是一直摁住Fn的。"
        ));
        // Prompt-echo `[REWRITE]` hallucination guard (#64): only `越好` (2/9 = 22%) came from
        // `prev ∪ draft`, while `瘦金体/似乎/全跑` were fabricated from unrelated `terms:`.
        assert!(!is_valid_rewrite_action(
            "详细越好。",
            "越详细越好。",
            "瘦金体。似乎。全跑。越好。"
        ));

        // 3. Doubled-character 4-bit hallucination guard (#4: `大相径径` -> `大相径庭`).
        assert_eq!(
            repair_doubled_char_hallucination(
                "跟原有的形态已经大相径庭了。",
                "跟原有的形态已经大相径径了。"
            ),
            "跟原有的形态已经大相径庭了。"
        );

        // 4. Context-free alphanumeric hardware/version code scaffold (#38, #30, #27, #26).
        assert_eq!(
            clean_deliver_residual_artifacts("G四 H一百 A一百都怎么样，价格如何？"),
            "G4 H100 A100都怎么样，价格如何？"
        );
        assert_eq!(
            clean_deliver_residual_artifacts("把Wave九从A一百迁移到G四，再去Lasso三里看看Qwen三。"),
            "把Wave 9从A100迁移到G4，再去Lasso 3里看看Qwen3。"
        );
        // Never touch Chinese numerals without an ASCII code prefix or `A一个` classifiers.
        assert_eq!(
            clean_deliver_residual_artifacts("一百个人排第四名，A一个一个排查，一秒抓出真凶。"),
            "一百个人排第四名，A一个一个排查，一秒抓出真凶。"
        );

        // 5. Rolling chunk mid-phrase stitch period hygiene (#32, #20, #4).
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("我其实并不。"),
            "我其实并不"
        );
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("然后再根据一款。"),
            "然后再根据一款"
        );
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("我是真的要说一个中文表达的。"),
            "我是真的要说一个中文表达的"
        );
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("虽然质量很高，但是。"),
            "虽然质量很高，但是，"
        );
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("这是一个完整的句子。"),
            "这是一个完整的句子。"
        );

        // `split_bias_and_memory` isolates lifetime `memory:` and `debug_dir:` from Pass 1 prompt.
        let (pass1, mem, dbg_dir) = split_bias_and_memory(
            "基座, Fn\nmemory: 瘦金体, 上下文, 异体字\ndebug_dir: /tmp/chime-debug",
        );
        assert_eq!(pass1, "基座, Fn");
        assert_eq!(dbg_dir.as_deref(), Some(Path::new("/tmp/chime-debug")));
        let hits = mem.retrieve_for_draft("北宋徽宗皇帝的受精体离现在的圣下门很远。", 6);
        assert!(hits.contains(&"瘦金体".to_string()), "hits={hits:?}");
        assert!(hits.contains(&"上下文".to_string()), "hits={hits:?}");
    }
}
