//! Conservative bilingual disfluency / filler-word cleanup for offline ASR transcripts.
//!
//! Removes standalone hesitation fillers (`呃`, `额`, `嗯`, `啊`, `诶`, `欸`, `唔`, `um`, `uh`,
//! `ah`, `erm`, `hmm`, …) when they occur at clean clause or utterance boundaries, while
//! preserving sentence-final modal particles (`好啊`, `是啊`), real lexical words (`额头`, `金额`,
//! `umbrella`, `ahead`), and single-word replies (`嗯。`, `啊？`).

/// Cleans standalone Chinese and English hesitation fillers from a transcript without altering
/// meaningful words or emptying single-word replies.
#[must_use]
pub fn clean_transcript(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let chars: Vec<char> = trimmed.chars().collect();
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    let mut capitalize_next_ascii = false;

    while i < chars.len() {
        // 1. Try Chinese hesitation filler run (1..=3 chars, e.g. `呃`, `呃呃`, `嗯`, `啊`).
        if let Some((next_i, stripped_had_sentence_start)) = try_match_zh_filler(&chars, i, &out) {
            if stripped_had_sentence_start {
                capitalize_next_ascii = true;
            }
            i = next_i;
            continue;
        }

        // 2. Try English hesitation filler word (`um`, `uh`, `ah`, `erm`, `hmm`, …).
        if let Some((next_i, stripped_had_sentence_start)) = try_match_en_filler(&chars, i, &out) {
            if stripped_had_sentence_start {
                capitalize_next_ascii = true;
            }
            i = next_i;
            continue;
        }

        let mut ch = chars[i];
        if capitalize_next_ascii {
            if ch.is_ascii_lowercase() {
                ch = ch.to_ascii_uppercase();
                capitalize_next_ascii = false;
            } else if !ch.is_whitespace() {
                capitalize_next_ascii = false;
            }
        }
        out.push(ch);
        i += 1;
    }

    let cleaned = tidy_punctuation(&out);
    if has_meaningful_content(&cleaned) {
        cleaned
    } else {
        trimmed.to_string()
    }
}

fn is_sentence_boundary(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '.' | '!' | '?' | '；' | ';' | '\n')
}

fn is_clause_punct(c: char) -> bool {
    matches!(c, '，' | ',' | '、' | '：' | ':' | '…' | '—')
}

fn is_any_punct(c: char) -> bool {
    is_sentence_boundary(c) || is_clause_punct(c)
}

fn is_zh_pure_hesitation(c: char) -> bool {
    matches!(c, '呃' | '唔' | '诶' | '欸')
}

fn is_zh_ambiguous_filler(c: char) -> bool {
    matches!(c, '嗯' | '啊' | '额')
}

fn is_zh_filler_char(c: char) -> bool {
    is_zh_pure_hesitation(c) || is_zh_ambiguous_filler(c)
}

fn prev_non_ws(out: &[char]) -> Option<char> {
    out.iter().rev().copied().find(|c| !c.is_whitespace())
}

fn consume_trailing_clause_sep(chars: &[char], mut j: usize) -> usize {
    // Consume ellipsis `...` or `……` or single clause separator + trailing spaces.
    while j < chars.len() && chars[j].is_whitespace() {
        j += 1;
    }
    if j + 2 < chars.len() && chars[j] == '.' && chars[j + 1] == '.' && chars[j + 2] == '.' {
        while j < chars.len() && chars[j] == '.' {
            j += 1;
        }
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
        return j;
    }
    let mut consumed_sep = false;
    while j < chars.len() && is_clause_punct(chars[j]) {
        consumed_sep = true;
        j += 1;
    }
    if consumed_sep {
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
    }
    j
}

fn try_match_zh_filler(chars: &[char], i: usize, out: &[char]) -> Option<(usize, bool)> {
    let first = chars[i];
    if !is_zh_filler_char(first) {
        return None;
    }

    // Require start-of-utterance or preceding punctuation so modal particles (`好啊`, `是啊`) and
    // in-word characters (`金额`, `额头`) are never touched.
    let prev = prev_non_ws(out);
    let at_sentence_start = prev.is_none_or(is_sentence_boundary);
    let bounded_before = prev.is_none_or(is_any_punct);
    if !bounded_before {
        return None;
    }

    // Match 1..=3 repeated filler chars (e.g. `呃`, `呃呃`, `嗯嗯`).
    let mut end = i + 1;
    while end < chars.len() && end - i < 3 && chars[end] == first {
        end += 1;
    }

    let next_ch = chars.get(end).copied();
    let bounded_after = match next_ch {
        None => true,
        Some(c) if c.is_whitespace() || is_any_punct(c) => true,
        // Pure hesitation chars (`呃`/`唔`/`诶`/`欸`) after punctuation/start are safe even when
        // ASR omits the following comma (`"怎么样？呃我觉得可以"`).
        Some(_) => is_zh_pure_hesitation(first),
    };
    if !bounded_after {
        return None;
    }

    let after_sep = consume_trailing_clause_sep(chars, end);
    Some((after_sep, at_sentence_start))
}

fn is_en_filler_word(lower: &str, has_punct_neighbor: bool) -> bool {
    match lower {
        "um" | "uh" | "ah" | "erm" | "uhm" => true,
        "er" => has_punct_neighbor,
        _ => {
            let bytes = lower.as_bytes();
            if bytes.len() < 3 {
                return false;
            }
            let all_rest = |ch: u8| bytes[1..].iter().all(|&b| b == ch);
            (bytes[0] == b'u' && (all_rest(b'm') || all_rest(b'h')))
                || (bytes[0] == b'a' && all_rest(b'h'))
                || (bytes[0] == b'h' && all_rest(b'm'))
        }
    }
}

fn try_match_en_filler(chars: &[char], i: usize, out: &[char]) -> Option<(usize, bool)> {
    if !chars[i].is_ascii_alphabetic() {
        return None;
    }
    // Must begin at word boundary (start, whitespace, or punctuation; not inside hyphenated words).
    if let Some(&prev_raw) = out.last()
        && (prev_raw.is_ascii_alphanumeric() || prev_raw == '-' || prev_raw == '\'')
    {
        return None;
    }

    let mut end = i;
    while end < chars.len() && chars[end].is_ascii_alphabetic() {
        end += 1;
    }
    // Reject words followed by hyphen/apostrophe/alnum (e.g. `uh-huh`, `um's`, `ah2`).
    if let Some(&after) = chars.get(end)
        && (after.is_ascii_alphanumeric() || after == '-' || after == '\'')
    {
        return None;
    }

    let lower: String = chars[i..end].iter().map(char::to_ascii_lowercase).collect();
    let prev = prev_non_ws(out);
    let next_non_ws = chars[end..].iter().copied().find(|c| !c.is_whitespace());
    let has_punct_neighbor = prev.is_none_or(is_any_punct) || next_non_ws.is_none_or(is_any_punct);
    if !is_en_filler_word(&lower, has_punct_neighbor) {
        return None;
    }

    let at_sentence_start = prev.is_none_or(is_sentence_boundary);
    let mut after_sep = consume_trailing_clause_sep(chars, end);
    // If preceded by a space and followed by another space/word, consume one extra space so we
    // don't leave double spaces.
    if out.last().is_some_and(|c| c.is_whitespace()) {
        while after_sep < chars.len() && chars[after_sep].is_whitespace() {
            after_sep += 1;
        }
    }
    Some((after_sep, at_sentence_start))
}

fn tidy_punctuation(chars: &[char]) -> String {
    let mut res: Vec<char> = Vec::with_capacity(chars.len());
    for &ch in chars {
        // Drop leading whitespace or dangling clause punctuation at start of string.
        if res.is_empty() && (ch.is_whitespace() || is_clause_punct(ch)) {
            continue;
        }
        // Collapse repeated ASCII spaces.
        if ch.is_whitespace() && res.last().is_some_and(|c| c.is_whitespace()) {
            continue;
        }
        // When a sentence-ending mark directly follows a dangling clause comma (`好的，。` ->
        // `好的。`), replace the clause comma.
        if is_sentence_boundary(ch) {
            while res
                .last()
                .is_some_and(|&c| c.is_whitespace() || is_clause_punct(c))
            {
                res.pop();
            }
            res.push(ch);
            continue;
        }
        // Collapse duplicate clause punctuation (`，，` -> `，`, `,,` -> `,`) and spaces before it.
        if is_clause_punct(ch) {
            while res.last().is_some_and(|c| c.is_whitespace()) {
                res.pop();
            }
            if res.last().is_some_and(|&c| is_any_punct(c)) {
                continue;
            }
        }
        res.push(ch);
    }

    while res
        .last()
        .is_some_and(|&c| c.is_whitespace() || is_clause_punct(c))
    {
        res.pop();
    }

    res.into_iter().collect()
}

fn has_meaningful_content(s: &str) -> bool {
    s.chars().any(|c| !c.is_whitespace() && !is_any_punct(c))
}

#[cfg(test)]
mod tests {
    use super::clean_transcript;

    #[test]
    fn removes_chinese_hesitation_fillers_reported_in_live_test() {
        let input =
            "Hello，我现在觉得怎么样？呃，这个听写的效果如何？我觉得还可以再更好的improve。";
        assert_eq!(
            clean_transcript(input),
            "Hello，我现在觉得怎么样？这个听写的效果如何？我觉得还可以再更好的improve。"
        );
    }

    #[test]
    fn removes_leading_and_mid_sentence_zh_fillers_cleanly() {
        assert_eq!(clean_transcript("呃，我觉得可以。"), "我觉得可以。");
        assert_eq!(
            clean_transcript("嗯，好的，啊，我们明天见。"),
            "好的，我们明天见。"
        );
        assert_eq!(
            clean_transcript("这个方案，呃，我觉得还需要讨论一下。"),
            "这个方案，我觉得还需要讨论一下。"
        );
        assert_eq!(
            clean_transcript("额……我想一下，呃呃，算了。"),
            "我想一下，算了。"
        );
        assert_eq!(clean_transcript("好的，嗯。"), "好的。");
        assert_eq!(
            clean_transcript("这个怎么样？呃我觉得可以。"),
            "这个怎么样？我觉得可以。"
        );
    }

    #[test]
    fn preserves_modal_particles_real_words_and_single_word_replies() {
        assert_eq!(
            clean_transcript("你好啊！今天天气真好啊。"),
            "你好啊！今天天气真好啊。"
        );
        assert_eq!(
            clean_transcript("他的额头有点烫，金额是100元。"),
            "他的额头有点烫，金额是100元。"
        );
        assert_eq!(clean_transcript("嗯。"), "嗯。");
        assert_eq!(clean_transcript("啊？"), "啊？");
    }

    #[test]
    fn removes_english_hesitation_fillers_and_fixes_capitalization() {
        assert_eq!(
            clean_transcript("Um, I think, uh, we can ship this. Ah, let's check."),
            "I think, we can ship this. Let's check."
        );
        assert_eq!(
            clean_transcript("Uh... what about umbrella and ahead?"),
            "What about umbrella and ahead?"
        );
        assert_eq!(
            clean_transcript("I have a car and an apple, uh-huh."),
            "I have a car and an apple, uh-huh."
        );
    }
}
