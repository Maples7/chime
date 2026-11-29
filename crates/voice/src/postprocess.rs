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
        normalize_spoken_dotted_numbers(&cleaned)
    } else {
        normalize_spoken_dotted_numbers(trimmed)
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

fn is_zh_unconditional_filler(c: char) -> bool {
    c == '呃'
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

    // Match 1..=3 repeated filler chars (e.g. `呃`, `呃呃`, `嗯嗯`).
    let mut end = i + 1;
    while end < chars.len() && end - i < 3 && chars[end] == first {
        end += 1;
    }

    let prev = prev_non_ws(out);
    let at_sentence_start = prev.is_none_or(is_sentence_boundary);
    let bounded_before = prev.is_none_or(is_any_punct);
    let next_ch = chars.get(end).copied();

    // `呃` is virtually always a spoken hesitation filler even mid-clause (`不要让呃GPU空转`,
    // `都要呃质量`, `还有呃，其他`); only preserve the medical word `呃逆`.
    if is_zh_unconditional_filler(first) {
        if end - i == 1 && next_ch == Some('逆') {
            return None;
        }
        let after_sep = consume_trailing_clause_sep(chars, end);
        return Some((after_sep, at_sentence_start));
    }

    // Mid-clause `嗯`/`诶`/`欸` immediately followed by clause punctuation (`想办法去嗯，通过`) is
    // also a hesitation filler and safe to remove; other chars (`啊`, `额`, `唔`) require a
    // boundary before so modal particles (`好啊`), lexical words (`金额`/`额头`), and Cantonese
    // (`唔好`) stay intact.
    if !bounded_before {
        let mid_clause_comma = matches!(first, '嗯' | '诶' | '欸')
            && next_ch.is_some_and(|c| is_clause_punct(c) || c == '.');
        if !mid_clause_comma {
            return None;
        }
        let after_sep = consume_trailing_clause_sep(chars, end);
        return Some((after_sep, at_sentence_start));
    }

    let bounded_after = match next_ch {
        None => true,
        Some(c) if c.is_whitespace() || is_any_punct(c) => true,
        // Pure hesitation chars (`唔`/`诶`/`欸`) after punctuation/start are safe even when ASR
        // omits the following comma (`"怎么样？诶我觉得可以"`).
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

fn zh_digit_value(c: char) -> Option<u32> {
    match c {
        '零' | '〇' => Some(0),
        '一' => Some(1),
        '二' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        _ => None,
    }
}

/// Parses a spoken Chinese (or ASCII) numeric segment around `点`, supporting both digit-by-digit
/// readings (`一九` -> `"19"`, `零五` -> `"05"`) and natural compound integers (`十九` -> `"19"`,
/// `二十五` -> `"25"`).
fn parse_number_segment(
    chars: &[char],
    start: usize,
    allow_liang_single: bool,
) -> Option<(String, usize)> {
    if start >= chars.len() {
        return None;
    }

    // 1. Existing ASCII digit run (handles mixed ASR outputs like `0点19点1`).
    if chars[start].is_ascii_digit() {
        let mut end = start;
        while end < chars.len() && chars[end].is_ascii_digit() {
            end += 1;
        }
        return Some((chars[start..end].iter().collect(), end));
    }

    // 2. Single `两` before `点` (e.g. `两点五倍`).
    if allow_liang_single && chars[start] == '两' && chars.get(start + 1) == Some(&'点') {
        return Some(("2".to_string(), start + 1));
    }

    // 3. Chinese numeral run containing digits and optional `十`/`百`.
    let mut end = start;
    let mut has_unit = false;
    while end < chars.len() {
        let ch = chars[end];
        if zh_digit_value(ch).is_some() {
            end += 1;
        } else if ch == '十' || ch == '百' {
            has_unit = true;
            end += 1;
        } else {
            break;
        }
    }
    if end == start {
        return None;
    }

    let slice = &chars[start..end];
    if !has_unit {
        // Pure digit-by-digit sequence (`零` -> `"0"`, `一九` -> `"19"`, `零五` -> `"05"`).
        let digits: String = slice
            .iter()
            .filter_map(|&c| {
                zh_digit_value(c).map(|d| char::from(b'0' + u8::try_from(d).unwrap_or(0)))
            })
            .collect();
        return Some((digits, end));
    }

    // Compound Chinese integer up to 999 (`十`, `十九`, `二十`, `二百零五`).
    let mut total = 0u32;
    let mut current: Option<u32> = None;
    for &ch in slice {
        if let Some(d) = zh_digit_value(ch) {
            current = Some(d);
        } else if ch == '百' {
            let coeff = current.take().unwrap_or(1);
            total = total.saturating_add(coeff * 100);
        } else if ch == '十' {
            let coeff = current.take().unwrap_or(1);
            total = total.saturating_add(coeff * 10);
        }
    }
    if let Some(rem) = current {
        total = total.saturating_add(rem);
    }
    Some((total.to_string(), end))
}

fn has_time_prefix(chars: &[char], pos: usize) -> bool {
    const PREFIXES: &[&str] = &[
        "上午", "下午", "早上", "早晨", "中午", "傍晚", "晚上", "凌晨", "半夜", "夜里", "今晚",
        "明早", "明晚", "今天", "明天", "昨天", "每天", "每周",
    ];
    let window_start = pos.saturating_sub(4);
    let prefix_str: String = chars[window_start..pos].iter().collect();
    PREFIXES.iter().any(|p| prefix_str.ends_with(p))
}

fn has_time_suffix(chars: &[char], pos: usize) -> bool {
    const SUFFIXES: &[&str] = &[
        "分", "钟", "整", "半", "刻", "来钟", "左右", "开会", "出发", "起床",
    ];
    let window_end = (pos + 4).min(chars.len());
    let suffix_str: String = chars[pos..window_end].iter().collect();
    SUFFIXES.iter().any(|s| suffix_str.starts_with(s))
}

fn has_decimal_prefix(chars: &[char], pos: usize) -> bool {
    const ZH_PREFIXES: &[&str] = &[
        "第",
        "版本",
        "约",
        "大约",
        "大概",
        "高达",
        "超过",
        "达到",
        "低于",
        "高于",
        "涨到",
        "跌到",
        "降至",
        "升至",
        "百分之",
    ];
    let mut trimmed_end = pos;
    while trimmed_end > 0 && chars[trimmed_end - 1].is_whitespace() {
        trimmed_end -= 1;
    }
    if trimmed_end > 0 && matches!(chars[trimmed_end - 1], 'v' | 'V') {
        let before_v = trimmed_end.saturating_sub(2);
        if trimmed_end == 1 || !chars[before_v].is_ascii_alphanumeric() {
            return true;
        }
    }
    let window_start = trimmed_end.saturating_sub(4);
    let prefix_str: String = chars[window_start..trimmed_end].iter().collect();
    ZH_PREFIXES.iter().any(|p| prefix_str.ends_with(p))
}

fn has_decimal_suffix(chars: &[char], pos: usize) -> bool {
    const ZH_SUFFIXES: &[&str] = &[
        "版本",
        "版",
        "倍",
        "秒",
        "毫秒",
        "微秒",
        "纳米",
        "米",
        "厘米",
        "毫米",
        "公里",
        "千米",
        "克",
        "千克",
        "公斤",
        "吨",
        "升",
        "毫升",
        "元",
        "块",
        "美元",
        "万",
        "亿",
        "度",
        "摄氏度",
        "伏",
        "瓦",
        "安",
        "赫兹",
        "像素",
        "英寸",
        "寸",
        "匹",
        "级",
        "折",
        "成",
        "分贝",
        "兆",
        "千兆",
        "％",
        "%",
    ];
    const ASCII_UNITS: &[&str] = &[
        "b", "k", "m", "g", "t", "kb", "mb", "gb", "tb", "ms", "us", "ns", "s", "hz", "khz", "mhz",
        "ghz", "px", "pt", "em", "rem", "fps", "x", "mm", "cm", "km", "kg", "ml", "db", "v", "w",
    ];

    let mut idx = pos;
    while idx < chars.len() && chars[idx].is_whitespace() {
        idx += 1;
    }
    if idx >= chars.len() {
        return false;
    }

    let window_end = (idx + 4).min(chars.len());
    let suffix_str: String = chars[idx..window_end].iter().collect();
    if ZH_SUFFIXES.iter().any(|s| suffix_str.starts_with(s)) {
        return true;
    }

    if chars[idx].is_ascii_alphabetic() {
        let mut word_end = idx;
        while word_end < chars.len() && chars[word_end].is_ascii_alphabetic() {
            word_end += 1;
        }
        let unit: String = chars[idx..word_end]
            .iter()
            .map(char::to_ascii_lowercase)
            .collect();
        if ASCII_UNITS.contains(&unit.as_str()) {
            return true;
        }
    }
    false
}

/// Converts spoken Chinese dotted versions (`零点一九点一` -> `0.19.1`) and unambiguous decimals
/// (`零点六B` -> `0.6B`, `一点五倍` -> `1.5倍`, `三点一四一五九` -> `3.14159`) into Arabic
/// numerals while leaving clock times (`下午三点半`, `八点十五`) untouched.
fn normalize_spoken_dotted_numbers(input: &str) -> String {
    if !input.contains('点') {
        return input.to_string();
    }

    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < chars.len() {
        // Don't start inside an existing ASCII word/number run (Wait: allow `v` prefix like
        // `v一点二`).
        if let Some((first_seg, mut cursor)) = parse_number_segment(&chars, i, true)
            && chars.get(cursor) == Some(&'点')
        {
            let mut segments = vec![first_seg];
            while chars.get(cursor) == Some(&'点') {
                if let Some((next_seg, next_end)) = parse_number_segment(&chars, cursor + 1, false)
                {
                    segments.push(next_seg);
                    cursor = next_end;
                } else {
                    break;
                }
            }

            if segments.len() >= 2 {
                let is_multi_dot = segments.len() >= 3;
                let has_explicit_unit = has_decimal_suffix(&chars, cursor);
                let is_time = !is_multi_dot
                    && (has_time_suffix(&chars, cursor)
                        || (has_time_prefix(&chars, i) && !has_explicit_unit));
                let single_dot_positive = segments[0] == "0"
                    || segments[1].len() >= 3
                    || has_decimal_prefix(&chars, i)
                    || has_explicit_unit;

                if is_multi_dot || (!is_time && single_dot_positive) {
                    out.push_str(&segments.join("."));
                    i = cursor;
                    continue;
                }
            }
        }

        out.push(chars[i]);
        i += 1;
    }

    out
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
        assert_eq!(clean_transcript("他经常呃逆。"), "他经常呃逆。");
        assert_eq!(clean_transcript("嗯。"), "嗯。");
        assert_eq!(clean_transcript("啊？"), "啊？");
    }

    #[test]
    fn removes_mid_clause_hesitation_fillers_without_preceding_comma() {
        let input = "就是尽量不要让呃GPU空转。那注意每一版的这个训练，都要呃质量要比前一版要好。\
                     你要有一个很好的呃对比的标准。你要去想办法去呃，通过这个Judge去看。还有呃，\
                     其他一些周边的辅助的模型。";
        assert_eq!(
            clean_transcript(input),
            "就是尽量不要让GPU空转。那注意每一版的这个训练，都要质量要比前一版要好。\
             你要有一个很好的对比的标准。你要去想办法去通过这个Judge去看。\
             还有其他一些周边的辅助的模型。"
        );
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

    #[test]
    fn converts_spoken_versions_and_decimals_while_preserving_clock_times() {
        assert_eq!(
            clean_transcript(
                "这样可以出一个零点一九点一的版本。我看到了一个问题，就是零点一九点一。"
            ),
            "这样可以出一个0.19.1的版本。我看到了一个问题，就是0.19.1。"
        );
        assert_eq!(
            clean_transcript("零点十九点一和一点零点零，以及一九二点一六八点一点一。"),
            "0.19.1和1.0.0，以及192.168.1.1。"
        );
        assert_eq!(
            clean_transcript(
                "Qwen3 ASR零点六B模型，速度提升了两点五倍，只需零点三秒，占用约一点八GB。"
            ),
            "Qwen3 ASR0.6B模型，速度提升了2.5倍，只需0.3秒，占用约1.8GB。"
        );
        assert_eq!(
            clean_transcript("圆周率是三点一四一五九，版本二点零。"),
            "圆周率是3.14159，版本2.0。"
        );
        assert_eq!(
            clean_transcript(
                "今天下午三点半，明天早上八点十五出发，现在两点钟，零点十五分到了，他有一点累。"
            ),
            "今天下午三点半，明天早上八点十五出发，现在两点钟，零点十五分到了，他有一点累。"
        );
    }
}
