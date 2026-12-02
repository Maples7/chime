//! Deterministic `< 0.2 ms` intent classifier distinguishing spoken rewrite instructions from
//! direct speech-to-text replacement when text is selected in the host application.

/// Routing decision for a voice utterance spoken while text is selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionIntent {
    /// Route to the local Qwen3 Instruct rewrite engine with a normalized imperative instruction.
    Rewrite {
        /// Trimmed spoken rewrite instruction ready for prompt construction.
        normalized_instruction: String,
    },
    /// Directly replace the active selection with the spoken dictation text.
    DirectReplace,
}

/// Classifies whether `spoken_utterance` over `selected_text` is an imperative rewrite instruction
/// or a direct replacement dictation.
///
/// Design invariants:
/// - Runs deterministically in `< 0.2 ms` with zero regex compilation or heap-heavy parsing.
/// - When `explicit_rewrite` is `true`, always routes to [`SelectionIntent::Rewrite`].
/// - When `selected_text` is empty/whitespace (and not explicit), always returns
///   [`SelectionIntent::DirectReplace`].
/// - Short selections (`<= 30` chars, e.g. selecting `"crime"` and speaking `"Chime"`) without a
///   clear Zh/En imperative rewrite pattern strictly return [`SelectionIntent::DirectReplace`].
#[must_use]
pub fn classify_selection_intent(
    selected_text: &str,
    spoken_utterance: &str,
    explicit_rewrite: bool,
) -> SelectionIntent {
    let normalized = normalize_utterance(spoken_utterance);
    if explicit_rewrite {
        return SelectionIntent::Rewrite {
            normalized_instruction: normalized.to_owned(),
        };
    }

    if selected_text.trim().is_empty() || normalized.is_empty() {
        return SelectionIntent::DirectReplace;
    }

    if is_chinese_imperative(normalized) || is_english_imperative(normalized) {
        return SelectionIntent::Rewrite {
            normalized_instruction: normalized.to_owned(),
        };
    }

    // Explicit guard: short typo / word replacements (<= 30 chars) without imperative cues must
    // strictly direct-replace. Non-imperative utterances over longer selections also replace.
    let _is_short_selection = selected_text.chars().count() <= 30;
    SelectionIntent::DirectReplace
}

fn normalize_utterance(raw: &str) -> &str {
    raw.trim().trim_matches(|c: char| {
        matches!(
            c,
            '。' | '，' | '！' | '？' | '；' | '：' | '.' | ',' | '!' | '?' | ';' | ':'
        )
    })
}

fn strip_chinese_polite_prefix(mut s: &str) -> &str {
    loop {
        let before = s;
        for prefix in [
            "请你",
            "请",
            "麻烦你",
            "麻烦",
            "能不能",
            "可以",
            "能否",
            "先",
            "直接",
        ] {
            if let Some(rest) = s.strip_prefix(prefix) {
                s = rest.trim_start();
            }
        }
        if s == before {
            return s;
        }
    }
}

fn is_chinese_imperative(utterance: &str) -> bool {
    let s = strip_chinese_polite_prefix(utterance);
    if s.is_empty() {
        return false;
    }

    matches_chinese_ba_command(s)
        || matches_chinese_direct_verb(s)
        || matches_chinese_helper_verb(s)
        || matches_chinese_yong_style(s)
        || matches_chinese_standalone_or_fix(s)
}

fn matches_chinese_ba_command(s: &str) -> bool {
    const BA_VERBS: &[&str] = &[
        "改",
        "翻",
        "转",
        "总结",
        "润色",
        "精简",
        "扩写",
        "缩写",
        "简化",
        "整理",
        "修",
        "格式化",
        "换",
        "重写",
        "优化",
        "压缩",
        "拆",
        "合并",
        "提炼",
        "提取",
        "纠正",
        "校对",
        "调整",
        "变",
        "写得",
        "说得",
        "弄成",
        "做成",
        "排",
    ];
    let Some(after_ba) = s.strip_prefix('把') else {
        return false;
    };
    let Some(rest) = strip_chinese_selection_pronoun(after_ba) else {
        return false;
    };
    starts_with_any(rest, BA_VERBS)
}

fn matches_chinese_direct_verb(s: &str) -> bool {
    const DIRECT_PREFIXES: &[&str] = &[
        "翻译成",
        "翻译为",
        "翻译一下",
        "翻成",
        "译成",
        "译为",
        "改成",
        "改为",
        "改写成",
        "改写为",
        "改写一下",
        "改写",
        "重写成",
        "重写为",
        "重写一下",
        "重写",
        "转成",
        "转为",
        "转换成",
        "转换为",
        "换成",
        "写得更",
        "说得更",
        "改得更",
    ];
    starts_with_any(s, DIRECT_PREFIXES)
        || matches!(
            s,
            "翻译"
                | "润色"
                | "精简"
                | "总结"
                | "扩写"
                | "缩写"
                | "简化"
                | "整理"
                | "格式化"
                | "校对"
                | "纠错"
        )
}

fn matches_chinese_helper_verb(s: &str) -> bool {
    const HELPER_ACTIONS: &[&str] = &[
        "把",
        "改",
        "润色",
        "翻译",
        "翻成",
        "总结",
        "精简",
        "扩写",
        "缩写",
        "简化",
        "修",
        "整理",
        "格式化",
        "重写",
        "优化",
        "校对",
        "纠正",
        "纠错",
        "提炼",
        "转",
        "换",
        "用",
        "压缩",
    ];
    for helper in ["帮我", "给我", "帮忙"] {
        if let Some(rest) = s.strip_prefix(helper)
            && starts_with_any(rest.trim_start(), HELPER_ACTIONS)
        {
            return true;
        }
    }
    false
}

fn matches_chinese_yong_style(s: &str) -> bool {
    const ZH_STYLES: &[&str] = &[
        "英文",
        "英语",
        "中文",
        "汉语",
        "日语",
        "日文",
        "法语",
        "法文",
        "德语",
        "德文",
        "韩语",
        "韩文",
        "西班牙语",
        "更正式",
        "更口语",
        "更简洁",
        "更专业",
        "更礼貌",
        "更委婉",
        "更自然",
        "更地道",
        "更学术",
        "正式",
        "口语",
        "书面",
        "专业",
        "简洁",
        "列表",
        "要点",
        "表格",
        "项目符号",
        "分点",
    ];
    const EN_STYLES: &[&str] = &[
        "markdown", "json", "yaml", "toml", "html", "bullet", "english", "chinese",
    ];
    let Some(rest) = s.strip_prefix('用') else {
        return false;
    };
    let rest_lower = rest.to_ascii_lowercase();
    starts_with_any(rest, ZH_STYLES) || starts_with_any(&rest_lower, EN_STYLES)
}

fn matches_chinese_standalone_or_fix(s: &str) -> bool {
    const STANDALONE_PREFIXES: &[&str] = &[
        "总结一下",
        "总结成",
        "总结为",
        "总结出",
        "总结提炼",
        "润色一下",
        "润色成",
        "润色为",
        "精简一下",
        "精简成",
        "精简为",
        "扩写一下",
        "扩写成",
        "扩写为",
        "缩写一下",
        "缩写成",
        "缩写为",
        "简化一下",
        "简化成",
        "简化为",
        "整理一下",
        "整理成",
        "整理为",
        "格式化一下",
        "格式化成",
        "格式化为",
        "提炼一下",
        "提炼成",
        "提炼为",
        "优化一下",
        "校对一下",
    ];
    const FIX_TARGETS: &[&str] = &[
        "语法",
        "拼写",
        "错别字",
        "错字",
        "标点",
        "语病",
        "格式",
        "排版",
        "错误",
        "一下语法",
        "一下拼写",
        "一下错别字",
    ];
    if starts_with_any(s, STANDALONE_PREFIXES) {
        return true;
    }

    if let Some(rest) = s
        .strip_prefix("修一下")
        .or_else(|| s.strip_prefix("修改"))
        .or_else(|| s.strip_prefix("修正"))
        .or_else(|| s.strip_prefix("改一下"))
        .or_else(|| s.strip_prefix("改正"))
        .or_else(|| s.strip_prefix("纠正"))
        .or_else(|| s.strip_prefix("修"))
    {
        let rest = rest.trim_start_matches("一下").trim_start();
        if starts_with_any(rest, FIX_TARGETS) {
            return true;
        }
    }
    false
}

fn strip_chinese_selection_pronoun(after_ba: &str) -> Option<&str> {
    if let Some(after_zhe) = after_ba.strip_prefix('这') {
        for classifier in [
            "一段",
            "一句",
            "一些",
            "一个",
            "一篇",
            "一块",
            "一行",
            "段话",
            "句话",
            "段文字",
            "段内容",
            "部分",
            "段",
            "句",
            "些",
            "个",
            "篇",
            "块",
            "行",
            "话",
            "里",
        ] {
            if let Some(rest) = after_zhe.strip_prefix(classifier) {
                return Some(rest.trim_start());
            }
        }
        return Some(after_zhe.trim_start());
    }
    for pron in [
        "它",
        "上面",
        "下面",
        "选中部分",
        "选中内容",
        "选中的",
        "原文",
        "内容",
    ] {
        if let Some(rest) = after_ba.strip_prefix(pron) {
            return Some(rest.trim_start());
        }
    }
    None
}

fn is_english_imperative(utterance: &str) -> bool {
    let lower = utterance.to_ascii_lowercase();
    let mut s = lower.as_str().trim();

    for prefix in [
        "please ",
        "can you please ",
        "could you please ",
        "can you ",
        "could you ",
        "would you ",
        "help me ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
        }
    }
    if s.is_empty() {
        return false;
    }

    // Standalone or object-taking imperative verbs.
    for verb in [
        "translate",
        "rewrite",
        "summarize",
        "summarise",
        "polish",
        "shorten",
        "expand",
        "rephrase",
        "paraphrase",
        "proofread",
        "simplify",
        "condense",
    ] {
        if s == verb || s.starts_with(&format!("{verb} ")) {
            return true;
        }
    }

    // `make (this|it|these|the text) ...`
    if let Some(rest) = s.strip_prefix("make ")
        && starts_with_any(
            rest,
            &[
                "this ",
                "it ",
                "these ",
                "the text ",
                "this sentence ",
                "this paragraph ",
            ],
        )
    {
        return true;
    }

    // `fix (the )?(grammar|spelling|typos|...)` or `fix this` / `fix it`
    if let Some(rest) = s.strip_prefix("fix ") {
        let rest = rest.strip_prefix("the ").unwrap_or(rest);
        if starts_with_any(
            rest,
            &[
                "grammar",
                "spelling",
                "typo",
                "typos",
                "punctuation",
                "formatting",
                "errors",
                "mistakes",
                "this",
                "it",
                "all ",
            ],
        ) {
            return true;
        }
    }

    // `convert (this|it|these) to|into ...`
    if let Some(rest) = s.strip_prefix("convert ")
        && starts_with_any(
            rest,
            &[
                "this to ",
                "this into ",
                "it to ",
                "it into ",
                "these to ",
                "these into ",
                "to ",
                "into ",
            ],
        )
    {
        return true;
    }

    // `turn (this|it|these) into ...`
    if let Some(rest) = s.strip_prefix("turn ")
        && starts_with_any(rest, &["this into ", "it into ", "these into "])
    {
        return true;
    }

    // `format (this|it|as|to|into) ...`
    if let Some(rest) = s.strip_prefix("format ")
        && starts_with_any(rest, &["this", "it", "as ", "to ", "into "])
    {
        return true;
    }

    false
}

fn starts_with_any(s: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| s.starts_with(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_rewrite(selected: &str, spoken: &str, explicit: bool) {
        let intent = classify_selection_intent(selected, spoken, explicit);
        assert!(
            matches!(intent, SelectionIntent::Rewrite { .. }),
            "expected Rewrite for selected={selected:?}, spoken={spoken:?}, explicit={explicit}, \
             got {intent:?}"
        );
    }

    fn assert_direct(selected: &str, spoken: &str) {
        let intent = classify_selection_intent(selected, spoken, false);
        assert_eq!(
            intent,
            SelectionIntent::DirectReplace,
            "expected DirectReplace for selected={selected:?}, spoken={spoken:?}"
        );
    }

    #[test]
    fn explicit_rewrite_always_routes_to_rewrite() {
        assert_rewrite("crime", "Chime", true);
        assert_rewrite("", "随便说点什么", true);
        assert_rewrite("hello", "更正式", true);
    }

    #[test]
    fn empty_selection_always_direct_replaces_when_not_explicit() {
        assert_direct("", "翻译成英文");
        assert_direct("   \n\t ", "rewrite this formally");
    }

    #[test]
    fn empty_utterance_direct_replaces() {
        assert_direct("some selected paragraph", "");
        assert_direct("some selected paragraph", "   。，");
    }

    #[test]
    fn short_typo_replacement_strictly_direct_replaces() {
        assert_direct("crime", "Chime");
        assert_direct("recieve", "receive");
        assert_direct("苹果手机", "华为手机");
        assert_direct("明天见", "后天见");
        assert_direct("foo_bar", "baz_qux");
    }

    #[test]
    fn non_imperative_utterance_over_long_selection_direct_replaces() {
        let long_text =
            "这是一段超过三十个字符的选中文本，用来测试当用户直接口述新句子时不会误触发改写。";
        assert_direct(long_text, "今天下午三点在二号会议室同步项目进度");
        assert_direct(
            "This is a longer selected English sentence with more than thirty characters.",
            "Let us meet at 3 PM tomorrow in the main conference room.",
        );
    }

    #[test]
    fn zh_ba_zhe_duan_rewrite_commands() {
        assert_rewrite("这是一段文字", "把这段改成更正式的语气", false);
        assert_rewrite("这是一段文字", "把这句翻译成英文", false);
        assert_rewrite("这是一段文字", "把这些整理成列表", false);
        assert_rewrite("这是一段文字", "把这个精简一下", false);
        assert_rewrite("这是一段文字", "把这段扩写得更详细", false);
        assert_rewrite("这是一段文字", "把这段润色一下。", false);
        assert_rewrite("这是一段文字", "把这段格式化成 Markdown", false);
        assert_rewrite("这是一段文字", "把这段总结成三点", false);
        assert_rewrite("这是一段文字", "请把这段简化一下", false);
        assert_rewrite("这是一段文字", "把它换成更委婉的说法", false);
    }

    #[test]
    fn zh_direct_translate_and_gaicheng_commands() {
        assert_rewrite("Hello world", "翻译成中文", false);
        assert_rewrite("你好世界", "翻译成地道的英文", false);
        assert_rewrite("你好世界", "翻成日语", false);
        assert_rewrite("一些草稿", "改成正式邮件语气", false);
        assert_rewrite("一些草稿", "改为项目符号列表", false);
        assert_rewrite("一些草稿", "改写成更简洁的表达", false);
        assert_rewrite("一些草稿", "重写一下", false);
    }

    #[test]
    fn zh_bangwo_commands() {
        assert_rewrite("今天开会讨论了很多事情", "帮我总结一下", false);
        assert_rewrite("今天开会讨论了很多事情", "帮我润色这段话", false);
        assert_rewrite("今天开会讨论了很多事情", "帮我翻译成英文", false);
        assert_rewrite("今天开会讨论了很多事情", "帮我精简到两句话", false);
        assert_rewrite("今天开会讨论了很多事情", "帮我扩写一下", false);
        assert_rewrite("今天开会讨论了很多事情", "帮我修一下语法错误", false);
        assert_rewrite("今天开会讨论了很多事情", "请帮我整理成要点", false);
    }

    #[test]
    fn zh_yong_style_and_format_commands() {
        assert_rewrite("项目延期了", "用英文重写", false);
        assert_rewrite("The project is delayed", "用中文表达", false);
        assert_rewrite("这事儿不行", "用更正式的语气表达", false);
        assert_rewrite("尊敬的阁下", "用更口语的方式说", false);
        assert_rewrite("第一点 第二点", "用列表整理", false);
        assert_rewrite("key value", "用Markdown表格排版", false);
    }

    #[test]
    fn zh_standalone_and_grammar_fix_commands() {
        assert_rewrite("一大段会议记录", "总结一下", false);
        assert_rewrite("一大段会议记录", "总结成一句话", false);
        assert_rewrite("一大段会议记录", "润色一下", false);
        assert_rewrite("一大段会议记录", "润色", false);
        assert_rewrite("一大段会议记录", "精简一下", false);
        assert_rewrite("一大段会议记录", "精简", false);
        assert_rewrite("他昨天的去商店买了苹果", "修一下语法", false);
        assert_rewrite("he go to school", "修改拼写错误", false);
        assert_rewrite("这里有错别字", "修错别字", false);
    }

    #[test]
    fn en_imperative_translate_rewrite_summarize() {
        assert_rewrite("你好世界", "translate to English", false);
        assert_rewrite("Hello world", "Please translate this into Chinese.", false);
        assert_rewrite("draft text", "rewrite more concisely", false);
        assert_rewrite("long text here", "summarize in 3 bullet points", false);
        assert_rewrite("long text here", "Summarize", false);
    }

    #[test]
    fn en_imperative_make_fix_convert_turn_polish_shorten_expand() {
        assert_rewrite("hey send me the file", "make this more polite", false);
        assert_rewrite("hey send me the file", "make it shorter", false);
        assert_rewrite("she dont knows", "fix grammar", false);
        assert_rewrite("she dont knows", "fix the spelling and typos", false);
        assert_rewrite("a, b, c", "convert this to a markdown list", false);
        assert_rewrite("a, b, c", "convert it into JSON", false);
        assert_rewrite("rough draft", "polish this paragraph", false);
        assert_rewrite("verbose draft", "shorten this", false);
        assert_rewrite("brief outline", "expand with more details", false);
        assert_rewrite("notes", "turn this into an email", false);
        assert_rewrite("notes", "Could you turn it into bullet points?", false);
    }

    #[test]
    fn normalized_instruction_strips_surrounding_whitespace_and_punctuation() {
        let intent = classify_selection_intent("hello", "  翻译成中文。 ", false);
        assert_eq!(
            intent,
            SelectionIntent::Rewrite {
                normalized_instruction: "翻译成中文".to_string()
            }
        );
    }

    #[test]
    fn mixed_zh_en_short_words_not_false_positive() {
        assert_direct("fix", "prefix");
        assert_direct("make", "maker");
        assert_direct("turn", "return");
        assert_direct("summary", "summer");
        assert_direct("用户", "用户名");
        assert_direct("使用", "用处很大");
        assert_direct("修改", "修理厂");
    }

    #[test]
    fn polite_prefix_does_not_turn_ordinary_text_into_rewrite() {
        assert_direct("old text", "请大家明天准时参会");
        assert_direct("old text", "Please bring your laptop tomorrow");
        assert_direct("old text", "Can you send the invoice by Friday");
    }

    #[test]
    fn short_selection_with_explicit_imperative_still_rewrites() {
        assert_rewrite("crime", "translate to Chinese", false);
        assert_rewrite("你好", "翻译成英文", false);
        assert_rewrite("he go", "fix grammar", false);
    }

    #[test]
    fn english_case_insensitivity() {
        assert_rewrite("some text", "TRANSLATE TO JAPANESE", false);
        assert_rewrite("some text", "Make This Professional", false);
        assert_rewrite("some text", "FIX THE TYPOS", false);
    }

    #[test]
    fn english_additional_rewrite_verbs() {
        assert_rewrite("some text", "rephrase this sentence", false);
        assert_rewrite("some text", "paraphrase", false);
        assert_rewrite("some text", "proofread this", false);
        assert_rewrite("some text", "simplify for beginners", false);
        assert_rewrite("some text", "format as markdown table", false);
    }

    #[test]
    fn zh_additional_rewrite_patterns() {
        assert_rewrite("原文内容", "改得更自然一点", false);
        assert_rewrite("原文内容", "写得更专业", false);
        assert_rewrite("原文内容", "转成繁体中文", false);
        assert_rewrite("原文内容", "纠正错别字", false);
        assert_rewrite("原文内容", "提炼成三个要点", false);
    }

    #[test]
    fn zh_ba_without_selection_pronoun_is_direct_replace() {
        assert_direct("旧文本", "把门关上");
        assert_direct("旧文本", "把咖啡放桌子上");
    }

    #[test]
    fn en_verb_prefix_collision_is_direct_replace() {
        assert_direct("old", "translated");
        assert_direct("old", "polished wood");
        assert_direct("old", "shortened url");
        assert_direct("old", "expanded view");
    }

    #[test]
    fn zh_yong_without_style_target_is_direct_replace() {
        assert_direct("旧文本", "用手机拍的照片");
        assert_direct("旧文本", "用心做好每一件事");
    }

    #[test]
    fn zh_bangwo_without_rewrite_verb_is_direct_replace() {
        assert_direct("旧文本", "帮我拿一下快递");
        assert_direct("旧文本", "帮我订一杯咖啡");
    }

    #[test]
    fn whitespace_only_and_punctuation_only_cases() {
        assert_direct("abc", "   ");
        assert_direct("abc", "！？。");
        assert_rewrite("abc", "  润色一下！ ", false);
    }

    #[test]
    fn unicode_boundary_30_chars_check() {
        let exact_30 = "一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十";
        assert_eq!(exact_30.chars().count(), 30);
        assert_direct(exact_30, "替换后的新句子");
        assert_rewrite(exact_30, "精简一下", false);
    }
}
