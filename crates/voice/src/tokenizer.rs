//! Zero-dependency pure-Rust Qwen3 Byte-Level BPE tokenizer (`vocab.json` + `merges.txt`)
//! tailored for Qwen3-ASR prompt construction and decoded transcript extraction.

use std::{collections::HashMap, fs, path::Path};

use crate::VoiceError;

/// Special token IDs used by Qwen3-ASR prompts.
pub const IM_START_ID: i32 = 151_644;
/// `<|im_end|>` token ID.
pub const IM_END_ID: i32 = 151_645;
/// `<|endoftext|>` token ID.
pub const ENDOFTEXT_ID: i32 = 151_643;
/// `<|audio_start|>` token ID.
pub const AUDIO_START_ID: i32 = 151_669;
/// `<|audio_end|>` token ID.
pub const AUDIO_END_ID: i32 = 151_670;
/// `<|audio_pad|>` token ID.
pub const AUDIO_PAD_ID: i32 = 151_676;
/// `<asr_text>` tag delimiter emitted after language detection.
pub const ASR_TEXT_TAG: &str = "<asr_text>";

/// Compact Byte-Level BPE tokenizer for Qwen3-ASR.
#[derive(Debug)]
pub struct Qwen3Tokenizer {
    token_to_id: HashMap<String, i32>,
    id_to_token: HashMap<i32, String>,
    special_tokens: HashMap<String, i32>,
    special_ids: HashMap<i32, String>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Qwen3Tokenizer {
    /// Loads `vocab.json` and `merges.txt` from a voice pack directory.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::InvalidPack`] or [`VoiceError::Parse`] if files are missing or
    /// malformed.
    pub fn from_dir(dir: &Path) -> Result<Self, VoiceError> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");

        let vocab_raw = fs::read_to_string(&vocab_path).map_err(|e| {
            VoiceError::InvalidPack(format!("failed to read {}: {e}", vocab_path.display()))
        })?;
        let token_to_id: HashMap<String, i32> = serde_json::from_str(&vocab_raw)
            .map_err(|e| VoiceError::Parse(format!("invalid vocab.json: {e}")))?;

        let mut id_to_token = HashMap::with_capacity(token_to_id.len());
        for (tok, &id) in &token_to_id {
            id_to_token.insert(id, tok.clone());
        }

        let merges_raw = fs::read_to_string(&merges_path).map_err(|e| {
            VoiceError::InvalidPack(format!("failed to read {}: {e}", merges_path.display()))
        })?;
        let mut merge_ranks = HashMap::new();
        let mut rank = 0usize;
        for line in merges_raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("#version:") {
                continue;
            }
            if let Some((a, b)) = trimmed.split_once(' ') {
                merge_ranks.insert((a.to_owned(), b.to_owned()), rank);
                rank += 1;
            }
        }

        let mut special_tokens = HashMap::new();
        let mut special_ids = HashMap::new();
        for &(tok, id) in &[
            ("<|endoftext|>", ENDOFTEXT_ID),
            ("<|im_start|>", IM_START_ID),
            ("<|im_end|>", IM_END_ID),
            ("<|audio_start|>", AUDIO_START_ID),
            ("<|audio_end|>", AUDIO_END_ID),
            ("<|audio_pad|>", AUDIO_PAD_ID),
            (ASR_TEXT_TAG, 151_704),
        ] {
            special_tokens.insert(tok.to_owned(), id);
            special_ids.insert(id, tok.to_owned());
        }

        // Ingest any special tokens declared in tokenizer_config.json if present (overriding
        // default 151K IDs when using a pruned vocabulary pack).
        let tok_cfg_path = dir.join("tokenizer_config.json");
        if let Ok(raw) = fs::read_to_string(&tok_cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(added) = val
                .get("added_tokens_decoder")
                .and_then(serde_json::Value::as_object)
        {
            for (id_str, entry) in added {
                if let (Ok(id), Some(content)) = (
                    id_str.parse::<i32>(),
                    entry.get("content").and_then(serde_json::Value::as_str),
                ) {
                    if let Some(old_id) = special_tokens.insert(content.to_owned(), id)
                        && old_id != id
                    {
                        special_ids.remove(&old_id);
                    }
                    special_ids.insert(id, content.to_owned());
                }
            }
        }
        // Also honor remapped special tokens stored directly in vocab.json.
        for tok in [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
            ASR_TEXT_TAG,
        ] {
            if let Some(&id) = token_to_id.get(tok) {
                if let Some(old_id) = special_tokens.insert(tok.to_owned(), id)
                    && old_id != id
                {
                    special_ids.remove(&old_id);
                }
                special_ids.insert(id, tok.to_owned());
            }
        }

        let (byte_to_char, char_to_byte) = build_byte_unicode_tables();

        Ok(Self {
            token_to_id,
            id_to_token,
            special_tokens,
            special_ids,
            merge_ranks,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Builds `(prefix_ids, suffix_ids)` surrounding the audio feature embeddings:
    ///
    /// `<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|>`
    /// `[audio_features]`
    /// `<|audio_end|><|im_end|>\n<|im_start|>assistant\n`
    #[must_use]
    pub fn build_asr_prompt_parts(&self, system_prompt: &str) -> (Vec<i32>, Vec<i32>) {
        let im_start = self.special_id("<|im_start|>").unwrap_or(IM_START_ID);
        let im_end = self.special_id("<|im_end|>").unwrap_or(IM_END_ID);
        let audio_start = self.special_id("<|audio_start|>").unwrap_or(AUDIO_START_ID);
        let audio_end = self.special_id("<|audio_end|>").unwrap_or(AUDIO_END_ID);

        let mut prefix = Vec::with_capacity(64);
        prefix.push(im_start);
        prefix.extend(self.encode_plain("system\n"));
        if !system_prompt.trim().is_empty() {
            prefix.extend(self.encode_plain(system_prompt.trim()));
        }
        prefix.push(im_end);
        prefix.extend(self.encode_plain("\n"));
        prefix.push(im_start);
        prefix.extend(self.encode_plain("user\n"));
        prefix.push(audio_start);

        let mut suffix = Vec::with_capacity(16);
        suffix.push(audio_end);
        suffix.push(im_end);
        suffix.extend(self.encode_plain("\n"));
        suffix.push(im_start);
        suffix.extend(self.encode_plain("assistant\n"));

        (prefix, suffix)
    }

    /// Builds a pure text-only Qwen3 `ChatML` prompt for Pass 2 `mode: deliver` global rewriting:
    /// `<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\
    /// n<|im_start|>assistant\n`
    #[must_use]
    pub fn build_chat_prompt_ids(&self, system_prompt: &str, user_text: &str) -> Vec<i32> {
        let im_start = self.special_id("<|im_start|>").unwrap_or(IM_START_ID);
        let im_end = self.special_id("<|im_end|>").unwrap_or(IM_END_ID);

        let mut ids = Vec::with_capacity(128);
        ids.push(im_start);
        ids.extend(self.encode_plain("system\n"));
        if !system_prompt.trim().is_empty() {
            ids.extend(self.encode_plain(system_prompt.trim()));
        }
        ids.push(im_end);
        ids.extend(self.encode_plain("\n"));
        ids.push(im_start);
        ids.extend(self.encode_plain("user\n"));
        if !user_text.trim().is_empty() {
            ids.extend(self.encode_plain(user_text.trim()));
        }
        ids.push(im_end);
        ids.extend(self.encode_plain("\n"));
        ids.push(im_start);
        ids.extend(self.encode_plain("assistant\n"));
        ids
    }

    /// Encodes plain UTF-8 text (no special token parsing) via Byte-Level BPE.
    #[must_use]
    pub fn encode_plain(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        for piece in pre_tokenize(text) {
            let mapped: String = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[usize::from(b)])
                .collect();
            for token in self.bpe(&mapped) {
                if let Some(&id) = self.token_to_id.get(&token) {
                    out.push(id);
                } else {
                    // Fallback to individual mapped byte tokens.
                    for ch in token.chars() {
                        let single = ch.to_string();
                        if let Some(&id) = self.token_to_id.get(&single) {
                            out.push(id);
                        }
                    }
                }
            }
        }
        out
    }

    /// Decodes generated token IDs into raw text (preserving `<asr_text>` tag so caller can strip
    /// the `language X<asr_text>` header cleanly).
    #[must_use]
    pub fn decode_raw(&self, ids: &[i32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 3);
        let mut out = String::new();
        for &id in ids {
            if let Some(special) = self.special_ids.get(&id) {
                if !bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&bytes));
                    bytes.clear();
                }
                if special == ASR_TEXT_TAG {
                    out.push_str(ASR_TEXT_TAG);
                }
                continue;
            }
            if let Some(tok) = self.id_to_token.get(&id) {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }
        if !bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&bytes));
        }
        out
    }

    /// Looks up a special token ID by name.
    #[must_use]
    pub fn special_id(&self, name: &str) -> Option<i32> {
        self.special_tokens.get(name).copied()
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx: Option<usize> = None;
            for i in 0..(word.len() - 1) {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(word[i].clone(), word[i + 1].clone()))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
            let Some(merge_at) = best_idx else {
                break;
            };
            let first = word[merge_at].clone();
            let second = word[merge_at + 1].clone();
            let mut next_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    next_word.push(merged);
                    i += 2;
                } else {
                    next_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = next_word;
            if word.len() <= 1 {
                break;
            }
        }
        word
    }
}

/// Extracts `(detected_language, transcript)` from Qwen3-ASR's `language X<asr_text>text` output.
/// Returns empty transcript when the model emits `language None` (silence / non-speech).
#[must_use]
pub fn parse_asr_output(raw: &str) -> (Option<String>, String) {
    if let Some(pos) = raw.find(ASR_TEXT_TAG) {
        let header = raw[..pos].trim();
        let body = raw[pos + ASR_TEXT_TAG.len()..].trim();
        if let Some(lang) = header.strip_prefix("language ") {
            let lang = lang.trim();
            if lang.eq_ignore_ascii_case("none") {
                return (None, String::new());
            }
            return (Some(lang.to_owned()), body.to_owned());
        }
        return (None, body.to_owned());
    }
    (None, raw.trim().to_owned())
}

/// GPT-2 / Qwen2 byte-to-unicode bijective mapping.
fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u16> = Vec::with_capacity(256);
    bs.extend(u16::from(b'!')..=u16::from(b'~'));
    bs.extend(0xA1_u16..=0xAC_u16);
    bs.extend(0xAE_u16..=0xFF_u16);

    let mut cs = bs.clone();
    let mut n = 0_u16;
    for b in 0_u16..=255_u16 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(u32::from(c)) {
            let b_u8 = u8::try_from(b).unwrap_or(0);
            byte_to_char[usize::from(b_u8)] = ch;
            char_to_byte.insert(ch, b_u8);
        }
    }
    (byte_to_char, char_to_byte)
}

/// Lightweight GPT-2 / Qwen2-compatible pre-tokenizer splitting ASCII words, digits, newlines,
/// CJK characters, and punctuation without pulling in regex engines.
fn pre_tokenize(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rest = &text[i..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch == '\n' || ch == '\r' {
            let start = i;
            i += ch.len_utf8();
            pieces.push(&text[start..i]);
            continue;
        }
        if ch == ' ' {
            let start = i;
            i += 1;
            if let Some(next_ch) = text[i..].chars().next() {
                if next_ch.is_alphabetic() {
                    while let Some(c) = text[i..].chars().next() {
                        if c.is_alphabetic() || (next_ch.is_ascii_alphabetic() && c == '\'') {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                } else if !next_ch.is_whitespace() && !next_ch.is_ascii_digit() {
                    i += next_ch.len_utf8();
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }
        if ch.is_alphabetic() {
            let start = i;
            let ascii_run = ch.is_ascii_alphabetic();
            while let Some(c) = text[i..].chars().next() {
                if c.is_alphabetic() || (ascii_run && c == '\'') {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }
        if ch.is_ascii_digit() {
            let start = i;
            i += 1;
            pieces.push(&text[start..i]);
            continue;
        }
        let start = i;
        i += ch.len_utf8();
        pieces.push(&text[start..i]);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_asr_language_tag_and_silence() {
        assert_eq!(
            parse_asr_output("language Chinese<asr_text>你好，世界。"),
            (Some("Chinese".into()), "你好，世界。".into())
        );
        assert_eq!(
            parse_asr_output("language None<asr_text>"),
            (None, String::new())
        );
        assert_eq!(parse_asr_output("纯文本测试"), (None, "纯文本测试".into()));
    }
}
