//! Sub-millisecond Lifetime Personal Memory Phonetic RAG (`Pass 1 -> Pass 2`).
//!
//! Indexes up to hundreds of lifetime personal entities (typed keyboard habits + past spoken
//! entities + custom `.imepack` phrases) by Mandarin fuzzy-normalized syllable signatures so that
//! right after Pass 1 emits an acoustic draft (e.g. `"……就像受精体……离现在的圣下门很远……"`),
//! Chime retrieves matching personal terms (`瘦金体`, `上下文`) in `< 0.5 ms` regardless of how
//! far back in time or context they were last used, and injects them dynamically into Pass 2's
//! `terms:` prompt.

use std::collections::{HashMap, HashSet};

use pinyin::ToPinyinMulti;

/// A single CJK entry in the lifetime phonetic memory index.
#[derive(Debug, Clone)]
struct PhoneticEntry {
    surface: String,
    /// Primary fuzzy-normalized syllable sequence (one per CJK character).
    fuzzy_syls: Vec<String>,
    /// Rank priority (smaller index in the pre-ranked lifetime list = higher personal frequency).
    rank: usize,
}

/// In-memory fuzzy phonetic index over a user's lifetime high-information personal entities.
#[derive(Debug, Default, Clone)]
pub struct PhoneticMemoryIndex {
    /// Exact fuzzy-key (`"sou|jin|ti"`) -> indices into `entries`.
    exact: HashMap<String, Vec<usize>>,
    /// Entries grouped by character length (`2..=6`) for fast 1-syllable near-phonetic scans on
    /// 3..=5 char spans (`圣下门` -> `上下文`).
    by_len: HashMap<usize, Vec<usize>>,
    entries: Vec<PhoneticEntry>,
}

impl PhoneticMemoryIndex {
    /// Builds a phonetic index from pre-ranked lifetime personal entity surfaces (highest priority
    /// first). Pure ASCII/bilingual entities are skipped from CJK syllable indexing since Pass 1
    /// handles them via pre-speech biasing; CJK 2..=6 char entities are indexed with heteronym
    /// support.
    #[must_use]
    pub fn from_terms<'a, I>(terms: I) -> Self
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut idx = Self::default();
        let mut seen = HashSet::new();
        for (rank, raw) in terms.into_iter().enumerate() {
            let surf = raw.trim();
            let chars: Vec<char> = surf.chars().collect();
            let len = chars.len();
            if !(2..=6).contains(&len) || !chars.iter().all(|&c| is_cjk_han(c)) {
                continue;
            }
            if !seen.insert(surf.to_string()) {
                continue;
            }
            let per_char_opts: Vec<Vec<String>> =
                chars.iter().map(|&c| char_fuzzy_syllables(c)).collect();
            if per_char_opts.iter().any(Vec::is_empty) {
                continue;
            }
            let primary: Vec<String> = per_char_opts.iter().map(|v| v[0].clone()).collect();
            let entry_idx = idx.entries.len();
            idx.entries.push(PhoneticEntry {
                surface: surf.to_string(),
                fuzzy_syls: primary,
                rank,
            });
            idx.by_len.entry(len).or_default().push(entry_idx);

            // Index primary + up to 4 heteronym combinations so multi-pronunciation words like
            // `重`/`长`/`行` match reliably.
            let mut keys = Vec::with_capacity(4);
            expand_keys(
                &per_char_opts,
                0,
                &mut Vec::with_capacity(len),
                &mut keys,
                4,
            );
            for key in keys {
                idx.exact.entry(key).or_default().push(entry_idx);
            }
        }
        idx
    }

    /// Returns `true` when the index has no indexed CJK personal entities.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Scans Pass 1 `draft` for 2..=5 char CJK spans that phonetically collide with any indexed
    /// lifetime personal entity (exact fuzzy pinyin for 2..=5 chars, plus near-phonetic 1-syllable
    /// tolerance for 3..=5 chars such as `圣下门 -> 上下文`), returning up to `max_hits` entities
    /// ordered by match strength and personal rank.
    #[must_use]
    pub fn retrieve_for_draft(&self, draft: &str, max_hits: usize) -> Vec<String> {
        if self.entries.is_empty() || max_hits == 0 || draft.trim().is_empty() {
            return Vec::new();
        }
        let chars: Vec<char> = draft.chars().collect();
        let n = chars.len();
        if n < 2 {
            return Vec::new();
        }

        // Precompute fuzzy syllables once per character in `draft` (`O(n)`).
        let char_opts: Vec<Vec<String>> = chars
            .iter()
            .map(|&c| {
                if is_cjk_han(c) {
                    char_fuzzy_syllables(c)
                } else {
                    Vec::new()
                }
            })
            .collect();

        // Track `(tier, rank)` per matched entry_idx:
        //   tier 0 = exact fuzzy-pinyin match (`受精体 -> 瘦金体`),
        //   tier 1 = strong near-phonetic match on 3..=5 chars (`圣下门 -> 上下文`).
        let mut best_match: HashMap<usize, (u8, usize)> = HashMap::new();

        for span_len in (2..=5).rev() {
            if n < span_len {
                continue;
            }
            for start in 0..=(n - span_len) {
                if (start..start + span_len).any(|i| char_opts[i].is_empty()) {
                    continue;
                }
                let span_str: String = chars[start..start + span_len].iter().collect();

                // 1. Exact fuzzy-pinyin lookup (handles `in/ing`, `en/eng`, `an/ang`, `z/zh`,
                //    `c/ch`, `s/sh`, `n/l`, `f/h`, and heteronyms in O(1)).
                let mut span_keys = Vec::with_capacity(4);
                expand_keys(
                    &char_opts[start..start + span_len],
                    0,
                    &mut Vec::with_capacity(span_len),
                    &mut span_keys,
                    4,
                );
                for key in &span_keys {
                    if let Some(indices) = self.exact.get(key) {
                        for &eidx in indices {
                            let entry = &self.entries[eidx];
                            if entry.surface == span_str {
                                continue;
                            }
                            best_match
                                .entry(eidx)
                                .and_modify(|cur| {
                                    if (0, entry.rank) < *cur {
                                        *cur = (0, entry.rank);
                                    }
                                })
                                .or_insert((0, entry.rank));
                        }
                    }
                }

                // 2. Near-phonetic match for 3..=5 char personal entities (catches acoustic slips
                //    where 1-2 syllables drift slightly, e.g. `圣下门` `sen-xia-men` vs `上下文`
                //    `san-xia-wen` — requires at least `span_len - 2` exact syllable hits and every
                //    mismatched syllable to be phonetically close!).
                if span_len >= 3
                    && let Some(cands) = self.by_len.get(&span_len)
                {
                    let span_primary: Vec<&str> = (start..start + span_len)
                        .map(|i| char_opts[i][0].as_str())
                        .collect();
                    for &eidx in cands {
                        if best_match.contains_key(&eidx) {
                            continue;
                        }
                        let entry = &self.entries[eidx];
                        if entry.surface == span_str {
                            continue;
                        }
                        if is_near_phonetic_match(&span_primary, &entry.fuzzy_syls) {
                            best_match.insert(eidx, (1, entry.rank));
                        }
                    }
                }
            }
        }

        let mut scored: Vec<(u8, usize, usize)> = best_match
            .into_iter()
            .map(|(eidx, (tier, rank))| (tier, rank, eidx))
            .collect();
        scored.sort_unstable();
        scored
            .into_iter()
            .take(max_hits)
            .map(|(_, _, eidx)| self.entries[eidx].surface.clone())
            .collect()
    }
}

/// Checks whether two same-length (3..=5) fuzzy syllable sequences are acoustically close enough
/// to represent an ASR mishearing of a personal term (e.g. `圣下门` `sen-xia-men` vs `上下文`
/// `san-xia-wen`, or `瘦金体` vs `首筋体`).
///
/// Requires:
/// - At least `len - 2` exact fuzzy-syllable matches (and `>= 1` exact match for 3-char terms, `>=
///   2` for 4-char, `>= 3` for 5-char),
/// - Every non-identical syllable pair must be acoustically confusable (edit distance `<= 1` on
///   fuzzy-normalized ASCII syllables, or shared final/initial with nasal/glide confusion such as
///   `en<->an`, `men<->wen`).
fn is_near_phonetic_match(a: &[&str], b: &[String]) -> bool {
    if a.len() != b.len() || a.len() < 3 {
        return false;
    }
    let mut exact = 0usize;
    let mut close_diffs = 0usize;
    for (&sa, sb) in a.iter().zip(b.iter()) {
        if sa == sb.as_str() {
            exact += 1;
        } else if syllables_acoustically_close(sa, sb) {
            close_diffs += 1;
        } else {
            return false;
        }
    }
    // For 3-char terms: either 2 exact + 1 close, OR 1 exact + 2 very-close (e.g. `圣下门` vs
    // `上下文`: `xia` exact, `sen~san` edit-1, `men~wen` edit-1).
    let min_exact = a.len().saturating_sub(2).max(1);
    exact >= min_exact && close_diffs > 0 && exact + close_diffs == a.len()
}

fn syllables_acoustically_close(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len().abs_diff(bb.len()) > 1 {
        return false;
    }
    // Single-character substitution / insertion / deletion (covers `sen<->san`, `men<->wen`,
    // `ji<->qi`, `di<->ti`, `gu<->ku`, `bu<->pu`, `zuo<->zhuo`, etc.).
    levenshtein_le_1(ab, bb)
}

fn levenshtein_le_1(a: &[u8], b: &[u8]) -> bool {
    if a == b {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let diff = long.len() - short.len();
    if diff > 1 {
        return false;
    }
    if diff == 0 {
        let mut mismatches = 0usize;
        for (&x, &y) in short.iter().zip(long.iter()) {
            if x != y {
                mismatches += 1;
                if mismatches > 1 {
                    return false;
                }
            }
        }
        return mismatches <= 1;
    }
    // diff == 1: at most one insertion in `long`.
    let mut i = 0usize;
    let mut j = 0usize;
    let mut skipped = false;
    while i < short.len() && j < long.len() {
        if short[i] == long[j] {
            i += 1;
            j += 1;
        } else if !skipped {
            skipped = true;
            j += 1;
        } else {
            return false;
        }
    }
    true
}

fn is_cjk_han(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn char_fuzzy_syllables(c: char) -> Vec<String> {
    let mut out = Vec::with_capacity(2);
    if let Some(multi) = c.to_pinyin_multi() {
        for py in multi {
            let norm = normalize_fuzzy_syllable(py.plain());
            if !norm.is_empty() && !out.contains(&norm) {
                out.push(norm);
                if out.len() >= 2 {
                    break;
                }
            }
        }
    }
    out
}

/// Folds Mandarin acoustic confusions (`zh->z`, `ch->c`, `sh->s`, `n->l`, `f->h`, `ang->an`,
/// `eng->en`, `ing->in`, `iang->ian`, `uang->uan`) into a canonical fuzzy key.
#[must_use]
pub fn normalize_fuzzy_syllable(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return s;
    }
    // Initial folding.
    if let Some(rest) = s.strip_prefix("zh") {
        s = format!("z{rest}");
    } else if let Some(rest) = s.strip_prefix("ch") {
        s = format!("c{rest}");
    } else if let Some(rest) = s.strip_prefix("sh") {
        s = format!("s{rest}");
    } else if let Some(rest) = s.strip_prefix('n') {
        s = format!("l{rest}");
    } else if let Some(rest) = s.strip_prefix('f') {
        s = format!("h{rest}");
    }
    // Final folding (`-ng -> -n`).
    if let Some(stem) = s.strip_suffix("ng") {
        s = format!("{stem}n");
    }
    s
}

fn expand_keys(
    opts: &[Vec<String>],
    pos: usize,
    cur: &mut Vec<String>,
    out: &mut Vec<String>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    if pos == opts.len() {
        out.push(cur.join("|"));
        return;
    }
    for choice in &opts[pos] {
        cur.push(choice.clone());
        expand_keys(opts, pos + 1, cur, out, limit);
        cur.pop();
        if out.len() >= limit {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retrieves_lifetime_personal_entities_for_exact_and_near_homophones() {
        let index = PhoneticMemoryIndex::from_terms([
            "瘦金体",
            "上下文",
            "基座",
            "异体字",
            "苹方",
            "北宋徽宗",
            "无关专名",
        ]);

        let draft = "哪怕离现在的圣下门很远，就像受精体，北宋徽宗皇帝的那个受精体，还有机作字体。";
        let hits = index.retrieve_for_draft(draft, 6);
        assert!(
            hits.contains(&"瘦金体".to_string()),
            "expected 瘦金体 in {hits:?}"
        );
        assert!(
            hits.contains(&"基座".to_string()),
            "expected 基座 in {hits:?}"
        );
        assert!(
            hits.contains(&"上下文".to_string()),
            "expected 上下文 in {hits:?}"
        );
        assert!(
            !hits.contains(&"无关专名".to_string()),
            "unrelated term should not match: {hits:?}"
        );
        assert!(
            !hits.contains(&"北宋徽宗".to_string()),
            "already exact surface in draft should not waste a hit slot: {hits:?}"
        );
    }

    #[test]
    fn skips_non_matching_biology_context_when_unrelated() {
        let index = PhoneticMemoryIndex::from_terms(["瘦金体", "上下文"]);
        let hits = index.retrieve_for_draft("今天天气真不错，我们去公园散步吧。", 6);
        assert!(hits.is_empty(), "expected no hits, got {hits:?}");
    }
}
