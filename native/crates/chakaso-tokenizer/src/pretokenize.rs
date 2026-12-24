//! The two named pre-tokenizers of `chakaso.training.subword`, as scanners.
//!
//! Character classes follow Python's `re` with `re.UNICODE` on `str`:
//! * `\w` is `str.isalnum()` or `_`: general categories L* and N* (see [`is_word`]).
//! * `\s` is `str.isspace()`: Unicode White_Space plus the ASCII separators U+001C..U+001F, which Python
//!   counts as whitespace and Rust's `char::is_whitespace` does not.

use unicode_general_category::{get_general_category, GeneralCategory as G};

/// Which rule cuts text into pieces before merges apply. Names are the artifact's `pre_tokenizer` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PreTokenizer {
    /// `\w+|\s+|[^\w\s]` — what every vocabulary that names no rule was written under.
    WordRun,
    /// `[ ]?\w+|[ ]?[^\w\s]|\s*[^\S ]|\s+(?!\S)|\s+` — ADR-0048, adopted as the default by ADR-0051.
    SpacePrefixed,
}

impl PreTokenizer {
    pub const WORD_RUN: &'static str = "word-run|whitespace-run|single-symbol";
    pub const SPACE_PREFIXED: &'static str = "space-prefixed-word|space-prefixed-symbol|whitespace-run";

    pub fn name(self) -> &'static str {
        match self {
            Self::WordRun => Self::WORD_RUN,
            Self::SpacePrefixed => Self::SPACE_PREFIXED,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            Self::WORD_RUN => Some(Self::WordRun),
            Self::SPACE_PREFIXED => Some(Self::SpacePrefixed),
            _ => None,
        }
    }
}

impl Default for PreTokenizer {
    fn default() -> Self {
        Self::SpacePrefixed
    }
}

#[inline]
pub fn is_word(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    matches!(
        get_general_category(c),
        G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
            | G::DecimalNumber
            | G::LetterNumber
            | G::OtherNumber
    )
}

#[inline]
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Split `text` into pieces (as byte ranges of `text`, joined they are the whole input).
pub fn pre_tokenize(text: &str, rule: PreTokenizer) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let end = match rule {
            PreTokenizer::WordRun => word_run_piece(&chars, i),
            PreTokenizer::SpacePrefixed => space_prefixed_piece(&chars, i),
        };
        debug_assert!(end > i);
        out.push(&text[byte_at(i)..byte_at(end)]);
        i = end;
    }
    out
}

fn run_end(chars: &[(usize, char)], start: usize, class: fn(char) -> bool) -> usize {
    let mut j = start;
    while j < chars.len() && class(chars[j].1) {
        j += 1;
    }
    j
}

fn is_symbol(c: char) -> bool {
    !is_word(c) && !is_space(c)
}

fn word_run_piece(chars: &[(usize, char)], i: usize) -> usize {
    let c = chars[i].1;
    if is_word(c) {
        run_end(chars, i, is_word)
    } else if is_space(c) {
        run_end(chars, i, is_space)
    } else {
        i + 1
    }
}

fn space_prefixed_piece(chars: &[(usize, char)], i: usize) -> usize {
    let n = chars.len();
    let c = chars[i].1;
    let next = if i + 1 < n { Some(chars[i + 1].1) } else { None };
    // 1. [ ]?\w+
    if is_word(c) {
        return run_end(chars, i, is_word);
    }
    if c == ' ' && next.is_some_and(is_word) {
        return run_end(chars, i + 1, is_word);
    }
    // 2. [ ]?[^\w\s]
    if is_symbol(c) {
        return i + 1;
    }
    if c == ' ' && next.is_some_and(is_symbol) {
        return i + 2;
    }
    // c is whitespace from here on.
    let run = run_end(chars, i, is_space);
    // 3. \s*[^\S ] : the longest whitespace prefix that ends in whitespace other than U+0020.
    if let Some(last) = (i..run).rev().find(|&j| chars[j].1 != ' ') {
        return last + 1;
    }
    // 4. \s+(?!\S) : the run, backed off one place when a non-space follows it.
    if run == n {
        return run;
    }
    if run - i >= 2 {
        return run - 1;
    }
    // 5. \s+
    run
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str, rule: PreTokenizer) -> Vec<String> {
        pre_tokenize(text, rule).into_iter().map(String::from).collect()
    }

    // Expected values produced by Python 3.13 `re.findall` with the patterns in chakaso/training/subword.py.
    #[test]
    fn space_prefixed_matches_python_re() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            ("a  b", &["a", " ", " b"]),
            ("x \n  y", &["x", " \n", " ", " y"]),
            ("end.  ", &["end", ".", "  "]),
            ("  \t\tz", &["  \t\t", "z"]),
            ("snake_case + 2", &["snake_case", " +", " 2"]),
            ("café, naïve", &["café", ",", " naïve"]),
            (" ", &[" "]),
            ("a \u{1f}b", &["a", " \u{1f}", "b"]),
        ];
        for (text, want) in cases {
            assert_eq!(
                pieces(text, PreTokenizer::SpacePrefixed),
                want.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                "{text:?}"
            );
        }
    }

    #[test]
    fn word_run_matches_python_re() {
        assert_eq!(pieces("Hello,  world_1!", PreTokenizer::WordRun), vec!["Hello", ",", "  ", "world_1", "!"]);
    }

    #[test]
    fn pieces_always_rejoin() {
        let text = "Ünïcödé — tabs\t\tand\r\nlines \u{3000}全角 end ";
        for rule in [PreTokenizer::WordRun, PreTokenizer::SpacePrefixed] {
            assert_eq!(pre_tokenize(text, rule).concat(), text);
        }
    }
}
