//! The Chakaso byte-pair vocabulary, in Rust.
//!
//! This crate reads and writes the same artifact as `chakaso.training.subword.SubwordVocabulary`
//! (`chakaso-subword-vocabulary/1`): the same checksum, the same fingerprint, the same identifiers for the
//! same text. What changes is the cost. Training counts pieces on every core and keeps the Python
//! algorithm's pair index; encoding caches each distinct piece once and encodes documents in parallel.
//!
//! The two pre-tokenizers are written as hand-coded scanners instead of a regular-expression engine,
//! because the space-prefixed rule needs a look-ahead (`\s+(?!\S)`) that Rust's `regex` crate does not
//! support, and because a scanner allocates nothing per piece. Each scanner is the regular expression's
//! leftmost-alternative, greedy-with-backtracking semantics written out by hand; `tests` checks them
//! against Python's `re` output that is committed as fixtures, and `scripts/native_parity.py` checks them
//! on a whole corpus.

mod pretokenize;
mod train;
mod vocab;

pub use pretokenize::{pre_tokenize, PreTokenizer};
pub use train::train;
pub use vocab::{IncrementalDecoder, TokenizerError, Vocabulary};

/// Every atomic symbol is one UTF-8 byte.
pub const BYTE_BASE: u32 = 256;
/// The document separator, allocated before any merge.
pub const DOCUMENT_END: u32 = 256;
/// The first identifier a learned merge may claim.
pub const FIRST_MERGED_ID: u32 = 257;
