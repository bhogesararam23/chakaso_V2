//! The vocabulary artifact: merge table, encode/decode, checksum and fingerprint.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::pretokenize::{pre_tokenize, PreTokenizer};
use crate::{BYTE_BASE, DOCUMENT_END, FIRST_MERGED_ID};

const SCHEMA_VERSION: &str = "chakaso-subword-vocabulary/1";
const BASE: &str = "utf-8-bytes";
const PART_SEPARATOR: &str = "\u{1f}";

#[derive(Debug)]
pub enum TokenizerError {
    Corrupted(String),
    Incompatible(String),
    Io(std::io::Error),
    Invalid(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Corrupted(m) => write!(f, "corrupted vocabulary: {m}"),
            Self::Incompatible(m) => write!(f, "incompatible vocabulary: {m}"),
            Self::Io(e) => write!(f, "vocabulary I/O: {e}"),
            Self::Invalid(m) => write!(f, "invalid vocabulary: {m}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// A trained byte-pair vocabulary.
#[derive(Clone, Debug)]
pub struct Vocabulary {
    merges: Vec<(u32, u32)>,
    min_frequency: u32,
    pre_tokenizer: PreTokenizer,
    ranks: HashMap<(u32, u32), u32>,
    bytes: Vec<Vec<u8>>,
}

impl Vocabulary {
    pub fn new(
        merges: Vec<(u32, u32)>,
        min_frequency: u32,
        pre_tokenizer: PreTokenizer,
    ) -> Result<Self, TokenizerError> {
        if min_frequency < 1 {
            return Err(TokenizerError::Invalid(format!("min_frequency must be >= 1, got {min_frequency}")));
        }
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, &(l, r)) in merges.iter().enumerate() {
            let limit = FIRST_MERGED_ID + rank as u32;
            if l >= limit || r >= limit {
                return Err(TokenizerError::Invalid(format!(
                    "merge {rank} references a symbol this vocabulary does not define before that rank: ({l}, {r})"
                )));
            }
            if ranks.insert((l, r), rank as u32).is_some() {
                return Err(TokenizerError::Invalid(format!("merge pair ({l}, {r}) appears twice")));
            }
        }
        let mut bytes: Vec<Vec<u8>> = (0..BYTE_BASE).map(|b| vec![b as u8]).collect();
        bytes.push(Vec::new()); // the separator stands for no text
        for &(l, r) in &merges {
            let mut joined = bytes[l as usize].clone();
            joined.extend_from_slice(&bytes[r as usize]);
            bytes.push(joined);
        }
        Ok(Self { merges, min_frequency, pre_tokenizer, ranks, bytes })
    }

    pub fn size(&self) -> usize {
        FIRST_MERGED_ID as usize + self.merges.len()
    }
    pub fn merges(&self) -> &[(u32, u32)] {
        &self.merges
    }
    pub fn min_frequency(&self) -> u32 {
        self.min_frequency
    }
    pub fn pre_tokenizer(&self) -> PreTokenizer {
        self.pre_tokenizer
    }
    pub fn document_end_id(&self) -> u32 {
        DOCUMENT_END
    }

    /// `SubwordVocabulary.fingerprint`: the first 16 hex digits of the rule-sequence digest.
    pub fn fingerprint(&self) -> String {
        let merges: Vec<String> = self.merges.iter().map(|(l, r)| format!("{l}{PART_SEPARATOR}{r}")).collect();
        let payload = [
            SCHEMA_VERSION.to_string(),
            BASE.to_string(),
            self.pre_tokenizer.name().to_string(),
            self.size().to_string(),
            merges.join(PART_SEPARATOR),
        ]
        .join(PART_SEPARATOR);
        sha256_hex(payload.as_bytes())[..16].to_string()
    }

    fn content(&self) -> Value {
        json!({
            "schema_version": SCHEMA_VERSION,
            "base": BASE,
            "pre_tokenizer": self.pre_tokenizer.name(),
            "reserved": {"document_end": DOCUMENT_END},
            "vocab_size": self.size(),
            "min_frequency": self.min_frequency,
            "merges": self.merges.iter().map(|(l, r)| json!([l, r])).collect::<Vec<_>>(),
        })
    }

    /// Digest of the canonical record (sorted keys, compact separators), excluding the checksum field.
    pub fn checksum(&self) -> String {
        sha256_hex(serde_json::to_string(&self.content()).expect("serializable").as_bytes())
    }

    pub fn to_document(&self) -> Value {
        let mut doc = self.content();
        doc["checksum"] = Value::String(self.checksum());
        doc
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.to_document()).expect("serializable")
    }

    /// Rebuild and verify a record written by either implementation.
    pub fn from_document(doc: &Value) -> Result<Self, TokenizerError> {
        let obj = doc.as_object().ok_or_else(|| TokenizerError::Corrupted("record must be a JSON object".into()))?;
        let stored = obj
            .get("checksum")
            .and_then(Value::as_str)
            .ok_or_else(|| TokenizerError::Corrupted("no checksum field".into()))?;
        let mut content = obj.clone();
        content.remove("checksum");
        let computed =
            sha256_hex(serde_json::to_string(&Value::Object(content.clone())).expect("serializable").as_bytes());
        if computed != stored {
            return Err(TokenizerError::Corrupted("checksum does not match its content — the file was altered".into()));
        }
        for (field, want) in [("schema_version", SCHEMA_VERSION), ("base", BASE)] {
            if content.get(field).and_then(Value::as_str) != Some(want) {
                return Err(TokenizerError::Incompatible(format!(
                    "declares {field}={:?}, this code implements {want:?}",
                    content.get(field)
                )));
            }
        }
        let rule_name = content.get("pre_tokenizer").and_then(Value::as_str).unwrap_or("");
        let rule = PreTokenizer::from_name(rule_name)
            .ok_or_else(|| TokenizerError::Incompatible(format!("unknown pre_tokenizer {rule_name:?}")))?;
        if content.get("reserved").and_then(|r| r.get("document_end")).and_then(Value::as_u64)
            != Some(DOCUMENT_END as u64)
        {
            return Err(TokenizerError::Incompatible("unexpected reserved identifier layout".into()));
        }
        let merges = content
            .get("merges")
            .and_then(Value::as_array)
            .ok_or_else(|| TokenizerError::Incompatible("merges missing".into()))?
            .iter()
            .map(|p| {
                match p.as_array().map(|a| (a.first().and_then(Value::as_u64), a.get(1).and_then(Value::as_u64))) {
                    Some((Some(l), Some(r))) => Ok((l as u32, r as u32)),
                    _ => Err(TokenizerError::Incompatible(format!("malformed merge {p}"))),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let min_frequency = content.get("min_frequency").and_then(Value::as_u64).unwrap_or(2) as u32;
        let vocab = Self::new(merges, min_frequency, rule)?;
        let declared = content.get("vocab_size").and_then(Value::as_u64).unwrap_or(0) as usize;
        if declared != vocab.size() {
            return Err(TokenizerError::Incompatible(format!(
                "declares vocab_size {declared} but its merges imply {}",
                vocab.size()
            )));
        }
        Ok(vocab)
    }

    pub fn from_json(text: &str) -> Result<Self, TokenizerError> {
        let doc: Value =
            serde_json::from_str(text).map_err(|e| TokenizerError::Corrupted(format!("not valid JSON: {e}")))?;
        Self::from_document(&doc)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    /// Write atomically (temp file, then rename); refuses to replace an existing file unless asked.
    pub fn save(&self, path: impl AsRef<Path>, allow_overwrite: bool) -> Result<(), TokenizerError> {
        let path = path.as_ref();
        if path.exists() && !allow_overwrite {
            return Err(TokenizerError::Invalid(format!("{} already holds a vocabulary", path.display())));
        }
        let staged = path.with_extension("json.partial");
        std::fs::write(&staged, self.to_json())?;
        std::fs::rename(staged, path)?;
        Ok(())
    }

    pub fn symbol_bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize).map(Vec::as_slice)
    }

    /// Merge one piece's bytes by lowest rank first, every occurrence of the chosen pair at once.
    pub fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        let mut symbols: Vec<u32> = piece.iter().map(|&b| b as u32).collect();
        while symbols.len() > 1 {
            let mut best: Option<((u32, u32), u32)> = None;
            for w in symbols.windows(2) {
                if let Some(&rank) = self.ranks.get(&(w[0], w[1])) {
                    if best.map_or(true, |(_, r)| rank < r) {
                        best = Some(((w[0], w[1]), rank));
                    }
                }
            }
            let Some(((l, r), rank)) = best else { break };
            let merged = FIRST_MERGED_ID + rank;
            let mut next = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == l && symbols[i + 1] == r {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(symbols[i]);
                    i += 1;
                }
            }
            symbols = next;
        }
        out.extend_from_slice(&symbols);
    }

    /// Text to identifiers. Total: every input encodes.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        self.encode_cached(text, &mut cache)
    }

    fn encode_cached<'t>(&self, text: &'t str, cache: &mut HashMap<&'t str, Vec<u32>>) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3);
        for piece in pre_tokenize(text, self.pre_tokenizer) {
            if let Some(ids) = cache.get(piece) {
                out.extend_from_slice(ids);
                continue;
            }
            let mut ids = Vec::new();
            self.encode_piece(piece.as_bytes(), &mut ids);
            out.extend_from_slice(&ids);
            cache.insert(piece, ids);
        }
        out
    }

    /// Encode many documents on every core; order is preserved.
    pub fn encode_batch<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode(t.as_ref())).collect()
    }

    /// Identifiers to text, skipping the separator, replacing invalid UTF-8 as Python's `errors="replace"`.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut buf = Vec::new();
        for &id in ids {
            if id == DOCUMENT_END {
                continue;
            }
            let bytes = self.symbol_bytes(id).ok_or_else(|| {
                TokenizerError::Invalid(format!("identifier {id} is outside this vocabulary (size {})", self.size()))
            })?;
            buf.extend_from_slice(bytes);
        }
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    pub fn incremental_decoder(&self) -> IncrementalDecoder<'_> {
        IncrementalDecoder { vocab: self, pending: Vec::new() }
    }
}

/// Streams identifiers into text without splitting a multi-byte character.
pub struct IncrementalDecoder<'v> {
    vocab: &'v Vocabulary,
    pending: Vec<u8>,
}

impl IncrementalDecoder<'_> {
    /// Text newly completed by `id` (possibly empty mid-character).
    pub fn feed(&mut self, id: u32) -> Result<String, TokenizerError> {
        if id == DOCUMENT_END {
            return Ok(String::new());
        }
        let bytes = self
            .vocab
            .symbol_bytes(id)
            .ok_or_else(|| TokenizerError::Invalid(format!("identifier {id} is outside this vocabulary")))?;
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).expect("valid prefix"));
                    match e.error_len() {
                        Some(bad) => {
                            out.push('\u{fffd}');
                            self.pending.drain(..valid + bad);
                        }
                        None => {
                            self.pending.drain(..valid);
                            break;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
