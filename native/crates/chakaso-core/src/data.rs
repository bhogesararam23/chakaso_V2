//! Documents, the held-out split, and packing into next-token examples.
//!
//! Packing is `chakaso.training.packing.pack_units`: every document is encoded, followed by the document
//! separator, into one stream; the stream is cut into non-overlapping blocks of `context + 1`, each giving
//! `context` inputs and the `context` targets one place later; the tail that does not fill a block is
//! dropped. Segment identifiers (the document index of each input position) are kept so a run can mask
//! attention at document boundaries (ADR-0040). Encoding runs on every core.
//!
//! The corpus pipeline v1 carries around this — pinned manifests, licence records, snapshot recovery from
//! history, drift refusal — stays in Python (`chakaso.training.manifest`, `snapshot`): it is provenance,
//! not computation. A v2 run reads a directory or a JSONL file that the Python layer prepared.

use std::path::{Path, PathBuf};

use chakaso_tokenizer::{Vocabulary, DOCUMENT_END};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, Result};
use crate::rng::SplitMix64;

#[derive(Clone, Debug)]
pub struct Document {
    pub name: String,
    pub text: String,
}

fn collect_files(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || name == "target" || name == "data" {
            continue;
        }
        if path.is_dir() {
            collect_files(&path, exts, out)?;
        } else if path.extension().and_then(|e| e.to_str()).is_some_and(|e| exts.contains(&e)) {
            out.push(path);
        }
    }
    Ok(())
}

/// Read every file with one of `exts` under `root` (sorted by path), or every `{"text": ...}` line of a
/// `.jsonl` file. Each file or line is one document.
pub fn load_documents(root: &Path, exts: &[&str]) -> Result<Vec<Document>> {
    if root.is_file() && root.extension().and_then(|e| e.to_str()) == Some("jsonl") {
        let raw = std::fs::read_to_string(root)?;
        let mut docs = Vec::new();
        for (i, line) in raw.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let v: serde_json::Value =
                serde_json::from_str(line).map_err(|e| CoreError::Data(format!("line {}: {e}", i + 1)))?;
            let text = v
                .get("text")
                .and_then(|t| t.as_str())
                .ok_or_else(|| CoreError::Data(format!("line {} has no \"text\"", i + 1)))?;
            let name =
                v.get("id").and_then(|t| t.as_str()).map(String::from).unwrap_or_else(|| format!("line-{}", i + 1));
            docs.push(Document { name, text: text.to_string() });
        }
        return Ok(docs);
    }
    let mut files = Vec::new();
    collect_files(root, exts, &mut files)?;
    files.sort();
    let mut docs = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(&f)?;
        if text.trim().is_empty() {
            continue;
        }
        let name = f.strip_prefix(root).unwrap_or(&f).to_string_lossy().replace('\\', "/");
        docs.push(Document { name, text });
    }
    if docs.is_empty() {
        return Err(CoreError::Data(format!("no documents with extensions {exts:?} under {}", root.display())));
    }
    Ok(docs)
}

/// Deterministic held-out split by a digest of each document's name (whole documents, never halves).
pub fn split(docs: Vec<Document>, validation_fraction: f64, seed: u64) -> (Vec<Document>, Vec<Document>) {
    let (mut train, mut val) = (Vec::new(), Vec::new());
    for d in docs {
        let digest = Sha256::digest(format!("{seed}\u{1f}{}", d.name).as_bytes());
        let u = u64::from_le_bytes(digest[..8].try_into().expect("8 bytes")) as f64 / u64::MAX as f64;
        if u < validation_fraction {
            val.push(d)
        } else {
            train.push(d)
        }
    }
    if val.is_empty() && train.len() > 1 {
        val.push(train.pop().expect("non-empty"));
    }
    (train, val)
}

/// Packed next-token examples, row-major `[examples][context]`.
pub struct Packed {
    pub context: usize,
    pub inputs: Vec<u32>,
    pub targets: Vec<i64>,
    pub segments: Vec<i32>,
    pub examples: usize,
    pub tokens: usize,
    pub characters: usize,
    pub dropped_tail: usize,
}

impl Packed {
    /// Characters per token of the packed text: what turns nats per token into bits per character.
    pub fn characters_per_token(&self) -> f64 {
        self.characters as f64 / self.tokens.max(1) as f64
    }
}

pub fn pack(docs: &[Document], vocab: &Vocabulary, context: usize, max_tokens: Option<usize>) -> Result<Packed> {
    let texts: Vec<&str> = docs.iter().map(|d| d.text.as_str()).collect();
    let encoded = vocab.encode_batch(&texts);
    let mut stream: Vec<u32> = Vec::new();
    let mut segs: Vec<i32> = Vec::new();
    let mut characters = 0usize;
    for (i, ids) in encoded.iter().enumerate() {
        if max_tokens.is_some_and(|m| stream.len() >= m) {
            break;
        }
        stream.extend_from_slice(ids);
        stream.push(DOCUMENT_END);
        segs.extend(std::iter::repeat(i as i32).take(ids.len() + 1));
        characters += docs[i].text.chars().count();
    }
    let width = context + 1;
    let blocks = stream.len() / width;
    if blocks == 0 {
        return Err(CoreError::Data(format!("{} token(s) fill zero blocks of width {width}", stream.len())));
    }
    let mut inputs = Vec::with_capacity(blocks * context);
    let mut targets = Vec::with_capacity(blocks * context);
    let mut segments = Vec::with_capacity(blocks * context);
    for b in 0..blocks {
        let s = &stream[b * width..(b + 1) * width];
        inputs.extend_from_slice(&s[..context]);
        targets.extend(s[1..].iter().map(|&t| t as i64));
        segments.extend_from_slice(&segs[b * width..b * width + context]);
    }
    Ok(Packed {
        context,
        inputs,
        targets,
        segments,
        examples: blocks,
        tokens: stream.len(),
        characters,
        dropped_tail: stream.len() - blocks * width,
    })
}

/// Visits every example once per epoch in a seeded order; batches never straddle epochs.
pub struct Batcher {
    examples: usize,
    batch: usize,
    seed: u64,
    epoch: u64,
    order: Vec<usize>,
    cursor: usize,
}

impl Batcher {
    pub fn new(examples: usize, batch: usize, seed: u64) -> Self {
        let mut b = Self { examples, batch: batch.min(examples).max(1), seed, epoch: 0, order: Vec::new(), cursor: 0 };
        b.reshuffle();
        b
    }

    fn reshuffle(&mut self) {
        self.order = (0..self.examples).collect();
        SplitMix64::new(self.seed ^ (self.epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15))).shuffle(&mut self.order);
        self.cursor = 0;
    }

    /// The example indices of the next batch.
    pub fn next_batch(&mut self) -> Vec<usize> {
        if self.cursor + self.batch > self.examples {
            self.epoch += 1;
            self.reshuffle();
        }
        let out = self.order[self.cursor..self.cursor + self.batch].to_vec();
        self.cursor += self.batch;
        out
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// Gather examples into contiguous batch buffers.
pub fn gather(p: &Packed, idx: &[usize]) -> (Vec<u32>, Vec<i64>, Vec<i32>) {
    let c = p.context;
    let mut i = Vec::with_capacity(idx.len() * c);
    let mut t = Vec::with_capacity(idx.len() * c);
    let mut s = Vec::with_capacity(idx.len() * c);
    for &e in idx {
        i.extend_from_slice(&p.inputs[e * c..(e + 1) * c]);
        t.extend_from_slice(&p.targets[e * c..(e + 1) * c]);
        s.extend_from_slice(&p.segments[e * c..(e + 1) * c]);
    }
    (i, t, s)
}
