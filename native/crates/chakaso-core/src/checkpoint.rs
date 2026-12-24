//! Model directories in the safetensors format (ADR-0055).
//!
//! A v2 model is a directory:
//! * `model.safetensors` — every tensor under its PyTorch state-dict name, float32 little-endian, with
//!   `__metadata__` carrying `format`, `config` (the decoder configuration as JSON), the tokenizer and
//!   corpus fingerprints, the training step, and `weights_sha256` over the tensor bytes.
//! * `vocabulary.json` — the tokenizer, in the v1 artifact format, checked against the fingerprint.
//! * `optimizer.safetensors` (optional) — AdamW moments as `m.<name>` / `v.<name>`, for resuming.
//!
//! safetensors is chosen over v1's `torch.save` because it is a flat header + bytes that a C, Rust or
//! hardware toolchain can read without Python, it cannot execute code on load, and `safetensors.torch`
//! reads it straight into the v1 model (`scripts/native_parity.py`).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use chakaso_tokenizer::Vocabulary;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::config::DecoderConfig;
use crate::error::{CoreError, Result};
use crate::model::Decoder;
use crate::optim::AdamW;
use crate::weights::Weights;

pub const FORMAT: &str = "chakaso-v2/decoder-safetensors/1";

/// Write named float32 tensors with string metadata. Atomic: a staged file is renamed into place.
pub fn write_safetensors(
    path: &Path,
    tensors: &[(String, Vec<usize>, &[f32])],
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    let mut header = Map::new();
    header.insert("__metadata__".into(), json!(metadata));
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(CoreError::Checkpoint(format!("{name}: shape {shape:?} does not hold {} values", data.len())));
        }
        let bytes = data.len() * 4;
        header.insert(name.clone(), json!({"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + bytes]}));
        offset += bytes;
    }
    let mut head = serde_json::to_vec(&Value::Object(header)).expect("serializable");
    while head.len() % 8 != 0 {
        head.push(b' ');
    }
    let staged = path.with_extension("safetensors.partial");
    {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&staged)?);
        f.write_all(&(head.len() as u64).to_le_bytes())?;
        f.write_all(&head)?;
        for (_, _, data) in tensors {
            let mut buf = Vec::with_capacity(data.len() * 4);
            for v in data.iter() {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&buf)?;
        }
        f.flush()?;
    }
    std::fs::rename(staged, path)?;
    Ok(())
}

pub struct SafeTensors {
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

pub fn read_safetensors(path: &Path) -> Result<SafeTensors> {
    let raw = std::fs::read(path)?;
    if raw.len() < 8 {
        return Err(CoreError::Checkpoint(format!("{} is too short to be safetensors", path.display())));
    }
    let n = u64::from_le_bytes(raw[..8].try_into().expect("8 bytes")) as usize;
    if 8 + n > raw.len() {
        return Err(CoreError::Checkpoint("header length exceeds the file".into()));
    }
    let header: Value = serde_json::from_slice(&raw[8..8 + n])
        .map_err(|e| CoreError::Checkpoint(format!("header is not JSON: {e}")))?;
    let body = &raw[8 + n..];
    let mut out = SafeTensors { metadata: BTreeMap::new(), tensors: BTreeMap::new() };
    for (name, entry) in header.as_object().ok_or_else(|| CoreError::Checkpoint("header is not an object".into()))? {
        if name == "__metadata__" {
            if let Some(m) = entry.as_object() {
                for (k, v) in m {
                    out.metadata.insert(k.clone(), v.as_str().unwrap_or_default().to_string());
                }
            }
            continue;
        }
        if entry.get("dtype").and_then(Value::as_str) != Some("F32") {
            return Err(CoreError::Checkpoint(format!("{name}: only F32 tensors are supported")));
        }
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
            .unwrap_or_default();
        let offs: Vec<usize> = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
            .unwrap_or_default();
        if offs.len() != 2
            || offs[1] > body.len()
            || offs[0] > offs[1]
            || (offs[1] - offs[0]) != shape.iter().product::<usize>() * 4
        {
            return Err(CoreError::Checkpoint(format!("{name}: offsets disagree with its shape")));
        }
        let data = body[offs[0]..offs[1]]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
            .collect();
        out.tensors.insert(name.clone(), (shape, data));
    }
    Ok(out)
}

fn weights_digest(w: &Weights) -> String {
    let mut h = Sha256::new();
    for t in w.tensors() {
        for v in t.iter() {
            h.update(v.to_le_bytes());
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub struct ModelDirectory {
    pub model: Decoder,
    pub vocabulary: Vocabulary,
    pub metadata: BTreeMap<String, String>,
}

/// Save `model` and its vocabulary into `dir` (created if absent). Extra metadata is merged in.
pub fn save_model(
    dir: &Path,
    model: &Decoder,
    vocab: &Vocabulary,
    step: u64,
    extra: &BTreeMap<String, String>,
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let specs = Weights::specs(&model.config);
    let tensors: Vec<(String, Vec<usize>, &[f32])> = specs
        .iter()
        .zip(model.weights.tensors())
        .map(|(s, t)| (s.name.clone(), s.shape.clone(), t.as_slice()))
        .collect();
    let mut meta = extra.clone();
    meta.insert("format".into(), FORMAT.into());
    meta.insert("config".into(), model.config.to_json());
    meta.insert("tokenizer_fingerprint".into(), vocab.fingerprint());
    meta.insert("step".into(), step.to_string());
    meta.insert("parameter_count".into(), model.config.parameter_count().to_string());
    meta.insert("weights_sha256".into(), weights_digest(&model.weights));
    write_safetensors(&dir.join("model.safetensors"), &tensors, &meta)?;
    vocab.save(dir.join("vocabulary.json"), true)?;
    Ok(())
}

pub fn save_optimizer(dir: &Path, model: &DecoderConfig, opt: &AdamW) -> Result<()> {
    let specs = Weights::specs(model);
    let mut tensors: Vec<(String, Vec<usize>, &[f32])> = Vec::new();
    for (s, t) in specs.iter().zip(opt.m.tensors()) {
        tensors.push((format!("m.{}", s.name), s.shape.clone(), t.as_slice()));
    }
    for (s, t) in specs.iter().zip(opt.v.tensors()) {
        tensors.push((format!("v.{}", s.name), s.shape.clone(), t.as_slice()));
    }
    let mut meta = BTreeMap::new();
    meta.insert("step".into(), opt.step.to_string());
    meta.insert("optimizer".into(), serde_json::to_string(&opt.config).expect("serializable"));
    write_safetensors(&dir.join("optimizer.safetensors"), &tensors, &meta)
}

pub fn load_optimizer(dir: &Path, model: &DecoderConfig, opt: &mut AdamW) -> Result<()> {
    let st = read_safetensors(&dir.join("optimizer.safetensors"))?;
    let specs = Weights::specs(model);
    for (prefix, target) in [("m", &mut opt.m), ("v", &mut opt.v)] {
        for (s, t) in specs.iter().zip(target.tensors_mut()) {
            let (_, data) = st
                .tensors
                .get(&format!("{prefix}.{}", s.name))
                .ok_or_else(|| CoreError::Checkpoint(format!("optimizer state lacks {prefix}.{}", s.name)))?;
            t.copy_from_slice(data);
        }
    }
    opt.step = st.metadata.get("step").and_then(|s| s.parse().ok()).unwrap_or(0);
    Ok(())
}

/// Load a model directory, verifying shapes, the weights digest and the tokenizer fingerprint.
pub fn load_model(dir: &Path) -> Result<ModelDirectory> {
    let st = read_safetensors(&dir.join("model.safetensors"))?;
    let format = st.metadata.get("format").cloned().unwrap_or_default();
    if format != FORMAT {
        return Err(CoreError::Checkpoint(format!("unknown format {format:?}; this code reads {FORMAT}")));
    }
    let config = DecoderConfig::from_json(
        st.metadata.get("config").ok_or_else(|| CoreError::Checkpoint("metadata has no config".into()))?,
    )?;
    let mut weights = Weights::zeros(&config);
    for (spec, t) in Weights::specs(&config).iter().zip(weights.tensors_mut()) {
        let (shape, data) =
            st.tensors.get(&spec.name).ok_or_else(|| CoreError::Checkpoint(format!("missing tensor {}", spec.name)))?;
        if *shape != spec.shape {
            return Err(CoreError::Checkpoint(format!(
                "{}: stored shape {shape:?}, configuration needs {:?}",
                spec.name, spec.shape
            )));
        }
        t.copy_from_slice(data);
    }
    let expected_names = Weights::specs(&config).len();
    if st.tensors.len() != expected_names {
        return Err(CoreError::Checkpoint(format!(
            "{} tensors stored, the configuration defines {expected_names}",
            st.tensors.len()
        )));
    }
    if let Some(want) = st.metadata.get("weights_sha256") {
        if *want != weights_digest(&weights) {
            return Err(CoreError::Checkpoint(
                "weights_sha256 does not match the tensor bytes — the file was altered".into(),
            ));
        }
    }
    let vocabulary = Vocabulary::load(dir.join("vocabulary.json"))?;
    if let Some(fp) = st.metadata.get("tokenizer_fingerprint") {
        if *fp != vocabulary.fingerprint() {
            return Err(CoreError::Checkpoint(format!(
                "the model was trained with tokenizer {fp}, the directory holds {}",
                vocabulary.fingerprint()
            )));
        }
    }
    if vocabulary.size() > config.vocab_size {
        return Err(CoreError::Checkpoint("the vocabulary is larger than the embedding table".into()));
    }
    Ok(ModelDirectory { model: Decoder::from_weights(config, weights)?, vocabulary, metadata: st.metadata })
}
