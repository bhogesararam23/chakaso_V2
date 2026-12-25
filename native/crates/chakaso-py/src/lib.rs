//! `chakaso_native`: the Rust tokenizer and model, callable from Python.
//!
//! Python remains the library and research layer (src/chakaso); this module is how it reaches the native
//! core without a subprocess. Every call that computes releases the GIL, so Python threads (a server, a
//! notebook's UI) keep running while the cores are busy.
//!
//! Build: `maturin develop --release -m native/crates/chakaso-py/Cargo.toml` (docs/v2/BUILDING.md).

use std::path::PathBuf;

use chakaso_core::checkpoint::{load_model, ModelDirectory};
use chakaso_core::kvcache::KvDtype;
use chakaso_core::sample::GenerationParams;
use chakaso_tokenizer::{PreTokenizer, Vocabulary};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// A byte-pair vocabulary in the `chakaso-subword-vocabulary/1` format.
#[pyclass(module = "chakaso_native", frozen)]
struct Tokenizer {
    inner: Vocabulary,
}

#[pymethods]
impl Tokenizer {
    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        Ok(Self { inner: Vocabulary::load(path).map_err(err)? })
    }

    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        Ok(Self { inner: Vocabulary::from_json(text).map_err(err)? })
    }

    /// Fit merges on `texts` (the same rule and tie-break as `train_subword_vocabulary`).
    #[staticmethod]
    #[pyo3(signature = (texts, target_size, min_frequency = 2, pre_tokenizer = PreTokenizer::SPACE_PREFIXED))]
    fn train(
        py: Python<'_>,
        texts: Vec<String>,
        target_size: usize,
        min_frequency: u32,
        pre_tokenizer: &str,
    ) -> PyResult<Self> {
        let rule = PreTokenizer::from_name(pre_tokenizer)
            .ok_or_else(|| PyValueError::new_err(format!("unknown pre_tokenizer {pre_tokenizer:?}")))?;
        let inner =
            py.allow_threads(|| chakaso_tokenizer::train(&texts, target_size, min_frequency, rule)).map_err(err)?;
        Ok(Self { inner })
    }

    fn encode(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.allow_threads(|| self.inner.encode(text))
    }

    /// Encode many documents on every core.
    fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
        py.allow_threads(|| self.inner.encode_batch(&texts))
    }

    fn decode(&self, ids: Vec<u32>) -> PyResult<String> {
        self.inner.decode(&ids).map_err(err)
    }

    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    #[getter]
    fn size(&self) -> usize {
        self.inner.size()
    }

    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint()
    }

    #[getter]
    fn pre_tokenizer(&self) -> &'static str {
        self.inner.pre_tokenizer().name()
    }
}

/// A trained v2 model directory (model.safetensors + vocabulary.json).
#[pyclass(module = "chakaso_native", frozen)]
struct Model {
    dir: ModelDirectory,
}

#[pymethods]
impl Model {
    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        Ok(Self { dir: load_model(&path).map_err(err)? })
    }

    /// Continue `prompt`; returns the generation record as a JSON string (text, token_ids, finish_reason, ...).
    #[pyo3(signature = (prompt, max_new_tokens = 64, temperature = 0.0, top_k = None, top_p = None, repeat_penalty = 1.0, seed = 0, kv_dtype = "f32", stop_sequences = Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        py: Python<'_>,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f64,
        top_k: Option<usize>,
        top_p: Option<f64>,
        repeat_penalty: f64,
        seed: u64,
        kv_dtype: &str,
        stop_sequences: Vec<String>,
    ) -> PyResult<String> {
        let params = GenerationParams {
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            stop_token_ids: vec![],
            stop_sequences,
        };
        let kv = KvDtype::parse(kv_dtype).map_err(err)?;
        let g = py
            .allow_threads(|| self.dir.model.generate(&self.dir.vocabulary, prompt, &params, kv, &mut |_| true))
            .map_err(err)?;
        serde_json::to_string(&g).map_err(err)
    }

    /// (sum of nats, scored positions) of next-token prediction over `text`.
    fn score(&self, py: Python<'_>, text: &str) -> PyResult<(f64, usize)> {
        let ids = self.dir.vocabulary.encode(text);
        py.allow_threads(|| self.dir.model.score_ids(&ids)).map_err(err)
    }

    fn describe(&self) -> String {
        let c = &self.dir.model.config;
        serde_json::json!({
            "config": c,
            "parameter_count": c.parameter_count(),
            "kv_bytes_per_token_f32": c.kv_bytes_per_token(4.0),
            "tokenizer_fingerprint": self.dir.vocabulary.fingerprint(),
            "metadata": self.dir.metadata,
            "kernels": chakaso_kernels::build_info(),
        })
        .to_string()
    }

    #[getter]
    fn tokenizer(&self) -> Tokenizer {
        Tokenizer { inner: self.dir.vocabulary.clone() }
    }
}

#[pyfunction]
fn build_info() -> String {
    chakaso_kernels::build_info()
}

/// This machine as the kernels see it (JSON): CPU extensions, cores, memory, the selected GEMM build.
#[pyfunction]
fn host_info() -> String {
    serde_json::to_string(&chakaso_core::hardware::detect_host()).unwrap_or_default()
}

/// The committed device catalog (JSON), configs/hardware/devices.json.
#[pyfunction]
fn device_catalog() -> &'static str {
    chakaso_core::hardware::BUILTIN_CATALOG
}

/// Set the matrix-multiply precision for this process: "fp32" or "bf16" (AMX only). Returns False, changing
/// nothing, when it cannot run here.
#[pyfunction]
fn set_gemm_precision(name: &str) -> bool {
    chakaso_kernels::set_gemm_precision(name)
}

/// The precision matrix multiplies use: "fp32" or "bf16-amx".
#[pyfunction]
fn gemm_precision() -> String {
    chakaso_kernels::gemm_precision()
}

#[pymodule]
fn chakaso_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tokenizer>()?;
    m.add_class::<Model>()?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(host_info, m)?)?;
    m.add_function(wrap_pyfunction!(set_gemm_precision, m)?)?;
    m.add_function(wrap_pyfunction!(gemm_precision, m)?)?;
    m.add_function(wrap_pyfunction!(device_catalog, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
