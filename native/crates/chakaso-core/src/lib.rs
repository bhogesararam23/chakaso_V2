//! Chakaso v2 core: the decoder, its training and its inference, in Rust over C++ kernels.
//!
//! Module map (docs/v2/PORTING.md has the v1 → v2 table):
//! * [`config`] — `DecoderConfig`, extended with grouped key/value heads.
//! * [`weights`] — tensors under their PyTorch state-dict names.
//! * [`model`] — training forward/backward.
//! * [`kvcache`] / [`infer`] — paged key/value cache and cached decoding.
//! * [`sample`] — `TokenSelector` semantics, CPython's RNG.
//! * [`optim`] — AdamW and the learning-rate schedules.
//! * [`checkpoint`] — safetensors model directories.
//! * [`hardware`] — host detection, the device catalog and the roofline planner.
//! * [`data`] / [`train`] — corpus packing and the training loop.

pub mod checkpoint;
pub mod config;
pub mod data;
pub mod error;
pub mod hardware;
pub mod infer;
pub mod kvcache;
pub mod model;
pub mod optim;
pub mod par;
pub mod rng;
pub mod sample;
pub mod train;
pub mod weights;

pub use config::DecoderConfig;
pub use error::{CoreError, Result};
pub use model::{Batch, Decoder};
pub use weights::Weights;
