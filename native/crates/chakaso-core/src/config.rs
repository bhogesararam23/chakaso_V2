//! `DecoderConfig`, ported from `chakaso.training.decoder`, with one addition: `num_kv_heads`.
//!
//! `num_kv_heads` is grouped-query attention: `num_heads / num_kv_heads` query heads share one key/value
//! head. It defaults to `num_heads` (ordinary multi-head attention), which is what every v1 checkpoint is,
//! so a v1 configuration loads here with an identical parameter count and identical numerics. Setting it
//! lower divides the key/value cache — the dominant inference memory — by the group size
//! (ADR-0056, docs/v2/kv-cache.md).

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub context_length: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub feedforward_dim: usize,
    #[serde(default)]
    pub dropout: f64,
    #[serde(default = "default_true")]
    pub tie_embeddings: bool,
    #[serde(default = "default_std")]
    pub initialization_std: f64,
    #[serde(default = "default_theta")]
    pub rope_theta: f64,
    /// v2: key/value heads. Absent in a v1 configuration, which means `num_heads`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_kv_heads: Option<usize>,
}

fn default_true() -> bool {
    true
}
fn default_std() -> f64 {
    0.02
}
fn default_theta() -> f64 {
    10_000.0
}

/// Scalars that v1 stores as Python floats are f64 here, so a configuration round-trips through JSON
/// unchanged (an f32 0.02 serializes as 0.019999999552965164).
///
/// `RMSNorm`'s floor (decoder._NORMALIZATION_EPSILON).
pub const NORM_EPS: f32 = 1e-6;
/// Target value meaning "padding" (decoder.IGNORE_INDEX).
pub const IGNORE_INDEX: i64 = -100;

impl DecoderConfig {
    /// The E2608 / E2636 reference architecture: 4 layers, d=256, 8 heads, ff=640, context 256, vocab 4096.
    pub fn reference() -> Self {
        Self {
            vocab_size: 4096,
            context_length: 256,
            d_model: 256,
            num_layers: 4,
            num_heads: 8,
            feedforward_dim: 640,
            dropout: 0.0,
            tie_embeddings: true,
            initialization_std: 0.02,
            rope_theta: 10_000.0,
            num_kv_heads: None,
        }
    }

    pub fn kv_heads(&self) -> usize {
        self.num_kv_heads.unwrap_or(self.num_heads)
    }
    pub fn head_dim(&self) -> usize {
        self.d_model / self.num_heads
    }
    pub fn kv_dim(&self) -> usize {
        self.kv_heads() * self.head_dim()
    }
    pub fn group_size(&self) -> usize {
        self.num_heads / self.kv_heads()
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(CoreError::Config(m));
        for (name, v) in [
            ("vocab_size", self.vocab_size),
            ("context_length", self.context_length),
            ("d_model", self.d_model),
            ("num_layers", self.num_layers),
            ("num_heads", self.num_heads),
        ] {
            if v < 1 {
                return bad(format!("{name} must be >= 1"));
            }
        }
        if self.feedforward_dim < self.d_model {
            return bad(format!(
                "feedforward_dim ({}) must be at least d_model ({})",
                self.feedforward_dim, self.d_model
            ));
        }
        if self.d_model % self.num_heads != 0 {
            return bad(format!("d_model ({}) must divide evenly by num_heads ({})", self.d_model, self.num_heads));
        }
        if self.head_dim() % 2 != 0 {
            return bad(format!("head width ({}) must be even for rotary pairs", self.head_dim()));
        }
        if self.head_dim() > chakaso_kernels::MAX_HEAD_DIM {
            return bad(format!(
                "head width ({}) exceeds the kernels' {}",
                self.head_dim(),
                chakaso_kernels::MAX_HEAD_DIM
            ));
        }
        let kv = self.kv_heads();
        if kv < 1 || self.num_heads % kv != 0 {
            return bad(format!("num_heads ({}) must be a multiple of num_kv_heads ({kv})", self.num_heads));
        }
        if self.dropout != 0.0 {
            return bad("dropout is not implemented in v2; every measured v1 run used 0".into());
        }
        if self.initialization_std <= 0.0 || self.rope_theta <= 1.0 {
            return bad("initialization_std must be positive and rope_theta must exceed 1".into());
        }
        Ok(())
    }

    /// Trainable scalars from the configuration alone (decoder.DecoderConfig.parameter_count, extended for
    /// grouped key/value projections).
    pub fn parameter_count(&self) -> usize {
        let d = self.d_model;
        let kvd = self.kv_dim();
        let ff = self.feedforward_dim;
        let per_layer = 2 * d * d + 2 * d * kvd + 2 * d * ff + ff + d + 2 * d;
        let head = if self.tie_embeddings { 0 } else { self.vocab_size * d };
        self.vocab_size * d + self.num_layers * per_layer + d + head
    }

    /// Bytes of key/value cache one token occupies across all layers, at `bytes_per_value`.
    pub fn kv_bytes_per_token(&self, bytes_per_value: f64) -> f64 {
        2.0 * self.num_layers as f64 * self.kv_dim() as f64 * bytes_per_value
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("serializable")
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let c: Self =
            serde_json::from_str(text).map_err(|e| CoreError::Config(format!("decoder configuration: {e}")))?;
        c.validate()?;
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_parameter_count_matches_v1() {
        // E2608's released decoder: 3,413,760 parameters (README, MODEL_CARD).
        let c = DecoderConfig::reference();
        c.validate().unwrap();
        assert_eq!(c.parameter_count(), 3_413_760);
    }

    #[test]
    fn grouped_kv_shrinks_cache_and_parameters() {
        let mut c = DecoderConfig::reference();
        c.num_kv_heads = Some(2);
        c.validate().unwrap();
        assert_eq!(c.kv_dim(), 64);
        assert!(c.parameter_count() < DecoderConfig::reference().parameter_count());
        assert_eq!(c.kv_bytes_per_token(4.0) * 4.0, DecoderConfig::reference().kv_bytes_per_token(4.0));
    }
}
