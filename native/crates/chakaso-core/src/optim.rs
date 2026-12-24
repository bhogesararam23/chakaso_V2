//! AdamW and the learning-rate schedule of `chakaso.training.nn_training`.
//!
//! The betas and epsilon are the ones v1 names (`ADAM_BETAS = (0.9, 0.999)`, `ADAM_EPSILON = 1e-8`, K-030)
//! and the update is torch's single-tensor AdamW, computed by `ck_adamw`. Each tensor is updated on its own
//! thread; the update of one scalar never depends on another, so the result is thread-count independent.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::config::DecoderConfig;
use crate::weights::Weights;

pub const ADAM_BETAS: (f32, f32) = (0.9, 0.999);
pub const ADAM_EPSILON: f32 = 1e-8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Schedule {
    Constant,
    Cosine,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OptimConfig {
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub warmup_steps: u64,
    pub max_steps: u64,
    pub schedule: Schedule,
    /// Fraction of the peak a cosine schedule ends at.
    pub decay_to: f32,
    /// Maximum global gradient norm; 0 disables clipping.
    pub gradient_clip_norm: f32,
    /// Withhold decay from every one-dimensional tensor (norm weights, biases) — v1's opt-in flag.
    pub weight_decay_excludes_vectors: bool,
}

impl OptimConfig {
    /// `_learning_rate(config, step)`: linear warmup, then constant or cosine to `decay_to` at max_steps.
    pub fn learning_rate_at(&self, step: u64) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.learning_rate * (step as f32 / self.warmup_steps as f32);
        }
        if self.schedule == Schedule::Constant {
            return self.learning_rate;
        }
        let span = (self.max_steps.saturating_sub(self.warmup_steps)).max(1) as f64;
        let progress = ((step as f64 - self.warmup_steps as f64) / span).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        let floor = self.decay_to as f64;
        (self.learning_rate as f64 * (floor + (1.0 - floor) * cosine)) as f32
    }
}

pub struct AdamW {
    pub config: OptimConfig,
    pub m: Weights,
    pub v: Weights,
    /// Optimizer steps taken (torch's per-parameter `step`).
    pub step: u64,
    decay_mask: Vec<bool>,
}

impl AdamW {
    pub fn new(model: &DecoderConfig, config: OptimConfig) -> Self {
        let mut m = Weights::zeros(model);
        m.fill(0.0);
        let v = Weights::zeros(model);
        let decay_mask = Weights::specs(model)
            .iter()
            .map(|s| !(config.weight_decay_excludes_vectors && s.shape.len() == 1))
            .collect();
        Self { config, m, v, step: 0, decay_mask }
    }

    /// The global L2 norm of `grads`, before clipping.
    pub fn grad_norm(grads: &Weights) -> f64 {
        grads.sum_squares().sqrt()
    }

    /// Clip (as `clip_grad_norm_`), then apply one AdamW update at `lr`. Returns the pre-clip norm.
    pub fn step(&mut self, params: &mut Weights, grads: &mut Weights, lr: f32) -> f64 {
        let norm = Self::grad_norm(grads);
        let clip = self.config.gradient_clip_norm;
        if clip > 0.0 {
            // torch: clip_coef = max_norm / (total_norm + 1e-6), applied only when < 1.
            let coef = clip as f64 / (norm + 1e-6);
            if coef < 1.0 {
                for g in grads.tensors_mut() {
                    g.par_iter_mut().for_each(|x| *x = (*x as f64 * coef) as f32);
                }
            }
        }
        self.step += 1;
        let step = self.step;
        let (b1, b2) = ADAM_BETAS;
        let wd = self.config.weight_decay;
        let mask = &self.decay_mask;
        params
            .tensors_mut()
            .into_par_iter()
            .zip(grads.tensors().into_par_iter())
            .zip(self.m.tensors_mut().into_par_iter())
            .zip(self.v.tensors_mut().into_par_iter())
            .enumerate()
            .for_each(|(i, (((p, g), m), v))| {
                let decay = if mask[i] { wd } else { 0.0 };
                chakaso_kernels::adamw(p, g, m, v, lr, b1, b2, ADAM_EPSILON, decay, step);
            });
        norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_matches_v1_formula() {
        let c = OptimConfig {
            learning_rate: 6e-4,
            weight_decay: 0.01,
            warmup_steps: 200,
            max_steps: 2400,
            schedule: Schedule::Cosine,
            decay_to: 0.1,
            gradient_clip_norm: 1.0,
            weight_decay_excludes_vectors: false,
        };
        assert_eq!(c.learning_rate_at(0), 0.0);
        assert!((c.learning_rate_at(100) - 3e-4).abs() < 1e-9);
        assert!((c.learning_rate_at(200) - 6e-4).abs() < 1e-9);
        assert!((c.learning_rate_at(2400) - 6e-5).abs() < 1e-9);
    }
}
