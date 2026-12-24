//! `chakaso.models.decoding.TokenSelector`, ported.
//!
//! Order of operations is v1's and changes the answer, so it is restated: repetition penalty on the raw
//! logits (divide a positive logit, multiply a negative one, by penalty^count), temperature, `top_k`
//! truncation, `top_p` nucleus over the survivors, then a draw with CPython's `random.random()` from a
//! `random.Random(seed)` — or the argmax (lowest identifier on ties) at temperature 0.
//!
//! Temperature, top_p and the penalty are f64, as Python floats are: an f32 0.8 is 0.800000011920929 and would
//! move the weights. One documented difference: v1 sums weights with `math.fsum` (exact); this uses a compensated
//! (Neumaier) sum. They agree to the last bit except in contrived cancellation, which `exp` weights in
//! [0, 1] do not produce.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::rng::Mt19937;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerationParams {
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub repeat_penalty: f64,
    pub seed: u64,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default)]
    pub stop_sequences: Vec<String>,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repeat_penalty: 1.0,
            seed: 0,
            stop_token_ids: vec![],
            stop_sequences: vec![],
        }
    }
}

impl GenerationParams {
    pub fn validate(&self, vocab: usize) -> Result<()> {
        if !(0.0..=5.0).contains(&self.temperature) {
            return Err(CoreError::Config(format!("temperature must be in [0, 5], got {}", self.temperature)));
        }
        if let Some(k) = self.top_k {
            if k < 1 || k > vocab {
                return Err(CoreError::Config(format!("top_k must be in [1, {vocab}], got {k}")));
            }
        }
        if let Some(p) = self.top_p {
            if !(p > 0.0 && p <= 1.0) {
                return Err(CoreError::Config(format!("top_p must be in (0, 1], got {p}")));
            }
        }
        if self.repeat_penalty < 1.0 {
            return Err(CoreError::Config("repeat_penalty must be >= 1".into()));
        }
        Ok(())
    }
}

fn neumaier(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    for v in values {
        let t = sum + v;
        comp += if sum.abs() >= v.abs() { (sum - t) + v } else { (v - t) + sum };
        sum = t;
    }
    sum + comp
}

pub struct TokenSelector {
    params: GenerationParams,
    vocab: usize,
    rng: Mt19937,
    counts: HashMap<u32, u32>,
}

impl TokenSelector {
    pub fn new(params: GenerationParams, vocab: usize) -> Result<Self> {
        params.validate(vocab)?;
        let rng = Mt19937::new(params.seed);
        Ok(Self { params, vocab, rng, counts: HashMap::new() })
    }

    pub fn note(&mut self, id: u32) {
        *self.counts.entry(id).or_insert(0) += 1;
    }

    pub fn select(&mut self, logits: &[f32]) -> Result<u32> {
        if logits.len() != self.vocab {
            return Err(CoreError::Shape(format!("{} logits for a vocabulary of {}", logits.len(), self.vocab)));
        }
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(CoreError::Shape("the model produced a non-finite logit".into()));
        }
        let mut scores: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
        let penalty = self.params.repeat_penalty;
        if penalty != 1.0 {
            for (&id, &count) in &self.counts {
                if let Some(v) = scores.get_mut(id as usize) {
                    let f = penalty.powi(count as i32);
                    *v = if *v > 0.0 { *v / f } else { *v * f };
                }
            }
        }
        if self.params.temperature == 0.0 {
            let mut best = 0usize;
            for (i, &s) in scores.iter().enumerate() {
                if s > scores[best] {
                    best = i;
                }
            }
            return Ok(best as u32);
        }
        let temp = self.params.temperature;
        let scaled: Vec<f64> = scores.iter().map(|s| s / temp).collect();
        let mut order: Vec<usize> = (0..scaled.len()).collect();
        // Python's sorted(..., reverse=True) is stable: equal scores keep ascending identifier order.
        order.sort_by(|&a, &b| scaled[b].partial_cmp(&scaled[a]).unwrap().then(a.cmp(&b)));
        if let Some(k) = self.params.top_k {
            order.truncate(k);
        }
        let maximum = scaled[order[0]];
        let mut weights: Vec<f64> = order.iter().map(|&i| (scaled[i] - maximum).exp()).collect();
        let mut total = neumaier(weights.iter().copied());
        if let Some(p) = self.params.top_p {
            let limit = p * total;
            let mut cumulative = 0.0;
            let mut allowed = order.len();
            for (pos, w) in weights.iter().enumerate() {
                cumulative += w;
                if cumulative >= limit {
                    allowed = pos + 1;
                    break;
                }
            }
            order.truncate(allowed);
            weights.truncate(allowed);
            total = neumaier(weights.iter().copied());
        }
        let draw = self.rng.random() * total;
        let mut cumulative = 0.0;
        for (&i, w) in order.iter().zip(&weights) {
            cumulative += w;
            if draw < cumulative {
                return Ok(i as u32);
            }
        }
        Ok(*order.last().expect("non-empty") as u32)
    }
}
