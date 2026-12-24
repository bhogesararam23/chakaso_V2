//! Model tensors, named exactly as the PyTorch `state_dict` of `ChakasoDecoder` names them, so a v1
//! checkpoint converts by copying arrays and a v2 checkpoint can be loaded back into torch.
//!
//! The same struct holds parameters, gradients and both AdamW moments: four values of one shape, which is
//! what lets the optimizer walk them in lock-step without a name lookup.

use crate::config::DecoderConfig;
use crate::rng::SplitMix64;

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub attention_norm: Vec<f32>, // [d]
    pub query: Vec<f32>,          // [d, d]
    pub key: Vec<f32>,            // [kv_dim, d]
    pub value: Vec<f32>,          // [kv_dim, d]
    pub output: Vec<f32>,         // [d, d]
    pub feedforward_norm: Vec<f32>,
    pub up_weight: Vec<f32>,   // [ff, d]
    pub up_bias: Vec<f32>,     // [ff]
    pub down_weight: Vec<f32>, // [d, ff]
    pub down_bias: Vec<f32>,   // [d]
}

#[derive(Clone, Debug)]
pub struct Weights {
    pub token_embedding: Vec<f32>, // [vocab, d]
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,
    /// Present only when the head is untied from the embedding.
    pub head: Option<Vec<f32>>, // [vocab, d]
}

/// One named tensor: its state-dict name, its shape, and whether weight decay may skip it as a vector.
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

impl Weights {
    pub fn zeros(c: &DecoderConfig) -> Self {
        let (d, kvd, ff, v) = (c.d_model, c.kv_dim(), c.feedforward_dim, c.vocab_size);
        let layer = LayerWeights {
            attention_norm: vec![0.0; d],
            query: vec![0.0; d * d],
            key: vec![0.0; kvd * d],
            value: vec![0.0; kvd * d],
            output: vec![0.0; d * d],
            feedforward_norm: vec![0.0; d],
            up_weight: vec![0.0; ff * d],
            up_bias: vec![0.0; ff],
            down_weight: vec![0.0; d * ff],
            down_bias: vec![0.0; d],
        };
        Self {
            token_embedding: vec![0.0; v * d],
            layers: vec![layer; c.num_layers],
            final_norm: vec![0.0; d],
            head: if c.tie_embeddings { None } else { Some(vec![0.0; v * d]) },
        }
    }

    /// `ChakasoDecoder._initialize`: every Linear/Embedding weight from N(0, std), biases zero, norms one,
    /// then the attention output and feed-forward down projections scaled by 1/sqrt(2 * layers).
    pub fn initialize(c: &DecoderConfig, seed: u64) -> Self {
        let mut w = Self::zeros(c);
        let mut rng = SplitMix64::new(seed);
        let std = c.initialization_std as f64;
        let mut normal = |buf: &mut Vec<f32>| buf.iter_mut().for_each(|x| *x = (rng.normal() * std) as f32);
        normal(&mut w.token_embedding);
        let scale = 1.0 / (2.0 * c.num_layers as f32).sqrt();
        for l in &mut w.layers {
            l.attention_norm.fill(1.0);
            l.feedforward_norm.fill(1.0);
            normal(&mut l.query);
            normal(&mut l.key);
            normal(&mut l.value);
            normal(&mut l.output);
            normal(&mut l.up_weight);
            normal(&mut l.down_weight);
            l.output.iter_mut().for_each(|x| *x *= scale);
            l.down_weight.iter_mut().for_each(|x| *x *= scale);
        }
        w.final_norm.fill(1.0);
        if let Some(h) = &mut w.head {
            normal(h);
        }
        w
    }

    /// Names and shapes in state-dict order.
    pub fn specs(c: &DecoderConfig) -> Vec<TensorSpec> {
        let (d, kvd, ff, v) = (c.d_model, c.kv_dim(), c.feedforward_dim, c.vocab_size);
        let mut out = vec![TensorSpec { name: "token_embedding.weight".into(), shape: vec![v, d] }];
        for i in 0..c.num_layers {
            let p = format!("blocks.{i}.");
            for (n, s) in [
                ("attention_norm.weight", vec![d]),
                ("attention.query.weight", vec![d, d]),
                ("attention.key.weight", vec![kvd, d]),
                ("attention.value.weight", vec![kvd, d]),
                ("attention.output.weight", vec![d, d]),
                ("feedforward_norm.weight", vec![d]),
                ("feedforward.up.weight", vec![ff, d]),
                ("feedforward.up.bias", vec![ff]),
                ("feedforward.down.weight", vec![d, ff]),
                ("feedforward.down.bias", vec![d]),
            ] {
                out.push(TensorSpec { name: format!("{p}{n}"), shape: s });
            }
        }
        out.push(TensorSpec { name: "final_norm.weight".into(), shape: vec![d] });
        if !c.tie_embeddings {
            out.push(TensorSpec { name: "head.weight".into(), shape: vec![v, d] });
        }
        out
    }

    /// Tensors in the same order as [`Weights::specs`].
    pub fn tensors(&self) -> Vec<&Vec<f32>> {
        let mut out = vec![&self.token_embedding];
        for l in &self.layers {
            out.extend([
                &l.attention_norm,
                &l.query,
                &l.key,
                &l.value,
                &l.output,
                &l.feedforward_norm,
                &l.up_weight,
                &l.up_bias,
                &l.down_weight,
                &l.down_bias,
            ]);
        }
        out.push(&self.final_norm);
        if let Some(h) = &self.head {
            out.push(h);
        }
        out
    }

    pub fn tensors_mut(&mut self) -> Vec<&mut Vec<f32>> {
        let mut out = vec![&mut self.token_embedding];
        for l in &mut self.layers {
            out.extend([
                &mut l.attention_norm,
                &mut l.query,
                &mut l.key,
                &mut l.value,
                &mut l.output,
                &mut l.feedforward_norm,
                &mut l.up_weight,
                &mut l.up_bias,
                &mut l.down_weight,
                &mut l.down_bias,
            ]);
        }
        out.push(&mut self.final_norm);
        if let Some(h) = &mut self.head {
            out.push(h);
        }
        out
    }

    pub fn head(&self) -> &[f32] {
        self.head.as_deref().unwrap_or(&self.token_embedding)
    }

    pub fn fill(&mut self, value: f32) {
        for t in self.tensors_mut() {
            t.fill(value);
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.tensors().iter().map(|t| t.len()).sum()
    }

    pub fn sum_squares(&self) -> f64 {
        self.tensors().iter().map(|t| chakaso_kernels::sum_squares(t)).sum()
    }
}
