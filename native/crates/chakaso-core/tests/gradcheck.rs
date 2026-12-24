//! The hand-written backward pass against central finite differences, in float64-free float32 arithmetic,
//! on a model small enough that every tensor family is probed.
use chakaso_core::{Batch, Decoder, DecoderConfig, Weights};

fn tiny(kv: Option<usize>, tied: bool) -> DecoderConfig {
    DecoderConfig {
        vocab_size: 23,
        context_length: 8,
        d_model: 16,
        num_layers: 2,
        num_heads: 4,
        feedforward_dim: 24,
        dropout: 0.0,
        tie_embeddings: tied,
        initialization_std: 0.3,
        rope_theta: 10_000.0,
        num_kv_heads: kv,
    }
}

fn check(config: DecoderConfig, segments: bool) {
    let model = Decoder::new(config.clone(), 3).unwrap();
    let (bsz, t) = (2usize, 7usize);
    let ids: Vec<u32> = (0..bsz * t).map(|i| ((i * 7 + 3) % config.vocab_size) as u32).collect();
    let mut targets: Vec<i64> = (0..bsz * t).map(|i| ((i * 5 + 1) % config.vocab_size) as i64).collect();
    targets[4] = -100;
    let seg: Vec<i32> = (0..bsz * t).map(|i| if i % t < 3 { 0 } else { 1 }).collect();
    let batch =
        Batch { input_ids: &ids, targets: &targets, segments: segments.then_some(&seg[..]), batch: bsz, length: t };
    let mut grads = Weights::zeros(&config);
    model.forward_backward(&batch, &mut grads, 1.0).unwrap();

    let specs = Weights::specs(&config);
    let analytic: Vec<Vec<f32>> = grads.tensors().iter().map(|t| t.to_vec()).collect();
    let mut worst = 0.0f64;
    for (ti, spec) in specs.iter().enumerate() {
        let n = analytic[ti].len();
        for probe in [0, n / 3, n / 2, n - 1] {
            let eps = 1e-2f32;
            let mut plus = Decoder::from_weights(config.clone(), model.weights.clone()).unwrap();
            plus.weights.tensors_mut()[ti][probe] += eps;
            let mut minus = Decoder::from_weights(config.clone(), model.weights.clone()).unwrap();
            minus.weights.tensors_mut()[ti][probe] -= eps;
            let lp = plus.evaluate(&batch).unwrap().loss;
            let lm = minus.evaluate(&batch).unwrap().loss;
            let numeric = (lp - lm) / (2.0 * eps as f64);
            let a = analytic[ti][probe] as f64;
            let err = (numeric - a).abs() / (1e-3 + numeric.abs().max(a.abs()));
            worst = worst.max(err);
            assert!(err < 2e-2, "{} [{probe}]: analytic {a:.6e} vs numeric {numeric:.6e}", spec.name);
        }
    }
    eprintln!("worst relative error {worst:.2e}");
}

#[test]
fn backward_matches_finite_differences_mha_tied() {
    check(tiny(None, true), false);
}

#[test]
fn backward_matches_finite_differences_gqa_untied_document_masked() {
    check(tiny(Some(2), false), true);
}
