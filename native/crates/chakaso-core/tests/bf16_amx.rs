//! The bf16 AMX path through the parallel layer (ADR-0059): B packed once in column ranges across threads, rows
//! split across threads. Its own test binary, because GEMM precision is process-wide. Skips itself, after checking
//! that bf16 is refused, on a machine without AMX.

use chakaso_core::par::matmul;
use chakaso_core::{Batch, Decoder, DecoderConfig, Weights};
use chakaso_kernels::{bf16_amx_available, set_gemm_precision, Mat};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn round_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

fn at(x: &[f32], ld: usize, trans: bool, r: usize, c: usize) -> f32 {
    if trans {
        x[c * ld + r]
    } else {
        x[r * ld + c]
    }
}

#[test]
fn parallel_bf16_matmul_and_a_training_step() {
    if !bf16_amx_available() {
        assert!(!set_gemm_precision("bf16"));
        eprintln!("AMX-BF16 not available here; refusal checked");
        return;
    }
    let mut seed = 99u64;
    for &(m, n, k) in &[(300, 257, 96), (2048, 256, 256), (256, 256, 2048), (33, 4096, 64)] {
        for &(ta, tb) in &[(false, true), (false, false), (true, false), (true, true)] {
            let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
            let (lda, ldb) = (if ta { m } else { k }, if tb { k } else { n });
            assert!(set_gemm_precision("bf16"));
            let mut got = vec![0.0f32; m * n];
            matmul(
                m,
                n,
                k,
                1.0,
                Mat { data: &a, ld: lda, trans: ta },
                Mat { data: &b, ld: ldb, trans: tb },
                0.0,
                &mut got,
                n,
            );
            assert!(set_gemm_precision("fp32"));
            for (i, j) in [(0, 0), (m - 1, n - 1), (m / 2, n / 3), (m - 1, 0), (0, n - 1), (m / 3, n / 2)] {
                let (mut want, mut mag) = (0.0f64, 0.0f64);
                for p in 0..k {
                    let x = round_bf16(at(&a, lda, ta, i, p)) as f64 * round_bf16(at(&b, ldb, tb, p, j)) as f64;
                    want += x;
                    mag += x.abs();
                }
                let tol = k as f64 * 1.2e-7 * mag + 1e-6;
                assert!(
                    (got[i * n + j] as f64 - want).abs() <= tol,
                    "{m}x{n}x{k} {ta} {tb} [{i},{j}]: {} vs {want}",
                    got[i * n + j]
                );
            }
        }
    }

    // A whole forward and backward pass: bf16 inputs move the loss and gradients by bf16 rounding, not more.
    let config = DecoderConfig {
        vocab_size: 512,
        context_length: 64,
        d_model: 128,
        num_layers: 2,
        num_heads: 4,
        feedforward_dim: 256,
        num_kv_heads: Some(2),
        ..DecoderConfig::reference()
    };
    let model = Decoder::new(config.clone(), 5).unwrap();
    let ids: Vec<u32> = (0..8 * 64).map(|i| ((i * 37 + 11) % 512) as u32).collect();
    let targets: Vec<i64> = (0..8 * 64).map(|i| ((i * 53 + 7) % 512) as i64).collect();
    let batch = Batch { input_ids: &ids, targets: &targets, segments: None, batch: 8, length: 64 };
    let mut run = |precision: &str| {
        assert!(set_gemm_precision(precision));
        let mut grads = Weights::zeros(&config);
        let loss = model.forward_backward(&batch, &mut grads, 1.0).unwrap().loss;
        let flat: Vec<f64> = grads.tensors().iter().flat_map(|t| t.iter().map(|&x| x as f64)).collect();
        (loss, flat)
    };
    let (loss32, g32) = run("fp32");
    let (loss16, g16) = run("bf16");
    assert!(set_gemm_precision("fp32"));
    let dot: f64 = g32.iter().zip(&g16).map(|(a, b)| a * b).sum();
    let n32: f64 = g32.iter().map(|a| a * a).sum::<f64>().sqrt();
    let n16: f64 = g16.iter().map(|a| a * a).sum::<f64>().sqrt();
    let cosine = dot / (n32 * n16);
    eprintln!("loss fp32 {loss32:.6} bf16 {loss16:.6}; gradient cosine {cosine:.6}");
    assert!((loss32 - loss16).abs() < 5e-3, "loss moved by {}", (loss32 - loss16).abs());
    assert!(cosine > 0.999, "gradient cosine {cosine}");
}
