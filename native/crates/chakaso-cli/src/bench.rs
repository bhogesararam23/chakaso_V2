//! `chakaso-rs bench`: measured numbers for this machine, printed as JSON.
//!
//! Three measurements: GEMM throughput at the reference model's shapes, training tokens per second for a
//! few full forward+backward+AdamW steps, and cached decoding tokens per second with float32 and int8
//! caches. Random weights and tokens — this measures the runtime, not a model.

use std::time::Instant;

use chakaso_core::kvcache::{KvCacheConfig, KvDtype, PagedKvCache};
use chakaso_core::optim::{AdamW, OptimConfig, Schedule};
use chakaso_core::{Batch, Decoder, DecoderConfig, Weights};
use chakaso_kernels::Mat;
use serde_json::json;

fn gemm_gflops(m: usize, n: usize, k: usize) -> f64 {
    let a = vec![0.5f32; m * k];
    let b = vec![0.25f32; n * k];
    let mut c = vec![0.0f32; m * n];
    chakaso_core::par::matmul(m, n, k, 1.0, Mat::n(&a, k), Mat::t(&b, k), 0.0, &mut c, n);
    let reps = 5;
    let began = Instant::now();
    for _ in 0..reps {
        chakaso_core::par::matmul(m, n, k, 1.0, Mat::n(&a, k), Mat::t(&b, k), 0.0, &mut c, n);
    }
    2.0 * (m * n * k * reps) as f64 / began.elapsed().as_secs_f64() / 1e9
}

pub fn run(config: DecoderConfig, batch_size: usize, steps: usize) -> Result<(), Box<dyn std::error::Error>> {
    let t = config.context_length;
    let rows = batch_size * t;
    let gemm = json!({
        "qkv_projection_gflops": gemm_gflops(rows, config.d_model, config.d_model),
        "feedforward_up_gflops": gemm_gflops(rows, config.feedforward_dim, config.d_model),
        "head_gflops": gemm_gflops(rows, config.vocab_size, config.d_model),
    });

    let mut model = Decoder::new(config.clone(), 1)?;
    let ids: Vec<u32> = (0..rows).map(|i| ((i * 2654435761) % config.vocab_size) as u32).collect();
    let targets: Vec<i64> = ids.iter().map(|&x| ((x as usize + 1) % config.vocab_size) as i64).collect();
    let mut grads = Weights::zeros(&config);
    let mut opt = AdamW::new(
        &config,
        OptimConfig {
            learning_rate: 1e-4,
            weight_decay: 0.01,
            warmup_steps: 0,
            max_steps: 10,
            schedule: Schedule::Constant,
            decay_to: 0.1,
            gradient_clip_norm: 1.0,
            weight_decay_excludes_vectors: false,
        },
    );
    let batch = Batch { input_ids: &ids, targets: &targets, segments: None, batch: batch_size, length: t };
    model.forward_backward(&batch, &mut grads, 1.0)?; // warm-up
    let began = Instant::now();
    for _ in 0..steps {
        grads.fill(0.0);
        model.forward_backward(&batch, &mut grads, 1.0)?;
        opt.step(&mut model.weights, &mut grads, 1e-4);
    }
    let train_tps = (rows * steps) as f64 / began.elapsed().as_secs_f64();

    let mut decode = Vec::new();
    for dtype in [KvDtype::F32, KvDtype::Int8] {
        let mut cache = PagedKvCache::new(&config, &KvCacheConfig::for_tokens(t, 1, dtype))?;
        let seq = cache.new_sequence();
        let prefill = t / 2;
        let p_began = Instant::now();
        model.forward_cached(&mut cache, seq, &ids[..prefill], false)?;
        let prefill_tps = prefill as f64 / p_began.elapsed().as_secs_f64();
        let d_began = Instant::now();
        let steps = t - prefill;
        for i in 0..steps {
            model.forward_cached(&mut cache, seq, &[ids[prefill + i]], false)?;
        }
        decode.push(json!({"kv_dtype": format!("{dtype:?}"), "prefill_tokens_per_second": prefill_tps,
            "decode_tokens_per_second": steps as f64 / d_began.elapsed().as_secs_f64(), "kv_cache_bytes": cache.reserved_bytes()}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "threads": rayon::current_num_threads(),
            "kernels": chakaso_kernels::build_info(),
        "gemm_precision": chakaso_kernels::gemm_precision(),
            "parameters": config.parameter_count(),
            "batch": [batch_size, t],
            "gemm": gemm,
            "train_tokens_per_second": train_tps,
            "decode": decode,
        }))?
    );
    Ok(())
}
