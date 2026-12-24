//! Cached decoding must compute what the full forward pass computes: the same per-position losses, whether
//! the prompt is prefilled at once or stepped one token at a time. The int8 cache is held to a looser bound.
use chakaso_core::kvcache::{KvCacheConfig, KvDtype, PagedKvCache};
use chakaso_core::{Batch, Decoder, DecoderConfig};

fn model(kv: Option<usize>) -> Decoder {
    let c = DecoderConfig {
        vocab_size: 50,
        context_length: 40,
        d_model: 32,
        num_layers: 2,
        num_heads: 4,
        feedforward_dim: 64,
        dropout: 0.0,
        tie_embeddings: true,
        initialization_std: 0.2,
        rope_theta: 10_000.0,
        num_kv_heads: kv,
    };
    Decoder::new(c, 9).unwrap()
}

fn ids() -> Vec<u32> {
    (0..37).map(|i| ((i * 13 + 5) % 50) as u32).collect()
}

#[test]
fn prefill_and_stepped_decode_match_the_training_forward_pass() {
    for kv in [None, Some(2), Some(1)] {
        let m = model(kv);
        let ids = ids();
        let input = &ids[..ids.len() - 1];
        let targets: Vec<i64> = ids[1..].iter().map(|&t| t as i64).collect();
        let full = m
            .evaluate(&Batch { input_ids: input, targets: &targets, segments: None, batch: 1, length: input.len() })
            .unwrap();

        let (nats, n) = m.score_ids(&ids).unwrap();
        assert_eq!(n, targets.len());
        assert!((nats / n as f64 - full.loss).abs() < 1e-5, "prefill {} vs full {}", nats / n as f64, full.loss);

        for dtype in [KvDtype::F32, KvDtype::Int8] {
            let mut cache =
                PagedKvCache::new(&m.config, &KvCacheConfig { block_tokens: 8, num_blocks: 5, dtype }).unwrap();
            let seq = cache.new_sequence();
            let mut stepped = 0.0f64;
            for (i, &id) in input.iter().enumerate() {
                let logits = m.forward_cached(&mut cache, seq, &[id], false).unwrap();
                let mut lp = [0.0f32];
                chakaso_kernels::log_prob(&logits, &[targets[i]], &mut lp, 50);
                stepped -= lp[0] as f64;
            }
            let mean = stepped / targets.len() as f64;
            let tol = if dtype == KvDtype::F32 { 1e-5 } else { 2e-2 };
            assert!((mean - full.loss).abs() < tol, "{dtype:?} kv={kv:?}: stepped {mean} vs full {}", full.loss);
        }
    }
}

#[test]
fn a_full_pool_is_a_typed_error_not_a_reallocation() {
    let m = model(None);
    let mut cache =
        PagedKvCache::new(&m.config, &KvCacheConfig { block_tokens: 4, num_blocks: 2, dtype: KvDtype::F32 }).unwrap();
    let seq = cache.new_sequence();
    assert!(m.forward_cached(&mut cache, seq, &ids()[..8], false).is_ok());
    assert!(m.forward_cached(&mut cache, seq, &[1], false).is_err());
    cache.release(seq);
    assert_eq!(cache.free_blocks(), 2);
}
