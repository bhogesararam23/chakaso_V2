//! Cached inference: prefill and decode against a [`PagedKvCache`], generation and scoring.
//!
//! Same numerics as the training forward pass (same kernels, same rotary angles); the only difference is
//! that attention reads keys/values from the cache. `tests/cache_equivalence.rs` holds the cached logits
//! to the full forward pass.
//!
//! Generation follows v1's `NNTransformerModel` run: the prompt is right-clipped to the context, the
//! document separator ends a run as a stop, a run that fills the context ends with `context` rather than
//! sliding (positions already cached are what attention is conditioned on), and every produced token is
//! noted for the repetition penalty.

use chakaso_tokenizer::{Vocabulary, DOCUMENT_END};
use rayon::prelude::*;
use serde::Serialize;

use crate::config::NORM_EPS;
use crate::error::{CoreError, Result};
use crate::kvcache::{KvCacheConfig, KvDtype, PagedKvCache, SeqId};
use crate::model::Decoder;
use crate::par::linear;
use crate::sample::{GenerationParams, TokenSelector};

#[derive(Debug, Clone, Serialize)]
pub struct Generation {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub prompt_truncated: bool,
    /// `length`, `stop` or `context`.
    pub finish_reason: String,
    pub stopped_by: Option<String>,
    pub tokens_per_second: f64,
    pub kv_cache_bytes: usize,
}

impl Decoder {
    /// Run `tokens` through the model, appending their keys/values to `seq`. Returns logits for every
    /// new position (`all = true`) or only the last.
    pub fn forward_cached(&self, cache: &mut PagedKvCache, seq: SeqId, tokens: &[u32], all: bool) -> Result<Vec<f32>> {
        let c = &self.config;
        let (d, h, hd, ff, vocab, kvd) =
            (c.d_model, c.num_heads, c.head_dim(), c.feedforward_dim, c.vocab_size, c.kv_dim());
        let kvh = c.kv_heads();
        let group = c.group_size();
        let n = tokens.len();
        if n == 0 {
            return Err(CoreError::Shape("forward_cached needs at least one token".into()));
        }
        let start = cache.len(seq);
        if start + n > c.context_length {
            return Err(CoreError::Shape(format!("{} positions exceed the context {}", start + n, c.context_length)));
        }
        if tokens.iter().any(|&t| t as usize >= vocab) {
            return Err(CoreError::Shape(format!("an identifier is outside the vocabulary (size {vocab})")));
        }
        cache.reserve(seq, n)?;
        let w = &self.weights;
        let positions: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
        let scale = 1.0 / (hd as f32).sqrt();

        let mut x = vec![0.0f32; n * d];
        for (row, &id) in x.chunks_mut(d).zip(tokens) {
            row.copy_from_slice(&w.token_embedding[id as usize * d..(id as usize + 1) * d]);
        }
        let mut rstd = vec![0.0f32; n];
        let mut normed = vec![0.0f32; n * d];
        for (li, lw) in w.layers.iter().enumerate() {
            chakaso_kernels::rmsnorm_forward(&x, &lw.attention_norm, &mut normed, &mut rstd, d, NORM_EPS);
            let mut q = vec![0.0f32; n * d];
            let mut k = vec![0.0f32; n * kvd];
            let mut v = vec![0.0f32; n * kvd];
            linear(&normed, &lw.query, None, &mut q, n, d, d);
            linear(&normed, &lw.key, None, &mut k, n, d, kvd);
            linear(&normed, &lw.value, None, &mut v, n, d, kvd);
            chakaso_kernels::rope(&mut q, &positions, h, hd, d, c.rope_theta as f32, false);
            chakaso_kernels::rope(&mut k, &positions, kvh, hd, kvd, c.rope_theta as f32, false);
            for i in 0..n {
                cache.write(seq, li, start + i, &k[i * kvd..(i + 1) * kvd], &v[i * kvd..(i + 1) * kvd])?;
            }
            let mut att = vec![0.0f32; n * d];
            let cache_ref = &*cache;
            let q_ref = &q;
            att.par_chunks_mut(hd).enumerate().try_for_each(|(idx, out)| {
                let (i, hi) = (idx / h, idx % h);
                cache_ref.attend(
                    seq,
                    li,
                    hi / group,
                    &q_ref[i * d + hi * hd..i * d + (hi + 1) * hd],
                    start + i + 1,
                    scale,
                    out,
                )
            })?;
            let mut o = vec![0.0f32; n * d];
            linear(&att, &lw.output, None, &mut o, n, d, d);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            chakaso_kernels::rmsnorm_forward(&x, &lw.feedforward_norm, &mut normed, &mut rstd, d, NORM_EPS);
            let mut u = vec![0.0f32; n * ff];
            linear(&normed, &lw.up_weight, Some(&lw.up_bias), &mut u, n, d, ff);
            let mut g = vec![0.0f32; n * ff];
            chakaso_kernels::gelu_forward(&u, &mut g);
            let mut f = vec![0.0f32; n * d];
            linear(&g, &lw.down_weight, Some(&lw.down_bias), &mut f, n, ff, d);
            x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        }
        cache.advance(seq, n);
        let rows = if all { n } else { 1 };
        let tail = &x[(n - rows) * d..];
        let mut nf = vec![0.0f32; rows * d];
        chakaso_kernels::rmsnorm_forward(tail, &w.final_norm, &mut nf, &mut rstd[..rows], d, NORM_EPS);
        let mut logits = vec![0.0f32; rows * vocab];
        linear(&nf, w.head(), None, &mut logits, rows, d, vocab);
        Ok(logits)
    }

    /// Continue `prompt`. `on_text` receives each piece of completed text and may return `false` to cancel.
    pub fn generate(
        &self,
        vocab: &Vocabulary,
        prompt: &str,
        params: &GenerationParams,
        kv_dtype: KvDtype,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation> {
        let ctx = self.config.context_length;
        let encoded = vocab.encode(prompt);
        if encoded.is_empty() {
            return Err(CoreError::Data("the prompt encodes to no identifiers".into()));
        }
        let truncated = encoded.len() > ctx;
        let window: Vec<u32> = if truncated { encoded[encoded.len() - ctx..].to_vec() } else { encoded };
        let mut cache = PagedKvCache::new(&self.config, &KvCacheConfig::for_tokens(ctx, 1, kv_dtype))?;
        let seq = cache.new_sequence();
        let mut selector = TokenSelector::new(params.clone(), self.config.vocab_size)?;
        let mut decoder = vocab.incremental_decoder();
        let began = std::time::Instant::now();
        let mut logits = self.forward_cached(&mut cache, seq, &window, false)?;
        let (mut produced, mut text) = (Vec::new(), String::new());
        let mut reason = "length".to_string();
        let mut stopped_by = None;
        while produced.len() < params.max_new_tokens {
            let id = selector.select(&logits)?;
            if id == DOCUMENT_END {
                reason = "stop".into();
                stopped_by = Some("document-end".into());
                break;
            }
            let piece = decoder.feed(id)?;
            selector.note(id);
            produced.push(id);
            text.push_str(&piece);
            if !on_text(&piece) {
                reason = "cancelled".into();
                break;
            }
            if params.stop_token_ids.contains(&id) {
                reason = "stop".into();
                stopped_by = Some(format!("token:{id}"));
                break;
            }
            if let Some(marker) = params.stop_sequences.iter().find(|m| !m.is_empty() && text.contains(m.as_str())) {
                let at = text.find(marker.as_str()).expect("found");
                text.truncate(at);
                reason = "stop".into();
                stopped_by = Some(marker.clone());
                break;
            }
            if cache.len(seq) >= ctx {
                reason = "context".into();
                break;
            }
            if produced.len() < params.max_new_tokens {
                logits = self.forward_cached(&mut cache, seq, &[id], false)?;
            }
        }
        let tail = decoder.finish();
        if !tail.is_empty() {
            on_text(&tail);
            text.push_str(&tail);
        }
        let secs = began.elapsed().as_secs_f64().max(1e-9);
        Ok(Generation {
            text,
            prompt_tokens: window.len(),
            prompt_truncated: truncated,
            tokens_per_second: produced.len() as f64 / secs,
            token_ids: produced,
            finish_reason: reason,
            stopped_by,
            kv_cache_bytes: cache.reserved_bytes(),
        })
    }

    /// Mean next-token cross-entropy (nats) over `ids`, in consecutive non-overlapping context windows.
    /// Returns (sum of nats, scored positions).
    pub fn score_ids(&self, ids: &[u32]) -> Result<(f64, usize)> {
        let ctx = self.config.context_length;
        if ids.len() < 2 {
            return Err(CoreError::Data("scoring needs at least two identifiers".into()));
        }
        let mut total = 0.0f64;
        let mut count = 0usize;
        let mut startpos = 0;
        while startpos + 1 < ids.len() {
            let end = (startpos + ctx + 1).min(ids.len());
            let window = &ids[startpos..end];
            let input = &window[..window.len() - 1];
            let targets: Vec<i64> = window[1..].iter().map(|&t| t as i64).collect();
            let mut cache = PagedKvCache::new(&self.config, &KvCacheConfig::for_tokens(input.len(), 1, KvDtype::F32))?;
            let seq = cache.new_sequence();
            let logits = self.forward_cached(&mut cache, seq, input, true)?;
            let mut lp = vec![0.0f32; targets.len()];
            chakaso_kernels::log_prob(&logits, &targets, &mut lp, self.config.vocab_size);
            total -= lp.iter().map(|&x| x as f64).sum::<f64>();
            count += targets.len();
            startpos = end - 1;
        }
        Ok((total, count))
    }
}
