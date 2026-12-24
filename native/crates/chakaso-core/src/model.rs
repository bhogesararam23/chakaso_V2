//! `ChakasoDecoder` forward and backward, written out by hand.
//!
//! The forward pass is `decoder.py`'s, op for op: embedding → per block (RMSNorm → q/k/v → rotary → causal
//! [document-masked] attention → output projection → residual → RMSNorm → up → GELU → down → residual) →
//! final RMSNorm → head (tied to the embedding by default) → cross-entropy over non-ignored targets.
//! The backward pass is each op's derivative in reverse; `tests/gradcheck.rs` holds it to finite
//! differences and `scripts/native_parity.py` holds both passes to torch's autograd.
//!
//! Activations are kept per layer for the backward pass (no recomputation). At the reference size and a
//! batch of 32 x 256 that is ≈ 150 MiB per layer, dominated by the attention probabilities.

use chakaso_kernels as k;
use rayon::prelude::*;

use crate::config::{DecoderConfig, IGNORE_INDEX, NORM_EPS};
use crate::error::{CoreError, Result};
use crate::par::{linear, linear_backward, SendPtr};
use crate::weights::Weights;

/// A batch of `batch` rows of `length` tokens, row-major.
pub struct Batch<'a> {
    pub input_ids: &'a [u32],
    pub targets: &'a [i64],
    /// Document index per input position; when present attention cannot cross a document boundary.
    pub segments: Option<&'a [i32]>,
    pub batch: usize,
    pub length: usize,
}

struct LayerActs {
    x_in: Vec<f32>,
    n1: Vec<f32>,
    rstd1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    probs: Vec<f32>,
    att: Vec<f32>,
    x_mid: Vec<f32>,
    n2: Vec<f32>,
    rstd2: Vec<f32>,
    u: Vec<f32>,
    g: Vec<f32>,
}

/// The outcome of one forward pass over a batch.
pub struct ForwardOutcome {
    /// Mean cross-entropy over scored positions, in nats.
    pub loss: f64,
    /// Sum of per-position losses (nats) and how many positions were scored.
    pub loss_sum: f64,
    pub scored: usize,
}

const ELEMENT_CHUNK: usize = 1 << 15;
const ROW_CHUNK: usize = 64;

fn rmsnorm_par(x: &[f32], w: &[f32], out: &mut [f32], rstd: &mut [f32], d: usize) {
    out.par_chunks_mut(ROW_CHUNK * d)
        .zip(rstd.par_chunks_mut(ROW_CHUNK))
        .zip(x.par_chunks(ROW_CHUNK * d))
        .for_each(|((o, r), xs)| k::rmsnorm_forward(xs, w, o, r, d, NORM_EPS));
}

/// dx (overwritten) and dw (accumulated) for an RMSNorm over rows.
fn rmsnorm_backward_par(dout: &[f32], x: &[f32], w: &[f32], rstd: &[f32], dx: &mut [f32], dw: &mut [f32], d: usize) {
    let partial: Vec<f32> = dx
        .par_chunks_mut(ROW_CHUNK * d)
        .zip(dout.par_chunks(ROW_CHUNK * d))
        .zip(x.par_chunks(ROW_CHUNK * d))
        .zip(rstd.par_chunks(ROW_CHUNK))
        .map(|(((dxs, g), xs), r)| {
            let mut local = vec![0.0f32; d];
            k::rmsnorm_backward(g, xs, w, r, dxs, Some(&mut local), d);
            local
        })
        .reduce(
            || vec![0.0f32; d],
            |mut a, b| {
                a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                a
            },
        );
    dw.iter_mut().zip(&partial).for_each(|(a, b)| *a += b);
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    dst.par_chunks_mut(ELEMENT_CHUNK).zip(src.par_chunks(ELEMENT_CHUNK)).for_each(|(a, b)| {
        a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
    });
}

fn rope_par(x: &mut [f32], positions: &[i64], heads: usize, hd: usize, stride: usize, theta: f32, inverse: bool) {
    x.par_chunks_mut(ROW_CHUNK * stride)
        .zip(positions.par_chunks(ROW_CHUNK))
        .for_each(|(rows, pos)| k::rope(rows, pos, heads, hd, stride, theta, inverse));
}

pub struct Decoder {
    pub config: DecoderConfig,
    pub weights: Weights,
}

impl Decoder {
    pub fn new(config: DecoderConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let weights = Weights::initialize(&config, seed);
        Ok(Self { config, weights })
    }

    pub fn from_weights(config: DecoderConfig, weights: Weights) -> Result<Self> {
        config.validate()?;
        let want: Vec<usize> = Weights::specs(&config).iter().map(|s| s.shape.iter().product()).collect();
        let got: Vec<usize> = weights.tensors().iter().map(|t| t.len()).collect();
        if want != got {
            return Err(CoreError::Shape("weights do not match the configuration's tensor shapes".into()));
        }
        Ok(Self { config, weights })
    }

    fn validate_batch(&self, b: &Batch) -> Result<()> {
        let rows = b.batch * b.length;
        if rows == 0 || b.input_ids.len() != rows || b.targets.len() != rows {
            return Err(CoreError::Shape(format!("a batch of {}x{} needs {rows} ids and targets", b.batch, b.length)));
        }
        if b.length > self.config.context_length {
            return Err(CoreError::Shape(format!(
                "length {} exceeds the context {}",
                b.length, self.config.context_length
            )));
        }
        let v = self.config.vocab_size;
        if b.input_ids.iter().any(|&i| i as usize >= v) {
            return Err(CoreError::Shape(format!("an input identifier is outside the vocabulary (size {v})")));
        }
        if b.targets.iter().any(|&t| t != IGNORE_INDEX && (t < 0 || t as usize >= v)) {
            return Err(CoreError::Shape("a target is outside the vocabulary".into()));
        }
        if let Some(s) = b.segments {
            if s.len() != rows || s.iter().any(|&x| x < 0) {
                return Err(CoreError::Shape(
                    "segment identifiers must be non-negative, one per input position".into(),
                ));
            }
        }
        Ok(())
    }

    /// Forward only: the mean loss and its parts. Used for evaluation.
    pub fn evaluate(&self, batch: &Batch) -> Result<ForwardOutcome> {
        let (outcome, _, _) = self.run(batch, false)?;
        Ok(outcome)
    }

    /// Forward and backward: gradients are **added** to `grads` (zero it between optimizer steps), scaled
    /// by `grad_weight` (1 / micro-batches when accumulating).
    pub fn forward_backward(&self, batch: &Batch, grads: &mut Weights, grad_weight: f32) -> Result<ForwardOutcome> {
        let (outcome, acts, dlogits) = self.run(batch, true)?;
        let (acts, mut dlogits) = (acts.expect("kept"), dlogits.expect("kept"));
        if grad_weight != 1.0 {
            dlogits.par_chunks_mut(ELEMENT_CHUNK).for_each(|c| c.iter_mut().for_each(|x| *x *= grad_weight));
        }
        self.backward(batch, acts, dlogits, grads);
        Ok(outcome)
    }

    #[allow(clippy::type_complexity)]
    fn run(
        &self,
        b: &Batch,
        keep: bool,
    ) -> Result<(ForwardOutcome, Option<(Vec<LayerActs>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<i64>)>, Option<Vec<f32>>)>
    {
        self.validate_batch(b)?;
        let c = &self.config;
        let (d, h, kvh, hd, ff, vocab) =
            (c.d_model, c.num_heads, c.kv_heads(), c.head_dim(), c.feedforward_dim, c.vocab_size);
        let kvd = c.kv_dim();
        let (bsz, t) = (b.batch, b.length);
        let rows = bsz * t;
        let group = c.group_size();
        let scale = 1.0 / (hd as f32).sqrt();
        let w = &self.weights;

        let positions: Vec<i64> = (0..rows).map(|r| (r % t) as i64).collect();
        let mut x = vec![0.0f32; rows * d];
        x.par_chunks_mut(d).zip(b.input_ids.par_iter()).for_each(|(row, &id)| {
            row.copy_from_slice(&w.token_embedding[id as usize * d..(id as usize + 1) * d]);
        });

        let mut layers = Vec::with_capacity(c.num_layers);
        let prof = std::env::var("CHAKASO_PROFILE").is_ok();
        let mut tick = std::time::Instant::now();
        let mut lap = |name: &str| {
            if prof {
                eprintln!("{name:<12} {:>7.2} ms", tick.elapsed().as_secs_f64() * 1e3);
            }
            tick = std::time::Instant::now();
        };
        for lw in &w.layers {
            let mut n1 = vec![0.0f32; rows * d];
            let mut rstd1 = vec![0.0f32; rows];
            rmsnorm_par(&x, &lw.attention_norm, &mut n1, &mut rstd1, d);
            lap("norm1");
            let mut q = vec![0.0f32; rows * d];
            let mut kk = vec![0.0f32; rows * kvd];
            let mut v = vec![0.0f32; rows * kvd];
            linear(&n1, &lw.query, None, &mut q, rows, d, d);
            linear(&n1, &lw.key, None, &mut kk, rows, d, kvd);
            linear(&n1, &lw.value, None, &mut v, rows, d, kvd);
            lap("qkv");
            rope_par(&mut q, &positions, h, hd, d, c.rope_theta as f32, false);
            rope_par(&mut kk, &positions, kvh, hd, kvd, c.rope_theta as f32, false);

            lap("rope");
            let mut probs = vec![0.0f32; bsz * h * t * t];
            let mut att = vec![0.0f32; rows * d];
            {
                let att_ptr = SendPtr(att.as_mut_ptr());
                let (q, kk, v) = (&q, &kk, &v);
                probs.par_chunks_mut(t * t).enumerate().for_each(|(idx, p)| {
                    let (bi, hi) = (idx / h, idx % h);
                    let kv = hi / group;
                    let seg = b.segments.map_or(std::ptr::null(), |s| s[bi * t..].as_ptr());
                    // SAFETY: (bi, hi) owns rows bi*t.. of head hi's columns in `att`; reads are in bounds.
                    unsafe {
                        k::attention_forward_raw(
                            q[bi * t * d + hi * hd..].as_ptr(),
                            d,
                            kk[bi * t * kvd + kv * hd..].as_ptr(),
                            v[bi * t * kvd + kv * hd..].as_ptr(),
                            kvd,
                            att_ptr.at(bi * t * d + hi * hd),
                            d,
                            p.as_mut_ptr(),
                            seg,
                            t,
                            hd,
                            scale,
                        );
                    }
                });
            }
            lap("attn");
            let mut o = vec![0.0f32; rows * d];
            linear(&att, &lw.output, None, &mut o, rows, d, d);
            let mut x_mid = o;
            add_into(&mut x_mid, &x);

            lap("o+res");
            let mut n2 = vec![0.0f32; rows * d];
            let mut rstd2 = vec![0.0f32; rows];
            rmsnorm_par(&x_mid, &lw.feedforward_norm, &mut n2, &mut rstd2, d);
            lap("norm2");
            let mut u = vec![0.0f32; rows * ff];
            linear(&n2, &lw.up_weight, Some(&lw.up_bias), &mut u, rows, d, ff);
            lap("up");
            let mut g = vec![0.0f32; rows * ff];
            g.par_chunks_mut(ELEMENT_CHUNK).zip(u.par_chunks(ELEMENT_CHUNK)).for_each(|(o, i)| k::gelu_forward(i, o));
            lap("gelu");
            let mut f = vec![0.0f32; rows * d];
            linear(&g, &lw.down_weight, Some(&lw.down_bias), &mut f, rows, ff, d);
            add_into(&mut f, &x_mid);
            lap("down+res");
            let x_in = std::mem::replace(&mut x, f);
            if keep {
                layers.push(LayerActs { x_in, n1, rstd1, q, k: kk, v, probs, att, x_mid, n2, rstd2, u, g });
            }
        }

        lap("push");
        let mut nf = vec![0.0f32; rows * d];
        let mut rstd_f = vec![0.0f32; rows];
        rmsnorm_par(&x, &w.final_norm, &mut nf, &mut rstd_f, d);
        let mut logits = vec![0.0f32; rows * vocab];
        linear(&nf, w.head(), None, &mut logits, rows, d, vocab);

        lap("head");
        let scored = b.targets.iter().filter(|&&t| t != IGNORE_INDEX).count();
        if scored == 0 {
            return Err(CoreError::Shape(
                "every target in this batch is IGNORE_INDEX; a mean over zero positions is not a loss".into(),
            ));
        }
        let mut losses = vec![0.0f32; rows];
        let grad_scale = 1.0 / scored as f32;
        logits
            .par_chunks_mut(ROW_CHUNK * vocab)
            .zip(b.targets.par_chunks(ROW_CHUNK))
            .zip(losses.par_chunks_mut(ROW_CHUNK))
            .for_each(|((lg, tg), ls)| k::cross_entropy(lg, tg, ls, vocab, IGNORE_INDEX, grad_scale));
        lap("ce");
        let loss_sum: f64 = losses.iter().map(|&l| l as f64).sum();
        let outcome = ForwardOutcome { loss: loss_sum / scored as f64, loss_sum, scored };
        if keep {
            Ok((outcome, Some((layers, x, nf, rstd_f, positions)), Some(logits)))
        } else {
            Ok((outcome, None, None))
        }
    }

    fn backward(
        &self,
        b: &Batch,
        acts: (Vec<LayerActs>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<i64>),
        dlogits: Vec<f32>,
        grads: &mut Weights,
    ) {
        let (layers, x_final, nf, rstd_f, positions) = acts;
        let c = &self.config;
        let (d, h, kvh, hd, ff, vocab) =
            (c.d_model, c.num_heads, c.kv_heads(), c.head_dim(), c.feedforward_dim, c.vocab_size);
        let kvd = c.kv_dim();
        let (bsz, t) = (b.batch, b.length);
        let rows = bsz * t;
        let group = c.group_size();
        let scale = 1.0 / (hd as f32).sqrt();
        let w = &self.weights;

        // Head (into the embedding gradient when tied).
        let mut dnf = vec![0.0f32; rows * d];
        {
            let dhead = match &mut grads.head {
                Some(hg) => hg,
                None => &mut grads.token_embedding,
            };
            linear_backward(&dlogits, &nf, w.head(), Some(&mut dnf), false, dhead, None, rows, d, vocab);
        }
        drop(dlogits);
        let mut dx = vec![0.0f32; rows * d];
        rmsnorm_backward_par(&dnf, &x_final, &w.final_norm, &rstd_f, &mut dx, &mut grads.final_norm, d);

        for (li, a) in layers.into_iter().enumerate().rev() {
            let lw = &w.layers[li];
            let lg = &mut grads.layers[li];
            // Feed-forward branch: x_out = x_mid + down(gelu(up(norm(x_mid)))).
            let mut dg = vec![0.0f32; rows * ff];
            linear_backward(
                &dx,
                &a.g,
                &lw.down_weight,
                Some(&mut dg),
                false,
                &mut lg.down_weight,
                Some(&mut lg.down_bias),
                rows,
                ff,
                d,
            );
            let mut du = vec![0.0f32; rows * ff];
            du.par_chunks_mut(ELEMENT_CHUNK)
                .zip(a.u.par_chunks(ELEMENT_CHUNK))
                .zip(dg.par_chunks(ELEMENT_CHUNK))
                .for_each(|((o, u), g)| k::gelu_backward(u, g, o));
            drop(dg);
            let mut dn2 = vec![0.0f32; rows * d];
            linear_backward(
                &du,
                &a.n2,
                &lw.up_weight,
                Some(&mut dn2),
                false,
                &mut lg.up_weight,
                Some(&mut lg.up_bias),
                rows,
                d,
                ff,
            );
            drop(du);
            let mut dxmid = vec![0.0f32; rows * d];
            rmsnorm_backward_par(
                &dn2,
                &a.x_mid,
                &lw.feedforward_norm,
                &a.rstd2,
                &mut dxmid,
                &mut lg.feedforward_norm,
                d,
            );
            add_into(&mut dxmid, &dx);

            // Attention branch: x_mid = x_in + output(attention(rope(q), rope(k), v)).
            let mut datt = vec![0.0f32; rows * d];
            linear_backward(&dxmid, &a.att, &lw.output, Some(&mut datt), false, &mut lg.output, None, rows, d, d);
            let mut dq = vec![0.0f32; rows * d];
            let mut dk = vec![0.0f32; rows * kvd];
            let mut dv = vec![0.0f32; rows * kvd];
            {
                let (dqp, dkp, dvp) = (SendPtr(dq.as_mut_ptr()), SendPtr(dk.as_mut_ptr()), SendPtr(dv.as_mut_ptr()));
                let (q, kk, v, probs, datt) = (&a.q, &a.k, &a.v, &a.probs, &datt);
                (0..bsz * kvh).into_par_iter().for_each(|idx| {
                    let (bi, kv) = (idx / kvh, idx % kvh);
                    let kv_off = bi * t * kvd + kv * hd;
                    for hi in kv * group..(kv + 1) * group {
                        let q_off = bi * t * d + hi * hd;
                        // SAFETY: (bi, kv) owns its key/value columns and the query heads of its group.
                        unsafe {
                            k::attention_backward_raw(
                                q[q_off..].as_ptr(),
                                d,
                                kk[kv_off..].as_ptr(),
                                v[kv_off..].as_ptr(),
                                kvd,
                                probs[(bi * h + hi) * t * t..].as_ptr(),
                                datt[q_off..].as_ptr(),
                                d,
                                dqp.at(q_off),
                                dkp.at(kv_off),
                                dvp.at(kv_off),
                                t,
                                hd,
                                scale,
                            );
                        }
                    }
                });
            }
            drop(datt);
            rope_par(&mut dq, &positions, h, hd, d, c.rope_theta as f32, true);
            rope_par(&mut dk, &positions, kvh, hd, kvd, c.rope_theta as f32, true);
            let mut dn1 = vec![0.0f32; rows * d];
            linear_backward(&dq, &a.n1, &lw.query, Some(&mut dn1), false, &mut lg.query, None, rows, d, d);
            linear_backward(&dk, &a.n1, &lw.key, Some(&mut dn1), true, &mut lg.key, None, rows, d, kvd);
            linear_backward(&dv, &a.n1, &lw.value, Some(&mut dn1), true, &mut lg.value, None, rows, d, kvd);
            let mut dx_in = vec![0.0f32; rows * d];
            rmsnorm_backward_par(&dn1, &a.x_in, &lw.attention_norm, &a.rstd1, &mut dx_in, &mut lg.attention_norm, d);
            add_into(&mut dx_in, &dxmid);
            dx = dx_in;
        }

        // Embedding scatter: sequential, because two positions may hold the same identifier.
        for (r, &id) in b.input_ids.iter().enumerate() {
            let dst = &mut grads.token_embedding[id as usize * d..(id as usize + 1) * d];
            dst.iter_mut().zip(&dx[r * d..(r + 1) * d]).for_each(|(a, g)| *a += g);
        }
    }
}
