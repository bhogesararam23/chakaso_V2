//! The training loop: `chakaso.training.nn_training.train_transformer`'s shape, in Rust.
//!
//! Per step: zero gradients, accumulate `grad_accum` micro-batches (each scaled by 1/grad_accum), clip
//! to `gradient_clip_norm`, one AdamW update at the scheduled rate for that step index. Validation at every
//! `eval_every` steps and at the end, over the whole held-out pack (or `max_eval_batches`). The best
//! validation model and the last model are written as model directories; the last also carries optimizer
//! state, and `resume` continues from it by replaying the batch order to the stored step, so an
//! interrupted run and an uninterrupted one see the same batches.
//!
//! Everything a run did is in `report.json` and `train-log.jsonl` in its output directory.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use chakaso_tokenizer::Vocabulary;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::checkpoint::{load_model, load_optimizer, save_model, save_optimizer};
use crate::config::DecoderConfig;
use crate::data::{gather, Batcher, Packed};
use crate::error::{CoreError, Result};
use crate::model::{Batch, Decoder};
use crate::optim::{AdamW, OptimConfig};
use crate::weights::Weights;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainConfig {
    pub model: DecoderConfig,
    pub optim: OptimConfig,
    pub batch_size: usize,
    pub grad_accum: usize,
    pub eval_every: u64,
    pub max_eval_batches: Option<usize>,
    pub seed: u64,
    pub document_masking: bool,
    pub log_every: u64,
    /// "fp32" (default, bit-compatible with v1's numerics up to summation order) or "bf16" (AMX, ADR-0059).
    #[serde(default = "default_precision")]
    pub gemm_precision: String,
}

fn default_precision() -> String {
    "fp32".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Evaluation {
    pub step: u64,
    pub loss_nats: f64,
    pub bits_per_token: f64,
    pub bits_per_character: f64,
    pub positions: usize,
    /// Characters the scored targets decode to: the denominator of `bits_per_character`.
    pub characters: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct TrainReport {
    pub steps: u64,
    pub parameter_count: usize,
    pub threads: usize,
    pub kernels: String,
    /// The precision the matrix multiplies actually ran in: "fp32" or "bf16-amx".
    pub gemm_precision: String,
    pub seconds: f64,
    pub tokens_per_second: f64,
    pub train_examples: usize,
    pub validation_examples: usize,
    pub initial_validation: Option<Evaluation>,
    pub best_validation: Option<Evaluation>,
    pub final_validation: Option<Evaluation>,
    pub evaluations: Vec<Evaluation>,
    pub final_train_loss: f64,
}

/// Mean loss over every packed example, and bits per character as v1 defines it
/// (`model_metrics.metrics_from_scores`): total nats over the number of characters the scored **target**
/// identifiers decode to, separators decoding to nothing.
pub fn evaluate(
    model: &Decoder,
    vocab: &Vocabulary,
    val: &Packed,
    batch_size: usize,
    max_batches: Option<usize>,
    step: u64,
) -> Result<Evaluation> {
    let t = val.context;
    let (mut sum, mut n) = (0.0f64, 0usize);
    let total = val.examples.div_ceil(batch_size);
    let limit = max_batches.map_or(total, |m| m.min(total));
    let mut scored: Vec<u32> = Vec::new();
    for b in 0..limit {
        let idx: Vec<usize> = (b * batch_size..((b + 1) * batch_size).min(val.examples)).collect();
        let (i, tg, _) = gather(val, &idx);
        let out =
            model.evaluate(&Batch { input_ids: &i, targets: &tg, segments: None, batch: idx.len(), length: t })?;
        sum += out.loss_sum;
        n += out.scored;
        scored.extend(tg.iter().filter(|&&x| x >= 0).map(|&x| x as u32));
    }
    let loss = sum / n.max(1) as f64;
    let characters = vocab.decode(&scored)?.chars().count();
    if characters == 0 {
        return Err(CoreError::Data("the scored targets decode to no characters".into()));
    }
    Ok(Evaluation {
        step,
        loss_nats: loss,
        bits_per_token: loss / std::f64::consts::LN_2,
        bits_per_character: sum / std::f64::consts::LN_2 / characters as f64,
        positions: n,
        characters,
    })
}

fn log_line(path: &Path, value: &serde_json::Value) -> Result<()> {
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{value}")?;
    Ok(())
}

/// The evaluations a run has logged up to `step`, the one its checkpoint holds. A step evaluated twice (an
/// interruption between logging and checkpointing) is kept once, as last written.
fn logged_evaluations(log_path: &Path, step: u64) -> Result<Vec<Evaluation>> {
    let text = std::fs::read_to_string(log_path).unwrap_or_default();
    let mut by_step = BTreeMap::new();
    for line in text.lines() {
        // A line cut short by the interruption is not an evaluation.
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else { continue };
        let Some(entry) = value.get("evaluation") else { continue };
        let e: Evaluation = serde_json::from_value(entry.clone())
            .map_err(|error| CoreError::Data(format!("unreadable evaluation in the training log: {error}")))?;
        if e.step <= step {
            by_step.insert(e.step, e);
        }
    }
    Ok(by_step.into_values().collect())
}

pub fn train(
    cfg: &TrainConfig,
    vocab: &Vocabulary,
    train_data: &Packed,
    val: &Packed,
    out: &Path,
    resume: bool,
) -> Result<TrainReport> {
    cfg.model.validate()?;
    if vocab.size() > cfg.model.vocab_size {
        return Err(CoreError::Config(format!(
            "vocabulary ({}) exceeds the embedding table ({})",
            vocab.size(),
            cfg.model.vocab_size
        )));
    }
    if train_data.context != cfg.model.context_length || val.context != cfg.model.context_length {
        return Err(CoreError::Config("packed context differs from the model's context_length".into()));
    }
    if !chakaso_kernels::set_gemm_precision(&cfg.gemm_precision) {
        return Err(CoreError::Config(format!(
            "GEMM precision {:?} cannot run here (bf16 needs AMX-BF16 and OS tile permission)",
            cfg.gemm_precision
        )));
    }
    std::fs::create_dir_all(out)?;
    let final_dir: PathBuf = out.join("final");
    let best_dir: PathBuf = out.join("best");
    let log_path = out.join("train-log.jsonl");

    let mut model = Decoder::new(cfg.model.clone(), cfg.seed)?;
    let mut opt = AdamW::new(&cfg.model, cfg.optim.clone());
    if resume && final_dir.join("optimizer.safetensors").exists() {
        let dir = load_model(&final_dir)?;
        if dir.model.config != cfg.model {
            return Err(CoreError::Config("the checkpoint to resume was trained with a different architecture".into()));
        }
        model = dir.model;
        load_optimizer(&final_dir, &cfg.model, &mut opt)?;
        eprintln!("resuming at step {}", opt.step);
    } else {
        std::fs::write(&log_path, "")?;
    }
    std::fs::write(out.join("train-config.json"), serde_json::to_string_pretty(cfg).expect("serializable"))?;

    let t = cfg.model.context_length;
    let mut batcher = Batcher::new(train_data.examples, cfg.batch_size, cfg.seed);
    for _ in 0..opt.step * cfg.grad_accum as u64 {
        batcher.next_batch();
    }
    let mut grads = Weights::zeros(&cfg.model);
    // A resumed run takes its earlier evaluations from the log, so that "best" still means best of the whole run.
    let mut evaluations = if opt.step > 0 { logged_evaluations(&log_path, opt.step)? } else { Vec::new() };
    let initial = if opt.step == 0 {
        Some(evaluate(&model, vocab, val, cfg.batch_size, cfg.max_eval_batches, 0)?)
    } else {
        evaluations.iter().find(|e| e.step == 0).cloned()
    };
    if let Some(e) = initial.as_ref().filter(|_| opt.step == 0) {
        eprintln!("step 0: validation {:.4} nats/token, {:.4} bits/char", e.loss_nats, e.bits_per_character);
        log_line(&log_path, &json!({"evaluation": e}))?;
        evaluations.push(e.clone());
    }
    let mut best: Option<Evaluation> =
        evaluations.iter().filter(|e| e.step > 0).min_by(|a, b| a.loss_nats.total_cmp(&b.loss_nats)).cloned();
    let began = Instant::now();
    let start_step = opt.step;
    let mut last_loss = f64::NAN;
    let tokens_per_step = cfg.batch_size * cfg.grad_accum * t;
    let mut extra = BTreeMap::new();
    extra.insert("trainer".into(), "chakaso-rs".into());
    extra.insert("gemm_precision".into(), chakaso_kernels::gemm_precision());

    while opt.step < cfg.optim.max_steps {
        let step = opt.step;
        let step_began = Instant::now();
        grads.fill(0.0);
        let mut loss = 0.0;
        for _ in 0..cfg.grad_accum {
            let idx = batcher.next_batch();
            let (i, tg, sg) = gather(train_data, &idx);
            let batch = Batch {
                input_ids: &i,
                targets: &tg,
                segments: cfg.document_masking.then_some(&sg[..]),
                batch: idx.len(),
                length: t,
            };
            loss +=
                model.forward_backward(&batch, &mut grads, 1.0 / cfg.grad_accum as f32)?.loss / cfg.grad_accum as f64;
        }
        if !loss.is_finite() {
            return Err(CoreError::Data(format!("loss became non-finite at step {step}")));
        }
        let lr = cfg.optim.learning_rate_at(step);
        let norm = opt.step(&mut model.weights, &mut grads, lr);
        last_loss = loss;
        let secs = step_began.elapsed().as_secs_f64();
        if opt.step % cfg.log_every.max(1) == 0 || opt.step == 1 {
            let tps = tokens_per_step as f64 / secs;
            eprintln!("step {:>5}  loss {loss:.4}  lr {lr:.2e}  |g| {norm:.3}  {tps:.0} tok/s", opt.step);
            log_line(
                &log_path,
                &json!({"step": opt.step, "loss": loss, "learning_rate": lr, "grad_norm": norm, "tokens_per_second": tps, "epoch": batcher.epoch()}),
            )?;
        }
        if opt.step % cfg.eval_every.max(1) == 0 || opt.step == cfg.optim.max_steps {
            let e = evaluate(&model, vocab, val, cfg.batch_size, cfg.max_eval_batches, opt.step)?;
            eprintln!(
                "step {}: validation {:.4} nats/token, {:.4} bits/char",
                opt.step, e.loss_nats, e.bits_per_character
            );
            log_line(&log_path, &json!({"evaluation": e}))?;
            if best.as_ref().is_none_or(|b| e.loss_nats < b.loss_nats) {
                save_model(&best_dir, &model, vocab, opt.step, &extra)?;
                best = Some(e.clone());
            }
            evaluations.push(e);
            save_model(&final_dir, &model, vocab, opt.step, &extra)?;
            save_optimizer(&final_dir, &cfg.model, &opt)?;
        }
    }
    let seconds = began.elapsed().as_secs_f64();
    let steps_run = opt.step - start_step;
    let report = TrainReport {
        steps: opt.step,
        parameter_count: cfg.model.parameter_count(),
        threads: rayon::current_num_threads(),
        kernels: chakaso_kernels::build_info(),
        gemm_precision: chakaso_kernels::gemm_precision(),
        seconds,
        tokens_per_second: (steps_run as usize * tokens_per_step) as f64 / seconds.max(1e-9),
        train_examples: train_data.examples,
        validation_examples: val.examples,
        initial_validation: initial,
        final_validation: evaluations.last().cloned(),
        best_validation: best,
        evaluations,
        final_train_loss: last_loss,
    };
    std::fs::write(out.join("report.json"), serde_json::to_string_pretty(&report).expect("serializable"))?;
    Ok(report)
}
