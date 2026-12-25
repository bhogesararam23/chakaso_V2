//! A resumed run must still know the validation results from before it was interrupted, or "the best model" would
//! mean the best since the last restart and a worse model could overwrite a better one.
use chakaso_core::data::{pack, Document};
use chakaso_core::optim::{OptimConfig, Schedule};
use chakaso_core::train::{train, TrainConfig};
use chakaso_core::DecoderConfig;
use chakaso_tokenizer::Vocabulary;

#[test]
fn a_resumed_run_keeps_the_earlier_evaluations_and_best() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../experiments/E2620/vocabulary-4a47f0281c81a9e5.json");
    let vocab = Vocabulary::load(root).unwrap();
    let docs: Vec<Document> = (0..8)
        .map(|i| Document { name: format!("d{i}"), text: "The river ran past the old mill. ".repeat(20) })
        .collect();
    let model = DecoderConfig {
        vocab_size: 4096,
        context_length: 16,
        d_model: 16,
        num_layers: 1,
        num_heads: 2,
        feedforward_dim: 16,
        dropout: 0.0,
        tie_embeddings: true,
        initialization_std: 0.02,
        rope_theta: 10_000.0,
        num_kv_heads: None,
    };
    let cfg = TrainConfig {
        model,
        optim: OptimConfig {
            learning_rate: 1e-2,
            weight_decay: 0.01,
            warmup_steps: 1,
            max_steps: 6,
            schedule: Schedule::Cosine,
            decay_to: 0.1,
            gradient_clip_norm: 1.0,
            weight_decay_excludes_vectors: false,
        },
        batch_size: 2,
        grad_accum: 1,
        eval_every: 2,
        max_eval_batches: None,
        seed: 1,
        document_masking: false,
        log_every: 1,
        gemm_precision: "fp32".into(),
    };
    let data = pack(&docs, &vocab, 16, None).unwrap();
    let out = std::env::temp_dir().join(format!("chakaso-resume-{}", std::process::id()));
    let first = train(&cfg, &vocab, &data, &data, &out, false).unwrap();
    let again = train(&cfg, &vocab, &data, &data, &out, true).unwrap();
    std::fs::remove_dir_all(&out).ok();

    let best = |r: &chakaso_core::train::TrainReport| r.best_validation.clone().map(|e| (e.step, e.loss_nats));
    assert!(best(&first).is_some());
    assert_eq!(best(&again), best(&first));
    assert_eq!(again.evaluations.len(), first.evaluations.len());
    assert!(again.initial_validation.is_some());
}
