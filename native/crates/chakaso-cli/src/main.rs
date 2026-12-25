//! `chakaso-rs` — the native command line: tokenizer, training, generation, scoring, benchmarks and the
//! memory planner. Every subcommand is a thin handler over `chakaso-core` / `chakaso-tokenizer`, so the same
//! behaviour is reachable from Rust and, through `chakaso_native`, from Python (v1's AGENTS.md rule that no
//! model behaviour lives only in a CLI handler).

mod bench;
mod plan;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

use chakaso_core::checkpoint::{load_model, read_safetensors, write_safetensors};
use chakaso_core::data::{load_documents, pack, split};
use chakaso_core::hardware::{detect_host, Catalog};
use chakaso_core::kvcache::KvDtype;
use chakaso_core::optim::{OptimConfig, Schedule};
use chakaso_core::sample::GenerationParams;
use chakaso_core::train::{evaluate, train, TrainConfig};
use chakaso_core::{Batch, DecoderConfig, Weights};
use chakaso_tokenizer::{PreTokenizer, Vocabulary};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(name = "chakaso-rs", version, about = "Chakaso v2 native runtime")]
struct Cli {
    /// Worker threads (default: every core).
    #[arg(long, global = true)]
    threads: Option<usize>,
    /// Matrix-multiply precision: fp32 (default) or bf16 (bfloat16 inputs, float32 accumulation, Intel AMX only;
    /// ADR-0059). Applies to every command; `train` records it in its configuration, report and checkpoints.
    #[arg(long, global = true)]
    precision: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Rule {
    SpacePrefixed,
    WordRun,
}

#[derive(Clone, Copy, ValueEnum)]
enum Preset {
    /// E2608/E2636 arm A: 3,413,760 parameters, context 256, vocabulary 4096.
    Reference,
    /// The reference with 2 key/value heads (4x smaller KV cache).
    ReferenceGqa,
    /// A model that trains in minutes on a laptop: d=128, 4 layers, context 128.
    Small,
}

impl Preset {
    fn config(self, vocab: usize) -> DecoderConfig {
        let mut c = DecoderConfig::reference();
        c.vocab_size = vocab;
        match self {
            Preset::Reference => {}
            Preset::ReferenceGqa => c.num_kv_heads = Some(2),
            Preset::Small => {
                c.d_model = 128;
                c.num_heads = 4;
                c.num_kv_heads = Some(2);
                c.feedforward_dim = 384;
                c.context_length = 128;
            }
        }
        c
    }
}

#[derive(Subcommand)]
enum Command {
    /// Fit a byte-pair vocabulary (format-compatible with chakaso.training.subword).
    TokenizerTrain {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "md,txt")]
        exts: String,
        #[arg(long, default_value_t = 4096)]
        vocab_size: usize,
        #[arg(long, default_value_t = 2)]
        min_frequency: u32,
        #[arg(long, value_enum, default_value_t = Rule::SpacePrefixed)]
        pre_tokenizer: Rule,
        #[arg(long)]
        output: PathBuf,
    },
    /// Encode text and print identifiers (JSON).
    TokenizerEncode {
        #[arg(long)]
        vocab: PathBuf,
        #[arg(long, default_value = "")]
        text: String,
        /// Read the text from a file instead.
        #[arg(long)]
        text_file: Option<PathBuf>,
    },
    /// Train a decoder from random initialization.
    Train {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long, default_value = "md,txt")]
        exts: String,
        /// An existing vocabulary; otherwise one is fitted on the training split.
        #[arg(long)]
        vocab: Option<PathBuf>,
        #[arg(long, default_value_t = 4096)]
        vocab_size: usize,
        #[arg(long, value_enum, default_value_t = Preset::Reference)]
        preset: Preset,
        /// A DecoderConfig JSON overriding the preset.
        #[arg(long)]
        model_config: Option<PathBuf>,
        #[arg(long)]
        context: Option<usize>,
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
        #[arg(long, default_value_t = 1)]
        grad_accum: usize,
        #[arg(long, default_value_t = 2400)]
        steps: u64,
        #[arg(long, default_value_t = 6e-4)]
        lr: f32,
        #[arg(long, default_value_t = 0.01)]
        weight_decay: f32,
        #[arg(long, default_value_t = 200)]
        warmup: u64,
        #[arg(long, default_value_t = 0.1)]
        decay_to: f32,
        #[arg(long, default_value_t = 1.0)]
        clip: f32,
        #[arg(long)]
        constant_schedule: bool,
        #[arg(long, default_value_t = 400)]
        eval_every: u64,
        #[arg(long)]
        max_eval_batches: Option<usize>,
        #[arg(long, default_value_t = 0.1)]
        validation_fraction: f64,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long)]
        document_masking: bool,
        #[arg(long)]
        max_train_tokens: Option<usize>,
        #[arg(long, default_value_t = 10)]
        log_every: u64,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        resume: bool,
        /// A separate held-out set (a directory or .jsonl). With it, `--corpus` is not split: every document of it
        /// trains, in the order given.
        #[arg(long)]
        validation: Option<PathBuf>,
        /// Key/value heads, overriding the preset.
        #[arg(long)]
        kv_heads: Option<usize>,
    },
    /// Held-out loss and v1's bits per character of a model over documents packed as v1 packs them.
    Evaluate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long, default_value = "md,txt")]
        exts: String,
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
    },
    /// Continue a prompt with a trained model directory.
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f64,
        #[arg(long)]
        top_k: Option<usize>,
        #[arg(long)]
        top_p: Option<f64>,
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f64,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value = "f32")]
        kv: String,
        /// Print the result as JSON instead of streaming text.
        #[arg(long)]
        json: bool,
    },
    /// Mean next-token loss of a model over a text file.
    Score {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        text_file: PathBuf,
    },
    /// Facts about a model directory.
    Describe {
        #[arg(long)]
        model: PathBuf,
    },
    /// Measure kernels, training throughput and cached decoding on this machine.
    Bench {
        #[arg(long, value_enum, default_value_t = Preset::Reference)]
        preset: Preset,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 3)]
        train_steps: usize,
    },
    /// Weight and KV-cache bytes for a configuration, and its decode/prefill roofline on catalogued devices
    /// (NVIDIA and AMD GPUs, TPUs, Apple SoCs, Intel/AMD/Arm server CPUs, SK hynix memory parts).
    KvPlan {
        #[arg(long, value_enum, default_value_t = Preset::Reference)]
        preset: Preset,
        #[arg(long)]
        model_config: Option<PathBuf>,
        #[arg(long, default_value_t = 4096)]
        context: usize,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// Weight precision: f32, bf16, fp8 or int8.
        #[arg(long, default_value = "bf16")]
        weights: String,
        /// Cache precision: f32, bf16 or int8.
        #[arg(long, default_value = "int8")]
        kv: String,
        /// A device id, a kind (gpu, cpu, soc, accelerator, memory), a vendor, or "all".
        #[arg(long)]
        device: Option<String>,
        /// Another catalog in the configs/hardware/devices.json format.
        #[arg(long)]
        catalog: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// This machine as the kernels see it: CPU vendor and extensions (AVX-512, AMX, SVE...), cores, memory,
    /// and the GEMM build selected at run time.
    Hw,
    /// Parity hook: load a model directory and a batch (safetensors: input_ids, targets as F32), write
    /// `loss` and every gradient to `--out`. Used by scripts/native_parity.py against torch autograd.
    DebugGrads {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        batch: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

fn exts(s: &str) -> Vec<String> {
    s.split(',').map(|e| e.trim().trim_start_matches('.').to_string()).filter(|e| !e.is_empty()).collect()
}

/// Every training step allocates the same few hundred MiB of activations. glibc serves blocks above 128 KiB
/// with mmap and unmaps them on free, so each step paid page faults to get zeroed pages back: ~10% of a step
/// at the reference size (docs/v2/PERFORMANCE.md). Raising the mmap threshold to its 32 MiB ceiling and
/// disabling trimming keeps freed memory in the heap for the next step. (mimalloc was measured too and was
/// slower here.)
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn tune_allocator() {
    extern "C" {
        fn mallopt(param: std::os::raw::c_int, value: std::os::raw::c_int) -> std::os::raw::c_int;
    }
    const M_TRIM_THRESHOLD: std::os::raw::c_int = -1;
    const M_MMAP_THRESHOLD: std::os::raw::c_int = -3;
    unsafe {
        mallopt(M_MMAP_THRESHOLD, 32 * 1024 * 1024);
        mallopt(M_TRIM_THRESHOLD, i32::MAX);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn tune_allocator() {}

fn main() {
    tune_allocator();
    let cli = Cli::parse();
    if let Some(n) = cli.threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().expect("thread pool");
    }
    if let Some(p) = &cli.precision {
        if !chakaso_kernels::set_gemm_precision(p) {
            eprintln!("error: GEMM precision {p:?} cannot run here (bf16 needs AMX-BF16 and OS tile permission)");
            std::process::exit(1);
        }
    }
    if let Err(e) = run(cli.command) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(command: Command) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        Command::TokenizerTrain { input, exts: e, vocab_size, min_frequency, pre_tokenizer, output } => {
            let ex = exts(&e);
            let ex: Vec<&str> = ex.iter().map(String::as_str).collect();
            let docs = load_documents(&input, &ex)?;
            let texts: Vec<&str> = docs.iter().map(|d| d.text.as_str()).collect();
            let rule = match pre_tokenizer {
                Rule::SpacePrefixed => PreTokenizer::SpacePrefixed,
                Rule::WordRun => PreTokenizer::WordRun,
            };
            let began = std::time::Instant::now();
            let v = chakaso_tokenizer::train(&texts, vocab_size, min_frequency, rule)?;
            v.save(&output, false)?;
            println!(
                "{}",
                serde_json::json!({"vocab_size": v.size(), "fingerprint": v.fingerprint(), "documents": docs.len(), "seconds": began.elapsed().as_secs_f64()})
            );
        }
        Command::TokenizerEncode { vocab, text, text_file } => {
            let v = Vocabulary::load(vocab)?;
            let text = match text_file {
                Some(p) => std::fs::read_to_string(p)?,
                None => text,
            };
            println!("{}", serde_json::to_string(&v.encode(&text))?);
        }
        Command::Train {
            corpus,
            exts: e,
            vocab,
            vocab_size,
            preset,
            model_config,
            context,
            batch_size,
            grad_accum,
            steps,
            lr,
            weight_decay,
            warmup,
            decay_to,
            clip,
            constant_schedule,
            eval_every,
            max_eval_batches,
            validation_fraction,
            seed,
            document_masking,
            max_train_tokens,
            log_every,
            out,
            resume,
            validation,
            kv_heads,
        } => {
            let ex = exts(&e);
            let ex: Vec<&str> = ex.iter().map(String::as_str).collect();
            let docs = load_documents(&corpus, &ex)?;
            let (train_docs, val_docs) = match &validation {
                Some(path) => (docs, load_documents(path, &ex)?),
                None => split(docs, validation_fraction, seed),
            };
            eprintln!("{} training document(s), {} held out", train_docs.len(), val_docs.len());
            std::fs::create_dir_all(&out)?;
            let v = match vocab {
                Some(p) => Vocabulary::load(p)?,
                None => {
                    let path = out.join("vocabulary.json");
                    if path.exists() {
                        Vocabulary::load(&path)?
                    } else {
                        let texts: Vec<&str> = train_docs.iter().map(|d| d.text.as_str()).collect();
                        let began = std::time::Instant::now();
                        let v = chakaso_tokenizer::train(&texts, vocab_size, 2, PreTokenizer::SpacePrefixed)?;
                        eprintln!(
                            "fitted vocabulary {} ({} ids) on the training split in {:.1}s",
                            v.fingerprint(),
                            v.size(),
                            began.elapsed().as_secs_f64()
                        );
                        v.save(&path, false)?;
                        v
                    }
                }
            };
            let mut model = match model_config {
                Some(p) => DecoderConfig::from_json(&std::fs::read_to_string(p)?)?,
                None => preset.config(v.size()),
            };
            if let Some(c) = context {
                model.context_length = c;
            }
            if let Some(k) = kv_heads {
                model.num_kv_heads = Some(k);
            }
            let train_pack = pack(&train_docs, &v, model.context_length, max_train_tokens)?;
            let val_pack = pack(&val_docs, &v, model.context_length, None)?;
            eprintln!(
                "packed {} training example(s) ({} tokens), {} validation example(s); {} parameters",
                train_pack.examples,
                train_pack.tokens,
                val_pack.examples,
                model.parameter_count()
            );
            let cfg = TrainConfig {
                model,
                optim: OptimConfig {
                    learning_rate: lr,
                    weight_decay,
                    warmup_steps: warmup.min(steps),
                    max_steps: steps,
                    schedule: if constant_schedule { Schedule::Constant } else { Schedule::Cosine },
                    decay_to,
                    gradient_clip_norm: clip,
                    weight_decay_excludes_vectors: false,
                },
                batch_size,
                grad_accum,
                eval_every,
                max_eval_batches,
                seed,
                document_masking,
                log_every,
                gemm_precision: chakaso_kernels::gemm_precision().replace("-amx", ""),
            };
            let report = train(&cfg, &v, &train_pack, &val_pack, &out, resume)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Generate {
            model,
            prompt,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            kv,
            json,
        } => {
            let dir = load_model(&model)?;
            let params = GenerationParams {
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                repeat_penalty,
                seed,
                ..Default::default()
            };
            let mut stdout = std::io::stdout();
            if !json {
                print!("{prompt}");
            }
            let g = dir.model.generate(&dir.vocabulary, &prompt, &params, KvDtype::parse(&kv)?, &mut |piece| {
                if !json {
                    print!("{piece}");
                    let _ = stdout.flush();
                }
                true
            })?;
            if json {
                println!("{}", serde_json::to_string_pretty(&g)?);
            } else {
                println!();
                eprintln!(
                    "[{} tokens, {}, {:.1} tok/s, kv cache {} KiB]",
                    g.token_ids.len(),
                    g.finish_reason,
                    g.tokens_per_second,
                    g.kv_cache_bytes / 1024
                );
            }
        }
        Command::Evaluate { model, data, exts: e, batch_size } => {
            let dir = load_model(&model)?;
            let ex = exts(&e);
            let ex: Vec<&str> = ex.iter().map(String::as_str).collect();
            let docs = load_documents(&data, &ex)?;
            let packed = pack(&docs, &dir.vocabulary, dir.model.config.context_length, None)?;
            let report = evaluate(&dir.model, &dir.vocabulary, &packed, batch_size, None, 0)?;
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "documents": docs.len(), "loss_nats": report.loss_nats, "bits_per_character": report.bits_per_character,
                    "positions": report.positions, "characters": report.characters,
                }))?
            );
        }
        Command::Score { model, text_file } => {
            let dir = load_model(&model)?;
            let text = std::fs::read_to_string(text_file)?;
            let ids = dir.vocabulary.encode(&text);
            let (nats, n) = dir.model.score_ids(&ids)?;
            let loss = nats / n as f64;
            let bpt = loss / std::f64::consts::LN_2;
            println!(
                "{}",
                serde_json::json!({"loss_nats": loss, "bits_per_token": bpt, "bits_per_character": bpt * n as f64 / text.chars().count() as f64, "positions": n})
            );
        }
        Command::Describe { model } => {
            let dir = load_model(&model)?;
            let c = &dir.model.config;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "config": c, "parameter_count": c.parameter_count(), "kv_bytes_per_token_f32": c.kv_bytes_per_token(4.0),
                    "kv_bytes_per_token_int8": c.kv_bytes_per_token(1.0), "tokenizer_fingerprint": dir.vocabulary.fingerprint(),
                    "metadata": dir.metadata.iter().filter(|(k, _)| k.as_str() != "config").collect::<BTreeMap<_, _>>(),
                    "kernels": chakaso_kernels::build_info(),
                }))?
            );
        }
        Command::Bench { preset, batch_size, train_steps } => bench::run(preset.config(4096), batch_size, train_steps)?,
        Command::KvPlan { preset, model_config, context, batch, weights, kv, device, catalog, json } => {
            let c = match model_config {
                Some(p) => DecoderConfig::from_json(&std::fs::read_to_string(p)?)?,
                None => preset.config(4096),
            };
            let catalog = match catalog {
                Some(p) => Catalog::from_json(&std::fs::read_to_string(p)?)?,
                None => Catalog::builtin(),
            };
            plan::print(
                &c,
                &catalog,
                &plan::PlanArgs { context, batch, weights: &weights, kv: &kv, device: device.as_deref(), json },
            )?;
        }
        Command::Hw => println!("{}", serde_json::to_string_pretty(&detect_host())?),
        Command::DebugGrads { model, batch, out } => {
            let dir = load_model(&model)?;
            let st = read_safetensors(&batch)?;
            let get = |n: &str| st.tensors.get(n).cloned().ok_or_else(|| format!("batch file lacks {n}"));
            let (shape, ids) = get("input_ids")?;
            let (_, tg) = get("targets")?;
            let ids: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
            let tg: Vec<i64> = tg.iter().map(|&x| x as i64).collect();
            let segments = st.tensors.get("segment_ids").map(|(_, s)| s.iter().map(|&x| x as i32).collect::<Vec<_>>());
            let mut grads = Weights::zeros(&dir.model.config);
            let o = dir.model.forward_backward(
                &Batch {
                    input_ids: &ids,
                    targets: &tg,
                    segments: segments.as_deref(),
                    batch: shape[0],
                    length: shape[1],
                },
                &mut grads,
                1.0,
            )?;
            let loss = [o.loss as f32];
            let specs = Weights::specs(&dir.model.config);
            let mut tensors: Vec<(String, Vec<usize>, &[f32])> = vec![("loss".into(), vec![1], &loss[..])];
            for (s, t) in specs.iter().zip(grads.tensors()) {
                tensors.push((s.name.clone(), s.shape.clone(), t.as_slice()));
            }
            write_safetensors(&out, &tensors, &BTreeMap::new())?;
            println!("{}", serde_json::json!({"loss": o.loss}));
        }
    }
    Ok(())
}
