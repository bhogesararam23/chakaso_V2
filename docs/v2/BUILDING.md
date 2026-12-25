# Building and using the native core

## Requirements

| Tool | Needed for | Version |
| --- | --- | --- |
| Rust and Cargo | everything native | 1.75 or newer (install with `rustup`) |
| A C++ compiler | the kernels | C++17: GCC 9+, Clang 10+ or MSVC 2019+. Cargo finds it through the `cc` crate. |
| Python | the library, the extension, the parity checks | 3.11 or newer |
| maturin | building the Python extension | 1.7 or newer |
| PyTorch | `scripts/native_parity.py` and the v1 model path | v1's `[nn]` extra (`torch>=2.6`) |

## Build and test

```bash
cargo build --release          # target/release/chakaso-rs
cargo test --release           # kernels, tokenizer, gradient check, cache equivalence, planner, bf16 AMX (21 tests)
```

By default the C++ files are compiled with `-O3 -march=native`, so loops are vectorized for the build machine. Set
`CHAKASO_PORTABLE=1` to build a binary you can copy to other machines of the same architecture:

```bash
CHAKASO_PORTABLE=1 cargo build --release
```

On x86-64 the matrix multiply is compiled three times (AVX-512, AVX2 with FMA, and the SSE2 baseline) in either
mode, and the fastest build the CPU supports is chosen when the program starts. A portable binary therefore still
uses AVX-512 on Xeon and EPYC servers. `CHAKASO_ISA=generic|avx2|avx512` forces one of them, for example to
measure them against each other. A CPU that lacks the requested instructions keeps the automatic choice. MSVC
builds contain only the baseline. On AArch64 there is a single build, using NEON.

## bf16 matrix multiplies on Intel AMX

On Xeons with AMX (Sapphire Rapids and later), the matrix multiplies can run with bfloat16 inputs and float32
accumulation, which made training about 1.3 times faster on the development host
([PERFORMANCE.md](PERFORMANCE.md), [ADR-0059](../decisions/ADR-0059-opt-in-bf16-matrix-multiplies-on-amx.md)). It is
off by default, because it changes results by bf16 rounding and float32 is what the parity check holds to v1.

```bash
chakaso-rs hw | grep -E 'bf16_amx_available|gemm_precision'   # can this machine run it?
chakaso-rs --precision bf16 train --corpus corpus/ --preset reference-gqa --out runs/bf16
CHAKASO_GEMM_PRECISION=bf16 chakaso-rs bench                    # the environment variable does the same
python scripts/bf16_accuracy.py                                 # loss and gradients against PyTorch fp32 and bf16
```

Weights, gradients, optimizer state, norms, softmax and attention stay float32. Only multiplies with at least 16
rows, 16 columns and 32 inner values use AMX. A request for bf16 on a machine without AMX, or where Linux refuses
tile state (kernels before 5.16), is an error. A training run records the precision in `train-config.json`,
`report.json` and the checkpoint metadata.

## The Python extension

```bash
pip install maturin
maturin build --release -m native/crates/chakaso-py/Cargo.toml -o dist/
pip install dist/chakaso_native-*.whl
python -c "from chakaso.native import bindings; print(bindings().build_info())"
```

`maturin develop --release -m native/crates/chakaso-py/Cargo.toml` also works inside a virtual environment.

| Python | What it does |
| --- | --- |
| `chakaso.native.bindings()` | Returns the `chakaso_native` module, or raises `NativeUnavailableError` with build instructions |
| `Tokenizer.load(path)`, `Tokenizer.from_json(text)` | Load a v1 or v2 vocabulary file (checksum verified) |
| `Tokenizer.train(texts, target_size, min_frequency=2, pre_tokenizer=...)` | Fit a vocabulary on all cores |
| `tokenizer.encode(text)`, `encode_batch(texts)`, `decode(ids)` | Encode and decode; `encode_batch` uses all cores |
| `tokenizer.size`, `fingerprint`, `pre_tokenizer`, `to_json()` | The vocabulary's identity and its file |
| `set_gemm_precision("bf16" or "fp32")`, `gemm_precision()` | Choose the matrix-multiply precision (bf16 needs AMX); returns False if it cannot run here |
| `Model.load(directory)` | Load and verify a model directory |
| `model.generate(prompt, max_new_tokens=64, temperature=0.0, top_k=None, top_p=None, repeat_penalty=1.0, seed=0, kv_dtype="f32", stop_sequences=[])` | Returns the generation record as JSON: text, token ids, finish reason, speed, cache size |
| `model.score(text)` | Returns `(sum of nats, scored positions)` |
| `model.describe()`, `model.tokenizer` | Configuration and metadata as JSON; the model's vocabulary |
| `host_info()`, `device_catalog()`, `build_info()` | CPU features and the selected GEMM build; the device catalog; compiler flags |

Every call that computes releases the GIL. `chakaso.native.read_safetensors`, `write_safetensors` and
`write_model_directory` need neither the extension nor numpy.

## Command reference

| Command | Purpose |
| --- | --- |
| `chakaso-rs tokenizer-train --input DIR --exts md,txt --vocab-size 4096 --output vocab.json` | Fit a byte-pair vocabulary in v1's file format |
| `chakaso-rs tokenizer-encode --vocab vocab.json --text-file FILE` | Print identifiers as JSON |
| `chakaso-rs train --corpus DIR --preset reference-gqa --steps 1000 --out runs/r1` | Train from random initialization (options below) |
| `chakaso-rs generate --model runs/r1/best --prompt TEXT` | Continue a prompt, streaming text to the terminal |
| `chakaso-rs score --model runs/r1/best --text-file FILE` | Mean next-token loss, bits per token and per character |
| `chakaso-rs describe --model runs/r1/best` | Configuration, parameter count, cache size per token, metadata |
| `chakaso-rs bench --preset reference --batch-size 32` | GEMM, training and decode throughput on this machine |
| `chakaso-rs kv-plan --preset reference-gqa --context 4096 --batch 8 --device gpu` | Memory and speed ceilings on catalogued devices |
| `chakaso-rs hw` | CPU vendor, vector and matrix extensions, cores, memory, selected GEMM build, whether bf16 AMX can run |
| `chakaso-rs debug-grads --model DIR --batch FILE --out FILE` | Write the loss and every gradient (used by the parity check) |

`--threads N` before the command limits the worker pool, for example `chakaso-rs --threads 2 train ...`.
`--precision bf16` before the command selects bf16 matrix multiplies on AMX (see above).

### Training options

`train` reads every file with the given extensions under `--corpus` (or the `"text"` field of each line of a
`.jsonl` file). It holds out whole documents by a digest of their names (`--validation-fraction`, default 0.1)
and fits a vocabulary on the training documents unless `--vocab` is given. It evaluates every `--eval-every` steps
and writes two model directories, `best/` and `final/`, the second with optimizer state. `--resume` continues from
`final/` and replays the batch order to the stored step, so an interrupted run sees the same batches as an
uninterrupted one.

| Option | Default | Meaning |
| --- | --- | --- |
| `--preset` | `reference` | `reference` (3.4M parameters, v1's E2608 configuration), `reference-gqa` (2 kv heads), `small` (1.1M, context 128) |
| `--model-config FILE` | none | A `DecoderConfig` JSON instead of a preset |
| `--steps`, `--batch-size`, `--grad-accum` | 2400, 32, 1 | Optimizer steps, sequences per micro-batch, micro-batches per step |
| `--lr`, `--warmup`, `--decay-to`, `--constant-schedule` | 6e-4, 200, 0.1, off | Peak rate, linear warmup steps, cosine floor as a fraction of the peak |
| `--weight-decay`, `--clip` | 0.01, 1.0 | AdamW decoupled decay; global gradient-norm limit |
| `--document-masking` | off | Attention cannot cross a document boundary inside a packed block |
| `--seed`, `--max-train-tokens`, `--max-eval-batches` | 7, all, all | Initialization and batch order; caps on data |

The run writes `train-log.jsonl` (one line per logged step and per evaluation), `train-config.json` and
`report.json` to `--out`.

### Generation options

`--max-new-tokens`, `--temperature` (0 means greedy), `--top-k`, `--top-p`, `--repeat-penalty`, `--seed`, and
`--kv f32|int8` for the cache type. `--json` prints the full record instead of streaming text. A run stops at the
token limit, at the document separator, or when the context is full.

## Converting a v1 checkpoint

```bash
python scripts/convert_v1_checkpoint.py data/experiments/E2608/decoder/E2608-decoder.pt dist/chakaso-base-v2
python scripts/convert_v1_checkpoint.py --self-check     # round-trips a checkpoint written by v1's own code
```

The converter loads the file with v1's loader, so v1's checksum and fingerprint checks run first. Only the
rotary decoder family converts. The older `transformer` family keeps its v1 format.

## Checking the port against v1

```bash
pip install -e ".[dev,train,nn]" --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/native_parity.py --work-dir data/parity --report data/parity/report.json
```

It prints `PARITY PASSED` and exits 0 when the loss, every gradient, a seeded sampled continuation, tokenizer
encoding and tokenizer fitting all match v1. CI runs it on every push.

## Profiling and documentation tools

| Command | Output |
| --- | --- |
| `CHAKASO_PROFILE=1 chakaso-rs bench` | Per-section timings of each forward pass |
| `cargo run --release -p chakaso-core --example profile` | Breakdown of a reference training step |
| `CHAKASO_ISA=avx2 cargo run --release -p chakaso-core --example gemm_single_thread` | Single-thread GEMM throughput of one build |
| `python scripts/bench_torch_reference.py [--bf16]` | The PyTorch side of PERFORMANCE.md, in float32 or bf16 autocast |
| `python scripts/bf16_accuracy.py` | One training step in bf16 against PyTorch float32 and PyTorch bf16 |
| `python scripts/make_doc_charts.py` | Redraws `docs/assets/charts/*.svg` from `docs/v2/data` |
| `python scripts/record_terminal.py --out STEM -- COMMAND` | Records a terminal session to `.cast`, `.gif` and `.mp4` |
