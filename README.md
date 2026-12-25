# Chakaso v2

Chakaso is a language-model research project that trains its own models from random initialization, on data it
can name and re-verify, and records what each trained model measurably does. Version 2 keeps everything version 1
built and moves the model's computation out of Python: the inner loops are C++, the model, training,
tokenizer and parallelism around them are Rust, and Python remains the library and research layer.

![A real recording: chakaso-rs training the small preset for 120 steps on this repository's Markdown](docs/assets/media/train.gif)

<sub>Recorded with `scripts/record_terminal.py` on the 4-vCPU development host, real time.
[MP4](docs/assets/media/train.mp4) · [asciicast](docs/assets/media/train.cast) ·
[how the clips were made](docs/assets/README.md)</sub>

> [!NOTE]
> No model in this repository writes usable text. The trained models range from 984 parameters to 3.4 million
> and were trained on narrow corpora. v2 changes how fast the model runs and what hardware it can target. It does not
> change what the model can do ([K-001](docs/agent/KNOWN_ISSUES.md)).

## Contents

- [What v2 adds](#what-v2-adds)
- [Quick start](#quick-start)
- [Results](#results)
- [How it is built](#how-it-is-built)
- [Using it from Python](#using-it-from-python)
- [Hardware](#hardware)
- [The research record](#the-research-record)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Contributing and license](#contributing-and-license)

## What v2 adds

| Area | What exists | Status |
| --- | --- | --- |
| Kernels | Blocked GEMM, causal attention (forward and backward), paged decode attention in float32 and int8, RMSNorm, GELU, rotary positions, fused cross-entropy, AdamW. C++17 behind one C header. | Implemented |
| Model and training | The v1 rotary decoder with a hand-written backward pass, AdamW with v1's schedules, document-boundary masking, resumable training. Rust, parallel with rayon. | Implemented |
| Tokenizer | Byte-level BPE fitting and encoding that give the same identifiers and vocabulary fingerprints as v1's Python tokenizer, and read and write v1's vocabulary files | Implemented |
| Inference | A fixed pool of 16-token KV-cache blocks, optional int8 storage, grouped-query attention, and v1's sampling rules with CPython's random number generator | Implemented |
| Model format | A safetensors directory under v1's tensor names, a converter from v1 checkpoints, standard-library readers in Python | Implemented |
| CPU support | One binary that picks AVX-512, AVX2 or a baseline build of the GEMM at run time, plus host detection | Implemented |
| bf16 on Intel AMX | Opt-in bfloat16 matrix multiplies with float32 accumulation (`--precision bf16`). Training 1.2 to 1.4 times faster; held-out loss within 0.0003 nats of float32 over 400 steps. | Implemented |
| Planning | A sourced catalog of 20 GPUs, CPUs, SoCs and memory parts, and a roofline planner over it | Implemented |
| GPU backends | CUDA first, then HIP for AMD, behind the same C interface | Planned |

The rows that reimplement v1 (kernels, model, tokenizer, inference, format) are checked against v1's own code.
From identical weights, the Rust model matches PyTorch's loss to about 1e-6 and every gradient to within 1.7e-6
relative. A seeded, sampled 40-token continuation is identical token for token, and the tokenizer produces the
same identifiers and the same vocabulary fingerprint as v1 ([PORTING.md](docs/v2/PORTING.md)).

## Quick start

You need Rust 1.75 or newer and a C++17 compiler. Python 3.11+ is only needed for the Python library and the
parity checks.

```bash
git clone https://github.com/bhogesararam23/chakaso_V2.git && cd chakaso_V2
cargo build --release              # builds target/release/chakaso-rs
cargo test --release               # kernels, tokenizer, gradient check, cache equivalence, planner

# train on any folder of text, then generate from the best checkpoint
./target/release/chakaso-rs train --corpus path/to/text --exts md,txt --preset small --steps 500 --out runs/r1
./target/release/chakaso-rs generate --model runs/r1/best --prompt "The model" --temperature 0.8 --top-k 50
```

![A real recording: greedy and sampled generation from the first native model](docs/assets/media/generate.gif)

<sub>The model from [the first native run](docs/v2/first-native-run.md), real time.
[MP4](docs/assets/media/generate.mp4) · [asciicast](docs/assets/media/generate.cast)</sub>

The full command reference, the Python extension build and the conversion of v1 checkpoints are in
[BUILDING.md](docs/v2/BUILDING.md).

## Results

All figures were measured on one 4-vCPU Intel Xeon (AVX-512, AMX) on 2026-12-25. The raw numbers are in
[`docs/v2/data`](docs/v2/data) and the charts are drawn from them by
[`scripts/make_doc_charts.py`](scripts/make_doc_charts.py).

![Training and held-out loss of the first native run](docs/assets/charts/training-curve.svg)

The first end-to-end native run trained a 3.0M-parameter decoder (two key/value heads) on this repository's
Markdown for 1,000 steps in 17.9 minutes. Held-out loss fell from 8.34 to 3.52 nats per token (1.48 bits per
character) and was still falling at the last step. This was a smoke test of the pipeline. No record was written
before it ran, so it is not an experiment result ([first-native-run.md](docs/v2/first-native-run.md)).

![Native speed divided by v1 speed for five workloads](docs/assets/charts/speed-vs-v1.svg)

The Rust tokenizer is 7.5 to 12.5 times faster than v1's Python one, and cached decoding beats PyTorch by 1.1 to
1.7 times. In float32, training and prefill are slower than PyTorch, which uses oneDNN. With `--precision bf16`
on a CPU with AMX, native training overtakes PyTorch's float32 speed. It is still slower than PyTorch's own bf16
mode, as the next chart shows. [PERFORMANCE.md](docs/v2/PERFORMANCE.md) has the tables, the profiling history and
the remaining work.

![Training throughput by precision, native and PyTorch](docs/assets/charts/training-throughput.svg)

![Single-thread GEMM throughput of the three CPU builds](docs/assets/charts/gemm-by-isa.svg)

## How it is built

```mermaid
flowchart TB
    subgraph PY["Python: library and research layer (src/chakaso)"]
        direction LR
        P1["experiments, provenance, analyses,<br/>runtime, retrieval, HTTP adapter"]
        P3["v1 PyTorch decoder<br/>(the parity reference)"]
    end
    subgraph RS["Rust (native/crates)"]
        direction LR
        R1["chakaso-py<br/>PyO3 extension"]
        R2["chakaso-cli<br/>chakaso-rs binary"]
        R3["chakaso-core<br/>model, backward pass, AdamW, trainer,<br/>paged KV cache, sampler, checkpoints, planner"]
        R4["chakaso-tokenizer<br/>BPE fit and encode"]
    end
    subgraph CPP["C++17 kernels (chakaso-kernels), single-threaded"]
        direction LR
        C1["GEMM: avx512, avx2 or generic,<br/>chosen at run time"]
        C2["attention, decode attention, norms,<br/>GELU, rotary, loss, AdamW"]
    end
    P1 --> R1
    R1 --> R3
    R2 --> R3
    R3 --> R4
    R3 -->|"C ABI through bounds-checked wrappers"| CPP
    P3 -. "scripts/native_parity.py compares" .-> R3
```

Models are stored as a `model.safetensors` file plus `vocabulary.json`, which both the Rust core and the Python
library read and write. The C++ kernels are single-threaded. Rust decides how work is split across cores, so there
is one thread pool and results do not depend on the thread count. Every pointer that reaches C++ comes from a bounds-checked Rust
wrapper. [ARCHITECTURE.md](docs/v2/ARCHITECTURE.md) walks through a training step, a decode step and the cache
layout, with diagrams. The decisions are recorded in ADR-0054 to ADR-0059.

## Using it from Python

The extension is built with maturin (`maturin build --release -m native/crates/chakaso-py/Cargo.toml`, then
`pip install` the wheel). Every call that computes releases the GIL.

```python
import json
from chakaso.native import bindings

native = bindings()  # raises NativeUnavailableError, never a silent fallback
tokenizer = native.Tokenizer.load("experiments/E2620/vocabulary-4a47f0281c81a9e5.json")
ids = tokenizer.encode_batch(["first document", "second document"])

model = native.Model.load("runs/r1/best")
result = json.loads(
    model.generate("The model", max_new_tokens=40, temperature=0.8, top_k=50, seed=1)
)
print(result["text"], result["finish_reason"], result["tokens_per_second"])
nats, positions = model.score("held-out text")
```

The v1 Python API (`chakaso.models.load_model`, the release contract, the HTTP adapter) is unchanged and
documented in [README-v1.md](README-v1.md).

## Hardware

![A real recording: host detection and the planner's GPU table](docs/assets/media/hardware.gif)

<sub>Real time. [MP4](docs/assets/media/hardware.mp4) · [asciicast](docs/assets/media/hardware.cast)</sub>

Generating text one token at a time is limited by memory bandwidth on every device studied, so the KV cache
was designed around bytes: grouped-query attention, an int8 option, and 16-token blocks that are contiguous per
head. `chakaso-rs hw` reports what the local CPU supports and which GEMM build was picked. `chakaso-rs kv-plan`
sizes a configuration against NVIDIA and AMD GPUs, a TPU, Apple SoCs, Intel, AMD and Arm server CPUs, and SK
hynix memory parts.

![Computed decode ceilings for a 0.87B-parameter configuration](docs/assets/charts/decode-ceilings.svg)

These are upper bounds computed from published peak bandwidth. They are not measurements, and that
configuration has not been trained. Lighter bars mark devices whose published figures disagree between sources.
The device study is [hardware-targets.md](docs/v2/hardware-targets.md) and the memory study is
[hardware-memory-plan.md](docs/v2/hardware-memory-plan.md).

## The research record

v2 inherits v1's research record unchanged. The repository holds 36 experiment records, from E2601 (a
984-parameter character model) to E2637 (grouped-query attention, the first run with the native trainer). Each one was written before its run and
reports what was measured, including the negative results. The best measured result is E2608's 3.4M-parameter
rotary decoder at 1.6865 bits per character on held-out public-domain prose. Its samples still repeat phrases,
which is why [MODEL_CARD.md](MODEL_CARD.md) withholds the "useful behaviour" level of the release gate.

v1's Python command line has 13 commands (`info`, `config`, `chat`, `retrieve`, `benchmark`, `experiment`,
`corpus`, `model`, `storage`, `capabilities`, `answers`, `sources`, `evidence`). They and the rest of the v1
workflow are described in [README-v1.md](README-v1.md) and [docs/training.md](docs/training.md).

## Repository layout

```text
native/crates/
  chakaso-kernels/   C++ kernels (cpp/, include/chakaso_kernels.h) and their safe Rust wrappers
  chakaso-tokenizer/ byte-level BPE, compatible with v1's vocabulary files
  chakaso-core/      model, backward pass, optimizer, trainer, KV cache, sampler, checkpoints, hardware planner
  chakaso-cli/       the chakaso-rs binary
  chakaso-py/        the chakaso_native Python extension
src/chakaso/         the v1 Python package, plus chakaso/native.py
tests/               v1's Python tests, plus tests for chakaso.native
configs/             TOML configuration, corpus catalogues, configs/hardware/devices.json
experiments/         the 36 experiment records
scripts/             analysis scripts, native_parity.py, convert_v1_checkpoint.py, chart and clip tools
docs/                decisions, research, data cards, v2/ (the native core), assets/ (charts and clips)
data/                corpora, checkpoints and runs: git-ignored, cited by digest
```

## Documentation

| Read this | For |
| --- | --- |
| [docs/v2/README.md](docs/v2/README.md) | The index of the v2 documents |
| [docs/v2/ROADMAP.md](docs/v2/ROADMAP.md) · [TECH_STACK.md](docs/v2/TECH_STACK.md) | The order of work, and the languages, dependencies and rules |
| [docs/v2/ARCHITECTURE.md](docs/v2/ARCHITECTURE.md) | How the native core is organised, with diagrams |
| [docs/v2/PORTING.md](docs/v2/PORTING.md) | What moved from v1, what stayed in Python, and how each move was verified |
| [docs/v2/BUILDING.md](docs/v2/BUILDING.md) | Building, every command, the Python extension, converting v1 checkpoints |
| [docs/v2/PERFORMANCE.md](docs/v2/PERFORMANCE.md) | Measured speed against PyTorch and what is left to do |
| [docs/v2/kv-cache.md](docs/v2/kv-cache.md) | The paged, int8-capable, grouped-query KV cache |
| [docs/v2/hardware-targets.md](docs/v2/hardware-targets.md) | NVIDIA, AMD, Intel, Arm, Apple and TPU targets and the backend phases |
| [docs/v2/hardware-memory-plan.md](docs/v2/hardware-memory-plan.md) | SK hynix memory parts and how the cache maps onto them |
| [README-v1.md](README-v1.md) | The v1 README, unchanged |
| [MODEL_CARD.md](MODEL_CARD.md) | The released v1 artifact and the release-gate level it earned |
| [docs/decisions/](docs/decisions/) | Architecture decision records, ADR-0001 to ADR-0060 |
| [docs/agent/CURRENT_STATE.md](docs/agent/CURRENT_STATE.md) | What exists right now, precisely |

## Contributing and license

Corrections, contradicting measurements and negative results are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md);
coding agents start at [AGENTS.md](AGENTS.md). A change to a kernel, the model, the sampler or the tokenizer is
done when `cargo test --release` and `python scripts/native_parity.py` both pass.

The code is licensed under Apache 2.0 ([LICENSE](LICENSE)). Model weights, tokenizers and datasets are not
published and are not covered by that license ([ADR-0004](docs/decisions/ADR-0004-apache-2.0-license.md)).
