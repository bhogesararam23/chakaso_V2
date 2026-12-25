# Tech stack

This is the binding list of what Chakaso v2 is built with and where each kind of code goes. A change that
breaks a rule here either changes this document in the same commit, with an ADR, or is not merged
([ADR-0060](../decisions/ADR-0060-the-v2-roadmap-and-tech-stack-are-binding.md)). `tests/test_tech_stack.py`
enforces the parts a test can check.

## Languages and what each owns

| Language | Owns | Does not do |
| --- | --- | --- |
| C++17 | numerical inner loops behind `include/chakaso_kernels.h` (GEMM, attention, norms, optimiser step, loss) | threads, file I/O, model logic |
| Rust (edition 2021, MSRV 1.75) | the model, backward pass, training, tokenizer, KV cache, sampling, checkpoints, all parallelism, the CLI and the Python extension | experiment statistics, provenance |
| Python 3.11+ | the library, provenance, corpus preparation, experiment protocols and analyses, the application, the v1 PyTorch reference | per-token or per-element loops on the training or inference path |

## Rust dependencies

Direct dependencies, the whole list. Anything else needs a row here and a reason.

| Crate | Used for |
| --- | --- |
| `rayon` | the one thread pool |
| `serde`, `serde_json` | configurations, reports, file headers |
| `sha2` | artifact checksums and fingerprints |
| `unicode-general-category` | Python-compatible character classes in the tokenizer |
| `clap` | command-line parsing |
| `pyo3` | the Python extension |
| `cc` (build) | compiling the C++ kernels |

## Python dependencies

`import chakaso` needs nothing (ADR-0030, ADR-0034). `[train]` adds numpy, `[nn]` adds torch, `[dev]` adds pytest,
ruff and mypy. `maturin` builds the extension and `matplotlib` draws documentation charts; neither is a runtime
dependency.

## Fixed formats

| Thing | Format |
| --- | --- |
| Model | safetensors directory, v1 tensor names (ADR-0055) |
| Vocabulary | `chakaso-subword-vocabulary/1` JSON |
| Experiment | `experiments/EXXXX/record.md`, written before the run, with a protocol file |
| Precision | float32 is the reference; bf16 is opt-in (ADR-0059) |

## Required checks before a push

```bash
cargo test --release                                  # Rust and C++
python scripts/native_parity.py                       # native against v1's torch decoder
python -m pytest && python -m ruff check . && python -m ruff format --check .
```

## Hardware targets and order

CPU x86-64 (AVX2, AVX-512, AMX) is supported today. AArch64 builds with NEON but has not been run. CUDA comes
before HIP, and both join through the same `ck_*` interface (ADR-0058). No accelerator work starts without a
machine to test it on.
