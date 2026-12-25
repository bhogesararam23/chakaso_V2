# Porting v1 to v2

Chakaso v2 started from Chakaso v1 (`bhogesararam23/chakaso` at `c8323ab`), imported unchanged as this
repository's first content commit. The model's computation was then rewritten in C++ and Rust. Python remains
the library and research layer. Nothing in the original repository was modified, and nothing from v1's tree was
deleted here.

This document lists what moved, what stayed in Python, and how each move was checked against v1's own code.

## Where the new code is

```text
Cargo.toml                         Rust workspace
native/crates/chakaso-kernels/     C++17 kernels (cpp/, include/chakaso_kernels.h) and safe Rust wrappers.
                                   cpp/gemm_kernel.inc is compiled once per instruction set
                                   (gemm_avx512.cpp, gemm_avx2.cpp, gemm_generic.cpp); gemm.cpp dispatches.
native/crates/chakaso-tokenizer/   byte-level BPE: pre-tokenizers, fitting, encoding, v1's file format
native/crates/chakaso-core/        configuration, weights, forward and backward, AdamW, trainer, paged KV cache,
                                   inference, sampler, safetensors checkpoints, packing, hardware planner
native/crates/chakaso-cli/         the chakaso-rs binary
native/crates/chakaso-py/          the chakaso_native extension (PyO3, built with maturin)
src/chakaso/native.py              Python side: model-directory I/O (standard library only) and bindings()
configs/hardware/devices.json      the device catalog read by the planner
scripts/native_parity.py           v1's torch model against the native one: loss, gradients, sampling, tokenizer
scripts/convert_v1_checkpoint.py   v1 decoder checkpoint (.pt) to a v2 model directory
```

[ARCHITECTURE.md](ARCHITECTURE.md) explains how these pieces fit together.

## Module map

| v1 (Python) | v2 | Status |
| --- | --- | --- |
| `training/decoder.py`: `DecoderConfig` | `chakaso-core/config.rs`, plus the optional `num_kv_heads` | Implemented. Same parameter count (3,413,760 at the reference size). |
| `training/decoder.py`: `ChakasoDecoder.forward` (RMSNorm, rotary positions, attention with causal, padding and document masks, GELU, tied head, cross-entropy) | `chakaso-core/model.rs` and the kernels | Implemented |
| torch autograd | the hand-written backward pass in `model.rs` | Implemented. Checked by finite differences and against torch. |
| `training/decoder.py`: `KeyValueCache` | `chakaso-core/kvcache.rs`: block pool, int8 option, grouped-query attention | Implemented and redesigned ([kv-cache.md](kv-cache.md)) |
| `training/nn_training.py`: AdamW (betas 0.9 and 0.999, epsilon 1e-8), warmup with constant or cosine schedule, gradient clipping, `weight_decay_excludes_vectors` | `chakaso-core/optim.rs` and `ck_adamw` | Implemented |
| `training/nn_training.py`: `train_transformer` (loop, evaluation, best and final checkpoints, resume) | `chakaso-core/train.rs` | Implemented, without curve rungs or the seed-study coupling |
| `training/packing.py`: `pack_units` | `chakaso-core/data.rs`: `pack` | Implemented with the same block rule. The held-out split is by document name digest. |
| `training/subword.py`: both pre-tokenizers, fitting, encoding, decoding, incremental decoding, checksum, fingerprint | `chakaso-tokenizer` | Implemented. Files and identifiers are identical. |
| `models/decoding.py`: `TokenSelector`, `truncate_prompt`; the generation loop in `models/nntransformer.py` | `chakaso-core/sample.rs` and `infer.rs` | Implemented. CPython's Mersenne Twister is ported so seeded draws match. |
| `training/nn_checkpoint.py` (`torch.save` files) | `chakaso-core/checkpoint.rs` (safetensors directory) and `scripts/convert_v1_checkpoint.py` | Implemented for the decoder family |
| none | `chakaso-core/hardware.rs`: host detection, device catalog, roofline planner; runtime GEMM dispatch in the kernels | Implemented ([hardware-targets.md](hardware-targets.md)) |
| none (torch's `autocast` plays this role in v1) | `chakaso-kernels/cpp/gemm_amx.cpp` and the AMX path in `par.rs`: opt-in bf16 matrix multiplies | Implemented ([ADR-0059](../decisions/ADR-0059-opt-in-bf16-matrix-multiplies-on-amx.md)) |
| `training/transformer.py` (learned positions, `nn.TransformerEncoderLayer`) | not ported | Stays in v1. Its records (E2605 to E2607) keep their format and runtime. |
| `training/model.py`, `tokenizer.py`, `loop.py` (the 984-parameter character model) | not ported | Stays in v1 |
| corpus manifests, snapshots, catalogue, archive, acquisition | not ported | Stays in Python by decision ([ADR-0057](../decisions/ADR-0057-what-stays-in-python.md)) |
| experiment protocols, seed studies, paired statistics, analyses, probes, generation evaluation | not ported | Stays in Python by decision |
| runtime, retrieval, evidence, grounding, correction, answers, HTTP adapter, CLI | not ported | Stays in Python by decision |

## How each move was checked

All checks ran on 2026-12-25 on Linux x86-64 (4 vCPU Xeon with AVX-512), PyTorch 2.16.0+cpu and Python 3.13.

### Against v1's own code

`scripts/native_parity.py` imports and runs v1's `ChakasoDecoder`, `KeyValueCache`, `TokenSelector` and
`SubwordVocabulary`. It does not restate them. The model is the reference configuration with torch-initialized
weights, written to a v2 model directory and loaded by both sides. The full output is committed as
[parity-report-2026-12-25.json](parity-report-2026-12-25.json).

| Check | Result |
| --- | --- |
| Loss on a 4 x 128 batch with padded targets | torch 8.378757, native 8.378756 (difference 9.5e-7) |
| Every gradient tensor, same batch | worst relative max-difference 1.6e-6 (`blocks.2.attention.query.weight`) |
| Same, with document-boundary masking | loss difference 9.5e-7, worst gradient 1.7e-6 |
| 40-token sampled continuation (temperature 0.8, top-k 50, seed 3), v1's cache against v2's paged cache | identical, 40 of 40 tokens |
| E2620 vocabulary encoding 868,420 characters of this repository's docs (342,865 tokens) | identical |
| Fitting a 1,024-identifier vocabulary on the same text | identical fingerprint (`22f63045e60ab185`) |
| The committed vocabularies of E2620 and E2612 | load, pass their checksums, keep their fingerprints |

### Against arithmetic

`tests/gradcheck.rs` compares the backward pass with central finite differences for every tensor family, once with
multi-head attention and a tied head, once with grouped-query attention, an untied head and document masking. The
kernel tests compare every GEMM build the CPU can run against a float64 reference, for all four transpose
combinations on ragged shapes.

### Against itself

`tests/cache_equivalence.rs` checks that cached inference equals the training forward pass. A v1 checkpoint
written by v1's `save_artifact`, converted and scored natively, gives the torch loss to 1e-6
(`convert_v1_checkpoint.py --self-check`: 8.319398 against 8.319399).

### The rest of the repository

v1's Python test suite, run with the `[dev,train,nn]` extras, passes: 2,895 passed and 2 skipped (v1's 2,889 plus
6 tests for `chakaso.native`). Two hygiene tests failed when the `native` CI job was added. They pin the set of
CI jobs and require each job to be described, and they were updated to name the new job. `ruff format --check`,
`ruff check` and the model-path type check (175 files) are clean. `mypy src` reports one error inside numpy 2.5's
stubs, because torch installed numpy 2.5 in this environment while v1 pins `<2.5`. GitHub Actions runs all of this
on every push, including a Windows job for the Python suite.

## What differs from v1, and why that is acceptable

* Initialization and batch order use the native random number generator (`SplitMix64`), not torch's. A v2 run at
  seed 7 is therefore not a replay of a v1 run at seed 7. Equivalence is established by loading the same
  weights into both. A v1 experiment is reproduced with v1's code, which is still in this repository.
* Float32 additions happen in a different order from oneDNN's. That accounts for the differences around 1e-6
  above.
* Softmax and cross-entropy use a polynomial `exp` with relative error below 2e-7. Its effect is included in the
  differences above.
* v1's sampler sums weights with `math.fsum`. The port uses a compensated sum. The 40-of-40 sampling match
  includes this difference.
* `chakaso-rs score` uses windows that overlap by one token, so every position is scored. v1 packs
  non-overlapping `context + 1` blocks and drops the tail.
* Dropout other than 0 is refused. Every measured v1 run used 0.

## What has not been verified

* No trained v1 checkpoint was converted. The trained artifacts live in `data/` on the owner's machine and are
  not in Git. The converter was verified on a checkpoint written by v1's own `save_artifact`.
* The native crates have been built and tested on Linux only. They contain no platform-specific code except the
  glibc allocator tuning in `chakaso-rs`, which is compiled out elsewhere. MSVC builds get only the baseline GEMM.
