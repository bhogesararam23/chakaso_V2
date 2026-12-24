# Porting Chakaso v1 to v2: what moved, what stayed, and how each move was checked

Chakaso v2 is Chakaso v1 (bhogesararam23/chakaso at `c8323ab`, imported unchanged as this repository's first
content commit) plus a native core. The model's computation moved from Python and PyTorch to **C++ kernels**
with **Rust** around them. Python stays the library and research layer. Nothing in the original repository was
modified, and nothing in v1's tree here was deleted.

Decisions: [ADR-0054](../decisions/ADR-0054-native-core-rust-and-cpp.md) (languages),
[ADR-0055](../decisions/ADR-0055-safetensors-model-directory.md) (model format),
[ADR-0056](../decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md) (KV cache),
[ADR-0057](../decisions/ADR-0057-what-stays-in-python.md) (the Python boundary).

## Layout

```text
Cargo.toml                         workspace
native/crates/chakaso-kernels/     C++17 kernels (cpp/, include/chakaso_kernels.h) + safe Rust wrappers;
                                   cpp/gemm_kernel.inc built per ISA (gemm_avx512/avx2/generic.cpp), gemm.cpp dispatches
configs/hardware/devices.json      the device catalog the planner reads (GPUs, CPUs, SoCs, TPUs, memory parts)
native/crates/chakaso-tokenizer/   byte-level BPE: pre-tokenizers, fitting, encoding, the v1 artifact format
native/crates/chakaso-core/        config, weights, forward/backward, AdamW, paged KV cache, inference,
                                   sampling, safetensors checkpoints, packing, the training loop
native/crates/chakaso-cli/         the `chakaso-rs` binary
native/crates/chakaso-py/          PyO3 extension `chakaso_native` (maturin)
src/chakaso/native.py              Python seam: model-directory I/O (stdlib only) + bindings()
scripts/native_parity.py           v1 torch vs v2 native: loss, gradients, sampling, tokenizer
scripts/convert_v1_checkpoint.py   v1 .pt decoder artifact -> v2 model directory
```

## Module map

| v1 (Python) | v2 | Status |
| --- | --- | --- |
| `training/decoder.py` `DecoderConfig` | `chakaso-core/config.rs`, plus `num_kv_heads` | **Implemented**; parameter count identical (3,413,760 at the reference) |
| `training/decoder.py` `ChakasoDecoder.forward` (RMSNorm, rotary, SDPA with causal/validity/segment masks, GELU, tied head, cross-entropy) | `chakaso-core/model.rs` + kernels | **Implemented** |
| torch autograd | hand-written backward in `model.rs` | **Implemented**; finite-difference check + torch parity |
| `training/decoder.py` `KeyValueCache` | `chakaso-core/kvcache.rs` (paged pool, int8, GQA) | **Implemented**, redesigned ([`kv-cache.md`](kv-cache.md)) |
| `training/nn_training.py` AdamW (betas 0.9/0.999, eps 1e-8), `_learning_rate` (warmup + constant/cosine), gradient clipping, `weight_decay_excludes_vectors` | `chakaso-core/optim.rs` + `ck_adamw` | **Implemented** |
| `training/nn_training.py` `train_transformer` (loop, evaluation, best/final, resume) | `chakaso-core/train.rs` | **Implemented**, simplified: no curve rungs, no seed-study coupling |
| `training/packing.py` `pack_units` | `chakaso-core/data.rs` `pack` | **Implemented** (same block rule; whole-document split by name digest) |
| `training/subword.py` (both pre-tokenizers, fitting, encode/decode, incremental decode, checksum, fingerprint) | `chakaso-tokenizer` | **Implemented**; byte-identical artifacts |
| `models/decoding.py` `TokenSelector`, `truncate_prompt`; `models/nntransformer.py` generation run | `chakaso-core/sample.rs`, `infer.rs` | **Implemented**; CPython's Mersenne Twister ported so seeded draws match |
| `training/nn_checkpoint.py` (`torch.save` artifact) | `chakaso-core/checkpoint.rs` (safetensors directory) + `scripts/convert_v1_checkpoint.py` | **Implemented**; the decoder family converts |
| — (new in v2) | `chakaso-core/hardware.rs`: host detection, device catalog, roofline planner; runtime GEMM dispatch in the kernels | **Implemented** ([`hardware-targets.md`](hardware-targets.md), ADR-0058) |
| `training/transformer.py` (learned positions, `nn.TransformerEncoderLayer`) | not ported | stays v1: its records (E2605–E2607) keep their format and runtime |
| `training/model.py`, `tokenizer.py`, `loop.py` (984-parameter character toy, numpy) | not ported | stays v1 |
| corpus manifests, snapshots, catalogue, archive, acquisition | not ported | stays Python by decision (ADR-0057) |
| experiment protocols, seed studies, paired statistics, analyses, probes, quality/generation evaluation | not ported | stays Python by decision |
| runtime, retrieval, evidence, grounding, correction, answers, serve, CLI | not ported | stays Python by decision |

## How each move was checked

Run on 2026-12-25, Linux x86-64, 4 vCPU Xeon with AVX-512, PyTorch 2.16.0+cpu, Python 3.13.

**Against v1 itself** (`scripts/native_parity.py`, committed output in [`parity-report-2026-12-25.json`](parity-report-2026-12-25.json); v1's `ChakasoDecoder`, `TokenSelector`, `KeyValueCache` and
`SubwordVocabulary` are imported and run, not re-stated). Reference configuration, torch-initialized weights:

| check | result |
| --- | --- |
| loss, batch 4 x 128 with padding | torch 8.378757, native 8.378756 (\|Δ\| 9.5e-7) |
| every gradient tensor, same batch | worst relative max-difference 1.6e-6 (`blocks.2.attention.query.weight`) |
| same, with document-boundary masking | \|Δ loss\| 9.5e-7; worst gradient 1.7e-6 |
| seeded sampled continuation (temperature 0.8, top-k 50, seed 3, 40 tokens, v1 cache vs v2 paged cache) | **identical, 40/40** |
| E2620 vocabulary encoding 868,420 characters of this repository's docs (342,865 tokens) | **identical** |
| fitting a 1,024-identifier vocabulary on the same text | **identical fingerprint** (`22f63045e60ab185`) |
| committed vocabularies E2620 and E2612 | load, verify their checksums, keep their fingerprints |

**Against arithmetic.** The backward pass agrees with central finite differences for every tensor family
(multi-head tied; grouped-query untied with document masking), in `tests/gradcheck.rs`. GEMM is checked against
a float64 reference for all four transpose combinations on ragged shapes.

**Against itself.** The cached path equals the training forward pass (`tests/cache_equivalence.rs`), and a v1
artifact saved by v1's `save_artifact`, converted and scored natively, gives the torch loss to 1e-6
(`convert_v1_checkpoint.py --self-check`: 8.319398 vs 8.319399).

## What is not bit-identical, and why that is acceptable

* **Initialization and batch order** use the native RNG (`SplitMix64`), not torch's generator, so a v2 run at seed
  7 is not a replay of a v1 run at seed 7. Equivalence is established by loading the same weights, which is
  stronger. A v1 record cannot be reproduced with the native trainer; it is reproduced with v1's code, which
  is still here.
* **Float32 summation order** differs from oneDNN's, hence the 1e-6-level differences above.
* **Softmax exponentials** use a degree-6 polynomial `exp` (relative error < 2e-7) in attention, cross-entropy
  and decode. It is inside the differences above.
* **`math.fsum`** in v1's sampler is replaced by a compensated sum. The 40/40 sampling match includes it.
* **Scoring windows**: native `score` slides windows that overlap by one token so every position is scored;
  v1's `score` packs non-overlapping `context + 1` blocks and drops the tail.
* **Dropout** other than 0 is refused. Every v1 measured run used 0.

## What was not verified

* No v1 *trained* checkpoint was converted here: the trained artifacts live in `data/` on the owner's machine
  and are not in Git. The converter is verified on a v1 artifact written by v1's own `save_artifact`.
* v1's Python suite was re-run with `[dev,train,nn]` installed: **2,895 passed, 2 skipped** (v1's 2,889 plus the 6 new
  tests of `chakaso.native`). Two hygiene tests failed first, correctly: they fix the CI job set and require each
  job to be described. Both were updated to name the `native` job rather than weakened. `ruff format --check`,
  `ruff check` and the model-path type check (`mypy --config-file configs/mypy-model-path.toml`, 175 files) are
  clean. `mypy src` reports one error inside numpy 2.5's own stubs, because torch installed numpy 2.5 here while
  v1 pins `<2.5`. It is an environment mismatch, not in this code.
* Windows and macOS builds of the native crates have not been run. The code has no platform-specific paths
  except the glibc allocator tuning in `chakaso-rs` (Linux/glibc only, compiled out elsewhere).
