# ADR-0055: a v2 model is a safetensors directory under v1's tensor names

- Status: Accepted (2026-12-25; implemented in the same change, v2)
- Date: 2026-12-25
- Related: [ADR-0035](ADR-0035-transformer-checkpoint-format.md) (the v1 format this sits beside),
  [ADR-0039](ADR-0039-three-level-model-release-gate.md), [ADR-0054](ADR-0054-native-core-rust-and-cpp.md)

## Context

v1 writes one `torch.save` payload: tensors, a metadata JSON, a checksum, optional optimizer state. Reading it
needs torch's unpickler (restricted with `weights_only=True`, which is why it is safe). The native runtime has no
torch, and a hardware toolchain has no unpickler.

## Decision

A v2 model is a **directory**:

| file | content |
| --- | --- |
| `model.safetensors` | every tensor, float32 little-endian, under its **PyTorch state-dict name** (`blocks.0.attention.query.weight`, …); `__metadata__` holds `format = chakaso-v2/decoder-safetensors/1`, `config` (the decoder configuration JSON), `tokenizer_fingerprint`, `step`, `parameter_count` and `weights_sha256` over the tensor bytes in state-dict order |
| `vocabulary.json` | the tokenizer in v1's `chakaso-subword-vocabulary/1` format, checksum-verified on load and checked against the fingerprint |
| `optimizer.safetensors` | optional: AdamW moments as `m.<name>` / `v.<name>` and the step, for resuming |

A tied head is stored once, as `token_embedding.weight`. The loader refuses an unknown format, a missing or
extra tensor, a shape that disagrees with the configuration, a `weights_sha256` that does not match, and a
vocabulary whose fingerprint is not the one the weights were trained with.

## Why

* **Same names as v1** means conversion is a copy (`scripts/convert_v1_checkpoint.py`, which verifies the v1
  artifact with v1's own loader first) and a v2 model loads into v1's `ChakasoDecoder` with `load_state_dict`.
* **safetensors** is a length-prefixed JSON header and raw bytes: readable from C, Rust, Python
  (`chakaso.native.read_safetensors` needs only the standard library) or a hardware loader; it cannot run code;
  and tensors can be memory-mapped straight into a device buffer.
* **A directory, not one file**, keeps the tokenizer readable and diffable, as ADR-0044 already wants for
  vocabularies a record cites.

## Consequences

The v1 `transformer` family (learned positions, `nn.TransformerEncoderLayer`) does not convert: its records and
its runtime stay v1. Weights are float32 only; a bf16 or int8 weight format is a later decision with its own
measurement.
