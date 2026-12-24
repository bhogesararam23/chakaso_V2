# The key/value cache

Status: **Implemented** (`native/crates/chakaso-core/src/kvcache.rs`, `infer.rs`; kernels in
`native/crates/chakaso-kernels/cpp/attention.cpp`). Decision: [ADR-0056](../decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md).
Hardware rationale: [`hardware-memory-plan.md`](hardware-memory-plan.md).

## What changed from v1

| | v1 `KeyValueCache` (torch) | v2 `PagedKvCache` (Rust) |
| --- | --- | --- |
| storage | one growing tensor pair per layer | fixed pool of blocks per layer, reserved once |
| append | `torch.cat` of the whole past every step (O(n) copy per token) | write one row into the sequence's current block |
| key/value heads | one per query head | `num_kv_heads` (grouped-query; absent = one per query head, v1's layout) |
| element type | float32 | float32 or int8 + per-row scale |
| sequences | one cache object per generation | many sequences in one pool, each with a block table; `release` returns blocks |
| out of memory | grows until the process fails | typed `CoreError::Cache` |

## Layout

```
pool[layer]: [num_blocks][kv_heads][block_tokens][head_dim]     (values: f32 or i8)
scales[layer]: [num_blocks][kv_heads][block_tokens]             (int8 only, f32)
sequence: block table [b0, b1, ...]; position p is block table[p / block_tokens], row p % block_tokens
```

Keys are stored **after** rotary rotation, as v1 does, so a later step concatenates without knowing the
positions the past was rotated at.

## Decode

For each new position and each query head, `ck_attention_decode_f32` / `_i8` reads that head's kv-head blocks
in order with an online softmax (one pass, running max and denominator), dequantizing int8 rows inside the dot
product. Query heads are distributed over cores. A prompt is prefilled through the same path, one query
position at a time, against the positions before it.

## Verified

`tests/cache_equivalence.rs`, for multi-head, 2-group and 1-group configurations:

* prefilled cached scoring equals the training forward pass to 1e-5 nats/token;
* stepping one token at a time with a float32 cache equals it to 1e-5;
* an int8 cache stays within 2e-2 nats/token;
* filling the pool returns an error instead of reallocating, and `release` returns every block.

`scripts/native_parity.py`: from identical weights, v1's decoder with its own cache and v1's `TokenSelector`,
and the native runtime with this cache, produce the same 40-token seeded continuation (temperature 0.8,
top-k 50).

## Rules from the hardware study

[`hardware-targets.md`](hardware-targets.md): the `[block_tokens][head_dim]` block per (layer, kv head) is the
layout every target wants. It gives coalesced warp loads on NVIDIA and AMD GPUs, whole bursts on HBM and LPDDR,
and whole cache lines on CPUs. Decode is bandwidth-bound everywhere, so grouped-query attention and a narrower
cache are the first levers on every device. A future FP8 cache must record its encoding (E4M3 OCP on NVIDIA and
CDNA 4, FNUZ on CDNA 3), as int8 records its scale (ADR-0058).

## Not yet built

Batched decode across sequences in one step, prefix sharing (two sequences referencing the same prompt blocks,
with copy-on-write), block eviction to a slower tier, and a bf16 cache are all **Planned**
([`hardware-memory-plan.md`](hardware-memory-plan.md) §5).
