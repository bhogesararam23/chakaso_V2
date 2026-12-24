# ADR-0056: grouped-query attention is a configuration field, and the key/value cache is a paged, quantizable pool

- Status: Accepted (2026-12-25; implemented in the same change, v2)
- Date: 2026-12-25
- Related: [ADR-0054](ADR-0054-native-core-rust-and-cpp.md), [`docs/v2/kv-cache.md`](../v2/kv-cache.md),
  [`docs/v2/hardware-memory-plan.md`](../v2/hardware-memory-plan.md)

## Context

The owner wants the model to be efficient for its key/value cache because it is headed for hardware. At batch
size 1, a decode step reads every weight and every cached key/value once, so on a memory-bound part the cache's
size *is* its cost. v1's `KeyValueCache` held a growing tensor per layer and concatenated on every step (each
step copied the whole past), was full multi-head (one key/value head per query head), and was float32 only.

## Decision

1. **`DecoderConfig.num_kv_heads`** (optional; absent means `num_heads`). `num_heads / num_kv_heads` query heads
   share one key/value head. Absent is exactly v1's architecture: same tensors, same parameter count (3,413,760 at
   the reference), same numerics, which the parity check holds. The `reference-gqa` preset (2 kv heads) cuts the
   cache 4x and the parameters by 393,216.
2. **The cache is a fixed pool of blocks** (`chakaso_core::kvcache::PagedKvCache`): block = `block_tokens`
   positions (16 by default) of one (layer, kv head), contiguous `[block_tokens][head_dim]`; a sequence owns a
   block table. Memory is reserved once; exhaustion is a typed error, never a reallocation mid-generation.
   Sequences release blocks to a free list, which is what a multi-sequence server needs.
3. **int8 storage is an option** (per-row symmetric scale), dequantized inside the decode kernel. It reads a
   quarter of float32's bytes.
4. **Decode attention is one pass with an online softmax** (`ck_attention_decode_*`): every cached byte is read
   once.

## Evidence

* The cached path equals the training forward pass to 1e-5 nats for multi-head, 2-group and 1-group (multi-query)
  configurations, prefilled or stepped (`tests/cache_equivalence.rs`); the int8 cache is held to 2e-2 nats.
* v1's own decoder and the native one produce the same seeded sampled continuation token for token from the same
  weights (`scripts/native_parity.py`).
* Grouped-query attention's *quality* cost on this project's data is **not measured**: no trained comparison
  of `num_kv_heads` exists. The first native run used 2 kv heads; a matched comparison is the experiment that would
  justify making it a default.

## Alternatives considered

Multi-head latent attention (a compressed latent cache) cuts the cache further but changes the projection
structure and the rotary handling; deferred until grouped-query attention's cost is measured. A sliding window
bounds the cache but changes what the model can condition on; rejected as a default for the same reason v1
refused to slide a cached window.
