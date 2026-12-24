# The key/value cache

Status: Implemented in `native/crates/chakaso-core/src/kvcache.rs` and `infer.rs`, with the decode kernels in
`native/crates/chakaso-kernels/cpp/attention.cpp`. Decision record:
[ADR-0056](../decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md).

When a decoder generates text, each new token attends to the keys and values of every earlier token. Storing them
avoids recomputing the whole prefix at every step. At batch size 1, generating a token means reading every weight
and every cached key and value once, so on any hardware the cache's size directly costs time
([hardware-targets.md](hardware-targets.md)). The v2 cache was designed with that in mind.

## Compared with v1

| | v1 `KeyValueCache` (PyTorch) | v2 `PagedKvCache` (Rust) |
| --- | --- | --- |
| Storage | one tensor pair per layer that grows with each token | a fixed pool of blocks per layer, reserved once |
| Appending a token | `torch.cat` copies the whole past | writes one row into the sequence's current block |
| Key/value heads | one per query head | `num_kv_heads`, shared by groups of query heads; unset means one per query head, as in v1 |
| Element type | float32 | float32, or int8 with one float32 scale per row |
| Several sequences | one cache object per generation | many sequences in one pool, each with its own block table |
| Out of memory | grows until the process fails | returns `CoreError::Cache` |

## Layout

```mermaid
flowchart LR
    subgraph table["sequence: block table"]
        t0["positions 0-15 → block 7"]
        t1["positions 16-31 → block 2"]
        t2["positions 32-47 → block 9"]
    end
    subgraph pool["one layer's pool"]
        b7["block 7: for each kv head,<br/>16 rows x head_dim values"]
        b2["block 2"]
        b9["block 9"]
    end
    t0 --> b7
    t1 --> b2
    t2 --> b9
```

```text
pool[layer]   : [num_blocks][kv_heads][block_tokens][head_dim]   values, f32 or i8
scales[layer] : [num_blocks][kv_heads][block_tokens]             int8 only, f32
position p    : block table[p / block_tokens], row p % block_tokens   (block_tokens = 16)
```

Keys are stored after the rotary rotation, as in v1. A later step can then use them without knowing which
positions they were rotated at.

Each (block, kv head) pair is a contiguous run of 16 x head_dim values: 2 KiB in float32 at head width 32, or 512
bytes in int8. A decode step reads a head's blocks front to back, so every memory transaction it starts is used in
full. This holds for a CPU cache line, an HBM or LPDDR burst, and a GPU warp load.

## Size

Bytes of cache per token, all layers, from `chakaso-rs kv-plan`:

| Configuration | float32 | int8 with scales |
| --- | ---: | ---: |
| Reference (8 heads, 8 kv heads, width 32, 4 layers) | 8.0 KiB | 2.25 KiB |
| `reference-gqa` (8 heads, 2 kv heads) | 2.0 KiB | 0.56 KiB |

At the reference size the weights (13 MiB in float32) dominate. The cache matters at longer contexts and larger
batches. For a 0.87B-parameter configuration at context 2,048 and batch 1,024, the int8 cache is more than 20
times the size of the bf16 weights ([hardware-targets.md](hardware-targets.md)).

## Decoding

For each new position and each query head, `ck_attention_decode_f32` (or `_i8`) reads the blocks of the matching
kv head in order. It keeps a running maximum and denominator (an online softmax), so the cache is read once. Int8
rows are converted back inside the dot product. Query heads are spread over cores. A prompt goes through the same
path one position at a time, each position attending to the cache up to itself.

## Tests

`tests/cache_equivalence.rs` runs with multi-head, 2-group and 1-group (multi-query) configurations:

* Scoring a prompt through the cache equals the training forward pass to 1e-5 nats per token.
* Stepping one token at a time with a float32 cache equals it to 1e-5.
* An int8 cache stays within 2e-2 nats per token.
* Filling the pool returns an error instead of reallocating, and releasing a sequence returns all its blocks.

In `scripts/native_parity.py`, v1's decoder with its own cache and v1's `TokenSelector`, and the native runtime
with this cache, produce the same 40-token seeded continuation from identical weights.

## Planned

None of these are built yet: decoding several sequences in one step, prefix sharing (two sequences pointing at
the same prompt blocks, copied on write), moving cold blocks to slower memory, and a bf16 cache. A future FP8
cache must record its encoding, E4M3 in the OCP variant (NVIDIA, AMD CDNA 4) or the FNUZ variant (AMD CDNA 3),
just as the int8 cache records its scale ([ADR-0058](../decisions/ADR-0058-runtime-cpu-dispatch-and-the-accelerator-backend-seam.md)).
