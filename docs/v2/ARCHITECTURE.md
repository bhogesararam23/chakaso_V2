# Architecture of the native core

This document describes how the v2 native core is put together: the layers, what one training step and one
decode step do, how work is split across cores, and how the KV cache is laid out. It describes code that exists.
Plans are in [hardware-targets.md](hardware-targets.md) and say so.

## Layers

```mermaid
flowchart LR
    subgraph python["Python (src/chakaso)"]
        lib["v1 library, experiments,<br/>provenance, runtime"]
        seam["chakaso.native"]
    end
    subgraph rust["Rust (native/crates)"]
        py["chakaso-py"]
        cli["chakaso-cli"]
        core["chakaso-core"]
        tok["chakaso-tokenizer"]
        kw["chakaso-kernels<br/>(Rust wrappers)"]
    end
    subgraph cpp["C++17"]
        k["cpp/*.cpp<br/>include/chakaso_kernels.h"]
    end
    lib --> seam --> py --> core
    cli --> core --> tok
    core --> kw --> k
```

| Crate or module | Lines | Responsibility |
| --- | ---: | --- |
| `chakaso-kernels` | 1,592 | The C++ kernels and one bounds-checked Rust wrapper per kernel. Builds the GEMM three times on x86-64 and dispatches at run time. |
| `chakaso-tokenizer` | 801 | v1's two pre-tokenizers as hand-written scanners, BPE fitting with v1's pair index and tie-break, parallel encoding, the `chakaso-subword-vocabulary/1` file format. |
| `chakaso-core` | 3,173 | Configuration, weights, forward and backward pass, AdamW, trainer, paged KV cache, cached inference, sampler, safetensors checkpoints, data packing, host detection and the device planner. |
| `chakaso-cli` | 691 | The `chakaso-rs` binary: thin handlers over `chakaso-core`. |
| `chakaso-py` | 187 | The `chakaso_native` extension: `Tokenizer`, `Model`, `host_info`, `device_catalog`. |
| `src/chakaso/native.py` | — | Standard-library readers and writers for the model directory, and `bindings()`. |

Line counts include tests and comments, measured at the commit that added this file.

## The model

The architecture is v1's `ChakasoDecoder` (`src/chakaso/training/decoder.py`) with one optional addition,
grouped-query attention.

```mermaid
flowchart TB
    ids["token ids (batch x length)"] --> emb["token embedding (vocab x d)"]
    emb --> block
    subgraph block["decoder block, repeated num_layers times"]
        direction TB
        n1["RMSNorm"] --> qkv["q = x Wq, k = x Wk, v = x Wv<br/>(k, v have num_kv_heads heads)"]
        qkv --> rope["rotary positions on q and k"]
        rope --> att["causal attention<br/>(optionally masked at document boundaries)"]
        att --> wo["output projection"]
        wo --> r1(("+"))
        r1 --> n2["RMSNorm"] --> up["up projection + bias"] --> gelu["GELU (erf)"] --> down["down projection + bias"]
        down --> r2(("+"))
    end
    block --> nf["final RMSNorm"] --> head["head (tied to the embedding)"] --> ce["cross-entropy, ignoring padding"]
```

The reference configuration has a vocabulary of 4,096, context 256, width 256, 4 layers, 8 heads and a
feed-forward width of 640, for 3,413,760 parameters, the same count as v1. With `num_kv_heads = 2` (the
`reference-gqa` preset) it has 3,020,544 parameters and a KV cache a quarter of the size. Leaving `num_kv_heads`
unset is exactly v1's architecture.

Tensors are stored under the PyTorch state-dict names (`blocks.0.attention.query.weight` and so on), so a v1
checkpoint converts by copying arrays ([ADR-0055](../decisions/ADR-0055-safetensors-model-directory.md)).

## One training step

```mermaid
sequenceDiagram
    participant T as trainer (train.rs)
    participant M as model (model.rs)
    participant K as kernels (C++)
    participant O as AdamW (optim.rs)
    T->>T: next batch from the seeded epoch order
    T->>M: forward_backward(batch, grads, 1/grad_accum)
    M->>K: embedding gather, then per layer: rmsnorm, 3 GEMMs, rope,<br/>attention per (sequence, head), GEMM, rmsnorm, GEMM, GELU, GEMM
    M->>K: final rmsnorm, head GEMM, fused cross-entropy (loss and dlogits)
    M->>K: the same ops in reverse: GEMMs for dX and dW, attention backward<br/>per (sequence, kv head), rope with the inverse angle, rmsnorm backward
    M-->>T: mean loss (gradients accumulated into grads)
    T->>O: step(params, grads, lr from warmup + cosine)
    O->>O: clip to the global norm, then AdamW per tensor
```

Activations are kept for the backward pass rather than recomputed. At the reference size and a batch of 32 x 256
that is about 150 MiB per layer, mostly attention probabilities. The backward pass is hand-written. It is held to
finite differences (`tests/gradcheck.rs`) and to torch autograd (`scripts/native_parity.py`).

## One decode step

```mermaid
sequenceDiagram
    participant G as generate (infer.rs)
    participant M as forward_cached
    participant C as PagedKvCache
    participant S as TokenSelector
    G->>M: prompt ids (right-clipped to the context)
    M->>C: reserve blocks, write rotated k and v for every position
    M->>C: attend: each query head reads its kv head's blocks in order
    M-->>G: logits for the last position
    loop until max_new_tokens, a stop, or a full context
        G->>S: select(logits): repetition penalty, temperature, top-k, top-p, draw
        S-->>G: next id (document end stops the run)
        G->>M: forward_cached([id])
    end
```

Prefill uses the same path: each prompt position attends to the cache up to itself. This is simple and exact.
For long prompts it is slower than the blocked training attention (see [PERFORMANCE.md](PERFORMANCE.md)).

The sampler applies v1's rules in v1's order, and draws with a port of CPython's Mersenne Twister, so a seeded
generation picks the same tokens as v1 when the logits are the same.

## How work is split across cores

The C++ kernels never start threads. `chakaso-core/src/par.rs` decides the tiles, and rayon runs them:

* A matrix multiply smaller than 2^17 multiply-adds runs on the calling thread.
* With enough output rows (at least 12 per thread), the rows are split into `2 x threads` chunks, rounded to the
  kernel's 6-row register tile.
* Otherwise the output columns are split into blocks of at least 64. This is the decode case, where a single row
  meets a wide weight matrix.
* Attention runs one task per (sequence, query head) going forward and one per (sequence, kv head) going backward,
  so tasks never write to the same gradient rows.
* Element-wise and row-wise operations run in chunks of 32,768 values or 64 rows.

Because each output element is computed by one task in a fixed order, the result does not depend on the number
of threads.

## The GEMM

```mermaid
flowchart LR
    call["ck_gemm(...)"] --> d{"first call?"}
    d -->|yes| pick["CHAKASO_ISA, or the widest the CPU reports:<br/>avx512 > avx2 > generic"]
    d -->|no| run
    pick --> run["selected build of gemm_kernel.inc"]
    run --> pack["pack B: KC x NR panels (KC=256, NC=1024)<br/>pack A: MR-row strips in MC=96 blocks"]
    pack --> micro["micro-kernel: 6 x (2 vectors) accumulators,<br/>broadcast-FMA over KC"]
```

With `--precision bf16` on a CPU with AMX ([ADR-0059](../decisions/ADR-0059-opt-in-bf16-matrix-multiplies-on-amx.md)),
`par.rs` sends multiplies of at least 16 x 16 x 32 to `gemm_amx.cpp` instead. B is converted to bfloat16 and
packed into AMX tiles once, in parallel over column ranges. Each thread then converts its own 32-row blocks of A
and accumulates a 32 x 32 block of C in four float32 tiles over the whole of K. Attention's internal multiplies
call `ck_gemm_f32` and stay float32.

The micro-kernel is one source file compiled with different flags (`gemm_avx512.cpp`, `gemm_avx2.cpp`,
`gemm_generic.cpp`). Its vector width follows from those flags: 16 floats with AVX-512, 8 with AVX2, 4 with SSE2
or NEON. The beta scaling of C happens in the first K panel, so C is written once per panel instead of being
cleared first. When at most four rows meet a transposed matrix (a decode step's `x Wᵀ`), the kernel takes direct
dot products, because packing would read the whole weight matrix to produce a single row.

## The KV cache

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

Each layer has a fixed pool of blocks, allocated once. A block holds 16 positions of every kv head, and each
head's 16 x head_dim values are contiguous. A sequence owns a list of blocks. Position *p* lives in block
`table[p / 16]` at row `p % 16`. Keys are stored after the rotary rotation, as in v1. With int8 storage each
row also keeps one float32 scale, and the decode kernel dequantizes inside its dot product. Running out of
blocks is an error, never a reallocation. Details and measurements: [kv-cache.md](kv-cache.md).

## The model directory

| File | Contents |
| --- | --- |
| `model.safetensors` | Float32 tensors under v1's names. Metadata holds `format`, `config`, `tokenizer_fingerprint`, `step`, `parameter_count`, `weights_sha256`. |
| `vocabulary.json` | The tokenizer in v1's format, checksum-verified on load. |
| `optimizer.safetensors` | Optional AdamW moments and step, written by the trainer for resuming. |

Loading refuses an unknown format, a missing or extra tensor, a shape that does not match the configuration, a
digest that does not match the bytes, and a vocabulary whose fingerprint is not the one recorded.

## Decisions

[ADR-0054](../decisions/ADR-0054-native-core-rust-and-cpp.md) (languages and responsibilities),
[ADR-0055](../decisions/ADR-0055-safetensors-model-directory.md) (model format),
[ADR-0056](../decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md) (KV cache),
[ADR-0057](../decisions/ADR-0057-what-stays-in-python.md) (what stays in Python),
[ADR-0058](../decisions/ADR-0058-runtime-cpu-dispatch-and-the-accelerator-backend-seam.md) (CPU dispatch and accelerators).
