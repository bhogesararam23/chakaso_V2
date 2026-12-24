# ADR-0054: the model's computation moves to a native core — C++ kernels, Rust everything around them, Python as the library layer

- Status: Accepted (2026-12-25; implemented in the same change, v2)
- Date: 2026-12-25
- Related: [ADR-0030](ADR-0030-minimal-optional-training-dependency.md), [ADR-0033](ADR-0033-model-centred-product-contract.md),
  [ADR-0034](ADR-0034-optional-pytorch-model-extra.md), [ADR-0055](ADR-0055-safetensors-model-directory.md),
  [ADR-0056](ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md),
  [ADR-0057](ADR-0057-what-stays-in-python.md), [`docs/v2/PORTING.md`](../v2/PORTING.md)

## Context

Through v1 every number the model produced came from Python: the tokenizer in pure Python, the decoder in
PyTorch, the training loop, sampling and caching around it in Python. That was right while the question was
whether a from-scratch loop could be made honest at all. It is the wrong shape for the direction the owner set
for v2:

* **Heavy computation in Python costs twice.** The interpreter and its garbage collector sit on every
  per-token path that is not a torch call: tokenizer fitting and encoding (v1 measured multi-hour fits before its
  pair index), `TokenSelector`'s sort over every logit, the cache's per-step concatenation. A collector pause in a
  decode loop is latency nobody chose.
* **The model is meant to go to hardware.** A memory controller, an FPGA or a processing-in-memory part
  (docs/v2/hardware-memory-plan.md) has no Python runtime and no torch. The arithmetic has to exist as code
  a hardware toolchain can read, with a memory layout that is designed rather than inherited from a framework's
  allocator.
* **The owner asked for it.** Heavy compute rewritten in C++, the parallel layer in Rust, Rust or C++ as the
  primary language, Python kept for libraries and where garbage collection is wanted.

## Decision

1. **C++17 owns the inner loops** (`native/crates/chakaso-kernels/cpp`): blocked GEMM with a vector-extension
   micro-kernel, blocked causal attention forward/backward, paged-cache decode attention (float32 and int8),
   RMSNorm, GELU, rotary positions, fused cross-entropy, AdamW. Every kernel is **single-threaded** and exposed
   through one C header (`include/chakaso_kernels.h`), so it is callable from Rust, from C, from Python's
   `ctypes`, or from a high-level-synthesis flow, with no C++ ABI in between.
2. **Rust owns everything around them** (`chakaso-core`, `chakaso-tokenizer`, `chakaso-cli`): the model
   (forward, hand-written backward), the paged key/value cache, sampling, checkpoints, data packing, the
   training loop, the tokenizer, and **all parallelism** (rayon). One scheduler owns every core; a kernel never
   spawns a thread, so there is no oversubscription between a Rust pool and an OpenMP pool, and a result never
   depends on how many threads ran it.
3. **Python stays the library and research layer** (ADR-0057). It reaches the native core through
   `chakaso_native` (PyO3), or through the `chakaso-rs` binary; nothing in `src/chakaso` is deleted.
4. **Correctness is proved against v1, not asserted.** The native decoder reproduces `ChakasoDecoder`'s loss and
   every gradient from the same weights, a seeded sampled continuation token for token, and the tokenizer's
   encoding and fitting exactly (`scripts/native_parity.py`; results in [`docs/v2/PORTING.md`](../v2/PORTING.md)).

## Alternatives considered

* **Keep PyTorch and add `torch.compile`/TorchScript.** Removes neither the interpreter from the sampling and
  tokenizer paths nor torch from a hardware target, and leaves the memory layout to a framework.
* **All Rust, no C++.** Feasible, and the Rust layer could hold the kernels. Rejected because the owner asked for
  C++ for heavy compute, and because a C ABI kernel library is the form hardware and HLS toolchains, other
  languages, and vendor libraries (oneDNN, a BLAS) can replace piece by piece.
* **All C++.** Loses Rust's checked slices and data-race freedom exactly where the parallel splitting happens;
  every kernel call here passes through a bounds-checked wrapper first.
* **Link a BLAS.** The fastest GEMM on this host would be oneDNN/MKL, but it would make the numerics and the
  build depend on a vendor library that a hardware port cannot carry. Kept open as a backend behind
  `ck_gemm`'s signature, not adopted.

## Consequences

* A build needs a C++17 compiler and a Rust toolchain; `cargo build --release` produces `chakaso-rs`.
  `CHAKASO_PORTABLE=1` builds without `-march=native` for a binary that moves between machines.
* v1's dependency rules still hold for Python: `import chakaso` needs neither numpy, torch nor the extension;
  `chakaso.native.bindings()` raises a named error when the extension is absent.
* Training throughput on this host is measured, not claimed: 0.55–0.78x of PyTorch 2.16 + oneDNN at the reference
  batch, while cached decoding is faster than torch and the tokenizer is 7-12x faster than v1's
  (docs/v2/PERFORMANCE.md). Closing the training gap is named work, not a promise.
