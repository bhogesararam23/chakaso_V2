# Performance, measured

Measured 2026-12-25 on **one host**: Linux x86-64 VM, 4 vCPU Intel Xeon @ 2.10 GHz with AVX-512 (2 MiB L2 per
core), 15 GiB RAM, shared with other tenants (hence the spread). Native: `chakaso-rs` built with
`-O3 -march=native`, 4 threads. Reference: PyTorch 2.16.0+cpu (oneDNN), 4 threads, v1's own `ChakasoDecoder`,
`KeyValueCache` and `torch.optim.AdamW`. Model: the reference configuration (3,413,760 parameters, context 256),
random weights. Each row is three separate runs; ranges are min–max. Reproduce with `chakaso-rs bench --batch-size 32` and
`python scripts/bench_torch_reference.py`. **Numbers from another machine are not comparable.**

| What | Native v2 | PyTorch / Python v1 | Ratio (v2 / v1) |
| --- | --- | --- | --- |
| Training, batch 32 x 256, forward + backward + clip + AdamW | 5,946–6,624 tok/s | 8,506–10,775 tok/s | **0.55–0.78x** (slower) |
| Cached decode, batch 1, positions 128→256, float32 cache | 630–650 tok/s | 386–551 tok/s | **1.1–1.7x** |
| Cached decode, same, int8 cache | 584–689 tok/s | (no int8 cache in v1) | — |
| Prefill, 128 tokens | 7,963–9,647 tok/s | 10,790–14,939 tok/s | 0.53–0.89x (slower) |
| Tokenizer encode, E2620 vocabulary, 868,420 characters | 0.059 s (including process start and load) | 0.733 s | **12x** |
| Tokenizer fit, 1,024 identifiers, same text | 0.26 s (including process start) | 1.97 s | **7.5x** |
| GEMM, reference shapes (2048 x {256, 640, 4096} x 256), 4 threads | 206–371 GFLOP/s | — | — |

The first native training run (docs/v2/first-native-run.md) averaged **7,627 tok/s** over 1,000 steps at batch 32
with 2 kv heads, evaluation included.

## GEMM by instruction set (runtime dispatch, ADR-0058)

Single thread, this host, `CHAKASO_ISA=<isa> cargo run --release -p chakaso-core --example gemm_single_thread`:

| shape (M x N x K) | generic (SSE2) | avx2 + fma | avx512 |
| --- | ---: | ---: | ---: |
| 512 x 512 x 512 | 16.5 | 45.6 | 63.4 GFLOP/s |
| 512 x 512 x 512, B transposed | 16.8 | 51.0 | 64.2 |
| 2048 x 4096 x 256, B transposed (the head) | 17.2 | 54.6 | 62.5 |
| 256 x 256 x 2048 (a weight gradient) | 20.5 | 46.8 | 55.6 |

A portable binary used to be the generic column. It now picks the avx512 column on any Xeon or EPYC Zen 4/5, and
avx2 on older x86. `chakaso-rs hw` says which was selected. This host also reports AMX-BF16/INT8 and
AVX512-BF16/FP16, which no v2 kernel uses yet (hardware-targets.md, phase C1).

## Where the time goes, and what was done about it

Profiled with `cargo run --release -p chakaso-core --example profile` and `CHAKASO_PROFILE=1`. In order of
effect:

1. **GEMM micro-kernel.** First version: B packed by rows, so each register tile read B with a stride. At
   36–97 GFLOP/s, training ran at 2,982 tok/s (0.31x of torch). Fix: Goto-style panel packing (KC x NR panels of
   B, interleaved MR strips of A, an MC block of A reused across every B panel), giving 146–195 GFLOP/s.
2. **The broadcast.** The generic vector-extension broadcast (`vf{} + x`) compiled to a scalar add plus a
   register `vbroadcastss` on the FMA port. A memory-operand broadcast took single-thread GEMM from 41–46 to
   74–79 GFLOP/s.
3. **Attention as blocked GEMMs** with causal row blocking (blocks above the diagonal are skipped). Per head
   forward + backward went from 0.96 ms to 0.60 ms.
4. **A polynomial `exp`** (vectorizable, relative error < 2e-7) in softmax and cross-entropy cut cross-entropy from
   37 to 21 ms single-threaded.
5. **Allocator.** glibc returned each step's large activation buffers to the kernel and paid page faults to get
   them back. Raising the mmap threshold and disabling trim gave +10%. mimalloc was measured and was slower here.
6. **Folding `beta` into the first K panel** (C written once, not memset + read + write) helps the wide head GEMM.

## What remains between this and oneDNN, ranked

* **GEMM efficiency**: ~55–65% of the micro-kernel's single-thread peak at these small K = 256 shapes. Next
  steps: prepacked weights (pack once per step, not per call), a 2-D thread tiling for the weight-gradient
  GEMMs (M = 256), and AVX-512-BF16/AMX paths, which this CPU class has and oneDNN uses.
* **Elementwise passes** (RMSNorm, GELU with `erf`, rotary, residual adds) are separate memory sweeps. Fusing
  them into the GEMM epilogues removes several full reads and writes of the activations per layer.
* **Prefill** runs each prompt position through the decode kernel, an O(T²) gather. Routing prefill through the
  blocked training attention would close most of that gap.
* **Activation workspace**: one arena reused across steps instead of per-step allocations.

These are recorded as Planned work, not assumed results.
