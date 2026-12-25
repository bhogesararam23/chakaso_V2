# Performance

Every number here was measured on one machine: a Linux virtual machine with 4 vCPUs of an Intel Xeon at
2.10 GHz (AVX-512 and AMX, 2 MiB L2 per core) and 15 GiB of memory, on 2026-12-25. Other tenants share the host,
which is why each figure is a range over repeated runs. Results from a different machine are not comparable.

| Side | Setup |
| --- | --- |
| Native (v2) | `chakaso-rs` built with `-O3 -march=native`, 4 threads, `chakaso-rs bench --batch-size 32` |
| Reference (v1) | PyTorch 2.16.0+cpu with oneDNN, 4 threads, v1's own `ChakasoDecoder`, `KeyValueCache` and `torch.optim.AdamW`, `scripts/bench_torch_reference.py` |
| Model | The reference configuration (3,413,760 parameters, context 256), random weights |

The raw numbers are in [data/performance-2026-12-25.json](data/performance-2026-12-25.json).

## Summary

![Native speed divided by v1 speed](../assets/charts/speed-vs-v1.svg)

| Workload | Native v2 | v1 | v2 / v1 |
| --- | --- | --- | --- |
| Training step, batch 32 x 256 (forward, backward, clipping, AdamW), 4 runs each | 5,946 to 6,624 tok/s | 8,506 to 10,775 tok/s | 0.55 to 0.78 |
| Cached decode, batch 1, positions 128 to 256, float32 cache | 630 to 650 tok/s | 386 to 551 tok/s | 1.14 to 1.68 |
| Cached decode, same, int8 cache | 584 to 689 tok/s | no int8 cache in v1 | |
| Prefill of 128 tokens | 7,963 to 9,647 tok/s | 10,790 to 14,939 tok/s | 0.53 to 0.89 |
| Tokenizer encode, E2620 vocabulary, 868,420 characters | 0.059 s, including process start | 0.733 s | 12.5 |
| Tokenizer fit, 1,024 identifiers, same text | 0.261 s, including process start | 1.967 s | 7.5 |
| GEMM at the reference shapes (2,048 x {256, 640, 4,096} x 256), 4 threads | 206 to 371 GFLOP/s | | |

The first native training run ([first-native-run.md](first-native-run.md)) averaged 7,627 tok/s over 1,000 steps
at batch 32 with two key/value heads, including evaluation.

## bf16 matrix multiplies on AMX

`--precision bf16` ([ADR-0059](../decisions/ADR-0059-opt-in-bf16-matrix-multiplies-on-amx.md)) runs the larger
matrix multiplies with bfloat16 inputs and float32 accumulation on the CPU's AMX tiles. These measurements were
taken in one sitting, so the four training rows are directly comparable. The raw numbers are in
[data/bf16-2026-12-25.json](data/bf16-2026-12-25.json).

![Training throughput by precision](../assets/charts/training-throughput.svg)

| Training step, batch 32 x 256, 3 runs each | tok/s |
| --- | --- |
| Native, float32 | 6,218 to 6,919 |
| Native, bf16 on AMX | 8,494 to 8,616 |
| PyTorch 2.16, float32 | 7,703 to 8,385 |
| PyTorch 2.16, bf16 autocast | 11,191 to 12,660 |

With bf16 the native core trains faster than PyTorch in float32 and slower than PyTorch's own bf16 mode. The
four-thread GEMMs at the reference shapes run at 527 to 930 GFLOP/s, against 179 to 268 in float32. One thread:

| M x N x K | float32 (avx512) | bf16 (AMX) |
| --- | ---: | ---: |
| 512 x 512 x 512 | 78 to 97 | 218 to 291 |
| 512 x 512 x 512, B transposed | 99 to 105 | 216 to 226 |
| 2,048 x 4,096 x 256, B transposed | 64 to 71 | 262 to 277 |
| 256 x 256 x 2,048 | 83 to 85 | 186 to 187 |

Accuracy, from [data/bf16-accuracy-2026-12-25.json](data/bf16-accuracy-2026-12-25.json) and the training comparison
in ADR-0059:

| | Against PyTorch float32 |
| --- | --- |
| One training step, native bf16 | loss difference 1.9e-6; gradient relative error 5.3e-3, cosine 0.999986 |
| One training step, PyTorch bf16 autocast | loss difference 4.5e-5; gradient relative error 6.6e-3, cosine 0.999978 |
| 400 training steps, native bf16 against native float32 | held-out loss within 0.00029 nats per token at every evaluation; both ended at 4.08794 |

Two things limited the first version. Every thread chunk converted the whole of B again, and attention's
small multiplies paid AMX setup on each call, which made attention slower than in float32. B is now packed once
per multiply, shared by the row chunks, and attention stays float32. Together these took the forward and backward
pass from 332 ms to 271 ms and the output head's forward multiply from 12 ms to 5 to 7 ms. The slowest bf16
multiply is now the output head's weight gradient (about 15 ms), because its transposed A is converted on every
call.

## GEMM by instruction set

![Single-thread GEMM throughput of the three builds](../assets/charts/gemm-by-isa.svg)

Measured with `CHAKASO_ISA=<isa> cargo run --release -p chakaso-core --example gemm_single_thread`, one thread:

| M x N x K | generic (SSE2) | avx2 + fma | avx512 |
| --- | ---: | ---: | ---: |
| 512 x 512 x 512 | 16.5 | 45.6 | 63.4 |
| 512 x 512 x 512, B transposed | 16.8 | 51.0 | 64.2 |
| 2,048 x 4,096 x 256, B transposed (the output head) | 17.2 | 54.6 | 62.5 |
| 256 x 256 x 2,048 (a weight gradient) | 20.5 | 46.8 | 55.6 |

Values are GFLOP/s. Before runtime dispatch, a portable binary ran the generic column. It now picks avx512 on Xeon
and on EPYC Zen 4 and Zen 5, and avx2 on older x86 CPUs. `chakaso-rs hw` reports the choice. GitHub's CI runner,
a Xeon 6975P-C, also selected avx512.

## How the training gap was narrowed

The first version trained at 2,982 tok/s, 0.31 of PyTorch's speed. Profiling (`cargo run --release -p
chakaso-core --example profile` and `CHAKASO_PROFILE=1`) led to these changes, largest effect first:

1. GEMM packing. B had been packed by rows, so each register tile read it with a stride, and the multiply reached
   36 to 97 GFLOP/s. Goto-style packing brought it to 146 to 195: panels of B, interleaved strips of A, and each
   block of A reused across every panel of B.
2. The broadcast in the inner loop. The generic vector-extension form compiled to a scalar add plus a register
   broadcast that competed with the FMAs for the same execution port. Broadcasting from memory took
   single-thread GEMM from 41 to 46 GFLOP/s to 74 to 79.
3. Attention as blocked matrix multiplies, skipping the blocks above the causal diagonal. Forward plus backward per
   head went from 0.96 ms to 0.60 ms.
4. A vectorizable polynomial `exp` (relative error below 2e-7) in softmax and cross-entropy. Cross-entropy went
   from 37 ms to 21 ms single-threaded.
5. The allocator. glibc returned each step's activation buffers to the kernel and paid page faults to get them
   back. Raising the mmap threshold and disabling trimming gained about 10%. mimalloc was tried and was slower
   here.
6. Folding the `beta` scaling into the first K panel, so the output is written once instead of cleared, read and
   written. This mostly helps the wide output-head multiply.

## What remains, largest first

These are planned, not done, and none of their effects has been measured.

* GEMM efficiency. At K = 256 the kernel reaches about 55 to 65% of its single-thread peak. Packing weights once
  per step rather than per call, 2-D thread tiling for the weight-gradient multiplies (M = 256), and AMX or
  AVX512-BF16 paths are the next steps. This CPU has both, and oneDNN can use them.
* Fusing the element-wise passes (RMSNorm, GELU, rotary positions, residual additions) into the GEMM epilogues.
  Each pass currently reads and writes the activations once more.
* Prefill. Each prompt position goes through the decode kernel, which is quadratic in the prompt length. Routing
  prefill through the blocked training attention would remove most of that gap.
* An activation workspace reused across steps instead of allocating every step.
