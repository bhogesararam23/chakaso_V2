# ADR-0059: bf16 matrix multiplies on Intel AMX, as an opt-in precision

- Status: Accepted (2026-12-25; implemented in the same change)
- Date: 2026-12-25
- Related: [ADR-0054](ADR-0054-native-core-rust-and-cpp.md), [ADR-0058](ADR-0058-runtime-cpu-dispatch-and-the-accelerator-backend-seam.md),
  [`docs/v2/hardware-targets.md`](../v2/hardware-targets.md) (phase C1), [`docs/v2/PERFORMANCE.md`](../v2/PERFORMANCE.md)

## Context

PyTorch trained the reference model faster than the native core on the development host, and that host and
GitHub's CI runner (a Xeon 6975P-C) both have AMX: tile registers and a bfloat16 tile multiply. Phase C1 of the
hardware plan was to use AMX for the matrix multiplies, the part of a training step that is compute-bound.

AMX multiplies bfloat16 inputs, which keep 8 significant bits against float32's 24. Using it changes the
numbers. The native core's correctness bar has been agreement with v1's float32 PyTorch model to about 1e-6, and
a bf16 path cannot meet that bar.

## Decision

1. GEMM precision is a process-wide setting with two values. `fp32` is the default and unchanged. `bf16` rounds
   both inputs of a multiply to bfloat16 (round to nearest even, as PyTorch converts) and accumulates in float32
   on AMX. It is selected with `chakaso-rs --precision bf16`, `CHAKASO_GEMM_PRECISION=bf16`,
   `chakaso_kernels::set_gemm_precision("bf16")` or `chakaso_native.set_gemm_precision("bf16")`. A request for
   `bf16` where AMX is missing, or the OS refuses tile state, fails and changes nothing. There is no silent
   fallback.
2. Only the matrix multiplies change. Weights, gradients, optimizer moments, activations, norms, the softmax
   and the loss stay float32. The same holds for PyTorch's mixed precision, so AdamW still updates float32
   master weights.
3. Attention's internal multiplies stay float32. They are small (K is the head width, 32), AMX tiles would mostly
   be padding, and keeping attention scores at full precision costs nothing measurable. Multiplies with
   m < 16, n < 16 or k < 32 stay float32 for the same reason, which keeps one-token decode on the float32 path.
4. B is converted and packed once per multiply, in parallel over column ranges, and the row blocks share it.
5. A training run records the precision it used in `train-config.json`, `report.json` and the checkpoint
   metadata (`gemm_precision`).

## Evidence (measured 2026-12-25 on the 4-vCPU development host)

* Kernel correctness: the AMX result equals the float32 product of the bf16-rounded inputs, within float32
  accumulation error, for all transposes, alpha and beta, ragged shapes and K up to 2,048. This holds both for
  the kernel alone (`chakaso-kernels` tests) and for the parallel pack-once path (`tests/bf16_amx.rs`).
* One training step against PyTorch float32, from identical weights (`scripts/bf16_accuracy.py`, output in
  `docs/v2/data/bf16-accuracy-2026-12-25.json`):

  | | loss difference | gradient relative L2 error | gradient cosine |
  | --- | ---: | ---: | ---: |
  | native bf16 | 1.9e-6 | 5.3e-3 | 0.999986 |
  | PyTorch bf16 autocast | 4.5e-5 | 6.6e-3 | 0.999978 |

  The native bf16 step is closer to float32 than PyTorch's own bf16 mode, probably because its attention stays
  float32. GitHub's CI runner (Xeon 6975P-C, AMX available) reproduced this in run
  [`51690585548`](https://github.com/bhogesararam23/chakaso_V2/actions/runs/51690585548): gradient cosine 0.999986
  for native bf16 against 0.999978 for PyTorch bf16, and every bf16 test ran rather than skipping.
* Training: the reference model with 2 kv heads trained twice for 400 steps, once in float32 and once in bf16,
  with the same seed, data, vocabulary and batch order. Across all nine evaluations (70,656 held-out positions
  each), the held-out loss differed by at most 0.00029 nats per token. Both runs ended at 4.08794. The bf16 run
  took 355 s against 508 s, evaluations included. This is one seed, and it is not an experiment record
  (`docs/v2/data/bf16-2026-12-25.json`).
* Speed: training at batch 32 x 256 went from 6,218–6,919 tok/s (float32) to 8,494–8,616 tok/s (bf16). In the
  same sitting PyTorch ran at 7,703–8,385 tok/s in float32 and 11,191–12,660 tok/s with bf16 autocast. The
  native bf16 path is faster than PyTorch float32 and slower than PyTorch bf16.

## Alternatives considered

* Making bf16 the default on AMX hardware. That would replace the float32 parity bar with a tolerance on every
  machine that has AMX, and make results depend on the CPU. It is rejected until an experiment record
  measures bf16 training against float32 across seeds.
* bf16 everywhere, attention included. This was the first version, and it made attention slower than float32.
* AVX512-BF16 (`vdpbf16ps`) for CPUs without AMX, such as AMD Zen 4 and Zen 5. That is phase C2, unchanged.
* Storing weights in bf16, which would halve the bytes read per decode step. That is a model-format decision
  (ADR-0055) and is deferred.

## Consequences

`fp32` stays the default and keeps v1 parity; `native_parity.py` is unchanged and still the bar. A bf16 run is
reproducible only on AMX hardware and is labelled as bf16 wherever it is recorded. The output head's weight
gradient remains the slowest bf16 multiply, because its transposed A is converted on every call
(PERFORMANCE.md).
