# ADR-0058: CPU kernels are dispatched by instruction set at run time, and accelerators join through the same C ABI

- Status: Accepted (2026-12-25; the CPU part implemented in the same change, the accelerator part Planned)
- Date: 2026-12-25
- Related: [ADR-0054](ADR-0054-native-core-rust-and-cpp.md), [ADR-0055](ADR-0055-safetensors-model-directory.md),
  [ADR-0056](ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md),
  [`docs/v2/hardware-targets.md`](../v2/hardware-targets.md)

## Context

The owner asked for the model to be built properly for NVIDIA and AMD GPUs, Intel and AMD CPUs, and everything
else. The hardware study (`docs/v2/hardware-targets.md`) found three things that constrain the code now:

1. v2's kernels were compiled for the build machine (`-march=native`). A portable binary fell back to SSE2 and
   lost the AVX-512 that every current Xeon and EPYC (Zen 4/5) server has: 17 against 62 GFLOP/s
   single-threaded on the measuring host.
2. The devices differ in matrix units (Tensor Cores, Matrix Cores, AMX, SVE/I8MM, MXU) and programming models
   (CUDA, HIP, C++ intrinsics, Metal, XLA). They agree on one thing: **decode is bandwidth-bound on all of them**,
   so the cache design (GQA, int8, paged blocks) is the same everywhere.
3. FP8 is not one format: CDNA 3 uses FNUZ, CDNA 4 and NVIDIA use OCP.

## Decision

1. **CPU: one binary, several builds of the hot kernel, selected at run time.** The GEMM micro-kernel source is
   compiled once per instruction set (x86-64: AVX-512 F/BW/VL/DQ+FMA, AVX2+FMA, SSE2 baseline), and
   `ck_gemm` dispatches on `__builtin_cpu_supports` the first time it runs. `CHAKASO_ISA` or
   `ck_gemm_set_isa` force one, refusing an ISA the CPU lacks. Every build is tested against the float64
   reference on every CI run whose CPU can execute it. New CPU paths (AMX-BF16, AVX512-BF16, SVE2/I8MM) are added
   as further builds behind the same dispatcher.
2. **Accelerators: a backend is a kernel library exporting the `ck_*` C ABI over device memory**, selected once
   per process by the Rust layer, with the model, cache, sampler and trainer logic unchanged above it. CUDA comes
   first, then HIP from the same source. Each is held to the same parity bar as the CPU build: v1's torch
   decoder from identical weights.
3. **No portability layer** (SYCL, Vulkan compute, WebGPU) is adopted first. The vendors' own toolchains (CUDA,
   HIP) reach the matrix units directly, and a layer can be added later behind the same ABI if a target needs it.
4. **A quantized dtype names its encoding**: int8-with-scale, FP8-E4M3-OCP, FP8-E4M3-FNUZ, and so on, in both
   the model directory and the cache configuration, before any FP8 path exists.
5. **Devices are data.** Peak figures live in `configs/hardware/devices.json` with sources and a `confirmed`
   flag, and the planner reads them. A figure is never hard-coded in a table in code.

## Alternatives considered

* **Keep `-march=native` and ship per-CPU binaries.** Leaves the user to choose a binary, and a wheel cannot.
* **GCC `target_clones`.** Clones one function, but the micro-kernel's register-tile width is a compile-time
  constant that must differ per ISA. Separate translation units with their own flags are explicit and also work
  with Clang.
* **One portable GPU abstraction first.** It would trail the vendor libraries on exactly the compute-bound
  phases (training and prefill) where GPUs matter most.

## Consequences

The MSVC build has only the baseline GEMM (its dispatch would need `__cpuid` instead of
`__builtin_cpu_supports`). The binary carries three GEMM builds (tens of KiB). No accelerator backend exists yet.
The phases and their exit measurements are in `docs/v2/hardware-targets.md` §5.
