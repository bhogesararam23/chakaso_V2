# Hardware targets

Status: Implemented for runtime CPU instruction-set dispatch, host detection (`chakaso-rs hw`), the device
catalog (`configs/hardware/devices.json`) and the roofline planner (`chakaso-rs kv-plan`). Planned for every
GPU, AMX, SVE and Metal backend described below. Decision: [ADR-0058](../decisions/ADR-0058-runtime-cpu-dispatch-and-the-accelerator-backend-seam.md).
The SK hynix memory study is [`hardware-memory-plan.md`](hardware-memory-plan.md).

For each device family this document answers two questions: what limits this model there, and what the code has
to do about it. Figures come from the catalog, which keeps a source and a `confirmed` flag for each one. Details
marked *(not re-verified)* are from vendor architecture documentation as generally published. They were not
checked against a primary source when this document was written (2026-12-25), so confirm them before writing a
kernel that depends on them.

## 1. The rule every device obeys

Per generated token at batch size *B*, a decoder moves `weights + B x KV(context)` bytes and does about
`B x (2 x parameters + 4 x layers x context x d_model)` floating-point operations. Divide each by the device's
bandwidth and compute; the larger quotient is the step time (`chakaso_core::hardware::roofline`).

* Batch-1 decode is bandwidth-bound on every device in the catalog. The fastest chip is the one that streams
  weights and cache fastest. Compute barely matters.
* At large batch with long context the cache dominates the bytes (checked by a test: at context 2,048 and
  batch 1,024 on an H100, the int8 cache is more than 20x the bf16 weights). That is why v2 has grouped-query
  attention and an int8 cache, on every target alike.
* Prefill and training are compute-bound. They are where matrix units (Tensor Cores, Matrix Cores, AMX, SME)
  pay off, and where float32 code is far from peak.

## 2. The devices

All rows are in [`configs/hardware/devices.json`](../../configs/hardware/devices.json) with their URLs. Peaks are
dense, never "with sparsity".

| Device | Memory | Bandwidth | Dense BF16 / FP8 | Matrix unit, programming | Confirmed |
| --- | --- | --- | --- | --- | --- |
| NVIDIA H100 SXM | 80 GB HBM3 | 3.35 TB/s | 989 / 1,979 TFLOPS | Tensor Cores; CUDA | yes |
| NVIDIA H200 | 141 GB HBM3e | 4.8 TB/s | 989 / 1,979 | Tensor Cores; CUDA | yes |
| NVIDIA B200 | 180 GB (also listed 192) | 8 TB/s (also 7.7) | 2,250 / 4,500 | 5th-gen Tensor Cores, FP4/FP6/FP8; CUDA | no: sources disagree |
| NVIDIA B300 | 288 GB | 8 TB/s | conflicting (2,250 or 3,500 BF16) | CUDA | no |
| NVIDIA RTX 5090 | 32 GB GDDR7, 512-bit, 28 Gb/s | 1.79 TB/s | — | CUDA | yes |
| AMD MI300X | 192 GB HBM3 | 5.3 TB/s | 1,307 / 2,615 | Matrix Cores; ROCm/HIP; FP8 = FNUZ | yes |
| AMD MI325X | 256 GB HBM3E | 6.0 TB/s | 1,307 / 2,615 | ROCm/HIP; FNUZ | yes |
| AMD MI355X | 288 GB HBM3E | 8.0 TB/s | ~2,500 / ~5,000 | ROCm/HIP; FP8 = OCP | no: BF16 listed 2.3 and 2.5 PF |
| Google TPU7x Ironwood | 192 GB HBM | 7.37 TB/s | — | MXU systolic arrays; XLA | yes |
| Apple M4 Max | up to 128 GB unified | 546 GB/s (410 binned) | — | GPU + Neural Engine; Metal/MLX | yes |
| Apple M3 Ultra | up to 512 GB unified | 819 GB/s | — | Metal/MLX | yes |
| Intel Xeon 6980P (Granite Rapids) | DDR5/MRDIMM | ~614 GB/s/socket (DDR5-6400 theoretical) | — | AVX-512 + AMX (BF16, INT8) | no: channel counts disagree |
| AMD EPYC 9965 (Turin, Zen 5c) | 12 x DDR5-6000 | ~576 GB/s/socket theoretical | — | AVX-512 (BF16, VNNI) | no |
| AWS Graviton4 (Neoverse V2) | 12 x DDR5 | 536.7 GB/s/socket (one core: 37 GB/s) | — | SVE2 at 128 bits, BF16, I8MM | yes |

What the planner says for a hypothetical 0.87 B-parameter configuration (24 layers, d = 2048, 4 kv heads of
width 128; not trained here) at context 2,048, bf16 weights and an int8 cache, batch 1: ~1,900 tok/s
ceiling on an H100 (1,867), ~3,000 on an MI300X (2,954), ~4,500 on a B200 or MI355X (4,459), ~320–340 on a
Xeon 6 or EPYC socket, ~300 on an M4 Max (304). The configuration is committed as
[data/planner-0.87b-config.json](data/planner-0.87b-config.json) and the planner's full output as
[data/planner-0.87b-context2048-batch1.json](data/planner-0.87b-context2048-batch1.json):

```bash
chakaso-rs kv-plan --model-config docs/v2/data/planner-0.87b-config.json --context 2048 --weights bf16 --kv int8
```

![Computed decode ceilings for a 0.87B-parameter configuration](../assets/charts/decode-ceilings.svg)

![Host detection and the planner's GPU table, recorded in real time](../assets/media/hardware.gif)

## 3. Family by family

### NVIDIA GPUs (Hopper H100/H200, Blackwell B200/B300, GeForce RTX 50)

* Execution model: 32-thread warps; Tensor Cores take tiles from shared memory/registers *(not
  re-verified: Hopper adds asynchronous warpgroup MMA and the Tensor Memory Accelerator; Blackwell adds FP4/FP6
  and a new tensor-core instruction family)*.
* What decode needs: paged attention that reads each (layer, kv head) block with fully coalesced 16-byte
  vector loads per thread. At head width 128 in bf16, v2's 16-token block is 4 KiB, a whole number of
  warp-wide transactions. It also needs split-K over long contexts ("flash-decoding") so that one sequence
  occupies more than one SM.
* What training and prefill need: BF16/FP8 GEMMs on Tensor Cores (cuBLASLt first, hand-written later), a
  fused flash-attention forward/backward, fused RMSNorm/rotary/GELU epilogues. A float32 port of today's C++
  would waste the hardware.
* Precision: FP8 E4M3/E5M2 weights and cache are native from Hopper. FP4 is native on Blackwell.
* Plan: G1, a CUDA kernel library behind the same C ABI as the CPU one (`ck_*`), selected per device.

### AMD Instinct GPUs (CDNA 3 MI300X/MI325X, CDNA 4 MI355X) and Radeon

* Execution model: *(not re-verified)* 64-wide wavefronts on CDNA (RDNA client GPUs also run 32-wide), Matrix
  Core MFMA instructions, LDS per compute unit (64 KB on CDNA 3, reported larger on CDNA 4), and a large Infinity
  Cache in front of HBM on MI300.
* The difference that touches the model format: MI300X and MI325X use the FNUZ FP8 encoding and MI355X uses
  OCP FP8 ([ROCm docs](https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/workload.html)).
  OCP FP8 is also what NVIDIA uses. A checkpoint or KV cache stored in "FP8" is therefore not portable between
  CDNA 3 and CDNA 4/NVIDIA without naming the variant. v2's safetensors format (ADR-0055) must record the
  encoding as part of the dtype, never just "F8".
* Plan: G2, the CUDA kernels ported with HIP (largely a mechanical translation), with wavefront-64 tiling and
  hipBLASLt for GEMM. Capacity (192–288 GB) makes these the parts where the most sequences fit per device.

### Intel Xeon (Sapphire/Emerald/Granite Rapids)

* Vector and matrix units: AVX-512 everywhere, plus AMX: tile registers and a tile multiply for BF16 and
  INT8 *(not re-verified: 8 tiles of up to 16 rows x 64 bytes; FP16 added with Granite Rapids; Linux must grant
  tile state per process with `arch_prctl`)*.
* This repository's own host has it. `chakaso-rs hw` on the 4-vCPU Xeon that measured v2 reports `amx-bf16`,
  `amx-int8`, `amx-tile`, `avx512bf16` and `avx512fp16`, and so does GitHub's CI runner (Xeon 6975P-C).
* Memory: 8–12 DDR5 channels per socket, with MRDIMM on Granite Rapids. Batch-1 decode of a small model is
  bandwidth-bound at ~600 GB/s per socket; NUMA placement of the weights decides whether a second socket helps.
* Built (C1): an AMX-BF16 GEMM, opt-in with `--precision bf16`
  ([ADR-0059](../decisions/ADR-0059-opt-in-bf16-matrix-multiplies-on-amx.md)). B is converted to the VNNI-packed
  bf16 layout once per multiply and accumulation is float32. On the development host it raised training from
  6,218–6,919 to 8,494–8,616 tok/s. That is faster than PyTorch float32 and slower than PyTorch's bf16 autocast
  (PERFORMANCE.md). Next steps: convert weights once per optimizer step instead of once per multiply, and speed
  up the transposed-A conversion that dominates the output head's weight gradient.

### AMD EPYC and Ryzen (Zen 4, Zen 5)

* AVX-512 on both generations, with BF16 and VNNI, and no AMX *(not re-verified: Zen 4 executes 512-bit
  operations on 256-bit units; server and desktop Zen 5 have a full 512-bit datapath)*. v2's AVX-512 GEMM build
  is the right default on both, and runtime dispatch selects it.
* Memory: 12 DDR5 channels per socket on Turin. L3 is per CCD, so threads that share a weight panel should
  share a CCD: a scheduling rule for the Rust layer, not the kernels.
* Plan: C2, an AVX512-BF16 GEMM (`vdpbf16ps`), shared with Intel CPUs that have it but no AMX.

### Arm servers and SoCs (Graviton, Neoverse, Ampere, Apple CPU cores)

* NEON is universal (128-bit), and v2's baseline GEMM build vectorizes 4-wide with it. SVE/SVE2 width
  varies by implementation: 256-bit on Graviton3, 128-bit SVE2 on Graviton4. Kernels must be vector-length
  agnostic, not compiled for one width. BF16 and I8MM add 2x4 by 4x2 matrix multiply-accumulate
  instructions *(not re-verified: BFMMLA, SMMLA)*.
* Plan: C3, SVE2/I8MM GEMM and int8 decode kernels, measured on Graviton4.

### Apple Silicon (M-series)

* Unified memory at 546–819 GB/s is CPU-visible, so the CPU build runs as is. The bandwidth is GPU-class only
  from the GPU side.
* Plan: A1, Metal kernels (or MLX as the host framework) for decode, loading the same safetensors directory.
  Research, because it needs a Mac to measure on.

### Google TPU (Ironwood) and other accelerators

* TPUs are programmed through XLA (JAX, PyTorch/XLA), with Pallas for custom kernels. There is no C ABI to port
  to. The path is a JAX implementation of the same architecture that loads v2's safetensors directory.
  Research.
* Not studied with figures: Intel Gaudi, AWS Trainium/Inferentia, Qualcomm and phone NPUs,
  Cerebras, Groq, Tenstorrent. They are named so the list is honest about its edges, not because a plan exists.

## 4. What changed in the code because of this study

1. Runtime CPU dispatch (Implemented). The GEMM micro-kernel is compiled three times on x86-64 (AVX-512,
   AVX2+FMA, SSE2 baseline), each with its own flags, and `ck_gemm` picks the widest the CPU reports
   (`CHAKASO_ISA` forces one). A portable build (`CHAKASO_PORTABLE=1`) therefore no longer gives up AVX-512 on
   Xeon and EPYC servers. Measured single-thread on this host: generic 16.5–20.5, AVX2 45.6–54.6, AVX-512
   55.6–64.2 GFLOP/s. Every build is tested against the float64 reference.
   On GitHub's runner (run [`51679593555`](https://github.com/bhogesararam23/chakaso_V2/actions/runs/51679593555), an
   Intel Xeon 6975P-C reporting AVX-512 and AMX) the portable CI build selected `avx512` as well, and its tests
   passed.
2. Host detection (Implemented). `chakaso-rs hw` and `chakaso_native.host_info()` report the vendor, the
   brand, AVX-512 subsets, AVX512-BF16/FP16, AMX (from CPUID leaf 7), NEON/SVE/SVE2/BF16/I8MM on Arm, cores,
   memory and the selected GEMM build.
3. The device catalog and the roofline planner (Implemented). `kv-plan` covers every device above, with
   weight and cache precision as arguments and filters by id, kind or vendor.
4. Rules carried into the KV-cache design ([`kv-cache.md`](kv-cache.md)). Blocks stay
   `[block_tokens][head_dim]` per (layer, kv head), which is coalesced on GPUs, burst-aligned on HBM/LPDDR and
   cache-line aligned on CPUs. A quantized cache must name its encoding (int8 with scale, FP8 E4M3 OCP or FNUZ).
   Grouped-query attention is the first lever on every device, because every device is bandwidth-bound at
   decode.

## 5. Backend phases

| Phase | Target | What | Exit measurement | Status |
| --- | --- | --- | --- | --- |
| C0 | x86-64 | runtime AVX-512/AVX2/baseline GEMM dispatch, host detection, planner | GEMM per ISA (above); parity unchanged | Implemented |
| C1 | Intel Xeon with AMX (this host) | AMX-BF16 GEMM for training and prefill, opt-in ([ADR-0059](../decisions/ADR-0059-opt-in-bf16-matrix-multiplies-on-amx.md)) | tok/s against PyTorch+oneDNN; loss delta vs float32 | Implemented (measured in PERFORMANCE.md) |
| C2 | AMD Zen 4/5, Intel without AMX | AVX512-BF16 GEMM | same | Planned |
| C3 | Arm (Graviton4) | SVE2/I8MM GEMM, int8 decode | tok/s on Graviton4 | Planned |
| G1 | NVIDIA | CUDA library behind the `ck_*` ABI: paged decode attention, cuBLASLt GEMM, flash-attention training | parity vs CPU build; tok/s vs vLLM-class baselines | Planned |
| G2 | AMD Instinct | HIP port of G1, wavefront-64 tiling, FNUZ/OCP FP8 named | same, on MI300X | Planned |
| A1 | Apple | Metal or MLX decode | tok/s against the planner's ceiling | Research |
| T1 | TPU | JAX implementation loading v2's safetensors | loss parity | Research |

A GPU kernel library joins the same seam the CPU one uses: each backend is a separate library exporting the
`ck_*` functions with device pointers, selected once per process, and held to the same parity checks
(ADR-0058).
