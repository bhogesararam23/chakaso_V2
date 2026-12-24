# Hardware memory plan: SK hynix parts, and what they mean for the KV cache

Status: **Research** for the part figures and the porting phases; **Implemented** for the cache layout, the
int8 cache, grouped-query attention and the planner (`chakaso-rs kv-plan`) that the numbers below come from.
The GPUs, CPUs and other devices are studied in [`hardware-targets.md`](hardware-targets.md). The part figures
below now live in [`configs/hardware/devices.json`](../../configs/hardware/devices.json), which the planner reads.

*Correction, 2026-12-25 (second pass): the first planner counted the int8 cache's per-row scale twice
(1 + 8/head_dim bytes per value instead of 1 + 4/head_dim). The int8 figures below are recomputed with the
corrected planner.*

The owner's direction for v2 is that the model should eventually run on hardware built around SK hynix memory,
and that its key/value cache should be designed for that. This document studies the memory, derives what the
model's memory traffic looks like on it, and lays out the porting steps. Every part figure carries its source
and whether it was confirmed. Every model figure was computed by `chakaso-rs kv-plan` from the configuration.

## 1. Why memory decides this model's speed

Generating one token at batch size 1 reads **every weight once and every cached key/value once**, and does about
two floating-point operations per weight. That is roughly 0.5 FLOP per byte, a hundred times lower than any
accelerator's compute-to-bandwidth ratio. Decode is therefore **bandwidth-bound on every part below**, and two
numbers set its speed:

* **bytes per token** = weight bytes + KV bytes for the current context, and
* **memory bandwidth**.

That is why the v2 changes target bytes: grouped-query attention (fewer KV bytes per token), an int8 cache (a
quarter of float32's bytes) and a paged layout (every byte fetched is used). Prefill and training are
compute-bound, and the GEMM kernels serve those.

## 2. The parts

| Part | Interface | Per-pin rate | Bandwidth / unit | Capacity / unit | Source | Confirmed |
| --- | --- | --- | --- | --- | --- | --- |
| **HBM3E** 12-high | 1,024-bit | 9.6 Gb/s | ≈1.2 TB/s per stack (1,228.8 GB/s) | 36 GB | [semiinsight analysis](https://maily.so/semiinsight/posts/3jrkl673z51) | yes |
| **HBM4** 12-high | 2,048-bit | 8 Gb/s (JEDEC); SK hynix ships faster | ≈2 TB/s per stack at JEDEC rate | 36 GB | [heise](https://heise.de/-10643852), [The Register](https://www.theregister.com/2025/09/12/sk_hynix_hbm4_mass_production/) | yes (JEDEC rate) |
| **HBM4E** 12-high sample | 2,048-bit | up to 16 Gb/s | ≈4 TB/s per stack (arithmetic) | 48 GB | [StorageReview](https://www.storagereview.com/pl/news/sk-hynix-ships-12-high-hbm4e-samples-16gbps-per-pin-and-48gb-stacks), [Wccftech](https://wccftech.com/sk-hynix-previews-hbm4e-memory-at-computex/) | **no**: samples/preview |
| **GDDR6-AiM** (processing in memory) | x32 (2 × 16-bit channels) | 16 Gb/s | 64 GB/s per chip; PIM MAC throughput ≈1 TFLOPS per chip | 8 Gb (1 GB) per chip | [Hot Chips 2023](https://www.hc2023.hotchips.org/assets/program/conference/day1/PIM/HC35_SKhynix_DSM_YongkeeKwon_rev3.pdf), [Hot Chips 2024](https://www.hc2024.hotchips.org/assets/program/conference/day1/11_HC2024.SKhynix.GuhyunKim.rev920240822.pdf) | yes |
| **AiMX** card (GDDR6-AiM based) | PCIe accelerator | — | — | 32 GB card shown in 2024 | [SK hynix newsroom](https://news.skhynix.com/en/sk-hynix-presents-upgraded-aimx-solution-at-ai-hw-edge-ai-summit-2024/) | yes (capacity) |
| **LPDDR5T / LPDDR5X** package | x64 | 9.6 Gb/s (LPDDR5T) | 76.8 GB/s per x64 package | 16 GB | not found in a primary source this session | **no** |
| **CXL memory module (CMM-DDR5)** | CXL 2.0 x8 | — | ≈64 GB/s assumed | 96–128 GB | not found in a primary source this session | **no** |

The vendor's AiM performance claims (up to 16x faster, 80% less power) are SK hynix's own preliminary figures,
not independent measurements ([Tom's Hardware](https://www.tomshardware.com/news/sk-hynix-next-generation-ai-accelerator)).
Before any RTL or board work, every "no" above must be replaced with a datasheet figure.

### What the organisation of these parts implies

These are standard JEDEC structure, stated so the layout decisions below can be checked. They are not
datasheet values for a specific SKU.

* **HBM** splits each stack into many independent pseudo-channels: 32 on HBM3/3E, 64 on HBM4. Each one
  transfers a short burst of 32–64 B and has its own banks and open rows. Bandwidth is only reached when
  requests are spread across pseudo-channels and each burst is fully used. Scattered 4-byte reads waste most
  of every burst.
* **LPDDR5/5X** uses 16-bit channels with BL16/BL32 bursts (32 or 64 B per access) and roughly 2 KB rows per
  bank. A sequential stream within an open row costs far less than row switches.
* **GDDR6-AiM** puts a multiply-accumulate unit beside each bank, operating on a whole bank row at once. It
  is built for **matrix-vector products with the matrix resident in the DRAM**: exactly the weight GEMVs of
  batch-1 decode. Softmax and normalisation stay on a host or companion processor.

## 3. What this model needs (computed by `chakaso-rs kv-plan`)

**Reference model** (E2608 arm A: 3,413,760 parameters, 4 layers, 8 heads of width 32, context 256):

| | float32 KV | int8 KV (+ scales) | weights (float32) |
| --- | --- | --- | --- |
| multi-head (v1 architecture) | 8.0 KiB / token, 2.00 MiB at 256 tokens | 2.25 KiB / token, 0.56 MiB | 13.02 MiB |
| grouped-query, 2 kv heads (`reference-gqa`) | 2.0 KiB / token | 0.56 KiB / token | 11.52 MiB |

At this size the weights dominate a token's traffic (13 MiB against at most 2 MiB of cache). The whole model
fits in one GDDR6-AiM chip, and a CPU's last-level cache holds it. The bandwidth ceiling at batch 1 is ~86,000
tok/s on one HBM3E stack and ~4,500 tok/s on one AiM chip (float32 weights, int8 cache). These are planning bounds that ignore compute and
controller efficiency, not predictions.

**The same rules at a size worth building hardware for** (a hypothetical 0.87 B-parameter configuration: 24
layers, d = 2048, 16 heads of width 128, 4 kv heads, context 8,192; **not a model this project has trained**):

| | per token | at 8,192 tokens |
| --- | --- | --- |
| KV, float32 | 96 KiB | 768 MiB |
| KV, bf16 | 48 KiB | 384 MiB |
| KV, int8 + scales | 24.8 KiB | 198 MiB |
| weights, float32 / bf16 | — | 3.32 GiB / 1.66 GiB |

Here the cache at full context is 6–23% of the weight bytes, and it grows linearly with context and batch. At
batch 32 the float32 cache (24 GiB) passes the weights and decides how many sequences fit in one 36 GB HBM3E
stack. Grouped-query attention (4x here) and int8 (another ~3.9x) are therefore the difference between ~11 sequences
(16 kv heads, float32 cache, float32 weights) and ~178 (4 kv heads, int8 cache, bf16 weights) per stack.

## 4. How the implemented cache maps onto the memory

`chakaso_core::kvcache::PagedKvCache` ([`kv-cache.md`](kv-cache.md), [ADR-0056](../decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md)):

* **Block = 16 positions of one (layer, kv head), `[16][head_dim]` contiguous.** At head width 32 a block is
  2 KiB in float32 and 512 B in int8 (plus 64 B of scales). At head width 128 it is 8 KiB / 2 KiB. Every size is
  a whole number of 64 B bursts and lines, and a float32 block at width 32 is exactly one LPDDR5-class row. A
  decode step streams each head's blocks front to back, so every burst it opens is used.
* **Heads are separate blocks.** A controller can place different (layer, kv head) blocks on different
  pseudo-channels, so one decode step's reads spread across all of them instead of queueing on one.
* **A fixed pool reserved up front, with a free list.** This matches a device with a fixed carve-out and no
  allocator; exhaustion is reported, never grown.
* **int8 with one float32 scale per (position, head)** dequantizes inside the decode kernel's dot product. On
  AiM-class hardware it maps to integer MAC units; on HBM it divides the bytes per token by ~3.9 at head width 128 (3.6 at width 32).

## 5. Porting plan

| Phase | What | Status |
| --- | --- | --- |
| P0 | Native kernels behind a C ABI; Rust model, cache, trainer; v1 parity proved; paged int8 cache; grouped-query attention | **Implemented** (this change) |
| P1 | bf16 weights and activations in the kernels, int8 weight-only quantization; measure the loss cost of each against float32 on a held-out split; AMX/AVX-512-BF16 GEMM paths | Planned |
| P2 | A fixed-point golden model: the decode step in C with no libm and no floating point, bit-exact against an RTL testbench, with the tolerance to the float model measured | Planned |
| P3 | GDDR6-AiM mapping: the q/k/v/output and feed-forward GEMVs run in-memory with weights resident per bank; attention over the paged cache, softmax, norms and sampling on the host; block size matched to the AiM row | Research |
| P4 | HBM-attached accelerator: KV blocks sized to the pseudo-channel row, (layer, head) blocks interleaved across pseudo-channels, the cache pool as a device carve-out, prefix sharing between sequences by block reference | Research |
| P5 | CXL-attached cache tier: cold blocks of long contexts paged to a CXL module and fetched by block table | Research |

Each phase has a measurable exit: P1 is a loss delta on a held-out split, P2 an RTL equivalence run, and P3/P4
tokens per second and joules per token on a board. None of them is claimed before it is measured.
