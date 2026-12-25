# Chakaso v2 documentation

v2 is Chakaso v1 with its model computation rewritten in C++ and Rust. These documents cover the native core.
The v1 documents (training method, evaluation, experiment records, decisions up to ADR-0053) remain where they
were and still apply.

## Start here

| If you want to | Read |
| --- | --- |
| know what happens next, and with which tools | [ROADMAP.md](ROADMAP.md), [TECH_STACK.md](TECH_STACK.md) |
| understand how the native core is organised | [ARCHITECTURE.md](ARCHITECTURE.md) |
| build it, run a command, or call it from Python | [BUILDING.md](BUILDING.md) |
| know what moved from v1 and how it was checked | [PORTING.md](PORTING.md) |
| see how fast it is and where the time goes | [PERFORMANCE.md](PERFORMANCE.md) |
| understand the KV cache | [kv-cache.md](kv-cache.md) |
| see what the first native training run produced | [first-native-run.md](first-native-run.md) |
| plan for GPUs, server CPUs, Apple or TPUs | [hardware-targets.md](hardware-targets.md) |
| plan for SK hynix memory parts | [hardware-memory-plan.md](hardware-memory-plan.md) |

## Decisions

| Record | Decision |
| --- | --- |
| [ADR-0054](../decisions/ADR-0054-native-core-rust-and-cpp.md) | Inner loops in C++, everything around them in Rust, Python as the library layer |
| [ADR-0055](../decisions/ADR-0055-safetensors-model-directory.md) | A model is a safetensors directory under v1's tensor names |
| [ADR-0056](../decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md) | Grouped-query attention as a configuration field; a paged, optionally int8 KV cache |
| [ADR-0057](../decisions/ADR-0057-what-stays-in-python.md) | Provenance, research method and integration stay in Python |
| [ADR-0058](../decisions/ADR-0058-runtime-cpu-dispatch-and-the-accelerator-backend-seam.md) | CPU kernels chosen at run time; accelerators join through the same C interface |
| [ADR-0059](../decisions/ADR-0059-opt-in-bf16-matrix-multiplies-on-amx.md) | bf16 matrix multiplies on Intel AMX, opt-in; float32 stays the default and the parity bar |
| [ADR-0060](../decisions/ADR-0060-the-v2-roadmap-and-tech-stack-are-binding.md) | The roadmap and tech stack are binding |

## Data and media

| Path | Contents |
| --- | --- |
| [data/](data/) | The raw numbers behind the documents: benchmark results, the first run's log and report, planner input and output |
| [parity-report-2026-12-25.json](parity-report-2026-12-25.json) | The output of `scripts/native_parity.py` |
| [../assets/](../assets/README.md) | Charts drawn from `data/`, and terminal recordings, with a note on how each was made |

Status labels follow [../README.md](../README.md): Implemented, Experimental, Planned, Research, Unknown.
