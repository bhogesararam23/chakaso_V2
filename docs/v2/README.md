# Chakaso v2 documentation

v2 is v1 plus a native core. Start here:

| Document | What it answers |
| --- | --- |
| [PORTING.md](PORTING.md) | What moved to C++/Rust, what stayed in Python, and how every move was checked against v1 |
| [BUILDING.md](BUILDING.md) | How to build, test, train, generate and call the core from Python |
| [PERFORMANCE.md](PERFORMANCE.md) | Measured speed on one host against PyTorch, what was optimized and what remains |
| [kv-cache.md](kv-cache.md) | The paged, int8-capable, grouped-query key/value cache |
| [hardware-targets.md](hardware-targets.md) | NVIDIA and AMD GPUs, Intel/AMD/Arm CPUs, Apple, TPUs: what limits the model on each and the backend phases |
| [hardware-memory-plan.md](hardware-memory-plan.md) | SK hynix memory parts, the model's memory traffic on them, and the hardware porting phases |
| [first-native-run.md](first-native-run.md) | The first end-to-end native training run, and why it is not an experiment record |
| [parity-report-2026-12-25.json](parity-report-2026-12-25.json) | The raw output of `scripts/native_parity.py` behind PORTING.md's table |

Decisions: [ADR-0054](../decisions/ADR-0054-native-core-rust-and-cpp.md) (languages and responsibilities),
[ADR-0055](../decisions/ADR-0055-safetensors-model-directory.md) (model format),
[ADR-0056](../decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md) (KV cache),
[ADR-0057](../decisions/ADR-0057-what-stays-in-python.md) (the Python boundary),
[ADR-0058](../decisions/ADR-0058-runtime-cpu-dispatch-and-the-accelerator-backend-seam.md) (CPU dispatch and the accelerator seam).

Status labels follow [`../README.md`](../README.md): Implemented, Experimental, Planned, Research, Unknown.
