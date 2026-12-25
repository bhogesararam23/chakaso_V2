# v2 roadmap

The order of work from here. It sits under v1's [roadmap](../roadmap.md): v1's phases about the application still
stand, and this covers the model path. It comes from the
[open-model research](../research/open-models-2026-12/05-chakaso-design.md).

## Rules

1. Milestones run in order. A later one starts early only if an earlier one is blocked on something outside the
   repository, and the block is written in the table.
2. A milestone is done when its exit criterion is met with a committed artifact. A description is not an artifact.
3. A model claim needs an experiment record written and pushed before its run: paired seeds, and a difference
   counts only if it exceeds 0.005 bits per character (the band derived from E2630's seed noise).
4. A negative result closes its milestone as well as a positive one.
5. Each new mechanism is off by default, and parity with v1 must be unchanged when it is off.

## Milestones

| ID | Milestone | Exit criterion | Status |
| --- | --- | --- | --- |
| R0 | Native core: kernels, model, cache, tokenizer, parity, CPU dispatch, bf16 | parity report and CI green | Done |
| R1 | Experiment tooling: the native trainer runs on v1's pinned splits and reports v1's metrics | on one checkpoint, the native evaluator and v1's scorer agree to 1e-4 bits per character ([report](../../experiments/E2637/evaluator-parity.json)) | Done |
| R2 | Grouped-query attention measured (E2637) | record with results for 8 against 2 key/value heads, 3 seeds; default decided by an ADR | In progress: [preregistered](../../experiments/E2637/record.md) |
| R3 | Muon against AdamW (E2638) | record with results; optimiser default decided | Not started |
| R4 | Gated attention output and query/key normalisation (E2639) | 2 x 2 record with results | Not started |
| R5 | Key/value cache sharing between layers (E2640) | record with loss against cache bytes | Not started |
| R6 | Context 1,024, then sliding-window layers (E2641, E2642) | records with loss and cache bytes | Not started |
| R7 | Decode speed: batched decode, blocked prefill, 4-bit cache | tokens per second against today's build; accuracy loss of the 4-bit cache measured | Not started |
| R8 | CUDA backend | parity on a GPU | Blocked: no GPU available to this project's development environment |
| R9 | A base model that writes usable text | a preregistered human-readable evaluation passes (K-001) | Not started; needs far more data and compute than R1 to R7 |

## Not on the roadmap

Mixture of experts, linear attention, looped layers, n-gram memory tables, multimodal input, reinforcement
learning and distillation. Reasons are in
[05-chakaso-design.md](../research/open-models-2026-12/05-chakaso-design.md). Adding one means changing this file
with the evidence that changed.
