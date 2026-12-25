# Architecture decision records

Chakaso is a long-running research project. Most of its cost is in decisions
that were made early and then forgotten: why the model boundary looks the way it
does, why retrieval owns source identity, why a dependency was accepted. A
decision record is the cheapest way to keep that reasoning attached to the code.

## What belongs here

Write a record when a decision:

- constrains future code (an interface, a boundary, a storage format, a
  dependency, a version baseline), or
- is expensive to reverse, or
- has plausible alternatives that a future contributor would otherwise
  re-litigate.

Do not write a record for a rename, a bug fix, or a formatting choice. Do not
write a record for a decision nobody made.

## What does not belong here

Records describe decisions, not status. Current implementation status lives in
[`../agent/CURRENT_STATE.md`](../agent/CURRENT_STATE.md). A record that says
"Accepted" means the project is committed to the direction, not that the code
exists.

## Numbering and status

Records are numbered `ADR-NNNN` sequentially and never renumbered. The first
three records formalize decisions that were fixed before this repository
existed, so they are dated with the rest of the founding set.

A record's status is exactly one of:

| Status | Meaning |
| --- | --- |
| Proposed | Written down, not yet binding. |
| Accepted | Binding. The code is expected to follow it. |
| Rejected | Considered and deliberately not adopted. Kept so it is not re-proposed. |
| Superseded | Replaced by a later record, which must be linked. |
| Deprecated | Still binding on existing code, but no longer recommended for new code. |

A record is not edited after acceptance except to correct an error or to update
its status line. Changing a decision means writing a new record that supersedes
the old one.

## Format

```markdown
# ADR-NNNN: Title

- Status: Accepted
- Date: YYYY-MM-DD
- Supersedes: (optional) ADR-NNNN
- Superseded by: (optional) ADR-NNNN

## Context

The situation that produced the decision.

## Problem

The specific question that had to be answered.

## Options considered

- **Option** — what it means, what it costs.

## Decision

What was chosen, stated so it can be enforced.

## Reasoning

Why this option won.

## Trade-offs

What is given up. Every real decision gives something up.

## Rejected alternatives

Why the other options lost.

## Consequences

What this forces on the rest of the project, including follow-up decisions it
creates.
```

## Index

| Record | Title | Status |
| --- | --- | --- |
| [ADR-0001](ADR-0001-local-first-runtime.md) | Local-first runtime with no commercial inference or search dependency | Accepted |
| [ADR-0002](ADR-0002-language-model-boundary.md) | The application depends on a language-model boundary, not a model | Accepted |
| [ADR-0003](ADR-0003-evidence-identifier-ownership.md) | The retrieval layer owns evidence identifiers; the model only references them | Accepted |
| [ADR-0004](ADR-0004-apache-2.0-license.md) | Apache-2.0 as the project license | Accepted |
| [ADR-0005](ADR-0005-src-layout.md) | src-layout Python package | Accepted |
| [ADR-0006](ADR-0006-toml-configuration.md) | TOML configuration parsed with the standard library | Accepted |
| [ADR-0007](ADR-0007-content-derived-identifiers.md) | Evidence identifiers are derived from content, not assigned at random | Accepted |
| [ADR-0008](ADR-0008-transactional-turns.md) | A turn either completes or the conversation is unchanged | Accepted |
| [ADR-0009](ADR-0009-unresolved-references-are-recorded.md) | A reference the model was not given is recorded, not fatal | Accepted |
| [ADR-0010](ADR-0010-section-bounded-chunks.md) | Chunks are section-bounded and do not overlap | Accepted |
| [ADR-0011](ADR-0011-typed-source-references.md) | Source identity is a typed reference, not a URL | Accepted |
| [ADR-0012](ADR-0012-optional-bounded-fetcher.md) | The fetcher is an optional, explicitly-bounded adapter | Accepted |
| [ADR-0013](ADR-0013-benchmark-identity-and-versioning.md) | Benchmark cases have a stable identity and a content-derived version | Accepted |
| [ADR-0014](ADR-0014-claim-representation.md) | A claim is a first-class, content-identified unit; status is evaluation, not truth | Accepted |
| [ADR-0015](ADR-0015-grounding-boundary.md) | Grounding is a boundary; structural evaluation never claims semantic support | Accepted |
| [ADR-0016](ADR-0016-correction-decision-rule.md) | The correction decision is an explicit, evidence-driven rule | Accepted |
| [ADR-0017](ADR-0017-answer-identity.md) | Answer identity is a per-event identifier, not a content hash | Accepted |
| [ADR-0018](ADR-0018-answer-persistence.md) | Answer persistence is an append-only store boundary, in-memory for now | Accepted |
| [ADR-0019](ADR-0019-semantic-grounding-boundary.md) | Semantic grounding is a boundary with only a fixture implementation today | Accepted |
| [ADR-0020](ADR-0020-experiment-artifacts.md) | Experiments are content-fingerprinted, environment-separated research artifacts | Accepted |
| [ADR-0021](ADR-0021-sqlite-answer-store.md) | Durable answer storage is a SQLite backend behind the existing store boundary | Accepted |
| [ADR-0022](ADR-0022-query-planner-boundary.md) | Query planning is a deterministic decision boundary, not a model | Accepted |
| [ADR-0023](ADR-0023-dense-retrieval-boundary.md) | Dense retrieval is an embedding boundary with an exact index; the only embedding is a non-semantic double | Accepted |
| [ADR-0024](ADR-0024-hybrid-rank-fusion.md) | Hybrid retrieval fuses lexical and dense results by reciprocal rank fusion | Accepted |
| [ADR-0025](ADR-0025-retrieval-aware-runtime.md) | The retrieval-aware conversation runtime is a thin coordinator, not a monolith | Accepted |
| [ADR-0026](ADR-0026-application-composition-root.md) | The application composition root is a thin, injectable layer separate from the runtime | Accepted |
| [ADR-0027](ADR-0027-semantic-evaluation-contract.md) | The semantic-evaluation contract carries evaluator version and an explicit error outcome; no real evaluator is simulated | Accepted |
| [ADR-0028](ADR-0028-answer-evaluation-provenance.md) | An answer persists the historical evaluation it reached; the live view stays recomputed | Accepted |
| [ADR-0029](ADR-0029-explicit-reassessment-trigger.md) | Reassessment is triggered by an explicit identifier and composed at the application root | Accepted |
| [ADR-0030](ADR-0030-minimal-optional-training-dependency.md) | A minimal, optional numerical dependency (numpy in a `[train]` extra) gates any from-scratch training | Accepted |
| [ADR-0031](ADR-0031-grounded-answer-evaluation-workload.md) | The grounded-answer evaluation workload is self-authored, provenance-bearing data | Accepted |
| [ADR-0032](ADR-0032-retrieval-evidence-sufficiency.md) | Evidence sufficiency is a deterministic, corpus-statistical decision at the retrieval boundary | Accepted |
| [ADR-0033](ADR-0033-model-centred-product-contract.md) | Chakaso is a language-model project; the Python API is its primary interface | Accepted |
| [ADR-0034](ADR-0034-optional-pytorch-model-extra.md) | PyTorch is admitted as an optional `[nn]` extra for the model path | Accepted |
| [ADR-0035](ADR-0035-transformer-checkpoint-format.md) | A Transformer checkpoint is one checksummed file that carries its tokenizer inline | Accepted |
| [ADR-0036](ADR-0036-corpus-snapshot-recovery-from-history.md) | A recorded corpus is recovered from the revision that pinned it, not re-pinned from the tree | Accepted |
| [ADR-0037](ADR-0037-reference-model-sized-by-measured-throughput.md) | The reference model is a rotary decoder sized by measured throughput, with a token-matched comparison arm | Accepted |
| [ADR-0038](ADR-0038-local-http-serving-adapter-from-the-standard-library.md) | The local serving adapter is standard-library HTTP, bound to loopback, and serves only a trained model | Accepted |
| [ADR-0039](ADR-0039-three-level-model-release-gate.md) | A model release is gated at three levels — contract, reproducible integration, useful behaviour — and the level is awarded on evidence in the model card | Accepted |
| [ADR-0040](ADR-0040-document-boundary-attention-masking.md) | Document-boundary attention masking is an opt-in training option, off by default until a controlled experiment measures it | Accepted |
| [ADR-0041](ADR-0041-next-training-target-general-base-with-technical-mixture.md) | The next training target is a general base with a technical mixture, and the next unit is an equal-token data experiment, not an architecture change | Accepted |
| [ADR-0042](ADR-0042-held-out-means-held-out-works.md) | A held-out score is held out by work, not by chunk; the whole-work split is opt-in and every report states whether it ran | Accepted |
| [ADR-0043](ADR-0043-training-stages-are-separated-by-what-changes-and-entered-by-gates.md) | Base pretraining, mid-training and post-training are separated by what changes, and each is entered through a measured gate | Accepted |
| [ADR-0044](ADR-0044-a-vocabulary-a-record-cites-is-committed-beside-it.md) | A vocabulary that a measured record cites and that no command can refit is committed beside the record, as an input rather than a cache | Accepted |
| [ADR-0045](ADR-0045-training-composition-is-declared-as-a-share-of-the-token-budget.md) | A training mixture is declared as a share of the token budget, drawn as nested prefixes of seeded shuffles, and reported as realised | Accepted |
| [ADR-0046](ADR-0046-checkpoint-records-the-tokenizer-frequency-floor-as-an-optional-field.md) | A checkpoint records the tokenizer's frequency floor as an optional field, and says "unrecorded" when it is not | Accepted |
| [ADR-0047](ADR-0047-a-pinned-corpus-declares-the-digest-of-the-text-it-ingests.md) | A pinned corpus declares the digest of the text it ingests, and where its raw bytes live is left to the owner | Accepted in part |
| [ADR-0048](ADR-0048-the-pre-tokenizer-is-a-named-part-of-a-vocabulary-s-identity.md) | The pre-tokenizer is a named part of a vocabulary's identity, and a space-prefixed rule is available | Accepted |
| [ADR-0049](ADR-0049-a-runs-optimizer-settings-are-declared-not-inherited.md) | A run names its optimizer's betas, epsilon and decay policy instead of inheriting them, and can exempt the one-dimensional parameters from decay | Accepted |
| [ADR-0050](ADR-0050-a-run-can-write-usable-models-at-declared-points-on-its-curve.md) | A run can write a usable model at each declared evaluation point, so one training curve can be measured at several learning stages | Accepted |
| [ADR-0051](ADR-0051-the-space-prefixed-pre-tokenizer-is-adopted-and-a-run-stops-inheriting-one.md) | The space-prefixed pre-tokenizer is adopted as the rule a new fit uses when its caller names none, a protocol that fits a vocabulary must name its rule, and an artifact that names none means the day it was written, not today | Accepted |
| [ADR-0052](ADR-0052-an-analysis-prints-the-verdict-its-record-declared-or-none-at-all.md) | An analysis computes facts and prints the verdict letter the calling record declared — or no letter at all; the outcome vocabulary is a committed file, never a constant in shared code | Accepted |
| [ADR-0053](ADR-0053-a-seed-study-recovers-its-own-interrupted-run-and-a-resume-point-attests-its-run.md) | A seed study discovers the checkpoint its own interrupted run wrote, by the path that run would have written it to; a resume point attests its experiment and its document split and recovery refuses one that attests neither; and the plan's `resume_from` path is not a condition the protocol digest covers | Accepted |
| [ADR-0054](ADR-0054-native-core-rust-and-cpp.md) | v2: the model's computation moves to a native core — C++ kernels behind a C ABI, Rust for the model, training, tokenizer and all parallelism, Python as the library layer | Accepted |
| [ADR-0055](ADR-0055-safetensors-model-directory.md) | v2: a model is a safetensors directory under v1's tensor names, with the vocabulary beside it and an optional optimizer file | Accepted |
| [ADR-0056](ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md) | v2: grouped-query attention is a configuration field (absent = v1), and the key/value cache is a fixed, paged, optionally int8 pool | Accepted |
| [ADR-0057](ADR-0057-what-stays-in-python.md) | v2: provenance, research method and integration stay in Python; the seam is `chakaso.native` and the `chakaso_native` extension | Accepted |
| [ADR-0058](ADR-0058-runtime-cpu-dispatch-and-the-accelerator-backend-seam.md) | v2: CPU kernels are built per instruction set and dispatched at run time; accelerator backends (CUDA, then HIP) join as libraries behind the same `ck_*` C ABI; devices are catalogued data; a quantized dtype names its encoding | Accepted |
| [ADR-0059](ADR-0059-opt-in-bf16-matrix-multiplies-on-amx.md) | v2: bf16 matrix multiplies on Intel AMX are an opt-in precision; float32 stays the default and the parity bar; attention, weights and optimizer state stay float32 | Accepted |
| [ADR-0060](ADR-0060-the-v2-roadmap-and-tech-stack-are-binding.md) | v2: work follows docs/v2/ROADMAP.md and code follows docs/v2/TECH_STACK.md; changes to either say why | Accepted |
