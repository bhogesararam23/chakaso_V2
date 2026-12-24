# ADR-0057: what stays in Python, and how it reaches the native core

- Status: Accepted (2026-12-25; implemented in the same change, v2)
- Date: 2026-12-25
- Related: [ADR-0033](ADR-0033-model-centred-product-contract.md), [ADR-0054](ADR-0054-native-core-rust-and-cpp.md)

## Decision

**Ported to the native core** — the parts whose cost is computation: tokenizer fitting and encoding; the
decoder's forward and backward; AdamW and the schedules; packing; the training loop; the key/value cache;
cached generation; sampling; scoring; checkpoint I/O.

**Kept in Python** — the parts whose value is provenance, research method or integration, where an interpreter and
a garbage collector cost nothing that matters:

* corpus manifests, licence records, snapshot recovery from Git history, drift refusal, corpus acquisition
  (`chakaso.training.manifest`, `snapshot`, `dataset_catalog`, `corpus_archive`, `scripts/acquire_*`);
* experiment protocols, seed studies, paired statistics, verdict analyses, probes, quality and generation
  evaluation (`chakaso.training.seed_study`, `paired_*`, `quality_eval`, `scripts/analyse_*`);
* the conversation runtime, retrieval, evidence, grounding, correction, the answer store, the HTTP adapter and
  the CLI (`chakaso.runtime`, `retrieval`, `evidence`, …, `serve`, `cli`);
* the v1 PyTorch model path itself, which remains the reference every native number is checked against.

**The seam** is `chakaso.native` (standard library only): v2 model-directory I/O, and `bindings()`, which returns
the compiled `chakaso_native` extension (`Tokenizer`, `Model`) or raises `NativeUnavailableError` — never a silent
fallback. Every compute call in the extension releases the GIL.

## Consequences

A v1 experiment still runs exactly as its record says (its code is untouched). A v2 run is a separate, named
thing: until a record is written for a native run before it runs, nothing the native trainer produces is an
experiment result (docs/v2/first-native-run.md says so of the first one).
