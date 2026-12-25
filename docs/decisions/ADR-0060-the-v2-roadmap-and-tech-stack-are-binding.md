# ADR-0060: the v2 roadmap and tech stack are binding

- Status: Accepted (2026-12-25)
- Date: 2026-12-25
- Related: [ADR-0033](ADR-0033-model-centred-product-contract.md), [ADR-0054](ADR-0054-native-core-rust-and-cpp.md),
  [`docs/v2/ROADMAP.md`](../v2/ROADMAP.md), [`docs/v2/TECH_STACK.md`](../v2/TECH_STACK.md)

## Context

The owner asked for a roadmap and a tech stack, and for later work to follow both. v2 now has three languages, a
research survey with many candidate mechanisms, and no written rule for choosing among them.

## Decision

Work follows `docs/v2/ROADMAP.md` in order, and code follows `docs/v2/TECH_STACK.md`. Either document changes only
in a commit that says why. `tests/test_tech_stack.py` enforces the dependency list and the rule that C++ kernels
start no threads. `AGENTS.md` tells any coding agent to read both first.

## Consequences

A new idea waits its turn or changes the roadmap with evidence. The test cannot check judgement, such as whether a
Python loop sits on a hot path; review does that.
