# Roadmap

The rule that ordered this roadmap — build the system before scaling the model,
and require each phase to produce a working artifact plus evidence that the next
phase is justified — was reversed by
[ADR-0033](decisions/ADR-0033-model-centred-product-contract.md): the model is now the
product and the system is one of its consumers, because P4, P5 and P10's remaining exit
criteria all need a model that generates, and scheduling them ahead of it kept deferring
the thing the project exists to build. The rest of the discipline is unchanged: a phase
is done when its exit criteria are met on evidence, never by assertion, and the criteria
are written so a phase cannot declare itself done.

The model path's current order of work is [v2/ROADMAP.md](v2/ROADMAP.md).

## Phases

| Phase | Milestone | Exit criteria | Status |
| --- | --- | --- | --- |
| P0 | Specification | Architecture, interfaces, constraints and evaluation plan written down | Done |
| P1 | Repository foundation | Package builds, tests and static checks pass in CI, decisions recorded | Done |
| P2 | Local conversational shell | Model interface with a local implementation; conversation state; CLI that holds a conversation | Done (over the deterministic double — no real model) |
| P3 | Local retrieval | Documents can be ingested, indexed and retrieved as evidence with stable identifiers | Done (lexical; dense/hybrid are experimental fixtures) |
| P4 | Web-grounded answers | Permitted public retrieval produces source-linked answers with verified citations | Partial — bounded opt-in fetcher and narrow HTML ingestion exist; no default path fetches, and no model turns retrieved evidence into a cited answer |
| P5 | Correction loop | Challenge → reassessment → correction works on fixed tests | Partial — the decision rule, reassessment over a stored answer, an explicit identifier trigger and a correction development benchmark pass on synthetic tests; no revised prose (no model) and no autonomous loop |
| P6 | Evaluation harness | Automated grounding, citation, retrieval and conversation benchmarks | Partial — retrieval, correction, strategy-comparison and semantic-evaluation development benchmarks plus structural claim/citation/grounding/answer evaluation exist over synthetic fixtures; no real-workload or model-quality benchmark |
| P7 | Training pipeline | Tokenizer, data, configuration and checkpoint pipeline runs end to end | **Done** — E2605 ran the whole pipeline end to end on a real, content-pinned corpus (71 documents): manifest → document split → learned byte-pair subword tokenizer → sequence packing → Transformer → mini-batch AdamW with warmup, clipping, early stopping and bit-identical resume → checksummed checkpoint → held-out metrics → `load_model`. What it does *not* include is scale: the corpus is one author's prose and the run was one seed |
| P8 | Chakaso-0 | Tiny model trains from random initialisation and learns a controlled corpus | Achieved as a measured experiment and put on a spread — E2601 trained a 984-parameter character model from random init that lowers held-out loss below uniform/unigram baselines, and E2605 trained a 643,840-parameter subword Transformer that reaches 1.8657 bits per character on held-out documents against 3.1343 for the character model. E2606 re-ran that protocol over five pre-declared seeds (**1.8794 ± 0.0077** against **3.0937 ± 0.0267**, seed 7 reproducing E2605's artifact tensor for tensor) and E2607 repeated it on externally licensed prose (**2.0176 ± 0.0118** against **3.2218 ± 0.0153**), so the result is no longer one draw on one corpus. Both are learning-loop demonstrations, not useful models |
| P9 | Chakaso Base | Small model reaches useful language-model baselines | **Half met, and the half that matters is not met.** E2608's arm A — a 3,413,760-parameter rotary decoder on 919 licensed documents — reaches **1.6865 bits per character**, below its own unigram (3.2263) and uniform (5.5661) baselines and below the measured transformer design (1.9043) at the identical token budget; it is released as `chakaso-base@0.1.0`. "Useful" is a different baseline: its generations have mean bigram repetition 0.5538, every measured sample hit its token bound, and Level 3 is withheld in [MODEL_CARD.md](../MODEL_CARD.md). Both arms selected the step ceiling with validation still falling, so even the loss figure is a floor |
| P10 | Chakaso Grounded | Instruction, grounding and correction behaviour improve on internal benchmarks | Not started |
| P11 | Domain selection | A defensible niche is chosen using explicit criteria | Not started |
| P12 | Domain adaptation | Specialized dataset and benchmark established | Not started |
| P13 | Research release | Model, code, evaluation and limitations published together | **Met as a contract, not as a download.** The model (a release directory with a verified artifact and a `chakaso-model-release/1` contract), the code that produced it (an experiment record with its commands), the evaluation (held-out metrics plus generation statistics) and the limitations (five, stated in the contract itself, quoted in [MODEL_CARD.md](../MODEL_CARD.md)) exist together and are reproducible from a clean install. What has not been published is the weight bytes: they stay in git-ignored `data/` and are rebuilt from the record, because the repository's own 1 MiB tracked-file bound excludes them ([`docs/internal/engineering/artifact-policy.md`](internal/engineering/artifact-policy.md)) |

P0 and P1 are deliberately boring and deliberately first. Most of what makes a
research project unreproducible is decided in the first week.

### Milestone reconciliation (assessed against exit criteria, not file presence)

A phase is "Done" only when its exit criteria hold on evidence, not when a related
file exists. The status column above is deliberately conservative; this records the
reasoning, because a multi-capability milestone can be half-met and must not be read
as fully met.

- **P1 — Done.** Every P1 detail below this section holds: the package installs from
  a clean checkout, formatting/lint/types/tests run in CI on 3.11–3.13 without secrets
  or network, configuration is externalized/typed/validated, the `LanguageModel`
  boundary has a contract and contract tests with no business logic importing a
  concrete adapter, source/evidence records carry stable identifiers and content
  hashes, and the agent context matches reality.
- **P2 — Done, with the caveat that defines the whole project.** A conversation is
  held end to end through the retrieval-aware runtime and CLI (`chakaso chat`), state
  is immutable and append-only, and the model boundary has a local implementation.
  That implementation is the deterministic development double: the *plumbing* of a
  conversational shell exists; a model that answers does not. P2 is met as a shell and
  must not be read as a working language model.
- **P3 — Done for lexical retrieval.** Normalization, section-bounded chunking, local
  ingestion, an in-memory corpus and a deterministic BM25 retriever rank into an
  evidence pack with stable content-derived identifiers, reachable from `chakaso
  retrieve`. Dense and hybrid retrievers exist behind the same boundary but over a
  declared non-semantic fixture embedding, so they satisfy the *interface* of P3, not
  a semantic claim; they are recorded as Experimental.
- **P4 — Partial, and the gap is the model.** The exit criterion needs *source-linked
  answers with verified citations* from *permitted public retrieval*. The transport
  (bounded, opt-in fetcher) and the narrow HTML reader exist, and citation *validation*
  is structural; but no default path fetches, there is no durable source index, and
  with no model nothing generates a cited answer. The blocking absence is generation,
  not fetching.
- **P5 — Partial: it decides and records, it does not rewrite.** The correction
  decision rule, application-level reassessment over a stored answer, the explicit
  `ans_…` trigger composed into the runtime, and a correction development benchmark all
  pass on synthetic tests — so "challenge → reassessment → decision" holds on fixed
  tests. What the exit criteria do not yet cover is a corrected *answer*: there is no
  model to write revised prose, and reassessment is an explicit, identifier-triggered
  operation, not an autonomous loop. That is a deliberate boundary, not a missing flag.
- **P6 — Partial: instruments exist, a real workload does not.** Retrieval, correction,
  strategy-comparison and semantic-evaluation development benchmarks and the structural
  evaluation primitives all run and are reproducible (`chakaso.experiments`,
  `chakaso benchmark`). They measure mechanisms over hand-built fixtures; the exit
  criterion's "conversation benchmark" against real evidence is not met, and no model
  produces an answer in any default path to benchmark (K-001). Model evaluation is now a
  separate instrument with its own measured numbers (`chakaso.training.model_metrics`,
  E2605), which is exactly the distinction ADR-0033 rule 5 requires.
- **P7 — Done, and only after its own dependency decision was re-made on measurements.**
  When this line read "Not started, correctly" there was no tokenizer, model definition or
  checkpoint pipeline. There are now two of each, plus a content-pinned corpus manifest and
  a training loop that resumes bit-identically, and E2605 ran all of it end to end on real
  text. The gate it waited on — [ADR-0030](decisions/ADR-0030-minimal-optional-training-dependency.md)'s
  revisit conditions — was met and re-decided as
  [ADR-0034](decisions/ADR-0034-optional-pytorch-model-extra.md) and
  [ADR-0035](decisions/ADR-0035-transformer-checkpoint-format.md) rather than assumed away.

## P1 detail: what "foundation" means

The current phase is complete when all of the following hold:

- The package installs from a clean checkout and the tests pass.
- Formatting, linting, type checking and tests all run in CI without secrets and
  without network access to a model provider.
- Configuration is externalized, typed and validated, with clear failures on bad
  input.
- The language-model boundary exists with a documented contract and contract
  tests, and no business logic imports a concrete implementation.
- Source and evidence records exist with stable identifiers and content hashes.
- Documentation states what is implemented, what is planned and what does not
  exist, and the agent context matches reality.
- Every decision of consequence has a record explaining it.

## P2 detail: the first thing that behaves like a system

P2 is the first phase where Chakaso does something. Its scope is deliberately a
shell: a conversation can be held, state persists across turns, and a local model
answers through the boundary. It does not retrieve, does not cite, and does not
correct.

The reason to build the shell before retrieval is that the shell defines the state
that retrieval and correction will attach to. Building retrieval first would mean
retrofitting conversation state around evidence handling, which is backwards.

## First implementation sprint

The founding work list, now assessed against what actually shipped:

1. Configuration system with typed, validated configuration. — **Done.**
2. Core primitives: identifiers, content hashing, errors. — **Done.**
3. `LanguageModel` interface, capability declaration, registry. — **Done** (interface and
   registry, with three adapters behind it: the development double, a character model and a
   trained subword Transformer).
4. One local model adapter, chosen for being runnable on CPU. — **Done.** A CPU-runnable
   adapter exists behind the boundary and it is still the deterministic double on every default
   path; a *trained* adapter now exists too (P31, the continuation of P7/P8 —
   `chakaso.models.load_model` over E2605's checkpoint), it is measured rather than useful,
   and nothing wires it into a turn.
5. Conversation state and the Conversation Manager. — **Done** (transactional, append-only).
6. Source and evidence records with URL normalization. — **Done** (typed references, ADR-0011).
7. Citation resolution with rejection of unknown identifiers. — **Done** (ADR-0009).
8. Local document ingestion and a lexical retrieval baseline. — **Done** (`chakaso retrieve`).
9. A retrieval interface for public web access that does not require a commercial search
   API. — **Partial:** a bounded, opt-in fetcher exists (ADR-0012) and never runs on a
   default path; deciding *which* URLs to fetch (query planning for web discovery) is open.
10. Answer generation with source-identifier citations. — **Not done:** the plumbing
    records citations, and no turn generates an answer to cite into. A trained adapter that
    *could* generate exists behind `load_model`; wiring it into the runtime is P32, which
    ADR-0033 deliberately leaves after the model's own measurement.
11. Reassessment entry point. — **Done** (application-level reassessment over a stored
    answer; explicit identifier trigger, ADR-0029).
12. Unit and integration tests for all of the above. — **Done** (see `tests/`). The count at the current
    head lives in [`docs/agent/CURRENT_STATE.md`](agent/CURRENT_STATE.md), which is this repository's
    authority for "how many", and `python -m pytest -q` reproduces it on either tier — because a number
    copied into a roadmap is a number that goes stale on the next commit and nobody re-reads it (K-013).
13. A hand-built evaluation set of modest size, with unacceptable-evidence fields. —
    **Done for development fixtures** (synthetic retrieval and correction benchmarks with
    forbidden-evidence fields) and, since P27, for a **grounded-answer evaluation workload**
    (`chakaso benchmark grounded`, ADR-0031): a self-authored, provenance-bearing, held-out set of
    answer cases with required facts, prohibited claims and unacceptable-evidence fields, run and
    measured by E2603. A *real-world* evaluation set (a corpus the project did not write) is P6's
    open half and still stands.
14. A CLI that holds a conversation. — **Done** (`chakaso chat`, grounded through the runtime).

The founding sprint is complete except for the two items that depend on a real model
(9's discovery half, and 10). Those are not CLI gaps; they are the model gap that the
next sprint addresses.

## First model-training sprint

The active milestone. The dependency decision (P23) is recorded in
[ADR-0030](decisions/ADR-0030-minimal-optional-training-dependency.md) — `numpy`, in an optional
`[train]` extra, chosen *before* any model code, per ADR-0001. The sprint steps, now assessed against
what E2601 actually did ([`../experiments/E2601/record.md`](../experiments/E2601/record.md)):

1. Collect a small corpus whose licence permits use. — **Done** (self-authored, Apache-2.0).
2. Build a tokenizer and inspect its segmentations by hand. — **Done** (deterministic character vocab).
3. Implement the tiny model and verify tensor shapes with tests. — **Done** (`chakaso.training.model`).
4. Overfit a tiny dataset on purpose, to prove the training loop can learn at all. — **Done** (training
   loss falls to ~0.25; the loop provably learns — and, as measured, overfits past step 50).
5. Train a small experiment with a held-out split. — **Done** (leak-free split, held-out curve recorded).
6. Log loss, throughput, memory and checkpoints. — **Partial**: loss curve and a fingerprinted checkpoint
   are recorded; throughput/peak-memory were not measured to a stated precision, so none is claimed.
   Re-measured later with the same honesty: E2605 records per-step curves, wall clock per stage and the
   checkpoint checksum, and peak memory is *still* not measured, because the process-memory APIs return
   nothing from this shell.
7. Compare against a trivial baseline (a uniform or unigram predictor). — **Done**: held-out loss beats
   both baselines.

Scaling happens after reproducibility, not before. The first experiment demonstrated the learning loop and
produced the project's first genuinely measured number; it is not a step toward a useful chatbot, and the
measured overfitting is itself the evidence that justifies the next, controlled experiment (early
stopping / capacity, multiple seeds). That experiment ran: E2602 reproduced the result across five
pre-declared seeds with a proper test split (1.80 ± 0.18 nats, below both baselines on every seed).

## The model path (P30, P31) and the first Transformer (E2605)

[ADR-0033](decisions/ADR-0033-model-centred-product-contract.md) replaced "system before model" with
"the model is the product", and this is the sprint that acted on it rather than restated it.

1. **P30 — the data layer, dependency-free on purpose.** `chakaso.training.manifest` (per-document SHA-256
   over normalized text, licence, source, typed drift refusal), `split_text_units` (whole documents,
   deduplicated by content *before* selection), `chakaso.training.subword` (byte-level BPE, named
   pre-tokenizer, deterministic tie-breaking, self-describing checksum-verified record) and
   `chakaso.training.packing` (fixed-length next-token examples, dropped tail reported). All of their tests
   run in the dependency-free CI matrix, which is why admitting them cost no new tier.
2. **P31 — the model, admitted by measurement.** [ADR-0034](decisions/ADR-0034-optional-pytorch-model-extra.md)
   re-opened ADR-0030 on its own revisit conditions and admitted `torch` as a separate `[nn]` extra,
   recording that the speed argument did not survive measurement (1.16× on a same-shape matmul) and that
   the gradient guarantee became sampled rather than exhaustive.
   `chakaso.training.transformer`, `nn_training`, `nn_checkpoint`
   ([ADR-0035](decisions/ADR-0035-transformer-checkpoint-format.md)) and `model_metrics` followed.
3. **The interface first, not last.** `chakaso.models.load_model(checkpoint)` returns a `LanguageModel`
   from a checkpoint with no terminal, no config file and no application import — the concrete adapter is
   reached through the registry's single selection point, so ADR-0002 held while the model changed under it.
4. **Measured, with the comparison unit chosen before the run.** E2605
   ([`../experiments/E2605/record.md`](../experiments/E2605/record.md)) trained a 643,840-parameter subword
   Transformer from random initialization on the pinned 71-document corpus and reported **1.8657 bits per
   character** on held-out documents against **3.1343** for E2601's character architecture, 3.3224 unigram
   and 4.8010 uniform. Early stopping selected step 1380 of 2400; the un-stopped model was 0.1434 nats worse.
   The committed generations loop.

What followed was fixed by the record, in this order, and all three steps have now been taken: **E2606**
reproduced E2605 across five pre-declared seeds so the gap carries a spread (1.8794 ± 0.0077), **E2607**
obtained an external corpus with a recorded licence because one author's prose bounds every number above
(105 documents of Project Gutenberg prose, 2.0176 ± 0.0118), and only then the capacity question, which
**E2608** asked at a matched token budget across two architectures on a 919-document corpus and
[ADR-0037](decisions/ADR-0037-reference-model-sized-by-measured-throughput.md) sized from measured throughput.
E2608's own answer carries the confound its record states — the arms differ 3.3× in parameters and 2× in
context — and both arms hit the step ceiling, so the open question is now budget, capacity or data rather than
schedule. **P29** (calibrating the retrieval sufficiency policy) and
**P32** (runtime consumption of that decision) stay deferred — ADR-0033's ordering puts a measured model
ahead of both, and nothing in E2605–E2608 changes their content.

## Grounded-answer evaluation workload (P27)

The training sprint narrowed K-001's *training-loop* half but left the project's real open question
untouched: is there anything a grounded answer could be measured against? P27 answered that with
[ADR-0031](decisions/ADR-0031-grounded-answer-evaluation-workload.md) and built it — the first
evaluation workload whose units are grounded-answer cases, not retrieval fixtures.

1. A provenance-bearing, human-inspectable case/schema with unacceptable-evidence and prohibited-claim
   fields. — **Done** (`chakaso.benchmark.grounded_cases`).
2. A legally-usable, offline, self-authored source set (no third-party corpus assumed licensed). —
   **Done** (`ga-kestrel-library`, Apache-2.0).
3. Split integrity — no passage grounds both a development and a held-out case. — **Done**, enforced by
   the dataset and the loader, and pinned by tests.
4. An evaluation runner over the real retrieval + answer boundaries, separating retrieval, generation
   and evaluation failures, reporting dimensions separately. — **Done** (`chakaso benchmark grounded`).
5. A first measured baseline, with its negative findings recorded, not hidden. — **Done**
   ([`../experiments/E2603/record.md`](../experiments/E2603/record.md)).

E2603's honest result is that the harness works and that **lexical retrieval over-returns**: it produced
a false retrieval on every abstention case and hit forbidden evidence on three. That measured failure,
not appetite, set the next sprint — a retrieval evidence-sufficiency decision (P28, tracked as K-010),
now delivered.

## Retrieval evidence sufficiency (P28)

E2604 measured the response to E2603's negatives. [ADR-0032](decisions/ADR-0032-retrieval-evidence-sufficiency.md)
adds a deterministic, additive sufficiency decision at the retrieval boundary (`chakaso.retrieval.sufficiency`):
the retriever still returns top-k, and a policy reports whether the pack is adequate, judged by whether a
retrieved chunk shares a rare, non-function-word query term — the signal that actually separated the
failures (junk matched `the`/`to`/`library`; real evidence matched `closed`/`licensed`/`borrower`).

1. Failure analysis, case by case, before choosing a rule. — **Done** (a pure document-frequency threshold
   was tried and *failed* — `to`/`on`/`and` are df=1 at 13 docs — so the design required a content word).
2. Additive policy + result type + boundary, retrieval contract unchanged. — **Done** (`EvidenceSufficiency`,
   `DiscriminatingTermSufficiencyPolicy`), with a test that it never mutates the pack.
3. Measured as a separate evaluation dimension. — **Done**: E2604 sufficiency accuracy **1.0** on the
   workload, **0** false abstentions (recall preserved), **0** missed (all abstentions caught), retrieval's
   own metrics unchanged.
4. Honest limits. — **Done**: a narrow corpus-specific band (~0.23–0.31), a broken single-doc case, no
   runtime effect yet, not a calibrated confidence.

The sprint that follows is set by E2604's caveat, not by appetite: **P29** calibrates the policy under a
strict development/held-out protocol and stress-tests it on a harder, extended self-authored workload —
or records honestly that this corpus is too small to calibrate. Runtime consumption of the decision is P32.

## Domain-selection gate

The domain decision is deliberately deferred. When it is made, candidate domains
are scored against explicit criteria:

- availability of usable data,
- difficulty for general-purpose models,
- potential for proprietary or hard-to-replicate data,
- whether outcomes are measurable,
- access to practitioners or domain data,
- commercial value,
- research value,
- competitive landscape,
- whether the work can start cheaply.

A niche is not selected because it sounds impressive. The gate exists so that the
choice can be defended later.

## Handoff phases

The foundation release (nodes A–R, 2026-10-22) ends with a verified, reproducible, integrated model that is not
yet useful. These seven phases are the prioritized continuation, written so that the next session can start at
the top without re-deriving what is true. Nothing in this list is a status claim: each phase says what would
*close* it. Phase 0 has since been closed on exactly that evidence — Levels 1 and 2 assessed met in
[MODEL_CARD.md](../MODEL_CARD.md), three CI tiers read green off the runners, the vertical slice automated — and
the evidence that closes phases 1 through 6 does not exist yet.

| Phase | Work | Exit criteria | Do not |
| --- | --- | --- | --- |
| **0 — Publish what exists** | The release itself: contract, model card, data cards, three-tier CI, vertical slice, `chakaso model` lifecycle | Level 1 and Level 2 assessed as met in [MODEL_CARD.md](../MODEL_CARD.md) with digests; every doc describing the runtime matches the tree; CI green on all three tiers | Do not describe Level 3 as near, or let the loss number imply a capability |
| **1 — Make the curve turn** | Raise the token budget until validation loss stops improving inside it: more steps, cheaper evaluation (a fixed held-out subset with the full pass kept for the final report), or a larger batch at the same token count | An arm whose report's `completion` is `converged` rather than `budget_ceiling`, with the turning point in its curve and the wall-clock cost of getting there measured | Do not reduce `eval_every` to afford steps and then compare the resulting loss to a curve sampled differently without saying so |
| **2 — Put a spread on the reference model** | **E2609**: arm A across five pre-declared seeds, split fixed, using E2606's method unchanged | mean ± sample SD bits per character for the decoder family, the spread stated beside the headline number, and a documented choice of which checkpoint is the reference | Do not choose seeds by their scores; do not call the sample SD a confidence interval |
| **3 — Answer the architecture question** | A capacity-matched arm (equal parameters by shrinking `d_model`/depth) and a context-matched arm, so H2 is tested without the 3.3× confound E2608 had to accept | a comparison where the two arms share parameters *or* context and the difference is the architecture, with the token budget matched exactly as in E2608 | Do not report E2608's 0.2178 bits as an architecture result; the record already says why it is not one |
| **4 — Attack degeneration with measurement, not cosmetics** | Two independent lines: decoding (top-p and repeat-penalty sweeps reported *against the generation suite*, not against fluency impressions) and data (author/genre/register diversity beyond 19th-century narrative prose) | repetition ratios and periodic-run counts reported per configuration with raw samples retained, and an explicit position on whether looping is fixed, unfixed, or unfixed-but-quiet | Do not use a repetition penalty to make output *look* varied while the diagnostics stay hidden; the suite's interpretation limit exists for exactly this. **Decoding line measured, 2026-10-29 ([E2610](../experiments/E2610/record.md)):** looping is *unfixed-but-quiet* — sampling at T ≥ 0.8 brings word diversity to the human value, a repetition penalty can pass the gates, and every passing setting still writes invented words; no gate measures coherence (K-020). The data line is untouched |
| **5 — Put a trained model in front of a workload** | Wire a checkpoint into the runtime behind an explicit opt-in (the default stays the double), then measure grounded answering on the E2603/E2604 workload with the model producing the text | a measured grounded-answer result with a real model in the loop, citation and grounding numbers reported with their failures, and K-001 narrowed on evidence rather than on a demo | Do not make a trained model the default configuration before Level 3 is met; do not let a harness oracle score what the model did not say |
| **6 — Domain selection and adaptation** | The original P11/P12: choose a defensible niche on explicit criteria, build its dataset and benchmark, and adapt | a domain chosen with written reasons, a pinned corpus under a stated licence, and a benchmark that the *domain* work can be measured against | Do not start domain work while Phase 1 has not produced a converged model; adapting a truncated base confounds two unknowns at once |

Phases 1–4 can interleave, and 2 is deliberately cheap next to 1: the seed spread uses E2606's method with no
new machinery. Phase 5 is the one that changes what the project *is*, and it waits for a model worth putting in
front of a workload, which is the discipline ADR-0033 exists to keep.

**Measured update, 2026-10-29.** Phase 3 was run as [E2611](../experiments/E2611/record.md): at ~1M
parameters, matched context, data, split, seed, batch, token budget and schedule, the decoder reached
**1.8077** bits per character against the transformer's **1.9043** — 0.0966 bits outside the preregistered
±0.02 band. About 44% of E2608's 0.2178-bit gap survives the match; the measured cause is the architecture
bundle, not a single component, and both arms still selected the 2,400-step ceiling. Phase 1 remains open:
E2611's smaller arm also hit its ceiling, so no arm in this repository has `completion: converged`. Phase 2's
E2609 has not run. Phase 4's data line is the next unit, through
[ADR-0041](decisions/ADR-0041-next-training-target-general-base-with-technical-mixture.md) and the
[data curriculum](research/chakaso-data-curriculum.md); Phase 3's 3.4M decoder against a 3.4M
transformer is still unmeasured, because E2611 traded scale for a clean match.

**Measured update, 2026-11-01.** Phase 4's data line was run as [E2612](../experiments/E2612/record.md): on the
five-register Project Gutenberg corpus, a prose-plus-technical mixture bought **−0.27584** bits per character on held-out
technical text and cost **+0.03026** on held-out prose, a trade-off at one seed per arm. Three things changed the
plan, none of them a capability result. (1) The same day's audit found the byte-pair merge loop had been
mis-selecting merges, which made E2612's vocabulary unreproducible from code; that vocabulary is now committed as an
input ([ADR-0044](decisions/ADR-0044-a-vocabulary-a-record-cites-is-committed-beside-it.md)). (2) The prose cost has a
declared confound — the control saw about twice the prose — and [E2613](../experiments/E2613/record.md) tested it:
its first launch deviated and is disclosed, and the valid arm found the prose cost belongs to the mixture (prose 1.80621
against the mixture's 1.83952, one seed), with the two-pass caveat the record states; the prose-share sweep (H9) was measured on 2026-11-02 as [E2615](../experiments/E2615/record.md): **unresolved** (H9-c) — 0, 25 and 50 % prose cannot be told apart on the equal-weight mean, 75 and 100 % are separably worse (**later the same day, E2618: five seeds on 0, 25 and 50 % order them — 25 % is lowest and ordered against both, H9-a′; see its record**) — and its one-pass companion [E2616](../experiments/E2616/record.md) found a halved schedule explains the whole gap, so passes and updates stay unseparated. (3) Phase 2 is now [E2614](../experiments/E2614/record.md): five seeds, not E2609's three-to-five loosely, chosen
because three seeds leave a standard deviation known only to within 0.52×–6.29×, with rules that decide whether the
0.02 band survives. It is measured: seed standard deviation 0.00226 on prose (the band holds), 0.00337 on the whole pack (plausible, unproven) and 0.01232 on mathematics (the band is replaced by 0.035). Phases 5 and 6 and any post-training wait on gates that
[ADR-0043](decisions/ADR-0043-training-stages-are-separated-by-what-changes-and-entered-by-gates.md) now states and
that are closed today: a coherence instrument and a behaviour evaluation (the noise floor now exists for one configuration, E2614).

## Long-term target

```text
                     Chakaso System
                           |
          +----------------+----------------+
          |                                 |
    Chakaso Model                  Domain Intelligence
          |                                 |
   Base + Instruct                  Retrieval + Tools
   + Grounding                      + Data + Memory
          |                                 |
          +----------------+----------------+
                           |
                    Evaluation Core
                           |
                     Feedback Loop
                           |
                    New Training Data
```

The loop at the bottom is the part that matters. The system's own measured
failures are the source of the next training data, which is why evaluation is
built before the model is scaled.

## Release discipline

- Every model release has a model card.
- Every dataset release has a data card and a licence note.
- Every benchmark result records configuration, dataset and version information.
- Every correction-behaviour change has regression results.
- Limitations are published rather than omitted.
- Prototype benchmark performance is not presented as general capability.

## Next stage, 2026-11-03 (after E2617–E2625)

Priorities, in order, each with its evidence and cost on the present 4-core CPU host. None is started; each needs a preregistered record first.

1. **Seeds for the space-prefixed tokenizer** (H17, replacement decision): four more seeds on the treatment of [E2625](../experiments/E2625/record.md) beside E2617's five-seed default control (E2618's runs are the same configuration only for the mixture arms; E2614 has five default-tokenizer seeds on the Windows host): about 4.5 h. Then a refit-sensitivity check (a second fitting sample) and an ADR for adopting the rule. Gate: the gain's interval excludes zero over five seeds.
2. **A harder continuation probe** (E2623's ceiling): distractors from the same passage region, so topic and style are held fixed and the probe can rank models. Seconds of CPU per model; one record.
3. **Minimal-pair probe v3**: a wider lexicon so a phenomenon does not rest on ten word forms, and the plain subject–verb construction diagnosed (the trained decoder is at chance on it). Seconds to build and score.
4. **The prose share as a decision**: whether 25 % replaces the natural mixture is an ADR with an objective declared in advance (E2618 gives the measurement, not the objective). No compute.
5. **Raw-bytes archive for the pinned corpus** (K-031, ADR-0047 part 2): an owner decision on hosting; 156 MB raw, about 59.5 MB compressed.
6. **Scale, only after 1–3:** the capacity step (about 9.84M parameters) that E2612's rule 2 forbade is still gated on a data weighting that is now measured (25 %) and a tokenizer that is cheaper per character; it costs roughly 3× an arm (about 3 h each at this host's rate) and should not start before the probes can rank models.

Not started and not justified by anything measured: mid-training, SFT, preference optimisation, reinforcement learning, MoE, MLA, quantisation and speculative decoding (the 2026-11-01 campaign's rejections stand; nothing here changes them).
## Next stage, 2026-11-03 (after E2626, later the same day)

The list above was written before [E2626](../experiments/E2626/record.md) ran. Two of its items moved and one question changed shape, so the list is
re-stated here rather than left to drift. Costs are this host's measured rates: an arm at the reference configuration is 4,991–5,757 s (E2614 seed 7,
E2626) and a probe scoring pass over twenty models is tens of minutes, not hours.

1. **The instrument question now has a measured answer with a number in it** — see the research-log entry of 2026-11-03 and the open-questions entry it
   closes. The minimal-pair probe tracks held-out loss along a training curve and resolves a 0.0218-bit gap; the continuation probe resolves nothing below
   0.294 and nothing past update 800; and the first contradicted the loss at one pair of rungs. What remains open is not "can a probe see a real
   improvement" but **can a probe rank two independently trained arms**, which no ladder can answer: rungs share an initialisation, a data order and almost
   all their weights, so a rung pair is the easiest comparison available and an arm pair is the one that matters. The route to that is item 2 plus an arm
   pair whose loss gap is known — E2625's 0.0229 bits per character is the candidate.
2. **A harder continuation probe** (item 2 above): the construction is built, tested and committed, the item set is fixed by digest, and
   [E2627](../experiments/E2627/record.md) is preregistered with its floor, headroom and ranking rules declared. It is scored after the arm below finishes,
   because this machine has 1.9 GB of free memory and a 3.4M-parameter run uses 2.5 GB of it.
3. **Seeds for the space-prefixed tokenizer** (item 1 above, unchanged in substance): [E2628](../experiments/E2628/record.md) is running the second seed of
   E2625's design on the Windows host, paired with E2614's seed-11 control on the same host. Three more seeds would meet the five-seed gate the earlier
   list set; one is what this session can afford, and its record says so. The refit-sensitivity check and the adoption ADR are still ahead of any default
   change.
4. **A ladder at a second seed.** E2626's contradiction (1600 vs 1800 updates) is one pair at one seed. Running the same twelve-rung protocol at seed 11 costs
   one arm and would say whether the disagreement reproduces or was this trajectory's accident. Not scheduled: it competes with item 3 for the same hours.
5. **The prose share as a decision, the raw-bytes archive, the minimal-pair v3, and scale** — items 3–6 above, unchanged in order and in cost. The probe
   finding does not unlock the capacity step; E2612's rule 2 still gates it on a data weighting, which is measured (25 %) and still not an objective.

Nothing above is started by writing it here, and none of it is a capability claim. [K-001](agent/KNOWN_ISSUES.md) is unchanged by E2626: the record measures
instruments, not models, and the model it trained to get the curve is bit-identical to one it had already trained.

## Next stage, 2026-11-03 (after E2627 and E2628, later the same day)

Items 2 and 3 of the list above are measured and closed, so the list is re-stated once more. Costs are this host's measured rates: an arm at the
reference configuration is 4,991–8,902 s and a probe pass over twenty models is tens of minutes.

1. **The arm-pair test, and it needs no training.** E2626 left the real question open — can a probe rank two *independently trained* models — and the
   obvious pair is not usable: [E2614's seed-11 control](../experiments/E2614/record.md) and [E2628's seed-11 treatment](../experiments/E2628/record.md)
   differ by 0.0294 bits per character but are cut by different vocabularies (`434debe82f949347` against `4a47f0281c81a9e5`), and the probe runners
   refuse a checkpoint whose tokenizer is not the one the items were cut with. Two item sets would make the comparison unpaired, which is exactly the
   weaker test E2626's McNemar work was written to replace. What this host does hold is a same-tokenizer arm pair with a known gap: E2612's mixture
   (2.05545 whole pack) against its prose-only control (2.16369) — both on `434debe82f949347`, both independently trained, 0.10824 bits per character
   apart — with E2613's half-prose-at-E2612's-vocab arm (2.16822) as a negative control 0.0045 from the prose arm, inside the band. One scoring pass of
   the usable minimal-pair subset and both continuation probes over those three checkpoints, paired item-for-item, is the cheapest measurement in the
   repository that answers a question a record says is unanswered. E2627's negative result raises the prior that the probes will not separate even the
   0.108 pair; that is the finding worth having, and it is the reason to run the test rather than to guess.
2. **H17 is two seeds from one configuration on two hosts, and that is not yet a replacement.** The remaining work before a default changes is the
   adoption ADR under [ADR-0048](decisions/ADR-0048-the-pre-tokenizer-is-a-named-part-of-a-vocabulary-s-identity.md)'s "does not decide" clause and a
   refit-sensitivity check on a second fitting sample — not a third seed, which would tighten the estimate but is not what the decision turns on. The
   seeds-and-host confound E2628 declared is bounded by E2617's 0.0025 and does not reach any outcome here.
3. **A ladder at a second seed** (item 4 above, unchanged): E2626's contradiction (1600 against 1800 updates, 24:2 discordant, p = 1.0 × 10⁻⁵) is one
   pair on one trajectory. Running the twelve-rung protocol at seed 11 would say whether the disagreement reproduces. It competes with item 1 for the
   same hours and item 1 is cheaper, so item 1 goes first.
4. **The continuation probe's ceiling is now explained and not fixed.** E2627 tested the construction E2623 proposed as its own fix and the ceiling
   survived, so a longer continuation or a longer passage is a new instrument decision, not a next experiment in this series. `permuted`'s floor at
   0.4425 is a named construction bias; if that kind is ever read, the bias has to be dealt with first.
5. **The prose share as a decision, the raw-bytes archive (K-031), the minimal-pair v3, and scale** — items 5 above, unchanged in order and in cost.
   E2612's rule 2 still gates the capacity step on a data weighting that is measured (25 %) and still not an objective.

None of this is a capability claim. [K-001](agent/KNOWN_ISSUES.md) is unchanged by E2627 and E2628: one record measures an instrument's floor, the other
measures a tokenizer at a lower loss, and every sample either run generated hit its token bound.

## Next stage, 2026-11-03 (after E2629, later the same day)

Item 1 above is measured and closed: [E2629](../experiments/E2629/record.md) handed both probes a matched pair of
independently trained arms 0.108246 bits per character apart and neither ranked it (Z-d). That reorders what is worth
doing next, because the cheap high-information experiment is now spent and what remains is either more items or more
training.

1. **More items on the pair that came closest, at no training cost.** `continuation_pmi_hard` reached p = 0.049 on
   `E2612-T` against `E2612-P` and `continuation_pmi_easy` p = 0.031 on `E2612-T` against `E2613-H`, both pointing the
   right way, both defeated by Holm's 0.05/3 = 0.016667 step. The binding limit is the number of items (215), not the
   models, which are already scored. A 2× larger same-region/v1 item set on the same three checkpoints is a scoring
   pass and a digest change, and it would say whether the continuation probe resolves arm-level differences at all.
   Its record must declare the enlarged set and its digest before anything is scored, because E2626 and E2627 both had
   to correct a claim about which items a number came from.
2. **H17's decision, not its evidence.** Two seeds on two hosts exceed the separable margin; what stands between the
   measurement and the default is [ADR-0048](decisions/ADR-0048-the-pre-tokenizer-is-a-named-part-of-a-vocabulary-s-identity.md)'s
   own "does not decide" clause and a refit-sensitivity check on a second fitting sample. The check is cheap at the
   sample sizes already fitted (6.6 s at 1.0M characters, measured) and it is the last thing the adoption record needs.
3. **A ladder at a second seed** (item 4 of the previous list, still open): E2626's 1600-versus-1800 contradiction is
   one pair on one trajectory. Costs one arm, ~1.5–2.5 h here. E2629 makes this *less* attractive than it looked, since
   a rung contradiction between two nearly identical models is now known to say little about arms; it is worth doing
   only as a reproduction of E2626's curve, not as evidence about the probes.
4. **The prose share as a decision, the raw-bytes archive (K-031), K-032's policy shape, and scale** — unchanged in
   order. E2612's rule 2 still gates the capacity step on a data weighting that is measured (25 %) and still not an
   objective, and E2629 does not change that; it changes what an instrument is allowed to claim about the weighting.

None of this is a capability claim. [K-001](agent/KNOWN_ISSUES.md) is untouched: E2629 measured instruments, and the
models it scored are three checkpoints the repository had already trained and reported.
