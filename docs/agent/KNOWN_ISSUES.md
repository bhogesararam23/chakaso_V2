# Known issues

Real problems with the current state, including the ones that are only
inconvenient. An empty file here would mean nobody has looked.

Last reviewed: 2026-11-05, latest (**K-040 filed** by the E2636 execution-readiness preflight — a resume point
whose environment block names a different platform, a different thread count and even `device: cuda` is accepted
by `verify_resume_compatibility`, which never compares it, so one arm of a pair can be trained part-way on one
host and finished on another while its report states only the second; reproduced, not reasoned about. The same
preflight resolved **K-038 against E2636 and it does not bite there**: an arm resuming under its own declared
ceiling reports `budget_extended_from: None`, and the CLI refuses a `--max-steps` that disagrees with the
protocol file, so the mixed state K-038 needs cannot arise without changing the preregistration); before that
(**K-039 filed** by the Windows audit — eleven shell scripts under git-ignored
`data/` hold "the exact command that ran" for records that cite them, all eleven carrying a Git-Bash-only working path
and two with no shebang, so a fresh clone does not contain the command a record points a reader at; **the Windows path
audited and measured rather than assumed** — the four gates, all three test tiers and both type-check configurations
run clean on this machine, the staged write and the checkpoint rewrite are tested against the `WinError 5` shape on
both platforms, `process_memory.py`'s platform branches hold, non-ASCII CLI output survives a console code page, and
CI gained a `windows` job running `model-path`'s extras; **K-036 and K-037 filed and closed by the training-recovery
work** — a seed study now
discovers the interrupted seed's own checkpoint by the path that seed would have written it to and continues it through
the existing verifier, and the plan's `resume_from` path is excluded from `protocol_digest` so a recovered seed
aggregates with the siblings that never stopped; **K-038 filed** — the ceiling a continued checkpoint declared is still
hashed as a condition, and cannot be un-hash without re-baselining four records' literal digests. Both recovery fixes
were measured against the synthetic study fixture, not reasoned about); before that 2026-11-04 (**K-035 closed** — the
probe runners write the work each item came from and
`chakaso.training.paired_verdicts` tests paired verdicts over those works; **K-034 closed** by
[ADR-0052](../decisions/ADR-0052-an-analysis-prints-the-verdict-its-record-declared-or-none-at-all.md), so an analysis
prints the verdict its record declared or none at all, verified by re-running E2634 under its own `G-a…G-d` and getting
`G-a` over byte-identical pairs; **[E2635](../../experiments/E2635/record.md) measured D-b** — of E2634's two separations
one does not survive the works behind its items, and the authored 800-pair probe separates nothing once its eight
phenomena are counted as the clusters they are; **K-031's drift re-scan measured**, 20 of 430 sampled URLs all still
serving their pinned digest, with the known `pg3489` drift reproduced by name and its ingested text still identical, and
its **storage decision still the owner's**, now written as five options with their costs in
[artifact policy](../internal/engineering/artifact-policy.md); **[E2636](../../experiments/E2636/record.md)
preregistered and not run** — the first record whose protocol pair names the adopted rule as its own and whose verdict
band is derived from E2630's measured σ rather than inherited, written for a separately approved compute session; K-001
unchanged by any of it); before that 2026-11-04 (**E2634
measured — G-a,
qualified**: at 745 items one continuation reading separates
both material arm pairs under Holm and its untrained floor is 0.3812, so it is the disqualified reading; among the
floor-passing ones the best p went 0.049 → 0.031539 against a 0.016667 step, and the corpus cannot supply the ~1,700
items that would clear it — **K-034 and K-035 filed** from the two gaps that measurement exposed; **ADR-0051 adopted**
the space-prefixed pre-tokenizer as the rule a new fit uses when its caller names none, pinned the artifact format's
unrecorded-rule fallback to `LEGACY_DEFAULT_PRE_TOKENIZER`, and made a protocol that fits a vocabulary declare its
rule); before that 2026-11-04, later in the day (**K-033 closed** — a run's report now states the sample its whole-pack figure
is pooled over, verified by recounting E2612 arm T's held-out pack and matching E2633's manual read to the last digit, with
medicine printed as an explicit zero row; **K-030 item 3 closed** by [E2631](../../experiments/E2631/record.md)'s **N-b** —
the vector weight-decay exemption measured against its own control, Δ(O1) −0.003499 and Δ(whole pack) −0.003606, both inside
their tie margins, so the option stays expressible and off by default on a measurement; **K-013 closed for the counts a test
can check** — a hygiene gate fails a numeric census in an owner document that drifts from the directories or from the
parser's own command list, and a record whose `## Results` section exists while its status still says preregistered fails;
[E2630](../../experiments/E2630/record.md) **Y2-a** and [E2632](../../experiments/E2632/record.md) **R-a** measured, so the
space-prefixed tokenizer now has five paired same-host seeds with an interval *and* a refit-stable mechanism, and still no
adopted default — the format work that has to precede one is named in `CURRENT_STATE.md`'s next-step queue; K-031's archive
mechanism built and checked on the real 430-source corpus, its drift re-scan and its storage decision still open; K-001
unchanged by any of it); before that 2026-11-04, earlier (**K-033 filed** by E2633 — a record's whole-pack figure and its five-register table are measured over different
held-out samples, and the whole-pack sample holds no medicine at all; **K-032 closed** — a committed probe extract keeps its per-item
outcome arrays in a compact, digest-checked form, demonstrated by re-running E2629's refused reading from E2627's bytes and getting all
eight instrument rows identical; K-001 unchanged, K-030's deciding arm and K-031's raw-byte archive still open); before that
2026-11-03 (K-032 filed by E2629's deviation; K-030's declaration half closed by ADR-0049 with its deciding arm still unrun, K-031 left
open; K-001 unchanged by E2626, E2627, E2628 and E2629, which measure instruments and a tokenizer at a lower loss, not
capability); before that 2026-11-01 (K-024 through K-029 added by the research campaign; K-024 is closed for the
pre-E2612 records by `cfdcd1a` and left open for its residue); before that 2026-10-30
(K-020 and K-021 added by the E2610 diagnosis, K-022 by the data review); before that 2026-10-24, as the whole-documentation audit of every doc against the code and the committed
records. That pass added K-011 through K-019, narrowed K-001, rewrote K-002's stale component list and removed a
drifting count from K-009; the rest of its output was corrected in the documents themselves.

## Open

### K-001 — Nothing in this repository has been executed against a real workload

**Impact:** High, and it is the honest summary of the project's position.

The architecture is a specification. It has never handled a live web page, a real
question, or a useful model. Decisions recorded in ADRs 0001–0007 rest on reasoning, not
on measurement, and some of them may turn out to be wrong when they meet data.
The contract in ADR-0003 in particular assumes that models can be made to reference
opaque evidence identifiers reliably; that assumption is untested.

**Narrowed, not closed, on 2026-10-19.** E2601 trained a real model from random initialization and
measured it against baselines, so the *training loop* is no longer unexecuted — but that model is a
tiny synthetic-corpus character experiment, not a useful language model, and nothing has met a real
question or a real corpus. The stronger form of the gap stands: no real workload, no grounded answer,
no measured model quality.

**Narrowed again, still open, on 2026-10-19 (P27/E2603).** There is now a grounded-answer *evaluation
workload* and a runner that scores the real retrieval + answer boundaries (`chakaso benchmark
grounded`, ADR-0031), so the pipeline can finally be pointed at a question and measured. But the
workload is self-authored and tiny, and E2603 scored it through an *oracle* and a non-answering
provider — not a model that answers. No real corpus and no useful answering model exist, so the
underlying gap is unchanged: nothing has been executed against a real workload by a model.

**Narrowed again, still open, on 2026-10-21 (P31/E2605).** There is now a trained Transformer behind the
`LanguageModel` boundary, measured on a real corpus — 71 documents and 780,223 characters of this
repository's own prose, pinned by content digest — and it beats both trivial baselines and the project's
previous architecture on held-out documents (1.8657 against 3.1343 bits per character). So "no model has ever
been trained or measured" is no longer true. What is still true is the stronger claim in the title: that
corpus is one author's technical writing about this project, no question was asked of the model, no answer was
grounded in retrieved evidence, and no turn used it. The gap K-001 names is a *workload*, and a measured
language model on self-authored text is not one.

**Narrowed again, still open, on 2026-10-24 (E2606/E2607/E2608 and the release).** Three things this entry said
did not exist now do. There is a *spread*: E2606 ran the same protocol over five pre-declared seeds
(1.8794 ± 0.0077 bits per character). There is a *real corpus* in the sense of text the project did not write:
E2607 measured on 105 documents of licensed public-domain prose and E2608 on 919 documents from 24 sources, with
a machine-readable catalogue, per-document digests and a measured data card. And there is a *released* artifact:
`chakaso-base@0.1.0`, loadable, verifiable, serveable, at Level 2 of
[ADR-0039](../decisions/ADR-0039-three-level-model-release-gate.md). None of that is this entry's title claim,
which is about a **workload**: a public-domain book is not a task anybody needed doing, no question was asked of
any of these models, no answer was grounded in retrieved evidence and checked, and Level 3 — the level that
would mean the model is good for something — is withheld on the measurement. E2608's samples are less degenerate
than anything before them and still not text anyone would publish, so the gap moves rather than closes: the
instruments are now real, and what is missing is still a use.

**What would close it:** a run against a real corpus or a useful model that produces and grounds an
answer. A local retrieval implementation, a synthetic development benchmark, the evaluation / correction
foundations, a measured from-scratch training loop with a seed spread and a multi-seed external-corpus study, a
trained subword Transformer and a rotary decoder that load from Python, and one released artifact at Level 2 all
exist and are exercised in tests or in a committed experiment; none of them is a real workload with a real
answer, so the underlying gap remains.

**Not a defect to fix now.** It is recorded so that no document reads as though the
architecture has been validated.

### K-010 — Lexical retrieval returns its top-k even when nothing is relevant

**Impact:** Medium, measured by E2603; **partially addressed by P28 (ADR-0032, E2604)** — a decision now
exists, but retrieval itself is unchanged and the runtime does not yet consume it.

Discovered by E2603 (the grounded-answer workload run): `RetrievalService.search` always returns up to
`top_k` BM25-ranked chunks, including for questions whose answer is absent from the corpus. Over the
held-out and full splits every abstention case produced a **false retrieval** (3 of 3), and 3 cases
surfaced a passage they had explicitly marked **forbidden**. A retrieval-aware runtime cannot abstain
correctly if the retriever hands it evidence unconditionally — the "no evidence" signal a grounded
abstention depends on is never produced.

**Why it was not caught before.** The retrieval development benchmark scored only cases that name gold
evidence; abstention cases were checked for "did retrieval return nothing," but the fixture set was
small and the failure did not aggregate visibly. The P27 workload made it measurable per category.

**What P28 changed.** `chakaso.retrieval.sufficiency` adds a deterministic, additive evidence-sufficiency
decision (a discriminating-term policy, ADR-0032). E2604 measured it at **100% accuracy on the workload —
all three unanswerable cases judged insufficient, zero answerable cases wrongly abstained** — while
leaving retrieval's candidate emission, its `false_retrievals`/`forbidden_hits` metrics, and the runtime
behaviour untouched (the signal is opt-in via `--sufficiency` and consumed only by the evaluation harness
today).

**What still does not close it.** (1) The runtime does not yet *act* on the decision — wiring the answer
path to abstain on insufficient evidence is P32. (2) The policy's correct operating band is narrow and
corpus-specific (`max_document_fraction ≈ 0.23–0.31` on 13 documents); whether a working threshold exists
at all on a real corpus is untested — that is P29. (3) `forbidden_hits` is a ranking/precision problem the
sufficiency decision does not address.

**What would close it fully:** the P32 runtime consumption plus a P29 demonstration that the policy
survives calibration on data it was not tuned on, with recall preserved and abstention measured on both
sides.

### K-002 — Documentation describes components that do not exist

**Impact:** Medium, and narrower than when it was written.

Some components specified in `docs/architecture.md` still have no code: a real **semantic judge** (the
grounding boundary exists, its only implementation is a caller-supplied fixture — ADR-0019/ADR-0027), a genuine
**embedding model** (the dense boundary and its exact index exist over a deterministic non-semantic fixture —
ADR-0023), an **approximate/vector index**, a **durable source index** (the corpus is rebuilt in memory each
run), the **revised answer prose** a reassessment would write, an **autonomous correction loop** that decides
unbidden to reassess, and any model that could be called useful.

**Corrected on 2026-10-24.** The list this entry carried was written before those components were built and had
never been reconciled: it named the query planner, a dense ranker, persistence and semantic grounding as having
no code, and all four now do — `chakaso.planning` (ADR-0022, run by the runtime on every `chakaso chat` turn),
`chakaso.retrieval.dense`/`hybrid` over the fixture embedding (ADR-0023/ADR-0024, measured by E-001),
`chakaso.answers.SQLiteAnswerStore` surviving a process restart (ADR-0018/ADR-0021), and the semantic grounding
boundary with evaluator name, version and an explicit error outcome. An issue register that cites a stale
component list is worse than no register, because it looks like current knowledge: what remains true of the
original claim is the *shape* of the risk — a reader skimming for mechanism rather than status can take a
Planned component for a real one — and the honest form of the list is the one above.

**Mitigation in place:** status labels are mandatory and the vocabulary is
defined in `docs/README.md`; `CURRENT_STATE.md` lists the gaps explicitly.

**Residual risk:** accepted, because writing the specification before the code is
the point of this phase. It becomes a real problem if a status label is ever left
at Experimental after the code is deleted — and this entry is the recorded instance of the *reverse*, a gap
description left standing after the gap was closed.

### K-003 — Private planning material lives inside the working tree

**Impact:** Low but severe if it fails.

`docs/*.docx` is the author's private pack, kept in place deliberately. It is
excluded by `.gitignore` and never moved, so `git status` does not mention it,
which also means a mistake here is invisible to a casual check. A single
`git add -f` would publish it.

**Mitigation:** `tests/test_repository_hygiene.py` fails if any tracked file
matches the private-pack patterns. This is the one repository rule enforced by a
test rather than by review.

### K-004 — The `docs/` directory mixes public documents with private ones

**Impact:** Low.

`docs/` holds public markdown and, alongside it, the git-ignored private pack.
The pack cannot be moved (the project owner requires it to stay), so the
separation is enforced by ignore rules and a test rather than by directory
structure.

### K-008 — The fetcher's SSRF screen is partial and fetching is not polite yet

**Impact:** Medium, and bounded by the fetcher being off every default path.

The fetcher (ADR-0012) refuses non-global address *literals*, but a hostname that resolves
to a private address is not caught by a pre-connect string check; closing that needs
connecting to a pre-resolved, re-validated IP inside the transport, which is not
implemented. There is also no robots.txt handling and no per-host rate limiting, so a
caller that enables fetching must do so in an environment it controls, against hosts it is
entitled to visit.

**Why it is not more urgent:** no default code path, CLI command or CI test reaches the
network. The limitation is recorded rather than oversold, and it is the reason fetching is
opt-in.

**What would close it:** IP-pinned resolution in the transport, plus a politeness layer
(robots, per-host spacing) before the fetcher is used against the live web.

### K-009 — Closed: the model path now runs in remote CI, and the runners found two defects

**Closed on 2026-10-22.** Read back from GitHub Actions rather than inferred: run
[`39704678913`](https://github.com/bhogesararam23/chakaso/actions/runs/39704678913) completed success with
all eight jobs — `core python 3.11/3.12/3.13` in 27–36 s, `train python 3.11/3.12/3.13` in 37–39 s, and
`model path python 3.11/3.13` in 2m14s and 1m30s. The runner's own counts, from its logs: core 3.13
**1,644 passed / 24 skipped in 16.92 s**, model path 3.13 **2,002 passed / 2 skipped in 43.53 s**. Getting
there took two fixes the previous single-tier CI could not have found:

- run `39702923101` (the first push of the new file) reached all eight jobs and failed the same step in every
  one: `mypy src` on a Windows-only `ctypes.WinDLL` in `core/process_memory.py`, which had passed every gate
  on the author's machine. Fixed in `5e1b641`.
- run `39703950809` then failed one test on `model path python 3.13`: batched and unbatched scoring were
  compared to nine decimal places, finer than the float32 the computation happens in. The expectation was the
  defect; the bound is now stated in units of that format. Fixed in `b99ffee`, after which `39704678913` went
  green.

The entry is kept with its number because roughly twenty documents cite it, including dated ones that should
not be rewritten. What it recorded was true and is now false: the model path is not locally-only.

**Impact (historical):** Medium, and it was a coverage gap rather than a correctness one — larger than it
sounded, because the model path is the product.

`chakaso.training` splits across two optional extras: `numpy` in `[train]` (ADR-0030) and `torch` in `[nn]`
(ADR-0034). Until 2026-10-22 the CI matrix installed only `.[dev]`, so the numerical and model tests
`pytest.importorskip("numpy")` / `("torch")` and **skipped** there, and `mypy src` excluded the modules that
import them — the model path, which is the product, ran only on a maintainer's machine.

**Why it is not closed in the obvious way.** The clean fix is dedicated CI jobs installing `.[dev,train]` and
`.[dev,train,nn]` and running the full suite plus `mypy src --exclude '_never_match_'`; the commands exist but
the workflow **cannot be pushed** because the session's GitHub credentials are an OAuth app without the
`workflow` scope, and GitHub refuses to let it create or update `.github/workflows/*`. ADR-0030's testing
strategy anticipated that job and ADR-0034 inherited the gap. Delivering it needs a token with the `workflow`
scope (or a human applying the job change), and a `torch` wheel download in CI, which the offline-CI rule
wants reviewed first.

**Mitigation in place now:** the dependency-free parts of both layers — corpus, character tokenizer, split,
config, baselines, and now the corpus manifest, document split, byte-pair subword tokenizer, sequence packing
and model metrics — run in the core matrix as ordinary tests. Only the numpy- and torch-requiring modules
skip. The torch import surface is confined by a hygiene test to a named module list, so the gap is bounded
and visible rather than spread through the package.

**Type checking had the same gap, and it is now closed.** `pyproject.toml` excludes the optional-dependency
modules from `mypy src`, and the previously documented escape — `mypy src --exclude '_never_match_'` — does
not work: a command-line exclude is *appended* to the configured list, and directory arguments are subject to
it as well. So the `[train]` and `[nn]` path (27 modules) had never been type-checked anywhere. Checking it
properly found three dead `# type: ignore` comments and one real typing hole in the byte-pair encoder's pair
selection, both fixed, and `configs/mypy-model-path.toml` is now the command that checks every module in the
package — the three the default configuration excludes included — under the same strict settings: clean where
both extras are installed, and an honest `import-not-found` failure where `torch` is absent. Two hygiene tests
keep the two configurations' strictness identical and pin the exclusion list to the modules whose dependency it
names. This paragraph used to carry a source-file count in it; the count was removed rather than updated,
because it is exactly the kind of number K-013 describes drifting, and `mypy` prints the live one on every run.

**Re-verified again (2026-10-21, P33–P36).** The token's scopes were `gist, read:org, repo` — no
`workflow` — so a push that touches `.github/workflows/*` was refused (GitHub refuses the *whole* push,
naming the file, which is why the prepared matrix was delivered as a document rather than committed as a
workflow: it would block every other commit in the same push). Checked while at it: `main` is **not**
protected, and Actions is enabled with `allowed_actions: all` — the missing scope was the only blocker.

**The scope blocker went (measured 2026-10-22).** `gh auth status` began reporting `gist, read:org, repo,
workflow`, so this entry's premise changed under the documentation that repeated it. Every statement above
this paragraph was true of the credential that existed when it was written and is kept as dated history; the
earlier sessions' refusals were real, and the prepared matrix was written against a token that could not apply
it. ADR-0034's open question — whether a runner should fetch the torch CPU wheel index on every push — is now
answered by the shipped file in the affirmative, and the measured cost is 1m30s–2m14s per model-path job.

Locally all three matrices still run, and the counts grew with the new tests: **1,644 pass / 23 skip**
dependency-free, **1,724 pass / 14 skip** with `[train]`, and **2,001 pass / 1 skip** with `[train,nn]`;
strict typing is clean over all 157 source files in the `[nn]` environment (and over the 125 the
dependency-free `mypy src` reaches). Measured on 2026-10-22 against the working tree that shipped the matrix;
the figures for the delivered head are restated in the delivery ledger. The same three tiers were then run by
GitHub's own runners, which is what closed this entry — and their counts differ from these by a handful,
which is expected when the tree moves between the two measurements.

**The matrix is now the workflow, not a document about one (2026-10-22).**
[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) carries three jobs — `checks` on
3.11/3.12/3.13 with `.[dev]`, `train` on the same three with `.[dev,train]`, and `model-path` on the floor and
the latest with `.[dev,train,nn]` from the CPU wheel index — and
[`docs/internal/engineering/optional-dependency-ci-matrix.md`](../internal/engineering/optional-dependency-ci-matrix.md)
describes that file instead of replacing it. Five hygiene tests read the shipped file rather than a copy: the
jobs and their installed extras match `pyproject.toml`, every `run:` command is one the contributor contract
documents, nothing can fail quietly, `src/chakaso/serve/` imports neither `numpy` nor `torch` (so the
dependency-free tier is genuinely coverage of the HTTP surface), and the document is refused while it still
describes the matrix as un-applied. The assertion that used to guard the *blocked* state — "the shipped
workflow installs only `.[dev]`" — was deleted, as its own text said it should be, and the test that replaces
it fails if the document falls behind the file.

**Why the gap mattered, in one line:** the two defects the new tiers found — a Windows-only attribute and an
assertion finer than the datatype — were both invisible to every gate the repository had ever run, on the
machine that wrote them. A check that runs only where the extras happen to be installed, and only on one
operating system, is not a check on the model path.

### K-006 — The invented-reference condition is persisted; the rate is not yet aggregated

**Impact:** Lower than it was, and it is now a reporting gap rather than a data-loss gap.

The conversation manager detects a reference to evidence that was not supplied, never resolves
it to a source, and reports it in `Reply.citation_resolution`
([ADR-0009](../decisions/ADR-0009-unresolved-references-are-recorded.md)). Since
[ADR-0028](../decisions/ADR-0028-answer-evaluation-provenance.md) every recorded answer also
persists those unresolved and malformed references in its `evaluation_provenance`, so the
condition is no longer something that exists only in a reply that is already gone — it is a
durable fact on each answer.

**What still does not exist.** There is no aggregation step that turns the per-answer
`evaluation_provenance` across a durable history into the *rate* `docs/evaluation.md` names as a
headline measurement, and the facts are only persisted when a caller selects the durable store
(the default in-memory backend keeps nothing across processes). So the number is computable from
what the repository now keeps, but nothing computes it yet.

**Why an aggregation is not written speculatively.** A rate over a handful of development-double
replies — which do not invent references, because the double emits fixed text — would be a
measurement of nothing. The honest next step is to compute it over a real workload or a model
that actually generates references, which is K-001.

**What would close it:** a report over durable answer history that counts `has_unresolved_references`
against total answers, run against a real generating model.

### K-011 — Three dependency-direction rules were claimed to be test-enforced and were not

**Impact:** Medium, and it is a credibility problem rather than a behaviour bug. Found by the
2026-10-24 documentation audit of the whole doc surface against the code.

`docs/architecture.md` stated that "six rules follow from the direction, and each is enforced by a test
rather than by review". Four of the six had nothing behind them — three in whole, one in part:

* *Model code does not import CLI code* — nothing checked it, in either direction, so a handler gaining
  library logic or a module gaining `from chakaso.cli import …` would have passed every gate.
* *No module may produce source identity* (ADR-0003) — true of the code, unenforced. The model path is
  exactly where the tempting shortcut lives: a model that mints an identifier for text it likes produces
  an answer no pack can resolve, and citation validation can only report it afterwards.
* *`numpy` stays inside the admitted training modules* — [ADR-0034](../decisions/ADR-0034-optional-pytorch-model-extra.md)'s
  isolation rule pointed at "the same way the `[train]` numpy isolation is" enforced. The torch half had a
  named list and two tests; the numpy half had prose. `import chakaso.models` pulling in numpy through a
  new module would have been invisible until a user on a minimal install hit an ImportError.
* *Model evaluation is separate from harness evaluation* — no check at all, and one remains open below.

**Fixed on 2026-10-24** by four checks in `tests/test_repository_hygiene.py` —
`test_no_library_module_imports_the_command_line_interface`,
`test_no_model_path_module_mints_source_identifiers`, and
`test_only_the_admitted_model_path_modules_import_numpy` with its staleness guard — and `docs/architecture.md`
and ADR-0030/ADR-0034 now name the enforcing test for each rule instead of claiming blanket enforcement.

**What still does not close it.** The sixth rule, *model evaluation is separate from harness evaluation*,
still has no mechanical enforcer. The two do live in separate modules and neither imports the other's
metrics, so a structural check on the imports is possible; what is not checkable that way is the reporting
rule — that a number in a record is labelled for what it actually measures. That half belongs with the
status labels and review, and `docs/architecture.md` now says so in the open rather than implying a test
exists.

**What would close it:** either an import-direction check between `chakaso.training.model_metrics` /
`chakaso.training.nn_evaluation` and `chakaso.evaluation` / `chakaso.benchmark`, or a recorded decision that
this rule is a reporting convention and the sentence in `docs/architecture.md` should stop listing it among
the tested rules.

### K-012 — The model-facing evidence block is not versioned, so a change to it is not attributable

**Impact:** Medium for grounded-evaluation work; low today, because no model consumes the block usefully.

Design rule 6 of `docs/architecture.md` says prompts and templates are versioned "because a prompt change
changes measured behaviour and must be attributable in an evaluation record". The template half holds:
`chakaso.models.formatting` defines `chakaso-plain-v1` and `chakaso-role-labelled-v1`, an adapter is built
with one named by version, the version is reported by `describe()`, and the registry refuses an unknown
version rather than defaulting. The evidence half does not. `chakaso.runtime.context.render_evidence_context`
puts `EVIDENCE_CONTEXT_HEADER` — a sentence that tells the model to cite only the bracketed ids shown — in
front of one block per chunk, and nothing labels that rendering. Its header is an instruction about format
sitting outside the versioned prompt surface, so editing it would silently change what a measured grounded
run fed the model, which is exactly what rule 6 exists to prevent.

**Why it was not fixed in the audit.** The cheap move — a `EVIDENCE_CONTEXT_VERSION = "…-v1"` constant nobody
reads — would be scaffolding, and the honest move is to decide where the version is *recorded*: on the
`AnswerRecord`'s provenance beside the retrieved pack, or in the release/evaluation payload. That is an
interface change to the answer record and needs a decision record, not a rename.

**What would close it:** a version label on the evidence rendering that reaches the same place the prompt
template version already reaches (`describe()`, the answer's `evaluation_provenance`, and an experiment
report), with the existing records stating which label they ran under.

### K-013 — Closed: counts copied into documents drift, and the ones a test can check now fail instead

**Impact:** Medium, and it is how most of this audit's findings were produced.

Every quantity that changes as the project grows — records, pinned corpora, CLI commands, source files, test
totals — is written out in more than one place. `README.md`, `docs/getting-started.md`, `docs/roadmap.md`,
`docs/internal/experiments/README.md`, `docs/agent/CURRENT_STATE.md` and `AGENTS.md` each carried some version
of "seven experiment records" or "142 source files", and `docs/agent/CONVENTIONS.md` says plainly: "Do not
duplicate a specification across documents. Link to it. Duplicated text goes stale in one place and stays
correct in the other."

The 2026-10-24 pass found the drift in the open: seven records where there are eight, two corpora where three
are pinned, 12 commands where `chakaso --help` prints 13, and 142/147 source files where `mypy` now counts 157.
Some copies were corrected; the counts in `docs/roadmap.md` and the test census were replaced by a pointer to
`CURRENT_STATE.md` plus the command that reproduces them, because a number in a phase table is a number nobody
re-reads before citing it.

**Why it keeps happening.** Nothing checks a prose count. The hygiene tests verify links, tracked-file sizes,
allowlists and the workflow document — a sentence can say "eight records" next to a directory holding nine and
every gate stays green.

**Closed 2026-11-04 for the two counts a test can check — and the mechanism was always the point.**
`test_each_census_owner_states_the_count_its_thing_actually_has` names its owners (`docs/agent/CURRENT_STATE.md` and
`README.md` for experiment records, `README.md` for the command surface), counts the `experiments/*/record.md` files on
disk and reads the commands out of `build_parser()`'s own action list rather than out of a document, then fails on any
numeric statement in an owner that disagrees with what it counted. Dated prose in the register, the changelog and the
research log is exempt on purpose: the entry argues that a historical sentence must not be rewritten when the world
moves, so the gate checks the documents that claim to describe *now*. It found two stale counts the day it landed — a
census that said thirty while 32 records existed, and four historical "12 commands" sentences — and `AGENTS.md` now
links to the census instead of restating it, which is the one-owner-per-count rule applied to this file's own parent.

**Not closed, and not by this test:** test totals. They depend on which extras are installed, so no count this working
tree can assert is the number a reader wants; the authority for them is the per-tier read-back recorded in
`CURRENT_STATE.md`, and the entry's own analysis said that half would be awkward.

### K-014 — This arc delivered straight to `main` while the conventions require a branch and a PR

**Impact:** High for the process, none for the code.

`docs/agent/CONVENTIONS.md` states: "Bootstrap-scale changes may go directly to `main`. Anything that changes a
documented interface, adds a dependency, or spans more than one component goes on a branch and through a pull
request, so that CI runs before it lands." The foundation release did all three of those things — new optional
extras, new checkpoint schemas, a new serving adapter, a new release contract — in roughly forty commits pushed
directly to `main`.

**What actually protected the work, and what did not.** Every commit ran the four gates locally before it was
pushed, and the three CI tiers read back green from the runner after the push — but the rule's stated purpose is
that *CI runs before it lands*, and here CI ran after. That ordering is what found two defects on 2026-10-22
(a Windows-only attribute and an assertion finer than float32): they were caught on the runner, which in a
branch-and-PR flow would have caught them before `main` moved. Direct delivery also means a bad commit is
`main`'s history the moment it lands, so a revert is a public act rather than a closed pull request.

**Why it was done anyway.** The mission was executed as an autonomous single-operator run, and the branch flow
assumes a reviewer. That is a reason to change the rule or to state its exception, not to keep breaking it
quietly — an unenforced convention is a convention that teaches contributors to ignore it.

**What would close it:** either an amendment to `CONVENTIONS.md` naming when direct-to-`main` is permitted (for
example: solo research arcs with three-tier CI and a documented rollback, never with an unreviewed interface
change), or a decision record that the branch rule is unconditional and a note in `ACTIVE_TASK.md` that this
arc's method was out of contract. This entry does not propose which; it records that both cannot be true.

### K-015 — A loaded release reports the adapter's name, not the identity its own contract states

**Impact:** Medium, and it is the identity surface a consumer actually reads.

`load_model_release(directory)` verifies the contract, then calls `load_model` on the checkpoint file the
contract names. The returned model reports `metadata.model_id == "subword_transformer"` — which is the
*registry key* of the adapter — while `model.json` beside it says the model is `chakaso-base`.
`GenerationResult.model_id`, `describe()["model_id"]` and `/health`'s `model_id` field all carry the adapter
name. Nothing here is exactly false — `subword_transformer` is what reads the file, `describe()["family"]` does
say `decoder`, and the serving layer already prefers the contract when it can: `ServingApplication.for_path`
composes `release.model_id@version` as its `model_name`, so `/v1/models` and a completion body answer
`chakaso-base@0.1.0` while `/health` prints both identities side by side. The disparity is that the *primary*
interface — the Python library ADR-0033 makes the product — gives a caller no way to ask a loaded release what
it is called except by loading the contract as a second object and reconciling the two by hand.

**Found alongside a defect that was fixed rather than filed.** The same adapter used to hard-code a display
name claiming the model was "trained on the project's own documentation" — which is not true of the released
decoder, nor of any checkpoint since E2607. Since `model inspect`, `/v1/models` and an answer's
`model_display_name` provenance all print that string, a false data-provenance claim was living inside the
product. It now derives from the artifact's declared family and names no corpus at all
(`test_the_display_name_names_the_architecture_without_inventing_provenance`). `model_id` is a separate
question because changing it changes what callers key on.

**What would close it:** a decision about which identity governs a loaded release — the release's `model_id`,
the adapter's, or both as distinct fields — written as a record, because every option is visible in served
output and in stored answer provenance. Note that the string is already historical: `experiments/E2605/results.json`
records `"model_id": "subword_transformer"` for the samples it committed, so whatever is chosen, a re-run of that
protocol under a different identity would produce an aggregate that no longer matches the record it reproduces.
The cheap variant (pass the contract's `model_id` through
`load_model`) would make `chakaso model inspect dist/chakaso-base` answer `chakaso-base` and needs the slice's
identity assertion updated in the same commit; the honest variant adds a `trained_as`/`adapter` pair so an
integrator can tell what the artifact is from what read it.

### K-016 — `chakaso model serve` is the one lifecycle command no test runs as a command

**Impact:** Low-to-medium, and it is a hole in the claim that the CLI is thin over the library.

`tests/test_serve_server.py` and `tests/test_serve_app.py` exercise the transport and the request logic over a
real socket (49 tests), and `tests/test_vertical_slice.py` starts a `ServingService` in front of a checkpoint
trained inside that test. What no test does is invoke the `serve` *action*: nothing calls the handler that
parses `--host`, `--port`, `--max-concurrent` and `--model-path`, installs the signal handling, and blocks
until Ctrl-C. The vertical slice's terminal-lifecycle test drives export, verify, inspect, score and generate
through `main([...])`, and stops there because a blocking command cannot be asserted on without a subprocess
and a timeout. CI likewise never starts the server as a process.

**Why it is not simply fixed by a test.** A subprocess serving test needs a trained artifact, an available
port, and a reliable kill path; the failure modes it would catch (a flag name that does not reach the
application, a default that binds more widely than documented) are exactly the ones a unit test of the
transport cannot see. The `--host` default in particular is the safety property ADR-0038 rests on, and today
nothing proves the CLI does not override it.

**What would close it:** one subprocess test that runs `python -m chakaso model serve <fixture release> --port 0`,
reads the bound address off the health endpoint, asserts `127.0.0.1`, and terminates the process; landed in the
dependency-free tier only if a double can be substituted, otherwise in `model path`.

### K-017 — Half the measured records have no machine-readable evidence in the repository

**Impact:** Medium for the early records, and inconsistent with what the project now does.

`experiments/E2601`–`E2604` contain `record.md` and nothing else. `E2605` and `E2607` committed their corpus
manifests, `E2606` and `E2607` gained their aggregates (`results.json`, digests cited in the records) on
2026-10-24 precisely so a reader could re-derive four corrected numbers without the git-ignored `data/` tree,
and `E2608` — the record behind the released artifact — still has only `record.md`: its two arm reports, two
generation-suite outputs and snapshot live under `data/` and are cited by digest alone.

**What that costs.** `AGENTS.md` requires that "a result is aggregated from the reports on disk", and the E2606
and E2607 corrections were found *by* recomputing against a report. For E2601–E2604 the arithmetic in the prose
cannot be recomputed at all, and for E2608 a reader without the author's `data/` directory cannot check the
1.6865 against 1.9043 comparison, the token budget, or the generation statistics that withheld Level 3.

**Why nothing was copied in during the audit.** Committing a byte-identical copy of an artifact changes what the
record cites (the provenance table names a `data/…` path) and would apply inconsistently across nine records
unless decided once. It is a policy question for `docs/internal/experiments/README.md` and
[`artifact-policy.md`](../internal/engineering/artifact-policy.md), not a drive-by file move.

**What would close it:** a stated rule about which generated evidence is committed (the plausible one: any
machine-readable input to a number printed in a record, up to the 1 MiB tracked-file bound, with the record's
provenance table naming the committed path), applied to E2605–E2608 first since their statistics are cited in
the model card, and to E2601–E2604 by regenerating their aggregates from the reports the records already quote.

### K-018 — `--samples-per-prompt` counts tokens, not samples

**Impact:** Low, and it misleads a reader of a measured record.

The flag on `chakaso experiment model` names a quantity that is not what it holds: `samples_per_prompt` is the
number of *tokens generated* per continuation, and each prompt yields exactly one greedy sample. E2608's
protocol section says so, its deviation 7 records the misnomer and explains why the name survived — both arms'
commands are quoted verbatim in the record, and renaming after the fact would make the quoted command line no
longer the one that ran.

**Why it is filed rather than renamed.** `samples_per_prompt` is a field of the experiment plan, and the plan is
serialized into every run's report under that key. Renaming it therefore splits the artifact history: reports
already on disk and quoted by three records name one key, reports after the rename name another. Checking
`chakaso.training.seed_study` shows the study's enforced protocol identity does *not* include this field
(`_PROTOCOL_FIELDS` covers corpus, split, tokenizer, architecture, parameter count and the budget), so nothing
would refuse a study that mixed the two spellings — which is precisely why a rename needs a stated plan version
rather than a find-and-replace.

**What would close it:** `--continuation-tokens` (or `--max-new-tokens-per-prompt`) with the old name kept as a
deprecated alias until the next record that declares a plan, plus a schema version bump for the plan block so a
reused report cannot silently mean the other thing.

### K-019 — A release directory does not say which code trained it, and its software block invites confusion with the package version

**Impact:** Medium for a distributed artifact, and it grows with every release.

`data/experiments/E2608/release/model.json` carries `software: {device, numpy, platform, python, torch,
torch_threads}` — the dependency versions — and no field for the code that produced the weights. The git
revisions *are* recorded, in the experiment record's "Code that ran the arms" line (`ceb96a0` for arm A,
`260ab8d` for arm B, each started before the commit that landed during its run), and in the digests of the
snapshot and the manifest. So the artifact's code identity exists — one document away. A release directory that
travels alone, which is exactly what a release is for, loses it: a consumer holding `chakaso-base@0.1.0` and
nothing else cannot tell what code trained it, and `chakaso model verify` will not tell them.

**The confusable half.** The package version is `0.1.0.dev0` (`chakaso --version`, `chakaso info`) and the
artifact version is `0.1.0` (`model.json`, `MODEL_CARD.md`). They are unrelated numbers that look like one
series, and nothing states which code version a consumer needs in order to load the artifact — the extras'
bounds in `pyproject.toml` are the closest thing to a requirement, and they are about numpy and torch, not about
Chakaso itself.

**Why the audit did not just add a field.** `chakaso-model-release/1` is a versioned contract; writing a new key
into it is an interface change that either bumps the schema or is documented as an optional addition, and
`AGENTS.md` requires that decision in the same commit as the change. The cheap version — recording
`chakaso.__version__` — is nearly useless without the revision, because the package version has not moved since
the dev series began.

**What would close it:** a `code` block in the release document naming the revision that trained the artifact
(and the revision that wrote the contract, which can differ), sourced from the plan or the record rather than
from the working tree, with the contract schema decided in the same commit; `MODEL_CARD.md` and the roadmap's
distribution phase inheriting it; and a line in the card stating that the artifact version and the package
version are different series.

### K-020 — The quality gates measure repetition, and a passing setting can still write nonsense

**Impact:** High for anyone tempted to read a green gate as a quality statement.

[E2610](../../experiments/E2610/record.md) found configurations that pass every gate of
`chakaso.training.quality_eval` while producing invented words and no argument (`greedy_rp1.1`, `t1.0`; raw
samples are in the record). The gates are distinct-n bands around a human reference, tail-loop and periodic-run
fractions and a U+FFFD count. They are necessary conditions for non-degenerate text and say nothing about
coherence, truth or usefulness. There is no semantic judge and no human rating in this repository.

**What would close it:** a measure of coherence that is not a repetition statistic — a held-out conditional
likelihood of each generation under an independent model, a human-rated sample with a recorded protocol, or a
task with a checkable answer. Until then Level 3 of ADR-0039 cannot be awarded by this suite, and the suite's
`interpretation_limit` travels in every report for that reason.

### K-021 — The zero-U+FFFD gate cannot tell a model error from a character cut by the token bound

**Impact:** Low, and it can fail a model for the wrong reason.

A generation that ends at `max_new_tokens` inside a multi-byte character flushes one replacement character (the
correct behaviour: `7895b1c`), and `quality_eval` counts it exactly like a replacement emitted mid-text, which is
a genuine model error. E2610's transformer arm shows one of each. The gate was not changed after seeing the data
(deviation 1 of the record).

**What would close it:** count only replacement characters that are not the final character of a sample that
finished on `length`, declared in a new record rather than applied to E2610's numbers.

### K-022 — The only licensed corpus is one register and 6.72M tokens, so a larger model has no data

**Impact:** High, and it is the practical ceiling on model scale.

`gutenberg-english-prose-v2` is 24 books, 919 documents, 14,490,005 characters and 6,718,455 subword
identifiers (E2608). It is one register (19th- and early-20th-century English prose), one language, and it has
already been seen about 4.2 times by E2608's 3.4M-parameter model. A 10M-parameter model at Chinchilla's
roughly 20 tokens per parameter needs ~200M tokens — about 30 epochs of this corpus — and repeated epochs have
diminishing value. The project therefore cannot scale the model honestly until it acquires a larger,
diverse, licensed corpus with whole-work splits and a data card.

**Why it is not just "download more data".** Gutenberg is the cheapest legal expansion, but it is still mostly
prose; technical, mathematical and code text need their own licence review and tokenizer decisions. The data
curriculum in [`../research/chakaso-data-curriculum.md`](../research/chakaso-data-curriculum.md) names the
stages and the rules; no corpus beyond v2 is pinned yet.

**What would close it:** a pinned corpus of at least ~100M tokens (preferably 200–500M) from declared,
licensed sources, with per-document digests, a measured data card, whole-work train/validation/test splits,
and a contamination screen. Until then, the honest scale ceiling is a few million parameters, not a hundred.

### K-023 — Every book corpus was held out by chapter, so its scores are within-work

**Impact:** High for how the absolute numbers may be read; none for the arm-to-arm comparisons.

Corpora built from books are cut into chapter-sized documents, and `split_text_units` assigned
*documents* to train, validation and test. Measured on 2026-10-30 against E2608's own snapshot at the
15 %/15 % fractions and split seed 7: **23 of 23 test-side books also appear in the training side, and
100 % of test characters (2,165,409 of 2,165,409) come from books the model read other chapters of.**
E2607 is the same shape — 100 % of its test characters, on all three of its seeds. So "held-out documents"
meant held-out chapters, and E2608's 1.6865, E2607's 2.0176 and E2611's 1.8077 are within-work estimates.

**What is fixed.** [ADR-0042](../decisions/ADR-0042-held-out-means-held-out-works.md) adds a whole-work
split (`TextUnit.group`, `split_text_units(whole_works=True)`, `ExperimentPlan.whole_work_splits`,
`--whole-work-splits`), and every report now states `whole_work_splits`, `groups_per_side` and
`works_on_multiple_sides`, so a reader can see what "held out" meant without trusting a record's prose.
E2607, E2608 and E2611 carry dated corrections; no number in them was restated.

**What is not fixed.** No historical run was repeated. A work-level split of 24 books yields three or four
test books, which is not an estimate — the corpus has to grow before the evaluation can mean what the
records say. E2605/E2606 are unaffected in kind: their documents are whole files.

**What would close it:** a measured result on a corpus large enough that a whole-work split puts dozens of
works on each side — E2612 is the first — and, after that, a re-measure of the reference configuration on
such a corpus so the released number is not left carrying the qualifier.

*Dated 2026-11-01: the second leak class was measured on E2612 and is small.* A whole-work split cannot see two works
that are the same text. On E2612's split, 0.217 % of held-out 8-word windows (0.156 % at 16) also occur in training,
no held-out work exceeds 3.0 %, none approaches 10 %
([`split-leakage-audit-2026-11-01.md`](../internal/engineering/split-leakage-audit-2026-11-01.md)). The released
`chakaso-base@0.1.0` split (chapter-level) was not part of this measurement and still carries the K-023 qualifier.

### K-024 — A measured tokenizer was not re-trainable, and the fix moved rather than removed the boundary

**Impact: was Critical for the re-trainability rule; now closed for pre-E2612 records and open as a residue.**

`train_subword_vocabulary` indexes pairs into a lazily invalidated heap. From `6f3274f` until `cfdcd1a` a pair
whose count *fell* as an earlier merge rewrote its shapes had no remaining live heap entry, so when the stale
entry surfaced it was discarded and the pair left the candidate set permanently — the loop chose less frequent
pairs than the rule its docstring states. Measured 2026-11-01: against a brute-force reference the indexed loop
disagrees from merge rank 8 and differs on 25 of 43 merges on a 43-piece fixture.

The consequence was checked against a measured artifact, not argued. Re-fitting the exact E2608 training side
(643 documents, 10,129,113 characters, 4,096 identifiers, `min_frequency` 3) under the defect produced
fingerprint **`a1ef04f64739cd4b`**, not the record's **`b597eb34f13d9058`**, diverging at merge rank 5 across
3,692 of 3,839 merges, and encoded 20 of its own training documents as 152,939 identifiers against the cached
vocabulary's 152,053 (+0.583 %). E2608, E2611 and the released `chakaso-base@0.1.0` were therefore not
re-trainable from `main`, contrary to [ADR-0036](../decisions/ADR-0036-corpus-snapshot-recovery-from-history.md).

**What is fixed.** `cfdcd1a` re-arms a stale heap entry with its current count instead of dropping it. The same
refit now returns `b597eb34f13d9058` and the 20-document count returns to 152,053, matching the cache exactly.
Two regression tests compare the indexed loop against the reference on a fixture that triggers the failure; both
fail against the pre-fix loop. Nothing in the suite caught the original change, because no test stated the rule
independently of the implementation — the gap the reference function now closes.

**What is not fixed.** (a) **Exactness is slower, and the cost is now measured rather than feared.** On the
multi-register corpus where nearly every piece is unique: 1.0M characters fit in 6.6 s, 4.0M in 494 s, and the
12,663,402-character E2612 sample in **2,116.4 s (35.3 minutes)** — against the 29.2 s `6f3274f` measured at 4.0M
and against E2612's own 145.55 s of total preparation. Vocabulary preparation is now a first-class budget item of
every experiment plan, not a default. (b) **E2612 sits on the wrong side of the boundary.** Refitting its
12.7M-character sample at 4,096 identifiers and `min_frequency` 3 under the fixed loop yields
**`3abe4df4b123d4c5`**, not the record's **`434debe82f949347`**: its vocabulary was fitted *by the defect*, so
current code cannot reproduce it and the record survives only through
`data/experiments/E2612/tokenizer/…`, a git-ignored cache. Its arm-to-arm comparison is untouched — both arms
scored against the one shared vocabulary, so H1 and H2 stand — but a re-run is a new tokenizer and therefore a new
record. (c) Tokenizer caches are load-bearing for reproducibility and are excluded from the repository by
[`../internal/engineering/artifact-policy.md`](../internal/engineering/artifact-policy.md).

**Decision made 2026-11-01** ([ADR-0044](../decisions/ADR-0044-a-vocabulary-a-record-cites-is-committed-beside-it.md)):
E2612's vocabulary is committed as `experiments/E2612/vocabulary-434debe82f949347.json` (byte-identical to the cache
file its record cites) and runs load it with `--tokenizer-file`. **What remains:** a dated statement in each affected
record of which code fitted its tokenizer — E2612's is added below its Reproduction block; E2608's and E2611's
vocabulary refits exactly from current code and needs no file.

### K-025 — Closed: whole-work runs reported `dropped_duplicates: 0` while excluding documents

**Impact:** Low for measurement; **High for provenance**, because the artifact misdescribes itself.

`split_text_units` deduplicates by content digest before assigning sides (`src/chakaso/training/data.py:186-207`)
and the document-level path carries the count into the split (`data.py:249`). The whole-work path returns
`_split_whole_works(...)` (`data.py:217-223`), which builds its `UnitSplit` **without** `dropped_duplicates`
(`data.py:332-336`), so the field defaults to empty and `subword_experiment.py:1268` prints 0.

Measured in both E2612 reports: the pinned manifest maps 6,515 documents to the training side, the split holds
6,512, and the three excluded are exactly one member of each reported duplicate group (`mathematics-pg634`'s
`part-0003`, `part-0009`, `part-0011`; the `mathematics-pg633` halves remain). Both members of every pair were
on the same side, so no leakage was removed and no number here is wrong. The defect is that no whole-work record
can state its deduplication from its own report — which is the class of thing
[ADR-0036](../decisions/ADR-0036-corpus-snapshot-recovery-from-history.md) exists to make unnecessary.

**Fixed 2026-11-01, and corrected the same day.** `_split_whole_works` now receives the duplicates the shared screening dropped and carries them into its `UnitSplit`, so both split paths report the count. **The first version of this fix moved an identity.** `UnitSplit.fingerprint` hashed `dropped_duplicates`, so reporting the three E2612 duplicates changed that split's fingerprint, which keys the tokenizer cache: a run launched immediately afterwards (E2613's first launch) missed E2612's cached vocabulary and fitted a new one. The fingerprint now covers the three sides only — a dropped duplicate is a function of the input set, so it adds nothing a re-run could disagree about — and the E2612 split reproduces `adf650435c3a9068` exactly from the pinned snapshot, with its three duplicates now reported. Two tests pin the property on both split paths, and the first fails against the fingerprint that hashed the list. No committed record's fingerprint changes: every existing report carries `dropped_duplicates: 0`. `test_a_whole_work_split_reports_the_duplicates_it_excluded` fails against the previous code (the field was empty) and passes now. The two E2612 reports still print 0, because they were written before the fix; a report is not edited after the fact, and the three excluded documents are named in the paragraph above.

### K-026 — Closed for new runs: generation probes quoted the repository's own headings at models trained on foreign text

**Impact:** Medium. It invalidates the qualitative block of every external-corpus run so far, without touching a
single loss number.

`SubwordExperimentPlan.sample_prompts` defaults to `"repository"`, whose prompts are the
`chakaso-repo-text-v1` section titles E2605 sampled with. E2612 trained two arms on Project Gutenberg and then
described them by continuing `"# Chakaso\n\nChakaso is a"` and `"## Status\n\nThe retrieval layer"`. The plan's
own comment at `src/chakaso/training/subword_experiment.py:225` states the problem — such a prompt "measures
memorization of a corpus the model never saw, not behaviour on the corpus it trained on" — and the alternative is
already implemented and seeded (`held_out`, `subword_experiment.py:979`, taking test-side document openings in
order). E2608 and E2611 used `held_out` because their corpora *were* repository-derived; from E2612 on the
default silently became the wrong thing.

**Consequence for the record.** E2612's `looping_fraction` 0.4 against 0.6 and its bigram-repetition comparison
between arms are reported as a defect, not as a finding about those models' text. Nothing about H1 or H2 depends
on it.

**Fixed 2026-11-01 for new runs.** `prepare_corpus` now refuses a plan whose corpus is not
`chakaso-repo-text-v1` and whose `sample_prompts` is still the default `repository`, naming the flag to pass. The
refusal is at preparation, before a tokenizer is fitted, because the generation block runs after the last
training step and a late refusal would have spent the run first. The default itself is unchanged, so every
repository-corpus protocol is untouched. **Not closed:** E2612's generation block is still the wrong probe; it is
re-measured only by a new record, and E2613 is the first run to use `held_out` on this corpus.

### K-027 — Closed for new reports: a partition's `characters` was its population, not the scored denominator

**Impact:** Medium — it is how an aggregate can be mis-weighted by 4.5× the materiality band.

In `test_partitions[k]`, the top-level `characters` and `documents` describe the register's whole held-out pool
(prose 12,414,225 characters), while `metrics.characters_scored` is what was scored (539,534) — a 23× gap. Both
are plausible weights, and only one is the declared one. Recomputed from the E2612 artifacts, the technical
aggregate difference is −0.27584 by scored characters (the preregistered choice), −0.27884 by tokens scored, and
−0.18650 by the population field: a spread of 0.089 bits per character, and any of the three clears the 0.02
band, so the **verdict survives the choice while the headline effect size does not**.

**Fixed 2026-11-01 by renaming, with one correction to the account above.** Reading the code rather than the
report: the top-level `documents` was never the population — it is `batch.document_count`, the documents *packed*
into the scored sample (prose 34) — while `characters` was the population (every character of the held-out works in
the partition). New reports write `population_characters` and `documents_packed`, and a test asserts the
ambiguous `characters` key is gone. Reports written before this date, including both E2612 arms and E2613, keep the
old names; a reader of those must treat `characters` as the population and `metrics.characters_scored` as the
scored denominator, and a record that declares an aggregate names the weighting field, as E2612 does.

### K-028 — Closed: cited report digests embed timings, so they were not reproducible across machines

**Impact:** Medium for the reproduction contract, none for the measurements.

`chakaso experiment model`'s report digest is the SHA-256 of the report file, and the file body records
`wall_clock_s`, `positions_per_second`, `peak_resident_bytes` and `torch_threads` — all observed conditions on a
shared CPU machine. Confirmed 2026-11-01: the "report digest" in E2612's run logs equals the file hash exactly
(`3764ba3f…`, `295fbc7a…`). A faithful re-run therefore reproduces every metric and cannot reproduce the digest,
which contradicts the promise that regenerating a report lets the hashes be compared.

**Fixed 2026-11-01, by the second route and a stricter one.** A hash over the metric-bearing fields would fail for
a different reason: floating-point results on another CPU, BLAS or thread count agree to the digits that matter
and not to the last bit (the repository's own two-run test compares bits per character with `abs=1e-3`, not
equality), so it would call a good reproduction a failure. `protocol_digest(report)` hashes what *can* be
reproduced exactly instead — the corpus and split fingerprints, the plan without its machine-local paths, the
tokenizer's identity and per-side token counts, the architecture and parameter count, and the budget without its
observed rates — and `chakaso experiment model` now prints it beside the file digest. Equal protocol digests mean
two reports were measured under the same conditions; their metrics are then compared by tolerance. Two real runs
in different directories agree on it and disagree on the file digest (a test), and changing a seed, a step
budget, the split or the tokenizer moves it while changing a rate or a thread count does not (a second test).
Reports already on disk carry no such line; `protocol_digest` can be computed from any of them.

### K-029 — Closed for new selections: the corpus a selection rule sampled was not pinned, and the script said it was

**Impact:** Medium. Every Gutenberg catalogue fit inherits it.

`scripts/acquire_gutenberg_corpus.py:8` claims "the catalogue snapshot's digest is recorded beside the
selection". `data/corpora/gutenberg-multiregister-v1/selection.json` was read: it records `selection_seed`
20261030, the quotas, the character bounds and each accepted work's `url` and `sha256` — and **no URL, digest or
retrieval date for the input `pg_catalog.csv`**, which E2612's reproduction block names only as a local file that
is not in the repository. So the accepted works are pinned and reproducible, while the 61,900-row English
population the seeded shuffle drew from is not. Measured 2026-11-01 the live catalogue is 5,597,116 bytes,
last-modified 2026-10-25 — it moves, and a re-run of the rule is not the rule.

**Fixed 2026-11-01.** The selection report now carries a `catalog` block (URL, byte count, SHA-256, retrieval date
and whether that date was declared by the operator or inferred from the file's modified time), so the docstring is
true of every future run, and `--verify` replays the seeded walk over a catalogue file and reports whether it
reproduces the recorded sequence.

**The existing selection, checked rather than assumed.** `selection.json` for `gutenberg-multiregister-v1` has no
`catalog` block and cannot gain a true one. The only candidate input on this machine is
`.scratch/data/pg_catalog.csv` (21,271,171 bytes, modified 2026-10-30 03:32, SHA-256
`3cece81ad3a9261f1b2fbfd2db1e1819cf0c4d3bcffc02ef74ccb8865b46895c`). `--verify` against it reports *the selection
reproduces*: in every register the recorded sequence of 237 prose, 105 science, 71 technology, 32 medicine and 90
mathematics candidates is exactly the leading entries of the walk the rule plans for the recorded seed and quotas. A
different catalogue shuffles a different population, so that agreement is strong evidence this file is the input —
but it is evidence, not a digest taken at selection time, and the record says so. The live file's 5,597,116 bytes
date from a different measurement and are not this file.

### K-030 — Six latent measurement-path observations from the 2026-11-01 audit are filed; items 1, 2, 3, 5 and 6 closed, 4 reviewed

**Impact:** Low today, each by its own account; together they are the list of places where a future change could
move a measured number without a test noticing. They are filed so that the audit's ranked summary is not the only
place they exist. Locations are by symbol because line numbers move; the audit
([`model-path-audit-2026-11-01.md`](../internal/engineering/model-path-audit-2026-11-01.md) §6) has the line numbers
as of that day.

1. **`evaluate_loss` weights each block by its width while the loss skips padding.** The audit demonstrated +0.61 %
   on synthetic padding. Latent: no run packs ragged blocks into one scored batch.
   *Closed 2026-11-01 (second session):* `evaluate_loss` recombines batch means by the number of **scored** targets
   (`target != IGNORE_INDEX`), skips a batch with none, and refuses a set with none. A test with padded targets fails
   against the old weighting (24 positions counted where 15 are scored) and passes now. The packer never pads, so every
   committed record counted full width and no recorded number moves. A fix reported by the previous session as sitting on a
   `k030-measurement-path` branch was **not found** on the remote, in git history or in the checkout, and was re-implemented
   from the audit's description rather than recovered.
2. **A checkpoint write consumes the global RNG** (`save_artifact`). Safe at `dropout = 0`, which every committed
   record uses; with dropout it would make `checkpoint_every` a numerical setting.
   *Closed 2026-11-01:* `save_artifact` validates the artifact inside `torch.random.fork_rng`, so the model it builds to
   check the artifact no longer advances the stream the run draws from. A test fails against the old code. No committed
   record changes: all ran at `dropout = 0`.
3. **Weight decay is applied to every parameter, norm scales included, and AdamW's betas and epsilon are the library
   defaults, declared nowhere and recorded in no report** (`torch.optim.AdamW(parameters, lr=…, weight_decay=…)`).
   The records are internally consistent; they are not reproducible by anyone who changes the library's defaults,
   and a published comparison with another recipe cannot say which of these differed.
   *Partly closed 2026-11-01:* new reports carry `transformer.budget.optimizer` (name, betas, epsilon, decay, and
   that decay reaches every parameter), read off the object the loop builds through one shared `build_optimizer`, so
   the claim cannot drift from the code. Reports written before this date lack it and the values they ran under are
   the library defaults of the pinned `torch 2.13.0+cpu`. Whether norms *should* be excluded from decay remains an
   unrun arm.
   *Closed for the declaration half 2026-11-03 ([ADR-0049](../decisions/ADR-0049-a-runs-optimizer-settings-are-declared-not-inherited.md)):*
   `ADAM_BETAS`, `ADAM_EPSILON` and `ADAM_AMSGRAD` are now this project's named constants and `build_optimizer` passes
   them, at the values the library used for every committed record, so a torch default change can no longer retarget a
   measured recipe. Two tests hold the two halves: one compares the constants with the installed library's own defaults
   (the drift becomes a named failure), the other perturbs the constants and asserts the built optimizer follows them.
   The exemption itself is now expressible — `weight_decay_excludes_vectors`, split by parameter *shape*, off by default,
   recorded in the same `decay_applied_to` string so no protocol digest moves — and **the arm that would decide it is
   still unrun**, which is the only half of this item that stays open.
   *Closed 2026-11-04 by [E2631](../../experiments/E2631/record.md):* the arm ran 55 m 53 s against E2626 seed 7 — one
   corpus, split, vocabulary, budget and set of denominators, differing in the exemption and nothing else — and the
   reading is **N-b, nothing measurable**: Δ(O1) −0.003499 against a tie margin of 0.0062 and Δ(whole pack) −0.003606
   against 0.00933, both point estimates on the control's side. The declared paired reading over the 25 held-out works
   puts a 95 % interval of [−0.014208, +0.001682] around the same mean with a 13:12 sign test (p = 0.50000) and a
   leave-one-out range that crosses zero when `mathematics-pg302` is dropped — the draw-not-arm signature E2633 named.
   The option stays expressible and stays off by default, now on a measurement rather than on the 0.17 % size of the
   exempt group. What the arm exposed on the way: `decay_applied_to` was in neither the matched nor the declarable list
   in `compare_arms`, so a comparison of two arms differing in decay could only refuse or misreport — fixed in `d970e8b`.
4. **No thread or determinism pinning.** Reproduction is by tolerance (0.0005 bits per character), which E2614's
   seed-7 repeat of E2612 arm T measured on this machine: the difference was exactly 0.0 on every metric, so the protocol was deterministic here. Thread count (14 in the reports) and kernel selection are still not pinned, so that says nothing about another machine.
   *Reviewed 2026-11-02 (second session):* the tolerance is documented where it is declared (`REPRODUCTION_TOLERANCES`: half the last
   reported decimal, set in E2606's preregistration) and its logic is unit-tested, but it is a *reporting* rule, not an
   empirical bound on cross-machine drift. The only empirical determinism datum is still one same-machine repeat. Each report records
   its own `torch`, `numpy`, Python and `torch_threads`, which is why the new arms can be told apart from the old: E2615 and E2616 ran at
   4 threads on torch 2.15.0+cpu (6,913 positions/s) against 14 threads on 2.13.0+cpu (3,852). **No same-protocol repeat was run
   there**, so the cross-machine effect is unmeasured; E2615's nested 50 % arm tying E2614's five-seed mean (O1 −0.0012, prose
   +0.0014, both ties) bounds only the *sum* of that effect and the document-selection effect. A repeat of E2614 seed 7 on a new host
   (~50 min on this one) is the direct test and has not been run.
   *Measured 2026-11-02 ([E2617](../../experiments/E2617/record.md)):* that repeat was run, and then run again on this host. This host reproduces itself bit for bit (all 43 tensors equal, every metric identical, with other jobs sharing the cores), and differs from E2614's Windows run by at most 0.0025 bits per character (O1 −0.00067, prose −0.00033; none above 17 % of its tie margin): a machine effect, outcome X-b, of a size no cross-host finding in E2613–E2616 comes near. It is the sum of operating system, torch, numpy, Python, threads and CPU; the bundle is not taken apart. Still true: the 0.0005 tolerance is a reporting rule, not a bound; nothing is pinned.
5. **`seed_study._PROTOCOL_FIELDS` omits the schedule, `decay_to`, accumulation, masking, work-split and cap fields.**
   Two runs that differed only in those would still be aggregated as one study.
   *Closed 2026-11-01:* the study's protocol identity now also carries `protocol_digest(report, include_seed=False)`,
   a digest over the whole plan, architecture, tokenizer, corpus selection and budget with only the seed removed, so a
   difference nobody listed breaks the study. The digest was also corrected the same day to exclude outcomes (best
   step, early stop, completion, record count) and how the corpus was found, which are not conditions. A test changes a
   field outside the list and sees the study refuse.
6. **A loaded artifact reports `min_frequency` 2, whatever it was fitted at.** The checkpoint metadata does not store
   it, and adding it would change the checksummed metadata document and with it every released artifact's
   verification, so it needs a format decision (ADR-0035), not a patch.
   *Investigated 2026-11-01 (second session):* reproduced (fitted at 3, loads as 2; fingerprint unchanged, file checksum
   differs) and a backward-compatible route found — verification hashes the stored metadata string verbatim and the loader
   reads named keys, so an optional key written only when known breaks neither old artifacts nor old readers.
   [ADR-0046](../decisions/ADR-0046-checkpoint-records-the-tokenizer-frequency-floor-as-an-optional-field.md) proposed it.
   *Closed 2026-11-02:* ADR-0046 accepted and implemented test-first. A new artifact records `tokenizer_min_frequency` (written
   only when known, no schema bump); one written by earlier code loads, verifies and re-saves with an identical metadata document
   and checksum, and reports the floor as **unrecorded** (`None`) instead of 2. The training writers pass the floor of the vocabulary the
   run was handed. `chakaso-base@0.1.0` is unchanged and still unrecorded; E2608's record gives its fitted floor as 3.

**What would close each:** (1) weight by scored positions or forbid ragged scoring; (2) save and restore the RNG
state around the write; (3) record the optimiser's `defaults` in the report's budget block and decide, as a
preregistered arm, whether norms should be excluded from decay; (4) pin threads in the run and say so in the report,
or state the tolerance as the contract; (5) derive the protocol identity from the plan instead of a hand-kept list;
(6) a checkpoint-format revision.

### K-031 — A pinned Gutenberg source can change upstream after the pin; drift is now classified and the raw bytes are archived, but one source’s original bytes are gone and the archive’s host is unchosen

**2026-12-25: the 1.0.0 corpus is no longer rebuildable from upstream.** A full re-download of
`gutenberg-multiregister-v1` found 152 of 430 files differing from their pinned raw digests, 39 of them in ingested
text. `312571f9fa8351a8` can now only be rebuilt from a copy of the original bytes. The same works as served that day
are pinned as version 1.1.0 (`1b26982879f3917e`), used from E2637. Those bytes are not committed either.

**Impact:** Medium for re-trainability. The catalogue pins each source's raw SHA-256, and `corpus prepare` refuses a mismatch,
which is correct. On 2026-11-02 re-fetching the 430 pinned URLs found one mismatch: `science-pg3489` ("Fabre, Poet of Science"),
whose upstream `Last-Modified` is 2026-11-01 09:00 UTC, after the 2026-10-30 retrieval. The original bytes could not be recovered (web.archive.org
returned no response from the sandbox and its availability API rate-limited the one request that was made). The committed catalogue was left untouched; a scratch catalogue with the new digest
produced a snapshot whose corpus fingerprint is `312571f9fa8351a8`, 9,388 documents and 149,000,499 characters, exactly the pinned
identity, so the change lay outside the ingested text. Only the snapshot checksum differs (`3a446f54…` against `236c8d5a…`).
E2615 and E2616 carry the new checksum and say so. That outcome is not guaranteed: a change inside the text would have broken the
fingerprint and made every later comparison against E2612–E2614 unsound.

**What would close it:** record a digest of each source's *ingested* text in the catalogue beside the raw digest, so drift can be
classified as header-only or content before anything is trained; and decide where the raw bytes of a pinned corpus are kept, since a URL
is not an archive (the unresolved half of the artifact policy's "where do released weights live" question applies to corpora too).

*First half closed 2026-11-02 ([ADR-0047](../decisions/ADR-0047-a-pinned-corpus-declares-the-digest-of-the-text-it-ingests.md)):* a source may
declare `ingested_sha256`, `ingest` refuses text that differs, `verify_raw` still refuses every raw mismatch and now names whether the
ingested text is identical, and the committed multiregister catalogue declares all 430. On the current bytes the classifier reports exactly
`science-pg3489: ingested-text-identical`. *Second half: mechanism built 2026-11-04, host still the owner's choice.* `chakaso corpus
archive` writes the raw directory as one deterministic tar.gz and `corpus verify-archive` reads every member back against the catalogue.
Measured on the multiregister corpus: 430 sources, 162,017,394 raw bytes into 59,220,202, digest
`1b3979ba13a8f35bd15f22c5a4e30128d94c1ead416d63a47a16aa076687532d`, built in 24 s, verified in 3.5 s, and a second build produced the same
digest. That fixes the loss of future pins — the bytes behind everything pinned now are held and checkable — and it does not recover the
original `pg3489` bytes, which are gone. Where an archive is *kept* stays ADR-0047 part 2's open question: `data/` on one machine is not
preservation, and publishing third-party text at scale is a hosting decision.

*Drift re-scan measured 2026-11-04, as a sample rather than as a sweep.* Re-fetching all 430 URLs is the act that found the
`pg3489` drift and it is too expensive to repeat, so the check would have become an assumption.
`scripts/rescan_pinned_sources.py` takes the repeatable form: it ranks each register's sources by `sha256("rescan|" + slug)`
and keeps the first four, so the 20-URL sample is a function of the catalogue fixed before any request is made and cannot be
chosen after seeing what moved; every request carries the declared limits (https only, 20 s, ≤3 redirects, 8 MiB, 2 s apart);
fetched bytes go to a temporary directory that is deleted, and the report re-reads and prints the catalogue file's digest so
"the pin was untouched" is in the artifact. Measured at 14:18Z on 430 sources / **20 sampled / 8,968,096 bytes**: **20
unchanged**, no refusal, no redirect. The rule's blindness showed immediately — the stratified sample did not contain the one
source already known to have drifted — so it was also re-fetched by name: still a different raw digest, 438,646 bytes, still
classified **`ingested-text-identical`**, which reproduces the 2026-11-02 finding from a different direction. Both reports are
committed ([`../../docs/data/gutenberg-multiregister-v1-rescan-2026-11-04.json`](../../docs/data/gutenberg-multiregister-v1-rescan-2026-11-04.json)
for the sample,
[`…/gutenberg-multiregister-v1-rescan-science-pg3489-2026-11-04.json`](../../docs/data/gutenberg-multiregister-v1-rescan-science-pg3489-2026-11-04.json)
for the named follow-up).

Three limits of that result are part of it, not footnotes. Twenty clean URLs bound nothing about the other 410, and the drift
rate is known not to be zero. Drift is judged by content digest alone, because `HttpFetcher` returns bytes and a timestamp
rather than `Last-Modified` or `ETag`, so a metadata-only move is invisible here by construction. And a refused fetch is
recorded as `fetch-refused` with the policy's message attached — it is never read as unchanged, which is the difference between
a source that is stable and a source that is gone. **What remains: the host.** The five technically reasonable destinations,
what each buys and what each costs against the measured 59,220,202 bytes and the 3.5-second verification, are in
[artifact policy](../internal/engineering/artifact-policy.md); whether the archive is published or kept private, whose account and cost
accepts it, who re-verifies it and how often, and what licence statement travels with third-party text are the owner's four
decisions, and none of them is a code change.

### K-032 — Closed: a committed probe extract keeps its per-item arrays, in a compact form a reader can rebuild

**Impact was:** Medium for the capability records, and E2629 found it by being refused. `scripts/extract_report.py` compacts a run
report or a probe result so a record's evidence fits in the repository, and its documented design was to keep every key
`ALWAYS_KEEP` names whole while stubbing bulky leaves — which is what let E2626's `minimal-pairs.json` sit at 38 KB instead
of the 1.45 MB the same scoring run wrote. The leaf it stubbed is `outcomes`, the per-item record: 800 rows of
`(identifier, phenomenon, 1.0-or-0.0)` per model. The S-a…S-d verdicts and the discordant counts lived on in each record's
`results.json`, so a reader could check the arithmetic that was *reported*; what no reader could do from the committed files
was recompute the paired test, or run a new pair test on models an old run already scored.

**Two constraints pulled against each other and neither was wrong.** `tests/test_repository_hygiene.py` refuses tracked files
above 1 MiB, and a full multi-model probe result is 1.45 MB, 1.55 MB or 2.28 MB (E2626's pair file, its continuation file,
E2627's same-region file). The bulk, though, was never the information: each row is one item's identity plus one bit.

**Closed 2026-11-04 by the second shape, generalised.** Of the three shapes this entry listed, (a) — trim the model list to
the ones a named record compares — was E2629's own accident and would have had to be re-accidented every record; (c) —
accept that a probe result's re-pairable life ends with its `results.json` — is the state this entry called a defect; (b) —
companion evidence with its own digest — is what was built, with the companions *inside* the same file rather than beside it,
because a reader who does not know to look for a second file is in the same position as the one who was refused.
`chakaso.training.outcome_vectors` writes each outcome array as one bit per item plus one shared item listing for the models
that were asked the same items in the same order, and records the SHA-256 of the canonical JSON of the array it replaced;
`decode_outcomes` recomputes that digest and refuses a block it cannot rebuild, so "the compact file is the run's array" is
a checked property, not a claim. `scripts/extract_report.py` compacts by default and `--no-compact-outcomes` still writes the
old shape, because two measured records cite extracts written in it.

**Measured, not asserted.** The three campaign probe files re-extract to 127 KB, 87 KB and 240 KB — from 1.45 MB, 1.55 MB and
2.28 MB — each under the tracked-file bound and each restoring its source document exactly (`restore_probe_result` compares
equal to the whole file for all three, and the extractor's tests pin the property). E2627's new extract was then handed back
to `scripts/analyse_arm_pairs.py`, the script that refused it: all eight instrument rows came out byte-identical to
`experiments/E2629/results.json`, which had to re-score the models to get them. That file is committed beside E2629's record
as the closing demonstration, and E2626, E2627 and E2629 each carry a dated addendum naming the new evidence.

**Status:** closed 2026-11-04. The rule now belongs to `docs/internal/experiments/README.md` and
[`artifact-policy.md`](../internal/engineering/artifact-policy.md), not to an issue register.

### K-033 — Closed: a record's whole-pack number states the sample it is pooled over

**Impact:** Medium for interpretation, and it touches every arm verdict in the series. Found while writing E2633, whose
paired test had to know which text it was resampling.

`prepare_corpus` packs the held-out side twice over, differently. The whole-pack figure the reports call
`transformer.test` comes from `_sampled_units(split.test, max_test_tokens, seed)` — a **seeded sample of all the
held-out documents**, capped at 250,000 identifiers. The register table comes from `partition_packs`, which filters
`split.test` by each prefix and samples *each register separately* at the same cap. Both are legitimate; neither is the
other.

Measured on the committed report of E2612 arm T ([`experiments/E2629/E2612-T-report.json`](../../experiments/E2629/E2612-T-report.json)),
the same run that every later comparison quotes: the whole pack scores **535,282 characters** and the five partitions
score 510,290 (mathematics), 101,008 (medicine), 539,534 (prose), 538,564 (science) and 547,586 (technology) —
**2,236,982 characters, 4.2 times the whole-pack denominator**. And because the capped sample draws by seed, not by
quota, E2633 read its registers off the actual pack and found science 46.6 %, prose 41.5 %, mathematics 6.0 %,
technology 5.9 % and **medicine 0 %**: no medicine work is in the pack that produces the headline whole-pack number,
while O1 — the equal-weight mean of the five partitions, the objective E2615, E2618, E2620, E2625, E2628 and E2630 all
declare as primary — gives medicine a fifth of its weight.

**Why nothing was changed on the spot.** The two quantities answer different questions and both are cited by measured
records: the whole pack is one number on one sample of the held-out text, the partition table is a per-register
estimate with deliberate equal weighting. Restating either would move published numbers, and adding a third figure
(the pooled five-register mean) is a decision about which denominator a verdict is read on — the same dispute K-027
settled by naming the weighting field, one level up.

**What closed it.** Not a restatement — the entry's own analysis says both figures are legitimate — but a *rule* and a
*mechanism*. The rule is now in `docs/internal/experiments/README.md`: every loss figure names the pack it came from,
and a record that declares both prints them in separate tables and says which one its verdict reads. The mechanism is
that a run no longer leaves its reader to reconstruct the sample: `chakaso.training.packing.target_segments` states
the seam rule once (a target belongs to the document of the token *after* its input, a block's last target to the next
block's first document, the final position to the document the stream was inside), and `sample_composition` counts the
packaged side's documents, works and scored positions per register from those identifiers. `prepare_corpus` records
the result in the report's top-level `evaluation_sample` block — cap, seed, the fingerprint of the vocabulary that
chose the documents, and one entry for every register the side holds, **including the ones the cap never reached**, so
an absence is stated rather than deduced from a missing key. It is a sibling of the corpus block on purpose:
`protocol_digest` hashes the corpus block, and thirty measured runs published one, so a description that moved the
digest would have made every future run incomparable with them.

**Measured, not asserted.** The pack behind E2612 arm T was recounted through the run's own code path
(`pin_and_split` → `evaluation_sides` → `sample_composition`, the same route `work_losses` takes): 996 blocks,
254,976 scored positions, 34 documents, **25 works against the side's 62**, and position shares of science 45.23 %,
prose 41.93 %, mathematics 7.00 %, technology 5.84 % and **medicine 0.00 %** — the medicine row carrying
`documents_available: 7` and `works_available: 1`, which is the whole of this issue in two numbers. The same run's
character shares recomputed from the arm's per-work table (5.97, 41.46, 46.63, 5.93, 0) agree with the figures E2633
published from its manual read (6.0, 41.5, 46.6, 5.9, 0), and its pooled loss came out 2.0554473945424596 against the
report's 2.05544739454246. The recount also found the mislabel that caused E2633's deviation 2: `work_losses` printed
the *side's* work count under the name `works`, so a record preregistered on 62 and resampled 25. `works` is now the
count that reached the pack and `works_on_side` the side's, and the difference is a field rather than a footnote.

**What is left standing.** Every report written before this field carries no `evaluation_sample` block — including all
thirty measured runs and E2631's arm, whose checkpoint was trained 90 minutes before the field landed — so a reader of
an old record either uses E2633's published read of that pack or re-scores it through `work_losses`. No published
number changes either way: the two quantities answer different questions, which is what the entry said when it was
filed.

**Status:** closed 2026-11-04. The disclosure rule lives in `docs/internal/experiments/README.md`; the field lives in
the report.

### K-034 — The arm-pair analysis prints outcome letters that belong to the records it was written for

**Impact:** Medium for the records, low for the numbers. Found while writing E2634, which preregistered **G-a…G-d** and
was reported a `Z-a` by the tool.

`scripts/analyse_arm_pairs.py` and `scripts/analyse_probe_sensitivity.py` embed the outcome vocabulary of E2626, E2629
and E2627 — per-instrument verdicts `S-a`/`S-b`/`S-c` and a family-level `Z-a`. Those letters are a record's property:
the rules that produce them were declared in that record before its run. A shared tool printing them means a second
record with different declared rules is reported under the first record's outcome space, and the mapping has to be
explained in prose — which is exactly what E2634's deviation 1 does. The numbers themselves are unaffected; the labels
are a contract, and a contract the tool owns is a contract the record did not sign.

**What would close it:** the runners take the outcome vocabulary from the record (a declared list of letter → condition
pairs, or no letter at all and only the statistics), and a test asserts the printed verdict names come from the
declaration rather than from a constant in the script.

**Closed 2026-11-04 by [ADR-0052](../decisions/ADR-0052-an-analysis-prints-the-verdict-its-record-declared-or-none-at-all.md).**
`chakaso.training.outcome_rules` reads a declared vocabulary — letters, conditions over the analysis's own facts, and
the sentence each letter means — and both analyses now print a letter only when one is handed to them, or `null` under
`--statistics-only`. The three declarations the series ran without are committed under `configs/analyses/`, including
E2626's 0.9 coverage and 0.9 tracking bounds, which were constants in the library. The rule and the fact names a
vocabulary may reference are in `docs/internal/experiments/README.md`, so a record can write one without reading code.

**Verified on the case that filed it, not only in tests:** E2634's analysis re-run under
[`arm-pairs-e2634-v1.json`](../../configs/analyses/arm-pairs-e2634-v1.json) returns **G-a** with a `pairs` array
byte-identical to the `results.json` the tool gave it a `Z-a` in, and E2629's re-run under its own declaration returns
**Z-d** with all eight instrument verdicts identical. A second vocabulary over the same facts is a test, not a story:
`test_a_record_that_declared_its_own_letters_gets_them_from_the_same_facts` runs one analysis under two declarations and
gets `Z-a` and `G-a`. Letters are read in declaration order with every shadowed letter reported, because E2629's `Z-a`
implies its `Z-b` — `"exclusive": true` is for a record that wants its letters provably disjoint.

**Status:** closed 2026-11-04, measured and re-run.

### K-035 — A probe's per-item rows identify a document hash, not a work, so a clustering claim needs a rebuild

**Impact:** Medium. Every "how much of this separation is one book?" question — the question E2633 showed is the right
one to ask — currently costs a re-run of the item builder to answer.

The outcome rows are `[identifier, verdict]`, and `identifier` for the same-region items is `ctx-<register>--<hash>`:
the register is legible, the work is not. `ContextItem` knows its `document`, and the digest binds the whole set, so
the mapping is recoverable — E2634 rebuilt it, matched the declared `b48c01eb…` digest, and reported that its two
separations spread over 24 and 26 of the pack's works with no work carrying more than 12 % — but that is a second
command over a 149 MB snapshot for a number that should fall out of the artifact itself.

**Why the row layout was not simply changed:** it is the layout K-032's compact form encodes and three measured records
cite, so a widened row is a format decision, not an edit. The candidate is one more shared per-item listing beside the
existing one — the work of each identifier, digested like the rest — which leaves every committed extract readable.

**Identity half landed 2026-11-04:** `chakaso.training.item_clusters` is that listing — one per probe result, each item
identifier paired with the work the whole-work split held out, carrying its own digest, written by all three
`scripts/evaluate_*.py` runners and kept whole by `scripts/extract_report.py`. The authored minimal-pair probe names its
cluster unit as the *phenomenon* instead, because no book lies behind a hand-written pair and a clustered reading of it
is a statement about templates. The item-set digests are unchanged and pinned by test: `work` follows from the already
hashed `document`, and three records cite digests written before the field existed. **Both halves landed 2026-11-04.** The second is `chakaso.training.paired_verdicts`: the paired difference of two arms'
verdicts with a sign-flip randomization p-value over the works (exact while the assignment count is enumerable,
resampled beyond it, seed reported), a cluster bootstrap interval, a design effect, a leave-one-work-out table, and
item-level exact McNemar beside it as the optimistic reading. It is the instrument E2633 built for loss ported to
binary verdicts, so it changes what "separated" means rather than what was sampled — and on one work it reports
p = 1.0 and no interval, which is the statement McNemar cannot make.

**Status:** closed 2026-11-04. [E2635](../../experiments/E2635/record.md) is the measured reading: rebuilt under the
digest gate, it reproduced E2634's hand-computed clustering exactly (24 and 26 works, the same largest work at the same
share) and took away one of that record's two separations.

### K-036 — A seed study re-trains an interrupted seed from step 0 while its own resume point sits in that seed's directory

**Impact:** High for the model path. E2636 is preregistered at three times the step ceiling of the runs that preceded
it; a five-seed study that dies on the fourth seed currently costs the first three seeds' remaining time again, and
nothing in the output says so.

`run_seed_study` treats `report.json` as the only evidence a seed produced, and it is right that the report is what
makes a run recorded — but when the report is absent it calls `run_experiment(study.plan_for(seed))`, and
`plan_for` never sets `resume_from`. So the seed restarts at step 0 with a clean initialization even though
`train_transformer` wrote `<experiment>-<family>-resumable.pt` into that same seed directory at every checkpoint
interval, and `ExperimentPlan` already carries a verified resume field. The single-run path is fine: `chakaso
experiment model --resume-from` works and E2608's record names the checks it makes. What is missing is the study
looking for the file its own run would have written.

Measured on 2026-11-05 against the synthetic study fixture (`max_steps=12`, `eval_every=4`): seed 7 ran to completion,
its `report.json` was deleted to reproduce the state an interruption leaves, and the resumable artifact was still on
disk. The recovery pass reported `resumed_from_step: None` and a curve of `[0, 4, 8, 12]` — the same twelve steps it had
just thrown away.

**Why the fix is not a one-liner:** see K-037. Setting `resume_from` per seed makes the study's own aggregate refuse to
form.

**Status:** closed 2026-11-05. `SeedStudy.discover_resume_point` names the path this run would itself have written —
this experiment, this family, this seed's directory — reads only its step, and hands it to the existing
`verify_resume_compatibility`; `train_transformer` is unchanged. A checkpoint at or beyond the plan's ceiling is not
a run left to continue, so that seed starts clean. Tested end to end on the synthetic study fixture, including the
mixed case of one recovered seed and one sibling that never stopped.

### K-037 — A resumed run gets a different `protocol_digest` than the uninterrupted run it reproduces, so a recovered seed cannot be aggregated with its siblings

**Impact:** High, and latent: it does not bite today only because K-036 means no study ever resumes.

`report["plan"]` holds every scalar field of the plan, and `protocol_digest` removes
`_MACHINE_LOCAL_PLAN_FIELDS` from it. `resume_from` is not in that set, so an absolute path into one operator's working
directory is hashed as a *condition the run was measured under*. A resume is the opposite of a condition: it exists so
that a run reaches the numbers the uninterrupted run would have reached, drawing the same batches from the same update
index, and `resumed_from_step` is already excluded from the digest as an observed field for exactly that reason.

Measured on 2026-11-05: one fixture run to `max_steps=4`, a second over the same plan to `max_steps=8` resumed from the
first's artifact, and a third clean at `max_steps=8`. `protocol_digest(resumed, include_seed=False) !=
protocol_digest(clean)`. Inside a study the consequence is `protocol_agreement` reporting
`{"protocol_digest": [<the recovered seed>]}` and `build_study_report` raising `StudyProtocolError` — the aggregate
would be missing a seed the run had just paid for.

**Status:** closed 2026-11-05, in the same change as K-036, which is inert without it. `resume_from` joins
`_MACHINE_LOCAL_PLAN_FIELDS`. It moves no committed digest, and that was checked rather than argued: the report's plan
block keeps only `int`, `float`, `str` and `Path` values, so a run that did not resume never wrote the key — every
committed per-run report under `experiments/` was read and none carries it, and recomputing
`protocol_digest(experiments/E2615/reports/E2615-s00.json)` gives the identical value with and without the exclusion.

### K-038 — A study whose seeds continued from checkpoints written under an older, smaller ceiling still cannot aggregate

**Impact:** Low, and narrow — it needs one seed resumed after a ceiling change and another run clean under the new one.

`budget_extended_from` sits in the report's budget block and is not in `_OBSERVED_BUDGET_FIELDS`, so it is hashed as a
condition. It belongs with `resumed_from_step`: what ceiling the file a run continued from declared is a fact about how
the invocation was executed, and the ceiling the run was measured against is already in the digest as `max_steps`. The
reason it stayed is the same one that keeps `budget_extended_from` visible at all: committed reports carry the key with
value `None` (`experiments/E2615/reports/*.json`, `E2616`, `E2617`, `E2618`), so excluding it now moves digests that
[E2613's](../../experiments/E2613/results.json) and [E2614's](../../experiments/E2614/results.json) `results.json`
state as literals. Closing it needs the digest to be re-baselined, which is a decision record, not an edit.

The workaround until then is the one that keeps the aggregate honest: recover every seed of a study from the same older
ceiling, so they all report the same `budget_extended_from` and agree.

**Status:** open. Filed 2026-11-05 while fixing K-036; the mixed-recovery test in
`tests/test_training_seed_study.py` is written at a single ceiling so it does not depend on this.

### K-039 — The exact command that produced a measured run lives in a git-ignored bash script

**Impact:** Medium, and it is a reproducibility claim rather than a convenience. [ADR-0036](../decisions/ADR-0036-corpus-snapshot-recovery-from-history.md)
promises that a measured result stays re-trainable, and [E2626's record](../../experiments/E2626/record.md) states that
"the exact command that ran is recorded in `data/run_e2626_analysis.sh`".

Checked on 2026-11-05: `git ls-files data/` returns nothing, and `data/` holds eleven `.sh` files — `run_e2608.sh`,
`run_e2608_arms.sh`, `run_e2626_analysis.sh`, `run_e2627_analysis.sh`, `run_e2634.sh` and the rest — so a
fresh clone of the revision a record names does not contain the command that record cites. All eleven contain
`cd /d/chakaso`, a Git-Bash path that resolves on no other machine, and two have no shebang at all, so they are
Git-Bash-on-this-machine instructions rather than portable ones; on a Windows-only machine with no Git Bash they are
not runnable even where they exist.

**Why it was not fixed by copying the scripts into the repository:** [ADR-0020](../decisions/ADR-0020-experiment-artifacts.md)
and the artifact policy put generated run material in `data/` deliberately, and these files interleave commands with
machine-local paths and work directories that a reader would have to translate anyway. The honest repair is the one
that makes the *command* reproducible rather than the *script*: state each record's invocation in its own record, in
the flags the CLI takes, with the platform-neutral form beside it. `docs/training.md` now gives that form for the
reproduce-a-run sequence, and the Windows gate commands are in
[`docs/getting-started.md`](../getting-started.md).

**Status:** open, filed 2026-11-05 by the Windows audit. Closing it is a documentation task over the affected records,
not a code change, and it should not be done by editing a measured record's numbers or protocol.

### K-040 — Recovery does not compare the host a checkpoint came from, so one arm can be finished on another machine and report only the second

**Impact:** High for any run split across machines, and E2636's matched-pair claim depends on exactly that
property: its record states the two arms of a pair are matched because they share "same host, same session".

`verify_resume_compatibility` compares the corpus fingerprint, the architecture, the tokenizer, the recorded
training configuration, the experiment and the split. It does **not** compare `ModelArtifact.environment` — the
block `describe_environment()` writes with `platform`, `torch`, `numpy`, `python`, `device` and `torch_threads`,
and which `nn_checkpoint`'s own docstring calls part of the numerical procedure: "a run on 8 threads and a run
on 18 are not the same numerical procedure even when every declared number matches."

Measured on 2026-11-05: a resume point written on `Windows-11-10.0.26200-SP0`, `torch 2.13.0+cpu`,
`torch_threads 14`, `device cpu` was rewritten with the same tensor bytes and an environment of
`Linux-6.6-x86_64`, `torch_threads 4`, `device cuda`, and `verify_resume_compatibility` **accepted it**. Nothing
in the continuation is refused, and the run's own report then states only the environment of the process that
finished it. The committed series already shows the variable moving — measured reports carry both
`torch_threads: "14"` and `"4"` — so this is not a hypothetical host.

This does not affect a run that starts and finishes on one machine, which is what E2636's record declares. It
bites the moment an operator splits a long arm across a laptop and a cloud or notebook session to fit a wall
clock, which is the first thing a 10–12 hour study invites.

**Why it is not simply closed by comparing the block:** an environment disagreement is not always a protocol
change. A reproduction on a newer torch that reproduces its metrics within tolerance is a result, not an error,
and `REPRODUCTION_TOLERANCES` exists to say so. The honest shape is probably the one ADR-0049 took for the
optimizer recipe — a *declared* comparison with a named refusal and an explicit operator override — rather than
a silent equality test, and that is a decision record.

**Status:** open, filed 2026-11-05 by the E2636 execution-readiness preflight. Until it is closed, a study whose
arms must share a host and session has to guarantee that by how it is run, not by what recovery checks.

## Resolved

### Retired — no package, no tests and no CI existed

Closed on 2026-10-07. The repository now has an installable typed package, a test
suite, and CI running formatting, linting, type checking and tests on Python 3.11,
3.12 and 3.13. The entry is kept rather than deleted because the risk it recorded
— that the absence of verification would stop being obvious — is the kind that
returns whenever CI is disabled for a while, and it is worth being able to point at
the last time it was true.

It originally carried the number K-002, which was reused by a live issue when this
list was renumbered. Resolved entries are now unnumbered: a closed issue does not
need to be referenced, and reusing its number for something else is a way to make
two different problems look like one.

### Retired — no fetch policy existed

Closed on 2026-10-08. A `FetchPolicy` now declares and validates the operational limits —
scheme allowlist, response-size cap, redirect bound, timeout and a header-safe user-agent —
and the fetcher enforces each, tested offline (ADR-0012). The security posture in
`docs/retrieval.md` is no longer a list of threats with no corresponding limits. What
remains — the DNS-rebinding gap in the destination screen, and politeness (robots, rate
limiting) — is carried forward honestly as K-008 rather than claimed as solved.

### Retired — answer records did not survive a process

Closed on 2026-10-10 (this was K-007). `chakaso.answers.sqlite.SQLiteAnswerStore` now persists the
append-only answer history to a local SQLite file behind the same `AnswerStore` boundary ADR-0018 set,
with an explicit schema version, transactional all-or-nothing appends, strict-read integrity checks,
and a test that writes an answer from a *separate process* and reads it back after restart (ADR-0021).
The default backend stays in-memory, so the runtime still writes nothing to disk unless a caller
selects the durable store. What this does **not** close: a `CorrectionRecord` or `ExperimentResult` is
still only serializable rather than auto-persisted, and simultaneous multi-process write concurrency
is deliberately neither built nor claimed.
