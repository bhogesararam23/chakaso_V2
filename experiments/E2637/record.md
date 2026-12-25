# E2637: does grouped-query attention with 2 key/value heads cost held-out loss?

**Status:** preregistered, **not run**. Written and pushed on 2026-12-25 before any of its six runs started. No
number in this file is a result of this experiment. Milestone R2 of [`docs/v2/ROADMAP.md`](../../docs/v2/ROADMAP.md).

## Question

At the reference configuration, does sharing one key/value head among four query heads (2 key/value heads in place
of 8) raise held-out bits per character by more than the materiality band?

It matters because the key/value cache is the memory that grows with context and batch size, and 2 heads make it
4 times smaller. [ADR-0056](../../docs/decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md)
built it and left its quality cost unmeasured.

## Arms

| | Control | Treatment |
| --- | --- | --- |
| key/value heads | 8 | 2 |
| parameters | 3,413,760 | 3,020,544 |
| cached values per token | 2,048 | 512 |

The arms are **not** parameter-matched: grouped-query attention removes 393,216 parameters, and that is part of the
treatment. A difference cannot be split into "fewer heads" and "fewer parameters".

## Held fixed

The plan in [`E2637-grouped-query.toml`](../../configs/experiments/E2637-grouped-query.toml), whose `[plan]` table is
E2636's 2,400-update arm with one field changed: corpus `gutenberg-multiregister-v1` **1.1.0** (`1b26982879f3917e`), whole-work split
at seed 7, vocabulary `4a47f0281c81a9e5`, 14,033,424 training tokens, AdamW 6e-4 with weight decay 0.01 on every
parameter, gradient clip 1.0, warmup 200, cosine to 0.1, batch 32, 2,400 updates, validation every 400, no early
stop, no document masking. The scored model is the one with the lowest validation loss.

Seeds 7, 13 and 17, run in the order in [`run_e2637.sh`](../../scripts/run_e2637.sh).

## What differs from earlier records

The trainer is the native one (`chakaso-rs`), not v1's PyTorch loop. Its initial weights and batch order for a
given seed are its own, so **no figure here is comparable with a v1 record's**. The comparison is only between the
two arms. Within a seed the arms share the batch order; their initial weights differ because their shapes do.

v1's own code chooses the documents ([`export_experiment_data.py`](../../scripts/export_experiment_data.py)), and the
native evaluator reproduces v1's metric ([`evaluator_parity.py`](../../scripts/evaluator_parity.py); on this test pack
with a 60-step trial checkpoint the two agree, see [`evaluator-parity.json`](evaluator-parity.json)).

## Data

The corpus E2612 to E2636 used (version 1.0.0, `312571f9fa8351a8`) can no longer be rebuilt from upstream: on
2026-12-25, 152 of its 430 files no longer matched their pinned digests and 39 of them ingest to different text
([K-031](../../docs/agent/KNOWN_ISSUES.md)). This record pins the same 430 works as served that day, in
[`gutenberg-multiregister-v1.1.toml`](../../configs/corpora/gutenberg-multiregister-v1.1.toml): 9,389 documents,
149,001,850 characters. One more reason its figures are not comparable with earlier records'.

The exporter's files:

| File | Documents | Characters | SHA-256 (first 16) |
| --- | ---: | ---: | --- |
| `train` | 6,512 | 103,722,461 | `98b6d8ee34013ee2` |
| `validation` | 34 | 542,084 | `de20c0e5fdcf7b60` |
| `test` | 34 | 537,732 | `11351fb177e52291` |
| `test-prose` | 34 | 541,832 | `2bb248c2c2e4a72d` |
| `test-science` | 35 | 541,171 | `d40bb45936df46cb` |
| `test-technology` | 36 | 549,865 | `385f051d7b6d8de5` |
| `test-medicine` | 7 | 101,923 | `a302140420ca3ba9` |
| `test-mathematics` | 34 | 512,603 | `ed6eb837b2a2770c` |

## Metric and decision rule

O1 is the equal-weight mean of the five register partitions' held-out bits per character. For each seed,
Δ = O1(2 heads) − O1(8 heads), so a positive Δ means the smaller cache costs loss. The band is 0.005, derived from
E2630's seed spread under v1's trainer and **assumed**, not re-measured, for the native one.

| Verdict | Condition | Decision |
| --- | --- | --- |
| G-a: no material cost | mean Δ ≤ 0.005 and every Δ ≤ 0.005 | 2 key/value heads become the default for new v2 model configurations, by ADR |
| G-b: material cost | mean Δ > 0.005 and every Δ > 0 | 8 stays; the cost is recorded |
| G-c: unresolved | anything else | 8 stays; more seeds or a longer run would be a new record |

[`read_e2637.py`](../../scripts/read_e2637.py) applies this rule. The `reference` preset keeps 8 heads under every
verdict, because it is what parity with v1 is measured on. The whole-pack figure and the per-register differences
are reported and decide nothing.

## Known limits, declared in advance

* Three seeds. A difference near the band will not be resolved.
* Context 256. Nothing here says what grouped-query attention costs at longer contexts.
* 2,400 updates, with validation still falling at that point in every earlier run of this configuration, so these
  are not converged models.
* One host (4 logical CPUs). About 40 minutes per run, about 4 hours in all, estimated from a 60-step trial of the
  native trainer at 8,737 tokens per second.

## Deviations

* **2026-12-25, about 16:15 UTC, seed 7 with 8 heads.** The host was suspended at step 500 and the run stopped.
  Checking the resume path showed that a resumed run forgot its earlier validation results, so it could overwrite
  the best model with a worse one. The trainer was fixed (with a test, `tests/resume.rs`) before the restart. The
  change touches which checkpoint is called best, not how anything is trained. The run resumed from its step-400
  checkpoint. No other run had started.

* **About 19:05 UTC, seed 13 with 8 heads.** The runner reached a two-hour limit of the environment it was started
  from, after this run's 2,400 updates and during its test evaluations. The runner was changed to keep a finished
  training report, and restarted; only the evaluations were repeated.

* **About 19:44 UTC, seed 17 with 8 heads.** The host restarted at step 500. The run resumed from its step-400
  checkpoint.

## Reproduction

```bash
cargo build --release -p chakaso-cli
python scripts/export_experiment_data.py --protocol configs/experiments/E2637-grouped-query.toml \
  --corpus-snapshot data/corpora/gutenberg-multiregister-v1/snapshot-1.1.0.json \
  --out data/experiments/E2637/data
bash scripts/run_e2637.sh
python scripts/read_e2637.py
```

The corpus is rebuilt from [`gutenberg-multiregister-v1.1.toml`](../../configs/corpora/gutenberg-multiregister-v1.1.toml)
with `chakaso corpus prepare`, for as long as upstream still serves these bytes.
