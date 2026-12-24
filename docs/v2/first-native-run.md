# The first native training run

This page records the first end-to-end run of the native trainer: corpus, held-out split, tokenizer fit,
training, evaluation, checkpoint, reload and generation. It shows that the pipeline works and what it produces.

It is a smoke run, not an experiment. No record was written before it ran, its corpus was the working tree
rather than a pinned snapshot, and it used one seed. By v1's rules (AGENTS.md, ADR-0036, ADR-0042) its numbers
are not measured results and may not be compared with the experiment records E2601 to E2636.

## Setup

| | |
| --- | --- |
| Date and host | 2026-12-25, Linux VM with 4 vCPUs of an Intel Xeon (AVX-512), 4 threads |
| Corpus | every tracked `*.md` file of this repository at `d1136d6`, the v1 import: 148 documents, 2,937,875 bytes |
| Split | whole documents chosen by a digest of their names, 10% held out, seed 7 |
| Tokenizer | fitted on the training documents: 4,096 identifiers, space-prefixed rule, minimum frequency 2, fingerprint `c6675b1e6c424e85` |
| Packing | 3,007 training and 276 validation blocks of 256 tokens (772,924 training tokens), document-boundary masking on |
| Model | the `reference-gqa` preset: E2608's configuration with 2 key/value heads, 3,020,544 parameters |
| Optimizer | AdamW (0.9, 0.999, 1e-8), peak learning rate 6e-4, weight decay 0.01, 100 warmup steps, cosine decay to 0.1 of the peak, clipping at 1.0 |
| Budget | batch 32, 1,000 steps, about 10.6 passes over the training blocks |

```bash
chakaso-rs train --corpus data/corpus-repo-text --exts md --vocab-size 4096 --preset reference-gqa \
  --batch-size 32 --steps 1000 --lr 6e-4 --warmup 100 --eval-every 100 --document-masking --seed 7 \
  --log-every 20 --out data/runs/repo-text-gqa
```

The run's log, configuration and report are committed in [data/](data/) as
`first-native-run-train-log.jsonl`, `first-native-run-train-config.json` and `first-native-run-report.json`.
The weights stay in `data/` on the machine that trained them.

## Training

![Training and held-out loss](../assets/charts/training-curve.svg)

1,000 steps took 1,074 seconds, an average of 7,627 training tokens per second with evaluation included.
Held-out loss over all 70,656 validation positions:

| Step | Nats per token | Bits per token | Bits per character |
| ---: | ---: | ---: | ---: |
| 0 | 8.3429 | 12.0362 | 3.5105 |
| 100 | 5.2905 | 7.6326 | 2.2261 |
| 200 | 4.4479 | 6.4170 | 1.8716 |
| 300 | 4.0864 | 5.8954 | 1.7194 |
| 400 | 3.8680 | 5.5803 | 1.6275 |
| 500 | 3.7280 | 5.3783 | 1.5686 |
| 600 | 3.6366 | 5.2465 | 1.5302 |
| 700 | 3.5791 | 5.1636 | 1.5060 |
| 800 | 3.5461 | 5.1160 | 1.4921 |
| 900 | 3.5295 | 5.0919 | 1.4851 |
| 1,000 | 3.5204 | 5.0789 | 1.4813 |

At step 0 the loss is close to ln 4096 = 8.318, as a random model should be. Held-out loss was still falling at
step 1,000, so the budget, not the model, ended the run. The last training loss was 3.138 against 3.520 held out.
After ten passes the model fits its training documents better than unseen ones.

This repository's prose repeats itself a lot (the changelog and state documents reuse phrases), so a held-out
document here is easier to predict than text from another source would be.

## Generation from the trained model

![Generation from the trained model, recorded in real time](../assets/media/generate.gif)

Greedy continuations of 60 tokens, exactly as `chakaso-rs generate --model data/runs/repo-text-gqa/best
--prompt "..." --max-new-tokens 60` prints them:

```text
The model is a model-path experiment, not a model.

## What this is now

* **P1 — the measured result.** The decoder arm is the **1,413,760** bits per character on the
   character model, and the decoder arm is
```

```text
A checkpoint must be re-run from the run.

### 2026-10-21 — the same day (`434debe82f949347.json`)

**Added**

- `chakaso.training.subword_experiment.py`: a `chakaso.training.subword_experiment.py` is a `chakaso
```

```text
## Decision

The first record is a decision record: the decision rule is a decision record, not a decision:

- **A run that is a decision record.** The record's own rule is the decision rule, not a decision.
- **A run that is not a
```

Sampled, with temperature 0.8, top-k 50, seed 1 and the int8 cache:

```text
The tokenizer is uninterface and not yet.** Re-tricted 2026-11-01: the last
  is the one the one is the one the corpus's own record is why its own report records it —
  [`chakaso-release-gate.md`](docs/internal/engineering/model-feasibility.md).

## Rejected
```

The model has picked up the repository's surface: Markdown headings, bold lead-ins, dates, fingerprints, file
names and the project's vocabulary. It repeats itself and says nothing true, which matches v1's finding for every
trained model (K-001). It does not produce usable text.

With the same weights and greedy decoding, the int8 cache and the float32 cache produced identical 60-token
continuations for two of the three prompts. For "A checkpoint must" they diverged after about ten tokens, at a
point where two candidates were close enough for int8 rounding to change the top choice. At these short contexts
the cache is a small share of the bytes read per token, so the int8 cache did not decode faster: 511 to 576
tok/s against 520 to 637 for float32. It reserved 144 KiB against 512 KiB.

## What an experiment would need

A record written before the run, a pinned and snapshot-verified corpus (v1's `chakaso corpus restore`), several
seeds, and a matched multi-head arm, so that the loss cost of grouped-query attention is measured rather than
assumed ([ADR-0056](../decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md)).
