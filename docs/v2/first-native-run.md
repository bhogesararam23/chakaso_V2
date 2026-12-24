# The first native training run (a smoke run, not an experiment record)

**What this is:** the v2 native trainer run end to end once: corpus, held-out split, tokenizer fit, training,
validation, checkpoint, reload, generation. It shows the pipeline works and what it produces.

**What it is not:** an experiment. No record was written before it ran, its corpus is the working tree rather
than a pinned snapshot, and it ran on one seed. By v1's rules (AGENTS.md, ADR-0036, ADR-0042) it is therefore
**not a measured result**, and none of its numbers may be compared with E2605–E2636 or cited as model quality.
Its artifacts are in `data/` (git-ignored) on the machine that ran it.

## Setup

| | |
| --- | --- |
| Date / host | 2026-12-25; Linux VM, 4 vCPU Xeon (AVX-512), 4 threads |
| Binary | `chakaso-rs` at this commit, `-O3 -march=native` |
| Corpus | every tracked `*.md` file of this repository at `d1136d6` (the v1 import): 148 documents, 2,937,875 bytes |
| Split | whole documents by name digest, 10% held out (seed 7) |
| Tokenizer | fitted on the training split by the native trainer: 4,096 identifiers, space-prefixed rule, min frequency 2, fingerprint `c6675b1e6c424e85` |
| Packing | 3,007 training and 276 validation examples of 256 tokens (772,924 training tokens); document-boundary masking on |
| Model | `reference-gqa`: the E2608 reference with **2 key/value heads**, 3,020,544 parameters |
| Optimization | AdamW (0.9, 0.999, 1e-8), lr 6e-4, weight decay 0.01, warmup 100, cosine to 0.1x, clip 1.0, batch 32, 1,000 steps (~10.6 epochs) |

```bash
chakaso-rs train --corpus data/corpus-repo-text --exts md --vocab-size 4096 --preset reference-gqa \
  --batch-size 32 --steps 1000 --lr 6e-4 --warmup 100 --eval-every 100 --document-masking --seed 7 \
  --log-every 20 --out data/runs/repo-text-gqa
```

## What it did

1,000 steps in 1,074 s (**7,627 training tokens/s**, evaluation included). Held-out validation, all 70,656
positions:

| step | nats/token | bits/token | bits/character |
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
| 1000 | 3.5204 | 5.0789 | 1.4813 |

Step 0 is ln(4096) = 8.318 nats plus initialization noise, as expected. Validation was still falling at the
ceiling, so 1,000 steps is a floor, not a minimum. The final training loss was 3.138 nats against 3.520
held out: the model fits the training split better than it generalizes, unsurprising at 10 epochs.

The repository's prose is unusually self-similar (changelog and state documents repeat phrases), so a
held-out document is easier than held-out text from another source.

## Reloaded and generated

`chakaso-rs generate --model data/runs/repo-text-gqa/best ...` (60 new tokens each):

> **The model** is a model-path experiment, not a model.
>
> \#\# What this is now
>
> \* \*\*P1 — the measured result.\*\* The decoder arm is the \*\*1,413,760\*\* bits per character on the character model, and the decoder arm is

> **A checkpoint must** be re-run from the run.
>
> \#\#\# 2026-10-21 — the same day (`434debe82f949347.json`) …

> **## Decision**
>
> The first record is a decision record: the decision rule is a decision record, not a decision: …

Sampled (temperature 0.8, top-k 50, seed 1, int8 cache):

> **The tokenizer** is uninterface and not yet.\*\* Re-tricted 2026-11-01: the last is the one the one is the one
> the corpus's own record is why its own report records it — …

The model has learned the repository's register: Markdown structure, bold lead-ins, dates, fingerprints, file
names, the project's vocabulary. It repeats itself and says nothing true. This matches v1's finding for every
trained model (K-001): **no usable text**.

**int8 cache against float32 cache**, greedy, same weights: two of three prompts produced identical 60-token
continuations. The third ("A checkpoint must") diverged after about ten tokens, where two candidates were close
enough that int8 rounding flipped the argmax. Decode speed with the int8 cache was 511–576 tok/s against 520–637
float32 for these short contexts, where the cache is a small share of the bytes read. The int8 cache reserved 144
KiB against 512 KiB.

## What a real experiment would add

A record written before the run; a pinned, snapshot-verified corpus (v1's `chakaso corpus restore`); several
seeds; and a matched multi-head arm, so grouped-query attention's loss cost is measured rather than assumed
(ADR-0056).
