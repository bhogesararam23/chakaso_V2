# What Chakaso should take from these models, and how to show it helped

Status: Research. A proposal. Nothing here is built, measured or decided. Accessed 2026-12-25.

## What "better" can mean here

Chakaso cannot beat a 2.8-trillion-parameter model at language. The survey suggests three things it can do that
those releases generally do not:

1. Measure each mechanism alone, at matched parameters and data. The reports surveyed change several things at
   once ([02](02-attention-and-kv-cache.md), Evidence quality).
2. State the cache cost of every design exactly, with a test that checks it.
3. Keep every result reproducible from a written record, including the negative ones.

So the target is not "a better model than Qwen". It is "a small system where each of these ideas has a measured
price and a measured payoff".

## Candidates

Ordered by value to the project for the work involved.

| # | Mechanism | Taken from | Cost to build | What it could change | Risk |
| --- | --- | --- | --- | --- | --- |
| 1 | Measure grouped-query attention (2 against 8 key/value heads) | already in v2 | none | decides whether the 4x smaller cache costs loss. Open since [ADR-0056](../../decisions/ADR-0056-grouped-query-attention-and-a-paged-quantizable-kv-cache.md) | the difference may be below the noise |
| 2 | Muon against AdamW | DeepSeek, [arXiv 2505.02222](https://arxiv.org/abs/2505.02222) | optimiser only; small | fewer tokens to the same loss | unknown at 3M parameters |
| 3 | Gated attention output | Qwen4, Muse, Step-5 | one projection per layer, forward and backward | stability, small quality gain | no published small-scale evidence |
| 4 | Query and key normalisation | Gemma, Muse, DeepSeek | one RMSNorm per head pair | stability | may make no difference |
| 5 | Sharing one key/value cache between layers | Gemma 4 E2B | skip two projections in some layers | halves cache and parameters | likely loses some quality |
| 6 | Sliding-window layers with full layers interleaved | Gemma, Muse, gpt-oss | mask in training, ring of blocks in the cache | cache falls with window over context | useless at context 256; needs longer contexts first |
| 7 | 4-bit key/value cache | DeepSeek, NVIDIA | quantiser and a decode kernel | halves int8's bytes | accuracy loss to be measured |
| 8 | Draft heads for speculative decoding | DeepSeek, Gemma, Muse | a small second model | faster generation, same output | work for no quality gain |

## Cache size, computed

Per sequence, int8 values with one float32 scale per row, unless said otherwise. These are storage figures, from
`layers x context x 2 x kv_heads x head_width x bytes`. "Half the layers reuse" assumes the reuse removes half of the
storing layer-tokens.

| Design | Reference (4 layers, 2 kv heads, width 32), context 4,096 | 0.87B planning size (24 layers, 4 kv heads, width 128), context 8,192 |
| --- | ---: | ---: |
| full attention in every layer (today) | 2.25 MiB | 198.0 MiB |
| one full layer in 4 (reference) or 6 (0.87B), window 512 or 1,024 elsewhere | 0.77 MiB | 53.6 MiB |
| the same, with half the layers reusing a cache | 0.39 MiB | 26.8 MiB |
| the same, stored in 4 bits with one scale per 16 channels | 0.19 MiB | 14.6 MiB |

The last row is about 1/13 of today's design. None of these rows has a measured quality cost, and the measured
cost is the point of the work below.

## What to leave out, and why

* Mixture of experts: needs more data than this project has, and routing and balancing code it cannot justify.
* Linear (recurrent) attention: its fixed state is larger than the cache it replaces below a break-even length of
  `state / (2 x kv_heads x head_width)` tokens (512 in Qwen4's configuration). Chakaso's context is 256.
* Looped layers: saves parameters and memory, not compute, and loses to ordinary layers at equal compute in the
  iso-depth study. The project is short of compute.
* N-gram memory tables: the only small-scale evidence is at 3B parameters and 100B tokens. At Chakaso's scale they
  would likely memorise phrases.
* Multimodal input, long-context machinery beyond the window experiment, reinforcement learning, distillation:
  each depends on a base model that writes usable text, which does not exist yet
  ([K-001](../../agent/KNOWN_ISSUES.md)).

## A proposed order of experiments

Each would be an experiment record written before its run, under the rules in
[`AGENTS.md`](../../../AGENTS.md) and [`docs/internal/experiments/README.md`](../../internal/experiments/README.md):
paired seeds, the materiality band of 0.005 bits per character derived from the measured seed noise (E2630), and
held-out loss on whole works.

| Order | Experiment | Arms | Read-out | What a positive result would unlock |
| --- | --- | --- | --- | --- |
| 1 | Grouped-query attention | 8 against 2 kv heads, 2,400 updates, 3 seeds | difference in bits per character | 2 kv heads becomes the default |
| 2 | Muon | Muon against AdamW, 3 seeds, learning rate tuned on a separate seed for both | loss at equal tokens, and tokens to equal loss | the optimiser for everything after |
| 3 | Gated output and query/key normalisation | 2 x 2 factorial | loss, gradient-norm stability | adopt or drop each |
| 4 | Cache sharing | every layer stores, against every second layer reusing | loss against cache bytes | the first real cache reduction |
| 5 | Longer context first, then windows | context 1,024, full layers against window 128 with every fourth layer full | loss and cache bytes | the window design |

On the host that measured v2, a 2,400-update run of the reference model takes roughly 45 minutes at the native
trainer's rate (about 6,000 to 9,000 tokens per second), so experiment 1 is about 4.5 hours for six runs. That is
arithmetic from [PERFORMANCE.md](../../v2/PERFORMANCE.md), not a measurement of these runs.

## What the code would need

* Each new mechanism must be off by default and match v1 bit for bit when off, or parity stops meaning anything.
* v1 has no implementation of these mechanisms, so each needs a small PyTorch reference module to check the Rust
  version against, as the current parity script does for the existing model.
* The Rust model, the backward pass, the paged cache, the model format (new tensors, a config field) and the
  planner's cache arithmetic each change for items 3 to 7.

## Open questions

* Does the grouped-query result at this scale carry to longer contexts?
* How much of the held-out loss that architecture changes buy would more data buy more cheaply? Every experiment
  so far says the corpus is the stronger lever.
* GLM-5.4's loop is undocumented; if Z.ai publishes a report, the looped-layer assessment should be revisited.
* Whether Muon's small-scale advantage exists at all. Experiment 2 answers it for this project.
