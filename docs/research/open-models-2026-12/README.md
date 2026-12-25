# Open models, December 2026: research for Chakaso v2

Status: Research. Nothing here has been built or measured in Chakaso. Accessed 2026-12-25.

This folder surveys the open-weight models released up to 25 December 2026, records how they are built, and
works out which of their ideas are worth taking into Chakaso v2. It continues
[`../open-model-landscape.md`](../open-model-landscape.md), which covers releases up to 30 October 2026.

| Document | Contents |
| --- | --- |
| [01-survey.md](01-survey.md) | The models: size, sparsity, licence, and the architecture fields their configuration files declare |
| [02-attention-and-kv-cache.md](02-attention-and-kv-cache.md) | The six ways current models shrink the KV cache, how sparse and linear attention work, cache sharing and looped layers |
| [03-beyond-attention.md](03-beyond-attention.md) | N-gram memory tables, per-layer embeddings, new residual connections, gates, mixture of experts, drafting heads, precision |
| [04-training.md](04-training.md) | Optimisers (Muon), data, and which training practices apply to a small model |
| [05-chakaso-design.md](05-chakaso-design.md) | Which mechanisms Chakaso should try, in what order, what to leave out, and the computed cache sizes |

## Sources and how to read them

In order of trust:

1. Configuration files (`config.json`) downloaded from each model's Hugging Face repository. These are what the
   inference code actually builds.
2. Technical reports and reference code shipped by the model's authors.
3. Model cards written by the authors. Benchmark scores on a card are the authors' own claims.
4. Third-party write-ups. Used only where nothing better exists, and marked.

A statement marked "(card)" comes from a model card, "(config)" from a configuration file, and "(report)" from a
technical report. No model in this survey was downloaded in full, run, or benchmarked here.

## A limit worth stating first

The models in this survey have between 2 billion and 2.8 trillion parameters and were trained on thousands of
accelerators with tens of trillions of tokens. Chakaso's largest trained model has 3.4 million parameters and
was trained on one CPU. Chakaso cannot beat these models at language tasks, and nothing in this folder claims it
will. What it can do is take their mechanisms, implement them in a small and fully reproducible system, measure
each one in isolation, and be better at things most releases do not offer: exact reproducibility, stated data
provenance, published negative results, and code a person can read in an afternoon.
