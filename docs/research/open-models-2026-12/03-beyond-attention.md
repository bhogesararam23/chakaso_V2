# Architecture changes outside attention

Status: Research. Accessed 2026-12-25. Sources as in [README.md](README.md).

## Memory tables indexed by n-grams

Several releases add a large table of embeddings that is looked up by hashing the last few tokens, so that common
phrases and facts are stored instead of computed.

| Model | Name | What the sources say |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | Engram | 196B parameters in two modules, 2-, 3- and 4-grams, 8 hash heads, FP8, placed at layers 1 and 14, fetched from host memory (report 2.4.2) |
| Qwen3.8-Flash-Next, Qwen4 | n-gram embedding (in code, PLE) | 51B and 20B parameters; a gated injection into every residual stream plus a short dilated convolution (card, code) |
| Hy4.1-flash | Engram | 64B of its 220B parameters (card) |

The [Engram paper](https://arxiv.org/abs/2601.07372) has the only small ablation found: a 12-layer, 3B-parameter
mixture-of-experts model trained on 100B tokens reached a validation loss of 1.768 with a 1.6B-entry memory
against 1.808 without. It reports an inference slowdown of at most 2.8%. Gating, the branch-specific fusion and
tokenizer compression mattered most; removing the convolution mattered little (from the paper; the ablation
numbers for the gating parts are not printed).

The smallest tested model there is still about 1,000 times Chakaso's largest, trained on about 1,000 times more
tokens than Chakaso's pool. At Chakaso's scale an n-gram table would mostly memorise the training phrases, and
held-out perplexity could not tell that apart from understanding.

## Per-layer embeddings (Gemma)

Gemma 4 E2B gives every layer its own small token embedding, added back through a learned gate. These can stay in
slower memory because they are looked up, not multiplied. The model is "2.3B effective, 5.1B with embeddings"
(card). The idea is to move capacity out of the part of the model that must sit in accelerator memory.

## Residual connections

The plain `x + f(x)` residual is being replaced in three ways:

* Hyper-connections (mHC in DeepSeek, "gated residual" in Qwen4, iHC in Hy4.1): keep several residual streams and
  mix them with small learned coefficients. Qwen4 uses 4 streams with a rank-256 mixer (code).
* Attention residuals (Kimi K3): each layer takes a weighted combination of earlier layers' outputs, with the
  weights computed from the input ([arXiv 2603.15031](https://arxiv.org/abs/2603.15031), abstract only read here).
* Gated attention outputs (Qwen4, Muse Glimmer, Step-5): each attention output is multiplied by
  `sigmoid(gate(x))` before the output projection (code).

The last is by far the cheapest to try: one projection per layer and one multiplication. The DeepSeek report also
notes that its multi-stream residual needs care to implement well (it halves activation memory traffic only after
a fused kernel was written for it).

## Feed-forward and normalisation

`silu`-gated feed-forward layers (SwiGLU) are standard. Chakaso v1 and v2 use an ungated GELU layer. Sandwich
normalisation (before and after each sub-block) appears in Gemma, Muse and Hy4.1. Muse also centres the RMSNorm.
Most releases untie the output head from the embedding; Chakaso ties it, which is normal for small models.

## Mixture of experts

Nearly every model above about 70B is sparse. The expert counts keep rising (896 in Kimi K3) with few active
(4 to 16). Its benefit is capacity per unit of compute, and it needs enough data to fill the capacity. A small
model on a small corpus has the opposite problem, so this stays out of scope. It would also need routing and load
balancing machinery that a CPU-scale project cannot justify.

## Drafting several tokens at once

For generation speed, models ship a small extra module that guesses the next few tokens, which the main model then
verifies in one pass: DSpark (DeepSeek: 3 layers, 5 draft positions, a small "Markov head" and a confidence head,
report 2.4.3), GLM and Qwen4 "next-token prediction" heads, and separate "assistant" checkpoints for Gemma 4 and
Muse. The output is exactly what the main model would have produced alone, so it cannot change quality, only
speed. It is worth building once decoding throughput matters.

## Precision

Releases are increasingly FP8 or 4-bit, and increasingly trained that way: DeepSeek trains the indexer and the
main cache with 4-bit quantization in the loop (report 2.4.4); Muse ships quantization-aware-distilled INT4 and
FP4 versions (card). Note that "FP8" means two different encodings on different hardware, which
[hardware-targets.md](../../v2/hardware-targets.md) covers.
