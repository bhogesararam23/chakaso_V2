# Attention and the KV cache in late-2026 open models

Status: Research. Accessed 2026-12-25. Sources: model `config.json` files, the DeepSeek-V4.1-Flash technical
report, and the modeling code shipped in `transformers` 5.27.1 (read, not run). See [README.md](README.md).

Every release in [01-survey.md](01-survey.md) is fighting the same cost: an ordinary decoder stores a key and a
value for every token in every layer, and reads all of them for every new token. Six different ways of cutting
that cost are in use, and the strongest models combine several.

## The six methods

| Method | What gets smaller | Used by | Chakaso v2 today |
| --- | --- | --- | --- |
| Fewer key/value heads | bytes per token | nearly all: 1 to 8 key/value heads against 16 to 128 query heads | has it (`num_kv_heads`) |
| Low-rank (latent) keys and values | bytes per token | DeepSeek (MLA), Kimi, GLM, Mistral Large 4, Hy4.1 (`kv_lora_rank` 512) | no |
| Sliding window in most layers | tokens kept | Gemma 4, gpt-oss, Muse Glimmer, Step-5, MiMo, DeepSeek | no |
| Sparse selection: score cheaply, attend to the top k | tokens read | DeepSeek, GLM-5.3 and 5.4, Qwen4, Mistral Large 4, Hy4.1 | no |
| Sharing one cache between several layers | layers that store | DeepSeek V4.1, Gemma 4 E2B, Hy4.1 (shared indexer in GLM-5.3) | no |
| Replacing most attention layers with a fixed-size recurrent state | the growth with length | Qwen3.8 and Qwen4, Kimi K3, GLM-5.3-Flash, Nemotron (Mamba) | no |

On top of these, the cache is stored in FP8 or 4-bit formats (DeepSeek uses 4-bit for its global cache and FP8 for
the sliding-window part; Chakaso v2 has int8).

## Sliding windows alternated with full layers

Gemma 4 31B runs 50 layers with a window of 1,024 tokens and 10 full layers, and Muse Glimmer 1.5 runs 39 with a
window of 2,048 and 13 full (config). The window layers need a bounded cache; only the full layers grow with the
sequence. Two details from the code:

* Muse Glimmer and Gemma apply no or only partial rotary positions in full layers, with a much higher base
  (1,000,000 to 10,000,000 against 10,000), so that far positions stay distinguishable.
* Both normalise queries and keys before the dot product. Gemma also normalises values and drops the usual
  `1/sqrt(head_dim)` scaling.

## Sparse attention with an indexer (Qwen4)

Read from `Qwen4MoeTextQSAIndexer` and `Qwen4MoeTextAttention`:

1. A small indexer projects the hidden state to 4 query heads and 1 shared key head of width 128.
2. Keys are mean-pooled over groups of 4 tokens, normalised, and given rotary positions.
3. Each query scores every group. Scores pass through ReLU and are summed over the 4 query heads.
4. Attention then runs only over the best 2,048 tokens' worth of groups.
5. Each query-head output is multiplied by `sigmoid(gate)`, where the gate comes from the same projection as the
   query.

An important point for memory: the full keys and values are still stored (`cache.update` stores all of them
before selection). Sparse attention reduces what is read and computed, not what is kept. Qwen4's storage saving
comes from having only 2 key/value heads and from replacing 30 of 40 layers with linear attention.

DeepSeek's CSA2 goes further: keys and values of the encoder half are compressed 2 to 1 along the sequence before
storage, one key/value cache and one indexer key are shared by groups of 4 to 6 layers, and most layers
("reuse mode") reuse an earlier layer's top-k choice without running an indexer at all. In the decoder, a
first indexer picks a candidate pool of up to 16,384 positions, and later indexers search only inside it
(report, sections 2.3.1 and 2.3.2). The report says persistent cache size fell to one eighth of V4's, from two
independent factors: not storing the sliding-window cache, and making the global cache a quarter of its size.

## Recurrent linear attention

Gated DeltaNet (Qwen3.8, Qwen4) keeps a fixed matrix per layer instead of a list of keys and values:

```text
state: value_heads x key_head_dim x value_head_dim
each token: state <- state * decay(token)        (decay from a learned gate)
            state <- state + beta * k (v - k^T state)^T     (the delta rule: write the error)
            output = q^T state, then a gated normalisation
```

A short causal convolution (kernel 4) is applied to q, k and v first. In Qwen4-35B-A3B the state is
32 x 128 x 128 = 524,288 numbers per linear layer, whatever the sequence length (config and code).

This is a trade, not a free saving. A layer with 2 key/value heads of width 256 stores 1,024 numbers per token, so
a linear layer's state is as large as 512 tokens of ordinary cache. Below that length the recurrent layer uses
more memory than attention would. Kimi K3 uses a related design (KDA) with every fourth layer full, and Nemotron
uses Mamba-2 layers.

## Sharing caches between layers

Gemma 4 E2B (config and `Gemma4TextAttention`): the last 20 of 35 layers have no key or value projections at all.
They reuse the keys and values of an earlier layer of the same type (window or full). This removes parameters as
well as cache. It costs nothing to implement in a cached decoder, because the shared cache is already there.

DeepSeek's causal encoder-decoder is the same idea applied to prefill: the upper 20 layers' global keys and values
are projected from the output of layer 20, so ingesting a long prompt only has to run half the model.

## Running layers twice (GLM-5.4's "loop")

GLM-5.4's configuration declares 26 layers run once, then 28 layers run twice, then 24 run once
(`loop_prelude_layers`, `loop_layers`, `loop_cycles`, `loop_coda_layers`): 78 layers of weights, 106 passes, and
a 128-token `loop_swa_window`. No paper has been released and `transformers` 5.27.1 does not yet include the
model, so how the second pass is gated and cached is not established here. Third-party write-ups say the second
pass writes back only a gated share of its update and adds only a sliding-window cache
([eesel](https://www.eesel.ai/blog/glm-5-4), [agentspulse](https://agentspulse.github.io/tutorials/glm-5-4-loop-transformer/)).
Treat that as unconfirmed.

The idea underneath is older (universal and recurrent transformers), and recent small-scale studies measure both
sides of it:

* At equal depth and width, a looped model has fewer unique parameters but costs the same compute per token. At a
  fixed training compute budget it does worse than an ordinary model. "How Much Is One Recurrence Worth?"
  ([arXiv 2604.21106](https://arxiv.org/abs/2604.21106)) fits each extra recurrence as worth about 0.46 of a unique
  layer (95% interval 0.41 to 0.53), with validation loss 0.03 to 0.12 nats behind the baseline at 2 to 8
  recurrences, on 98M to 1.1B-parameter models.
* At equal parameter count it helps. [Hyperloop Transformers](https://arxiv.org/abs/2604.21254) reports slightly
  lower perplexity than ordinary models of about twice the parameters, at the same depth and token budget.
  Looped models there were more sensitive to 4-bit quantization.
* Caching is a real cost. In [Ouro](https://arxiv.org/abs/2510.25741), a naive KV cache for 4 passes needs 4 times
  the memory; keeping only the last pass's cache for decoding recovered most of the accuracy.

So looping saves parameters and memory for weights. It does not save compute. For a project that is short of
compute, which Chakaso is, that is a cost and not a gain, unless parameters turn out to be the binding limit.

## Evidence quality

None of these reports isolates its attention design's effect on quality at small scale. DeepSeek's headline
comparison (V4.1-Flash against V4) also changes the data, the modalities, the parameter count and the training,
and the report says as much. These mechanisms are engineering facts about what is served in production, not
measurements of what each one is worth. Measuring each one in isolation, at matched parameters and data, is
something a small project can do that these releases do not.
