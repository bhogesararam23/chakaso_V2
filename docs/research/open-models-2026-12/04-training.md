# How current models are trained, and what carries over to a small one

Status: Research. Accessed 2026-12-25.

## Optimisers

AdamW is being displaced for the large weight matrices by Muon, which orthogonalises each update. No Chakaso run has used it.

* DeepSeek-V4.1-Flash uses Muon for linear layers, AdamW only for normalisation weights, biases and scales, and a
  "Sinkhorn-balanced" momentum update for embeddings and the output head. It splits Query and Key weights by
  attention head before the Muon step ("head-wise Muon"), and reports it beats plain Muon; GLM-5 and Kimi K3
  report the same (DeepSeek report 2.5). It uses learning rate 2.6e-4 (not comparable to other setups),
  weight decay 0.1.
* [Practical Efficiency of Muon for Pretraining](https://arxiv.org/abs/2505.02222) tested 100M to 4B-parameter
  models on 10B to 50B tokens. Muon reached a given loss with fewer tokens than AdamW at every size; at 1B to 4B it
  took AdamW about 2B more tokens to reach loss 3.2. It also keeps one state buffer per weight where AdamW keeps
  two. The authors call their AdamW baseline near-optimal and their Muon code naive. Its step-time overhead is
  not stated in the part read here.
* A figure often quoted for tiny models (Muon reaching target loss with about half the compute, at 30M to 200M
  parameters) could not be traced to a paper in this survey. It is not used.

All published comparisons are far larger than Chakaso. Whether Muon helps a 3M-parameter model on 14M
characters of training text is an open and cheap-to-answer question.

## Data is where the recent gains are

DeepSeek's report says of V4.1 post-training that, with an unremarkable optimisation recipe, "systematic
improvements in the scale, diversity, and verifiability of synthesized data and environments account for
essentially all of the observed gains" (report 5.1). Its pretraining comparison with V4 also credits data
curation. That matches the finding of this repository's own experiments, where the corpus and the tokenizer rule
moved held-out loss more than architecture did
([E2612](../../../experiments/E2612/record.md), [E2630](../../../experiments/E2630/record.md)).

The scale differs beyond comparison: DeepSeek trained on 45T tokens with a batch of 100.6M tokens, Olmo's
research preview on about 14T tokens.

## Other practices and their relevance

| Practice | Where | For Chakaso |
| --- | --- | --- |
| Normalising queries and keys before the dot product | Gemma, Muse, Qwen4, DeepSeek | Cheap, one layer; stabilises attention logits. Worth testing. |
| Removing rotary positions from some layers, using a very high base in others | Muse, Gemma, Mistral | Matters at long context. Chakaso's context is 256, so low priority. |
| Constant learning rate, then one decay at the end | DeepSeek | Already close to Chakaso's cosine plan; not a priority |
| Attention masking at document boundaries in pretraining | DeepSeek ("sample-level masking") | Chakaso has it (ADR-0040) and has never measured it in a controlled run |
| Quantization-aware training | DeepSeek, Muse | Only relevant once int8 or FP4 weights matter; Chakaso's cache quantization can be measured after training without it |
| Muon or balanced updates on embeddings | DeepSeek | Comes with Muon; test together and alone |
| Staged pretraining, mid-training, SFT and RL | Qwen, Olmo, DeepSeek | Out of reach until a base model writes usable text (K-001). Unchanged from [ADR-0043](../../decisions/ADR-0043-training-stages-are-separated-by-what-changes-and-entered-by-gates.md) |
| Distillation from a larger model | Gemma, Muse, MiMo | Would add teacher-derived data, which has to be labelled and would change what the project measures. Not recommended now |

## What this survey does not add

The scaling-law and data-budget analysis in
[`../open-model-landscape.md`](../open-model-landscape.md) still stands. Nothing released since changes the basic
fact that Chakaso's small models are far into the regime where they are over-trained relative to the amount of data
available, and that more, cleaner and more varied data is the first lever.
