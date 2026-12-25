# Survey: the open models of late 2026

Status: Research. Accessed 2026-12-25 from the Hugging Face Hub. See [README.md](README.md) for what "(card)" and
"(config)" mean.

## Flagship and large models

| Model | Released | Total / active parameters | Attention layers (config) | Licence tag on the Hub |
| --- | --- | --- | --- | --- |
| [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) | 2026-12-01 | about 754B elements (Hub) | 78 indexed (sparse) layers; 28 of them run twice | other |
| [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) | 2026-08-25 | about 753B elements (Hub) | 78 layers of DeepSeek-style sparse attention with shared indexers | other (glm-5.3) |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | 2026-08-25 | 320B / 18B (card) | 34 linear + 11 sparse | MIT |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 2026-12-12 | 552B backbone + 196B memory tables / 8B prefill, 16B decode (report, for V4.1-Flash) | 40 layers, sparse global + sliding window | MIT |
| [DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813) | 2026-08-13 | about 1.65T elements (Hub) | 61 layers | MIT |
| [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) | 2026-08-08 | 2.4T / 95B (card) | 69 linear + 23 full | other (qwen3.8-max) |
| [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 2026-11-02 | about 2.78T elements (Hub) | linear (KDA) with every fourth layer full | other (kimi-k3.1-pro) |
| [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) | 2026-09-30 | about 1T / 52B (card) | 72 indexed layers | other |
| [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B) | 2026-09-15 | 816B / 42B (card) | gated; configuration not readable | other (muse-model-license) |
| [Step-5-Preview](https://huggingface.co/stepfun-ai/Step-5-Preview) | 2026-09-20 | 600B / 27B (card) | 92 layers, mostly sliding window with every fourth full | other |
| [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) | 2026-10-17 | about 428B / 23B (card) | 60 layers, sparse attention, 4 key/value heads | other (minimax-community) |
| [MiMo-V2.6-Flash](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL) | 2026-09-21 | 309B / 15B (card) | full and sliding-window layers mixed | MIT |

## Mid-sized and small models

| Model | Released | Total / active parameters | Attention layers (config) | Licence |
| --- | --- | --- | --- | --- |
| [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) (Tencent) | 2026-12-22 | 220B / 12B, including 64B memory tables (card) | 30 sliding window + 12 sparse | other |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 2026-08-24 | 125B / 6B, plus 51B n-gram table (card) | 36 linear + 12 sparse | other (qwen-community-1.0) |
| [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral) | 2026-12-16 | 95.2B / 6.7B (card) | configuration not published in the usual place | other |
| [Olmo Research Preview](https://huggingface.co/allenai/Olmo-Research-Preview-72B-A4B-Base) (Ai2) | 2026-12-15 | 72.6B / 4.1B (card) | gated | other |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 2026-12-03 | 35B / 3B, plus 20B n-gram table and 2B drafting head (card) | 30 linear + 10 sparse | Apache-2.0 |
| [Nemotron-Labs Cascade-3](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (NVIDIA) | 2026-12-18 | 30B / 3B (card) | mostly Mamba layers with some attention | other (openmdw-1.1) |
| [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Meta) | 2026-12-10 | 29.6B dense (card) | 39 sliding window + 13 full | Apache-2.0 |
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B) | 2026-03-12 | 30.7B dense (card) | 50 sliding window + 10 full | Apache-2.0 |
| [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B) | 2026-03-12 | about 26B MoE | 25 sliding + 5 full | Apache-2.0 |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 2026-08-05 | 27B dense (card) | 48 linear + 16 full | Apache-2.0 |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | 2025-08-04 | 21B / 3.6B (card) | alternating sliding and full | Apache-2.0 |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B) | 2026-03-02 | 2.3B effective, 5.1B with per-layer embeddings (card) | 28 sliding + 7 full, 20 layers sharing key/values | Apache-2.0 |

Also checked: Meta's `meta-llama` organisation has published no new base model since Llama 4 (April 2025). Meta's
2026 open releases are under `meta-models` as the Muse family.

"Elements (Hub)" is the tensor element count the Hub computes from the weight files. Quantized and packed
formats can make it differ from the parameter count, so it is shown only where no card figure was found.

## Where the configurations agree

Read from the `config.json` files of the models above:

| Choice | What the 2026 releases do |
| --- | --- |
| Residual stream | Pre-norm RMSNorm and a SwiGLU-style (`silu`) gated feed-forward almost everywhere. Gemma 4 uses a tanh GELU. |
| Mixture of experts | Nearly every model above 70B. 128 to 896 routed experts, 4 to 16 active, often one shared expert. |
| Key/value heads | Very few relative to query heads: 1 (DeepSeek), 2 (Muse, Qwen4, Nemotron), 4 (Qwen3.8, MiniMax, MiMo), 8 (gpt-oss). |
| Global attention | Almost nobody runs full attention in every layer any more. Each uses one or more of: sliding windows, linear recurrent layers, sparse top-k selection, or sharing caches between layers. |
| Positions | Rotary, often on only part of each head (partial rotary factor 0.25 to 0.5), with a very high base (500,000 to 10,000,000) for global layers and sometimes no positions at all in them. |
| Precision | Weights released in FP8 or 4-bit formats, frequently trained with quantization in the loop. |
| Drafting heads | A small extra head that predicts several tokens ahead for speculative decoding (DeepSeek DSpark, GLM, Qwen4, Muse assistant checkpoints, Gemma 4 assistant). |

Chakaso v2 today has grouped-query attention, rotary positions on the full head, a tied embedding, an ungated GELU
feed-forward 2.5 times the model width, and full causal attention in every layer. It has none of the other items.
