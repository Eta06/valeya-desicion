# Open-weight models for Valeya

Reviewed on 29 November 2026. Inputs refer to the original checkpoints. A text-only conversion can omit the original checkpoint's vision or audio components. Model-card capabilities are separate from Valeya's measured results.

| Model | Documented inputs | Source |
| --- | --- | --- |
| Qwen3.5 0.8B, 2B, 4B and 9B | Text, images, video | [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), [2B](https://huggingface.co/Qwen/Qwen3.5-2B), [4B](https://huggingface.co/Qwen/Qwen3.5-4B), [9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| LFM3 1.7B | Text | [Liquid AI](https://huggingface.co/LiquidAI/LFM3-1.7B) |
| MiniCPM5 2B | Text | [OpenBMB](https://huggingface.co/openbmb/MiniCPM5-2B) |
| LFM3 Omni 2B | Text, images, audio, video with or without soundtrack. Text or speech output. | [Liquid AI](https://huggingface.co/LiquidAI/LFM3-Omni-2B) |
| Gemma 4 E2B, E4B and 12B Unified | Text, images, audio, video. The 12B projects image patches and audio directly into the decoder input. | [Google DeepMind](https://gemma.ai/models/) |
| Gemma 4 26B-A4B and 31B | Text, images, sampled video frames | [Google DeepMind](https://gemma.ai/models/) |
| WePocketModel 2B and 4B | Text and images. Also exposes joint embeddings for retrieval and candidate ranking. | [2B](https://huggingface.co/tencent/WePocketModel1.0-2B), [4B](https://huggingface.co/tencent/WePocketModel1.0-4B) |
| Granite 4.2 3B and 8B | Text | [3B](https://huggingface.co/ibm-granite/granite-4.2-3b), [8B](https://huggingface.co/ibm-granite/granite-4.2-8b) |
| Ministral 3 3B and 8B Instruct | Text and images | [3B](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512), [8B](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) |
| Nanbeige4.2 3B | Text | [Nanbeige](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) |
| Nemotron 3.5 Bolt E4B | Text in NVIDIA's release | [NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16) |
| Ornith 1.5 9B | Text in the documented runtime | [Ornith AI](https://huggingface.co/ornith-ai/Ornith-1.5-9B) |
| GPT-OSS 20B | Text | [OpenAI](https://huggingface.co/openai/gpt-oss-20b) |
| Inkling 2 Mini | Text and images. 26.4B total parameters, 3.4B active per pass. | [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| Qwen3.8 27B | Text, images, video | [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Qwen2.5 Omni 3B and 7B | Text, images, audio, video. Text or speech output. | [3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B), [7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) |
| Phi-4 Multimodal Instruct | Text, images and audio | [Microsoft](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) |

## Decision-specific models

| Model | Role and documented inputs | Source |
| --- | --- | --- |
| Liquid d1.3-ultra | Hosted decision model. Text, images and audio. Rankings, typed extraction and audio time spans. | [Liquid announcement](https://x.com/liquidai/status/2126374995399975380), [Artificial Analysis](https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index) |
| Liquid d1-omni-600M and d1-Omni-2B | Downloadable decision models for text, images and audio. The 2B checkpoint uses a newer backbone. Review Liquid's license before redistribution. | [600M](https://huggingface.co/LiquidAI/d1-omni-600M), [2B](https://huggingface.co/LiquidAI/d1-Omni-2B) |
| Fastino GLiDE | Text decision models with 0.4B through 27B weights. The license explicitly covers distilled derivatives. The 27B model is the published leaderboard entry. | [GLiDE family](https://huggingface.co/collections/fastino/glide), [distillation paper](https://arxiv.org/abs/2611.26509), [license](https://huggingface.co/fastino/GLiDE-0.4B/blob/main/LICENSE) |
| Baseten Elephant 9B and Bison 31B | Downloadable text and image decision models. Bison is based on Gemma 4. Elephant is based on Qwen3.5. | [Elephant](https://huggingface.co/baselabs/elephant-1), [Bison](https://huggingface.co/baselabs/bison-1) |
| Cloudflare Clef-Omni | Downloadable decision model with text, images, audio and video inputs. | [Cloudflare](https://huggingface.co/Cloudflare/clef-omni) |

The smallest candidates for Valeya's decision head are GLiDE 0.4B for text, d1-omni-600M for native media and Qwen3.5 0.8B for a compact vision-language backbone. Gemma 4 E2B and LFM3 Omni 2B are candidates for the optional short-answer and clarification generators. Bison 31B is an offline teacher candidate. Its hosted performance does not establish the quality of a local quantization.
