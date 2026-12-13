# Can a small open model help Valeya?

**The strongest single-pass alternative in the ranking screen was WePocket 4B.** We converted it locally, then checked the effect of 4-bit weights. The full-set and timing experiments below explain why v400 remains the released baseline. These are text experiments. No image, audio or video result is claimed.

![Nine models ranked by pair accuracy with exact set count and warm latency](../benchmarks/r419-open.svg)

## What we measured

Each model saw the same 192 existing training questions. Each offered four options. Exactly 64 had one correct option, 64 had two, and 64 had three. For each question we measured the fraction of positive choices ranked above negative ones, counted ties as half and averaged across questions. The *exact sets* column gives the reader the true number of answers to select. A production decision also has to infer that number and recognize when the information is missing.

The Qwen3.5, MiniCPM5 and Gemma models score each candidate separately using shared prompt states. We read three output rows directly and compare the Yes and No scores. [Tencent WePocket](https://github.com/Tencent/WePocketModel) scores the menu through its learned decision slot. The chart uses its original presentation order. Latencies include prompt processing and scoring, with one warm call per example on a Mac with an M4 Max. They come from separate runs, so small differences are uncertain. [Measurements and exact checkpoint revisions](../benchmarks/r419-open.json)

For WePocket 4B, asking four separate binary questions reached 86.3% pair accuracy at a median **807 ms**, versus 84.3% at **217 ms** for the single slot. The top choice changed on 38 out of 192 when we reversed the order, compared with 51 for WePocket 2B. Averaging the two orders doubled the work without improving the 4B count-assisted result.

### The 4-bit conversion

We applied 4-bit affine weights in groups of 64 to the linears and token embedding of [the 4B MLX checkpoint](https://huggingface.co/tencent/WePocketModel1.0-4B-MLX), following [the 2B conversion recipe](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX-4bit). We kept the task modules, convolution, norm gains and vision position embeddings intact. The 347 compressed tensors reduced total weight bytes including task modules from 9.13 GB to 2.61 GB, down 71.4%. A first conversion included a vision position table. The loader rejected it before inference. The chart uses only the corrected export.

| Matched 48-question subset | BF16 | 4-bit |
|---|---:|---:|
| Correct pair order | 90.1% | 90.5% |
| Exact sets with known count | 38 | 38 |
| Native choice p50 | 242.2 ms | 221.4 ms |
| Native choice p95 | 308.7 ms | 303.6 ms |

We fixed every fourth row of the original 192 before scoring the 4B model. **12 of the 48 top choices changed.** Matching totals on this subset cannot establish identical quality. Peak allocated MLX memory was 8,284 MiB for the BF16 pilot and 3,003 MiB for the 4-bit pilot. The runs had different lengths. These figures exclude other process memory.

### Complete sets from one slot

We used a separate fixed selection of 192 existing training decisions, balanced across 32 each of missing information, no match, one, two, three and four matches. These scores require the right action and every selected option. We tested a single menu with 16 possible subsets and a separate missing-information answer, and a two-pass procedure that predicted count and membership separately. All supplied options were put into canonical order before presentation.

| Native model | All subsets | Count then rank | Correct count | Reversal flips on subset menu |
|---|---:|---:|---:|---:|
| [WePocket 2B](../benchmarks/r417-pocket.json) | 53/192 | 41/192 | 53/192 | 100/192 |
| [WePocket 4B](../benchmarks/r417-w4.json) | 75/192 | 70/192 | 81/192 | 91/192 |

The native menu alone is an unreliable replacement for a learned set predictor. Reversing a list of answers can change the prediction, even with unchanged evidence.

## What transferred to the small model

We trained a correction on 516 recently verified training rows and checked the decision to apply it with language and topic groups held together. The correction preserves the existing probability that clarification is needed. The 516 new examples contain no pending answers. Both production readers were frozen. We tested the local Flash correction on all 6,715 original decisions, then interleaved the original and candidate across 3,490 single requests, including 922 with two questions.

| Same 4,412 decisions | Exact | Both right on 922 | Brier ↓ | Local p50 / p95 |
|---|---:|---:|---:|---:|
| v400 Flash | 2,160 | 185 | 0.2454 | 8.52 / 20.77 ms |
| R418 Flash candidate | 2,165 | 185 | 0.2465 | 8.80 / 20.84 ms |
| v400 Pro | 2,181 | 203 | 0.2115 | [v400 timings](releases/v400.md) |
| Jev 1.14 | 3,194 | 504 | Unavailable | Hosted |
| d1.3 Ultra | 3,459 | 651 | Unavailable | Hosted |

The provider adapters do not supply comparable whole-set probabilities. The correction ran on 122 questions in 108 requests. It fixed 14 errors and introduced nine. This fell short of the preregistered 45-question gain. The separate 310-row training control had shown 13 gains and no losses. That improvement did not carry over to the broad comparison. The new row remains an experiment. We reused the exact v400 fixture and archived provider responses. The research runs added no API calls or new test cases.

[Matched speed](../benchmarks/r418-time.json) · [Ten-panel results](../benchmarks/r418-flash.json) · [Gap by reader and menu size](../benchmarks/r419-errors.json) · [Original provider comparison](releases/v400.md)

## Larger checkpoints and compression

We checked public repository snapshots for the following candidates. Storage is the sum of all files ending in `.safetensors` at the pinned revisions, in decimal GB. Repositories can contain more than one representation, task modules or adapters. The figures characterize those uploads. Resident memory, active weights and inference time are separate measurements. We did not run these larger snapshots in the ranking screen.

| Model | Uploaded weights | Implication for a small decision model |
|---|---:|---|
| [Qwen4 35B-A3B](https://huggingface.co/blog/qwen4) | 113.65 GB original, [24.32 GB at three bits](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit-text) | The ~3.8B active parameters exclude a ~20.5B per-layer embedding table. Model storage includes inactive experts and embeddings. |
| [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 55.56 GB | Quantization could reduce storage. A dense 27B forward pass is still expensive. |
| [MiniMax M3.1 Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) and [H3](https://www.minimax.io/news/minimax-h3-open-source) | 252.42 and 498.33 GB | M3.1 Flash activates about 23B out of 428B parameters. Even ideal four-bit packing of all its parameters would take about 214 GB before metadata. |
| [Tencent HY4 Preview](https://huggingface.co/tencent/Hy4-preview) | 1,559.98 GB | The model has 770B total parameters with 49B active per token. Full expert residency is impractical on a 36 GB machine. |
| [GLM 5.3 Flash](https://z.ai/blog/glm-5.3-flash) and [GLM 4.7 Flash at four bits](https://huggingface.co/mlx-community/GLM-4.7-Flash-4bit) | 328.34 and 16.85 GB | The older, smaller checkpoint is a more plausible local candidate. The newer one activates 18B of 320B parameters. |
| [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 1,561.29 GB | 104B active alone would exceed 50 GB at four bits. |
| [Inkling 2 Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/) | [17.31 GB at four bits](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit) | A single pass through the shared layers uses 3.4B active parameters and the default three passes use 5.4B. Repeating layers changes compute without storing a full second model. |

Quantization reduces bytes. [Expert pruning](https://arxiv.org/abs/2611.12240) reduces the number of stored experts, but its result depends on what the calibration sample covers. [Training a dense student](https://arxiv.org/abs/2605.28207) can move capability into a different architecture. For Valeya the key question is whether the small model can learn better decisions with **no additional large-model call at runtime**. Each of these approaches needs a separate accuracy and latency test in the target languages.
