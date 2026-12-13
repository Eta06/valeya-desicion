# Which layers are worth the time?

The first Qwen3.5 9B cut broke most of its advantage. A [later cut with a learned correction](#can-we-repair-the-shortcut) preserved much more of it. In Valeya Pro, repeating three blocks on uncertain decisions fixed five answers and broke three. Learning what to send back improved individual answers in one group but reduced the number of passages where the model got both questions right. **v400 remains the default.** These training and development results have no effect on the [4,412-decision leaderboard](releases/v400.md#matched-providers).

![Matched Qwen pruning, repeated Valeya layers and learned feedback](../benchmarks/r427-r429.svg)

[Aggregate data and run digests](../benchmarks/r427-r429.json) · [Nine-model comparison](small-models.md) · [Download Pro and Flash](https://github.com/Eta06/valeya-desicion/releases/tag/v400)

## What can we remove?

We tested [Qwen3.5 9B in 4-bit MLX](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/tree/8b2b98c00a6b4d291155e4890773ca8f769aee53) on the 192 training prompts from our previous screen. A separate 48-prompt sample determined which layers changed the representation least, following the approach in [ShortGPT](https://arxiv.org/abs/2403.03853) and [The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887). We kept the first and last four blocks and the pattern of three linear-attention layers followed by a full-attention layer. We removed the contiguous block with the smallest mean cosine change for each target depth. All operations were in memory. The original checkpoint remained intact.

| Qwen3.5 9B | Bytes in blocks | Exact sets, true size given | Exact sets, independent Yes | Median | p95 |
|---|---:|---:|---:|---:|---:|
| 32 layers | 3.894 GB | 132 / 192 | 80 / 192 | 484 ms | 642 ms |
| 28 layers | 3.407 GB | 65 / 192 | 5 / 192 | 423 ms | 576 ms |
| 24 layers | 2.920 GB | 40 / 192 | 7 / 192 | 359 ms | 488 ms |

The byte column excludes the embeddings, output projection, cache and other weights. Times include the classification prompts for four choices in randomized order on a Mac with an M4 Max on battery. The models share only the fixed system prefix across requests. A correct set needs every supported option. In the independent Yes column we took the Yes score only if it beat both No and Unknown for that option. In the first column we instead ranked options by Yes minus No and used the true answer count. These questions all had a nonempty answer. The ranking score measures a supported choice beating an unsupported one, with ties worth half.

The earlier [screen](small-models.md) ran the full model under other conditions. This study compares the three interleaved configurations under the same power source. The strongest depth reduction saved a quarter of the prompt time and lost 92 count-assisted sets. This experiment did not train a correction after removing layers.

## Can we repair the shortcut?

**The corrected 24-layer reader cut the median time by 25.9% and preserved 132 exact sets when given the true count.** In ordinary use it would need to find that count itself. On this harder check the shorter model changed 25 of 192 answers, fixing four and losing seven. Its pair ranking stayed close to the original. [R432 measurements and paired intervals](../benchmarks/r432-repair.json)

| Qwen3.5 9B, 4-bit | Block storage¹ | Correct pair order | Exact with count | Exact, independent Yes | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|
| 32 layers | 3.894 GB | 82.62% | 132 | 80 | 420 ms | 555 ms |
| 28, replace 24–27 | 3.441 GB | 82.83% | 134 | 78 | 367 ms | 483 ms |
| 24, replace 20–27 | 2.954 GB | 82.51% | 132 | 77 | 311 ms | 409 ms |

¹ Zero-based layer indices. Block totals include one 33,570,816-byte correction per shortened reader. We omitted the original blocks from execution in memory. We retained their weights for comparison. The byte counts exclude all weights outside the blocks, so they describe neither the whole download nor measured peak memory.

Each correction adds a linear projection of the incoming state and a bias scaled by that state's root mean square. We fitted it on 14,438 token states from 128 other training prompts and chose the regularization strength on 24 more. The next 16 chose between two gaps at each depth by agreement with the intact model's centered class logits. We used no decision labels in these steps. Normalized source text was disjoint from the 192 evaluation prompts. [SHIFT-LLM](https://arxiv.org/abs/2608.25068) and [repair-aware pruning](https://arxiv.org/abs/2610.30552) motivated the design.

For each of the same 192 training questions we shuffled the three readers. All ran on battery. The intact control reproduced its earlier class scores exactly. Timing comparisons use only this run. The 95% paired bootstrap interval for the 24-layer change in independent exact sets was −5.21 to +1.56 percentage points. We changed the location of the cut as well as the correction, so the table alone cannot identify how much each contributed. This experiment measures a Qwen reader for four choices. It makes no claim about Valeya's end-to-end latency or leaderboard score.

## Can we reuse the same blocks?

[Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) motivated the experiment. The [architecture description](https://huggingface.co/docs/transformers/model_doc/inkling2_loop) shows a learned connection between repetitions of the middle 12 layers. Its standard checkpoint runs those layers three times. The authors also describe a separate research model with variable depth. We tested an analogous idea in Valeya's text reader. We have no local Inkling inference result.

We kept all 12 blocks of the primary Pro reader. Blocks 1–6 and 10–12 ran once. Blocks 7–9 ran one, two or three times using the same tensors. The decision head, the other two voters, legal actions and calibration stayed fixed. For the adaptive row, cutoffs came from the bottom 25% and bottom 10% of Pro confidence on 516 training examples. The first answer determined whether to pay for another pass. On 310 reserved decisions, 256 kept the first answer, 27 used two passes and 27 used three.

| Fixed weights · MLX | Development / 375 | Reserved / 310 | Supported answers / 217 | Top-choice Brier ↓ |
|---|---:|---:|---:|---:|
| Once | 272 | 102 | 32 | 0.2163 |
| Twice | 232 | 96 | 17 | 0.2185 |
| Three times | 209 | 87 | 10 | 0.2490 |
| Adaptive | 273 | 104 | 29 | 0.2236 |

The small gain from the adaptive rule came with worse calibration and a longer tail. Median changed from 10.80 to 11.02 ms. The 95th percentile rose from 15.04 to 21.33 ms. These are end-to-end times including the first decision. Each configuration saw the same 375 development requests three times in randomized order on battery. Some rounds overlapped with a CPU training job. These timings describe this run only. The release latency on the broader set has a different workload and power context.

## Can training fix the feedback?

We gave each variant 115,297 trainable parameters. A 48-dimensional projection read the change between blocks 6 and 9, compared that change to the question and applied a gated update. The control applied this update before block 10, without running another transformer block. The two-pass and three-pass variants sent the update back to block 7. Each shared the same projection at every extra pass. All arms used the same 1,548 training records, five epochs, batch schedule, initial parameters and frozen Pro weights.

| Learned feedback · PyTorch MPS body | Development / 375 | Reserved / 310 | Both right / 31 | Same response / 31 |
|---|---:|---:|---:|---:|
| One pass | 272 | 101 | 7 | 19 |
| Adapter only | 272 | 108 | 6 | 20 |
| Two passes | 260 | 106 | 5 | 22 |
| Three passes | 267 | 111 | 3 | 24 |

We selected the adapter on development before evaluating the reserved cells and pairs. Each pair asks two different questions about the same text. The third pass gave ten more correct individual decisions on 310, while the model repeated the same answer on 24 pairs and solved only three pairs completely. This matters for the intended multi-question interface. We kept the baseline. The MPS study reused the unmodified auxiliary reader votes. Its one-pass result differs by one decision from the MLX control. Comparisons within each table use its own control.

The reserved cells and pairs are existing research diagnostics. Multiple experiments have inspected them. A release still needs a separate locked comparison on unchanged product and multilingual evaluations.
