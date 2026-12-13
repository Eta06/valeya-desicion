# Why a multi-select decision fails

We asked why [v443](releases/v443.md) got 61.58% of the 4,412 decisions right. **On 860 of the 1,695 misses the answer was available, but the model declined to pick it.** A surprisingly large share of these questions needed just one choice. The multi-select instruction allows that.

![v443 errors, R456, and the two hosted systems](../benchmarks/r456.svg)

## A correct choice can still earn zero

The score requires the right action and the exact set of supported options. For example, if a message mentions a calendar entry and a chat, choosing the calendar alone earns zero. When the set exceeds a user limit, the expected action includes the conflict and the complete set before the limit. Of 3,490 requests, 922 contain two decisions. We also check whether **both** were correct.

| Reference outcome | Questions | v443 | R456 trial | Jev 1.14 | d1.3 Ultra |
|---|---:|---:|---:|---:|---:|
| One supported choice | 497 | 132 | 141 | 346 | 407 |
| Two | 1,578 | 967 | 1,010 | 1,486 | 1,471 |
| Three | 448 | 289 | 300 | 416 | 395 |
| Four | 105 | 30 | 38 | 89 | 87 |
| None fits | 735 | 618 | 619 | 640 | 712 |
| Missing information | 1,049 | 681 | 680 | 217 | 387 |
| **All decisions** | **4,412** | **2,717** | **2,788** | **3,194** | **3,459** |
| Both correct, separate request measure | 922 | 349 | 357 | 504 | 651 |

On the 2,628 questions with at least one supported answer, v443 got 1,418 right, said none fit 594 times, asked for information 266 times and returned the wrong set 350 times. On the other questions it missed 368 true requests for clarification and 117 true empty sets. The strong recall for clarification comes with a cost when the answer is present.

## What the scores can tell us

We can inspect the option scores on 4,269 of these decisions. For the 2,507 with at least one supported choice, four mutually exclusive outcomes explain the model's behavior.

| What happens when we inspect the ranking? | Questions |
|---|---:|
| Already exact | 1,321 |
| The right set leads all non-empty sets, but a refusal wins | 291 |
| The right set leads only after restricting the ranking to its true size | 531 |
| The wrong members still win at the true size | 364 |

The last two checks use the answer key **only for diagnosis**. They give the model information that a real request cannot provide. One implementable alternative adds the probabilities of all non-empty sets before deciding whether to abstain. It recovers 88 cases and breaks 86 on the 4,269 covered decisions, for a net gain of two. This explains why simply making the model more willing to select is unlikely to solve the problem.

## R456 learns from another reader

During training we ran [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) locally using a [pinned quantization](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/tree/f0da1097633dd7c2f5733e4077cff861be122245) with 56 internal precision substitutions. We fitted a 15,363-parameter projection from existing Gemma states to the reader's three scores per option. A small fusion layer uses the estimates. R456 requires **zero extra Inkling calls** at inference. On the same 256 warmed requests the median was 184.3 ms for R456 and 180.5 ms for v443. The paired interval for the difference included zero. [Latency study](local-latency.md)

The projection used 192 pilot cases plus 633 grouped development cases. Each outer fold and its inner calibration predictions excluded the relevant groups. We then checked 372 reserved training decisions. These have been used across experiments. On that check v443 got 172 right, the projection 177 and the full extra reader 213. A control using only annotations instead of reader scores got 445 on grouped development versus 446 with the reader. Mixing them got 449, then tied at 177 on the reserved check. The evidence for attributing the gain specifically to the teacher is weak.

On the fixed 4,412 questions R456 recovered 105 and lost 34 relative to v443. That gives **+1.61 percentage points** with a paired 95% interval of **+1.10 to +2.13** from 20,000 resamples grouped by request. Both questions were right on eight more requests, with an interval that includes zero. The Turkish panel gained six (378 to 384 of 608). The contrast panel lost six (88 to 82 of 120), the independent diagnostic lost two and the 281-question archive lost one. The product panel stayed at 251 of 353. **R456 remains an experiment.**

## Scope and reproduction

The panels overlap and have informed prior experiments. Read them individually. The hosted results come from the same fixed [archived comparison](../benchmarks/v400-multiple-rivals.json). We made no new hosted calls for this study. These are internal task scores and do not measure the Artificial Analysis Decision Index.

[Machine-readable figures and input hashes](../benchmarks/r456-comparison.json) · [v443 numbers](../benchmarks/v443-comparison.json)

Recreate the figure from the repository root with `python tools/render_r456.py`. Add `--tr` to write the Turkish chart to `valeya-r456-tr.svg` in the working directory. Run `python -m unittest discover -s tests -p test_r456_report.py` to verify the accounting and render.
