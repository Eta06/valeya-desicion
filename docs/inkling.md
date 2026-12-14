# Which decisions benefit from a second reader?

Adding [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) to [Valeya v443](releases/v443.md) fixed 310 decisions and broke 59. The net gain is **251 of 4,412**, or **5.69 percentage points**. The 95% paired interval is +4.85 to +6.54 points. The smaller, selective variant made 71.5% fewer extra reads and retained 194 of the 251 net gains. Both trials lost four correct decisions on the contrast panel. The release rule allows a loss of at most two. They remain research results.

![What changed with a second reader?](../benchmarks/r448.svg)

## How much does each error cost?

Of the 3,490 requests, 922 ask two questions about a shared input. Each decision earns a point only for the correct action **and** the exact set. If an option limit is exceeded we check the conflict and every supported choice before the limit. On those 922 requests the full experiment solved both questions 427 times, up from 349. The interval for the change is +6.40 to +10.63 percentage points.

| Required outcome | Questions | v443 | Selective | Full | Jev 1.14 | d1.3 Ultra |
|---|---:|---:|---:|---:|---:|---:|
| Select one | 497 | 132 | 161 | 172 | 346 | 407 |
| Select two | 1,578 | 967 | 1,048 | 1,068 | 1,486 | 1,471 |
| Select three | 448 | 289 | 317 | 327 | 416 | 395 |
| Select four | 105 | 30 | 48 | 53 | 89 | 87 |
| No option fits | 735 | 618 | 647 | 651 | 640 | 712 |
| Ask for missing information | 1,049 | 681 | 690 | 697 | 217 | 387 |
| **All** | **4,412** | **2,717** | **2,911** | **2,968** | **3,194** | **3,459** |

The full reader picked some answer on 1,879 of 2,628 questions where at least one choice was warranted. It chose an incorrect number of options 242 times. On another 17 questions the count was correct but the set or action was wrong. **In 749 cases, it made no selection at all.** It declared that none fit 507 times and asked for clarification 242 times.

A good count can indicate that a problem was easy. Its effect cannot be inferred by restricting the comparison to cases where a model already got the count right. We checked the saved scores on the 2,507 answerable questions with complete distributions.

* The full reader already had 1,523 exact answers.
* In 322 more, the correct set was the highest-ranked nonempty set, but a refusal won.
* In 432 more, the set came first only after we restricted the ranking to its true size.
* The remaining 230 still had the wrong members.

The last two checks use privileged information after scoring. A deployable alternative that adds all nonempty probabilities before deciding whether to refuse fixed 58 decisions and broke 65 across 4,269 questions. Simply making the model pick more often can hurt.

## When the model asks for help

The full experiment recognized 697 of the 1,049 genuine requests for clarification, a recall of 66.44%. Of 983 total clarification requests, 70.91% were justified. Its F1 for this action was **68.60%** compared with **32.61%** for Jev and **51.63%** for Ultra. Ultra was more precise when it did ask (86.00%). On true empty sets the experiment recovered 651 of 735, but only **47.73%** of its 1,364 empty answers were correct. The distinction matters when a missed tool or document has a cost.

The overall deficit to Ultra was 491. The full experiment gained 310 on clarification, lost 61 on empty answers and lost 740 on answerable decisions. Its net deficit to Jev was 226. The [archived hosted results](../benchmarks/v400-multiple-rivals.json) supply the original labels and timings. Hosted probabilities are unavailable for the complete-set score. For the local runs the mean squared error of confidence in the chosen answer fell from 0.1830 on v443 to 0.1645 on Full. Lower is better.

## What changed in the model?

We ran the [pinned local quantization](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/tree/f0da1097633dd7c2f5733e4077cff861be122245) with 56 small internal matrices converted from bfloat16 to float16. A shared passage branches into per-option checks. Each uses three scores for yes, no and unknown without generating an explanation. A learned function combines those scores with Valeya's existing estimates for each allowed complete action. The default handling for described choices stayed unchanged. The separate [R456 experiment](decision-errors.md) learned a small approximation to avoid running Inkling at inference.

We selected the fusion on 633 grouped development decisions and checked it on 372 previously used training diagnostics. The full experiment increased exact answers from 436 to 472 on development and 172 to 213 on the diagnostic. The selective version used a cutoff learned on the first group. On the 4,412 decisions it called the extra model 1,010 times across 925 requests. Full called it 3,544 times across 2,730 requests. These counts measure use of the second reader. On 256 matched requests the selective median was 199.1 ms, compared with 1,037.8 ms for full and 180.5 ms for v443. The selective p95 was 1,458.6 ms. See the [end-to-end study](local-latency.md) for the tails, checks and controls.

## Checks outside the main comparison

| Existing panel | Decisions | v443 | Selective | Full |
|---|---:|---:|---:|---:|
| Turkish | 608 | 378 | 401 | 411 |
| Product | 353 | 251 | 251 | 251 |
| Archive | 281 | 211 | 212 | 212 |
| Independent diagnostic | 160 | 94 | 112 | 117 |
| Contrast | 120 | 88 | 84 | 84 |

On the 281-decision archive, Jev had 197 exact decisions and Ultra had 199. Full leads by 13 against Ultra, with a paired interval of −1.37 to +10.32 points. That interval includes zero. The 209 natural cases in the archive are unchanged from v443 at 163 exact.

[Paired results for all 23 tags](locale-gaps.md) cover the wins and losses against both rivals, with an adjustment for 46 comparisons.

The main comparison includes 23 locale tags. Full scored 363/452 on Japanese against 351 for Jev and 360 for Ultra. It scored 88/98 on Korean against 69 and 85. Both differences against Ultra have intervals that include zero. Language slices are exploratory and some are tiny. The Turkish panel above is separate. Per-locale counts and intervals for slices with at least 50 decisions are in the [aggregate data](../benchmarks/r448-comparison.json).

All panels are internal, reused and partly overlapping. Compare each separately. The intervals use 20,000 paired bootstrap draws grouped by normalized passage. They do not account for repeated model selection or multiple comparisons. No new hosted calls were made. These measurements are specific to the Valeya protocol and do not estimate the Artificial Analysis Decision Index.

Rebuild the chart with `python tools/render_r448.py`. Run `python -m unittest discover -s tests -p test_r448_report.py` to check the counts, input digests, groups and chart.
