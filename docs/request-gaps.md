# Why does Valeya miss complete answers?

**Two-question requests account for 282 of the 295 correct decisions separating v483 from Jev and 470 of the 560 separating it from d1.3 Ultra.** The difference is smaller on one-question inputs. Reversing the questions or asking them separately did not change any of 142 decisions in a direct test.

![Breakdown of the 1,513 v483 errors and the gap by request type](../benchmarks/r503.svg)

[Aggregate evidence](../benchmarks/r503-request-gaps.json) · [Full comparison](../benchmarks/v483-comparison.json) · [Downloaded weight check](../benchmarks/v483-downloaded.json) · [Release notes](releases/v483.md)

## What counts as a success?

The internal multi-select panel contains 3,490 passages. Each of 2,568 passages has one question. The other 922 passages have two questions each, giving 4,412 decisions. A single question can have several correct answers. A correct decision requires the right action and the full supported set, including options above a selection limit. A correct request requires all its decisions to be correct.

| System | One question / 2,568 | Decisions within pairs / 1,844 | Both correct / 922 | Whole requests / 3,490 | Decisions / 4,412 |
|---|---:|---:|---:|---:|---:|
| v443 | 1,715 | 1,002 | 349 | 2,064 | 2,717 |
| v467 | 1,748 | 1,059 | 381 | 2,129 | 2,807 |
| v483 | 1,828 | 1,071 | 385 | 2,213 | 2,899 |
| R477 full (experiment) | 1,923 | 1,137 | 433 | 2,356 | 3,060 |
| Jev 1.14 | 1,841 | 1,353 | 504 | 2,345 | 3,194 |
| d1.3 Ultra | 1,918 | 1,541 | 651 | 2,569 | 3,459 |

On one-question requests v483 trails Jev by 0.51 percentage points. The 95% paired interval runs from −2.73 to +1.75 points. On decisions in two-question requests v483 trails by 15.29 points, with an interval from −17.90 to −12.69.

**R477 full** leads Jev on one-question requests by 82 correct decisions (+3.19 points, interval +1.05 to +5.37). Its five-decision lead over Ultra on that subset has an interval crossing zero (−2.02 to +2.41). Counting whole requests gives R477 full 11 more than Jev, also inconclusive (−1.55 to +2.18). The more expensive experiment missed the minimum contrast score of 86/120 with 84. [v483 remains the release](releases/v483.md).

## How are the mistakes distributed?

Two separate breakdowns help explain the same 1,513 errors. They should never be added together.

* **Expected action.** v483 recovers 1,551 of 2,628 sets with at least one supported choice. Of the 1,077 misses, it says “none” 514 times, asks for clarification 258 times, chooses the wrong number of options 282 times, and misses the set or action at the correct size 23 times. It also misses 355 of 1,049 necessary clarifications and 81 of 735 genuinely empty answers. When just one option should be selected, v483 is exact on 155/497 decisions. This is a different subset from the 2,568 single-question requests.
* **Question mix.** v483 solves 1,828 of 2,568 decisions on single-question requests (71.18%) and 1,071 of 1,844 inside pairs (58.08%). Matching the locale, expected action, number of supported choices and number of displayed choices yields 125 combinations represented in both groups. Reweighting the 2,236 matching single-question observations to the distribution of the 1,741 matching decisions within pairs gives 64.57% versus 57.73%. This descriptive difference of 6.84 points can still reflect differences in language, subject matter and reasoning difficulty inside those groups.

The trade-off is visible against Jev. v483 correctly asks for missing information 477 more times (694 versus 217) and recognizes 14 more true empty answers (654 versus 640). Jev recovers **786 more supported sets** (2,337 versus 1,551). A correct empty answer and a mistaken refusal count separately.

## Does one question interfere with the other?

For 779 pairs the displayed options match by label and description, with no duplicates. In 766 of these pairs the correct answers differ when compared by supported choices before the limit, “none”, or clarification. v483 repeats the same answer in 257 cases. It says “none” twice in 161 cases, asks for clarification twice in 76 and repeats the same nonempty set in 20. Jev repeats in 28 cases and Ultra in 19. The 13 pairs that genuinely require the same answer are a small but important control.

We reran **every two-question request** from the fixed 256-request latency trace, keeping all 71 pairs regardless of correctness. We kept each passage, ID, choice, question, configuration and fallback unchanged. For each question we compared the original output with the archived one, then reversed the question order and finally asked each question alone. All three checks reproduced all 142 actions and reader paths. The largest confidence movement was less than 0.0000003. In this sample, splitting a request offers no evidence of a fix. The result does not identify the cause of each error or establish invariance on unseen data.

## What happened when we changed the model?

R506 learned to strengthen differences in the evidence for two questions. It applied to 739 pairs on this panel and left standalone decisions unchanged. It reduced inappropriate repetitions from 257 to 147. **It fixed 74 decisions and broke 38**, so exact matches rose from 2,899 to 2,935. Fully correct pairs rose from 385 to 404. Correct supported answers increased by 58 and necessary clarifications fell by 25.

Only nine eligible pairs actually needed the same answer. The number of fully correct answers on those pairs fell from five to four. That loss and the gain below 89 decisions both ruled out promotion. A follow-up using the evidence shared by two cheaper readers, R507, fell from 201 to 200 on 372 retained training checks. It stopped before panel evaluation.

## Limits and reproduction

These are exploratory comparisons on a reused internal panel, with 20,000 paired request bootstrap draws and seed 503030 for the request breakdown. Sibling decisions stay together. Intervals are pointwise and do not account for choosing among experiments. The separate R506 change intervals retain their original seed. The comparisons use archived hosted predictions on the same inputs, with no new provider calls. These scores do not measure the Artificial Analysis Decision Index.

The [aggregate file](../benchmarks/r503-request-gaps.json) includes the digest of the comparison, counts, paired differences and reproduction tolerances. Private prompts and provider responses stay outside the repository. To reproduce the chart and check the aggregates from the repository root, run

```sh
python tools/render_request_gaps.py
python -m unittest discover -s tests -p test_request_gaps.py
```
