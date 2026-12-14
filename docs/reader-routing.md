# When is another model worth the wait?

**R509 solved 3,039 of 4,412 decisions, 140 more than v483.** It made 1,336 extra Inkling reads on the 3,544 eligible named decisions. Reading every one of those decisions with Inkling added 21 more correct answers at an extra cost of 2,208 reads. Both paths scored 84/120 on the contrast check. A release needs at least 86.

![Exact answers, joint requests, median latency, p95 and failed quality gates](../benchmarks/r509.svg)

[Scores, paired differences and anonymous timings](../benchmarks/r509-routing.json) · [Why the gap is concentrated in paired questions](request-gaps.md) · [v483 reader and installation](releases/v483.md) · [Archived API comparison](../benchmarks/v400-multiple-rivals.json)

## What was measured?

Each decision requires the right action and every supported choice, including any above the user's selection cap. One request can ask one or two questions. To get credit for a two-question request the model has to solve both. The one-option column counts multiple-selection questions where exactly one choice was supported. Brier compares the confidence of the entire decision to whether it was correct. Lower values are better.

| Reader | Exact / 4,412 | Requests / 3,490 | Both / 922 | One option / 497 | Brier |
|:---|---:|---:|---:|---:|---:|
| v483 | 2,899 (65.71%) | 2,213 | 385 | 155 | 0.17099 |
| R505 | 2,899 (65.71%) | 2,213 | 385 | 155 | 0.17108 |
| R498 | 2,972 (67.36%) | 2,279 | 394 | 172 | 0.16904 |
| R509 | 3,039 (68.88%) | 2,341 | 425 | 178 | 0.16796 |
| R511 | 3,039 (68.88%) | 2,338 | 423 | 180 | 0.16781 |
| R477 full | 3,060 (69.36%) | 2,356 | 433 | 183 | 0.15786 |
| Jev 1.14 | 3,194 (72.39%) | 2,345 | 504 | 346 | — |
| d1.3 Ultra | 3,459 (78.40%) | 2,569 | 651 | 407 | — |

R509 fixed 220 decisions and spoiled 80 relative to v483. The 95% paired interval for its gain is +2.42 to +3.96 percentage points. It gained 67 over R498 (+0.96 to +2.10 points). It still trails Jev 1.14 by 155 and Ultra by 420. The comparisons use 20,000 resamples of the 3,490 distinct passages with sibling questions kept together. These are pointwise intervals on reused panels. Selection among research variants is a source of uncertainty. These internal scores do not reproduce the Artificial Analysis index.

On one-question passages R509 gets 1,916/2,568 versus Jev's 1,841 and Ultra's 1,918. Within two-question passages the counts are 1,123/1,844 versus 1,353 and 1,541. Counting a whole request as one success gives R509 just four fewer than Jev. Counting each answer exposes a gap of 155 because the distribution of partial successes differs.

## Why the gap persists

R509 still declines 738 questions that have an answer. Of those it calls 510 empty and asks for missing information 228 times. In another 208 cases it gets the number of options wrong. v483 declines 772 and makes 282 count errors. Stronger evidence helped with set size, but the tendency to give a repeated answer barely changed. On 766 pairs with the same options and different targets, v483 repeats its answer 257 times and R509 repeats it 264 times. Jev repeats 28 times and Ultra 19. R509 also correctly handles nine of the 13 controls where the same answer is required, up from eight.

Even the newest selective reader gets only 178/497 one-option targets, versus 346 and 407 for Jev and Ultra. Those examples were scarce in portions of our early supervision. A review of the frozen training files found these distinct populations.

| Training component | Examples | Exactly one option | Clarification | Empty |
|:---|---:|---:|---:|---:|
| Named calibration | 633 | 65 | 180 | 129 |
| Described calibration, older | 687 | 0 | 267 | 295 |
| Described calibration, addition | 160 | 100 | 15 | 12 |
| Supplement for named routing, older | 1,089 | 1 | 195 | 149 |
| Supplement for named routing, addition | 160 | 93 | 18 | 18 |

These counts describe specific fits. They cannot establish the cause of a particular error. In particular, the v483 description calibration gave 30% of its fitting weight to the newer cohort, so one-option cases received 18.75% of its total weight. The 1,249 other named examples informed the routing experiments. They should not be counted as 1,249 more examples in the original 633-row fit. The 372 and 201 training checks were excluded from the respective fits. Both groups have been reused for research.

## How the choices differ

* **v483** uses an extra Gemma pass over named choices and reserves Inkling for the described route. **R505** shortens the extra Gemma pass to the two scores the model actually consumes. It repeats the original pass when margins are close. All 6,715 panel decisions matched v483. The largest absolute confidence difference was 0.04893. This observation does not guarantee future equivalence.
* **R498** predicts the amount of change from another reader and can request either Gemma context or Inkling. It made 506 extra Inkling and 596 context reads on named choices. The gain of 73 correct decisions missed its target of 89.
* **R509** skips Inkling when two inexpensive predictions agree and the best decision leads by more than twice the estimated movement. The estimate is empirical. **R511** separately learns when those extra reads improved accuracy. It used 1,249 extra Inkling reads and 185 context reads and missed the contrast bar by one.
* **R477 full** requests the independent read on every eligible decision. All six local paths use Inkling on the same 725 questions with described choices in the main comparison.

## Latency on the same machine

We interleaved five paths on an Apple M4 Max connected to power. We used 12 warmup requests per path followed by the same 256 measured requests containing 327 decisions. Order changed on each request. Device synchronization surrounds prediction. Timing includes ordinary fallbacks and any repeat reads. Model loading is excluded. Throughput below assumes consecutive single requests with no concurrency. These counts describe one session, with a peak process resident set of 15.74 GiB shared across paths.

| Local path | Median ms | p95 ms | p99 ms | Mean ms | Requests/s | Faster than v483 / 256 |
|:---|---:|---:|---:|---:|---:|---:|
| v483 | 503.58 | 1290.65 | 1524.16 | 664.72 | 1.50 | — |
| R505 | 438.02 | 1204.53 | 1435.17 | 601.50 | 1.66 | 206 |
| R498 | 356.19 | 1272.53 | 1528.74 | 549.78 | 1.82 | 186 |
| R509 | 580.85 | 1583.49 | 3644.52 | 737.42 | 1.36 | 148 |
| R477 full | 1090.11 | 2642.31 | 3616.72 | 1360.01 | 0.74 | 26 |

The R505 median fell by 13.02% in this run. It was faster on 206 requests, but the paired 95% interval for the difference in medians ran from −87.72 to +0.40 ms. The upper bound had to be below zero. We did not start a second packaged speed run or release a new version. A median of paired differences (−73.82 ms) answers a different question from the difference of medians (−65.56 ms).

R498 reduced the median by 29.27% and improved accuracy by 1.65 points. R509 finished faster than v483 on 148 individual requests even though the overall median and mean went up. Its additional Inkling calls have a long tail. Looking at only the paired win count would miss this cost.

Every score path matched its own archived actions on the timed inputs. The [timing file](../benchmarks/r509-routing.json) includes per-request calls, compact and full context passes, confidence drift and 5,000-draw paired bootstrap intervals for differences in medians. Timings for R511 were not collected in this session. Hosted results use archived responses to identical inputs. Network round trips and local execution have different cost and latency characteristics. No paid calls were made for this study.

## Additional checks

| Panel | Size | v483 | R505 | R498 | R509 | R511 | R477 full |
|:---|---:|---:|---:|---:|---:|---:|---:|
| documents | 127 | 122 | 122 | 122 | 122 | 122 | 122 |
| shared | 135 | 112 | 112 | 112 | 112 | 112 | 112 |
| visible | 135 | 114 | 114 | 114 | 114 | 114 | 114 |
| archive | 281 | 212 | 212 | 212 | 212 | 212 | 212 |
| diagnostic | 160 | 92 | 92 | 101 | 114 | 114 | 117 |
| product | 353 | 254 | 254 | 254 | 254 | 254 | 254 |
| turkish | 608 | 387 | 387 | 398 | 411 | 410 | 417 |
| labels | 384 | 217 | 217 | 217 | 217 | 217 | 217 |
| contrast | 120 | 86 | 86 | 87 | 84 | 85 | 84 |

The 120 contrast decisions check closely related cases where the right action can change. The limit is two fewer correct than v443's 88. These panels overlap. The visible panel retains its earlier coverage scoring. The main panel has 23 language tags with widely different sample sizes, and Turkish has a separate check. The data file reports correct answers and denominators per language. For reproduction from the public aggregates, run

```sh
python tools/render_routing.py
python -m unittest discover -s tests -p test_routing_report.py
```
