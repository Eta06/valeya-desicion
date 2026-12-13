# More complete answers with a fourth reader

**R437 returned 2,589 correct decisions (58.68%) on the same 4,412 questions.** That is 408 more than v400 Pro, 605 behind Jev 1.14 and 870 behind d1.3 Ultra. R435 trades some of that gain for fewer expensive reads. These are research results. [v400 Pro and Flash](releases/v400.md) remain available independently.

![Exact decisions on 3,490 identical requests, correct pairs and changes by action](../benchmarks/r431-r437.svg)

[Aggregate results, intervals and artifact fingerprints](../benchmarks/r431-r437.json) · [Earlier multi-select work](r379-r387.md) · [Compression experiments](layer-studies.md)

## What changed

* **R431** adds a frozen [Gemma 4 E4B text backbone](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit/tree/475b9088d29754a3379866cf5aeb6b41acd313c2) to three local scores. Two trained Valeya heads read the last hidden state for each option. A calibration combines the outcome type, number of supported options and membership of each exact set. Gemma sees multiple-selection menus with both clarification and empty responses enabled. The remaining 868 decisions use Pro. No tokens are generated.
* **R435** estimates whether that additional computation will correct a mistake. Its inputs are the scores already available on the cheap path. On 3,490 requests, 825 required an extra reader, down from 2,730. Across individual questions 923 used it. The earlier experimental router called the reader on 1,287 decisions, with 2,392 exact and 280 pairs right. R435 lost two exact answers and gained seven successful pairs. The interval for that difference includes zero.
* **R437** keeps R431's full call budget. For each candidate it measures how often the supported sets of each reader include the candidate. It learns to combine this with the distribution over whole sets, reader agreement and uncertainty. The control using the same method and only the original readers reached 2,258 exact answers. The fourth reader contributed another 331. That isolates the value of extra input to this scorer under this setup.

## Shared results

| Method | Decisions / 4,412 | All correct / 3,490 requests | Both / 922 pairs | Brier ↓ |
|---|---:|---:|---:|---:|
| v400 Pro | 2,181 (49.43%) | 1,575 | 203 | 0.2115 |
| R435 selective | 2,390 (54.17%) | 1,765 | 287 | 0.1996 |
| R431 full | 2,549 (57.77%) | 1,905 | 333 | 0.1906 |
| R437 full | 2,589 (58.68%) | 1,942 | 347 | 0.1880 |
| Jev 1.14 | 3,194 (72.39%) | 2,345 | 504 | — |
| d1.3 Ultra | 3,459 (78.40%) | 2,569 | 651 | — |

An exact outcome requires the right action and every item in the supported set. When a set exceeds the caller's limit, all supported IDs must still match. Brier measures squared error in the probability of the top complete decision against whether it was correct. The hosted adapter obtains separate binary scores for each option. It does not expose a comparable probability for the entire predicted set.

| R437 compared with | Gained | Lost | Change in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| v400 Pro | 497 | 89 | 9.25 | 8.23 to 10.30 |
| R435 selective | 245 | 46 | 4.51 | 3.76 to 5.29 |
| R431 full | 67 | 27 | 0.91 | 0.48 to 1.34 |
| Jev 1.14 | 610 | 1,215 | -13.71 | -15.53 to -11.86 |
| d1.3 Ultra | 525 | 1,395 | -19.72 | -21.63 to -17.81 |

We resampled 3,490 distinct source texts 20,000 times, keeping paired questions together. These intervals reflect sampling on a reused fixture. Repeated research on the same panel can overstate generalization. This is a local decision task, separate from the Artificial Analysis Decision Index.

## Where the model still fails

For 2,628 questions the input supported a nonempty set, including 438 over-limit sets. R437 recovered 1,323. **It incorrectly chose none 691 times and asked for clarification 212 times.** In 100 cases it missed exactly one item and in 128 it added exactly one. With just one supported choice R437 got 111/497 right. When two were supported it got 895/1,578. Confidence about the presence of evidence remains a larger problem than a single missing item.

| Exact outcome | Pro | R431 | R437 | Jev 1.14 | Ultra |
|---|---:|---:|---:|---:|---:|
| Selected / 2,190 | 738 | 998 | 1,039 | 1,928 | 1,956 |
| Over limit / 438 | 223 | 271 | 284 | 409 | 404 |
| None / 735 | 534 | 597 | 593 | 640 | 712 |
| Clarification / 1,049 | 686 | 683 | 673 | 217 | 387 |

The improvement comes with trade-offs. On genuinely empty or incomplete inputs R437 made 216 spurious selections or over-limit predictions, up from 199 with R431. On the remaining 302 mistakes in those groups it confused absence with missing information.

## Language and control panels

The shared fixture contains 23 locale tags. Counts below cover the 12 locales with at least 50 decisions. The others remain in the JSON. The samples differ in difficulty and size, so these figures cannot rank language ability.

| Locale | n | Pro | R435 | R431 | R437 | Jev | Ultra |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 906 | 393 | 431 | 493 | 494 | 654 | 717 |
| es | 736 | 341 | 377 | 403 | 416 | 541 | 571 |
| fr | 658 | 274 | 311 | 330 | 333 | 454 | 495 |
| ja | 452 | 275 | 292 | 312 | 315 | 351 | 360 |
| id | 382 | 162 | 178 | 183 | 189 | 221 | 268 |
| de | 344 | 182 | 201 | 216 | 219 | 267 | 283 |
| ar | 296 | 157 | 165 | 172 | 174 | 223 | 241 |
| hi | 190 | 105 | 117 | 117 | 121 | 173 | 178 |
| ko | 98 | 70 | 77 | 80 | 82 | 69 | 85 |
| pt | 96 | 60 | 62 | 64 | 63 | 66 | 71 |
| nl | 62 | 41 | 41 | 40 | 40 | 38 | 43 |
| zh | 58 | 30 | 33 | 35 | 37 | 38 | 38 |

Turkish is measured separately. These panels overlap. We never add their correct counts to the shared score.

| Existing panel | Decisions | Pro | R435 | R431 | R437 |
|---|---:|---:|---:|---:|---:|
| Turkish | 608 | 334 | 360 | 368 | 370 |
| Product | 353 | 240 | 240 | 240 | 240 |
| Diagnostic | 160 | 86 | 92 | 90 | 94 |
| Contrast | 120 | 74 | 82 | 86 | 88 |
| Common archive | 281 | 203 | 203 | 203 | 203 |
| Labels | 384 | 217 | 217 | 217 | 217 |
| Documents | 127 | 122 | 122 | 122 | 122 |
| Shared | 135 | 112 | 112 | 112 | 112 |
| Visible | 135 | 114 | 114 | 114 | 114 |

## Timing, costs and scope

In the R431 experiment, all three local paths ran in shuffled order on each of 256 requests after 12 warmups. On an M4 Max on battery, Pro took **11.50 / 21.86 ms** at p50 / p95, the R431 selective experiment took **12.93 / 252.64 ms**, and the R431 full path took **157.81 / 412.57 ms**. This included the real fourth reader where eligible and excluded loading. The selective experiment did not meet its separate development calibration criterion. The R435 and R437 scores use replayed encoder outputs, so reusing the earlier times for either of them would be misleading.

The same 3,490 archived hosted requests per provider cost $0.099522 for Jev and $0.057458 for Ultra. Their recorded p50 / p95 times were 405.92 / 540.71 and 446.23 / 587.22 ms, including network and provider time. The local tests paid no per-request API fee. Local hardware, energy and hosting cost are unmeasured. The hosted results are from the [v400 comparison](releases/v400.md#matched-providers). The new study made zero additional metered calls.

The set heads trained on 4,389 existing decisions. We chose calibration and routing on 633 development decisions using grouped folds, keeping paired questions together. A separate transfer check covered 310 decisions and 31 pairs. We kept the original labels and benchmark roster fixed. The R431 extraction covered 4,153 distinct eligible menus and 16,526 option prompts, with aggregate results checked against the original Pro outputs. R435 and R437 replayed those scores through the same decoder. Reuse avoids redundant inference in offline analysis. It does not count toward a latency claim.
