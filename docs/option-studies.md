# Valeya and Bilge · Option scoring experiments

13 December 2026 · R306–R308 · Text only

**V292 remains the general workflow reference.** R308 answered six more product questions and seventeen more Turkish archive questions correctly. Its product gain remains uncertain, and it lost ground on exact set selection in the wider archive. [R309](releases/tool-r309.md) is a separate English tool specialist.

## Product workflow

The same single-choice reviewer answered 45/48 correctly in every workflow. The multiple-selection component changed. Each question requires the correct status and the full supported set, including the set before applying a cap. Whole requests require every answer to be correct.

| Workflow | Product / 353 | Requests / 305 | Multi-question / 48 | Turkish / 608 | p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| V292 | 150 | 105 | 13 | 252 | 5.71 / 24.90 |
| [R304](paired-backbones.md) | 153 | 108 | 17 | 272 | 5.71 / 24.48 |
| R306 | 126 | 81 | 8 | 270 | 6.86 / 25.31 |
| R308 | **156** | **111** | **17** | 269 | 5.70 / 24.44 |

R308 gained 14 correct answers and lost 8 against V292. Resampling whole requests 5,000 times gave a 95% interval of −0.86 to +4.26 percentage points on product and +0.82 to +4.77 on the Turkish archive. The archive includes historical development work. Both panels have been inspected repeatedly. Product latency uses the Apple M4 Max with MPS, 16 warmups, two shuffled passes and GPU synchronization per request.

| Outcome | V292 | R306 | R308 |
| --- | ---: | ---: | ---: |
| Exact selected set | 66/201 | 64/201 | 67/201 |
| None of the above | 61/67 | 47/67 | 60/67 |
| Needs clarification | 13/26 | 9/26 | 18/26 |
| Cap conflict with exact supported set | 10/59 | 6/59 | 11/59 |

## Direct inference

Each model answered every question from its own encoder and decision head. None of the four solved all questions in any of the 48 multi-question product requests. The auxiliary workflow substantially affects the result.

| Direct scorer | Product / 353 | Turkish / 608 | Belebele / 384 | Correct option removed / 384 | Product p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| V292 | 106 | 152 | 88 | 313 | 5.19 / 6.91 |
| R306 Valeya | 86 | 190 | 96 | 380 | 6.61 / 8.18 |
| R307 Bilge | 49 | 135 | 92 | 382 | 61.28 / 108.90 |
| R308 Valeya | 111 | 174 | 89 | 373 | 5.24 / 6.90 |

The removed-answer variant reuses the same passages and always expects abstention. An always-abstain rule would score 384. On the [tool panel](releases/tool-r309.md), R306 did best among these four direct models, but chose a call for 731 of 1,295 unsupported requests. Clipping affected 3,053 of its 3,423 menus and 3,119 V292 menus. Removing the request and tools left R306 at 729/3,423 and V292 at 1,040/3,423. Swapping in an unrelated request and schema gave 848 and 970 respectively.

## What changed

R306 and R307 used the same 10,005 base examples, the same ordered batches for four epochs and 731 multiple-selection development examples. The 5,600 balanced rows cover 20 languages × 10 domains × 7 decision types × 4 examples. The remaining 4,405 are earlier training examples. No new API generation was required for these runs. Development exactness selected each checkpoint, breaking ties with negative log likelihood.

| Trial | Encoder change | Updated body parameters | Development hits by epoch | Original → tuned body with the same learned head |
| --- | --- | ---: | --- | --- |
| R306 | Independent option pairs, last three MiniLM NLI blocks | 5,323,392 | 188, 230, **275**, 265 | 82 → 275 |
| R307 | Bilge attention output, feed-forward down projection and norms, plus token coverage | 20,975,616 | 126, 160, 148, **161** | 157 → 161 |
| R308 | V292 last two MiniLM blocks, ranking loss and reduced training menus | 3,548,928 | **278**, 273, 268 | 274 → 278 |

R308 followed the original R304 example order. Each epoch added 3,881 alternate views of existing multiple-selection examples, removing one option and projecting the supported IDs onto the remaining options. Pending cases and API-generated rows were excluded from this augmentation. The retained candidate's accuracy on 3,016 [development deletions](../benchmarks/r308-stability.json) was 953 correct, versus 944 for R304 and 961 for V292. These views have no independent sample weight.

## Wider archive

A [retrospective direct comparison](../benchmarks/r308-archive.json) used 4,412 multiple-selection decisions from 3,490 distinct normalized passages across 23 locale labels. We scanned 313 archived lists, kept eligible examples from 286 and excluded text shared with current training, development and the principal panels. Older data lineage and semantically similar templates can still overlap. These are historical probes.

| Direct scorer | Selected / 2,190 | None / 735 | Clarify / 1,049 | Cap / 438 | Total / 4,412 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V292 | 83 | 336 | 556 | 18 | 993 |
| R304 | 48 | 383 | 702 | 19 | 1,152 |
| R308 | 27 | 391 | 715 | 24 | 1,157 |

R308 gained 159 clarification decisions and 55 correct abstentions but lost 56 exact selected sets. The next general model must recover positive sets without erasing those clarification gains.

[Full metrics, locale counts and checkpoint digests](../benchmarks/r306-r308-benchmark.json) · [Previous matched study](paired-backbones.md)
