# Why Valeya misses decisions with multiple criteria

Valeya v483 answered **2,899 of 4,412 decisions (65.71%)** correctly. Two overlapping groups account for most of its gap to the hosted models. One contains records with at least two different numbers. The other contains two questions about one record where each needs a nonempty selection within its limit. The two groups together cover **1,194 distinct decisions**. They include 192 decisions that meet both conditions.

![Exact accuracy in four non-overlapping groups and contribution to the gap](../benchmarks/r521.svg)

[Aggregate data](../benchmarks/r521-coverage.json) · [Original scores](../benchmarks/v483-comparison.json) · [One and two questions](request-gaps.md) · [Runtime and model variants](reader-routing.md)

## How much does each group contribute?

The table uses the original internal multi-select tasks and archived predictions from Jev 1.14 and d1.3 Ultra. Every row counts correct decisions. Each decision needs the correct action and the full set of option IDs, including all supported choices for a limit conflict. A passage can contribute one or two decisions. The two experiments are unpublished model candidates. The version available for download remains v483.

| Questions in the passage | Two or more distinct numbers | Decisions | v483 | R509 | R477 full | Jev 1.14 | d1.3 Ultra |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Both need a selection within the limit | Yes | 192 | 6 | 8 | 9 | 98 | 142 |
| Both need a selection within the limit | No | 410 | 238 | 274 | 276 | 390 | 384 |
| Other pair | Yes | 190 | 38 | 38 | 39 | 66 | 127 |
| Other pair | No | 1,052 | 789 | 803 | 813 | 799 | 888 |
| Single question | Yes | 402 | 163 | 174 | 175 | 259 | 281 |
| Single question | No | 2,166 | 1,665 | 1,742 | 1,748 | 1,582 | 1,637 |
| **All** | | **4,412** | **2,899** | **3,039** | **3,060** | **3,194** | **3,459** |

On the 1,194 decisions meeting either condition, v483 trails Jev by **368** and Ultra by **489**. On the remaining 3,218, it leads Jev by **73** and trails Ultra by **71**. Combining both parts gives the observed deficits of 295 and 560. A complete pass with the larger reader raised the score in the 192-decision intersection from 6 to 9.

The number flag counts distinct decimal digit runs in the passage after Unicode NFKC normalization, decimal digit conversion and removal of leading zeros. A date, an identifier or a measurement can trigger it. Written-out numbers are missed. Selection status comes from the reference answers, so this grouping can only be used for diagnosis. These groups were identified after inspecting the results. They do not measure an independent arithmetic benchmark or demonstrate that a digit itself causes a miss. None of these labels, file names or rules are used at inference.

## Is the scoring rule too strict?

On the **192** hardest decisions above, v483 said no option applied **159** times and requested clarification **17** times. It made **16** nonempty decisions. In 15 it found at least one correct option and in six it got everything right. Even generous partial credit leaves a large gap.

| Metric on the original tasks | v483 | R509 | R477 full | Jev | Ultra |
|:---|---:|---:|---:|---:|---:|
| Exact action and set, out of 4,412 | 2,899 | 3,039 | 3,060 | 3,194 | 3,459 |
| Correct action alone, out of 4,412 | 3,128 | 3,194 | 3,216 | 3,333 | 3,488 |
| At least one right choice, out of 2,628 nonempty targets | 1,845 | 1,885 | 1,898 | 2,574 | 2,428 |
| Mean set overlap on nonempty targets | 65.15% | 68.04% | 68.52% | 93.71% | 91.13% |

Mean overlap is the average size of the intersection divided by the size of the union for each reference set with at least one answer. A clarification or empty prediction receives zero on those cases. For a selection conflict, both sides use the full set before applying the limit. These secondary metrics help explain the mistakes. The release metric remains exact accuracy.

Across all 2,628 nonempty targets, v483 declined to select **772** times, chose too few options **115** times, chose too many **167** times and missed the correct set or action at the right size **23** times. Of the 1,574 occasions where the model selected the correct number, 1,551 were fully correct. That conditional ratio describes easier responses selected by the model. Providing a count would not guarantee the same success rate on the rest.

## How much relevant training did the model see?

The 21 indexed synthetic files contain 14,294 training decisions and 576 development decisions. The 10,152 training decisions in requests where every question permits multiple selections include **320 in pairs (3.15%)**. On this evaluation **1,844 of 4,412 (41.80%)** decisions come in pairs. Inventory counts describe available candidates. Individual model components train on different subsets with different sampling weights.

The 160 multi-select training pairs had **zero** cases with two ordinary within-limit selection actions. The evaluation contains 301 such requests from 63 source files. There is a subtlety in how the model learns from a limit conflict. An adapter can learn which options are supported even when their number exceeds the limit. We checked each of the 320 encoded targets against its original option IDs, including the sets before the limit was applied.

| Pairs with the same menu in the training capture | Fitting split | Reserved control |
|:---|---:|---:|
| Requests | 129 | 31 |
| Both targets have supported choices, including limit conflicts | 20 | 5 |
| Both targets have exactly one supported choice | 0 | 0 |
| Both targets have supported choices and the passage contains two distinct numbers | 7 | 0 |
| Both targets have identical answers | 0 | 0 |

On the main panel, 34 requests need one supported choice in each answer. v483 got 10 of those 68 decisions right, compared with 37 for Jev and 58 for Ultra. The limited support in these training captures gives a concrete sampling priority. Establishing causality requires new training runs that change the mixture and keep the evaluation fixed.

## Does the order of information matter?

A previous [question isolation study](request-gaps.md) changed the order of the **questions** and got the same 142 decisions. We separately changed the order of the **passage sections**. We took all 24 original two-question passages with two explicit headings where each question referred literally to a different heading. We ran the downloaded v483 weights locally and checked that every original prediction matched its saved action.

| Input treatment | Changed decisions | Exact out of 48 | Gained | Lost | Both right out of 24 |
|:---|---:|---:|---:|---:|---:|
| Original | 0 | 6 | 0 | 0 | 0 |
| Swap the two sections | 20 | 5 | 4 | 5 | 0 |
| Supply the matching section alone | 13 | 11 | 5 | 0 | 1 |
| Supply the matching section twice | 21 | 15 | 10 | 1 | 3 |

There is sensitivity to section order in this small family of passages. One example gives different measurement limits for two workstations. The original v483 output picks neither candidate group, even though two supports qualify at the first station and one at the second. Showing a section by itself can remove a cross-reference. Repetition can change emphasis. All altered inputs are exploratory probes scored against the originals, excluded from release and comparison scores.

## What did we try?

R514 read the active question first, retained the full passage and highlighted a relevant excerpt. R518 trained a linear correction directly on the same frozen 2,560-dimensional representations. Both used grouped development folds and the previously reserved control, with policies frozen before transfer. On 372 control decisions R514 moved v483 from 180 to 180 and R518 from 180 to 181. The latter lost one correct nonempty decision. With the R498 parent the counts moved from 201 to 200 and 201 to 201. Neither passed the predeclared transfer checks. Neither was run on the main panel. No weight release or paid API calls resulted.

## Uncertainty and reproduction

The archive contains 3,490 distinct normalized passages from 286 source files. Related templates can occur in several files. In the intersection, 92 of 96 passages use English, Spanish, French or Indonesian and the 96 passages come from 15 files. The raw gap on the remaining 3,218 decisions is +2.27 percentage points over Jev. A 95% paired bootstrap interval runs from +0.40 to +4.17 points when sampling requests and from −0.64 to +5.11 when keeping entire source files together. The apparent lead is sensitive to grouping. These are descriptive intervals from 20,000 resamples for each procedure, with no adjustment for exploratory group selection. Scores are internal and separate from the Artificial Analysis Decision Index.

The aggregate file includes request-level and source-level intervals, complete counts and transfer checks. It excludes prompts, model credentials, user records, raw API responses and training examples. Rebuild the chart and verify the arithmetic with

```sh
python tools/render_coverage.py
python -m unittest discover -s tests -p test_coverage_report.py
```
