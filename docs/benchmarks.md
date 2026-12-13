# Benchmark protocol

[v356](releases/v356.md) evaluates ten existing panels. An optional clarification fallback is enabled for the main comparisons. We replayed the model ZIP through the public runner and compared the decisions with the original experiment. Seven panels have interleaved request timing on [MPS](../benchmarks/v356-speed-mps.json) and [MLX](../benchmarks/v356-speed-mlx.json). The shared-answer check with additional alternatives measures positive-set recall. The common archive and product panel overlap. [Exact counts](../benchmarks/r356-comparison.json) · [Replay](../benchmarks/v356-local-cpu.json)

[v339](releases/v339.md) uses three interleaved passes on warmed models. We compare exact decision changes on the full panels and chosen-answer Brier on the named-menu subset. Confidence intervals use 5,000 paired resamples by request on the multi-select archive and by normalized passage for Turkish. [Release checks](../benchmarks/r337-gates.json) · [Three-pass timing](../benchmarks/v339-speed.json) · [R337–R340 experiments](r337-r340.md)

[R323–R326](r323-r326.md) compare clarification and rejection errors. [R326 matched timing](../benchmarks/r326-interleaved.json)

[R322 compared both updated backbones](r322.md) with V292 and v321 on fixed panels. [Aggregate results](../benchmarks/r322-benchmark.json) · [Warm request timings](../benchmarks/r322-interleaved.json)

[R319 through v321](r319-r321.md) compare answer removal, tool roles and per-language accuracy. The [v321 package check](releases/v321.md) replayed 6,891 decisions across three settings. [Warm latency](../benchmarks/v321-speed.json) · [Archive by language](../benchmarks/r321-audit.json)

[R317 and R318](r317-r318.md) compare two tuned single-choice readers and a calibration change. The [matched removal check](../benchmarks/r317-matched-removal.json) holds the three-option menu size and abstention permissions fixed across both versions of each reading question. It reuses existing questions and is excluded from the unique question count.

[v316](releases/v316.md) updates the v312 question and answer pair scorer. Use the independent scoring option when several questions share one answer. [Measurements](../benchmarks/r316-benchmark.json)

The [v316 release check](releases/v316.md#release-download-check) ran two timed passes with randomized model order on every request. [Latency and errors by expected outcome](../benchmarks/r316-interleaved.json) · [Download verification](../benchmarks/r316-release.json)

The [V312 report](releases/v312.md) compares direct and reviewed workflows on 353 product questions and 608 Turkish archive questions. The [Laya comparison](../benchmarks/v312-laya.json) rechecks all 353 product decisions against stored fixture hashes and expected answers. The [portable replay](../benchmarks/v312-portable.json) includes independent reading and tool-choice results.

The matched Mac runs use the same held-out requests for each method in a panel. The scorer requires the exact status and selected set, plus the exact pre-cap set when it is annotated. Timings are end to end for the named workflow, after warm-up, with three measured passes. Laya runs through a text workflow adapter; its multiple-selection mode combines one status question and per-option membership questions. Local runtimes and API leaderboard measurements have different costs and latencies.

The [JSON snapshot](../benchmarks/mac-matched.json) records the fixture SHA-256, sample counts and p50/p95 per arm. A percentage on one panel describes that panel. Compare methods on the same panel.

| Same-panel Mac comparison | Method | Exact | Warm p50 / p95 |
| --- | --- | ---: | ---: |
| V284 action alignment, mixed text requests | V284 stock fragment alignment | 29/39 | 22.57 / 86.29 ms |
| V284 action alignment, mixed text requests | Laya multilingual | 15/39 | 26.33 / 35.64 ms |
| V282 natural multi-selection | V282 candidate ranker | 26/209 | 6.35 / 7.83 ms |
| V282 natural multi-selection | Laya multilingual | 29/209 | 58.02 / 117.59 ms |
| V252 known-answer singles, clarification disabled | DecisionAI V249 | 45/50 | 5.36 / 7.49 ms |
| V252 known-answer singles, clarification disabled | OneJev 1.6 0.8B INT8, four-thread CPU | 32/50 | 81.15 / 100.40 ms |
| V252 known-answer singles, clarification disabled | Laya multilingual 0.3.6, MPS | 28/50 | 12.50 / 15.65 ms |
| V274 encoder transfer, mixed text requests | Horizon mean pooling | 23/39 | 13.67 / 31.09 ms |
| V274 encoder transfer, mixed text requests | XLM-R, tuned top two layers | 17/39 | 12.00 / 28.86 ms |
| V274 encoder transfer, mixed text requests | D1 Omni q8 ONNX, four-thread CPU | 17/39 | 320.50 / 462.91 ms |
| V274 encoder transfer, mixed text requests | Laya multilingual | 16/39 | 25.22 / 31.33 ms |

The V252 questions are related menu variants. V274 includes different backbones and runtime choices, so its timings compare full measured configurations.

## Language coverage

- The V284 action-alignment panel has 33 requests in `ar, de, en, es, fr, id, ja, nl, pt, tr, zh`. Six of the 39 decisions are independent sibling questions.
- The V282 natural panel has 209 cases across `ar, bn, en, es, fi, id, ko, ru, sw, te`. Its pieces are the official SemEval test split and document-family-held-out TyDi examples from the upstream training archive.
- Visual decision and computer-use tests are future tracks. Relevant external suites include [ImageJevBench](https://benchmarkheaven.com/image-jev-bench), [HakemBench](https://arxiv.org/abs/2610.02293), [When2Call](https://github.com/NVIDIA/When2Call) and [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html).
