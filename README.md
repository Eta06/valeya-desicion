# Valeya Desicion

Valeya chooses among 2–8 options supplied with each question. It reads multilingual text and returns structured decisions without generating tokens. Multiple questions can share a passage. A caller can enable empty answers and clarification, limit selections and inspect every supported option when the limit is exceeded.

**[v525 Expert](docs/releases/v525.md)** solves **3,005/4,412 (68.11%)** on the same text questions as v483, a gain of 106. It solves both questions on **405/922** requests, up 20. The new policy chooses when to use an extra reader. In a matched run on a warmed M4 Max, the observed median fell from 376 to 320 ms with a wide uncertainty interval. **p99 rose from 1.05 to 2.04 seconds.** This optional MLX extension needs v400 and separate Gemma and Inkling checkpoints. [Download](https://github.com/Eta06/valeya-desicion/releases/tag/v525) · [Chart](benchmarks/v525.svg) · [Türkçe grafik](benchmarks/v525-tr.svg) · [Manifest](benchmarks/v525-model-manifest.json) · [Scores and paired timings](benchmarks/v525-comparison.json)

**[v483 Expert](docs/releases/v483.md)** adds a local model for option descriptions. It solves **2,899/4,412 (65.71%)**, up 92 from v467, and both questions on **385/922** requests. Median latency on the same M4 Max run was 500.53 ms versus 436.25 ms for v467. Setup requires a separate 10.6 GB Inkling model. [Weights](https://github.com/Eta06/valeya-desicion/releases/tag/v483) · [Chart](benchmarks/v483.svg) · [Hashes](benchmarks/v483-model-manifest.json) · [Scores and latency](benchmarks/v483-comparison.json) · [Error audit](benchmarks/v483-diagnosis.json)

[**Which tasks cost Valeya the most correct answers?**](docs/coverage.md) On 192 decisions combining numerical passages and two required selections, v483 returned an empty answer 159 times. The report separates the overlapping groups, verifies the training labels and tests section order. [Chart](benchmarks/r521.svg) · [Evidence](benchmarks/r521-coverage.json)

[**When should Valeya use a second model?**](docs/reader-routing.md) R498 raised accuracy to 67.36% and cut the median from 503.58 to 356.19 ms on the same 256 requests. R509 reached 68.88% with a longer tail. Both missed a release requirement. [Chart](benchmarks/r509.svg) · [Samples and training counts](benchmarks/r509-routing.json)

[**Why do two-question requests account for most of the gap?**](docs/request-gaps.md) Of the 295 fewer correct decisions than Jev, 282 occur in two-question requests. We reversed and split 71 pairs and measured the effect of learning to distinguish the two questions. [Chart](benchmarks/r503.svg) · [Matched counts](benchmarks/r503-request-gaps.json)

**[v467 Expert](docs/releases/v467.md)** adds a whole-menu read on named choices. It solves **2,807/4,412 (63.62%)**, up 90 from v443, and both questions on **381/922** requests, up 32. The warmed median rose from 178.46 to 417.29 ms in the same M4 Max run. Use v400 for lower latency. [Weights](https://github.com/Eta06/valeya-desicion/releases/tag/v467) · [Chart](benchmarks/v467.svg) · [Verified files](benchmarks/v467-model-manifest.json) · [Scores and paired latency](benchmarks/v467-comparison.json)

**[v443 Expert](docs/releases/v443.md)** solves **2,717/4,412 (61.58%)** multi-select questions, up 168 from v431. It now reads descriptions for choices whose labels are absent from the text. On 256 warmed requests its median was 216.94 ms on an M4 Max with AC power. It uses the v400 parent and a separate Gemma checkpoint. [Download the extension](https://github.com/Eta06/valeya-desicion/releases/tag/v443) · [Chart](benchmarks/v443.svg) · [Weights and hashes](benchmarks/v443-model-manifest.json) · [Matched comparison](benchmarks/v443-comparison.json)

[**Local latency and accuracy**](docs/local-latency.md) · In a second run on the same 256 warmed requests, v443 took 180.5 ms at the median. R448 selective took 199.1 ms and gained 194 correct decisions on the full panel. Its p95 rose from the v443 baseline of 477.8 ms to 1,458.6 ms. [Chart](benchmarks/r461.svg) · [Paired timing samples](benchmarks/r461-timing.json)

[**Adding a local Inkling reader**](docs/inkling.md) · R448 reached **2,968/4,412 (67.27%)**. It gained 251 over v443 but lost four on contrast and stays experimental. See the [chart](benchmarks/r448.svg) and [results by task and language](benchmarks/r448-comparison.json). [Paired results for 23 language tags](docs/locale-gaps.md)

[**Why multi-select loses points**](docs/decision-errors.md) · v443 abstained on 860 questions with a supported answer. R456 recovered 105 decisions and lost 34 for a net gain of 71. It remains experimental after losing six on the contrast panel. [Chart](benchmarks/r456.svg) · [Data](benchmarks/r456-comparison.json)

**[Optional v431 Expert](docs/releases/v431.md)** · Expert solved **2,549 of 4,412** multi-select decisions and **333 of 922** question pairs. Its fourth reader raises the warmed median from 11.50 to 157.81 ms in a paired battery test. It requires MLX, v400 and a separate Gemma checkpoint. [Download the extension](https://github.com/Eta06/valeya-desicion/releases/tag/v431) · [Hashes](benchmarks/v431-model-manifest.json) · [Chart](benchmarks/v431.svg)

**[Download v400](https://github.com/Eta06/valeya-desicion/releases/tag/v400)** · [Installation and measurements](docs/releases/v400.md) · [Weight checksums](benchmarks/v400-model-manifest.json) · [Model card](docs/model-card.md)

Pro recovered **693 additional complete decisions** over v378 on 4,412 multi-select questions. On 922 requests with two questions, Pro got both right 203 times, up from 35. Flash got both right 185 times. Pro is the default. Flash uses fewer computations for eligible menus. The smaller [v378](docs/releases/v378.md) remains faster.

![Exact decisions, two-question results and latency for Valeya Pro, Flash, v378, d1.3 Ultra and Jev](benchmarks/v400.svg)

In a direct comparison on 4,412 decisions, **d1.3 Ultra scored 78.40%, Jev 1.14 scored 72.39% and Pro scored 49.43%**. Pro correctly requested missing information more often. Both services recovered far more complete positive sets. Median response time was 8.33 ms for Pro and 7.74 ms for Flash locally on MLX. The hosted figures include network time. [Full comparison and limits](docs/releases/v400.md#matched-providers)

[**Fixed panel · R431–R437**](docs/decision-recovery.md) · R437 reached **2,589/4,412 (58.68%)** and solved both questions on **347/922** requests. It gains 408 over Pro and trails Ultra by 870. The selective R435 variant needed 923 extra reads and scored 2,390. [Comparison chart](benchmarks/r431-r437.svg) · [Data](benchmarks/r431-r437.json)

[**How much depth helps?**](docs/layer-studies.md) · A [corrected 24-layer Qwen reader](docs/layer-studies.md#can-we-repair-the-shortcut) cut median time by **25.9%** on 192 training questions. Independent exact sets dropped from 80 to 77. We also tested repeating Valeya blocks and learning a feedback connection. [Matched chart](benchmarks/r427-r429.svg)

[**Small open models and compression**](docs/small-models.md) · We tested nine checkpoints on the same training questions, compared BF16 and 4-bit WePocket 4B and measured a local Flash correction on 4,412 decisions. The correction recovered five answers at a higher median. v400 remains the release.

<details>
<summary>Previous releases and experiments</summary>

**[Download v378](https://github.com/Eta06/valeya-desicion/releases/tag/v378)** · The optional higher-accuracy model scored **201/281** on the common archive, **241/353** on product and **122/127** on document menus. It gained 30 common decisions over v356. Its two-decision lead over d1.3 Ultra is within sampling uncertainty. The model still trails Ultra and Jev on the 160-question diagnostic. [Release and installation](docs/releases/v378.md) · [Weights manifest](benchmarks/v378-model-manifest.json) · [Results](benchmarks/v378-comparison.json)

**[Accuracy and speed R394–R398](docs/r394-r398.md)** · The compact reader preserved 83/160 difficult decisions at 7.96 ms median latency. R393 leads our multi-select comparison with 2,181/4,412. The report includes the mistakes each model makes when a request needs more information.

**[R393 confidence study](docs/r390-r393.md)** · We retained all 2,181 correct multi-select answers. Chosen-answer Brier error fell from 0.2460 to 0.2114 across 4,412 decisions. The report includes the harder panel where error increased.

**[Multi-select study R379–R387](docs/r379-r387.md)** · R387 returned 2,181 of 4,412 complete decisions, up from 1,488. On 160 difficult cases it scored 86, compared with Jev at 80 and Ultra at 94. Confidence, latency and a product regression keep it experimental.

**[Download v356](https://github.com/Eta06/valeya-desicion/releases/tag/v356)** · The smaller model matches 113 of 127 document menus, up from 103. The common archive improved from 167 to 171/281. Jev 1.14 scored 197 and d1.3 Ultra scored 199. [Paired results and latency](docs/releases/v356.md) · [Weights manifest](benchmarks/v356-model-manifest.json)

**[R374 research comparison](docs/r373-r374.md)** · Two optional readers reached **206/281** on the common archive, compared with d1.3 Ultra at 199 and Jev 1.14 at 197. The lead is concentrated in the natural text panel. Local p95 rose from 5.04 to 12.52 ms. [Scores and timing](benchmarks/r373-r374.svg)

**[Research results R368–R372](docs/r368-r372.md)** · A specialized reader scored 196/281 on the common archive. It changed only emotion decisions and required 1.11 GB of additional tensors. A second calibration raised correct empty responses on the separate emotion panel from 82 to 108 of 118. [Head-to-head chart](benchmarks/r368-r372.svg)

**[Batch independent requests](docs/r369-throughput.md)** · The current Python runner adds `predict_many` for existing weights. On an M4 Max, throughput rose from 340 to 587 requests/s on the Turkish panel. All seven panels preserved their decisions. [Throughput chart](benchmarks/r369-throughput.svg)

**[Option ranking and precision R362–R367](docs/r362-r367.md)** · We tested shared context, semantic correspondence, order sensitivity and float32 optimizations. No model change qualified.

**[Classification and paired training R357–R361](docs/r357-r361.md)** · R357 reached 181/281 on the common archive with an extra emotion encoder. R361 gained 53 correct multi-select answers and lost 66 correct rejections. [Speed and quality chart](benchmarks/r357-r361.svg)

**[Qwen experiments R351–R352](docs/r351-r352.md)** · A 2B encoder gained 80 correct answers on 460 indirect development tasks. It lost seven decisions on product. Adapting a smaller reranker also failed to improve the named menus.

**[Training experiments R347–R350](docs/r347-r350.md)** · We added 640 checked training decisions. R350 improved independent emotion selection by 40/384 and lost 12 product decisions. Those trials kept v339.

**[Faster inference on Apple silicon](docs/r348-mlx.md)** · Run v339 with `--device mlx`. Median Turkish latency fell from 5.824 ms to 2.486 ms on M4 Max. The two backends agreed on all decisions across four panels. [Latency chart](benchmarks/r348-speed.svg)

**[Jev and d1.3 Ultra comparison](docs/r341-r346.md)** · On the same 281 decisions, d1.3 Ultra scored 199, Jev 1.14 scored 197 and v339 scored 167. R346 improved multi-select accuracy on a separate diagnostic and missed the release criteria.

**[Download v339](https://github.com/Eta06/valeya-desicion/releases/tag/v339)** · Multi-select exact matches rose from 1,449 to **1,488 out of 4,412**. The new head keeps the original reader's requests for clarification and rejections. Turkish median latency rose from 5.130 to 5.185 ms. [Results by language and action](docs/releases/v339.md) · [Valeya and Bilge experiments](docs/r337-r340.md)

**[Download v327](https://github.com/Eta06/valeya-desicion/releases/tag/v327)** · On 3,680 named multi-select menus, confidence error fell from 0.422 to 0.259 with the same answers. The three affected product decisions had higher error. [Measurements and a Turkish failure case](docs/releases/v327.md)

**[R336 weight interpolation](docs/r336.md)** · Valeya scored 1,564/4,412 on multi-select questions and 281/608 on Turkish decisions. It still missed 112 more rejections than v327. [Bilge context study](docs/r335.md)

**[R334 evidence changes](docs/r334.md)** · Valeya gained 123 correct decisions on 4,412 archived multi-select questions but lost 148 correct rejections. [Accuracy chart](benchmarks/r334.svg) · [Full request timing](benchmarks/r334-interleaved.json)

**[R333 shorter menus](docs/r333.md)** · Valeya improved from 47 to 85 correct single matches out of 482 on a development probe, while correct rejections fell from 341 to 270.

**[R331 and R332 results](docs/r331-r332.md)** · R331 gained 117 exact answers on the multi-select archive with fewer correct rejections. R332 tested how readers respond to shorter menus.

**[R330 development results](docs/r330.md)** · Equal loss weights recovered six correct rejections for Valeya and 19 for Bilge. Both remain below their starting rejection counts.

**[R328 and R329 results](docs/r328-r329.md)** · The new Valeya reader gained 93 correct multi-select decisions and lost 139 correct rejections. Bilge used the same training examples. Both remain experimental.

**[Download v321](https://github.com/Eta06/valeya-desicion/releases/tag/v321)** · The optional `--clarification-fallback` improved complete TyDi pairs from 158 to 190 out of 252 and single-choice archive accuracy from 2,361 to 2,453 out of 3,504. Turkish results dropped from 273 to 270 out of 608. Defaults are unchanged. [Usage and latency](docs/releases/v321.md) · [R319–R321 experiments](docs/r319-r321.md)

**[R323–R326 experiments](docs/r323-r326.md)** · R326 gained 15 archived decisions and two Turkish decisions with similar median latency. The intervals include zero. The release stays at v321.

**[R322 training results](docs/r322.md)** · Both Valeya and Bilge used the same 480 new training decisions and replay data. We held out 120 new decisions for development. Valeya gained one archived decision and lost two TyDi pairs. That comparison retained v321.

**[Download v316](https://github.com/Eta06/valeya-desicion/releases/tag/v316)** for passage-based question and answer matching. On the 353-decision product panel, v316 scored **165** with default settings and **203** with `--single-evidence`. The previous scores under the same settings were 129 and 167. [Report and limitations](docs/releases/v316.md) · [Open model catalog](docs/open-model-inputs.md)

For single-choice extraction, [R313](docs/releases/policy-r313.md) remains optional because it makes more mistakes when the correct answer is missing. For questions that share an answer, try `--no-pair-contrast`. [Earlier fine-tuning results](docs/r314-r315.md)

**Answer removal check.** On 384 paired reading questions, v316 default abstained on both menus 382 times. With single evidence it solved both versions of 19 pairs. [R317 and R318](docs/r317-r318.md) tested two tuned backbones and a lightweight calibration step. The v321 fallback stays off on this panel because clarification is disabled.

**[R309 tool specialist](https://github.com/Eta06/valeya-desicion/releases/tag/tool-r309)** ranks supplied English replies for requests already known to require a tool. It scored 2,379/3,423 on the local When2Call panel. It can reject simple factual questions even when the correct answer is supplied. [Usage and limits](docs/releases/tool-r309.md)

</details>

## Capabilities

| Capability | Published status |
| --- | --- |
| Dynamic options and descriptions | Available, 2–8 options per question |
| v483 Expert | Optional semantic reader for described choices, with v467 on named choices. Requires an additional local Inkling runtime. [Installation](docs/releases/v483.md#run-locally) |
| v467 Expert | Optional Apple silicon profile. Adds a whole-menu read with one local Gemma checkpoint. Uses the v400 parent. [Setup and limits](docs/releases/v467.md) |
| v400 profiles | Pro adds a calibrated prior. Flash uses two readers and marks option names in the passage. Both run locally with the same bundle. |
| Multiple selection and caps | Available. A cap conflict includes the supported set before the cap. |
| Ask clarification and none of the above | Available as separate, opt-in outcomes. The runner returns `undetermined` if a predicted outcome is disabled and it has no supported decision. |
| Multiple questions in one request | Available for multiple-selection questions sharing one text input |
| Single choice | 2/48 by default on v312, v316, v321, v327, v339 and v356. The product score rises to 40/48 with single evidence and 44/48 with v321 clarification fallback. |
| Passage-based QA pairs | v356 checks how swapping two answers affects both questions. v378 checks ambiguous assignments with a second reader. It accepts explicit `Question? → answer` labels against the passage. |
| Emotion subsets | v378 recognizes explicit emotion menus in English, Spanish and Arabic with an empty option. [Vocabulary](valeya/extended_readers.py) |
| Generating a new option, phrasing a clarification, double verification | Planned |
| Tool selection and arguments | Tool names can be input options. [R309](docs/releases/tool-r309.md) also ranks proposed calls. Argument generation and execution remain separate. |
| Images, audio and video | Research track. The downloadable runner accepts text inputs. [Open model comparison and Mac media probe](docs/multimodal.md) |

The v400 multi-select panel covers 23 language tags with sample sizes from 1 to 906. The separate [Turkish comparison](docs/releases/v400.md) covers 608 decisions. Recent workflow panels used English, Turkish, Spanish, French, German, Indonesian, Portuguese, Dutch, Japanese, Simplified Chinese and Arabic. The v282 natural evaluation also covers Bengali, Finnish, Korean, Russian, Swahili and Telugu. These are tested language slices with variable accuracy. [Benchmark coverage](docs/benchmarks.md)

## Run locally

See [v483 Expert](docs/releases/v483.md#run-locally) for the additional semantic reader. Use [v467 Expert](docs/releases/v467.md#run-locally) for the contextual reader. The commands below use the lighter v400 bundle.

Install the runner with Python 3.11 or later and unzip a `valeya-v*-model.zip` file from [Releases](https://github.com/Eta06/valeya-desicion/releases).

```bash
python -m pip install .
valeya-desicion --bundle /path/to/unzipped-v400 --request examples/named-menu.json --profile pro --clarification-fallback
valeya-desicion --bundle /path/to/unzipped-v400 --request examples/named-menu.json --profile flash --clarification-fallback
valeya-desicion --bundle /path/to/unzipped-v356 --request examples/clarification-fallback.json --clarification-fallback
```

The runner fetches the pinned upstream model on first use. Use `--base-dir /path/to/pinned-model` with a checksum-matching local copy for offline use. Device selection is automatic, with explicit `--device mps`, `--device cpu` and `--device cuda` overrides. On Apple silicon, [the optional MLX backend](docs/r348-mlx.md) is available with `--device mlx`. A [long-running worker](docs/r348-mlx.md#long-running-workers) can also bound the cache of unused MLX buffers. Older checkpoints use candidate-state classification. With v283, `--decoder scalar` selects the scalar count head and `--decoder context` selects the contextual head.

The direct runner returns selected IDs, the active reader and model scores for the complete decision, abstention and clarification. Older versions report independent candidate support. Read [the model card](docs/model-card.md) before using these scores.

## Benchmarks

The [v483 comparison](docs/releases/v483.md#matched-results) and [v467 comparison](docs/releases/v467.md#matched-results) include 4,412 decisions on 3,490 shared requests across 23 locale tags. Turkish has a separate 608-decision panel. Group results by fixture to keep the denominators comparable.

On the common archive Pro and Flash scored **203/281**. The four-decision lead over d1.3 Ultra lies within sampling uncertainty. On the balanced 160-question diagnostic Ultra led with **94**, followed by Pro **86**, Flash **83**, Jev **80** and Laya **41**. The panels overlap. Each has its own task mix and denominator.

[Paired quality and confidence](benchmarks/v400-comparison.json) · [Hosted comparisons](benchmarks/v400-multiple-rivals.json) · [Latency by task](benchmarks/v400-latency.json) · [Throughput](benchmarks/v400-speed.json)

<details>
<summary>Historical charts and results</summary>

![Valeya v378 compared with the archived APIs and the smaller v356 checkpoint](benchmarks/v378.svg)

On the same 281 decisions, [v378](docs/releases/v378.md) improved the natural text subset from 133 to 163 of 209. Scores on the two other subsets stayed at 16 and 22 out of 36. Local p50 / p95 on an M4 Max with MLX rose from 2.91 / 4.85 ms to 3.44 / 11.23 ms. The paired tests used the clarification fallback. Retain v356 when minimal latency or download size matters.

![Shared archive and document scores for Valeya, Jev, d1.3 Ultra and other readers](benchmarks/r356.svg)

On [v356](docs/releases/v356.md), product accuracy rose to 211/353. Three over-limit sets and two selections were corrected and one rejection was lost. Accuracy on 608 Turkish decisions and the 4,412-question multi-select panel held steady. [Per-language results](benchmarks/r356-comparison.json) · [MLX](benchmarks/v356-speed-mlx.json) · [MPS](benchmarks/v356-speed-mps.json)

![v339 corrections and regressions by outcome and Turkish request timings](benchmarks/v339.svg)

On [v339](docs/releases/v339.md), accuracy on the multi-select archive is **33.7%**. Product accuracy held at 207/353. The two extra correct Turkish decisions are within sampling uncertainty. [Package verification](benchmarks/v339-verification.json) · [Speed](benchmarks/v339-speed.json)

![Multi-select performance and confidence](benchmarks/r327.svg)

The [v327 release](docs/releases/v327.md) carries forward v321 weights. The experimental Valeya reader gained 86 exact decisions on the multi-select archive, but it lost 159 correct rejections on that panel and one correct product decision. We kept those weights in research.

![Two matched reading diagnostics across six readers](benchmarks/r321-availability.svg)

The clarification fallback applies when both `ask_clarification` and `none_of_the_above` are enabled on a single-choice question. It includes single evidence. Use `--single-evidence` alone to keep the earlier policy. [Package replay](benchmarks/v321-verification.json) · [Language and tool results](benchmarks/r321-audit.json)

![Valeya v316 and earlier results on the same 353 decisions](benchmarks/v316.svg)

On the 305 multiple-selection decisions, exact matches rose from 127 to 163. The 608-decision Turkish archive had no matching pair menus. Results there remained 214 by default and 273 with single evidence enabled. V292 remains the general reference for tool choice. [v316 study](docs/releases/v316.md) · [v312 study](docs/releases/v312.md) · [Matched Laya results](benchmarks/v312-laya.json) · [Earlier backbone study](docs/paired-backbones.md)

### Earlier V284 comparison

![Exact decisions and p95 latency on the V284 Mac panel](benchmarks/v284-comparison.svg)

The chart compares identical inputs on Apple M4 Max. These are research workflow measurements, including the workflow router and single-question reviewer. The release runner packages the portable multiple-selection component. [Benchmark protocol and other models](docs/benchmarks.md) · [Valeya and Laya on matched Mac inputs](docs/laya-comparison-v292.md) · [Machine-readable measurements](benchmarks/mac-matched.json)

</details>

## Versions

| Version | Change | Artifacts |
| --- | --- | --- |
| v483 | Contextual decisions and a second model for described options | [Download](https://github.com/Eta06/valeya-desicion/releases/tag/v483) · [Report](docs/releases/v483.md) |
| v467 | Context and number of supported choices | [Download](https://github.com/Eta06/valeya-desicion/releases/tag/v467) · [Report](docs/releases/v467.md) |
| v443 | Descriptions and whole-set agreement | [Download](https://github.com/Eta06/valeya-desicion/releases/tag/v443) · [Report](docs/releases/v443.md) |
| v431 | First optional Gemma reader for named options | [Download](https://github.com/Eta06/valeya-desicion/releases/tag/v431) · [Report](docs/releases/v431.md) |
| v400 | Pro and Flash for text with multiple supported options | [Download](https://github.com/Eta06/valeya-desicion/releases/tag/v400) · [Report](docs/releases/v400.md) |
| v316 | Learned comparison of question and answer pairs | [Download](https://github.com/Eta06/valeya-desicion/releases/tag/v316) · [Report](docs/releases/v316.md) |
| R314 and R315 | Experimental backbone tuning and emotion classification | [Results](docs/r314-r315.md) |
| policy-r313 | Optional answer extraction for single choices | [Runner and measurements](docs/releases/policy-r313.md) |
| v312 | Direct scorer with named-option evidence and extractive QA | [Weights](https://github.com/Eta06/valeya-desicion/releases/tag/v312) · [Report](docs/releases/v312.md) |
| tool-r309 | Standalone English tool reply ranker, Python standard library | [Weights and runner](https://github.com/Eta06/valeya-desicion/releases/tag/tool-r309) · [Report](docs/releases/tool-r309.md) |
| v279 | Added direct candidate supervision and menu-intervention tests | [Weights](https://github.com/Eta06/valeya-desicion/releases/tag/v279) · [Report](docs/releases/v279.md) |
| v282 | Added natural multilingual multi-selection training | [Weights](https://github.com/Eta06/valeya-desicion/releases/tag/v282) · [Report](docs/releases/v282.md) |
| v283 | Added separate resolution and selection-count heads on v282 | [Weights](https://github.com/Eta06/valeya-desicion/releases/tag/v283) · [Report](docs/releases/v283.md) |
| v284 | Compared stock embedding alignment and a learned residual on evidence fragments | [Research release](https://github.com/Eta06/valeya-desicion/releases/tag/v284) · [Report](docs/releases/v284.md) |
| v285 | Trained a lightweight span verifier and tested an external multimodal baseline | [Research release](https://github.com/Eta06/valeya-desicion/releases/tag/v285) · [Report](docs/releases/v285.md) |
| v286 | Tested eight-language decision contrasts | [Report](docs/releases/v286.md) |
| v287 | Trained an exclusion veto for pending evidence | [Report](docs/releases/v287.md) |
| v288 | Continued candidate-state training on mixed evidence clauses | [Report](docs/releases/v288.md) |
| v289 | Compared state supervision and pairwise ranking on two-positive menus | [Report](docs/releases/v289.md) |
| v290 | Separated resolution and nonempty count while freezing option ranking | [Report](docs/releases/v290.md) |
| v291 | Packed the complete menu into one MiniLM encoder sequence | [Report](docs/releases/v291.md) |
| v292 | Continued packed-menu training with varied synthetic requests | [Report](docs/releases/v292.md) |
| v293 | Tested close candidate alternatives under fixed-count set training | [Report](docs/releases/v293.md) |
| v294 | Tested auxiliary option evidence on the packed encoder | [Report](docs/releases/v294.md) |
| v295 | Compared evidence-conditioned option features and uniform pooling | [Report](docs/releases/v295.md) |
| v296 | Trained a three-way option verdict head over evidence | [Report](docs/releases/v296.md) |
| v297 | Compared hosted decision models and tested Elephant 9B distillation | [Report](docs/releases/v297.md) |
| v298 | Measured multiple-selection resolution on aligned six-language triads | [Report](docs/releases/v298.md) |

[Research changelog](CHANGELOG.md) · [Model card](docs/model-card.md) · [Version reporting](docs/versioning.md)
