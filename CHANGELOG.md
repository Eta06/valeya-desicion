# Research changelog

Each result below belongs to the named experiment's panel. See [matched Mac data](benchmarks/mac-matched.json) for same-panel comparisons.

| Experiment | Change and outcome |
| --- | --- |
| v525 | Use agreement and estimated score changes to choose an extra reader. Gained 106 decisions over v483 with 20 more exact pairs. Lower observed median, longer p95 and p99. [Results and installation](docs/releases/v525.md) · [Weights](https://github.com/Eta06/valeya-desicion/releases/tag/v525) |
| v483 | Added a local Inkling reader for descriptions. Gained 92 decisions over v467. [Report](docs/releases/v483.md) |
| v467 | Added a second Gemma read with full menu context. Gained 90 decisions over v443. [Report](docs/releases/v467.md) |
| R448 and R456 | R448 used local Inkling scores to gain 251 exact answers over v443. The smaller R456 approximation gained 71. Both lost ground on contrast. [Full comparison](docs/inkling.md) · [Error analysis](docs/decision-errors.md) |
| v443 | Read option descriptions with a second pair of heads, combined named choices using member agreement and mapped both input tables. On 4,412 common decisions, 258 gains and 90 losses against v431. [Report](docs/releases/v443.md) · [Download](https://github.com/Eta06/valeya-desicion/releases/tag/v443) |
| v431 | Added an optional local Expert extension. It gained 368 multi-select decisions over Pro at higher latency. The ZIP contains only Valeya heads, statistics, calibration and notices. [Setup and measurements](docs/releases/v431.md) · [Extension](https://github.com/Eta06/valeya-desicion/releases/tag/v431) |
| R431–R437 | Recovered 408 complete answers over Pro at a higher compute cost. The fourth reader improved Turkish and multi-question results, with 13 fewer correct clarification decisions than Pro. [Full results](docs/decision-recovery.md) · [Chart](benchmarks/r431-r437.svg) |
| v400 | Released Pro and Flash for dynamic text menus. Pro recovered 885 and lost 192 decisions compared with v378, for a net 693 on 4,412. Both answers matched on 203 of 922 double-question requests, up from 35. Pro lost one product decision and costs more time than v378. [Report](docs/releases/v400.md) · [Weights](https://github.com/Eta06/valeya-desicion/releases/tag/v400) |
| v378 | Added two optional readers. The packaged model recovered 30 more common decisions and nine more document menus. [Results and trade-offs](docs/releases/v378.md) |
| R375–R377 | Tested 160 new training cases in five folds and trained a separate emotion reader using the Cardiff NLP topic checkpoint. [Ablations](benchmarks/v378-comparison.json) |
| R373–R374 | Reached 206/281 in research with a document reader and a separate social encoder. [Report](docs/r373-r374.md) |
| R368–R372 | Improved explicit emotion sets and calibrated the empty outcome. [Quality](docs/r368-r372.md) · [Batch throughput](docs/r369-throughput.md) |
| R362–R367 | Compared fast readers and measured precision on unmodified inputs. [Report](docs/r362-r367.md) |
| R357–R361 | Tested named and indirect membership, including larger option sets. [Report](docs/r357-r361.md) |
| v356 | Learned document assignment scores, recovering ten additional document menus. [Release](docs/releases/v356.md) |
| R351–R352 | Compared frozen and tuned causal readers. [Report](docs/r351-r352.md) |
| R349–R350 | Tested a separate size predictor and trained four encoder blocks to recognize indirect descriptions. Product rejections declined. [Report](docs/r347-r350.md) |
| R348 runtime | Added an optional MLX encoder for direct text bundles. Median latency improved by 2.01–2.34× with v339. [Setup and results](docs/r348-mlx.md) |
| R347 | Added 640 training decisions across 20 languages. Exact development answers rose from 203 to 206. [Report](docs/r347-r350.md) |
| R341–R346 | Fine-tuned the encoder on larger sets. R346 scored 68/160, behind Jev at 80 and Ultra at 94. Retained v339. [Study](docs/r341-r346.md) |
| R340 | Updated both backbones on the same 1,905 examples. Old-source rejections declined in both families. [Measurements](docs/r337-r340.md#r340-training) |
| v339 | Reused one encoder for two decision heads. Gained 39 exact multi-select matches and kept all correct abstentions. [Release](docs/releases/v339.md) |
| R337–R338 | Compared two ways to protect previous rejections. The two-suffix model took 7.315 ms at the Turkish median. [Comparison](docs/r337-r340.md) |
| R336 | Blended trained and starting weights in a single reader. Valeya recovered 36 net rejections relative to R334 and lost one product decision. [Results](docs/r336.md) |
| R335 | Restored all 110 truncated Bilge passages. The longer inputs added latency without a net gain in correct answers. [Four-way comparison](docs/r335.md) |
| R334 | Trained both readers on matched evidence changes across 20 languages. The archive improved overall, but rejection and confidence errors prevented release. [Paired results](docs/r334.md) |
| R333 | Trained both encoders on shorter inputs and traced false selections to their original menus. [Findings](docs/r333.md) |
| R331–R332 | Checked eligible checkpoints before selection and measured how removing options changes decisions. [Paired results and chart](docs/r331-r332.md) |
| R330 | Tested equal loss weights for empty and nonempty answers. Both models missed the required number of correct rejections. [Development results](docs/r330.md) |
| R328–R329 | Compared two tuned encoders and checked which types of decisions changed. Correct rejections fell even as overall accuracy rose. [Results](docs/r328-r329.md) |
| v327 | Lowered chosen-answer Brier error on named Turkish and multilingual menus. Exact answers stayed the same. [Confidence, timing and trade-offs](docs/releases/v327.md) |
| R323–R326 | Compared passage matching and three methods for distinguishing missing information from missing options. [Results and release decision](docs/r323-r326.md) |
| R322 | Trained both readers on matched contrast families. Valeya changed by +1 archive, −1 Turkish and −2 TyDi pairs. [Data, timings and limitations](docs/r322.md) |
| v321 | Added opt-in clarification fallback. It gained 32 complete TyDi pairs and 92 archived decisions, losing three Turkish decisions. [Release](docs/releases/v321.md) · [R319–R321 study](docs/r319-r321.md) |
| R317 and R318 | R317 Valeya reached 207/353 with span extraction first but dropped to 185/384 on answer removal. A new control checks both versions of each question. v316 remains the release. [Study](docs/r317-r318.md) |
| v316 | Paired answer matching gained 36/353 with both single-choice settings. [Report](docs/releases/v316.md) |
| R314 and R315 | Tested matched Valeya and Bilge tuning, plus an emotion classifier. Both studies showed regressions. [Details](docs/r314-r315.md) |
| policy-r313 | Added optional single-answer extraction to v312. Single-choice accuracy rose from 2/48 to 40/48. Correct abstentions on the answer-removal check fell from 382/384 to 337/384. [Report](docs/releases/policy-r313.md) |
| v312 | Published the direct text scorer. The extracted bundle reproduced 961/961 decisions. Product accuracy rose from 106 to 129 out of 353 versus V292 direct. Tool choice fell from 996 to 830 out of 3,423. [Report](docs/releases/v312.md) |
| R310–R311 | Fine-tuned both bodies on annotated evidence. Turkish archive gains for Valeya. The lexical QA reader lowered Valeya product accuracy. [Results](docs/releases/v312.md#training-and-validation) |
| tool-r309 | Separate English tool ranker. 2,379/3,423 on a local When2Call reconstruction. The portable model reproduced all winning indices. [Report](docs/releases/tool-r309.md) |
| R306–R308 | R308 scored 156/353 on product but slipped on positive sets in the archive. V292 stays the reference. [Study](docs/option-studies.md) |
| R302–R304 | Fine-tuned Valeya and Bilge on a shared 10,005-example split. R304 improved clarification from 13 to 18 out of 26. Exact selected sets fell from 66 to 64 out of 201. The release stays unchanged. [Study](docs/paired-backbones.md) |
| v298 | Six-language triads expose 1/6 clarification on fresh multi-selection. Additional resolution loss ties the matched control on that fixture and reaches 70/209 on the natural replay. [Report](docs/releases/v298.md) |
| v297 | On the same hard labels, adding Elephant option probabilities ties the control on both product panels and moves natural exactness from 66/209 to 65/209. [Report](docs/releases/v297.md) |
| v296 | Tested direct evidence verdicts. With supplied evidence, mixed training improves from 71/115 to 84/115 option labels and from 7/23 to 8/23 complete decisions. [Report](docs/releases/v296.md) |
| v295 | Fused option-specific evidence into the set head. It ties uniform passage pooling at 19/36 on fresh requests. The annotated-span intervention does not lift the earlier panel. [Report](docs/releases/v295.md) |
| v294 | Matched option-evidence gradient test. Both fast arms produce the same decisions across 317 fresh and replay questions. [Report](docs/releases/v294.md) |
| v293 | Compared matched close-option training. Both fast arms score 17/36 on fresh requests, while the new data arm ranks 2/12 exact sets with known count versus 1/12. [Report](docs/releases/v293.md) |
| v292 | Compared synthetic requests with matched ordinary replay. The authored arm rises from 18/36 to 22/36 on fresh product requests and from 56/209 to 70/209 on natural replay. [Report](docs/releases/v292.md) |
| v291 | Encoded an entire candidate menu at once. Matched V257 at 46/209 on the natural replay with warm p95 6.26 ms. Scored 13/36 on the new operational panel. [Report](docs/releases/v291.md) |
| v290 | Split resolution and positive count. Contextual count and a selective NOTA gate reach 51/209 on natural replay and show no gain over V257 on fresh product requests. [Report](docs/releases/v290.md) |
| v289 | Matched two-positive training yields 19/36 with state loss and 18/36 with pairwise loss. Pairwise raises natural NOTA and reduces exact selected sets. [Report](docs/releases/v289.md) |
| v288 | Continued candidate-state training with mixed clauses. Fresh exactness improves from 11/36 to 15/36 over the matched V282 readout, with weaker known-count ranking. [Report](docs/releases/v288.md) |
| v287 | Fit a parent-aware exclusion veto. It repairs one false clarification on 30 new decisions. V257 remains ahead on that panel. [Report](docs/releases/v287.md) |
| v286 | Eight-language contrast panel. V257 scores 32/48 versus original pooled-v4 at 16/48. Expanding the pending guard introduces two false clarifications across fresh and replay panels. [Report](docs/releases/v286.md) |
| v285 | Trained a MiniLM span verifier. Its calibrated gate adds no changes to the V284 replay. Verified local media execution with external d1-omni-600M. |
| v284 | Stock evidence-fragment alignment reaches 29/39 against 25/39 for V257 on action alignment. Its warm p95 is 86.29 ms. The learned projection does not improve the fresh panel. |
| v283 | Separate count and resolution heads improve the natural V282 replay from 26/209 to 54/209. The contextual arm scores 19/39 on the new variable-count panel. |
| v282 | 2,578 generated menus over SemEval and TyDi annotations. Known-count ranking improves from 46/168 to 60/168. End-to-end exactness is 26/209. |
| v281 | Compared hard labels with an additional teacher ranking loss on the same pilot. Both score 19/39 on fresh operational requests. |
| v280 | Gemma E2B ranks 14/22 nonempty sets correctly given the true count on the V279 fixture. The source-checked pilot retains 71 training questions in eight languages. |
| v279 | Candidate-state supervision reaches 29/52 on fresh menu interventions. Auxiliary fragment supervision yields 27/52. |
| v278 | Question-relative time scope raises V275 from 26/66 to 32/66 on matched passages. Batching removes repeated forwards on shared requests. |
| v277 | Pending relevance veto repairs a prior Indonesian clarification error and introduces a new Arabic cap error. Both the veto and V257 score 17/39 on the new panel. |
| v276 | Automatic phrase extraction with V275 fallback yields 27/39 on the fresh panel. It improves some nonempty sets and regresses on the older roster panel. |
| v275 | Manual paraphrase triplets with a count head yield 27/39 on the fresh panel. Exact nonempty sets still need stronger grounding. |
