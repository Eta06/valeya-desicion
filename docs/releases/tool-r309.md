# R309 · English tool-reply ranker

13 December 2026 · Experimental CPU release · [Download the standalone bundle](https://github.com/Eta06/valeya-desicion/releases/tag/tool-r309)

**Use this scorer only after deciding that a request needs a tool.** It ranks the replies supplied by the caller. It can favor a proposed call, a request for more information or a statement that the available tools cannot help. It generates no text, fills no arguments and executes no functions. The multilingual workflow remains at V292.

## Run the bundle

Unzip the release and run these commands from the extracted folder with Python 3.11 or newer. The script uses the standard library and no network services.

```bash
python3 tool_choice.py valeya-tool-r309.json tool-choice.json
```

The example returns index 0, the proposed parcel lookup. Supply a string `query`, a list of named JSON schemas in `tools` and two to eight distinct reply strings in `options`. A tool proposal can be a JSON string with `name` and `arguments`. The four-choice format is the tested format. The script reports zero-based indices, raw scores and softmax weights. A tie returns null and all tied indices. The weights are uncalibrated. Keep permission and argument validation outside this scorer.

**Known failure** · A manual question asking how many minutes are in two hours included the correct answer, an inability to answer, a follow-up and an irrelevant call. The scorer chose the inability to answer with a normalized weight of 0.994. The test panel contains a direct reply among the choices but never as the correct answer. General factual questions, non-English requests, free-form instructions and other tool formats need separate validation.

## Matched tool results

![Tool choices and complete scenario families](../../benchmarks/r309-tools.svg)

All rows used the same [3,423 locally formatted When2Call questions](../../benchmarks/r306-r308-benchmark.json), including 1,295 families with two or three related variants. Each row ranks four replies. The two rightmost columns measure correctness over questions and complete families. The multilingual models use their own direct scorer. R309 trained separately on the same domain as this evaluation. These results do not establish performance across the full Artificial Analysis Decision Index.

| Scorer | Call / 1,295 | Ask / 833 | Cannot answer / 1,295 | All questions | Complete families |
| --- | ---: | ---: | ---: | ---: | ---: |
| V292 | 348 | 610 | 38 | 996 (29.1%) | 6 |
| R306 Valeya | **935** | 415 | 5 | 1,355 (39.6%) | 3 |
| R307 Bilge | 230 | 270 | 296 | 796 (23.3%) | 3 |
| R308 Valeya | 145 | **616** | 135 | 896 (26.2%) | 7 |
| R309 trained with replies alone | 332 | 395 | 383 | 1,110 (32.4%) | 22 |
| **R309 tool ranker** | 793 | 591 | **995** | **2,379 (69.5%)** | **498** |

R309 corrected 1,697 errors and introduced 314 relative to V292. The paired change was +40.4 percentage points, with a 95% bootstrap interval of +38.5 to +42.4, resampling 1,295 source families 5,000 times. It still recommended a call on 48 of 1,295 unsupported tasks and 139 of 833 tasks that required clarification. On 346 valid calls it asked for extra information. The local accuracy minus chosen-answer Brier score was 51.31 points. [Aggregate predictions and confusion counts](../../benchmarks/r309-tool-audit.json)

## Controls and timing

Giving the trained scorer a placeholder and no tools reduced correct decisions from 2,379 to 1,273. Pairing each menu with another request and tool list reduced that count to 1,299. Reversing every menu preserved all 3,423 score vectors after undoing the permutation. The portable implementation reproduced every winning index with zero ties. Maximum top-weight difference was below 3 × 10⁻¹⁶.

The standalone Python ranker took **0.233 ms median and 0.392 ms p95** over 3,423 single requests on an Apple M4 Max CPU after 16 warmups. The timer includes input validation, feature extraction, tree traversal and normalization on parsed inputs. It excludes startup, file decoding, network access and tool execution. The earlier scikit-learn path also parsed the benchmark wrapper and ran at 0.471 / 0.651 ms. The two timers have different boundaries. [Portable replay and checksums](../../benchmarks/r309-portable.json)

## Training and attribution

Source data by NVIDIA Corporation, [When2Call](https://huggingface.co/datasets/nvidia/When2Call/tree/0582f7749df63a96fdc3070932e83e72396ace53), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered and reformatted the preference pairs into candidate-level examples. From 9,000 original training pairs we excluded 2 reserved requests, 94 pairs sharing a normalized tool name with the original test split, and 693 duplicate normalized requests. We fitted 7,166 pairs and reserved 1,045 for validation. Exact matching does not rule out all semantic overlap. The separate paired validation score was 991/1,045 with context and 787/1,045 without context. Ties were counted as errors.

For evaluation we used the project's pinned reconstruction, removing 229 request-for-information records from the 3,652 source questions and shuffling each four-option menu. The test is public and has been inspected in earlier cycles. Previous failure patterns motivated this specialist. Test labels never enter the scoring function. No raw dataset or example from the source corpus is bundled.

The ranker uses 120 gradient-boosted trees and 31 numeric features describing lexical overlap, schema compatibility, argument coverage and answer style. These cues can break under paraphrase. The 57,534-byte JSON holds numeric thresholds and values. SHA-256 is `fbcc95cc7f03a9b1b8f7e39d9d47f45b9bca02d3914f7307502fb41478d44b45`.

[Multilingual study](../option-studies.md) · [Scorer](../../tools/tool_choice.py) · [Example input](../../examples/tool-choice.json)
