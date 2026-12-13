# R313 · Optional single-choice evidence

13 December 2026 · [V312 weights](https://github.com/Eta06/valeya-desicion/releases/download/v312/valeya-v312-model.zip) · [Matched evidence](../../benchmarks/r313-verified.json) · [Single-choice audit](../../benchmarks/r313-single.json)

Use R313 for a single choice whose literal answer is likely to appear in a supplied passage. It reuses the V312 span reader and keeps the weights unchanged. **Leave it disabled when a missing answer is common.** It sometimes accepts an incidental mention.

![Matched scores including the single-choice policy](../../benchmarks/r313.svg)

## Run

Install from the `policy-r313` tag or a newer checkout and unpack the V312 model ZIP. Use the existing bundle if you already downloaded it.

```bash
python -m pip install .
valeya-desicion --bundle v312 --request examples/single-evidence.json --single-evidence
```

The [example](../../examples/single-evidence.json) asks which city hosted the winter edition. The CPU test selected Lisbon (option `b`) even though the text names Porto first. In Python call `DirectModel("v312").predict(request, single_evidence=True)` with `DirectModel` from `valeya.direct`.

For single-choice questions the policy checks option labels that occur in the passage. It asks the span reader to locate the answer from the question and text. It accepts a label if its boundary score is at least −2.25 and it beats any runner-up by at least 1. Otherwise the original scorer runs. Multiple-selection questions use their existing routes. The output reports `version=v312` and `policy=r313-single-evidence`. Accepted answers have `reader=single_span` and a raw `span_score` in place of a probability. Zero means the best start and end scores align. The score does not estimate correctness.

## Observed trade-offs

| Matched test | V312 | V312 + R313 |
| --- | ---: | ---: |
| Product, 353 decisions | 129 | **167** |
| Single / 48 | 2 | **40** |
| Multiple / 305 | 127 | 127 |
| Whole requests / 305 | 115 | **126** |
| All answers right on multi-question requests / 48 | 0 | **11** |
| Turkish archive / 608 | 214 | **273** |
| Belebele / 384 | 85 | **91** |
| Correct answer removed / 384 | **382** | 337 |
| Local When2Call / 3,423 | 830 | 830 |
| Product p50 / p95, ms | 5.09 / 7.91 | 5.04 / 9.25 |

All timings used warmed MPS on Apple M4 Max. The product median barely changed and p95 rose. Resampling repeated passages together gave a 95% interval of +7.78 to +13.71 percentage points on product and +6.92 to +12.50 on the Turkish archive. We inspected these panels while developing the policy. The internal reviewed workflow remains separate at 175/353 and 301/608.

The optional reader gained 38 product answers without losing any. The product panel has only four single-choice questions that require abstention or clarification. The wider audit of 3,504 historical single choices across 20 languages exposed the cost. Correct positive decisions rose from 7/2,500 to 1,950/2,500, correct abstentions fell from 340/447 to 293/447 and correct clarifications fell from 178/557 to 118/557. This audit used batched inference on archived decisions and excluded normalized passages from training, development, the main panels and the separate answer swap check. The audit reuses prior evaluations.

The [same five source files](../../benchmarks/r313-slices.json) cover all 353 decisions in the [Laya comparison](../../benchmarks/v312-laya.json). Laya Multilingual historically reached 92/353 under the status and membership adapter. V292 direct reached 106 with that product fixture. Neither number covers the wider single-choice audit.

[Underlying V312 study](v312.md) · [Training and release manifest](../../benchmarks/v312-model-manifest.json)
