# Valeya Desicion

Valeya Desicion is a research model for choosing from options supplied at request time. It reads text, evaluates candidate answers, and returns structured decisions without generating text. The multilingual checkpoints build on a pinned 107M-parameter MiniLMv2 encoder.

**Try [v312](https://github.com/Eta06/valeya-desicion/releases/tag/v312)** for multilingual text decisions. The downloadable model scored 129/353 on the product panel and 214/608 on the Turkish archive. Its gains came from natural text and named options. Single-choice accuracy remains low. [Results, limitations and example](docs/releases/v312.md) · [Open model catalog](docs/open-model-inputs.md)

**[R313 single-choice option](docs/releases/policy-r313.md)** reuses the v312 weights. With `--single-evidence` the runner reached 167/353 and 273/608. It made more mistakes when the correct answer was missing, so the option defaults to off.

**[R309 tool specialist](https://github.com/Eta06/valeya-desicion/releases/tag/tool-r309)** ranks supplied English replies for requests already known to require a tool. It scored 2,379/3,423 on the local When2Call panel. It can reject simple factual questions even when the correct answer is supplied. [Usage and limits](docs/releases/tool-r309.md)

## Capabilities

| Capability | Published status |
| --- | --- |
| Dynamic options and descriptions | Available, 2–8 options per question |
| Multiple selection and caps | Available. A cap conflict includes the supported set before the cap. |
| Ask clarification and none of the above | Available as separate, opt-in outcomes. The runner returns `undetermined` if a predicted outcome is disabled and it has no supported decision. |
| Multiple questions in one request | Available for multiple-selection questions sharing one text input |
| Single choice | 2/48 in v312 and 40/48 with the R313 option on the product panel. |
| Passage-based QA pairs | v312 scores multiple explicit `Question? → answer` labels against the passage. |
| Generating a new option, phrasing a clarification, double verification | Planned |
| Tool selection and arguments | Tool names can be input options. [R309](docs/releases/tool-r309.md) also ranks proposed calls. Argument generation and execution remain separate. |
| Images, audio and video | Research track. The downloadable runner accepts text inputs. [Open model comparison and Mac media probe](docs/multimodal.md) |

Recent workflow panels used English, Turkish, Spanish, French, German, Indonesian, Portuguese, Dutch, Japanese, Simplified Chinese and Arabic. The v282 natural evaluation also covers Bengali, Finnish, Korean, Russian, Swahili and Telugu. These are tested language slices with variable accuracy. [Benchmark coverage](docs/benchmarks.md)

## Run locally

Install the runner with Python 3.11 or later and unzip a `valeya-v*-model.zip` file from [Releases](https://github.com/Eta06/valeya-desicion/releases).

```bash
python -m pip install .
valeya-desicion --bundle /path/to/unzipped-v312 --request examples/span-pairs.json
```

The runner fetches the pinned upstream model on first use. Use `--base-dir /path/to/pinned-model` with a checksum-matching local copy for offline use. Device selection is automatic, with explicit `--device mps`, `--device cpu` and `--device cuda` overrides. The published runner was smoke-tested on macOS with MPS. Older checkpoints use candidate-state classification. With v283, `--decoder scalar` selects the scalar count head and `--decoder context` selects the contextual head.

V312 returns selected IDs, the active reader and model scores for the complete decision, abstention and clarification. Older versions report independent candidate support. Read [the model card](docs/model-card.md) before using these scores.

## Benchmarks

![V312, optional R313 and matched alternatives by menu type](benchmarks/r313.svg)

On identical product questions, V312 direct reached 129/353, V292 direct 106 and the historical Laya adapter 92. V312 trailed Laya on the 144 questions outside the natural text panel. Its warm median was 5.09 ms and p95 was 7.91 ms on Apple M4 Max. The internal research workflow used additional components and reached 175/353. V292 remains the general reference after regressions in tool choice and reading. [V312 study](docs/releases/v312.md) · [Matched scores](benchmarks/v312-laya.json) · [Earlier backbone study](docs/paired-backbones.md)

### Earlier V284 comparison

![Exact decisions and p95 latency on the V284 Mac panel](benchmarks/v284-comparison.svg)

The chart compares identical inputs on Apple M4 Max. These are research workflow measurements, including the workflow router and single-question reviewer. The release runner packages the portable multiple-selection component. [Benchmark protocol and other models](docs/benchmarks.md) · [Valeya and Laya on matched Mac inputs](docs/laya-comparison-v292.md) · [Machine-readable measurements](benchmarks/mac-matched.json)

## Versions

| Version | Change | Artifacts |
| --- | --- | --- |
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
