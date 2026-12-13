# Training the Valeya and Bilge decision models

13 December 2026 · Text only · Experiments R302 through R304

**V292 stays the reference workflow.** R304 made three more correct decisions on the product panel and twenty more on the Turkish archive. The product result remains uncertain and selection accuracy decreased. The downloadable model is unchanged.

![Workflow accuracy on the same product and Turkish requests](../benchmarks/r302-r304.svg)

## Product workflow

The workflow uses the same routing policy, auxiliary models and single-choice reviewer in each row. The updated component handles multiple selection. A decision must match the status and full set of options, including all supported IDs before a selection cap. A request is correct only when every question is correct.

| Model | Product decisions | Whole requests | Multi-question requests | Turkish archive | Product p50 | Product p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V292 | 150/353 | 105/305 | 13/48 | 252/608 | 5.71 ms | 24.90 ms |
| R302 Valeya | 148/353 | 103/305 | 15/48 | **273/608** | 5.62 ms | 23.92 ms |
| R304 Valeya | **153/353** | **108/305** | **17/48** | 272/608 | 5.71 ms | 24.48 ms |

R304 resolved 13 previous errors and introduced 10. A paired bootstrap with 5,000 samples, resampling whole requests, puts the product change at +0.85 percentage points with a 95% interval of −1.74 to +3.43. The Turkish archive improved by 3.29 points with an interval of +1.32 to +5.26. The archive includes historical development material. The panels have been used repeatedly and performance on new traffic remains uncertain.

| Product outcome | V292 | R302 | R304 |
| --- | ---: | ---: | ---: |
| Exact selected set | **66/201** | **66/201** | 64/201 |
| None of the above | **61/67** | 56/67 | 60/67 |
| Needs clarification | 13/26 | 15/26 | **18/26** |
| Cap conflict and exact supported set | 10/59 | **11/59** | **11/59** |

All three workflows scored 45/48 on single choice. In multiple selection they scored 105, 103 and 108 out of 305 respectively. R304 predicted none of the above 190 times on 353 decisions. Only 67 required that outcome. This remains the main failure mode.

## Direct inference

Here each network answers every question, including single choice, without the workflow's other models. Bilge uses a separate tokenizer and has a 480-token input budget. The MiniLM branch uses 320 tokens. The reading panel uses an adaptation of Belebele with 384 questions. The last column reuses the questions with the correct answer removed. A model that always abstains can get all 384 in that column.

| Network | Product | Turkish archive | Product p50 | Product p95 | Reading | Answer removed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V292 MiniLM | 106/353 | 152/608 | 5.19 ms | 6.91 ms | 88/384 | 313/384 |
| R302 MiniLM | 102/353 | 181/608 | 5.19 ms | 6.93 ms | 85/384 | 382/384 |
| R302 Bilge | 66/353 | 165/608 | 58.20 ms | 105.97 ms | 88/384 | 384/384 |
| R304 MiniLM | 107/353 | 173/608 | 5.35 ms | 6.69 ms | 88/384 | 382/384 |

Bilge correctly selected the exact option set on 2/201 product questions that required a selection. Its perfect score on the answer-removed panel has limited practical value. None of the direct networks reached 25% on the original reading panel.

## How the training sets match

The synthetic slice contains 5,600 training decisions in 20 languages and 10 topic areas. Every language and topic has four examples of each of seven outcomes. Single choice has selection, none and clarification. Multiple choice adds a pre-cap conflict to those three. Of the original 4,000 questions, 3,936 entered this slice. The remaining 64 are preserved. GPT-6.2 Sol generated new candidates through the OpenAI API. GPT-6.2 Astra independently answered them without receiving the requested label or the generator's justification. Agreement, language checks, overlap guards and a semantic similarity filter left 1,664 new decisions for training. Automated agreement can miss shared mistakes.

The languages are Arabic, Bengali, Chinese, Dutch, English, French, German, Hindi, Indonesian, Italian, Japanese, Korean, Polish, Portuguese, Russian, Spanish, Swahili, Turkish, Urdu and Vietnamese. This describes training coverage. Product results by language appear in the [aggregate measurements](../benchmarks/r302-r304.json). The 353-question product panel covers 13 languages.

The training run added 4,405 replay decisions, for 10,005 total. The replay changes the class balance. All three fits used identical example IDs, splits and order for three epochs. The 731 development examples all use multiple selection. We selected checkpoints by exact development hits, using negative log likelihood to break ties. Normalized passages were disjoint across training, development and the measured test panels.

| Experiment | Trainable backbone parameters | Development hits by epoch | Selected head with original body | Selected head with updated body |
| --- | ---: | --- | ---: | ---: |
| R302 Valeya | 3,548,928 | 271, 268, 273 | 277 | 273 |
| R302 Bilge | 20,975,616 | 157, 158, 161 | 142 | 161 |
| R304 Valeya | 3,548,928 | 276, 268, 263 | 277 | 276 |

R302 Valeya continues the last two transformer blocks of V292 and its set decoder. R302 Bilge uses [Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) at revision `fe3d333f21dca7dc28d62bffc9d9a8660f2efd16` and a newly initialized decision head. Its final attention output projection, feed-forward output projection and two normalization layers were trained. Cached prefix activations accelerated training. Inference uses the full input. Swapping only the body back measures its effect with the fitted head and does not establish the performance of an independently fitted frozen baseline.

R303 tried correcting for how probability mass spreads over subsets of the same size. Five grouped development folds went from 280 to 272 correct for V292, 273 to 269 for Valeya and 161 to 164 for Bilge. The parent networks had already used this development set for checkpoint selection. We kept the existing readout. R304 restarted from V292, varied the order of options, added a pairwise ranking loss and increased learning rates. The comparison measures these changes together.

## Additional workflow checks

The seven [archived panels](../benchmarks/r304-transfer.json) below were excluded from fitting. Each is reported separately because related panels can share text. Single-choice questions use the same specialist in all workflows.

| Panel | V292 | R302 | R304 |
| --- | ---: | ---: | ---: |
| Verbatim verdicts | 16/36 | 15/36 | 16/36 |
| Status triads | 28/36 | 27/36 | 28/36 |
| Mode toggles | 28/36 | 30/36 | 30/36 |
| Unresolved candidates | 29/36 | 27/36 | 28/36 |
| Sibling single choice | 36/36 | 36/36 | 36/36 |
| When2Call multiple choice sample | 21/72 | 21/72 | 21/72 |
| When2Call confirmation sample | 28/72 | 28/72 | 28/72 |

## Reproduction notes

Measurements used Apple M4 Max, PyTorch MPS, 16 warm-up requests per panel and two shuffled passes, synchronizing the device before and after each timed request. Timing includes tokenization and prediction. Correctness is counted once. Small differences in latency can reflect system load. All inference was local. No API latency or competitor leaderboard score is included.

The [machine-readable report](../benchmarks/r302-r304.json) includes dataset, example-order and checkpoint hashes, per-language counts, paired differences and timings. Raw prompts, examples and weights remain outside the public repository. The portable package and its input modes are unchanged.
