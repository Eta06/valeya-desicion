# Valeya V292 and Laya on matched Mac inputs

The product comparison includes three previously separated panels with 114 decisions over 78 requests. The natural multiselect replay contains 209 requests. Exactness includes the outcome status and complete selected set. Cap conflicts also require the correct complete set before applying the cap.

Measurements use Apple M4 Max and MPS with loaded checkpoints. Valeya and classic Laya use three timed repetitions. Vega uses one timed repetition per request. Product p95 is the range of the three panel p95 measurements.

| Runtime | Product exact | Product p95 range | Natural exact | Natural p50 | Natural p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Valeya V292 fast | 54/114 | 24.70–26.27 ms | 70/209 | 5.49 ms | 6.20 ms |
| Valeya V292 gated | 63/114 | 85.71–92.36 ms | 46/209 | 15.58 ms | 136.86 ms |
| Valeya V257 | 61/114 | 81.07–87.12 ms | 46/209 | 9.38 ms | 123.41 ms |
| Laya Multilingual | 52/114 | 43.11–51.14 ms | 30/209 | 56.14 ms | 117.35 ms |
| Laya Vega 0.8B | 44/114 | 978.17–1278.47 ms | 32/209 | 1288.01 ms | 2809.84 ms |

| Runtime | Single choice | Clarification | None of the above | Clear multiple choice | Cap conflict | Both questions correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Valeya V292 fast | 33/36 | 7/18 | 12/18 | 1/24 | 1/18 | 9/36 |
| Valeya V292 gated | 33/36 | 10/18 | 15/18 | 3/24 | 2/18 | 11/36 |
| Valeya V257 | 33/36 | 8/18 | 15/18 | 3/24 | 2/18 | 9/36 |
| Laya Multilingual | 34/36 | 1/18 | 17/18 | 0/24 | 0/18 | 4/36 |
| Laya Vega 0.8B | 28/36 | 0/18 | 16/18 | 0/24 | 0/18 | 3/36 |

The Laya adapter asks one status question with the full menu and one binary membership question per candidate. The classic run uses the pinned multilingual text encoder under SDK 0.3.6. The Vega run uses SDK 0.5.7, VegaML 0.20.2 and the default Qwen3.5 0.8B reader. Vega used its reference PyTorch kernels on this Mac. Its timings describe this backend. No provider tuning, larger Vega readers or media inputs are included. [Laya SDK documentation](https://pypi.org/project/laya/0.5.7/)

[Machine-readable results and per-panel timings](../benchmarks/v292-laya-matched.json)
