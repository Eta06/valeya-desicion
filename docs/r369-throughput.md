# Batch independent requests with v356

The current Python runner can score a stream of text requests with one call to `predict_many`. It preserves input order, returns one ordinary result per request and keeps question identifiers local to their own record. The [v356 model download](releases/v356.md) is unchanged. Use the current checkout to get the new method.

```python
import json
from pathlib import Path
from valeya.direct import DirectModel

model = DirectModel("/path/to/unzipped-v356", device="mlx")
files = ["named-menu", "span-pairs", "clarification-fallback"]
cases = [json.loads(Path(f"examples/{name}.json").read_text()) for name in files]

results = model.predict_many(cases, batch_size=32, clarification_fallback=True)
for name, result in zip(files, results, strict=True):
    print(name, result["answers"])
```

The default limit is eight **questions**. A request may cross an internal batch boundary. Questions from different documents can share a forward pass. The scorer isolates span evidence by text, question and answer. It compares each option only within its own question. No answer cache survives the call. `predict_many` returns a list, so use bounded input chunks for large files. A malformed request raises the same validation error as `predict`.

## Throughput on an Apple M4 Max

![Seven matched workloads with the number of requests processed per second](../benchmarks/r369-throughput.svg)

| Workload | Requests | Decisions | Correct in either mode | Serial req/s | Batch req/s | Ratio | Batch group p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Common archive | 257 | 281 | 171 | 342.1 | 395.8 | 1.16× | 76.3 / 92.6 |
| Product mix | 305 | 353 | 211 | 323.0 | 399.7 | 1.24× | 78.2 / 92.6 |
| 20-language diagnostic | 160 | 160 | 46 | 411.0 | 898.9 | 2.19× | 35.3 / 38.6 |
| Turkish | 608 | 608 | 272 | 340.0 | 586.7 | 1.73× | 55.6 / 68.6 |
| Multiple selection | 3,490 | 4,412 | 1,488 | 293.1 | 379.7 | 1.30× | 82.6 / 116.6 |
| Contrast | 120 | 120 | 47 | 365.6 | 651.4 | 1.78× | 47.8 / 52.3 |
| Emotion labels | 384 | 384 | 125 | 458.1 | 1,361.5 | 2.97× | 22.9 / 27.4 |

**Choose the API by workload.** For a single interactive request, `predict` starts immediately. A batch returns after the entire group finishes. Throughput is total completed requests divided by measured wall time. A faster throughput rate says nothing about how long an individual user will wait in a queue. See the [paired single-request experiment](r362-r367.md) for separate interactive measurements.

## How we checked the result

We tested limits of 4, 8, 16 and 32 questions on [416 existing training requests](../benchmarks/r369-screen-mlx.json). We selected 32 by measured throughput before replaying any panels. For each group of up to 32 requests, we used identical inputs in identical order and randomized which method ran first. Multi-question records sometimes required several internal batches. Four panels used three shuffled passes. Labels, contrast and multiple selection used one each. We warmed both modes before timing and included validation, tokenization, inference and output construction. No queueing, model initialization, downloads or network calls are included.

All **6,318 panel decisions** preserved their answer, status, over-limit IDs and reader. Maximum observed probability drift was 0.00000489. Some cases occur on more than one panel. We checked serial results against the original release replay before accepting measurements. The [measurements](../benchmarks/r369-replay-mlx.json) include input fingerprints, request and question counts, elapsed times and probability drift. The field `identical` counts complete request responses with exactly equal floating point fields, including repeats. A tiny numerical difference near a tie can change a future decision.

Tests used the MLX float32 backend with four PyTorch threads, the clarification fallback and the ordinary v356 assignment policy. There were zero API calls. Throughput is a local processing-cost proxy. No energy or dollar-per-request measurement was made.
