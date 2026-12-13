# Faster local requests on Apple silicon

Use the **v339 weights** with the optional 32-bit MLX encoder. On one Apple M4 Max, median latency dropped by 50–57% across four panels. All decisions matched the PyTorch MPS path. The largest absolute difference in a reported probability was 0.00000474.

![Median and p95 time by backend and panel](../benchmarks/r348-speed.svg)

## Run

From the current checkout, install the optional dependency and point the runner at the unzipped [v339 bundle](https://github.com/Eta06/valeya-desicion/releases/tag/v339). A cached base model can be specified with `--base-dir`.

```sh
python -m pip install -e '.[mlx]'
valeya-desicion --bundle /path/to/unzipped-v339 --device mlx \
  --request examples/named-menu.json --clarification-fallback
```

## Long-running workers

For repeated decisions, construct the reader once and reuse it. In a dedicated process serving many different sequence lengths, the optional `inference_cache` context limits how much unused MLX storage the allocator tries to retain. The example works with the v339 and [v356](releases/v356.md) bundles from the current checkout.

```python
import json
from pathlib import Path
from valeya.direct import DirectModel
from valeya.mlx_encoder import inference_cache

with inference_cache(limit_mib=512):
    model = DirectModel("/path/to/unzipped-v339", device="mlx")
    for path in [Path("examples/named-menu.json"), Path("examples/span-pairs.json")]:
        request = json.loads(path.read_text())
        print(model.predict(request, clarification_fallback=True))
```

Use this context **once around the lifetime of a dedicated worker**. The MLX allocator is process-wide. Avoid changing it inside concurrent handlers. A stricter existing setting is preserved and the previous value is restored on exit, including on errors. Active weights, in-flight computation, the Python process and total system memory can all exceed 512 MiB. The context makes no changes to PyTorch or to the model. Ordinary construction leaves the allocator policy untouched.

The default `auto` path stays unchanged. MLX runs the six encoder layers. It packs the three attention projections into one matrix operation and shares weights across readers. The existing CPU heads use the same masks, option constraints and calibration. Bundle integrity checks run before conversion. No separate model download is needed for MLX.

## Three interleaved passes

| Panel | Correct, both paths | Torch p50 / p95 ms | MLX p50 / p95 ms | Timed requests per backend |
| --- | ---: | ---: | ---: | ---: |
| Common archive | 167/281 | 5.489 / 9.956 | 2.731 / 4.939 | 771 |
| Large sets | 46/160 | 5.827 / 6.824 | 2.511 / 2.968 | 480 |
| Product | 207/353 | 5.534 / 10.252 | 2.610 / 4.968 | 915 |
| Turkish | 272/608 | 5.824 / 10.612 | 2.486 / 4.511 | 1,824 |

The clock covers tokenization, routing, all requested questions, scoring and decoding with clarification fallback enabled. We loaded the models first and warmed up on 12 requests per panel. The order of requests and of backends within a pair was randomized. Single-run CLI startup and downloads are outside these numbers. The panels overlap and some requests contain several questions. Do not sum panel sizes to estimate unique examples.

We used PyTorch 2.14.0 with four CPU threads and MLX 0.32.5. Temperature calibration is unchanged. Some single-answer extractions do not emit probabilities, so the [Brier results](../benchmarks/r348-speed.json) include explicit coverage counts. No provider calls were made. Compute time is a local cost proxy and no energy measurement was taken. The results apply to the device, inputs and versions tested. Other decisions close to a tie can still change with floating-point rounding.

A 16-bit development probe changed one of 75 decisions. The public accelerator keeps 32-bit weights and computation.
