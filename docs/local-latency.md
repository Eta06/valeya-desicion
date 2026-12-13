# The time cost of a second reader

The full reader gained **251 exact decisions** over v443. It took 5.4 times as long on average. The selective reader scored 194 more correct answers than v443 and used Inkling on 60 of the 256 timed requests. Its median was 199.1 ms. At the 95th percentile that rose to 1458.6 ms.

![Median and 95th-percentile latency on the matched trace](../benchmarks/r461.svg)

## Same requests, four local configurations

Quality uses all 4,412 decisions on the existing multi-select panel. Timing uses a fixed sample of **256 requests with 327 decisions** from that panel. All time columns are milliseconds per request. One request can ask two questions. The last two columns count requests that used Inkling and individual Inkling calls in the timed sample.

| Configuration | Exact | Accuracy | p50 | p95 | p99 | Mean | Requests using Inkling | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v443 Expert | 2,717 | 61.58% | 180.5 | 477.8 | 619.3 | 222.4 | 0 | 0 |
| R456 projection | 2,788 | 63.19% | 184.3 | 430.2 | 662.2 | 223.1 | 0 | 0 |
| R448 selective | 2,911 | 65.98% | 199.1 | 1458.6 | 3693.5 | 478.7 | 60 | 67 |
| R448 full | 2,968 | 67.27% | 1037.8 | 2851.0 | 3664.3 | 1199.1 | 207 | 269 |

**R456** uses a small projection on existing Gemma states. Its median difference from v443 was 3.8 ms. The paired 95% bootstrap interval on that difference ran from -4.8 to 8.4 ms over 5,000 resamples of the requests. The interval includes zero. It gained 71 exact decisions on the full panel.

**R448** uses a second reader for eligible choices that are mentioned by name. The full version runs it on all such decisions. The selective version uses a threshold fixed on development inputs. Both keep the v443 path for descriptions. Across all 3,490 requests they made 3,544 and 1,010 reader calls respectively. [The quality study](inkling.md) covers all ten panels. The contrast check lost four answers with either R448 variant and six with R456. All three remain experimental. [v443](releases/v443.md) is the released Expert model in this comparison.

## How we timed it

The Apple M4 Max was on AC power throughout. We loaded the local models in one process, warmed up on 12 other requests and randomized the configuration order for each measured request. The clock included input handling, routing, scoring and returning the structured result, with device synchronization at both boundaries. It excluded model loading and reference checks. We checked every live result against saved predictions. The process peak RSS was 16.05 GiB with all models available. It cannot establish the memory cost of any one model.

We separately replayed each R448 variant on 6,715 decisions across ten overlapping panels. Every action and set matched. The largest absolute confidence difference was 5.96e-7. Accuracy and timing have different denominators. The sample is small for estimating p99. No hosted calls were made. The archived API timings include network time and were collected separately. We have no measured energy cost per local inference.

## Why one fewer pass did not work

Inkling reuses a group of layers. A three-pass control reproduced independent classifications for all 24 sampled training cases. Reducing the middle group from three passes to two cut the reference median from 971.8 to 653.7 ms on the first 64 training diagnostics. Independent yes/no decisions recovered the entire set in **37 of 64** with three passes and **0 of 64** with two. With the correct number supplied for diagnosis, the ranking still fell from 55 to 36 exact sets. We stopped at the registered early exit. The runtime rejected a one-pass configuration. These are reader-only measurements from a positive-only training subset.

The [timing data](../benchmarks/r461-timing.json) contains aligned, anonymized timing arrays and call counts. Rebuild the figure with `python tools/render_r461.py` and check the calculations with `python -m unittest discover -s tests -p test_r461_report.py`.
