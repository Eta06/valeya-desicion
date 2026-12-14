# Where does the multi-select gap come from?

Three tags cover 2,300 of the 4,412 decisions. English, Spanish and French together account for **216 of the 226 net decisions** separating the [R448 full experiment](inkling.md) from Jev 1.14 and **350 of the 491** separating it from d1.3 Ultra. These are signed differences. Wins in other groups can offset losses.

![Paired decision gaps against Jev 1.14 and d1.3 Ultra](../benchmarks/r480.svg)

Among 1,421 questions in those three groups with at least one supported option, R448 declined to select any option **483 times**. It either asked a question or chose “none.” A useful follow-up is to separate missing evidence from a supported choice in the same kinds of passages. A more aggressive policy can also damage correctly handled negative cases, so both outcomes matter.

## Two examples of a local lead

| Locale tag | Requests | Decisions | v443 | R448 full | Jev 1.14 | d1.3 Ultra |
|:---|---:|---:|---:|---:|---:|---:|
| Korean | 85 | 98 | 83 | 88 | 69 | 85 |
| Japanese | 358 | 452 | 337 | 363 | 351 | 360 |

R448 got 25 Korean-tagged decisions right that Jev missed, and missed six that Jev got right. That yields **+19.39 percentage points**, with a paired 95% interval from +9.28 to +29.47. The Holm-adjusted two-sided p-value is 0.0297. Against Ultra the net gain was three answers, with an interval from −5.71 to +11.88 points. Both Japanese comparisons also include zero.

Task mix, answer-set size and the proportion of clarification cases vary by locale. Those differences can change the scores even if language ability stays constant. The table describes these particular questions. R448 failed the contrast safeguard and remains a research model.

## How to read the uncertainty

* The [data](../benchmarks/r480-locales.json) include all 23 tags. The figure shows those with at least 50 decisions. Every model saw the same choices and each point requires the exact action and full set.
* All 3,490 requests have distinct normalized passages. We keep the two questions from any one request together. Each line shows an unadjusted percentile interval from 10,000 paired request bootstrap samples. The earlier R448 chart used a different seed and 20,000 samples, so endpoints may differ slightly.
* For each rival, we counted each request’s net change from −2 to +2. Under paired exchangeability, swapping the systems within a request changes the sign of this net change. We calculated the exact probability of a result at least as extreme in either direction and applied Holm’s procedure across all 46 locale and rival pairs. The pooled three-largest group is descriptive.
* This is a retrospective analysis. Related scenarios and repeated development on the same benchmark can affect the estimates. The correction covers these 46 comparisons only. No additional provider request or benchmark case was needed.

Run `python tools/render_r480.py` to render the chart in English or `python tools/render_r480.py /tmp/valeya-tr.svg` for Turkish. The test `python -m unittest discover -s tests -p test_r480_report.py` independently recomputes the paired tests and the adjustment from the published histograms.
