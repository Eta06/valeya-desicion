# Version reporting

Model experiment IDs are preserved as Git tags, for example `v283`. The Python package has its own API version. Each downloadable model release includes the Safetensors delta, base-model pin, bundle checksum and a report. Research releases may describe a pipeline or comparison whose full portable package is pending.

For each new version record:

1. The base model revision, changed components, training sources and evaluation groups.
2. Input modalities, language slices and supported decision modes.
3. The counts for exact decisions, clarification, none of the above, exact sets and cap conflicts, plus whole-request results for multiple questions.
4. Baseline and competitor results on the same fixture, with hardware, inference runtime, warmed p50/p95 and coverage.
5. Regressions, limitations and the artifact checksum.

Update [the research changelog](../CHANGELOG.md), [the capability table](../README.md#capabilities) and the benchmark snapshot in the same change. Generate the current V284 chart with `python tools/render_benchmark.py`.
