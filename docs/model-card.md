# Model card

[v378](releases/v378.md) adds two conditional encoders to the v356 core. A span reader checks uncertain assignments among explicit question and answer pairs. A separate reader estimates the joint probability of 11 emotions and marginalizes labels outside the user's menu. Its supported vocabulary covers English, Spanish and Arabic. The 13-language common archive reached 201/281. All gains came from natural text. The broader multi-select panel stayed at 1,488/4,412 and the diagnostic stayed at 46/160. Avoid automatic high-impact actions based on model confidence. See the [weights and attribution](../benchmarks/v378-model-manifest.json), [measured limits](releases/v378.md) and [complete results](../benchmarks/v378-comparison.json).

[v356](releases/v356.md) uses a 19-feature scorer for explicit question and answer pairs. It estimates whether the answer fits this question better than an alternative pairing. When the old scorer supports one answer under several questions, the new reader preserves its full distribution. An Arabic rejection regressed on the common archive. The model still returned all answers correctly on just 11 of 48 multi-question product requests. Use the model for research and validate it before taking actions.

[v339](releases/v339.md) adds a second head for named multi-select menus. Both heads use the v327 encoder. If the original head chooses a permitted abstention, the runner keeps it, including when that abstention was wrong. A temperature of 3.35 applies to the final named-menu scores. The archive accuracy of 33.73% and 43/438 correct cap conflicts limit autonomous use. Inputs remain text only.

[v327](releases/v327.md) uses the v321 tensors and temperature 2.2 on the named multiple-choice branch. Status and option IDs stay unchanged. In the multi-select archive, mean confidence on this branch is 51.3% at 31.4% accuracy. Validate scores on your own inputs before automating decisions. The [Turkish example](../examples/named-menu.json) illustrates a missed selection-limit conflict.

[v321](releases/v321.md) adds an optional R317 Valeya reader for single choices that allow both clarification and abstention. It returns a status without generating a question. The extra branch shares the first four MiniLM blocks with the menu reader. The new mode is slower at the Turkish 95th percentile and scored three fewer correct Turkish decisions. Scores are uncalibrated.

[v316](releases/v316.md) updates the v312 question and answer pair scorer. Use the independent scoring option when several questions share one answer. [Measurements](../benchmarks/r316-benchmark.json)

## Base and weights

The runner loads [MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli) at revision `0a71e92a985b6e1ad1828cf67ce9c459639c1dca`. The upstream model card lists MIT. Each model ZIP contains a manifest with the base revision and checksums and the Valeya delta in Safetensors format. The runner verifies the delta hash and checks the base hash when you supply a local base. Upstream model weights and source datasets are obtained separately under their respective terms.

[V312](releases/v312.md) uses a shared embedding table and separate branches for general menus, named choices and question–answer pairs. It accepts text-only single and multiple selection with 2–8 options. The exposed scores refer to whole decisions. They are uncalibrated. The model performed poorly on single-choice tasks and tool selection. See the [measured limits](releases/v312.md#regressions-and-scope) before use.

## Earlier checkpoints

The older serialized deltas contain the adapted last three backbone layers and the candidate head. Layer 3 comes from the prior contextual checkpoint. Layers 4 and 5 and the head come from the corresponding experiment. v283 also includes both fixed-ranker count heads.

### Input and output through v283

One request supplies a text, a locale and one or more questions. Each question supplies a unique ID, the question text, 2–8 candidate options with unique IDs, and a config with `selection_mode: "multiple"`. Optional settings are `ask_clarification`, `none_of_the_above` and `max_selections`. Option descriptions are optional. The model scores a separate question/candidate pair, with a 224-token limit per pair and truncation. The runner uses lightweight lexical and relative-time scope rules on applicable requests.

Each answer contains a status, a list of selected IDs, and per-option support scores. A cap conflict includes `supported_ids_before_cap`. The candidate scores are independent values. On v283, the count decoder can pick an option with a low individual score when its predicted count is too high. The score and set can therefore disagree.

## Intended use and limitations

These artifacts are text-only research checkpoints for comparing bounded choice behavior. They can abstain or over-select on unfamiliar prompts and differ across languages, menu phrasing and domains. Exact sets and caps are substantially harder than detecting a known omission. The research benchmark includes separate routing, fallback and single-question components. Use the benchmark records as measurements for those named configurations.

v279 used authored and annotated candidate evidence. v282 added 2,578 training cases built from SemEval emotion and TyDi answer annotations, with generated menus. v283 fitted selection count and resolution heads on frozen v282 representations. Training source data and research workflow traces are separate from the downloadable weight bundles.
