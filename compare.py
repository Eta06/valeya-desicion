"""Score independent JSON requests against their exact sets. No training."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import torch
from decide import LocalReader
from reader import device_name, normalize

HERE = Path(__file__).resolve().parent


def gold(item):
    if not isinstance(item, dict) or set(item) != {"request", "expected"}:
        raise ValueError("Every entry must contain request and expected")
    row = normalize(item["request"])
    expected = item["expected"]
    if not isinstance(expected, dict):
        raise ValueError("Expected output must be a JSON object")
    keys = {q["id"] for q in row["choices"]}
    config = row["config"]
    status = expected["status"]
    field = (
        "supported_ids_before_cap"
        if status == "constraint_conflict"
        else "selected_ids"
    )
    ids = expected.get(field, [])
    if (
        not isinstance(ids, list)
        or not all(isinstance(v, str) for v in ids)
        or len(set(ids)) != len(ids)
        or set(ids) - keys
    ):
        raise ValueError("Invalid expected option ids")
    if set(expected) - {"status", field}:
        raise ValueError("Unexpected gold fields")
    if status in ("selected", "constraint_conflict"):
        if not ids or (config["selection_mode"] == "single" and len(ids) != 1):
            raise ValueError("Invalid selection size")
        too_many = len(ids) > (config["max_selections"] or len(keys))
        if too_many != (status == "constraint_conflict"):
            raise ValueError("Gold inconsistent with cap")
    elif status in ("needs_clarification", "none_of_the_above"):
        key = "ask_clarification" if status == "needs_clarification" else status
        if not config[key] or ids:
            raise ValueError("Unavailable outcome")
    else:
        raise ValueError("Unrecognized status")
    return status, field, set(ids)


def grade(answer, truth):
    name, field, ids = truth
    return answer["status"] == name and set(answer.get(field, [])) == ids


def check(engine, examples):
    targets = [gold(t) for t in examples]
    totals = {name: [] for name in ("b02", "b03")}
    times = []
    engine.predict(examples[0]["request"], details=True)
    records = []
    for i, (obj, truth) in enumerate(zip(examples, targets, strict=True)):
        start = perf_counter_ns()
        result = engine.predict(obj["request"], details=True)
        times.append((perf_counter_ns() - start) * 1e-6)
        audit = {}
        for k, y in (("b02", result["neural_only"]), ("b03", result)):
            hit = grade(y, truth)
            totals[k].append((int(hit), (y["probability"] - float(hit)) ** 2))
            audit[k] = dict(
                correct=hit,
                status=y["status"],
                selected_ids=y["selected_ids"],
                probability=y["probability"],
            )
        records.append(dict(index=i, **audit))
    return dict(
        n=len(times),
        summary={
            k: dict(exact=sum(t[0] for t in values), brier=mean(t[1] for t in values))
            for k, values in totals.items()
        },
        median_combined_ms=median(times),
        records=records,
    )


def main():
    args = argparse.ArgumentParser(
        description="Compare full and neural-only exact match per question"
    )
    args.add_argument(
        "--cases",
        type=Path,
        help="Optional JSON array with request and expected for every example",
    )
    args.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    args.add_argument("--offline", action="store_true")
    args.add_argument("--base-dir", type=Path)
    args.add_argument("--directory", type=Path, default=HERE)
    options = args.parse_args()
    if options.cases:
        rows = json.loads(options.cases.read_bytes())
    else:
        demos = json.loads((HERE / "examples.json").read_bytes())
        targets = [
            dict(status="selected", selected_ids=["N", "W"]),
            dict(status="needs_clarification"),
            dict(status="none_of_the_above"),
            dict(status="selected", selected_ids=["1"]),
            dict(status="selected", selected_ids=["0", "2"]),
        ]
        rows = [
            dict(request=q, expected=a) for q, a in zip(demos, targets, strict=True)
        ]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty array of labelled examples")
    for row in rows:
        gold(row)
    if device_name(options.device) == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    model = LocalReader(
        options.directory,
        base=options.base_dir,
        device=options.device,
        offline=options.offline,
    )
    print(json.dumps(check(model, rows), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
