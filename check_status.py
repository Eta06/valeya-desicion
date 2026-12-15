"""Re-evaluate the open 800 status lists. These are simulation checks only."""

import argparse
import json
from pathlib import Path
from time import monotonic

import decide
import evidence
import reader
import torch
import train
from b02_source import write


def alone(states, coeff):
    # A flat prior across all actions, then the same observation likelihoods.
    z = torch.full((257,), -10000.0)
    z[: 1 << len(states)] = 0
    z[256] = 0
    return evidence.apply(z, states, coeff)


def count(rows, z):
    y, legal, _ = train.labels(rows)
    result = train.metrics(z, y, legal, 1.0)
    size = torch.tensor([v.bit_count() for v in y.tolist()]).masked_fill(y == 256, 0)
    for label, mask in (("singleton", size == 1), ("multiple", size > 1)):
        result["counts"][label] = [
            int(((z.argmax(-1) == y) & mask).sum()),
            int(mask.sum()),
        ]
    return result


@torch.inference_mode()
def verify(folder, device, base, offline):
    t0 = monotonic()
    _, rows = train.records()
    checkpoint = decide.LocalReader(folder, base=base, device=device, offline=offline)
    table = checkpoint.observations
    pred = checkpoint.reader
    tagged = [evidence.extract(row, table) for row in rows]
    aux = torch.stack([alone(t, table) for t in tagged])
    groups = sorted(range(len(rows)), key=lambda j: len(rows[j]["text"]))
    y = torch.empty((len(rows), 257))
    for start in range(0, len(rows), 8):
        ix = groups[start : start + 8]
        y[ix] = pred.model.run([rows[i] for i in ix]).float().cpu() / pred.temperature
        if not start % 80:
            print(start, round(monotonic() - t0, 1), flush=True)
    z = torch.stack(
        [evidence.apply(v, t, table) for v, t in zip(y, tagged, strict=True)]
    )
    return dict(
        device=pred.model.device,
        seconds=monotonic() - t0,
        version=reader.sha(Path(__file__)),
        bundle=reader.sha(folder / "bundle.json"),
        only_cues=count(rows, aux),
        b02=count(rows, y),
        b03=count(rows, z),
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(
        description="Validate the deterministic status examples"
    )
    args.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args.add_argument("--report", type=Path, required=True)
    args.add_argument("--offline", action="store_true")
    args.add_argument("--base-dir", type=Path)
    args.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    p = args.parse_args()
    torch.set_num_threads(2)
    report = verify(p.directory, p.device, p.base_dir, p.offline)
    write(p.report, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print("Validation", [(k, report[k]["exact"]) for k in ("only_cues", "b02", "b03")])
