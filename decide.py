"""Valeya Set Reader B03. Built with Bilge — https://bilge.gov.tr/license"""

import argparse
import json
from pathlib import Path

import evidence
import reader
import torch

ROOT = Path(__file__).resolve().parent


def observations(path):
    path = Path(path)
    config = json.loads(path.read_bytes())
    if config.get("recipe") != "B03" or config.get("model") != reader.sha(
        path.with_name("model.json")
    ):
        raise ValueError("The evidence table does not belong to this checkpoint")
    table = path.with_name("evidence.json")
    if config["observations"] != reader.sha(table):
        raise ValueError("Mismatched evidence table")
    data = json.loads(table.read_bytes())
    for name in ("reader.py", "concepts.py", "evidence.py", "decide.py"):
        if config["code"][name] != reader.sha(ROOT / name):
            raise ValueError("Changed inference file " + name)
    return data


class LocalReader:
    def __init__(self, directory=ROOT, *, base=None, device="auto", offline=False):
        directory = Path(directory)
        self.observations = observations(directory / "bundle.json")
        self.reader = reader.SetReader(
            directory / "reader.safetensors", base=base, device=device, offline=offline
        )

    @torch.inference_mode()
    def predict(self, request, details=False):
        row = reader.normalize(request)
        model = self.reader.model
        full = reader.prepare(model.tok, row, max_tokens=10**9)
        if len(full[0]) > reader.MAX_TOKENS:
            raise ValueError("Text, question and options together must fit 768 tokens")
        scores = (
            model.score(*model.features([full]))[0].float().cpu()[0]
            / self.reader.temperature
        )
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid neural scores")
        observations = evidence.extract(row, self.observations)
        adjusted = evidence.apply(scores, observations, self.observations)
        result = reader.decode(row, adjusted)
        result["evidence_used"] = any(k >= 0 for k in observations)
        if details:
            result["neural_only"] = reader.decode(row, scores)
            result["local_cues"] = [
                dict(
                    id=c["id"], cue=["opposed", "supported", "unclear", "no_cue"][state]
                )
                for c, state in zip(row["choices"], observations, strict=True)
            ]
        return result


def main():
    arg = argparse.ArgumentParser(
        description="Valeya Set Reader B03 · Built with Bilge"
    )
    arg.add_argument(
        "--base-dir", type=Path, help="Already downloaded official model directory"
    )
    arg.add_argument(
        "--directory",
        type=Path,
        default=ROOT,
        help="Folder with model.json, reader.safetensors, evidence.json and bundle.json",
    )
    arg.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    arg.add_argument(
        "--details",
        action="store_true",
        help="Include the original neural score and evidence cues",
    )
    arg.add_argument("--offline", action="store_true")
    g = arg.add_mutually_exclusive_group(required=True)
    g.add_argument("--example", action="store_true")
    g.add_argument("--input", type=Path, help="UTF-8 JSON object or list of requests")
    p = arg.parse_args()
    data = json.loads((ROOT / "examples.json" if p.example else p.input).read_bytes())
    batch = data if isinstance(data, list) else [data]
    if not batch:
        arg.error("Expected at least one request")
    for row in batch:
        reader.normalize(row)
    if reader.device_name(p.device) == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    model = LocalReader(
        p.directory, base=p.base_dir, device=p.device, offline=p.offline
    )
    rows = [model.predict(r, p.details) for r in batch]
    print(
        json.dumps(
            rows if isinstance(data, list) else rows[0],
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
