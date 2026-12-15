"""Bind the two independent training outputs to the inference software."""

import argparse
import json
from pathlib import Path

import b02_source
import reader


def manifest(folder):
    home = Path(__file__).parent
    data = json.loads((folder / "evidence.json").read_bytes())
    training = json.loads((folder / "training.json").read_bytes())
    if data["records"] != training["training_records"]:
        raise ValueError("Data lineage mismatch")
    for name, key in {**training["scripts"], **data["sources"]}.items():
        if reader.sha(home / name) != key:
            raise ValueError("Training script mismatch")
    if (
        json.loads((folder / "model.json").read_bytes()) != training["model"]
        or reader.sha(folder / "reader.safetensors") != training["model"]["sha256"]
    ):
        raise ValueError("Model identity mismatch")
    return dict(
        recipe="B03",
        model=reader.sha(folder / "model.json"),
        observations=reader.sha(folder / "evidence.json"),
        fit=reader.sha(folder / "training.json"),
        code={
            n: reader.sha(home / n)
            for n in ("reader.py", "concepts.py", "evidence.py", "decide.py")
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Bind provenance of both B03 components")
    cli.add_argument("--directory", type=Path, default=Path("run-b02"))
    path = cli.parse_args().directory
    result = manifest(path)
    b02_source.write(
        path / "bundle.json", (json.dumps(result, indent=2) + "\n").encode()
    )
    print("Valeya Set Reader B03 verified")
