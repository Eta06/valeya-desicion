"""Package the public inference tensors from explicitly selected research checkpoints."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

from safetensors.torch import save_file
import torch


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("ranker", "contextual", "base-manifest", "output"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--count", type=Path)
    ap.add_argument("--version", required=True)
    args = ap.parse_args()
    upstream = json.loads(args.base_manifest.read_bytes())
    ranker = torch.load(args.ranker, map_location="cpu", weights_only=True)
    contextual = torch.load(args.contextual, map_location="cpu", weights_only=True)
    base_hash = upstream["files"]["model.safetensors"]["sha256"]
    if ranker["base_sha256"] != digest(args.contextual):
        raise ValueError("The ranker was trained with a different contextual checkpoint.")
    weights = {k.removeprefix("model."): v for k, v in contextual.items()
               if k.startswith("model.roberta.encoder.layer.3.")}
    for key, value in ranker["layers"].items():
        index, remainder = key.split(".", 1)
        weights[f"roberta.encoder.layer.{int(index) + 4}.{remainder}"] = value
    weights.update({f"head.{k}": v for k, v in ranker["head"].items()})
    heads = []
    if args.count:
        count = torch.load(args.count, map_location="cpu", weights_only=True)
        if count["ranker_sha256"] != digest(args.ranker):
            raise ValueError("The count weights require a different ranker.")
        heads = sorted(count["arms"])
        for name, head in count["arms"].items():
            weights.update({f"count.{name}.{k}": v for k, v in head["weights"].items()})
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "valeya.safetensors"
    save_file({k: v.contiguous() for k, v in weights.items()}, str(path))
    manifest = dict(version=args.version, base_model=upstream["model"], base_revision=upstream["revision"],
                    base_sha256=base_hash, weights_sha256=digest(path), count_decoders=heads)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
