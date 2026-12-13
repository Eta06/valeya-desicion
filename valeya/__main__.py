"""CLI for a single local text decision request."""

import argparse
import json
from pathlib import Path

from .model import DecisionModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--single-evidence",
        action="store_true",
        help="Try the R313 extractive single-choice policy on V312.",
    )
    parser.add_argument("--decoder", default="context", choices=("scalar", "context"))
    args = parser.parse_args()
    version = json.loads((args.bundle / "manifest.json").read_bytes())["version"]
    if version == "v312":
        from .direct import DirectModel

        model = DirectModel(args.bundle, base_dir=args.base_dir, device=args.device)
        settings = {"single_evidence": args.single_evidence}
    else:
        if args.single_evidence:
            parser.error("--single-evidence requires the V312 bundle")
        model = DecisionModel(
            args.bundle,
            base_dir=args.base_dir,
            device=args.device,
            decoder=args.decoder,
        )
        settings = {}
    print(
        json.dumps(
            model.predict(json.loads(args.request.read_bytes()), **settings),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
