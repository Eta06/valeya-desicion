"""CLI for a single local text decision request."""

import argparse
import json
from pathlib import Path

from .model import DecisionModel
from .direct import CLARIFICATION_VERSIONS, DIRECT_VERSIONS, DirectModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, a Torch device or mlx for direct text bundles on Apple silicon",
    )
    parser.add_argument(
        "--pair-contrast",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compare explicit question → answer options. Enabled by default on v316, v321, v327, v339 and v356.",
    )
    parser.add_argument(
        "--single-evidence",
        action="store_true",
        help="Try the R313 extractive single-choice policy on v312, v316, v321, v327, v339 or v356.",
    )
    parser.add_argument(
        "--clarification-fallback",
        action="store_true",
        help="On v321, v327, v339 or v356, enable single evidence and resolve uncertain single choices when both clarification and abstention are allowed.",
    )
    parser.add_argument("--decoder", default="context", choices=("scalar", "context"))
    args = parser.parse_args()
    version = json.loads((args.bundle / "manifest.json").read_bytes())["version"]
    if args.clarification_fallback and version not in CLARIFICATION_VERSIONS:
        parser.error("--clarification-fallback requires v321, v327, v339 or v356")
    if args.device == "mlx" and version not in DIRECT_VERSIONS:
        parser.error("--device mlx requires a direct text bundle")
    if version in DIRECT_VERSIONS:
        model = DirectModel(args.bundle, base_dir=args.base_dir, device=args.device)
        settings = {
            "single_evidence": args.single_evidence,
            "pair_contrast": args.pair_contrast,
            "clarification_fallback": args.clarification_fallback,
        }
    else:
        if args.pair_contrast is not None:
            parser.error("--pair-contrast requires v312, v316, v321, v327, v339 or v356")
        if args.single_evidence:
            parser.error("--single-evidence requires v312, v316, v321, v327, v339 or v356")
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
