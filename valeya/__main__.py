"""CLI for a single local text decision request."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from .model import DecisionModel
from .direct import CLARIFICATION_VERSIONS, DIRECT_VERSIONS, DirectModel


def main():
    with ExitStack() as stack:
        _run(stack)


def _run(stack):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument(
        "--parent-bundle",
        type=Path,
        help="v400 bundle for v431, v443, v467, v483 or v525 Expert",
    )
    parser.add_argument(
        "--gemma-dir",
        type=Path,
        help="Local 4-bit Gemma 4 E4B for v431, v443, v467, v483 or v525",
    )
    parser.add_argument(
        "--inkling-dir",
        type=Path,
        help="Prepared local Inkling runtime for v483 or v525",
    )
    parser.add_argument(
        "--adapter-sha256", help="SHA-256 printed by your local Inkling build"
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, a Torch device or mlx for direct text bundles on Apple silicon",
    )
    parser.add_argument(
        "--pair-contrast",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compare explicit question → answer options. Enabled by default from v316 onward.",
    )
    parser.add_argument(
        "--single-evidence",
        action="store_true",
        help="Try the R313 extractive single-choice policy on v312 and later direct releases.",
    )
    parser.add_argument(
        "--clarification-fallback",
        action="store_true",
        help="From v321 onward, enable single evidence and resolve uncertain single choices when both clarification and abstention are allowed.",
    )
    parser.add_argument("--decoder", default="context", choices=("scalar", "context"))
    parser.add_argument(
        "--profile", choices=("pro", "flash"), help="v400 set reader, default pro"
    )
    args = parser.parse_args()
    version = json.loads((args.bundle / "manifest.json").read_bytes())["version"]
    extended = version in ("v378", "v400", "v431", "v443", "v467", "v483", "v525")
    opts = {}
    inkling = version in ("v483", "v525")
    if inkling:
        if not args.inkling_dir or not args.adapter_sha256:
            parser.error(f"{version} requires --inkling-dir and --adapter-sha256")
        opts.update(inkling_dir=args.inkling_dir, adapter_sha256=args.adapter_sha256)
    elif args.inkling_dir or args.adapter_sha256:
        parser.error("--inkling-dir and --adapter-sha256 require v483 or v525")
    if args.profile is not None and version != "v400":
        parser.error("--profile requires v400")
    if version in ("v431", "v443", "v467", "v483", "v525"):
        if not args.parent_bundle or not args.gemma_dir:
            parser.error(f"{version} requires --parent-bundle and --gemma-dir")
        if args.device not in ("auto", "mlx"):
            parser.error(f"{version} requires MLX. Use v400 for CPU inference.")
    elif args.parent_bundle or args.gemma_dir:
        parser.error(
            "--parent-bundle and --gemma-dir require v431, v443, v467, v483 or v525"
        )
    if (
        args.clarification_fallback
        and not extended
        and version not in CLARIFICATION_VERSIONS
    ):
        parser.error(
            "--clarification-fallback requires v321, v327, v339, v356, v378, v400, v431, v443, v467, v483 or v525"
        )
    if args.device == "mlx" and not extended and version not in DIRECT_VERSIONS:
        parser.error("--device mlx requires a direct text bundle")
    if extended or version in DIRECT_VERSIONS:
        if version in ("v431", "v443", "v467", "v483", "v525"):
            if version == "v525":
                from .expert_v525 import ExpertModel
            elif version == "v483":
                from .expert_v483 import ExpertModel
            elif version == "v467":
                from .expert_v467 import ExpertModel
            elif version == "v443":
                from .expert_v443 import ExpertModel
            else:
                from .expert import ExpertModel
            from .mlx_encoder import inference_cache

            stack.enter_context(inference_cache())
            runner = ExpertModel
            opts.update(parent_bundle=args.parent_bundle, gemma_dir=args.gemma_dir)
        elif version == "v400":
            from .dynamic import DynamicModel

            runner = DynamicModel
            opts["profile"] = args.profile or "pro"
        elif extended:
            from .extended import EnhancedModel

            runner = EnhancedModel
        else:
            runner = DirectModel
        model = runner(args.bundle, base_dir=args.base_dir, device=args.device, **opts)
        if inkling:
            stack.callback(model.close)
        settings = {
            "single_evidence": args.single_evidence,
            "pair_contrast": args.pair_contrast,
            "clarification_fallback": args.clarification_fallback,
        }
    else:
        if args.pair_contrast is not None:
            parser.error(
                "--pair-contrast requires v312, v316, v321, v327, v339 or v356"
            )
        if args.single_evidence:
            parser.error(
                "--single-evidence requires v312, v316, v321, v327, v339 or v356"
            )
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
