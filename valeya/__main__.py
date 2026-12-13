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
    parser.add_argument("--decoder", default="context", choices=("scalar", "context"))
    args = parser.parse_args()
    version = json.loads((args.bundle / "manifest.json").read_bytes())["version"]
    if version == "v312":
        from .direct import DirectModel
        model = DirectModel(args.bundle, base_dir=args.base_dir, device=args.device)
    else:
        model = DecisionModel(args.bundle, base_dir=args.base_dir, device=args.device, decoder=args.decoder)
    print(json.dumps(model.predict(json.loads(args.request.read_bytes())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
