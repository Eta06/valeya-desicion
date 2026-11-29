"""Render a same-panel comparison chart without plotting dependencies."""
import argparse
import html
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("benchmarks/mac-matched.json"))
    p.add_argument("--output", type=Path, default=Path("benchmarks/v284-comparison.svg"))
    args = p.parse_args()
    panel = next(p for p in json.loads(args.input.read_bytes())["panels"] if p["version"] == "v284")
    labels = {"v257": "V257 reference", "batched_temporal_v275": "V275 batched",
              "alignment_stock": "V284 fragment alignment", "laya_multilingual": "Laya multilingual"}
    entries = {row["method"]: row for row in panel["results"]}
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 365" role="img" aria-labelledby="title desc">',
              '<title id="title">V284 Mac benchmark</title>',
              '<desc id="desc">Exact decisions and warm p95 latency from the same requests.</desc>',
              '<rect width="900" height="365" rx="14" fill="#f8fafc"/>',
              '<g fill="#17263c" font-family="system-ui, sans-serif">',
              '<text x="27" y="43" font-size="25" font-weight="700">V284 action alignment</text>',
              '<text x="27" y="69" font-size="14">Apple M4 Max · 33 inputs · 39 decisions · 99 warm timings per arm</text>',
              '<text x="248" y="112" font-size="15" font-weight="600">Exact decisions · out of 39</text>',
              '<text x="582" y="112" font-size="15" font-weight="600">p95 latency · milliseconds</text>']
    for i, (method, title) in enumerate(labels.items()):
        y = 152 + i * 51
        row = entries[method]
        color = "#12696b" if method == "alignment_stock" else "#4c6b9b"
        scores = [(248, row["correct"] / row["total"], f'{row["correct"]}/{row["total"]}'),
                  (582, row["p95_ms"] / 100, f'{row["p95_ms"]:.2f} ms')]
        pieces.append(f'<text x="27" y="{y+15}" font-size="14">{html.escape(title)}</text>')
        for x, proportion, stat in scores:
            bar = 202 * proportion
            pieces.extend((f'<rect x="{x}" y="{y}" width="202" height="20" rx="4" fill="#e1e9f1"/>',
                           f'<rect x="{x}" y="{y}" width="{bar:.2f}" height="20" rx="4" fill="{color}"/>',
                           f'<text x="{x+211}" y="{y+15}" font-size="13">{stat}</text>'))
    args.output.write_text("\n".join((*pieces, "</g></svg>")) + "\n")


if __name__ == "__main__":
    main()
