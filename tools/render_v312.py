"""Render the V312 public chart from verified aggregate records."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parents[1] / "benchmarks"
data = json.loads((folder / "v312-laya.json").read_bytes())["measurements"]
parser = argparse.ArgumentParser()
parser.add_argument("--with-policy", action="store_true")
include_policy = parser.parse_args().with_policy
names = list(data)
order = [names[i] for i in [0, 1, 3, 4, 2, 5]]
if include_policy:
    slices = json.loads((folder / "r313-slices.json").read_bytes())
    if (
        slices["live_sha256"]
        != json.loads((folder / "v312-laya.json").read_bytes())["live_sha256"]
    ):
        raise ValueError("Different panels")
    data["V312 + R313"] = slices
    order.insert(4, "V312 + R313")
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "valeya312"})
fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), sharey=True)
fig.subplots_adjust(left=0.225, right=0.97, top=0.72, bottom=0.20, wspace=0.18)
fig.text(
    0.038,
    0.898,
    "What changed on the same 353 decisions?",
    size=18,
    weight="bold",
    color="#152433",
)
fig.text(
    0.038,
    0.825,
    (
        "The optional R313 reader adds 38 correct answers on the other menus, all in single-choice questions."
        if include_policy
        else "The natural panel accounts for all 23 additional correct answers from V292 direct to V312 direct."
    ),
    size=11,
    color="#46596d",
)
for ax, natural, title, limit in zip(
    axes, (True, False), ("Natural menus  ·  209", "Other menus  ·  144"), (209, 144)
):
    ax.set_title(title, loc="left", pad=10, fontsize=12, color="#193952", weight="bold")
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(length=0, pad=8, labelsize=10, colors="#385470")
    ax.grid(axis="x", color="#e3eaf0", linewidth=0.75)
    ax.set_axisbelow(True)
    ax.set_yticks(range(len(order) - 1, -1, -1), order)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axhline(1.5, color="#c0cdd9", linewidth=0.8)
    for j, name in enumerate(order):
        items = [
            v for k, v in data[name]["by_source"].items() if ("natural" in k) == natural
        ]
        count, total = map(sum, zip(*items))
        assert total == limit
        val = 100 * count / total
        color = (
            "#007564"
            if name == ("V312 + R313" if include_policy else "V312 direct")
            else "#275987"
            if "workflow" in name
            else "#8599ab"
        )
        ax.barh(len(order) - 1 - j, val, height=0.58, color=color)
        ax.text(
            val + 1.6,
            len(order) - 1 - j,
            f"{count}  ({val:.1f}%)",
            va="center",
            color="#1c3043",
            size=10,
            weight="bold",
        )
fig.text(
    0.038,
    0.065,
    "Exact status and complete answer set required. Workflows include an extra single-choice reviewer.",
    size=10,
    color="#445970",
)
path = folder / ("r313.svg" if include_policy else "v312.svg")
fig.savefig(path, metadata={"Date": None}, facecolor="white")
path.write_text(
    "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
)
