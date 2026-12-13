"""Plot only the models that answered all 3,423 reconstructed questions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
base = json.loads((ROOT / "r306-r308-benchmark.json").read_bytes())
router = json.loads((ROOT / "r309-tool-audit.json").read_bytes())
if router["when2call_sha256"] != base["when2call_sha256"]:
    raise ValueError("Inconsistent test data")

rows = {n: m["direct"]["when2call"] for n, m in base["measurements"].items()}
rows["R309 tool ranker"] = router["measurements"]["context"]
names = list(rows)
colors = ["#536b82", "#186aaf", "#536b82", "#536b82", "#03735e"]
ink = "#193047"
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.35), sharey=True)
fig.subplots_adjust(left=.195, right=.982, top=.71, bottom=.19, wspace=.12)
fig.text(.035, .89, "Choosing a reply for a tool request", color=ink, weight="bold", fontsize=18)
fig.text(.035, .81, "When2Call   /   English   /   Four replies per question   /   Local evaluation",
         color="#475f74", fontsize=10.5)
for ax, title, key in zip(axes, ["Correct answers", "Every variant correct"],
                          ["exact", "source_families_exact"]):
    ax.set_title(title, loc="left", fontsize=12, color=ink, weight="bold", pad=8)
    ax.set(xticks=[0, 25, 50, 75, 100], xlim=(0, 101))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_yticks(range(5), names[::-1])
    ax.grid(axis="x", color="#e1e7ed", lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7, labelsize=10, colors="#395168")
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, (name, color) in enumerate(zip(names, colors)):
        h, n = rows[name][key]
        if n != (3423 if key == "exact" else 1295):
            raise ValueError("Missing questions")
        value = 100*h/n
        ax.barh(4-i, value, color=color, height=.56)
        ax.text(value+1.5, 4-i, f"{h:,}/{n:,}", va="center", fontsize=10, color=ink,
                weight="bold" if i == 4 else "normal")
fig.text(.035, .035, "R309 uses separate task-specific training. Each family contains two or three related requests.",
         color="#475f74", fontsize=10)
plt.rcParams["svg.hashsalt"] = "valeya-tool-audit"
svg = ROOT / "r309-tools.svg"
fig.savefig(svg, metadata={"Date": None}, facecolor="white")
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
