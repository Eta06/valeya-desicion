"""Regenerate the two figures and validate the published aggregates offline."""

import json
from pathlib import Path
from statistics import mean, quantiles
import unittest
from xml.etree import ElementTree

from tools.render_v525 import render

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
REPORT = json.loads((DATA / "v525-comparison.json").read_bytes())


class Report(unittest.TestCase):
    def test_exact_counts(self):
        models = REPORT["models"]
        for name, expected in (
            ("v525", 3005),
            ("v483", 2899),
            ("jev", 3194),
            ("ultra", 3459),
        ):
            row = models[name]
            self.assertEqual((row["exact"], row["questions"]), (expected, 4412))
            self.assertAlmostEqual(row["accuracy"], expected / 4412)
            for field in ("language", "actions"):
                entries = row[field].values()
                self.assertEqual(sum(e["correct"] for e in entries), expected)
                self.assertEqual(sum(e["n"] for e in entries), 4412)
            self.assertEqual(
                sum(e["correct"] for e in row["sizes"].values()),
                row["supported"]["correct"],
            )
            r = row["requests"]
            self.assertEqual((r["requests"], r["multiple"]), (3490, 922))
        paired = REPORT["paired"]["v483"]
        for key, inc in (("decisions", 106), ("pairs", 20)):
            p = paired[key]
            self.assertEqual(p["gained"] - p["lost"], inc)
            self.assertGreater(p["interval_pp"][0], 0)
        self.assertTrue(all(REPORT["checks"].values()))
        self.assertEqual(REPORT["new_hosted_calls"], 0)

    def test_archive(self):
        meta = json.loads((DATA / "v525-model-manifest.json").read_bytes())
        self.assertEqual(REPORT["bundle_sha256"], meta["sha256"])
        self.assertEqual(
            REPORT["replay"]["decisions"],
            sum(p["n"] for p in REPORT["panels"].values()),
        )
        self.assertEqual(REPORT["replay"]["decisions"], 6715)
        self.assertEqual(REPORT["replay"]["changes"], 0)
        self.assertEqual(REPORT["smoke"]["route_changes"], 0)
        self.assertEqual(REPORT["smoke"]["action_changes"], 0)
        self.assertEqual(REPORT["smoke"]["decisions"], 120)
        for run in ("replay", "smoke"):
            self.assertEqual(REPORT[run]["archive"], meta["sha256"])
            self.assertLess(REPORT[run]["maximum_error"], 2e-4)
        self.assertIn(meta["sha256"], (ROOT / "docs/releases/v525.md").read_text())

    def test_latency(self):
        t = REPORT["timing"]
        s = t["samples"]
        self.assertEqual(len(s), 256)
        self.assertEqual(sum(x["decisions"] for x in s), 327)
        for key, row in t["results"].items():
            vals = [x["measure"][key] for x in s]
            for k, target in (
                ("calls", "calls"),
                ("menu", "extra_menus"),
                ("exact", "exact"),
            ):
                self.assertEqual(sum(r[k] for r in vals), row[target])
            durations = [r["ms"] for r in vals]
            self.assertAlmostEqual(mean(durations), row["mean_ms"], places=5)
            percentiles = quantiles(durations, n=100, method="inclusive")
            for i, value in zip((49, 94, 98), row["p50_p95_p99_ms"], strict=True):
                self.assertAlmostEqual(percentiles[i], value, places=5)
        self.assertEqual(
            sum(x["measure"]["v525"]["ms"] < x["measure"]["v483"]["ms"] for x in s), 159
        )

    def test_figures(self):
        for tr, path in ((False, "v525.svg"), (True, "v525-tr.svg")):
            chart = (DATA / path).read_text()
            ElementTree.fromstring(chart)
            self.assertEqual(chart, render(REPORT, tr))
