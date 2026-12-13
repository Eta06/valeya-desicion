"""Independently recompute latency summaries from paired observations and verify accuracy sources."""

from pathlib import Path
from collections import Counter
from statistics import mean, median
from xml.etree import ElementTree
import unittest, hashlib, json, math

from tools.render_r461 import render

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
DATA = json.loads((ROOT / "r461-timing.json").read_bytes())
ROWS = DATA["profiles"]


def percentile(xs, q):
    a = sorted(xs)
    i = (len(a) - 1) * q
    j = int(i)
    return a[j] + (i - j) * (a[min(j + 1, len(a) - 1)] - a[j])


class LocalRun(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(DATA["version"], "research")
        self.assertEqual(DATA["new_hosted_calls"], 0)
        self.assertEqual(DATA["power"], "AC Power")
        self.assertEqual(DATA["requests"], 256)
        self.assertEqual(DATA["skip"], 12)
        self.assertEqual(DATA["quality_decisions"], 4412)
        self.assertEqual(set(ROWS), {"v443", "full", "selective", "r456"})
        for n, h in DATA["inputs"].items():
            raw = (ROOT / (n + ".json")).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), h)
            t = json.loads(raw)
            self.assertEqual(t["panels"]["multiple"]["fixture"], DATA["fixture"])
            for k in set(ROWS) & set(t["models"]):
                self.assertEqual(t["models"][k]["exact"], ROWS[k]["exact"])
        self.assertEqual(DATA["replay"]["changes"], 0)
        self.assertEqual(DATA["replay"]["counts_per_profile"], 6715)
        self.assertLess(DATA["replay"]["maximum_error"], 2.0e-4)

    def check_times(self, xs, m):
        self.assertEqual(m["n"], len(xs))
        self.assertTrue(all(x > 0 and math.isfinite(x) for x in xs))
        self.assertAlmostEqual(mean(xs), m["mean_ms"])
        self.assertAlmostEqual(sum(xs) / 1000, m["sum_s"])
        for q, t in zip([0.50, 0.95, 0.99], m["p50_p95_p99_ms"], strict=True):
            self.assertAlmostEqual(percentile(xs, q), t)

    def test_timings(self):
        for k, m in ROWS.items():
            a, b = m["ms"], m["extra_calls"]
            self.assertEqual(len(a), DATA["requests"])
            self.assertEqual(len(a), len(b))
            self.check_times(a, m)
            self.assertEqual(m["any_call"], sum(bool(n) for n in b))
            self.assertEqual(m["calls"], sum(b))
            self.assertEqual(max(b), m["peak_calls"])
            self.assertLessEqual(m["worst_confidence_delta"], 2.0e-4)
            self.assertEqual(
                {str(n): count for n, count in Counter(b).items()},
                {n: r["n"] for n, r in m["by_calls"].items()},
            )
            for n, r in m["by_calls"].items():
                self.check_times(
                    [t for t, l in zip(a, b, strict=True) if l == int(n)], r
                )
            if k != "v443":
                diff = [t - q for t, q in zip(a, ROWS["v443"]["ms"], strict=True)]
                g = m["paired_delta"]
                self.assertAlmostEqual(mean(diff), g["mean_ms"])
                self.assertAlmostEqual(median(diff), g["median_ms"])
                self.assertEqual(sum(x < 0 for x in diff), g["faster"])
        for k in ("v443", "r456"):
            self.assertEqual(ROWS[k]["calls"], 0)
        for n, f in zip(
            ROWS["selective"]["extra_calls"], ROWS["full"]["extra_calls"], strict=True
        ):
            self.assertTrue(0 <= n <= f <= 2)

    def test_depth(self):
        d = DATA["depth_test"]
        self.assertEqual(d["3"]["sets_changed"], 0)
        self.assertEqual(d["3"]["current"]["n"], 24)
        self.assertEqual(d["1"], dict(n=0, status="runtime_rejected"))
        exp = d["2"]
        a, b = exp["reference"], exp["current"]
        self.assertEqual(a["n"], b["n"])
        self.assertEqual(a["n"], 64)
        self.assertFalse(exp["qualified"])
        self.assertAlmostEqual(
            exp["speed_ratio"], b["p50_p95_ms"][0] / a["p50_p95_ms"][0]
        )
        self.assertLess(b["pair"], a["pair"] - 0.12)
        self.assertEqual((a["native"], b["native"]), (37, 0))

    def test_chart(self):
        self.assertEqual((ROOT / "r461.svg").read_text(), render(DATA))
        for tr in (True, False):
            doc = ElementTree.fromstring(render(DATA, tr))
            self.assertEqual(doc.attrib.get("role"), "img")
            self.assertIn("R456", "".join(doc.itertext()))
