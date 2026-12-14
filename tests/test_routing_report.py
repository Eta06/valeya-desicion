"""Recompute the routing and speed report using only checked-in results."""

from hashlib import sha256
import json, unittest, statistics
from pathlib import Path
from xml.etree import ElementTree
from random import Random
from tools.render_routing import render

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


def unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("Duplicate key")
    return dict(pairs)


def evidence(key):
    return json.loads((ROOT / key).read_bytes(), object_pairs_hook=unique)


def check_trace(case, t, order):
    case.assertEqual(
        (t["warmup"], t["requests"], t["decisions"], t["power"]),
        (12, 256, 327, "AC Power"),
    )
    sr = t["samples"]
    case.assertEqual(len(sr), 256)
    case.assertEqual(sum(r["decisions"] for r in sr), 327)
    case.assertEqual(list(t["results"]), order)
    rng = Random(t["seed"])
    for _ in range(12):
        rng.sample(order, len(order))
    for r in sr:
        case.assertEqual(r["order"], rng.sample(order, len(order)))
        case.assertEqual(r["order"], list(r["measure"]))
        case.assertEqual(set(r), {"decisions", "order", "measure"})
        for m in r["measure"].values():
            case.assertEqual(set(m), {"ms", "calls", "menu", "compact", "delta"})
            case.assertGreater(m["ms"], 0)
            case.assertTrue(0 <= m["delta"] < 0.0002)
    for name, v in t["results"].items():
        trace = [r["measure"][name] for r in sr]
        seconds = [r["ms"] for r in trace]
        base = [r["measure"]["v483"]["ms"] for r in sr]
        p = statistics.quantiles(seconds, n=100, method="inclusive")
        case.assertAlmostEqual(v["mean_ms"], statistics.mean(seconds), places=6)
        case.assertAlmostEqual(v["sum_s"], sum(seconds) / 1000, places=6)
        for q, i in zip(v["p50_p95_p99_ms"], (49, 94, 98), strict=True):
            case.assertAlmostEqual(q, p[i], places=6)
        for a, b in [
            ("calls", "calls"),
            ("menu", "extra_menus"),
            ("compact", "compact"),
        ]:
            case.assertEqual(sum(r[a] for r in trace), v[b])
        if name != "v483":
            delta = [a - b for a, b in zip(seconds, base, strict=True)]
            paired = v["paired_delta"]
            case.assertEqual(sum(x < 0 for x in delta), paired["faster"])
            case.assertAlmostEqual(
                statistics.median(delta), paired["median_ms"], places=6
            )
            case.assertAlmostEqual(statistics.mean(delta), paired["mean_ms"], places=6)


class RouteStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = evidence("r509-routing.json")
        cls.old = evidence("v483-comparison.json")

    def test_shared_inputs(self):
        d = self.d
        self.assertEqual(d["new_hosted_calls"], 0)
        self.assertEqual(
            d["comparisons"]["baseline"],
            sha256((ROOT / "v483-comparison.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(len(d["panels"]), 10)
        self.assertEqual(sum(x["n"] for x in d["panels"].values()), 6715)
        for name, p in d["panels"].items():
            old = self.old["panels"][name]
            self.assertEqual(p["fixture"], old["fixture"])
            for key in ("v483", "R477-full"):
                for field in ("exact", "inkling", "additional"):
                    self.assertEqual(p[key][field], old[key][field])
            self.assertEqual(p["R505"]["exact"], p["v483"]["exact"])
            self.assertEqual(p["R505"]["compact"], p["v483"]["additional"])
            self.assertEqual(p["R505"]["inkling"], p["v483"]["inkling"])
        self.assertEqual(
            sum(x["R505"]["additional"] for x in d["panels"].values()), 277
        )
        self.assertEqual(d["compact"]["changed"], 0)
        for k, q in d["models"].items():
            if k in self.old["models"]:
                self.assertEqual(q, {f: self.old["models"][k][f] for f in q})
            self.assertEqual(
                sum(x["correct"] for x in q["actions"].values()), q["exact"]
            )
            self.assertEqual(sum(x["n"] for x in q["actions"].values()), 4412)
            self.assertEqual(
                sum(x["correct"] for x in q["sizes"].values()),
                q["supported"]["correct"],
            )
            self.assertEqual(q["sizes"]["1"]["n"], 497)
            self.assertEqual(
                sum(x["correct"] for x in q["language"].values()), q["exact"]
            )
            if k not in ("jev", "ultra"):
                self.assertEqual(d["panels"]["multiple"][k]["exact"], q["exact"])

    def test_quality_and_training(self):
        d = self.d
        self.assertEqual(
            {k: [n for n, p in q.items() if not p] for k, q in d["checks"].items()},
            {"R498": ["exact"], "R509": ["contrast"], "R511": ["contrast"]},
        )
        for k in ("v483", "r498", "full", "jev", "ultra"):
            pair = d["paired"][k]["decisions"]
            ref = {"r498": "R498", "full": "R477-full"}.get(k, k)
            self.assertEqual(pair["net"], pair["gained"] - pair["lost"])
            self.assertEqual(
                pair["net"], d["models"]["R509"]["exact"] - d["models"][ref]["exact"]
            )
        t = d["training"]
        for lane in t.values():
            for row in lane.values():
                if isinstance(row, dict):
                    self.assertEqual(sum(row["counts"].values()), row["n"])
                    self.assertEqual(
                        row["positive"],
                        sum(n for k, n in row["counts"].items() if int(k) > 0),
                    )
        self.assertEqual(t["named"]["development"]["counts"]["1"], 65)
        self.assertEqual(t["described"]["original"]["counts"].get("1", 0), 0)
        self.assertEqual(t["described"]["addition"]["counts"]["1"], 100)
        self.assertAlmostEqual(t["described"]["weighted_one_fraction"], 0.1875)

    def test_speed(self):
        t = self.d["timing"]
        check_trace(self, t, ["v483", "R498", "R509", "R477-full", "R505"])
        for a, b in zip(self.old["timing"]["samples"], t["samples"], strict=True):
            self.assertEqual(a["decisions"], b["decisions"])
            self.assertEqual(
                a["measure"]["v483"]["menu"], b["measure"]["R505"]["compact"]
            )
            self.assertEqual(
                a["measure"]["v483"]["calls"], b["measure"]["R505"]["calls"]
            )

    def test_figure(self):
        self.assertEqual(render(self.d), (ROOT / "r509.svg").read_text())
        ElementTree.fromstring(render(self.d, True))


if __name__ == "__main__":
    unittest.main()
