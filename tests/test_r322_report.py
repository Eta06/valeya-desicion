"""Verify the public aggregate records without private training data."""

import json
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


class TripletStudy(TestCase):
    def test_inventory(self):
        m = load("r322-manifest")
        self.assertEqual(m["distribution"], dict(train=480, dev=120))
        self.assertEqual(m["family_count"] * 3, m["accepted"])
        self.assertGreaterEqual(m["agreed"], m["accepted"])
        self.assertEqual(m["exact_overlap"], 0)
        self.assertEqual(
            m["inventory"]["benchmark_fixtures"]["unique_decisions"], 14518
        )
        self.assertEqual(
            m["inventory"]["synthetic_candidate_training"]["unique_decisions"], 9470
        )
        self.assertLess(m["maximum"]["centered_history"], 0.54)
        self.assertLess(m["maximum"]["centered_unrelated"], 0.54)
        self.assertLess(m["maximum"]["semantic_history"], 0.855)
        self.assertLess(m["maximum"]["within_family"], 0.965)
        self.assertLess(
            sum(v["usd"] + v.get("held", 0) for v in m["usage"].values()), 22.0
        )

    def test_bodies(self):
        r = load("r322-benchmark")
        self.assertEqual(load("r322-manifest")["sha256"], r["data"]["source"])
        self.assertEqual(r["fits"]["valeya"]["order"], r["fits"]["bilge"]["order"])
        for name, fit in r["fits"].items():
            self.assertGreater(fit["l2"], 0)
            self.assertGreater(fit["parameters"], 3_000_000)
            self.assertNotEqual(fit["checkpoint"], fit["parent"])
            for key in ("baseline", "before", "after"):
                self.assertEqual(fit[key]["triple"][1], 40)
                self.assertEqual(fit[key]["exact"][1], 721)
            p = r["tydi"][name]
            self.assertEqual(
                p["matched"] - r["tydi"]["r321"]["matched"], p["vs_r321"]["net"]
            )

    def test_controls(self):
        r = load("r322-benchmark")
        live = load("r322-interleaved")
        self.assertEqual(live["fixture"], load("v321-verification")["fixture"])
        for split, info in r["results"].items():
            ref = load("r321-benchmark")["results"][split]
            self.assertEqual(info["routed"], ref["routed"])
            self.assertEqual(
                info["scores"]["r321"]["exact"], ref["unadjusted"]["exact"]
            )
            for model, d in info["scores"].items():
                good, n = d["exact"]
                self.assertEqual(sum(d["predicted"].values()), n)
                self.assertEqual(sum(k[0] for k in d["by_status"].values()), good)
                self.assertEqual(
                    good - ref["unadjusted"]["exact"][0], d["gained"] - d["lost"]
                )
                if model in r["fits"]:
                    self.assertLessEqual(d["gained"] + d["lost"], info["routed"])
                if split in live["splits"]:
                    t = live["splits"][split][model]
                    self.assertEqual(n, t["n"])
                    self.assertLessEqual(
                        abs(good - t["correct"]), t["changed_decisions"]
                    )
                    self.assertGreater(t["p50"], 0)
                    self.assertGreaterEqual(t["p95"], t["p50"])
