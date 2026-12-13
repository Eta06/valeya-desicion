"""Validate published comparisons without importing model code or using a private fixture."""

import json, unittest
from pathlib import Path
from xml.etree import ElementTree

BASE = Path(__file__).resolve().parents[1] / "benchmarks"


def data(name):
    return json.loads((BASE / f"{name}.json").read_bytes())


class SmallModels(unittest.TestCase):
    def test_ordering(self):
        raw = data("r419-open")
        self.assertEqual(raw["cohort"]["split"], "training")
        self.assertEqual(raw["cohort"]["counts"], [64] * 3)
        self.assertEqual(len(raw["ordering"]), 9)
        root = ElementTree.parse(BASE / "r419-open.svg").getroot()
        words = list(root.itertext())
        for x in raw["ordering"]:
            m = x["measures"][x["main"]]
            self.assertEqual(m["n"], 192)
            self.assertEqual(
                m["oracle"], sum(v["oracle"] for v in m["by_count"].values())
            )
            self.assertAlmostEqual(
                m["pair"], sum(v["pair"] * v["n"] for v in m["by_count"].values()) / 192
            )
            for s in [
                x["name"],
                f"{m['pair']:.1%}",
                str(m["oracle"]),
                *[f"{v:.1f}" for v in m["p50_p95_ms"]],
            ]:
                self.assertIn(s, words)
        for r in raw["storage"]:
            self.assertRegex(r["revision"], r"^[a-f0-9]{40}$")
            self.assertGreater(r["all_safetensors_bytes"], 0)

    def test_quantization(self):
        study = data("r419-open")
        d = study["conversion"]
        self.assertAlmostEqual(
            (d["packed"] + d["task"]) / (d["original"] + d["task"]), d["ratio"]
        )
        self.assertEqual(round(100 * (1 - d["ratio"]), 1), 71.4)
        p = study["precision"]["results"]["forward"]
        self.assertEqual(
            (p["bf16"]["oracle"], p["w4"]["oracle"], p["changes"]), (38, 38, 12)
        )

    def test_multiple(self):
        ref = data("v400-local-mlx-flash")["checks"]
        q = data("r418-flash")
        pace = data("r418-time")
        self.assertEqual(q["api_calls"], 0)
        self.assertEqual(set(q["panels"]), set(ref))
        for name, s in q["panels"].items():
            self.assertEqual(s["fixture"], ref[name]["fixture"])
            self.assertEqual(s["base"], ref[name]["exact"])
            self.assertEqual(s["decisions"], ref[name]["n"])
        m = q["panels"]["multiple"]
        self.assertEqual(m["fixture"], pace["fixture"])
        self.assertEqual(
            m["exact"] - m["base"], m["changed"]["wins"] - m["changed"]["losses"]
        )
        self.assertEqual(m["quality"]["candidate"]["exact"], 2165)
        self.assertEqual(m["quality"]["candidate"]["requests"]["multiple_exact"], 185)
        self.assertEqual(len(set(x["n"] for x in pace["profiles"].values())), 1)
        self.assertEqual(pace["profiles"]["flash"]["n"], 3490)
        self.assertEqual(data("r419-errors")["cohorts"]["total"]["r418"], m["exact"])

    def test_whole_sets(self):
        a, b = [data("r417-" + k) for k in ["pocket", "w4"]]
        self.assertEqual(a["cohort"], b["cohort"])
        for r in (a, b):
            for panel in r["measures"].values():
                for arm in ("joint", "combined"):
                    x = panel[arm]
                    self.assertEqual(sum(x["predicted"]), 192)
                    self.assertEqual(sum(x["by_status"]), x["exact"])
                    self.assertGreaterEqual(x["size"], x["exact"])
                    self.assertTrue(all(0 <= n <= 32 for n in x["by_status"]))
