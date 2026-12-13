"""Accounting for the multi-select audit and projection study."""

import hashlib
import json
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
from tools.render_r456 import render

DATA = Path(__file__).resolve().parents[1] / "benchmarks"
D = json.loads((DATA / "r456-comparison.json").read_bytes())


class R456Audit(unittest.TestCase):
    def test_input_pins(self):
        self.assertEqual(set(D["inputs"]), {"v443-comparison", "v400-multiple-rivals"})
        for key, h in D["inputs"].items():
            self.assertEqual(
                hashlib.sha256((DATA / (key + ".json")).read_bytes()).hexdigest(), h
            )
        self.assertEqual(D["audit"]["fixture"], D["panels"]["multiple"]["fixture"])
        self.assertEqual(D["state"], "research")
        self.assertEqual(D["inkling_calls_at_runtime"], 0)
        self.assertEqual(D["projection_params"], 15363)

    def test_error_buckets(self):
        c = D["audit"]["covered"]
        for key in ("n", "positives", "correct", "positive_correct"):
            self.assertEqual(
                sum(g[key] for g in D["audit"]["by_size"].values()),
                c[
                    "positives"
                    if key == "n"
                    else "positive_correct"
                    if key == "correct"
                    else key
                ],
            )
        for d in [c, *D["audit"]["by_size"].values()]:
            self.assertEqual(
                d["exact"] + d["unnecessary_abstention"], d["if_positive_known"]
            )
            self.assertEqual(
                d["if_positive_known"] + d["wrong_count"], d["if_size_known"]
            )
            self.assertEqual(d["if_size_known"] + d["wrong_members"], d["positives"])
            self.assertEqual(
                d["correct"]
                + d.get("collapsed_recovered", 0)
                - d.get("collapsed_broken", 0),
                d["collapsed_correct"],
            )
        self.assertEqual(c["collapsed_correct"] - c["correct"], 2)
        self.assertEqual(c["n"] + D["audit"]["other"]["n"], 4412)
        self.assertEqual(c["correct"] + D["audit"]["other"]["correct"], 2717)
        for k, err in D["mistakes"].items():
            self.assertEqual(sum(err.values()) + D["models"][k]["exact"], 4412)

    def test_model_totals(self):
        self.assertEqual(
            {k: x["exact"] for k, x in D["models"].items()},
            {"v443": 2717, "r456": 2788, "jev": 3194, "ultra": 3459},
        )
        for m in D["models"].values():
            self.assertEqual(
                sum(x["correct"] for x in m["actions"].values()), m["exact"]
            )
            self.assertEqual(sum(x["n"] for x in m["actions"].values()), 4412)
            for measure in ("n", "correct"):
                self.assertEqual(
                    sum(x[measure] for x in m["sizes"].values()),
                    m["supported"][measure],
                )
                self.assertEqual(
                    sum(
                        m["actions"][a][measure]
                        for a in ("constraint_conflict", "selected")
                    ),
                    m["supported"][measure],
                )
            self.assertEqual(
                m["requests"]["requests"] + m["requests"]["multiple"], 4412
            )
            self.assertEqual(m["requests"]["multiple"], 922)
            self.assertAlmostEqual(m["accuracy"], m["exact"] / 4412)

    def test_retained_and_regressions(self):
        tr = D["training"]
        self.assertEqual(
            [tr[k]["exact"] for k in ("control", "retained", "teacher")],
            [172, 177, 213],
        )
        self.assertEqual(tr["n"], 633)
        self.assertEqual(D["capacity_control"]["retained"], {"trial": 177, "r456": 177})
        self.assertEqual(len(D["panels"]), 10)
        for p in D["panels"].values():
            a = p["changes"]
            self.assertEqual(a["gained"] - a["lost"], a["net"])
            self.assertEqual(p["v443"] + a["net"], p["r456"])
            self.assertTrue(0 <= p["r456"] <= p["n"])
        self.assertEqual(D["panels"]["contrast"]["changes"]["net"], -6)
        main = D["paired"]["v443"]
        self.assertEqual(main["decisions"]["net"], 71)
        self.assertGreater(main["decisions"]["interval_pp"][0], 0)
        self.assertLess(main["pairs"]["interval_pp"][0], 0)
        self.assertGreater(main["pairs"]["interval_pp"][1], 0)

    def test_chart(self):
        self.assertEqual(render(D), (DATA / "r456.svg").read_text(encoding="utf8"))
        for tr in [True, False]:
            self.assertTrue(ET.fromstring(render(D, tr)).tag.endswith("svg"))
