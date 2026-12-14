"""Check the decomposition into single-question and two-question requests."""

from pathlib import Path
import json, unittest
import hashlib
from math import isfinite

REPORTS = Path(__file__).resolve().parents[1] / "benchmarks"
PROOF = REPORTS / "v483-comparison.json"
D = json.loads((REPORTS / "r503-request-gaps.json").read_bytes())
Q = json.loads(PROOF.read_bytes())


class RequestGaps(unittest.TestCase):
    def test_results(self):
        self.assertEqual(
            D["comparison"], hashlib.sha256(PROOF.read_bytes()).hexdigest()
        )
        self.assertEqual(D["fixture"], Q["panels"]["multiple"]["fixture"])
        self.assertEqual(D["new_calls"], 0)
        for name, data in D["models"].items():
            old = Q["models"][name]
            r = data["results"]
            one, paired, both, whole = [
                r[k]
                for k in (
                    "single_request",
                    "paired_decisions",
                    "both_correct",
                    "entire_request",
                )
            ]
            self.assertEqual(
                [one["n"], paired["n"], both["n"], whole["n"]], [2568, 1844, 922, 3490]
            )
            self.assertEqual(whole["correct"], old["requests"]["exact"])
            self.assertEqual(one["correct"] + both["correct"], whole["correct"])
            self.assertEqual(one["correct"] + paired["correct"], old["exact"])
            self.assertEqual(sum(v["n"] for v in data["by_size"].values()), 4412)
            self.assertEqual(
                sum(v["correct"] for v in data["by_size"].values()), old["exact"]
            )
            self.assertEqual(sum(data["errors"].values()), 4412 - old["exact"])
            p = data["pairs"]
            self.assertEqual(p["one_right"] + 2 * p["both_right"], paired["correct"])
            self.assertEqual(p["one_right"] + p["neither_right"] + p["both_right"], 922)
            self.assertEqual(
                p["first_correct"] + p["second_correct"], paired["correct"]
            )
            self.assertEqual(
                p.get("same_menu", 0) + p.get("different_or_nonunique_menus", 0), 922
            )
            self.assertEqual(
                sum(data["repeated_prediction"].values()),
                p.get("unchanged_when_must_change", 0),
            )
            for a in data["adjusted"].values():
                self.assertTrue(0 < a["in_pairs"] <= 1844)
                self.assertTrue(0 < a["as_single"] <= 2568)
                self.assertAlmostEqual(
                    100 * (a["pair_observed"] - a["single_at_pair_mix"]),
                    a["point_difference"],
                )

    def test_differences(self):
        for name, pairs in D["paired"].items():
            self.assertEqual(set(pairs), {"jev", "ultra"})
            for provider, obs in pairs.items():
                for k, x in obs.items():
                    model = D["models"][name]["results"][k]
                    other = D["models"][provider]["results"][k]
                    self.assertEqual(x["correct"], model["correct"])
                    self.assertEqual(x["reference"], other["correct"])
                    self.assertEqual(x["n"], other["n"])
                    self.assertEqual(x["net"], x["won"] - x["lost"])
                    self.assertEqual(x["net"], x["correct"] - x["reference"])
                    self.assertAlmostEqual(x["points"], 100 * x["net"] / x["n"])
                    lo, hi = x["interval"]
                    self.assertTrue(
                        isfinite(lo) and isfinite(hi) and lo <= x["points"] <= hi
                    )
                self.assertEqual(
                    obs["single_request"]["net"] + obs["paired_decisions"]["net"],
                    Q["models"][name]["exact"] - Q["models"][provider]["exact"],
                )
                self.assertEqual(
                    obs["single_request"]["net"] + obs["both_correct"]["net"],
                    obs["entire_request"]["net"],
                )

    def test_order_and_isolation(self):
        x = D["isolation"]
        self.assertEqual(x["decisions"], 2 * x["requests"])
        self.assertEqual(x["hosted_calls"], 0)
        self.assertEqual(set(x["results"]), {"archive", "reversed", "separate"})
        for trial in x["results"].values():
            for measure in ["actions", "paths", "requests_above_tolerance"]:
                self.assertEqual(trial[measure], 0)
            self.assertTrue(0 <= trial["max_confidence"] < x["tolerance"])
        self.assertEqual(
            x["weights"],
            "27202b489df3bb5064d9a726f1aabe9e4d2aed51d53fcb0e54ea34cd9a617f21",
        )

    def test_contrast(self):
        x = D["contrast"]
        self.assertEqual(x["fixture"], D["fixture"])
        self.assertFalse(x["accepted"])
        self.assertFalse(x["checks"]["same"])
        self.assertFalse(x["checks"]["exact"])
        self.assertLess(x["same"]["updated"], x["same"]["original"])
        self.assertEqual(
            x["same"]["updated"] - x["same"]["original"],
            x["same"]["recovered"] - x["same"]["wrong_turns"],
        )
        self.assertEqual(x["exact"], x["missing"] + x["none"] + x["supported"])
        self.assertEqual(x["exact"] - Q["models"]["v483"]["exact"], x["delta"]["net"])
        self.assertEqual(x["delta"]["net"], x["delta"]["gained"] - x["delta"]["lost"])
        self.assertEqual(
            x["fully_correct"] - D["models"]["v483"]["pairs"]["both_right"],
            x["interval"]["pairs"]["net"],
        )
        self.assertFalse(x["followup"]["qualified"])
        self.assertLess(x["followup"]["after"], x["followup"]["before"])

    def test_render(self):
        import runpy
        from xml.etree import ElementTree

        render = runpy.run_path(str(REPORTS.parent / "tools/render_request_gaps.py"))[
            "render"
        ]
        self.assertEqual(render(D), (REPORTS / "r503.svg").read_text())
        for tr in [True, False]:
            doc = ElementTree.fromstring(render(D, tr))
            self.assertIn("257", " ".join(doc.itertext()))
