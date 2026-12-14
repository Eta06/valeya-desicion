"""Sanity checks using only public aggregates and historical scores."""

from pathlib import Path
import json, re, unittest
from xml.etree import ElementTree
from tools.render_coverage import render

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "benchmarks"


def unique(data):
    if len(data) != len(dict(data)):
        raise ValueError("Duplicate key")
    return dict(data)


def read(name):
    return json.loads((B / name).read_bytes(), object_pairs_hook=unique)


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read("r521-coverage.json")
        cls.old = read("r509-routing.json")
        cls.scores = cls.data["totals"]
        cls.systems = ("v483", "R509", "R477-full", "jev", "ultra")

    def test_archive(self):
        d = self.data
        s = self.scores["all"]
        self.assertEqual(d["hosted_calls"], 0)
        self.assertEqual(self.old["panels"]["multiple"]["fixture"], d["fixture"])
        self.assertEqual((s["n"], s["requests"]), (4412, 3490))
        for k in self.systems:
            self.assertEqual(s[k], self.old["models"][k]["exact"])
            self.assertEqual(
                d["errors"][k]["all"]["fully_correct"],
                self.old["models"][k]["requests"]["exact"],
            )

    def test_disjoint(self):
        s = self.scores
        for k in s["all"]:
            self.assertEqual(s["union"][k] + s["remainder"][k], s["all"][k])
            self.assertEqual(
                s["union"][k] + s["two_select_digits"][k],
                s["numbers2"][k] + s["select_twice"][k],
            )
            self.assertEqual(
                s["remainder"][k], s["alone_other"][k] + s["other_pair_other"][k]
            )
            self.assertEqual(
                s["union"][k],
                s["two_select_other"][k]
                + s["two_select_digits"][k]
                + s["alone_digits"][k]
                + s["other_pair_digits"][k],
            )
            self.assertEqual(
                s["pair"][k], s["all"][k] - s["alone_digits"][k] - s["alone_other"][k]
            )
        self.assertEqual(s["both_singleton"], s["two_select_both_one"])
        for tag, rec in self.data["blocks"].items():
            self.assertEqual(sum(rec["by_locale"].values()), s[tag]["requests"])
            self.assertEqual(rec["unique_texts"], s[tag]["requests"])
            self.assertLessEqual(rec["sources"], rec["unique_texts"])
            for k in self.systems:
                self.assertEqual(sum(rec["actions"][k].values()), s[tag]["n"])
                self.assertEqual(rec["actions"][k]["correct"], s[tag][k])
            for k, (a, b) in rec["intervals"].items():
                left, right = k.split("_")
                point = s[tag][left] - s[tag][right]
                paired = self.data["bootstrap"]["paired"][tag][k]
                self.assertEqual((paired["net"], paired["n"]), (point, s[tag]["n"]))
                for lo, hi in [(a, b), paired["interval_pp"]]:
                    self.assertTrue(
                        -100 <= lo <= 100 * point / s[tag]["n"] <= hi <= 100
                    )

    def test_action_accounting(self):
        d = self.data
        for k in self.systems:
            a = d["supported"][k]
            for field in ("n", "correct", "ask", "none", "other", "wrong_size"):
                self.assertEqual(
                    sum(a[t].get(field, 0) for t in ("set", "alone", "ask", "none")),
                    a["total"].get(field, 0),
                )
            for t in a.values():
                self.assertEqual(
                    t["n"],
                    sum(
                        t.get(x, 0)
                        for x in ("correct", "none", "ask", "wrong_size", "other")
                    ),
                )
            err = d["errors"][k]["all"]
            self.assertEqual(err["false_ask"], a["total"].get("ask", 0))
            self.assertEqual(err["false_none"], a["total"].get("none", 0))
            self.assertEqual(
                err["small"] + err["large"], a["total"].get("wrong_size", 0)
            )
            self.assertEqual(err["same_size_wrong"], a["total"].get("other", 0))
            self.assertEqual(
                err["correct"] - err["supported_correct"] + err["unmatched_control"],
                err["n"] - a["total"]["n"],
            )
            m = d["metrics"]["all"][k]
            self.assertEqual(
                m["matched_size"], err["supported_correct"] + err["same_size_wrong"]
            )
            for group, items in d["metrics"].items():
                t = items[k]
                self.assertEqual(t["correct"], self.scores[group][k])
                self.assertTrue(
                    t["correct"] <= t["same_status"] <= t["same_category"] <= t["n"]
                )
                self.assertTrue(
                    t["matched_positive"]
                    <= t["overlap_sum"]
                    <= t["with_overlap"]
                    <= t["predicted_nonempty"]
                    <= t["supported"]
                )
            for field, n in m.items():
                self.assertAlmostEqual(
                    n,
                    d["metrics"]["union"][k][field]
                    + d["metrics"]["remainder"][k][field],
                    places=6,
                )

    def test_training_and_scope(self):
        d = self.data
        z = d["serialized"]
        t = d["candidate_inventory"]["pools"]["train"]
        self.assertEqual(
            (t["multi_pairs"]["requests"], t["multi_two_select"]["requests"]), (160, 0)
        )
        self.assertEqual(sum(z[k]["requests"] for k in ("fit", "control")), 160)
        self.assertEqual(sum(z[k]["both_supported"] for k in ("fit", "control")), 25)
        for v in d["transfer"].values():
            self.assertFalse(v["approved"])
            for r in v["results"].values():
                self.assertEqual(
                    r["before"]["exact"] + r["won"] - r["lost"], r["after"]["exact"]
                )
                self.assertEqual(r["passed"], all(r["checks"].values()))
                self.assertEqual(r["after"]["n"], 372)
        sc = d["context_check"]
        self.assertEqual(sc["api_calls"], 0)
        a = sc["results"]
        for r in a.values():
            self.assertEqual(r["exact"], a["original"]["exact"] + r["won"] - r["lost"])
            self.assertEqual(r["n"], 2 * sc["requests"])
            self.assertLessEqual(r["won"] + r["lost"], r["changed"])
            self.assertLessEqual(2 * r["both"], r["exact"])

    def test_render_and_links(self):
        for tr in (True, False):
            text = render(self.data, tr)
            ElementTree.fromstring(text)
            self.assertIn("159", text)
            self.assertIn("−368", text)
            self.assertNotIn("undefined", text)
            if not tr:
                self.assertEqual(text, (B / "r521.svg").read_text())
        doc = ROOT / "docs/coverage.md"
        for path in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            self.assertTrue((doc.parent / path).is_file(), path)
        self.assertIn("docs/coverage.md", (ROOT / "README.md").read_text())
