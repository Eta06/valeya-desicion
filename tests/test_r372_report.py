import json
from pathlib import Path
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


class SpecialistReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads((ROOT / "r368-r372.json").read_bytes())
        cls.runs = cls.doc["experiments"]

    def test_identical_panels(self):
        baseline = self.runs["r368"]["panels"]
        self.assertEqual(len(baseline), 7)
        self.assertEqual(self.doc["benchmarks_added"], 0)
        for run in self.runs.values():
            self.assertEqual(run["api_calls"], 0)
            self.assertEqual(set(run["panels"]), set(baseline))
            for name, panel in run["panels"].items():
                self.assertEqual(panel["fixture"], baseline[name]["fixture"])
                ex = panel["exact"]
                self.assertEqual(ex["reference"], baseline[name]["exact"]["reference"])
                self.assertEqual(
                    ex["candidate"] - ex["reference"], ex["gained"] - ex["lost"]
                )
                self.assertEqual(
                    ex["total"], sum(r["total"] for r in panel["languages"].values())
                )
                self.assertEqual(
                    ex["candidate"],
                    sum(
                        r["candidate"]
                        for k, r in panel["actions"].items()
                        if k != "all"
                    ),
                )

    def test_published_counts(self):
        for k, common, labels, empty in (
            ("r368", 196, 219, 82),
            ("r370", 168, 125, 104),
            ("r372", 194, 221, 108),
        ):
            p = self.runs[k]["panels"]
            self.assertEqual(p["archive"]["exact"]["candidate"], common)
            self.assertEqual(p["labels"]["exact"]["candidate"], labels)
            self.assertEqual(
                p["labels"]["actions"]["none_of_the_above"]["candidate"], empty
            )
        self.assertEqual(self.runs["r368"]["routed"]["archive"], 72)
        self.assertEqual(self.runs["r372"]["panels"]["archive"]["routed"], 72)
        self.assertEqual(
            self.runs["r370"]["panels"]["multiple"]["exact"]["candidate"], 1546
        )
        self.assertFalse(self.doc["development"]["r371"]["eligible"])
        self.assertNotIn("p50_p95_ms", self.runs["r372"]["panels"]["archive"])
        svg = ElementTree.parse(ROOT / "r368-r372.svg")
        self.assertEqual(svg.getroot().get("viewBox"), "0 0 1120 654")
        self.assertFalse(
            any("script" in e.tag or "href" in e.attrib for e in svg.iter())
        )
