import json
from pathlib import Path
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


class CombinedReaders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT / "r373-r374.json").read_bytes())
        cls.prior = json.loads((ROOT / "r368-r372.json").read_bytes())["experiments"][
            "r372"
        ]["panels"]

    def test_archive(self):
        d = self.report
        self.assertEqual(d["benchmarks_added"], 0)
        self.assertEqual(d["paid_calls"], 0)
        self.assertEqual(d["primary"], "joint")
        ext = d["external"]
        for k, n in (("ultra", 199), ("jev", 197)):
            self.assertEqual(ext[k]["exact"], n)
            self.assertEqual(sum(x[k] for x in ext["panels"]), n)
        for key, n, empty in (
            ("documents", 183, 104),
            ("joint", 206, 108),
            ("unadjusted", 208, 82),
        ):
            m = d["experiments"][key]
            a = m["panels"]["archive"]
            self.assertEqual(a["exact"]["candidate"], n)
            self.assertEqual(sum(m["parts"]), n)
            self.assertEqual(m["vs_ultra"]["gained"] - m["vs_ultra"]["lost"], n - 199)
            self.assertEqual(m["vs_ultra"]["distinct_texts"], a["grouped_by_text"])
            self.assertEqual(
                m["panels"]["labels"]["actions"]["none_of_the_above"]["candidate"],
                empty,
            )
            self.assertEqual(set(m["panels"]), set(self.prior))
            for name, p in m["panels"].items():
                self.assertEqual(p["fixture"], self.prior[name]["fixture"])
                exact = p["exact"]
                self.assertEqual(
                    exact["reference"], self.prior[name]["exact"]["reference"]
                )
                self.assertEqual(
                    exact["gained"] - exact["lost"],
                    exact["candidate"] - exact["reference"],
                )
                for med, tail in p["p50_p95_ms"]:
                    self.assertGreaterEqual(tail, med)
                    self.assertGreater(med, 0)
        a = d["experiments"]["joint"]
        self.assertEqual(a["parts"], [16, 22, 168])
        low, high = a["vs_ultra"]["interval_pp"]
        self.assertLess(low, 0)
        self.assertGreater(high, 0)

    def test_readers(self):
        d = self.report
        self.assertEqual(d["controls"]["documents"]["exact"]["candidate"], 122)
        self.assertEqual(d["controls"]["documents"]["exact"]["lost"], 0)
        self.assertEqual(d["controls"]["shared"]["exact"]["candidate"], 112)
        self.assertEqual(d["controls"]["visible"]["positive_recall"], [111, 114])
        self.assertEqual(d["development"]["invocations"], 30)
        self.assertEqual(d["development"]["candidate"]["exact"], 207)
        for name, x in d["compact"]["paired"].items():
            self.assertEqual(x["gain"], x["transfer"]["exact"] - x["hard"]["exact"])
            self.assertFalse(x["transfer"]["eligible"])
        tree = ElementTree.parse(ROOT / "r373-r374.svg")
        for text in ("206", "199", "197", "12.52 ms", "3.88 ms", "168 / 209"):
            self.assertIn(text, list(tree.getroot().itertext()))
