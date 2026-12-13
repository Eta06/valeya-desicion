"""Make numerical release claims traceable to checksums and denominators."""

from pathlib import Path
from xml.etree import ElementTree
import json
import unittest
from valeya.extended import MANIFEST_SHA256

ROOT = Path(__file__).resolve().parents[1]


def report(name):
    return json.loads((ROOT / "benchmarks" / f"v378-{name}.json").read_bytes())


class Release(unittest.TestCase):
    def test_reproduction(self):
        m = report("model-manifest")
        self.assertEqual(MANIFEST_SHA256, m["manifest_sha256"])
        self.assertEqual(m["bytes"], 769431919)
        self.assertEqual(m["archive_sha256"], report("comparison")["archive_sha256"])
        for device in ("cpu", "mlx"):
            r = report(f"local-{device}")
            self.assertEqual(r["archive_sha256"], m["archive_sha256"])
            self.assertEqual(sum(v["n"] for v in r["checks"].values()), 6715)
            self.assertEqual(sum(v["reversed"] for v in r["checks"].values()), 1199)
            for p in r["checks"].values():
                self.assertEqual(p["expected"], p["exact"])
                self.assertEqual(p["changes"], 0)
                self.assertLess(p["max_error"], 0.01)
                if device == "mlx":
                    self.assertEqual(p["batched_changes"], 0)

    def test_rivals_and_uncertainty(self):
        d = report("comparison")
        a = d["tests"]["archive"]["exact"]
        self.assertEqual(
            a, dict(total=281, reference=171, candidate=201, gained=32, lost=2)
        )
        ext = d["external"]
        for model, expected in (
            ("v356", 171),
            ("v378", 201),
            ("ultra", 199),
            ("jev", 197),
        ):
            self.assertEqual(sum(p[model] for p in ext["panels"]), expected)
        self.assertEqual([p["v378"] - p["v356"] for p in ext["panels"]], [0, 0, 30])
        u = d["paired_ultra"]
        self.assertEqual(
            u["gained"] - u["lost"], a["candidate"] - ext["ultra"]["exact"]
        )
        lo, hi = u["interval_pp"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        self.assertEqual(d["api_calls"], 0)

    def test_seven_panels(self):
        d = report("comparison")
        self.assertEqual(len(d["tests"]), 7)
        self.assertEqual(sum(m["exact"]["total"] for m in d["tests"].values()), 6318)
        self.assertEqual(d["controls"]["documents"]["exact"]["candidate"], 122)
        for k, m in d["tests"].items():
            self.assertEqual(m["exact"]["candidate"], d["fp32"][k]["exact"])
            self.assertEqual(m["fixture"], report("local-mlx")["checks"][k]["fixture"])
            self.assertTrue(d["versus_fp32"][k]["retained"])
            for median, tail in m["p50_p95_ms"]:
                self.assertGreater(tail, median)
        self.assertEqual(
            d["tests"]["labels"]["actions"]["none_of_the_above"]["candidate"], 107
        )
        for k in ("archive", "product", "labels"):
            self.assertGreater(d["tests"][k]["ci95_pp"][0], 0)
        self.assertEqual(d["r375"]["overlap"], 0)
        self.assertFalse(
            any(arm["eligible"] for t in d["r376"].values() for arm in t.values())
        )

    def test_chart(self):
        tree = ElementTree.parse(ROOT / "benchmarks/v378.svg")
        text = " ".join(tree.getroot().itertext())
        for s in ("201 of 281", "d1.3 Ultra", "Jev 1.14", "11.23 ms", "3.44 ms"):
            self.assertIn(s, text)
