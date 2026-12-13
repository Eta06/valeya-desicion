"""Audit aggregate results, fixed model references and release installation paths."""

import hashlib
from pathlib import Path
import json
import unittest
from xml.etree import ElementTree

from valeya.expert import MANIFEST_SHA256
from valeya.dynamic import MANIFEST_SHA256 as PARENT

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks"


def get(name):
    return json.loads((BASE / name).read_bytes())


class Report431(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = get("v431-comparison.json")
        cls.manifest = get("v431-model-manifest.json")

    def test_artifacts(self):
        d, m = self.d, self.manifest
        self.assertEqual(m["manifest_sha256"], MANIFEST_SHA256)
        self.assertEqual(m["parent_sha256"], PARENT)
        self.assertEqual(m["sha256"], d["archive_sha256"])
        self.assertEqual(
            set(m["contents"]),
            {
                "head-0.safetensors",
                "head-1.safetensors",
                "moments.safetensors",
                "NOTICES.txt",
            },
        )
        self.assertEqual(len(m["expert"]["files"]), 8)
        self.assertEqual(d["new_metered_calls"], 0)
        self.assertEqual(d["live"]["requests"], 256)
        self.assertGreaterEqual(d["live"]["decisions"], 256)
        self.assertLessEqual(d["live"]["maximum_probability_error"], 0.0002)
        self.assertEqual(d["live"]["meta"]["archive"], m["sha256"])
        self.assertEqual(d["replay"]["source"], d["live"]["meta"]["source"])
        self.assertEqual(d["replay"]["archive"], m["sha256"])
        self.assertEqual(d["replay"]["decisions"], 6715)
        self.assertEqual(d["replay"]["prompts"], 16526)
        self.assertEqual(d["replay"]["changes"], 0)
        self.assertLessEqual(d["replay"]["maximum_error"], 0.0002)
        self.assertEqual(
            sum(t["full"]["n"] for t in d["live"]["timing"].values())
            + d["live"]["power_transitions"],
            256,
        )
        self.assertEqual(sum(t["n"] for t in d["panels"].values()), 6715)
        for p, stats in d["panels"].items():
            obs = d["replay"]["panels"][p]
            self.assertEqual(stats["fixture"], obs["fixture"])
            self.assertEqual(stats["comparison"]["full"]["exact"], obs["exact"])
            self.assertEqual(stats["eligible"], obs["expert_calls"])
            self.assertEqual(stats["n"], obs["expert_calls"] + obs["passed_through"])
        self.assertEqual(
            d["inputs_sha256"]["v400-multiple-rivals"],
            hashlib.sha256(
                (BASE / "v400-multiple-rivals.json").read_bytes()
            ).hexdigest(),
        )

    def test_matched_answers(self):
        d = self.d
        old = get("v400-multiple-rivals.json")
        self.assertEqual(d["fixture"], old["fixture"])
        self.assertEqual(d["hosted"], old["api"])
        for k in ["pro", "jev", "ultra"]:
            self.assertEqual(d["models"][k], old["models"][k])
        full = d["models"]["full"]
        self.assertEqual(
            (full["exact"], full["requests"]["multiple_exact"]), (2549, 333)
        )
        self.assertLess(full["brier"], d["models"]["pro"]["brier"])
        for key, m in d["models"].items():
            n = m["requests"]
            self.assertEqual((n["requests"], n["multiple"]), (3490, 922))
            self.assertEqual(m["questions"], 4412)
            self.assertEqual(sum(x["n"] for x in m["language"].values()), 4412)
            self.assertEqual(
                sum(x["correct"] for x in m["actions"].values()), m["exact"]
            )
            if key == "full":
                continue
            for t, u in [
                ("decisions", full["exact"] - m["exact"]),
                ("pairs", full["requests"]["multiple_exact"] - n["multiple_exact"]),
            ]:
                v = d["full_minus_reference"][key][t]
                self.assertEqual(v["net"], u)
                self.assertEqual(v["gained"] - v["lost"], u)
                self.assertEqual(v["draws"], 20000)

    def test_chart_and_instructions(self):
        doc = (ROOT / "docs/releases/v431.md").read_text()
        for v in (
            self.manifest["sha256"],
            self.manifest["file"],
            self.manifest["expert"]["revision"],
            *self.manifest["expert"]["files"],
        ):
            self.assertIn(v, doc)
        self.assertNotIn("VERIFY_LIVE", doc)
        chart = ElementTree.parse(BASE / "v431.svg")
        values = {t.text for t in chart.iter("{http://www.w3.org/2000/svg}text")}
        for k in ("pro", "full", "jev", "ultra"):
            m = self.d["models"][k]
            self.assertIn(f"{m['exact']:,}", values)
            self.assertIn(f"{m['requests']['multiple_exact']:,}", values)
        for k in ("pro", "full"):
            t = self.d["local_mlx"]["timing"]["Battery Power"][k]
            self.assertEqual(t["n"], 256)
            for ms in t["p50_p95_p99_ms"][:2]:
                self.assertIn(f"{ms:.2f} ms", values)
