"""Verify the matched v443 comparison, local timing, release checksums and separate training screen."""

import hashlib, json, unittest
from pathlib import Path
from xml.etree import ElementTree
from valeya.expert_v443 import MANIFEST_SHA256
from valeya.dynamic import MANIFEST_SHA256 as PARENT

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks"


def get(name):
    return json.loads((BASE / (name + ".json")).read_bytes())


class Report443(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = get("v443-comparison")
        cls.manifest = get("v443-model-manifest")

    def test_weights(self):
        m, d = self.manifest, self.d
        self.assertEqual(m["manifest_sha256"], MANIFEST_SHA256)
        self.assertEqual(m["parent_sha256"], PARENT)
        self.assertEqual(m["sha256"], d["archive_sha256"])
        self.assertEqual(
            set(m["contents"]),
            {f"{kind}-{i}.safetensors" for kind in ("head", "menu") for i in range(2)}
            | {"moments.safetensors", "NOTICES.txt"},
        )
        old = get("v431-model-manifest")
        self.assertEqual(old["expert"], m["expert"])
        for name in ("moments.safetensors", "head-0.safetensors", "head-1.safetensors"):
            self.assertEqual(old["contents"][name], m["contents"][name])
        for section in ["v431-comparison", "v400-multiple-rivals", "v400-comparison"]:
            self.assertEqual(
                d["inputs_sha256"][section],
                hashlib.sha256((BASE / (section + ".json")).read_bytes()).hexdigest(),
            )
        self.assertEqual(d["live"]["meta"]["archive"], m["sha256"])
        self.assertEqual(d["live"]["meta"]["source"], d["replay"]["source"])
        self.assertEqual(d["replay"]["archive"], m["sha256"])

    def test_replay(self):
        d = self.d
        self.assertEqual(d["replay"]["changes"], 0)
        self.assertLessEqual(d["replay"]["maximum_error"], 0.0002)
        self.assertEqual(d["replay"]["decisions"], 6715)
        self.assertEqual(d["replay"]["prompts"], 20314)
        self.assertEqual(d["live"]["requests"], 256)
        self.assertEqual(d["live"]["decisions"], 327)
        self.assertLessEqual(d["live"]["maximum_probability_error"], 0.0002)
        self.assertEqual(d["live"]["power_transitions"], 0)
        for k in ("v431-mapped", "v400-pro", "v443"):
            row = d["live"]["timing"]["AC Power"][k]
            self.assertEqual(row["n"], 256)
            self.assertEqual(sorted(row["p50_p95_p99_ms"]), row["p50_p95_p99_ms"])
        for name, r in d["panels"].items():
            trial = d["replay"]["panels"][name]
            self.assertEqual(r["fixture"], trial["fixture"])
            self.assertEqual(r["after"], trial["exact"])
            self.assertEqual(
                r["after"] - r["before"], r["delta"]["gained"] - r["delta"]["lost"]
            )
            self.assertEqual(
                r["n"], trial["named"] + trial["semantic"] + trial["passed_through"]
            )
            self.assertEqual(trial["changes"], 0)

    def test_quality_and_errors(self):
        d = self.d
        old = get("v431-comparison")
        self.assertEqual(d["fixture"], old["fixture"])
        self.assertEqual(d["models"]["v431"], old["models"]["full"])
        self.assertEqual(d["hosted"], old["hosted"])
        self.assertEqual(d["new_metered_comparison_calls"], 0)
        for key in ("pro", "ultra", "jev"):
            self.assertEqual(d["models"][key], old["models"][key])
        m = d["models"]["candidate"]
        self.assertEqual((m["exact"], m["requests"]["multiple_exact"]), (2717, 349))
        self.assertLess(m["brier"], d["models"]["v431"]["brier"])
        for k, x in d["models"].items():
            self.assertEqual(
                sum(r["correct"] for r in x["actions"].values()), x["exact"]
            )
            self.assertEqual(sum(r["n"] for r in x["language"].values()), 4412)
            self.assertEqual(sum(d["errors"][k]["misses"].values()), 4412 - x["exact"])
            if k != "candidate":
                row = d["paired"][k]["decisions"]
                self.assertEqual(row["gained"] - row["lost"], m["exact"] - x["exact"])
                self.assertEqual(row["distinct_texts"], 3490)
        self.assertEqual(sum(d["archive"]["slices"]), 211)
        self.assertEqual(d["archive"]["vs_ultra"]["net"], 12)
        self.assertEqual(d["archive"]["natural_vs_ultra"]["net"], 19)

    def test_training(self):
        x = self.d["training"]
        a = x["additional"]
        self.assertEqual((a["accepted"], a["exact_overlap"]), (400, 0))
        self.assertEqual(a["distribution"], {"train": 400})
        self.assertEqual(len(a["categories"]), 10)
        self.assertEqual(set(a["categories"].values()), {40})
        self.assertEqual(len(a["languages"]), 20)
        self.assertEqual(set(a["languages"].values()), {20})
        self.assertEqual(x["semantic"]["held"]["candidate"]["total"]["n"], 201)
        self.assertEqual(x["semantic"]["oof"]["all-fresh"]["total"]["n"], 847)

    def test_report(self):
        doc = (ROOT / "docs/releases/v443.md").read_text()
        for k in (
            self.manifest["sha256"],
            self.manifest["expert"]["revision"],
            "valeya.expert_v443",
            "examples/described-menu.json",
            "--parent-bundle",
            "--gemma-dir",
        ):
            self.assertIn(k, doc)
        self.assertNotIn("LIVE_RESULTS", doc)
        chart = ElementTree.parse(BASE / "v443.svg")
        labels = {x.text for x in chart.iter("{http://www.w3.org/2000/svg}text")}
        for name in ("pro", "v431", "candidate", "jev", "ultra"):
            row = self.d["models"][name]
            self.assertIn(f"{100 * row['accuracy']:.2f}%", labels)
        for row in self.d["live"]["timing"]["AC Power"].values():
            for t in row["p50_p95_p99_ms"][:2]:
                self.assertIn(f"{t:.2f} ms", labels)
