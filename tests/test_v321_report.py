"""Check paired evaluations and archived release claims without model downloads."""

import json
import unittest
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "benchmarks"


def read(name):
    return json.loads((DIR / (name + ".json")).read_bytes())


class Evidence(unittest.TestCase):
    def test_matched_training(self):
        doc = read("r319-benchmark")
        trained = list(doc["fits"].values())
        self.assertEqual(len({t["order"] for t in trained}), 1)
        for fit in trained:
            self.assertEqual(fit["data"], doc["data"]["sha"])
            self.assertNotEqual(
                fit["proof"]["before_sha256"], fit["proof"]["after_sha256"]
            )
            self.assertTrue(all(v > 0 for v in fit["proof"]["l2_by_tensor"].values()))
        self.assertEqual(read("r320-benchmark")["training"]["sha"], doc["data"]["sha"])

    def test_unchanged_controls(self):
        doc = read("r321-benchmark")
        for name, split in doc["results"].items():
            for arm in ["adjusted", "unadjusted"]:
                r = split[arm]
                self.assertEqual(
                    r["exact"][0], split["v316_single"][0] + r["gained"] - r["lost"]
                )
                if name in ("when2call", "belebele", "absent"):
                    self.assertEqual(split["routed"], 0)
                    self.assertEqual(r["gained"] + r["lost"], 0)

    def test_release(self):
        doc = read("v321-verification")
        speed = read("v321-speed")
        manifest = read("v321-model-manifest")
        self.assertEqual(doc["sha256"], manifest["archive_sha256"])
        self.assertEqual(speed["sha256"], doc["sha256"])
        self.assertEqual(doc["fixture"], speed["fixture"])
        self.assertFalse(manifest["default_clarification_fallback"])
        pairs = read("r321-transfer")["results"]
        self.assertEqual(doc["tydi"]["matched"], pairs["r321"]["matched"])
        self.assertEqual(
            doc["tydi"]["paired"]["net"],
            doc["tydi"]["matched"] - pairs["v316-single"]["matched"],
        )
        self.assertGreater(doc["tydi"]["paired"]["ci95_pp"][0], 0)
        for key, items in doc["live"].items():
            self.assertTrue(all(s["changed"] == 0 for s in items.values()))
            self.assertEqual(
                items["fallback"]["correct"],
                read("r321-benchmark")["results"][key]["unadjusted"]["exact"][0],
            )
        self.assertEqual(doc["archive"]["changed"] + doc["tydi"]["changed"], 0)
