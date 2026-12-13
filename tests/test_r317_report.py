"""Offline consistency checks for matched outcomes and workload accounting."""

import json
import unittest
from pathlib import Path


def read(name):
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "benchmarks" / (name + ".json")
        ).read_bytes()
    )


class Studies(unittest.TestCase):
    def test_same_training_and_existing_panels(self):
        a = read("r317-benchmark")
        b = read("r318-calibration")
        c = read("r318-live")
        self.assertEqual(a["training"]["baseline"], read("r316-interleaved")["fixture"])
        self.assertEqual(a["training"]["baseline"], c["fixture"])
        self.assertEqual(a["training"]["sha"], b["fit"]["source"])
        self.assertEqual(len(set(m["order_sha256"] for m in a["fits"].values())), 1)
        for m in a["fits"].values():
            self.assertEqual(m["train"], a["training"]["sha"])
            self.assertNotEqual(m["body"]["before_sha256"], m["body"]["after_sha256"])
            self.assertTrue(all(v > 0 for v in m["body"]["l2_by_tensor"].values()))
            best = max(m["progress"], key=lambda s: (s["macro"], -s["nll"]))
            self.assertEqual(best["epoch"], m["selected_epoch"])
        for panel, rows in a["results"].items():
            for arm, r in rows.items():
                for mode in ("direct", "keep_span"):
                    z = r[mode]
                    self.assertEqual(
                        z["exact"][0], r["v316_single"][0] + z["gained"] - z["lost"]
                    )
                    self.assertEqual(
                        [sum(x[i] for x in z["by_status"].values()) for i in (0, 1)],
                        z["exact"],
                    )
                if "live" in r:
                    self.assertEqual(r["live"]["exact"], r["direct"]["exact"])
                    self.assertEqual(r["parity"]["correct_changed"], 0)
                    self.assertEqual(
                        r["live"]["batch_disagreements"], r["parity"]["differences"]
                    )
                    self.assertEqual(
                        c["scores"][arm][panel]["exact"], r["keep_span"]["exact"]
                    )
                    for method in b["tests"][panel]:
                        self.assertEqual(
                            c["scores"][method][panel]["exact"],
                            b["tests"][panel][method]["exact"],
                        )

    def test_paired_removal_accounting(self):
        tables = (
            read("r317-matched-removal")["scores"] | read("r318-calibration")["paired"]
        )
        for r in tables.values():
            self.assertEqual(r["n"], 384)
            self.assertEqual(len(r["languages"]), 8)
            for metric in ("right", "absent", "always_none", "matched", "n"):
                self.assertEqual(
                    r[metric], sum(s[metric] for s in r["languages"].values())
                )
            for s in r["languages"].values():
                self.assertEqual(s["n"], 48)
                self.assertLessEqual(s["matched"], s["right"])
                self.assertLessEqual(s["always_none"] + s["matched"], s["absent"])
                self.assertLessEqual(s["right"] + s["always_none"], s["n"])
            self.assertEqual(
                round(50 * (r["right"] + r["absent"]) / r["n"], 3), r["balanced_pct"]
            )
