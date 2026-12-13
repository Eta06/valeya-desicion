"""Check scores, provenance and calibration against the downloadable release."""

import json
from pathlib import Path
import unittest

from valeya.direct import mentions_settings

DIR = Path(__file__).resolve().parents[1] / "benchmarks"


def read(name):
    return json.loads((DIR / (name + ".json")).read_bytes())


class Evidence(unittest.TestCase):
    def test_intake(self):
        original = read("r327-manifest")
        update = read("r328-manifest")
        for d, n in [(original, 800), (update, 80)]:
            self.assertEqual(d["exact_overlap"], 0)
            self.assertEqual(d["distribution"], {"train": n * 4 // 5, "dev": n // 5})
            self.assertEqual(list(d["languages"].values()), [n // 20] * 20)
            self.assertEqual(list(d["statuses"].values()), [n // 4] * 4)
            self.assertEqual(sum(d["states"].values()), 4 * n)
            self.assertEqual(
                d["reviewed"], d["agreed"] + d["disagreement"] + d.get("invalid", 0)
            )
            self.assertEqual(
                d["inventory"]["benchmark_fixtures"]["unique_decisions"], 14518
            )
        self.assertEqual(original["developer_prefixes"], update["developer_prefixes"])
        self.assertEqual(read("r328-diversity")["names_numbers_masked"]["over_060"], 0)

    def test_matched_training(self):
        doc = read("r327-benchmark")
        fits = list(doc["fits"].values())
        self.assertEqual(len(fits), 2)
        for k in ("order", "data"):
            self.assertEqual(len({v[k] for v in fits}), 1)
        for v in fits:
            self.assertGreater(v["tensors_changed"], 0)
            self.assertGreater(v["l2"], 0)
        for name, part in doc["results"].items():
            if not part["replayed"]:
                self.assertEqual(
                    part["v321"]["exact"],
                    read("r321-benchmark")["results"][name]["unadjusted"]["exact"],
                )
                continue
            for model in ("valeya", "bilge"):
                r = part[model]
                self.assertEqual(
                    r["exact"][0], part["v321"]["exact"][0] + r["paired"]["net"]
                )
                self.assertEqual(r["paired"]["net"], r["gained"] - r["lost"])
                self.assertEqual(
                    sum(x[0] for x in r["by_status"].values()), r["exact"][0]
                )

    def test_package(self):
        meta = read("v327-model-manifest")
        report = read("v327-verification")
        speed = read("v327-speed")
        self.assertEqual(
            mentions_settings(meta),
            (meta["weights_sha256"], meta["mentions_temperature"]),
        )
        self.assertEqual(meta["archive_sha256"], report["sha256"])
        self.assertEqual(report["sha256"], speed["sha256"])
        self.assertEqual(report["fixture"], speed["fixture"])
        self.assertEqual(report["fixture"], read("v312-laya")["live_sha256"])
        self.assertEqual(
            report["tydi"]["correct"], read("v321-verification")["tydi"]["matched"]
        )
        for name, item in report["controls"].items():
            self.assertEqual(item["changed"], 0)
            self.assertEqual(
                [item["correct"], item["n"]],
                read("r321-benchmark")["results"][name]["unadjusted"]["exact"],
            )
        for name, part in report["live"].items():
            self.assertTrue(all(v["changed"] == 0 for v in part.values()))
            ref = read("r327-benchmark")["results"][name]["v321"]
            row = part["fallback"]
            self.assertEqual([row["correct"], row["n"]], ref["exact"])
            if name in ("turkish", "multiple"):
                self.assertGreater(row["confidence"]["brier_reduction_ci95"][0], 0.02)
            if name in speed["results"]:
                self.assertEqual(
                    speed["results"][name]["v321"]["n"],
                    speed["results"][name]["v327"]["n"],
                )


if __name__ == "__main__":
    unittest.main()
