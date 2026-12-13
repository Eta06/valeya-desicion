"""The release, verification and timing logs must describe the same artifact and panels."""

import json, unittest
from pathlib import Path
from xml.etree.ElementTree import parse

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "benchmarks"


def read(stem):
    return json.loads((DIR / (stem + ".json")).read_text())


class ReportTests(unittest.TestCase):
    def test_coverage_and_gain(self):
        control = read("r346-matched")["archive_281"]
        doc = read("r356-comparison")
        verify = read("v356-local-cpu")
        manifest = read("v356-model-manifest")
        self.assertEqual(verify["archive_sha256"], manifest["archive_sha256"])
        self.assertEqual(len(verify["panels"]), 10)
        self.assertEqual(sum(x["matched"] for x in verify["panels"].values()), 6715)
        for name, v in (doc["panels"] | doc["additional"]).items():
            replay = verify["panels"][name]
            self.assertEqual(replay["fixture"], v["fixture"])
            self.assertLess(replay["max_probability_error"], 0.0005)
            if name == "visible":
                self.assertEqual(v["positive_recall"], [111, 111])
                self.assertEqual(replay["matched"], v["n"])
                continue
            row = v["exact"]
            self.assertEqual(replay["matched"], row["total"])
            self.assertEqual(
                row["reference"] + row["gained"] - row["lost"], row["candidate"]
            )
            self.assertGreaterEqual(row["candidate"], row["reference"])
            if row["candidate"] > row["reference"]:
                self.assertLess(v["brier"][1], v["brier"][0])
        self.assertGreater(doc["additional"]["documents"]["ci95_pp"][0], 0)
        archive = doc["panels"]["archive"]["exact"]
        self.assertEqual(archive["reference"], control["v339"])
        self.assertEqual(control["ultra"] - archive["candidate"], 28)
        self.assertEqual(archive["gained"], 5)
        self.assertEqual(archive["lost"], 1)
        self.assertTrue(all(read("r356-dev")["checks"].values()))
        self.assertEqual(verify["settings"]["product"]["no_pair"]["changes"], 0)
        self.assertEqual(verify["settings"]["turkish"]["no_pair"]["changes"], 0)
        parse(DIR / "r356.svg")

    def test_downloaded_release(self):
        downloaded = read("v356-downloaded-cpu")
        original = read("v356-local-cpu")
        self.assertEqual(downloaded["mode"], "downloaded")
        self.assertEqual(downloaded["archive_sha256"], original["archive_sha256"])
        self.assertEqual(downloaded["panels"], original["panels"])
        self.assertEqual(sum(v["reversed"] for v in downloaded["panels"].values()), 671)

    def test_timing_identity(self):
        release = read("v356-model-manifest")
        doc = read("r356-comparison")
        for name in ("mps", "mlx"):
            record = read("v356-speed-" + name)
            self.assertEqual(record["pairs"], ["v339", "v356"])
            self.assertEqual(record["device"], name)
            self.assertEqual(record["ids"][1], release["archive_sha256"])
            self.assertEqual(record["verified_decisions"], 6318)
            self.assertEqual(record["panels"].keys(), doc["panels"].keys())
            self.assertLess(record["max_probability_error"], 5e-4)
            for key, summary in record["panels"].items():
                panel = doc["panels"][key]
                self.assertEqual(summary["answers"], panel["exact"])
                self.assertEqual(summary["fixture"], panel["fixture"])
                passes = (
                    3 if key in ("archive", "diagnostic", "product", "turkish") else 1
                )
                self.assertEqual(
                    summary["warm_calls_per_model"], panel["requests"] * passes
                )
                for p50, p95 in summary["p50_p95_ms"]:
                    self.assertGreater(p50, 0)
                    self.assertGreaterEqual(p95, p50)
