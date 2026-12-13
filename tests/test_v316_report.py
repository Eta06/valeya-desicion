"""Check published aggregates against the frozen panels without any private data."""

import json
import unittest
from pathlib import Path


def read(name):
    path = Path(__file__).resolve().parents[1] / "benchmarks" / f"{name}.json"
    return json.loads(path.read_bytes())


class ReleaseReport(unittest.TestCase):
    def test_published_bytes_and_replayed_modes(self):
        release = read("r316-release")
        archive = read("v316-model-manifest")
        replay = read("r316-replay")
        self.assertEqual(release["matched_replay"], replay)
        self.assertEqual(release["bytes"], archive["bytes"])
        for digest in (
            release["published_sha256"],
            release["download_sha256"],
            replay["archive"],
        ):
            self.assertEqual(digest, archive["archive_sha256"])
        for mode, counts in replay["modes"].items():
            for panel, total in counts.items():
                self.assertEqual(
                    total, read("r316-benchmark")["live"][mode][panel]["exact"][1]
                )

    def test_matched_panel_counts(self):
        replay = read("r316-interleaved")
        prior = read("r316-benchmark")
        baseline = read("v312-laya")
        self.assertEqual(replay["fixture"], prior["fixture"])
        self.assertEqual(replay["fixture"], baseline["live_sha256"])
        self.assertEqual(replay["api_calls"], 0)
        product = replay["splits"]["product"]
        self.assertEqual(
            product["V292"]["exact"], baseline["measurements"]["V292 direct"]["exact"]
        )
        for split, runs in replay["splits"].items():
            for arm, key in (
                ("R313", "r313"),
                ("v316", "contrast_only"),
                ("v316+single", "contrast"),
            ):
                original = prior["live"][key][split]
                self.assertEqual(runs[arm]["exact"], original["exact"])
                self.assertEqual(
                    {k: s["exact"] for k, s in runs[arm]["status"].items()},
                    original["status"],
                )
            for arm, row in runs.items():
                with self.subTest(panel=split, arm=arm):
                    results = row["status"].values()
                    self.assertEqual(
                        [sum(s["exact"][i] for s in results) for i in (0, 1)],
                        row["exact"],
                    )
                    for status in results:
                        self.assertEqual(
                            sum(status["outputs"].values()), status["exact"][1]
                        )
                    delta = row["vs_v292"]
                    self.assertEqual(delta["net"], delta["gained"] - delta["lost"])
                    self.assertEqual(
                        delta["net"], row["exact"][0] - runs["V292"]["exact"][0]
                    )
                    self.assertGreater(row["p50"], 0)
                    self.assertGreaterEqual(row["p95"], row["p50"])
                    self.assertEqual(
                        row["requests"],
                        prior["live"]["contrast"][split]["requests_exact"][1]
                        * replay["timed_passes"],
                    )
