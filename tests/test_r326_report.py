"""Reconcile the abstention experiments against the published reference."""

import json
from pathlib import Path
from unittest import TestCase


def read(n, name="benchmark"):
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "benchmarks" / f"r{n}-{name}.json"
        ).read_bytes()
    )


class AbstentionStudies(TestCase):
    def test_scope(self):
        source = read(322)["results"]
        for n in (325, 326):
            for s, t in read(n)["results"].items():
                ref = source[s]["scores"]["r321"]
                self.assertEqual(
                    t["by_status"].get("selected", [0, 0]),
                    ref["by_status"].get("selected", [0, 0]),
                )
                self.assertEqual(
                    t["exact"][0] - ref["exact"][0], t["gained"] - t["lost"]
                )
                if "paired" in t:
                    self.assertEqual(t["paired"]["net"], t["gained"] - t["lost"])
                if not source[s]["routed"]:
                    self.assertEqual(t["gained"] + t["lost"], 0)
                if s == "archive":
                    self.assertEqual(
                        sum(x for x, _ in t["languages"].values()), t["exact"][0]
                    )
        for k, results in read(324)["results"].items():
            for s, t in results.items():
                self.assertEqual(
                    t["by_status"].get("selected", [0, 0]),
                    source[s]["scores"][k]["by_status"].get("selected", [0, 0]),
                )

    def test_provenance(self):
        self.assertEqual(read(324)["training"]["labels"], [2080, 2080])
        self.assertEqual(read(325)["probe"]["train"], {"0": 2080, "1": 2080})
        d = read(326)
        self.assertEqual(
            d["calibration"]["chosen"],
            min(d["calibration"]["history"], key=lambda h: h["macro_nll"]),
        )
        self.assertEqual(d["tydi"]["r326"]["matched"], d["tydi"]["r321"]["matched"])
        self.assertEqual(d["tydi"]["r326"]["unnecessary"], 0)
        self.assertEqual(read(323)["gate"]["weights"]["threshold"], 1.01)
        self.assertEqual(
            read(325)["probe"]["encoder"], read(321)["calibration"]["weights"]
        )

    def test_live(self):
        for n in (323, 325, 326):
            live = read(n, "interleaved")
            self.assertEqual(live["fixture"], read(322, "interleaved")["fixture"])
            for s, methods in live["splits"].items():
                for k, t in methods.items():
                    if k == "r321":
                        expected = read(321)["results"][s]["unadjusted"]
                    elif k == "V292":
                        expected = read(322)["results"][s]["scores"][k]
                    elif n == 323:
                        expected = read(323)["results"][s]["scores"][k]
                    elif n == 325 and k != "probe":
                        expected = read(324)["results"][k][s]
                    else:
                        expected = read(n)["results"][s]
                    self.assertEqual(t["n"], expected["exact"][1])
                    self.assertLessEqual(
                        abs(t["correct"] - expected["exact"][0]), t["changed_decisions"]
                    )
                    self.assertEqual(t["timed_requests"], 2 * t["whole_requests"][1])
                    self.assertGreaterEqual(t["p95"], t["p50"])
