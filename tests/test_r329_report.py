"""Cross-check released scores, checkpoint lineage, and status-specific losses."""

import json
from pathlib import Path
import unittest


def load(name):
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "benchmarks" / (name + ".json")
        ).read_bytes()
    )


class Matched(unittest.TestCase):
    def test_replacements(self):
        a, b = [load(f"r{i}-benchmark") for i in (327, 328)]
        self.assertEqual(len({fit["data"] for fit in b["fits"].values()}), 1)
        self.assertEqual(
            len({fit["order"] for doc in (a, b) for fit in doc["fits"].values()}), 1
        )
        for name, fit in b["fits"].items():
            old = a["fits"][name]
            self.assertEqual(fit["parent"], old["parent"])
            self.assertNotEqual(fit["data"], old["data"])
            self.assertNotEqual(fit["checkpoint"], old["checkpoint"])
            self.assertGreater(fit["tensors_changed"], 0)
            self.assertGreater(fit["l2"], 0)
        clock = load("r328-interleaved")
        self.assertEqual(clock["fixture"], load("v327-speed")["fixture"])
        for s, panel in b["results"].items():
            self.assertEqual(panel["v321"]["exact"], a["results"][s]["v321"]["exact"])
            if not panel["replayed"]:
                continue
            for name in b["fits"]:
                sub = panel[name]
                self.assertEqual(
                    sub["exact"][0], sum(v[0] for v in sub["by_status"].values())
                )
                self.assertEqual(
                    sub["exact"][0] - panel["v321"]["exact"][0], sub["paired"]["net"]
                )
                if s in clock["splits"]:
                    row = clock["splits"][s][name]
                    self.assertLessEqual(
                        abs(row["correct"] - sub["exact"][0]), row["changed_decisions"]
                    )
                    self.assertEqual(
                        row["timed_requests"],
                        row["whole_requests"][1] * clock["timed_passes"],
                    )

    def test_scope(self):
        b = load("r328-benchmark")
        scored = load("r329-benchmark")
        losses = load("r329-confidence")
        self.assertEqual(losses["checkpoint"], b["fits"]["valeya"]["checkpoint"])
        self.assertTrue(scored["accuracy_gate"])
        self.assertFalse(losses["passed"])
        for split, row in load("r329-paired")["results"].items():
            comp = losses["results"][split]
            result = scored["results"][split]
            base = b["results"][split]["v321"]
            self.assertAlmostEqual(row["reduction"], comp["prior"] - comp["brier"])
            self.assertEqual(
                row["n"], sum(sum(v.values()) for v in row["by_status"].values())
            )
            self.assertEqual(result["switched"], comp["switched"])
            self.assertLessEqual(comp["switched"], row["n"])
            for status, events in row["by_status"].items():
                self.assertEqual(
                    result["by_status"][status][0] - base["by_status"][status][0],
                    events.get("gained", 0) - events.get("lost", 0),
                )
        self.assertEqual(
            losses["passed"],
            all(x["brier"] <= x["prior"] for x in losses["results"].values()),
        )


if __name__ == "__main__":
    unittest.main()
