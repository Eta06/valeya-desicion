"""Cross-check training, routing, dynamic menus and request-level timing."""

import json
from pathlib import Path
import unittest
from xml.etree.ElementTree import parse

DIR = Path(__file__).resolve().parents[1] / "benchmarks"


def read(name):
    return json.loads((DIR / (name + ".json")).read_bytes())


def check_guard(start, current):
    def count(x, k):
        return sum(x[t]["groups"][k][0] for t in ("old", "new"))

    return (
        current["exact"] > start["exact"]
        and all(current[k]["exact"] >= start[k]["exact"] for k in ("old", "new"))
        and all(
            count(current, k) >= count(start, k)
            for k in ("pending", "supported", "none")
        )
    )


class Reports(unittest.TestCase):
    def test_reencoded_training(self):
        pool = read("r333-inputs")
        runs = read("r333-dev")["models"]
        archive = read("r333-audit")
        self.assertEqual(pool["widths"], {"2": 320, "3": 320})
        self.assertEqual(pool["training"], 1425 + 640)
        self.assertEqual(pool["original"], read("r332-views")["inputs"])
        self.assertEqual(sorted(pool["languages"].values()), [32] * 20)
        self.assertEqual(archive["train_text_overlap"], 0)
        self.assertEqual(len({r["fit"]["order"] for r in runs.values()}), 1)
        for name, rec in runs.items():
            fit = rec["fit"]
            old = read("r332-" + name + "-reduced")
            new = read("r333-" + name + "-reduced")
            self.assertEqual(new["fixture"], old["fixture"])
            self.assertEqual(new["fixture"], archive["fixture"])
            self.assertEqual(fit["checkpoint"], new["checkpoint"])
            self.assertEqual(fit["data"], pool["combined"])
            self.assertGreater(fit["tensors_changed"], 0)
            self.assertGreater(fit["l2"], 0)
            self.assertEqual(check_guard(fit["baseline"], fit["after"]), rec["advance"])
            self.assertFalse(rec["advance"])
            score = new["scores"]["r333"]
            for tag, before in old["scores"].items():
                paired = new["paired"][tag]
                self.assertEqual(paired["net"], score["correct"] - before["correct"])
                self.assertEqual(paired["net"], paired["gained"] - paired["lost"])
            for tag, block in archive["counts"][name].items():
                groups = (score if tag == "r333" else old["scores"][tag])["groups"]
                for outcome in block.values():
                    self.assertEqual(
                        outcome["n"],
                        sum(outcome.get(k, 0) for k in ("none", "ask", "nonempty")),
                    )
                for key in ("n", "correct"):
                    self.assertEqual(block["one_match"][key], groups["count_1"][key])
                    self.assertEqual(
                        sum(v[key] for k, v in block.items() if k != "one_match"),
                        groups["count_0"][key],
                    )

    def test_replay(self):
        doc = read("r331-benchmark")
        control = read("r330-dev")["models"]
        experiment = read("r331-dev")
        for name, entry in experiment.items():
            fit = doc["fits"][name]
            self.assertEqual(entry["fit"], fit)
            self.assertIn(fit["selected"], entry["eligible"])
            self.assertEqual(entry["reference"], control[name]["fit"]["checkpoint"])
            self.assertTrue(check_guard(fit["baseline"], fit["after"]))
            self.assertGreater(fit["l2"], 0)
            self.assertEqual(fit["epochs"], len(entry["absolute_differences"]))
            for diffs in entry["absolute_differences"]:
                self.assertTrue(
                    all(k.split(".")[-1] in ("grad", "nll", "brier") for k in diffs)
                )
        self.assertEqual(len({t["fit"]["order"] for t in experiment.values()}), 1)
        self.assertTrue(parse(DIR / "r331.svg").getroot().tag.endswith("svg"))
        times = read("r331-interleaved")
        self.assertEqual(times["fixture"], read("v327-speed")["fixture"])
        for split, models in times["splits"].items():
            for name, t in models.items():
                self.assertEqual(t["changed_decisions"], 0)
                self.assertEqual(
                    [t["correct"], t["n"]],
                    doc["results"][split]["v321" if name == "r321" else name]["exact"],
                )
                self.assertEqual(
                    t["timed_requests"], times["timed_passes"] * t["whole_requests"][1]
                )

    def test_brier_and_rejections(self):
        for s, p in read("r331-paired").items():
            before = read("r327-valeya-previous-confidence")["results"][s]
            after = read("r331-valeya-new-confidence")["results"][s]
            self.assertAlmostEqual(p["prior"], before["scaled"]["brier"])
            self.assertAlmostEqual(p["current"], after["scaled"]["brier"])
            self.assertAlmostEqual(p["reduction"], p["prior"] - p["current"])
            panel = read("r331-benchmark")["results"][s]
            self.assertEqual(panel["replayed"], p["n"])
            self.assertEqual(
                panel["v321"]["exact"],
                read("r328-benchmark")["results"][s]["v321"]["exact"],
            )
            self.assertEqual(
                sum(p["delta_by_language"].values()), panel["valeya"]["paired"]["net"]
            )
            for status, changes in p["by_status"].items():
                value = panel["valeya"]["by_status"][status][0]
                base = panel["v321"]["by_status"][status][0]
                self.assertEqual(
                    value - base, changes.get("gained", 0) - changes.get("lost", 0)
                )
            self.assertEqual(
                sum(p["lost_rejections"].values()),
                p["by_status"].get("none_of_the_above", {}).get("lost", 0),
            )

    def test_training_views(self):
        views = read("r332-views")
        self.assertEqual(sum(views["original"].values()), views["projected_rows"])
        self.assertEqual(sum(views["projected"].values()), 640 * 10)
        self.assertEqual(sum(views["from_pending"].values()), 160 * 10)
        for name, r in read("r332-dev")["models"].items():
            base = read("r330-dev")["models"][name]["fit"]
            fit = r["fit"]
            self.assertEqual(fit["data"], views["inputs"])
            for k in ("data", "order", "parent", "epochs", "baseline"):
                self.assertEqual(fit[k], base[k])
            self.assertEqual(r["advance"], check_guard(fit["baseline"], fit["after"]))
            self.assertFalse(r["advance"])
            self.assertFalse(r["checks"]["none"])

    def test_reduced_menus(self):
        c = read("r332-controls-reduced")
        self.assertEqual(
            c["checkpoints"]["v327"], read("v327-model-manifest")["weights_sha256"]
        )
        for name in ("valeya", "bilge"):
            d = read("r332-" + name + "-reduced")
            self.assertEqual(d["fixture"], c["fixture"])
            self.assertEqual(
                d["checkpoints"]["r332"],
                read("r332-dev")["models"][name]["fit"]["checkpoint"],
            )
            self.assertEqual(
                d["checkpoints"]["r331"], read("r331-dev")[name]["fit"]["checkpoint"]
            )
            self.assertEqual(
                d["scores"]["r332"]["correct"] - d["scores"]["r331"]["correct"],
                d["paired"]["net"],
            )
            for score in [*d["scores"].values(), *c["scores"].values()]:
                g = score["groups"]
                self.assertEqual((score["n"], score["documents"]), (1600, 160))
                self.assertEqual(g["resolved"]["n"] + g["pending_remains"]["n"], 400)
                for k, expected in (("correct", score["correct"]), ("n", score["n"])):
                    self.assertEqual(
                        sum(t[k] for key, t in g.items() if key.startswith("count_")),
                        expected,
                    )
                    self.assertEqual(
                        sum(
                            g[key][k]
                            for key in (
                                "selected",
                                "constraint_conflict",
                                "needs_clarification",
                                "none_of_the_above",
                            )
                        ),
                        expected,
                    )
            if name == "bilge":
                self.assertTrue(
                    all(x["direct_prefix_checks"] == 48 for x in d["scores"].values())
                )


if __name__ == "__main__":
    unittest.main()
