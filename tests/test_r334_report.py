"""Check the public decision totals against the experiment artifacts."""

import unittest
from xml.etree.ElementTree import parse
from test_r331_report import read, check_guard, DIR


class EvidenceReport(unittest.TestCase):
    def test_full_context(self):
        changed = read("r335-inputs")
        self.assertEqual(changed["packing"]["inputs"], read("r334-inputs")["combined"])
        self.assertEqual(sum(changed["packing"]["languages"].values()), 243)
        for s in changed["visibility"].values():
            self.assertEqual(
                s["truncated"] + s["collapsed_families"] + s["invisible_options"], 0
            )
        new = read("r335-dev")
        previous = read("r334-dev")["models"]["bilge"]["fit"]
        for k in [
            "parent",
            "data",
            "order",
            "epochs",
            "parameters",
            "encoder_lr",
            "head_lr",
        ]:
            self.assertEqual(new["fit"][k], previous[k])
        self.assertFalse(new["advance"])
        self.assertFalse(check_guard(new["fit"]["baseline"], new["fit"]["after"]))
        trial = read("r335-interventions")
        self.assertEqual(trial["fixture"], read("r334-interventions")["fixture"])
        self.assertEqual(len(trial["scores"]), 4)
        for s in trial["scores"].values():
            self.assertEqual(
                s["short"]["correct"] + s["restored"]["correct"], s["correct"]
            )
            self.assertEqual([s["restored"][k] for k in ("correct", "n")], [8, 21])
        self.assertEqual(trial["paired"]["combined"]["net"], -3)

    def test_balance(self):
        m = read("r334-manifest")
        self.assertEqual(m["distribution"], {"train": 480, "dev": 120})
        for key, n, count in (
            ("languages", 20, 30),
            ("categories", 10, 60),
            ("statuses", 3, 200),
        ):
            self.assertEqual(len(m[key]), n)
            self.assertEqual(set(m[key].values()), {count})
        self.assertEqual(m["reviewed"], m["authored"])
        self.assertEqual(m["reviewed"], m["agreed"] + m["invalid"] + m["disagreement"])
        self.assertEqual(
            (m["complete_families"] - sum(m["rejected_families"].values())) * 3,
            m["accepted"],
        )
        self.assertEqual(m["exact_overlap"], 0)
        self.assertEqual(sum(s["hits"] for s in m["usage"].values()), 146)
        self.assertAlmostEqual(sum(s["usd"] for s in m["usage"].values()), 4.6760418)

    def test_matched_training(self):
        arms = read("r334-dev")["models"]
        self.assertEqual(len({a["fit"]["order"] for a in arms.values()}), 1)
        for name, a in arms.items():
            fit = a["fit"]
            self.assertGreater(fit["l2"], 0)
            self.assertEqual(fit["data"], read("r334-inputs")["combined"])
            self.assertEqual(fit["tensors_changed"], {"valeya": 32, "bilge": 4}[name])
            self.assertEqual(a["advance"], check_guard(fit["baseline"], fit["after"]))
            self.assertEqual(a["advance"], name == "valeya")
            r = read("r334-" + name + "-reduced")
            self.assertEqual(r["fixture"], read("r333-audit")["fixture"])
            self.assertEqual(r["checkpoint"], fit["checkpoint"])
        exp = read("r334-interventions")
        for a in exp["scores"].values():
            self.assertEqual(sum(a["correct_by"]["role"].values()), a["correct"])
            self.assertEqual(sum(a["distinct_codes"].values()), 40)
            self.assertLessEqual(a["complete"], min(a["correct_by"]["role"].values()))
        for k, diffs in exp["paired"].items():
            for ref, d in diffs.items():
                self.assertEqual(
                    d["net"],
                    exp["scores"][k]["correct"] - exp["scores"][ref]["correct"],
                )

    def test_rejections(self):
        parse(DIR / "r334.svg")
        panels = read("r334-benchmark")["results"]
        for key, cuts in read("r334-breakdown").items():
            panel = panels[key]
            for cut in cuts.values():
                self.assertEqual(sum(v["n"] for v in cut.values()), panel["replayed"])
                delta = sum(v["current"] - v["previous"] for v in cut.values())
                self.assertEqual(delta, panel["valeya"]["paired"]["net"])
                self.assertEqual(
                    sum(
                        v.get("current_none", 0) - v.get("previous_none", 0)
                        for v in cut.values()
                    ),
                    panel["valeya"]["by_status"]["none_of_the_above"][0]
                    - panel["v321"]["by_status"]["none_of_the_above"][0],
                )
        self.assertEqual(panels["multiple"]["valeya"]["paired"]["net"], 123)
        self.assertGreater(
            read("r334-paired")["turkish"]["current"],
            read("r334-paired")["turkish"]["prior"],
        )
        for name, trials in read("r334-interleaved")["splits"].items():
            for k, timing in trials.items():
                panel = panels[name]["v321" if k == "r321" else k]
                self.assertEqual([timing["correct"], timing["n"]], panel["exact"])
                self.assertEqual(timing["changed_decisions"], 0)
