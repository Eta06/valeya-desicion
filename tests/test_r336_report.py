"""Replay the public selection and aggregation checks without access to training text."""

from test_r331_report import read, check_guard
import unittest


class SinglePass(unittest.TestCase):
    def test_batch_replay(self):
        records = read("r336-stability")
        rows = records["tests"]
        self.assertEqual({r["padded_tokens"] for r in rows.values()}, {80})
        self.assertEqual(
            read("r336-interleaved")["splits"]["turkish"]["bilge"]["changed_decisions"],
            records["changed"],
        )
        for rec in rows.values():
            self.assertTrue(0 < rec["top_gap"] < 0.005)
            self.assertEqual(rec["agrees_with_live"], rec["size"] < 20)
            self.assertEqual(rec["agrees_with_batch"], rec["size"] == 20)

    def test_recoveries(self):
        records = read("r336-rejections")["results"]
        for split, rec in records.items():
            codes = rec["by_correctness"]
            self.assertEqual(sum(codes.values()), rec["n"])
            self.assertEqual(rec["recovered"] + rec["still_lost"], rec["r334_lost"])
            for j, (exp, arm) in enumerate(
                [("r334", "v321"), ("r334", "valeya"), ("r336", "valeya")]
            ):
                n = sum(value for code, value in codes.items() if code[j] == "1")
                before = read(exp + "-benchmark")["results"][split][arm]
                self.assertEqual(
                    [n, rec["n"]], before["by_status"]["none_of_the_above"]
                )

    def test_eligibility(self):
        dev = read("r336-dev")
        benchmark = read("r336-benchmark")
        for name, rec in dev.items():
            trials = rec["trials"]
            start = trials[0]["dev"]
            trained = read("r334-dev")["models"][name]["fit"]
            self.assertEqual(start, trained["baseline"])
            self.assertEqual(trials[-1]["dev"], trained["after"])
            self.assertEqual(rec["order"], trained["order"])
            good = []
            for t in trials[1:-1]:
                current = t["dev"]
                checks = [
                    current[key]["groups"][s][0] >= start[key]["groups"][s][0]
                    for key in ("old", "new")
                    for s in ("none", "pending", "supported")
                ]
                if check_guard(start, current) and all(checks):
                    good.append(t["alpha"])
                self.assertEqual(
                    all(t["checks"].values()),
                    all(checks) and check_guard(start, current),
                )
            self.assertEqual(good, [rec["selected"]])
            fit = benchmark["fits"][name]
            self.assertEqual(fit["alpha"], rec["selected"])
            self.assertEqual(
                fit["weights"],
                next(t["weights"] for t in trials if t["alpha"] == rec["selected"]),
            )

    def test_panels(self):
        benchmark = read("r336-benchmark")
        self.assertEqual(benchmark["evaluation_api_calls"], 0)
        before = read("r334-benchmark")["results"]
        paired = read("r336-paired")
        for key, p in benchmark["results"].items():
            for k in ("V292", "v321", "replayed"):
                self.assertEqual(p[k], before[key][k])
            for name in ("valeya", "bilge"):
                if not p["replayed"]:
                    self.assertNotIn(name, p)
                    continue
                self.assertEqual(
                    p[name]["exact"][0] - p["v321"]["exact"][0],
                    p[name]["paired"]["net"],
                )
                a = paired[key][name]
                self.assertEqual(a["n"], p["replayed"])
                self.assertAlmostEqual(a["prior"] - a["current"], a["reduction"])
                self.assertAlmostEqual(a["current"], p[name]["routed_brier"])

    def test_live(self):
        live = read("r336-interleaved")
        self.assertEqual(live["fixture"], read("r334-interleaved")["fixture"])
        self.assertEqual(live["api_calls"], 0)
        for tag, s in live["splits"].items():
            for name, v in s.items():
                ref = read("r336-benchmark")["results"][tag][
                    "v321" if name == "r321" else name
                ]
                self.assertEqual(v["timed_requests"], 2 * v["whole_requests"][1])
                self.assertLessEqual(
                    abs(v["correct"] - ref["exact"][0]), v["changed_decisions"]
                )
                self.assertLessEqual(v["p50"], v["p95"])
        control = read("r334-interventions")
        for arm in read("r336-interventions").values():
            self.assertEqual(arm["fixture"], control["fixture"])
            self.assertEqual(
                arm["scores"]["correct"] - control["scores"]["v327"]["correct"],
                arm["paired"]["net"],
            )
