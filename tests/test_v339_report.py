"""Verify the released results and the claims in the language table."""

import json
from pathlib import Path
import unittest

BASE = Path(__file__).resolve().parent.parent


def read(stem):
    return json.loads((BASE / "benchmarks" / (stem + ".json")).read_text())


class Results(unittest.TestCase):
    def test_public_download_and_cap_audit(self):
        rec = read("v339-download")
        self.assertEqual(rec["sha256"], read("v339-verification")["sha256"])
        self.assertEqual(rec["version"], "v339")
        self.assertEqual(rec["cpu_offline"]["named-menu"], ["needs_clarification"])
        audit = read("r339-cap-errors")["results"]["multiple"]["errors"]
        self.assertEqual(sum(audit["all"].values()), 438)
        self.assertEqual(audit["all"]["exact"], 43)
        self.assertEqual(sum(audit["protected"].values()), 279)
        for kind, count in audit["all"].items():
            self.assertEqual(
                count, audit["named"].get(kind, 0) + audit["other"].get(kind, 0)
            )

    def test_gates_and_eligibility(self):
        report = read("r337-gates")
        for tag, arms in report["criteria"].items():
            for name, checks in arms.items():
                self.assertEqual(
                    all(checks.values()), name == "valeya" and tag in ("r338", "r339")
                )
        losses = report["measurements"]["multiple"]
        self.assertEqual(losses["missed"], 117)
        self.assertEqual(sum(losses["languages"].values()), 117)
        self.assertEqual(losses["results"]["r339"]["valeya"]["recovered"], 117)
        for part in ("turkish", "multiple"):
            paired = report["measurements"][part]["results"]["r339"]["valeya"]
            self.assertGreater(paired["ci95"][0], 0)
            self.assertLess(paired["current"], paired["prior"])
            for outcome in ("none_of_the_above", "needs_clarification"):
                self.assertEqual(paired["by_status"][outcome].get("lost", 0), 0)

    def test_bundle(self):
        meta = read("v339-model-manifest")
        timing = read("v339-speed")
        replay = read("v339-verification")
        self.assertEqual(timing["fixture"], replay["fixture"])
        for data in (timing, replay):
            self.assertEqual(data["sha256"], meta["archive_sha256"])
        self.assertEqual(meta["bytes"], replay["bytes"])
        bench = read("r339-benchmark")["results"]
        for panel, n in (("product", 207), ("turkish", 272), ("multiple", 1488)):
            stats = bench[panel]["valeya"]
            record = replay["live"][panel]["fallback"]
            self.assertEqual(record["correct"], n)
            self.assertEqual(stats["exact"], [n, record["n"]])
            self.assertAlmostEqual(
                record["confidence"]["scaled"]["brier"], stats["routed_brier"], places=6
            )
            self.assertEqual(record["changed"], 0)
            if panel != "multiple":
                self.assertEqual(timing["results"][panel]["v339"]["correct"], n)
        for panel, r in replay["controls"].items():
            self.assertEqual(r["changed"], 0)
            self.assertEqual(bench[panel]["v321"]["exact"], [r["correct"], r["n"]])

    def test_archive(self):
        bench = read("r339-benchmark")["results"]["multiple"]
        old = bench["v321"]["languages"]
        new = bench["valeya"]["languages"]
        report = (BASE / "docs/releases/v339.md").read_text()
        self.assertEqual(len(new), 23)
        self.assertEqual(new.keys(), old.keys())
        self.assertEqual(sum(x[1] for x in new.values()), 4412)
        diff = 0
        for code, (a, n) in old.items():
            b, m = new[code]
            self.assertEqual(m, n)
            change = format(b - a, "+d") if b != a else "0"
            self.assertIn(f"({code}) | {n} | {a} | {b} | {change} |", report)
            diff += b - a
        self.assertEqual(diff, 39)
        self.assertEqual(bench["valeya"]["paired"]["net"], diff)
        self.assertGreater(bench["valeya"]["paired"]["ci95_pp"][0], 0)

    def test_matched_training(self):
        pair = read("r340-dev")
        self.assertEqual(pair["valeya"]["order"], pair["bilge"]["order"])
        for name, fit in pair.items():
            self.assertFalse(fit["advance"])
            self.assertFalse(fit["checks"]["old_none"])
            self.assertGreater(fit["l2"], 0)
            self.assertEqual(fit["tensors_changed"], 32 if name == "valeya" else 4)
            self.assertEqual(fit["anchors"]["training"], 1905)


if __name__ == "__main__":
    unittest.main()
