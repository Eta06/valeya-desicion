"""Check that the published comparisons describe the signed bundle and identical cases."""

import hashlib
from pathlib import Path
from xml.etree import ElementTree
import json, unittest
from valeya.dynamic import MANIFEST_SHA256

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks"


def report(name):
    return json.loads((BASE / f"v400-{name}.json").read_bytes())


class Release400(unittest.TestCase):
    def test_release_replay(self):
        manifest = report("model-manifest")
        for profile in ("pro", "flash"):
            for backend in ("cpu", "mlx"):
                with self.subTest(profile=profile, backend=backend):
                    name = f"{backend}-{profile}"
                    first = report("local-" + name)
                    replay = report("downloaded-" + name)
                    self.assertEqual(replay["phase"], "downloaded")
                    self.assertEqual(
                        replay["archive_sha256"], manifest["archive_sha256"]
                    )
                    self.assertEqual(
                        (replay["device"], replay["profile"], replay["api_calls"]),
                        (backend, profile, 0),
                    )
                    self.assertEqual(replay["checks"].keys(), first["checks"].keys())
                    self.assertEqual(
                        sum(v["n"] for v in replay["checks"].values()), 6715
                    )
                    for panel, observed in replay["checks"].items():
                        for field in (
                            "predictions",
                            "n",
                            "requests",
                            "fixture",
                            "exact",
                            "changes",
                        ):
                            self.assertEqual(
                                observed[field],
                                first["checks"][panel][field],
                                (panel, field),
                            )
                        self.assertEqual(len(observed["predictions"]), 64)
                        self.assertEqual(observed["reversed"], 0)

    def test_bundle_and_execution(self):
        m = report("model-manifest")
        comp = report("comparison")
        self.assertEqual(m["manifest_sha256"], MANIFEST_SHA256)
        self.assertEqual(m["bytes"], 1060842191)
        self.assertEqual(m["archive_sha256"], comp["archive_sha256"])
        self.assertEqual(
            comp["speed_sha256"],
            hashlib.sha256((BASE / "v400-speed.json").read_bytes()).hexdigest(),
        )
        for run in ("speed", "latency"):
            self.assertEqual(report(run)["archive"], m["archive_sha256"])
        for device in ("cpu", "mlx"):
            for profile in ("pro", "flash"):
                with self.subTest(profile=profile, device=device):
                    v = report(f"local-{device}-{profile}")
                    q = comp["quality"][device][profile]
                    self.assertEqual(v["archive_sha256"], m["archive_sha256"])
                    self.assertEqual(
                        (v["device"], v["profile"], v["api_calls"]),
                        (device, profile, 0),
                    )
                    self.assertTrue(all(q["guards"].values()))
                    checks = v["checks"]
                    self.assertEqual(sum(m["n"] for m in checks.values()), 6715)
                    self.assertEqual(sum(m["reversed"] for m in checks.values()), 4616)
                    errors = 0 if device == "mlx" else {"flash": 4, "pro": 5}[profile]
                    self.assertEqual(sum(t["changes"] for t in checks.values()), errors)
                    for k, check in checks.items():
                        self.assertEqual(check["batched_changes"], 0)
                        self.assertLessEqual(check["order_error"], 0.00005)
                        if k in q["panels"]:
                            p = q["panels"][k]
                            self.assertEqual(p["fixture"], check["fixture"])
                            self.assertEqual(p["exact"]["candidate"], check["exact"])
                            self.assertEqual(p["exact"]["total"], check["n"])

    def test_profile_gains(self):
        comp = report("comparison")["quality"]["mlx"]
        for key, broad, joint, tr, diag in [
            ("pro", 2181, 203, 334, 86),
            ("flash", 2160, 185, 339, 83),
        ]:
            q = comp[key]
            panels = q["panels"]
            m = panels["multiple"]
            self.assertEqual(m["exact"]["candidate"], broad)
            self.assertEqual(m["exact"]["reference"], 1488)
            self.assertEqual(
                m["multi_question"],
                {"requests": 922, "candidate": joint, "reference": 35},
            )
            self.assertGreater(m["ci95_pp"][0], 0)
            self.assertEqual(panels["archive"]["exact"]["candidate"], 203)
            self.assertEqual(panels["diagnostic"]["exact"]["candidate"], diag)
            self.assertEqual(panels["turkish"]["exact"]["candidate"], tr)
            self.assertEqual(q["archive_slices"], [18, 22, 163])
            lo, hi = q["vs_ultra"]["interval_pp"]
            self.assertLess(lo, 0)
            self.assertGreater(hi, 0)
            for p in panels.values():
                e = p["exact"]
                self.assertEqual(
                    e["gained"] - e["lost"], e["candidate"] - e["reference"]
                )
                self.assertLessEqual(p["confidence_n"], e["total"])
        a = comp["pro"]["panels"]["multiple"]["brier"]
        self.assertLess(a[1], a[0])
        self.assertGreater(comp["flash"]["panels"]["multiple"]["brier"][1], a[0])

    def test_latency_replays_and_reference(self):
        comp = report("comparison")["quality"]["mlx"]
        speed = report("speed")
        lat = report("latency")
        self.assertEqual(
            (speed["cases"], speed["rounds"], speed["warmup"]), (375, 3, 18)
        )
        self.assertEqual((lat["warm"], lat["api_calls"]), (32, 0))
        for key in ("pro", "flash"):
            trial = speed["matched"][key]
            self.assertEqual(sum(trial["changes"].values()), 0)
            for i, (x, y) in enumerate(
                zip(trial["latency"]["raw"], trial["latency"][key], strict=True)
            ):
                self.assertAlmostEqual(trial["gain"][i], 1 - y / x)
                self.assertLess(y, x)
            for name, r in comp[key]["panels"].items():
                run = lat["panels"][name]
                self.assertEqual(run["fixture"], r["fixture"])
                self.assertEqual(run["requests"], r["requests"])
                self.assertEqual(run["exact"][key], r["exact"]["candidate"])
                self.assertEqual(run["exact"]["v378"], r["exact"]["reference"])
                times = run["p50_p95_p99_ms"][key]
                self.assertEqual(sorted(times), times)
                self.assertGreater(times[0], 0)

    def test_providers(self):
        results = report("multiple-rivals")
        table = results["models"]
        self.assertEqual(set(table), {"pro", "flash", "v378", "ultra", "jev"})
        self.assertEqual(results["n"], 3490)
        self.assertEqual(
            results["fixture"], report("latency")["panels"]["multiple"]["fixture"]
        )
        for name, t in table.items():
            self.assertEqual(t["questions"], 4412)
            self.assertEqual(t["requests"]["requests"], 3490)
            self.assertEqual(t["requests"]["multiple"], 922)
            for by in ("language", "actions"):
                self.assertEqual(sum(a["n"] for a in t[by].values()), 4412)
                self.assertEqual(
                    sum(a.get("correct", 0) for a in t[by].values()), t["exact"]
                )
            if name in ("pro", "flash", "v378"):
                self.assertEqual(
                    t["exact"], report("latency")["panels"]["multiple"]["exact"][name]
                )
            else:
                api = results["api"][name]
                self.assertEqual(api["calls"], 3490)
                self.assertEqual(
                    api["version"],
                    report("comparison")["archive_rivals"][name]["version"],
                )
                self.assertGreater(api["usd"], 0)
                self.assertAlmostEqual(
                    api["usd"] * 1000 / api["calls"],
                    api["per_1000_requests_usd"],
                    places=7,
                )
                self.assertIsNone(t["brier"])
                for key in ("pro", "flash"):
                    v = results["paired"][key][name]
                    for metric, start, b in [
                        ("decisions", table[key]["exact"], t["exact"]),
                        (
                            "multi_question",
                            table[key]["requests"]["multiple_exact"],
                            t["requests"]["multiple_exact"],
                        ),
                    ]:
                        d = v[metric]
                        self.assertEqual(d["net"], start - b)
                        self.assertEqual(d["net"], d["gained"] - d["lost"])
                        self.assertEqual(d["draws"], 20000)

    def test_published_figure(self):
        tree = ElementTree.parse(BASE / "v400.svg")
        labels = {n.text for n in tree.iter("{http://www.w3.org/2000/svg}text")}
        for t in report("multiple-rivals")["models"].values():
            self.assertIn(format(t["exact"], ","), labels)
            self.assertIn(format(t["requests"]["multiple_exact"], ","), labels)
        self.assertIn("Valeya Pro", labels)
        self.assertIn("Valeya Flash", labels)
        self.assertIn("d1.3 Ultra", labels)
        self.assertIn("Jev 1.14", labels)
        self.assertIn(
            report("model-manifest")["archive_sha256"],
            (ROOT / "docs" / "releases" / "v400.md").read_text(),
        )
