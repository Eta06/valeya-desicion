"""Verify the matched counts, timing trace, package pins and release chart."""

import hashlib, json, unittest
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from tools.render_v467 import render
from valeya.expert_v467 import MANIFEST_SHA256
from valeya.expert_v443 import MANIFEST_SHA256 as OLD

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "benchmarks"
D = json.loads((B / "v467-comparison.json").read_bytes())
M = D["models"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Release467(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(D["new_hosted_calls"], 0)
        self.assertEqual(D["version"], "v467")
        for file, pin in D["inputs"].items():
            self.assertEqual(digest(B / (file + ".json")), pin)
        self.assertEqual(len(D["panels"]), 10)
        baseline = json.loads((B / "r448-comparison.json").read_bytes())
        self.assertEqual(set(M), {"v443", "v467", "jev", "ultra"})
        for k in ["v443", "jev", "ultra"]:
            self.assertEqual(M[k], baseline["models"][k])
        for k, p in D["panels"].items():
            for key in ["fixture", "n", "requests", "v443"]:
                self.assertEqual(p[key], baseline["panels"][k][key])
            self.assertEqual(p["named"] + p["described"] + p["other"], p["n"])
            self.assertEqual(
                p["changed"]["net"], p["changed"]["gained"] - p["changed"]["lost"]
            )
            self.assertEqual(p["changed"]["net"], p["v467"] - p["v443"])
        self.assertEqual(M["v467"]["exact"], D["panels"]["multiple"]["v467"])

    def test_matching_and_errors(self):
        for k, q in M.items():
            self.assertAlmostEqual(q["accuracy"], q["exact"] / 4412)
            v = q["when_present"]
            matrix = q["outcomes"]
            self.assertEqual(v["n"], 2628)
            self.assertEqual(v["picks"], matrix["present"]["present"])
            self.assertEqual(
                v["picks"], v["exact"] + v["wrong_size"] + v["same_size_wrong"]
            )
            self.assertEqual(v["exact"], q["supported"]["correct"])
            self.assertEqual(sum(m["correct"] for m in q["sizes"].values()), v["exact"])
            self.assertEqual(
                sum(m["correct"] for m in q["actions"].values()), q["exact"]
            )
            self.assertEqual(sum(m["n"] for m in q["language"].values()), 4412)
            self.assertEqual(
                sum(m["correct"] for m in q["language"].values()), q["exact"]
            )
            for role, s in q["status"].items():
                self.assertAlmostEqual(
                    s["f1"], 2 * s["tp"] / (s["predicted"] + s["needed"])
                )
            if k == "v467":
                continue
            for unit, a, b in [
                ("decisions", M["v467"]["exact"], q["exact"]),
                (
                    "pairs",
                    M["v467"]["requests"]["multiple_exact"],
                    q["requests"]["multiple_exact"],
                ),
            ]:
                c = D["paired"][k][unit]
                self.assertEqual(a - b, c["net"])
                self.assertEqual(c["net"], c["gained"] - c["lost"])
                self.assertEqual(c["draws"], 20000)
            for tag, v in D["by_task"][k].items():
                if tag.startswith("lang-"):
                    locale = tag[5:]
                    self.assertEqual(
                        v["net"],
                        M["v467"]["language"][locale]["correct"]
                        - q["language"][locale]["correct"],
                    )
        self.assertTrue(all(D["checks"].values()))
        self.assertGreaterEqual(D["panels"]["multiple"]["changed"]["net"], 89)
        self.assertLess(M["v467"]["brier"], M["v443"]["brier"])
        self.assertTrue(D["training"]["transfer"]["approved"])
        for name in ("diagnostic", "contrast"):
            self.assertGreaterEqual(D["panels"][name]["changed"]["net"], -2)
        for name in ("turkish", "product", "archive"):
            self.assertGreaterEqual(D["panels"][name]["changed"]["net"], 0)

    def test_interleaved_times(self):
        t = D["timing"]
        self.assertEqual(t["power"], "AC Power")
        samples = t["samples"]
        self.assertEqual(
            (t["warmup"], len(samples), sum(e["decisions"] for e in samples)),
            (12, 256, 327),
        )
        self.assertEqual({s["order"] for s in samples}, {"v443", "v467"})
        draws = np.random.default_rng(t["seed"]).integers(256, size=(5000, 256))
        ms = {}
        for key, res in t["results"].items():
            x = np.asarray([r[key] for r in samples])
            self.assertTrue((x > 0).all() and np.isfinite(x).all())
            ms[key] = x
            np.testing.assert_allclose(
                np.percentile(x, [50, 95, 99]), res["p50_p95_p99_ms"], rtol=1e-9
            )
            self.assertAlmostEqual(x.mean(), res["mean_ms"])
            self.assertLess(res["worst_confidence_delta"], 0.0002)
            self.assertEqual(
                res["calls"], sum(r["calls"] for r in samples) if key == "v467" else 0
            )
        deltas = np.median(ms["v467"][draws], axis=1) - np.median(
            ms["v443"][draws], axis=1
        )
        np.testing.assert_allclose(
            np.percentile(deltas, [2.5, 97.5]),
            t["results"]["v467"]["paired_delta"]["median_difference_ci_ms"],
        )

    def test_archive_and_replay(self):
        m = json.loads((B / "v467-model-manifest.json").read_bytes())
        self.assertEqual(m["manifest_sha256"], MANIFEST_SHA256)
        self.assertEqual(m["expert_sha256"], OLD)
        self.assertEqual(m["sha256"], D["bundle_sha256"])
        r = D["replay"]
        self.assertEqual(r["archive"], m["sha256"])
        self.assertEqual(r["changes"], 0)
        self.assertLess(r["maximum_error"], 0.0002)
        self.assertEqual(r["decisions"], sum(v["n"] for v in D["panels"].values()))
        self.assertEqual(r["prompts"], 20314 + r["context"]["branches"])
        self.assertEqual(r["unique_named"], r["context"]["questions"])
        for key, pin in r["source"].items():
            self.assertEqual(digest(ROOT / "valeya" / (key + ".py")), pin)
        nested = json.loads((B / "v443-model-manifest.json").read_bytes())
        for f, info in nested["contents"].items():
            self.assertEqual(m["contents"]["expert/" + f], info)
        file = B / "v467-downloaded.json"
        if file.exists():
            proof = json.loads(file.read_bytes())
            self.assertEqual(proof["sha256"], m["sha256"])
            self.assertEqual(proof["bytes"], m["bytes"])
            self.assertEqual(proof["report"], digest(B / "v467-comparison.json"))
            self.assertEqual(proof["replay"], r)
            self.assertEqual(sum(p["changes"] for p in proof["panels"].values()), 0)

    def test_charts(self):
        self.assertEqual(render(D), (B / "v467.svg").read_text())
        for tr in (True, False):
            x = ElementTree.fromstring(render(D, tr))
            self.assertIn("v467", " ".join(x.itertext()))
