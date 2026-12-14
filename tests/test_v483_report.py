"""Verify the matched counts, timing trace, package pins and release chart."""

import hashlib, json, unittest
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from tools.render_v483 import render
from valeya.expert_v483 import MANIFEST_SHA256
from valeya.expert_v467 import MANIFEST_SHA256 as OLD

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "benchmarks"
D = json.loads((B / "v483-comparison.json").read_bytes())
M = D["models"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Release483(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(D["new_hosted_calls"], 0)
        self.assertEqual(D["version"], "v483")
        for file, pin in D["inputs"].items():
            self.assertEqual(digest(B / (file + ".json")), pin)
        self.assertEqual(len(D["panels"]), 10)
        baseline = json.loads((B / "v467-comparison.json").read_bytes())
        self.assertEqual(
            set(M),
            {
                "v443",
                "v467",
                "v483",
                "R477",
                "R477-full",
                "R477-selective",
                "jev",
                "ultra",
            },
        )
        for k, q in baseline["models"].items():
            self.assertEqual(q, M[k])
        for k, p in D["panels"].items():
            for key in ["fixture", "n", "requests", "v443"]:
                self.assertEqual(p[key], baseline["panels"][k][key])
            self.assertEqual(p["v467"]["exact"], baseline["panels"][k]["v467"])
            self.assertEqual(p["v467"]["additional"], p["v483"]["additional"])
            self.assertEqual(p["v467"]["inkling"], 0)
            self.assertEqual(p["v483"]["inkling"], p["R477"]["inkling"])
            self.assertEqual(
                p["R477-full"]["inkling"],
                p["v483"]["inkling"] + p["v483"]["additional"],
            )
            self.assertEqual(
                p["v483"]["exact"] - p["v467"]["exact"], p["R477"]["exact"] - p["v443"]
            )
        for c in D["checks"].values():
            self.assertTrue(all(c.values()))
        for k, v in D["research"].items():
            self.assertEqual(all(v["conditions"].values()), v["eligible"])
            if k in ("R477-full", "R477-selective"):
                self.assertFalse(v["eligible"])
                self.assertFalse(v["conditions"]["contrast"])
        self.assertGreaterEqual(D["paired"]["v483"]["v467"]["decisions"]["net"], 89)
        for tag in ("diagnostic", "contrast", "archive", "turkish", "product"):
            panel = D["panels"][tag]
            self.assertGreaterEqual(
                panel["v483"]["exact"] - panel["v443"],
                -2 if tag in ("diagnostic", "contrast") else 0,
            )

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
        for name, matches in D["paired"].items():
            self.assertEqual(M[name]["exact"], D["panels"]["multiple"][name]["exact"])
            for k, stats in matches.items():
                for unit, a, b in [
                    ("decisions", M[name]["exact"], M[k]["exact"]),
                    (
                        "pairs",
                        M[name]["requests"]["multiple_exact"],
                        M[k]["requests"]["multiple_exact"],
                    ),
                ]:
                    entry = stats[unit]
                    self.assertEqual(a - b, entry["net"])
                    self.assertEqual(entry["net"], entry["gained"] - entry["lost"])
                    self.assertEqual(entry["draws"], 20000)
        for k, slices in D["by_task"].items():
            for tag, v in slices.items():
                if tag.startswith("lang-"):
                    locale = tag[5:]
                    self.assertEqual(
                        v["net"],
                        M["v483"]["language"][locale]["correct"]
                        - M[k]["language"][locale]["correct"],
                    )
        self.assertLess(M["v483"]["brier"], M["v467"]["brier"])
        self.assertEqual(
            sum(v["n"] for v in D["errors"]["by_reader_and_target"].values()), 4412
        )
        self.assertEqual(
            sum(v["exact"] for v in D["errors"]["by_reader_and_target"].values()),
            M["v483"]["exact"],
        )

    def test_interleaved_times(self):
        t = D["timing"]
        self.assertEqual(t["power"], "AC Power")
        samples = t["samples"]
        self.assertEqual(
            (t["warmup"], len(samples), sum(e["decisions"] for e in samples)),
            (12, 256, 327),
        )
        self.assertEqual(set(t["results"]), set(M) - {"jev", "ultra"})
        for s in samples:
            self.assertEqual(sorted(s["order"]), sorted(t["results"]))
            self.assertEqual(set(s["measure"]), set(t["results"]))
            obs = s["measure"]
            self.assertEqual(obs["v467"]["menu"], obs["v483"]["menu"])
            self.assertEqual(obs["v483"]["calls"], obs["R477"]["calls"])
        draws = np.random.default_rng(t["seed"]).integers(256, size=(5000, 256))
        ms = {}
        for key, res in t["results"].items():
            lst = [r["measure"][key] for r in samples]
            x = np.asarray([r["ms"] for r in lst])
            self.assertTrue((x > 0).all() and np.isfinite(x).all())
            ms[key] = x
            np.testing.assert_allclose(
                np.percentile(x, [50, 95, 99]), res["p50_p95_p99_ms"], rtol=1e-9
            )
            self.assertAlmostEqual(x.mean(), res["mean_ms"])
            self.assertLess(res["worst_confidence_delta"], 0.0002)
            self.assertEqual(res["calls"], sum(r["calls"] for r in lst))
            self.assertEqual(res["extra_menus"], sum(r["menu"] for r in lst))
            self.assertEqual(res["any_call"], sum(r["calls"] > 0 for r in lst))

        def bounds(a, b):
            deltas = np.median(ms[a][draws], axis=1) - np.median(ms[b][draws], axis=1)
            return np.percentile(deltas, [2.5, 97.5])

        np.testing.assert_allclose(bounds("v483", "v467"), t["vs_v467_ci_ms"])
        for key, res in t["results"].items():
            if key != "v443":
                np.testing.assert_allclose(
                    bounds(key, "v443"), res["paired_delta"]["median_difference_ci_ms"]
                )

    def test_archive_and_replay(self):
        m = json.loads((B / "v483-model-manifest.json").read_bytes())
        self.assertEqual(m["manifest_sha256"], MANIFEST_SHA256)
        self.assertEqual(m["expert_sha256"], OLD)
        self.assertEqual(m["sha256"], D["bundle_sha256"])
        r = D["replay"]
        self.assertEqual(r["archive"], m["sha256"])
        self.assertEqual(r["changes"], 0)
        self.assertLess(r["maximum_error"], 0.0002)
        self.assertEqual(r["decisions"], sum(v["n"] for v in D["panels"].values()))
        self.assertEqual(
            r["context"], sum(v["v483"]["additional"] for v in D["panels"].values())
        )
        self.assertEqual(
            r["inkling"], sum(v["v483"]["inkling"] for v in D["panels"].values())
        )
        self.assertEqual(r["provider_calls"], 0)
        self.assertEqual(
            digest(ROOT / "tools" / "inkling_adapter.cpp"),
            m["external"]["runtime"]["source"],
        )
        for key, pin in r["source"].items():
            location = (
                ROOT / key
                if key.startswith("tools/")
                else ROOT / "valeya" / (key + ".py")
            )
            self.assertEqual(digest(location), pin)
        nested = json.loads((B / "v467-model-manifest.json").read_bytes())
        for f, info in nested["contents"].items():
            self.assertEqual(m["contents"]["expert/" + f], info)
        file = B / "v483-downloaded.json"
        if file.exists():
            proof = json.loads(file.read_bytes())
            self.assertEqual(proof["sha256"], m["sha256"])
            self.assertEqual(proof["bytes"], m["bytes"])
            self.assertEqual(proof["report"], digest(B / "v483-comparison.json"))
            self.assertEqual(proof["replay"], r)
            self.assertEqual(set(proof["panels"]), set(D["panels"]))
            for label, panel in proof["panels"].items():
                expected = D["panels"][label]
                for key in ("fixture", "n", "requests"):
                    self.assertEqual(panel[key], expected[key])
                for key in ("exact", "inkling", "additional"):
                    self.assertEqual(panel[key], expected["v483"][key])
                self.assertEqual(panel["actions_changed"], 0)
                self.assertLessEqual(panel["maximum_error"], r["maximum_error"])
            self.assertEqual(
                sum(p["n"] for p in proof["panels"].values()), r["decisions"]
            )

    def test_error_attribution(self):
        a = json.loads((B / "v483-diagnosis.json").read_bytes())
        self.assertEqual(a["fixture"], D["panels"]["multiple"]["fixture"])
        for key, grp in a["groups"].items():
            m = M[key]
            x = grp["all"]
            other = grp["other"]
            self.assertEqual((x["n"], other["n"]), (4269, 143))
            self.assertEqual(x["correct"] + other["correct"], m["exact"])
            self.assertEqual(x["positives"] + other["positives"], 2628)
            self.assertEqual(
                x["positive_correct"] + other["positive_correct"],
                m["supported"]["correct"],
            )
            self.assertEqual(
                x["positive_correct"] + x["unnecessary_abstention"],
                x["if_positive_known"],
            )
            self.assertEqual(
                x["if_positive_known"] + x["wrong_count"], x["if_size_known"]
            )
            self.assertEqual(x["if_size_known"] + x["wrong_members"], x["positives"])
            self.assertEqual(
                x["collapsed_correct"],
                x["correct"] + x["collapsed_recovered"] - x["collapsed_broken"],
            )
            self.assertEqual(
                sum(t["n"] for t in grp["by_error"].values()), x["n"] - x["correct"]
            )
            self.assertEqual(
                grp["by_error"]["false_none"]["n"] + grp["by_error"]["false_ask"]["n"],
                x["refused"],
            )
            for rival, parts in grp["against"].items():
                self.assertEqual(sum(parts.values()), m["exact"] - M[rival]["exact"])
                self.assertEqual(
                    parts["present"],
                    m["supported"]["correct"] - M[rival]["supported"]["correct"],
                )

    def test_charts(self):
        self.assertEqual(render(D), (B / "v483.svg").read_text())
        for tr in (True, False):
            x = ElementTree.fromstring(render(D, tr))
            self.assertIn("v483", " ".join(x.itertext()))
