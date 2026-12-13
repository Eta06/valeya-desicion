"""Consistency checks for the matched Inkling experiment."""

from pathlib import Path
from xml.etree import ElementTree
import hashlib, json, unittest
from tools.render_r448 import render

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
D = json.loads((ROOT / "r448-comparison.json").read_bytes())
M = D["models"]


class R448(unittest.TestCase):
    def test_fixtures(self):
        self.assertEqual(D["version"], "research")
        self.assertEqual(D["new_hosted_calls"], 0)
        for name, key in D["inputs"].items():
            self.assertEqual(
                hashlib.sha256((ROOT / (name + ".json")).read_bytes()).hexdigest(), key
            )
        earlier = json.loads((ROOT / "r456-comparison.json").read_bytes())
        self.assertEqual(len(D["panels"]), 10)
        for name, record in D["panels"].items():
            for key in ("v443", "fixture", "n"):
                self.assertEqual(record[key], earlier["panels"][name][key])
            for trial in ("full", "selective"):
                a = record[trial]
                q = a["vs_v443"]
                self.assertEqual(q["net"], q["gained"] - q["lost"])
                self.assertEqual(a["exact"], record["v443"] + q["net"])
                self.assertLessEqual(a["affected"], a["used"])
                self.assertLessEqual(a["affected"], record["requests"])
                self.assertLessEqual(a["used"], record["n"])
        for name in ("v443", "jev", "ultra"):
            for key in (
                "exact",
                "questions",
                "requests",
                "supported",
                "sizes",
                "actions",
                "brier",
            ):
                self.assertEqual(M[name][key], earlier["models"][name][key])

    def test_groups(self):
        self.assertEqual(
            {n: v["exact"] for n, v in M.items()},
            dict(v443=2717, selective=2911, full=2968, jev=3194, ultra=3459),
        )
        for name, m in M.items():
            self.assertEqual(
                m["requests"]["requests"] + m["requests"]["multiple"], m["questions"]
            )
            self.assertEqual(m["requests"]["multiple"], 922)
            self.assertAlmostEqual(m["accuracy"], m["exact"] / 4412)
            self.assertEqual(len(m["language"]), 23)
            self.assertEqual(m["confidence_n"], 0 if name in ("jev", "ultra") else 4412)
            for field in ("language", "actions", "sizes"):
                self.assertEqual(
                    sum(t["n"] for t in m[field].values()),
                    2628 if field == "sizes" else 4412,
                )
                self.assertEqual(
                    sum(t["correct"] for t in m[field].values()),
                    m["supported"]["correct"] if field == "sizes" else m["exact"],
                )
            q = m["when_present"]
            g = m["outcomes"]
            self.assertEqual(
                q["exact"] + q["wrong_size"] + q["same_size_wrong"], q["picks"]
            )
            self.assertEqual(q["picks"], g["present"]["present"])
            self.assertEqual(q["n"], sum(g["present"].values()))
            self.assertEqual(q["exact"], m["supported"]["correct"])
            for label, x in m["status"].items():
                self.assertEqual(x["needed"], sum(g[label].values()))
                self.assertEqual(
                    x["predicted"], sum(t.get(label, 0) for t in g.values())
                )
                self.assertAlmostEqual(x["recall"], x["tp"] / x["needed"])
                self.assertAlmostEqual(x["precision"], x["tp"] / x["predicted"])
                self.assertAlmostEqual(
                    x["f1"], 2 * x["tp"] / (x["needed"] + x["predicted"])
                )
            self.assertLessEqual(m["selection_f1"], 1.0)
        self.assertEqual(M["full"]["status"]["empty"]["predicted"], 1364)
        self.assertEqual(M["full"]["status"]["missing"]["tp"], 697)
        self.assertEqual(M["full"]["when_present"]["same_size_wrong"], 17)

    def test_replay(self):
        self.assertEqual(D["panels"]["multiple"]["full"]["used"], 3544)
        self.assertEqual(D["panels"]["multiple"]["selective"]["used"], 1010)
        for arm in ("full", "selective"):
            self.assertEqual(D["panels"]["contrast"][arm]["vs_v443"]["net"], -4)
            for system, p in D["paired"][arm].items():
                self.assertEqual(
                    p["decisions"]["net"], M[arm]["exact"] - M[system]["exact"]
                )
                self.assertEqual(
                    p["pairs"]["net"],
                    M[arm]["requests"]["multiple_exact"]
                    - M[system]["requests"]["multiple_exact"],
                )
                for t in p.values():
                    self.assertEqual(t["draws"], 20000)
                    self.assertEqual(t["net"], t["gained"] - t["lost"])
            self.assertGreater(
                D["paired"][arm]["v443"]["decisions"]["interval_pp"][0], 0
            )
            self.assertEqual(
                sum(D["archive"][arm]["slices"]), D["archive"][arm]["exact"]
            )
        for k, change in D["changes"].items():
            self.assertEqual(
                sum(
                    change[v]["net"]
                    for v in ("answerable", "needs_clarification", "none_of_the_above")
                ),
                M["full"]["exact"] - M[k]["exact"],
            )
            self.assertEqual(
                sum(change["n" + str(i)]["net"] for i in range(1, 5)),
                change["answerable"]["net"],
            )
            for q, s in change.items():
                self.assertEqual(s["net"], s["gained"] - s["lost"])
                if q.startswith("lang-"):
                    code = q[5:]
                    self.assertEqual(
                        s["net"],
                        M["full"]["language"][code]["correct"]
                        - M[k]["language"][code]["correct"],
                    )
                    self.assertGreaterEqual(s["n"], 50)
        a = D["rank"]["covered"]
        self.assertEqual(
            a["correct"] + D["rank"]["others"]["correct"], M["full"]["exact"]
        )
        self.assertEqual(
            sum(
                a[f]
                for f in (
                    "positive_correct",
                    "unnecessary_abstention",
                    "wrong_count",
                    "wrong_members",
                )
            ),
            2507,
        )
        self.assertEqual(a["if_size_known"] + a["wrong_members"], a["positives"])

    def test_figures(self):
        self.assertEqual(render(D), (ROOT / "r448.svg").read_text(encoding="utf8"))
        for tr in (False, True):
            svg = ElementTree.fromstring(render(D, tr))
            payload = "".join(svg.itertext())
            for text in ("Jev 1.14", "d1.3 Ultra", "749", "740", "491", "922"):
                self.assertIn(text, payload)
            self.assertIn("%67,27" if tr else "67.27%", payload)
