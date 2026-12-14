"""Check all paired language tests directly from the public request histograms."""

from pathlib import Path
from xml.etree import ElementTree
import math, hashlib, json, unittest
from tools.render_r480 import render

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
D = json.loads((ROOT / "r480-locales.json").read_bytes())
L = D["locales"]
R = json.loads((ROOT / "r448-comparison.json").read_bytes())


def exact_probability(v):
    counts = v["cluster_net"]
    n = counts["-1"] + counts["1"]
    m = counts["-2"] + counts["2"]
    d = abs(v["net"])
    ways = sum(
        math.comb(n, i) * math.comb(m, j)
        for i in range(n + 1)
        for j in range(m + 1)
        if abs(2 * i - n + 4 * j - 2 * m) >= d
    )
    return ways / (1 << (n + m))


class Paired(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(D["version"], "research")
        self.assertEqual(D["new_hosted_calls"], 0)
        self.assertEqual(D["fixture"], R["panels"]["multiple"]["fixture"])
        for f, digest in D["inputs"].items():
            self.assertEqual(
                hashlib.sha256((ROOT / (f + ".json")).read_bytes()).hexdigest(), digest
            )
        self.assertEqual(len(L), 23)
        for k, n in [
            ("n", 4412),
            ("requests", 3490),
            ("supported", 2628),
            ("denied", 749),
        ]:
            self.assertEqual(sum(t[k] for t in L.values()), n)
        for locale, q in L.items():
            self.assertLessEqual(q["denied"], q["supported"])
            for model, n in q["exact"].items():
                self.assertEqual(
                    R["models"][model]["language"][locale], {"n": q["n"], "correct": n}
                )
        top = D["three_largest"]
        chosen = sorted(L, key=lambda k: -L[k]["n"])[:3]
        self.assertEqual(chosen, top["languages"])
        for k in ["n", "requests", "supported", "denied"]:
            self.assertEqual(top[k], sum(L[l][k] for l in chosen))
        for m, rec in top["comparisons"].items():
            for k in ["net", "lost", "won"]:
                self.assertEqual(rec[k], sum(L[l]["comparisons"][m][k] for l in chosen))

    def test_adjusted(self):
        tests = []
        for loc, data in L.items():
            for rival, r in data["comparisons"].items():
                counts = r["cluster_net"]
                self.assertEqual(sum(counts.values()), data["requests"])
                self.assertEqual(sum(int(i) * x for i, x in counts.items()), r["net"])
                self.assertEqual(data["exact"]["full"] - data["exact"][rival], r["net"])
                self.assertEqual(r["won"] - r["lost"], r["net"])
                self.assertAlmostEqual(r["difference_pp"], 100 * r["net"] / data["n"])
                p = exact_probability(r)
                self.assertAlmostEqual(p, r["p"], places=12)
                tests.append((p, loc, rival))
        self.assertEqual(len(tests), 46)
        last = 0.0
        for i, (p, loc, m) in enumerate(sorted(tests)):
            last = max(last, min(1.0, (len(tests) - i) * p))
            self.assertAlmostEqual(last, L[loc]["comparisons"][m]["holm"], places=11)

    def test_chart(self):
        self.assertEqual((ROOT / "r480.svg").read_text(), render(D))
        for tr in (True, False):
            ElementTree.fromstring(render(D, tr))
