"""Keep the public throughput and probability claims tied to the same held inputs."""

from pathlib import Path
import json, hashlib, unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "benchmarks"


def load(name):
    return json.loads((B / (name + ".json")).read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


class Replay(unittest.TestCase):
    def test_width_selected_only_on_training(self):
        source = load("r369-screen-mlx")
        replay = load("r369-replay-mlx")
        self.assertEqual(sha(B / "r369-screen-mlx.json"), replay["screen"])
        self.assertEqual(source["code"], replay["sources"])
        self.assertEqual(source["selected"], replay["width"])
        self.assertEqual(
            source["sample"], load("r362-r367")["r367"]["screen"]["sample"]
        )
        selected = max(source["trials"].values(), key=lambda x: x["rps"][1])
        self.assertEqual(selected["width"], replay["width"])
        for r in source["trials"].values():
            self.assertEqual((r["n"], r["questions"], r["passes"]), (416, 496, 3))
            self.assertLess(r["max_error"], 0.0005)

    def test_panels(self):
        ref = load("v356-speed-mlx")
        batch = load("r369-replay-mlx")
        opt = load("r362-r367")["r367"]["paired"]
        self.assertEqual(batch["api_calls"], 0)
        self.assertEqual(set(ref["panels"]), set(batch["panels"]))
        self.assertEqual(set(ref["panels"]), set(opt["stats"]))
        self.assertEqual(sum(x["questions"] for x in batch["panels"].values()), 6318)
        chart = ET.parse(B / "r369-throughput.svg").getroot()
        text = " ".join(chart.itertext())
        for k, p in batch["panels"].items():
            self.assertEqual(p["n"] * p["passes"], p["timed_requests"])
            self.assertAlmostEqual(p["speedup"], p["rps"][1] / p["rps"][0])
            self.assertIn(f"{p['speedup']:.2f}×", text)
            for m in (p, opt["stats"][k]):
                self.assertEqual(m["fixture"], ref["panels"][k]["fixture"])
                self.assertEqual(
                    m["answers"]["candidate"], ref["panels"][k]["answers"]["candidate"]
                )
                self.assertEqual((m["answers"]["gained"], m["answers"]["lost"]), (0, 0))
                self.assertLess(m["max_error"], 0.0005)
        self.assertLess(
            max(m["max_error"] for m in batch["panels"].values()), 0.00000489
        )


if __name__ == "__main__":
    unittest.main()
