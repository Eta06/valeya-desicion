"""Tests for optional answer matching and the pinned v316 model."""

import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from valeya.contrast import margins
from valeya.direct import DirectModel, inputs, parse

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/span-pairs.json"


class Lookup:
    def __init__(self, visible=True):
        self.visible = visible
        self.calls = []

    def score(self, keys):
        self.calls.append(keys)
        return [
            -40
            if a not in t or (not self.visible and a == "lisbon")
            else (0 if (("winter" in q) == (a == "lisbon")) else -3)
            for t, q, a in keys
        ]


class PairTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(EXAMPLE.read_bytes())
        self.row = inputs(self.case)[0]
        self.pairs = parse(self.row)
        self.text = self.row["text"].lower()

    def test_cross_pairs_and_order(self):
        net = Lookup()
        subset = self.pairs[::3]
        a = margins(net, self.text, subset)
        self.assertEqual(len(net.calls[0]), 4)
        self.assertEqual(a, margins(net, self.text, subset[::-1])[::-1])
        self.assertEqual([a[0], a[1]], margins(net, self.text, self.pairs)[::3])

    def test_one_available_answer_falls_back(self):
        self.assertIsNone(margins(Lookup(), "porto", self.pairs))
        self.assertIsNone(margins(Lookup(False), self.text, self.pairs))
        self.assertIsNone(margins(Lookup(), self.text, self.pairs[:2]))

    @unittest.skipUnless(
        os.getenv("VALEYA_V316_BUNDLE") and os.getenv("VALEYA_BASE_DIR"),
        "Optional offline inference",
    )
    def test_bundle_switches(self):
        bundle = Path(os.environ["VALEYA_V316_BUNDLE"])
        base = os.environ["VALEYA_BASE_DIR"]
        m = DirectModel(bundle, base_dir=base, device="cpu")
        a = m.predict(self.case)
        self.assertEqual(a["version"], "v316")
        self.assertEqual(a["answers"]["locations"]["reader"], "pair_contrast")
        self.assertEqual(
            set(a["answers"]["locations"]["selected_ids"]),
            {"summer_porto", "winter_lisbon"},
        )
        self.assertEqual(
            m.predict(self.case, pair_contrast=False)["answers"]["locations"]["reader"],
            "span",
        )
        rev = copy.deepcopy(self.case)
        rev["questions"][0]["options"].reverse()
        self.assertEqual(a, m.predict(rev))
        rev["questions"][0]["config"]["max_selections"] = 1
        self.assertEqual(
            m.predict(rev)["answers"]["locations"]["status"], "constraint_conflict"
        )
        with TemporaryDirectory() as t:
            d = Path(t)
            for f in ("manifest.json", "valeya.safetensors"):
                (d / f).symlink_to((bundle / f).resolve())
            (d / "pair.safetensors").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "calibration"):
                DirectModel(d, base_dir=base, device="cpu")


if __name__ == "__main__":
    unittest.main()
