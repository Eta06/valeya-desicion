import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from valeya.direct import DirectModel, inputs
from valeya.clarification import eligible, outcome, evidence

ROOT = Path(__file__).resolve().parents[1]


class ClarificationTest(unittest.TestCase):
    def setUp(self):
        self.item = json.loads(
            (ROOT / "examples/clarification-fallback.json").read_bytes()
        )
        self.row = inputs(self.item)[0]

    def test_requires_both_permissions(self):
        self.assertTrue(eligible(self.row))
        cfg = self.row["config"]
        for update in [
            dict(ask_clarification=False),
            dict(none_of_the_above=False),
            dict(selection_mode="multiple"),
        ]:
            x = self.row | dict(config=cfg | update)
            self.assertFalse(eligible(x))
            with self.assertRaises(ValueError):
                outcome(x, torch.zeros(10))

    def test_outcomes_rank_before_options(self):
        def decide(p):
            return outcome(self.row, torch.tensor(p).log())

        # Total probability of selecting an option is 0.55.
        answer = decide([0.30, 0.15, 0.25, 0.17, 0.13])
        self.assertEqual(answer["selected_ids"], [self.row["choices"][0]["id"]])
        self.assertEqual(
            decide([0.55, 0.15, 0.10, 0.10, 0.10])["status"], "none_of_the_above"
        )
        self.assertEqual(
            decide([0.15, 0.55, 0.10, 0.10, 0.10])["status"], "needs_clarification"
        )
        with self.assertRaises(ValueError):
            outcome(self.row, torch.full((10,), float("nan")))

    def test_without_occurrences(self):
        p, x = evidence(
            self.row,
            "abcd",
            [(0, 0), (0, 4)],
            torch.tensor([[-1e4, 0.0], [-1e4, 0.0]]),
            -2.25,
        )
        self.assertIsNone(p)
        self.assertEqual(len(x), 3)
        self.assertTrue(all(len(v) == 12 and not v[0] and not v[9] for v in x))

    def test_requires_new_bundle(self):
        m = object.__new__(DirectModel)
        m.version = "v316"
        with self.assertRaisesRegex(ValueError, "v321"):
            m.predict(self.item, clarification_fallback=True)

    @unittest.skipUnless(
        os.environ.get("VALEYA_V321_BUNDLE") and os.environ.get("VALEYA_BASE_DIR"),
        "Optional CPU run",
    )
    def test_cpu_two_menus_and_tamper(self):
        source = Path(os.environ["VALEYA_V321_BUNDLE"])
        m = DirectModel(source, base_dir=os.environ["VALEYA_BASE_DIR"], device="cpu")
        for _ in range(2):
            out = m.predict(self.item, clarification_fallback=True)
            self.assertEqual(out["version"], "v321")
            self.assertEqual(out["answers"]["winter"]["selected_ids"], ["b"])
            alt = out["answers"]["alternative"]
            self.assertEqual(alt["reader"], "clarification_fallback")
            self.assertEqual(alt["status"], "none_of_the_above")
            self.item["questions"].reverse()
            for q in self.item["questions"]:
                q["options"].reverse()
        for q in self.item["questions"]:
            q["config"]["ask_clarification"] = False
        self.assertEqual(
            m.predict(self.item, clarification_fallback=True)["answers"],
            m.predict(self.item, single_evidence=True)["answers"],
        )
        with TemporaryDirectory() as temp:
            tmp = Path(temp)
            for path in source.iterdir():
                if path.name == "clarification.safetensors":
                    (tmp / path.name).write_bytes(b"invalid")
                else:
                    (tmp / path.name).symlink_to(path.resolve())
            with self.assertRaisesRegex(ValueError, "clarification weights"):
                DirectModel(tmp, device="cpu")
