"""Contract tests. The optional offline check exercises the released model."""

import json
import os
from pathlib import Path
import unittest
import torch
from valeya.direct import DirectModel, decode, distribution, inputs, parse, route, spans

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/span-pairs.json"


class DirectTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(EXAMPLE.read_bytes())
        self.row = inputs(self.case)[0]

    def test_single_does_not_take_qa_or_multiple_choices(self):
        self.row["config"].update(
            selection_mode="single", none_of_the_above=False, ask_clarification=False
        )
        self.assertIsNone(parse(self.row))
        self.assertFalse(route(self.row))
        logits = torch.zeros(257)
        logits[3] = logits[0] = logits[-1] = 200
        logits[2] = 1
        answer = decode(self.row, logits)
        self.assertEqual(answer["selected_ids"], [self.row["choices"][1]["id"]])
        self.assertEqual(
            answer["none_probability"] + answer["clarify_probability"], 0.0
        )

    def test_masks_and_cap(self):
        self.row["config"]["max_selections"] = 1
        output = decode(self.row, distribution([0, -10, 0, -10], -2.25))
        self.assertEqual(output["status"], "constraint_conflict")
        self.assertEqual(len(output["supported_ids_before_cap"]), 2)
        self.assertEqual(
            decode(self.row, distribution([-30] * 4, -2.25))["status"],
            "none_of_the_above",
        )

    def test_distinct_clarification(self):
        self.row["config"]["ask_clarification"] = True
        z = torch.zeros(257)
        z[-1] = 4
        self.assertEqual(decode(self.row, z)["status"], "needs_clarification")

    def test_only_explicit_pairs(self):
        self.assertEqual(len(parse(self.row)), 4)
        self.row["choices"][0]["label"] = "Lisbon → Porto"
        self.assertIsNone(parse(self.row))
        self.row["choices"][0]["label"] = "Porto"
        self.row["choices"][1]["label"] = "Lisbon"
        self.assertTrue(route(self.row))

    def test_clipped_text_cannot_support_invisible_answers(self):
        self.assertEqual(
            list(spans("lima lima", [(0, 0), (0, 2), (2, 4), (5, 6)], "lima")), [(1, 2)]
        )

    def test_duplicate_ids_rejected(self):
        q = self.case["questions"][0]
        q["options"][1]["id"] = q["options"][0]["id"]
        with self.assertRaises(ValueError):
            inputs(self.case)

    @unittest.skipUnless(
        os.environ.get("VALEYA_DIRECT_BUNDLE") and os.environ.get("VALEYA_BASE_DIR"),
        "Optional offline inference",
    )
    def test_real_cpu(self):
        model = DirectModel(
            os.environ["VALEYA_DIRECT_BUNDLE"],
            base_dir=os.environ["VALEYA_BASE_DIR"],
            device="cpu",
        )
        for _ in range(2):
            out = model.predict(self.case)["answers"]["locations"]
            self.assertEqual(
                set(out["selected_ids"]), {"summer_porto", "winter_lisbon"}
            )
            self.assertEqual(out["reader"], "span")
            self.case["questions"][0]["options"].reverse()


if __name__ == "__main__":
    unittest.main()
