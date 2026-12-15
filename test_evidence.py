"""Small invariants for the observation layer. No model downloads."""

import json
import unittest
from pathlib import Path

import evidence
import torch
from check_status import alone
from decide import observations
from reader import decode, normalize

HOME = Path(__file__).parent


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = observations(HOME / "bundle.json")
        cls.rows = json.loads((HOME / "examples.json").read_bytes())
        torch.set_num_threads(1)

    def by_label(self, t):
        q = normalize(t)
        x = evidence.extract(q, self.table)
        return dict(zip([v["label"] for v in q["choices"]], x, strict=True))

    def test_old_section_and_order(self):
        first = self.rows[0]
        truth = {"Kuzey": 1, "Batı": 1, "Güney": 0}
        self.assertEqual(self.by_label(first), truth)
        self.assertEqual(
            self.by_label(
                dict(
                    first,
                    options=first["options"][::-1],
                    text="\n\n".join(first["text"].split("\n\n")[::-1]),
                )
            ),
            truth,
        )

    def test_uncertain_and_unsupported(self):
        self.assertEqual(
            self.by_label(self.rows[1]), {"Lale": 2, "Atlas": 0, "Koru": 0}
        )
        self.assertEqual(self.by_label(self.rows[2]), {"Maple": 0, "Acorn": 0})
        self.assertEqual(
            self.by_label(self.rows[3]), {"Linden": 0, "Park": 0, "Markt": 1}
        )

    def test_conservative(self):
        q = dict(
            text="Nova: Open. Nova: Closed. Eta: Closed.",
            question="Open?",
            options=["Nova", "Eta"],
        )
        self.assertEqual(self.by_label(q), {"Nova": -1, "Eta": 0})
        self.assertEqual(
            self.by_label(dict(q, text="Nova and Eta are open.")),
            {"Nova": -1, "Eta": -1},
        )
        self.assertEqual(
            self.by_label(
                dict(q, text="Nova: Unknown", question="Which status is unknown?")
            ),
            {"Nova": -1, "Eta": -1},
        )

    def test_no_cue_equal(self):
        for n in (2, 3, 8):
            v = torch.arange(257).mul(0.004)
            plain = v.softmax(0)
            hook = evidence.apply(v, [-1] * n, self.table)
            torch.testing.assert_close(plain, hook.exp())

    def test_output_flags(self):
        example = self.rows[0]
        row = normalize(dict(example, max_selections=1))
        t = evidence.extract(row, self.table)
        answer = decode(row, alone(t, self.table))
        self.assertEqual(answer["status"], "constraint_conflict")
        self.assertEqual(set(answer["supported_ids_before_cap"]), {"W", "N"})
        row = normalize(dict(self.rows[1], ask_clarification=False))
        self.assertEqual(
            decode(row, alone(evidence.extract(row, self.table), self.table))[
                "clarify_probability"
            ],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
