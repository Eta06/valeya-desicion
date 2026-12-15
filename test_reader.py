"""The menu contract can be checked without a network connection or weights."""

import unittest

import torch
from reader import decode, normalize


class Contract(unittest.TestCase):
    def setUp(self):
        self.menu = dict(
            text="Başvuru durumu", question="Etkin?", options=["Z", "A", "V"]
        )

    def answer(self, pick, **cfg):
        q = normalize(dict(self.menu, **cfg))
        scores = torch.full((257,), -500.0)
        scores[pick] = 1.0
        return decode(q, scores)

    def test_labels_and_indices(self):
        a = self.answer(5)
        self.assertEqual(a["selected_ids"], ["1", "0"])
        self.assertEqual(a["selected_labels"], ["A", "Z"])
        self.assertEqual([v["support"] for v in a["options"]], [1.0, 0.0, 1.0])
        self.assertLessEqual(a["probability"], 1.0)

    def test_clarify_and_reject(self):
        self.assertEqual(self.answer(0)["status"], "none_of_the_above")
        self.assertEqual(self.answer(256)["status"], "needs_clarification")
        self.assertEqual(
            self.answer(0, none_of_the_above=False)["none_probability"], 0.0
        )
        self.assertEqual(
            self.answer(256, ask_clarification=False)["clarify_probability"], 0.0
        )

    def test_cap_preserves_conflict(self):
        a = self.answer(7, max_selections=2)
        self.assertEqual(a["status"], "constraint_conflict")
        self.assertEqual(a["selected_ids"], [])
        self.assertEqual(a["supported_ids_before_cap"], ["1", "2", "0"])

    def test_single(self):
        row = normalize(dict(self.menu, selection_mode="single"))
        scores = torch.full((257,), -5.0)
        scores[5] = 100
        scores[1] = 10
        self.assertEqual(decode(row, scores)["selected_labels"], ["A"])

    def test_invalid(self):
        for r in [
            {"max_selections": 0},
            {"options": ["A", "a"]},
            {"options": ["x"]},
            {"options": ["1"] * 9},
            {"options": [{"id": "a", "label": "b"}, {"id": "a", "label": "c"}]},
            {"selection_mode": "a"},
            {"ask_clarification": "true"},
            {"text": " "},
            {"debug": True},
        ]:
            with self.subTest(bad=r), self.assertRaises(ValueError):
                normalize(dict(self.menu, **r))
        with self.assertRaises(ValueError):
            decode(normalize(self.menu), torch.full((257,), float("nan")))


if __name__ == "__main__":
    unittest.main()
