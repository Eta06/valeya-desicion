import unittest

from valeya.model import resolve, validated


class DecisionContract(unittest.TestCase):
    def test_cap_preserves_pre_cap_set(self):
        result = resolve({"max_selections": 1}, ["a", "b"], False)
        self.assertEqual(result, {"status": "constraint_conflict", "selected_ids": [],
                                  "supported_ids_before_cap": ["a", "b"]})

    def test_pending_and_omission_are_distinct(self):
        modes = {"ask_clarification": True, "none_of_the_above": True}
        self.assertEqual(resolve(modes, [], True)["status"], "needs_clarification")
        self.assertEqual(resolve(modes, [], False)["status"], "none_of_the_above")
        self.assertEqual(resolve({"none_of_the_above": True}, [], True)["status"], "undetermined")

    def test_media_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "text inputs"):
            validated({"input": {"text": "example", "images": ["screenshot.png"]}})


if __name__ == "__main__":
    unittest.main()
