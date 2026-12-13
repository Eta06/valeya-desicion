"""Contract and offline CPU checks for named-menu calibration."""

import os
import unittest

import torch
from valeya.direct import (
    DirectModel,
    V327_TEMPERATURE,
    V327_READER,
    V327_WEIGHTS,
    WEIGHTS,
    decode,
    inputs,
    mentions_settings,
)


def sample():
    return dict(
        input=dict(text="Vadi ve Mavi depoya döndü. Pınar sahada kaldı."),
        questions=[
            dict(
                id="q",
                question="Depoya hangi ekipler döndü?",
                config=dict(
                    selection_mode="multiple",
                    max_selections=1,
                    none_of_the_above=True,
                    ask_clarification=True,
                ),
                options=[dict(id=i, label=i) for i in ("Vadi", "Mavi", "Pınar")],
            )
        ],
    )


class ConfidenceTest(unittest.TestCase):
    def test_prior_versions_are_unchanged(self):
        for tag in ("v312", "v316", "v321"):
            self.assertEqual(
                mentions_settings(dict(version=tag, mentions_temperature=100)),
                (WEIGHTS, 1.0),
            )

    def test_frozen_settings(self):
        valid = dict(
            version="v327",
            mentions_checkpoint=V327_READER,
            mentions_temperature=V327_TEMPERATURE,
        )
        self.assertEqual(mentions_settings(valid), (V327_WEIGHTS, V327_TEMPERATURE))
        for change in [
            dict(mentions_checkpoint="other"),
            dict(mentions_temperature=0),
            dict(mentions_temperature=True),
            dict(mentions_temperature=float("nan")),
        ]:
            with self.assertRaises(ValueError):
                mentions_settings(valid | change)

    def test_cap_and_abstain(self):
        (row,) = inputs(sample())
        for code, status in [
            (0, "none_of_the_above"),
            (256, "needs_clarification"),
            (5, "constraint_conflict"),
            (2, "selected"),
        ]:
            logits = torch.zeros(257)
            logits[code] = 5
            logits[55] = 100
            a, b = (decode(row, logits / t) for t in (1.0, 2.2))
            self.assertEqual(b["status"], status)
            self.assertLess(b["probability"], a["probability"])
            for k in ("status", "selected_ids", "supported_ids_before_cap"):
                self.assertEqual(a.get(k), b.get(k))

    @unittest.skipUnless(
        os.getenv("VALEYA_V327_BUNDLE") and os.getenv("VALEYA_BASE_DIR"),
        "offline bundle required",
    )
    def test_real_cpu(self):
        model = DirectModel(
            os.environ["VALEYA_V327_BUNDLE"],
            base_dir=os.environ["VALEYA_BASE_DIR"],
            device="cpu",
        )
        self.assertEqual(model.version, "v327")
        request = sample()
        result = model.predict(request)["answers"]["q"]
        self.assertEqual(result["reader"], "mentions")
        (row,) = inputs(request)
        with torch.inference_mode():
            z = model.packed([row], True)[0]
        expected = decode(row, z / V327_TEMPERATURE)
        self.assertEqual(result, dict(expected, reader="mentions"))
        request["questions"][0]["options"].reverse()
        self.assertEqual(
            result, model.predict(request, clarification_fallback=True)["answers"]["q"]
        )


if __name__ == "__main__":
    unittest.main()
