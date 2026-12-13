"""Contract tests for protected abstentions and shared single-pass inference."""

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from valeya.direct import (
    DirectModel,
    mentions_settings,
    revisable,
    decode,
    inputs,
    WEIGHTS,
)

BASE = Path(__file__).resolve().parent.parent


def fixture():
    return json.loads((BASE / "examples/named-menu.json").read_text())


class RevisionTest(unittest.TestCase):
    def test_manifest(self):
        meta = json.loads((BASE / "benchmarks/v339-model-manifest.json").read_text())
        self.assertEqual(mentions_settings(meta), (WEIGHTS, 3.35))
        for key in (
            "mentions_checkpoint",
            "mentions_temperature",
            "revision_policy",
            "revision_sha256",
            "revision_tensors",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                mentions_settings({**meta, key: None})

    def test_abstentions_and_disabled_options(self):
        (row,) = inputs(fixture())
        for none, pending, expected in [
            (False, False, [True, True, True]),
            (True, False, [False, True, True]),
            (False, True, [True, False, True]),
            (True, True, [False, False, True]),
        ]:
            cfg = dict(
                row["config"],
                none_of_the_above=none,
                ask_clarification=pending,
                max_selections=1,
            )
            rows = [dict(row, config=cfg)] * 3
            z = torch.zeros(3, 257)
            z[:, 3] = 3
            z[0, 0] = 4
            z[1, 256] = 4
            z[:, 255] = 1000
            self.assertEqual(revisable(rows, z), expected)
            self.assertEqual(decode(rows[2], z[2])["status"], "constraint_conflict")

    def test_ties_and_shape(self):
        (row,) = inputs(fixture())
        row["config"].update(none_of_the_above=True, ask_clarification=True)
        z = torch.zeros(1, 257)
        self.assertEqual(revisable([row], z), [False])
        z[:, 0] = -1
        self.assertEqual(revisable([row], z), [True])
        with self.assertRaises(ValueError):
            revisable([row], z[:, :-1])

    @unittest.skipUnless(
        os.getenv("VALEYA_V339_BUNDLE") and os.getenv("VALEYA_BASE_DIR"),
        "needs local offline bundle",
    )
    def test_single_encoder_pass_and_skip(self):
        bundle = os.environ["VALEYA_V339_BUNDLE"]
        model = DirectModel(
            bundle, base_dir=os.environ["VALEYA_BASE_DIR"], device="cpu"
        )
        self.assertEqual(model.version, "v339")
        req = fixture()
        cfg = req["questions"][0]["config"]
        cfg.update(ask_clarification=True, none_of_the_above=True)
        with (
            patch.object(
                model.mentions, "forward", wraps=model.mentions.forward
            ) as enc,
            patch.object(
                model.revision, "forward", wraps=model.revision.forward
            ) as revise,
        ):
            result = next(iter(model.predict(req)["answers"].values()))
            self.assertEqual(result["status"], "needs_clarification")
            self.assertEqual(enc.call_count, 1)
            self.assertEqual(revise.call_count, 0)
            cfg.update(ask_clarification=False, none_of_the_above=False)
            result = next(iter(model.predict(req)["answers"].values()))
            self.assertIn(result["status"], ("selected", "constraint_conflict"))
            self.assertEqual(enc.call_count, 2)
            self.assertEqual(revise.call_count, 1)


if __name__ == "__main__":
    unittest.main()
