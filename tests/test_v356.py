"""Invariants for the assignment model, with a separate offline bundle check."""

import json
from itertools import product
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from valeya.contrast import _shared, _assign, margins
from valeya.direct import (
    DirectModel,
    assignment_settings,
    mentions_settings,
    V339_TEMPERATURE,
    WEIGHTS,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "benchmarks/v356-model-manifest.json").read_text())


class Table:
    def __init__(self, values):
        self.calls = []
        self.values = values

    def score(self, keys):
        self.calls.append(keys)
        return [self.values[(q, a)] for text, q, a in keys]


class AssignmentTests(unittest.TestCase):
    def test_all_three_question_boolean_patterns(self):
        grid = list(product("pqr", "ab"))
        for flags in product((-1.0, 1.0), repeat=len(grid)):
            answer = any(
                sum(v > 0 for (_, b), v in zip(grid, flags) if b == a) > 1 for a in "ab"
            )
            self.assertEqual(_shared(grid, flags), answer)
            self.assertEqual(_shared(grid[::-1], flags[::-1]), answer)
        self.assertFalse(_shared([grid[0], grid[0]], [1.0, 1.0]))
        self.assertTrue(_shared([("p", "a"), ("q", "a")], [-1e-6, 1.0]))

    def test_prior_is_retained_for_a_shared_unoffered_answer(self):
        table = {pair: -2.0 for pair in product("pq", "ab")}
        learned = ([0.0] * 19, -50.0)
        # Both questions support both spans under this illustrative prior.
        prior = ([0.0] * 6, 1.0, 0.5)
        pairs = [("p", "a"), ("q", "b")]
        self.assertEqual(_assign(pairs, table, prior, learned), [1.0, 1.0])
        self.assertEqual(
            _assign(pairs, table, ([0.0] * 6, -1.0, 0.5), learned), [-50.0, -50.0]
        )

    def test_visibility_and_order(self):
        table = {
            ("p", "a"): 0.0,
            ("p", "b"): -10.0,
            ("q", "a"): -9.0,
            ("q", "b"): 0.0,
            ("p", "c"): -40.0,
            ("q", "c"): -40.0,
        }
        reader = Table(table)
        learned = ([0.0] * 7 + [1.0] + [0.0] * 11, 0.0)
        pairs = list(table)
        a = margins(reader, "ab", pairs, assignment=learned)
        self.assertEqual(len(reader.calls), 1)
        self.assertEqual(len(reader.calls[0]), 6)
        self.assertEqual(
            a, margins(reader, "ab", pairs[::-1], assignment=learned)[::-1]
        )
        self.assertEqual([v > 0 for v in a], [True, False, False, True, False, False])
        self.assertEqual(a[-2:], [-20.0, -20.0])
        self.assertIsNone(margins(reader, "a", pairs, assignment=learned))
        self.assertIsNone(margins(reader, "ab", pairs[:2], assignment=learned))
        self.assertEqual(len(reader.calls), 2)

    def test_pin(self):
        self.assertEqual(mentions_settings(SPEC), (WEIGHTS, V339_TEMPERATURE))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertIsNone(assignment_settings(folder, {"version": "v339"}))
            with self.assertRaises(ValueError):
                assignment_settings(folder, SPEC)
            (folder / "assignment.safetensors").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                assignment_settings(folder, SPEC)
            for k in (
                "assignment_policy",
                "assignment_features",
                "assignment_sha256",
                "assignment_tensors",
            ):
                with (
                    self.subTest(k=k),
                    patch(
                        "valeya.direct.digest", return_value=SPEC["assignment_sha256"]
                    ),
                    self.assertRaises(ValueError),
                ):
                    assignment_settings(folder, {**SPEC, k: None})

    @unittest.skipUnless(
        os.getenv("VALEYA_V356_BUNDLE") and os.getenv("VALEYA_BASE_DIR"),
        "requires local archive",
    )
    def test_end_to_end(self):
        model = DirectModel(
            os.environ["VALEYA_V356_BUNDLE"],
            base_dir=os.environ["VALEYA_BASE_DIR"],
            device="cpu",
        )
        self.assertEqual(model.version, "v356")
        self.assertEqual(len(model.assignment[0]), 19)
        req = json.loads((ROOT / "examples/span-pairs.json").read_bytes())
        with patch.object(model.span, "forward", wraps=model.span.forward) as f:
            result = model.predict(req)
            self.assertEqual(f.call_count, 1)
        self.assertEqual(result["pair_policy"], "r356-assignment")
        expected = result["answers"]["locations"]
        self.assertEqual(
            set(expected["selected_ids"]), {"summer_porto", "winter_lisbon"}
        )
        req["questions"][0]["options"].reverse()
        self.assertEqual(model.predict(req), result)
        req["questions"][0]["config"]["max_selections"] = 1
        answer = model.predict(req)["answers"]["locations"]
        self.assertEqual(answer["status"], "constraint_conflict")
        self.assertEqual(
            set(answer["supported_ids_before_cap"]), set(expected["selected_ids"])
        )
        self.assertNotIn("pair_policy", model.predict(req, pair_contrast=False))
