"""Offline set invariants and optional CPU tests of the verified release."""

from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from valeya.direct import inputs
from valeya.dynamic import DynamicModel, marked, verified
from valeya.set_scores import SetScores

ROOT = Path(__file__).resolve().parents[1]


def example(name="named-menu"):
    return json.loads((ROOT / "examples" / (name + ".json")).read_bytes())


def signature(result):
    return {
        k: (v["status"], v["selected_ids"], v.get("supported_ids_before_cap"))
        for k, v in result["answers"].items()
    }


class Sets(unittest.TestCase):
    def test_mark_overlaps_and_missing(self):
        raw = ([0, 5, 7, 8, 9, 2], [[(2, 3), (3, 3)], [], [(2, 3)]], (2, 4))
        self.assertEqual(
            marked(raw),
            ([0, 5, 94, 7, 94, 8, 167, 9, 2], [[(3, 5), (5, 5)], [], [(3, 5)]], (2, 7)),
        )

    def test_marker_limit_preserves_whole_input(self):
        raw = ([5] * 511, [[(3, 8)], []], (2, 507))
        self.assertIs(marked(raw), raw)

    def test_unknown_profile_rejected_before_loading(self):
        with self.assertRaisesRegex(ValueError, "profile"):
            DynamicModel("no-file", profile="auto")

    def test_untrusted_manifest(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified(root)

    def test_all_menu_sizes_and_permissions(self):
        gen = torch.Generator().manual_seed(1024)
        rows = []
        for w, n, a in product(range(2, 9), (False, True), (False, True)):
            rows.append(
                dict(
                    choices=list(range(w)),
                    config=dict(none_of_the_above=n, ask_clarification=a),
                )
            )
        raw = [torch.randn(len(rows), 257, generator=gen) * 7 for _ in range(3)]
        for n in (2, 3):
            coeff = [1 / n] * n
            cfg = dict(parameters=[coeff + [0.0, 0.0], coeff + [0.0, 0.0], coeff])
            if n == 3:
                cfg["reliability"] = [0.02] * 11
            lp = SetScores(cfg)(raw[:n], rows)
            self.assertTrue(torch.isfinite(lp).all())
            torch.testing.assert_close(
                lp.exp().sum(1), torch.ones(len(rows)), rtol=1e-5, atol=1e-6
            )
            for r, z in zip(rows, lp, strict=True):
                self.assertEqual(z[0].item() > -1000, r["config"]["none_of_the_above"])
                self.assertEqual(
                    z[256].item() > -1000, r["config"]["ask_clarification"]
                )
                self.assertTrue((z[1 << len(r["choices"]) : 256] == -1e4).all())

    def test_single_reader_identity(self):
        # A coefficient of one at all three stages recovers that reader's
        # joint distribution exactly, even with disabled outcomes.
        rows = [inputs(example())[0]]
        cfg = dict(parameters=[[1, 0, 0, 0], [1, 0, 0, 0], [1, 0]])
        score = SetScores(cfg)
        gen = torch.Generator().manual_seed(21)
        raw = [torch.randn(1, 257, generator=gen) for _ in range(2)]
        for n, a in product((False, True), repeat=2):
            rows[0]["config"].update(none_of_the_above=n, ask_clarification=a)
            ix = list(range(1, 16)) + ([0] if n else []) + ([256] if a else [])
            torch.testing.assert_close(
                score(raw, rows)[0, ix], raw[0][0, ix].log_softmax(0)
            )


@unittest.skipUnless(
    os.getenv("VALEYA_V400_BUNDLE") and os.getenv("VALEYA_BASE_DIR"),
    "provide a verified bundle and its pinned base",
)
class Integration(unittest.TestCase):
    def test_profiles(self):
        for profile in ["pro", "flash"]:
            model = DynamicModel(
                os.environ["VALEYA_V400_BUNDLE"],
                base_dir=os.environ["VALEYA_BASE_DIR"],
                device="cpu",
                profile=profile,
            )
            item = example()
            before = deepcopy(item)
            single = model.predict(item)
            self.assertEqual((single["version"], single["profile"]), ("v400", profile))
            a = single["answers"]["returned"]
            self.assertEqual(a["status"], "constraint_conflict")
            self.assertGreater(len(a["supported_ids_before_cap"]), 2)
            self.assertEqual(a["selected_ids"], [])
            other = deepcopy(item)
            other["questions"][0]["options"].reverse()
            self.assertEqual(model.predict(other), single)
            free = deepcopy(other["questions"][0])
            free["id"] = "all"
            del free["config"]["max_selections"]
            free["config"].update(none_of_the_above=False, ask_clarification=False)
            other["questions"].append(free)
            combined = model.predict(other)
            self.assertEqual(combined["answers"]["all"]["status"], "selected")
            for fld in ("none_probability", "clarify_probability"):
                self.assertEqual(combined["answers"]["all"][fld], 0.0)
            docs = [other, example("span-pairs"), example("emotion-menu"), item] * 3
            expected = [signature(model.predict(x)) for x in docs]
            self.assertEqual(
                [signature(v) for v in model.predict_many(docs, batch_size=12)],
                expected,
            )
            self.assertEqual(item, before)
            long = deepcopy(item)
            long["input"]["text"] += " tail" * 700
            self.assertIsNone(model.core.prepare_sets(inputs(long)[0]))
            self.assertIn("returned", model.predict(long)["answers"])
            del model
