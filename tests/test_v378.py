"""Offline v378 invariants, plus optional integration with a verified bundle."""

from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import json
import os
import unittest
from unittest.mock import Mock, patch

import torch
from valeya.extended import EnhancedModel, verified
from valeya.extended_readers import (
    Documents,
    Emotions,
    Energy,
    LABELS,
    interpret,
    scope,
)
from valeya.direct import inputs, decode
from valeya.contrast import CALIBRATION

ROOT = Path(__file__).resolve().parents[1]


def read(k):
    return json.loads((ROOT / "examples" / (k + ".json")).read_bytes())


class Readers(unittest.TestCase):
    def test_exact_scope(self):
        row = inputs(read("emotion-menu"))[0]
        self.assertEqual(scope(row)[0], "en")
        for k, v in {"selection_mode": "single", "none_of_the_above": False}.items():
            self.assertIsNone(scope(dict(row, config=dict(row["config"], **{k: v}))))
        self.assertIsNone(scope(dict(row, question="Choose the correct file.")))
        row["choices"][0]["description"] = "some other category"
        self.assertIsNone(scope(row))

    def test_translated_subsets_and_repeated_labels(self):
        for lang, words in LABELS.items():
            self.assertEqual(
                interpret([dict(label=words[i]) for i in (4, 1, 10)]),
                (lang, [4, 1, 10]),
            )
        for a, b in (("joy", "alegría"), ("JOY", "joy"), ("anger", "other")):
            self.assertIsNone(interpret([dict(label=a), dict(label=b)]))

    def test_implicit_labels_are_marginalized_before_thresholding(self):
        m = object.__new__(Emotions)
        m.bits = Energy().bits.T.long()
        m.cfg = {"scale": 1.0, "bias": 0.0}
        # Two distinct full label sets both reduce to joy among the offered options.
        vector = torch.zeros(2048)
        vector[(1 << 4) | (1 << 7)] = 0.42
        vector[1 << 4] = 0.18
        vector[1] = 0.4
        p = m.project(vector, [0, 4])
        self.assertTrue(torch.allclose(p[:4], torch.tensor([0.0, 0.4, 0.6, 0.0])))
        self.assertEqual(float(p[4:].sum()), 0.0)
        self.assertTrue(
            torch.equal(p, m.project(vector, [4, 0])[[0, 2, 1, *range(3, 257)]])
        )

    def test_cap_conflict_returns_every_supported_id(self):
        item = inputs(read("emotion-menu"))[0]
        item["config"]["max_selections"] = 1
        z = torch.full((257,), -30.0)
        z[15] = 10
        d = decode(item, z)
        self.assertEqual(d["status"], "constraint_conflict")
        self.assertEqual(
            set(d["supported_ids_before_cap"]), {"joy", "anger", "fear", "sadness"}
        )

    def test_document_preserves_shared_answers_when_both_readers_agree(self):
        doc = object.__new__(Documents)
        primary = Mock()
        # Both questions have the same strongly supported answer.
        doc.score = Mock()
        doc.assignment = ([0] * 19, -9)
        p = [("Where now?", "York"), ("Where then?", "York"), ("Where now?", "Bath")]
        # The sorted cross-product uses Bath then York.
        primary.score.return_value = [-12.0, 0.0, -12.0, 0.0]
        doc.score.return_value = [-10.0, 0.0, -10.0, 0.0]
        z = doc.grade(primary, "Bath and York", p, CALIBRATION, ([0] * 19, -11))
        self.assertEqual([v > 0 for v in z], [True, True, False])
        self.assertEqual(doc.score.call_count, 1)
        doc.score.return_value = [-40.0, 0.0, -40.0, 0.0]
        self.assertEqual(
            z, doc.grade(primary, "Bath and York", p, CALIBRATION, ([0] * 19, -11))
        )

    def test_document_skips_confident_distinct_matches(self):
        doc = object.__new__(Documents)
        doc.score = Mock(side_effect=AssertionError("unnecessary verification"))
        primary = Mock()
        primary.score.return_value = [0.0, -12.0, -12.0, 0.0]
        p = [("Where now?", "Bath"), ("Where then?", "York")]
        self.assertEqual(
            doc.grade(primary, "Bath and York", p, CALIBRATION, ([0] * 19, 8)),
            [8.0, 8.0],
        )

    def test_reject_altered_manifest_before_decoding_it(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            (p / "manifest.json").write_bytes(b"arbitrary data")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified(p)

    def test_reject_altered_member_before_loading_tokenizers(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            manifest = {"files": {"bad": {"bytes": 1, "sha256": "0" * 64}}}
            (p / "manifest.json").write_text(json.dumps(manifest))
            (p / "bad").write_text("x")
            from valeya.model import digest

            with patch("valeya.extended.MANIFEST_SHA256", digest(p / "manifest.json")):
                with self.assertRaisesRegex(ValueError, "bad"):
                    verified(p)


@unittest.skipUnless(
    os.getenv("VALEYA_V378_BUNDLE") and os.getenv("VALEYA_BASE_DIR"),
    "offline v378 bundle",
)
class Local(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = EnhancedModel(
            os.environ["VALEYA_V378_BUNDLE"],
            base_dir=os.environ["VALEYA_BASE_DIR"],
            device="cpu",
        )

    def test_mixed_questions_same_text_and_overlapping_ids(self):
        req = read("emotion-menu")
        other = deepcopy(req["questions"][0])
        other.update(id="general", question="Which of these words appears literally?")
        req["questions"].append(other)
        result = self.model.predict(req)
        self.assertEqual(result["version"], "v378")
        self.assertEqual(result["answers"]["mood"]["reader"], "affect")
        self.assertNotEqual(result["answers"]["general"]["reader"], "affect")
        for q in req["questions"]:
            single = self.model.predict(dict(req, questions=[q]))
            self.assertEqual(single["answers"][q["id"]], result["answers"][q["id"]])
        batch = self.model.predict_many([req, read("span-pairs"), req], batch_size=2)
        self.assertEqual(batch[0], result)
        self.assertEqual(batch[2], result)

    def test_pair_toggle(self):
        req = read("span-pairs")
        self.assertEqual(
            self.model.predict(req)["answers"]["locations"]["reader"], "pair_contrast"
        )
        self.assertEqual(
            self.model.predict(req, pair_contrast=False)["answers"]["locations"][
                "reader"
            ],
            "span",
        )
        with self.assertRaises(ValueError):
            self.model.predict_many([req], batch_size=0)

    def test_reversal_and_no_generation(self):
        req = read("emotion-menu")
        result = self.model.predict(req)
        q = req["questions"][0]
        q["options"].reverse()
        self.assertEqual(result, self.model.predict(req))
        q["config"]["additional_option_creator"] = True
        with self.assertRaises(ValueError):
            self.model.predict(req)


if __name__ == "__main__":
    unittest.main()
