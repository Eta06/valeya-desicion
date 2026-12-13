"""Orders and IDs are scoped to their request, including when a batch cuts a group in two."""

from pathlib import Path
import json, os, unittest
from copy import deepcopy
from types import SimpleNamespace
from valeya.direct import DirectModel
from valeya.batch import SpanBatch

HERE = Path(__file__).resolve().parents[1] / "examples"


def sample(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


class Echo:
    predict_many = DirectModel.predict_many

    def __init__(self):
        self.calls = []

    def _predict_rows(self, rows, **policy):
        self.calls.append((rows, policy))
        return dict(
            version="test",
            answers={r["qid"]: (r["text"], r["question"]) for r in rows},
            extra="fixed",
        )


class Isolation(unittest.TestCase):
    def test_pass_through_and_ids(self):
        model = Echo()
        a = sample("clarification-fallback")
        b = deepcopy(a)
        b["input"]["text"] = (
            "The locations for the first and last festivals have changed."
        )
        seq = [a, b, a]
        before = deepcopy(seq)
        out = model.predict_many(iter(seq), batch_size=4, clarification_fallback=True)
        self.assertEqual(seq, before)
        self.assertEqual(len(out), 3)
        self.assertFalse(out[0]["answers"] is out[2]["answers"])
        for original, pred in zip(seq, out, strict=True):
            self.assertEqual(pred["extra"], "fixed")
            self.assertEqual(
                pred["answers"],
                {
                    q["id"]: (original["input"]["text"], q["question"])
                    for q in original["questions"]
                },
            )
        for rows, flags in model.calls:
            self.assertLessEqual(len(rows), 4)
            self.assertEqual([r["qid"] for r in rows], list(range(len(rows))))
            self.assertTrue(flags["clarification_fallback"])

    def test_empty_and_invalid_sizes(self):
        e = Echo()
        self.assertEqual(e.predict_many([]), [])
        for value in (True, False, 0, -2, 2.5, "8"):
            with self.assertRaises(ValueError):
                e.predict_many([sample("named-menu")], batch_size=value)
        self.assertEqual(e.calls, [])

    def test_original_validation(self):
        case = sample("named-menu")
        case["questions"] *= 2
        with self.assertRaises(ValueError):
            Echo().predict_many([case])
        case = sample("span-pairs")
        case["input"]["image"] = "not a text task"
        with self.assertRaises(ValueError):
            Echo().predict_many([case])

    def test_span_evidence_grouping(self):
        from valeya.direct import inputs, parse, clean

        first = inputs(sample("span-pairs"))[0]
        second = dict(
            first,
            qid="other",
            text="The city of Porto is in Portugal. Lisbon is a different city.",
        )
        groups = []

        def score(keys):
            groups.append(keys)
            return [1.0 if t == clean(first["text"]) else 2.0 for t, q, a in keys]

        reader = SimpleNamespace(span=SimpleNamespace(score=score))
        span = SpanBatch(reader, [first, second], {}, False, True)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 8)
        for row, result in [(first, 1.0), (second, 2.0)]:
            self.assertEqual(
                span.score([(clean(row["text"]), q, a) for q, a in parse(row)]),
                [result] * 4,
            )
        SpanBatch(reader, [first, second], {first["qid"]: 1, "other": 2}, False, True)
        self.assertEqual(len(groups), 1)


@unittest.skipUnless(
    os.getenv("VALEYA_V356_BUNDLE") and os.getenv("VALEYA_BASE_DIR"),
    "requires pinned local v356 and base",
)
class Bundled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = DirectModel(
            os.environ["VALEYA_V356_BUNDLE"],
            device="cpu",
            base_dir=os.environ["VALEYA_BASE_DIR"],
        )

    def compare(self, a, b):
        if isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for name, v in a.items():
                self.compare(v, b[name])
        elif isinstance(a, float):
            self.assertAlmostEqual(a, b, delta=0.0005)
        else:
            self.assertEqual(a, b)

    def test_public_modes_and_boundaries(self):
        a = sample("named-menu")
        b = sample("span-pairs")
        c = sample("clarification-fallback")
        d = deepcopy(b)
        d["input"]["text"] = d["input"]["text"].replace("Lisbon", "Braga")
        e = deepcopy(a)
        e["questions"][0]["config"]["max_selections"] = 1
        f = sample("single-evidence")
        g = deepcopy(a)
        g["input"]["text"] = "The plan is not yet complete. We will send it tomorrow."
        reqs = [a, c, b, d, g, e, f, a, c]
        for mode in [
            {},
            {"clarification_fallback": True},
            {"single_evidence": True, "pair_contrast": False},
        ]:
            expected = [self.net.predict(r, **mode) for r in reqs]
            for n in [1, 2, 8, 32]:
                actual = self.net.predict_many(iter(reqs), batch_size=n, **mode)
                for x, y in zip(actual, expected, strict=True):
                    self.compare(x, y)


if __name__ == "__main__":
    unittest.main()
