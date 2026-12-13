"""CPU invariants for the optional profile. No repository download or MLX required."""

from copy import deepcopy
from itertools import product
import json, os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from valeya.expert import (
    ExpertModel,
    ExpertPool,
    Heads,
    eligible,
    prompts,
    shared_length,
    verified,
    verify_external,
)
from valeya.expert_head import combine, DecisionHead
from valeya.direct import decode


def row(n=4):
    return dict(
        text="Mavi, Yeşil ve Sarı hazırlanmış.",
        question="Hangi ekipler hazır?",
        choices=[dict(label=str(i), id=str(i), description="") for i in range(n)],
        config=dict(
            selection_mode="multiple",
            max_selections=n,
            none_of_the_above=True,
            ask_clarification=True,
        ),
    )


class TestExpert(unittest.TestCase):
    def test_no_implicit_load(self):
        with self.assertRaisesRegex(ValueError, "MLX"):
            ExpertModel(
                "missing", parent_bundle="missing", gemma_dir="missing", device="cpu"
            )
        with TemporaryDirectory() as d:
            p = Path(d)
            (p / "manifest.json").write_text('{"version":"v431"}')
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified(p)
            with self.assertRaisesRegex(ValueError, "Unexpected files"):
                verify_external(p, dict(expert=dict(files={})))

    def test_gates_and_missing_inputs(self):
        for multiple, no, ask in product([False, True], repeat=3):
            r = row()
            r["config"].update(
                selection_mode="multiple" if multiple else "single",
                none_of_the_above=no,
                ask_clarification=ask,
            )
            self.assertEqual(eligible(r), multiple and no and ask)
            if not eligible(r):
                prior = torch.randn(1, 257)
                fn = ExpertPool(
                    lambda x, y: prior,
                    lambda r: self.fail("unnecessary specialist"),
                    [0.0] * 22,
                )
                self.assertIs(fn([], [r]), prior)
        prior = torch.randn(1, 257)
        fn = ExpertPool(lambda x, y: prior, lambda r: None, [0.0] * 22)
        self.assertIs(fn([], [row()]), prior)

    def test_token_control(self):
        class Toy:
            def __init__(self, duplicate=False, long=False):
                self.duplicate = duplicate
                self.long = long

            def apply_chat_template(self, conversation, **kw):
                self_kw = dict(
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                    enable_thinking=False,
                )
                assert kw == self_kw
                r = json.loads(conversation[-1]["content"])
                assert set(r) == {"candidate", "question", "record"}
                return [17, 21] * (801 if self.long else 1) + [
                    0 if self.duplicate else int(r["candidate"]),
                    9,
                ]

        item = row()
        old = deepcopy(item)
        self.assertEqual(shared_length(prompts(item, Toy())), 2)
        self.assertIsNone(prompts(item, Toy(duplicate=True)))
        self.assertIsNone(prompts(item, Toy(long=True)))
        self.assertEqual(item, old)

    def test_mixed_use_no_mutation(self):
        a, b, c = row(), row(), row()
        b["config"]["ask_clarification"] = False
        seen = []

        def expert(v):
            seen.append(id(v))
            return None if v is c else torch.zeros(257)

        original = torch.randn(3, 257)
        f = ExpertPool(lambda x, y: original, expert, [0.0] * 22)
        q = f([torch.randn_like(original) for _ in range(3)], [a, b, c])
        self.assertEqual(seen, [id(a), id(c)])
        self.assertFalse(torch.equal(q[0], original[0]))
        self.assertTrue(torch.equal(q[1:], original[1:]))
        self.assertEqual(int((q[0] > -1000).sum()), 17)

    def test_all_counts_and_order(self):
        torch.manual_seed(431)
        widths = torch.arange(2, 9)
        valid = torch.arange(8)[None] < widths[:, None]
        legal = torch.arange(257)[None] < (1 << widths[:, None])
        legal[:, 256] = True
        net = DecisionHead().eval()
        h = torch.randn(len(widths), 8, 2560)
        opt = [1, 0, *range(2, 8)]
        codes = torch.arange(257)
        swap = (codes & ~3) | ((codes & 1) << 1) | ((codes & 2) >> 1)
        with torch.no_grad():
            a, b = net(h, valid), net(h[:, opt], valid)
            torch.testing.assert_close(a[:, swap], b, atol=2e-5, rtol=1.0e-5)
            torch.testing.assert_close(a.exp().sum(1), torch.ones(7))
            readers = [torch.randn(7, 257).log_softmax(1) for _ in range(3)] + [a]
            params = torch.randn(22) * 0.2
            q = combine(readers, widths, params)
            q2 = combine([u[:, swap] for u in readers[:3]] + [b], widths, params)
            self.assertTrue(torch.equal(q > -1000.0, legal))
            torch.testing.assert_close(q[:, swap], q2, atol=2.0e-5, rtol=1.0e-5)
            torch.testing.assert_close(q.exp().sum(1), torch.ones(7))

    def test_cap_applied_after_full_answer(self):
        r = row(4)
        r["config"]["max_selections"] = 2
        x = torch.full((257,), -1.0e4)
        x[13] = 0.0
        o = decode(r, x)
        self.assertEqual(o["status"], "constraint_conflict")
        self.assertEqual(o["selected_ids"], [])
        self.assertEqual(set(o["supported_ids_before_cap"]), {"0", "2", "3"})

    @unittest.skipUnless(
        os.getenv("VALEYA_V431_BUNDLE"), "optional local v431 extension"
    )
    def test_frozen_weights(self):
        root = Path(os.environ["VALEYA_V431_BUNDLE"])
        meta = verified(root)
        self.assertEqual(meta["version"], "v431")
        mlp = Heads(root)
        z = mlp.one(torch.zeros(4, 2560))
        self.assertTrue(torch.isfinite(z).all())
        self.assertEqual(int((z > -1000).sum()), 17)
        with self.assertRaises(ValueError):
            mlp.one(torch.ones(1, 2560))
        with self.assertRaises(ValueError):
            mlp.one(torch.full((2, 2560), float("nan")))
