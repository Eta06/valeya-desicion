"""Public CPU contracts for the optional v443 weights and routing."""

import json, os, unittest
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from valeya.direct import inputs, decode
from valeya.dynamic import _SetCore
from valeya.expert import Heads
from valeya.expert_v443 import (
    ExpertModel,
    MenuCore,
    AgreementPool,
    SemanticMenu,
    agreement,
    menu_heads,
    described,
    needs_menu,
    verified,
)
from valeya.mapped_embeddings import layout, Embedding

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DEFAULT = dict(temperature=1.0, status=[0.0, 0.0, 0.0])


def item(name="described-menu"):
    (r,) = inputs(json.loads((EXAMPLES / f"{name}.json").read_bytes()))
    return r


class TestExpert443(unittest.TestCase):
    def test_optional_and_pinned(self):
        with self.assertRaisesRegex(ValueError, "MLX"):
            ExpertModel(
                "missing", parent_bundle="missing", gemma_dir="missing", device="cpu"
            )
        with TemporaryDirectory() as d:
            p = Path(d) / "manifest.json"
            p.write_text('{"version":"v443"}')
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified(d)
            with self.assertRaisesRegex(ValueError, "header"):
                layout(p)
            with self.assertRaisesRegex(ValueError, "Shape"):
                Embedding(p, "embed_tokens", 256, 65)

    def test_input_view(self):
        a = item()
        a["choices"][0]["description"] = "  "
        a["choices"][1]["description"] = a["choices"][1]["label"].upper()
        old = deepcopy(a)
        b = described(a)
        self.assertEqual(a, old)
        self.assertEqual(b["choices"][:2], a["choices"][:2])
        self.assertEqual(
            [x["id"] for x in b["choices"]], [x["id"] for x in a["choices"]]
        )
        self.assertEqual(
            b["choices"][2]["label"],
            a["choices"][2]["label"] + " — " + a["choices"][2]["description"],
        )

    def test_eligibility(self):
        for multi, no, ask in product([True, False], repeat=3):
            x = item()
            x["config"].update(
                selection_mode="multiple" if multi else "single",
                none_of_the_above=no,
                ask_clarification=ask,
            )
            self.assertEqual(needs_menu(x), multi and ask and no)
        self.assertFalse(needs_menu(item("named-menu")))
        x = item()
        for i, option in enumerate(x["choices"]):
            option["label"] = f"Where is book number {i}? → North"
        self.assertFalse(needs_menu(x))
        self.assertIsNone(SemanticMenu(lambda x: self.fail("span request"), DEFAULT)(x))
        self.assertIsNone(SemanticMenu(lambda x: None, DEFAULT)(item()))
        with self.assertRaises(ValueError):
            SemanticMenu(None, dict(DEFAULT, temperature=0))
        with self.assertRaises(ValueError):
            SemanticMenu(lambda x: torch.full((257,), float("nan")), DEFAULT)(item())

    def test_mixed_batch_order_and_cap(self):
        a, b = item(), item()
        b["config"]["ask_clarification"] = False
        a["config"]["max_selections"] = 1
        z = torch.full((257,), -1e4)
        z[5] = 0
        core = MenuCore.__new__(MenuCore)
        core.semantic = SemanticMenu(lambda row: z, DEFAULT)
        base = torch.randn(2, 257)
        with patch.object(_SetCore, "packed", return_value=base) as fallback:
            q = core.packed([a], False)
            fallback.assert_not_called()
            out = decode(a, q[0])
            self.assertEqual(out["status"], "constraint_conflict")
            self.assertEqual(out["selected_ids"], [])
            self.assertEqual(
                set(out["supported_ids_before_cap"]),
                {a["choices"][i]["id"] for i in [0, 2]},
            )
            q = core.packed([b, a], False)
            self.assertTrue(torch.equal(q[0], base[0]))
            self.assertTrue(torch.equal(q[1], z))
            self.assertIs(core.packed([b, a], True), base)
            self.assertEqual(fallback.call_count, 2)

    def test_agreement(self):
        torch.manual_seed(443)
        widths = torch.arange(2, 9)
        ix = torch.arange(257)
        legal = ix[None, :] < (1 << widths[:, None])
        legal[:, 256] = True
        swap = (ix & ~3) | ((ix & 1) << 1) | ((ix & 2) >> 1)
        params = torch.randn(42) * 0.2
        rows = [
            torch.randn(7, 257).masked_fill(~legal, -1e4).log_softmax(1)
            for _ in range(4)
        ]
        rows[-1][:, 1:3] = 0.0
        a = agreement(rows, widths, params)
        b = agreement([v[:, swap] for v in rows], widths, params)
        torch.testing.assert_close(a[:, swap], b, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(a.exp().sum(1), torch.ones(7))
        self.assertTrue(torch.equal(a > -1e3, legal))
        with self.assertRaises(ValueError):
            agreement(rows, widths, params[:-1])
        ref = torch.randn(1, 257)
        self.assertIs(
            AgreementPool(lambda x, y: ref, lambda x: None, params.tolist())(
                [], [item("named-menu")]
            ),
            ref,
        )

    @unittest.skipUnless(
        os.getenv("VALEYA_V443_BUNDLE"), "optional local v443 extension"
    )
    def test_released_heads(self):
        path = Path(os.environ["VALEYA_V443_BUNDLE"])
        info = verified(path)
        self.assertEqual(info["version"], "v443")
        torch.manual_seed(443)
        h = torch.randn(3, 2560)
        named, semantic = Heads(path).one(h), menu_heads(path).one(h)
        self.assertFalse(torch.equal(named, semantic))
        z = SemanticMenu(lambda x: semantic, info["menu"])(item())
        for p in (named, semantic, z):
            self.assertEqual(int((p > -1e3).sum()), 9)
            self.assertTrue(torch.isfinite(p).all())
        torch.testing.assert_close(z.exp().sum(), torch.ones(()))
        with TemporaryDirectory() as d:
            root = Path(d)
            for file in path.iterdir():
                (root / file.name).symlink_to(file.resolve())
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified(root)
