"""CPU tests for the v467 option layer, fallback order and frozen package."""

from copy import deepcopy
import json, os, shutil, unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import Mock
import numpy as np
import torch
from valeya.expert_v443 import agreement, AgreementPool
from valeya.expert_v467 import (
    ExpertModel,
    verified,
    parameters,
    named,
    global_terms,
    ContextPool,
)
from valeya.direct import inputs
from valeya.menu_context import prompts, visible, tree, request, logits

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def item():
    (v,) = inputs(json.loads((EXAMPLES / "named-menu.json").read_bytes()))
    return v


def scores(width):
    valid = torch.arange(257)[None, :] < (1 << width[:, None])
    valid[:, 256] = True
    return [
        torch.randn(len(width), 257).masked_fill(~valid, -1e4).log_softmax(1)
        for _ in range(4)
    ]


class MockTokenizer:
    def apply_chat_template(self, msgs, **kwargs):
        if kwargs.get("enable_thinking") or not kwargs["tokenize"]:
            raise ValueError("Template")
        return [7] + list(msgs[1]["content"].encode())


class Expert467(unittest.TestCase):
    def test_cpu_and_manifest(self):
        with self.assertRaisesRegex(ValueError, "MLX"):
            ExpertModel(".", parent_bundle=".", gemma_dir=".", device="cpu")
        with TemporaryDirectory() as d:
            (Path(d) / "manifest.json").write_text('{"version":"v467"}')
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified(d)

    def test_member_order_and_lengths(self):
        tokenizer = MockTokenizer()
        a = item()
        r = request(a)
        z, order = prompts(tokenizer, r)
        self.assertEqual(len(z), 6)
        b = deepcopy(r)
        b["options"].reverse()
        t, swapped = prompts(tokenizer, b)
        self.assertEqual(t, z)
        self.assertEqual(order, [3 - v for v in swapped])
        for key, val in [
            ("text", "x<|role>"),
            ("question", "x" * 2100),
            ("options", ["A", "A"]),
            ("options", ["B"]),
        ]:
            with self.assertRaises(ValueError):
                prompts(tokenizer, {**r, key: val})

    def test_private_suffixes(self):
        seq = [[8, 9, 1, 2, 3], [8, 9, 4, 5], [8, 9, 6]]
        tok, p, k, end = tree(seq)
        self.assertEqual(tok, [8, 9, 1, 2, 3, 4, 5, 6])
        masks = visible(np.array(p), np.array(k), 2)
        for i, j in enumerate(end):
            self.assertEqual(list(np.array(tok)[masks["full_attention"][j]]), seq[i])
            self.assertEqual(
                list(np.array(tok)[masks["sliding_attention"][j]]), seq[i][-2:]
            )
        self.assertEqual(int(masks["full_attention"][0].sum()), 1)

    def test_only_whole_menu_signals(self):
        torch.manual_seed(467)
        x = torch.randn(10, 2560)
        w = torch.randn(3, 2560)
        n = torch.randn(10, 2560)
        ref = logits(x, w, n)
        x[:8] = torch.randn(8, 2560) * 4
        torch.testing.assert_close(logits(x, w, n), ref)
        x[8, 7] = float("nan")
        with self.assertRaises(ValueError):
            logits(x, w, n)

    def test_two_to_eight_and_permutation(self):
        torch.manual_seed(467)
        width = torch.arange(2, 9)
        z = scores(width)
        status = torch.randn(7, 3)
        count = torch.randn(7, 10)
        w = torch.randn(53) * 0.2
        ans = named(z, width, status, count, w)
        self.assertTrue(torch.isfinite(ans).all())
        torch.testing.assert_close((ans > -1e3).sum(1), (1 << width) + 1)
        torch.testing.assert_close(ans.exp().sum(1), torch.ones(7))
        ix = torch.arange(257)
        swap = (ix & ~3) | ((ix & 1) << 1) | ((ix & 2) >> 1)
        b = named([r[:, swap] for r in z], width, status, count, w)
        torch.testing.assert_close(ans[:, swap], b, atol=2e-5, rtol=2e-5)
        w[42:] = 0
        # Padding logits can use different negative sentinels. Check all 257 probabilities and all legal log scores.
        prior = agreement(z, width, w[:42])
        base = named(z, width, status, count, w)
        torch.testing.assert_close(base.exp(), prior.exp())
        torch.testing.assert_close(base[prior > -1e3], prior[prior > -1e3])
        for invalid in [torch.ones(2, 10), torch.full((7, 10), torch.nan)]:
            with self.assertRaises(ValueError):
                global_terms(width, status, invalid)
        before = global_terms(width, status, count)
        count[0, 3:9] = 999
        torch.testing.assert_close(global_terms(width, status, count), before)

    def test_mixed_paths_and_abstentions(self):
        torch.manual_seed(467)
        rows = [item() for _ in range(4)]
        rows[1]["config"]["ask_clarification"] = False
        width = torch.tensor([4] * 4)
        z = scores(width)
        activations = (torch.rand(3), torch.rand(10))
        expert = Mock(side_effect=[z[3][0], None, z[3][3]])
        ref = torch.randn(4, 257)
        prior = AgreementPool(lambda v, r: ref, expert, [0.12] * 42)
        menu = Mock(side_effect=[activations, None])
        w = torch.randn(53) * 0.2
        pool = ContextPool(prior, menu, w)
        expected = ref.clone()
        expected[:1] = named(
            [a[:1] for a in z], width[:1], *(g[None] for g in activations), w
        )
        expected[-1:] = agreement([a[-1:] for a in z], width[-1:], prior.weights)
        torch.testing.assert_close(pool(z[:3], rows), expected)
        self.assertEqual(menu.call_count, 2)
        self.assertEqual(expert.call_count, 3)
        for a in rows:
            a["config"]["none_of_the_above"] = False
        self.assertIs(pool(z[:3], rows), ref)
        self.assertEqual(expert.call_count, 3)

    @unittest.skipUnless(os.getenv("VALEYA_V467_BUNDLE"), "optional local v467 weights")
    def test_weights_and_integrity(self):
        folder = Path(os.environ["VALEYA_V467_BUNDLE"])
        self.assertEqual(verified(folder)["version"], "v467")
        w = parameters(folder)
        self.assertEqual(tuple(w.shape), (53,))
        self.assertGreater(w[42:].abs().sum().item(), 0)
        with TemporaryDirectory() as root:
            dest = Path(root) / "extension"
            shutil.copytree(folder, dest)
            file = dest / "context.safetensors"
            data = file.read_bytes()
            file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaises(ValueError):
                parameters(dest)
            file.unlink()
            file.symlink_to((folder / file.name).resolve())
            with self.assertRaises(ValueError):
                verified(dest)
