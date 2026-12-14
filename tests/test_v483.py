"""Check the optional v483 branch with local tensors and a stubbed external reader."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json, unittest, os, shutil
from unittest.mock import Mock
import torch
from valeya.direct import inputs
from valeya.expert_v443 import SemanticMenu
from valeya.expert_v483 import verified, parameters, ExpertModel, Description, project
from valeya.semantic_support import menu, dimensions, alone
from valeya.inkling import tree, check

ROOT = Path(__file__).resolve().parents[1]


def row(key):
    return inputs(json.loads((ROOT / "examples" / (key + ".json")).read_bytes()))[0]


class SemanticExpert(unittest.TestCase):
    def test_required_files(self):
        with self.assertRaisesRegex(ValueError, "MLX"):
            ExpertModel(
                ".",
                parent_bundle=".",
                gemma_dir=".",
                base_dir=".",
                inkling_dir=".",
                adapter_sha256="",
                device="cpu",
            )
        with TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified(d)
            with self.assertRaises(ValueError):
                check(d, adapter_sha256="9" * 64)

    def test_tree_and_limits(self):
        toks, pos, owner, ends = tree([[11, 12, 13], [11, 12, 71], [11, 14]])
        self.assertEqual(toks, [11, 12, 13, 12, 71, 14])
        self.assertEqual(ends, [2, 4, 5])
        self.assertEqual(pos, [0, 1, 2, 1, 2, 1])
        self.assertEqual(owner, [-1, 0, 0, 1, 1, 2])
        for bad in [[[2]], [[1], [1]], [[], [2]], [[i] for i in range(9)]]:
            with self.assertRaises(ValueError):
                tree(bad)

    def test_label_order_and_padded_scores(self):
        torch.manual_seed(483)
        width = torch.arange(2, 9)
        pred = [torch.randn(7, 8, 3) for _ in range(3)]
        valid, mask = dimensions(pred[-1], width)
        base = alone(torch.randn(7, 8, 3), valid, mask)
        theta = torch.randn(46) * 0.2
        q = menu(base, width, *pred, theta)
        ix = torch.arange(257)
        swap = (ix & ~3) | ((ix & 1) << 1) | ((ix & 2) >> 1)
        p = menu(
            base[:, swap], width, *[x[:, [1, 0, 2, 3, 4, 5, 6, 7]] for x in pred], theta
        )
        torch.testing.assert_close(p, q[:, swap], atol=2e-5, rtol=2e-5)
        for x in pred:
            x[~valid] = torch.randn_like(x[~valid]) * 8
        torch.testing.assert_close(q, menu(base, width, *pred, theta))
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue(torch.equal(q.exp() > 0, mask))
        torch.testing.assert_close(q.exp().sum(1), torch.ones(7))
        for bad in [torch.zeros(45), torch.full((46,), torch.nan)]:
            with self.assertRaises(ValueError):
                menu(base, width, *pred, bad)

    def test_relative_projection(self):
        h = torch.randn(2, 8, 2560)
        v = torch.arange(8)[None] < torch.tensor([2, 8])[:, None]
        s = dict(projection=torch.randn(5120, 3), offset=torch.randn(3))
        p = project(h, v, s)
        self.assertEqual(int(p[~v].count_nonzero()), 0)
        h[~v] = 53.0
        torch.testing.assert_close(project(h, v, s), p)
        with self.assertRaises(ValueError):
            project(h, v, dict(s, projection=s["projection"][:7]))

    def test_fallback_and_context_manager(self):
        a, b = row("named-menu"), row("described-menu")
        z = torch.full((257,), -1e4)
        z[2] = 0
        sem = SemanticMenu(lambda v: z, dict(temperature=1.0, status=[0.0, 0.0, 0.0]))
        src = Mock(return_value=(z, torch.zeros(8, 3), torch.zeros(8, 3)))
        extra = Mock(return_value=None)
        route = Description(sem, src, extra, torch.zeros(46))
        self.assertIsNone(route(a))
        extra.assert_not_called()
        torch.testing.assert_close(route(b), sem(b))
        self.assertEqual(extra.call_count, 1)
        extra.return_value = torch.zeros(8, 3)
        p = route(b)
        torch.testing.assert_close(p.exp().sum(), torch.ones(()))
        model = ExpertModel.__new__(ExpertModel)
        model._closed = False
        model.inkling = Mock()
        with self.assertRaises(RuntimeError):
            with model:
                raise RuntimeError("test closure")
        model.close()
        model.inkling.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.predict({})

    @unittest.skipUnless(os.getenv("VALEYA_V483_BUNDLE"), "optional v483 extension")
    def test_pinned_weights(self):
        root = Path(os.environ["VALEYA_V483_BUNDLE"])
        w = parameters(root)
        self.assertEqual(sum(t.numel() for t in w.values()), 15409)
        self.assertEqual(verified(root)["version"], "v483")
        with TemporaryDirectory() as d:
            path = Path(d) / "model"
            shutil.copytree(root, path)
            p = path / "semantic.safetensors"
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                parameters(path)
