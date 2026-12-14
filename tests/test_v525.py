"""Contract and routing tests. No checkpoint or network is needed for the synthetic votes."""

from pathlib import Path
import os, shutil, tempfile, unittest
from unittest.mock import Mock, patch

import torch
from valeya.expert_v525 import ExpertModel, verified, parameters, SelectivePool
from valeya.selective import named, features, dispatch, routes
from valeya.semantic_support import alone, dimensions


def prior():
    return dict(
        x=torch.zeros(5, 60, dtype=torch.double),
        coeff=torch.zeros(5, 2, dtype=torch.double),
        avg=torch.tensor([0.2, 0.1], dtype=torch.double),
        sd=torch.ones(60, dtype=torch.double),
        mu=torch.zeros(60, dtype=torch.double),
        limits=torch.tensor([0.30, 0.13], dtype=torch.double),
    )


def votes(*rows):
    result = torch.full((len(rows), 257), -1.0e4)
    for j, row in enumerate(rows):
        result[j, [0, 1, 2, 3, 256]] = torch.tensor(row).log()
    return result


class SelectiveExpert(unittest.TestCase):
    def test_wrong_backend_and_manifest(self):
        with self.assertRaisesRegex(ValueError, "MLX"):
            ExpertModel(
                ".",
                parent_bundle=".",
                gemma_dir=".",
                inkling_dir=".",
                adapter_sha256="",
                device="cpu",
            )
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified(name)
            (Path(name) / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified(name)

    def test_support_and_batch_order(self):
        rng = torch.Generator().manual_seed(525)
        widths = torch.arange(2, 9)
        raw = torch.randn(7, 8, 3, generator=rng)
        v, mask = dimensions(raw, widths)
        refs = [alone(torch.randn(7, 8, 3, generator=rng), v, mask) for _ in range(4)]
        w = torch.randn(66, generator=rng) * 0.14
        z = named(refs, widths, raw, w)
        ix = torch.arange(257)
        swap = (ix & ~3) | ((ix & 1) << 1) | ((ix & 2) >> 1)
        reverse = torch.arange(6, -1, -1)
        translated = named(
            [x[reverse][:, swap] for x in refs],
            widths[reverse],
            raw[reverse][:, [1, 0, 2, 3, 4, 5, 6, 7]],
            w,
        )
        torch.testing.assert_close(
            z[reverse][:, swap], translated, atol=2.0e-5, rtol=2.0e-5
        )
        a = features(z, refs[0])
        b = features(z[:, swap], refs[0][:, swap])
        torch.testing.assert_close(a, b, atol=1.0e-8, rtol=0)
        self.assertEqual(tuple(a.shape), (7, 60))
        self.assertTrue(torch.equal(z > -1e3, mask))
        for k in ("sd", "x"):
            p = prior()
            p[k].fill_(torch.nan)
            with self.assertRaises(ValueError):
                routes(z, z, p)

    def test_one_extra_reader_and_protected_singletons(self):
        # A lone clear choice, a close two-option winner and a decided abstention.
        a = votes(
            (0.25, 0.38, 0.14, 0.18, 0.05),
            (0.24, 0.1, 0.18, 0.39, 0.09),
            (0.8, 0.03, 0.04, 0.08, 0.05),
        )
        masks = routes(a, a, prior())
        self.assertEqual(masks[0].tolist(), [False, True, False])
        self.assertFalse(masks[1].any())
        big = Mock(side_effect=lambda mask: a[mask])
        small = Mock(side_effect=lambda mask: a[mask])
        torch.testing.assert_close(dispatch(a, a, prior(), big, small), a)
        big.assert_called_once()
        small.assert_not_called()
        est = torch.tensor([[0.4, 0.4], [0.02, 0.4], [0.01, 0.01]], dtype=torch.double)
        with patch("valeya.selective.movements", return_value=est):
            masks = routes(a, a, prior())
            self.assertEqual(masks[0].tolist(), [True, False, False])
            self.assertEqual(masks[1].tolist(), [False, True, False])
            dispatch(a, a, prior(), big, small)
            self.assertTrue(torch.equal(big.call_args.args[0], masks[0]))
            self.assertTrue(torch.equal(small.call_args.args[0], masks[1]))
            for invalid in (a[:0], torch.zeros_like(a[:1]), a[:1] * float("nan")):
                with self.assertRaises(ValueError):
                    dispatch(a, a, prior(), lambda m: invalid, small)

    def test_mixed_fallback_preserves_indices(self):
        z = votes(
            (0.25, 0.38, 0.14, 0.18, 0.05),
            (0.8, 0.03, 0.04, 0.08, 0.05),
            (0.1, 0.06, 0.1, 0.7, 0.04),
        )
        obj = SelectivePool.__new__(SelectivePool)
        obj.reader = Mock(return_value=(z[0], torch.zeros(8, 3)))
        obj.base = Mock()
        obj.base.pro.return_value = z
        obj.weights = {"proxy": torch.zeros(66)}
        obj.policy = prior()
        rows = [
            dict(
                choices=[{}, {}],
                config=dict(
                    selection_mode="multiple",
                    none_of_the_above=True,
                    ask_clarification=x,
                ),
            )
            for x in (False, True, False)
        ]
        with (
            patch("valeya.expert_v525.agreement", return_value=z[:1]),
            patch("valeya.expert_v525.augment", return_value=z[:1]),
        ):
            out = obj([z, z, z], rows)
        torch.testing.assert_close(out, z[[0, 0, 2]])
        obj.reader.assert_called_once_with(rows[1])
        obj.reader.return_value = None
        torch.testing.assert_close(obj([z, z, z], rows), z)

    @unittest.skipUnless(os.getenv("VALEYA_V525_BUNDLE"), "optional v525 package")
    def test_pinned_weights_and_tampering(self):
        src = Path(os.environ["VALEYA_V525_BUNDLE"])
        self.assertEqual(verified(src)["version"], "v525")
        self.assertEqual(parameters(src)["coeff"].shape, (1249, 2))
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "copy"
            shutil.copytree(src, dst)
            extra = dst / "unrecognized"
            extra.touch()
            with self.assertRaises(ValueError):
                verified(dst)
            extra.unlink()
            p = dst / "router.safetensors"
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                parameters(dst)
            p.unlink()
            p.symlink_to(src / "router.safetensors")
            with self.assertRaises(ValueError):
                verified(dst)
