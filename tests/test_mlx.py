"""Verify complete local requests and shared tensors with the optional MLX extra."""

from importlib.util import find_spec
import os, json, unittest
from pathlib import Path
import torch
from valeya.direct import DirectModel, inputs

LOCAL = bool(
    os.getenv("VALEYA_V339_BUNDLE")
    and os.getenv("VALEYA_BASE_DIR")
    and find_spec("mlx")
    and find_spec("mlx.core")
)


def example(name):
    return json.loads(
        (Path(__file__).parents[1] / "examples" / (name + ".json")).read_bytes()
    )


@unittest.skipUnless(LOCAL, "requires an offline bundle and optional MLX")
class Accelerated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def load(device):
            return DirectModel(
                os.environ["VALEYA_V339_BUNDLE"],
                base_dir=os.environ["VALEYA_BASE_DIR"],
                device=device,
            )

        cls.ref = load("cpu")
        cls.fast = load("mlx")

    def test_shared_layers(self):
        m = self.fast
        self.assertIs(m.mentions.embeddings, m.enc.embeddings)
        self.assertIs(m.span.enc.embeddings, m.clarification_encoder.embeddings)
        for k in range(4):
            self.assertIs(m.mentions.layers[k], m.enc.layers[k])
            self.assertIs(m.mentions.layers[k], m.clarification_encoder.layers[k])
        self.assertIsNot(m.mentions.layers[4], m.enc.layers[4])
        self.assertIsNot(m.mentions.layers[4], m.clarification_encoder.layers[4])
        self.assertIs(m.mentions.layers[0], m.span.enc.layers[0])
        self.assertIsNot(m.mentions.layers[1], m.span.enc.layers[1])

    def test_public_examples(self):
        for name in (
            "named-menu",
            "clarification-fallback",
            "span-pairs",
            "single-evidence",
            "text-decision",
        ):
            req = example(name)
            for opts in ({}, {"clarification_fallback": True}):
                with self.subTest(name=name, options=opts):
                    a, b = (
                        net.predict(req, **opts)["answers"]
                        for net in [self.ref, self.fast]
                    )
                    self.assertEqual(a.keys(), b.keys())
                    for key, u in a.items():
                        self.assertEqual(u.keys(), b[key].keys())
                        for k, v in u.items():
                            if isinstance(v, float):
                                self.assertAlmostEqual(v, b[key][k], delta=0.0002)
                            else:
                                self.assertEqual(v, b[key][k])

    @torch.inference_mode()
    def test_mixed_length_internal_padding(self):
        # XLM-R assigns the padding position even to a literal pad in the text.
        x = torch.tensor([[0, 501, 48, 1, 2, 33, 1, 1], [0, 1, 105, 21, 2, 31, 32, 2]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1] * 8])
        for attr in ("mentions", "enc", "clarification_encoder"):
            a, b = [
                getattr(n, attr)(input_ids=x, attention_mask=mask).last_hidden_state
                for n in (self.ref, self.fast)
            ]
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    @torch.inference_mode()
    def test_shared_menu_batch(self):
        r = inputs(example("named-menu"))[0]
        rows = [r, dict(r, text=r["text"] + " Additional notes.")]
        a, b = (n.packed(rows, True) for n in (self.ref, self.fast))
        torch.testing.assert_close(a.softmax(1), b.softmax(1), atol=1e-4, rtol=1e-4)
