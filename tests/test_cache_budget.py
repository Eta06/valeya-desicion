"""The optional MLX cache scope must preserve process policy and exception behavior."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    find_spec("mlx") and find_spec("mlx.core"), "Requires the optional MLX extra"
)
class MemoryBudget(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        from valeya.mlx_encoder import inference_cache

        self.mx = mx
        self.cache = inference_cache
        self.original = mx.set_cache_limit(256 * 1024**2)
        self.addCleanup(mx.set_cache_limit, self.original)

    def confirm(self, expected):
        v = expected * 1024**2
        self.assertEqual(self.mx.set_cache_limit(v), v)

    def test_keep_stricter_existing_policy(self):
        with self.cache():
            self.confirm(256)
        self.confirm(256)

    def test_nested_and_restored(self):
        with self.cache(64):
            with self.cache(8):
                self.confirm(8)
            self.confirm(64)
        self.confirm(256)

    def test_exception_leaves_previous_limit(self):
        with self.assertRaisesRegex(RuntimeError, "unfinished"):
            with self.cache(0):
                self.confirm(0)
                raise RuntimeError("unfinished")
        self.confirm(256)

    def test_invalid_arguments(self):
        for x in (False, -1, 0.5, "512"):
            with self.assertRaises(ValueError):
                with self.cache(x):
                    pass
        self.confirm(256)
