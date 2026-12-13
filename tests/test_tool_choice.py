import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.tool_choice import ToolRanker, encode, unwrap

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = os.environ.get("VALEYA_TOOL_WEIGHTS")


class ToolRankerTest(unittest.TestCase):
    def test_integrity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{}")
            with self.assertRaises(ValueError):
                ToolRanker(path)

    def test_order_and_schema(self):
        demo = json.loads((ROOT / "examples/tool-choice.json").read_bytes())
        q, tools, options = demo["query"], demo["tools"], demo["options"]
        original = encode(q, tools, options)
        self.assertEqual(original, encode(q, tools, options[::-1])[::-1])
        self.assertTrue(all(len(row) == 31 for row in original))
        self.assertEqual(unwrap(options[0]), ("find_parcel", {"parcel_id": "P439"}))

    def test_tie_and_bad_inputs(self):
        model = ToolRanker.__new__(ToolRanker)
        model.bias, model.trees = 0.0, []
        tied = model.rank("lookup", [], ["x", "y"])
        self.assertIsNone(tied["selected_index"])
        self.assertEqual(tied["tied_indices"], [0, 1])
        for opts in (["a"], ["a", " a "], ["", "a"], ["b", None]):
            with self.assertRaises(ValueError):
                model.rank("lookup", [], opts)

    @unittest.skipUnless(WEIGHTS, "Set VALEYA_TOOL_WEIGHTS to run the asset smoke test")
    def test_downloaded_model(self):
        net = ToolRanker(WEIGHTS)
        demo = json.loads((ROOT / "examples/tool-choice.json").read_bytes())
        out = net.rank(**demo)
        self.assertEqual(out["selected_index"], 0)
        self.assertAlmostEqual(sum(out["weights"]), 1.0)
        demo["options"].reverse()
        self.assertEqual(net.rank(**demo)["scores"][::-1], out["scores"])
