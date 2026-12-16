import json
from pathlib import Path
import tempfile
import unittest

import reference as ref


class TestControl(unittest.TestCase):
    def test_reference(self):
        expected = json.loads((ref.ROOT / "tests/expected.json").read_text())
        self.assertEqual(ref.run(), expected)

    def test_stale_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "models/record.json").write_bytes((ref.ROOT / "models/record.json").read_bytes())
            (root / "models/reference.gnn.md").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Stale"):
                ref.read_model(root)

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            ref.compute(dict(ref.read_model()["parameters"], prior_yes=1.1))

    def test_uninformative(self):
        p = dict(ref.read_model()["parameters"], emission_yes=.5, emission_no=.5)
        result = ref.compute(p)
        self.assertAlmostEqual(result["first_posterior"], p["prior_yes"])
        self.assertAlmostEqual(result["last_posterior"], result["prediction"])
