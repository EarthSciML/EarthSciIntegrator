import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import validate_schemas as tier0


class EsmValidationTest(unittest.TestCase):
    def test_rejects_inline_array_with_wrong_length(self):
        model = tier0.load(tier0.FIXTURES / "toys" / "switch_cells.esm")
        model["models"]["M"]["variables"]["a"]["default"].pop()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "wrong_length.esm").write_text(json.dumps(model), encoding="utf-8")
            failures = []
            with patch.multiple(tier0, ROOT=root, FIXTURES=root):
                self.assertEqual(tier0.check_esm_documents(failures, require=True), 1)

        self.assertEqual(len(failures), 1, failures)
        self.assertIn("inline_array_shape_mismatch", failures[0])


if __name__ == "__main__":
    unittest.main()
