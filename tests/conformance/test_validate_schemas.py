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


class ResultFilesTest(unittest.TestCase):
    def check(self, results):
        """The failures reported for a directory of files, name -> JSON value."""
        validator = tier0.Draft202012Validator(tier0.load(tier0.SCHEMAS / "result.schema.json"))
        with tempfile.TemporaryDirectory() as directory:
            for name, result in results.items():
                (Path(directory) / name).write_text(json.dumps(result), encoding="utf-8")
            failures = []
            checked = tier0.check_results(failures, [Path(directory)], validator)
        self.assertEqual(checked, len(results))
        return failures

    def test_device_stepper(self):
        result = {"case": "a", "t": [0], "u": [[1]], "stats": {"accepted": 0, "rejected": 0}}

        def failures(metadata, producer="python"):
            return self.check(
                {"a.json": {**result, "producer": producer, "device_stepper": metadata}}
            )

        self.assertTrue(failures({"device": "gpu"}, producer="reference"))
        for metadata in (
            {"device": "gpu"},
            {"device": "cpu", "configuration": "reference_order"},
            {"device": "gpu", "configuration": "fast-v1.0"},
        ):
            with self.subTest(metadata=metadata):
                self.assertEqual(failures(metadata), [])
        for metadata in (
            {},
            {"device": "other"},
            {"device": "cpu", "configuration": ""},
            {"device": "cpu", "configuration": "two words"},
            {"device": "cpu", "configuration": 1},
            {"device": "gpu", "extra": True},
        ):
            with self.subTest(metadata=metadata):
                self.assertTrue(failures(metadata))

    def test_every_producer_and_what_is_rejected(self):
        result = {"case": "a", "t": [0], "u": [[1]], "stats": {"accepted": 0, "rejected": 0}}
        for producer in ("julia", "rust", "python", "reference"):
            self.assertEqual(self.check({"a.json": {**result, "producer": producer}}), [])
        self.assertIn("producer", self.check({"a.json": {**result, "producer": "other"}})[0])
        self.assertIn("case 'a'", self.check({"b.json": {**result, "producer": "python"}})[0])
        self.assertIn("no result files", self.check({})[0])


if __name__ == "__main__":
    unittest.main()
