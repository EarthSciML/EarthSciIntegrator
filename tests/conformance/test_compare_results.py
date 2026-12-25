import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "m1"))
import compare_results

CASES = {
    "cases": [{"id": "case", "checks": [{"check": "cross_language", "rtol": 1e-10}]}],
}
RESULT = {
    "case": "case",
    "t": [0.0, 1.0],
    "u": [[1.0], [2.0]],
    "stats": {"accepted": 1, "rejected": 0},
    "functional": 2.0,
    "gradient": {"u0": [1.0]},
}
TAPE = {"path": "0/root", "node": "leaf", "steps": [[0.0, 1.0]], "accepted": 1}


def changed(state=None, *, gradient=True):
    """The result with another end state, or without a gradient."""
    result = copy.deepcopy(RESULT)
    if state is not None:
        result["u"][1][0] = state
    if not gradient:
        del result["functional"], result["gradient"]
    return result


class CompareResultsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "cases.json").write_text(json.dumps(CASES))

    def write(self, name, result):
        """A directory with this result and its tape, or an empty one."""
        folder = self.root / name
        folder.mkdir()
        if result is not None:
            (folder / "case.json").write_text(json.dumps(result))
            (folder / "case.tape.jsonl").write_text(json.dumps(TAPE) + "\n")
        return str(folder)

    def compare(self, *arguments):
        """The exit status and the lines printed."""
        arguments = ["compare_results.py", *arguments, "--cases", str(self.root / "cases.json")]
        out = io.StringIO()
        with (
            patch.object(sys, "argv", arguments),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
        ):
            try:
                status = compare_results.main()
            except SystemExit as stop:
                status = stop.code
        return status, out.getvalue()

    def test_two_plain_directories_are_julia_and_rust(self):
        a, b = self.write("a", RESULT), self.write("b", changed(2.1))
        self.assertEqual(self.compare(a, a)[0], 0)
        status, out = self.compare(a, b)
        self.assertEqual(status, 1)
        self.assertIn("FAIL      case: state component 0", out)
        _, out = self.compare(a, self.write("empty", None))
        self.assertIn("ONE-SIDED case: only julia ran it", out)
        self.assertEqual(self.compare(a, str(self.root / "empty"), "--require-both")[0], 1)

    def test_every_pair_of_named_directories_is_compared(self):
        same, other = self.write("same", RESULT), self.write("other", changed(2.1))
        status, out = self.compare(f"julia={same}", f"rust={same}", f"python={other}")
        self.assertEqual(status, 1)
        self.assertIn("PASS      case (julia, rust)", out)
        self.assertIn("FAIL      case (julia, python)", out)
        self.assertIn("FAIL      case (rust, python)", out)

    def test_an_implementation_without_a_gradient(self):
        full, states = self.write("full", RESULT), self.write("states", changed(gradient=False))
        pair = (f"rust={full}", f"python={states}")
        status, out = self.compare(*pair)
        self.assertEqual(status, 1)
        self.assertIn("only one result has a functional and gradient", out)
        status, out = self.compare(*pair, "--without-gradient", "python")
        self.assertEqual(status, 0)
        self.assertIn("gradient not compared", out)
        # It fails once there is a gradient, and still compares the states.
        self.assertEqual(self.compare(*pair, "--without-gradient", "rust")[0], 1)
        wrong = self.write("wrong", changed(2.1, gradient=False))
        status, _ = self.compare(f"rust={full}", f"python={wrong}", "--without-gradient", "python")
        self.assertEqual(status, 1)

    def test_arguments_that_name_no_set_of_directories(self):
        a = self.write("a", RESULT)
        for arguments in (
            (a,),
            (a, a, a),
            (a, f"rust={a}"),
            (f"rust={a}", f"rust={a}"),
            (f"julia={a}", f"rust={a}", "--without-gradient", "python"),
        ):
            self.assertEqual(self.compare(*arguments)[0], 2, arguments)


if __name__ == "__main__":
    unittest.main()
