"""Validation with the schemas shipped in the Python package."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator


def test_newton_chord_modes():
    data = Path(__file__).resolve().parents[1] / "src" / "earthsci_integrator" / "data"
    schema = json.loads((data / "schemas" / "run-config.schema.json").read_text())
    validator = Draft202012Validator(schema["$defs"]["newtonOptions"])
    for mode in (True, False, "subcycle"):
        validator.validate({"chord": mode})
    assert not validator.is_valid({"chord": "unknown"})
