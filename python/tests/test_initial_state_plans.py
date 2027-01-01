"""Plans whose start values are in a document of their own (spec/plan.md §6.16).

The start values are those that the fixtures' `expected.md` derives by hand. They are short
binary fractions, so they are compared exactly.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import ConfigError, DataOptions, load_plan, run
from earthsci_integrator.operators.documents import compile_document
from earthsci_integrator.plan import load_plan_files
from planner import needs_compiler

pytestmark = needs_compiler

FIXTURE = Path(__file__).parents[2] / "tests/conformance/plans/fixtures/initial_state"
SCALE = np.array([1, 1.25, 1.5])
STARTS = {
    "data": {"Store.u": SCALE, "Store.v": 2 * SCALE, "Store.w": SCALE},
    "system": {"Store.u": SCALE, "Store.z": SCALE + 1},
    "system_no_data": {"Store.u": np.full(3, 2.0), "Store.z": np.full(3, 3.0)},
    "system_only": {"Store.u": np.full(3, 2.0), "Store.z": 2 + SCALE},
}
"""The states of each case, in canonical order."""


def loaded(case, directory=None):
    model = FIXTURE / ("model.esm" if case == "data" else f"{case}.esm")
    return load_plan(directory or FIXTURE / f"{case}.golden", data=DataOptions(model=model))


@pytest.mark.parametrize("case", STARTS)
def test_the_run_starts_from_the_document(case):
    spec = loaded(case).spec
    assert [v.name for v in spec.problem.layout.variables] == list(STARTS[case])
    start = np.concatenate(list(STARTS[case].values()))
    np.testing.assert_array_equal(spec.problem.u0, start)
    result = run(spec)
    assert result.succeeded
    # The equations are linear with one rate, so all states shrink by one factor, up to rounding.
    shrunk = result.final_state / start
    assert 0 < shrunk[0] < 1
    np.testing.assert_allclose(shrunk, shrunk[0], rtol=1e-13)


def test_what_an_initialization_system_reads():
    """Only an equation of the system, not an `ic` equation of a state, reads `s`."""
    files = load_plan_files(FIXTURE / "system_only.golden")
    path = "derived/initial-state.esm"
    data = {"Store.s": SCALE}
    document = compile_document(path, files.documents[path].content, files.tspan, data)
    assert "Store.s" in document.initial_names


def test_a_plan_without_the_document_is_refused(tmp_path):
    """Its operators' documents here declare the data that `ic` equations read as data."""
    plan = Path(shutil.copytree(FIXTURE / "data.golden", tmp_path / "plan"))
    raw = json.loads((plan / "plan.json").read_text())
    path = "derived/initial-state.esm"
    del raw["derived"][path]
    (plan / path).unlink()
    (plan / "plan.json").write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match=r"File\.s.*plan the model again"):
        loaded("data", plan)
