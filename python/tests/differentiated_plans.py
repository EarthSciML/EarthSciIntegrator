"""Plans made for a gradient while a test runs, and the same runs on hand-written operators."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np

from earthsci_integrator import build_run, load_plan, toy_problem
from planner import PLANNER

CONFORMANCE = Path(__file__).resolve().parents[2] / "tests/conformance"
FIXTURES = CONFORMANCE / "plans/fixtures"

GLOBAL = {"dt_scope": "global"}
CONTROL = {"reltol": 1e-8, "abstol": 1e-10, **GLOBAL}
ALL = ("u0", "params:numeric")

COMPONENTS = {
    "forced_decay": {"decay": "Decay"},
    "van_der_pol/nonstiff": {"oscillator": "Oscillator"},
    "van_der_pol/stiff": {"oscillator": "Oscillator"},
    "advection_reaction": {"transport": "Transport", "reaction": "Reaction"},
}
"""For some toy problems: the component of the model that each operator is."""


def adjoint(variable, over="final", wrt=ALL, reduction="sum", **options):
    return {"functional": {reduction: variable, "over": over}, "wrt": list(wrt), **options}


def make_plan(directory, config):
    """Plan a run configuration, whose `model` is absolute, and return the plan's directory."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.json"
    path.write_text(json.dumps(config))
    made = subprocess.run(
        [PLANNER, path, directory / "plan"], capture_output=True, text=True, check=False
    )
    assert made.returncode == 0, made.stderr
    return directory / "plan"


def fixture_config(name, **changes):
    """Return the run configuration of a golden plan, with some of its keys changed."""
    path = FIXTURES / f"{name}.run.json"
    config = {**json.loads(path.read_text()), **changes}
    return {**config, "model": str((path.parent / config["model"]).resolve())}


STRUCTURED = (
    "toy_column_imex/rodas4",
    "toy_column_mixed/single",
    "cell_block_leaf/rodas4",
    "cell_block_wide/rodas4",
)
"""Golden plans of columns and cells."""


def structured_plan(directory, name, linsolve=None):
    """Return a golden plan made again for a gradient of its first state, with respect to the
    initial state and to the parameters if it has any.

    `linsolve` takes the place of what each implicit leaf has. What a leaf freezes, which has no
    adjoint, it advances here.
    """
    config = fixture_config(name)
    for leaf in config["schedule"].get("sequence", [config["schedule"]]):
        if "frozen" in leaf:
            leaf.update(leaf=[*leaf["leaf"], *leaf.pop("frozen")], alg="Rodas4")
        if leaf["alg"] == "Rodas4" and linsolve is not None:
            leaf["linsolve"] = {linsolve: {}}
    golden = load_plan(FIXTURES / f"{name}.golden").spec.problem
    wanted = adjoint(golden.layout.variables[0].name, wrt=ALL if golden.param_names else ("u0",))
    return load_plan(make_plan(directory, {**config, "adjoint": wanted}), adjoint=wanted)


def toy_config(toy, schedule, wanted, end, step):
    """Return the run configuration of a plan of the model that a toy problem writes by hand."""
    return {
        "esm_integrator": "0.1.0",
        "model": str(CONFORMANCE / "toys" / f"{toy.replace('/', '_')}.esm"),
        "time": {"start": 0.0, "end": end},
        "operators": {
            name: {"select": {"components": component}}
            for name, component in COMPONENTS[toy].items()
        },
        "schedule": schedule,
        "step": step,
        "adjoint": wanted,
    }


def short(name):
    return name.rpartition(".")[2]


class Pair:
    """A run from a plan and the same run on hand-written operators."""

    def __init__(self, directory, toy, schedule, variable, over="final", *, end, step):
        written = toy_problem(toy)
        component = next(iter(COMPONENTS[toy].values()))
        if toy == "advection_reaction":
            component = "Reaction"
        config = toy_config(
            toy, schedule, adjoint(f"{component}.{variable}", over), end=end, step=step
        )
        self.plan = load_plan(make_plan(directory, config), adjoint=config["adjoint"])
        self.planned = self.plan.spec
        self.written = build_run(
            written,
            {
                "esm_integrator": "0.1.0",
                "model": f"toy:{toy}",
                "schedule": schedule,
                "step": step,
                "adjoint": adjoint(variable, over),
            },
            (0.0, end),
        )
        # A plan names what the model declares after its component, and orders it by name.
        problem = self.planned.problem
        states = {short(v.name): problem.layout.positions(v.name) for v in problem.layout.variables}
        self.states = np.concatenate([states[v.name] for v in written.layout.variables])
        names = [short(name) for name in problem.param_names]
        self.parameters = np.array([names.index(name) for name in written.param_names], int)

    def with_start(self, u0):
        """Return the pair with another initial state, in the order of the hand-written one."""
        mine = np.empty(u0.size)
        mine[self.states] = u0
        self.planned = replace(self.planned, problem=replace(self.planned.problem, u0=mine))
        self.written = replace(self.written, problem=replace(self.written.problem, u0=u0))
        return self
