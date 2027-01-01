"""Plans whose data changes, read from files that are written here.

The model is that of `forced_problem` with hours of 3600 s. The files have a record of the rate
for each hour, a day to a file, and one of the source for every second hour.
"""

import json
import subprocess
from dataclasses import replace
from datetime import datetime, timedelta
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import (
    ConfigError,
    RunOptions,
    UnsupportedError,
    gradient,
    load_plan,
    replay,
    run,
)
from earthsci_integrator.conformance.adjoint_checks import (
    dot_product_mismatch,
    finite_difference_error,
)
from earthsci_integrator.data import _Records
from earthsci_integrator.forcing import DataBuffer
from earthsci_integrator.host.tape import MacroRecord
from earthsci_integrator.operators import plan_problem
from earthsci_integrator.operators.interface import MapEvaluation
from earthsci_integrator.operators.sites import Sites
from earthsci_integrator.problem import DataOptions, Problem, StateLayout
from plain_adjoint import differentiating
from plain_split import PlainSplit, Term
from planner import PLANNER, needs_compiler, needs_planner

pytestmark = [
    needs_compiler,
    needs_planner,
    pytest.mark.skipif(find_spec("earthsciio") is None, reason="earthsciio is not installed"),
]

CELLS, HOUR = 3, 3600.0
FIRST_DAY = datetime(2016, 1, 1)


def rate(hour):
    return 1e-4 * (1.0 + 0.5 * np.sin(2.0 * hour) + 0.1 * np.arange(CELLS))


def gain(number):
    return 1e-5 * np.array([3.0, -2.0, 5.0]) * (-1.0) ** number


def write_files(directory, days=3):
    """Write a file of each source for each day."""
    from netCDF4 import Dataset

    for day in range(days):
        for name, every, values in (("rate", 1, rate), ("gain", 2, gain)):
            date = FIRST_DAY + timedelta(days=day)
            with Dataset(directory / f"{name}_{date:%Y%m%d}.nc", "w") as file:
                hours = np.arange(24 * day, 24 * (day + 1), every)
                file.createDimension("time", hours.size)
                file.createDimension("x", CELLS)
                time = file.createVariable("time", "f8", ("time",))
                time.units, time.calendar = "hours since 2016-01-01 00:00:00", "standard"
                time[:] = hours
                variable = file.createVariable(name.upper(), "f8", ("time", "x"))
                variable[:] = np.array([values(hour // every) for hour in hours])


def op(name, *args, **options):
    return {"op": name, "args": list(args), **options}


def model(origin="2016-01-01T00:00:00Z", initial=None):
    """Return the model. `initial` is what the states start from, by default the number 1."""

    def source(name, every):
        return {
            "kind": "grid",
            "source": {"url_template": f"{name}_{{date:%Y%m%d}}.nc"},
            "temporal": {
                "start": "2016-01-01T00:00:00Z",
                "frequency": f"PT{every}H",
                "file_period": "P1D",
                "records_per_file": 24 // every,
                "time_variable": "time",
            },
            "metadata": {"esio_format": "netcdf"},
        }

    def fed(name, source, *shape):
        update = {"kind": "data", "source": source, "from": {"file_variable": name}}
        return {"type": "parameter", "shape": list(shape), "default": 1e-4, "update": update}

    def rate_at(number):
        return op("index", "F", number, "i")

    hours = op("/", "t", "hour")
    weight = op("-", hours, op("floor", hours))
    blended = op("+", rate_at(1), op("*", weight, op("-", rate_at(2), rate_at(1))))
    decay = op("*", -1, "q", blended, op("index", "u", "i"))
    right = decay if initial == "G" else op("+", decay, op("index", "G", "i"))
    equation = {
        "lhs": op("D", "u", wrt="t"),
        "rhs": op("faq", output_idx=["i"], ranges={"i": [1, CELLS]}, expr=right),
    }
    initials = [] if initial is None else [{"lhs": op("ic", "u"), "rhs": initial}]
    document = {
        "esm": "1.3.0",
        "metadata": {"name": "forced"},
        "index_sets": {
            "x": {"kind": "interval", "size": CELLS},
            "rec": {"kind": "interval", "size": 2, "records": True},
        },
        "data_sources": {"Rate": source("rate", 1), "Gain": source("gain", 2)},
        "models": {
            "M": {
                "variables": {
                    "u": {"type": "unknown", "shape": ["x"], "default": 1.0},
                    "F": fed("RATE", "Rate", "rec", "x"),
                    "G": fed("GAIN", "Gain", "x"),
                    "q": {"type": "parameter", "default": 0.8},
                    "hour": {"type": "parameter", "default": HOUR},
                },
                "equations": [equation, *initials],
            }
        },
    }
    if origin is not None:
        document["domain"] = {"temporal": {"reference_time": origin}}
    return document


def planned(directory, tspan, *, dt=600, step=None, days=3, leaf=None, adjoint=None, **options):
    """Write the model and its files, plan a run of one leaf, and return the plan's path.

    `leaf` holds changes to the leaf, and `adjoint` is that of the run configuration.
    """
    write_files(directory, days)
    (directory / "model.esm").write_text(json.dumps(model(**options)))
    leaf = {
        "leaf": "all",
        "alg": "Tsit5",
        "control": {"reltol": 1e-8, "abstol": 1e-12, "dt_scope": "global"},
        **(leaf or {}),
    }
    config = {
        "esm_integrator": "0.1.0",
        "model": str(directory / "model.esm"),
        "operators": {"all": {"select": {"components": "M"}}},
        "schedule": leaf if dt is None else {**leaf, "dt": dt},
        "step": {"dt": step or tspan[1] - tspan[0], "hit": ["forcing_refresh", "output"]},
        "time": {"start": tspan[0], "end": tspan[1]},
    }
    if adjoint is not None:
        config["adjoint"] = adjoint
    return plan_of(directory, config)


def plan_of(directory, config):
    (directory / "run.json").write_text(json.dumps(config))
    made = subprocess.run(
        [PLANNER, directory / "run.json", directory / "plan"], capture_output=True, text=True
    )
    assert made.returncode == 0, made.stderr
    return directory / "plan"


def loaded(directory, tspan, options=None, **settings):
    plan = planned(directory, tspan, **settings)
    data = DataOptions(model=directory / "model.esm")
    options = options or RunOptions(history=True)
    return load_plan(plan, data=data, options=options, adjoint=settings.get("adjoint")).spec


def by_hand(t0, tf, origin=0.0):
    """Return the data of a run as the operators read it, column-major. The model's time zero is
    `origin` seconds after the first record."""

    def buffer(name, every, value, size, **options):
        first = np.floor((t0 + origin) / (every * HOUR))
        numbers = np.arange(first, np.floor((tf + origin) / (every * HOUR)) + 1)
        return DataBuffer(
            name=name,
            times=np.maximum(numbers * every * HOUR - origin, t0),
            read=lambda number: value(numbers[number]),
            shape=(size,),
            **options,
        )

    def both(hour):
        return np.stack([rate(hour), rate(hour + 1)], axis=1).ravel()

    return (
        buffer("M.F", 1, both, 2 * CELLS, records_per_sample=2),
        buffer("M.G", 2, gain, CELLS),
    )


@pytest.mark.parametrize("dt", [600, None])
@pytest.mark.parametrize(
    "origin, t0",
    [
        ("2016-01-01T00:00:00Z", 22 * HOUR + 900.0),
        ("2015-12-31T12:00:00Z", 34 * HOUR),
        (None, 1451606400.0 + 22 * HOUR),
    ],
)
def test_data_of_files_and_the_same_by_hand(origin, t0, dt, tmp_path):
    """The run crosses midnight, where a file ends. Both runs are one program with equal
    arguments, so their results are the same bits."""
    tspan = (t0, t0 + 4 * HOUR)
    spec = loaded(tmp_path, tspan, dt=dt, origin=origin)
    after = {None: -1451606400.0, "2015-12-31T12:00:00Z": -12 * HOUR}.get(origin, 0.0)
    expected = by_hand(*tspan, after)
    for ours, theirs in zip(spec.problem.forcing, expected, strict=True):
        assert (ours.name, ours.records_per_sample) == (theirs.name, theirs.records_per_sample)
        np.testing.assert_array_equal(ours.times, theirs.times)
        for number in range(ours.times.size):
            np.testing.assert_array_equal(ours.value(number), theirs.value(number))
    made = run(spec)
    again = run(replace(spec, problem=replace(spec.problem, forcing=expected)))
    assert made.succeeded
    assert made.compilations == 1
    np.testing.assert_array_equal(made.states, again.states)
    assert made.tape == again.tape
    np.testing.assert_array_equal(replay(spec, made.tape).states, made.states)

    # An independent integration in small steps. It is good to 1e-9, and the runs' error is
    # below 1e-7. A record in the wrong place changes the result by 1e-3.
    u, steps = np.ones(CELLS), 2400
    h = (tspan[1] - tspan[0]) / steps

    def slope(u, seconds, hour):
        w = seconds / HOUR - hour
        blend = rate(hour) + w * (rate(hour + 1) - rate(hour))
        return -0.8 * blend * u + gain(hour // 2)

    for k in range(steps):
        start = t0 + after + k * h
        hour = np.floor(start / HOUR + 1e-9)
        slopes = [slope(u, start, hour)]
        for c in (0.5, 0.5, 1.0):
            slopes.append(slope(u + c * h * slopes[-1], start + c * h, hour))
        u = u + h / 6 * (slopes[0] + 2 * slopes[1] + 2 * slopes[2] + slopes[3])
    np.testing.assert_allclose(made.final_state, u, rtol=1e-6)


@pytest.mark.parametrize(
    "alg, above, expected",
    [
        ("Tsit5", -2e-4, [1 - 1.44 + 0.72, 2 - 0.72, 1 - 1.44 + 0.72]),
        # A Rosenbrock method, which cannot slide.
        ("Rodas4", 3e-4, [1 + 2.16 + 1.08, 2 + 0.66 + 1.08, 1 + 2.16 + 0.72]),
    ],
)
def test_a_level_that_is_data(tmp_path, monkeypatch, alg, above, expected):
    """u starts at 1. It changes by 2e-4 a second below its level and by `above` above it. The
    level is 1e5 times the gain, (-3, 2, -5) until midnight and (3, -2, 5) in the hour after it.
    The second u reaches it after 5000 of the 7200 seconds until midnight.

    The rate is read too, with a factor that adds less than 1e-8.
    """
    write_files(tmp_path)
    document = model()
    (equation,) = document["models"]["M"]["equations"]
    decay = equation["rhs"]["expr"]["args"][0]
    below = op("<", op("index", "u", "i"), op("*", 1e5, op("index", "G", "i")))
    toward = op("ifelse", below, 2e-4, above)
    equation["rhs"]["expr"] = op("+", toward, op("*", 1e-9, decay))
    (tmp_path / "model.esm").write_text(json.dumps(document))
    linear = {"jacobian": "symbolic", "linsolve": "dense_lu"}
    config = {
        "esm_integrator": "0.1.0",
        "model": str(tmp_path / "model.esm"),
        "operators": {"all": {"select": {"components": "M"}}},
        "schedule": {
            "leaf": "all",
            "alg": alg,
            "control": {"reltol": 1e-8, "abstol": 1e-10, "dt_scope": "global"},
            **(linear if alg == "Rodas4" else {}),
        },
        "step": {"dt": 3 * HOUR, "hit": ["forcing_refresh"]},
        "time": {"start": 22 * HOUR, "end": 25 * HOUR},
    }
    directory, data = plan_of(tmp_path, config), DataOptions(model=tmp_path / "model.esm")
    spec = load_plan(directory, data=data).spec
    (operator,) = spec.problem.operators.values()
    names = [buffer.name for buffer in spec.problem.forcing]
    assert operator.surfaces.buffers == {names.index("M.G")}
    own = (operator.right_hand_side, operator.jacobian, operator.time_derivative)
    for document in filter(None, own):
        shifted = operator.switches.shifted.get(document.path)
        assert shifted is None or shifted.forcing == document.forcing
    result = run(spec)
    assert result.succeeded
    np.testing.assert_allclose(result.final_state, expected, atol=1e-6)
    # The run is cut into epochs just as that of a plan that is not searched for surfaces.
    monkeypatch.setattr(plan_problem, "_sites", lambda files, names: (Sites(), {}))
    (plain,) = load_plan(directory, data=data).spec.problem.operators.values()
    assert plain.switches is None
    assert plain.buffers == operator.buffers == {0, 1}


def test_a_state_that_starts_from_data(tmp_path, monkeypatch):
    """Data that only an initial value reads is sampled once, and gives no epochs."""
    t0 = 22 * HOUR
    plan = planned(tmp_path, (t0, t0 + 3 * HOUR), initial="G")
    (tmp_path / "gain_20160102.nc").unlink()
    reads = []
    read = _Records.__call__

    def counted(self, number):
        if self.provider.records_per_sample == 1:
            reads.append(number)
        return read(self, number)

    monkeypatch.setattr(_Records, "__call__", counted)
    spec = load_plan(plan, data=DataOptions(model=tmp_path / "model.esm")).spec
    np.testing.assert_array_equal(spec.problem.u0, gain(11))
    result = run(spec)
    np.testing.assert_array_equal(result.states[0], gain(11))
    assert result.succeeded
    assert reads == [0]


def test_the_toy_that_starts_from_data(tmp_path):
    """Its rate changes, and its states start from constant data. The tolerance is that of the
    conformance cases of the same model."""
    conformance = Path(__file__).parents[2] / "tests" / "conformance"
    cases = json.loads((conformance / "m2" / "cases.json").read_text())["cases"]
    case = next(case for case in cases if case["id"] == "m2.data_decay.tsit5")
    toy = conformance / "toys" / "data_decay_ic.esm"
    t0, tf = case["tspan"]
    config = {**case["run_config"], "model": str(toy), "time": {"start": t0, "end": tf}}
    spec = load_plan(plan_of(tmp_path, config), data=DataOptions(model=toy)).spec
    result = run(replace(spec, output_times=np.array(case["saveat"], float)))
    exact = json.loads((conformance / "m2" / "reference" / "data_decay_ic.json").read_text())
    np.testing.assert_array_equal(result.times, exact["t"])
    np.testing.assert_array_equal(result.states[0], exact["u"][0])
    np.testing.assert_allclose(result.states, exact["u"], rtol=1e-6)


def test_a_file_that_is_missing_at_the_end(tmp_path):
    """The run does not start. Its end is the first record of the missing file."""
    with pytest.raises(ConfigError, match=r"'M\.F' from source 'Rate' at t = 86400\.0"):
        loaded(tmp_path, (22 * HOUR, 24 * HOUR), days=1)


def test_a_file_that_is_missing_in_the_middle(tmp_path):
    """The run ends before the step that needs its first record. EarthSciIO repeats the record of
    23:00 in place of its successor in the missing file, so that hour can still be run."""
    spec = loaded(tmp_path, (22 * HOUR, 49 * HOUR), step=HOUR)
    (tmp_path / "rate_20160102.nc").unlink()
    result = run(spec)
    assert result.retcode == "Failure"
    assert "'M.F' from source 'Rate' at t = 86400.0" in result.failure.message
    assert result.final_time == 23 * HOUR


def test_a_split_explicit_step_that_reads_data(tmp_path):
    """`v` takes the small steps, and reads the rate and an observed that is held during a stage.
    `u` is that of the other plans, and `w` has the end of a stage at which a map reads the data.

    The plain steps read the rate of each call's own time, which is continuous, and the gain of
    the step's start. The result is that of a few hundred operations a step on numbers near 1.
    """
    t0, tf, step = 22 * HOUR, 25 * HOUR, 0.5 * HOUR
    write_files(tmp_path)
    document = model()
    whole = document["models"]["M"]

    def over_x(expression):
        return op("faq", output_idx=["i"], ranges={"i": [1, CELLS]}, expr=expression)

    def at(name, *first):
        return op("index", name, *first, "i")

    for name in ("v", "w"):
        whole["variables"][name] = {"type": "unknown", "shape": ["x"], "default": 1.0}
    for name in ("damping", "seen"):
        whole["variables"][name] = {"type": "unknown", "shape": ["x"]}
    hours = op("/", "t", "hour")
    weight = op("-", hours, op("floor", hours))
    blended = op("+", at("F", 1), op("*", weight, op("-", at("F", 2), at("F", 1))))
    pulled = op("*", -1, at("damping"), at("v"))
    whole["equations"] += [
        {
            "lhs": op("D", "v", wrt="t"),
            "rhs": over_x(op("+", pulled, op("*", 0.5, blended, at("u")))),
        },
        {"lhs": op("D", "w", wrt="t"), "rhs": over_x(op("*", 1e-5, at("w")))},
        {"lhs": "damping", "rhs": over_x(op("*", blended, at("u")))},
        {"lhs": "seen", "rhs": over_x(op("+", op("*", 1e4, blended), op("*", 1e4, at("G"))))},
    ]
    (tmp_path / "model.esm").write_text(json.dumps(document))
    config = {
        "esm_integrator": "0.1.0",
        "model": str(tmp_path / "model.esm"),
        "axes": {"horizontal": ["x"]},
        "operators": {
            "slow": {"select": {"variables": ["M.u", "M.w"]}},
            "fast": {"select": {"variables": ["M.v"]}},
            "see": {"map": {"M.w": "M.seen"}},
        },
        "schedule": {
            "split_explicit": {
                "alg": "WRF_RK3",
                "substeps": 4,
                "fast_alg": {"forward_backward": {"vertical": "implicit", "epssm": 0.1}},
                "slow": "slow",
                "fast": ["fast"],
                "hold": ["M.damping"],
                "stage_map": ["see"],
            }
        },
        "step": {"dt": step, "hit": ["forcing_refresh", "output"]},
        "time": {"start": t0, "end": tf},
    }
    plan = load_plan(plan_of(tmp_path, config), data=DataOptions(model=tmp_path / "model.esm"))
    result = run(plan)
    assert result.retcode == "Success"

    start = [t0]
    u, v, w = (np.arange(CELLS) + CELLS * i for i in range(3))

    def rate_of(t):
        hour = int(np.floor(t / HOUR))
        return rate(hour) + (t / HOUR - hour) * (rate(hour + 1) - rate(hour))

    def gain_of():
        return gain(int(start[0] // (2 * HOUR)))

    class See:
        writes, param_writes = w, np.zeros(0, int)

        def apply(self, y, p, t, dt, forcing):
            return MapEvaluation(1e4 * rate_of(t) + 1e4 * gain_of(), np.zeros(0), None, None)

    observeds = {"M.damping": lambda xp, y, p, t, o: rate_of(t) * y[u]}
    problem = Problem(
        name="plain",
        layout=StateLayout.of(dict.fromkeys(("M.u", "M.v", "M.w"), (CELLS,))),
        u0=np.ones(3 * CELLS),
        param_names=(),
        p=np.zeros(0),
        tspan=(t0, tf),
        operators={
            "slow": Term(
                "slow",
                np.concatenate([u, w]),
                lambda xp, y, p, t, o: xp.concatenate(
                    [-0.8 * rate_of(t) * y[u] + gain_of(), 1e-5 * y[w]]
                ),
            ),
            "fast": Term(
                "fast",
                v,
                lambda xp, y, p, t, o: 0.5 * rate_of(t) * y[u] - o("M.damping") * y[v],
                None,
                observeds,
                ("M.damping",),
            ),
        },
        maps={"see": See()},
    )
    plain, y = PlainSplit(plan.spec.config.schedule, problem), problem.u0
    for t in np.arange(t0, tf, step):
        start[0] = t
        y = plain.step(y, t, t + step)
    np.testing.assert_allclose(result.final_state, y, rtol=1e-12)


@pytest.mark.parametrize("method", ["newton", "picard"])
def test_a_solve_that_reads_data(method, tmp_path):
    """`z` follows `u` by an equation whose coefficient, right side and bound read the data. The
    bound and the right side read no unknown, so a document of their own computes them once.

    A solve and the leaf after it take the records of the start of the macro step.
    """
    t0, tf, step = 22 * HOUR, 26 * HOUR, 0.5 * HOUR
    write_files(tmp_path)
    document = {**model(), "esm": "2.1.0"}  # the first with bounds
    whole = document["models"]["M"]

    def over_x(expression):
        return op("faq", output_idx=["i"], ranges={"i": [1, CELLS]}, expr=expression)

    def at(name, *first):
        return op("index", name, *first, "i")

    def large(expression):
        return op("*", 1e4, expression)

    hours = op("/", "t", "hour")
    weight = op("-", hours, op("floor", hours))
    blended = op("+", at("F", 1), op("*", weight, op("-", at("F", 2), at("F", 1))))
    unknown = {"type": "unknown", "shape": ["x"]}
    bound = {"ub": "cap"} if method == "newton" else {}
    whole["variables"] |= {
        "z": {**unknown, "default": 0.0, **bound},
        "slope": unknown,
        "pushed": unknown,
        "cap": unknown,
    }
    tendency = whole["equations"][0]["rhs"]
    tendency["expr"] = op("+", tendency["expr"], op("*", 1e-5, at("z")))
    whole["equations"] += [
        {"lhs": over_x(op("-", op("*", at("slope"), at("z")), at("pushed"))), "rhs": 0.0},
        {
            "lhs": "slope",
            "rhs": over_x(op("+", large(blended), op("*", 0.05, op("*", at("z"), at("z"))))),
        },
        {
            "lhs": "pushed",
            "rhs": over_x(op("+", op("*", large(blended), at("u")), large(at("G")))),
        },
        {"lhs": "cap", "rhs": over_x(op("+", 0.8, large(at("G"))))},
    ]
    (tmp_path / "model.esm").write_text(json.dumps(document))
    solve = {
        "id": "balance",
        "solve": "balance",
        "unknowns": ["M.z"],
        "method": {
            method: {"freeze": ["M.slope"]} if method == "picard" else {},
            "converged": {"residual": 1e-14},
            "maxiter": 60,
        },
    }
    config = {
        "esm_integrator": "0.1.0",
        "model": str(tmp_path / "model.esm"),
        "passes": {"solve_invariants": True},
        "operators": {
            "decay": {"select": {"locality": "pointwise"}},
            "balance": {"select": {"terms": ["M.residual[1]"]}},
        },
        "schedule": {
            "sequence": [solve, {"id": "main", "leaf": "decay", "alg": "SSPRK33", "dt": "step"}]
        },
        "step": {"dt": step, "hit": ["forcing_refresh", "output"]},
        "time": {"start": t0, "end": tf},
    }
    plan = load_plan(
        plan_of(tmp_path, config),
        data=DataOptions(model=tmp_path / "model.esm"),
        options=RunOptions(history=True),
    )
    problem = plan.spec.problem
    equations = problem.algebraic["balance"]
    assert equations.invariant is not None
    names = [buffer.name for buffer in problem.forcing]
    parts = [problem.operators["balance"], *equations.evaluated]
    assert {names[i] for part in parts for i in part.buffers} == {"M.F", "M.G"}
    result = run(plan)
    assert result.succeeded, result.failure

    def rate_of(t):
        hour = int(np.floor(t / HOUR))
        return rate(hour) + (t / HOUR - hour) * (rate(hour + 1) - rate(hour))

    u, z, bounded = np.ones(CELLS), np.zeros(CELLS), []
    for k in range(round((tf - t0) / step)):
        t = t0 + k * step
        now, added = 1e4 * rate_of(t), gain(int(t // (2 * HOUR)))
        for _ in range(60):
            # The unbounded root of a rising function is cut off at the bound.
            z = z + (now * u + 1e4 * added - (now + 0.05 * z * z) * z) / (now + 0.15 * z * z)
        if method == "newton":
            bounded += (z > 0.8 + 1e4 * added).tolist()
            z = np.minimum(z, 0.8 + 1e4 * added)

        def slope(t, u, z=z, added=added):
            return -0.8 * rate_of(t) * u + added + 1e-5 * z

        first = u + step * slope(t, u)
        second = 0.75 * u + 0.25 * (first + step * slope(t + step, first))
        u = u / 3 + 2 / 3 * (second + step * slope(t + step / 2, second))
    np.testing.assert_allclose(result.final_state, np.concatenate([u, z]), rtol=1e-12)
    assert set(bounded) == ({True, False} if method == "newton" else set())
    again = replay(plan, result.tape)
    assert again.tape == result.tape
    np.testing.assert_allclose(again.states, result.states, rtol=1e-13)


def test_a_bound_that_is_data_itself(tmp_path):
    """The plan's documents have a default for the parameter, which must not pass for its value."""
    document = {**model(), "esm": "2.1.0"}
    whole = document["models"]["M"]
    unknown = op("index", "z", "i")
    whole["variables"]["z"] = {"type": "unknown", "shape": ["x"], "default": 0.0, "ub": "G"}
    cells = {"output_idx": ["i"], "ranges": {"i": [1, CELLS]}}
    whole["equations"].append({"lhs": op("faq", **cells, expr=op("-", unknown, 1.0)), "rhs": 0.0})
    write_files(tmp_path)
    (tmp_path / "model.esm").write_text(json.dumps(document))
    method = {"newton": {}, "converged": {"residual": 1e-12}, "maxiter": 9}
    config = {
        "esm_integrator": "0.1.0",
        "model": str(tmp_path / "model.esm"),
        "operators": {
            "decay": {"select": {"locality": "pointwise"}},
            "balance": {"select": {"terms": ["M.residual[1]"]}},
        },
        "schedule": {
            "sequence": [
                {"leaf": "decay", "alg": "SSPRK33", "dt": "step"},
                {"id": "balance", "solve": "balance", "unknowns": ["M.z"], "method": method},
            ]
        },
        "step": {"dt": HOUR, "hit": ["forcing_refresh"]},
        "time": {"start": 0.0, "end": 3 * HOUR},
    }
    plan = plan_of(tmp_path, config)
    with pytest.raises(UnsupportedError, match=r"a bound or a scale that is .*M\.G") as error:
        load_plan(plan, data=DataOptions(model=tmp_path / "model.esm"))
    assert error.value.node == "balance"


@pytest.mark.parametrize("nodes", ["leaf", "every"])
def test_a_step_limit_that_reads_data(nodes, tmp_path):
    """Only the limit reads the gain, whose changes are stops all the same. Each macro step has
    the limit of the record at its start: 700 s or 1300 s, from gains of 3e-5 and -3e-5.

    An `every` node may catch up across a change when the plan says that the operator of its
    leaf reads none of the data.
    """
    t0, tf = 21 * HOUR, 25 * HOUR
    write_files(tmp_path)
    document = model()
    whole = document["models"]["M"]
    whole["variables"]["most"] = {"type": "unknown"}
    whole["variables"]["v"] = {"type": "unknown", "default": 1.0}
    decay = whole["equations"][0]["rhs"]
    decay["expr"] = decay["expr"]["args"][0]
    whole["equations"] += [
        {"lhs": "most", "rhs": op("-", 1000.0, op("*", 1e7, op("index", "G", 1)))},
        {"lhs": op("D", "v", wrt="t"), "rhs": op("*", -1e-5, "v")},
    ]
    (tmp_path / "model.esm").write_text(json.dumps(document))
    main = {"id": "main", "leaf": "u", "alg": "SSPRK33", "dt": "step"}
    slow = {"id": "slow", "leaf": "v", "alg": "SSPRK33", "dt": "step"}
    schedule = {"leaf": slow, "every": {"every": slow, "period": 1.5 * HOUR}}[nodes]
    config = {
        "esm_integrator": "0.1.0",
        "model": str(tmp_path / "model.esm"),
        "operators": {name: {"select": {"variables": [f"M.{name}"]}} for name in ("u", "v")},
        "schedule": {"sequence": [main, schedule]},
        "step": {"limits": ["M.most"], "hit": ["forcing_refresh"]},
        "time": {"start": t0, "end": tf},
    }
    plan = load_plan(
        plan_of(tmp_path, config),
        data=DataOptions(model=tmp_path / "model.esm"),
        options=RunOptions(history=True),
    )
    np.testing.assert_array_equal(plan.spec.forcing_times, HOUR * np.arange(22, 26))
    result = run(plan)
    assert result.succeeded
    macro = [record for record in result.tape.records if isinstance(record, MacroRecord)]
    # Firings are stops too, and the limit is asked for again after each.
    firings = {1.5 * HOUR * k for k in range(20)} if nodes == "every" else set()
    stops = sorted({*(HOUR * np.arange(22, 26)), *(t for t in firings if t0 < t < tf)})
    t, expected = t0, []
    while t < tf:
        limit = 1000.0 - 1e7 * gain(int(t // (2 * HOUR)))[0]
        stop = next(each for each in stops if each > t)
        h = min(limit, stop - t)
        expected.append((t, h))
        t = stop if h >= stop - t - 1e-6 else t + h
    np.testing.assert_allclose([(r.t, r.dt) for r in macro], expected, rtol=1e-12)
    np.testing.assert_array_equal(replay(plan, result.tape).states, result.states)


def test_a_cadence_that_is_not_that_of_the_source(tmp_path):
    plan = planned(tmp_path, (0.0, HOUR))
    path = plan / "plan.json"
    raw = json.loads(path.read_text())
    raw["forcing"]["M.G"]["cadence"] = "const"
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match=r"the cadence of 'M\.G' is 'const'"):
        load_plan(plan, data=DataOptions(model=tmp_path / "model.esm"))


@pytest.mark.parametrize("over", ["final", "time"])
@pytest.mark.parametrize("alg", ["Tsit5", "Rodas4", "TRBDF2"])
def test_the_gradient_of_a_run_whose_data_changes(alg, over, tmp_path):
    """The steps land on two changes of the rate and one of the source, so the products of a
    stage must read the records that its right-hand side read.

    The run is linear in the state and smooth in the parameter: the bounds are those of the
    dot-product identity and of central differences in spec/adjoint.md §7.1 and §7.2.
    """
    leaf = {"alg": alg}
    if alg != "Tsit5":
        leaf |= {"linsolve": {"block_lu": {}}, "jacobian": "symbolic"}
    wanted = {"functional": {"sum": "M.u", "over": over}, "wrt": ["u0", "params:M.q"]}
    tspan = (22 * HOUR - 1200.0, 23 * HOUR + 1200.0)
    spec = loaded(tmp_path, tspan, leaf=leaf, adjoint=wanted)
    assert spec.forcing_times.tolist() == [22 * HOUR, 23 * HOUR]
    operator = spec.problem.operators["all"]
    products = [each.document for each in operator.products.values()]
    # Tsit5 forms no Jacobian, so its product with the transposed one has a document.
    assert ("vjp_u" in operator.products) == (operator.whole_jacobian is None) == (alg == "Tsit5")
    if operator.whole_jacobian is not None:
        products.append(operator.whole_jacobian)
    assert {i for document in products for i in document.forcing} <= operator.buffers

    made = gradient(spec)
    mismatch = dot_product_mismatch(spec, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12
    error = finite_difference_error(spec, made, (1e-3, 1e-4, 1e-5))
    assert error.smallest <= 1e-6, error


def test_the_gradient_by_data_is_refused(tmp_path):
    wanted = {"functional": {"sum": "M.u", "over": "final"}, "wrt": ["forcing:M.G"]}
    with pytest.raises(UnsupportedError, match=r"with respect to 'forcing:M\.G'"):
        gradient(loaded(tmp_path, (0.0, HOUR), adjoint=wanted))


def test_the_gradient_of_a_plan_that_was_made_without_one_is_refused(tmp_path):
    spec = differentiating(loaded(tmp_path, (0.0, HOUR)), "M.u")
    with pytest.raises(UnsupportedError, match="the adjoint of operator 'all', which has no vjp_u"):
        gradient(spec)
