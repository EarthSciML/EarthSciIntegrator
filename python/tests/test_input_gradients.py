"""Gradients with respect to array parameters, to data, and through the initial state.

The references are exact solutions, or plain NumPy steps, whose derivatives are taken with a
complex step: it has no difference of nearby numbers, so they are exact to rounding.
"""

import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import zarr

from differentiated_plans import FIXTURES, fixture_config, make_plan
from earthsci_integrator import (
    ConfigError,
    DataOptions,
    UnsupportedError,
    gradient,
    load_plan,
)
from earthsci_integrator.adjoint.data import DataGradient
from earthsci_integrator.adjoint.stores import GradientStores, StoredData
from earthsci_integrator.conformance.adjoint_checks import dot_product_mismatch
from earthsci_integrator.forcing import DataBuffer
from earthsci_integrator.host.forcing import DeviceForcing
from earthsci_integrator.operators.interface import DataWindow
from earthsci_integrator.program.segment import compiler_options
from earthsci_integrator.schedule import GradientOutput, MapNode, SequenceNode
from planner import needs_compiler, needs_planner

pytestmark = needs_compiler


def golden(name, *wrt, every=None):
    """Return a golden plan with the adjoint of its run configuration, or of other inputs."""
    path = FIXTURES / f"{name}.run.json"
    config = json.loads(path.read_text())
    wanted = {**config["adjoint"], **({"wrt": list(wrt)} if wrt else {})}
    if every is not None:
        wanted["checkpoint"] = {"every": every}
    data = DataOptions(model=(path.parent / config["model"]).resolve())
    return load_plan(FIXTURES / f"{name}.golden", adjoint=wanted, data=data)


def assert_identity(plan, made):
    """Check the dot-product identity at the bound of spec/adjoint.md §7.1."""
    mismatch = dot_product_mismatch(plan.spec, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12


def derivatives(value, x):
    """Return the gradient of an analytic function by complex steps."""
    x = np.asarray(x, complex)
    steps = 1e-30 * np.eye(x.size).reshape(x.size, *x.shape)
    return np.array([value(x + 1j * step).imag / 1e-30 for step in steps]).reshape(x.shape)


def records_of(plan, name):
    """Return the values of the first of the two records that each epoch has, by time."""
    buffer = next(b for b in plan.spec.problem.forcing if b.name == name)
    return np.array(
        [np.reshape(buffer.value(i), (2, -1), order="F")[0] for i in range(buffer.times.size)]
        + [np.reshape(buffer.value(buffer.times.size - 1), (2, -1), order="F")[1]]
    )


def of_records(made, name):
    return np.array([record.values.ravel(order="F") for record in made.forcing[name]])


# Array parameters

CELLS = 1 + 0.25 * np.arange(4)


def test_an_array_parameter():
    """The box gains e s_i g_i and loses k u_i, whose solution is closed. The control's relative
    tolerance is 1e-10."""
    plan = golden("field_source/auto")
    made = gradient(plan)
    names, p = plan.spec.problem.param_names, plan.spec.problem.p
    k, e = (p[names.index(f"Box.{name}")] for name in "ke")
    decay = np.exp(-2 * k)
    gained = e * CELLS * (1 - decay) / k
    s = [names.index(f"Box.s[{i}]") for i in range(1, 5)]
    np.testing.assert_allclose(made.u0, decay, rtol=1e-8)
    np.testing.assert_allclose(made.p[s], gained, rtol=1e-8)
    np.testing.assert_allclose(made.p[names.index("Box.e")], gained @ p[s] / e, rtol=1e-8)
    assert_identity(plan, made)


def test_an_array_that_is_not_asked_for_has_no_derivative():
    whole, part = gradient(golden("field_source/auto")), golden("field_source/auto", "fields:*")
    made = gradient(part)
    fields = [name.startswith("Box.s[") for name in part.spec.problem.param_names]
    assert made.u0 is None and sum(fields) == 4
    np.testing.assert_array_equal(np.isfinite(made.p), fields)
    np.testing.assert_allclose(made.p[fields], whole.p[fields], rtol=1e-12)
    # Without the pattern, the array is a constant and not among the parameters.
    alone = golden("field_source/auto", "u0", "params:*")
    assert "Box.s[1]" not in alone.spec.problem.param_names


def test_a_name_among_arrays_that_does_not_match():
    with pytest.raises(ConfigError, match=r"'fields:Box\.z' matches no array parameter"):
        gradient(golden("field_source/auto", "u0", "fields:Box.z"))
    # A scalar parameter is not a field, and a field is not one of the scalar parameters.
    with pytest.raises(ConfigError, match=r"'fields:Box\.k' matches no array parameter"):
        gradient(golden("field_source/auto", "fields:Box.k"))
    with pytest.raises(ConfigError, match=r"'params:Box\.s' matches no parameter"):
        gradient(golden("field_source/auto", "params:Box.s"))


# Data and the initial state

HOURS = np.array([0.125, 0.875, 1.0, 0.875, 0.125]) * 3600
"""The integral of the hourly rate, interpolated in time, has these weights of its records: the
run goes from half an hour after the first record to half an hour before the last."""


def test_every_input_of_the_initial_state():
    """u' = -s F(t) u with u(0) = c s + g + 1e4 F_1. The relative tolerance is 1e-8."""
    plan = golden("initial_condition/auto")
    made = gradient(plan)
    problem = plan.spec.problem
    c = problem.p[problem.param_names.index("Decay.c")]
    g = np.array([problem.p[problem.param_names.index(f"Decay.g[{i}]")] for i in (1, 2, 3)])
    s = next(b for b in problem.forcing if b.name == "Decay.s").value(0)
    rates = records_of(plan, "Decay.F_k")

    def value(c, g, s, rates):
        return np.sum((c * s + g + 1e4 * rates[0]) * np.exp(-s * (HOURS @ rates)))

    def close(actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    of = {name: made.p[i] for i, name in enumerate(problem.param_names)}
    close(made.functional, value(c, g, s, rates))
    close(made.u0, np.exp(-s * (HOURS @ rates)))
    close(of["Decay.c"], derivatives(lambda c: value(c[0], g, s, rates), [c])[0])
    close([of[f"Decay.g[{i}]"] for i in (1, 2, 3)], derivatives(lambda g: value(c, g, s, rates), g))
    close(of_records(made, "Decay.s")[0], derivatives(lambda s: value(c, g, s, rates), s))
    close(of_records(made, "Decay.F_k"), derivatives(lambda rates: value(c, g, s, rates), rates))
    assert np.isnan(of["Decay.dtrec"])
    assert [r.time for r in made.forcing["Decay.F_k"]] == [79200.0 + 3600 * i for i in range(5)]
    assert_identity(plan, made)


@needs_planner
def test_data_that_only_the_initial_state_document_reads(tmp_path):
    """u' = -k u with u(0) = s, where s is data. The document of the operator holds s as a
    constant, and the run starts from the document of the initial state."""
    config = fixture_config("initial_state/data")
    config["schedule"]["control"] = {"dt_scope": "global"}
    config["adjoint"] = {
        "functional": {"sum": "Store.u", "over": "final"},
        "wrt": ["u0", "forcing:Store.s"],
    }
    plan = load_plan(
        make_plan(tmp_path, config),
        data=DataOptions(model=config["model"]),
        adjoint=config["adjoint"],
    )
    made = gradient(plan)
    start = np.array([1.0, 1.25, 1.5])
    np.testing.assert_array_equal(plan.spec.problem.u0[:3], start)
    # The equation is linear, so u shrinks by one factor, up to rounding.
    factor = made.functional / start.sum()
    assert 0 < factor < 1
    np.testing.assert_allclose(made.u0, np.repeat([factor, 0.0], [3, 6]), rtol=1e-13)
    np.testing.assert_allclose(of_records(made, "Store.s")[0], np.full(3, factor), rtol=1e-13)
    assert_identity(plan, made)


@pytest.mark.parametrize("rounding", ["fast", "reproducible"])
def test_every_program_of_the_gradient_is_compiled_with_the_rounding(monkeypatch, rounding):
    """Those of the run, its replay, the reverse of its steps and that of the initial state."""
    asked, original = [], jax.stages.Lowered.compile

    def compiled(self, compiler_options=None):
        asked.append(compiler_options or {})
        return original(self, compiler_options)

    monkeypatch.setattr(jax.stages.Lowered, "compile", compiled)
    spec = golden("initial_condition/auto").spec
    asked.clear()
    made = gradient(replace(spec, options=replace(spec.options, rounding=rounding)))
    assert made.run.rounding == rounding
    assert asked == [compiler_options(jax.default_backend(), rounding)] * 4


def test_from_a_given_state_the_inputs_act_through_the_steps_alone():
    """spec/adjoint.md §6.2: the term of the initial equations is only that of a planned start."""
    plan = golden("initial_condition/auto")
    problem = plan.spec.problem
    made = gradient(plan, u0=2 * problem.u0)
    s = next(b for b in problem.forcing if b.name == "Decay.s").value(0)
    rates = records_of(plan, "Decay.F_k")

    def value(s, rates):
        return np.sum(2 * problem.u0 * np.exp(-s * (HOURS @ rates)))

    asked = np.isfinite(made.p)
    assert asked.sum() == 4 and not made.p[asked].any()
    np.testing.assert_allclose(
        of_records(made, "Decay.s")[0], derivatives(lambda s: value(s, rates), s), rtol=1e-6
    )
    np.testing.assert_allclose(
        of_records(made, "Decay.F_k"), derivatives(lambda r: value(s, r), rates), rtol=1e-6
    )


def test_an_array_that_only_the_initial_state_reads():
    whole = gradient(golden("initial_condition/auto"))
    part = golden("initial_condition/fields_only")
    made = gradient(part)
    assert not made.forcing
    fields = [name.startswith("Decay.g[") for name in part.spec.problem.param_names]
    np.testing.assert_array_equal(np.isfinite(made.p), fields)
    # The initial value of each cell has the coefficient one.
    np.testing.assert_allclose(made.p[fields], whole.u0, rtol=1e-12)


# Windows of the data that the operators read, over several epochs

READ = {"a": [2, 3, 4], "b": [9, 10, 11], "c": [11, 0, 1]}
"""The cells of the grid whose data each of three decays reads."""


def step_of(name):
    """Return a plain linearized step of three decays, all of whose rates are at its start."""

    def coupled(a, h, rate, b, c):
        return (a + h * 0.1 * (b + c)) / (1 + h * rate["a"])

    def implicit(u, h, rate):
        b, c = (u[key] / (1 + h * rate[key]) for key in "bc")
        return {"a": coupled(u["a"], h, rate, b, c), "b": b, "c": c}

    def mixed(u, h, rate):
        """Decay c is explicit, and the implicit part has the state after it."""
        b, c = u["b"] / (1 + h * rate["b"]), u["c"] * (1 - h * rate["c"])
        return {"a": coupled(u["a"], h, rate, b, c), "b": b, "c": c}

    return {"backward_euler_linearized": implicit, "imex_linearized": mixed}[name]


def plain_box(name, u0, records):
    """Return the sum of a after three hours in steps of 900 s."""
    u = dict(zip("abc", u0.reshape(3, 3), strict=True))

    def rates(i):
        hour, share = divmod(i, 4)
        now = records[hour] + share / 4 * (records[hour + 1] - records[hour])
        return {key: now[cells] for key, cells in READ.items()}

    for i in range(12):
        u = step_of(name)(u, 900.0, rates(i))
    return np.sum(u["a"])


def exact_box(u0, records):
    """The same at the exact solution, whose integral over time has 8 Gauss points an hour."""
    a, b, c = u0.reshape(3, 3)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    nodes, weights = (nodes + 1) / 2, weights / 2

    def until(cells, hour, x):
        """Return the integral of the rate from the start."""
        rate = records[:, cells]
        whole = 1800 * np.sum(rate[:hour] + rate[1 : hour + 1], axis=0)
        return whole + 3600 * (x * rate[hour] + x**2 / 2 * (rate[hour + 1] - rate[hour]))

    total = a
    for hour in range(3):
        for x, weight in zip(nodes, weights, strict=True):
            other = b * np.exp(-until(READ["b"], hour, x)) + c * np.exp(-until(READ["c"], hour, x))
            total = total + 3600 * weight * 0.1 * other * np.exp(until(READ["a"], hour, x))
    return np.sum(total * np.exp(-until(READ["a"], 2, 1.0)))


@pytest.mark.parametrize(
    "name, rtol",
    [
        ("backward_euler_linearized", 1e-11),
        ("imex_linearized", 1e-11),
        ("tsit5", 1e-6),
        ("rosenbrock", 1e-4),
    ],
)
def test_windows_of_the_data(name, rtol):
    """The fixed steps differ from plain ones by rounding, which the linear systems magnify, and
    the chosen steps from the exact solution by their global error at a relative tolerance of
    1e-8, which is larger for the method of order two."""
    plan = golden(f"forcing_box/{name}")
    made = gradient(plan)
    u0, records = plan.spec.problem.u0, records_of(plan, "Met.F")

    def value(u0, records):
        return exact_box(u0, records) if rtol > 1e-10 else plain_box(name, u0, records)

    np.testing.assert_allclose(made.functional, value(u0, records), rtol=rtol)
    np.testing.assert_allclose(made.u0, derivatives(lambda u: value(u, records), u0), rtol=rtol)
    expected = derivatives(lambda r: value(u0, r), records)
    found = of_records(made, "Met.F")
    assert found.shape[0] in (4, 5) and not found[4:].any()
    np.testing.assert_allclose(found[:4], expected[:4], rtol=rtol, atol=rtol * abs(expected).max())
    assert not found[:, 5:9].any()
    assert_identity(plan, made)


def test_the_records_do_not_depend_on_the_checkpoints(monkeypatch):
    class Boundaries(np.ndarray):
        def __contains__(self, row):
            pytest.fail("a span scanned the forcing boundaries")

    initialize = DeviceForcing.__init__

    def checked(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        self.rows = self.rows.view(Boundaries)

    monkeypatch.setattr(DeviceForcing, "__init__", checked)
    first, second = (
        gradient(golden("forcing_box/imex_linearized", every=every)) for every in (1, 3)
    )
    np.testing.assert_allclose(
        of_records(first, "Met.F"), of_records(second, "Met.F"), rtol=1e-13, atol=1e-9
    )


# Stores of the derivatives by data (spec/run-config.md §7.2)


def with_stores(directory, name, stores):
    """Return a golden plan as the planner writes it for `adjoint.output`, and its stores' path."""
    copied, path = directory / "plan", directory / "gradients"
    shutil.copytree(FIXTURES / f"{name}.golden", copied)
    raw = json.loads((copied / "plan.json").read_text())
    raw["gradient_output"] = {
        "path": str(path),
        "time_units": "seconds since 1970-01-01T00:00:00Z",
        "stores": {
            source: {"path": f"{source}.zarr", "parameters": names}
            for source, names in stores.items()
        },
    }
    (copied / "plan.json").write_text(json.dumps(raw))
    config = json.loads((FIXTURES / f"{name}.run.json").read_text())
    model = (FIXTURES / f"{name}.run.json").parent / config["model"]
    wanted = {**config["adjoint"], "output": {"path": "gradients"}}
    return load_plan(copied, adjoint=wanted, data=DataOptions(model=model.resolve())), path


def test_the_stores_have_what_the_result_would_have(tmp_path):
    stores = {"Rate": ["Decay.F_k"], "Scale": ["Decay.s"]}
    plan, path = with_stores(tmp_path, "initial_condition/auto", stores)
    made, kept = gradient(plan), gradient(golden("initial_condition/auto"))
    assert not made.forcing
    np.testing.assert_array_equal(made.p, kept.p)
    rates, scale = (zarr.open_group(str(path / f"{name}.zarr"), mode="r") for name in stores)
    records = kept.forcing["Decay.F_k"]
    np.testing.assert_array_equal(rates["time"][:], [record.time for record in records])
    assert rates["time"].attrs["units"] == "seconds since 1970-01-01T00:00:00Z"
    np.testing.assert_array_equal(rates["Decay.F_k"][:], [record.values for record in records])
    assert rates["Decay.F_k"].metadata.dimension_names == ("time", "x")
    # The gradient of a parameter without a change in time has no axis of records.
    np.testing.assert_array_equal(scale["Decay.s"][:], kept.forcing["Decay.s"][0].values)
    assert scale["Decay.s"].metadata.dimension_names == ("x",)
    described = {"per_unit_of": "1/s", "records_per_sample": 2, "absent_record_fill": "NaN"}
    assert described.items() <= dict(rates["Decay.F_k"].attrs).items()
    # A second gradient would write over the first.
    with pytest.raises(ConfigError, match=r"the store .*Rate\.zarr exists"):
        gradient(plan)


def store_of(path, **data):
    output = GradientOutput(path=str(path), time_units="seconds", stores={"S.zarr": tuple(data)})
    return GradientStores(output, data)


def stored(name, times, length):
    window = DataWindow(
        name=name, buffer=0, declared=(length,), offset=(0,), shape=(length,), axes=("x",)
    )
    return StoredData(window=window, records_per_sample=1, units="1", times=times)


def test_streaming_keeps_only_active_records(tmp_path):
    reads = []

    def times(number):
        reads.append(number)
        return float(number), float(number + 1)

    count = 64
    buffer = DataBuffer(
        name="a",
        times=np.arange(count, dtype=float),
        shape=(2,),
        read=lambda i: np.ones(2),
        records_per_sample=2,
        read_record_times=times,
    )
    window = DataWindow(name="a", buffer=0, declared=(2,), offset=(0,), shape=(2,), axes=("t",))
    numbers = np.repeat(np.arange(count), 2)[:, None]
    spec = SimpleNamespace(
        problem=SimpleNamespace(forcing=[buffer]), epochs=SimpleNamespace(values=numbers)
    )
    data = DataGradient(spec, [window])
    assert not data._records["a"]
    output = GradientOutput(path=str(tmp_path), time_units="seconds", stores={"S.zarr": ("a",)})
    data.write_to(output, {"a"})

    class Stack(list):
        def __iter__(self):
            pytest.fail("completion scanned the remaining records")

    data._pending["a"] = Stack(data._pending["a"])
    for epoch in reversed(range(len(numbers))):
        data.add(epoch, np.ones(2) if epoch >= 2 else np.zeros(2))
        data.add(epoch + 1, np.zeros(2))
        data.complete(epoch + 1 if epoch else 0)
        assert len(data._records["a"]) <= 2
    assert not data._records["a"]
    assert reads == list(range(count))
    found = zarr.open_group(str(tmp_path / "S.zarr"), mode="r")
    np.testing.assert_array_equal(found["a"][:], [0, 2, *([4] * (count - 2)), 2])


def test_a_record_waits_for_every_parameter_that_was_given_it(tmp_path):
    class Times(tuple):
        def __contains__(self, time):
            pytest.fail("writing a record scanned the time axis")

    store = store_of(
        tmp_path, a=stored("a", Times((0.0, 1.0)), 2), b=stored("b", Times((0.0, 1.0, 2.0)), 2)
    )
    for time in (2.0, 1.0, 0.0):
        store.write("b", time, np.full(2, 10 + time))
    found = zarr.open_group(str(tmp_path / "S.zarr"), mode="r")
    np.testing.assert_array_equal(found["b"][:, 0], [0, 0, 12])
    for time in (1.0, 0.0):
        store.write("a", time, np.full(2, time))
    store.close()
    np.testing.assert_array_equal(found["b"][:, 0], [10, 11, 12])
    # Only b was given the last record.
    np.testing.assert_array_equal(found["a"][:, 0], [0, 1, np.nan])


def test_an_axis_of_two_lengths_in_a_store_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="the dimension 'x' has two lengths"):
        store_of(tmp_path, a=stored("a", (0.0,), 2), b=stored("b", (0.0,), 3))
    assert not (tmp_path / "S.zarr").exists()


# What is refused


def test_data_that_does_not_match():
    with pytest.raises(ConfigError, match=r"'forcing:Met\.G' matches no data-fed parameter"):
        gradient(golden("forcing_box/tsit5", "forcing:Met.G"))


def test_a_map_in_a_gradient_with_respect_to_data_is_refused():
    """spec/adjoint.md §5.6: a map has products by the state and the parameters alone."""

    class Kept:
        name, writes, reads = "kept", np.arange(1), np.arange(1)
        param_writes = np.arange(0)

        def apply(self, u, p, t, dt, forcing):
            raise AssertionError("the run was started")

        apply_frozen = map_vjp = apply

    spec = golden("forcing_box/tsit5").spec
    root = spec.config.schedule
    children = (*root.children, MapNode(id="kept", operator="kept"))
    spec = replace(
        spec,
        problem=replace(spec.problem, maps={"kept": Kept()}),
        config=replace(spec.config, schedule=SequenceNode(id="root", children=children)),
    )
    with pytest.raises(
        UnsupportedError, match="'kept' in a gradient with respect to data"
    ) as error:
        gradient(spec)
    assert error.value.node == "kept"


def test_observeds_held_during_a_step_are_refused():
    """spec/plan.md §5.4.1: what the held values change with has no derivative."""
    golden = FIXTURES / "held_inputs/split.golden"
    variable = load_plan(golden).spec.problem.layout.variables[0].name
    wanted = {"functional": {"sum": variable, "over": "final"}, "wrt": ["u0"]}
    plan = load_plan(golden, adjoint=wanted)
    with pytest.raises(UnsupportedError, match="the adjoint of observeds held during a step"):
        gradient(plan)


def test_initial_equations_without_their_derivatives_are_refused():
    spec = golden("initial_condition/auto").spec
    spec = replace(spec, problem=replace(spec.problem, initial_state=None))
    with pytest.raises(UnsupportedError, match="which the initial state depends on, without"):
        gradient(spec)


def test_records_of_unknown_times_have_no_gradient():
    data = DataBuffer.of_values("F", [0.0, 1.0], np.zeros((2, 2)), records_per_sample=2)
    with pytest.raises(ConfigError, match=r"'F' .* 2 records in each value, and the times of 1"):
        data.record_times(0)
