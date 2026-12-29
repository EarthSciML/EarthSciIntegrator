"""Runs whose data changes, on the problem of `forced_problem`.

States are compared with a plain NumPy run of the same steps, at a relative tolerance of 1e-13
per step, which is far above the rounding of a step. A step that reads the record before or
after the right one is off by at least 1e-3.
"""

import threading
import warnings
from dataclasses import replace
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plain_control
from agree import assert_agree
from earthsci_integrator import (
    Capacities,
    ConfigError,
    Spans,
    UnsupportedError,
    gradient,
    replay,
    run,
)
from earthsci_integrator.clock import build_clock
from earthsci_integrator.errors import ForcingReadError
from earthsci_integrator.forcing import DataBuffer, Epochs
from earthsci_integrator.host import driver
from earthsci_integrator.host.forcing import DeviceForcing
from earthsci_integrator.operators.interface import DenseLayout, ok
from earthsci_integrator.parts import cut_into_parts
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.forcing import ForcingEpochs
from earthsci_integrator.schedule import Control, EveryNode, LinsolveSpec, MacroStep, StrangNode
from earthsci_integrator.tableau import tableau
from forced_problem import (
    HOUR,
    PlainSlope,
    changes,
    forced_run,
    plain_forced,
    record,
)
from hand_built import EXPLICIT_METHODS, leaf, plain_step
from plain_adjoint import differentiating, differs, with_products
from plain_run import spec_of

RTOL = 1e-13
DENSE = LinsolveSpec(kind="dense_lu")
TSPAN = (0.0, 2.6)
OUTPUTS = (0.4, 0.5, 1.3, 1.9, 2.6)


def at(times, states, outputs):
    """Return the states at some of the times."""
    return states[np.searchsorted(times, outputs)]


def assert_states(result, times, states, outputs):
    np.testing.assert_array_equal(result.times[1:], outputs)
    np.testing.assert_allclose(
        result.states[1:], at(times, states, outputs), rtol=len(times) * RTOL
    )


# The rule for the record that a stage reads


def test_a_stage_at_the_start_of_the_next_epoch():
    now, then, single = jnp.ones(2), jnp.full(2, 5.0), jnp.full(2, 7.0)
    epochs = ForcingEpochs((now, single), (then, None), jnp.float64(82800.0), (single,))
    just_below = np.nextafter(82800.0, 0.0)
    for t, expected in ((82799.0, now), (just_below, then), (82800.0, then)):
        time, (two, one, kept) = epochs.at(jnp.float64(t))
        assert time == (82800.0 if expected is then else t)
        np.testing.assert_array_equal(two, expected)
        np.testing.assert_array_equal(one, single)
        np.testing.assert_array_equal(kept, single)


def test_ros4_extrapolates_with_the_current_records():
    # No stage is at the refresh. The second evaluates the time-dependent rate beyond it.
    node = leaf("root", "forced", alg="KPP_Ros4", linsolve=DENSE)
    spec = forced_run(node, (0.0, HOUR), HOUR)
    rate, gain = spec.problem.forcing
    fixed = DataBuffer.constant("rate", rate.value(0))
    reference = run(replace(spec, problem=replace(spec.problem, forcing=(fixed, gain))))
    result = run(spec)
    assert result.succeeded and reference.succeeded
    np.testing.assert_allclose(result.final_state, reference.final_state, rtol=RTOL)


def test_epochs_are_the_union_of_the_times_of_all_data():
    rate = DataBuffer.of_values("rate", [-1.0, 1.0, 3.0], np.arange(3.0)[:, None])
    gain = DataBuffer.of_values("gain", [0.0, 0.5, 2.0, 4.0], np.arange(4.0)[:, None])
    fixed = DataBuffer.constant("fixed", np.zeros(1))
    epochs = Epochs.of((rate, gain, fixed), (0.25, 3.0))
    np.testing.assert_array_equal(epochs.starts, [0.25, 0.5, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        epochs.values, [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 2, 0], [2, 2, 0]]
    )
    with pytest.raises(ConfigError, match=r"'gain' begins at t = 0\.0, after the start"):
        Epochs.of((gain,), (-0.5, 1.0))


# Runs against plain NumPy


@pytest.mark.parametrize("dt", [0.1, 0.15])
@pytest.mark.parametrize("alg", EXPLICIT_METHODS)
def test_fixed_steps(alg, dt):
    """Data changes at the end of macro steps and inside them, as the macro steps are 1 long."""
    node = leaf("root", "forced", alg=alg, dt=dt)
    result = run(forced_run(node, TSPAN, 1.0, OUTPUTS))
    times, states = plain_forced(alg, dt, [0.0, 1.0, 2.0, 2.6], OUTPUTS)
    assert_states(result, times, states, OUTPUTS)
    assert (result.accepted, result.compilations) == (len(times) - 1, 1)


def test_macro_steps_that_end_where_data_changes():
    """Every macro step is one step, and the data changes only between them."""
    node = leaf("root", "forced", alg="Tsit5")
    result = run(forced_run(node, TSPAN, 0.1, OUTPUTS))
    times, states = plain_forced("Tsit5", "step", [*(0.1 * np.arange(26)), 2.6], OUTPUTS)
    assert_states(result, times, states, OUTPUTS)


def test_a_composite_schedule():
    """The second half of a Strang step ends at the change, and the first does not."""
    problem_node = StrangNode(
        id="root",
        children=(leaf("half", "forced", alg="Heun"), leaf("whole", "forced", alg="BS3")),
    )
    result = run(forced_run(problem_node, TSPAN, 0.1))
    f, u = PlainSlope(), np.array([1.0, 2.0, -1.5])
    bounds = np.array([*(0.1 * np.arange(26)), 2.6])
    for change in changes(TSPAN):  # a boundary that rounding put beside a change is moved to it
        bounds[np.argmin(np.abs(bounds - change))] = change
    for t0, t1 in pairwise(bounds):
        middle = t0 + (t1 - t0) / 2
        for alg, start, end in (("Heun", t0, middle), ("BS3", t0, t1), ("Heun", middle, t1)):
            f.start, f.end = start, end
            u = plain_step(tableau(alg), f, u, start, end - start)[0]
    np.testing.assert_allclose(result.final_state, u, rtol=78 * RTOL)


def plain_adaptive(monkeypatch, alg, stops, **options):
    f = PlainSlope()

    def step(table, slope, u, t, h):
        f.start, f.end = t, min((s for s in stops if abs(s - (t + h)) < 1e-12), default=t + h)
        return plain_step(table, slope, u, t, h)

    monkeypatch.setattr(plain_control, "plain_step", step)
    f.start, f.end = 0.0, np.inf
    return plain_control.plain_adaptive(alg, f, np.array([1.0, 2.0, -1.5]), 0.0, stops, **options)


@pytest.mark.parametrize("macro_dt", [None, 2.6])
@pytest.mark.parametrize("alg", ["BS3", "Tsit5", "RK4", "Heun"])
def test_steps_chosen_from_an_error_estimate(alg, macro_dt, monkeypatch):
    """The steps are those of the plain run too. A short step before a stop has an error estimate
    that is mostly rounding, which the size of the step after it is computed from, so the sizes
    agree to 1e-4 only. The states agree to 1e-11, far below the error of the steps."""
    control = Control(abstol=1e-7, reltol=1e-5)
    node = leaf("root", "forced", alg=alg, dt=None, control=control)
    step = MacroStep(dt=macro_dt, hit=("forcing_refresh",))
    spec = forced_run(node, TSPAN, None, OUTPUTS, step=step, history=True)
    result = run(spec)
    stops = np.union1d(changes(TSPAN), OUTPUTS)
    expected = plain_adaptive(monkeypatch, alg, list(stops), abstol=1e-7, reltol=1e-5)
    ends = np.array([t + h for t, h, _ in expected.steps])
    rows = [int(np.argmin(np.abs(ends - t))) for t in OUTPUTS]
    np.testing.assert_allclose(result.states[1:], np.array(expected.states)[rows], rtol=1e-11)
    assert (result.accepted, result.rejected) == (len(expected.steps), expected.rejected)
    # The slope at the end of a step is not that of the next when the data has changed, so every
    # attempt from there evaluates one more.
    attempts = [1 + rejected for t, _, rejected in expected.steps if t in changes(TSPAN)]
    assert len(attempts) == np.count_nonzero(changes(TSPAN) < TSPAN[1])
    assert result.rhs_calls == expected.rhs + sum(attempts)
    leaves = result.tape.records[::2]
    assert len(leaves) == (1 if macro_dt else result.accepted)
    steps = [step for record in leaves for step in record.steps]
    np.testing.assert_allclose(steps, [step[:2] for step in expected.steps], rtol=1e-4)


@pytest.mark.parametrize("alg", ["Rosenbrock23", "TRBDF2", "BackwardEuler"])
def test_implicit_methods_at_changes(alg):
    """The solution converges to that of an explicit run with small steps, which is tested above.

    It is within two thousand times the tolerance of 1e-7. Reading a wrong record at one stage in
    each epoch would not go away with the tolerance.
    """
    control = Control(abstol=1e-7, reltol=1e-7)
    node = leaf("root", "forced", alg=alg, dt=None, control=control, linsolve=DENSE)
    step = MacroStep(dt=None, hit=("forcing_refresh",))
    result = run(forced_run(node, TSPAN, None, OUTPUTS, step=step))
    assert result.succeeded
    reference = run(forced_run(leaf("root", "forced", alg="Tsit5", dt=0.01), TSPAN, 2.6, OUTPUTS))
    np.testing.assert_allclose(result.states, reference.states, atol=2e-4)


@pytest.mark.parametrize("alg", ["BackwardEuler", "TRBDF2", "Rodas4", "Tsit5"])
def test_a_change_of_nothing_changes_nothing(alg):
    """Data that keeps its value at a change gives the steps of a run that only stops there.

    The second run has an output at each change instead, and is one call per output too. A
    method that remembers its last step, as BackwardEuler does for its error estimate, must
    remember it across a change. The methods that evaluate a slope once more take the same
    steps with it, so everything agrees to rounding: 1e-9 in the sizes, for the reason above.
    """
    control = Control(abstol=1e-6, reltol=1e-4)
    node = leaf("root", "forced", alg=alg, dt=None, control=control, linsolve=DENSE)
    step = MacroStep(dt=1.0, hit=("forcing_refresh", "output"))
    times = np.array([0.0, 0.35, 0.8, 1.45])

    def with_times(times, outputs):
        spec = forced_run(node, (0.0, 2.0), None, outputs, step=step, history=True)
        rate = np.stack([np.ones(3), np.ones(3)])
        data = (
            DataBuffer.of_values("rate", times, [rate] * len(times), records_per_sample=2),
            DataBuffer.of_values("gain", times, [np.ones(3)] * len(times)),
        )
        return run(replace(spec, problem=replace(spec.problem, forcing=data)))

    changing, stopping = with_times(times, [2.0]), with_times(times[:1], [*times[1:], 2.0])
    np.testing.assert_allclose(changing.final_state, stopping.final_state, rtol=1e-11)
    for a, b in zip(changing.tape.records, stopping.tape.records, strict=True):
        assert a.path == b.path
        if hasattr(a, "steps"):
            np.testing.assert_allclose(a.steps, b.steps, rtol=1e-9)
            assert a.rejected == b.rejected


# The program


def test_one_compilation_whatever_the_number_of_epochs(monkeypatch):
    """Neither the traces nor the compiled programs depend on the epochs or the macro steps."""
    counts = []
    for tspan, dt in (((0.0, 1.0), 1.0), ((0.0, 2.6), 0.65), ((0.0, 150.0), 7.5)):
        spec = forced_run(leaf("root", "forced", alg="BS3", dt=0.25), tspan, dt)
        spec = replace(spec, options=replace(spec.options, capacities=Capacities(macro_steps=4)))
        result = run(spec)
        assert result.succeeded
        counts.append((spec.problem.operators["forced"].traces, result.compilations))
    assert counts[0][1] == 1
    assert counts[0] == counts[1] == counts[2]


def test_a_call_moves_nothing_between_the_host_and_the_device(monkeypatch):
    compile_segment = driver.compile_segment
    calls = 0

    def guarded(segment, carry, inputs, **options):
        program = compile_segment(segment, carry, inputs, **options)
        text = program.as_text()
        assert not any(word in text for word in ("infeed", "outfeed", "callback", "send("))

        def call(carry, inputs):
            nonlocal calls
            calls += 1
            with jax.transfer_guard("disallow"):
                return program(carry, inputs)

        return call

    monkeypatch.setattr(driver, "compile_segment", guarded)
    assert run(forced_run(leaf("root", "forced", alg="BS3", dt=0.1), TSPAN, 1.0)).succeeded
    assert calls == changes(TSPAN).size + 1  # one for each epoch


def test_the_leafs_limit_counts_the_whole_invocation():
    """The parts of a macro step share the limit on its steps."""
    for dt, most in ((0.1, 9), (None, 90)):
        control = Control(abstol=1e-7, reltol=1e-5, maxiters=most)
        node = leaf("root", "forced", alg="BS3", dt=dt, control=control)
        result = run(forced_run(node, TSPAN, 2.6, history=True))
        assert (result.retcode, result.failure.macro_step) == ("MaxIters", 0)
        assert (result.accepted, result.final_time) == (0, 0.0)
        assert result.failure.time > HOUR


# Reading


def counted(fails=None, wait=None):
    """Return a `read` for the rate, and the list of what it read."""
    seen = []

    def read(number):
        seen.append(number)
        if wait is not None and number > 0:
            wait.set()
        if number == fails:
            raise OSError("the disk is gone")
        return np.stack([record(number), record(number + 1)])

    return read, seen


def test_every_value_is_read_once_and_ahead():
    read, seen = counted()
    spec = forced_run(leaf("root", "forced", alg="BS3"), TSPAN, 0.1, read=read)
    assert run(spec).succeeded
    assert seen == [0, 1, 2, 3, 4, 5]

    read, seen = counted(wait=(began := threading.Event()))
    spec = forced_run(leaf("root", "forced", alg="BS3"), TSPAN, 0.1, read=read)
    clock = build_clock(spec, build_context(spec))
    forcing = DeviceForcing(spec, clock.macro.bounds)
    made = forcing.of_call(0.0, 0.2)  # a call that ends inside the first epoch
    assert np.isinf(made.start)
    assert began.wait(timeout=60)  # the next epoch is read although nothing has asked for it
    made = forcing.of_call(0.2, forcing.next_change(0.2))
    assert made.start == HOUR
    forcing.close()


@pytest.mark.parametrize(
    "dt, macro_dt, end, reached", [("step", 0.1, 1.4, [0.5, 1.0, 1.2]), (0.1, 1.0, 1.0, [0.5, 1.0])]
)
def test_a_read_that_fails(dt, macro_dt, end, reached):
    """The last stage of the step that ends at t = 1.5 needs the value. The run ends before the
    macro step that has this step, with the state after the one before."""
    read, _ = counted(fails=3)
    node = leaf("root", "forced", alg="BS3", dt=dt)
    result = run(forced_run(node, TSPAN, macro_dt, [0.5, 1.0, 1.2, 2.6], read=read))
    assert result.retcode == "Failure"
    assert "'rate' from the test at t = 1.5: the disk is gone" in result.failure.message
    assert result.final_time == pytest.approx(end, rel=1e-15)
    np.testing.assert_array_equal(result.times, [0.0, *reached])
    macro_steps = round(end / macro_dt)
    assert result.failure.macro_step == macro_steps
    bounds = macro_dt * np.arange(macro_steps + 1)
    times, states = plain_forced("BS3", dt, bounds, reached if dt == 0.1 else ())
    np.testing.assert_allclose(result.final_state, states[-1], rtol=len(times) * RTOL)


def test_start_only_step_finishes_before_a_failed_read():
    read, _ = counted(fails=1)
    node = leaf("root", "forced", alg="ForwardEuler")
    result = run(forced_run(node, TSPAN, 0.1, read=read))
    assert result.retcode == "Failure"
    assert result.final_time == HOUR
    assert result.failure.macro_step == 5
    _, states = plain_forced("ForwardEuler", "step", 0.1 * np.arange(6), ())
    np.testing.assert_allclose(result.final_state, states[-1], rtol=RTOL)


def test_forcing_prepared_once_per_attempt(monkeypatch):
    attempts = []
    prepare = DeviceForcing.of_call

    def counted_call(self, t, end):
        attempts.append((t, end))
        return prepare(self, t, end)

    monkeypatch.setattr(DeviceForcing, "of_call", counted_call)
    read, _ = counted(fails=1)
    node = leaf("root", "forced", alg="BS3")
    result = run(forced_run(node, TSPAN, 0.1, [0.2, 2.6], read=read))
    assert result.retcode == "Failure"
    np.testing.assert_allclose(attempts, [(0, 0.2), (0.2, 0.5), (0.2, 0.4), (0.4, 0.5)])


def test_a_change_of_a_single_record_that_cannot_be_read():
    """No stage before t = 0.7 needs the value, and the first step from there does."""

    def gone(number):
        if number == 1:
            raise OSError("no such file")
        return np.zeros(3)

    spec = forced_run(leaf("root", "forced", alg="BS3"), TSPAN, 0.1)
    rate, gain = spec.problem.forcing
    problem = replace(spec.problem, forcing=(rate, replace(gain, read=gone)))
    result = run(replace(spec, problem=problem))
    assert (result.retcode, result.final_time) == ("Failure", 0.7)
    assert "'gain' from memory at t = 0.7: no such file" in result.failure.message


def test_a_value_of_another_shape():
    spec = forced_run(leaf("root", "forced"), TSPAN, 0.1, read=lambda number: np.ones(2))
    with pytest.raises(ForcingReadError, match=r"the shape \(2,\) and not \(2, 3\)"):
        DeviceForcing(spec, np.array([0.0, 2.6])).of_call(0.0, 0.1)
    assert run(spec).retcode == "Failure"


# Failure, replay and spans


@pytest.mark.parametrize("dt", [0.1, None])
def test_a_fault_after_a_change_inside_a_macro_step(dt):
    """The macro step from 1 to 2 fails after the changes at 1.5 and 1.9, and did not happen.
    The outputs that it reached stay."""
    control = Control(abstol=1e-7, reltol=1e-5)
    node = leaf("root", "forced", alg="BS3", dt=dt, control=control)
    outputs = [0.6, 1.0, 1.2, 1.9]
    failed = run(forced_run(node, TSPAN, 1.0, outputs, last_time=1.95, history=True))
    assert (failed.retcode, failed.failure.macro_step) == ("Failure", 1)
    assert 1.9 <= failed.failure.time <= 1.95
    assert failed.final_time == 1.0
    shorter = run(forced_run(node, (0.0, 1.0), 1.0, [0.6, 1.0], history=True))
    whole = run(forced_run(node, TSPAN, 1.0, outputs))
    np.testing.assert_allclose(failed.states[:3], shorter.states, rtol=100 * RTOL)
    np.testing.assert_allclose(failed.states, whole.states[:5], rtol=100 * RTOL)
    np.testing.assert_array_equal(failed.final_state, failed.states[2])
    np.testing.assert_array_equal(failed.times, [0.0, 0.6, 1.0, 1.2, 1.9])
    assert [record.path for record in failed.tape.records] == ["0/root", "0"]
    assert (failed.accepted, failed.rhs_calls) == (shorter.accepted, shorter.rhs_calls)
    assert [c.macro_index for c in failed.checkpoints] == [0, 1]


@pytest.mark.parametrize("alg", ["Tsit5", "RK4", "Rodas4", "TRBDF2", "BackwardEuler"])
@pytest.mark.parametrize("dt", [0.1, None])
def test_replay_and_spans(alg, dt):
    """The same steps with the same data. A part that chooses its steps is the run's program."""
    control = Control(abstol=1e-5, reltol=1e-3)
    node = leaf("root", "forced", alg=alg, dt=dt, control=control, linsolve=DENSE)
    spec = forced_run(node, TSPAN, 0.8, OUTPUTS, history=True)
    forward = run(spec)
    assert forward.succeeded
    again = replay(spec, forward.tape)
    assert_agree(again.states, forward.states)
    assert again.tape == forward.tape
    for spans, same in (
        (Spans(spec, forward.tape), assert_agree),
        (Spans(spec), np.testing.assert_array_equal),
    ):
        for first in (3, 1, 2, 0):  # the epochs in no order
            made = spans.run(forward.checkpoints[first], 1)
            same(made.final_state, forward.checkpoints[first + 1].u)


def test_record_buffers_that_are_too_small():
    control = Control(abstol=1e-7, reltol=1e-5)
    node = leaf("root", "forced", alg="BS3", dt=None, control=control)
    spec = forced_run(node, TSPAN, 1.3, OUTPUTS, history=True)
    expected = run(spec)
    small = replace(spec.options, capacities=Capacities(accepted_steps=2))
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        result = run(replace(spec, options=small))
    assert result.compilations > 1
    assert any("needs larger record buffers" in str(w.message) for w in raised)
    np.testing.assert_allclose(result.states, expected.states, rtol=100 * RTOL)
    assert result.accepted == expected.accepted


# Gradients


@pytest.mark.parametrize("over", ["final", "saveat", "time"])
@pytest.mark.parametrize("dt, every", [(0.1, 1), (None, 1), (0.1, 3)])
def test_gradients(dt, every, over):
    """Against JAX's derivative of the tape's steps in plain Python, with the right records.

    Both add the same terms in another order, a few hundred of them, so they agree to 1e-12.
    """
    control = Control(abstol=1e-6, reltol=1e-4)
    node = leaf("root", "forced", alg="Tsit5", dt=dt, control=control)
    spec = differentiating(forced_run(node, TSPAN, 0.8, OUTPUTS), "u", over, every=every)
    made = gradient(spec)
    stops = np.union1d(changes(TSPAN), OUTPUTS)
    steps = [step for record in made.run.tape.records[::2] for step in record.steps]

    def functional(u, q):
        f, total = PlainSlope(jnp, q), 0.0
        table = tableau("Tsit5")
        for t, h in steps:
            f.start, f.end = t, min((s for s in stops if abs(s - t - h) < 1e-12), default=t + h)
            stages = []

            def recorded(stage, t, stages=stages):
                stages.append(jnp.sum(stage))
                return f(stage, t)

            u = plain_step(table, recorded, u, t, h)[0]
            if over == "time":
                total += h * sum(b * stage for b, stage in zip(table.b, stages, strict=True))
            elif over == "saveat" and f.end in OUTPUTS:
                total += jnp.sum(u)
        return jnp.sum(u) if over == "final" else total

    value, (by_u, by_q) = jax.value_and_grad(functional, (0, 1))(
        jnp.asarray(spec.problem.u0), jnp.float64(0.8)
    )
    assert made.functional == pytest.approx(float(value), rel=1e-12)
    assert differs(made.u0, by_u) <= 1e-12
    assert differs(made.p, by_q[None]) <= 1e-12


@pytest.mark.parametrize("alg", ["Rosenbrock23", "Rodas4", "TRBDF2", "BackwardEuler"])
def test_gradients_of_implicit_methods(alg):
    """Against differences of runs with the same fixed steps.

    The final state is linear in the initial one, so there a difference of 1 has no truncation
    error. The central difference in `q` has one of 1e-8. The runs solve their stages to about
    1e-9, so 1e-6 is above every error, and far below the effect of one wrong record.
    """
    control = Control(abstol=1e-11, reltol=1e-9)
    node = leaf("root", "forced", alg=alg, dt=0.1, control=control, linsolve=DENSE)
    spec = differentiating(forced_run(node, TSPAN, 0.8, OUTPUTS), "u")
    with_products(spec.problem.operators["forced"])
    made = gradient(spec)

    def final(u0=spec.problem.u0, q=0.8):
        return run(replace(spec, problem=replace(spec.problem, u0=u0, p=np.array([q])))).final_state

    # No state depends on another.
    np.testing.assert_allclose(made.u0, final(spec.problem.u0 + 1.0) - final(), rtol=1e-6)
    by_q = (final(q=0.8 + 1e-4) - final(q=0.8 - 1e-4)).sum() / 2e-4
    np.testing.assert_allclose(made.p, [by_q], rtol=1e-6)


# What is refused


def test_changes_that_are_not_a_stop():
    node = leaf("root", "forced", dt=0.1)
    spec = forced_run(node, TSPAN, 1.0, step=MacroStep(dt=1.0, hit=("output",)))
    with pytest.raises(ConfigError, match=r"'forcing_refresh', because data changes.*rate, gain"):
        run(spec)
    several = StrangNode(id="root", children=(leaf("a", "forced"), leaf("b", "forced")))
    with pytest.raises(ConfigError, match=r"the stop at 0\.5 is not on a boundary"):
        run(forced_run(several, TSPAN, 0.3))


def test_a_node_that_catches_up_across_a_change():
    late = EveryNode(id="late", period=1.0, phase=0.0, hold="none", child=leaf("a", "forced"))
    with pytest.raises(UnsupportedError, match=r"the interval of an every node.*'(late|a)'"):
        run(forced_run(late, TSPAN, 0.1))


# A stage time that rounds to below the start of an epoch


def test_a_stage_that_misses_the_end_of_its_step_by_rounding():
    """A step of 0.1 from 0.7 lands on the change at 0.8, but 0.7 + 0.1 is 0.7999999999999999.

    Its size is the leaf's `dt` and not the distance to the change, which is a little more, and
    with which the sum would be 0.8. The records are 1, 2 and 4, at the times 0, 0.8 and 1.6, and the operator
    returns their blend with the weight t / 0.8 - floor(t / 0.8). The stage at the end of the step
    is due the record at 0.8, which is 2 (spec/operator-interface.md §8.4.1).

    Here the stage gets t = 0.8 and the buffer of the records 2 and 4. The weight is 0 and the
    value 2, exactly.

    By their code, the other runtimes keep the t that was rounded, whose weight is
    0.9999999999999999. Rust's `ForcingTimeline::select` takes any t within the landing tolerance
    of the change to be at it, so the stage gets the records 2 and 4, and its value is 4, the
    record after the right one. Julia's `forcing_key` finds the epoch of t without a tolerance, so
    the stage gets the records 1 and 2, and its value is 2 to the last bits.
    """
    records, change = (1.0, 2.0, 4.0), 0.8

    class Blend:
        name = "blend"
        depends_on_t, linear_in_u = True, True
        writes = reads = np.arange(1)
        layout = DenseLayout(writes)

        def rhs(self, u, p, t, forcing):
            (first, second), hours = forcing[0], t / change
            return ok(jnp.reshape(first + (hours - jnp.floor(hours)) * (second - first), 1))

    data = DataBuffer.of_values(
        "x", [0.0, change], [np.array(pair) for pair in pairwise(records)], records_per_sample=2
    )
    problem = Problem(
        name="rounded",
        layout=StateLayout.of({"u": ()}),
        u0=np.zeros(1),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.7, 0.8),
        operators={"blend": Blend()},
        forcing=(data,),
    )
    t, h = 0.7, 0.1
    assert t + h < change < t + h + 1e-15
    step = MacroStep(dt=h, hit=("forcing_refresh",))
    result = run(
        spec_of(problem, leaf("root", "blend", alg="Heun", dt=h), (t, change), h, step=step)
    )
    np.testing.assert_allclose(result.final_state, h / 2 * (1.875 + 2.0), rtol=1e-14)
    # The value itself, from what the stage is given.
    epochs = ForcingEpochs((np.array([1.0, 2.0]),), (np.array([2.0, 4.0]),), np.float64(change))
    time, buffers = epochs.at(jnp.float64(t + h))
    assert Blend().rhs(None, None, time, buffers).value == 2.0


# The parts of macro steps


def test_parts():
    spec = forced_run(leaf("root", "forced", dt=0.25), TSPAN, 1.0, OUTPUTS)
    context = build_context(spec)
    parts = cut_into_parts(build_clock(spec, context), context)
    np.testing.assert_array_equal(
        parts.clock.macro.bounds, [0.0, 0.5, 0.7, 1.0, 1.5, 1.9, 2.0, 2.5, 2.6]
    )
    np.testing.assert_array_equal(parts.first, [0, 3, 6, 8])
    np.testing.assert_array_equal(parts.rows.ends, [0, 0, 1, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(parts.rows.continues, [0, 1, 1, 0, 1, 1, 0, 1])
    # Steps of 0.25, cut at 0.4, 0.5 and 0.7 in the first macro step.
    np.testing.assert_array_equal(parts.rows.taken[:4], [0, 3, 4, 0])
    # The outputs at 0.4 and 1.3 are samples, and the others states at the end of a part.
    np.testing.assert_array_equal(parts.clock.output_inside, [1, 0, 1, 0, 0])
    np.testing.assert_array_equal(parts.clock.output_steps, [1, 1, 4, 5, 8])
    assert [parts.completed(n) for n in range(9)] == [0, 0, 0, 1, 1, 1, 2, 2, 3]
