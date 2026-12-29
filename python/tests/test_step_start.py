"""What a leaf evaluates once per step: held observeds and frozen operators.

Whole runs are compared with a plain-Python walk of the schedule. Their steps are smooth and
their problems well conditioned, so the states agree to a few units of rounding per step:
1e-12 relative at fixed steps. A leaf that chooses its steps has sizes that follow from error
estimates, sums that almost cancel, so its states and times are compared to 1e-9.
"""

from dataclasses import replace

import numpy as np
import pytest

from earthsci_integrator import ConfigError, Spans, replay, run
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import (
    Control,
    FrozenOperator,
    ImexPartition,
    LinsolveSpec,
    SequenceNode,
)
from earthsci_integrator.tableau import tableau, tableau_names
from hand_built import Formula, failing, leaf
from plain_run import spec_of
from plain_schedule import HeldTerm, PlainSchedule, assert_same_run

OBSERVEDS = {
    "mix": lambda xp, u, p, t, o: xp.stack([u[0] * u[1] + t, u[2] - 0.5 * u[0]]),
    "rate": lambda xp, u, p, t, o: 0.5 + 0.25 * o("mix")[0] * u[1] + p[1],
}


def term(name, writes, value, observeds=(), held=()):
    return HeldTerm(
        name, np.array(writes), value, formulas=OBSERVEDS, observeds=observeds, held=held
    )


def problem():
    """Three states, the last of which only frozen operators advance."""
    operators = [
        term(
            "main",
            [0, 1],
            lambda xp, u, p, t, o: xp.stack(
                [-2.0 * o("rate") * u[0] + t, 0.5 * o("mix")[1] * u[0] - 1.5 * u[1] * u[1]]
            ),
            ("mix", "rate"),
            ("rate",),
        ),
        term("plain", [0, 1], lambda xp, u, p, t, o: xp.stack([-u[0] * u[1], u[0] - 2.0 * u[1]])),
        term(
            "feed",
            [1, 2],
            lambda xp, u, p, t, o: xp.stack([0.3 * o("mix")[0], u[0] * u[2] - p[0] * u[2]]),
            ("mix",),
            ("mix",),
        ),
        term("pulse", [2, 0], lambda xp, u, p, t, o: xp.stack([u[1] - t, -0.2 * u[2] * u[2]])),
    ]
    return Problem(
        name="held",
        layout=StateLayout.of({"x": (2,), "y": ()}),
        u0=np.array([1.2, 0.6, 0.9]),
        param_names=("p0", "size"),
        p=np.array([0.8, 0.1]),
        tspan=(0.0, 1.0),
        operators={operator.name: operator for operator in operators},
    )


DENSE = LinsolveSpec(kind="dense_lu")
TIGHT = Control(reltol=1e-12, abstol=1e-12)
"""The tolerances of the Newton iterations at a fixed step."""
CONTENTS = {
    "held": {},
    "frozen": {"frozen": (FrozenOperator("feed"),)},
    "all": {
        "frozen": (FrozenOperator("feed"), FrozenOperator("pulse", 0.3, 0.07)),
        "freeze": ("mix",),
        "bind_dt": {"size": "leaf"},
    },
}


def node_of(alg, content, **options):
    operators, extra = ("main", "plain"), {}
    if tableau(alg).family != "explicit_rk":
        extra["linsolve"] = DENSE
    if alg == "Theta":
        extra["theta"] = 0.6
    if alg == "IMEXEuler":
        extra["imex"] = ImexPartition(("main",), ("plain",))
    inner = leaf("own", *operators, alg=alg, **{**extra, **CONTENTS[content], **options})
    return SequenceNode(id="root", children=(inner,))


def compared(spec, *, state_rtol, time_rtol=1e-12):
    result = run(spec)
    assert result.succeeded, result.failure
    plain = PlainSchedule(spec.problem, spec.config)
    states = plain.run(*spec.tspan, spec.output_times.tolist())
    assert_same_run(result, plain, state_rtol=state_rtol, time_rtol=time_rtol)
    np.testing.assert_allclose(result.states[1:], states, rtol=state_rtol)
    return result


@pytest.mark.parametrize("content", CONTENTS)
@pytest.mark.parametrize("alg", tableau_names())
def test_fixed_steps_of_every_method(alg, content):
    node = node_of(alg, content, dt=0.04, control=TIGHT)
    compared(spec_of(problem(), node, (0.0, 0.5), 0.1, history=True), state_rtol=1e-12)


ADAPTIVE = [name for name in tableau_names() if tableau(name).controller is not None]


@pytest.mark.parametrize("content", ["held", "all"])
@pytest.mark.parametrize("alg", ADAPTIVE)
def test_chosen_steps_of_every_method(alg, content):
    loose = alg in ("BackwardEuler", "Heun")
    control = Control(reltol=1e-3 if loose else 1e-4, abstol=1e-5 if loose else 1e-6)
    # A parameter bound to the step has no value before the first size is known.
    control = replace(control, dt0=0.05 if content == "all" else None)
    node = node_of(alg, content, dt=None, control=control)
    spec = spec_of(problem(), node, (0.0, 0.75), 0.25, history=True)
    compared(spec, state_rtol=1e-9, time_rtol=1e-8)


@pytest.mark.parametrize("dt", [0.04, None])
@pytest.mark.parametrize("alg", ["Tsit5", "ROS2", "BackwardEuler", "TRBDF2"])
def test_a_replay_and_a_run_of_some_macro_steps(alg, dt):
    """The tape has the steps, and a checkpoint what the frozen operators gave last."""
    control = TIGHT if dt else Control(reltol=1e-3, abstol=1e-5, dt0=0.05)
    spec = spec_of(problem(), node_of(alg, "all", dt=dt, control=control), (0.0, 0.5), 0.1)
    spec = replace(spec, options=replace(spec.options, history=True))
    whole = run(spec)
    # The same arithmetic on the same values, but a replay is another program.
    again = replay(spec, whole.tape)
    np.testing.assert_allclose(again.final_state, whole.final_state, rtol=1e-14)
    for spans, rtol in ((Spans(spec), 0.0), (Spans(spec, whole.tape), 1e-14)):
        rest = spans.run(whole.checkpoints[2])
        np.testing.assert_allclose(rest.states[-1], whole.final_state, rtol=rtol)


def test_a_run_compiles_once_however_many_steps_it_takes():
    counts = []
    for tf in (0.2, 2.0):
        fed = Formula("feed", [1, 2], lambda u, p, t: u[1:])
        model = problem()
        model = replace(model, operators={**model.operators, "feed": fed})
        run(spec_of(model, node_of("Heun", "all", dt=0.05), (0.0, tf), 0.1))
        counts.append(fed.traces)
    assert counts == [1, 1]


def test_a_name_that_no_operator_reads_is_refused():
    node = node_of("Heun", "held", dt=0.05, freeze=("mix", "other"))
    with pytest.raises(ConfigError, match=r"'own'.*\['other'\]"):
        run(spec_of(problem(), node, (0.0, 0.1), 0.1))


@pytest.mark.parametrize("which", ["held observed", "frozen operator"])
def test_a_failed_check_of_what_is_held_ends_the_run(which):
    """The macro step in which it fails did not happen."""
    model = problem()
    if which == "held observed":
        checked = _Checked(model.operators["main"])
    else:
        checked = Formula("feed", [1, 2], lambda u, p, t: u[1:], lambda u, t: t < 0.25)
    operators = {**model.operators, checked.name: checked}
    model = replace(model, operators=operators, documents=("one", "two"))
    node = node_of("Heun", "frozen", dt=0.05)
    result = run(spec_of(model, node, (0.0, 0.5), 0.1, history=True))
    assert (result.failure.document, result.failure.macro_step) == ("two", 2)
    assert result.final_time == 0.2
    np.testing.assert_array_equal(result.final_state, result.checkpoints[-1].u)


class _Checked:
    """An operator, the document of whose held observeds has a check that fails at t = 0.25."""

    def __init__(self, operator):
        self.operator = operator

    def __getattr__(self, name):
        return getattr(self.operator, name)

    def sample(self, names, u, p, t, forcing):
        samples = self.operator.sample(names, u, p, t, forcing)
        return samples._replace(fault=failing(t >= 0.25))


def test_cached_frozen_tendency_skips_the_held_input_check():
    model = problem()
    operators = {**model.operators, "feed": _Checked(model.operators["feed"])}
    model = replace(model, operators=operators, documents=("one", "two"))
    node = node_of("Heun", "held", dt=0.05, frozen=(FrozenOperator("feed", 1.0),))
    result = run(spec_of(model, node, (0.0, 0.5), 0.1))
    assert result.succeeded, result.failure
