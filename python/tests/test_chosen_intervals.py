"""`every` nodes, step limits and the substeps that they choose, against a plain-Python walk.

At given steps the states and times are smooth functions of the state, evaluated with a few
operations per step, and agree to 1e-12 relative. A leaf that chooses its steps takes them from
an error estimate, a sum that almost cancels in the short steps that end these intervals, so its
states agree to 1e-9 and its times to 1e-6.
All counts, reasons, firings and masks are equal.
"""

from dataclasses import replace

import numpy as np
import pytest

from earthsci_integrator import (
    ConfigError,
    ReplayMismatchError,
    Spans,
    UnsupportedError,
    gradient,
    replay,
    run,
)
from earthsci_integrator.adjoint.nodes import build_reverse
from earthsci_integrator.host.tape import (
    EveryRecord,
    MacroRecord,
    MapRecord,
    SubcycleRecord,
    Tape,
    read_tape,
    write_tape,
)
from earthsci_integrator.problem import Capacities
from earthsci_integrator.schedule import (
    Control,
    Domain,
    EveryNode,
    ExpressionLimit,
    ImexPartition,
    MacroStep,
    MapNode,
    MaximumLimit,
    ObservedLimit,
    SequenceNode,
    StrangNode,
    SubcycleNode,
    walk,
)
from earthsci_integrator.tableau import tableau, tableau_names
from hand_built import Formula, context_of, with_operators
from interval_problem import (
    CHOSEN,
    FROZEN,
    PLAIN_LIMITS,
    PLAIN_MAPS,
    LimitFormula,
    leaf_of,
    problem,
)
from plain_run import spec_of
from plain_schedule import PlainFailure, PlainSchedule, assert_same_run
from test_adjoint_composites import SCHEDULES, run_of

COURANT, GROWTH = ObservedLimit("Box.courant"), ExpressionLimit("growth", 1)
LIMITED = MacroStep(limits=(COURANT, MaximumLimit(0.08), GROWTH))
ADJUST = MapNode(id="adjust", operator="adjust")
RELAX = MapNode(id="relax", operator="relax", bind_dt={"size": "node"})


def sequence(*children, node_id="root"):
    return SequenceNode(id=node_id, children=children)


def every(child, period, phase=0.0, node_id="slow"):
    return EveryNode(id=node_id, child=child, period=period, phase=phase)


def spec_with(node, step=None, dt=0.1, outputs=(0.3, 1.0), **options):
    given = {"step": step} if step else {}
    options = {"history": True, **options}
    return spec_of(
        problem(), node, (0.0, 1.0), None if step else dt, list(outputs), **given, **options
    )


def plain_of(spec):
    return PlainSchedule(spec.problem, spec.config, maps=PLAIN_MAPS, limits=PLAIN_LIMITS)


def compared(spec, plain=None, *, state_rtol=1e-12, time_rtol=1e-12):
    """Compare a run with the plain one, and with its own replay and spans."""
    result = run(spec)
    assert result.succeeded, result.failure
    plain = plain_of(spec) if plain is None else plain
    stops = [
        node.phase + k * node.period
        for node in _every_nodes(spec.config.schedule)
        for k in range(1 + int(1.0 / node.period))
        if 0.0 < node.phase + k * node.period < 1.0
    ]
    stops += spec.forcing_times.tolist()
    states = plain.run(0.0, 1.0, spec.output_times.tolist(), stops)
    np.testing.assert_allclose(result.states[1:], states, rtol=state_rtol)
    np.testing.assert_array_equal(result.times[1:], spec.output_times)
    assert_same_run(result, plain, state_rtol=state_rtol, time_rtol=time_rtol)

    # Other programs, which round the same operations on the same values in their own way.
    again = replay(spec, result.tape)
    assert (again.accepted, again.tape) == (result.accepted, result.tape)
    np.testing.assert_allclose(again.states, result.states, rtol=1e-13)
    middle = len(result.checkpoints) // 2
    start = result.checkpoints[middle]
    from_there = tuple(r for r in result.tape.records if int(r.path.split("/")[0]) >= middle)
    chosen = Spans(spec).run(start)
    np.testing.assert_array_equal(chosen.final_state, result.final_state)
    assert chosen.tape.records == from_there
    end = result.checkpoints[min(middle + 2, len(result.checkpoints) - 1)]
    taped = Spans(spec, result.tape).run(start, end.macro_index - start.macro_index)
    np.testing.assert_allclose(taped.final_state, end.u, rtol=1e-13)
    assert taped.final_time == end.t
    return result


def _every_nodes(node):
    return [each for each in walk(node) if isinstance(each, EveryNode)]


def records_of(result, kind):
    return [record for record in result.tape.records if isinstance(record, kind)]


# `every`


SLOW_CHILD = sequence(ADJUST, leaf_of("rare", "RK4", "feed", dt=0.04), RELAX, node_id="slow child")


def test_a_node_that_fires_in_some_macro_steps():
    node = sequence(leaf_of("often", "Heun"), every(SLOW_CHILD, 0.25, 0.05))
    result = compared(spec_with(node))
    fired = [record.fired for record in records_of(result, EveryRecord)]
    # For the times 0.05, 0.3, 0.55 and 0.8.
    assert np.flatnonzero(fired).tolist() == [0, 3, 5, 8]
    # A map that runs long after its interval begins is evaluated where the node fires.
    assert any(record.eval_time not in (None, record.t) for record in records_of(result, MapRecord))


@pytest.mark.parametrize("chosen", [False, True])
def test_a_node_that_fires_twice_in_a_macro_step(chosen):
    child = leaf_of("rare", "Tsit5", "feed", **(CHOSEN if chosen else {"dt": 0.03}))
    slow = every(sequence(child, RELAX, node_id="slow child"), 0.03, 0.01)
    node = StrangNode(id="root", children=(slow, leaf_of("whole", "SSPRK33")))
    rtol = {"state_rtol": 1e-9, "time_rtol": 1e-6} if chosen else {}
    compared(spec_with(node), **rtol)


def test_a_node_that_fires_inside_another_and_in_substeps():
    inner = every(
        sequence(ADJUST, leaf_of("rare", "Heun", "feed"), node_id="seq"), 0.3, 0.1, "inner"
    )
    outer = every(sequence(inner, leaf_of("slow leaf", "ForwardEuler"), node_id="pair"), 0.2)
    fast = SubcycleNode(
        id="parts", n=3, child=every(leaf_of("fast", "BS3", "pulse"), 0.07, 0.0, "third")
    )
    compared(spec_with(sequence(outer, fast)))


# Limits of the macro step


@pytest.mark.parametrize("alg", tableau_names())
def test_macro_steps_that_limits_choose(alg):
    options = {"imex": ImexPartition(("main",), ("plain",))} if alg == "IMEXEuler" else {}
    options["bind_dt"] = {"size": "leaf"}
    node = sequence(leaf_of("own", alg, frozen=FROZEN, **options), RELAX)
    result = compared(spec_with(node, LIMITED))
    reasons = {record.reason for record in records_of(result, MacroRecord)}
    assert reasons >= {"Box.courant", "tstop"}


ADAPTIVE = [name for name in tableau_names() if tableau(name).controller is not None]


@pytest.mark.parametrize("alg", ADAPTIVE)
def test_leaves_that_choose_steps_inside_macro_steps_that_limits_choose(alg):
    node = sequence(leaf_of("own", alg, **CHOSEN), RELAX)
    compared(spec_with(node, LIMITED), state_rtol=1e-9, time_rtol=1e-6)


def test_a_leading_map_runs_before_the_limits_are_evaluated():
    step = replace(LIMITED, after="adjust", resolution=0.013)
    slow = every(leaf_of("rare", "Heun", "feed"), 0.17)
    uses = sequence(ADJUST, leaf_of("own", "RK4", dt=0.02), RELAX, slow)
    result = compared(spec_with(uses, step))
    records = result.tape.records
    # The record of the leading map has the length of the macro step that follows.
    first, macro = records[0], next(r for r in records if isinstance(r, MacroRecord))
    assert (first.path, first.dt) == ("0/adjust", macro.dt)


def test_a_limited_step_under_every_other_node():
    parts = SubcycleNode(id="parts", n=2, child=leaf_of("fast", "Heun", "pulse"))
    node = StrangNode(id="root", children=(parts, RELAX, leaf_of("own", "RK4")))
    compared(spec_with(node, LIMITED))


def test_clipping_in_steps_that_the_program_computes():
    domain = Domain(nonnegative=("x",), on_violation="clip")
    node = sequence(leaf_of("own", "Heun", "pulse", dt=0.01, domain=domain))
    spec = spec_with(node, MacroStep(limits=(MaximumLimit(0.05), COURANT)))
    spec = replace(spec, problem=problem(u0=np.array([0.1, 0.6, 1.9])))
    result = compared(spec)
    assert any(getattr(record, "clips", ()) for record in result.tape.records)


# Limits of substeps


@pytest.mark.parametrize("resolution", [None, 0.011])
def test_substeps_that_limits_choose(resolution):
    node = SubcycleNode(
        id="parts", child=leaf_of("fast", "Heun"), limits=(COURANT, GROWTH), resolution=resolution
    )
    result = compared(spec_with(sequence(node, RELAX), dt=0.25, outputs=[0.5, 1.0]))
    reasons = {why for r in records_of(result, SubcycleRecord) for _, _, why in r.substeps}
    assert reasons >= {"Box.courant", "remaining"}


@pytest.mark.parametrize("chosen", [False, True])
def test_substeps_in_macro_steps_that_limits_choose(chosen):
    """Both choose, a leading map comes before the limits, and the leaf steps as it can."""
    # At tighter tolerances the rounding of the first step sizes grows from step to step.
    loose = {"dt": None, "control": Control(reltol=1e-3, abstol=1e-4)}
    options = loose if chosen else {"dt": 0.01}
    child = sequence(ADJUST, leaf_of("fast", "ROS2", **options), RELAX, node_id="child")
    # Error estimates of very short steps are rounding, so the leaf that reads them has longer.
    limits = COURANT, MaximumLimit(0.07 if chosen else 0.03)
    parts = SubcycleNode(id="parts", child=child, limits=limits, after="adjust")
    node = StrangNode(id="root", children=(parts, leaf_of("slow", "Heun", "feed")))
    rtol = {"state_rtol": 1e-9, "time_rtol": 1e-6} if chosen else {}
    step = MacroStep(limits=(MaximumLimit(0.15), GROWTH)) if chosen else LIMITED
    compared(spec_with(node, step), **rtol)


# What does not go well


def limit_that(formula):
    return problem(limits={"Box.courant": LimitFormula(formula), "growth": LimitFormula(formula)})


@pytest.mark.parametrize("where", ["macro step", "substep"])
@pytest.mark.parametrize(
    ("value", "code"),
    [(np.nan, "DtNaN"), (0.0, "DtLessThanMin"), (-1.0, "DtLessThanMin"), (1e-20, "DtLessThanMin")],
)
def test_a_limit_that_gives_no_step(where, value, code):
    """The macro step in which it is evaluated did not happen."""

    def formula(xp, u, p, t):
        return xp.where(t >= 0.25, value, 0.1)

    own = leaf_of("own", "Heun")
    if where == "substep":
        node = sequence(SubcycleNode(id="parts", child=own, limits=(COURANT,)))
        spec = spec_with(node)
    else:
        spec = spec_with(sequence(own), MacroStep(limits=(COURANT,)))
    result = run(replace(spec, problem=limit_that(formula)))
    assert (result.retcode, result.failure.macro_step) == (code, 3)
    assert result.failure.node == ("parts" if where == "substep" else "root")
    np.testing.assert_array_equal(result.final_state, result.checkpoints[-1].u)
    assert len(records_of(result, MacroRecord)) == result.failure.macro_step
    plain = plain_of(spec)
    plain.limits = {"Box.courant": lambda u, p, t: formula(np, u, p, t)}
    with pytest.raises(PlainFailure, match=code):
        plain.run(0.0, 1.0, [0.3])
    assert result.final_time == 0.3


def test_a_failed_macro_step_takes_back_a_firing():
    child = leaf_of("rare", "ForwardEuler", "blow up")
    failing = Formula("blow up", [0], lambda u, p, t: np.inf * (t > 0.15) + u[:1] * 0.0)
    spec = spec_with(sequence(every(child, 0.2)))
    result = run(replace(spec, problem=with_operators(problem(), failing)))
    # It fires for 0, 0.2 and 0.4, and the last time its child starts at 0.3.
    assert (result.retcode, result.failure.macro_step) == ("Unstable", 4)
    np.testing.assert_allclose(result.checkpoints[-1].fired, [0.3], rtol=1e-15)


def test_a_full_buffer_loses_nothing():
    """Buffers of a few rows cost calls and one compilation more, and change no choice."""
    child = sequence(ADJUST, leaf_of("fast", "Heun", dt=0.004), node_id="child")
    parts = SubcycleNode(id="parts", child=child, limits=(COURANT,), after="adjust")
    spec = spec_with(sequence(parts, RELAX), LIMITED)
    whole = run(spec)
    small = Capacities(intervals=2, accepted_steps=2, macro_steps=3, checkpoints=2)
    with pytest.warns(RuntimeWarning, match="larger record buffers"):
        result = run(replace(spec, options=replace(spec.options, capacities=small)))
    assert result.tape == whole.tape
    np.testing.assert_array_equal(result.final_state, whole.final_state)
    assert len(result.checkpoints) == len(whole.checkpoints)


def test_the_program_does_not_depend_on_the_number_of_steps_or_firings():
    counts = []
    for tf, period in ((0.3, 0.1), (3.0, 0.7)):
        counted = Formula("feed", [1, 2], lambda u, p, t: -u[1:])
        operators = {**problem().operators, "feed": counted}
        parts = SubcycleNode(id="parts", child=leaf_of("fast", "Heun"), limits=(COURANT,))
        node = sequence(parts, every(leaf_of("rare", "Heun", "feed"), period))
        spec = spec_of(problem(operators=operators), node, (0.0, tf), None, step=LIMITED)
        result = run(spec)
        assert result.succeeded and result.compilations == 1
        counts.append(counted.traces)
    assert counts[0] == counts[1]


# Tapes


def test_the_tape_in_a_file_replays(tmp_path):
    parts = SubcycleNode(id="parts", child=leaf_of("fast", "Heun"), limits=(COURANT,))
    spec = spec_with(sequence(parts, every(ADJUST, 0.2)), LIMITED)
    result = run(spec)
    write_tape(result.tape, tmp_path / "tape")
    tape = read_tape(tmp_path / "tape")
    assert tape == result.tape
    replay(spec, tape)
    # Other runtimes write no records of `every` nodes.
    fewer = Tape(tuple(r for r in tape.records if not isinstance(r, EveryRecord)))
    again = replay(spec, fewer)
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-13)


def test_a_tape_that_does_not_fit():
    parts = SubcycleNode(id="parts", child=leaf_of("fast", "Heun"), limits=(COURANT,))
    spec = spec_with(sequence(parts, every(ADJUST, 0.2)), LIMITED)
    records = run(spec).tape.records

    def refused(kind, match, **changes):
        k = next(k for k, record in enumerate(records) if isinstance(record, kind))
        changed = (*records[:k], replace(records[k], **changes), *records[k + 1 :])
        with pytest.raises(ReplayMismatchError, match=match):
            replay(spec, Tape(changed))

    refused(SubcycleRecord, "does not list the substeps", substeps=())
    refused(EveryRecord, "does not fire so", interval=0.5)
    refused(MacroRecord, "does not go from", dt=0.5)
    refused(MacroRecord, "no limit gives", reason="another")
    refused(MapRecord, "not evaluated at", eval_time=0.5)


# Refusals


def test_a_limit_that_the_problem_does_not_have():
    node = sequence(leaf_of("own", "Heun"))
    with pytest.raises(ConfigError, match="no step limit 'other'"):
        run(spec_with(node, MacroStep(limits=(ObservedLimit("other"),))))


def test_the_adjoints_are_refused():
    own = leaf_of("own", "Heun")
    for node, match in (
        (every(own, 0.1), "adjoint of the every node"),
        (
            SubcycleNode(id="parts", child=own, limits=(COURANT,)),
            "adjoint of a subcycle that chooses its substeps",
        ),
    ):
        with pytest.raises(UnsupportedError, match=match):
            build_reverse(node, context_of(problem(), node), False)
    spec = run_of(SCHEDULES["sequence"])
    config = replace(spec.config, step=MacroStep(limits=(MaximumLimit(0.1),)))
    with pytest.raises(UnsupportedError, match=r"adjoint of step\.limits"):
        gradient(replace(spec, config=config))
