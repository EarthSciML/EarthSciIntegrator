"""Substeps that end where a regime switches, against a plain-Python walk of spec/methods.md §18.6.

The walk and the program round differently, and a located time has the width of its bracket. The
states agree to 1e-9 relative and the times to 1e-6, as without `locate`. The substeps, the
trials, the switches and the runs past them are equal in number. The sizes tried for a switch are
not always: the search ends within rounding of a zero, and whether a secant lands on one side of
it or the other decides whether the next size is a split. So that rule is compared alone, with the
same switching function for both.
"""

import math
import os
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agree import assert_agree, assert_same_choices
from earthsci_integrator import ConfigError, Spans, UnsupportedError, replay, run
from earthsci_integrator.host.tape import LeafRecord
from earthsci_integrator.kernels import location
from earthsci_integrator.kernels.location import Location, fine_tolerance, location_tolerance
from earthsci_integrator.problem import Capacities
from earthsci_integrator.program import locating, subcycle
from earthsci_integrator.schedule import (
    MacroStep,
    MapNode,
    MaximumLimit,
    SequenceNode,
    StrangNode,
)
from hand_built import with_operators
from plain_locating import plain_location, tolerances
from plain_schedule import assert_same_run
from recorded_runs import assert_same_checkpoints
from regime_problem import located, one_leaf, plain_of, spec_with
from run_files import resumed_from_each_file

EXPEL = MapNode(id="expel", operator="expel")
FOLLOWS = MapNode(id="follows", operator="follows")
WITH_MAP = {"u0": (0.0, 1.0, 1.0)}


def sequence(*children, node_id="child"):
    return SequenceNode(id=node_id, children=children)


def compared(spec, stops=None):
    """Compare a run with the plain one, and with the rest of itself from a checkpoint."""
    result = run(spec)
    assert result.succeeded, result.failure
    plain = plain_of(spec)
    plain.run(*spec.tspan, stops=stops)
    tried = sum(map(len, plain.sizes))
    found = result.locations
    assert (found.switches, found.sliding, found.margins) == (
        len(plain.events),
        plain.slides,
        plain.margins,
    )
    if tried != found.iterates:
        assert abs(found.iterates - tried) <= 45 * len(plain.sizes)
        (each,) = plain.iterate_rhs
        plain.rhs += (found.iterates - tried) * each
    assert_same_run(result, plain, state_rtol=1e-9, time_rtol=1e-6)
    middle = result.checkpoints[len(result.checkpoints) // 2]
    np.testing.assert_array_equal(Spans(spec).run(middle).final_state, result.final_state)
    return result, plain


# The search alone


def searched(h, coarse, fine, attempt, past, phi_start, phi_end, monitored, several):
    """Return what `plain_location` does, from the program's rule."""
    sizes = []
    found = Location.of(
        *map(jnp.float64, (h, coarse, fine, phi_start, phi_end)),
        monitored=jnp.bool_(monitored),
        several=jnp.bool_(several),
    )
    while True:
        found = found.without_doubt()
        if found.goes_on:
            sizes.append(float(found.next_size()))
            switched, phi, more = attempt(sizes[-1])
            found = found.tried(
                found.next_size(), jnp.bool_(switched), jnp.float64(phi), jnp.bool_(more)
            )
        elif found.found and not found.is_fine and past(float(found.hi.x)):
            found = found.closer()
        else:
            return float(found.lo.x), float(found.hi.x), sizes


ROOTS = [
    (0.3, lambda x: 0.3 - x),
    (0.3, lambda x: math.exp(0.6) - math.exp(2 * x)),
    (0.01, lambda x: 0.1 - math.sqrt(x)),
    (0.2, lambda x: 1.0 if x < 0.2 else -30.0),
    (0.2, lambda x: 0.2 - x if x < 0.2 else math.nan),
    (0.2, lambda x: 0.2 - x if x < 0.2 else 0.0),
    # It crosses zero apart from the regime.
    (0.2, lambda x: 0.25 - x),
    (0.4999999, lambda x: (0.4999999 - x) ** 3),
    *((root, None) for root in (1e-16, 1e-9, 0.31, 0.5)),
]


@pytest.mark.parametrize(("root", "function"), ROOTS)
@pytest.mark.parametrize("a", [0.0, 3e4])
@pytest.mark.parametrize("reltol", [1e-3, 1e-13])
@pytest.mark.parametrize("second", [math.inf, 1e-5, 1e-9, 0.0])
def test_the_sizes_tried(a, reltol, root, function, second):
    """Another threshold is `second` past the first."""
    h = 0.5

    def attempt(x):
        return x >= root, math.inf if function is None else function(x), x >= root + second

    def past(hi):
        return min(h, hi + max(1e-8 * h, fine)) >= root + second

    coarse, fine = tolerances(a, h, reltol)
    assert coarse == location_tolerance(*map(jnp.float64, (a, h)), reltol)
    assert fine == fine_tolerance(*map(jnp.float64, (a, h)), reltol)
    ends = attempt(0.0)[1], attempt(h)[1]
    given = h, coarse, fine, attempt, past, *ends, function is not None, attempt(h)[2]
    expected = plain_location(*given)
    assert searched(*given) == expected
    lo, hi, _ = expected
    assert hi - lo <= coarse and lo < root <= hi
    # They are told apart unless they are too close.
    assert hi < root + second or hi - lo <= fine


# Runs


@pytest.mark.parametrize("alg", ["ForwardEuler", "Heun", "ROS2", "Rodas4"])
def test_switches_of_several_elements(alg):
    tolerances = {"reltol": 1e-3, "abstol": 1e-5} if alg == "ForwardEuler" else {}
    result, _ = compared(spec_with(located(one_leaf("speeds up", alg), **tolerances)))
    # The two elements of `on`, and `low`.
    assert result.locations.switches == 3 and not result.locations.sliding


def test_a_method_whose_work_differs_from_step_to_step():
    spec = spec_with(located(one_leaf("speeds up", "TRBDF2")))
    result, plain = run(spec), plain_of(spec)
    plain.run(*spec.tspan)
    np.testing.assert_allclose(result.final_state, plain.u, rtol=1e-9)
    assert result.accepted == plain.accepted and result.locations.switches == len(plain.events)


@pytest.mark.parametrize("alg", ["ForwardEuler", "ROS2"])
def test_a_surface_that_the_state_slides_along(alg):
    result, plain = compared(spec_with(located(one_leaf("turns back", alg))))
    assert result.locations.sliding > 0
    # In one invocation an element that turns back is located once.
    assert len(plain.events) <= 3 * 4


@pytest.mark.parametrize("alg", ["ForwardEuler", "ROS2"])
@pytest.mark.parametrize("most", [0.5, 0.17])
def test_a_map_that_jumps_at_the_switch(alg, most):
    child = sequence(one_leaf("carries back", alg), EXPEL)
    spec = spec_with(located(child, limits=(MaximumLimit(most),)), **WITH_MAP)
    result, plain = compared(spec)
    assert result.locations.switches == 1
    assert result.final_state[1] == 0.0
    # The one substep of Forward Euler reaches the switch before its two halves.
    assert (plain.quartered > 0) == (alg == "ForwardEuler")


def test_quarters_measure_before_the_endpoint_map():
    child = sequence(FOLLOWS, one_leaf("carries back", "ForwardEuler"), EXPEL)
    spec = spec_with(located(child, after="follows"), **WITH_MAP)
    maps = dict(spec.problem.maps)
    # Reset x just before z reaches the switch, without changing either regime.
    maps["follows"] = replace(
        maps["follows"],
        writes=np.array([0]),
        formula=lambda xp, u, p, t, dt: xp.where((p[1] <= u[2]) & (u[2] < p[1] + 1e-4), 0.0, u[:1]),
    )
    _, plain = compared(replace(spec, problem=replace(spec.problem, maps=maps)))
    assert plain.quartered > 0


def test_last_trial_can_finish(monkeypatch):
    monkeypatch.setattr(subcycle, "MOST_SUBSTEPS", 1)
    spec = spec_with(located(one_leaf("speeds up"), first_step=0.01), end=0.01)
    result = run(spec)
    assert result.succeeded, result.failure


def test_interior_event_reuses_the_margin_sample(monkeypatch, host_callbacks):
    samples = []
    original = locating.Locating._regimes

    def sampled(self, carry, t, inputs):
        jax.debug.callback(samples.append, t)
        return original(self, carry, t, inputs)

    monkeypatch.setattr(locating.Locating, "_regimes", sampled)
    spec = spec_with(located(one_leaf("speeds up"), first_step=1.0, reltol=0.1), dt=1.0, end=1.0)
    result = run(spec)
    assert result.succeeded and result.locations.switches == 1
    # Start, two ordinary pairs (middle and end), probe and event middles.
    jax.effects_barrier()
    assert len(samples) == 7 + 2 * (result.locations.iterates + result.locations.margins)


def test_margin_scan_waits_for_a_bracket(monkeypatch, host_callbacks):
    scans = []
    original = locating._Pairs._crosses_another

    def checked(self, search, location, regimes):
        jax.debug.callback(scans.append, location.found)
        return original(self, search, location, regimes)

    monkeypatch.setattr(locating._Pairs, "_crosses_another", checked)
    result = run(spec_with(located(one_leaf("speeds up"))))
    jax.effects_barrier()
    assert result.succeeded and scans and all(scans)


@pytest.mark.parametrize("functions", [(), (("on", "jump"), ("low", "low"))])
def test_regimes_without_a_function_that_tells_where_they_switch(functions):
    result, _ = compared(spec_with(located(one_leaf("speeds up"), functions=functions)))
    assert result.locations.switches == 3


def test_a_regime_that_is_not_held():
    made = located(one_leaf("speeds up"), locate=("on",), functions=(("on", "on"),))
    result, _ = compared(spec_with(made))
    assert result.locations.switches == 2


def test_leading_children_and_several_leaves():
    """A leading map moves an element of x, which the switching functions then see."""
    child = sequence(FOLLOWS, one_leaf("speeds up"))
    compared(spec_with(located(child, after="follows", limits=(MaximumLimit(0.3),))))
    parts = located(child, after="follows")
    slow = one_leaf("carries back", "Heun")
    root = StrangNode(id="root", children=(parts[0], replace(slow, id="slow")))
    compared(spec_with(parts, root=root, end=1.0))


def test_an_error_too_large_before_a_switch():
    """Limits that let a trial pass a switch by far more than its error allows before it."""
    result, plain = compared(spec_with(located(one_leaf("speeds up"), reltol=1e-6, abstol=1e-9)))
    assert plain.rejected_trials > 0 and result.locations.switches == 3


# A start on a threshold


@pytest.mark.parametrize("speed", [1.0, -1.0])
def test_a_start_on_a_threshold(speed):
    """The first element starts at its threshold and moves up, or down, where `on` stays 0."""
    child = one_leaf("speeds up")
    rate = 0.4 * 0.9 + (0.5 if speed > 0 else 2.0)
    spec = spec_with(located(child), u0=(0.9, 0.2, 1.0), end=0.5)
    operator = spec.problem.operators["speeds up"]
    moved = replace(
        operator,
        value=lambda xp, u, p, t, o: (
            operator.value(xp, u, p, t, o)
            + xp.stack([rate - 1.0, 0.0, 0.0]) * (speed > 0)
            - xp.stack([rate, 0.0, 0.0]) * (speed < 0)
        ),
    )
    spec = replace(spec, problem=with_operators(spec.problem, moved))
    result, plain = compared(spec)
    # `on` of the first element is never located.
    assert all(entered[0][0] == left[0][0] for _, _, left, entered in plain.events)
    assert (result.final_state[0] > 0.9) == (speed > 0)


def test_only_an_invocation_starts_on_a_threshold():
    """The second macro step starts afresh, although the first ended at a switch."""
    spec = spec_with(located(one_leaf("turns back")), end=2.0, dt=0.25)
    result, plain = compared(spec)
    assert len(result.checkpoints) == 9
    assert len({math.floor(start / 0.25) for start, *_ in plain.events}) > 1


# Failures


def test_a_switch_that_is_not_found(monkeypatch):
    monkeypatch.setattr(location, "MOST_ITERATES", 2)
    result = run(spec_with(located(one_leaf("speeds up"))))
    assert (result.retcode, result.failure.node) == ("LocationFailure", "trials")
    low, high = map(float, result.failure.message.split("(the regime switch is in (")[1].split("]")[0].split(", "))  # fmt: skip
    assert result.failure.time < low < high < result.failure.time + 0.5
    np.testing.assert_array_equal(result.final_state, result.checkpoints[-1].u)


@pytest.mark.parametrize("name", ["turns back", "speeds up"])
def test_a_failed_search_keeps_no_state_of_the_sizes_it_tried(monkeypatch, name):
    spec = keeping_states(spec_with(located(one_leaf(name)), dt=0.25))
    whole = run(spec)
    monkeypatch.setattr(location, "MOST_ITERATES", 2)
    result = run(spec)
    assert result.retcode == "LocationFailure"
    # It has the steps of the other run up to the macro step in which the search failed.
    count = result.accepted
    assert 0 < count == len(result.accepted_states) < whole.accepted
    steps, others = leaf_steps(result), leaf_steps(whole)
    assert sum(steps[-1]) == pytest.approx(result.checkpoints[-1].t, rel=1e-14)
    assert_agree(steps, others[:count])
    assert_agree(result.accepted_states, whole.accepted_states[:count])


def broken_past(least, alg="Heun", **options):
    """Return a run whose first rate is not finite where its state is above `least`."""
    spec = spec_with(located(one_leaf("speeds up", alg), **options))
    operator = spec.problem.operators["speeds up"]
    broken = replace(
        operator,
        value=lambda xp, u, p, t, o: (
            operator.value(xp, u, p, t, o) + xp.where(u[0] > least, xp.nan, 0.0)
        ),
    )
    return replace(spec, problem=with_operators(spec.problem, broken))


def test_a_rate_that_is_not_finite_past_a_switch():
    """The trials that reach it are rejected until none can be shorter."""
    result = run(broken_past(0.95))
    assert (result.retcode, result.failure.node) == ("Unstable", "own")
    assert result.locations.switches > 0


def test_a_first_trial_of_a_given_size():
    result, plain = compared(spec_with(located(one_leaf("speeds up"), first_step=0.02)))
    assert plain.trials[0][1] == 0.02 and result.locations.switches == 3


# What a run is made of


def keeping_states(spec, **options):
    return replace(spec, options=replace(spec.options, accepted_states=True, **options))


def leaf_steps(result):
    """Return the start and the size of each accepted step of a run."""
    records = result.tape.records
    return [step for each in records if isinstance(each, LeafRecord) for step in each.steps]


@pytest.mark.parametrize("name", ["speeds up", "turns back"])
def test_a_reproducible_run_again(name):
    """The same program gives the same bits, and a checkpoint is enough to go on from. No tape
    of these substeps can be replayed yet."""
    spec = keeping_states(spec_with(located(one_leaf(name)), dt=0.25), rounding="reproducible")
    first, second = run(spec), run(spec)
    assert first.locations.switches > 0 and first.rounding == "reproducible"
    assert first.tape == second.tape and first.locations == second.locations
    np.testing.assert_array_equal(first.accepted_states, second.accepted_states)
    assert_same_checkpoints(first.checkpoints, second.checkpoints)
    middle = first.checkpoints[len(first.checkpoints) // 2]
    np.testing.assert_array_equal(Spans(spec).run(middle).final_state, first.final_state)

    # The program of the default is another one.
    fast = run(keeping_states(spec, rounding="fast"))
    assert_same_choices(fast, first)
    assert fast.locations == first.locations
    assert_agree(fast.accepted_states, first.accepted_states)


@pytest.mark.parametrize("name", ["speeds up", "turns back"])
def test_the_accepted_states_are_those_of_the_substeps(name):
    """Neither the sizes tried for a switch nor the whole substeps of a trial leave a state."""
    spec = spec_with(located(one_leaf(name)), dt=0.25)
    result = run(keeping_states(spec))
    plain = plain_of(spec)
    plain.run(*spec.tspan)
    assert result.locations.iterates > 0
    assert len(result.accepted_states) == result.accepted == plain.accepted
    ends = [t + h for t, h in leaf_steps(result)]
    assert len(ends) == result.accepted and np.all(np.diff(ends) > 0)
    for checkpoint in result.checkpoints[1:]:
        (row,) = np.flatnonzero(np.isclose(ends, checkpoint.t, rtol=1e-13, atol=0.0))
        np.testing.assert_array_equal(result.accepted_states[row], checkpoint.u)


def test_a_run_without_history_locates_the_same_switches():
    """It is another program, so the states agree to the tolerance of spec/device.md §15."""
    spec = spec_with(located(one_leaf("speeds up")), dt=0.25)
    whole = run(spec)
    result = run(replace(spec, options=replace(spec.options, history=False)))
    assert result.tape is None and result.compilations == 1
    assert (result.locations, result.accepted) == (whole.locations, whole.accepted)
    assert_agree(result.final_state, whole.final_state)


def test_a_full_buffer_loses_nothing():
    spec = spec_with(located(sequence(one_leaf("carries back"), EXPEL)), **WITH_MAP)
    whole = run(spec)
    small = Capacities(intervals=2, accepted_steps=2, macro_steps=3, checkpoints=2)
    with pytest.warns(RuntimeWarning, match="larger record buffers"):
        result = run(replace(spec, options=replace(spec.options, capacities=small)))
    assert result.tape == whole.tape and result.locations == whole.locations
    np.testing.assert_array_equal(result.final_state, whole.final_state)


def test_the_program_does_not_depend_on_the_switches():
    """The child is traced as often for a run without a switch, and for tight tolerances."""
    traces, switches = [], []
    for u0, reltol in (((0.0, 0.2, 1.0), 1e-3), ((0.0, 0.2, 1.0), 1e-6), ((2.0, 2.0, 0.1), 1e-3)):
        spec = spec_with(located(one_leaf("speeds up", "Heun"), reltol=reltol), u0=u0)
        operator, count = spec.problem.operators["speeds up"], []

        def value(xp, u, p, t, o, count=count, formula=operator.value):
            count.append(xp is jnp)
            return formula(xp, u, p, t, o)

        counted = with_operators(spec.problem, replace(operator, value=value))
        result = run(replace(spec, problem=counted))
        assert result.succeeded and result.compilations == 1
        traces.append(len(count))
        switches.append(result.locations.switches)
    assert len(set(traces)) == 1
    assert switches[0] == switches[1] == 3 and switches[2] < 3


ON_SOME_PROCESSORS = """
import os, sys
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: int(sys.argv[1])])
import jax
jax.config.update("jax_enable_x64", True)
from earthsci_integrator import run
from recorded_runs import assert_same_checkpoints
from regime_problem import located, one_leaf, spec_with
result = run(spec_with(located(one_leaf("speeds up"))))
print(result.final_state.tobytes().hex(), result.locations, result.tape.records)
"""


def test_the_threads_change_no_bit():
    """XLA has a thread for each processor. The program is the same."""
    path = os.pathsep.join([str(Path(__file__).parent), *filter(None, sys.path)])
    command = [sys.executable, "-c", ON_SOME_PROCESSORS]
    one, two = (
        subprocess.run(
            [*command, count],
            env={**os.environ, "PYTHONPATH": path},
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        for count in "12"
    )
    assert "switches=3" in one and one == two


def test_a_resumed_run_is_the_rest_of_the_whole_one(tmp_path):
    """Nothing of a search goes from one macro step to the next."""
    spec = spec_with(located(one_leaf("turns back")), dt=0.25)
    whole, rests = resumed_from_each_file(spec, tmp_path, (0.5, 1.0, 2.0))
    assert whole.locations.switches > 1
    assert all(rest.locations == whole.locations for rest in rests)


def test_the_order_of_the_elements_changes_nothing():
    """Two elements with the same numbers in the other order switch in the other order."""
    ways = []
    for order in ((0, 1), (1, 0)):
        spec = spec_with(located(one_leaf("speeds up", "Heun"), abstol=1e-7))
        operator = spec.problem.operators["speeds up"]
        speeds, starts = np.array([1.0, 0.6])[list(order)], np.array([0.0, 0.2])[list(order)]
        value = partial(_apart, speeds)
        problem = with_operators(spec.problem, replace(operator, value=value))
        problem = replace(problem, u0=np.array([*starts, 1.0]))
        result = run(replace(spec, problem=problem))
        ways.append((result.final_state[[*order, 2]], result.tape, result.locations))
    np.testing.assert_allclose(ways[0][0], ways[1][0], rtol=1e-12)
    assert ways[0][2].switches == ways[1][2].switches == 3
    assert ways[0][2][:2] == ways[1][2][:2]


def _apart(speeds, xp, u, p, t, o):
    x = speeds * (1.0 + 2.0 * o("on")) - 0.4 * u[:2]
    return xp.concatenate([x, -(1.0 + o("low")) * u[2:]])


# Refusals


def test_what_cannot_be_located():
    leaf = one_leaf("speeds up")
    made = located(leaf)
    node, switching = made
    spec = spec_with(made)
    without = replace(spec, problem=replace(spec.problem, switching={}))
    with pytest.raises(ConfigError, match="no switching functions"):
        run(without)
    tolerance = replace(node.tolerance, switching=("on", "other"))
    with pytest.raises(ConfigError, match=r"names \['other'\]"):
        run(spec_with((replace(node, tolerance=tolerance), switching)))
    short = replace(switching, regimes=("low", "low"))
    with pytest.raises(ConfigError, match="2 elements of 'on'"):
        run(spec_with((node, _Renamed(short, node.tolerance.switching_entries))))
    result = run(spec)
    with pytest.raises(UnsupportedError, match=r"replay of a subcycle with tolerance\.locate"):
        replay(spec, result.tape)


class _Renamed:
    """A switching document whose first entry has too few elements."""

    def __init__(self, document, names):
        self.document, self.names = document, names

    def __call__(self, u, p, t, forcing):
        made = self.document(u, p, t, forcing)
        values = self.document.entries(jnp, u, p, t)
        return made._replace(values=dict(zip(self.names, values, strict=True)))


def test_limits_choose_the_macro_steps():
    made = located(one_leaf("speeds up"))
    step = MacroStep(limits=(MaximumLimit(0.4),))
    result = run(spec_with(made, dt=None, step=step))
    assert result.succeeded and result.locations.switches == 3
