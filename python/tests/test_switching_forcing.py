"""Switching surfaces where data changes during an invocation, compared with plain Python.

A mode goes on across a change of data, as a step does not end an invocation. But a switching
function that reads the data can change its sign there although the trajectory crosses nothing,
and then the mode is decided again, as where an invocation starts (spec/methods.md §16.3).

The states of the plain run are met to 1e-10: a rate is a difference of functions near 1 over
5e-5, which rounding makes wrong by about 1e-11, and so is a field that slides.
"""

from itertools import pairwise

import jax
import numpy as np
import pytest

from earthsci_integrator import replay, run
from earthsci_integrator.forcing import DataBuffer
from earthsci_integrator.host.replay import Spans
from plain_switching import plain_path
from switching_problem import Switching, spec_for, steps_of

END = 4.0
TOLERANCE = 100 * np.spacing(1.0)
"""That of a located crossing near t = 1."""


def one_record(times, values):
    """Return data of one number that is in effect from each of `times` on."""
    return DataBuffer.of_values("level", times, [np.array([value]) for value in values])


def compared(modes, operator, u0, buffer, *, again, alg="Tsit5", dt0=0.2, **options):
    """Run a leaf and the plain integration of the same, and compare them. Return the plain one.

    `again` is whether the mode is to be decided again where the data changes.
    """
    spec = spec_for(operator, u0, alg=alg, dt0=dt0, forcing=[buffer], **options)
    result = run(spec)
    jax.effects_barrier()
    data = [buffer.value(0)]

    def change(t):
        number = np.searchsorted(buffer.times, t)
        if number == buffer.times.size or buffer.times[number] != t:
            return False
        data[0] = buffer.value(number)
        return again

    changes = buffer.times[(buffer.times > 0) & (buffer.times < END)]
    expected = plain_path(
        alg,
        operator.plain(END, data),
        np.array(u0, float),
        0.0,
        [*changes.tolist(), END],
        reltol=1e-6,
        abstol=1e-8,
        dt0=dt0,
        change=change,
    )
    assert result.succeeded
    assert modes == expected.modes
    assert (result.accepted, result.rejected) == (len(expected.steps), expected.rejected)
    np.testing.assert_allclose(result.final_state, expected.states[-1], rtol=0, atol=1e-10)
    return result, expected, spec


# x' = 1 below a level that is data, and another rate for each cell above it.
ABOVE = np.array([-1.0, 0.5, -0.8, 0.0])


def toward_level(xp, u, t, side, level):
    return xp.where(side < 0, 1.0 + 0.1 * xp.cos(t), ABOVE + 0.05 * xp.sin(t))


LEVELS = Switching(toward_level, lambda xp, u, t, level: u - level, 4, 4, buffers=[0])


def test_a_function_that_reads_the_data_is_decided_again(modes):
    """The level rises past every state, falls below them, and then comes near a sliding one."""
    buffer = one_record([0.0, 1.3, 2.0, 3.1], [1.0, 2.5, 0.9, 0.7])
    result, expected, spec = compared(modes, LEVELS, [0.0, 0.2, 0.9, 1.5], buffer, again=True)
    # Where the level rises, a cell that slid along the old one is below the new one.
    before, after = next((a, b) for a, b in pairwise(modes) if a[1] and not b[1])
    assert before[1] == [0, 2]
    assert after == ([-1] * 4, [])
    assert expected.located > 3
    # The recorded steps lead to the same decisions.
    taken = [*modes]
    modes.clear()
    again = replay(spec, result.tape)
    jax.effects_barrier()
    assert modes == taken
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-12)


def driven(xp, u, t, side, rate):
    """The data is the rate above the surface."""
    return xp.where(side < 0, 1.0, rate + 0.1 * u)


RATES = Switching(driven, lambda xp, u, t, rate: u - 1.0, 2, 2)


def test_a_mode_goes_on_where_only_the_field_changes(modes):
    """The first change moves no state off the surface, and the second moves both."""
    buffer = one_record([0.0, 1.7, 2.6], [-0.5, -0.9, 0.4])
    result, expected, spec = compared(modes, RATES, [0.0, 0.3], buffer, again=False)
    # Each cell reaches the surface once and leaves it once, and the two leave together.
    assert expected.located == 3
    assert modes[-1] == ([1, 1], [])
    leaving = next(k for k, (a, b) in enumerate(pairwise(modes)) if a[1] and not b[1])
    # The step that begins at the change ends as soon as a location can tell, and leaves there.
    t, h = steps_of(result)[leaving]
    assert t == 2.6
    assert 0 < h <= 100 * np.spacing(2.6)
    taken = [*modes]
    modes.clear()
    again = replay(spec, result.tape)
    jax.effects_barrier()
    assert modes == taken
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-12)


@pytest.mark.parametrize("alg", ["TRBDF2", "Kvaerno4"])
def test_an_implicit_method_across_changes(alg):
    """x slides at 1 until 2.6, and then x' = 0.4 + 0.1 x. The steps' tolerance is 1e-6,
    and their errors add up to less than ten times that."""
    buffer = one_record([0.0, 1.7, 2.6], [-0.5, -0.9, 0.4])
    result = run(spec_for(RATES, [0.0, 0.3], alg=alg, forcing=[buffer]))
    expected = 5.0 * np.exp(0.1 * (END - 2.6)) - 4.0
    np.testing.assert_allclose(result.final_state, [expected] * 2, rtol=1e-5)


# A crossing at or beside a change


@pytest.mark.parametrize("reads", [True, False])
@pytest.mark.parametrize("beside", [0.0, 0.4, -0.4, 3.0, -3.0, 1e6, -1e6])
def test_a_crossing_beside_a_change(modes, beside, reads):
    """x = t reaches 1 so many location tolerances after the change, or before it."""
    # Decided again, the state is above the level. Otherwise the change moves no surface.
    levels = [1.0, 0.5] if reads else [1.0, 1.0]

    def g(xp, u, t, level):
        return u - (level if reads else 1.0)

    operator = Switching(
        lambda xp, u, t, side, level: xp.where(side < 0, 1.0, 2.0) + 0.0 * u,
        g,
        1,
        1,
        buffers=[0] if reads else [],
    )
    start = -beside * TOLERANCE
    buffer = one_record([0.0, 1.0], levels)
    _, expected, _ = compared(modes, operator, [start], buffer, again=reads)
    assert modes[-1] == ([1], [])
    changed = [a != b for a, b in pairwise(modes)]
    assert changed.count(True) == 1
    # x' = 2 from the crossing on, or from the change if the level drops below x there.
    late = start * (1 if reads and start < 0 else 2)
    np.testing.assert_allclose(expected.states[-1], [7.0 + late], rtol=0, atol=1e-10)


# Data that the operator interpolates in time


def between(xp, t, records):
    w = t - xp.floor(t)
    return records[0] + w * (records[1] - records[0])


def test_a_function_that_interpolates_records(modes):
    """The level is 1, 2, 0.5, 3 and 1 at the hours, and straight between them.

    At the start and at each change a state is on it. A rate there must not read the records at a
    time before theirs, where they would seem to jump by the difference between two of them.
    """
    records = np.array([1.0, 2.0, 0.5, 3.0, 1.0, 0.0])
    buffer = DataBuffer.of_values(
        "level",
        np.arange(5.0),
        [records[k : k + 2, None] for k in range(5)],
        records_per_sample=2,
    )

    def field(xp, u, t, side, level):
        return xp.where(side < 0, 1.6, -1.8) + 0.0 * u

    operator = Switching(
        field, lambda xp, u, t, level: u - between(xp, t, level), 1, 1, buffers=[0]
    )
    result = run(spec_for(operator, [1.0], dt0=0.2, forcing=[buffer]))
    jax.effects_barrier()
    # The level moves by 1, -1.5, 2.5 and -2 in the four hours. The state follows it in the
    # first two and falls behind in the third. It meets the level again at 2 + s, where
    # 0.5 + 1.6 s = 3 - 2 (s - 1), and from there falls more slowly than the level.
    assert result.succeeded
    meets = 2.0 + 4.5 / 3.6
    level = 3.0 - 2.0 * (meets - 3.0)
    np.testing.assert_allclose(result.final_state, [level - 1.8 * (END - meets)], atol=1e-9)
    assert modes[0] == ([1], [0])
    sliding = [t for (t, _), (_, slides) in zip(steps_of(result), modes, strict=False) if slides]
    assert min(sliding) == 0.0


# A macro step that ends while the leaf slides


def test_the_mode_is_not_kept_from_one_macro_step_to_the_next(modes):
    """A leaf that slides when a macro step ends starts the next as a run from there does."""
    buffer = one_record([0.0, 1.7, 2.6], [-0.5, -0.9, 0.4])
    spec = spec_for(RATES, [0.0, 0.3], forcing=[buffer], dt=0.75)
    whole = run(spec)
    jax.effects_barrier()
    taken = [*modes]
    boundary = whole.checkpoints[2]  # at 1.5, in the epoch that ends at 1.7
    np.testing.assert_allclose(boundary.u, 1.0, rtol=0, atol=1e-10)
    modes.clear()
    part = Spans(spec).run(boundary)
    jax.effects_barrier()
    assert modes[0][1] == []
    assert any(slides == [0, 1] for _, slides in modes)
    assert modes == taken[-len(modes) :]
    np.testing.assert_array_equal(part.final_state, whole.final_state)


def test_ros3_locates_with_the_next_pair_at_a_refresh():
    records = np.array([2.0, 0.0, 0.0])
    buffer = DataBuffer.of_values(
        "level", np.arange(2.0), [records[k : k + 2, None] for k in range(2)], records_per_sample=2
    )
    operator = Switching(
        lambda xp, u, t, side, level: xp.where(side < 0, 0.0, 1.0),
        lambda xp, u, t, level: u - between(xp, t, level),
        1,
        1,
        buffers=[0],
    )
    result = run(spec_for(operator, [1.0], alg="KPP_Ros3", tf=1.5, dt0=1.0, forcing=[buffer]))
    assert result.succeeded
    # The level passes 1 at t=0.5, leaving a full unit of time above it.
    np.testing.assert_allclose(result.final_state, [2.0], atol=1e-9, rtol=0)


def test_ros3_decides_with_rhs_records_at_a_refresh():
    records = np.array([-1.0, 1.0, 1.0])
    buffer = DataBuffer.of_values(
        "rate", np.arange(2.0), [records[k : k + 2, None] for k in range(2)], records_per_sample=2
    )
    operator = Switching(
        lambda xp, u, t, side, rate: xp.where(side < 0, 1.0, between(xp, t, rate)),
        lambda xp, u, t, rate: u,
        1,
        1,
    )
    # Start just inside the location tolerance so the endpoint is strictly across.
    # At t=1 the old pair would give -1 above the surface and suggest a slide.
    result = run(
        spec_for(operator, [-1.0 + 1e-14], alg="KPP_Ros3", tf=1.5, dt0=1.0, forcing=[buffer])
    )
    assert result.succeeded
    np.testing.assert_allclose(result.final_state, [0.5], atol=1e-9, rtol=0)
