"""Time arithmetic: the specification's formulas, on the host and in a program.

Each function runs with NumPy and, compiled, with `jax.numpy`. Comparisons and selections
must be the same in both. Computed times may differ by the rounding of a product that the
compiler merges with the sum after it, which `SAME_TIME` allows: a few units in the last
place of the larger term.
"""

import math
import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import time_arithmetic as ta

SAME_TIME = 1e-15
TINY = math.ulp(0.0)


def in_program(function):
    """Return the `jax.numpy` form of a function, compiled, with NumPy results."""
    compiled = jax.jit(partial(function, jnp))

    def call(*arguments):
        return jax.tree.map(np.asarray, compiled(*(jnp.asarray(a) for a in arguments)))

    return call


def on_host(function):
    return partial(function, np)


BOTH = pytest.mark.parametrize("form", [on_host, in_program], ids=["host", "program"])


@BOTH
@pytest.mark.parametrize(
    ("t", "expected"),
    [
        (1.0, 1.0 + sys.float_info.epsilon),
        (-1.0, -1.0 + sys.float_info.epsilon / 2),
        (86400.0, math.nextafter(86400.0, math.inf)),
    ],
)
def test_next_up(form, t, expected):
    assert form(ta.next_up)(t) == expected


@BOTH
@pytest.mark.parametrize("t", [1.0, -1.0, 2.0, -2.0, 0.3, 1.5e9, -3600.0])
def test_eps(form, t):
    assert form(ta.eps)(t) == math.ulp(t)


def test_eps_at_zero():
    assert ta.eps(np, 0.0) == TINY
    assert in_program(ta.eps)(0.0) in (0.0, TINY)


@BOTH
@pytest.mark.parametrize(
    ("a", "b"), [(0.0, 1.0), (1.0, 0.0), (-8.0, 1.0), (3600.0, 3600.5), (-1.0, -2.0)]
)
def test_landing_tolerance(form, a, b):
    assert form(ta.landing_tolerance)(a, b) == 100 * math.ulp(max(abs(a), abs(b)))


@BOTH
@pytest.mark.parametrize(
    ("t", "h", "t_stop", "size", "lands"),
    [
        pytest.param(0.0, 0.1, 1.0, 0.1, False, id="ordinary"),
        pytest.param(-5.0, 1.0, -3.0, 1.0, False, id="negative times"),
        pytest.param(-0.5, 1.0, 0.0, 0.5, True, id="landing on zero"),
        pytest.param(0.75, 0.5, 1.0, 0.25, True, id="would overshoot"),
        pytest.param(0.5, 0.5, 1.0, 0.5, True, id="exactly on the stop"),
        pytest.param(0.0, 1.0 - 50 * math.ulp(1.0), 1.0, 1.0 - 50 * math.ulp(1.0), True, id="near"),
        pytest.param(
            0.0, 1.0 - 200 * math.ulp(1.0), 1.0, 1.0 - 200 * math.ulp(1.0), False, id="just short"
        ),
        pytest.param(1.0, 0.1, 1.0 + math.ulp(1.0), math.ulp(1.0), True, id="next number"),
    ],
)
def test_stop_rule(form, t, h, t_stop, size, lands):
    got_size, got_lands = form(ta.stop_rule)(t, h, t_stop)
    assert got_size == size
    assert got_lands == lands


@BOTH
def test_stop_rule_lands_once_when_the_sum_falls_short(form):
    """Three steps of 0.1 reach 0.3 although 0.1 + 0.1 + 0.1 is not 0.3."""
    rule, t, landed = form(ta.stop_rule), 0.0, []
    for _ in range(3):
        h, lands = rule(t, 0.1, 0.3)
        landed.append(bool(lands))
        t = 0.3 if lands else t + float(h)
    assert landed == [False, False, True]


@BOTH
def test_stop_rule_keeps_nan(form):
    assert np.isnan(form(ta.stop_rule)(0.0, np.nan, 1.0)[0])


@BOTH
@pytest.mark.parametrize(
    ("t", "h"), [(0.0, 0.1), (1.0, 0.1), (1e6, 1e-3), (-2.0, 0.3), (1.0, -0.1), (1.0, 1e-20)]
)
def test_round_proposal(form, t, h):
    # Two sums and no product, so nothing can be merged.
    assert form(ta.round_proposal)(t, h) == (t + abs(h)) - t


@BOTH
@pytest.mark.parametrize(
    ("h", "dtmin", "dtmax", "expected"),
    [
        pytest.param(0.5, 0.1, 1.0, 0.5, id="inside"),
        pytest.param(5.0, 0.1, 1.0, 1.0, id="above"),
        pytest.param(0.01, 0.1, 1.0, 0.1, id="below"),
        pytest.param(0.0, 0.0, 1.0, math.ulp(2.0), id="below the spacing of times"),
        pytest.param(0.5, 2.0, 1.0, 2.0, id="bounds conflict"),
        pytest.param(np.nan, 0.1, 1.0, np.nan, id="nan"),
    ],
)
def test_clamp_step(form, h, dtmin, dtmax, expected):
    np.testing.assert_equal(float(form(ta.clamp_step)(2.0, h, dtmin, dtmax)), expected)


@BOTH
def test_midpoint(form):
    assert form(ta.midpoint)(0.0, 1.0) == 0.5
    assert form(ta.midpoint)(-3.0, -1.0) == -2.0


@BOTH
def test_substeps_cover_the_interval(form):
    t0, t1, n = 0.1, 0.4, 7
    bounds = [
        form(lambda xp, a, b, i: ta.substep_bounds(xp, a, b, n, i))(t0, t1, i) for i in range(n)
    ]
    size = (t1 - t0) / n
    assert bounds[0][0] == t0
    assert bounds[-1][1] == t1
    for i, (start, end) in enumerate(bounds):
        assert start == pytest.approx(t0 + i * size, rel=SAME_TIME)
        assert end == pytest.approx(t1 if i == n - 1 else t0 + (i + 1) * size, rel=SAME_TIME)


@BOTH
def test_macro_bound_is_a_product(form):
    # 3 * 0.1 is not the number that adding 0.1 three times gives.
    assert form(ta.macro_bound)(0.0, 0.1, 3) == 3 * 0.1
    assert form(ta.macro_bound)(-10.0, 0.5, 4) == -8.0
    assert form(ta.macro_bound)(7.0, 0.1, 0) == 7.0


@BOTH
def test_stage_time(form):
    assert form(ta.stage_time)(2.0, 0.5, 0.25) == 2.125
    assert form(ta.stage_time)(2.0, 0.0, 0.25) == 2.0
    assert form(ta.stage_time)(-1.0, 1.0, 1.0) == 0.0


def test_namespaces_agree(rng):
    count = 2000
    t = rng.uniform(-1e5, 1e5, count)
    h = 10.0 ** rng.uniform(-6, 4, count)
    c = rng.uniform(0, 1, count)
    end = t + 10.0 ** rng.uniform(-6, 4, count)

    size, lands = ta.stop_rule(np, t, h, end)
    program_size, program_lands = in_program(ta.stop_rule)(t, h, end)
    np.testing.assert_array_equal(lands, program_lands)
    np.testing.assert_array_equal(size, program_size)
    np.testing.assert_array_equal(
        ta.clamp_step(np, t, h, 1e-3, 10.0), in_program(ta.clamp_step)(t, h, 1e-3, 10.0)
    )
    scale = np.abs(t) + h + (end - t)
    for function, arguments in [
        (ta.stage_time, (t, c, h)),
        (ta.midpoint, (t, end)),
        (ta.macro_bound, (t, h, np.arange(count) % 9)),
        (ta.round_proposal, (t, h)),
    ]:
        difference = np.abs(function(np, *arguments) - in_program(function)(*arguments))
        assert np.max(difference / scale) <= 8 * SAME_TIME, function.__name__
