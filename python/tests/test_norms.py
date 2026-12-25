"""The weighted error norm, compared with plain Python.

The relative tolerance is 1e-13: the norm is a few additions, divisions and one square root
of terms that do not cancel, so any order of summation agrees to a few units of 1e-16.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.kernels.norms import Tolerances, error_norm, rms_norm
from plain_control import plain_norm

RTOL = 1e-13
STATES = 40


def tolerances(abstol, reltol=1e-3, counted=None, watched=None):
    n = len(abstol)
    counted = np.ones(n, bool) if counted is None else counted
    return Tolerances(
        abstol=jnp.asarray(abstol),
        reltol=jnp.float64(reltol),
        counted=jnp.asarray(counted),
        watched=jnp.asarray(~counted if watched is None else watched),
    )


@pytest.fixture
def step():
    """An error, the states before and after, and an absolute tolerance per state."""
    rng = np.random.default_rng(3)
    magnitude = 10.0 ** rng.uniform(-9, 3, STATES)
    u = magnitude * rng.normal(size=STATES)
    return (
        1e-4 * magnitude * rng.normal(size=STATES),
        u,
        1.1 * u,
        10.0 ** rng.uniform(-9, -3, STATES),
    )


def test_the_norm_of_a_step(step):
    e, u, new, abstol = step
    expected = plain_norm(e, u, new, abstol, 1e-3)
    np.testing.assert_allclose(error_norm(e, u, new, tolerances(abstol)), expected, rtol=RTOL)
    # The larger of the two states scales the error, whichever comes first.
    np.testing.assert_allclose(error_norm(e, new, u, tolerances(abstol)), expected, rtol=RTOL)


def test_a_state_left_out_does_not_count(step):
    e, u, new, abstol = step
    counted = np.arange(STATES) % 3 != 0
    norm = error_norm(e, u, new, tolerances(abstol, counted=counted))
    np.testing.assert_allclose(norm, plain_norm(e, u, new, abstol, 1e-3, counted), rtol=RTOL)
    np.testing.assert_allclose(
        norm,
        error_norm(e[counted], u[counted], new[counted], tolerances(abstol[counted])),
        rtol=RTOL,
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("place", ["error", "new"])
def test_a_value_that_is_not_finite(step, bad, place):
    e, u, new, abstol = (x.copy() for x in step)
    counted = np.arange(STATES) != 5
    (e if place == "error" else new)[5] = bad
    assert math.isnan(error_norm(e, u, new, tolerances(abstol, counted=counted)))
    # In padding it means nothing.
    padded = tolerances(abstol, counted=counted, watched=np.zeros(STATES, bool))
    assert np.isfinite(error_norm(e, u, new, padded))


def test_a_counted_error_that_is_not_finite(step):
    e, u, new, abstol = (x.copy() for x in step)
    for bad in (np.nan, np.inf):
        e[7] = bad
        assert not np.isfinite(error_norm(e, u, new, tolerances(abstol)))


def test_no_counted_state_gives_zero():
    none = np.zeros(3, bool)
    assert rms_norm(jnp.ones(3), jnp.asarray(none)) == 0.0
    assert error_norm(np.ones(3), np.ones(3), np.ones(3), tolerances(np.ones(3), counted=none)) == 0


def test_a_low_precision_state_has_a_double_precision_norm(step):
    e, u, new, abstol = step
    low = [x.astype(np.float32) for x in (e, u, new)]
    norm = error_norm(*low, tolerances(abstol))
    assert norm.dtype == jnp.float64
    np.testing.assert_allclose(norm, plain_norm(*low, abstol, 1e-3), rtol=RTOL)


def test_each_lane_has_the_norm_it_has_alone(step):
    e, u, new, abstol = (x.reshape(4, 10) for x in step)
    e = e.copy()
    e[2, 3] = np.nan
    lanes = Tolerances(
        jnp.asarray(abstol), jnp.float64(1e-3), jnp.ones((4, 10), bool), jnp.zeros((4, 10), bool)
    )
    norms = jax.vmap(error_norm, (0, 0, 0, Tolerances(0, None, 0, 0)))(e, u, new, lanes)
    alone = [error_norm(e[i], u[i], new[i], tolerances(abstol[i])) for i in range(4)]
    np.testing.assert_allclose(norms, alone, rtol=RTOL)
    assert np.isnan(norms).tolist() == [False, False, True, False]


def test_infinite_counted_state_with_finite_error(step):
    e, u, new, abstol = (x.copy() for x in step)
    new[7] = np.inf
    assert not np.isfinite(error_norm(e, u, new, tolerances(abstol)))
