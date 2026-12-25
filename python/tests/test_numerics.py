"""Sums, maxima and operator calls."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.numerics import call_operator, maximum_with_nan, total

LENGTHS = [1, 2, 3, 5, 8, 100, 1001, 65537]


@pytest.mark.parametrize("length", LENGTHS)
def test_total_is_accurate(rng, length):
    x = rng.uniform(-1, 1, length)
    # Each term meets at most ceil(log2(length)) + 1 roundings.
    bound = (math.ceil(math.log2(length)) + 1) * np.finfo(float).eps * math.fsum(np.abs(x))
    assert abs(float(jax.jit(total)(x)) - math.fsum(x)) <= bound


def test_total_of_nothing_is_zero():
    assert total(jnp.zeros(0)) == 0.0
    assert total(jnp.zeros((0, 3))).shape == (3,)


def test_total_adds_adjacent_pairs():
    # In any order that does not first cancel the neighbours, the ones are lost.
    big = 1e17
    assert jax.jit(total)(jnp.array([big, -big, 1.0, 1.0, big, -big, 1.0])) == pytest.approx(3.0)


def test_total_over_an_axis(rng):
    x = rng.uniform(0, 1, (7, 4, 9))
    for axis in (0, 1, 2, -1):
        np.testing.assert_allclose(total(x, axis=axis), x.sum(axis=axis), rtol=1e-14)
    np.testing.assert_allclose(jax.vmap(total)(x[0]), x[0].sum(axis=1), rtol=1e-14)


@pytest.mark.parametrize("length", [3, 6, 13, 100])
@pytest.mark.parametrize("padding", [1, 2, 7, 64])
def test_total_ignores_trailing_zeros(rng, length, padding):
    # Terms that nearly cancel, so that another order of the sum would show.
    x = rng.uniform(-1, 1, length) * 10.0 ** rng.uniform(0, 12, length)
    padded = np.concatenate([x, np.zeros(padding)])
    alone, with_zeros = float(jax.jit(total)(x)), float(jax.jit(total)(padded))
    assert with_zeros == pytest.approx(alone, rel=1e-15, abs=0)


def test_total_repeats_exactly(rng):
    compiled = jax.jit(total)
    x = jnp.asarray(rng.uniform(-1, 1, 10_007))
    first = np.asarray(compiled(x))
    for _ in range(5):
        assert np.asarray(compiled(x)).tobytes() == first.tobytes()


def test_maximum_with_nan():
    x = jnp.array([1.0, jnp.nan, 2.0, jnp.nan, -jnp.inf])
    y = jnp.array([3.0, 1.0, jnp.nan, jnp.nan, -1.0])
    expected = [3.0, np.nan, np.nan, np.nan, -1.0]
    np.testing.assert_array_equal(maximum_with_nan(x, y), expected)
    np.testing.assert_array_equal(jax.jit(maximum_with_nan)(x, y), expected)


def _operations(function, *arguments) -> float:
    return jax.jit(function).lower(*arguments).compile().cost_analysis()["flops"]


def test_an_operator_is_evaluated_once_per_call():
    """Each stage reads all the stages before it, as in a Runge–Kutta step."""

    def operator(u):
        gradient = jnp.concatenate([u[1:] - u[:-1], u[:1] - u[-1:]])
        value = u
        for _ in range(10):
            value = value * gradient + u
        return value

    def step(u, stages):
        slopes = []
        for _ in range(stages):
            argument = u
            for slope in slopes:
                argument = argument + 0.1 * slope
            slopes.append(call_operator(operator, argument))
        for slope in slopes:
            u = u + 0.1 * slope
        return u

    size = 1000
    u = jnp.ones(size)
    for stages in (2, 4, 6):
        # The sums of the stages: a product and a sum per slope read.
        sums = 2 * size * (stages * (stages - 1) / 2 + stages)
        expected = stages * _operations(operator, u) + sums
        assert _operations(lambda u, stages=stages: step(u, stages), u) <= 1.05 * expected


def test_call_operator_passes_structures_through():
    result = jax.jit(
        lambda x: call_operator(lambda a, b: {"sum": a + b, "pair": (a, b)}, x, b=2 * x)
    )(jnp.float64(1.5))
    assert (result["sum"], *result["pair"]) == (4.5, 1.5, 3.0)
