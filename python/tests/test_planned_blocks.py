"""Planned block storage without a document compiler."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.kernels.linear import make_solver
from earthsci_integrator.operators import planned
from earthsci_integrator.problem import StateLayout
from earthsci_integrator.program.linearization import _leaf_layout
from earthsci_integrator.schedule import LinsolveSpec


def diagonal(shape):
    model = StateLayout.of({"x": shape, "y": shape})
    axes = ["i"] if shape else []
    bands = [
        dict(row=name, col=name, rows=[[1, n] for n in shape], row_idx=axes, col_idx=axes)
        for name in ("x", "y")
    ]
    size = model.size // 2
    document = SimpleNamespace(
        blocks={"JacobianEval.J_1": (0, size), "JacobianEval.J_2": (size, size)}
    )
    return planned.PlannedOperator(
        name="diagonal",
        entry={
            "writes": ["x", "y"],
            "locality": {"class": "pointwise"},
            "structure": {
                "class": "block_diagonal",
                "bands": bands,
                "block": {"vars": ["x", "y"], "ordering": [1, 2]},
            },
        },
        model=model,
        advanced_with=frozenset(),
        right_hand_side=document,
        jacobian=document,
        own_columns_only=False,
        time_derivative=None,
    )


@pytest.mark.parametrize("shape", [(), (1,)])
@pytest.mark.parametrize("kind", ["block_lu", "sparse_block_lu", "static_block_lu"])
def test_one_cell_solver(shape, kind):
    operator = diagonal(shape)
    context = SimpleNamespace(problem=SimpleNamespace(layout=operator.model))
    layout, order = _leaf_layout(
        SimpleNamespace(id="root"), kind, context, operator.writes, [operator]
    )
    assert layout.cells == 1
    solver = make_solver(LinsolveSpec(kind=kind), layout, elimination=order)
    matrix = operator.stored_as(layout)._placement.place(jnp.array([2.0, 4.0]))
    factors, usable = solver.factor(matrix)
    assert np.all(usable)
    np.testing.assert_array_equal(solver.solve(factors, jnp.ones(2)), [0.5, 0.25])


def test_placement_maps_positions_once(monkeypatch):
    operator = diagonal((16,))
    layout = operator.layout
    calls = 0
    original = planned._positions

    def counted(states):
        nonlocal calls
        calls += 1
        return original(states)

    monkeypatch.setattr(planned, "_positions", counted)
    values = jnp.arange(32)
    np.testing.assert_array_equal(operator._placement.place(values), values.reshape(layout.shape))
    assert calls <= 1
    subset = planned.BlockDiagonalLayout(layout.positions[16:], cells=16, block_size=1)
    calls = 0
    placed = operator.stored_as(subset)._placement.place(values)
    np.testing.assert_array_equal(placed, values[16:].reshape(subset.shape))
    assert calls <= 1


def test_rhs_requires_a_hold():
    operator = diagonal(())
    operator.right_hand_side.observeds = ("rate",)
    with pytest.raises(planned.ConfigError, match="held observed 'rate'"):
        operator.rhs(jnp.ones(2), jnp.empty(0), 0.0, ())
