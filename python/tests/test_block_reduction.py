"""Sparse elimination of blocks with known zeros, against NumPy's dense solver.

A solution may differ from NumPy's by a small multiple of the size, the condition number of
the row-scaled block and the spacing of the numbers (`plain_linear.rounding`). Factors with
a weak pivot lose up to the growth of their entries more, which `growth` states where a
pattern has such pivots.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.kernels.linear import independent_blocks, reduce_blocks, shifted
from earthsci_integrator.kernels.linear.block_reduction import BlockReduction
from plain_linear import plain_scales, rounding


def ring(size):
    return [(i, j % size) for i in range(size) for j in (i - 1, i + 1)]


def path(size):
    return [(i, j) for i in range(size) for j in (i - 1, i + 1) if 0 <= j < size]


def bordered_column(levels, per=3):
    """Variables per level, coupled to the next levels and to one unknown of the column."""
    last = levels * per
    edges = [
        (k * per + a, m * per + b)
        for k in range(levels)
        for m in range(max(k - 1, 0), min(k + 2, levels))
        for a in range(per)
        for b in range(per)
    ]
    return edges + [edge for i in range(last) for edge in ((i, last), (last, i))]


def acoustic_column(levels):
    """w at levels + 1 faces and phi in the levels, which substitute into w's equations."""
    phi = levels + 1
    edges = [edge for k in range(levels) for edge in ((phi + k, k), (k, phi + k))]
    return edges + [(k + 1, phi + j) for k in range(levels - 1) for j in (k, k + 1)]


SUBSTITUTED = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 2)]
PAIR = [(0, 1), (1, 0)]
PATTERNS = {
    "substituted": (4, SUBSTITUTED),
    "pair": (3, PAIR),
    "tridiagonal": (9, path(9)),
    "ring": (8, ring(8)),
    "bordered column": (37, bordered_column(12)),
    "long acoustic column": (81, acoustic_column(40)),
}


def reduced(size, edges, cells):
    rows, columns = np.array(edges).T
    made = reduce_blocks(np.arange(size * cells), cells, rows, columns)
    assert made is not None
    return made


def dominant(size, edges, cells, rng):
    """Return blocks, indexed (row, column, cell), whose diagonals dominate."""
    blocks = np.zeros((size, size, cells))
    for i, j in edges:
        blocks[i, j] = rng.uniform(-0.5, 0.5, cells)
    blocks[np.arange(size), np.arange(size)] = 1.0 + np.abs(blocks).sum(axis=1)
    return blocks


def solutions(layout, solver, blocks, b):
    @jax.jit
    def program(matrix, b):
        factors, usable = solver.factor(matrix)
        return (
            solver.solve(factors, b),
            solver.solve_transposed(factors, b),
            usable,
            factors.accepted,
        )

    x, y, *flags = program(blocks[layout.rows, layout.columns], b.reshape(-1))
    return np.reshape(x, b.shape), np.reshape(y, b.shape), *map(np.asarray, flags)


def check(blocks, b, x, y, cells=None, growth=1.0):
    for c in range(blocks.shape[2]) if cells is None else cells:
        block = blocks[..., c]
        for matrix, found in ((block, x[:, c]), (block.T, y[:, c])):
            expected = np.linalg.solve(matrix, b[:, c])
            allowed = growth * rounding(matrix) * np.max(np.abs(expected))
            assert np.max(np.abs(found - expected)) <= allowed


@pytest.mark.parametrize("name", PATTERNS)
@pytest.mark.parametrize("cells", [1, 5])
def test_solutions_agree_with_a_dense_solve(name, cells, rng):
    size, edges = PATTERNS[name]
    layout, solver = reduced(size, edges, cells)
    blocks, b = dominant(size, edges, cells, rng), rng.normal(size=(size, cells))
    x, y, usable, accepted = solutions(layout, solver, blocks, b)
    assert np.all(usable) and np.all(accepted)
    check(blocks, b, x, y)


# The elimination itself


def eliminated(reduction, edges):
    """Eliminate a random dominant block in plain Python, and return what is left over."""
    size = reduction.size
    a = dominant(size, edges, 1, np.random.default_rng(1))[..., 0]
    stored = np.zeros((size, size), bool)
    stored[reduction.rows, reduction.columns] = True
    for p, following, below in reduction.pivots:
        for i in below:
            factor = a[i, p] / a[p, p]
            for q in (p, *following):
                a[i, q] -= factor * a[p, q]
        assert np.all(stored | (a == 0.0))
    for p, following, _ in reduction.pivots:
        a[p, [p, *following]] = 0.0
    return a


@pytest.mark.parametrize("name", PATTERNS)
def test_the_pivots_reach_every_entry(name):
    size, edges = PATTERNS[name]
    reduction = BlockReduction.from_pattern(size, *np.array(edges).T)
    assert sorted(pivot.row for pivot in reduction.pivots) == list(range(size))
    assert np.max(np.abs(eliminated(reduction, edges))) < 1e-15 * size


def test_short_rows_are_substituted_first():
    # Row 1 has one entry, as row 0 has, and comes after it. Each leaves row 2 with less.
    reduction = BlockReduction.from_pattern(4, *np.array(SUBSTITUTED).T)
    assert [pivot.row for pivot in reduction.pivots] == [0, 1, 2, 3]
    assert reduction.pivots[0] == (0, (1,), (2,))
    # Eliminating row 0 puts the entry (2, 1) into the pattern.
    assert list(zip(reduction.rows, reduction.columns, strict=True))[reduction.entries :] == [
        (2, 1)
    ]


def test_a_reduction_must_save_work():
    def cost(size, edges):
        reduction = BlockReduction.from_pattern(size, *np.array(edges).T)
        return None if reduction is None else reduction.cost

    def everything(size):
        return [(i, j) for i in range(size) for j in range(size)]

    assert cost(2, PAIR) is None
    assert cost(3, everything(3)) is None
    assert cost(64, [(i, j) for i, j in everything(64) if j != (i + 1) % 64]) is None
    assert cost(37, bordered_column(12)) * 10 < 37**3 / 3
    assert cost(2048, ring(2048)) < 6 * 2048


def test_cells_are_found_from_the_entries():
    rows, columns = np.array([0, 6, 7, 11]), np.array([6, 0, 1, 5])
    assert independent_blocks(12, rows, columns) == 6
    assert independent_blocks(12, np.append(rows, 0), np.append(columns, 4)) == 2
    assert independent_blocks(12, np.append(rows, 0), np.append(columns, 1)) == 1
    assert independent_blocks(12, np.zeros(0, int), np.zeros(0, int)) == 12


# Weak pivots


def test_an_acoustic_column_is_accepted_despite_weak_pivots(rng):
    levels, cells = 40, 2
    size, phi = 2 * levels + 1, levels + 1
    layout, solver = reduced(size, acoustic_column(levels), cells)
    blocks = np.zeros((size, size, cells))
    blocks[np.arange(size), np.arange(size)] = 0.45 + 0.1 * np.arange(cells)
    for k in range(levels):
        blocks[phi + k, k] = -310.0
        blocks[k, phi + k] = 3e-3
        if k + 1 < levels:
            blocks[k + 1, phi + k + 1], blocks[k + 1, phi + k] = 3e-3, -3e-3
    b = rng.normal(size=(size, cells))
    x, y, usable, accepted = solutions(layout, solver, blocks, b)
    assert np.all(usable) and np.all(accepted)
    check(blocks, b, x, y)


@pytest.mark.parametrize(("corner", "taken"), [(1e-3, True), (1e-9, False)])
def test_growth_decides_about_a_weak_pivot(corner, taken, rng):
    size, edges = PATTERNS["bordered column"]
    layout, solver = reduced(size, edges, 3)
    blocks, b = dominant(size, edges, 3, rng), rng.normal(size=(size, 3))
    # The first pivot, so that it is weak when its turn comes, in the middle cell only.
    first = solver.reduction.pivots[0].row
    blocks[first, first, 1] = corner
    x, y, usable, accepted = solutions(layout, solver, blocks, b)
    assert np.all(usable)
    assert accepted.tolist() == [True, taken, True]
    check(blocks, b, x, y, growth=1e3 if taken else 1.0)


@pytest.mark.parametrize("diagonal", [1e-12, 0.0])
def test_a_cell_that_needs_an_exchange_is_solved_densely(diagonal, rng):
    layout, solver = reduced(4, SUBSTITUTED, 2)
    blocks, b = dominant(4, SUBSTITUTED, 2, rng), rng.normal(size=(4, 2))
    blocks[1, 1, 1] = diagonal
    x, y, usable, accepted = solutions(layout, solver, blocks, b)
    assert usable.tolist() == [True, True]
    assert accepted.tolist() == [True, False]
    check(blocks, b, x, y)


def test_an_overflow_after_a_weak_pivot_is_solved_again():
    layout, solver = reduced(3, PAIR, 1)
    blocks = np.array([[0.5, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])[..., None]
    b = np.array([1e308, 0.0, -0.0])[:, None]
    x, y, usable, accepted = solutions(layout, solver, blocks, b)
    assert usable.tolist() == accepted.tolist() == [True]
    np.testing.assert_array_equal(x[:, 0], [0.0, 1e308, 0.0])
    np.testing.assert_array_equal(y[:, 0], [0.0, 1e308, 0.0])


def test_more_dense_cells_than_one_pass_takes(rng):
    cells = 150
    layout, solver = reduced(4, SUBSTITUTED, cells)
    blocks, b = dominant(4, SUBSTITUTED, cells, rng), rng.normal(size=(4, cells))
    blocks[1, 1, 7:] = 0.0
    x, y, usable, accepted = solutions(layout, solver, blocks, b)
    assert np.all(usable)
    np.testing.assert_array_equal(accepted, np.arange(cells) < 7)
    check(blocks, b, x, y)


# Row scaling


def test_rows_are_scaled_as_a_dense_blocks_are(rng):
    size, edges = PATTERNS["bordered column"]
    layout, solver = reduced(size, edges, 3)
    units = 10.0 ** rng.integers(-12, 13, size)
    blocks = units[:, None, None] * dominant(size, edges, 3, rng)
    b = units[:, None] * rng.normal(size=(size, 3))
    factors, _ = solver.factor(jnp.asarray(blocks[layout.rows, layout.columns]))
    expected = np.stack([plain_scales(blocks[..., c]) for c in range(3)], axis=-1)
    np.testing.assert_array_equal(factors.scales, expected)
    assert np.all(factors.accepted)
    x = np.reshape(solver.solve(factors, jnp.asarray(b.reshape(-1))), b.shape)
    for c in range(3):
        scaled = expected[:, c, None] * blocks[..., c]
        exact = np.linalg.solve(scaled, expected[:, c] * b[:, c])
        assert np.max(np.abs(x[:, c] - exact)) <= rounding(scaled) * np.max(np.abs(exact))


def test_a_value_that_scaling_spoils_is_solved_without_it():
    layout, solver = reduced(3, PAIR, 2)
    blocks = np.stack([np.eye(3), 1.5 * 2.0**-1022 * np.eye(3)], axis=-1)
    b = np.full((3, 2), 4.0)
    x, y, usable, _ = solutions(layout, solver, blocks, b)
    assert np.all(usable)
    # 4 / (1.5 * 2**-1022) is out of the range of the numbers, 4 / 1.5 * 2**1022.
    np.testing.assert_array_equal(x, b / blocks[0, 0])
    np.testing.assert_array_equal(y, b / blocks[0, 0])


# Failures, lanes and the size of the program


@pytest.mark.parametrize("bad", ["singular", "infinite", "nan"])
def test_a_bad_cell_is_reported_and_changes_no_other(bad, rng):
    cells, at = 5, 2
    size, edges = PATTERNS["ring"]
    layout, solver = reduced(size, edges, cells)
    blocks, b = dominant(size, edges, cells, rng), rng.normal(size=(size, cells))
    blocks[0, 1, at] = {"singular": 0.0, "infinite": np.inf, "nan": np.nan}[bad]
    if bad == "singular":
        blocks[0, :, at] = 0.0
    x, y, usable, _ = solutions(layout, solver, blocks, b)
    others = [c for c in range(cells) if c != at]
    assert usable.tolist() == [c != at for c in range(cells)]
    check(blocks, b, x, y, others)


def test_each_lane_has_the_result_it_has_alone(rng):
    """A lane that is reduced, one that is solved densely and one that is singular."""
    layout, solver = reduced(4, SUBSTITUTED, 3)
    lanes = np.stack([dominant(4, SUBSTITUTED, 3, rng) for _ in range(3)])
    lanes[1, 1, 1, 0] = 0.0
    lanes[2, 1, :, 2] = 0.0
    matrices = lanes[:, layout.rows, layout.columns]
    b = rng.normal(size=(3, 12))

    def solve(matrix, b):
        factors, usable = solver.factor(matrix)
        return (
            solver.solve(factors, b),
            solver.solve_transposed(factors, b),
            usable,
            factors.accepted,
        )

    together = jax.jit(jax.vmap(solve))(matrices, b)
    for lane in range(3):
        x, y, usable, accepted = jax.jit(solve)(matrices[lane], b[lane])
        np.testing.assert_array_equal(together[2][lane], usable)
        np.testing.assert_array_equal(together[3][lane], accepted)
        good = np.tile(usable, 4)
        for several, alone in zip(together[:2], (x, y), strict=True):
            # The compiler may round the two programs differently.
            np.testing.assert_allclose(several[lane][good], alone[good], rtol=1e-13)
    np.testing.assert_array_equal(together[2], np.arange(9).reshape(3, 3) != 8)


def test_the_program_grows_with_neither_unknowns_nor_cells():
    def operations(size, cells):
        layout, solver = reduced(size, ring(size), cells)

        def program(matrix, b):
            factors, usable = solver.factor(matrix)
            return solver.solve(factors, b), solver.solve_transposed(factors, b), usable

        shape = jax.ShapeDtypeStruct(layout.shape, np.float64)
        b = jax.ShapeDtypeStruct((size * cells,), np.float64)
        return jax.jit(program).lower(shape, b).as_text().count(" = ")

    assert operations(8, 100) == operations(8, 1000) == operations(40, 100)


# The matrix of a method


@pytest.mark.parametrize("masked", [False, True])
def test_the_shifted_matrix(masked, rng):
    size, cells = 4, 2
    layout, _ = reduced(size, SUBSTITUTED, cells)
    jacobian = dominant(size, SUBSTITUTED, cells, rng)
    algebraic = np.isin(np.arange(size * cells), [0, 5]) if masked else None
    mass = np.ones((size, cells))
    if masked:
        mass[0, 0] = mass[2, 1] = 0.0
    made = shifted(layout, jacobian[layout.rows, layout.columns], 8.0, algebraic)
    expected = 8.0 * mass[:, None] * np.eye(size)[..., None] - jacobian
    np.testing.assert_array_equal(made, expected[layout.rows, layout.columns])


def test_dense_batches_compact_once(monkeypatch):
    from earthsci_integrator.kernels.linear.dense_fallback import replaced

    scans = []
    nonzero = jnp.nonzero

    def scan(*args, **kwargs):
        scans.append(kwargs["size"])
        return nonzero(*args, **kwargs)

    monkeypatch.setattr(jnp, "nonzero", scan)
    x = jnp.arange(139)
    with jax.disable_jit():
        result = replaced(x > 3, lambda cells, old: old + 1, x, size=2)
    np.testing.assert_array_equal(result, x + (x > 3))
    assert scans == [x.size]
