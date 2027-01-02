"""The products of planned operators, against hand-written ones and finite differences."""

import json
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from differentiated_plans import STRUCTURED, adjoint, make_plan, structured_plan, toy_config
from earthsci_integrator import load_plan, toy_problem
from earthsci_integrator.conformance.cases import Plans
from earthsci_integrator.errors import ConfigError
from earthsci_integrator.operators.planned_products import _runs, lattices
from planner import PLANNER, needs_compiler, needs_planner
from test_planned_operators import _ONE_LEAF, SUITE, over_the_model, rosenbrock_case, states

PRODUCTS = ("vjp_u", "vjp_p", "hess_u", "hess_p", "ft_vjp_u", "ft_vjp_p")
FUNCTIONALS = {
    "forced_decay": "Decay.u",
    "van_der_pol/nonstiff": "Oscillator.y",
    "van_der_pol/stiff": "Oscillator.y",
    "robertson": "Kinetics.y1",
    "advection_reaction": "Reaction.A",
}


def evaluated(operator, product, here, w, mu, v):
    """Return a product as a vector over the model state or the parameters."""
    arguments = (mu, v) if product.startswith("hess") else (w,)
    made = getattr(operator, product)(*here, *map(jnp.asarray, arguments))
    assert int(made.fault.check) == -1
    assert made.value.shape == here[0 if product.endswith("u") else 1].shape
    return np.asarray(made.value)


@needs_compiler
@needs_planner
@pytest.mark.parametrize("name", FUNCTIONALS)
def test_planned_and_hand_written_products_agree(name, tmp_path, rng):
    """At random states, parameters, cotangents and directions.

    The two evaluate the same formulas in another order. The tolerance for an operator is that
    of its right-hand side and Jacobian, relative to the sum of the magnitudes of the terms,
    which is that of the product with the magnitudes of the cotangents and the directions.
    """
    case, rtol = rosenbrock_case(name), _ONE_LEAF[name][2]
    wanted = adjoint(FUNCTIONALS[name])
    case = replace(case, run_config={**case.run_config, "adjoint": wanted})
    plans = Plans(SUITE, tmp_path)
    plans.make(case, PLANNER)
    planned = load_plan(plans.of(case), adjoint=wanted).spec.problem
    toy = toy_problem(name)
    order = np.concatenate([planned.layout.positions(state) for state in case.layout])
    to_plan = np.argsort(order)
    names = [parameter.rpartition(".")[2] for parameter in planned.param_names]
    own = [names.index(parameter) for parameter in toy.param_names]
    checked = set()
    for t in (0.0, 0.7):
        for u in states(rng, toy.u0):
            q = toy.p * rng.uniform(0.5, 1.5, toy.p.size)
            p = planned.p.copy()
            p[own] = q
            here = (jnp.asarray(u[to_plan]), jnp.asarray(p), jnp.float64(t), ())
            there = (jnp.asarray(u), jnp.asarray(q), jnp.float64(t), ())
            for each, written in toy.operators.items():
                made = planned.operators[each]
                # Over the model state, in the order of the hand-written problem.
                w, mu = rng.normal(size=u.size), rng.normal(size=(2, u.size))
                v = rng.normal(size=(2, u.size))
                mine = [x[..., to_plan] for x in (w, mu, v)]
                places = order.argsort()[made.writes]
                assert np.array_equal(np.sort(places), np.sort(written.writes))
                for product in PRODUCTS:
                    if not hasattr(made, product):
                        continue
                    found = evaluated(
                        made,
                        product,
                        here,
                        mine[0][made.writes],
                        mine[1][:, made.writes],
                        mine[2],
                    )
                    of_toy = (w[written.writes], mu[:, written.writes], v)
                    expected = evaluated(written, product, there, *of_toy)
                    found = found[order] if product.endswith("u") else found[own]
                    absolute = evaluated(written, product, there, *map(np.abs, of_toy))
                    scale = max(np.max(np.abs(expected)), np.max(np.abs(absolute)), 1e-300)
                    assert np.max(np.abs(found - expected)) <= rtol * scale, (each, product)
                    checked.add((each, product))
    for each, written in toy.operators.items():
        needed = {"vjp_u", "vjp_p", "hess_p"}
        needed |= set() if written.linear_in_u else {"hess_u"}
        needed |= {"ft_vjp_u", "ft_vjp_p"} if written.depends_on_t else set()
        assert needed <= {product for operator, product in checked if operator == each}


@needs_compiler
@needs_planner
@pytest.mark.parametrize("name", STRUCTURED)
def test_products_are_derivatives(name, tmp_path, rng):
    """Of stencils, columns and cells, against central differences of size 1e-5.

    Their error is about 1e-10 of the function's own size plus rounding over 1e-5. The second
    products are compared with differences of the first, and the first with those of the
    right-hand side.
    """
    problem = structured_plan(tmp_path, name).spec.problem
    u = problem.u0 * rng.uniform(0.8, 1.2, problem.u0.size) + 1e-3
    p, t, size = problem.p, 0.3, 1e-5
    checked = set()
    for operator in problem.operators.values():
        w = rng.normal(size=operator.writes.size)
        mu, v = rng.normal(size=(2, w.size)), rng.normal(size=(2, u.size)) * np.abs(u)

        def rhs(u, p, t, operator=operator, w=w):
            return float(w @ np.asarray(operator.rhs(u, p, t, ()).value))

        def of_time(u, p, t, rhs=rhs):
            return (rhs(u, p, t + size) - rhs(u, p, t - size)) / (2 * size)

        def of_jacobian(u, p, t, operator=operator, mu=mu, v=v):
            rows = [np.asarray(operator.vjp_u(u, p, t, (), row).value) for row in mu]
            return float(sum(row @ along for row, along in zip(rows, v, strict=True)))

        for product in PRODUCTS:
            if not hasattr(operator, product):
                continue
            function = {"v": rhs, "f": of_time, "h": of_jacobian}[product[0]]
            made = evaluated(operator, product, (jnp.asarray(u), jnp.asarray(p), t, ()), w, mu, v)
            by_state = product.endswith("u")
            x = u if by_state else p
            for _ in range(2):
                shift = size * rng.normal(size=x.size) * np.abs(x)
                ends = [(u + s, p, t) if by_state else (u, p + s, t) for s in (shift, -shift)]
                change = (function(*ends[0]) - function(*ends[1])) / 2
                scale = max(np.sum(np.abs(made * shift)), size * abs(function(u, p, t)))
                assert abs(change - made @ shift) <= 1e-5 * scale, (operator.name, product)
            checked.add(product)
    assert {"vjp_u", *(["vjp_p", "hess_p"] if p.size else ["hess_u"])} <= checked


@needs_compiler
@needs_planner
def test_the_product_with_a_jacobian_agrees_with_the_matrix(tmp_path, rng):
    """`vjp_u` of a leaf's operators, which have every column, against `jac`."""
    problem = structured_plan(tmp_path, "toy_column_imex/rodas4").spec.problem
    here = (jnp.asarray(problem.u0), jnp.asarray(problem.p), jnp.float64(0.0), ())
    for name in ("vertical", "chemistry"):
        operator = problem.operators[name]
        w = rng.normal(size=operator.writes.size)
        whole = over_the_model(operator, "jac", here)
        found = np.asarray(operator.vjp_u(*here, jnp.asarray(w)).value)
        expected = w @ whole[operator.writes]
        terms = np.abs(w) @ np.abs(whole[operator.writes])
        assert np.all(np.abs(found - expected) <= 1e-14 * np.max(terms))


def split_plan(directory):
    """Return a plan with an operator of an explicit leaf and one of a Rosenbrock leaf."""
    wanted = adjoint("Reaction.A")
    config = toy_config("advection_reaction", SPLIT, wanted, end=0.02, step={"dt": 0.01})
    return make_plan(directory, config), wanted


SPLIT = {
    "sequence": [
        {"leaf": "transport", "alg": "SSPRK33", "dt": "step"},
        {"leaf": "reaction", "alg": "Rodas4", "linsolve": {"block_lu": {}}, "dt": "step"},
    ]
}


@needs_compiler
@needs_planner
def test_the_product_of_an_operator_whose_steps_form_no_jacobian(tmp_path, rng):
    """It comes from its own document, and the Jacobian document is not compiled."""
    plan, wanted = split_plan(tmp_path)
    problem = load_plan(plan, adjoint=wanted).spec.problem
    transport, reaction = problem.operators["transport"], problem.operators["reaction"]
    assert transport.products["vjp_u"].document.path == "derived/transport.vjp_u.esm"
    assert transport.whole_jacobian is None
    assert "vjp_u" not in reaction.products
    assert reaction.whole_jacobian is not None

    toy = toy_problem("advection_reaction")
    u, w = toy.u0, rng.normal(size=transport.writes.size)
    here = (jnp.asarray(problem.p), jnp.float64(0.0), (), jnp.asarray(w))
    # The model's order is Reaction.A, Reaction.B in both.
    assert np.array_equal(problem.u0, u)
    found = np.asarray(transport.vjp_u(jnp.asarray(u), *here).value)
    size = 1e-3
    for _ in range(3):
        # Transport is linear in the state, so a difference of any size is its derivative.
        shift = size * rng.normal(size=u.size)
        ends = [transport.rhs(jnp.asarray(u + s), *here[:3]).value for s in (shift, -shift)]
        change = w @ (np.asarray(ends[0]) - np.asarray(ends[1])) / 2
        assert abs(found @ shift - change) <= 1e-9 * (np.abs(found) @ np.abs(shift))


@needs_compiler
@needs_planner
@pytest.mark.parametrize(("removed", "left"), [("entry", "document"), ("document", "entry")])
def test_a_product_without_its_document_or_its_entry_is_refused(removed, left, tmp_path):
    plan, wanted = split_plan(tmp_path)
    raw = json.loads((plan / "plan.json").read_text())
    if removed == "entry":
        del raw["operators"]["transport"]["vjp_u"]
    else:
        del raw["derived"]["derived/transport.vjp_u.esm"]
        (plan / "derived/transport.vjp_u.esm").unlink()
    (plan / "plan.json").write_text(json.dumps(raw))
    message = f"operator 'transport' has the {left} 'vjp_u' without its {removed}"
    with pytest.raises(ConfigError, match=message):
        load_plan(plan, adjoint=wanted)


# The places of the entries


def entries_of(made):
    """Return all entries of some lattices, one row for each."""
    found = []
    for lattice in made:
        first = np.asarray(lattice.places()).T
        found += [first + step for step in range(lattice.length)]
    return np.concatenate(found)


def grid(nx, ny, nz, shift):
    """The band of a stencil that reads the cell `shift` further along the first dimension."""
    cells = np.arange(nx * ny * nz).reshape(nx, ny, nz, order="F")
    inside = slice(-shift, None) if shift < 0 else slice(0, nx - shift)
    rows = cells[inside].ravel(order="F")
    return np.stack([rows, rows, rows + shift], axis=1)


BANDS = {
    "whole grid": grid(6, 4, 5, 0),
    "without a boundary": grid(6, 4, 5, -1),
    "one column": np.stack([np.arange(8), np.arange(8), np.full(8, 3)], axis=1),
    "a periodic edge": np.stack([np.arange(6), np.arange(6), (np.arange(6) - 1) % 6], axis=1),
    "one entry": np.array([[4, 2, 7]]),
    "nothing": np.empty((0, 3), int),
    "irregular": np.random.default_rng(3).integers(0, 50, (40, 3)),
    "many lengths": np.concatenate(
        [np.arange(n)[:, None] + [100 * n, 200 * n, 300 * n] for n in range(1, 9)]
    ),
}


def test_many_run_lengths_fall_back_without_sorting(monkeypatch):
    points = BANDS["many lengths"]
    monkeypatch.setattr(np, "unique", lambda *_: pytest.fail("sorted all run lengths"))
    [(length, starts)] = _runs(points)
    assert length == 1
    np.testing.assert_array_equal(starts, points)


@pytest.mark.parametrize("name", BANDS)
def test_lattices_hold_every_entry_once(name):
    points = BANDS[name]
    made = lattices([points, points + 1000])
    whole = np.concatenate([points, points + 1000])
    found = entries_of(made) if made else whole
    assert sorted(map(tuple, found.tolist())) == sorted(map(tuple, whole.tolist()))
    result, values, w = np.zeros(5000), np.arange(5000.0), np.arange(5000.0) / 7
    np.add.at(result, whole[:, 2], values[whole[:, 0]] * w[whole[:, 1]])
    summed = jnp.zeros(5000)
    for lattice in made:
        summed = lattice.add_product(summed, jnp.asarray(values), jnp.asarray(w))
    np.testing.assert_allclose(summed, result, rtol=1e-14)


@pytest.mark.parametrize("shift", [0, -1, 2])
def test_the_constants_of_a_lattice_do_not_grow_with_the_grid(shift):
    sizes = set()
    for scale in (1, 3):
        made = lattices([grid(6 * scale, 5 * scale, 4 * scale, shift)])
        sizes.add(sum(lattice.starts.size for lattice in made))
    assert sizes == {3}
