"""Gradients of leaves that locate switching surfaces (spec/methods.md §16.7).

Each step is differentiated on the sides that it was taken on, at the recorded sizes, so where a
surface is has no derivative. Sums of a few hundred terms in another order agree to 1e-12, and
the exact solutions to what the tolerances of the leaves leave.
"""

import json
import math
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from differentiated_plans import CONFORMANCE, adjoint, make_plan
from earthsci_integrator import Capacities, UnsupportedError, gradient, load_plan
from earthsci_integrator.conformance.adjoint_checks import (
    dot_product_mismatch,
    finite_difference_error,
)
from earthsci_integrator.operators.interface import ok
from earthsci_integrator.tableau import tableau
from hand_built import plain_step
from plain_adjoint import EPSILONS, differentiating, differs, with_products
from switching_problem import Switching, spec_for, steps_of


def slope(xp, x, t, side):
    """The rate over p0. The state meets the surface x = 1 going up, and the time 2.5."""
    push = xp.where(side[1] > 0, 0.4 * x, 0.0)
    return xp.where(side[0] < 0, 0.5 + 0.1 * x, 2.0 - 0.3 * x * x) + push


class Scaled(Switching):
    """`slope` times p0."""

    def __init__(self):
        super().__init__(
            lambda xp, u, t, side: slope(xp, u, t, side),
            lambda xp, u, t: xp.stack([u[0] - 1.0, xp.asarray(t - 2.5)]),
            1,
            2,
            state_free=[1],
        )

    def rhs(self, u, p, t, forcing):
        return ok(p[0] * super().rhs(u, p, t, forcing).value)

    def jac(self, u, p, t, forcing):
        return ok(p[0] * super().jac(u, p, t, forcing).value)


def scaled(**options):
    operator = with_products(Scaled())
    by_shifts_too = operator.vjp_p
    # The derivatives by the shifts, which follow the one parameter, are not asked for.
    operator.vjp_p = lambda *arguments: ok(by_shifts_too(*arguments).value[:1])
    return operator, differentiating(spec_for(operator, [0.0], **options), "x0")


def plain_end(steps, u, p):
    """Return the end of the recorded steps, each on the sides of the state it began in."""
    for t, h in steps:
        # A step that ends on a surface can miss it by the width of its bracket.
        side = [1 if u[0] >= 1.0 - 1e-9 else -1, 1 if t >= 2.5 - 1e-9 else -1]
        held = partial(lambda t, side, x, _: p[0] * slope(jnp, x, t, side), t, side)
        u = plain_step(tableau("Tsit5"), held, u, t, h)[0]
    return u[0]


@pytest.mark.parametrize("dt", [None, 1.5])
def test_steps_between_surfaces(dt):
    """A sweep in short spans goes on in the mode that the span before ended in."""
    _, spec = scaled(dt=dt)
    made = gradient(spec)
    steps = steps_of(made.run)
    end, (by_u, by_p) = jax.value_and_grad(lambda u, p: plain_end(steps, u, p), (0, 1))(
        spec.problem.u0, spec.problem.p
    )
    assert math.isclose(made.functional, float(end), rel_tol=1e-12)
    assert differs(made.u0, by_u) <= 1e-12
    assert differs(made.p, by_p) <= 1e-12
    mismatch = dot_product_mismatch(spec, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12

    short = replace(spec.options, capacities=Capacities(accepted_steps=3))
    again = gradient(replace(spec, options=short))
    assert differs(again.u0, made.u0) <= 1e-14
    assert differs(again.p, made.p) <= 1e-14


# Plans


def planned(directory, case, alg, change=lambda model: None, control=None):
    """Return a plan of a switching toy with the gradient of the mean of x."""
    config = json.loads((CONFORMANCE / f"switching/{case}.TRBDF2.run.json").read_text())
    model = json.loads((CONFORMANCE / f"toys/switch_{case}.esm").read_text())
    change(model)
    path = directory / "model.esm"
    path.write_text(json.dumps(model))
    wanted = adjoint("M.x", wrt=("u0", "params:M.*"), reduction="mean")
    config["schedule"] |= {"alg": alg, "linsolve": "dense_lu"}
    config["schedule"]["control"] |= control or {}
    config |= {"model": str(path), "adjoint": wanted}
    return load_plan(make_plan(directory, config), adjoint=wanted)


def named(plan, made):
    return dict(zip(plan.spec.problem.param_names, made.p.tolist(), strict=True))


def at_a_time(first, second):
    """Return a rate that is one expression before t = 75 and another after."""
    return {"op": "ifelse", "args": [{"op": "<", "args": ["t", 75]}, first, second]}


def assert_checked(plan, made):
    mismatch = dot_product_mismatch(plan.spec, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12
    assert finite_difference_error(plan.spec, made, EPSILONS).smallest <= 1e-6


@pytest.mark.parametrize("alg", ["TRBDF2", "Rodas4"])
def test_a_planned_switch_at_a_time(tmp_path, alg):
    """x' = -a x up to t = 75 and -10 a x after, so x(200) = exp(-1325 a) with a = 0.001."""

    def change(model):
        own = model["models"]["M"]
        own["variables"]["x"]["default"] = 1.0
        own["variables"]["a"]["default"] = 0.001
        first, second = ({"op": "*", "args": [-k, "a", "x"]} for k in (1, 10))
        own["equations"][0]["rhs"] = at_a_time(first, second)

    plan = planned(tmp_path, "cross", alg, change)
    made = gradient(plan)
    assert_checked(plan, made)
    end = math.exp(-1.325)
    # The leaf's relative tolerance is 1e-8 for each step.
    assert math.isclose(made.functional, end, rel_tol=1e-5)
    assert math.isclose(named(plan, made)["M.a"], -1325.0 * end, rel_tol=1e-5)
    assert math.isclose(made.u0[0], end, rel_tol=1e-5)


@pytest.mark.parametrize("alg", ["TRBDF2", "Rodas4"])
def test_a_planned_switch_at_a_state(tmp_path, alg):
    """x' = a below x_c and 10 a above, which x reaches at t = 100, a time that is held fixed."""
    plan = planned(tmp_path, "cross", alg)
    made = gradient(plan)
    assert differs(list(named(plan, made).values()), [1100.0, 0.0, 0.0]) <= 1e-9
    np.testing.assert_allclose(made.u0, [1.0], rtol=1e-14)


def test_a_planned_switch_inside_a_sum_over_cells(tmp_path):
    """The product by a scalar parameter sums over the cells, each on its side of the switch."""

    def change(model):
        model["index_sets"] = {"cell": {"kind": "interval", "size": 4}}
        own = model["models"]["M"]
        own["variables"]["x"] |= {"shape": ["cell"], "default": [1.0, 2.0, 3.0, 4.0]}
        own["variables"]["a"]["default"] = 0.001
        own["variables"]["b"]["default"] = 0.002
        x = {"op": "index", "args": ["x", "i"]}
        first, second = ({"op": "*", "args": [-1, name, x]} for name in ("a", "b"))
        own["equations"][0]["rhs"] = {
            "op": "faq",
            "args": [],
            "output_idx": ["i"],
            "ranges": {"i": [1, 4]},
            "expr": at_a_time(first, second),
        }

    plan = planned(tmp_path, "cross", "TRBDF2", change, {"reltol": 1e-7, "abstol": 1e-9})
    made = gradient(plan)
    # x = exp(-75 a - 125 b) x_0, and the error of a derivative is that of the steps.
    of_parameters = named(plan, made)
    assert math.isclose(of_parameters["M.a"], -75.0 * made.functional, rel_tol=1e-4)
    assert math.isclose(of_parameters["M.b"], -125.0 * made.functional, rel_tol=1e-4)


def test_a_step_that_slides_is_refused(tmp_path):
    plan = planned(tmp_path, "slide", "TRBDF2")
    with pytest.raises(UnsupportedError) as error:
        gradient(plan)
    assert error.value.construct.startswith(
        "the adjoint of a step sliding on the switching surface M.x against M.x_c"
    )
    assert error.value.node == "root"
