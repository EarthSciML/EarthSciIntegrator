"""An oracle for gradients: the steps on a tape in plain Python, differentiated by JAX.

It follows a tape record by record and shares no code with the runtime but the coefficient
tables. The operators here get their transposed products from automatic differentiation, so a
test with them checks the methods and the schedule, not the products.

The steps of the implicit methods are in `plain_transposable`.
"""

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator import gradient
from earthsci_integrator.conformance.adjoint_checks import (
    dot_product_mismatch,
    finite_difference_error,
)
from earthsci_integrator.host.tape import LeafRecord, MacroRecord, MapRecord, SolveRecord
from earthsci_integrator.operators.interface import (
    MapEvaluation,
    MapProducts,
    no_document_fault,
    ok,
)
from earthsci_integrator.schedule import (
    Adjoint,
    CheckpointOptions,
    Functional,
    LeafNode,
    ScaleParameter,
    SubcycleNode,
    walk,
)
from earthsci_integrator.tableau import tableau
from hand_built import plain_step
from plain_transposable import ImplicitSteps, Solutions

EPSILONS = (1e-3, 1e-4, 1e-5)


def with_products(operator):
    """Give an operator every transposed product, which JAX derives from its `rhs`."""

    def rhs(u, p, t, forcing):
        return operator.rhs(u, p, t, forcing).value

    def of_time(u, p, t, forcing):
        return jax.jvp(lambda t: rhs(u, p, t, forcing), (t,), (jnp.ones_like(t),))[1]

    def transposed(function, argument):
        def product(u, p, t, forcing, w):
            def value(x):
                return function(*((x, p) if argument == 0 else (u, x)), t, forcing)

            return ok(jax.vjp(value, (u, p)[argument])[1](w)[0])

        return product

    def of_jacobian(argument):
        def product(u, p, t, forcing, mu, v):
            def value(u, p):
                rows = jax.vmap(lambda x: jax.jvp(lambda u: rhs(u, p, t, forcing), (u,), (x,))[1])
                return jnp.sum(mu * rows(v))

            return ok(jax.grad(value, argument)(u, p))

        return product

    operator.vjp_u, operator.vjp_p = transposed(rhs, 0), transposed(rhs, 1)
    operator.ft_vjp_u, operator.ft_vjp_p = transposed(of_time, 0), transposed(of_time, 1)
    operator.hess_u, operator.hess_p = of_jacobian(0), of_jacobian(1)
    operator.reads = operator.writes
    if not hasattr(operator, "jac"):
        writes = np.asarray(operator.writes)

        def jac(u, p, t, forcing):
            return ok(jax.jacfwd(lambda u: rhs(u, p, t, forcing))(u)[:, writes])

        operator.jac, operator.ft = jac, lambda *arguments: ok(of_time(*arguments))
    return operator


class Reset:
    """A map that sets the states above a level to p0 times themselves plus p1 dt, and records
    which."""

    name = "reset"
    param_writes = np.arange(0)

    def __init__(self, states, level):
        self.writes = np.arange(states)
        self.level = level

    def frozen(self, u, p, dt, mask):
        own = u[: self.writes.size]
        return jnp.where(mask != 0, p[0] * own + p[1] * dt, own)

    def apply(self, u, p, t, dt, forcing):
        mask = (u[: self.writes.size] > self.level).astype(jnp.uint8)
        return self.apply_frozen(u, p, t, dt, forcing, mask)

    def apply_frozen(self, u, p, t, dt, forcing, mask):
        return MapEvaluation(self.frozen(u, p, dt, mask), p[:0], mask, no_document_fault())

    def map_vjp(self, u, p, t, dt, forcing, mask, w):
        chosen, count = jnp.where(mask != 0, w, 0.0), self.writes.size
        by_u = jnp.zeros_like(u).at[:count].set(jnp.where(mask != 0, p[0] * w, w))
        by_p = jnp.zeros_like(p).at[0].set(jnp.sum(chosen * u[:count]))
        return MapProducts(by_u, by_p.at[1].set(dt * jnp.sum(chosen)), no_document_fault())


def differentiating(
    spec, variable, over="final", reduction="sum", wrt=("u0", "params:numeric"), every=1, **options
):
    """Return a run with an `adjoint`."""
    adjoint = Adjoint(
        functional=Functional(reduction=reduction, variable=variable, over=over, **options),
        wrt=wrt,
        checkpoint=CheckpointOptions(every=every),
    )
    return replace(spec, config=replace(spec.config, adjoint=adjoint))


def plain_functional(spec, tape):
    """Return the functional of the frozen tape as a function of u0 and p.

    It is to be evaluated and differentiated at the problem's own values, because there the
    implicit stages are linearized: see `plain_transposable.Solutions`.
    """
    solutions = Solutions()
    value = _functional_on(spec, tape, solutions)
    value(spec.problem.u0, spec.problem.p)
    solutions.recorded = True
    return value


def _with_sizes(problem, node, p, sizes):
    """Return the parameters with those that the node binds to a step or an interval."""
    for name, kind in node.bind_dt.items():
        p = jnp.asarray(p).at[problem.param_names.index(name)].set(sizes[kind])
    return p


def _solution(problem, node, record, u, p):
    """Return the unknowns of a recorded solve as a function of the state and the parameters.

    It is one Newton step from the recorded solution, with the elements that it has at a bound
    set to that bound, so its derivative is that of the exact solution.
    """
    operator, equations = (each[node.operator] for each in (problem.operators, problem.algebraic))
    for action in node.method.recover:
        if isinstance(action, ScaleParameter):
            taken = min(action.max, record.recover.count("scale_param"))
            p = p.at[problem.param_names.index(action.name)].multiply(action.by**taken)
    places = operator.writes
    z = jnp.asarray(record.z)
    held, bounds = np.zeros(places.size, bool), jnp.zeros(places.size)
    observeds = {} if equations.observeds is None else equations.observeds.values(u, p)

    def value(source):
        if not isinstance(source, str):
            return source
        if source in problem.param_names:
            return p[problem.param_names.index(source)]
        return observeds[source]

    for name, active in record.active.items():
        own = np.searchsorted(places, problem.layout.positions(name))
        for elements, source in zip(
            (active.lower, active.upper), equations.bounds[name], strict=True
        ):
            chosen = own[list(elements)]
            if chosen.size:
                held[chosen] = True
                whole = jnp.broadcast_to(value(source), own.shape)
                bounds = bounds.at[chosen].set(whole[np.array(elements)])

    def residual(z, u, p):
        g = operator.rhs(u.at[places].set(z), p, 0.0, ()).value
        return jnp.where(held, z - bounds, g)

    fixed = jax.lax.stop_gradient((u, p))
    matrix = jax.jacfwd(lambda z: operator.rhs(fixed[0].at[places].set(z), fixed[1], 0.0, ()).value)
    matrix = jnp.where(held[:, None], jnp.eye(places.size), matrix(z))
    return z - jnp.linalg.solve(matrix, residual(z, u, p))


def _before_limits(config):
    """Return the ids of the nodes that run before the size of their interval is known.

    Those are the children of a `sequence` up to the one that `after` names, and they run over
    an interval of no length.
    """
    found = set()
    for node, after in (
        (config.schedule, config.step.after),
        *((n.child, n.after) for n in walk(config.schedule) if isinstance(n, SubcycleNode)),
    ):
        if after is not None:
            ids = [child.id for child in node.children]
            found.update(ids[: ids.index(after) + 1])
    return found


def _functional_on(spec, tape, solutions):
    problem, functional = spec.problem, spec.config.adjoint.functional
    nodes = {node.id: node for node in walk(spec.config.schedule)}
    weights = np.zeros(problem.u0.size)
    chosen = problem.layout.positions(functional.variable)
    weights[chosen] = 1.0 / chosen.size if functional.reduction == "mean" else 1.0
    integrates = functional.over == "time"
    steps = {
        node.id: ImplicitSteps(problem, node, weights * integrates)
        for node in nodes.values()
        if isinstance(node, LeafNode) and tableau(node.alg).family != "explicit_rk"
    }

    lengths = {
        record.path.split("/")[0]: record.dt
        for record in tape.records
        if isinstance(record, MacroRecord)
    }

    early = _before_limits(spec.config)

    def value(u, p):
        run_p = p
        stages = solutions.of_a_run()
        y, total = jnp.append(u, 0.0), 0.0  # the last element is the integral
        pending = list(spec.output_times)

        def right_hand_side(leaf, p):
            def f(y, t):
                slope = jnp.zeros_like(y)
                for name in leaf.operators:
                    operator = problem.operators[name]
                    slope = slope.at[operator.writes].add(operator.rhs(y[:-1], p, t, ()).value)
                return slope.at[-1].set(weights @ y[:-1] if integrates else 0.0)

            return f

        def reached(t):
            if functional.over == "saveat" and pending and math.isclose(t, pending[0]):
                pending.pop(0)
                return weights @ y[:-1]
            return 0.0

        for record in tape.records:
            if isinstance(record, MacroRecord):
                total += reached(record.t + record.dt)
                continue
            node = nodes[record.path.partition("/")[2].partition("#")[0]]
            sizes = {"node": record.dt, "macro": lengths[record.path.split("/")[0]]}
            if not isinstance(record, LeafRecord) and hasattr(node, "bind_dt"):
                p = _with_sizes(problem, node, run_p, sizes)
            if isinstance(record, SolveRecord):
                new = _solution(problem, node, record, y[:-1], jnp.asarray(p))
                y = y.at[problem.operators[node.operator].writes].set(new)
            elif isinstance(record, MapRecord):
                operator = problem.maps[node.operator]
                dt = 0.0 if node.id in early else record.dt
                new = operator.frozen(y[:-1], p, dt, np.array(record.mask))
                y = y.at[operator.writes].set(new)
            elif isinstance(record, LeafRecord):
                clips = dict(record.clips)
                own = np.unique([problem.operators[name].writes for name in node.operators])
                for k, (t, h) in enumerate(record.steps):
                    p = _with_sizes(problem, node, run_p, {**sizes, "leaf": h})
                    if node.id in steps:
                        y = steps[node.id].take(y, p, t, h, stages)
                    else:
                        y = plain_step(tableau(node.alg), right_hand_side(node, p), y, t, h)[0]
                    if k in clips:
                        y = y.at[own[list(clips[k])]].set(0.0)
                    if node is spec.config.schedule:
                        total += reached(t + h)
        assert functional.over != "saveat" or not pending
        return {"final": weights @ y[:-1], "time": y[-1], "saveat": total}[functional.over]

    return value


def differs(a, b):
    """Return the largest difference relative to the largest element of `b`."""
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(b)))


def assert_gradient_is_right(spec, tolerance=1e-12):
    """Check the gradient of a run in three ways, and return it.

    The oracle and the adjoint sum the same terms in another order, a few hundred of them, so
    they agree to 1e-12, where no linear systems add to that. This is also the bound of
    spec/adjoint.md §7.1 on the dot products. `tolerance` is the bound for the oracle.
    Central differences have an error of the size of epsilon squared, plus rounding over epsilon,
    so the best of three sizes is within 1e-6.
    """
    made = gradient(spec)
    value = plain_functional(spec, made.run.tape)
    start = made.run.checkpoints[0]
    exact, (by_u, by_p) = jax.value_and_grad(value, (0, 1))(start.u, start.p)
    assert abs(made.functional - exact) <= tolerance * abs(exact)
    assert differs(made.u0, by_u) <= tolerance
    asked = np.isfinite(made.p)
    assert differs(made.p[asked], by_p[asked]) <= tolerance
    mismatch = dot_product_mismatch(spec, made)
    assert mismatch.macro_step <= 1e-12
    assert mismatch.whole_run <= 1e-12
    worst = finite_difference_error(spec, made, EPSILONS)
    assert worst.smallest <= 1e-6, worst
    return made
