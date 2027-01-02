"""The `split_explicit` node: its steps against plain Python, its order, its counts, how it
fails, and what is refused.

The model is a column of a compressible fluid in miniature: `push` accelerates `u` and only
reads `th`, `sound` couples `w` and `th` stiffly, and slow operators transport everything
and a tracer `q` that no fast operator writes. All its formulas are polynomials, so the plain
steps have exact Jacobians.
"""

import re
from dataclasses import replace
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import build_run
from earthsci_integrator import run as run_built
from earthsci_integrator.errors import ConfigError, UnsupportedError
from earthsci_integrator.operators.interface import ok
from earthsci_integrator.problem import Problem, RunOptions, StateLayout
from earthsci_integrator.program.carry import Interval, Local, initial_carry, make_interval
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.program.status import ReturnCode
from earthsci_integrator.schedule import (
    ForwardBackward,
    FrozenOperator,
    ImplicitAfter,
    PrecisionRoles,
    SplitExplicitNode,
)
from earthsci_integrator.tableau import tableau
from earthsci_integrator.time_arithmetic import fires_in
from hand_built import Formula, context_of, inputs_of, plain_step, run, with_operators
from plain_split import PlainSplit, Term

EXACT = 1e-13
"""One step takes the same operations as plain Python, up to their order: a few dozen
roundings of numbers near 1, damped or kept by the solves."""

LAYERS = 4
U, W, TH, Q = (np.arange(LAYERS) + LAYERS * i for i in range(4))
CS, KAPPA, SIZE, MACRO = range(4)

OBSERVEDS = {
    "drag": lambda xp, u, p, t, o: 0.3 * u[W] * u[W] + 0.1 * t,
    "divergence": lambda xp, u, p, t, o: u[TH] - 0.5 * u[W] + o("drag"),
    "memory": lambda xp, u, p, t, o: 0.2 * u[TH] * u[W],
    "flux": lambda xp, u, p, t, o: u[W] * u[Q] + p[SIZE] * u[U],
    "origin": lambda xp, u, p, t, o: u[Q] * (1.0 + t) + p[SIZE],
}


def shifted(xp, x):
    return xp.roll(x, 1) - x


def term(name, writes, value, reads=None, observeds=()):
    return Term(name, np.asarray(writes), value, reads, OBSERVEDS, tuple(observeds))


def sound(xp, u, p, t, o):
    w = -p[CS] * shifted(xp, u[TH]) - 0.4 * u[W] ** 3
    th = p[CS] * shifted(xp, u[W]) - 0.5 * u[TH] + 0.1 * u[U] * t
    return xp.concatenate([w, th])


def given_sound(xp, u, p, t, o):
    more = xp.concatenate([o("divergence"), o("memory") - o("drag")])
    return sound(xp, u, p, t, o) + more


TERMS = [
    term(
        "transport",
        np.arange(16),
        lambda xp, u, p, t, o: xp.concatenate(
            [0.3 * shifted(xp, u[part]) * (u[U] + 0.2 * t) for part in (U, W, TH, Q)]
        ),
    ),
    term("mixing", Q, lambda xp, u, p, t, o: p[KAPPA] * shifted(xp, u[Q]) * u[TH]),
    term("push", U, lambda xp, u, p, t, o: 2.0 * shifted(xp, u[TH]) + t, reads=TH),
    term("sound", [*W, *TH], sound),
    term("given_sound", [*W, *TH], given_sound, observeds=["drag", "divergence", "memory"]),
    term("cooling", [*TH, *Q], lambda xp, u, p, t, o: -0.2 * u[8:16] * (1 + t)),
    term("kick", W, lambda xp, u, p, t, o: 0.5 * u[U] - t),
    term("fallout", Q, lambda xp, u, p, t, o: -0.3 * u[Q] ** 2 * (1 + p[SIZE]) + p[MACRO]),
    term(
        "fluxes",
        Q,
        lambda xp, u, p, t, o: shifted(xp, o("flux")) + o("origin") * u[Q],
        observeds=["flux", "origin"],
    ),
    term("rain", Q, lambda xp, u, p, t, o: -0.7 * u[Q] * u[TH] + t + p[SIZE]),
    term("heating", [*TH, *Q], lambda xp, u, p, t, o: 0.1 * u[8:16] ** 2 + p[SIZE] + p[MACRO]),
    term("damper", W, lambda xp, u, p, t, o: -8.0 * u[W] * (1 + u[W] ** 2) - p[SIZE] * u[U]),
    term("given_damper", W, lambda xp, u, p, t, o: -8.0 * u[W] + o("memory"), None, ["memory"]),
]


class Limiter:
    """A map that scales the tracer and shifts `u`."""

    name = "limiter"
    writes = np.array([*U, *Q])
    param_writes = np.zeros(0, int)

    def apply(self, u, p, t, dt, forcing):
        xp = jnp if isinstance(u, jax.Array) else np
        return ok(xp.concatenate([u[U] + dt * u[Q], u[Q] * (1 - 0.1 * t) + p[SIZE] + p[MACRO]]))


def fluid(**changes):
    layout = StateLayout.of({name: (LAYERS,) for name in ("u", "w", "th", "q")})
    settings = {
        "name": "fluid",
        "layout": layout,
        "u0": 0.8 + 0.4 * np.sin(1.0 + 2.0 * np.arange(16)),
        "param_names": ("cs", "kappa", "size", "macro"),
        "p": np.array([25.0, 0.4, 0.05, 0.07]),
        "tspan": (0.0, 1.0),
        "operators": {operator.name: operator for operator in TERMS},
        "maps": {"limiter": Limiter()},
    }
    return Problem(**{**settings, **changes})


def split(**options):
    settings = {"slow": ("transport", "mixing"), "fast": ("push", "sound"), "substeps": 4}
    return SplitExplicitNode(id="split", **{**settings, **options})


LINEARIZED = ForwardBackward(implicit_solve="linearized")
STAGE = ForwardBackward(implicit_solve="linearized", jacobian="stage")
BOTH_SIZES = {"size": "leaf", "macro": "macro"}

NODES = {
    "converged": split(),
    "linearized": split(fast_alg=LINEARIZED),
    "stage Jacobian": split(fast_alg=STAGE, substeps=6),
    "backward Euler": split(fast_alg=ForwardBackward(epssm=1.0)),
    "explicit": split(fast_alg=ForwardBackward(vertical="explicit")),
    "two substeps": split(substeps=2),
    "frozen": split(frozen=(FrozenOperator("cooling"),), frozen_first=("kick",)),
    "scalars": split(
        scalar=("fallout",), scalar_last=("rain",), bind_dt=BOTH_SIZES,
        scalar_bind_dt={"rain": {"size": "macro"}},
    ),
    "one scalar list": split(scalar=("fallout",)),
    "finish and map": split(
        finish_last=("heating",), finish_bind_dt={"heating": BOTH_SIZES},
        stage_map=("limiter",), stage_map_bind_dt={"limiter": BOTH_SIZES},
    ),
    "implicit after": split(
        implicit_after=(ImplicitAfter("damper", "sound", ("th",)),),
        implicit_after_bind_dt={"damper": {"size": "leaf"}},
    ),
    "implicit after backward Euler": split(
        fast_alg=ForwardBackward(epssm=1.0),
        implicit_after=(ImplicitAfter("damper", "sound", ("th",)),),
    ),
    "implicit after a forward step": split(
        fast_alg=ForwardBackward(vertical="explicit"),
        implicit_after=(ImplicitAfter("damper", "sound", ("th",)),),
    ),
    "implicit after without reform": split(
        fast_alg=STAGE, implicit_after=(ImplicitAfter("damper", "sound"),)
    ),
    "observeds": split(
        fast=("push", "given_sound"), hold=("drag",), lag=("divergence",), carry=("memory",),
        implicit_after=(ImplicitAfter("given_damper", "given_sound", ("th",)),),
    ),
    "held in the first stage": split(
        fast=("push", "given_sound"), fast_alg=LINEARIZED,
        hold=("drag", "memory"), hold_first=("drag",),
    ),
    "averages": split(
        scalar=("fluxes",), average=("flux",), step_start=("origin",),
        bind_dt={"size": "leaf"},
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", NODES)
def test_a_step_is_that_of_plain_python(name):
    node, problem = NODES[name], fluid()
    t0, t1 = 0.2, 0.26
    plain = PlainSplit(node, problem)
    expected = plain.step(problem.u0, t0, t1)
    end = run(problem, node, t0=t0, t1=t1)
    assert int(end.status.code) == ReturnCode.Success
    np.testing.assert_allclose(end.u, expected, rtol=EXACT, atol=EXACT)
    work = jax.tree.map(lambda total: int(total[0]), end.counts.work)
    assert (work.rhs, work.jacobians, work.factorizations) == (
        plain.work.rhs,
        plain.work.jacobians,
        plain.work.jacobians,
    )
    assert work.newton_solves == plain.work.newton_solves
    assert work.newton_iterations == plain.work.newton_iterations
    # Its steps are not a leaf's: the tape has none of them.
    assert (int(end.counts.accepted[0]), int(end.counts.rejected[0])) == (0, 0)


def test_each_option_changes_the_step():
    """Otherwise the comparison with plain Python could miss one that both leave out."""
    steps = {name: np.asarray(run(fluid(), node, t1=0.06).u) for name, node in NODES.items()}
    names = list(steps)
    for i, one in enumerate(names):
        for other in names[:i]:
            assert np.max(np.abs(steps[one] - steps[other])) > 1e-9, (one, other)


def test_the_work_of_a_step():
    """2 substeps after a third, half and whole step make 1 + 2 + 4 = 7 of a step's 4."""
    counts = run(fluid(), split(fast_alg=STAGE), t1=0.06).counts.work
    # A slow call a stage, and one of each fast operator a substep. A matrix a stage.
    assert int(counts.rhs[0]) == 3 + 2 * 7
    assert (int(counts.jacobians[0]), int(counts.factorizations[0])) == (3, 3)
    counts = run(fluid(), split(fast_alg=LINEARIZED), t1=0.06).counts.work
    assert (int(counts.jacobians[0]), int(counts.factorizations[0])) == (7, 7)


def test_every_stage_ends_exactly_where_the_step_formula_says(host_callbacks):
    """The fast operator records the times it is called at, by a callback."""
    seen = []

    def record(xp, u, p, t, o):
        jax.debug.callback(lambda t: seen.append(float(t)), t, ordered=True)
        return jnp.zeros(LAYERS)

    clocked = term("clocked", U, record)
    problem = with_operators(fluid(), clocked)
    # Backward Euler calls its operator at the end of each substep, and its Jacobian at the
    # start.
    node = split(fast=("clocked",), fast_alg=ForwardBackward(epssm=1.0), substeps=6)
    t0, t1 = 0.1, 0.8
    end = run(problem, node, t0=t0, t1=t1)
    jax.block_until_ready(end.u)
    jax.effects_barrier()
    whole = t1 - t0
    for time in (t0 + whole / 3, t0 + 0.5 * whole, t0 + whole):
        assert time in seen
    plain = PlainSplit(split(fast=("push",), substeps=6), problem)
    plain.step(problem.u0, t0, t1)
    # The others agree to a rounding: the compiler may fuse the product and the sum in them.
    times = np.array(plain.substeps).ravel()
    assert all(np.min(np.abs(times - time)) < 2e-16 for time in seen)
    assert all(np.min(np.abs(np.array(seen) - time)) < 2e-16 for time in times)


def rk3(f, u, t, h):
    """The three stages of Wicker and Skamarock."""
    first = u + h / 3 * f(u, t)
    second = u + h / 2 * f(first, t + h / 3)
    return u + h * f(second, t + h / 2)


def without_fast_terms(problem, names):
    nothing = term("nothing", W, lambda xp, u, p, t, o: 0.0 * u[W], reads=W)
    problem = with_operators(problem, nothing)

    def f(u, t):
        total = np.zeros_like(u)
        for name in names:
            operator = problem.operators[name]
            total[operator.writes] += operator(np, u, problem.p, t, {})
        return total

    return problem, split(slow=names, fast=("nothing",)), f


def test_without_fast_terms_it_is_the_three_stage_method():
    problem, node, f = without_fast_terms(fluid(), ("transport", "mixing"))
    end = run(problem, node, t0=0.2, t1=0.5)
    np.testing.assert_allclose(end.u, rk3(f, problem.u0, 0.2, 0.3), rtol=EXACT, atol=EXACT)


def integrate(problem, node, steps, t1=0.4):
    context = context_of(problem, node)
    function = build_node(node, context)
    carry = initial_carry(context, problem.u0, problem.p, 0.0, samples=0)

    step = jax.jit(
        lambda carry, a, b: function(carry, Local(), make_interval(a, b), inputs_of())[0]
    )
    for a, b in pairwise(np.linspace(0.0, t1, steps + 1)):
        carry = step(carry, jnp.float64(a), jnp.float64(b))
    assert int(carry.status.code) == ReturnCode.Success
    return np.asarray(carry.u)


def observed_orders(problem, node, steps):
    """Return the orders from differences between runs with twice the steps each."""
    ends = [integrate(problem, node, n) for n in steps]
    errors = [np.linalg.norm(a - b) for a, b in pairwise(ends)]
    return [np.log2(a / b) for a, b in pairwise(errors)]


def test_the_order_of_accuracy():
    """§17: without fast terms second order, and third if the slow ones are linear. With
    both, first order at a fixed number of substeps."""
    problem, node, _ = without_fast_terms(fluid(), ("transport", "mixing"))
    np.testing.assert_allclose(observed_orders(problem, node, (20, 40, 80, 160)), 2.0, atol=0.15)
    linear = term("linear", np.arange(16), lambda xp, u, p, t, o: 2.0 * shifted(xp, u))
    problem, node, _ = without_fast_terms(with_operators(fluid(), linear), ("linear",))
    np.testing.assert_allclose(observed_orders(problem, node, (10, 20, 40, 80)), 3.0, atol=0.15)
    mild = fluid(p=np.array([2.0, 0.4, 0.0, 0.0]))
    orders = observed_orders(mild, split(), (40, 80, 160, 320))
    np.testing.assert_allclose(orders, 1.0, atol=0.15)


def test_a_frozen_operator_with_a_period_is_held_between_its_firing_times():
    node = split(frozen=(FrozenOperator("cooling", 0.1, 0.05), FrozenOperator("kick")))
    problem = fluid()
    plain, u = PlainSplit(node, problem), problem.u0
    context = context_of(problem, node)
    carry = initial_carry(context, problem.u0, problem.p, 0.0, samples=0)
    assert np.all(np.isnan(carry.held[0]))
    changes = []
    for t0, t1 in pairwise(np.arange(9) * 0.03):
        before = carry.held[0]
        carry = run(problem, node, t0=t0, t1=t1, carry=carry)
        u = plain.step(u, t0, t1)
        # The tolerance grows with the steps, whose errors the stiff part does not amplify.
        np.testing.assert_allclose(carry.u, u, rtol=8 * EXACT, atol=8 * EXACT)
        changes.append(not np.array_equal(before, carry.held[0], equal_nan=True))
    # The first step, and those that contain 0.05 and 0.15.
    assert changes == [True, True, False, False, False, True, False, False]


@pytest.mark.parametrize("xp", [np, jnp])
def test_whether_a_period_fires_in_an_interval(xp):
    def fires(period, phase, t0, t1):
        return bool(fires_in(xp, period, phase, xp.asarray(t0), xp.asarray(t1)))

    assert fires(6.0, 0.0, 0.0, 1.0)
    assert not fires(6.0, 0.0, 1.0, 6.0)
    assert fires(6.0, 0.0, 6.0, 7.0)
    # No firing time comes before the phase.
    assert not fires(6.0, 9.0, 2.0, 5.0)
    assert fires(6.0, 9.0, 2.0, 10.0)
    # Every time k * 0.1 is found in the step that starts at it and not in the one before.
    for k in range(1, 200):
        time = k * 0.1
        assert fires(0.1, 0.0, time, time + 0.01)
        assert not fires(0.1, 0.0, time - 0.01, time)


def test_macro_and_node_sizes_differ_below_a_macro_step():

    problem = fluid()
    node = split(
        scalar=("fallout",), bind_dt=BOTH_SIZES, stage_map=("limiter",),
        stage_map_bind_dt={"limiter": BOTH_SIZES},
    )  # fmt: skip
    context = context_of(problem, node)
    carry = initial_carry(context, problem.u0, problem.p, 0.0, samples=0)
    interval = Interval(*(jnp.float64(x) for x in (0.2, 0.26, 0.26 - 0.2, 0.5)))
    end, _ = jax.jit(build_node(node, context))(carry, Local(), interval, inputs_of())
    expected = PlainSplit(node, problem).step(problem.u0, 0.2, 0.26, macro=0.5)
    np.testing.assert_allclose(end.u, expected, rtol=EXACT, atol=EXACT)


def test_lanes_advance_together():
    """Under `vmap` each lane takes the step it takes alone, also when another one fails."""

    problem, node = fluid(), split(fast_alg=STAGE)
    context = context_of(problem, node)
    function = build_node(node, context)
    interval = make_interval(jnp.float64(0.0), jnp.float64(0.06))

    def step(u):
        carry = initial_carry(context, u, problem.p, 0.0, samples=0)
        return function(carry, Local(), interval, inputs_of())[0]

    states = jnp.stack([problem.u0, 1.1 * problem.u0, jnp.full(16, jnp.nan)])
    together = jax.jit(jax.vmap(step))(states)
    for lane in range(2):
        alone = jax.jit(step)(states[lane])
        np.testing.assert_allclose(together.u[lane], alone.u, rtol=EXACT, atol=EXACT)
    np.testing.assert_array_equal(
        together.status.code, [ReturnCode.Success, ReturnCode.Success, ReturnCode.Unstable]
    )


# Failures


def test_a_failed_step_leaves_the_state_at_its_start():
    late = Formula("late", Q, lambda u, p, t: jnp.where(t > 0.02, jnp.inf, 1.0) * u[Q])
    problem = with_operators(fluid(), late)
    end = run(problem, split(slow=("late",)), t1=0.06)
    assert int(end.status.code) == ReturnCode.Unstable
    np.testing.assert_array_equal(end.u, problem.u0)
    # Nothing is counted after the stage that failed, the third.
    whole = run(fluid(), split(slow=("mixing",)), t1=0.06)
    assert int(end.counts.work.rhs[0]) <= int(whole.counts.work.rhs[0])


def test_newton_iterations_that_do_not_converge_end_the_step():
    # x = x0 + h theta (1 + x^2) has no real solution for this step.
    square = term("square", W, lambda xp, u, p, t, o: 1e3 * (1.0 + u[W] ** 2))
    problem = with_operators(fluid(), square)
    end = run(problem, split(fast=("square",)), t1=1.0)
    assert int(end.status.code) == ReturnCode.ConvergenceFailure
    np.testing.assert_array_equal(end.u, problem.u0)


def test_a_matrix_that_cannot_be_factored_ends_the_step():
    # 1 / (h theta) - J is zero at theta = 1 for the first stage's substep, h = 0.5.
    grow = term("grow", W, lambda xp, u, p, t, o: 2.0 * u[W])
    problem = with_operators(fluid(), grow)
    options = {"epssm": 1.0, "implicit_solve": "linearized"}
    end = run(problem, split(fast=("grow",), fast_alg=ForwardBackward(**options)), t1=1.5)
    assert int(end.status.code) == ReturnCode.Unstable


@pytest.mark.parametrize("role", ["slow", "fast", "frozen", "frozen_first", "scalar"])
def test_a_failed_document_check_ends_the_step(role):
    states = W if role == "fast" else Q
    checked = Formula("checked", states, lambda u, p, t: -u[states], lambda u, t: t < -1.0)
    problem = with_operators(fluid(), checked)
    names = (FrozenOperator("checked"),) if role == "frozen" else ("checked",)
    explicit = ForwardBackward(vertical="explicit")
    end = run(problem, split(fast_alg=explicit, **{role: names}), t1=0.06)
    assert int(end.status.code) != ReturnCode.Success
    assert (int(end.status.document), int(end.status.check)) == (1, 4)
    np.testing.assert_array_equal(end.u, problem.u0)


# What is refused

INVALID = {
    "even": {"substeps": 3},
    "both slow and fast": {"slow": ("transport", "sound")},
    "slow names something twice": {"slow": ("mixing", "mixing")},
    "both fast and scalar": {"scalar": ("push",)},
    "both slow and scalar_last": {"scalar": ("fallout",), "scalar_last": ("mixing",)},
    "both slow and finish_last": {"finish_last": ("mixing",)},
    "both frozen and finish_last": {
        "frozen": (FrozenOperator("cooling"),),
        "finish_last": ("cooling",),
    },
    "both slow and frozen_first": {"frozen_first": ("mixing",)},
    "both frozen and frozen_first": {
        "frozen": (FrozenOperator("kick"),),
        "frozen_first": ("kick",),
    },
    "both slow and implicit_after": {"implicit_after": (ImplicitAfter("mixing", "sound"),)},
    "implicit_after names something twice": {
        "implicit_after": (ImplicitAfter("damper", "sound"),) * 2
    },
    "not fast": {"implicit_after": (ImplicitAfter("damper", "mixing"),)},
    "writes a state that 'push' does not": {"implicit_after": (ImplicitAfter("damper", "push"),)},
    "'w' in reform": {"implicit_after": (ImplicitAfter("damper", "sound", ("w",)),)},
    "'q' in reform": {"implicit_after": (ImplicitAfter("damper", "sound", ("q",)),)},
    "'given_sound' writes a state of an earlier one": {"fast": ("sound", "given_sound")},
    "'kick' writes a state of a fast one": {"scalar": ("kick",)},
    "write other states": {"scalar": ("fallout",), "scalar_last": ("heating",), "fast": ("push",)},
    "hold_first names what hold does not": {"hold_first": ("drag",)},
    "both hold and lag": {"fast": ("given_sound",), "hold": ("drag",), "lag": ("drag",)},
    "both average and step_start": {
        "scalar": ("fluxes",),
        "average": ("flux",),
        "step_start": ("flux",),
    },
    "'flux' of hold": {"fast": ("given_sound",), "hold": ("flux",)},
    "'drag' of average": {"scalar": ("fluxes",), "average": ("drag",)},
    "needs vertical": {
        "fast_alg": ForwardBackward(vertical="explicit", implicit_solve="linearized")
    },
    "needs implicit_solve": {"fast_alg": ForwardBackward(jacobian="stage")},
    "epssm": {"fast_alg": ForwardBackward(epssm=1.5)},
    "scalar_bind_dt": {"scalar_bind_dt": {"mixing": {"size": "leaf"}}},
    "finish_bind_dt": {"finish_bind_dt": {"mixing": {"size": "leaf"}}},
    "stage_map_bind_dt": {"stage_map_bind_dt": {"limiter": {"size": "leaf"}}},
    "implicit_after_bind_dt": {"implicit_after_bind_dt": {"damper": {"size": "leaf"}}},
}


@pytest.mark.parametrize("message", INVALID)
def test_an_invalid_node_is_refused(message):
    node = split(**INVALID[message])
    with pytest.raises(ConfigError, match=f"'split'.*split_explicit_invalid.*{message}"):
        build_node(node, context_of(fluid(), node))


@pytest.mark.parametrize(
    ("code", "options"),
    [
        ("operator_undefined", {"slow": ("absent",)}),
        ("operator_undefined", {"stage_map": ("absent",)}),
        ("operator_kind_mismatch", {"slow": ("limiter",)}),
        ("operator_kind_mismatch", {"stage_map": ("mixing",)}),
        ("name_unresolved", {"bind_dt": {"absent": "leaf"}}),
        ("name_unresolved", {"implicit_after": (ImplicitAfter("damper", "sound", ("no",)),)}),
    ],
)
def test_a_name_that_the_problem_lacks_is_refused(code, options):
    node = split(**options)
    with pytest.raises(ConfigError, match=code):
        build_node(node, context_of(fluid(), node))


def test_a_stage_map_that_writes_parameters_is_refused():
    writer = Limiter()
    writer.param_writes = np.array([0])
    node = split(stage_map=("limiter",))
    problem = replace(fluid(), maps={"limiter": writer})
    with pytest.raises(ConfigError, match=r"split_explicit_invalid.*writes parameters"):
        build_node(node, context_of(problem, node))


@pytest.mark.parametrize("key", ["hold", "lag", "carry", "average", "step_start"])
def test_an_operator_that_cannot_be_given_observeds_is_named(key):
    plain = Formula("plain", W, lambda u, p, t: -u[W])
    scalar = Formula("plain_scalar", Q, lambda u, p, t: -u[Q])
    problem = with_operators(fluid(), plain, scalar)
    node = split(fast=("plain",), scalar=("plain_scalar",), **{key: ("drag",)})
    with pytest.raises(UnsupportedError, match=f"{key} with operator 'plain") as error:
        build_node(node, context_of(problem, node))
    assert error.value.node == "split"


@pytest.mark.parametrize("name", ["default", "split", "sound"])
def test_a_low_precision_is_refused(name):
    node = split()
    context = context_of(fluid(), node, precision={name: PrecisionRoles(state="f32")})
    with pytest.raises(UnsupportedError, match="a precision other than f64"):
        build_node(node, context)


# Whole runs

SPLIT = {
    "slow": ["transport", "mixing"],
    "fast": ["push", "sound"],
    "alg": "WRF_RK3",
    "substeps": 4,
}


def config_of(schedule, **settings):
    base = {"esm_integrator": "0.1.0", "model": "toy:fluid", "step": {"dt": 0.05}}
    return {**base, "schedule": schedule, **settings}


def test_a_run_from_a_configuration():
    raw = config_of(
        {
            "sequence": [
                {"id": "dynamics", "split_explicit": {**SPLIT, "frozen": [
                    {"every": "cooling", "period": 0.1}
                ]}},
                {"id": "chemistry", "leaf": "fallout", "alg": "SSPRK33", "dt": "step"},
            ]
        }
    )  # fmt: skip
    built = build_run(fluid(), raw, tspan=(0.0, 0.15), options=RunOptions(history=True))
    result = run_built(built)
    assert result.succeeded
    problem, u = fluid(), fluid().u0
    plain = PlainSplit(built.config.schedule.children[0], problem)
    fallout = problem.operators["fallout"]

    def react(u, t):
        value = np.zeros_like(u)
        value[fallout.writes] = fallout(np, u, problem.p, t, {})
        return value

    for t0, t1 in pairwise(np.arange(4) * 0.05):
        u, _, _ = plain_step(tableau("SSPRK33"), react, plain.step(u, t0, t1), t0, t1 - t0)
    np.testing.assert_allclose(result.final_state, u, rtol=5 * EXACT, atol=5 * EXACT)
    # The three-stage leaf calls its operator nine times.
    assert result.rhs_calls == plain.work.rhs + 9
    assert result.jacobians == result.factorizations == plain.work.jacobians
    # The tape holds the leaf's steps only, and the last held tendency is in the checkpoint.
    assert result.accepted == 3
    held = result.checkpoints[-1].held[0]
    np.testing.assert_allclose(held, plain.held["cooling"], rtol=5 * EXACT)


def test_an_adjoint_is_refused():
    adjoint = {"functional": {"sum": "q", "over": "saveat"}, "wrt": ["u0"]}
    with pytest.raises(ConfigError, match="unsupported_split_explicit"):
        build_run(fluid(), config_of({"split_explicit": SPLIT}, adjoint=adjoint))


def test_the_program_does_not_grow_with_the_substeps():
    def size(substeps):
        problem, node = fluid(), split(substeps=substeps)
        context = context_of(problem, node)
        carry = initial_carry(context, problem.u0, problem.p, 0.0, samples=0)

        interval = make_interval(jnp.float64(0.0), jnp.float64(0.1))
        function = build_node(node, context)
        return len(
            re.findall(r" = ", str(jax.make_jaxpr(function)(carry, Local(), interval, inputs_of())))
        )

    assert size(2) == size(40)
