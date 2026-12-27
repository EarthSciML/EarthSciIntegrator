"""Runs that together use every construct a tape records, for the tests of tapes."""

import jax.numpy as jnp
import numpy as np

from algebraic_problem import algebraic_problem, coupled
from earthsci_integrator.operators.interface import MapEvaluation, no_document_fault, ok
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import (
    AlternateMethod,
    Control,
    Domain,
    FrozenOperator,
    ImexPartition,
    LinsolveSpec,
    MacroStep,
    MapNode,
    Newton,
    SequenceNode,
    StrangNode,
    SubcycleNode,
)
from exact_operators import cell_problem, small_problem
from hand_built import Formula, leaf, with_operators
from plain_run import spec_of
from solve_schedules import coupled_problem, schedule
from test_split_explicit import BOTH_SIZES, LINEARIZED, fluid, split

CELLS = 5
TIGHT = Control(reltol=1e-6, abstol=1e-8)
DENSE = LinsolveSpec(kind="dense_lu")
BLOCKS = LinsolveSpec(kind="block_lu")
SAFE = AlternateMethod(iteration=Newton(), linesearch="backtracking", maxiter=50)
CLIPS = Domain(nonnegative="all", on_violation="clip")
IMPLICIT = ("BackwardEuler", "TRBDF2", "Kvaerno3", "Kvaerno4")


class Limiter:
    """A map that halves each state above a level and records which. It writes p0 too."""

    name = "limiter"
    param_writes = np.array([0])

    def __init__(self, states, level):
        self.writes = np.arange(states)
        self.level = level

    def values(self, xp, u, p):
        """Return the new states, the new parameter and the decisions."""
        own = u[: self.writes.size]
        above = own > self.level
        return xp.where(above, 0.5, 1.0) * own, p[0] * 0.75, above

    def apply(self, u, p, t, dt, forcing):
        value, parameter, above = self.values(jnp, u, p)
        return MapEvaluation(value, parameter[None], above.astype(jnp.uint8), no_document_fault())


def draining(u, t, xp=np):
    """States that drain at rates of their own, past zero unless something stops them."""
    return -0.25 * xp.arange(1, u.size + 1) * (1.0 + 0.25 * t * t)


def draining_problem(states=11):
    slope = Formula("drain", np.arange(states), lambda u, p, t: draining(u, t, jnp))
    return Problem(
        name="draining",
        layout=StateLayout.of({"u": (states,)}),
        u0=np.full(states, 0.5),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 1.0),
        operators={"drain": slope},
    )


def stiff_problem():
    """`small_problem` with a stiff linear operator, whose Jacobian is the same all along."""
    matrix = np.array([[-50.0, 0.0], [50.0, -25.0]])
    linear = Formula("linear", [0, 1], lambda u, p, t: jnp.asarray(matrix) @ u)
    linear.depends_on_t, linear.linear_in_u = False, True
    linear.jac = lambda u, p, t, forcing: ok(jnp.asarray(matrix))
    linear.ft = lambda u, p, t, forcing: ok(jnp.zeros(2))
    return with_operators(small_problem(), linear)


def limited_problem(level=1.0):
    return with_operators(cell_problem(CELLS), maps=(Limiter(CELLS, level),))


def transport(node_id="transport", **options):
    return leaf(node_id, "advection", **options)


def chemistry(alg="Rodas4", node_id="chemistry", **options):
    if "dt" not in options:
        options = {"control": TIGHT, "dt": None, **options}
    return leaf(node_id, "reaction", alg=alg, **{"linsolve": BLOCKS, **options})


def sequence(*children):
    return SequenceNode(id="root", children=children)


def limiter(node_id="limit"):
    return MapNode(id=node_id, operator="limiter")


SPLIT = StrangNode(
    id="root",
    children=(
        SubcycleNode(
            id="parts",
            child=SequenceNode(id="both", children=(transport(alg="SSPRK43"), limiter())),
            n=2,
        ),
        chemistry("Rosenbrock23"),
    ),
)


def _alone(operator, problem, **options):
    """A single leaf that chooses its steps, and with them the macro steps."""
    node = leaf("root", operator, dt=None, control=TIGHT, **options)
    return problem, node, None, (0.35, 0.9)


def _split_run(**options):
    """A `split_explicit` node that holds a tendency over some macro steps, next to a leaf."""
    frozen = (FrozenOperator("cooling", 0.3, 0.05), FrozenOperator("kick"))
    node = split(frozen=frozen, bind_dt=BOTH_SIZES, **options)
    warm = leaf("warm", "heating", alg="BS3", dt=None, control=TIGHT)
    # Slower sound and smaller waves than the fluid's own, which grow without bound by t = 1.
    calm = fluid(u0=0.25 * fluid().u0, p=np.array([2.0, 0.4, 0.05, 0.07]))
    return calm, sequence(node, warm), 0.1, (0.5,)


def _solving():
    """Two leaves around a solve that needs its recovery action in some macro steps."""
    problem = coupled_problem()
    return problem, schedule(problem, maxiter=3, recover=(SAFE,)), 0.1, ()


def _unknowns(alg, **options):
    """A `coupled` node whose first solve in each macro step makes its unknowns consistent."""
    return algebraic_problem(3), coupled(alg, **options), 0.25, (0.4,)


RUNS = {
    "a solve": _solving,
    "unknowns, fixed": lambda: _unknowns("Rodas4", dt=0.06),
    "unknowns, chosen": lambda: _unknowns(
        # The first attempt is far too long, so the run rejects some.
        "TRBDF2",
        dt=None,
        control=Control(reltol=1e-7, abstol=1e-9, dt0=0.25),
    ),
    "gmres": lambda: (
        cell_problem(CELLS),
        sequence(transport(), chemistry(linsolve=LinsolveSpec(kind="gmres"))),
        0.25,
        (),
    ),
    "explicit, fixed": lambda: (cell_problem(CELLS), sequence(transport(dt=0.03)), 0.1, ()),
    "explicit, chosen": lambda: (
        cell_problem(CELLS),
        sequence(transport(alg="Tsit5", dt=None, control=TIGHT), chemistry("BS3", linsolve=None)),
        0.25,
        (0.5,),
    ),
    "rosenbrock, fixed": lambda: (
        cell_problem(CELLS),
        sequence(transport(), chemistry(dt=0.04)),
        0.1,
        (),
    ),
    "rosenbrock, constant jacobian": lambda: (
        stiff_problem(),
        sequence(leaf("only", "linear", alg="Rodas4", dt=None, control=TIGHT, linsolve=DENSE)),
        0.25,
        (),
    ),
    "Theta, fixed": lambda: (
        cell_problem(CELLS),
        sequence(transport(), chemistry("Theta", dt=0.04, theta=0.6)),
        0.1,
        (),
    ),
    "IMEXEuler, fixed": lambda: (
        cell_problem(CELLS),
        sequence(
            leaf(
                "both",
                "advection",
                "reaction",
                alg="IMEXEuler",
                dt=0.04,
                imex=ImexPartition(("advection",), ("reaction",)),
                linsolve=DENSE,
            )
        ),
        0.1,
        (),
    ),
    "strang, subcycle and map": lambda: (limited_problem(), SPLIT, 0.25, (0.5,)),
    "clips": lambda: (
        draining_problem(),
        sequence(leaf("only", "drain", alg="BS3", dt=None, control=TIGHT, domain=CLIPS)),
        0.25,
        (),
    ),
    "split_explicit, converged": lambda: _split_run(),
    "split_explicit, linearized": lambda: _split_run(fast_alg=LINEARIZED),
    "alone": lambda: _alone("quadratic", small_problem(), alg="Tsit5"),
    "alone, clips": lambda: _alone("drain", draining_problem(), alg="Heun", domain=CLIPS),
    **{
        f"{alg}, fixed": lambda alg=alg: (
            cell_problem(CELLS),
            sequence(transport(), chemistry(alg, dt=0.04)),
            0.1,
            (),
        )
        for alg in IMPLICIT
    },
    **{
        f"{alg}, chosen": lambda alg=alg: (
            cell_problem(CELLS),
            sequence(transport(), chemistry(alg, control=Control(reltol=1e-4, abstol=1e-6))),
            0.25,
            (),
        )
        for alg in IMPLICIT
    },
}
"""By name: the problem, the schedule, the macro step and the outputs before the end."""


def recorded_spec(name, **options):
    """Return the run `name` over [0, 1], with a history."""
    problem, node, dt, outputs = RUNS[name]()
    options = {"history": True, **options}
    step = MacroStep(dt=dt)
    return spec_of(problem, node, (0.0, 1.0), None, [*outputs, 1.0], step=step, **options)


def assert_same_checkpoints(made, expected):
    """Compare every field of two sequences of checkpoints, bit for bit."""
    assert len(made) == len(expected)
    for a, b in zip(made, expected, strict=True):
        assert (a.macro_index, a.t) == (b.macro_index, b.t)
        # As text, because a step size not chosen yet is a NaN. It has every bit of the others.
        assert repr(a.leaves) == repr(b.leaves)
        for name in ("u", "p", "fired", "integrals"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert len(a.held) == len(b.held)
        for x, y in zip(a.held, b.held, strict=True):
            np.testing.assert_array_equal(x, y)
