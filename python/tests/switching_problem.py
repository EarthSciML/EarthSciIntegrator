"""Operators with switching surfaces written by hand, and what the tests of them need."""

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator.clock import build_clock, segment_inputs
from earthsci_integrator.host.tape import LeafRecord
from earthsci_integrator.operators.interface import DenseLayout, Surfaces, ok
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program.carry import initial_carry, record_buffers
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.program.segment import build_segment
from earthsci_integrator.schedule import Control, LinsolveSpec, MacroStep
from hand_built import leaf
from plain_run import spec_of
from plain_switching import PlainSurfaces

ALONE = MacroStep()
"""No macro step but the run itself."""


class Switching:
    """An operator given by `f(xp, u, t, side, *data)` and its switching functions
    `g(xp, u, t, *data)`, which read the buffers with the numbers `buffers`.

    Without shifts each comparison is `g >= 0`, whose zero side is 1, or `g > 0` where `strict`.
    """

    name = "switching"
    depends_on_t = True
    linear_in_u = False
    reads = None

    def __init__(
        self, f, g, states, surfaces, *, strict=(), state_free=(), buffers=(), name="switching"
    ):
        self.f, self.g, self.name = f, g, name
        self.writes = np.arange(states) if isinstance(states, int) else np.asarray(states)
        self.layout = DenseLayout(self.writes)
        self.zero_side = np.array([-1 if i in strict else 1 for i in range(surfaces)], np.int8)
        self.surfaces = Surfaces(
            slots=np.arange(surfaces),
            zero_side=self.zero_side,
            state_free=np.isin(np.arange(surfaces), state_free),
            buffers=frozenset(buffers),
        )
        self.traces = Counter()

    def sides(self, u, p, t, forcing):
        value = self.g(jnp, u, t, *forcing)
        strict = jnp.asarray(self.zero_side) < 0
        if p.size > 1:  # the problem has one parameter
            value = value - p[1:]
        return jnp.where(jnp.where(strict, value > 0, value >= 0), 1, -1)

    def rhs(self, u, p, t, forcing):
        self.traces["rhs"] += 1
        return ok(self.f(jnp, u, t, self.sides(u, p, t, forcing), *forcing))

    def jac(self, u, p, t, forcing):
        side = self.sides(u, p, t, forcing)
        return ok(jax.jacfwd(lambda u: self.f(jnp, u, t, side, *forcing))(u)[:, self.writes])

    def ft(self, u, p, t, forcing):
        side = self.sides(u, p, t, forcing)
        return ok(jax.jacfwd(lambda t: self.f(jnp, u, t, side, *forcing))(t))

    def switching(self, u, p, t, forcing):
        self.traces["functions"] += 1
        return ok(self.g(jnp, u, t, *forcing))

    def plain(self, span, data=(), **options):
        """Return the same for plain Python, with what `data` holds at each evaluation."""
        return PlainSurfaces(
            lambda u, t, side: self.f(np, u, t, np.array(side), *data),
            lambda u, t: self.g(np, u, t, *data),
            tuple(self.zero_side.tolist()),
            span,
            **options,
        )


def problem_of(operator, u0, *more, tspan=(0.0, 4.0), forcing=()):
    return Problem(
        name="switching",
        layout=StateLayout.of({f"x{i}": () for i in range(len(u0))}),
        u0=np.array(u0, float),
        param_names=("p0",),
        p=np.array([1.0]),
        tspan=tspan,
        operators={each.name: each for each in (operator, *more)},
        forcing=tuple(forcing),
        surfaces=operator.surfaces.slots.size,
        explain_surface="number {}".format,
    )


def spec_for(
    operator, u0, *more, alg="Tsit5", tf=4.0, dt=None, outputs=None, forcing=(), **options
):
    control = Control(reltol=1e-6, abstol=1e-8, dt0=options.pop("dt0", None))
    if alg != "Tsit5":
        options |= {"linsolve": LinsolveSpec(kind="dense_lu"), "jacobian": "symbolic"}
    history = options.pop("history", True)
    node = leaf("root", operator.name, alg=alg, dt=None, **{"control": control, **options})
    step = MacroStep(dt=dt, hit=("forcing_refresh",)) if forcing else None
    step = ALONE if dt is None and not forcing else step
    problem = problem_of(operator, u0, *more, tspan=(0.0, tf), forcing=forcing)
    return spec_of(problem, node, (0.0, tf), dt, outputs, step=step, history=history)


def steps_of(result):
    records = [record for record in result.tape.records if isinstance(record, LeafRecord)]
    return np.array([step for record in records for step in record.steps])


def lowered(spec):
    """Return the text of a run's program."""
    context = build_context(spec)
    clock = build_clock(spec, context)
    carry = initial_carry(context, spec.problem.u0, spec.problem.p, 0.0)
    sizes = {"recoveries": 0, "samples": 0, "clips": 0, "intervals": 0}
    records = record_buffers(context, carry, steps=8, masks=(), checkpoints=2, **sizes)
    inputs = segment_inputs(clock, context, 0, 1, capacity=1)
    segment = build_segment(build_node(context.config.schedule, context))
    return jax.jit(segment).lower(carry._replace(records=records), inputs).as_text()
