"""How a leaf that chooses its steps meets the switching surfaces of its operators.

Between its surfaces a right-hand side is smooth. The leaf holds each comparison on one side
during a step, finds the step that ends where the first of them changes, and decides there
whether the trajectory crosses the surface or slides along it (spec/methods.md §16.3 to §16.6).

Everything here runs on the device. A change of side changes the shifts that follow the
parameters, and never the program.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..kernels.controllers import Failure
from ..kernels.explicit import RightHandSide, first_failed
from ..kernels.linearized import Linearized
from ..numerics import call_operator
from ..operators.interface import (
    DocumentFault,
    Evaluation,
    SwitchingOperator,
    no_document_fault,
)
from ..schedule import StepOptions
from ..tableau import tableau
from ..time_arithmetic import landing_tolerance, stop_rule
from .bindings import as_index
from .context import BuildContext
from .linearization import Linearization
from .method import Equations, StepResult
from .status import ReturnCode, Status, first_document_fault, first_fault

_DIFFERENCE = 6.055454452393343e-06
"""The cube root of the machine epsilon: the relative size of the differences of §16.4."""
_LEAST_SCALE = 2.0**-26
_COUPLED = 1e-6
"""The relative change of one switching function's rate by the switch of another above which the
two surfaces do not slide independently."""
_MOST_ITERATES = 200


class Obstacle(IntEnum):
    """Why a trajectory cannot go on in any mode that this runtime integrates."""

    NONE = 0
    SLIDES = 1
    """It slides, and the leaf's method cannot."""
    COUPLED = 2
    """It slides on two surfaces of which one's switch moves the other's function."""
    CYCLE = 3
    """The sides of surfaces that meet at the start of an invocation depend on each other."""


def describe_obstacle(
    obstacle: Obstacle,
    first: int,
    second: int,
    explain: Callable[[int], str],
    *,
    for_adjoint: bool = False,
) -> str:
    """Return the construct that is refused, with its surfaces, for an `UnsupportedError`."""
    match obstacle:
        case Obstacle.SLIDES if for_adjoint:
            return f"the adjoint of a step sliding on the switching surface {explain(first)}"
        case Obstacle.SLIDES:
            return (
                f"a sliding mode on the switching surface {explain(first)} with a Rosenbrock "
                "method, which needs exact derivatives of the sliding right-hand side"
            )
        case Obstacle.COUPLED:
            return (
                f"a sliding mode on the coupled switching surfaces {explain(first)} and "
                f"{explain(second)}, where the switch of one moves the function of the other"
            )
        case _:
            return (
                "the start of an invocation on several switching surfaces whose sides depend "
                f"on each other in a cycle, among them {explain(first)}"
            )


class Mode(NamedTuple):
    """The side of each surface that a leaf is on."""

    side: jax.Array
    """int8[surfaces]: -1 where the switching function is negative, and 1 where it is positive."""
    sliding: jax.Array
    """bool[surfaces]: those that the trajectory slides along."""


class KeptInMode(NamedTuple):
    """What a step keeps for its adjoint, with the sides of the surfaces that it was taken on."""

    made: Any
    """`StepResult.kept`."""
    side: jax.Array


class Hindrance(NamedTuple):
    """What keeps a leaf from going on after a decision."""

    obstacle: jax.Array
    """int32: an `Obstacle`."""
    first: jax.Array
    second: jax.Array
    """int32: the surfaces it is about, by their numbers in the leaf."""
    fault: DocumentFault

    @classmethod
    def none(cls) -> "Hindrance":
        zero = jnp.int32(0)
        return cls(zero, zero, zero, no_document_fault())

    def then(self, later: "Hindrance") -> "Hindrance":
        """Return this one, or `later` if there is nothing here."""
        fault = first_failed(self.fault, later.fault)
        return _where(self.obstacle != Obstacle.NONE, self, later)._replace(fault=fault)


class Slide(NamedTuple):
    """A right-hand side in a mode, and what decides it on the surfaces it slides along."""

    value: jax.Array
    below: jax.Array
    above: jax.Array
    """f64[surfaces]: the rate of each sliding surface's function with that surface held on -1,
    and on 1, and the other sliding ones on -1."""
    weight: jax.Array
    """f64[surfaces]: the share of side 1."""
    fault: DocumentFault


@dataclass(frozen=True, eq=False)
class Switching:
    """The switching surfaces of a leaf, in the order of their numbers in the problem."""

    slots: np.ndarray
    """int64: the number of each surface in the problem."""
    total: int
    """The surfaces of the problem, each with a shift after the parameters."""
    operators: tuple[tuple[int, slice | np.ndarray], ...]
    """The number of each of the leaf's operators that has surfaces, and their places here."""
    zero_side: np.ndarray
    state_free: np.ndarray
    cells: int
    """Width of each independent site block, or one for serial decisions."""
    can_slide: bool
    """Whether the leaf's method can integrate a sliding mode, and an adjoint can be made of it."""
    buffers: frozenset[int]
    """The numbers of the forcing buffers that the switching functions read."""

    @classmethod
    def of(cls, node: StepOptions, context: BuildContext) -> "Switching | None":
        """Return the surfaces that a leaf locates, or `None` if there are none."""
        if not node.locates_surfaces:
            return None
        operators = [context.problem.operators[name] for name in node.operators]
        found = {
            number: surfaces
            for number, operator in enumerate(operators)
            if (surfaces := getattr(operator, "surfaces", None)) is not None
        }
        if not found:
            return None
        slots = np.unique(np.concatenate([surfaces.slots for surfaces in found.values()]))
        zero_side = np.ones(slots.size, np.int8)
        state_free = np.ones(slots.size, bool)
        places = []
        for number, surfaces in found.items():
            own = np.searchsorted(slots, surfaces.slots)
            zero_side[own] = surfaces.zero_side
            state_free[own] &= surfaces.state_free
            places.append((number, as_index(own)))
        cells = 1
        if len(operators) == 1 and found[0].independent_cells:
            width = np.count_nonzero(~state_free) // found[0].sites_per_cell
            if (
                width
                and operators[0].writes.size % width == 0
                and np.array_equal(operators[0].writes, context.positions(node))
            ):
                cells = width
        return cls(
            slots=slots,
            total=context.problem.surfaces,
            operators=tuple(places),
            zero_side=zero_side,
            state_free=state_free,
            cells=cells,
            can_slide=tableau(node.alg).family != "rosenbrock" and not context.for_adjoint,
            buffers=frozenset(
                number
                for number in range(len(context.problem.forcing))
                for surfaces in found.values()
                if surfaces.buffers is None or number in surfaces.buffers
            ),
        )

    @property
    def count(self) -> int:
        return int(self.slots.size)

    @property
    def may_slide(self) -> bool:
        """Whether a step can be taken in a sliding mode."""
        return self.can_slide and not bool(self.state_free.all())

    @property
    def grid_order(self) -> jax.Array:
        """Number slots consecutively across grid blocks, ignoring state-free sites."""
        if self.cells > 1 and self.state_free.any():
            return jnp.asarray(np.cumsum(~self.state_free) - 1)
        return jnp.arange(self.count)

    def blocks(self, values: jax.Array) -> jax.Array:
        """One row per state-dependent site, keeping the original cell order."""
        if self.cells > 1 and self.state_free.any():
            values = values[~self.state_free]
        return values.reshape(-1, self.cells)

    def batch(self, left: jax.Array, number: jax.Array) -> jax.Array:
        """Take the remaining cells of the first pending site in document order."""
        if self.cells == self.count:
            return left
        blocks = self.grid_order // self.cells
        return left & (blocks == blocks[number])

    def simultaneous(self, active: jax.Array) -> jax.Array:
        """Whether any cell has more than one active surface."""
        return jnp.any(jnp.sum(self.blocks(active), axis=0) > 1)

    def held(self, p: jax.Array, side: jax.Array) -> jax.Array:
        """Return the parameters with the shifts that hold each surface on its side."""
        shifts = jnp.where(side < 0, jnp.inf, -jnp.inf).astype(p.dtype)
        if self.count < self.total:
            shifts = jnp.zeros(self.total, p.dtype).at[as_index(self.slots)].set(shifts)
        return jnp.concatenate([p, shifts])


@dataclass(frozen=True, eq=False)
class Located:
    """The surfaces of a leaf during one invocation.

    Where it takes the leaf's `Equations`, they are those of the step that a state belongs to,
    whose frozen tendencies are part of every rate.
    """

    surfaces: Switching
    p: jax.Array
    """The parameters as the invocation receives them, without what a step binds."""
    span: jax.Array
    """f64: the length of the invocation's interval."""

    # Values at a state

    def functions(self, equations: Equations, u: jax.Array, t: jax.Array) -> Evaluation:
        """Return the switching function of each surface."""
        model, fault = equations.place(u), no_document_fault()
        at, forcing = equations.forcing.at(t)
        value = jnp.zeros(self.surfaces.count)
        for number, places in self.surfaces.operators:
            operator = cast(SwitchingOperator, equations.operators[number])
            made = call_operator(operator.switching, model, self.p, at, forcing)
            value = value.at[places].set(made.value)
            fault = first_failed(fault, made.fault)
        return Evaluation(value, fault)

    def rates(
        self, equations: Equations, direction: jax.Array, u: jax.Array, t: jax.Array
    ) -> Evaluation:
        """Return how fast each function changes where the state moves in a direction.

        It is a central difference. Two records of data say nothing of the times outside their
        epoch, so a difference near one of its ends goes no further than that.
        """
        scale = jnp.maximum(self.span, _LEAST_SCALE * jnp.maximum(jnp.abs(t), 1.0))
        step = _DIFFERENCE * scale

        def moved(by: jax.Array) -> Evaluation:
            return self.functions(equations, u + by.astype(u.dtype) * direction, t + by)

        ahead = back = step
        if any(buffer is not None for buffer in equations.forcing.following):
            ahead = jnp.clip(equations.forcing.start - t, 0.0, step)
            back = jnp.clip(t - equations.forcing.began, 0.0, step)
        # A loop, because the program has many rates and a large operator compiles slowly.
        (after, before), faults = lax.map(moved, jnp.stack([ahead, -back]))
        extent = 2.0 * step if back is step else ahead + back
        return Evaluation((after - before) / extent, _first_of_two(faults))

    def slide(
        self, equations: Equations, p: jax.Array, mode: Mode, u: jax.Array, t: jax.Array
    ) -> Slide:
        """Return the right-hand side in a mode, with the parameters `p`.

        It is that with every sliding surface on side -1, and for each of these its share of the
        difference that side 1 makes. One loop takes both, so an operator is compiled once.
        """
        count = self.surfaces.count
        base = jnp.where(mode.sliding, jnp.int8(-1), mode.side)

        class Progress(NamedTuple):
            started: jax.Array
            left: jax.Array
            first: jax.Array
            made: Slide

        def step(progress: Progress) -> Progress:
            started, left, first, made = progress
            here = self.surfaces.batch(left, jnp.argmax(left))
            here = started & here
            side = jnp.where(here, jnp.int8(1), base)
            value, fault = equations.as_written(self.surfaces.held(p, side))(u, t)
            rate, failed = self.rates(equations, value, u, t)
            below = jnp.where(started, made.below, rate)
            weights = _weight(below, rate)
            shares = jnp.where(here, weights, 0.0).astype(u.dtype)
            cells = self.surfaces.cells
            if cells > 1:
                share = jnp.tile(self.surfaces.blocks(shares).sum(axis=0), u.size // cells)
            else:
                share = jnp.sum(shares)
            return Progress(
                started=jnp.bool_(True),
                left=left & ~here,
                first=jnp.where(started, first, value),
                made=Slide(
                    value=jnp.where(started, made.value + share * (value - first), value),
                    below=below,
                    above=jnp.where(here, rate, made.above),
                    weight=jnp.where(here, weights, made.weight),
                    fault=first_failed(first_failed(made.fault, fault), failed),
                ),
            )

        none = jnp.zeros(count)
        start = Progress(
            jnp.bool_(False),
            mode.sliding,
            jnp.zeros_like(u),
            Slide(jnp.zeros_like(u), none, none, none, no_document_fault()),
        )
        return lax.while_loop(
            lambda progress: ~progress.started | jnp.any(progress.left), step, start
        ).made

    def field(self, equations: Equations, mode: Mode, u: jax.Array, t: jax.Array) -> Evaluation:
        """Return the right-hand side in a mode, as the decisions read it."""
        made = self.slide(equations, self.p, mode, u, t)
        return Evaluation(made.value, made.fault)

    def monitors(self, equations: Equations, mode: Mode, u: jax.Array, t: jax.Array) -> Evaluation:
        """Return what changes from positive to negative where a mode ends: [kinds, surfaces].

        They are the distance from each surface on the leaf's side of it, and for each surface
        that it slides along the rates that hold it there. Those that do not apply are infinite.
        """
        value, fault = self.functions(equations, u, t)
        distance = mode.side * value
        if not self.surfaces.may_slide:
            return Evaluation(distance[None], fault)

        def holding() -> tuple[jax.Array, jax.Array, DocumentFault]:
            made = self.slide(equations, self.p, mode, u, t)
            return made.below, -made.above, made.fault

        none = jnp.full(value.shape, jnp.inf)
        below, above, failed = lax.cond(
            jnp.any(mode.sliding), holding, lambda: (none, none, no_document_fault())
        )
        return Evaluation(
            jnp.stack(
                [
                    jnp.where(mode.sliding, jnp.inf, distance),
                    jnp.where(mode.sliding, below, jnp.inf),
                    jnp.where(mode.sliding, above, jnp.inf),
                ]
            ),
            first_failed(fault, failed),
        )

    # Decisions on a surface

    def _decide(
        self,
        equations: Equations,
        mode: Mode,
        reached: jax.Array,
        otherwise: jax.Array,
        u: jax.Array,
        t: jax.Array,
        *,
        check: bool,
    ) -> tuple[Mode, Hindrance]:
        """Return the mode after the trajectory reaches some surfaces, taken in their order.

        `otherwise` is the side of a surface whose rates do not choose one. With `check`, each
        surface that it begins to slide along is checked then. A function of time alone has the
        same rate on both sides, whatever the others do, so all of these are decided at once,
        and the others see them decided in their turn.
        """
        surfaces, order = self.surfaces, jnp.arange(self.surfaces.count)
        state_free = surfaces.state_free
        fault, settled, at_once = no_document_fault(), otherwise, jnp.zeros_like(reached)
        if state_free.any():
            at_once = reached & state_free

            rate, fault = lax.cond(
                jnp.any(at_once),
                lambda: self.rates(equations, jnp.zeros_like(u), u, t),
                lambda: Evaluation(jnp.zeros(surfaces.count), no_document_fault()),
            )
            settled = _side(rate, rate, otherwise)
        hindrance = Hindrance.none()._replace(fault=fault)
        if state_free.all():
            return mode._replace(side=jnp.where(at_once, settled, mode.side)), hindrance

        class Progress(NamedTuple):
            left: jax.Array
            mode: Mode
            hindrance: Hindrance

        def step(progress: Progress) -> Progress:
            number = jnp.argmax(progress.left)
            index = slice(None) if surfaces.cells > 1 else number
            here = surfaces.batch(progress.left, number)
            side = jnp.where(at_once & (order < number), settled, progress.mode.side)
            others = progress.mode.sliding & ~here

            def rate(held: jax.Array) -> tuple[jax.Array, DocumentFault]:
                mode = Mode(jnp.where(here, held, side), others)
                value, fault = self.field(equations, mode, u, t)
                made = self.rates(equations, value, u, t)
                return made.value[index], first_failed(fault, made.fault)

            (below, above), faults = lax.map(rate, jnp.array([-1, 1], jnp.int8))
            fault = _first_of_two(faults)
            slides = (below > 0.0) & (above < 0.0)
            chosen = _side(below, above, otherwise[index])
            side = jnp.where(here & ~slides, chosen, side)
            sliding = others | (here & slides)
            found = Hindrance.none()._replace(fault=fault)
            if check:
                found = found.then(
                    lax.cond(
                        jnp.any(here & slides) if surfaces.cells > 1 else slides,
                        lambda: self._sliding_fails(equations, Mode(side, sliding), here, u, t),
                        Hindrance.none,
                    )
                )
            return Progress(
                progress.left & ~here, Mode(side, sliding), progress.hindrance.then(found)
            )

        def remain(progress: Progress) -> jax.Array:
            return jnp.any(progress.left) & (progress.hindrance.obstacle == Obstacle.NONE)

        end = lax.while_loop(remain, step, Progress(reached & ~state_free, mode, hindrance))
        side = jnp.where(at_once, settled, end.mode.side)
        return end.mode._replace(side=side), end.hindrance

    def _sliding_fails(
        self, equations: Equations, mode: Mode, joined: jax.Array, u: jax.Array, t: jax.Array
    ) -> Hindrance:
        """Return what keeps the leaf from sliding in a mode, with the surfaces `joined` new."""
        surfaces, sliding = self.surfaces, mode.sliding
        first = jnp.argmax(joined & sliding).astype(jnp.int32)
        if not surfaces.can_slide:
            return Hindrance.none()._replace(obstacle=jnp.int32(Obstacle.SLIDES), first=first)

        if surfaces.cells == surfaces.count:
            return Hindrance.none()

        def coupled() -> Hindrance:
            made = self.slide(equations, self.p, mode, u, t)
            least = _COUPLED * (jnp.abs(made.below) + jnp.abs(made.above))
            base = jnp.where(sliding, jnp.int8(-1), mode.side)

            def step(
                progress: tuple[jax.Array, Hindrance],
            ) -> tuple[jax.Array, Hindrance]:
                left, found = progress
                number = jnp.argmax(left)
                here = surfaces.batch(left, number)
                held = surfaces.held(self.p, jnp.where(here, jnp.int8(1), base))
                value, fault = equations.as_written(held)(u, t)
                rates, failed = self.rates(equations, value, u, t)
                moved = jnp.abs(rates - made.below) > least
                moved &= sliding & ~here
                if surfaces.cells > 1:
                    # Only the shifted surface in the same cell can change this rate.
                    indices = surfaces.grid_order % surfaces.cells
                    start = number - indices[number]
                    source = start + indices
                    moved &= here[source] & (joined | joined[source])
                    # Report the first shifted cell, then the first affected site in it.
                    cell = jnp.argmax(surfaces.blocks(moved).any(axis=0))
                    number = start + cell
                    moved &= indices == cell
                else:
                    moved &= joined | joined[number]
                return left & ~here, found.then(
                    Hindrance(
                        jnp.where(jnp.any(moved), Obstacle.COUPLED, 0).astype(jnp.int32),
                        number.astype(jnp.int32),
                        jnp.argmax(moved).astype(jnp.int32),
                        first_failed(fault, failed),
                    )
                )

            def remain(progress: tuple[jax.Array, Hindrance]) -> jax.Array:
                left, found = progress
                return jnp.any(left) & (found.obstacle == Obstacle.NONE)

            start = sliding, Hindrance.none()._replace(fault=made.fault)
            return lax.while_loop(remain, step, start)[1]

        return lax.cond(surfaces.simultaneous(sliding), coupled, Hindrance.none)

    def start(
        self, equations: Equations, value: jax.Array, u: jax.Array, t: jax.Array
    ) -> tuple[Mode, Hindrance]:
        """Return the mode at the start of an invocation, where the functions are `value`.

        A surface that the state is on is decided there. When there are several, a decision can
        change that of another, so they are repeated until none changes.
        """
        surfaces = self.surfaces
        on = value == 0.0
        zero_side = jnp.asarray(surfaces.zero_side)
        away = jnp.where(value < 0.0, jnp.int8(-1), jnp.int8(1))
        mode = Mode(jnp.where(on, zero_side, away), jnp.zeros(surfaces.count, bool))

        class Progress(NamedTuple):
            mode: Mode
            settled: jax.Array
            hindrance: Hindrance
            earlier: Mode
            """A mode some passes ago. Meeting it again is a cycle."""
            passes: jax.Array
            until: jax.Array
            """int64: the passes since then, and those after which a later mode replaces it."""

        def step(progress: Progress) -> Progress:
            before = progress.mode
            after, found = self._decide(equations, before, on, zero_side, u, t, check=False)
            settled = _same(after, before) | ~surfaces.simultaneous(on)
            cycles = ~settled & _same(after, progress.earlier)
            found = found._replace(
                obstacle=jnp.where(cycles, Obstacle.CYCLE, found.obstacle).astype(jnp.int32),
                first=jnp.where(cycles, jnp.argmax(on), found.first).astype(jnp.int32),
            )
            passes = progress.passes + 1
            renew = passes == progress.until
            return Progress(
                after,
                settled,
                progress.hindrance.then(found),
                jax.tree.map(lambda x, y: jnp.where(renew, x, y), after, progress.earlier),
                jnp.where(renew, 0, passes),
                jnp.where(renew, 2 * progress.until, progress.until),
            )

        def remain(progress: Progress) -> jax.Array:
            return ~progress.settled & (progress.hindrance.obstacle == Obstacle.NONE)

        first = Progress(
            mode,
            ~jnp.any(on),
            Hindrance.none(),
            mode,
            jnp.int64(0),
            jnp.int64(1),
        )
        end = lax.while_loop(remain, step, first)
        mode, hindrance = end.mode, end.hindrance
        if surfaces.state_free.all():
            return mode, hindrance
        return mode, hindrance.then(
            lax.cond(
                jnp.any(mode.sliding),
                lambda: self._sliding_fails(equations, mode, mode.sliding, u, t),
                Hindrance.none,
            )
        )

    def after(
        self,
        equations: Equations,
        mode: Mode,
        before: jax.Array,
        end: jax.Array,
        u: jax.Array,
        t: jax.Array,
    ) -> tuple[Mode, jax.Array, Hindrance]:
        """Return the mode and the monitors after a step that ended at `u` and `t`.

        `before` and `end` are the monitors at its two ends, in the mode it was taken in.
        """

        def decided() -> tuple[Mode, jax.Array, Hindrance]:
            ended = crossed(before, end)
            now = mode
            if self.surfaces.may_slide:
                left = ended[1] | ended[2]
                side = jnp.where(ended[2], jnp.int8(1), jnp.int8(-1))
                now = Mode(jnp.where(left, side, mode.side), mode.sliding & ~left)
            value, fault = self.functions(equations, u, t)
            otherwise = jnp.where(value > 0.0, 1, jnp.where(value < 0.0, -1, now.side))
            now, hindrance = self._decide(
                equations, now, ended[0], otherwise.astype(jnp.int8), u, t, check=True
            )
            monitors, failed = self.monitors(equations, now, u, t)
            fault = first_failed(first_failed(fault, hindrance.fault), failed)
            return now, monitors, hindrance._replace(fault=fault)

        return lax.cond(
            jnp.any(crossed(before, end)), decided, lambda: (mode, end, Hindrance.none())
        )


@dataclass(frozen=True, eq=False)
class InMode:
    """How a step evaluates a leaf's operators, and their derivatives, in one mode."""

    located: Located
    mode: Mode

    def rhs(self, equations: Equations, p: jax.Array) -> RightHandSide:
        """Return the right-hand side with the parameters `p` of the step."""
        surfaces, mode = self.located.surfaces, self.mode
        smooth = equations.as_written(surfaces.held(p, mode.side))
        if not surfaces.may_slide:
            return smooth

        def rhs(u: jax.Array, t: jax.Array) -> Evaluation:
            def sliding() -> Evaluation:
                made = self.located.slide(equations, p, mode, u, t)
                return Evaluation(made.value, made.fault)

            return lax.cond(jnp.any(mode.sliding), sliding, lambda: smooth(u, t))

        return rhs

    def linear(
        self, equations: Equations, linearization: Linearization, p: jax.Array
    ) -> Linearized:
        """Return the derivatives with each sliding surface on the side with the larger share."""
        surfaces, mode = self.located.surfaces, self.mode

        def on(side: jax.Array) -> Linearized:
            held = surfaces.held(p, side)
            return linearization.at_step(equations.place, held, equations.forcing, equations.given)

        smooth = on(mode.side)
        if not surfaces.may_slide:
            return smooth

        def jac(u: jax.Array, t: jax.Array) -> Evaluation:
            def heavier() -> tuple[jax.Array, DocumentFault]:
                made = self.located.slide(equations, p, mode, u, t)
                share = jnp.where(made.weight >= 0.5, jnp.int8(1), jnp.int8(-1))
                return jnp.where(mode.sliding, share, mode.side), made.fault

            side, fault = lax.cond(
                jnp.any(mode.sliding), heavier, lambda: (mode.side, no_document_fault())
            )
            made = on(side).jac(u, t)
            return Evaluation(made.value, first_failed(fault, made.fault))

        return replace(smooth, jac=jac)


def crossed(before: jax.Array, end: jax.Array) -> jax.Array:
    """Return which monitors a step takes from positive, or 0, to negative."""
    return (before >= 0.0) & (end < 0.0)


def _same(one: Mode, other: Mode) -> jax.Array:
    return jnp.all(one.side == other.side) & jnp.all(one.sliding == other.sliding)


def _weight(below: jax.Array, above: jax.Array) -> jax.Array:
    """Return the share of side 1 with which a switching function stays 0."""
    difference = below - above
    share = jnp.clip(below / jnp.where(difference > 0.0, difference, 1.0), 0.0, 1.0)
    return jnp.where(difference > 0.0, share, jnp.where(below <= 0.0, 0.0, 1.0))


def _side(below: jax.Array, above: jax.Array, otherwise: jax.Array) -> jax.Array:
    """Return the side that a trajectory which does not slide goes to."""
    side = jnp.where(below > 0.0, 1, jnp.where(above < 0.0, -1, otherwise))
    return side.astype(jnp.int8)


# Finding the step that ends on a surface


class Bracket(NamedTuple):
    """The sizes between which a step from the leaf's state first crosses a surface.

    A step of size `low` does not cross, and one of size `high` does.
    """

    known: jax.Array
    """bool: whether a crossing was found from this state."""
    searching: jax.Array
    """bool: whether the sizes are still to be brought closer together."""
    low: jax.Array
    high: jax.Array
    at_low: jax.Array
    at_high: jax.Array
    """f64: the least monitor after a step of either size. An end that stays while the other
    moves twice has it halved."""
    moved: jax.Array
    """int32: the end that moved last, 1 for `low` and -1 for `high`, and 0 at first."""
    iterates: jax.Array
    """int32"""
    tolerance: jax.Array

    @classmethod
    def none(cls) -> "Bracket":
        no, zero = jnp.bool_(False), jnp.float64(0.0)
        count = jnp.int32(0)
        return cls(no, no, zero, zero, zero, zero, count, count, zero)

    @classmethod
    def of_step(cls, t: jax.Array, h: jax.Array, before: jax.Array, end: jax.Array) -> "Bracket":
        """Return what is known after a step of size `h` from `t` that crosses."""
        tolerance = landing_tolerance(jnp, t, t + h)
        return cls(
            known=jnp.bool_(True),
            searching=h > tolerance,
            low=jnp.float64(0.0),
            high=h,
            at_low=_least(before, before),
            at_high=_least(before, end),
            moved=jnp.int32(0),
            iterates=jnp.int32(0),
            tolerance=tolerance,
        )

    def next_size(self) -> jax.Array:
        """Return the size of the next step to try, by regula falsi between the ends."""
        low, high, margin = self.low, self.high, 0.25 * self.tolerance
        size = low + (high - low) * (self.at_low / (self.at_low - self.at_high))
        size = jnp.where((size > low) & (size < high), size, 0.5 * (low + high))
        return jnp.clip(size, low + margin, high - margin)

    def after(
        self, h: jax.Array, before: jax.Array, end: jax.Array, failed: jax.Array
    ) -> "Bracket":
        """Return the bracket after a step of size `h`, which may have failed."""
        least = jnp.where(failed, jnp.nan, _least(before, end))
        short = least >= 0.0
        moved = jnp.where(short, 1, -1).astype(jnp.int32)
        halved = jnp.where(moved == self.moved, 0.5, 1.0)
        low, high = jnp.where(short, h, self.low), jnp.where(short, self.high, h)
        iterates = self.iterates + 1
        return self._replace(
            searching=(high - low > self.tolerance) & (iterates < _MOST_ITERATES),
            low=low,
            high=high,
            at_low=jnp.where(short, least, halved * self.at_low),
            at_high=jnp.where(short, halved * self.at_high, least),
            moved=moved,
            iterates=iterates,
        )


def _least(before: jax.Array, end: jax.Array) -> jax.Array:
    """Return the least of the monitors that can cross in a step, NaN if one of them is."""
    return jnp.min(jnp.where(before >= 0.0, end, jnp.inf))


# What a leaf's loop carries


class Watch(NamedTuple):
    """What the loop over a leaf's steps carries of its surfaces."""

    mode: Mode
    monitors: jax.Array
    """[kinds, surfaces]: those at the leaf's state, in its mode."""
    bracket: Bracket
    added: jax.Array | None
    """The frozen tendencies of the last step, which belong to every rate. `None` for a leaf
    without any."""

    @classmethod
    def unset(cls, surfaces: Switching, frozen: jax.Array | None) -> "Watch":
        """Return one of the right shape, before there is a mode.

        `frozen` is an array like the frozen tendencies, if the leaf has any.
        """
        count = surfaces.count
        mode = Mode(jnp.ones(count, jnp.int8), jnp.zeros(count, bool))
        kinds = 3 if surfaces.may_slide else 1
        return cls(mode, jnp.zeros((kinds, count)), Bracket.none(), frozen)


class Sizes(NamedTuple):
    """The size of a leaf's next step, where surfaces may bound it."""

    h: jax.Array
    lands: jax.Array
    """bool: whether it ends on the leaf's next stop."""
    bounded: jax.Array
    """bool: whether a crossing bounds it, which may be far below `dtmin`."""
    searching: jax.Array
    """bool: whether it is one of those that locate a crossing, which are never accepted."""
    crosses: jax.Array
    """bool: whether it is to be accepted although it crosses."""


class Ending(NamedTuple):
    """What the monitors say of a step."""

    monitors: jax.Array
    bracket: Bracket
    retried: jax.Array
    """bool: whether the leaf is to try another size from the same state because of a surface.
    The step then counts neither as accepted nor as rejected."""
    added: jax.Array | None
    fault: DocumentFault


@dataclass(frozen=True, eq=False)
class Watcher:
    """Follows the mode of a leaf through the steps of one invocation.

    `equations` are the leaf's own, without the frozen tendencies of a step.
    """

    located: Located
    equations: Equations

    def _in_step(self, added: jax.Array | None) -> Equations:
        return self.equations if added is None else replace(self.equations, added=added)

    def in_mode(self, watch: Watch) -> Equations:
        """Return the equations as the next step evaluates them."""
        return replace(self.equations, mode=InMode(self.located, watch.mode))

    def begin(
        self,
        u: jax.Array,
        t: jax.Array,
        frozen: Callable[[], tuple[jax.Array, DocumentFault]] | None,
    ) -> tuple[Watch, Hindrance]:
        """Return the mode and the monitors at the start of the invocation.

        `frozen` evaluates the frozen tendencies of the first step, if the leaf has any.
        """
        value, fault = self.located.functions(self.equations, u, t)
        added = None
        if frozen is not None:
            added, failed = lax.cond(
                jnp.any(value == 0.0), frozen, lambda: (jnp.zeros_like(u), no_document_fault())
            )
            fault = first_failed(fault, failed)
        equations = self._in_step(added)
        # A failed frozen evaluation cannot supply a direction for a decision.
        if frozen is not None:
            value = jnp.where(fault.check >= 0, jnp.inf, value)
        mode, hindrance = self.located.start(equations, value, u, t)
        monitors, failed = self.located.monitors(equations, mode, u, t)
        fault = first_failed(first_failed(fault, hindrance.fault), failed)
        return Watch(mode, monitors, Bracket.none(), added), hindrance._replace(fault=fault)

    def decide_again(
        self,
        watch: Watch,
        u: jax.Array,
        t: jax.Array,
        frozen: Callable[[], tuple[jax.Array, DocumentFault]] | None,
    ) -> tuple[Watch, Hindrance]:
        """Return the same as `begin` for another attempt at the first step.

        What is known of a crossing from there stays.
        """
        begun, hindrance = self.begin(u, t, frozen)
        return begun._replace(bracket=watch.bracket), hindrance

    def size(self, watch: Watch, t: jax.Array, size: jax.Array, stop: jax.Array) -> Sizes:
        """Return the size of the next step, for which the controller asks for `size`."""
        bracket = watch.bracket
        bounded = bracket.known & (bracket.high <= size)
        h, lands = stop_rule(jnp, t, jnp.where(bounded, bracket.high, size), stop)
        searching = bracket.searching
        return Sizes(
            h=jnp.where(searching, bracket.next_size(), h),
            lands=lands & ~searching,
            bounded=bounded | searching,
            searching=searching,
            crosses=bounded & ~searching & (h > bracket.low),
        )

    def ending(
        self,
        watch: Watch,
        sizes: Sizes,
        t: jax.Array,
        end: jax.Array,
        made: StepResult,
        added: jax.Array | None,
        computed: jax.Array,
        skipped: jax.Array,
        accepted: jax.Array,
    ) -> Ending:
        """Return the monitors at the end of a step from `t` to `end`, and what follows.

        `accepted` is whether the controller accepts it, and `added` are its frozen tendencies,
        if it was `computed` and not `skipped`.
        """
        mode, before = watch.mode, watch.monitors
        added = _of_step(watch, added, computed)
        searched = computed & sizes.searching
        taken = accepted | skipped | (searched & (made.failure == Failure.NONE))
        monitors, fault = lax.cond(
            taken,
            lambda: self.located.monitors(self._in_step(added), mode, made.u, end),
            lambda: Evaluation(before, no_document_fault()),
        )
        begins = accepted & ~sizes.searching & ~sizes.crosses
        begins &= jnp.any(crossed(before, monitors))
        bracket = watch.bracket.after(sizes.h, before, monitors, made.failure != Failure.NONE)
        bracket = _where(searched, bracket, watch.bracket)
        bracket = _where(begins, Bracket.of_step(t, sizes.h, before, monitors), bracket)
        return Ending(monitors, bracket, searched | begins, added, fault)

    def settle(
        self,
        watch: Watch,
        ending: Ending,
        u: jax.Array,
        t: jax.Array,
        advances: jax.Array,
        moved: jax.Array | None,
    ) -> tuple[Watch, jax.Array, Hindrance]:
        """Return what to carry after a step, whether its end is in a new mode, and what is in
        the way there. The step ended at `u` and `t` if the leaf `advances`.

        `moved` is whether the leaf changed the state after the step, `None` if it never does.
        """
        equations, mode = self._in_step(ending.added), watch.mode

        def decided() -> tuple[Mode, jax.Array, Hindrance]:
            end, fault = ending.monitors, no_document_fault()
            if moved is not None:
                end, fault = lax.cond(
                    moved,
                    lambda: self.located.monitors(equations, mode, u, t),
                    lambda: Evaluation(ending.monitors, no_document_fault()),
                )
            made = self.located.after(equations, mode, watch.monitors, end, u, t)
            return *made[:2], made[2]._replace(fault=first_failed(fault, made[2].fault))

        # Most steps cross nothing, and then nothing large goes through the branches.
        reaches = jnp.any(crossed(watch.monitors, ending.monitors))
        reaches = advances & (reaches if moved is None else reaches | moved)
        now, monitors, hindrance = lax.cond(
            reaches, decided, lambda: (mode, ending.monitors, Hindrance.none())
        )
        monitors = jnp.where(advances, monitors, watch.monitors)
        bracket = _where(ending.retried, ending.bracket, Bracket.none())
        return Watch(now, monitors, bracket, ending.added), ~_same(now, mode), hindrance

    def repeat(
        self,
        watch: Watch,
        u: jax.Array,
        t: jax.Array,
        added: jax.Array | None,
        computed: jax.Array,
    ) -> tuple[Watch, jax.Array, Hindrance]:
        """Return the same as `settle` after a recorded step that ended at `u` and `t`."""
        added = _of_step(watch, added, computed)
        yes = jnp.bool_(True)
        ending = Ending(watch.monitors, watch.bracket, ~yes, added, no_document_fault())
        return self.settle(watch, ending, u, t, yes, yes)

    def recorded(self, status: Status, hindrance: Hindrance, **where: Any) -> Status:
        """Return the status with a failed check or an obstacle that a decision met."""
        status = first_document_fault(status, hindrance.fault, **where)
        slots = jnp.asarray(self.located.surfaces.slots)
        return first_fault(
            status,
            hindrance.obstacle != Obstacle.NONE,
            code=ReturnCode.Unsupported,
            details=jnp.stack(
                [
                    hindrance.obstacle.astype(jnp.int64),
                    slots[hindrance.first],
                    slots[hindrance.second],
                    jnp.int64(0),
                ]
            ),
            **where,
        )


def _of_step(watch: Watch, added: jax.Array | None, computed: jax.Array) -> jax.Array | None:
    """Return the frozen tendencies of a step, or those before it if it was not computed."""
    if added is None or watch.added is None:
        return None
    return jnp.where(computed, added, watch.added)


def _first_of_two(faults: DocumentFault) -> DocumentFault:
    """Return the first failed check of two evaluations, which are stacked."""
    first, second = (jax.tree.map(lambda x, i=i: x[i], faults) for i in (0, 1))
    return first_failed(first, second)


def _where[T](take: jax.Array, new: T, old: T) -> T:
    return jax.tree.map(lambda x, y: jnp.where(take, x, y), new, old)
