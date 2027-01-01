"""The iterations of a `solve` node: Newton's method, `picard` and `ptc`.

Each repeats a linear solve and a step until the residual is small (spec/methods.md §15.2 to
§15.5). Where the blocks of the linear system do not depend on each other, each can stop on
its own, and one that has stopped keeps its iterate while the others go on.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..operators.interface import DocumentFault, Evaluation, FrozenSamples, no_document_fault
from .algebraic import (
    AlgebraicSystem,
    Attempt,
    Blocks,
    Box,
    KeptRows,
    SolveWork,
    Start,
    add_work,
    more_work,
    no_work,
)
from .explicit import first_failed
from .line_search import Search, SecondStep, search
from .linear.krylov import GMRES, two_norm
from .linear.rows import (
    by_position,
    by_row,
    finite_blocks,
    ordered_product,
    product,
    system_matrix,
    without_columns,
)

_SLOWEST_CONTRACTION = 0.5
"""The ratio of successive residual norms above which `chord` forms a new Jacobian."""


@dataclass(frozen=True)
class RelativeChange:
    """The test on the change of an observed between two iterates."""

    observed: str
    tolerance: float
    slices: tuple[int, int] | None = None
    """The stride and the count of the slices of the norm `l1_by`, or `None` for the 2-norm."""

    def met(self, new: jax.Array, old: jax.Array) -> jax.Array:
        return self._norm(new - old) <= self.tolerance * self._norm(new)

    def _norm(self, x: jax.Array) -> jax.Array:
        if self.slices is not None:
            stride, count = self.slices
            place = jnp.arange(x.size) // stride % count
            x = jax.ops.segment_sum(jnp.abs(x), place, count)
        return jnp.sqrt(jnp.sum(x * x))


@dataclass(frozen=True, kw_only=True)
class Convergence:
    """When an attempt has converged, and after how many iterations it fails."""

    residual: float
    """The bound on the residual norm, infinite where it is not tested."""
    change: RelativeChange | None
    maxiter: int
    by_block: bool
    """Whether each block of the linear system takes a step length of its own, and stops on
    its own where the blocks are independent."""


@dataclass(frozen=True, kw_only=True)
class NewtonStep:
    """Newton's method, or `picard`, which takes the Jacobian with some observeds frozen."""

    backtracking: bool = False
    chord: bool = False
    shift: float | None = None
    inexact: bool = False
    """Whether the linear systems are solved only as far as the residuals call for."""
    frozen: tuple[str, ...] = ()
    """The observeds that `picard` freezes."""
    relaxes_frozen: bool = False
    """Whether an attempt of the node relaxes some of them."""


@dataclass(frozen=True, kw_only=True)
class PseudoTimeStep:
    """Pseudo-transient continuation, `ptc`. `growth` is infinite where it has no cap."""

    dt0: float
    growth: float
    dt_min: float
    step_limit: float | None = None
    """The largest share of the width of its box that a step may move an unknown, at the start."""


class _Iterate(NamedTuple):
    """What the loop carries."""

    z: jax.Array
    g: jax.Array
    """G at `z`."""
    values: Mapping[str, jax.Array]
    """The observeds at `z`, where the convergence test reads one."""
    on: jax.Array
    """bool[blocks]: those that still iterate."""
    memory: Any
    """What the method keeps from one iteration to the next."""
    forcing: "_Forcing | tuple[()]"
    """What `inexact` keeps."""
    iterations: jax.Array
    failed: jax.Array
    work: SolveWork
    fault: DocumentFault


class _Step(NamedTuple):
    """The result of an iteration."""

    z: jax.Array
    g: jax.Array
    usable: jax.Array
    memory: Any
    work: SolveWork
    fault: DocumentFault
    forcing: "_Forcing | tuple[()]" = ()


def stopping_blocks(
    blocks: Blocks, independent: bool, method: NewtonStep | PseudoTimeStep, test: Convergence
) -> Blocks:
    """Return the unknowns that stop together: each block of the linear system on its own, or
    all of them (spec/methods.md §15.2)."""
    alone = (
        test.by_block
        and independent
        and test.change is None
        and not (isinstance(method, NewtonStep) and method.frozen)
    )
    return blocks if alone else Blocks.whole(blocks.number.size)


def iterate(
    system: AlgebraicSystem,
    method: NewtonStep | PseudoTimeStep,
    test: Convergence,
    start: Start,
) -> Attempt:
    """Return where the method ends from `start`."""
    groups = system.linear_blocks if test.by_block else Blocks.whole(start.z.size)
    blocks = stopping_blocks(system.linear_blocks, system.independent, method, test)
    box, scale = start.box, start.scale
    solve = _Solve(system, method, start, groups, blocks)

    def unconverged(z: jax.Array, g: jax.Array) -> jax.Array:
        return ~(blocks.largest(jnp.abs(box.residual(z, g))) <= test.residual)

    def finite(z: jax.Array, g: jax.Array) -> jax.Array:
        return jnp.all(jnp.isfinite(box.residual(z, scale * g)))

    def keep_going(state: _Iterate) -> jax.Array:
        return jnp.any(state.on) & ~state.failed & (state.iterations < test.maxiter)

    def advance(state: _Iterate) -> _Iterate:
        step = solve.step(state)
        z, g, values, fault = step.z, step.g, state.values, step.fault
        failed = ~step.usable | ~finite(z, g)
        on, work = state.on & unconverged(z, g), step.work
        if test.change is not None:
            observeds = system.observeds
            assert observeds is not None
            name = test.change.observed
            # A failed iterate has no observeds: nothing is evaluated there.
            values, sampled = lax.cond(
                failed,
                lambda z: (state.values, no_document_fault()),
                lambda z: _values_and_fault(observeds, z, start.p),
                z,
            )
            work = more_work(work, observeds=~failed)
            fault = first_failed(fault, sampled)
            failed |= sampled.check >= 0
            on = state.on & (unconverged(z, g) | ~test.change.met(values[name], state.values[name]))
        return _Iterate(
            z=z,
            g=g,
            values=values,
            on=on,
            memory=step.memory,
            forcing=step.forcing,
            iterations=state.iterations + 1,
            failed=failed,
            work=add_work(state.work, work),
            fault=fault,
        )

    failed = ~finite(start.z, start.g) | (start.fault.check >= 0)
    on = unconverged(start.z, start.g) if test.change is None else jnp.ones(blocks.count, bool)
    end = lax.while_loop(
        keep_going,
        advance,
        _Iterate(
            z=start.z,
            g=start.g,
            values=start.values if test.change is not None else {},
            on=on,
            memory=solve.memory(),
            forcing=solve.no_forcing(),
            iterations=jnp.int32(0),
            failed=failed,
            work=no_work(),
            fault=start.fault,
        ),
    )
    converged = ~end.failed & ~jnp.any(end.on)
    return Attempt(
        z=end.z,
        g=end.g,
        converged=converged,
        iterations=end.iterations,
        report=(),
        formed=(
            KeptRows(end.memory.jacobian, end.memory.formed)
            if isinstance(end.memory, _Chord)
            else ()
        ),
        work=more_work(end.work, iterations=end.iterations),
        # Trials that a line search left can have failed checks.
        fault=jax.tree.map(
            lambda none, own: jnp.where(converged, none, own), no_document_fault(), end.fault
        ),
    )


def _values_and_fault(
    observeds: Callable[[jax.Array, jax.Array], FrozenSamples], z: jax.Array, p: jax.Array
) -> tuple[Mapping[str, jax.Array], DocumentFault]:
    samples = observeds(z, p)
    return samples.values, samples.fault


class _Chord(NamedTuple):
    """What `chord` keeps."""

    jacobian: jax.Array
    renew: jax.Array
    """bool[blocks]: those that form a new Jacobian in the next iteration."""
    formed: jax.Array
    """bool[blocks]: those that have formed one in this attempt."""


class _PseudoTime(NamedTuple):
    """What `ptc` keeps for each group of unknowns that takes a step of its own."""

    delta: jax.Array
    """The pseudo-time step."""
    share: jax.Array | tuple[()]
    """The share of its box that the next step may move an unknown, with `step_limit`."""


class _Forcing(NamedTuple):
    """The last forcing term, and the 2-norm of the residual that it was made for."""

    term: jax.Array
    norm: jax.Array

    def next(self, norm: jax.Array, iterations: jax.Array) -> "_Forcing":
        """Return choice 2 of Eisenstat and Walker, with their safeguard (spec/methods.md
        §15.3)."""
        term = 0.9 * jnp.square(norm / jnp.where(iterations == 0, 1.0, self.norm))
        slowest = 0.9 * jnp.square(self.term)
        term = jnp.where(slowest > 0.1, jnp.maximum(term, slowest), term)
        return _Forcing(jnp.where(iterations == 0, 0.5, jnp.minimum(term, 0.9)), norm)


class _Linear(NamedTuple):
    """The solution of a linear system whose matrix has a shift."""

    s: jax.Array
    singular: jax.Array
    """bool[linear blocks]: those that could not be factored."""
    usable: jax.Array
    """Whether every block was factored and every element of `s` is finite."""
    shift: jax.Array
    """f64[linear blocks]: the shift that was used."""
    factorizations: jax.Array


@dataclass(frozen=True, eq=False)
class _Solve:
    """One attempt of a method."""

    system: AlgebraicSystem
    method: NewtonStep | PseudoTimeStep
    start: Start
    groups: Blocks
    """The unknowns that take one step length or one pseudo-time step."""
    blocks: Blocks
    """Those that stop together."""

    def memory(self) -> Any:
        """Return what the method keeps, before the first iteration."""
        method, system = self.method, self.system
        if isinstance(method, PseudoTimeStep):
            limit, count = method.step_limit, self.groups.count
            return _PseudoTime(
                jnp.full(count, method.dt0, dtype=jnp.float64),
                () if limit is None else jnp.full(count, limit, dtype=jnp.float64),
            )
        if method.chord:
            assert system.layout is not None
            none = jnp.zeros(self.blocks.count, bool)
            if (kept := self.start.kept) is not None:
                return _Chord(kept.jacobian, ~kept.has, none)
            return _Chord(jnp.zeros(system.layout.shape), ~none, none)
        if method.relaxes_frozen:
            return {name: self._zeros_of(name) for name in self.start.frozen_factors}
        return ()

    def no_forcing(self) -> _Forcing | tuple[()]:
        """Return what `inexact` keeps, before the first iteration."""
        inexact = isinstance(self.method, NewtonStep) and self.method.inexact
        return _Forcing(jnp.zeros(()), jnp.zeros(())) if inexact else ()

    def _zeros_of(self, name: str) -> jax.Array:
        assert self.system.observeds is not None
        shapes = jax.eval_shape(self.system.observeds, self.start.z, self.start.p).values
        return jnp.zeros(shapes[name].shape, shapes[name].dtype)

    def step(self, state: _Iterate) -> _Step:
        if isinstance(self.method, PseudoTimeStep):
            return self._pseudo_time(self.method, state)
        return self._newton(self.method, state)

    # The methods

    def _pseudo_time(self, method: PseudoTimeStep, state: _Iterate) -> _Step:
        box, groups, z = self.start.box, self.groups, state.z
        memory: _PseudoTime = state.memory
        delta = memory.delta
        moving = self.blocks.spread(state.on)
        g = self.start.scale * state.g
        # A component at a bound stays there while its rate points out of the box.
        held = ((z <= box.lower) & (g <= 0)) | ((z >= box.upper) & (g >= 0))
        jacobian = self.system.jacobian(z, self.start.p, {})
        free = moving & ~held
        flow = jnp.where(free, g, 0.0)
        limit, inverse = None, 1.0 / delta
        if not isinstance(memory.share, tuple):
            limit = _StepLimit.of(memory.share, box, flow, groups)
            inverse = jnp.where(limit.applies, limit.inverse, inverse)
        solved = self._solve(
            jacobian.value,
            groups.spread(inverse),
            flow,
            free,
            moving,
            takes_flow=None if limit is None else limit.applies,
        )
        s = jnp.where(free, solved.s, 0.0)
        if limit is not None:
            s = limit.limited(s, flow, state.g)
        new = jnp.where(moving, box.project(z + self.start.underrelax * s), z)
        made = self._residual_after(solved, new)
        g_new = jnp.where(moving, made.value, state.g)

        before = groups.largest(jnp.abs(box.residual(z, g)))
        after = groups.largest(jnp.abs(box.residual(new, self.start.scale * g_new)))
        zero = after == 0
        growth = jnp.where(
            zero, method.growth, jnp.minimum(method.growth, before / jnp.where(zero, 1.0, after))
        )
        grown = jnp.maximum(delta * growth, method.dt_min)
        keeps = ~groups.any(moving)
        if groups.count > 1:
            # The next solve of a block needs its shift.
            keeps |= zero & jnp.isinf(method.growth)
        return _Step(
            z=new,
            g=g_new,
            usable=solved.usable,
            memory=_PseudoTime(
                jnp.where(keeps, delta, grown),
                () if limit is None else limit.share_after(new - z, g_new),
            ),
            work=more_work(
                no_work(),
                jacobians=1,
                residuals=solved.usable,
                factorizations=solved.factorizations,
            ),
            fault=first_failed(jacobian.fault, made.fault),
        )

    def _newton(self, method: NewtonStep, state: _Iterate) -> _Step:
        box, scale, p = self.start.box, self.start.scale, self.start.p
        z, on = state.z, state.on
        moving = self.blocks.spread(on)
        jacobian, residual, memory, work, fault = self._jacobian(method, state)
        g = scale * residual
        held = box.held(z, g)
        r = box.residual(z, g)
        free = moving & ~held
        b = jnp.where(moving, -r, 0.0)

        blocks = self.system.linear_blocks
        shift = fallback = jnp.zeros(blocks.count)
        needed = moving
        if method.shift is not None:
            shift, fallback = _shifts(method.shift, r, box.upper - box.lower, blocks)
            if isinstance(self.system.solver, GMRES):
                # An iteration does not try the system without a shift first.
                shift, fallback = jnp.where(shift == 0, fallback, shift), jnp.zeros(blocks.count)
            if self.system.block_solve:
                needed = moving & blocks.spread(blocks.any(b != 0))

        forcing = state.forcing
        if isinstance(forcing, _Forcing):
            forcing = forcing.next(two_norm(r), state.iterations)

        def solve(shift: jax.Array) -> _Linear:
            solved = self._solve(
                jacobian,
                blocks.spread(shift),
                b,
                free,
                needed,
                forcing.term if isinstance(forcing, _Forcing) else None,
            )
            # The row of a held unknown is the identity's, so its step is exact.
            s = self.start.underrelax * jnp.where(free, solved.s, b)
            return solved._replace(s=s, shift=shift)

        first = solve(shift)
        if method.shift is not None and self.system.bounded:
            # A block that is singular without a shift takes the one that it has in reserve.
            again = first.singular & (fallback != 0)
            repeated = lax.cond(
                jnp.any(again) & jnp.all(again | ~first.singular),
                lambda first: solve(jnp.where(again, fallback, shift)),
                lambda first: first._replace(factorizations=jnp.int64(0)),
                first,
            )
            first = repeated._replace(factorizations=first.factorizations + repeated.factorizations)

        def second(decided: jax.Array) -> SecondStep:
            undecided = blocks.any(~self.groups.spread(decided))
            retry = undecided & (fallback != 0) & (first.shift == 0)

            def shifted(s: jax.Array) -> SecondStep:
                solved = solve(jnp.where(retry, fallback, first.shift))
                return SecondStep(solved.s, solved.usable, solved.factorizations)

            return lax.cond(
                jnp.any(retry),
                shifted,
                lambda s: SecondStep(s, jnp.bool_(False), jnp.int64(0)),
                first.s,
            )

        work = more_work(work, factorizations=first.factorizations)
        shortened = jnp.zeros(self.groups.count, bool)
        if method.backtracking:
            has_second = method.shift is not None and self.system.bounded
            found = search(
                Search(
                    residual=lambda at: self.system.residual(at, p),
                    box=box,
                    scale=scale,
                    groups=self.groups,
                    separable=self.groups is self.blocks and self.groups.count > 1,
                    z=z,
                    g=state.g,
                    moving=moving & first.usable,
                    held=held,
                ),
                first.s,
                second if has_second else None,
                bounded=self.system.bounded,
            )
            new, g_new, shortened = found.z, found.g, found.shortened
            work = more_work(work, residuals=found.evaluations, factorizations=found.factorizations)
            fault = first_failed(fault, found.fault)
        else:
            new = jnp.where(moving, box.project(z + first.s), z)
            made = self._residual_after(first, new)
            g_new = jnp.where(moving, made.value, state.g)
            work = more_work(work, residuals=first.usable)
            fault = first_failed(fault, made.fault)

        if method.chord:
            size = self.blocks.largest
            r_new = box.residual(new, scale * g_new)
            slow = size(jnp.abs(r_new)) > _SLOWEST_CONTRACTION * size(jnp.abs(r))
            changed = self.blocks.any(held != box.held(new, scale * g_new))
            cut = self.blocks.any(self.groups.spread(shortened))
            memory = memory._replace(renew=on & (cut | slow | changed))
        return _Step(new, g_new, first.usable, memory, work, fault, forcing)

    def _residual_after(self, solved: _Linear, z: jax.Array) -> Evaluation:
        """Return G at the end of a step, which is not evaluated if the linear solve failed."""
        return lax.cond(
            solved.usable,
            lambda z: self.system.residual(z, self.start.p),
            lambda z: Evaluation(jnp.zeros_like(z), no_document_fault()),
            z,
        )

    def _jacobian(
        self, method: NewtonStep, state: _Iterate
    ) -> tuple[jax.Array, jax.Array, Any, SolveWork, DocumentFault]:
        """Return the matrix and the residual that a step solves with, both without the scale,
        and what the method keeps."""
        system, z, p = self.system, state.z, self.start.p
        layout = system.layout
        assert layout is not None
        work, one = no_work(), jnp.int64(1)
        if method.chord:
            kept: _Chord = state.memory
            # A block that has stopped forms none.
            renew = kept.renew & state.on

            def form(_: jax.Array) -> tuple[jax.Array, DocumentFault, jax.Array]:
                made = system.jacobian(z, p, {})
                renewed = by_row(layout, self.blocks.spread(renew))
                return jnp.where(renewed, made.value, kept.jacobian), made.fault, one

            jacobian, fault, formed = lax.cond(
                jnp.any(renew),
                form,
                lambda jacobian: (jacobian, no_document_fault(), jnp.int64(0)),
                kept.jacobian,
            )
            work = more_work(work, jacobians=formed)
            memory = kept._replace(jacobian=jacobian, formed=kept.formed | renew)
            return jacobian, state.g, memory, work, fault
        if not method.frozen:
            made = system.jacobian(z, p, {})
            return made.value, state.g, state.memory, more_work(work, jacobians=1), made.fault

        assert system.observeds is not None
        fault = no_document_fault()
        values = state.values
        if not values:
            samples = system.observeds(z, p)
            values, fault = samples.values, samples.fault
            work = more_work(work, observeds=1)
        if not method.relaxes_frozen:
            made = system.jacobian(z, p, values)
            work = more_work(work, jacobians=1)
            return made.value, state.g, (), work, first_failed(fault, made.fault)

        relaxed = {
            name: jnp.where(
                state.iterations == 0,
                values[name],
                factor * values[name] + (1.0 - factor) * state.memory[name],
            )
            for name, factor in self.start.frozen_factors.items()
        }
        made = system.jacobian(z, p, {**values, **relaxed})
        fault = first_failed(fault, made.fault)

        def moved(_: jax.Array) -> tuple[jax.Array, DocumentFault, jax.Array]:
            exact = system.jacobian(z, p, values)
            return product(layout, made.value - exact.value, z), exact.fault, one

        # The residual with the relaxed observeds, if it is affine in the unknowns.
        change, exact_fault, formed = lax.cond(
            (state.iterations > 0)
            & jnp.any(jnp.stack(list(self.start.frozen_factors.values())) != 1.0),
            moved,
            lambda z: (jnp.zeros_like(z), no_document_fault(), jnp.int64(0)),
            z,
        )
        work = more_work(work, jacobians=1 + formed)
        return made.value, state.g + change, relaxed, work, first_failed(fault, exact_fault)

    # The linear system

    def _solve(
        self,
        jacobian: jax.Array,
        shift: jax.Array,
        b: jax.Array,
        free: jax.Array,
        needed: jax.Array,
        relative: jax.Array | None = None,
        takes_flow: jax.Array | None = None,
    ) -> _Linear:
        """Solve `(shift I - scale jacobian) s = b` in the rows of the `free` unknowns, and
        `s = b` in the others. Only the blocks of the `needed` ones have to be solvable.

        An iterative solver stops at a residual of `relative` times the norm of `b`, by default
        at its own tolerance, and its last iterate is the solution whether it got there or not.

        A group of unknowns that `takes_flow` has the solution zero, and is not singular, if a
        direct solver finds one of its matrices singular and that matrix is finite.
        """
        layout, solver = self.system.layout, self.system.solver
        assert layout is not None and solver is not None
        blocks = self.system.linear_blocks
        needed = blocks.spread(blocks.any(needed))
        matrix = system_matrix(layout, jacobian, self.start.scale, shift, ~free | ~needed)
        factored = jnp.any(needed)
        if isinstance(solver, GMRES):
            # The steps that are known go to the right-hand side.
            known = jnp.where(free, 0.0, b)
            rest = jnp.where(free, b - ordered_product(layout, matrix, known), 0.0)
            factors, usable = solver.factor(without_columns(layout, matrix, ~free))
            tolerance = solver.rtol if relative is None else relative
            s = solver.solve(factors, rest, tolerance * two_norm(b)).x
            s = jnp.where(free, s, b)
            factored &= solver.factors_blocks
        else:
            factors, usable = solver.factor(matrix)
            s = solver.solve(factors, b)
        singular = blocks.any(needed & ~by_position(layout, usable))
        if takes_flow is not None and not isinstance(solver, GMRES):

            def fallback() -> tuple[jax.Array, jax.Array]:
                finite = by_position(layout, finite_blocks(layout, matrix))
                flows = needed & blocks.spread(singular) & finite & self.groups.spread(takes_flow)
                zero = self.groups.spread(self.groups.any(flows))
                return jnp.where(zero, 0.0, s), singular & ~blocks.any(flows)

            s, singular = lax.cond(jnp.any(singular), fallback, lambda: (s, singular))
        return _Linear(
            s=jnp.where(needed, s, 0.0),
            singular=singular,
            usable=~jnp.any(singular) & jnp.all(jnp.isfinite(s) | ~needed),
            shift=blocks.largest(shift),
            factorizations=factored.astype(jnp.int64),
        )


class _StepLimit(NamedTuple):
    """The steps of `ptc.step_limit`, which move no unknown by more than a share of the width of
    its box (spec/methods.md §15.4)."""

    groups: Blocks
    share: jax.Array
    """f64[groups]"""
    width: jax.Array
    """f64[unknowns]: that of the box, infinite where it is empty or not finite."""
    inverse: jax.Array
    """f64[groups]: the inverse of the longest pseudo-time step with which the flow alone moves
    no unknown too far."""

    @classmethod
    def of(cls, share: jax.Array, box: Box, flow: jax.Array, groups: Blocks) -> "_StepLimit":
        """`flow` is the residual of the free unknowns, and zero for the others."""
        width = box.upper - box.lower
        width = jnp.where(width > 0, width, jnp.inf)
        inverse = groups.largest(jnp.abs(flow) / (groups.spread(share) * width))
        return cls(groups, share, width, inverse)

    @property
    def applies(self) -> jax.Array:
        """bool[groups]: those with an unknown that has a rate and a finite box."""
        return self.inverse > 0

    def limited(self, s: jax.Array, flow: jax.Array, g: jax.Array) -> jax.Array:
        """Return the step `s`, or that of the flow where `s` goes against the residual `g`,
        which has no scale, and no more of either than the share allows."""
        groups, spread = self.groups, self.groups.spread
        backwards = self.applies & (groups.total(s * g) <= 0)
        inverse = jnp.where(self.applies, self.inverse, 1.0)
        s = jnp.where(spread(backwards), flow / spread(inverse), s)
        longest = groups.largest(jnp.abs(s) / (spread(self.share) * self.width))
        return s / spread(jnp.maximum(1.0, longest))

    def share_after(self, moved: jax.Array, g: jax.Array) -> jax.Array:
        """Return the shares after a step that moved the unknowns to where the residual is `g`."""
        passed = self.groups.total(moved * g) < 0
        return jnp.where(passed, 0.5 * self.share, self.share)


def _shifts(
    factor: float, r: jax.Array, width: jax.Array, blocks: Blocks
) -> tuple[jax.Array, jax.Array]:
    """Return the shift of each block, and the one to use if a step without any fails, which
    is zero where there is none (spec/methods.md §15.3)."""
    size = jnp.abs(r)
    has_box = jnp.isfinite(width) & (width > 0)
    relative = blocks.largest(jnp.where(has_box, size / jnp.where(has_box, width, 1.0), 0.0))
    absolute = factor * blocks.largest(size)
    waits = blocks.any(has_box) & (relative == 0)
    shift = jnp.where(relative > 0, factor * relative, jnp.where(waits, 0.0, absolute))
    return shift, jnp.where(waits, absolute, 0.0)
