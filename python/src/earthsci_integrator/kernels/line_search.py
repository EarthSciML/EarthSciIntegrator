"""The backtracking line search of a `solve` node (spec/methods.md §15.3).

A step is tried at the lengths 1, 1/2, ..., 2^-10, then at the lengths at which an unknown
reaches a bound. Each group of unknowns takes the first length that lowers its own merit. With
a second step, for groups whose first fails at every length, that is tried at the same lengths
before the bounds of the first are.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..operators.interface import DocumentFault, Evaluation, no_document_fault
from .algebraic import Blocks, Box
from .explicit import first_failed

TRIALS = 11
LENGTHS = 0.5 ** np.arange(TRIALS)
SMALLEST = float(LENGTHS[-1])
_DECREASE = 1e-4


class SecondStep(NamedTuple):
    """The step that a search tries when its first one fails."""

    step: jax.Array
    usable: jax.Array
    """Whether there is one."""
    factorizations: jax.Array


@dataclass(frozen=True, eq=False)
class Search:
    """What a search is about."""

    residual: Callable[[jax.Array], Evaluation]
    """G, without its scale."""
    box: Box
    scale: jax.Array
    groups: Blocks
    """The unknowns that take one length."""
    separable: bool
    """Whether the residual of a group reads only the group's unknowns."""
    z: jax.Array
    g: jax.Array
    """G at `z`."""
    moving: jax.Array
    """bool: the unknowns that take the step. The others keep their values."""
    held: jax.Array
    """bool: those whose equation is that they reach a bound."""


class _Lengths(NamedTuple):
    """The length of each group, and whether it is one of the second step."""

    length: jax.Array
    second: jax.Array


class _Tried(NamedTuple):
    """An iterate that was evaluated."""

    lengths: _Lengths
    z: jax.Array
    g: jax.Array


class Found(NamedTuple):
    """The iterate that a search ends at."""

    z: jax.Array
    g: jax.Array
    shortened: jax.Array
    """bool: for each group, whether its length is not 1."""
    evaluations: jax.Array
    factorizations: jax.Array
    fault: DocumentFault
    """The first failed check of a trial. The residual is not a number there, so no group
    accepts it, and the iterate can have passed all checks."""


class _State(NamedTuple):
    """What the loop over the trials carries."""

    row: jax.Array
    decided: jax.Array
    chosen: _Lengths
    second: SecondStep
    kept: _Tried
    """For each group, the trial it chose, or the shortest of the first step. The two groups of
    an inseparable residual can have chosen different ones."""
    last: _Tried
    evaluations: jax.Array
    fault: DocumentFault


def search(
    problem: Search,
    step: jax.Array,
    second_step: Callable[[jax.Array], SecondStep] | None,
    *,
    bounded: bool,
) -> Found:
    """Return the iterate that the step leads to.

    `second_step` computes the other step, given the groups that are decided. Without `bounded`
    no unknown has a bound, and no length ends at one.
    """
    groups, box, z = problem.groups, problem.box, problem.z
    spread = groups.spread
    merit = _merit(problem, z, problem.g)
    lengths = [jnp.broadcast_to(jnp.asarray(LENGTHS)[:, None], (TRIALS, groups.count))]
    if second_step is not None:
        lengths = lengths * 2
    before_bounds = TRIALS * len(lengths)
    if bounded:
        lengths.append(_lengths_to_bounds(problem, step))
    table = jnp.concatenate(lengths)

    def tried_at(lengths: _Lengths, second: jax.Array) -> jax.Array:
        used = jnp.where(spread(lengths.second), second, step)
        return jnp.where(problem.moving, box.project(z + spread(lengths.length) * used), z)

    def keep_going(state: _State) -> jax.Array:
        return (state.row < table.shape[0]) & ~jnp.all(state.decided)

    def trial(state: _State) -> _State:
        row, second = state.row, state.second
        in_second = jnp.bool_(False)
        if second_step is not None:
            second = lax.cond(row == TRIALS, second_step, lambda _: second, state.decided)
            in_second = (row >= TRIALS) & (row < 2 * TRIALS)
        length = table[row]
        trying = ~state.decided & jnp.isfinite(length) & (~in_second | second.usable)
        lengths = _Lengths(
            jnp.where(state.decided, state.chosen.length, jnp.where(trying, length, 0.0)),
            jnp.where(state.decided, state.chosen.second, in_second),
        )
        state = state._replace(second=second)

        def evaluate(state: _State) -> _State:
            at = tried_at(lengths, second.step)
            made = problem.residual(at)
            of_trying = spread(trying)
            g = jnp.where(of_trying, made.value, problem.g) if problem.separable else made.value
            accepted = trying & (
                _merit(problem, at, g) <= (1.0 - _DECREASE * lengths.length) * merit
            )
            first_ladder = row < TRIALS
            now = _Tried(lengths, at, g)
            keep = accepted | (trying & first_ladder)
            if not (problem.separable or groups.count == 1):
                keep = jnp.broadcast_to(first_ladder, keep.shape)
            return state._replace(
                row=row + 1,
                decided=state.decided | accepted,
                chosen=_choose(accepted, lengths, state.chosen),
                kept=_Tried(
                    _choose(keep, lengths, state.kept.lengths),
                    jnp.where(spread(keep), at, state.kept.z),
                    jnp.where(spread(keep), g, state.kept.g),
                ),
                last=now,
                evaluations=state.evaluations + 1,
                fault=first_failed(state.fault, made.fault),
            )

        # Where no group has this length, none has a later one of its kind either.
        def next_kind(state: _State) -> _State:
            ends = row < before_bounds
            return state._replace(
                row=jnp.where(ends, before_bounds, table.shape[0]).astype(jnp.int32)
            )

        return lax.cond(jnp.any(trying), evaluate, next_kind, state)

    nothing = _Lengths(jnp.full(groups.count, SMALLEST), jnp.zeros(groups.count, bool))
    unmoved = _Tried(nothing, z, problem.g)
    end = lax.while_loop(
        keep_going,
        trial,
        _State(
            row=jnp.int32(0),
            decided=~groups.any(problem.moving),
            chosen=nothing,
            second=SecondStep(jnp.zeros_like(step), jnp.bool_(False), jnp.int64(0)),
            kept=unmoved,
            last=unmoved,
            evaluations=jnp.int64(0),
            fault=no_document_fault(),
        ),
    )
    found = Found(
        z=end.kept.z,
        g=end.kept.g,
        shortened=groups.any(problem.moving) & (end.chosen.length != 1.0),
        evaluations=end.evaluations,
        factorizations=end.second.factorizations,
        fault=end.fault,
    )
    if problem.separable or groups.count == 1:
        return found

    def is_final(tried: _Tried) -> jax.Array:
        same = jax.tree.map(lambda a, b: jnp.all(a == b), tried.lengths, end.chosen)
        return same.length & same.second

    def evaluate(_: _Tried) -> tuple[jax.Array, jax.Array, jax.Array, DocumentFault]:
        at = tried_at(end.chosen, end.second.step)
        made = problem.residual(at)
        return at, made.value, jnp.int64(1), made.fault

    def known(tried: _Tried) -> tuple[jax.Array, jax.Array, jax.Array, DocumentFault]:
        return tried.z, tried.g, jnp.int64(0), no_document_fault()

    from_last = is_final(end.last)
    candidate = jax.tree.map(lambda a, b: jnp.where(from_last, a, b), end.last, end.kept)
    made = lax.cond(from_last | is_final(end.kept), known, evaluate, candidate)
    return found._replace(
        z=made[0],
        g=made[1],
        evaluations=end.evaluations + made[2],
        fault=first_failed(end.fault, made[3]),
    )


def _choose(where: jax.Array, new: _Lengths, old: _Lengths) -> _Lengths:
    return jax.tree.map(lambda a, b: jnp.where(where, a, b), new, old)


def _merit(problem: Search, z: jax.Array, g: jax.Array) -> jax.Array:
    r = problem.box.residual(z, problem.scale * g)
    return 0.5 * problem.groups.total(r * r)


def _lengths_to_bounds(problem: Search, step: jax.Array) -> jax.Array:
    """Return [trial, group]: the lengths at which a free unknown of each group reaches a
    bound, ascending and without repeats, with NaN where there are no more."""
    z, box, groups = problem.z, problem.box, problem.groups
    bound = jnp.where(step > 0, box.upper, box.lower)
    length = (bound - z) / jnp.where(step == 0, 1.0, step)
    counts = problem.moving & ~problem.held & (step != 0) & (length > SMALLEST) & (length < 1.0)
    length = jnp.where(counts, length, jnp.inf)
    order = jnp.lexsort((length, groups.number))
    length, group = length[order], jnp.asarray(groups.number)[order]
    repeats = (length[1:] == length[:-1]) & (group[1:] == group[:-1])
    new = jnp.isfinite(length) & ~jnp.concatenate([jnp.zeros(1, bool), repeats])
    count = jax.ops.segment_sum(new.astype(jnp.int32), group, groups.count)
    before = jnp.cumsum(count) - count
    rank = jnp.cumsum(new) - 1 - before[group]
    table = jnp.full((TRIALS, groups.count), jnp.nan)
    return table.at[jnp.where(new, rank, TRIALS), group].set(length, mode="drop")
