"""The `split_explicit` node: a three-stage Runge-Kutta step whose fast operators take
smaller substeps inside each stage (spec/methods.md §17).

Stage k restarts from the state y0 at the start of the step and covers a third, a half or
the whole of it. Its slow tendency R is evaluated once, at the state y* that the stage
before reached, and is constant during the stage's substeps. In a substep each fast
operator in turn advances its own states under itself and R.

The stages are one device loop, and the substeps of a stage another inside it. So every
operator is compiled once for each of its roles, whatever the number of substeps.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..errors import UnsupportedError
from ..kernels.controllers import Failure
from ..kernels.explicit import first_failed
from ..kernels.implicit import (
    Factored,
    ImplicitResult,
    factor_step,
    linearized_step,
    sdirk_step,
    theta_step,
)
from ..kernels.linearized import Linearized, Work, no_work
from ..kernels.newton import NewtonOptions
from ..numerics import call_operator, protected
from ..operators.interface import (
    DocumentFault,
    Forcing,
    Operator,
    SamplingOperator,
    no_document_fault,
)
from ..problem import Problem
from ..schedule import Bindings, FrozenOperator, LeafNode, PrecisionRoles, SplitExplicitNode
from ..tableau import tableau
from ..time_arithmetic import fires_in
from .bindings import as_index
from .carry import Carry, Interval, Local, NodeFunction, SegmentInputs
from .context import BuildContext
from .forcing import ForcingEpochs
from .leaf import tolerances_of
from .linearization import Linearization, automatic_linsolve, build_linearization
from .method import Equations, newton_options
from .split_rules import check_lists, check_operators, observeds_of
from .status import ReturnCode, Status, first_document_fault, first_fault

_STAGES = 3

# The parts of a node

type Values = Mapping[str, jax.Array]
"""Observeds by name."""


@dataclass(frozen=True, eq=False)
class _Member:
    """An operator in one of the node's lists."""

    operator: Operator
    states: slice | np.ndarray
    """The states it writes."""
    sizes: Mapping[int, str]
    """The parameters bound to a step size, by position."""

    @classmethod
    def of(cls, name: str, bindings: Bindings, problem: Problem) -> "_Member":
        operator = problem.operators[name]
        return cls(operator, as_index(operator.writes), _positions(bindings, problem))

    def names(self, listed: Sequence[str]) -> tuple[str, ...]:
        """Return which of the listed observeds it reads."""
        return tuple(name for name in listed if name in observeds_of(self.operator))

    def given(self, values: Values) -> Operator:
        return cast(SamplingOperator, self.operator).given(values) if values else self.operator


def _positions(bindings: Bindings, problem: Problem) -> dict[int, str]:
    return {problem.param_names.index(name): kind for name, kind in bindings.items()}


@dataclass(frozen=True, eq=False)
class _Implicit:
    """What an operator's implicit steps need besides its right-hand side."""

    linearization: Linearization
    newton: NewtonOptions

    @classmethod
    def of(
        cls, operator: Operator, node: SplitExplicitNode, context: BuildContext, alg: str
    ) -> "_Implicit":
        leaf = LeafNode(
            id=node.id,
            operators=(operator.name,),
            alg=alg,
            dt="step",
            linsolve=automatic_linsolve([operator]),
        )
        return cls(
            build_linearization(leaf, context, operator.writes),
            newton_options(tolerances_of(leaf.control, operator.writes, context), adaptive=False),
        )


@dataclass(frozen=True, eq=False)
class _After(_Member):
    """An operator applied by backward Euler right after a fast operator's step."""

    implicit: _Implicit
    reform: slice | np.ndarray | None
    """The followed operator's states to form again, among those it writes."""


@dataclass(frozen=True, eq=False)
class _Fast(_Member):
    """A fast operator."""

    theta: float
    """The weight of the end of a substep. At 0 it takes forward steps."""
    implicit: _Implicit | None
    """`None` for forward steps."""
    followers: tuple[_After, ...]


def _fast(name: str, node: SplitExplicitNode, context: BuildContext) -> _Fast:
    problem = context.problem
    member = _Member.of(name, {}, problem)
    operator = member.operator
    coupled = operator.reads is None or np.intersect1d(operator.reads, operator.writes).size > 0
    is_implicit = coupled and node.fast_alg.vertical == "implicit"

    def after(entry_name: str, reform: tuple[str, ...]) -> _After:
        own = _Member.of(entry_name, node.implicit_after_bind_dt.get(entry_name, {}), problem)
        formed = np.sort([i for state in reform for i in problem.layout.positions(state)])
        return _After(
            **vars(own),
            implicit=_Implicit.of(own.operator, node, context, "BackwardEuler"),
            reform=as_index(np.searchsorted(operator.writes, formed)) if reform else None,
        )

    return _Fast(
        **vars(member),
        theta=0.5 * (1.0 + node.fast_alg.epssm) if is_implicit else 0.0,
        implicit=_Implicit.of(operator, node, context, "Theta") if is_implicit else None,
        followers=tuple(
            after(entry.operator, entry.reform)
            for entry in node.implicit_after
            if entry.after == name
        ),
    )


# A step


class _Tally(NamedTuple):
    """The work of an invocation and how it went."""

    work: Work
    status: Status

    @property
    def goes_on(self) -> jax.Array:
        return self.status.code == ReturnCode.Success

    def add(self, more: Work) -> "_Tally":
        """Count work, unless the node has already met a fault."""
        goes_on = self.goes_on
        return self._replace(
            work=jax.tree.map(lambda total, x: total + jnp.where(goes_on, x, 0), self.work, more)
        )


class _Substep(NamedTuple):
    """What the loop over a stage's substeps carries."""

    done: jax.Array
    y: jax.Array
    lagged: tuple[Values, ...]
    """For each fast operator and each follower, its lagged observeds at the start of the
    substep before."""
    carried: tuple[Values, ...]
    """Its carried observeds at the end of the substep before."""
    factors: tuple[Factored | None, ...]
    """For each fast operator, the matrix that it factored in the stage's first substep."""
    sums: tuple[Values, ...]
    """For each scalar operator, the sums of its averaged observeds."""
    tally: _Tally


class _Stage(NamedTuple):
    """What the loop over the stages carries."""

    y: jax.Array
    """The state that the stage before reached, called y*."""
    carried: tuple[Values, ...]
    tally: _Tally


def build_split_explicit(node: SplitExplicitNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `split_explicit` node.

    A failed document check, a matrix that cannot be factored, Newton iterations that do
    not converge and a state that is not finite end the step, as they do in a leaf. The
    model state is then the one before the step.
    """
    check_lists(node)
    check_operators(node, context.problem)
    if any(
        context.config.precision.get(name, PrecisionRoles()) != PrecisionRoles()
        for name in ("default", node.id, *node.operators)
    ):
        raise UnsupportedError("a precision other than f64", node.id)
    return _SplitExplicit(node, context).advance


class _SplitExplicit:
    """A node's operators in their lists, and the steps they take."""

    def __init__(self, node: SplitExplicitNode, context: BuildContext) -> None:
        problem = context.problem

        def members(names: Iterable[str], bindings: Mapping[str, Bindings]) -> list[_Member]:
            return [_Member.of(name, bindings.get(name, {}), problem) for name in names]

        scalar_bindings = {
            name: {**node.bind_dt, **node.scalar_bind_dt.get(name, {})}
            for name in node.scalar + node.scalar_last
        }
        self.node, self.context = node, context
        self.slow = members(node.slow, {})
        self.frozen = [
            (entry, member)
            for entry, member in zip(node.frozen, members(node.roles["frozen"], {}), strict=True)
        ]
        self.frozen_first = members(node.frozen_first, {})
        # Each scalar operator once, as its samples are, and the lists as places among them.
        names = tuple(dict.fromkeys(node.scalar + node.scalar_last))
        self.scalar = members(names, scalar_bindings)
        self.scalar_lists = [
            [names.index(name) for name in listed]
            for listed in (node.scalar, node.scalar_last or node.scalar)
        ]
        self.finish_last = members(node.finish_last, node.finish_bind_dt)
        self.fast = [_fast(name, node, context) for name in node.fast]
        self.samplers: list[_Member] = [
            member for fast in self.fast for member in (fast, *fast.followers)
        ]
        self.maps = [
            (problem.maps[name], _positions(node.stage_map_bind_dt.get(name, {}), problem))
            for name in node.stage_map
        ]
        fast_states = _states(self.fast)
        others = _states(
            [*self.slow, *(m for _, m in self.frozen), *self.frozen_first, *self.scalar]
        )
        self.others = as_index(np.setdiff1d(others, fast_states))
        self.fast_states = as_index(fast_states)
        self.every_state = as_index(
            np.union1d(np.union1d(others, fast_states), _states(self.finish_last))
        )

    def advance(
        self, carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        if inputs.forcing.current:
            raise UnsupportedError("operators that read data", self.node.id)
        step = _Step(self, carry, interval, inputs.buffers)
        u, held, tally = step.take()
        usable = tally.goes_on
        number = self.context.leaf_numbers[self.node.id]
        advanced = carry._replace(
            u=jnp.where(usable, u, carry.u),
            held=held,
            counts=carry.counts.with_work(number, tally.work),
            status=tally.status,
        )
        return advanced, local


def _states(members: Iterable[_Member]) -> np.ndarray:
    writes = [member.operator.writes for member in members]
    return np.unique(np.concatenate([np.zeros(0, int), *writes]))


class _Step:
    """One step of a node, from the state in the carry over an interval."""

    def __init__(
        self, parts: _SplitExplicit, carry: Carry, interval: Interval, forcing: Forcing
    ) -> None:
        self.parts, self.node = parts, parts.node
        self.carry, self.interval, self.forcing = carry, interval, forcing
        self.y0 = carry.u
        whole, substeps = interval.dt, self.node.substeps
        # The stages of spec/methods.md §17.
        self.sizes = jnp.stack([whole / 3.0, 0.5 * whole, whole])
        self.counts = jnp.array([1, substeps // 2, substeps])
        self.substep_sizes = jnp.stack([whole / 3.0, whole / substeps, whole / substeps])
        self.offsets = jnp.stack([jnp.zeros_like(whole), whole / 3.0, 0.5 * whole])

    # Faults and parameters

    def checked(self, tally: _Tally, fault: DocumentFault) -> _Tally:
        """Record a failed document check."""
        return tally._replace(status=first_document_fault(tally.status, fault, **self._where()))

    def finite(self, tally: _Tally, values: jax.Array) -> _Tally:
        """Record a state that is not finite."""
        bad = ~jnp.all(jnp.isfinite(values))
        return self._failed(tally, bad, ReturnCode.Unstable)

    def _failed(self, tally: _Tally, tripped: jax.Array, code: ReturnCode) -> _Tally:
        status = first_fault(tally.status, tripped, code=code, **self._where())
        return tally._replace(status=status)

    def _where(self) -> dict[str, Any]:
        clock = self.carry.clock
        return {
            "node": self.parts.context.node_numbers[self.node.id],
            "macro_index": clock.macro_index,
            "macro_t": clock.t,
            "node_t": self.interval.t0,
        }

    def bound(self, sizes: Mapping[int, str], h: jax.Array) -> jax.Array:
        """Return the parameters with those in `sizes` set, `h` being the step's own size."""
        p = self.carry.p
        for position, kind in sizes.items():
            p = p.at[position].set(self.interval.macro_dt if kind == "macro" else h)
        return p

    # Tendencies and samples

    def tendency(
        self,
        members: Iterable[_Member],
        u: jax.Array,
        t: jax.Array,
        h: jax.Array,
        values: Iterable[Values] | None = None,
    ) -> tuple[jax.Array, DocumentFault]:
        """Return the sum of the operators over the model state.

        `values` holds, for each operator, the observeds it is given.
        """
        total, fault = jnp.zeros_like(u), no_document_fault()
        members = list(members)
        for member, own in zip(members, values or [{}] * len(members), strict=True):
            made = call_operator(
                member.given(own).rhs, u, self.bound(member.sizes, h), t, self.forcing
            )
            total = total.at[member.states].add(made.value)
            fault = first_failed(fault, made.fault)
        return total, fault

    def samples(
        self,
        tally: _Tally,
        members: Sequence[_Member],
        listed: Sequence[str],
        u: jax.Array,
        t: jax.Array,
        h: jax.Array,
        held: Sequence[Values] | None = None,
    ) -> tuple[_Tally, tuple[Values, ...]]:
        """Return, for each operator, the observeds of a list that it reads, at a state.

        `held` holds, for each operator, the values that these observeds are formed with.
        """
        found: list[Values] = []
        for i, member in enumerate(members):
            names = member.names(listed)
            if not names:
                found.append({})
                continue
            operator = cast(SamplingOperator, member.given(held[i] if held else {}))
            made = call_operator(
                operator.sample, names, u, self.bound(member.sizes, h), t, self.forcing
            )
            tally = self.checked(tally, made.fault)
            found.append({name: made.values[name] for name in names})
        return tally, tuple(found)

    # The step

    def take(self) -> tuple[jax.Array, tuple[jax.Array, ...], _Tally]:
        """Return the state after the step, the held tendencies and what the step did."""
        parts, node, interval = self.parts, self.node, self.interval
        t0, whole, y0 = interval.t0, interval.dt, self.y0
        tally = _Tally(no_work(), self.carry.status)
        frozen, held, fault = self._frozen()
        tally = self.checked(tally, fault)
        frozen_first = None
        if parts.frozen_first:
            frozen_first, fault = self.tendency(parts.frozen_first, y0, t0, whole)
            tally = self.checked(tally.add(Work(jnp.int64(1))), fault)
        tally, starts = self.samples(tally, parts.scalar, node.step_start, y0, t0, whole)
        carried = _zeros(lambda: self.samples(tally, parts.samplers, node.carry, y0, t0, whole)[1])

        def stage(k: jax.Array, state: _Stage) -> _Stage:
            return self._stage(k, state, frozen, frozen_first, starts)

        end = lax.fori_loop(0, _STAGES, stage, _Stage(y0, carried, tally))
        return end.y, held, end.tally

    def _frozen(self) -> tuple[jax.Array, tuple[jax.Array, ...], DocumentFault]:
        """Return the sum of the frozen tendencies, those to hold, and a failed check."""
        interval, y0 = self.interval, self.y0
        total, fault = jnp.zeros_like(y0), no_document_fault()
        held = list(self.carry.held)

        def evaluated(member: _Member) -> tuple[jax.Array, DocumentFault]:
            made = call_operator(member.operator.rhs, y0, self.carry.p, interval.t0, self.forcing)
            return made.value, made.fault

        entry: FrozenOperator
        for entry, member in self.parts.frozen:
            if entry.period is None:
                value, failed = evaluated(member)
            else:
                number = self.parts.context.held_numbers[self.node.id, entry.operator]
                last = held[number]
                fires = jnp.any(jnp.isnan(last)) | fires_in(
                    jnp, entry.period, entry.phase, interval.t0, interval.t1
                )
                value, failed = lax.cond(
                    fires,
                    lambda member=member: evaluated(member),
                    lambda last=last: (last, no_document_fault()),
                )
                held[number] = value
            total = total.at[member.states].add(value)
            fault = first_failed(fault, failed)
        return total, tuple(held), fault

    def _stage(
        self,
        k: jax.Array,
        state: _Stage,
        frozen: jax.Array,
        frozen_first: jax.Array | None,
        starts: tuple[Values, ...],
    ) -> _Stage:
        """Take stage `k`, counted from 0."""
        parts, node = self.parts, self.node
        t0, size, t = self.interval.t0, self.sizes[k], self.interval.t0 + self.offsets[k]
        is_last = k == _STAGES - 1
        before, tally = state.y, state.tally
        slow, fault = self.tendency(parts.slow, before, t, size)
        tally = self.checked(tally.add(Work(jnp.int64(1))), fault)
        tendency = slow + frozen
        if frozen_first is not None:
            tendency = tendency + jnp.where(k == 0, frozen_first, 0.0)

        first_size = (t0 + self.substep_sizes[k]) - t0
        tally, held = self.samples(tally, parts.samplers, node.hold, before, t, first_size)
        held = tuple(
            {
                name: jnp.where(k > 0, 0.0, value) if name in node.hold_first else value
                for name, value in values.items()
            }
            for values in held
        )
        end = self._substeps(k, state._replace(tally=tally), protected(tendency), held)
        y, tally = end.y, end.tally

        if parts.scalar:
            means = jax.tree.map(lambda x: x / self.counts[k], end.sums)
            values = [{**start, **mean} for start, mean in zip(starts, means, strict=True)]

            def scalar(places: list[int]) -> tuple[jax.Array, DocumentFault]:
                chosen = [parts.scalar[i] for i in places]
                return self.tendency(chosen, before, t, size, [values[i] for i in places])

            others, last = parts.scalar_lists
            if others == last:
                added, fault = scalar(others)
            else:
                added, fault = lax.cond(is_last, lambda: scalar(last), lambda: scalar(others))
            tally = self.checked(tally.add(Work(jnp.int64(1))), fault)
            tendency = tendency + added
        y = y.at[parts.others].set(self.y0[parts.others] + size * tendency[parts.others])

        if parts.finish_last:
            finish, fault = lax.cond(
                is_last,
                lambda: self.tendency(parts.finish_last, before, t, size),
                lambda: (jnp.zeros_like(y), no_document_fault()),
            )
            tally = self.checked(tally.add(Work(is_last.astype(jnp.int64))), fault)
            y = y + size * finish
        tally = self.finite(tally, y[parts.every_state])

        for operator, sizes in parts.maps:
            made = call_operator(
                operator.apply, y, self.bound(sizes, size), t0 + size, size, self.forcing
            )
            y = y.at[as_index(operator.writes)].set(made.value)
            tally = self.finite(self.checked(tally, made.fault), made.value)
        return _Stage(y, end.carried, tally)

    def _substeps(
        self, k: jax.Array, state: _Stage, tendency: jax.Array, held: tuple[Values, ...]
    ) -> _Substep:
        """Take the substeps of stage `k` under a constant `tendency` and `held` observeds."""
        parts, node = self.parts, self.node
        t0, stage_size = self.interval.t0, self.sizes[k]
        count, size = self.counts[k], self.substep_sizes[k]

        def substep(now: _Substep) -> _Substep:
            s, y, tally = now.done, now.y, now.tally
            is_first = s == 0
            start = t0 + s * size
            # The last one ends where the stage does, to the last bit.
            end = jnp.where(s + 1 == count, t0 + stage_size, t0 + (s + 1) * size)
            h = end - start
            tally, current = self.samples(tally, parts.samplers, node.lag, y, start, h, held)
            lagged = jax.tree.map(lambda x, last: jnp.where(is_first, x, last), current, now.lagged)
            factors = []
            for (fast, own), kept in zip(
                self._given(held, lagged, now.carried), now.factors, strict=True
            ):
                taken = _Taking(self, fast, own, (start, end, h), tendency[fast.states])
                y, tally, kept = taken.advance(y, tally, is_first, kept)
                factors.append(kept)

            tally, carried = self.samples(tally, parts.samplers, node.carry, y, end, h, held)
            # The other states of an average are those the stage started from.
            mixed = state.y.at[parts.fast_states].set(y[parts.fast_states])
            tally, reached = self.samples(tally, parts.scalar, node.average, mixed, end, stage_size)
            sums = jax.tree.map(jnp.add, now.sums, reached)
            return _Substep(s + 1, y, current, carried, tuple(factors), sums, tally)

        def sampled(members: Sequence[_Member], listed: Sequence[str]) -> tuple[Values, ...]:
            return _zeros(lambda: self.samples(state.tally, members, listed, self.y0, t0, size)[1])

        lagged = sampled(parts.samplers, node.lag)
        times = t0, t0 + size, size
        start = _Substep(
            done=jnp.int64(0),
            y=self.y0,
            lagged=lagged,
            carried=state.carried,
            factors=tuple(
                _zeros(_Taking(self, fast, own, times, tendency[fast.states]).factored)
                if fast.implicit is not None and node.fast_alg.jacobian == "stage"
                else None
                for fast, own in self._given(held, lagged, state.carried)
            ),
            sums=sampled(parts.scalar, node.average),
            tally=state.tally,
        )
        return lax.while_loop(lambda now: (now.done < count) & now.tally.goes_on, substep, start)

    def _given(
        self, held: tuple[Values, ...], lagged: tuple[Values, ...], carried: tuple[Values, ...]
    ) -> list[tuple[_Fast, list[Values]]]:
        """Return each fast operator with what it and then each of its followers is given."""
        values = iter({**a, **b, **c} for a, b, c in zip(held, lagged, carried, strict=True))
        return [(fast, list(islice(values, 1 + len(fast.followers)))) for fast in self.parts.fast]

    def took(self, tally: _Tally, made: ImplicitResult) -> _Tally:
        """Record the work and the outcome of an operator's step."""
        tally = self.checked(tally.add(made.work), made.fault)
        diverged = made.failure == Failure.NO_CONVERGENCE
        tally = self._failed(tally, diverged, ReturnCode.ConvergenceFailure)
        singular = made.failure == Failure.SINGULAR_MATRIX
        return self.finite(self._failed(tally, singular, ReturnCode.Unstable), made.u)


def _zeros[T](function: Callable[[], T]) -> T:
    """Return zeros like the result of a function, without calling it in the program."""
    return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), jax.eval_shape(function))


class _Taking:
    """One substep of a fast operator and its followers."""

    def __init__(
        self,
        step: _Step,
        fast: _Fast,
        values: Sequence[Values],
        times: tuple[jax.Array, jax.Array, jax.Array],
        tendency: jax.Array,
    ) -> None:
        self.step, self.fast, self.values = step, fast, values
        self.start, self.end, self.h = times
        self.tendency = tendency
        """The slow tendency of the operator's states."""

    def _equations(
        self, member: _Member, values: Values, y: jax.Array, added: jax.Array | None = None
    ) -> Equations:
        return Equations(
            operators=(member.given(values),),
            parts=(slice(None),),
            states=member.states,
            model=y,
            parameters=lambda h: self.step.bound(member.sizes, h),
            forcing=ForcingEpochs(self.step.forcing),
            added=added,
        )

    def _linearized(self, implicit: _Implicit, equations: Equations) -> Linearized:
        return implicit.linearization.of(equations.operators[0]).at_step(
            equations.place, equations.parameters(self.h), equations.forcing
        )

    def factored(self) -> Factored:
        """Return what `advance` keeps for the stage's later substeps, for its shape."""
        fast, y = self.fast, self.step.y0
        assert fast.implicit is not None
        linear = self._linearized(fast.implicit, self._equations(fast, self.values[0], y))
        return factor_step(linear, y[fast.states], self.start, self.h, fast.theta)

    def advance(
        self, y: jax.Array, tally: _Tally, is_first: jax.Array, kept: Factored | None
    ) -> tuple[jax.Array, _Tally, Factored | None]:
        """Return the model state after the substep, and the matrix to keep for the next."""
        fast, options = self.fast, self.step.node.fast_alg
        equations = self._equations(fast, self.values[0], y, self.tendency)
        x, f = y[fast.states], equations.rhs(self.h)
        if fast.implicit is None:
            slope = f(x, self.start)
            none = jnp.int32(Failure.NONE)
            made = ImplicitResult(
                x + self.h * slope.value, None, none, Work(jnp.int64(1)), slope.fault
            )
        else:
            linear = self._linearized(fast.implicit, equations)
            at = x, self.start, self.h
            if options.implicit_solve == "converged":
                made = theta_step(fast.theta, f, linear, *at, fast.implicit.newton)
            elif kept is None:
                made = linearized_step((f,), linear, *at, fast.theta)
            else:
                kept = lax.cond(
                    is_first,
                    lambda kept: factor_step(linear, *at, fast.theta),
                    lambda kept: kept,
                    kept,
                )
                made = linearized_step((f,), linear, *at, fast.theta, kept)
                formed = is_first.astype(jnp.int64)
                made = made._replace(
                    work=made.work._replace(jacobians=formed, factorizations=formed)
                )
        tally = self.step.took(tally, made)
        new = made.u
        for follower, values in zip(fast.followers, self.values[1:], strict=True):
            after = self._equations(follower, values, y.at[fast.states].set(new))
            damped = sdirk_step(
                tableau("BackwardEuler"),
                after.rhs(self.h),
                self._linearized(follower.implicit, after),
                after.model[after.states],
                self.start,
                self.h,
                follower.implicit.newton,
            )
            tally = self.step.took(tally, damped)
            new = after.place(damped.u)[fast.states]
            if follower.reform is not None:
                formed, tally = self._formed_again(equations, x, made.u, new, tally)
                new = new.at[follower.reform].set(formed[follower.reform])
        return y.at[fast.states].set(new), tally, kept

    def _formed_again(
        self, equations: Equations, x: jax.Array, own: jax.Array, new: jax.Array, tally: _Tally
    ) -> tuple[jax.Array, _Tally]:
        """Return the fast operator's step from `x` with its end evaluated at `new`.

        `own` is the state its step gave, which is what a forward step gives again.
        """
        theta = self.fast.theta
        if theta == 0.0:
            return own, tally
        f = replace(equations, added=None).rhs(self.h)
        end = f(new, self.end)
        slope, fault, calls = theta * end.value, end.fault, 1
        if theta != 1.0:
            start = f(x, self.start)
            slope = slope + (1.0 - theta) * start.value
            fault, calls = first_failed(fault, start.fault), 2
        formed = x + self.h * (slope + self.tendency)
        tally = self.step.checked(tally.add(Work(jnp.int64(calls))), fault)
        return formed, self.step.finite(tally, formed)
