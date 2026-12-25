"""A fixed-step run in plain Python, one step at a time.

This is the oracle for the host's clock and for whole runs. It follows spec/run-config.md
§4.7 and spec/methods.md §10 directly and shares no code with the runtime but the
coefficient tables.
"""

import math
from itertools import pairwise

import numpy as np

from earthsci_integrator.problem import RunOptions, RunSpec
from earthsci_integrator.schedule import (
    LeafNode,
    MacroStep,
    RunConfig,
    SequenceNode,
    StrangNode,
    SubcycleNode,
)
from earthsci_integrator.tableau import tableau
from hand_built import plain_step


def spec_of(problem, node, tspan, dt, outputs=None, *, step=None, **options):
    """Return a run of `node` with macro steps of `dt`."""
    return RunSpec(
        problem=problem,
        config=RunConfig(model=problem.name, schedule=node, step=step or MacroStep(dt=dt)),
        tspan=tspan,
        output_times=np.array([tspan[1]] if outputs is None else outputs, dtype=float),
        options=RunOptions(**options),
    )


def plain_steps(dt, t0, t1, stops=()):
    """Return the steps of one invocation as `(t, h)`, and the time after each."""
    size = t1 - t0 if dt in ("step", "accumulated") else dt
    pending = [stop for stop in stops if t0 < stop < t1] + [t1]
    t, steps, ends = t0, [], []
    while t < t1:
        stop = next(s for s in pending if s > t)
        lands = size + 100 * math.ulp(max(abs(t), abs(stop))) >= stop - t
        h = min(size, stop - t) if lands else size
        steps.append((t, h))
        t = stop if lands else t + h
        ends.append(t)
    return steps, ends


def plain_walk(node, t0, t1):
    """Yield `(node, t0, t1)` for each leaf and map that runs over an interval, in order."""
    if isinstance(node, SequenceNode):
        for child in node.children:
            yield from plain_walk(child, t0, t1)
    elif isinstance(node, StrangNode):
        middle = t0 + (t1 - t0) / 2
        for child in node.children[:-1]:
            yield from plain_walk(child, t0, middle)
        yield from plain_walk(node.children[-1], t0, t1)
        for child in reversed(node.children[:-1]):
            yield from plain_walk(child, middle, t1)
    elif isinstance(node, SubcycleNode):
        for i in range(node.n):
            size = (t1 - t0) / node.n
            end = t1 if i == node.n - 1 else t0 + (i + 1) * size
            yield from plain_walk(node.child, t0 + i * size, end)
    else:
        yield node, t0, t1


def plain_run(problem, node, bounds):
    """Return the state after each macro step and the number of steps taken until then.

    It supports leaves, and `bind_dt` on them.
    """
    u, p, count = problem.u0.copy(), problem.p.copy(), 0
    states, counts = [u.copy()], [0]
    for t0, t1 in pairwise(bounds):
        for leaf, start, end in plain_walk(node, float(t0), float(t1)):
            assert isinstance(leaf, LeafNode)
            for t, h in plain_steps(leaf.dt, start, end)[0]:
                bound = p.copy()
                for name, kind in leaf.bind_dt.items():
                    sizes = {"leaf": h, "node": end - start, "macro": t1 - t0}
                    bound[problem.param_names.index(name)] = sizes[kind]
                u = _leaf_step(problem, leaf, u, bound, t, h)
                count += 1
        states.append(u.copy())
        counts.append(count)
    return np.array(states), counts


def _leaf_step(problem, leaf, u, p, t, h):
    """Take one step of a leaf. The states it does not write have a tendency of zero."""
    operators = [problem.operators[name] for name in leaf.operators]

    def f(stage, t):
        value = np.zeros_like(stage)
        for operator in operators:
            value[operator.writes] += operator.values(np, stage, p, t)
        return value

    new, _, _ = plain_step(tableau(leaf.alg), f, u, t, h)
    return new
