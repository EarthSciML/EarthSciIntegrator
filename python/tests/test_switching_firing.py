"""The side on which a leaf starts where its frozen tendencies depend on the size of its step.

A frozen operator with a period is evaluated anew in a step that contains a firing time, and
holds its tendency in any other. Its sum decides the side of a surface that the state is on, so
each attempt at the first step of an invocation decides with the sum of a step of its own size
(spec/methods.md §16.3, spec/run-config.md §4.6).

In most of these runs `x` rests on the surface `x > 1`, where the comparison is false, until
a firing at 1.5 gives it a rate. The rate of `c` is 1 up to there and 2 after it, so c(2) = 2.5.
It is 3 if the second invocation, which starts at 1, counts the firing from its start.
"""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import RunOptions, load_plan, replay, run
from earthsci_integrator.forcing import DataBuffer
from earthsci_integrator.host.tape import LeafRecord
from earthsci_integrator.schedule import Control, FrozenOperator, SubcycleNode
from hand_built import Formula
from made_plans import derivative_of, op, unknown
from planner import PLANNER, needs_compiler, needs_planner
from switching_problem import Switching, spec_for, steps_of

FIXTURE = Path(__file__).parents[2] / "tests/conformance/plans/fixtures/held_switching_start"
LOCATED = 1e-12
"""More than the width to which a crossing near 1.5 is located, 100 units in the last place."""
EXACT = 1e-9
"""The rates of `x` and `c` are constant in each step. What is left is the located width and the
rounding of some hundred steps."""


def assert_replays(spec, result):
    """Assert that the recorded steps lead to the same sides, and so to the same states.

    The replay is another program, whose operations may be rounded in their own way.
    """
    again = replay(spec, result.tape)
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-12, atol=1e-14)


# Planned models


def planned(tmp_path, case, *, oscillates=False, **control):
    """Plan the fixture with its operator `m` frozen, to fire every 2 from 1.5 on.

    `m` moves `M.x` at the rate `Rad.y / 2`, and `Rad.y` is 0 until 1 and 4 from there to 2.
    If `s` `oscillates`, it has a state whose error rejects a first attempt of size 1 there.
    """
    model = json.loads((FIXTURE / "model.esm").read_text())
    model["solver"]["time_span"]["end"] = 2
    models = model["models"]
    models["Rad"]["variables"]["y"]["default"] = 0
    models["Rad"]["equations"][1]["rhs"] = 4
    if oscillates:
        models["S"]["variables"]["z"] = unknown(0.0) | {"units": "1"}
        rate = op("*", "Rad.y", op("sin", op("*", 40, "t")))
        models["S"]["equations"].append(derivative_of("z", rate))
    config = json.loads((FIXTURE / f"{case}.run.json").read_text())
    leaf = config["schedule"]["sequence"][0]
    leaf["leaf"] = "s"
    leaf["control"] |= control
    leaf["frozen"] = [{"every": "m", "period": 2, "phase": 1.5, "hold": "tendency"}]
    (tmp_path / "model.esm").write_text(json.dumps(model))
    (tmp_path / "case.run.json").write_text(json.dumps({**config, "model": "model.esm"}))
    command = [PLANNER, tmp_path / "case.run.json", tmp_path / "plan"]
    subprocess.run(command, check=True, capture_output=True)
    return load_plan(tmp_path / "plan", options=RunOptions(history=True)).spec


def final(spec, result, name):
    return result.final_state[spec.problem.layout.positions(name)].item()


def second_of_the_leaf(result):
    """Return the record of the leaf's second invocation, which starts at 1."""
    leaves = (record for record in result.tape.records if isinstance(record, LeafRecord))
    (found,) = (record for record in leaves if record.path == "1/adaptive")
    return found


@needs_compiler
@needs_planner
@pytest.mark.parametrize("case", ["rodas4", "tsit5"])
def test_a_firing_inside_the_first_step_of_an_invocation(tmp_path, case):
    """The first step contains the firing, so `x` leaves the surface at its start, uncrossed.

    There is no attempt to spare for a crossing that is located.
    """
    spec = planned(tmp_path, case, dt0=1, maxiters=2)
    result = run(spec)
    assert result.succeeded
    assert second_of_the_leaf(result).steps == ((1.0, 1.0),)
    values = [final(spec, result, name) for name in ("M.x", "Rad.y", "S.c")]
    np.testing.assert_allclose(values, [3.0, 8.0, 3.0], rtol=1e-12)
    assert_replays(spec, result)


@needs_compiler
@needs_planner
@pytest.mark.parametrize("case", ["rodas4", "tsit5"])
def test_a_rejected_first_attempt_whose_retry_leaves_out_a_firing(tmp_path, case):
    """The step that contains the firing later crosses, and the crossing is located there: a
    shorter trial leaves the firing out and stays on the surface."""
    spec = planned(tmp_path, case, oscillates=True, dt0=1)
    result = run(spec)
    assert result.succeeded
    record = second_of_the_leaf(result)
    assert record.rejected > 0
    assert record.steps[0][1] < 0.5
    assert any(t < 1.5 and abs(t + h - 1.5) < LOCATED for t, h in record.steps)
    np.testing.assert_allclose(final(spec, result, "S.c"), 2.5, rtol=0, atol=EXACT)
    assert_replays(spec, result)


# Operators written by hand


def resting(*, level=None, count=None):
    """Return the operator of `x' = 0` and `c' = 1`, or 2 where `x` is above 1.

    With a `level`, the surface is where `x` is that data. `count` is called at each evaluation.
    """

    def field(xp, u, t, side, *data):
        if count is not None:
            jax.debug.callback(count)
        return xp.stack([0.0 * u[0], xp.where(side[0] < 0, 1.0, 2.0)])

    def distance(xp, u, t, *data):
        return u[:1] - (data[0] if level is not None else 1.0)

    buffers = [] if level is None else [0]
    return Switching(field, distance, 2, 1, strict=[0], buffers=buffers)


PUSH = Formula("push", [0], lambda u, p, t: jnp.where(t < 0.5, 0.0, 2.0)[None])
FIRES = (FrozenOperator("push", 2.0, 1.5),)


def pushed(operator=None, **options):
    """Return a run to 2 of `x` and `c` from (1, 0), where `PUSH` is frozen."""
    options = {"alg": "Tsit5", "dt": 1.0, "tf": 2.0, "frozen": FIRES} | options
    return spec_for(operator or resting(), [1.0, 0.0], PUSH, **options)


def assert_rests_until_the_firing(spec):
    """Run to 2. The step that ends at the firing contains it, and so moves `x` from its start."""
    result = run(spec)
    assert result.succeeded
    x, c = result.final_state
    np.testing.assert_allclose(c, 2.5, rtol=0, atol=EXACT)
    (start,) = (t for t, h in steps_of(result) if t < 1.5 and abs(t + h - 1.5) < LOCATED)
    np.testing.assert_allclose(x, 1.0 + 2.0 * (2.0 - start), rtol=0, atol=EXACT)
    assert_replays(spec, result)
    return result


SHORT = Control(reltol=1e-6, abstol=1e-8, dt0=0.2, dtmax=0.2)


@pytest.mark.parametrize("alg", ["Tsit5", "TRBDF2", "Rodas4"])
def test_a_first_attempt_shorter_than_the_interval_leaves_out_a_firing(alg):
    """No attempt is rejected here. The sizes are bounded by `dtmax`."""
    result = assert_rests_until_the_firing(pushed(alg=alg, control=SHORT))
    assert result.rejected == 0


def test_a_first_attempt_that_ends_at_an_output():
    """The output at 1.25 cuts the first step of the second macro step short of the firing."""
    spec = pushed(dt0=1.0, outputs=[1.25, 2.0])
    result = assert_rests_until_the_firing(spec)
    assert [1.0, 0.25] in steps_of(result).tolist()
    np.testing.assert_allclose(result.states[-2], [1.0, 1.25], rtol=1e-12)


def test_a_leaf_inside_a_subcycle():
    """Its second substep is from 1 to 2."""
    spec = pushed(dt=2.0, control=SHORT)
    node = SubcycleNode(id="root", child=replace(spec.config.schedule, id="inner"), n=2)
    assert_rests_until_the_firing(replace(spec, config=replace(spec.config, schedule=node)))


def test_a_mode_decided_again_where_data_changes():
    """The switching function reads the data that changes at 1, inside the only macro step."""
    level = DataBuffer.of_values("level", [0.0, 1.0], [np.array([1.0]), np.array([1.0])])
    spec = pushed(resting(level=level), dt=None, control=SHORT, forcing=[level])
    assert_rests_until_the_firing(spec)


def test_a_frozen_tendency_bound_to_the_size_of_the_step():
    """`x` falls in the first step, whose size is 0.25, and would rise in one of size 1.

    From the side above, the first step would be a crossing located within rounding of 0.
    """
    sized = Formula("push", [0], lambda u, p, t: p[:1] - 0.5)
    spec = spec_for(
        resting(),
        [1.0, 0.0],
        sized,
        dt=1.0,
        tf=1.0,
        dt0=0.25,
        frozen=(FrozenOperator("push"),),
        bind_dt={"p0": "leaf"},
    )
    result = run(spec)
    assert result.succeeded
    assert steps_of(result)[0].tolist() == [0.0, 0.25]
    assert_replays(spec, result)


@pytest.mark.parametrize(
    ("frozen", "decides_again"),
    [((), False), ((FrozenOperator("push"),), False), (FIRES, True)],
    ids=["nothing frozen", "every step", "with a period"],
)
def test_only_a_sum_that_depends_on_the_size_decides_again(frozen, decides_again, monkeypatch):
    """A decision evaluates the operator on the two sides of the surface, beside the evaluations
    that the steps count. The attempts before the first step are rejected."""
    calls = []
    operator = resting(count=lambda: calls.append(1))
    steep = operator.f
    operator.f = lambda xp, u, t, side: steep(xp, u, t, side) + xp.stack([0.0 * t, xp.sin(99 * t)])
    spec = pushed(operator, dt=0.4, tf=0.4, dt0=0.4, frozen=frozen)
    result = run(spec)
    jax.effects_barrier()
    assert result.succeeded
    assert steps_of(result)[0, 1] < 0.1
    decisions = (len(calls) - result.rhs_calls) / 2
    if decides_again:
        assert 2 < decisions <= 1 + result.rejected
    else:
        assert decisions == 1


def test_first_attempt_locates_another_surface(monkeypatch):
    """The full step starts above x=1. Short steps rest on the strict surface."""
    from earthsci_integrator.program.switching import Watcher

    trials = []
    ending = Watcher.ending

    def observed(self, watch, sizes, t, *args):
        def record(start, searching, bounded, side, known):
            attempts.append(1)
            if start == 0:
                trials.append((bool(searching), bool(bounded), int(side), bool(known)))

        jax.debug.callback(
            record, t, sizes.searching, sizes.bounded, watch.mode.side[0], watch.bracket.known
        )
        return ending(self, watch, sizes, t, *args)

    monkeypatch.setattr(Watcher, "ending", observed)
    operator = Switching(
        lambda xp, u, t, side: xp.stack([0.0 * t, 1.0 + 0.0 * t]),
        lambda xp, u, t: u - xp.array([1.0, 0.25]),
        2,
        2,
        strict=[0],
    )
    attempts = []
    calls = []

    def push(u, p, t):
        jax.debug.callback(lambda: calls.append(1))
        return jnp.maximum(p[:1] - 0.75, 0.0)

    spec = spec_for(
        operator,
        [1.0, 0.0],
        Formula("push", [0], push),
        dt=1.0,
        tf=1.0,
        dt0=1.0,
        frozen=(FrozenOperator("push"),),
        bind_dt={"p0": "leaf"},
    )
    result = run(spec)
    jax.effects_barrier()
    assert result.succeeded
    assert abs(steps_of(result)[0, 1] - 0.25) < LOCATED
    assert any(searching for searching, *_ in trials)
    assert all(side == 1 for searching, _, side, _ in trials if searching)
    assert (False, True, -1, True) in trials
    assert len(calls) == len(attempts)
