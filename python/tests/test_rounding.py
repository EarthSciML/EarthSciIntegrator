"""`RunOptions.rounding`: what it gives, and that every result says which one it had."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algebraic_problem import algebraic_problem, coupled
from earthsci_integrator import ConfigError, Spans, gradient, replay, run
from earthsci_integrator.conformance import runner
from earthsci_integrator.conformance.cases import Suite, load_cases
from earthsci_integrator.conformance.checks import check_case, rounding_of
from earthsci_integrator.operators.interface import KeptObserveds, no_document_fault
from earthsci_integrator.program.segment import compiler_options
from exact_operators import cell_problem
from hand_built import leaf
from plain_adjoint import differentiating
from plain_run import spec_of
from recorded_runs import RUNS, assert_same_checkpoints, recorded_spec
from run_files import needs_writer, resumed_from_each_file
from test_adjoint_explicit import one_leaf
from test_restart import ROOT, SCHEDULES

ROUNDINGS = ("fast", "reproducible")
NAMES = (
    "a solve",
    "unknowns, chosen",
    "gmres",
    "explicit, chosen",
    "split_explicit, linearized",
    "alone, clips",
)


def test_a_rounding_that_does_not_exist_is_refused():
    with pytest.raises(ConfigError, match="'fast' or 'reproducible'"):
        recorded_spec("explicit, fixed", rounding="exact")


def _unknowns():
    problem = algebraic_problem(2, products=True)
    return differentiating(spec_of(problem, coupled("TRBDF2"), (0.0, 1.0), 0.25), "y", "final")


@pytest.fixture
def asked(monkeypatch):
    """What the compiler is told for each program that the test has compiled."""
    asked = []
    original = jax.stages.Lowered.compile

    def compiled(self, compiler_options=None):
        asked.append(compiler_options or {})
        return original(self, compiler_options)

    monkeypatch.setattr(jax.stages.Lowered, "compile", compiled)
    return asked


@pytest.mark.parametrize("rounding", ROUNDINGS)
@pytest.mark.parametrize(
    "made", [lambda: one_leaf("BS3", "final"), _unknowns], ids=["a leaf", "unknowns"]
)
def test_every_program_of_a_run_is_compiled_with_it(asked, made, rounding):
    spec = made()
    spec = replace(spec, options=replace(spec.options, history=True, rounding=rounding))
    result = run(spec)
    replay(spec, result.tape)
    Spans(spec).run(result.checkpoints[0], 1)
    before = len(asked)
    assert before >= 3
    gradient(spec)
    assert len(asked) >= before + 2  # the run and the sweep
    wanted = compiler_options(jax.default_backend(), rounding)
    assert all(options == wanted for options in asked)
    assert (result.rounding, result.device) == (rounding, jax.default_backend())


@pytest.mark.parametrize("rounding", ROUNDINGS)
def test_the_kept_observeds_are_compiled_with_it(asked, rounding):
    spec = one_leaf("BS3", "final")
    kept = KeptObserveds({"k": 2}, lambda p: (((p[0] * jnp.arange(2.0)),), no_document_fault()))
    options = replace(spec.options, rounding=rounding)
    run(replace(spec, problem=replace(spec.problem, kept=kept), options=options))
    # Their program and that of the macro steps.
    assert asked == [compiler_options(jax.default_backend(), rounding)] * 2


def test_what_the_compiler_is_told():
    assert compiler_options("cpu", "fast") == {}
    disabled = {"xla_disable_hlo_passes": "small-while-loop-hoisting"}
    assert compiler_options("cpu", "reproducible") == disabled
    repeatable = compiler_options("gpu", "fast")
    assert repeatable == {"xla_gpu_exclude_nondeterministic_ops": True}
    assert compiler_options("gpu", "reproducible") == repeatable | disabled
    # The compiler knows every one of these names. It refuses others.
    lowered = jax.jit(lambda x: x + 1.0).lower(1.0)
    lowered.compile(repeatable | disabled)
    with pytest.raises(Exception, match="No such compile option"):
        lowered.compile({"no_such_option": True})


@pytest.mark.parametrize("rounding", ROUNDINGS)
@pytest.mark.parametrize("name", NAMES)
def test_a_run_repeats_bit_for_bit_with_either(name, rounding):
    spec = recorded_spec(name, rounding=rounding)
    first, second = run(spec), run(spec)
    np.testing.assert_array_equal(first.states, second.states)
    assert_same_checkpoints(first.checkpoints, second.checkpoints)
    assert repr(first.tape) == repr(second.tape)


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="it is so on the CPU")
@pytest.mark.parametrize("name", RUNS)
def test_a_reproducible_replay_has_the_bits_of_the_run(name):
    spec = recorded_spec(name, rounding="reproducible")
    forward = run(spec)
    np.testing.assert_array_equal(replay(spec, forward.tape).states, forward.states)


@needs_writer
@pytest.mark.parametrize(
    "name", ["a leaf that chooses its steps", "warm starts", "macro steps that limits choose"]
)
def test_a_reproducible_run_resumes_bit_for_bit(tmp_path, name):
    """`test_restart.py` has the same comparison with the default."""
    problem, node, step = SCHEDULES[name]()
    dt, step = (None, step) if not isinstance(step, float) else (step, None)
    spec = spec_of(problem, node, (0.0, 1.0), dt, step=step, history=True, rounding="reproducible")
    resumed_from_each_file(spec, tmp_path, [0.5, 1.0])


@pytest.mark.parametrize("rounding", ROUNDINGS)
def test_the_files_of_a_case_say_which(tmp_path, rounding):
    suite = Suite("m1", ROOT)
    (case,) = (c for c in load_cases(suite.cases) if c.id == "advection_reaction.subcycle.fixed")
    case = replace(case, checks=({"check": "replay"},))
    runner.run_case(case, tmp_path, rounding=rounding)
    assert rounding_of(case, tmp_path) == rounding
    (outcome,) = check_case(case, tmp_path, "")
    assert outcome.passed, outcome.message


def test_the_accepted_states_of_a_run():
    """The states after the steps of each leaf, in the order they were taken."""
    spec = spec_of(cell_problem(5), leaf("root", "advection"), (0.0, 1.0), 0.25, history=True)
    kept = run(replace(spec, options=replace(spec.options, accepted_states=True)))
    # Each macro step is one step of the leaf.
    np.testing.assert_array_equal(kept.accepted_states, [c.u for c in kept.checkpoints[1:]])
    assert run(spec).accepted_states is None
    with pytest.raises(ConfigError, match="keeps its history"):
        replace(spec.options, history=False, accepted_states=True)
