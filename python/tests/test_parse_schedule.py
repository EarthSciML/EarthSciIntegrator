"""Reading run configurations: structure, defaults, refusals and what the runtime runs.

The checks are: every run configuration under `tests/conformance/run-configs` is read or
refused as its directory says; each kind of node gives its dataclass, with the
specification's defaults and with every option given; ids and paths; the refusals by rule
of spec/run-config.md §8; the choices made for a hand-written problem; and
`require_supported`, which must agree with the functions that build a program.
Values are compared exactly: reading computes nothing but products of durations.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import ConfigError, UnsupportedError, build_run, run
from earthsci_integrator.operators.interface import AlgebraicEquations, BlockDiagonalLayout
from earthsci_integrator.parse_schedule import (
    parse_node,
    parse_run_config,
    parse_time,
    require_supported,
    schema_problem,
)
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.schedule import (
    Adjoint,
    AlternateMethod,
    CheckpointOptions,
    Control,
    Converged,
    CoupledNode,
    Domain,
    EveryNode,
    ExpressionLimit,
    ForwardBackward,
    FrozenOperator,
    Functional,
    ImexPartition,
    ImplicitAfter,
    IncrementBinding,
    LeafNode,
    LeafPartition,
    LinsolveSpec,
    MacroStep,
    MapNode,
    MaximumLimit,
    Newton,
    NonlinearMethod,
    ObservedLimit,
    Picard,
    PrecisionRoles,
    PseudoTransient,
    Relax,
    Restart,
    RevertWarmStart,
    RunConfig,
    ScaleParameter,
    SequenceNode,
    SolveNode,
    SplitExplicitNode,
    StrangNode,
    SubcycleNode,
    SubcycleTolerance,
    Underrelax,
    UnderrelaxFrozen,
    walk,
)
from earthsci_integrator.version import SPEC_VERSION
from hand_built import Formula, context_of

CONFORMANCE = Path(__file__).parents[2] / "tests" / "conformance"
VALID = sorted((CONFORMANCE / "run-configs" / "valid").glob("*.json"))
INVALID = json.loads((CONFORMANCE / "run-configs" / "invalid" / "expected-errors.json").read_text())
CASES = {
    case["id"]: case
    for case in json.loads((CONFORMANCE / "m1" / "cases.json").read_text())["cases"]
}

EULER = {"alg": "ForwardEuler", "dt": "step"}
LEAF = {"leaf": "a", **EULER}
DENSE_LU = LinsolveSpec(kind="dense_lu", automatic=True)
NEWTON = {"newton": {}}


def read(path):
    return json.loads(path.read_text())


# The conformance fixtures


@pytest.mark.parametrize("path", VALID, ids=lambda path: path.name)
def test_a_valid_run_configuration_is_read(path):
    raw = read(path)
    assert schema_problem(raw, "run-config") is None
    if raw["schedule"] == "auto":
        with pytest.raises(UnsupportedError, match="schedule 'auto'"):
            parse_run_config(raw, problem())
        return
    # The one parameter that a fixture's duration names.
    node = parse_node(raw["schedule"], parameters={"chemdt": 60.0})
    assert kinds(node) == raw_kinds(raw["schedule"])


def kinds(node):
    return [type(inner).__name__ for inner in walk(node)]


def raw_kinds(raw):
    """Return the names of the classes of a node and what is below it, in tree order."""
    names = {
        "leaf": "LeafNode",
        "coupled": "CoupledNode",
        "sequence": "SequenceNode",
        "strang": "StrangNode",
        "subcycle": "SubcycleNode",
        "every": "EveryNode",
        "map": "MapNode",
        "solve": "SolveNode",
        "split_explicit": "SplitExplicitNode",
    }
    (kind,) = raw.keys() & names.keys()
    below = raw[kind] if kind in ("sequence", "strang") else ()
    below = [raw[kind]] if kind in ("subcycle", "every") else below
    return [names[kind], *(name for child in below for name in raw_kinds(child))]


@pytest.mark.parametrize("name", INVALID)
def test_an_invalid_run_configuration_is_refused_where_its_defect_is(name):
    raw = read(CONFORMANCE / "run-configs" / "invalid" / name)
    defect = schema_problem(raw, "run-config")
    assert defect is not None
    if raw.get("esm_integrator", SPEC_VERSION) != SPEC_VERSION:
        with pytest.raises(ConfigError, match="version_unsupported"):
            parse_run_config(raw, problem())
    else:
        with pytest.raises(ConfigError) as error:
            parse_run_config(raw, problem())
        assert str(error.value) == f"run_config_invalid: {defect}"
    # The manifest names the locations as JSON paths, the message as a JSON pointer.
    expected = INVALID[name]
    pointers = [
        "".join(f"/{part}" for part in path.removeprefix("$").replace("[", ".").split(".")[1:])
        for path in (at.replace("]", "") for at in expected["at"])
    ]
    keywords = {expected["keyword"]}
    if "additionalProperties" in keywords:
        keywords.add("unevaluatedProperties")
    assert any(
        defect.startswith(f"at {pointer!r}: {keyword}: ")
        for pointer in pointers
        for keyword in keywords
    ), defect


def test_another_version_is_refused_before_its_structure_is_checked():
    with pytest.raises(ConfigError, match=r"version_unsupported.*0\.2\.0"):
        parse_run_config({"esm_integrator": "0.2.0", "a key of that version": 1}, problem())


# Each kind of node: its defaults, then every option


def test_a_leaf():
    assert parse_node({"leaf": "a", "alg": "Tsit5"}) == LeafNode(
        id="root", operators=("a",), alg="Tsit5"
    )
    node = parse_node(
        {
            "id": "chem",
            "leaf": ["b", "a"],
            "alg": "Rosenbrock23",
            "implicit_solve": "converged",
            "control": {
                "reltol": 1e-4,
                "abstol": {"O3": 1e-9},
                "dt0": "1 min",
                "dtmin": 1e-3,
                "dtmax": "tau",
                "controller": "PID",
                "dt_scope": "shard",
                "maxiters": 50,
                "error_outputs": True,
                "uncontrolled": ["d"],
            },
            "jacobian": "fd",
            "linsolve": {"block_lu": {"pivot": False}},
            "domain": {"nonnegative": ["O3"], "on_violation": "clip", "check_stages": True},
            "frozen": ["c", {"every": "e", "period": "10 min", "phase": 5, "hold": "tendency"}],
            "freeze": ["x.y"],
            "bind_dt": {"tau": "node"},
            "partition": {"shard_size": 32, "lanes": 8, "reshard": {"every": 3}},
        },
        parameters={"tau": 30.0},
    )
    assert node == LeafNode(
        id="chem",
        operators=("b", "a"),
        alg="Rosenbrock23",
        control=Control(
            reltol=1e-4,
            abstol={"O3": 1e-9},
            dt0=60.0,
            dtmin=1e-3,
            dtmax=30.0,
            controller="PID",
            dt_scope="shard",
            maxiters=50,
            error_outputs=True,
            uncontrolled=("d",),
        ),
        jacobian="fd",
        linsolve=LinsolveSpec(kind="block_lu", pivot=False, refine=0),
        domain=Domain(nonnegative=("O3",), on_violation="clip", check_stages=True),
        frozen=(FrozenOperator("c"), FrozenOperator("e", 600.0, 5.0)),
        freeze=("x.y",),
        bind_dt={"tau": "node"},
        partition=LeafPartition(shard_size=32, lanes=8, reshard_every=3),
    )


def test_the_defaults_of_a_leaf_are_those_of_the_specification():
    node = parse_node({"leaf": "a", "alg": "Rodas4"})
    assert (node.control.reltol, node.control.abstol) == (1e-3, 1e-6)
    assert (node.control.controller, node.control.dt_scope) == ("PI", "global")
    assert (node.control.dt0, node.control.dtmin, node.control.dtmax) == (None, 0.0, None)
    assert node.control.maxiters is None
    assert (node.jacobian, node.linsolve) == ("symbolic", DENSE_LU)
    assert (node.domain.nonnegative, node.domain.on_violation) == ((), "reject")
    assert not node.domain.check_stages
    assert node.implicit_solve == "converged"
    # "auto" and an option left out are the same.
    auto = {"controller": "auto", "dt_scope": "auto"}
    assert node == parse_node(
        {"leaf": "a", "alg": "Rodas4", "jacobian": "auto", "linsolve": "auto", "control": auto}
    )


@pytest.mark.parametrize(
    ("dt", "expected"),
    [(None, None), (2, 2.0), ("5 min", 300.0), ("step", "step"), ("accumulated", "accumulated")],
)
def test_the_step_of_a_leaf(dt, expected):
    raw = {"leaf": "a", "alg": "Tsit5"} | ({} if dt is None else {"dt": dt})
    node = parse_node(raw)
    assert node.dt == expected
    assert node.is_adaptive == (dt is None)


def test_a_fixed_step_has_no_controller():
    control = {"dt0": 1, "dtmin": 1, "dtmax": 1, "controller": "I", "maxiters": 7, "reltol": 0.1}
    node = parse_node({**LEAF, "control": control})
    assert node.control == Control(maxiters=7, reltol=0.1)


def test_options_a_method_does_not_have_are_left_out():
    imex = {"implicit": "a"}
    explicit = parse_node({**LEAF, "linsolve": "dense_lu", "imex": imex, "theta": 0.5})
    assert (explicit.linsolve, explicit.imex, explicit.theta) == (None, None, None)
    theta = parse_node({"leaf": "a", "alg": "Theta", "theta": 0.5, "dt": 1})
    assert (theta.theta, theta.linsolve) == (0.5, DENSE_LU)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("sparse_block_lu", LinsolveSpec(kind="sparse_block_lu", refine=0)),
        ({"block_lu": {}}, LinsolveSpec(kind="block_lu", pivot=True, refine=0)),
        ("banded", LinsolveSpec(kind="banded")),
        ({"static_block_lu": {}}, LinsolveSpec(kind="static_block_lu")),
        (
            {"gmres": {"restart": 5, "rtol": 1e-8, "maxiter": 9, "precond": "asm_lu"}},
            LinsolveSpec(kind="gmres", restart=5, rtol=1e-8, maxiter=9, precond="asm_lu"),
        ),
        ("bicgstab", LinsolveSpec(kind="bicgstab")),
    ],
)
def test_linear_solvers(raw, expected):
    assert parse_node({"leaf": "a", "alg": "Rodas4", "linsolve": raw}).linsolve == expected


@pytest.mark.parametrize(
    ("imex", "expected"),
    [
        ({"implicit": "b"}, ImexPartition(("a", "c"), ("b",))),
        ({"implicit": ["c", "a"], "explicit": "b"}, ImexPartition(("b",), ("c", "a"))),
        # How a plan writes that every term is implicit.
        ({"implicit": ["a", "b", "c"], "explicit": []}, ImexPartition((), ("a", "b", "c"))),
    ],
)
def test_an_implicit_explicit_leaf(imex, expected):
    node = parse_node({"leaf": ["a", "b", "c"], "alg": "IMEXEuler", "dt": 1, "imex": imex})
    assert node.imex == expected


def test_a_coupled_node():
    default = NonlinearMethod(iteration=Newton(), linesearch="backtracking", linsolve=DENSE_LU)
    assert default.converged == Converged(residual=1e-10)
    assert default.maxiter == 100
    assert parse_node({"coupled": ["f", "g"]}) == CoupledNode(
        id="root", operators=("f", "g"), alg="Rodas4", linsolve=DENSE_LU, initialize=default
    )
    given = {"ptc": {}, "maxiter": 5}
    node = parse_node({"coupled": "f", "alg": "TRBDF2", "initialize": given})
    assert node.initialize == NonlinearMethod(
        iteration=PseudoTransient(), maxiter=5, linsolve=DENSE_LU
    )


def test_sequence_and_strang():
    a = LeafNode(id="root.0", operators=("a",), alg="ForwardEuler", dt="step")
    assert parse_node({"sequence": []}) == SequenceNode(id="root", children=())
    raw = [LEAF, {**LEAF, "leaf": "b"}]
    children = (a, replace(a, id="root.1", operators=("b",)))
    assert parse_node({"sequence": raw}) == SequenceNode(id="root", children=children)
    assert parse_node({"strang": raw}) == StrangNode(id="root", children=children)


def test_a_subcycle():
    child = LeafNode(id="root.subcycle", operators=("a",), alg="ForwardEuler", dt="step")
    assert parse_node({"subcycle": LEAF, "n": 4}) == SubcycleNode(id="root", child=child, n=4)
    expression = {"op": "/", "args": [0.1, "k"]}
    node = parse_node(
        {
            "subcycle": {"sequence": [{"id": "z", "map": "m"}, LEAF]},
            "limits": ["m.cfl", {"max": "1 min"}, {"name": "l", "expr": expression}],
            "resolution": "2 s",
            "after": "z",
            "group": ["cell"],
            "group_dims": {"x": [1]},
            "tolerance": {
                "reltol": 1e-4,
                "abstol": {"x": 1e-8},
                "hold": ["on"],
                "locate": ["on"],
                "switching": ["on"],
                "reuse_jacobian": True,
                "first_step": "1 min",
                "error_outputs": True,
                "uncontrolled": ["y"],
            },
        }
    )
    assert node.limits == (
        ObservedLimit("m.cfl"),
        MaximumLimit(60.0),
        ExpressionLimit("l", expression),
    )
    assert (node.n, node.resolution, node.after) == (None, 2.0, "z")
    assert (node.group, node.group_dims) == (("cell",), {"x": (1,)})
    assert node.tolerance == SubcycleTolerance(
        reltol=1e-4,
        abstol={"x": 1e-8},
        hold=("on",),
        locate=("on",),
        switching=("on",),
        reuse_jacobian=True,
        first_step=60.0,
        error_outputs=True,
        uncontrolled=("y",),
    )
    default = parse_node({"subcycle": LEAF, "tolerance": {}}).tolerance
    assert default == SubcycleTolerance(reltol=1e-3, abstol=1e-6)


def test_the_floor_of_a_subcycle_is_its_own_or_the_macro_steps():
    def floor(step, **own):
        schedule = {"subcycle": LEAF, "limits": [{"max": 1}], **own}
        return parse(schedule, step=step).schedule.resolution

    assert floor({"dt": 9, "resolution": "3 s"}) == 3.0
    assert floor({"dt": 9, "resolution": "3 s"}, resolution=2) == 2.0
    assert floor({"dt": 9, "resolution": "3 s"}, resolution="none") is None
    assert floor({"dt": 9}) is None


def test_an_every_node():
    child = LeafNode(id="root.every", operators=("a",), alg="ForwardEuler", dt="step")
    assert parse_node({"every": LEAF, "period": "1 h"}) == EveryNode(
        id="root", child=child, period=3600.0
    )
    raw = {"every": LEAF, "period": 9, "phase": "4 s", "hold": "tendency"}
    assert parse_node(raw) == EveryNode(
        id="root", child=child, period=9.0, phase=4.0, hold="tendency"
    )
    assert parse_node({"every": LEAF, "period": 9, "phase": 0}).phase == 0.0


def test_a_map_node():
    assert parse_node({"map": "m"}) == MapNode(id="root", operator="m")
    assert parse_node({"map": "m", "bind_dt": {"p": "macro"}}).bind_dt == {"p": "macro"}


def test_a_solve_node():
    node = parse_node({"solve": "g", "unknowns": ["z", "y"], "method": NEWTON})
    assert node == SolveNode(
        id="root",
        operator="g",
        unknowns=("z", "y"),
        method=NonlinearMethod(iteration=Newton(), linsolve=DENSE_LU),
    )
    assert node.warm_start == "previous"
    assert (node.method.linesearch, node.method.anderson) == ("none", 0)
    assert (node.method.on_maxiter, node.method.step_scope) == ("fail", "global")


def method_of(raw):
    return parse_node({"solve": "g", "unknowns": ["z"], "method": raw, "warm_start": "initial"})


def test_nonlinear_methods():
    newton = {"newton": {"inexact": True, "chord": True, "shift": 0.5}, "linsolve": "gmres"}
    assert method_of(newton).warm_start == "initial"
    assert method_of(newton).method == NonlinearMethod(
        iteration=Newton(inexact=True, chord=True, shift=0.5), linsolve=LinsolveSpec(kind="gmres")
    )
    assert method_of({"ptc": {}}).method.iteration == PseudoTransient(dt0=1e-3, growth=2.0)
    assert method_of({"ptc": {"step_limit": 0.0625}}).method.iteration == PseudoTransient(
        step_limit=0.0625
    )
    ptc = {"ptc": {"dt0": 1e-6, "growth": "uncapped", "dt_min": 1e-9}, "step_scope": "block"}
    assert method_of(ptc).method == NonlinearMethod(
        iteration=PseudoTransient(dt0=1e-6, growth="uncapped", dt_min=1e-9),
        step_scope="block",
        linsolve=DENSE_LU,
    )
    norm = {"l1_by": "face", "stride": 2, "count": 3}
    picard = {
        "picard": {"freeze": ["nu"]},
        "converged": {"rel_change": "nu", "tol": 1e-4, "norm": norm},
        "linesearch": "strong_wolfe",
        "anderson": 3,
        "scale": {"z": "p"},
        "maxiter": 300,
        "recover": [
            {"underrelax": 0.8},
            {"underrelax_frozen": {"nu": 0.5}},
            {"scale_param": "eps", "by": 4},
            {"scale_param": "eps", "by": 4, "max": 3},
            "revert_warm_start",
            {"method": NEWTON},
            {"method": {"ptc": {}, "linesearch": "backtracking", "maxiter": 7}},
        ],
    }
    assert method_of(picard).method == NonlinearMethod(
        iteration=Picard(("nu",)),
        converged=Converged(rel_change="nu", tol=1e-4, l1_by="face", l1_stride=2, l1_count=3),
        linsolve=DENSE_LU,
        linesearch="strong_wolfe",
        anderson=3,
        scale={"z": "p"},
        maxiter=300,
        recover=(
            Underrelax(0.8),
            UnderrelaxFrozen({"nu": 0.5}),
            ScaleParameter("eps", 4, 1),
            ScaleParameter("eps", 4, 3),
            RevertWarmStart(),
            AlternateMethod(iteration=Newton()),
            AlternateMethod(iteration=PseudoTransient(), linesearch="backtracking", maxiter=7),
        ),
    )
    assert method_of({**NEWTON, "converged": {"rel_change": "nu", "tol": 1, "norm": "l2"}})
    parts = {"capacity": {"z": "c"}, "measure": {"z": "m"}, "snap": {"z": "n"}}
    parts |= {"stop": {"z": "s"}, "last_pass": {"x": "l"}}
    relax = {"relax": {**parts, "group": ["cell"], "group_dims": {"z": [2]}}}
    assert method_of({**relax, "on_maxiter": "accept"}).method == NonlinearMethod(
        iteration=Relax(**parts, group=("cell",), group_dims={"z": (2,)}), on_maxiter="accept"
    )


SPLIT = {"slow": "s", "fast": ["f", "g"], "alg": "WRF_RK3", "substeps": 4}


def test_a_split_explicit_node():
    assert parse_node({"split_explicit": SPLIT}) == SplitExplicitNode(
        id="root", slow=("s",), fast=("f", "g"), substeps=4
    )
    fast_alg = {
        "vertical": "implicit",
        "epssm": 0.2,
        "implicit_solve": "linearized",
        "jacobian": "stage",
    }
    names = {
        **{"scalar": "q", "scalar_last": "r", "finish_last": "t", "stage_map": "m"},
        **{"frozen_first": "k", "hold": ["h", "i"], "hold_first": ["h"], "lag": ["j"]},
        **{"carry": ["c"], "average": ["v"], "step_start": ["w"]},
    }
    bindings = {
        "bind_dt": {"p": "leaf"},
        "scalar_bind_dt": {"q": {"p": "node"}},
        "finish_bind_dt": {"t": {"p": "node"}},
        "stage_map_bind_dt": {"m": {"p": "node"}},
        "implicit_after_bind_dt": {"d": {"p": "leaf"}},
    }
    node = parse_node(
        {
            "split_explicit": {
                **SPLIT,
                **names,
                **bindings,
                "fast_alg": {"forward_backward": fast_alg},
                "frozen": ["b", {"every": "e", "period": 6}],
                "implicit_after": [{"op": "d", "after": "g", "reform": ["ph"]}],
            }
        }
    )
    assert node == SplitExplicitNode(
        id="root",
        slow=("s",),
        fast=("f", "g"),
        substeps=4,
        fast_alg=ForwardBackward(**fast_alg),
        frozen=(FrozenOperator("b"), FrozenOperator("e", 6.0, 0.0)),
        implicit_after=(ImplicitAfter("d", "g", ("ph",)),),
        **{key: (name,) if isinstance(name, str) else tuple(name) for key, name in names.items()},
        **bindings,
    )


# Ids and paths


def test_an_id_is_given_or_the_path():
    raw = {
        "sequence": [
            {"id": "transport", "strang": [LEAF, {"id": "root.0.1", **LEAF}]},
            {"every": {"subcycle": {"id": "inner", **LEAF}, "n": 2}, "period": 1},
        ]
    }
    ids = [node.id for node in walk(parse_node(raw))]
    # A path counts positions, whatever the ids above it.
    assert ids == ["root", "transport", "root.0.0", "root.0.1", "root.1", "root.1.every", "inner"]
    # Writing every id out gives the same tree.
    assert parse_node(with_ids(raw, iter(ids))) == parse_node(raw)
    assert parse_node(LEAF, "root.3.every").id == "root.3.every"


def with_ids(raw, ids):
    named = {**raw, "id": next(ids)}
    for kind in ("sequence", "strang"):
        if kind in raw:
            named[kind] = [with_ids(child, ids) for child in raw[kind]]
    for kind in ("subcycle", "every"):
        if kind in raw:
            named[kind] = with_ids(raw[kind], ids)
    return named


# Refusals


SOLVE = {"id": "z", "solve": "g", "unknowns": ["x"], "method": NEWTON}
USES = {"uses_increment": [{"from": "one", "states": {"p": "x"}}]}
ONE = {"id": "one", **LEAF}


@pytest.mark.parametrize(
    ("code", "raw"),
    [
        ("'root': run_config_invalid: at '/alg'", {"leaf": "a", "alg": "RK5"}),
        ("'root': run_config_invalid.*misspelled", {**LEAF, "misspelled": 1}),
        ("'root', dt: name_unresolved", {"leaf": "a", "alg": "RK4", "dt": "q"}),
        (
            "'root.0', control/dt0: run_config_invalid",
            {"sequence": [{"leaf": "a", "alg": "Tsit5", "control": {"dt0": "negative"}}]},
        ),
        ("duplicate_node_id", {"sequence": [ONE, ONE]}),
        ("node_id_reserved", {"sequence": [{"id": "root.1", **LEAF}]}),
        ("node_id_reserved", {"sequence": [{"id": "root", **LEAF}]}),
        ("adaptive_without_error_estimate", {"leaf": "a", "alg": "SSPRK33"}),
        (
            "adaptive_without_error_estimate",
            {"leaf": "a", "alg": "BackwardEuler", "implicit_solve": "linearized"},
        ),
        ("bind_dt_leaf_without_dt0", {"leaf": "a", "alg": "Tsit5", "bind_dt": {"p": "leaf"}}),
        ("dt_scope_bind_dt", {**LEAF, "control": {"dt_scope": "cell"}, "bind_dt": {"p": "leaf"}}),
        ("reshard_without_shard_scope", {**LEAF, "partition": {"reshard": {"every": 2}}}),
        ("imex_partition_invalid", {"leaf": "a", "alg": "IMEXEuler", "dt": 1}),
        (
            "hold_tendency_child_not_leaf",
            {"every": {"map": "m"}, "period": 1, "hold": "tendency"},
        ),
        ("increment_source_invalid", {**LEAF, **USES}),
        ("increment_source_invalid", {"strang": [ONE, {**LEAF, **USES}]}),
        ("increment_source_invalid", {"sequence": [{**LEAF, **USES}, ONE]}),
        (
            "increment_binding_invalid",
            {"sequence": [ONE, {**LEAF, **USES, "bind_dt": {"p": "node"}}]},
        ),
        ("step_after_invalid", {"subcycle": LEAF, "limits": ["c"], "after": "z"}),
        (
            "step_after_invalid",
            {"subcycle": {"sequence": [LEAF, SOLVE]}, "limits": ["c"], "after": "z"},
        ),
        ("split_explicit_invalid.*even", {"split_explicit": {**SPLIT, "substeps": 3}}),
        ("split_explicit_invalid.*slow", {"split_explicit": {**SPLIT, "slow": "f"}}),
        ("split_explicit_invalid.*hold", {"split_explicit": {**SPLIT, "hold_first": ["h"]}}),
        (
            "split_explicit_invalid.*vertical",
            {
                "split_explicit": {
                    **SPLIT,
                    "fast_alg": {
                        "forward_backward": {
                            "vertical": "explicit",
                            "implicit_solve": "linearized",
                        }
                    },
                }
            },
        ),
        (
            "split_explicit_invalid.*stage",
            {"split_explicit": {**SPLIT, "fast_alg": {"forward_backward": {"jacobian": "stage"}}}},
        ),
    ],
)
def test_a_node_that_breaks_a_rule(code, raw):
    with pytest.raises(ConfigError, match=code):
        parse_node(raw, parameters={"negative": -1.0})


def test_a_method_left_to_the_planner_is_not_supported():
    for raw in ({"leaf": "a"}, {"leaf": "a", "alg": "auto"}):
        with pytest.raises(UnsupportedError, match=r"alg 'auto'.*'root\.0'"):
            parse_node({"sequence": [raw]})


# Whole run configurations, for a hand-written problem


def problem():
    """A scalar `x`, an array `c`, operators named `a`, `b` and `blocks`, and an algebraic `g`."""
    blocks = Formula("blocks", [1, 2, 3, 4], lambda u, p, t: -u[1:])
    blocks.layout = BlockDiagonalLayout(blocks.writes, 2, 2)
    operators = [
        Formula("a", [0], lambda u, p, t: -u[:1]),
        Formula("b", [0], lambda u, p, t: u[:1]),
        blocks,
    ]
    return Problem(
        name="example",
        layout=StateLayout.of({"x": (), "c": (2, 2)}),
        u0=np.ones(5),
        param_names=("p", "tau"),
        p=np.array([1.0, 30.0]),
        tspan=(0.0, 10.0),
        operators={operator.name: operator for operator in operators},
        maps={"m": None},
        algebraic={"g": AlgebraicEquations()},
    )


def config_of(schedule, **settings):
    base = {"esm_integrator": "0.1.0", "model": "toy:example", "step": {"dt": 1}}
    return {**base, "schedule": schedule, **settings}


def parse(schedule, **settings):
    return parse_run_config(config_of(schedule, **settings), problem())


def test_adjoint_output_requires_forcing_and_is_unsupported():
    adjoint = {
        "functional": {"mean": "c", "over": "time"},
        "wrt": ["u0"],
        "output": {"path": "gradients"},
    }
    with pytest.raises(ConfigError, match=r"run_config_invalid.*forcing:"):
        build_run(problem(), config_of(ONE, adjoint=adjoint))

    adjoint["wrt"].append("forcing:*")
    with pytest.raises(
        UnsupportedError, match="adjoint output without the stores that a plan names"
    ):
        build_run(problem(), config_of(ONE, adjoint=adjoint))


def test_the_settings_of_a_run_configuration():
    config = parse(
        {"sequence": [ONE, {"map": "m"}]},
        step={"limits": [{"max": "tau"}], "hit": ["output", "forcing_refresh"], "resolution": 2}
        | {"hit_multiples": "1 min"},
        adjoint={
            "functional": {"mean": "c", "over": "time", "where": {"i": [1, 2], "j": 1}}
            | {"integrate_in": "one"},
            "wrt": ["u0", "params:numeric"],
            "checkpoint": {"every": "macro_step", "store": ["memory", "disk"]}
            | {"schedule": "revolve", "snapshots": 4},
        },
    )
    assert config.model == "toy:example"
    assert config.step == MacroStep(
        limits=(MaximumLimit(30.0),),
        hit=("forcing_refresh", "output"),
        resolution=2.0,
        hit_multiples=60.0,
    )
    assert config.adjoint == Adjoint(
        functional=Functional(
            reduction="mean",
            variable="c",
            over="time",
            where={"i": (1, 2), "j": 1},
            integrate_in="one",
        ),
        wrt=("u0", "params:numeric"),
        checkpoint=CheckpointOptions(
            every=1, store=("memory", "disk"), schedule="revolve", snapshots=4
        ),
    )
    assert parse(LEAF) == RunConfig(
        model="toy:example", schedule=parse_node(LEAF), step=MacroStep(dt=1.0)
    )
    # The macro steps are then the leaf's own.
    assert parse({"leaf": "a", "alg": "Tsit5"}, step={}).step == MacroStep()


def test_both_backends_mean_the_same():
    configs = [parse(LEAF, backend=backend) for backend in ("host", "xla_step")]
    assert [config.backend for config in configs] == ["host", "xla_step"]
    assert replace(configs[1], backend="host") == configs[0] == parse(LEAF)
    for config in configs:
        require_supported(config)


def test_the_linear_solver_follows_the_storage():
    blocks = LinsolveSpec(kind="block_lu", pivot=True, refine=0, automatic=True)
    for operators, expected in (
        ("blocks", blocks),
        ("a", DENSE_LU),
        (["blocks", "a"], DENSE_LU),
    ):
        node = parse({"leaf": operators, "alg": "Rodas4"}).schedule
        assert node.linsolve == expected
        assert node.control.dt_scope == "global"


def test_auto_lu_for_different_cell_counts():
    model = problem()
    other = model.operators["a"]
    other.layout = BlockDiagonalLayout(other.writes, 1, 1)
    raw = {"leaf": ["blocks", "a"], "alg": "Rodas4"}
    node = parse_run_config(config_of(raw), model).schedule
    assert node.linsolve == DENSE_LU
    build_node(node, context_of(model, node))

    explicit = parse_run_config(config_of({**raw, "linsolve": "block_lu"}), model).schedule
    with pytest.raises(ConfigError, match="block_lu"):
        build_node(explicit, context_of(model, explicit))


def test_shards_come_from_the_leaf_its_id_or_its_operators():
    shards = {"shards": {"one": 2, "a": 3, "b": "auto"}}

    def partition(schedule):
        return parse(schedule, partition=shards).schedule.partition

    assert partition(ONE) == LeafPartition(shards=2)
    assert partition(LEAF) == LeafPartition(shards=3)
    assert partition({**LEAF, "leaf": "b"}) == LeafPartition()
    assert partition({**ONE, "partition": {"shard_size": 9}}) == LeafPartition(shard_size=9)
    assert partition({**ONE, "partition": {"lanes": 9}}) == LeafPartition(shards=2, lanes=9)
    with pytest.raises(ConfigError, match="partition_conflict"):
        partition({**LEAF, "leaf": ["a", "b"]})


def test_precision_is_resolved_role_by_role():
    schedule = {"sequence": [ONE, {**LEAF, "leaf": "b"}, {"map": "m"}]}
    given = {"default": {"state": "f32"}, "a": {"factors": "bf16"}, "one": {"rhs": "f64"}}
    assert parse(schedule, precision=given).precision == {
        "one": PrecisionRoles(state="f32", rhs="f64", jacobian="f64", factors="bf16"),
        "root.1": PrecisionRoles(state="f32", rhs="f32", jacobian="f32", factors="f32"),
    }
    for code, bad in (
        ("name_unresolved", {"nothing": {"state": "f64"}}),
        ("precision_rhs_below_state", {"default": {"rhs": "f32"}}),
    ):
        with pytest.raises(ConfigError, match=code):
            parse(schedule, precision=bad)
    with pytest.raises(ConfigError, match="precision_conflict"):
        parse(
            {**LEAF, "leaf": ["a", "b"]}, precision={"a": {"state": "f32"}, "b": {"state": "f64"}}
        )


@pytest.mark.parametrize(
    ("code", "schedule", "settings"),
    [
        ("operator_undefined.*'other'", {**LEAF, "leaf": "other"}, {}),
        ("operator_undefined.*'other'", {**LEAF, "frozen": ["other"]}, {}),
        ("operator_undefined.*'a'", {"map": "a"}, {}),
        ("name_unresolved.*parameter 'q'", {**LEAF, "bind_dt": {"q": "node"}}, {}),
        ("name_unresolved.*state 'q'", {**LEAF, "control": {"abstol": {"q": 1}}}, {}),
        ("name_unresolved.*state 'q'", {**LEAF, "domain": {"nonnegative": ["q"]}}, {}),
        (
            "imex_partition_invalid",
            {"leaf": ["a", "b"], "alg": "IMEXEuler", "dt": 1}
            | {"imex": {"implicit": "a", "explicit": "a"}},
            {},
        ),
        ("step_control_missing", LEAF, {"step": {}}),
        ("step_after_invalid", LEAF, {"step": {"limits": ["c"], "after": "z"}}),
        ("/step/dt.*name_unresolved", LEAF, {"step": {"dt": "q"}}),
    ],
)
def test_a_run_configuration_that_breaks_a_rule(code, schedule, settings):
    with pytest.raises(ConfigError, match=code):
        parse(schedule, **settings)


def test_the_macro_step_can_follow_a_leading_solve():
    step = {"limits": [{"max": 1}], "after": "z"}
    assert parse({"sequence": [SOLVE, LEAF]}, step=step).step.after == "z"


@pytest.mark.parametrize(
    ("construct", "schedule", "settings"),
    [
        ("schedule 'auto'", "auto", {}),
        ("alg 'auto'", {"leaf": "a"}, {}),
        (
            "operators",
            LEAF,
            {"operators": {"a": {"select": {"components": "a"}, "bind_dt": {"tau": "macro"}}}},
        ),
        ("output", LEAF, {"output": {"saveat": 1}}),
        ("restart", LEAF, {"restart": {"path": "r"}}),
        (
            "locality",
            {"leaf": "a", "alg": "IMEXEuler", "dt": 1, "imex": {"implicit": "column"}},
            {},
        ),
        (
            "locality",
            {"leaf": ["a", "b"], "alg": "IMEXEuler", "dt": 1}
            | {"imex": {"implicit": "column", "explicit": "stencil"}},
            {},
        ),
    ],
)
def test_what_needs_the_planner_is_named(construct, schedule, settings):
    with pytest.raises(UnsupportedError, match=construct):
        parse(schedule, **settings)


def test_the_run_interval_of_a_run_configuration():
    assert parse_time({"start": 1, "end": 2.5}) == (1.0, 2.5)
    assert parse_time({"start": 0.1, "duration": "1.1 h"}) == (0.1, 0.1 + 3960.0000000000005)
    # 1561939200 is the POSIX time of 2019-07-01T00:00:00Z.
    start = {"start": "2019-07-01T00:00:00Z"}
    assert parse_time({**start, "duration": "48 h"}) == (1561939200.0, 1561939200.0 + 172800.0)
    assert parse_time({**start, "end": "2019-07-01T00:00:01.25Z"})[1] == 1561939201.25
    for code, raw in (
        ("time_interval_empty", {"start": 1, "end": 1}),
        ("time_invalid_date", {"start": "2019-02-29T00:00:00Z", "end": "2019-03-01T00:00:00Z"}),
    ):
        with pytest.raises(ConfigError, match=code):
            parse_time(raw)


def test_a_run_is_built_from_a_run_configuration():
    raw = config_of(LEAF)
    spec = build_run(problem(), raw)
    assert spec.tspan == (0.0, 10.0)
    np.testing.assert_array_equal(spec.output_times, [10.0])
    timed = {**raw, "time": {"start": 1, "end": 4}}
    assert build_run(problem(), timed).tspan == (1.0, 4.0)
    spec = build_run(problem(), timed, (2, 8), saveat=[8, 3, 2, 9, 3])
    assert spec.tspan == (2.0, 8.0)
    np.testing.assert_array_equal(spec.output_times, [3.0, 8.0])


def test_a_run_configuration_runs():
    step = {"dt": 1, "hit": ["events", "output"]}
    result = run(build_run(problem(), config_of({**LEAF, "dt": 0.5}, step=step), saveat=[4, 10]))
    # Each step of x' = -x halves x, which is exact in binary64.
    np.testing.assert_array_equal(result.times, [0.0, 4.0, 10.0])
    np.testing.assert_array_equal(result.states[:, 0], [1.0, 0.5**8, 0.5**20])


# What the runtime runs

ROSENBROCK = {"leaf": "a", "alg": "Rodas4", "dt": 1}

NOT_IMPLEMENTED = [
    (
        "frozen of a coupled node",
        CoupledNode(id="n", operators=("a",), alg="Rodas4", frozen=(FrozenOperator("b"),)),
    ),
    (
        "a subcycle with tolerance.locate",
        parse_node({"subcycle": LEAF, "tolerance": {"hold": ["m.q"], "locate": ["m.q"]}}),
    ),
    (
        "a subcycle with tolerance.reuse_jacobian 'trial'",
        parse_node({"subcycle": LEAF, "tolerance": {"reuse_jacobian": "trial"}}),
    ),
    ("a subcycle with group", replace(parse_node({"subcycle": LEAF, "n": 2}), group=("i",))),
    (
        "an every node with hold 'tendency'",
        EveryNode(id="n", child=parse_node(LEAF), period=1.0, hold="tendency"),
    ),
    *(
        (f"linsolve {kind!r} of a solve node", method_of({"newton": {}, "linsolve": kind}))
        for kind in ("bicgstab", "block_tridiagonal", "matrix_free", "banded", "static_block_lu")
    ),
    *(
        (
            f"linsolve 'gmres' with precond {name!r} of a solve node",
            method_of({"newton": {}, "linsolve": {"gmres": {"precond": name}}}),
        )
        for name in ("asm_lu", "column_bjacobi")
    ),
    (
        "linsolve 'gmres' with a fallback of a solve node",
        method_of({"newton": {}, "linsolve": {"gmres": {"fallback": "none"}}}),
    ),
    (
        "linsolve 'block_lu' with iterative refinement of a solve node",
        method_of({"newton": {}, "linsolve": {"block_lu": {"refine": 1}}}),
    ),
    (
        "newton.shift with newton.inexact",
        method_of({**NEWTON, "newton": {"inexact": True, "shift": 0.5}}),
    ),
    ("newton.chord 'subcycle'", method_of({**NEWTON, "newton": {"chord": "subcycle"}})),
    ("ptc.step_limit", method_of({"ptc": {"step_limit": 0.0625}})),
    (
        "ptc.step_limit",
        method_of({**NEWTON, "recover": [{"method": {"ptc": {"step_limit": 1.0}}}]}),
    ),
    ("linesearch 'strong_wolfe'", method_of({**NEWTON, "linesearch": "strong_wolfe"})),
    ("anderson acceleration", method_of({**NEWTON, "anderson": 3})),
    ("jacobian 'fd'", parse_node({**ROSENBROCK, "jacobian": "fd"})),
    ("jacobian 'ad'", parse_node({**ROSENBROCK, "jacobian": "ad"})),
    *(
        (f"linsolve {kind!r}", parse_node({**ROSENBROCK, "linsolve": kind}))
        for kind in ("bicgstab", "block_tridiagonal", "matrix_free")
    ),
    *(
        (
            f"linsolve 'gmres' with {option} {name!r}",
            parse_node({**ROSENBROCK, "linsolve": {"gmres": {option: name}}}),
        )
        for option in ("precond", "fallback")
        for name in ("asm_lu", "column_bjacobi")
    ),
    (
        "linsolve 'sparse_block_lu' with iterative refinement",
        parse_node({**ROSENBROCK, "linsolve": {"sparse_block_lu": {"refine": 2}}}),
    ),
    (
        "dt_scope 'cell' of a leaf that chooses its own steps",
        parse_node({"leaf": "a", "alg": "Tsit5", "control": {"dt_scope": "cell"}}),
    ),
    *(
        (
            "an abstol that names a model value",
            parse_node(raw),
        )
        for abstol in ("m.scale", {"x": "m.scale"})
        for raw in (
            {"leaf": "a", "alg": "Tsit5", "control": {"abstol": abstol}},
            {"coupled": "a", "control": {"abstol": abstol}},
            {"subcycle": LEAF, "tolerance": {"abstol": abstol}},
        )
    ),
    (
        "domain.check_stages of a method that is not a Rosenbrock method",
        parse_node({**LEAF, "domain": {"nonnegative": "all", "check_stages": True}}),
    ),
]


@pytest.mark.parametrize(("construct", "node"), NOT_IMPLEMENTED, ids=lambda value: str(value)[:35])
def test_the_table_agrees_with_the_functions_that_build_a_node(construct, node):
    context = context_of(problem(), node)
    for refuse in (
        lambda: require_supported(context.config),
        lambda: build_node(node, context),
    ):
        with pytest.raises(UnsupportedError) as error:
            refuse()
        assert (error.value.construct, error.value.node) == (construct, node.id)


@pytest.mark.parametrize(
    ("kind", "factors", "construct"),
    [
        ("gmres", "f64", "linsolve 'gmres' of a coupled node"),
        ("block_lu", "f32", "factors in f32 of a coupled node"),
    ],
)
def test_solvers_of_leaves_that_a_coupled_node_does_not_have(kind, factors, construct):
    linsolve = LinsolveSpec(kind=kind)
    node = CoupledNode(id="n", operators=("a",), alg="Rosenbrock23", dt=1.0, linsolve=linsolve)
    context = context_of(problem(), node, precision={"n": PrecisionRoles(factors=factors)})
    for refuse in (
        lambda: require_supported(context.config),
        lambda: build_node(node, context),
    ):
        with pytest.raises(UnsupportedError) as error:
            refuse()
        assert (error.value.construct, error.value.node) == (construct, "n")


def test_a_low_precision_is_not_supported():
    for precision in (
        {"default": PrecisionRoles(factors="f32")},
        {"default": PrecisionRoles(state="f32")},
        {"root": PrecisionRoles(rhs="f32")},
    ):
        context = context_of(problem(), parse_node(LEAF), precision=precision)
        for refuse in (
            lambda context=context: require_supported(context.config),
            lambda context=context: build_node(context.config.schedule, context),
        ):
            with pytest.raises(UnsupportedError, match="a precision other than f64"):
                refuse()


@pytest.mark.parametrize(
    ("kind", "factors", "construct"),
    [
        ("block_lu", "f16", "factors in f16"),
        ("block_lu", "bf16", "factors in bf16"),
        *((kind, "f32", f"factors in f32 of linsolve {kind!r}") for kind in ("dense_lu", "gmres")),
    ],
)
def test_only_the_factors_of_block_lu_have_a_low_precision(kind, factors, construct):
    node = parse_node({"leaf": "a", "alg": "Rosenbrock23", "dt": 1, "linsolve": kind})
    context = context_of(problem(), node, precision={node.id: PrecisionRoles(factors=factors)})
    for refuse in (
        lambda: require_supported(context.config),
        lambda: build_node(node, context),
    ):
        with pytest.raises(UnsupportedError) as error:
            refuse()
        assert error.value.construct == construct


def test_an_explicit_method_has_no_factors_in_f32():
    node = parse_node(LEAF)
    context = context_of(problem(), node, precision={node.id: PrecisionRoles(factors="f32")})
    with pytest.raises(UnsupportedError, match="factors in f32 of a method without a matrix"):
        require_supported(context.config)


def test_factors_of_block_lu_in_f32_are_supported():
    node = parse_node({"leaf": "a", "alg": "Rosenbrock23", "dt": 1, "linsolve": "block_lu"})
    precision = {node.id: PrecisionRoles(factors="f32")}
    require_supported(context_of(problem(), node, precision=precision).config)


@pytest.mark.parametrize("role", ["jacobian", "factors"])
@pytest.mark.parametrize("source", ["default", "a", "chemistry"])
def test_a_classical_rosenbrock_method_needs_an_exact_matrix(role, source):
    def parsed(alg):
        return parse(
            {**ROSENBROCK, "alg": alg, "linsolve": "block_lu", "id": "chemistry"},
            precision={source: {role: "f32"}},
        )

    for alg in ("Rodas4", "Rodas5P", "ROS3P"):
        with pytest.raises(ConfigError, match=r"chemistry.*f64") as error:
            parsed(alg)
        assert str(error.value).startswith(
            f"/precision/{source}: precision_low_with_classical_rosenbrock"
        )
    for alg in ("Rosenbrock23", "TRBDF2"):
        assert getattr(parsed(alg).precision["chemistry"], role) == "f32"


@pytest.mark.parametrize("key", ["default", "a", "chemistry"])
def test_a_precision_that_is_refused_is_named_by_the_entry_that_set_it(key):
    # The pointers are those of the planner (spec/planner-errors.json).
    node = {**ROSENBROCK, "alg": "Rodas4", "linsolve": "block_lu", "id": "chemistry"}
    others = {name: {"state": "f64", "tables": "f64"} for name in ("default", "a", "chemistry")}
    for role, code in (
        ("rhs", "precision_rhs_below_state"),
        ("jacobian", "precision_low_with_classical_rosenbrock"),
        ("factors", "precision_low_with_classical_rosenbrock"),
    ):
        given = {**others, key: {**others[key], role: "f32"}}
        with pytest.raises(ConfigError, match=f"^/precision/{key}: {code}: "):
            parse(node, precision=given)


def test_what_the_builders_accept_is_supported():
    uses = {"uses_increment": [{"from": "one", "states": {"p": "x"}}], "bind_dt": {"tau": "leaf"}}
    children = [ONE, {**LEAF, **uses, "control": {"maxiters": 3}}]
    children += [{**LEAF, "dt": 0.5, "control": {"dt_scope": scope}} for scope in ("cell", "shard")]
    config = parse({"sequence": [*children, {"strang": [LEAF, LEAF]}]})
    assert config.schedule.children[1].uses_increment == (IncrementBinding("one", {"p": "x"}),)
    require_supported(config, problem().layout)
    build_node(config.schedule, context_of(problem(), config.schedule))


def test_the_increment_of_an_array_is_not_supported():
    uses = {"uses_increment": [{"from": "one", "states": {"p": "c"}}]}
    raw = config_of({"sequence": [ONE, {"id": "two", **LEAF, **uses}]})
    with pytest.raises(UnsupportedError, match=r"uses_increment.*'two'"):
        build_run(problem(), raw)


@pytest.mark.parametrize(
    ("construct", "settings"),
    [
        (
            "restart files of a run without step.dt or step.limits",
            {"step": MacroStep(), "restart": Restart(path="/r", times=(1.0,))},
        ),
    ],
)
def test_the_table_agrees_with_run_on_the_settings(construct, settings):
    spec = build_run(problem(), config_of(LEAF))
    config = replace(spec.config, **settings)
    with pytest.raises(UnsupportedError) as error:
        require_supported(config)
    assert (error.value.construct, error.value.node) == (construct, None)
    with pytest.raises(UnsupportedError) as error:
        run(replace(spec, config=config))
    assert (error.value.construct, error.value.node) == (construct, None)
    # A node comes before the settings, and the first node before the second.
    schedule = {
        "sequence": [LEAF, {"id": "n", "leaf": "a", "alg": "TRBDF2", "jacobian": "fd"}, SOLVE]
    }
    with pytest.raises(UnsupportedError, match=r"jacobian 'fd'.*'n'"):
        require_supported(replace(config, schedule=parse_node(schedule)))


@pytest.mark.parametrize("name", CASES)
def test_the_conformance_cases_of_hand_written_problems(name):
    raw = CASES[name]["run_config"]
    config = RunConfig(
        model=raw["model"],
        schedule=parse_node(raw["schedule"]),
        step=MacroStep(dt=float(raw["step"]["dt"])),
    )
    require_supported(config)


def test_the_supported_cases_are_all_here():
    # On the decay problem 22 methods and five gradients, on the oscillator five nonstiff and
    # five stiff runs, five of Robertson's problem, three of the photostationary cells, four
    # split runs of advection and reaction, one with substeps, and one map.
    assert len(CASES) == 51


@pytest.mark.parametrize("scope", ["cell", "shard"])
@pytest.mark.parametrize("step", [{"dt": 1}, {}])
def test_coupled_steps_are_global(scope, step):
    with pytest.raises(ConfigError, match="dt_scope_not_local"):
        parse({"coupled": "a", "control": {"dt_scope": scope}, **step})


@pytest.mark.parametrize("target", ["one", "b"])
def test_coupled_nodes_cannot_be_sharded(target):
    with pytest.raises(ConfigError, match=f"/partition/shards/{target}"):
        parse({"id": "one", "coupled": ["a", "b"]}, partition={"shards": {target: 2}})
