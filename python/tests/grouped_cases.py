"""Models and run configurations with a `subcycle` of a `group`, which the planner reads.

Most are those of the Rust runtime's tests. Each is a model and a run configuration.
"""

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

from earthsci_integrator import RunOptions, load_plan, run
from earthsci_integrator.host.tape import SubcycleRecord
from planner import PLANNER

CONFORMANCE = Path(__file__).parents[2] / "tests/conformance"
FIXTURES = CONFORMANCE / "plans/fixtures"

type Case = tuple[dict, dict]


def at(name, *subscripts):
    return {"op": "index", "args": [name, *(subscripts or ("i",))]}


def op(name, *args):
    return {"op": name, "args": list(args)}


def over_cells(expr, **more):
    return {
        "op": "faq",
        "args": [],
        "output_idx": ["i"],
        "ranges": {"i": {"from": "cell"}},
        "expr": expr,
        **more,
    }


def rate(name, rhs):
    return {"lhs": {"op": "D", "args": [name], "wrt": "t"}, "rhs": rhs}


def toy(name):
    return json.loads((CONFORMANCE / f"toys/{name}.esm").read_text())


def node_of(config):
    """Return the grouped `subcycle` node of a run configuration."""
    root = config["schedule"]
    return root["sequence"][0] if "sequence" in root else root


# The boxes of spec/toy-problems.md §1.16: a solve for z, x' = -s z x, and states that read x


def boxes(case="limits") -> Case:
    config = json.loads((FIXTURES / f"toy_subcycle_groups/{case}.run.json").read_text())
    # This runtime does not hand observeds on to a right-hand side.
    return toy("subcycle_groups"), {**config, "passes": {"handed_observeds": False}}


def more_boxes(s, c) -> Case:
    model, config = boxes()
    model["index_sets"]["cell"]["size"] = len(s)
    variables = model["models"]["Box"]["variables"]
    variables["s"]["default"], variables["c"]["default"] = list(s), list(c)
    return model, config


def boxes_with_adaptive_leaf() -> Case:
    model, config = boxes()
    config["step"]["dt"] = 0.25
    node = node_of(config)
    node["limits"] = [{"max": 0.25}]
    del node["after"]
    node["subcycle"]["sequence"][1] = {
        "id": "x_decay",
        "leaf": "decay",
        "alg": "KPP_Rodas3",
        "linsolve": "dense_lu",
        "control": {"reltol": 1e-3, "abstol": 1e-9, "dt0": 0.01, "dt_scope": "global"},
    }
    return model, config


def boxes_with_map(offset: object = 0.0) -> Case:
    """A map sets x to k + `offset` after the leaf."""
    model, config = boxes()
    box = model["models"]["Box"]
    box["variables"]["v"]["default"] = [1.0, 3.0]
    box["variables"]["mapped"] = {"type": "unknown", "shape": ["cell"]}
    box["equations"].append({"lhs": "mapped", "rhs": over_cells(op("+", at("k"), offset))})
    config["operators"]["update_x"] = {"map": {"Box.x": "Box.mapped"}}
    node = node_of(config)
    node["limits"] = [{"max": 0.25}]
    node["subcycle"]["sequence"].append({"map": "update_x"})
    return model, config


def boxes_with_change_test() -> Case:
    """The solve ends when an observed stops changing. At the second cell it is 1e8 times as
    large as at the first, and hides every change of z there."""
    model, config = boxes()
    box = model["models"]["Box"]
    box["variables"]["w"]["default"] = 1e8
    box["variables"]["convergence"] = {"type": "unknown", "shape": ["cell"]}
    size = op("*", op("-", "i", 1), at("w", 1))
    box["equations"].append({"lhs": "convergence", "rhs": over_cells(op("+", at("z"), size))})
    node = node_of(config)
    node["limits"] = [{"max": 1.0}]
    method = node["subcycle"]["sequence"][0]["method"]
    method["scale"] = {"Box.z": "Box.s"}
    method["converged"] = {"rel_change": "Box.convergence", "tol": 1e-4}
    return model, config


# u' = -r (u - v) + t / 100 and v' = r (u - v) - v^2 / 2 under one adaptive leaf


def stiff_pairs(rates, alg="ROS3P", most=0.5, **control) -> Case:
    n, difference = len(rates), op("-", at("u"), at("v"))
    model = {
        "esm": "1.3.0",
        "metadata": {"name": "stiff_pairs"},
        "index_sets": {"cell": {"kind": "interval", "size": n}},
        "models": {
            "Box": {
                "variables": {
                    "u": {
                        "type": "unknown",
                        "shape": ["cell"],
                        "default": [1.0 + 0.05 * i for i in range(n)],
                    },
                    "v": {"type": "unknown", "shape": ["cell"], "default": 0.2},
                    "r": {"type": "parameter", "shape": ["cell"], "default": list(rates)},
                },
                "equations": [
                    rate(
                        "u",
                        over_cells(
                            op("+", op("*", op("-", at("r")), difference), op("/", "t", 100))
                        ),
                    ),
                    rate(
                        "v",
                        over_cells(
                            op(
                                "-",
                                op("*", at("r"), difference),
                                op("/", op("*", at("v"), at("v")), 2),
                            )
                        ),
                    ),
                ],
            }
        },
        "solver": {"stiffness": "high", "time_span": {"start": 0, "end": 8}},
    }
    leaf = {
        "leaf": "chem",
        "alg": alg,
        "jacobian": "symbolic",
        "linsolve": {"dense_lu": {}},
        "control": {"reltol": 1e-4, "abstol": 1e-8, "dt_scope": "global", **control},
    }
    node = {
        "id": "pairs",
        "subcycle": leaf,
        "group": ["cell"],
        "limits": [{"max": most}],
        "resolution": "none",
    }
    config = {
        "esm_integrator": "0.1.0",
        "operators": {"chem": {"select": {"components": "Box"}}},
        "step": {"dt": 4},
        "schedule": {"sequence": [node]},
    }
    return model, config


# Two salts per cell that dissolve: a map, a leaf and a solve with two unknowns


def salts(n, solve, *, after=False, invariant=False, alike=False) -> Case:
    """With `alike` the cells differ in their initial states alone."""

    def both(name):
        return at(name, "i", "j")

    def faq(expr):
        ranges = {"i": {"from": "cell"}, "j": {"from": "salt"}}
        return {"op": "faq", "args": [], "output_idx": ["i", "j"], "ranges": ranges, "expr": expr}

    def grid(of):
        return [[of(i, j) for j in range(2)] for i in range(n)]

    def cell(i):
        return 0.5 if alike else i / (max(n, 2) - 1)

    shape = ["cell", "salt"]
    saturation = both("Kt" if invariant else "K")
    variables = {
        "E": {"type": "unknown", "shape": shape, "lb": 0.0},
        "E0": {
            "type": "parameter",
            "shape": shape,
            "default": grid(lambda i, j: 0.005 if j == 0 and i % 3 == 1 else 0.0),
        },
        "T": {
            "type": "unknown",
            "shape": shape,
            "default": grid(lambda i, j: 10.0 - (5.0 if j else 8.0) * i / (max(n, 2) - 1)),
        },
        "Tin": {
            "type": "parameter",
            "shape": shape,
            "default": grid(lambda i, j: 4.0 + 3.0 * cell(i) if j else 12.0 - 9.0 * cell(i)),
        },
        "K": {
            "type": "parameter",
            "shape": shape,
            "default": grid(lambda i, j: 0.1 + 1.9 * cell(i) if j else 4.0 - 2.0 * cell(i)),
        },
        "r": {
            "type": "parameter",
            "shape": ["cell"],
            "default": [0.3 * 10 ** (2.0 * cell(i)) for i in range(n)],
        },
        **{
            name: {"type": "unknown", "shape": shape}
            for name in ("L", "S", "g", "phi", "small", "full", "T_taken")
        },
    }
    empty = op("<=", both("E"), 0.0)
    below = op("<", both("S"), 1.0)
    definitions = {
        "T_taken": op("-", both("T"), op("*", 0.1, both("E"))),
        "L": op("-", both("T"), both("E")),
        "S": op("/", both("L"), saturation),
        "g": op("-", both("S"), 1.0),
        "phi": op(
            "ifelse", op("and", empty, below), 0.0, op("/", both("g"), op("max", both("S"), 1.0))
        ),
        "small": op(
            "ifelse",
            op(
                "and",
                op(">", both("E"), 0.0),
                below,
                op("<", both("E"), op("*", 0.01, both("T"))),
            ),
            1.0,
            0.0,
        ),
        "full": op("ifelse", op(">=", both("E"), op("*", 0.98, both("T"))), 1.0, 0.0),
    }
    if invariant:
        variables["Kt"] = {"type": "unknown", "shape": shape}
        definitions["Kt"] = op("*", both("K"), op("+", 1.0, op("*", 0.01, both("T"))))
    residual = op("-", 1.0, op("/", op("-", both("T"), both("E")), saturation))
    model = {
        "esm": "2.1.0",
        "metadata": {"name": "salts"},
        "index_sets": {
            "cell": {"kind": "interval", "size": n},
            "salt": {"kind": "interval", "size": 2},
        },
        "models": {
            "Salt": {
                "variables": variables,
                "equations": [
                    rate("T", faq(op("*", at("r"), op("-", both("Tin"), both("T"))))),
                    *({"lhs": name, "rhs": faq(expr)} for name, expr in definitions.items()),
                    {"lhs": faq(residual), "rhs": 0.0},
                ],
                "guesses": {"E": "E0"},
            }
        },
        "solver": {"time_span": {"start": 0, "end": 0.2}},
    }
    inflow = {
        "id": "inflow",
        "leaf": "flow",
        "alg": "ForwardEuler",
        "dt": "step",
        "control": {"dt_scope": "global"},
    }
    node = {
        "id": "salts",
        "subcycle": {"sequence": [{"id": "take", "map": "take"}, inflow, solve]},
        "group": ["cell"],
        "limits": [{"name": "lim", "expr": op("/", 0.3, "Salt.r")}],
        "resolution": "none",
    }
    if after:
        node["after"] = "take"
    config = {
        "esm_integrator": "0.1.0",
        "operators": {
            "flow": {"select": {"terms": ["Salt"]}},
            "salt": {"select": {"variables": "Salt.E"}},
            "take": {"map": {"Salt.T": "Salt.T_taken"}},
        },
        "step": {"dt": 0.1},
        "schedule": {"sequence": [node]},
        "passes": {"handed_observeds": False, "solve_invariants": invariant},
    }
    return model, config


def relaxed(maxiter=80, group=("cell", "salt"), **more):
    relax = {
        "capacity": {"Salt.E": "Salt.L"},
        "measure": {"Salt.E": "Salt.phi"},
        "snap": {"Salt.E": "Salt.small"},
        "stop": {"Salt.E": "Salt.full"},
        "group": list(group),
    }
    return {
        "id": "salt_solve",
        "solve": "salt",
        "unknowns": ["Salt.E"],
        "method": {"relax": relax, "converged": {"residual": 0.01}, "maxiter": maxiter, **more},
        "warm_start": "previous",
    }


def by_newton(**more):
    return {
        "id": "salt_solve",
        "solve": "salt",
        "unknowns": ["Salt.E"],
        "method": {"newton": {}, "converged": {"residual": 1e-12}, "maxiter": 50, **more},
        "warm_start": "previous",
    }


def salts_with_fixed_substeps(n, solve, **more) -> Case:
    model, config = salts(n, solve, **more)
    child = node_of(config)["subcycle"]["sequence"]
    child[1] = {"id": "inflow_twice", "subcycle": child[1], "n": 2}
    return model, config


# x' = a right-hand side that reads held observeds at some cell


def next_cell(n, by=1):
    return op("min", op("+", "i", by), n)


def held(right, observeds, c, subcycle) -> Case:
    """`observeds` has the shape and the definition of each by its name."""
    n = len(c)
    variables = {
        "x": {"type": "unknown", "shape": ["cell"], "default": [i + 1.0 for i in range(n)]},
        "c": {"type": "parameter", "shape": ["cell"], "default": list(c)},
        "h": {"type": "parameter", "default": 0.25},
    }
    equations = [rate("x", over_cells(right))]
    for name, (shape, rhs) in observeds.items():
        variables[name] = {"type": "unknown", "shape": shape}
        equations.append({"lhs": name, "rhs": rhs})
    model = {
        "esm": "1.3.0",
        "metadata": {"name": "held_outside_group"},
        "index_sets": {"cell": {"kind": "interval", "size": n}},
        "models": {"Box": {"variables": variables, "equations": equations}},
        "solver": {"time_span": {"start": 0, "end": 2}},
    }
    node = {
        "id": "groups",
        "group": ["cell"],
        "limits": [{"max": 0.25}],
        "resolution": "none",
        **subcycle,
    }
    config = {
        "esm_integrator": "0.1.0",
        "operators": {"relax": {"select": {"components": "Box"}}},
        "step": {"dt": 1},
        "schedule": {"sequence": [node]},
    }
    return model, config


GLOBAL = {"dt_scope": "global"}
GROWTH = op("+", 1.0, "t")
H = (["cell"], over_cells(op("*", at("c"), GROWTH)))
C = (0.5, 1.0, 1.5, 2.0)


def euler(*freeze):
    return {
        "subcycle": {
            "leaf": "relax",
            "alg": "ForwardEuler",
            "dt": "step",
            "freeze": list(freeze),
            "control": GLOBAL,
        }
    }


def located(*hold, locate=None):
    return {
        "subcycle": {
            "leaf": "relax",
            "alg": "ROS2",
            "dt": "step",
            "linsolve": "dense_lu",
            "control": GLOBAL,
        },
        "tolerance": {
            "reltol": 1e-4,
            "abstol": 1e-8,
            "hold": list(hold),
            "locate": list(hold if locate is None else locate),
        },
    }


def held_at_next_cell() -> Case:
    return held(op("-", at("H", next_cell(4)), at("x")), {"H": H}, C, euler("Box.H"))


def held_scalar() -> Case:
    right = op("-", op("*", at("H"), "G"), at("x"))
    return held(right, {"H": H, "G": ([], GROWTH)}, C, euler("Box.H", "Box.G"))


TURNS_ON = (10.0, 0.125, 10.0, 10.0)
"""When the regime of each cell turns on. Only the second does so before the end, t = 2."""


def regime_of(read, held_at="i") -> Case:
    """Each cell grows by 1 while the regime that `read` gives is on."""
    on = (["cell"], over_cells(op("ifelse", op(">", "t", at("c")), 1, 0)))
    small = (["cell"], over_cells(op("*", at("c"), 1e-3)))
    right = op("+", read, op("*", 0.0, at("H", held_at)))
    return held(
        right,
        {"on": on, "H": small},
        TURNS_ON,
        located("Box.on", "Box.H", locate=["Box.on"]),
    )


def regime_through(read_at, threshold) -> Case:
    """`on` is what the leaf holds, and only its definition reads the regime `flag`."""
    flag = (["cell"], over_cells(op("ifelse", op(">", "t", at("c")), 1, 0)))
    on = (["cell"], over_cells(op("ifelse", op(">", at("flag"), threshold), 1, 0)))
    return held(
        at("on", read_at),
        {"flag": flag, "on": on},
        TURNS_ON,
        located("Box.on", locate=["Box.on", "Box.flag"]),
    )


def crossing(starts, *, slides=False, elementwise=False) -> Case:
    """One adaptive leaf that locates where x' = 1 + 3 (x > 1) jumps, or with `slides` where
    x' = 1 - 3 (x > 1) keeps x at 1.

    EarthSciAST evaluates the switching function at one cell if the rate is written `elementwise`.
    Otherwise it has index sets of its own.
    """
    jump = -3.0 if slides else 3.0

    def right(x):
        return op("+", 1.0, op("ifelse", op(">", x, 1.0), jump, 0.0))

    n = len(starts)
    model, config = held(right(at("x")), {}, [1.0] * n, {})
    if elementwise:
        (equation,) = model["models"]["Box"]["equations"]
        equation["rhs"] = right("x")
    model["models"]["Box"]["variables"]["x"]["default"] = list(starts)
    control = {"reltol": 1e-6, "abstol": 1e-8, "dt0": 0.1, **GLOBAL}
    leaf = {"leaf": "relax", "alg": "Tsit5", "control": control}
    node_of(config).update(subcycle=leaf, limits=[{"max": 0.5}])
    return model, config


# The chord matrices of spec/toy-problems.md's `kept_chord`


# Where a document has no program for one cell


def _whole(sizes, variables, equations, node, operators, *after) -> Case:
    """Two macro steps of 1 with a grouped node. Each unknown has its shape and its default."""
    model = {
        "esm": "1.3.0",
        "metadata": {"name": "whole_domain"},
        "index_sets": {name: {"kind": "interval", "size": size} for name, size in sizes.items()},
        "models": {"Box": {"variables": variables, "equations": equations}},
        "solver": {"time_span": {"start": 0, "end": 2}},
    }
    config = {
        "esm_integrator": "0.1.0",
        "operators": {
            name: {"select": {"variables": [f"Box.{own}"]}} for name, own in operators.items()
        },
        "step": {"dt": 1},
        "schedule": {"sequence": [{"id": "groups", "resolution": "none", **node}, *after]},
    }
    return model, config


def _variable(kind, shape, default=None):
    given = {} if default is None else {"default": default}
    return {"type": kind, "shape": list(shape), **given}


FROZEN_C = (0.25, 0.5, 0.75, 1.0)
FROZEN_S = (1.0, 2.0, 0.5, 3.0)


def frozen_observeds(kind, **method) -> Case:
    """z (1 + z^2) g = c and x' = -s z x, in substeps of 0.1 / (s z). The factors of z are frozen.

    g is 1 + t / 4, as a scalar for a `kind` of "scalar". For "next" it has the factor 1 + c / 10
    of the next cell instead, and for "scalar and next" it is the product of both.
    """
    n, growth = len(FROZEN_C), op("+", 1.0, op("*", 0.25, "t"))
    of_cell = over_cells(op("*", growth, op("+", 1.0, op("*", 0.1, at("c")))))
    observeds = {"nu": (["cell"], over_cells(op("+", 1.0, op("^", at("z"), 2))))}
    factor = at("nu")
    if "next" in kind:
        observeds["H"] = (["cell"], of_cell)
        factor = op("*", factor, at("H", next_cell(n)))
    if "scalar" in kind:
        observeds["G"] = ([], growth)
        factor = op("*", factor, "G")
    variables = {
        "z": _variable("unknown", ["cell"], 0.0),
        "x": _variable("unknown", ["cell"], [i + 1.0 for i in range(n)]),
        "c": _variable("parameter", ["cell"], list(FROZEN_C)),
        "s": _variable("parameter", ["cell"], list(FROZEN_S)),
        **{name: _variable("unknown", shape) for name, (shape, _) in observeds.items()},
    }
    equations = [
        {"lhs": over_cells(op("-", op("*", factor, at("z")), at("c"))), "rhs": 0.0},
        *({"lhs": name, "rhs": right} for name, (_, right) in observeds.items()),
        rate("x", over_cells(op("*", op("-", op("*", at("s"), at("z"))), at("x")))),
    ]
    solve = {
        "id": "solve_z",
        "solve": "alg",
        "unknowns": ["Box.z"],
        "method": {
            "picard": {"freeze": [f"Box.{name}" for name in observeds]},
            "converged": {"residual": 1e-12},
            "maxiter": 100,
            **method,
        },
    }
    decay = {"leaf": "decay", "alg": "ForwardEuler", "dt": "step", "control": GLOBAL}
    node = {
        "group": ["cell"],
        "after": "solve_z",
        "limits": [{"name": "lim", "expr": op("/", 0.1, op("*", "Box.s", "Box.z"))}],
        "subcycle": {"sequence": [solve, decay]},
    }
    return _whole({"cell": n}, variables, equations, node, {"alg": "z", "decay": "x"})


def shared_surface(starts, leaves, alg="Tsit5") -> Case:
    """x' = 1 + 3 on and y' = 3 w_next on - y with on = 1 where x > 1, so that both have the
    surface x = 1 and only x' can be evaluated at one cell. w ends the first macro step at 0.

    `leaves` says how the two are advanced: in "one" leaf, in "two", or in two of which the
    second has x "frozen".
    """
    n = len(starts)

    def jump(x):
        return op("ifelse", op(">", x, 1.0), 3.0, 0.0)

    variables = {
        "x": _variable("unknown", ["cell"], list(starts)),
        "y": _variable("unknown", ["cell"], [i + 0.5 for i in range(n)]),
        "w": _variable("unknown", ["cell"], [i + 1.0 for i in range(n)]),
    }
    driven = op("-", op("*", at("w", next_cell(n)), jump(at("x"))), at("y"))
    equations = [
        rate("x", op("+", 1.0, jump("x"))),
        rate("y", over_cells(driven)),
        rate("w", over_cells(op("-", at("w")))),
    ]

    def leaf(operators, **more):
        control = {"reltol": 1e-6, "abstol": 1e-8, "dt0": 0.1, **GLOBAL}
        solver = {} if alg == "Tsit5" else {"linsolve": "dense_lu"}
        return {"leaf": operators, "alg": alg, **solver, "control": control, **more}

    frozen = {"frozen": ["X"]} if leaves == "frozen" else {}
    child = {"sequence": [leaf("X"), leaf("Y", **frozen)]}
    node = {
        "group": ["cell"],
        "limits": [{"max": 0.5}],
        "subcycle": leaf(["X", "Y"]) if leaves == "one" else child,
    }
    after = {"leaf": "W", "alg": "ForwardEuler", "dt": "step", "control": GLOBAL}
    return _whole({"cell": n}, variables, equations, node, {"X": "x", "Y": "y", "W": "w"}, after)


def partial_regime(kind, c, group=("cell", "sec")) -> Case:
    """x' is a regime whose index sets are not those of the group. x starts at the number of its
    cell, and 10 higher in the second sector."""
    n, later = len(c), op(">", "t", at("c"))

    def over(names, expr, **more):
        ranges = {"i": "cell", "j": "sec", "k": "cell"}
        given = {name: {"from": ranges[name]} for name in names}
        return {
            "op": "faq",
            "args": [],
            "output_idx": list(names),
            "ranges": given,
            "expr": expr,
        } | more

    def one_if(test):
        return op("ifelse", test, 1, 0)

    def any_cell(k, test, names=""):
        found = over(names + k, one_if(test), reduce="max")
        return {**found, "output_idx": list(names)}

    names = "ij" if len(group) == 2 else "i"
    off_diagonal = op(">", "t", op("+", op("*", 8, "i"), at("c", "k")))
    through_any = over(names, one_if(op(">", "any", 0.5)))
    through_flag = over(names, one_if(op(">", at("flag"), 0.5)))
    regimes = {
        # Switches by rounding, without a switching function.
        "rounded": {"flag": ("i", over("i", op("floor", op("+", at("c"), "t"))))},
        # Switches with a switching function of no cell.
        "at one time": {"flag": ("i", op("ifelse", op(">", "t", 0.125), "d", "c"))},
        "at its own time": {"flag": ("i", over("i", one_if(later)))},
        "any of a row": {"flag": ("i", any_cell("k", off_diagonal, "i"))},
        "not held, any cell": {"on": (names, through_any), "any": ("", any_cell("i", later))},
        "not held": {"on": (names, through_flag), "flag": ("i", over("i", one_if(later)))},
        "read anywhere": {
            "flag": ("i", over("i", at("on", "i", 1))),
            "on": (names, over(names, one_if(later))),
        },
    }[kind]
    held_one, *others = regimes  # The leaf holds the first.
    shapes = {"i": ["cell"], "ij": ["cell", "sec"], "": []}
    read = at(held_one, *regimes[held_one][0])
    if kind == "read anywhere":
        read = at("flag", op("ifelse", op(">", at("x", *names), 100.0), 2, 1))
    starts = [i + 1.0 for i in range(n)]
    variables = {
        "x": _variable(
            "unknown", shapes[names], starts if names == "i" else [[x, x + 10] for x in starts]
        ),
        "c": _variable("parameter", ["cell"], list(c)),
        "d": _variable("parameter", ["cell"], starts),
        **{name: _variable("unknown", shapes[own]) for name, (own, _) in regimes.items()},
    }
    equations = [
        rate("x", over(names, read)),
        *({"lhs": name, "rhs": right} for name, (_, right) in regimes.items()),
    ]
    locate = [f"Box.{name}" for name in (held_one, *others)]
    node = {
        "group": list(group),
        "limits": [{"max": 0.25}],
        **located(f"Box.{held_one}", locate=locate),
    }
    sizes = {"cell": n, **({"sec": 2} if len(group) == 2 else {})}
    return _whole(sizes, variables, equations, node, {"relax": "x"})


def chord(kind, kept: object = "subcycle", end=4.0, maxiter=20) -> Case:
    solve = {
        "solve": "alg",
        "unknowns": ["Box.z"],
        "method": {
            "newton": {"chord": kept},
            "converged": {"residual": 1e-12},
            "maxiter": maxiter,
        },
    }
    leaf = {
        "leaf": "dyn",
        "alg": "ROS2",
        "dt": "step",
        "linsolve": "dense_lu",
        "control": GLOBAL,
    }
    node = {
        "id": "sub",
        "subcycle": {"sequence": [leaf, solve]},
        "limits": [{"max": 0.5}],
        "resolution": "none",
        "group": ["cell"],
    }
    if kind == "trials":
        node["tolerance"] = {"reltol": 1e-2, "abstol": 1e-2, "locate": ["Box.poor"]}
    config = {
        "esm_integrator": "0.1.0",
        "operators": {
            "dyn": {"select": {"variables": ["Box.x", "Box.s"], "locality": "pointwise"}},
            "alg": {"select": {"variables": ["Box.z"]}},
        },
        "time": {"start": 0, "end": end},
        "step": {"dt": end},
        "schedule": {"sequence": [node]},
    }
    return toy("kept_chord"), config


def cell_blocks() -> Case:
    """Each level of a column is a group, and a block of its leaf's matrix."""
    fixture = FIXTURES / "cell_block_leaf"
    config = json.loads((fixture / "linearized.run.json").read_text())
    leaf = config["schedule"]
    leaf["control"] = {"abstol": {"Cond.r": 1e-5}}
    config["schedule"] = {
        "subcycle": leaf,
        "limits": [{"max": 0.25}],
        "resolution": "none",
        "group": ["lev"],
    }
    return json.loads((fixture / "model.esm").read_text()), config


def switched(case) -> Case:
    """Return a case of spec/toy-problems.md §1.18, or `locate`, which is that of §1.19."""
    name = "regime_locate" if case == "locate" else "regime_switch"
    return toy(name), json.loads((FIXTURES / f"toy_{name}/{case}.run.json").read_text())


def loaded(directory: Path, case: Case, **options):
    """Plan a case and load the plan, for a run that keeps its history unless told not to."""
    directory.mkdir(parents=True, exist_ok=True)
    model, config = case
    (directory / "model.esm").write_text(json.dumps(model))
    (directory / "case.run.json").write_text(json.dumps({**config, "model": "model.esm"}))
    command = [PLANNER, directory / "case.run.json", directory / "plan"]
    made = subprocess.run(command, check=False, capture_output=True, text=True)
    assert made.returncode == 0, made.stderr
    return load_plan(directory / "plan", options=RunOptions(**{"history": True, **options}))


def finished(plan, **start):
    result = run(plan, **start)
    assert result.succeeded, result.failure
    return result


def groups_of(result) -> list[list[int]]:
    """Return the substeps that each group took, for each interval of the grouped node."""
    records = [r for r in result.tape.records if isinstance(r, SubcycleRecord)]
    return [list(r.groups) for r in records if r.groups is not None]


def value(plan, state, name):
    """Return the values of a variable in a state of the model, column-major."""
    return state[plan.spec.problem.layout.positions(name)]


def all_cases() -> Iterator[tuple[str, Case]]:
    """Yield every case by its name."""
    yield "limits", boxes()
    yield "limit of an aggregate", boxes("faq")
    yield "tolerance", boxes("tolerance")
    yield "adaptive leaf", boxes_with_adaptive_leaf()
    yield "map", boxes_with_map()
    yield "map that reads another cell", boxes_with_map(at("v", 1))
    yield "test of change", boxes_with_change_test()
    yield "stiff pairs", stiff_pairs([0.3 * 10 ** (5 * i / 11) for i in range(12)])
    yield "relax", salts(20, relaxed())
    yield "relax after a map", salts(20, relaxed(), after=True)
    yield "relax by cell", salts(20, relaxed(group=["cell"]))
    yield "relax with invariants", salts(20, relaxed(), invariant=True)
    yield "relax in fixed substeps", salts_with_fixed_substeps(20, relaxed())
    yield "newton", salts(20, by_newton())
    yield "newton with invariants", salts(20, by_newton(), invariant=True)
    yield "held at the next cell", held_at_next_cell()
    yield "held scalar", held_scalar()
    yield "switching surfaces", crossing([0.0, 0.45, 0.9, 1.5])
    yield "switching surfaces, elementwise", crossing([0.0, 0.45, 0.9, 1.5], elementwise=True)
    yield "sliding surfaces, elementwise", crossing([0.0, 0.45], slides=True, elementwise=True)
    yield "sliding surfaces", crossing([0.0, 0.45, 0.9], slides=True)
    yield "chord under limits", chord("limits")
    yield "chord under tolerance", chord("trials")
    yield "cell blocks", cell_blocks()
    yield "hold", switched("hold")
    yield "no hold", switched("nohold")
    yield "locate", switched("locate")
    yield "regime of the next cell", regime_of(at("on", next_cell(4)))
    yield "regime of the next but one", regime_of(at("on", next_cell(4, 2)))
    yield "own regime, held at the next", regime_of(at("on"), next_cell(4))
    yield "regime of cell 2", regime_of(at("on", 2))
    yield "own regime", regime_of(at("on"))
    yield (
        "regime in an arm not taken",
        regime_of(op("ifelse", op("<", "t", 10.0), at("on"), at("on", 2))),
    )
    yield "regime through another", regime_through("i", 0.5)
    yield "regime of the next through another", regime_through(next_cell(4), 0.5)
    yield "unchanged regime through another", regime_through("i", 5.0)
    yield "unchanged regime of the next through another", regime_through(next_cell(4), 5.0)
    yield "frozen scalar", frozen_observeds("scalar")
    yield "frozen scalar and next cell", frozen_observeds("scalar and next")
    for leaves in ("one", "two", "frozen"):
        yield f"shared surfaces, {leaves}", shared_surface((0.05, 0.45), leaves)
    yield "rounded regime", partial_regime("rounded", (0.875, 0.0))
    yield "regime at one time", partial_regime("at one time", (0.0, 1.0))
    yield "regime of any cell", partial_regime("not held, any cell", (0.125, 10.0))
