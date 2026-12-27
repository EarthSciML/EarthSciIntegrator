"""Plans written by hand, for tests that need a document no planned model has.

Each is a directory such as the planner writes, with one leaf that advances every operator.
"""

import hashlib
import json

CELLS = 4
"""The size of the index set `cell`, unless a plan needs another."""


def op(name, *args, **options):
    return {"op": name, "args": list(args), **options}


def cellwise(expression, cells=None):
    """Return the array over `i` of an expression."""
    return op("faq", output_idx=["i"], ranges={"i": [1, cells or CELLS]}, expr=expression)


def at(name, index="i"):
    return op("index", name, index)


def derivative_of(state, rate):
    return {"lhs": op("D", state, wrt="t"), "rhs": rate}


def unknown(default, *shape):
    return {"type": "unknown", "default": default} | ({"shape": list(shape)} if shape else {})


def document(models, cells=None, **extra):
    return {
        "esm": "1.3.0",
        "metadata": {"name": "made"},
        "index_sets": {"cell": {"kind": "interval", "size": cells or CELLS}},
        "models": models,
        **extra,
    }


_TERM = {"variable": "M.u", "contribution": 0, "summand": 0}
_UNREAD_ENTRIES = {
    "kind": "rhs",
    "locality": {"class": "global"},
    "reads": [],
    "terms": [{**_TERM, "provenance": "M", "locality": "global"}],
    "stiffness": {"class": "nonstiff", "source": "run_config"},
}
"""What the schema requires of an operator and the runtime does not read, but `kind`."""


def write_plan(directory, documents, operators, leaf, *, dt=1.0, end=1.0, **extra):
    """Write a plan of one leaf over [0, end] and return its directory.

    `documents` maps (operator, kind) to a document, `operators` a name to its `writes` and
    `structure`, and `leaf` holds the leaf's own options.
    """
    (directory / "derived").mkdir(parents=True)
    derived = {}
    for (operator, kind), content in documents.items():
        text = json.dumps(content).encode()
        path = f"derived/{operator}.{kind}.esm"
        (directory / path).write_bytes(text)
        derived[path] = {
            "kind": kind,
            "operator": operator,
            "sha256": hashlib.sha256(text).hexdigest(),
        }
    unread = {"path": "made", "sha256": "0" * 64}
    plan = {
        "esm_integrator": "0.1.0",
        "inputs": {"model": unread, "run_config": unread},
        "derived": derived,
        "operators": {name: {**_UNREAD_ENTRIES, **entry} for name, entry in operators.items()},
        "schedule": {
            "id": "root",
            "leaf": list(operators),
            "control": {"reltol": 1e-8, "abstol": 1e-10, "dt_scope": "global"},
            "domain": {"on_violation": "reject", "check_stages": False},
            **leaf,
        },
        "step": {"dt": dt, "hit": []},
        "time": {"start": 0.0, "end": end},
        "precision": {
            "root": dict.fromkeys(("state", "rhs", "jacobian", "factors", "tables"), "f64")
        },
        "validation": [],
        **extra,
    }
    (directory / "plan.json").write_text(json.dumps(plan))
    return directory


def structure(bands=(), **options):
    return {
        "class": "general",
        "linear_in_u": False,
        "depends_on_t": False,
        "bands": [
            dict(zip(("row", "col", "rows", "row_idx", "col_idx"), band, strict=True))
            for band in bands
        ],
        **options,
    }


# A scalar z between two arrays, a and zz, in the canonical order, and a stencil.
#
#   a_i' = -k a_i z + (a_{i-1} if i > 1) + zz_{5-i} t^2
#   z'   = zz_3 - c z + sum_i a_i
#   zz_i' = a_i zz_i

_MIXED = {
    "a": unknown(1.0, "cell"),
    "z": unknown(2.0),
    "zz": unknown(0.5, "cell"),
    "k": {"type": "parameter", "default": 3.5},
    "c": {"type": "parameter", "default": 0.25},
}


def mixed_document(rates, fields=None):
    """Return a document of the mixed model, or of the `fields` derived from it."""
    names = ("a", "z", "zz")
    model = {
        "variables": _MIXED,
        "equations": [
            derivative_of(name, rates[name])
            if rates is not None
            else derivative_of(name, 0.0 if name == "z" else cellwise(0.0))
            for name in names
        ],
    }
    models = {"M": model}
    if fields is not None:
        models["JacobianEval"] = {
            "variables": {
                f"J_{k}": unknown(0.0, *shape) for k, (shape, _) in enumerate(fields, start=1)
            },
            "equations": [
                derivative_of(f"J_{k}", value) for k, (_, value) in enumerate(fields, start=1)
            ],
        }
    return document(models)


def mixed_plan(directory, leaf):
    """Write a plan whose documents order their states otherwise than the plan does."""
    beyond_first = op("ifelse", op(">", "i", 1), 1.0, 0.0)
    before = op(
        "makearray",
        regions=[[[1, 1]], [[2, CELLS]]],
        values=[
            0.0,
            op(
                "faq",
                output_idx=["i"],
                ranges={"i": [2, CELLS]},
                expr=at("a", op("-", "i", 1)),
            ),
        ],
    )
    mirrored = op("*", at("zz", op("-", CELLS + 1, "i")), "t", "t")
    rates = {
        "a": op("+", cellwise(op("+", op("*", -1, "k", at("a"), "z"), mirrored)), before),
        "z": op(
            "+",
            at("zz", 3),
            op("*", -1, "c", "z"),
            op("faq", output_idx=[], ranges={"j": [1, CELLS]}, expr=at("a", "j")),
        ),
        "zz": cellwise(op("*", at("a"), at("zz"))),
    }
    every, cell = [[1, CELLS]], ("cell",)
    bands, fields = zip(
        ((("M.a", "M.a", every, ["i"], ["i"])), (cell, cellwise(op("*", -1, "M.k", "M.z")))),
        ((("M.a", "M.z", every, ["i"], [])), (cell, cellwise(op("*", -1, "M.k", at("M.a"))))),
        # For i = 1 the column is outside a, so what the field holds there is not read.
        (
            (("M.a", "M.a", every, ["i"], [op("-", "i", 1)])),
            (cell, cellwise(op("+", beyond_first, op("*", 7.0, op("-", 1.0, beyond_first))))),
        ),
        (
            (("M.a", "M.zz", every, ["i"], [op("-", CELLS + 1, "i")])),
            (cell, cellwise(op("*", "t", "t"))),
        ),
        ((("M.z", "M.zz", [], [], [3])), ((), 1.0)),
        ((("M.z", "M.z", [], [], [])), ((), op("*", -1, "M.c"))),
        ((("M.zz", "M.a", every, ["i"], ["i"])), (cell, cellwise(at("M.zz")))),
        ((("M.zz", "M.zz", every, ["i"], ["i"])), (cell, cellwise(at("M.a")))),
        ((("M.z", "M.a", [], [], ["j"])), (cell, cellwise(1.0))),
        strict=True,
    )
    shape = structure(bands, depends_on_t=True)
    shape["bands"][-1]["contracted"] = [["j", 1, CELLS]]
    shape["time_bands"] = [
        {"row": "M.a", "col": "t", "rows": every, "row_idx": ["i"], "col_idx": []}
    ]
    time_field = cellwise(op("*", 2, "t", at("M.zz", op("-", CELLS + 1, "i"))))
    documents = {
        ("all", "rhs"): mixed_document(rates),
        ("all", "jacobian"): mixed_document(None, fields),
        ("all", "time_derivative"): mixed_document(None, [(cell, time_field)]),
    }
    entry = {"writes": ["M.a", "M.z", "M.zz"], "structure": shape}
    return write_plan(directory, documents, {"all": entry}, leaf)


def gather_plan(directory, leaf):
    """Write a plan that reads past the end of a table once a state reaches 5.

    Cell i grows at the rate 1, 3 and 2, so the second is the first that does.
    """
    table = op("const", value=[1.0, 1.0, 1.0, 1.0, 1.0])
    read = op("index", table, op("+", 1, op("floor", at("w"))))
    speed = op("index", op("const", value=[1.0, 3.0, 2.0]), "i")
    model = {
        "variables": {"w": unknown(0.5, "cell")},
        "equations": [derivative_of("w", cellwise(op("*", speed, read), 3))],
    }
    entry = {"writes": ["M.w"], "structure": structure()}
    documents = {("gather", "rhs"): document({"M": model}, cells=3)}
    return write_plan(directory, documents, {"gather": entry}, leaf, dt=0.1, end=3.0)


def shaped_plan(directory, leaf):
    """Write a plan whose document has another number of terms for another parameter `k`."""
    chosen = op(
        "faq", output_idx=["i"], ranges={"i": [1, CELLS]}, expr=op("ceil", op("*", "k", "i"))
    )
    joined = op(
        "faq",
        output_idx=[],
        ranges={"i": {"from": "cell"}, "j": {"from": "cell"}},
        expr=at("u"),
        join=[{"on": [["keys", "j"]]}],
    )
    model = {
        "variables": {
            "u": unknown(1.0, "cell"),
            "keys": {"type": "unknown", "shape": ["cell"]},
            "part": {"type": "unknown"},
            "k": {"type": "parameter", "default": 0.5},
            "r": {"type": "parameter", "default": 1.0},
        },
        "equations": [
            {"lhs": "keys", "rhs": chosen},
            {"lhs": "part", "rhs": joined},
            derivative_of("u", cellwise(op("*", -1, "r", at("u"), "part"))),
        ],
    }
    entry = {"writes": ["M.u"], "structure": structure()}
    return write_plan(directory, {("all", "rhs"): document({"M": model})}, {"all": entry}, leaf)


def data_plan(directory, leaf):
    """Write a plan of u_i' = -k u_i + s_i, with `s` read from data that does not change."""
    source = {"kind": "data", "source": "src", "from": {"file_variable": "s"}}
    model = {
        "variables": {
            "u": unknown(1.0, "cell"),
            "k": {"type": "parameter", "default": 0.5},
            "s": {"type": "parameter", "shape": ["cell"], "default": 0.0, "update": source},
        },
        "equations": [derivative_of("u", cellwise(op("+", op("*", -1, "k", at("u")), at("s"))))],
    }
    sources = {"src": {"kind": "static", "source": {"url_template": "unread.csv"}}}
    declared = {
        "cadence": "const",
        "file_variable": "s",
        "records_per_sample": 1,
        "shape": ["cell"],
        "source": "src",
    }
    entry = {"writes": ["M.u"], "forcing": ["M.s"], "structure": structure()}
    documents = {("all", "rhs"): document({"M": model}, data_sources=sources)}
    return write_plan(directory, documents, {"all": entry}, leaf, forcing={"M.s": declared})
