"""Reading a plan directory: its schema, its version, its hashes and its schedule.

The checks are: every golden plan of the conformance suite is read, and its schedule holds
the values of `plan.json`; a plan with a changed, missing or unlisted derived document, of
another version, or outside its schema is refused; and `require_supported` accepts the
fixed-step explicit plans and names what stops the others. Values are compared exactly,
because a plan records resolved numbers and reading computes none.
"""

import json
import shutil
from pathlib import Path

import pytest

from earthsci_integrator import ConfigError, UnsupportedError, load_plan
from earthsci_integrator.kernels.linear import UNSUPPORTED_SOLVERS
from earthsci_integrator.parse_schedule import require_supported, schema_problem
from earthsci_integrator.plan import KNOWN_ENTRIES, load_plan_files
from earthsci_integrator.program.linearization import SOLVE_LINSOLVES
from earthsci_integrator.schedule import (
    Control,
    CoupledNode,
    EveryNode,
    ImexPartition,
    LeafNode,
    MapNode,
    PrecisionRoles,
    SequenceNode,
    SolveNode,
    StepOptions,
    StrangNode,
    SubcycleNode,
    names_a_value,
    walk,
)
from earthsci_integrator.tableau import tableau
from earthsci_integrator.version import SPEC_VERSION

PLANS = Path(__file__).parents[2] / "tests" / "conformance" / "plans"
GOLDENS = sorted((PLANS / "fixtures").glob("*/*.golden"))
INVALID = json.loads((PLANS / "invalid" / "expected-errors.json").read_text())
TRANSPORT_AND_CHEMISTRY = PLANS / "fixtures" / "reseact_shaped" / "named.golden"


def golden_id(path):
    return f"{path.parent.name}/{path.stem}"


@pytest.fixture
def plan(tmp_path):
    """A copy of a golden plan, to be damaged."""
    return Path(shutil.copytree(TRANSPORT_AND_CHEMISTRY, tmp_path / "plan"))


def edit(directory, change):
    path = directory / "plan.json"
    raw = json.loads(path.read_text())
    change(raw)
    path.write_text(json.dumps(raw))


def raw_nodes(raw):
    """Yield the JSON objects of a schedule in tree order."""
    yield raw
    below = raw.get("sequence", raw.get("strang", ()))
    for child in (*below, *(raw[key] for key in ("subcycle", "every") if key in raw)):
        yield from raw_nodes(child)


@pytest.mark.parametrize("directory", GOLDENS, ids=golden_id)
def test_a_golden_plan_is_read(directory):
    files = load_plan_files(directory)
    raw = json.loads((directory / "plan.json").read_text())
    assert files.raw == raw
    assert files.tspan == (raw["time"]["start"], raw["time"]["end"])
    assert files.documents.keys() == raw["derived"].keys()
    for path, document in files.documents.items():
        assert document.path == path
        assert document.kind == raw["derived"][path]["kind"]
        assert document.operator == raw["derived"][path].get("operator")
        assert document.content == (directory / path).read_bytes()

    config = files.config
    assert config.model == raw["inputs"]["model"]["path"]
    assert config.step.dt == raw["step"].get("dt")
    assert list(config.step.hit) == raw["step"]["hit"]
    nodes = list(walk(config.schedule))
    expected = list(raw_nodes(raw["schedule"]))
    assert [node.id for node in nodes] == [node["id"] for node in expected]
    for node, given in zip(nodes, expected, strict=True):
        if isinstance(node, StepOptions):
            check_step_options(node, given)
            assert vars(config.precision[node.id]) == raw["precision"][node.id]
        if isinstance(node, LeafNode) and "partition" in raw:
            assert node.partition.shards == raw["partition"].get("shards", {}).get(node.id)


def check_step_options(node, given):
    assert list(node.operators) == given["coupled" if isinstance(node, CoupledNode) else "leaf"]
    assert (node.alg, node.dt) == (given["alg"], given.get("dt"))
    for key in ("reltol", "abstol", "dt_scope", "dt0", "dtmax", "maxiters", "controller"):
        default = getattr(Control(), key)
        assert getattr(node.control, key) == given["control"].get(key, default), key
    assert (node.linsolve is None) == ("linsolve" not in given)
    if node.linsolve is not None:
        ((kind, options),) = given["linsolve"].items()
        assert node.linsolve.kind == kind
        assert {key: getattr(node.linsolve, key) for key in options} == options


def test_there_are_golden_plans():
    # A moved directory must not turn the test above into no test.
    assert len(GOLDENS) > 100


@pytest.mark.parametrize("directory", GOLDENS, ids=golden_id)
def test_what_can_run_and_what_stops_the_rest(directory):
    config = load_plan_files(directory).config

    def runs(node):
        match node:
            case LeafNode():
                stages = node.domain.check_stages and tableau(node.alg).family != "rosenbrock"
                bounded = node.domain.nonnegative and stages
                named = names_a_value(node.control.abstol)
                scoped = node.is_adaptive and node.control.dt_scope != "global"
                solvable = node.linsolve is None or (
                    node.jacobian == "symbolic"
                    and not any(applies(node.linsolve) for _, applies in UNSUPPORTED_SOLVERS)
                )
                in_blocks = node.linsolve is not None and node.linsolve.kind == "block_lu"
                precisions = [PrecisionRoles()] + [PrecisionRoles(factors="f32")] * in_blocks
                precise = config.precision[node.id] in precisions
                return solvable and precise and not scoped and not bounded and not named
            case CoupledNode():
                return not names_a_value(node.control.abstol)
            case SequenceNode() | StrangNode() | MapNode():
                return True
            case SubcycleNode():
                tolerance = node.tolerance
                located = tolerance is not None and tolerance.locate
                named = tolerance is not None and names_a_value(tolerance.abstol)
                return not node.group and not located and not named
            case EveryNode():
                return node.hold == "none"
            case SolveNode():
                linsolve = node.method.linsolve
                return linsolve is None or linsolve.kind in SOLVE_LINSOLVES
            case _:
                return False

    stopped = [node.id for node in walk(config.schedule) if not runs(node)]
    if not stopped and not (config.output or config.restart):
        require_supported(config)
        return
    with pytest.raises(UnsupportedError) as error:
        require_supported(config)
    assert error.value.node == (stopped[0] if stopped else None)


def test_loading_refuses_a_plan_that_cannot_run_before_reading_its_documents():
    refused = 0
    for directory in GOLDENS:
        try:
            require_supported(load_plan_files(directory).config)
        except UnsupportedError as refusal:
            with pytest.raises(UnsupportedError) as error:
                load_plan(directory)
            assert error.value.construct == refusal.construct
            refused += 1
    assert 0 < refused < len(GOLDENS)


def first_document(plan):
    return sorted((plan / "derived").iterdir())[0]


@pytest.mark.parametrize("position", [0, -1])
def test_a_changed_byte_in_a_derived_document_is_refused(plan, position):
    document = first_document(plan)
    content = bytearray(document.read_bytes())
    content[position] ^= 1
    document.write_bytes(content)
    with pytest.raises(ConfigError, match=rf"derived/{document.name} has changed"):
        load_plan_files(plan)


def test_missing_and_unlisted_documents_are_refused(plan):
    document = first_document(plan)
    extra = plan / "derived" / "extra.rhs.esm"
    shutil.copy(document, extra)
    with pytest.raises(ConfigError, match=r"derived/extra\.rhs\.esm is not listed"):
        load_plan_files(plan)
    extra.unlink()
    load_plan_files(plan)
    document.unlink()
    with pytest.raises(ConfigError, match="cannot read"):
        load_plan_files(plan)


def test_another_version_of_the_specification_is_refused(plan):
    edit(plan, lambda raw: raw.update(esm_integrator="0.2.0"))
    with pytest.raises(ConfigError, match=r"version_unsupported.*0\.2\.0"):
        load_plan_files(plan)


def test_an_entry_that_is_not_known_is_refused_by_name(plan):
    edit(plan, lambda raw: raw.update(novelty={}))
    with pytest.raises(ConfigError, match=r"plan_entry_unknown: .*'novelty'"):
        load_plan_files(plan)
    edit(plan, lambda raw: raw.update(esm_integrator="0.2.0"))
    with pytest.raises(ConfigError, match="version_unsupported"):
        load_plan_files(plan)


def test_the_known_entries_are_those_of_the_schema():
    schema = PLANS.parents[2] / "spec" / "schemas" / "plan.schema.json"
    assert set(json.loads(schema.read_text())["properties"]) == KNOWN_ENTRIES


def test_a_plan_that_writes_gradients_by_data_is_refused(plan):
    stores = {"Wind": {"path": "Wind.zarr", "parameters": ["A.w"]}}
    entry = {"path": "/data/gradients", "time_units": "seconds since 1970-01-01", "stores": stores}
    edit(plan, lambda raw: raw.update(gradient_output=entry))
    load_plan_files(plan)
    with pytest.raises(UnsupportedError, match="gradient_output"):
        load_plan(plan)


def test_an_operator_evaluated_for_several_states_in_turn_is_refused(plan):
    """One state of its documents stands for each of the states (spec/plan.md §7.8)."""
    raw = json.loads((plan / "plan.json").read_text())
    name = min(raw["operators"])
    entry = {"state": "A_each.state", "states": ["A.x", "A.y"]}
    edit(plan, lambda raw: raw["operators"][name].update(applied=entry))
    load_plan_files(plan)
    with pytest.raises(UnsupportedError, match=rf"operators\.{name}\.applied"):
        load_plan(plan)


def test_an_empty_interval_is_refused(plan):
    edit(plan, lambda raw: raw["time"].update(end=raw["time"]["start"]))
    with pytest.raises(ConfigError, match="interval"):
        load_plan_files(plan)


def test_a_directory_without_a_readable_plan_is_refused(plan):
    for content, message in ((b"{", "not JSON"), (b"[]", "not a JSON object")):
        (plan / "plan.json").write_bytes(content)
        with pytest.raises(ConfigError, match=message):
            load_plan_files(plan)
    with pytest.raises(ConfigError, match="cannot read"):
        load_plan_files(plan / "nowhere")


@pytest.mark.parametrize("name", INVALID)
def test_a_plan_outside_its_schema_is_refused(tmp_path, name):
    path = tmp_path / "plan.json"
    shutil.copy(PLANS / "invalid" / name, path)
    raw = json.loads(path.read_text())
    if raw.get("esm_integrator", SPEC_VERSION) != SPEC_VERSION:
        with pytest.raises(ConfigError, match="version_unsupported"):
            load_plan_files(tmp_path)
        defect = schema_problem(raw, "plan")
        assert defect is not None
        assert defect.split(": ", 2)[1] == INVALID[name]["keyword"]
        return
    unknown = raw.keys() - KNOWN_ENTRIES
    message = "plan_entry_unknown" if unknown else r"plan\.json does not fit its schema"
    with pytest.raises(ConfigError, match=message):
        load_plan_files(tmp_path)


def test_both_backends_load_and_mean_the_same(plan):
    schedules = []
    for backend in ("host", "xla_step"):
        edit(plan, lambda raw, backend=backend: raw.update(backend=backend))
        config = load_plan_files(plan).config
        assert config.backend == backend
        schedules.append(config.schedule)
    assert schedules[0] == schedules[1]


def test_what_a_plan_records_beside_its_schedule(plan):
    sink = {
        "path": "/data/out.zarr",
        "group": "",
        "times": [1],
        "axes": {"lev": {"node": "lev", "length": 2, "values": [0.5, 1.5]}},
        "variables": {"A.x": {"node": "A.x", "axes": ["lev"], "units": "m"}},
    }

    def change(raw):
        leaf = next(node for node in raw_nodes(raw["schedule"]) if "leaf" in node)
        raw["output"] = {
            "times": [1],
            "stream_only": True,
            "time_units": "seconds since 1970-01-01T00:00:00Z",
            "sinks": [sink],
            "adjoint": {"functional": {"sum": "A.x", "over": "saveat"}, "wrt": ["u0"]},
        }
        raw["restart"] = {"path": "/data/restart", "times": [1], "from": "latest"}
        raw["partition"] = {
            "ranks": [1, 1],
            "tiles": [1, 1],
            "shards": {leaf["id"]: 4},
            "lanes": {leaf["id"]: 8},
        }
        # How a plan writes that every term is implicit.
        leaf["alg"] = "IMEXEuler"
        leaf["dt"] = 1
        leaf["imex"] = {"explicit": [], "implicit": leaf["leaf"]}

    edit(plan, change)
    config = load_plan_files(plan).config
    (stream,) = config.output.sinks
    assert (stream.path, stream.group, stream.times) == ("/data/out.zarr", "", (1,))
    assert (stream.axes["lev"].length, stream.axes["lev"].values) == (2, (0.5, 1.5))
    assert (stream.variables["A.x"].axes, stream.variables["A.x"].units) == (("lev",), "m")
    assert config.output.stream_only
    assert config.adjoint.functional.variable == "A.x"
    assert (config.restart.path, config.restart.start_from) == ("/data/restart", "latest")
    leaf = next(node for node in walk(config.schedule) if isinstance(node, LeafNode))
    assert (leaf.partition.shards, leaf.partition.lanes) == (4, 8)
    assert leaf.imex == ImexPartition((), leaf.operators)
