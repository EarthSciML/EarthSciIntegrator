//! Plans of a recorded lift (spec/plan.md §7.8): the plan of one cell, which
//! is the plan of the component mounted alone, whatever the number of cells.

use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::error::codes;
use earthsci_integrator_planner::numeric::{Dofs, Forcing, Program};
use earthsci_integrator_planner::{plan, Options, PlanError, Planned};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn d(x: &str) -> Value {
    json!({"op": "D", "args": [x], "wrt": "t"})
}

fn op(name: &str, args: Value) -> Value {
    json!({"op": name, "args": args})
}

/// A column with two processes: an implicit one with an operator reference
/// and an observed that depends on parameters only, and mixing along `lev`.
fn column() -> Value {
    let read = |k: Value| op("index", json!(["T", k]));
    let below = json!({"op": "ifelse", "args": [
        op("==", json!(["k", 1])),
        read(json!("k")),
        read(op("max", json!([op("-", json!(["k", 1])), 1])))
    ]});
    let mixing = json!({
        "op": "faq", "args": ["T"], "output_idx": ["k"], "ranges": {"k": {"from": "lev"}},
        "expr": op("*", json!(["mix", op("-", json!([below, read(json!("k"))]))]))
    });
    json!({
        "esm": "2.6.0", "metadata": {"name": "Column"},
        "index_sets": {"lev": {"kind": "interval", "size": 3}},
        "models": {"Column": {
            "operators": {"loss": {"params": ["x", "k"], "body": op("*", json!([op("-", json!(["k"])), "x", "x"]))}},
            "variables": {
                "T": {"type": "unknown", "shape": ["lev"], "default": 1.0},
                "q": {"type": "unknown", "shape": ["lev"], "default": 0.5},
                "rate": {"type": "parameter", "default": 2.0},
                "flux": {"type": "parameter", "default": 0.25},
                "profile": {"type": "parameter", "shape": ["lev"], "default": 0.1},
                "mix": {"type": "parameter", "default": 0.125},
                "scaled": {"type": "unknown"}
            },
            "equations": [
                {"lhs": "scaled", "rhs": op("*", json!([op("exp", json!(["rate"])), 0.5]))},
                {"lhs": d("T"), "rhs": op("+", json!([
                    {"op": "apply_operator", "name": "loss", "args": [], "bindings": {"x": "T", "k": "scaled"}},
                    "flux"
                ]))},
                {"lhs": d("q"), "rhs": op("+", json!([mixing, "profile"]))}
            ]
        }}
    })
}

/// The column mounted, over `over` when that is not empty.
fn host(sizes: &[(&str, i64)], lifted: bool) -> Value {
    let mut sets = json!({"lev": {"kind": "interval", "size": 3}});
    let mut edge = json!({"ref": "./column.esm", "model": "Column"});
    if lifted {
        for (axis, size) in sizes {
            sets[axis] = json!({"kind": "interval", "size": size});
        }
        edge["lift_over"] = sizes.iter().map(|(a, _)| json!(a)).collect();
    }
    json!({"esm": "2.6.0", "metadata": {"name": "Host"}, "index_sets": sets, "models": {"Column": edge}})
}

/// `host` with a surface that supplies the column's `flux` per cell and its
/// `profile` once.
fn with_surface(mut host: Value) -> Value {
    host["models"]["Surface"] = json!({
        "variables": {
            "albedo": {"type": "parameter", "shape": ["x", "y"], "default": 0.25},
            "sun": {"type": "parameter", "default": 8.0},
            "absorbed": {"type": "unknown", "shape": ["x", "y"]},
            "shade": {"type": "parameter", "shape": ["lev"], "default": 0.75}
        },
        "equations": [{"lhs": "absorbed", "rhs": op("*", json!(["sun", op("-", json!([1.0, "albedo"]))]))}]
    });
    host["coupling"] = json!([
        {"type": "variable_map", "from": "Surface.absorbed", "to": "Column.flux", "transform": "param_to_var"},
        {"type": "variable_map", "from": "Surface.shade", "to": "Column.profile", "transform": "param_to_var"}
    ]);
    host
}

fn run_config(lifts: Option<&str>) -> Value {
    let mut rc = json!({
        "esm_integrator": "0.1.0", "model": "host.esm",
        "time": {"start": 0, "duration": 1},
        "axes": {"vertical": "lev"},
        "operators": {
            "chem": {"select": {"variables": "Column.T"}},
            "mixing": {"select": {"variables": "Column.q"}}
        },
        "schedule": {"sequence": [
            {"leaf": "chem", "alg": "Rodas4", "control": {"dt0": 0.01}},
            {"leaf": "mixing", "alg": "SSPRK33", "dt": 0.05}
        ]},
        "step": {"dt": 0.5}
    });
    if let Some(form) = lifts {
        rc["esm_integrator"] = json!("0.2.0");
        rc["lifts"] = json!(form);
    }
    rc
}

fn try_plan(case: &str, host: &Value, rc: &Value) -> Result<Planned, PlanError> {
    let dir: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("recorded-lift")
        .join(case);
    std::fs::create_dir_all(&dir).unwrap();
    for (name, v) in [
        ("column.esm", &column()),
        ("host.esm", host),
        ("run.json", rc),
    ] {
        std::fs::write(dir.join(name), serde_json::to_vec(v).unwrap()).unwrap();
    }
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
}

fn refusal(case: &str, host: &Value, rc: &Value) -> (String, String, String) {
    match try_plan(case, host, rc) {
        Err(PlanError::Refused(r)) => (r.code.to_string(), r.pointer, r.message),
        Err(e) => panic!("{case}: {e}"),
        Ok(_) => panic!("{case}: planned"),
    }
}

/// The plan directory's files but the report, `plan.json` without the parts
/// that name the inputs and the lift.
fn files(p: &Planned) -> (Value, BTreeMap<String, Vec<u8>>) {
    let mut files = p.files().unwrap();
    files.remove("plan.report.json");
    let mut json: Value = serde_json::from_slice(&files.remove("plan.json").unwrap()).unwrap();
    let top = json.as_object_mut().unwrap();
    for key in ["esm_integrator", "inputs", "lifts"] {
        top.remove(key);
    }
    (json, files)
}

const XY: [(&str, i64); 2] = [("x", 4), ("y", 2)];

/// The documents of the lifted column are the lone column's, byte for byte,
/// and 1, 8 and 64 cells differ in the entry `lifts` alone.
#[test]
fn a_lifted_column_has_the_lone_columns_plan() {
    let alone = files(&try_plan("alone", &host(&[], false), &run_config(None)).unwrap());
    assert!(!alone.1.is_empty());
    let mut sizes = Vec::new();
    for (cells, extents) in [
        (1, [("x", 1), ("y", 1)]),
        (8, XY),
        (64, [("x", 8), ("y", 8)]),
    ] {
        let p = try_plan(
            &format!("cells-{cells}"),
            &host(&extents, true),
            &run_config(Some("recorded")),
        )
        .unwrap();
        assert_eq!(files(&p), alone, "{cells} cells");
        let json = p.plan_json();
        assert_eq!(json["esm_integrator"], "0.2.0");
        assert_eq!(
            json["lifts"],
            json!([{
                "axes": extents.map(|(a, n)| json!({"index_set": a, "size": n})),
                "components": ["Column"]
            }])
        );
        sizes.push(p.plan_bytes().unwrap().len());
    }
    assert!(sizes.iter().all(|s| *s == sizes[0]), "{sizes:?}");
}

/// The written form stays what it was, with and without the key.
#[test]
fn the_written_form_is_the_default() {
    let model = host(&XY, true);
    let written = try_plan("written", &model, &run_config(Some("written"))).unwrap();
    let default = try_plan("default", &model, &run_config(None)).unwrap();
    assert_eq!(files(&written), files(&default));
    for p in [&written, &default] {
        assert_eq!(p.plan_json()["esm_integrator"], "0.1.0");
        assert!(p.plan_json().get("lifts").is_none());
    }
    assert_eq!(written.model.shapes["Column.T"], ["x", "y", "lev"]);
}

/// The inputs document holds each parameter another component supplies: per
/// cell of the lift, lift axes first, or once.
#[test]
fn the_inputs_document_gives_each_cells_parameters() {
    let mut model = with_surface(host(&XY, true));
    let vars = &mut model["models"]["Surface"]["variables"];
    vars["albedo"]["default"] = json!([[0.0, 0.5], [0.125, 0.625], [0.25, 0.75], [0.375, 0.875]]);
    vars["shade"]["default"] = json!([0.25, 0.5, 0.75]);
    let p = try_plan("inputs", &model, &run_config(Some("recorded"))).unwrap();
    let json = p.plan_json();
    assert_eq!(
        json["lifts"][0]["inputs"],
        json!({
            "document": "derived/lift.1.inputs.esm", "evaluated": "start",
            "parameters": {
                "Column.flux": {"per_cell": true, "value": "FrozenEval.frozen_1"},
                "Column.profile": {"per_cell": false, "value": "FrozenEval.frozen_2"}
            }
        })
    );
    assert_eq!(
        json["derived"]["derived/lift.1.inputs.esm"]["kind"],
        "lift_inputs"
    );
    // The other documents are those of the column that nothing supplies.
    let mut with = files(&p).1;
    let inputs = with.remove("derived/lift.1.inputs.esm").unwrap();
    assert_eq!(
        with,
        files(&try_plan("no-inputs", &host(&XY, true), &run_config(Some("recorded"))).unwrap()).1
    );

    let doc: Value = serde_json::from_slice(&inputs).unwrap();
    let dofs = Dofs::from_shapes([
        ("FrozenEval.frozen_1".to_string(), vec![4, 2]),
        ("FrozenEval.frozen_2".to_string(), vec![3]),
    ]);
    let program = Program::new(&doc, (0.0, 1.0), &dofs).unwrap();
    let values = program
        .eval(&dofs, &vec![0.0; dofs.n], 0.0, &Forcing::empty())
        .unwrap();
    assert_eq!(values, [8., 7., 6., 5., 4., 3., 2., 1., 0.25, 0.5, 0.75]);

    model["models"]["Surface"]["variables"]["shade"] = json!({
        "type":"parameter", "shape":["x","y","lev"],
        "default": [
            [[1,11,21],[5,15,25]], [[2,12,22],[6,16,26]],
            [[3,13,23],[7,17,27]], [[4,14,24],[8,18,28]]
        ]
    });
    let p = try_plan("cell-profile", &model, &run_config(Some("recorded"))).unwrap();
    assert_eq!(
        p.plan_json()["lifts"][0]["inputs"]["parameters"]["Column.profile"]["per_cell"],
        true
    );
    let doc: Value =
        serde_json::from_slice(&p.files().unwrap()["derived/lift.1.inputs.esm"]).unwrap();
    let dofs = Dofs::from_shapes([
        ("FrozenEval.frozen_1".to_string(), vec![4, 2]),
        ("FrozenEval.frozen_2".to_string(), vec![4, 2, 3]),
    ]);
    let program = Program::new(&doc, (0.0, 1.0), &dofs).unwrap();
    let values = program
        .eval(&dofs, &vec![0.0; dofs.n], 0.0, &Forcing::empty())
        .unwrap();
    assert_eq!(
        values,
        [
            8., 7., 6., 5., 4., 3., 2., 1., 1., 2., 3., 4., 5., 6., 7., 8., 11., 12., 13., 14.,
            15., 16., 17., 18., 21., 22., 23., 24., 25., 26., 27., 28.
        ]
    );
}

#[test]
fn every_indexed_definition_of_an_input_counts() {
    let mut model = with_surface(host(&XY, true));
    let surface = &mut model["models"]["Surface"];
    surface["variables"]["shade"] = json!({"type":"unknown","shape":["lev"]});
    surface["variables"]["first"] = json!({"type":"unknown"});
    surface["equations"].as_array_mut().unwrap().extend([
        json!({"lhs":"first","rhs":"sun"}),
        json!({"lhs":op("index",json!(["shade",1])),"rhs":"first"}),
        json!({"lhs":op("index",json!(["shade",2])),"rhs":2.0}),
        json!({"lhs":op("index",json!(["shade",3])),"rhs":3.0}),
    ]);
    let rc = run_config(Some("recorded"));
    let p = try_plan("indexed", &model, &rc).unwrap();
    let doc: Value =
        serde_json::from_slice(&p.files().unwrap()["derived/lift.1.inputs.esm"]).unwrap();
    assert!(doc["models"]["Surface"]["variables"]["first"].is_object());
    model["models"]["Surface"]["equations"][1]["rhs"] = json!("t");
    let (code, _, message) = refusal("indexed-time", &model, &rc);
    assert_eq!(code, codes::UNSUPPORTED_LIFT);
    assert!(message.contains("the time"), "{message}");
}

/// What a recorded lift does not take yet, each with its place.
#[test]
fn constructs_without_a_recorded_form_are_refused() {
    let lifted = host(&XY, true);
    let recorded = run_config(Some("recorded"));
    let check = |case: &str, host: &Value, rc: &Value, at: &str, says: &str| {
        let (code, got, message) = refusal(case, host, rc);
        assert_eq!(
            (code.as_str(), got.as_str()),
            (codes::UNSUPPORTED_LIFT, at),
            "{case}: {message}"
        );
        assert!(message.contains(says), "{case}: {message}");
    };

    check(
        "nothing-lifted",
        &host(&[], false),
        &recorded,
        "/lifts",
        "no component",
    );
    for (key, value) in [
        (
            "adjoint",
            json!({"functional": {"mean": "Column.T", "over": "time"}, "wrt": ["u0"]}),
        ),
        ("backend", json!("xla_step")),
        (
            "output",
            json!({"sinks": [{"path": "out.zarr"}], "saveat": 0.5}),
        ),
        ("restart", json!({"path": "restart"})),
    ] {
        let mut rc = recorded.clone();
        rc[key] = value;
        check(key, &lifted, &rc, &format!("/{key}"), "");
    }
    let mut rc = recorded.clone();
    rc["step"] = json!({"limits": ["Column.scaled"]});
    check(
        "limits",
        &lifted,
        &rc,
        "/step/limits",
        "smallest over the whole field",
    );

    let mut two = lifted.clone();
    two["models"]["Other"] =
        json!({"ref": "./column.esm", "model": "Column", "lift_over": ["y", "x"]});
    check("two-lifts", &two, &recorded, "/model", "different axes");

    let mut states = with_surface(lifted.clone());
    states["models"]["Surface"]["variables"]["snow"] = json!({"type": "unknown", "default": 1.0});
    states["models"]["Surface"]["equations"]
        .as_array_mut()
        .unwrap()
        .push(json!({"lhs": d("snow"), "rhs": -1.0}));
    check("host-state", &states, &recorded, "/model", "Surface.snow");

    let mut time = with_surface(lifted.clone());
    time["models"]["Surface"]["equations"][0]["rhs"] = op("*", json!(["t", "albedo"]));
    check("time", &time, &recorded, "/model", "reads t");

    // Fed by data: what the host supplies, or a parameter of the cell itself.
    let sources = json!({"Sky": {"kind": "static", "source": {"url_template": "sky.nc"}, "metadata": {"esio_format": "netcdf"}}});
    let fed = json!({"kind": "data", "source": "Sky", "from": {"file_variable": "S"}});
    let mut supplied = with_surface(lifted.clone());
    supplied["data_sources"] = sources.clone();
    supplied["models"]["Surface"]["variables"]["sun"]["update"] = fed.clone();
    check(
        "fed-host",
        &supplied,
        &recorded,
        "/model",
        "Surface.sun, a parameter fed by data",
    );
    let mut own = column();
    own["data_sources"] = sources.clone();
    own["models"]["Column"]["variables"]["flux"]["update"] = fed;
    let mut lifted_own = lifted.clone();
    lifted_own["data_sources"] = sources;
    lifted_own["models"]["Column"]["ref"] = json!("./fed.esm");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("recorded-lift/fed-cell");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("fed.esm"), serde_json::to_vec(&own).unwrap()).unwrap();
    check(
        "fed-cell",
        &lifted_own,
        &recorded,
        "/model",
        "Column.flux is fed by data",
    );

    let mut bound = recorded.clone();
    bound["schedule"]["sequence"][1]["bind_dt"] = json!({"Column.flux": "leaf"});
    check(
        "bound",
        &with_surface(lifted.clone()),
        &bound,
        "/model",
        "sets it too",
    );

    let mut composed = lifted.clone();
    composed["models"]["Extra"] = json!({
        "variables": {"T": {"type": "unknown", "shape": ["lev"], "default": 1.0}},
        "equations": [{"lhs": d("T"), "rhs": -0.5}]
    });
    composed["coupling"] = json!([{"type": "operator_compose", "systems": ["Column", "Extra"]}]);
    check(
        "composed",
        &composed,
        &recorded,
        "/model",
        "operator_compose",
    );
}

/// The key and the version go together.
#[test]
fn the_key_needs_its_version() {
    let lifted = host(&XY, true);
    let mut old = run_config(Some("recorded"));
    old["esm_integrator"] = json!("0.1.0");
    let mut without = run_config(None);
    without["esm_integrator"] = json!("0.2.0");
    for (case, rc) in [("old-version", old), ("no-key", without)] {
        assert_eq!(
            refusal(case, &lifted, &rc).0,
            codes::RUN_CONFIG_INVALID,
            "{case}"
        );
    }
    let mut later = run_config(Some("recorded"));
    later["esm_integrator"] = json!("0.3.0");
    assert_eq!(
        refusal("later-version", &lifted, &later).0,
        codes::VERSION_UNSUPPORTED
    );
}
