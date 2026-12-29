//! Plans of a recorded lift beside components with states of their own
//! (spec/plan.md §7.8): what the plan holds of the two sides, and what is
//! refused.

use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::error::codes;
use earthsci_integrator_planner::{plan, Options, PlanError, Planned};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

const GRID: [&str; 2] = ["x", "lev"];

fn eq(lhs: Value, rhs: Value) -> Value {
    json!({"lhs": lhs, "rhs": rhs})
}

fn d(x: &str) -> Value {
    json!({"op": "D", "args": [x], "wrt": "t"})
}

fn times(a: Value, b: Value) -> Value {
    json!({"op": "*", "args": [a, b]})
}

fn column() -> Value {
    let lev = |kind: &str| json!({"type": kind, "shape": ["lev"], "default": 1.0});
    json!({
        "esm": "2.6.0", "metadata": {"name": "Column"},
        "index_sets": {"lev": {"kind": "interval", "size": 3}},
        "models": {"Column": {
            "variables": {
                "a": lev("unknown"), "b": lev("unknown"), "T": lev("parameter"),
                "a_in": lev("parameter"), "a_set": {"type": "unknown", "shape": ["lev"]},
                "warm": {"type": "unknown", "shape": ["lev"]},
                "twice": {"type": "unknown", "shape": ["lev"]}
            },
            "equations": [
                eq(json!("a_set"), times(json!(1.0), json!("a_in"))),
                eq(json!("warm"), times(json!(2.0), json!("T"))),
                eq(json!("twice"), times(json!(2.0), json!("a"))),
                eq(d("a"), times(json!(-1.0), times(json!("T"), json!("a")))),
                eq(d("b"), times(json!("T"), json!("a")))
            ]
        }}
    })
}

fn host(size: usize) -> Value {
    let grid = |kind: &str| json!({"type": kind, "shape": GRID, "default": 1.0});
    let observed = json!({"type": "unknown", "shape": GRID});
    let map = |from: &str, to: &str| json!({"type": "variable_map", "from": from, "to": to, "transform": "param_to_var"});
    json!({
        "esm": "2.6.0", "metadata": {"name": "Host"},
        "index_sets": {"lev": {"kind": "interval", "size": 3}, "x": {"kind": "interval", "size": size}},
        "models": {
            "Column": {"ref": "./column.esm", "model": "Column", "lift_over": ["x"]},
            "Wind": {
                "variables": {
                    "Q": grid("unknown"), "T": grid("unknown"), "a_back": grid("parameter"),
                    "Q_out": observed, "Q_set": observed
                },
                "equations": [
                    eq(d("Q"), times(json!(-0.5), json!("Q"))),
                    eq(d("T"), times(json!(-0.25), json!("T"))),
                    eq(json!("Q_out"), times(json!(0.75), json!("Q"))),
                    eq(json!("Q_set"), times(json!(1.0), json!("a_back")))
                ]
            }
        },
        "coupling": [
            map("Wind.T", "Column.T"), map("Wind.Q", "Column.a_in"), map("Column.a", "Wind.a_back")
        ]
    })
}

fn leaf(op: &str) -> Value {
    json!({"leaf": op, "alg": "SSPRK33", "dt": 0.125})
}

/// `in` crosses the lift; `back` stays on the host's side.
fn run_config() -> Value {
    json!({
        "esm_integrator": "0.2.0", "model": "host.esm", "lifts": "recorded",
        "time": {"start": 0, "duration": 1},
        "axes": {"horizontal": ["x"], "vertical": "lev"},
        "operators": {
            "wind": {"select": {"components": ["Wind"]}},
            "chem": {"select": {"components": ["Column"]}},
            "in": {"map": {"Column.a": "Wind.Q_out"}},
            "back": {"map": {"Wind.Q": "Wind.Q_set"}}
        },
        "schedule": {"sequence": [leaf("wind"), {"map": "in"}, leaf("chem"), {"map": "back"}]},
        "step": {"dt": 0.25}
    })
}

fn try_plan(case: &str, host: &Value, rc: &Value) -> Result<Planned, PlanError> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("recorded-lift-host")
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

fn files(case: &str, host: &Value, rc: &Value) -> (Value, BTreeMap<String, Vec<u8>>) {
    let planned = try_plan(case, host, rc).unwrap_or_else(|e| panic!("{case}: {e}"));
    let files = planned.files().unwrap();
    (serde_json::from_slice(&files["plan.json"]).unwrap(), files)
}

#[test]
fn the_plan_gives_the_pieces_in_the_order_of_the_sequence() {
    let (plan, files) = files("pieces", &host(4), &run_config());
    let lift = &plan["lifts"][0];
    let first = "FrozenEval.frozen_1";
    assert_eq!(
        lift["pieces"],
        json!([
            {"of": "host", "children": [0, 1]},
            {"map": "in", "from": "host", "to": 0, "document": "derived/host.in.crossing.esm", "states": {"Column.a": first}},
            {"of": 0, "children": [0, 1]},
            {"of": "host", "children": [1, 2]}
        ])
    );
    assert_eq!(
        lift["outputs"],
        json!({"document": "derived/lift.1.outputs.esm", "variables": {"Column.a": first}})
    );
    assert_eq!(lift["inputs"]["evaluated"], "piece");
    // Each side has its own operators, and every document is a file.
    let names = |plan: &Value| -> Vec<String> {
        plan["operators"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect()
    };
    assert_eq!(names(&plan), ["chem"]);
    assert_eq!(names(&lift["host"]), ["back", "wind"]);
    for document in lift["host"]["derived"].as_object().unwrap().keys() {
        let file = document.replacen("derived/", "derived/host.", 1);
        assert!(files.contains_key(&file), "{file}");
    }
    for document in plan["derived"].as_object().unwrap().keys() {
        assert!(files.contains_key(document), "{document}");
    }
}

/// The cell's documents have no trace of the number of cells or of the host.
#[test]
fn the_cells_documents_do_not_depend_on_the_field() {
    let of_cell = |files: &BTreeMap<String, Vec<u8>>| -> BTreeMap<String, Vec<u8>> {
        let own = files
            .iter()
            .filter(|(n, _)| n.starts_with("derived/") && !n.starts_with("derived/host."));
        own.map(|(n, b)| (n.clone(), b.clone())).collect()
    };
    let small = of_cell(&files("size-1", &host(1), &run_config()).1);
    assert!(small.len() > 1);
    assert_eq!(of_cell(&files("size-9", &host(9), &run_config()).1), small);
}

/// One change to the document and the run config, with the pointer and part
/// of the message of its refusal.
type Refusal = (
    &'static str,
    fn(&mut Value, &mut Value),
    &'static str,
    &'static str,
);

#[test]
fn what_crosses_the_lift_otherwise_is_refused() {
    let cases: [Refusal; 8] = [
        (
            "root",
            |_, rc| {
                let sequence = rc["schedule"].clone();
                rc["schedule"] = json!({"subcycle": sequence, "n": 2});
            },
            "/schedule",
            "`sequence`",
        ),
        (
            "mixed-node",
            |_, rc| {
                rc["schedule"]["sequence"][0] = json!({"sequence": [leaf("wind"), leaf("chem")]});
                rc["schedule"]["sequence"].as_array_mut().unwrap().remove(2);
            },
            "/schedule/sequence/0",
            "the node",
        ),
        (
            "nested-map",
            |_, rc| {
                rc["schedule"]["sequence"][1] = json!({"sequence": [{"map": "in"}]});
            },
            "/schedule/sequence/1",
            "only as a node of the root sequence",
        ),
        (
            "mixed-operator",
            |_, rc| {
                rc["operators"]["chem"]["select"]["components"] = json!(["Column", "Wind"]);
            },
            "/operators/chem",
            "names both",
        ),
        (
            "mixed-map",
            |_, rc| {
                rc["operators"]["in"]["map"] =
                    json!({"Column.a": "Wind.Q_out", "Wind.Q": "Wind.Q_set"});
            },
            "/operators/in",
            "on both sides",
        ),
        (
            "map-bind-dt",
            |_, rc| {
                rc["operators"]["in"]["bind_dt"] = json!({"Column.a_in": "macro"});
            },
            "/operators/in/bind_dt",
            "binds no step size",
        ),
        (
            "start-reads-cell",
            |doc, _| {
                let ic = eq(
                    json!({"op": "ic", "args": ["Q"]}),
                    times(json!(1.0), json!("a_back")),
                );
                doc["models"]["Wind"]["equations"]
                    .as_array_mut()
                    .unwrap()
                    .push(ic);
            },
            "/model",
            "an initial value of a component that is not lifted",
        ),
        (
            "increment",
            |_, rc| {
                let sequence = &mut rc["schedule"]["sequence"];
                sequence[0]["id"] = json!("w");
                sequence[3] = leaf("wind");
                sequence[3]["uses_increment"] =
                    json!([{"from": "w", "states": {"Wind.a_back": "Wind.Q"}}]);
            },
            "/schedule/sequence/3/uses_increment",
            "is not kept",
        ),
    ];
    for (case, change, pointer, message) in cases {
        let (mut doc, mut rc) = (host(2), run_config());
        change(&mut doc, &mut rc);
        let e = match try_plan(case, &doc, &rc) {
            Ok(_) => panic!("{case}: planned"),
            Err(e) => e.to_string(),
        };
        for part in [codes::UNSUPPORTED_LIFT, pointer, message] {
            assert!(e.contains(part), "{case}: {e}: no {part:?}");
        }
    }
}

/// [`host`] with a transport on `_var` composed onto the column.
fn transported(size: usize) -> Value {
    let mut doc = host(size);
    let at = |i: Value| json!({"op": "index", "args": ["_var", i, "k"]});
    let west = json!({"op": "max", "args": [{"op": "-", "args": ["i", 1]}, 1]});
    doc["models"]["Transport"] = json!({
        "variables": {"u": {"type": "parameter", "default": 0.5}},
        "equations": [eq(d("_var"), json!({
            "op": "faq", "args": ["_var", "u"], "output_idx": ["i", "k"],
            "ranges": {"i": {"from": "x"}, "k": {"from": "lev"}},
            "expr": times(json!("u"), json!({"op": "-", "args": [at(west), at(json!("i"))]}))
        }))]
    });
    doc["coupling"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type": "operator_compose", "systems": ["Column", "Transport"]}));
    doc
}

fn transported_run_config() -> Value {
    let mut rc = run_config();
    rc["operators"]["transport"] = json!({"select": {"components": ["Transport"]}});
    rc["schedule"]["sequence"][0]["leaf"] = json!(["wind", "transport"]);
    rc
}

/// The host's plan has the states a component of it adds terms to, and the
/// cell's plan is the one without such terms.
#[test]
fn a_transport_shares_the_states_of_the_cell_with_the_host() {
    let (plan, files_with) = files("shared", &transported(4), &transported_run_config());
    let lift = &plan["lifts"][0];
    assert_eq!(lift["shared_states"], json!(["Column.a", "Column.b"]));
    // `Column.a` is a state of the host, so it is no value it is given.
    assert_eq!(lift["outputs"], Value::Null);
    let without = files("unshared", &host(4), &run_config());
    assert_eq!(without.0["lifts"][0]["shared_states"], Value::Null);
    for (name, bytes) in &without.1 {
        if name.starts_with("derived/") && !name.starts_with("derived/host.") {
            // The outputs document of the plan without a transport has no
            // counterpart.
            if name != "derived/lift.1.outputs.esm" {
                assert!(files_with[name] == *bytes, "{name}");
            }
        }
    }
}

/// An observed of the cell that reads the derivative of a state which the host
/// also advances has no value: the plan leaves it out while nothing reads it.
#[test]
fn an_unread_derivative_of_a_shared_state_is_left_out() {
    let mut cell = column();
    let model = &mut cell["models"]["Column"];
    model["variables"]["rate"] = json!({"type": "unknown", "shape": ["lev"]});
    let equations = model["equations"].as_array_mut().unwrap();
    equations.push(eq(json!("rate"), d("a")));
    let planned = |rc: &Value| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("recorded-lift-host/left-out");
        std::fs::create_dir_all(&dir).unwrap();
        for (name, v) in [
            ("column.esm", &cell),
            ("host.esm", &transported(4)),
            ("run.json", rc),
        ] {
            std::fs::write(dir.join(name), v.to_string()).unwrap();
        }
        plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
    };
    let files = planned(&transported_run_config()).unwrap().files().unwrap();
    for (name, bytes) in &files {
        assert!(
            !String::from_utf8_lossy(bytes).contains("Column.rate"),
            "{name}"
        );
    }
    let mut rc = transported_run_config();
    rc["operators"]["seen"] = json!({"map": {"Wind.Q": "Column.rate"}});
    let refusal = planned(&rc).map(|_| ()).unwrap_err().to_string();
    assert!(refusal.contains("unsupported_lift"), "{refusal}");
    assert!(
        refusal.contains("reads the derivative of a state"),
        "{refusal}"
    );
}

/// The operator model has one set of documents, for the state that stands for
/// the column's, and one operator of the run config with other terms too
/// becomes two.
#[test]
fn an_operator_model_on_the_placeholder_is_planned_once() {
    let mut rc = transported_run_config();
    rc["operators"]["wind"]["select"]["components"] = json!(["Wind", "Transport"]);
    rc["operators"].as_object_mut().unwrap().remove("transport");
    rc["schedule"]["sequence"][0]["leaf"] = json!("wind");
    let (plan, files) = files("held-once", &transported(4), &rc);
    let host = &plan["lifts"][0]["host"];
    let operators = host["operators"].as_object().unwrap();
    let names: Vec<_> = operators.keys().filter(|n| *n != "back").collect();
    assert_eq!(names, ["wind_1", "wind_2"]);
    let entry = &host["operators"]["wind_1"];
    let states = json!(["Column.a", "Column.b"]);
    assert_eq!(
        entry["applied"],
        json!({"state": "Column_each.state", "states": states})
    );
    assert_eq!(entry["writes"], states);
    assert_eq!(host["operators"]["wind_2"]["applied"], Value::Null);
    assert_eq!(
        host["schedule"]["sequence"][0]["leaf"],
        json!(["wind_1", "wind_2"])
    );
    let documents: Vec<_> = files.keys().filter(|f| f.contains("wind_1")).collect();
    assert_eq!(documents, ["derived/host.wind_1.rhs.esm"]);
}

#[test]
fn what_would_read_a_shared_state_as_it_moves_is_refused() {
    let cases: [Refusal; 6] = [
        (
            "shared-input",
            |doc, _| {
                doc["coupling"][0]["from"] = json!("Wind.from_a");
                let wind = &mut doc["models"]["Wind"];
                wind["variables"]["from_a"] = json!({"type": "unknown", "shape": GRID});
                wind["equations"]
                    .as_array_mut()
                    .unwrap()
                    .push(eq(json!("from_a"), times(json!(2.0), json!("a_back"))));
            },
            "/model",
            "follows Column.a, a state that the cells advance",
        ),
        (
            "both-parts",
            |_, rc| {
                rc["operators"]["chem"]["select"]["components"] = json!(["Column", "Transport"]);
            },
            "/operators/chem",
            "names both",
        ),
        (
            "owner-on-the-other-side",
            |doc, rc| {
                doc["models"]["Extra"] = json!({
                    "variables": {
                        "T": {"type": "parameter", "shape": GRID, "default": 0.0},
                        "x": {"type": "unknown", "shape": GRID}
                    },
                    "equations": [eq(json!("x"), times(json!(2.0), json!("T")))]
                });
                doc["coupling"].as_array_mut().unwrap().push(json!({
                    "type": "variable_map", "from": "Wind.T", "to": "Extra.T",
                    "transform": "param_to_var"
                }));
                rc["operators"]["chem"]["select"]["components"] = json!(["Column", "Extra"]);
            },
            "/operators/chem/select/components",
            "names Extra, a component on the other side",
        ),
        (
            "one-of-the-states",
            |_, rc| {
                rc["operators"]["transport"]["select"] = json!(
                    {"components": ["Transport"], "variables": ["Column.a"]}
                );
            },
            "/operators/transport",
            "names both",
        ),
        (
            "implicit-transport",
            |_, rc| {
                rc["schedule"]["sequence"][0]["alg"] = json!("Rosenbrock23");
            },
            "/operators/transport",
            "needs its Jacobian",
        ),
        (
            "column-onto-host",
            |doc, _| {
                doc["coupling"][3]["systems"] = json!(["Transport", "Column"]);
            },
            "/model",
            "in this order",
        ),
    ];
    for (case, change, pointer, message) in cases {
        let (mut doc, mut rc) = (transported(2), transported_run_config());
        change(&mut doc, &mut rc);
        let e = match try_plan(case, &doc, &rc) {
            Ok(_) => panic!("{case}: planned"),
            Err(e) => e.to_string(),
        };
        for part in [codes::UNSUPPORTED_LIFT, pointer, message] {
            assert!(e.contains(part), "{case}: {e}: no {part:?}");
        }
    }
}

/// Data that only an input of the cells reads is in the host's `forcing`, with
/// any default that fits its shape (spec/plan.md §7.8).
#[test]
fn data_that_only_the_cells_take_is_listed_for_the_run() {
    let fed = || {
        let mut doc = host(2);
        doc["data_sources"] = json!({"Field": {
            "kind": "grid", "source": {"url_template": "field_{date:%Y%m%d}.nc"},
            "temporal": {"start": "2016-01-01T00:00:00Z", "frequency": "PT1H",
                "file_period": "P1D", "records_per_file": 24, "time_variable": "time"}
        }});
        doc["domain"] = json!({"temporal": {"reference_time": "2016-01-01T00:00:00Z"}});
        let wind = &mut doc["models"]["Wind"];
        wind["variables"]["F"] = json!({"type": "parameter", "default": 0.0,
            "update": {"kind": "data", "source": "Field", "from": {"file_variable": "F"}}});
        wind["variables"]["seen"] = json!({"type": "unknown", "shape": GRID});
        let equations = wind["equations"].as_array_mut().unwrap();
        equations.push(eq(json!("seen"), times(json!("F"), json!("T"))));
        doc["coupling"][0]["from"] = json!("Wind.seen");
        doc
    };
    let mut rc = run_config();
    rc["step"]["hit"] = json!(["forcing_refresh"]);
    let (plan, _) = files("data", &fed(), &rc);
    let listed = &plan["lifts"][0]["host"]["forcing"];
    assert_eq!(listed.as_object().unwrap().len(), 1, "{listed}");
    assert_eq!(listed["Wind.F"]["cadence"], "discrete");
    let refused = |doc: &Value, rc: &Value| match try_plan("data-refused", doc, rc) {
        Ok(_) => panic!("planned"),
        Err(e) => e.to_string(),
    };
    let e = refused(&fed(), &run_config());
    assert!(e.contains(codes::FORCING_REFRESH_NOT_HIT), "{e}");
    let mut doc = fed();
    let f = doc["models"]["Wind"]["variables"]["F"]
        .as_object_mut()
        .unwrap();
    f.remove("default");
    let e = refused(&doc, &rc);
    assert!(e.contains(codes::FORCING_WITHOUT_SCALE), "{e}");
}

/// A state that the host shares with the cells has a start in the host's
/// documents, which build only with one.
#[test]
fn a_shared_state_without_a_start_has_one_in_the_documents_of_the_host() {
    let mut cell = column();
    let state = cell["models"]["Column"]["variables"]["a"].as_object_mut();
    state.unwrap().remove("default");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("recorded-lift-host/no-start");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, v) in [
        ("column.esm", &cell),
        ("host.esm", &transported(4)),
        ("run.json", &transported_run_config()),
    ] {
        std::fs::write(dir.join(name), v.to_string()).unwrap();
    }
    let planned = plan(&dir.join("run.json"), &Options::default(), &AstDiffBands);
    let files = planned.unwrap().files().unwrap();
    let mut hosts = 0;
    let of_host = |n: &str| n.starts_with("derived/host.") && n.ends_with(".esm");
    for (name, bytes) in files.iter().filter(|(n, _)| of_host(n)) {
        let doc: Value = serde_json::from_slice(bytes).unwrap();
        let a = &doc["models"]["Column"]["variables"]["a"];
        if a["type"] != "unknown" {
            continue;
        }
        hosts += 1;
        assert_eq!(a["default"], json!(0.0), "{name}");
        for (x, v) in doc["models"]["Column_each"]["variables"]
            .as_object()
            .into_iter()
            .flatten()
        {
            assert_eq!(v["default"], json!(0.0), "{name}: {x}");
        }
    }
    assert!(hosts > 0);
}

#[test]
fn keywords_and_ids_are_not_operator_references() {
    let mut rc = run_config();
    rc["operators"]["leaf"] = rc["operators"]
        .as_object_mut()
        .unwrap()
        .remove("wind")
        .unwrap();
    rc["schedule"]["sequence"][0] = leaf("leaf");
    rc["schedule"]["sequence"][2]["id"] = json!("in");
    files("keywords", &host(2), &rc);
}

/// Data that only the source of a map between the sides reads needs the
/// refresh times among the steps' ends, as in the written form (spec/plan.md
/// §7.3).
#[test]
fn data_that_only_a_map_between_the_sides_reads_needs_the_refresh_times() {
    let mut doc = host(2);
    doc["data_sources"] = json!({"Field": {
        "kind": "grid", "source": {"url_template": "field_{date:%Y%m%d}.nc"},
        "temporal": {"start": "2016-01-01T00:00:00Z", "frequency": "PT1H",
            "file_period": "P1D", "records_per_file": 24, "time_variable": "time"}
    }});
    doc["domain"] = json!({"temporal": {"reference_time": "2016-01-01T00:00:00Z"}});
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["F"] = json!({"type": "parameter", "default": 0.5,
        "update": {"kind": "data", "source": "Field", "from": {"file_variable": "F"}}});
    let equations = wind["equations"].as_array_mut().unwrap();
    let source = equations.iter_mut().find(|e| e["lhs"] == json!("Q_out"));
    let source = source.unwrap();
    source["rhs"] = times(json!("F"), source["rhs"].clone());
    for lifts in ["recorded", "written"] {
        let mut rc = run_config();
        rc["lifts"] = json!(lifts);
        let Err(e) = try_plan("refresh", &doc, &rc) else {
            panic!("{lifts}: planned")
        };
        let e = e.to_string();
        assert!(e.contains(codes::FORCING_REFRESH_NOT_HIT), "{lifts}: {e}");
        // Rule 9 precedes the refresh check (§7.3).
        let mut off_step = rc.clone();
        off_step["step"]["hit_multiples"] = json!(0.3);
        let Err(e) = try_plan("refresh-off-step", &doc, &off_step) else {
            panic!("{lifts}: planned")
        };
        let e = e.to_string();
        assert!(e.contains(codes::TSTOP_OFF_FIXED_STEP), "{lifts}: {e}");

        rc["step"]["hit"] = json!(["forcing_refresh"]);
        if lifts == "recorded" {
            let (plan, _) = files("refresh-hit", &doc, &rc);
            let listed = plan["lifts"][0]["host"]["forcing"].as_object().unwrap();
            assert!(listed.keys().eq(["Wind.F"]), "{listed:?}");
        }
    }
}
