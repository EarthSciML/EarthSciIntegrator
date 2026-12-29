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
                "warm": {"type": "unknown", "shape": ["lev"]}
            },
            "equations": [
                eq(json!("a_set"), times(json!(1.0), json!("a_in"))),
                eq(json!("warm"), times(json!(2.0), json!("T"))),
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

/// The host reads `Column.warm`, which follows the parameter `Wind.h`.
fn reads_a_parameter_of_the_host() -> Value {
    let mut doc = host(2);
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["h"] = json!({"type": "parameter", "default": 3.0});
    wind["variables"]["h_of"] = json!({"type": "unknown", "shape": GRID});
    let field = json!({
        "op": "faq", "args": [], "output_idx": ["i", "k"], "expr": "h",
        "ranges": {"i": {"from": "x"}, "k": {"from": "lev"}}
    });
    let equations = wind["equations"].as_array_mut().unwrap();
    equations.push(eq(json!("h_of"), field));
    equations.push(eq(d("s"), times(json!(-1.0), json!("s"))));
    equations.push(eq(json!("s_out"), times(json!(2.0), json!("s"))));
    wind["variables"]["s"] = json!({"type": "unknown", "default": 1.0});
    wind["variables"]["s_out"] = json!({"type": "unknown"});
    doc["coupling"][0]["from"] = json!("Wind.h_of");
    doc["coupling"][2]["from"] = json!("Column.warm");
    doc
}

/// Makes the host set `Wind.h` in a run config.
type SetIn = fn(&mut Value, Value);

/// The value is taken once, so a node of the host that sets the parameter
/// would not see it with the value it sets.
#[test]
fn a_value_of_the_cells_with_a_parameter_that_a_node_sets_is_refused() {
    let doc = reads_a_parameter_of_the_host();
    files("own-value", &doc, &run_config());
    let set = json!({"Wind.h": "node"});
    let cases: [(&str, SetIn); 7] = [
        ("node", |rc, set| {
            rc["schedule"]["sequence"][0]["bind_dt"] = set;
        }),
        ("nested-node", |rc, set| {
            let mut wind = leaf("wind");
            wind["bind_dt"] = set;
            rc["schedule"]["sequence"][0] = json!({"subcycle": wind, "n": 2});
        }),
        ("operator", |rc, set| {
            rc["operators"]["wind"]["bind_dt"] = set;
        }),
        ("map-operator", |rc, set| {
            rc["operators"]["back"]["bind_dt"] = set;
        }),
        ("map-target", |rc, _| {
            rc["operators"]["back"]["map"]["Wind.h"] = json!("Wind.s_out");
        }),
        ("uses-increment", |rc, _| {
            let sequence = rc["schedule"]["sequence"].as_array_mut().unwrap();
            sequence[0]["id"] = json!("w");
            let mut wind = leaf("wind");
            wind["uses_increment"] = json!([{"from": "w", "states": {"Wind.h": "Wind.s"}}]);
            sequence.insert(1, wind);
        }),
        ("scale-param", |rc, _| {
            rc["schedule"]["sequence"][0] = json!({
                "solve": "wind", "unknowns": ["Wind.s"],
                "method": {
                    "newton": {}, "converged": {"residual": 1e-12}, "maxiter": 10,
                    "recover": [{"scale_param": "Wind.h", "by": 2}]
                }
            });
        }),
    ];
    for (case, change) in cases {
        let mut rc = run_config();
        change(&mut rc, set.clone());
        let Err(e) = try_plan(case, &doc, &rc) else {
            panic!("{case}: planned")
        };
        let e = e.to_string();
        for part in [
            codes::UNSUPPORTED_LIFT,
            "\"/model\"",
            "Column.warm",
            "the parameter Wind.h",
        ] {
            assert!(e.contains(part), "{case}: {e}: no {part:?}");
        }
    }
}

/// `system` with the equations `equations`, composed onto the column.
fn compose(doc: &mut Value, system: &str, variables: Value, equations: Value) {
    doc["models"][system] = json!({"variables": variables, "equations": equations});
    let coupling = doc["coupling"].as_array_mut().unwrap();
    coupling.push(json!({"type": "operator_compose", "systems": ["Column", system]}));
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
    let cases: [Refusal; 12] = [
        (
            "operator-on-every-state",
            |doc, _| {
                let sink = times(json!(-0.1), json!("_var"));
                compose(doc, "Sink", json!({}), json!([eq(d("_var"), sink)]));
            },
            "/model",
            "Sink, composed onto the states of Column",
        ),
        (
            "operator-on-one-state",
            |doc, _| {
                let state = json!({"a": {"type": "unknown", "shape": GRID, "default": 1.0}});
                let sink = times(json!(-0.1), json!("a"));
                compose(doc, "Sink", state, json!([eq(d("a"), sink)]));
                let coupling = doc["coupling"].as_array_mut().unwrap();
                coupling.last_mut().unwrap()["translate"] = json!({"Column.a": "Sink.a"});
            },
            "/model",
            "the equation of Column.a",
        ),
        (
            "start-of-a-cell",
            |doc, _| {
                let ic = json!({"op": "ic", "args": ["Column.b"]});
                let equations = doc["models"]["Wind"]["equations"].as_array_mut();
                equations.unwrap().push(eq(ic, json!(0.5)));
            },
            "/model",
            "gives Column.b, a state of a lifted component, its start value",
        ),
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
            "moving-output",
            |doc, _| {
                doc["coupling"][2]["from"] = json!("Column.warm");
            },
            "/model",
            "follows the state Wind.T",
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
