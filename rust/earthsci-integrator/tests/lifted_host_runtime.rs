//! A recorded lift beside components with states of their own
//! (spec/plan.md §7.8): the run has the values of the same document planned
//! with the lift written into its equations.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lifted::{load_lifted_plan_files, LiftedSpec};
use earthsci_integrator::planned::load_plan_files;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

fn op(name: &str, args: Value) -> Value {
    json!({"op": name, "args": args})
}

fn d(x: &str) -> Value {
    json!({"op": "D", "args": [x], "wrt": "t"})
}

fn over(sets: &[&str], args: &[&str], expr: Value) -> Value {
    let index = |set: &str| match set {
        "x" => "i",
        "y" => "j",
        _ => "k",
    };
    let loops: Vec<&str> = sets.iter().map(|s| index(s)).collect();
    let ranges: serde_json::Map<_, _> = sets
        .iter()
        .map(|s| (index(s).to_string(), json!({"from": s})))
        .collect();
    json!({"op": "faq", "args": args, "output_idx": loops, "ranges": ranges, "expr": expr})
}

/// One column: `a` decays at the rate `T`, held by the wind component, and
/// `b` gains it; `a` and `b` mix along `lev`.
fn column() -> Value {
    let at = |x: &str, k: Value| op("index", json!([x, k]));
    let below = |x: &str| {
        let k = op("max", json!([op("-", json!(["k", 1])), 1]));
        op("-", json!([at(x, k), at(x, json!("k"))]))
    };
    let loss = op("*", json!([at("T", json!("k")), at("a", json!("k"))]));
    let state = json!({"type": "unknown", "shape": ["lev"], "default": 1.0});
    let input = json!({"type": "parameter", "shape": ["lev"], "default": 1.0});
    let observed = json!({"type": "unknown", "shape": ["lev"]});
    json!({
        "esm": "2.6.0", "metadata": {"name": "Column"},
        "index_sets": {"lev": {"kind": "interval", "size": 3}},
        "models": {"Column": {
            "variables": {
                "a": state, "b": state, "T": input, "a_in": input,
                "a_set": observed, "a_out": observed
            },
            "equations": [
                {"lhs": "a_set", "rhs": op("*", json!([1.0, "a_in"]))},
                {"lhs": "a_out", "rhs": op("+", json!(["a", op("*", json!([0.25, "b"]))]))},
                {"lhs": d("a"), "rhs": over(&["lev"], &["a", "T"], op("-", json!([below("a"), loss])))},
                {"lhs": d("b"), "rhs": over(&["lev"], &["a", "b", "T"], op("+", json!([below("b"), loss])))}
            ]
        }}
    })
}

/// The column over `x` and `y`, and a wind that carries `Q` and `T` along
/// `x`: each column takes its rate from `T` and its `a` from `Q`, and gives
/// `Q` back.
fn host(nx: usize, ny: usize) -> Value {
    let grid = ["x", "y", "lev"];
    let upwind = |x: &str| {
        let west = op("max", json!([op("-", json!(["i", 1])), 1]));
        over(
            &grid,
            &[x],
            op(
                "-",
                json!([
                    op("index", json!([x, west, "j", "k"])),
                    op("index", json!([x, "i", "j", "k"]))
                ]),
            ),
        )
    };
    let start = |a: f64, b: f64| {
        let term = |c: f64, i: &str| op("*", json!([c, i]));
        over(
            &grid,
            &[],
            op(
                "+",
                json!([0.5, term(a, "i"), term(b, "j"), term(0.125, "k")]),
            ),
        )
    };
    let ic = |x: &str, v: Value| json!({"lhs": {"op": "ic", "args": [x]}, "rhs": v});
    let map = |from: &str, to: &str| json!({"type": "variable_map", "from": from, "to": to, "transform": "param_to_var"});
    json!({
        "esm": "2.6.0", "metadata": {"name": "Host"},
        "index_sets": {
            "lev": {"kind": "interval", "size": 3},
            "x": {"kind": "interval", "size": nx}, "y": {"kind": "interval", "size": ny}
        },
        "models": {
            "Column": {"ref": "./column.esm", "model": "Column", "lift_over": ["x", "y"]},
            "Wind": {
                "variables": {
                    "Q": {"type": "unknown", "shape": grid, "default": 1.0},
                    "T": {"type": "unknown", "shape": grid, "default": 1.0},
                    "a_back": {"type": "parameter", "shape": grid, "default": 0.0},
                    "Q_out": {"type": "unknown", "shape": grid},
                    "Q_set": {"type": "unknown", "shape": grid}
                },
                "equations": [
                    {"lhs": d("Q"), "rhs": upwind("Q")},
                    {"lhs": d("T"), "rhs": upwind("T")},
                    {"lhs": "Q_out", "rhs": op("*", json!([0.75, "Q"]))},
                    {"lhs": "Q_set", "rhs": op("*", json!([1.0, "a_back"]))},
                    ic("Q", start(0.3, 0.7)),
                    ic("T", start(0.2, 0.1))
                ]
            }
        },
        "coupling": [
            map("Wind.T", "Column.T"), map("Wind.Q", "Column.a_in"), map("Column.a", "Wind.a_back")
        ]
    })
}

/// How the values cross: by `variable_map`, a map on each side reading what
/// the coupling supplies, or by maps from one side to the other.
#[derive(Clone, Copy, Debug)]
enum By {
    Coupling,
    Maps,
}

fn leaf(op: &str, dt: f64) -> Value {
    json!({"leaf": op, "alg": "SSPRK33", "dt": dt})
}

fn run_config(by: By, recorded: bool) -> Value {
    let (into, back) = match by {
        By::Coupling => (
            json!({"Column.a": "Column.a_set"}),
            json!({"Wind.Q": "Wind.Q_set"}),
        ),
        By::Maps => (
            json!({"Column.a": "Wind.Q_out"}),
            json!({"Wind.Q": "Column.a_out"}),
        ),
    };
    let mut rc = json!({
        "esm_integrator": "0.1.0", "model": "host.esm",
        "time": {"start": 0, "duration": 1},
        "axes": {"horizontal": ["x", "y"], "vertical": "lev"},
        "operators": {
            "transport": {"select": {"components": ["Wind"]}},
            "chem": {"select": {"components": ["Column"]}},
            "in": {"map": into}, "back": {"map": back}
        },
        // Two pieces of the column in a step, the second between two maps.
        "schedule": {"sequence": [
            leaf("transport", 0.125),
            {"map": "in"},
            {"subcycle": leaf("chem", 0.05), "n": 2},
            {"map": "back"}
        ]},
        "step": {"dt": 0.25}
    });
    if recorded {
        rc["esm_integrator"] = json!("0.2.0");
        rc["lifts"] = json!("recorded");
    }
    rc
}

fn planned_of(
    case: &str,
    column: &Value,
    host: &Value,
    rc: &Value,
) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("lifted-host")
        .join(case);
    std::fs::create_dir_all(&dir).unwrap();
    for (name, v) in [("column.esm", column), ("host.esm", host), ("run.json", rc)] {
        std::fs::write(dir.join(name), serde_json::to_vec(v).unwrap()).unwrap();
    }
    let planned = plan(&dir.join("run.json"), &Options::default(), &AstDiffBands);
    Ok(planned.map_err(|e| e.to_string())?.files().unwrap())
}

const SAVE: [f64; 2] = [0.5, 1.0];

type States = BTreeMap<String, Vec<Vec<f64>>>;

fn written(files: &BTreeMap<String, Vec<u8>>) -> States {
    let plan = load_plan_files::<f64>(files).unwrap();
    let dofs = plan.state_dofs.clone();
    let spec =
        RunSpec::with_problem(plan.problem, &plan.run_config, plan.tspan, Some(&SAVE)).unwrap();
    let run = spec.forward(&spec.problem.u0, &spec.problem.p).unwrap();
    let states = earthsci_integrator::serve::states_json(&dofs, &run.outputs);
    serde_json::from_value(states["states"].clone()).unwrap()
}

fn recorded(spec: &LiftedSpec<f64>) -> States {
    let run = spec.forward().unwrap();
    assert_eq!(run.outputs.len(), 3);
    serde_json::from_value(spec.run_json(&run)["states"].clone()).unwrap()
}

fn compare(case: &str, host: &Value, rc: impl Fn(bool) -> Value) {
    compare_of(case, &column(), host, rc);
}

fn compare_of(case: &str, column: &Value, host: &Value, rc: impl Fn(bool) -> Value) {
    let want = written(&planned_of(&format!("{case}-written"), column, host, &rc(false)).unwrap());
    let files = planned_of(&format!("{case}-recorded"), column, host, &rc(true)).unwrap();
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let mut spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
    for chunk in [1, 3, spec.cells()] {
        spec.set_chunk(chunk);
        let got = recorded(&spec);
        assert_eq!(
            got.keys().collect::<Vec<_>>(),
            want.keys().collect::<Vec<_>>()
        );
        for (name, want) in &want {
            let bits = |v: &Vec<Vec<f64>>| -> Vec<Vec<u64>> {
                v.iter()
                    .map(|u| u.iter().map(|x| x.to_bits()).collect())
                    .collect()
            };
            assert_eq!(
                bits(&got[name]),
                bits(want),
                "{case}: {name}, {chunk} cells at a time"
            );
        }
    }
}

#[test]
fn a_lift_beside_a_host_has_the_bits_of_the_written_form() {
    for by in [By::Coupling, By::Maps] {
        for (nx, ny) in [(2, 1), (4, 3), (7, 5)] {
            let case = format!("{by:?}-{nx}x{ny}");
            compare(&case, &host(nx, ny), |recorded| run_config(by, recorded));
        }
    }
}

/// A column with two observeds that several of its leaves read: `k` of the
/// temperature `T` alone, which the host changes, and `s` of the states `a`
/// and `h`, which a map from the host sets between two pieces of the column.
fn shared_column() -> Value {
    let state = json!({"type": "unknown", "shape": ["lev"], "default": 1.0});
    let observed = json!({"type": "unknown", "shape": ["lev"]});
    let minus = |x: &str| op("-", json!([x]));
    json!({
        "esm": "2.6.0", "metadata": {"name": "Column"},
        "index_sets": {"lev": {"kind": "interval", "size": 3}},
        "models": {"Column": {
            "variables": {
                "a": state, "b": state, "c": state, "e": state, "f": state,
                "T": {"type": "parameter", "shape": ["lev"], "default": 1.0},
                "h": state, "k": observed, "s": observed,
                "gain": {"type": "parameter", "shape": ["lev"], "default": 0.0}
            },
            "equations": [
                {"lhs": "k", "rhs": op("exp", json!([minus("T")]))},
                {"lhs": "s", "rhs": op("*", json!(["h", op("exp", json!([minus("a")]))]))},
                {"lhs": d("h"), "rhs": 0.0},
                {"lhs": d("a"), "rhs": op("-", json!([op("*", json!(["k", "a"]))]))},
                {"lhs": d("b"), "rhs": op("+", json!([op("-", json!(["s", "b"])), "gain"]))},
                {"lhs": d("c"), "rhs": op("*", json!(["s", "k"]))},
                {"lhs": d("e"), "rhs": op("-", json!(["s", op("*", json!(["k", "e"]))]))},
                {"lhs": d("f"), "rhs": op("*", json!(["s", "f"]))}
            ]
        }}
    })
}

/// The wind of [`host`] over that column. Without `wind` every cell of the
/// host is by itself, and `x` starts at `first`.
fn shared_host(nx: usize, first: usize, wind: bool) -> Value {
    let mut doc = host(nx, 1);
    let keep = |c: &Value| c["to"] == "Column.T";
    let maps = doc["coupling"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| keep(c));
    doc["coupling"] = maps.cloned().collect();
    let model = &mut doc["models"]["Wind"];
    for x in ["a_back", "Q_out", "Q_set"] {
        model["variables"].as_object_mut().unwrap().remove(x);
    }
    model["variables"]["T_out"] = json!({"type": "unknown", "shape": ["x", "y", "lev"]});
    let equations = model["equations"].as_array_mut().unwrap();
    equations.retain(|e| e["lhs"] != "Q_out" && e["lhs"] != "Q_set");
    if !wind {
        for (e, x) in equations.iter_mut().zip(["Q", "T"]) {
            e["rhs"] = op("*", json!([-0.5, x]));
        }
        for e in &mut equations[2..] {
            let rhs = e["rhs"].to_string().replace(
                "\"i\"]",
                &format!("{{\"op\":\"+\",\"args\":[\"i\",{first}]}}]"),
            );
            e["rhs"] = serde_json::from_str(&rhs).unwrap();
            e["rhs"]["output_idx"][0] = json!("i");
        }
    }
    equations.push(json!({"lhs": "T_out", "rhs": op("*", json!([0.5, "T"]))}));
    doc
}

/// A leaf whose cells share one step size: only such a leaf reads values that
/// are handed on (spec/plan.md §6.14).
fn whole(op: &str) -> Value {
    let mut node = leaf(op, 0.125);
    node["control"] = json!({"dt_scope": "global"});
    node
}

/// The column's leaves on both sides of the host's, in two pieces.
fn shared_run_config(recorded: bool, b: Value) -> Value {
    let mut rc = run_config(By::Coupling, recorded);
    let of = |x: &str| json!({"select": {"variables": format!("Column.{x}")}});
    rc["operators"] = json!({
        "transport": {"select": {"components": ["Wind"]}},
        "da": {"select": {"variables": ["Column.a", "Column.h"]}}, "in": {"map": {"Column.h": "Wind.T_out"}}, "db": of("b"), "dc": of("c"), "de": of("e"), "df": of("f")
    });
    let mut e = b.clone();
    e["leaf"] = json!("de");
    rc["schedule"]["sequence"] = json!([
        whole("da"),
        b,
        whole("dc"),
        leaf("transport", 0.125),
        {"map": "in"},
        e,
        whole("df")
    ]);
    rc
}

fn spans(files: &BTreeMap<String, Vec<u8>>) -> Vec<(u64, u64)> {
    let plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
    let spans = plan["handed"].as_array().into_iter().flatten();
    spans
        .map(|s| (s["from"].as_u64().unwrap(), s["to"].as_u64().unwrap()))
        .collect()
}

/// Values the column hands on from leaf to leaf are evaluated again after the
/// host ran, and so are those it keeps while its parameters are the same.
#[test]
fn a_value_is_not_kept_while_the_host_runs() {
    let b = whole("db");
    compare_of(
        "shared",
        &shared_column(),
        &shared_host(4, 0, true),
        |recorded| shared_run_config(recorded, b.clone()),
    );
    let rc = shared_run_config(true, b);
    let files = planned_of("shared", &shared_column(), &shared_host(4, 0, true), &rc).unwrap();
    let spans = spans(&files);
    assert!(!spans.is_empty());
    assert!(
        spans.iter().all(|&(from, to)| !(from < 3 && 3 <= to)),
        "{spans:?}"
    );
}

/// Each cell takes its own adaptive steps, on both sides of the host's leaf:
/// it has the bits of a field of that cell alone.
#[test]
fn an_adaptive_cell_beside_a_host_has_the_bits_of_the_cell_alone() {
    let run = |case: &str, nx: usize, first: usize| -> (States, u64) {
        let b = json!({"leaf": "db", "alg": "Rodas4", "control": {"dt0": 0.01, "abstol": 1e-8, "reltol": 1e-8}});
        let rc = shared_run_config(true, b);
        let files =
            planned_of(case, &shared_column(), &shared_host(nx, first, false), &rc).unwrap();
        let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
        let mut spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
        spec.set_chunk(2);
        let run = spec.forward().unwrap();
        (recorded(&spec), run.accepted)
    };
    let (all, _) = run("adaptive", 5, 0);
    let mut steps = std::collections::BTreeSet::new();
    for c in 0..5 {
        let (one, accepted) = run(&format!("adaptive-{c}"), 1, c);
        steps.insert(accepted);
        for (name, one) in &one {
            for (all, one) in all[name].iter().zip(one) {
                let own: Vec<f64> = all.iter().copied().skip(c).step_by(5).collect();
                assert_eq!(&own, one, "{name} of the cell {c}");
            }
        }
    }
    assert!(steps.len() > 1, "the cells' steps differ: {steps:?}");
}

/// A plan whose pieces cut a span of handed-on values, or part a node from
/// the increment it reads, is refused when it is loaded.
#[test]
fn a_cut_through_what_children_share_is_refused_at_load() {
    let field = shared_host(2, 0, true);
    let b = whole("db");
    let mut increment = shared_run_config(true, b.clone());
    increment["passes"] = json!({"handed_observeds": false});
    let sequence = &mut increment["schedule"]["sequence"];
    sequence[0]["id"] = json!("first");
    sequence[1]["uses_increment"] =
        json!([{"from": "first", "states": {"Column.gain": "Column.a"}}]);
    let cases = [
        ("span", shared_run_config(true, b), 2, "handed: the span of"),
        ("increment", increment, 1, "reads the increment of"),
    ];
    for (case, rc, cut, message) in cases {
        let mut files = planned_of(case, &shared_column(), &field, &rc).unwrap();
        let load = |files: &BTreeMap<String, Vec<u8>>| {
            let plan = load_lifted_plan_files::<f64>(files, &DataOptions::default());
            plan.and_then(|p| LiftedSpec::new(p, None)).map(|_| ())
        };
        load(&files).unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let mut plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
        let pieces = plan["lifts"][0]["pieces"].as_array_mut().unwrap();
        assert_eq!(pieces[0], json!({"of": 0, "children": [0, 3]}));
        pieces[0] = json!({"of": 0, "children": [0, cut]});
        pieces.insert(1, json!({"of": 0, "children": [cut, 3]}));
        files.insert("plan.json".into(), serde_json::to_vec(&plan).unwrap());
        let e = format!("{:?}", load(&files).unwrap_err());
        assert!(e.contains(message), "{case}: {e}");
    }
}

/// Nodes that fire every second or third macro step, on both sides.
#[test]
fn every_nodes_on_both_sides_have_the_bits_of_the_written_form() {
    compare("every", &host(4, 3), |recorded| {
        let mut rc = run_config(By::Coupling, recorded);
        rc["operators"]["transport"] = json!({"select": {"variables": ["Wind.Q"]}});
        rc["operators"]["warm"] = json!({"select": {"variables": ["Wind.T"]}});
        let every = |node: Value, period: f64| json!({"every": node, "period": period});
        rc["schedule"]["sequence"] = json!([
            leaf("transport", 0.125),
            every(leaf("warm", 0.125), 0.75),
            {"map": "in"},
            every(json!({"subcycle": leaf("chem", 0.05), "n": 2}), 0.5),
            {"map": "back"}
        ]);
        rc
    });
}

/// The host's own time-split step, whose slow part carries what the cells
/// give back.
#[test]
fn a_split_explicit_host_has_the_bits_of_the_written_form() {
    let mut doc = host(4, 3);
    let grid = ["x", "y", "lev"];
    let at = |x: &str| op("index", json!([x, "i", "j", "k"]));
    let of =
        |x: &str, rhs: Value, reads: &[&str]| json!({"lhs": d(x), "rhs": over(&grid, reads, rhs)});
    let state = json!({"type": "unknown", "shape": grid, "default": 0.5});
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["u"] = state.clone();
    wind["variables"]["p"] = state;
    let equations = wind["equations"].as_array_mut().unwrap();
    equations.push(of("u", op("*", json!([-3.0, at("p")])), &["p"]));
    let pressure = json!([
        op("*", json!([3.0, at("u")])),
        op("*", json!([-0.7, at("p")])),
        op("*", json!([0.1, at("Q")]))
    ]);
    equations.push(of("p", op("+", pressure), &["u", "p", "Q"]));
    compare("split", &doc, |recorded| {
        let mut rc = run_config(By::Coupling, recorded);
        for (name, variables) in [
            ("transport", json!(["Wind.Q", "Wind.T"])),
            ("fu", json!(["Wind.u"])),
            ("fp", json!(["Wind.p"])),
        ] {
            rc["operators"][name] = json!({"select": {"variables": variables}});
        }
        rc["schedule"]["sequence"][0] = json!({"split_explicit": {
            "slow": "transport", "fast": ["fu", "fp"], "alg": "WRF_RK3", "substeps": 4,
            "fast_alg": {"forward_backward": {"vertical": "implicit", "epssm": 0.1}}
        }});
        rc
    });
}

/// A host whose tendency reads a field from files, over a time at which the
/// field changes.
#[cfg(feature = "esio")]
#[test]
fn a_host_fed_by_data_has_the_bits_of_the_written_form() {
    use earthsci_integrator::lifted::load_lifted_plan;
    use earthsci_integrator::planned::load_plan_with;
    let data =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys/data/data_box");
    let url = data
        .canonicalize()
        .unwrap()
        .join("field12_{date:%Y%m%d}.nc");
    let mut doc = host(4, 3);
    doc["domain"] = json!({"temporal": {"reference_time": "2016-01-01T00:00:00Z"}});
    doc["index_sets"]["gx"] = json!({"kind": "interval", "size": 12});
    doc["index_sets"]["rec"] = json!({"kind": "interval", "size": 2, "records": true});
    doc["data_sources"] = json!({"Field": {
        "kind": "grid",
        "source": {"url_template": url.to_str().unwrap()},
        "temporal": {
            "start": "2016-01-01T00:00:00Z", "frequency": "PT1H", "file_period": "P1D",
            "records_per_file": 24, "time_variable": "time"
        },
        "metadata": {"esio_format": "netcdf"}
    }});
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["F"] = json!({
        "type": "parameter", "shape": ["rec", "gx"], "default": 0.1,
        "update": {"kind": "data", "source": "Field", "from": {"file_variable": "F"}}
    });
    let warmed = |e: &mut Value| {
        let expr = e["rhs"]["expr"].clone();
        e["rhs"]["expr"] = op("+", json!([expr, op("index", json!(["F", 1, "i"]))]));
        e["rhs"]["args"] = json!(["T", "F"]);
    };
    let mut crossing = doc.clone();
    crossing["models"]["Wind"]["equations"][2]["rhs"] = over(
        &["x", "y", "lev"],
        &["F"],
        op("index", json!(["F", 1, "i"])),
    );
    warmed(&mut doc["models"]["Wind"]["equations"][1]);
    let start = 82799.5;
    let run = |case: &str, column: &Value, recorded: bool| -> Result<(States, Vec<f64>), String> {
        let (doc, by) = if case == "crossing" {
            (&crossing, By::Maps)
        } else {
            (&doc, By::Coupling)
        };
        let mut rc = run_config(by, recorded);
        rc["time"] = json!({"start": start, "duration": 1});
        rc["step"]["hit"] = json!(["forcing_refresh"]);
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("lifted-host/data-{case}-{recorded}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, v) in [("column.esm", column), ("host.esm", doc), ("run.json", &rc)] {
            std::fs::write(dir.join(name), v.to_string()).unwrap();
        }
        plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&dir.join("plan")))
            .map_err(|e| e.to_string())?;
        let options = DataOptions {
            model: Some(dir.join("host.esm")),
            cache_dir: Some(dir.join("cache")),
            ..Default::default()
        };
        let save = [start + 0.5, start + 1.0];
        if recorded {
            let loaded = load_lifted_plan::<f64>(&dir.join("plan"), &options);
            let loaded = loaded.map_err(|e| e.to_string())?;
            let mut spec = LiftedSpec::new(loaded, Some(&save)).unwrap();
            // Every cell in one chunk.
            spec.set_chunk(spec.cells());
            let run = spec.forward().unwrap();
            let states = spec.run_json(&run)["states"].clone();
            Ok((serde_json::from_value(states).unwrap(), Vec::new()))
        } else {
            let loaded = load_plan_with::<f64>(&dir.join("plan"), &options).unwrap();
            let refreshes = loaded.timeline.refresh_times().to_vec();
            let dofs = loaded.state_dofs.clone();
            let spec = RunSpec::with_problem(
                loaded.problem,
                &loaded.run_config,
                loaded.tspan,
                Some(&save),
            );
            let spec = spec.unwrap();
            let run = spec.forward(&spec.problem.u0, &spec.problem.p).unwrap();
            let states = earthsci_integrator::serve::states_json(&dofs, &run.outputs);
            Ok((
                serde_json::from_value(states["states"].clone()).unwrap(),
                refreshes,
            ))
        }
    };
    let (want, refreshes) = run("crossing", &column(), false).unwrap();
    assert!(refreshes.contains(&82800.0));
    assert_eq!(run("crossing", &column(), true).unwrap().0, want);

    let (want, refreshes) = run("plain", &column(), false).unwrap();
    assert!(refreshes.contains(&82800.0), "{refreshes:?}");
    assert_eq!(run("plain", &column(), true).unwrap().0, want);

    // A column that the written form refuses, for an array constant that is
    // an equation's whole right-hand side: the data is read from the model
    // with its lift recorded. The same table by a formula can be written.
    let with_table = |table: Value| {
        let mut column = column();
        let inner = &mut column["models"]["Column"];
        inner["variables"]["table"] = json!({"type": "unknown", "shape": ["lev"]});
        let equations = inner["equations"].as_array_mut().unwrap();
        let rate = &mut equations[3]["rhs"];
        let scaled = op(
            "*",
            json!([rate["expr"], op("index", json!(["table", "k"]))]),
        );
        rate["expr"] = scaled;
        rate["args"] = json!(["a", "b", "T", "table"]);
        equations.push(json!({"lhs": "table", "rhs": table}));
        column
    };
    let constant = with_table(json!({"op": "const", "args": [], "value": [0.5, 0.75, 1.0]}));
    let formula = op("+", json!([0.25, op("*", json!([0.25, "k"]))]));
    let formula = with_table(over(&["lev"], &[], formula));
    let refused = run("constant", &constant, false).unwrap_err();
    assert!(refused.contains("lift_over_unsupported"), "{refused}");
    let want = run("formula", &formula, false).unwrap().0;
    assert_eq!(run("formula", &formula, true).unwrap().0, want);
    assert_eq!(run("constant", &constant, true).unwrap().0, want);
}

/// A host whose `ic` equation reads a parameter fed by data that nothing else
/// reads: its inputs document declares that parameter, so the plan loads, the
/// run starts from the data by the host's initial-state document (spec/plan.md
/// §6.16), not from the default, and it equals the written form's.
#[cfg(feature = "esio")]
#[test]
fn a_host_that_starts_from_data_has_the_bits_of_the_written_form() {
    use earthsci_integrator::lifted::load_lifted_plan;
    use earthsci_integrator::planned::load_plan_with;
    let scale = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/toys/data/data_decay/scale.nc")
        .canonicalize()
        .unwrap();
    let mut doc = host(3, 2);
    doc["domain"] = json!({"temporal": {"reference_time": "2016-01-01T00:00:00Z"}});
    doc["data_sources"] = json!({"Scale": {
        "kind": "static",
        "source": {"url_template": scale.to_str().unwrap()},
        "metadata": {"esio_format": "netcdf"}
    }});
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["S"] = json!({
        "type": "parameter", "shape": ["x"], "default": 9.0,
        "update": {"kind": "data", "source": "Scale", "from": {"file_variable": "S"}}
    });
    let equations = wind["equations"].as_array_mut().unwrap();
    let start = equations
        .iter_mut()
        .find(|e| e["lhs"] == json!({"op": "ic", "args": ["Q"]}))
        .unwrap();
    start["rhs"] = over(&["x", "y", "lev"], &["S"], op("index", json!(["S", "i"])));
    let run = |recorded: bool| -> States {
        let rc = run_config(By::Coupling, recorded);
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("lifted-host/start-data-{recorded}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, v) in [
            ("column.esm", &column()),
            ("host.esm", &doc),
            ("run.json", &rc),
        ] {
            std::fs::write(dir.join(name), v.to_string()).unwrap();
        }
        plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&dir.join("plan")))
            .unwrap_or_else(|e| panic!("{e}"));
        let options = DataOptions {
            model: Some(dir.join("host.esm")),
            cache_dir: Some(dir.join("cache")),
            ..Default::default()
        };
        if recorded {
            assert!(dir.join("plan/derived/host.initial-state.esm").exists());
            let loaded = load_lifted_plan::<f64>(&dir.join("plan"), &options).unwrap();
            let mut spec = LiftedSpec::new(loaded, Some(&SAVE)).unwrap();
            // Every cell in one chunk.
            spec.set_chunk(spec.cells());
            let run = spec.forward().unwrap();
            serde_json::from_value(spec.run_json(&run)["states"].clone()).unwrap()
        } else {
            let loaded = load_plan_with::<f64>(&dir.join("plan"), &options).unwrap();
            let dofs = loaded.state_dofs.clone();
            let spec = RunSpec::with_problem(
                loaded.problem,
                &loaded.run_config,
                loaded.tspan,
                Some(&SAVE),
            )
            .unwrap();
            let run = spec.forward(&spec.problem.u0, &spec.problem.p).unwrap();
            let states = earthsci_integrator::serve::states_json(&dofs, &run.outputs);
            serde_json::from_value(states["states"].clone()).unwrap()
        }
    };
    let got = run(true);
    // S_i = 1 + i/4 in every cell (x fastest), not the default 9.
    let want: Vec<f64> = (0..3 * 2 * 3).map(|n| [1.0, 1.25, 1.5][n % 3]).collect();
    assert_eq!(got["Wind.Q"][0], want);
    assert_eq!(got, run(false));
}

/// The streams of a recorded lift hold the whole field: the same files, byte
/// for byte, as the streams of the written form.
#[cfg(feature = "zarr-output")]
mod streams {
    use super::*;
    use earthsci_integrator::lifted::load_lifted_plan;
    use earthsci_integrator::planned::load_plan;

    /// Removes every entry `key` of `v`; whether there was one.
    fn remove(v: &mut Value, key: &str) -> bool {
        match v {
            Value::Object(o) => {
                let had = o.remove(key).is_some();
                o.values_mut().fold(had, |had, x| remove(x, key) || had)
            }
            Value::Array(a) => {
                a.iter_mut()
                    .filter_map(|x| remove(x, key).then_some(()))
                    .count()
                    > 0
            }
            _ => false,
        }
    }

    fn files(dir: &Path, root: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files(&path, root, out);
            } else {
                let name = path.strip_prefix(root).unwrap().to_str().unwrap();
                let mut bytes = std::fs::read(&path).unwrap();
                if name.ends_with("output_manifest.json") {
                    // Where and when the store was written.
                    let mut manifest: Value = serde_json::from_slice(&bytes).unwrap();
                    for key in ["base_url", "created_at"] {
                        assert!(remove(&mut manifest, key), "{key}");
                    }
                    bytes = manifest.to_string().into_bytes();
                }
                out.insert(name.to_string(), bytes);
            }
        }
    }

    fn written_and_recorded(case: &str, doc: &Value, rc: impl Fn(bool) -> Value, chunk: usize) {
        let run = |recorded: bool| {
            let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
                .join(format!("lifted-host/streams-{case}-{recorded}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            for (name, v) in [
                ("column.esm", &column()),
                ("host.esm", doc),
                ("run.json", &rc(recorded)),
            ] {
                std::fs::write(dir.join(name), v.to_string()).unwrap();
            }
            let to = dir.join("plan");
            plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
                .and_then(|p| p.write(&to))
                .unwrap_or_else(|e| panic!("{case}: {e}"));
            let times: Vec<f64> = if recorded {
                let loaded = load_lifted_plan::<f64>(&to, &DataOptions::default()).unwrap();
                let mut spec = LiftedSpec::new(loaded, None).unwrap();
                spec.set_chunk(chunk);
                let run = spec.forward().unwrap();
                run.outputs.iter().map(|o| o.0).collect()
            } else {
                let loaded = load_plan::<f64>(&to).unwrap();
                let spec =
                    RunSpec::with_problem(loaded.problem, &loaded.run_config, loaded.tspan, None);
                let spec = spec.unwrap();
                let run = spec.forward(&spec.problem.u0, &spec.problem.p).unwrap();
                run.outputs.iter().map(|o| o.0).collect()
            };
            let mut all = BTreeMap::new();
            let store = dir.join("out.zarr");
            files(&store, &store, &mut all);
            (all, times)
        };
        let ((want, want_times), (got, times)) = (run(false), run(true));
        assert!(want.keys().any(|k| k.contains("/c/")), "{:?}", want.keys());
        assert_eq!(times, want_times, "{case}");
        assert_eq!(
            got.keys().collect::<Vec<_>>(),
            want.keys().collect::<Vec<_>>(),
            "{case}"
        );
        for (name, want) in &want {
            assert!(&got[name] == want, "{case}: {name}");
        }
    }

    #[test]
    fn beside_a_host() {
        for stream_only in [false, true] {
            let rc = |recorded: bool| {
                let mut rc = run_config(By::Coupling, recorded);
                rc["step"]["hit"] = json!(["output"]);
                rc["output"] = json!({"saveat": 0.5, "stream_only": stream_only, "sinks": [
                    {"path": "out.zarr", "group": "all", "saveat": 0.25},
                    {"path": "out.zarr", "group": "some", "variables": ["Column.b", "Wind.Q"]}
                ]});
                rc
            };
            written_and_recorded(&format!("host-{stream_only}"), &host(4, 3), rc, 5);
        }
    }

    /// Records within a macro step, which each cell reaches in its own turn.
    #[test]
    fn within_a_macro_step_of_the_cells_alone() {
        let mut doc = host(4, 3);
        doc["models"].as_object_mut().unwrap().remove("Wind");
        doc.as_object_mut().unwrap().remove("coupling");
        let rc = |recorded: bool| {
            let mut rc = run_config(By::Coupling, recorded);
            rc["operators"] = json!({"chem": {"select": {"components": ["Column"]}}});
            rc["schedule"] = leaf("chem", 0.05);
            if recorded {
                // Without a host the run config is one cell's (spec/run-config.md §7.7).
                rc["axes"]["horizontal"] = json!([]);
            }
            rc["step"]["hit"] = json!(["output"]);
            rc["output"] = json!({"saveat": 0.5, "sinks": [
                {"path": "out.zarr", "group": "all", "saveat": 0.1},
                {"path": "out.zarr", "group": "sparse", "saveat": 0.25}
            ]});
            rc
        };
        written_and_recorded("alone", &doc, rc, 5);
    }
}

#[test]
fn only_the_crossing_reads_the_supplied_array() {
    let mut col = column();
    col["models"]["Column"]["equations"][1]["rhs"] = op("*", json!([0.5, "a_in"]));
    compare_of("array-crossing", &col, &host(3, 2), |recorded| {
        run_config(By::Maps, recorded)
    });
}

#[test]
fn streaming_keeps_neither_output_history() {
    let files = planned_of(
        "streaming",
        &column(),
        &host(2, 1),
        &run_config(By::Maps, true),
    )
    .unwrap();
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let mut spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
    let inputs = spec.step_inputs(&[]).unwrap();
    let mut saved = 0;
    let run = spec
        .run_with(
            &inputs,
            |_, _| Ok(()),
            |_, _, _| {
                saved += 1;
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(saved, 3 * spec.cells());
    assert!(run.outputs.is_empty() && run.host_outputs.is_empty());
}

#[test]
fn increments_in_a_later_piece_use_its_own_history() {
    compare_of(
        "later-increment",
        &shared_column(),
        &shared_host(2, 0, true),
        |recorded| {
            let mut rc = shared_run_config(recorded, whole("db"));
            rc["passes"] = json!({"handed_observeds": false});
            let sequence = rc["schedule"]["sequence"].as_array_mut().unwrap();
            sequence.swap(1, 6);
            sequence[5]["id"] = json!("later");
            sequence[6]["uses_increment"] =
                json!([{"from":"later","states":{"Column.gain":"Column.e"}}]);
            rc
        },
    );
}
