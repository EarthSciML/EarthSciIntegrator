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
