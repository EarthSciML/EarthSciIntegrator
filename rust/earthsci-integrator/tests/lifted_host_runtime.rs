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

fn planned(case: &str, host: &Value, rc: &Value) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("lifted-host")
        .join(case);
    std::fs::create_dir_all(&dir).unwrap();
    for (name, v) in [
        ("column.esm", &column()),
        ("host.esm", host),
        ("run.json", rc),
    ] {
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
    let want = written(&planned(&format!("{case}-written"), host, &rc(false)).unwrap());
    let files = planned(&format!("{case}-recorded"), host, &rc(true)).unwrap();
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
