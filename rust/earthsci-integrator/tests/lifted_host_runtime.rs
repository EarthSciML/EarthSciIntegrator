//! A recorded lift beside components with states of their own
//! (spec/plan.md §7.8): the run has the values of the same document planned
//! with the lift written into its equations.

use earthsci_integrator::forcing::DataOptions;
#[cfg(feature = "field-work-test")]
use earthsci_integrator::lifted::test_host_columns;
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
    for (chunk, _columns) in [(1, Some(1)), (3, Some(2)), (spec.cells(), None)] {
        spec.set_chunk(chunk);
        #[cfg(feature = "field-work-test")]
        test_host_columns(_columns);
        let got = recorded(&spec);
        #[cfg(feature = "field-work-test")]
        test_host_columns(None);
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

/// The bits of the comparisons at several cells at a time are those of shared
/// calls.
#[test]
fn the_values_of_the_cells_are_evaluated_in_shared_calls() {
    use earthsci_integrator::lanes::take_max_cells_together;
    let rc = run_config(By::Maps, true);
    let files = planned_of("together", &column(), &host(5, 1), &rc).unwrap();
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
    take_max_cells_together();
    spec.forward().unwrap();
    assert_eq!(take_max_cells_together(), 5);
}

/// A lift of more columns than one call takes has calls of 16 and then the
/// rest in one, whatever number of cells goes through the schedule together,
/// and the plan's record names the documents called so.
#[test]
fn the_host_reads_sixteen_columns_a_call() {
    use earthsci_integrator::lanes::take_max_cells_together;
    let rc = |recorded| run_config(By::Maps, recorded);
    compare("eighteen", &host(6, 3), rc);
    let files = planned_of("eighteen-calls", &column(), &host(6, 3), &rc(true)).unwrap();
    for chunk in [1, 18] {
        let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
        let passes = plan.cell.passes.clone();
        let mut spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
        spec.set_chunk(chunk);
        assert!(passes.host_reads().is_empty());
        take_max_cells_together();
        spec.forward().unwrap();
        assert_eq!(take_max_cells_together(), 16);
        let reads = passes.summary().host_reads;
        assert!(!reads.is_empty());
        assert!(reads.iter().all(|r| r.columns == Ok(16)), "{reads:?}");
    }
}

/// A parameter that a caller gives one cell, before the run or at each step,
/// is that cell's in every shared call, as it is alone: for the values between
/// two pieces (`gain`) and for those that follow the host (`c`).
#[test]
fn a_cells_own_parameter_is_its_own_in_a_shared_call() {
    use earthsci_integrator::lanes::holding_calls;
    let scalar = |x: f64| json!({"type": "parameter", "default": x});
    let mut gain = column();
    let model = &mut gain["models"]["Column"];
    model["variables"]["gain"] = scalar(0.25);
    let a_out = json!(["a", op("*", json!(["gain", "b"]))]);
    model["equations"][1] = json!({"lhs": "a_out", "rhs": op("+", a_out)});
    let mut c = physics_column();
    let model = &mut c["models"]["Phys"];
    model["variables"]["c"] = scalar(1.0);
    let k = model["equations"][0]["rhs"].clone();
    model["equations"][0]["rhs"] = op("*", json!(["c", k]));
    for (name, column, host, rc) in [
        ("gain", gain, host(5, 1), run_config(By::Maps, true)),
        ("c", c, physics_host(5, 1), physics_run_config(true)),
    ] {
        let files = planned_of(&format!("own-{name}"), &column, &host, &rc).unwrap();
        let load = || load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
        let named = if name == "c" { "Phys.c" } else { "Column.gain" };
        let own = |k: usize| json!({ named: 0.3 + 0.1 * k as f64 });
        // Not set, set before the run, given at each step.
        let mut seen: Vec<States> = Vec::new();
        for given in 0..3 {
            let mut of_chunks: Vec<States> = Vec::new();
            #[cfg(feature = "field-work-test")]
            let widths = [1, 2, 5];
            #[cfg(not(feature = "field-work-test"))]
            let widths = [5];
            for columns in widths {
                let mut spec = LiftedSpec::new(load(), Some(&SAVE)).unwrap();
                #[cfg(feature = "field-work-test")]
                test_host_columns(Some(columns));
                let before = holding_calls();
                let run = if given == 2 {
                    let row: Vec<Value> = (0..5).map(own).collect();
                    let steps = vec![Value::from(row); spec.steps()];
                    spec.forward_steps(&Value::from(steps)).unwrap()
                } else {
                    for k in (0..5).filter(|_| given == 1) {
                        spec.set(k, own(k).as_object().unwrap()).unwrap();
                    }
                    spec.forward().unwrap()
                };
                #[cfg(feature = "field-work-test")]
                test_host_columns(None);
                let held = holding_calls() > before;
                assert_eq!(held, columns > 1, "{name}, {columns} columns");
                let states = spec.run_json(&run)["states"].clone();
                of_chunks.push(serde_json::from_value(states).unwrap());
            }
            for other in &of_chunks[1..] {
                assert_eq!(other, &of_chunks[0], "{name}, {given}");
            }
            seen.push(of_chunks.swap_remove(0));
        }
        assert_ne!(seen[1], seen[0], "{name}");
        assert_eq!(seen[2], seen[1], "{name}");
    }
}

/// A column that fails in a shared call and has values alone ends the run,
/// for the values between two pieces and for those that follow the host.
#[test]
fn a_column_that_only_a_shared_call_fails_for_ends_the_run() {
    use earthsci_integrator::lanes::test_fail_together;
    let physics = planned_of(
        "disagree-following",
        &physics_column(),
        &physics_host(5, 1),
        &physics_run_config(true),
    );
    let between = planned_of(
        "disagree-outputs",
        &column(),
        &host(5, 1),
        &run_config(By::Coupling, true),
    );
    for (files, document, cell) in [
        (physics, "lift.1.step_", "at the cell 1"),
        (between, "lift.1.outputs", "x = 2"),
    ] {
        let plan = load_lifted_plan_files::<f64>(&files.unwrap(), &DataOptions::default()).unwrap();
        let spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
        test_fail_together(Some((document, 1)));
        let failed = spec.forward().map(|_| ()).unwrap_err().to_string();
        test_fail_together(None);
        for what in [document, cell, "succeeded alone", "disagree"] {
            assert!(failed.contains(what), "{what} in {failed}");
        }
        // One column a call has no shared call to fail.
        #[cfg(feature = "field-work-test")]
        {
            test_host_columns(Some(1));
            test_fail_together(Some((document, 1)));
            let alone = spec.forward().map(|_| ());
            test_fail_together(None);
            test_host_columns(None);
            alone.unwrap();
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
    // The field read by the source of a map to the cells, and by nothing else
    // of the host.
    let mut mapped = doc.clone();
    let coupling = mapped["coupling"].as_array_mut().unwrap();
    coupling.retain(|c| c["to"] != json!("Column.a_in"));
    let equations = mapped["models"]["Wind"]["equations"]
        .as_array_mut()
        .unwrap();
    let source = equations.iter_mut().find(|e| e["lhs"] == json!("Q_out"));
    let read = json!([
        op("index", json!(["Q", "i", "j", "k"])),
        op("index", json!(["F", 1, "i"]))
    ]);
    source.unwrap()["rhs"] = over(&["x", "y", "lev"], &["Q", "F"], op("+", read));
    let wind = &mut doc["models"]["Wind"];
    let warmed = |e: &mut Value| {
        let expr = e["rhs"]["expr"].clone();
        e["rhs"]["expr"] = op("+", json!([expr, op("index", json!(["F", 1, "i"]))]));
        e["rhs"]["args"] = json!(["T", "F"]);
    };
    let equations = wind["equations"].as_array_mut().unwrap();
    warmed(&mut equations[1]);
    // An input of the column that the data give, too.
    let seen = op(
        "+",
        json!([
            op("index", json!(["T", "i", "j", "k"])),
            op("index", json!(["F", 1, "i"]))
        ]),
    );
    equations.push(json!({"lhs": "seen", "rhs": over(&["x", "y", "lev"], &["T", "F"], seen)}));
    wind["variables"]["seen"] = json!({"type": "unknown", "shape": ["x", "y", "lev"]});
    doc["coupling"][0]["from"] = json!("Wind.seen");
    let start = 82799.5;
    let run = |case: &str,
               by: By,
               column: &Value,
               doc: &Value,
               recorded: bool|
     -> Result<(States, Vec<f64>), String> {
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
    let (want, refreshes) = run("plain", By::Coupling, &column(), &doc, false).unwrap();
    assert!(refreshes.contains(&82800.0), "{refreshes:?}");
    assert_eq!(
        run("plain", By::Coupling, &column(), &doc, true).unwrap().0,
        want
    );

    let want = run("map", By::Maps, &column(), &mapped, false).unwrap().0;
    assert_eq!(
        run("map", By::Maps, &column(), &mapped, true).unwrap().0,
        want
    );
    // The same input, with nothing else that reads the data.
    let mut only = doc.clone();
    only["models"]["Wind"]["equations"][1] = host(4, 3)["models"]["Wind"]["equations"][1].clone();
    let want = run("input", By::Coupling, &column(), &only, false)
        .unwrap()
        .0;
    assert_eq!(
        run("input", By::Coupling, &column(), &only, true)
            .unwrap()
            .0,
        want
    );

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
    let refused = run("constant", By::Coupling, &constant, &doc, false).unwrap_err();
    assert!(refused.contains("lift_over_unsupported"), "{refused}");
    let want = run("formula", By::Coupling, &formula, &doc, false)
        .unwrap()
        .0;
    assert_eq!(
        run("formula", By::Coupling, &formula, &doc, true)
            .unwrap()
            .0,
        want
    );
    assert_eq!(
        run("constant", By::Coupling, &constant, &doc, true)
            .unwrap()
            .0,
        want
    );

    // What the column makes of such an input follows the data where the host
    // reads it.
    let fed = op("index", json!(["F", 1, "i"]));
    let equations = doc["models"]["Wind"]["equations"].as_array_mut().unwrap();
    *equations.last_mut().unwrap() =
        json!({"lhs": "seen", "rhs": over(&["x", "y", "lev"], &["F"], fed)});
    doc["coupling"][2]["from"] = json!("Column.hot");
    let mut column = column();
    let inner = &mut column["models"]["Column"];
    inner["variables"]["hot"] = json!({"type": "unknown", "shape": ["lev"]});
    let hot = json!({"lhs": "hot", "rhs": op("*", json!([2.0, "T"]))});
    inner["equations"].as_array_mut().unwrap().push(hot);
    let (want, _) = run("back", By::Coupling, &column, &doc, false).unwrap();
    assert_eq!(
        run("back", By::Coupling, &column, &doc, true).unwrap().0,
        want
    );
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

/// [`host`] with a transport written for `_var` that is composed onto the
/// column: it moves every state of the column along `x`, through a flux of its
/// own, and mixes nothing else. The wind's `Q` relaxes to the column's `b`.
fn transported(nx: usize, ny: usize) -> Value {
    let grid = ["x", "y", "lev"];
    let mut doc = host(nx, ny);
    let west = op("max", json!([op("-", json!(["i", 1])), 1]));
    doc["models"]["Transport"] = json!({
        "variables": {
            "u": {"type": "parameter", "default": 0.75},
            "flux": {"type": "unknown", "shape": grid}
        },
        "equations": [
            {"lhs": "flux", "rhs": op("*", json!(["u", "_var"]))},
            {"lhs": d("_var"), "rhs": over(&grid, &["flux"], op("-", json!([
                op("index", json!(["flux", west, "j", "k"])),
                op("index", json!(["flux", "i", "j", "k"]))
            ])))}
        ]
    });
    let coupling = doc["coupling"].as_array_mut().unwrap();
    coupling[2]["from"] = json!("Column.b");
    coupling.push(json!({"type": "operator_compose", "systems": ["Column", "Transport"]}));
    doc
}

/// The transport and the wind in one leaf, and the column's own terms in two
/// pieces of the step.
fn transported_run_config(recorded: bool) -> Value {
    let mut rc = run_config(By::Coupling, recorded);
    rc["operators"]["wind"] = rc["operators"]["transport"].clone();
    rc["operators"]["transport"] = json!({"select": {"components": ["Transport"]}});
    let mut both = leaf("wind", 0.125);
    both["leaf"] = json!(["wind", "transport"]);
    rc["schedule"]["sequence"] = json!([
        both,
        {"map": "in"},
        {"subcycle": leaf("chem", 0.05), "n": 2},
        {"map": "back"}
    ]);
    rc
}

/// A transport composed onto the lifted column advances the column's states
/// with the wind's, over the whole field.
#[test]
fn a_transport_of_the_cells_states_has_the_bits_of_the_written_form() {
    for (nx, ny) in [(2, 1), (4, 3), (7, 5)] {
        compare(
            &format!("transported-{nx}x{ny}"),
            &transported(nx, ny),
            transported_run_config,
        );
    }
}

/// The sequence may start with the cells, and a transport may have a leaf of
/// its own between two of theirs.
#[test]
fn a_transport_between_two_pieces_of_the_cells_has_the_bits_of_the_written_form() {
    let mut doc = transported(4, 3);
    doc["coupling"].as_array_mut().unwrap().remove(2);
    compare("transport-between", &doc, |recorded| {
        let mut rc = transported_run_config(recorded);
        let of = |x: &str| json!({"select": {"components": ["Column"], "variables": [format!("Column.{x}")]}});
        rc["operators"] = json!({
            "wind": rc["operators"]["wind"], "transport": rc["operators"]["transport"],
            "da": of("a"), "db": of("b")
        });
        rc["schedule"]["sequence"] = json!([
            leaf("da", 0.05),
            leaf("transport", 0.125),
            leaf("db", 0.05),
            leaf("wind", 0.125)
        ]);
        rc
    });
}

/// [`column`] with `more` further states: two with the levels, `c1` and so
/// on, and after each pair one without, which has another shape in the host.
fn wide_column(more: usize) -> Value {
    let mut doc = column();
    let model = &mut doc["models"]["Column"];
    for n in 1..=more {
        let (x, start) = (format!("c{n}"), 1.0 + 0.25 * n as f64);
        let mut state = json!({"type": "unknown", "default": start});
        if n % 3 != 0 {
            state["shape"] = json!(["lev"]);
        }
        model["variables"][&x] = state;
        let rate = -0.125 * n as f64;
        let equations = model["equations"].as_array_mut().unwrap();
        equations.push(json!({"lhs": d(&x), "rhs": op("*", json!([rate, x]))}));
    }
    doc
}

/// Operator models on `_var` are evaluated for each state of the column, of
/// either shape, whatever the number of states: one alone, beside the wind and
/// beside another one in the same operator of the run config.
#[test]
fn operators_held_once_have_the_bits_of_the_written_form() {
    for (nx, ny, more) in [(2, 1, 1), (4, 3, 4), (7, 5, 9)] {
        let mut doc = host(nx, ny);
        let west = op("max", json!([op("-", json!(["i", 1])), 1]));
        // No axis of its own but the lift's, so it fits both shapes.
        doc["models"]["Spread"] = json!({
            "variables": {
                "k": {"type": "parameter", "default": 0.3},
                "loss": {"type": "unknown", "shape": []}
            },
            "equations": [
                {"lhs": "loss", "rhs": op("*", json!([0.5, "k"]))},
                {"lhs": d("_var"), "rhs": op("-", json!([op("*", json!(["loss", "_var"]))]))}
            ]
        });
        doc["models"]["Tracer"] = json!({
            "variables": {"u": {"type": "parameter", "default": 0.75}},
            "equations": [{"lhs": d("_var"), "rhs": op("*", json!(["u", over(&["x", "y", "lev"], &["_var"],
                op("-", json!([
                    op("index", json!(["_var", west, "j", "k"])),
                    op("index", json!(["_var", "i", "j", "k"]))
                ])))]))}]
        });
        let coupling = doc["coupling"].as_array_mut().unwrap();
        coupling.push(json!({"type": "operator_compose", "systems": ["Column", "Spread"]}));
        // The advection is written for one shape: only for a column of it.
        if more < 3 {
            coupling.push(json!({"type": "operator_compose", "systems": ["Column", "Tracer"]}));
        } else {
            doc["models"].as_object_mut().unwrap().remove("Tracer");
        }
        let rc = |recorded: bool| {
            let mut rc = run_config(By::Coupling, recorded);
            let mut all = vec!["Wind", "Spread"];
            if more < 3 {
                all.push("Tracer");
            }
            rc["operators"]["transport"]["select"]["components"] = json!(all);
            rc
        };
        compare_of(&format!("held-once-{more}"), &wide_column(more), &doc, rc);
    }
}

/// The authored name of an intermediate stands for its instances for states of
/// every shape.
#[test]
fn a_frozen_intermediate_of_states_of_two_shapes_has_the_bits_of_the_written_form() {
    let mut doc = host(4, 3);
    doc["models"]["Spread"] = json!({
        "variables": {"k": {"type": "parameter", "default": 0.3}, "lost": {"type": "unknown"}},
        "equations": [
            {"lhs": "lost", "rhs": op("*", json!(["k", "_var"]))},
            {"lhs": d("_var"), "rhs": op("-", json!(["lost"]))}
        ]
    });
    (doc["coupling"].as_array_mut().unwrap())
        .push(json!({"type": "operator_compose", "systems": ["Column", "Spread"]}));
    compare_of("frozen-shapes", &wide_column(4), &doc, |recorded| {
        let mut rc = run_config(By::Coupling, recorded);
        rc["operators"]["spread"] = json!({"select": {"components": ["Spread"]}});
        let mut spread = leaf("spread", 0.125);
        spread["freeze"] = json!(["Spread.lost"]);
        let sequence = rc["schedule"]["sequence"].as_array_mut().unwrap();
        sequence.insert(1, spread);
        rc
    });
}

/// One operator of the run config may hold the same model mounted for two
/// lifted components: each mount is evaluated for the states of its own.
#[test]
fn one_operator_moves_the_states_of_two_components() {
    let mut doc = transported(4, 3);
    let models = &mut doc["models"];
    models["Second"] = models["Column"].clone();
    models["Second_transport"] = models["Transport"].clone();
    models["Second_transport"]["variables"]["u"]["default"] = json!(0.25);
    let coupling = doc["coupling"].as_array_mut().unwrap();
    coupling.push(
        json!({"type": "variable_map", "from": "Wind.T", "to": "Second.T",
        "transform": "param_to_var"}),
    );
    coupling.push(json!({"type": "operator_compose", "systems": ["Second", "Second_transport"]}));
    compare("two-components", &doc, |recorded| {
        let mut rc = transported_run_config(recorded);
        rc["operators"]["transport"]["select"]["components"] =
            json!(["Transport", "Second_transport"]);
        rc["operators"]["chem"]["select"]["components"] = json!(["Column", "Second"]);
        rc
    });
}

/// [`column`] beside `Phys`, a column without states: `K` of its input `T`, and
/// `G` of `K` and its input `w`, each level reading the one below.
fn physics_column() -> Value {
    let mut doc = column();
    let at = |x: &str, k: Value| op("index", json!([x, k]));
    let below = || op("max", json!([op("-", json!(["k", 1])), 1]));
    let input = json!({"type": "parameter", "shape": ["lev"], "default": 1.0});
    let observed = json!({"type": "unknown", "shape": ["lev"]});
    let k = json!([
        op("*", json!([at("T", json!("k")), at("T", below())])),
        op("exp", json!([op("-", json!([at("T", json!("k"))]))]))
    ]);
    let g = json!([
        at("K", json!("k")),
        op("*", json!([at("w", json!("k")), at("K", below())]))
    ]);
    doc["models"]["Phys"] = json!({
        "variables": {"T": input, "w": input, "K": observed, "G": observed},
        "equations": [
            {"lhs": "K", "rhs": over(&["lev"], &["T"], op("+", k))},
            {"lhs": "G", "rhs": over(&["lev"], &["K", "w"], op("+", g))}
        ]
    });
    doc
}

/// [`host`] with a time-split wind that reads `Phys`: `K` follows the wind's
/// `T`, and `G` follows `K` through the wind's `w_of`, so it takes two steps.
/// `Drag` adds `K` to the tendency of `T`; `S` relaxes to `G`; `V` and `W` are
/// set by maps, and `R` follows `G` too.
fn physics_host(nx: usize, ny: usize) -> Value {
    let grid = ["x", "y", "lev"];
    let at = |x: &str| op("index", json!([x, "i", "j", "k"]));
    let of = |lhs: Value, reads: &[&str], rhs: Value| json!({"lhs": lhs, "rhs": over(&grid, reads, rhs)});
    let mut doc = host(nx, ny);
    doc["models"]["Phys"] =
        json!({"ref": "./column.esm", "model": "Phys", "lift_over": ["x", "y"]});
    let state = json!({"type": "unknown", "shape": grid, "default": 0.5});
    let observed = json!({"type": "unknown", "shape": grid});
    let input = json!({"type": "parameter", "shape": grid, "default": 0.0});
    let wind = &mut doc["models"]["Wind"];
    for x in ["R", "S", "V", "W", "u", "p"] {
        wind["variables"][x] = state.clone();
    }
    for x in ["w_of", "V_set", "K_start"] {
        wind["variables"][x] = observed.clone();
    }
    for x in ["K", "G"] {
        wind["variables"][x] = input.clone();
    }
    let equations = wind["equations"].as_array_mut().unwrap();
    let relax = json!([
        op("*", json!([0.2, at("G")])),
        op("*", json!([0.01, at("K_start")])),
        op("-", json!([at("S")]))
    ]);
    let pressure = json!([
        op("*", json!([3.0, at("u")])),
        op("*", json!([-0.7, at("p")]))
    ]);
    equations.extend([
        of(
            json!("w_of"),
            &["K", "Q"],
            op("*", json!([0.5, at("K"), at("Q")])),
        ),
        of(
            json!("V_set"),
            &["G", "T"],
            op("+", json!([at("G"), at("T")])),
        ),
        of(json!("K_start"), &["K"], op("*", json!([1.0, at("K")]))),
        of(d("S"), &["G", "K_start", "S"], op("+", relax)),
        of(
            d("R"),
            &["G", "R"],
            op("*", json!([-0.3, at("G"), at("R")])),
        ),
        of(d("V"), &["V"], op("*", json!([-0.5, at("V")]))),
        of(d("W"), &["W"], op("*", json!([-0.25, at("W")]))),
        of(d("u"), &["p"], op("*", json!([-3.0, at("p")]))),
        of(d("p"), &["u", "p"], op("+", pressure)),
    ]);
    doc["models"]["Drag"] = json!({
        "variables": {"T": state, "K": input},
        "equations": [of(d("T"), &["K"], op("*", json!([-0.1, at("K")])))]
    });
    let coupling = doc["coupling"].as_array_mut().unwrap();
    for (from, to) in [
        ("Wind.T", "Phys.T"),
        ("Wind.w_of", "Phys.w"),
        ("Phys.K", "Wind.K"),
        ("Phys.G", "Wind.G"),
        ("Phys.K", "Drag.K"),
    ] {
        coupling.push(
            json!({"type": "variable_map", "from": from, "to": to, "transform": "param_to_var"}),
        );
    }
    coupling.push(
        json!({"type": "operator_compose", "systems": ["Wind", "Drag"],
        "translate": {"Wind.T": "Drag.T"}}),
    );
    doc
}

/// [`physics_host`] whose source of the input `to` of the cells is an observed
/// of the wind that reads `reads`.
fn with_input(to: &str, reads: &str) -> Value {
    let mut doc = physics_host(4, 3);
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["source"] = wind["variables"]["w_of"].clone();
    let product = op("*", json!([0.5, reads, "Q"]));
    let equations = wind["equations"].as_array_mut().unwrap();
    equations.push(json!({"lhs": "source", "rhs": product}));
    let coupling = doc["coupling"].as_array_mut().unwrap();
    let of = coupling.iter_mut().find(|c| c["to"] == to).unwrap();
    of["from"] = json!("Wind.source");
    doc
}

/// Every kind of read of `Phys`: by a map of the root sequence with sources on
/// both sides and one within a subcycle, at the stages of a leaf, and by a
/// frozen operator.
fn physics_run_config(recorded: bool) -> Value {
    let mut rc = run_config(By::Coupling, recorded);
    let of = |x: Value| json!({"select": {"components": ["Wind"], "variables": x}});
    rc["operators"]["transport"] = of(json!(["Wind.Q", "Wind.T"]));
    // `Phys` has no terms: naming it says that the node holds nothing of it.
    let named = |x: &str| json!({"select": {"components": ["Wind", "Phys"], "variables": [x]}});
    rc["operators"]["fill"] = named("Wind.S");
    rc["operators"]["again"] = named("Wind.R");
    rc["operators"]["fu"] = of(json!(["Wind.u"]));
    rc["operators"]["fp"] = of(json!(["Wind.p"]));
    rc["operators"]["idle"] = of(json!(["Wind.V", "Wind.W"]));
    rc["operators"]["drag"] = json!({"select": {"components": ["Drag", "Phys"]}});
    rc["operators"]["both"] = json!({"map": {"Wind.V": "Wind.V_set", "Wind.W": "Phys.G"}});
    rc["operators"]["inner"] = json!({"map": {"Wind.W": "Phys.K"}});
    let mut frozen = leaf("transport", 0.125);
    frozen["frozen"] = json!(["drag"]);
    rc["schedule"]["sequence"] = json!([
        {"map": "both"},
        frozen,
        leaf("idle", 0.25),
        {"split_explicit": {
            "slow": ["fill"], "fast": ["fu", "fp"], "alg": "WRF_RK3", "substeps": 4,
            "fast_alg": {"forward_backward": {"vertical": "implicit", "epssm": 0.1}}
        }},
        {"map": "in"},
        {"subcycle": leaf("chem", 0.05), "n": 2},
        {"map": "back"},
        {"subcycle": {"sequence": [leaf("again", 0.125), {"map": "inner"}]}, "n": 2}
    ]);
    rc
}

/// `physics_run_config` with `fill` a scalar operator of the split node, which
/// takes `K_start` at the start of the node's step.
fn start_run_config(recorded: bool) -> Value {
    let mut rc = physics_run_config(recorded);
    rc["schedule"]["sequence"][3]["split_explicit"] = json!({
        "slow": ["idle"], "fast": ["fu", "fp"], "alg": "WRF_RK3", "substeps": 4,
        "fast_alg": {"forward_backward": {"vertical": "implicit", "epssm": 0.1}},
        "scalar": ["fill"], "step_start": ["Wind.K_start"]
    });
    rc["schedule"]["sequence"].as_array_mut().unwrap().remove(2);
    rc
}

/// `physics_host` in which `S` also reads `u_of`, an observed of the fast `u`.
fn averaged_host(nx: usize, ny: usize) -> Value {
    let mut doc = physics_host(nx, ny);
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["u_of"] = wind["variables"]["w_of"].clone();
    let equations = wind["equations"].as_array_mut().unwrap();
    let s = equations.iter_mut().find(|e| e["lhs"] == d("S")).unwrap();
    s["rhs"] = op("+", json!([s["rhs"], op("*", json!([0.1, "u_of"]))]));
    equations.push(json!({"lhs": "u_of", "rhs": op("*", json!([2.0, "u"]))}));
    doc
}

/// `start_run_config` with `u_of` averaged over the substeps.
fn average_run_config(recorded: bool) -> Value {
    let mut rc = start_run_config(recorded);
    rc["schedule"]["sequence"][2]["split_explicit"]["average"] = json!(["Wind.u_of"]);
    rc
}

/// Lifted values that follow the wind's state have the values of the state
/// that reads them, wherever the schedule reads them.
#[test]
fn values_that_follow_the_host_have_the_bits_of_the_written_form() {
    let column = physics_column();
    for (nx, ny) in [(2, 1), (4, 3), (7, 5)] {
        let doc = physics_host(nx, ny);
        compare_of(
            &format!("physics-{nx}x{ny}"),
            &column,
            &doc,
            physics_run_config,
        );
    }
    // One of them taken at the start of the split node's step.
    compare_of(
        "physics-start",
        &column,
        &physics_host(4, 3),
        start_run_config,
    );
    // And beside it an input averaged over the substeps.
    compare_of(
        "physics-average",
        &column,
        &averaged_host(4, 3),
        average_run_config,
    );
    // An input that the steps alone read may follow the time or a state of the
    // cells: it is evaluated with each step.
    for reads in ["a_back", "t"] {
        let doc = with_input("Phys.w", reads);
        compare_of(
            &format!("physics-{reads}"),
            &column,
            &doc,
            physics_run_config,
        );
    }
    // The cells' own pieces read one through the wind.
    let mut doc = physics_host(4, 3);
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["T_of"] = wind["variables"]["w_of"].clone();
    let equations = wind["equations"].as_array_mut().unwrap();
    equations
        .push(json!({"lhs": "T_of", "rhs": op("+", json!(["T", op("*", json!([0.1, "K"]))]))}));
    doc["coupling"][0]["from"] = json!("Wind.T_of");
    compare_of("physics-late", &column, &doc, physics_run_config);
}

/// A constant of the wind, spread over the columns or not, that only values
/// which the wind reads of the cells take: `G` follows the wind's state, and
/// `C` reads nothing else, so no step gives the constant. The cell's default
/// is another number. The first node of the host reads both, before any piece
/// of the cells has run: the cells have their inputs from the start.
#[test]
fn a_constant_that_only_values_for_the_host_read_reaches_the_cells() {
    let mut column = physics_column();
    let phys = &mut column["models"]["Phys"];
    let input = json!({"type": "parameter", "default": 1.0});
    phys["variables"]["gain"] = input.clone();
    phys["variables"]["one"] = input;
    phys["variables"]["C"] = json!({"type": "unknown", "shape": ["lev"]});
    let equations = phys["equations"].as_array_mut().unwrap();
    let g = equations.iter_mut().find(|e| e["lhs"] == "G").unwrap();
    g["rhs"]["expr"] = op("*", json!(["gain", g["rhs"]["expr"]]));
    equations.push(json!({"lhs": "C", "rhs": over(&["lev"], &[], op("*", json!(["one", "k"])))}));
    let mut doc = physics_host(4, 3);
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["g0"] = json!({"type": "parameter", "default": 3.0});
    wind["variables"]["gain_xy"] = json!({"type": "unknown", "shape": ["x", "y"]});
    wind["variables"]["c"] = wind["variables"]["K"].clone();
    let equations = wind["equations"].as_array_mut().unwrap();
    equations.push(json!({"lhs": "gain_xy", "rhs": over(&["x", "y"], &[], json!("g0"))}));
    let v = equations.iter_mut().find(|e| e["lhs"] == "V_set").unwrap();
    v["rhs"] = op("+", json!([v["rhs"], op("*", json!([0.1, "c"]))]));
    let coupling = doc["coupling"].as_array_mut().unwrap();
    for (from, to) in [
        ("Wind.gain_xy", "Phys.gain"),
        ("Wind.gain_xy", "Phys.one"),
        ("Phys.C", "Wind.c"),
    ] {
        coupling.push(
            json!({"type": "variable_map", "from": from, "to": to, "transform": "param_to_var"}),
        );
    }
    compare_of("physics-constant", &column, &doc, physics_run_config);
    let files = planned_of("physics-constant", &column, &doc, &physics_run_config(true)).unwrap();
    let plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
    let inputs = &plan["lifts"][0]["inputs"]["parameters"];
    for name in ["Phys.gain", "Phys.one"] {
        assert!(inputs[name].is_object(), "{name} in {inputs}");
    }
}

/// A parameter of the host that some nodes set to their own step has, in a
/// value the host reads, the value it has at the node that reads it.
#[test]
fn a_step_that_a_node_sets_reaches_the_values_for_the_host() {
    let mut column = physics_column();
    let phys = &mut column["models"]["Phys"];
    phys["variables"]["h"] = json!({"type": "parameter", "default": 1.0});
    let equations = phys["equations"].as_array_mut().unwrap();
    let g = equations.iter_mut().find(|e| e["lhs"] == "G").unwrap();
    g["rhs"]["expr"] = op("*", json!(["h", g["rhs"]["expr"]]));
    let mut doc = physics_host(4, 3);
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["h"] = json!({"type": "parameter", "default": 3.0});
    wind["variables"]["h_xy"] = json!({"type": "unknown", "shape": ["x", "y"]});
    let equations = wind["equations"].as_array_mut().unwrap();
    equations.push(json!({"lhs": "h_xy", "rhs": over(&["x", "y"], &[], json!("h"))}));
    let coupling = doc["coupling"].as_array_mut().unwrap();
    coupling.push(
        json!({"type": "variable_map", "from": "Wind.h_xy", "to": "Phys.h", "transform": "param_to_var"}),
    );
    // A map with the macro step, a leaf with half of it, and the split node
    // between them with the parameter's own value.
    let rc = |recorded| {
        let mut rc = physics_run_config(recorded);
        let sequence = &mut rc["schedule"]["sequence"];
        let bind = json!({"Wind.h": "node"});
        sequence[0]["bind_dt"] = bind.clone();
        sequence[7]["subcycle"]["sequence"][0]["bind_dt"] = bind;
        rc
    };
    compare_of("physics-bound", &column, &doc, rc);
}

#[test]
fn concurrent_runs_keep_their_own_following_inputs() {
    let mut column = physics_column();
    let phys = &mut column["models"]["Phys"];
    phys["variables"]["gain"] = json!({"type": "parameter", "default": 1.0});
    let g = &mut phys["equations"][1];
    g["rhs"]["expr"] = op("*", json!(["gain", g["rhs"]["expr"]]));
    let files = planned_of(
        "concurrent",
        &column,
        &physics_host(4, 3),
        &physics_run_config(true),
    )
    .unwrap();
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
    let inputs = spec.step_inputs(&["Phys.gain".into()]).unwrap();
    let run = |gain, start: Option<&std::sync::Barrier>| {
        let mut start = start;
        spec.forward_with(&inputs, |_, rows| {
            rows.fill(gain);
            if let Some(start) = start.take() {
                start.wait();
            }
            Ok(())
        })
        .unwrap()
        .host_outputs
    };
    let a = run(1.0, None);
    let b = run(0.5, None);
    assert_ne!(a, b);
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let other = scope.spawn(|| run(0.5, Some(&start)));
        assert_eq!(run(1.0, Some(&start)), a);
        assert_eq!(other.join().unwrap(), b);
    });
}

/// The plan says which steps each document takes and where it is evaluated.
#[test]
fn the_plan_gives_the_steps_of_the_values_that_follow_the_host() {
    let files = planned_of(
        "physics-plan",
        &physics_column(),
        &physics_host(2, 1),
        &physics_run_config(true),
    )
    .unwrap();
    let plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
    let following = &plan["lifts"][0]["following"];
    let variables = |k: usize| -> Vec<&String> {
        let step = &following["steps"][k]["outputs"]["variables"];
        step.as_object().unwrap().keys().collect()
    };
    let documents = &following["documents"];
    let of = |name: &str| -> Vec<Vec<&String>> {
        let steps = documents[format!("derived/host.{name}.esm")]
            .as_array()
            .unwrap();
        steps
            .iter()
            .map(|k| variables(k.as_u64().unwrap() as usize))
            .collect()
    };
    assert_eq!(of("drag.rhs"), [["Phys.K"]]);
    assert_eq!(of("inner.map"), [["Phys.K"]]);
    // `G` reads `w`, which the wind gives once it has `K`.
    assert_eq!(of("both.map"), [["Phys.K"], ["Phys.G"]]);
    let when: Vec<(&str, &str, &str)> = following["evaluations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let of = |k: &str| e[k].as_str().unwrap_or("");
            (of("document"), of("node"), of("evaluated"))
        })
        .collect();
    for expected in [
        ("derived/host.both.map.esm", "root.0", "visit"),
        ("derived/host.drag.rhs.esm", "root.1", "step"),
        ("derived/host.fill.rhs.esm", "root.3", "stage"),
    ] {
        assert!(when.contains(&expected), "{expected:?} in {when:?}");
    }
}

/// The entries `invariant` of the recorded plan of `case`: the document, the
/// evaluations that share the values, and the values of each step.
fn invariant(files: &BTreeMap<String, Vec<u8>>) -> Vec<(String, String, Vec<Vec<String>>)> {
    let plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
    let following = &plan["lifts"][0]["following"];
    let values = |k: &Value| {
        let step = &following["steps"][k.as_u64().unwrap() as usize];
        let names = step["outputs"]["variables"].as_object().unwrap().keys();
        names.cloned().collect()
    };
    let entries = following["invariant"].as_array().into_iter().flatten();
    let entry = |e: &Value| {
        let of = |k: &str| e[k].as_str().unwrap().to_string();
        let steps = e["steps"].as_array().unwrap().iter().map(values);
        (of("document"), of("evaluated"), steps.collect())
    };
    entries.map(entry).collect()
}

/// How many times a run took the values of a step from an earlier evaluation.
fn taken_again(files: &BTreeMap<String, Vec<u8>>) -> usize {
    let plan = load_lifted_plan_files::<f64>(files, &DataOptions::default()).unwrap();
    let spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
    let before = earthsci_integrator::lifted::steps_taken_again();
    spec.forward().unwrap();
    earthsci_integrator::lifted::steps_taken_again() - before
}

/// A value that reads nothing a node changes is evaluated once each time the
/// node runs, whatever its steps and stages, and beside it a value that does
/// at each of them. The bits are those of the written form.
#[test]
fn what_a_node_does_not_change_is_evaluated_once_a_run() {
    let column = physics_column();
    // `fill` advances `S` in three steps of three stages.
    let rc = |recorded: bool| {
        let mut rc = physics_run_config(recorded);
        rc["schedule"]["sequence"][3] =
            json!({"leaf": ["fill", "fu", "fp"], "alg": "SSPRK33", "dt": 0.08});
        rc
    };
    let fill = |case: &str, doc: &Value, rc: &Value| {
        let files = planned_of(case, &column, doc, rc).unwrap();
        let mut of = invariant(&files);
        of.retain(|e| e.0 == "derived/host.fill.rhs.esm");
        let again = taken_again(&files);
        (of, again)
    };
    let once = |steps: &[&[&str]]| {
        let steps = steps
            .iter()
            .map(|s| s.iter().map(|x| x.to_string()).collect());
        vec![(
            "derived/host.fill.rhs.esm".to_string(),
            "visit".to_string(),
            steps.collect::<Vec<Vec<String>>>(),
        )]
    };
    // `K` and `G` read `T` and `Q` only.
    let doc = physics_host(4, 3);
    compare_of("invariant-both", &column, &doc, rc);
    let (of, again) = fill("invariant-both", &doc, &rc(true));
    assert_eq!(of, once(&[&["Phys.K"], &["Phys.G"]]));
    assert!(again > 0);
    // `G` reads `S`, which the leaf advances, or the time: only `K` is kept,
    // and the two are no longer in one step.
    for reads in ["S", "t"] {
        let doc = with_input("Phys.w", reads);
        let case = format!("invariant-{reads}");
        compare_of(&case, &column, &doc, rc);
        let (of, again) = fill(&case, &doc, &rc(true));
        assert_eq!(of, once(&[&["Phys.K"]]), "{case}");
        assert!(again > 0, "{case}");
    }
    // A parameter that the leaf sets to its step changes in its run too.
    let mut doc = with_input("Phys.w", "h");
    let wind = &mut doc["models"]["Wind"];
    wind["variables"]["h"] = json!({"type": "parameter", "default": 3.0});
    let bound = |recorded: bool| {
        let mut rc = rc(recorded);
        rc["schedule"]["sequence"][3]["bind_dt"] = json!({"Wind.h": "node"});
        rc
    };
    compare_of("invariant-bound", &column, &doc, bound);
    let (of, _) = fill("invariant-bound", &doc, &bound(true));
    assert_eq!(of, once(&[&["Phys.K"]]));
    let (of, _) = fill("invariant-unbound", &doc, &rc(true));
    assert_eq!(of, once(&[&["Phys.G", "Phys.K"]]), "no node sets it");
}

/// What an operator model on `_var` reads of the cells is the same for each
/// state it applies to, and is evaluated once for them, also where the node
/// changes it from one stage to the next.
#[test]
fn the_states_of_an_operator_share_what_they_read_of_the_cells() {
    let grid = ["x", "y", "lev"];
    let mut doc = transported(4, 3);
    doc["models"]["Phys"] =
        json!({"ref": "./column.esm", "model": "Phys", "lift_over": ["x", "y"]});
    let transport = &mut doc["models"]["Transport"];
    transport["variables"]["K"] = json!({"type": "parameter", "shape": grid, "default": 0.0});
    transport["equations"][0]["rhs"] = op("*", json!(["u", "_var", "K"]));
    let coupling = doc["coupling"].as_array_mut().unwrap();
    for (from, to) in [
        ("Wind.T", "Phys.T"),
        ("Wind.Q", "Phys.w"),
        ("Phys.K", "Transport.K"),
    ] {
        coupling.push(
            json!({"type": "variable_map", "from": from, "to": to, "transform": "param_to_var"}),
        );
    }
    let rc = |recorded: bool| {
        let mut rc = transported_run_config(recorded);
        rc["operators"]["transport"]["select"]["components"] = json!(["Transport", "Phys"]);
        rc
    };
    let column = physics_column();
    compare_of("invariant-states", &column, &doc, rc);
    let files = planned_of("invariant-states", &column, &doc, &rc(true)).unwrap();
    assert_eq!(
        invariant(&files),
        [(
            "derived/host.transport.rhs.esm".to_string(),
            "states".to_string(),
            vec![vec!["Phys.K".to_string()]]
        )]
    );
    assert!(taken_again(&files) > 0);
}

/// The plan lists a document of held inputs at the time the run samples them,
/// and none that the run does not evaluate.
#[test]
fn the_plan_lists_only_what_a_run_evaluates() {
    let listed = |case: &str, doc: &Value, rc: &Value| -> Vec<(String, String)> {
        let files = planned_of(case, &physics_column(), doc, rc).unwrap();
        let plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
        let entries = plan["lifts"][0]["following"]["evaluations"].as_array();
        let of = |e: &Value, k: &str| e[k].as_str().unwrap_or("").to_string();
        let all = entries.unwrap().iter();
        all.map(|e| (of(e, "document"), of(e, "evaluated")))
            .filter(|(document, _)| document.contains("host.fill."))
            .collect()
    };
    let entry = |kind: &str, when: &str| (format!("derived/host.fill.{kind}.esm"), when.into());
    let rc = physics_run_config(true);
    // An explicit method evaluates no Jacobian.
    assert_eq!(
        listed("listed", &physics_host(2, 1), &rc),
        [entry("rhs", "stage")]
    );
    // The held inputs are all taken at the start of the step.
    let start = [entry("held", "step"), entry("rhs", "stage")];
    let rc = start_run_config(true);
    assert_eq!(listed("listed-start", &physics_host(2, 1), &rc), start);
    // Beside averaged ones they have a document of their own.
    let average = [entry("rhs", "stage"), entry("step_start", "step")];
    let rc = average_run_config(true);
    assert_eq!(listed("listed-average", &averaged_host(2, 1), &rc), average);
}

/// What the steps do not serve is refused by name.
#[test]
fn a_read_of_a_following_value_that_no_step_serves_is_refused() {
    let refused = |case: &str, doc: &Value, rc: &Value, what: &[&str]| {
        let refused = planned_of(case, &physics_column(), doc, rc).unwrap_err();
        for what in what.iter().chain(&["unsupported_lift"]) {
            assert!(refused.contains(what), "{case}: {what} in {refused}");
        }
    };
    let doc = physics_host(2, 1);
    let rc = physics_run_config(true);
    // The Jacobian of a term that reads the value of a state it advances.
    let mut implicit = rc.clone();
    implicit["schedule"]["sequence"][1] = json!({
        "leaf": ["transport", "drag"], "alg": "BackwardEuler", "dt": 0.125, "linsolve": "gmres"
    });
    refused(
        "physics-implicit",
        &doc,
        &implicit,
        &["Jacobian", "Phys.K", "Wind.T"],
    );
    // A value that a node would hold through its step, by whose operator it is.
    let mut held = rc.clone();
    held["operators"]["drag"]["select"]["components"] = json!(["Drag"]);
    held["schedule"]["sequence"][1] = json!({
        "leaf": ["transport", "drag"], "alg": "SSPRK33", "dt": 0.125
    });
    refused(
        "physics-held",
        &doc,
        &held,
        &["drag", "Phys.K", "fill", "would hold it"],
    );
    // An evaluation at a part of the field.
    let mut grouped = rc.clone();
    grouped["schedule"]["sequence"][7] = json!({
        "subcycle": leaf("again", 0.125), "limits": [{"max": 0.125}], "group": ["lev"]
    });
    refused(
        "physics-grouped",
        &doc,
        &grouped,
        &["again", "parts of the field"],
    );
    // Cells that would choose their own steps; one step size for the field is
    // the run config's to ask for.
    let mut alone = rc.clone();
    let leaf = &mut alone["schedule"]["sequence"][7]["subcycle"]["sequence"][0];
    *leaf = json!({"leaf": "again", "alg": "Tsit5"});
    refused(
        "physics-alone",
        &doc,
        &alone,
        &["dt_scope", "root.5", "its own steps"],
    );
    let leaf = &mut alone["schedule"]["sequence"][7]["subcycle"]["sequence"][0];
    leaf["control"] = json!({"dt_scope": "global"});
    planned_of("physics-one-step", &physics_column(), &doc, &alone).unwrap();
    // A value that reads itself.
    let mut itself = doc.clone();
    let wind = itself["models"]["Wind"]["equations"]
        .as_array_mut()
        .unwrap();
    let of = wind.iter_mut().find(|e| e["lhs"] == "w_of").unwrap();
    of["rhs"] = json!(op("*", json!([0.5, "G"])));
    refused(
        "physics-itself",
        &itself,
        &rc,
        &["reads itself", "Phys.G", "Phys.w"],
    );
    // An input that changes while the cells hold it.
    for (case, reads, what) in [
        (
            "state",
            "a_back",
            "Column.a, a state that the cells advance",
        ),
        ("time", "t", "the time"),
    ] {
        let case = format!("physics-moving-{case}");
        let moving = with_input("Column.T", reads);
        refused(&case, &moving, &rc, &["Column.T", what]);
    }
}

/// Operator models on `_var` as the scalar operators of a split-explicit
/// node, another one on its last stage: they read values averaged over the
/// substeps, values of the same state at the start of the step, by the authored
/// name, and the length of the stage.
#[test]
fn operators_held_once_run_inside_a_split_explicit_node() {
    let grid = ["x", "y", "lev"];
    let at = |x: &str| op("index", json!([x, "i", "j", "k"]));
    let west = |x: &str| {
        let i = op("max", json!([op("-", json!(["i", 1])), 1]));
        op("index", json!([x, i, "j", "k"]))
    };
    let of = |lhs: Value, reads: &[&str], rhs: Value| json!({"lhs": lhs, "rhs": over(&grid, reads, rhs)});
    let mut doc = host(4, 3);
    let state = json!({"type": "unknown", "shape": grid, "default": 0.5});
    let observed = json!({"type": "unknown", "shape": grid});
    let input = json!({"type": "parameter", "shape": grid, "default": 0.0});
    let wind = &mut doc["models"]["Wind"];
    for (name, v) in [("u", &state), ("p", &state), ("face", &observed)] {
        wind["variables"][name] = v.clone();
    }
    let equations = wind["equations"].as_array_mut().unwrap();
    equations.push(of(d("u"), &["p"], op("*", json!([-3.0, at("p")]))));
    let pressure = json!([
        op("*", json!([3.0, at("u")])),
        op("*", json!([-0.7, at("p")]))
    ]);
    equations.push(of(d("p"), &["u", "p"], op("+", pressure)));
    equations.push(of(
        json!("face"),
        &["u"],
        op("+", json!([0.5, op("abs", json!([at("u")]))])),
    ));
    // `flux` depends on the state and on the averaged wind; `start` is the
    // state at the start of the step.
    let flux = of(
        json!("flux"),
        &["_var", "face"],
        op("*", json!([at("_var"), at("face")])),
    );
    let start = of(json!("start"), &["_var"], op("*", json!([1.0, at("_var")])));
    let moved = op("-", json!([west("flux"), at("flux")]));
    let least = op("/", json!([op("*", json!([-0.5, at("start")])), "dt"]));
    doc["models"]["Transport"] = json!({
        "variables": {"face": input, "flux": observed, "start": observed},
        "equations": [
            flux, start,
            of(d("_var"), &["flux", "start"], op("+", json!([moved, op("*", json!([0.01, at("start")]))])))
        ]
    });
    doc["models"]["Limited"] = json!({
        "variables": {
            "face": input, "flux": observed, "start": observed,
            "dt": {"type": "parameter", "default": 1.0}
        },
        "equations": [
            flux, start,
            of(d("_var"), &["flux", "start", "dt"], op("max", json!([moved, least])))
        ]
    });
    let coupling = doc["coupling"].as_array_mut().unwrap();
    for x in ["Transport", "Limited"] {
        coupling.push(
            json!({"type": "variable_map", "from": "Wind.face", "to": format!("{x}.face"),
            "transform": "param_to_var"}),
        );
        coupling.push(json!({"type": "operator_compose", "systems": ["Column", x]}));
    }
    let rc = |recorded: bool| {
        let mut rc = run_config(By::Coupling, recorded);
        for (name, variables) in [
            ("transport", json!(["Wind.Q"])),
            ("fu", json!(["Wind.u"])),
            ("fp", json!(["Wind.p"])),
            ("tracer", json!(["Wind.T"])),
        ] {
            rc["operators"][name] = json!({"select": {"variables": variables}});
        }
        rc["operators"]["species"] = json!({"select": {"components": ["Transport"]}});
        rc["operators"]["limited"] =
            json!({"select": {"components": ["Limited"]}, "bind_dt": {"Limited.dt": "node"}});
        rc["schedule"]["sequence"][0] = json!({"split_explicit": {
            "slow": "transport", "fast": ["fu", "fp"], "alg": "WRF_RK3", "substeps": 4,
            "fast_alg": {"forward_backward": {"vertical": "implicit", "epssm": 0.1}},
            "scalar": ["tracer", "species"], "scalar_last": ["tracer", "limited"],
            "average": ["Wind.face"], "step_start": ["Transport.start", "Limited.start"]
        }});
        rc
    };
    // One run config serves both forms: only `lifts` differs.
    let rc = |recorded: bool| {
        let mut rc = rc(recorded);
        rc["esm_integrator"] = json!("0.2.0");
        rc["lifts"] = json!(if recorded { "recorded" } else { "written" });
        rc
    };
    let (mut one, mut other) = (rc(true), rc(false));
    one.as_object_mut().unwrap().remove("lifts");
    other.as_object_mut().unwrap().remove("lifts");
    assert_eq!(one, other);
    compare("split-held-once", &doc, rc);

    // An authored name stands for its instances: naming them gives the same
    // plan, but for the run config's hash.
    let at = "/schedule/sequence/0/split_explicit/step_start";
    let naming = |names: Value| {
        let mut rc = rc(false);
        *rc.pointer_mut(at).unwrap() = names;
        planned_of("split-held-names", &column(), &doc, &rc)
    };
    let of = |names: Value| {
        let mut files = naming(names).unwrap();
        let mut plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
        plan["inputs"].as_object_mut().unwrap().remove("run_config");
        files.remove("plan.report.json");
        files.remove("plan.json");
        (plan, files)
    };
    assert_eq!(
        of(json!(["Transport.start", "Limited.start"])),
        of(json!([
            "Transport.Column.a.start",
            "Transport.Column.b.start",
            "Limited.Column.a.start",
            "Limited.Column.b.start"
        ]))
    );
    // A refusal is at the entry as written.
    let refused = naming(json!(["Transport.start", "Limited.start", "Wind.none"])).unwrap_err();
    assert!(
        refused.contains("split_explicit_invalid") && refused.contains(&format!("{at}/2")),
        "{refused}"
    );
    // A place that takes one name has no use for several instances.
    let mut single = rc(false);
    single["operators"]["back"]["map"] = json!({"Wind.Q": "Transport.start"});
    single["schedule"]["sequence"][3] = json!({"map": "back"});
    let refused = planned_of("split-held-single", &column(), &doc, &single).unwrap_err();
    assert!(refused.contains("Transport.start"), "{refused}");

    // The averaged wind is the same for every state, and is held once.
    let files = planned_of("split-held-plan", &column(), &doc, &rc(true)).unwrap();
    let plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
    let species = &plan["lifts"][0]["host"]["operators"]["species"];
    assert_eq!(species["applied"]["held_once"], json!(["Wind.face"]));
    assert_eq!(species["held"].as_array().unwrap().len(), 2);
}

/// A component that is not lifted gives a state of the cells its start value,
/// with a transport of that state and without one.
#[test]
fn start_values_from_the_host_have_the_bits_of_the_written_form() {
    let grid = ["x", "y", "lev"];
    let start = json!({
        "variables": {"first": {"type": "unknown", "shape": grid}},
        "equations": [
            {"lhs": "first", "rhs": over(&grid, &[], op("+", json!([
                0.5, op("*", json!([0.125, "i"])), op("*", json!(["j", "k"]))
            ])))},
            {"lhs": op("ic", json!(["Column.b"])), "rhs": "first"}
        ]
    });
    let mut moved = transported(4, 3);
    moved["models"]["Start"] = start.clone();
    compare("started-moved", &moved, transported_run_config);
    let mut still = host(4, 3);
    still["models"]["Start"] = start;
    let still_rc = |recorded| run_config(By::Coupling, recorded);
    compare("started-still", &still, still_rc);

    // A cell's own value takes its place.
    let files = planned_of("started-set", &column(), &still, &still_rc(true)).unwrap();
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let mut spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
    let before = recorded(&spec);
    let own = json!({"Column.b": [2.0, 2.0, 2.0]});
    spec.set(0, own.as_object().unwrap()).unwrap();
    let after = recorded(&spec);
    let n = spec.cells();
    for (d, (x, y)) in before["Column.b"][0]
        .iter()
        .zip(&after["Column.b"][0])
        .enumerate()
    {
        assert_eq!(*y, if d % n == 0 { 2.0 } else { *x });
    }

    // What the host's `ic` equation reads is not a value of the cells.
    let mut read = still.clone();
    read["models"]["Start"]["equations"][0]["rhs"] = json!("Column.a_out");
    let refusal = planned_of("started-read", &column(), &read, &still_rc(true)).unwrap_err();
    assert!(refusal.contains("unsupported_lift"), "{refusal}");
    assert!(refusal.contains("Column.a_out"), "{refusal}");
}

/// A state both sides have is set in the cells.
#[test]
fn a_shared_state_is_not_set_through_the_host() {
    let rc = transported_run_config(true);
    let files = planned_of("transported-set", &column(), &transported(2, 1), &rc).unwrap();
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let mut spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
    let before = recorded(&spec);
    let values = json!({"Column.a": vec![vec![vec![2.0; 3]; 1]; 2]});
    let refusal = spec.set_host(values.as_object().unwrap()).unwrap_err();
    assert!(
        refusal.to_string().contains("set in each cell"),
        "{refusal}"
    );
    // A map gives `a` its value in each step.
    let own = json!({"Column.b": [2.0, 2.0, 2.0]});
    spec.set(0, own.as_object().unwrap()).unwrap();
    let after = recorded(&spec);
    // The transport carries the first cell's change to the second.
    assert_ne!(before["Column.b"][2][1], after["Column.b"][2][1]);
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

    /// A state both sides have is written once, as the cells'.
    #[test]
    fn of_shared_states() {
        let rc = |recorded: bool| {
            let mut rc = transported_run_config(recorded);
            rc["step"]["hit"] = json!(["output"]);
            rc["output"] = json!({"saveat": 0.5, "sinks": [
                {"path": "out.zarr", "group": "all", "saveat": 0.25}
            ]});
            rc
        };
        written_and_recorded("shared-states", &transported(4, 3), rc, 5);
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
