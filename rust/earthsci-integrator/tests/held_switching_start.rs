//! The start of an adaptive leaf that has both a held input and a switching
//! surface: the held inputs are taken first, then the side on which each
//! surface starts is decided (spec/plan.md §5.4.1, spec/methods.md §16.3),
//! since that decision evaluates the right-hand side. The shared fixture
//! `plans/fixtures/held_switching_start`.

use earthsci_integrator::conformance::{check_replay, Outcome};
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/held_switching_start")
}

fn json_of(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// [`run_config`] of the fixture's run config `case`.
fn run(
    tag: &str,
    case: &str,
    model: &Value,
) -> (Result<ForwardRun<f64>, String>, HashMap<String, usize>) {
    let rc = json_of(&fixture().join(format!("{case}.run.json")));
    run_config(tag, rc, model)
}

/// The forward run of `rc` on `model` from `M.x = 1`, and the model's states'
/// positions.
fn run_config(
    tag: &str,
    mut rc: Value,
    model: &Value,
) -> (Result<ForwardRun<f64>, String>, HashMap<String, usize>) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("held_switching_start")
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    rc["model"] = "model.esm".into();
    std::fs::write(dir.join("model.esm"), model.to_string()).unwrap();
    std::fs::write(dir.join("run.json"), rc.to_string()).unwrap();
    let out = dir.join("plan");
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{tag}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{tag}: load: {e}"));
    let at = ["M.x", "S.c", "Rad.y"].map(|v| (v.to_string(), lp.state_dofs[v][0]));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{tag}: run spec: {e}"));
    let at: HashMap<String, usize> = at.into();
    let (mut u0, p) = (spec.u0(), spec.problem.p.clone());
    u0[at["M.x"]] = 1.0;
    let fwd = spec
        .forward_with_history(&u0, &p)
        .map_err(|e| e.to_string());
    if let Ok(fwd) = &fwd {
        let replayed = check_replay(&spec, fwd, &u0, &p);
        assert!(
            matches!(replayed, Outcome::Pass(_)),
            "{tag}: replay: {replayed:?}"
        );
    }
    (fwd, at)
}

/// `x` starts exactly on the surface `x > 1` and its rate, the held value
/// 0.5, carries it upward on either side, so the leaf starts on the side
/// above, not on the one the comparison takes there as written. Started on
/// the other, its first step is the crossing located within rounding of the
/// start.
#[test]
fn a_leaf_starts_on_the_side_its_held_value_carries_it_to() {
    let model = json_of(&fixture().join("model.esm"));
    for case in ["rodas4", "tsit5"] {
        let (fwd, at) = run(case, case, &model);
        let fwd = fwd.unwrap_or_else(|e| panic!("{case}: {e}"));
        let end = &fwd.outputs.last().unwrap().1;
        for (v, want) in [("M.x", 1.5), ("S.c", 2.0), ("Rad.y", 0.5)] {
            let got = end[at[v]];
            assert!((got - want).abs() <= 1e-12, "{case}: {v} = {got:?}");
        }
        let TapeRecord::Leaf { steps, .. } = &fwd.tape.records[0] else {
            panic!("{case}: {:?}", fwd.tape.records[0]);
        };
        let first = steps[0][1];
        assert!(first > 1e-6, "{case}: a first step of {first:e}");
    }
}

/// A fault in the decision's own evaluation, with the held value there,
/// stops the run with its message.
#[test]
fn a_fault_while_the_side_is_decided_stops_the_run() {
    let mut model = json_of(&fixture().join("model.esm"));
    model["index_sets"] = json!({"k": {"kind": "interval", "size": 2}});
    model["models"]["M"]["variables"]["x"]["default"] = 0.0.into();
    let s = &mut model["models"]["S"];
    s["variables"]["T"] = json!({"type": "parameter", "shape": ["k"], "default": [1.0, 1.0]});
    // At x = 1, where the run starts, the comparison is false as written and
    // element 3 of T does not exist. The load evaluates the document at the
    // model's own initial state, x = 0.
    let third = json!({"op": "index", "args": ["T", {"op": "+", "args": ["M.x", 2]}]});
    let rhs = &mut s["equations"][0]["rhs"];
    rhs["args"][2] = third;
    // The decay gives the operator a band, which the planner asks for.
    *rhs = json!({"op": "-", "args": [rhs.take(), "c"]});
    for case in ["rodas4", "tsit5"] {
        let (fwd, _) = run(&format!("fault_{case}"), case, &model);
        let e = fwd
            .err()
            .unwrap_or_else(|| panic!("{case}: the fault was not raised"));
        for part in [
            "deciding the sides of its switching surfaces at t = 0.0",
            "operator s: its right-hand-side document",
        ] {
            assert!(e.contains(part), "{case}: {e}");
        }
    }
}

#[test]
fn a_failed_hold_reports_the_original_document() {
    let mut model = json_of(&fixture().join("model.esm"));
    model["index_sets"] = json!({"k": {"kind": "interval", "size": 2}});
    model["models"]["M"]["variables"]["x"]["default"] = 0.0.into();
    let rad = &mut model["models"]["Rad"];
    rad["variables"]["T"] = json!({"type": "parameter", "shape": ["k"], "default": [0.5, 0.5]});
    rad["equations"][0]["rhs"] =
        json!({"op": "index", "args": ["T", {"op": "+", "args": ["M.x", 2]}]});
    let (fwd, _) = run("hold_fault", "tsit5", &model);
    let e = fwd.expect_err("the hold should fail");
    assert!(e.contains("operator m: its held-values document"), "{e}");
    assert!(e.contains("deciding the sides"), "{e}");
}

#[test]
fn a_fault_on_the_opposite_side_at_a_crossing_stops_the_run() {
    let mut model = json_of(&fixture().join("model.esm"));
    model["index_sets"] = json!({"k": {"kind": "interval", "size": 2}});
    let s = &mut model["models"]["S"];
    s["variables"]["T"] = json!({"type": "parameter", "shape": ["k"], "default": [1.0, 1.0]});
    let rhs = &mut s["equations"][0]["rhs"];
    // x reaches 1.25 at t = 0.5. Only the upper side reads T[y + 2],
    // where y remains 1 throughout this leaf.
    rhs["args"][0]["args"][1] = 1.25.into();
    rhs["args"][1] = json!({"op":"index","args":["T", {"op":"+","args":["Rad.y",2]}]});
    *rhs = json!({"op":"-", "args":[rhs.take(),"c"]});
    let (fwd, _) = run("cross_fault", "tsit5", &model);
    let e = fwd.expect_err("the crossing should fail");
    assert!(
        e.contains("deciding the sides of its switching surfaces at t = 0.5"),
        "{e}"
    );
    assert!(
        e.contains("operator s: its right-hand-side document"),
        "{e}"
    );
}

/// The accepted steps `(t, h)` of the `k`-th leaf record.
fn steps(fwd: &ForwardRun<f64>, k: usize) -> Vec<(f64, f64)> {
    let mut leaves = fwd.tape.records.iter().filter_map(|r| match r {
        TapeRecord::Leaf { steps, .. } => Some(steps.iter().map(|s| (s[0], s[1])).collect()),
        _ => None,
    });
    leaves.nth(k).expect("a leaf record")
}

/// `x` moves only by the frozen operator `m`, whose sum is part of the field
/// the starting side is decided from (spec/run-config.md §4.6).
#[test]
fn a_leaf_starts_on_the_side_its_frozen_operator_carries_it_to() {
    let model = json_of(&fixture().join("model.esm"));
    for case in ["rodas4", "tsit5"] {
        let mut rc = json_of(&fixture().join(format!("{case}.run.json")));
        let leaf = &mut rc["schedule"]["sequence"][0];
        leaf["leaf"] = "s".into();
        leaf["frozen"] = json!(["m"]);
        let (fwd, at) = run_config(&format!("frozen_{case}"), rc, &model);
        let fwd = fwd.unwrap_or_else(|e| panic!("{case}: {e}"));
        let end = &fwd.outputs.last().unwrap().1;
        assert!((end[at["M.x"]] - 1.5).abs() <= 1e-12, "{case}: {end:?}");
        assert!((end[at["S.c"]] - 2.0).abs() <= 1e-12, "{case}: {end:?}");
        let first = steps(&fwd, 0)[0].1;
        assert!(first > 1e-6, "{case}: a first step of {first:e}");
    }
}

/// The frozen `m` fires at t = 1.5, inside the first step of the leaf's second
/// invocation, and carries `x` off the surface for that whole step: the side
/// is decided from the sum the step takes, so no crossing is located.
#[test]
fn a_firing_inside_the_first_step_decides_the_side() {
    let mut model = json_of(&fixture().join("model.esm"));
    model["solver"]["time_span"]["end"] = 2.into();
    model["models"]["Rad"]["variables"]["y"]["default"] = 0.into();
    model["models"]["Rad"]["equations"][1]["rhs"] = 4.into();
    let mut rc = json_of(&fixture().join("rodas4.run.json"));
    let leaf = &mut rc["schedule"]["sequence"][0];
    leaf["leaf"] = "s".into();
    leaf["control"]["dt0"] = 1.into();
    leaf["control"]["maxiters"] = 2.into();
    leaf["frozen"] = json!([{"every": "m", "period": 2, "phase": 1.5, "hold": "tendency"}]);
    let (fwd, at) = run_config("every", rc, &model);
    let fwd = fwd.unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(steps(&fwd, 2), [(1.0, 1.0)]);
    let end = &fwd.outputs.last().unwrap().1;
    for (v, want) in [("M.x", 3.0), ("Rad.y", 8.0), ("S.c", 3.0)] {
        assert!((end[at[v]] - want).abs() <= 1e-12, "{v} = {:?}", end[at[v]]);
    }
}

/// The first attempt of the second invocation holds the firing at t = 1.5 and
/// is rejected; its retry ends before 1.5 and leaves the firing out. The retry
/// decides the side again, from the sum it takes: `x` rests on the surface,
/// where the comparison is false, until the step that holds the firing.
#[test]
fn a_retry_that_leaves_out_a_firing_decides_the_side_again() {
    let mut model = json_of(&fixture().join("model.esm"));
    model["solver"]["time_span"]["end"] = 2.into();
    model["models"]["Rad"]["variables"]["y"]["default"] = 0.into();
    model["models"]["Rad"]["equations"][1]["rhs"] = 4.into();
    // y is 0 in the first invocation and 4 in the second, where z's rate makes
    // the leaf reject its first attempt.
    let s = &mut model["models"]["S"];
    s["variables"]["z"] = json!({"type": "unknown", "units": "1", "default": 0.0});
    let rate = json!({"op": "sin", "args": [{"op": "*", "args": [40, "t"]}]});
    s["equations"].as_array_mut().unwrap().push(json!({
        "lhs": {"op": "D", "args": ["z"], "wrt": "t"},
        "rhs": {"op": "*", "args": ["Rad.y", rate]}
    }));
    let mut rc = json_of(&fixture().join("rodas4.run.json"));
    let leaf = &mut rc["schedule"]["sequence"][0];
    leaf["leaf"] = "s".into();
    leaf["control"]["dt0"] = 1.into();
    leaf["frozen"] = json!([{"every": "m", "period": 2, "phase": 1.5, "hold": "tendency"}]);
    let (fwd, at) = run_config("retry", rc, &model);
    let fwd = fwd.unwrap_or_else(|e| panic!("{e}"));
    let steps = steps(&fwd, 2);
    assert!(steps[0].1 < 0.5, "a first attempt of 1 is rejected");
    // c's rate is 1 up to the step that holds the firing at 1.5 and 2 after
    // it: 1 + 0.5 + 1. Decided for the first attempt alone, it would be 2
    // from t = 1 on, and c would end at 3.
    // The crossing is located with the frozen sum of each trial step, so the
    // located step ends where the firing enters.
    assert!(
        steps.iter().any(|(t, h)| (t + h - 1.5).abs() <= 1e-12),
        "no step ends at the firing: {steps:?}"
    );
    let got = fwd.outputs.last().unwrap().1[at["S.c"]];
    assert!((got - 2.5).abs() <= 1e-9, "S.c = {got:?}");
}

#[test]
fn a_leaf_bound_hold_uses_the_first_attempt_size() {
    let mut model = json_of(&fixture().join("model.esm"));
    let rad = &mut model["models"]["Rad"];
    rad["variables"]["h"] = json!({"type":"parameter", "units":"1", "default":1.0});
    rad["equations"][0]["rhs"] = json!({"op":"-", "args":["h", 0.5]});
    let mut rc = json_of(&fixture().join("tsit5.run.json"));
    let leaf = &mut rc["schedule"]["sequence"][0];
    leaf["bind_dt"] = json!({"Rad.h":"leaf"});
    leaf["control"]["dt0"] = 0.25.into();
    // The held rate is negative for the first attempt, positive for dtmax.
    let (fwd, _) = run_config("bound_hold", rc, &model);
    assert_eq!(steps(&fwd.unwrap(), 0)[0], (0.0, 0.25));
}

#[test]
fn a_short_carried_proposal_leaves_a_later_firing_alone() {
    let mut model = json_of(&fixture().join("model.esm"));
    model["solver"]["time_span"]["end"] = 2.into();
    model["index_sets"] = json!({"k": {"kind":"interval", "size":2}});
    // The frozen rate holds x on the surface. Evaluating it at t = 1
    // would read past T, but the firing belongs to a later step.
    let m = &mut model["models"]["M"];
    m["variables"]["T"] = json!({"type":"parameter","shape":["k"],"default":[0.0,0.0]});
    let index = json!({"op":"ifelse","args":[{"op":"==","args":["t",1]},3,1]});
    m["equations"][0]["rhs"] = json!({"op":"index","args":["T",index]});
    // Keep the controller's proposal short across the invocation boundary.
    let s = &mut model["models"]["S"];
    s["variables"]["z"] = json!({"type":"unknown","units":"1","default":0.0});
    s["equations"].as_array_mut().unwrap().push(json!({
        "lhs":{"op":"D","args":["z"],"wrt":"t"},
        "rhs":{"op":"sin","args":[{"op":"*","args":[40,"t"]}]}
    }));
    let mut rc = json_of(&fixture().join("tsit5.run.json"));
    let leaf = &mut rc["schedule"]["sequence"][0];
    leaf["leaf"] = "s".into();
    leaf["control"]["dt0"] = 1.into();
    leaf["frozen"] = json!([{"every":"m","period":2,"phase":1.5,"hold":"tendency"}]);
    let (fwd, _) = run_config("short_proposal", rc, &model);
    assert!(steps(&fwd.unwrap(), 2)[0].1 < 0.5);
}
