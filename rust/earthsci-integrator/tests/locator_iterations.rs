//! The root finding of located switches (spec/methods.md §18.6, D214) on
//! variants of toy_regime_locate (spec/toy-problems.md §1.19): a switch at
//! a trial's start, where no switching function can locate it, and a
//! switching function that jumps where its regime switches. The location
//! iterates are counted by the process (`locate_stats`), so this file
//! holds one test.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{locate_stats, ForwardRun, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_regime_locate")
}

fn inputs() -> (Value, Value) {
    let rc: Value =
        serde_json::from_slice(&std::fs::read(fixture().join("locate.run.json")).unwrap()).unwrap();
    let model = serde_json::from_slice(
        &std::fs::read(fixture().join(rc["model"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    (rc, model)
}

fn run(test: &str, mut rc: Value, model: &Value) -> (ForwardRun<f64>, RunSpec<f64>) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("locator_iterations")
        .join(test);
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    rc["model"] = json!("model.esm");
    std::fs::write(src.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
    std::fs::write(src.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&src.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{test}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{test}: load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{test}: run spec: {e}"));
    spec.set_threads(1);
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{test}: forward: {e}"));
    (out, spec)
}

fn last(run: &ForwardRun<f64>, spec: &RunSpec<f64>, name: &str) -> Vec<f64> {
    let u = &run.outputs.last().unwrap().1;
    spec.problem
        .variables
        .iter()
        .enumerate()
        .filter(|(_, v)| *v == name)
        .map(|(j, _)| u[j])
        .collect()
}

/// The located switches of a run and their iterates.
fn counted(test: &str, rc: Value, model: &Value) -> (ForwardRun<f64>, RunSpec<f64>, u64, u64) {
    let (l0, _, i0) = locate_stats();
    let (out, spec) = run(test, rc, model);
    let (l1, _, i1) = locate_stats();
    (out, spec, l1 - l0, i1 - i0)
}

/// Within the bracket and the margin past a switch (D312, D303): 2e-4 of a
/// trial of at most 1, times the slope's change, 3.
fn check_x(out: &ForwardRun<f64>, spec: &RunSpec<f64>) {
    for (x, exact) in last(out, spec, "Box.x").into_iter().zip([5.0, 7.0]) {
        assert!((x - exact).abs() <= 6e-4, "x {x} vs {exact}");
    }
}

#[test]
fn location_iterates() {
    // The fixture: `on` and `fast` switch in mid-trial, located by their
    // switching functions `x - xc` and `y - yc`.
    let (rc, model) = inputs();
    let (out, spec, n, it) = counted("fixture", rc, &model);
    check_x(&out, &spec);
    assert_eq!(n, 4, "located switches");
    // D212's Illinois regula falsi took 64.
    assert!(it <= 20, "{it} iterates for {n} switches");

    // A switch near the trial's start: y starts at yc, `fast` is 0 there
    // and 1 as soon as y has decreased by its rounding. `y - yc` is zero
    // at the start, so `fast` has no monitor: the probes at the trial's
    // ends and the geometric splits find it from its distance to the
    // start, not the trial's size.
    let (rc, mut model) = inputs();
    model["models"]["Box"]["variables"]["y"]["default"] = json!(0.5);
    let (out, spec, n, it) = counted("start", rc, &model);
    check_x(&out, &spec);
    for (y, k) in last(&out, &spec, "Box.y").into_iter().zip([2.0f64, 50.0]) {
        let exact = 0.5 * (-4.0 * k).exp();
        assert!((y - exact).abs() <= 1e-2 * exact + 1e-7, "y {y} vs {exact}");
    }
    assert_eq!(n, 4, "located switches");
    // D212's bisection took 139.
    assert!(it <= 32, "{it} iterates for {n} switches");

    // A switching function that jumps at its switch: `slow` = (y + d fast
    // < ys), d = -1/2, ys = 1/4, switches with `fast` (at y = yc, its
    // switching function y + d fast - ys goes from 1/4 to -1/4), and y
    // then decays three times as fast. Its jump steers no iterate.
    let (mut rc, mut model) = inputs();
    let b = &mut model["models"]["Box"];
    b["variables"]["slow"] = json!({
        "type": "unknown", "shape": ["cell"], "units": "1",
        "description": "1 where y + d fast < ys, else 0: switches with fast, its switching function jumping there"
    });
    b["variables"]["d"] = json!({"type": "parameter", "default": -0.5});
    b["variables"]["ys"] = json!({"type": "parameter", "default": 0.25});
    let eqs = b["equations"].as_array_mut().unwrap();
    eqs.push(json!({"lhs": "slow", "rhs": {"op": "ifelse", "args": [
        {"op": "<", "args": [{"op": "+", "args": ["y", {"op": "*", "args": ["d", "fast"]}]}, "ys"]}, 1, 0]}}));
    let dy = eqs
        .iter_mut()
        .find(|e| e["lhs"]["op"] == json!("D") && e["lhs"]["args"] == json!(["y"]))
        .unwrap();
    dy["rhs"]["expr"]["args"][2]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "index", "args": ["slow", "i"]}));
    let tol = &mut rc["schedule"]["sequence"][0]["tolerance"];
    tol["hold"] = json!(["Box.fast", "Box.on", "Box.slow"]);
    tol["locate"] = json!(["Box.on", "Box.fast", "Box.slow"]);
    let (out, spec, n, it) = counted("jump", rc, &model);
    check_x(&out, &spec);
    for (y, k) in last(&out, &spec, "Box.y").into_iter().zip([2.0f64, 50.0]) {
        let ts = std::f64::consts::LN_2 / k;
        let exact = 0.5 * (-3.0 * k * (2.0 - ts)).exp();
        assert!((y - exact).abs() <= 1e-2 * exact + 1e-7, "y {y} vs {exact}");
    }
    assert_eq!(n, 4, "located switches");
    // D212's Illinois regula falsi, steered by the jump, took 226.
    assert!(it <= 24, "{it} iterates for {n} switches");
}
