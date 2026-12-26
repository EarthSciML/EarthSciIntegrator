//! A trial of a grouped subcycle whose leaf gives a non-finite state is
//! rejected and shrunk (spec/methods.md §18.3), on toy_regime_switch
//! (spec/toy-problems.md §1.18) with `y' = 1e4 - exp(y)`, `y(0) = -1000`,
//! and a loose tolerance on `y`: near `y = 0` the pair over the rest of the
//! macro step puts a stage where the exponential overflows.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

#[test]
fn a_trial_with_a_non_finite_state_is_rejected() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_regime_switch");
    let read = |p: &Path| -> Value { serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap() };
    let mut rc = read(&fixture.join("hold.run.json"));
    let mut model = read(&fixture.join(rc["model"].as_str().unwrap()));
    let model_box = &mut model["models"]["Box"];
    model_box["variables"]["y"]["default"] = json!(-1000.0);
    let eq = model_box["equations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|e| e["lhs"]["args"] == json!(["y"]))
        .unwrap();
    eq["rhs"]["expr"] = json!({"op": "-", "args": [
        1e4, {"op": "exp", "args": [{"op": "index", "args": ["y", "i"]}]}]});
    let node = &mut rc["schedule"]["sequence"][0];
    node["limits"] = json!([{"max": 1.0}]);
    node["tolerance"]["abstol"] = json!({"Box.x": 1e-8, "Box.y": 1e6});
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("unstable_trial");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), model.to_string()).unwrap();
    rc["model"] = json!("model.esm");
    std::fs::write(dir.join("run.json"), rc.to_string()).unwrap();
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap();
    let lp = load_plan::<f64>(&dir.join("plan")).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    let u = &out.outputs.last().unwrap().1;
    for (v, y) in spec.problem.variables.iter().zip(u) {
        if v == "Box.y" {
            assert!((y - 1e4f64.ln()).abs() <= 1e-2, "y {y}");
        }
    }
}
