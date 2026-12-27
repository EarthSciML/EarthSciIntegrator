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

// Profiling is process-wide.
static PROFILE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn trial(start: i32, initial: f64, adaptive: bool, max: f64) -> RunSpec<f64> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_regime_switch");
    let read = |p: &Path| -> Value { serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap() };
    let mut rc = read(&fixture.join("hold.run.json"));
    let mut model = read(&fixture.join(rc["model"].as_str().unwrap()));
    let model_box = &mut model["models"]["Box"];
    model_box["variables"]["y"]["default"] = json!(initial);
    let eq = model_box["equations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|e| e["lhs"]["args"] == json!(["y"]))
        .unwrap();
    eq["rhs"]["expr"] = json!({"op": "-", "args": [
        1e4, {"op": "exp", "args": [{"op": "index", "args": ["y", "i"]}]}]});
    let node = &mut rc["schedule"]["sequence"][0];
    node["limits"] = json!([{"max": max}]);
    node["tolerance"]["abstol"] = json!({"Box.x": 1e-8, "Box.y": 1e6});
    model["solver"]["time_span"]["start"] = json!(start);
    if adaptive {
        let leaf = &mut node["subcycle"]["sequence"][0];
        leaf.as_object_mut().unwrap().remove("dt");
        leaf["control"]["dt0"] = json!(0.1);
    }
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
    RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap()
}

#[test]
fn a_trial_with_a_non_finite_state_is_rejected() {
    let _guard = PROFILE.lock().unwrap();
    let spec = trial(0, -1000.0, false, 1.0);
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

#[test]
fn only_fixed_steps_retry_before_reporting_the_leaf_failure() {
    use earthsci_integrator::profile;
    // exp(1000) overflows at every size. Start away from zero so the
    // adaptive controller reaches machine precision after a few reductions.
    let _guard = PROFILE.lock().unwrap();
    for adaptive in [false, true] {
        let spec = trial(1, 1000.0, adaptive, 1.0);
        profile::reset();
        profile::set_enabled(true);
        let err = spec
            .forward_with_history(&spec.u0(), &spec.problem.p)
            .err()
            .unwrap();
        profile::set_enabled(false);
        let msg = err.to_string();
        assert!(
            msg.contains("leaf ") && msg.contains("(ROS2) returned Unstable"),
            "{msg}"
        );
        let trials = profile::report()["subcycles"][0]["trials_by_group"][0]
            .as_u64()
            .unwrap();
        assert!(if adaptive { trials == 1 } else { trials > 1 }, "{trials}");
    }
}

#[test]
fn an_adaptive_leaf_that_fails_before_any_rejection_is_not_retried() {
    use earthsci_integrator::profile;
    let _guard = PROFILE.lock().unwrap();
    // A trial of two units of the last place of t = 1: its halves are one
    // unit long, and an adaptive leaf refuses such a first step at once.
    let spec = trial(1, 0.0, true, 2.0 * f64::EPSILON);
    profile::reset();
    profile::set_enabled(true);
    let err = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .err()
        .unwrap();
    profile::set_enabled(false);
    let msg = err.to_string();
    assert!(msg.contains("(ROS2) returned Unstable"), "{msg}");
    let report = profile::report();
    let count = |k: &str| report["subcycles"][0][k][0].as_u64().unwrap();
    assert_eq!(count("trials_by_group"), 1);
    assert_eq!(count("rejected_by_group"), 0);
    assert!(report["leaves"]
        .as_array()
        .unwrap()
        .iter()
        .all(|l| l["rejected"] == 0));
}
