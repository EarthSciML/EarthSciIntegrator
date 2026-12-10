//! Located regime switches (spec/methods.md §18.6, D212) on
//! toy_regime_locate (spec/toy-problems.md §1.18): a grouped subcycle's
//! step-doubling trials hold the regimes `tolerance.locate` names at their
//! trial-start values, and a trial whose end is in another regime is
//! located: the switch is found by root finding on the switching
//! functions, a trial ends there and the next starts in the new regime.
//! `Box.on` is written through an operator definition, `Box.fast`
//! elementwise.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_regime_locate")
}

fn scratch(parts: &[&str]) -> PathBuf {
    let mut d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("located_switches_runtime");
    for p in parts {
        d = d.join(p);
    }
    d
}

fn inputs(case: &str) -> (Value, Value) {
    let rc: Value =
        serde_json::from_slice(&std::fs::read(fixture().join(format!("{case}.run.json"))).unwrap())
            .unwrap();
    let model = serde_json::from_slice(
        &std::fs::read(fixture().join(rc["model"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    (rc, model)
}

fn write_inputs(dir: &Path, mut rc: Value, model: &Value) -> PathBuf {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    rc["model"] = json!("model.esm");
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
    let path = dir.join("run.json");
    std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
    path
}

fn run(rc: &Path, dir: &Path, threads: usize) -> (ForwardRun<f64>, RunSpec<f64>, Value) {
    let _ = std::fs::remove_dir_all(dir);
    plan(rc, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir))
        .unwrap_or_else(|e| panic!("{}: plan: {e}", rc.display()));
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("{}: load: {e}", dir.display()));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{}: run spec: {e}", dir.display()));
    spec.set_threads(threads);
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{}: forward: {e}", dir.display()));
    (out, spec, plan_json)
}

fn run_case(test: &str, rc: Value, model: &Value) -> (ForwardRun<f64>, RunSpec<f64>, Value) {
    let dir = scratch(&[test]);
    let path = write_inputs(&dir.join("src"), rc, model);
    run(&path, &dir.join("plan"), 1)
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

/// The plan carries `locate` and one switching function per regime, and
/// the switching document reaches `on`'s comparison through a derived
/// definition of `above`, applied with the reference's own bindings.
#[test]
fn switching_document_is_planned() {
    let (rc, model) = inputs("locate");
    let dir = scratch(&["planned"]);
    let path = write_inputs(&dir.join("src"), rc, &model);
    let out = dir.join("plan");
    let _ = std::fs::remove_dir_all(&out);
    plan(&path, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap();
    let p: Value = serde_json::from_slice(&std::fs::read(out.join("plan.json")).unwrap()).unwrap();
    let tol = &p["schedule"]["sequence"][0]["tolerance"];
    assert_eq!(tol["locate"], json!(["Box.on", "Box.fast"]), "{tol}");
    assert_eq!(tol["switching"], json!(["Box.on", "Box.fast"]), "{tol}");
    let d = p["derived"]["derived/trials.switching.esm"].clone();
    assert_eq!(d["kind"], json!("switching"), "{d}");
    let doc = std::fs::read_to_string(out.join("derived/trials.switching.esm")).unwrap();
    assert!(doc.contains("above__switching_1"), "{doc}");
    // Nothing expanded: the definition `above` keeps its body, and the
    // switching function refers to the derived definition by name.
    let v: Value = serde_json::from_str(&doc).unwrap();
    let ops = &v["models"]["FrozenEval"]["operators"]["above__switching_1"];
    assert_eq!(ops["params"], json!(["v", "c"]), "{ops}");
    assert_eq!(ops["body"], json!({"op": "-", "args": ["v", "c"]}), "{ops}");
}

/// Located, x reaches the exact (5, 7): each trial's slope is that of its
/// regime, and the trial that crosses ends at the switch. Held only, x is
/// off by up to a substep's change of slope.
#[test]
fn located_switch_is_exact() {
    let (rc, model) = inputs("locate");
    let (out, spec, _) = run_case("locate", rc, &model);
    for (x, exact) in last(&out, &spec, "Box.x").into_iter().zip([5.0, 7.0]) {
        assert!((x - exact).abs() <= 1e-9, "x {x} vs {exact}");
    }
    // y: e^{-kt} until y = yc = 1/2 at t* = ln 2 / k, then twice as fast.
    for (y, k) in last(&out, &spec, "Box.y").into_iter().zip([2.0f64, 50.0]) {
        let ts = std::f64::consts::LN_2 / k;
        let exact = 0.5 * (-2.0 * k * (2.0 - ts)).exp();
        assert!(
            (y - exact).abs() <= 1e-2 * exact + 1e-7,
            "y {y} vs {exact} (k {k})"
        );
    }
    let (rc, model) = inputs("hold");
    let (held, hspec, _) = run_case("hold", rc, &model);
    let err = |o: &ForwardRun<f64>, s: &RunSpec<f64>| {
        last(o, s, "Box.x")
            .into_iter()
            .zip([5.0, 7.0])
            .map(|(x, e): (f64, f64)| (x - e).abs())
            .fold(0.0, f64::max)
    };
    assert!(
        err(&held, &hspec) > 1e3 * err(&out, &spec).max(1e-12),
        "held {}",
        err(&held, &hspec)
    );
}

/// Tighter tolerances converge on y: each tenfold tightening of reltol
/// takes the error down.
#[test]
fn located_runs_converge() {
    let mut e = Vec::new();
    for reltol in [1e-3, 1e-4, 1e-5] {
        let (mut rc, model) = inputs("locate");
        rc["schedule"]["sequence"][0]["tolerance"]["reltol"] = json!(reltol);
        let (out, spec, _) = run_case(&format!("conv_{reltol}"), rc, &model);
        let y = last(&out, &spec, "Box.y")[0];
        let ts = std::f64::consts::LN_2 / 2.0;
        let exact = 0.5 * (-4.0 * (2.0 - ts)).exp();
        e.push((y - exact).abs() / exact);
    }
    assert!(e[0] > e[1] && e[1] > e[2], "errors {e:?}");
}

/// The located run on several threads gives the run on one, bit for bit.
#[test]
fn located_trials_on_threads_match_one_thread() {
    let (rc, model) = inputs("locate");
    let dir = scratch(&["threads"]);
    let path = write_inputs(&dir.join("src"), rc, &model);
    let (one, _, _) = run(&path, &dir.join("one"), 1);
    let (many, _, _) = run(&path, &dir.join("many"), 2);
    for ((ta, ua), (tb, ub)) in one.outputs.iter().zip(&many.outputs) {
        assert_eq!(ta.to_bits(), tb.to_bits());
        assert!(ua.iter().zip(ub).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert_eq!(one.rhs_calls, many.rhs_calls);
}
