//! A located switch whose map jumps the state (spec/methods.md §18.6,
//! D215) on toy_regime_jump (spec/toy-problems.md §1.20): where `poor`
//! switches, the map after the leaf sets `z` to 0, and in the trial's held
//! regime with `z` at 0 the state moves back across the switch. A trial or
//! location iterate whose midpoint lies past the switch so ends in the
//! regime it started in; it counts as crossed all the same, so the outcome
//! is the exact one whatever the trial sizes. The event trial ends at the
//! switch, where its single substep and its two halves fall on either side
//! of it and their difference is the jump of `z`: it is accepted without
//! the error test, so each cell's switch is located once. The located
//! switches are counted by the process (`locate_stats`), so this file
//! holds one test.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{locate_stats, ForwardRun, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

const K: [f64; 2] = [1.0e-3, 1.3e-3];
const XC: f64 = 0.99;
const T: f64 = 20.0;

fn model() -> Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys/regime_jump.esm");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// spec/toy-problems.md §1.20's run config, with the subcycle's `limits`
/// and `reltol`.
fn config(max: f64, reltol: f64) -> Value {
    json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {
            "dyn": {"select": {"variables": ["Box.x", "Box.z"]}},
            "expel": {"map": {"Box.z": "Box.z_kept"}}
        },
        "step": {"dt": 4},
        "schedule": {"sequence": [{
            "id": "trials",
            "subcycle": {"sequence": [
                {"leaf": "dyn", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
                 "control": {"dt_scope": "global"}},
                {"map": "expel"}
            ]},
            "group": ["cell"],
            "limits": [{"max": max}],
            "resolution": "none",
            "tolerance": {"reltol": reltol, "abstol": 1e-8, "hold": ["Box.poor"], "locate": ["Box.poor"]}
        }]}
    })
}

fn run(test: &str, rc: &Value) -> (ForwardRun<f64>, RunSpec<f64>) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("regime_jump")
        .join(test);
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("model.esm"), serde_json::to_vec(&model()).unwrap()).unwrap();
    std::fs::write(src.join("run.json"), serde_json::to_vec(rc).unwrap()).unwrap();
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

#[test]
fn a_map_that_jumps_at_the_switch() {
    // The switch at t* = ln(1/xc)/k: 10.05 and 7.73. With each `max` the
    // trials before it are `max` long (their error is far within the
    // tolerance), so t* falls in the first half of a trial for some and in
    // the second for others.
    let mut first: Option<Vec<f64>> = None;
    let mut bad = Vec::new();
    for (i, &max) in [0.5, 0.45, 0.37, 0.3, 0.23, 0.17].iter().enumerate() {
        for reltol in [1e-3f64, 1e-4] {
            let test = format!("max{i}_rel{}", -reltol.log10().round() as i32);
            let (l0, _, _) = locate_stats();
            let (out, spec) = run(&test, &config(max, reltol));
            let (l1, _, _) = locate_stats();
            let x = last(&out, &spec, "Box.x");
            let z = last(&out, &spec, "Box.z");
            for (c, (&xi, &k)) in x.iter().zip(&K).enumerate() {
                let ts = (1.0 / XC).ln() / k;
                let exact = XC * (-k * (T - ts) / 2.0).exp();
                // In the regime poor = 0 with z = 0, x grows.
                if (xi - exact).abs() > 1e-9 {
                    bad.push(format!("{test}: cell {c}: x {xi} vs {exact}"));
                }
            }
            if z != [0.0, 0.0] {
                bad.push(format!("{test}: z {z:?}"));
            }
            if l1 - l0 != 2 {
                bad.push(format!(
                    "{test}: {} located switches for two cells",
                    l1 - l0
                ));
            }
            // The outcome does not depend on the trial sizes beyond the
            // truncation error.
            match &first {
                None => first = Some(x),
                Some(x0) => {
                    for (a, b) in x.iter().zip(x0) {
                        if (a - b).abs() > 2e-9 {
                            bad.push(format!("{test}: x {a} vs the first case's {b}"));
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
