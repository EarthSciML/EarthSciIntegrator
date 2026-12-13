//! A solve node's `gmres` linsolve with ILU(0) (D136; spec/methods.md §15.3)
//! on the solve toys, against the direct solve of the same run config.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

fn run(fixture: &str, case: &str, tag: &str, linsolve: Option<Value>) -> Vec<f64> {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures")
        .join(fixture);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("gmres_runtime")
        .join(format!("{fixture}__{case}__{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rc: Value = serde_json::from_str(
        &std::fs::read_to_string(fx.join(format!("{case}.run.json"))).unwrap(),
    )
    .unwrap();
    rc["model"] = json!(fx.join(rc["model"].as_str().unwrap()));
    if let Some(ls) = linsolve {
        rc["schedule"]["method"]["linsolve"] = ls;
    }
    let rcp = dir.join("rc.json");
    std::fs::write(&rcp, rc.to_string()).unwrap();
    plan(&rcp, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap_or_else(|e| panic!("{fixture}/{case}: plan: {e}"));
    let lp = load_plan::<f64>(&dir.join("plan")).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{fixture}/{case}: run spec: {e}"));
    let r = spec
        .forward(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{fixture}/{case} {tag}: forward: {e}"));
    r.outputs.last().unwrap().1.clone()
}

#[test]
fn gmres_ilu0_matches_direct() {
    for (fixture, case) in [
        ("toy_cubic_roots", "newton"),
        ("toy_cubic_roots", "ptc"),
        ("toy_box_lcp", "newton"),
        ("toy_box_lcp", "newton_inexact"),
        ("toy_phase_joint", "ptc"),
        ("toy_picard_roots", "picard"),
        ("picard_pairing", "picard"),
    ] {
        let direct = run(fixture, case, "direct", None);
        for (tag, ls) in [
            ("ilu0", json!({"gmres": {}})),
            ("none", json!({"gmres": {"precond": "none", "restart": 2}})),
        ] {
            let it = run(fixture, case, tag, Some(ls));
            for (a, b) in it.iter().zip(&direct) {
                assert!(
                    (a - b).abs() <= 1e-10 * b.abs().max(1.0),
                    "{fixture}/{case} {tag}: {a} vs {b}"
                );
            }
        }
    }
}
