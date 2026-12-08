//! An operator's `bind_dt` applies wherever the operator is advanced
//! (spec/run-config.md §4.4): on a leaf that gives no `bind_dt` of its own,
//! and on a leaf that names the operator in `frozen`.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use std::path::Path;

const FIXTURE: &str = "../../tests/conformance/plans/fixtures/operator_bind_dt";

/// Plans and runs one case, returning `Relax.x` and `Decay.y` after each
/// macro step of 0.25.
fn run(case: &str) -> Vec<(f64, f64)> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    let planned = plan(
        &fixture.join(format!("{case}.run.json")),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("operator_bind_dt_{case}"));
    planned.write(&dir).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let dofs = lp.state_dofs.clone();
    let spec = RunSpec::with_problem(
        lp.problem,
        &lp.run_config,
        lp.tspan,
        Some(&[0.25, 0.5, 0.75]),
    )
    .unwrap();
    let p = &spec.problem.p;
    let result = spec.forward_with_history(&spec.u0(), p).unwrap();
    let out: Vec<(f64, f64)> = result
        .outputs
        .iter()
        .skip(1)
        .map(|(_, u)| (u[dofs["Relax.x"][0]], u[dofs["Decay.y"][0]]))
        .collect();
    let replayed = spec.replay(&spec.u0(), p, &result.tape).unwrap();
    assert_eq!(replayed.outputs, result.outputs);
    out
}

#[test]
fn an_operator_binding_reaches_the_leaf_that_advances_it() {
    let out = run("leaf");
    assert_eq!(out.len(), 3);
    let mut y = 1.0;
    for (x, yy) in out {
        y *= 1.0 - 0.25 * 0.5;
        // Unbound, Relax.dt is 1 and x would move by 0.25 (2 - x).
        assert_eq!(x, 2.0);
        assert_eq!(yy, y);
    }
}

#[test]
fn an_operator_binding_reaches_the_leaf_that_freezes_it() {
    let out = run("frozen");
    assert_eq!(out.len(), 3);
    for (x, _) in out {
        assert_eq!(x, 2.0);
    }
}
