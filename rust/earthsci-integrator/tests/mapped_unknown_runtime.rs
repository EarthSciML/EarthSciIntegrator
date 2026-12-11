//! An algebraic unknown provided by a map instead of a solve (D200) on the
//! plan fixture mapped_unknown: z is solved from 2 z = c + x (case `solved`)
//! or assigned from the observed z_map = (c + x)/2 by a map (case `mapped`),
//! w solves w + w³ = z, and the decay leaf takes x ← x − Δ w x. Both cases
//! against a hand-written loop. The Julia counterpart is
//! julia/EarthSciIntegrator.jl/test/mapped_unknown_runtime.jl.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use std::path::Path;

/// The final (x, z, w) of a case, by cell.
fn run_case(case: &str) -> Vec<(f64, f64, f64)> {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/mapped_unknown");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("mapped_unknown_{case}"));
    let _ = std::fs::remove_dir_all(&dir);
    plan(
        &fx.join(format!("{case}.run.json")),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir))
    .unwrap_or_else(|e| panic!("plan {case}: {e}"));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("load {case}: {e}"));
    let dofs = lp.state_dofs.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    let (time, u) = run.outputs.last().unwrap();
    assert_eq!(*time, 1.0);
    (0..3)
        .map(|i| {
            (
                u[dofs["Box.x"][i]],
                u[dofs["Box.z"][i]],
                u[dofs["Box.w"][i]],
            )
        })
        .collect()
}

/// The hand loop: four macro steps of 0.25.
fn expected() -> Vec<(f64, f64, f64)> {
    [0.5f64, 1.0, 2.0]
        .iter()
        .map(|&c| {
            let (mut x, mut z, mut w) = (1.0f64, 0.0f64, 0.0f64);
            for _ in 0..4 {
                z = 0.5 * (c + x);
                for _ in 0..100 {
                    w -= (w + w * w * w - z) / (1.0 + 3.0 * w * w);
                }
                x -= 0.25 * w * x;
            }
            (x, z, w)
        })
        .collect()
}

#[test]
fn a_map_provides_the_unknown_a_solve_would() {
    let want = expected();
    for case in ["solved", "mapped"] {
        for (i, (got, want)) in run_case(case).iter().zip(&want).enumerate() {
            for (g, e, what) in [
                (got.0, want.0, "x"),
                (got.1, want.1, "z"),
                (got.2, want.2, "w"),
            ] {
                assert!(
                    (g - e).abs() <= 1e-12 * e.abs().max(1.0),
                    "{case}: {what}[{i}] {g} vs {e}"
                );
            }
        }
    }
}
