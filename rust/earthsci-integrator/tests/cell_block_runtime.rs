//! `block_lu` on `cell_block` storage (D179; spec/operator-interface.md §4,
//! §8.3): a leaf whose states have mixed shapes factors one dense block per
//! cell of its operators' cell axes, as
//! julia/EarthSciIntegrator.jl/test/cell_block_runtime.jl tests it.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use std::path::Path;

/// Plans and runs `case` of cell_block_leaf; returns the run and the leaf's
/// cell blocks, when it has them.
fn run_case(case: &str) -> (ForwardRun<f64>, Option<Vec<Vec<usize>>>) {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/cell_block_leaf");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("cell_block_runtime")
        .join(case);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["model.esm".to_string(), format!("{case}.run.json")] {
        std::fs::copy(fx.join(&f), dir.join(&f)).unwrap();
    }
    let out = dir.join("plan");
    plan(
        &dir.join(format!("{case}.run.json")),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&out))
    .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{case}: run spec: {e}"));
    let blocks = spec.schedule.leaves[0]
        .cell_layout
        .as_ref()
        .map(|l| l.blocks().to_vec());
    let run = spec
        .forward(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{case}: forward: {e}"));
    (run, blocks)
}

/// cell_block_leaf: `Cond.g` over lev (3) and `Cond.r` over lev × bin
/// (3 × 2), one 3 × 3 block per level (`g[l]`, `r[l, 1]`, `r[l, 2]` in
/// leaf order, 0-based leaf indices). Against the same leaf with dense_lu,
/// to roundoff, with the same steps.
#[test]
fn cell_block_leaf() {
    for (case, dense) in [
        ("linearized", "linearized_dense"),
        ("rodas4", "rodas4_dense"),
        ("trbdf2_nopivot", "trbdf2_dense"),
    ] {
        let (run, blocks) = run_case(case);
        assert_eq!(
            blocks,
            Some(vec![vec![0, 3, 6], vec![1, 4, 7], vec![2, 5, 8]]),
            "{case}"
        );
        let (reference, none) = run_case(dense);
        assert_eq!(none, None, "{dense}");
        assert_eq!(
            run.tape.records.len(),
            reference.tape.records.len(),
            "{case}"
        );
        let (u, ur) = (
            &run.outputs.last().unwrap().1,
            &reference.outputs.last().unwrap().1,
        );
        assert_ne!(u, &run.outputs[0].1, "{case}");
        for (a, b) in u.iter().zip(ur) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                "{case}: {a} vs {b}"
            );
        }
    }
}
