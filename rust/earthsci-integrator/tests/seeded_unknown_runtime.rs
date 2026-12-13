//! A map that writes a solved unknown between its solves sets where the next
//! solve starts (D207), on the plan fixture mapped_unknown's `solved` case:
//! z is solved from 2 z = c + x, w from w + w³ = z, and the decay leaf takes
//! x ← x − Δ w x. The variant seeds z from the observed z_map = (c + x)/2
//! right before z's solve: that is z's root, so under `warm_start: previous`
//! the solve starts converged and takes no iteration, where the unseeded
//! solve, starting from the last macro step's z, takes one. The results are
//! the hand loop's either way. The Julia counterpart is
//! julia/EarthSciIntegrator.jl/test/seeded_unknown_runtime.jl.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

/// The final (x, z, w) by cell and the iterations of z's solve records.
fn run(seeded: bool) -> (Vec<(f64, f64, f64)>, Vec<usize>) {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/mapped_unknown");
    let name = if seeded { "seeded" } else { "unseeded" };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("seeded_unknown_{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rc: Value =
        serde_json::from_slice(&std::fs::read(fx.join("solved.run.json")).unwrap()).unwrap();
    rc["model"] = json!(fx.join("model.esm").to_str().unwrap());
    if seeded {
        rc["operators"]["alg_z"]["seeded"] = json!(["Box.z"]);
        rc["operators"]["z_seed"] = json!({"map": {"Box.z": "Box.z_map"}});
        rc["schedule"]["sequence"]
            .as_array_mut()
            .unwrap()
            .insert(0, json!({"id": "z_seed", "map": "z_seed"}));
    }
    let config = dir.join(format!("{name}.run.json"));
    std::fs::write(&config, serde_json::to_vec_pretty(&rc).unwrap()).unwrap();
    plan(&config, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap_or_else(|e| panic!("plan {name}: {e}"));
    let lp = load_plan::<f64>(&dir.join("plan")).unwrap_or_else(|e| panic!("load {name}: {e}"));
    let dofs = lp.state_dofs.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    let (time, u) = run.outputs.last().unwrap();
    assert_eq!(*time, 1.0);
    let end = (0..3)
        .map(|i| {
            (
                u[dofs["Box.x"][i]],
                u[dofs["Box.z"][i]],
                u[dofs["Box.w"][i]],
            )
        })
        .collect();
    // Each macro step solves z, then w.
    let iters: Vec<usize> = run
        .tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Solve { iterations, .. } => Some(*iterations),
            _ => None,
        })
        .step_by(2)
        .collect();
    (end, iters)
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
fn a_seed_map_sets_where_the_next_solve_starts() {
    let want = expected();
    for seeded in [false, true] {
        let (end, iters) = run(seeded);
        for (i, (got, want)) in end.iter().zip(&want).enumerate() {
            for (g, e, what) in [
                (got.0, want.0, "x"),
                (got.1, want.1, "z"),
                (got.2, want.2, "w"),
            ] {
                assert!(
                    (g - e).abs() <= 1e-12 * e.abs().max(1.0),
                    "seeded {seeded}: {what}[{i}] {g} vs {e}"
                );
            }
        }
        assert_eq!(iters.len(), 4, "seeded {seeded}: {iters:?}");
        if seeded {
            assert_eq!(iters, vec![0; 4], "a seeded solve starts at the root");
        } else {
            assert!(iters.iter().all(|&k| k >= 1), "unseeded: {iters:?}");
        }
    }
}
