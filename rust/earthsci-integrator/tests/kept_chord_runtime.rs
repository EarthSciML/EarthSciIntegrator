//! `newton.chord: "subcycle"` (spec/methods.md §15.3, D310) on toy_kept_chord
//! (spec/toy-problems.md §1.22): the solve's Jacobian outlives the solve, for
//! one invocation of the subcycle around it, and never a located switch. The
//! Jacobians are counted by the process (`newton_stats`), so this file holds
//! one test.

use earthsci_integrator::algebraic::newton_stats;
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{locate_stats, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

/// `chord` in a subcycle over a leaf and the solve, from 0 to `end`, one
/// macro step: `kind` "trials" (per cell, step doubling), "limits" (per
/// cell, substeps of 1/2), "adaptive" (the same over both cells, each a
/// block of one solve) or "fixed" (20 substeps, as "adaptive").
fn config(kind: &str, chord: &Value, end: f64, maxiter: usize) -> Value {
    let mut solve = json!({"solve": "alg", "unknowns": ["Box.z"], "method": {
        "newton": {"chord": chord}, "converged": {"residual": 1e-12}, "maxiter": maxiter}});
    if matches!(kind, "adaptive" | "fixed") {
        solve["method"]["step_scope"] = json!("block");
        solve["method"]["linsolve"] = json!({"block_lu": {}});
    }
    let child = json!({"sequence": [
        {"leaf": "dyn", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
         "control": {"dt_scope": "global"}},
        solve]});
    let mut node = json!({"id": "sub", "subcycle": child});
    match kind {
        "fixed" => node["n"] = json!(20),
        _ => {
            node["limits"] = json!([{"max": 0.5}]);
            node["resolution"] = json!("none");
        }
    }
    if matches!(kind, "trials" | "limits") {
        node["group"] = json!(["cell"]);
    }
    if kind == "trials" {
        node["tolerance"] = json!({"reltol": 1e-2, "abstol": 1e-2, "locate": ["Box.poor"]});
    }
    json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {
            "dyn": {"select": {"variables": ["Box.x", "Box.s"], "locality": "pointwise"}},
            "alg": {"select": {"variables": ["Box.z"]}}
        },
        "time": {"start": 0, "end": end},
        "step": {"dt": end},
        "schedule": {"sequence": [node]}
    })
}

/// The final `s`, the Jacobians formed and the switches located.
fn run(test: &str, rc: &Value) -> (Vec<f64>, u64, u64) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("kept_chord")
        .join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let toy =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys/kept_chord.esm");
    if test == "threshold" {
        let mut model: Value = serde_json::from_slice(&std::fs::read(toy).unwrap()).unwrap();
        let b = &mut model["models"]["Box"];
        b["variables"]["x"]["default"] = json!(0.5);
        // A 10% jump lets a stale chord converge without a fresh-Jacobian retry.
        b["equations"][1]["rhs"]["expr"]["args"][1]["args"][1]["args"][0] = json!(0.1);
        std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    } else {
        std::fs::copy(toy, dir.join("model.esm")).unwrap();
    }
    std::fs::write(dir.join("run.json"), serde_json::to_vec(rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{test}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{test}: load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{test}: run spec: {e}"));
    let (jacobians, switches) = (newton_stats().2, locate_stats().0);
    let r = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{test}: forward: {e}"));
    let u = &r.outputs.last().unwrap().1;
    let names = spec.problem.variables.iter().enumerate();
    let s = names
        .filter(|(_, v)| *v == "Box.s")
        .map(|(j, _)| u[j])
        .collect();
    (s, newton_stats().2 - jacobians, locate_stats().0 - switches)
}

#[test]
fn a_chord_matrix_lives_for_the_subcycles_invocation() {
    let subcycle = json!("subcycle");
    let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-10);
    // Up to t = 4 no cell switches. Under limits each group forms one matrix
    // for its 8 substeps; where the two cells are blocks of one solve, one
    // evaluation forms both. In a trial the whole step and each half start
    // from what the trial's start holds, so the first trial forms three.
    for (kind, per_solve, kept) in [
        ("trials", None, 6),
        ("limits", Some(16), 2),
        ("adaptive", Some(8), 1),
        ("fixed", Some(20), 1),
    ] {
        let (s0, j0, _) = run(
            &format!("{kind}_solve"),
            &config(kind, &json!(true), 4.0, 20),
        );
        let (s, j, _) = run(
            &format!("{kind}_subcycle"),
            &config(kind, &subcycle, 4.0, 20),
        );
        assert!(close(&s, &s0), "{kind}: {s:?} vs {s0:?}");
        assert_eq!(j, kept, "{kind}: Jacobians formed ({j0} per solve)");
        match per_solve {
            Some(n) => assert_eq!(j0, n, "{kind}: Jacobians formed per solve"),
            None => assert!(j0 >= 48, "{kind}: {j0} Jacobians formed per solve"),
        }
        // The residual is linear, so one iteration solves it with the
        // solve's own Jacobian and not with a kept one: with `maxiter` 1 an
        // attempt on a kept Jacobian fails and is taken again with its own.
        let (s, j, _) = run(&format!("{kind}_maxiter"), &config(kind, &subcycle, 4.0, 1));
        assert!(close(&s, &s0), "{kind}, maxiter 1: {s:?} vs {s0:?}");
        assert_eq!(j, j0, "{kind}, maxiter 1: Jacobians formed");
    }
    // D315: each cell forms a matrix at x = 0.5, then fresh ones at the
    // first midpoint and endpoint after the start probe enters poor.
    let mut rc = config("trials", &subcycle, 0.1, 20);
    let node = &mut rc["schedule"]["sequence"][0];
    let seq = node["subcycle"]["sequence"].as_array_mut().unwrap();
    seq.reverse();
    seq[0]["id"] = json!("alg_solve");
    node["after"] = json!("alg_solve");
    let (_, formed, located) = run("threshold", &rc);
    assert_eq!((formed, located), (6, 0));

    // Up to t = 10 each cell switches once, and its solve's coefficient with
    // it, tenfold; past it the solves form their Jacobians again.
    let (s0, j0, l0) = run("switch_solve", &config("trials", &json!(true), 10.0, 20));
    let (s, j, l) = run("switch_subcycle", &config("trials", &subcycle, 10.0, 20));
    assert!(close(&s, &s0), "across the switch: {s:?} vs {s0:?}");
    assert_eq!((l0, l), (2, 2), "one located switch per cell");
    assert!(2 * j < j0, "{j} Jacobians formed, {j0} per solve");
}
