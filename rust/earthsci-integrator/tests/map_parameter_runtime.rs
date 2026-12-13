//! A map whose target is a scalar parameter (D146) on the plan fixture
//! map_parameter: the decay leaf reads k_prev, held over each macro step and
//! set at its end from k_now = c u. Against a hand-written loop. The Julia
//! counterpart is julia/EarthSciIntegrator.jl/test/map_parameter_runtime.jl.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use std::path::Path;

#[test]
fn lagged_parameter_follows_the_map() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/map_parameter");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("map_parameter_runtime");
    let _ = std::fs::remove_dir_all(&dir);
    plan(
        &fx.join("lagged.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir))
    .unwrap_or_else(|e| panic!("plan: {e}"));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("load: {e}"));
    let dofs = lp.state_dofs.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let p0 = spec.problem.p.clone();
    let run = spec.forward_with_history(&spec.u0(), &p0).unwrap();
    earthsci_integrator::conformance::check_resume(&spec, &run).unwrap();
    let got = run.outputs.last().unwrap().1[dofs["Box.u"][0]];
    let ik = spec
        .problem
        .param_names
        .iter()
        .position(|n| n == "Box.k_prev")
        .expect("Box.k_prev");
    // a = 0.5, c = 2, k_prev(0) = 1, Δ = 0.25 over [0, 2].
    let (a, c, h) = (0.5, 2.0, 0.25);
    let (mut u, mut k) = (1.0f64, 1.0f64);
    for (i, checkpoint) in run.checkpoints[..8].iter().enumerate() {
        // Each checkpoint holds the parameters its macro step runs with.
        assert_eq!(checkpoint.p[ik], k, "checkpoint {i}");
        u += h * (a - k * u);
        k = c * u;
    }
    assert_eq!(run.checkpoints[8].p[ik], k);
    assert!((got - u).abs() <= 1e-14, "u {got} vs {u}");
    // The caller's parameters are unchanged, and a second run repeats the first.
    assert_eq!(spec.problem.p, p0);
    let again = spec.forward(&spec.u0(), &p0).unwrap();
    assert_eq!(
        again.outputs.last().unwrap().1,
        run.outputs.last().unwrap().1
    );
    // Replay from the tape reproduces it bitwise.
    let rep = spec.replay(&spec.u0(), &p0, &run.tape).unwrap();
    assert_eq!(rep.outputs.last().unwrap().1, run.outputs.last().unwrap().1);
}

#[test]
fn chained_parameters_feed_select_and_map_operators() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/run-configs/valid/chained-parameters.run.json");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("chained_parameters_runtime");
    let _ = std::fs::remove_dir_all(&dir);
    plan(&fx, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("plan: {e}"));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("load: {e}"));
    let dofs = lp.state_dofs.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    let (time, values) = run.outputs.last().unwrap();
    assert_eq!(*time, 2.0);
    // Leaf.y advances by Init.a each step. The map then stores Init.a + Leaf.y.
    assert_eq!(values[dofs["Leaf.y"][0]], 12.0);
    assert_eq!(values[dofs["Host.x"][0]], 18.0);
}
