//! Held inputs (spec/plan.md §5.4.1, D165) in the Rust runtime: the
//! fixture `held_inputs`, whose boundary layer reads radiation's heating,
//! planned and run, against the same steps written out by hand. The
//! boundary layer's BackwardEuler leaf holds `Rad.heat` at its step's start,
//! so its step is linear in `T` and its Newton iteration converges at once.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use std::path::Path;

const K: f64 = 0.0002;
const C: f64 = 0.001;
const F: f64 = 0.5;
const DT: f64 = 60.0;

/// `Rad.heat` at `T`.
fn heat(t: f64) -> f64 {
    -K * (t - 250.0) * (t / 290.0)
}

/// The final `(q, T)` (canonical order: `Asm.T`, `Asm.q`) of a case run.
fn run(case: &str) -> (Vec<f64>, (f64, f64)) {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/held_inputs");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("held_planned")
        .join(case);
    let _ = std::fs::remove_dir_all(&dir);
    plan(
        &fx.join(format!("{case}.run.json")),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir))
    .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let tspan = lp.tspan;
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec
        .forward(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{case}: {e}"));
    (out.outputs.last().unwrap().1.clone(), tspan)
}

fn steps(tspan: (f64, f64)) -> usize {
    let n = ((tspan.1 - tspan.0) / DT).round() as usize;
    assert!(n >= 1 && (n as f64 * DT - (tspan.1 - tspan.0)).abs() < 1e-9);
    n
}

fn close(got: &[f64], want: [f64; 2], what: &str) {
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs(),
            "{what}: {got:?} vs {want:?}"
        );
    }
}

/// `split`: the boundary layer's BackwardEuler step with `Rad.heat` held at
/// its start, then radiation's ForwardEuler step.
#[test]
fn split_holds_radiation_heating() {
    let (u, tspan) = run("split");
    let (mut t, mut q) = (290.0, 0.01);
    for _ in 0..steps(tspan) {
        let h = heat(t);
        t = (t + DT * (C * 295.0 + F * h)) / (1.0 + DT * C);
        q = (q + DT * C * 0.015) / (1.0 + DT * C);
        t += DT * heat(t);
    }
    close(&u, [t, q], "split");
}

/// `frozen`: radiation frozen into the boundary layer's leaf, which holds
/// `Rad.heat` too: the frozen tendency and the held input are both
/// `Rad.heat` at the step's start.
#[test]
fn frozen_holds_radiation_heating() {
    let (u, tspan) = run("frozen");
    let (mut t, mut q) = (290.0, 0.01);
    for _ in 0..steps(tspan) {
        let h = heat(t);
        t = (t + DT * (C * 295.0 + F * h + h)) / (1.0 + DT * C);
        q = (q + DT * C * 0.015) / (1.0 + DT * C);
    }
    close(&u, [t, q], "frozen");
}

/// `split_linearized` (D166 with D165): the boundary layer's BackwardEuler
/// step as one linearly implicit step, `Rad.heat` held; the step is linear
/// in `T` given the held value, so it is `split`'s step.
#[test]
fn split_linearized_holds_radiation_heating() {
    let (u, tspan) = run("split_linearized");
    let (mut t, mut q) = (290.0, 0.01);
    for _ in 0..steps(tspan) {
        let h = heat(t);
        t += DT * (C * (295.0 - t) + F * h) / (1.0 + DT * C);
        q += DT * C * (0.015 - q) / (1.0 + DT * C);
        t += DT * heat(t);
    }
    close(&u, [t, q], "split_linearized");
}

/// `together_linearized` (D166): radiation and the boundary layer in one
/// BackwardEuler leaf solved as one linearly implicit step, `(1 - Δ J(T)) δ =
/// Δ f(T)` with `J` through `Rad.heat`, which converged BackwardEuler would
/// iterate on.
#[test]
fn together_linearized_is_one_linearly_implicit_step() {
    let (u, tspan) = run("together_linearized");
    let (mut t, mut q) = (290.0, 0.01);
    for _ in 0..steps(tspan) {
        let f = C * (295.0 - t) + (F + 1.0) * heat(t);
        let j = -C - (F + 1.0) * K * (2.0 * t - 250.0) / 290.0;
        t += DT * f / (1.0 - DT * j);
        q += DT * C * (0.015 - q) / (1.0 + DT * C);
    }
    close(&u, [t, q], "together_linearized");
}
