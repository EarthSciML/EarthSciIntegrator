//! `frozen` operators on a leaf (spec/run-config.md §4.6, D145): each step
//! evaluates their sum once at its start state and adds it to every stage.
//! Checked against a hand-written RK4 loop on toy:advection_reaction, with
//! reaction frozen into the transport leaf (reaction also writes B, which
//! transport does not, so the leaf advances B by the frozen tendency alone).

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::toy::toy_problem;
use serde_json::json;

fn rc(schedule: serde_json::Value, dt: f64) -> RunConfig {
    RunConfig::from_value(&json!({
        "esm_integrator": "0.1.0", "model": "toy:advection_reaction",
        "schedule": schedule, "step": {"dt": dt}
    }))
    .unwrap()
}

/// `Σ ops' rhs` into a fresh vector.
fn f(
    ops: &[&dyn earthsci_integrator::operator::Operator<f64>],
    u: &[f64],
    p: &[f64],
    t: f64,
) -> Vec<f64> {
    let mut o = vec![0.0; u.len()];
    for op in ops {
        op.rhs(&mut o, u, p, t);
    }
    o
}

#[test]
fn frozen_reaction_in_transport_leaf_matches_hand_rk4() {
    let (t0, t1, dt) = (0.0, 0.5, 0.005);
    let r = rc(
        json!({"leaf": "transport", "alg": "RK4", "dt": "step", "frozen": ["reaction"]}),
        dt,
    );
    let s = RunSpec::<f64>::new(&r, (t0, t1), None).unwrap();
    let u0 = s.u0();
    let p = s.problem.p.clone();
    let run = s.forward(&u0, &p).unwrap();
    let got = &run.outputs.last().unwrap().1;

    let pb = toy_problem::<f64>("toy:advection_reaction").unwrap();
    let tr = pb.operator("transport").unwrap();
    let re = pb.operator("reaction").unwrap();
    let mut u = u0.clone();
    let n = ((t1 - t0) / dt).round() as usize;
    for k in 0..n {
        let t = t0 + k as f64 * dt;
        let c = f(&[re.as_ref()], &u, &p, t);
        let g = |x: &[f64], tt: f64| -> Vec<f64> {
            f(&[tr.as_ref()], x, &p, tt)
                .iter()
                .zip(&c)
                .map(|(a, b)| a + b)
                .collect()
        };
        let ax = |a: &[f64], s: f64, b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(x, y)| x + s * y).collect()
        };
        let k1 = g(&u, t);
        let k2 = g(&ax(&u, dt / 2.0, &k1), t + dt / 2.0);
        let k3 = g(&ax(&u, dt / 2.0, &k2), t + dt / 2.0);
        let k4 = g(&ax(&u, dt, &k3), t + dt);
        for i in 0..u.len() {
            u[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    let err = got
        .iter()
        .zip(&u)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let scale = u.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(err <= 1e-13 * scale, "frozen leaf vs hand RK4: {err:e}");

    // Frozen is not the same as advancing reaction in the leaf: the coupled
    // RK4 differs at O(dt) per step for this stiff reaction.
    let r2 = rc(
        json!({"leaf": ["transport", "reaction"], "alg": "RK4", "dt": 0.0005}),
        dt,
    );
    let s2 = RunSpec::<f64>::new(&r2, (t0, t1), None).unwrap();
    let full = s2.forward(&s2.u0(), &p).unwrap();
    let d = got
        .iter()
        .zip(&full.outputs.last().unwrap().1)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        d > 1e-6,
        "frozen and coupled agree suspiciously well: {d:e}"
    );
}

#[test]
fn frozen_adjoint_is_refused() {
    let r = RunConfig::from_value(&json!({
        "esm_integrator": "0.1.0", "model": "toy:advection_reaction",
        "schedule": {"leaf": "transport", "alg": "RK4", "dt": "step", "frozen": ["reaction"]},
        "step": {"dt": 0.05},
        "adjoint": {"functional": {"sum": "A", "over": "final"}, "wrt": ["u0"]}
    }))
    .unwrap();
    let s = RunSpec::<f64>::new(&r, (0.0, 0.1), None).unwrap();
    let p = s.problem.p.clone();
    let fwd = s.forward(&s.u0(), &p).unwrap();
    let Err(e) = s.gradient(&fwd, &p) else {
        panic!("the adjoint through a frozen leaf is refused");
    };
    assert!(format!("{e}").contains("D145"), "{e}");
}

/// A frozen `every` entry (WRF `radt`): re-evaluated on steps that contain
/// a firing time and held in between, across macro steps (D145).
#[test]
fn frozen_every_entry_holds_between_firings() {
    let (t0, t1, dt, period) = (0.0, 0.5, 0.005, 0.02);
    let r = rc(
        json!({"leaf": "transport", "alg": "RK4", "dt": "step",
               "frozen": [{"every": "reaction", "period": period, "hold": "tendency"}]}),
        dt,
    );
    let s = RunSpec::<f64>::new(&r, (t0, t1), None).unwrap();
    let u0 = s.u0();
    let p = s.problem.p.clone();
    let run = s.forward(&u0, &p).unwrap();
    let got = &run.outputs.last().unwrap().1;

    let pb = toy_problem::<f64>("toy:advection_reaction").unwrap();
    let tr = pb.operator("transport").unwrap();
    let re = pb.operator("reaction").unwrap();
    let mut u = u0.clone();
    let mut c: Option<Vec<f64>> = None;
    let mut firings = 0;
    let n = ((t1 - t0) / dt).round() as usize;
    for k in 0..n {
        let t = t0 + k as f64 * dt;
        let tn = t0 + (k + 1) as f64 * dt;
        if c.is_none() || earthsci_integrator::leaf::fires_in(period, 0.0, t, tn) {
            c = Some(f(&[re.as_ref()], &u, &p, t));
            firings += 1;
        }
        let c = c.clone().unwrap();
        let g = |x: &[f64], tt: f64| -> Vec<f64> {
            f(&[tr.as_ref()], x, &p, tt)
                .iter()
                .zip(&c)
                .map(|(a, b)| a + b)
                .collect()
        };
        let ax = |a: &[f64], s: f64, b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(x, y)| x + s * y).collect()
        };
        let k1 = g(&u, t);
        let k2 = g(&ax(&u, dt / 2.0, &k1), t + dt / 2.0);
        let k3 = g(&ax(&u, dt / 2.0, &k2), t + dt / 2.0);
        let k4 = g(&ax(&u, dt, &k3), t + dt);
        for i in 0..u.len() {
            u[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    assert!((20..=26).contains(&firings), "firings {firings}");
    let err = got
        .iter()
        .zip(&u)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let scale = u.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(
        err <= 1e-13 * scale,
        "held frozen leaf vs hand RK4: {err:e}"
    );
}

/// A planned frozen leaf (fixture assembly_inline, D144 and D145): with
/// ForwardEuler a frozen operator's step is the same as advancing it in the
/// leaf, so case `frozen` reproduces case `together`.
#[test]
fn planned_frozen_forward_euler_equals_together() {
    use earthsci_integrator::planned::load_plan;
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    use std::path::Path;
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/assembly_inline");
    let mut finals = Vec::new();
    for case in ["frozen", "together"] {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("frozen_planned")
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
        let spec =
            RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let run = spec
            .forward(&spec.u0(), &spec.problem.p)
            .unwrap_or_else(|e| panic!("{case}: {e}"));
        finals.push(run.outputs.last().unwrap().1.clone());
    }
    let d = finals[0]
        .iter()
        .zip(&finals[1])
        .map(|(a, b)| (a - b).abs() / b.abs().max(1e-300))
        .fold(0.0, f64::max);
    assert!(d <= 1e-14, "frozen vs together: {d:e}");
}

/// Replay of a run with a frozen `every` entry reproduces it bitwise: the
/// held tendency carries from one invocation to the next in replay as in the
/// forward run (D145).
#[test]
fn frozen_every_entry_replays_bitwise() {
    let (t0, t1, dt, period) = (0.0, 0.2, 0.005, 0.02);
    let r = rc(
        json!({"leaf": "transport", "alg": "RK4", "dt": "step",
               "frozen": [{"every": "reaction", "period": period, "hold": "tendency"}]}),
        dt,
    );
    let s = RunSpec::<f64>::new(&r, (t0, t1), None).unwrap();
    let u0 = s.u0();
    let p = s.problem.p.clone();
    let run = s.forward_with_history(&u0, &p).unwrap();
    earthsci_integrator::conformance::check_resume(&s, &run).unwrap();
    let rep = s.replay(&u0, &p, &run.tape).unwrap();
    assert_eq!(rep.outputs, run.outputs);
    for (a, b) in rep.checkpoints.iter().zip(&run.checkpoints) {
        assert!(a.bitwise_eq(b), "checkpoint {} differs", a.macro_index);
    }
}

/// An adaptive leaf with a frozen `every` entry whose controller rejects
/// steps: a rejected attempt's firing is not held, so the run is the replay
/// of its own accepted steps, bitwise (D145).
#[test]
fn frozen_every_entry_ignores_rejected_attempts() {
    // A configuration where a rejected attempt spans a firing time that its
    // retry does not reach.
    let (t0, t1, period) = (0.0, 0.5, 0.05);
    let r = rc(
        json!({"leaf": "transport", "alg": "Tsit5", "control": {"dt0": 0.1, "reltol": 1e-4, "abstol": 1e-6},
               "frozen": [{"every": "reaction", "period": period, "hold": "tendency"}]}),
        0.5,
    );
    let s = RunSpec::<f64>::new(&r, (t0, t1), None).unwrap();
    let u0 = s.u0();
    let p = s.problem.p.clone();
    let run = s.forward_with_history(&u0, &p).unwrap();
    earthsci_integrator::conformance::check_resume(&s, &run).unwrap();
    assert!(run.rejected > 0, "the test needs a rejected step");
    let rep = s.replay(&u0, &p, &run.tape).unwrap();
    assert_eq!(rep.outputs, run.outputs);
}
