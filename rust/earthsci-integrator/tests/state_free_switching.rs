//! D266: a switching surface whose function reads no state is decided from
//! its rate in `t` alone, without evaluating the fields on its two sides;
//! the decisions, steps and states are those of the fields' rates, bit for
//! bit, as julia/EarthSciIntegrator.jl/test/switching.jl tests them.
//!
//! The profile and the switch to the fields' rates are the process's, so
//! this file holds one test.

use earthsci_integrator::conformance::{check_replay, Outcome};
use earthsci_integrator::operator::{Operator, Structure};
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::profile;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::switching::{set_state_free_rates, Switched};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

fn plan_case() -> PathBuf {
    let conf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/switching");
    let mut rc: Value = serde_json::from_str(
        &std::fs::read_to_string(conf.join("state_free.TRBDF2.run.json")).unwrap(),
    )
    .unwrap();
    rc["model"] = conf
        .join(rc["model"].as_str().unwrap())
        .to_str()
        .unwrap()
        .into();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("state_free_switching");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rcp = dir.join("run.json");
    std::fs::write(&rcp, serde_json::to_string(&rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&rcp, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("state_free: plan: {e}"));
    out
}

struct CountedOperator {
    inner: Arc<dyn Operator<f64>>,
    probes: AtomicUsize,
    fields: AtomicUsize,
    holds: AtomicUsize,
}

impl Operator<f64> for CountedOperator {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn structure(&self) -> Structure {
        self.inner.structure()
    }
    fn depends_on_t(&self) -> bool {
        self.inner.depends_on_t()
    }
    fn linear_in_u(&self) -> bool {
        self.inner.linear_in_u()
    }
    fn writes(&self) -> Vec<usize> {
        self.inner.writes()
    }
    fn holds(&self) -> bool {
        true
    }
    fn hold(&self, _u: &[f64], _p: &[f64], _t: f64) {
        self.holds.fetch_add(1, Relaxed);
    }
    fn rhs(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64) {
        self.fields.fetch_add(1, Relaxed);
        self.inner.rhs(out, u, p, t);
    }
    fn jvp_u(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64, v: &[f64]) {
        self.inner.jvp_u(out, u, p, t, v);
    }
    fn vjp_u(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64, w: &[f64]) {
        self.inner.vjp_u(out, u, p, t, w);
    }
    fn switches(&self) -> Vec<usize> {
        self.inner.switches()
    }
    fn switch_zero_sides(&self) -> Vec<(usize, i8)> {
        self.inner.switch_zero_sides()
    }
    fn switch_state_free(&self) -> Vec<(usize, bool)> {
        self.inner.switch_state_free()
    }
    fn switching(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64) {
        self.probes.fetch_add(1, Relaxed);
        self.inner.switching(out, u, p, t);
    }
}

fn check_decision_probes(spec: &mut RunSpec<f64>, u: &[f64], p: &[f64]) {
    let leaf = &mut spec.schedule.leaves[0];
    let op = Arc::new(CountedOperator {
        inner: leaf.ops[0].clone(),
        probes: AtomicUsize::new(0),
        fields: AtomicUsize::new(0),
        holds: AtomicUsize::new(0),
    });
    leaf.ops[0] = op.clone();
    let counts = || (op.probes.swap(0, Relaxed), op.fields.swap(0, Relaxed));
    let bound = leaf.bound(u);
    bound.set_step(0.0, 0.0);
    let sw = Switched::new(&bound, p.len(), true).unwrap();
    sw.start(u, p, 0.0, &mut || bound.hold_inputs(u, p, 0.0))
        .unwrap();
    assert_eq!(op.holds.swap(0, Relaxed), 1);
    // One initial g, four probes for the state-reading surface in each
    // of two passes, and two probes shared by all state-free decisions.
    assert_eq!(counts(), (11, 4));

    // With s above zero, only state-free surfaces start at zero.
    sw.start(&vec![1.0; u.len()], p, 0.0, &mut || {
        panic!("no field is evaluated")
    })
    .unwrap();
    assert_eq!(op.holds.load(Relaxed), 0);

    bound.set_step(0.37, 0.01);
    sw.start(u, p, 0.37, &mut || ()).unwrap();
    let start = sw.monitors(u, p, 0.37);
    let end = sw.monitors(u, p, 0.38);
    let before = sw.held_parameters(p).unwrap();
    counts();
    sw.after(&start, &end, u, p, 0.38).unwrap();
    // The ending g and a shared pair of probes, with no field evaluations.
    assert_eq!(counts(), (3, 0));
    let after = sw.held_parameters(p).unwrap();
    assert_eq!(
        before.iter().zip(&after).filter(|(a, b)| a != b).count(),
        38
    );
    drop(sw);
    drop(bound);
    leaf.ops[0] = op.inner.clone();
}

/// The run's outputs, the profiled evaluations under its RHS document label and
/// its replay's outcome, with the state-free surfaces' rates on or off.
#[allow(clippy::type_complexity)]
fn run(out: &Path, on: bool) -> (Vec<(f64, Vec<f64>)>, u64, Outcome, Vec<Vec<usize>>) {
    set_state_free_rates(on);
    let lp = load_plan::<f64>(out).unwrap();
    let dofs: Vec<Vec<usize>> = ["M.x", "M.s", "M.z"]
        .iter()
        .map(|v| lp.state_dofs[*v].clone())
        .collect();
    let mut spec =
        RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    if on {
        check_decision_probes(&mut spec, &u0, &p);
    }
    profile::reset();
    profile::set_enabled(true);
    let fwd = spec.forward_with_history(&u0, &p);
    profile::set_enabled(false);
    let fwd = fwd.unwrap();
    let n = profile::report()["documents"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| d["document"].as_str().unwrap().ends_with(".rhs"))
        .map(|d| d["evaluations"].as_u64().unwrap())
        .sum();
    let rep = check_replay(&spec, &fwd, &u0, &p);
    set_state_free_rates(true);
    (fwd.outputs, n, rep, dofs)
}

#[test]
fn state_free_surfaces_are_decided_without_fields() {
    let out = plan_case();
    let (fast, nfast, rfast, dofs) = run(&out, true);
    let (slow, nslow, rslow, _) = run(&out, false);
    assert!(matches!(rfast, Outcome::Pass(_)), "replay: {rfast:?}");
    assert!(matches!(rslow, Outcome::Pass(_)), "replay: {rslow:?}");
    // The same decisions, so the same steps and states, bit for bit.
    let bits = |o: &[(f64, Vec<f64>)]| -> Vec<(u64, Vec<u64>)> {
        o.iter()
            .map(|(t, u)| (t.to_bits(), u.iter().map(|x| x.to_bits()).collect()))
            .collect()
    };
    assert_eq!(bits(&fast), bits(&slow));
    // 41 surfaces start at g = 0 in the first invocation, decided in at
    // least two passes, and 39 in the second; only `M.s > 0` needs the
    // fields, two per pass. Another 40 surfaces also cross inside the first invocation.
    assert!(
        nslow >= nfast + 2 * (2 * 40 + 39 + 40),
        "RHS document evaluations: {nfast} with the state-free rates, {nslow} without"
    );
    let u = &fast.last().unwrap().1;
    for (i, &j) in dofs[0].iter().enumerate() {
        let slope = match i {
            2 => 1.5,
            6 => 0.5,
            _ => 1.0,
        };
        let want = (if i == 2 { 2.0 } else { -2.0 }) + 2.0 - 0.375 / slope;
        assert!((u[j] - want).abs() <= 1e-9, "x[{}] = {}", i + 1, u[j]);
    }
    assert!((u[dofs[1][0]] - 2.0).abs() <= 1e-9, "s = {}", u[dofs[1][0]]);
    assert!((u[dofs[2][0]] - 5.0).abs() <= 1e-9, "z = {}", u[dofs[2][0]]);
}
