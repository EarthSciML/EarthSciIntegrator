//! `split_explicit` (spec/run-config.md §4.11, spec/methods.md §17, D175):
//! WRF's time-split RK3 with forward–backward acoustic substeps, on a
//! linear compressible Boussinesq x–z slice with a passive tracer.
//!
//! - Every step is checked against a hand-written loop of the scheme on
//!   the same matrices.
//! - The stability limits are the analytic ones: the horizontal
//!   forward–backward limit `cs·τ/Δx ≤ 1` for the 2Δx wave, and the
//!   vertically implicit θ-step's exact amplification of a vertical
//!   acoustic mode at `cs·τ/Δz` = 5, far past the explicit limit.
//! - With the fast terms switched off the node is Wicker–Skamarock RK3,
//!   third order on a linear problem; the observed orders are checked.

#![allow(clippy::needless_range_loop)]

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::operator::{Call, MatrixStorage, Operator, Structure};
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::toy::ToyProblem;
use earthsci_integrator::Scalar;
use serde_json::json;
use std::f64::consts::PI;
use std::sync::Arc;

/// A linear operator `f(u) = A u` over the rows it writes, with `A` sparse.
struct Lin {
    name: String,
    /// `(row, [(col, a)])`, rows ascending.
    rows: Vec<(usize, Vec<(usize, f64)>)>,
}

impl<T: Scalar> Operator<T> for Lin {
    fn name(&self) -> &str {
        &self.name
    }
    fn structure(&self) -> Structure {
        Structure::Dense
    }
    fn depends_on_t(&self) -> bool {
        false
    }
    fn linear_in_u(&self) -> bool {
        true
    }
    fn writes(&self) -> Vec<usize> {
        self.rows.iter().map(|(r, _)| *r).collect()
    }
    fn reads(&self) -> Option<Vec<usize>> {
        let mut v: Vec<usize> = self
            .rows
            .iter()
            .flat_map(|(_, c)| c.iter().map(|(j, _)| *j))
            .collect();
        v.sort_unstable();
        v.dedup();
        Some(v)
    }
    fn provides(&self, _call: Call) -> bool {
        true
    }
    fn rhs(&self, out: &mut [T], u: &[T], _p: &[f64], _t: f64) {
        for (r, cs) in &self.rows {
            let mut s = 0.0;
            for &(j, a) in cs {
                s += a * u[j].to_f64();
            }
            out[*r] += T::from_f64(s);
        }
    }
    fn jvp_u(&self, out: &mut [T], _u: &[T], p: &[f64], t: f64, v: &[T]) {
        Operator::<T>::rhs(self, out, v, p, t)
    }
    fn vjp_u(&self, out: &mut [T], _u: &[T], _p: &[f64], _t: f64, w: &[T]) {
        for (r, cs) in &self.rows {
            for &(j, a) in cs {
                out[j] += T::from_f64(a * w[*r].to_f64());
            }
        }
    }
    fn vjp_p(&self, _out: &mut [f64], _u: &[T], _p: &[f64], _t: f64, _w: &[T]) {}
    fn jac(&self, out: &mut MatrixStorage<T>, _u: &[T], _p: &[f64], _t: f64) {
        for (r, cs) in &self.rows {
            for &(j, a) in cs {
                out.add(*r, j, T::from_f64(a));
            }
        }
    }
}

/// A [`Lin`] that counts its Jacobian evaluations.
struct CountJac {
    lin: Lin,
    jacs: Arc<std::sync::atomic::AtomicUsize>,
}

impl<T: Scalar> Operator<T> for CountJac {
    fn name(&self) -> &str {
        Operator::<T>::name(&self.lin)
    }
    fn structure(&self) -> Structure {
        Operator::<T>::structure(&self.lin)
    }
    fn depends_on_t(&self) -> bool {
        Operator::<T>::depends_on_t(&self.lin)
    }
    fn linear_in_u(&self) -> bool {
        Operator::<T>::linear_in_u(&self.lin)
    }
    fn writes(&self) -> Vec<usize> {
        Operator::<T>::writes(&self.lin)
    }
    fn reads(&self) -> Option<Vec<usize>> {
        Operator::<T>::reads(&self.lin)
    }
    fn provides(&self, call: Call) -> bool {
        Operator::<T>::provides(&self.lin, call)
    }
    fn rhs(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        self.lin.rhs(out, u, p, t)
    }
    fn jvp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, v: &[T]) {
        self.lin.jvp_u(out, u, p, t, v)
    }
    fn vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        self.lin.vjp_u(out, u, p, t, w)
    }
    fn vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, w: &[T]) {
        self.lin.vjp_p(out, u, p, t, w)
    }
    fn jac(&self, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        self.jacs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.lin.jac(out, u, p, t)
    }
}

/// The slice: `nx` periodic columns of `nz` layers, lids at both ends.
#[derive(Clone, Copy)]
struct Slice {
    nx: usize,
    nz: usize,
    dx: f64,
    dz: f64,
    cs: f64,
    n2: f64,
    /// Advecting wind of the slow operator.
    ubar: f64,
    /// Rate of the frozen buoyancy damping.
    damp: f64,
}

impl Slice {
    fn n(&self) -> usize {
        // u, p, b, q at nx·nz points; w at the nx·(nz−1) interior interfaces.
        4 * self.nx * self.nz + self.nx * (self.nz - 1)
    }
    fn u(&self, i: usize, k: usize) -> usize {
        k * self.nx + i % self.nx
    }
    fn p(&self, i: usize, k: usize) -> usize {
        self.nx * self.nz + k * self.nx + i % self.nx
    }
    fn b(&self, i: usize, k: usize) -> usize {
        2 * self.nx * self.nz + k * self.nx + i % self.nx
    }
    fn q(&self, i: usize, k: usize) -> usize {
        3 * self.nx * self.nz + k * self.nx + i % self.nx
    }
    /// Interface `k` in `1..nz`, between layers `k − 1` and `k`.
    fn w(&self, i: usize, k: usize) -> usize {
        4 * self.nx * self.nz + (k - 1) * self.nx + i % self.nx
    }
    fn im(&self, i: usize) -> usize {
        (i + self.nx - 1) % self.nx
    }

    /// The horizontal acoustic operator: `u_t = −∂p/∂x`.
    fn acoustic_h(&self) -> Lin {
        let mut rows = Vec::new();
        for k in 0..self.nz {
            for i in 0..self.nx {
                rows.push((
                    self.u(i, k),
                    vec![
                        (self.p(i, k), -1.0 / self.dx),
                        (self.p(self.im(i), k), 1.0 / self.dx),
                    ],
                ));
            }
        }
        rows.sort_by_key(|r| r.0);
        Lin {
            name: "acoustic_h".into(),
            rows,
        }
    }

    /// The rest of the fast system: `w_t = −∂p/∂z + b̄`,
    /// `p_t = −cs²(∂u/∂x + ∂w/∂z)`, `b_t = −N² w̄`.
    fn acoustic_v(&self) -> Lin {
        let (nx, nz) = (self.nx, self.nz);
        let c2 = self.cs * self.cs;
        let mut rows = Vec::new();
        for k in 1..nz {
            for i in 0..nx {
                rows.push((
                    self.w(i, k),
                    vec![
                        (self.p(i, k), -1.0 / self.dz),
                        (self.p(i, k - 1), 1.0 / self.dz),
                        (self.b(i, k), 0.5),
                        (self.b(i, k - 1), 0.5),
                    ],
                ));
            }
        }
        for k in 0..nz {
            for i in 0..nx {
                let mut c = vec![
                    (self.u(i + 1, k), -c2 / self.dx),
                    (self.u(i, k), c2 / self.dx),
                ];
                if k + 1 < nz {
                    c.push((self.w(i, k + 1), -c2 / self.dz));
                }
                if k > 0 {
                    c.push((self.w(i, k), c2 / self.dz));
                }
                rows.push((self.p(i, k), c));
                let mut c = vec![];
                if k + 1 < nz {
                    c.push((self.w(i, k + 1), -0.5 * self.n2));
                }
                if k > 0 {
                    c.push((self.w(i, k), -0.5 * self.n2));
                }
                rows.push((self.b(i, k), c));
            }
        }
        rows.sort_by_key(|r| r.0);
        Lin {
            name: "acoustic_v".into(),
            rows,
        }
    }

    /// Centred advection of every field by `ubar`.
    fn advection(&self) -> Lin {
        let s = -self.ubar / (2.0 * self.dx);
        let mut rows = Vec::new();
        let n = self.n();
        // Every field's DOFs run along x in blocks of nx.
        for r in 0..n {
            let base = r - r % self.nx;
            let i = r % self.nx;
            rows.push((
                r,
                vec![(base + (i + 1) % self.nx, s), (base + self.im(i), -s)],
            ));
        }
        Lin {
            name: "advection".into(),
            rows,
        }
    }

    /// Damping of the buoyancy, frozen at the step's start.
    fn damping(&self) -> Lin {
        let mut rows = Vec::new();
        for k in 0..self.nz {
            for i in 0..self.nx {
                rows.push((self.b(i, k), vec![(self.b(i, k), -self.damp)]));
            }
        }
        rows.sort_by_key(|r| r.0);
        Lin {
            name: "damping".into(),
            rows,
        }
    }

    fn problem(&self, u0: Vec<f64>) -> ToyProblem<f64> {
        let n = self.n();
        ToyProblem {
            name: "acoustic_slice".into(),
            n,
            param_names: vec![],
            p: vec![],
            u0,
            tspan: (0.0, 1.0),
            variables: (0..n).map(|j| format!("x{j}")).collect(),
            cells: None,
            operators: vec![
                Arc::new(self.acoustic_h()),
                Arc::new(self.acoustic_v()),
                Arc::new(self.advection()),
                Arc::new(self.damping()),
            ],
            maps: vec![],
            invariants: vec![],
            extents: Default::default(),
            algebraic: Default::default(),
            limits: Default::default(),
            abstols: Default::default(),
            switching: Default::default(),
            handed: Default::default(),
            shapes: Default::default(),
            initial_condition: None,
        }
    }

    /// A smooth initial state touching every field.
    fn smooth(&self) -> Vec<f64> {
        let mut y = vec![0.0; self.n()];
        for k in 0..self.nz {
            for i in 0..self.nx {
                let x = 2.0 * PI * (i as f64 + 0.5) / self.nx as f64;
                let z = PI * (k as f64 + 0.5) / self.nz as f64;
                y[self.p(i, k)] = x.sin() * z.cos();
                y[self.b(i, k)] = 0.3 * (2.0 * x).cos() * z.sin();
                y[self.q(i, k)] = 1.0 + 0.5 * x.cos();
                y[self.u(i, k)] = 0.2 * x.cos() * z.cos();
                if k > 0 {
                    y[self.w(i, k)] = 0.1 * x.sin() * (PI * k as f64 / self.nz as f64).sin();
                }
            }
        }
        y
    }
}

fn rc(node: serde_json::Value, dt: f64) -> RunConfig {
    RunConfig::from_value(&json!({
        "esm_integrator": "0.1.0", "model": "toy:acoustic_slice",
        "schedule": node, "step": {"dt": dt}
    }))
    .unwrap()
}

fn node(ns: usize, vertical: &str, epssm: f64, frozen: bool) -> serde_json::Value {
    let mut v = json!({"split_explicit": {
        "slow": ["advection"], "fast": ["acoustic_h", "acoustic_v"],
        "alg": "WRF_RK3", "substeps": ns,
        "fast_alg": {"forward_backward": {"vertical": vertical, "epssm": epssm}}}});
    if frozen {
        v["split_explicit"]["frozen"] = json!(["damping"]);
    }
    v
}

fn run(sl: &Slice, u0: &[f64], node: serde_json::Value, dt: f64, tf: f64) -> Vec<f64> {
    let r = rc(node, dt);
    let s = RunSpec::<f64>::with_problem(sl.problem(u0.to_vec()), &r, (0.0, tf), None).unwrap();
    let fwd = s.forward_with_history(u0, &[]).unwrap();
    earthsci_integrator::conformance::check_resume(&s, &fwd).unwrap();
    fwd.outputs.last().unwrap().1.clone()
}

/// `A u` of a `Lin`.
fn apply(op: &Lin, u: &[f64]) -> Vec<f64> {
    let mut o = vec![0.0; u.len()];
    Operator::<f64>::rhs(op, &mut o, u, &[], 0.0);
    o
}

/// Solves the dense system `m x = r` by Gaussian elimination with partial
/// pivoting.
fn solve(mut m: Vec<Vec<f64>>, mut r: Vec<f64>) -> Vec<f64> {
    let n = r.len();
    for c in 0..n {
        let piv = (c..n)
            .max_by(|&a, &b| m[a][c].abs().partial_cmp(&m[b][c].abs()).unwrap())
            .unwrap();
        m.swap(c, piv);
        r.swap(c, piv);
        for row in c + 1..n {
            let f = m[row][c] / m[c][c];
            if f != 0.0 {
                for k in c..n {
                    m[row][k] -= f * m[c][k];
                }
                r[row] -= f * r[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| m[c][k] * x[k]).sum();
        x[c] = (r[c] - s) / m[c][c];
    }
    x
}

/// The scheme of spec/methods.md §17 written out on the matrices: the
/// reference every runtime step is checked against.
fn hand_step(
    sl: &Slice,
    y0: &[f64],
    dt: f64,
    ns: usize,
    theta: Option<f64>,
    frozen: bool,
) -> Vec<f64> {
    let (ah, av, adv, dmp) = (
        sl.acoustic_h(),
        sl.acoustic_v(),
        sl.advection(),
        sl.damping(),
    );
    let n = y0.len();
    let vrows: Vec<usize> = av.rows.iter().map(|r| r.0).collect();
    let hrows: Vec<usize> = ah.rows.iter().map(|r| r.0).collect();
    let fastrows: std::collections::BTreeSet<usize> = vrows.iter().chain(&hrows).copied().collect();
    let c = if frozen {
        apply(&dmp, y0)
    } else {
        vec![0.0; n]
    };
    let mut ys = y0.to_vec();
    let dts = dt / ns as f64;
    for (dk, mk, tau) in [
        (dt / 3.0, 1, dt / 3.0),
        (0.5 * dt, ns / 2, dts),
        (dt, ns, dts),
    ] {
        let rs: Vec<f64> = apply(&adv, &ys)
            .iter()
            .zip(&c)
            .map(|(a, b)| a + b)
            .collect();
        let mut y = y0.to_vec();
        for _ in 0..mk {
            // Forward: u.
            let fu = apply(&ah, &y);
            for &j in &hrows {
                y[j] += tau * (fu[j] + rs[j]);
            }
            // Backward: w, p, b, a θ-step (or a forward step).
            let fv = apply(&av, &y);
            match theta {
                Some(th) => {
                    let m = vrows.len();
                    let pos: std::collections::HashMap<usize, usize> =
                        vrows.iter().enumerate().map(|(a, &j)| (j, a)).collect();
                    let mut a = vec![vec![0.0; m]; m];
                    for (a_, (r, cs)) in av.rows.iter().enumerate() {
                        debug_assert_eq!(pos[r], a_);
                        a[a_][a_] += 1.0;
                        for &(j, v) in cs {
                            if let Some(&b) = pos.get(&j) {
                                a[a_][b] -= th * tau * v;
                            }
                        }
                    }
                    let rhs: Vec<f64> = vrows.iter().map(|&j| tau * (fv[j] + rs[j])).collect();
                    let d = solve(a, rhs);
                    for (&j, dj) in vrows.iter().zip(d) {
                        y[j] += dj;
                    }
                }
                None => {
                    for &j in &vrows {
                        y[j] += tau * (fv[j] + rs[j]);
                    }
                }
            }
        }
        for j in 0..n {
            if !fastrows.contains(&j) {
                y[j] = y0[j] + dk * rs[j];
            }
        }
        ys = y;
    }
    ys
}

fn max_rel(a: &[f64], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
        / scale
}

const SL: Slice = Slice {
    nx: 8,
    nz: 5,
    dx: 1.0 / 8.0,
    dz: 0.1,
    cs: 1.0,
    n2: 4.0,
    ubar: 0.3,
    damp: 0.5,
};

#[test]
fn split_checkpoint_preserves_the_held_tendency() {
    let y0 = SL.smooth();
    let dt = 0.0625;
    let mut schedule = node(4, "explicit", 0.1, false);
    schedule["split_explicit"]["frozen"] =
        json!([{"every": "damping", "period": 2.0 * dt, "hold": "tendency"}]);
    let spec = RunSpec::with_problem(
        SL.problem(y0.clone()),
        &rc(schedule, dt),
        (0.0, 4.0 * dt),
        None,
    )
    .unwrap();
    let result = spec.forward_with_history(&y0, &[]).unwrap();
    let mut from = result.checkpoints[1].clone();
    let to = &result.checkpoints[2];
    spec.macro_step(
        from.macro_index,
        &mut from.u,
        &mut from.leaves,
        &from.p,
        from.t,
        to.t,
        to.t - from.t,
        None,
        None,
        &mut from.every,
    )
    .unwrap();
    assert_eq!(from.u, to.u);
    assert_eq!(from.leaves, to.leaves);
}

/// A split step that fails after its last stage has advanced the caller's
/// state in place leaves that state at y^n: here a finishing operator
/// that makes the tracer nonfinite, after the third stage's substeps.
#[test]
fn a_failed_split_step_leaves_the_state_at_its_start() {
    let y0 = SL.smooth();
    let dt = 0.0625;
    let mut problem = SL.problem(y0.clone());
    let q = SL.q(0, 0);
    problem.operators.push(Arc::new(Lin {
        name: "poison".into(),
        rows: vec![(q, vec![(q, f64::NAN)])],
    }));
    let mut schedule = node(4, "implicit", 0.1, false);
    schedule["split_explicit"]["finish_last"] = json!(["poison"]);
    let spec = RunSpec::with_problem(problem, &rc(schedule, dt), (0.0, dt), None).unwrap();
    let mut u = y0.clone();
    let mut persist = spec.schedule.initial_persist();
    let err = spec
        .macro_step(
            0,
            &mut u,
            &mut persist,
            &spec.problem.p,
            0.0,
            dt,
            dt,
            None,
            None,
            &mut Default::default(),
        )
        .expect_err("the finishing operator's NaN fails the step");
    assert!(err.to_string().contains("finishing"), "{err}");
    assert!(
        u.iter().zip(&y0).all(|(a, b)| a.to_bits() == b.to_bits()),
        "the state moved"
    );
}

#[test]
fn split_rejects_nonfinite_slow_only_tendencies() {
    let y0 = SL.smooth();
    let dt = 0.0625;
    let mut problem = SL.problem(y0.clone());
    problem.operators.retain(|op| op.name() != "advection");
    let q = SL.q(0, 0);
    problem.operators.push(Arc::new(Lin {
        name: "advection".into(),
        rows: vec![(q, vec![(q, f64::NAN)])],
    }));
    let spec = RunSpec::with_problem(
        problem,
        &rc(node(4, "explicit", 0.1, false), dt),
        (0.0, dt),
        None,
    )
    .unwrap();
    let error = spec.forward(&y0, &[]).unwrap_err();
    assert!(error.to_string().contains("nonfinite slow tendency"));
}

#[test]
fn matches_the_hand_written_scheme() {
    let y0 = SL.smooth();
    let (dt, ns, steps) = (0.2, 6, 5);
    for (vertical, epssm, theta) in [
        ("implicit", 0.1, Some(0.55)),
        ("implicit", 0.0, Some(0.5)),
        ("explicit", 0.1, None),
    ] {
        for frozen in [false, true] {
            let got = run(
                &SL,
                &y0,
                node(ns, vertical, epssm, frozen),
                dt,
                dt * steps as f64,
            );
            let mut want = y0.clone();
            for _ in 0..steps {
                want = hand_step(&SL, &want, dt, ns, theta, frozen);
            }
            let e = max_rel(&got, &want);
            eprintln!("vertical {vertical}, epssm {epssm}, frozen {frozen}: max rel diff {e:e}");
            assert!(e < 1e-12, "{vertical} {epssm} {frozen}: {e:e}");
        }
    }
}

/// D199: with `implicit_solve: "linearized"` each vertically implicit
/// θ-step is one linear solve. The slice's operators are linear and
/// autonomous, so it is the converged θ-step, and the hand-written scheme,
/// to rounding, with one right-hand-side call per θ-step instead of a Newton
/// iteration's. A forward substep makes one call in either mode (no
/// first-same-as-last evaluation).
#[test]
fn linearized_theta_steps_match_the_hand_written_scheme_in_fewer_calls() {
    let y0 = SL.smooth();
    let (dt, ns, steps) = (0.2, 6, 5);
    // The run's end state, its right-hand-side calls and the number of
    // times the θ-stepped operator's Jacobian was formed.
    let counted = |v: serde_json::Value| {
        let r = rc(v, dt);
        let jacs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut problem = SL.problem(y0.clone());
        let v_at = problem
            .operators
            .iter()
            .position(|o| o.name() == "acoustic_v")
            .unwrap();
        problem.operators[v_at] = Arc::new(CountJac {
            lin: SL.acoustic_v(),
            jacs: jacs.clone(),
        });
        let s = RunSpec::<f64>::with_problem(problem, &r, (0.0, dt * steps as f64), None).unwrap();
        let fwd = s.forward(&y0, &[]).unwrap();
        let nj = jacs.load(std::sync::atomic::Ordering::Relaxed);
        (fwd.outputs.last().unwrap().1.clone(), fwd.rhs_calls, nj)
    };
    let calls = |v: serde_json::Value| {
        let (y, n, _) = counted(v);
        (y, n)
    };
    for frozen in [false, true] {
        let conv = node(ns, "implicit", 0.1, frozen);
        let mut lin = conv.clone();
        lin["split_explicit"]["fast_alg"]["forward_backward"]["implicit_solve"] =
            json!("linearized");
        let (got, n_lin) = calls(lin);
        let (conv_y, n_conv) = calls(conv);
        let mut want = y0.clone();
        for _ in 0..steps {
            want = hand_step(&SL, &want, dt, ns, Some(0.55), frozen);
        }
        let (e, ec) = (max_rel(&got, &want), max_rel(&got, &conv_y));
        eprintln!("frozen {frozen}: linearized against hand {e:e}, against converged {ec:e}; calls {n_lin} against {n_conv}");
        assert!(e < 1e-12 && ec < 1e-10, "frozen {frozen}: {e:e} {ec:e}");
        // Per step: the slow operator 3 times, then (1 + ns/2 + ns) substeps
        // each with one forward call and one θ-step call.
        let substeps = (1 + ns / 2 + ns) as u64;
        assert_eq!(n_lin, steps as u64 * (3 + 2 * substeps), "frozen {frozen}");
        assert!(n_conv > n_lin);
        // jacobian "stage": the slice's Jacobian is constant, so reusing the
        // stage's first factorization changes nothing but the work.
        let mut stage = node(ns, "implicit", 0.1, frozen);
        stage["split_explicit"]["fast_alg"]["forward_backward"]["implicit_solve"] =
            json!("linearized");
        stage["split_explicit"]["fast_alg"]["forward_backward"]["jacobian"] = json!("stage");
        let (st, n_st, j_st) = counted(stage);
        let es = max_rel(&st, &want);
        eprintln!("frozen {frozen}: stage Jacobian against hand {es:e}");
        assert!(
            es < 1e-12 && n_st == n_lin,
            "frozen {frozen}: {es:e} {n_st}"
        );
        // The work it saves: acoustic_v's Jacobian is formed (and the
        // θ-step's matrix factored) once per θ-step with "substep", once
        // per stage with "stage". A path that factored at every substep
        // would fail here though its result and call count would not move.
        let lin = {
            let mut v = node(ns, "implicit", 0.1, frozen);
            v["split_explicit"]["fast_alg"]["forward_backward"]["implicit_solve"] =
                json!("linearized");
            v
        };
        let (_, _, j_lin) = counted(lin);
        eprintln!("frozen {frozen}: Jacobians {j_lin} per substep, {j_st} per stage");
        assert_eq!(j_lin, steps * substeps as usize, "frozen {frozen}");
        assert_eq!(j_st, steps * 3, "frozen {frozen}");
    }
    // jacobian "stage" needs the linearized step.
    let mut bad = node(ns, "implicit", 0.1, false);
    bad["split_explicit"]["fast_alg"]["forward_backward"]["jacobian"] = json!("stage");
    let refused = |bad: serde_json::Value| {
        RunConfig::from_value(&json!({
            "esm_integrator": "0.1.0", "model": "toy:acoustic_slice",
            "schedule": bad, "step": {"dt": dt}
        }))
        .and_then(|c| c.schedule_node().map(|_| ()))
        .is_err()
    };
    assert!(refused(bad));
    // The option belongs to the implicit vertical.
    let mut bad = node(ns, "explicit", 0.1, false);
    bad["split_explicit"]["fast_alg"]["forward_backward"]["implicit_solve"] = json!("linearized");
    assert!(refused(bad));
}

#[test]
fn horizontal_forward_backward_limit_is_cs_tau_over_dx_one() {
    // One layer: no w, so the system is u_t = −p_x, p_t = −cs² u_x, and
    // without slow terms a step is ns forward–backward substeps. For the
    // 2Δx wave, s = cs·τ·(2/Δx), the substep's eigenvalues solve
    // λ² − (2 − s²)λ + 1 = 0: |λ| = 1 for s ≤ 2, and above it the larger
    // is ((s² − 2) + √((s² − 2)² − 4))/2.
    for ratio in [0.98, 1.02] {
        let sl = Slice {
            nz: 1,
            ubar: 0.0,
            damp: 0.0,
            n2: 0.0,
            ..SL
        };
        let ns = 4;
        let tau = ratio * sl.dx / sl.cs;
        let dt = tau * ns as f64;
        let steps = 50; // 200 substeps
        let mut y0 = vec![0.0; sl.n()];
        for i in 0..sl.nx {
            y0[sl.p(i, 0)] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let got = run(
            &sl,
            &y0,
            node(ns, "implicit", 0.1, false),
            dt,
            dt * steps as f64,
        );
        let amp = got.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let s = 2.0 * sl.cs * tau / sl.dx;
        let nsub = (ns * steps) as f64;
        if ratio < 1.0 {
            // Neutral: the 2Δx wave's u and p stay bounded by the
            // invariant of the forward–backward map.
            assert!(amp < 10.0, "{ratio}: {amp}");
        } else {
            let lam = ((s * s - 2.0) + ((s * s - 2.0).powi(2) - 4.0).sqrt()) / 2.0;
            let rate = amp.ln() / nsub;
            eprintln!(
                "cs·τ/Δx = {ratio}: growth per substep {:.9} (analytic {:.9})",
                rate.exp(),
                lam
            );
            assert!(
                (rate - lam.ln()).abs() < 0.02 * lam.ln(),
                "{rate} vs {}",
                lam.ln()
            );
            assert!(amp > 10.0, "unstable above the limit: {amp}");
        }
    }
}

#[test]
fn vertical_theta_step_amplification_is_exact() {
    // Horizontally uniform vertical acoustic mode m: p_k = cos(mπ(k+½)/nz),
    // w = 0, N² = 0, no slow terms. The discrete frequency is
    // ω = (2cs/Δz)·sin(mπ/(2nz)); a θ-substep multiplies the mode's energy
    // Σ w² + p²/cs² by |λ|² = (1 + (1−θ)²ω²τ²)/(1 + θ²ω²τ²) exactly, and a
    // forward step by 1 + ω²τ².
    let sl = Slice {
        nx: 4,
        nz: 10,
        ubar: 0.0,
        damp: 0.0,
        n2: 0.0,
        ..SL
    };
    let m = 3.0;
    let omega = 2.0 * sl.cs / sl.dz * (m * PI / (2.0 * sl.nz as f64)).sin();
    let mut y0 = vec![0.0; sl.n()];
    for k in 0..sl.nz {
        for i in 0..sl.nx {
            y0[sl.p(i, k)] = (m * PI * (k as f64 + 0.5) / sl.nz as f64).cos();
        }
    }
    let energy = |y: &[f64]| -> f64 {
        let mut e = 0.0;
        for i in 0..sl.nx {
            for k in 0..sl.nz {
                e += y[sl.p(i, k)].powi(2) / (sl.cs * sl.cs);
            }
            for k in 1..sl.nz {
                e += y[sl.w(i, k)].powi(2);
            }
        }
        e
    };
    let e0 = energy(&y0);
    let ns = 6;
    let tau = 5.0 * sl.dz / sl.cs; // five times the explicit limit
    let dt = tau * ns as f64;
    let steps = 4;
    let nsub = (ns * steps) as i32;
    let wt = omega * tau;
    for epssm in [0.1, 0.0, 0.5] {
        let th = 0.5 * (1.0 + epssm);
        let got = run(
            &sl,
            &y0,
            node(ns, "implicit", epssm, false),
            dt,
            dt * steps as f64,
        );
        let ratio = energy(&got) / e0;
        let lam2 = (1.0 + (1.0 - th).powi(2) * wt * wt) / (1.0 + th * th * wt * wt);
        let want = lam2.powi(nsub);
        eprintln!("epssm {epssm}: energy ratio {ratio:.15e}, analytic {want:.15e}");
        assert!(
            (ratio - want).abs() <= 1e-10 * want.max(1e-300),
            "{ratio} vs {want}"
        );
        assert!(ratio <= 1.0 + 1e-12);
    }
    let got = run(
        &sl,
        &y0,
        node(ns, "explicit", 0.1, false),
        dt,
        dt * steps as f64,
    );
    let ratio = energy(&got) / e0;
    let want = (1.0 + wt * wt).powi(nsub);
    eprintln!("explicit: energy ratio {ratio:e}, analytic {want:e}");
    assert!((ratio - want).abs() <= 1e-8 * want, "{ratio} vs {want}");
}

#[test]
fn slow_part_is_third_order_rk3() {
    // cs = N² = 0: the fast operators vanish, every stage is
    // y^n + Δ_k f(y*), and the step is Wicker–Skamarock RK3, third order on
    // a linear problem. Centred advection of q = sin(k x) is exact as
    // sin(k x − c t), c = ubar·sin(kΔx)/Δx.
    let sl = Slice {
        cs: 0.0,
        n2: 0.0,
        damp: 0.0,
        ubar: 1.0,
        nx: 16,
        nz: 2,
        dx: 1.0 / 16.0,
        ..SL
    };
    let kw = 2.0 * PI;
    let c = sl.ubar * (kw * sl.dx).sin() / sl.dx;
    let tf = 1.0;
    let mut y0 = vec![0.0; sl.n()];
    for k in 0..sl.nz {
        for i in 0..sl.nx {
            y0[sl.q(i, k)] = (kw * i as f64 * sl.dx).sin();
        }
    }
    let mut errs = Vec::new();
    for nsteps in [10, 20, 40, 80] {
        let dt = tf / nsteps as f64;
        let got = run(&sl, &y0, node(4, "implicit", 0.1, false), dt, tf);
        let mut e = 0.0f64;
        for k in 0..sl.nz {
            for i in 0..sl.nx {
                let exact = (kw * i as f64 * sl.dx - c * tf).sin();
                e = e.max((got[sl.q(i, k)] - exact).abs());
            }
        }
        errs.push(e);
    }
    for w in errs.windows(2) {
        let order = (w[0] / w[1]).log2();
        eprintln!("RK3 error {:e} -> {:e}, order {order:.3}", w[0], w[1]);
        assert!((order - 3.0).abs() < 0.15, "order {order}");
    }
}

#[test]
fn refusals() {
    let y0 = SL.smooth();
    let try_run = |v: serde_json::Value| -> String {
        let r = rc(v, 0.1);
        match RunSpec::<f64>::with_problem(SL.problem(y0.clone()), &r, (0.0, 0.1), None) {
            Ok(_) => String::new(),
            Err(e) => e.to_string(),
        }
    };
    assert!(try_run(node(5, "implicit", 0.1, false)).contains("even"));
    let mut v = node(4, "implicit", 0.1, false);
    v["split_explicit"]["fast"] = json!(["acoustic_v", "acoustic_v"]);
    assert!(try_run(v).contains("earlier fast operator"));
    let mut v = node(4, "implicit", 0.1, false);
    v["split_explicit"]["alg"] = json!("RK3");
    assert!(try_run(v).contains("WRF_RK3"));
    // D178: an `average` entry that no scalar operator averages (here,
    // without a plan, none does) is refused, not ignored.
    let mut v = node(4, "implicit", 0.1, false);
    v["split_explicit"]["average"] = json!(["Dyn.ru_m"]);
    let e = try_run(v);
    assert!(e.contains("no scalar operator of the node averages"), "{e}");
}

#[test]
fn whole_scheme_converges() {
    // Fast and slow together, no frozen operator, against a fine RK4
    // integration of the full linear system, at a fixed ns as Δ halves.
    // The scheme is first order: the forward–backward substep advances
    // u before (w, p, b), a first-order splitting of the fast system
    // (symplectic Euler on its horizontal part), whatever θ the vertical
    // part takes; the matches_the_hand_written_scheme test shows the
    // runtime is that scheme to roundoff.
    let sl = Slice { damp: 0.0, ..SL };
    let y0 = sl.smooth();
    let tf = 0.4;
    let ops = [sl.acoustic_h(), sl.acoustic_v(), sl.advection()];
    let f = |y: &[f64]| -> Vec<f64> {
        let mut o = vec![0.0; y.len()];
        for op in &ops {
            Operator::<f64>::rhs(op, &mut o, y, &[], 0.0);
        }
        o
    };
    let mut yr = y0.clone();
    let h = tf / 20000.0;
    for _ in 0..20000 {
        let ax = |a: &[f64], s: f64, b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(x, y)| x + s * y).collect()
        };
        let k1 = f(&yr);
        let k2 = f(&ax(&yr, h / 2.0, &k1));
        let k3 = f(&ax(&yr, h / 2.0, &k2));
        let k4 = f(&ax(&yr, h, &k3));
        for i in 0..yr.len() {
            yr[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    for epssm in [0.0, 0.1] {
        let mut errs = Vec::new();
        for nsteps in [8, 16, 32, 64] {
            let dt = tf / nsteps as f64;
            let got = run(&sl, &y0, node(4, "implicit", epssm, false), dt, tf);
            errs.push(max_rel(&got, &yr));
        }
        let orders: Vec<f64> = errs.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
        eprintln!("epssm {epssm}: errors {errs:?}, orders {orders:?}");
        let last = *orders.last().unwrap();
        assert!((last - 1.0).abs() < 0.1, "epssm {epssm}: order {last}");
    }
}

#[test]
fn automatic_theta_keeps_independent_tracers_in_scalar_blocks() {
    use earthsci_integrator::planned::load_plan;
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    use serde_json::Value;
    use std::path::Path;

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/runtime/parameter_stencil_block");
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(fixture.join(name)).unwrap()).unwrap()
    };
    let mut model = read("model.esm");
    let col = &mut model["models"]["Col"];
    let tracer = col["variables"]["c"].clone();
    col["variables"]["tracer"] = tracer;
    // Give the tracer the same parameter-only stencil as c, with its own
    // diagonal state Jacobian and no dependence on c.
    let equations = col["equations"].as_array_mut().unwrap();
    let mut tracer_eq = equations[1].clone();
    tracer_eq["lhs"]["args"][0] = json!("tracer");
    tracer_eq["rhs"] = tracer_eq["rhs"]["args"][0].clone();
    tracer_eq["rhs"]["expr"]["args"][1]["args"][0] = json!("tracer");
    equations.push(tracer_eq);

    let mut config = read("block.run.json");
    config["schedule"] = json!({"split_explicit": {
        "slow": ["horiz", "chemistry"], "fast": ["vert"], "alg": "WRF_RK3", "substeps": 2
    }});
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("case.run.json");
    std::fs::write(dir.path().join("model.esm"), model.to_string()).unwrap();
    std::fs::write(&input, config.to_string()).unwrap();
    let planned = plan(&input, &Options::default(), &AstDiffBands).unwrap();
    assert!(planned.structures["vert"].block.is_some());
    planned.write(dir.path()).unwrap();
    let lp = load_plan::<f64>(dir.path()).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let fast = &spec.schedule.splits[0].fast[0];
    assert_eq!(fast.dofs.len(), 2 * 5 * 3 * 4);
    assert_eq!(
        fast.structure,
        Structure::BlockDiagonal {
            ncells: fast.dofs.len(),
            n: 1,
        }
    );
}

/// Planned end to end: a model whose fast part is a damped oscillator in
/// each of three cells (`Fu`: u' = −ω p, `Fp`: p' = ω u − c p, coupled to
/// its own state, so a θ-step) and whose slow part is a tracer that decays
/// and is fed by p (`S`: q' = −k q + g p), planned and run through
/// `split_explicit`, against the scheme written out on the scalars.
#[test]
fn planned_model_matches_the_hand_written_scheme() {
    use earthsci_integrator::planned::{load_plan, load_plan_files};
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    use std::path::Path;
    let (w, c, k, g) = (3.0, 0.7, 0.4, 0.25);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let faq =
        |expr| json!({"op":"faq","args":[],"output_idx":["i"],"ranges":{"i":[1,3]},"expr":expr});
    let ix = |name: &str| json!({"op":"index","args":[name,"i"]});
    let dx = |name: &str| json!({"op":"D","args":[name],"wrt":"t"});
    let var = |d: f64| json!({"type":"unknown","shape":["x"],"default":d});
    let mul = |a: f64, b: serde_json::Value| json!({"op":"*","args":[a,b]});
    let add = |a: serde_json::Value, b: serde_json::Value| json!({"op":"+","args":[a,b]});
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-oscillator"},
        "solver":{"time_span":{"start":0,"end":dt * steps as f64}},
        "index_sets":{"x":{"kind":"interval","size":3}},
        "models":{
            "Fu":{"variables":{"u":var(1.0)},"equations":[
                {"lhs":dx("u"),"rhs":faq(mul(-w, ix("Fp.p")))}]},
            "Fp":{"variables":{"p":var(0.5)},"equations":[
                {"lhs":dx("p"),"rhs":faq(add(mul(w, ix("Fu.u")), mul(-c, ix("p"))))}]},
            "S":{"variables":{"q":var(2.0)},"equations":[
                {"lhs":dx("q"),"rhs":faq(add(mul(-k, ix("q")), mul(g, ix("Fp.p"))))}]}
        }
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let rc = json!({"esm_integrator":"0.1.0","model":"model.esm","axes":{"horizontal":["x"]},
        "operators":{"fu":{"select":{"components":"Fu"}},"fp":{"select":{"components":"Fp"}},
                     "s":{"select":{"components":"S"}}},
        "schedule":{"split_explicit":{"slow":"s","fast":["fu","fp"],"alg":"WRF_RK3","substeps":ns,
            "fast_alg":{"forward_backward":{"vertical":"implicit","epssm":epssm}}}},
        "step":{"dt":dt}});
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    let planned =
        plan(&input, &Options::default(), &AstDiffBands).unwrap_or_else(|e| panic!("plan: {e}"));
    planned.write(&dir).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("load: {e}"));
    assert!(!dir.join("derived/s.jacobian.esm").exists());
    assert!(!dir.join("derived/fu.jacobian.esm").exists());
    let split = dir.join("derived/fp.split_jacobian.esm");
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(split).unwrap()).unwrap();
    assert_eq!(
        doc["models"]["JacobianEval"]["equations"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let fp = lp.problem.operator("fp").unwrap();
    assert!(!fp.provides(earthsci_integrator::operator::Call::Jac));
    let written = fp.writes();
    assert!(fp.provides_jac_over(&written));
    assert!(fp.provides_jac_over(&[written[0], written[2]]));
    let external = lp.problem.operator("fu").unwrap().writes()[0];
    let mut mixed = vec![written[0], external];
    mixed.sort_unstable();
    assert!(!fp.provides_jac_over(&mixed));
    assert_eq!(fp.reads().unwrap().len(), 6);
    assert_eq!(lp.problem.operator("fu").unwrap().reads().unwrap().len(), 3);
    let names = lp.problem.variables.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    earthsci_integrator::conformance::check_resume(&spec, &out).unwrap();
    let got = &out.outputs.last().unwrap().1;

    // The scheme on the scalars of one cell.
    let th = 0.5 * (1.0 + epssm);
    let (mut u, mut p, mut q) = (1.0f64, 0.5f64, 2.0f64);
    for _ in 0..steps {
        let (un, pn, qn) = (u, p, q);
        let (mut us, mut ps, mut qs) = (un, pn, qn);
        let dts = dt / ns as f64;
        for (dk, mk, tau) in [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ] {
            let r = -k * qs + g * ps;
            let (mut uu, mut pp) = (un, pn);
            for _ in 0..mk {
                uu += tau * (-w * pp);
                pp = (pp + tau * (w * uu - (1.0 - th) * c * pp)) / (1.0 + th * tau * c);
            }
            us = uu;
            ps = pp;
            qs = qn + dk * r;
        }
        u = us;
        p = ps;
        q = qs;
    }
    for (name, v) in names.iter().zip(got) {
        let want = if name.contains(".u") {
            u
        } else if name.contains(".p") {
            p
        } else {
            q
        };
        assert!(
            (v - want).abs() <= 1e-12 * want.abs().max(1.0),
            "{name}: {v} vs {want}"
        );
    }

    // A regular leaf makes the planner emit a full Jacobian.
    // Older plans may use it for the split schedule, but it must keep its kind.
    let mut full_rc = rc;
    full_rc["schedule"] = json!({"leaf":["fu", "fp", "s"], "alg":"ForwardEuler", "dt":"step"});
    std::fs::write(&input, serde_json::to_vec(&full_rc).unwrap()).unwrap();
    let full = plan(&input, &Options::default(), &AstDiffBands).unwrap();
    let full_path = "derived/fp.jacobian.esm";
    let split_path = "derived/fp.split_jacobian.esm";
    let mut files = planned.files().unwrap();
    let mut manifest = planned.plan_json();
    let derived = manifest["derived"].as_object_mut().unwrap();
    derived.remove(split_path).unwrap();
    derived.insert(full_path.into(), full.derived_json()[full_path].clone());
    files.remove(split_path).unwrap();
    files.insert(
        full_path.into(),
        full.documents["fp"].jacobian.clone().unwrap(),
    );
    files.insert("plan.json".into(), serde_json::to_vec(&manifest).unwrap());
    load_plan_files::<f64>(&files).unwrap_or_else(|e| panic!("load legacy full Jacobian: {e}"));

    manifest["derived"][full_path]["kind"] = json!("split_jacobian");
    files.insert("plan.json".into(), serde_json::to_vec(&manifest).unwrap());
    let Err(e) = load_plan_files::<f64>(&files) else {
        panic!("mislabeled full Jacobian was accepted")
    };
    assert!(
        e.to_string()
            .contains("operator fp: its split_jacobian document has 2 band fields, expected 1"),
        "{e}"
    );
}

/// The vertical acoustic operator with a state-dependent sound speed whose
/// square is a held input (D176): `p_t = −c²(q, b)(∂u/∂x + ∂w/∂z)` with
/// `c² = cs²(1 + α q + β b)`, `q` the slow-only tracer and `b` a fast state.
/// `hold` keeps `c²` at the state it is given and counts its calls; every
/// right-hand side reads the kept values, so the operator is linear in its
/// states between holds, as WRF's acoustic step is about the stage's
/// predictor.
struct HeldAcoustic {
    sl: Slice,
    alpha: f64,
    beta: f64,
    /// The `w` and `b` rows, as in `acoustic_v`.
    lin: Lin,
    /// Per point `(i, k)`, its `p` row's entries without the `c²` factor.
    prow: Vec<(usize, Vec<(usize, f64)>)>,
    c2: std::sync::Mutex<Option<Vec<f64>>>,
    holds: std::sync::atomic::AtomicUsize,
}

impl HeldAcoustic {
    fn new(sl: Slice, alpha: f64, beta: f64) -> HeldAcoustic {
        let full = sl.acoustic_v();
        let (mut lin, mut prow) = (Vec::new(), Vec::new());
        let c2 = sl.cs * sl.cs;
        for (r, cs) in full.rows {
            if r >= sl.p(0, 0) && r < sl.b(0, 0) {
                prow.push((r, cs.into_iter().map(|(j, a)| (j, a / c2)).collect()));
            } else {
                lin.push((r, cs));
            }
        }
        HeldAcoustic {
            sl,
            alpha,
            beta,
            lin: Lin {
                name: "acoustic_v".into(),
                rows: lin,
            },
            prow,
            c2: std::sync::Mutex::new(None),
            holds: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// `c²` at each point of the state `u`.
    fn c2_at(&self, u: &[f64]) -> Vec<f64> {
        let sl = &self.sl;
        let c2 = sl.cs * sl.cs;
        self.prow
            .iter()
            .map(|(r, _)| {
                let pt = r - sl.p(0, 0);
                let (i, k) = (pt % sl.nx, pt / sl.nx);
                c2 * (1.0 + self.alpha * u[sl.q(i, k)] + self.beta * u[sl.b(i, k)])
            })
            .collect()
    }

    fn held(&self) -> Vec<f64> {
        self.c2
            .lock()
            .unwrap()
            .clone()
            .expect("a right-hand side before any hold")
    }

    /// `f(u)` with `c²` given.
    fn apply_with(&self, c2: &[f64], u: &[f64]) -> Vec<f64> {
        let mut o = apply(&self.lin, u);
        for ((r, cs), c) in self.prow.iter().zip(c2) {
            o[*r] += c * cs.iter().map(|&(j, a)| a * u[j]).sum::<f64>();
        }
        o
    }
}

impl<T: Scalar> Operator<T> for HeldAcoustic {
    fn name(&self) -> &str {
        "acoustic_v"
    }
    fn structure(&self) -> Structure {
        Structure::Dense
    }
    fn depends_on_t(&self) -> bool {
        false
    }
    fn linear_in_u(&self) -> bool {
        true
    }
    fn writes(&self) -> Vec<usize> {
        let mut w: Vec<usize> = Operator::<T>::writes(&self.lin);
        w.extend(self.prow.iter().map(|(r, _)| *r));
        w.sort_unstable();
        w
    }
    fn reads(&self) -> Option<Vec<usize>> {
        let mut v: Vec<usize> = Operator::<T>::reads(&self.lin).unwrap();
        v.extend(
            self.prow
                .iter()
                .flat_map(|(_, c)| c.iter().map(|(j, _)| *j)),
        );
        v.sort_unstable();
        v.dedup();
        Some(v)
    }
    fn provides(&self, _call: Call) -> bool {
        true
    }
    fn holds(&self) -> bool {
        true
    }
    fn hold(&self, u: &[T], _p: &[f64], _t: f64) {
        let u: Vec<f64> = u.iter().map(|x| x.to_f64()).collect();
        *self.c2.lock().unwrap() = Some(self.c2_at(&u));
        self.holds
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    fn rhs(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        Operator::<T>::rhs(&self.lin, out, u, p, t);
        for ((r, cs), c) in self.prow.iter().zip(self.held()) {
            let s: f64 = cs.iter().map(|&(j, a)| a * u[j].to_f64()).sum();
            out[*r] += T::from_f64(c * s);
        }
    }
    fn jvp_u(&self, out: &mut [T], _u: &[T], p: &[f64], t: f64, v: &[T]) {
        Operator::<T>::rhs(self, out, v, p, t)
    }
    fn vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        Operator::<T>::vjp_u(&self.lin, out, u, p, t, w);
        for ((r, cs), c) in self.prow.iter().zip(self.held()) {
            for &(j, a) in cs {
                out[j] += T::from_f64(c * a * w[*r].to_f64());
            }
        }
    }
    fn vjp_p(&self, _out: &mut [f64], _u: &[T], _p: &[f64], _t: f64, _w: &[T]) {}
    fn jac(&self, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        Operator::<T>::jac(&self.lin, out, u, p, t);
        for ((r, cs), c) in self.prow.iter().zip(self.held()) {
            for &(j, a) in cs {
                out.add(*r, j, T::from_f64(c * a));
            }
        }
    }
}

/// WRF's scheme with the acoustic coefficient `c²` taken at `at`: the
/// stage's predictor (`small_step_prep`, D176), or, for the comparison that
/// shows the hold matters, each substep's start.
#[derive(Clone, Copy, PartialEq)]
enum C2At {
    Predictor,
    Substep,
}

fn hand_step_held(
    ha: &HeldAcoustic,
    y0: &[f64],
    dt: f64,
    ns: usize,
    theta: f64,
    at: C2At,
) -> Vec<f64> {
    let sl = &ha.sl;
    let (ah, adv) = (sl.acoustic_h(), sl.advection());
    let n = y0.len();
    let hrows: Vec<usize> = ah.rows.iter().map(|r| r.0).collect();
    let mut vrows: Vec<usize> = ha.lin.rows.iter().map(|r| r.0).collect();
    vrows.extend(ha.prow.iter().map(|r| r.0));
    vrows.sort_unstable();
    let fastrows: std::collections::BTreeSet<usize> = vrows.iter().chain(&hrows).copied().collect();
    let pos: std::collections::HashMap<usize, usize> =
        vrows.iter().enumerate().map(|(a, &j)| (j, a)).collect();
    let mut ys = y0.to_vec();
    let dts = dt / ns as f64;
    for (dk, mk, tau) in [
        (dt / 3.0, 1, dt / 3.0),
        (0.5 * dt, ns / 2, dts),
        (dt, ns, dts),
    ] {
        let rs = apply(&adv, &ys);
        let c2_star = ha.c2_at(&ys);
        let mut y = y0.to_vec();
        for _ in 0..mk {
            let fu = apply(&ah, &y);
            for &j in &hrows {
                y[j] += tau * (fu[j] + rs[j]);
            }
            let c2 = match at {
                C2At::Predictor => c2_star.clone(),
                C2At::Substep => ha.c2_at(&y),
            };
            let fv = ha.apply_with(&c2, &y);
            // θ-step on the rows of the operator, c² fixed.
            let m = vrows.len();
            let mut a = vec![vec![0.0; m]; m];
            for (a_, row) in a.iter_mut().enumerate() {
                row[a_] += 1.0;
            }
            for (r, cs) in &ha.lin.rows {
                for &(j, v) in cs {
                    if let Some(&b) = pos.get(&j) {
                        a[pos[r]][b] -= theta * tau * v;
                    }
                }
            }
            for ((r, cs), c) in ha.prow.iter().zip(&c2) {
                for &(j, v) in cs {
                    if let Some(&b) = pos.get(&j) {
                        a[pos[r]][b] -= theta * tau * c * v;
                    }
                }
            }
            let rhs: Vec<f64> = vrows.iter().map(|&j| tau * (fv[j] + rs[j])).collect();
            let d = solve(a, rhs);
            for (&j, dj) in vrows.iter().zip(d) {
                y[j] += dj;
            }
        }
        for j in 0..n {
            if !fastrows.contains(&j) {
                y[j] = y0[j] + dk * rs[j];
            }
        }
        ys = y;
    }
    ys
}

/// D176: a fast operator's held inputs are taken once per RK stage, at the
/// stage's predictor, and are constants of the stage's substeps, as WRF
/// takes its acoustic coefficients in `small_step_prep`/`calc_coef_w`.
#[test]
fn held_inputs_are_taken_at_each_stage_predictor() {
    let (alpha, beta) = (0.3, 0.8);
    let y0 = SL.smooth();
    let (dt, ns, steps, epssm) = (0.2, 6, 5, 0.1);
    let theta = 0.5 * (1.0 + epssm);
    let ha = Arc::new(HeldAcoustic::new(SL, alpha, beta));
    let mut pb = SL.problem(y0.clone());
    pb.operators[1] = ha.clone();
    let r = rc(node(ns, "implicit", epssm, false), dt);
    let s = RunSpec::<f64>::with_problem(pb, &r, (0.0, dt * steps as f64), None).unwrap();
    let got = s
        .forward(&y0, &[])
        .unwrap()
        .outputs
        .last()
        .unwrap()
        .1
        .clone();

    let (mut want, mut per_substep) = (y0.clone(), y0.clone());
    for _ in 0..steps {
        want = hand_step_held(&ha, &want, dt, ns, theta, C2At::Predictor);
        per_substep = hand_step_held(&ha, &per_substep, dt, ns, theta, C2At::Substep);
    }
    let e = max_rel(&got, &want);
    let d = max_rel(&per_substep, &want);
    let calls = ha.holds.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!("stage hold: max rel diff {e:e} from the scheme with c² at y*; that scheme differs from c² at each substep by {d:e}; {calls} holds over {steps} steps");
    assert!(e < 1e-12, "{e:e}");
    // The comparison is binding: holding at each substep is a different
    // scheme, far outside round-off.
    assert!(d > 1e-6, "{d:e}");
    // Three stages a step, one hold each.
    assert_eq!(calls, 3 * steps);
}

/// The scalar model of [`planned_hold`]: an oscillator `Fu`/`Fp` whose
/// damping `Fp.cc = c(1 + a q + b p²)` is an observed reading the slow
/// tracer `S.q` and the fast state itself, and the node's run config with
/// `hold` set to `hold`.
fn planned_hold_case(dir: &std::path::Path, hold: serde_json::Value) -> std::path::PathBuf {
    let (w, c, k, g, a, b) = (3.0, 0.7, 0.4, 0.25, 0.3, 0.6);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let dx = |name: &str| json!({"op":"D","args":[name],"wrt":"t"});
    let var = |d: f64| json!({"type":"unknown","default":d});
    let mul = |x: serde_json::Value, y: serde_json::Value| json!({"op":"*","args":[x,y]});
    let add = |x: serde_json::Value, y: serde_json::Value| json!({"op":"+","args":[x,y]});
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-held"},
        "solver":{"time_span":{"start":0,"end":dt * steps as f64}},
        "models":{
            "Fu":{"variables":{"u":var(1.0)},"equations":[
                {"lhs":dx("u"),"rhs":mul(json!(-w), json!("Fp.p"))}]},
            "Fp":{"variables":{"p":var(0.5),"cc":{"type":"unknown"}},"equations":[
                {"lhs":dx("p"),"rhs":add(mul(json!(w), json!("Fu.u")), mul(json!(-1.0), mul(json!("cc"), json!("p"))))},
                {"lhs":"cc","rhs":mul(json!(c), add(json!(1.0), add(mul(json!(a), json!("S.q")), mul(json!(b), mul(json!("p"), json!("p"))))))}]},
            "S":{"variables":{"q":var(2.0),"qq":{"type":"unknown"}},"equations":[
                {"lhs":dx("q"),"rhs":add(mul(json!(-k), json!("qq")), mul(json!(g), json!("Fp.p")))},
                {"lhs":"qq","rhs":json!("q")}]}
        }
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let mut body = json!({"slow":"s","fast":["fu","fp"],"alg":"WRF_RK3","substeps":ns,
        "fast_alg":{"forward_backward":{"vertical":"implicit","epssm":epssm}}});
    if !hold.is_null() {
        body["hold"] = hold;
    }
    let rc = json!({"esm_integrator":"0.1.0","model":"model.esm",
        "operators":{"fu":{"select":{"components":"Fu"}},"fp":{"select":{"components":"Fp"}},
                     "s":{"select":{"components":"S"}}},
        "schedule":{"split_explicit":body},
        "step":{"dt":dt}});
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    input
}

/// D176, planned end to end: `hold: ["Fp.cc"]` makes the damping a held
/// input of `fp`, taken at each stage's predictor; the run matches the
/// scheme written out on the scalars with `cc` at `y*`.
#[test]
fn planned_hold() {
    use earthsci_integrator::planned::load_plan;
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let (w, c, k, g, a, b) = (3.0, 0.7, 0.4, 0.25, 0.3, 0.6);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_hold");
    let input = planned_hold_case(&dir, json!(["Fp.cc"]));
    let p =
        plan(&input, &Options::default(), &AstDiffBands).unwrap_or_else(|e| panic!("plan: {e}"));
    p.write(&dir).unwrap();
    let pj: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(
        pj["operators"]["fp"]["held"],
        json!(["Fp.cc"]),
        "{}",
        pj["operators"]
    );
    assert!(pj["operators"]["fu"]
        .get("held")
        .is_none_or(|h| h.is_null()));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("load: {e}"));
    let names = lp.problem.variables.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    earthsci_integrator::conformance::check_resume(&spec, &out).unwrap();
    let got = &out.outputs.last().unwrap().1;

    let th = 0.5 * (1.0 + epssm);
    let cc = |q: f64, p: f64| c * (1.0 + a * q + b * p * p);
    let scheme = |at_predictor: bool| {
        let (mut u, mut p, mut q) = (1.0f64, 0.5f64, 2.0f64);
        for _ in 0..steps {
            let (un, pn, qn) = (u, p, q);
            let (mut us, mut ps, mut qs) = (un, pn, qn);
            let dts = dt / ns as f64;
            for (dk, mk, tau) in [
                (dt / 3.0, 1, dt / 3.0),
                (0.5 * dt, ns / 2, dts),
                (dt, ns, dts),
            ] {
                let r = -k * qs + g * ps;
                let cs = cc(qs, ps);
                let (mut uu, mut pp) = (un, pn);
                for _ in 0..mk {
                    uu += tau * (-w * pp);
                    // At each substep's start, with q at y^n as the substeps
                    // see it: what the node did before D176.
                    let ck = if at_predictor { cs } else { cc(qn, pp) };
                    pp = (pp + tau * (w * uu - (1.0 - th) * ck * pp)) / (1.0 + th * tau * ck);
                }
                us = uu;
                ps = pp;
                qs = qn + dk * r;
            }
            u = us;
            p = ps;
            q = qs;
        }
        (u, p, q)
    };
    let (u, p, q) = scheme(true);
    let (_, p_sub, _) = scheme(false);
    let mut worst = 0.0f64;
    for (name, v) in names.iter().zip(got) {
        let want = if name.contains(".u") {
            u
        } else if name.contains(".p") {
            p
        } else {
            q
        };
        worst = worst.max((v - want).abs() / want.abs().max(1.0));
        assert!(
            (v - want).abs() <= 1e-12 * want.abs().max(1.0),
            "{name}: {v} vs {want}"
        );
    }
    eprintln!(
        "planned hold: max rel diff {worst:e}; cc at each substep would move p by {:e}",
        (p_sub - p).abs()
    );
    assert!((p_sub - p).abs() > 1e-6);
}

/// D176: `hold` names observeds a fast operator reads.
#[test]
fn planned_hold_refusals() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let base = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    for (tag, hold, ptr) in [
        ("state", json!(["Fp.p"]), "/schedule/split_explicit/hold/0"),
        (
            "unread",
            json!(["Fp.cc", "S.qq"]),
            "/schedule/split_explicit/hold/1",
        ),
    ] {
        let input = planned_hold_case(&base.join(format!("split_hold_refuse_{tag}")), hold);
        match plan(&input, &Options::default(), &AstDiffBands) {
            Ok(_) => panic!("{tag}: planned"),
            Err(e) => {
                let s = format!("{e:?}");
                assert!(s.contains("split_explicit_invalid"), "{tag}: {s}");
                assert!(s.contains(ptr), "{tag}: {s}");
            }
        }
    }
}

/// The scalar model of [`planned_lag`]: the oscillator of
/// [`planned_hold_case`] with a divergence damping on `Fu` written as WRF's
/// `smdiv` is, `u_t = −w (pe + sd (pe − pm1)) − ed rc`, where `pe = c p`,
/// `pm1 = pe` and `rc = w u` are observeds of `Fp` (`cc` held at each stage's
/// predictor; the `ed` term only when `ed` is not 0). With `lag` naming
/// `Fp.pm1` the node hands `fu` the value `pe` had at the start of the
/// previous substep, as WRF's `calc_p_rho` keeps `pm1`; with `carry` naming
/// `Fp.rc`, the value `rc` had at the end of the step's previous substep,
/// as WRF's `advance_uv` reads `mudf` (0 in the step's first substep).
fn planned_lag_case(
    dir: &std::path::Path,
    hold: serde_json::Value,
    lag: serde_json::Value,
    carry: serde_json::Value,
    ed: f64,
) -> std::path::PathBuf {
    let (w, c, k, g, a, b, sd) = (3.0, 0.7, 0.4, 0.25, 0.3, 0.6, 0.35);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let dx = |name: &str| json!({"op":"D","args":[name],"wrt":"t"});
    let var = |d: f64| json!({"type":"unknown","default":d});
    let mul = |x: serde_json::Value, y: serde_json::Value| json!({"op":"*","args":[x,y]});
    let add = |x: serde_json::Value, y: serde_json::Value| json!({"op":"+","args":[x,y]});
    let sub = |x: serde_json::Value, y: serde_json::Value| json!({"op":"-","args":[x,y]});
    let mut ut = mul(
        json!(-w),
        add(
            json!("Fp.pe"),
            mul(json!(sd), sub(json!("Fp.pe"), json!("Fp.pm1"))),
        ),
    );
    if ed != 0.0 {
        ut = sub(ut, mul(json!(ed), json!("Fp.rc")));
    }
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-lag"},
        "solver":{"time_span":{"start":0,"end":dt * steps as f64}},
        "models":{
            "Fu":{"variables":{"u":var(1.0)},"equations":[{"lhs":dx("u"),"rhs":ut}]},
            "Fp":{"variables":{"p":var(0.5),"cc":{"type":"unknown"},"pe":{"type":"unknown"},"pm1":{"type":"unknown"},"rc":{"type":"unknown"}},"equations":[
                {"lhs":dx("p"),"rhs":add(mul(json!(w), json!("Fu.u")), mul(json!(-1.0), mul(json!("cc"), json!("p"))))},
                {"lhs":"cc","rhs":mul(json!(c), add(json!(1.0), add(mul(json!(a), json!("S.q")), mul(json!(b), mul(json!("p"), json!("p"))))))},
                {"lhs":"pe","rhs":mul(json!("cc"), json!("p"))},
                {"lhs":"pm1","rhs":json!("pe")},
                {"lhs":"rc","rhs":mul(json!(w), json!("Fu.u"))}]},
            "S":{"variables":{"q":var(2.0),"qq":{"type":"unknown"}},"equations":[
                {"lhs":dx("q"),"rhs":add(mul(json!(-k), json!("qq")), mul(json!(g), json!("Fp.p")))},
                {"lhs":"qq","rhs":json!("q")}]}
        }
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let mut body = json!({"slow":"s","fast":["fu","fp"],"alg":"WRF_RK3","substeps":ns,
        "fast_alg":{"forward_backward":{"vertical":"implicit","epssm":epssm}}});
    for (key, v) in [("hold", hold), ("lag", lag), ("carry", carry)] {
        if !v.is_null() {
            body[key] = v;
        }
    }
    let rc = json!({"esm_integrator":"0.1.0","model":"model.esm",
        "operators":{"fu":{"select":{"components":"Fu"}},"fp":{"select":{"components":"Fp"}},
                     "s":{"select":{"components":"S"}}},
        "schedule":{"split_explicit":body},
        "step":{"dt":dt}});
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    input
}

/// Plans and runs [`planned_lag_case`]; the plan and the final state by
/// variable name.
fn run_planned_lag(
    tag: &str,
    hold: serde_json::Value,
    lag: serde_json::Value,
    carry: serde_json::Value,
    ed: f64,
) -> (serde_json::Value, Vec<(String, f64)>) {
    use earthsci_integrator::planned::load_plan;
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(tag);
    let input = planned_lag_case(&dir, hold, lag, carry, ed);
    let p =
        plan(&input, &Options::default(), &AstDiffBands).unwrap_or_else(|e| panic!("plan: {e}"));
    p.write(&dir).unwrap();
    let pj: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("load: {e}"));
    let names = lp.problem.variables.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    earthsci_integrator::conformance::check_resume(&spec, &out).unwrap();
    let got = out.outputs.last().unwrap().1.clone();
    (pj, names.into_iter().zip(got).collect())
}

/// How the scalar scheme of [`planned_lag`] takes `pm1`.
#[derive(Clone, Copy, PartialEq)]
enum Pm1 {
    /// D177: `pe` at the previous substep's start, with `cc` held at the
    /// stage's predictor; at the stage's first substep, its own start.
    Lagged,
    /// As without `lag`: `pe` at the substep's own start (no damping).
    Current,
    /// `pe` at the previous substep's start with `cc` taken there too.
    LaggedFreshCc,
}

/// How the scalar scheme of [`planned_lag`] takes `rc`.
#[derive(Clone, Copy, PartialEq)]
enum Rc {
    /// D177's `carry`: `w u` at the end of the step's previous substep,
    /// across stages; 0 at the step's first substep.
    Carried,
    /// `w u` at the end of the previous substep of the stage only, 0 at each
    /// stage's first substep.
    PerStage,
    /// As without `carry`: `w u` at the substep's own start.
    Current,
}

fn lag_scheme(m: Pm1, rcm: Rc, ed: f64) -> (f64, f64, f64) {
    let (w, c, k, g, a, b, sd) = (3.0, 0.7, 0.4, 0.25, 0.3, 0.6, 0.35);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let th = 0.5 * (1.0 + epssm);
    let cc = |q: f64, p: f64| c * (1.0 + a * q + b * p * p);
    let (mut u, mut p, mut q) = (1.0f64, 0.5f64, 2.0f64);
    for _ in 0..steps {
        let (un, pn, qn) = (u, p, q);
        let (mut us, mut ps, mut qs) = (un, pn, qn);
        let dts = dt / ns as f64;
        // The end of the step's last substep, across stages.
        let mut rc_end: Option<f64> = None;
        for (dk, mk, tau) in [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ] {
            let r = -k * qs + g * ps;
            let cs = cc(qs, ps);
            let (mut uu, mut pp) = (un, pn);
            let mut last: Option<f64> = None;
            let mut stage_end: Option<f64> = None;
            for _ in 0..mk {
                let now = match m {
                    Pm1::LaggedFreshCc => cc(qn, pp) * pp,
                    _ => cs * pp,
                };
                let pm1 = match m {
                    Pm1::Current => cs * pp,
                    _ => last.unwrap_or(now),
                };
                last = Some(now);
                let rc = match rcm {
                    Rc::Carried => rc_end.unwrap_or(0.0),
                    Rc::PerStage => stage_end.unwrap_or(0.0),
                    Rc::Current => w * uu,
                };
                let pe = cs * pp;
                uu += tau * (-w * (pe + sd * (pe - pm1)) - ed * rc);
                pp = (pp + tau * (w * uu - (1.0 - th) * cs * pp)) / (1.0 + th * tau * cs);
                rc_end = Some(w * uu);
                stage_end = Some(w * uu);
            }
            us = uu;
            ps = pp;
            qs = qn + dk * r;
        }
        u = us;
        p = ps;
        q = qs;
    }
    (u, p, q)
}

fn pick(v: (f64, f64, f64), name: &str) -> f64 {
    if name.contains(".u") {
        v.0
    } else if name.contains(".p") {
        v.1
    } else {
        v.2
    }
}

/// The largest relative difference of `got` from the scalar state `want`.
fn worst_of(got: &[(String, f64)], want: (f64, f64, f64)) -> f64 {
    got.iter()
        .map(|(name, v)| {
            let w = pick(want, name);
            (v - w).abs() / w.abs().max(1.0)
        })
        .fold(0.0, f64::max)
}

/// D177, planned end to end: `lag: ["Fp.pm1"]` hands `fu` the damping
/// pressure of the previous substep, computed with `cc` at the stage's
/// predictor, and its own substep's at a stage's first substep (WRF's
/// `calc_p_rho` with `step == 0`). The run matches the scheme written out
/// on the scalars; without `lag` it is the undamped scheme.
#[test]
fn planned_lag() {
    let (pj, got) = run_planned_lag(
        "split_planned_lag",
        json!(["Fp.cc"]),
        json!(["Fp.pm1"]),
        serde_json::Value::Null,
        0.0,
    );
    assert_eq!(
        pj["operators"]["fu"]["held"],
        json!(["Fp.cc", "Fp.pm1"]),
        "{}",
        pj["operators"]
    );
    assert_eq!(
        pj["operators"]["fu"]["lagged"],
        json!(["Fp.pm1"]),
        "{}",
        pj["operators"]
    );
    assert_eq!(
        pj["operators"]["fp"]["held"],
        json!(["Fp.cc"]),
        "{}",
        pj["operators"]
    );
    assert!(pj["operators"]["fp"]
        .get("lagged")
        .is_none_or(|h| h.is_null()));
    assert_eq!(
        pj["schedule"]["split_explicit"]["lag"],
        json!(["Fp.pm1"]),
        "{}",
        pj["schedule"]
    );
    let want = lag_scheme(Pm1::Lagged, Rc::Current, 0.0);
    let worst = worst_of(&got, want);
    assert!(worst <= 1e-12, "{worst:e}");
    // Both alternatives are different schemes, far from round-off.
    let undamped = lag_scheme(Pm1::Current, Rc::Current, 0.0);
    let fresh = lag_scheme(Pm1::LaggedFreshCc, Rc::Current, 0.0);
    let d_undamped = (undamped.0 - want.0).abs();
    let d_fresh = (fresh.0 - want.0).abs();
    eprintln!("planned lag: max rel diff {worst:e}; undamped moves u by {d_undamped:e}, pm1 with cc at the lagged state by {d_fresh:e}");
    assert!(d_undamped > 1e-4, "{d_undamped:e}");
    assert!(d_fresh > 1e-8, "{d_fresh:e}");

    // Without `lag`, pm1 is read at the substep's state: no damping.
    let (_, plain) = run_planned_lag(
        "split_planned_nolag",
        json!(["Fp.cc"]),
        serde_json::Value::Null,
        serde_json::Value::Null,
        0.0,
    );
    let w = worst_of(&plain, undamped);
    assert!(w <= 1e-12, "{w:e}");
}

/// D177, planned end to end: `carry: ["Fp.rc"]` hands `fu` the value `rc`
/// had at the end of the step's previous substep, across the step's stages,
/// and 0 at the step's first substep, as WRF's `advance_uv` reads `mudf`;
/// together with `lag`. The run matches the scheme written out on the
/// scalars; carrying within a stage only, or reading `rc` at the substep's
/// state, are different schemes.
#[test]
fn planned_carry() {
    let ed = 0.8;
    let (pj, got) = run_planned_lag(
        "split_planned_carry",
        json!(["Fp.cc"]),
        json!(["Fp.pm1"]),
        json!(["Fp.rc"]),
        ed,
    );
    assert_eq!(
        pj["operators"]["fu"]["held"],
        json!(["Fp.cc", "Fp.pm1", "Fp.rc"]),
        "{}",
        pj["operators"]
    );
    assert_eq!(
        pj["operators"]["fu"]["lagged"],
        json!(["Fp.pm1"]),
        "{}",
        pj["operators"]
    );
    assert_eq!(
        pj["operators"]["fu"]["carried"],
        json!(["Fp.rc"]),
        "{}",
        pj["operators"]
    );
    assert_eq!(
        pj["schedule"]["split_explicit"]["carry"],
        json!(["Fp.rc"]),
        "{}",
        pj["schedule"]
    );
    let want = lag_scheme(Pm1::Lagged, Rc::Carried, ed);
    let worst = worst_of(&got, want);
    let per_stage = lag_scheme(Pm1::Lagged, Rc::PerStage, ed);
    let current = lag_scheme(Pm1::Lagged, Rc::Current, ed);
    let (d_stage, d_cur) = ((per_stage.0 - want.0).abs(), (current.0 - want.0).abs());
    eprintln!("planned carry: max rel diff {worst:e}; carried within a stage only moves u by {d_stage:e}, rc at the substep's state by {d_cur:e}");
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(d_stage > 1e-6, "{d_stage:e}");
    assert!(d_cur > 1e-6, "{d_cur:e}");
}

#[test]
fn planned_lag_policies_belong_to_each_split_node() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};

    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_lag_policies");
    let input = planned_lag_case(
        &dir,
        json!(["Fp.cc", "Fp.pm1"]),
        serde_json::Value::Null,
        serde_json::Value::Null,
        0.0,
    );
    let model_path = dir.join("model.esm");
    let mut model: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    for (name, rhs) in [("SecondSlow", json!(1.0)), ("SecondFast", json!("Fp.pm1"))] {
        model["models"][name] = json!({
            "variables": {"x": {"type": "unknown", "default": 0.0}},
            "equations": [{"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": rhs}]
        });
    }
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();

    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    config["operators"]["second_slow"] = json!({"select": {"components": "SecondSlow"}});
    config["operators"]["second_fast"] = json!({"select": {"components": "SecondFast"}});
    let first = config["schedule"].take();
    config["schedule"] = json!({
        "sequence": [
            first,
            {"split_explicit": {
                "slow": "second_slow",
                "fast": "second_fast",
                "alg": "WRF_RK3",
                "substeps": 4,
                "carry": ["Fp.pm1"]
            }}
        ]
    });
    std::fs::write(&input, serde_json::to_vec(&config).unwrap()).unwrap();
    let planned = plan(&input, &Options::default(), &AstDiffBands).unwrap();
    assert_eq!(planned.held["fu"], ["Fp.cc", "Fp.pm1"]);
    assert!(!planned.carried.contains_key("fu"));
    assert_eq!(planned.carried["second_fast"], ["Fp.pm1"]);
}

/// D177: `lag` and `carry` name observeds a fast operator reads, and each
/// observed is held, lagged or carried, not two of these.
#[test]
fn planned_lag_refusals() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let base = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let null = serde_json::Value::Null;
    for (tag, hold, lag, carry, ptr) in [
        (
            "state",
            json!(["Fp.cc"]),
            json!(["Fp.p"]),
            null.clone(),
            "/schedule/split_explicit/lag/0",
        ),
        (
            "both",
            json!(["Fp.cc", "Fp.pm1"]),
            json!(["Fp.pm1"]),
            null.clone(),
            "/schedule/split_explicit/lag/0",
        ),
        (
            "unread",
            json!(["Fp.cc"]),
            json!(["Fp.pm1", "S.qq"]),
            null.clone(),
            "/schedule/split_explicit/lag/1",
        ),
        (
            "carry_state",
            json!(["Fp.cc"]),
            null.clone(),
            json!(["Fu.u"]),
            "/schedule/split_explicit/carry/0",
        ),
        (
            "carry_lag",
            json!(["Fp.cc"]),
            json!(["Fp.pm1"]),
            json!(["Fp.pm1"]),
            "/schedule/split_explicit/carry/0",
        ),
        (
            "carry_unread",
            json!(["Fp.cc"]),
            null.clone(),
            json!(["S.qq"]),
            "/schedule/split_explicit/carry/0",
        ),
    ] {
        let input = planned_lag_case(
            &base.join(format!("split_lag_refuse_{tag}")),
            hold,
            lag,
            carry,
            0.0,
        );
        match plan(&input, &Options::default(), &AstDiffBands) {
            Ok(_) => panic!("{tag}: planned"),
            Err(e) => {
                let s = format!("{e:?}");
                assert!(s.contains("split_explicit_invalid"), "{tag}: {s}");
                assert!(s.contains(ptr), "{tag}: {s}");
            }
        }
    }
}

/// D178's model: [`planned_lag_case`] without damping, plus a tracer `T.c`
/// transported by a flux that is nonlinear in the fast velocity,
/// `c_t = −k2 |Fu.uf| c`, with `Fu.uf = u` an observed. `T` is the node's
/// scalar operator `sc`; `average` names `Fu.uf` (or what the caller gives).
fn planned_scalar_case(dir: &std::path::Path, average: serde_json::Value) -> std::path::PathBuf {
    planned_scalar_case_with(dir, average, json!("u"))
}

/// [`planned_scalar_case`] with `Fu.uf = uf`.
fn planned_scalar_case_with(
    dir: &std::path::Path,
    average: serde_json::Value,
    uf: serde_json::Value,
) -> std::path::PathBuf {
    let input = planned_lag_case(
        dir,
        json!(["Fp.cc"]),
        serde_json::Value::Null,
        serde_json::Value::Null,
        0.0,
    );
    let model_path = dir.join("model.esm");
    let mut model: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    model["models"]["Fu"]["variables"]["uf"] = json!({"type": "unknown"});
    model["models"]["Fu"]["equations"]
        .as_array_mut()
        .unwrap()
        .push(json!({"lhs": "uf", "rhs": uf}));
    model["models"]["T"] = json!({
        "variables": {"c": {"type": "unknown", "default": 1.5}},
        "equations": [{"lhs": {"op": "D", "args": ["c"], "wrt": "t"},
            "rhs": {"op": "*", "args": [-0.9, {"op": "*", "args": [
                {"op": "abs", "args": ["Fu.uf"]}, "c"]}]}}]
    });
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    config["operators"]["sc"] = json!({"select": {"components": "T"}});
    config["schedule"]["split_explicit"]["scalar"] = json!("sc");
    if !average.is_null() {
        config["schedule"]["split_explicit"]["average"] = average;
    }
    std::fs::write(&input, serde_json::to_vec(&config).unwrap()).unwrap();
    input
}

/// How the scalar scheme of [`planned_scalar`] takes the transporting `u`.
#[derive(Clone, Copy, PartialEq)]
enum Flux {
    /// D178: the mean over the stage's substeps of `u` at each substep's end,
    /// then `|·|` (WRF's `ru_m`, `ww_m` handed to `advect_scalar`).
    SubstepMean,
    /// `u` at the stage's predictor (as an ordinary slow operator would).
    Predictor,
    /// The mean of `|u|` over the substep ends (the per-substep flux summed).
    MeanAbs,
    /// [`Flux::SubstepMean`] with the flux sampled at the substep's end
    /// state as it stands, its `c` still the step's start `c^n`.
    StepStart,
}

/// The scheme of [`planned_scalar`] on the scalars: the undamped
/// oscillator of [`lag_scheme`] with `c` advanced once per stage from the
/// step's start, `c = c^n + dk (−k2 |ū| c*)`, at the stage predictor `c*`,
/// with the flux `uf = u (1 + kc c)`.
fn scalar_scheme(f: Flux, kc: f64) -> [f64; 4] {
    let (w, c, k, g, a, b) = (3.0, 0.7, 0.4, 0.25, 0.3, 0.6);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let k2 = 0.9;
    let th = 0.5 * (1.0 + epssm);
    let cc = |q: f64, p: f64| c * (1.0 + a * q + b * p * p);
    let (mut u, mut p, mut q, mut tr) = (1.0f64, 0.5f64, 2.0f64, 1.5f64);
    for _ in 0..steps {
        let (un, pn, qn, tn) = (u, p, q, tr);
        let (mut us, mut ps, mut qs, mut ts) = (un, pn, qn, tn);
        let dts = dt / ns as f64;
        for (dk, mk, tau) in [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ] {
            let r = -k * qs + g * ps;
            let cs = cc(qs, ps);
            let (mut uu, mut pp) = (un, pn);
            let (mut sum, mut sum_abs, mut sum_n) = (0.0, 0.0, 0.0);
            for _ in 0..mk {
                let pe = cs * pp;
                uu += tau * (-w * pe);
                pp = (pp + tau * (w * uu - (1.0 - th) * cs * pp)) / (1.0 + th * tau * cs);
                sum += uu * (1.0 + kc * ts);
                sum_abs += (uu * (1.0 + kc * ts)).abs();
                sum_n += uu * (1.0 + kc * tn);
            }
            let flux = match f {
                Flux::SubstepMean => (sum / mk as f64).abs(),
                Flux::Predictor => (us * (1.0 + kc * ts)).abs(),
                Flux::MeanAbs => sum_abs / mk as f64,
                Flux::StepStart => (sum_n / mk as f64).abs(),
            };
            let rt = -k2 * flux * ts;
            us = uu;
            ps = pp;
            qs = qn + dk * r;
            ts = tn + dk * rt;
        }
        u = us;
        p = ps;
        q = qs;
        tr = ts;
    }
    [u, p, q, tr]
}

fn run_planned(input: &std::path::Path) -> (serde_json::Value, Vec<(String, f64)>) {
    use earthsci_integrator::planned::load_plan;
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir = input.parent().unwrap();
    let p = plan(input, &Options::default(), &AstDiffBands).unwrap_or_else(|e| panic!("plan: {e}"));
    p.write(dir).unwrap();
    let pj: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("load: {e}"));
    let names = lp.problem.variables.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    earthsci_integrator::conformance::check_resume(&spec, &out).unwrap();
    let got = out.outputs.last().unwrap().1.clone();
    (pj, names.into_iter().zip(got).collect())
}

fn worst_of4(got: &[(String, f64)], want: [f64; 4]) -> f64 {
    got.iter()
        .map(|(name, v)| {
            let w = match name.as_str() {
                "Fu.u" => want[0],
                "Fp.p" => want[1],
                "S.q" => want[2],
                "T.c" => want[3],
                other => panic!("unexpected state {other}"),
            };
            (v - w).abs() / w.abs().max(1.0)
        })
        .fold(0.0, f64::max)
}

/// D178, planned end to end: a `scalar` operator is evaluated once per
/// stage after the substeps, at the stage predictor, reading each `average`d
/// observed at its mean over the stage's substep ends (WRF's
/// `rk_scalar_tend` on `ru_m`, `rv_m`, `ww_m`). The run matches the scheme
/// written out on the scalars; taking `u` at the predictor, or averaging
/// the nonlinear flux per substep, are different schemes.
#[test]
fn planned_scalar_average() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_scalar");
    let input = planned_scalar_case(&dir, json!(["Fu.uf"]));
    let (pj, got) = run_planned(&input);
    assert_eq!(
        pj["operators"]["sc"]["held"],
        json!(["Fu.uf"]),
        "{}",
        pj["operators"]
    );
    assert_eq!(
        pj["operators"]["sc"]["averaged"],
        json!(["Fu.uf"]),
        "{}",
        pj["operators"]
    );
    assert!(pj["operators"]["fu"]
        .get("averaged")
        .is_none_or(|h| h.is_null()));
    assert_eq!(
        pj["schedule"]["split_explicit"]["average"],
        json!(["Fu.uf"]),
        "{}",
        pj["schedule"]
    );
    let want = scalar_scheme(Flux::SubstepMean, 0.0);
    let worst = worst_of4(&got, want);
    let pred = scalar_scheme(Flux::Predictor, 0.0);
    let mabs = scalar_scheme(Flux::MeanAbs, 0.0);
    let (d_pred, d_abs) = ((pred[3] - want[3]).abs(), (mabs[3] - want[3]).abs());
    eprintln!("planned scalar: max rel diff {worst:e}; u at the predictor moves c by {d_pred:e}, the per-substep |u| by {d_abs:e}");
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(d_pred > 1e-4, "{d_pred:e}");
    assert!(d_abs > 1e-8, "{d_abs:e}");
    // The fast and slow states are untouched by the scalar operator.
    let undamped = lag_scheme(Pm1::Current, Rc::Current, 0.0);
    assert!((want[0] - undamped.0).abs() <= 1e-15);
}

/// D178: an averaged observed that reads a state no fast operator writes
/// (here the tracer itself, `Fu.uf = u (1 + kc c)`) is sampled with that
/// state at the stage's predictor, not at the step's start, where the
/// substeps leave it: WRF's moist scalars stand at the predictor through
/// the acoustic loop.
#[test]
fn planned_scalar_average_reads_the_predictor() {
    let kc = 0.4;
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_scalar_predictor");
    let uf = json!({"op": "*", "args": ["u",
        {"op": "+", "args": [1.0, {"op": "*", "args": [kc, "T.c"]}]}]});
    let input = planned_scalar_case_with(&dir, json!(["Fu.uf"]), uf);
    let (pj, got) = run_planned(&input);
    assert_eq!(
        pj["operators"]["sc"]["averaged"],
        json!(["Fu.uf"]),
        "{}",
        pj["operators"]
    );
    let want = scalar_scheme(Flux::SubstepMean, kc);
    let worst = worst_of4(&got, want);
    let stale = scalar_scheme(Flux::StepStart, kc);
    let d_stale = (stale[3] - want[3]).abs();
    eprintln!("planned scalar at the predictor: max rel diff {worst:e}; c at the step's start moves c by {d_stale:e}");
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(d_stale > 1e-6, "{d_stale:e}");
}

/// D178: `average` names an observed a scalar operator reads, not a state,
/// nor one already held, nor one whose definition reads a held one; a
/// scalar operator is not also slow or fast, and writes no fast state.
#[test]
fn planned_scalar_refusals() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let base = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let null = serde_json::Value::Null;
    // `Fu.uf = u Fp.pe`, `Fp.pe = Fp.cc p`: it reads the held `Fp.cc`.
    let via_hold = json!({"op": "*", "args": ["u", "Fp.pe"]});
    for (tag, average, uf, edit, ptr, msg) in [
        (
            "state",
            json!(["Fu.u"]),
            json!("u"),
            "",
            "/schedule/split_explicit/average/0",
            "not an observed",
        ),
        (
            "held",
            json!(["Fp.cc"]),
            json!("u"),
            "",
            "/schedule/split_explicit/average/0",
            "which hold also names",
        ),
        (
            "reads_hold",
            json!(["Fu.uf"]),
            via_hold,
            "",
            "/schedule/split_explicit/average/0",
            "whose definition reads Fp.cc, which hold names",
        ),
        (
            "unread",
            json!(["Fu.uf", "S.qq"]),
            json!("u"),
            "",
            "/schedule/split_explicit/average/1",
            "no scalar operator",
        ),
        (
            "slow",
            null.clone(),
            json!("u"),
            "slow",
            "/schedule/split_explicit/scalar",
            "s is both scalar and slow",
        ),
        (
            "fast",
            null.clone(),
            json!("u"),
            "fast",
            "/schedule/split_explicit/scalar",
            "fu is both scalar and fast",
        ),
        (
            "writes_fast",
            null.clone(),
            json!("u"),
            "writes_fast",
            "/schedule/split_explicit/scalar",
            "scalar operator sc writes Fu.u, which fast operator fu writes",
        ),
    ] {
        let dir = base.join(format!("split_scalar_refuse_{tag}"));
        let input = planned_scalar_case_with(&dir, average, uf);
        match edit {
            "" => {}
            "slow" | "fast" => {
                let mut config: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
                config["schedule"]["split_explicit"]["scalar"] =
                    json!(if edit == "slow" { "s" } else { "fu" });
                std::fs::write(&input, serde_json::to_vec(&config).unwrap()).unwrap();
            }
            _ => {
                // A coupling term of `T` on `Fu.u`: its owner is `T`, so the
                // scalar operator `sc` writes `Fu.u`.
                let model_path = dir.join("model.esm");
                let mut model: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
                model["coupling"] = json!([{"type": "couple", "systems": ["T", "Fu"],
                    "connector": {"equations": [{"from": "T.c", "to": "Fu.u",
                        "transform": "additive",
                        "expression": {"op": "*", "args": [-0.01, "T.c"]}}]}}]);
                std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
            }
        }
        match plan(&input, &Options::default(), &AstDiffBands) {
            Ok(_) => panic!("{tag}: planned"),
            Err(e) => {
                let s = format!("{e:?}");
                assert!(s.contains("split_explicit_invalid"), "{tag}: {s}");
                assert!(s.contains(ptr), "{tag}: {s}");
                assert!(s.contains(msg), "{tag}: {s}");
            }
        }
    }
}

/// D181's model: [`planned_scalar_case`] with a fast-decaying tracer and a
/// last-stage operator `TL` that limits the tracer's tendency so the last
/// stage's update `c^n + Δ R` keeps at least `α c^n`:
/// `R = max(−k2 |ū| c*, −α c^n / Δ)`, with `c^n` the observed `T.cn = c` at
/// the step's start state (`step_start`) and `Δ` the parameter `TL.dt`
/// bound to the stage's `Δ_k` (`bind_dt: "node"`, the full step on the
/// last stage). This is the shape of WRF's positive-definite limiter
/// (`advect_scalar_pd`): fluxes scaled so the last stage's update from the
/// step's start stays non-negative.
fn planned_pd_case(dir: &std::path::Path, k2: f64) -> std::path::PathBuf {
    let input = planned_scalar_case(dir, json!(["Fu.uf"]));
    let model_path = dir.join("model.esm");
    let mut model: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    let decay = json!({"op": "*", "args": [-k2, {"op": "*", "args": [
        {"op": "abs", "args": ["Fu.uf"]}, "cl"]}]});
    model["models"]["T"] = json!({
        "variables": {
            "c": {"type": "unknown", "default": 1.5},
            "cn": {"type": "unknown"}
        },
        "equations": [
            {"lhs": {"op": "D", "args": ["c"], "wrt": "t"},
             "rhs": {"op": "*", "args": [-k2, {"op": "*", "args": [
                 {"op": "abs", "args": ["Fu.uf"]}, "c"]}]}},
            {"lhs": "cn", "rhs": "c"}
        ]
    });
    // TL's own `c` is T's (operator_compose), so its term is authored by
    // TL and the run config can select it apart from T's. TL writes the
    // limiter's correction to T's decay, max(0, floor - decay), so the
    // plain model is the limited tracer and the last stage, which
    // evaluates both operators, is max(decay, floor).
    model["models"]["TL"] = json!({
        "variables": {
            "cl": {"type": "unknown", "default": 1.5},
            "dt": {"type": "parameter", "default": 1.0},
            "alpha": {"type": "parameter", "default": 0.5}
        },
        "equations": [
            {"lhs": {"op": "D", "args": ["cl"], "wrt": "t"},
             "rhs": {"op": "max", "args": [0.0, {"op": "-", "args": [
                 {"op": "/", "args": [{"op": "*", "args": [{"op": "-", "args": ["alpha"]}, "T.cn"]}, "dt"]},
                 decay]}]}}
        ]
    });
    model["coupling"] = json!([{"type": "operator_compose", "systems": ["T", "TL"],
        "translate": {"T.c": "TL.cl"}}]);
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    config["operators"]["scl"] =
        json!({"select": {"components": "TL"}, "bind_dt": {"TL.dt": "node"}});
    config["schedule"]["split_explicit"]["scalar_last"] = json!(["sc", "scl"]);
    config["schedule"]["split_explicit"]["step_start"] = json!(["T.cn"]);
    std::fs::write(&input, serde_json::to_vec(&config).unwrap()).unwrap();
    input
}

/// What the last stage of [`pd_scheme`] reads for `c^n`.
#[derive(Clone, Copy, PartialEq)]
enum Start {
    /// D181: the step's start state.
    StepStart,
    /// The stage's predictor (what a scalar operator reads without
    /// `step_start`).
    Predictor,
}

/// [`scalar_scheme`]'s scheme with the tracer's last stage limited as in
/// [`planned_pd_case`]; also returns how many steps the limiter bound.
fn pd_scheme(k2: f64, start: Start, last_dt: f64) -> ([f64; 4], usize) {
    let (w, c, k, g, a, b) = (3.0, 0.7, 0.4, 0.25, 0.3, 0.6);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let alpha = 0.5;
    let th = 0.5 * (1.0 + epssm);
    let cc = |q: f64, p: f64| c * (1.0 + a * q + b * p * p);
    let (mut u, mut p, mut q, mut tr) = (1.0f64, 0.5f64, 2.0f64, 1.5f64);
    let mut fired = 0;
    for _ in 0..steps {
        let (un, pn, qn, tn) = (u, p, q, tr);
        let (mut us, mut ps, mut qs, mut ts) = (un, pn, qn, tn);
        let dts = dt / ns as f64;
        for (stage, (dk, mk, tau)) in [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ]
        .into_iter()
        .enumerate()
        {
            let r = -k * qs + g * ps;
            let cs = cc(qs, ps);
            let (mut uu, mut pp) = (un, pn);
            let mut sum = 0.0;
            for _ in 0..mk {
                let pe = cs * pp;
                uu += tau * (-w * pe);
                pp = (pp + tau * (w * uu - (1.0 - th) * cs * pp)) / (1.0 + th * tau * cs);
                sum += uu;
            }
            let flux = (sum / mk as f64).abs();
            let mut rt = -k2 * flux * ts;
            if stage == 2 {
                let c0 = match start {
                    Start::StepStart => tn,
                    Start::Predictor => ts,
                };
                let floor = -alpha * c0 / (dk * last_dt);
                if floor > rt {
                    fired += 1;
                    rt = floor;
                }
            }
            us = uu;
            ps = pp;
            qs = qn + dk * r;
            ts = tn + dk * rt;
        }
        u = us;
        p = ps;
        q = qs;
        tr = ts;
    }
    ([u, p, q, tr], fired)
}

/// D181, planned end to end: on the step's last stage the `scalar_last`
/// operator replaces the scalar one, reads `T.cn` at the step's start state
/// (`step_start`) and `TL.dt` bound to the stage's Δ_k, the full step. The
/// run matches the scheme written out on the scalars, with the limiter
/// binding on some steps; reading `c` at the predictor, or a dt of the
/// substep, are different schemes.
#[test]
fn planned_scalar_last_step_start() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_pd");
    let k2 = 12.0;
    let input = planned_pd_case(&dir, k2);
    let (pj, got) = run_planned(&input);
    assert_eq!(
        pj["operators"]["scl"]["step_start"],
        json!(["T.cn"]),
        "{}",
        pj["operators"]
    );
    assert_eq!(
        pj["operators"]["scl"]["averaged"],
        json!(["Fu.uf"]),
        "{}",
        pj["operators"]
    );
    assert_eq!(
        pj["operators"]["scl"]["held"],
        json!(["Fu.uf", "T.cn"]),
        "{}",
        pj["operators"]
    );
    assert!(pj["operators"]["sc"]
        .get("step_start")
        .is_none_or(|h| h.is_null()));
    assert_eq!(
        pj["schedule"]["split_explicit"]["scalar_last"],
        json!(["sc", "scl"]),
        "{}",
        pj["schedule"]
    );
    assert_eq!(
        pj["schedule"]["split_explicit"]["step_start"],
        json!(["T.cn"]),
        "{}",
        pj["schedule"]
    );
    let (want, fired) = pd_scheme(k2, Start::StepStart, 1.0);
    let worst = worst_of4(&got, want);
    let (pred, _) = pd_scheme(k2, Start::Predictor, 1.0);
    let (sub, _) = pd_scheme(k2, Start::StepStart, 0.25);
    let (d_pred, d_sub) = ((pred[3] - want[3]).abs(), (sub[3] - want[3]).abs());

    eprintln!("planned scalar_last: max rel diff {worst:e}; limiter bound on {fired} of 6 steps; c at the predictor moves c by {d_pred:e}, the substep's dt by {d_sub:e}");
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(fired >= 2, "{fired}");
    assert!(d_pred > 1e-6, "{d_pred:e}");
    assert!(d_sub > 1e-6, "{d_sub:e}");
    // Without the limiter the tracer ends elsewhere.
    let unlimited = pd_scheme_unlimited(k2);
    assert!((unlimited - want[3]).abs() > 1e-3, "{unlimited:e}");
}

/// [`pd_scheme`]'s tracer at the end without the last stage's limiter.
fn pd_scheme_unlimited(k2: f64) -> f64 {
    let (w, c, k, g, a, b) = (3.0, 0.7, 0.4, 0.25, 0.3, 0.6);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let th = 0.5 * (1.0 + epssm);
    let cc = |q: f64, p: f64| c * (1.0 + a * q + b * p * p);
    let (mut u, mut p, mut q, mut tr) = (1.0f64, 0.5f64, 2.0f64, 1.5f64);
    for _ in 0..steps {
        let (un, pn, qn, tn) = (u, p, q, tr);
        let (mut us, mut ps, mut qs, mut ts) = (un, pn, qn, tn);
        let dts = dt / ns as f64;
        for (dk, mk, tau) in [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ] {
            let r = -k * qs + g * ps;
            let cs = cc(qs, ps);
            let (mut uu, mut pp) = (un, pn);
            let mut sum = 0.0;
            for _ in 0..mk {
                let pe = cs * pp;
                uu += tau * (-w * pe);
                pp = (pp + tau * (w * uu - (1.0 - th) * cs * pp)) / (1.0 + th * tau * cs);
                sum += uu;
            }
            let rt = -k2 * (sum / mk as f64).abs() * ts;
            us = uu;
            ps = pp;
            qs = qn + dk * r;
            ts = tn + dk * rt;
        }
        u = us;
        p = ps;
        q = qs;
        tr = ts;
    }
    tr
}

#[test]
fn scalar_stage_bindings_are_per_operator() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_scalar_bindings");
    let input = planned_pd_case(&dir, 12.0);
    let model_path = dir.join("model.esm");
    let mut model: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    model["models"]["T"]["variables"]["dt"] = json!({"type": "parameter", "default": 5.0});
    model["models"]["T"]["variables"]["scale"] = json!({"type": "parameter", "default": 5.0});
    model["models"]["T"]["equations"][0]["rhs"] = json!("dt");
    model["models"]["TL"]["equations"][0]["rhs"] = json!({
        "op": "*", "args": ["T.dt", {"op": "*", "args": ["T.scale", "cl"]}]
    });
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();

    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    config["time"] = json!({"start": 0.0, "end": 1.0});
    config["step"]["dt"] = json!(1.0);
    config["operators"]["sc"]["bind_dt"] = json!({"T.dt": "leaf"});
    config["operators"]["scl"]["bind_dt"] = json!({"T.dt": "macro"});
    let mut split = config["schedule"].take();
    let body = split["split_explicit"].as_object_mut().unwrap();
    body.insert(
        "bind_dt".into(),
        json!({"T.dt": "macro", "T.scale": "macro"}),
    );
    body.insert("scalar_last".into(), json!("scl"));
    body.remove("average");
    body.remove("step_start");
    config["schedule"] = json!({"subcycle": split, "n": 2});
    std::fs::write(&input, serde_json::to_vec(&config).unwrap()).unwrap();

    let (plan, got) = run_planned(&input);
    assert_eq!(
        plan["schedule"]["subcycle"]["split_explicit"]["scalar_bind_dt"],
        json!({"sc": {"T.dt": "leaf"}, "scl": {"T.dt": "macro"}})
    );
    // Each split spans 0.5 s inside a 1 s macro step. The second stage uses
    // its 0.25 s for the normal scalar, the last uses the 1 s macro binding.
    let substep = |q| q + 0.5 * (q + 0.25 * 0.25);
    let expected = substep(substep(1.5));
    let state = got.iter().find(|(name, _)| name == "T.c").unwrap().1;
    assert!((state - expected).abs() < 1e-12, "{state} vs {expected}");
}

#[test]
fn scalar_held_observeds_use_their_own_sample_times_and_bindings() {
    let base = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    for (tag, mixed) in [("start_only", false), ("mixed", true)] {
        let dir = base.join(format!("split_scalar_samples_{tag}"));
        let input = planned_pd_case(&dir, 12.0);
        let model_path = dir.join("model.esm");
        let mut model: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
        model["index_sets"]["one"] = json!({"kind": "interval", "size": 1});
        model["models"]["T"]["variables"]["table"] =
            json!({"type": "parameter", "shape": ["one"], "default": [1.0]});
        model["models"]["T"]["variables"]["av"] = json!({"type": "unknown"});
        // The step-start input is well-defined exactly at the time it is
        // sampled. An acoustic substep would index outside the table.
        model["models"]["T"]["equations"][1]["rhs"] = json!({
            "op": "*", "args": ["TL.dt", {"op": "index", "args": ["table",
                {"op": "ifelse", "args": [{"op": "<=", "args": ["t", 0.0]}, 1, 2]}
            ]}]
        });
        model["models"]["T"]["equations"]
            .as_array_mut()
            .unwrap()
            .push(json!({"lhs": "av", "rhs": "TL.dt"}));
        model["models"]["TL"]["equations"][0]["rhs"] = if mixed {
            json!({"op": "+", "args": ["T.cn", "T.av"]})
        } else {
            json!("T.cn")
        };
        std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();

        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
        config["time"] = json!({"start": 0.0, "end": 0.5});
        config["step"]["dt"] = json!(0.5);
        config["operators"]["scl"]["bind_dt"] = json!({"TL.dt": "macro"});
        config["schedule"]["split_explicit"]["scalar_last"] = json!("scl");
        config["schedule"]["split_explicit"]["average"] =
            if mixed { json!(["T.av"]) } else { json!([]) };
        std::fs::write(&input, serde_json::to_vec(&config).unwrap()).unwrap();

        let (plan, got) = run_planned(&input);
        assert_eq!(
            plan["derived"]["derived/scl.step_start.esm"].is_object(),
            mixed
        );
        let expected = 1.5 + if mixed { 0.5 } else { 0.25 };
        let state = got.iter().find(|(name, _)| name == "T.c").unwrap().1;
        assert!(
            (state - expected).abs() < 1e-12,
            "{tag}: {state} vs {expected}"
        );
    }
}

/// D181: `step_start` names an observed a scalar operator reads, not a
/// state, nor one `average` names; `scalar_last` operators write the
/// scalar operators' states.
#[test]
fn planned_scalar_last_refusals() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let base = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    for (tag, ptr) in [
        ("state", "/schedule/split_explicit/step_start/0"),
        ("averaged", "/schedule/split_explicit/step_start/0"),
        ("unread", "/schedule/split_explicit/step_start/1"),
        ("writes", "/schedule/split_explicit/scalar_last"),
    ] {
        let dir = base.join(format!("split_pd_refuse_{tag}"));
        let input = planned_pd_case(&dir, 12.0);
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
        let node = &mut config["schedule"]["split_explicit"];
        match tag {
            "state" => node["step_start"] = json!(["T.c"]),
            "averaged" => node["step_start"] = json!(["Fu.uf"]),
            "unread" => node["step_start"] = json!(["T.cn", "Fp.cc"]),
            _ => {
                // The last-stage operator also writes a state of its own.
                let model_path = dir.join("model.esm");
                let mut model: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
                model["models"]["TL"]["variables"]["e"] =
                    json!({"type": "unknown", "default": 1.0});
                model["models"]["TL"]["equations"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"lhs": {"op": "D", "args": ["e"], "wrt": "t"},
                        "rhs": {"op": "*", "args": [-0.1, "e"]}}));
                std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
            }
        }
        std::fs::write(&input, serde_json::to_vec(&config).unwrap()).unwrap();
        match plan(&input, &Options::default(), &AstDiffBands) {
            Ok(_) => panic!("{tag}: planned"),
            Err(e) => {
                let s = format!("{e:?}");
                assert!(s.contains("split_explicit_invalid"), "{tag}: {s}");
                assert!(s.contains(ptr), "{tag}: {s}");
            }
        }
    }
}

/// D183: a model whose slow operator forces the fast state `p` by
/// `m(q) h` and whose `finish_last` operator takes `Δ m(q*) h` back out
/// after the last stage's substeps, `q*` the last stage's predictor: WRF's
/// `rk_addtend_dry` forcing by the previous step's diabatic heating and
/// `small_step_finish`'s removal of it on `rk_step == rk_order`.
fn planned_finish_case(dir: &std::path::Path, finish: bool) -> std::path::PathBuf {
    let (w, c, k, g, a, c0, h) = (3.0, 0.7, 0.4, 0.25, 0.3, 1.5, 0.8);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let dx = |name: &str| json!({"op":"D","args":[name],"wrt":"t"});
    let var = |d: f64| json!({"type":"unknown","default":d});
    let mul = |x: serde_json::Value, y: serde_json::Value| json!({"op":"*","args":[x,y]});
    let add = |x: serde_json::Value, y: serde_json::Value| json!({"op":"+","args":[x,y]});
    let sub = |x: serde_json::Value, y: serde_json::Value| json!({"op":"-","args":[x,y]});
    let mass = mul(json!(c0), add(json!(1.0), mul(json!(a), json!("S.q"))));
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-finish"},
        "solver":{"time_span":{"start":0,"end":dt * steps as f64}},
        "models":{
            "Fu":{"variables":{"u":var(1.0)},"equations":[{"lhs":dx("u"),"rhs":mul(json!(-w), json!("Fp.p"))}]},
            "Fp":{"variables":{"p":var(0.5),"pt":{"type":"unknown"}},"equations":[
                {"lhs":dx("p"),"rhs":json!("pt")},
                {"lhs":"pt","rhs":sub(add(json!("A.g"), json!("H.f")), json!("Rm.f"))}]},
            "A":{"variables":{"g":{"type":"unknown"}},"equations":[
                {"lhs":"g","rhs":sub(mul(json!(w), json!("Fu.u")), mul(json!(c), json!("Fp.p")))}]},
            "H":{"variables":{"f":{"type":"unknown"}},"equations":[{"lhs":"f","rhs":mul(mass.clone(), json!(h))}]},
            "Rm":{"variables":{"f":{"type":"unknown"}},"equations":[{"lhs":"f","rhs":mul(mass, json!(h))}]},
            "S":{"variables":{"q":var(2.0)},"equations":[
                {"lhs":dx("q"),"rhs":add(mul(json!(-k), json!("q")), mul(json!(g), json!("Fp.p")))}]}
        }
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let mut body = json!({"slow":["s","heat"],"fast":["fu","fp"],"alg":"WRF_RK3","substeps":ns,
        "fast_alg":{"forward_backward":{"vertical":"implicit","epssm":epssm}}});
    if finish {
        body["finish_last"] = json!(["remove"]);
    } else {
        body["frozen"] = json!(["remove"]);
    }
    let rc = json!({"esm_integrator":"0.1.0","model":"model.esm",
        "operators":{"fu":{"select":{"components":"Fu"}},"fp":{"select":{"components":"A"}},
                     "s":{"select":{"components":"S"}},"heat":{"select":{"components":"H"}},
                     "remove":{"select":{"components":"Rm"}}},
        "schedule":{"split_explicit":body},
        "inline":["Fp"],
        "step":{"dt":dt}});
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    input
}

/// Where [`finish_scheme`] takes the removal's mass.
#[derive(Clone, Copy, PartialEq)]
enum RemoveAt {
    /// D183: at the last stage's predictor, once, after its substeps.
    LastPredictor,
    /// At the step's end state (a map after the node).
    StepEnd,
    /// Not removed.
    None,
}

fn finish_scheme(at: RemoveAt) -> (f64, f64, f64) {
    let (w, c, k, g, a, c0, h) = (3.0, 0.7, 0.4, 0.25, 0.3, 1.5, 0.8);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let th = 0.5 * (1.0 + epssm);
    let m = |q: f64| c0 * (1.0 + a * q) * h;
    let (mut u, mut p, mut q) = (1.0f64, 0.5f64, 2.0f64);
    for _ in 0..steps {
        let (un, pn, qn) = (u, p, q);
        let (mut us, mut ps, mut qs) = (un, pn, qn);
        let dts = dt / ns as f64;
        let stages = [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ];
        for (si, (dk, mk, tau)) in stages.into_iter().enumerate() {
            let rq = -k * qs + g * ps;
            let rp = m(qs);
            let (mut uu, mut pp) = (un, pn);
            for _ in 0..mk {
                uu += tau * (-w * pp);
                pp = (pp + tau * (w * uu - (1.0 - th) * c * pp + rp)) / (1.0 + th * tau * c);
            }
            if si == 2 && at == RemoveAt::LastPredictor {
                pp -= dk * m(qs);
            }
            us = uu;
            ps = pp;
            qs = qn + dk * rq;
        }
        if at == RemoveAt::StepEnd {
            ps -= dt * m(qs);
        }
        u = us;
        p = ps;
        q = qs;
    }
    (u, p, q)
}

#[test]
fn planned_finish_last() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_finish_last");
    let input = planned_finish_case(&dir, true);
    let (pj, got) = run_planned(&input);
    assert_eq!(
        pj["schedule"]["split_explicit"]["finish_last"],
        json!(["remove"]),
        "{}",
        pj["schedule"]
    );
    let want = finish_scheme(RemoveAt::LastPredictor);
    let worst = worst_of(&got, want);
    let end = finish_scheme(RemoveAt::StepEnd);
    let none = finish_scheme(RemoveAt::None);
    let (d_end, d_none) = ((end.1 - want.1).abs(), (none.1 - want.1).abs());
    eprintln!("planned finish_last: max rel diff {worst:e}; the mass at the step's end moves p by {d_end:e}, no removal by {d_none:e}");
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(d_end > 1e-6, "{d_end:e}");
    assert!(d_none > 1e-3, "{d_none:e}");
}

#[test]
fn planned_finish_last_bind_dt() {
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_finish_bind_dt");
    let input = planned_finish_case(&dir, true);
    let model_path = dir.join("model.esm");
    let mut model: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    let remove = &mut model["models"]["Rm"];
    for name in ["leaf_dt", "node_dt", "macro_dt"] {
        remove["variables"][name] = json!({"type": "parameter", "default": 1.0});
    }
    // Two split invocations of 0.1 per macro step of 0.2. With all three
    // bindings applied, the scale is one and the removal is unchanged.
    let local_dt = json!({"op": "+", "args": ["leaf_dt", {"op": "*", "args": [2, "node_dt"]}]});
    let scale = json!({"op": "+", "args": [local_dt, {"op": "*", "args": [3.5, "macro_dt"]}]});
    let rhs = &mut remove["equations"][0]["rhs"];
    *rhs = json!({"op": "*", "args": [rhs.take(), scale]});
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
    let mut rc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    let bindings = json!({"Rm.leaf_dt": "leaf", "Rm.node_dt": "node", "Rm.macro_dt": "macro"});
    rc["operators"]["remove"]["bind_dt"] = bindings.clone();
    rc["step"]["dt"] = json!(0.2);
    let split = rc["schedule"].take();
    rc["schedule"] = json!({"subcycle": split, "n": 2});
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();

    let (pj, got) = run_planned(&input);
    assert_eq!(
        pj["schedule"]["subcycle"]["split_explicit"]["finish_bind_dt"]["remove"],
        bindings
    );
    let worst = worst_of(&got, finish_scheme(RemoveAt::LastPredictor));
    assert!(worst <= 1e-12, "{worst:e}");
}

#[test]
fn planned_finish_last_refusals() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_finish_refusals");
    let input = planned_finish_case(&dir, true);
    let rc: serde_json::Value = serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    for (finish, frozen, other) in [
        ("heat", json!("remove"), "slow"),
        ("remove", json!("remove"), "frozen"),
        (
            "remove",
            json!({"every": "remove", "period": 1.0, "hold": "tendency"}),
            "frozen",
        ),
    ] {
        let mut rc = rc.clone();
        rc["schedule"]["split_explicit"]["finish_last"] = json!([finish]);
        rc["schedule"]["split_explicit"]["frozen"] = json!([frozen]);
        std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
        let Err(e) = plan(&input, &Options::default(), &AstDiffBands) else {
            panic!("finish_last naming a {other} operator is refused");
        };
        let err = e.to_string();
        assert!(
            err.contains("split_explicit_invalid")
                && err.contains("/split_explicit/finish_last/0")
                && err.contains(&format!("both finish_last and {other}")),
            "{err}"
        );
    }
}

#[test]
fn planned_finish_last_refuses_algebraic_operator() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_finish_algebraic");
    let input = planned_finish_case(&dir, true);
    let model_path = dir.join("model.esm");
    let mut model: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    model["models"]["Z"] = json!({
        "variables": {
            "z": {"type": "unknown", "default": 0.0},
            "w": {"type": "unknown", "default": 0.0}
        },
        "equations": [
            {"lhs": {"op": "-", "args": ["z", 1.0]}, "rhs": 0.0},
            {"lhs": {"op": "+", "args": ["w", 2.0]}, "rhs": 0.0}
        ]
    });
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();

    // Solve the first residual and require a kind error on the second
    // residual's finish_last entry.
    let mut rc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    rc["operators"]["alg"] = json!({"select": {"terms": ["Z.residual[1]"]}});
    rc["operators"]["bad_finish"] = json!({"select": {"terms": ["Z.residual[2]"]}});
    let mut split = rc["schedule"].take();
    split["split_explicit"]["finish_last"] = json!(["remove", "bad_finish"]);
    rc["schedule"] = json!({"sequence": [
        {"solve": "alg", "unknowns": ["Z.z"], "method": {"newton": {}}},
        split
    ]});
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    let Err(e) = plan(&input, &Options::default(), &AstDiffBands) else {
        panic!("finish_last naming an algebraic operator is refused");
    };
    let err = e.to_string();
    assert!(
        err.contains("operator_kind_mismatch") && err.contains("/split_explicit/finish_last/1"),
        "{err}"
    );
}

// ---------------------------------------------------------------------------
// D185: `implicit_after`, an operator applied by backward Euler inside every
// substep right after a fast operator's step, and states of that operator
// re-formed from its step at the state it leaves (WRF's damp_opt = 3:
// advance_w solves the vertically implicit system for W'', damps W'' by
// backward Euler, and back-substitutes phi'' from the damped W'').

/// The constants of the [`planned_after_case`] model.
const AFTER: (f64, f64, f64, f64, f64, f64, f64) = (2.0, 1.5, 0.6, 4.0, 0.3, 0.5, 0.2);

/// A planned model: `Fu.u` advanced from `W.w`; a vertically coupled pair
/// `W.w`, `W.ph` (operator `fwp`); a damping `Dm` of `W.w` toward
/// `-beta S.q`; and a slow state `S.q`. `gamma` sets the damping rate.
fn planned_after_case(
    dir: &std::path::Path,
    gamma: f64,
    after: serde_json::Value,
) -> std::path::PathBuf {
    planned_after_case_held(dir, gamma, after, false)
}

/// [`planned_after_case`], with `held`: `Dm` reads `S.q` through the
/// observed `S.qh`, which the node holds (D176), so the damping's target is
/// the stage predictor's `q`.
fn planned_after_case_held(
    dir: &std::path::Path,
    gamma: f64,
    after: serde_json::Value,
    held: bool,
) -> std::path::PathBuf {
    let (a, b, c, g, k, e, beta) = AFTER;
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let dx = |name: &str| json!({"op":"D","args":[name],"wrt":"t"});
    let var = |d: f64| json!({"type":"unknown","default":d});
    let obs = || json!({"type":"unknown"});
    let mul = |x: serde_json::Value, y: serde_json::Value| json!({"op":"*","args":[x,y]});
    let add = |x: serde_json::Value, y: serde_json::Value| json!({"op":"+","args":[x,y]});
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-implicit-after"},
        "solver":{"time_span":{"start":0,"end":dt * steps as f64}},
        "models":{
            "Fu":{"variables":{"u":var(1.0)},"equations":[{"lhs":dx("u"),"rhs":mul(json!(-a), json!("W.w"))}]},
            "W":{"variables":{"w":var(0.4),"ph":var(-0.3),"wt":obs(),"pht":obs()},"equations":[
                {"lhs":dx("w"),"rhs":json!("wt")},
                {"lhs":"wt","rhs":add(json!("A.fw"), json!("Dm.f"))},
                {"lhs":dx("ph"),"rhs":json!("pht")},
                {"lhs":"pht","rhs":json!("A.fph")}]},
            "A":{"variables":{"fw":obs(),"fph":obs()},"equations":[
                {"lhs":"fw","rhs":add(mul(json!(-c), json!("W.ph")), mul(json!(b), json!("Fu.u")))},
                {"lhs":"fph","rhs":mul(json!(g), json!("W.w"))}]},
            "Dm":{"variables":{"f":obs()},"equations":[
                {"lhs":"f","rhs":mul(json!(-gamma), add(json!("W.w"), mul(json!(beta), json!(if held { "S.qh" } else { "S.q" }))))}]},
            "S":{"variables":{"q":var(2.0),"qh":obs()},"equations":[
                {"lhs":dx("q"),"rhs":add(mul(json!(-k), json!("q")), mul(json!(e), json!("W.w")))},
                {"lhs":"qh","rhs":json!("q")}]}
        }
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let mut body = json!({"slow":["s"],"fast":["fu","fwp"],"alg":"WRF_RK3","substeps":ns,
        "fast_alg":{"forward_backward":{"vertical":"implicit","epssm":epssm}}});
    if held {
        body["hold"] = json!(["S.qh"]);
    }
    if after.is_null() {
        // The damping as a slow operator, for comparison.
        body["slow"] = json!(["s", "damp"]);
    } else {
        body["implicit_after"] = after;
    }
    let rc = json!({"esm_integrator":"0.1.0","model":"model.esm",
        "operators":{"fu":{"select":{"components":"Fu"}},"fwp":{"select":{"components":"A"}},
                     "damp":{"select":{"components":"Dm"}},"s":{"select":{"components":"S"}}},
        "schedule":{"split_explicit":body},
        "inline":["W"],
        "step":{"dt":dt}});
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    input
}

/// How [`after_scheme`] applies the damping in each substep.
#[derive(Clone, Copy, PartialEq)]
enum Damp {
    /// D185: backward Euler after the (w, ph) θ-step, ph re-formed from
    /// the damped w (WRF's advance_w with damp_opt = 3).
    AfterReform,
    /// Backward Euler after the θ-step, ph left as the θ-step made it.
    AfterKeep,
    /// Inside the θ-step, as one more term of w's tendency.
    InTheta,
}

/// The scheme written out on the scalars: `[u, w, ph, q]` after the run.
fn after_scheme(gamma: f64, how: Damp) -> [f64; 4] {
    after_scheme_held(gamma, how, false)
}

/// [`after_scheme`]; with `held` the damping's target reads `q` at the
/// stage's predictor instead of `y^n`'s.
fn after_scheme_held(gamma: f64, how: Damp, held: bool) -> [f64; 4] {
    let (a, b, c, g, k, e, beta) = AFTER;
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let th = 0.5 * (1.0 + epssm);
    let (mut u, mut w, mut ph, mut q) = (1.0f64, 0.4f64, -0.3f64, 2.0f64);
    for _ in 0..steps {
        let (un, wn, phn, qn) = (u, w, ph, q);
        let mut qs = qn;
        let mut ws = wn;
        let (mut us, mut phs) = (un, phn);
        let dts = dt / ns as f64;
        for (dk, mk, tau) in [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ] {
            let rq = -k * qs + e * ws;
            let qd = if held { qs } else { qn };
            let (mut uu, mut ww, mut pp) = (un, wn, phn);
            for _ in 0..mk {
                uu += tau * (-a * ww);
                // θ-step of (w, ph): w1 = w0 + τ(θ(-c p1) + (1-θ)(-c p0) + b u [+ damping]),
                // p1 = p0 + τ g (θ w1 + (1-θ) w0); q is y^n's (slow-only) during the substeps.
                let (w0, p0) = (ww, pp);
                let gm = if how == Damp::InTheta { gamma } else { 0.0 };
                // w1 (1 + τθγ) = w0 + τ(-c(θ p1 + (1-θ) p0) + b u - (1-θ)γ w0 - γβq),
                // with p1 = p0 + τ g(θ w1 + (1-θ) w0).
                let rhs = w0
                    + tau
                        * (-c * (p0 + tau * g * (1.0 - th) * w0) * th - c * (1.0 - th) * p0
                            + b * uu
                            - (1.0 - th) * gm * w0
                            - gm * beta * qd);
                let lhs = 1.0 + tau * th * gm + tau * tau * th * th * c * g;
                let w1 = rhs / lhs;
                let p1 = p0 + tau * g * (th * w1 + (1.0 - th) * w0);
                ww = w1;
                pp = p1;
                if how != Damp::InTheta {
                    ww = (w1 - tau * gamma * beta * qd) / (1.0 + tau * gamma);
                    if how == Damp::AfterReform {
                        pp = p0 + tau * g * (th * ww + (1.0 - th) * w0);
                    }
                }
            }
            us = uu;
            ws = ww;
            phs = pp;
            qs = qn + dk * rq;
        }
        u = us;
        w = ws;
        ph = phs;
        q = qs;
    }
    [u, w, ph, q]
}

fn worst_after(got: &[(String, f64)], want: [f64; 4]) -> f64 {
    got.iter()
        .map(|(name, v)| {
            let x = match name.as_str() {
                "Fu.u" => want[0],
                "W.w" => want[1],
                "W.ph" => want[2],
                "S.q" => want[3],
                other => panic!("unexpected state {other}"),
            };
            (v - x).abs() / x.abs().max(1.0)
        })
        .fold(0.0, f64::max)
}

/// D185, planned end to end: the damping applied by backward Euler after
/// the vertically implicit step, and ph re-formed from the damped w,
/// matches the scheme written out to round-off; leaving ph as the θ-step
/// made it, or putting the damping inside the θ-step, are different
/// schemes. At τγ = 10 (WRF's lid at dts = 45 s) the in-θ form flips the
/// damped mode's sign every substep and backward Euler does not.
#[test]
fn planned_implicit_after() {
    for (gamma, tag) in [(3.0, "mild"), (400.0, "lid")] {
        let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("split_planned_implicit_after_{tag}"));
        let entry = json!([{"op": "damp", "after": "fwp", "reform": ["W.ph"]}]);
        let input = planned_after_case(&dir, gamma, entry.clone());
        let (pj, got) = run_planned(&input);
        assert_eq!(pj["schedule"]["split_explicit"]["implicit_after"], entry);
        let want = after_scheme(gamma, Damp::AfterReform);
        let worst = worst_after(&got, want);
        let keep = after_scheme(gamma, Damp::AfterKeep);
        let in_theta = after_scheme(gamma, Damp::InTheta);
        let d_keep = (keep[2] - want[2]).abs();
        let d_theta = (in_theta[1] - want[1]).abs();
        eprintln!(
            "planned implicit_after ({tag}, gamma {gamma}): max rel diff {worst:e}; ph not re-formed moves ph by {d_keep:e}, the damping inside the θ-step moves w by {d_theta:e}"
        );
        assert!(worst <= 1e-12, "{tag}: {worst:e}");
        assert!(d_keep > 1e-6, "{tag}: {d_keep:e}");
        assert!(d_theta > 1e-6, "{tag}: {d_theta:e}");
    }
}

/// D185 with a held input in the backward-Euler operator: the held value
/// is the stage predictor's, evaluated once per stage like the fast
/// operators' (D176).
#[test]
fn planned_implicit_after_held() {
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_implicit_after_held");
    let entry = json!([{"op": "damp", "after": "fwp", "reform": ["W.ph"]}]);
    let input = planned_after_case_held(&dir, 3.0, entry, true);
    let (_, got) = run_planned(&input);
    let want = after_scheme_held(3.0, Damp::AfterReform, true);
    let worst = worst_after(&got, want);
    let unheld = after_scheme(3.0, Damp::AfterReform);
    let d = (unheld[1] - want[1]).abs();
    eprintln!("planned implicit_after with a held input: max rel diff {worst:e}; y^n's q instead moves w by {d:e}");
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(d > 1e-6, "{d:e}");
}

/// D185 without `reform`: only the damped states change after the step.
#[test]
fn planned_implicit_after_without_reform() {
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_implicit_after_keep");
    let input = planned_after_case(&dir, 3.0, json!([{"op": "damp", "after": "fwp"}]));
    let (_, got) = run_planned(&input);
    let worst = worst_after(&got, after_scheme(3.0, Damp::AfterKeep));
    assert!(worst <= 1e-12, "{worst:e}");
}

fn planned_explicit_after_case(
    dir: &std::path::Path,
) -> (std::path::PathBuf, serde_json::Value, serde_json::Value) {
    let entry = json!([{"op": "damp", "after": "fwp", "reform": ["W.ph"]}]);
    let input = planned_after_case(dir, 3.0, entry);
    let mut model: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.esm")).unwrap()).unwrap();
    model["solver"]["time_span"]["end"] = json!(1.0);
    model["models"]["W"]["variables"]["w"]["default"] = json!(1.75);
    model["models"]["A"]["variables"]["drive"] = json!({"type": "parameter", "default": 1.0});
    model["models"]["A"]["equations"][0]["rhs"] = json!("drive");
    let mut rc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    rc["schedule"]["split_explicit"]["fast_alg"]["forward_backward"]["vertical"] =
        json!("explicit");
    rc["step"]["dt"] = json!(1.0);
    (input, model, rc)
}

#[test]
fn planned_implicit_after_preserves_forward_euler_reform() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("split_planned_implicit_after_explicit");
    let (input, mut model, mut rc) = planned_explicit_after_case(&dir);
    model["models"]["A"]["equations"][1]["rhs"] = json!({"op": "sqrt", "args": ["W.w"]});
    model["models"]["Dm"]["equations"][0]["rhs"] =
        json!({"op": "*", "args": [-0.1, {"op": "+", "args": ["W.w", 30.0]}]});
    let observed = json!({"type": "unknown"});
    let equations = &mut model["models"]["W"]["equations"];
    let wt = equations[1]["rhs"].take();
    equations[1]["rhs"] = json!({"op": "+", "args": [wt, "D2.fw"]});
    equations[3]["rhs"] = json!({"op": "+", "args": ["A.fph", "Dm.fph"]});
    let dm = &mut model["models"]["Dm"];
    dm["variables"]["fph"] = observed.clone();
    dm["equations"]
        .as_array_mut()
        .unwrap()
        .push(json!({"lhs": "fph", "rhs": {"op": "*", "args": [-1.0, "W.ph"]}}));
    model["models"]["D2"] = json!({"variables": {"fw": observed}, "equations": [
        {"lhs": "fw", "rhs": {"op": "*", "args": [-0.1, "W.w"]}}
    ]});
    // The second entry must restore ph after Dm changed it.
    rc["operators"]["damp2"] = json!({"select": {"components": "D2"}});
    rc["schedule"]["split_explicit"]["implicit_after"] = json!([
        {"op": "damp", "after": "fwp"},
        {"op": "damp2", "after": "fwp", "reform": ["W.ph"]}
    ]);
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();

    // Each forward step reads positive w. The last damping step makes w
    // negative, where an extra sqrt evaluation would fail.
    let (mut w, mut ph) = (1.75_f64, -0.3);
    let h = 0.25_f64;
    for _ in 0..4 {
        assert!(w > 0.0);
        ph += h * w.sqrt();
        w = (w - 2.0 * h) / (1.0 + 0.1 * h).powi(2);
    }
    assert!(w < 0.0);
    let (_, got) = run_planned(&input);
    for (name, want) in [("W.w", w), ("W.ph", ph)] {
        let actual = got.iter().find(|(n, _)| n == name).unwrap().1;
        assert!((actual - want).abs() < 1e-12, "{name}: {actual} vs {want}");
    }
}

#[test]
fn planned_implicit_after_reform_at_theta_one() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("split_planned_implicit_after_theta_one");
    let (input, mut model, mut rc) = planned_explicit_after_case(&dir);
    let fu = &mut model["models"]["Fu"];
    fu["variables"]["u"]["default"] = json!(0.0);
    fu["equations"][0]["rhs"] = json!(-1.0);
    let acoustic = &mut model["models"]["A"]["equations"];
    acoustic[0]["rhs"] = json!({"op": "*", "args": [-1.0, "W.w"]});
    acoustic[1]["rhs"] = json!({"op": "sqrt", "args": [
        {"op": "+", "args": [0.1, "Fu.u", "t"]}
    ]});
    rc["schedule"]["split_explicit"]["fast_alg"]["forward_backward"] =
        json!({"vertical": "implicit", "epssm": 1.0});
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();

    // Fu advances first and leaves u = -tb. The right-end square root's
    // input is 0.1. The left-end square root has zero weight at θ = 1.
    let (_, got) = run_planned(&input);
    let want = -0.3 + 0.1_f64.sqrt();
    let actual = got.iter().find(|(n, _)| n == "W.ph").unwrap().1;
    assert!((actual - want).abs() < 1e-12, "W.ph: {actual} vs {want}");
}

#[test]
fn planned_implicit_after_bind_dt() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("split_planned_implicit_after_bind_dt");
    let (input, mut model, mut rc) = planned_explicit_after_case(&dir);
    let damping = &mut model["models"]["Dm"];
    for name in ["leaf_dt", "node_dt", "macro_dt"] {
        damping["variables"][name] = json!({"type": "parameter", "default": 0.0});
    }
    let rate = json!({"op": "+", "args": ["leaf_dt",
        {"op": "*", "args": [2.0, "node_dt"]}, {"op": "*", "args": [3.0, "macro_dt"]}]});
    damping["equations"][0]["rhs"] = json!({"op": "*", "args": [-1.0, rate,
        {"op": "+", "args": ["W.w", "S.qh"]}]});
    model["models"]["S"]["equations"][1]["rhs"] =
        json!({"op": "+", "args": ["Dm.leaf_dt", "Dm.macro_dt"]});
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();

    let bindings = json!({"Dm.leaf_dt": "leaf", "Dm.node_dt": "node", "Dm.macro_dt": "macro"});
    rc["operators"]["damp"]["bind_dt"] = bindings.clone();
    rc["schedule"]["split_explicit"]["hold"] = json!(["S.qh"]);
    let split = rc["schedule"].take();
    rc["schedule"] = json!({"subcycle": split, "n": 2});
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();

    let (pj, got) = run_planned(&input);
    assert_eq!(
        pj["schedule"]["subcycle"]["split_explicit"]["implicit_after_bind_dt"]["damp"],
        bindings
    );
    // The two split invocations each finish with four 1/8 steps. The
    // backward-Euler rate and its stage-held target both read the bindings.
    let h = 0.125;
    let rate = h + 2.0 * h + 3.0;
    let held = h + 1.0;
    let mut want = 1.75;
    for _ in 0..8 {
        want = (want + h - h * rate * held) / (1.0 + h * rate);
    }
    let actual = got.iter().find(|(n, _)| n == "W.w").unwrap().1;
    assert!((actual - want).abs() < 1e-12, "W.w: {actual} vs {want}");
}

#[test]
fn planned_implicit_after_refusals() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("split_planned_implicit_after_refusals");
    for (entry, slow, at, msg) in [
        (
            json!({"op": "damp", "after": "s"}),
            json!(["s"]),
            "/implicit_after/0/after",
            "not a fast operator",
        ),
        (
            json!({"op": "damp", "after": "fu"}),
            json!(["s"]),
            "/implicit_after/0/op",
            "which fu does not write",
        ),
        (
            json!({"op": "damp", "after": "fwp"}),
            json!(["s", "damp"]),
            "/implicit_after/0/op",
            "both implicit_after and slow",
        ),
        (
            json!({"op": "damp", "after": "fwp", "reform": ["Fu.u"]}),
            json!(["s"]),
            "/implicit_after/0/reform/0",
            "which fwp does not write",
        ),
        (
            json!({"op": "damp", "after": "fwp", "reform": ["W.w"]}),
            json!(["s"]),
            "/implicit_after/0/reform/0",
            "which its operator damp writes",
        ),
    ] {
        let input = planned_after_case(&dir, 3.0, json!([entry]));
        let mut rc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
        rc["schedule"]["split_explicit"]["slow"] = slow;
        std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
        let Err(e) = plan(&input, &Options::default(), &AstDiffBands) else {
            panic!("{entry} is refused");
        };
        let err = e.to_string();
        assert!(
            err.contains("split_explicit_invalid") && err.contains(at) && err.contains(msg),
            "{entry}: {err}"
        );
    }
}

/// D184: a model whose scalar `q` is drained below zero within a step and
/// a map `q <- max(q, -e Δ)` applied to every stage's result
/// (`stage_map`), `Δ` bound to the stage's `Δ_k`: WRF's `bound_tke`, which
/// clips the TKE after every `rk_update_scalar`. The lower bound depends
/// on the bound `Δ`, so the run also checks that each stage's `Δ_k` (and
/// not the step's) reaches the map. The slow operator `b` forces `p` by
/// `h q`, so the stage predictors' clipped `q` reaches the dynamics.
fn planned_stage_map_case(dir: &std::path::Path, stage: bool) -> std::path::PathBuf {
    let (w, c, k, g, s0, e, h) = (3.0, 0.7, 0.4, 0.25, 2.0, 0.1, 5.0);
    let (dt, steps) = (0.1, 6usize);
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let dx = |name: &str| json!({"op":"D","args":[name],"wrt":"t"});
    let var = |d: f64| json!({"type":"unknown","default":d});
    let mul = |x: serde_json::Value, y: serde_json::Value| json!({"op":"*","args":[x,y]});
    let add = |x: serde_json::Value, y: serde_json::Value| json!({"op":"+","args":[x,y]});
    let sub = |x: serde_json::Value, y: serde_json::Value| json!({"op":"-","args":[x,y]});
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-stage-map"},
        "solver":{"time_span":{"start":0,"end":dt * steps as f64}},
        "models":{
            "Fu":{"variables":{"u":var(1.0)},"equations":[{"lhs":dx("u"),"rhs":mul(json!(-w), json!("Fp.p"))}]},
            "Fp":{"variables":{"p":var(0.5),"pt":{"type":"unknown"}},"equations":[
                {"lhs":dx("p"),"rhs":json!("pt")},
                {"lhs":"pt","rhs":add(json!("A.g"), json!("B.f"))}]},
            "A":{"variables":{"g":{"type":"unknown"}},"equations":[
                {"lhs":"g","rhs":sub(mul(json!(w), json!("Fu.u")), mul(json!(c), json!("Fp.p")))}]},
            "B":{"variables":{"f":{"type":"unknown"}},"equations":[{"lhs":"f","rhs":mul(json!(h), json!("S.q"))}]},
            "S":{"variables":{"q":var(0.05),"qc":{"type":"unknown"},
                              "dtb":{"type":"parameter","default":1.0}},"equations":[
                {"lhs":dx("q"),"rhs":sub(add(mul(json!(-k), json!("q")), mul(json!(g), json!("Fp.p"))), json!(s0))},
                {"lhs":"qc","rhs":{"op":"max","args":["q", mul(json!(-e), json!("dtb"))]}}]}
        }
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let mut rc = json!({"esm_integrator":"0.1.0","model":"model.esm",
        "operators":{"fu":{"select":{"components":"Fu"}},"fp":{"select":{"components":"A"}},
                     "s":{"select":{"components":"S"}},"b":{"select":{"components":"B"}},
                     "clip":{"map":{"S.q":"S.qc"},"bind_dt":{"S.dtb":"node"}}},
        "inline":["Fp"],
        "step":{"dt":dt}});
    let body = json!({"slow":["s","b"],"fast":["fu","fp"],"alg":"WRF_RK3","substeps":4,
        "fast_alg":{"forward_backward":{"vertical":"implicit","epssm":0.1}}});
    if stage {
        let mut body = body;
        body["stage_map"] = json!(["clip"]);
        rc["schedule"] = json!({"split_explicit": body});
    } else {
        rc["schedule"] = json!({"sequence": [{"split_explicit": body}, {"map": "clip"}]});
    }
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    input
}

/// Where [`stage_map_scheme`] clips `q`.
#[derive(Clone, Copy, PartialEq)]
enum ClipAt {
    /// D184: after every stage, at the stage's `Δ_k`.
    EveryStage,
    /// Once, after the step, at the step's `Δ` (a map after the node).
    StepEnd,
}

fn stage_map_scheme(at: ClipAt) -> (f64, f64, f64) {
    let (w, c, k, g, s0, e, h) = (3.0, 0.7, 0.4, 0.25, 2.0, 0.1, 5.0);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let th = 0.5 * (1.0 + epssm);
    let (mut u, mut p, mut q) = (1.0f64, 0.5f64, 0.05f64);
    for _ in 0..steps {
        let (un, pn, qn) = (u, p, q);
        let (mut us, mut ps, mut qs) = (un, pn, qn);
        let dts = dt / ns as f64;
        for (dk, mk, tau) in [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ] {
            let rq = -k * qs + g * ps - s0;
            let rp = h * qs;
            let (mut uu, mut pp) = (un, pn);
            for _ in 0..mk {
                uu += tau * (-w * pp);
                pp = (pp + tau * (w * uu - (1.0 - th) * c * pp + rp)) / (1.0 + th * tau * c);
            }
            us = uu;
            ps = pp;
            qs = qn + dk * rq;
            if at == ClipAt::EveryStage {
                qs = qs.max(-e * dk);
            }
        }
        if at == ClipAt::StepEnd {
            qs = qs.max(-e * dt);
        }
        u = us;
        p = ps;
        q = qs;
    }
    (u, p, q)
}

#[test]
fn planned_stage_map() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_stage_map");
    let input = planned_stage_map_case(&dir, true);
    let (pj, got) = run_planned(&input);
    let body = &pj["schedule"]["split_explicit"];
    assert_eq!(body["stage_map"], json!(["clip"]), "{}", pj["schedule"]);
    assert_eq!(body["stage_map_bind_dt"]["clip"], json!({"S.dtb": "node"}));
    let want = stage_map_scheme(ClipAt::EveryStage);
    let worst = worst_of(&got, want);
    let end = stage_map_scheme(ClipAt::StepEnd);
    let d_end = (end.1 - want.1).abs().max((end.2 - want.2).abs());
    eprintln!(
        "planned stage_map: max rel diff {worst:e}; clipping once per step moves p or q by {d_end:e}"
    );
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(d_end > 1e-4, "{d_end:e}");
}

#[test]
fn planned_stage_map_runs_after_implicit_after_reform() {
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_stage_map_after_reform");
    let implicit_after = json!([{"op": "damp", "after": "fwp", "reform": ["W.ph"]}]);
    let input = planned_after_case(&dir, 3.0, implicit_after.clone());
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    config["operators"]["copy"] = json!({"map": {"W.ph": "S.qh"}});
    config["schedule"]["split_explicit"]["stage_map"] = json!(["copy"]);
    std::fs::write(&input, serde_json::to_vec(&config).unwrap()).unwrap();

    let (plan, got) = run_planned(&input);
    let body = &plan["schedule"]["split_explicit"];
    assert_eq!(body["implicit_after"], implicit_after);
    assert_eq!(body["stage_map"], json!(["copy"]));
    let state = |name| got.iter().find(|(key, _)| key == name).unwrap().1;
    assert_eq!(state("W.ph"), state("S.q"));
}

/// The same map after the node clips once per step: the scheme's StepEnd.
#[test]
fn planned_stage_map_against_step_end_map() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_stage_map_end");
    let input = planned_stage_map_case(&dir, false);
    let (_, got) = run_planned(&input);
    let worst = worst_of(&got, stage_map_scheme(ClipAt::StepEnd));
    assert!(worst <= 1e-12, "{worst:e}");
}

#[test]
fn planned_stage_map_updates_non_fast_average_input() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_stage_map_average");
    std::fs::create_dir_all(&dir).unwrap();
    let state = json!({"type": "unknown", "default": 0.0});
    let d = |name: &str| json!({"op": "D", "args": [name], "wrt": "t"});
    let model = json!({
        "esm": "1.3.0", "metadata": {"name": "split-stage-map-average"},
        "solver": {"time_span": {"start": 0, "end": 1}},
        "models": {
            "Fast": {"variables": {"x": state}, "equations": [{"lhs": d("x"), "rhs": 1.0}]},
            "Slow": {"variables": {"x": state}, "equations": [{"lhs": d("x"), "rhs": 1.0}]},
            "Scalar": {"variables": {"q": state},
                       "equations": [{"lhs": d("q"), "rhs": "Separate.current"}]},
            "Separate": {"variables": {"z": state, "current": {"type": "unknown"},
                                      "mapped": {"type": "unknown"}}, "equations": [
                {"lhs": d("z"), "rhs": 1.0},
                {"lhs": "current", "rhs": "z"},
                {"lhs": "mapped", "rhs": {"op": "+", "args": ["z", 3.0]}}
            ]}
        }
    });
    let config = json!({
        "esm_integrator": "0.1.0", "model": "model.esm", "step": {"dt": 1},
        "operators": {
            "fast": {"select": {"components": "Fast"}},
            "slow": {"select": {"components": "Slow"}},
            "scalar": {"select": {"components": "Scalar"}},
            "separate": {"select": {"components": "Separate"}},
            "bump": {"map": {"Separate.z": "Separate.mapped"}}
        },
        "schedule": {"sequence": [
            {"split_explicit": {"slow": "slow", "fast": "fast", "scalar": "scalar",
                "alg": "WRF_RK3", "substeps": 2, "stage_map": "bump", "average": ["Separate.current"]}},
            {"leaf": "separate", "alg": "ForwardEuler", "dt": "step"}
        ]}
    });
    let input = dir.join("case.run.json");
    std::fs::write(dir.join("model.esm"), model.to_string()).unwrap();
    std::fs::write(&input, config.to_string()).unwrap();
    let (_, got) = run_planned(&input);
    let q = got.iter().find(|(name, _)| name == "Scalar.q").unwrap().1;
    // The final stage samples the predictor's z = 3, although the fast
    // substeps start from z = 0 and the split's terms never advance z.
    assert!((q - 3.0).abs() < 1e-12, "Scalar.q = {q}");
}

#[test]
fn planned_stage_map_refusals() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_stage_map_refusals");
    let input = planned_stage_map_case(&dir, true);
    let rc: serde_json::Value = serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    let cases = [
        (
            "stage_map",
            json!(["clip", "s"]),
            "operator_kind_mismatch",
            "/split_explicit/stage_map/1",
        ),
        (
            "stage_map",
            json!(["nope"]),
            "operator_undefined",
            "/split_explicit/stage_map/0",
        ),
        (
            "stage_map_bind_dt",
            json!({"clip": {"S.dtb": "node"}}),
            "run_config_invalid",
            "/split_explicit/stage_map_bind_dt",
        ),
    ];
    for (key, value, code, at) in cases {
        let mut rc = rc.clone();
        rc["schedule"]["split_explicit"][key] = value;
        std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
        let Err(e) = plan(&input, &Options::default(), &AstDiffBands) else {
            panic!("{key} {code} is refused");
        };
        let err = e.to_string();
        assert!(err.contains(code) && err.contains(at), "{err}");
    }
}

/// D186: a model whose fast pressure `p` and slow scalar `q` are each
/// relaxed toward a reference by an operator `rel`, `-γ(p - p_r)` and
/// `-γ_q q`, listed in `frozen_first`: evaluated once at `y^n` and added to
/// the first stage's slow tendency only. WRF's `relax_bdy_dry` writes the
/// column mass's lateral-boundary relaxation into `mu_tend` on
/// `rk_step == 1` only, and `rk_tendency` zeroes `mu_tend` in every stage.
/// `mode` is where `rel` is listed: `frozen_first`, `frozen` (every stage)
/// or `slow` (re-evaluated at each predictor).
fn planned_frozen_first_case(dir: &std::path::Path, mode: &str) -> std::path::PathBuf {
    let (w, c, k, g, s0, h, gam, pr, gq) = (3.0, 0.7, 0.4, 0.25, 2.0, 5.0, 4.0, 0.2, 3.0);
    let (dt, steps) = (0.1, 6usize);
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let dx = |name: &str| json!({"op":"D","args":[name],"wrt":"t"});
    let var = |d: f64| json!({"type":"unknown","default":d});
    let mul = |x: serde_json::Value, y: serde_json::Value| json!({"op":"*","args":[x,y]});
    let add = |x: serde_json::Value, y: serde_json::Value| json!({"op":"+","args":[x,y]});
    let sub = |x: serde_json::Value, y: serde_json::Value| json!({"op":"-","args":[x,y]});
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-frozen-first"},
        "solver":{"time_span":{"start":0,"end":dt * steps as f64}},
        "models":{
            "Fu":{"variables":{"u":var(1.0)},"equations":[{"lhs":dx("u"),"rhs":mul(json!(-w), json!("Fp.p"))}]},
            "Fp":{"variables":{"p":var(0.5),"pt":{"type":"unknown"}},"equations":[
                {"lhs":dx("p"),"rhs":json!("pt")},
                {"lhs":"pt","rhs":add(add(json!("A.g"), json!("B.f")), json!("R.rp"))}]},
            "A":{"variables":{"g":{"type":"unknown"}},"equations":[
                {"lhs":"g","rhs":sub(mul(json!(w), json!("Fu.u")), mul(json!(c), json!("Fp.p")))}]},
            "B":{"variables":{"f":{"type":"unknown"}},"equations":[{"lhs":"f","rhs":mul(json!(h), json!("S.q"))}]},
            "R":{"variables":{"rp":{"type":"unknown"},"rq":{"type":"unknown"}},"equations":[
                {"lhs":"rp","rhs":mul(json!(-gam), sub(json!("Fp.p"), json!(pr)))},
                {"lhs":"rq","rhs":mul(json!(-gq), json!("S.q"))}]},
            "S":{"variables":{"q":var(0.05),"qt":{"type":"unknown"}},"equations":[
                {"lhs":dx("q"),"rhs":json!("qt")},
                {"lhs":"qt","rhs":add(sub(add(mul(json!(-k), json!("q")), mul(json!(g), json!("Fp.p"))), json!(s0)), json!("R.rq"))}]}
        }
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let mut body = json!({"slow":["s","b"],"fast":["fu","fp"],"alg":"WRF_RK3","substeps":4,
        "fast_alg":{"forward_backward":{"vertical":"implicit","epssm":0.1}}});
    match mode {
        "slow" => body["slow"] = json!(["s", "b", "rel"]),
        m => body[m] = json!(["rel"]),
    }
    let rc = json!({"esm_integrator":"0.1.0","model":"model.esm",
        "operators":{"fu":{"select":{"components":"Fu"}},"fp":{"select":{"components":"A"}},
                     "s":{"select":{"components":"S"}},"b":{"select":{"components":"B"}},
                     "rel":{"select":{"components":"R"}}},
        "inline":["Fp","S"],
        "step":{"dt":dt},
        "schedule":{"split_explicit": body}});
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    input
}

/// Which stages [`frozen_first_scheme`] adds the relaxation to.
#[derive(Clone, Copy, PartialEq)]
enum RelaxIn {
    /// D186: frozen at `y^n`, stage 1 only.
    FirstStage,
    /// Frozen at `y^n`, every stage (`frozen`).
    EveryStage,
    /// At each stage's predictor (`slow`).
    Slow,
}

fn frozen_first_scheme(at: RelaxIn) -> (f64, f64, f64) {
    let (w, c, k, g, s0, h, gam, pr, gq) = (3.0, 0.7, 0.4, 0.25, 2.0, 5.0, 4.0, 0.2, 3.0);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let th = 0.5 * (1.0 + epssm);
    let (mut u, mut p, mut q) = (1.0f64, 0.5f64, 0.05f64);
    for _ in 0..steps {
        let (un, pn, qn) = (u, p, q);
        let (cp, cq) = (-gam * (pn - pr), -gq * qn);
        let (mut us, mut ps, mut qs) = (un, pn, qn);
        let dts = dt / ns as f64;
        for (stage, (dk, mk, tau)) in [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ]
        .into_iter()
        .enumerate()
        {
            let mut rq = -k * qs + g * ps - s0;
            let mut rp = h * qs;
            match at {
                RelaxIn::FirstStage if stage == 0 => {
                    rp += cp;
                    rq += cq;
                }
                RelaxIn::FirstStage => {}
                RelaxIn::EveryStage => {
                    rp += cp;
                    rq += cq;
                }
                RelaxIn::Slow => {
                    rp += -gam * (ps - pr);
                    rq += -gq * qs;
                }
            }
            let (mut uu, mut pp) = (un, pn);
            for _ in 0..mk {
                uu += tau * (-w * pp);
                pp = (pp + tau * (w * uu - (1.0 - th) * c * pp + rp)) / (1.0 + th * tau * c);
            }
            us = uu;
            ps = pp;
            qs = qn + dk * rq;
        }
        u = us;
        p = ps;
        q = qs;
    }
    (u, p, q)
}

#[test]
fn planned_frozen_first() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_frozen_first");
    let input = planned_frozen_first_case(&dir, "frozen_first");
    let (pj, got) = run_planned(&input);
    let body = &pj["schedule"]["split_explicit"];
    assert_eq!(body["frozen_first"], json!(["rel"]), "{}", pj["schedule"]);
    let want = frozen_first_scheme(RelaxIn::FirstStage);
    let worst = worst_of(&got, want);
    let every = frozen_first_scheme(RelaxIn::EveryStage);
    let d_every = (every.0 - want.0)
        .abs()
        .max((every.1 - want.1).abs())
        .max((every.2 - want.2).abs());
    eprintln!(
        "planned frozen_first: max rel diff {worst:e}; adding it to every stage moves the state by {d_every:e}"
    );
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(d_every > 1e-3, "{d_every:e}");
}

/// The scheme's other two placements, run with the same operator listed
/// in `frozen` and in `slow`, which validates the scheme written out.
#[test]
fn planned_frozen_first_against_frozen_and_slow() {
    for (mode, at) in [("frozen", RelaxIn::EveryStage), ("slow", RelaxIn::Slow)] {
        let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("split_planned_frozen_first_{mode}"));
        let input = planned_frozen_first_case(&dir, mode);
        let (_, got) = run_planned(&input);
        let worst = worst_of(&got, frozen_first_scheme(at));
        assert!(worst <= 1e-12, "{mode}: {worst:e}");
    }
}

#[test]
fn planned_frozen_first_refusals() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("split_planned_frozen_first_refusals");
    let input = planned_frozen_first_case(&dir, "frozen_first");
    let rc: serde_json::Value = serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    // (the node's other key and its value, the frozen_first list, the code,
    // the pointer, and a fragment of the message)
    let cases = [
        (
            None,
            json!(["rel", "s"]),
            "split_explicit_invalid",
            "/split_explicit/frozen_first/1",
            "both frozen_first and slow",
        ),
        (
            None,
            json!(["rel", "fu"]),
            "split_explicit_invalid",
            "/split_explicit/frozen_first/1",
            "both frozen_first and fast",
        ),
        (
            Some(("frozen", json!(["rel"]))),
            json!(["rel"]),
            "split_explicit_invalid",
            "/split_explicit/frozen_first/0",
            "both frozen_first and frozen",
        ),
        (
            Some(("scalar", json!(["s"]))),
            json!(["rel", "s"]),
            "split_explicit_invalid",
            "/split_explicit/frozen_first/1",
            "both frozen_first and scalar",
        ),
        (
            Some(("finish_last", json!(["rel"]))),
            json!(["rel"]),
            "split_explicit_invalid",
            "/split_explicit/frozen_first/0",
            "both frozen_first and finish_last",
        ),
        (
            Some(("implicit_after", json!([{"op": "rel", "after": "fp"}]))),
            json!(["rel"]),
            "split_explicit_invalid",
            "/split_explicit/frozen_first/0",
            "both frozen_first and implicit_after",
        ),
        // operatorRefs are unique items, so the schema refuses a repeat.
        (
            None,
            json!(["rel", "rel"]),
            "run_config_invalid",
            "frozen_first",
            "does not validate",
        ),
        (
            None,
            json!(["nope"]),
            "operator_undefined",
            "/split_explicit/frozen_first/0",
            "nope",
        ),
    ];
    for (other, first, code, at, msg) in cases {
        let mut rc = rc.clone();
        if let Some((key, value)) = &other {
            rc["schedule"]["split_explicit"][key] = value.clone();
            if *key == "scalar" {
                rc["schedule"]["split_explicit"]["slow"] = json!(["b"]);
            }
        }
        rc["schedule"]["split_explicit"]["frozen_first"] = first.clone();
        std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
        let Err(e) = plan(&input, &Options::default(), &AstDiffBands) else {
            panic!("frozen_first {first} with {other:?} is refused");
        };
        let err = e.to_string();
        assert!(
            err.contains(code) && err.contains(at) && err.contains(msg),
            "{other:?} {first}: {err}"
        );
    }
}

#[test]
fn planned_frozen_first_refuses_an_operator_with_held_inputs_elsewhere() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_frozen_first_held");
    let input = planned_frozen_first_case(&dir, "frozen_first");
    let mut rc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    let split = rc["schedule"].take();
    let leaf = json!({"leaf": "rel", "alg": "ForwardEuler", "dt": "step"});
    rc["schedule"] = json!({"sequence": [&split, &leaf]});
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(&input, &Options::default(), &AstDiffBands).unwrap();

    // The relaxation operator now reads B.f, owned by b and held in the
    // regular leaf. The split node cannot reuse that held version of rel.
    let model_path = dir.join("model.esm");
    let mut model: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    model["models"]["R"]["equations"][1]["rhs"]["args"][1] = json!("B.f");
    std::fs::write(model_path, serde_json::to_vec(&model).unwrap()).unwrap();

    for (split_index, sequence) in [[&split, &leaf], [&leaf, &split]].into_iter().enumerate() {
        rc["schedule"]["sequence"] = json!(sequence);
        std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
        let Err(e) = plan(&input, &Options::default(), &AstDiffBands) else {
            panic!("frozen_first cannot reuse an operator with held inputs");
        };
        let err = e.to_string();
        let at = format!("/schedule/sequence/{split_index}/split_explicit/frozen_first/0");
        assert!(
            err.contains("split_explicit_invalid")
                && err.contains(&at)
                && err.contains("frozen_first operator rel has held inputs in another node"),
            "{err}"
        );
    }
}

/// D186: the runtime refuses the same overlaps when handed a plan that
/// bypasses the planner.
#[test]
fn planned_frozen_first_runtime_refusals() {
    use earthsci_integrator::planned::load_plan;
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("split_planned_frozen_first_runtime_refusals");
    let input = planned_frozen_first_case(&dir, "frozen_first");
    let p = plan(&input, &Options::default(), &AstDiffBands).unwrap();
    p.write(&dir).unwrap();
    let plan_path = dir.join("plan.json");
    let pj: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&plan_path).unwrap()).unwrap();
    for (first, msg) in [
        (json!(["rel", "s"]), "both frozen_first and slow"),
        (json!(["rel", "rel"]), "twice"),
    ] {
        let mut pj = pj.clone();
        pj["schedule"]["split_explicit"]["frozen_first"] = first;
        std::fs::write(&plan_path, serde_json::to_vec(&pj).unwrap()).unwrap();
        let err = match load_plan::<f64>(&dir).and_then(|lp| {
            RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).map(|_| ())
        }) {
            Err(e) => e.to_string(),
            Ok(()) => panic!("a plan with frozen_first {msg} is refused"),
        };
        assert!(err.contains(msg), "{err}");
    }
}

/// D197: a model whose fast `u` reads a held observed `H.m = β q` of the
/// slow scalar `q`, `du/dt = -w p + m`, with `H.m` in `hold` and, when
/// `first`, in `hold_first`: held at the first stage's predictor `y^n` and
/// read as zero in the later stages. WRF's `advance_mu_t` adds
/// `c1h mu_tend` to every substep's vertical mass flux, and `mu_tend`
/// carries the column mass's lateral relaxation in RK stage 1 only.
fn planned_hold_first_case(dir: &std::path::Path, first: bool) -> std::path::PathBuf {
    let (w, c, k, g, s0, beta) = (3.0, 0.7, 0.4, 0.25, 2.0, 1.5);
    let (dt, steps) = (0.1, 6usize);
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let dx = |name: &str| json!({"op":"D","args":[name],"wrt":"t"});
    let var = |d: f64| json!({"type":"unknown","default":d});
    let mul = |x: serde_json::Value, y: serde_json::Value| json!({"op":"*","args":[x,y]});
    let add = |x: serde_json::Value, y: serde_json::Value| json!({"op":"+","args":[x,y]});
    let sub = |x: serde_json::Value, y: serde_json::Value| json!({"op":"-","args":[x,y]});
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"split-hold-first"},
        "solver":{"time_span":{"start":0,"end":dt * steps as f64}},
        "models":{
            "Fu":{"variables":{"u":var(1.0)},"equations":[
                {"lhs":dx("u"),"rhs":add(mul(json!(-w), json!("Fp.p")), json!("H.m"))}]},
            "Fp":{"variables":{"p":var(0.5),"pt":{"type":"unknown"}},"equations":[
                {"lhs":dx("p"),"rhs":json!("pt")},
                {"lhs":"pt","rhs":json!("A.g")}]},
            "A":{"variables":{"g":{"type":"unknown"}},"equations":[
                {"lhs":"g","rhs":sub(mul(json!(w), json!("Fu.u")), mul(json!(c), json!("Fp.p")))}]},
            "H":{"variables":{"m":{"type":"unknown"}},"equations":[{"lhs":"m","rhs":mul(json!(beta), json!("S.q"))}]},
            "S":{"variables":{"q":var(0.05),"qt":{"type":"unknown"}},"equations":[
                {"lhs":dx("q"),"rhs":json!("qt")},
                {"lhs":"qt","rhs":sub(add(mul(json!(-k), json!("q")), mul(json!(g), json!("Fp.p"))), json!(s0))}]}
        }
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let mut body = json!({"slow":["s"],"fast":["fu","fp"],"alg":"WRF_RK3","substeps":4,
        "fast_alg":{"forward_backward":{"vertical":"implicit","epssm":0.1}},
        "hold":["H.m"]});
    if first {
        body["hold_first"] = json!(["H.m"]);
    }
    let rc = json!({"esm_integrator":"0.1.0","model":"model.esm",
        "operators":{"fu":{"select":{"components":"Fu"}},"fp":{"select":{"components":"A"}},
                     "s":{"select":{"components":"S"}}},
        "inline":["Fp","S"],
        "step":{"dt":dt},
        "schedule":{"split_explicit": body}});
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    input
}

/// [`planned_hold_first_case`]'s scheme written out on the scalars: `m` is
/// `β q*` at each stage's predictor, or with `first` only in the first
/// stage (where `q* = q^n`) and zero in the other two.
fn hold_first_scheme(first: bool) -> (f64, f64, f64) {
    let (w, c, k, g, s0, beta) = (3.0, 0.7, 0.4, 0.25, 2.0, 1.5);
    let (dt, ns, epssm, steps) = (0.1, 4usize, 0.1, 6usize);
    let th = 0.5 * (1.0 + epssm);
    let (mut u, mut p, mut q) = (1.0f64, 0.5f64, 0.05f64);
    for _ in 0..steps {
        let (un, pn, qn) = (u, p, q);
        let (mut ps, mut qs) = (pn, qn);
        let mut us = un;
        let dts = dt / ns as f64;
        for (stage, (dk, mk, tau)) in [
            (dt / 3.0, 1, dt / 3.0),
            (0.5 * dt, ns / 2, dts),
            (dt, ns, dts),
        ]
        .into_iter()
        .enumerate()
        {
            let rq = -k * qs + g * ps - s0;
            let m = if first && stage > 0 { 0.0 } else { beta * qs };
            let (mut uu, mut pp) = (un, pn);
            for _ in 0..mk {
                uu += tau * (-w * pp + m);
                pp = (pp + tau * (w * uu - (1.0 - th) * c * pp)) / (1.0 + th * tau * c);
            }
            us = uu;
            ps = pp;
            qs = qn + dk * rq;
        }
        u = us;
        p = ps;
        q = qs;
    }
    (u, p, q)
}

#[test]
fn planned_hold_first() {
    for (first, nested) in [(false, false), (true, false), (true, true)] {
        let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("split_planned_hold_first_{first}_{nested}"));
        let input = planned_hold_first_case(&dir, first);
        if nested {
            let mut config: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
            config["schedule"] = json!({
                "id": "outer", "subcycle": config["schedule"].take(), "n": 1
            });
            std::fs::write(&input, serde_json::to_vec(&config).unwrap()).unwrap();
        }
        let (pj, got) = run_planned(&input);
        let schedule = if nested {
            &pj["schedule"]["subcycle"]
        } else {
            &pj["schedule"]
        };
        let body = &schedule["split_explicit"];
        if first {
            assert_eq!(body["hold_first"], json!(["H.m"]), "{}", pj["schedule"]);
        }
        let worst = worst_of(&got, hold_first_scheme(first));
        let other = hold_first_scheme(!first);
        let d = worst_of(&got, other);
        eprintln!(
            "planned hold_first = {first}: max rel diff {worst:e}; from the other scheme {d:e}"
        );
        assert!(worst <= 1e-12, "{first}: {worst:e}");
        assert!(d > 1e-4, "{first}: {d:e}");
        if nested {
            let lp = earthsci_integrator::planned::load_plan::<f64>(&dir).unwrap();
            let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
            let u0 = spec.u0();
            let p = &spec.problem.p;
            let forward = spec.forward_with_history(&u0, p).unwrap();
            let replay = spec.replay(&u0, p, &forward.tape).unwrap();
            assert_eq!(replay.outputs, forward.outputs);
        }
    }
}

#[test]
fn hold_first_refuses_legacy_operator_with_held_inputs() {
    use earthsci_integrator::schedule::{Needs, Schedule};
    use earthsci_integrator::Error;
    use std::sync::Mutex;

    // A custom operator written for the original hold interface.
    #[derive(Default)]
    struct LegacyFast(Mutex<f64>);

    impl Operator<f64> for LegacyFast {
        fn name(&self) -> &str {
            "fast"
        }
        fn structure(&self) -> Structure {
            Structure::Dense
        }
        fn depends_on_t(&self) -> bool {
            false
        }
        fn linear_in_u(&self) -> bool {
            true
        }
        fn writes(&self) -> Vec<usize> {
            vec![0]
        }
        fn holds(&self) -> bool {
            true
        }
        fn hold(&self, u: &[f64], _p: &[f64], _t: f64) {
            *self.0.lock().unwrap() = u[1];
        }
        fn rhs(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64) {
            out[0] += *self.0.lock().unwrap();
        }
        fn jvp_u(&self, _out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, _v: &[f64]) {}
        fn vjp_u(&self, _out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, _w: &[f64]) {}
    }

    let problem = ToyProblem {
        name: "custom_held".into(),
        n: 2,
        param_names: vec![],
        p: vec![],
        u0: vec![1.0, 2.0],
        tspan: (0.0, 1.0),
        variables: vec!["x".into(), "y".into()],
        cells: None,
        operators: vec![
            Arc::new(LegacyFast::default()),
            Arc::new(Lin {
                name: "slow".into(),
                rows: vec![(1, vec![])],
            }),
        ],
        maps: vec![],
        invariants: vec![],
        extents: Default::default(),
        algebraic: Default::default(),
        limits: Default::default(),
        abstols: Default::default(),
        switching: Default::default(),
        handed: Default::default(),
        shapes: Default::default(),
        initial_condition: None,
    };
    let mut config = rc(
        json!({"split_explicit": {
            "slow": "slow", "fast": "fast", "alg": "WRF_RK3", "substeps": 2,
            "fast_alg": {"forward_backward": {"vertical": "explicit"}}, "hold": ["M.h"]
        }}),
        1.0,
    );
    let spec = RunSpec::with_problem(problem, &config, (0.0, 1.0), None).unwrap();
    let out = spec.forward(&spec.u0(), &[]).unwrap();
    assert_eq!(out.outputs.last().unwrap().1, [3.0, 2.0]);

    config.schedule["split_explicit"]["hold_first"] = json!(["M.h"]);
    let Err(Error::Config(message)) =
        Schedule::from_value(&config.schedule, &spec.problem, Needs::default())
    else {
        panic!("a custom operator without hold_first support must be refused");
    };
    assert!(message.contains("operator fast has held inputs but does not support hold_first"));
    assert!(
        matches!(config.schedule_node(), Err(Error::Config(message)) if message.contains("Schedule::from_value"))
    );
}

#[test]
fn planned_hold_first_refusals() {
    use earthsci_integrator_planner::astdiff::AstDiffBands;
    use earthsci_integrator_planner::{plan, Options};
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("split_planned_hold_first_refusals");
    let input = planned_hold_first_case(&dir, true);
    let mut rc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    rc["schedule"]["split_explicit"]["hold_first"] = json!(["Fp.pt"]);
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    let Err(e) = plan(&input, &Options::default(), &AstDiffBands) else {
        panic!("a hold_first entry that hold does not name is refused");
    };
    let err = e.to_string();
    assert!(
        err.contains("split_explicit_invalid")
            && err.contains("/split_explicit/hold_first/0")
            && err.contains("which hold does not name"),
        "{err}"
    );
}
