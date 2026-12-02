//! `split_explicit` (spec/run-config.md §4.11, spec/methods.md §17, D173):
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
            algebraic: Default::default(),
            limits: Default::default(),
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
    let fwd = s.forward(u0, &[]).unwrap();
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

/// Planned end to end: a model whose fast part is a damped oscillator in
/// each of three cells (`Fu`: u' = −ω p, `Fp`: p' = ω u − c p, coupled to
/// its own state, so a θ-step) and whose slow part is a tracer that decays
/// and is fed by p (`S`: q' = −k q + g p), planned and run through
/// `split_explicit`, against the scheme written out on the scalars.
#[test]
fn planned_model_matches_the_hand_written_scheme() {
    use earthsci_integrator::planned::load_plan;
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
    plan(&input, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("plan: {e}"));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("load: {e}"));
    let names = lp.problem.variables.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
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
}
