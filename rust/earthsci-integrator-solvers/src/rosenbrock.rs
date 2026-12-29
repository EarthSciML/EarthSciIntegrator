//! Rosenbrock methods (spec/methods.md §4): the transformed form (ROS2,
//! ROS3P, Rodas3, Rodas4, Rodas5P and KPP's Ros2/3/4, Rodas3/4) and
//! Rosenbrock23's ode23s form, with their error estimates.
//!
//! The arithmetic is OrdinaryDiffEqRosenbrock 2.7.5's, term by term, with
//! no fused multiply-adds (D10):
//!
//! **Transformed form** (`src/rosenbrock_perform_step.jl:431-540`, the
//! out-of-place generic step). With `dtC_ij = C_ij / h`, `dtd_i = h·d_i`
//! and `σ = 1/(h·γ)`:
//! - `Ŵ = σI − J(u_n, t_n)`, each diagonal entry `σ − J_ii` rounded once
//!   (the exact negation of OrdinaryDiffEq's `W = J − I/(hγ)`, so solving
//!   `Ŵ k = r` gives OrdinaryDiffEq's `W \ −r` bit for bit);
//! - `U_i = u_n + Σ_{j<i} A_ij k_j`, ascending `j`, each term `A_ij·k_j`;
//! - `r_i = (f(U_i, t_n + c_i h) + dtd_i·f_t) + s_i` with
//!   `s_i = Σ_{j<i} dtC_ij·k_j` summed ascending from zero first. The `f_t`
//!   term is left out when `f_t` is not formed (§4.2) or `d_i = 0`;
//! - `u_{n+1} = u_n + Σ_i b_i k_i` ascending, and `e = Σ_i b̃_i k_i` (in f64);
//! - a stage whose row of `A` and whose `c_i` equal the previous stage's
//!   reuses its `f` value, from the second stage on (§4.1, D264; OrdinaryDiffEq
//!   applies the test from the third stage on). This is KPP's `new_f` for the
//!   KPP tables.
//!
//! **Rosenbrock23** (`src/rosenbrock_perform_step.jl:34-140`, the ode23s
//! step). With `γ = h·d` and `σ = 1/γ`, OrdinaryDiffEq factors
//! `W = J − I/γ` and scales each solve by `−1/γ`; here `M = σI − J = −W`
//! is factored, and each solve is scaled by `σ`, which is the same
//! arithmetic with both signs flipped:
//! - `k_1 = (M⁻¹ (f_0 + γ·f_t))·σ`;
//! - `U_2 = u_n + (h/2)·k_1`, `f_1 = f(U_2, t_n + h/2)`;
//! - `k_2 = (M⁻¹ (f_1 − k_1))·σ + k_1`, `u_{n+1} = u_n + h·k_2`;
//! - `f_2 = f(u_{n+1}, t_n + h)` (the next step's `f_0`, §3.3);
//! - `k_3 = (M⁻¹ (((f_2 − c32·(k_2 − f_1)) − 2·(k_1 − f_0)) + γ·f_t))·σ`,
//!   `e = (h/6)·((k_1 − 2·k_2) + k_3)`.
//!
//! `M = Ŵ/γ` with spec/adjoint.md §4.2's `Ŵ = I − hdJ`, so the step is the
//! spec's; only the rounding follows OrdinaryDiffEq.

// Index loops mirror the elimination and stage formulas.
#![allow(clippy::needless_range_loop)]

use crate::linalg::{
    BandedLu, CellBlockLayout, CellBlockLu, ColumnLayout, LinearSolver, LinsolveKind,
    MatrixStorage, Structure,
};
use crate::scalar::Scalar;
use crate::tableau::{DCoefficients, ErrorEstimate, Family, Form, Tableau};
use crate::{NormFn, RhsFn};
use std::sync::Arc;

/// The step form and its coefficients.
#[derive(Debug, Clone)]
pub enum RosForm {
    /// `A`, `C`, `γ`, `c`, `d`, `b`, `b̃`.
    Transformed {
        a: Vec<Vec<f64>>,
        cmat: Vec<Vec<f64>>,
        gamma: f64,
        c: Vec<f64>,
        d: Vec<f64>,
        b: Vec<f64>,
        btilde: Option<Vec<f64>>,
        /// Stage `i` reuses stage `i−1`'s `f` value.
        reuse_f: Vec<bool>,
    },
    /// Rosenbrock23: `d` and `c32`.
    Ode23s { d: f64, c32: f64 },
}

/// A Rosenbrock method built from its table.
#[derive(Debug, Clone)]
pub struct Rosenbrock {
    pub name: String,
    pub form: RosForm,
    pub stages: usize,
    pub order: u32,
    pub embedded_order: Option<u32>,
    /// The table's `first_same_as_last` (Rosenbrock23).
    pub fsal: bool,
}

/// The `jac(out, u, t)` call as a step sees it: overwrites `out` with `J(u, t)`.
pub type JacFn<'a, T> = dyn FnMut(&mut MatrixStorage<T>, &[T], f64) + 'a;

/// What one Rosenbrock step attempt produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RosOutcome {
    /// `W` is singular; nothing else was computed (spec/methods.md §4.2).
    Singular,
    /// The step was computed; the scaled error when one was asked for.
    Done(Option<f64>),
}

impl Rosenbrock {
    /// Builds the method from a table; fails for non-Rosenbrock tables.
    pub fn from_tableau(t: &Tableau) -> Result<Self, String> {
        if t.family != Family::Rosenbrock {
            return Err(format!("{} is not a Rosenbrock method", t.name));
        }
        let form = match t.form {
            Form::RosenbrockTransformed => {
                let a = t.a.clone().ok_or("missing A")?;
                let cmat = t.c_mat.clone().ok_or("missing C")?;
                let c = t.c.clone().ok_or("missing c")?;
                let d = match &t.d {
                    Some(DCoefficients::Vector(v)) => v.clone(),
                    _ => return Err(format!("{}: d must be a vector", t.name)),
                };
                let b = t.b.clone().ok_or("missing b")?;
                let btilde = match t.error_estimate {
                    ErrorEstimate::Embedded => Some(t.btilde.clone().ok_or("missing btilde")?),
                    ErrorEstimate::None => None,
                    e => return Err(format!("{}: error estimate {e:?}", t.name)),
                };
                let s = t.stages;
                if a.len() != s
                    || cmat.len() != s
                    || c.len() != s
                    || d.len() != s
                    || b.len() != s
                    || btilde.as_ref().is_some_and(|bt| bt.len() != s)
                    || a.iter().chain(&cmat).any(|row| row.len() != s)
                {
                    return Err(format!("{}: coefficient sizes differ from stages", t.name));
                }
                // Stage `i ≥ 1` takes stage `i − 1`'s f value when its time and
                // state are that stage's: `c_i = c_{i−1}` and `A_ij = A_{i−1,j}`
                // for every `j < i` (so `A_{i,i−1} = 0`). Both states are
                // formed by the same operations (`stage_state` skips zero
                // coefficients; stage 0's state is `u_n` itself), so they are
                // equal bit for bit (spec/methods.md §4.1, D264).
                // OrdinaryDiffEqRosenbrock (src/rosenbrock_perform_step.jl:470-474)
                // applies the same test from the third stage on only.
                let reuse_f = (0..s)
                    .map(|i| i >= 1 && c[i] == c[i - 1] && (0..i).all(|j| a[i][j] == a[i - 1][j]))
                    .collect();
                RosForm::Transformed {
                    a,
                    cmat,
                    gamma: t.gamma.ok_or("missing gamma")?,
                    c,
                    d,
                    b,
                    btilde,
                    reuse_f,
                }
            }
            Form::Rosenbrock23 => {
                let d = match &t.d {
                    Some(DCoefficients::Scalar(x)) => *x,
                    _ => return Err(format!("{}: d must be a number", t.name)),
                };
                if t.error_estimate != ErrorEstimate::Rosenbrock23 {
                    return Err(format!("{}: error estimate", t.name));
                }
                RosForm::Ode23s {
                    d,
                    c32: t.c32.ok_or("missing c32")?,
                }
            }
            f => return Err(format!("{}: form {f:?} is not Rosenbrock", t.name)),
        };
        Ok(Rosenbrock {
            name: t.name.clone(),
            form,
            stages: t.stages,
            order: t.order,
            embedded_order: t.embedded_order,
            fsal: t.first_same_as_last,
        })
    }

    /// Whether the method has an error estimate.
    pub fn adaptive(&self) -> bool {
        match &self.form {
            RosForm::Transformed { btilde, .. } => btilde.is_some(),
            RosForm::Ode23s { .. } => true,
        }
    }

    /// Whether some `d_i ≠ 0`, so the step reads `f_t` (spec/methods.md §4.2).
    pub fn uses_ft(&self) -> bool {
        match &self.form {
            RosForm::Transformed { d, .. } => d.iter().any(|&x| x != 0.0),
            RosForm::Ode23s { d, .. } => *d != 0.0,
        }
    }

    /// The `γ` of the step's `W`: the table's `γ`, or Rosenbrock23's `d`.
    pub fn w_gamma(&self) -> f64 {
        match &self.form {
            RosForm::Transformed { gamma, .. } => *gamma,
            RosForm::Ode23s { d, .. } => *d,
        }
    }

    /// The shift `σ = 1/(h·γ)` of `W = σI − J`.
    pub fn shift(&self, h: f64) -> f64 {
        let dtgamma = h * self.w_gamma();
        1.0 / dtgamma
    }

    /// Time of stage `i` (the stage's `f` evaluation).
    pub fn stage_time(&self, i: usize, t: f64, h: f64) -> f64 {
        match &self.form {
            RosForm::Transformed { c, .. } => t + c[i] * h,
            RosForm::Ode23s { .. } => {
                if i == 0 {
                    t
                } else {
                    t + h / 2.0
                }
            }
        }
    }

    /// A workspace for a state of length `n` whose matrices have `structure`.
    pub fn workspace<T: Scalar>(
        &self,
        n: usize,
        structure: Structure,
        linsolve: LinsolveKind,
    ) -> Result<RosWork<T>, String> {
        let lu = LinearSolver::new(linsolve, structure, n)?;
        Ok(self.workspace_with_matrices(n, MatrixStorage::for_solver(structure, n, linsolve), lu))
    }

    /// A workspace for a banded solve with a possibly mixed column layout.
    pub fn banded_workspace<T: Scalar>(&self, layout: Arc<ColumnLayout>) -> RosWork<T> {
        self.workspace_with_matrices(
            layout.n(),
            MatrixStorage::banded(layout.clone()),
            LinearSolver::Banded(BandedLu::with_layout(layout)),
        )
    }

    /// A workspace for `block_lu` on `cell_block` storage (D179).
    pub fn cell_block_workspace<T: Scalar>(
        &self,
        layout: Arc<CellBlockLayout>,
        pivot: bool,
    ) -> RosWork<T> {
        self.workspace_with_matrices(
            layout.n(),
            MatrixStorage::cell_block(layout.clone()),
            LinearSolver::CellBlock(CellBlockLu::new(layout, pivot)),
        )
    }

    /// A workspace for `sparse_block_lu` on mixed-shape cell blocks.
    pub fn sparse_block_workspace<T: Scalar>(&self, layout: Arc<CellBlockLayout>) -> RosWork<T> {
        self.workspace_with_matrices(
            layout.n(),
            MatrixStorage::sparse_cell_block(layout),
            LinearSolver::SparseBlock(crate::linalg::SparseBlockLu::new()),
        )
    }

    /// A workspace for `static_block_lu` (D246): `ncells` blocks of
    /// `pattern` in `block_diagonal` storage over a state of length `n`.
    pub fn static_block_workspace<T: Scalar>(
        &self,
        n: usize,
        ncells: usize,
        pattern: Arc<crate::static_block::StaticBlockPattern>,
    ) -> RosWork<T> {
        assert_eq!(ncells * pattern.size(), n);
        self.workspace_with_matrices(
            n,
            MatrixStorage::static_block(ncells, pattern.clone()),
            LinearSolver::static_block(ncells, pattern),
        )
    }

    fn workspace_with_matrices<T: Scalar>(
        &self,
        n: usize,
        jac: MatrixStorage<T>,
        lu: LinearSolver<T>,
    ) -> RosWork<T> {
        let s = self.stages;
        RosWork {
            y: vec![vec![T::zero(); n]; s],
            k: vec![vec![T::zero(); n]; s],
            fs: vec![T::zero(); n],
            f0: vec![T::zero(); n],
            f1: vec![T::zero(); n],
            r: vec![T::zero(); n],
            ft: vec![T::zero(); n],
            w: (!matches!(jac, MatrixStorage::StaticBlock { .. })).then(|| jac.clone()),
            jac,
            lu,
            spare_lu: Vec::new(),
            unew: vec![T::zero(); n],
            fend: vec![T::zero(); n],
            has_fend: false,
            e: vec![0.0; n],
            nf: 0,
            mass: None,
        }
    }

    /// Forms `J(u_n, t_n)` with `jac` and factors `σI − J` with
    /// `σ = 1/(h·γ)` into `w.lu`. Returns `σ`, or `None` when singular. The
    /// forward step and the adjoint share it, so the adjoint's transposed
    /// solves use the forward factorization bit for bit.
    pub fn factor_w<T: Scalar>(
        &self,
        w: &mut RosWork<T>,
        jac: &mut JacFn<'_, T>,
        un: &[T],
        t: f64,
        h: f64,
    ) -> Option<f64> {
        jac(&mut w.jac, un, t);
        self.factor_formed(w, h)
    }

    /// The transformed form's stage state `U_i = u_n + Σ_{j<i} A_ij k_j`
    /// into `w.y[i]`, `i > 0`, from `w.y[0] = u_n` and the earlier stages'
    /// increments: one phase of [`Rosenbrock::step`], shared with the
    /// lock-step lane kernel ([`crate::ros_lanes`]) so that both compute
    /// it with the same operations.
    pub fn stage_state<T: Scalar>(&self, w: &mut RosWork<T>, i: usize) {
        let RosForm::Transformed { a, .. } = &self.form else {
            unreachable!("a transformed-form phase")
        };
        let (lo, hi) = w.y.split_at_mut(i);
        let yi = &mut hi[0];
        yi.copy_from_slice(&lo[0]);
        for j in 0..i {
            if a[i][j] != 0.0 {
                let coef = T::from_f64(a[i][j]);
                for (y, &kv) in yi.iter_mut().zip(w.k[j].iter()) {
                    *y += coef * kv;
                }
            }
        }
    }

    /// Whether the transformed form's stage `i` evaluates `f` (it does not
    /// when it reuses stage `i − 1`'s value).
    pub fn stage_evaluates(&self, i: usize) -> bool {
        match &self.form {
            RosForm::Transformed { reuse_f, .. } => !reuse_f[i],
            RosForm::Ode23s { .. } => true,
        }
    }

    /// The transformed form's stage solve: with `w.fs` holding stage `i`'s
    /// `f` value, `r_i = (f_i + dtd_i·f_t) + Σ_j dtC_ij k_j` and
    /// `k_i = Ŵ⁻¹ r_i` into `w.k[i]`. One phase of [`Rosenbrock::step`].
    pub fn stage_solve<T: Scalar>(&self, w: &mut RosWork<T>, i: usize, h: f64, has_ft: bool) {
        self.stage_rhs(w, i, h, has_ft);
        w.lu.solve(&mut w.r);
        self.stage_solved(w, i);
    }

    /// [`Rosenbrock::stage_solve`] up to its linear solve: `r_i` into `w.r`.
    pub(crate) fn stage_rhs<T: Scalar>(&self, w: &mut RosWork<T>, i: usize, h: f64, has_ft: bool) {
        let RosForm::Transformed { cmat, d, .. } = &self.form else {
            unreachable!("a transformed-form phase")
        };
        // r_i = (f_i + dtd_i·f_t) + Σ_j dtC_ij k_j.
        w.r.copy_from_slice(&w.fs);
        if has_ft && d[i] != 0.0 {
            let dtd = T::from_f64(h * d[i]);
            for (r, &x) in w.r.iter_mut().zip(w.ft.iter()) {
                *r += dtd * x;
            }
        }
        if (0..i).any(|j| cmat[i][j] != 0.0) {
            let ki = &mut w.k[i];
            ki.iter_mut().for_each(|x| *x = T::zero());
            for j in 0..i {
                if cmat[i][j] != 0.0 {
                    let coef = T::from_f64(cmat[i][j] / h);
                    let (lo, hi) = w.k.split_at_mut(i);
                    for (sv, &kv) in hi[0].iter_mut().zip(lo[j].iter()) {
                        *sv += coef * kv;
                    }
                }
            }
            // M s_i: dropped on an algebraic row (spec/methods.md §14.2).
            if let Some(m) = &w.mass {
                for (sv, &a) in w.k[i].iter_mut().zip(m.iter()) {
                    if a {
                        *sv = T::zero();
                    }
                }
            }
            for (r, &sv) in w.r.iter_mut().zip(w.k[i].iter()) {
                *r += sv;
            }
        }
    }

    /// [`Rosenbrock::stage_solve`] after its linear solve: `k_i` from `w.r`.
    pub(crate) fn stage_solved<T: Scalar>(&self, w: &mut RosWork<T>, i: usize) {
        w.k[i].copy_from_slice(&w.r);
    }

    /// The transformed form's end: `u_{n+1} = u_n + Σ_i b_i k_i` into
    /// `w.unew` and, when `norm` is given and the method has an estimate,
    /// the norm of `e = Σ_i b̃_i k_i`. One phase of [`Rosenbrock::step`].
    pub fn finish<T: Scalar>(
        &self,
        w: &mut RosWork<T>,
        un: &[T],
        norm: Option<&mut NormFn<'_, T>>,
    ) -> RosOutcome {
        let RosForm::Transformed { b, btilde, .. } = &self.form else {
            unreachable!("a transformed-form phase")
        };
        w.unew.copy_from_slice(un);
        for (i, &bi) in b.iter().enumerate() {
            if bi != 0.0 {
                let coef = T::from_f64(bi);
                for (u, &kv) in w.unew.iter_mut().zip(w.k[i].iter()) {
                    *u += coef * kv;
                }
            }
        }
        let (Some(norm), Some(bt)) = (norm, btilde) else {
            return RosOutcome::Done(None);
        };
        w.e.iter_mut().for_each(|v| *v = 0.0);
        for (i, &bti) in bt.iter().enumerate() {
            if bti != 0.0 {
                for (e, &kv) in w.e.iter_mut().zip(w.k[i].iter()) {
                    *e += bti * kv.to_f64();
                }
            }
        }
        RosOutcome::Done(Some(norm(&w.e, un, &w.unew)))
    }

    /// Factors `σI − J` with `σ = 1/(h·γ)` from the Jacobian already in
    /// `w.jac` ([`Rosenbrock::factor_w`] without forming `J`). Returns `σ`,
    /// or `None` when singular.
    pub fn factor_formed<T: Scalar>(&self, w: &mut RosWork<T>, h: f64) -> Option<f64> {
        let sigma = self.shift(h);
        crate::counters::factored();
        w.lu.factor_shifted(&w.jac, w.w.as_mut(), T::from_f64(sigma), w.mass.as_deref())
            .then_some(sigma)
    }

    /// Takes one step of size `h` from `(un, t)`.
    ///
    /// - `f(out, u, t)` overwrites `out` with the leaf's right-hand side,
    ///   `jac` forms `J`, and `ft`, when given, overwrites its output with
    ///   `f_t(u, t)`; it is given only when spec/methods.md §4.2 forms `f_t`.
    /// - `f0`: Rosenbrock23's stored `f(u_n)` (§3.3), if valid.
    /// - `norm(e, u_n, u_{n+1})`: the error norm of §7, when the error is wanted.
    ///
    /// On return `w.unew` is `u_{n+1}`, `w.y` the stage states (`w.y[0] =
    /// u_n`), `w.k` the stage increments, and `w.fend` holds
    /// `f(u_{n+1}, t_n + h)` when `w.has_fend` (Rosenbrock23).
    #[allow(clippy::too_many_arguments)]
    pub fn step<T: Scalar>(
        &self,
        w: &mut RosWork<T>,
        f: &mut RhsFn<'_, T>,
        jac: &mut JacFn<'_, T>,
        ft: Option<&mut RhsFn<'_, T>>,
        un: &[T],
        t: f64,
        h: f64,
        f0: Option<&[T]>,
        norm: Option<&mut NormFn<'_, T>>,
    ) -> RosOutcome {
        self.step_with_end_value(w, f, jac, ft, un, t, h, f0, norm, true)
    }

    /// Like [`Self::step`], with control of Rosenbrock23's endpoint evaluation.
    /// Pass `false` when no later step will reuse the endpoint. An error norm
    /// still requires the evaluation.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_end_value<T: Scalar>(
        &self,
        w: &mut RosWork<T>,
        f: &mut RhsFn<'_, T>,
        jac: &mut JacFn<'_, T>,
        ft: Option<&mut RhsFn<'_, T>>,
        un: &[T],
        t: f64,
        h: f64,
        f0: Option<&[T]>,
        norm: Option<&mut NormFn<'_, T>>,
        end_value: bool,
    ) -> RosOutcome {
        w.has_fend = false;
        if self.factor_w(w, jac, un, t, h).is_none() {
            return RosOutcome::Singular;
        }
        self.step_factored(w, f, ft, un, t, h, f0, norm, end_value)
    }

    /// Like [`Self::step_with_end_value`], with `w.lu` already holding the
    /// factors of `Ŵ = σI − Ĵ` for this step: `σ = 1/(h·γ)` and `Ĵ` the
    /// caller's approximation of `J` (a W-method's, spec/methods.md §18.3,
    /// D273), so `J` is neither formed nor factored here.
    #[allow(clippy::too_many_arguments)]
    pub fn step_factored<T: Scalar>(
        &self,
        w: &mut RosWork<T>,
        f: &mut RhsFn<'_, T>,
        ft: Option<&mut RhsFn<'_, T>>,
        un: &[T],
        t: f64,
        h: f64,
        f0: Option<&[T]>,
        norm: Option<&mut NormFn<'_, T>>,
        end_value: bool,
    ) -> RosOutcome {
        w.has_fend = false;
        let sigma = 1.0 / (h * self.w_gamma());
        let has_ft = match ft {
            Some(ftf) => {
                ftf(&mut w.ft, un, t);
                true
            }
            None => false,
        };
        w.y[0].copy_from_slice(un);
        match &self.form {
            RosForm::Transformed { c, reuse_f, .. } => {
                for i in 0..self.stages {
                    if i > 0 {
                        self.stage_state(w, i);
                    }
                    if !reuse_f[i] {
                        f(&mut w.fs, &w.y[i], t + c[i] * h);
                        w.nf += 1;
                    }
                    self.stage_solve(w, i, h, has_ft);
                }
                self.finish(w, un, norm)
            }
            RosForm::Ode23s { d, c32 } => {
                let sig = T::from_f64(sigma);
                let gam = T::from_f64(h * d);
                match f0 {
                    Some(v) => w.f0.copy_from_slice(v),
                    None => {
                        f(&mut w.f0, un, t);
                        w.nf += 1;
                    }
                }
                // k1 = (M⁻¹ (f0 + γ f_t)) σ.
                w.r.copy_from_slice(&w.f0);
                if has_ft {
                    for (r, &x) in w.r.iter_mut().zip(w.ft.iter()) {
                        *r += gam * x;
                    }
                }
                w.lu.solve(&mut w.r);
                for (k, &x) in w.k[0].iter_mut().zip(w.r.iter()) {
                    *k = x * sig;
                }
                // U2 = u_n + (h/2) k1; f1 = f(U2, t + h/2).
                let dto2 = h / 2.0;
                {
                    let c = T::from_f64(dto2);
                    let (lo, hi) = w.y.split_at_mut(1);
                    for ((y, &u), &k1) in hi[0].iter_mut().zip(lo[0].iter()).zip(w.k[0].iter()) {
                        *y = u + c * k1;
                    }
                }
                f(&mut w.f1, &w.y[1], t + dto2);
                w.nf += 1;
                // k2 = (M⁻¹ (f1 − k1)) σ + k1.
                for ((r, &f1), &k1) in w.r.iter_mut().zip(w.f1.iter()).zip(w.k[0].iter()) {
                    *r = f1 - k1;
                }
                w.lu.solve(&mut w.r);
                {
                    let (lo, hi) = w.k.split_at_mut(1);
                    for ((k2, &x), &k1) in hi[0].iter_mut().zip(w.r.iter()).zip(lo[0].iter()) {
                        *k2 = x * sig + k1;
                    }
                }
                // u_{n+1} = u_n + h k2.
                let hc = T::from_f64(h);
                for ((u, &up), &k2) in w.unew.iter_mut().zip(un.iter()).zip(w.k[1].iter()) {
                    *u = up + hc * k2;
                }
                // f2 = f(u_{n+1}, t + h), the next step's f0 (§3.3) and the
                // error estimate's; not evaluated when neither can use it.
                if !end_value && norm.is_none() {
                    return RosOutcome::Done(None);
                }
                f(&mut w.fend, &w.unew, t + h);
                w.nf += 1;
                w.has_fend = true;
                let Some(norm) = norm else {
                    return RosOutcome::Done(None);
                };
                // k3 = (M⁻¹ (((f2 − c32 (k2 − f1)) − 2 (k1 − f0)) + γ f_t)) σ, with
                // γ = h d, which keeps the estimate third order; OrdinaryDiffEq adds h f_t,
                // which makes it second order when f depends on t (methods.md §4.3, D62).
                let c32 = T::from_f64(*c32);
                let two = T::from_f64(2.0);
                for j in 0..un.len() {
                    let mut v =
                        w.fend[j] - c32 * (w.k[1][j] - w.f1[j]) - two * (w.k[0][j] - w.f0[j]);
                    if has_ft {
                        v += gam * w.ft[j];
                    }
                    w.r[j] = v;
                }
                w.lu.solve(&mut w.r);
                let dto6 = T::from_f64(h / 6.0);
                for j in 0..un.len() {
                    let k3 = w.r[j] * sig;
                    let ej = dto6 * (w.k[0][j] - two * w.k[1][j] + k3);
                    w.e[j] = ej.to_f64();
                }
                RosOutcome::Done(Some(norm(&w.e, un, &w.unew)))
            }
        }
    }
}

/// Workspace and outputs of a Rosenbrock step.
#[derive(Debug, Clone)]
pub struct RosWork<T> {
    /// An index-1 DAE's algebraic rows (spec/methods.md §14.2), else `None`.
    pub mass: Option<Vec<bool>>,
    /// Stage states `U_i`; `y[0] = u_n`.
    pub y: Vec<Vec<T>>,
    /// Stage increments `k_i`.
    pub k: Vec<Vec<T>>,
    /// The current stage's `f` value.
    fs: Vec<T>,
    /// Rosenbrock23's `f_0` and `f_1`.
    f0: Vec<T>,
    f1: Vec<T>,
    /// Right-hand side of the current solve.
    pub(crate) r: Vec<T>,
    /// `f_t(u_n, t_n)`, when formed.
    ft: Vec<T>,
    /// `J(u_n, t_n)`.
    pub jac: MatrixStorage<T>,
    /// `σI − J`.
    w: Option<MatrixStorage<T>>,
    /// Its factorization.
    pub lu: LinearSolver<T>,
    // Holds at most one solver. Keep its slot allocated only when pairing steps.
    spare_lu: Vec<LinearSolver<T>>,
    /// `u_{n+1}`.
    pub unew: Vec<T>,
    /// `f(u_{n+1}, t_n + h)`, valid when `has_fend`.
    pub fend: Vec<T>,
    pub has_fend: bool,
    e: Vec<f64>,
    /// Right-hand-side evaluations made, cumulative.
    pub nf: usize,
}

impl<T: Scalar> RosWork<T> {
    /// Move this step's factors out, keeping compatible storage for the next step.
    pub fn take_trial_factors(&mut self) -> LinearSolver<T> {
        let spare = self.spare_lu.pop().unwrap_or_else(|| self.lu.empty_like());
        std::mem::replace(&mut self.lu, spare)
    }

    /// Install the paired step's factors and keep one spare solver for the next pair.
    pub fn reuse_trial_factors(&mut self, lu: LinearSolver<T>) {
        self.spare_lu.clear();
        self.spare_lu.push(std::mem::replace(&mut self.lu, lu));
    }
}

impl<T> RosWork<T> {
    /// Stage `i`'s `f` output buffer and its state `U_i`, for a caller that
    /// evaluates the stage's right-hand side itself (the lock-step lane
    /// kernel, [`crate::ros_lanes`]); then [`Rosenbrock::stage_solve`].
    pub fn stage_rhs_io(&mut self, i: usize) -> (&mut [T], &[T]) {
        (&mut self.fs, &self.y[i])
    }

    /// The `f_t(u_n, t_n)` buffer, for a caller that forms it itself.
    pub fn ft_mut(&mut self) -> &mut [T] {
        &mut self.ft
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tableau::all_tableaus;

    // forced_decay: u' = −2u + sin 3t.
    fn forced(out: &mut [f64], u: &[f64], t: f64) {
        out[0] = -2.0 * u[0] + (3.0 * t).sin();
    }
    fn forced_jac(m: &mut MatrixStorage<f64>, _u: &[f64], _t: f64) {
        m.data_mut()[0] = -2.0;
    }
    fn forced_ft(out: &mut [f64], _u: &[f64], t: f64) {
        out[0] = 3.0 * (3.0 * t).cos();
    }
    fn exact(t: f64) -> f64 {
        let (k, w) = (2.0f64, 3.0f64);
        let a = |t: f64| (k * (w * t).sin() - w * (w * t).cos()) / (k * k + w * w);
        (1.0 - a(0.0)) * (-k * t).exp() + a(t)
    }

    #[test]
    fn paired_steps_recycle_the_workspace_solver() {
        let m = Rosenbrock::from_tableau(crate::tableau::tableau("ROS2").unwrap()).unwrap();
        let mut w = m
            .workspace(1, Structure::Dense, LinsolveKind::DenseLu)
            .unwrap();
        let mut matrix = MatrixStorage::zeros(Structure::Dense, 1);
        matrix.add(0, 0, 2.0);
        assert!(w.lu.factor(&matrix));
        let first = w.take_trial_factors();

        matrix.add(0, 0, 2.0);
        assert!(w.lu.factor(&matrix));
        w.reuse_trial_factors(first);
        let mut rhs = [4.0];
        w.lu.solve(&mut rhs);
        assert_eq!(rhs, [2.0]);

        let first = w.take_trial_factors();
        let mut rhs = [4.0];
        w.lu.solve(&mut rhs);
        assert_eq!(rhs, [1.0]);
        let mut rhs = [4.0];
        first.solve(&mut rhs);
        assert_eq!(rhs, [2.0]);
    }

    #[test]
    fn rosenbrock23_step_keeps_its_endpoint_by_default() {
        let m = Rosenbrock {
            name: "Rosenbrock23".into(),
            form: RosForm::Ode23s {
                d: 1.0 / (2.0 + 2.0_f64.sqrt()),
                c32: 6.0 + 2.0_f64.sqrt(),
            },
            stages: 3,
            order: 2,
            embedded_order: Some(3),
            fsal: true,
        };
        let mut w = m
            .workspace(1, Structure::Dense, LinsolveKind::DenseLu)
            .unwrap();
        let u = [1.0];
        let out = m.step(
            &mut w,
            &mut forced,
            &mut forced_jac,
            Some(&mut forced_ft),
            &u,
            0.0,
            0.125,
            None,
            None,
        );
        assert_eq!(out, RosOutcome::Done(None));
        assert!(w.has_fend);
        assert_eq!(w.nf, 3);
        let expected = w.unew[0].to_bits();

        w.nf = 0;
        let out = m.step_with_end_value(
            &mut w,
            &mut forced,
            &mut forced_jac,
            Some(&mut forced_ft),
            &u,
            0.0,
            0.125,
            None,
            None,
            false,
        );
        assert_eq!(out, RosOutcome::Done(None));
        assert!(!w.has_fend);
        assert_eq!(w.nf, 2);
        assert_eq!(w.unew[0].to_bits(), expected);
    }

    fn run(m: &Rosenbrock, h: f64) -> f64 {
        let mut w = m
            .workspace::<f64>(1, Structure::Dense, LinsolveKind::DenseLu)
            .unwrap();
        let mut u = vec![1.0];
        let n = (2.0 / h).round() as usize;
        let mut cache: Option<Vec<f64>> = None;
        for i in 0..n {
            let t = i as f64 * h;
            let o = m.step(
                &mut w,
                &mut forced,
                &mut forced_jac,
                Some(&mut forced_ft),
                &u,
                t,
                h,
                cache.as_deref(),
                None,
            );
            assert_eq!(o, RosOutcome::Done(None));
            u.copy_from_slice(&w.unew);
            cache = w.has_fend.then(|| w.fend.clone());
        }
        (u[0] - exact(2.0)).abs()
    }

    #[test]
    fn every_rosenbrock_method_shows_its_order() {
        for t in all_tableaus().filter(|t| t.family == Family::Rosenbrock) {
            let m = Rosenbrock::from_tableau(t).unwrap();
            let (h1, h2) = if m.order == 2 {
                (0.01, 0.005)
            } else {
                (0.04, 0.02)
            };
            let e1 = run(&m, h1);
            let e2 = run(&m, h2);
            let p = (e1 / e2).log2();
            assert!(
                (p - m.order as f64).abs() < 0.3 || p > m.order as f64,
                "{}: observed {p}, expected {}",
                m.name,
                m.order
            );
        }
    }

    /// The reuse rule (spec/methods.md §4.1, D264) on every Rosenbrock
    /// method in the table: a stage reuses an evaluation exactly when its
    /// time and stage state equal an earlier stage's, and that earlier stage
    /// is always the previous one, so one held f value suffices.
    #[test]
    fn reuse_rule_is_equal_stage_state_and_time() {
        let mut gains = Vec::new();
        for t in all_tableaus().filter(|t| t.family == Family::Rosenbrock) {
            let m = Rosenbrock::from_tableau(t).unwrap();
            let RosForm::Transformed { a, c, reuse_f, .. } = &m.form else {
                continue;
            };
            let s = m.stages;
            // Stage i's state is u_n + Σ_{j<i} A_ij k_j: rows padded with zeros.
            let row = |i: usize| {
                (0..s)
                    .map(|j| if j < i { a[i][j] } else { 0.0 })
                    .collect::<Vec<_>>()
            };
            for i in 0..s {
                let equal: Vec<usize> = (0..i)
                    .filter(|&e| c[i] == c[e] && row(i) == row(e))
                    .collect();
                assert_eq!(reuse_f[i], !equal.is_empty(), "{} stage {i}", t.name);
                if reuse_f[i] {
                    assert_eq!(equal, [i - 1], "{} stage {i}", t.name);
                    gains.push(format!("{} {i}", t.name));
                }
            }
            // KPP's `new_f` is the same rule.
            if let Some(kpp) = &t.kpp {
                let new_f: Vec<bool> = reuse_f.iter().map(|r| !r).collect();
                assert_eq!(new_f, kpp.new_f, "{}", t.name);
            }
        }
        gains.sort();
        assert_eq!(
            gains,
            [
                "KPP_Rodas3 1",
                "KPP_Ros3 2",
                "KPP_Ros4 3",
                "ROS3P 2",
                "Rodas3 1"
            ]
        );
    }

    #[test]
    fn error_estimates_scale() {
        for t in all_tableaus().filter(|t| t.family == Family::Rosenbrock) {
            let m = Rosenbrock::from_tableau(t).unwrap();
            let mut w = m
                .workspace::<f64>(1, Structure::Dense, LinsolveKind::DenseLu)
                .unwrap();
            let mut est = |h: f64| {
                let mut norm = |e: &[f64], _a: &[f64], _b: &[f64]| -> f64 { e[0].abs() };
                match m.step(
                    &mut w,
                    &mut forced,
                    &mut forced_jac,
                    Some(&mut forced_ft),
                    &[1.0],
                    0.3,
                    h,
                    None,
                    Some(&mut norm),
                ) {
                    RosOutcome::Done(Some(e)) => e,
                    o => panic!("{o:?}"),
                }
            };
            let e1 = est(0.02);
            let e2 = est(0.01);
            let ratio = (e1 / e2).log2();
            // The local error estimate of an order-p method is O(h^(p+1)),
            // Rosenbrock23's included on this non-autonomous problem because
            // its third stage adds h·d·f_t (spec/methods.md §4.3); with
            // OrdinaryDiffEq's h·f_t it would be O(h²).
            let eo = m.order.min(m.embedded_order.unwrap()) as f64 + 1.0;
            assert!(
                ratio > eo - 0.7,
                "{}: estimate order {ratio}, expected ~{eo}",
                m.name
            );
        }
    }

    #[test]
    fn singular_w_is_reported() {
        let m = Rosenbrock::from_tableau(crate::tableau::tableau("Rodas4").unwrap()).unwrap();
        let mut w = m
            .workspace::<f64>(1, Structure::Dense, LinsolveKind::DenseLu)
            .unwrap();
        // J = 1/(hγ) makes σ − J = 0.
        let h = 0.1;
        let mut jac = |mm: &mut MatrixStorage<f64>, _u: &[f64], _t: f64| {
            mm.data_mut()[0] = 1.0 / (h * 0.25);
        };
        let mut f = |o: &mut [f64], u: &[f64], _t: f64| o[0] = u[0];
        let o = m.step(&mut w, &mut f, &mut jac, None, &[1.0], 0.0, h, None, None);
        assert_eq!(o, RosOutcome::Singular);
        assert_eq!(w.nf, 0);
    }
}
