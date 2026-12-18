//! Implicit methods (spec/methods.md §5–§6): SDIRK and ESDIRK
//! (BackwardEuler, TRBDF2, SDIRK2, Kvaerno3, Kvaerno4), the θ-method and
//! IMEX Euler, with the modified Newton iteration of §5.2 and their error
//! estimates (§5.5).
//!
//! **Stage equations** (§5.1), unknown `z_i = h K_i`:
//! `τ_i = u_n + Σ_{j<i} a_ij z_j` (ascending `j`, zero coefficients skipped,
//! each term `a_ij·z_j`), `z_i = h f(τ_i + γ z_i, t_n + c_i h)`,
//! `u_{n+1} = u_n + Σ_i b_i z_i`. An explicit first stage is `z_1 = h·f(u_n, t_n)`,
//! evaluated (not reused from the previous step's `z_s/h`).
//!
//! **Newton** (§5.2; OrdinaryDiffEqNonlinearSolve 2.9.9 `src/nlsolve.jl:105-247`,
//! `src/newton.jl:708-756`, `:874-894`). `J` is formed at `(u_n, t_n)` once per
//! attempt and `M = σI − J`, `σ = 1/(hγ)`, factored once (§5.3); `M` is the
//! exact negation of OrdinaryDiffEq's stored `W = J − I/(hγ)`. One iteration:
//! - `ustep = τ + γ·z` (the stage state at the current iterate);
//! - `r = (h·f(ustep, t_s) − z)·σ`, OrdinaryDiffEq's `_compute_rhs`;
//! - `Δz = M⁻¹ r`, which is exactly `−(W \ r)`, so `z ← z + Δz` equals
//!   OrdinaryDiffEq's `z .- dz` bit for bit;
//! - `δ = ‖Δz‖` in §7's norm scaled with `max(|u_n|, |ustep|)`.
//!
//! The convergence test follows `nlsolve!` exactly, which §5.2 step 5 misreads
//! (both points agreed with the Julia implementation, for the spec PR):
//! - `θ_1 = θ_prev`; for `m > 1`, `θ_m = max(0.3 θ_prev, δ_m/δ_{m−1})`, and
//!   `θ_prev ← θ_m`. `η = θ/(1 − θ)` on every iteration, including the first
//!   (the `η_old`-based initial `η` is overwritten before it is used, so `η_old`
//!   has no effect).
//! - The `η δ < κ` test is skipped on the first iteration of a fixed-step
//!   solve (`check_η_convergence`, `:224-235`), so there iteration 1 converges
//!   only when `δ_1 < 1e-5`.
//! - `θ_prev` is 1 at the start of every step attempt and carries across the
//!   stages of that attempt. OrdinaryDiffEq carries it across steps (resetting
//!   it after a rejection), which the tape cannot reproduce on replay; this
//!   keeps the step a function of `(u_n, h)` (§5.3).
//! - At the floating-point limit (`|θ − 1| ≤ 100√ε`) and on divergence
//!   (`θ > 2`), the loop stops *before* applying the iteration's `Δz`.
//!
//! **IMEX Euler and the θ-method** (§6) are one-stage instances: the θ-method
//! with `τ = u_n + (h(1−θ))·f(u_n, t_n)` (the term skipped at `θ = 1`), `γ = θ`,
//! the stage at `t_n + h`, `u_{n+1} = τ + θ·z`; IMEX Euler with
//! `τ = u_n + h·f_E(u_n, t_n)`, `γ = 1`, `f_I` at `t_n + h`, `u_{n+1} = τ + z`, and
//! `W` from `J_I`. IMEX Euler's `implicit_solve: "linearized"` is the
//! Rosenbrock–Euler step `(σI − J_I(u_n)) Δ = f_E(u_n) + f_I(u_n)`, `σ = 1/h`,
//! `u_{n+1} = u_n + Δ` (D43).

// Index loops mirror the stage formulas.
#![allow(clippy::needless_range_loop)]

use crate::linalg::{
    BandedLu, BlockLu, CellBlockLayout, CellBlockLu, ColumnLayout, LinearSolver, LinsolveKind,
    MatrixStorage, Structure,
};
use crate::reduction::BlockReduction;
use crate::scalar::Scalar;
use crate::tableau::{ErrorEstimate, Family, Form, Tableau};
use crate::NormFn;
use std::sync::Arc;

/// Which terms of the leaf a right-hand side or Jacobian call sums: all of
/// them, or one part of an IMEX partition (run-config §4.5). Outside IMEX
/// Euler the implicit part is every term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    All,
    Explicit,
    Implicit,
}

/// `f(part, out, u, t)` overwrites `out` with the part's right-hand side.
pub type PartRhsFn<'a, T> = dyn FnMut(Part, &mut [T], &[T], f64) + 'a;
/// `jac(part, out, u, t)` overwrites `out` with the part's Jacobian.
pub type PartJacFn<'a, T> = dyn FnMut(Part, &mut MatrixStorage<T>, &[T], f64) + 'a;

/// The error estimate of an SDIRK method (§5.5).
#[derive(Debug, Clone)]
pub enum SdirkEstimate {
    /// Hosea–Shampine smoothing of `Σ b̃_i z_i`.
    Smoothed(Vec<f64>),
    /// BackwardEuler's divided difference, with its constant `7/12`.
    DividedDifference(f64),
}

/// The step form and its coefficients.
#[derive(Debug, Clone)]
pub enum ImplicitForm {
    Sdirk {
        a: Vec<Vec<f64>>,
        b: Vec<f64>,
        c: Vec<f64>,
        /// The diagonal `a_ii` of every implicit stage.
        gamma: f64,
        explicit_first: bool,
        estimate: SdirkEstimate,
    },
    Theta {
        theta: f64,
        /// `implicit_solve: "linearized"` (D199): one linearly implicit
        /// step, `(I − hθJ(u_n, t_n)) Δ = h f(u_n, t_n)`.
        linearized: bool,
    },
    ImexEuler {
        /// `implicit_solve: "linearized"` (D43).
        linearized: bool,
        /// Whether the leaf has explicit terms.
        has_explicit: bool,
    },
}

/// The relative difference in step size within which a linearized θ-step
/// of a reuse group takes the factorization an earlier step of the group
/// made (D199): rounding in the substeps' end times, not a different step.
pub const REUSE_H_RTOL: f64 = 1e-9;

/// How a Newton solve decides it has converged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NewtonMode {
    /// A fixed-step leaf: no `η` test on the first iteration.
    Fixed,
    /// An adaptive leaf.
    Adaptive,
    /// The frozen-tape replay of a finite-difference check (spec/adjoint.md
    /// §7.2): iterate to roundoff, so the stages are exact well below `ε²`.
    Tight,
}

/// What one step attempt produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImplicitOutcome {
    /// `W` is singular (§4.2, §8.5); nothing else was computed.
    Singular,
    /// A Newton solve failed (§5.2 step 8).
    NewtonFailure,
    /// The step was computed; the scaled error when one was asked for.
    Done(Option<f64>),
}

/// An implicit method built from its table.
#[derive(Debug, Clone)]
pub struct Implicit {
    pub name: String,
    pub form: ImplicitForm,
    pub stages: usize,
    pub order: u32,
    pub embedded_order: Option<u32>,
}

/// OrdinaryDiffEqNonlinearSolve's `NLNewton` defaults (`src/type.jl:185-190`).
const KAPPA: f64 = 0.01;
const MAX_ITERS: usize = 10;
/// The tight mode's limits: an increment norm this small is roundoff.
const TIGHT_ITERS: usize = 100;
const TIGHT_DELTA: f64 = 1e-12;
const TIGHT_STALL: usize = 3;

impl Implicit {
    /// Builds the method from a table. `theta` is the θ-method's leaf option;
    /// `linearized` is the leaf's `implicit_solve: "linearized"` (an IMEX
    /// Euler or θ-method leaf) and `has_explicit` describes an IMEX Euler leaf.
    pub fn from_tableau(
        t: &Tableau,
        theta: Option<f64>,
        linearized: bool,
        has_explicit: bool,
    ) -> Result<Self, String> {
        let form = match (t.family, t.form) {
            (Family::Sdirk, Form::Sdirk) => {
                let a = t.a.clone().ok_or("missing A")?;
                let b = t.b.clone().ok_or("missing b")?;
                let c = t.c.clone().ok_or("missing c")?;
                let s = t.stages;
                if a.len() != s || b.len() != s || c.len() != s || a.iter().any(|r| r.len() != s) {
                    return Err(format!("{}: coefficient sizes differ from stages", t.name));
                }
                let explicit_first = t.explicit_first_stage.unwrap_or(false);
                let gamma = a[s - 1][s - 1];
                for i in 0..s {
                    let want = if i == 0 && explicit_first { 0.0 } else { gamma };
                    if a[i][i] != want || (i + 1..s).any(|j| a[i][j] != 0.0) {
                        return Err(format!(
                            "{}: not a singly diagonally implicit table",
                            t.name
                        ));
                    }
                }
                let estimate = match t.error_estimate {
                    ErrorEstimate::EmbeddedSmoothed => {
                        SdirkEstimate::Smoothed(t.btilde.clone().ok_or("missing btilde")?)
                    }
                    ErrorEstimate::DividedDifference => SdirkEstimate::DividedDifference(
                        t.divided_difference
                            .as_ref()
                            .ok_or("missing divided_difference")?
                            .constant,
                    ),
                    e => return Err(format!("{}: error estimate {e:?}", t.name)),
                };
                ImplicitForm::Sdirk {
                    a,
                    b,
                    c,
                    gamma,
                    explicit_first,
                    estimate,
                }
            }
            (Family::Theta, Form::Theta) => {
                let theta = theta.ok_or("the Theta method needs the leaf option theta")?;
                if !(0.0..=1.0).contains(&theta) {
                    return Err(format!("theta = {theta} is outside [0, 1]"));
                }
                ImplicitForm::Theta { theta, linearized }
            }
            (Family::Imex, Form::ImexEuler) => ImplicitForm::ImexEuler {
                linearized,
                has_explicit,
            },
            (f, fm) => {
                return Err(format!(
                    "{}: {f:?}/{fm:?} is not an implicit method",
                    t.name
                ))
            }
        };
        // The θ-method is second order at θ = 1/2 (its table's note).
        let order = match &form {
            ImplicitForm::Theta {
                theta,
                linearized: false,
            } if *theta == 0.5 => 2,
            _ => t.order,
        };
        Ok(Implicit {
            name: t.name.clone(),
            form,
            stages: t.stages,
            order,
            embedded_order: t.embedded_order,
        })
    }

    /// Backward Euler solved as one linearly implicit step (`implicit_solve:
    /// "linearized"` on a `BackwardEuler` leaf, D166): one Newton iteration
    /// from the step's start state with the Jacobian there and no
    /// convergence test, `(I − hJ(u_n, t_n)) Δ = h f(u_n, t_n)`. It is the
    /// linearized IMEX Euler step with every term implicit, so it is built
    /// as that form; the method keeps its own name.
    pub fn linearized_backward_euler(t: &Tableau) -> Result<Self, String> {
        if t.name != "BackwardEuler" {
            return Err(format!(
                "{}: a linearized step is IMEXEuler's or BackwardEuler's",
                t.name
            ));
        }
        Ok(Implicit {
            name: t.name.clone(),
            form: ImplicitForm::ImexEuler {
                linearized: true,
                has_explicit: false,
            },
            stages: 1,
            order: 1,
            embedded_order: None,
        })
    }

    /// Whether the method has an error estimate.
    pub fn adaptive(&self) -> bool {
        matches!(self.form, ImplicitForm::Sdirk { .. })
    }

    /// Whether this is IMEX Euler.
    pub fn is_imex(&self) -> bool {
        matches!(self.form, ImplicitForm::ImexEuler { .. })
    }

    /// The `γ` of the step's `W = I − hγJ`, or `None` when there is no solve
    /// (the θ-method at θ = 0).
    pub fn w_gamma(&self) -> Option<f64> {
        match &self.form {
            ImplicitForm::Sdirk { gamma, .. } => Some(*gamma),
            ImplicitForm::Theta { theta, .. } => (*theta != 0.0).then_some(*theta),
            ImplicitForm::ImexEuler { .. } => Some(1.0),
        }
    }

    /// The terms `W`'s Jacobian covers.
    pub fn w_part(&self) -> Part {
        if self.is_imex() {
            Part::Implicit
        } else {
            Part::All
        }
    }

    /// A workspace for a state of length `n` whose matrices have `structure`.
    pub fn workspace<T: Scalar>(
        &self,
        n: usize,
        structure: Structure,
        linsolve: LinsolveKind,
    ) -> Result<ImplicitWork<T>, String> {
        if linsolve == LinsolveKind::StaticBlockLu && self.w_gamma().is_none() {
            let lu = LinearSolver::new(LinsolveKind::DenseLu, Structure::Dense, 0)?;
            return Ok(self.workspace_with_matrices(
                n,
                MatrixStorage::zeros(Structure::Dense, 0),
                lu,
            ));
        }
        let lu = LinearSolver::new(linsolve, structure, n)?;
        Ok(self.workspace_with_matrices(n, MatrixStorage::for_solver(structure, n, linsolve), lu))
    }

    /// A workspace for a banded solve with a possibly mixed column layout.
    pub fn banded_workspace<T: Scalar>(&self, layout: Arc<ColumnLayout>) -> ImplicitWork<T> {
        self.workspace_with_matrices(
            layout.n(),
            MatrixStorage::banded(layout.clone()),
            LinearSolver::Banded(BandedLu::with_layout(layout)),
        )
    }

    /// A workspace for `block_lu` with a certified per-block Jacobian pattern.
    pub fn reduced_block_workspace<T: Scalar>(
        &self,
        n: usize,
        pattern: Arc<BlockReduction>,
        pivot: bool,
    ) -> ImplicitWork<T> {
        let width = pattern.size();
        assert_eq!(n % width, 0);
        let ncells = n / width;
        let mut lu = BlockLu::new(ncells, width, pivot);
        lu.set_reduction(pattern.clone());
        self.workspace_with_matrices(
            n,
            MatrixStorage::reduced_block(ncells, pattern),
            LinearSolver::Block(lu),
        )
    }

    /// A workspace for `block_lu` on `cell_block` storage (D179).
    pub fn cell_block_workspace<T: Scalar>(
        &self,
        layout: Arc<CellBlockLayout>,
        pivot: bool,
    ) -> ImplicitWork<T> {
        self.workspace_with_matrices(
            layout.n(),
            MatrixStorage::cell_block(layout.clone()),
            LinearSolver::CellBlock(CellBlockLu::new(layout, pivot)),
        )
    }

    /// A workspace for `sparse_block_lu` on mixed-shape cell blocks.
    pub fn sparse_block_workspace<T: Scalar>(
        &self,
        layout: Arc<CellBlockLayout>,
    ) -> ImplicitWork<T> {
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
    ) -> ImplicitWork<T> {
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
    ) -> ImplicitWork<T> {
        let s = self.stages.max(1);
        let v = || vec![T::zero(); n];
        ImplicitWork {
            y: vec![v(); s.max(2)],
            z: vec![v(); s],
            zc: v(),
            tau: v(),
            fs: v(),
            r: v(),
            ustep: v(),
            e: vec![0.0; n],
            w: (!matches!(jac, MatrixStorage::StaticBlock { .. })).then(|| jac.clone()),
            jac,
            lu,
            unew: v(),
            fend: v(),
            prev_u: v(),
            prev_t: 0.0,
            has_prev: false,
            nf: 0,
            newton_iters: 0,
            newton_solves: 0,
            mass: None,
            keep_stages: true,
            reuse: None,
            factored: None,
        }
    }

    /// Whether a step reads the previous accepted step's start
    /// (`ImplicitWork::prev_u`): BackwardEuler's divided-difference
    /// estimate (§5.5).
    pub fn reads_prev(&self) -> bool {
        matches!(
            &self.form,
            ImplicitForm::Sdirk {
                estimate: SdirkEstimate::DividedDifference(_),
                ..
            }
        )
    }

    /// Forms `J` of `part` at `(u, t)` and factors `M = σI − J` with
    /// `σ = 1/(hγ)` into `w.lu`. Returns `σ`, or `None` when `M` is singular
    /// or the method has no solve. The forward step factors at `(u_n, t_n)`;
    /// the adjoint refactors at each converged stage (spec/adjoint.md §4.3, D42).
    pub fn factor<T: Scalar>(
        &self,
        w: &mut ImplicitWork<T>,
        jac: &mut PartJacFn<'_, T>,
        part: Part,
        u: &[T],
        t: f64,
        h: f64,
    ) -> Option<f64> {
        w.factored = None;
        let sigma = 1.0 / (h * self.w_gamma()?);
        jac(part, &mut w.jac, u, t);
        crate::counters::factored();
        w.lu.factor_shifted(&w.jac, w.w.as_mut(), T::from_f64(sigma), w.mass.as_deref())
            .then_some(sigma)
    }

    /// Takes one step of size `h` from `(un, t)`.
    ///
    /// On return `w.unew` is `u_{n+1}`; `w.y` holds the stage states the
    /// adjoint linearizes at (SDIRK: `Z_i = τ_i + γ z_i`, with `Z_1 = u_n` for
    /// an explicit first stage; θ-method and IMEX Euler: `[u_n, u_{n+1}]`)
    /// and `w.z` the stage unknowns (linearized IMEX Euler: `[Δ]`).
    /// `norm(e, u_a, u_b)` is §7's norm of the error estimate, formed when
    /// `want_err`; `increment_norm` is the same norm of the Newton
    /// increments (§5.2). They are separate so that a caller can tell the
    /// norm the step is accepted or rejected on from the others
    /// (spec/partitioning.md §6.2).
    #[allow(clippy::too_many_arguments)]
    pub fn step<T: Scalar>(
        &self,
        w: &mut ImplicitWork<T>,
        f: &mut PartRhsFn<'_, T>,
        jac: &mut PartJacFn<'_, T>,
        un: &[T],
        t: f64,
        h: f64,
        mode: NewtonMode,
        want_err: bool,
        norm: &mut NormFn<'_, T>,
        increment_norm: &mut NormFn<'_, T>,
    ) -> ImplicitOutcome {
        let n = un.len();
        let hh = T::from_f64(h);
        // θ_prev is 1 at the start of every attempt (see the module docs).
        let mut theta_prev = 1.0f64;
        match &self.form {
            ImplicitForm::Sdirk {
                a,
                b,
                c,
                gamma,
                explicit_first,
                estimate,
            } => {
                let Some(sigma) = self.factor(w, jac, Part::All, un, t, h) else {
                    return ImplicitOutcome::Singular;
                };
                let g = T::from_f64(*gamma);
                let s = self.stages;
                let mut first_implicit = true;
                for i in 0..s {
                    if i == 0 && *explicit_first {
                        // z_1 = h·f(u_n, t_n), evaluated (§5.1).
                        f(Part::All, &mut w.fs, un, t);
                        w.nf += 1;
                        for j in 0..n {
                            w.z[0][j] = hh * w.fs[j];
                        }
                        w.y[0].copy_from_slice(un);
                        continue;
                    }
                    w.tau.copy_from_slice(un);
                    for jj in 0..i {
                        if a[i][jj] != 0.0 {
                            let coef = T::from_f64(a[i][jj]);
                            for j in 0..n {
                                w.tau[j] += coef * w.z[jj][j];
                            }
                        }
                    }
                    // Initial guess: zero for the step's first implicit stage,
                    // else the previous stage's z (§5.2 step 1).
                    if first_implicit {
                        w.zc.iter_mut().for_each(|x| *x = T::zero());
                    } else {
                        let (lo, _) = w.z.split_at(i);
                        w.zc.copy_from_slice(&lo[i - 1]);
                    }
                    first_implicit = false;
                    let ts = t + c[i] * h;
                    if !newton(
                        w,
                        f,
                        Part::All,
                        increment_norm,
                        un,
                        *gamma,
                        sigma,
                        h,
                        ts,
                        mode,
                        &mut theta_prev,
                    ) {
                        return ImplicitOutcome::NewtonFailure;
                    }
                    w.z[i].copy_from_slice(&w.zc);
                    for j in 0..n {
                        w.y[i][j] = w.tau[j] + g * w.zc[j];
                    }
                }
                w.unew.copy_from_slice(un);
                for (i, &bi) in b.iter().enumerate() {
                    if bi != 0.0 {
                        let coef = T::from_f64(bi);
                        for j in 0..n {
                            w.unew[j] += coef * w.z[i][j];
                        }
                    }
                }
                if !want_err {
                    return ImplicitOutcome::Done(None);
                }
                match estimate {
                    SdirkEstimate::Smoothed(bt) => {
                        // e = (I − hγJ)⁻¹ Σ b̃_i z_i = M⁻¹((Σ b̃_i z_i)·σ) (§5.5, D56).
                        w.r.iter_mut().for_each(|x| *x = T::zero());
                        for (i, &bti) in bt.iter().enumerate() {
                            if bti != 0.0 {
                                let coef = T::from_f64(bti);
                                for j in 0..n {
                                    w.r[j] += coef * w.z[i][j];
                                }
                            }
                        }
                        // With a mass mask, e = (M − hγJ)⁻¹ M e_raw (§14.3).
                        if let Some(m) = &w.mass {
                            for (x, &a) in w.r.iter_mut().zip(m.iter()) {
                                if a {
                                    *x = T::zero();
                                }
                            }
                        }
                        let sg = T::from_f64(sigma);
                        w.r.iter_mut().for_each(|x| *x *= sg);
                        w.lu.solve(&mut w.r);
                        for j in 0..n {
                            w.e[j] = w.r[j].to_f64();
                        }
                        ImplicitOutcome::Done(Some(norm(&w.e, un, &w.unew)))
                    }
                    SdirkEstimate::DividedDifference(cc) => {
                        if !w.has_prev {
                            // No previous step in this invocation: E = 1
                            // (§5.5), unless u_{n+1} is not finite, which
                            // rejects like a non-finite estimate (§7).
                            let ok = w.unew.iter().all(|x| x.is_finite());
                            return ImplicitOutcome::Done(Some(if ok { 1.0 } else { f64::NAN }));
                        }
                        // OrdinaryDiffEqSDIRK src/generic_imex_perform_step.jl:2401-2420,
                        // with t + dt for t_{n+1} as OrdinaryDiffEq writes it.
                        let tprev = w.prev_t;
                        let dt1 = h * ((t + h) - tprev);
                        let dt2 = (t - tprev) * ((t + h) - tprev);
                        let rr = cc * (h * h);
                        for j in 0..n {
                            let d1 = (w.unew[j].to_f64() - un[j].to_f64()) / dt1;
                            let d2 = (un[j].to_f64() - w.prev_u[j].to_f64()) / dt2;
                            w.e[j] = rr * (d1 - d2).abs();
                        }
                        ImplicitOutcome::Done(Some(norm(&w.e, un, &w.unew)))
                    }
                }
            }
            ImplicitForm::Theta { theta, linearized } => {
                let th = *theta;
                if th == 0.0 {
                    // Forward Euler: no solve.
                    f(Part::All, &mut w.fs, un, t);
                    w.nf += 1;
                    for j in 0..n {
                        w.unew[j] = un[j] + hh * w.fs[j];
                    }
                    if w.keep_stages {
                        w.y[0].copy_from_slice(un);
                        w.y[1].copy_from_slice(&w.unew);
                    }
                    return ImplicitOutcome::Done(None);
                }
                // D199: a linearized θ-step may reuse the factorization an
                // earlier step of the same reuse group made with the same h.
                // The substeps of a stage have one nominal size, but each is
                // formed as the difference of its end times, so their sizes
                // differ in the last bits: the same h is a relative
                // difference of at most REUSE_H_RTOL.
                let kept = match (w.reuse, w.factored) {
                    (Some(g), Some((fg, hb, s)))
                        if *linearized
                            && fg == g
                            && (h - f64::from_bits(hb)).abs() <= REUSE_H_RTOL * h.abs() =>
                    {
                        Some(s)
                    }
                    _ => None,
                };
                let sigma = match kept {
                    Some(s) => s,
                    None => {
                        let Some(sigma) = self.factor(w, jac, Part::All, un, t, h) else {
                            return ImplicitOutcome::Singular;
                        };
                        if *linearized {
                            w.factored = w.reuse.map(|g| (g, h.to_bits(), sigma));
                        }
                        sigma
                    }
                };
                if *linearized {
                    // (σI − J(u_n)) Δ = f(u_n)/θ, σ = 1/(hθ) (D199): the
                    // θ-step's equation Δ = h((1 − θ) f(u_n) + θ f(u_n + Δ))
                    // with f(u_n + Δ) replaced by f(u_n) + J Δ, everything at
                    // t_n. One right-hand-side call, no convergence test.
                    f(Part::All, &mut w.r, un, t);
                    w.nf += 1;
                    let inv = T::from_f64(1.0 / th);
                    for x in w.r.iter_mut() {
                        *x *= inv;
                    }
                    if let Some(m) = &w.mass {
                        // An algebraic row (spec/methods.md §14.3), whose
                        // W row is −J: 0 = g(u_n) + J Δ.
                        let g = T::from_f64(th);
                        for (x, &a) in w.r.iter_mut().zip(m.iter()) {
                            if a {
                                *x *= g;
                            }
                        }
                    }
                    w.lu.solve(&mut w.r);
                    for j in 0..n {
                        w.unew[j] = un[j] + w.r[j];
                    }
                    w.z[0].copy_from_slice(&w.r);
                    if w.keep_stages {
                        w.y[0].copy_from_slice(un);
                        w.y[1].copy_from_slice(&w.unew);
                    }
                    return ImplicitOutcome::Done(None);
                }
                w.tau.copy_from_slice(un);
                if th != 1.0 {
                    f(Part::All, &mut w.fs, un, t);
                    w.nf += 1;
                    let coef = T::from_f64(h * (1.0 - th));
                    for j in 0..n {
                        w.tau[j] += coef * w.fs[j];
                    }
                }
                w.zc.iter_mut().for_each(|x| *x = T::zero());
                if !newton(
                    w,
                    f,
                    Part::All,
                    increment_norm,
                    un,
                    th,
                    sigma,
                    h,
                    t + h,
                    mode,
                    &mut theta_prev,
                ) {
                    return ImplicitOutcome::NewtonFailure;
                }
                let g = T::from_f64(th);
                for j in 0..n {
                    w.unew[j] = w.tau[j] + g * w.zc[j];
                }
                if w.keep_stages {
                    w.z[0].copy_from_slice(&w.zc);
                    w.y[0].copy_from_slice(un);
                    w.y[1].copy_from_slice(&w.unew);
                }
                ImplicitOutcome::Done(None)
            }
            ImplicitForm::ImexEuler {
                linearized,
                has_explicit,
            } => {
                let Some(sigma) = self.factor(w, jac, Part::Implicit, un, t, h) else {
                    return ImplicitOutcome::Singular;
                };
                if w.keep_stages {
                    w.y[0].copy_from_slice(un);
                }
                if *linearized {
                    // (σI − J_I(u_n)) Δ = f_E(u_n) + f_I(u_n), σ = 1/h (D43),
                    // with each part summed on its own and f_E first, as the
                    // Julia implementation forms it (not the leaf's operator
                    // order, which can interleave the parts).
                    if *has_explicit {
                        f(Part::Explicit, &mut w.r, un, t);
                        f(Part::Implicit, &mut w.fs, un, t);
                        w.nf += 2;
                        for j in 0..n {
                            w.r[j] += w.fs[j];
                        }
                    } else {
                        f(Part::Implicit, &mut w.r, un, t);
                        w.nf += 1;
                    }
                    w.lu.solve(&mut w.r);
                    for j in 0..n {
                        w.unew[j] = un[j] + w.r[j];
                    }
                    if w.keep_stages {
                        w.z[0].copy_from_slice(&w.r);
                        w.y[1].copy_from_slice(&w.unew);
                    }
                    return ImplicitOutcome::Done(None);
                }
                w.tau.copy_from_slice(un);
                if *has_explicit {
                    f(Part::Explicit, &mut w.fs, un, t);
                    w.nf += 1;
                    for j in 0..n {
                        w.tau[j] += hh * w.fs[j];
                    }
                }
                w.zc.iter_mut().for_each(|x| *x = T::zero());
                if !newton(
                    w,
                    f,
                    Part::Implicit,
                    increment_norm,
                    un,
                    1.0,
                    sigma,
                    h,
                    t + h,
                    mode,
                    &mut theta_prev,
                ) {
                    return ImplicitOutcome::NewtonFailure;
                }
                for j in 0..n {
                    w.unew[j] = w.tau[j] + w.zc[j];
                }
                if w.keep_stages {
                    w.z[0].copy_from_slice(&w.zc);
                    w.y[1].copy_from_slice(&w.unew);
                }
                ImplicitOutcome::Done(None)
            }
        }
    }
}

/// One stage's Newton solve (§5.2) of `z = h f(τ + γ z, ts)` from the guess in
/// `w.zc`, with `M = σI − J` factored in `w.lu`. The solution is left in
/// `w.zc`; returns whether it converged.
#[allow(clippy::too_many_arguments)]
fn newton<T: Scalar>(
    w: &mut ImplicitWork<T>,
    f: &mut PartRhsFn<'_, T>,
    part: Part,
    norm: &mut NormFn<'_, T>,
    un: &[T],
    gamma: f64,
    sigma: f64,
    h: f64,
    ts: f64,
    mode: NewtonMode,
    theta_prev: &mut f64,
) -> bool {
    let n = un.len();
    let (g, hh, sg) = (T::from_f64(gamma), T::from_f64(h), T::from_f64(sigma));
    let tight = mode == NewtonMode::Tight;
    let maxiters = if tight { TIGHT_ITERS } else { MAX_ITERS };
    // nlsolve.jl's eps_around_one.
    let fp_limit = 100.0 * f64::EPSILON.sqrt();
    w.newton_solves += 1;
    let mut ndzprev = 1.0f64;
    // The tight mode's smallest increment norm so far, and how many
    // iterations in a row have not gone below it.
    let (mut best, mut stall) = (f64::INFINITY, 0usize);
    for iter in 1..=maxiters {
        for j in 0..n {
            w.ustep[j] = w.tau[j] + g * w.zc[j];
        }
        f(part, &mut w.fs, &w.ustep, ts);
        w.nf += 1;
        w.newton_iters += 1;
        // M z: dropped on an algebraic row (spec/methods.md §14.3).
        for j in 0..n {
            let zj = if w.mass.as_ref().is_some_and(|m| m[j]) {
                T::zero()
            } else {
                w.zc[j]
            };
            w.r[j] = (hh * w.fs[j] - zj) * sg;
        }
        w.lu.solve(&mut w.r);
        for j in 0..n {
            w.e[j] = w.r[j].to_f64();
        }
        let ndz = norm(&w.e, un, &w.ustep);
        if !ndz.is_finite() {
            return false;
        }
        if tight {
            // Iterate to roundoff: every increment is applied; stop when one
            // is below TIGHT_DELTA, or when TIGHT_STALL iterations in a row
            // fail to go below the smallest so far (roundoff wobble). It
            // converged if the smallest was below 1e-6.
            for j in 0..n {
                w.zc[j] += w.r[j];
            }
            if ndz < TIGHT_DELTA {
                return true;
            }
            if ndz < best {
                best = ndz;
                stall = 0;
            } else {
                stall += 1;
                if stall >= TIGHT_STALL {
                    return best < 1e-6;
                }
            }
            continue;
        }
        let theta = if iter > 1 {
            let th = (0.3 * *theta_prev).max(ndz / ndzprev);
            if (th - 1.0).abs() <= fp_limit {
                // The floating-point limit: converged or diverged by δ alone,
                // without applying this iteration's increment.
                return ndz <= 1.0;
            }
            if th > 2.0 {
                return false;
            }
            th
        } else {
            *theta_prev
        };
        *theta_prev = theta;
        for j in 0..n {
            w.zc[j] += w.r[j];
        }
        let eta = theta / (1.0 - theta);
        let check_eta = iter > 1 || mode == NewtonMode::Adaptive;
        if (iter == 1 && ndz < 1e-5) || (check_eta && eta >= 0.0 && eta * ndz < KAPPA) {
            return true;
        }
        ndzprev = ndz;
    }
    tight && best < 1e-6
}

/// Workspace and outputs of an implicit step.
#[derive(Debug, Clone)]
pub struct ImplicitWork<T> {
    /// An index-1 DAE's algebraic rows (spec/methods.md §14.3), else `None`.
    pub mass: Option<Vec<bool>>,
    /// Stage states (see [`Implicit::step`]).
    pub y: Vec<Vec<T>>,
    /// Stage unknowns `z_i`.
    pub z: Vec<Vec<T>>,
    /// The current Newton iterate.
    zc: Vec<T>,
    tau: Vec<T>,
    fs: Vec<T>,
    r: Vec<T>,
    ustep: Vec<T>,
    e: Vec<f64>,
    /// `J` at the last factorization.
    pub jac: MatrixStorage<T>,
    /// `σI − J`.
    w: Option<MatrixStorage<T>>,
    /// Its factorization.
    pub lu: LinearSolver<T>,
    /// `u_{n+1}`.
    pub unew: Vec<T>,
    /// Unused: no implicit method is first same as last.
    pub fend: Vec<T>,
    /// The previous accepted step's start `(u_{n−1}, t_{n−1})` in this
    /// invocation, for BackwardEuler's divided difference (§5.5).
    pub prev_u: Vec<T>,
    pub prev_t: f64,
    pub has_prev: bool,
    /// Right-hand-side evaluations made, cumulative.
    pub nf: usize,
    /// Newton iterations and Newton solves, cumulative (statistics only).
    pub newton_iters: usize,
    pub newton_solves: usize,
    /// Whether a θ-method or IMEX Euler step records its stage states and
    /// unknowns in `y` and `z` (`[u_n, u_{n+1}]` and `[Δ]`), which only
    /// the adjoint's stage data and an integrand read; `true` unless the
    /// caller says otherwise. An SDIRK step always fills them.
    pub keep_stages: bool,
    /// The caller's reuse group for a linearized θ-step (D199): `Some(g)`
    /// lets the step reuse the factorization an earlier step of group `g`
    /// made with the same `h`, instead of forming `J` again.
    pub reuse: Option<u64>,
    /// The group, `h` (its bits) and `σ` of the factorization in `lu`,
    /// when a linearized θ-step of a reuse group made it.
    factored: Option<(u64, u64, f64)>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tableau::{all_tableaus, tableau};

    // forced_decay: u' = −2u + sin 3t.
    fn forced(_p: Part, out: &mut [f64], u: &[f64], t: f64) {
        out[0] = -2.0 * u[0] + (3.0 * t).sin();
    }
    fn forced_jac(_p: Part, m: &mut MatrixStorage<f64>, _u: &[f64], _t: f64) {
        m.data_mut()[0] = -2.0;
    }
    fn exact(t: f64) -> f64 {
        let (k, w) = (2.0f64, 3.0f64);
        let a = |t: f64| (k * (w * t).sin() - w * (w * t).cos()) / (k * k + w * w);
        (1.0 - a(0.0)) * (-k * t).exp() + a(t)
    }
    fn norm(e: &[f64], a: &[f64], b: &[f64]) -> f64 {
        e[0].abs() / (1e-8 + 1e-6 * a[0].abs().max(b[0].abs()))
    }

    fn run(m: &Implicit, h: f64) -> f64 {
        let mut w = m
            .workspace::<f64>(1, Structure::Dense, LinsolveKind::DenseLu)
            .unwrap();
        let mut u = vec![1.0];
        let n = (2.0 / h).round() as usize;
        for i in 0..n {
            let t = i as f64 * h;
            let o = m.step(
                &mut w,
                &mut forced,
                &mut forced_jac,
                &u,
                t,
                h,
                NewtonMode::Fixed,
                false,
                &mut norm,
                &mut { norm },
            );
            assert_eq!(o, ImplicitOutcome::Done(None));
            u.copy_from_slice(&w.unew);
        }
        (u[0] - exact(2.0)).abs()
    }

    #[test]
    fn every_implicit_method_shows_its_order() {
        for t in all_tableaus().filter(|t| matches!(t.family, Family::Sdirk | Family::Imex)) {
            let m = Implicit::from_tableau(t, None, false, false).unwrap();
            let (e1, e2) = (run(&m, 0.02), run(&m, 0.01));
            let p = (e1 / e2).log2();
            assert!(
                p > m.order as f64 - 0.3,
                "{}: observed {p}, expected {}",
                m.name,
                m.order
            );
        }
        for (th, order) in [(0.5, 2.0), (1.0, 1.0), (0.0, 1.0), (0.7, 1.0)] {
            let m =
                Implicit::from_tableau(tableau("Theta").unwrap(), Some(th), false, false).unwrap();
            let p = (run(&m, 0.02) / run(&m, 0.01)).log2();
            assert!((p - order).abs() < 0.2, "theta {th}: observed {p}");
        }
    }

    /// One θ-step of a 2×2 system from `u0`, converged or linearized; the
    /// step and the number of right-hand-side calls it made.
    fn theta_step(
        th: f64,
        linearized: bool,
        f: &mut PartRhsFn<'_, f64>,
        jac: &mut PartJacFn<'_, f64>,
        u0: &[f64],
        h: f64,
    ) -> (Vec<f64>, usize) {
        let m =
            Implicit::from_tableau(tableau("Theta").unwrap(), Some(th), linearized, false).unwrap();
        let mut w = m
            .workspace::<f64>(2, Structure::Dense, LinsolveKind::DenseLu)
            .unwrap();
        let mut nrm = |e: &[f64], _a: &[f64], _b: &[f64]| e[0].abs().max(e[1].abs()) / 1e-10;
        let o = m.step(
            &mut w,
            f,
            jac,
            u0,
            0.0,
            h,
            NewtonMode::Fixed,
            false,
            &mut { nrm },
            &mut nrm,
        );
        assert_eq!(o, ImplicitOutcome::Done(None));
        (w.unew.clone(), w.nf)
    }

    #[test]
    fn linearized_theta_step_is_the_converged_one_for_an_affine_f() {
        // f(u) = A u + b, autonomous and affine: the linearized θ-step (D199)
        // solves the θ-step's equation exactly, with one call.
        let a = [[-3.0, 40.0], [-40.0, -1.0]];
        let b = [0.5, -2.0];
        let mut f = |_p: Part, o: &mut [f64], u: &[f64], _t: f64| {
            for i in 0..2 {
                o[i] = a[i][0] * u[0] + a[i][1] * u[1] + b[i];
            }
        };
        let mut jac = |_p: Part, m: &mut MatrixStorage<f64>, _u: &[f64], _t: f64| {
            // Dense storage is column-major.
            m.data_mut()
                .copy_from_slice(&[a[0][0], a[1][0], a[0][1], a[1][1]]);
        };
        let u0 = [1.0, 0.25];
        for th in [0.55, 1.0] {
            let (lin, nl) = theta_step(th, true, &mut f, &mut jac, &u0, 0.1);
            let (conv, nc) = theta_step(th, false, &mut f, &mut jac, &u0, 0.1);
            assert_eq!(nl, 1);
            assert!(nc >= 2, "theta {th}: the converged step made {nc} calls");
            for i in 0..2 {
                assert!(
                    (lin[i] - conv[i]).abs() <= 1e-13 * conv[i].abs().max(1.0),
                    "theta {th}: {lin:?} against {conv:?}"
                );
            }
            // And it satisfies the θ-step's equation.
            let (mut f0, mut f1) = ([0.0; 2], [0.0; 2]);
            f(Part::All, &mut f0, &u0, 0.0);
            f(Part::All, &mut f1, &lin, 0.1);
            for i in 0..2 {
                let r = lin[i] - u0[i] - 0.1 * ((1.0 - th) * f0[i] + th * f1[i]);
                assert!(r.abs() < 1e-13, "theta {th}: residual {r}");
            }
        }
    }

    #[test]
    fn linearized_theta_step_is_one_newton_step_from_u_n() {
        // f(u) = −u² (componentwise): (I − hθJ(u_n)) Δ = h f(u_n), by hand.
        let mut f = |_p: Part, o: &mut [f64], u: &[f64], _t: f64| {
            o[0] = -u[0] * u[0];
            o[1] = -u[1] * u[1];
        };
        let mut jac = |_p: Part, m: &mut MatrixStorage<f64>, u: &[f64], _t: f64| {
            m.data_mut()
                .copy_from_slice(&[-2.0 * u[0], 0.0, 0.0, -2.0 * u[1]]);
        };
        let (u0, h, th) = ([1.0, 3.0], 0.2, 0.55);
        let (got, n) = theta_step(th, true, &mut f, &mut jac, &u0, h);
        assert_eq!(n, 1);
        for i in 0..2 {
            let want = u0[i] + h * (-u0[i] * u0[i]) / (1.0 + h * th * 2.0 * u0[i]);
            assert!((got[i] - want).abs() < 1e-15, "{got:?}");
        }
    }

    /// The global error at t = 2 of the linearized θ-step with step `h` on
    /// `f`, from `u0`, against `exact`.
    fn run_linearized(
        th: f64,
        f: &mut PartRhsFn<'_, f64>,
        jac: &mut PartJacFn<'_, f64>,
        u0: f64,
        exact: f64,
        h: f64,
    ) -> f64 {
        let m = Implicit::from_tableau(tableau("Theta").unwrap(), Some(th), true, false).unwrap();
        let mut w = m
            .workspace::<f64>(1, Structure::Dense, LinsolveKind::DenseLu)
            .unwrap();
        let mut u = vec![u0];
        let n = (2.0 / h).round() as usize;
        for i in 0..n {
            let o = m.step(
                &mut w,
                f,
                jac,
                &u,
                i as f64 * h,
                h,
                NewtonMode::Fixed,
                false,
                &mut norm,
                &mut { norm },
            );
            assert_eq!(o, ImplicitOutcome::Done(None));
            u.copy_from_slice(&w.unew);
        }
        (u[0] - exact).abs()
    }

    #[test]
    fn linearized_theta_step_shows_its_order() {
        // D199: the linearized θ-step declares the table's order (1) at
        // every θ. Measured: on an autonomous nonlinear problem it is
        // second order at θ = 1/2 (a one-stage Rosenbrock step with the
        // exact Jacobian) and first order otherwise; with time frozen at
        // t_n it is first order on a non-autonomous one even at θ = 1/2.
        let observed = |th: f64, f: &mut PartRhsFn<'_, f64>, j: &mut PartJacFn<'_, f64>, u0, ex| {
            let e1 = run_linearized(th, f, j, u0, ex, 0.02);
            let e2 = run_linearized(th, f, j, u0, ex, 0.01);
            (e1 / e2).log2()
        };
        // u' = −u³, u(0) = 1: u = 1/√(1 + 2t). (Not u' = −u², for which
        // the step at θ = 1/2 is exact.)
        let mut f = |_p: Part, o: &mut [f64], u: &[f64], _t: f64| o[0] = -u[0] * u[0] * u[0];
        let mut j = |_p: Part, m: &mut MatrixStorage<f64>, u: &[f64], _t: f64| {
            m.data_mut()[0] = -3.0 * u[0] * u[0]
        };
        for (th, order) in [(0.5, 2.0), (0.55, 1.0), (1.0, 1.0)] {
            let m =
                Implicit::from_tableau(tableau("Theta").unwrap(), Some(th), true, false).unwrap();
            assert_eq!(m.order, 1, "theta {th}: the declared order");
            let p = observed(th, &mut f, &mut j, 1.0, 1.0 / 5f64.sqrt());
            assert!((p - order).abs() < 0.2, "theta {th}: observed {p}");
        }
        // forced_decay, non-autonomous: first order at θ = 1/2.
        let p = observed(0.5, &mut forced, &mut forced_jac, 1.0, exact(2.0));
        assert!(
            (p - 1.0).abs() < 0.2,
            "non-autonomous, theta 0.5: observed {p}"
        );
    }

    #[test]
    fn smoothed_estimate_is_the_embedded_one_when_j_is_zero() {
        // f = t³: J = 0, so smoothing changes nothing and e = Σ b̃_i z_i
        // (spec/methods.md §5.5's check of OrdinaryDiffEq's factor hγ).
        let m = Implicit::from_tableau(tableau("TRBDF2").unwrap(), None, false, false).unwrap();
        let mut w = m
            .workspace::<f64>(1, Structure::Dense, LinsolveKind::DenseLu)
            .unwrap();
        let mut f = |_p: Part, o: &mut [f64], _u: &[f64], t: f64| o[0] = t * t * t;
        let mut j =
            |_p: Part, mm: &mut MatrixStorage<f64>, _u: &[f64], _t: f64| mm.data_mut()[0] = 0.0;
        let mut nrm = |e: &[f64], _a: &[f64], _b: &[f64]| e[0];
        let h = 0.1;
        let o = m.step(
            &mut w,
            &mut f,
            &mut j,
            &[0.0],
            1.0,
            h,
            NewtonMode::Adaptive,
            true,
            &mut { nrm },
            &mut nrm,
        );
        let ImplicitForm::Sdirk {
            estimate: SdirkEstimate::Smoothed(bt),
            ..
        } = &m.form
        else {
            panic!()
        };
        let raw: f64 = (0..3).map(|i| bt[i] * w.z[i][0]).sum();
        let ImplicitOutcome::Done(Some(e)) = o else {
            panic!("{o:?}")
        };
        assert!(
            (e - raw).abs() <= 1e-15 * raw.abs().max(1e-300),
            "{e} vs {raw}"
        );
    }

    #[test]
    fn newton_failure_and_singular_w() {
        let m =
            Implicit::from_tableau(tableau("BackwardEuler").unwrap(), None, false, false).unwrap();
        let mut w = m
            .workspace::<f64>(1, Structure::Dense, LinsolveKind::DenseLu)
            .unwrap();
        let h = 0.5;
        // J = 1/h makes σ − J = 0.
        let mut jac =
            |_p: Part, mm: &mut MatrixStorage<f64>, _u: &[f64], _t: f64| mm.data_mut()[0] = 1.0 / h;
        let mut f = |_p: Part, o: &mut [f64], u: &[f64], _t: f64| o[0] = u[0];
        let mut nrm = |e: &[f64], _a: &[f64], _b: &[f64]| e[0].abs();
        let o = m.step(
            &mut w,
            &mut f,
            &mut jac,
            &[1.0],
            0.0,
            h,
            NewtonMode::Fixed,
            false,
            &mut { nrm },
            &mut nrm,
        );
        assert_eq!(o, ImplicitOutcome::Singular);
        // u' = u³ from u = 10 with h = 1 and J = 0: Newton is a fixed-point
        // iteration that diverges.
        let mut jac0 =
            |_p: Part, mm: &mut MatrixStorage<f64>, _u: &[f64], _t: f64| mm.data_mut()[0] = 0.0;
        let mut f3 = |_p: Part, o: &mut [f64], u: &[f64], _t: f64| o[0] = u[0] * u[0] * u[0];
        let o = m.step(
            &mut w,
            &mut f3,
            &mut jac0,
            &[10.0],
            0.0,
            1.0,
            NewtonMode::Fixed,
            false,
            &mut { nrm },
            &mut nrm,
        );
        assert_eq!(o, ImplicitOutcome::NewtonFailure);
    }

    #[test]
    fn kvaerno_stage_times_are_row_sums() {
        for name in ["TRBDF2", "SDIRK2", "Kvaerno3", "Kvaerno4", "BackwardEuler"] {
            let t = tableau(name).unwrap();
            let (a, c) = (t.a.as_ref().unwrap(), t.c.as_ref().unwrap());
            for (row, ci) in a.iter().zip(c) {
                let s: f64 = row.iter().sum();
                assert!((s - ci).abs() < 1e-9, "{name}");
            }
        }
    }
}
