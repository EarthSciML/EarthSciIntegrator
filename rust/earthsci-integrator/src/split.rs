//! The `split_explicit` node (spec/run-config.md §4.11, spec/methods.md §17,
//! D173): WRF's time-split RK3 (Wicker and Skamarock 2002; Klemp, Skamarock
//! and Dudhia 2007), as `solve_em` takes it.
//!
//! A step of size Δ from `y^n` runs three stages. Stage `k` evaluates the
//! slow tendency once at the stage's predictor `y*` (`y^n` for the first),
//! adds the node's frozen sum (evaluated once at `y^n`, D145), and then
//! restarts from `y^n` and takes `m_k` substeps of size `τ_k`:
//!
//! | stage | Δ_k  | m_k    | τ_k  |
//! |-------|------|--------|------|
//! | 1     | Δ/3  | 1      | Δ/3  |
//! | 2     | Δ/2  | ns/2   | Δ/ns |
//! | 3     | Δ    | ns     | Δ/ns |
//!
//! Each substep advances the fast operators in their listed order, each
//! over its own writes, from the state the operators before it left (the
//! forward–backward order). An operator that reads one of its own writes
//! takes a θ-step with θ = (1 + epssm)/2 under `vertical: "implicit"`, with
//! the stage's slow tendency as a constant of the step; every other one
//! takes a forward step, which is the θ-step's value when the operator is
//! not coupled to its own states. The states only the slow operators (or
//! the frozen ones) write take `y^n + Δ_k R`, the substeps' sum taken at
//! once, as WRF's `rk_update_scalar` does. The last stage's state is
//! `y^{n+1}`.
//!
//! A fast operator's held inputs (spec/plan.md §5.4.1; for a planned model
//! the observeds the node's `hold` names, D174) are evaluated once per
//! stage, at the stage's predictor `y*`, as WRF's `small_step_prep` and
//! `calc_coef_w` take the acoustic coefficients there, and are constants of
//! every substep of the stage.

use crate::forcing::{CarryScope, StageHoldScope, StepHolds};
use crate::leaf::{HeldFrozen, LeafCall, LeafSpec};
use crate::tape::{LeafPersist, Retcode};
use crate::{Error, Scalar};
use std::cell::RefCell;
use std::sync::Mutex;

/// A built `split_explicit` node.
pub struct SplitSpec<T: Scalar> {
    pub id: String,
    /// The slow operators with the node's frozen ones: only its right-hand
    /// side and its frozen sum are used.
    pub slow: LeafSpec<T>,
    /// One leaf per fast operator, in the order a substep advances them.
    pub fast: Vec<LeafSpec<T>>,
    /// The model DOFs that the slow or frozen operators write and no fast
    /// operator does, ascending.
    pub slow_only: Vec<usize>,
    /// `ns`, even.
    pub substeps: usize,
    /// Whether some fast operator has held inputs, which the node holds at
    /// each stage's predictor (D174).
    pub holds_any: bool,
    /// Whether some fast operator has lagged inputs, which the node takes
    /// at the start of each substep (D175).
    pub lags_any: bool,
    /// The slow leaf's held frozen tendencies across invocations (D145),
    /// and each fast leaf's persistent state.
    pub persist: Mutex<(LeafPersist, Vec<LeafPersist>)>,
}

/// What a step needs from the executing schedule.
pub struct StepCtx<'a> {
    pub p: &'a [f64],
    pub macro_dt: f64,
    pub macro_step: usize,
    pub tight_newton: bool,
}

/// The stages' `(Δ_k, m_k, τ_k, c_k)` for a step of size `delta` with `ns`
/// substeps, `c_k` the stage's start offset: as `solve_em` sets `dt_rk`,
/// `number_of_small_timesteps` and `dts_rk`.
pub fn stages(delta: f64, ns: usize) -> [(f64, usize, f64, f64); 3] {
    let dts = delta / ns as f64;
    let d1 = delta / 3.0;
    let d2 = 0.5 * delta;
    [
        (d1, 1, d1, 0.0),
        (d2, ns / 2, dts, d1),
        (delta, ns, dts, d2),
    ]
}

impl<T: Scalar> SplitSpec<T> {
    /// Advances the model state `u` over `[t0, t1]` by one step; returns
    /// the right-hand-side calls it made.
    pub fn step(&self, u: &mut [T], t0: f64, t1: f64, cx: &StepCtx<'_>) -> Result<u64, Error> {
        let delta = t1 - t0;
        let n = u.len();
        let yn = u.to_vec();
        let mut calls = 0u64;
        let mut guard = self
            .persist
            .lock()
            .map_err(|_| Error::Run(format!("split_explicit {}: poisoned state", self.id)))?;
        let (slow_persist, fast_persist) = &mut *guard;
        // The frozen sum, once at y^n (D145), with the frozen every
        // entries' held tendencies carried across steps.
        let frozen: Vec<T> = {
            let b = self.slow.bound(&yn);
            b.set_step(t0, delta);
            let held = RefCell::new(HeldFrozen {
                held: std::mem::take(&mut slow_persist.held),
                pending: Vec::new(),
            });
            b.freeze(&self.slow.gather(&yn), cx.p, t0, delta, &held);
            let mut h = held.into_inner();
            h.commit();
            slow_persist.held = h.held;
            b.frozen_sum()
        };
        // D175: the carried inputs, kept across the step's stages.
        let _carry = self.lags_any.then(CarryScope::enter);
        let mut ystar = yn.clone();
        let mut r = vec![T::zero(); n];
        for (dk, mk, tau, ck) in stages(delta, self.substeps) {
            let tk = t0 + ck;
            // R = slow(y*) + frozen, over the model state.
            {
                let b = self.slow.bound(&ystar);
                b.set_step(tk, dk);
                let x = self.slow.gather(&ystar);
                let mut rs = vec![T::zero(); x.len()];
                b.rhs(&mut rs, &x, cx.p, tk);
                calls += 1;
                r.iter_mut().for_each(|v| *v = T::zero());
                for (i, &j) in self.slow.dofs.iter().enumerate() {
                    let c = frozen.get(i).copied().unwrap_or_else(T::zero);
                    r[j] = rs[i] + c;
                }
            }
            for f in &self.fast {
                *f.constant.lock().map_err(|_| {
                    Error::Run(format!("split_explicit {}: poisoned leaf", self.id))
                })? = Some(r.clone());
            }
            // The fast operators' held inputs at the stage's predictor y*,
            // once per stage (D174): the substeps' leaves read these and
            // take none of their own.
            let _stage = self.holds_any.then(|| {
                let scope = StageHoldScope::enter(StepHolds::default());
                for f in &self.fast {
                    let b = f.bound(&ystar);
                    b.set_step(tk, dk);
                    b.hold_inputs(&f.gather(&ystar), cx.p, tk);
                }
                scope
            });
            let mut y = yn.clone();
            for s in 0..mk {
                let ta = t0 + s as f64 * tau;
                let tb = if s + 1 == mk {
                    t0 + dk
                } else {
                    t0 + (s + 1) as f64 * tau
                };
                // D175: the lagged inputs, at this substep's start state
                // for the next substep, and from the last substep's start
                // for this one (this one's own in the stage's first).
                if self.lags_any {
                    for f in &self.fast {
                        let b = f.bound(&y);
                        b.set_step(ta, tb - ta);
                        b.lag_inputs(&f.gather(&y), cx.p, ta, s == 0);
                    }
                }
                for (f, fp) in self.fast.iter().zip(fast_persist.iter_mut()) {
                    let call = LeafCall {
                        p: cx.p,
                        t0: ta,
                        t1: tb,
                        delta: tb - ta,
                        macro_dt: cx.macro_dt,
                        stops: &[],
                        no_reuse: &[],
                        replay: None,
                        record_stages: false,
                        tight_newton: cx.tight_newton,
                        macro_step: cx.macro_step,
                    };
                    let out = f.invoke(&mut y, fp, &call)?;
                    calls += out.rhs_calls;
                    if out.retcode != Retcode::Success {
                        return Err(Error::Run(format!(
                            "split_explicit {}: fast leaf {} ({}) returned {:?} in substep {} of the stage from t = {tk}",
                            self.id, f.id, f.alg, out.retcode, s + 1
                        )));
                    }
                }
                // D175: the carried inputs at the substep's end state, for
                // the step's next substep.
                if self.lags_any {
                    for f in &self.fast {
                        let b = f.bound(&y);
                        b.set_step(ta, tb - ta);
                        b.carry_inputs(&f.gather(&y), cx.p, tb);
                    }
                }
            }
            for &j in &self.slow_only {
                y[j] = yn[j] + T::from_f64(dk) * r[j];
            }
            ystar = y;
        }
        for f in &self.fast {
            if let Ok(mut g) = f.constant.lock() {
                *g = None;
            }
        }
        u.copy_from_slice(&ystar);
        Ok(calls)
    }
}
