//! The `split_explicit` node (spec/run-config.md §4.11, spec/methods.md §17,
//! D175): WRF's time-split RK3 (Wicker and Skamarock 2002; Klemp, Skamarock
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
//! the observeds the node's `hold` names, D176) are evaluated once per
//! stage, at the stage's predictor `y*`, as WRF's `small_step_prep` and
//! `calc_coef_w` take the acoustic coefficients there, and are constants of
//! every substep of the stage.
//!
//! The scalar operators (D178) are evaluated once per stage after its
//! substeps, at the stage's predictor, with their averaged inputs at their
//! mean over the substeps; on the step's last stage the `scalar_last`
//! operators take their place (D181), as WRF's `rk_scalar_tend` calls
//! `advect_scalar_pd` instead of `advect_scalar` when `rk_step == rk_order`.
//! A scalar operator's step-start inputs (D181) are taken once, at `y^n`.
//! A scalar operator's `bind_dt` parameters are set to the stage's `Δ_k`
//! (`leaf`, `node`) or to the macro step (`macro`).
//!
//! The `finish_last` operators (D183) are evaluated once, at the last
//! stage's predictor, and their increment `Δ F(y*)` is added after that
//! stage's substeps, to fast states too: WRF's `small_step_finish` takes the
//! previous step's diabatic heating back out of θ there, with the column
//! mass of the last stage's start.
//!
//! The `frozen_first` operators (D186) are evaluated once at `y^n`, as the
//! frozen ones are, and their tendency is added to the first stage's slow
//! tendency only, fast states included: WRF's `relax_bdy_dry` writes the
//! column mass's lateral-boundary relaxation into `mu_tend` on
//! `rk_step == 1` only, and `rk_tendency` zeroes `mu_tend` in every stage.
//!
//! The `hold_first` entries (D197) are `hold` entries that the fast
//! operators read as held in the first stage and as zero in the later ones:
//! WRF's `advance_mu_t` adds `c1h mu_tend` to the vertical mass flux of
//! every substep, and `mu_tend` carries the column mass's lateral relaxation
//! in RK stage 1 only.
//!
//! The `stage_map` maps (D184) are applied, in order, to every stage's
//! result, after its scalar update and finishing operators, at the stage's
//! end time `t^n + Δ_k`: WRF's `bound_tke` clips the TKE into
//! `[0, tke_upper_bound]` after every `rk_update_scalar`, so the next
//! stage's tendencies read the clipped predictor.
//!
//! An `implicit_after` entry (D185) names an operator `G` and the fast
//! operator `F` it follows. In every substep, right after `F`'s step, the
//! states `G` writes (some of `F`'s) take one backward-Euler step of the
//! substep under `G` alone, and then each of the entry's `reform` states
//! of `F` is formed again from `F`'s step at the state that left,
//! `r = r⁰ + τ (θ F(ŷ) + (1 − θ) F(y⁰) + R)|_r`. That is WRF's
//! `damp_opt = 3`: `advance_w` solves the vertically implicit system for
//! W'', damps W'' by `W'' ← (W'' − d M w*)/(1 + d)` (backward Euler of
//! `−γ (W'' + M w*)`, `d = τ γ` up to 10 at the lid, where a θ-step would
//! flip its sign), and back-substitutes φ'' from the damped W''.

use crate::forcing::{
    AverageScope, CarryScope, StageHoldScope, StartScope, StepHolds, StepScope, StepSpan,
};
use crate::leaf::{BindKind, HeldFrozen, LeafCall, LeafSpec};
use crate::operator::MapOperator;
use crate::tape::{LeafPersist, Retcode};
use crate::{Error, Scalar};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// A built `split_explicit` node.
pub struct SplitSpec<T: Scalar> {
    pub id: String,
    /// The slow operators with the node's frozen ones: only its right-hand
    /// side and its frozen sum are used.
    pub slow: LeafSpec<T>,
    /// One leaf per fast operator, in the order a substep advances them.
    pub fast: Vec<LeafSpec<T>>,
    /// The scalar operators (D178): evaluated once per stage after its
    /// substeps, at the stage's predictor, with their averaged inputs at
    /// their mean over the substeps; only their right-hand side is used.
    pub scalar: Option<LeafSpec<T>>,
    /// The scalar operators evaluated in place of `scalar` on the step's
    /// last stage (D181): they write the same states.
    pub scalar_last: Option<LeafSpec<T>>,
    /// The operators evaluated once at the last stage's predictor, their
    /// increment over the stage, `Δ F(y*)`, added after its substeps and
    /// scalar update (D183), as WRF's `small_step_finish` removes the
    /// previous step's diabatic heating on `rk_step == rk_order`.
    pub finish_last: Option<LeafSpec<T>>,
    /// The operators evaluated once at `y^n` whose tendency is added to the
    /// first stage's slow tendency only (D186).
    pub frozen_first: Option<LeafSpec<T>>,
    /// Parameter bindings for each scalar operator.
    pub scalar_binds: BTreeMap<String, Vec<(usize, BindKind)>>,
    /// Parameter bindings for each finishing operator.
    pub finish_binds: BTreeMap<String, Vec<(usize, BindKind)>>,
    /// The maps applied, in order, to each stage's result after its scalar
    /// update and finishing operators (D184), as WRF's `bound_tke` clips
    /// the TKE after every `rk_update_scalar`.
    pub stage_maps: Vec<StageMap<T>>,
    /// The model DOFs that the slow, frozen, frozen_first or scalar operators write and
    /// no fast operator does, ascending.
    pub slow_only: Vec<usize>,
    /// The operators applied by backward Euler after a fast operator's
    /// step, in every substep (D185), in written order.
    pub implicit_after: Vec<ImplicitAfterSpec<T>>,
    /// `ns`, even.
    pub substeps: usize,
    /// D199: the linearized θ-steps form and factor their Jacobian once per
    /// stage, at the stage's first substep, and reuse it in its others.
    pub stage_jacobian: bool,
    /// The next unused reuse group of this node's linearized θ-steps
    /// (D199): each stage takes one group per fast operator, so no stage
    /// reuses a factorization another stage of this node made.
    pub next_group: std::sync::atomic::AtomicU64,
    /// Whether some fast operator has held inputs, which the node holds at
    /// each stage's predictor (D176).
    pub holds_any: bool,
    /// Step workspaces kept across steps, one per step in flight.
    pub work: std::sync::Mutex<Vec<SplitWork<T>>>,
}

/// The buffers of one step, kept across steps so that a step allocates
/// nothing sized to the model state.
#[derive(Default)]
pub struct SplitWork<T> {
    /// `y^n`.
    yn: Vec<T>,
    /// The first and second stages' states, which are the second and
    /// third stages' predictors; the third stage advances the caller's
    /// state in place.
    a: Vec<T>,
    b: Vec<T>,
    /// The averaged inputs' state (D178).
    z: Vec<T>,
    /// The stage's slow tendency over the model state.
    r: Vec<T>,
    /// The frozen sum, over the slow leaf's DOFs.
    frozen: Vec<T>,
    /// The frozen_first tendency, over its leaf's DOFs (D186).
    first: Vec<T>,
    /// A leaf state and a leaf right-hand side.
    x: Vec<T>,
    rs: Vec<T>,
    /// A stage map's output (D184).
    map_out: Vec<T>,
    /// The state an `implicit_after` entry's re-formed states start from
    /// (D185).
    reform_base: Vec<T>,
    /// The node's DOF sets as runs, built at its first step and again
    /// whenever one of its leaves' DOF lists has changed.
    runs: Option<SplitRuns>,
}

/// DOF lists as maximal runs `(first model DOF, index in the list, length)`
/// ([`crate::leaf::dof_runs`]), so the stage updates copy and add slices.
struct SplitRuns {
    /// The ids ([`crate::leaf::LeafDofs::id`]) of the DOF lists these are
    /// runs of, in [`SplitSpec::dof_ids`]'s order.
    ids: Vec<u64>,
    slow: Vec<(usize, usize, usize)>,
    fast: Vec<Vec<(usize, usize, usize)>>,
    slow_only: Vec<(usize, usize, usize)>,
    scalar: Vec<(usize, usize, usize)>,
    scalar_last: Vec<(usize, usize, usize)>,
    finish_last: Vec<(usize, usize, usize)>,
}

/// The first DOF of `runs` at which `v` is not finite.
fn first_nonfinite<T: Scalar>(v: &[T], runs: &[(usize, usize, usize)]) -> Option<usize> {
    runs.iter().find_map(|&(j, _, n)| {
        if v[j..j + n].iter().all(|x| x.is_finite()) {
            None
        } else {
            v[j..j + n]
                .iter()
                .position(|x| !x.is_finite())
                .map(|q| j + q)
        }
    })
}

/// The leaf state of `leaf` at the model state `state`: `state` itself for
/// a leaf over every DOF, else its gather into `x`.
fn leaf_state<'b, T: Scalar>(leaf: &LeafSpec<T>, state: &'b [T], x: &'b mut Vec<T>) -> &'b [T] {
    if leaf.is_partial() {
        leaf.gather_into(state, x);
        x
    } else {
        state
    }
}

/// A map applied to each stage's result (D184).
pub struct StageMap<T: Scalar> {
    pub op: Arc<dyn MapOperator<T>>,
    /// Its `bind_dt`: parameter index and kind, set to the stage's `Δ_k`
    /// (`leaf`, `node`) or to the macro step (`macro`).
    pub binds: Vec<(usize, BindKind)>,
}

/// One `implicit_after` entry (D185).
pub struct ImplicitAfterSpec<T: Scalar> {
    /// The index in [`SplitSpec::fast`] of the operator it follows.
    pub after: usize,
    /// The operator's leaf: BackwardEuler with the substep as its step.
    pub leaf: LeafSpec<T>,
    /// The model DOFs of the followed operator formed again from its step
    /// after this operator's (ascending).
    pub reform: Vec<usize>,
    /// The θ of the followed operator's step (0 for a forward step).
    pub theta: f64,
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
    /// The ids of the DOF lists of the slow, fast, scalar, scalar_last and
    /// finish_last leaves, in that order (an absent leaf gives 0, which no
    /// list has): what the step's [`SplitRuns`] are formed from.
    fn dof_ids(&self) -> impl Iterator<Item = u64> + '_ {
        let id = |l: Option<&LeafSpec<T>>| l.map_or(0, |l| l.dofs.id());
        std::iter::once(self.slow.dofs.id())
            .chain(self.fast.iter().map(|f| f.dofs.id()))
            .chain([
                id(self.scalar.as_ref()),
                id(self.scalar_last.as_ref()),
                id(self.finish_last.as_ref()),
            ])
    }

    /// D185: one backward-Euler step of the substep under the entry's
    /// operator alone, over the states it writes, from the state the
    /// followed operator `f` left; then the entry's `reform` states formed
    /// again from `f`'s step, `r = r⁰ + τ (θ F(ŷ) + (1 − θ) F(y⁰) + R)|_r`,
    /// at the state `ŷ` that left, `y⁰` being the state before `f`'s step.
    /// `reform_base` holds `y⁰` for a θ-step or the original update for a
    /// Forward Euler step.
    #[allow(clippy::too_many_arguments)]
    fn implicit_after_step(
        &self,
        e: &ImplicitAfterSpec<T>,
        f: &LeafSpec<T>,
        persist: &mut LeafPersist,
        y: &mut [T],
        reform_base: Option<&[T]>,
        r: &[T],
        call: &LeafCall<'_>,
        s: usize,
        tk: f64,
    ) -> Result<u64, Error> {
        let out = e.leaf.invoke_global(y, persist, call, None)?;
        let mut calls = out.rhs_calls;
        if out.retcode != Retcode::Success {
            return Err(Error::Run(format!(
                "split_explicit {}: implicit_after leaf {} returned {:?} in substep {} of the stage from t = {tk}",
                self.id, e.leaf.id, out.retcode, s + 1
            )));
        }
        if e.reform.is_empty() {
            return Ok(calls);
        }
        let base = reform_base.expect("the fast step's state is kept when an entry re-forms");
        if e.theta == 0.0 {
            // Reuse the original forward update, even if an earlier entry
            // changed one of these states.
            for &j in &e.reform {
                y[j] = base[j];
            }
            return Ok(calls);
        }
        let tau = call.t1 - call.t0;
        let eval = |state: &[T], t: f64| -> Vec<T> {
            let b = f.bound_at(state);
            b.set_step(call.t0, tau);
            let x = f.gather(state);
            let mut out = vec![T::zero(); x.len()];
            b.rhs(&mut out, &x, call.p, t);
            out
        };
        let new = eval(y, call.t1);
        let old = (e.theta != 1.0).then(|| eval(base, call.t0));
        calls += 1 + u64::from(old.is_some());
        let (th, tau) = (T::from_f64(e.theta), T::from_f64(tau));
        let one = T::from_f64(1.0);
        for &j in &e.reform {
            let i = f
                .dofs
                .binary_search(&j)
                .expect("a re-formed state is the operator's");
            let explicit = old.as_ref().map_or(T::zero(), |old| (one - th) * old[i]);
            y[j] = base[j] + tau * (th * new[i] + explicit + r[j]);
            if !y[j].is_finite() {
                return Err(Error::Run(format!(
                    "split_explicit {}: nonfinite re-formed state at DOF {j} after implicit_after leaf {} in substep {} of the stage from t = {tk}",
                    self.id, e.leaf.id, s + 1
                )));
            }
        }
        Ok(calls)
    }

    fn operator_params<'a>(
        bindings: &BTreeMap<String, Vec<(usize, BindKind)>>,
        name: &str,
        cx: &StepCtx<'a>,
        dt: f64,
    ) -> Cow<'a, [f64]> {
        Self::bound_params(bindings.get(name).map_or(&[], Vec::as_slice), cx, dt)
    }

    fn bound_params<'a>(binds: &[(usize, BindKind)], cx: &StepCtx<'a>, dt: f64) -> Cow<'a, [f64]> {
        if binds.is_empty() {
            return Cow::Borrowed(cx.p);
        }
        let mut params = cx.p.to_vec();
        for &(i, kind) in binds {
            params[i] = match kind {
                BindKind::Leaf | BindKind::Node => dt,
                BindKind::Macro => cx.macro_dt,
            };
        }
        Cow::Owned(params)
    }

    /// Advances the model state `u` over `[t0, t1]` by one step; returns
    /// the right-hand-side calls it made.
    pub fn step(
        &self,
        u: &mut [T],
        t0: f64,
        t1: f64,
        cx: &StepCtx<'_>,
        persist: &mut LeafPersist,
    ) -> Result<u64, Error> {
        self.step_with_hold_first(u, t0, t1, cx, persist, &[])
    }

    pub(crate) fn step_with_hold_first(
        &self,
        u: &mut [T],
        t0: f64,
        t1: f64,
        cx: &StepCtx<'_>,
        persist: &mut LeafPersist,
        hold_first: &[String],
    ) -> Result<u64, Error> {
        let held = RefCell::new(HeldFrozen {
            held: std::mem::take(&mut persist.held),
            pending: Vec::new(),
        });
        let outcome = self.step_stages(u, t0, t1, cx, &held, hold_first);
        let mut held = held.into_inner();
        if outcome.is_ok() {
            held.commit();
        }
        persist.held = held.held;
        outcome
    }

    fn step_stages(
        &self,
        u: &mut [T],
        t0: f64,
        t1: f64,
        cx: &StepCtx<'_>,
        held: &RefCell<HeldFrozen>,
        hold_first: &[String],
    ) -> Result<u64, Error> {
        let mut w = self
            .work
            .lock()
            .ok()
            .and_then(|mut v| v.pop())
            .unwrap_or_default();
        let out = self.step_stages_in(&mut w, u, t0, t1, cx, held, hold_first);
        if out.is_err() {
            // The last stage advances `u` in place: a failed step leaves
            // it at y^n, as it found it.
            u.copy_from_slice(&w.yn);
        }
        if let Ok(mut v) = self.work.lock() {
            v.push(w);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn step_stages_in(
        &self,
        w: &mut SplitWork<T>,
        u: &mut [T],
        t0: f64,
        t1: f64,
        cx: &StepCtx<'_>,
        held: &RefCell<HeldFrozen>,
        hold_first: &[String],
    ) -> Result<u64, Error> {
        let delta = t1 - t0;
        let n = u.len();
        let SplitWork {
            yn,
            a,
            b: bbuf,
            z,
            r,
            frozen,
            first: first_buf,
            x,
            rs,
            map_out,
            reform_base: base_buf,
            runs,
        } = w;
        // The runs fit while every leaf's DOF list keeps its id (a list
        // changed in place takes a new one).
        if runs
            .as_ref()
            .is_some_and(|r| !r.ids.iter().copied().eq(self.dof_ids()))
        {
            *runs = None;
        }
        let runs = &*runs.get_or_insert_with(|| {
            let of = |l: Option<&LeafSpec<T>>| {
                l.map_or_else(Vec::new, |l| crate::leaf::dof_runs(&l.dofs))
            };
            SplitRuns {
                ids: self.dof_ids().collect(),
                slow: crate::leaf::dof_runs(&self.slow.dofs),
                fast: self
                    .fast
                    .iter()
                    .map(|f| crate::leaf::dof_runs(&f.dofs))
                    .collect(),
                slow_only: crate::leaf::dof_runs(&self.slow_only),
                scalar: of(self.scalar.as_ref()),
                scalar_last: of(self.scalar_last.as_ref()),
                finish_last: of(self.finish_last.as_ref()),
            }
        });
        yn.clear();
        yn.extend_from_slice(u);
        let yn: &[T] = yn;
        let mut calls = 0u64;
        // Fast leaves are fixed-step and have no frozen tendencies, so
        // they do not need any checkpoint state across split invocations.
        let mut fast_persist: Vec<_> = self.fast.iter().map(LeafSpec::initial_persist).collect();
        let mut after_persist: Vec<_> = self
            .implicit_after
            .iter()
            .map(|e| e.leaf.initial_persist())
            .collect();
        // The frozen sum, once at y^n (D145), with the frozen every
        // entries' held tendencies carried across steps.
        {
            let b = self.slow.bound_at(yn);
            b.set_step(t0, delta);
            let xs = leaf_state(&self.slow, yn, x);
            b.freeze(xs, cx.p, t0, delta, held);
            b.swap_frozen(frozen);
        }
        let frozen: &[T] = frozen;
        // D186: the first stage's frozen tendency, once at y^n, over the
        // model state.
        let first = match &self.frozen_first {
            None => None,
            Some(ff) => {
                let b = ff.bound_at(yn);
                b.set_step(t0, delta);
                let xs = leaf_state(ff, yn, x);
                first_buf.clear();
                first_buf.resize(xs.len(), T::zero());
                b.rhs(first_buf, xs, cx.p, t0);
                calls += 1;
                Some(&*first_buf)
            }
        };
        // D185: an implicit_after operator's inputs are held, lagged and
        // carried as the fast operators' are.
        let fast_ops = self
            .fast
            .iter()
            .chain(self.implicit_after.iter().map(|e| &e.leaf))
            .flat_map(|leaf| leaf.ops.iter().map(move |op| (op, leaf.binds.as_slice())));
        let lagged: Vec<_> = fast_ops.clone().filter(|(op, _)| op.lags()).collect();
        let carried: Vec<_> = fast_ops.clone().filter(|(op, _)| op.carries()).collect();
        let _carry = (!carried.is_empty()).then(CarryScope::enter);
        // D181: the scalar operators' inputs taken at the step's start
        // state y^n, once, for every stage.
        let scalar_ops = self
            .scalar
            .iter()
            .chain(&self.scalar_last)
            .flat_map(|leaf| &leaf.ops);
        let mut sampled = BTreeSet::new();
        let starting: Vec<_> = scalar_ops
            .filter(|op| !op.started().is_empty() && sampled.insert(op.name()))
            .collect();
        let _start = (!starting.is_empty()).then(|| {
            let scope = StartScope::enter();
            let _step = StepScope::enter(
                Some(StepSpan {
                    start: t0,
                    h: delta,
                }),
                None,
            );
            for op in &starting {
                let p = Self::operator_params(&self.scalar_binds, op.name(), cx, delta);
                op.start_step(yn, &p, t0);
            }
            scope
        });
        r.clear();
        r.resize(n, T::zero());
        let all_stages = stages(delta, self.substeps);
        for (k, (dk, mk, tau, ck)) in all_stages.into_iter().enumerate() {
            let tk = t0 + ck;
            // The stage's predictor y* (y^n, then the stage before's
            // state), and the buffer it advances from y^n. The last stage
            // advances `u`, which still holds y^n.
            let (ystar, y): (&[T], &mut [T]) = match k {
                0 => {
                    a.clear();
                    a.extend_from_slice(yn);
                    (yn, &mut a[..])
                }
                1 => {
                    bbuf.clear();
                    bbuf.extend_from_slice(yn);
                    (&a[..], &mut bbuf[..])
                }
                _ => (&bbuf[..], &mut *u),
            };
            // D181: the last stage's scalar operators replace the others.
            let stage_scalar = if k + 1 == all_stages.len() && self.scalar_last.is_some() {
                self.scalar_last.as_ref()
            } else {
                self.scalar.as_ref()
            };
            let scalar_params: Vec<_> = stage_scalar
                .iter()
                .flat_map(|leaf| &leaf.ops)
                .map(|op| Self::operator_params(&self.scalar_binds, op.name(), cx, dk))
                .collect();
            let averaging: Vec<_> = stage_scalar
                .iter()
                .flat_map(|leaf| &leaf.ops)
                .zip(&scalar_params)
                .filter(|(op, _)| !op.averaged().is_empty())
                .collect();
            // R = slow(y*) + frozen, over the model state.
            {
                let b = self.slow.bound_at(ystar);
                b.set_step(tk, dk);
                let xs = leaf_state(&self.slow, ystar, x);
                rs.clear();
                rs.resize(xs.len(), T::zero());
                b.rhs(rs, xs, cx.p, tk);
                calls += 1;
                r.iter_mut().for_each(|v| *v = T::zero());
                for &(j, i, len) in &runs.slow {
                    let (rj, ri) = (&mut r[j..j + len], &rs[i..i + len]);
                    match frozen.get(i..i + len) {
                        Some(c) => {
                            for ((o, &a), &c) in rj.iter_mut().zip(ri).zip(c) {
                                *o = a + c;
                            }
                        }
                        // Past the frozen sum (none): `+ 0`, as it was.
                        None => {
                            for (q, (o, &a)) in rj.iter_mut().zip(ri).enumerate() {
                                *o = a + frozen.get(i + q).copied().unwrap_or_else(T::zero);
                            }
                        }
                    }
                }
                if let Some(j) = first_nonfinite(r, &runs.slow) {
                    {
                        let faults: String = self
                            .slow
                            .ops
                            .iter()
                            .chain(&self.slow.frozen)
                            .filter_map(|op| {
                                op.fault()
                                    .map(|msg| format!("; operator {}: {msg}", op.name()))
                            })
                            .collect();
                        return Err(Error::Run(format!(
                            "split_explicit {}: nonfinite slow tendency at DOF {j} in the stage from t = {tk}{faults}",
                            self.id
                        )));
                    }
                }
            }
            // D186: the first stage adds the frozen_first tendency.
            if let (0, Some(ff), Some(rs)) = (k, &self.frozen_first, &first) {
                for (i, &j) in ff.dofs.iter().enumerate() {
                    r[j] += rs[i];
                    if !r[j].is_finite() {
                        return Err(Error::Run(format!(
                            "split_explicit {}: nonfinite frozen_first tendency at DOF {j} at t = {t0}",
                            self.id
                        )));
                    }
                }
            }
            // The fast operators' held inputs at the stage's predictor y*,
            // once per stage (D176): the substeps' leaves read these and
            // take none of their own.
            let _stage = if self.holds_any {
                let holds = StepHolds::default();
                let scope = StageHoldScope::enter(holds.clone());
                let _step = StepScope::enter(Some(StepSpan { start: tk, h: dk }), Some(&holds));
                let first_h = (t0 + tau) - t0;
                for (op, binds) in fast_ops.clone().filter(|(op, _)| op.holds()) {
                    let p = Self::bound_params(binds, cx, first_h);
                    op.hold(ystar, &p, tk);
                    // D197: these inputs are zero after the first stage.
                    if k > 0
                        && !hold_first.is_empty()
                        && op
                            .hold_first_inputs()
                            .is_some_and(|inputs| inputs.iter().any(|o| hold_first.contains(o)))
                    {
                        op.zero_held(hold_first)?;
                    }
                }
                Some(scope)
            } else {
                None
            };
            let holds = StageHoldScope::current();
            let _average = (!averaging.is_empty()).then(AverageScope::enter);
            // D178: the averaged inputs' state, the stage's predictor with
            // the fast states the substeps leave (set after each one).
            if !averaging.is_empty() {
                z.clear();
                z.extend_from_slice(ystar);
            }
            let stage_group = std::cell::Cell::new(0u64);
            for s in 0..mk {
                let ta = t0 + s as f64 * tau;
                let tb = if s + 1 == mk {
                    t0 + dk
                } else {
                    t0 + (s + 1) as f64 * tau
                };
                // D177: the lagged inputs, at this substep's start state
                // for the next substep, and from the last substep's start
                // for this one (this one's own in the stage's first).
                let span = StepSpan {
                    start: ta,
                    h: tb - ta,
                };
                if !lagged.is_empty() {
                    let _step = StepScope::enter(Some(span), holds.as_ref());
                    for (op, binds) in &lagged {
                        let p = Self::bound_params(binds, cx, span.h);
                        op.lag(y, &p, ta, s == 0);
                    }
                }
                // D199: one reuse group per stage and fast operator.
                let group = self.stage_jacobian.then(|| {
                    if s == 0 {
                        let g = self.next_group.fetch_add(
                            self.fast.len() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        stage_group.set(g);
                    }
                    stage_group.get()
                });
                for (fi, (f, fp)) in self.fast.iter().zip(fast_persist.iter_mut()).enumerate() {
                    // D185: a θ-step re-forms from its initial state. A
                    // forward step can reuse the result it already formed.
                    let reform = self
                        .implicit_after
                        .iter()
                        .find(|e| e.after == fi && !e.reform.is_empty());
                    let mut has_base = reform.is_some_and(|e| e.theta != 0.0);
                    if has_base {
                        base_buf.clear();
                        base_buf.extend_from_slice(y);
                    }
                    let call = LeafCall {
                        p: cx.p,
                        t0: ta,
                        t1: tb,
                        delta: tb - ta,
                        macro_dt: cx.macro_dt,
                        stops: &[],
                        no_reuse: &[],
                        replay: None,
                        replay_shards: None,
                        record_stages: false,
                        tight_newton: cx.tight_newton,
                        macro_step: cx.macro_step,
                        reuse_factor: group.map(|g| g + fi as u64),
                    };
                    let out = f.invoke_global(y, fp, &call, Some(&r[..]))?;
                    calls += out.rhs_calls;
                    if out.retcode != Retcode::Success {
                        return Err(Error::Run(format!(
                            "split_explicit {}: fast leaf {} ({}) returned {:?} in substep {} of the stage from t = {tk}",
                            self.id, f.id, f.alg, out.retcode, s + 1
                        )));
                    }
                    if reform.is_some_and(|e| e.theta == 0.0) {
                        base_buf.clear();
                        base_buf.extend_from_slice(y);
                        has_base = true;
                    }
                    for (e, ep) in self.implicit_after.iter().zip(after_persist.iter_mut()) {
                        if e.after != fi {
                            continue;
                        }
                        calls += self.implicit_after_step(
                            e,
                            f,
                            ep,
                            y,
                            has_base.then_some(&base_buf[..]),
                            r,
                            &call,
                            s,
                            tk,
                        )?;
                    }
                }
                // D177: the carried inputs at the substep's end state, for
                // the step's next substep.
                if !carried.is_empty() {
                    let _step = StepScope::enter(Some(span), holds.as_ref());
                    for (op, binds) in &carried {
                        let p = Self::bound_params(binds, cx, span.h);
                        op.carry(y, &p, tb);
                    }
                }
                // D178: the averaged inputs at the substep's end: the fast
                // states as the substep left them, every other state at the
                // stage's predictor, including states written by a stage map
                // but not advanced by this node's tendencies. The planner
                // refuses an averaged observed that reads a held, lagged or
                // carried one, so nothing is held here.
                if !averaging.is_empty() {
                    for &(j, _, len) in runs.fast.iter().flatten() {
                        z[j..j + len].copy_from_slice(&y[j..j + len]);
                    }
                    let _step = StepScope::enter(Some(span), None);
                    for (op, p) in &averaging {
                        op.accumulate(z, p, tb);
                    }
                }
            }
            // D178: the scalar operators, once per stage after its
            // substeps, at the stage's predictor y*, with their averaged
            // inputs at their mean over the substeps (WRF's rk_scalar_tend
            // with the time-averaged mass fluxes ru_m, rv_m, ww_m).
            if let Some(sc) = stage_scalar {
                let avg = StepHolds::default();
                {
                    let _step = StepScope::enter(Some(StepSpan { start: tk, h: dk }), Some(&avg));
                    for op in &sc.ops {
                        op.average(mk);
                    }
                }
                let _scope = StageHoldScope::enter(avg);
                let b = sc.bound_at(ystar);
                b.set_step(tk, dk);
                let xs = leaf_state(sc, ystar, x);
                rs.clear();
                rs.resize(xs.len(), T::zero());
                b.rhs_with_params(rs, xs, scalar_params.iter(), tk);
                calls += 1;
                let sc_runs = if k + 1 == all_stages.len() && self.scalar_last.is_some() {
                    &runs.scalar_last
                } else {
                    &runs.scalar
                };
                for &(j, i, len) in sc_runs {
                    for (o, &a) in r[j..j + len].iter_mut().zip(&rs[i..i + len]) {
                        *o += a;
                    }
                }
                if let Some(j) = first_nonfinite(r, sc_runs) {
                    {
                        let faults: String = sc
                            .ops
                            .iter()
                            .filter_map(|op| {
                                op.fault()
                                    .map(|msg| format!("; operator {}: {msg}", op.name()))
                            })
                            .collect();
                        return Err(Error::Run(format!(
                            "split_explicit {}: nonfinite scalar tendency at DOF {j} in the stage from t = {tk}{faults}",
                            self.id
                        )));
                    }
                }
            }
            let dkt = T::from_f64(dk);
            for &(j, _, len) in &runs.slow_only {
                for ((o, &a), &b) in y[j..j + len]
                    .iter_mut()
                    .zip(&yn[j..j + len])
                    .zip(&r[j..j + len])
                {
                    *o = a + dkt * b;
                }
            }
            if let Some(j) = first_nonfinite(y, &runs.slow_only) {
                return Err(Error::Run(format!(
                    "split_explicit {}: nonfinite slow state at DOF {j} in the stage from t = {tk}",
                    self.id
                )));
            }
            // D183: on the last stage, the finishing operators at the
            // stage's predictor y*, their increment Δ_k F added once.
            if k + 1 == all_stages.len() {
                if let Some(fl) = &self.finish_last {
                    let b = fl.bound_at(ystar);
                    b.set_step(tk, dk);
                    let xs = leaf_state(fl, ystar, x);
                    rs.clear();
                    rs.resize(xs.len(), T::zero());
                    let params = fl
                        .ops
                        .iter()
                        .map(|op| Self::operator_params(&self.finish_binds, op.name(), cx, dk));
                    b.rhs_with_params(rs, xs, params, tk);
                    calls += 1;
                    for &(j, i, len) in &runs.finish_last {
                        for (o, &a) in y[j..j + len].iter_mut().zip(&rs[i..i + len]) {
                            *o += dkt * a;
                        }
                    }
                    if let Some(j) = first_nonfinite(y, &runs.finish_last) {
                        return Err(Error::Run(format!(
                            "split_explicit {}: nonfinite state at DOF {j} after the last stage's finishing operators",
                            self.id
                        )));
                    }
                }
            }
            // D184: the stage maps, in order, on the stage's result.
            for sm in &self.stage_maps {
                let p: Cow<'_, [f64]> = if sm.binds.is_empty() {
                    Cow::Borrowed(cx.p)
                } else {
                    let mut q = cx.p.to_vec();
                    for &(i, kind) in &sm.binds {
                        q[i] = match kind {
                            BindKind::Leaf | BindKind::Node => dk,
                            BindKind::Macro => cx.macro_dt,
                        };
                    }
                    Cow::Owned(q)
                };
                // The map writes only its writes; every other DOF passes
                // through (MapOperator::writes), so only those are copied
                // back.
                map_out.clear();
                map_out.extend_from_slice(y);
                let mut mask = Vec::new();
                // At a refresh boundary the map takes the stage's left-hand forcing.
                let _step = StepScope::enter(Some(StepSpan { start: t0, h: dk }), None);
                sm.op.apply(map_out, y, &p, t0 + dk, dk, &mut mask);
                let writes = sm.op.writes();
                for &j in &writes {
                    if !map_out[j].is_finite() {
                        return Err(Error::Run(format!(
                            "split_explicit {}: nonfinite state at DOF {j} after stage map {} in the stage from t = {tk}",
                            self.id,
                            sm.op.name()
                        )));
                    }
                }
                for j in writes {
                    y[j] = map_out[j];
                }
            }
        }
        // The last stage's state is in `u`.
        Ok(calls)
    }
}
