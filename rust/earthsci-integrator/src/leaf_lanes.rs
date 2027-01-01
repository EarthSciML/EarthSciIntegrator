//! A leaf invocation run as one lane of a lock-step batch (D232): the
//! adaptive step loop of [`LeafSpec::invoke_with`] cut into the phases a
//! lock-step driver runs for every lane of a batch together, each lane with
//! its own time, step size, controller state, accept or reject decision and
//! return code.
//!
//! The phases repeat the scalar loop's operations, in its order, for the
//! leaves it serves ([`LeafSpec::lockstep_refusal`]): an adaptive
//! Rosenbrock leaf in the transformed form, over the leaf's own DOFs, with
//! no switching surfaces, frozen operators, integrand, DAE or `dt_scope`
//! units, invoked with no interior stops, no replay and no recorded stages;
//! or the same with fixed steps in a trial of a subcycle with `tolerance`
//! ([`LeafSpec::trial_lane_refusal`]), whose steps can share the trial
//! start's Jacobian and a pair's factors (D273). The step's stage algebra and linear solves are
//! [`Rosenbrock`]'s own phase functions, the ones its scalar `step` calls
//! (`static_block_lu` runs over all lanes at once, with the same results);
//! the attempt checks and the controller's decision are the shared
//! functions of the scalar loop ([`LeafSpec::attempt_refusal`],
//! [`LeafSpec::decide`], [`LeafSpec::proposal_base`]). So each lane's
//! arithmetic is the scalar path's, bit for bit, whatever the batch.
//!
//! [`Rosenbrock`]: earthsci_integrator_solvers::rosenbrock::Rosenbrock

use super::*;
use crate::planned::wide::{self, WidePoint, WideResults, WideScope, WideState};
use crate::planned::PlannedOperator;
use earthsci_integrator_solvers::ros_lanes::{RosLanes, StaticLanes};

/// What a lane does next ([`LaneLeaf::next`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaneNext {
    /// The invocation reached its end, or ended with a return code.
    Done,
    /// A step attempt from the lane's time with its size: run it.
    Attempt,
}

/// The attempt in flight.
#[derive(Debug, Clone, Copy)]
struct Current {
    t: f64,
    h: f64,
    hc: f64,
    hc0: f64,
    is_stop: bool,
    tnew: f64,
}

/// One leaf invocation over `[t0, t1]` on a lane (see the module docs).
pub(crate) struct LaneLeaf<'a, T: Scalar> {
    leaf: &'a LeafSpec<T>,
    m: &'a Rosenbrock,
    /// `None` with fixed steps.
    ctrl: Option<&'a Controller>,
    b: Bound<'a, T>,
    held: RefCell<HeldFrozen>,
    lw: Option<LeafWork<T>>,
    /// The leaf's state vector.
    x: Vec<T>,
    /// The parameters: the run's own vector, borrowed, so that the
    /// documents find their forcing sets by its parameter scope (D260).
    p: crate::schedule::ExecParams<'a>,
    pbuf: BoundParamBuffer,
    args: CallArgs,
    t0: f64,
    t1: f64,
    out: LeafOutcome<T>,
    persist: LeafPersist,
    cache: Option<(f64, f64)>,
    t: f64,
    hctrl: f64,
    iter: u64,
    prev_accepted: bool,
    maxiters: u64,
    kpp_rule: bool,
    forms_ft: bool,
    /// The invocation's tolerances ([`LeafSpec::tolerances`]).
    tol: std::borrow::Cow<'a, Tolerances>,
    cur: Option<Current>,
    /// Whether the attempt in flight formed `f_t`.
    has_ft: bool,
    /// The current attempt's outcome, set by the kernel.
    outcome: Option<RosOutcome>,
    /// Whether the workspace holds `J(u_n, t_n)` of the step to attempt: the
    /// attempt before it was rejected ([`LeafSpec::keeps_jacobian`]).
    jac_kept: bool,
    /// The attempt's matrices, set before it.
    matrix: Matrix,
    /// The run of a trial's pair the attempt is a step of (D273).
    role: Option<(TrialRole, usize)>,
}

/// Where a step attempt's Jacobian and factors come from (D273).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Matrix {
    /// Its own Jacobian.
    Own,
    /// Its own, unless one formed at its point is kept (D219).
    AtPoint,
    /// The one kept from its point.
    Kept,
    /// Its own, which the trial's other steps then use.
    First,
    /// The trial start's.
    Start,
    /// The factors of the first run's step.
    Factors,
}

/// The fields of a [`LeafCall`] one invocation keeps.
#[derive(Debug, Clone, Copy)]
struct CallArgs {
    t0: f64,
    t1: f64,
    delta: f64,
    macro_dt: f64,
    macro_step: usize,
    tight_newton: bool,
}

impl CallArgs {
    /// The call the scalar loop would have, with parameters `p`.
    fn call<'c>(&self, p: &'c [f64]) -> LeafCall<'c> {
        LeafCall {
            p,
            t0: self.t0,
            t1: self.t1,
            delta: self.delta,
            macro_dt: self.macro_dt,
            stops: &[],
            no_reuse: &[],
            replay: None,
            record_stages: false,
            tight_newton: self.tight_newton,
            macro_step: self.macro_step,
            reuse_factor: None,
        }
    }
}

impl<T: Scalar> LeafSpec<T> {
    /// Whether an attempt after a rejection takes the rejected attempt's
    /// `J(u_n, t_n)` (spec/methods.md §4.2): the state, the time, the held
    /// inputs and the forcing at the step's start are the same, and so are
    /// the parameters unless one is bound to the attempt's own size.
    pub(crate) fn keeps_jacobian(&self) -> bool {
        !self.binds.iter().any(|b| b.1 == BindKind::Leaf)
    }

    /// Why this leaf cannot run as a lane of a lock-step batch (D232), or
    /// `None` when it can: see [`LaneLeaf`].
    pub(crate) fn lockstep_refusal(&self) -> Option<String> {
        let why = |s: &str| Some(format!("leaf {}: {s}", self.id));
        match &self.method {
            LeafMethod::Ros(m, _) if matches!(m.form, RosForm::Transformed { .. }) => {}
            _ => return why("not a transformed-form Rosenbrock method"),
        }
        if self.dt_mode != DtMode::Adaptive || self.controller.is_none() {
            return why("not adaptive");
        }
        self.lane_refusal()
    }

    /// Why this leaf cannot run as a lane of a batch of trials, or
    /// `None` when it can: fixed steps of a method in the transformed form.
    pub(crate) fn trial_lane_refusal(&self) -> Option<String> {
        let why = |s: &str| Some(format!("leaf {}: {s}", self.id));
        match &self.method {
            LeafMethod::Ros(m, _) if matches!(m.form, RosForm::Transformed { .. }) => {}
            _ => return why("not a transformed-form Rosenbrock method"),
        }
        if !matches!(self.dt_mode, DtMode::Fixed(_) | DtMode::Step) {
            return why("not of fixed steps");
        }
        self.lane_refusal()
    }

    fn lane_refusal(&self) -> Option<String> {
        let why = |s: &str| Some(format!("leaf {}: {s}", self.id));
        if self.scope.is_some() || self.unit.is_some() {
            return why("dt_scope units");
        }
        if self.dae.is_some() {
            return why("an index-1 DAE");
        }
        if self.integrand.is_some() {
            return why("an integrand");
        }
        if !self.frozen.is_empty() {
            return why("frozen operators");
        }
        if self.ops.iter().any(|o| !o.switches().is_empty()) {
            return why("switching surfaces");
        }
        None
    }
}

impl<'a, T: Scalar> LaneLeaf<'a, T> {
    /// Starts an invocation over `[t0, t1]` from the leaf state `x0` (the
    /// model state at the leaf's DOFs), as
    /// [`LeafSpec::invoke_global_sampled`] and the start of
    /// [`LeafSpec::invoke_with`] do: the KPP restart (D222) and the first
    /// step size. Its calls place the leaf state in `model`, the background,
    /// which other lanes share, and put back what was there
    /// ([`LeafSpec::bound_over`]). The leaf must pass
    /// [`LeafSpec::lockstep_refusal`]; call it inside the lane's cell scope
    /// (a first step estimated from the right-hand side evaluates it,
    /// alone).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin(
        leaf: &'a LeafSpec<T>,
        x0: &[T],
        model: &'a RefCell<&'a mut [T]>,
        mut persist: LeafPersist,
        p: crate::schedule::ExecParams<'a>,
        t0: f64,
        t1: f64,
        macro_dt: f64,
        macro_step: usize,
        tight_newton: bool,
    ) -> Result<Self, Error> {
        debug_assert!(leaf.lockstep_refusal().is_none() || leaf.trial_lane_refusal().is_none());
        let LeafMethod::Ros(m, _) = &leaf.method else {
            unreachable!("checked by lockstep_refusal")
        };
        let adaptive = leaf.dt_mode == DtMode::Adaptive;
        let ctrl = leaf.controller.as_ref().filter(|_| adaptive);
        debug_assert_eq!(ctrl.is_some(), adaptive);
        debug_assert_eq!(x0.len(), leaf.dofs.len());
        let mut lw = leaf.take_work(x0.len())?;
        lw.m.reset_nf();
        let mut x = std::mem::take(&mut lw.x);
        x.clear();
        x.extend_from_slice(x0);
        let delta = t1 - t0;
        let args = CallArgs {
            t0,
            t1,
            delta,
            macro_dt,
            macro_step,
            tight_newton,
        };
        let tol = {
            let u = model.borrow();
            leaf.tolerances(
                &|j| match leaf.dofs.binary_search(&j) {
                    Ok(i) => x0[i].to_f64(),
                    Err(_) => u[j].to_f64(),
                },
                u.len(),
                &args.call(&p),
            )?
        };
        let b = leaf.bound_over(model);
        let held = RefCell::new(HeldFrozen {
            held: std::mem::take(&mut persist.held),
            pending: Vec::new(),
        });
        let pbuf = leaf.bound_params(&p);
        let mut lane = LaneLeaf {
            leaf,
            m,
            ctrl,
            b,
            held,
            lw: Some(lw),
            x,
            p,
            pbuf,
            args,
            t0,
            t1,
            out: LeafOutcome {
                steps: Vec::new(),
                accepted: 0,
                rejected: 0,
                retcode: Retcode::Success,
                clips: Vec::new(),
                rhs_calls: 0,
                integral: 0.0,
                stage_data: Vec::new(),
                stop_states: Vec::new(),
                background: None,
                units: None,
                failure: None,
            },
            persist,
            cache: None,
            t: t0,
            hctrl: f64::NAN,
            iter: 0,
            prev_accepted: false,
            maxiters: leaf
                .maxiters
                .unwrap_or(if adaptive { 1_000_000 } else { u64::MAX }),
            kpp_rule: ctrl.is_some_and(|c| c.kind == ControllerKind::KPP),
            forms_ft: leaf.forms_ft(),
            tol,
            cur: None,
            has_ft: false,
            outcome: None,
            jac_kept: false,
            matrix: Matrix::Own,
            role: None,
        };
        lane.start();
        Ok(lane)
    }

    /// [`LeafSpec::invoke_with`] before its loop: the KPP restart and the
    /// first proposal.
    fn start(&mut self) {
        let leaf = self.leaf;
        let (t0, t1) = (self.t0, self.t1);
        let dtmin = leaf.dtmin;
        let dtmax = leaf.dtmax.unwrap_or(t1 - t0);
        if self.kpp_rule {
            self.persist.proposal = None;
            self.persist.ctrl = self.ctrl.map(|c| c.initial_state());
        }
        if self.ctrl.is_some() && self.persist.proposal.is_none() {
            let h0 = match leaf.dt0 {
                Some(d) => fix_dt(d, t0, dtmin, dtmax),
                None if self.kpp_rule => fix_dt(dtmin.max(1e-5), t0, dtmin, dtmax),
                None => {
                    let call = self.args.call(&self.p);
                    let pb = leaf.params(&self.p, self.pbuf.as_mut_slice(), Some(0.0), &call);
                    let inp = InitDtInput {
                        u0: &self.x,
                        t0,
                        dtmin,
                        dtmax: dtmax.min(t1 - t0),
                        tol: &self.tol,
                        order: leaf.method.order(),
                        small: 1e-6,
                    };
                    self.b.set_step(t0, inp.dtmax);
                    self.b.freeze(&self.x, pb, t0, inp.dtmax, &self.held);
                    let b = &self.b;
                    let (h0, nf) = initial_dt(&inp, &mut |o, uu, tt| b.rhs(o, uu, pb, tt));
                    self.out.rhs_calls += nf as u64;
                    h0
                }
            };
            self.persist.proposal = Some(h0);
        }
        self.hctrl = self.persist.proposal.unwrap_or(f64::NAN);
        self.prev_accepted = self.persist.ctrl.as_ref().is_some_and(|c| c.accepted_any);
    }

    /// The loop's head up to the next attempt: the end, the limits and
    /// return codes, and a skipped tiny stop step.
    pub(crate) fn next(&mut self) -> LaneNext {
        let leaf = self.leaf;
        let (dtmin, t1) = (leaf.dtmin, self.t1);
        let dtmax = leaf.dtmax.unwrap_or(t1 - self.t0);
        loop {
            if self.t >= t1 || self.out.retcode != Retcode::Success {
                return LaneNext::Done;
            }
            let t = self.t;
            // No interior stops: the next stop is the end.
            let ts = t1;
            let hc0 = match (self.ctrl, leaf.dt_mode) {
                (Some(_), _) => fix_dt(self.hctrl, t, dtmin, dtmax),
                (None, DtMode::Fixed(dt)) => dt,
                (None, _) => t1 - self.t0,
            };
            let hc = hc0;
            let (h, is_stop) = stop_rule(t, hc, ts);
            self.iter += 1;
            if let Some(rc) = leaf.attempt_refusal(
                h,
                self.iter,
                self.maxiters,
                self.ctrl.is_some(),
                false,
                self.kpp_rule,
                self.prev_accepted,
                t,
                ts,
            ) {
                self.out.retcode = rc;
                return LaneNext::Done;
            }
            let tnew = if is_stop { ts } else { t + h };
            if is_stop && h < eps_f64(t) {
                let step = Accepted {
                    t,
                    h,
                    tk1: None,
                    clip: None,
                    stop: None,
                };
                self.accept(step);
                self.t = tnew;
                continue;
            }
            self.cur = Some(Current {
                t,
                h,
                hc,
                hc0,
                is_stop,
                tnew,
            });
            self.outcome = None;
            self.has_ft = false;
            leaf.begin_attempt();
            return LaneNext::Attempt;
        }
    }

    fn accept(&mut self, step: Accepted) {
        let leaf = self.leaf;
        let mut lw = self.lw.take().expect("a lane's workspace");
        let call = self.args.call(&self.p);
        let LeafWork { m: w, fsal, .. } = &mut lw;
        leaf.accept(
            &call,
            &mut self.out,
            &mut None,
            (w, fsal),
            self.pbuf.as_mut_slice(),
            &mut self.cache,
            &mut self.x,
            step,
            &mut None,
            None,
        )
        .expect("lock-step leaves do not sample");
        self.lw = Some(lw);
    }

    fn cur(&self) -> Current {
        self.cur.expect("an attempt in flight")
    }

    fn ros(&mut self) -> &mut RosWork<T> {
        self.lw
            .as_mut()
            .and_then(LeafWork::ros)
            .expect("a Rosenbrock lane's workspace")
    }

    fn ros_ref(&self) -> &RosWork<T> {
        match self.lw.as_ref().map(|lw| &lw.m) {
            Some(MethodWork::Ros(w)) => w,
            _ => unreachable!("a Rosenbrock lane's workspace"),
        }
    }

    /// The attempt's Jacobian and factors where the lane is a step of a
    /// trial whose steps share them (D273): the trial start's Jacobian,
    /// and in the second run of a pair the factors of the first's step.
    pub(crate) fn share(&mut self) {
        self.matrix = Matrix::Own;
        self.role = None;
        let id = self.leaf.id.as_str();
        if self.ctrl.is_some() {
            return;
        }
        if with_trial::<T, _>(|_| ()).is_none() {
            if reuses_at_point::<T>() {
                self.matrix = Matrix::AtPoint;
            }
            return;
        }
        let c = self.cur();
        self.role = trial_role_step::<T>(id);
        let start = trial_start_jacobian::<T>(id);
        let factors = match self.role {
            Some((TrialRole::Second(pair), k)) => take_trial_factor::<T>(id, pair, k, c.t, c.h),
            _ => None,
        };
        self.matrix = match (factors, start) {
            (Some(lu), _) => {
                crate::lanes::count(&TRIAL_FACTOR_STATS[1], 1);
                self.ros().reuse_trial_factors(lu);
                Matrix::Factors
            }
            (None, Some(start)) => {
                self.ros().jac.clone_from(&start);
                Matrix::Start
            }
            (None, None) => Matrix::First,
        };
        if self.shares() {
            crate::profile::count(id, crate::profile::Counter::JacobianReuses, 1);
            crate::lanes::count(&JAC_REUSE_STATS[1], 1);
        }
    }

    fn shares(&self) -> bool {
        matches!(self.matrix, Matrix::Kept | Matrix::Start | Matrix::Factors)
    }

    /// Takes the kept Jacobian of the attempt's own point, when there is one
    /// (D219); its inputs are frozen by now.
    pub(crate) fn take_kept(&mut self) {
        if !matches!(self.matrix, Matrix::AtPoint) {
            return;
        }
        let (t, id) = (self.cur().t, self.leaf.id.as_str());
        let (b, p) = (&self.b, &self.p);
        let mut kept = None;
        b.model(&self.x, &[], |state, _| {
            kept = trial_jacobian(id, state, t, p, |held| b.held_key_matches(held));
        });
        if let Some(kept) = kept {
            self.ros().jac.clone_from(&kept.matrix);
            self.matrix = Matrix::Kept;
            crate::profile::count(id, crate::profile::Counter::JacobianReuses, 1);
            crate::lanes::count(&JAC_REUSE_STATS[1], 1);
        }
    }

    /// Whether the attempt evaluates its Jacobian.
    pub(crate) fn forms_jacobian(&self) -> bool {
        !self.shares()
    }

    /// Whether the attempt is to be made again with its own Jacobian and
    /// factors: on shared ones it was singular or left a non-finite state.
    pub(crate) fn again(&mut self) -> bool {
        if !self.shares() {
            return false;
        }
        let singular = self.outcome == Some(RosOutcome::Singular);
        let lw = self.lw.as_ref().expect("a lane's workspace");
        if !singular && matches!(self.matrix, Matrix::Kept) {
            return false;
        }
        if !singular && lw.m.unew().iter().all(|x| x.to_f64().is_finite()) {
            return false;
        }
        if !singular {
            crate::lanes::count(&TRIAL_FACTOR_STATS[4], 1);
        }
        self.matrix = Matrix::Own;
        self.role = None;
        self.outcome = None;
        true
    }

    /// The attempt's parameters, its forcing step and its held inputs
    /// (`take`'s start): one evaluation of the batch.
    pub(crate) fn freeze(&mut self) {
        let c = self.cur();
        let call = self.args.call(&self.p);
        let pb = self
            .leaf
            .params(&self.p, self.pbuf.as_mut_slice(), Some(c.h), &call);
        self.b.set_step(c.t, c.h);
        self.b.freeze(&self.x, pb, c.t, c.h, &self.held);
    }

    /// Whether some operator holds inputs, so [`LaneLeaf::freeze`]
    /// evaluates.
    pub(crate) fn freezes(&self) -> bool {
        self.b.holds.is_some()
    }

    /// The parameters of the attempt's calls.
    fn pb(&self) -> &[f64] {
        if self.leaf.binds.is_empty() {
            &self.p
        } else {
            self.pbuf.as_slice()
        }
    }

    /// `J(u_n, t_n)` into the workspace: one evaluation of the batch.
    pub(crate) fn jac(&mut self) {
        let c = self.cur();
        let mut lw = self.lw.take().expect("a lane's workspace");
        let w = lw.ros().expect("a Rosenbrock lane's workspace");
        self.b.jac(&mut w.jac, &self.x, self.pb(), c.t);
        // A round runs a lane twice; the second pass is the evaluation.
        if !crate::lanes::round_collecting() {
            if let (Matrix::AtPoint, Some(held)) = (&self.matrix, self.b.held_key()) {
                self.b.model(&self.x, &[], |state, _| {
                    save_trial_jacobian(&self.leaf.id, state, c.t, &self.p, held, &w.jac);
                });
            }
            crate::profile::count(&self.leaf.id, crate::profile::Counter::Jacobians, 1);
            let reuses = reuses_at_point::<T>() || with_trial::<T, _>(|_| ()).is_some();
            if self.ctrl.is_none() && reuses {
                crate::lanes::count(&JAC_REUSE_STATS[0], 1);
            }
        }
        self.lw = Some(lw);
    }

    /// Whether the attempt forms `f_t`.
    pub(crate) fn forms_ft(&self) -> bool {
        self.forms_ft
    }

    /// `f_t(u_n, t_n)` into the workspace: one evaluation of the batch.
    pub(crate) fn ft(&mut self) {
        let c = self.cur();
        let mut lw = self.lw.take().expect("a lane's workspace");
        let w = lw.ros().expect("a Rosenbrock lane's workspace");
        self.b.ft(w.ft_mut(), &self.x, self.pb(), c.t);
        self.lw = Some(lw);
        self.has_ft = true;
    }

    /// Stage `i`'s `f` into the workspace, counted: one evaluation of the
    /// batch.
    pub(crate) fn rhs(&mut self, i: usize) {
        let c = self.cur();
        let ti = self.m.stage_time(i, c.t, c.h);
        let mut lw = self.lw.take().expect("a lane's workspace");
        let w = lw.ros().expect("a Rosenbrock lane's workspace");
        let (fs, y) = w.stage_rhs_io(i);
        self.b.rhs(fs, y, self.pb(), ti);
        self.lw = Some(lw);
    }

    /// The time and the state of stage `i`'s evaluation.
    fn stage(&self, i: usize) -> (f64, &[T]) {
        let c = self.cur();
        (self.m.stage_time(i, c.t, c.h), &self.ros_ref().y[i])
    }

    /// Counts stage `i`'s evaluation, as the scalar step does after it.
    pub(crate) fn count_rhs(&mut self) {
        self.ros().nf += 1;
    }

    /// `σI − J` factored, unless the attempt has the factors of its pair's
    /// first run; `false` when singular.
    pub(crate) fn factor(&mut self) -> bool {
        if matches!(self.matrix, Matrix::Factors) {
            return true;
        }
        let h = self.cur().h;
        let m = self.m;
        self.count_factorization();
        self.keep_start_jacobian();
        m.factor_formed(self.ros(), h).is_some()
    }

    /// Keeps the Jacobian the trial's other steps then use.
    fn keep_start_jacobian(&mut self) {
        if matches!(self.matrix, Matrix::First) {
            let t = self.cur().t;
            save_trial_start_jacobian(&self.leaf.id, t, &self.ros().jac);
        }
    }

    fn count_factorization(&self) {
        crate::profile::count(&self.leaf.id, crate::profile::Counter::Factorizations, 1);
    }

    /// `U_0 = u_n`.
    pub(crate) fn stage_start(&mut self) {
        let mut lw = self.lw.take().expect("a lane's workspace");
        let w = lw.ros().expect("a Rosenbrock lane's workspace");
        w.y[0].copy_from_slice(&self.x);
        self.lw = Some(lw);
    }

    pub(crate) fn stage_state(&mut self, i: usize) {
        let m = self.m;
        m.stage_state(self.ros(), i);
    }

    pub(crate) fn stage_solve(&mut self, i: usize) {
        let h = self.cur().h;
        let (m, has_ft) = (self.m, self.has_ft);
        m.stage_solve(self.ros(), i, h, has_ft);
    }

    /// The step's end and its error norm.
    pub(crate) fn finish(&mut self) {
        let leaf = self.leaf;
        let m = self.m;
        let mut lw = self.lw.take().expect("a lane's workspace");
        let w = lw.ros().expect("a Rosenbrock lane's workspace");
        let mut norm =
            |e: &[f64], un: &[T], unew: &[T]| leaf.error_norm_noting(&self.tol, e, un, unew);
        let norm: Option<&mut NormFn<'_, T>> = match self.ctrl {
            Some(_) => Some(&mut norm),
            None => None,
        };
        let o = m.finish(w, &self.x, norm);
        self.lw = Some(lw);
        self.outcome = Some(o);
        // The first run of a pair keeps its factors for the second's step
        // of the same index.
        if self.matrix != Matrix::Factors {
            let c = self.cur();
            match self.role {
                Some((TrialRole::First(pair), k)) => {
                    crate::lanes::count(&TRIAL_FACTOR_STATS[0], 1);
                    let lu = self.ros().take_trial_factors();
                    put_trial_factor(&leaf.id, pair, k, (lu, c.h, c.t));
                }
                Some((TrialRole::Second(_), _)) => {
                    crate::lanes::count(&TRIAL_FACTOR_STATS[2], 1);
                }
                _ => {}
            }
        }
    }

    /// `W` was singular: nothing else is computed.
    pub(crate) fn singular(&mut self) {
        self.outcome = Some(RosOutcome::Singular);
    }

    /// After the attempt: the domain, the controller's decision and, when
    /// accepted, the step's bookkeeping (the scalar loop after `take`).
    pub(crate) fn decide(&mut self) {
        let leaf = self.leaf;
        let c = self.cur.take().expect("an attempt in flight");
        let (e, singular) = match self.outcome.take().expect("the attempt ran") {
            RosOutcome::Singular => (None, true),
            RosOutcome::Done(e) => (e, false),
        };
        leaf.end_attempt(e);
        let lw = self.lw.as_ref().expect("a lane's workspace");
        let violation = !singular
            && ((leaf.violates(lw.m.unew()) && !leaf.domain.as_ref().is_some_and(|d| d.clip))
                || leaf.stage_violates(&lw.m));
        let Some(ctrl) = self.ctrl else {
            self.decide_fixed(c, singular, violation);
            return;
        };
        let cs = self
            .persist
            .ctrl
            .as_mut()
            .expect("adaptive leaf has controller state");
        match leaf.decide(ctrl, cs, e, singular, false, violation, c.h) {
            Decided::Reject(hn) => {
                self.out.rejected += 1;
                self.jac_kept = leaf.keeps_jacobian();
                self.hctrl = hn;
                self.prev_accepted = false;
                return;
            }
            Decided::Accept(ev, e) => {
                let dtmax = leaf.dtmax.unwrap_or(self.t1 - self.t0);
                let fix = |h: f64, t: f64| fix_dt(h, t, leaf.dtmin, dtmax);
                let hb = proposal_base(
                    false,
                    c.is_stop,
                    self.prev_accepted,
                    c.h,
                    c.hc,
                    c.hc0,
                    c.t,
                    fix,
                );
                let prop = ctrl.accept(cs, &ev, e, hb);
                self.hctrl = fix((c.tnew + prop) - c.tnew, c.tnew);
            }
        }
        self.take_step(c);
    }

    /// A fixed step cannot shrink: it is taken or ends the invocation.
    fn decide_fixed(&mut self, c: Current, singular: bool, violation: bool) {
        let leaf = self.leaf;
        let lw = self.lw.as_ref().expect("a lane's workspace");
        if singular || lw.m.unew().iter().any(|x| !x.is_finite()) {
            self.out.retcode = Retcode::Unstable;
            let step = (self.out.accepted + 1, c.t, c.h);
            let nonfinite = leaf
                .dof_names
                .nonfinite(&leaf.dofs, &self.x, lw.m.unew(), step);
            self.out.failure = unstable_failure(singular, nonfinite, step);
        } else if violation {
            self.out.retcode = Retcode::DomainViolation;
        } else {
            self.take_step(c);
        }
    }

    /// The attempt is accepted.
    fn take_step(&mut self, c: Current) {
        let leaf = self.leaf;
        let mut lw = self.lw.take().expect("a lane's workspace");
        let clip = leaf.clip(lw.m.unew_mut());
        self.lw = Some(lw);
        let step = Accepted {
            t: c.t,
            h: c.h,
            tk1: Some(c.t),
            clip,
            stop: None,
        };
        self.accept(step);
        self.held.borrow_mut().commit();
        self.prev_accepted = true;
        self.jac_kept = false;
        self.t = c.tnew;
    }

    /// Ends the invocation: the persistent state, the counts, and the
    /// leaf's state written into `x` (the end of
    /// [`LeafSpec::invoke_with`] and of
    /// [`LeafSpec::invoke_global_sampled`]; the leaf has no integrand).
    /// Returns the outcome and the persistent state.
    pub(crate) fn end(mut self, x: &mut [T]) -> (LeafOutcome<T>, LeafPersist) {
        let leaf = self.leaf;
        debug_assert!(leaf.integrand.is_none());
        if self.ctrl.is_some() {
            self.persist.proposal = Some(self.hctrl);
        }
        self.persist.held = self.held.into_inner().held;
        let mut lw = self.lw.take().expect("a lane's workspace");
        self.out.rhs_calls += lw.m.nf() as u64;
        x.copy_from_slice(&self.x);
        lw.x = std::mem::take(&mut self.x);
        leaf.put_work(lw);
        (self.out, self.persist)
    }
}

/// Documents shared by all attempts of a batch, separately for each call.
#[derive(Default)]
pub(crate) struct Stages<'a> {
    rhs: Option<Vec<wide::WideStage<'a>>>,
    jac: Option<Vec<wide::WideStage<'a>>>,
}

impl<'a> Stages<'a> {
    pub(crate) fn new<T: Scalar>(
        mut leaves: impl Iterator<Item = &'a LeafSpec<T>>,
        sets: &[String],
        cells: impl Iterator<Item = &'a [i32]> + Clone,
    ) -> Self {
        let first = leaves.next().expect("nonempty batch");
        if T::NAME != "f64"
            || first.ops.len() > wide::MAX_DOCUMENTS
            || !first.binds.is_empty()
            || !leaves.all(|leaf| {
                leaf.binds.is_empty()
                    && leaf.ops.len() == first.ops.len()
                    && leaf
                        .ops
                        .iter()
                        .zip(&first.ops)
                        .all(|(a, b)| Arc::ptr_eq(a, b))
            })
        {
            return Self::default();
        }
        let docs = |call| {
            first
                .ops
                .iter()
                .map(|op| {
                    op.as_any()?.downcast_ref::<PlannedOperator>()?.wide_stage(
                        call,
                        sets,
                        cells.clone(),
                    )
                })
                .collect()
        };
        Self {
            rhs: docs(Call::Rhs),
            jac: docs(Call::Jac),
        }
    }
}

thread_local! {
    /// The [`StaticLanes`] no batch of the thread is using, by scalar type.
    static FACTORS: RefCell<Vec<Box<dyn Any>>> = const { RefCell::new(Vec::new()) };
}

/// A batch's [`StaticLanes`], the thread's from one batch to the next: once
/// every pattern and batch size has come, a batch asks the allocator for no
/// storage of factors.
pub(crate) struct KeptFactors<T: Scalar>(Option<Box<StaticLanes<T>>>);

impl<T: Scalar> KeptFactors<T> {
    pub(crate) fn take() -> Self {
        let kept = FACTORS.with_borrow_mut(|f| {
            let last = f.iter().rposition(|f| f.is::<StaticLanes<T>>())?;
            f.remove(last).downcast().ok()
        });
        KeptFactors(Some(kept.map_or_else(Box::default, |mut f: Box<_>| {
            StaticLanes::drop_ended(&mut f);
            f
        })))
    }

    pub(crate) fn get(&mut self) -> &mut StaticLanes<T> {
        self.0.as_mut().expect("held until dropped")
    }
}

impl<T: Scalar> Drop for KeptFactors<T> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            // The thread's storage is gone when the thread is ending.
            let _ = FACTORS.try_with(|kept| kept.borrow_mut().push(f));
        }
    }
}

/// The host's lock-step execution of a Rosenbrock attempt over a batch of
/// [`LaneLeaf`]s (D232): each evaluation is one round of the batch
/// ([`crate::lanes::round`]), every lane's evaluation at its cells served
/// together in lane-program calls. The algebra is each lane's own, but for the
/// factorizations and solves of `static_block_lu`, which run over all lanes
/// together ([`StaticLanes`]) with each lane's bits.
pub(crate) struct HostLanes<'l, 'a, T: Scalar, S> {
    pub lanes: &'l mut [Option<LaneLeaf<'a, T>>],
    /// The lanes' factors when `static_block_lu` serves them together.
    pub factors: &'l mut StaticLanes<T>,
    /// Enters lane `l`'s group scope, and the scope of its faults or those of
    /// its trial, for the duration of its evaluations.
    pub scope: &'l dyn Fn(usize) -> S,
    /// The documents the lanes' stages evaluate ahead; none in a batch of
    /// trials, whose lanes hold inputs and steps of their own.
    pub stages: &'l Stages<'l>,
    /// Each lane's group and its cells.
    pub group: &'l dyn Fn(usize) -> (usize, &'l [i32]),
    /// The first lane whose evaluation failed in a shared call and not alone.
    pub broken: Option<(usize, String)>,
    /// Whether the lanes are a direct driver's, each with its own step.
    pub direct: bool,
    /// The lanes a call of a direct driver keeps the width of, the ended ones
    /// masked.
    pub batch: Option<usize>,
}

impl<'a, T: Scalar, S> HostLanes<'_, 'a, T, S> {
    fn lane(&mut self, l: usize) -> &mut LaneLeaf<'a, T> {
        self.lanes[l].as_mut().expect("an active lane")
    }

    /// `f` for lane `l`, within its trial's scopes when it is in one.
    fn within<R>(&mut self, l: usize, f: impl Fn(&mut LaneLeaf<'a, T>) -> R) -> R {
        let scope = self.scope;
        let lane = self.lane(l);
        let _s = lane.ctrl.is_none().then(|| scope(l));
        f(lane)
    }

    fn round(&mut self, ls: &[usize], f: impl Fn(&mut LaneLeaf<'a, T>)) {
        let scope = self.scope;
        let lanes = &mut *self.lanes;
        // The lanes run one leaf, which binds the same parameters in each.
        let first = ls.first().and_then(|&l| lanes[l].as_ref());
        let own = first.map_or(Vec::new(), |r| r.leaf.binds.iter().map(|b| b.0).collect());
        let run = |l: usize| {
            let _s = scope(l);
            f(lanes[l].as_mut().expect("an active lane"));
        };
        if self.direct {
            crate::lanes::round_of_lanes(ls, own, self.batch, run);
        } else {
            crate::lanes::round(ls, run);
        }
    }

    /// Runs `f`, which makes the evaluation `call` of the leaf's operators at
    /// the time and state `at`, for the lanes `ls`. Their documents are
    /// evaluated first, for all of them in shared calls, and `f` takes each
    /// lane's values ([`WideScope`]). Where a document cannot be, the
    /// evaluation is a [`Self::round`], in which `f` runs twice.
    fn evaluate(
        &mut self,
        ls: &[usize],
        call: Call,
        at: impl for<'r> Fn(&'r LaneLeaf<'a, T>) -> (f64, &'r [T]),
        f: impl Fn(&mut LaneLeaf<'a, T>),
    ) {
        let Some(results) = self.wide(ls, call, at) else {
            return self.round(ls, f);
        };
        let results = std::rc::Rc::new(results);
        crate::profile::round(ls.len());
        for (k, &l) in ls.iter().enumerate() {
            let _s = (self.scope)(l);
            let _wide = WideScope::enter(&results, k);
            f(self.lane(l));
            if let Some(e) = wide::take_broken() {
                self.broken.get_or_insert((l, e));
            }
        }
    }

    /// The values of the operators' documents for the evaluation `call` of
    /// the lanes `ls` at the times and states `at`, or `None` where one of
    /// them is not to be evaluated ahead of the lanes.
    fn wide(
        &self,
        ls: &[usize],
        call: Call,
        at: impl for<'r> Fn(&'r LaneLeaf<'a, T>) -> (f64, &'r [T]),
    ) -> Option<Vec<WideResults>> {
        let docs = match call {
            Call::Jac => self.stages.jac.as_ref()?,
            _ => self.stages.rhs.as_ref()?,
        };
        if crate::forcing::holds_pinned() {
            return None;
        }
        let (_, model) = self.lanes[ls[0]].as_ref()?.b.step_over()?;
        let model = model.borrow();
        let store = crate::handed::Store::default();
        let points: Vec<WidePoint<'_, T>> = ls
            .iter()
            .map(|&l| {
                let lane = self.lanes[l].as_ref().expect("an active lane");
                let (group, cell) = (self.group)(l);
                let (t, own) = at(lane);
                let u = WideState::Over {
                    model: &model,
                    dofs: &lane.leaf.dofs,
                    own,
                };
                Some(WidePoint {
                    column: 0,
                    group,
                    u,
                    cell,
                    p: lane.pb(),
                    t,
                    store: &store,
                    invariants: None,
                    own: &[],
                    step: Some(lane.b.step_over()?.0),
                })
            })
            .collect::<Option<_>>()?;
        Some(docs.iter().map(|doc| doc.evaluate(&points)).collect())
    }
}

impl<T: Scalar, S> RosLanes for HostLanes<'_, '_, T, S> {
    fn begin(&mut self, ls: &[usize]) {
        // A lane whose operators hold no inputs evaluates nothing here.
        let mut freezes = Vec::new();
        for &l in ls {
            let lane = self.lane(l);
            if lane.freezes() {
                freezes.push(l);
            } else {
                lane.freeze();
            }
        }
        if !freezes.is_empty() {
            self.round(&freezes, LaneLeaf::freeze);
        }
    }
    fn jac(&mut self, ls: &[usize]) {
        // A step attempted again after a rejection starts at the same state.
        let ls: Vec<usize> = (ls.iter().copied())
            .filter(|&l| !self.lane(l).jac_kept)
            .collect();
        for &l in &ls {
            self.within(l, LaneLeaf::take_kept);
        }
        let forming: Vec<usize> = (ls.iter().copied())
            .filter(|&l| self.lane(l).forms_jacobian())
            .collect();
        if !forming.is_empty() {
            self.evaluate(
                &forming,
                Call::Jac,
                |lane| (lane.cur().t, &lane.x),
                LaneLeaf::jac,
            );
        }
    }
    fn factor(&mut self, ls: &[usize]) -> Vec<bool> {
        // The second run of a trial's pair has the factors of the first's.
        let lanes = &*self.lanes;
        let lane = |l: usize| lanes[l].as_ref().expect("an active lane");
        let forming = || (ls.iter().copied()).filter(|&l| lane(l).matrix != Matrix::Factors);
        let works = forming().map(|l| (l, lane(l).ros_ref(), lane(l).cur().h));
        let m = lane(ls[0]).m;
        if let Some(ok) = self.factors.factor(m, works) {
            let mut ok = ok.to_vec();
            let formed: Vec<usize> = forming().collect();
            // Lanes that solve with factors of their own solve apart, and the
            // first run of a pair hands its factors on.
            let apart = formed.len() < ls.len();
            for (i, &l) in formed.iter().enumerate() {
                let lane = self.lanes[l].as_mut().expect("an active lane");
                if apart || matches!(lane.role, Some((TrialRole::First(_), _))) {
                    self.factors.give(i, lane.ros());
                }
                lane.count_factorization();
                self.within(l, |lane| lane.keep_start_jacobian());
            }
            if apart {
                self.factors.leave();
                let mut of = formed.iter().zip(&ok).peekable();
                let all = ls
                    .iter()
                    .map(|&l| of.next_if(|f| *f.0 == l).is_none_or(|f| *f.1));
                ok = all.collect();
            }
            return ok;
        }
        ls.iter()
            .map(|&l| self.within(l, LaneLeaf::factor))
            .collect()
    }
    fn singular(&mut self, ls: &[usize]) {
        for &l in ls {
            self.lane(l).singular();
        }
    }
    fn ft(&mut self, ls: &[usize]) {
        let with: Vec<usize> = ls
            .iter()
            .copied()
            .filter(|&l| self.lane(l).forms_ft())
            .collect();
        if !with.is_empty() {
            self.round(&with, LaneLeaf::ft);
        }
    }
    fn stage_start(&mut self, ls: &[usize]) {
        for &l in ls {
            self.lane(l).stage_start();
        }
    }
    fn stage_state(&mut self, ls: &[usize], i: usize) {
        for &l in ls {
            self.lane(l).stage_state(i);
        }
    }
    fn rhs(&mut self, ls: &[usize], i: usize) {
        self.evaluate(ls, Call::Rhs, |lane| lane.stage(i), |lane| lane.rhs(i));
        for &l in ls {
            self.lane(l).count_rhs();
        }
    }
    fn stage_solve(&mut self, ls: &[usize], i: usize) {
        let m = self.lane(ls[0]).m;
        let mut next = ls.iter().copied().peekable();
        let works = self.lanes.iter_mut().enumerate().filter_map(|(l, lane)| {
            next.next_if_eq(&l)?;
            let lane = lane.as_mut().expect("an active lane");
            let (h, has_ft) = (lane.cur().h, lane.has_ft);
            Some((l, lane.ros(), h, has_ft))
        });
        if self.factors.stage_solve(m, i, works) {
            return;
        }
        for &l in ls {
            self.lane(l).stage_solve(i);
        }
    }
    fn finish(&mut self, ls: &[usize]) {
        for &l in ls {
            self.within(l, LaneLeaf::finish);
        }
    }
}

#[test]
fn wide_stages_require_a_program_for_every_document_and_room_for_each_bit() {
    use crate::schedule::RunSpec;
    use earthsci_integrator_planner::{astdiff::AstDiffBands, plan_in_memory, Options};
    use serde_json::json;

    let model = json!({
        "esm":"1.3.0", "metadata":{"name":"stage-eligibility"},
        "index_sets":{"cell":{"kind":"interval","size":2}},
        "solver":{"time_span":{"start":0,"end":1}},
        "models":{
            "A":{"variables":{"u":{"type":"unknown","shape":["cell"],"default":1.0}},
                 "equations":[{"lhs":{"op":"D","args":["u"],"wrt":"t"},"rhs":"u"}]},
            "B":{"variables":{"v":{"type":"unknown","default":1.0}},
                 "equations":[{"lhs":{"op":"D","args":["v"],"wrt":"t"},"rhs":"v"}]}
        }
    });
    let config = json!({
        "esm_integrator":"0.1.0","model":"model.esm",
        "operators":{"a":{"select":{"components":"A"}},"b":{"select":{"components":"B"}}},
        "schedule":{"sequence":[
            {"leaf":"a","alg":"ForwardEuler","dt":"step"},
            {"leaf":"b","alg":"ForwardEuler","dt":"step"}
        ]},
        "step":{"dt":1}
    });
    let plan = plan_in_memory(
        "case.run.json",
        &serde_json::to_vec(&config).unwrap(),
        &serde_json::to_vec(&model).unwrap(),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap();
    let plan = crate::planned::load_plan_files::<f64>(&plan.files().unwrap()).unwrap();
    let mut spec = RunSpec::with_problem(plan.problem, &plan.run_config, plan.tspan, None).unwrap();
    let scalar = spec.schedule.leaves[1].ops[0].clone();
    let leaf = &mut spec.schedule.leaves[0];
    let eligible = |leaf: &LeafSpec<f64>| {
        Stages::new(
            [leaf, leaf].into_iter(),
            &["cell".into()],
            [&[1][..], &[2][..]].into_iter(),
        )
        .rhs
        .is_some()
    };
    assert!(eligible(leaf));
    leaf.ops.push(scalar);
    assert!(!eligible(leaf));
    leaf.ops.pop();
    let op = leaf.ops[0].clone();
    leaf.ops.resize(64, op.clone());
    assert!(eligible(leaf));
    leaf.ops.push(op);
    assert!(!eligible(leaf));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A batch has the storage of the thread's batch before it, and a batch
    /// within another its own.
    #[test]
    fn a_thread_keeps_its_factors() {
        let at = |f: &mut KeptFactors<f64>| std::ptr::from_ref(f.get()) as usize;
        let mut a = KeptFactors::<f64>::take();
        let outer = at(&mut a);
        let inner = at(&mut KeptFactors::take());
        assert_ne!(inner, outer);
        KeptFactors::<f32>::take();
        drop(a);
        assert_eq!(at(&mut KeptFactors::take()), outer);
        let (mut a, mut b) = (KeptFactors::take(), KeptFactors::take());
        assert_eq!([at(&mut a), at(&mut b)], [outer, inner]);
    }
}
