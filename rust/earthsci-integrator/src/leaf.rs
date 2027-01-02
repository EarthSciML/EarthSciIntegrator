//! A leaf: advances the sum of its operators over one interval with one
//! method (spec/run-config.md §4.2, spec/methods.md).
//!
//! The method is a [`LeafMethod`]: explicit Runge–Kutta, Rosenbrock, or an
//! implicit method (SDIRK/ESDIRK, the θ-method, IMEX Euler). All share the
//! step loop below (landing on stops, control, domain, return codes).

use crate::forcing::{StageHoldScope, StepHolds, StepScope, StepSpan};
use crate::operator::{
    Call, ForcingKind, JacOverScratch, MatrixStorage, MuPair, Operator, Structure,
};
use crate::planned::{
    BlockOffsets, BoundParamBuffer, ColumnPoints, PlannedOperator, StaticOffsets,
};
use crate::tape::{LeafPersist, Retcode};
use crate::{Error, Scalar};
use earthsci_integrator_solvers::controller::{Controller, ControllerKind, Decision};
use earthsci_integrator_solvers::erk::{ErkForm, ErkWork, ExplicitRk};
use earthsci_integrator_solvers::implicit::{
    Implicit, ImplicitForm, ImplicitOutcome, ImplicitWork, NewtonMode, Part,
};
use earthsci_integrator_solvers::initdt::{initial_dt, InitDtInput};
use earthsci_integrator_solvers::linalg::{
    CellBlockLayout, ColumnLayout, LinearSolver, LinsolveKind, ReducedScatter,
};
use earthsci_integrator_solvers::norm::{error_norm, Tolerances};
use earthsci_integrator_solvers::rosenbrock::{RosForm, RosOutcome, RosWork, Rosenbrock};
use earthsci_integrator_solvers::scalar::eps_f64;
use earthsci_integrator_solvers::{NormFn, RhsFn};
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex, Weak};

#[path = "leaf_lanes.rs"]
pub(crate) mod lanes;

/// The leaf's method.
#[derive(Debug, Clone)]
pub enum LeafMethod {
    /// Explicit Runge–Kutta (spec/methods.md §3).
    Erk(ExplicitRk),
    /// Rosenbrock (spec/methods.md §4), with the leaf's linear solver.
    Ros(Rosenbrock, LinsolveKind),
    /// SDIRK/ESDIRK, θ-method or IMEX Euler (spec/methods.md §5–§6), with the
    /// leaf's linear solver.
    Imp(Implicit, LinsolveKind),
}

impl LeafMethod {
    /// Operator calls the method's forward step needs from an operator
    /// (operator-interface.md §3): `ft` only from operators that depend on
    /// `t`, and only when the method reads `f_t`. `op_in_w` says whether the
    /// operator's Jacobian enters the method's `W`: every operator except an
    /// IMEX Euler leaf's explicit-part operators.
    pub fn forward_calls(&self, op_depends_on_t: bool, op_in_w: bool) -> Vec<Call> {
        match self {
            LeafMethod::Erk(_) => vec![Call::Rhs],
            LeafMethod::Ros(m, _) => {
                let mut v = vec![Call::Rhs, Call::Jac];
                if m.uses_ft() && op_depends_on_t {
                    v.push(Call::Ft);
                }
                v
            }
            LeafMethod::Imp(m, _) => {
                if m.w_gamma().is_some() && op_in_w {
                    vec![Call::Rhs, Call::Jac]
                } else {
                    vec![Call::Rhs]
                }
            }
        }
    }
    /// Operator calls the method's adjoint step needs from an operator
    /// (spec/adjoint.md §3): Rosenbrock adds `hess_u` (unless the operator
    /// is linear in `u`, where it is zero), `hess_p`, and the `ft_vjp_*`
    /// of operators that depend on `t`. SDIRK, θ-method and IMEX Euler
    /// adjoints refactor `W` at the converged stages, so they add `jac`;
    /// linearized IMEX Euler is a one-stage Rosenbrock adjoint and adds the
    /// second-order calls (spec/adjoint.md §4.3–§4.5). The implicit families
    /// ask `jac` and the second-order calls only of operators in `W`
    /// (`op_in_w`, as for [`forward_calls`](Self::forward_calls)).
    pub fn adjoint_calls(
        &self,
        wrt_p: bool,
        op_depends_on_t: bool,
        op_linear: bool,
        op_in_w: bool,
    ) -> Vec<Call> {
        let mut v = vec![Call::VjpU];
        if wrt_p {
            v.push(Call::VjpP);
        }
        if let LeafMethod::Imp(m, _) = self {
            if m.w_gamma().is_some() && op_in_w {
                v.push(Call::Jac);
            }
            if op_in_w
                && matches!(
                    m.form,
                    ImplicitForm::ImexEuler {
                        linearized: true,
                        ..
                    }
                )
            {
                if !op_linear {
                    v.push(Call::HessU);
                }
                if wrt_p {
                    v.push(Call::HessP);
                }
            }
        }
        if let LeafMethod::Ros(m, _) = self {
            if !op_linear {
                v.push(Call::HessU);
            }
            if wrt_p {
                v.push(Call::HessP);
            }
            if m.uses_ft() && op_depends_on_t {
                v.push(Call::FtVjpU);
                if wrt_p {
                    v.push(Call::FtVjpP);
                }
            }
        }
        v
    }
    /// Whether the method has an error estimate.
    pub fn adaptive(&self) -> bool {
        match self {
            LeafMethod::Erk(m) => m.adaptive(),
            LeafMethod::Ros(m, _) => m.adaptive(),
            LeafMethod::Imp(m, _) => m.adaptive(),
        }
    }
    /// The method's order (for the first step).
    pub fn order(&self) -> u32 {
        match self {
            LeafMethod::Erk(m) => m.order,
            LeafMethod::Ros(m, _) => m.order,
            LeafMethod::Imp(m, _) => m.order,
        }
    }
}

/// What can differ between two leaf calls of one grouped subcycle's group,
/// besides the time and the held inputs (D289): everything else in the model
/// state and the parameters is a constant of the group's invocation
/// (spec/methods.md §18.4), so a key that leaves it out decides the same.
#[derive(Debug, Default)]
pub(crate) struct GroupVaries {
    /// The model state's DOFs the group's nodes write.
    pub(crate) state: Vec<usize>,
    /// The unbound parameters its nodes write or its sequences set to an
    /// increment.
    pub(crate) params: Vec<usize>,
}

/// A Jacobian and where it was formed, compared bit for bit: the state and
/// the unbound parameters at the scope's [`GroupVaries`], the time and the
/// held inputs (D219, D284, D289).
struct JacAt<T> {
    u: Vec<u64>,
    t: u64,
    p: Vec<u64>,
    /// [`Bound::held_key`].
    held: Vec<u64>,
    /// The whole state and parameters, to check in unit tests that what
    /// the key leaves out is the same wherever it matches.
    #[cfg(test)]
    whole: (Vec<u64>, Vec<u64>),
    matrix: MatrixStorage<T>,
}

struct LeafJacobians<T> {
    // The second half must not evict the trial start used by retries.
    start: Option<Rc<JacAt<T>>>,
    recent: Option<Rc<JacAt<T>>>,
    /// The Jacobian at the trial's start, when `at_start`; otherwise only the
    /// memory of the one of a trial before.
    trial_start: Option<Rc<MatrixStorage<T>>>,
    at_start: bool,
    /// `reuse_jacobian: "trial"` (D273): the factors of `σI − J` the
    /// first run of a pair formed, with the start and size of the step
    /// they were formed for, by the pair and the step's index in the run,
    /// until the second run takes them or ends.
    factors: HashMap<(u64, usize), (LinearSolver<T>, f64, f64)>,
}

impl<T> Default for LeafJacobians<T> {
    fn default() -> Self {
        LeafJacobians {
            start: None,
            recent: None,
            trial_start: None,
            at_start: false,
            factors: HashMap::new(),
        }
    }
}

/// The state of a [`JacReuseScope`]: everything a grouped trial's leaves
/// reuse, by the leaf's node id, and dropped with the scope.
struct TrialJacobians<T> {
    start: u64,
    /// What a kept Jacobian's key compares under `reuse_jacobian: true`.
    /// `None` under `"trial"`, which finds its Jacobian without a key:
    /// without a list no point matches, and none is kept.
    varies: Option<Arc<GroupVaries>>,
    /// `reuse_jacobian: "trial"` (D273): every step of the trial uses the
    /// start's Jacobian, and steps of one size its factors.
    trial: bool,
    leaves: HashMap<String, LeafJacobians<T>>,
    /// The place in a pair of the run in progress (D273), the steps each
    /// leaf has begun in it, and the pairs begun in this scope.
    role: TrialRole,
    steps: HashMap<String, usize>,
    pairs: u64,
}

impl<T> Default for TrialJacobians<T> {
    fn default() -> Self {
        TrialJacobians {
            start: 0,
            varies: None,
            trial: false,
            leaves: HashMap::new(),
            role: TrialRole::Own,
            steps: HashMap::new(),
            pairs: 0,
        }
    }
}

/// What `of` has for `leaf`, whose name is only copied the first time.
fn of_leaf<'a, V: Default>(of: &'a mut HashMap<String, V>, leaf: &str) -> &'a mut V {
    if !of.contains_key(leaf) {
        of.insert(leaf.to_owned(), V::default());
    }
    of.get_mut(leaf).expect("inserted above")
}

/// How a grouped subcycle's Rosenbrock leaves reuse Jacobians over a trial
/// (`tolerance.reuse_jacobian`, spec/methods.md §18.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JacobianReuse {
    /// `false`: every step forms its own.
    Off,
    /// `true` (D219): a Jacobian is reused at the same start point.
    Start,
    /// `"trial"` (D273): every step of a trial uses the trial start's
    /// Jacobian, and the steps of one size share its factorization.
    Trial,
}

/// A run's place in a grouped trial under `reuse_jacobian: "trial"`
/// (D273): its steps factor their own `W`, or it is the first or the
/// second run of a pair (the halves of a trial or of a location iterate),
/// whose second run's steps take the factors of the first's steps of the
/// same index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrialRole {
    Own,
    First(u64),
    Second(u64),
}

thread_local! {
    /// The typed Jacobians of trials from the current substep start (D219).
    static JAC_REUSE: RefCell<Option<Box<dyn Any>>> = const { RefCell::new(None) };
    /// Those of scopes that ended, for the next ones to use the memory of.
    static JAC_SPARE: RefCell<Vec<Box<dyn Any>>> = const { RefCell::new(Vec::new()) };
}

/// Retains the first and the most recent Jacobian per leaf until a grouped
/// subcycle accepts a pair from `start` (D219). The matrices are owned by
/// the scope, since pooled workspaces can be used by another run.
pub(crate) struct JacReuseScope(Option<Box<dyn Any>>);

impl JacReuseScope {
    pub(crate) fn enter<T: Scalar>(
        start: f64,
        mode: JacobianReuse,
        varies: Arc<GroupVaries>,
    ) -> Self {
        debug_assert!(mode != JacobianReuse::Off);
        let mut cache = JAC_SPARE
            .with(|s| s.borrow_mut().pop())
            .filter(|c| c.is::<TrialJacobians<T>>())
            .unwrap_or_else(|| Box::new(TrialJacobians::<T>::default()));
        let c = (cache.downcast_mut::<TrialJacobians<T>>()).expect("of this scalar type");
        c.start = start.to_bits();
        c.trial = mode == JacobianReuse::Trial;
        c.varies = (mode == JacobianReuse::Start).then_some(varies);
        c.role = TrialRole::Own;
        c.pairs = 0;
        c.steps.values_mut().for_each(|n| *n = 0);
        for leaf in c.leaves.values_mut() {
            (leaf.start, leaf.recent, leaf.at_start) = (None, None, false);
            leaf.factors.clear();
        }
        JacReuseScope(JAC_REUSE.with(|c| c.replace(Some(cache))))
    }

    /// Under D273, the first run of a new pair while the guard lives.
    /// `None` under the other modes. The scope must be the current one.
    pub(crate) fn first_run<T: Scalar>(&self) -> Option<TrialRunScope<T>> {
        TrialRunScope::enter(|c| {
            c.pairs += 1;
            TrialRole::First(c.pairs)
        })
    }

    /// Under D273, the second run of the pair begun last.
    pub(crate) fn second_run<T: Scalar>(&self) -> Option<TrialRunScope<T>> {
        TrialRunScope::enter(|c| TrialRole::Second(c.pairs))
    }
}

/// Exchanges the calling thread's trial Jacobians with `parked`, those of a
/// lane that is not running: a batch does so before and after a lane's code.
pub(crate) fn swap_trial_jacobians(parked: &mut Option<Box<dyn Any>>) {
    JAC_REUSE.with(|c| std::mem::swap(&mut *c.borrow_mut(), parked));
}

impl Drop for JacReuseScope {
    fn drop(&mut self) {
        let prev = self.0.take();
        let ended = JAC_REUSE.with(|c| std::mem::replace(&mut *c.borrow_mut(), prev));
        JAC_SPARE.with(|s| s.borrow_mut().extend(ended));
    }
}

/// The current [`JacReuseScope`]'s state under D273; `None` without a scope
/// or under another mode.
fn with_trial<T: Scalar, R>(f: impl FnOnce(&mut TrialJacobians<T>) -> R) -> Option<R> {
    JAC_REUSE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let c = cache.as_mut()?.downcast_mut::<TrialJacobians<T>>()?;
        c.trial.then(|| f(c))
    })
}

/// Whether the current [`JacReuseScope`] reuses a Jacobian at the point it
/// was formed at (D219).
fn reuses_at_point<T: Scalar>() -> bool {
    JAC_REUSE.with(|cache| {
        (cache.borrow().as_ref())
            .and_then(|c| c.downcast_ref::<TrialJacobians<T>>())
            .is_some_and(|c| c.varies.is_some())
    })
}

/// A run of a pair (D273): the scope's runs are outside a pair again when it
/// drops.
pub(crate) struct TrialRunScope<T: Scalar>(std::marker::PhantomData<T>);

impl<T: Scalar> TrialRunScope<T> {
    fn enter(role: impl FnOnce(&mut TrialJacobians<T>) -> TrialRole) -> Option<Self> {
        with_trial::<T, _>(|c| {
            c.role = role(c);
            c.steps.values_mut().for_each(|n| *n = 0);
        })
        .map(|()| TrialRunScope(std::marker::PhantomData))
    }
}

impl<T: Scalar> Drop for TrialRunScope<T> {
    fn drop(&mut self) {
        with_trial::<T, _>(|c| {
            if let TrialRole::Second(pair) = c.role {
                for leaf in c.leaves.values_mut() {
                    leaf.factors.retain(|&(p, _), _| p != pair);
                }
            }
            c.role = TrialRole::Own;
        });
    }
}

/// The process's counts of Rosenbrock Jacobians in step-doubling trials
/// with `reuse_jacobian` (D219): formed and reused.
static JAC_REUSE_STATS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// The process's counts of `W` factorizations under `reuse_jacobian:
/// "trial"` (D273): by the first run of a pair, taken by the second, and
/// formed by the second (its first run's step failed or took fewer steps).
static TRIAL_FACTOR_STATS: [std::sync::atomic::AtomicU64; 5] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// D273: whether a step from `t` of size `h` may take the factors formed
/// for a step from `tf` of size `hf`: the sizes agree to the rounding of
/// the times they are computed from. The halves of `[a, b]` are
/// `m − a` and `b − m` with `m = fl(a + fl(b − a)/2)`; both differences are
/// exact (Sterbenz) away from `t = 0`, so they differ by twice the rounding
/// of `m`, at most `2u|m|` with `u = ε/2`; a run of more than one step
/// sizes each step as a difference of times as well. The bound is
/// `2ε·max(|t| + |h|, |tf| + |hf|)`, which admits that and nothing else:
/// a step cut by an interior stop, or a different count of steps in the
/// two runs, factors its own.
pub(crate) fn same_trial_step_size(t: f64, h: f64, tf: f64, hf: f64) -> bool {
    let scale = (t.abs() + h.abs()).max(tf.abs() + hf.abs());
    (h - hf).abs() <= 2.0 * f64::EPSILON * scale
}

/// [`TRIAL_FACTOR_STATS`]: (first runs' factorizations, taken by second
/// runs, second runs' own).
pub fn trial_factor_stats() -> (u64, u64, u64) {
    let l = |k: usize| TRIAL_FACTOR_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    (l(0), l(1), l(2))
}

/// [`TRIAL_FACTOR_STATS`]: (second runs' steps whose first-run factors were
/// for another size, steps on a reused matrix that left a non-finite state
/// and were taken again with their own Jacobian and factors).
pub fn trial_factor_refusals() -> (u64, u64) {
    let l = |k: usize| TRIAL_FACTOR_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    (l(3), l(4))
}

/// [`JAC_REUSE_STATS`]: (formed, reused).
pub fn jacobian_reuse_stats() -> (u64, u64) {
    let l = |k: usize| JAC_REUSE_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    (l(0), l(1))
}

fn trial_jacobian<T: Scalar>(
    leaf: &str,
    u: &[T],
    t: f64,
    p: &[f64],
    mut held_matches: impl FnMut(&[u64]) -> bool,
) -> Option<Rc<JacAt<T>>> {
    JAC_REUSE.with(|cache| {
        let cache = cache.borrow();
        let entries = cache.as_ref()?.downcast_ref::<TrialJacobians<T>>()?;
        let entry = entries.leaves.get(leaf)?;
        let GroupVaries { state, params } = entries.varies.as_deref()?;
        let found = entry.start.iter().chain(&entry.recent).find(|jac| {
            jac.t == t.to_bits()
                && held_matches(&jac.held)
                && jac
                    .u
                    .iter()
                    .zip(state)
                    .all(|(&a, &j)| a == u[j].to_bits_u64())
                && jac.p.iter().zip(params).all(|(&a, &j)| a == p[j].to_bits())
        });
        #[cfg(test)]
        if let Some(jac) = found {
            let (state, params) = &jac.whole;
            assert!(
                state.iter().copied().eq(u.iter().map(|x| x.to_bits_u64()))
                    && params.iter().copied().eq(p.iter().map(|x| x.to_bits())),
                "a kept Jacobian's key matches where the state or a parameter outside it differs"
            );
        }
        found.cloned()
    })
}

/// Under D273, the leaf's Jacobian at the trial start, when formed.
fn trial_start_jacobian<T: Scalar>(leaf: &str) -> Option<Rc<MatrixStorage<T>>> {
    with_trial::<T, _>(|c| {
        let kept = c.leaves.get(leaf).filter(|l| l.at_start)?;
        kept.trial_start.clone()
    })
    .flatten()
}

fn save_trial_start_jacobian<T: Scalar>(leaf: &str, t: f64, jac: &MatrixStorage<T>) {
    with_trial::<T, _>(|c| {
        if t.to_bits() == c.start {
            let kept = of_leaf(&mut c.leaves, leaf);
            kept.at_start = true;
            match kept.trial_start.as_mut().and_then(Rc::get_mut) {
                Some(to) => to.clone_from(jac),
                None => kept.trial_start = Some(Rc::new(jac.clone())),
            }
        }
    });
}

/// Under D273, the role of the run in progress and the index of this leaf's
/// step in it.
fn trial_role_step<T: Scalar>(leaf: &str) -> Option<(TrialRole, usize)> {
    with_trial::<T, _>(|c| {
        let begun = of_leaf(&mut c.steps, leaf);
        *begun += 1;
        (c.role, *begun - 1)
    })
}

/// Under D273, takes the factors the first run of `pair` formed at its
/// step `k`, when they were formed for a step of the size of this one from
/// `t` of size `h` ([`same_trial_step_size`]); otherwise drops them.
fn take_trial_factor<T: Scalar>(
    leaf: &str,
    pair: u64,
    k: usize,
    t: f64,
    h: f64,
) -> Option<LinearSolver<T>> {
    let (lu, hf, tf) =
        with_trial::<T, _>(|c| c.leaves.get_mut(leaf)?.factors.remove(&(pair, k))).flatten()?;
    if same_trial_step_size(t, h, tf, hf) {
        Some(lu)
    } else {
        crate::lanes::count(&TRIAL_FACTOR_STATS[3], 1);
        None
    }
}

fn put_trial_factor<T: Scalar>(leaf: &str, pair: u64, k: usize, lu: (LinearSolver<T>, f64, f64)) {
    with_trial::<T, _>(|c| {
        of_leaf(&mut c.leaves, leaf).factors.insert((pair, k), lu);
    });
}

fn save_trial_jacobian<T: Scalar>(
    leaf: &str,
    u: &[T],
    t: f64,
    p: &[f64],
    held: Vec<u64>,
    jac: &MatrixStorage<T>,
) {
    JAC_REUSE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let entries = cache
            .as_mut()
            .and_then(|c| c.downcast_mut::<TrialJacobians<T>>())
            .expect("the grouped trial has a Jacobian cache");
        let Some(varies) = entries.varies.as_deref() else {
            return;
        };
        let GroupVaries { state, params } = varies;
        let entry = of_leaf(&mut entries.leaves, leaf);
        let at = Rc::new(JacAt {
            u: state.iter().map(|&j| u[j].to_bits_u64()).collect(),
            t: t.to_bits(),
            p: params.iter().map(|&j| p[j].to_bits()).collect(),
            held,
            #[cfg(test)]
            whole: (
                u.iter().map(|x| x.to_bits_u64()).collect(),
                p.iter().map(|x| x.to_bits()).collect(),
            ),
            matrix: jac.clone(),
        });
        for (key, whole) in [(at.u.len(), u.len()), (at.p.len(), p.len())] {
            if key == whole && whole > 0 {
                crate::profile::domain_copy("a kept Jacobian's key", whole);
            }
        }
        crate::profile::record_jacobian_key(at.u.len() + at.p.len());
        if at.t == entries.start && entry.start.is_none() {
            entry.start = Some(Rc::clone(&at));
        }
        entry.recent = Some(at);
    })
}

/// How the leaf chooses its substeps (spec/run-config.md §4.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DtMode {
    /// Adaptive under `control`.
    Adaptive,
    /// Fixed substeps of this size, the last shortened to land on the end.
    Fixed(f64),
    /// One step of the node's Δ.
    Step,
    /// One step of the time since the leaf last ran (Δ without `every`).
    Accumulated,
}

/// Which step a `bind_dt` binding gives (spec/run-config.md §4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindKind {
    Leaf,
    Node,
    Macro,
}

/// `domain` of a leaf (spec/methods.md §11).
#[derive(Debug, Clone)]
pub struct DomainSpec {
    /// Listed DOFs, ascending.
    pub dofs: Vec<usize>,
    /// `on_violation: "clip"`; otherwise `reject`.
    pub clip: bool,
    /// `check_stages` (Rosenbrock only): stage states are checked too.
    pub check_stages: bool,
}

/// A leaf's DOF list, with an identity that changes whenever the list does.
///
/// It reads as a `[usize]`. A change goes through [`LeafDofs::set`] or
/// [`LeafDofs::modify`], each of which gives the list a fresh id drawn from
/// a process-wide counter. Two lists with the same id therefore hold the
/// same DOFs, so buffers built for a DOF list can check in O(1) that they
/// still fit, where comparing the DOFs costs a pass over a model-sized list.
/// A clone keeps its id, which stays sound because neither copy can change
/// without taking a new one.
#[derive(Debug, Clone)]
pub struct LeafDofs {
    dofs: Vec<usize>,
    id: u64,
}

static NEXT_DOFS_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_dofs_id() -> u64 {
    NEXT_DOFS_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl LeafDofs {
    pub fn new(dofs: Vec<usize>) -> Self {
        LeafDofs {
            dofs,
            id: next_dofs_id(),
        }
    }

    /// The list's identity: equal ids mean equal lists.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn as_slice(&self) -> &[usize] {
        &self.dofs
    }

    /// Replace the list.
    pub fn set(&mut self, dofs: Vec<usize>) {
        self.dofs = dofs;
        self.id = next_dofs_id();
    }

    /// Change the list in place.
    pub fn modify<R>(&mut self, f: impl FnOnce(&mut Vec<usize>) -> R) -> R {
        self.id = next_dofs_id();
        f(&mut self.dofs)
    }
}

impl From<Vec<usize>> for LeafDofs {
    fn from(dofs: Vec<usize>) -> Self {
        LeafDofs::new(dofs)
    }
}

impl FromIterator<usize> for LeafDofs {
    fn from_iter<I: IntoIterator<Item = usize>>(iter: I) -> Self {
        LeafDofs::new(iter.into_iter().collect())
    }
}

impl<'a> IntoIterator for &'a LeafDofs {
    type Item = &'a usize;
    type IntoIter = std::slice::Iter<'a, usize>;
    fn into_iter(self) -> Self::IntoIter {
        self.dofs.iter()
    }
}

impl std::ops::Deref for LeafDofs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.dofs
    }
}

impl PartialEq for LeafDofs {
    fn eq(&self, other: &Self) -> bool {
        self.dofs == other.dofs
    }
}

impl PartialEq<Vec<usize>> for LeafDofs {
    fn eq(&self, other: &Vec<usize>) -> bool {
        &self.dofs == other
    }
}

/// A built leaf.
pub struct LeafSpec<T: Scalar> {
    /// Node id.
    pub id: String,
    pub ops: Vec<Arc<dyn Operator<T>>>,
    /// The leaf's DOFs: the union of its operators' writes, ascending, as
    /// model-state indices. The leaf's state vector is the model state at
    /// these DOFs, in this order (operator-interface.md §1, §8.2): leaf
    /// index `i` is model DOF `dofs[i]`.
    pub dofs: LeafDofs,
    /// The length of the model state.
    pub n_model: usize,
    /// The leaf's uniform structure over its state vector. A block-diagonal
    /// block has the leaf's species only. Mixed banded leaves describe their
    /// storage through `column_layout`.
    pub structure: Structure,
    /// The banded solver's full layout, including staggered and frozen-only DOFs.
    pub column_layout: Option<Arc<ColumnLayout>>,
    /// The leaf's mixed-shape cell blocks (D179).
    pub cell_layout: Option<Arc<CellBlockLayout>>,
    pub block_reduction: Option<Arc<earthsci_integrator_solvers::reduction::BlockReduction>>,
    /// `static_block_lu`'s pattern and elimination order of the leaf's
    /// blocks (D246); `None` for the other solvers.
    pub static_pattern: Option<Arc<earthsci_integrator_solvers::static_block::StaticBlockPattern>>,
    pub alg: String,
    pub method: LeafMethod,
    pub(crate) ros_end_value: bool,
    pub dt_mode: DtMode,
    /// Tolerances over the leaf's state vector.
    pub tol: Tolerances,
    /// What a named `control.abstol` gives of `tol`, evaluated once at each
    /// invocation's start (spec/run-config.md §4.2,
    /// [`LeafSpec::tolerances`]).
    pub named_abstol: Option<Arc<crate::abstol::NamedAbstol>>,
    pub controller: Option<Controller>,
    pub dt0: Option<f64>,
    pub dtmin: f64,
    pub dtmax: Option<f64>,
    pub maxiters: Option<u64>,
    /// The domain, its DOFs as indices into the leaf's state vector.
    pub domain: Option<DomainSpec>,
    /// `(parameter index, binding)`.
    pub binds: Vec<(usize, BindKind)>,
    /// The integrand `ψ(u) = Σ_{j ∈ dofs} w·u_j` of a functional over
    /// `time`, as `(dofs, w)` with `dofs` indices into the leaf's state
    /// vector, when this leaf integrates its auxiliary state
    /// (spec/adjoint.md §2.1, D26).
    pub integrand: Option<(Vec<usize>, f64)>,
    /// The DOFs of the integrand of a functional over `time` that the leaf
    /// does not advance, as model-state indices, ascending: constants of
    /// the leaf, so each invocation over `[t0, t1]` adds `w·u_j·(t1 − t0)`
    /// to the integral, and its adjoint adds `w·(t1 − t0)` to `λ_j`
    /// (spec/adjoint.md §2.1; operator-interface.md §1). The weight is the
    /// integrand's. Empty unless the leaf integrates a functional.
    pub integrand_const: Vec<usize>,
    /// IMEX Euler: per operator, whether it is in the implicit part
    /// (run-config §4.5); empty for other methods.
    pub imex_implicit: Vec<bool>,
    /// The calls made of each of `ops` then of each of `frozen`: in a
    /// group, by any leaf of its child that has the operator, because a
    /// trial keeps an operator's held inputs for all of them.
    pub(crate) calls: Vec<Vec<Call>>,
    /// Workspaces kept across invocations, one per invocation in flight.
    pub work: Mutex<Vec<LeafWork<T>>>,
    /// The model-state buffers of [`Bound`], kept across invocations, one
    /// per invocation in flight.
    pub bound_work: Mutex<Vec<BoundWork<T>>>,
    /// `dt_scope` `cell` or `shard` (spec/partitioning.md §2.3, §2.4): the
    /// leaf integrates units, each with its own controller; `None` for
    /// `global`.
    pub scope: Option<Arc<crate::scope::ScopePlan<T>>>,
    /// Set on a unit leaf of a scoped leaf ([`crate::scope`]).
    pub unit: Option<UnitState<T>>,
    /// An index-1 DAE's algebraic rows and consistent initialization
    /// (spec/methods.md §14), else `None`.
    pub dae: Option<crate::algebraic::DaeSpec<T>>,
    /// The leaf's `frozen` operators (spec/run-config.md §4.6, D145): each
    /// step evaluates their sum once at its start state and adds it, as a
    /// constant, to every stage's right-hand side (WRF `rk_addtend_dry`).
    pub frozen: Vec<Arc<dyn Operator<T>>>,
    /// Per frozen operator, `Some((period, phase))` for an entry with
    /// `every` (`hold: "tendency"`): re-evaluated only on steps that contain
    /// a firing time `phase + k·period`, and held in between (D145).
    pub frozen_every: Vec<Option<(f64, f64)>>,
    /// Names of the model DOFs, for the message of a fixed-step leaf
    /// whose new state is not finite ([`DofNames::describe`]).
    pub dof_names: Arc<DofNames>,
}

/// A unit leaf's link to its operators and its re-sharding signal
/// (spec/partitioning.md §6.2).
pub struct UnitState<T> {
    /// Points the unit leaf's operators at a unit.
    pub target: Box<dyn crate::scope::UnitTarget<T>>,
    /// Under `shard`, the signal: empty under `cell`.
    pub signal: Mutex<UnitSignal>,
    /// The unit's cells.
    pub ncells: usize,
}

/// A `shard` unit's re-sharding signal (spec/partitioning.md §6.2).
#[derive(Debug, Default)]
pub struct UnitSignal {
    /// `R_c` of each of the unit's cells, in the unit's cell order: set from
    /// the leaf's persistent state before the unit's integration, each
    /// attempt's ratios added to it in attempt order, and read back after.
    pub r: Vec<f64>,
    /// The current attempt's candidate: each cell's sum of squared ratios
    /// of the norm that gave the largest value so far (the first on a tie),
    /// and that value; `None` before the attempt's first error norm.
    cand: Vec<f64>,
    best: Option<f64>,
    scratch: Vec<f64>,
}

impl UnitSignal {
    /// The signal of a unit of `m` cells under `shard`, or none (`m = 0`).
    pub fn new(m: usize) -> UnitSignal {
        UnitSignal {
            r: vec![0.0; m],
            cand: vec![0.0; m],
            best: None,
            scratch: vec![0.0; m],
        }
    }
}

/// A scoped leaf invocation's per-unit records (spec/partitioning.md §11).
#[derive(Debug, Clone)]
pub enum UnitOutcome {
    Cells(crate::tape::UnitCounts),
    Shards(Vec<crate::tape::ShardRecord>),
}

/// A leaf's step workspace: the method's, and the stored
/// first-same-as-last value (spec/methods.md §3.3).
pub struct LeafWork<T> {
    m: MethodWork<T>,
    fsal: Vec<T>,
    /// A partial leaf's state vector over one invocation, and its value at
    /// the invocation's start ([`LeafSpec::invoke_global_sampled`]).
    x: Vec<T>,
    x0: Vec<T>,
    /// The leaf's DOFs as runs ([`dof_runs`]), for the gather and scatter
    /// of `x`, with the id ([`LeafDofs::id`]) of the DOF list they are of;
    /// 0, which no list has, before they are first formed.
    runs: Vec<(usize, usize, usize)>,
    runs_of: u64,
}

impl<T> LeafWork<T> {
    /// The Rosenbrock workspace, for a Rosenbrock leaf.
    pub fn ros(&mut self) -> Option<&mut RosWork<T>> {
        match &mut self.m {
            MethodWork::Ros(w) => Some(w),
            _ => None,
        }
    }
    /// The implicit-method workspace, for an SDIRK, θ-method or IMEX leaf.
    pub fn imp(&mut self) -> Option<&mut ImplicitWork<T>> {
        match &mut self.m {
            MethodWork::Imp(w) => Some(w),
            _ => None,
        }
    }
}

/// The method's workspace.
pub enum MethodWork<T> {
    Erk(ErkWork<T>),
    Ros(Box<RosWork<T>>),
    Imp(Box<ImplicitWork<T>>),
}

impl<T: Scalar> MethodWork<T> {
    fn unew(&self) -> &[T] {
        match self {
            MethodWork::Erk(w) => &w.unew,
            MethodWork::Ros(w) => &w.unew,
            MethodWork::Imp(w) => &w.unew,
        }
    }
    fn unew_mut(&mut self) -> &mut Vec<T> {
        match self {
            MethodWork::Erk(w) => &mut w.unew,
            MethodWork::Ros(w) => &mut w.unew,
            MethodWork::Imp(w) => &mut w.unew,
        }
    }
    fn has_fend(&self) -> bool {
        match self {
            MethodWork::Erk(w) => w.has_fend,
            MethodWork::Ros(w) => w.has_fend,
            MethodWork::Imp(_) => false,
        }
    }
    fn fend_mut(&mut self) -> &mut Vec<T> {
        match self {
            MethodWork::Erk(w) => &mut w.fend,
            MethodWork::Ros(w) => &mut w.fend,
            MethodWork::Imp(w) => &mut w.fend,
        }
    }
    /// Stage states.
    fn y(&self) -> &[Vec<T>] {
        match self {
            MethodWork::Erk(w) => &w.y,
            MethodWork::Ros(w) => &w.y,
            MethodWork::Imp(w) => &w.y,
        }
    }
    /// Rosenbrock stage increments, implicit stage unknowns `z_i` (none
    /// for explicit methods).
    fn k(&self) -> &[Vec<T>] {
        match self {
            MethodWork::Erk(_) => &[],
            MethodWork::Ros(w) => &w.k,
            MethodWork::Imp(w) => &w.z,
        }
    }
    fn nf(&self) -> usize {
        match self {
            MethodWork::Erk(w) => w.nf,
            MethodWork::Ros(w) => w.nf,
            MethodWork::Imp(w) => w.nf,
        }
    }
    fn reset_nf(&mut self) {
        match self {
            MethodWork::Erk(w) => w.nf = 0,
            MethodWork::Ros(w) => w.nf = 0,
            MethodWork::Imp(w) => w.nf = 0,
        }
    }
}

/// What one step attempt produced, for the step loop.
struct Attempt {
    /// The scaled error, when wanted.
    e: Option<f64>,
    /// The time the first stage's `f` was evaluated at.
    tk1: f64,
    /// `W` was singular (spec/methods.md §4.2); nothing else was computed.
    singular: bool,
    /// A Newton solve failed (spec/methods.md §5.2).
    newton_fail: bool,
}

mod step_record {
    /// One accepted step as the adjoint needs it.
    #[derive(Debug, Clone)]
    pub struct StepRecord<T, P> {
        pub t: f64,
        pub h: f64,
        /// Parameters the step's evaluations saw, including bindings and switching shifts.
        pub p: P,
        /// Stage states: Butcher `U_i`; Shu–Osher `u^(j)`, `j = 0..s`;
        /// Rosenbrock `U_i` (`U_1 = u_n`); SDIRK the converged `Z_i`; θ-method
        /// and IMEX Euler `[u_n, u_{n+1}]`.
        pub y: Vec<Vec<T>>,
        /// Rosenbrock stage increments `k_i`; implicit stage unknowns `z_i`
        /// (linearized IMEX Euler: its increment); empty for explicit methods.
        pub k: Vec<Vec<T>>,
        /// The DOFs the clip after the step zeroed, if it clipped.
        pub clip: Option<Vec<usize>>,
        /// The time the first stage was evaluated at: `t_n`, or `t_{n−1} + h_{n−1}`
        /// when it was the stored first-same-as-last value (spec/methods.md §3.3).
        pub tk1: f64,
        /// A stop step shorter than eps(|t|), accepted without computing it
        /// (spec/methods.md §10): the identity.
        pub skipped: bool,
        /// What the replay kept of a Rosenbrock step for its adjoint.
        pub kept: Option<Box<crate::kept_steps::KeptStep<T>>>,
    }
}

pub(crate) use step_record::StepRecord;

/// One accepted step with its full parameter vector.
pub type StepData<T> = StepRecord<T, Vec<f64>>;

pub(crate) type CompactStepData<T> = StepRecord<T, crate::planned::StepParams>;

impl<T> CompactStepData<T> {
    pub(crate) fn into_full(self) -> StepData<T> {
        let StepRecord {
            t,
            h,
            p,
            y,
            k,
            clip,
            tk1,
            skipped,
            kept,
        } = self;
        StepData {
            t,
            h,
            p: p.into_vec(),
            y,
            k,
            clip,
            tk1,
            skipped,
            kept,
        }
    }
}

/// The recorded steps and clip masks of a leaf invocation.
pub type Replay<'a> = (&'a [[f64; 2]], &'a [(usize, Vec<usize>)]);

/// Arguments of one invocation.
pub struct LeafCall<'a> {
    pub p: &'a [f64],
    pub t0: f64,
    pub t1: f64,
    /// The node's Δ.
    pub delta: f64,
    /// The macro step.
    pub macro_dt: f64,
    /// Interior stops in `(t0, t1)`, ascending (output times).
    pub stops: &'a [f64],
    /// Stops at which the forcing changes (refresh times), ascending: a
    /// step ending at one does not reuse its last stage as the next step's
    /// first, which is evaluated with the new epoch's forcing
    /// (operator-interface.md §8.4.1).
    pub no_reuse: &'a [f64],
    /// Replay: the recorded steps and clip masks; the controller is off.
    pub replay: Option<Replay<'a>>,
    /// Replay of a `dt_scope: shard` leaf: each shard's recorded steps, in
    /// shard order (spec/partitioning.md §11). `replay` then holds the clips
    /// of all shards, by step index within a shard.
    pub replay_shards: Option<&'a [crate::tape::ShardRecord]>,
    /// Keep the stage values of every accepted step for the adjoint.
    pub record_stages: bool,
    /// Converge implicit stages to roundoff: the frozen-tape replay of the
    /// finite-difference check (spec/adjoint.md §7.2).
    pub tight_newton: bool,
    /// The index of the macro step the invocation is in (re-sharding,
    /// spec/partitioning.md §6.2).
    pub macro_step: usize,
    /// A linearized θ-step's reuse group (D199): a step may reuse the
    /// factorization an earlier step of the same group made with the same
    /// step size. `None` factors at every step.
    pub reuse_factor: Option<u64>,
}

/// Observe a model state immediately after an accepted interior stop.
pub(crate) type StopSample<'a, T> = dyn FnMut(f64, &[T]) -> Result<(), Error> + Send + 'a;

/// What one invocation did.
#[derive(Debug, Clone)]
pub struct LeafOutcome<T> {
    pub steps: Vec<[f64; 2]>,
    pub accepted: u64,
    pub rejected: u64,
    pub retcode: Retcode,
    pub clips: Vec<(usize, Vec<usize>)>,
    pub rhs_calls: u64,
    /// The increment of the integrated auxiliary state `q` over the
    /// invocation (zero unless the leaf has an integrand).
    pub integral: f64,
    pub stage_data: Vec<StepData<T>>,
    /// The state on landing at each interior stop.
    pub stop_states: Vec<(f64, Vec<T>)>,
    /// The model state at the invocation's start, the leaf's constants,
    /// when stages are recorded and the leaf advances part of the state
    /// (operator-interface.md §1).
    pub background: Option<Vec<T>>,
    /// Per-unit records of a scoped leaf.
    pub units: Option<UnitOutcome>,
    /// Under a scoped leaf, the unit that gave a non-success return code
    /// (its cell or shard, spec/partitioning.md §2.3) and why its operators
    /// failed, when they recorded a reason.
    pub failure: Option<String>,
}

/// Names model DOFs in diagnostics: each state's first canonical DOF,
/// extents and name, in the canonical order of spec/plan.md §2 (states by
/// name, each array's cells column-major), and, where a problem has no
/// extents (the hand-written toys), the variable name of each DOF.
#[derive(Debug, Clone, Default)]
pub struct DofNames {
    /// `(first DOF, extents, name)`, ascending by first DOF.
    states: Vec<(usize, Vec<usize>, String)>,
    /// The variable name of each DOF, when there are no extents.
    variables: Vec<String>,
}

impl DofNames {
    /// From a problem's state extents and per-DOF variable names.
    pub fn new(
        extents: &std::collections::BTreeMap<String, (usize, Vec<usize>)>,
        variables: &[String],
    ) -> Self {
        let mut states: Vec<(usize, Vec<usize>, String)> = extents
            .iter()
            .map(|(name, (first, ext))| (*first, ext.clone(), name.clone()))
            .collect();
        states.sort_by_key(|s| s.0);
        // A DOF's variable name is read only where no state holds the DOF.
        // When the states hold every DOF one after another from 0 (a plan's
        // canonical layout), it is never read and is not kept: a grouped
        // subcycle builds a leaf, and these names, for each of its groups.
        let mut next = 0;
        let mut contiguous = true;
        for (first, ext, _) in &states {
            contiguous &= *first == next;
            next = first + ext.iter().product::<usize>().max(1);
        }
        let variables = if contiguous && next >= variables.len() {
            Vec::new()
        } else {
            variables.to_vec()
        };
        DofNames { states, variables }
    }

    /// Model DOF `dof` as `name[i, j, …]`, the cell's 1-based indices along
    /// the state's index sets (column-major: the first index varies
    /// fastest), `name` for a scalar state, or `DOF n` when it is unnamed.
    pub fn describe(&self, dof: usize) -> String {
        let at = self.states.partition_point(|s| s.0 <= dof);
        if at > 0 {
            let (first, ext, name) = &self.states[at - 1];
            let len: usize = ext.iter().product();
            let mut r = dof - first;
            if r < len.max(1) {
                if ext.is_empty() {
                    return name.clone();
                }
                let idx: Vec<String> = ext
                    .iter()
                    .map(|&e| {
                        let i = r % e;
                        r /= e;
                        (i + 1).to_string()
                    })
                    .collect();
                return format!("{name}[{}]", idx.join(", "));
            }
        }
        match self.variables.get(dof) {
            Some(v) => format!("{v} (DOF {dof})"),
            None => format!("DOF {dof}"),
        }
    }

    /// Why a fixed-step leaf's new state `unew` is not finite: its first
    /// non-finite entry, named, with its value at the step's start `u`,
    /// how many entries are not finite, and the step. `None` when every
    /// entry is finite. Leaf index `i` is model DOF `dofs[i]`.
    pub fn nonfinite<T: Scalar>(
        &self,
        dofs: &[usize],
        u: &[T],
        unew: &[T],
        (step, t, h): (u64, f64, f64),
    ) -> Option<String> {
        let bad: Vec<usize> = (0..unew.len()).filter(|&i| !unew[i].is_finite()).collect();
        let &i = bad.first()?;
        let dof = |i: usize| dofs.get(i).copied().unwrap_or(i);
        let start = |i: usize| u.get(i).map_or_else(|| "?".to_string(), |x| format!("{x}"));
        // The others, up to NONFINITE_LISTED in all, so that the states
        // a non-finite tendency reached can be told apart.
        let others: Vec<String> = bad
            .iter()
            .skip(1)
            .take(NONFINITE_LISTED - 1)
            .map(|&k| format!("{} ({})", self.describe(dof(k)), start(k)))
            .collect();
        let others = if others.is_empty() {
            String::new()
        } else {
            let more = bad.len().saturating_sub(NONFINITE_LISTED);
            let more = if more > 0 {
                format!(" and {more} more")
            } else {
                String::new()
            };
            format!(
                "; also non-finite, with the value at the step's start: {}{more}",
                others.join(", ")
            )
        };
        Some(format!(
            "first non-finite state {} = {} (model DOF {}; {} at the step's start; \
             {} non-finite in all), in step {step} of the invocation, from t = {t} with h = {h}{others}",
            self.describe(dof(i)),
            unew[i],
            dof(i),
            start(i),
            bad.len(),
        ))
    }
}

/// How many non-finite entries [`DofNames::nonfinite`] names.
const NONFINITE_LISTED: usize = 16;

impl<T: Scalar> LeafSpec<T> {
    /// A fresh persistent state.
    pub fn initial_persist(&self) -> LeafPersist {
        LeafPersist::new(self.controller.as_ref().map(|c| c.initial_state()))
    }

    /// Bind invocation parameters and, when given, the step size `h`: `p` itself
    /// when the leaf binds nothing, else `buf` (a copy of `p`) with them set.
    fn params<'b>(
        &self,
        p: &'b [f64],
        buf: &'b mut [f64],
        h: Option<f64>,
        call: &LeafCall<'_>,
    ) -> &'b [f64] {
        if self.binds.is_empty() {
            return p;
        }
        for &(i, k) in &self.binds {
            buf[i] = match k {
                BindKind::Leaf => h.unwrap_or_else(|| p[i]),
                BindKind::Node => call.delta,
                BindKind::Macro => call.macro_dt,
            };
        }
        buf
    }

    /// The buffer [`params`](Self::params) binds this leaf's parameters in.
    pub(crate) fn bound_params(&self, p: &[f64]) -> BoundParamBuffer {
        BoundParamBuffer::new(p, self.binds.iter().map(|&(i, _)| i))
    }

    /// A bound invocation for the right-hand-side evaluations of a grouped
    /// subcycle's first-pair estimate (spec/methods.md §18.3, D211): over a
    /// step from `t` of size `h`, with the leaf's held inputs and frozen
    /// operators taken at the model state `model`, its background, which its
    /// calls leave as they find it ([`LeafSpec::bound_over`]), and its
    /// parameters bound for a node of Δ `h`.
    pub(crate) fn estimate_rhs<'a>(
        &'a self,
        model: &'a RefCell<&'a mut [T]>,
        p: &'a [f64],
        t: f64,
        h: f64,
        macro_dt: f64,
    ) -> EstimateRhs<'a, T> {
        let call = LeafCall {
            p,
            t0: t,
            t1: t + h,
            delta: h,
            macro_dt,
            stops: &[],
            no_reuse: &[],
            replay: None,
            replay_shards: None,
            record_stages: false,
            tight_newton: false,
            macro_step: 0,
            reuse_factor: None,
        };
        let mut buf = self.bound_params(p);
        let params = self.params(p, buf.as_mut_slice(), Some(h), &call);
        let b = self.bound_over(model);
        b.set_step(t, h);
        let held = RefCell::new(HeldFrozen {
            held: Vec::new(),
            pending: Vec::new(),
        });
        let x = self.gather(&model.borrow());
        b.freeze(&x, params, t, h, &held);
        EstimateRhs { b, p, buf, model }
    }

    /// The length of the model-sized buffers the leaf keeps between
    /// invocations (a copied background, [`LeafSpec::bound`]); 0 when its
    /// invocations share the caller's model state, as a grouped
    /// subcycle's groups do. For tests of memory use.
    #[doc(hidden)]
    pub fn model_sized_buffers(&self) -> usize {
        self.bound_work
            .lock()
            .map_or(0, |v| v.iter().map(|w| w.state.len()).sum())
    }

    /// Whether the leaf advances only part of the model state: its
    /// operators' writes are not every DOF (operator-interface.md §1, §8.2).
    pub fn is_partial(&self) -> bool {
        self.dofs.len() != self.n_model
    }

    /// The leaf's state vector: the model state `u` at the leaf's DOFs.
    pub fn gather(&self, u: &[T]) -> Vec<T> {
        self.dofs.iter().map(|&j| u[j]).collect()
    }

    /// The leaf's state vector, as [`gather`](Self::gather), into `x`.
    pub(crate) fn gather_into(&self, u: &[T], x: &mut Vec<T>) {
        x.clear();
        x.extend(self.dofs.iter().map(|&j| u[j]));
    }

    /// Writes the leaf's state vector `x` into the model state `u`.
    pub fn scatter(&self, u: &mut [T], x: &[T]) {
        for (&j, &v) in self.dofs.iter().zip(x) {
            u[j] = v;
        }
    }

    /// The leaf's calls for one invocation, with `background` the model
    /// state at its start: the constants of every DOF the leaf does not
    /// advance (operator-interface.md §1).
    ///
    /// Its model-state buffers come from a pool the leaf keeps, so an
    /// invocation copies the background once and allocates nothing more
    /// sized to the model state.
    pub fn bound<'a>(&'a self, background: &[T]) -> Bound<'a, T> {
        self.bound_with(Some(background), ModelState::Pooled)
    }

    /// The leaf's calls at the model state `state` itself: every call's
    /// leaf state must be `state` at the leaf's DOFs (as
    /// [`gather`](Self::gather) gives it), so the model state the operators
    /// see is `state`, bit for bit, and nothing is copied.
    pub(crate) fn bound_at<'a>(&'a self, state: &'a [T]) -> Bound<'a, T> {
        self.bound_with(None, ModelState::Fixed(state))
    }

    /// The leaf's calls over the model state `model`, which is the
    /// background: each call writes its leaf state into `model` at the
    /// leaf's DOFs, and no other DOF of `model` changes. After the
    /// invocation the caller writes the leaf's DOFs of `model` itself.
    pub(crate) fn bound_shared<'a>(&'a self, model: &'a mut [T]) -> Bound<'a, T> {
        self.bound_with(None, ModelState::Shared(RefCell::new(model)))
    }

    /// The leaf's calls over the model state `model`, which is the
    /// background and which other bound leaves on this thread may share
    /// (the groups of a grouped subcycle, spec/methods.md §18.5): each call
    /// writes its leaf state into `model` at the leaf's DOFs and puts back
    /// what was there when it returns, so between calls `model` is as the
    /// caller left it and nothing sized to the model state is copied.
    pub(crate) fn bound_over<'a>(&'a self, model: &'a RefCell<&'a mut [T]>) -> Bound<'a, T> {
        self.bound_with(None, ModelState::Overlay(model))
    }

    fn bound_with<'a>(
        &'a self,
        background: Option<&[T]>,
        model: ModelState<'a, T>,
    ) -> Bound<'a, T> {
        let mut w = self
            .bound_work
            .lock()
            .ok()
            .and_then(|mut v| v.pop())
            .filter(|w| w.matches(self))
            .unwrap_or_else(|| BoundWork::new(self));
        if self.is_partial() {
            if let Some(background) = background {
                w.state.clear();
                w.state.extend_from_slice(background);
            }
        }
        let mut frozen = std::mem::take(&mut w.frozen);
        frozen.clear();
        let frozen = RefCell::new(frozen);
        Bound {
            leaf: self,
            w: RefCell::new(Some(w)),
            model,
            step: Cell::new(None),
            frozen,
            stage_constant: None,
            holds: self
                .ops
                .iter()
                .chain(&self.frozen)
                .any(|o| o.holds())
                // Inside a split_explicit stage (D176) the held inputs are
                // the ones the node evaluated at the stage's predictor.
                .then(|| StageHoldScope::current().unwrap_or_default()),
        }
    }

    /// `w·Σ_j u_j` over the integrand's DOFs the leaf does not advance, in
    /// the model state `u`: the integrand's constant part.
    pub(crate) fn psi_const(&self, u: &[T]) -> f64 {
        let Some((_, w)) = &self.integrand else {
            return 0.0;
        };
        let mut s = 0.0;
        for &j in &self.integrand_const {
            s += w * u[j].to_f64();
        }
        s
    }

    /// The adjoint of the integrand's constant part over an invocation of
    /// length `span`: `λ_j += w·span` for each of its DOFs the leaf does not
    /// advance (spec/adjoint.md §2.1).
    pub fn psi_const_adjoint(&self, lam: &mut [f64], span: f64) {
        if let Some((_, w)) = &self.integrand {
            for &j in &self.integrand_const {
                lam[j] += w * span;
            }
        }
    }

    /// Evaluate once at invocation start. Step bindings have no value yet.
    pub(crate) fn tolerances(
        &self,
        x: &dyn Fn(usize) -> f64,
        n: usize,
        call: &LeafCall<'_>,
    ) -> Result<std::borrow::Cow<'_, Tolerances>, Error> {
        let Some(named) = self.named_abstol.as_deref() else {
            return Ok(std::borrow::Cow::Borrowed(&self.tol));
        };
        let mut buf = self.bound_params(call.p);
        let p = self.params(call.p, buf.as_mut_slice(), None, call);
        crate::abstol::NamedAbstol::at(Some(named), &self.tol, x, n, p, call.t0, &|j| {
            self.dof_names.describe(j)
        })
    }

    /// §7's error norm of an attempt's error estimate. A `shard` unit leaf
    /// also keeps each cell's squared ratios of the norm, as the attempt's
    /// candidate for the re-sharding signal (spec/partitioning.md §6.2) when
    /// it is the attempt's first error norm or larger than the candidate (a
    /// method whose estimate is the larger of two norms, the first on a tie).
    fn error_norm_noting(&self, tol: &Tolerances, e: &[f64], un: &[T], unew: &[T]) -> f64 {
        let v = error_norm(e, un, unew, tol);
        let Some(st) = &self.unit else { return v };
        let Ok(mut sg) = st.signal.lock() else {
            return v;
        };
        if sg.r.is_empty() || !(sg.best.is_none() || v.is_nan() || sg.best.is_some_and(|b| v > b)) {
            return v;
        }
        let m = st.ncells;
        let sg = &mut *sg;
        sg.scratch.iter_mut().for_each(|x| *x = 0.0);
        // Unit index j = species·m + cell: per cell, the species in order.
        for (j, ((&ej, u0), u1)) in e.iter().zip(un).zip(unew).enumerate() {
            if !tol.counts(j) {
                continue;
            }
            let mx = u0.to_f64().abs().max(u1.to_f64().abs());
            let r = ej / (tol.abstol[j] + tol.reltol * mx);
            sg.scratch[j % m] += r * r;
        }
        std::mem::swap(&mut sg.cand, &mut sg.scratch);
        sg.best = Some(v);
        v
    }

    /// Starts a step attempt's signal: no candidate yet.
    fn begin_attempt(&self) {
        if let Some(st) = &self.unit {
            if let Ok(mut sg) = st.signal.lock() {
                sg.best = None;
            }
        }
    }

    /// Ends a step attempt whose error estimate is `e`: adds the candidate's
    /// ratios to the cells' `R_c` when the attempt computed a finite
    /// estimate from a norm (spec/partitioning.md §6.2). An attempt with no
    /// estimate, an estimate taken without a norm or a non-finite one adds
    /// nothing.
    fn end_attempt(&self, e: Option<f64>) {
        let Some(st) = &self.unit else { return };
        let Ok(mut sg) = st.signal.lock() else {
            return;
        };
        let sg = &mut *sg;
        if e.is_some_and(f64::is_finite) && sg.best.is_some() {
            for (a, l) in sg.r.iter_mut().zip(&sg.cand) {
                *a += l;
            }
        }
        sg.best = None;
    }

    /// Whether every operator provides `vjp_p`, so parameter cotangents are formed.
    pub fn has_vjp_p(&self) -> bool {
        self.ops.iter().all(|o| o.provides(Call::VjpP))
    }

    /// Whether a forcing gradient is being taken that some operator adds
    /// to (D286): the parameter-product calls are then made for it.
    pub fn forcing_active(&self) -> bool {
        self.ops.iter().any(|o| o.forcing_active())
    }

    /// Whether operator `k` is in `part` (every operator outside IMEX Euler).
    fn in_part(&self, k: usize, part: Part) -> bool {
        match part {
            Part::All => true,
            Part::Implicit => self.imex_implicit.get(k).copied().unwrap_or(true),
            Part::Explicit => !self.imex_implicit.get(k).copied().unwrap_or(true),
        }
    }

    /// The operators of `part`, in declared order.
    fn part_ops(&self, part: Part) -> impl Iterator<Item = &Arc<dyn Operator<T>>> {
        self.ops
            .iter()
            .enumerate()
            .filter(move |(k, _)| self.in_part(*k, part))
            .map(|(_, o)| o)
    }

    /// Whether the leaf forms `f_t` for its Rosenbrock method: some `d_i ≠ 0`
    /// and some operator depends on `t` (spec/methods.md §4.2). At M1 there
    /// is no forcing, so explicit dependence is the only kind.
    pub fn forms_ft(&self) -> bool {
        match &self.method {
            LeafMethod::Ros(m, _) => m.uses_ft() && self.ops.iter().any(|o| o.depends_on_t()),
            LeafMethod::Erk(_) | LeafMethod::Imp(..) => false,
        }
    }

    /// `ψ(v) = Σ_j w·v_j` over the integrand's DOFs, ascending, in f64.
    pub fn psi(&self, v: &[T]) -> f64 {
        let Some((dofs, w)) = &self.integrand else {
            return 0.0;
        };
        let mut s = 0.0;
        for &j in dofs {
            s += w * v[j].to_f64();
        }
        s
    }

    /// The increment `q_{n+1} − q_n` of the auxiliary state `q' = ψ(u)` over
    /// the step just computed in `w`: the leaf's method applied to the
    /// augmented state `(u, q)` (spec/adjoint.md §2.1, D26). `q` is not part
    /// of the error norm, so the step sequence does not depend on whether a
    /// functional is requested. `ψ` is linear in `u` and does not depend on
    /// `t` or `p`, so its Jacobian row is the constant `g = ∇ψ`, and for a
    /// Rosenbrock step the augmented `W` is block lower triangular:
    /// - transformed form, `Ŵ = σI − J`: `σ k_{q,i} − g·k_i = r_{q,i}`, so
    ///   `k_{q,i} = (ψ(U_i) + Σ_j (C_ij/h) k_{q,j} + ψ(k_i)) / σ`, and
    ///   `Δq = Σ_i b_i k_{q,i}`;
    /// - Rosenbrock23, `Ŵ = I − γJ`: `k_{q,1} = ψ(u_n) + γ ψ(k_1)`,
    ///   `k_{q,2} = ((ψ(U_2) − k_{q,1}) + γ ψ(k_2 − k_1)) + k_{q,1}`, and
    ///   `Δq = h k_{q,2}`;
    /// - explicit Butcher form: `Δq = Σ_i (h b_i) ψ(U_i)`; Shu–Osher form:
    ///   the stage recurrence on `q` from `q^(0) = 0`.
    fn q_increment(&self, w: &MethodWork<T>, h: f64) -> f64 {
        if self.integrand.is_none() {
            return 0.0;
        }
        match (&self.method, w) {
            (LeafMethod::Erk(m), MethodWork::Erk(w)) => match &m.form {
                ErkForm::Butcher { b, .. } => {
                    let mut dq = 0.0;
                    for (i, &bi) in b.iter().enumerate() {
                        if bi != 0.0 {
                            dq += (h * bi) * self.psi(&w.y[i]);
                        }
                    }
                    dq
                }
                ErkForm::ShuOsher { alpha, beta, .. } => {
                    let s = m.stages;
                    let mut q = vec![0.0; s + 1];
                    for i in 1..=s {
                        let mut qi = 0.0;
                        for j in 0..i {
                            let (a, bb) = (alpha[i - 1][j], beta[i - 1][j]);
                            if a != 0.0 {
                                qi += a * q[j];
                            }
                            if bb != 0.0 {
                                qi += (h * bb) * self.psi(&w.y[j]);
                            }
                        }
                        q[i] = qi;
                    }
                    q[s]
                }
            },
            (LeafMethod::Ros(m, _), MethodWork::Ros(w)) => match &m.form {
                RosForm::Transformed { cmat, gamma, b, .. } => {
                    let sigma = 1.0 / (h * gamma);
                    let s = m.stages;
                    let mut kq = vec![0.0; s];
                    for i in 0..s {
                        let mut r = self.psi(&w.y[i]);
                        for j in 0..i {
                            if cmat[i][j] != 0.0 {
                                r += (cmat[i][j] / h) * kq[j];
                            }
                        }
                        kq[i] = (r + self.psi(&w.k[i])) / sigma;
                    }
                    let mut dq = 0.0;
                    for (i, &bi) in b.iter().enumerate() {
                        if bi != 0.0 {
                            dq += bi * kq[i];
                        }
                    }
                    dq
                }
                RosForm::Ode23s { d, .. } => {
                    let gam = h * d;
                    let kq1 = self.psi(&w.y[0]) + gam * self.psi(&w.k[0]);
                    let dk = self.psi(&w.k[1]) - self.psi(&w.k[0]);
                    let kq2 = ((self.psi(&w.y[1]) - kq1) + gam * dk) + kq1;
                    h * kq2
                }
            },
            (LeafMethod::Imp(m, _), MethodWork::Imp(w)) => match &m.form {
                // The augmented stage z_q,i = h ψ(Z_i), exact since ψ does not
                // read q: Δq = Σ_i b_i (h ψ(Z_i)).
                ImplicitForm::Sdirk { b, .. } => {
                    let mut dq = 0.0;
                    for (i, &bi) in b.iter().enumerate() {
                        if bi != 0.0 {
                            dq += bi * (h * self.psi(&w.y[i]));
                        }
                    }
                    dq
                }
                // Δq = (h(1−θ)) ψ(u_n) + θ (h ψ(u_{n+1})), the grouping of
                // spec/adjoint.md §2.1.
                // Linearized: the same grouping at u_n and u_n + Δ.
                ImplicitForm::Theta { theta, .. } => {
                    let mut dq = 0.0;
                    if *theta != 1.0 {
                        dq += (h * (1.0 - theta)) * self.psi(&w.y[0]);
                    }
                    if *theta != 0.0 {
                        dq += theta * (h * self.psi(&w.y[1]));
                    }
                    dq
                }
                // Linearized BackwardEuler uses one transformed Rosenbrock
                // stage with U = u_n, k = Δ and σ = 1/h (spec/adjoint.md §2.1).
                ImplicitForm::ImexEuler {
                    linearized: true,
                    has_explicit: false,
                } => (self.psi(&w.y[0]) + self.psi(&w.z[0])) / (1.0 / h),
                ImplicitForm::ImexEuler { .. } => {
                    unreachable!("the build refuses an integral term on an IMEX Euler leaf")
                }
            },
            _ => unreachable!("the leaf's workspace matches its method"),
        }
    }

    /// The domain check of spec/methods.md §11: whether a listed DOF is negative.
    fn violates(&self, u: &[T]) -> bool {
        match &self.domain {
            Some(d) => d.dofs.iter().any(|&j| u[j] < T::zero()),
            None => false,
        }
    }

    /// `check_stages` (spec/methods.md §11): whether a listed DOF of a
    /// Rosenbrock stage state `U_i`, `i ≥ 2`, is negative. `U_1 = u_n` was
    /// checked when it was accepted. A stage cannot be clipped, so this is a
    /// violation under `clip` too.
    fn stage_violates(&self, w: &MethodWork<T>) -> bool {
        match (&self.domain, w) {
            (Some(d), MethodWork::Ros(rw)) if d.check_stages => {
                rw.y.iter()
                    .skip(1)
                    .any(|y| d.dofs.iter().any(|&j| y[j] < T::zero()))
            }
            _ => false,
        }
    }

    /// Clips the listed DOFs at zero and returns the ascending indices of the
    /// DOFs it clipped, or `None` when nothing was clipped (spec/tape.md §2;
    /// spec/adjoint.md §5.7: ties at 0 keep).
    fn clip(&self, u: &mut [T]) -> Option<Vec<usize>> {
        let d = self.domain.as_ref().filter(|d| d.clip)?;
        let clipped: Vec<usize> = d
            .dofs
            .iter()
            .copied()
            .filter(|&j| u[j] < T::zero())
            .collect();
        if clipped.is_empty() {
            return None;
        }
        for &j in &clipped {
            u[j] = T::zero();
        }
        Some(clipped)
    }

    /// Applies a recorded clip (the frozen-tape clip): zeroes the listed DOFs.
    /// A recorded index outside the leaf's clip domain, or a clip on a leaf
    /// without one, is a replay mismatch.
    fn clip_frozen(&self, u: &mut [T], clipped: &[usize]) -> Result<(), Error> {
        let d = self.domain.as_ref().filter(|d| d.clip).ok_or_else(|| {
            Error::Run(format!(
                "replay: leaf {} has a recorded clip but no clip domain",
                self.id
            ))
        })?;
        if let Some(j) = clipped
            .iter()
            .find(|&&j| j >= u.len() || d.dofs.binary_search(&j).is_err())
        {
            return Err(Error::Run(format!(
                "replay: leaf {}: recorded clip of DOF {j}, outside its clip domain",
                self.id
            )));
        }
        for &j in clipped {
            u[j] = T::zero();
        }
        Ok(())
    }

    /// The bookkeeping of an accepted step, shared by the forward loop and
    /// replay so the two stay bitwise identical: the adjoint's step data, the
    /// recorded step and clip, the stored first-same-as-last value, the new
    /// state, and the state at an interior stop it lands on.
    #[allow(clippy::too_many_arguments)]
    fn accept(
        &self,
        call: &LeafCall<'_>,
        out: &mut LeafOutcome<T>,
        compact_steps: &mut Option<&mut Vec<CompactStepData<T>>>,
        lw: (&mut MethodWork<T>, &mut Vec<T>),
        pbuf: &mut [f64],
        cache: &mut Option<(f64, f64)>,
        u: &mut [T],
        s: Accepted,
        sample: &mut Option<&mut StopSample<'_, T>>,
        sw: Option<&crate::switching::Switched<'_, '_, T>>,
    ) -> Result<(), Error> {
        let (w, fsal) = lw;
        let Accepted {
            t,
            h,
            tk1,
            clip,
            stop,
        } = s;
        let skipped = tk1.is_none();
        if call.record_stages {
            let bp = self.params(call.p, pbuf, Some(h), call);
            // A leaf with switching surfaces: the step's parameters with the
            // shifts of the mode it was taken in, which the adjoint's
            // products hold (spec/methods.md §16.7, D254).
            let shifts = match sw {
                Some(sw) => sw
                    .held_shifts(bp.len())
                    .map_err(|e| Error::Unimplemented(format!("leaf {}: {e}", self.id)))?,
                None => Vec::new(),
            };
            let y = if skipped { Vec::new() } else { w.y().to_vec() };
            let k = if skipped { Vec::new() } else { w.k().to_vec() };
            let tk1 = tk1.unwrap_or(t);
            if let Some(steps) = compact_steps {
                let bound = self.binds.iter().map(|&(i, _)| (i, bp[i])).collect();
                let p = crate::planned::StepParams::new(call.p, bound, shifts);
                let kept = match (&self.method, &mut *w) {
                    (LeafMethod::Ros(m, _), MethodWork::Ros(w))
                        if !skipped && call.replay.is_some() && crate::kept_steps::open() =>
                    {
                        let bands = crate::kept_steps::collected();
                        crate::kept_steps::fit(&w.lu, &bands).then(|| {
                            Box::new(crate::kept_steps::KeptStep {
                                lu: w.take_trial_factors(),
                                sigma: m.shift(h),
                                bands,
                            })
                        })
                    }
                    _ => None,
                };
                steps.push(StepRecord {
                    t,
                    h,
                    p,
                    y,
                    k,
                    clip: clip.clone(),
                    tk1,
                    skipped,
                    kept,
                });
            } else {
                let mut p = Vec::with_capacity(bp.len() + shifts.len());
                p.extend_from_slice(bp);
                p.extend(shifts);
                out.stage_data.push(StepData {
                    t,
                    h,
                    p,
                    y,
                    k,
                    clip: clip.clone(),
                    tk1,
                    skipped,
                    kept: None,
                });
            }
        }
        if skipped {
            // Nothing is computed; the stored first-same-as-last value is
            // dropped, and so is the divided-difference history: the step
            // before this state is no longer `(u_{n−1}, t_{n−1})`.
            *cache = None;
            if let MethodWork::Imp(iw) = w {
                iw.has_prev = false;
            }
        } else {
            // Keep f(u_{n+1}, t_n + h) unless clipped.
            *cache = if clip.is_none() && w.has_fend() {
                std::mem::swap(fsal, w.fend_mut());
                Some((t + h, h))
            } else {
                None
            };
            out.integral += self.q_increment(w, h);
            if let MethodWork::Imp(iw) = w {
                // BackwardEuler's divided difference reads the previous step:
                // `u` is the state this step started from, i.e. the previous
                // accepted state after its clip, if it was clipped. The
                // history resets only at an invocation's start and after a
                // skipped tiny stop step.
                if matches!(&self.method, LeafMethod::Imp(m, _) if m.reads_prev()) {
                    iw.prev_u.copy_from_slice(u);
                }
                iw.prev_t = t;
                iw.has_prev = true;
            }
            u.copy_from_slice(w.unew());
        }
        if stop.is_some_and(|ts| call.no_reuse.binary_search_by(|x| x.total_cmp(&ts)).is_ok()) {
            *cache = None;
        }
        if let Some(mk) = clip {
            out.clips.push((out.steps.len(), mk));
        }
        out.steps.push([t, h]);
        out.accepted += 1;
        if let Some(ts) = stop {
            if let Some(sample) = sample {
                sample(ts, u)?;
            } else {
                out.stop_states.push((ts, u.to_vec()));
            }
        }
        Ok(())
    }

    /// Locates the first crossing of the step from `(u, t)` of size `h`
    /// (spec/methods.md §16.6): the bracket `(lo, hi]` of step sizes, at
    /// most `100 eps(max(|t|, |t + h|))` wide, such that the step of size
    /// `lo` does not cross and the step of size `hi` does. `step(x)` takes
    /// the step of size `x` from `(u, t)` and gives its end state, `None`
    /// when it fails. The Illinois variant of regula falsi on `φ` (the
    /// smallest monitor that starts at or above 0), bisection where `φ` is
    /// not known.
    fn locate(
        &self,
        s: &crate::switching::Switched<'_, '_, T>,
        mon: &[f64],
        p: &[f64],
        h: f64,
        t: f64,
        mut step: impl FnMut(f64) -> Option<Vec<T>>,
    ) -> (f64, f64) {
        use crate::switching::Switched;
        let tol = landing_tol(t, t + h);
        let (mut lo, mut hi) = (0.0, h);
        let mut flo = Switched::<T>::phi(mon, mon);
        let mut fhi = f64::NAN;
        if let Some(un) = step(h) {
            fhi = Switched::<T>::phi(mon, &s.monitors(&un, p, t + h));
        }
        let mut kept = 0i8;
        for _ in 0..200 {
            if hi - lo <= tol {
                break;
            }
            let mut x = lo + (hi - lo) * (flo / (flo - fhi));
            if !(x > lo && x < hi) {
                x = 0.5 * (lo + hi);
            }
            x = x.max(lo + 0.25 * tol).min(hi - 0.25 * tol);
            let f = match step(x) {
                Some(un) => Switched::<T>::phi(mon, &s.monitors(&un, p, t + x)),
                None => f64::NAN,
            };
            if f.is_nan() || f < 0.0 {
                hi = x;
                fhi = f;
                if kept == -1 {
                    flo *= 0.5;
                }
                kept = -1;
            } else {
                lo = x;
                flo = f;
                if kept == 1 {
                    fhi *= 0.5;
                }
                kept = 1;
            }
        }
        (lo, hi)
    }

    /// Runs one invocation over `[t0, t1]`, updating the model state `u` and
    /// the persistent state.
    ///
    /// The leaf advances its own state vector, `u` at its DOFs; every other
    /// DOF is a constant of the leaf over the invocation and is left as it
    /// was, bit for bit (operator-interface.md §1, §8.2). The outcome's step
    /// data, clip masks (spec/tape.md §2) and domain are over the leaf's
    /// state vector; the states at interior stops are model states.
    pub fn invoke(
        &self,
        u: &mut [T],
        persist: &mut LeafPersist,
        call: &LeafCall<'_>,
    ) -> Result<LeafOutcome<T>, Error> {
        self.invoke_sampled(u, persist, call, None, None)
    }

    pub(crate) fn invoke_sampled(
        &self,
        u: &mut [T],
        persist: &mut LeafPersist,
        call: &LeafCall<'_>,
        sample: Option<&mut StopSample<'_, T>>,
        compact_steps: Option<&mut Vec<CompactStepData<T>>>,
    ) -> Result<LeafOutcome<T>, Error> {
        if let Some(plan) = &self.scope {
            return crate::scope::invoke_sampled(self, plan, u, persist, call, sample, None);
        }
        if !crate::profile::active() {
            return self.invoke_global_sampled(u, persist, call, None, sample, compact_steps);
        }
        // Scoped units reach this branch on the executor that factors their matrices.
        let factored = earthsci_integrator_solvers::counters::factorizations();
        let out = self.invoke_global_sampled(u, persist, call, None, sample, compact_steps)?;
        crate::profile::count(
            &self.id,
            crate::profile::Counter::Factorizations,
            earthsci_integrator_solvers::counters::factorizations() - factored,
        );
        Ok(out)
    }

    /// Invokes a global leaf, optionally adding its split-explicit stage's
    /// slow tendency to each RHS evaluation (D175).
    pub(crate) fn invoke_global(
        &self,
        u: &mut [T],
        persist: &mut LeafPersist,
        call: &LeafCall<'_>,
        stage_constant: Option<&[T]>,
    ) -> Result<LeafOutcome<T>, Error> {
        self.invoke_global_sampled(u, persist, call, stage_constant, None, None)
    }

    pub(crate) fn invoke_global_sampled(
        &self,
        u: &mut [T],
        persist: &mut LeafPersist,
        call: &LeafCall<'_>,
        stage_constant: Option<&[T]>,
        sample: Option<&mut StopSample<'_, T>>,
        compact_steps: Option<&mut Vec<CompactStepData<T>>>,
    ) -> Result<LeafOutcome<T>, Error> {
        if !self.is_partial() {
            let bg: &[T] = &[];
            let mut w = self.take_work(u.len())?;
            w.m.reset_nf();
            let out = self.invoke_with(
                &mut w,
                u,
                Background::Copy(bg),
                persist,
                call,
                stage_constant,
                sample,
                compact_steps,
            );
            self.put_work(w);
            return out;
        }
        let mut w = self.take_work(self.dofs.len())?;
        w.m.reset_nf();
        // The runs are of this DOF list exactly when its id is theirs: a
        // list changed in place keeps its address and length but not its id.
        if w.runs_of != self.dofs.id() {
            w.runs = dof_runs(&self.dofs);
            w.runs_of = self.dofs.id();
        }
        debug_assert_eq!(w.runs, dof_runs(&self.dofs));
        // `u` is the background until the leaf's state is written back.
        let mut x = std::mem::take(&mut w.x);
        x.resize(self.dofs.len(), T::zero());
        take_runs(&mut x, &w.runs, u);
        let out = if let Some(sample) = sample {
            let mut v = u.to_vec();
            let mut scatter = |t, state: &[T]| {
                self.scatter(&mut v, state);
                sample(t, &v)
            };
            self.invoke_with(
                &mut w,
                &mut x,
                Background::Copy(u),
                persist,
                call,
                stage_constant,
                Some(&mut scatter),
                compact_steps,
            )
        } else if call.record_stages {
            self.invoke_with(
                &mut w,
                &mut x,
                Background::Copy(u),
                persist,
                call,
                stage_constant,
                None,
                compact_steps,
            )
        } else {
            // The calls write their leaf states into `u` itself, which
            // leaves every other DOF as it is; its leaf DOFs are restored
            // if the invocation fails, and set to the result otherwise.
            let mut x0 = std::mem::take(&mut w.x0);
            x0.clear();
            x0.extend_from_slice(&x);
            let out = self.invoke_with(
                &mut w,
                &mut x,
                Background::Shared(u),
                persist,
                call,
                stage_constant,
                None,
                compact_steps,
            );
            if out.is_err() {
                put_runs(u, &w.runs, &x0);
            }
            w.x0 = x0;
            out
        };
        let out = match out {
            Ok(out) => out,
            Err(e) => {
                w.x = x;
                self.put_work(w);
                return Err(e);
            }
        };
        let mut out = out;
        for (_, s) in &mut out.stop_states {
            let mut v = u.to_vec();
            self.scatter(&mut v, s);
            *s = v;
        }
        // The integrand's constant part, constant over [t0, t1].
        out.integral += self.psi_const(u) * (call.t1 - call.t0);
        if call.record_stages {
            out.background = Some(u.to_vec());
        }
        put_runs(u, &w.runs, &x);
        w.x = x;
        self.put_work(w);
        Ok(out)
    }

    /// A `static_block_lu` workspace (D246) for a state of length `n`, made
    /// by `make` from the leaf's block count over that state and its block
    /// pattern.
    fn static_workspace<W>(
        &self,
        n: usize,
        make: impl FnOnce(
            usize,
            Arc<earthsci_integrator_solvers::static_block::StaticBlockPattern>,
        ) -> W,
    ) -> Result<W, Error> {
        let pattern = self.static_pattern.clone().ok_or_else(|| {
            Error::Config(format!(
                "leaf {}: static_block_lu without its block pattern (D246)",
                self.id
            ))
        })?;
        let width = pattern.size();
        if width == 0 || !n.is_multiple_of(width) {
            return Err(Error::Config(format!(
                "leaf {}: static_block_lu's blocks of {width} do not divide its state of {n}",
                self.id
            )));
        }
        Ok(make(n / width, pattern))
    }

    /// A workspace for a state of length `n`: a pooled one, or a new one.
    ///
    /// A workspace carries nothing from one invocation to the next: every
    /// buffer is written before it is read within an invocation, and the
    /// first-same-as-last value and divided-difference history are invalid
    /// at entry (spec/methods.md §3.3, §5.5). Which pooled workspace an
    /// invocation gets depends on timing when invocations run on threads
    /// (a grouped subcycle's groups, D208; cell and shard units, D99), so a
    /// value carried in one would make the result depend on timing. Debug
    /// builds fill a pooled workspace's first-same-as-last buffer with NaN
    /// so that a read of a carried value shows.
    pub fn take_work(&self, n: usize) -> Result<LeafWork<T>, Error> {
        let pooled = self.work.lock().ok().and_then(|mut v| v.pop());
        Ok(match pooled {
            #[cfg(debug_assertions)]
            Some(mut w) if w.fsal.len() == n => {
                w.fsal.fill(T::from_f64(f64::NAN));
                w
            }
            #[cfg(not(debug_assertions))]
            Some(w) if w.fsal.len() == n => w,
            _ => LeafWork {
                m: match &self.method {
                    LeafMethod::Erk(m) => MethodWork::Erk(m.workspace(n)),
                    LeafMethod::Ros(m, ls) => MethodWork::Ros(Box::new({
                        let mut w = match (&self.column_layout, &self.cell_layout, ls) {
                            (Some(layout), _, _) => m.banded_workspace(layout.clone()),
                            (None, None, LinsolveKind::StaticBlockLu) => self
                                .static_workspace(n, |nc, p| m.static_block_workspace(n, nc, p))?,
                            (None, Some(layout), LinsolveKind::SparseBlockLu) => {
                                m.sparse_block_workspace(layout.clone())
                            }
                            (None, Some(layout), LinsolveKind::BlockLu { pivot }) => {
                                m.cell_block_workspace(layout.clone(), *pivot)
                            }
                            _ => m
                                .workspace(n, self.structure, *ls)
                                .map_err(|e| Error::Config(format!("leaf {}: {e}", self.id)))?,
                        };
                        w.mass = self.dae.as_ref().map(|d| d.mass.clone());
                        w
                    })),
                    LeafMethod::Imp(m, ls) => MethodWork::Imp(Box::new({
                        // The planner certifies this operator's writes into
                        // compact storage. Custom operators may index the
                        // dense block buffer directly.
                        let compact_pattern = match self.ops.as_slice() {
                            [op] if op.as_any().is_some_and(|op| op.is::<PlannedOperator>()) => {
                                self.block_reduction.as_ref()
                            }
                            _ => None,
                        };
                        let mut w =
                            match (&self.column_layout, &self.cell_layout, compact_pattern, ls) {
                                (Some(layout), _, _, _) => m.banded_workspace(layout.clone()),
                                (None, None, _, LinsolveKind::StaticBlockLu)
                                    if m.w_gamma().is_some() =>
                                {
                                    self.static_workspace(n, |nc, p| {
                                        m.static_block_workspace(n, nc, p)
                                    })?
                                }
                                (None, Some(layout), _, LinsolveKind::SparseBlockLu) => {
                                    m.sparse_block_workspace(layout.clone())
                                }
                                (None, Some(layout), _, LinsolveKind::BlockLu { pivot }) => {
                                    m.cell_block_workspace(layout.clone(), *pivot)
                                }
                                (None, None, Some(pattern), LinsolveKind::BlockLu { pivot }) => {
                                    m.reduced_block_workspace(n, pattern.clone(), *pivot)
                                }
                                _ => {
                                    let mut w =
                                        m.workspace(n, self.structure, *ls).map_err(|e| {
                                            Error::Config(format!("leaf {}: {e}", self.id))
                                        })?;
                                    if let (Some(pattern), LinearSolver::Block(lu)) =
                                        (&self.block_reduction, &mut w.lu)
                                    {
                                        lu.set_reduction(pattern.clone());
                                    }
                                    w
                                }
                            };
                        w.mass = self.dae.as_ref().map(|d| d.mass.clone());
                        w
                    })),
                },
                fsal: vec![T::zero(); n],
                x: Vec::new(),
                x0: Vec::new(),
                runs: Vec::new(),
                runs_of: 0,
            },
        })
    }

    /// Returns a workspace from [`take_work`](Self::take_work) to the pool.
    pub fn put_work(&self, w: LeafWork<T>) {
        if let Ok(mut v) = self.work.lock() {
            v.push(w);
        }
    }

    /// One invocation on the leaf's state vector `u`, with `background` the
    /// model state at its start (unused when the leaf writes every DOF).
    #[allow(clippy::too_many_arguments)]
    fn invoke_with(
        &self,
        lw: &mut LeafWork<T>,
        u: &mut [T],
        background: Background<'_, T>,
        persist: &mut LeafPersist,
        call: &LeafCall<'_>,
        stage_constant: Option<&[T]>,
        mut sample: Option<&mut StopSample<'_, T>>,
        mut compact_steps: Option<&mut Vec<CompactStepData<T>>>,
    ) -> Result<LeafOutcome<T>, Error> {
        let LeafWork { m: w, fsal, .. } = lw;
        let model: &[T] = if self.is_partial() {
            match &background {
                Background::Copy(bg) => bg,
                Background::Shared(model) => model,
            }
        } else {
            u
        };
        let tol = self.tolerances(&|j| model[j].to_f64(), model.len(), call)?;
        let tol: &Tolerances = &tol;
        let mut b = match background {
            Background::Copy(bg) => self.bound(bg),
            Background::Shared(model) => self.bound_shared(model),
        };
        b.stage_constant = stage_constant;
        // The held frozen tendencies, carried across invocations (D145).
        // A step attempt's firings stay pending until the step is accepted.
        let held = RefCell::new(HeldFrozen {
            held: std::mem::take(&mut persist.held),
            pending: Vec::new(),
        });
        // Switching surfaces (spec/methods.md §16): an adaptive leaf over the
        // whole state's operators, not a DAE's, locates them and slides.
        let sw = if self.dt_mode == DtMode::Adaptive && self.dae.is_none() && self.unit.is_none() {
            let can_slide = !matches!(self.method, LeafMethod::Ros(..));
            crate::switching::Switched::new(&b, call.p.len(), can_slide)
        } else {
            None
        };
        let sw = sw.as_ref();
        let mut out = LeafOutcome {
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
        };
        let (t0, t1) = (call.t0, call.t1);
        // The stops of this invocation: interior output times, then the end.
        let mut stops = Stops {
            stops: call.stops,
            t1,
            next: 0,
        };
        let mut params = self.bound_params(call.p);
        let pbuf = params.as_mut_slice();
        // spec/methods.md §3.3: the stored first-same-as-last value, in `fsal`,
        // is valid while `cache` holds the time it was evaluated at and the
        // size of the step that bound its parameters. It is invalid at entry
        // to every invocation, and with `bind_dt: "leaf"` parameters only a
        // step of that same size reuses it, since they change with h.
        let mut cache: Option<(f64, f64)> = None;
        let leaf_bound = self.binds.iter().any(|b| b.1 == BindKind::Leaf);

        let forms_ft = self.forms_ft();
        let adaptive = self.dt_mode == DtMode::Adaptive;
        // The divided-difference history resets at every invocation
        // (spec/methods.md §5.5, §13 assumption 7).
        if let MethodWork::Imp(iw) = w {
            iw.has_prev = false;
        }
        // Replay uses the forward run's mode, so it reproduces it bitwise.
        let newton_mode = if call.tight_newton {
            NewtonMode::Tight
        } else if adaptive {
            NewtonMode::Adaptive
        } else {
            NewtonMode::Fixed
        };
        // Whether `w` holds J(u, t) of the step to attempt: the attempt before
        // it was rejected. Not with switching surfaces, whose crossings are
        // located by further steps, nor with a trial's own reuse.
        let jac_kept = Cell::new(false);
        // One step of size h from (u, t) into `w`: E when wanted, the time of
        // its first stage, and whether W was singular.
        let trial_reuse = call.replay.is_none()
            && JAC_REUSE.with(|cache| {
                cache
                    .borrow()
                    .as_ref()
                    .is_some_and(|cache| cache.is::<TrialJacobians<T>>())
            });
        let take = |w: &mut MethodWork<T>,
                    pbuf: &mut [f64],
                    fsal: &[T],
                    cache: Option<(f64, f64)>,
                    u: &[T],
                    t: f64,
                    h: f64,
                    want_err: bool|
         -> Attempt {
            let pb = self.params(call.p, pbuf, Some(h), call);
            // The forcing of each call is the one this step takes
            // (operator-interface.md §8.4.1).
            b.set_step(t, h);
            b.freeze(u, pb, t, h, &held);
            // A frozen sum or held input can change at the step boundary.
            let reuse = cache.filter(|&(_, hb)| {
                (!leaf_bound || hb == h)
                    && self.frozen.is_empty()
                    && b.holds.is_none()
                    && b.stage_constant.is_none()
            });
            let mut f = |o: &mut [T], uu: &[T], tt: f64| match sw {
                Some(s) => s.rhs_part(Part::All, o, uu, pb, tt),
                None => b.rhs(o, uu, pb, tt),
            };
            match (&self.method, w) {
                (LeafMethod::Erk(m), MethodWork::Erk(w)) => {
                    let mut norm =
                        |e: &[f64], un: &[T], unew: &[T]| self.error_norm_noting(tol, e, un, unew);
                    let norm: Option<&mut NormFn<'_, T>> =
                        if want_err { Some(&mut norm) } else { None };
                    let e = m.step(w, &mut f, u, t, h, reuse.map(|_| fsal), norm);
                    let tk1 = reuse.map_or(m.stage_time(0, t, h), |c| c.0);
                    Attempt {
                        e,
                        tk1,
                        singular: false,
                        newton_fail: false,
                    }
                }
                (LeafMethod::Ros(m, _), MethodWork::Ros(w)) => {
                    let reuse = if m.fsal { reuse } else { None };
                    let leaf = self.id.as_str();
                    let trial = trial_reuse && with_trial::<T, _>(|_| ()).is_some();
                    let mut step = |w: &mut RosWork<T>, allow_cached| {
                        let use_cache = trial_reuse && allow_cached;
                        let match_point = use_cache && !trial;
                        let mut reused = false;
                        let mut jac = |o: &mut MatrixStorage<T>, uu: &[T], tt: f64| {
                            if jac_kept.get() {
                                return;
                            }
                            if match_point {
                                let mut cached = None;
                                b.model(uu, &[], |state, _| {
                                    cached = trial_jacobian(leaf, state, tt, call.p, |held| {
                                        b.held_key_matches(held)
                                    });
                                });
                                if let Some(cached) = cached {
                                    o.clone_from(&cached.matrix);
                                    reused = true;
                                    crate::profile::count(
                                        &self.id,
                                        crate::profile::Counter::JacobianReuses,
                                        1,
                                    );
                                    crate::lanes::count(&JAC_REUSE_STATS[1], 1);
                                    return;
                                }
                            }
                            let form = |o: &mut MatrixStorage<T>| match sw {
                                Some(s) => s.jac_part(Part::All, o, uu, pb, tt),
                                None => b.jac(o, uu, pb, tt),
                            };
                            if call.replay.is_some() && crate::kept_steps::open() {
                                crate::kept_steps::collect(|| form(o));
                            } else {
                                form(o);
                            }
                            crate::profile::count(&self.id, crate::profile::Counter::Jacobians, 1);
                            if trial_reuse {
                                crate::lanes::count(&JAC_REUSE_STATS[0], 1);
                            }
                            if match_point {
                                if let Some(held) = b.held_key() {
                                    b.model(uu, &[], |state, _| {
                                        save_trial_jacobian(leaf, state, tt, call.p, held, o);
                                    });
                                }
                            }
                        };
                        let mut ftf = |o: &mut [T], uu: &[T], tt: f64| match sw {
                            Some(s) => s.ft(o, uu, pb, tt),
                            None => b.ft(o, uu, pb, tt),
                        };
                        let ft: Option<&mut RhsFn<'_, T>> =
                            if forms_ft { Some(&mut ftf) } else { None };
                        let mut norm = |e: &[f64], un: &[T], unew: &[T]| {
                            self.error_norm_noting(tol, e, un, unew)
                        };
                        let norm: Option<&mut NormFn<'_, T>> =
                            if want_err { Some(&mut norm) } else { None };
                        let f0 = reuse.map(|_| fsal);
                        if !(use_cache && trial) {
                            let out = m.step_with_end_value(
                                w,
                                &mut f,
                                &mut jac,
                                ft,
                                u,
                                t,
                                h,
                                f0,
                                norm,
                                self.ros_end_value,
                            );
                            return (out, reused);
                        }
                        // D273: the trial start's Jacobian; the second run
                        // of a pair takes the factors of the first's step
                        // of the same index, formed with its step size.
                        let role = trial_role_step::<T>(leaf);
                        let start = trial_start_jacobian::<T>(leaf);
                        if let Some((TrialRole::Second(pair), k)) = role {
                            if let Some(lu) = take_trial_factor::<T>(leaf, pair, k, t, h) {
                                crate::lanes::count(&TRIAL_FACTOR_STATS[1], 1);
                                w.reuse_trial_factors(lu);
                                let out = m.step_factored(
                                    w,
                                    &mut f,
                                    ft,
                                    u,
                                    t,
                                    h,
                                    f0,
                                    norm,
                                    self.ros_end_value,
                                );
                                crate::profile::count(
                                    &self.id,
                                    crate::profile::Counter::JacobianReuses,
                                    1,
                                );
                                crate::lanes::count(&JAC_REUSE_STATS[1], 1);
                                return (out, true);
                            }
                        }
                        if let Some(start) = &start {
                            w.jac.clone_from(start);
                            reused = true;
                            crate::profile::count(
                                &self.id,
                                crate::profile::Counter::JacobianReuses,
                                1,
                            );
                            crate::lanes::count(&JAC_REUSE_STATS[1], 1);
                        } else {
                            jac(&mut w.jac, u, t);
                            save_trial_start_jacobian(leaf, t, &w.jac);
                        }
                        if m.factor_formed(w, h).is_none() {
                            return (RosOutcome::Singular, reused);
                        }
                        // The first run of a pair keeps its factors for the
                        // second's step of the same index.
                        let out =
                            m.step_factored(w, &mut f, ft, u, t, h, f0, norm, self.ros_end_value);
                        match role {
                            Some((TrialRole::First(pair), k)) => {
                                crate::lanes::count(&TRIAL_FACTOR_STATS[0], 1);
                                put_trial_factor(leaf, pair, k, (w.take_trial_factors(), h, t));
                            }
                            Some((TrialRole::Second(_), _)) => {
                                crate::lanes::count(&TRIAL_FACTOR_STATS[2], 1);
                            }
                            _ => {}
                        }
                        (out, reused)
                    };
                    let (mut o, reused) = step(w, true);
                    if reused && o == RosOutcome::Singular {
                        // No stages have run. Retry with this step's exact
                        // Jacobian, leaving the cached start intact.
                        o = step(w, false).0;
                    } else if reused && trial && w.unew.iter().any(|x| !x.to_f64().is_finite()) {
                        // D273: a step on a reused Jacobian or reused factors
                        // that leaves a non-finite state is taken again with
                        // this step's own Jacobian and factors.
                        crate::lanes::count(&TRIAL_FACTOR_STATS[4], 1);
                        o = step(w, false).0;
                    }
                    let tk1 = reuse.map_or(t, |c| c.0);
                    match o {
                        RosOutcome::Singular => Attempt {
                            e: None,
                            tk1,
                            singular: true,
                            newton_fail: false,
                        },
                        RosOutcome::Done(e) => Attempt {
                            e,
                            tk1,
                            singular: false,
                            newton_fail: false,
                        },
                    }
                }
                (LeafMethod::Imp(m, _), MethodWork::Imp(w)) => {
                    let mut fp = |part: Part, o: &mut [T], uu: &[T], tt: f64| match sw {
                        Some(s) => s.rhs_part(part, o, uu, pb, tt),
                        None => b.rhs_part(part, o, uu, pb, tt),
                    };
                    let mut jp = |part: Part, o: &mut MatrixStorage<T>, uu: &[T], tt: f64| {
                        crate::profile::count(&self.id, crate::profile::Counter::Jacobians, 1);
                        match sw {
                            Some(s) => s.jac_part(part, o, uu, pb, tt),
                            None => b.jac_part(part, o, uu, pb, tt),
                        }
                    };
                    let mut nrm =
                        |e: &[f64], un: &[T], unew: &[T]| self.error_norm_noting(tol, e, un, unew);
                    // Newton increments are never the signal's (§6.2).
                    let mut inc = |e: &[f64], un: &[T], unew: &[T]| error_norm(e, un, unew, tol);
                    w.reuse = call.reuse_factor;
                    w.keep_stages = call.record_stages || self.integrand.is_some();
                    let o = m.step(
                        w,
                        &mut fp,
                        &mut jp,
                        u,
                        t,
                        h,
                        newton_mode,
                        want_err,
                        &mut nrm,
                        &mut inc,
                    );
                    let (e, singular, newton_fail) = match o {
                        ImplicitOutcome::Singular => (None, true, false),
                        ImplicitOutcome::NewtonFailure => (None, false, true),
                        ImplicitOutcome::Done(e) => (e, false, false),
                    };
                    Attempt {
                        e,
                        tk1: t,
                        singular,
                        newton_fail,
                    }
                }
                _ => unreachable!("the leaf's workspace matches its method"),
            }
        };
        // The mode at the invocation's start, and the monitors there
        // (spec/methods.md §16.3, §16.6), with the parameters as the
        // invocation receives them.
        let run_err = |e: String| Error::Unimplemented(format!("leaf {}: {e}", self.id));
        // A decision's own evaluations: a fault in one is the leaf's error,
        // not the rates its NaN would give (spec/plan.md §5.4.1).
        let decide = |t: f64, d: &mut dyn FnMut() -> Result<(), String>| {
            let (r, fault) = crate::switching::catching_fault(d);
            if let Some(f) = fault {
                return Err(Error::Run(format!(
                    "leaf {}: deciding the sides of its switching surfaces at t = {t:?}: {f}",
                    self.id
                )));
            }
            r.map_err(run_err)
        };
        // The mode is that of the first step's field, with the held inputs and
        // the frozen sum a step of size `h` from here takes (spec/plan.md
        // §5.4.1, spec/run-config.md §4.6).
        let start = |mon: &mut Vec<f64>, pbuf: &mut [f64], u: &[T], h: f64| -> Result<(), Error> {
            let Some(s) = sw else { return Ok(()) };
            b.set_step(t0, t1 - t0);
            s.set_scale(t1 - t0);
            let pb = self.params(call.p, pbuf, Some(h), call);
            let mut prepare = || b.freeze(u, pb, t0, h, &held);
            decide(t0, &mut || s.start_with(u, call.p, t0, &mut prepare))?;
            // An `every` entry fires only on a step.
            held.borrow_mut().pending.clear();
            *mon = s.monitors(u, call.p, t0);
            Ok(())
        };
        let mut mon: Vec<f64> = Vec::new();
        // A frozen firing or a held input bound to the leaf step can
        // change the starting side on each attempt.
        let size_dependent = !self.frozen.is_empty() || (leaf_bound && b.holds.is_some());
        if let Some((steps, _)) = call.replay {
            start(&mut mon, pbuf, u, steps.first().map_or(t1 - t0, |s| s[1]))?;
        } else if !size_dependent {
            start(&mut mon, pbuf, u, t1 - t0)?;
        }
        // After every accepted step (spec/methods.md §16.6): when a monitor
        // crossed, the decisions at its end; a change of mode drops the
        // stored first-same-as-last value, which is the old mode's field.
        let after_step = |cache: &mut Option<(f64, f64)>,
                          mon: &mut Vec<f64>,
                          u: &[T],
                          (ta, t, h): (f64, f64, f64)|
         -> Result<(), Error> {
            let Some(s) = sw else { return Ok(()) };
            b.set_step(ta, h);
            let end = s.monitors(u, call.p, t);
            if crate::switching::Switched::<T>::crossed(mon, &end) {
                let before = s.mode.borrow().clone();
                decide(t, &mut || s.after(mon, &end, u, call.p, t))?;
                if *s.mode.borrow() != before {
                    *cache = None;
                }
                *mon = s.monitors(u, call.p, t);
            } else {
                *mon = end;
            }
            Ok(())
        };
        // Replay: the recorded steps, controller off (spec/tape.md §3).
        if let Some((steps, clips)) = call.replay {
            if steps.first().is_some_and(|s| s[0] != t0) {
                return Err(Error::Run(format!(
                    "replay: leaf {}: the recorded steps start at {:?}, the invocation at {t0:?}",
                    self.id, steps[0][0]
                )));
            }
            crate::kept_steps::begin_invocation();
            // Clips are recorded in step order, one per step at most.
            let mut clips = clips.iter().peekable();
            for (i, s) in steps.iter().enumerate() {
                let (t, h) = (s[0], s[1]);
                let (ts, interior) = stops.next_after(t);
                let (_, is_stop) = stop_rule(t, h, ts);
                let tnew = if is_stop { ts } else { t + h };
                let mask = clips.next_if(|c| c.0 == i).map(|c| c.1.clone());
                let tk1 = if is_stop && h < eps_f64(t) {
                    // A skipped tiny stop step, recognized by the same rule.
                    if mask.is_some() {
                        return Err(Error::Run(format!(
                            "replay: leaf {}: a recorded clip on skipped step {i}",
                            self.id
                        )));
                    }
                    None
                } else {
                    let a = take(w, pbuf, fsal, cache, u, t, h, false);
                    if a.singular {
                        return Err(Error::Run(format!(
                            "replay: leaf {}: W is singular on recorded step {i}",
                            self.id
                        )));
                    }
                    if a.newton_fail {
                        return Err(Error::Run(format!(
                            "replay: leaf {}: Newton failed on recorded step {i}",
                            self.id
                        )));
                    }
                    if let Some(mk) = &mask {
                        self.clip_frozen(w.unew_mut(), mk)?;
                    }
                    Some(a.tk1)
                };
                let step = Accepted {
                    t,
                    h,
                    tk1,
                    clip: mask,
                    stop: (is_stop && interior).then_some(tnew),
                };
                self.accept(
                    call,
                    &mut out,
                    &mut compact_steps,
                    (w, fsal),
                    pbuf,
                    &mut cache,
                    u,
                    step,
                    &mut sample,
                    sw,
                )?;
                held.borrow_mut().commit();
                after_step(&mut cache, &mut mon, u, (t, tnew, h))?;
            }
            if let Some((k, _)) = clips.next() {
                return Err(Error::Run(format!(
                    "replay: leaf {}: a recorded clip at step {k} is out of order or past its {} steps",
                    self.id,
                    steps.len()
                )));
            }
            out.rhs_calls = w.nf() as u64;
            // Replay carries the held tendencies to the next invocation, as
            // the forward run does.
            persist.held = held.into_inner().held;
            return Ok(out);
        }

        let dtmin = self.dtmin;
        let dtmax = self.dtmax.unwrap_or(t1 - t0);
        let fix = |h: f64, t: f64| fix_dt(h, t, dtmin, dtmax);
        let ctrl = if adaptive {
            Some(self.controller.as_ref().ok_or_else(|| {
                Error::Config(format!(
                    "leaf {}: {} has no error estimate, so the leaf must give dt (D52)",
                    self.id, self.alg
                ))
            })?)
        } else {
            None
        };
        // KPP's rule (spec/methods.md §8.7, D222): KPP's INTEGRATE starts
        // every call afresh, from Hstart and with no rejection history, so
        // every invocation of the leaf does.
        let kpp_rule = ctrl.is_some_and(|c| c.kind == ControllerKind::KPP);
        if kpp_rule {
            persist.proposal = None;
            persist.ctrl = ctrl.map(|c| c.initial_state());
        }
        if adaptive && persist.proposal.is_none() {
            let h0 = match self.dt0 {
                Some(d) => fix(d, t0),
                // KPP's own Hstart without RCNTRL(3): MAX(Hmin, DeltaMin),
                // DeltaMin = 1e-5 (rosenbrock.f90:339-340).
                None if kpp_rule => fix(dtmin.max(1e-5), t0),
                None => {
                    let cap = dtmax.min(stops.next_after(t0).0 - t0);
                    if size_dependent {
                        start(&mut mon, pbuf, u, cap)?;
                    }
                    // The build refuses a "leaf" binding here (spec/methods.md §9).
                    let pb = self.params(call.p, pbuf, Some(0.0), call);
                    let inp = InitDtInput {
                        u0: u,
                        t0,
                        dtmin,
                        // Capped at the first stop, as OrdinaryDiffEqCore's
                        // _determine_initdt does (spec/methods.md §9).
                        dtmax: cap,
                        tol,
                        order: self.method.order(),
                        small: 1e-6,
                    };
                    // Its evaluations at t0 and t0 + h belong to a first step
                    // from t0, which ends at the first stop at the latest
                    // (operator-interface.md §8.4.1). They are of the field
                    // in the leaf's mode at the start (spec/methods.md §16.3).
                    b.set_step(t0, inp.dtmax);
                    b.freeze(u, pb, t0, inp.dtmax, &held);
                    let (h0, nf) = initial_dt(&inp, &mut |o, uu, tt| match sw {
                        Some(s) => s.rhs_part(Part::All, o, uu, pb, tt),
                        None => b.rhs(o, uu, pb, tt),
                    });
                    out.rhs_calls += nf as u64;
                    h0
                }
            };
            persist.proposal = Some(h0);
        }
        // Fixed substeps: dt, or one step of the node's Δ for "step" and
        // "accumulated" (Δ without `every`), landing on the end by the stop rule.
        let fixed_dt = match self.dt_mode {
            DtMode::Fixed(dt) => dt,
            _ => t1 - t0,
        };
        let mut hctrl = persist.proposal.unwrap_or(f64::NAN);
        let maxiters = self
            .maxiters
            .unwrap_or(if adaptive { 1_000_000 } else { u64::MAX });
        let mut t = t0;
        let mut iter: u64 = 0;
        // Whether the leaf's previous step attempt was accepted. An invocation
        // ends on an accepted step, so at entry this is whether the leaf has
        // accepted a step: the first attempt of the run counts as following a
        // rejection, as in OrdinaryDiffEq (its `accept_step` starts false).
        let mut prev_accepted = persist.ctrl.as_ref().is_some_and(|c| c.accepted_any);
        // A located crossing (spec/methods.md §16.6): the step's start and
        // the bracket `(lo, hi]` of sizes its first crossing lies in.
        let mut event: Option<(f64, f64, f64)> = None;
        loop {
            if t >= t1 {
                break;
            }
            let (ts, interior) = stops.next_after(t);
            let hc0 = if adaptive { fix(hctrl, t) } else { fixed_dt };
            // After a located crossing, the step from its start is at most
            // the bracket's end; one longer than its start is the event step.
            let ev = event.filter(|&(te, _, hi)| te == t && hi <= hc0);
            let hc = ev.map_or(hc0, |(_, _, hi)| hi);
            let (h, is_stop) = stop_rule(t, hc, ts);
            let is_event = ev.is_some_and(|(_, lo, _)| h > lo);
            iter += 1;
            // Limits and return codes (spec/methods.md §12), checked before
            // every attempt in SciMLBase `check_error`'s order. A step at or
            // below dtmin is allowed only when the previous attempt was
            // accepted and this one lands on the stop, or when a located
            // crossing's bracket sized it (spec/methods.md §16.6).
            // KPP may also start an invocation at exactly dtmin (§8.7).
            if let Some(rc) = self.attempt_refusal(
                h,
                iter,
                maxiters,
                adaptive,
                ev.is_some(),
                kpp_rule,
                prev_accepted,
                t,
                ts,
            ) {
                out.retcode = rc;
                break;
            }
            if out.accepted == 0 && size_dependent {
                start(&mut mon, pbuf, u, h)?;
            }
            let tnew = if is_stop { ts } else { t + h };
            if is_stop && h < eps_f64(t) {
                // handle_tstop_step!: accepted without computing it; recorded
                // and counted, and the stored first-same-as-last value dropped.
                // Nothing else changes: not the proposal, the controller's
                // history or whether the leaf has accepted a step (spec/methods.md §10).
                let step = Accepted {
                    t,
                    h,
                    tk1: None,
                    clip: None,
                    stop: interior.then_some(tnew),
                };
                self.accept(
                    call,
                    &mut out,
                    &mut compact_steps,
                    (w, fsal),
                    pbuf,
                    &mut cache,
                    u,
                    step,
                    &mut sample,
                    sw,
                )?;
                after_step(&mut cache, &mut mon, u, (t, tnew, h))?;
                t = tnew;
                continue;
            }
            let Attempt {
                e,
                tk1,
                singular,
                newton_fail,
            } = {
                self.begin_attempt();
                take(w, pbuf, fsal, cache, u, t, h, adaptive)
            };
            self.end_attempt(e);
            let violation = !singular
                && !newton_fail
                && ((self.violates(w.unew()) && !self.domain.as_ref().is_some_and(|d| d.clip))
                    || self.stage_violates(w));
            if let Some(ctrl) = ctrl {
                let cs = persist
                    .ctrl
                    .as_mut()
                    .expect("adaptive leaf has controller state");
                let reject_to = match self.decide(ctrl, cs, e, singular, newton_fail, violation, h)
                {
                    Decided::Reject(hn) => Some(hn),
                    Decided::Accept(..)
                        if sw.is_some_and(|s| {
                            !is_event && {
                                let end = s.monitors(w.unew(), call.p, tnew);
                                crate::switching::Switched::<T>::crossed(&mon, &end)
                            }
                        }) =>
                    {
                        // spec/methods.md §16.6: the step crosses a
                        // switching surface. It is not taken; the
                        // crossing is located and the next attempt
                        // ends there.
                        let s = sw.expect("checked");
                        let (lo, hi) = self.locate(s, &mon, call.p, h, t, |x| {
                            let a = take(w, pbuf, fsal, cache, u, t, x, false);
                            (!a.singular && !a.newton_fail).then(|| w.unew().to_vec())
                        });
                        event = Some((t, lo, hi));
                        continue;
                    }
                    Decided::Accept(ev, e) => {
                        let hb =
                            proposal_base(is_event, is_stop, prev_accepted, h, hc, hc0, t, fix);
                        let prop = ctrl.accept(cs, &ev, e, hb);
                        hctrl = fix((tnew + prop) - tnew, tnew);
                        None
                    }
                };
                if let Some(hn) = reject_to {
                    out.rejected += 1;
                    jac_kept.set(sw.is_none() && !trial_reuse && self.keeps_jacobian());
                    hctrl = hn;
                    prev_accepted = false;
                    continue;
                }
            } else {
                // A singular W at fixed dt cannot shrink the step: Unstable.
                if newton_fail {
                    // A fixed step cannot shrink: ConvergenceFailure (§12).
                    out.retcode = Retcode::ConvergenceFailure;
                    break;
                }
                if singular || w.unew().iter().any(|x| !x.is_finite()) {
                    out.retcode = Retcode::Unstable;
                    if out.failure.is_none() {
                        // A scope unit's leaf index i is model DOF
                        // model_dofs[i], not its own dofs[i] (unit-local).
                        let unit_dofs = self.unit.as_ref().map(|un| un.target.model_dofs());
                        let dofs = unit_dofs.as_deref().unwrap_or(&self.dofs);
                        let step = (out.accepted + 1, t, h);
                        let nonfinite = self.dof_names.nonfinite(dofs, u, w.unew(), step);
                        out.failure = unstable_failure(singular, nonfinite, step);
                    }
                    break;
                }
                if violation {
                    out.retcode = Retcode::DomainViolation;
                    break;
                }
            }
            // Accepted.
            let clip = self.clip(w.unew_mut());
            let step = Accepted {
                t,
                h,
                tk1: Some(tk1),
                clip,
                stop: (is_stop && interior).then_some(tnew),
            };
            self.accept(
                call,
                &mut out,
                &mut compact_steps,
                (w, fsal),
                pbuf,
                &mut cache,
                u,
                step,
                &mut sample,
                sw,
            )?;
            held.borrow_mut().commit();
            after_step(&mut cache, &mut mon, u, (t, tnew, h))?;
            jac_kept.set(false);
            prev_accepted = true;
            t = tnew;
        }
        if adaptive {
            persist.proposal = Some(hctrl);
        }
        persist.held = held.into_inner().held;
        out.rhs_calls += w.nf() as u64;
        Ok(out)
    }
}

/// Why a fixed step `(number, t, h)` ended the invocation as `Unstable`,
/// `nonfinite` naming the entries of the new state that are not finite.
fn unstable_failure(
    singular: bool,
    nonfinite: Option<String>,
    (n, t, h): (u64, f64, f64),
) -> Option<String> {
    match (singular, nonfinite) {
        (true, Some(m)) => Some(format!("singular matrix; {m}")),
        (true, None) => Some(format!(
            "singular matrix (every entry of the new state finite), in step {n} of the invocation, from t = {t} with h = {h}"
        )),
        (false, m) => m,
    }
}

/// `fix_dt_at_bounds`: `h` within `[max(dtmin, eps(t)), dtmax]`; a NaN
/// stays NaN, as Julia's `min` and `max` keep it, and the attempt ends
/// DtNaN.
pub(crate) fn fix_dt(h: f64, t: f64, dtmin: f64, dtmax: f64) -> f64 {
    if h.is_nan() {
        h
    } else {
        h.min(dtmax).max(eps_f64(t).max(dtmin))
    }
}

/// An adaptive step attempt's outcome under its controller
/// ([`LeafSpec::decide`]).
pub(crate) enum Decided {
    /// Rejected; the next attempt's size.
    Reject(f64),
    /// The controller accepts the step with error `e`; its evaluation.
    Accept(earthsci_integrator_solvers::controller::Evaluation, f64),
}

/// The size an accepted step's proposal is formed from (D61,
/// spec/methods.md §8.6): after a stop step shortened from the
/// controller's size `hc`, the shortened `h` when the previous attempt was
/// accepted, and `hc` when this is the leaf's first attempt of the run or
/// follows a rejection. OrdinaryDiffEqCore 4.19.0 restores the size
/// modify_dt_for_tstops! saved; after an accepted step its second call (in
/// loopheader!) saves the shortened size, raised to dtmin by the
/// fix_dt_at_bounds! before it. The event step of a located crossing
/// (spec/methods.md §16.6) proposes from the controller's size before it
/// was shortened, `hc0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn proposal_base(
    is_event: bool,
    is_stop: bool,
    prev_accepted: bool,
    h: f64,
    hc: f64,
    hc0: f64,
    t: f64,
    fix: impl Fn(f64, f64) -> f64,
) -> f64 {
    match (is_stop, prev_accepted) {
        _ if is_event => hc0,
        (false, _) => h,
        (true, true) => fix(h, t),
        (true, false) => hc,
    }
}

impl<T: Scalar> LeafSpec<T> {
    /// The return code that ends the loop before an attempt of size `h`
    /// from `t` (spec/methods.md §12), checked in SciMLBase `check_error`'s
    /// order; `None` to attempt it. A step at or below dtmin is allowed
    /// only when the previous attempt was accepted and this one lands on
    /// the stop `ts`, or when a located crossing's bracket sized it (`ev`,
    /// spec/methods.md §16.6). KPP may also start an invocation at exactly
    /// dtmin (§8.7).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attempt_refusal(
        &self,
        h: f64,
        iter: u64,
        maxiters: u64,
        adaptive: bool,
        ev: bool,
        kpp_rule: bool,
        prev_accepted: bool,
        t: f64,
        ts: f64,
    ) -> Option<Retcode> {
        let dtmin = self.dtmin;
        if h.is_nan() {
            Some(Retcode::DtNaN)
        } else if iter > maxiters {
            Some(Retcode::MaxIters)
        } else if adaptive
            && !ev
            && dtmin > 0.0
            && h <= dtmin
            && !(kpp_rule && iter == 1 && h == dtmin)
            && (!prev_accepted || t + h < ts)
        {
            Some(Retcode::DtLessThanMin)
        } else if adaptive && !prev_accepted && h <= eps_f64(t) {
            Some(Retcode::Unstable)
        } else {
            None
        }
    }

    /// An adaptive attempt of size `h` under the controller: rejected, with
    /// the next size, or accepted by the controller (a switching crossing
    /// may still refuse it, spec/methods.md §16.6). `e` is the attempt's
    /// error, `None` when it has none (a singular `W`, a failed Newton
    /// solve); `violation` says that its new state or stages leave the
    /// domain.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decide(
        &self,
        ctrl: &Controller,
        cs: &mut earthsci_integrator_solvers::controller::ControllerState,
        e: Option<f64>,
        singular: bool,
        newton_fail: bool,
        violation: bool,
        h: f64,
    ) -> Decided {
        let e = e.unwrap_or(2.0);
        if singular {
            // spec/methods.md §4.2, §8.5: rejected as if E were 2,
            // OrdinaryDiffEq's set_EEst!(integrator, 2). The step is
            // rejected whatever the controller decides (under PID,
            // E = 2 can pass accept_safety); the new size is the
            // controller's rejection size for E = 2, with no change
            // to KPP's rejection flags.
            crate::profile::count(&self.id, crate::profile::Counter::Singular, 1);
            let ev = ctrl.evaluate(cs, e);
            Decided::Reject(ctrl.rejection_size(cs, &ev, h))
        } else if newton_fail {
            // spec/methods.md §5.2 step 8, §8.5: h ← h/failfactor
            // (OrdinaryDiffEqCore src/integrators/controllers.jl:488-491).
            Decided::Reject(h / ctrl.failfactor)
        } else if !e.is_finite() || violation {
            // spec/methods.md §7 (non-finite E) and §8.5 (domain).
            Decided::Reject(h * ctrl.qmin)
        } else {
            let ev = ctrl.evaluate(cs, e);
            match ev.decision {
                // h is the step attempted, shortened if it was a stop step.
                Decision::Reject => Decided::Reject(ctrl.reject(cs, &ev, h)),
                Decision::Accept => Decided::Accept(ev, e),
            }
        }
    }
}

/// A leaf's calls over its state vector (operator-interface.md §1, §8.2),
/// for one invocation: [`LeafSpec::bound`].
///
/// Operators act on the whole model state. A leaf that writes every DOF
/// passes its vectors to them as they are. A leaf that writes part of the
/// state advances only that part: each call places the leaf's `u` into the
/// model state at the leaf's DOFs, with the background (the model state at
/// the start of the invocation) everywhere else, so every other state is a
/// constant of the leaf; it places `u`-shaped arguments (`v`, `w`, `μ_i`,
/// `ν`) at the leaf's DOFs with zeros elsewhere, and reads the leaf's DOFs
/// of the result. The operators' sums are formed in the model state, from
/// the leaf's values of an accumulated output, so each of the leaf's
/// entries is the same sum, in the same order, as a call on the whole
/// state. A Jacobian entry in a row or column outside the leaf is dropped
/// (§8.3).
///
/// Each call writes only the leaf's DOFs of the model-state vectors, so a
/// call costs the leaf's length, not the model's: the background does not
/// change within an invocation, an argument buffer is zero outside the
/// leaf's DOFs, and an operator only adds into its output, so the output
/// buffer's entries outside the leaf's DOFs, which are never read, need
/// not be reset. The model state is the caller's (shared, or shared with
/// other leaves and put back after each call), or a copy the leaf keeps
/// ([`BoundWork`]); the output and argument buffers are the calling
/// thread's, taken for the length of a call, so a leaf keeps nothing sized
/// to the model state unless it copies its background (a grouped
/// subcycle has a leaf per group, spec/methods.md §18.5).
pub struct Bound<'a, T: Scalar> {
    pub leaf: &'a LeafSpec<T>,
    /// The buffers, returned to the leaf's pool when the invocation ends.
    w: RefCell<Option<BoundWork<T>>>,
    /// Where a partial leaf's calls find the model state.
    model: ModelState<'a, T>,
    /// The step the calls belong to ([`set_step`](Bound::set_step)), which
    /// chooses the forcing they take (operator-interface.md §8.4.1).
    step: Cell<Option<StepSpan>>,
    /// The frozen operators' sum at the current step's start, over the
    /// leaf's DOFs ([`freeze`](Bound::freeze)); empty when the leaf has none.
    frozen: RefCell<Vec<T>>,
    /// The model-space slow tendency of this invocation's split RK stage.
    stage_constant: Option<&'a [T]>,
    /// Held inputs belong to this invocation, including its rejected steps.
    holds: Option<StepHolds>,
}

/// A leaf's right-hand side for a grouped subcycle's first-pair estimate
/// ([`LeafSpec::estimate_rhs`]).
pub(crate) struct EstimateRhs<'a, T: Scalar> {
    b: Bound<'a, T>,
    p: &'a [f64],
    buf: BoundParamBuffer,
    model: &'a RefCell<&'a mut [T]>,
}

impl<T: Scalar> EstimateRhs<'_, T> {
    /// Adds the leaf's right-hand side at time `t`, at the model state with
    /// the values `x` at the DOFs `err` (ascending), into `out` at the
    /// leaf's DOFs among `err` (`out[i]` at `err[i]`).
    pub(crate) fn add_rhs(&self, out: &mut [T], err: &[usize], x: &[T], t: f64) {
        let leaf = self.b.leaf;
        let xl: Vec<T> = {
            let m = self.model.borrow();
            leaf.dofs
                .iter()
                .map(|&j| err.binary_search(&j).map_or(m[j], |i| x[i]))
                .collect()
        };
        let mut f = vec![T::zero(); xl.len()];
        let p = if leaf.binds.is_empty() {
            self.p
        } else {
            self.buf.as_slice()
        };
        self.b.rhs(&mut f, &xl, p, t);
        for (&j, &v) in leaf.dofs.iter().zip(&f) {
            if let Ok(i) = err.binary_search(&j) {
                out[i] += v;
            }
        }
    }
}

/// The background of one invocation of a partial leaf
/// ([`LeafSpec::invoke_with`]).
enum Background<'a, T> {
    /// Copied into the leaf's pooled model state.
    Copy(&'a [T]),
    /// The caller's model state, which the calls write their leaf states
    /// into ([`LeafSpec::bound_shared`]).
    Shared(&'a mut [T]),
}

/// Where the calls of a partial leaf's [`Bound`] find the model state.
enum ModelState<'a, T> {
    /// [`BoundWork::state`]: a copy of the background, its leaf DOFs set
    /// by each call.
    Pooled,
    /// The caller's model state, as it is: each call's leaf state is that
    /// state at the leaf's DOFs ([`LeafSpec::bound_at`]).
    Fixed(&'a [T]),
    /// The caller's model state, its leaf DOFs set by each call
    /// ([`LeafSpec::bound_shared`]).
    Shared(RefCell<&'a mut [T]>),
    /// A model state shared with other bound leaves, its leaf DOFs set by
    /// each call and put back after it ([`LeafSpec::bound_over`]).
    Overlay(&'a RefCell<&'a mut [T]>),
}

/// The model-state buffers of a [`Bound`], kept by its leaf across
/// invocations.
pub struct BoundWork<T> {
    n_model: usize,
    /// The restriction used by the argument buffers and Jacobian offsets.
    /// `None` denotes the full model state.
    leaf_dofs: Option<Vec<usize>>,
    /// The id of the leaf's `dofs` it was built for ([`LeafDofs::id`]).
    dofs_id: u64,
    /// `leaf_dofs` as contiguous runs `(model DOF, leaf index, length)`.
    runs: Vec<(usize, usize, usize)>,
    /// The model state of [`ModelState::Pooled`]: the background, with the
    /// leaf's DOFs set by each call.
    state: Vec<T>,
    /// Under [`ModelState::Overlay`], the shared model state's values at
    /// the leaf's DOFs during a call, put back when it returns.
    saved: Vec<T>,
    /// The storage of [`Bound::frozen`], and a scratch tendency for
    /// [`Bound::freeze`].
    frozen: Vec<T>,
    frozen_k: Vec<T>,
    /// Per operator, the cached Jacobian storage and offsets for this leaf.
    jac: Vec<OperatorJacWork<T>>,
}

struct OperatorJacWork<T> {
    /// Retain the allocation identity across invocations.
    operator: Weak<dyn Operator<T>>,
    indexed: JacOverScratch<T>,
    column: Option<ColumnPoints>,
    reduced: ReducedScatter,
    block_offsets: Option<BlockOffsets>,
    static_offsets: Option<StaticOffsets>,
}

impl<T: Scalar> BoundWork<T> {
    fn new(leaf: &LeafSpec<T>) -> Self {
        BoundWork {
            n_model: leaf.n_model,
            leaf_dofs: leaf.is_partial().then(|| leaf.dofs.to_vec()),
            dofs_id: leaf.dofs.id(),
            runs: if leaf.is_partial() {
                dof_runs(&leaf.dofs)
            } else {
                Vec::new()
            },
            state: Vec::new(),
            saved: Vec::new(),
            frozen: Vec::new(),
            frozen_k: Vec::new(),
            jac: leaf
                .ops
                .iter()
                .map(|op| OperatorJacWork {
                    operator: Arc::downgrade(op),
                    indexed: JacOverScratch::default(),
                    column: None,
                    reduced: ReducedScatter::default(),
                    block_offsets: None,
                    static_offsets: None,
                })
                .collect(),
        }
    }

    /// Whether the buffers were built for the leaf's current DOFs: the same
    /// [`LeafDofs::id`], which changes with every change to the list. A
    /// debug build also compares the DOFs themselves and asserts the two
    /// checks agree.
    fn same_dofs(&self, leaf: &LeafSpec<T>) -> bool {
        let same = self.leaf_dofs.is_some() == leaf.is_partial() && self.dofs_id == leaf.dofs.id();
        if cfg!(debug_assertions) && same {
            let want = leaf.is_partial().then_some(leaf.dofs.as_slice());
            debug_assert_eq!(
                self.leaf_dofs.as_deref(),
                want,
                "same LeafDofs id, different DOFs"
            );
        }
        same
    }

    fn matches(&self, leaf: &LeafSpec<T>) -> bool {
        self.n_model == leaf.n_model
            && self.same_dofs(leaf)
            && self.jac.len() == leaf.ops.len()
            && self
                .jac
                .iter()
                .zip(&leaf.ops)
                .all(|(work, op)| std::ptr::addr_eq(work.operator.as_ptr(), Arc::as_ptr(op)))
    }
}

impl<T: Scalar> Drop for Bound<'_, T> {
    fn drop(&mut self) {
        if let Some(mut w) = self.w.get_mut().take() {
            w.frozen = std::mem::take(self.frozen.get_mut());
            if let Ok(mut v) = self.leaf.bound_work.lock() {
                v.push(w);
            }
        }
    }
}

impl<T: Scalar> std::ops::Deref for Bound<'_, T> {
    type Target = LeafSpec<T>;
    fn deref(&self) -> &LeafSpec<T> {
        self.leaf
    }
}

/// The held tendencies of a leaf's frozen `every` entries over one
/// invocation (spec/run-config.md §4.6, D145): `held` from the entry's last
/// firing on an accepted step, and `pending` from a firing on the current
/// step attempt, which becomes held only when that step is accepted, so a
/// rejected attempt does not change what later steps hold.
pub struct HeldFrozen {
    pub held: Vec<Option<Vec<f64>>>,
    pub pending: Vec<Option<Vec<f64>>>,
}

impl HeldFrozen {
    /// The current attempt's step was accepted: its firings are now held.
    pub fn commit(&mut self) {
        for (h, p) in self.held.iter_mut().zip(self.pending.iter_mut()) {
            if let Some(v) = p.take() {
                *h = Some(v);
            }
        }
    }
}

/// Whether some `phase + k·period`, `k ≥ 0`, lies in `[a, b)` (spec/run-config.md §4.9).
pub fn fires_in(period: f64, phase: f64, a: f64, b: f64) -> bool {
    let k = ((a - phase) / period).ceil().max(0.0);
    let tf = phase + k * period;
    tf >= a && tf < b
}

/// `dofs` (ascending) as maximal runs of consecutive DOFs: `(first DOF,
/// its index in dofs, length)`.
pub(crate) fn dof_runs(dofs: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (i, &j) in dofs.iter().enumerate() {
        match runs.last_mut() {
            Some((m, _, n)) if *m + *n == j => *n += 1,
            _ => runs.push((j, i, 1)),
        }
    }
    runs
}

/// `v[dofs[i]] = x[i]`, with `dofs` given as its [`dof_runs`].
fn put_runs<T: Copy>(v: &mut [T], runs: &[(usize, usize, usize)], x: &[T]) {
    for &(m, i, n) in runs {
        v[m..m + n].copy_from_slice(&x[i..i + n]);
    }
}

/// `x[i] = v[dofs[i]]`, with `dofs` given as its [`dof_runs`].
fn take_runs<T: Copy>(x: &mut [T], runs: &[(usize, usize, usize)], v: &[T]) {
    for &(m, i, n) in runs {
        x[i..i + n].copy_from_slice(&v[m..m + n]);
    }
}

/// `x = v` at `dofs`, `x` cleared first, with `dofs` given as its
/// [`dof_runs`].
fn save_runs<T: Copy>(x: &mut Vec<T>, runs: &[(usize, usize, usize)], v: &[T]) {
    x.clear();
    for &(m, _, n) in runs {
        x.extend_from_slice(&v[m..m + n]);
    }
}

/// Model-sized buffers kept by each thread for the calls of partial leaves
/// ([`Bound`]): a call takes them and gives them back, so the buffers a
/// thread holds are as many as the calls it has in progress, however many
/// leaves it calls (a grouped subcycle has a leaf per group).
mod model_buf {
    use super::Scalar;
    use std::any::{Any, TypeId};
    use std::cell::RefCell;

    /// One scalar type's buffers: outputs, whose contents are unspecified,
    /// and arguments, which are zero.
    struct Bufs<T> {
        out: Vec<Vec<T>>,
        zero: Vec<Vec<T>>,
    }

    thread_local! {
        static BUFS: RefCell<Vec<(TypeId, Box<dyn Any>)>> = const { RefCell::new(Vec::new()) };
    }

    fn with<T: Scalar, R>(f: impl FnOnce(&mut Bufs<T>) -> R) -> R {
        BUFS.with(|b| {
            let mut b = b.borrow_mut();
            let id = TypeId::of::<T>();
            let k = match b.iter().position(|(t, _)| *t == id) {
                Some(k) => k,
                None => {
                    let bufs: Bufs<T> = Bufs {
                        out: Vec::new(),
                        zero: Vec::new(),
                    };
                    b.push((id, Box::new(bufs)));
                    b.len() - 1
                }
            };
            f(b[k].1.downcast_mut().expect("the buffers of their type"))
        })
    }

    /// A buffer of length `n` whose contents are unspecified.
    pub(super) fn take_out<T: Scalar>(n: usize) -> Vec<T> {
        let mut v = with(|b: &mut Bufs<T>| b.out.pop()).unwrap_or_default();
        v.resize(n, T::zero());
        v
    }

    pub(super) fn put_out<T: Scalar>(v: Vec<T>) {
        with(|b: &mut Bufs<T>| b.out.push(v));
    }

    /// A buffer of `n` zeros.
    pub(super) fn take_zero<T: Scalar>(n: usize) -> Vec<T> {
        let mut v = with(|b: &mut Bufs<T>| b.zero.pop()).unwrap_or_default();
        v.resize(n, T::zero());
        debug_assert!(v.iter().all(|x| x.to_bits_u64() == T::zero().to_bits_u64()));
        v
    }

    /// Gives back a buffer from [`take_zero`], zero again.
    pub(super) fn put_zero<T: Scalar>(v: Vec<T>) {
        with(|b: &mut Bufs<T>| b.zero.push(v));
    }
}

impl<'a, T: Scalar> Bound<'a, T> {
    /// Says that the calls that follow belong to the step from `t` of size
    /// `h` (operator-interface.md §8.4.1): every call evaluates its
    /// operators with the forcing that step takes at the call's time
    /// ([`crate::forcing::ForcingTimeline::select`]). The forward step,
    /// its replay, its adjoint and the initial step-size estimate each set
    /// it before their first call, so the same evaluation in each takes
    /// the same buffers.
    pub fn set_step(&self, t: f64, h: f64) {
        self.step.set(Some(StepSpan { start: t, h }));
    }

    /// Evaluates the leaf's frozen operators once at the step's start state
    /// `u` (spec/run-config.md §4.6, D145); every right-hand side of the
    /// step then adds their sum. A no-op for a leaf without them. Call it
    /// after [`set_step`](Bound::set_step), before the step's first stage.
    pub fn freeze(&self, u: &[T], p: &[f64], t: f64, h: f64, held: &RefCell<HeldFrozen>) {
        let leaf = self.leaf;
        // §5.4.1 (D165): the held inputs of the leaf's operators, and of
        // its frozen ones, at the step's start state; inside a
        // split_explicit stage, those the node took at the stage's
        // predictor instead (D176).
        if StageHoldScope::current().is_none() {
            self.hold_inputs(u, p, t);
        }
        if leaf.frozen.is_empty() {
            return;
        }
        let mut c = std::mem::take(&mut *self.frozen.borrow_mut());
        c.clear();
        c.resize(u.len(), T::zero());
        let mut ck = std::mem::take(
            &mut self
                .w
                .borrow_mut()
                .as_mut()
                .expect("a bound leaf has its buffers")
                .frozen_k,
        );
        ck.resize(u.len(), T::zero());
        let mut hf = held.borrow_mut();
        let HeldFrozen { held, pending } = &mut *hf;
        held.resize(leaf.frozen.len(), None);
        // A new attempt: an earlier attempt's firings were not accepted.
        pending.clear();
        pending.resize(leaf.frozen.len(), None);
        for (k, op) in leaf.frozen.iter().enumerate() {
            let every = leaf.frozen_every.get(k).copied().flatten();
            // An every entry fires on a step [t, t + h) that contains a
            // firing time, and on its first accepted step (nothing is held
            // yet).
            let fires = match every {
                None => true,
                Some((period, phase)) => held[k].is_none() || fires_in(period, phase, t, t + h),
            };
            if fires {
                self.lift(&mut ck, u, true, &[], |o, uu, _| op.rhs(o, uu, p, t));
                if every.is_some() {
                    pending[k] = Some(ck.iter().map(|x| x.to_f64()).collect());
                }
                for (a, b) in c.iter_mut().zip(&ck) {
                    *a += *b;
                }
            } else if let Some(hk) = &held[k] {
                for (a, &b) in c.iter_mut().zip(hk) {
                    *a += T::from_f64(b);
                }
            }
        }
        *self.frozen.borrow_mut() = c;
        if let Some(w) = self.w.borrow_mut().as_mut() {
            w.frozen_k = ck;
        }
    }

    /// Evaluates the held inputs (spec/plan.md §5.4.1, D165) of the leaf's
    /// operators, and of its frozen ones, at the leaf state `u`, into the
    /// invocation's held values. Call it after [`set_step`](Bound::set_step).
    pub fn hold_inputs(&self, u: &[T], p: &[f64], t: f64) {
        let ops = self.leaf.ops.iter().chain(self.leaf.frozen.iter());
        for (op, calls) in ops.zip(&self.leaf.calls) {
            if op.holds() {
                self.model(u, &[], |uu, _| op.hold_for(calls, uu, p, t));
            }
        }
    }

    /// The bits of the held inputs [`Bound::hold_inputs`] took, in the
    /// operators' order, for the key of a kept Jacobian (D284); `None` when
    /// an operator's are not known.
    fn held_key(&self) -> Option<Vec<u64>> {
        let _scope = self.scope();
        let mut key = Vec::new();
        self.visit_held_key(&mut |slice| {
            key.extend(slice.iter().map(|x| x.to_bits()));
            true
        })
        .then_some(key)
    }

    // Called inside the step scope entered by model().
    fn held_key_matches(&self, mut key: &[u64]) -> bool {
        self.visit_held_key(&mut |slice| {
            let Some((bits, rest)) = key.split_at_checked(slice.len()) else {
                return false;
            };
            key = rest;
            slice.iter().zip(bits).all(|(x, &b)| x.to_bits() == b)
        }) && key.is_empty()
    }

    fn visit_held_key(&self, visit: &mut dyn FnMut(&[f64]) -> bool) -> bool {
        let mut ops = self.leaf.ops.iter().chain(&self.leaf.frozen);
        let mut calls = self.leaf.calls.iter();
        ops.all(|op| op.visit_held_key(calls.next().map_or(&[], |c| c), visit))
    }

    /// The frozen operators' sum over the leaf's DOFs, or an empty vector
    /// when the leaf has none.
    pub fn frozen_sum(&self) -> Vec<T> {
        self.frozen.borrow().clone()
    }

    /// Exchanges the frozen operators' sum with `v`: the sum without a
    /// copy, when the bound leaf has no further use for it.
    pub(crate) fn swap_frozen(&self, v: &mut Vec<T>) {
        std::mem::swap(&mut *self.frozen.borrow_mut(), v);
    }

    /// The step in progress, and the model state shared with other leaves
    /// ([`LeafSpec::bound_over`]).
    pub(crate) fn step_over(&self) -> Option<(StepSpan, &'a RefCell<&'a mut [T]>)> {
        match self.model {
            ModelState::Overlay(model) => Some((self.step.get()?, model)),
            _ => None,
        }
    }

    /// The step of the calls on the calling thread, for the duration of one
    /// call. A call before any [`set_step`](Bound::set_step) is a bug.
    fn scope(&self) -> StepScope {
        let span = self.step.get();
        assert!(
            span.is_some(),
            "leaf {}: an operator call outside a step (no Bound::set_step)",
            self.leaf.id
        );
        StepScope::enter(span, self.holds.as_ref())
    }

    /// Runs `g(u, xs, out)` in the model state: the leaf's state `u` with
    /// the background, its `u`-shaped arguments `xs` spread, and, when
    /// there is an output, a model-state output holding the leaf's `out`
    /// at its DOFs (`out` zeroed first when its flag is set), whose leaf
    /// DOFs are read back into `out`.
    fn in_model(
        &self,
        u: &[T],
        xs: &[&[T]],
        out: Option<(&mut [T], bool)>,
        g: impl FnOnce(&[T], &[&[T]], Option<&mut [T]>),
    ) {
        let _scope = self.scope();
        if !self.leaf.is_partial() {
            let out = out.map(|(o, zero)| {
                if zero {
                    o.iter_mut().for_each(|x| *x = T::zero());
                }
                o
            });
            return g(u, xs, out);
        }
        let n = self.leaf.n_model;
        let mut guard = self.w.borrow_mut();
        let w = guard.as_mut().expect("a bound leaf has its buffers");
        let BoundWork {
            state, runs, saved, ..
        } = w;
        // The model-sized arguments and output come from the thread's
        // buffers (no leaf keeps its own: a grouped subcycle has a leaf per
        // group), the arguments zero outside the calls' leaf DOFs.
        let mut args: Vec<Vec<T>> = xs.iter().map(|_| model_buf::take_zero(n)).collect();
        let mut of = out.as_ref().map(|_| model_buf::take_out(n));
        let mut shared;
        let mut lent = None;
        let st: &[T] = match &self.model {
            ModelState::Pooled => {
                put_runs(state, runs, u);
                state
            }
            ModelState::Fixed(m) => {
                debug_assert!(runs.iter().all(|&(j, i, n)| m[j..j + n]
                    .iter()
                    .zip(&u[i..i + n])
                    .all(|(a, b)| a.to_f64().to_bits() == b.to_f64().to_bits())));
                m
            }
            ModelState::Shared(m) => {
                shared = m.borrow_mut();
                put_runs(&mut shared, runs, u);
                &shared
            }
            ModelState::Overlay(m) => {
                let mut m = m.borrow_mut();
                save_runs(saved, runs, &m);
                put_runs(&mut m, runs, u);
                &*lent.insert(m)
            }
        };
        for (a, x) in args.iter_mut().zip(xs) {
            put_runs(a, runs, x);
        }
        // The model-sized arguments, without allocating for the one or two
        // a product call passes.
        let small: [&[T]; 2];
        let many: Vec<&[T]>;
        let xm: &[&[T]] = if xs.len() <= 2 {
            let arg = |k: usize| args.get(k).map_or(&[][..], |a| &a[..]);
            small = [arg(0), arg(1)];
            &small[..xs.len()]
        } else {
            many = args.iter().map(|a| &a[..]).collect();
            &many
        };
        match (out, of.as_mut()) {
            (Some((o, zero)), Some(of)) => {
                // A zeroed output is zeroed in the model state directly.
                if zero {
                    for &(m, _, n) in runs.iter() {
                        of[m..m + n].iter_mut().for_each(|x| *x = T::zero());
                    }
                } else {
                    put_runs(of, runs, o);
                }
                g(st, xm, Some(&mut of[..]));
                take_runs(o, runs, of);
            }
            _ => g(st, xm, None),
        }
        if let Some(m) = lent.as_mut() {
            put_runs(m, runs, saved);
        }
        for mut a in args {
            for &(m, _, n) in runs.iter() {
                a[m..m + n].iter_mut().for_each(|x| *x = T::zero());
            }
            model_buf::put_zero(a);
        }
        if let Some(of) = of {
            model_buf::put_out(of);
        }
    }

    /// `out ← g` at the leaf's DOFs, for a call `g(out_model, u_model, xs)`
    /// that accumulates into a model-state output: `out` is zeroed first
    /// when `zero`, and otherwise accumulated into.
    fn lift(
        &self,
        out: &mut [T],
        u: &[T],
        zero: bool,
        xs: &[&[T]],
        g: impl FnOnce(&mut [T], &[T], &[&[T]]),
    ) {
        self.in_model(u, xs, Some((out, zero)), |uu, xm, o| {
            g(o.expect("an output"), uu, xm)
        })
    }

    /// Runs `g(u_model, xs)` with the state and arguments in the model state.
    fn model(&self, u: &[T], xs: &[&[T]], g: impl FnOnce(&[T], &[&[T]])) {
        self.in_model(u, xs, None, |uu, xm, _| g(uu, xm))
    }

    /// `out = Σ_{k ∈ part} J_k(u)` in the leaf's matrix storage. Planned
    /// operators cache offsets for column and sparse-block storage. The
    /// fallback calls `jac` for the whole state or `jac_over` for the leaf's DOFs.
    fn lift_jac(&self, part: Part, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        let _scope = self.scope();
        out.clear();
        let leaf = self.leaf;
        let partial = leaf.is_partial();
        if !partial
            && !matches!(
                out,
                MatrixStorage::Banded { .. }
                    | MatrixStorage::SparseBlock(_)
                    | MatrixStorage::StaticBlock { .. }
            )
        {
            for op in leaf.part_ops(part) {
                op.jac(out, u, p, t);
            }
            return;
        }
        let mut guard = self.w.borrow_mut();
        let w = guard.as_mut().expect("a bound leaf has its buffers");
        let mut shared;
        let mut lent = None;
        let model_u: &[T] = if partial {
            match &self.model {
                ModelState::Pooled => {
                    put_runs(&mut w.state, &w.runs, u);
                    w.state.as_slice()
                }
                ModelState::Fixed(m) => m,
                ModelState::Shared(m) => {
                    shared = m.borrow_mut();
                    put_runs(&mut shared, &w.runs, u);
                    &shared
                }
                ModelState::Overlay(m) => {
                    let mut m = m.borrow_mut();
                    save_runs(&mut w.saved, &w.runs, &m);
                    put_runs(&mut m, &w.runs, u);
                    &*lent.insert(m)
                }
            }
        } else {
            u
        };
        let dofs = partial.then_some(leaf.dofs.as_slice());
        for (k, (op, sc)) in leaf.ops.iter().zip(&mut w.jac).enumerate() {
            if !leaf.in_part(k, part) {
                continue;
            }
            if let Some(planned) = op
                .as_any()
                .and_then(|op| op.downcast_ref::<PlannedOperator>())
            {
                let assembled = match out {
                    MatrixStorage::Banded { layout, data } => {
                        planned.jac_column((layout, data), dofs, model_u, p, t, &mut sc.column);
                        true
                    }
                    MatrixStorage::SparseBlock(matrix) => {
                        planned.jac_reduced(matrix, dofs, model_u, p, t, &mut sc.reduced)
                            || planned.jac_dense_blocks(
                                matrix,
                                dofs,
                                model_u,
                                p,
                                t,
                                &mut sc.block_offsets,
                            )
                    }
                    MatrixStorage::StaticBlock {
                        ncells,
                        pattern,
                        data,
                    } => planned.jac_static_blocks(
                        (*ncells, pattern, data),
                        dofs,
                        model_u,
                        p,
                        t,
                        &mut sc.static_offsets,
                    ),
                    _ => false,
                };
                if assembled {
                    continue;
                }
            }
            if let Some(dofs) = dofs {
                op.jac_over(out, dofs, model_u, p, t, &mut sc.indexed);
            } else {
                op.jac(out, model_u, p, t);
            }
        }
        if let Some(m) = lent.as_mut() {
            put_runs(m, &w.runs, &w.saved);
        }
    }

    /// `out = Σ_k f_k(u, p, t)`, operators in declared order (operator-interface.md §3).
    pub fn rhs(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        self.rhs_part(Part::All, out, u, p, t)
    }

    /// Sums the split tendencies using each operator's parameters.
    pub(crate) fn rhs_with_params<P: AsRef<[f64]>>(
        &self,
        out: &mut [T],
        u: &[T],
        params: impl Iterator<Item = P>,
        t: f64,
    ) {
        self.lift(out, u, true, &[], |o, uu, _| {
            for (op, p) in self.leaf.ops.iter().zip(params) {
                op.rhs(o, uu, p.as_ref(), t);
            }
        });
    }

    /// `out = Σ_k J_k(u)ᵀ w`.
    pub fn vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        self.lift(out, u, true, &[w], |o, uu, x| {
            for op in &self.leaf.ops {
                op.vjp_u(o, uu, p, t, x[0]);
            }
        })
    }

    /// [`vjp_u`](Self::vjp_u) at a state where no Jacobian was formed
    /// ([`Operator::state_product`]).
    pub fn state_product(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        self.lift(out, u, true, &[w], |o, uu, x| {
            for op in &self.leaf.ops {
                op.state_product(o, uu, p, t, x[0]);
            }
        })
    }

    /// `out += Σ_k f_{k,p}(u)ᵀ w`.
    pub fn vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, w: &[T]) {
        self.vjp_p_part(Part::All, out, u, p, t, w)
    }

    /// `out = Σ_k J_k(u)` in the leaf's matrix storage.
    pub fn jac(&self, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        self.lift_jac(Part::All, out, u, p, t)
    }

    /// `out = Σ_{k ∈ part} f_k(u, p, t)`.
    pub fn rhs_part(&self, part: Part, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        self.lift(out, u, true, &[], |o, uu, _| {
            for op in self.leaf.part_ops(part) {
                op.rhs(o, uu, p, t);
            }
        });
        // The frozen sum is a constant of the step: explicit (D145).
        // Outside IMEX the implicit part is every term (and the frozen sum).
        if part != Part::Implicit || self.leaf.imex_implicit.is_empty() {
            let c = self.frozen.borrow();
            for (o, &x) in out.iter_mut().zip(c.iter()) {
                *o += x;
            }
            if let Some(slow) = self.stage_constant {
                let guard = self.w.borrow();
                match guard.as_ref() {
                    Some(w) if self.leaf.is_partial() => {
                        for &(m, i, n) in &w.runs {
                            for (o, &x) in out[i..i + n].iter_mut().zip(&slow[m..m + n]) {
                                *o += x;
                            }
                        }
                    }
                    _ => {
                        for (o, &j) in out.iter_mut().zip(&self.dofs) {
                            *o += slow[j];
                        }
                    }
                }
            }
        }
    }

    /// `out = Σ_{k ∈ part} J_k(u)` in the leaf's matrix storage.
    pub fn jac_part(&self, part: Part, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        self.lift_jac(part, out, u, p, t)
    }

    /// `out += Σ_{k ∈ part} J_k(u)ᵀ w`.
    pub fn vjp_u_part(&self, part: Part, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        self.lift(out, u, false, &[w], |o, uu, x| {
            for op in self.leaf.part_ops(part) {
                op.vjp_u(o, uu, p, t, x[0]);
            }
        })
    }

    /// [`vjp_u_part`](Self::vjp_u_part) at a state where no Jacobian of the
    /// part was formed ([`Operator::state_product`]).
    pub fn state_product_part(
        &self,
        part: Part,
        out: &mut [T],
        u: &[T],
        p: &[f64],
        t: f64,
        w: &[T],
    ) {
        self.lift(out, u, false, &[w], |o, uu, x| {
            for op in self.leaf.part_ops(part) {
                op.state_product(o, uu, p, t, x[0]);
            }
        })
    }

    /// Linearized IMEX formed only the implicit Jacobian. Accumulate both
    /// parts in declared order (spec/operator-interface.md §3).
    pub(crate) fn imex_state_product(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        self.lift(out, u, false, &[w], |o, uu, x| {
            for (k, op) in self.leaf.ops.iter().enumerate() {
                if self.leaf.in_part(k, Part::Implicit) {
                    op.vjp_u(o, uu, p, t, x[0]);
                } else {
                    op.state_product(o, uu, p, t, x[0]);
                }
            }
        })
    }

    /// `out += Σ_{k ∈ part} f_{k,p}(u)ᵀ w`.
    pub fn vjp_p_part(&self, part: Part, out: &mut [f64], u: &[T], p: &[f64], t: f64, w: &[T]) {
        self.model(u, &[w], |uu, x| {
            for op in self.leaf.part_ops(part) {
                if op.provides(Call::VjpP) {
                    op.vjp_p(out, uu, p, t, x[0]);
                }
                if op.forcing_active() {
                    op.forcing_cotangent(ForcingKind::Vjp, uu, p, t, x);
                }
            }
        })
    }

    /// The pairs `(μ_i, w_i)` as a flat list of arguments, and back.
    fn flat<'m>(mu: &[MuPair<'m, T>]) -> Vec<&'m [T]> {
        mu.iter().flat_map(|&(m, w)| [m, w]).collect()
    }
    fn pairs<'m>(x: &[&'m [T]]) -> Vec<MuPair<'m, T>> {
        x.as_chunks::<2>().0.iter().map(|&[m, w]| (m, w)).collect()
    }

    /// `out += Σ_{k ∈ part} ∇_u Σ_i μ_iᵀ J_k(u) w_i` (zero for operators linear in `u`).
    pub fn hess_u_part(
        &self,
        part: Part,
        out: &mut [T],
        u: &[T],
        p: &[f64],
        t: f64,
        mu: &[MuPair<'_, T>],
    ) {
        self.lift(out, u, false, &Self::flat(mu), |o, uu, x| {
            let mu = Self::pairs(x);
            for op in self.leaf.part_ops(part).filter(|o| !o.linear_in_u()) {
                op.hess_u(o, uu, p, t, &mu);
            }
        })
    }

    /// `out += Σ_{k ∈ part} ∇_p Σ_i μ_iᵀ J_k(u) w_i`.
    pub fn hess_p_part(
        &self,
        part: Part,
        out: &mut [f64],
        u: &[T],
        p: &[f64],
        t: f64,
        mu: &[MuPair<'_, T>],
    ) {
        self.model(u, &Self::flat(mu), |uu, x| {
            let mu = Self::pairs(x);
            for op in self.leaf.part_ops(part) {
                if op.provides(Call::HessP) {
                    op.hess_p(out, uu, p, t, &mu);
                }
                if op.forcing_active() {
                    op.forcing_cotangent(ForcingKind::Hess, uu, p, t, x);
                }
            }
        })
    }

    /// `out[K] = g_K(u, p, t)` for every switching surface `K` of the
    /// leaf's operators (spec/methods.md §16.2).
    pub fn switching(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64) {
        self.model(u, &[], |uu, _| {
            for op in &self.leaf.ops {
                op.switching(out, uu, p, t);
            }
        })
    }

    /// `out = Σ_k ∂f_k/∂t` over the operators that depend on `t`.
    pub fn ft(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        self.lift(out, u, true, &[], |o, uu, _| {
            for op in self.leaf.ops.iter().filter(|o| o.depends_on_t()) {
                op.ft(o, uu, p, t);
            }
        })
    }

    /// `out += Σ_k ∇_u Σ_i μ_iᵀ J_k(u) w_i` (zero for operators linear in `u`).
    pub fn hess_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]) {
        self.hess_u_part(Part::All, out, u, p, t, mu)
    }

    /// `out += Σ_k ∇_p Σ_i μ_iᵀ J_k(u) w_i`.
    pub fn hess_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]) {
        self.hess_p_part(Part::All, out, u, p, t, mu)
    }

    /// `out += Σ_k ∇_u (νᵀ ∂f_k/∂t)` over the operators that depend on `t`.
    pub fn ft_vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, nu: &[T]) {
        self.lift(out, u, false, &[nu], |o, uu, x| {
            for op in self.leaf.ops.iter().filter(|o| o.depends_on_t()) {
                op.ft_vjp_u(o, uu, p, t, x[0]);
            }
        })
    }

    /// `out += Σ_k ∇_p (νᵀ ∂f_k/∂t)` over the operators that depend on `t`.
    pub fn ft_vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, nu: &[T]) {
        self.model(u, &[nu], |uu, x| {
            for op in self.leaf.ops.iter().filter(|o| o.depends_on_t()) {
                if op.provides(Call::FtVjpP) {
                    op.ft_vjp_p(out, uu, p, t, x[0]);
                }
                if op.forcing_active() {
                    op.forcing_cotangent(ForcingKind::Ft, uu, p, t, x);
                }
            }
        })
    }
}

/// An accepted step, for [`LeafSpec::accept`].
struct Accepted {
    t: f64,
    h: f64,
    /// The time of the first stage; `None` for a skipped tiny stop step.
    tk1: Option<f64>,
    clip: Option<Vec<usize>>,
    /// The interior stop the step lands on.
    stop: Option<f64>,
}

/// The stops of an invocation: its interior stops, ascending, then its end,
/// walked forward as the steps advance.
struct Stops<'a> {
    stops: &'a [f64],
    t1: f64,
    /// The first interior stop not yet passed.
    next: usize,
}

impl Stops<'_> {
    /// The first stop after `t`, and whether it is an interior stop (not the
    /// end). `t` never decreases between calls.
    fn next_after(&mut self, t: f64) -> (f64, bool) {
        while self.next < self.stops.len() && self.stops[self.next] <= t {
            self.next += 1;
        }
        match self.stops.get(self.next) {
            Some(&s) => (s, true),
            None => (self.t1, false),
        }
    }
}

/// The landing tolerance of spec/methods.md §10, `100 eps(max(|a|, |b|))`:
/// a time within it of a stop lands on the stop.
pub fn landing_tol(a: f64, b: f64) -> f64 {
    100.0 * eps_f64(a.abs().max(b.abs()))
}

/// spec/methods.md §10: with `d = ts − t` and `tol = 100 eps(max(|t|, |ts|))`,
/// an ordinary step when `h + tol < d`, otherwise a stop step of size
/// `min(h, d)` that ends at `ts` exactly.
pub fn stop_rule(t: f64, h: f64, ts: f64) -> (f64, bool) {
    let d = ts - t;
    if h + landing_tol(t, ts) < d {
        (h, false)
    } else {
        (h.min(d), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planned::load_plan;
    use crate::schedule::RunSpec;
    use std::path::Path;

    /// D273: a second run takes the first's factors only for a step of the
    /// size they were formed for, to the rounding of the times; a step of
    /// another size (one cut by an interior stop) factors its own.
    #[test]
    fn trial_factors_are_taken_only_for_the_same_step_size() {
        use earthsci_integrator_solvers::linalg::{LinearSolver, LinsolveKind, Structure};
        let leaf = "astem";
        let _scope = JacReuseScope::enter::<f64>(0.0, JacobianReuse::Trial, Arc::default());
        let lu = || LinearSolver::<f64>::new(LinsolveKind::DenseLu, Structure::Dense, 2).unwrap();
        let (refused, _) = trial_factor_refusals();
        // Halves of 5e-14 at t near 6.45 differ by one unit in the last
        // place of t, a relative 1.7 %; they are the same step size.
        let (a, b) = (6.451634615631_f64, 6.451634615631_f64 + 1.0569e-13);
        let m = a + (b - a) / 2.0;
        let (h1, h2) = (m - a, b - m);
        assert_ne!(h1, h2);
        put_trial_factor::<f64>(leaf, 1, 0, (lu(), h1, a));
        assert!(take_trial_factor::<f64>(leaf, 1, 0, m, h2).is_some());
        put_trial_factor::<f64>(leaf, 1, 1, (lu(), h1, a));
        assert!(take_trial_factor::<f64>(leaf, 1, 1, m, h1 / 2.0).is_none());
        // Dropped, not kept for a later step.
        assert!(take_trial_factor::<f64>(leaf, 1, 1, m, h1).is_none());
        assert!(trial_factor_refusals().0 > refused);
    }

    #[test]
    fn second_run_releases_unmatched_trial_factors() {
        let scope = JacReuseScope::enter::<f64>(0.0, JacobianReuse::Trial, Arc::default());
        let first = scope.first_run::<f64>().unwrap();
        for k in 0..2 {
            let lu = LinearSolver::<f64>::new(LinsolveKind::DenseLu, Structure::Dense, 2).unwrap();
            put_trial_factor("leaf", 1, k, (lu, 0.25, k as f64 * 0.25));
        }
        drop(first);
        let second = scope.second_run::<f64>().unwrap();
        assert!(take_trial_factor::<f64>("leaf", 1, 0, 0.5, 0.25).is_some());
        drop(second);
        assert!(take_trial_factor::<f64>("leaf", 1, 1, 0.75, 0.25).is_none());
    }

    #[test]
    fn successive_trial_starts_reuse_matrix_data() {
        // Each start is another group's.
        let save = |t| {
            let _scope = JacReuseScope::enter::<f64>(t, JacobianReuse::Trial, Arc::default());
            let mut jac = MatrixStorage::zeros(Structure::Dense, 2);
            jac.add(0, 0, t);
            save_trial_start_jacobian("leaf", t, &jac);
            let saved = trial_start_jacobian::<f64>("leaf").unwrap();
            assert_eq!(*saved, jac);
            saved.data().as_ptr()
        };
        assert_eq!(save(1.0), save(2.0));
    }

    /// A scope takes the memory of one that ended, and nothing of what that
    /// one found: no Jacobian, no factors and no count of steps.
    #[test]
    fn a_recycled_scope_reads_nothing_of_another_group() {
        use earthsci_integrator_solvers::linalg::{LinearSolver, LinsolveKind};
        {
            let scope = JacReuseScope::enter::<f64>(0.0, JacobianReuse::Trial, Arc::default());
            let _first = scope.first_run::<f64>().unwrap();
            assert_eq!(trial_role_step::<f64>("leaf").unwrap().1, 0);
            assert_eq!(trial_role_step::<f64>("leaf").unwrap().1, 1);
            let jac = MatrixStorage::<f64>::zeros(Structure::Dense, 1);
            save_trial_start_jacobian("leaf", 0.0, &jac);
            let lu = LinearSolver::new(LinsolveKind::DenseLu, Structure::Dense, 1).unwrap();
            put_trial_factor::<f64>("leaf", 1, 0, (lu, 0.25, 0.0));
        }
        let scope = JacReuseScope::enter::<f64>(0.0, JacobianReuse::Trial, Arc::default());
        with_trial::<f64, _>(|c| assert!(c.leaves.contains_key("leaf"))).expect("its memory");
        assert!(trial_start_jacobian::<f64>("leaf").is_none());
        assert_eq!(trial_role_step::<f64>("leaf").unwrap().1, 0);
        let _first = scope.first_run::<f64>().unwrap();
        assert!(take_trial_factor::<f64>("leaf", 1, 0, 0.0, 0.25).is_none());
    }

    #[test]
    fn trial_start_cache_stores_only_the_matrix() {
        let _scope = JacReuseScope::enter::<f64>(0.0, JacobianReuse::Trial, Arc::default());
        let mut jac = MatrixStorage::zeros(Structure::Dense, 1);
        jac.add(0, 0, 2.0);
        save_trial_start_jacobian("leaf", 0.0, &jac);
        save_trial_start_jacobian(
            "leaf",
            0.5,
            &MatrixStorage::<f64>::zeros(Structure::Dense, 1),
        );
        assert_eq!(*trial_start_jacobian::<f64>("leaf").unwrap(), jac);
        assert!(trial_jacobian("leaf", &[1.0], 0.0, &[], |_| true).is_none());
    }

    #[test]
    fn trial_jacobian_start_survives_midpoint_evaluations() {
        let leaf = "leaf";
        let t = 0.0;
        let u = [1.0, 2.0];
        let p = [3.0];
        let varies = Arc::new(GroupVaries {
            state: vec![1],
            params: vec![0],
        });
        let scope = JacReuseScope::enter::<f64>(t, JacobianReuse::Start, varies);
        let mut start = MatrixStorage::zeros(Structure::Dense, 1);
        start.add(0, 0, 2.0);
        save_trial_jacobian(leaf, &u, t, &p, vec![5], &start);

        let midpoint = MatrixStorage::zeros(Structure::Dense, 1);
        for m in [0.5, 0.25, 0.125] {
            save_trial_jacobian(leaf, &u, m, &p, vec![5], &midpoint);
            assert_eq!(
                trial_jacobian(leaf, &u, t, &p, |held| held == [5])
                    .unwrap()
                    .matrix,
                start
            );
        }
        // A different state or unbound parameter where the group's can
        // differ, or a different held input, is a different start.
        assert!(trial_jacobian(leaf, &[1.0, 4.0], t, &p, |held| held == [5]).is_none());
        assert!(trial_jacobian(leaf, &u, t, &[4.0], |held| held == [5]).is_none());
        assert!(trial_jacobian(leaf, &u, t, &p, |held| held == [6]).is_none());
        drop(scope);
        assert!(trial_jacobian(leaf, &u, t, &p, |held| held == [5]).is_none());
    }

    #[test]
    fn a_cache_without_a_key_list_matches_no_point() {
        let _scope = JacReuseScope::enter::<f64>(0.0, JacobianReuse::Trial, Arc::default());
        let jac = MatrixStorage::zeros(Structure::Dense, 1);
        save_trial_jacobian("leaf", &[1.0], 0.0, &[], vec![], &jac);
        assert!(with_trial::<f64, _>(|c| c.leaves.is_empty()).unwrap());
        // Check lookup independently by inserting an entry directly.
        let at = JacAt {
            u: vec![],
            t: 0.0f64.to_bits(),
            p: vec![],
            held: vec![],
            whole: (vec![1.0f64.to_bits()], vec![]),
            matrix: jac,
        };
        with_trial::<f64, _>(|c| {
            c.leaves.entry("leaf".to_owned()).or_default().recent = Some(Rc::new(at));
        })
        .unwrap();
        assert!(trial_jacobian("leaf", &[1.0], 0.0, &[], |_| true).is_none());
    }

    #[test]
    #[should_panic(expected = "outside it differs")]
    fn trial_jacobian_checks_omitted_state_in_unit_tests() {
        let varies = Arc::new(GroupVaries {
            state: vec![0],
            params: vec![],
        });
        let _scope = JacReuseScope::enter::<f64>(0.0, JacobianReuse::Start, varies);
        let jac = MatrixStorage::zeros(Structure::Dense, 1);
        save_trial_jacobian("leaf", &[1.0, 2.0], 0.0, &[], vec![], &jac);
        let _ = trial_jacobian("leaf", &[1.0, 3.0], 0.0, &[], |_| true);
    }

    #[test]
    fn trial_jacobian_checks_held_before_state_bits() {
        let varies = Arc::new(GroupVaries {
            state: vec![0, 1],
            params: vec![],
        });
        let _scope = JacReuseScope::enter::<f64>(0.0, JacobianReuse::Start, varies);
        let jac = MatrixStorage::zeros(Structure::Dense, 1);
        save_trial_jacobian("leaf", &[1.0, 2.0], 0.0, &[], vec![5], &jac);

        // A state mismatch would short-circuit a lookup that checks state first.
        let mut checked_held = false;
        let cached = trial_jacobian("leaf", &[1.0, 3.0], 0.0, &[], |held| {
            checked_held = true;
            held == [6]
        });
        assert!(checked_held);
        assert!(cached.is_none());
    }

    #[test]
    fn dof_names_describe_cells_column_major() {
        // Two states in canonical order: "A" over (3, 2) at DOFs 0..6, the
        // scalar "b" at DOF 6, "c" over (2) at DOFs 7..9.
        let mut ext = std::collections::BTreeMap::new();
        ext.insert("A".to_string(), (0, vec![3, 2]));
        ext.insert("b".to_string(), (6, vec![]));
        ext.insert("c".to_string(), (7, vec![2]));
        let names = DofNames::new(&ext, &[]);
        assert_eq!(names.describe(0), "A[1, 1]");
        // Column-major: the first index varies fastest.
        assert_eq!(names.describe(1), "A[2, 1]");
        assert_eq!(names.describe(4), "A[2, 2]");
        assert_eq!(names.describe(6), "b");
        assert_eq!(names.describe(8), "c[2]");
        assert_eq!(names.describe(9), "DOF 9");
        // Without extents, the per-DOF variable names.
        let toy = DofNames::new(&Default::default(), &["y1".into(), "y2".into()]);
        assert_eq!(toy.describe(1), "y2 (DOF 1)");
        // States that hold every DOF: the variable names are never read,
        // and are not kept; a DOF past them is still "DOF n".
        let vars: Vec<String> = (0..9).map(|i| format!("v{i}")).collect();
        let held = DofNames::new(&ext, &vars);
        assert!(held.variables.is_empty());
        assert_eq!(held.describe(8), "c[2]");
        assert_eq!(held.describe(9), "DOF 9");
        // A gap (no state at DOF 6): kept, and read there.
        ext.remove("b");
        let gap = DofNames::new(&ext, &vars);
        assert_eq!(gap.describe(6), "v6 (DOF 6)");
        // The first non-finite entry of a leaf over model DOFs [7, 8].
        let m = names
            .nonfinite(&[7, 8], &[1.0, 2.0], &[3.0, f64::NAN], (4, 0.5, 0.1))
            .unwrap();
        assert!(m.starts_with("first non-finite state c[2] = NaN (model DOF 8; 2 at the step's start; 1 non-finite in all), in step 4"), "{m}");
        assert!(!m.contains("also non-finite"), "{m}");
        let m = names
            .nonfinite(
                &[0, 7, 8],
                &[1.0, 2.0, 3.0],
                &[f64::NAN, 3.0, f64::INFINITY],
                (1, 0.0, 0.1),
            )
            .unwrap();
        assert!(m.starts_with("first non-finite state A[1, 1] = NaN"), "{m}");
        assert!(
            m.ends_with("; also non-finite, with the value at the step's start: c[2] (3)"),
            "{m}"
        );
        assert!(names
            .nonfinite(&[7], &[1.0], &[3.0], (1, 0.0, 0.1))
            .is_none());
    }

    #[test]
    fn full_state_banded_jacobian_caches_column_offsets() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/toy_column_staggered/trbdf2.golden");
        let plan = load_plan::<f64>(&dir).unwrap();
        let spec = RunSpec::with_problem(plan.problem, &plan.run_config, plan.tspan, None).unwrap();
        let leaf = &spec.schedule.leaves[0];
        assert!(!leaf.is_partial());
        let layout = leaf.column_layout.as_ref().unwrap();
        let u = spec.u0();
        let p = &spec.problem.p;
        let t = spec.tspan.0;

        let bound = leaf.bound(&u);
        bound.set_step(t, spec.macro_dt);
        let mut cached = MatrixStorage::banded(layout.clone());
        bound.jac(&mut cached, &u, p, t);
        assert!(bound.w.borrow().as_ref().unwrap().jac[0].column.is_some());

        let _scope = bound.scope();
        let mut indexed = MatrixStorage::banded(layout.clone());
        for op in &leaf.ops {
            op.jac(&mut indexed, &u, p, t);
        }
        assert_eq!(cached.data(), indexed.data());
    }

    #[test]
    fn sparse_block_jacobian_reuses_offsets_only_for_the_same_layout() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/cell_block_wide/rodas4.golden");
        let plan = load_plan::<f64>(&dir).unwrap();
        let mut spec =
            RunSpec::with_problem(plan.problem, &plan.run_config, plan.tspan, None).unwrap();
        let u = spec.u0();
        let p = &spec.problem.p;
        let t = spec.tspan.0;
        let leaf = &mut spec.schedule.leaves[0];
        let model_layout = leaf.cell_layout.clone().unwrap();
        for partial in [false, true] {
            let first = if partial {
                // Hold the first cell fixed. The remaining points now need remapping.
                leaf.dofs
                    .modify(|dofs| dofs.retain(|d| !model_layout.blocks()[0].contains(d)));
                let blocks = model_layout.blocks()[1..]
                    .iter()
                    .map(|block| {
                        block
                            .iter()
                            .map(|d| leaf.dofs.binary_search(d).unwrap())
                            .collect()
                    })
                    .collect();
                Arc::new(CellBlockLayout::new(leaf.dofs.len(), blocks).unwrap())
            } else {
                model_layout.clone()
            };
            assert_eq!(leaf.is_partial(), partial);
            let mut blocks = first.blocks().to_vec();
            blocks.rotate_left(1);
            let other = Arc::new(CellBlockLayout::new(first.n(), blocks).unwrap());
            let x = leaf.gather(&u);
            let bound = leaf.bound(&u);
            bound.set_step(t, spec.macro_dt);

            let mut first_offsets = Vec::new();
            let mut first_ptr = None;
            let LeafMethod::Ros(method, LinsolveKind::SparseBlockLu) = &leaf.method else {
                panic!("expected sparse-block Rodas4");
            };
            for layout in [&first, &first, &other] {
                let sparse = || method.sparse_block_workspace(Arc::clone(layout)).jac;
                let mut cached = sparse();
                bound.jac(&mut cached, &x, p, t);
                let work = bound.w.borrow();
                let sc = &work.as_ref().unwrap().jac[0];
                assert!(sc.indexed.points.is_none());
                let (resolved, offsets) = sc.block_offsets.as_ref().unwrap();
                assert!(Arc::ptr_eq(resolved, layout));
                if Arc::ptr_eq(layout, &other) {
                    assert_ne!(offsets, &first_offsets);
                } else if let Some(ptr) = first_ptr {
                    assert_eq!(offsets.as_ptr(), ptr);
                } else {
                    first_ptr = Some(offsets.as_ptr());
                    first_offsets.clone_from(offsets);
                }

                let _scope = bound.scope();
                let mut indexed = sparse();
                for op in &leaf.ops {
                    if partial {
                        let mut scratch = JacOverScratch {
                            model: None,
                            points: None,
                        };
                        op.jac_over(&mut indexed, &leaf.dofs, &u, p, t, &mut scratch);
                    } else {
                        op.jac(&mut indexed, &u, p, t);
                    }
                }
                assert_eq!(cached, indexed);
            }
        }
    }

    #[test]
    fn a_fixed_pattern_jacobian_resolves_its_offsets_once() {
        use earthsci_integrator_solvers::static_block::StaticBlockPattern;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/cell_block_wide/rodas4.golden");
        let plan = load_plan::<f64>(&dir).unwrap();
        let spec = RunSpec::with_problem(plan.problem, &plan.run_config, plan.tspan, None).unwrap();
        let (u, p, t) = (spec.u0(), &spec.problem.p, spec.tspan.0);
        let leaf = &spec.schedule.leaves[0];
        assert!(!leaf.is_partial());
        let x = leaf.gather(&u);
        let bound = leaf.bound(&u);
        bound.set_step(t, spec.macro_dt);
        // One cell with every entry, eliminated in two orders.
        let n = x.len();
        let all = (0..n * n).map(|k| (k / n, k % n));
        let back: Vec<usize> = (0..n).rev().collect();
        let patterns = [
            StaticBlockPattern::new(n, &(0..n).collect::<Vec<_>>(), all.clone()).unwrap(),
            StaticBlockPattern::new(n, &back, all).unwrap(),
        ]
        .map(Arc::new);
        for pattern in &patterns {
            let empty = || MatrixStorage::StaticBlock {
                ncells: 1,
                pattern: pattern.clone(),
                data: vec![0.0; n * n],
            };
            let mut ptr = None;
            for _ in 0..2 {
                let mut cached = empty();
                bound.jac(&mut cached, &x, p, t);
                let work = bound.w.borrow();
                let sc = &work.as_ref().unwrap().jac[0];
                let (of, _, offsets) = sc.static_offsets.as_ref().unwrap();
                assert!(Arc::ptr_eq(of, pattern));
                let at = offsets.as_ref().expect("entries of the pattern").as_ptr();
                assert_eq!(*ptr.get_or_insert(at), at);
                let mut indexed = empty();
                let _scope = bound.scope();
                for op in &leaf.ops {
                    op.jac(&mut indexed, &u, p, t);
                }
                assert_eq!(cached.data(), indexed.data());
                assert!(cached.data().iter().any(|&v| v != 0.0));
            }
        }
    }

    /// A plan of `A.u' = −u`, `A.v' = −2v` and `B.w' = −3w`, with the
    /// leaves `a` (A) and `b` (B) in sequence, each forward Euler.
    fn two_leaf_plan() -> RunSpec<f64> {
        use crate::planned::load_plan_files;
        use earthsci_integrator_planner::astdiff::AstDiffBands;
        use earthsci_integrator_planner::{plan_in_memory, Options};
        use serde_json::json;

        let state = |x: f64| json!({"type":"unknown","default":x});
        let dt = |name| json!({"op":"D","args":[name],"wrt":"t"});
        let decay = |k: f64, name| json!({"op":"*","args":[-k, name]});
        let model = json!({
            "esm":"1.3.0","metadata":{"name":"two-leaves"},
            "solver":{"time_span":{"start":0,"end":0.1}},
            "models":{
                "A":{"variables":{"u":state(1.0),"v":state(2.0)},"equations":[
                    {"lhs":dt("u"),"rhs":decay(1.0, "u")},
                    {"lhs":dt("v"),"rhs":decay(2.0, "v")}
                ]},
                "B":{"variables":{"w":state(3.0)},"equations":[
                    {"lhs":dt("w"),"rhs":decay(3.0, "w")}
                ]}
            }
        });
        let config = json!({
            "esm_integrator":"0.1.0","model":"model.esm",
            "operators":{"a":{"select":{"components":"A"}},"b":{"select":{"components":"B"}}},
            "schedule":{"sequence":[
                {"leaf":"a","alg":"ForwardEuler","dt":"step"},
                {"leaf":"b","alg":"ForwardEuler","dt":"step"}
            ]},
            "step":{"dt":0.1}
        });
        let plan = plan_in_memory(
            "case.run.json",
            &serde_json::to_vec(&config).unwrap(),
            &serde_json::to_vec(&model).unwrap(),
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        let plan = load_plan_files::<f64>(&plan.files().unwrap()).unwrap();
        RunSpec::with_problem(plan.problem, &plan.run_config, plan.tspan, None).unwrap()
    }

    fn one_step_call(p: &[f64]) -> LeafCall<'_> {
        LeafCall {
            p,
            t0: 0.0,
            t1: 0.1,
            delta: 0.1,
            macro_dt: 0.1,
            stops: &[],
            no_reuse: &[],
            replay: None,
            replay_shards: None,
            record_stages: false,
            tight_newton: false,
            macro_step: 0,
            reuse_factor: None,
        }
    }

    #[test]
    fn partial_leaf_follows_dofs_changed_in_place() {
        // A partial leaf keeps its DOFs' runs in its pooled workspace; a
        // DOF list changed in place keeps its address and length, so only
        // its id tells the runs are stale.
        let mut spec = two_leaf_plan();
        let at = |name: &str| {
            spec.problem
                .variables
                .iter()
                .position(|v| v == name)
                .unwrap()
        };
        let (iu, iv, iw) = (at("A.u"), at("A.v"), at("B.w"));
        let u0 = spec.u0();
        let p = spec.problem.p.clone();
        let call = one_step_call(&p);
        let leaf = &mut spec.schedule.leaves[0];
        assert!(leaf.is_partial());
        assert_eq!(leaf.dofs.as_slice(), &[iu.min(iv), iu.max(iv)]);
        let mut u = u0.clone();
        leaf.invoke_global(&mut u, &mut leaf.initial_persist(), &call, None)
            .unwrap();
        assert_eq!(u[iu], u0[iu] * (1.0 - 0.1));
        assert_eq!(u[iv], u0[iv] * (1.0 - 0.2));
        assert_eq!(u[iw], u0[iw]);
        // Swap A.v for B.w in place: A's operator does not write B.w, so
        // the leaf now advances A.u, holds B.w, and leaves A.v alone.
        let k = leaf.dofs.iter().position(|&j| j == iv).unwrap();
        leaf.dofs.modify(|d| {
            d[k] = iw;
            d.sort_unstable();
        });
        let mut u = u0.clone();
        leaf.invoke_global(&mut u, &mut leaf.initial_persist(), &call, None)
            .unwrap();
        assert_eq!(u[iu], u0[iu] * (1.0 - 0.1));
        assert_eq!(u[iv], u0[iv], "A.v is no longer the leaf's");
        assert_eq!(u[iw], u0[iw]);
    }

    #[test]
    fn failed_invocation_restores_its_share_of_the_background() {
        // Without stage recording or a sampler, a partial leaf's calls
        // write its state into the caller's `u` itself; an invocation that
        // fails after stepping puts the leaf's DOFs back.
        let spec = two_leaf_plan();
        let u0 = spec.u0();
        let p = spec.problem.p.clone();
        let leaf = &spec.schedule.leaves[0];
        assert!(leaf.is_partial());
        // A replay whose clip list runs past its one step: the step is
        // taken, then the invocation fails.
        let steps = [[0.0, 0.1]];
        let clips = [(3usize, Vec::new())];
        let mut call = one_step_call(&p);
        call.replay = Some((&steps, &clips));
        let mut u = u0.clone();
        let err = leaf.invoke_global(&mut u, &mut leaf.initial_persist(), &call, None);
        assert!(err.is_err(), "{:?}", err.map(|o| o.retcode));
        assert!(
            u.iter().zip(&u0).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{u:?} against {u0:?}"
        );
        // The same replay without the stray clip succeeds and moves them.
        call.replay = Some((&steps, &[]));
        let mut u = u0.clone();
        leaf.invoke_global(&mut u, &mut leaf.initial_persist(), &call, None)
            .unwrap();
        assert_ne!(u, u0);
    }

    #[test]
    fn bound_at_evaluates_as_a_copied_background_does() {
        // `bound_at` evaluates in the caller's model state without copying
        // it; `bound` copies it into the leaf's buffers. Same result.
        let spec = two_leaf_plan();
        let u0 = spec.u0();
        let p = spec.problem.p.clone();
        let leaf = &spec.schedule.leaves[0];
        let x = leaf.gather(&u0);
        let (mut a, mut b) = (vec![0.0; x.len()], vec![0.0; x.len()]);
        let bound = leaf.bound(&u0);
        bound.set_step(0.0, 0.1);
        bound.rhs(&mut a, &x, &p, 0.0);
        drop(bound);
        let at = leaf.bound_at(&u0);
        at.set_step(0.0, 0.1);
        at.rhs(&mut b, &x, &p, 0.0);
        assert_eq!(a, b);
        assert!(a.iter().all(|&v| v != 0.0));
    }

    #[test]
    fn bound_over_evaluates_as_a_copied_background_does_and_puts_it_back() {
        // `bound_over` evaluates in a model state other leaves share: each
        // call places the leaf state there and puts back what was there.
        // Same result as a copied background, the shared state unchanged,
        // and no model-sized buffer kept by the leaf.
        let spec = two_leaf_plan();
        let u0 = spec.u0();
        let p = spec.problem.p.clone();
        let leaf = &spec.schedule.leaves[0];
        assert!(leaf.is_partial());
        let mut x = leaf.gather(&u0);
        x.iter_mut().for_each(|v| *v *= 1.5);
        let (mut a, mut b) = (vec![0.0; x.len()], vec![0.0; x.len()]);
        let (mut ja, mut jb) = (
            MatrixStorage::zeros(Structure::Dense, x.len()),
            MatrixStorage::zeros(Structure::Dense, x.len()),
        );
        let bound = leaf.bound(&u0);
        bound.set_step(0.0, 0.1);
        bound.rhs(&mut a, &x, &p, 0.0);
        bound.jac(&mut ja, &x, &p, 0.0);
        drop(bound);
        let mut shared = u0.clone();
        // A value at the leaf's DOF the calls must put back.
        shared[leaf.dofs[0]] = 7.0;
        let before = shared.clone();
        let model = RefCell::new(&mut shared[..]);
        let over = leaf.bound_over(&model);
        over.set_step(0.0, 0.1);
        over.rhs(&mut b, &x, &p, 0.0);
        over.jac(&mut jb, &x, &p, 0.0);
        drop(over);
        assert_eq!(a, b);
        assert_eq!(ja, jb);
        assert!(a.iter().all(|&v| v != 0.0));
        assert_eq!(shared, before);
        assert_eq!(
            leaf.model_sized_buffers(),
            u0.len(),
            "the copied background's"
        );
        leaf.bound_work.lock().unwrap().clear();
        let model = RefCell::new(&mut shared[..]);
        let over = leaf.bound_over(&model);
        over.set_step(0.0, 0.1);
        over.rhs(&mut b, &x, &p, 0.0);
        drop(over);
        assert_eq!(leaf.model_sized_buffers(), 0);
    }

    /// `bound_at` requires the leaf state of each call to be the model
    /// state's at the leaf's DOFs; a debug build checks it.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic]
    fn bound_at_checks_its_leaf_state_in_a_debug_build() {
        let spec = two_leaf_plan();
        let u0 = spec.u0();
        let p = spec.problem.p.clone();
        let leaf = &spec.schedule.leaves[0];
        let mut x = leaf.gather(&u0);
        x[0] += 1.0;
        let mut out = vec![0.0; x.len()];
        let at = leaf.bound_at(&u0);
        at.set_step(0.0, 0.1);
        at.rhs(&mut out, &x, &p, 0.0);
    }

    #[test]
    fn reduced_jacobian_follows_leaf_changes() {
        use crate::planned::{load_plan_files, LoadedPlan};
        use earthsci_integrator_planner::astdiff::AstDiffBands;
        use earthsci_integrator_planner::{plan_in_memory, Options};
        use earthsci_integrator_solvers::reduction::BlockReduction;
        use earthsci_integrator_solvers::tableau::tableau;
        use serde_json::json;

        fn plan_with_coupling(source: &str) -> LoadedPlan<f64> {
            let state = json!({"type":"unknown","default":1.0});
            let dt = |name| json!({"op":"D","args":[name],"wrt":"t"});
            let model = json!({
                "esm":"1.3.0","metadata":{"name":"change-coupling"},
                "solver":{"time_span":{"start":0,"end":0.2}},
                "models":{"Test":{"variables":{"u":state,"v":state,"w":state,"x":state},"equations":[
                    {"lhs":dt("u"),"rhs":source},
                    {"lhs":dt("v"),"rhs":{"op":"*","args":[-1,"v"]}},
                    {"lhs":dt("w"),"rhs":{"op":"*","args":[-1,"w"]}},
                    {"lhs":dt("x"),"rhs":{"op":"*","args":[-1,"x"]}}
                ]}}
            });
            let config = json!({
                "esm_integrator":"0.1.0","model":"model.esm",
                "operators":{"term":{"select":{"components":"Test"}}},
                "schedule":{"leaf":"term","alg":"TRBDF2"},"step":{"dt":0.1}
            });
            let plan = plan_in_memory(
                "case.run.json",
                &serde_json::to_vec(&config).unwrap(),
                &serde_json::to_vec(&model).unwrap(),
                &Options::default(),
                &AstDiffBands,
            )
            .unwrap();
            load_plan_files(&plan.files().unwrap()).unwrap()
        }

        let plan = plan_with_coupling("v");
        let replacement = plan_with_coupling("w").problem.operator("term").unwrap();
        let mut spec =
            RunSpec::with_problem(plan.problem, &plan.run_config, plan.tspan, None).unwrap();
        let u = spec.u0();
        let p = &spec.problem.p;
        let t = spec.tspan.0;
        let h = spec.macro_dt;
        let leaf = &mut spec.schedule.leaves[0];
        assert!(!leaf.is_partial());
        let pattern = Arc::new(BlockReduction::from_pattern(4, [(0, 1), (0, 2)]).unwrap());
        let method =
            Implicit::from_tableau(tableau("TRBDF2").unwrap(), None, false, false).unwrap();
        let matrix = method.reduced_block_workspace(u.len(), pattern, false).jac;
        let assemble = |leaf: &LeafSpec<f64>, matrix: &MatrixStorage<f64>| {
            let bound = leaf.bound(&u);
            bound.set_step(t, h);
            let mut jac = matrix.clone();
            bound.jac(&mut jac, &leaf.gather(&u), p, t);
            (jac.get(0, 1), jac.get(0, 2))
        };

        assert_eq!(assemble(leaf, &matrix), (1.0, 0.0));
        leaf.ops[0] = replacement.clone();
        assert_eq!(assemble(leaf, &matrix), (0.0, 1.0));
        leaf.ops.push(replacement);
        assert_eq!(assemble(leaf, &matrix), (0.0, 2.0));

        let pattern = Arc::new(BlockReduction::from_pattern(3, [(0, 1), (0, 2)]).unwrap());
        let matrix = method.reduced_block_workspace(3, pattern, false).jac;
        leaf.dofs.set(vec![0, 1, 2]);
        assert_eq!(assemble(leaf, &matrix), (0.0, 2.0));
        leaf.dofs.modify(|d| d[1..].copy_from_slice(&[2, 3]));
        assert_eq!(assemble(leaf, &matrix), (2.0, 0.0));
    }
}
