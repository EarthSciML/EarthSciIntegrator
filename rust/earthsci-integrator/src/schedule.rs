//! The schedule interpreter (spec/run-config.md §4–§5, spec/tape.md).
//!
//! Builds a schedule from a run config against a toy problem, then runs it
//! macro step by macro step, optionally recording the tape and checkpoints.
//! The same interpreter replays a run from its tape (controller off) for
//! the adjoint and the frozen-tape finite differences.

use crate::algebraic::{
    run_solve, run_solve_with_entries, DaeSpec, InPlace, OutputPool, Recover, Residual,
    ScaleInputs, SolveMethod, SolveResidual, SolveSpec, SolveStart, SolveState,
};
use crate::config::{increment_element, parse_duration, Control, LeafNode, Node, RunConfig};
use crate::forcing::TrialHoldScope;
use crate::leaf::{
    landing_tol, stop_rule, BindKind, CompactStepData, DomainSpec, DtMode, LeafCall, LeafMethod,
    LeafSpec, StepData,
};
use crate::operator::{Call, ColumnVariables, MapOperator, Operator, Structure};
use crate::restart::{RestartFile, RestartFrom, RestartSpec, SinkPosition};
use crate::tape::{Checkpoint, FileCheckpoints, LeafPersist, Retcode, Tape, TapeRecord};
use crate::toy::ToyProblem;
use crate::{Error, Scalar};
use earthsci_integrator_solvers::controller::{Controller, ControllerKind};
use earthsci_integrator_solvers::erk::ExplicitRk;
use earthsci_integrator_solvers::implicit::Implicit;
use earthsci_integrator_solvers::initdt::{initial_dt, InitDtInput};
use earthsci_integrator_solvers::linalg::{CellBlockLayout, ColumnLayout, ColumnVar, LinsolveKind};
use earthsci_integrator_solvers::norm::Tolerances;
use earthsci_integrator_solvers::ros_lanes::StaticLanes;
use earthsci_integrator_solvers::rosenbrock::Rosenbrock;
use earthsci_integrator_solvers::static_block::StaticBlockPattern;
use earthsci_integrator_solvers::tableau::{tableau, Family};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// The default number of a grouped subcycle's groups run as lanes of one
/// batch (D231, D232): 64. Lock-step batches (D232) serve the subcycles
/// they are certified for and made EqWeFiC's MOSAIC column step a few
/// percent faster on one thread and no slower on sixteen, bit for bit the
/// same; pooled batches (D231), slower there, run only when asked for.
pub const DEFAULT_GROUP_LANES: usize = 64;

/// The default fewest groups a lock-step batch must hold for a grouped
/// subcycle to run in lock-step batches (D232). This threshold is
/// independent of the configured lane-program call sizes.
pub const DEFAULT_MIN_LOCKSTEP_LANES: usize = 8;

/// How a grouped subcycle whose groups' children are made of maps, leaves
/// and solves runs its groups ([`RunSpec::set_node_rounds`]). Every way gives
/// the same bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum NodeRounds {
    /// Every group alone.
    Off,
    /// The groups at a node run it together, each run again for every
    /// evaluation it waits for (D252): the form before the direct driver.
    Rerun,
    /// The direct driver: a node's documents are evaluated for all groups at
    /// it, then each group runs the node once on its values. A call holds
    /// the groups still running.
    #[default]
    Direct,
    /// The direct driver with calls as wide as the batch, the groups that
    /// have ended masked.
    DirectMasked,
}

impl NodeRounds {
    fn from(v: u8) -> Self {
        [Self::Off, Self::Rerun, Self::Direct, Self::DirectMasked][usize::from(v)]
    }

    fn lockstep(self) -> Option<lockstep::Lockstep> {
        match self {
            Self::Off => None,
            Self::Rerun => Some(lockstep::Lockstep::Nodes),
            Self::Direct => Some(lockstep::Lockstep::Direct { compact: true }),
            Self::DirectMasked => Some(lockstep::Lockstep::Direct { compact: false }),
        }
    }
}

pub use lockstep::direct_served;

/// The size of a grouped subcycle's lock-step batches (D232) with `lanes`
/// lanes, `groups` groups and `threads` threads: at most the lane count and
/// `ceil(groups / threads)`, so that no thread is left without a batch;
/// `None`, every group alone, when that is below `min` (and below 2 in any
/// case), whose calls would be of one lane each.
pub fn lockstep_batch(lanes: usize, groups: usize, threads: usize, min: usize) -> Option<usize> {
    let cap = lanes.min(groups.div_ceil(threads.max(1)));
    (cap >= min.max(2)).then_some(cap)
}

/// A node of the built schedule.
#[derive(Debug, Clone)]
pub enum SNode {
    Leaf {
        id: String,
        idx: usize,
    },
    Map {
        id: String,
        idx: usize,
    },
    Sequence {
        id: String,
        children: Vec<SNode>,
        increments: Option<SequenceIncrements>,
    },
    Strang {
        id: String,
        children: Vec<SNode>,
    },
    Subcycle {
        id: String,
        child: Box<SNode>,
        n: usize,
    },
    /// A `subcycle` under `limits` (spec/run-config.md §4.8, D132): the
    /// limits are `Schedule::limits[limits]`.
    AdaptiveSubcycle {
        id: String,
        child: Box<SNode>,
        limits: usize,
        /// The number of leading children of its sequence run at each
        /// substep's start before the limits are evaluated (D182); 0 for
        /// none.
        after: usize,
    },
    /// A `subcycle` with `group` or `tolerance` (spec/run-config.md §4.8,
    /// spec/methods.md §18, D196): each group runs its own substeps with
    /// its own copy of the child, restricted to it, under the limits
    /// `Schedule::limits[limits]` taken at the group, or by step doubling
    /// against `tolerance`. Without `group` there is one group, the whole
    /// model state, and `sets` is empty.
    GroupedSubcycle {
        id: String,
        sets: Arc<[String]>,
        groups: Vec<GroupRun>,
        limits: Option<usize>,
        /// As [`SNode::AdaptiveSubcycle`]'s.
        after: usize,
        /// Its `tolerance`, when it has one.
        tolerance: Option<GroupTolerance>,
    },
    /// `every` (spec/run-config.md §4.9): the child fires on the
    /// invocation that contains some `phase + k·period`, over the time since
    /// the end of its previous firing.
    Every {
        id: String,
        child: Box<SNode>,
        period: f64,
        phase: f64,
    },
    /// A `solve` node (spec/run-config.md §4.10).
    Solve {
        id: String,
        idx: usize,
    },
    /// A `split_explicit` node (spec/run-config.md §4.11, D175): the spec
    /// is `Schedule::splits[idx]`.
    SplitExplicit {
        id: String,
        idx: usize,
    },
}

/// One group of a [`SNode::GroupedSubcycle`] (spec/methods.md §18.1).
#[derive(Debug, Clone)]
pub struct GroupRun {
    /// The child at the group: every leaf, solve and map restricted to the
    /// group's elements.
    pub child: SNode,
    /// The group's 1-based indices on the group sets.
    pub cells: Arc<[i32]>,
    /// The error elements (spec/methods.md §18.3): the group's DOFs of the
    /// states the child's leaves write, ascending, but those of the run's
    /// pure outputs the plan names (D213), with their `abstol`.
    pub err: Vec<usize>,
    pub abstol: Vec<f64>,
    /// What a named `tolerance.abstol` gives of `abstol`, evaluated at each
    /// trial's start (spec/run-config.md §4.2).
    pub named_abstol: Option<Arc<crate::abstol::NamedAbstol>>,
    /// The group's DOFs of the pure outputs left out of `err` (D213): not
    /// in the norm, but a non-finite value there rejects the trial.
    pub skipped: Vec<usize>,
    /// The leaves of `child`, whose persistent state a discarded substep
    /// restores.
    pub leaves: Vec<usize>,
    /// The DOFs the child at the group writes, ascending: its leaves',
    /// solves' and maps' (D208). `None` when the child may write elsewhere
    /// or touch anything but the state, its leaves' persistent state and
    /// the tape (a map with parameter targets or without a group
    /// restriction, an `every`, a `split_explicit`, a scoped leaf, a leaf
    /// with an integrand): such a subcycle's groups run one after another.
    pub writes: Option<Vec<usize>>,
    /// The wall time of the group's last invocation on threads, in
    /// nanoseconds (0 before the first): the threads take the costliest
    /// groups first (D216). A schedule's run time only, never a result.
    pub cost: Arc<std::sync::atomic::AtomicU64>,
}

/// A grouped subcycle's `tolerance` (spec/methods.md §18.3, D196).
#[derive(Debug, Clone)]
pub struct GroupTolerance {
    pub reltol: f64,
    /// The observeds `tolerance.hold` names, which every trial holds at
    /// their first values in it (D209).
    pub hold: Arc<[String]>,
    /// The order `k` of the step-doubling controller (D210), as
    /// `Schedule::child_order` gives it.
    pub order: u32,
    /// Its located regimes (`tolerance.locate`, D212), when it has some.
    pub locate: Option<GroupLocate>,
    /// Which held inputs of each held operator `hold` names and which
    /// located regime each is, found once for all its trials.
    pub(crate) masks: Arc<crate::forcing::HoldMasks>,
    /// Whether the child's Rosenbrock leaves reuse Jacobians in grouped trials.
    pub reuse_jacobian: bool,
    trial_jacobian: bool,
    /// The size of an invocation's first pair (`tolerance.first_step`,
    /// spec/methods.md §18.3), in seconds; `None` estimates it.
    pub first_step: Option<f64>,
}

impl GroupTolerance {
    /// The configured reuse mode (spec/methods.md §18.3).
    pub fn jacobian_reuse_mode(&self) -> crate::leaf::JacobianReuse {
        use crate::leaf::JacobianReuse;
        match (self.reuse_jacobian, self.trial_jacobian) {
            (false, _) => JacobianReuse::Off,
            (true, false) => JacobianReuse::Start,
            (true, true) => JacobianReuse::Trial,
        }
    }
}

/// The Rosenbrock methods whose order holds with any Jacobian
/// approximation (W-methods), which `tolerance.reuse_jacobian` allows
/// (D219, spec/methods.md §18.3).
const W_METHODS: [&str; 1] = ["ROS2"];

/// The location share of spec/methods.md §18.6: the least share of a trial
/// that an event trial ends past its located switch (D303).
const LOCATION_SHARE: f64 = 1e-8;

/// The process's counts of located switches (spec/methods.md §18.6,
/// D212): trials that crossed and were located, those of them at a
/// sliding surface (taken held), location iterates, and the runs past a
/// located switch (D303).
static LOCATE_STATS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// [`LOCATE_STATS`]: the runs past a located switch (D303).
pub fn located_margins() -> u64 {
    LOCATE_STATS[3].load(std::sync::atomic::Ordering::Relaxed)
}

/// [`LOCATE_STATS`]: (located trials, sliding ones, location iterates).
pub fn locate_stats() -> (u64, u64, u64) {
    let l = |k: usize| LOCATE_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    (l(0), l(1), l(2))
}

/// A grouped subcycle's located regimes (spec/methods.md §18.6, D212): its
/// switching document (spec/plan.md §6.10), whose first entries are the
/// located observeds and the rest their switching functions.
#[derive(Clone)]
pub struct GroupLocate {
    pub doc: Arc<dyn crate::algebraic::FrozenEval>,
    /// The located observeds, in `tolerance.locate` order.
    pub located: Arc<[String]>,
    /// Per switching function, its located observed's position.
    pub of: Vec<usize>,
}

impl std::fmt::Debug for GroupLocate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroupLocate")
            .field("located", &self.located)
            .field("of", &self.of)
            .finish()
    }
}

/// The values of a switching document at one state (spec/methods.md
/// §18.6), with the elements of each entry that belong to the running
/// group.
struct Regime {
    values: Vec<Vec<f64>>,
    held: Option<Arc<crate::algebraic::HeldElements>>,
}

impl Clone for Regime {
    fn clone(&self) -> Self {
        self.copied("switching values cloned", self.values.len());
        Regime {
            values: self.values.clone(),
            held: self.held.clone(),
        }
    }
}

impl Regime {
    /// Counts a copy of the first `n` entries, when they are held whole.
    fn copied(&self, what: &'static str, n: usize) {
        if !crate::profile::enabled() {
            return;
        }
        let mut count = 0;
        for (k, v) in self.values[..n].iter().enumerate() {
            if self
                .held
                .as_ref()
                .is_none_or(|h| v.len() > 1 && v.len() == h.sizes[k])
            {
                count += v.len();
            }
        }
        if count > 0 {
            crate::profile::domain_copy(what, count);
        }
    }
}

/// [`GroupLocate`] for one running group.
struct ActiveGroupLocate<'a> {
    locate: &'a GroupLocate,
    /// The elements of the regimes that the group's leaves read, whatever
    /// cells they are at, and of their switching functions: the only ones a
    /// [`Regime`] holds, and those a crossing is found at (spec/methods.md
    /// §18.6). `None` for a document that cannot say.
    held: Option<Arc<crate::algebraic::HeldElements>>,
    /// Whether the document is evaluated at `held`'s cells, and not over
    /// the whole domain.
    at_cells: bool,
}

impl<'a> std::ops::Deref for ActiveGroupLocate<'a> {
    type Target = GroupLocate;

    fn deref(&self) -> &Self::Target {
        self.locate
    }
}

impl ActiveGroupLocate<'_> {
    /// `locate` for the group that runs in the calling thread's cell scope
    /// with the leaves `leaves`.
    fn new<'a, T: Scalar>(
        locate: &'a GroupLocate,
        leaves: impl Iterator<Item = &'a LeafSpec<T>>,
    ) -> ActiveGroupLocate<'a> {
        use crate::algebraic::RegimeReads;
        let mut reads = vec![RegimeReads::NotHeld; locate.located.len()];
        for l in leaves {
            for (op, calls) in l.ops.iter().chain(&l.frozen).zip(&l.calls) {
                let known = op.held_reads(calls, &mut |name, es| {
                    let Some(k) = locate.located.iter().position(|n| n == name) else {
                        return;
                    };
                    match (&mut reads[k], es) {
                        (RegimeReads::At(to), Some(es)) => to.extend_from_slice(es),
                        (to @ RegimeReads::NotHeld, Some(es)) => *to = RegimeReads::At(es.to_vec()),
                        (to, _) => *to = RegimeReads::Every,
                    }
                });
                if !known {
                    reads.fill(RegimeReads::Every);
                }
            }
        }
        for es in &mut reads {
            if let RegimeReads::At(es) = es {
                es.sort_unstable();
                es.dedup();
            }
        }
        let (held, at_cells) = locate.doc.regime_elements(&reads, &locate.of).unzip();
        ActiveGroupLocate {
            locate,
            held,
            at_cells: at_cells.unwrap_or(false),
        }
    }

    /// The document at the model state `u`.
    fn eval<T: Scalar>(&self, u: &[T], p: &[f64], t: f64) -> Result<Regime, Error> {
        let read = |j: usize| u[j].to_f64();
        if crate::profile::enabled() && crate::planned::in_cell_scope() {
            crate::profile::group_sample(crate::profile::Sample::SwitchingValues, !self.at_cells);
        }
        let scope = match (&self.held, crate::planned::cell_scope_sets()) {
            (Some(h), Some(sets)) if self.at_cells => {
                crate::planned::CellScope::enter(sets, h.cells.clone())
            }
            _ => crate::planned::whole_domain(),
        };
        let values = match &self.held {
            Some(h) => self.doc.values_held(h, &read, None, p, t).map(|v| v.0),
            None => self.doc.values_by(&read, u.len(), p, t),
        }
        .map_err(|m| Error::Run(format!("switching document: {m}")))?;
        drop(scope);
        if values.len() != self.located.len() + self.of.len() {
            return Err(Error::Run(format!(
                "switching document: {} entries for {} regimes and {} switching functions",
                values.len(),
                self.located.len(),
                self.of.len()
            )));
        }
        let regime = Regime {
            values,
            held: self.held.clone(),
        };
        regime.copied("switching values gathered", regime.values.len());
        Ok(regime)
    }

    /// The elements of each entry a crossing is found at: `None` for all of
    /// those held.
    fn masks(&self) -> Vec<Option<Vec<bool>>> {
        vec![None; self.located.len() + self.of.len()]
    }

    /// The located observeds whose values differ between `a` and `b` at the
    /// group's elements, bit for bit.
    fn changed(&self, masks: &[Option<Vec<bool>>], a: &Regime, b: &Regime) -> Vec<bool> {
        (0..self.located.len())
            .map(|k| {
                a.values[k]
                    .iter()
                    .zip(&b.values[k])
                    .enumerate()
                    .any(|(e, (x, y))| {
                        masks[k].as_ref().is_none_or(|m| m[e]) && x.to_bits() != y.to_bits()
                    })
            })
            .collect()
    }

    /// Whether the location between `a` and any of `at` has more than one
    /// threshold to tell apart: more than one element of the located
    /// observeds differs, bit for bit, or, where one does, more than one of
    /// its switching functions has changed sign there (a regime with several
    /// values, which can pass over one of them).
    fn several(&self, masks: &[Option<Vec<bool>>], a: &Regime, at: &[&Regime]) -> bool {
        let on = |k: usize, e: usize| masks[k].as_ref().is_none_or(|m| m[e]);
        let mut one = None;
        for (k, x) in a.values[..self.located.len()].iter().enumerate() {
            for (e, x) in x.iter().enumerate() {
                if on(k, e) && at.iter().any(|b| b.values[k][e].to_bits() != x.to_bits()) {
                    if one.is_some() {
                        return true;
                    }
                    one = Some((k, e));
                }
            }
        }
        let Some((k, e)) = one else { return false };
        let side = |x: f64| i8::from(x > 0.0) - i8::from(x < 0.0);
        let crossed = |j: usize| {
            let j = self.located.len() + j;
            let g = &a.values[j];
            let at_element =
                |e: usize| on(j, e) && at.iter().any(|b| side(b.values[j][e]) != side(g[e]));
            if g.len() == a.values[k].len() {
                at_element(e)
            } else {
                (0..g.len()).any(at_element)
            }
        };
        let functions = self.of.iter().enumerate().filter(|(_, &of)| of == k);
        functions.filter(|(j, _)| crossed(*j)).nth(1).is_some()
    }

    /// `masks` without the group elements of the located observeds that
    /// differ between `a` and `b` and that the event before changed, from
    /// `pre` to `post` (spec/methods.md §18.6, repeated switches): the
    /// trial right after an event crosses those again, back or once more,
    /// and they are taken held. A switching function's elements go with
    /// its observed's when they have its length.
    fn without_repeats(
        &self,
        masks: &[Option<Vec<bool>>],
        (pre, post): (&Regime, &Regime),
        a: &Regime,
        b: &Regime,
    ) -> Vec<Option<Vec<bool>>> {
        let l = self.located.len();
        let mut out = masks.to_vec();
        let mut drop = |m: usize, e: usize, len: usize| {
            out[m].get_or_insert_with(|| vec![true; len])[e] = false;
        };
        #[allow(clippy::needless_range_loop)]
        for k in 0..l {
            let len = a.values[k].len();
            for e in 0..len {
                let bits = |r: &Regime| r.values[k][e].to_bits();
                if masks[k].as_ref().is_some_and(|m| !m[e])
                    || bits(a) == bits(b)
                    || bits(pre) == bits(post)
                {
                    continue;
                }
                drop(k, e, len);
                for (j, &o) in self.of.iter().enumerate() {
                    if o != k {
                        continue;
                    }
                    match &self.held {
                        None if a.values[l + j].len() == len => drop(l + j, e, len),
                        Some(h) if h.sizes[l + j] == h.sizes[k] => {
                            if let Some(at) = h.position(l + j, h.elements[k][e]) {
                                drop(l + j, at, h.elements[l + j].len());
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        out
    }

    /// Whether a switching function the group compares is exactly zero in
    /// `a`: a regime's condition sits on its threshold there.
    fn on_threshold(&self, masks: &[Option<Vec<bool>>], a: &Regime) -> bool {
        let l = self.located.len();
        a.values[l..].iter().zip(&masks[l..]).any(|(v, mask)| {
            v.iter()
                .enumerate()
                .any(|(e, &g)| g == 0.0 && mask.as_ref().is_none_or(|m| m[e]))
        })
    }

    /// The monitors of a crossing from `a` to `b` (spec/methods.md §18.6):
    /// `(entry, element, sign)` of each switching function element of a
    /// changed regime at the group with `g_a ≠ 0` and `σ g_b < 0`.
    fn monitors(
        &self,
        masks: &[Option<Vec<bool>>],
        changed: &[bool],
        a: &Regime,
        b: &Regime,
    ) -> Vec<(usize, usize, f64)> {
        let l = self.located.len();
        let mut out = Vec::new();
        for (j, &k) in self.of.iter().enumerate() {
            if !changed[k] {
                continue;
            }
            let m = l + j;
            for (e, (&ga, &gb)) in a.values[m].iter().zip(&b.values[m]).enumerate() {
                if masks[m].as_ref().is_some_and(|mk| !mk[e]) {
                    continue;
                }
                if ga != 0.0 && !ga.is_nan() {
                    let s = ga.signum();
                    if s * gb < 0.0 {
                        out.push((m, e, s));
                    }
                }
            }
        }
        out
    }
}

/// The original time-resolution tolerance for a trial from `a` to `b`.
#[deprecated(note = "use relative_location_tol(a, b, reltol) for isolated switches")]
pub fn location_tol(a: f64, b: f64) -> f64 {
    fine_location_tol(a, b)
}

pub(crate) fn fine_location_tol(a: f64, b: f64) -> f64 {
    let e = earthsci_integrator_solvers::scalar::eps_f64(a.abs().max(b.abs()));
    (100.0 * e).min(LOCATION_SHARE * (b - a)).max(4.0 * e)
}

/// The location tolerance of a trial from `a` to `b` under the subcycle's
/// relative tolerance `reltol` (spec/methods.md §18.6, D312): the share
/// `reltol` of the trial, but no finer than `4 eps(T)`, `T = max(|a|, |b|)`,
/// the resolution of the times there.
pub fn relative_location_tol(a: f64, b: f64, reltol: f64) -> f64 {
    let e = earthsci_integrator_solvers::scalar::eps_f64(a.abs().max(b.abs()));
    (reltol * (b - a)).max(4.0 * e)
}

/// The size of the run that finds the regimes just after the start of an
/// invocation at `a` whose first trial has the size `h` (spec/methods.md
/// §18.6, D315): [`LOCATION_SHARE`] of the trial, but no less than the
/// resolution of the times there.
pub fn start_run_size(a: f64, h: f64) -> f64 {
    let e = earthsci_integrator_solvers::scalar::eps_f64(a.abs().max((a + h).abs()));
    (LOCATION_SHARE * h).max(4.0 * e)
}

/// `φ` of spec/methods.md §18.6: the smallest monitor at a state, `+∞`
/// without monitors, NaN where one is NaN.
fn located_phi(mon: &[(usize, usize, f64)], r: &Regime) -> f64 {
    let mut out = f64::INFINITY;
    for &(m, e, s) in mon {
        let v = s * r.values[m][e];
        if v.is_nan() {
            return f64::NAN;
        }
        out = out.min(v);
    }
    out
}

/// `φ` of a run of two halves (spec/methods.md §18.6, D215): the smaller
/// of `φ` at its midpoint `rm` and at its end `r`, NaN where either is.
fn run_phi(mon: &[(usize, usize, f64)], rm: &Regime, r: &Regime) -> f64 {
    let (pm, pe) = (located_phi(mon, rm), located_phi(mon, r));
    if pm.is_nan() || pe.is_nan() {
        f64::NAN
    } else {
        pm.min(pe)
    }
}

/// Elementwise `a || b`.
fn either(mut a: Vec<bool>, b: &[bool]) -> Vec<bool> {
    for (x, &y) in a.iter_mut().zip(b) {
        *x |= y;
    }
    a
}

/// The state elements a sequence snapshots and the parameter slots that read them.
#[derive(Debug, Clone)]
pub struct SequenceIncrements {
    capture: Vec<Vec<usize>>,
    read: Vec<Vec<(usize, usize, usize)>>,
}

/// Trial reuse keeps a scope but never compares evaluation points.
fn group_varies(
    mode: crate::leaf::JacobianReuse,
    point_key: impl FnOnce() -> crate::leaf::GroupVaries,
) -> Option<Rc<crate::leaf::GroupVaries>> {
    use crate::leaf::JacobianReuse;
    match mode {
        JacobianReuse::Off => None,
        JacobianReuse::Start => Some(Rc::new(point_key())),
        JacobianReuse::Trial => Some(Rc::default()),
    }
}

/// The parameters the sequences in `node` set to an increment, ascending.
fn increment_params(node: &SNode) -> Vec<usize> {
    fn walk(node: &SNode, out: &mut Vec<usize>) {
        match node {
            SNode::Leaf { .. }
            | SNode::Map { .. }
            | SNode::Solve { .. }
            | SNode::SplitExplicit { .. } => {}
            SNode::Sequence {
                children,
                increments,
                ..
            } => {
                let read = increments.iter().flat_map(|i| i.read.iter().flatten());
                out.extend(read.map(|&(param, ..)| param));
                children.iter().for_each(|c| walk(c, out));
            }
            SNode::Strang { children, .. } => children.iter().for_each(|c| walk(c, out)),
            SNode::Subcycle { child, .. }
            | SNode::AdaptiveSubcycle { child, .. }
            | SNode::Every { child, .. } => walk(child, out),
            SNode::GroupedSubcycle { groups, .. } => {
                groups.iter().for_each(|g| walk(&g.child, out));
            }
        }
    }
    let mut out = Vec::new();
    walk(node, &mut out);
    out.sort_unstable();
    out.dedup();
    out
}

impl SequenceIncrements {
    fn build<T: Scalar>(
        nodes: &[Node],
        children: &[SNode],
        schedule: &Schedule<T>,
        problem: &ToyProblem<T>,
    ) -> Result<Option<Self>, Error> {
        if nodes.iter().all(|n| n.uses_increment().is_none()) {
            return Ok(None);
        }
        let mut capture = vec![Vec::new(); children.len()];
        let mut capture_index = vec![HashMap::new(); children.len()];
        let pindex: HashMap<_, _> = problem
            .param_names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), i))
            .collect();
        let mut read = vec![Vec::new(); children.len()];
        for (i, node) in nodes.iter().enumerate() {
            let Some(bindings) = node.uses_increment() else {
                continue;
            };
            let invalid = |detail: String| {
                Error::Config(format!(
                    "node {}: uses_increment {detail}",
                    children[i].id()
                ))
            };
            if bindings.is_empty() {
                return Err(invalid("needs at least one binding".into()));
            }
            let bound = match &children[i] {
                SNode::Leaf { idx, .. } => &schedule.leaves[*idx].binds[..],
                SNode::Map { idx, .. } => &schedule.maps[*idx].binds[..],
                _ => &[],
            };
            let recover: &[Recover] = match &children[i] {
                SNode::Solve { idx, .. } => &schedule.solves[*idx].method.recover,
                SNode::Leaf { idx, .. } => schedule.leaves[*idx]
                    .dae
                    .as_ref()
                    .map_or(&[], |d| d.init.recover.as_slice()),
                _ => &[],
            };
            let mut used = BTreeSet::new();
            for binding in bindings {
                let source = children[..i]
                    .iter()
                    .position(|c| c.id() == binding.from)
                    .ok_or_else(|| {
                        invalid(format!(
                            "source {} must be an earlier child of the sequence",
                            binding.from
                        ))
                    })?;
                if binding.states.is_empty() {
                    return Err(invalid("needs at least one state".into()));
                }
                for (parameter, state) in &binding.states {
                    if recover.iter().any(|action| {
                        matches!(action, Recover::ScaleParam { param, .. } if param == parameter)
                    }) {
                        return Err(invalid(format!(
                            "cannot bind {parameter}, which recover scales"
                        )));
                    }
                    let dofs: Vec<_> = problem
                        .variables
                        .iter()
                        .enumerate()
                        .filter_map(|(j, name)| (name == state).then_some(j))
                        .collect();
                    let slot = |name: &str| pindex.get(name).copied();
                    let mut params = slot(parameter).into_iter().collect::<Vec<_>>();
                    if params.is_empty() {
                        params = (0..dofs.len())
                            .map(|j| slot(&increment_element(parameter, j)))
                            .collect::<Option<_>>()
                            .unwrap_or_default();
                        if slot(&increment_element(parameter, dofs.len())).is_some() {
                            params.clear();
                        }
                    }
                    if dofs.is_empty()
                        || params.len() != dofs.len()
                        || !used.insert(parameter)
                        || params.iter().any(|j| bound.iter().any(|(k, _)| j == k))
                    {
                        return Err(invalid(format!(
                            "{parameter} must be an unbound parameter with the shape of {state}"
                        )));
                    }
                    for (dof, param) in dofs.into_iter().zip(params) {
                        let slots = &mut capture[source];
                        let slot = *capture_index[source].entry(dof).or_insert_with(|| {
                            slots.push(dof);
                            slots.len() - 1
                        });
                        read[i].push((param, source, slot));
                    }
                }
            }
        }
        Ok(Some(Self { capture, read }))
    }
}

/// Every `every` node's `(period, phase)`, in tree order.
fn every_nodes(n: &SNode) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    match n {
        SNode::Every {
            child,
            period,
            phase,
            ..
        } => {
            out.push((*period, *phase));
            out.extend(every_nodes(child));
        }
        SNode::Sequence { children, .. } | SNode::Strang { children, .. } => {
            for c in children {
                out.extend(every_nodes(c));
            }
        }
        SNode::Subcycle { child, .. } | SNode::AdaptiveSubcycle { child, .. } => {
            out.extend(every_nodes(child))
        }
        // A grouped subcycle's child holds no `every` (rule 23).
        SNode::GroupedSubcycle { .. } => {}
        _ => {}
    }
    out
}

/// The first firing time `phase + k·period` (`k ≥ 0`, each the binary64
/// product then sum) at or after `t`.
pub fn next_firing(period: f64, phase: f64, t: f64) -> f64 {
    let mut k = (((t - phase) / period).floor() as i64 - 1).max(0);
    while phase + k as f64 * period < t {
        k += 1;
    }
    phase + k as f64 * period
}

/// A built map node. Toy map operators take their `Δ` from the node's
/// interval (spec/toy-problems.md §1.6: "Δ bound to the node's step").
pub struct MapSpec<T: Scalar> {
    pub id: String,
    pub op: Arc<dyn MapOperator<T>>,
    pub bind: BindKind,
    /// The node's `bind_dt` (a plan's map, D132): parameter index and kind,
    /// set in the parameters the map reads.
    pub binds: Vec<(usize, BindKind)>,
    /// At a subcycle's group (D196): the group's DOFs, the only ones the
    /// map assigns; `None` assigns every target.
    pub only: Option<Vec<usize>>,
    /// The operator's writes ([`MapOperator::writes`]), restricted to the
    /// group's targets for a planned map in a subcycle group.
    pub writes: Vec<usize>,
    /// The map's output buffer, kept across applications. A grouped planned
    /// map keeps one entry per restricted target, in `writes` order.
    pub out: std::sync::Mutex<Vec<T>>,
}

/// One entry of a `limits` list (spec/run-config.md §5, D132): an observed's
/// limit document, or a fixed maximum in seconds.
#[derive(Clone)]
pub enum LimitEntry {
    Observed(String, Arc<dyn crate::algebraic::FrozenEval>),
    Max(f64),
}

/// A `limits` list and `step.resolution`.
#[derive(Clone)]
pub struct LimitSpec {
    pub entries: Vec<LimitEntry>,
    pub resolution: Option<f64>,
    /// For `step.limits`, the number of leading children of the root
    /// sequence run before the limits are evaluated (`step.after`, D138);
    /// 0 for none.
    pub after: usize,
    /// A subcycle's own `resolution` (D142): set when it gives one, so
    /// `step.resolution` does not replace it.
    pub own_resolution: bool,
}

impl LimitSpec {
    /// The limits of a resolved `limits` list, the observed ones from the
    /// problem's limit documents.
    pub fn parse<T: Scalar>(
        v: &serde_json::Value,
        pb: &ToyProblem<T>,
        what: &str,
    ) -> Result<Self, Error> {
        let mut entries = Vec::new();
        for l in v.as_array().into_iter().flatten() {
            // An expression limit (D182) has the limit document of its name.
            let named = l
                .as_str()
                .or_else(|| l.get("name").and_then(|n| n.as_str()));
            match (named, l.get("max")) {
                (Some(name), _) => {
                    let f = pb.limits.get(name).ok_or_else(|| {
                        Error::Config(format!(
                            "{what}: step limit {name} has no limit document; observed limits come from a plan (spec/plan.md §6.8)"
                        ))
                    })?;
                    entries.push(LimitEntry::Observed(name.to_string(), f.clone()));
                }
                (None, Some(m)) => entries.push(LimitEntry::Max(parse_duration(m)?)),
                _ => return Err(Error::Config(format!("{what}: limits entry {l}"))),
            }
        }
        if entries.is_empty() {
            return Err(Error::Config(format!("{what}: an empty limits list")));
        }
        Ok(LimitSpec {
            entries,
            resolution: None,
            after: 0,
            own_resolution: false,
        })
    }

    /// The smallest limit at `(u, p, t)` for group `g` (entries in written
    /// order, `<`), floored at the resolution, and its reason (the
    /// observed's name, or `max`). A NaN limit is `DtNaN`, a non-positive
    /// one `DtLessThanMin`.
    pub fn limit_at<T: Scalar>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        g: usize,
    ) -> Result<(f64, String), Error> {
        // With a cell program, the limit reads only the values it needs at
        // the active group's cells.
        let read = |j: usize| u[j].to_f64();
        let (mut best, mut src) = (f64::INFINITY, String::new());
        for e in &self.entries {
            let (v, s) = match e {
                LimitEntry::Observed(name, f) => {
                    let (count, v) = f
                        .limit_value(&read, u.len(), p, t, g)
                        .map_err(|m| Error::Run(format!("step limit {name}: {m}")))?;
                    let v = v.ok_or_else(|| {
                        Error::Run(format!(
                            "step limit {name}: its document gives {count} values, none for group {}",
                            g + 1
                        ))
                    })?;
                    (v, name.clone())
                }
                LimitEntry::Max(d) => (*d, "max".to_string()),
            };
            if v.is_nan() {
                return Err(Error::Run(format!(
                    "DtNaN: step limit {s} is NaN at t = {t}"
                )));
            }
            if v <= 0.0 {
                return Err(Error::Run(format!(
                    "DtLessThanMin: step limit {s} is {v} at t = {t}"
                )));
            }
            if v < best {
                best = v;
                src = s;
            }
        }
        if let Some(r) = self.resolution {
            best = r.max(r * (best / r).floor());
        }
        Ok((best, src))
    }

    /// spec/run-config.md §5, "The step under limits, exactly": the
    /// smallest limit at `(u, p, t)` (entries in written order, `<`),
    /// floored at the resolution, against `tau − t`; its reason (the
    /// observed's name, or `max`), or `tail` when `tau` is closer; then the
    /// stop rule of spec/methods.md §10. Returns `(h, reason, isstop)`. A
    /// NaN limit is `DtNaN`; a non-positive one, or a step that is not a
    /// stop and does not advance `t` (`t + h == t`), is `DtLessThanMin`.
    pub fn step<T: Scalar>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        tau: f64,
        tail: &str,
    ) -> Result<(f64, String, bool), Error> {
        self.step_at(u, p, t, tau, tail, 0)
    }

    /// [`LimitSpec::step`] with each limit's value at group `g` of a
    /// subcycle with `group` (spec/run-config.md §3.4, D196): a limit
    /// document with one value has it at every group, one with a value per
    /// group its `g`-th.
    pub fn step_at<T: Scalar>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        tau: f64,
        tail: &str,
        g: usize,
    ) -> Result<(f64, String, bool), Error> {
        let (best, src) = self.limit_at(u, p, t, g)?;
        let (h, reason) = if best <= tau - t {
            (best, src)
        } else {
            (tau - t, tail.to_string())
        };
        let (h, isstop) = crate::leaf::stop_rule(t, h, tau);
        // A step too small to move the clock at `t` would never advance it.
        if !isstop && t + h == t {
            return Err(Error::Run(format!(
                "DtLessThanMin: step limit {reason} gives h = {h}, which does not advance t = {t}"
            )));
        }
        Ok((h, reason, isstop))
    }
}

/// The groups of the sets `sets` (spec/methods.md §18.1, D196), in
/// column-major order of the sets (the first fastest): each group's
/// 1-based indices on the sets, and its DOFs, the elements of the
/// variables `dims` names whose indices at `dims`' positions are the
/// group's.
#[allow(clippy::type_complexity)]
fn group_members<T: Scalar>(
    pb: &ToyProblem<T>,
    sets: &[String],
    dims: &BTreeMap<String, Vec<usize>>,
) -> Result<(Vec<Vec<i32>>, Vec<BTreeSet<usize>>), String> {
    let mut sizes: Option<Vec<usize>> = None;
    let mut vars = Vec::new();
    for (v, pos) in dims {
        let (start, ext) = pb
            .extents
            .get(v)
            .ok_or_else(|| format!("{v} is not a state of the plan's layout"))?;
        if pos.len() != sets.len() || pos.iter().any(|&q| q == 0 || q > ext.len()) {
            return Err(format!("group_dims of {v} {pos:?} do not fit its shape"));
        }
        let s: Vec<usize> = pos.iter().map(|&q| ext[q - 1]).collect();
        match &sizes {
            None => sizes = Some(s),
            Some(z) if *z == s => {}
            Some(z) => {
                return Err(format!(
                    "{v} has the extents {s:?} along the group sets, another variable {z:?}"
                ))
            }
        }
        vars.push((*start, ext.clone(), pos.clone()));
    }
    let sizes = sizes.ok_or("its child writes no variable")?;
    let ngroups: usize = sizes.iter().product();
    let mut cells = Vec::with_capacity(ngroups);
    let mut members = vec![BTreeSet::new(); ngroups];
    for g in 0..ngroups {
        let mut rem = g;
        cells.push(
            sizes
                .iter()
                .map(|&n| {
                    let i = rem % n;
                    rem /= n;
                    (i + 1) as i32
                })
                .collect(),
        );
    }
    for (start, ext, pos) in &vars {
        let len: usize = ext.iter().product();
        for f in 0..len {
            let (mut rem, mut idx) = (f, vec![0; ext.len()]);
            for (d, &n) in ext.iter().enumerate() {
                idx[d] = rem % n;
                rem /= n;
            }
            let (mut g, mut stride) = (0, 1);
            for (&q, &n) in pos.iter().zip(&sizes) {
                g += idx[q - 1] * stride;
                stride *= n;
            }
            members[g].insert(start + f);
        }
    }
    Ok((cells, members))
}

/// `step.after` (spec/run-config.md §5, D138) and a subcycle's `after`
/// (§4.8, D182): the position (1-based) of child `id` of `seq`, the root or
/// the subcycle's child, which must be a `sequence`, every child up to it a
/// `solve` node or a `map` node that binds no step size (D196: a state edit
/// at the step's start, which reads no Δ, as the step is not yet known).
/// `what` names the key in messages.
fn after_count<T: Scalar>(
    seq: &SNode,
    id: &str,
    what: &str,
    maps: &[MapSpec<T>],
) -> Result<usize, Error> {
    let SNode::Sequence { children, .. } = seq else {
        return Err(Error::Config(format!("{what}: {id} needs a sequence")));
    };
    let j = children
        .iter()
        .position(|c| c.id() == id)
        .ok_or_else(|| Error::Config(format!("{what}: {id} is not a child of the sequence")))?;
    for c in &children[..=j] {
        let leading = match c {
            SNode::Solve { .. } => true,
            SNode::Map { idx, .. } => maps[*idx].binds.is_empty(),
            _ => false,
        };
        if !leading {
            return Err(Error::Config(format!(
                "{what}: child {} of the sequence, at or before {id}, is not a solve node or a map node without bind_dt",
                c.id()
            )));
        }
    }
    Ok(j + 1)
}

/// The leading nodes' records (`after`, D138, D182, D196), solves' and
/// maps', get the length of the step they belong to, once it is known.
fn stamp_lead(records: &mut [TapeRecord], dt: f64) {
    for r in records {
        if let TapeRecord::Solve { dt: d, .. } | TapeRecord::Map { dt: d, .. } = r {
            *d = dt;
        }
    }
}

/// A built schedule: the node tree plus its leaves and maps.
pub struct Schedule<T: Scalar> {
    pub root: SNode,
    pub leaves: Vec<LeafSpec<T>>,
    pub maps: Vec<MapSpec<T>>,
    pub solves: Vec<SolveSpec<T>>,
    /// The adaptive subcycles' limits (D132).
    pub limits: Vec<LimitSpec>,
    /// The `split_explicit` nodes (D175).
    pub splits: Vec<crate::split::SplitSpec<T>>,
    /// First-stage-only held inputs in `splits` order (D197).
    split_hold_first: Vec<Vec<String>>,
    /// The threads a grouped subcycle's groups run on (D208): a run-time
    /// option, which changes no result. Default 1.
    group_threads: std::sync::atomic::AtomicUsize,
    /// How many groups of a grouped subcycle run as lanes of one batch,
    /// their evaluations at their cells served together (D231): a run-time
    /// option, which changes no result. 1 runs every group alone.
    group_lanes: std::sync::atomic::AtomicUsize,
    /// Whether the groups of a grouped subcycle that lock-step batches do
    /// not serve run as lanes of pooled batches (D231): a run-time option,
    /// which changes no result. Default false.
    group_pooled: std::sync::atomic::AtomicBool,
    /// Whether the groups of a grouped subcycle that lock-step batches of
    /// leaves do not serve run in lock-step batches of nodes (D252): a
    /// run-time option, which changes no result. Default false.
    group_nodes: std::sync::atomic::AtomicU8,
    /// The fewest groups a lock-step batch must hold for a grouped
    /// subcycle to run in lock-step batches (D232): a run-time option,
    /// which changes no result.
    group_min_lockstep: std::sync::atomic::AtomicUsize,
    /// The residual outputs of the solves in groups, which work on the
    /// model state in place.
    solve_outputs: OutputPool<T>,
    /// While building a grouped subcycle's child at a group (D196): the
    /// group's DOFs, to which its leaves, solves and maps are restricted.
    restrict: Option<Arc<BTreeSet<usize>>>,
    /// The parameter names shared by all solves and DAE leaves.
    pnames: Arc<[String]>,
    restrictions: BTreeMap<String, crate::algebraic::RestrictionIndex>,
    // Build-time interning of projected patterns across subcycle groups.
    static_patterns: StaticBlockPatterns,
    // Shared scale sources while building the groups.
    scale_inputs: ScaleInputs,
    /// The plan's handed-on observeds' spans (spec/plan.md §6.14, D262).
    pub(crate) handed: crate::handed::HandedSchedule,
}

/// What the adjoint will need, so the build can refuse missing calls.
#[derive(Debug, Clone, Copy, Default)]
pub struct Needs {
    pub adjoint: bool,
    pub wrt_p: bool,
}

impl<T: Scalar> Schedule<T> {
    /// The `hold_first` entries of split node `idx` (D197).
    pub fn split_hold_first(&self, idx: usize) -> &[String] {
        self.split_hold_first
            .get(idx)
            .map_or(&[][..], Vec::as_slice)
    }

    /// Builds the schedule of `node` against problem `pb`.
    pub fn build(node: &Node, pb: &ToyProblem<T>, needs: Needs) -> Result<Self, Error> {
        Self::build_with_hold_first(node, pb, needs, BTreeMap::new())
    }

    /// Parses and builds a JSON schedule against `pb`, including `hold_first`.
    pub fn from_value(
        value: &serde_json::Value,
        pb: &ToyProblem<T>,
        needs: Needs,
    ) -> Result<Self, Error> {
        if value.as_str() == Some("auto") {
            return Err(Error::Unimplemented(
                "schedule \"auto\" needs the planner (M2)".into(),
            ));
        }
        let parsed = Node::parse_schedule(value)?;
        Self::build_with_hold_first(&parsed.root, pb, needs, parsed.hold_first)
    }

    fn build_with_hold_first(
        node: &Node,
        pb: &ToyProblem<T>,
        needs: Needs,
        hold_first: BTreeMap<String, Vec<String>>,
    ) -> Result<Self, Error> {
        let mut s = Schedule {
            root: SNode::Map {
                id: String::new(),
                idx: 0,
            },
            leaves: Vec::new(),
            maps: Vec::new(),
            solves: Vec::new(),
            limits: Vec::new(),
            splits: Vec::new(),
            split_hold_first: Vec::new(),
            group_threads: std::sync::atomic::AtomicUsize::new(1),
            solve_outputs: OutputPool::default(),
            group_lanes: std::sync::atomic::AtomicUsize::new(DEFAULT_GROUP_LANES),
            group_pooled: std::sync::atomic::AtomicBool::new(false),
            group_nodes: std::sync::atomic::AtomicU8::new(NodeRounds::default() as u8),
            group_min_lockstep: std::sync::atomic::AtomicUsize::new(DEFAULT_MIN_LOCKSTEP_LANES),
            restrict: None,
            restrictions: BTreeMap::new(),
            pnames: Arc::from(pb.param_names.as_slice()),
            static_patterns: BTreeMap::new(),
            scale_inputs: ScaleInputs::default(),
            handed: Default::default(),
        };
        if needs.adjoint {
            let mut inputs = BTreeSet::new();
            node.increment_parameters(&mut inputs);
            if !inputs.is_empty() {
                return Err(Error::Unimplemented(
                    "the adjoint through uses_increment is not implemented".into(),
                ));
            }
        }
        let root = s.build_node(node, "root", pb, needs, false, &hold_first)?;
        s.root = root;
        s.static_patterns.clear();
        s.restrictions.clear();
        s.scale_inputs = ScaleInputs::default();
        let mut ids = std::collections::HashSet::new();
        check_ids(&s.root, &mut ids)?;
        // §6.14 (D262): the spans, by the ids of their sequences' children.
        if !pb.handed.is_empty() {
            let root = &s.root;
            s.handed = crate::handed::HandedSchedule::build(&pb.handed, |id| {
                fn find<'a>(n: &'a SNode, id: &str) -> Option<&'a [SNode]> {
                    match n {
                        SNode::Sequence {
                            id: i, children, ..
                        } if i == id => Some(children),
                        SNode::Sequence { children, .. } | SNode::Strang { children, .. } => {
                            children.iter().find_map(|c| find(c, id))
                        }
                        SNode::Subcycle { child, .. }
                        | SNode::AdaptiveSubcycle { child, .. }
                        | SNode::Every { child, .. } => find(child, id),
                        SNode::GroupedSubcycle { groups, .. } => {
                            groups.iter().find_map(|g| find(&g.child, id))
                        }
                        _ => None,
                    }
                }
                find(root, id).map(|c| c.iter().map(|n| n.id().to_string()).collect())
            })
            .map_err(Error::Config)?;
        }
        Ok(s)
    }

    fn build_node(
        &mut self,
        node: &Node,
        path: &str,
        pb: &ToyProblem<T>,
        needs: Needs,
        in_sequence: bool,
        hold_first: &BTreeMap<String, Vec<String>>,
    ) -> Result<SNode, Error> {
        if node.uses_increment().is_some() {
            if self.restrict.is_some() {
                return Err(Error::Config(format!(
                    "{path}: uses_increment inside a grouped subcycle (subcycle_group_invalid)"
                )));
            }
            if !in_sequence {
                return Err(Error::Config(format!(
                    "{path}: uses_increment needs an earlier sibling in a sequence"
                )));
            }
        }
        let id_or = |id: &Option<String>| id.clone().unwrap_or_else(|| path.to_string());
        Ok(match node {
            Node::Leaf(l) => {
                let id = id_or(&l.id);
                let spec = build_leaf_at(
                    l,
                    &id,
                    pb,
                    needs,
                    path == "root",
                    self.restrict.as_deref(),
                    &mut self.static_patterns,
                    &self.pnames,
                )?;
                self.leaves.push(spec);
                SNode::Leaf {
                    id,
                    idx: self.leaves.len() - 1,
                }
            }
            Node::SplitExplicit(se) => {
                let id = id_or(&se.id);
                let names = hold_first.get(path).cloned().unwrap_or_default();
                let spec = build_split(se, &id, pb, needs, &names, &self.pnames)?;
                self.splits.push(spec);
                self.split_hold_first.push(names);
                SNode::SplitExplicit {
                    id,
                    idx: self.splits.len() - 1,
                }
            }
            Node::Solve { id, spec, .. } => {
                let id = id_or(id);
                let name = spec["solve"].as_str().unwrap_or_default();
                let op = pb.operator(name).ok_or_else(|| {
                    Error::Config(format!("solve node {id}: no operator named {name:?}"))
                })?;
                let info = pb.algebraic.get(name).ok_or_else(|| {
                    Error::Config(format!(
                        "solve node {id}: {name:?} is not an algebraic operator"
                    ))
                })?;
                let warm = spec
                    .get("warm_start")
                    .and_then(|v| v.as_str())
                    .unwrap_or("previous");
                if warm != "previous" && warm != "initial" {
                    return Err(Error::Config(format!(
                        "solve node {id}: warm_start {warm:?}"
                    )));
                }
                // At a group (D196): the group's elements of its unknowns.
                let info = match &self.restrict {
                    Some(r) => self
                        .restrictions
                        .entry(name.to_owned())
                        .or_insert_with(|| crate::algebraic::RestrictionIndex::new(info))
                        .restrict(info, r)
                        .map_err(|e| Error::Config(format!("solve node {id}: {e}")))?,
                    None => info.clone(),
                };
                let initial = info.dofs.iter().map(|&d| pb.u0[d]).collect();
                let method = SolveMethod::from_json(&spec["method"], &id)?;
                if needs.adjoint && !op.provides(crate::operator::Call::VjpU) {
                    return Err(Error::Config(format!(
                        "solve node {id}: operator {name} does not provide vjp_u"
                    )));
                }
                let mut info = info;
                // A relax node evaluates its documents at the cells of the
                // blocks still taking passes (spec/methods.md §15.9, D190):
                // the cells of its `group` sets, else of its operator's
                // block structure.
                if let (Some(r), Some(crate::algebraic::Frozen(f))) =
                    (method.relax.as_ref(), info.frozen.as_ref())
                {
                    let sets = if r.group.is_empty() {
                        match op.cell_axes() {
                            Some(Some(axes)) => axes,
                            _ => Vec::new(),
                        }
                    } else {
                        r.group.clone()
                    };
                    if !sets.is_empty() {
                        info.relax_cells = f
                            .relax_cells(op.as_any(), &info.dofs, &info.names, &info.elems(), &sets)
                            .map_err(|e| Error::Config(format!("solve node {id}: {e}")))?
                            .map(crate::algebraic::RelaxCellsRef);
                    }
                }
                // D256: a node that converges per block evaluates its
                // documents at the cells of the blocks still iterating,
                // when the operator has an evaluation at those cells.
                if method.per_block && info.blocks.as_ref().is_some_and(|b| b.len() > 1) {
                    if let Some(bc) = info.block_cells.as_mut() {
                        bc.evaluable = op.evaluates_at_cells(&bc.sets);
                    }
                }
                // D221: the DOFs of each `last_pass` target, at a group only
                // the group's.
                let mut last_pass = Vec::new();
                for t in method.relax.iter().flat_map(|r| r.last_pass.keys()) {
                    let (first, ext) = pb.extents.get(t).ok_or_else(|| {
                        Error::Config(format!(
                            "solve node {id}: the relax last_pass target {t} is not a state of the problem"
                        ))
                    })?;
                    let n: usize = ext.iter().product();
                    let targets = match &self.restrict {
                        Some(r) => r
                            .range(*first..first + n)
                            .map(|&j| (j - first, j))
                            .collect(),
                        None => (0..n).map(|e| (e, first + e)).collect(),
                    };
                    last_pass.push((n, targets));
                }
                let ops = vec![op];
                let mut entries = crate::algebraic::SolveEntries::new(ops.len());
                if self.restrict.is_some() && !method.scale.is_empty() {
                    entries.resolve_scales(
                        &mut self.scale_inputs,
                        &info,
                        &method,
                        &pb.param_names,
                        &id,
                    );
                }
                // D217: a pointwise solve outside a subcycle's group may be
                // evaluated on threads, a part of its cells each.
                let team = self
                    .restrict
                    .is_none()
                    .then(|| crate::algebraic::SolveTeam::of(&ops, &info.dofs))
                    .flatten();
                self.solves.push(SolveSpec {
                    id: id.clone(),
                    ops,
                    initial,
                    pnames: Arc::clone(&self.pnames),
                    info,
                    method,
                    warm_initial: warm == "initial",
                    last_pass,
                    team,
                    entries,
                });
                SNode::Solve {
                    id,
                    idx: self.solves.len() - 1,
                }
            }
            Node::Map {
                id, op, bind_dt, ..
            } => {
                let id = id_or(id);
                let m = pb.map(op).ok_or_else(|| {
                    Error::Config(format!("map node {id}: no map operator named {op:?}"))
                })?;
                let mut binds = Vec::new();
                for (name, kind) in bind_dt.iter().flatten() {
                    let i = pb
                        .param_names
                        .iter()
                        .position(|p| p == name)
                        .ok_or_else(|| {
                            Error::Config(format!(
                                "map node {id}: bind_dt names unknown parameter {name:?}"
                            ))
                        })?;
                    let k = match kind.as_str() {
                        "leaf" | "node" => BindKind::Node,
                        "macro" => BindKind::Macro,
                        o => {
                            return Err(Error::Config(format!(
                                "map node {id}: bind_dt value {o:?}"
                            )))
                        }
                    };
                    binds.push((i, k));
                }
                let writes = match (&self.restrict, crate::planned::PlannedMap::of(m.as_ref())) {
                    (Some(group), Some(map)) => map.writes_among(group),
                    _ => m.writes(),
                };
                self.maps.push(MapSpec {
                    id: id.clone(),
                    writes,
                    op: m,
                    bind: BindKind::Node,
                    binds,
                    only: self.restrict.as_ref().map(|r| r.iter().copied().collect()),
                    out: Default::default(),
                });
                SNode::Map {
                    id,
                    idx: self.maps.len() - 1,
                }
            }
            Node::Sequence { id, children } | Node::Strang { id, children } => {
                // Unnamed children are named by their position path from the
                // root, `<path>.0`, `<path>.1`, …, whatever ids their
                // ancestors have (spec/plan.md §3).
                let id = id_or(id);
                let sequence = matches!(node, Node::Sequence { .. });
                let kids = children
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        self.build_node(c, &format!("{path}.{i}"), pb, needs, sequence, hold_first)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if sequence {
                    let increments = SequenceIncrements::build(children, &kids, self, pb)?;
                    SNode::Sequence {
                        id,
                        children: kids,
                        increments,
                    }
                } else {
                    SNode::Strang { id, children: kids }
                }
            }
            Node::Every {
                id,
                child,
                period,
                phase,
            } => {
                let id = id_or(id);
                let period = parse_duration(period)?;
                let phase = match phase {
                    None => 0.0,
                    Some(v) if v.as_f64() == Some(0.0) => 0.0,
                    Some(v) => parse_duration(v)?,
                };
                let child = Box::new(self.build_node(
                    child,
                    &format!("{path}.every"),
                    pb,
                    needs,
                    false,
                    hold_first,
                )?);
                SNode::Every {
                    id,
                    child,
                    period,
                    phase,
                }
            }
            Node::Subcycle {
                id,
                child,
                n,
                limits,
                resolution,
                after,
                group,
                tolerance,
            } => {
                if group.is_some() || tolerance.is_some() {
                    let id = id_or(id);
                    return self.build_grouped(
                        &id,
                        child,
                        path,
                        limits.as_ref(),
                        resolution.as_ref(),
                        after.as_deref(),
                        group.as_ref(),
                        tolerance.as_ref(),
                        pb,
                        needs,
                        hold_first,
                    );
                }
                if let Some(l) = limits {
                    // spec/run-config.md §4.8 (D132): adaptive substeps.
                    let id = id_or(id);
                    let mut spec = LimitSpec::parse(l, pb, &format!("subcycle {id}"))?;
                    // Its own resolution, or none (D142).
                    if let Some(r) = resolution {
                        spec.own_resolution = true;
                        spec.resolution = if r.as_str() == Some("none") {
                            None
                        } else {
                            Some(parse_duration(r)?)
                        };
                    }
                    let limits = self.limits.len();
                    self.limits.push(spec);
                    let child = Box::new(self.build_node(
                        child,
                        &format!("{path}.subcycle"),
                        pb,
                        needs,
                        false,
                        hold_first,
                    )?);
                    // D182: its leading solves, as step.after's (D138).
                    let after = match after {
                        Some(a) => {
                            after_count(&child, a, &format!("subcycle {id}: after"), &self.maps)?
                        }
                        None => 0,
                    };
                    return Ok(SNode::AdaptiveSubcycle {
                        id,
                        child,
                        limits,
                        after,
                    });
                }
                let n = n.ok_or_else(|| Error::Config("subcycle needs n".into()))?;
                if n < 1 {
                    return Err(Error::Config(format!(
                        "subcycle {}: n = {n}; it must be at least 1 (run-config §4.8)",
                        id_or(id)
                    )));
                }
                // The child's path is `<path>.subcycle` (spec/plan.md §3).
                let id = id_or(id);
                let child = Box::new(self.build_node(
                    child,
                    &format!("{path}.subcycle"),
                    pb,
                    needs,
                    false,
                    hold_first,
                )?);
                SNode::Subcycle { id, child, n }
            }
        })
    }

    /// A subcycle with `group` or `tolerance` (D196): its limits, then its
    /// child built once per group with the leaves, solves and maps
    /// restricted to the group (spec/methods.md §18.1), and each group's
    /// error elements.
    #[allow(clippy::too_many_arguments)]
    fn build_grouped(
        &mut self,
        id: &str,
        child: &Node,
        path: &str,
        limits: Option<&serde_json::Value>,
        resolution: Option<&serde_json::Value>,
        after: Option<&str>,
        group: Option<&crate::config::SubcycleGroup>,
        tolerance: Option<&serde_json::Value>,
        pb: &ToyProblem<T>,
        needs: Needs,
        hold_first: &BTreeMap<String, Vec<String>>,
    ) -> Result<SNode, Error> {
        if needs.adjoint {
            return Err(Error::Unimplemented(format!(
                "subcycle {id}: the adjoint through a subcycle with group or tolerance is not implemented (unsupported_subcycle_adjoint)"
            )));
        }
        let limits = match limits {
            Some(l) => {
                let mut spec = LimitSpec::parse(l, pb, &format!("subcycle {id}"))?;
                if let Some(r) = resolution {
                    spec.own_resolution = true;
                    spec.resolution = if r.as_str() == Some("none") {
                        None
                    } else {
                        Some(parse_duration(r)?)
                    };
                }
                self.limits.push(spec);
                Some(self.limits.len() - 1)
            }
            None => None,
        };
        let (sets, cells, members) = match group {
            Some((sets, dims)) => {
                let (cells, members) = group_members(pb, sets, dims)
                    .map_err(|e| Error::Config(format!("subcycle {id}: {e}")))?;
                (sets.clone(), cells, members.into_iter().map(Some).collect())
            }
            None => (Vec::new(), vec![Vec::new()], vec![None]),
        };
        let (reltol, abstol, uncontrolled) = match tolerance {
            Some(tol) => {
                let num = |k: &str, d: f64| -> Result<f64, Error> {
                    match tol.get(k) {
                        None => Ok(d),
                        Some(v) => v.as_f64().ok_or_else(|| {
                            Error::Config(format!("subcycle {id}: tolerance.{k} {v}"))
                        }),
                    }
                };
                let reltol = num("reltol", 1e-3)?;
                let hold: Vec<String> = match tol.get("hold") {
                    None => Vec::new(),
                    Some(serde_json::Value::Array(a)) => a
                        .iter()
                        .map(|v| {
                            v.as_str().map(String::from).ok_or_else(|| {
                                Error::Config(format!("subcycle {id}: tolerance.hold entry {v}"))
                            })
                        })
                        .collect::<Result<_, _>>()?,
                    Some(v) => {
                        return Err(Error::Config(format!("subcycle {id}: tolerance.hold {v}")))
                    }
                };
                let abstol = tol.get("abstol").cloned();
                let dims: Option<BTreeMap<String, Vec<usize>>> = tol
                    .get("abstol_dims")
                    .map(|d| serde_json::from_value(d.clone()))
                    .transpose()
                    .map_err(|e| {
                        Error::Config(format!("subcycle {id}: tolerance.abstol_dims: {e}"))
                    })?;
                // D212: the located regimes, their switching document and
                // the regime of each switching function.
                let names = |k: &str| -> Result<Vec<String>, Error> {
                    match tol.get(k) {
                        None => Ok(Vec::new()),
                        Some(serde_json::Value::Array(a)) => a
                            .iter()
                            .map(|v| {
                                v.as_str().map(String::from).ok_or_else(|| {
                                    Error::Config(format!("subcycle {id}: tolerance.{k} entry {v}"))
                                })
                            })
                            .collect(),
                        Some(v) => Err(Error::Config(format!("subcycle {id}: tolerance.{k} {v}"))),
                    }
                };
                use crate::leaf::JacobianReuse;
                let reuse_jacobian = match tol.get("reuse_jacobian") {
                    None | Some(serde_json::Value::Bool(false)) => JacobianReuse::Off,
                    Some(serde_json::Value::Bool(true)) => JacobianReuse::Start,
                    Some(serde_json::Value::String(s)) if s == "trial" => JacobianReuse::Trial,
                    Some(v) => {
                        return Err(Error::Config(format!(
                            "subcycle {id}: tolerance.reuse_jacobian {v}"
                        )))
                    }
                };
                let first_step = (tol.get("first_step"))
                    .map(|v| {
                        v.as_f64().filter(|h| *h > 0.0).ok_or_else(|| {
                            Error::Config(format!("subcycle {id}: tolerance.first_step {v}"))
                        })
                    })
                    .transpose()?;
                let located = names("locate")?;
                let locate = if located.is_empty() {
                    None
                } else {
                    let doc = pb.switching.get(id).cloned().ok_or_else(|| {
                        Error::Config(format!(
                            "subcycle {id}: tolerance.locate without a switching document; located regimes come from a plan (spec/plan.md §6.10)"
                        ))
                    })?;
                    let of = names("switching")?
                        .iter()
                        .map(|o| {
                            located.iter().position(|x| x == o).ok_or_else(|| {
                                Error::Config(format!(
                                    "subcycle {id}: tolerance.switching names {o}, which tolerance.locate does not"
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    Some(GroupLocate {
                        doc,
                        located: Arc::from(located),
                        of,
                    })
                };
                // D213: the states the plan leaves out of the error
                // elements, the run's pure outputs.
                let uncontrolled = names("uncontrolled")?;
                for n in &uncontrolled {
                    variable_dofs(pb, n)?;
                }
                (
                    Some((reltol, hold, locate, reuse_jacobian, first_step)),
                    Some((abstol, dims)),
                    uncontrolled,
                )
            }
            None => (None, None, Vec::new()),
        };
        let mut groups = Vec::with_capacity(members.len());
        for (g, member) in members.into_iter().enumerate() {
            let first_leaf = self.leaves.len();
            self.restrict = member.map(Arc::new);
            let built = self.build_node(
                child,
                &format!("{path}.subcycle"),
                pb,
                needs,
                false,
                hold_first,
            );
            self.restrict = None;
            let child = built?;
            let leaves: Vec<usize> = (first_leaf..self.leaves.len()).collect();
            self.share_calls(first_leaf, &sets);
            let mut err: Vec<usize> = leaves
                .iter()
                .flat_map(|&k| self.leaves[k].dofs.iter().copied())
                .collect();
            err.sort_unstable();
            err.dedup();
            // D213: without the pure outputs, unless they are all of them.
            let mut skipped = Vec::new();
            if !uncontrolled.is_empty()
                && err
                    .iter()
                    .any(|&j| !uncontrolled.contains(&pb.variables[j]))
            {
                (skipped, err) = err
                    .into_iter()
                    .partition(|&j| uncontrolled.contains(&pb.variables[j]));
            }
            let (abstol, named_abstol) = match &abstol {
                Some((a, dims)) => crate::abstol::resolve(
                    a.as_ref(),
                    dims.as_ref(),
                    pb,
                    &err,
                    &format!("subcycle {id}: tolerance"),
                )?,
                None => (Vec::new(), None),
            };
            let writes = self.group_writes(&child);
            groups.push(GroupRun {
                child,
                cells: Arc::from(cells[g].clone()),
                err,
                abstol,
                named_abstol,
                skipped,
                leaves,
                writes,
                cost: Arc::default(),
            });
        }
        // D182: its leading solves, as step.after's (D138).
        let after = match after {
            Some(a) => after_count(
                &groups[0].child,
                a,
                &format!("subcycle {id}: after"),
                &self.maps,
            )?,
            None => 0,
        };
        // D219: a Jacobian reused over a trial's start point keeps the
        // order of a W-method only.
        if let Some((.., reuse, _)) = &reltol {
            let reused = *reuse != crate::leaf::JacobianReuse::Off;
            for &k in &groups[0].leaves {
                if let LeafMethod::Ros(m, _) = &self.leaves[k].method {
                    if reused && !W_METHODS.contains(&m.name.as_str()) {
                        return Err(Error::Config(format!(
                            "subcycle {id}: tolerance.reuse_jacobian needs W-method Rosenbrock leaves ({}); leaf {} uses {}",
                            W_METHODS.join(", "),
                            self.leaves[k].id,
                            m.name
                        )));
                    }
                }
            }
        }
        let tolerance = reltol.map(
            |(reltol, hold, locate, reuse_jacobian, first_step): (
                _,
                Vec<String>,
                Option<GroupLocate>,
                crate::leaf::JacobianReuse,
                Option<f64>,
            )| {
                let order = self.child_order(child, &groups[0].child, after, &hold);
                let hold: Arc<[String]> = Arc::from(hold);
                let located = locate.as_ref().map(|l| l.located.clone());
                GroupTolerance {
                    reltol,
                    masks: Arc::new(crate::forcing::HoldMasks::new(hold.clone(), located)),
                    hold,
                    locate,
                    reuse_jacobian: reuse_jacobian != crate::leaf::JacobianReuse::Off,
                    trial_jacobian: reuse_jacobian == crate::leaf::JacobianReuse::Trial,
                    first_step,
                    order,
                }
            },
        );
        Ok(SNode::GroupedSubcycle {
            id: id.to_string(),
            sets: Arc::from(sets),
            groups,
            limits,
            after,
            tolerance,
        })
    }

    /// The order of a grouped subcycle's child for its step-doubling
    /// controller (spec/methods.md §18.3, D210): its leaf's method's order
    /// when, after its `after` leading nodes, the child is one leaf that
    /// freezes no operator (`frozen`, D151) and no observed (`freeze`, D189)
    /// but the trial-held ones (`hold`); otherwise 1, since a substep split
    /// among several nodes, or lagging its leaf's own coefficients, is first
    /// order whatever the leaf's method is. `cfg` is the child as the plan
    /// writes it, `child` as built.
    fn child_order(&self, cfg: &Node, child: &SNode, after: usize, hold: &[String]) -> u32 {
        let rest: &[SNode] = match child {
            SNode::Sequence { children, .. } => &children[after.min(children.len())..],
            other => std::slice::from_ref(other),
        };
        let cfg_rest: &[Node] = match cfg {
            Node::Sequence { children, .. } => &children[after.min(children.len())..],
            other => std::slice::from_ref(other),
        };
        let ([SNode::Leaf { idx, .. }], [Node::Leaf(ln)]) = (rest, cfg_rest) else {
            return 1;
        };
        let l = &self.leaves[*idx];
        let freezes = ln.freeze.iter().flatten().any(|o| !hold.contains(o));
        if freezes || !l.frozen.is_empty() {
            return 1;
        }
        l.method.order().max(1)
    }

    /// Gives every leaf from `first` on, those of one group's child, the
    /// calls that any of them makes of an operator with held inputs, and
    /// prepares those for the groups' sets.
    fn share_calls(&mut self, first: usize, sets: &[String]) {
        let ops = |l: &LeafSpec<T>| -> Vec<_> { l.ops.iter().chain(&l.frozen).cloned().collect() };
        let id = |op: &Arc<dyn Operator<T>>| Arc::as_ptr(op).cast::<()>();
        let mut of: HashMap<*const (), Vec<Call>> = HashMap::new();
        for l in &self.leaves[first..] {
            for (op, calls) in ops(l).iter().zip(&l.calls).filter(|(op, _)| op.holds()) {
                let all = of.entry(id(op)).or_default();
                all.extend(
                    calls
                        .iter()
                        .filter(|c| !all.contains(c))
                        .collect::<Vec<_>>(),
                );
            }
        }
        for l in &mut self.leaves[first..] {
            for (op, calls) in ops(l).iter().zip(&mut l.calls) {
                if let Some(all) = of.get(&id(op)) {
                    calls.clone_from(all);
                    if !sets.is_empty() {
                        op.prepare_held(sets, all);
                    }
                }
            }
        }
    }

    /// The DOFs a grouped subcycle's child at a group writes (D208), or
    /// `None` when its groups must run one after another: see
    /// [`GroupRun::writes`].
    fn group_writes(&self, child: &SNode) -> Option<Vec<usize>> {
        fn walk<T: Scalar>(s: &Schedule<T>, n: &SNode, out: &mut Vec<usize>) -> Option<()> {
            match n {
                SNode::Leaf { idx, .. } => {
                    let l = &s.leaves[*idx];
                    if l.scope.is_some() || l.integrand.is_some() {
                        return None;
                    }
                    out.extend_from_slice(&l.dofs);
                    if let Some(d) = &l.dae {
                        out.extend_from_slice(&d.info.dofs);
                    }
                }
                SNode::Map { idx, .. } => {
                    let m = &s.maps[*idx];
                    if !m.op.param_writes().is_empty() {
                        return None;
                    }
                    out.extend_from_slice(m.only.as_ref()?);
                }
                SNode::Solve { idx, .. } => {
                    let solve = &s.solves[*idx];
                    out.extend_from_slice(&solve.info.dofs);
                    for (_, pairs) in &solve.last_pass {
                        out.extend(pairs.iter().map(|&(_, dof)| dof));
                    }
                }
                SNode::Sequence { children, .. } | SNode::Strang { children, .. } => {
                    for c in children {
                        walk(s, c, out)?;
                    }
                }
                SNode::Subcycle { child, .. } => walk(s, child, out)?,
                SNode::AdaptiveSubcycle { .. }
                | SNode::GroupedSubcycle { .. }
                | SNode::Every { .. }
                | SNode::SplitExplicit { .. } => return None,
            }
            Some(())
        }
        let mut out = Vec::new();
        walk(self, child, &mut out)?;
        out.sort_unstable();
        out.dedup();
        Some(out)
    }

    /// The leaf indices in the order the schedule lists them.
    pub fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    /// Fresh persistent state for the ordinary leaves, followed by the slow
    /// leaf of each split-explicit node.
    pub fn initial_persist(&self) -> Vec<LeafPersist> {
        self.leaves
            .iter()
            .chain(self.splits.iter().map(|split| &split.slow))
            .map(LeafSpec::initial_persist)
            .collect()
    }

    /// The schedule's nodes as `(id, path, kind)` in its order, for the
    /// run profile (spec/profile.md §3.1): a node's path is its ancestors'
    /// ids and its own, joined by `/`; a grouped subcycle's child is its
    /// groups' one child.
    pub(crate) fn profile_nodes(&self) -> Vec<(String, String, String)> {
        crate::profile::walk(&self.root, &|n: &SNode| match n {
            SNode::Leaf { id, .. } => (id.as_str(), "leaf", vec![]),
            SNode::Map { id, .. } => (id.as_str(), "map", vec![]),
            SNode::Solve { id, .. } => (id.as_str(), "solve", vec![]),
            SNode::SplitExplicit { id, .. } => (id.as_str(), "split_explicit", vec![]),
            SNode::Sequence { id, children, .. } => {
                (id.as_str(), "sequence", children.iter().collect())
            }
            SNode::Strang { id, children } => (id.as_str(), "strang", children.iter().collect()),
            SNode::Subcycle { id, child, .. } | SNode::AdaptiveSubcycle { id, child, .. } => {
                (id.as_str(), "subcycle", vec![child.as_ref()])
            }
            SNode::GroupedSubcycle { id, groups, .. } => (
                id.as_str(),
                "grouped_subcycle",
                groups.iter().take(1).map(|g| &g.child).collect(),
            ),
            SNode::Every { id, child, .. } => (id.as_str(), "every", vec![child.as_ref()]),
        })
    }

    /// The number of children of the root the walk over columns can take
    /// separately ([`RunSpec::macro_step_columns`]).
    pub(crate) fn root_children(&self) -> usize {
        self.root.children()
    }

    /// Whether the root's children before `cut` and those from it on can run
    /// with other work in between that changes parameters or states: no span
    /// of handed-on values holds children on both sides, and no child reads
    /// the increment of one on the other side.
    pub(crate) fn check_cut(&self, cut: usize) -> Result<(), Error> {
        for r in &self.handed.runs {
            let s = &r.spec;
            if s.node == self.root.id() && s.from < cut && cut <= s.to {
                return Err(Error::Config(format!(
                    "plan.json: handed: the span of {} over the children {} to {} of {} crosses the start of the child {cut}, before which the other side of a lift runs",
                    s.document, s.from, s.to, s.node
                )));
            }
        }
        if let SNode::Sequence {
            children,
            increments: Some(increments),
            ..
        } = &self.root
        {
            for (i, read) in increments.read.iter().enumerate().skip(cut) {
                if let Some((_, source, _)) = read.iter().find(|(_, source, _)| *source < cut) {
                    return Err(Error::Config(format!(
                        "node {}: uses_increment reads the increment of {}, which is not kept while the other side of a lift runs between them",
                        children[i].id(),
                        children[*source].id()
                    )));
                }
            }
        }
        Ok(())
    }

    /// The elements of a state of `n` that some solve determines, ascending,
    /// and per element of the state its place among them
    /// ([`InitialGuesses::At`]).
    pub(crate) fn unknowns(&self, n: usize) -> (Vec<usize>, Vec<u32>) {
        let daes = self.leaves.iter().filter_map(|l| l.dae.as_ref());
        let solves = self.solves.iter().map(|s| &s.info.dofs);
        let mut dofs: Vec<usize> = (solves.chain(daes.map(|d| &d.info.dofs)))
            .flatten()
            .copied()
            .collect();
        dofs.sort_unstable();
        dofs.dedup();
        let mut places = vec![u32::MAX; n];
        for (i, &j) in dofs.iter().enumerate() {
            places[j] = i as u32;
        }
        (dofs, places)
    }

    /// Methods of every leaf, `(id, alg)`.
    pub fn algs(&self) -> Vec<(String, String)> {
        self.leaves
            .iter()
            .map(|l| (l.id.clone(), l.alg.clone()))
            .collect()
    }
}

impl SNode {
    /// The number of children a sequence has; 1 for any other node, which is
    /// taken whole.
    fn children(&self) -> usize {
        match self {
            SNode::Sequence { children, .. } => children.len(),
            _ => 1,
        }
    }

    /// The node's id.
    pub fn id(&self) -> &str {
        match self {
            SNode::Leaf { id, .. }
            | SNode::Map { id, .. }
            | SNode::Solve { id, .. }
            | SNode::SplitExplicit { id, .. }
            | SNode::Sequence { id, .. }
            | SNode::Strang { id, .. }
            | SNode::Subcycle { id, .. }
            | SNode::AdaptiveSubcycle { id, .. }
            | SNode::GroupedSubcycle { id, .. }
            | SNode::Every { id, .. } => id,
        }
    }
}

fn check_ids(n: &SNode, seen: &mut std::collections::HashSet<String>) -> Result<(), Error> {
    let (id, kids): (&String, Vec<&SNode>) = match n {
        SNode::Leaf { id, .. }
        | SNode::Map { id, .. }
        | SNode::Solve { id, .. }
        | SNode::SplitExplicit { id, .. } => (id, vec![]),
        SNode::Sequence { id, children, .. } | SNode::Strang { id, children } => {
            (id, children.iter().collect())
        }
        SNode::Subcycle { id, child, .. }
        | SNode::AdaptiveSubcycle { id, child, .. }
        | SNode::Every { id, child, .. } => (id, vec![child.as_ref()]),
        // The groups' children are copies of one child, with its ids.
        SNode::GroupedSubcycle { id, groups, .. } => {
            (id, groups.iter().take(1).map(|g| &g.child).collect())
        }
    };
    if !seen.insert(id.clone()) {
        return Err(Error::Config(format!("duplicate node id {id:?}")));
    }
    for k in kids {
        check_ids(k, seen)?;
    }
    Ok(())
}

/// The DOFs whose variable is `name` (a toy problem's variable names are its
/// qualified names).
fn variable_dofs<T: Scalar>(pb: &ToyProblem<T>, name: &str) -> Result<Vec<usize>, Error> {
    // A state of the layout holds its DOFs one after another: no scan of
    // every DOF's name (a grouped subcycle builds a leaf per group).
    let held = pb.extents.get(name).map(|(start, ext)| {
        let len = ext.iter().product::<usize>().max(1);
        (*start..*start + len).collect::<Vec<usize>>()
    });
    let held = held.filter(|v| {
        v.last()
            .is_some_and(|&j| j < pb.n && pb.variables[j] == name)
    });
    if let Some(v) = held {
        debug_assert_eq!(
            v,
            (0..pb.n)
                .filter(|&j| pb.variables[j] == name)
                .collect::<Vec<_>>()
        );
        return Ok(v);
    }
    let v: Vec<usize> = (0..pb.n).filter(|&j| pb.variables[j] == name).collect();
    if v.is_empty() {
        return Err(Error::Config(format!(
            "{name:?} is not a variable of {}",
            pb.name
        )));
    }
    Ok(v)
}

/// Builds a leaf, optionally restricted to a subcycle group's DOFs (D196).
#[allow(clippy::too_many_arguments)]
fn build_leaf_at<T: Scalar>(
    l: &LeafNode,
    id: &str,
    pb: &ToyProblem<T>,
    needs: Needs,
    keep_end_value: bool,
    restrict: Option<&BTreeSet<usize>>,
    static_patterns: &mut StaticBlockPatterns,
    pnames: &Arc<[String]>,
) -> Result<LeafSpec<T>, Error> {
    let names = l
        .leaf
        .as_ref()
        .or(l.coupled.as_ref())
        .ok_or_else(|| Error::Config(format!("leaf {id}: no operators")))?
        .names();
    let mut ops = Vec::new();
    for nm in &names {
        ops.push(pb.operator(nm).ok_or_else(|| {
            Error::Config(format!(
                "leaf {id}: no operator named {nm:?} in {}",
                pb.name
            ))
        })?);
    }
    let alg = l.alg.clone().unwrap_or_else(|| "auto".into());
    if alg == "auto" {
        return Err(Error::Unimplemented(format!(
            "leaf {id}: alg \"auto\" needs the planner (M2)"
        )));
    }
    let tab =
        tableau(&alg).ok_or_else(|| Error::Config(format!("leaf {id}: unknown alg {alg:?}")))?;
    // The leaf's state vector: the union of its operators' writes, ascending
    // (operator-interface.md §1, §8.2). Every other state is a constant of
    // the leaf over its interval.
    // `frozen` (spec/run-config.md §4.6, D145): operators evaluated once
    // per step at its start state, their sum added to every stage. The
    // `every` entries are re-evaluated only on steps that contain a firing.
    use serde_json::Value;
    let mut frozen = Vec::new();
    let mut frozen_every = Vec::new();
    if let Some(fz) = &l.frozen {
        let entries = fz.as_array().ok_or_else(|| {
            Error::Config(format!("leaf {id}: frozen is a list of operator names"))
        })?;
        for e in entries {
            // A name, or {"every": op, "period": P, "phase": φ, "hold": "tendency"}.
            let (nm, every) = match e {
                Value::String(nm) => (nm.as_str(), None),
                Value::Object(m) => {
                    for k in m.keys() {
                        if !matches!(k.as_str(), "every" | "period" | "phase" | "hold") {
                            return Err(Error::Config(format!(
                                "leaf {id}: unknown key {k:?} on a frozen entry"
                            )));
                        }
                    }
                    if m.get("hold").and_then(Value::as_str) != Some("tendency") {
                        return Err(Error::Config(format!(
                            "leaf {id}: a frozen entry with every holds its tendency (hold \"tendency\")"
                        )));
                    }
                    let nm = m.get("every").and_then(Value::as_str).ok_or_else(|| {
                        Error::Config(format!(
                            "leaf {id}: a frozen entry's every names an operator"
                        ))
                    })?;
                    let period =
                        crate::config::parse_duration(m.get("period").ok_or_else(|| {
                            Error::Config(format!("leaf {id}: a frozen every entry needs a period"))
                        })?)?;
                    let phase = match m.get("phase") {
                        Some(v) => crate::config::parse_duration(v)?,
                        None => 0.0,
                    };
                    (nm, Some((period, phase)))
                }
                _ => {
                    return Err(Error::Config(format!(
                        "leaf {id}: a frozen entry is an operator name or an every object"
                    )))
                }
            };
            frozen_every.push(every);
            frozen.push(pb.operator(nm).ok_or_else(|| {
                Error::Config(format!(
                    "leaf {id}: no frozen operator named {nm:?} in {}",
                    pb.name
                ))
            })?);
        }
        if l.coupled.is_some() {
            return Err(Error::Unimplemented(format!(
                "leaf {id}: frozen on a coupled node is not implemented"
            )));
        }
    }
    // A frozen operator's writes are the leaf's too: a state only it
    // writes takes the frozen sum as a constant tendency (D145).
    // A leaf in a grouped subcycle's child at a group advances the group's
    // elements of its states (spec/methods.md §18.1, D196): its operators'
    // writes among the group's DOFs, found from those alone.
    let among: Option<Vec<usize>> = restrict.map(|r| r.iter().copied().collect());
    let mut dofs: Vec<usize> = ops
        .iter()
        .chain(frozen.iter())
        .flat_map(|o| match &among {
            Some(r) => o.writes_among(r),
            None => o.writes(),
        })
        .collect();
    dofs.sort_unstable();
    dofs.dedup();
    if dofs.is_empty() {
        return Err(Error::Config(format!(
            "leaf {id}: its operators write nothing"
        )));
    }
    // The leaf's structure over its state vector: the coarsest its
    // operators share there (§2, §8.3). An operator that cannot be
    // block_diagonal over it (its band joins two cells) leaves the leaf
    // dense; that refuses the leaf only when it asks for block_lu, since an
    // explicit leaf never forms the Jacobian and dense_lu stores it dense.
    let mut block_err = None;
    let mut over = Vec::with_capacity(ops.len());
    for o in &ops {
        match o.structure_over(&dofs, pb.n) {
            Ok(s) => over.push(s),
            Err(e) => {
                over.push(Structure::Dense);
                block_err.get_or_insert_with(|| format!("leaf {id}: operator {}: {e}", o.name()));
            }
        }
    }
    let mut structure = Structure::common(over);
    let mut column_layout = None;
    let mut cell_layout: Option<Arc<CellBlockLayout>> = None;
    let mut block_reduction = None;
    let mut static_pattern = None;
    // A block_diagonal leaf's blocks must cover its state vector, so no
    // entry passes through block_lu unsolved (§2); an operator's
    // structure_over that says otherwise refuses the leaf.
    if let Structure::BlockDiagonal { ncells, n } = structure {
        if ncells * n != dofs.len() {
            return Err(Error::Config(format!(
                "leaf {id}: its operators' block_diagonal structure covers {ncells}·{n} \
                 DOFs, but the leaf's state vector has {} (operator-interface.md §2, §8.3)",
                dofs.len()
            )));
        }
    }
    // The implicit families' options (run-config §4.2, §4.5).
    if l.theta.is_some() && tab.family != Family::Theta {
        return Err(Error::Config(format!(
            "leaf {id}: theta applies to Theta only"
        )));
    }
    if l.imex.is_some() && tab.family != Family::Imex {
        return Err(Error::Config(format!(
            "leaf {id}: imex applies to IMEXEuler only"
        )));
    }
    // implicit_solve: IMEXEuler's (D43), BackwardEuler's (D166) and
    // Theta's (D199).
    if l.implicit_solve.is_some()
        && tab.family != Family::Imex
        && tab.family != Family::Theta
        && tab.name != "BackwardEuler"
    {
        return Err(Error::Config(format!(
            "leaf {id}: implicit_solve applies to IMEXEuler, BackwardEuler and Theta only"
        )));
    }
    // D199: the linearized θ-step has no adjoint yet, so a plan needing
    // one is refused.
    if tab.family == Family::Theta
        && l.implicit_solve.as_deref() == Some("linearized")
        && needs.adjoint
    {
        return Err(Error::Unimplemented(format!(
            "leaf {id}: the adjoint of a linearized Theta step (D199)"
        )));
    }
    let imex_implicit = if tab.family == Family::Imex {
        imex_partition(l.imex.as_ref(), &names, id)?
    } else {
        Vec::new()
    };
    let has_w = has_w_matrix(tab.family, l.theta);
    let in_w = |k: usize| has_w && imex_implicit.get(k).copied().unwrap_or(true);
    let mut method = match tab.family {
        Family::ExplicitRk => {
            LeafMethod::Erk(ExplicitRk::from_tableau(tab).map_err(Error::Config)?)
        }
        Family::Rosenbrock | Family::Sdirk | Family::Theta | Family::Imex => {
            match l.jacobian.as_deref() {
                None | Some("auto") | Some("symbolic") => {}
                Some("ad") => {
                    return Err(Error::Config(format!(
                        "leaf {id}: jacobian \"ad\" is Julia only (D38)"
                    )))
                }
                Some(o) => {
                    return Err(Error::Unimplemented(format!(
                        "leaf {id}: jacobian {o:?} is not implemented in the Rust implementation; \
                         use \"symbolic\" (the operators' jac)"
                    )))
                }
            }
            // A leaf that advances part of the state forms its Jacobian
            // with jac_over, whose default fills storage of the operator's
            // structure over the model state, so a block_diagonal one must
            // cover every DOF of it (operator-interface.md §2). A leaf that
            // writes every DOF calls jac into the leaf's own storage, which
            // the check above covers.
            for o in ops.iter().filter(|_| dofs.len() != pb.n) {
                if let Structure::BlockDiagonal { ncells, n } = o.structure() {
                    if ncells * n != pb.n {
                        return Err(Error::Config(format!(
                            "leaf {id}: operator {}'s block_diagonal structure covers \
                             {ncells}·{n} DOFs, but the model state has {} \
                             (operator-interface.md §2)",
                            o.name(),
                            pb.n
                        )));
                    }
                }
            }
            // Only edges between unknowns enter a Theta leaf's W. Refine
            // even the cell blocks of a nonpointwise operator: a parameter
            // stencil can leave its unknowns independent within each cell.
            let auto_solver = l.linsolve.as_ref().is_none_or(|v| v == "auto");
            if tab.family == Family::Theta && in_w(0) && auto_solver && l.coupled.is_none() {
                let planned = match ops.as_slice() {
                    [op] if structure == Structure::Dense
                        || op.locality_class() != Some("pointwise") =>
                    {
                        op.as_any()
                            .and_then(|op| op.downcast_ref::<crate::planned::PlannedOperator>())
                    }
                    _ => None,
                };
                if let Some(planned) = planned {
                    if let Some(Structure::BlockDiagonal { ncells, n }) =
                        interleaved_blocks(&dofs, &planned.points)
                    {
                        structure = Structure::BlockDiagonal { ncells, n };
                        let edges = planned.points.iter().filter_map(|&(_, row, col)| {
                            Some((
                                dofs.binary_search(&row).ok()? / ncells,
                                dofs.binary_search(&col).ok()? / ncells,
                            ))
                        });
                        block_reduction =
                            earthsci_integrator_solvers::reduction::BlockReduction::from_pattern(
                                n, edges,
                            )
                            .map(Arc::new);
                    }
                }
            }
            // A block solver can also factor mixed-shape cell blocks (D179).
            let asks_block = l.linsolve.as_ref().is_some_and(|v| v != "auto")
                && matches!(
                    linsolve(
                        l.linsolve.as_ref(),
                        Structure::BlockDiagonal { ncells: 1, n: 1 },
                        id,
                        has_w,
                    ),
                    Ok(LinsolveKind::BlockLu { .. } | LinsolveKind::SparseBlockLu)
                );
            let mut cell_err = None;
            if asks_block && !matches!(structure, Structure::BlockDiagonal { .. }) {
                match cell_block_structure(&ops, &dofs, in_w) {
                    Ok(layout) => cell_layout = Some(layout),
                    Err(e) => cell_err = Some(e),
                }
            }
            let ls = if cell_layout.is_some() {
                linsolve(
                    l.linsolve.as_ref(),
                    Structure::BlockDiagonal { ncells: 1, n: 1 },
                    id,
                    has_w,
                )?
            } else {
                linsolve(l.linsolve.as_ref(), structure, id, has_w).map_err(|e| {
                    // A block solver was requested for a dense leaf.
                    match (&block_err, &cell_err) {
                        (Some(b), _) if asks_block => Error::Config(b.clone()),
                        (None, Some(c)) if asks_block => Error::Config(format!(
                            "leaf {id}: the requested block solver needs block_diagonal or cell_block storage \
                             (operator-interface.md §8.3): {c}"
                        )),
                        _ => e,
                    }
                })?
            };
            // D131: a banded W holds the couplings inside each column only,
            // so every operator it differentiates is pointwise or column.
            if matches!(ls, LinsolveKind::Banded) {
                for (k, op) in ops.iter().enumerate() {
                    let class = op.locality_class().unwrap_or("unknown");
                    if in_w(k) && !matches!(class, "pointwise" | "column") {
                        return Err(Error::Config(format!(
                            "leaf {id}: linsolve banded factors columns, and operator {} \
                             (locality {class}) is differentiated by {alg} \
                             (operator-interface.md §8.3)",
                            op.name()
                        )));
                    }
                }
                let (legacy, layout) = column_structure(&ops, &dofs, in_w, id)?;
                structure = legacy;
                column_layout = Some(layout);
            }
            // dense_lu factors the same entries whatever the structure, so
            // the leaf stores them dense (operator-interface.md §8.3).
            if matches!(ls, LinsolveKind::DenseLu) {
                structure = Structure::Dense;
            }
            // D246: static_block_lu eliminates the blocks in the order the
            // plan records for the operators, over their entries' fill.
            if has_w && matches!(ls, LinsolveKind::StaticBlockLu) {
                let Structure::BlockDiagonal { ncells, n } = structure else {
                    unreachable!("linsolve refuses static_block_lu on other storage")
                };
                let w_ops: Vec<_> = ops
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| in_w(k))
                    .map(|(_, o)| o)
                    .collect();
                static_pattern = Some(static_block_pattern(
                    &w_ops,
                    &dofs,
                    ncells,
                    n,
                    id,
                    static_patterns,
                )?);
            }
            if tab.family == Family::Rosenbrock {
                LeafMethod::Ros(Rosenbrock::from_tableau(tab).map_err(Error::Config)?, ls)
            } else {
                // IMEX Euler: converged by default (D43).
                let linearized = match l.implicit_solve.as_deref() {
                    None | Some("converged") => false,
                    Some("linearized") => true,
                    Some(o) => {
                        return Err(Error::Config(format!(
                            "leaf {id}: implicit_solve {o:?} (converged or linearized)"
                        )))
                    }
                };
                let has_explicit = imex_implicit.iter().any(|&i| !i);
                // D166: BackwardEuler as one linearly implicit step.
                // D199: Theta takes its own linearized form.
                let m =
                    if linearized && tab.family != Family::Imex && tab.family != Family::Theta {
                        Implicit::linearized_backward_euler(tab)
                    } else {
                        Implicit::from_tableau(tab, l.theta, linearized, has_explicit)
                    }
                    .map_err(|e| Error::Config(format!("leaf {id}: {e}")))?;
                LeafMethod::Imp(m, ls)
            }
        }
    };
    // Calls the method and its adjoint need (operator-interface.md §3).
    let mut all_calls = Vec::with_capacity(ops.len());
    for (k, op) in ops.iter().enumerate() {
        // An IMEX Euler leaf's explicit-part operators never enter W.
        let in_w = imex_implicit.get(k).copied().unwrap_or(true);
        let mut calls = method.forward_calls(op.depends_on_t(), in_w);
        if needs.adjoint {
            calls.extend(method.adjoint_calls(
                needs.wrt_p,
                op.depends_on_t(),
                op.linear_in_u(),
                in_w,
            ));
        }
        for c in &calls {
            let provided = if *c == crate::operator::Call::Jac && dofs.len() < pb.n {
                op.provides_jac_over(&dofs)
            } else {
                op.provides(*c)
            };
            if !provided {
                return Err(Error::Config(format!(
                    "leaf {id}: operator {} does not provide {}",
                    op.name(),
                    c.name()
                )));
            }
        }
        all_calls.push(calls);
    }

    // The structure before dense_lu stores it dense: a scoped leaf's cells.
    let cells_structure = Structure::common(
        ops.iter()
            .map(|o| o.structure_over(&dofs, pb.n).unwrap_or(Structure::Dense))
            .collect::<Vec<_>>(),
    );
    // jacobian and linsolve are accepted and unused by explicit methods.
    let rosenbrock = matches!(method, LeafMethod::Ros(..));

    let dt_mode = match &l.dt {
        None => DtMode::Adaptive,
        Some(v) if v.as_str() == Some("step") => DtMode::Step,
        Some(v) if v.as_str() == Some("accumulated") => DtMode::Accumulated,
        Some(v) => DtMode::Fixed(parse_duration(v)?),
    };
    if dt_mode == DtMode::Adaptive && !method.adaptive() {
        return Err(Error::Config(format!(
            "leaf {id}: {alg} has no error estimate, so the leaf must give dt (D52)"
        )));
    }

    // An adjoint through a leaf that advances part of the state carries the
    // cotangents of the other states through unchanged, which is exact only
    // when no operator of the leaf reads them: the leaf's map would
    // otherwise depend on its constants.
    if needs.adjoint && dofs.len() != pb.n {
        for op in &ops {
            let inside = op
                .reads()
                .is_some_and(|r| r.iter().all(|j| dofs.binary_search(j).is_ok()));
            if !inside {
                return Err(Error::Unimplemented(format!(
                    "leaf {id}: operator {} may read states the leaf does not advance; the \
                     adjoint of a leaf through its constants is not implemented \
                     (operator-interface.md §1)",
                    op.name()
                )));
            }
        }
    }

    let ctl = l.control.clone().unwrap_or_default();
    // Tolerances over the leaf's state vector.
    let (mut tol, named_abstol, kind, dt0, dtmin, dtmax) = control(&ctl, id, pb, &dofs)?;
    // D213: the states the plan leaves out of the leaf's error norm, its
    // pure outputs; none when that would leave none in it.
    if let Some(names) = ctl.uncontrolled.as_ref().filter(|v| !v.is_empty()) {
        for n in names {
            variable_dofs(pb, n)?;
        }
        let skip: Vec<bool> = dofs
            .iter()
            .map(|&j| names.iter().any(|n| *n == pb.variables[j]))
            .collect();
        if skip.iter().any(|&b| !b) {
            tol.skip = skip;
        }
    }
    // Model DOFs as indices into the leaf's state vector.
    let loc = |j: usize| dofs.binary_search(&j).ok();
    if kind == ControllerKind::KPP && tab.kpp.is_none() {
        return Err(Error::Config(format!(
            "leaf {id}: controller \"KPP\" is KPP's own step-size rule, for KPP's Rosenbrock \
             methods only (spec/methods.md §8.7); {alg} is not one"
        )));
    }
    let controller = if method.adaptive() {
        Controller::new(kind, tab)
    } else {
        None
    };

    let domain = match &l.domain {
        None => None,
        Some(d) => {
            if d.check_stages == Some(true) && !rosenbrock {
                return Err(Error::Config(format!(
                    "leaf {id}: check_stages applies to Rosenbrock leaves only"
                )));
            }
            let listed = match &d.nonnegative {
                None => vec![],
                Some(v) if v.as_str() == Some("all") => (0..dofs.len()).collect(),
                Some(serde_json::Value::Array(a)) => {
                    let mut v = Vec::new();
                    for name in a {
                        let nm = name.as_str().ok_or_else(|| {
                            Error::Config(format!("leaf {id}: domain.nonnegative entry {name}"))
                        })?;
                        v.extend(variable_dofs(pb, nm)?.into_iter().filter_map(loc));
                    }
                    v.sort_unstable();
                    v.dedup();
                    v
                }
                Some(v) => return Err(Error::Config(format!("leaf {id}: domain.nonnegative {v}"))),
            };
            let clip = match d.on_violation.as_deref() {
                None | Some("reject") => false,
                Some("clip") => true,
                Some(o) => return Err(Error::Config(format!("leaf {id}: on_violation {o}"))),
            };
            Some(DomainSpec {
                dofs: listed,
                clip,
                check_stages: d.check_stages == Some(true),
            })
        }
    };

    let binds = resolve_bind_dt(&pb.param_names, l.bind_dt.as_ref(), &format!("leaf {id}"))?;
    // spec/methods.md §9: the first step evaluates f before there is a step
    // whose size a "leaf" binding could give.
    if dt_mode == DtMode::Adaptive && dt0.is_none() && binds.iter().any(|b| b.1 == BindKind::Leaf) {
        return Err(Error::Config(format!(
            "leaf {id}: an adaptive leaf with a bind_dt \"leaf\" parameter needs control.dt0, \
             because the first-step algorithm evaluates f before any step size exists \
             (spec/methods.md §9, run-config §8 rule 15)"
        )));
    }

    // A coupled node with algebraic operators is an index-1 DAE
    // (spec/methods.md §14): its algebraic rows, operators and
    // consistent-initialization method.
    let dae = if l.coupled.is_some() && names.iter().any(|n| pb.algebraic.contains_key(n)) {
        let alg: Vec<&String> = names
            .iter()
            .filter(|n| pb.algebraic.contains_key(*n))
            .collect();
        let infos: Vec<&crate::algebraic::AlgebraicInfo> =
            alg.iter().map(|n| &pb.algebraic[*n]).collect();
        let info = crate::algebraic::AlgebraicInfo::concat(&infos);
        if info.bounded() {
            return Err(Error::Config(format!(
                "coupled node {id}: a bounded unknown in a DAE is not specified (unsupported_dae_bounds)"
            )));
        }
        let zset: std::collections::HashSet<usize> = info.dofs.iter().copied().collect();
        let init = match &l.initialize {
            Some(v) => SolveMethod::from_json(v, id)?,
            None => SolveMethod::default_initialize(),
        };
        Some(DaeSpec {
            initial: info.dofs.iter().map(|&d| pb.u0[d]).collect(),
            pnames: Arc::clone(pnames),
            mass: dofs.iter().map(|d| zset.contains(d)).collect(),
            ops: alg.iter().filter_map(|n| pb.operator(n)).collect(),
            info,
            init,
        })
    } else {
        None
    };
    // D263 (spec/methods.md §3.3): only the root can have interior stops.
    // A non-root Step or Accumulated leaf takes one step without an error
    // estimate, so its endpoint has no consumer. Configure the method
    // before scope_plan clones it for the unit leaves.
    let end_value = keep_end_value || !matches!(dt_mode, DtMode::Step | DtMode::Accumulated);
    if let (false, LeafMethod::Erk(m)) = (end_value, &mut method) {
        m.drop_end_value();
    }
    let scope = scope_plan(
        l,
        id,
        &ScopeInputs {
            ops: &ops,
            dofs: &dofs,
            cells: cells_structure,
            dense: structure == Structure::Dense
                && column_layout.is_none()
                && cell_layout.is_none(),
            static_pattern: &static_pattern,
            alg: &alg,
            method: &method,
            ros_end_value: end_value,
            dt_mode,
            tol: &tol,
            controller: &controller,
            dt0,
            dtmin,
            dtmax,
            maxiters: ctl.maxiters,
            domain: &domain,
            imex_implicit: &imex_implicit,
            binds: &binds,
            needs,
        },
    )?;
    if scope.is_some() && ops.iter().chain(frozen.iter()).any(|o| o.holds()) {
        return Err(Error::Unimplemented(format!(
            "leaf {id}: operators with held inputs on a cell or shard scoped leaf are not implemented (spec/plan.md §5.4.1)"
        )));
    }
    if dt_mode == DtMode::Adaptive && ops.iter().any(|o| o.unlocated_switching()) {
        return Err(Error::Unimplemented(format!(
            "leaf {id}: an adaptive leaf of an operator with held inputs and switching surfaces is not implemented (spec/plan.md §5.4.1, spec/methods.md §16)"
        )));
    }
    if scope.is_some() && !frozen.is_empty() {
        return Err(Error::Unimplemented(format!(
            "leaf {id}: frozen operators on a cell or shard scoped leaf are not implemented (D145)"
        )));
    }
    // A frozen operator adds its right-hand side only.
    all_calls.extend(frozen.iter().map(|_| vec![Call::Rhs]));
    Ok(LeafSpec {
        id: id.to_string(),
        ops,
        dofs: dofs.into(),
        n_model: pb.n,
        structure,
        column_layout,
        cell_layout,
        block_reduction,
        static_pattern,
        alg,
        method,
        ros_end_value: end_value,
        dt_mode,
        tol,
        named_abstol,
        controller,
        dt0,
        dtmin,
        dtmax,
        maxiters: ctl.maxiters,
        domain,
        binds,
        integrand: None,
        integrand_const: Vec::new(),
        imex_implicit,
        calls: all_calls,
        work: Default::default(),
        bound_work: Default::default(),
        scope,
        unit: None,
        dae,
        frozen,
        frozen_every,
        dof_names: Arc::new(crate::leaf::DofNames::new(&pb.extents, &pb.variables)),
    })
}

fn resolve_bind_dt(
    param_names: &[String],
    values: Option<&BTreeMap<String, String>>,
    context: &str,
) -> Result<Vec<(usize, BindKind)>, Error> {
    let mut binds = Vec::new();
    for (name, kind) in values.into_iter().flatten() {
        let i = param_names.iter().position(|p| p == name).ok_or_else(|| {
            Error::Config(format!(
                "{context}: bind_dt names unknown parameter {name:?}"
            ))
        })?;
        let k = match kind.as_str() {
            "leaf" => BindKind::Leaf,
            "node" => BindKind::Node,
            "macro" => BindKind::Macro,
            o => return Err(Error::Config(format!("{context}: bind_dt value {o:?}"))),
        };
        binds.push((i, k));
    }
    Ok(binds)
}

/// Builds a `split_explicit` node (spec/run-config.md §4.11, D175): a
/// leaf over the slow and frozen operators, for their right-hand side and
/// frozen sum, and one fixed-step leaf per fast operator.
fn build_split<T: Scalar>(
    se: &crate::config::SplitExplicitNode,
    id: &str,
    pb: &ToyProblem<T>,
    needs: Needs,
    hold_first: &[String],
    pnames: &Arc<[String]>,
) -> Result<crate::split::SplitSpec<T>, Error> {
    use serde_json::json;
    if needs.adjoint {
        return Err(Error::Unimplemented(format!(
            "split_explicit {id}: its adjoint is not implemented (spec/adjoint.md §5.9)"
        )));
    }
    if se.substeps < 2 || !se.substeps.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "split_explicit {id}: substeps = {}; it must be even, so that the second stage's ns/2 substeps span Δ/2 (spec/run-config.md §4.11)",
            se.substeps
        )));
    }
    if se.slow.is_empty() || se.fast.is_empty() {
        return Err(Error::Config(format!(
            "split_explicit {id}: slow and fast each name at least one operator"
        )));
    }
    let build_leaf = |v: serde_json::Value, leaf_id: &str| {
        let leaf = serde_json::from_value(v)
            .map_err(|e| Error::Config(format!("split_explicit {id}: {e}")))?;
        build_leaf_at(
            &leaf,
            leaf_id,
            pb,
            needs,
            true,
            None,
            &mut BTreeMap::new(),
            pnames,
        )
    };
    let mut slow_v = json!({"leaf": se.slow, "alg": "ForwardEuler", "dt": "step"});
    if let Some(f) = &se.frozen {
        slow_v["frozen"] = f.clone();
    }
    let slow = build_leaf(slow_v, &format!("{id}.slow"))?;
    let theta = 0.5 * (1.0 + se.epssm);
    let mut fast = Vec::new();
    // The θ of each fast operator's step: 0 for a forward step (D185 reads
    // it to re-form states after an implicit_after operator).
    let mut fast_theta = Vec::new();
    let mut fast_dofs = std::collections::BTreeSet::new();
    for name in &se.fast {
        let op = pb.operator(name).ok_or_else(|| {
            Error::Config(format!(
                "split_explicit {id}: no operator named {name:?} in {}",
                pb.name
            ))
        })?;
        let writes = op.writes();
        if let Some(j) = writes.iter().find(|j| fast_dofs.contains(*j)) {
            return Err(Error::Config(format!(
                "split_explicit {id}: fast operator {name:?} writes DOF {j}, which an earlier fast operator writes; each substep advances every fast state once"
            )));
        }
        // Coupled to its own states: unknown reads count as coupled.
        let self_coupled = match op.reads() {
            Some(r) => r.iter().any(|j| writes.binary_search(j).is_ok()),
            None => true,
        };
        if se.slow.contains(name) {
            return Err(Error::Config(format!(
                "split_explicit {id}: operator {name:?} is both slow and fast"
            )));
        }
        let v = if se.vertical_implicit && self_coupled {
            fast_theta.push(theta);
            let mut v = json!({"leaf": name, "alg": "Theta", "theta": theta, "dt": "step"});
            // D199: one linearly implicit θ-step per substep.
            if se.linearized {
                v["implicit_solve"] = json!("linearized");
            }
            v
        } else {
            fast_theta.push(0.0);
            json!({"leaf": name, "alg": "ForwardEuler", "dt": "step"})
        };
        let mut leaf = build_leaf(v, &format!("{id}.fast.{name}"))?;
        // D199: a forward substep makes one right-hand-side call. Every
        // substep carries the stage's slow tendency, so no later step could
        // reuse ForwardEuler's first-same-as-last value f(u_{n+1}).
        if let crate::leaf::LeafMethod::Erk(m) = &mut leaf.method {
            m.end_eval = false;
        }
        fast.push(leaf);
        fast_dofs.extend(writes);
    }
    // D178: the scalar operators, one leaf evaluated after each stage's
    // substeps at the stage's predictor; they write no fast state.
    // D181: and the last stage's, which replace them on the step's last
    // stage and write the same states.
    let build_scalar = |names: &Vec<String>, part: &str| -> Result<Option<LeafSpec<T>>, Error> {
        if names.is_empty() {
            return Ok(None);
        }
        for name in names {
            if se.slow.contains(name) || se.fast.contains(name) {
                return Err(Error::Config(format!(
                    "split_explicit {id}: operator {name:?} is both {part} and {}",
                    if se.slow.contains(name) {
                        "slow"
                    } else {
                        "fast"
                    }
                )));
            }
            let op = pb.operator(name).ok_or_else(|| {
                Error::Config(format!(
                    "split_explicit {id}: no operator named {name:?} in {}",
                    pb.name
                ))
            })?;
            if let Some(j) = op.writes().iter().find(|j| fast_dofs.contains(*j)) {
                return Err(Error::Config(format!(
                    "split_explicit {id}: {part} operator {name:?} writes DOF {j}, which a fast operator writes; a scalar operator's states are updated once per stage, after the substeps"
                )));
            }
        }
        let v = json!({"leaf": names, "alg": "ForwardEuler", "dt": "step"});
        Ok(Some(build_leaf(v, &format!("{id}.{part}"))?))
    };
    let scalar = build_scalar(&se.scalar, "scalar")?;
    let scalar_last = build_scalar(&se.scalar_last, "scalar_last")?;
    if let Some(last) = &scalar_last {
        let sc_dofs = scalar.as_ref().map(|l| l.dofs.to_vec()).unwrap_or_default();
        if last.dofs != sc_dofs {
            return Err(Error::Config(format!(
                "split_explicit {id}: the scalar_last operators write other states than the scalar ones; they replace them on the step's last stage"
            )));
        }
    }
    // D183: the last stage's finishing operators, which may write fast
    // states: their increment is added once, after the substeps.
    let finish_last = if se.finish_last.is_empty() {
        None
    } else {
        for name in &se.finish_last {
            if pb.algebraic.contains_key(name) {
                return Err(Error::Config(format!(
                    "split_explicit {id}: finish_last operator {name:?} is algebraic"
                )));
            }
            let part = if se.slow.contains(name) {
                "slow"
            } else if se.fast.contains(name) {
                "fast"
            } else if se.scalar.contains(name) || se.scalar_last.contains(name) {
                "scalar"
            } else if slow.frozen.iter().any(|op| op.name() == name.as_str()) {
                "frozen"
            } else {
                continue;
            };
            return Err(Error::Config(format!(
                "split_explicit {id}: operator {name:?} is both finish_last and {part}"
            )));
        }
        let v = json!({"leaf": se.finish_last, "alg": "ForwardEuler", "dt": "step"});
        Some(build_leaf(v, &format!("{id}.finish_last"))?)
    };
    if let Some(fl) = &finish_last {
        if let Some(op) = fl
            .ops
            .iter()
            .find(|op| !op.averaged().is_empty() || !op.started().is_empty() || op.holds())
        {
            return Err(Error::Config(format!(
                "split_explicit {id}: finish_last operator {:?} has held inputs; it is evaluated at the last stage's predictor and holds nothing",
                op.name()
            )));
        }
    }
    // D186: the first stage's frozen operators, evaluated once at y^n and
    // added to the first stage's slow tendency only (WRF's relax_bdy_dry
    // on mu_tend, called on rk_step == 1); they may write fast states.
    let frozen_first = if se.frozen_first.is_empty() {
        None
    } else {
        let mut seen = BTreeSet::new();
        for name in &se.frozen_first {
            if pb.algebraic.contains_key(name) {
                return Err(Error::Config(format!(
                    "split_explicit {id}: frozen_first operator {name:?} is algebraic"
                )));
            }
            let part = if se.slow.contains(name) {
                "slow"
            } else if se.fast.contains(name) {
                "fast"
            } else if se.scalar.contains(name) || se.scalar_last.contains(name) {
                "scalar"
            } else if se.finish_last.contains(name) {
                "finish_last"
            } else if slow.frozen.iter().any(|op| op.name() == name.as_str()) {
                "frozen"
            } else if se.implicit_after.iter().any(|entry| &entry.op == name) {
                "implicit_after"
            } else if !seen.insert(name) {
                return Err(Error::Config(format!(
                    "split_explicit {id}: frozen_first names {name:?} twice"
                )));
            } else {
                continue;
            };
            return Err(Error::Config(format!(
                "split_explicit {id}: operator {name:?} is both frozen_first and {part}"
            )));
        }
        let v = json!({"leaf": se.frozen_first, "alg": "ForwardEuler", "dt": "step"});
        let leaf = build_leaf(v, &format!("{id}.frozen_first"))?;
        if let Some(op) = leaf
            .ops
            .iter()
            .find(|op| !op.averaged().is_empty() || !op.started().is_empty() || op.holds())
        {
            return Err(Error::Config(format!(
                "split_explicit {id}: frozen_first operator {:?} has held inputs; it is evaluated at the step's start state and holds nothing",
                op.name()
            )));
        }
        Some(leaf)
    };
    let scalar_ops = scalar.iter().chain(&scalar_last).flat_map(|l| &l.ops);
    for (key, verb, when, expected, actual) in [
        (
            "average",
            "averages",
            "",
            &se.average,
            scalar_ops
                .clone()
                .flat_map(|op| op.averaged())
                .collect::<BTreeSet<_>>(),
        ),
        (
            "step_start",
            "samples",
            " at the step's start",
            &se.step_start,
            scalar_ops.clone().flat_map(|op| op.started()).collect(),
        ),
    ] {
        if let Some(o) = expected.iter().find(|o| !actual.contains(*o)) {
            return Err(Error::Config(format!(
                "split_explicit {id}: {key} names {o:?}, which no scalar operator of the node {verb}{when} (spec/run-config.md §4.11)"
            )));
        }
        if let Some(o) = actual.iter().find(|o| !expected.contains(*o)) {
            return Err(Error::Config(format!(
                "split_explicit {id}: a scalar operator {verb} {o:?}{when}, which the node's {key} does not name (spec/run-config.md §4.11)"
            )));
        }
    }
    let context = format!("split_explicit {id}");
    let defaults = resolve_bind_dt(&pb.param_names, se.bind_dt.as_ref(), &context)?;
    for name in se.scalar_bind_dt.keys() {
        if !se.scalar.contains(name) && !se.scalar_last.contains(name) {
            return Err(Error::Config(format!(
                "{context}: scalar_bind_dt names {name:?}, which is not a scalar operator"
            )));
        }
    }
    let mut scalar_binds = BTreeMap::new();
    for name in se.scalar.iter().chain(&se.scalar_last) {
        let own = resolve_bind_dt(&pb.param_names, se.scalar_bind_dt.get(name), &context)?;
        let binds: BTreeMap<_, _> = defaults.iter().copied().chain(own).collect();
        if !binds.is_empty() {
            scalar_binds.insert(name.clone(), binds.into_iter().collect());
        }
    }
    let mut finish_binds = BTreeMap::new();
    for (name, bindings) in &se.finish_bind_dt {
        if !se.finish_last.contains(name) {
            return Err(Error::Config(format!(
                "{context}: finish_bind_dt names {name:?}, which is not a finish_last operator"
            )));
        }
        let binds = resolve_bind_dt(&pb.param_names, Some(bindings), &context)?;
        if !binds.is_empty() {
            finish_binds.insert(name.clone(), binds);
        }
    }
    // D184: the maps applied to each stage's result, after its scalar
    // update and finishing operators (WRF's bound_tke after every
    // rk_update_scalar of the TKE).
    let mut stage_maps = Vec::new();
    for name in &se.stage_map {
        let m = pb.map(name).ok_or_else(|| {
            Error::Config(format!(
                "split_explicit {id}: stage_map names {name:?}, which is not a map operator of {}",
                pb.name
            ))
        })?;
        if !m.param_writes().is_empty() {
            return Err(Error::Config(format!(
                "split_explicit {id}: stage_map operator {name:?} writes parameters; a stage map writes states only"
            )));
        }
        let binds = resolve_bind_dt(&pb.param_names, se.stage_map_bind_dt.get(name), &context)?;
        stage_maps.push(crate::split::StageMap { op: m, binds });
    }
    for name in se.stage_map_bind_dt.keys() {
        if !se.stage_map.contains(name) {
            return Err(Error::Config(format!(
                "{context}: stage_map_bind_dt names {name:?}, which is not a stage_map operator"
            )));
        }
    }
    // D185: the operators applied by backward Euler inside a fast
    // operator's substep, right after its step, and the states of that
    // operator formed again from its step at the state they leave.
    for name in se.implicit_after_bind_dt.keys() {
        if !se.implicit_after.iter().any(|e| &e.op == name) {
            return Err(Error::Config(format!(
                "{context}: implicit_after_bind_dt names {name:?}, which is not an implicit_after operator"
            )));
        }
    }
    let mut implicit_after = Vec::new();
    for (k, e) in se.implicit_after.iter().enumerate() {
        let name = &e.op;
        let what = format!("split_explicit {id}: implicit_after entry {k} ({name:?})");
        let Some(fi) = se.fast.iter().position(|f| f == &e.after) else {
            return Err(Error::Config(format!(
                "{what}: after names {:?}, which is not a fast operator of the node",
                e.after
            )));
        };
        if pb.algebraic.contains_key(name) {
            return Err(Error::Config(format!("{what}: the operator is algebraic")));
        }
        let part = if se.slow.contains(name) {
            Some("slow")
        } else if se.fast.contains(name) {
            Some("fast")
        } else if se.scalar.contains(name) || se.scalar_last.contains(name) {
            Some("scalar")
        } else if se.finish_last.contains(name) {
            Some("finish_last")
        } else if slow.frozen.iter().any(|op| op.name() == name.as_str()) {
            Some("frozen")
        } else if se.implicit_after[..k].iter().any(|x| &x.op == name) {
            Some("an earlier implicit_after entry")
        } else {
            None
        };
        if let Some(part) = part {
            return Err(Error::Config(format!(
                "{what}: the operator is also {part}"
            )));
        }
        let op = pb.operator(name).ok_or_else(|| {
            Error::Config(format!("{what}: no operator named {name:?} in {}", pb.name))
        })?;
        let after_dofs = &fast[fi].dofs;
        let writes = op.writes();
        if let Some(j) = writes.iter().find(|j| after_dofs.binary_search(j).is_err()) {
            return Err(Error::Config(format!(
                "{what}: the operator writes DOF {j} ({:?}), which {:?} does not write; it may write only states of the fast operator it follows",
                pb.variables[*j], e.after
            )));
        }
        let mut reform = Vec::new();
        for v in &e.reform {
            for j in variable_dofs(pb, v)? {
                if after_dofs.binary_search(&j).is_err() {
                    return Err(Error::Config(format!(
                        "{what}: reform names {v:?}, which {:?} does not write",
                        e.after
                    )));
                }
                if writes.binary_search(&j).is_ok() {
                    return Err(Error::Config(format!(
                        "{what}: reform names {v:?}, which the operator itself writes"
                    )));
                }
                reform.push(j);
            }
        }
        reform.sort_unstable();
        reform.dedup();
        let mut v = json!({"leaf": name, "alg": "BackwardEuler", "dt": "step"});
        if let Some(bindings) = se.implicit_after_bind_dt.get(name) {
            v["bind_dt"] = json!(bindings);
        }
        let leaf = build_leaf(v, &format!("{id}.implicit_after.{name}"))?;
        implicit_after.push(crate::split::ImplicitAfterSpec {
            after: fi,
            leaf,
            reform,
            theta: fast_theta[fi],
        });
    }
    let mut slow_only: Vec<usize> = slow
        .dofs
        .iter()
        .chain(scalar.iter().flat_map(|l| l.dofs.iter()))
        .chain(frozen_first.iter().flat_map(|l| l.dofs.iter()))
        .copied()
        .filter(|j| !fast_dofs.contains(j))
        .collect();
    slow_only.sort_unstable();
    slow_only.dedup();
    let fast_ops = fast
        .iter()
        .chain(implicit_after.iter().map(|e| &e.leaf))
        .flat_map(|f| &f.ops);
    let holders = fast_ops.filter(|op| op.holds());
    let holds_any = holders.clone().next().is_some();
    if !hold_first.is_empty() {
        let mut inputs = BTreeSet::new();
        for op in holders {
            let names = op.hold_first_inputs().ok_or_else(|| {
                Error::Config(format!(
                    "split_explicit {id}: operator {} has held inputs but does not support hold_first",
                    op.name()
                ))
            })?;
            inputs.extend(names.iter());
        }
        if let Some(o) = hold_first.iter().find(|o| !inputs.contains(o)) {
            return Err(Error::Config(format!(
                "split_explicit {id}: hold_first names {o:?}, which no fast operator holds"
            )));
        }
    }
    Ok(crate::split::SplitSpec {
        id: id.to_string(),
        slow,
        fast,
        scalar,
        scalar_last,
        finish_last,
        frozen_first,
        implicit_after,
        scalar_binds,
        finish_binds,
        stage_maps,
        slow_only,
        substeps: se.substeps,
        stage_jacobian: se.stage_jacobian,
        next_group: std::sync::atomic::AtomicU64::new(1),
        holds_any,
        work: Default::default(),
    })
}

/// What [`scope_plan`] reads from a leaf being built.
struct ScopeInputs<'a, T: Scalar> {
    ops: &'a [Arc<dyn crate::operator::Operator<T>>],
    dofs: &'a [usize],
    cells: Structure,
    dense: bool,
    static_pattern: &'a Option<Arc<StaticBlockPattern>>,
    alg: &'a str,
    method: &'a LeafMethod,
    ros_end_value: bool,
    dt_mode: DtMode,
    tol: &'a Tolerances,
    controller: &'a Option<Controller>,
    dt0: Option<f64>,
    dtmin: f64,
    dtmax: Option<f64>,
    maxiters: Option<u64>,
    domain: &'a Option<DomainSpec>,
    imex_implicit: &'a [bool],
    binds: &'a [(usize, BindKind)],
    needs: Needs,
}

/// A leaf's `dt_scope` `cell` or `shard` (spec/partitioning.md §2): the
/// plan of its units, or `None` for `global`. The leaf's partition gives
/// its shards, lane capacity and re-sharding (§10).
fn scope_plan<T: Scalar>(
    l: &LeafNode,
    id: &str,
    x: &ScopeInputs<'_, T>,
) -> Result<Option<Arc<crate::scope::ScopePlan<T>>>, Error> {
    use crate::scope::{ScopeKind, ScopePlan, Template, UnitSource};
    let scope = l.control.as_ref().and_then(|c| c.dt_scope.as_deref());
    let part = l.partition.as_ref();
    let num = |k: &str| {
        part.and_then(|p| p.get(k))
            .and_then(serde_json::Value::as_u64)
    };
    let reshard = part
        .and_then(|p| p.get("reshard"))
        .filter(|r| r.as_str() != Some("none"))
        .map(|r| {
            r.get("every")
                .and_then(serde_json::Value::as_u64)
                .filter(|&k| k >= 1)
                .ok_or_else(|| Error::Config(format!("leaf {id}: partition.reshard {r}")))
        })
        .transpose()?;
    let kind = match scope {
        Some("cell") => ScopeKind::Cell,
        Some("shard") => ScopeKind::Shard,
        _ => {
            if reshard.is_some() {
                return Err(Error::Config(format!(
                    "leaf {id}: partition.reshard needs dt_scope \"shard\" (spec/partitioning.md §6.2)"
                )));
            }
            return Ok(None);
        }
    };
    if reshard.is_some() && kind != ScopeKind::Shard {
        return Err(Error::Config(format!(
            "leaf {id}: partition.reshard needs dt_scope \"shard\" (spec/partitioning.md §6.2)"
        )));
    }
    // Lanes evaluate cells apart, so every operator must read nothing at
    // another cell (pointwise locality), not only keep its Jacobian inside
    // a cell (its coupling, which block_diagonal storage reads; D224).
    let pointwise = x
        .ops
        .iter()
        .all(|o| o.locality_class().is_none_or(|c| c == "pointwise"));
    let (Structure::BlockDiagonal { ncells, n }, true) = (x.cells, pointwise) else {
        return Err(Error::Config(format!(
            "leaf {id}: dt_scope {scope:?} needs a leaf of pointwise operators over cells \
             (block_diagonal storage; spec/partitioning.md §2.1)"
        )));
    };
    if x.needs.adjoint && kind == ScopeKind::Cell {
        return Err(Error::Unimplemented(format!(
            "leaf {id}: the adjoint of a dt_scope \"cell\" leaf is not implemented; dt_scope \"shard\" and \"global\" have one (spec/partitioning.md §11)"
        )));
    }
    if x.binds.iter().any(|b| b.1 == BindKind::Leaf) {
        return Err(Error::Config(format!(
            "leaf {id}: dt_scope {scope:?} with a bind_dt \"leaf\" parameter (spec/partitioning.md §2.1)"
        )));
    }
    // Per-species tolerances and domain: equal over a species' cells.
    // A named one's entries (`named`) are set per cell at each invocation.
    let mut abstol = Vec::with_capacity(n);
    for i in 0..n {
        let a = x.tol.abstol[i * ncells];
        if (0..ncells).any(|c| x.tol.abstol[i * ncells + c].to_bits() != a.to_bits()) {
            return Err(Error::Config(format!(
                "leaf {id}: dt_scope {scope:?} needs abstol equal over each species' cells"
            )));
        }
        abstol.push(a);
    }
    let domain = match x.domain {
        None => None,
        Some(d) => {
            let mut species = Vec::new();
            for i in 0..n {
                let listed = (0..ncells)
                    .filter(|c| d.dofs.binary_search(&(i * ncells + c)).is_ok())
                    .count();
                if listed == ncells {
                    species.push(i);
                } else if listed != 0 {
                    return Err(Error::Config(format!(
                        "leaf {id}: dt_scope {scope:?} needs domain.nonnegative to list whole species"
                    )));
                }
            }
            Some((species, d.clip, d.check_stages))
        }
    };
    let nshards = num("shards").unwrap_or(1) as usize;
    // Under `cell` the lanes are a lane pool's (spec/partitioning.md §3.2;
    // 8 when the plan gives none); under `shard` a shard's cells are
    // evaluated `lanes` at a time.
    let capacity = match kind {
        ScopeKind::Cell => num("lanes").map_or(8, |l| l as usize).min(ncells),
        ScopeKind::Shard => {
            let largest = ncells.div_ceil(nshards.max(1));
            num("lanes").map_or(largest, |l| l as usize).min(largest)
        }
    }
    .max(1);
    let species: Vec<usize> = (0..n).map(|i| x.dofs[i * ncells]).collect();
    let mut sources = Vec::with_capacity(x.ops.len());
    for o in x.ops {
        let planned = o
            .as_any()
            .and_then(|a| a.downcast_ref::<crate::planned::PlannedOperator>());
        sources.push(match planned {
            Some(p) => UnitSource::Lanes(Arc::new(
                crate::lanes::LaneOps::new(p, &species, capacity, x.needs.adjoint)
                    .map_err(|e| Error::Config(format!("leaf {id}: {e}")))?,
            )),
            None => UnitSource::Whole,
        });
    }
    let template = Template {
        alg: x.alg.to_string(),
        method: x.method.clone(),
        ros_end_value: x.ros_end_value,
        dt_mode: x.dt_mode,
        abstol,
        // D213: a species is a state, so its cells are all left out or none.
        skip: if x.tol.skip.is_empty() {
            Vec::new()
        } else {
            (0..n).map(|i| x.tol.skip[i * ncells]).collect()
        },
        reltol: x.tol.reltol,
        controller: x.controller.clone(),
        dt0: x.dt0,
        dtmin: x.dtmin,
        dtmax: x.dtmax,
        maxiters: x.maxiters,
        domain,
        imex_implicit: x.imex_implicit.to_vec(),
        dense: x.dense,
        static_pattern: x.static_pattern.clone(),
        ops: x.ops.to_vec(),
        sources,
    };
    Ok(Some(Arc::new(ScopePlan::new(
        kind,
        ncells,
        n,
        nshards,
        reshard.map(|k| k as usize),
        capacity,
        template,
    ))))
}

/// The structure of a leaf's state vector (operator-interface.md §2, §8.3)
/// from its operators' common structure over the model state of `n_model`
/// DOFs. A leaf that writes every DOF has the operators' structure. One that
/// writes whole species of a `block_diagonal` structure (every cell of each)
/// is `block_diagonal` over its own species: its state vector, the model
/// state at `dofs` in ascending order, is species-major with the same cells,
/// and `n` is the number of its species. Any other is `dense`.
pub(crate) fn leaf_structure(model: Structure, dofs: &[usize], n_model: usize) -> Structure {
    if dofs.len() == n_model {
        return model;
    }
    match model {
        Structure::BlockDiagonal { ncells, .. }
            if dofs.len().is_multiple_of(ncells)
                && dofs.chunks(ncells).all(|s| {
                    s[0].is_multiple_of(ncells) && s.iter().enumerate().all(|(c, &j)| j == s[0] + c)
                }) =>
        {
            Structure::BlockDiagonal {
                ncells,
                n: dofs.len() / ncells,
            }
        }
        _ => Structure::Dense,
    }
}

pub(crate) fn has_w_matrix(family: Family, theta: Option<f64>) -> bool {
    family != Family::ExplicitRk && !(family == Family::Theta && theta == Some(0.0))
}

/// Operator lists shared by plan preparation and leaf validation.
pub(crate) fn imex_parts(
    v: Option<&serde_json::Value>,
    id: &str,
) -> Result<(Vec<String>, Option<Vec<String>>), Error> {
    use serde_json::Value;
    let Some(Value::Object(m)) = v else {
        return Err(Error::Config(format!(
            "leaf {id}: IMEXEuler needs an imex partition (run-config §4.5)"
        )));
    };
    let list = |key: &str| -> Result<Option<Vec<String>>, Error> {
        match m.get(key) {
            None => Ok(None),
            Some(Value::String(s)) => Ok(Some(vec![s.clone()])),
            // An empty explicit part is how a resolved plan writes "every
            // term implicit" (spec/plan.md §7.1).
            Some(Value::Array(a)) if a.is_empty() && key == "implicit" => Err(Error::Config(format!(
                "leaf {id}: imex.implicit is empty (an empty implicit part would make IMEX Euler forward Euler)"
            ))),
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| Error::Config(format!("leaf {id}: imex.{key} entry {x}")))
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Some),
            Some(o) => Err(Error::Config(format!("leaf {id}: imex.{key} {o}"))),
        }
    };
    if let Some(k) = m.keys().find(|k| *k != "explicit" && *k != "implicit") {
        return Err(Error::Config(format!("leaf {id}: imex key {k:?}")));
    }
    // An empty implicit part would make IMEX Euler a forward Euler step.
    let implicit = list("implicit")?.ok_or_else(|| {
        Error::Config(format!(
            "leaf {id}: imex needs a non-empty implicit part (an empty one would be forward Euler)"
        ))
    })?;
    let explicit = list("explicit")?;
    Ok((implicit, explicit))
}

/// IMEX Euler's partition (run-config §4.5): per operator of the leaf, in
/// declared order, whether it is implicit. Entries are operator names;
/// `explicit` omitted means every term not listed as implicit. Every term
/// must land in exactly one part. The toy problems' operators carry no
/// locality, so locality names are not accepted.
fn imex_partition(
    v: Option<&serde_json::Value>,
    names: &[String],
    id: &str,
) -> Result<Vec<bool>, Error> {
    let (implicit, explicit) = imex_parts(v, id)?;
    for nm in implicit.iter().chain(explicit.iter().flatten()) {
        if !names.contains(nm) {
            return Err(Error::Config(format!(
                "leaf {id}: imex names {nm:?}, which is not an operator of the leaf \
                 (locality names need operator localities, which the toy problems do not have)"
            )));
        }
    }
    let mut parts = Vec::with_capacity(names.len());
    for nm in names {
        let imp = implicit.contains(nm);
        let exp = explicit.as_ref().map_or(!imp, |e| e.contains(nm));
        if imp == exp {
            return Err(Error::Config(format!(
                "leaf {id}: operator {nm:?} is in {} part of the imex partition (run-config §8 rule 6)",
                if imp { "both" } else { "neither" }
            )));
        }
        parts.push(imp);
    }
    Ok(parts)
}

/// The `column` storage of a banded leaf (spec/operator-interface.md §4,
/// §8.3, D131, D153, D191) over its state vector `dofs`. Its columns hold
/// the states the leaf's own operators `ops` write: some operator is a
/// column operator over those (`column_variables`), and all of those agree.
/// A state with levels is in the columns' bands, its other axes inside each
/// level; one without is in the columns' borders. The other DOFs of the
/// leaf, which only its frozen operators write (D145), are decoupled. The
/// half-bandwidths are the largest distances below and above the diagonal,
/// in the layout's local indices (level-major, variable-major, or
/// element-major, D230 and D268), of the band entries of the operators
/// the method differentiates inside the bands. Entries
/// from a column row into a decoupled DOF are the couplings.
fn column_structure<T: Scalar>(
    ops: &[Arc<dyn Operator<T>>],
    dofs: &[usize],
    in_w: impl Fn(usize) -> bool,
    id: &str,
) -> Result<(Structure, Arc<ColumnLayout>), Error> {
    let refuse = |why: &str| {
        Error::Config(format!(
            "leaf {id}: linsolve banded needs column storage (operator-interface.md §4, §8.3): {why}"
        ))
    };
    let mut own: Vec<usize> = ops.iter().flat_map(|o| o.writes()).collect();
    own.sort_unstable();
    own.dedup();
    let mut col: Option<ColumnVariables> = None;
    for o in ops {
        if let Some(c) = o.column_variables(&own) {
            match &col {
                None => col = Some(c),
                Some(c0) if *c0 == c => {}
                Some(_) => return Err(refuse("its column operators disagree on the columns")),
            }
        }
    }
    let Some(c) = col else {
        return Err(refuse(
            "no column operator over the states the leaf's own operators write: each must be \
             whole, hold its axis (or a face set of it) at one dimension at most, and have the \
             same horizontal index sets of the same extents, and one must hold the axis",
        ));
    };
    let leaf = |j: usize| dofs.binary_search(&j).ok();
    let vars: Vec<ColumnVar> = c
        .vars
        .iter()
        .map(|var| ColumnVar {
            start: leaf(var.start).expect("a column variable of the leaf"),
            dims: var.dims.clone(),
        })
        .collect();
    let mut entries = Vec::new();
    for (k, o) in ops.iter().enumerate() {
        if !in_w(k) {
            continue;
        }
        for (r, cc) in o.band_entries() {
            if let (Some(lr), Some(lc)) = (leaf(r), leaf(cc)) {
                entries.push((lr, lc));
            }
        }
    }
    let layout = ColumnLayout::new(dofs.len(), c.ncols, &vars, entries).map_err(|e| refuse(&e))?;
    // D131's uniform structure, when the layout is one: no decoupled DOFs
    // and every variable of one shape without other axes.
    let uniform = ops
        .iter()
        .find_map(|o| o.column_over(&own))
        .filter(|u| layout.decoupled().is_empty() && u.n == vars.len());
    let legacy = match uniform {
        Some(u) => Structure::Column {
            ncols: u.ncols,
            n: u.n,
            nv: u.nv,
            stride: u.stride,
            kl: layout.level_major_widths().0,
            ku: layout.level_major_widths().1,
        },
        None => Structure::Dense,
    };
    Ok((legacy, Arc::new(layout)))
}

/// A leaf's `cell_block` storage (spec/operator-interface.md §4, §8.3,
/// D179): every operator whose Jacobian the method forms (`in_w`) has a
/// `structure.block` (its coupling is pointwise, D224), those of `cell_block` class name the
/// same cell axes (and there is at least one), and every state variable of
/// the leaf is whole and holds each cell axis at one dimension, with the
/// same extents. One block per cell (column-major over the cell axes), each
/// holding the leaf's DOFs in that cell in leaf order. Why it has none,
/// otherwise; a band point of those operators that joins two cells is an
/// error of the implementation.
fn cell_block_structure<T: Scalar>(
    ops: &[Arc<dyn Operator<T>>],
    dofs: &[usize],
    in_w: impl Fn(usize) -> bool,
) -> Result<Arc<CellBlockLayout>, String> {
    let mut axes: Option<Vec<String>> = None;
    for (k, o) in ops.iter().enumerate() {
        if !in_w(k) {
            continue;
        }
        match o.cell_axes() {
            None => {
                return Err(format!(
                    "operator {} has no structure.block (its Jacobian couples cells, or the plan gives no block)",
                    o.name()
                ))
            }
            Some(None) => {}
            Some(Some(a)) => match &axes {
                None => axes = Some(a),
                Some(b) if *b == a => {}
                Some(b) => {
                    return Err(format!(
                        "operator {}'s cell axes {a:?} are not {b:?}",
                        o.name()
                    ))
                }
            },
        }
    }
    let axes = axes.ok_or("no operator has a cell_block structure")?;
    let cells = ops
        .iter()
        .enumerate()
        .filter(|&(k, _)| in_w(k))
        .find_map(|(_, o)| o.cells_over(dofs, &axes))
        .ok_or_else(|| {
            format!(
                "a state variable of the leaf is not whole or does not hold each cell axis \
                 {axes:?} at one dimension with the same extents"
            )
        })?;
    let ncells = cells.iter().max().map_or(0, |&c| c + 1);
    let mut blocks = vec![Vec::new(); ncells];
    for (i, &c) in cells.iter().enumerate() {
        blocks[c].push(i);
    }
    blocks.retain(|b| !b.is_empty());
    let layout = CellBlockLayout::new(dofs.len(), blocks)?;
    // Each DOF's place in the leaf, by a table: at a subcycle's group the
    // band points are the whole operator's and most lie outside the leaf.
    let mut place = vec![usize::MAX; dofs.last().map_or(0, |&j| j + 1)];
    for (i, &j) in dofs.iter().enumerate() {
        place[j] = i;
    }
    let leaf = |j: usize| place.get(j).copied().filter(|&i| i != usize::MAX);
    for (k, o) in ops.iter().enumerate() {
        if !in_w(k) {
            continue;
        }
        for (r, c) in o.band_entries() {
            if let (Some(lr), Some(lc)) = (leaf(r), leaf(c)) {
                layout
                    .offset(lr, lc)
                    .map_err(|e| format!("operator {}: {e}", o.name()))?;
            }
        }
    }
    Ok(Arc::new(layout))
}

/// Uniform independent blocks of the Jacobian restricted to this leaf's DOFs.
fn interleaved_blocks(dofs: &[usize], points: &[(usize, usize, usize)]) -> Option<Structure> {
    // With species-major block storage, local DOF i belongs to block i % nblocks.
    // Each row-column difference must be divisible by nblocks, as must the
    // leaf length. Their GCD gives the largest such uniform decomposition.
    let mut nblocks = dofs.len();
    for &(_, row, col) in points {
        if let (Ok(r), Ok(c)) = (dofs.binary_search(&row), dofs.binary_search(&col)) {
            let mut offset = r.abs_diff(c);
            while offset != 0 {
                (nblocks, offset) = (offset, nblocks % offset);
            }
            if nblocks == 1 {
                return None;
            }
        }
    }
    (nblocks > 1).then(|| Structure::BlockDiagonal {
        ncells: nblocks,
        n: dofs.len() / nblocks,
    })
}

/// The leaf's `linsolve` (spec/run-config.md §4.2). Omitted or `"auto"`, it
/// is `block_lu` with pivoting for a `block_diagonal` leaf and `dense_lu`
/// otherwise; `block_lu` pivots unless `pivot` is false. `dense_lu` is
/// accepted on either structure (the leaf then stores its Jacobian dense).
fn linsolve(
    v: Option<&serde_json::Value>,
    structure: Structure,
    id: &str,
    has_w: bool,
) -> Result<LinsolveKind, Error> {
    use serde_json::Value;
    let block = matches!(structure, Structure::BlockDiagonal { .. });
    let kind = match v {
        None => None,
        Some(Value::String(s)) => match s.as_str() {
            "auto" => None,
            "dense_lu" => Some(LinsolveKind::DenseLu),
            "block_lu" => Some(LinsolveKind::BlockLu { pivot: true }),
            "sparse_block_lu" => Some(LinsolveKind::SparseBlockLu),
            "static_block_lu" => Some(LinsolveKind::StaticBlockLu),
            "banded" => Some(LinsolveKind::Banded),
            o => {
                return Err(Error::Unimplemented(format!(
                    "leaf {id}: linsolve {o:?} is not implemented (dense_lu, block_lu, sparse_block_lu, static_block_lu, banded)"
                )))
            }
        },
        Some(Value::Object(m)) if m.len() == 1 => {
            let (k, opts) = m.iter().next().expect("one key");
            match k.as_str() {
                "dense_lu" => match opts {
                    Value::Object(o) if o.is_empty() => Some(LinsolveKind::DenseLu),
                    _ => {
                        return Err(Error::Config(format!(
                            "leaf {id}: dense_lu takes no options, not {opts}"
                        )))
                    }
                },
                "block_lu" => {
                    let Value::Object(opts) = opts else {
                        return Err(Error::Config(format!("leaf {id}: block_lu options {opts}")));
                    };
                    for (key, val) in opts {
                        match (key.as_str(), val) {
                            ("pivot", Value::Bool(_)) => {}
                            ("refine", r) if r.as_u64() == Some(0) => {}
                            ("refine", r) if r.as_u64().is_some() => {
                                return Err(Error::Unimplemented(format!(
                                    "leaf {id}: block_lu.refine needs low-precision factors (M5)"
                                )))
                            }
                            (k, v) => {
                                return Err(Error::Config(format!(
                                    "leaf {id}: block_lu.{k} = {v} (pivot takes a boolean, \
                                     refine a non-negative integer)"
                                )))
                            }
                        }
                    }
                    Some(LinsolveKind::BlockLu {
                        pivot: opts.get("pivot").and_then(Value::as_bool).unwrap_or(true),
                    })
                }
                "sparse_block_lu" => {
                    let Value::Object(opts) = opts else {
                        return Err(Error::Config(format!("leaf {id}: sparse_block_lu options {opts}")));
                    };
                    for (key, val) in opts {
                        match (key.as_str(), val.as_u64()) {
                            ("refine", Some(0)) => {}
                            ("refine", Some(_)) => {
                                return Err(Error::Unimplemented(format!(
                                    "leaf {id}: sparse_block_lu.refine needs low-precision factors (M5)"
                                )))
                            }
                            _ => {
                                return Err(Error::Config(format!(
                                    "leaf {id}: sparse_block_lu.{key} = {val} (refine takes a non-negative integer)"
                                )))
                            }
                        }
                    }
                    Some(LinsolveKind::SparseBlockLu)
                }
                "banded" => match opts {
                    Value::Object(o) if o.is_empty() => Some(LinsolveKind::Banded),
                    _ => {
                        return Err(Error::Config(format!(
                            "leaf {id}: banded takes no options, not {opts}"
                        )))
                    }
                },
                "static_block_lu" => match opts {
                    Value::Object(o) if o.is_empty() => Some(LinsolveKind::StaticBlockLu),
                    _ => {
                        return Err(Error::Config(format!(
                            "leaf {id}: static_block_lu takes no options, not {opts}"
                        )))
                    }
                },
                o => {
                    return Err(Error::Unimplemented(format!(
                        "leaf {id}: linsolve {o:?} is not implemented (dense_lu, block_lu, sparse_block_lu, static_block_lu, banded)"
                    )))
                }
            }
        }
        Some(o) => return Err(Error::Config(format!("leaf {id}: linsolve {o}"))),
    };
    let kind = kind.unwrap_or(if block {
        LinsolveKind::BlockLu { pivot: true }
    } else {
        LinsolveKind::DenseLu
    });
    match (kind, block) {
        (LinsolveKind::BlockLu { .. }, false) => Err(Error::Config(format!(
            "leaf {id}: block_lu needs a block_diagonal leaf (operator-interface.md §2)"
        ))),
        (LinsolveKind::SparseBlockLu, false) => Err(Error::Config(format!(
            "leaf {id}: sparse_block_lu needs block_diagonal or cell_block storage (operator-interface.md §8.3)"
        ))),
        (LinsolveKind::StaticBlockLu, false) if has_w => Err(Error::Config(format!(
            "leaf {id}: static_block_lu needs a block_diagonal leaf (operator-interface.md §8.3, D246)"
        ))),
        _ => Ok(kind),
    }
}

type StaticBlockPatterns =
    BTreeMap<(usize, Vec<usize>, BTreeSet<(usize, usize)>), Arc<StaticBlockPattern>>;

/// `static_block_lu`'s symbolic factorization of a `block_diagonal` leaf
/// over `dofs` (`ncells` blocks of `n` variables) whose Jacobian the
/// operators `ops` form (D246, spec/methods.md §4.2): the entries of a
/// cell's block that their Jacobians can fill, eliminated in the order the
/// plan records for their `structure.block`. Every operator must record
/// one, and each, restricted to the leaf's variables, must be the same and
/// hold every one of them.
fn static_block_pattern<T: Scalar>(
    ops: &[&Arc<dyn crate::operator::Operator<T>>],
    dofs: &[usize],
    ncells: usize,
    n: usize,
    id: &str,
    patterns: &mut StaticBlockPatterns,
) -> Result<Arc<StaticBlockPattern>, Error> {
    let mut order: Option<(Vec<usize>, String)> = None;
    let mut edges = BTreeSet::new();
    for o in ops {
        let Some((oo, oe)) = o
            .as_any()
            .and_then(|a| a.downcast_ref::<crate::planned::PlannedOperator>())
            .and_then(|p| p.static_block(dofs, ncells))
        else {
            return Err(Error::Config(format!(
                "leaf {id}: static_block_lu needs every operator it factors to record a \
                 block_diagonal elimination order (structure.block), and operator {} does not \
                 (spec/methods.md §4.2, D246)",
                o.name()
            )));
        };
        match &order {
            None => order = Some((oo, o.name().to_string())),
            Some((first, name)) if *first != oo => {
                return Err(Error::Config(format!(
                    "leaf {id}: static_block_lu needs one elimination order, and operators \
                     {name} and {} record different orders of the leaf's variables (D246)",
                    o.name()
                )))
            }
            Some(_) => {}
        }
        edges.extend(oe);
    }
    let Some((order, name)) = order else {
        return Err(Error::Config(format!(
            "leaf {id}: static_block_lu with no operator whose Jacobian it factors (D246)"
        )));
    };
    match patterns.entry((n, order, edges)) {
        std::collections::btree_map::Entry::Occupied(e) => Ok(e.get().clone()),
        std::collections::btree_map::Entry::Vacant(e) => {
            let (n, order, edges) = e.key();
            let pattern =
                StaticBlockPattern::new(*n, order, edges.iter().copied()).map_err(|e| {
                    Error::Config(format!(
                        "leaf {id}: static_block_lu: operator {name}'s recorded elimination order \
                     does not cover the leaf's {n} variables: {e} (D246)"
                    ))
                })?;
            Ok(e.insert(Arc::new(pattern)).clone())
        }
    }
}

type ControlParts = (
    Tolerances,
    Option<Arc<crate::abstol::NamedAbstol>>,
    ControllerKind,
    Option<f64>,
    f64,
    Option<f64>,
);

/// Reads `control`. Defaults where the run config omits a key are
/// DiffEqBase's: `reltol = 1e-3`, `abstol = 1e-6`.
/// A leaf's control, its `abstol` over the leaf's DOFs `dofs` (ascending).
fn control<T: Scalar>(
    c: &Control,
    id: &str,
    pb: &ToyProblem<T>,
    dofs: &[usize],
) -> Result<ControlParts, Error> {
    let reltol = c.reltol.unwrap_or(1e-3);
    let (abstol, named) = crate::abstol::resolve(
        c.abstol.as_ref(),
        c.abstol_dims.as_ref(),
        pb,
        dofs,
        &format!("leaf {id}"),
    )?;
    let kind = match c.controller.as_deref() {
        None | Some("auto") | Some("PI") => ControllerKind::PI,
        Some("I") => ControllerKind::I,
        Some("PID") => ControllerKind::PID,
        Some("KPP") => ControllerKind::KPP,
        Some(o) => return Err(Error::Config(format!("leaf {id}: controller {o:?}"))),
    };
    match c.dt_scope.as_deref() {
        None | Some("auto") | Some("global") | Some("cell") | Some("shard") => {}
        Some(o) => return Err(Error::Config(format!("leaf {id}: dt_scope {o:?}"))),
    }
    let dur = |v: &Option<serde_json::Value>| v.as_ref().map(parse_duration).transpose();
    Ok((
        Tolerances::new(abstol, reltol),
        named,
        kind,
        dur(&c.dt0)?,
        dur(&c.dtmin)?.unwrap_or(0.0),
        dur(&c.dtmax)?,
    ))
}

/// What the reverse pass needs from one invocation, recorded during replay.
#[derive(Debug, Clone)]
pub enum AdjRecord<T> {
    /// Shards in invocation order, each with its model cells and local steps.
    Units {
        leaf: usize,
        units: Vec<(Vec<usize>, Vec<StepData<T>>)>,
        background: Vec<T>,
        span: f64,
    },
    Leaf {
        leaf: usize,
        steps: Vec<StepData<T>>,
        /// The model state at the invocation's start, the leaf's constants,
        /// when the leaf advances part of it (operator-interface.md §1).
        background: Option<Vec<T>>,
        /// The invocation's length `t1 − t0`.
        span: f64,
    },
    Map {
        map: usize,
        u_before: Vec<T>,
        t: f64,
        dt: f64,
        mask: Vec<u8>,
    },
    /// A `solve` invocation (spec/adjoint.md §4.6): the model state before
    /// it, its converged unknowns and active set, the recover actions.
    Solve {
        solve: usize,
        u_before: Vec<f64>,
        t: f64,
        z: Vec<f64>,
        active: std::collections::BTreeMap<String, crate::tape::ActiveSet>,
        recover: Vec<String>,
    },
    /// An index-1 DAE's consistent initialization (spec/adjoint.md §5.10):
    /// the model state before it and the initialized unknowns.
    DaeInit {
        leaf: usize,
        u_before: Vec<f64>,
        t: f64,
        z: Vec<f64>,
    },
}

pub(crate) enum CompactAdjRecord<T> {
    Leaf {
        leaf: usize,
        steps: Vec<CompactStepData<T>>,
        background: Option<Vec<T>>,
        span: f64,
    },
    /// An invocation of a `dt_scope: shard` leaf: each shard's steps, in
    /// shard order, over its own state vector.
    Units {
        leaf: usize,
        units: Vec<crate::scope::UnitSteps<T>>,
        background: Vec<T>,
        span: f64,
    },
    Other(AdjRecord<T>),
}

impl<T> CompactAdjRecord<T> {
    fn into_full(self) -> AdjRecord<T> {
        match self {
            Self::Leaf {
                leaf,
                steps,
                background,
                span,
            } => AdjRecord::Leaf {
                leaf,
                steps: steps.into_iter().map(CompactStepData::into_full).collect(),
                background,
                span,
            },
            Self::Units {
                leaf,
                units,
                background,
                span,
            } => AdjRecord::Units {
                leaf,
                units: units
                    .into_iter()
                    .map(|unit| {
                        (
                            unit.cells,
                            unit.steps
                                .into_iter()
                                .map(CompactStepData::into_full)
                                .collect(),
                        )
                    })
                    .collect(),
                background,
                span,
            },
            Self::Other(record) => record,
        }
    }
}

/// Executes the schedule over one macro step.
#[path = "schedule_lockstep.rs"]
mod lockstep;

/// What an independent group run left (D208): merged in
/// group order by [`Exec::groups_parallel`].
struct GroupDone<T> {
    n: Result<usize, Error>,
    /// Values at the group's written DOFs in [`GroupRun::writes`] order.
    values: Vec<T>,
    /// The persistent state of the group's leaves in [`GroupRun::leaves`] order.
    persist: Vec<LeafPersist>,
    tape: Vec<TapeRecord>,
    occ: HashMap<String, usize>,
    rhs_calls: u64,
    integral: f64,
    invocation_failure: Option<InvocationFailure>,
}

/// A group's values at its written DOFs `writes` in the model state `u`,
/// taken out: `u` gets back the subcycle's start state `u0` there, so it
/// is `u0` again when the group wrote nothing else (checked in a debug
/// build).
fn take_own<T: Scalar>(u: &mut [T], writes: &[usize], u0: &[T]) -> Vec<T> {
    let own = writes
        .iter()
        .map(|&j| std::mem::replace(&mut u[j], u0[j]))
        .collect();
    debug_assert!(
        u.iter()
            .zip(u0)
            .all(|(a, b)| a.to_bits_u64() == b.to_bits_u64()),
        "a group wrote outside its written DOFs"
    );
    own
}

/// Places a group's values `own` at its written DOFs `writes` in `u`.
fn put_own<T: Scalar>(u: &mut [T], writes: &[usize], own: &[T]) {
    for (&j, &v) in writes.iter().zip(own) {
        u[j] = v;
    }
}

/// The macro-step parameters, shared with trial snapshots and group
/// scopes once a map has replaced the initial slice.
#[derive(Clone)]
enum ExecParams<'a> {
    Borrowed(&'a [f64]),
    Owned(Arc<Vec<f64>>),
}

impl std::ops::Deref for ExecParams<'_> {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        match self {
            Self::Borrowed(p) => p,
            Self::Owned(p) => p,
        }
    }
}

pub(crate) fn has_array_parameters(names: &[String]) -> bool {
    // Planned array elements follow the scalar parameters in p.
    names.last().is_some_and(|n| n.ends_with(']'))
}

// Full records would copy every field element into every shard step.
fn check_shard_recording<T: Scalar>(
    schedule: &Schedule<T>,
    param_names: &[String],
) -> Result<(), Error> {
    if has_array_parameters(param_names) {
        if let Some(leaf) = schedule.leaves.iter().find(|leaf| leaf.scope.is_some()) {
            return Err(Error::Unimplemented(format!(
                "leaf {}: a dt_scope shard adjoint with gridded parameters is not implemented (spec/partitioning.md §11)", leaf.id
            )));
        }
    }
    Ok(())
}

/// What a group run on its own copy of the state takes from the run of its
/// grouped subcycle ([`ExecSeed::exec`]).
struct ExecSeed<'a, T: Scalar> {
    sched: &'a Schedule<T>,
    problem: &'a ToyProblem<T>,
    initial_defaults: Option<InitialGuesses<'a, T>>,
    p: &'a [f64],
    macro_index: usize,
    macro_dt: f64,
    tight_newton: bool,
    every_last: &'a HashMap<String, f64>,
    t_start: f64,
    min_map_time: f64,
}

impl<'a, T: Scalar> ExecSeed<'a, T> {
    /// A run of one group with its own persistent state `persist`, an empty
    /// tape and no replay, adjoint or sampling; `stop` is the group threads'
    /// first failure and the group's index.
    fn exec<'b>(
        &'b self,
        persist: &'b mut [LeafPersist],
        stop: Option<(&'b std::sync::atomic::AtomicUsize, usize)>,
    ) -> Exec<'b, 'b, T> {
        Exec {
            sched: self.sched,
            problem: self.problem,
            initial_defaults: self.initial_defaults,
            p: ExecParams::Borrowed(self.p),
            macro_index: self.macro_index,
            macro_dt: self.macro_dt,
            persist,
            persist_start: 0,
            replay: None,
            tape_out: Vec::new(),
            adj: None,
            stops: Vec::new(),
            no_reuse: Vec::new(),
            stop_states: Vec::new(),
            sample: None,
            rhs_calls: 0,
            integral: 0.0,
            occ: HashMap::new(),
            tight_newton: self.tight_newton,
            every_last: self.every_last.clone(),
            t_start: self.t_start,
            min_map_time: self.min_map_time,
            stop,
            invocation_failure: None,
            started: None,
        }
    }
}

/// The guesses a run's solves start from: the state it starts with, or its
/// values at the solves' unknowns alone.
#[derive(Clone, Copy)]
pub(crate) enum InitialGuesses<'a, T> {
    Whole(&'a [T]),
    /// Per element of the state its place in the values, which every run of a
    /// plan shares, and the values ([`Schedule::unknowns`]).
    At(&'a [u32], &'a [T]),
}

impl<T: Scalar> InitialGuesses<'_, T> {
    fn at(&self, j: usize) -> f64 {
        match self {
            Self::Whole(u) => u[j].to_f64(),
            Self::At(places, values) => values[places[j] as usize].to_f64(),
        }
    }
}

/// What a sequence's child leaves from its entry ([`Exec::enter_child`]).
#[derive(Default)]
struct ChildEntry {
    /// The entry values its increment is taken from.
    before: Vec<f64>,
    /// The parameters with the increments it reads.
    params: Option<Vec<f64>>,
}

/// What a solve node solves with ([`Exec::solve_at`]).
struct SolveAt<'b, T: Scalar> {
    r: &'b SolveResidual<'b, T>,
    warm: &'b [f64],
    initial: &'b [f64],
}

struct Exec<'a, 's, T: Scalar> {
    /// The solve of the next node, when the direct driver has begun it.
    started: Option<SolveStart>,
    sched: &'a Schedule<T>,
    problem: &'a ToyProblem<T>,
    /// The revised initial state used as the default for algebraic solves
    /// in a resident run.
    initial_defaults: Option<InitialGuesses<'a, T>>,
    /// The parameters, owned once a map with parameter targets has run in
    /// this macro step (D146).
    p: ExecParams<'a>,
    macro_index: usize,
    macro_dt: f64,
    persist: &'a mut [LeafPersist],
    /// The schedule index of the first entry when a node lane holds a group slice.
    persist_start: usize,
    replay: Option<&'a HashMap<&'a str, &'a TapeRecord>>,
    tape_out: Vec<TapeRecord>,
    adj: Option<Vec<CompactAdjRecord<T>>>,
    /// Output times strictly inside this macro step, for a root leaf.
    stops: Vec<f64>,
    /// The forcing refresh times among `stops`: a root leaf's step that
    /// ends at one does not reuse its last stage (operator-interface.md
    /// §8.4.1).
    no_reuse: Vec<f64>,
    stop_states: Vec<(f64, Vec<T>)>,
    sample: Option<&'s mut crate::leaf::StopSample<'s, T>>,
    rhs_calls: u64,
    /// The integral term's increment over this macro step (D26).
    integral: f64,
    occ: HashMap<String, usize>,
    invocation_failure: Option<InvocationFailure>,
    /// Converge implicit stages to roundoff (spec/adjoint.md §7.2).
    tight_newton: bool,
    /// The end of each `every` node's last firing, by id (§4.9), and the
    /// run's start, the end of none.
    every_last: HashMap<String, f64>,
    t_start: f64,
    /// Maps in an `every` child see the state at the current firing.
    min_map_time: f64,
    /// A group run on a thread (D208): the lowest index of a group that
    /// failed, shared by the threads, and this group's index. A group after
    /// a failed one stops at its next substep: its result is never merged.
    stop: Option<(&'a std::sync::atomic::AtomicUsize, usize)>,
}

/// A run error's invocation path and local group occurrence. Its byte range
/// identifies the path without touching other paths in the diagnostics.
struct InvocationFailure {
    id: String,
    occurrence: usize,
    path: std::ops::Range<usize>,
}

impl InvocationFailure {
    fn new(
        id: &str,
        occurrence: usize,
        path: &str,
        mut before: String,
        after: &str,
    ) -> (Error, Self) {
        let start = before.len();
        before.push_str(path);
        let end = before.len();
        before.push_str(after);
        (
            Error::Run(before),
            Self {
                id: id.to_owned(),
                occurrence,
                path: start..end,
            },
        )
    }

    fn renumber(self, error: &mut Error, macro_index: usize, base: &HashMap<String, usize>) {
        if let Error::Run(message) = error {
            let occurrence = self.occurrence + base.get(&self.id).copied().unwrap_or_default();
            message.replace_range(
                self.path,
                &invocation_path(macro_index, &self.id, occurrence),
            );
        }
    }
}

/// Starts every worker before any lane joins the evaluation rendezvous.
fn run_pooled_group_batch(
    batch: &[usize],
    permits: &Arc<crate::lanes::Permits>,
    profile: Option<&crate::profile::Context>,
    params: &crate::planned::ParamContext,
    run_one: &(impl Fn(usize) + Sync),
    #[cfg(test)] fail_spawn: Option<usize>,
) -> std::io::Result<()> {
    let start = std::sync::RwLock::new(false);
    // D260: the lanes run in the `std::thread::scope` below, which ends
    // before this function returns, so inside the caller's parameter scopes.
    let batcher = Arc::new(crate::lanes::Batcher::with_permits(
        batch.len(),
        Arc::clone(permits),
    ));
    std::thread::scope(|scope| {
        let mut ready = start.write().expect("batch startup gate");
        for (lane, &group) in batch.iter().enumerate() {
            #[cfg(test)]
            if fail_spawn == Some(lane) {
                return Err(std::io::Error::other("injected pooled lane spawn failure"));
            }
            let batcher = Arc::clone(&batcher);
            let params = params.clone();
            let start = &start;
            crate::count_thread_start();
            std::thread::Builder::new().spawn_scoped(scope, move || {
                // A failed spawn drops the lock with `ready` still false.
                let ready = *start
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if ready {
                    // Leaving the lane can serve another group's pending evaluation.
                    let _profile = crate::profile::enter(profile.cloned());
                    let _params = params.enter();
                    let _lane = crate::lanes::CellBatchLane::enter(batcher, lane);
                    run_one(group);
                }
            })?;
        }
        *ready = true;
        Ok(())
    })
}

pub(crate) fn fixed_parameters<T: Scalar>(
    problem: &ToyProblem<T>,
) -> impl Iterator<Item = (&str, &[(usize, f64, String)])> {
    problem
        .operators
        .iter()
        .map(|op| (op.name(), op.fixed_parameters()))
        .chain(
            problem
                .maps
                .iter()
                .map(|op| (op.name(), op.fixed_parameters())),
        )
        .chain(
            problem
                .limits
                .iter()
                .chain(&problem.abstols)
                .map(|(name, limit)| (name.as_str(), limit.fixed_parameters())),
        )
}

/// Refuse changes to the immutable values baked into a document's build.
pub(crate) fn check_fixed_parameters<T: Scalar>(
    problem: &ToyProblem<T>,
    p: &[f64],
) -> Result<(), Error> {
    for (operator, parameters) in fixed_parameters(problem) {
        for (i, built, why) in parameters {
            let name = &problem.param_names[*i];
            let Some(&given) = p.get(*i) else {
                return Err(Error::Config(format!(
                    "missing fixed parameter {name} (D229)"
                )));
            };
            if given.to_bits() != built.to_bits() {
                return Err(Error::Config(format!(
                    "the parameter {name} is {given}, and the documents for {operator} were built with {built}: {why}; plan a model whose default is {given} instead (D229)",
                )));
            }
        }
    }
    Ok(())
}

/// What one macro step produced.
#[derive(Debug, Clone)]
pub struct MacroOut<T> {
    /// The tape records of its invocations, in execution order.
    pub records: Vec<TapeRecord>,
    /// The states at interior output times.
    pub stop_states: Vec<(f64, Vec<T>)>,
    pub rhs_calls: u64,
    /// The increment of the integrated auxiliary state `q` (spec/adjoint.md §2.1).
    pub integral: f64,
    /// Under `step.after` (D138), the macro step's end and its reason.
    pub lead_step: Option<(f64, String)>,
    /// The parameters at its end, when a map with parameter targets changed
    /// them (D146).
    pub p: Option<Vec<f64>>,
}

/// The first pair's size from its estimate `h` (spec/methods.md §18.3,
/// D211): `h`, or `hmax` when `[a, a + h]` has no representable midpoint
/// strictly inside it (a NaN or infinite `h`, or one of about one machine
/// epsilon of `a`, which a NaN in the estimate's first evaluation gives).
pub fn first_pair_size(a: f64, h: f64, hmax: f64) -> f64 {
    let b = a + h;
    let mid = a + (b - a) / 2.0;
    if a < mid && mid < b {
        h
    } else {
        hmax
    }
}

/// A record a group made with occurrence numbers from 0 (`local`, its
/// counts) gets the occurrence it has when the groups run one after
/// another: the count `base` the groups before it reached, plus its own.
fn renumber_path(
    r: &mut TapeRecord,
    macro_index: usize,
    local: &HashMap<String, usize>,
    base: &HashMap<String, usize>,
) {
    let path = match r {
        TapeRecord::Leaf { path, .. }
        | TapeRecord::Subcycle { path, .. }
        | TapeRecord::Map { path, .. }
        | TapeRecord::Macro { path, .. }
        | TapeRecord::Solve { path, .. } => path,
    };
    let prefix = format!("{macro_index}/");
    let Some(rest) = path.strip_prefix(&prefix) else {
        return;
    };
    let (id, k) = if local.contains_key(rest) {
        (rest.to_string(), 0)
    } else {
        match rest.rsplit_once('#') {
            Some((id, k)) if local.contains_key(id) => match k.parse::<usize>() {
                Ok(k) => (id.to_string(), k),
                Err(_) => return,
            },
            _ => return,
        }
    };
    let b = base.get(&id).copied().unwrap_or(0);
    *path = invocation_path(macro_index, &id, b + k);
}

/// Whether `path` is an [`invocation_path`] of the node `id`.
fn names_leaf(path: &str, id: &str) -> bool {
    path.split_once('/')
        .and_then(|(_, rest)| rest.strip_prefix(id))
        .is_some_and(|k| k.is_empty() || k.starts_with('#'))
}

fn invocation_path(macro_index: usize, id: &str, occurrence: usize) -> String {
    if occurrence == 0 {
        format!("{macro_index}/{id}")
    } else {
        format!("{macro_index}/{id}#{occurrence}")
    }
}

impl<'a, T: Scalar> Exec<'a, '_, T> {
    fn group_done(
        self,
        n: Result<usize, Error>,
        values: Vec<T>,
        persist: Vec<LeafPersist>,
    ) -> GroupDone<T> {
        GroupDone {
            n,
            values,
            persist,
            tape: self.tape_out,
            occ: self.occ,
            rhs_calls: self.rhs_calls,
            integral: self.integral,
            invocation_failure: self.invocation_failure,
        }
    }

    /// Runs `run` on solve `idx`'s residual at the state `u`, its warm start
    /// and its initial guess; the state is afterwards as before. With
    /// `in_place` the solve works on the model state itself.
    fn solve_at<R>(
        &self,
        idx: usize,
        u: &mut [T],
        t0: f64,
        in_place: bool,
        run: impl FnOnce(SolveAt<'_, T>) -> R,
    ) -> R {
        let s = &self.sched.solves[idx];
        let initial = self.solve_initial(&s.info.dofs, &s.initial);
        let warm_start;
        let warm = if s.warm_initial {
            Cow::Borrowed(initial.as_ref())
        } else {
            warm_start = s
                .entries
                .start_values(s.info.dofs.iter().map(|&j| u[j].to_f64()));
            Cow::Borrowed(&warm_start[..])
        };
        // D217: on the run's threads, outside any cell
        // scope of a subcycle's group.
        let threads = self
            .sched
            .group_threads
            .load(std::sync::atomic::Ordering::Relaxed);
        let team = s
            .team
            .as_ref()
            .filter(|_| threads > 1 && !crate::planned::in_cell_scope())
            .map(|team| crate::algebraic::Team { team, threads });
        let uf: Vec<f64> = if in_place {
            Vec::new()
        } else {
            u.iter().map(|x| x.to_f64()).collect()
        };
        let in_place =
            in_place.then(|| InPlace::new(&mut *u, &s.info.dofs, &self.sched.solve_outputs));
        let r = SolveResidual {
            ops: &s.ops,
            dofs: &s.info.dofs,
            u: match &in_place {
                Some(at) => SolveState::InPlace(at),
                None => SolveState::Values(&uf),
            },
            t: t0,
            team,
        };
        let o = run(SolveAt {
            r: &r,
            warm: &warm,
            initial: &initial,
        });
        if let Some(at) = &in_place {
            at.restore();
        }
        o
    }

    /// Begins the solve node `idx` for the lanes' relaxation kernel
    /// ([`crate::algebraic::start_solve`]).
    fn start_solve(&self, idx: usize, u: &mut [T], t0: f64, p: &[f64]) -> SolveStart {
        let s = &self.sched.solves[idx];
        // The kernel takes solves on the state itself.
        self.solve_at(idx, u, t0, true, |a| {
            crate::algebraic::start_solve(
                a.r,
                Some(&s.entries),
                &s.info,
                p,
                &s.pnames,
                &s.method,
                a.warm,
                a.initial,
                &s.id,
            )
        })
    }

    /// Whether the passes of solve `idx` over a whole column are made in
    /// shared calls, one lane per cell: a relaxation's, on one thread, under
    /// the direct driver. The value is the driver's `compact`.
    fn solve_shares_calls(&self, idx: usize) -> Option<bool> {
        let s = &self.sched.solves[idx];
        let alone = self.sched.group_threads.load(Ordering::Relaxed) > 1
            || self.adj.is_some()
            || self.sample.is_some()
            || self.replay.is_some();
        if alone || s.method.relax.is_none() || s.info.relax_cells.is_none() {
            return None;
        }
        let rounds = NodeRounds::from(self.sched.group_nodes.load(Ordering::Relaxed));
        match rounds.lockstep()? {
            lockstep::Lockstep::Direct { compact } => Some(compact),
            _ => None,
        }
    }

    /// Solve `idx` of a column that runs by itself, up to the end of its
    /// passes ([`solves_of_columns`] for several columns). `None` where its
    /// passes share no calls, and in a group, whose driver makes them.
    fn solve_in_lanes(
        &self,
        idx: usize,
        u: &mut [T],
        t0: f64,
        p: &[f64],
    ) -> Result<Option<SolveStart>, Error> {
        if crate::planned::in_cell_scope() {
            return Ok(None);
        }
        let Some(compact) = self.solve_shares_calls(idx) else {
            return Ok(None);
        };
        let mut started = self.start_solve(idx, u, t0, p);
        if let Some(job) = started.job() {
            let batch = (!compact).then(|| self.solve_cells(idx));
            crate::algebraic::relax_lanes(&mut [job], batch);
            if let Some(e) = job.broken() {
                return Err(Error::Run(e.to_string()));
            }
        }
        Ok(Some(started))
    }

    /// How many cells the passes of the relaxation `idx` go over.
    fn solve_cells(&self, idx: usize) -> usize {
        let cells = self.sched.solves[idx].info.relax_cells.as_ref();
        cells.expect("checked by solve_shares_calls").0.n_cells()
    }

    fn path(&mut self, id: &str) -> String {
        let occurrence = self.occ.entry(id.to_string()).or_insert(0);
        let path = invocation_path(self.macro_index, id, *occurrence);
        *occurrence += 1;
        path
    }

    fn invocation_error(&mut self, id: &str, path: &str, before: String, after: &str) -> Error {
        let occurrence = self.occ[id] - 1;
        let (error, invocation_failure) =
            InvocationFailure::new(id, occurrence, path, before, after);
        if self.stop.is_some() {
            self.invocation_failure = Some(invocation_failure);
        }
        error
    }

    fn recorded(&self, path: &str) -> Result<Option<&'a TapeRecord>, Error> {
        let replay: Option<&'a HashMap<&'a str, &'a TapeRecord>> = self.replay;
        match replay {
            None => Ok(None),
            Some(ix) => ix
                .get(path)
                .copied()
                .map(Some)
                .ok_or_else(|| Error::Run(format!("replay: no tape record for {path}"))),
        }
    }

    /// Under replay, the subcycle record at `path` must be this
    /// invocation's, with the same number of substeps `n` (spec/tape.md §3).
    fn check_subcycle(
        &self,
        path: &str,
        t0: f64,
        delta: f64,
        n: usize,
        whose: &str,
    ) -> Result<(), Error> {
        match self.recorded(path)? {
            None => Ok(()),
            Some(TapeRecord::Subcycle { t, dt, n: nrec, .. }) => {
                if t.to_bits() != t0.to_bits() || dt.to_bits() != delta.to_bits() {
                    return Err(Error::Run(format!(
                        "replay: {path} was recorded at t = {t:?}, dt = {dt:?}, invoked at t = {t0:?}, dt = {delta:?}"
                    )));
                }
                if *nrec != n {
                    return Err(Error::Run(format!(
                        "replay: subcycle {path}: tape has {nrec} substeps, {whose} {n}"
                    )));
                }
                Ok(())
            }
            Some(_) => Err(Error::Run(format!(
                "replay: {path} is not a subcycle record"
            ))),
        }
    }

    /// Advance a range of children, retaining only the requested increments.
    /// The root's step.after prefix and suffix share the same history.
    #[allow(clippy::too_many_arguments)]
    fn exec_sequence(
        &mut self,
        children: &[SNode],
        increments: Option<&SequenceIncrements>,
        range: std::ops::Range<usize>,
        history: &mut Vec<Vec<f64>>,
        u: &mut [T],
        t0: f64,
        t1: f64,
    ) -> Result<(), Error> {
        for i in range {
            self.exec_child(children, increments, i, history, u, t0, t1)?;
        }
        Ok(())
    }

    /// Child `i` of a sequence ([`Exec::exec_sequence`]), with its
    /// increment captured into `history` when the sequence keeps any.
    #[allow(clippy::too_many_arguments)]
    fn exec_child(
        &mut self,
        children: &[SNode],
        increments: Option<&SequenceIncrements>,
        i: usize,
        history: &mut Vec<Vec<f64>>,
        u: &mut [T],
        t0: f64,
        t1: f64,
    ) -> Result<(), Error> {
        let entry = self.enter_child(children, increments, i, history, u, t0)?;
        let r = self.exec_node(&children[i], u, t0, t1, false, entry.params.as_deref());
        self.leave_child(children, increments, i, history, u, entry, r)
    }

    /// What comes before child `i` of a sequence: the spans that open at its
    /// entry (spec/plan.md §6.14, D262), unless their limits evaluated them at
    /// this state, and the values its increment is taken from.
    fn enter_child(
        &self,
        children: &[SNode],
        increments: Option<&SequenceIncrements>,
        i: usize,
        history: &[Vec<f64>],
        u: &[T],
        t0: f64,
    ) -> Result<ChildEntry, Error> {
        let handed = &self.sched.handed;
        for &k in handed.enter.get(children[i].id()).into_iter().flatten() {
            if !crate::handed::take_pre(k) {
                handed
                    .open_at(k, &|j| u[j].to_f64(), &self.p, t0, false)
                    .map_err(Error::Run)?;
            }
        }
        let Some(inc) = increments else {
            return Ok(ChildEntry::default());
        };
        Ok(ChildEntry {
            before: inc.capture[i].iter().map(|&j| u[j].to_f64()).collect(),
            params: (!inc.read[i].is_empty()).then(|| {
                let mut p = self.p.to_vec();
                for &(param, source, slot) in &inc.read[i] {
                    // History ends just before i and starts at the piece boundary.
                    let start = i - history.len();
                    p[param] = history[source - start][slot];
                }
                p
            }),
        })
    }

    /// What comes after child `i` of a sequence, which ended with `r`: its
    /// increment, and the spans it closes, or, when it failed, those it lies
    /// in.
    #[allow(clippy::too_many_arguments)]
    fn leave_child(
        &self,
        children: &[SNode],
        increments: Option<&SequenceIncrements>,
        i: usize,
        history: &mut Vec<Vec<f64>>,
        u: &[T],
        entry: ChildEntry,
        r: Result<(), Error>,
    ) -> Result<(), Error> {
        if let (Some(inc), true) = (increments, r.is_ok()) {
            let ends = inc.capture[i].iter().map(|&j| u[j].to_f64());
            history.push(ends.zip(entry.before).map(|(a, b)| a - b).collect());
        }
        let handed = &self.sched.handed;
        if !handed.runs.is_empty() {
            crate::handed::ran();
            let id = children[i].id();
            let done = if r.is_ok() {
                handed.leave.get(id)
            } else {
                handed.member.get(id)
            };
            for &k in done.into_iter().flatten() {
                crate::handed::close(k);
            }
        }
        r
    }

    /// Before the limits of a subcycle whose child is `child` (with `after`
    /// leading children): the spans that open at the entry of the child
    /// the limits are evaluated before, evaluated at `u` (spec/plan.md
    /// §6.14), so the limit documents among their readers read them.
    pub(super) fn handed_before_limits(
        &self,
        child: &SNode,
        after: usize,
        u: &[T],
        t: f64,
    ) -> Result<(), Error> {
        let handed = &self.sched.handed;
        if handed.runs.is_empty() {
            return Ok(());
        }
        let SNode::Sequence { children, .. } = child else {
            return Ok(());
        };
        let Some(c) = children.get(after) else {
            return Ok(());
        };
        for &k in handed.enter.get(c.id()).into_iter().flatten() {
            handed
                .open_at(k, &|j| u[j].to_f64(), &self.p, t, true)
                .map_err(Error::Run)?;
        }
        Ok(())
    }

    /// A grouped subcycle's leading solves (`after`, D182) at `a`: the
    /// first `after` children of its sequence over `[a, a]`. Returns the
    /// sequence's increment history.
    fn lead(
        &mut self,
        child: &SNode,
        after: usize,
        u: &mut [T],
        a: f64,
    ) -> Result<Vec<Vec<f64>>, Error> {
        let mut history = Vec::new();
        if after > 0 {
            let SNode::Sequence {
                children,
                increments,
                ..
            } = child
            else {
                unreachable!("a subcycle's after needs a sequence child");
            };
            self.exec_sequence(
                children,
                increments.as_ref(),
                0..after,
                &mut history,
                u,
                a,
                a,
            )?;
        }
        Ok(history)
    }

    /// The rest of a substep over `[a, b]`: the children after the leading
    /// solves, or the whole child without `after`.
    #[allow(clippy::too_many_arguments)]
    fn rest(
        &mut self,
        child: &SNode,
        after: usize,
        history: &mut Vec<Vec<f64>>,
        u: &mut [T],
        a: f64,
        b: f64,
    ) -> Result<(), Error> {
        if after == 0 {
            return self.exec(child, u, a, b, false);
        }
        let SNode::Sequence {
            children,
            increments,
            ..
        } = child
        else {
            unreachable!("a subcycle's after needs a sequence child");
        };
        self.exec_sequence(
            children,
            increments.as_ref(),
            after..children.len(),
            history,
            u,
            a,
            b,
        )
    }

    /// The leading nodes' records `tape_out[r]`, solves' and maps', get
    /// the substep's length (D182, D196).
    fn stamp_solves(&mut self, r: std::ops::Range<usize>, dt: f64) {
        stamp_lead(&mut self.tape_out[r], dt);
    }

    /// Group `g`'s substeps under limits (spec/methods.md §18.2): each runs
    /// the group's leading solves, takes its size from the limits at the
    /// group, and runs the rest of the child at the group. Returns the
    /// number of substeps.
    #[allow(clippy::too_many_arguments)]
    fn group_limited(
        &mut self,
        gr: &GroupRun,
        after: usize,
        spec: &LimitSpec,
        g: usize,
        u: &mut [T],
        t0: f64,
        t1: f64,
    ) -> Result<usize, Error> {
        let mut a = t0;
        let mut progress = crate::profile::GroupProgress::new(g);
        let chords = crate::kept_chord::KeptChordScope::enter();
        while a != t1 {
            self.check_stop()?;
            let r0 = self.tape_out.len();
            let mut history = self.lead(&gr.child, after, u, a)?;
            let r1 = self.tape_out.len();
            self.handed_before_limits(&gr.child, after, u, a)?;
            let (h, _, isstop) = spec.step_at(u, &self.p, a, t1, "remaining", g)?;
            let b = if isstop { t1 } else { a + h };
            self.stamp_solves(r0..r1, b - a);
            self.rest(&gr.child, after, &mut history, u, a, b)?;
            chords.accept();
            a = b;
            progress.substeps += 1;
        }
        Ok(progress.substeps)
    }

    /// Group `g`'s substeps under `tolerance` (spec/methods.md §18.3): step
    /// doubling, each pair of half substeps compared with one whole one on
    /// the group's error elements, sized by an I controller of the child's
    /// order (D210; γ 0.9, qmin 0.2, qmax 10) from a first pair estimated
    /// from the child's leaves (D211), and capped by the limits at the
    /// group. Each trial holds the observeds `tolerance.hold` names at
    /// their first values in it (D209). A discarded run leaves no record on
    /// the tape and the persistent state of the group's leaves as it found
    /// it. Returns the number of substeps, two per accepted pair.
    #[allow(clippy::too_many_arguments)]
    fn group_doubling(
        &mut self,
        gr: &GroupRun,
        after: usize,
        spec: Option<&LimitSpec>,
        g: usize,
        tol: &GroupTolerance,
        u: &mut [T],
        t0: f64,
        t1: f64,
    ) -> Result<usize, Error> {
        const GAMMA: f64 = 0.9;
        const QMIN: f64 = 0.2;
        const QMAX: f64 = 10.0;
        #[derive(Clone, Copy)]
        struct LocatedEvent {
            end: f64,
            crossed_size: f64,
            probe_end: Option<f64>,
        }
        let reltol = tol.reltol;
        let expo = 1.0 / (f64::from(tol.order) + 1.0);
        let loc = tol.locate.as_ref().map(|l| {
            let leaves = gr.leaves.iter().map(|&k| &self.sched.leaves[k]);
            let active = ActiveGroupLocate::new(l, leaves);
            let masks = active.masks();
            (active, masks)
        });
        let (loc, masks) = loc.unzip();
        let loc = loc.as_ref();
        let mut masks = masks.unwrap_or_default();
        // The trials run in `u` itself and keep only the group's values,
        // at the DOFs its child writes (every DOF when it may write
        // anywhere): each starts from the trial's start values there, and
        // the rest of `u` is the same in every trial (spec/methods.md
        // §18.5). `at` is a DOF's position among them.
        let all: Vec<usize>;
        let writes: &[usize] = match &gr.writes {
            Some(w) => w,
            None => {
                all = (0..u.len()).collect();
                &all
            }
        };
        let at = |j: usize| writes.binary_search(&j).expect("a written DOF");
        let err_at: Vec<usize> = gr.err.iter().map(|&j| at(j)).collect();
        let skipped_at: Vec<usize> = gr.skipped.iter().map(|&j| at(j)).collect();
        let own = |u: &[T]| -> Vec<T> { writes.iter().map(|&j| u[j]).collect() };
        // D289: what a kept Jacobian's key holds of the state and the
        // parameters. A child that may write anywhere may change them all.
        let reuse_mode = tol.jacobian_reuse_mode();
        let varies = group_varies(reuse_mode, || crate::leaf::GroupVaries {
            state: writes.to_vec(),
            params: match gr.writes {
                Some(_) => increment_params(&gr.child),
                None => (0..self.p.len()).collect(),
            },
        });
        let keep_jacobians = |a: f64| {
            varies
                .clone()
                .map(|v| crate::leaf::JacReuseScope::enter::<T>(a, reuse_mode, v))
        };
        // D310: a trial's solves start with the matrices its start holds.
        let chords = crate::kept_chord::KeptChordScope::enter();
        let gr_tol = Tolerances::new(gr.abstol.clone(), reltol);
        let mut a = t0;
        let mut progress = crate::profile::GroupProgress::new(g);
        let mut proposal = f64::NAN;
        // D212: the leading nodes' run at the end of an accepted trial that
        // was tested for crossing, which the next trial starts from: their
        // history, their records' range and the regime they leave.
        let mut carried: Option<(Vec<Vec<f64>>, usize, usize, Regime)> = None;
        // D212: after an accepted event trial, the regimes at the start and
        // the end of the trial that crossed.
        let mut pre_event: Option<(Regime, Regime)> = None;
        while a != t1 {
            self.check_stop()?;
            // Keep this start's Jacobians through retries and the locator,
            // then discard them when an accepted pair moves the start.
            let mut reuse = keep_jacobians(a);
            let (history, r0, r1, mut regime) = match carried.take() {
                Some((history, r0, r1, regime)) => (history, r0, r1, Some(regime)),
                None => {
                    let r0 = self.tape_out.len();
                    let history = self.lead(&gr.child, after, u, a)?;
                    let r1 = self.tape_out.len();
                    chords.accept();
                    // After an event, the regime of the switched
                    // iterate the event trial repeats: its end is in it by
                    // construction, which a fresh evaluation need not
                    // confirm where the regime comes of a solve converged
                    // only to its tolerance.
                    let regime = match (loc, &pre_event) {
                        (Some(_), Some((_, post))) => Some(post.clone()),
                        (Some(l), None) => Some(l.eval(u, &self.p, a)?),
                        (None, _) => None,
                    };
                    (history, r0, r1, regime)
                }
            };
            let lim = match spec {
                Some(s) => s.limit_at(u, &self.p, a, g)?.0,
                None => f64::INFINITY,
            };
            // The tolerances of the trials from here (spec/run-config.md
            // §4.2): a repeated trial starts from the same state.
            let scales = crate::abstol::NamedAbstol::at(
                gr.named_abstol.as_deref(),
                &gr_tol,
                &|j| u[j].to_f64(),
                u.len(),
                &self.p,
                a,
                &|j| self.sched.leaves[gr.leaves[0]].dof_names.describe(j),
            )?;
            let y: Vec<T> = own(u);
            // A trial's error leaves `u` at the trial's start, as it was.
            macro_rules! tr {
                ($e:expr) => {
                    match $e {
                        Ok(v) => v,
                        Err(e) => {
                            put_own(u, writes, &y);
                            return Err(e);
                        }
                    }
                };
            }
            let persist: Vec<LeafPersist> =
                gr.leaves.iter().map(|&k| self.persist[k].clone()).collect();
            let occ = self.occ.clone();
            // The parameters too: a map with parameter targets (D146) in
            // the child changes them.
            let params = self.p.clone();
            let restore = |this: &mut Self, mark: usize| {
                this.tape_out.truncate(mark);
                for (&k, p) in gr.leaves.iter().zip(&persist) {
                    this.persist[k] = p.clone();
                }
                this.occ = occ.clone();
                this.p = params.clone();
                chords.discard();
            };
            // Estimate the first pair after the leading nodes unless configured.
            let first = proposal.is_nan();
            if first {
                let most = lim.min(t1 - a);
                proposal = match tol.first_step {
                    Some(h) => first_pair_size(a, h.min(most), most),
                    None => self.first_pair(gr, u, a, most, &scales, tol.order),
                };
            }
            let mut h = proposal.min(lim).min(t1 - a);
            // D212: every leaf holds the located regimes at their values
            // at the trial's start.
            let hold_at = |regime: &Option<Regime>| {
                let preset: Arc<crate::forcing::Preset> = match (loc, regime) {
                    (Some(l), Some(r)) => {
                        let n = l.located.len();
                        r.copied("switching values pinned for a trial", n);
                        Arc::new(crate::forcing::Preset {
                            values: r.values[..n].to_vec(),
                            held: r.held.clone(),
                        })
                    }
                    _ => Arc::default(),
                };
                move || {
                    (!tol.hold.is_empty())
                        .then(|| TrialHoldScope::enter_with(tol.masks.clone(), preset.clone()))
                }
            };
            // D315: an invocation that starts on a threshold takes the
            // regimes the solution enters, those after a short run.
            let mut entered = None;
            if let (true, Some(l), Some(ra)) = (first, loc, &regime) {
                let b = a + start_run_size(a, h);
                if b < a + h && l.on_threshold(&masks, ra) {
                    let mark = self.tape_out.len();
                    let scope = hold_at(&regime)();
                    tr!(self.rest(&gr.child, after, &mut history.clone(), u, a, b));
                    drop(scope);
                    tr!(self.lead(&gr.child, after, u, b));
                    let rb = tr!(l.eval(u, &self.p, b));
                    restore(self, mark);
                    put_own(u, writes, &y);
                    if l.changed(&masks, ra, &rb).contains(&true) {
                        entered = Some(rb);
                    }
                }
            }
            if entered.is_some() {
                regime = entered;
                // The Jacobians of the run are those of the regimes left, and
                // so are the solves' kept ones (spec/methods.md §18.3).
                chords.clear();
                drop(reuse.take());
                reuse = keep_jacobians(a);
            }
            let hold_scope = hold_at(&regime);
            // Over the group's values (`err_at`, `skipped_at`).
            let trial_error = |coarse: Option<&[T]>, fine: &[T]| {
                // D213: non-finite pure outputs reject the trial even
                // though they do not contribute to the norm.
                if skipped_at.iter().any(|&j| {
                    coarse.is_some_and(|v| !v[j].to_f64().is_finite())
                        || !fine[j].to_f64().is_finite()
                }) {
                    return f64::NAN;
                }
                match coarse {
                    None if err_at.iter().all(|&j| fine[j].to_f64().is_finite()) => 0.0,
                    None => f64::NAN,
                    Some(v) if !err_at.is_empty() => {
                        let mut sum = 0.0;
                        for (&j, &at) in err_at.iter().zip(&scales.abstol) {
                            let (u0, v1, v2) = (y[j].to_f64(), v[j].to_f64(), fine[j].to_f64());
                            let sc = at + reltol * u0.abs().max(v2.abs());
                            let r = (v2 - v1) / sc;
                            sum += r * r;
                        }
                        (sum / err_at.len() as f64).sqrt()
                    }
                    Some(_) => 0.0,
                }
            };
            let mut rejected_end = None;
            // Why the last trial's leaf gave no finite state, when it did.
            let mut unstable: Option<Error> = None;
            // Verify the error just before the switch before taking the
            // event pair across it.
            let mut event: Option<LocatedEvent> = None;
            // D212: the regimes at the start and the end of the trial that
            // crossed.
            let mut event_from: Option<(Regime, Regime)> = None;
            loop {
                tr!(self.check_stop());
                // Once a trial is rejected, the landing tolerance must not
                // snap its shorter retry back to the same endpoint; an event
                // trial ends where the location put it.
                let probe = event.and_then(|e| e.probe_end).is_some();
                let b = match event {
                    Some(e) => e.probe_end.unwrap_or(e.end),
                    None if rejected_end.is_none() && crate::leaf::stop_rule(a, h, t1).1 => t1,
                    None => a + h,
                };
                let m = a + (b - a) / 2.0;
                if !(a < m && m < b) || rejected_end.is_some_and(|end| b >= end) {
                    tr!(unstable.take().map_or(Ok(()), Err));
                    tr!(Err(Error::Run(format!(
                        "DtLessThanMin: cannot bisect a shorter subcycle trial at t = {a} with h = {h}"
                    ))));
                }
                let mark = self.tape_out.len();
                progress.trials += 1;
                // A leaf's step that gives a non-finite state rejects the
                // trial, as a non-finite error does (spec/methods.md §18.3).
                macro_rules! run {
                    ($e:expr) => {
                        if let Err(e) = $e {
                            // An adaptive leaf has shortened its step already.
                            let retry = matches!(
                                self.tape_out[mark..].last(),
                                Some(TapeRecord::Leaf {
                                    path,
                                    retcode: Retcode::Unstable,
                                    ..
                                }) if gr.leaves.iter().any(|&k| {
                                    let leaf = &self.sched.leaves[k];
                                    leaf.dt_mode != crate::leaf::DtMode::Adaptive
                                        && names_leaf(path, &leaf.id)
                                })
                            );
                            if !retry {
                                put_own(u, writes, &y);
                                return Err(e);
                            }
                            unstable = Some(e);
                            restore(self, mark);
                            progress.rejected += 1;
                            rejected_end = Some(b);
                            event = None;
                            event_from = None;
                            h = (b - a) * QMIN;
                            continue;
                        }
                    };
                }
                // D209: the trial's held observeds, from its first step on.
                let trial = hold_scope();
                // One substep over [a, b], compared with and then
                // discarded. For events, compare on the pre-switch side,
                // then take only the two halves over the event interval.
                let (y1, p1) = if event.is_none() || probe {
                    put_own(u, writes, &y);
                    run!(self.rest(&gr.child, after, &mut history.clone(), u, a, b));
                    let y1 = own(u);
                    let p1 = probe.then(|| self.p.clone());
                    restore(self, mark);
                    (Some(y1), p1)
                } else {
                    (None, None)
                };
                // Two over [a, m] and [m, b]. D273: the second's steps take
                // the first's factors.
                put_own(u, writes, &y);
                let role = reuse.as_ref().and_then(|r| r.first_run::<T>());
                run!(self.rest(&gr.child, after, &mut history.clone(), u, a, m));
                drop(role);
                let rm = self.tape_out.len();
                let mut hm = tr!(self.lead(&gr.child, after, u, m));
                // D215: a trial tested for crossing is tested at its
                // midpoint too, after the leading nodes there.
                let rmid = match (loc, &regime, event) {
                    (Some(l), Some(_), None) => Some(tr!(l.eval(u, &self.p, m))),
                    _ => None,
                };
                // The midpoint's leading records belong to the second half.
                let rm1 = self.tape_out.len();
                self.stamp_solves(rm..rm1, b - m);
                let role = reuse.as_ref().and_then(|r| r.second_run::<T>());
                run!(self.rest(&gr.child, after, &mut hm, u, m, b));
                drop(role);
                let y2 = own(u);
                drop(trial);
                let mut e = trial_error(y1.as_deref(), &y2);
                // D223: a failed comparison across regimes can include a
                // jump. Estimate the error of the two halves against four
                // quarters in the starting regime. Passing probes do not
                // need the extra leading solve on the coarse endpoint.
                if e.is_finite() && e > 1.0 {
                    if let (Some(p1), Some(yb), Some(l), Some(ra)) = (p1, y1, loc, &regime) {
                        restore(self, mark);
                        self.p = p1;
                        put_own(u, writes, &yb);
                        let coarse_regime = self
                            .lead(&gr.child, after, u, b)
                            .and_then(|_| l.eval(u, &self.p, b));
                        restore(self, mark);
                        if coarse_regime
                            .is_ok_and(|rb| l.changed(&masks, ra, &rb).iter().any(|&c| c))
                        {
                            let counts = (self.rhs_calls, self.integral, self.stop_states.len());
                            // D219 uses a separate point cache for the probe.
                            // D273 keeps the trial's matrix, with no pair role.
                            let _reuse = (reuse_mode == crate::leaf::JacobianReuse::Start)
                                .then(|| keep_jacobians(a))
                                .flatten();
                            let quarters = self.probe_quarters(
                                &gr.child,
                                after,
                                l,
                                &masks,
                                ra,
                                (&mut *u, writes, &y),
                                history.clone(),
                                a,
                                b,
                                &hold_scope,
                            );
                            restore(self, mark);
                            self.rhs_calls = counts.0;
                            self.integral = counts.1;
                            self.stop_states.truncate(counts.2);
                            if let Ok(Some(y4)) = quarters {
                                e = 2.0 * trial_error(Some(&y4), &y2);
                            }
                        }
                    }
                }
                let q = if e == 0.0 {
                    1.0 / QMAX
                } else {
                    (e.powf(expo) / GAMMA).clamp(1.0 / QMAX, 1.0 / QMIN)
                };
                if e <= 1.0 {
                    if let Some(e) = &mut event {
                        if e.probe_end.take().is_some() {
                            restore(self, mark);
                            continue;
                        }
                    }
                    // D212: a trial not located is tested for crossing at
                    // its end, after the leading nodes the next trial
                    // starts from, and (D215) at its midpoint: a trial
                    // whose midpoint is past a switch can end in the
                    // regime it started in, its maps and solves having
                    // taken the new one at the midpoint and its leaves
                    // the held one after it.
                    if let (Some(l), Some(ra), None, Some(rmid)) = (loc, &regime, event, &rmid) {
                        // What the leading nodes at b change besides the
                        // state, to drop their run when no trial follows.
                        let (occ_b, p_b) = (self.occ.clone(), self.p.clone());
                        let rb0 = self.tape_out.len();
                        put_own(u, writes, &y2);
                        let hb = tr!(self.lead(&gr.child, after, u, b));
                        let rb1 = self.tape_out.len();
                        let rb = tr!(l.eval(u, &self.p, b));
                        // Right after an event, the elements it changed
                        // that change again are taken held, for the rest
                        // of the invocation.
                        let all = either(l.changed(&masks, ra, &rb), &l.changed(&masks, ra, rmid));
                        if let Some((pre, post)) = &pre_event {
                            masks = l.without_repeats(&masks, (pre, post), ra, &rb);
                            masks = l.without_repeats(&masks, (pre, post), ra, rmid);
                        }
                        let live = masks.clone();
                        let changed =
                            either(l.changed(&live, ra, &rb), &l.changed(&live, ra, rmid));
                        let slides = !changed.iter().any(|&c| c) && all.iter().any(|&c| c);
                        if changed.iter().any(|&c| c) {
                            // It crossed: located, neither accepted nor
                            // rejected.
                            restore(self, mark);
                            let mut mon = l.monitors(&live, &changed, ra, &rb);
                            for x in l.monitors(&live, &changed, ra, rmid) {
                                if !mon.iter().any(|y| (y.0, y.1) == (x.0, x.1)) {
                                    mon.push(x);
                                }
                            }
                            let (lo, hi, rhi) = tr!(self.locate_regime(
                                gr,
                                after,
                                l,
                                &live,
                                &mon,
                                ra,
                                rmid,
                                rb,
                                (&mut *u, writes, &y),
                                &history,
                                a,
                                b,
                                reltol,
                                reuse.as_ref(),
                                &|| hold_scope(),
                                &restore,
                                mark,
                            ));
                            let end = if hi == b - a { b } else { a + hi };
                            let left = a + lo;
                            let mid = a + (left - a) / 2.0;
                            crate::lanes::count(&LOCATE_STATS[0], 1);
                            event = Some(LocatedEvent {
                                end,
                                crossed_size: b - a,
                                probe_end: (a < mid && mid < left).then_some(left),
                            });
                            event_from = Some((ra.clone(), rhi));
                            h = end - a;
                            continue;
                        }
                        // Not crossed, or, right after an event, crossed
                        // only the switches it took again: back (a sliding
                        // surface, where both regimes drive the state to
                        // the switch) or once more (a switch the event did
                        // not take, as where the regime comes of a solve
                        // converged only to its tolerance). That trial is
                        // taken held, as without `locate` (D209).
                        if slides {
                            crate::lanes::count(&LOCATE_STATS[1], 1);
                        }
                        self.stamp_solves(r0..r1, b - a);
                        proposal = (b - a) / q;
                        if b == t1 {
                            // No trial follows in this invocation: the state
                            // at t1 is y2, as without `locate`, and the run
                            // of the leading nodes at t1 is dropped (the next
                            // invocation runs them at its own start).
                            self.tape_out.truncate(rb0);
                            self.occ = occ_b;
                            self.p = p_b;
                            put_own(u, writes, &y2);
                        } else {
                            // `u` holds the state the leading nodes left.
                            carried = Some((hb, rb0, rb1, rb));
                        }
                        chords.accept();
                        a = b;
                        progress.substeps += 2;
                        pre_event = None;
                        break;
                    }
                    put_own(u, writes, &y2);
                    self.stamp_solves(r0..r1, b - a);
                    proposal = match event {
                        Some(e) => e.crossed_size,
                        None => (b - a) / q,
                    };
                    pre_event = event_from.take();
                    if pre_event.is_some() {
                        chords.clear();
                    } else {
                        chords.accept();
                    }
                    a = b;
                    progress.substeps += 2;
                    break;
                }
                restore(self, mark);
                progress.rejected += 1;
                unstable = None;
                rejected_end = Some(b);
                event = None;
                event_from = None;
                h = if e.is_finite() {
                    (b - a) / q
                } else {
                    (b - a) * QMIN
                };
                h = h.min(lim).min(t1 - a);
            }
        }
        Ok(progress.substeps)
    }

    /// Four steps on the pre-switch interval, with the same starting
    /// regime as the two halves. Only use the estimate when every boundary
    /// remains in that regime on the live masks (D223). They run in `u`
    /// from the group's values `y` at its written DOFs `writes`, and the
    /// estimate is the group's values there.
    #[allow(clippy::too_many_arguments)]
    fn probe_quarters(
        &mut self,
        child: &SNode,
        after: usize,
        locate: &ActiveGroupLocate<'_>,
        masks: &[Option<Vec<bool>>],
        regime: &Regime,
        (u, writes, y): (&mut [T], &[usize], &[T]),
        mut history: Vec<Vec<f64>>,
        a: f64,
        b: f64,
        scope: &impl Fn() -> Option<TrialHoldScope>,
    ) -> Result<Option<Vec<T>>, Error> {
        let m = a + (b - a) / 2.0;
        let times = [a, a + (m - a) / 2.0, m, m + (b - m) / 2.0, b];
        if times.windows(2).any(|t| t[0] >= t[1]) {
            return Ok(None);
        }
        let crossed = |state: &[T], params: &[f64], t| {
            locate
                .eval(state, params, t)
                .map(|r| locate.changed(masks, regime, &r).iter().any(|&c| c))
        };
        let trial = scope();
        put_own(u, writes, y);
        for (i, t) in times.windows(2).enumerate() {
            if i != 0 {
                history = self.lead(child, after, u, t[0])?;
                if crossed(u, &self.p, t[0])? {
                    return Ok(None);
                }
            }
            self.rest(child, after, &mut history, u, t[0], t[1])?;
        }
        drop(trial);
        let y4: Vec<T> = writes.iter().map(|&j| u[j]).collect();
        self.lead(child, after, u, b)?;
        Ok((!crossed(u, &self.p, b)?).then_some(y4))
    }

    /// Locates the switch of a trial from `a` to `b` that crossed
    /// (spec/methods.md §18.6, D212, D214, D215): the bracket `(lo, hi]` of
    /// trial sizes, at most [`relative_location_tol`] wide, such that the
    /// second run of a trial of size `lo` is in the regime `ra` of its
    /// start at its midpoint and its end and that of size `hi` is not. Each
    /// iterate runs the two halves in `u` from the group's values `y` (at
    /// its written DOFs `writes`) the leading nodes left at `a` (their
    /// `history`) under the trial holds `scope` gives,
    /// evaluates the switching document after the leading nodes at its
    /// midpoint and at its end, and is discarded (`restore` to `mark`).
    /// [`SwitchLocator`](crate::locate::SwitchLocator) picks the iterates
    /// from `φ` over the monitors `mon` (the trial's at its midpoint `rm`
    /// and end `rb`). One more run, [`LOCATION_SHARE`] of the trial (the
    /// location tolerance, where that is more) past
    /// `hi`, then resolves the switches that rounding splits at `hi`
    /// (D303). Returns `lo`, the size the event trial takes and the regime
    /// at its end: those of the run past `hi` when its end has switched,
    /// else `hi` and its iterate's (the crossed trial's when no iterate
    /// switched). A bracket still wider than the tolerance after 200
    /// iterates ends the run with `LocationFailure` (spec/methods.md §12).
    #[allow(clippy::too_many_arguments)]
    fn locate_regime(
        &mut self,
        gr: &GroupRun,
        after: usize,
        l: &ActiveGroupLocate<'_>,
        masks: &[Option<Vec<bool>>],
        mon: &[(usize, usize, f64)],
        ra: &Regime,
        rm: &Regime,
        rb: Regime,
        (u, writes, y): (&mut [T], &[usize], &[T]),
        history: &[Vec<f64>],
        a: f64,
        b: f64,
        reltol: f64,
        reuse: Option<&crate::leaf::JacReuseScope>,
        scope: &dyn Fn() -> Option<TrialHoldScope>,
        restore: &dyn Fn(&mut Self, usize),
        mark: usize,
    ) -> Result<(f64, f64, Regime), Error> {
        let mut tol = relative_location_tol(a, b, reltol);
        let (coarse, fine) = (tol, fine_location_tol(a, b).min(tol));
        let mut loc = crate::locate::SwitchLocator::new(
            b - a,
            tol,
            located_phi(mon, ra),
            run_phi(mon, rm, &rb),
            !mon.is_empty(),
        );
        // Only the bracket search needs the midpoint regime.
        macro_rules! iterate {
            ($x:expr $(, $midpoint:ident)?) => {{
                let (bx, mx) = (a + $x, a + $x / 2.0);
                let trial = scope();
                put_own(u, writes, y);
                let role = reuse.and_then(|r| r.first_run::<T>());
                self.rest(&gr.child, after, &mut history.to_vec(), u, a, mx)?;
                drop(role);
                let mut hm = self.lead(&gr.child, after, u, mx)?;
                $($midpoint = l.eval(u, &self.p, mx)?;)?
                let role = reuse.and_then(|r| r.second_run::<T>());
                self.rest(&gr.child, after, &mut hm, u, mx, bx)?;
                drop(role);
                drop(trial);
                self.lead(&gr.child, after, u, bx)?;
                let r = l.eval(u, &self.p, bx)?;
                restore(self, mark);
                r
            }};
        }
        let h = b - a;
        let mut rhi = None;
        let mut several = l.several(masks, ra, &[rm, &rb]);
        // The run past the bracket found another switch.
        let mut close = false;
        loop {
            while let Some(x) = (several || close || loc.hi() - loc.lo() > coarse)
                .then(|| loc.next())
                .flatten()
            {
                crate::lanes::count(&LOCATE_STATS[2], 1);
                let rmx;
                let r = iterate!(x, rmx);
                // D215: switched at its midpoint or its end.
                let switched = l.changed(masks, ra, &rmx).iter().any(|&c| c)
                    || l.changed(masks, ra, &r).iter().any(|&c| c);
                loc.update(x, switched, run_phi(mon, &rmx, &r));
                if switched {
                    several = l.several(masks, ra, &[&rmx, &r]);
                    rhi = Some((rmx, r));
                }
            }
            let width = loc.hi() - loc.lo();
            if width > if several || close { tol } else { coarse } {
                return Err(Error::Run(format!(
                    "LocationFailure: the switch of a trial from t = {a} to {b} is bracketed in ({}, {}] after {} iterates, wider than {tol} (spec/methods.md §18.6)",
                    a + loc.lo(),
                    a + loc.hi(),
                    loc.iterates()
                )));
            }
            // Under the old rates a trial can cross a second threshold that
            // the first switch would have kept it from: where several
            // elements have switched, location goes on at the fine
            // tolerance until the bracket's end holds one.
            if !several || width <= fine {
                // D303: at `hi` rounding decides which of the switches of
                // one quantity have switched. Past it by the margin all
                // have, and the event trial ends there.
                let x = loc.hi() + (LOCATION_SHARE * h).max(fine);
                let inside = x < h;
                let (x, past) = if inside {
                    (x, iterate!(x))
                } else {
                    (h, rb.clone())
                };
                // The margin can replace the first switch with another.
                let (mid, end) = rhi.as_ref().map_or((rm, &rb), |(m, r)| (m, r));
                let done = width <= fine || !l.several(masks, ra, &[mid, end, &past]);
                if inside {
                    crate::lanes::count(&LOCATE_STATS[if done { 3 } else { 2 }], 1);
                }
                if done {
                    if l.changed(masks, ra, &past).iter().any(|&c| c) {
                        return Ok((loc.lo(), x, past));
                    }
                    // Back in the start's regime there: the switched
                    // iterate stands.
                    return Ok((loc.lo(), loc.hi(), rhi.map_or(rb, |(_, r)| r)));
                }
                // Another switch right after the first: only the fine
                // tolerance tells whether rounding separates them.
                close = true;
            }
            tol = fine;
            loc.tighten(tol);
        }
    }

    /// The size of a group's first step-doubling pair (spec/methods.md
    /// §18.3, D211): the first step of spec/methods.md §9 over the group's
    /// error elements, with the subcycle's tolerances and the child's
    /// order, its right-hand side the sum of the child's leaves' at the
    /// model state `u` with only the error elements changed, each leaf's
    /// held inputs and frozen operators taken at `u` and its bound
    /// parameters for a node of Δ `hmax`, the first pair's largest size.
    /// §9's `1e-6` floor is `1e-6 hmax` here, relative to the interval. An
    /// estimate that is not finite, or too small to halve (a NaN in the
    /// first evaluation gives about one machine epsilon of `a`), gives
    /// `hmax`: the pair is tried at the limit and shrunk as a rejection is.
    fn first_pair(
        &mut self,
        gr: &GroupRun,
        u: &mut [T],
        a: f64,
        hmax: f64,
        tol: &Tolerances,
        order: u32,
    ) -> f64 {
        let sched = self.sched;
        let p = &self.p;
        let u0: Vec<T> = gr.err.iter().map(|&j| u[j]).collect();
        // Every leaf's calls over `u` itself, which they leave as they find
        // it: each sees `u` with its own state at its DOFs.
        let model = RefCell::new(u);
        let evals: Vec<_> = gr
            .leaves
            .iter()
            .map(|&k| sched.leaves[k].estimate_rhs(&model, p, a, hmax, self.macro_dt))
            .collect();
        let inp = InitDtInput {
            u0: &u0,
            t0: a,
            dtmin: 0.0,
            dtmax: hmax,
            tol,
            order,
            small: 1e-6 * hmax,
        };
        // The leaves' sum at the error elements only: what each adds at the
        // others is never read.
        let mut fm = vec![T::zero(); gr.err.len()];
        let (h, nf) = initial_dt(&inp, &mut |out: &mut [T], x: &[T], t: f64| {
            fm.fill(T::zero());
            for e in &evals {
                e.add_rhs(&mut fm, &gr.err, x, t);
            }
            out.copy_from_slice(&fm);
        });
        self.rhs_calls += (nf * evals.len()) as u64;
        first_pair_size(a, h, hmax)
    }

    /// A safe point of a group run on a thread (D208): an error once a group
    /// before this one has failed. Nothing uses a stopped group's result,
    /// since the merge returns the earlier group's error first.
    fn check_stop(&self) -> Result<(), Error> {
        match self.stop {
            Some((first_failed, g))
                if first_failed.load(std::sync::atomic::Ordering::Relaxed) < g =>
            {
                Err(Error::Run(format!(
                    "group {g} stopped: an earlier group failed"
                )))
            }
            _ => Ok(()),
        }
    }

    /// Group `g` of a grouped subcycle from `t0` to `t1`, at the group's
    /// cells (spec/methods.md §18.5). Returns its number of substeps.
    #[allow(clippy::too_many_arguments)]
    fn run_group(
        &mut self,
        gr: &GroupRun,
        g: usize,
        sets: &Arc<[String]>,
        after: usize,
        limits: &Option<usize>,
        tolerance: Option<&GroupTolerance>,
        u: &mut [T],
        t0: f64,
        t1: f64,
    ) -> Result<usize, Error> {
        let sched = self.sched;
        let spec = limits.map(|k| &sched.limits[k]);
        let _scope = crate::planned::GroupScope::enter(sets.clone(), gr.cells.clone());
        match (tolerance, spec) {
            (Some(tol), _) => self.group_doubling(gr, after, spec, g, tol, u, t0, t1),
            (None, Some(spec)) => self.group_limited(gr, after, spec, g, u, t0, t1),
            (None, None) => unreachable!("checked by the caller"),
        }
    }

    /// The threads and lanes that run a grouped subcycle's groups.
    fn group_shape(&self, groups: &[GroupRun]) -> (usize, usize) {
        let of = |n: &AtomicUsize| n.load(Ordering::Relaxed).min(groups.len());
        (of(&self.sched.group_threads), of(&self.sched.group_lanes))
    }

    /// Whether the groups can run other than one after another.
    fn groups_concurrent(&self, groups: &[GroupRun]) -> bool {
        self.adj.is_none() && self.sample.is_none() && groups.iter().all(|gr| gr.writes.is_some())
    }

    /// How the groups run in batches on a thread, when they do: by the lane
    /// kernel where their children are leaves it serves (D232), else by
    /// their nodes (D252, D318), where every group's child is made of nodes
    /// a batch serves.
    fn group_lockstep(
        &self,
        groups: &[GroupRun],
        after: usize,
        limits: &Option<usize>,
        tolerance: Option<&GroupTolerance>,
        threads: usize,
        lanes: usize,
    ) -> Option<lockstep::Lockstep> {
        let min = self.sched.group_min_lockstep.load(Ordering::Relaxed);
        if !self.groups_concurrent(groups) {
            return None;
        }
        lockstep_batch(lanes, groups.len(), threads, min)?;
        if let Some(leaves) = self.lockstep_leaves(groups, after, limits, tolerance) {
            return Some(lockstep::Lockstep::Leaves(leaves));
        }
        NodeRounds::from(self.sched.group_nodes.load(Ordering::Relaxed))
            .lockstep()
            .filter(|_| self.lockstep_nodes(groups, limits, tolerance))
    }

    /// The run of this executor's groups: what each starts with.
    fn group_seed(&self) -> ExecSeed<'_, T> {
        ExecSeed {
            sched: self.sched,
            problem: self.problem,
            initial_defaults: self.initial_defaults,
            p: &self.p,
            macro_index: self.macro_index,
            macro_dt: self.macro_dt,
            tight_newton: self.tight_newton,
            every_last: &self.every_last,
            t_start: self.t_start,
            min_map_time: self.min_map_time,
        }
    }

    /// A grouped subcycle's groups on `threads` threads (D208). Each group
    /// starts from the subcycle's initial state, parameters and persistent
    /// state, with an empty tape. The groups are independent (rule 23, and
    /// [`GroupRun::writes`] holds), so each computes what it computes when
    /// the groups run one after another. The results are merged in group
    /// order: the group's written DOFs, its leaves' persistent state, its
    /// tape records with their occurrence numbers continued from the
    /// groups before it, and its counts. The first error in group order is
    /// returned after the groups before it are merged, as a run one after
    /// another leaves them; the groups after a failed one stop at their
    /// next substep (or are never started), since nothing merges them.
    #[allow(clippy::too_many_arguments)]
    fn groups_parallel(
        &mut self,
        groups: &[GroupRun],
        sets: &Arc<[String]>,
        after: usize,
        limits: &Option<usize>,
        tolerance: Option<&GroupTolerance>,
        threads: usize,
        lanes: usize,
        lockstep: Option<&lockstep::Lockstep>,
        u: &mut [T],
        t0: f64,
        t1: f64,
    ) -> Result<Vec<usize>, Error> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Mutex;
        // The groups are handed out costliest first by their last
        // invocation's wall time (D216), in group order before the first and
        // among equal costs; the merge below is in group order whatever
        // order they ran in.
        let mut order: Vec<usize> = (0..groups.len()).collect();
        order.sort_by_key(|&g| std::cmp::Reverse(groups[g].cost.load(Ordering::Relaxed)));
        let next = AtomicUsize::new(0);
        // The lowest index of a group that failed, or `usize::MAX`.
        let first_failed = AtomicUsize::new(usize::MAX);
        let slots: Vec<Mutex<Option<GroupDone<T>>>> =
            groups.iter().map(|_| Mutex::new(None)).collect();
        let seed = self.group_seed();
        let persist: &[LeafPersist] = &*self.persist;
        let u0: &[T] = u;
        // Group `g` on the model state `uu` and persistent state `pp`, a
        // thread's: both are the subcycle's start state and persistent
        // state before and after, the group's own values taken out and put
        // back (spec/methods.md §18.5: a group writes only its elements,
        // `GroupRun::writes`, and its leaves' persistent state). So a
        // thread copies the whole state once, not once per group, and a
        // group's result holds only its own values.
        let profile = crate::profile::context();
        // D260: every thread below is started in a `std::thread::scope` of
        // this call, which ends before the parameter scope.
        let params = crate::planned::ParamScope::context();
        let run_one = |g: usize, uu: &mut Vec<T>, pp: &mut Vec<LeafPersist>| {
            // Work is ordered by cost, so a later slot can still name an
            // earlier group. Skip only the groups after the first failure.
            if first_failed.load(Ordering::Relaxed) < g {
                return;
            }
            let started = crate::clock::Stopwatch::start();
            if uu.len() != u0.len() {
                uu.extend_from_slice(u0);
            }
            if pp.len() != persist.len() {
                pp.extend_from_slice(persist);
            }
            let gr = &groups[g];
            let mut ex = seed.exec(pp, Some((&first_failed, g)));
            let n = ex.run_group(gr, g, sets, after, limits, tolerance, uu, t0, t1);
            if n.is_err() {
                first_failed.fetch_min(g, Ordering::Relaxed);
            }
            let writes = gr.writes.as_deref().expect("checked by the caller");
            let values = take_own(uu, writes, u0);
            let own_persist = gr
                .leaves
                .iter()
                .map(|&k| std::mem::replace(&mut ex.persist[k], persist[k].clone()))
                .collect();
            let done = ex.group_done(n, values, own_persist);
            let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            gr.cost.store(nanos.max(1), Ordering::Relaxed);
            *slots[g].lock().expect("group slot") = Some(done);
        };
        if let Some(ls) = lockstep {
            // D232: the groups in lock-step batches, each batch driven by
            // one thread, every lane through the same stages together. A
            // batch holds at most `lanes` groups, and fewer when that
            // leaves a thread without a batch; which groups share a batch
            // changes no result. D252: every lane through the same nodes
            // together.
            let cap = lanes.min(groups.len().div_ceil(threads.max(1))).max(1);
            debug_assert!(lockstep_batch(lanes, groups.len(), threads, 2) == Some(cap));
            let batches: Vec<&[usize]> = order.chunks(cap).collect();
            let workers = threads.min(batches.len()).max(1);
            let spec = &self.sched.limits[limits.expect("checked by lockstep_leaves")];
            let run_batch = || {
                let _profile = crate::profile::enter(profile.clone());
                let _params = params.clone().enter();
                // The thread's one copy of the start state, which its
                // batches' lanes share (lockstep::batch).
                let mut uu = u0.to_vec();
                let model = std::cell::RefCell::new(&mut uu[..]);
                while let Some(batch) = batches.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let started = crate::clock::Stopwatch::start();
                    let done = match ls {
                        lockstep::Lockstep::Leaves(leaves) => lockstep::batch(
                            &seed,
                            groups,
                            leaves,
                            batch,
                            sets,
                            spec,
                            u0,
                            &model,
                            persist,
                            t0,
                            t1,
                            &first_failed,
                            StaticLanes::for_batches(workers, cap),
                        ),
                        lockstep::Lockstep::Nodes => lockstep::node_batch(
                            &seed,
                            groups,
                            batch,
                            sets,
                            spec,
                            after,
                            u0,
                            &model,
                            persist,
                            t0,
                            t1,
                            &first_failed,
                        ),
                        lockstep::Lockstep::Direct { compact } => {
                            let batch: Vec<_> = batch.iter().map(|&g| (0, g)).collect();
                            let mut column = [lockstep::BatchColumn {
                                seed: &seed,
                                u0,
                                model: &mut model.borrow_mut(),
                                persist,
                                first_failed: &first_failed,
                            }];
                            lockstep::direct_batch(
                                &mut column,
                                groups,
                                &batch,
                                sets,
                                spec,
                                after,
                                *compact,
                                t0,
                                t1,
                            )
                            .into_iter()
                            .map(|(_, g, done, runs)| (g, done, runs))
                            .collect()
                        }
                    };
                    // Each group's share of the batch's time, by attempts
                    // (D216 orders groups by cost; it changes no result).
                    let nanos = started.elapsed().as_nanos() as f64;
                    let total: u64 = done.iter().map(|d| d.2).sum::<u64>().max(1);
                    for (g, d, attempts) in done {
                        let share = nanos * attempts as f64 / total as f64;
                        groups[g]
                            .cost
                            .store((share as u64).max(1), Ordering::Relaxed);
                        *slots[g].lock().expect("group slot") = Some(d);
                    }
                }
            };
            if workers == 1 {
                // D248: one thread runs every batch on the calling thread.
                run_batch();
            } else {
                // A panic in any batch is re-raised here, after every thread ends.
                std::thread::scope(|s| {
                    for _ in 0..workers {
                        crate::count_thread_start();
                        s.spawn(run_batch);
                    }
                });
            }
        } else if lanes > 1 {
            // D231: the groups in batches of `lanes`, costliest first, each
            // group a lane on a thread of its own whose evaluations at its
            // cell are served with the batch's other lanes in one
            // lane-program call. At most `threads` lanes run their own code
            // at once, over every batch.
            let permits = Arc::new(crate::lanes::Permits::new(threads));
            let batches: Vec<&[usize]> = order.chunks(lanes).collect();
            let spawn_failed = AtomicBool::new(false);
            let spawn_error = |err| {
                spawn_failed.store(true, Ordering::Relaxed);
                Error::Run(format!("could not start a pooled group thread: {err}"))
            };
            let run_lane = |g| run_one(g, &mut Vec::new(), &mut Vec::new());
            let run_batch = || -> Result<(), Error> {
                while !spawn_failed.load(Ordering::Relaxed) {
                    let Some(batch) = batches.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    run_pooled_group_batch(
                        batch,
                        &permits,
                        profile.as_ref(),
                        &params,
                        &run_lane,
                        #[cfg(test)]
                        None,
                    )
                    .map_err(spawn_error)?;
                }
                Ok(())
            };
            // A panic in any group is re-raised here, after every thread ends.
            std::thread::scope(|s| -> Result<(), Error> {
                let mut workers = Vec::new();
                for _ in 0..threads.min(batches.len()) {
                    crate::count_thread_start();
                    workers.push(
                        std::thread::Builder::new()
                            .spawn_scoped(s, run_batch)
                            .map_err(spawn_error)?,
                    );
                }
                for worker in workers {
                    worker
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
                }
                Ok(())
            })?;
        } else {
            let work = || {
                let _profile = crate::profile::enter(profile.clone());
                let _params = params.clone().enter();
                let (mut uu, mut pp) = (Vec::new(), Vec::new());
                while let Some(&g) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                    run_one(g, &mut uu, &mut pp);
                }
            };
            // More than one thread (the caller runs one thread's groups
            // alone, D248). A panic in any group is re-raised here, after
            // every thread ends.
            std::thread::scope(|s| {
                for _ in 0..threads {
                    crate::count_thread_start();
                    s.spawn(work);
                }
            });
        }
        let done = slots
            .into_iter()
            .map(|slot| slot.into_inner().expect("group slot"));
        self.merge_groups(groups, done, u)
    }

    /// Merges the groups' runs `done` in group order ([`Exec::groups_parallel`]).
    fn merge_groups(
        &mut self,
        groups: &[GroupRun],
        done: impl IntoIterator<Item = Option<GroupDone<T>>>,
        u: &mut [T],
    ) -> Result<Vec<usize>, Error> {
        let mut counts = Vec::with_capacity(groups.len());
        for (gr, d) in groups.iter().zip(done) {
            // Every group up to the first failed one ran to its end: the
            // merge returns at that one, before any stopped or skipped group.
            let d = d.expect("every group before a failed one ran");
            let writes = gr.writes.as_deref().expect("checked by the caller");
            put_own(u, writes, &d.values);
            for (&k, persist) in gr.leaves.iter().zip(d.persist) {
                self.persist[k] = persist;
            }
            // The group's invocation paths continue each id's occurrences
            // from the groups before it (spec/tape.md §1).
            for mut r in d.tape {
                renumber_path(&mut r, self.macro_index, &d.occ, &self.occ);
                self.tape_out.push(r);
            }
            let mut n = d.n;
            if let (Some(failure), Err(error)) = (d.invocation_failure, &mut n) {
                failure.renumber(error, self.macro_index, &self.occ);
            }
            for (id, k) in d.occ {
                *self.occ.entry(id).or_insert(0) += k;
            }
            self.rhs_calls += d.rhs_calls;
            debug_assert!(d.integral == 0.0, "no group has an integrand");
            counts.push(n?);
        }
        Ok(counts)
    }

    fn solve_initial<'b>(&self, dofs: &[usize], plan: &'b [f64]) -> Cow<'b, [f64]> {
        match self.initial_defaults {
            Some(initial) => Cow::Owned(dofs.iter().map(|&j| initial.at(j)).collect()),
            None => Cow::Borrowed(plan),
        }
    }

    /// After leaf `idx`'s invocation at `path` over `[t0, t0 + delta]`: its
    /// counts and tape record, and the error a return code other than
    /// Success raises (under replay, `replayed_rejected` is the recorded
    /// rejected count).
    fn leaf_record(
        &mut self,
        idx: usize,
        path: String,
        t0: f64,
        delta: f64,
        out: &crate::leaf::LeafOutcome<T>,
        replayed_rejected: Option<u64>,
    ) -> Result<(), Error> {
        let leaf = &self.sched.leaves[idx];
        crate::profile::count(&leaf.id, crate::profile::Counter::Steps, out.accepted);
        crate::profile::count(&leaf.id, crate::profile::Counter::Rejected, out.rejected);
        self.rhs_calls += out.rhs_calls;
        self.integral += out.integral;
        self.stop_states.extend(out.stop_states.iter().cloned());
        self.tape_out.push(TapeRecord::Leaf {
            path: path.clone(),
            t: t0,
            dt: delta,
            steps: out.steps.clone(),
            accepted: out.accepted,
            rejected: replayed_rejected.unwrap_or(out.rejected),
            retcode: out.retcode,
            clips: out.clips.clone(),
            cells: match &out.units {
                Some(crate::leaf::UnitOutcome::Cells(c)) => Some(c.clone()),
                _ => None,
            },
            shards: match &out.units {
                Some(crate::leaf::UnitOutcome::Shards(s)) => Some(s.clone()),
                _ => None,
            },
        });
        if out.retcode != Retcode::Success {
            // Under `dt_scope` `cell` or `shard`, the unit that failed
            // and why its operators did (spec/partitioning.md §2.3).
            let unit = out
                .failure
                .as_ref()
                .map(|f| format!(", at {f}"))
                .unwrap_or_default();
            // Why an operator's evaluation failed, when one did.
            let faults: String = leaf
                .ops
                .iter()
                .filter_map(|o| o.fault().map(|f| format!("; operator {}: {f}", o.name())))
                .collect();
            return Err(self.invocation_error(
                &leaf.id,
                &path,
                format!(
                    "leaf {} ({}) returned {:?} at ",
                    leaf.id, leaf.alg, out.retcode
                ),
                &format!("{unit}{faults}"),
            ));
        }
        Ok(())
    }

    fn exec(
        &mut self,
        node: &SNode,
        u: &mut [T],
        t0: f64,
        t1: f64,
        is_root: bool,
    ) -> Result<(), Error> {
        self.exec_node(node, u, t0, t1, is_root, None)
    }

    fn exec_node(
        &mut self,
        node: &SNode,
        u: &mut [T],
        t0: f64,
        t1: f64,
        is_root: bool,
        increment_params: Option<&[f64]>,
    ) -> Result<(), Error> {
        let _profiled = crate::profile::node(node.id());
        let _span = crate::lifted::enter_span(Some(node.id()));
        // Every invocation's Δ is its interval's length, `t1 − t0`.
        let delta = t1 - t0;
        match node {
            SNode::Leaf { id, idx } => {
                let path = self.path(id);
                let params = increment_params.unwrap_or(&self.p);
                let leaf = &self.sched.leaves[*idx];
                // An index-1 DAE starts every invocation from a consistent z
                // (spec/methods.md §14.4).
                if let Some(d) = &leaf.dae {
                    let uf: Vec<f64> = u.iter().map(|x| x.to_f64()).collect();
                    let warm: Vec<f64> = d.info.dofs.iter().map(|&j| uf[j]).collect();
                    let r = Residual {
                        ops: &d.ops,
                        dofs: &d.info.dofs,
                        u: &uf,
                        t: t0,
                        team: None,
                    };
                    let initial = self.solve_initial(&d.info.dofs, &d.initial);
                    let o = run_solve(
                        &r, &d.info, params, &d.pnames, &d.init, &warm, &initial, &leaf.id,
                    )?;
                    if !o.ok {
                        return Err(Error::Run(format!(
                            "leaf {}: the consistent initialization did not converge at t = {t0} (InitialFailure)",
                            leaf.id
                        )));
                    }
                    let mut z = o.z;
                    if self.replay.is_some() {
                        if let Some(adj) = &mut self.adj {
                            // Its reverse is a §4.6 solve at the invocation's
                            // start, after the leaf's steps (spec/adjoint.md
                            // §5.10, D127).
                            adj.push(CompactAdjRecord::Other(AdjRecord::DaeInit {
                                leaf: *idx,
                                u_before: uf.clone(),
                                t: t0,
                                z: z.clone(),
                            }));
                        } else if self.tight_newton {
                            let nz = z.len();
                            z = crate::algebraic::replay_held(
                                &r,
                                &d.info,
                                &z,
                                params,
                                &vec![false; nz],
                                &vec![false; nz],
                            )?;
                        }
                    }
                    for (&j, &v) in d.info.dofs.iter().zip(&z) {
                        u[j] = T::from_f64(v);
                    }
                }
                let rec = self.recorded(&path)?;
                // Replay takes the recorded steps and reproduces the recorded
                // rejected count, which leaves no other trace (spec/tape.md §2).
                let mut replayed_rejected = None;
                let mut replay_shards = None;
                let replay = match rec {
                    Some(TapeRecord::Leaf {
                        t,
                        dt,
                        steps,
                        clips,
                        rejected,
                        shards,
                        ..
                    }) => {
                        replay_shards = shards.as_deref();
                        if t.to_bits() != t0.to_bits() || dt.to_bits() != delta.to_bits() {
                            return Err(Error::Run(format!(
                                "replay: {path} was recorded at t = {t:?}, dt = {dt:?}, invoked at t = {t0:?}, dt = {delta:?}"
                            )));
                        }
                        replayed_rejected = Some(*rejected);
                        Some((steps.as_slice(), clips.as_slice()))
                    }
                    Some(_) => {
                        return Err(Error::Run(format!("replay: {path} is not a leaf record")))
                    }
                    None => None,
                };
                let stops: Vec<f64> = if is_root {
                    self.stops
                        .iter()
                        .copied()
                        .filter(|&s| s > t0 && s < t1)
                        .collect()
                } else {
                    vec![]
                };
                let call = LeafCall {
                    p: params,
                    t0,
                    t1,
                    delta,
                    macro_dt: self.macro_dt,
                    stops: &stops,
                    no_reuse: if is_root { &self.no_reuse } else { &[] },
                    replay,
                    replay_shards,
                    record_stages: self.adj.is_some(),
                    tight_newton: self.tight_newton,
                    macro_step: self.macro_index,
                    reuse_factor: None,
                };
                let sample = if is_root {
                    self.sample.as_deref_mut()
                } else {
                    None
                };
                let persist = &mut self.persist[*idx - self.persist_start];
                let mut steps = Vec::new();
                let compact_steps = call.record_stages.then_some(&mut steps);
                let mut units = Vec::new();
                let out = match &leaf.scope {
                    Some(plan) => crate::scope::invoke_sampled(
                        leaf,
                        plan,
                        u,
                        persist,
                        &call,
                        sample,
                        call.record_stages.then_some(&mut units),
                    )?,
                    None => leaf.invoke_sampled(u, persist, &call, sample, compact_steps)?,
                };
                self.leaf_record(*idx, path, t0, delta, &out, replayed_rejected)?;
                if let Some(adj) = &mut self.adj {
                    let span = t1 - t0;
                    adj.push(match out.background {
                        Some(background) if leaf.scope.is_some() => CompactAdjRecord::Units {
                            leaf: *idx,
                            units,
                            background,
                            span,
                        },
                        background => CompactAdjRecord::Leaf {
                            leaf: *idx,
                            steps,
                            background,
                            span,
                        },
                    });
                }
            }
            SNode::SplitExplicit { id, idx } => {
                // No tape record of its own: the node's steps are fixed and
                // it has no adjoint yet (spec/adjoint.md §5.9), so a replay
                // recomputes it.
                let _ = self.path(id);
                let sp = &self.sched.splits[*idx];
                let cx = crate::split::StepCtx {
                    p: &self.p,
                    macro_dt: self.macro_dt,
                    macro_step: self.macro_index,
                    tight_newton: self.tight_newton,
                };
                let persist = &mut self.persist[self.sched.leaves.len() + idx];
                let hold_first = self
                    .sched
                    .split_hold_first
                    .get(*idx)
                    .map_or(&[][..], Vec::as_slice);
                self.rhs_calls += sp.step_with_hold_first(u, t0, t1, &cx, persist, hold_first)?;
            }
            SNode::Map { id, idx } => {
                let path = self.path(id);
                let params = increment_params.unwrap_or(&self.p);
                let m = &self.sched.maps[*idx];
                let dt = match m.bind {
                    BindKind::Leaf | BindKind::Node => delta,
                    BindKind::Macro => self.macro_dt,
                };
                // Taken from the map's buffer and given back below; a map
                // applied recursively (it is not) would find it empty.
                let mut out = std::mem::take(&mut *m.out.lock().unwrap_or_else(|e| e.into_inner()));
                out.clear();
                // The node's bind_dt (D132).
                let pb: Vec<f64>;
                let p: &[f64] = if m.binds.is_empty() {
                    params
                } else {
                    let mut q = params.to_vec();
                    for &(i, k) in &m.binds {
                        q[i] = match k {
                            BindKind::Macro => self.macro_dt,
                            _ => delta,
                        };
                    }
                    pb = q;
                    &pb
                };
                let (eval_time, replay_mask) = match self.recorded(&path)? {
                    Some(TapeRecord::Map {
                        eval_time, mask, ..
                    }) => (*eval_time, Some(mask)),
                    Some(_) => {
                        return Err(Error::Run(format!("replay: {path} is not a map record")))
                    }
                    None => {
                        let t = t0.max(self.min_map_time);
                        ((t.to_bits() != t0.to_bits()).then_some(t), None)
                    }
                };
                let t = eval_time.unwrap_or(t0);
                let mut mask = replay_mask.cloned().unwrap_or_default();
                let local_map = m
                    .only
                    .as_ref()
                    .and_then(|_| crate::planned::PlannedMap::of(m.op.as_ref()));
                if let Some(map) = local_map {
                    map.apply_among(&mut out, &m.writes, u, p, t);
                } else {
                    out.extend_from_slice(u);
                    if let Some(mask) = replay_mask {
                        m.op.apply_frozen(&mut out, u, p, t, dt, mask);
                    } else {
                        m.op.apply(&mut out, u, p, t, dt, &mut mask);
                    }
                }
                // D146: parameter targets, from the same pre-map state.
                if !m.op.param_writes().is_empty() {
                    let mut pn = self.p.to_vec();
                    m.op.apply_params(&mut pn, u, p, t, dt);
                    check_fixed_parameters(self.problem, &pn)?;
                    self.p = ExecParams::Owned(Arc::new(pn));
                }
                if let Some(adj) = &mut self.adj {
                    adj.push(CompactAdjRecord::Other(AdjRecord::Map {
                        map: *idx,
                        u_before: u.to_vec(),
                        t,
                        dt,
                        mask: mask.clone(),
                    }));
                }
                if local_map.is_some() {
                    for (&j, &value) in m.writes.iter().zip(&out) {
                        u[j] = value;
                    }
                } else {
                    for &j in m.only.as_deref().unwrap_or(&m.writes) {
                        u[j] = out[j];
                    }
                }
                *m.out.lock().unwrap_or_else(|e| e.into_inner()) = out;
                self.tape_out.push(TapeRecord::Map {
                    path,
                    // The interval boundary serves subcycle replay.
                    t: t0,
                    dt,
                    mask,
                    eval_time,
                });
            }
            SNode::Sequence {
                children,
                increments,
                ..
            } => {
                self.exec_sequence(
                    children,
                    increments.as_ref(),
                    0..children.len(),
                    &mut Vec::new(),
                    u,
                    t0,
                    t1,
                )?;
            }
            SNode::Solve { id, idx } => {
                let path = self.path(id);
                let s = &self.sched.solves[*idx];
                let params = increment_params.unwrap_or(&self.p);
                let solved;
                let (z, last_pass) = match self.recorded(&path)? {
                    // Replay: the recorded converged unknowns, bit for bit, on
                    // the replay for the reverse pass; at perturbed inputs the
                    // recorded active set held and the free rows converged
                    // to roundoff (spec/adjoint.md §4.6, §7.2; D127).
                    Some(TapeRecord::Solve {
                        z,
                        active,
                        recover,
                        last_pass,
                        ..
                    }) => {
                        let uf: Vec<f64> = u.iter().map(|x| x.to_f64()).collect();
                        let z = if let Some(adj) = &mut self.adj {
                            adj.push(CompactAdjRecord::Other(AdjRecord::Solve {
                                solve: *idx,
                                u_before: uf,
                                t: t0,
                                z: z.clone(),
                                active: active.clone(),
                                recover: recover.clone(),
                            }));
                            z.clone()
                        } else if self.tight_newton {
                            let (held, up) = crate::algebraic::held_set(&s.info, active);
                            let (pp, _) = crate::algebraic::recorded_scaling(
                                &s.method, recover, &s.pnames, params,
                            );
                            let r = Residual {
                                ops: &s.ops,
                                dofs: &s.info.dofs,
                                u: &uf,
                                t: t0,
                                team: None,
                            };
                            crate::algebraic::replay_held_with_entries(
                                &r,
                                Some(&s.entries),
                                &s.info,
                                z,
                                &pp,
                                &held,
                                &up,
                            )?
                        } else {
                            z.clone()
                        };
                        (Cow::Owned(z), last_pass.clone())
                    }
                    Some(_) => {
                        return Err(Error::Run(format!("replay: {path} is not a solve record")))
                    }
                    None => {
                        let started = match self.started.take() {
                            Some(started) => Some(started),
                            None => self.solve_in_lanes(*idx, u, t0, params)?,
                        };
                        // In a group the solve works on the model state
                        // itself, so that a cell's solve costs the same
                        // whatever the size of the domain.
                        let in_place = crate::planned::in_cell_scope();
                        let o = self.solve_at(*idx, u, t0, in_place, |a| {
                            run_solve_with_entries(
                                a.r,
                                Some(&s.entries),
                                &s.info,
                                params,
                                &s.pnames,
                                &s.method,
                                a.warm,
                                a.initial,
                                id,
                                started,
                            )
                        });
                        solved = o?;
                        let o = &*solved;
                        if !o.ok {
                            return Err(self.invocation_error(
                                id,
                                &path,
                                format!("solve node {id} ("),
                                &format!(") did not converge at t = {t0} (SolveFailure)"),
                            ));
                        }
                        let active = crate::algebraic::active_sets(&s.info, o);
                        // Each target's values at the elements the node
                        // writes (spec/tape.md §2): its group's.
                        let mut last_pass = Vec::new();
                        for (k, (_, pairs)) in s.last_pass.iter().enumerate() {
                            for &(e, _) in pairs {
                                last_pass.push(o.last_pass_at(k, e).ok_or_else(|| {
                                    self.invocation_error(
                                        id,
                                        &path,
                                        format!("solve node {id} ("),
                                        "): the relax last_pass values are shorter than its targets",
                                    )
                                })?);
                            }
                        }
                        self.tape_out.push(TapeRecord::Solve {
                            path: path.clone(),
                            t: t0,
                            dt: delta,
                            z: o.z.clone(),
                            iterations: o.iterations,
                            recover: o.recover.clone(),
                            active,
                            last_pass: last_pass.clone(),
                        });
                        (Cow::Borrowed(&o.z[..]), last_pass)
                    }
                };
                if self.replay.is_some() {
                    if let Some(TapeRecord::Solve {
                        iterations,
                        recover,
                        active,
                        ..
                    }) = self.recorded(&path)?
                    {
                        self.tape_out.push(TapeRecord::Solve {
                            path: path.clone(),
                            t: t0,
                            dt: delta,
                            z: z.to_vec(),
                            iterations: *iterations,
                            recover: recover.clone(),
                            active: active.clone(),
                            last_pass: last_pass.clone(),
                        });
                    }
                }
                for (&j, &v) in s.info.dofs.iter().zip(&*z) {
                    u[j] = T::from_f64(v);
                }
                // D221: each `last_pass` target from its observed at the
                // iterate each block's last pass started from.
                let targets = || s.last_pass.iter().flat_map(|(_, pairs)| pairs);
                if last_pass.len() != targets().count() {
                    return Err(self.invocation_error(
                        id,
                        &path,
                        format!("solve node {id} ("),
                        "): the relax last_pass values are not one per element of its targets",
                    ));
                }
                for (&(_, j), &v) in targets().zip(&last_pass) {
                    u[j] = T::from_f64(v);
                }
            }
            SNode::Strang { children, .. } => {
                // c₁(Δ/2) … cₙ₋₁(Δ/2) cₙ(Δ) cₙ₋₁(Δ/2) … c₁(Δ/2) (run-config §4.7).
                // *Reading:* the first halves cover [t, tm], the middle child
                // [t, t+Δ] and the second halves [tm, t+Δ], tm = t + Δ/2.
                let tm = t0 + delta / 2.0;
                let n = children.len();
                for c in &children[..n - 1] {
                    self.exec(c, u, t0, tm, false)?;
                }
                self.exec(&children[n - 1], u, t0, t1, false)?;
                for c in children[..n - 1].iter().rev() {
                    self.exec(c, u, tm, t1, false)?;
                }
            }
            SNode::Every {
                id,
                child,
                period,
                phase,
            } => {
                if next_firing(*period, *phase, t0) < t1 {
                    let a = self.every_last.get(id).copied().unwrap_or(self.t_start);
                    let min_map_time = self.min_map_time;
                    self.min_map_time = min_map_time.max(t0);
                    let result = self.exec(child, u, a, t1, false);
                    self.min_map_time = min_map_time;
                    result?;
                    self.every_last.insert(id.clone(), t1);
                }
            }
            SNode::AdaptiveSubcycle {
                id,
                child,
                limits,
                after,
            } => {
                let path = self.path(id);
                let spec = &self.sched.limits[*limits];
                let (mut a, mut n) = (t0, 0usize);
                let chords = crate::kept_chord::KeptChordScope::enter();
                let replay_count = if *after > 0 {
                    match self.recorded(&path)? {
                        Some(TapeRecord::Subcycle { n, .. }) => Some(*n),
                        None => None,
                        Some(_) => {
                            return Err(Error::Run(format!(
                                "replay: {path} is not a subcycle record"
                            )))
                        }
                    }
                } else {
                    None
                };
                while a != t1 {
                    if *after > 0 {
                        let SNode::Sequence {
                            children,
                            increments,
                            ..
                        } = child.as_ref()
                        else {
                            unreachable!("a subcycle's after needs a sequence child");
                        };
                        let mut history = Vec::new();
                        let r0 = self.tape_out.len();
                        let recorded_end = match replay_count {
                            Some(count) if n >= count => {
                                return Err(Error::Run(format!(
                                    "replay: subcycle {path} ended early"
                                )));
                            }
                            Some(count) if n + 1 == count => Some(t1),
                            Some(_) => {
                                // The next leading node, a solve or a map,
                                // carries the exact boundary, including when
                                // t + dt would round to another value.
                                let id = children[0].id();
                                let next = invocation_path(
                                    self.macro_index,
                                    id,
                                    self.occ.get(id).copied().unwrap_or(0) + 1,
                                );
                                match self.recorded(&next)? {
                                    Some(TapeRecord::Solve { t, .. } | TapeRecord::Map { t, .. })
                                        if a < *t && *t < t1 =>
                                    {
                                        Some(*t)
                                    }
                                    _ => return Err(Error::Run(format!("replay: {next} is not a leading node's record at the next substep boundary"))),
                                }
                            }
                            None => None,
                        };
                        self.exec_sequence(
                            children,
                            increments.as_ref(),
                            0..*after,
                            &mut history,
                            u,
                            a,
                            recorded_end.unwrap_or(a),
                        )?;
                        let b = if let Some(b) = recorded_end {
                            b
                        } else {
                            // Run the leading nodes before the limits and stamp
                            // their elapsed time once the substep is known.
                            self.handed_before_limits(child, *after, u, a)?;
                            let (h, _, isstop) = spec.step(u, &self.p, a, t1, "remaining")?;
                            let b = if isstop { t1 } else { a + h };
                            stamp_lead(&mut self.tape_out[r0..], b - a);
                            b
                        };
                        self.exec_sequence(
                            children,
                            increments.as_ref(),
                            *after..children.len(),
                            &mut history,
                            u,
                            a,
                            b,
                        )?;
                        chords.accept();
                        a = b;
                        n += 1;
                        continue;
                    }
                    self.handed_before_limits(child, 0, u, a)?;
                    let (h, _, isstop) = spec.step(u, &self.p, a, t1, "remaining")?;
                    let b = if isstop { t1 } else { a + h };
                    self.exec(child, u, a, b, false)?;
                    chords.accept();
                    a = b;
                    n += 1;
                }
                self.check_subcycle(&path, t0, delta, n, "the replay")?;
                self.tape_out.push(TapeRecord::Subcycle {
                    path,
                    t: t0,
                    dt: delta,
                    n,
                    groups: None,
                });
            }
            SNode::GroupedSubcycle {
                id,
                sets,
                groups,
                limits,
                after,
                tolerance,
            } => {
                let path = self.path(id);
                if self.replay.is_some() {
                    return Err(Error::Unimplemented(format!(
                        "replay: subcycle {path} has group or tolerance, whose replay is not implemented (unsupported_subcycle_adjoint)"
                    )));
                }
                if tolerance.is_none() && limits.is_none() {
                    return Err(Error::Config(format!(
                        "subcycle {id}: neither limits nor tolerance"
                    )));
                }
                let (threads, lanes) = self.group_shape(groups);
                let concurrent = self.groups_concurrent(groups);
                let lockstep =
                    self.group_lockstep(groups, *after, limits, tolerance.as_ref(), threads, lanes);
                let pooled = self
                    .sched
                    .group_pooled
                    .load(std::sync::atomic::Ordering::Relaxed);
                let lanes = if lockstep.is_some() || pooled {
                    lanes
                } else {
                    1
                };
                let _profile = crate::profile::group(id, groups.len());
                // Keep the post-map vector alive even if a serial group
                // replaces its parameters. Unchanged macro-step parameters
                // already have a scope.
                let p = self.p.clone();
                let _params = match &p {
                    ExecParams::Owned(p) if !crate::planned::ParamScope::has_binding_buffers(p) => {
                        Some(crate::planned::ParamScope::enter_with_binding_buffers(
                            p,
                            has_array_parameters(&self.problem.param_names),
                        ))
                    }
                    _ => None,
                };
                let counts = if (threads > 1 || lanes > 1) && concurrent {
                    self.groups_parallel(
                        groups,
                        sets,
                        *after,
                        limits,
                        tolerance.as_ref(),
                        threads,
                        lanes,
                        lockstep.as_ref(),
                        u,
                        t0,
                        t1,
                    )?
                } else {
                    let mut counts = Vec::with_capacity(groups.len());
                    for (g, gr) in groups.iter().enumerate() {
                        counts.push(self.run_group(
                            gr,
                            g,
                            sets,
                            *after,
                            limits,
                            tolerance.as_ref(),
                            u,
                            t0,
                            t1,
                        )?);
                    }
                    counts
                };
                self.tape_out.push(TapeRecord::Subcycle {
                    path,
                    t: t0,
                    dt: delta,
                    n: counts.iter().sum(),
                    groups: Some(counts),
                });
            }
            SNode::Subcycle { id, child, n } => {
                let path = self.path(id);
                // Substep i covers [t0 + i·δ, t0 + (i+1)·δ], the last ending at t1.
                let hs = delta / *n as f64;
                let chords = crate::kept_chord::KeptChordScope::enter();
                for k in 0..*n {
                    let a = t0 + k as f64 * hs;
                    let b = if k + 1 == *n {
                        t1
                    } else {
                        t0 + (k + 1) as f64 * hs
                    };
                    self.exec(child, u, a, b, false)?;
                    chords.accept();
                }
                self.check_subcycle(&path, t0, delta, *n, "the schedule")?;
                self.tape_out.push(TapeRecord::Subcycle {
                    path,
                    t: t0,
                    dt: delta,
                    n: *n,
                    groups: None,
                });
            }
        }
        Ok(())
    }
}

/// The adjoint functional (spec/adjoint.md §2.1), resolved against a problem.
#[derive(Debug, Clone)]
pub struct FunctionalSpec {
    /// DOFs reduced over.
    pub dofs: Vec<usize>,
    /// Weight of each DOF: 1 for `sum`, `1/|dofs|` for `mean`.
    pub weight: f64,
    /// Observation times (macro-step boundaries) of the point terms.
    pub times: Vec<f64>,
    /// `over: "time"`: the functional is the integral term `∫ ψ dt` with
    /// `ψ(u) = φ(u)`, integrated as an auxiliary state by the root leaf
    /// (spec/adjoint.md §2.1, D26, D39).
    pub integral: bool,
}

impl FunctionalSpec {
    /// `φ(u)`.
    pub fn phi<T: Scalar>(&self, u: &[T]) -> f64 {
        let mut s = 0.0;
        for &j in &self.dofs {
            s += self.weight * u[j].to_f64();
        }
        s
    }
}

/// A configured run: problem, schedule, interval, macro step, outputs and
/// the adjoint settings.
pub struct RunSpec<T: Scalar> {
    pub problem: ToyProblem<T>,
    pub schedule: Schedule<T>,
    pub tspan: (f64, f64),
    pub macro_dt: f64,
    /// Output times, ascending.
    pub output_times: Vec<f64>,
    pub(crate) planned_output: Option<earthsci_integrator_planner::output::Output>,
    /// The times a root leaf that substeps stops at, ascending: the output
    /// times and the other tstops (the plan's forcing epochs,
    /// spec/operator-interface.md §8.4.3).
    pub stop_times: Vec<f64>,
    /// The tstops given besides the output times (a plan's forcing refresh
    /// times), ascending: a step ending at one does not reuse its last
    /// stage.
    pub refresh_times: Vec<f64>,
    /// Macro-step boundaries `t0 … t_f`.
    pub bounds: Vec<f64>,
    /// The reason for each macro step's size.
    pub reasons: Vec<&'static str>,
    /// `step.limits` (spec/run-config.md §5, D132): the macro steps are
    /// then found from the state as the run goes (`bounds` is `[t0]`), and
    /// land on every one of `limit_stops` (the tstops, `t_f` last).
    pub limits: Option<LimitSpec>,
    pub limit_stops: Vec<f64>,
    pub functional: Option<FunctionalSpec>,
    pub wrt_u0: bool,
    /// Per parameter: whether its gradient is requested.
    pub wrt_p: Vec<bool>,
    /// The data-fed parameters whose gradients are requested
    /// (`forcing:` entries of `wrt`, D286), ascending.
    pub wrt_forcing: Vec<String>,
    /// Whether a forward run keeps its history: a checkpoint at every
    /// macro-step boundary and the whole tape (spec/tape.md §4), which a
    /// replay or the adjoint needs. Default `false`. Adjoint runs and
    /// replays keep history automatically. Set this to `true` to record
    /// history for later replay or inspection.
    pub history: bool,
    /// Collect summaries of algebraic solves that converged through recovery.
    pub record_recoveries: bool,
    /// Store history with checkpoints in a temporary file in this existing
    /// directory. The file lives as long as any clone of the result. The
    /// tape is still kept in memory.
    pub checkpoint_dir: Option<PathBuf>,
    /// The stepper a forward run uses ([`crate::xla_step`]): the schedule
    /// interpreter (the default) or the whole step lowered to XLA. Set from
    /// the run config's `backend` (run-config §7.5, D202) when the spec is
    /// built.
    pub backend: crate::xla_step::StepBackend,
    compiler: earthsci_ast::Compiler,
    /// Restart files (spec/run-config.md §7.3, D198): where a forward run
    /// writes them, at which macro-step boundaries, and the file it starts
    /// from. Its times are tstops. A replay neither reads nor writes them.
    pub restart: Option<RestartSpec>,
}

/// Where a forward run starts when it does not start at `t0`: a checkpoint
/// and the step counts and stream positions before it (D198).
struct Start<T> {
    cp: Checkpoint<T>,
    counts: [u64; 3],
    sinks: Option<Vec<SinkPosition>>,
}

/// The result of a forward run or a replay.
#[derive(Debug, Clone)]
pub struct ForwardRun<T> {
    /// `(t, u)` at each output time.
    pub outputs: Vec<(f64, Vec<T>)>,
    pub tape: Tape,
    /// Successful solve recoveries in execution order, when requested.
    pub recoveries: Vec<SolveRecovery>,
    /// In-memory checkpoints. For a run without history or with disk-backed
    /// history, holds only the endpoints. Use [Self::checkpoint] for access
    /// to all stored boundaries regardless of storage.
    pub checkpoints: Vec<Checkpoint<T>>,
    disk_checkpoints: Option<FileCheckpoints>,
    pub accepted: u64,
    pub rejected: u64,
    pub rhs_calls: u64,
    /// `q(t_f)`, the integrated auxiliary state of a functional over `time`
    /// (zero otherwise).
    pub integral: f64,
}

/// A solve that converged after taking one or more recovery actions.
#[derive(Debug, Clone)]
pub struct SolveRecovery {
    pub path: String,
    pub t: f64,
    pub iterations: usize,
    pub recover: Vec<String>,
}

impl<T> ForwardRun<T> {
    /// Assemble a run from data already held in memory.
    ///
    /// Callers migrating from a `ForwardRun` struct literal can pass the same
    /// fields here. Pass at least one checkpoint, with finite times in
    /// nondecreasing order. The last checkpoint provides the final state.
    ///
    /// ```
    /// use earthsci_integrator::schedule::ForwardRun;
    /// use earthsci_integrator::tape::{Checkpoint, Tape};
    /// use std::collections::HashMap;
    ///
    /// let initial = Checkpoint {
    ///     macro_index: 0,
    ///     t: 0.0,
    ///     u: vec![1.0_f64],
    ///     leaves: Vec::new(),
    ///     p: Vec::new(),
    ///     every: HashMap::new(),
    /// };
    /// let run = ForwardRun::from_memory(
    ///     vec![(initial.t, initial.u.clone())],
    ///     Tape::default(),
    ///     vec![initial],
    ///     0,
    ///     0,
    ///     0,
    ///     0.0,
    /// )?;
    /// assert_eq!(run.final_state(), &[1.0]);
    /// # Ok::<(), earthsci_integrator::Error>(())
    /// ```
    pub fn from_memory(
        outputs: Vec<(f64, Vec<T>)>,
        tape: Tape,
        checkpoints: Vec<Checkpoint<T>>,
        accepted: u64,
        rejected: u64,
        rhs_calls: u64,
        integral: f64,
    ) -> Result<Self, Error> {
        if checkpoints.is_empty() {
            return Err(Error::Run(
                "a forward run needs at least one checkpoint".into(),
            ));
        }
        if checkpoints.iter().any(|cp| !cp.t.is_finite())
            || checkpoints.windows(2).any(|pair| pair[0].t > pair[1].t)
        {
            return Err(Error::Run(
                "checkpoint times must be finite and nondecreasing".into(),
            ));
        }
        Ok(Self {
            outputs,
            tape,
            recoveries: Vec::new(),
            checkpoints,
            disk_checkpoints: None,
            accepted,
            rejected,
            rhs_calls,
            integral,
        })
    }
}

impl<T: Scalar> ForwardRun<T> {
    /// The end state.
    pub fn final_state(&self) -> &[T] {
        &self.checkpoints.last().expect("a run has checkpoints").u
    }

    /// Number of stored checkpoints, including endpoints.
    pub fn checkpoint_count(&self) -> usize {
        self.disk_checkpoints
            .as_ref()
            .map_or(self.checkpoints.len(), |file| file.boundaries.len())
    }

    /// Read the checkpoint at the given zero-based position in storage.
    pub fn checkpoint(&self, index: usize) -> Result<Cow<'_, Checkpoint<T>>, Error> {
        if let Some(file) = &self.disk_checkpoints {
            return file.read(index).map(Cow::Owned);
        }
        self.checkpoints
            .get(index)
            .map(Cow::Borrowed)
            .ok_or_else(|| Error::Run(format!("checkpoint {index} is out of bounds")))
    }

    pub(crate) fn checkpoint_at_time(&self, t: f64) -> Result<Cow<'_, Checkpoint<T>>, Error> {
        let compare = |time: f64| time.partial_cmp(&t).unwrap_or_else(|| time.total_cmp(&t));
        let index = match &self.disk_checkpoints {
            Some(file) => file.boundaries.binary_search_by(|&(time, _)| compare(time)),
            None => self.checkpoints.binary_search_by(|cp| compare(cp.t)),
        };
        self.checkpoint(index.map_err(|_| Error::Run(format!("no state at observation time {t}")))?)
    }

    fn save_checkpoint(&mut self, checkpoint: Checkpoint<T>, endpoint: bool) -> Result<(), Error> {
        if let Some(file) = &mut self.disk_checkpoints {
            file.push(&checkpoint)?;
        }
        if endpoint || self.disk_checkpoints.is_none() {
            self.checkpoints.push(checkpoint);
        }
        Ok(())
    }
}

impl<T: Scalar> RunSpec<T> {
    /// Builds a run from a run config, an interval and output times
    /// (default: the interval end).
    pub fn new(rc: &RunConfig, tspan: (f64, f64), saveat: Option<&[f64]>) -> Result<Self, Error> {
        let problem: ToyProblem<T> = crate::toy::toy_problem(&rc.model)?;
        if rc.operators.is_some() {
            return Err(Error::Config(
                "a toy problem's operators exist under their names; the run config has no operators key (spec/toy-problems.md)".into(),
            ));
        }
        Self::with_problem(problem, rc, tspan, saveat)
    }

    /// Builds a run of `rc`'s schedule and step against a problem already
    /// built: a toy problem, or the operators of a plan
    /// ([`crate::planned`]). `rc.model` and `rc.operators` are not read.
    /// The forcing refresh times of the problem's operators
    /// ([`Operator::forcing_refresh_times`](crate::operator::Operator::forcing_refresh_times))
    /// are tstops, as [`with_problem_and_tstops`](Self::with_problem_and_tstops) takes them.
    pub fn with_problem(
        problem: ToyProblem<T>,
        rc: &RunConfig,
        tspan: (f64, f64),
        saveat: Option<&[f64]>,
    ) -> Result<Self, Error> {
        Self::with_problem_and_tstops(problem, rc, tspan, saveat, &[])
    }

    /// [`RunSpec::with_problem`] with further tstops `tstops` inside
    /// `(t0, t_f]` that are not output times: a plan's `forcing_refresh`
    /// times (spec/run-config.md §5, spec/operator-interface.md §8.4.3).
    /// Like output times, each must fall on a macro-step boundary under a
    /// fixed `step.dt`, or inside a root leaf that substeps to land on it
    /// (rule 9).
    pub fn with_problem_and_tstops(
        problem: ToyProblem<T>,
        rc: &RunConfig,
        tspan: (f64, f64),
        saveat: Option<&[f64]>,
        tstops: &[f64],
    ) -> Result<Self, Error> {
        if rc.partition.is_some() {
            return Err(Error::Unimplemented(
                "run config key \"partition\" at M1".into(),
            ));
        }
        if rc.precision.is_some() {
            return Err(Error::Unimplemented(format!(
                "run config key \"precision\" without a plan: {}",
                crate::F64_ONLY
            )));
        }
        // The filesystem plan loader puts the resolved wire format in the
        // existing output slot. Raw run-config sinks still need planning.
        let mut planned_output: Option<earthsci_integrator_planner::output::Output> =
            match &rc.output {
                Some(o) if o.get("time_units").is_some() => Some(
                    serde_json::from_value(o.clone())
                        .map_err(|e| Error::Config(format!("plan output: {e}")))?,
                ),
                Some(_) => {
                    return Err(Error::Unimplemented(
                        "run config key \"output\" at M1".into(),
                    ))
                }
                None => None,
            };
        // The plan's resolved restart (spec/plan.md §7.3, D198); a run
        // config's own `restart` needs the planner to resolve it.
        let restart = match &rc.restart {
            Some(r) if r.get("times").is_some() => Some(RestartSpec::from_plan(r)?),
            Some(_) => {
                return Err(Error::Unimplemented(
                    "run config key \"restart\" without a plan (the planner resolves it, spec/plan.md §7.3)".into(),
                ))
            }
            None => None,
        };
        if restart.is_some() && rc.adjoint.is_some() {
            return Err(Error::Config(
                "restart resumes a forward run; an adjoint run keeps its own checkpoints".into(),
            ));
        }
        let step = rc.step.clone().unwrap_or_default();
        // spec/run-config.md §5 (D132): limits, the resolution (which also
        // floors adaptive subcycles' substeps, §4.8), multiples as tstops.
        let resolution = step.resolution.as_ref().map(parse_duration).transpose()?;
        let mut limits = match &step.limits {
            Some(l) => {
                if step.dt.is_some() {
                    return Err(Error::Config("step has both dt and limits".into()));
                }
                let mut s = LimitSpec::parse(l, &problem, "step")?;
                s.resolution = resolution;
                Some(s)
            }
            None => None,
        };
        let macro_dt = match (&step.dt, &limits) {
            (Some(v), _) => parse_duration(v)?,
            (None, Some(_)) => f64::NAN,
            (None, None) => {
                return Err(Error::Unimplemented(
                    "a step without dt or limits (the root leaf's steps as macro steps, D49) is not implemented".into(),
                ))
            }
        };

        // The schedule first, so a leaf whose method is not implemented is
        // what a refusal names.
        let needs = Needs {
            adjoint: rc.adjoint.is_some(),
            wrt_p: rc.adjoint.as_ref().is_some_and(|a| {
                a.wrt
                    .iter()
                    .any(|w| w.starts_with("params:") || w.starts_with("fields:"))
            }),
        };
        let mut schedule = Schedule::from_value(&rc.schedule, &problem, needs)?;
        if needs.adjoint && !every_nodes(&schedule.root).is_empty() {
            return Err(Error::Unimplemented(
                "the adjoint through an every node is not implemented in the Rust runtime".into(),
            ));
        }
        if needs.adjoint
            && schedule
                .maps
                .iter()
                .any(|m| !m.op.param_writes().is_empty())
        {
            return Err(Error::Unimplemented(
                "the adjoint through a map with parameter targets is not implemented (D146)".into(),
            ));
        }
        for l in schedule.limits.iter_mut().filter(|l| !l.own_resolution) {
            l.resolution = resolution;
        }
        match (&step.after, &mut limits) {
            (Some(a), Some(l)) => {
                l.after = after_count(&schedule.root, a, "step.after", &schedule.maps)?
            }
            (Some(_), None) => {
                return Err(Error::Config(
                    "step.after needs step.limits (spec/run-config.md §5)".into(),
                ))
            }
            _ => {}
        }

        // Adjoint settings.
        let mut wrt_u0 = false;
        let mut wrt_forcing: Vec<String> = Vec::new();
        let mut wrt_p = vec![false; problem.p.len()];
        let mut functional = None;
        // Output times: exactly `saveat`, default the end alone; the end is
        // not added to a list that omits it. The initial state is always
        // reported first, so a listed t0 adds nothing; a time outside
        // [t0, t_f] is refused (run-config §7.3).
        let mut out_times: Vec<f64> = match saveat {
            Some(s) => s.to_vec(),
            None => planned_output
                .as_ref()
                .map_or_else(|| vec![tspan.1], |o| o.times.clone()),
        };
        if let Some(x) = out_times.iter().find(|x| !(tspan.0..=tspan.1).contains(*x)) {
            return Err(Error::Config(format!(
                "output time {x} is outside [{}, {}]",
                tspan.0, tspan.1
            )));
        }
        out_times.retain(|&x| x != tspan.0);
        out_times.sort_by(f64::total_cmp);
        out_times.dedup();
        if let Some(adj) = &rc.adjoint {
            // Parameters bound by bind_dt are tape constants (spec/adjoint.md §5.8).
            let mut bound = vec![false; problem.p.len()];
            for l in &schedule.leaves {
                for &(i, _) in &l.binds {
                    bound[i] = true;
                }
            }
            for w in &adj.wrt {
                if w == "u0" {
                    wrt_u0 = true;
                } else if let Some(pat) = w.strip_prefix("params:") {
                    // A name refers to one parameter, refused when bound
                    // (run-config §8 rule 11); a pattern skips bound ones.
                    // A gridded field's elements (`x[k]`) are `fields:`'s.
                    let is_pattern = pat == "numeric" || pat.contains('*');
                    let mut any = false;
                    for (i, name) in problem.param_names.iter().enumerate() {
                        if name.contains('[') {
                            continue;
                        }
                        if pat == "numeric" || glob(pat, name) {
                            if bound[i] {
                                if !is_pattern {
                                    return Err(Error::Config(format!(
                                        "wrt {w:?} names a parameter bound by bind_dt, a constant of the frozen tape (run-config §8 rule 11, spec/adjoint.md §5.8)"
                                    )));
                                }
                                continue;
                            }
                            wrt_p[i] = true;
                            any = true;
                        }
                    }
                    if !any {
                        return Err(Error::Config(format!("wrt {w:?} matches nothing")));
                    }
                } else if let Some(pat) = w.strip_prefix("fields:") {
                    // A gridded field (spec/adjoint.md §6.3, D279): its
                    // elements, which a planned problem holds as parameters
                    // `x[k]` when it was loaded with the field
                    // (`DataOptions::fields`).
                    let mut any = false;
                    for (i, name) in problem.param_names.iter().enumerate() {
                        let Some((field, _)) = name.split_once('[') else {
                            continue;
                        };
                        if glob(pat, field) && !bound[i] {
                            wrt_p[i] = true;
                            any = true;
                        }
                    }
                    if !any {
                        return Err(Error::Config(format!(
                            "wrt {w:?} matches no field of the problem (a planned problem holds a field when loaded with it, DataOptions::fields)"
                        )));
                    }
                } else if let Some(pat) = w.strip_prefix("forcing:") {
                    // A data-fed parameter some operator reads (spec/adjoint.md
                    // §6.3, D286): its gradient per provider record.
                    let read = crate::planned::forcing_read(
                        &schedule,
                        problem.initial_condition.as_deref(),
                    );
                    let hit: Vec<&String> = read.iter().filter(|n| glob(pat, n)).collect();
                    if hit.is_empty() {
                        return Err(Error::Config(format!(
                            "wrt {w:?} matches no data-fed parameter the run reads"
                        )));
                    }
                    wrt_forcing.extend(hit.into_iter().cloned());
                } else {
                    return Err(Error::Config(format!(
                        "wrt {w:?} is not u0, params:, fields: or forcing: (spec/run-config.md §8)"
                    )));
                }
            }
            check_shard_recording(&schedule, &problem.param_names)?;
            wrt_forcing.sort();
            wrt_forcing.dedup();
            if wrt_p.iter().any(|&selected| selected) {
                for leaf in &schedule.leaves {
                    for op in &leaf.ops {
                        let missing = op
                            .as_any()
                            .and_then(|op| op.downcast_ref::<crate::planned::PlannedOperator>())
                            .and_then(|op| op.missing_parameter_column(&wrt_p));
                        if let Some(k) = missing {
                            return Err(Error::Config(format!(
                                "leaf {}: operator {}: parameter {:?} is outside the plan's adjoint parameter axis",
                                leaf.id, op.name(), problem.param_names[k]
                            )));
                        }
                    }
                }
            }
            if !wrt_forcing.is_empty() {
                for leaf in &schedule.leaves {
                    if leaf.scope.is_some() {
                        return Err(Error::Unimplemented(format!(
                            "leaf {}: a gradient with respect to forcing (adjoint.wrt \"forcing:\") is not implemented for a dt_scope shard leaf",
                            leaf.id
                        )));
                    }
                    for (k, op) in leaf.ops.iter().enumerate() {
                        let in_w = leaf.imex_implicit.get(k).copied().unwrap_or(true);
                        let missing = op
                            .as_any()
                            .and_then(|op| op.downcast_ref::<crate::planned::PlannedOperator>())
                            .and_then(|op| {
                                op.missing_forcing_product(&leaf.method, in_w, &wrt_forcing)
                            });
                        if let Some(kind) = missing {
                            return Err(Error::Config(format!(
                                "leaf {}: operator {} reads a parameter of the forcing gradient and does not provide {kind}, which the adjoint needs",
                                leaf.id, op.name()
                            )));
                        }
                    }
                }
            }
            let f = &adj.functional;
            let (name, mean) = match (&f.sum, &f.mean) {
                (Some(s), None) => (s, false),
                (None, Some(m)) => (m, true),
                _ => {
                    return Err(Error::Config(
                        "functional needs exactly one of sum and mean".into(),
                    ))
                }
            };
            let unknown_quantity = || {
                Error::Config(format!(
                    "functional quantity {name:?} is not a variable of {}",
                    problem.name
                ))
            };
            let planned_shape = match (problem.extents.get(name), problem.shapes.get(name)) {
                (Some((start, ext)), Some(sets)) if !sets.is_empty() && sets.len() == ext.len() => {
                    Some((*start, ext, sets))
                }
                _ => None,
            };
            let dofs: Vec<usize> = if let (Some(wh), Some((start, ext, sets))) =
                (&f.where_, planned_shape)
            {
                let len = ext.iter().product::<usize>();
                if len == 0 {
                    return Err(unknown_quantity());
                }
                // A plan's array variable: its cells column-major over its
                // index sets, the first fastest; `where` keeps the cells
                // inside each named set's 1-based inclusive range
                // (spec/run-config.md §7.2).
                let mut keep: Vec<(usize, usize)> = ext.iter().map(|&e| (1, e)).collect();
                for (set, sel) in wh {
                    let d = sets.iter().position(|s| s == set).ok_or_else(|| {
                        Error::Config(format!(
                            "functional variable {name} has no index set {set:?} (its sets: {})",
                            sets.join(", ")
                        ))
                    })?;
                    let index = |v: &serde_json::Value| {
                        if let Some(i) = v.as_u64() {
                            return usize::try_from(i).ok();
                        }
                        let i = v.as_f64()?;
                        // Use an exclusive upper bound since usize::MAX
                        // can round up when converted to f64.
                        (i >= 1.0 && i < usize::MAX as f64 + 1.0 && i.fract() == 0.0)
                            .then_some(i as usize)
                    };
                    let range = match sel {
                        serde_json::Value::Array(a) if a.len() == 2 => {
                            index(&a[0]).zip(index(&a[1]))
                        }
                        v => index(v).map(|i| (i, i)),
                    };
                    match range {
                        Some((lo, hi)) if 1 <= lo && lo <= hi && hi <= ext[d] => keep[d] = (lo, hi),
                        _ => {
                            return Err(Error::Config(format!(
                                "where {set} = {sel} is out of range"
                            )))
                        }
                    }
                }
                (start..start + len)
                    .filter(|&j| {
                        let mut rem = j - start;
                        ext.iter().zip(&keep).all(|(&e, &(lo, hi))| {
                            let i = rem % e + 1;
                            rem /= e;
                            lo <= i && i <= hi
                        })
                    })
                    .collect()
            } else {
                let mut dofs: Vec<usize> = (0..problem.n)
                    .filter(|&j| problem.variables[j] == *name)
                    .collect();
                if dofs.is_empty() {
                    return Err(unknown_quantity());
                }
                for (set, sel) in f.where_.iter().flatten() {
                    let cells = match (set.as_str(), &problem.cells) {
                        ("cell", Some(c)) => c,
                        _ => {
                            return Err(Error::Config(format!(
                                "{} has no index set {set:?}",
                                problem.name
                            )))
                        }
                    };
                    let (lo, hi) = match sel {
                        serde_json::Value::Number(n) => {
                            let i = n.as_u64().unwrap_or(0) as usize;
                            (i, i)
                        }
                        serde_json::Value::Array(a) if a.len() == 2 => (
                            a[0].as_u64().unwrap_or(0) as usize,
                            a[1].as_u64().unwrap_or(0) as usize,
                        ),
                        _ => return Err(Error::Config(format!("where {set}: {sel}"))),
                    };
                    // 1-based, inclusive.
                    dofs.retain(|&j| cells[j] + 1 >= lo && cells[j] < hi);
                }
                dofs
            };
            let weight = if mean { 1.0 / dofs.len() as f64 } else { 1.0 };
            let times = match f.over.as_str() {
                "final" => vec![tspan.1],
                // A point term at each output time after t0 (run-config §7.2).
                "saveat" => planned_output
                    .as_ref()
                    .map_or_else(|| out_times.clone(), |o| o.times.clone()),
                // The integral term: an auxiliary state q' = ψ(u), q(t0) = 0,
                // integrated by the last leaf of the macro-step schedule or
                // by `integrate_in` (spec/adjoint.md §2.1, D26, D39). At M1
                // only a schedule that is a single leaf is accepted, where
                // the two agree.
                "time" => {
                    let SNode::Leaf { id, idx } = &schedule.root else {
                        return Err(Error::Unimplemented(
                            "a functional over \"time\" with a schedule of several nodes: which \
                             invocations integrate q under splitting is not settled at M1 (D39)"
                                .into(),
                        ));
                    };
                    if schedule.leaves[*idx].alg == "IMEXEuler" {
                        // For IMEX Euler the spec would have to say which part
                        // ψ belongs to. Linearized BackwardEuler is all implicit.
                        return Err(Error::Unimplemented(
                            "a functional over \"time\" on an IMEXEuler leaf: the spec does not \
                             say whether the integrand is treated explicitly or implicitly"
                                .into(),
                        ));
                    }
                    if let Some(name) = &f.integrate_in {
                        if name != id {
                            return Err(Error::Config(format!(
                                "integrate_in {name:?} is not a leaf of the schedule"
                            )));
                        }
                    }
                    // ψ over the leaf's state vector, and its DOFs the leaf
                    // does not advance, constants of the leaf whose part of
                    // the integral is w·u_j·(t1 − t0) per invocation
                    // (operator-interface.md §1).
                    let leaf = &mut schedule.leaves[*idx];
                    let (mut local, mut consts) = (Vec::new(), Vec::new());
                    for &j in &dofs {
                        match leaf.dofs.binary_search(&j) {
                            Ok(i) => local.push(i),
                            Err(_) => consts.push(j),
                        }
                    }
                    leaf.integrand = Some((local, weight));
                    leaf.integrand_const = consts;
                    vec![]
                }
                o => return Err(Error::Config(format!("functional over {o:?}"))),
            };
            if f.over != "time" && f.integrate_in.is_some() {
                return Err(Error::Config(
                    "integrate_in applies to a functional over \"time\" only".into(),
                ));
            }
            functional = Some(FunctionalSpec {
                dofs,
                weight,
                times,
                integral: f.over == "time",
            });
        }

        // Macro-step boundaries t0 + k·dt, the last one t_f exactly by the stop
        // rule of spec/methods.md §10 (multiplied, not accumulated); a boundary
        // within the landing tolerance of a tstop is that tstop (run-config §5).
        // Forcing refresh times from the run's data readers are tstops
        // (operator-interface.md §8.4.3).
        let mut extra: Vec<f64> = tstops
            .iter()
            .copied()
            .chain(
                problem
                    .operators
                    .iter()
                    .flat_map(|o| o.forcing_refresh_times()),
            )
            .chain(
                problem
                    .limits
                    .values()
                    .chain(problem.abstols.values())
                    .chain(problem.switching.values())
                    .flat_map(|doc| doc.forcing_refresh_times().iter().copied()),
            )
            .chain(
                schedule
                    .maps
                    .iter()
                    .map(|m| &m.op)
                    .chain(
                        schedule
                            .splits
                            .iter()
                            .flat_map(|s| &s.stage_maps)
                            .map(|m| &m.op),
                    )
                    .flat_map(|op| op.forcing_refresh_times().iter().copied()),
            )
            .filter(|&x| x > tspan.0 && x <= tspan.1)
            .collect();
        extra.sort_by(f64::total_cmp);
        extra.dedup();
        let mut stop_times = out_times.clone();
        stop_times.extend(&extra);
        stop_times.sort_by(f64::total_cmp);
        stop_times.dedup();
        let mut tstops = stop_times.clone();
        // Restart times are tstops (`hit: restart`, spec/run-config.md §5,
        // D198): a restart is taken at a macro-step boundary.
        if let Some(r) = &restart {
            tstops.extend(
                r.times
                    .iter()
                    .copied()
                    .filter(|&x| x > tspan.0 && x <= tspan.1),
            );
            tstops.sort_by(f64::total_cmp);
            tstops.dedup();
        }
        if let Some(f) = &functional {
            tstops.extend(&f.times);
            tstops.sort_by(f64::total_cmp);
            tstops.dedup();
        }
        // `hit_multiples`: every multiple k·m from model time zero in
        // (t0, t_f], each the binary64 product.
        if let Some(m) = &step.hit_multiples {
            let m = parse_duration(m)?;
            let mut k = (tspan.0 / m).floor() as i64;
            while k as f64 * m <= tspan.1 {
                let x = k as f64 * m;
                if x > tspan.0 {
                    tstops.push(x);
                }
                k += 1;
            }
            tstops.sort_by(f64::total_cmp);
            tstops.dedup();
        }
        if limits.is_some() {
            tstops.push(tspan.1);
            // Under limits the firing times of `every` nodes are tstops
            // (spec/run-config.md §4.9, §5).
            for (period, phase) in every_nodes(&schedule.root) {
                let mut tau = next_firing(period, phase, tspan.0);
                while tau <= tspan.1 {
                    if tau > tspan.0 {
                        tstops.push(tau);
                    }
                    tau = next_firing(period, phase, f64::from_bits(tau.to_bits() + 1));
                }
            }
        }
        let root_substeps = match schedule.root {
            SNode::Leaf { idx, .. } => matches!(
                schedule.leaves[idx].dt_mode,
                DtMode::Adaptive | DtMode::Fixed(_)
            ),
            _ => false,
        };
        let can_add_stops = limits.is_some() || root_substeps;
        if let Some(output) = planned_output.as_mut().filter(|_| can_add_stops) {
            tstops.push(tspan.1);
            tstops.sort_by(f64::total_cmp);
            tstops.dedup();
            crate::output::merge_stops(&mut tstops, output, true)?;
        }
        let mut limit_stops = Vec::new();
        let (bounds, reasons) = if limits.is_some() {
            limit_stops = tstops;
            limit_stops.sort_by(f64::total_cmp);
            limit_stops.dedup();
            (vec![tspan.0], vec![])
        } else {
            macro_bounds(tspan.0, tspan.1, macro_dt, &tstops)
        };
        if let Some(output) = &mut planned_output {
            if !can_add_stops {
                crate::output::merge_stops(&mut bounds[1..].to_vec(), output, false)?;
            }
            stop_times.extend(output.sinks.iter().flat_map(|s| s.times.iter().copied()));
            stop_times.sort_by(f64::total_cmp);
            stop_times.dedup();
        }
        let is_bound = |x: f64| bounds.binary_search_by(|b| b.total_cmp(&x)).is_ok();
        if limits.is_none() && !root_substeps {
            for &x in &stop_times {
                if !is_bound(x) {
                    return Err(Error::Config(format!(
                        "tstop {x} is not a multiple of step.dt = {macro_dt}, and the schedule root is not a leaf that substeps to land on it (run-config §4.2, §8 rule 9)"
                    )));
                }
            }
        }
        if let Some(r) = restart.as_ref().filter(|_| limits.is_none()) {
            for &x in &r.times {
                if !is_bound(x) {
                    return Err(Error::Config(format!(
                        "restart time {x} is not a macro-step boundary of step.dt = {macro_dt} (run-config §7.3, §8 rule 9)"
                    )));
                }
            }
        }
        if let Some(f) = functional.as_ref().filter(|_| limits.is_none()) {
            for &x in &f.times {
                if !is_bound(x) {
                    return Err(Error::Config(format!(
                        "observation time {x} is not a multiple of step.dt (run-config §8 rule 9)"
                    )));
                }
            }
        }
        crate::planned::set_document_threads(&problem, 1);
        Ok(RunSpec {
            problem,
            schedule,
            tspan,
            macro_dt,
            output_times: out_times,
            planned_output,
            stop_times,
            refresh_times: extra,
            bounds,
            reasons,
            limits: limits.take(),
            limit_stops,
            functional,
            wrt_u0,
            wrt_p,
            wrt_forcing,
            history: false,
            record_recoveries: false,
            checkpoint_dir: None,
            backend: rc.backend,
            compiler: rc.compiler,
            restart,
        })
    }

    /// How many groups of a grouped subcycle run as lanes of one batch
    /// (D231, D232); 0 or 1 runs every group alone. Where every group's
    /// child is one leaf the lock-step lane kernel serves (an adaptive
    /// Rosenbrock leaf, D232), the batch's lanes go through every stage
    /// together on one thread, and each lane's evaluations at its cell are
    /// served together in lane-program calls; elsewhere the groups run
    /// alone, or as lanes of pooled batches when
    /// [`set_pooled_lanes`](Self::set_pooled_lanes) asks for them. Default
    /// [`DEFAULT_GROUP_LANES`]. Like the thread count it changes no result.
    pub fn set_lanes(&self, lanes: usize) {
        self.schedule
            .group_lanes
            .store(lanes.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether a grouped subcycle whose groups lock-step batches do not
    /// serve runs them, under [`set_lanes`](Self::set_lanes), as lanes of
    /// pooled batches, each lane on a thread of its own whose evaluations
    /// are served together (D231). Default false. It changes no result.
    /// Pooled lanes are threads, so on `wasm32`, which has none, it is
    /// always false (D248).
    pub fn set_pooled_lanes(&self, pooled: bool) {
        self.schedule.group_pooled.store(
            pooled && !cfg!(target_arch = "wasm32"),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// `true` is [`NodeRounds::Rerun`], the lock-step batches of nodes of
    /// D252 that the direct driver replaces as the default; `false` is
    /// [`NodeRounds::Off`], every group alone.
    pub fn set_lockstep_nodes(&self, on: bool) {
        self.set_node_rounds(if on {
            NodeRounds::Rerun
        } else {
            NodeRounds::Off
        });
    }

    /// How the groups of a grouped subcycle under limits run the nodes of
    /// their children, where every group's child is made of sequences, Strang
    /// splittings, fixed subcycles, leaves, maps and solves and batches of
    /// leaves (D232) do not serve it. It changes no result. Default
    /// [`NodeRounds::Direct`] (D318); [`NodeRounds::Off`] runs every group
    /// alone.
    pub fn set_node_rounds(&self, rounds: NodeRounds) {
        self.schedule
            .group_nodes
            .store(rounds as u8, std::sync::atomic::Ordering::Relaxed);
    }

    /// The fewest groups a lock-step batch must hold for a grouped
    /// subcycle to run in lock-step batches (D232); a subcycle whose
    /// batches, at most `ceil(groups / threads)` and the lane count, would
    /// hold fewer runs its groups alone (or pooled, when asked for).
    /// Values below 2 mean 2. Default [`DEFAULT_MIN_LOCKSTEP_LANES`]. It
    /// changes no result.
    pub fn set_min_lockstep_lanes(&self, min: usize) {
        self.schedule
            .group_min_lockstep
            .store(min, std::sync::atomic::Ordering::Relaxed);
    }

    /// The number of executor threads a `dt_scope` `cell` or `shard` leaf
    /// integrates its units on (spec/partitioning.md §4, D99): a run-time
    /// option, which changes no result. Default 1. On `wasm32`, which has
    /// no threads, it is always 1 (D248). It is also the thread budget of
    /// every whole-domain evaluation of a plan's documents (D270): each
    /// such evaluation may split across up to `threads` threads, the
    /// calling thread included, with the serial result bit for bit. Building
    /// a run starts its planned evaluators at the one-thread default.
    /// Runs sharing planned evaluators also share their timeline budgets.
    pub fn set_threads(&self, threads: usize) {
        let threads = if cfg!(target_arch = "wasm32") {
            1
        } else {
            threads
        };
        crate::planned::set_document_threads(&self.problem, threads);
        // D208: and the threads a grouped subcycle's groups run on.
        self.schedule
            .group_threads
            .store(threads.max(1), std::sync::atomic::Ordering::Relaxed);
        for l in &self.schedule.leaves {
            if let Some(sc) = &l.scope {
                sc.threads
                    .store(threads.max(1), std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Tests only: make a `dt_scope` `cell` or `shard` leaf panic in the
    /// executor lane that takes unit `unit`, or, with `in_serve`, in its lane
    /// pool while serving an evaluation of cell `unit`.
    #[doc(hidden)]
    pub fn set_test_panic(&self, unit: Option<usize>, in_serve: bool) {
        for l in &self.schedule.leaves {
            if let Some(sc) = &l.scope {
                sc.test_panic_unit.store(
                    unit.unwrap_or(usize::MAX),
                    std::sync::atomic::Ordering::Relaxed,
                );
                sc.test_panic_in_serve
                    .store(in_serve, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Tests only: make the integration of unit `unit` of a `dt_scope`
    /// `cell` or `shard` leaf return an error.
    #[doc(hidden)]
    pub fn set_test_error(&self, unit: Option<usize>) {
        for l in &self.schedule.leaves {
            if let Some(sc) = &l.scope {
                sc.test_error_unit.store(
                    unit.unwrap_or(usize::MAX),
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        }
    }

    /// Tests only: evaluate the units of `dt_scope` `cell` and `shard`
    /// leaves over the whole model state instead of through lane programs,
    /// the oracle of spec/partitioning.md §9.3.
    pub fn set_whole_state_units(&self, whole: bool) {
        for l in &self.schedule.leaves {
            if let Some(sc) = &l.scope {
                sc.whole_state
                    .store(whole, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// The reverse products of `dt_scope: shard` leaves that have no form per
    /// cell, each with the reason: a unit evaluates these over the whole model
    /// state, which costs the same for a shard as for the whole leaf.
    pub fn unit_products_over_state(&self) -> Vec<String> {
        self.schedule
            .leaves
            .iter()
            .filter_map(|l| l.scope.as_ref())
            .flat_map(|sc| &sc.template.sources)
            .flat_map(|s| match s {
                crate::scope::UnitSource::Lanes(l) => l.refused.clone(),
                crate::scope::UnitSource::Whole | crate::scope::UnitSource::_T(_) => {
                    vec!["an operator without lanes".into()]
                }
            })
            .collect()
    }

    /// The initial state in `T`.
    pub fn u0(&self) -> Vec<T> {
        self.problem.u0.iter().map(|&x| T::from_f64(x)).collect()
    }

    /// Runs forward from `u0` with parameters `p`. Records the full tape and
    /// checkpoints for an adjoint run or when history is explicitly enabled.
    pub fn forward(&self, u0: &[T], p: &[f64]) -> Result<ForwardRun<T>, Error> {
        self.run(
            u0,
            p,
            None,
            false,
            self.history || self.functional.is_some(),
            None,
            false,
        )
    }

    /// Runs with revised model defaults, without rebuilding the schedule
    /// (D218). The supplied initial state also supplies the initial
    /// guesses for algebraic solves and for warm-start recovery.
    pub fn forward_with_initial_defaults(
        &self,
        u0: &[T],
        p: &[f64],
    ) -> Result<ForwardRun<T>, Error> {
        if u0.len() != self.problem.n {
            return Err(Error::Config(
                "initial state does not match the plan's state layout".into(),
            ));
        }
        self.run(
            u0,
            p,
            None,
            false,
            self.history || self.functional.is_some(),
            None,
            true,
        )
    }

    /// Runs forward from `checkpoint`, a macro-step boundary of an earlier
    /// run of this spec, to `t_f` (spec/tape.md §6, D198): bitwise the rest
    /// of the uninterrupted run, its outputs, tape and checkpoints from
    /// there on. Output streams are reopened at their records up to the
    /// checkpoint's time. The step counts and the integral term start at
    /// zero. History is kept as [`forward`](Self::forward) keeps it.
    pub fn forward_from(&self, checkpoint: &Checkpoint<T>) -> Result<ForwardRun<T>, Error> {
        self.resume(checkpoint, self.history || self.functional.is_some())
    }

    /// [`forward_from`](Self::forward_from), keeping the tape and a
    /// checkpoint at every macro-step boundary from `checkpoint` on.
    pub fn forward_from_with_history(
        &self,
        checkpoint: &Checkpoint<T>,
    ) -> Result<ForwardRun<T>, Error> {
        self.resume(checkpoint, true)
    }

    fn resume(&self, checkpoint: &Checkpoint<T>, history: bool) -> Result<ForwardRun<T>, Error> {
        self.run(
            &checkpoint.u,
            &checkpoint.p,
            None,
            false,
            history,
            Some(Start {
                cp: checkpoint.clone(),
                counts: [0; 3],
                sinks: None,
            }),
            false,
        )
    }

    /// Reads the restart file `path` and checks that this run wrote it
    /// (spec/tape.md §6): its interval, macro step, leaves and methods,
    /// under `step.limits` the restart times up to it, which are tstops
    /// and so shape the macro steps before it, its plan (`plan_sha256`) and
    /// its document compiler, initial state and parameters.
    fn read_restart(&self, path: &std::path::Path, start: Option<&str>) -> Result<Start<T>, Error> {
        let f: RestartFile<T> = crate::restart::read(path)?;
        let bad = |m: String| Error::Config(format!("restart file {}: {m}", path.display()));
        if f.tspan.0.to_bits() != self.tspan.0.to_bits()
            || f.tspan.1.to_bits() != self.tspan.1.to_bits()
        {
            return Err(bad(format!(
                "written for the interval {:?}, this run's is {:?}",
                f.tspan, self.tspan
            )));
        }
        if f.macro_dt.to_bits() != self.macro_dt.to_bits() {
            return Err(bad(format!(
                "written with macro step {}, this run's is {}",
                f.macro_dt, self.macro_dt
            )));
        }
        if f.algs != self.schedule.algs() {
            return Err(bad("written by another schedule (leaves or methods)".into()));
        }
        if self.limits.is_some() {
            let t = f.checkpoint.t;
            let upto = |v: &[f64]| -> Vec<u64> {
                v.iter().filter(|&&x| x <= t).map(|x| x.to_bits()).collect()
            };
            let ours = self.restart.as_ref().map_or(vec![], |r| upto(&r.times));
            if upto(&f.times) != ours {
                return Err(bad(
                    "written with other restart times, which are tstops under step.limits".into(),
                ));
            }
        }
        let ours = self.restart.as_ref().and_then(|r| r.plan_sha256.as_deref());
        if f.plan_sha256.as_deref() != ours {
            return Err(bad(format!(
                "restart_run_mismatch: written under another plan (plan_sha256 {}, this run's {}): another model, schedule, tolerance, step, output or restart setting",
                f.plan_sha256.as_deref().unwrap_or("none"),
                ours.unwrap_or("none")
            )));
        }
        let compiler = f.compiler.as_deref().unwrap_or("native");
        if compiler != self.compiler.as_str() {
            return Err(bad(format!(
                "restart_run_mismatch: written with compiler {compiler}, this run uses {}",
                self.compiler.as_str()
            )));
        }
        if start.is_some_and(|s| s != f.start_sha256) {
            return Err(bad(
                "restart_run_mismatch: written by a run with another initial state or parameters"
                    .into(),
            ));
        }
        Ok(Start {
            cp: f.checkpoint,
            counts: [f.accepted, f.rejected, f.rhs_calls],
            sinks: Some(f.sinks),
        })
    }

    /// A start checkpoint must be one of this run's macro-step boundaries.
    fn check_start(&self, cp: &Checkpoint<T>) -> Result<(), Error> {
        let bad = |m: String| Error::Config(format!("restart at t = {}: {m}", cp.t));
        if cp.u.len() != self.problem.n
            || cp.p.len() != self.problem.p.len()
            || cp.leaves.len() != self.schedule.initial_persist().len()
        {
            return Err(bad(format!(
                "{} states, {} parameters and {} leaves; this run has {}, {} and {}",
                cp.u.len(),
                cp.p.len(),
                cp.leaves.len(),
                self.problem.n,
                self.problem.p.len(),
                self.schedule.initial_persist().len()
            )));
        }
        if !(cp.t >= self.tspan.0 && cp.t <= self.tspan.1) {
            return Err(bad(format!("outside the run's interval {:?}", self.tspan)));
        }
        if self.limits.is_none()
            && self.bounds.get(cp.macro_index).map(|b| b.to_bits()) != Some(cp.t.to_bits())
        {
            return Err(bad(format!(
                "not the boundary of macro step {} of step.dt = {}",
                cp.macro_index, self.macro_dt
            )));
        }
        Ok(())
    }

    /// Runs forward and keeps the tape and checkpoints for later replay.
    pub fn forward_with_history(&self, u0: &[T], p: &[f64]) -> Result<ForwardRun<T>, Error> {
        self.run(u0, p, None, false, true, None, false)
    }

    /// Replays the run of `tape` from `u0` with parameters `p`: every
    /// recorded step, mask and macro step is held fixed (spec/tape.md §3).
    /// With a perturbed `u0` or `p` this is the frozen-tape map of
    /// spec/adjoint.md §2.2.
    pub fn replay(&self, u0: &[T], p: &[f64], tape: &Tape) -> Result<ForwardRun<T>, Error> {
        self.run(u0, p, Some(tape), false, true, None, false)
    }

    /// The frozen-tape map of spec/adjoint.md §7.2 for finite differences:
    /// a replay of `tape` whose implicit stages are converged to roundoff,
    /// not to the Newton tolerance, so the differences see the exact-stage
    /// map the adjoint differentiates. Without implicit leaves it is
    /// [`replay`](Self::replay).
    pub fn replay_frozen(&self, u0: &[T], p: &[f64], tape: &Tape) -> Result<ForwardRun<T>, Error> {
        self.run(u0, p, Some(tape), true, true, None, false)
    }

    /// Reject D229 placeholders the run did not replace. Algebraic
    /// unknowns can receive their values from the schedule's solves.
    pub(crate) fn check_initial_state(&self, u: &[T]) -> Result<(), Error> {
        for (i, (given, default)) in u.iter().zip(&self.problem.u0).enumerate() {
            if default.is_nan()
                && given.to_f64().is_nan()
                && !self
                    .problem
                    .algebraic
                    .values()
                    .any(|info| info.dofs.contains(&i))
            {
                return Err(Error::Config(format!(
                    "no starting value for {} (D229): supply it in the run's initial state",
                    self.problem.variables[i],
                )));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        u0: &[T],
        p: &[f64],
        tape: Option<&Tape>,
        tight_newton: bool,
        history: bool,
        start: Option<Start<T>>,
        use_initial_defaults: bool,
    ) -> Result<ForwardRun<T>, Error> {
        check_fixed_parameters(&self.problem, p)?;
        if self.backend == crate::xla_step::StepBackend::XlaStep {
            if tape.is_some() || tight_newton || history || self.checkpoint_dir.is_some() {
                return Err(Error::Unimplemented(
                    "the xla_step backend runs forward only: no replay, history or adjoint (whole-step XLA M1)".into(),
                ));
            }
            // Its run neither writes nor reads restart files and starts only
            // at t0 (D198 and D202): refused rather than run without them.
            if self.restart.is_some() {
                return Err(Error::Unimplemented(
                    "the xla_step backend does not write or resume from restart files (run-config §7.3, D198; whole-step XLA M1)".into(),
                ));
            }
            if start.is_some() {
                return Err(Error::Unimplemented(
                    "the xla_step backend starts only at t0: no forward run from a checkpoint (whole-step XLA M1)".into(),
                ));
            }
            self.check_initial_state(u0)?;
            #[cfg(feature = "xla")]
            return crate::xla_step::forward(self, u0, p);
            #[cfg(not(feature = "xla"))]
            return Err(Error::Config(
                "backend \"xla_step\" needs earthsci-integrator built with the xla feature (run-config §7.5)"
                    .into(),
            ));
        }
        let profiled = tape.is_none().then(|| crate::profile::run(false)).flatten();
        let _profile = crate::profile::enter(
            profiled
                .as_ref()
                .map(|_| crate::profile::register_nodes(self.schedule.profile_nodes())),
        );
        let t0 = self.tspan.0;
        let output = self.planned_output.as_ref();
        let stream_only = output.is_some_and(|o| o.stream_only);
        let disk_checkpoints = self
            .checkpoint_dir
            .as_deref()
            .map(FileCheckpoints::open)
            .transpose()?;
        let history = history || disk_checkpoints.is_some();
        if output.is_some() && u0.len() != self.problem.n {
            return Err(Error::Config(
                "initial state does not match the planned output layout".into(),
            ));
        }
        // A forward run whose restart names a `from` starts from that
        // restart file (D198); a replay never does.
        let restart = self.restart.as_ref().filter(|_| tape.is_none());
        if start.is_some() && restart.is_some() {
            return Err(Error::Config(
                "a run with restart files resumes from them, not from an in-memory checkpoint"
                    .into(),
            ));
        }
        // The identity of the run's start, which its restart files carry.
        let start_sha256 = restart.map(|_| crate::restart::start_sha256(u0, p));
        let outputs = output.filter(|_| tape.is_none());
        let places = crate::output::places(&self.problem.variables);
        let resume = |s: Start<T>| -> Result<_, crate::output::ResumeError> {
            self.check_start(&s.cp)?;
            check_fixed_parameters(&self.problem, &s.cp.p)?;
            self.check_initial_state(&s.cp.u)?;
            let streams =
                crate::output::Streams::resume(outputs, &places, s.cp.t, s.sinks.as_deref())?;
            Ok((s.cp, s.counts, streams))
        };
        let fresh = |overwrite: bool| -> Result<_, Error> {
            self.check_initial_state(u0)?;
            let mut streams = crate::output::Streams::open(outputs, &places, t0, overwrite)?;
            streams.sample(t0, u0)?;
            let cp = Checkpoint {
                macro_index: 0,
                t: t0,
                u: u0.to_vec(),
                leaves: self.schedule.initial_persist(),
                p: p.to_vec(),
                every: HashMap::new(),
            };
            Ok((cp, [0; 3], streams))
        };
        let (initial, counts, mut streams) = match (start, restart) {
            (Some(s), _) => resume(s)?,
            (None, None) => fresh(false)?,
            (None, Some(r)) => match &r.from {
                None if !crate::restart::list(&r.path)?.is_empty() => {
                    return Err(Error::Config(format!(
                        "the restart directory {} already holds restart files; resume with restart.from or start in an empty directory",
                        r.path.display()
                    )))
                }
                None => fresh(false)?,
                Some(RestartFrom::File(path)) => {
                    resume(self.read_restart(path, start_sha256.as_deref())?)?
                }
                // From the newest restart file, or at t0, over the streams
                // a job killed before its first restart left (D198).
                Some(RestartFrom::Latest) => {
                    let files = crate::restart::list(&r.path)?;
                    if files.is_empty() {
                        fresh(true)?
                    } else {
                        let mut found = None;
                        for (i, (_, path)) in files.iter().enumerate().rev() {
                            match resume(self.read_restart(path, start_sha256.as_deref())?) {
                                Ok(x) => {
                                    found = Some(x);
                                    break;
                                }
                                // A store behind the restart file: its records were
                                // lost with the machine. The next older file may do.
                                Err(crate::output::ResumeError::Behind(e)) if i > 0 => {
                                    eprintln!(
                                        "warning: not resuming from restart file {}: {e}; trying {}",
                                        path.display(),
                                        files[i - 1].1.display()
                                    );
                                }
                                Err(e) => return Err(e.into()),
                            }
                        }
                        found.expect("the loop returns or finds a restart")
                    }
                }
            },
        };
        let t_start = initial.t;
        let mut u = initial.u.clone();
        let mut persist = initial.leaves.clone();
        let mut every_last: HashMap<String, f64> = initial.every.clone();
        // The parameters, as maps with parameter targets leave them (D146).
        let mut pcur: Vec<f64> = initial.p.clone();
        let mut k = initial.macro_index;
        let mut out = ForwardRun {
            outputs: vec![(t_start, u.clone())],
            tape: Tape::default(),
            recoveries: Vec::new(),
            checkpoints: Vec::new(),
            disk_checkpoints,
            accepted: counts[0],
            rejected: counts[1],
            rhs_calls: counts[2],
            integral: 0.0,
        };
        // D286: a forcing gradient's epochs and the records each buffer
        // holds, recorded before the first invocation (spec/tape.md §2).
        if !self.wrt_forcing.is_empty() {
            out.tape.epochs = self.forcing_epochs()?;
        }
        out.save_checkpoint(initial, true)?;
        let index = tape.map(|tp| tp.index());
        // A replay with limits holds the macro steps recorded on the tape.
        let replay_grid = tape.filter(|_| self.limits.is_some()).map(|tp| {
            let mut bounds = vec![t0];
            let mut reasons = Vec::new();
            for r in &tp.records {
                if let TapeRecord::Macro { t, reason, .. } = r {
                    if *t != t0 {
                        bounds.push(*t);
                    }
                    reasons.push(reason.as_str());
                }
            }
            bounds.push(self.tspan.1);
            (bounds, reasons)
        });
        let (bounds, reasons) = replay_grid.as_ref().map_or(
            (self.bounds.as_slice(), self.reasons.as_slice()),
            |(bounds, reasons)| (bounds.as_slice(), reasons.as_slice()),
        );
        let mut ta = if k == 0 {
            bounds.first().copied().unwrap_or(t0)
        } else {
            t_start
        };
        loop {
            let p: &[f64] = &pcur;
            // step.after (D138): the leading solve nodes run inside the
            // macro step, before the limits give its end.
            let mut lead: Option<(usize, f64)> = None;
            let (tb, reason) = if let (Some(lim), None) = (&self.limits, tape) {
                if ta == self.tspan.1 {
                    break;
                }
                let tau = self.limit_stops[self.limit_stops.partition_point(|&x| x <= ta)..]
                    .first()
                    .copied()
                    .unwrap_or(self.tspan.1);
                if lim.after > 0 {
                    lead = Some((lim.after, tau));
                    (f64::NAN, None)
                } else {
                    let (h, reason, isstop) = lim.step(&u, p, ta, tau, "tstop")?;
                    (if isstop { tau } else { ta + h }, Some(Cow::Owned(reason)))
                }
            } else {
                let Some(&tb) = bounds.get(k + 1) else {
                    break;
                };
                (tb, reasons.get(k).copied().map(Cow::Borrowed))
            };
            let delta = tb - ta;
            if let Some(ix) = &index {
                // Replay is bitwise, so the recorded macro step must be this
                // config's, bit for bit.
                match ix.get(k.to_string().as_str()) {
                    Some(TapeRecord::Macro { t, dt, .. }) => {
                        if t.to_bits() != ta.to_bits() || dt.to_bits() != delta.to_bits() {
                            return Err(Error::Run(format!(
                                "replay: macro record {k} has t = {t:?}, dt = {dt:?}; this run's macro step {k} has t = {ta:?}, dt = {delta:?}"
                            )));
                        }
                    }
                    _ => return Err(Error::Run(format!("replay: no macro record {k}"))),
                }
            }
            let mut sample = |t, state: &[T]| {
                streams.sample(t, state)?;
                if !stream_only
                    && self
                        .output_times
                        .binary_search_by(|x| x.total_cmp(&t))
                        .is_ok()
                {
                    out.outputs.push((t, state.to_vec()));
                }
                Ok(())
            };
            let sample = output
                .filter(|_| tape.is_none())
                .map(|_| &mut sample as &mut crate::leaf::StopSample<'_, T>);
            let mo = self.macro_step_with(
                k,
                &mut u,
                &mut persist,
                p,
                (ta, tb, delta),
                index.as_ref(),
                None,
                tight_newton,
                Some(&mut every_last),
                lead,
                sample,
                use_initial_defaults.then_some(InitialGuesses::Whole(u0)),
            )?;
            if let Some(pn) = &mo.p {
                pcur = pn.clone();
            }
            let (tb, delta, reason) = match mo.lead_step {
                Some((t1, reason)) => (t1, t1 - ta, Some(Cow::Owned(reason))),
                None => (tb, delta, reason),
            };
            out.rhs_calls += mo.rhs_calls;
            out.integral += mo.integral;
            for (t, state) in mo.stop_states {
                streams.sample(t, &state)?;
                if !stream_only
                    && self
                        .output_times
                        .binary_search_by(|x| x.total_cmp(&t))
                        .is_ok()
                {
                    out.outputs.push((t, state));
                }
            }
            streams.sample(tb, &u)?;
            if self.record_recoveries {
                for record in &mo.records {
                    if let TapeRecord::Solve {
                        path,
                        t,
                        iterations,
                        recover,
                        ..
                    } = record
                    {
                        if !recover.is_empty() {
                            out.recoveries.push(SolveRecovery {
                                path: path.clone(),
                                t: *t,
                                iterations: *iterations,
                                recover: recover.clone(),
                            });
                        }
                    }
                }
            }
            if history {
                out.tape.records.extend(mo.records);
                out.tape.records.push(TapeRecord::Macro {
                    path: k.to_string(),
                    t: ta,
                    dt: delta,
                    reason: reason.expect("the macro step has a reason").into_owned(),
                });
            } else {
                let (a, r) = Tape {
                    records: mo.records,
                    epochs: Vec::new(),
                }
                .step_counts();
                out.accepted += a;
                out.rejected += r;
            }
            let endpoint = tb == self.tspan.1;
            let restart_now = restart.filter(|r| r.is_restart_time(tb));
            if history || endpoint || restart_now.is_some() {
                let cp = Checkpoint {
                    macro_index: k + 1,
                    t: tb,
                    u: u.clone(),
                    leaves: persist.clone(),
                    p: pcur.clone(),
                    every: every_last.clone(),
                };
                if let Some(r) = restart_now {
                    // The records the file counts reach the disk first.
                    streams.sync()?;
                    // The counts so far: under history they are the tape's.
                    let (accepted, rejected) = if history {
                        let (a, r) = out.tape.step_counts();
                        (counts[0] + a, counts[1] + r)
                    } else {
                        (out.accepted, out.rejected)
                    };
                    crate::restart::write(
                        &r.path,
                        &RestartFile {
                            format: crate::restart::FORMAT.into(),
                            version: crate::restart::VERSION,
                            esm_integrator: crate::SPEC_VERSION.into(),
                            element_type: T::NAME.into(),
                            tspan: self.tspan,
                            macro_dt: self.macro_dt,
                            algs: self.schedule.algs(),
                            times: r.times.clone(),
                            plan_sha256: r.plan_sha256.clone(),
                            compiler: Some(self.compiler.as_str().into()),
                            start_sha256: start_sha256.clone().unwrap_or_default(),
                            checkpoint: cp.clone(),
                            accepted,
                            rejected,
                            rhs_calls: out.rhs_calls,
                            sinks: streams.positions(),
                        },
                    )?;
                }
                if history || endpoint {
                    out.save_checkpoint(cp, endpoint)?;
                }
            }
            if (stream_only && tb == self.tspan.1)
                || (!stream_only
                    && self
                        .output_times
                        .binary_search_by(|x| x.total_cmp(&tb))
                        .is_ok())
            {
                out.outputs.push((tb, u.clone()));
            }
            ta = tb;
            k += 1;
        }
        if history {
            let (a, r) = out.tape.step_counts();
            out.accepted = counts[0] + a;
            out.rejected = counts[1] + r;
        }
        out.outputs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let expected = self.output_times.iter().filter(|&&x| x > t_start).count();
        if !stream_only && out.outputs.len() != expected + 1 {
            return Err(Error::Run(format!(
                "outputs at {:?}, expected t0 and {:?}",
                out.outputs.iter().map(|o| o.0).collect::<Vec<_>>(),
                self.output_times
            )));
        }
        streams.close(self.tspan.1)?;
        Ok(out)
    }

    /// Runs macro step `k` over `[t0, t1]`, from `u`, `persist` and
    /// `every` (the last firing of each `every` node, as in the checkpoint
    /// that starts the macro step; updated to the next one's). Returns
    /// the tape records of its invocations, the states at interior
    /// output times, the right-hand-side count and the integral term's
    /// increment; with `adj`, records what the reverse pass needs.
    #[allow(clippy::too_many_arguments)]
    pub fn macro_step(
        &self,
        k: usize,
        u: &mut [T],
        persist: &mut [LeafPersist],
        p: &[f64],
        t0: f64,
        t1: f64,
        delta: f64,
        replay: Option<&HashMap<&str, &TapeRecord>>,
        adj: Option<&mut Vec<AdjRecord<T>>>,
        every: &mut HashMap<String, f64>,
    ) -> Result<MacroOut<T>, Error> {
        if adj.is_some() {
            check_shard_recording(&self.schedule, &self.problem.param_names)?;
        }
        let mut compact = adj.as_ref().map(|_| Vec::new());
        let out = self.macro_step_compact(
            k,
            u,
            persist,
            p,
            t0,
            t1,
            delta,
            replay,
            compact.as_mut(),
            every,
        )?;
        if let (Some(adj), Some(compact)) = (adj, compact) {
            *adj = compact
                .into_iter()
                .map(CompactAdjRecord::into_full)
                .collect();
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn macro_step_compact(
        &self,
        k: usize,
        u: &mut [T],
        persist: &mut [LeafPersist],
        p: &[f64],
        t0: f64,
        t1: f64,
        delta: f64,
        replay: Option<&HashMap<&str, &TapeRecord>>,
        adj: Option<&mut Vec<CompactAdjRecord<T>>>,
        every: &mut HashMap<String, f64>,
    ) -> Result<MacroOut<T>, Error> {
        let _profile = crate::profile::enter(None);
        check_fixed_parameters(&self.problem, p)?;
        self.macro_step_with(
            k,
            u,
            persist,
            p,
            (t0, t1, delta),
            replay,
            adj,
            false,
            Some(every),
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn macro_step_with<'s>(
        &self,
        k: usize,
        u: &mut [T],
        persist: &mut [LeafPersist],
        p: &[f64],
        (t0, t1, delta): (f64, f64, f64),
        replay: Option<&HashMap<&str, &TapeRecord>>,
        adj: Option<&mut Vec<CompactAdjRecord<T>>>,
        tight_newton: bool,
        every: Option<&mut HashMap<String, f64>>,
        lead: Option<(usize, f64)>,
        sample: Option<&'s mut crate::leaf::StopSample<'s, T>>,
        initial_defaults: Option<InitialGuesses<'_, T>>,
    ) -> Result<MacroOut<T>, Error> {
        if crate::profile::active() {
            crate::profile::macro_steps(1);
        }
        let _params = self.param_scope(p);
        let mut ex = Exec {
            replay,
            adj: adj.as_ref().map(|_| Vec::new()),
            sample,
            tight_newton,
            ..self.macro_exec(
                k,
                persist,
                p,
                (t0, t1, delta),
                every.as_deref(),
                initial_defaults,
            )
        };
        let mut lead_step = None;
        match (lead, &self.schedule.root, &self.limits) {
            (
                Some((j, tau)),
                SNode::Sequence {
                    children,
                    increments,
                    ..
                },
                Some(lim),
            ) => {
                // step.after (D138): the leading solve and map nodes at t0,
                // then the limits on the state and parameters they leave
                // give the macro step's end; their records carry its Δ.
                let _profiled = crate::profile::node(self.schedule.root.id());
                let mut history = Vec::new();
                ex.exec_sequence(children, increments.as_ref(), 0..j, &mut history, u, t0, t0)?;
                let (h, reason, isstop) = lim.step(u, &ex.p, t0, tau, "tstop")?;
                let t1 = if isstop { tau } else { t0 + h };
                stamp_lead(&mut ex.tape_out, t1 - t0);
                ex.macro_dt = t1 - t0;
                ex.stops = self.stops_in(t0, t1);
                ex.exec_sequence(
                    children,
                    increments.as_ref(),
                    j..children.len(),
                    &mut history,
                    u,
                    t0,
                    t1,
                )?;
                lead_step = Some((t1, reason));
            }
            (Some(_), _, _) => {
                return Err(Error::Config(
                    "step.after: the schedule root is not a sequence".into(),
                ))
            }
            _ => ex.exec(&self.schedule.root, u, t0, t1, true)?,
        }
        if let Some(m) = every {
            *m = ex.every_last.clone();
        }
        if let (Some(a), Some(rec)) = (adj, ex.adj.take()) {
            *a = rec;
        }
        Ok(self.macro_out(ex, lead_step))
    }

    /// The stops strictly inside `(t0, t1)`.
    fn stops_in(&self, t0: f64, t1: f64) -> Vec<f64> {
        if t1.is_nan() {
            return vec![];
        }
        let ot = &self.stop_times;
        ot[ot.partition_point(|&x| x <= t0)..ot.partition_point(|&x| x < t1)].to_vec()
    }

    /// The scope of a macro step's parameters: the documents' forcing sets at
    /// `p` are built once per step (D260).
    pub(crate) fn param_scope<'p>(&self, p: &'p [f64]) -> crate::planned::ParamScope<'p> {
        let arrays = has_array_parameters(&self.problem.param_names);
        crate::planned::ParamScope::enter_with_binding_buffers(p, arrays)
    }

    /// The execution of macro step `k` over `[t0, t1]`, with an empty tape and
    /// no replay, adjoint or sampling.
    fn macro_exec<'a, 's>(
        &'a self,
        k: usize,
        persist: &'a mut [LeafPersist],
        p: &'a [f64],
        (t0, t1, delta): (f64, f64, f64),
        every: Option<&HashMap<String, f64>>,
        initial_defaults: Option<InitialGuesses<'a, T>>,
    ) -> Exec<'a, 's, T> {
        Exec {
            sched: &self.schedule,
            problem: &self.problem,
            initial_defaults,
            p: ExecParams::Borrowed(p),
            macro_index: k,
            macro_dt: delta,
            persist,
            persist_start: 0,
            replay: None,
            tape_out: Vec::new(),
            adj: None,
            stops: self.stops_in(t0, t1),
            no_reuse: self.refresh_times.clone(),
            stop_states: Vec::new(),
            sample: None,
            rhs_calls: 0,
            integral: 0.0,
            occ: HashMap::new(),
            invocation_failure: None,
            started: None,
            tight_newton: false,
            every_last: every.cloned().unwrap_or_default(),
            t_start: self.tspan.0,
            min_map_time: f64::NEG_INFINITY,
            stop: None,
        }
    }

    /// What a macro step returns.
    fn macro_out(&self, ex: Exec<'_, '_, T>, lead_step: Option<(f64, String)>) -> MacroOut<T> {
        MacroOut {
            records: ex.tape_out,
            // Only output times are reported; the other stops are tstops.
            stop_states: ex
                .stop_states
                .into_iter()
                .filter(|(t, _)| {
                    self.output_times
                        .binary_search_by(|x| x.total_cmp(t))
                        .is_ok()
                        || self.planned_output.as_ref().is_some_and(|o| {
                            o.sinks
                                .iter()
                                .any(|s| s.times.binary_search_by(|x| x.total_cmp(t)).is_ok())
                        })
                })
                .collect(),
            rhs_calls: ex.rhs_calls,
            integral: ex.integral,
            lead_step,
            p: match ex.p {
                ExecParams::Owned(v) => Some(Arc::unwrap_or_clone(v)),
                ExecParams::Borrowed(_) => None,
            },
        }
    }

    /// Macro step `k` over `[t0, t1]` for the columns of a chunk, by one walk
    /// of the schedule: a node where the columns meet ([`meets`]) starts when
    /// every column has reached it, and the next node when it has run for all
    /// of them. A column has the values of a macro step of its own. An error
    /// comes with its column.
    ///
    /// Of a root sequence only the children in `children` run
    /// ([`Schedule::root_children`] is all of them), so that a macro step can
    /// be taken in pieces. `seen` holds, for each column, how often each node
    /// has run in the pieces of this macro step before.
    pub(crate) fn macro_step_columns(
        &self,
        k: usize,
        columns: &mut [Checkpoint<T>],
        initial: (&[u32], &[Vec<T>]),
        (t0, t1, delta): (f64, f64, f64),
        children: std::ops::Range<usize>,
        seen: &mut [HashMap<String, usize>],
    ) -> Result<Vec<MacroOut<T>>, (usize, Error)> {
        assert_eq!(seen.len(), columns.len(), "occurrence counts per column");
        if children.start == 0 && crate::profile::active() {
            crate::profile::macro_steps(columns.len());
        }
        let arrays = has_array_parameters(&self.problem.param_names);
        let chunk = columns.len();
        let mut lanes = Vec::with_capacity(chunk);
        let mut every = Vec::with_capacity(columns.len());
        for ((c, guesses), seen) in columns.iter_mut().zip(initial.1).zip(&mut *seen) {
            let mut ex = self.macro_exec(
                k,
                &mut c.leaves,
                &c.p,
                (t0, t1, delta),
                Some(&c.every),
                Some(InitialGuesses::At(initial.0, guesses)),
            );
            ex.occ = std::mem::take(seen);
            lanes.push(ColumnLane {
                params: crate::planned::ParamCache::new(&c.p, arrays, chunk),
                ex,
                u: &mut c.u,
                handed: Default::default(),
            });
            every.push(&mut c.every);
        }
        walk_columns(&self.schedule.root, children, &mut lanes, t0, t1)?;
        Ok(lanes
            .into_iter()
            .zip(every)
            .zip(seen)
            .map(|((mut lane, every), seen)| {
                *seen = std::mem::take(&mut lane.ex.occ);
                *every = std::mem::take(&mut lane.ex.every_last);
                self.macro_out(lane.ex, None)
            })
            .collect())
    }
}

/// A column of a chunk in the walk of a macro step.
struct ColumnLane<'a, T: Scalar> {
    params: crate::planned::ParamCache<'a>,
    ex: Exec<'a, 'a, T>,
    u: &'a mut [T],
    /// Its open spans of handed-on values (spec/plan.md §6.14).
    handed: crate::handed::Store,
}

/// Runs `node` over `[t0, t1]` for every lane ([`RunSpec::macro_step_columns`]);
/// of a sequence, its children in `range`.
fn walk_columns<T: Scalar>(
    node: &SNode,
    range: std::ops::Range<usize>,
    lanes: &mut [ColumnLane<'_, T>],
    t0: f64,
    t1: f64,
) -> Result<(), (usize, Error)> {
    let SNode::Sequence {
        children,
        increments,
        ..
    } = node
    else {
        return each_lane(lanes, |_, ex, u| ex.exec(node, u, t0, t1, true));
    };
    let _profiled = crate::profile::node(node.id());
    let increments = increments.as_ref();
    // Only sequences with increments retain entries for the children in this piece.
    let mut histories = vec![Vec::new(); if increments.is_some() { lanes.len() } else { 0 }];
    let children = &children[..range.end];
    let mut next = range.start;
    while next < children.len() {
        let i = next;
        let child = &children[i];
        let alone = children[i..].iter().take_while(|n| !meets(n)).count();
        let together = columns_together(child, lanes);
        if alone > 0 || (together.is_none() && !matches!(child, SNode::Sequence { .. })) {
            next += alone.max(1);
            each_lane(lanes, |c, ex, u| {
                let mut empty = Vec::new();
                let history = histories.get_mut(c).unwrap_or(&mut empty);
                (i..next)
                    .try_for_each(|i| ex.exec_child(children, increments, i, history, u, t0, t1))
            })?;
            continue;
        }
        next += 1;
        let mut entries = Vec::with_capacity(lanes.len());
        each_lane(lanes, |c, ex, u| {
            let history = histories.get(c).map_or(&[][..], Vec::as_slice);
            entries.push(ex.enter_child(children, increments, i, history, u, t0)?);
            Ok(())
        })?;
        match (child, together) {
            (SNode::Solve { idx, .. }, Some(compact)) => {
                solves_of_columns(child, *idx, lanes, &entries, compact, t0, t1)?
            }
            (_, Some(compact)) => groups_of_columns(child, lanes, compact, t0, t1)?,
            (_, None) => walk_columns(child, 0..child.children(), lanes, t0, t1)?,
        }
        let mut entries = entries.into_iter();
        each_lane(lanes, |c, ex, u| {
            let entry = entries.next().expect("an entry per lane");
            let mut empty = Vec::new();
            let history = histories.get_mut(c).unwrap_or(&mut empty);
            ex.leave_child(children, increments, i, history, u, entry, Ok(()))
        })?;
    }
    Ok(())
}

/// Whether every column's invocation of `node` shares calls with the others',
/// on one thread: the groups of a grouped subcycle in one batch of the direct
/// driver, where the groups of a column run in one, and the passes of a
/// relaxation ([`solves_of_columns`]). The value is the driver's `compact`.
fn columns_together<T: Scalar>(node: &SNode, lanes: &[ColumnLane<'_, T>]) -> Option<bool> {
    let ex = &lanes.first().filter(|_| lanes.len() > 1)?.ex;
    let lockstep = match node {
        SNode::Solve { idx, .. } => return ex.solve_shares_calls(*idx),
        SNode::GroupedSubcycle {
            groups,
            limits,
            after,
            tolerance,
            ..
        } => {
            let (threads, width) = ex.group_shape(groups);
            if threads > 1 || groups.len() > width {
                return None;
            }
            ex.group_lockstep(groups, *after, limits, tolerance.as_ref(), threads, width)?
        }
        _ => return None,
    };
    match lockstep {
        lockstep::Lockstep::Direct { compact } => Some(compact),
        _ => None,
    }
}

/// Runs the solve `node`, a relaxation over the whole column, for every lane
/// as [`Exec::exec_node`] does for one: each solve up to its passes, the
/// passes of all columns together ([`crate::algebraic::relax_lanes`]), and
/// each from there to its end.
fn solves_of_columns<T: Scalar>(
    node: &SNode,
    idx: usize,
    lanes: &mut [ColumnLane<'_, T>],
    entries: &[ChildEntry],
    compact: bool,
    t0: f64,
    t1: f64,
) -> Result<(), (usize, Error)> {
    {
        let _node = crate::profile::node(node.id());
        each_lane(lanes, |c, ex, u| {
            let params = entries[c].params.as_deref().unwrap_or(&ex.p);
            ex.started = Some(ex.start_solve(idx, u, t0, params));
            Ok(())
        })?;
        let batch = (!compact).then(|| lanes.iter().map(|lane| lane.ex.solve_cells(idx)).sum());
        let _params = enter_all(lanes);
        let mut jobs: Vec<_> = (lanes.iter_mut())
            .filter_map(|lane| lane.ex.started.as_mut()?.job())
            .collect();
        crate::algebraic::relax_lanes(&mut jobs, batch);
    }
    each_lane(lanes, |c, ex, u| {
        let broken = ex.started.as_mut().and_then(|s| s.job()?.broken());
        if let Some(e) = broken {
            return Err(Error::Run(e.to_string()));
        }
        ex.exec_node(node, u, t0, t1, false, entries[c].params.as_deref())
    })
}

/// The parameter scopes of every lane, for a node whose calls hold lanes of
/// several columns: each finds the forcing sets of its own column's
/// parameters. Between such nodes only the running column's scope is live
/// ([`each_lane`]).
fn enter_all<'a, T: Scalar>(lanes: &[ColumnLane<'a, T>]) -> crate::planned::ParamScope<'a> {
    crate::planned::ParamScope::enter_columns(lanes.iter().map(|lane| &lane.params))
}

/// Runs the grouped subcycle `node` for every lane as [`Exec::exec_node`]
/// does for one, the groups of all columns in one batch of the direct driver.
fn groups_of_columns<T: Scalar>(
    node: &SNode,
    lanes: &mut [ColumnLane<'_, T>],
    compact: bool,
    t0: f64,
    t1: f64,
) -> Result<(), (usize, Error)> {
    let SNode::GroupedSubcycle {
        id,
        sets,
        groups,
        limits,
        after,
        ..
    } = node
    else {
        unreachable!("columns_together takes grouped subcycles only");
    };
    let _node = crate::profile::node(id);
    let paths: Vec<String> = lanes.iter_mut().map(|lane| lane.ex.path(id)).collect();
    let _profile = crate::profile::group(id, groups.len());
    let _params = enter_all(lanes);
    // As for one column: the parameters a map has changed get a scope.
    let params: Vec<_> = lanes.iter().map(|lane| lane.ex.p.clone()).collect();
    let owned: Vec<_> = (params.iter().zip(&*lanes))
        .filter_map(|(p, lane)| match p {
            ExecParams::Owned(p) if !crate::planned::ParamScope::has_binding_buffers(p) => {
                let arrays = has_array_parameters(&lane.ex.problem.param_names);
                Some(crate::planned::ParamCache::new(p, arrays, 1))
            }
            _ => None,
        })
        .collect();
    let _scopes = crate::planned::ParamScope::enter_columns(owned.iter());
    let failed: Vec<_> = (lanes.iter())
        .map(|_| AtomicUsize::new(usize::MAX))
        .collect();
    let mut done: Vec<Vec<Option<GroupDone<T>>>> = (lanes.iter())
        .map(|_| groups.iter().map(|_| None).collect())
        .collect();
    {
        let sched = lanes[0].ex.sched;
        let spec = &sched.limits[limits.expect("checked by columns_together")];
        let seeds: Vec<_> = lanes.iter().map(|lane| lane.ex.group_seed()).collect();
        let mut models: Vec<Vec<T>> = lanes.iter().map(|lane| lane.u.to_vec()).collect();
        let mut columns: Vec<_> = (lanes.iter().zip(&seeds))
            .zip(models.iter_mut().zip(&failed))
            .map(
                |((lane, seed), (model, first_failed))| lockstep::BatchColumn {
                    seed,
                    u0: &*lane.u,
                    model,
                    persist: &*lane.ex.persist,
                    first_failed,
                },
            )
            .collect();
        let batch: Vec<_> = (0..lanes.len())
            .flat_map(|c| (0..groups.len()).map(move |g| (c, g)))
            .collect();
        let ran = lockstep::direct_batch(
            &mut columns,
            groups,
            &batch,
            sets,
            spec,
            *after,
            compact,
            t0,
            t1,
        );
        for (c, g, d, _) in ran {
            done[c][g] = Some(d);
        }
    }
    for (c, ((lane, done), path)) in lanes.iter_mut().zip(done).zip(paths).enumerate() {
        let counts = lane
            .ex
            .merge_groups(groups, done, lane.u)
            .map_err(|e| (c, e))?;
        lane.ex.tape_out.push(TapeRecord::Subcycle {
            path,
            t: t0,
            dt: t1 - t0,
            n: counts.iter().sum(),
            groups: Some(counts),
        });
    }
    Ok(())
}

/// Whether the columns of a chunk meet at `node`: at a solve or a grouped
/// subcycle, whose blocks and groups are independent, or at one in a sequence.
/// The nodes between two of these run for one column after another, since a
/// document keeps what it computed from a column's forcing until it is called
/// for another column.
fn meets(node: &SNode) -> bool {
    match node {
        SNode::Solve { .. } | SNode::GroupedSubcycle { .. } => true,
        SNode::Sequence { children, .. } => children.iter().any(meets),
        _ => false,
    }
}

/// `f` for each lane, with its handed-on values as the thread's.
fn each_lane<'a, T: Scalar>(
    lanes: &mut [ColumnLane<'a, T>],
    mut f: impl FnMut(usize, &mut Exec<'a, 'a, T>, &mut [T]) -> Result<(), Error>,
) -> Result<(), (usize, Error)> {
    for (c, lane) in lanes.iter_mut().enumerate() {
        let _params = lane.params.enter();
        let _handed = crate::handed::StoreScope::enter(&mut lane.handed);
        f(c, &mut lane.ex, lane.u).map_err(|e| (c, e))?;
    }
    Ok(())
}

/// The macro-step boundaries under a fixed `step.dt`: `t0 + k·dt`, the last
/// one `t_f` exactly by the stop rule of spec/methods.md §10, and a boundary
/// within the landing tolerance of a tstop (`tstops`, ascending) that tstop
/// exactly (spec/run-config.md §5). With each step's reason: `"step.dt"`, or
/// `"tstop"` for a last step shortened to land on `t_f`.
pub fn macro_bounds(t0: f64, tf: f64, dt: f64, tstops: &[f64]) -> (Vec<f64>, Vec<&'static str>) {
    // The tstop a time falls on, if any: one of the two nearest.
    let snap = |b: f64| {
        let i = tstops.partition_point(|&x| x < b);
        tstops[i.saturating_sub(1)..(i + 1).min(tstops.len())]
            .iter()
            .copied()
            .find(|&tau| (tau - b).abs() <= landing_tol(tau, b))
    };
    let mut bounds = vec![t0];
    let mut reasons = Vec::new();
    let mut k = 1.0;
    loop {
        let ta = *bounds.last().unwrap();
        let b = t0 + k * dt;
        let (h, is_stop) = stop_rule(ta, dt, tf);
        if is_stop || snap(b).is_some_and(|tau| tau >= tf) {
            bounds.push(tf);
            reasons.push(if h < dt - landing_tol(ta, tf) {
                "tstop"
            } else {
                "step.dt"
            });
            return (bounds, reasons);
        }
        bounds.push(snap(b).unwrap_or(b));
        reasons.push("step.dt");
        k += 1.0;
    }
}

/// `*` matches any characters, including dots (run-config §7.2).
pub(crate) fn glob(pat: &str, s: &str) -> bool {
    match pat.find('*') {
        None => pat == s,
        Some(i) => {
            let (pre, rest) = (&pat[..i], &pat[i + 1..]);
            if !s.starts_with(pre) {
                return false;
            }
            let tail = &s[pre.len()..];
            (0..=tail.len()).any(|k| tail.is_char_boundary(k) && glob(rest, &tail[k..]))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::planned::ParamScope;

    #[test]
    fn grouped_subcycle_cannot_precede_step_sizing() {
        let seq = SNode::Sequence {
            id: "root".into(),
            increments: None,
            children: vec![SNode::GroupedSubcycle {
                id: "advance".into(),
                sets: Arc::from([]),
                groups: vec![],
                limits: None,
                after: 0,
                tolerance: None,
            }],
        };
        assert!(meets(&seq));
        assert!(after_count::<f64>(&seq, "advance", "step.after", &[]).is_err());
    }

    struct ScopedLimit(usize);
    impl crate::algebraic::FrozenEval for ScopedLimit {
        fn values(&self, _: &[f64], p: &[f64], _: f64) -> Result<Vec<Vec<f64>>, String> {
            // Only the column and its map-updated parameters can be live,
            // independent of the number of columns in the chunk.
            assert!(ParamScope::context().len() <= 2);
            assert_eq!(p[self.0], 0.25, "the map's parameter value");
            assert!(
                ParamScope::has_binding_buffers(p),
                "the group's parameter pool"
            );
            Ok(vec![vec![1.0]])
        }
        fn has_jacobian(&self) -> bool {
            false
        }
        fn jacobian(
            &self,
            _: &[f64],
            _: &[f64],
            _: f64,
        ) -> Result<crate::algebraic::Entries, String> {
            unreachable!()
        }
        fn jacobian_at(
            &self,
            _: &[f64],
            _: &[Vec<f64>],
            _: &[f64],
            _: f64,
        ) -> Result<crate::algebraic::Entries, String> {
            unreachable!()
        }
        fn names(&self) -> &[String] {
            &[]
        }
    }

    #[test]
    fn repeated_switch_masks_only_the_matching_global_element() {
        let locate = GroupLocate {
            doc: Arc::new(ScopedLimit(0)),
            located: Arc::from(["on".to_string()]),
            of: vec![0],
        };
        let held = Arc::new(crate::algebraic::HeldElements {
            cells: Arc::from([2]),
            sizes: vec![6, 6],
            elements: vec![vec![3, 4], vec![2, 3, 4]],
        });
        let active = ActiveGroupLocate {
            locate: &locate,
            held: Some(held.clone()),
            at_cells: true,
        };
        let regime = |on, sign| Regime {
            values: vec![on, vec![sign; 3]],
            held: Some(held.clone()),
        };
        let pre = regime(vec![0., 0.], -1.);
        let post = regime(vec![1., 0.], 1.);
        let end = regime(vec![0., 1.], -1.);
        let masks = active.without_repeats(&active.masks(), (&pre, &post), &post, &end);
        assert_eq!(
            masks,
            [Some(vec![false, true]), Some(vec![true, false, true])]
        );
        let changed = active.changed(&masks, &post, &end);
        assert_eq!(
            active.monitors(&masks, &changed, &post, &end),
            [(1, 0, 1.), (1, 2, 1.)]
        );
    }

    #[test]
    fn trial_reuse_skips_point_key_construction() {
        let varies = group_varies(crate::leaf::JacobianReuse::Trial, || {
            panic!("trial reuse should not build a point key")
        })
        .unwrap();
        assert!(varies.state.is_empty() && varies.params.is_empty());
    }

    #[test]
    fn grouped_subcycles_scope_parameters_written_by_a_map() {
        use crate::forcing::DataOptions;
        use crate::planned::load_plan_files_with;
        use earthsci_integrator_planner::{astdiff::AstDiffBands, plan_in_memory, Options};

        let config = serde_json::json!({
            "esm_integrator": "0.1.0", "model": "model.esm",
            "operators": {
                "source": {"select": {"components": "Box"}},
                "update": {"map": {"Box.k": "Box.new_k"}}
            },
            "step": {"dt": 2},
            "schedule": {"sequence": [
                {"map": "update"},
                {"group": ["cell"], "limits": [{"max": 1}], "resolution": "none",
                 "subcycle": {"leaf": "source", "alg": "ForwardEuler", "dt": "step",
                              "bind_dt": {"Box.e": "leaf"}}}
            ]}
        });
        let mut model: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../tests/conformance/plans/fixtures/field_source/model.esm"
        ))
        .unwrap();
        model["models"]["Box"]["variables"]["new_k"] = serde_json::json!({"type": "unknown"});
        model["models"]["Box"]["equations"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"lhs": "new_k", "rhs": {"op": "*", "args": [0.5, "k"]}}));
        let plan = plan_in_memory(
            "field-group.run.json",
            &serde_json::to_vec(&config).unwrap(),
            &serde_json::to_vec(&model).unwrap(),
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        let files = plan.files().unwrap();
        for fields in [vec![], vec!["Box.s".into()]] {
            let loaded = load_plan_files_with::<f64>(
                &files,
                &DataOptions {
                    fields,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut spec =
                RunSpec::with_problem(loaded.problem, &loaded.run_config, loaded.tspan, None)
                    .unwrap();
            let k = spec
                .problem
                .param_names
                .iter()
                .position(|n| n == "Box.k")
                .unwrap();
            spec.schedule.limits[0].entries = vec![LimitEntry::Observed(
                "probe".into(),
                Arc::new(ScopedLimit(k)),
            )];
            // Exercise the scope bound above with a full-grid chunk.
            for size in [1, 256] {
                let column = Checkpoint {
                    macro_index: 0,
                    t: 0.,
                    u: spec.u0(),
                    p: spec.problem.p.clone(),
                    leaves: spec.schedule.initial_persist(),
                    every: HashMap::new(),
                };
                let mut columns = vec![column; size];
                spec.macro_step_columns(
                    0,
                    &mut columns,
                    (&[], &vec![vec![]; size]),
                    (0., 2., 2.),
                    0..spec.schedule.root_children(),
                    &mut vec![HashMap::new(); size],
                )
                .unwrap();
            }
            for threads in [1, 2] {
                spec.set_threads(threads);
                let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
                assert_eq!(run.outputs.last().unwrap().1, [2.3125, 2.75, 3.1875, 3.625]);
            }
        }
    }

    #[test]
    fn leaf_abstol_validates_entries_outside_the_leaf() {
        let pb = crate::toy::toy_problem::<f64>("toy:van_der_pol/nonstiff").unwrap();
        let control_with = |abstol| Control {
            abstol: Some(abstol),
            ..Control::default()
        };
        let (tol, ..) = control(
            &control_with(serde_json::json!({"y": 1e-4, "z": 1e-5})),
            "part",
            &pb,
            &[1],
        )
        .unwrap();
        assert_eq!(tol.abstol, [1e-5]);
        for (entries, want) in [
            (
                serde_json::json!({"y": true}),
                "abstol for y is not a number or a name",
            ),
            (
                serde_json::json!({"y": "bad"}),
                "the absolute tolerance bad has no document",
            ),
            (serde_json::json!({"unknown": 1e-4}), "is not a variable"),
        ] {
            let error = control(&control_with(entries), "part", &pb, &[1])
                .expect_err("all entries are validated");
            assert!(error.to_string().contains(want), "{error}");
        }
    }

    #[test]
    fn a_failed_pooled_spawn_does_not_start_any_group() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        let permits = Arc::new(crate::lanes::Permits::new(1));
        let starts = AtomicUsize::new(0);
        let run_group = |_| {
            starts.fetch_add(1, Relaxed);
        };
        let params = crate::planned::ParamScope::context();
        let error =
            run_pooled_group_batch(&[0, 1, 2], &permits, None, &params, &run_group, Some(1))
                .expect_err("startup fails after creating the first worker");
        assert_eq!(error.to_string(), "injected pooled lane spawn failure");
        assert_eq!(starts.load(Relaxed), 0);
        run_pooled_group_batch(&[0, 1, 2], &permits, None, &params, &run_group, None)
            .expect("a subsequent batch can run");
        assert_eq!(starts.load(Relaxed), 3);
    }

    #[test]
    fn pooled_groups_inherit_the_parent_parameter_scope() {
        use crate::planned::ParamScope;

        let p = [1.0];
        let _params = ParamScope::enter(&p);
        let context = ParamScope::context();
        let permits = Arc::new(crate::lanes::Permits::new(2));
        std::thread::scope(|threads| {
            threads
                .spawn(|| {
                    assert_eq!(ParamScope::context(), Default::default());
                    run_pooled_group_batch(
                        &[0, 1],
                        &permits,
                        None,
                        &context,
                        &|_| assert_eq!(ParamScope::context(), context),
                        None,
                    )
                    .unwrap();
                })
                .join()
                .unwrap();
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn pooled_group_exit_profiles_a_waiting_document() {
        use crate::profile;
        use earthsci_integrator_planner::{astdiff::AstDiffBands, plan, Options};

        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/toy_subcycle_groups");
        let dir = tempfile::tempdir().unwrap();
        // The operator is evaluated here outside a run, so the plan hands
        // no observeds on (spec/plan.md §6.14).
        let mut rc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture.join("limits.run.json")).unwrap())
                .unwrap();
        let model = fixture.join(rc["model"].as_str().unwrap());
        rc["model"] = serde_json::json!(model.to_str().unwrap());
        rc["passes"] = serde_json::json!({"handed_observeds": false});
        let input = dir.path().join("limits.run.json");
        std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
        plan(&input, &Options::default(), &AstDiffBands)
            .and_then(|plan| plan.write(dir.path()))
            .unwrap();
        let problem = crate::planned::load_plan::<f64>(dir.path())
            .unwrap()
            .problem;
        let decay = problem.operator("decay").unwrap();
        let u = vec![1.0; problem.n];
        let rhs = || {
            let _cells =
                crate::planned::CellScope::enter(Arc::from(["cell".into()]), Arc::from([1]));
            let mut out = vec![0.0; problem.n];
            decay.rhs(&mut out, &u, &problem.p, 0.0);
            out
        };
        let expected = rhs();

        let was_enabled = profile::enabled();
        profile::set_enabled(true);
        let context = profile::register_nodes(Vec::new());
        let permits = Arc::new(crate::lanes::Permits::new(2));
        let run_group = |group| {
            if group == 0 {
                let (batcher, _) = crate::lanes::cell_batch().unwrap();
                // Leave only once the other group's request is queued, so
                // the exiting worker must serve it.
                let started = std::time::Instant::now();
                while !batcher.has_pending() {
                    assert!(started.elapsed().as_secs() < 5, "no pending evaluation");
                    std::thread::yield_now();
                }
            } else {
                assert_eq!(rhs(), expected);
            }
        };
        let params = crate::planned::ParamScope::context();
        let result =
            run_pooled_group_batch(&[0, 1], &permits, Some(&context), &params, &run_group, None);
        profile::set_enabled(was_enabled);
        result.unwrap();

        let report = profile::report();
        let doc = report["documents"]
            .as_array()
            .unwrap()
            .iter()
            .find(|doc| doc["document"] == "decay.rhs" && doc["at"] == "lanes")
            .expect("the waiting evaluation is profiled");
        assert_eq!(doc["evaluations"], 1);
        assert_eq!(doc["served"], 1);
        assert!(doc["seconds"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn invocation_failure_renumbers_only_its_path() {
        let (mut error, invocation) = InvocationFailure::new(
            "é",
            1,
            "0/é#1",
            "0/é#1: failure at ".to_owned(),
            " while evaluating 0/é#10",
        );
        invocation.renumber(&mut error, 0, &HashMap::from([("é".to_owned(), 4)]));
        assert_eq!(
            error,
            Error::Run("0/é#1: failure at 0/é#5 while evaluating 0/é#10".to_owned())
        );
    }

    #[test]
    fn interleaved_blocks_depend_only_on_edges_between_implicit_unknowns() {
        let dofs = [0, 1, 2, 7, 8, 9, 10, 11, 12];
        // Leaf rows 3 and 6 both couple to row 0. Model DOF 4 is
        // held during the solve even if another column reads it.
        let mut points = vec![(0, 7, 0), (1, 0, 10), (2, 12, 4)];
        assert_eq!(
            interleaved_blocks(&dofs, &points),
            Some(Structure::BlockDiagonal { ncells: 3, n: 3 })
        );
        // One off-block dependency prevents this factorization.
        points.push((3, 7, 8));
        assert_eq!(interleaved_blocks(&dofs, &points), None);
        // A purely diagonal Jacobian has one scalar per block.
        assert_eq!(
            interleaved_blocks(&dofs, &[(0, 7, 7)]),
            Some(Structure::BlockDiagonal { ncells: 9, n: 1 })
        );
    }

    #[test]
    fn leaf_structure_of_part_of_the_state() {
        let bd = |ncells, n| Structure::BlockDiagonal { ncells, n };
        let all: Vec<usize> = (0..12).collect();
        // A leaf that writes every DOF keeps its operators' structure.
        assert_eq!(leaf_structure(bd(4, 3), &all, 12), bd(4, 3));
        assert_eq!(leaf_structure(Structure::Dense, &all, 12), Structure::Dense);
        // Whole species: block diagonal over the leaf's own.
        assert_eq!(
            leaf_structure(bd(4, 3), &[0, 1, 2, 3, 8, 9, 10, 11], 12),
            bd(4, 2)
        );
        assert_eq!(leaf_structure(bd(4, 3), &[4, 5, 6, 7], 12), bd(4, 1));
        // Part of a species, or a dense operator: dense.
        assert_eq!(
            leaf_structure(bd(4, 3), &[0, 1, 2, 3, 4, 5], 12),
            Structure::Dense
        );
        assert_eq!(
            leaf_structure(bd(4, 3), &[1, 2, 3, 4], 12),
            Structure::Dense
        );
        assert_eq!(
            leaf_structure(Structure::Dense, &[0, 1], 12),
            Structure::Dense
        );
    }

    #[test]
    fn globs() {
        assert!(glob("k*", "k1"));
        assert!(glob("*", "a.b"));
        assert!(glob("a*c", "abbc"));
        assert!(!glob("a*c", "abb"));
    }

    #[test]
    fn linsolve_options() {
        let block = Structure::BlockDiagonal { ncells: 2, n: 3 };
        let ls = |v: serde_json::Value| linsolve(Some(&v), block, "l", true);
        assert!(matches!(
            ls(serde_json::json!({"block_lu": {"pivot": false}})),
            Ok(LinsolveKind::BlockLu { pivot: false })
        ));
        assert!(matches!(
            ls(serde_json::json!({"block_lu": {"refine": 0}})),
            Ok(LinsolveKind::BlockLu { pivot: true })
        ));
        for bad in [
            serde_json::json!({"block_lu": {"pivot": "false"}}),
            serde_json::json!({"block_lu": {"pivot": 0}}),
            serde_json::json!({"block_lu": {"refine": null}}),
            serde_json::json!({"block_lu": {"refine": -1}}),
            serde_json::json!({"block_lu": {"restart": 30}}),
            serde_json::json!({"block_lu": true}),
        ] {
            assert!(matches!(ls(bad.clone()), Err(Error::Config(_))), "{bad}");
        }
        assert!(matches!(
            ls(serde_json::json!({"block_lu": {"refine": 1}})),
            Err(Error::Unimplemented(_))
        ));
        // D246: static_block_lu takes no options and needs block_diagonal
        // storage.
        for ok in [
            serde_json::json!("static_block_lu"),
            serde_json::json!({"static_block_lu": {}}),
        ] {
            assert!(matches!(ls(ok), Ok(LinsolveKind::StaticBlockLu)));
        }
        assert!(matches!(
            ls(serde_json::json!({"static_block_lu": {"pivot": false}})),
            Err(Error::Config(_))
        ));
        for structure in [
            Structure::Dense,
            Structure::Column {
                ncols: 2,
                n: 3,
                nv: 4,
                stride: 1,
                kl: 1,
                ku: 1,
            },
        ] {
            assert!(matches!(
                linsolve(
                    Some(&serde_json::json!("static_block_lu")),
                    structure,
                    "l",
                    true
                ),
                Err(Error::Config(_))
            ));
        }
    }
}
