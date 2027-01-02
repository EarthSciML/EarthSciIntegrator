//! The direct driver of a grouped subcycle under `tolerance`
//! (spec/partitioning.md §3.5): every group runs its own trials
//! ([`TrialLane`]), at its own time, size and phase, and all of them go
//! through one cycle of positions together.
//!
//! A lane is one run of a group's child over one interval: a trial's whole
//! substep or one of its halves, a quarter, or a half of a location iterate.
//! Whatever its run is, a lane passes the same positions in the same order,
//! the nodes after the leading ones, the leading nodes at the run's end,
//! the switching values and the limits, and then begins its next run at the
//! next cycle. A lane that needs nothing at a position is masked there. At
//! a position the documents of all lanes are evaluated in shared calls
//! ([`PlannedFrozen::evaluate_wide`]), a leaf runs stage by stage for all
//! lanes ([`earthsci_integrator_solvers::ros_lanes`]), and any other node is
//! each lane's own.
//!
//! The lanes work in one model state, each on its group's elements
//! (spec/methods.md §18.5). A lane keeps its trials' scopes, persistent
//! state, parameters and records, and the groups are merged in group order
//! (D208), so the result is the one of the groups run one after another,
//! bit for bit. A call holds the lanes at the position and a group that is
//! done gives its place to the next (`compact`), or it has the batch's
//! width whichever lanes are there: the second is the meaning, the first
//! leaves work out.

use super::*;
use crate::lanes::{emptied, LeafFaultScope};
use crate::leaf::lanes::{HostLanes, HostLists, LaneLeaf, LaneNext, Stages};
use crate::planned::wide::{WidePoint, WideResults, WideScope, WideState};
use crate::planned::{invariant_docs, GroupScope, InvariantScope, PlannedFrozen, PlannedMap};
use crate::trials::Phase;
use earthsci_integrator_solvers::ros_lanes::StaticLanes;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use trials::{At, TrialLane};

/// What a lane's trials keep on the thread, while another lane runs.
#[derive(Default)]
struct Parked {
    holds: Option<crate::forcing::TrialHolds>,
    jacobians: Option<Box<dyn std::any::Any>>,
    chords: Option<crate::kept_chord::Invocation>,
}

impl Parked {
    fn swap(&mut self) {
        crate::forcing::swap_trial_holds(&mut self.holds);
        crate::leaf::swap_trial_jacobians(&mut self.jacobians);
        crate::kept_chord::swap(&mut self.chords);
    }
}

/// A lane's code runs while this lives: its trials' scopes are the
/// thread's, and evaluations are at its cells.
struct Active<'h> {
    parked: &'h RefCell<Parked>,
    _group: GroupScope,
    _faults: LeafFaultScope,
}

impl<'h> Active<'h> {
    fn enter(
        parked: &'h RefCell<Parked>,
        sets: &Arc<[String]>,
        groups: &[GroupRun],
        g: usize,
    ) -> Self {
        parked.borrow_mut().swap();
        Active {
            parked,
            _group: GroupScope::enter(sets.clone(), groups[g].cells.clone()),
            _faults: LeafFaultScope::enter(g),
        }
    }
}

impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.parked.borrow_mut().swap();
    }
}

/// The lane of a place: a group in its trials.
struct Lane<'t, 'p: 't, T: Scalar> {
    g: usize,
    trials: TrialLane<'t, 'p, T>,
    ex: Exec<'p, 'p, T>,
    /// A run is open, and whether its error leaves the trial's start.
    open: bool,
    begun: bool,
    /// Runs of its nodes, the lane's share of the batch's cost (D216).
    runs: u64,
}

impl<'t, 'p: 't, T: Scalar> Lane<'t, 'p, T> {
    /// Takes the lane through what needs no evaluation shared with others,
    /// to the next position it waits at; `true` when its trials are over.
    fn advance(&mut self, u: &mut [T]) -> Result<bool, Error> {
        let (ex, trials) = (&mut self.ex, &mut self.trials);
        loop {
            if self.open {
                match trials.at {
                    At::Close => {
                        ex.trial_close(trials, u)?;
                        self.open = false;
                    }
                    At::Pair => {
                        ex.trial_step(trials, u)?;
                        continue;
                    }
                    _ => return Ok(false),
                }
            }
            if trials.d.phase == Phase::Done {
                return Ok(true);
            }
            self.begun = trials.d.phase != Phase::Start;
            self.open = true;
            ex.trial_open(trials, u)?;
        }
    }
}

impl<T: Scalar> Exec<'_, '_, T> {
    /// Whether a grouped subcycle's groups can run as lanes of trials: under
    /// `tolerance`, every group's child a sequence, with no increments, of
    /// maps, solves and leaves of fixed steps
    /// ([`LeafSpec::trial_lane_refusal`]) after its leading maps and solves;
    /// no values handed between nodes; and the run neither records an
    /// adjoint nor samples.
    pub(super) fn lockstep_trials(
        &self,
        groups: &[GroupRun],
        after: usize,
        tolerance: Option<&GroupTolerance>,
    ) -> bool {
        tolerance.is_some()
            && self.adj.is_none()
            && self.sample.is_none()
            && self.replay.is_none()
            && self.sched.handed.runs.is_empty()
            && groups.iter().all(|gr| {
                let SNode::Sequence {
                    children,
                    increments: None,
                    ..
                } = &gr.child
                else {
                    return false;
                };
                gr.writes.is_some()
                    && children.iter().enumerate().all(|(i, c)| match c {
                        SNode::Map { .. } | SNode::Solve { .. } => true,
                        SNode::Leaf { idx, .. } => {
                            i >= after && self.sched.leaves[*idx].trial_lane_refusal().is_none()
                        }
                        _ => false,
                    })
            })
    }
}

/// The places of a batch and what their lanes share.
struct Places<'t, 'p: 't, 'm, T: Scalar> {
    seed: &'m ExecSeed<'m, T>,
    groups: &'t [GroupRun],
    sets: &'t Arc<[String]>,
    spec: Option<&'t LimitSpec>,
    model: &'m RefCell<&'m mut [T]>,
    u0: &'t [T],
    first_failed: &'m AtomicUsize,
    compact: bool,
    lanes: Vec<Option<Lane<'t, 'p, T>>>,
    parked: Vec<RefCell<Parked>>,
    done: Vec<(usize, GroupDone<T>, u64)>,
    /// The places whose lanes stand at the position.
    here: Vec<usize>,
    shared: SharedLists<T>,
    leaf: LeafLists<'m, T>,
}

/// What the shared calls of a position work in, kept from one position to the
/// next.
struct SharedLists<T: 'static> {
    docs: Vec<&'static PlannedFrozen>,
    points: Vec<WidePoint<'static, T>>,
    /// The results of a position that is over, emptied.
    results: Option<Rc<Vec<WideResults>>>,
    /// Each lane's invariants.
    invariants: Vec<Option<InvariantScope>>,
}

impl<T> Default for SharedLists<T> {
    fn default() -> Self {
        SharedLists {
            docs: Vec::new(),
            points: Vec::new(),
            results: None,
            invariants: Vec::new(),
        }
    }
}

impl<T> SharedLists<T> {
    /// No results, for a position's calls to add to.
    fn take_results(&mut self) -> Rc<Vec<WideResults>> {
        self.results.take().unwrap_or_default()
    }

    /// Keeps the memory of the results of a position that is over.
    fn keep_results(&mut self, mut of: Rc<Vec<WideResults>>) {
        if let Some(results) = Rc::get_mut(&mut of) {
            results.clear();
            self.results = Some(of);
        }
    }
}

/// What a leaf of several lanes works in, kept from one leaf to the next.
struct LeafLists<'m, T: Scalar> {
    groups: Vec<usize>,
    runs: Vec<Option<LaneLeaf<'m, T>>>,
    /// Each lane's invocation, and its result.
    of: Vec<LeafRun>,
    results: Vec<Option<Result<(), Error>>>,
    attempting: Vec<usize>,
    trying: Vec<usize>,
    /// One lane's leaf state.
    x: Vec<T>,
    factors: StaticLanes<T>,
    host: HostLists,
}

/// One lane's invocation of a leaf.
struct LeafRun {
    idx: usize,
    path: Invocation,
    t: f64,
    to: f64,
}

impl<T: Scalar> Default for LeafLists<'_, T> {
    fn default() -> Self {
        LeafLists {
            groups: Vec::new(),
            runs: Vec::new(),
            of: Vec::new(),
            results: Vec::new(),
            attempting: Vec::new(),
            trying: Vec::new(),
            x: Vec::new(),
            factors: StaticLanes::default(),
            host: HostLists::default(),
        }
    }
}

impl<'t, 'p: 't, 'm, T: Scalar> Places<'t, 'p, 'm, T> {
    fn lane(&self, place: usize) -> &Lane<'t, 'p, T> {
        self.lanes[place].as_ref().expect("a lane at the position")
    }

    fn running(&self) -> bool {
        self.lanes.iter().any(|l| l.is_some())
    }

    /// The places whose lanes stand at `at`, in `to`.
    fn at(&self, at: At, to: &mut Vec<usize>) {
        let here = |p: &usize| self.lanes[*p].as_ref().is_some_and(|l| l.trials.at == at);
        to.clear();
        to.extend((0..self.lanes.len()).filter(here));
    }

    /// Runs `f` for the lane of `place`, within its scopes, on the results
    /// `from` of its point `k`.
    fn visit<R>(
        &mut self,
        place: usize,
        (from, k): (&Rc<Vec<WideResults>>, usize),
        f: impl FnOnce(&mut Lane<'t, 'p, T>, &mut [T]) -> Result<R, Error>,
    ) -> (Result<R, Error>, Option<Error>) {
        let lane = self.lanes[place].as_mut().expect("a lane at the position");
        let _active = Active::enter(&self.parked[place], self.sets, self.groups, lane.g);
        let r = {
            let _wide = WideScope::enter(from, k);
            f(lane, &mut self.model.borrow_mut())
        };
        let fault = lockstep::shared_fault(from, k, r.is_ok());
        (r, fault)
    }

    /// The lane of `place` goes to its next position. A lane that ends, or
    /// whose run `r` was an error, leaves its place.
    fn go_on(&mut self, place: usize, r: Result<(), Error>) {
        let on = r.and_then(|()| {
            let lane = self.lanes[place].as_mut().expect("a lane at the position");
            let _active = Active::enter(&self.parked[place], self.sets, self.groups, lane.g);
            lane.advance(&mut self.model.borrow_mut())
        });
        match on {
            Ok(false) => {}
            Ok(true) => self.ended(place, Ok(())),
            Err(e) => self.ended(place, Err(e)),
        }
    }

    /// The group of `place` is done, with `r`: its result. Its elements of
    /// the model state are the invocation's start's again.
    fn ended(&mut self, place: usize, r: Result<(), Error>) {
        let lane = self.lanes[place].take().expect("a lane that ends");
        let _active = Active::enter(&self.parked[place], self.sets, self.groups, lane.g);
        let Lane {
            g,
            trials,
            ex,
            begun,
            runs,
            ..
        } = lane;
        let m: &mut [T] = &mut self.model.borrow_mut();
        if r.is_err() {
            self.first_failed.fetch_min(g, Ordering::Relaxed);
            if begun {
                // A trial's error leaves the trial's start.
                trials.to_start(m);
            }
        }
        let n = r.map(|()| trials.progress.substeps);
        // Its scopes end while they are the thread's.
        drop(trials);
        let persist = (ex.persist.iter_mut())
            .map(|p| std::mem::replace(p, LeafPersist::new(None)))
            .collect();
        let writes = self.groups[g].writes.as_deref();
        let values = (writes.expect("checked by the caller").iter())
            .map(|&j| std::mem::replace(&mut m[j], self.u0[j]))
            .collect();
        self.done
            .push((g, ex.group_done(n, values, persist), runs.max(1)));
    }

    /// The solve that the lane of `place` runs at `at`, if it runs one.
    fn solve(&self, at: At, place: usize) -> Option<&'m SolveSpec<T>> {
        let (At::Rest(i) | At::Lead(i)) = at else {
            return None;
        };
        match &self.lane(place).trials.set.nodes().0[i] {
            SNode::Solve { idx, .. } => Some(&self.seed.sched.solves[*idx]),
            _ => None,
        }
    }

    /// What the solves of the lanes `places` at `at` hold for their whole
    /// invocation, where their first evaluation is shared, which reads it:
    /// the operators' invariant observeds (spec/plan.md §6.13) at each
    /// lane's state, one per lane, or none where the operators have none,
    /// into `own`. A lane whose shared call was at fault leaves `places`.
    fn invariants(
        &mut self,
        at: At,
        places: &mut Vec<usize>,
        own: &mut Vec<Option<InvariantScope>>,
    ) {
        own.clear();
        let solve = self.solve(at, places[0]);
        let Some(solve) = solve
            .filter(|s| first_of_solve(s).is_some() && invariant_docs(&s.ops).next().is_some())
        else {
            return;
        };
        let mut from = self.shared.take_results();
        // A solve in another scalar type evaluates them at its state in `f64`
        // as well, which a shared call does not.
        if T::NAME == "f64" {
            let mut docs = emptied(std::mem::take(&mut self.shared.docs));
            docs.extend(invariant_docs(&solve.ops));
            self.share(&docs, at, places, &[], &mut from);
            self.shared.docs = emptied(docs);
        }
        let mut k = 0;
        places.retain(|&place| {
            let (r, fault) = self.visit(place, (&from, k), |lane, u| {
                // One that fails is the solve's own error.
                let t = lane.trials.time();
                Ok(lockstep::invariants_at(&solve.ops, u, &lane.ex.p, t))
            });
            k += 1;
            match fault.map_or(r, Err) {
                Ok(values) => {
                    own.push(values);
                    true
                }
                Err(e) => {
                    self.go_on(place, Err(e));
                    false
                }
            }
        });
        self.shared.keep_results(from);
    }

    /// The documents that the lanes `places` evaluate at `at`, a position
    /// other than a leaf's, evaluated for all of them, a solve's with the
    /// lanes' `invariants`, into `to`.
    fn evaluate(
        &mut self,
        at: At,
        places: &[usize],
        invariants: &[Option<InvariantScope>],
        to: &mut Rc<Vec<WideResults>>,
    ) {
        let mut docs = emptied(std::mem::take(&mut self.shared.docs));
        let first = &self.lane(places[0]).trials;
        match at {
            At::Rest(i) | At::Lead(i) => match &first.set.nodes().0[i] {
                SNode::Map { idx, .. } => {
                    let map = &self.seed.sched.maps[*idx];
                    if map.binds.is_empty() && map.only.is_some() {
                        docs.extend(PlannedMap::of(map.op.as_ref()).and_then(PlannedMap::wide));
                    }
                }
                // A solve's first evaluation: its frozen documents at the
                // state it starts from.
                SNode::Solve { idx, .. } => {
                    docs.extend(first_of_solve(&self.seed.sched.solves[*idx]));
                }
                SNode::Leaf { .. } => unreachable!("a leaf's position"),
                _ => {}
            },
            At::Regime => docs.extend(first.regime_doc()),
            At::Limits => {
                let entries = self.spec.iter().flat_map(|s| &s.entries);
                docs.extend(entries.filter_map(|e| match e {
                    LimitEntry::Observed(_, f) => PlannedFrozen::of(f.as_ref()),
                    LimitEntry::Max(_) => None,
                }));
            }
            At::Pair | At::Close => {}
        }
        self.share(&docs, at, places, invariants, to);
        self.shared.docs = emptied(docs);
    }

    /// Evaluates `docs` for the lanes `places` at `at` in shared calls, into
    /// `to`, which holds none.
    fn share(
        &mut self,
        docs: &[&PlannedFrozen],
        at: At,
        places: &[usize],
        invariants: &[Option<InvariantScope>],
        to: &mut Rc<Vec<WideResults>>,
    ) {
        if docs.is_empty() {
            return;
        }
        let mut points: Vec<WidePoint<'_, T>> = emptied(std::mem::take(&mut self.shared.points));
        let maps = match at {
            At::Rest(i) | At::Lead(i) => {
                let child = &self.lane(places[0]).trials.set.nodes().0[i];
                matches!(child, SNode::Map { .. })
            }
            _ => false,
        };
        let store = crate::handed::Store::default();
        let u = self.model.borrow();
        points.extend(places.iter().enumerate().map(|(k, &p)| {
            let lane = self.lane(p);
            let t = lane.trials.time();
            let cell = match at {
                At::Regime => lane.trials.regime_cells(),
                _ => None,
            };
            WidePoint {
                column: 0,
                group: lane.g,
                u: WideState::Whole(&u[..]),
                cell: cell.unwrap_or(&self.groups[lane.g].cells),
                p: &lane.ex.p,
                t: if maps { t.max(lane.ex.min_map_time) } else { t },
                store: &store,
                invariants: invariants.get(k).and_then(Option::as_ref),
                own: &[],
                step: None,
            }
        }));
        let batch = (!self.compact).then_some(self.lanes.len());
        let eval = |d: &&PlannedFrozen| d.wide().evaluate(self.sets, &points, batch, None);
        let results = Rc::get_mut(to).expect("no lane reads them yet");
        results.extend(docs.iter().filter_map(eval));
        let points = emptied(points);
        drop(u);
        self.shared.points = points;
    }

    /// The position `at` for the lanes that stand there.
    fn position(&mut self, at: At) {
        let mut places = std::mem::take(&mut self.here);
        self.at(at, &mut places);
        if let Some(&first) = places.first() {
            self.run_position(at, first, &mut places);
        }
        self.here = places;
    }

    /// The position `at` for the lanes `places`, the first of which is
    /// `first`.
    fn run_position(&mut self, at: At, first: usize, places: &mut Vec<usize>) {
        crate::profile::round(places.len());
        let leaf = match at {
            At::Rest(i) => match &self.lane(first).trials.set.nodes().0[i] {
                SNode::Leaf { .. } => Some(i),
                _ => None,
            },
            _ => None,
        };
        let mut invariants = std::mem::take(&mut self.shared.invariants);
        if leaf.is_none() {
            self.invariants(at, places, &mut invariants);
        }
        let mut from = self.shared.take_results();
        match leaf {
            Some(i) => self.leaf(i, places),
            None if !places.is_empty() => self.evaluate(at, places, &invariants, &mut from),
            None => {}
        }
        for (k, &place) in places.iter().enumerate() {
            let ran = leaf.map(|_| {
                self.leaf.results[k]
                    .take()
                    .expect("every lane ran the leaf")
            });
            InvariantScope::offer(invariants.get(k).cloned().flatten());
            let (r, fault) = self.visit(place, (&from, k), |lane, u| {
                lane.runs += 1;
                let r = match ran {
                    Some(r) => r,
                    None => lane.ex.trial_node(&mut lane.trials, u),
                };
                lane.ex.trial_moved(&mut lane.trials, u, r)
            });
            InvariantScope::offer(None);
            self.go_on(place, fault.map_or(r, Err));
        }
        invariants.clear();
        self.shared.invariants = invariants;
        self.shared.keep_results(from);
    }

    /// The leaf at child `i` for the lanes `places`, each over its own
    /// interval, in lock step. Leaves each lane's result in
    /// [`LeafLists::results`].
    fn leaf(&mut self, i: usize, places: &[usize]) {
        let (seed, model) = (self.seed, self.model);
        let mut lists = std::mem::take(&mut self.leaf);
        let LeafLists {
            groups: gs,
            runs,
            of,
            results,
            attempting,
            trying,
            x,
            factors,
            host: in_host,
        } = &mut lists;
        gs.clear();
        gs.extend(places.iter().map(|&p| self.lane(p).g));
        let gs = &*gs;
        let (parked, sets, groups) = (&self.parked, self.sets, self.groups);
        let scope = |n: usize| Active::enter(&parked[places[n]], sets, groups, gs[n]);
        results.clear();
        results.resize_with(places.len(), || None);
        runs.clear();
        of.clear();
        for (n, &place) in places.iter().enumerate() {
            let lane = self.lanes[place].as_mut().expect("a lane at the position");
            let SNode::Leaf { id, idx } = &lane.trials.set.nodes().0[i] else {
                unreachable!("the groups' children are alike");
            };
            let idx = *idx;
            let leaf = &seed.sched.leaves[idx];
            let (t, to) = lane.trials.d.span();
            let ex = &mut lane.ex;
            let path = ex.path(id);
            crate::profile::invoked(&leaf.id);
            let _a = scope(n);
            x.clear();
            x.extend({
                let m = model.borrow();
                leaf.dofs.iter().map(move |&j| m[j])
            });
            let run = LaneLeaf::begin(
                leaf,
                x,
                model,
                ex.persist[idx - ex.persist_start].clone(),
                ex.p.of_run(seed.p),
                t,
                to,
                ex.macro_dt,
                ex.macro_index,
                ex.tight_newton,
            );
            of.push(LeafRun { idx, path, t, to });
            runs.push(match run {
                Ok(run) => Some(run),
                Err(e) => {
                    results[n] = Some(Err(e));
                    None
                }
            });
        }
        let LeafMethod::Ros(method, _) = &seed.sched.leaves[of[0].idx].method else {
            unreachable!("checked by lockstep_trials")
        };
        let stages = Stages::default();
        loop {
            attempting.clear();
            for (n, run) in runs.iter_mut().enumerate() {
                let Some(run) = run else { continue };
                let _a = scope(n);
                if let LaneNext::Attempt = run.next() {
                    run.share();
                    attempting.push(n);
                }
            }
            if attempting.is_empty() {
                break;
            }
            trying.clone_from(attempting);
            while !trying.is_empty() {
                let host = &mut HostLanes {
                    lanes: runs,
                    factors,
                    lists: in_host,
                    scope: &scope,
                    stages: &stages,
                    group: &|n| (gs[n], &groups[gs[n]].cells),
                    broken: None,
                    direct: true,
                    batch: (!self.compact).then_some(self.lanes.len()),
                };
                earthsci_integrator_solvers::ros_lanes::attempt(method, host, trying);
                trying.retain(|&n| runs[n].as_mut().expect("attempting").again());
            }
            for &n in attempting.iter() {
                runs[n].as_mut().expect("attempting").decide();
            }
        }
        for (n, (run, of)) in runs.drain(..).zip(of.drain(..)).enumerate() {
            let Some(run) = run else { continue };
            let leaf = &seed.sched.leaves[of.idx];
            let ex = &mut self.lanes[places[n]].as_mut().expect("at the leaf").ex;
            x.clear();
            x.resize(leaf.dofs.len(), T::from_f64(0.0));
            let (out, persist) = run.end(x);
            let slot = of.idx - ex.persist_start;
            ex.persist[slot] = persist;
            put_own(&mut model.borrow_mut(), &leaf.dofs, x);
            let _a = scope(n);
            results[n] = Some(ex.leaf_record(of.idx, of.path, of.t, of.to - of.t, &out, None));
        }
        self.leaf = lists;
    }
}

/// The document of a solve's first evaluation, where the lanes can share it.
fn first_of_solve<T: Scalar>(solve: &SolveSpec<T>) -> Option<&PlannedFrozen> {
    (solve.info.frozen.as_ref())
        .filter(|_| !solve.warm_initial)
        .and_then(|f| PlannedFrozen::of(f.0.as_ref()))
}

/// Runs the groups `batch` of a grouped subcycle under `tol` over
/// `[t0, t1]` on the calling thread, at most `places` at a time, each from
/// the state `u0` and the persistent state `persist0`. `model` is the
/// thread's copy of `u0`. Returns each group's run as D208's threads leave
/// it, with its runs of nodes. A group after the first failed one
/// (`first_failed`) stops at its next trial or never starts. `factors` is for
/// the batch's `static_block_lu` lanes.
#[allow(clippy::too_many_arguments)]
pub(super) fn trial_batch<'m, T: Scalar>(
    seed: &'m ExecSeed<'m, T>,
    groups: &[GroupRun],
    batch: &[usize],
    places: usize,
    sets: &Arc<[String]>,
    spec: Option<&LimitSpec>,
    after: usize,
    tol: &GroupTolerance,
    compact: bool,
    u0: &[T],
    model: &'m RefCell<&'m mut [T]>,
    persist0: &[LeafPersist],
    t0: f64,
    t1: f64,
    first_failed: &'m AtomicUsize,
    factors: StaticLanes<T>,
) -> Vec<(usize, GroupDone<T>, u64)> {
    let mut persists: Vec<(usize, Vec<LeafPersist>)> = (batch.iter())
        .map(|&g| lockstep::node_persist(persist0, &groups[g].leaves))
        .collect();
    let mut waiting = persists.iter_mut().zip(batch);
    LeafFaultScope::begin();
    let places = places.min(batch.len());
    let len = batch.first().map_or(0, |&g| match &groups[g].child {
        SNode::Sequence { children, .. } => children.len(),
        _ => 1,
    });
    let cycle: Vec<At> = (after..len)
        .map(At::Rest)
        .chain((0..after).map(At::Lead))
        .chain([At::Regime, At::Limits])
        .collect();
    let mut run = Places {
        seed,
        groups,
        sets,
        spec,
        model,
        u0,
        first_failed,
        compact,
        lanes: (0..places).map(|_| None).collect(),
        parked: (0..places).map(|_| RefCell::default()).collect(),
        done: Vec::with_capacity(batch.len()),
        here: Vec::with_capacity(places),
        shared: SharedLists::default(),
        leaf: LeafLists {
            factors,
            ..LeafLists::default()
        },
    };
    loop {
        // An empty place takes the next group.
        for place in 0..places {
            while run.lanes[place].is_none() {
                let Some(((start, persist), &g)) = waiting.next() else {
                    break;
                };
                if first_failed.load(Ordering::Relaxed) < g {
                    continue;
                }
                let mut ex = seed.exec(persist, Some((first_failed, g)));
                ex.persist_start = *start;
                let gr = &groups[g];
                let trials = {
                    let _active = Active::enter(&run.parked[place], sets, groups, g);
                    TrialLane::new(&ex, gr, after, spec, g, tol, u0.len(), t0, t1, true)
                };
                run.lanes[place] = Some(Lane {
                    g,
                    trials,
                    ex,
                    open: false,
                    begun: false,
                    runs: 0,
                });
                run.go_on(place, Ok(()));
            }
        }
        if !run.running() {
            break;
        }
        for &at in &cycle {
            run.position(at);
        }
    }
    debug_assert!(
        (model.borrow().iter().zip(u0)).all(|(a, b)| a.to_bits_u64() == b.to_bits_u64()),
        "a group wrote outside its written DOFs"
    );
    run.done
}
