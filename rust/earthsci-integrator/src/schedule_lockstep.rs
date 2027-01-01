//! A grouped subcycle's groups run as the lanes of lock-step batches
//! (D232, docs/design_lane_batching.md §7.2 tier B, spec/partitioning.md
//! §3.5).
//!
//! One thread drives a batch: every lane (a group) runs its own substeps
//! under the limits at its cells (spec/methods.md §18.2), and within a
//! substep its leaf's invocation, but every lane attempts its next step
//! together with the others, stage by stage
//! ([`earthsci_integrator_solvers::ros_lanes::attempt`]), so that each
//! evaluation of the batch is one round ([`crate::lanes::round`]) in which
//! every lane's evaluation at its cells is served in lane-program calls.
//! A lane that ends its substep starts its next one at the next attempt; a
//! lane that ends its last, or fails, leaves the batch, which goes on with
//! the others (compaction: the remaining lanes fill the calls). Each lane
//! keeps its own values (at its group's DOFs), persistent state, tape and
//! counts, over one copy of the subcycle's start state per thread, merged in
//! group order exactly as D208's threads merge them, so the result is the
//! one of the groups run one after another, bit for bit.

use super::*;
use crate::leaf::lanes::{HostLanes, LaneLeaf, LaneNext, Stages};
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "schedule_direct.rs"]
mod direct;
pub use direct::direct_served;
pub(super) use direct::{direct_batch, BatchColumn};

impl<T: Scalar> Exec<'_, '_, T> {
    /// The leaf (id and index) of each group of a grouped subcycle when
    /// its groups can run as lanes of lock-step batches (D232): under
    /// limits (rule mode, no `tolerance`) with no leading solves, each
    /// group's child one leaf (or a sequence of one leaf with no
    /// increments) that [`LaneLeaf`] serves, every one of the
    /// same method; and the run neither records an adjoint nor samples.
    pub(super) fn lockstep_leaves(
        &self,
        groups: &[GroupRun],
        after: usize,
        limits: &Option<usize>,
        tolerance: Option<&GroupTolerance>,
    ) -> Option<Vec<(String, usize)>> {
        if tolerance.is_some()
            || limits.is_none()
            || after != 0
            || self.adj.is_some()
            || self.sample.is_some()
        {
            return None;
        }
        let mut method: Option<&str> = None;
        groups
            .iter()
            .map(|gr| {
                // A sequence of one leaf, with no increments, runs the leaf.
                let child = match &gr.child {
                    SNode::Sequence {
                        children,
                        increments: None,
                        ..
                    } if children.len() == 1 => &children[0],
                    c => c,
                };
                let SNode::Leaf { id, idx } = child else {
                    return None;
                };
                let leaf = &self.sched.leaves[*idx];
                if leaf.lockstep_refusal().is_some() {
                    return None;
                }
                // A lane keeps the group's values at its leaf's DOFs alone.
                if gr.writes.as_deref() != Some(leaf.dofs.as_slice()) {
                    return None;
                }
                let LeafMethod::Ros(m, _) = &leaf.method else {
                    return None;
                };
                match method {
                    None => method = Some(&m.name),
                    Some(n) if n != m.name => return None,
                    Some(_) => {}
                }
                Some((id.clone(), *idx))
            })
            .collect()
    }
}

/// Where a lane is in its group's run.
struct Lane {
    /// The group.
    g: usize,
    /// The current substep `[a, b]` and the substeps done.
    a: f64,
    b: f64,
    progress: crate::profile::GroupProgress,
    /// The current invocation's tape path.
    path: String,
    /// The group's result, once it has one.
    res: Option<Result<usize, Error>>,
    /// Step attempts, the lane's share of the batch's cost (D216).
    attempts: u64,
}

/// Runs the groups `batch` of a grouped subcycle over `[t0, t1]` as one
/// lock-step batch on the calling thread, each from the state `u0` and the
/// persistent state `persist0`; `leaves` is each group's leaf
/// ([`Exec::lockstep_leaves`]) and `spec` the subcycle's limits. `model`
/// is the thread's copy of `u0`, which every lane shares: a lane keeps
/// only its own values (at its leaf's DOFs, the group's written DOFs) and
/// places them in `model` for the length of a call, which puts back what
/// was there, so `model` is `u0` again when the batch ends. Returns each
/// group's run as D208's threads leave it, with its attempts. A group
/// after the first failed one (`first_failed`, shared with the other
/// batches) stops at its next substep or never starts, as on D208's
/// threads.
#[allow(clippy::too_many_arguments)]
pub(super) fn batch<'m, T: Scalar>(
    seed: &'m ExecSeed<'m, T>,
    groups: &[GroupRun],
    leaves: &[(String, usize)],
    batch: &[usize],
    sets: &Arc<[String]>,
    spec: &LimitSpec,
    u0: &[T],
    model: &'m RefCell<&'m mut [T]>,
    persist0: &[LeafPersist],
    t0: f64,
    t1: f64,
    first_failed: &'m AtomicUsize,
) -> Vec<(usize, GroupDone<T>, u64)> {
    let sched = seed.sched;
    let nl = batch.len();
    // Each lane's values at its group's written DOFs, which are its
    // leaf's (lockstep_leaves), and its leaf's persistent state.
    let mut owns: Vec<Vec<T>> = Vec::with_capacity(nl);
    let mut pps = Vec::with_capacity(nl);
    let mut lanes: Vec<Lane> = Vec::with_capacity(nl);
    let mut skipped = vec![false; nl];
    for (l, &g) in batch.iter().enumerate() {
        // Work is ordered by cost, so a later batch can still hold an
        // earlier group. Skip only the groups after the first failure.
        skipped[l] = first_failed.load(Ordering::Relaxed) < g;
        let writes = groups[g].writes.as_deref().expect("checked by the caller");
        owns.push(if skipped[l] {
            Vec::new()
        } else {
            writes.iter().map(|&j| u0[j]).collect()
        });
        pps.push(if skipped[l] {
            LeafPersist::new(None)
        } else {
            persist0[leaves[g].1].clone()
        });
        lanes.push(Lane {
            g,
            a: t0,
            b: t0,
            progress: crate::profile::GroupProgress::new(g),
            path: String::new(),
            res: skipped[l].then_some(Ok(0)),
            attempts: 0,
        });
    }
    // Each lane's executor holds only its leaf's persistent state.
    let mut execs: Vec<Exec<'_, '_, T>> = pps
        .iter_mut()
        .zip(batch)
        .map(|(pp, &g)| seed.exec(std::slice::from_mut(pp), Some((first_failed, g))))
        .collect();
    let mut runs: Vec<Option<LaneLeaf<'_, T>>> = (0..nl).map(|_| None).collect();
    let faults: Vec<_> = (0..nl)
        .map(|_| crate::lanes::LeafFaults::default())
        .collect();
    let scope = |l: usize| {
        (
            crate::planned::CellScope::enter(sets.clone(), groups[batch[l]].cells.clone()),
            faults[l].enter(),
        )
    };
    let stages = Stages::new(
        batch.iter().map(|&g| &sched.leaves[leaves[g].1]),
        sets,
        batch.iter().map(|&g| groups[g].cells.as_ref()),
    );
    let mut factors = earthsci_integrator_solvers::ros_lanes::StaticLanes::default();
    let fail = |lane: &mut Lane, e: Error| {
        first_failed.fetch_min(lane.g, Ordering::Relaxed);
        lane.res = Some(Err(e));
    };
    loop {
        // Lanes between substeps start their next one (group_limited's
        // loop head), or end.
        for l in 0..nl {
            let lane = &mut lanes[l];
            if lane.res.is_some() || runs[l].is_some() {
                continue;
            }
            if lane.a == t1 {
                lane.res = Some(Ok(lane.progress.substeps));
                continue;
            }
            let ex = &mut execs[l];
            let (id, idx) = &leaves[lane.g];
            let _s = scope(l);
            let writes = groups[lane.g].writes.as_deref().expect("checked");
            let started = (|| {
                ex.check_stop()?;
                // No leading solves (`after` is 0): the substep's size from
                // the limits at the group, in the model state with the
                // group's values.
                let (h, _, isstop) = with_own(model, writes, &owns[l], |u| {
                    spec.step_at(u, &ex.p, lane.a, t1, "remaining", lane.g)
                })?;
                let b = if isstop { t1 } else { lane.a + h };
                // The leaf node's invocation (exec_node): its path first.
                let path = ex.path(id);
                crate::profile::invoked(id);
                let run = LaneLeaf::begin(
                    &sched.leaves[*idx],
                    &owns[l],
                    model,
                    ex.persist[0].clone(),
                    // The run's vector itself when the lane's is it (D260).
                    if ex.p.as_ptr() == seed.p.as_ptr() && ex.p.len() == seed.p.len() {
                        std::borrow::Cow::Borrowed(seed.p)
                    } else {
                        std::borrow::Cow::Owned(ex.p.to_vec())
                    },
                    lane.a,
                    b,
                    ex.macro_dt,
                    ex.macro_index,
                    ex.tight_newton,
                )?;
                Ok::<_, Error>((b, path, run))
            })();
            match started {
                Ok((b, path, run)) => {
                    lane.b = b;
                    lane.path = path;
                    runs[l] = Some(run);
                }
                Err(e) => fail(lane, e),
            }
        }
        if lanes.iter().all(|l| l.res.is_some()) {
            break;
        }
        // Every running lane's next attempt, or its invocation's end.
        let mut attempting = Vec::with_capacity(nl);
        for l in 0..nl {
            let Some(run) = runs[l].as_mut() else {
                continue;
            };
            match run.next() {
                LaneNext::Attempt => attempting.push(l),
                LaneNext::Done => {
                    let run = runs[l].take().expect("running");
                    let lane = &mut lanes[l];
                    let ex = &mut execs[l];
                    let idx = leaves[lane.g].1;
                    let (out, persist) = run.end(&mut owns[l]);
                    ex.persist[0] = persist;
                    let path = std::mem::take(&mut lane.path);
                    let _faults = faults[l].enter();
                    match ex.leaf_record(idx, path, lane.a, lane.b - lane.a, &out, None) {
                        Ok(()) => {
                            lane.a = lane.b;
                            lane.progress.substeps += 1;
                        }
                        Err(e) => fail(lane, e),
                    }
                }
            }
        }
        if attempting.is_empty() {
            continue;
        }
        let LeafMethod::Ros(m, _) = &sched.leaves[leaves[lanes[attempting[0]].g].1].method else {
            unreachable!("checked by lockstep_leaves")
        };
        let mut host = HostLanes {
            lanes: &mut runs,
            factors: &mut factors,
            scope: &scope,
            stages: &stages,
            group: &|l| (batch[l], &groups[batch[l]].cells),
            broken: None,
        };
        earthsci_integrator_solvers::ros_lanes::attempt(m, &mut host, &attempting);
        if let Some((l, e)) = host.broken {
            runs[l] = None;
            fail(&mut lanes[l], Error::Run(e));
        }
        for &l in &attempting {
            if runs[l].is_none() {
                continue;
            }
            lanes[l].attempts += 1;
            runs[l].as_mut().expect("attempting").decide();
        }
    }
    lanes
        .into_iter()
        .zip(execs)
        .zip(owns)
        .zip(skipped)
        .filter(|(_, skipped)| !skipped)
        .map(|(((lane, ex), values), _)| {
            let persist = std::mem::replace(&mut ex.persist[0], LeafPersist::new(None));
            let done = ex.group_done(lane.res.expect("every lane ended"), values, vec![persist]);
            (lane.g, done, lane.attempts + 1)
        })
        .collect()
}

/// `f` at the model state `model` with a group's values `own` at its
/// written DOFs `writes`; `model` gets back its values there after.
fn with_own<T: Scalar, R>(
    model: &RefCell<&mut [T]>,
    writes: &[usize],
    own: &[T],
    f: impl FnOnce(&[T]) -> R,
) -> R {
    let mut m = model.borrow_mut();
    let saved: Vec<T> = writes
        .iter()
        .zip(own)
        .map(|(&j, &v)| std::mem::replace(&mut m[j], v))
        .collect();
    let r = f(&m);
    for (&j, v) in writes.iter().zip(saved) {
        m[j] = v;
    }
    r
}

/// Which lock-step batches serve a grouped subcycle: D232's, of groups
/// whose children are one adaptive Rosenbrock leaf each, or D252's, of
/// groups whose children are made of nodes [`Exec::lockstep_nodes`] takes,
/// or the direct driver's, of the same groups.
pub(super) enum Lockstep {
    Leaves(Vec<(String, usize)>),
    Nodes,
    Direct { compact: bool },
}

/// Whether a lane of a lock-step batch of nodes (D252) can run `node`: a
/// leaf, map or solve, or a sequence, Strang splitting or fixed subcycle of
/// such nodes. An `every` node, a `split_explicit` node and the subcycles
/// under limits or with groups keep state or a schedule of their own
/// across invocations that a lane does not hold.
fn node_lockstep<T: Scalar>(node: &SNode, solves: &[SolveSpec<T>]) -> bool {
    match node {
        SNode::Leaf { .. } | SNode::Map { .. } => true,
        // D310: the lanes share a thread, but each group owns its Jacobian.
        SNode::Solve { idx, .. } => !solves[*idx].method.chord_subcycle,
        SNode::Sequence { children, .. } | SNode::Strang { children, .. } => {
            children.iter().all(|child| node_lockstep(child, solves))
        }
        SNode::Subcycle { child, .. } => node_lockstep(child, solves),
        SNode::AdaptiveSubcycle { .. }
        | SNode::GroupedSubcycle { .. }
        | SNode::Every { .. }
        | SNode::SplitExplicit { .. } => false,
    }
}

impl<T: Scalar> Exec<'_, '_, T> {
    /// Whether a grouped subcycle's groups can run as lanes of lock-step
    /// batches of nodes (D252): under limits (rule mode, no `tolerance`),
    /// every group's child made of the nodes [`node_lockstep`] takes and
    /// writing only its own DOFs; and the run neither records an adjoint
    /// nor samples.
    pub(super) fn lockstep_nodes(
        &self,
        groups: &[GroupRun],
        limits: &Option<usize>,
        tolerance: Option<&GroupTolerance>,
    ) -> bool {
        tolerance.is_none()
            && limits.is_some()
            && self.adj.is_none()
            && self.sample.is_none()
            && self.replay.is_none()
            && groups
                .iter()
                .all(|gr| gr.writes.is_some() && node_lockstep(&gr.child, &self.sched.solves))
    }
}

/// Where a lane of a batch of nodes is in its substep (group_limited's
/// loop): at child `i` of the leading solves, at the limits, or at child
/// `i` of the rest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pos {
    Lead(usize),
    Limits,
    Rest(usize),
}

/// Copy the group's contiguous leaf entries, keeping their schedule offset.
fn node_persist(persist: &[LeafPersist], leaves: &[usize]) -> (usize, Vec<LeafPersist>) {
    let start = leaves.first().copied().unwrap_or(0);
    (start, persist[start..start + leaves.len()].to_vec())
}

/// A lane of a batch of nodes.
struct NodeLaneState {
    g: usize,
    /// The current substep `[a, b]` and the substeps done.
    a: f64,
    b: f64,
    progress: crate::profile::GroupProgress,
    pos: Pos,
    /// The substep's sequence increment history, and where its leading
    /// solves' tape records start.
    history: Vec<Vec<f64>>,
    r0: usize,
    res: Option<Result<usize, Error>>,
    /// Runs of its nodes, the lane's share of the batch's cost (D216).
    runs: u64,
    /// Its open spans of handed-on values (spec/plan.md §6.14).
    handed: crate::handed::Store,
}

/// What a lane's executor had before a run of a node, which a run that
/// stopped at an evaluation gives back.
struct Before<'a> {
    tape: usize,
    occ: HashMap<String, usize>,
    p: ExecParams<'a>,
    rhs_calls: u64,
    integral: f64,
    stop_states: usize,
    persist: Vec<LeafPersist>,
    history: usize,
}

/// A lane starts its next substep (group_limited's loop head), or ends.
fn start_substep<T: Scalar>(
    lane: &mut NodeLaneState,
    ex: &Exec<'_, '_, T>,
    after: usize,
    t1: f64,
    first_failed: &AtomicUsize,
) {
    if lane.a == t1 {
        lane.res = Some(Ok(lane.progress.substeps));
        return;
    }
    if let Err(e) = ex.check_stop() {
        first_failed.fetch_min(lane.g, Ordering::Relaxed);
        lane.res = Some(Err(e));
        return;
    }
    lane.r0 = ex.tape_out.len();
    lane.history.clear();
    lane.pos = if after > 0 { Pos::Lead(0) } else { Pos::Limits };
}

/// Runs the groups `batch` of a grouped subcycle over `[t0, t1]` as one
/// lock-step batch of nodes (D252) on the calling thread, each from the
/// state `u0` and the persistent state `persist0`, under the limits `spec`
/// with `after` leading solves. Every lane runs its own substeps as
/// group_limited runs them; the lanes at the same node of the child (or at
/// the limits) run it together, a node round ([`crate::lanes::NodeLane`]):
/// each lane runs the node until a run makes no evaluation that was not
/// served, and the evaluations the lanes' runs collect are served together
/// between runs. `model` is the thread's copy of `u0`, which every lane
/// shares, each placing its own values (at its group's written DOFs) there
/// for the length of a run. Returns each group's run as D208's threads
/// leave it, with its runs. A group after the first failed one
/// (`first_failed`, shared with the other batches) stops at its next
/// substep or never starts, as on D208's threads.
#[allow(clippy::too_many_arguments)]
pub(super) fn node_batch<'m, T: Scalar>(
    seed: &'m ExecSeed<'m, T>,
    groups: &[GroupRun],
    batch: &[usize],
    sets: &Arc<[String]>,
    spec: &LimitSpec,
    after: usize,
    u0: &[T],
    model: &'m RefCell<&'m mut [T]>,
    persist0: &[LeafPersist],
    t0: f64,
    t1: f64,
    first_failed: &'m AtomicUsize,
) -> Vec<(usize, GroupDone<T>, u64)> {
    let nl = batch.len();
    let mut skipped = vec![false; nl];
    let mut pps = Vec::with_capacity(nl);
    let mut lanes: Vec<NodeLaneState> = Vec::with_capacity(nl);
    let mut owns: Vec<Vec<T>> = Vec::with_capacity(nl);
    for (l, &g) in batch.iter().enumerate() {
        // Work is ordered by cost, so a later batch can still hold an
        // earlier group. Skip only the groups after the first failure.
        skipped[l] = first_failed.load(Ordering::Relaxed) < g;
        let writes = groups[g].writes.as_deref().expect("checked by the caller");
        owns.push(if skipped[l] {
            Vec::new()
        } else {
            writes.iter().map(|&j| u0[j]).collect()
        });
        pps.push(if skipped[l] {
            (0, Vec::new())
        } else {
            node_persist(persist0, &groups[g].leaves)
        });
        lanes.push(NodeLaneState {
            g,
            a: t0,
            b: t0,
            progress: crate::profile::GroupProgress::new(g),
            pos: Pos::Limits,
            history: Vec::new(),
            r0: 0,
            res: skipped[l].then_some(Ok(0)),
            runs: 0,
            handed: Default::default(),
        });
    }
    let mut execs: Vec<Exec<'_, '_, T>> = pps
        .iter_mut()
        .zip(batch)
        .map(|((start, pp), &g)| {
            let mut ex = seed.exec(pp, Some((first_failed, g)));
            ex.persist_start = *start;
            ex
        })
        .collect();
    // The child's top-level nodes: a sequence's children, or the child.
    let child_of = |g: usize| -> (&[SNode], Option<&SequenceIncrements>) {
        match &groups[g].child {
            SNode::Sequence {
                children,
                increments,
                ..
            } => (children.as_slice(), increments.as_ref()),
            c => (std::slice::from_ref(c), None),
        }
    };
    let start = |lane: &mut NodeLaneState, ex: &Exec<'_, '_, T>| {
        start_substep(lane, ex, after, t1, first_failed)
    };
    for l in 0..nl {
        if lanes[l].res.is_none() {
            start(&mut lanes[l], &execs[l]);
        }
    }
    // The positions in the order a substep takes them.
    let len = child_of(batch[0]).0.len();
    let positions: Vec<Pos> = (0..after)
        .map(Pos::Lead)
        .chain(std::iter::once(Pos::Limits))
        .chain((after..len).map(Pos::Rest))
        .collect();
    while lanes.iter().any(|l| l.res.is_none()) {
        for &pos in &positions {
            let at: Vec<usize> = (0..nl)
                .filter(|&l| lanes[l].res.is_none() && lanes[l].pos == pos)
                .collect();
            if at.is_empty() {
                continue;
            }
            let mut rounds: Vec<crate::lanes::NodeLane> = at
                .iter()
                .map(|_| crate::lanes::NodeLane::default())
                .collect();
            let mut todo: Vec<usize> = (0..at.len()).collect();
            while !todo.is_empty() {
                let mut again = Vec::new();
                for &k in &todo {
                    let l = at[k];
                    let lane = &mut lanes[l];
                    let ex = &mut execs[l];
                    let gr = &groups[lane.g];
                    let writes = gr.writes.as_deref().expect("checked by the caller");
                    let (children, increments) = child_of(lane.g);
                    let before = Before {
                        tape: ex.tape_out.len(),
                        occ: ex.occ.clone(),
                        p: ex.p.clone(),
                        rhs_calls: ex.rhs_calls,
                        integral: ex.integral,
                        stop_states: ex.stop_states.len(),
                        persist: ex.persist.to_vec(),
                        history: lane.history.len(),
                    };
                    // §6.14: the lane's open spans, on the thread for its run.
                    let handed_before = lane.handed.clone();
                    let mut m = model.borrow_mut();
                    for (&j, &v) in writes.iter().zip(&owns[l]) {
                        m[j] = v;
                    }
                    let _scope = crate::planned::CellScope::enter(sets.clone(), gr.cells.clone());
                    let (a, b, g) = (lane.a, lane.b, lane.g);
                    let history = &mut lane.history;
                    let mut body = || -> Result<Option<f64>, Error> {
                        match pos {
                            Pos::Lead(i) => ex
                                .exec_child(children, increments, i, history, &mut m, a, a)
                                .map(|()| None),
                            Pos::Limits => {
                                ex.handed_before_limits(&gr.child, after, &m, a)?;
                                let (h, _, isstop) =
                                    spec.step_at(&m, &ex.p, a, t1, "remaining", g)?;
                                Ok(Some(if isstop { t1 } else { a + h }))
                            }
                            Pos::Rest(i) => ex
                                .exec_child(children, increments, i, history, &mut m, a, b)
                                .map(|()| None),
                        }
                    };
                    let round = &mut rounds[k];
                    let alone = round.run_alone();
                    let broken = round.kernel_broken();
                    let r = {
                        let _handed = crate::handed::StoreScope::enter(&mut lane.handed);
                        if let Some(e) = broken {
                            Err(Error::Run(e))
                        } else if alone {
                            body()
                        } else {
                            round.run(body)
                        }
                    };
                    lane.runs += 1;
                    if !alone && round.stopped() {
                        // Discarded: the lane's executor, values and history
                        // as they were before the run.
                        for &j in writes {
                            m[j] = u0[j];
                        }
                        drop(m);
                        ex.tape_out.truncate(before.tape);
                        ex.occ = before.occ;
                        ex.p = before.p;
                        ex.rhs_calls = before.rhs_calls;
                        ex.integral = before.integral;
                        ex.stop_states.truncate(before.stop_states);
                        ex.invocation_failure = None;
                        for (slot, p) in ex.persist.iter_mut().zip(before.persist) {
                            *slot = p;
                        }
                        lane.history.truncate(before.history);
                        lane.handed = handed_before;
                        again.push(k);
                        continue;
                    }
                    owns[l] = take_own(&mut m, writes, u0);
                    drop(m);
                    match (r, pos) {
                        (Err(e), _) => {
                            first_failed.fetch_min(lane.g, Ordering::Relaxed);
                            lane.res = Some(Err(e));
                        }
                        (Ok(_), Pos::Lead(i)) => {
                            lane.pos = if i + 1 < after {
                                Pos::Lead(i + 1)
                            } else {
                                Pos::Limits
                            };
                        }
                        (Ok(b), Pos::Limits) => {
                            let b = b.expect("the limits give the substep's end");
                            lane.b = b;
                            let r1 = ex.tape_out.len();
                            ex.stamp_solves(lane.r0..r1, b - lane.a);
                            lane.pos = Pos::Rest(after);
                            if after >= len {
                                lane.a = b;
                                lane.progress.substeps += 1;
                                start(lane, ex);
                            }
                        }
                        (Ok(_), Pos::Rest(i)) => {
                            if i + 1 < len {
                                lane.pos = Pos::Rest(i + 1);
                            } else {
                                lane.a = lane.b;
                                lane.progress.substeps += 1;
                                start(lane, ex);
                            }
                        }
                    }
                }
                let mut serving: Vec<&mut crate::lanes::NodeLane> = rounds
                    .iter_mut()
                    .enumerate()
                    .filter(|(k, _)| again.contains(k))
                    .map(|(_, r)| r)
                    .collect();
                crate::lanes::serve_node_round(&mut serving);
                todo = again;
            }
        }
    }
    lanes
        .into_iter()
        .zip(execs)
        .zip(owns)
        .zip(skipped)
        .filter(|(_, skipped)| !skipped)
        .map(|(((lane, ex), values), _)| {
            let persist = ex
                .persist
                .iter_mut()
                .map(|p| std::mem::replace(p, LeafPersist::new(None)))
                .collect();
            let done = ex.group_done(lane.res.expect("every lane ended"), values, persist);
            (lane.g, done, lane.runs.max(1))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_lane_copies_only_its_group_leaf_state() {
        let persist: Vec<_> = (1..=6)
            .map(|i| {
                let mut p = LeafPersist::new(None);
                p.proposal = Some(f64::from(i));
                p
            })
            .collect();
        let (start, lane) = node_persist(&persist, &[2, 3]);
        assert_eq!(start, 2);
        assert_eq!(lane, persist[2..4]);
        assert!(node_persist(&persist, &[]).1.is_empty());
    }
}
