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
//! keeps its own state copy, persistent state, tape and counts, merged in
//! group order exactly as D208's threads merge them, so the result is the
//! one of the groups run one after another, bit for bit.

use super::*;
use crate::leaf::lanes::{HostLanes, LaneLeaf, LaneNext};
use std::sync::atomic::{AtomicUsize, Ordering};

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
    n: usize,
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
/// ([`Exec::lockstep_leaves`]) and `spec` the subcycle's limits. Returns
/// each group's run as D208's threads leave it, with its attempts. A group
/// after the first failed one (`first_failed`, shared with the other
/// batches) stops at its next substep or never starts, as on D208's
/// threads.
#[allow(clippy::too_many_arguments)]
pub(super) fn batch<T: Scalar>(
    seed: &ExecSeed<'_, T>,
    groups: &[GroupRun],
    leaves: &[(String, usize)],
    batch: &[usize],
    sets: &Arc<[String]>,
    spec: &LimitSpec,
    u0: &[T],
    persist0: &[LeafPersist],
    t0: f64,
    t1: f64,
    first_failed: &AtomicUsize,
) -> Vec<(usize, GroupDone<T>, u64)> {
    let sched = seed.sched;
    let nl = batch.len();
    let mut uus: Vec<Vec<T>> = Vec::with_capacity(nl);
    let mut pps: Vec<Vec<LeafPersist>> = Vec::with_capacity(nl);
    let mut lanes: Vec<Lane> = Vec::with_capacity(nl);
    let mut skipped = vec![false; nl];
    for (l, &g) in batch.iter().enumerate() {
        // Work is ordered by cost, so a later batch can still hold an
        // earlier group. Skip only the groups after the first failure.
        skipped[l] = first_failed.load(Ordering::Relaxed) < g;
        uus.push(if skipped[l] { Vec::new() } else { u0.to_vec() });
        pps.push(if skipped[l] {
            Vec::new()
        } else {
            persist0.to_vec()
        });
        lanes.push(Lane {
            g,
            a: t0,
            b: t0,
            n: 0,
            path: String::new(),
            res: skipped[l].then_some(Ok(0)),
            attempts: 0,
        });
    }
    let mut execs: Vec<Exec<'_, '_, T>> = pps
        .iter_mut()
        .zip(batch)
        .map(|(pp, &g)| seed.exec(pp, Some((first_failed, g))))
        .collect();
    let mut runs: Vec<Option<LaneLeaf<'_, T>>> = (0..nl).map(|_| None).collect();
    let scope =
        |l: usize| crate::planned::CellScope::enter(sets.clone(), groups[batch[l]].cells.clone());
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
                lane.res = Some(Ok(lane.n));
                continue;
            }
            let ex = &mut execs[l];
            let (id, idx) = &leaves[lane.g];
            let _s = scope(l);
            let started = (|| {
                ex.check_stop()?;
                // No leading solves (`after` is 0): the substep's size from
                // the limits at the group.
                let (h, _, isstop) =
                    spec.step_at(&uus[l], &ex.p, lane.a, t1, "remaining", lane.g)?;
                let b = if isstop { t1 } else { lane.a + h };
                // The leaf node's invocation (exec_node): its path first.
                let path = ex.path(id);
                let run = LaneLeaf::begin(
                    &sched.leaves[*idx],
                    &uus[l],
                    ex.persist[*idx].clone(),
                    ex.p.to_vec(),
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
                Ok(LaneNext::Attempt) => attempting.push(l),
                Ok(LaneNext::Done) => {
                    let run = runs[l].take().expect("running");
                    let lane = &mut lanes[l];
                    let ex = &mut execs[l];
                    let idx = leaves[lane.g].1;
                    let (out, persist) = run.end(&mut uus[l]);
                    ex.persist[idx] = persist;
                    let path = std::mem::take(&mut lane.path);
                    match ex.leaf_record(idx, path, lane.a, lane.b - lane.a, &out, None) {
                        Ok(()) => {
                            lane.a = lane.b;
                            lane.n += 1;
                        }
                        Err(e) => fail(lane, e),
                    }
                }
                Err(e) => {
                    runs[l] = None;
                    fail(&mut lanes[l], e);
                }
            }
        }
        if attempting.is_empty() {
            continue;
        }
        let LeafMethod::Ros(m, _) = &sched.leaves[leaves[lanes[attempting[0]].g].1].method else {
            unreachable!("checked by lockstep_leaves")
        };
        earthsci_integrator_solvers::ros_lanes::attempt(
            m,
            &mut HostLanes {
                lanes: &mut runs,
                scope: &scope,
            },
            &attempting,
        );
        for &l in &attempting {
            lanes[l].attempts += 1;
            let run = runs[l].as_mut().expect("attempting");
            if let Err(e) = run.decide() {
                runs[l] = None;
                fail(&mut lanes[l], e);
            }
        }
    }
    let ends: Vec<_> = execs
        .into_iter()
        .map(|ex| (ex.tape_out, ex.occ, ex.rhs_calls, ex.integral))
        .collect();
    lanes
        .into_iter()
        .zip(ends)
        .zip(uus.into_iter().zip(pps))
        .zip(skipped)
        .filter(|(_, skipped)| !skipped)
        .map(
            |(((lane, (tape, occ, rhs_calls, integral)), (u, persist)), _)| {
                (
                    lane.g,
                    GroupDone {
                        n: lane.res.expect("every lane ended"),
                        u,
                        persist,
                        tape,
                        occ,
                        rhs_calls,
                        integral,
                    },
                    lane.attempts + 1,
                )
            },
        )
        .collect()
}
