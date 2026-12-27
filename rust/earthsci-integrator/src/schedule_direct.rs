//! The direct driver of a grouped subcycle under limits: every node of the
//! child runs for all lanes before the next node.
//!
//! A lane is a group. The lanes work in one model state, each on its group's
//! elements (spec/methods.md §18.5), so nothing is copied for a lane and no
//! node is run twice. Before a node runs, the documents it evaluates are
//! evaluated for all lanes in shared calls
//! ([`PlannedFrozen::evaluate_wide`](crate::planned::PlannedFrozen::evaluate_wide));
//! then each lane runs the node, by the code that runs a group alone, on its
//! own results. A relaxation is begun by every lane, its passes are made for
//! all lanes together ([`crate::algebraic::relax_lanes`]), and each lane's
//! node run goes on from there. A document that has no lane programs over the
//! group's sets, a leaf and any other solve are evaluated by each lane's node
//! run.
//!
//! A lane keeps its own time, substep, persistent state and records, and
//! they are merged in group order (D208), so the result is the one of the
//! groups run one after another, bit for bit. A lane that has ended is
//! masked. A call holds the lanes at the node (`compact`), or as many lanes
//! as the batch whichever have ended, the results of those not read: the
//! second is the meaning, the first leaves work out.

use super::*;
use crate::planned::wide::{
    take_broken, take_repeated, take_taken, WidePoint, WideResults, WideScope,
};
use crate::planned::{PlannedFrozen, PlannedMap};

/// The documents evaluated for the lanes at one point, as each lane's node
/// run then takes them.
type Evaluated = Rc<Vec<WideResults>>;

struct Lanes<'a, 'm, T: Scalar> {
    groups: &'a [GroupRun],
    sets: &'a Arc<[String]>,
    lanes: Vec<NodeLaneState>,
    execs: Vec<Exec<'m, 'm, T>>,
    compact: bool,
}

impl<T: Scalar> Lanes<'_, '_, T> {
    /// Evaluates `docs` for the lanes `at` at the state `u`, each lane at
    /// its substep's start or the time `at_least`, when that is later.
    fn evaluate<'d>(
        &self,
        docs: impl Iterator<Item = &'d PlannedFrozen>,
        at: &[usize],
        u: &[T],
        maps: bool,
    ) -> Evaluated {
        let points: Vec<WidePoint<'_>> = at
            .iter()
            .map(|&l| {
                let (lane, ex) = (&self.lanes[l], &self.execs[l]);
                let t = lane.a;
                WidePoint {
                    group: lane.g,
                    cell: &self.groups[lane.g].cells,
                    p: &ex.p,
                    t: if maps { t.max(ex.min_map_time) } else { t },
                    store: &lane.handed,
                }
            })
            .collect();
        let batch = (!self.compact).then_some(self.lanes.len());
        if points.is_empty() {
            return Rc::default();
        }
        let eval = |d: &PlannedFrozen| d.evaluate_wide(self.sets, u, &points, batch);
        Rc::new(docs.filter_map(eval).collect())
    }

    /// Runs `f` for the lane `at[k]` on its results `from`, in its group's
    /// scope and with its handed-on values. An evaluation that failed in a
    /// shared call and not alone is the lane's error.
    fn visit<R>(
        &mut self,
        k: usize,
        at: &[usize],
        from: &Evaluated,
        f: impl FnOnce(&mut NodeLaneState, &mut Exec<'_, '_, T>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let l = at[k];
        let mut handed = std::mem::take(&mut self.lanes[l].handed);
        let cells = self.groups[self.lanes[l].g].cells.clone();
        let r = {
            let _scope = crate::planned::CellScope::enter(self.sets.clone(), cells);
            let _handed = crate::handed::StoreScope::enter(&mut handed);
            let _wide = WideScope::enter(from, k);
            f(&mut self.lanes[l], &mut self.execs[l])
        };
        self.lanes[l].handed = handed;
        self.lanes[l].runs += 1;
        SERVED.fetch_add(take_taken(), Ordering::Relaxed);
        let repeated = take_repeated() > 0;
        match take_broken() {
            Some(e) => Err(Error::Run(e)),
            None => match from.iter().find_map(|d| d.failure(k)) {
                Some(e) if r.is_ok() && !repeated => Err(Error::Run(format!(
                    "a document's evaluation failed in a call shared by groups ({e}) and the group's node run did not evaluate it"
                ))),
                _ => r,
            },
        }
    }
}

/// The evaluations node runs took from shared calls, over the process's
/// life (tests read it).
static SERVED: AtomicUsize = AtomicUsize::new(0);

pub fn direct_served() -> usize {
    SERVED.load(Ordering::Relaxed)
}

/// Runs the groups `batch` as [`node_batch`] does, by the direct driver.
#[allow(clippy::too_many_arguments)]
pub(in crate::schedule) fn direct_batch<'m, T: Scalar>(
    seed: &'m ExecSeed<'m, T>,
    groups: &[GroupRun],
    batch: &[usize],
    sets: &Arc<[String]>,
    spec: &LimitSpec,
    after: usize,
    compact: bool,
    u0: &[T],
    model: &RefCell<&mut [T]>,
    persist0: &[LeafPersist],
    t0: f64,
    t1: f64,
    first_failed: &'m AtomicUsize,
) -> Vec<(usize, GroupDone<T>, u64)> {
    let sched = seed.sched;
    // Work is ordered by cost, so a later batch can still hold an earlier
    // group. Skip only the groups after the first failure.
    let batch: Vec<usize> = (batch.iter().copied())
        .filter(|&g| first_failed.load(Ordering::Relaxed) >= g)
        .collect();
    let nl = batch.len();
    let mut pps: Vec<_> = (batch.iter())
        .map(|&g| node_persist(persist0, &groups[g].leaves))
        .collect();
    let execs = (pps.iter_mut().zip(&batch))
        .map(|((start, pp), &g)| {
            let mut ex = seed.exec(pp, Some((first_failed, g)));
            ex.persist_start = *start;
            ex
        })
        .collect();
    let lanes = (batch.iter())
        .map(|&g| NodeLaneState {
            g,
            a: t0,
            b: t0,
            progress: crate::profile::GroupProgress::new(g),
            pos: Pos::Limits,
            history: Vec::new(),
            r0: 0,
            res: None,
            runs: 0,
            handed: Default::default(),
        })
        .collect();
    let mut run = Lanes {
        groups,
        sets,
        lanes,
        execs,
        compact,
    };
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
    let mut m = model.borrow_mut();
    let m: &mut [T] = &mut m;
    let start = |run: &mut Lanes<'_, '_, T>, l: usize| {
        start_substep(&mut run.lanes[l], &run.execs[l], after, t1, first_failed);
    };
    (0..nl).for_each(|l| start(&mut run, l));
    let children = batch.first().map_or(&[][..], |&g| child_of(g).0);
    let len = children.len();
    let positions: Vec<Pos> = (0..after)
        .map(Pos::Lead)
        .chain(std::iter::once(Pos::Limits))
        .chain((after..len).map(Pos::Rest))
        .collect();
    // The spans that open at a child's entry and are evaluated at the
    // group's cells.
    let spans = |i: usize| {
        let ids = children.get(i).and_then(|c| sched.handed.enter.get(c.id()));
        ids.into_iter().flatten().copied()
    };
    let span_docs = |i: usize| {
        spans(i)
            .map(|k| &sched.handed.runs[k])
            .filter(|r| r.readers.at_cells(sets))
            .map(|r| &*r.eval)
    };
    let fail = |lane: &mut NodeLaneState, e: Error| {
        first_failed.fetch_min(lane.g, Ordering::Relaxed);
        lane.res = Some(Err(e));
    };
    while run.lanes.iter().any(|l| l.res.is_none()) {
        for &pos in &positions {
            let running = |run: &Lanes<'_, '_, T>| -> Vec<usize> {
                let at = |l: &usize| run.lanes[*l].res.is_none() && run.lanes[*l].pos == pos;
                (0..nl).filter(at).collect()
            };
            let mut at = running(&run);
            if at.is_empty() {
                continue;
            }
            crate::profile::round(at.len());
            let i = match pos {
                Pos::Limits => {
                    let docs = run.evaluate(span_docs(after), &at, m, false);
                    for k in 0..at.len() {
                        let done = run.visit(k, &at, &docs, |lane, ex| {
                            ex.handed_before_limits(&groups[lane.g].child, after, m, lane.a)
                        });
                        if let Err(e) = done {
                            fail(&mut run.lanes[at[k]], e);
                        }
                    }
                    at = running(&run);
                    let limits = spec.entries.iter().filter_map(|e| match e {
                        LimitEntry::Observed(_, f) => PlannedFrozen::of(f.as_ref()),
                        LimitEntry::Max(_) => None,
                    });
                    let docs = run.evaluate(limits, &at, m, false);
                    for k in 0..at.len() {
                        let done = run.visit(k, &at, &docs, |lane, ex| {
                            let (h, _, isstop) =
                                spec.step_at(m, &ex.p, lane.a, t1, "remaining", lane.g)?;
                            lane.b = if isstop { t1 } else { lane.a + h };
                            let r1 = ex.tape_out.len();
                            ex.stamp_solves(lane.r0..r1, lane.b - lane.a);
                            lane.pos = Pos::Rest(after);
                            Ok(())
                        });
                        if let Err(e) = done {
                            fail(&mut run.lanes[at[k]], e);
                        } else if after >= len {
                            next_substep(&mut run, at[k], &start);
                        }
                    }
                    continue;
                }
                Pos::Lead(i) | Pos::Rest(i) => i,
            };
            // The child's entry: its spans, unless the limits opened them.
            let entering = |run: &Lanes<'_, '_, T>| -> Vec<usize> {
                let new = |l: &usize| spans(i).any(|k| !run.lanes[*l].handed.has_pre(k));
                at.iter().copied().filter(new).collect()
            };
            let at_entry = entering(&run);
            let docs = run.evaluate(span_docs(i), &at_entry, m, false);
            let mut entries: Vec<Option<ChildEntry>> = Vec::with_capacity(at.len());
            for (k, &l) in at.iter().enumerate() {
                let (from, k0, of) = match at_entry.iter().position(|&x| x == l) {
                    Some(j) => (Rc::clone(&docs), j, &at_entry),
                    None => (Rc::default(), k, &at),
                };
                let entered = run.visit(k0, of, &from, |lane, ex| {
                    let (children, increments) = child_of(lane.g);
                    ex.enter_child(children, increments, i, &lane.history, m, lane.a)
                });
                entries.push(match entered {
                    Ok(e) => Some(e),
                    Err(e) => {
                        fail(&mut run.lanes[l], e);
                        None
                    }
                });
            }
            let mut left = entries.into_iter();
            at.retain(|&l| run.lanes[l].res.is_none());
            let mut entries: Vec<ChildEntry> = left.by_ref().flatten().collect();
            // The child's document, where a lane's run evaluates it at the
            // run's parameters.
            let map = match &children[i] {
                SNode::Map { idx, .. } if entries.iter().all(|e| e.params.is_none()) => {
                    let spec = &sched.maps[*idx];
                    let own = spec.binds.is_empty() && spec.only.is_some();
                    own.then(|| PlannedMap::of(spec.op.as_ref())).flatten()
                }
                _ => None,
            };
            // A relaxation: every lane's solve up to its passes, the passes of
            // all together, and then the node of each from there on.
            if let SNode::Solve { idx, .. } = &children[i] {
                let spec = &sched.solves[*idx];
                if spec.method.relax.is_some() {
                    let frozen = (spec.info.frozen.as_ref())
                        .filter(|_| {
                            !spec.warm_initial && entries.iter().all(|e| e.params.is_none())
                        })
                        .and_then(|f| PlannedFrozen::of(f.0.as_ref()));
                    let docs = run.evaluate(frozen.into_iter(), &at, m, false);
                    for (k, &l) in at.iter().enumerate() {
                        let params = entries[k].params.as_deref();
                        let begun = run.visit(k, &at, &docs, |lane, ex| {
                            // A group's solve is its own node of the schedule.
                            let SNode::Solve { idx, .. } = &child_of(lane.g).0[i] else {
                                unreachable!("the groups' children are alike");
                            };
                            let p = params.unwrap_or(&ex.p);
                            Ok(ex.start_solve(*idx, m, lane.a, p))
                        });
                        match begun {
                            Ok(begun) => run.execs[l].started = Some(begun),
                            Err(e) => fail(&mut run.lanes[l], e),
                        }
                    }
                    // A lane whose shared call was at fault ends here.
                    let ok: Vec<bool> = at.iter().map(|&l| run.lanes[l].res.is_none()).collect();
                    let mut keep = ok.iter().copied();
                    entries.retain(|_| keep.next().expect("one per lane"));
                    at.retain(|&l| run.lanes[l].res.is_none());
                    let mut jobs: Vec<_> = (run.execs.iter_mut())
                        .filter_map(|ex| ex.started.as_mut()?.job())
                        .collect();
                    // Include groups that ended or finished without pausing.
                    let width = (!compact).then(|| {
                        batch
                            .iter()
                            .filter_map(|&g| {
                                let SNode::Solve { idx, .. } = &child_of(g).0[i] else {
                                    unreachable!("the groups' children are alike");
                                };
                                Some(sched.solves[*idx].info.relax_cells.as_ref()?.0.n_cells())
                            })
                            .sum()
                    });
                    crate::algebraic::relax_lanes(&mut jobs, width);
                }
            }
            let docs = run.evaluate(map.and_then(PlannedMap::wide).into_iter(), &at, m, true);
            for (k, &l) in at.iter().enumerate() {
                let entry = std::mem::take(&mut entries[k]);
                let done = run.visit(k, &at, &docs, |lane, ex| {
                    let (children, increments) = child_of(lane.g);
                    let b = match pos {
                        Pos::Lead(_) => lane.a,
                        _ => lane.b,
                    };
                    let params = entry.params.as_deref();
                    let broken = ex.started.as_mut().and_then(|s| s.job()?.broken());
                    if let Some(e) = broken {
                        return Err(Error::Run(e.to_string()));
                    }
                    let r = ex.exec_node(&children[i], m, lane.a, b, false, params);
                    ex.leave_child(children, increments, i, &mut lane.history, m, entry, r)
                });
                let lane = &mut run.lanes[l];
                match done {
                    Err(e) => fail(lane, e),
                    Ok(()) if matches!(pos, Pos::Lead(_)) => {
                        lane.pos = if i + 1 < after {
                            Pos::Lead(i + 1)
                        } else {
                            Pos::Limits
                        };
                    }
                    Ok(()) if i + 1 < len => lane.pos = Pos::Rest(i + 1),
                    Ok(()) => next_substep(&mut run, l, &start),
                }
            }
        }
    }
    let mut done = Vec::with_capacity(nl);
    for (lane, ex) in run.lanes.into_iter().zip(run.execs) {
        let writes = groups[lane.g].writes.as_deref();
        let values = (writes.expect("checked by the caller").iter())
            .map(|&j| std::mem::replace(&mut m[j], u0[j]))
            .collect();
        let persist = (ex.persist.iter_mut())
            .map(|p| std::mem::replace(p, LeafPersist::new(None)))
            .collect();
        let res = lane.res.expect("every lane ended");
        done.push((
            lane.g,
            ex.group_done(res, values, persist),
            lane.runs.max(1),
        ));
    }
    debug_assert!(
        (m.iter().zip(u0)).all(|(a, b)| a.to_bits_u64() == b.to_bits_u64()),
        "a group wrote outside its written DOFs"
    );
    done
}

/// Lane `l` has made its substep and starts the next one, or ends.
fn next_substep<'g, 'm, T: Scalar>(
    run: &mut Lanes<'g, 'm, T>,
    l: usize,
    start: &impl Fn(&mut Lanes<'g, 'm, T>, usize),
) {
    let lane = &mut run.lanes[l];
    lane.a = lane.b;
    lane.progress.substeps += 1;
    start(run, l);
}
