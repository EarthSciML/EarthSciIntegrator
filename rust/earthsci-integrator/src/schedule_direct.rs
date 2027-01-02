//! The direct driver of a grouped subcycle under limits: every node of the
//! child runs for all lanes before the next node.
//!
//! A lane is a group, of one column or, in a lifted run, of several. The lanes
//! of a column work in one model state, each on its group's elements
//! (spec/methods.md §18.5), so nothing is copied for a lane and no node is
//! run twice. Before a node runs, the documents it evaluates are
//! evaluated for all lanes in shared calls
//! ([`WideDoc::evaluate`](crate::planned::wide::WideDoc::evaluate));
//! then each lane runs the node, by the code that runs a group alone, on its
//! own results. A relaxation is begun by every lane, its passes are made for
//! all lanes together ([`crate::algebraic::relax_lanes`]), and each lane's
//! node run goes on from there. A forward Euler leaf's documents are evaluated
//! ahead as well, each lane at its own step length ([`leaf_docs`]). A document
//! that has no lane programs over the group's sets, any other leaf and any
//! other solve are evaluated by each lane's node run.
//!
//! A lane keeps its own time, substep, persistent state and records, and
//! they are merged in group order, column by column (D208), so the result is
//! the one of the groups run one after another, bit for bit. A lane that has ended is
//! masked. A call holds the lanes at the node (`compact`), or as many lanes
//! as the batch whichever have ended, the results of those not read: the
//! second is the meaning, the first leaves work out.

use super::*;
use crate::forcing::StepSpan;
use crate::leaf::{BindKind, DtMode, LeafSpec};
use crate::planned::wide::{
    take_broken, take_repeated, take_taken, WideDoc, WidePoint, WideResults, WideScope, WideState,
};
use crate::planned::{
    enter_invariants, invariant_docs, InvariantScope, PlannedFrozen, PlannedMap, PlannedOperator,
};

/// The documents evaluated for the lanes at one point, as each lane's node
/// run then takes them.
type Evaluated = Rc<Vec<WideResults>>;

/// A column of a batch: what its groups start from, and its model state,
/// which is the subcycle's start state `u0` before and after the batch.
pub(in crate::schedule) struct BatchColumn<'a, T: Scalar> {
    pub(in crate::schedule) seed: &'a ExecSeed<'a, T>,
    pub(in crate::schedule) u0: &'a [T],
    pub(in crate::schedule) model: &'a mut [T],
    pub(in crate::schedule) persist: &'a [LeafPersist],
    pub(in crate::schedule) first_failed: &'a AtomicUsize,
}

/// A group's run, with its column and group and the lane's node runs.
pub(in crate::schedule) type LaneDone<T> = (usize, usize, GroupDone<T>, u64);

struct Lanes<'a, 'm, T: Scalar> {
    groups: &'a [GroupRun],
    sets: &'a Arc<[String]>,
    lanes: Vec<NodeLaneState>,
    /// The column of each lane.
    of: Vec<usize>,
    execs: Vec<Exec<'m, 'm, T>>,
    compact: bool,
}

impl<T: Scalar> Lanes<'_, '_, T> {
    /// Evaluates `docs` for the lanes `at` at their columns' states `u`, each
    /// lane at its substep's start or the time `at_least`, when that is later.
    fn evaluate<'d>(
        &self,
        docs: impl Iterator<Item = &'d PlannedFrozen>,
        at: &[usize],
        u: &[&mut [T]],
        maps: bool,
        invariants: &[Option<InvariantScope>],
    ) -> Evaluated {
        let points: Vec<WidePoint<'_, T>> = at
            .iter()
            .enumerate()
            .map(|(k, &l)| {
                let t = self.lanes[l].a;
                WidePoint {
                    t: if maps {
                        t.max(self.execs[l].min_map_time)
                    } else {
                        t
                    },
                    invariants: invariants.get(k).and_then(Option::as_ref),
                    ..self.point(l, u)
                }
            })
            .collect();
        if points.is_empty() {
            return Rc::default();
        }
        let eval = |d: &PlannedFrozen| d.wide().evaluate(self.sets, &points, self.width(), None);
        Rc::new(docs.filter_map(eval).collect())
    }

    /// The point of lane `l` at its substep's start.
    fn point<'p>(&'p self, l: usize, u: &'p [&mut [T]]) -> WidePoint<'p, T> {
        let lane = &self.lanes[l];
        WidePoint {
            column: self.of[l],
            group: lane.g,
            u: WideState::Whole(&*u[self.of[l]]),
            cell: &self.groups[lane.g].cells,
            p: &self.execs[l].p,
            t: lane.a,
            store: &lane.handed,
            invariants: None,
            own: &[],
            step: None,
        }
    }

    fn width(&self) -> Option<usize> {
        (!self.compact).then_some(self.lanes.len())
    }

    /// Evaluates the documents `docs` of a leaf for the lanes `at`, each at the
    /// start of its step, which is its substep, with the parameters the leaf
    /// binds: `binds` of the step's length.
    fn evaluate_leaf(
        &self,
        docs: &[(Option<WideDoc<'_>>, WideDoc<'_>)],
        binds: &[(usize, BindKind)],
        at: &[usize],
        u: &[&mut [T]],
    ) -> Evaluated {
        let own: Vec<Vec<(usize, f64)>> = (at.iter())
            .map(|&l| {
                let (lane, macro_dt) = (&self.lanes[l], self.execs[l].macro_dt);
                let value = |k| match k {
                    BindKind::Leaf | BindKind::Node => lane.b - lane.a,
                    BindKind::Macro => macro_dt,
                };
                binds.iter().map(|&(i, k)| (i, value(k))).collect()
            })
            .collect();
        let points: Vec<WidePoint<'_, T>> = (at.iter().zip(&own))
            .map(|(&l, own)| {
                let lane = &self.lanes[l];
                let step = StepSpan {
                    start: lane.a,
                    h: lane.b - lane.a,
                };
                WidePoint {
                    own,
                    step: Some(step),
                    ..self.point(l, u)
                }
            })
            .collect();
        let mut out = Vec::new();
        for (held, rhs) in docs {
            let held = match held {
                None => None,
                Some(doc) => match doc.evaluate(self.sets, &points, self.width(), None) {
                    None => continue,
                    held => held,
                },
            };
            let rhs = rhs.evaluate(self.sets, &points, self.width(), held.as_ref());
            out.extend(held.into_iter().chain(rhs));
        }
        Rc::new(out)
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
            let _scope = crate::planned::GroupScope::enter(self.sets.clone(), cells);
            let _handed = crate::handed::StoreScope::enter(&mut handed);
            let _wide = WideScope::enter(from, k);
            f(&mut self.lanes[l], &mut self.execs[l])
        };
        self.lanes[l].handed = handed;
        self.lanes[l].runs += 1;
        shared_fault(from, k, r.is_ok()).map_or(r, Err)
    }
}

/// The error of a node run, of lane `k` of the results `from`, whose shared
/// call was at fault: an evaluation that failed there and not alone, or one
/// that failed there and that the run, which is `ok`, did not evaluate.
pub(in crate::schedule) fn shared_fault(from: &[WideResults], k: usize, ok: bool) -> Option<Error> {
    SERVED.set(SERVED.get() + take_taken());
    let repeated = take_repeated() > 0;
    if let Some(e) = take_broken() {
        return Some(Error::Run(e));
    }
    let e = from.iter().find_map(|d| d.failure(k))?;
    (ok && !repeated).then(|| {
        Error::Run(format!(
            "a document's evaluation failed in a call shared by groups ({e}) and the group's node run did not evaluate it"
        ))
    })
}

thread_local! {
    /// The evaluations node runs took from shared calls (tests read it).
    static SERVED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The evaluations that node runs on the calling thread have taken from
/// shared calls of the direct driver.
pub fn direct_served() -> usize {
    SERVED.get()
}

/// Runs the groups `batch` (each a column's place in `columns` and a group)
/// as [`node_batch`] does, by the direct driver.
#[allow(clippy::too_many_arguments)]
pub(in crate::schedule) fn direct_batch<T: Scalar>(
    columns: &mut [BatchColumn<'_, T>],
    groups: &[GroupRun],
    batch: &[(usize, usize)],
    sets: &Arc<[String]>,
    spec: &LimitSpec,
    after: usize,
    compact: bool,
    t0: f64,
    t1: f64,
) -> Vec<LaneDone<T>> {
    let Some(sched) = columns.first().map(|c| c.seed.sched) else {
        return Vec::new();
    };
    let (mut m, columns): (Vec<&mut [T]>, Vec<_>) = (columns.iter_mut())
        .map(|c| (&mut *c.model, (c.seed, c.u0, c.persist, c.first_failed)))
        .unzip();
    // Work is ordered by cost, so a later batch can still hold an earlier
    // group. Skip only the groups after the first failure.
    let batch: Vec<(usize, usize)> = (batch.iter().copied())
        .filter(|&(c, g)| columns[c].3.load(Ordering::Relaxed) >= g)
        .collect();
    let nl = batch.len();
    let mut pps: Vec<_> = (batch.iter())
        .map(|&(c, g)| node_persist(columns[c].2, &groups[g].leaves))
        .collect();
    let execs = (pps.iter_mut().zip(&batch))
        .map(|((start, pp), &(c, g))| {
            let mut ex = columns[c].0.exec(pp, Some((columns[c].3, g)));
            ex.persist_start = *start;
            ex
        })
        .collect();
    let lanes = (batch.iter())
        .map(|&(_, g)| NodeLaneState {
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
        of: batch.iter().map(|&(c, _)| c).collect(),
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
    let start = |run: &mut Lanes<'_, '_, T>, l: usize| {
        let failed = columns[run.of[l]].3;
        start_substep(&mut run.lanes[l], &run.execs[l], after, t1, failed);
    };
    (0..nl).for_each(|l| start(&mut run, l));
    let children = batch.first().map_or(&[][..], |&(_, g)| child_of(g).0);
    let len = children.len();
    let positions: Vec<Pos> = (0..after)
        .map(Pos::Lead)
        .chain(std::iter::once(Pos::Limits))
        .chain((after..len).map(Pos::Rest))
        .collect();
    // The width of a relaxation's masked calls, per child: the cells of all
    // the batch's groups, those that ended or never pause included.
    let mut widths = (!compact).then(|| vec![None; len]);
    let mut relax_width = |i: usize| -> Option<usize> {
        let cells = |&(_, g): &(usize, usize)| {
            let SNode::Solve { idx, .. } = &child_of(g).0[i] else {
                return None;
            };
            Some(sched.solves[*idx].info.relax_cells.as_ref()?.0.n_cells())
        };
        cached_width(&mut widths, i, || batch.iter().filter_map(cells).sum())
    };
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
    let fail = |run: &mut Lanes<'_, '_, T>, l: usize, e: Error| {
        let lane = &mut run.lanes[l];
        columns[run.of[l]].3.fetch_min(lane.g, Ordering::Relaxed);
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
                    let docs = run.evaluate(span_docs(after), &at, &m, false, &[]);
                    for k in 0..at.len() {
                        let m = &*m[run.of[at[k]]];
                        let done = run.visit(k, &at, &docs, |lane, ex| {
                            ex.handed_before_limits(&groups[lane.g].child, after, m, lane.a)
                        });
                        if let Err(e) = done {
                            fail(&mut run, at[k], e);
                        }
                    }
                    at = running(&run);
                    let limits = spec.entries.iter().filter_map(|e| match e {
                        LimitEntry::Observed(_, f) => PlannedFrozen::of(f.as_ref()),
                        LimitEntry::Max(_) => None,
                    });
                    let docs = run.evaluate(limits, &at, &m, false, &[]);
                    for k in 0..at.len() {
                        let m = &*m[run.of[at[k]]];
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
                            fail(&mut run, at[k], e);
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
            let docs = run.evaluate(span_docs(i), &at_entry, &m, false, &[]);
            let mut entries: Vec<Option<ChildEntry>> = Vec::with_capacity(at.len());
            for (k, &l) in at.iter().enumerate() {
                let (from, k0, of) = match at_entry.iter().position(|&x| x == l) {
                    Some(j) => (Rc::clone(&docs), j, &at_entry),
                    None => (Rc::default(), k, &at),
                };
                let m = &*m[run.of[l]];
                let entered = run.visit(k0, of, &from, |lane, ex| {
                    let (children, increments) = child_of(lane.g);
                    ex.enter_child(children, increments, i, &lane.history, m, lane.a)
                });
                entries.push(match entered {
                    Ok(e) => Some(e),
                    Err(e) => {
                        fail(&mut run, l, e);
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
                    // What the solves hold for their whole invocation, first.
                    let docs = if frozen.is_some() && T::NAME == "f64" {
                        run.evaluate(invariant_docs(&spec.ops), &at, &m, false, &[])
                    } else {
                        Rc::default()
                    };
                    let mut invariants: Vec<Option<InvariantScope>> = Vec::new();
                    if !docs.is_empty() {
                        for (k, &l) in at.iter().enumerate() {
                            let u = &*m[run.of[l]];
                            let own = run.visit(k, &at, &docs, |lane, ex| {
                                // One that fails is the solve's own error.
                                Ok(invariants_at(&spec.ops, u, &ex.p, lane.a))
                            });
                            match own {
                                Ok(own) => invariants.push(own),
                                Err(e) => fail(&mut run, l, e),
                            }
                        }
                        keep_running(&run, &mut at, &mut entries);
                    }
                    let docs = run.evaluate(frozen.into_iter(), &at, &m, false, &invariants);
                    for (k, &l) in at.iter().enumerate() {
                        InvariantScope::offer(invariants.get(k).cloned().flatten());
                        let params = entries[k].params.as_deref();
                        let m = &mut *m[run.of[l]];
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
                            Err(e) => fail(&mut run, l, e),
                        }
                    }
                    InvariantScope::offer(None);
                    // A lane whose shared call was at fault ends here.
                    keep_running(&run, &mut at, &mut entries);
                    let mut jobs: Vec<_> = (run.execs.iter_mut())
                        .filter_map(|ex| ex.started.as_mut()?.job())
                        .collect();
                    crate::algebraic::relax_lanes(&mut jobs, relax_width(i));
                }
            }
            let docs = match &children[i] {
                SNode::Leaf { idx, .. } if entries.iter().all(|e| e.params.is_none()) => {
                    let leaf = &sched.leaves[*idx];
                    let docs = leaf_docs(leaf, sets).filter(|_| {
                        (at.iter()).all(|&l| {
                            let SNode::Leaf { idx, .. } = &child_of(run.lanes[l].g).0[i] else {
                                unreachable!("the groups' children are alike");
                            };
                            let ops = &sched.leaves[*idx].ops;
                            ops.len() == leaf.ops.len()
                                && (ops.iter().zip(&leaf.ops)).all(|(a, b)| Arc::ptr_eq(a, b))
                        })
                    });
                    match docs.filter(|_| !matches!(pos, Pos::Lead(_))) {
                        Some(docs) => run.evaluate_leaf(&docs, &leaf.binds, &at, &m),
                        None => Rc::default(),
                    }
                }
                _ => run.evaluate(
                    map.and_then(PlannedMap::wide).into_iter(),
                    &at,
                    &m,
                    true,
                    &[],
                ),
            };
            for (k, &l) in at.iter().enumerate() {
                let entry = std::mem::take(&mut entries[k]);
                let m = &mut *m[run.of[l]];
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
                match done {
                    Err(e) => fail(&mut run, l, e),
                    Ok(()) if matches!(pos, Pos::Lead(_)) => {
                        run.lanes[l].pos = if i + 1 < after {
                            Pos::Lead(i + 1)
                        } else {
                            Pos::Limits
                        };
                    }
                    Ok(()) if i + 1 < len => run.lanes[l].pos = Pos::Rest(i + 1),
                    Ok(()) => next_substep(&mut run, l, &start),
                }
            }
        }
    }
    let mut done = Vec::with_capacity(nl);
    let lanes = run.lanes.into_iter().zip(run.of);
    for ((lane, c), ex) in lanes.zip(run.execs) {
        let writes = groups[lane.g].writes.as_deref();
        let values = (writes.expect("checked by the caller").iter())
            .map(|&j| std::mem::replace(&mut m[c][j], columns[c].1[j]))
            .collect();
        let persist = (ex.persist.iter_mut())
            .map(|p| std::mem::replace(p, LeafPersist::new(None)))
            .collect();
        let res = lane.res.expect("every lane ended");
        done.push((
            c,
            lane.g,
            ex.group_done(res, values, persist),
            lane.runs.max(1),
        ));
    }
    debug_assert!(
        (m.iter().zip(&columns))
            .all(|(m, c)| (m.iter().zip(c.1)).all(|(a, b)| a.to_bits_u64() == b.to_bits_u64())),
        "a group wrote outside its written DOFs"
    );
    done
}

/// The documents of a leaf that a lane's node run evaluates once, at the
/// start of the leaf's one step: those of forward Euler over the substep, per
/// operator the held inputs' and the right-hand side's. `None` for any other
/// leaf.
fn leaf_docs<'a, T: Scalar>(
    leaf: &'a LeafSpec<T>,
    sets: &[String],
) -> Option<Vec<(Option<WideDoc<'a>>, WideDoc<'a>)>> {
    let one_step = leaf.alg == "ForwardEuler"
        && matches!(leaf.dt_mode, DtMode::Step | DtMode::Accumulated)
        && leaf.frozen.is_empty()
        && leaf.scope.is_none()
        && leaf.dae.is_none();
    if !one_step || T::NAME != "f64" {
        return None;
    }
    (leaf.ops.iter().zip(&leaf.calls))
        .map(|(op, calls)| {
            let op = op.as_any()?.downcast_ref::<PlannedOperator>()?;
            op.wide_rhs(sets, calls)
        })
        .collect()
}

/// The invariant observeds of a solve of the operators `ops` at the state
/// `u`, evaluated in the calling lane's scope; `None` when that fails.
pub(in crate::schedule) fn invariants_at<T: Scalar>(
    ops: &[Arc<dyn crate::operator::Operator<T>>],
    u: &[T],
    p: &[f64],
    t: f64,
) -> Option<InvariantScope> {
    let entered = enter_invariants(ops, &|j| u[j].to_f64(), p, t).ok()?;
    entered.and_then(|_| InvariantScope::current())
}

/// Takes the lanes that have ended out of `at` and `entries`.
fn keep_running<T: Scalar>(
    run: &Lanes<'_, '_, T>,
    at: &mut Vec<usize>,
    entries: &mut Vec<ChildEntry>,
) {
    let mut ended = at.iter().map(|&l| run.lanes[l].res.is_some());
    entries.retain(|_| !ended.next().expect("an entry per lane"));
    at.retain(|&l| run.lanes[l].res.is_none());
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

fn cached_width(
    widths: &mut Option<Vec<Option<usize>>>,
    i: usize,
    count: impl FnOnce() -> usize,
) -> Option<usize> {
    Some(*widths.as_mut()?[i].get_or_insert_with(count))
}

#[test]
fn masked_width_is_counted_once_per_child() {
    let mut widths = Some(vec![None; 2]);
    assert_eq!(cached_width(&mut widths, 0, || 3), Some(3));
    assert_eq!(cached_width(&mut widths, 1, || 5), Some(5));
    assert_eq!(cached_width(&mut widths, 0, || unreachable!()), Some(3));
    assert_eq!(cached_width(&mut None, 0, || unreachable!()), None);
}
