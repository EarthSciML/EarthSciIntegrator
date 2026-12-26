//! One document evaluated for many groups of a grouped subcycle in shared
//! lane-program calls, ahead of the node runs that read the values.
//!
//! The direct driver of a grouped subcycle (`schedule_direct.rs`) runs a
//! node for every lane before the next node. Where a node evaluates its
//! document is known before the node runs, so the driver evaluates it first
//! for all lanes ([`PlannedFrozen::evaluate_wide`]): each lane's inputs are
//! gathered by a list found once per group, the calls are those the call
//! sizes give, and each lane's results are kept. The node then runs once per
//! lane, by the code that runs a group alone, and [`Document::eval_by`]
//! takes the kept results in place of its evaluation ([`WideScope`]).

use super::*;
use crate::handed::{Buffers, Source, Store};
use crate::lanes::{CellLanes, Request};
use std::cell::Cell;
use std::rc::Rc;

/// One lane of a wide evaluation: the group, its cell, and the state,
/// parameters, time and handed-on values its node evaluates at.
pub(crate) struct WidePoint<'a> {
    pub(crate) group: usize,
    pub(crate) cell: &'a [i32],
    pub(crate) p: &'a [f64],
    pub(crate) t: f64,
    pub(crate) store: &'a Store,
}

/// Where the inputs of a group's column come from, and the request that
/// holds the column between evaluations.
pub(super) struct GroupInputs {
    /// `(position in the column, element of the model state)`.
    model: Vec<(usize, usize)>,
    /// `(position in the column, span, observed, element, its place among
    /// the group's elements of the observed)`.
    handed: Vec<(usize, usize, usize, usize, usize)>,
    request: Option<Request>,
}

/// What the lanes with one parameter vector and one forcing share.
struct Base<'a> {
    p: &'a [f64],
    forcing: &'a Forcing,
    /// The document's own parameters.
    params: Vec<f64>,
    fs: Result<earthsci_ast::ForcingSet, String>,
}

impl<'a> Base<'a> {
    fn new(doc: &Document, forcing: &'a Forcing, p: &'a [f64]) -> Self {
        let value = |s: &ParamSource| match *s {
            ParamSource::P(k) => p[k],
            ParamSource::Fixed(x) => x,
        };
        Base {
            p,
            forcing,
            params: doc.p_index.iter().map(value).collect(),
            fs: doc.array_inputs.forcing_set(&doc.prog, forcing, p),
        }
    }
}

/// The inputs of the groups of one subcycle's sets, by group.
type InputsBySets = Vec<(Vec<String>, HashMap<usize, GroupInputs>)>;

#[derive(Default)]
pub(super) struct WideInputs {
    groups: Mutex<InputsBySets>,
    sources: std::sync::OnceLock<Sources>,
}

#[derive(Default)]
struct Sources {
    model: HashMap<usize, usize>,
    handed: HashMap<usize, (usize, usize, usize)>,
}

/// A document's results for the lanes of a node, in the order of the points.
pub(crate) struct WideResults {
    prog: *const Program,
    lanes: Arc<CellLanes>,
    width: usize,
    values: Vec<f64>,
    /// Per lane, why it has no result.
    failed: Vec<Option<String>>,
}

/// A node run's results, its lane, and the bits of the results it has taken.
type Taking = (Rc<Vec<WideResults>>, usize, u64);

thread_local! {
    /// The results the calling thread's node run reads, and its lane.
    /// A result serves one evaluation, the node's first of its document:
    /// the last field has the bits of those taken.
    static WIDE: RefCell<Option<Taking>> = const { RefCell::new(None) };
    /// A result a lane has alone and did not have in a shared call.
    static BROKEN: RefCell<Option<String>> = const { RefCell::new(None) };
    static TAKEN: Cell<usize> = const { Cell::new(0) };
    /// The failures taken by the node run, repeated by its own evaluation.
    static REPEATED: Cell<usize> = const { Cell::new(0) };
}

/// While alive, evaluations on this thread of the documents in the results
/// take lane `lane`'s.
pub(crate) struct WideScope(());

impl WideScope {
    pub(crate) fn enter(results: &Rc<Vec<WideResults>>, lane: usize) -> WideScope {
        WIDE.with(|w| *w.borrow_mut() = Some((Rc::clone(results), lane, 0)));
        WideScope(())
    }
}

impl Drop for WideScope {
    fn drop(&mut self) {
        WIDE.with(|w| *w.borrow_mut() = None);
    }
}

/// What a lane that failed in a shared call and not alone is reported with;
/// the driver takes it after every node run and returns it as the error.
pub(crate) fn take_broken() -> Option<String> {
    BROKEN.with(|b| b.borrow_mut().take())
}

/// The failed evaluations a node run has repeated since the last call.
pub(crate) fn take_repeated() -> usize {
    REPEATED.with(|t| t.replace(0))
}

/// Records that a failed evaluation failed again in the node run.
pub(super) fn repeated() {
    REPEATED.with(|t| t.set(t.get() + 1));
}

/// The results taken on this thread since the last call.
pub(crate) fn take_taken() -> usize {
    TAKEN.with(|t| t.replace(0))
}

/// How the evaluation of `doc` at `cells` is served, when it is.
pub(super) enum Served {
    Values(Rc<Vec<WideResults>>, usize, usize),
    Failed(String),
}

pub(super) fn served(doc: &Document) -> Option<Served> {
    WIDE.with(|w| {
        let mut w = w.borrow_mut();
        let (results, lane, taken) = w.as_mut()?;
        let prog = Arc::as_ptr(&doc.prog);
        let k = results.iter().position(|r| std::ptr::eq(r.prog, prog))?;
        if *taken >> k & 1 == 1 {
            return None;
        }
        *taken |= 1 << k;
        TAKEN.with(|t| t.set(t.get() + 1));
        Some(match &results[k].failed[*lane] {
            Some(e) => Served::Failed(e.clone()),
            None => Served::Values(Rc::clone(results), k, *lane),
        })
    })
}

impl WideResults {
    /// The document's evaluation failure for lane `lane`, when it has one.
    pub(crate) fn failure(&self, lane: usize) -> Option<&str> {
        self.failed[lane].as_deref()
    }

    /// Writes lane `lane`'s results, those of the cell `cell`, into `du`.
    pub(super) fn scatter(&self, lane: usize, cell: &[i32], du: &mut [f64]) {
        let at = lane * self.width;
        self.lanes
            .scatter_values(&self.values[at..at + self.width], cell, du);
    }

    /// Whether `du` holds lane `lane`'s results at `cell`, bit for bit.
    pub(super) fn matches(&self, lane: usize, cell: &[i32], du: &[f64]) -> bool {
        let mut own = du.to_vec();
        self.scatter(lane, cell, &mut own);
        own.iter().zip(du).all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

/// Records that `label`'s evaluation failed in a shared call with `wide` and
/// succeeded alone.
pub(super) fn broken(label: &str, cells: &[i32], wide: &str) {
    let what = format!("the document {label} at the group {cells:?}");
    BROKEN.with(|b| {
        b.borrow_mut()
            .get_or_insert_with(|| crate::lanes::shared_call_fault(&what, wide));
    });
}

#[cfg(test)]
thread_local! {
    pub(super) static SOURCE_VISITS: Cell<usize> = const { Cell::new(0) };
}

impl PlannedFrozen {
    pub(crate) fn of(f: &dyn crate::algebraic::FrozenEval) -> Option<&Self> {
        f.as_any()?.downcast_ref()
    }

    /// The document a group's node run evaluates first: a solve's residual
    /// document where it gives the residual, else the observeds' own.
    fn wide_doc(&self) -> &Document {
        match &self.observeds {
            Some(doc) if self.gslots.is_none() => doc,
            _ => &self.resid,
        }
    }

    /// The document's lane programs over the group sets, when a group's
    /// evaluation can be a lane of a shared call.
    fn wide_lanes(&self, sets: &[String], cell: &[i32]) -> Option<Arc<CellLanes>> {
        let doc = self.wide_doc();
        if doc.held.is_some() || doc.remap.is_some() || !doc.shifts.is_empty() {
            return None;
        }
        let spans = |s: &(Source, usize, usize, usize)| matches!(s.0, Source::Span(_));
        if !doc.handed.slots.iter().all(spans) {
            return None;
        }
        doc.cell_lanes(&*doc.cells_over(sets)?, cell)
    }

    fn group_inputs(&self, lanes: &CellLanes, point: &WidePoint<'_>) -> Option<GroupInputs> {
        let doc = self.wide_doc();
        // Expand the document's read blocks once across all sets and groups.
        let sources = self.wide.sources.get_or_init(|| {
            let mut sources = Sources::default();
            for (j, slot) in doc.prog.read_slots() {
                #[cfg(test)]
                SOURCE_VISITS.set(SOURCE_VISITS.get() + 1);
                let i = self.fromf[j];
                if i != usize::MAX {
                    sources.model.insert(slot, i);
                }
            }
            for &(source, m, off, len) in &doc.handed.slots {
                let Source::Span(key) = source else {
                    unreachable!("wide_lanes checks handed sources");
                };
                for e in 0..len {
                    sources.handed.insert(off + e, (key, m, e));
                }
            }
            sources
        });
        let (at, _) = lanes.positions(point.cell);
        let mut model = Vec::new();
        let mut handed = Vec::new();
        for (slot, k) in at {
            if let Some(&i) = sources.model.get(&slot) {
                model.push((k, i));
            }
            if let Some(&(key, m, e)) = sources.handed.get(&slot) {
                let v = point.store.values(key)?;
                let place = match &v.vals {
                    Buffers::Whole(_) => e,
                    Buffers::Cells(vals) => vals[m].iter().position(|&(i, _)| i == e)?,
                };
                handed.push((k, key, m, e, place));
            }
        }
        model.sort_unstable();
        handed.sort_unstable();
        Some(GroupInputs {
            model,
            handed,
            request: None,
        })
    }

    /// Evaluates the document for each of `points` at the model state `u`,
    /// `batch` lanes a time when the calls keep the batch's width (`None`:
    /// only as many as there are points). `None` where a group's evaluation
    /// cannot be a lane; then each lane's node evaluates it.
    pub(crate) fn evaluate_wide<T: Scalar>(
        &self,
        sets: &[String],
        u: &[T],
        points: &[WidePoint<'_>],
        batch: Option<usize>,
    ) -> Option<WideResults> {
        let doc = self.wide_doc();
        let lanes = self.wide_lanes(sets, points.first()?.cell)?;
        if !points.iter().all(|q| lanes.holds(q.cell)) {
            return None;
        }
        let width = lanes.n_scattered();
        let mut failed: Vec<Option<String>> = vec![None; points.len()];
        let mut requests: Vec<Option<Request>> = Vec::with_capacity(points.len());
        let mut kept = self.wide.groups.lock().expect("wide inputs");
        let at = match kept.iter().position(|(s, _)| s[..] == *sets) {
            Some(k) => k,
            None => {
                kept.push((sets.to_vec(), HashMap::new()));
                kept.len() - 1
            }
        };
        let by_group = &mut kept[at].1;
        for q in points {
            if let std::collections::hash_map::Entry::Vacant(e) = by_group.entry(q.group) {
                e.insert(self.group_inputs(&lanes, q)?);
            }
        }
        // The lanes read few parameter vectors and forcings, most often one:
        // each is prepared once.
        let mut bases: Vec<Base<'_>> = Vec::new();
        let mut base_of = vec![0; points.len()];
        for (l, q) in points.iter().enumerate() {
            let forcing = doc.timeline.at(q.t);
            let same = |b: &Base<'_>| std::ptr::eq(b.p, q.p) && std::ptr::eq(b.forcing, forcing);
            base_of[l] = match bases.iter().position(same) {
                Some(b) => b,
                None => {
                    bases.push(Base::new(doc, forcing, q.p));
                    bases.len() - 1
                }
            };
            let inputs = by_group.get_mut(&q.group).expect("found above");
            let filled = Self::fill(&bases[base_of[l]], &lanes, inputs, u, q);
            requests.push(match filled {
                Ok(r) => Some(r),
                Err(e) => {
                    failed[l] = Some(e);
                    None
                }
            });
        }
        let mut values = vec![0.0; width * points.len()];
        // The lanes that can share a call: equal forcing sets and parameters.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (l, r) in requests.iter().enumerate() {
            let Some(r) = r else { continue };
            let same = |g: &&mut Vec<usize>| {
                base_of[g[0]] == base_of[l]
                    || requests[g[0]].as_ref().expect("filled").shares_call(r)
            };
            match groups.iter_mut().find(same) {
                Some(g) => g.push(l),
                None => groups.push(vec![l]),
            }
        }
        for g in &groups {
            let mut calls: Vec<&Request> = (g.iter())
                .map(|&l| requests[l].as_ref().expect("filled"))
                .collect();
            // The batch's width with the lanes not at this node masked: each
            // repeats a lane that is, and its results are not read.
            if let Some(n) = batch {
                calls.resize(n.max(calls.len()), calls[0]);
            }
            crate::profile::document(&doc.label, crate::profile::At::Cells, g.len(), || {
                lanes.eval_strict(&calls, g.len(), &mut |k, column| {
                    let l = g[k];
                    match column {
                        Ok((du, stride, lane)) => {
                            let to = &mut values[l * width..(l + 1) * width];
                            lanes.scattered(du, stride, lane, to);
                        }
                        // The lane's node run repeats the evaluation and
                        // makes of a failure what it does without a driver.
                        Err(fault) => failed[l] = Some(fault.text),
                    }
                })
            });
        }
        for (q, r) in points.iter().zip(requests) {
            by_group.get_mut(&q.group).expect("found above").request = r;
        }
        Some(WideResults {
            prog: Arc::as_ptr(&doc.prog),
            lanes,
            width,
            values,
            failed,
        })
    }

    /// The request of `q`'s evaluation: what [`Document::eval_by`] evaluates
    /// there.
    fn fill<T: Scalar>(
        base: &Base<'_>,
        lanes: &Arc<CellLanes>,
        inputs: &mut GroupInputs,
        u: &[T],
        q: &WidePoint<'_>,
    ) -> Result<Request, String> {
        let fs = base.fs.as_ref().map_err(String::clone)?;
        let mut r = inputs
            .request
            .take()
            .unwrap_or_else(|| lanes.empty_request(fs, q.cell));
        r.set_at(&base.params, q.t, fs);
        for &(k, i) in &inputs.model {
            r.set(k, u[i].to_f64());
        }
        let mut span: Option<(usize, Arc<crate::handed::Values>)> = None;
        for &(k, key, m, e, place) in &inputs.handed {
            if span.as_ref().is_none_or(|(of, _)| *of != key) {
                let v = q.store.values(key).ok_or(
                    "its handed-on values were not evaluated at the entry of their span (spec/plan.md §6.14)",
                )?;
                span = Some((key, v));
            }
            let v = match &span.as_ref().expect("set above").1.vals {
                Buffers::Whole(vals) => vals[m][e],
                Buffers::Cells(vals) => match vals[m].get(place) {
                    Some(&(i, v)) if i == e => v,
                    _ => return Err("its handed-on values are of other elements".to_string()),
                },
            };
            r.set(k, v);
        }
        Ok(r)
    }
}

impl PlannedMap {
    /// The map's document, when its evaluation in a group's node run is the
    /// one [`PlannedFrozen::evaluate_wide`] makes.
    pub(crate) fn wide(&self) -> Option<&PlannedFrozen> {
        self.params.is_empty().then_some(&self.frozen)
    }
}
