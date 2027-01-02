//! One document evaluated for many groups of a grouped subcycle in shared
//! lane-program calls, ahead of the node runs that read the values.
//!
//! The direct driver of a grouped subcycle (`schedule_direct.rs`) runs a
//! node for every lane before the next node. Where a node evaluates its
//! document is known before the node runs, so the driver evaluates it first
//! for all lanes ([`WideDoc::evaluate`]): each lane's inputs are
//! gathered by a list found once per group, the calls are those the call
//! sizes give, and each lane's results are kept. The node then runs once per
//! lane, by the code that runs a group alone, and [`Document::eval_by`]
//! takes the kept results in place of its evaluation ([`WideScope`]).

use super::*;
use crate::algebraic::{refill, Lent, Spare};
use crate::handed::{Buffers, GroupElements, Source, Store, Values};
use crate::lanes::{emptied, CellLanes, Inputs, Request};
use std::cell::Cell;
use std::rc::Rc;

/// The model state a lane evaluates at.
pub(crate) enum WideState<'a, T> {
    Whole(&'a [T]),
    /// `model` with the values `own` at `dofs`: a leaf's state over the
    /// background that its lanes share.
    Over {
        model: &'a [T],
        dofs: &'a crate::leaf::LeafDofs,
        own: &'a [T],
    },
}

impl<T> WideState<'_, T> {
    fn model(&self) -> &[T] {
        match *self {
            WideState::Whole(u) => u,
            WideState::Over { model, .. } => model,
        }
    }

    /// The values the lane has of its own.
    fn own(&self) -> &[T] {
        match *self {
            WideState::Whole(_) => &[],
            WideState::Over { own, .. } => own,
        }
    }

    /// Whose elements these are ([`crate::leaf::LeafDofs::id`]; 0: none).
    fn owner(&self) -> u64 {
        match *self {
            WideState::Whole(_) => 0,
            WideState::Over { dofs, .. } => dofs.id(),
        }
    }
}

/// One lane of a wide evaluation: the column of a lifted run it is of (0 in
/// any other run), the group, its cell, and the state, parameters, time and
/// handed-on values its node evaluates at.
pub(crate) struct WidePoint<'a, T> {
    pub(crate) column: usize,
    pub(crate) group: usize,
    pub(crate) u: WideState<'a, T>,
    pub(crate) cell: &'a [i32],
    pub(crate) p: &'a [f64],
    pub(crate) t: f64,
    pub(crate) store: &'a Store,
    /// The invariant observeds of the solve the document is evaluated in.
    pub(crate) invariants: Option<&'a InvariantScope>,
    /// The parameters `(index, value)` the lane binds for itself, as a leaf
    /// its step length; `p` is the vector without them.
    pub(crate) own: &'a [(usize, f64)],
    /// The leaf's step the evaluation is made in.
    pub(crate) step: Option<crate::forcing::StepSpan>,
}

impl<T> WidePoint<'_, T> {
    /// The values the point's evaluation takes from `source`.
    fn values(&self, source: Source) -> Option<Arc<Values>> {
        #[cfg(test)]
        VALUE_LOOKUPS.set(VALUE_LOOKUPS.get() + 1);
        match source {
            Source::Span(key) => self.store.values(key),
            Source::Invariant(id, f64_state) => self.invariants?.values(id, f64_state).cloned(),
        }
    }
}

/// The inputs of a group's column that one source hands it.
struct HandedInputs {
    source: Source,
    /// The group's elements the places are in; `None` for whole fields.
    of: Option<Arc<GroupElements>>,
    /// `(position in the column, observed, element or place in `of`)`.
    at: Vec<(usize, usize, usize)>,
}

impl HandedInputs {
    /// Whether the values are laid out as they were when this was found.
    fn fits(&self, vals: &Buffers) -> bool {
        match (&self.of, vals) {
            (None, Buffers::Whole(_)) => true,
            (Some(of), Buffers::Cells(at, _)) => Arc::ptr_eq(of, at),
            _ => false,
        }
    }
}

/// Where the inputs of a group's column come from.
struct GroupInputs {
    /// The group's cell.
    cell: Vec<i32>,
    /// Whose elements the lane has values of its own for
    /// ([`WideState::owner`]), and `(position in the column, place among
    /// them)`.
    owner: u64,
    own: Vec<(usize, usize)>,
    /// `(position in the column, element of the model state)` of the others.
    model: Vec<(usize, usize)>,
    handed: Vec<HandedInputs>,
    /// `(position in the column, place among the lane's results of the
    /// held-input document)`.
    held: Vec<(usize, usize)>,
}

/// A document's inputs of the groups at the cells of one scope, by group, and
/// the request each lane (column and group) keeps between evaluations.
#[derive(Default)]
pub(super) struct WideInputs {
    groups: HashMap<usize, GroupInputs>,
    requests: HashMap<(usize, usize), Request>,
    /// The parameters and forcing of each column's last evaluation, kept while
    /// they are the same, as what the lanes find for them is.
    of_column: HashMap<usize, Arc<Inputs>>,
    lists: Lists,
    /// The buffers of results that no driver holds any more.
    cells: Arc<Spare<Vec<i32>>>,
    values: Arc<Spare<Vec<f64>>>,
    failed: Arc<Spare<Vec<Option<String>>>>,
}

/// What an evaluation lists anew each time, kept for the memory it has.
#[derive(Default)]
struct Lists {
    bases: Vec<Base<'static>>,
    /// Per point, its base and its request.
    base_of: Vec<usize>,
    requests: Vec<Option<Request>>,
    /// A lane's own parameters.
    own: Vec<f64>,
    /// The values handed to a lane, in its sources' order; none outlive it.
    handed: Vec<Option<Arc<Values>>>,
    /// The points of each shared call, in the first lists of `groups`, and
    /// the memory for the references to the requests of one call.
    groups: Vec<Vec<usize>>,
    calls: Vec<usize>,
}

/// The programs of a document whose lanes are the whole model, found at its
/// first evaluation at several states; `None` inside when it has none.
#[derive(Default)]
pub(super) struct WholeLanes(std::sync::OnceLock<Option<Whole>>);

struct Whole {
    lanes: Arc<CellLanes>,
    /// Each frozen observed's elements among a lane's results.
    places: Vec<Vec<usize>>,
    kept: Mutex<WideInputs>,
}

/// A document that a node's lanes evaluate.
pub(crate) struct WideDoc<'a> {
    doc: &'a Document,
    /// The element of the model state each state of the document is, when
    /// they are not the same.
    from: Option<&'a [usize]>,
    /// The held inputs it reads, and where its states of them start.
    held: Option<(&'a HeldState, &'a [usize])>,
}

/// What the lanes with one parameter vector and one forcing share.
struct Base<'a> {
    p: &'a [f64],
    forcing: &'a Forcing,
    inputs: Result<Arc<Inputs>, String>,
}

impl<'a> Base<'a> {
    /// With NaN in the places `own` of the document's parameters, which each
    /// lane holds for itself; `kept`, the column's last, where they are these.
    fn new(
        doc: &Document,
        lanes: &CellLanes,
        forcing: &'a Forcing,
        p: &'a [f64],
        own: &[(usize, usize)],
        kept: Option<&Arc<Inputs>>,
    ) -> Self {
        let value = |i: usize| match doc.p_index[i] {
            _ if own.iter().any(|&(k, _)| k == i) => f64::NAN,
            ParamSource::P(k) => p[k],
            ParamSource::Fixed(x) => x,
        };
        let fs = doc.array_inputs.forcing_set(&doc.prog, forcing, p);
        let (n, reads) = (doc.p_index.len(), lanes.parameter_reads());
        let inputs = fs.map(|fs| match kept.filter(|i| i.are(n, value, reads, &fs)) {
            Some(kept) => Arc::clone(kept),
            None => Arc::new(Inputs::new(n, value, reads, &fs)),
        });
        Base { p, forcing, inputs }
    }
}

/// Where the elements of a document's inputs come from, by the program's slot:
/// found once per document, whatever the sets and groups it is evaluated over.
#[derive(Default)]
pub(super) struct Sources {
    /// The element of the model state.
    model: HashMap<usize, usize>,
    /// The source, observed and element.
    handed: HashMap<usize, (Source, usize, usize)>,
}

/// A document's results for the lanes of a node, in the order of the points.
pub(crate) struct WideResults {
    prog: *const Program,
    lanes: Arc<CellLanes>,
    width: usize,
    /// The lanes' cells, one after another.
    cells: Lent<Vec<i32>>,
    values: Lent<Vec<f64>>,
    /// Per lane, why it has no result.
    failed: Lent<Vec<Option<String>>>,
}

/// One bit per document in the consumption mask below.
pub(crate) const MAX_DOCUMENTS: usize = u64::BITS as usize;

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

/// How an evaluation is served.
pub(super) enum Served {
    Values(Rc<Vec<WideResults>>, usize, usize),
    Failed(String),
}

/// How the evaluation of `doc` at `cells` is served, when it is.
pub(super) fn served(doc: &Document, cells: &[i32]) -> Option<Served> {
    WIDE.with(|w| {
        let mut w = w.borrow_mut();
        let (results, lane, taken) = w.as_mut()?;
        let prog = Arc::as_ptr(&doc.prog);
        let k = results.iter().position(|r| std::ptr::eq(r.prog, prog))?;
        if *taken >> k & 1 == 1 || results[k].cell(*lane) != cells {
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

/// Writes the values of a group's elements `at` that the calling node run's
/// shared call of `doc` at `cells` has into `values`, and whether it has them
/// all. They count as the evaluation [`served`] gives once; a build that
/// checks them leaves that one to the caller.
pub(super) fn served_elements(
    doc: &Document,
    cells: &[i32],
    at: &crate::handed::GroupElements,
    values: &mut Vec<f64>,
) -> bool {
    WIDE.with(|w| {
        let mut w = w.borrow_mut();
        let Some((results, lane, taken)) = w.as_mut() else {
            return false;
        };
        let prog = Arc::as_ptr(&doc.prog);
        let Some(k) = results.iter().position(|r| std::ptr::eq(r.prog, prog)) else {
            return false;
        };
        let (r, lane) = (&results[k], *lane);
        if *taken >> k & 1 == 1 || r.cell(lane) != cells || r.failed[lane].is_some() {
            return false;
        }
        let (of, places) = at.lane.get_or_init(|| {
            let written = r.lanes.written(cells);
            let places = at.slots.iter().map(|s| written.get(s).copied()).collect();
            (Arc::downgrade(&r.lanes), places)
        });
        let Some(places) = places
            .as_ref()
            .filter(|_| std::ptr::eq(of.as_ptr(), &*r.lanes))
        else {
            return false;
        };
        let of_lane = &r.values[lane * r.width..(lane + 1) * r.width];
        values.extend(places.iter().map(|&p| of_lane[p]));
        if !cfg!(debug_assertions) {
            *taken |= 1 << k;
            TAKEN.with(|t| t.set(t.get() + 1));
        }
        true
    })
}

impl WideResults {
    fn cell(&self, lane: usize) -> &[i32] {
        let d = self.cells.len() / self.failed.len().max(1);
        &self.cells[lane * d..(lane + 1) * d]
    }

    /// The value at place `k` of lane `lane`'s results.
    fn value(&self, lane: usize, k: usize) -> f64 {
        self.values[lane * self.width + k]
    }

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
pub(crate) fn broken(label: &str, cells: &[i32], wide: &str) {
    let what = format!("the document {label} at the group {cells:?}");
    BROKEN.with(|b| {
        b.borrow_mut()
            .get_or_insert_with(|| crate::lanes::shared_call_fault(&what, wide));
    });
}

#[cfg(test)]
thread_local! {
    pub(super) static VALUE_LOOKUPS: Cell<usize> = const { Cell::new(0) };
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

    /// Whether a lane may be the whole model at one column.
    pub(super) fn whole_columns(&self) -> bool {
        let doc = self.observeds.as_ref().unwrap_or(&self.resid);
        let wide = WideDoc {
            doc,
            from: Some(&self.fromf),
            held: None,
        };
        wide.has_lanes(None)
    }

    /// The values at each of `points`, a state and its parameters, in calls
    /// that take the whole model as a lane, or why a point has none. `None`
    /// for one point, and where the document has no such program: a rule that
    /// a lane does not hold, or a value that follows another run.
    pub(super) fn values_together(
        &self,
        points: &[(&[f64], &[f64])],
        t: f64,
    ) -> Option<Vec<Result<Vec<Vec<f64>>, String>>> {
        if points.len() < 2 {
            return None;
        }
        let doc = self.observeds.as_ref().unwrap_or(&self.resid);
        let wide = WideDoc {
            doc,
            from: Some(&self.fromf),
            held: None,
        };
        let whole = self.whole.0.get_or_init(|| {
            let lanes = (wide.has_lanes(None))
                .then(|| CellLanes::new(doc, &[]))
                .flatten()?;
            let written = lanes.written(&[]);
            let place =
                |slots: &Vec<usize>| slots.iter().map(|s| written.get(s).copied()).collect();
            let places = self.fslots.iter().map(place).collect::<Option<_>>()?;
            Some(Whole {
                lanes,
                places,
                kept: Mutex::default(),
            })
        });
        let whole = whole.as_ref()?;
        let store = Store::default();
        // Bound the linear searches for matching bases and groups in evaluate_lanes.
        let mut results = Vec::with_capacity(points.len());
        for points in points.chunks(64) {
            let first = results.len();
            let lanes: Vec<WidePoint<'_, f64>> = (points.iter().enumerate())
                .map(|(column, (u, p))| WidePoint {
                    column,
                    group: 0,
                    u: WideState::Whole(u),
                    cell: &[],
                    p,
                    t,
                    store: &store,
                    invariants: None,
                    own: &[],
                    step: None,
                })
                .collect();
            let found =
                wide.evaluate_on(Arc::clone(&whole.lanes), &whole.kept, &lanes, None, None)?;
            let of_lane = |l: usize| match found.failure(l) {
                Some(e) => Err(e.to_string()),
                None if crate::lanes::fails_together(&doc.label, first + l) => {
                    Err("a failure for a test".into())
                }
                None => {
                    let values = |at: &Vec<usize>| at.iter().map(|&k| found.value(l, k)).collect();
                    Ok(whole.places.iter().map(values).collect())
                }
            };
            results.extend((0..points.len()).map(of_lane));
        }
        Some(results)
    }

    /// The document, for [`WideDoc::evaluate`].
    pub(crate) fn wide(&self) -> WideDoc<'_> {
        WideDoc {
            doc: self.wide_doc(),
            from: Some(&self.fromf),
            held: None,
        }
    }
}

/// A plain stage document with a lane program covering the entire batch.
pub(crate) struct WideStage<'a> {
    doc: WideDoc<'a>,
    scope: Arc<ScopeCells>,
    lanes: Arc<CellLanes>,
}

impl WideStage<'_> {
    pub(crate) fn evaluate<T: Scalar>(&self, points: &[WidePoint<'_, T>]) -> WideResults {
        // Plain stages have no held or handed inputs to resolve in group_inputs.
        self.doc
            .evaluate_lanes(
                &self.scope.wide,
                self.lanes.clone(),
                points,
                None,
                None,
                &[],
            )
            .expect("plain stage inputs")
    }
}

impl PlannedOperator {
    /// The document of the right-hand side, or of the Jacobian, for lanes
    /// that evaluate it together before each takes its own. `None` where it
    /// reads more than the state, the parameters and the forcing.
    pub(crate) fn wide_stage<'c>(
        &self,
        call: Call,
        sets: &[String],
        mut cells: impl Iterator<Item = &'c [i32]>,
    ) -> Option<WideStage<'_>> {
        let doc = match call {
            Call::Jac => self.jacobian.as_ref()?,
            _ => &self.rhs,
        };
        let plain = self.switching.is_none()
            && self.held.is_none()
            && doc.held.is_none()
            && doc.handed.slots.is_empty()
            && doc.remap.is_none()
            && doc.shifts.is_empty();
        if !plain {
            return None;
        }
        let scope = doc.cells_over(sets)?;
        let lanes = doc.cell_lanes(&scope, cells.next()?)?;
        cells.all(|cell| lanes.holds(cell)).then_some(WideStage {
            doc: WideDoc {
                doc,
                from: None,
                held: None,
            },
            scope,
            lanes,
        })
    }

    /// The documents of a right-hand-side evaluation at the start of a leaf's
    /// step in a group of `sets`: the held inputs', when it has them, and its
    /// own. `None` where a group's evaluations are not only these, each at the
    /// group's cell.
    pub(crate) fn wide_rhs(
        &self,
        sets: &[String],
        calls: &[Call],
    ) -> Option<(Option<WideDoc<'_>>, WideDoc<'_>)> {
        if self.switching.is_some() || crate::forcing::holds_pinned() {
            return None;
        }
        let plain = |doc| WideDoc {
            doc,
            from: None,
            held: None,
        };
        let Some(h) = &self.held else {
            return self.rhs.held.is_none().then(|| (None, plain(&self.rhs)));
        };
        let Some((state, HeldBinding::State(offs))) = &self.rhs.held else {
            return None;
        };
        if h.lag.is_some() || h.averaged.is_some() || h.step_start.is_some() {
            return None;
        }
        if self.held_scope(h, sets, held_calls(calls)).whole {
            return None;
        }
        let rhs = WideDoc {
            doc: &self.rhs,
            from: None,
            held: Some((state, offs)),
        };
        Some((Some(plain(&h.values)), rhs))
    }
}

impl WideDoc<'_> {
    fn group_inputs<T>(
        &self,
        lanes: &CellLanes,
        point: &WidePoint<'_, T>,
        held: Option<&WideResults>,
        values: &mut Vec<Option<Arc<Values>>>,
    ) -> Option<GroupInputs> {
        let doc = self.doc;
        // Expand the document's read blocks once across all sets and groups.
        let sources = doc.sources.get_or_init(|| {
            let mut sources = Sources::default();
            for (j, slot) in doc.prog.read_slots() {
                #[cfg(test)]
                SOURCE_VISITS.set(SOURCE_VISITS.get() + 1);
                let i = self.from.map_or(j, |from| from[j]);
                if i != usize::MAX {
                    sources.model.insert(slot, i);
                }
            }
            for &(source, m, off, len) in &doc.handed.slots {
                for e in 0..len {
                    sources.handed.insert(off + e, (source, m, e));
                }
            }
            sources
        });
        let (at, _) = lanes.positions(point.cell);
        let mut model = Vec::new();
        let mut handed: Vec<HandedInputs> = Vec::new();
        for (&slot, &k) in &at {
            if let Some(&i) = sources.model.get(&slot) {
                model.push((k, i));
            }
            if let Some(&(source, m, e)) = sources.handed.get(&slot) {
                let k_of = match handed.iter().position(|h| h.source == source) {
                    Some(k) => k,
                    None => {
                        let v = point.values(source)?;
                        let of = match &v.vals {
                            Buffers::Whole(_) => None,
                            Buffers::Cells(of, _) => Some(Arc::clone(of)),
                        };
                        let at = Vec::new();
                        values.push(Some(v));
                        handed.push(HandedInputs { source, of, at });
                        handed.len() - 1
                    }
                };
                let h = &mut handed[k_of];
                let place = match &h.of {
                    None => e,
                    Some(of) => of.of[m].iter().find(|x| x.0 == e)?.1,
                };
                h.at.push((k, m, place));
            }
        }
        model.sort_unstable();
        handed.iter_mut().for_each(|h| h.at.sort_unstable());
        // The held inputs, of which a group's document reads the elements at
        // its cell: the held-input document writes each there.
        let mut inputs = Vec::new();
        if let Some((state, offs)) = self.held {
            let written = held?.lanes.written(point.cell);
            for (&off, &(slot, len)) in offs.iter().zip(&state.slots) {
                for (&input, &k) in &at {
                    if (off..off + len).contains(&input) {
                        inputs.push((k, *written.get(&(slot + (input - off)))?));
                    }
                }
            }
            model.retain(|&(k, _)| inputs.iter().all(|&(at, _)| at != k));
        }
        let mut own = Vec::new();
        if let WideState::Over { dofs, .. } = point.u {
            model.retain(|&(k, i)| {
                let place = dofs.binary_search(&i);
                own.extend(place.map(|j| (k, j)));
                place.is_err()
            });
        }
        Some(GroupInputs {
            cell: point.cell.to_vec(),
            owner: point.u.owner(),
            own,
            model,
            handed,
            held: inputs,
        })
    }

    /// Evaluates the document for each of `points`,
    /// `batch` lanes a time when the calls keep the batch's width (`None`:
    /// only as many as there are points), its held inputs from `held`, their
    /// document's results for the same points. `None` where a group's
    /// evaluation cannot be a lane; then each lane's node evaluates it.
    pub(crate) fn evaluate<T: Scalar>(
        &self,
        sets: &[String],
        points: &[WidePoint<'_, T>],
        batch: Option<usize>,
        held: Option<&WideResults>,
    ) -> Option<WideResults> {
        let doc = self.doc;
        if !self.has_lanes(held) {
            return None;
        }
        let scope = doc.cells_over(sets)?;
        let lanes = doc.cell_lanes(&scope, points.first()?.cell)?;
        self.evaluate_on(lanes, &scope.wide, points, batch, held)
    }

    /// Whether an evaluation of the document at one point is the program's
    /// alone, with its held inputs from `held`.
    fn has_lanes(&self, held: Option<&WideResults>) -> bool {
        let doc = self.doc;
        doc.remap.is_none()
            && doc.whole_field().is_ok()
            && doc.shifts.is_empty()
            && doc.held.is_some() == self.held.is_some()
            && held.is_some() == self.held.is_some()
    }

    /// [`Self::evaluate`] by `lanes`, whose lanes keep their inputs in `kept`.
    fn evaluate_on<T: Scalar>(
        &self,
        mut lanes: Arc<CellLanes>,
        kept: &Mutex<WideInputs>,
        points: &[WidePoint<'_, T>],
        batch: Option<usize>,
        held: Option<&WideResults>,
    ) -> Option<WideResults> {
        let doc = self.doc;
        let first = points.first()?;
        if !points.iter().all(|q| lanes.holds(q.cell)) {
            return None;
        }
        // The parameters each lane has of its own, as the document has them:
        // `(place, which of the lane's)`.
        let own_places: Vec<(usize, usize)> = (doc.p_index.iter().enumerate())
            .filter_map(|(k, s)| {
                let ParamSource::P(i) = *s else { return None };
                let at = first.own.iter().position(|&(j, _)| j == i)?;
                Some((k, at))
            })
            .collect();
        if !own_places.is_empty() {
            let places: Vec<usize> = own_places.iter().map(|x| x.0).collect();
            lanes = lanes.holding(&places)?;
        }
        self.evaluate_lanes(kept, lanes, points, batch, held, &own_places)
    }

    fn evaluate_lanes<T: Scalar>(
        &self,
        kept: &Mutex<WideInputs>,
        lanes: Arc<CellLanes>,
        points: &[WidePoint<'_, T>],
        batch: Option<usize>,
        held: Option<&WideResults>,
        own_places: &[(usize, usize)],
    ) -> Option<WideResults> {
        let doc = self.doc;
        let width = lanes.n_scattered();
        // While another thread evaluates its lanes, these find the places of
        // their inputs again rather than wait.
        let mut found;
        let mut kept = kept.try_lock().ok();
        let kept = match kept.as_deref_mut() {
            Some(kept) => kept,
            None => {
                found = WideInputs::default();
                &mut found
            }
        };
        let mut failed = Lent::of(Some(&kept.failed));
        refill(&mut failed, points.iter().map(|_| None));
        let mut lists = std::mem::take(&mut kept.lists);
        // The lanes read few parameter vectors and forcings, most often one:
        // each is prepared once.
        let mut bases: Vec<Base<'_>> = emptied(lists.bases);
        let (base_of, requests, own) = (&mut lists.base_of, &mut lists.requests, &mut lists.own);
        let values = &mut lists.handed;
        base_of.clear();
        requests.clear();
        for (l, q) in points.iter().enumerate() {
            // Keep the values in handed source order for fill.
            values.clear();
            let fits = |g: &GroupInputs| {
                g.cell == q.cell
                    && g.owner == q.u.owner()
                    && g.handed.iter().all(|h| {
                        let v = q.values(h.source);
                        let fits = v.as_ref().is_none_or(|v| h.fits(&v.vals));
                        values.push(v);
                        fits
                    })
            };
            if !kept.groups.get(&q.group).is_some_and(fits) {
                values.clear();
                let inputs = self.group_inputs(&lanes, q, held, values)?;
                kept.groups.insert(q.group, inputs);
            }
            let forcing = match q.step {
                Some(step) => doc.timeline.select(Some(step), q.t),
                None => doc.timeline.at(q.t),
            };
            let same = |b: &Base<'_>| std::ptr::eq(b.p, q.p) && std::ptr::eq(b.forcing, forcing);
            let b = match bases.iter().position(same) {
                Some(b) => b,
                None => {
                    let last = kept.of_column.get(&q.column);
                    let base = Base::new(doc, &lanes, forcing, q.p, own_places, last);
                    if let Ok(inputs) = &base.inputs {
                        kept.of_column.insert(q.column, Arc::clone(inputs));
                    }
                    bases.push(base);
                    bases.len() - 1
                }
            };
            base_of.push(b);
            let inputs = &kept.groups[&q.group];
            let request = kept.requests.remove(&(q.column, q.group));
            let request = request.filter(|r| r.serves(&lanes, q.cell));
            refill(own, own_places.iter().map(|&(_, at)| q.own[at].1));
            let from = held.map(|h| (h, l));
            let filled = match from.and_then(|(h, l)| h.failure(l)) {
                // The node run evaluates its held inputs again, for the error.
                Some(e) => Err(e.to_string()),
                None => Self::fill(&bases[b], &lanes, inputs, request, q, from, own, values),
            };
            requests.push(match filled {
                Ok(r) => Some(r),
                Err(e) => {
                    failed[l] = Some(e);
                    None
                }
            });
        }
        values.clear();
        let mut values = Lent::of(Some(&kept.values));
        values.clear();
        values.resize(width * points.len(), 0.0);
        // The lanes that can share a call.
        let (groups, mut n_groups) = (&mut lists.groups, 0);
        for (l, r) in requests.iter().enumerate() {
            let Some(r) = r else { continue };
            let same = |g: &Vec<usize>| {
                base_of[g[0]] == base_of[l]
                    || lanes.share(requests[g[0]].as_ref().expect("filled"), r)
            };
            let g = groups[..n_groups].iter().position(same).unwrap_or(n_groups);
            if g == n_groups {
                n_groups += 1;
                groups.resize_with(n_groups.max(groups.len()), Vec::new);
                groups[g].clear();
            }
            groups[g].push(l);
        }
        let mut calls: Vec<&Request> = emptied(lists.calls);
        for g in &groups[..n_groups] {
            let of_group = g.iter().map(|&l| requests[l].as_ref().expect("filled"));
            refill(&mut calls, of_group);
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
        lists.calls = emptied(calls);
        lists.bases = emptied(bases);
        for (q, r) in points.iter().zip(lists.requests.drain(..)) {
            kept.requests.extend(r.map(|r| ((q.column, q.group), r)));
        }
        kept.lists = lists;
        let mut cells = Lent::of(Some(&kept.cells));
        refill(&mut cells, points.iter().flat_map(|q| q.cell).copied());
        Some(WideResults {
            prog: Arc::as_ptr(&doc.prog),
            lanes,
            width,
            cells,
            values,
            failed,
        })
    }

    /// The request of `q`'s evaluation: what [`Document::eval_by`] evaluates
    /// there.
    #[allow(clippy::too_many_arguments)]
    fn fill<T: Scalar>(
        base: &Base<'_>,
        lanes: &Arc<CellLanes>,
        inputs: &GroupInputs,
        request: Option<Request>,
        q: &WidePoint<'_, T>,
        held: Option<(&WideResults, usize)>,
        own: &[f64],
        values: &[Option<Arc<Values>>],
    ) -> Result<Request, String> {
        let of = base.inputs.as_ref().map_err(String::clone)?;
        let mut r = request.unwrap_or_else(|| lanes.empty_request(of, q.cell));
        r.set_at(of, q.t);
        r.hold(own);
        let (model, own) = (q.u.model(), q.u.own());
        for &(k, i) in &inputs.model {
            r.set(k, model[i].to_f64());
        }
        for &(k, j) in &inputs.own {
            r.set(k, own[j].to_f64());
        }
        for (h, v) in inputs.handed.iter().zip(values) {
            let v = v.as_ref().ok_or(
                "the values it is handed were not evaluated at the entry of their span (spec/plan.md §6.14) or solve (§6.13)",
            )?;
            match &v.vals {
                Buffers::Whole(vals) => {
                    h.at.iter().for_each(|&(k, m, e)| r.set(k, vals[m][e]));
                }
                Buffers::Cells(_, vals) => {
                    h.at.iter().for_each(|&(k, _, e)| r.set(k, vals[e]));
                }
            }
        }
        if let Some((results, lane)) = held {
            for &(k, at) in &inputs.held {
                r.set(k, results.value(lane, at));
            }
        }
        Ok(r)
    }
}

impl PlannedMap {
    /// The map's document, when its evaluation in a group's node run is the
    /// one [`WideDoc::evaluate`] makes.
    pub(crate) fn wide(&self) -> Option<&PlannedFrozen> {
        self.params.is_empty().then_some(&self.frozen)
    }
}
