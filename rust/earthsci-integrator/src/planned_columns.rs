//! A document evaluated at several whole columns in one call, each with what
//! another model gives it (spec/plan.md §7.8).
//!
//! The program holds what may differ between the columns, scalars and arrays,
//! once per lane, so that whatever depends on it is computed for all lanes
//! together. Its inputs are written into the call's own buffers from where
//! they are, by a list made once; no column's vectors are built. What fills a
//! call does not depend on the values.

use super::*;
use crate::algebraic::{Columns, Given, Taken};
use earthsci_ast::{LaneKind, LaneProgram, RhsWorkspace};

/// A document's program, or why it has none.
type Found = Result<Arc<Held>, Arc<String>>;

/// The programs of a document, by what they hold per lane.
pub(super) struct ColumnLanes {
    programs: Mutex<Vec<(Key, Found)>>,
    record: crate::passes::HostReads,
}

impl ColumnLanes {
    /// No program yet; those asked for are noted in `record`.
    pub(super) fn new(record: crate::passes::HostReads) -> Self {
        ColumnLanes {
            programs: Mutex::default(),
            record,
        }
    }
}

/// What the lanes of a program hold: the elements of the parameters that may
/// differ, those that are given of the state and of the parameters, and the
/// number of lanes.
#[derive(PartialEq)]
struct Key {
    own: Vec<Range<usize>>,
    given_u: Vec<(Range<usize>, bool)>,
    given_p: Vec<(Range<usize>, bool)>,
    capacity: usize,
}

impl Key {
    fn is(&self, columns: &Columns<'_>) -> bool {
        let same = |a: &[(Range<usize>, bool)], b: &[Given<'_>]| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(a, b)| a.0 == b.at && a.1 == b.per_column)
        };
        self.capacity == columns.capacity
            && self.own == columns.own_p
            && same(&self.given_u, columns.given_u)
            && same(&self.given_p, columns.given_p)
    }

    fn of(columns: &Columns<'_>) -> Key {
        let ats =
            |given: &[Given<'_>]| given.iter().map(|g| (g.at.clone(), g.per_column)).collect();
        Key {
            own: columns.own_p.to_vec(),
            given_u: ats(columns.given_u),
            given_p: ats(columns.given_p),
            capacity: columns.capacity,
        }
    }
}

/// Where an element of a column's vector is: in its own vector, or in the
/// given value with that place.
#[derive(Clone, Copy, PartialEq)]
enum From {
    Own(usize),
    Given(usize, usize),
}

impl From {
    fn of(i: usize, given: &[Given<'_>]) -> From {
        // What is given later stands.
        let k = given.iter().rposition(|g| g.at.contains(&i));
        k.map_or(From::Own(i), |k| From::Given(k, i - given[k].at.start))
    }

    fn after(self, n: usize) -> From {
        match self {
            From::Own(i) => From::Own(i + n),
            From::Given(k, e) => From::Given(k, e + n),
        }
    }
}

/// Consecutive elements of a buffer and where they come from.
struct Run {
    to: usize,
    len: usize,
    from: From,
}

/// The runs of `elements`, each its place in the buffer and its source.
fn runs(mut elements: Vec<(usize, From)>) -> Vec<Run> {
    elements.sort_unstable_by_key(|e| e.0);
    let mut out: Vec<Run> = Vec::new();
    for (to, from) in elements {
        match out.last_mut() {
            Some(r) if r.to + r.len == to && r.from.after(r.len) == from => r.len += 1,
            _ => out.push(Run { to, len: 1, from }),
        }
    }
    out
}

/// The lanes of a call: `n` columns from the place `at`, and copies of the
/// first of them.
struct Lanes<'a> {
    columns: &'a Columns<'a>,
    at: usize,
    n: usize,
    capacity: usize,
}

impl Lanes<'_> {
    /// Writes the elements `runs` of every lane into `buf`, the element `e` of
    /// the lane `l` at `e * capacity + l`; `own` is each column's vector.
    fn fill<V: AsRef<[f64]>>(&self, runs: &[Run], own: &[V], given: &[Given<'_>], buf: &mut [f64]) {
        let cap = self.capacity;
        for run in runs {
            let to = &mut buf[run.to * cap..(run.to + run.len) * cap];
            match run.from {
                From::Own(i) => {
                    for l in 0..cap {
                        let k = self.at + if l < self.n { l } else { 0 };
                        let from = &own[k].as_ref()[i..i + run.len];
                        for (to, x) in to[l..].iter_mut().step_by(cap).zip(from) {
                            *to = *x;
                        }
                    }
                }
                From::Given(k, e) => {
                    let g = &given[k];
                    for (to, e) in to.chunks_exact_mut(cap).zip(e..) {
                        if g.per_column {
                            let first = e * self.columns.of + self.columns.first + self.at;
                            to[..self.n].copy_from_slice(&g.values[first..first + self.n]);
                            let x = to[0];
                            to[self.n..].fill(x);
                        } else {
                            to.fill(g.values[e]);
                        }
                    }
                }
            }
        }
    }
}

/// A program whose lanes hold what may differ between the columns.
struct Held {
    lanes: LaneProgram,
    u: Vec<Run>,
    aux: Vec<Run>,
    /// The array parameters that each lane holds: the slot, its length and its
    /// elements.
    arrays: Vec<(usize, usize, Vec<Run>)>,
    /// Those the lanes share, and every scalar parameter they do.
    shared: Vec<(usize, Vec<From>)>,
    params: Vec<Param>,
    /// Whether the program has a slot that is no array parameter.
    data: bool,
    /// Per frozen observed, its elements in the results: `(first element of
    /// the observed, of the results, number)`.
    places: Vec<Vec<(usize, usize, usize)>>,
    pool: Mutex<Vec<Buffers>>,
}

enum Param {
    /// Each lane's own, which the shared vector has no number for.
    Lane,
    Fixed(f64),
    Shared(From),
}

/// The buffers of a call.
struct Buffers {
    ws: RhsWorkspace,
    u: Vec<f64>,
    aux: Vec<f64>,
    p: Vec<f64>,
    du: Vec<f64>,
    slots: Vec<Arc<[f64]>>,
    /// The epoch of the forcing that the slots of data were taken from.
    epoch: Option<u64>,
}

/// A buffer of the length `n` that nothing else has, `slot` where it is one.
fn alone(slot: &mut Arc<[f64]>, n: usize) -> &mut [f64] {
    if slot.len() != n || Arc::get_mut(slot).is_none() {
        *slot = vec![0.0; n].into();
    }
    Arc::get_mut(slot).expect("made here")
}

/// Why a program does not serve: `what` is at no place of its lanes.
fn unplaced(what: &str) -> String {
    format!("the program's lanes do not hold {what}")
}

impl Held {
    fn new(frozen: &PlannedFrozen, doc: &Document, columns: &Columns<'_>) -> Result<Held, String> {
        let own = |r: &Range<usize>| {
            let mut own = columns.own_p.iter();
            own.any(|o| o.start < r.end && r.start < o.end)
        };
        let given = |i: usize| columns.given_p.iter().any(|g| g.at.contains(&i));
        // A kept observed is found at a column's whole vector, so nothing it
        // reads may be a column's own.
        if let Some(kept) = &doc.array_inputs.kept {
            let differs = |r: Range<usize>| own(&r) || r.into_iter().any(given);
            let runs = kept.watch_runs.iter().map(|&(first, n)| first..first + n);
            let arrays = kept.array_inputs.slots.iter().map(|(_, r)| r.clone());
            if runs.chain(arrays).any(differs) {
                return Err(
                    "a value kept between evaluations reads what the columns differ in".into(),
                );
            }
        }
        let prog = doc.prog.program();
        let names = prog.parameters();
        let reads = prog.parameter_reads();
        let reads = reads.unwrap_or_else(|| (0..names.len()).collect());
        let place = |k: usize| match doc.p_index[k] {
            ParamSource::P(i) => Some(i),
            ParamSource::Fixed(_) => None,
        };
        let scalars: Vec<String> = (reads.iter())
            .filter(|&&k| place(k).is_some_and(|i| own(&(i..i + 1))))
            .map(|&k| names[k].name.clone())
            .collect();
        let slots = prog.forcing_slots();
        let of_lane = doc.array_inputs.slots.iter().filter(|(_, r)| own(r));
        let arrays: Vec<String> = of_lane.map(|(k, _)| slots[*k].name.clone()).collect();
        let kind = LaneKind::Columns { sets: Vec::new() };
        let lanes = prog
            .lanes_holding(kind, columns.capacity, &arrays, &scalars)
            .map_err(|e| e.to_string())?;
        let layout = lanes.layout();
        let number = |name: &String| names.iter().position(|p| p.name == *name);
        // One that may differ and that no call reads is nobody's either.
        let params: Vec<Param> = (doc.p_index.iter())
            .map(|s| match *s {
                ParamSource::P(i) if own(&(i..i + 1)) => Param::Lane,
                ParamSource::P(i) => Param::Shared(From::of(i, columns.given_p)),
                ParamSource::Fixed(x) => Param::Fixed(x),
            })
            .collect();
        let mut aux = Vec::new();
        for b in &layout.aux {
            let k = number(&b.name).filter(|_| scalars.contains(&b.name));
            let i = k.and_then(place).ok_or_else(|| unplaced(&b.name))?;
            aux.push((b.offset, From::of(i, columns.given_p)));
        }
        // Where each element of the whole program's state is in a lane's.
        let whole = prog.layout();
        let mut of_slot = HashMap::new();
        for b in &layout.u {
            let block = whole.block(&b.name).ok_or_else(|| unplaced(&b.name))?;
            let mut slots = vec![block.base];
            for (stride, (lo, hi)) in block.strides.iter().zip(&block.storage) {
                let n = (hi - lo + 1).max(0) as usize;
                let along = |j: usize| slots.iter().map(move |s| s + j * stride);
                slots = (0..n).flat_map(along).collect();
            }
            let places = slots.into_iter().enumerate();
            of_slot.extend(places.map(|(e, slot)| (slot, b.offset + e)));
        }
        let mut u = Vec::new();
        for (j, slot) in doc.prog.read_slots() {
            let i = frozen.fromf[j];
            if i != usize::MAX {
                let to = of_slot.get(&slot).ok_or_else(|| unplaced("a state"))?;
                u.push((*to, From::of(i, columns.given_u)));
            }
        }
        let mut places = Vec::with_capacity(frozen.fslots.len());
        for slots in &frozen.fslots {
            let mut of: Vec<(usize, usize, usize)> = Vec::new();
            for (e, slot) in slots.iter().enumerate() {
                let at = *of_slot.get(slot).ok_or_else(|| unplaced("a result"))?;
                match of.last_mut() {
                    Some((_, first, n)) if *first + *n == at => *n += 1,
                    _ => of.push((e, at, 1)),
                }
            }
            places.push(of);
        }
        let (mut arrays, mut shared, mut data) = (Vec::new(), Vec::new(), false);
        for k in 0..lanes.forcing_slots().len() {
            let slot = doc.array_inputs.slots.iter().find(|(s, _)| *s == k);
            let Some((_, r)) = slot else {
                data = true;
                continue;
            };
            let from = r.clone().map(|i| From::of(i, columns.given_p));
            if own(r) {
                arrays.push((k, r.len(), runs(from.enumerate().collect())));
            } else {
                shared.push((k, from.collect()));
            }
        }
        Ok(Held {
            u: runs(u),
            aux: runs(aux),
            arrays,
            shared,
            params,
            data,
            places,
            pool: Mutex::default(),
            lanes,
        })
    }

    fn buffers(&self) -> Buffers {
        let pooled = self.pool.lock().expect("a call's buffers").pop();
        pooled.unwrap_or_else(|| {
            let layout = self.lanes.layout();
            let slots = self.lanes.forcing_slots().iter();
            Buffers {
                ws: self.lanes.new_workspace(),
                u: vec![0.0; layout.u_len],
                aux: vec![0.0; layout.aux_len],
                p: vec![0.0; self.params.len()],
                du: vec![0.0; layout.u_len],
                slots: slots.map(|s| vec![0.0; s.len()].into()).collect(),
                epoch: None,
            }
        })
    }

    /// That the columns have the same bits in what their lanes share.
    #[cfg(debug_assertions)]
    fn check(&self, lanes: &Lanes<'_>) {
        let params = self.params.iter().filter_map(|p| match p {
            Param::Shared(from) => Some(from),
            _ => None,
        });
        for from in self.shared.iter().flat_map(|(_, from)| from).chain(params) {
            if let From::Own(i) = *from {
                let p = &lanes.columns.p[lanes.at..lanes.at + lanes.n];
                let first = p[0][i].to_bits();
                assert!(
                    p.iter().all(|p| p[i].to_bits() == first),
                    "the parameter {i}"
                );
            }
        }
    }

    /// Evaluates the columns `lanes` into the results of `buffers`.
    fn call(
        &self,
        doc: &Document,
        lanes: &Lanes<'_>,
        t: f64,
        buffers: &mut Buffers,
    ) -> Result<(), String> {
        let columns = lanes.columns;
        let (own_u, own_p) = (&columns.u, &columns.p);
        let Buffers {
            ws,
            u,
            aux,
            p,
            du,
            slots,
            epoch,
        } = buffers;
        let value = |from: &From| match *from {
            From::Own(i) => own_p[lanes.at][i],
            From::Given(k, e) => {
                let g = &columns.given_p[k];
                let first = columns.first + lanes.at;
                g.values[if g.per_column {
                    e * columns.of + first
                } else {
                    e
                }]
            }
        };
        #[cfg(debug_assertions)]
        self.check(lanes);
        if self.data {
            let forcing = doc.timeline.at(t);
            let base = (doc.array_inputs).base(&doc.prog, forcing, own_p[lanes.at])?;
            if *epoch != Some(base.epoch()) {
                let held = |k: usize| doc.array_inputs.slots.iter().any(|s| s.0 == k);
                for (k, slot) in slots.iter_mut().enumerate().filter(|(k, _)| !held(*k)) {
                    *slot = Arc::from(base.buffer(k));
                }
                *epoch = Some(base.epoch());
            }
        }
        for (k, from) in &self.shared {
            let to = alone(&mut slots[*k], from.len()).iter_mut();
            to.zip(from).for_each(|(to, from)| *to = value(from));
        }
        for (k, len, runs) in &self.arrays {
            let to = alone(&mut slots[*k], len * lanes.capacity);
            lanes.fill(runs, own_p, columns.given_p, to);
        }
        lanes.fill(&self.u, own_u, columns.given_u, u);
        lanes.fill(&self.aux, own_p, columns.given_p, aux);
        for (to, param) in p.iter_mut().zip(&self.params) {
            *to = match param {
                Param::Lane => f64::NAN,
                Param::Fixed(x) => *x,
                Param::Shared(from) => value(from),
            };
        }
        let set = (self.lanes.forcing_set(slots.clone())).map_err(|e| e.to_string())?;
        crate::profile::document(&doc.label, crate::profile::At::Cells, lanes.n, || {
            (self.lanes).eval_into(u, aux, p, t, &set, &[], lanes.n, du, ws)
        })
        .map_err(|e| e.to_string())
    }
}

/// Why columns have no values: the one at fault, where the call tells it.
pub(super) struct SharedFault {
    pub(super) place: Option<usize>,
    pub(super) text: String,
}

impl PlannedFrozen {
    /// The values at `columns` from a program that holds what may differ
    /// between them, or `None` where the document has none: a rule that a lane
    /// does not hold, or a value that follows another run.
    pub(super) fn values_held(
        &self,
        columns: &Columns<'_>,
        t: f64,
        to: &mut [Taken<'_>],
    ) -> Option<Result<(), SharedFault>> {
        // One column shares a call with no other.
        if columns.capacity < 2 {
            return None;
        }
        let doc = self.observeds.as_ref().unwrap_or(&self.resid);
        let held = {
            let mut programs = self.columns.programs.lock().expect("the column programs");
            match programs.iter().find(|(key, _)| key.is(columns)) {
                Some((_, held)) => held.clone(),
                None => {
                    let held = (self.whole_columns()).and_then(|()| Held::new(self, doc, columns));
                    let found = held.as_ref().map(|h| h.lanes.capacity());
                    let record = &self.columns.record;
                    record.push(&doc.label, found.map_err(String::clone));
                    let held = held.map(Arc::new).map_err(Arc::new);
                    programs.push((Key::of(columns), held.clone()));
                    held
                }
            }
        };
        let found = held.as_ref().map(|h| h.lanes.capacity());
        crate::profile::host_read(&doc.label, found.map_err(|why| &**why));
        let held = held.ok()?;
        let cap = held.lanes.capacity();
        let mut buffers = held.buffers();
        let mut done = Ok(());
        for at in (0..columns.p.len()).step_by(cap) {
            let n = cap.min(columns.p.len() - at);
            let lanes = Lanes {
                columns,
                at,
                n,
                capacity: cap,
            };
            if let Err(text) = held.call(doc, &lanes, t, &mut buffers) {
                done = Err(SharedFault { place: None, text });
                break;
            }
            let failing = |l: &usize| crate::lanes::fails_together(&doc.label, at + l);
            if let Some(l) = (0..n).find(failing) {
                done = Err(SharedFault {
                    place: Some(at + l),
                    text: "a failure for a test".into(),
                });
                break;
            }
            crate::lanes::count_holding_call();
            let first = columns.first + at;
            for Taken { observed, to } in to.iter_mut() {
                for &(e, from, len) in &held.places[*observed] {
                    let rows = buffers.du[from * cap..(from + len) * cap].chunks_exact(cap);
                    for (row, e) in rows.zip(e..) {
                        let to = &mut to[e * columns.of + first..][..n];
                        to.copy_from_slice(&row[..n]);
                    }
                }
            }
            crate::lanes::count_cells_together(n);
        }
        held.pool.lock().expect("a call's buffers").push(buffers);
        Some(done)
    }
}
