//! Calls of a document whose lanes stay with their requests while a solve
//! makes its passes ([`KeptCalls`]): a lane's column is written once, a pass
//! writes what it changes straight into the calls' inputs, and it reads the
//! results where the calls wrote them.

use super::{CellLanes, ColumnPrograms, Inputs, LaneDoc, LaneStates, OwnBuffers, OwnLane};
use super::{Request, Scratch};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

/// What the calls of a solve work in, which the document's lanes keep for the
/// next.
#[derive(Default)]
pub(crate) struct KeptBuffers {
    calls: Vec<KeptCall>,
    /// The lists of calls that are gone.
    spare: Vec<Lists>,
    sizes: Vec<usize>,
    holes: Vec<(usize, usize)>,
    own: Vec<OwnLane>,
}

/// The lists of a call, one entry per lane or, of `rows`, per row and lane.
#[derive(Default)]
struct Lists {
    ts: Vec<f64>,
    /// The request; a spare lane repeats one.
    entries: Vec<usize>,
    /// The caller's values, lanes innermost.
    rows: Vec<f64>,
}

struct KeptCall {
    /// The place of its size in the call sizes, and its lanes.
    size: usize,
    cap: usize,
    scratch: Scratch,
    own: Option<OwnBuffers>,
    lists: Lists,
}

impl KeptCall {
    fn states(&mut self) -> &mut LaneStates {
        match &mut self.own {
            Some(own) => &mut own.states,
            None => &mut self.scratch.states,
        }
    }

    /// Gives lane `l` its time and request. The lanes of a new call are given
    /// theirs in order.
    fn place(&mut self, l: usize, t: f64, entry: usize) {
        let Lists { ts, entries, .. } = &mut self.lists;
        if l == entries.len() {
            entries.push(entry);
            ts.push(t);
        } else {
            (entries[l], ts[l]) = (entry, t);
        }
    }
}

/// A call between two evaluations.
pub(crate) struct CallParts<'c> {
    /// The lanes of the call, each list's innermost index.
    pub(crate) cap: usize,
    pub(crate) entries: &'c [usize],
    pub(crate) rows: &'c mut [f64],
    /// The lanes' columns, and their results.
    pub(crate) u: &'c mut [f64],
    pub(crate) du: &'c mut [f64],
}

/// The calls that serve the requests of several solves, each request in a
/// lane of its own.
pub(crate) struct KeptCalls<'a> {
    lanes: &'a CellLanes,
    columns: Option<Arc<ColumnPrograms>>,
    inputs: Arc<Inputs>,
    /// The requests each evaluation is made for, where that is fixed.
    width: Option<usize>,
    /// The caller's values per lane.
    rows: usize,
    buffers: KeptBuffers,
}

impl CellLanes {
    /// Where the elements at the places `at` of a request's column lie in a
    /// call's.
    pub(crate) fn elements(&self, at: impl Iterator<Item = usize>) -> Vec<usize> {
        at.map(|k| self.source.fill[k].0).collect()
    }

    /// Calls for `n` requests that can share a call ([`Self::share`]), with
    /// `width` lanes where it is given, and `rows` values of the caller's per
    /// lane. `None` where the requests have to be evaluated another way.
    pub(crate) fn keep<'r>(
        &self,
        n: usize,
        request: &dyn Fn(usize) -> &'r Request,
        width: Option<usize>,
        rows: usize,
    ) -> Option<KeptCalls<'_>> {
        let first = request(0);
        let times = || (1..n).any(|e| request(e).t.to_bits() != first.t.to_bits());
        if super::TEST_REFUSE_CELL.load(Relaxed) > 0 || self.one_time.load(Relaxed) && times() {
            return None;
        }
        let mut buffers = (self.kept.lock().expect("kept calls").pop()).unwrap_or_default();
        buffers.own.clear();
        // Lanes of several columns run the programs that hold what differs.
        let mut columns = None;
        if (1..n).any(|e| !request(e).shares_call(first)) {
            let programs = {
                let columns = self.columns.lock().expect("column programs");
                Arc::clone(columns.programs.as_ref()?)
            };
            let all: Vec<&Request> = (0..n).map(request).collect();
            programs.gather(&all, &self.sizes).ok()?;
            let own = |r: &&Request| r.own.borrow().as_ref().expect("gathered").1.clone();
            buffers.own.extend(all.iter().map(own));
            columns = Some(programs);
        }
        super::MAX_GROUP_LANES.fetch_max(n, Relaxed);
        buffers.sizes.clear();
        (buffers.sizes).extend(self.sizes.cover(width.map_or(n, |w| w.max(n))));
        let mut kept = KeptCalls {
            lanes: self,
            columns,
            inputs: Arc::clone(&first.inputs),
            width,
            rows,
            buffers,
        };
        let mut next = 0;
        for k in 0..kept.buffers.sizes.len() {
            let size = kept.buffers.sizes[k];
            let mut left = self.sizes.sizes()[size];
            while left > 0 {
                let mut call = kept.call(size);
                left = left.saturating_sub(call.cap);
                let doc = kept.doc(size);
                for l in 0..call.cap {
                    let e = if next < n { next } else { 0 };
                    next += 1;
                    let r = request(e);
                    call.place(l, r.t, e);
                    let at = r.target.coords();
                    call.scratch.cells[l * at.len()..][..at.len()].copy_from_slice(at);
                    doc.write_lane(call.states(), l, r);
                }
                kept.buffers.calls.push(call);
            }
        }
        Some(kept)
    }
}

impl LaneDoc {
    /// Writes the whole column of `r` into lane `l`.
    fn write_lane(&self, states: &mut LaneStates, l: usize, r: &Request) {
        let cap = self.lanes.capacity();
        for (&(at, _), v) in self.u_fill.iter().zip(&r.u) {
            states.u[at * cap + l] = *v;
        }
        for (&(at, _), v) in self.aux_fill.iter().zip(&r.aux) {
            states.aux[at * cap + l] = *v;
        }
    }

    /// Copies lane `from` of `a` to lane `to` of `b`.
    fn move_lane(&self, a: &mut KeptCall, from: usize, b: &mut KeptCall, to: usize) {
        let (n, m) = (a.cap, b.cap);
        let (x, y) = (a.states(), b.states());
        for &(at, _) in &self.u_fill {
            y.u[at * m + to] = x.u[at * n + from];
        }
        for &(at, _) in &self.aux_fill {
            y.aux[at * m + to] = x.aux[at * n + from];
        }
        for (x, y) in (a.lists.rows.chunks_exact(n)).zip(b.lists.rows.chunks_exact_mut(m)) {
            y[to] = x[from];
        }
        let d = a.scratch.cells.len() / n;
        b.scratch.cells[to * d..][..d].copy_from_slice(&a.scratch.cells[from * d..][..d]);
        b.place(to, a.lists.ts[from], a.lists.entries[from]);
    }
}

impl KeptCalls<'_> {
    /// The program of the call size `size`, or the smallest where that has
    /// none.
    fn doc(&self, size: usize) -> &LaneDoc {
        let (docs, source) = match &self.columns {
            Some(c) => (&c.docs, &c.source),
            None => (&self.lanes.docs, &self.lanes.source),
        };
        docs[size]
            .get_or_init(|| source.build(self.lanes.sizes.sizes()[size]))
            .as_ref()
            .or_else(|| docs[0].get()?.as_ref())
            .expect("the first size is built with the programs")
    }

    /// A call whose lanes hold nothing yet.
    fn call(&mut self, size: usize) -> KeptCall {
        let mut lists = self.buffers.spare.pop().unwrap_or_default();
        let doc = self.doc(size);
        let cap = doc.lanes.capacity();
        let own = self.columns.is_some().then(|| {
            let kept = doc.own.lock().expect("lane buffers").buffers.pop();
            kept.unwrap_or_else(|| doc.own_buffers(true))
        });
        let mut scratch = doc.scratch(self.lanes.extents.len());
        self.inputs.write(&mut scratch.p);
        lists.ts.clear();
        lists.entries.clear();
        lists.rows.clear();
        lists.rows.resize(self.rows * cap, 0.0);
        let mut call = KeptCall {
            size,
            cap,
            scratch,
            own,
            lists,
        };
        // Not what a request elsewhere would look for.
        call.states().held.fill(0);
        call
    }

    /// Gives a call's memory back to its program.
    fn give_back(&mut self, call: KeptCall) {
        let doc = self.doc(call.size);
        doc.pool.lock().expect("lane pool").push(call.scratch);
        if let Some(own) = call.own {
            doc.own.lock().expect("lane buffers").buffers.push(own);
        }
        self.buffers.spare.push(call.lists);
    }

    /// How many calls an evaluation takes.
    pub(crate) fn len(&self) -> usize {
        self.buffers.calls.len()
    }

    pub(crate) fn parts(&mut self, call: usize) -> CallParts<'_> {
        let KeptCall {
            cap,
            scratch,
            own,
            lists,
            ..
        } = &mut self.buffers.calls[call];
        let states = match own {
            Some(own) => &mut own.states,
            None => &mut scratch.states,
        };
        CallParts {
            cap: *cap,
            entries: &lists.entries,
            rows: &mut lists.rows,
            u: &mut states.u,
            du: &mut scratch.du,
        }
    }

    /// Evaluates a call, of which `read` lanes are read. `None` where its
    /// program refuses it.
    pub(crate) fn evaluate(&mut self, k: usize, read: usize) -> Option<()> {
        let mut call = std::mem::take(&mut self.buffers.calls);
        let done = self.evaluate_call(&mut call[k], read);
        self.buffers.calls = call;
        done
    }

    fn evaluate_call(&self, call: &mut KeptCall, read: usize) -> Option<()> {
        let doc = self.doc(call.size);
        let n = call.cap;
        if let Some(own) = call.own.as_mut().and_then(|b| b.own.as_mut()) {
            let of = call.lists.entries.iter().map(|&e| &self.buffers.own[e]);
            doc.copy_own(own, of).ok()?;
        }
        super::GROUP_CALL_OBSERVER.with(|observer| {
            if let Some(record) = observer.get() {
                record(self.width.unwrap_or(read), read, n);
            }
        });
        super::GROUP_CALLS.fetch_add(1, Relaxed);
        super::GROUP_LANES_SERVED.fetch_add(read, Relaxed);
        super::LANES_KEPT.fetch_add(read, Relaxed);
        doc.calls.fetch_add(1, Relaxed);
        let Scratch {
            ws,
            states,
            du,
            p,
            cells,
        } = &mut call.scratch;
        let cells = &cells[..self.lanes.extents.len() * n];
        let ts = &call.lists.ts[..];
        crate::profile::lane_document(&doc.label, read, || match &call.own {
            None => {
                let (u, aux, fs) = (&states.u, &states.aux, &self.inputs.fs);
                (doc.lanes).eval_times_into(u, aux, p, ts, fs, cells, n, du, ws)
            }
            Some(OwnBuffers { states, own }) => {
                let (u, aux) = (&states.u, &states.aux);
                let own = &own.as_ref().expect("lanes of several columns").values;
                (doc.lanes).eval_gathered_times_into(u, aux, own, p, ts, cells, n, du, ws)
            }
        })
        .ok()
    }

    /// Moves the lanes that run, `left` of them by `runs` of a call's rows,
    /// its lanes and the lane, into fewer or smaller calls, where those have
    /// fewer lanes in all. A lane takes its column and the caller's values
    /// along. `stop` marks a lane that only repeats another.
    pub(crate) fn shrink(
        &mut self,
        left: usize,
        runs: impl Fn(&[f64], usize, usize) -> bool,
        stop: impl Fn(&mut [f64], usize, usize),
    ) {
        let sizes = self.lanes.sizes.sizes();
        let need: usize = self.lanes.sizes.cover(left).map(|k| sizes[k]).sum();
        if need >= self.buffers.calls.iter().map(|c| c.cap).sum() {
            return;
        }
        let mut calls = std::mem::take(&mut self.buffers.calls);
        let mut wanted = std::mem::take(&mut self.buffers.sizes);
        let mut holes = std::mem::take(&mut self.buffers.holes);
        wanted.clear();
        wanted.extend(self.lanes.sizes.cover(left));
        let is_on = |c: &KeptCall, l: usize| runs(&c.lists.rows, c.cap, l);
        // Of the calls of the sizes wanted, those with the most lanes stay:
        // `calls[..stay]`.
        calls.sort_by_key(|c| std::cmp::Reverse((0..c.cap).filter(|&l| is_on(c, l)).count()));
        let mut stay = 0;
        for c in 0..calls.len() {
            if let Some(at) = wanted.iter().position(|&k| k == calls[c].size) {
                wanted.swap_remove(at);
                calls.swap(stay, c);
                stay += 1;
            }
        }
        let new = calls.len();
        for &size in &wanted {
            let mut lanes = sizes[size];
            while lanes > 0 {
                let call = self.call(size);
                lanes = lanes.saturating_sub(call.cap);
                calls.push(call);
            }
        }
        holes.clear();
        for c in (0..stay).chain(new..calls.len()) {
            let call = &calls[c];
            let free = (0..call.cap).filter(|&l| c >= new || !is_on(call, l));
            holes.extend(free.map(|l| (c, l)));
        }
        let doc = self.doc(0);
        let mut hole = holes.iter();
        for c in stay..new {
            for l in 0..calls[c].cap {
                if is_on(&calls[c], l) {
                    let &(to, at) = hole.next().expect("the calls hold every lane that runs");
                    let [a, b] = calls.get_disjoint_mut([c, to]).expect("two calls");
                    doc.move_lane(a, l, b, at);
                }
            }
        }
        // The lanes left over in a new call repeat its first one; a new call
        // that no lane went to goes.
        for call in &mut calls[new..] {
            let given = call.lists.entries.len();
            for l in (given..call.cap).filter(|_| given > 0) {
                doc.repeat_first(call, l);
                stop(&mut call.lists.rows, call.cap, l);
            }
        }
        for c in (stay..calls.len()).rev() {
            if c < new || calls[c].lists.entries.is_empty() {
                let call = calls.remove(c);
                self.give_back(call);
            }
        }
        (self.buffers.calls, self.buffers.sizes, self.buffers.holes) = (calls, wanted, holes);
    }
}

impl LaneDoc {
    /// Copies the column of the first lane to lane `l`.
    fn repeat_first(&self, call: &mut KeptCall, l: usize) {
        let n = call.cap;
        let states = call.states();
        for &(at, _) in &self.u_fill {
            states.u[at * n + l] = states.u[at * n];
        }
        for &(at, _) in &self.aux_fill {
            states.aux[at * n + l] = states.aux[at * n];
        }
        for row in call.lists.rows.chunks_exact_mut(n) {
            row[l] = row[0];
        }
        let d = call.scratch.cells.len() / n;
        call.scratch.cells.copy_within(..d, l * d);
        call.place(l, call.lists.ts[0], call.lists.entries[0]);
    }
}

impl Drop for KeptCalls<'_> {
    fn drop(&mut self) {
        while let Some(call) = self.buffers.calls.pop() {
            self.give_back(call);
        }
        if let Ok(mut kept) = self.lanes.kept.lock() {
            kept.push(std::mem::take(&mut self.buffers));
        }
    }
}
