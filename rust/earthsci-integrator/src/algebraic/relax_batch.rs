//! The passes of many `relax` attempts (spec/methods.md §15.9) made over the
//! lanes of shared calls at once. A block of unknowns (a section of one cell)
//! has a lane from its first pass here to its last: a pass reads the residual
//! and the observeds where the call wrote them, goes over the lanes
//! innermost, and writes the iterate into the call's input.
//!
//! The values are those of [`RelaxRun`], which makes the passes of a solve
//! alone, bit for bit: each lane is taken through the same operations in the
//! same order, and no operation combines two lanes or two unknowns but the
//! stop test, which is an `any` and an `all`.

use super::{mid, RelaxEnd, RelaxJob, RelaxNext, RelaxSlots, Spare};
use crate::lanes::{CallParts, CellLanes, KeptCalls};
use std::collections::HashMap;
use std::sync::Arc;

/// Where a lane's column holds what a pass reads and writes, the same in
/// every cell: for unknown `u` of the block, the element of the column or of
/// the result.
#[derive(Debug, PartialEq)]
pub(super) struct LaneSlots {
    unknown: Vec<usize>,
    residual: Vec<usize>,
    cap: Vec<usize>,
    /// Empty where the method has none.
    meas: Vec<usize>,
    snap: Vec<usize>,
    stop: Vec<usize>,
    /// The elements of the result that are reported of the last pass.
    reported: Vec<usize>,
}

impl LaneSlots {
    fn blocks(&self) -> (usize, usize) {
        (self.unknown.len(), self.reported.len())
    }
}

/// Per cell, its block's unknowns in the order of [`LaneSlots`], and where
/// the solve holds the elements reported.
#[derive(Debug)]
pub(super) struct BatchCells {
    slots: LaneSlots,
    unknowns: Vec<Vec<usize>>,
    reported: Vec<Vec<(usize, usize)>>,
    work: Spare<Work>,
}

impl RelaxJob {
    /// The slots of the lanes of this attempt, where each of its cells holds
    /// one block and all hold theirs alike.
    fn batch_cells(&self) -> Option<&BatchCells> {
        let s: &RelaxSlots = &self.run.slots;
        let (of, _) = s.read.get()?;
        if !Arc::ptr_eq(of, &self.columns.slots) {
            return None;
        }
        (s.batch.get_or_init(|| self.find_batch_cells())).as_ref()
    }

    fn find_batch_cells(&self) -> Option<BatchCells> {
        let s: &RelaxSlots = &self.run.slots;
        let columns = &self.columns.slots;
        let one = s.blocks.len() == s.n_cells
            && columns.len() == s.n_cells
            && (s.blocks.iter()).all(|b| b.windows(2).all(|w| s.cell_of[w[0]] == s.cell_of[w[1]]));
        if !one || !s.one_block_per_cell {
            return None;
        }
        let mut found: Option<LaneSlots> = None;
        let mut unknowns = Vec::with_capacity(s.n_cells);
        let mut reported = Vec::with_capacity(s.n_cells);
        for (column, frozen) in columns.iter().zip(self.frozen.iter()) {
            let of: Vec<usize> = column.unknowns.iter().map(|&(_, i)| i).collect();
            let residual: HashMap<usize, usize> = column.residual.iter().copied().collect();
            let result: HashMap<(usize, usize), usize> =
                frozen.iter().map(|&(m, e, o)| ((m, e), o)).collect();
            // The element of each unknown's observed: all have one or none.
            let all = |slots: &[Option<(usize, usize)>]| -> Option<Vec<usize>> {
                if of.iter().all(|&i| slots[i].is_none()) {
                    return Some(Vec::new());
                }
                (of.iter().map(|&i| result.get(&slots[i]?).copied())).collect()
            };
            let held: Vec<(usize, usize, usize)> = (frozen.iter())
                .filter(|(m, _, _)| s.reported.contains(m))
                .copied()
                .collect();
            let places = column.unknowns.iter().map(|&(at, _)| at);
            let slots = LaneSlots {
                unknown: self.columns.lanes.elements(places),
                residual: (of.iter().map(|i| residual.get(i).copied())).collect::<Option<_>>()?,
                cap: all(&s.cap)?,
                meas: all(&s.meas)?,
                snap: all(&s.snap)?,
                stop: all(&s.stop)?,
                reported: held.iter().map(|&(_, _, o)| o).collect(),
            };
            if of.is_empty() || slots.cap.is_empty() || found.as_ref().is_some_and(|f| *f != slots)
            {
                return None;
            }
            found = Some(slots);
            unknowns.push(of);
            reported.push(held.iter().map(|&(m, e, _)| (m, e)).collect());
        }
        Some(BatchCells {
            slots: found?,
            unknowns,
            reported,
            work: Spare::default(),
        })
    }

    /// Whether the lanes of two attempts can be taken through the same calls
    /// and passes.
    fn shares_batch(&self, other: &RelaxJob) -> bool {
        let first = |j: &RelaxJob| !j.columns.requests.is_empty();
        let (Some(a), Some(b)) = (self.batch_cells(), other.batch_cells()) else {
            return false;
        };
        let (x, y) = (&self.run, &other.run);
        first(self)
            && first(other)
            && Arc::ptr_eq(&self.columns.lanes, &other.columns.lanes)
            && (x.maxiter, x.tol.to_bits()) == (y.maxiter, y.tol.to_bits())
            && a.slots == b.slots
            && (self.columns.lanes).share(&self.columns.requests[0], &other.columns.requests[0])
    }
}

/// What a lane is doing, and the values a pass leaves for the next, as rows
/// of its call ([`KeptCalls`]): first `UNKNOWN_ROWS` blocks of a row per
/// unknown, then a row per reported element, then single rows. A mask's row
/// is 0 or 1.
struct Rows<'r> {
    z: &'r mut [f64],
    l: &'r mut [f64],
    h: &'r mut [f64],
    phi_old: &'r mut [f64],
    a_old: &'r mut [f64],
    rate: &'r mut [f64],
    phi: &'r mut [f64],
    reported: &'r mut [f64],
    /// The lane's pass, from 1.
    k: &'r mut [f64],
    /// Whether the lane still takes passes.
    on: &'r mut [f64],
    /// Whether it waits for the observeds at its snapped iterate.
    snapped: &'r mut [f64],
    /// Of the pass being made: the lanes that step, those with a value that
    /// is not finite, and two of work.
    steps: &'r mut [f64],
    bad: &'r mut [f64],
    any: &'r mut [f64],
    all: &'r mut [f64],
    /// The lanes that took passes before this one.
    was: &'r mut [f64],
}

const UNKNOWN_ROWS: usize = 7;
const SINGLE_ROWS: usize = 8;
/// The place of [`Rows::on`], in rows from the end.
const ON: usize = 7;

fn row_count((n, m): (usize, usize)) -> usize {
    UNKNOWN_ROWS * n + m + SINGLE_ROWS
}

impl<'r> Rows<'r> {
    fn of(rows: &'r mut [f64], (n, m): (usize, usize), cap: usize) -> Self {
        let mut rest = rows;
        let mut next = |rows: usize| {
            let (a, b) = std::mem::take(&mut rest).split_at_mut(rows * cap);
            rest = b;
            a
        };
        Rows {
            z: next(n),
            l: next(n),
            h: next(n),
            phi_old: next(n),
            a_old: next(n),
            rate: next(n),
            phi: next(n),
            reported: next(m),
            k: next(1),
            on: next(1),
            snapped: next(1),
            steps: next(1),
            bad: next(1),
            any: next(1),
            all: next(1),
            was: next(1),
        }
    }
}

/// Whether lane `l` still takes passes, of a call's rows.
fn is_on(rows: &[f64], cap: usize, l: usize) -> bool {
    rows[rows.len() - ON * cap + l] != 0.0
}

fn turn_off(rows: &mut [f64], cap: usize, l: usize) {
    let at = rows.len() - ON * cap + l;
    rows[at] = 0.0;
}

fn mask(of: bool) -> f64 {
    f64::from(u8::from(of))
}

/// The rates and measures of the lanes whose ordinary evaluation is in `du`,
/// and their snaps: a lane that snaps waits for its evaluation there, the
/// others step.
fn rates(r: &mut Rows<'_>, s: &LaneSlots, du: &[f64], cap: usize) {
    for l in 0..cap {
        r.steps[l] = mask(r.on[l] != 0.0 && r.snapped[l] == 0.0);
        r.bad[l] = 0.0;
        r.any[l] = 0.0;
    }
    let (ordinary, bad) = (&r.steps[..cap], &mut r.bad[..cap]);
    for (u, &o) in s.residual.iter().enumerate() {
        let at = u * cap..(u + 1) * cap;
        let (z, lo, hi) = (&r.z[at.clone()], &r.l[at.clone()], &r.h[at.clone()]);
        let (rate, phi) = (&mut r.rate[at.clone()], &mut r.phi[at]);
        let g = &du[o * cap..][..cap];
        for l in 0..cap {
            // As the residual operator accumulates its rows.
            let g = 0.0 + g[l];
            // The rate: G, zero where it points out of the box at a bound.
            let out = ((z[l] <= lo[l]) & (g < 0.0)) | ((z[l] >= hi[l]) & (g > 0.0));
            let now = if out { 0.0 } else { g };
            rate[l] = if ordinary[l] != 0.0 { now } else { rate[l] };
        }
        match s.meas.get(u) {
            Some(&o) => {
                let m = &du[o * cap..][..cap];
                for l in 0..cap {
                    phi[l] = if ordinary[l] != 0.0 { m[l] } else { phi[l] };
                }
            }
            None => {
                for l in 0..cap {
                    phi[l] = if ordinary[l] != 0.0 { rate[l] } else { phi[l] };
                }
            }
        }
        for l in 0..cap {
            let fine = (rate[l].abs() < f64::INFINITY) & (phi[l].abs() < f64::INFINITY);
            bad[l] = if (ordinary[l] != 0.0) & !fine {
                1.0
            } else {
                bad[l]
            };
        }
    }
    for (u, &o) in s.reported.iter().enumerate() {
        let (to, from) = (&mut r.reported[u * cap..][..cap], &du[o * cap..][..cap]);
        for l in 0..cap {
            to[l] = if ordinary[l] != 0.0 { from[l] } else { to[l] };
        }
    }
    for (u, &o) in s.snap.iter().enumerate() {
        let at = u * cap..(u + 1) * cap;
        let (z, lo) = (&mut r.z[at.clone()], &r.l[at.clone()]);
        let (rate, phi) = (&mut r.rate[at.clone()], &mut r.phi[at]);
        let (snap, any) = (&du[o * cap..][..cap], &mut r.any[..cap]);
        for l in 0..cap {
            let hit = (ordinary[l] != 0.0) & (snap[l] != 0.0) & (z[l] > lo[l]);
            z[l] = if hit { lo[l] } else { z[l] };
            rate[l] = if hit { 0.0 } else { rate[l] };
            phi[l] = if hit { 0.0 } else { phi[l] };
            any[l] = if hit { 1.0 } else { any[l] };
        }
    }
    // The lanes that step: those that were at their snapped iterate, and the
    // others that did not snap now.
    for l in 0..cap {
        let (on, was, now) = (r.on[l] != 0.0, r.snapped[l] != 0.0, r.any[l] != 0.0);
        r.steps[l] = mask(on & (was | !now));
        r.snapped[l] = mask(on & !was & now);
    }
}

/// Ends the lanes of `steps` that are done and steps the others, with the
/// capacity and stop observeds in `du`. Returns whether a lane ended.
fn step(r: &mut Rows<'_>, s: &LaneSlots, du: &[f64], cap: usize, (tol, maxiter): (f64, usize)) {
    let steps = &mut r.steps[..cap];
    let (halt, met) = (&mut r.any[..cap], &mut r.all[..cap]);
    halt.fill(0.0);
    met.fill(1.0);
    for &o in &s.stop {
        let stop = &du[o * cap..][..cap];
        for l in 0..cap {
            halt[l] = if stop[l] != 0.0 { 1.0 } else { halt[l] };
        }
    }
    for phi in r.phi.chunks_exact(cap) {
        for l in 0..cap {
            met[l] = if phi[l].abs() <= tol { met[l] } else { 0.0 };
        }
    }
    for l in 0..cap {
        let ends = (steps[l] != 0.0) & ((halt[l] != 0.0) | (met[l] != 0.0));
        r.on[l] = if ends { 0.0 } else { r.on[l] };
        steps[l] = if ends { 0.0 } else { steps[l] };
    }
    let grows = &mut r.any[..cap];
    for (u, &o) in s.cap.iter().enumerate() {
        let at = u * cap..(u + 1) * cap;
        let (z, lo, hi) = (&mut r.z[at.clone()], &r.l[at.clone()], &r.h[at.clone()]);
        let (phi_old, a_old) = (&mut r.phi_old[at.clone()], &mut r.a_old[at.clone()]);
        let (rate, phi) = (&r.rate[at.clone()], &r.phi[at]);
        let c = &du[o * cap..][..cap];
        // The step fraction from the measure's last two values.
        let bar = &mut r.all[..cap];
        for l in 0..cap {
            let (ph, old) = (phi[l], phi_old[l]);
            let from = (r.k[l] > 1.0) & (ph * old > 0.0);
            let slope = (ph.abs() - old.abs()) / a_old[l];
            bar[l] = if from { slope } else { 0.0 };
        }
        // The exponential only where the measure falls and the lane steps.
        for l in 0..cap {
            grows[l] = if (bar[l] < 0.0) & (steps[l] != 0.0) {
                bar[l].max(-10.0).exp()
            } else {
                0.0
            };
        }
        for l in 0..cap {
            let size = phi[l].abs();
            let falls = (3.0 * grows[l] * size).min(0.9);
            let rises = size.min(0.5);
            let first = (size / 3.0).min(0.5);
            let other = if bar[l] > 0.0 { rises } else { first };
            let alpha = if bar[l] < 0.0 { falls } else { other };
            let fi = rate[l];
            let tau = c[l] / fi;
            let up = if tau == 0.0 { 0.0 } else { alpha * tau * fi };
            let tau_p = -c[l] / fi;
            let tau_d = -(z[l] - lo[l]) / fi;
            let least = tau_p.min(tau_d);
            let down = alpha * (if tau_p == 0.0 { tau_d } else { least }) * fi;
            let below = if fi < 0.0 { down } else { 0.0 };
            let by = if fi > 0.0 { up } else { below };
            let on = steps[l] != 0.0;
            r.bad[l] = if on & !by.is_finite() { 1.0 } else { r.bad[l] };
            let to = mid(lo[l], z[l] + by, hi[l]);
            z[l] = if on { to } else { z[l] };
            phi_old[l] = if on { phi[l] } else { phi_old[l] };
            a_old[l] = if on { alpha } else { a_old[l] };
        }
    }
    // A lane's pass number goes up after its step alone, and both the limit
    // and the test for a first pass read it. In [`RelaxRun`] a level has one
    // number, which also goes up only after the step: a block that waits
    // there for another's snapped evaluation uses up no pass by it. So a
    // block meets the limit at the same pass here.
    for (l, steps) in steps.iter().enumerate() {
        let on = *steps != 0.0;
        let last = on & (r.k[l] >= maxiter as f64);
        r.on[l] = if last { 0.0 } else { r.on[l] };
        r.k[l] = if on & !last { r.k[l] + 1.0 } else { r.k[l] };
    }
}

/// How a block's passes ended: its iterate and the reported elements are in
/// [`Work::values`].
#[derive(Clone, Copy, Debug, Default)]
struct End {
    k: usize,
    /// At the limit of passes.
    limit: bool,
}

/// The passes of a batch, with the lists of its [`Work`].
struct Batch<'a> {
    slots: &'a LaneSlots,
    calls: KeptCalls<'a>,
    of: &'a [(usize, usize)],
    ends: &'a mut [End],
    values: &'a mut [f64],
    failed: &'a mut [bool],
    limits: (f64, usize),
    left: usize,
}

impl Batch<'_> {
    /// Takes the lanes of a call through what is in its result, and writes
    /// the iterates of those that go on into its input.
    fn pass(&mut self, call: usize, first: bool) {
        let dims = self.slots.blocks();
        let CallParts {
            cap,
            entries,
            rows,
            u,
            du,
        } = self.calls.parts(call);
        let mut r = Rows::of(rows, dims, cap);
        if first {
            r.bad.fill(0.0);
        } else {
            rates(&mut r, self.slots, du, cap);
        }
        r.was.copy_from_slice(r.on);
        step(&mut r, self.slots, du, cap, self.limits);
        for (l, &e) in entries.iter().enumerate() {
            if r.was[l] == 0.0 {
                continue;
            }
            let job = self.of[e].0;
            if r.bad[l] != 0.0 {
                self.failed[job] = true;
            }
            if r.on[l] == 0.0 {
                self.left -= 1;
                self.ends[e] = End {
                    k: r.k[l] as usize,
                    limit: r.steps[l] != 0.0,
                };
                let to = &mut self.values[e * (dims.0 + dims.1)..][..dims.0 + dims.1];
                let from = (r.z.chunks_exact(cap)).chain(r.reported.chunks_exact(cap));
                to.iter_mut().zip(from).for_each(|(to, row)| *to = row[l]);
            }
        }
        for (z, &at) in r.z.chunks_exact(cap).zip(&self.slots.unknown) {
            u[at * cap..][..cap].copy_from_slice(z);
        }
    }

    /// Ends the lanes of the attempts that failed.
    fn drop_failed(&mut self) {
        if !self.failed.contains(&true) {
            return;
        }
        for c in 0..self.calls.len() {
            let CallParts {
                cap, entries, rows, ..
            } = self.calls.parts(c);
            for (l, &e) in entries.iter().enumerate() {
                if is_on(rows, cap, l) && self.failed[self.of[e].0] {
                    turn_off(rows, cap, l);
                    self.left -= 1;
                }
            }
        }
    }
}

/// What a batch fills again each time.
#[derive(Debug, Default)]
struct Work {
    /// The attempts of the batch, by their places among the jobs.
    jobs: Vec<usize>,
    /// Per entry its attempt, by its place in `jobs`, and its cell.
    of: Vec<(usize, usize)>,
    ends: Vec<End>,
    /// Per entry, its iterate and what it reports.
    values: Vec<f64>,
    begun: Vec<bool>,
    /// Per attempt, whether it met a value that is not finite.
    failed: Vec<bool>,
    last: Vec<Last>,
}

/// How an attempt's blocks ended, all of them.
#[derive(Clone, Copy, Debug)]
struct Last {
    /// The highest and the lowest pass a block ended at.
    most: usize,
    least: usize,
    limit: bool,
    /// The blocks in the passes begun here.
    blocks: u64,
}

/// Makes the passes of the attempts that share a batch with `jobs[first]`,
/// each from the evaluation it stopped at to its end. Marks those it leaves as
/// they were [`alone`](RelaxJob::alone): all where an evaluation fails, and an
/// attempt that met a value that is not finite, whose end is that of its
/// blocks in their order.
///
/// With `width`, the cells of all the solves of the batch, every call of every
/// pass is made for that many lanes, so that no shape depends on the values.
pub(super) fn relax_batch(jobs: &mut [&mut RelaxJob], first: usize, width: Option<usize>) {
    let slots = Arc::clone(&jobs[first].run.slots);
    let Some(cells) = jobs[first].batch_cells() else {
        jobs[first].alone = true;
        return;
    };
    let mut w = cells.work.take();
    w.jobs.clear();
    w.of.clear();
    for (j, job) in jobs.iter().enumerate().skip(first) {
        if job.waits() && (j == first || jobs[first].shares_batch(job)) {
            (w.of).extend(job.run.active.iter().map(|&c| (w.jobs.len(), c)));
            w.jobs.push(j);
        }
    }
    let made = make_passes(jobs, &slots, &mut w, width);
    for (j, &at) in w.jobs.iter().enumerate() {
        jobs[at].alone = made.is_none() || w.failed[j];
    }
    if made.is_some() {
        hand_back(jobs, &mut w);
    }
    let cells = slots.batch.get().and_then(Option::as_ref);
    cells.expect("the cells of the batch").work.give(w);
}

/// The passes of a batch, to `w.ends`, `w.values` and `w.failed`; `None`
/// where an evaluation fails.
fn make_passes(
    jobs: &[&mut RelaxJob],
    slots: &RelaxSlots,
    w: &mut Work,
    width: Option<usize>,
) -> Option<()> {
    let first = &jobs[w.jobs[0]];
    let cells = slots.batch.get().and_then(Option::as_ref)?;
    let dims = cells.slots.blocks();
    let Work {
        jobs: members,
        of,
        ends,
        values,
        begun,
        failed,
        ..
    } = w;
    let n = of.len();
    failed.clear();
    failed.resize(members.len(), false);
    ends.clear();
    ends.resize(n, End::default());
    values.clear();
    values.resize(n * (dims.0 + dims.1), 0.0);
    begun.clear();
    begun.resize(n, false);
    let request = |e: usize| {
        let (j, c): (usize, usize) = of[e];
        &jobs[members[j]].columns.requests[c]
    };
    let lanes: &CellLanes = &first.columns.lanes;
    let calls = (n > 0).then(|| lanes.keep(n, &request, width, row_count(dims)))??;
    let mut b = Batch {
        slots: &cells.slots,
        calls,
        of,
        ends,
        values,
        failed,
        limits: (first.run.tol, first.run.maxiter),
        left: n,
    };
    for c in 0..b.calls.len() {
        // The blocks beside one that snapped in the pass the attempt stopped
        // in step from the evaluation it has.
        if load(&mut b, c, jobs, members, begun) {
            b.pass(c, true);
        }
    }
    b.drop_failed();
    while b.left > 0 {
        crate::profile::round(b.left);
        for c in 0..b.calls.len() {
            let CallParts { cap, rows, .. } = b.calls.parts(c);
            let read = (0..cap).filter(|&l| is_on(rows, cap, l)).count();
            if read > 0 || width.is_some() {
                b.calls.evaluate(c, read)?;
                b.pass(c, false);
            }
        }
        b.drop_failed();
        if width.is_none() && b.left > 0 {
            b.calls.shrink(b.left, is_on, turn_off);
        }
    }
    Some(())
}

/// Gives the attempts whose passes the batch made their ends.
fn hand_back(jobs: &mut [&mut RelaxJob], w: &mut Work) {
    w.last.clear();
    w.last.resize(
        w.jobs.len(),
        Last {
            most: 0,
            least: usize::MAX,
            limit: false,
            blocks: 0,
        },
    );
    let per = w.values.len() / w.of.len();
    for ((&(j, cell), end), values) in w.of.iter().zip(&w.ends).zip(w.values.chunks_exact(per)) {
        if w.failed[j] {
            continue;
        }
        let run = &mut jobs[w.jobs[j]].run;
        let last = &mut w.last[j];
        last.most = last.most.max(end.k);
        last.least = last.least.min(end.k);
        last.limit |= end.limit;
        last.blocks += (end.k - run.k) as u64;
        let slots = Arc::clone(&run.slots);
        let cells = (slots.batch.get().and_then(Option::as_ref)).expect("jobs of a batch");
        let (z, reported) = values.split_at(cells.slots.unknown.len());
        for (&i, &z) in cells.unknowns[cell].iter().zip(z) {
            run.z[i] = z;
        }
        if !reported.is_empty() {
            let vals = run.vals.writable();
            for (&(k, at), &v) in cells.reported[cell].iter().zip(reported) {
                vals[k][at] = v;
            }
        }
    }
    for ((&at, last), _) in (w.jobs.iter().zip(&w.last).zip(&w.failed)).filter(|(_, &f)| !f) {
        let run = &mut jobs[at].run;
        // An evaluation after the first was at every cell.
        run.whole |= run.active.len() == run.slots.n_cells && last.least > run.k;
        run.passes.0 += (last.most - run.k) as u64;
        run.passes.1 += last.blocks;
        run.k = last.most;
        jobs[at].next = RelaxNext::Done(if last.limit {
            RelaxEnd::Passes
        } else {
            RelaxEnd::Stopped
        });
    }
}

/// Gives the lanes of a call what their blocks' runs hold. Returns whether a
/// lane steps before the first evaluation, its observeds then being where a
/// call would write them.
fn load(
    b: &mut Batch<'_>,
    call: usize,
    jobs: &[&mut RelaxJob],
    members: &[usize],
    begun: &mut [bool],
) -> bool {
    let (slots, of) = (b.slots, b.of);
    let dims = slots.blocks();
    let CallParts {
        cap,
        entries,
        rows,
        u: column,
        du,
    } = b.calls.parts(call);
    let r = Rows::of(rows, dims, cap);
    let mut steps = false;
    for (l, &e) in entries.iter().enumerate() {
        let (j, cell) = of[e];
        let job = &jobs[members[j]];
        let run = &job.run;
        let cells = job.batch_cells().expect("jobs of a batch");
        let all = [
            (&mut *r.z, &run.z),
            (&mut *r.l, &run.l),
            (&mut *r.h, &run.h),
            (&mut *r.phi_old, &run.phi_old),
            (&mut *r.a_old, &run.a_old),
            (&mut *r.rate, &run.rate),
            (&mut *r.phi, &run.phi),
        ];
        for (to, from) in all {
            for (u, &i) in cells.unknowns[cell].iter().enumerate() {
                to[u * cap + l] = from[i];
            }
        }
        // The requests hold the iterate their cells were last evaluated at.
        for (u, &at) in slots.unknown.iter().enumerate() {
            column[at * cap + l] = r.z[u * cap + l];
        }
        for (u, &(k, at)) in cells.reported[cell].iter().enumerate() {
            r.reported[u * cap + l] = run.vals[k][at];
        }
        r.k[l] = run.k as f64;
        // A spare lane repeats another and takes no passes.
        let on = !std::mem::replace(&mut begun[e], true);
        r.on[l] = mask(on);
        let pass = job.next == RelaxNext::Evaluate { snapped: true };
        r.snapped[l] = mask(on && pass && run.in_snapped[cell]);
        r.steps[l] = mask(on && pass && !run.in_snapped[cell]);
        if r.steps[l] != 0.0 {
            steps = true;
            let s = &run.slots;
            for (slots, of) in [(&slots.cap, &s.cap), (&slots.stop, &s.stop)] {
                for (&o, &i) in slots.iter().zip(&cells.unknowns[cell]) {
                    let (k, at) = of[i].expect("every unknown has one or none");
                    du[o * cap + l] = run.vals[k][at];
                }
            }
        }
    }
    steps
}

#[cfg(test)]
mod tests {
    use super::super::{RelaxRun, Values};
    use super::*;
    use std::sync::OnceLock;

    /// Lanes taken through their passes together have the bits, the passes
    /// and the ends of [`RelaxRun`] for each alone: through snaps, which make
    /// a lane wait for an evaluation while others step, values that are not
    /// finite and the limit of passes.
    #[test]
    fn lanes_take_the_passes_of_each_block_alone() {
        const N: usize = 5;
        const CAP: usize = 24;
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (mut snaps, mut ends) = (0, [0; 3]);
        for case in 0..80u64 {
            let mut x = case * 7919 + 1;
            let mut next = || {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (x >> 33) as f64 / (1u64 << 31) as f64
            };
            let measured = case % 2 == 0;
            let row = |k: usize| (0..N).map(|u| k * N + u).collect::<Vec<_>>();
            let slots = LaneSlots {
                unknown: row(0),
                residual: row(0),
                cap: row(1),
                meas: if measured { row(2) } else { Vec::new() },
                snap: row(3),
                stop: row(4),
                reported: vec![5 * N],
            };
            let at = |k: usize| (0..N).map(|i| Some((k, i))).collect::<Vec<_>>();
            let of = Arc::new(RelaxSlots {
                reported: vec![4],
                one_block_per_cell: true,
                cap: at(0),
                meas: if measured { at(1) } else { vec![None; N] },
                snap: at(2),
                stop: at(3),
                blocks: vec![(0..N).collect()].into(),
                cell_of: vec![0; N],
                of: vec![0; N],
                n_cells: 1,
                read: OnceLock::new(),
                batch: OnceLock::new(),
            });
            let (tol, maxiter) = (0.05, if case % 4 == 3 { 6 } else { 40 });
            let mut runs: Vec<(RelaxRun, RelaxNext)> = (0..CAP)
                .map(|_| {
                    let mut run = RelaxRun {
                        k: 1,
                        maxiter,
                        tol,
                        l: vec![0.0; N],
                        h: vec![2.0; N],
                        slots: Arc::clone(&of),
                        z: (0..N).map(|_| next()).collect(),
                        g: vec![0.0; N],
                        z_start: vec![0.0; N],
                        rate: vec![0.0; N],
                        phi: vec![0.0; N],
                        stopped: vec![false],
                        running: vec![0],
                        on: (0..N).collect(),
                        phi_old: vec![0.0; N],
                        a_old: vec![0.0; N],
                        ..Default::default()
                    };
                    run.init_active();
                    (run, RelaxNext::Evaluate { snapped: false })
                })
                .collect();
            let dims = slots.blocks();
            let mut rows = vec![0.0; row_count(dims) * CAP];
            {
                let r = Rows::of(&mut rows, dims, CAP);
                r.h.fill(2.0);
                r.k.fill(1.0);
                r.on.fill(1.0);
                for (l, (run, _)) in runs.iter().enumerate() {
                    (0..N).for_each(|u| r.z[u * CAP + l] = run.z[u]);
                }
            }
            let mut du = vec![0.0; (5 * N + 1) * CAP];
            for turn in 0.. {
                let mut r = Rows::of(&mut rows, dims, CAP);
                if r.on.iter().all(|&on| on == 0.0) {
                    break;
                }
                let shrink = 0.8f64.powi(turn);
                for (e, du) in du.as_chunks_mut::<CAP>().0.iter_mut().enumerate() {
                    for d in du {
                        let v = next();
                        *d = match e / N {
                            0 | 2 => (2.0 * v - 1.0) * shrink,
                            3 | 4 => f64::from(v < 0.02),
                            _ => v,
                        };
                    }
                }
                if case % 10 == 9 && turn == 3 {
                    du[(case as usize % N) * CAP + 7] = f64::NAN;
                }
                let was = r.on.to_vec();
                rates(&mut r, &slots, &du, CAP);
                step(&mut r, &slots, &du, CAP, (tol, maxiter));
                for (l, (run, state)) in runs.iter_mut().enumerate() {
                    if was[l] == 0.0 {
                        continue;
                    }
                    let RelaxNext::Evaluate { snapped } = *state else {
                        panic!("case {case} lane {l}: the run has ended");
                    };
                    let value = |k: usize, u: usize| du[(k * N + u) * CAP + l];
                    let lists = |k: usize| (0..N).map(|u| value(k, u)).collect::<Vec<_>>();
                    let mut vals: Vec<Vec<f64>> = (1..5).map(lists).collect();
                    vals.push(vec![value(5, 0)]);
                    if snapped {
                        run.snapped_vals = Values::from(vals);
                    } else {
                        run.vals = Values::from(vals);
                        run.g = (0..N).map(|u| 0.0 + value(0, u)).collect();
                    }
                    *state = run.evaluated(snapped);
                    let bad = *state == RelaxNext::Done(RelaxEnd::NotFinite);
                    assert_eq!(r.bad[l] != 0.0, bad, "case {case} lane {l} turn {turn}");
                    if bad {
                        ends[0] += 1;
                        r.on[l] = 0.0;
                        continue;
                    }
                    let z: Vec<f64> = (0..N).map(|u| r.z[u * CAP + l]).collect();
                    assert_eq!(bits(&z), bits(&run.z), "case {case} lane {l} turn {turn}");
                    assert_eq!(r.k[l] as usize, run.k, "case {case} lane {l}");
                    assert_eq!(r.reported[l].to_bits(), run.vals[4][0].to_bits());
                    match *state {
                        RelaxNext::Evaluate { snapped } => {
                            snaps += usize::from(snapped);
                            assert_eq!((r.on[l], r.snapped[l]), (1.0, mask(snapped)));
                        }
                        RelaxNext::Done(end) => {
                            assert_eq!(r.on[l], 0.0, "case {case} lane {l}");
                            let limit = end == RelaxEnd::Passes;
                            assert_eq!(r.steps[l] != 0.0, limit, "case {case} lane {l}");
                            ends[1 + usize::from(limit)] += 1;
                        }
                    }
                }
            }
        }
        assert!(snaps > 0 && ends.iter().all(|&n| n > 0), "{snaps} {ends:?}");
    }
}
