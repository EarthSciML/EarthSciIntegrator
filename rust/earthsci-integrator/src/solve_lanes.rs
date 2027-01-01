//! The solves of several lanes at one node, taken together: each solve stops
//! where it needs a document evaluated, and the evaluations the lanes wait
//! for share calls ([`run_lanes`]). What a method does with a result is its
//! own code ([`LaneRun`]), the code that makes the solve of one lane.

use crate::lanes::{emptied, shared_call_fault, CellLanes, LaneColumn, Request};
use std::sync::Arc;

/// A solve's evaluations of one of its documents: per cell of the solve, the
/// request whose column holds everything the document reads there.
pub(crate) struct LaneRequests {
    pub(crate) lanes: Arc<CellLanes>,
    pub(crate) requests: Vec<Request>,
}

/// A lane's solve that stops at each evaluation it needs and goes on from
/// its result.
pub(crate) trait LaneRun {
    /// How many documents the method evaluates (a residual; a residual and
    /// its Jacobian). In a turn they are served in this order, so that a run
    /// that needs the second after the first has both in one turn.
    const DOCUMENTS: usize;
    /// What a failed shared call is reported as having evaluated.
    const WHAT: &'static str;

    /// The run's requests to document `doc`, taken once, before the first
    /// turn; `None` where the run never evaluates it.
    fn requests(&mut self, doc: usize) -> Option<LaneRequests>;

    /// The document the run waits for; `None` when it has ended or failed.
    fn waits_for(&self) -> Option<usize>;

    /// Writes the iterate into the requests of the cells the run needs the
    /// document at, and gives those cells, in order.
    fn post(&mut self, requests: &mut [Request], cell: &mut dyn FnMut(usize));

    /// The document's column at `cell`, one of those posted.
    fn take(&mut self, cell: usize, column: LaneColumn<'_>);

    /// Goes on, with every posted cell taken, to the next evaluation or to
    /// its end.
    fn go_on(&mut self);

    /// An evaluation of the run failed, and it waits for nothing more: in a
    /// call of its own too (`None`), so that the lane's node run alone fails
    /// or recovers as it does without lanes; or only in the shared call,
    /// which is reported with the text given.
    fn fail(&mut self, shared: Option<String>);
}

/// The runs whose evaluations of one document share calls.
struct Group {
    lanes: Arc<CellLanes>,
    runs: Vec<usize>,
    /// Per run, its request at each of its cells.
    requests: Vec<Vec<Request>>,
}

/// The runs grouped by who can share a call of document `doc`
/// ([`CellLanes::share`]). Nothing of what decides it changes while a solve
/// runs.
fn groups<R: LaneRun>(runs: &mut [&mut R], doc: usize) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for (j, run) in runs.iter_mut().enumerate() {
        let Some(LaneRequests { lanes, requests }) = run.requests(doc) else {
            continue;
        };
        let same = |g: &Group| match (g.requests[0].first(), requests.first()) {
            (Some(x), Some(y)) => Arc::ptr_eq(&g.lanes, &lanes) && lanes.share(x, y),
            _ => false,
        };
        match groups.iter_mut().find(|g| same(g)) {
            Some(g) => {
                g.runs.push(j);
                g.requests.push(requests);
            }
            None => groups.push(Group {
                lanes,
                runs: vec![j],
                requests: vec![requests],
            }),
        }
    }
    groups
}

/// Takes the solves of several lanes from the evaluation each stopped at to
/// its end. In every turn, for each document in order, the runs that wait
/// for it post their evaluations, those that can share a call are served
/// together, whichever lane and iteration they belong to, and each run goes
/// on by itself. Its values are those of the solve made alone, bit for bit: a
/// lane's column of a call is the cell program's at its cell
/// (spec/partitioning.md §3.1 rule 4).
///
/// With `batch`, the cells of all the solves of the batch, a call is that wide
/// in every turn, the results of those not posted not read: that is the
/// meaning, and the calls of the posted cells alone leave work out. The caller
/// counts the solves that never stopped or have ended too, so that no width
/// depends on the values.
pub(crate) fn run_lanes<R: LaneRun>(runs: &mut [&mut R], batch: Option<usize>) {
    let mut docs: Vec<Vec<Group>> = (0..R::DOCUMENTS).map(|doc| groups(runs, doc)).collect();
    // The evaluations of a call: the run, by its place in the group, and
    // the cell.
    let mut posted: Vec<(usize, usize)> = Vec::new();
    let mut waiting: Vec<usize> = Vec::new();
    let mut memory: Vec<usize> = Vec::new();
    loop {
        let mut ended = true;
        for (doc, groups) in docs.iter_mut().enumerate() {
            for g in groups {
                posted.clear();
                waiting.clear();
                for (n, &j) in g.runs.iter().enumerate() {
                    if runs[j].waits_for() == Some(doc) {
                        waiting.push(j);
                        runs[j].post(&mut g.requests[n], &mut |cell| posted.push((n, cell)));
                    }
                }
                if waiting.is_empty() {
                    continue;
                }
                ended = false;
                crate::profile::round(waiting.len());
                let mut calls: Vec<&Request> = emptied(memory);
                calls.extend(posted.iter().map(|&(n, c)| &g.requests[n][c]));
                if let (Some(width), Some(&first)) = (batch, calls.first()) {
                    debug_assert!(posted.len() <= width);
                    calls.resize(width, first);
                }
                (g.lanes).eval_strict(&calls, posted.len(), &mut |e, column| {
                    let (n, cell) = posted[e];
                    let run = &mut *runs[g.runs[n]];
                    match column {
                        Ok(column) => run.take(cell, column),
                        Err(f) => run.fail((!f.alone).then(|| shared_call_fault(R::WHAT, &f.text))),
                    }
                });
                memory = emptied(calls);
                for &j in &waiting {
                    // One that has failed waits for nothing.
                    if runs[j].waits_for() == Some(doc) {
                        runs[j].go_on();
                    }
                }
            }
        }
        if ended {
            return;
        }
    }
}
