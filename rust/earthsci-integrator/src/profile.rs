//! The run profile (spec/profile.md, D247): counts and wall times by
//! schedule node, derived document, solve, leaf and grouped subcycle, in the
//! format the Julia runtime writes too.
//!
//! The profile is off unless switched on, with [`set_enabled`] or, outside
//! WebAssembly, the environment variable `ESI_PROFILE`; while it is off,
//! every hook is one relaxed atomic load. With `ESI_PROFILE` set the table is printed to
//! standard error when the process exits, and with `ESI_PROFILE_JSON` the
//! machine-readable report is written to that file too. It counts the work
//! of forward runs only.
//!
//! Times need a clock. On `wasm32` there is none unless the host gives one
//! ([`set_clock`]); the report then holds the counts and no times. Counting
//! changes nothing a run computes.

use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

/// The format's version (spec/profile.md §2).
pub(crate) const FORMAT_VERSION: u64 = 1;

/// 0: not decided yet (the environment is read on first use), 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the profile is on.
#[inline]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_from_environment(),
    }
}

#[cold]
fn init_from_environment() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    let on = std::env::var_os("ESI_PROFILE").is_some();
    #[cfg(target_arch = "wasm32")]
    let on = false;
    if STATE
        .compare_exchange(
            0,
            if on { 2 } else { 1 },
            Ordering::Relaxed,
            Ordering::Relaxed,
        )
        .is_ok()
        && on
    {
        #[cfg(not(target_arch = "wasm32"))]
        print_at_exit();
    }
    STATE.load(Ordering::Relaxed) == 2
}

/// The forward runs in progress: work outside them (loading a plan, its
/// initial state) is not counted.
static RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether work is counted now: the profile is on and a forward run is in
/// progress.
#[inline]
pub(crate) fn active() -> bool {
    enabled() && RUNS.load(Ordering::Relaxed) > 0
}

/// Switches the profile on or off. What was counted is kept; see [`reset`].
pub fn set_enabled(on: bool) {
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Forgets everything counted so far.
pub fn reset() {
    *table() = Table::default();
}

static CLOCK: OnceLock<fn() -> f64> = OnceLock::new();

/// Gives the profile a clock, in seconds from any fixed origin: the host's
/// on `wasm32`, which has none of its own. Elsewhere the profile uses the
/// monotonic clock and this replaces it. Only the first call counts.
pub fn set_clock(clock: fn() -> f64) {
    let _ = CLOCK.set(clock);
}

/// Now, in seconds, when there is a clock.
fn now() -> Option<f64> {
    if let Some(c) = CLOCK.get() {
        return Some(c());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
        Some(
            ORIGIN
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs_f64(),
        )
    }
    #[cfg(target_arch = "wasm32")]
    None
}

/// Where a document was evaluated (spec/profile.md §3.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum At {
    /// Over the whole domain.
    Domain,
    /// At some cells, with a cell program.
    Cells,
    /// For a batch of lanes, with a lane program.
    Lanes,
    /// Building the lane programs (once per document and cell sets).
    LaneBuild,
}

impl At {
    fn name(self) -> &'static str {
        match self {
            At::Domain => "domain",
            At::Cells => "cells",
            At::Lanes => "lanes",
            At::LaneBuild => "lane build",
        }
    }
}

/// A counter of a leaf, solve or grouped subcycle (spec/profile.md §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Counter {
    /// Leaf: accepted steps.
    Steps,
    /// Leaf: rejected steps.
    Rejected,
    /// Leaf or solve: Jacobians formed.
    Jacobians,
    /// Leaf: Jacobians taken from a kept one instead of formed (D219).
    JacobianReuses,
    /// Leaf or solve: matrices factored.
    Factorizations,
    /// Solve: attempts (the first and each recovery).
    Attempts,
    /// Solve: passes (relax) or iterations (Newton, Picard, PTC).
    Iterations,
    /// Solve: blocks still iterating, summed over the passes.
    BlocksIterated,
    /// Solve: evaluations for the start values and bounds.
    StartEvaluations,
    /// Solve: evaluations for the reported (`last_pass`) observeds.
    ObservedEvaluations,
    /// Grouped subcycle: lock-step rounds.
    Rounds,
    /// Grouped subcycle: lanes served, summed over the rounds.
    RoundLanes,
}

impl Counter {
    const ALL: [Counter; 12] = [
        Counter::Steps,
        Counter::Rejected,
        Counter::Jacobians,
        Counter::JacobianReuses,
        Counter::Factorizations,
        Counter::Attempts,
        Counter::Iterations,
        Counter::BlocksIterated,
        Counter::StartEvaluations,
        Counter::ObservedEvaluations,
        Counter::Rounds,
        Counter::RoundLanes,
    ];
}

/// What the profile holds of one schedule node.
#[derive(Debug, Default, Clone)]
struct NodeStats {
    invocations: u64,
    seconds: f64,
    counters: [u64; Counter::ALL.len()],
    /// A grouped subcycle's groups: accepted substeps, rejected trials and
    /// trials, by group.
    groups: Vec<[u64; 3]>,
}

#[derive(Debug, Default, Clone, Copy)]
struct DocStats {
    evaluations: u64,
    served: u64,
    seconds: f64,
}

#[derive(Debug, Default)]
struct Table {
    /// The nodes, in the schedule's order: id, path, kind.
    order: Vec<(String, String, String)>,
    known: HashMap<String, usize>,
    nodes: HashMap<String, NodeStats>,
    documents: HashMap<String, [DocStats; 4]>,
    runs: u64,
    xla_step_runs: u64,
    macro_steps: u64,
    run_seconds: f64,
    /// Lock-step rounds not yet given to their grouped subcycle.
    pending_rounds: (u64, u64),
    /// Per group, rejections and trials not yet given to their grouped
    /// subcycle.
    pending_groups: Vec<[u64; 2]>,
}

fn table() -> std::sync::MutexGuard<'static, Table> {
    static T: OnceLock<Mutex<Table>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(Table::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Registers the schedule's nodes, `(id, path, kind)` in the schedule's
/// order, so that the report names each by its path and lists the nodes
/// never invoked. Registering the same nodes again changes nothing.
pub(crate) fn register_nodes(nodes: Vec<(String, String, String)>) {
    let mut t = table();
    for (id, path, kind) in nodes {
        if !t.known.contains_key(&id) {
            let k = t.order.len();
            t.known.insert(id.clone(), k);
            t.order.push((id, path, kind));
        }
    }
}

/// Times one invocation of a schedule node; the time is added when it is
/// dropped. `None` when the profile is off.
pub(crate) fn node(id: &str) -> Option<Span<'_>> {
    if !enabled() {
        return None;
    }
    let mut t = table();
    if !t.nodes.contains_key(id) {
        t.nodes.insert(id.to_string(), NodeStats::default());
    }
    t.nodes.get_mut(id).expect("inserted").invocations += 1;
    drop(t);
    Some(Span {
        what: SpanOf::Node(id),
        start: now(),
    })
}

/// Counts one invocation of a schedule node that is not timed on its own:
/// a leaf run as a lane of a lock-step batch (D232).
pub(crate) fn invoked(id: &str) {
    if !enabled() {
        return;
    }
    let mut t = table();
    if !t.nodes.contains_key(id) {
        t.nodes.insert(id.to_string(), NodeStats::default());
    }
    t.nodes.get_mut(id).expect("inserted").invocations += 1;
}

/// Times one forward run. A lowered run contributes only to the run totals.
pub(crate) fn run(lowered: bool) -> Option<Span<'static>> {
    if !enabled() {
        return None;
    }
    let mut t = table();
    t.runs += 1;
    t.xla_step_runs += u64::from(lowered);
    drop(t);
    if !lowered {
        RUNS.fetch_add(1, Ordering::Relaxed);
    }
    Some(Span {
        what: SpanOf::Run { lowered },
        start: now(),
    })
}

/// Counts `n` macro steps.
pub(crate) fn macro_steps(n: usize) {
    if enabled() {
        table().macro_steps += n as u64;
    }
}

enum SpanOf<'a> {
    Node(&'a str),
    Run { lowered: bool },
}

/// A timed span (see [`node`], [`run`]).
pub(crate) struct Span<'a> {
    what: SpanOf<'a>,
    start: Option<f64>,
}

impl Drop for Span<'_> {
    fn drop(&mut self) {
        if let SpanOf::Run { lowered: false } = self.what {
            RUNS.fetch_sub(1, Ordering::Relaxed);
        }
        let Some(dt) = self.start.and_then(|s| now().map(|n| n - s)) else {
            return;
        };
        let mut t = table();
        match self.what {
            SpanOf::Node(id) => {
                if let Some(s) = t.nodes.get_mut(id) {
                    s.seconds += dt;
                }
            }
            SpanOf::Run { .. } => t.run_seconds += dt,
        }
    }
}

/// `f`, counted and timed as an evaluation of the document `name` at `at`
/// serving `served` cells or lanes (0 over the whole domain).
#[inline]
pub(crate) fn document<R>(name: &str, at: At, served: usize, f: impl FnOnce() -> R) -> R {
    timed_document(name, at, f, |_| served)
}

/// Counts and times every lane evaluation, including calls that produce no output.
#[inline]
pub(crate) fn lane_document<R, E>(
    name: &str,
    lanes: usize,
    f: impl FnOnce() -> Result<R, E>,
) -> Result<R, E> {
    timed_document(name, At::Lanes, f, |r| if r.is_ok() { lanes } else { 0 })
}

#[inline]
fn timed_document<R>(
    name: &str,
    at: At,
    f: impl FnOnce() -> R,
    served: impl FnOnce(&R) -> usize,
) -> R {
    if !active() {
        return f();
    }
    let start = now();
    let r = f();
    let dt = start.and_then(|s| now().map(|n| n - s)).unwrap_or(0.0);
    let mut t = table();
    if !t.documents.contains_key(name) {
        t.documents.insert(name.to_string(), Default::default());
    }
    let d = &mut t.documents.get_mut(name).expect("inserted")[at as usize];
    d.evaluations += 1;
    d.served += served(&r) as u64;
    d.seconds += dt;
    r
}

/// Adds `n` to the counter `c` of the node `id`.
#[inline]
pub(crate) fn count(id: &str, c: Counter, n: u64) {
    if !active() {
        return;
    }
    let mut t = table();
    if !t.nodes.contains_key(id) {
        t.nodes.insert(id.to_string(), NodeStats::default());
    }
    t.nodes.get_mut(id).expect("inserted").counters[c as usize] += n;
}

/// Counts a trial of group `g` of the grouped subcycle that ends next
/// ([`take_groups`]) when `rejected` is false, and its rejection when it
/// is true.
pub(crate) fn group_trial(g: usize, rejected: bool) {
    if !enabled() {
        return;
    }
    let mut t = table();
    if t.pending_groups.len() <= g {
        t.pending_groups.resize(g + 1, [0; 2]);
    }
    t.pending_groups[g][usize::from(!rejected)] += 1;
}

/// Gives the grouped subcycle `id` its groups' accepted substeps `accepted`
/// and the trials and rejections counted since the last call.
pub(crate) fn take_groups(id: &str, accepted: &[usize]) {
    if !enabled() {
        return;
    }
    let mut t = table();
    let pending = std::mem::take(&mut t.pending_groups);
    let s = t.nodes.entry(id.to_string()).or_default();
    let n = accepted.len().max(pending.len());
    if s.groups.len() < n {
        s.groups.resize(n, [0; 3]);
    }
    for (g, e) in s.groups.iter_mut().enumerate() {
        e[0] += accepted.get(g).copied().unwrap_or(0) as u64;
        if let Some(&[rejected, trials]) = pending.get(g) {
            e[1] += rejected;
            e[2] += trials;
        }
    }
}

/// Counts one lock-step round of `lanes` lanes, given to the grouped
/// subcycle that ends next ([`take_rounds`]).
pub(crate) fn round(lanes: usize) {
    if !enabled() {
        return;
    }
    let mut t = table();
    t.pending_rounds.0 += 1;
    t.pending_rounds.1 += lanes as u64;
}

/// Gives the lock-step rounds counted since the last call to the grouped
/// subcycle `id`.
pub(crate) fn take_rounds(id: &str) {
    if !enabled() {
        return;
    }
    let mut t = table();
    let (r, l) = std::mem::take(&mut t.pending_rounds);
    let s = t.nodes.entry(id.to_string()).or_default();
    s.counters[Counter::Rounds as usize] += r;
    s.counters[Counter::RoundLanes as usize] += l;
}

thread_local! {
    /// The solve node whose solve runs on this thread, innermost last.
    static SOLVES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Makes `id` the solve the counters of [`solve_count`] go to on this
/// thread, until the guard is dropped. `None` when the profile is off.
pub(crate) fn solve(id: &str) -> Option<SolveGuard> {
    if !active() {
        return None;
    }
    SOLVES.with(|s| s.borrow_mut().push(id.to_string()));
    Some(SolveGuard)
}

pub(crate) struct SolveGuard;

impl Drop for SolveGuard {
    fn drop(&mut self) {
        SOLVES.with(|s| s.borrow_mut().pop());
    }
}

/// Adds `n` to the counter `c` of the solve running on this thread.
#[inline]
pub(crate) fn solve_count(c: Counter, n: u64) {
    if !active() {
        return;
    }
    SOLVES.with(|s| {
        if let Some(id) = s.borrow().last() {
            count(id, c, n);
        }
    });
}

/// The report of what was counted (spec/profile.md §2), as JSON.
pub fn report() -> Value {
    let t = table();
    let clock = now().is_some();
    let secs = |x: f64| if clock { json!(x) } else { Value::Null };
    let zero = NodeStats::default();
    let stats = |id: &str| t.nodes.get(id).unwrap_or(&zero);
    // Nodes invoked but not registered (none in a run of a schedule) come
    // after the registered ones, by id.
    let mut order = t.order.clone();
    let mut extra: Vec<&String> = t
        .nodes
        .keys()
        .filter(|k| !t.known.contains_key(*k))
        .collect();
    extra.sort();
    order.extend(
        extra
            .into_iter()
            .map(|id| (id.clone(), id.clone(), String::new())),
    );
    // The time of a node's children, a child that was not invoked (whose
    // parent runs its children itself) counting its own children's.
    fn children_seconds(
        order: &[(String, String, String)],
        stats: &dyn Fn(&str) -> f64,
        invoked: &dyn Fn(&str) -> bool,
        path: &str,
    ) -> f64 {
        order
            .iter()
            .filter(|(_, p, _)| {
                p.strip_prefix(path)
                    .and_then(|r| r.strip_prefix('/'))
                    .is_some_and(|r| !r.contains('/'))
            })
            .map(|(id, p, _)| {
                if invoked(id) {
                    stats(id)
                } else {
                    children_seconds(order, stats, invoked, p)
                }
            })
            .sum()
    }
    let seconds_of = |id: &str| stats(id).seconds;
    let invoked = |id: &str| stats(id).invocations > 0;
    let mut nodes = Vec::new();
    let mut leaves = Vec::new();
    let mut solves = Vec::new();
    let mut subcycles = Vec::new();
    for (id, path, kind) in &order {
        let s = stats(id);
        nodes.push(json!({
            "path": path,
            "kind": kind,
            "invocations": s.invocations,
            "seconds": secs(s.seconds),
            "self_seconds": secs(if s.invocations > 0 {
                s.seconds - children_seconds(&order, &seconds_of, &invoked, path)
            } else {
                0.0
            }),
        }));
        let c = |k: Counter| s.counters[k as usize];
        let has_solve = [
            Counter::Attempts,
            Counter::Iterations,
            Counter::StartEvaluations,
        ]
        .iter()
        .any(|&k| c(k) > 0);
        if kind == "leaf" {
            leaves.push(json!({
                "path": path,
                "invocations": s.invocations,
                "steps": c(Counter::Steps),
                "rejected": c(Counter::Rejected),
                "jacobians": c(Counter::Jacobians),
                "jacobian_reuses": c(Counter::JacobianReuses),
                "factorizations": c(Counter::Factorizations),
            }));
        }
        if kind == "solve" || has_solve {
            solves.push(json!({
                "path": path,
                "invocations": s.invocations,
                "attempts": c(Counter::Attempts),
                "iterations": c(Counter::Iterations),
                "blocks_iterated": c(Counter::BlocksIterated),
                "jacobians": if kind == "solve" { c(Counter::Jacobians) } else { 0 },
                "factorizations": if kind == "solve" { c(Counter::Factorizations) } else { 0 },
                "start_evaluations": c(Counter::StartEvaluations),
                "observed_evaluations": c(Counter::ObservedEvaluations),
            }));
        }
        if kind == "subcycle" && !s.groups.is_empty() {
            let col = |k: usize| -> Vec<u64> { s.groups.iter().map(|g| g[k]).collect() };
            let (acc, rej, tri) = (col(0), col(1), col(2));
            subcycles.push(json!({
                "path": path,
                "invocations": s.invocations,
                "groups": s.groups.len(),
                "substeps": acc.iter().sum::<u64>(),
                "rejected": rej.iter().sum::<u64>(),
                "trials": tri.iter().sum::<u64>(),
                "rounds": c(Counter::Rounds),
                "round_lanes": c(Counter::RoundLanes),
                "substeps_by_group": acc,
                "rejected_by_group": rej,
                "trials_by_group": tri,
            }));
        }
    }
    let mut docs: Vec<(&String, &[DocStats; 4])> = t.documents.iter().collect();
    docs.sort_by(|a, b| a.0.cmp(b.0));
    let mut documents = Vec::new();
    for (name, by_at) in docs {
        for at in [At::Domain, At::Cells, At::Lanes, At::LaneBuild] {
            let d = by_at[at as usize];
            if d.evaluations == 0 {
                continue;
            }
            documents.push(json!({
                "document": name,
                "at": at.name(),
                "evaluations": d.evaluations,
                "served": d.served,
                "seconds": secs(d.seconds),
            }));
        }
    }
    let mut run = Map::new();
    run.insert("runs".into(), json!(t.runs));
    run.insert("macro_steps".into(), json!(t.macro_steps));
    run.insert("seconds".into(), secs(t.run_seconds));
    run.insert("allocated_bytes".into(), Value::Null);
    if t.xla_step_runs > 0 {
        run.insert("xla_step_runs".into(), json!(t.xla_step_runs));
    }
    json!({
        "format": "earthsci-integrator profile",
        "version": FORMAT_VERSION,
        "runtime": "rust",
        "clock": clock,
        "run": run,
        "nodes": nodes,
        "leaves": leaves,
        "solves": solves,
        "subcycles": subcycles,
        "documents": documents,
    })
}

/// The report as the printed table (spec/profile.md §4).
pub fn table_text() -> String {
    format_table(&report())
}

/// The printed table of a report in the JSON form, whichever runtime
/// wrote it.
pub fn format_table(r: &Value) -> String {
    use std::fmt::Write;
    let mut o = String::new();
    let f = |v: &Value| v.as_f64();
    let u = |v: &Value| v.as_u64().unwrap_or(0);
    let run = &r["run"];
    let run_s = f(&run["seconds"]);
    let _ = writeln!(
        o,
        "profile ({} runtime): {} runs, {} macro steps{}{}",
        r["runtime"].as_str().unwrap_or("?"),
        u(&run["runs"]),
        u(&run["macro_steps"]),
        run_s.map_or(String::new(), |s| format!(", {s:.3} s")),
        f(&run["allocated_bytes"]).map_or(String::new(), |b| format!(
            ", {:.1} MiB allocated",
            b / 1048576.0
        )),
    );
    if let Some(n) = run["xla_step_runs"].as_u64() {
        let _ = writeln!(
            o,
            "  {n} xla_step runs included in totals only (detailed counters unavailable)"
        );
    }
    let nodes = r["nodes"].as_array().cloned().unwrap_or_default();
    // The time the top nodes account for: the root's, or its children's
    // when the root was not invoked as a node (`step.after`).
    if let (Some(rs), Some(root)) = (run_s, nodes.first()) {
        let top = if u(&root["invocations"]) > 0 {
            f(&root["seconds"]).unwrap_or(0.0)
        } else {
            let rp = root["path"].as_str().unwrap_or("");
            nodes
                .iter()
                .filter(|n| {
                    n["path"]
                        .as_str()
                        .and_then(|p| p.strip_prefix(rp))
                        .and_then(|p| p.strip_prefix('/'))
                        .is_some_and(|p| !p.contains('/'))
                })
                .filter_map(|n| f(&n["seconds"]))
                .sum()
        };
        if rs > 0.0 {
            let _ = writeln!(
                o,
                "  schedule nodes account for {:.1}% of the runs' time",
                100.0 * top / rs
            );
        }
    }
    let _ = writeln!(o, "\nschedule nodes");
    let _ = writeln!(
        o,
        "  {:<52} {:<15} {:>11} {:>11} {:>11} {:>7}",
        "path", "kind", "invocations", "seconds", "self", "share"
    );
    for n in &nodes {
        let path = n["path"].as_str().unwrap_or("");
        let depth = path.matches('/').count();
        let name = path.rsplit('/').next().unwrap_or(path);
        let s = f(&n["seconds"]);
        let _ = writeln!(
            o,
            "  {:<52} {:<15} {:>11} {:>11} {:>11} {:>7}",
            format!("{}{}", "  ".repeat(depth), name),
            n["kind"].as_str().unwrap_or(""),
            u(&n["invocations"]),
            s.map_or("-".into(), |x| format!("{x:.3}")),
            f(&n["self_seconds"]).map_or("-".into(), |x| format!("{x:.3}")),
            match (s, run_s) {
                (Some(x), Some(t)) if t > 0.0 => format!("{:.1}%", 100.0 * x / t),
                _ => "-".into(),
            },
        );
    }
    let section = |o: &mut String, title: &str, key: &str, cols: &[&str]| {
        let rows = r[key].as_array().cloned().unwrap_or_default();
        if rows.is_empty() {
            return;
        }
        // As wide as the longest path.
        let w = rows
            .iter()
            .map(|x| x["path"].as_str().unwrap_or("").chars().count())
            .max()
            .unwrap_or(0)
            .max(40);
        let _ = writeln!(o, "\n{title}");
        let _ = write!(o, "  {:<w$}", "path");
        for c in cols {
            let _ = write!(o, " {:>width$}", c, width = c.len().max(10));
        }
        let _ = writeln!(o);
        for row in rows {
            let _ = write!(o, "  {:<w$}", row["path"].as_str().unwrap_or(""));
            for c in cols {
                let _ = write!(o, " {:>width$}", u(&row[*c]), width = c.len().max(10));
            }
            let _ = writeln!(o);
        }
    };
    section(
        &mut o,
        "leaves",
        "leaves",
        &[
            "invocations",
            "steps",
            "rejected",
            "jacobians",
            "jacobian_reuses",
            "factorizations",
        ],
    );
    section(
        &mut o,
        "solves",
        "solves",
        &[
            "invocations",
            "attempts",
            "iterations",
            "blocks_iterated",
            "jacobians",
            "factorizations",
            "start_evaluations",
            "observed_evaluations",
        ],
    );
    section(
        &mut o,
        "grouped subcycles",
        "subcycles",
        &[
            "invocations",
            "groups",
            "substeps",
            "rejected",
            "trials",
            "rounds",
            "round_lanes",
        ],
    );
    let docs = r["documents"].as_array().cloned().unwrap_or_default();
    if !docs.is_empty() {
        let _ = writeln!(o, "\ndocuments");
        let _ = writeln!(
            o,
            "  {:<36} {:<10} {:>11} {:>10} {:>11} {:>12}",
            "document", "at", "evaluations", "served", "seconds", "ms each"
        );
        let mut docs = docs;
        docs.sort_by(|a, b| {
            f(&b["seconds"])
                .unwrap_or(0.0)
                .total_cmp(&f(&a["seconds"]).unwrap_or(0.0))
                .then_with(|| {
                    a["document"]
                        .as_str()
                        .cmp(&b["document"].as_str())
                        .then(a["at"].as_str().cmp(&b["at"].as_str()))
                })
        });
        for d in docs {
            let n = u(&d["evaluations"]);
            let s = f(&d["seconds"]);
            let _ = writeln!(
                o,
                "  {:<36} {:<10} {:>11} {:>10} {:>11} {:>12}",
                d["document"].as_str().unwrap_or(""),
                d["at"].as_str().unwrap_or(""),
                n,
                u(&d["served"]),
                s.map_or("-".into(), |x| format!("{x:.3}")),
                s.map_or("-".into(), |x| format!("{:.4}", 1e3 * x / n.max(1) as f64)),
            );
        }
    }
    o
}

/// Writes the report as JSON to `path`.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_json(path: &std::path::Path) -> std::io::Result<()> {
    let text = serde_json::to_string_pretty(&report()).expect("a JSON value");
    std::fs::write(path, text + "\n")
}

#[cfg(not(target_arch = "wasm32"))]
fn print_at_exit() {
    extern "C" fn dump() {
        if !enabled() {
            return;
        }
        eprint!("{}", table_text());
        if let Some(path) = std::env::var_os("ESI_PROFILE_JSON") {
            if let Err(e) = write_json(std::path::Path::new(&path)) {
                eprintln!("ESI_PROFILE_JSON: {e}");
            }
        }
    }
    extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    // SAFETY: `dump` is a plain function with C linkage that runs once at
    // exit; it takes no arguments and unwinds nowhere.
    unsafe { atexit(dump) };
}

/// The schedule's nodes as `(id, path, kind)`, in its order: each node's
/// path is its ancestors' ids and its own, joined by `/`.
pub(crate) fn walk<'a, N>(
    root: &'a N,
    visit: &dyn Fn(&'a N) -> (&'a str, &'static str, Vec<&'a N>),
) -> Vec<(String, String, String)> {
    fn go<'a, N>(
        n: &'a N,
        prefix: &str,
        visit: &dyn Fn(&'a N) -> (&'a str, &'static str, Vec<&'a N>),
        out: &mut Vec<(String, String, String)>,
    ) {
        let (id, kind, kids) = visit(n);
        let path = if prefix.is_empty() {
            id.to_string()
        } else {
            format!("{prefix}/{id}")
        };
        out.push((id.to_string(), path.clone(), kind.to_string()));
        for k in kids {
            go(k, &path, visit, out);
        }
    }
    let mut out = Vec::new();
    go(root, "", visit, &mut out);
    out
}
