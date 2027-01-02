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
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// The format's version (spec/profile.md §2).
pub(crate) const FORMAT_VERSION: u64 = 1;

/// 0: not decided yet (the environment is read on first use), 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);

// Tests that switch the process-wide profile on must restore it in order.
#[cfg(test)]
pub(crate) static TEST_PROFILE: Mutex<()> = Mutex::new(());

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

/// A forward execution's profile, inherited only by its own workers.
#[derive(Clone)]
pub(crate) struct Context {
    layout: Arc<Layout>,
    group: Option<Arc<str>>,
}

thread_local! {
    static CONTEXT: RefCell<Option<Context>> = const { RefCell::new(None) };
}

#[inline]
pub(crate) fn active() -> bool {
    enabled() && CONTEXT.with(|c| c.borrow().is_some())
}

pub(crate) fn context() -> Option<Context> {
    CONTEXT.with(|c| c.borrow().clone())
}

pub(crate) struct ContextGuard(Option<Context>, std::marker::PhantomData<*mut ()>);

pub(crate) fn enter(context: Option<Context>) -> ContextGuard {
    ContextGuard(
        CONTEXT.with(|c| c.replace(context)),
        std::marker::PhantomData,
    )
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        CONTEXT.with(|c| c.replace(self.0.take()));
    }
}

/// Switches the profile on or off. What was counted is kept; see [`reset`].
pub fn set_enabled(on: bool) {
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Copies the length of the domain made while a group's work ran in its
/// cell scope, by what was copied: how many, and their eight-byte elements.
static DOMAIN_COPIES: Mutex<BTreeMap<&'static str, [u64; 2]>> = Mutex::new(BTreeMap::new());

/// Counts a copy of `n` elements, the length of the domain, when it is made
/// inside a group's cell scope: a group's work has no need of one, and one
/// makes a cell's cost grow with the domain (spec/methods.md §18.5).
#[inline]
pub(crate) fn domain_copy(what: &'static str, n: usize) {
    if enabled() && crate::planned::in_cell_scope() {
        let mut copies = DOMAIN_COPIES.lock().unwrap_or_else(|e| e.into_inner());
        let c = copies.entry(what).or_default();
        c[0] += 1;
        c[1] += n as u64;
    }
}

/// The copies [`domain_copy`] counted since the last [`reset`]: what, how
/// many and their bytes.
#[doc(hidden)]
pub fn domain_copies() -> Vec<(&'static str, u64, u64)> {
    let copies = DOMAIN_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    copies.iter().map(|(&w, c)| (w, c[0], 8 * c[1])).collect()
}

static JACOBIAN_KEY_ELEMENTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_jacobian_key(n: usize) {
    if enabled() {
        JACOBIAN_KEY_ELEMENTS.fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// State and parameter elements copied into Jacobian keys since [`reset`].
#[doc(hidden)]
pub fn jacobian_key_elements() -> u64 {
    JACOBIAN_KEY_ELEMENTS.load(Ordering::Relaxed)
}

/// Forgets everything counted so far.
pub fn reset() {
    JACOBIAN_KEY_ELEMENTS.store(0, Ordering::Relaxed);
    DOMAIN_COPIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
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
    /// Leaf: of those, the ones whose `W` was singular.
    Singular,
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
    /// Solve: solves whose passes the lanes' kernel made.
    KernelSolves,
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
    const ALL: [Counter; 14] = [
        Counter::Steps,
        Counter::Rejected,
        Counter::Singular,
        Counter::Jacobians,
        Counter::JacobianReuses,
        Counter::Factorizations,
        Counter::Attempts,
        Counter::Iterations,
        Counter::BlocksIterated,
        Counter::KernelSolves,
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

#[derive(Debug, Default, Clone)]
struct DocStats {
    evaluations: u64,
    served: u64,
    seconds: f64,
    /// Of the evaluations, those over the whole domain inside a group, and
    /// why, each reason once (spec/methods.md §18.5).
    in_groups: u64,
    reasons: Vec<Arc<str>>,
}

/// Why a document that has an evaluation at the group's cells is evaluated
/// over the whole domain inside a group (spec/profile.md §3.5).
pub(crate) const BEYOND_THE_GROUP: &str = "its values are used beyond the group's cells, or a \
     document used with it has no evaluation there";

#[derive(Debug)]
struct Layout {
    key: String,
    // Node IDs are unique within a layout and resolve to the registered paths.
    order: Vec<(String, String, String)>,
    nodes: Mutex<HashMap<String, NodeStats>>,
}

impl Layout {
    fn nodes(&self) -> std::sync::MutexGuard<'_, HashMap<String, NodeStats>> {
        self.nodes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Debug, Default)]
struct Table {
    layouts: Vec<Arc<Layout>>,
    documents: HashMap<String, [DocStats; 4]>,
    /// By document that the host reads of a lift's columns
    /// ([`crate::passes::HostRead`]).
    host_reads: HashMap<String, Result<usize, String>>,
    runs: u64,
    xla_step_runs: u64,
    macro_steps: u64,
    run_seconds: f64,
    /// Samples taken inside a group, by [`Sample`]: at its cells, and over
    /// the whole domain.
    group_samples: [[u64; 2]; 2],
}

/// What a group samples and holds (spec/methods.md §18.5).
#[derive(Clone, Copy)]
pub(crate) enum Sample {
    HeldInputs,
    SwitchingValues,
}

fn table() -> std::sync::MutexGuard<'static, Table> {
    static T: OnceLock<Mutex<Table>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(Table::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Registers a schedule layout, including the nodes it may never invoke.
pub(crate) fn register_nodes(order: Vec<(String, String, String)>) -> Context {
    // Hash the preorder paths and kinds with UTF-8 byte lengths, as in Julia.
    use std::io::Write;
    let mut bytes = Vec::new();
    for (_, path, kind) in &order {
        write!(bytes, "{}:{path}{}:{kind}", path.len(), kind.len()).expect("write to Vec");
    }
    let key = earthsci_integrator_planner::settings::sha256_hex(&bytes);
    let mut t = table();
    let layout = if let Some(layout) = t.layouts.iter().find(|l| l.key == key) {
        layout.clone()
    } else {
        let layout = Arc::new(Layout {
            key,
            order,
            nodes: Mutex::default(),
        });
        t.layouts.push(layout.clone());
        layout
    };
    Context {
        layout,
        group: None,
    }
}

fn update_node(layout: &Layout, id: &str, f: impl FnOnce(&mut NodeStats)) {
    let mut nodes = layout.nodes();
    if let Some(stats) = nodes.get_mut(id) {
        f(stats);
    } else {
        f(nodes.entry(id.to_owned()).or_default());
    }
}

/// Applies a node update once the current lock-step run is kept.
fn record_node(layout: &Arc<Layout>, id: &str, update: impl Fn(&mut NodeStats) + 'static) {
    if crate::lanes::node_stopped().is_none() {
        update_node(layout, id, update);
    } else {
        let (layout, id) = (layout.clone(), id.to_owned());
        crate::lanes::profile_update(move || update_node(&layout, &id, &update));
    }
}

/// Times one invocation of a schedule node; the time is added when it is dropped.
pub(crate) fn node(id: &str) -> Option<Span<'_>> {
    if !enabled() {
        return None;
    }
    let layout = CONTEXT.with(|c| c.borrow().as_ref().map(|c| c.layout.clone()))?;
    record_node(&layout, id, |s| s.invocations += 1);
    Some(Span {
        what: SpanOf::Node(layout, id),
        start: now(),
    })
}

/// Counts an invocation that runs as a lane of a lock-step batch (D232).
pub(crate) fn invoked(id: &str) {
    if enabled() {
        CONTEXT.with(|c| {
            if let Some(c) = c.borrow().as_ref() {
                update_node(&c.layout, id, |s| s.invocations += 1);
            }
        });
    }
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
    Some(Span {
        what: SpanOf::Run,
        start: now(),
    })
}

/// Counts `n` macro steps of a profiled execution.
pub(crate) fn macro_steps(n: usize) {
    if enabled() {
        table().macro_steps += n as u64;
    }
}

/// Counts a sample taken inside a group according to the producer's
/// evaluation scope (D283).
pub(crate) fn group_sample(what: Sample, whole: bool) {
    if enabled() {
        table().group_samples[what as usize][usize::from(whole)] += 1;
    }
}

enum SpanOf<'a> {
    Node(Arc<Layout>, &'a str),
    Run,
}

/// A timed span (see [`node`], [`run`]).
pub(crate) struct Span<'a> {
    what: SpanOf<'a>,
    start: Option<f64>,
}

impl Drop for Span<'_> {
    fn drop(&mut self) {
        let Some(dt) = self.start.and_then(|s| now().map(|n| n - s)) else {
            return;
        };
        match &self.what {
            SpanOf::Node(layout, id) => record_node(layout, id, move |s| s.seconds += dt),
            SpanOf::Run => table().run_seconds += dt,
        }
    }
}

/// `f`, counted and timed as an evaluation of the document `name` at `at`
/// serving `served` cells or lanes (0 over the whole domain).
#[inline]
pub(crate) fn document<R>(name: &str, at: At, served: usize, f: impl FnOnce() -> R) -> R {
    timed_document(name, at, f, |_| served, true)
}

/// [`document`] of an evaluation over the whole domain; `whole` says why it
/// is not at a group's cells, `None` outside a group.
#[inline]
pub(crate) fn whole_document<R>(name: &str, whole: Option<Arc<str>>, f: impl FnOnce() -> R) -> R {
    if !active() {
        return f();
    }
    timed_document_because(name, At::Domain, f, |_| 0, true, whole)
}

/// Counts a whole-domain evaluation whose cached result survives a node replay.
pub(crate) fn cached_document<R>(name: &str, f: impl FnOnce() -> R) -> R {
    timed_document(name, At::Domain, f, |_| 0, false)
}

/// Counts and times every lane evaluation, including calls that produce no output.
#[inline]
pub(crate) fn lane_document<R, E>(
    name: &str,
    lanes: usize,
    f: impl FnOnce() -> Result<R, E>,
) -> Result<R, E> {
    timed_document(
        name,
        At::Lanes,
        f,
        |r| if r.is_ok() { lanes } else { 0 },
        false,
    )
}

#[inline]
fn timed_document<R>(
    name: &str,
    at: At,
    f: impl FnOnce() -> R,
    served: impl FnOnce(&R) -> usize,
    discard_on_replay: bool,
) -> R {
    timed_document_because(name, at, f, served, discard_on_replay, None)
}

#[inline]
fn timed_document_because<R>(
    name: &str,
    at: At,
    f: impl FnOnce() -> R,
    served: impl FnOnce(&R) -> usize,
    discard_on_replay: bool,
    whole: Option<Arc<str>>,
) -> R {
    if !active() {
        return f();
    }
    let start = now();
    let r = f();
    let dt = start.and_then(|s| now().map(|n| n - s)).unwrap_or(0.0);
    let served = served(&r);
    if discard_on_replay
        && matches!(at, At::Cells | At::Domain)
        && crate::lanes::node_stopped().is_some()
    {
        let name = name.to_owned();
        crate::lanes::profile_update(move || record_document(&name, at, served, dt, whole.clone()));
    } else {
        record_document(name, at, served, dt, whole);
    }
    r
}

/// Notes how the document `name` is evaluated for the host
/// ([`crate::passes::HostRead`]).
pub(crate) fn host_read(name: &str, columns: Result<usize, &String>) {
    if !active() {
        return;
    }
    let mut t = table();
    if !t.host_reads.contains_key(name) {
        t.host_reads
            .insert(name.to_string(), columns.map_err(String::clone));
    }
}

fn record_document(name: &str, at: At, served: usize, dt: f64, whole: Option<Arc<str>>) {
    let mut t = table();
    if !t.documents.contains_key(name) {
        t.documents.insert(name.to_string(), Default::default());
    }
    let d = &mut t.documents.get_mut(name).expect("inserted")[at as usize];
    d.evaluations += 1;
    d.served += served as u64;
    d.seconds += dt;
    if let Some(why) = whole {
        d.in_groups += 1;
        if !d.reasons.contains(&why) {
            d.reasons.push(why);
        }
    }
}

/// Adds `n` to the counter `c` of the node `id`.
#[inline]
pub(crate) fn count(id: &str, c: Counter, n: u64) {
    if enabled() {
        CONTEXT.with(|cx| {
            if let Some(cx) = cx.borrow().as_ref() {
                record_node(&cx.layout, id, move |s| s.counters[c as usize] += n);
            }
        });
    }
}

/// Scopes grouped work to its subcycle, including on worker threads and error exits.
pub(crate) fn group(id: &str, groups: usize) -> Option<ContextGuard> {
    if !enabled() {
        return None;
    }
    let mut cx = context()?;
    let id: Arc<str> = Arc::from(id);
    update_node(&cx.layout, &id, |s| {
        if s.groups.len() < groups {
            s.groups.resize(groups, [0; 3]);
        }
    });
    cx.group = Some(id);
    Some(enter(Some(cx)))
}

#[inline]
fn group_work(f: impl FnOnce(&mut NodeStats)) {
    if enabled() {
        CONTEXT.with(|c| {
            if let Some(cx) = c.borrow().as_ref() {
                if let Some(id) = &cx.group {
                    update_node(&cx.layout, id, f);
                }
            }
        });
    }
}

/// Each group keeps its own progress. It is recorded even if the group exits early.
pub(crate) struct GroupProgress {
    group: usize,
    pub(crate) substeps: usize,
    pub(crate) rejected: u64,
    pub(crate) trials: u64,
}

impl GroupProgress {
    pub(crate) fn new(group: usize) -> Self {
        Self {
            group,
            substeps: 0,
            rejected: 0,
            trials: 0,
        }
    }
}

impl Drop for GroupProgress {
    fn drop(&mut self) {
        group_work(|s| {
            let [accepted, rejected, trials] = &mut s.groups[self.group];
            *accepted += self.substeps as u64;
            *rejected += self.rejected;
            *trials += self.trials;
        });
    }
}

pub(crate) fn round(lanes: usize) {
    group_work(|s| {
        s.counters[Counter::Rounds as usize] += 1;
        s.counters[Counter::RoundLanes as usize] += lanes as u64;
    });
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
    let mut nodes = Vec::new();
    let mut leaves = Vec::new();
    let mut solves = Vec::new();
    let mut subcycles = Vec::new();
    for layout in &t.layouts {
        let totals = layout.nodes();
        let zero = NodeStats::default();
        let stats = |id: &str| totals.get(id).unwrap_or(&zero);
        let mut order = layout.order.clone();
        let mut extra: Vec<_> = totals
            .keys()
            .filter(|id| !layout.order.iter().any(|(known, _, _)| known == *id))
            .collect();
        extra.sort();
        order.extend(
            extra
                .into_iter()
                .map(|id| (id.clone(), id.clone(), String::new())),
        );
        let seconds_of = |id: &str| stats(id).seconds;
        let invoked = |id: &str| stats(id).invocations > 0;
        for (id, path, layout_kind) in &order {
            let kind = if layout_kind == "grouped_subcycle" {
                "subcycle"
            } else {
                layout_kind
            };
            let s = stats(id);
            nodes.push(json!({
                "layout": layout.key,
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
                    "layout": layout.key,
                "path": path,
                    "invocations": s.invocations,
                    "steps": c(Counter::Steps),
                    "rejected": c(Counter::Rejected),
                    "singular": c(Counter::Singular),
                    "jacobians": c(Counter::Jacobians),
                    "jacobian_reuses": c(Counter::JacobianReuses),
                    "factorizations": c(Counter::Factorizations),
                }));
            }
            if kind == "solve" || has_solve {
                let mut row = json!({
                    "layout": layout.key,
                "path": path,
                    "invocations": s.invocations,
                    "attempts": c(Counter::Attempts),
                    "iterations": c(Counter::Iterations),
                    "blocks_iterated": c(Counter::BlocksIterated),
                    "jacobians": if kind == "solve" { c(Counter::Jacobians) } else { 0 },
                    "factorizations": if kind == "solve" { c(Counter::Factorizations) } else { 0 },
                    "start_evaluations": c(Counter::StartEvaluations),
                    "observed_evaluations": c(Counter::ObservedEvaluations),
                });
                if c(Counter::KernelSolves) > 0 {
                    row["kernel_solves"] = json!(c(Counter::KernelSolves));
                }
                solves.push(row);
            }
            if kind == "subcycle" && !s.groups.is_empty() {
                let col = |k: usize| -> Vec<u64> { s.groups.iter().map(|g| g[k]).collect() };
                let (acc, rej, tri) = (col(0), col(1), col(2));
                subcycles.push(json!({
                    "layout": layout.key,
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
    }
    let mut docs: Vec<(&String, &[DocStats; 4])> = t.documents.iter().collect();
    docs.sort_by(|a, b| a.0.cmp(b.0));
    let mut documents = Vec::new();
    for (name, by_at) in docs {
        for at in [At::Domain, At::Cells, At::Lanes, At::LaneBuild] {
            let d = &by_at[at as usize];
            if d.evaluations == 0 {
                continue;
            }
            let mut row = json!({
                "document": name,
                "at": at.name(),
                "evaluations": d.evaluations,
                "served": d.served,
                "seconds": secs(d.seconds),
            });
            if d.in_groups > 0 {
                row["in_groups"] = json!(d.in_groups);
                row["reason"] = json!(d.reasons.join("; "));
            }
            match t.host_reads.get(name) {
                Some(Ok(n)) => row["host_columns"] = json!(n),
                Some(Err(why)) => row["host_reason"] = json!(why),
                None => {}
            }
            documents.push(row);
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
    let names = ["held_inputs", "switching_values"];
    let samples: Map<String, Value> = names
        .iter()
        .zip(t.group_samples)
        .filter(|(_, [group, domain])| group + domain > 0)
        .map(|(n, [group, domain])| (n.to_string(), json!({"group": group, "domain": domain})))
        .collect();
    if !samples.is_empty() {
        run.insert("group_samples".into(), Value::Object(samples));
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
    for (what, n) in run["group_samples"].as_object().into_iter().flatten() {
        let _ = writeln!(
            o,
            "  {what} sampled inside groups: {} at the group's cells, {} over the whole domain",
            u(&n["group"]),
            u(&n["domain"])
        );
    }
    let nodes = r["nodes"].as_array().cloned().unwrap_or_default();
    let mut layouts = std::collections::HashSet::new();
    let mut top = 0.0;
    for root in &nodes {
        let layout = root["layout"].as_str().unwrap_or("");
        if !layouts.insert(layout) {
            continue;
        }
        if u(&root["invocations"]) > 0 {
            top += f(&root["seconds"]).unwrap_or(0.0);
        } else {
            let rp = root["path"].as_str().unwrap_or("");
            top += nodes
                .iter()
                .filter(|n| n["layout"] == root["layout"])
                .filter(|n| {
                    n["path"]
                        .as_str()
                        .and_then(|p| p.rsplit_once('/'))
                        .is_some_and(|(p, _)| p == rp)
                })
                .filter_map(|n| f(&n["seconds"]))
                .sum::<f64>();
        }
    }
    if let Some(rs) = run_s.filter(|&rs| rs > 0.0 && !nodes.is_empty()) {
        let _ = writeln!(
            o,
            "  schedule nodes account for {:.1}% of the runs' time",
            100.0 * top / rs
        );
    }
    let show_layouts = layouts.len() > 1;
    let label = |row: &Value| {
        row["layout"]
            .as_str()
            .unwrap_or("")
            .chars()
            .take(12)
            .collect::<String>()
    };
    let _ = writeln!(o, "\nschedule nodes");
    let _ = writeln!(
        o,
        "  {:<52} {:<15} {:>11} {:>11} {:>11} {:>7}",
        "path", "kind", "invocations", "seconds", "self", "share"
    );
    let mut previous = None;
    for n in &nodes {
        let layout = n["layout"].as_str();
        if show_layouts && previous != layout {
            let _ = writeln!(o, "  layout {}", label(n));
            previous = layout;
        }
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
        if show_layouts {
            let _ = write!(o, " {:<12}", "layout");
        }
        for c in cols {
            let _ = write!(o, " {:>width$}", c, width = c.len().max(10));
        }
        let _ = writeln!(o);
        for row in rows {
            let _ = write!(o, "  {:<w$}", row["path"].as_str().unwrap_or(""));
            if show_layouts {
                let _ = write!(o, " {:<12}", label(&row));
            }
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
            "singular",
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
            if let Some(why) = d["reason"].as_str() {
                let _ = writeln!(o, "    {} inside groups: {why}", u(&d["in_groups"]));
            }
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
