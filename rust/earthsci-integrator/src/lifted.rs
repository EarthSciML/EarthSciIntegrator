//! Runs of a lifted plan (spec/plan.md §7.8): the plan describes one cell of
//! the lift, and the run holds one such cell for every combination of indices
//! on the lift axes. The cell's documents are built once. Each macro step
//! takes the cells through the schedule in chunks ([`LiftedSpec::set_chunk`]),
//! each cell with its own state, parameters and solver memory (what a
//! checkpoint of the cell alone holds), so a cell has the bits of the plan run
//! for it alone.
//!
//! Where the components that are not lifted have states too, the plan holds a
//! plan of them beside the cell's, and the children of the root sequence come
//! in pieces: a piece of the cells runs chunk by chunk, a piece of the rest,
//! the host, once over the whole field. A value that one side reads of the
//! other is evaluated where it is defined, before a piece that reads it.

use crate::algebraic::{Columns, FrozenEval, Given, PointFault, Taken};
use crate::config::{increment_element, increment_range};
use crate::forcing::{DataOptions, ForcingTimeline};
use crate::planned::{as_f64s, AtState, Fields, Following, InitialStates, ParamScope};
use crate::planned::{LiftedFiles, LoadedPlan, LoadedSide};
use crate::schedule::{check_fixed_parameters, RunSpec};
use crate::serve::States;
use crate::tape::Checkpoint;
use crate::{Error, Scalar};
use earthsci_integrator_planner::output::Output;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};

/// One lift axis and its extent.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Axis {
    pub index_set: String,
    pub size: usize,
}

/// Where a parameter of the cell takes its values from.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    per_cell: bool,
    /// The state of the inputs document that holds them.
    value: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    document: String,
    evaluated: String,
    parameters: BTreeMap<String, Input>,
}

/// An entry of the plan's `lifts`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Lift {
    axes: Vec<Axis>,
    components: Vec<String>,
    inputs: Option<Inputs>,
    outputs: Option<Outputs>,
    /// The cell's states that the host has too, in the lifted shape.
    #[serde(default)]
    shared_states: Vec<String>,
    /// Those of them whose start value the host gives.
    #[serde(default)]
    started_states: Vec<String>,
    pieces: Option<Vec<PieceEntry>>,
    /// What the two sides read of each other while the host runs.
    following: Option<FollowingEntry>,
    /// The host's plan, which its own loader reads.
    host: Option<Value>,
}

/// The cell's values that the host reads: each a state of the document.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Outputs {
    document: String,
    variables: BTreeMap<String, String>,
}

/// The cell's values that follow the host's state.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct FollowingEntry {
    steps: Vec<StepEntry>,
    /// The steps that each document of the host needs.
    documents: BTreeMap<String, Vec<usize>>,
    /// The steps whose values several evaluations take.
    #[serde(default)]
    invariant: Vec<InvariantSteps>,
    /// The cell's inputs whose sources read values of the cells.
    inputs: Option<LateInputs>,
    /// Where the schedule evaluates the documents: for the reader of a plan.
    #[allow(dead_code)]
    evaluations: Value,
}

/// The steps of a document that are evaluated once, and for which of its
/// evaluations (spec/plan.md §6.13, §7.8).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct InvariantSteps {
    document: String,
    node: String,
    evaluated: Once,
    steps: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Once {
    /// Each time the node runs.
    Visit,
    /// Each time the document is evaluated for the states of its operator.
    States,
}

/// The inputs a step gives the cells, and the values it takes of them.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct StepEntry {
    inputs: Option<LateInputs>,
    outputs: Outputs,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LateInputs {
    document: String,
    parameters: BTreeMap<String, Input>,
}

/// An entry of `pieces`; a side is `"host"` or the place of its lift.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum PieceEntry {
    Children(ChildrenEntry),
    Map(MapEntry),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChildrenEntry {
    of: Value,
    children: [usize; 2],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MapEntry {
    map: String,
    from: Value,
    to: Value,
    document: String,
    states: BTreeMap<String, String>,
}

/// Whether the side a piece names is the host.
fn of_host(side: &Value) -> Result<bool, Error> {
    match side {
        Value::String(s) if s == "host" => Ok(true),
        Value::Number(n) if n.as_u64() == Some(0) => Ok(false),
        _ => Err(Error::Config(format!(
            "plan.json: lifts: pieces names the side {side}, which the plan does not have"
        ))),
    }
}

/// A document whose values one side gives the other.
struct Feed {
    document: String,
    eval: Arc<dyn FrozenEval>,
    /// Each value's place among the document's, the elements it fills on the
    /// other side, and whether it holds one part per cell.
    values: Vec<(usize, Range<usize>, bool)>,
}

impl Feed {
    fn eval(&self, u: &[f64], p: &[f64], t: f64) -> Result<Vec<Vec<f64>>, Error> {
        let values = self.eval.values(u, p, t);
        values.map_err(|e| Error::Run(format!("{} at t = {t}: {e}", self.document)))
    }

    /// Writes the values `field`, evaluated on the host, into those the cell
    /// `c` of `n` takes. Element `d` of the cell `c` is `field[d * n + c]`.
    fn scatter<X: Scalar>(&self, field: &[Vec<f64>], c: usize, n: usize, to: &mut [X]) {
        for (k, at, per_cell) in &self.values {
            let (first, step) = if *per_cell { (c, n) } else { (0, 1) };
            let from = field[*k].iter().skip(first).step_by(step);
            for (x, y) in to[at.clone()].iter_mut().zip(from) {
                *x = X::from_f64(*y);
            }
        }
    }

    /// The values `field`, evaluated on the host, in place of the cells' own.
    fn given<'a>(&'a self, field: &'a [Vec<f64>]) -> impl Iterator<Item = Given<'a>> {
        (self.values.iter()).map(|(k, at, per_column)| Given {
            at: at.clone(),
            values: &field[*k],
            per_column: *per_column,
        })
    }

    /// The elements that may differ between the cells.
    fn per_cell(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        let own = self.values.iter().filter(|v| v.2);
        own.map(|v| v.1.clone())
    }
}

/// One step of the evaluation of values that follow the host's state.
struct Step {
    inputs: Option<Feed>,
    outputs: Arc<dyn FrozenEval>,
    document: String,
    /// Each value's name, its place among the document's and its elements in
    /// one cell.
    values: Vec<(String, usize, usize)>,
}

/// What a step's evaluation gives: the inputs of the cells, and their values
/// over the whole field, in the step's order.
struct StepValues {
    inputs: Option<Vec<Vec<f64>>>,
    fields: Vec<Arc<[f64]>>,
}

/// The evaluations on this thread that take one value of what is invariant
/// among them, and the steps evaluated in them so far.
#[derive(Default)]
struct Span {
    /// Whether a node runs, `node`; else the evaluations are those of an
    /// operator's documents for its states.
    runs: bool,
    node: String,
    known: HashMap<StepKey, Arc<StepValues>>,
}

/// A step, with the number of the document that asked where only its own
/// evaluations share it ([`OnceSteps::document`]).
type StepKey = (Option<usize>, usize);

/// The spans open on a thread, each within the one before it. An ended one
/// keeps its memory for the next at its depth, so a node allocates here at its
/// first run at most.
#[derive(Default)]
struct Spans {
    all: Vec<Span>,
    open: usize,
}

thread_local! {
    static SPANS: std::cell::RefCell<Spans> = const {
        std::cell::RefCell::new(Spans {
            all: Vec::new(),
            open: 0,
        })
    };
    static TAKEN_AGAIN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many times an evaluation on this thread took a step's values that an
/// earlier one had found: how the tests see that it does.
#[doc(hidden)]
pub fn steps_taken_again() -> usize {
    TAKEN_AGAIN.with(|n| n.get())
}

/// Ends the span it was given for.
pub(crate) struct SpanGuard(());

impl Drop for SpanGuard {
    fn drop(&mut self) {
        SPANS.with(|s| {
            let s = &mut *s.borrow_mut();
            s.open -= 1;
            s.all[s.open].known.clear();
        });
    }
}

/// Begins a run of the node `node`, or (`None`) an evaluation of an operator
/// for each of its states at one state of the host.
pub(crate) fn enter_span(node: Option<&str>) -> SpanGuard {
    SPANS.with(|s| {
        let s = &mut *s.borrow_mut();
        if s.open == s.all.len() {
            s.all.push(Span::default());
        }
        let span = &mut s.all[s.open];
        span.runs = node.is_some();
        span.node.clear();
        span.node.push_str(node.unwrap_or_default());
        s.open += 1;
    });
    SpanGuard(())
}

/// The steps of a document that are evaluated once, each with the node and for
/// which evaluations.
struct OnceSteps {
    /// The document's number among those with such steps.
    document: usize,
    steps: Vec<(usize, String, Once)>,
}

/// The cells while the host runs: what evaluates the values that follow its
/// state (spec/plan.md §7.8).
struct CellsAtState<T: Scalar> {
    steps: Vec<Step>,
    /// By document, its steps that are evaluated once.
    invariant: HashMap<String, OnceSteps>,
    /// The steps of each document of the host, by its name in the profile.
    documents: HashMap<String, Vec<usize>>,
    shared: Vec<Shared>,
    /// Whether the cell's parameter vector holds arrays.
    arrays: bool,
    /// The first cell that a shared call failed for and that has values alone.
    /// A node may take a failed evaluation back, by a shorter step; the piece
    /// of the host ends with this one.
    disagreed: Mutex<Option<String>>,
    /// The elements of the cells' parameters that may differ between them
    /// ([`LiftedSpec::own`]), which the run puts here with the cells.
    own: RwLock<Vec<Range<usize>>>,
    /// Only one run may lend its cells to the host at a time.
    lending: Mutex<()>,
    /// The cells, which the run puts here while the host runs.
    cells: RwLock<Vec<Checkpoint<T>>>,
}

thread_local! {
    /// The values of the steps so far, while the inputs of a later step are
    /// evaluated on this thread.
    static KNOWN: std::cell::RefCell<Option<Fields>> = const { std::cell::RefCell::new(None) };
}

impl<T: Scalar> AtState for CellsAtState<T> {
    fn values(&self, label: &str, u: &[f64], p: &[f64], t: f64) -> Result<Fields, String> {
        if let Some(known) = KNOWN.with(|k| k.borrow().clone()) {
            return Ok(known);
        }
        let steps = self
            .documents
            .get(label)
            .ok_or("the plan gives it no steps")?;
        let cells = self.cells.read().expect("the cells");
        if cells.is_empty() {
            return Err("the cells are advancing".into());
        }
        let mut fields = Fields::new();
        let mut given: Vec<(&Feed, Arc<StepValues>)> = Vec::new();
        for &k in steps {
            let step = &self.steps[k];
            let known = self.span_of(label, k);
            let found = match known.as_ref().and_then(|key| Self::known(key)) {
                Some(found) => {
                    TAKEN_AGAIN.with(|n| n.set(n.get() + 1));
                    found
                }
                None => {
                    let found =
                        Arc::new(self.evaluate(step, &cells, &fields, &given, (u, p, t))?);
                    if let Some((at, key)) = known {
                        SPANS.with(|s| s.borrow_mut().all[at].known.insert(key, found.clone()));
                    }
                    found
                }
            };
            let values = step.values.iter().zip(&found.fields);
            fields.extend(values.map(|((name, ..), field)| (name.clone(), field.clone())));
            if let Some(feed) = &step.inputs {
                given.push((feed, found));
            }
        }
        Ok(fields)
    }
}

/// A span's place on the thread, and what a step is known by in it.
type InSpan = (usize, StepKey);

impl<T: Scalar> CellsAtState<T> {
    /// The span whose evaluations share the step `k` of the document `label`,
    /// when this evaluation is in it: the node that runs, or the evaluation
    /// for an operator's states within it.
    fn span_of(&self, label: &str, k: usize) -> Option<InSpan> {
        let of = self.invariant.get(label)?;
        let entries = of.steps.iter().filter(|e| e.0 == k);
        SPANS.with(|s| {
            let s = s.borrow();
            let spans = &s.all[..s.open];
            let node = spans.iter().rposition(|s| s.runs)?;
            let mut found = None;
            for (_, id, once) in entries {
                if spans[node].node != *id {
                    continue;
                }
                match once {
                    Once::Visit => return Some((node, (None, k))),
                    Once::States if node + 1 < spans.len() => {
                        found = Some((node + 1, (Some(of.document), k)));
                    }
                    Once::States => {}
                }
            }
            found
        })
    }

    fn known((at, key): &InSpan) -> Option<Arc<StepValues>> {
        SPANS.with(|s| s.borrow().all[*at].known.get(key).cloned())
    }

    /// Evaluates `step` in every cell at the host's state, parameters and
    /// time, after the steps that gave `fields` and the inputs `given`.
    fn evaluate(
        &self,
        step: &Step,
        cells: &[Checkpoint<T>],
        fields: &Fields,
        given: &[(&Feed, Arc<StepValues>)],
        (u, p, t): (&[f64], &[f64], f64),
    ) -> Result<StepValues, String> {
        let n = cells.len();
        let mut inputs = None;
        if let Some(feed) = &step.inputs {
            KNOWN.with(|k| k.replace(Some(fields.clone())));
            let values = feed.eval(u, p, t);
            KNOWN.with(|k| k.replace(None));
            inputs = Some(values.map_err(|e| e.to_string())?);
        }
        let earlier = given.iter().map(|(feed, of)| (*feed, of.inputs.as_ref()));
        let own = step.inputs.iter().map(|feed| (feed, inputs.as_ref()));
        let given: Vec<_> = (earlier.chain(own))
            .filter_map(|(feed, values)| Some((feed, values?)))
            .collect();
        let mut out: Vec<Vec<f64>> = step.values.iter().map(|v| vec![0.0; v.2 * n]).collect();
        let taken = step.values.iter().zip(&mut out);
        let taken = taken.map(|((_, k, _), to)| Taken { observed: *k, to });
        let given_u: Vec<Given<'_>> = (self.shared.iter())
            .map(|state| Given {
                at: state.cell.clone(),
                values: &u[state.host..state.host + state.cell.len() * n],
                per_column: true,
            })
            .collect();
        let given_p: Vec<Given<'_>> = (given.iter())
            .flat_map(|(feed, values)| feed.given(values))
            .collect();
        let own_p = self.own.read().expect("the cells' own parameters");
        let calls = Calls {
            given_u: &given_u,
            given_p: &given_p,
            own_p: &own_p,
            arrays: self.arrays,
        };
        calls
            .evaluate(&*step.outputs, cells, t, &mut taken.collect::<Vec<_>>())
            .map_err(|(cell, e)| {
                let text = format!("{} at the cell {cell}: {}", step.document, e.text);
                if e.disagrees {
                    let mut first = self.disagreed.lock().expect("a fault");
                    first.get_or_insert_with(|| text.clone());
                }
                text
            })?;
        let fields = out.into_iter().map(Arc::from).collect();
        Ok(StepValues { inputs, fields })
    }
}

/// The most columns that one call evaluates for the host (spec/partitioning.md
/// §3.6); a lift of fewer has them all in one. In the coupled CONUS case (651
/// columns of 40 levels) the calls take the same number of instructions from
/// 16 columns to 128, and 128 take 1.4 GB more: 16 is the smallest of them, and
/// its 640 values of a field fit in one block of EarthSciAST's fused kernels
/// (1024). It is no option: the cells that a run takes through the schedule
/// together ([`LiftedSpec::set_chunk`]) do not change it.
const HOST_COLUMNS: usize = 16;

#[cfg(feature = "field-work-test")]
thread_local! {
    static TEST_HOST_COLUMNS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Another number of columns than [`HOST_COLUMNS`] on this thread: how the
/// tests compare shared calls with one column alone.
#[cfg(feature = "field-work-test")]
#[doc(hidden)]
pub fn test_host_columns(columns: Option<usize>) {
    TEST_HOST_COLUMNS.with(|c| c.set(columns));
}

/// The calls that evaluate a document in every cell.
struct Calls<'a> {
    given_u: &'a [Given<'a>],
    given_p: &'a [Given<'a>],
    own_p: &'a [Range<usize>],
    arrays: bool,
}

impl Calls<'_> {
    /// The document's values at `cells` into `to`, or the first cell without
    /// one and why.
    fn evaluate<T: Scalar>(
        &self,
        document: &dyn FrozenEval,
        cells: &[Checkpoint<T>],
        t: f64,
        to: &mut [Taken<'_>],
    ) -> Result<(), (usize, PointFault)> {
        let most = HOST_COLUMNS;
        #[cfg(feature = "field-work-test")]
        let most = TEST_HOST_COLUMNS.with(|c| c.get()).unwrap_or(most);
        let capacity = most.min(cells.len());
        for (k, some) in cells.chunks(most).enumerate() {
            let first = k * most;
            let columns = Columns {
                of: cells.len(),
                first,
                u: (some.iter())
                    .map(|cell| match as_f64s(&cell.u) {
                        Some(u) => Cow::Borrowed(u),
                        None => Cow::Owned(numbers(&cell.u)),
                    })
                    .collect(),
                p: some.iter().map(|cell| &cell.p[..]).collect(),
                given_u: self.given_u,
                given_p: self.given_p,
                own_p: self.own_p,
                arrays: self.arrays,
                capacity,
            };
            let done = document.values_at(&columns, t, to);
            done.map_err(|e| (first + e.place, e))?;
        }
        Ok(())
    }
}

/// `ranges` in order and apart.
fn apart(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.sort_unstable_by_key(|r| r.start);
    let mut out: Vec<Range<usize>> = Vec::new();
    for r in ranges {
        match out.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

/// What runs in one go between two changes of side (spec/plan.md §7.8).
enum Piece {
    Cells(Range<usize>),
    Host(Range<usize>),
    /// A map from the host's observeds to the cells' states, or back.
    ToCells(Feed),
    ToHost(Feed),
}

/// The components that are not lifted, when they have states.
pub struct HostPlan<T: Scalar> {
    plan: LoadedPlan<T>,
    inputs: Option<Feed>,
    outputs: Option<Feed>,
    /// The inputs whose sources read values of the cells.
    late: Option<Feed>,
    cells: Option<Arc<CellsAtState<T>>>,
    shared: Vec<Shared>,
    pieces: Vec<Piece>,
}

/// A state both sides have: where the host's vector and one cell's hold it.
/// The side that runs takes it from the other (spec/plan.md §7.8).
#[derive(Clone)]
struct Shared {
    host: usize,
    cell: Range<usize>,
    /// Whether the host gives its start value.
    started: bool,
}

impl Shared {
    /// The elements of the cell `c` of `n` in the host's vector `u`, element
    /// `d` of the state at `d * n + c`.
    fn of_host<'u, T>(
        &self,
        u: &'u mut [T],
        c: usize,
        n: usize,
    ) -> impl Iterator<Item = &'u mut T> {
        let all = u[self.host..self.host + self.cell.len() * n].iter_mut();
        all.skip(c).step_by(n)
    }
}

/// A loaded lifted plan: its one cell, and what each cell starts from.
pub struct LiftedPlan<T: Scalar> {
    /// The plan of one cell, at the parameters' defaults.
    pub cell: LoadedPlan<T>,
    /// The lift axes, the first fastest in the order of the cells.
    pub axes: Vec<Axis>,
    /// The lifted components, in document order.
    pub components: Vec<String>,
    /// Each cell's parameters, in the order of the cell's `param_names`. Not
    /// a caller's to change: a value of one cell's own is given by its name
    /// ([`LiftedSpec::set`], [`LiftedSpec::step_inputs`]), as what the cells
    /// share is known by names ([`LiftedSpec::own`]).
    p: Vec<Vec<f64>>,
    /// Each cell's initial state, in canonical order.
    pub u0: Vec<Vec<f64>>,
    /// Each cell's supplied values that an `ic` equation reads.
    ic: Vec<Map<String, Value>>,
    /// The components that are not lifted, when they have states.
    pub host: Option<HostPlan<T>>,
    /// The streams the run writes, of the whole field.
    output: Option<Output>,
}

/// Loads the lifted plan in the directory `dir`.
pub fn load_lifted_plan<T: Scalar>(dir: &Path, data: &DataOptions) -> Result<LiftedPlan<T>, Error> {
    load(LiftedFiles::Dir(dir), data, &[])
}

/// [`load_lifted_plan`], each cell with values of its own of the array
/// parameters `names` too, which [`LiftedSpec::set`] sets.
pub fn load_lifted_plan_with_array_inputs<T: Scalar>(
    dir: &Path,
    data: &DataOptions,
    names: &[String],
) -> Result<LiftedPlan<T>, Error> {
    load(LiftedFiles::Dir(dir), data, names)
}

/// [`load_lifted_plan`] of a plan held in memory, its files by their paths
/// relative to the plan directory.
pub fn load_lifted_plan_files<T: Scalar>(
    files: &BTreeMap<String, Vec<u8>>,
    data: &DataOptions,
) -> Result<LiftedPlan<T>, Error> {
    load(LiftedFiles::Memory(files), data, &[])
}

/// [`load_lifted_plan_with_array_inputs`] of a plan held in memory.
pub fn load_lifted_plan_files_with_array_inputs<T: Scalar>(
    files: &BTreeMap<String, Vec<u8>>,
    data: &DataOptions,
    names: &[String],
) -> Result<LiftedPlan<T>, Error> {
    load(LiftedFiles::Memory(files), data, names)
}

/// Whether the plan in the directory `dir` is a lifted one.
pub fn is_lifted(dir: &Path) -> Result<bool, Error> {
    Ok(LiftedFiles::Dir(dir).plan()?.get("lifts").is_some())
}

/// The values of one parameter of the cell: its own shape, and one value of
/// that shape for the run or one per cell, the cells fastest.
struct Values {
    per_cell: bool,
    shape: Vec<usize>,
    values: Vec<f64>,
}

impl Values {
    /// The parameter's values at the cell `c` of `cells`, column-major.
    fn at(&self, c: usize, cells: usize) -> impl Iterator<Item = f64> + '_ {
        let (first, step) = if self.per_cell { (c, cells) } else { (0, 1) };
        self.values.iter().copied().skip(first).step_by(step)
    }
}

fn load<T: Scalar>(
    files: LiftedFiles<'_>,
    data: &DataOptions,
    array_names: &[String],
) -> Result<LiftedPlan<T>, Error> {
    let cfg = |m: String| Error::Config(m);
    let plan = files.plan()?;
    let output = crate::planned::planned_output(&plan, matches!(files, LiftedFiles::Memory(_)))?;
    let entries: Vec<Lift> = match plan.get("lifts") {
        Some(v) => {
            serde_json::from_value(v.clone()).map_err(|e| cfg(format!("plan.json: lifts: {e}")))?
        }
        None => return Err(cfg("plan.json: the plan has no entry lifts".into())),
    };
    let [lift] = <[Lift; 1]>::try_from(entries)
        .map_err(|e| cfg(format!("plan.json: {} entries of lifts, not one", e.len())))?;
    let cells: usize = lift.axes.iter().map(|a| a.size).product();
    if lift.axes.is_empty() || cells == 0 {
        return Err(cfg("plan.json: lifts names no cell".into()));
    }
    let tspan = match (plan["time"]["start"].as_f64(), plan["time"]["end"].as_f64()) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(cfg("plan.json: no time interval".into())),
    };
    if let Some(host) = &lift.host {
        if !host.is_object() {
            return Err(cfg("plan.json: lifts: host is not a plan".into()));
        }
    } else if lift.pieces.is_some()
        || lift.outputs.is_some()
        || lift.following.is_some()
        || !lift.shared_states.is_empty()
    {
        return Err(cfg(
            "plan.json: lifts has pieces, outputs, following or shared states, and no host".into(),
        ));
    }
    let names = lift.following.iter().flat_map(|f| &f.steps);
    let names = names.flat_map(|s| s.outputs.variables.keys().cloned());
    let steps = lift.following.iter().flat_map(|f| &f.steps);
    let sources = steps.filter_map(|s| Some(&s.inputs.as_ref()?.document));
    let documents_read = lift.following.iter().flat_map(|f| f.documents.keys());
    let documents_read = documents_read
        .chain(sources)
        .map(|path| Ok(crate::planned::profile_name(&within_host(path)?)))
        .collect::<Result<_, Error>>()?;
    let following = Following::new(names.collect(), documents_read);
    let late = late_shapes(files, &lift)?;
    let host = match &lift.host {
        Some(_) => Some(load_host::<T>(files, &lift, data, &following)?),
        None => None,
    };
    let inputs = match (&lift.inputs, &host) {
        (Some(inputs), Some((host, _))) => {
            let lead: Vec<usize> = lift.axes.iter().map(|a| a.size).collect();
            let eval = crossing(host, &inputs.document)?;
            let (u, p) = (&host.plan.problem.u0, &host.plan.problem.p);
            let _scope = ParamScope::enter_with_binding_buffers(p, true);
            let values = eval
                .values(u, p, tspan.0)
                .map_err(|e| cfg(format!("{}: at the initial state: {e}", inputs.document)))?;
            let extents = files.frozen_extents(&inputs.document)?;
            supplied(inputs, &lead, |state| {
                let k = place(state)?;
                Some((extents.get(state)?.clone(), values.get(k)?.clone()))
            })?
        }
        (Some(inputs), None) => evaluate(files, inputs, &lift.axes, data, tspan)?,
        (None, _) => BTreeMap::new(),
    };
    let arrays: Vec<String> = inputs
        .iter()
        .map(|(name, v)| (name, &v.shape))
        .chain(&late)
        .filter(|(_, shape)| !shape.is_empty())
        .map(|(name, _)| name)
        .chain(array_names)
        .cloned()
        .collect();
    let crossings = documents(&lift, false)?;
    let side: LoadedSide<T> = files.cell(data, &arrays, &crossings)?;
    let cell = &side.plan;
    cell.timeline.check_array_inputs(array_names)?;
    if !cell.timeline.refresh_times().is_empty() || plan.get("forcing").is_some() {
        return Err(Error::Unimplemented(
            "a lifted component fed by data (spec/plan.md §7.8)".into(),
        ));
    }
    let p = parameters(cell, &inputs, cells)?;
    let ic = initial_values(cell, &inputs, cells);
    let mut u0 = initial_states(cell, &ic)?;
    let host = match host {
        Some((host, extents)) => {
            let shapes = inputs
                .iter()
                .map(|(name, v)| (name.clone(), v.shape.clone()));
            let shapes = shapes.chain(late).collect();
            let host = join(&lift, host, &extents, &side, &shapes, cells)?;
            if let Some(cells) = &host.cells {
                following.set_source(cells.clone(), &host.plan.problem.extents);
            }
            Some(host)
        }
        None => None,
    };
    if let Some(host) = &host {
        let from = &host.plan.problem.u0;
        for state in host.shared.iter().filter(|s| s.started) {
            for (c, u) in u0.iter_mut().enumerate() {
                for (d, x) in u[state.cell.clone()].iter_mut().enumerate() {
                    *x = from[state.host + d * cells + c];
                }
            }
        }
    }
    if let Some(output) = &output {
        let host = host.as_ref().map(|h| &h.plan.problem);
        check_output(output, tspan, &lift.axes, &cell.problem, host)?;
    }
    Ok(LiftedPlan {
        output,
        cell: side.plan,
        axes: lift.axes,
        components: lift.components,
        p,
        u0,
        ic,
        host,
    })
}

/// The checks of a plan's `output` against the whole field's states.
fn check_output<T: Scalar>(
    output: &Output,
    tspan: (f64, f64),
    axes: &[Axis],
    cell: &crate::toy::ToyProblem<T>,
    host: Option<&crate::toy::ToyProblem<T>>,
) -> Result<(), Error> {
    let mut lengths: BTreeMap<String, usize> = BTreeMap::new();
    let mut shapes = BTreeMap::new();
    let lead: Vec<String> = axes.iter().map(|a| a.index_set.clone()).collect();
    lengths.extend(axes.iter().map(|a| (a.index_set.clone(), a.size)));
    for (problem, lead) in host
        .map(|h| (h, &[][..]))
        .into_iter()
        .chain([(cell, &lead[..])])
    {
        for (name, (_, extents)) in &problem.extents {
            let Some(own) = problem.shapes.get(name) else {
                continue;
            };
            lengths.extend(own.iter().cloned().zip(extents.iter().copied()));
            shapes.insert(name.clone(), [lead, &own[..]].concat());
        }
    }
    crate::output::validate(output, tspan, &shapes, &lengths)
}

/// The place of the value the state `FrozenEval.frozen_m` holds.
fn place(state: &str) -> Option<usize> {
    let m = state.strip_prefix("FrozenEval.frozen_")?;
    m.parse::<usize>().ok()?.checked_sub(1)
}

/// The path within its own plan of a document the host evaluates.
fn within_host(document: &str) -> Result<String, Error> {
    let prefix = earthsci_integrator_planner::lift::HOST_DOCUMENTS;
    match document.strip_prefix(prefix) {
        Some(name) => Ok(format!("derived/{name}")),
        None => Err(Error::Config(format!(
            "plan.json: lifts: {document} is not a document of the host"
        ))),
    }
}

/// The crossing documents that the host, or the cell, evaluates.
fn documents(lift: &Lift, host: bool) -> Result<Vec<String>, Error> {
    let mut out = Vec::new();
    if lift.host.is_none() {
        return Ok(out);
    }
    if host {
        for d in lift.inputs.iter().map(|i| &i.document) {
            out.push(within_host(d)?);
        }
        for inputs in late_inputs(lift) {
            out.push(within_host(&inputs.document)?);
        }
    } else {
        let steps = lift.following.iter().flat_map(|f| &f.steps);
        let outputs = lift.outputs.iter().chain(steps.map(|s| &s.outputs));
        out.extend(outputs.map(|o| o.document.clone()));
    }
    for piece in lift.pieces.iter().flatten() {
        if let PieceEntry::Map(m) = piece {
            match (host, of_host(&m.from)?) {
                (true, true) => out.push(within_host(&m.document)?),
                (false, false) => out.push(m.document.clone()),
                _ => {}
            }
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

/// The inputs of the entry `following`: of its steps and of its own.
fn late_inputs(lift: &Lift) -> impl Iterator<Item = &LateInputs> {
    let following = lift.following.iter();
    following.flat_map(|f| {
        f.steps
            .iter()
            .filter_map(|s| s.inputs.as_ref())
            .chain(&f.inputs)
    })
}

/// The own shape of each of those inputs.
fn late_shapes(files: LiftedFiles<'_>, lift: &Lift) -> Result<BTreeMap<String, Vec<usize>>, Error> {
    let mut shapes = BTreeMap::new();
    for inputs in late_inputs(lift) {
        let extents = files.frozen_extents(&inputs.document)?;
        for (name, input) in &inputs.parameters {
            let shape = extents.get(&input.value).ok_or_else(|| {
                Error::Config(format!(
                    "{}: it has no state {}",
                    inputs.document, input.value
                ))
            })?;
            let lead = if input.per_cell { lift.axes.len() } else { 0 };
            let sizes = lift.axes.iter().take(lead).map(|a| a.size);
            if shape.len() < lead || !sizes.eq(shape[..lead].iter().copied()) {
                return Err(Error::Config(format!(
                    "{}: {} has the extents {shape:?}, which do not start with the lift axes'",
                    inputs.document, input.value
                )));
            }
            shapes.insert(name.clone(), shape[lead..].to_vec());
        }
    }
    Ok(shapes)
}

/// The document `path` (its file in the plan directory) of the host's.
fn crossing<T: Scalar>(host: &LoadedSide<T>, path: &str) -> Result<Arc<dyn FrozenEval>, Error> {
    Ok(Arc::clone(&host.crossings[&within_host(path)?]))
}

/// Loads the host's plan, the cells' variables it reads as array parameters
/// held in its parameter vector, with those variables' extents.
#[allow(clippy::type_complexity)]
fn load_host<T: Scalar>(
    files: LiftedFiles<'_>,
    lift: &Lift,
    data: &DataOptions,
    following: &Arc<Following>,
) -> Result<(LoadedSide<T>, BTreeMap<String, Vec<usize>>), Error> {
    if let Some(evaluated) = lift
        .inputs
        .iter()
        .map(|i| &i.evaluated)
        .find(|e| *e != "piece")
    {
        return Err(Error::Config(format!(
            "plan.json: lifts: the inputs are evaluated {evaluated:?}, and beside a host they are \"piece\""
        )));
    }
    let mut extents = BTreeMap::new();
    let steps = lift.following.iter().flat_map(|f| &f.steps);
    for outputs in lift.outputs.iter().chain(steps.map(|s| &s.outputs)) {
        let own = files.frozen_extents(&outputs.document)?;
        for (name, state) in &outputs.variables {
            let own = own.get(state).ok_or_else(|| {
                Error::Config(format!("{}: it has no state {state}", outputs.document))
            })?;
            let lead = lift.axes.iter().map(|a| a.size);
            extents.insert(name.clone(), lead.chain(own.iter().copied()).collect());
        }
    }
    let arrays: Vec<String> = extents.keys().cloned().collect();
    let host = files.host(data, &arrays, &documents(lift, true)?, following)?;
    Ok((host, extents))
}

/// Puts the sides together: where each value that crosses goes.
fn join<T: Scalar>(
    lift: &Lift,
    mut host: LoadedSide<T>,
    extents: &BTreeMap<String, Vec<usize>>,
    cell: &LoadedSide<T>,
    shapes: &BTreeMap<String, Vec<usize>>,
    cells: usize,
) -> Result<HostPlan<T>, Error> {
    let cfg = |m: String| Error::Config(format!("plan.json: lifts: {m}"));
    // Whatever reads a value that follows the host's state, but takes it from
    // no step, reads no number.
    for step in lift.following.iter().flat_map(|f| &f.steps) {
        for name in step.outputs.variables.keys() {
            if let Some(at) = slots(&host.plan, name, &extents[name])? {
                host.plan.problem.p[at].fill(f64::NAN);
            }
        }
    }
    let value = |state: &String| place(state).ok_or_else(|| cfg(format!("no value {state}")));
    let feed = |document: &String, parameters: &BTreeMap<String, Input>| -> Result<Feed, Error> {
        let mut values = Vec::new();
        for (name, input) in parameters {
            if let Some(at) = slots(&cell.plan, name, &shapes[name])? {
                values.push((value(&input.value)?, at, input.per_cell));
            }
        }
        Ok(Feed {
            eval: crossing(&host, document)?,
            document: document.clone(),
            values,
        })
    };
    let inputs = lift.inputs.as_ref();
    let inputs = inputs
        .map(|i| feed(&i.document, &i.parameters))
        .transpose()?;
    let of_step = |i: &LateInputs| feed(&i.document, &i.parameters);
    let late = lift.following.as_ref().and_then(|f| f.inputs.as_ref());
    let late = late.map(of_step).transpose()?;
    let mut steps = Vec::new();
    for step in lift.following.iter().flat_map(|f| &f.steps) {
        let outputs = &step.outputs;
        let mut values = Vec::new();
        for (name, state) in &outputs.variables {
            let own = extents[name][lift.axes.len()..].iter().product();
            values.push((name.clone(), value(state)?, own));
        }
        steps.push(Step {
            inputs: step.inputs.as_ref().map(of_step).transpose()?,
            outputs: Arc::clone(&cell.crossings[&outputs.document]),
            document: outputs.document.clone(),
            values,
        });
    }
    let mut outputs = None;
    if let Some(entry) = &lift.outputs {
        let mut values = Vec::new();
        for (name, state) in &entry.variables {
            if let Some(at) = slots(&host.plan, name, &extents[name])? {
                values.push((value(state)?, at, true));
            }
        }
        outputs = Some(Feed {
            eval: Arc::clone(&cell.crossings[&entry.document]),
            document: entry.document.clone(),
            values,
        });
    }
    let states = |plan: &LoadedPlan<T>, m: &MapEntry, times: usize| -> Result<Vec<_>, Error> {
        let mut values = Vec::new();
        for (target, state) in &m.states {
            let Some((start, own)) = plan.problem.extents.get(target) else {
                return Err(cfg(format!(
                    "the map {} sets {target}, which is no state",
                    m.map
                )));
            };
            let n: usize = own.iter().product();
            if !n.is_multiple_of(times) {
                return Err(cfg(format!(
                    "{target} has {n} elements, not one part per cell"
                )));
            }
            values.push((value(state)?, *start..start + n, true));
        }
        Ok(values)
    };
    let mut pieces = Vec::new();
    for piece in lift.pieces.iter().flatten() {
        pieces.push(match piece {
            PieceEntry::Children(c) => {
                let range = c.children[0]..c.children[1];
                if of_host(&c.of)? {
                    Piece::Host(range)
                } else {
                    Piece::Cells(range)
                }
            }
            PieceEntry::Map(m) => match (of_host(&m.from)?, of_host(&m.to)?) {
                (true, false) => Piece::ToCells(Feed {
                    eval: crossing(&host, &m.document)?,
                    document: m.document.clone(),
                    values: states(&cell.plan, m, 1)?,
                }),
                (false, true) => Piece::ToHost(Feed {
                    eval: Arc::clone(&cell.crossings[&m.document]),
                    document: m.document.clone(),
                    values: states(&host.plan, m, cells)?,
                }),
                _ => return Err(cfg(format!("the map {} does not cross the lift", m.map))),
            },
        });
    }
    let mut shared = Vec::new();
    if let Some(name) = (lift.started_states.iter()).find(|x| !lift.shared_states.contains(x)) {
        return Err(cfg(format!("{name} is started by the host and not shared")));
    }
    for name in &lift.shared_states {
        let places = |plan: &LoadedPlan<T>| plan.problem.extents.get(name).cloned();
        let (Some((host, whole)), Some((at, own))) = (places(&host.plan), places(&cell.plan))
        else {
            return Err(cfg(format!("{name} is not a state of both sides")));
        };
        let lead = lift.axes.iter().map(|a| a.size);
        if !lead.chain(own.iter().copied()).eq(whole.iter().copied()) {
            return Err(cfg(format!(
                "the shared state {name} has the extents {whole:?} beside a cell's {own:?}"
            )));
        }
        let cell = at..at + own.iter().product::<usize>();
        let started = lift.started_states.contains(name);
        shared.push(Shared {
            host,
            cell,
            started,
        });
    }
    let cells = match &lift.following {
        None => None,
        Some(following) => {
            let mut documents = HashMap::new();
            for (path, of) in &following.documents {
                if let Some(k) = of.iter().find(|k| **k >= steps.len()) {
                    return Err(cfg(format!(
                        "{path} has the step {k}, which the plan does not have"
                    )));
                }
                documents.insert(
                    crate::planned::profile_name(&within_host(path)?),
                    of.clone(),
                );
            }
            let mut invariant: HashMap<String, OnceSteps> = HashMap::new();
            for e in &following.invariant {
                let of = following.documents.get(&e.document);
                if let Some(k) = e.steps.iter().find(|k| !of.is_some_and(|o| o.contains(k))) {
                    return Err(cfg(format!(
                        "following: invariant gives {} the step {k}, which it does not take",
                        e.document
                    )));
                }
                let label = crate::planned::profile_name(&within_host(&e.document)?);
                let steps = e.steps.iter().map(|&k| (k, e.node.clone(), e.evaluated));
                let document = invariant.len();
                let of = invariant.entry(label).or_insert_with(|| OnceSteps {
                    document,
                    steps: Vec::new(),
                });
                of.steps.extend(steps);
            }
            let names = &cell.plan.problem.param_names;
            Some(Arc::new(CellsAtState {
                steps,
                invariant,
                documents,
                shared: shared.clone(),
                arrays: crate::schedule::has_array_parameters(names),
                disagreed: Mutex::default(),
                own: RwLock::default(),
                lending: Mutex::new(()),
                cells: RwLock::new(Vec::new()),
            }))
        }
    };
    Ok(HostPlan {
        plan: host.plan,
        inputs,
        outputs,
        late,
        cells,
        shared,
        pieces,
    })
}

/// The values of the cell's supplied parameters, evaluated once.
fn evaluate(
    files: LiftedFiles<'_>,
    inputs: &Inputs,
    axes: &[Axis],
    data: &DataOptions,
    tspan: (f64, f64),
) -> Result<BTreeMap<String, Values>, Error> {
    let cfg = |m: String| Error::Config(format!("{}: {m}", inputs.document));
    if inputs.evaluated != "start" {
        return Err(cfg(format!(
            "it is evaluated {:?}, which this runtime does not know",
            inputs.evaluated
        )));
    }
    let mut states = files.evaluate(&inputs.document, data, tspan)?;
    let lead: Vec<usize> = axes.iter().map(|a| a.size).collect();
    supplied(inputs, &lead, |state| states.remove(state))
}

/// The values of the cell's supplied parameters, `state` giving the extents
/// and the values of each state of the inputs document.
fn supplied(
    inputs: &Inputs,
    lead: &[usize],
    mut state: impl FnMut(&str) -> Option<(Vec<usize>, Vec<f64>)>,
) -> Result<BTreeMap<String, Values>, Error> {
    let cfg = |m: String| Error::Config(format!("{}: {m}", inputs.document));
    let mut out = BTreeMap::new();
    for (name, input) in &inputs.parameters {
        let (mut shape, values) = state(&input.value)
            .ok_or_else(|| cfg(format!("it has no state {} for {name}", input.value)))?;
        if input.per_cell {
            if !shape.starts_with(lead) {
                return Err(cfg(format!(
                    "{} has the extents {shape:?}, which do not start with the lift axes' {lead:?}",
                    input.value
                )));
            }
            shape.drain(..lead.len());
        }
        out.insert(
            name.clone(),
            Values {
                per_cell: input.per_cell,
                shape,
                values,
            },
        );
    }
    Ok(out)
}

/// Every cell's parameters: the plan's, with the supplied ones at the cell.
fn parameters<T: Scalar>(
    cell: &LoadedPlan<T>,
    inputs: &BTreeMap<String, Values>,
    cells: usize,
) -> Result<Vec<Vec<f64>>, Error> {
    let mut out = vec![cell.problem.p.clone(); cells];
    for (name, value) in inputs {
        let Some(range) = slots(cell, name, &value.shape)? else {
            continue;
        };
        for (c, p) in out.iter_mut().enumerate() {
            for (slot, x) in p[range.clone()].iter_mut().zip(value.at(c, cells)) {
                *slot = x;
            }
        }
    }
    Ok(out)
}

/// Where the parameter vector of `plan` holds the parameter `name`, supplied
/// from the other side of the lift in the extents `shape`; `None` for an
/// array none of its documents reads.
fn slots<T: Scalar>(
    plan: &LoadedPlan<T>,
    name: &str,
    shape: &[usize],
) -> Result<Option<Range<usize>>, Error> {
    let names = &plan.problem.param_names;
    if let Some(why) = plan.timeline.fixed(name).filter(|_| !shape.is_empty()) {
        return Err(Error::Unimplemented(format!(
            "{name} is supplied per cell of the lift, and {why} reads its default when the plan is loaded"
        )));
    }
    let n = shape.iter().product();
    if shape.is_empty() {
        let i = names.iter().position(|x| x == name).ok_or_else(|| {
            Error::Config(format!(
                "plan.json: lifts supplies {name}, which is no parameter of the cell"
            ))
        })?;
        Ok(Some(i..i + 1))
    } else if names.contains(&increment_element(name, 0)) {
        let range = increment_range(names, name, n).ok_or_else(|| {
            Error::Config(format!(
                "plan.json: lifts supplies {name} with {n} elements, not the parameter's"
            ))
        })?;
        Ok(Some(range))
    } else {
        Ok(None)
    }
}

/// Where a parameter vector holds the scalar or array parameter `name`.
fn parameter_place(params: &[String], name: &str) -> Option<Range<usize>> {
    if let Some(i) = params.iter().position(|n| n == name) {
        return Some(i..i + 1);
    }
    let first = increment_element(name, 0);
    let start = params.iter().position(|n| *n == first)?;
    let elements = params[start..].iter().enumerate();
    let elements = elements.take_while(|(i, n)| **n == increment_element(name, *i));
    Some(start..start + elements.count())
}

/// Every cell's supplied parameters that an `ic` equation reads.
fn initial_values<T: Scalar>(
    cell: &LoadedPlan<T>,
    inputs: &BTreeMap<String, Values>,
    cells: usize,
) -> Vec<Map<String, Value>> {
    let read = |name: &String| {
        let initial = cell.initial.as_ref();
        initial.is_some_and(|i| i.ic_reads.contains(name))
    };
    let read: Vec<_> = inputs.iter().filter(|(name, _)| read(name)).collect();
    (0..cells)
        .map(|c| {
            read.iter()
                .map(|(name, v)| {
                    let x: Vec<f64> = v.at(c, cells).collect();
                    ((*name).clone(), nested(&x, &v.shape, 0, 1))
                })
                .collect()
        })
        .collect()
}

/// Every cell's initial state: the plan's, or where an `ic` equation reads a
/// supplied parameter the one EarthSciAST gives with the cell's values, built
/// once for each distinct set of them.
fn initial_states<T: Scalar>(
    cell: &LoadedPlan<T>,
    ic: &[Map<String, Value>],
) -> Result<Vec<Vec<f64>>, Error> {
    let mut built: HashMap<String, Vec<f64>> = HashMap::new();
    ic.iter()
        .map(|values| {
            let Some(initial) = cell.initial.as_ref().filter(|_| !values.is_empty()) else {
                return Ok(cell.problem.u0.clone());
            };
            let key = Value::Object(values.clone()).to_string();
            if let Some(u) = built.get(&key) {
                return Ok(u.clone());
            }
            let u = initial.with_defaults(values)?;
            built.insert(key, u.clone());
            Ok(u)
        })
        .collect()
}

/// Column-major values as a document writes a `default`: nested arrays, the
/// first index outermost.
pub(crate) fn nested(x: &[f64], shape: &[usize], at: usize, stride: usize) -> Value {
    match shape {
        [] => Value::from(x[at]),
        [n, rest @ ..] => (0..*n)
            .map(|i| nested(x, rest, at + i * stride, stride * n))
            .collect(),
    }
}

fn scalars<T: Scalar>(x: &[f64]) -> Vec<T> {
    x.iter().map(|&x| T::from_f64(x)).collect()
}

/// The cells a macro step takes through the schedule together unless
/// [`LiftedSpec::set_chunk`] says otherwise (spec/plan.md §7.8).
const DEFAULT_CHUNK: usize = 1;

/// A run of a lifted plan. Its run-time options (threads, lanes) are those of
/// [`spec`](Self::spec), one cell's run.
pub struct LiftedSpec<T: Scalar> {
    pub spec: RunSpec<T>,
    axes: Vec<Axis>,
    components: Vec<String>,
    cells: Vec<Cell<T>>,
    initial: Option<InitialStates>,
    timeline: Arc<ForcingTimeline>,
    chunk: usize,
    host: Option<Host<T>>,
    /// The elements of the parameters that may differ between the cells, in
    /// order and apart: those the host gives each cell and those a caller
    /// names in [`set`](Self::set). A run adds those of its
    /// [`step_inputs`](Self::step_inputs) and those a map writes. Nothing else
    /// changes a cell's parameters: the cells have the plan's one value of
    /// every other.
    own: Vec<Range<usize>>,
    /// The times the run reports the state at, after the first.
    times: Vec<f64>,
    /// The streams it writes, of the whole field.
    output: Option<Output>,
}

/// The run of the components that are not lifted: one plan over the whole
/// field, which takes the macro steps the cells take.
struct Host<T: Scalar> {
    spec: RunSpec<T>,
    start: Start<T>,
    initial: Option<InitialStates>,
    timeline: Arc<ForcingTimeline>,
    inputs: Option<Feed>,
    outputs: Option<Feed>,
    late: Option<Feed>,
    cells: Option<Arc<CellsAtState<T>>>,
    shared: Vec<Shared>,
    pieces: Vec<Piece>,
}

/// Parameters every cell is given before each macro step
/// ([`LiftedSpec::step_inputs`]).
#[derive(Debug, Clone)]
pub struct StepInputs {
    places: Vec<Range<usize>>,
    width: usize,
}

impl StepInputs {
    /// The number of values a cell takes at a step: every parameter's, one
    /// parameter after another as they were named, an array column-major.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Each parameter's number of values, as they were named.
    pub fn lens(&self) -> impl Iterator<Item = usize> + '_ {
        self.places.iter().map(Range::len)
    }

    fn set(&self, mut row: &[f64], p: &mut [f64]) {
        for place in &self.places {
            let (values, rest) = row.split_at(place.len());
            p[place.clone()].copy_from_slice(values);
            row = rest;
        }
    }
}

/// Writes the values of the cells it is asked for
/// ([`LiftedSpec::step_values`]).
pub type StepFill<'s> = Box<dyn FnMut(&StepCells, &mut [f64]) -> Result<(), String> + 's>;

/// Writes one cell's states as JSON ([`LiftedSpec::cell_states`]).
#[derive(Debug, Clone)]
pub struct CellStates {
    states: Vec<(String, Range<usize>)>,
    axes: Vec<Axis>,
}

impl CellStates {
    /// The state `u` of the cell `c` at the time `t`: `{"t": t, "cell": [its
    /// index on each lift axis, from 1], "states": {name: [...], ...}}`, each
    /// state column-major.
    pub fn json(&self, t: f64, c: usize, u: &[f64]) -> Value {
        let states = self.states.iter();
        let states: Map<String, Value> = states
            .map(|(name, at)| (name.clone(), Value::from(&u[at.clone()])))
            .collect();
        serde_json::json!({"t": t, "cell": indices(&self.axes, c), "states": states})
    }
}

/// The index of the cell `c` on each lift axis, from 1.
fn indices(axes: &[Axis], c: usize) -> Vec<usize> {
    let index = |rest: &mut usize, a: &Axis| {
        let i = *rest % a.size + 1;
        *rest /= a.size;
        Some(i)
    };
    axes.iter().scan(c, index).collect()
}

/// The cells whose inputs [`LiftedSpec::forward_with`] asks for.
#[derive(Debug, Clone, PartialEq)]
pub struct StepCells {
    /// The macro step, counted from zero, and the time it starts at.
    pub step: usize,
    pub t: f64,
    pub cells: Range<usize>,
}

/// What a cell starts from.
struct Cell<T> {
    /// The plan's state and parameters, which cells that have the same share.
    plan: Arc<(Vec<f64>, Vec<f64>)>,
    /// Those [`LiftedSpec::set`] gave it in their place.
    set: Option<Start<T>>,
    ic: Map<String, Value>,
}

/// A cell's initial state and its parameters.
type Start<T> = (Vec<T>, Vec<f64>);

impl<T: Scalar> Cell<T> {
    fn start(&self) -> Start<T> {
        match &self.set {
            Some(set) => set.clone(),
            None => (scalars(&self.plan.0), self.plan.1.clone()),
        }
    }
}

/// The result of a run of a lifted plan.
#[derive(Debug, Clone)]
pub struct LiftedRun<T> {
    /// `(t, u)` at each output time, `u` the whole field: element `d` of the
    /// cell's canonical order at cell `c` of `n` is `u[d * n + c]`. Every
    /// state is then column-major over the lift axes followed by its own
    /// (spec/plan.md §7.8).
    pub outputs: Vec<(f64, Vec<T>)>,
    /// `(t, u)` at each output time of the components that are not lifted, in
    /// their own canonical order; empty when they have no states.
    pub host_outputs: Vec<(f64, Vec<T>)>,
    /// Accepted and rejected steps and right-hand-side calls, summed over the
    /// cells.
    pub accepted: u64,
    pub rejected: u64,
    pub rhs_calls: u64,
}

/// Refuses what a run of a lifted plan does not take yet, on either side.
fn check_spec<T: Scalar>(spec: &RunSpec<T>) -> Result<(), Error> {
    for (what, present) in [
        ("step.limits", spec.limits.is_some()),
        ("restart files", spec.restart.is_some()),
        ("an adjoint", spec.functional.is_some()),
        (
            "the xla_step backend",
            spec.backend == crate::xla_step::StepBackend::XlaStep,
        ),
    ] {
        if present {
            return Err(Error::Unimplemented(format!(
                "{what} in a run of a lifted plan (spec/plan.md §7.8)"
            )));
        }
    }
    Ok(())
}

impl<T: Scalar> Host<T> {
    fn new(host: HostPlan<T>, cell: &RunSpec<T>, stops: &[f64]) -> Result<Self, Error> {
        let plan = host.plan;
        let start = (scalars(&plan.problem.u0), plan.problem.p.clone());
        let spec = RunSpec::with_problem(plan.problem, &plan.run_config, plan.tspan, Some(stops))?;
        check_spec(&spec)?;
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        if !same(&spec.bounds, &cell.bounds) {
            return Err(Error::Unimplemented(
                "macro steps of the components that are not lifted that differ from the cells' (spec/plan.md §7.8)".into(),
            ));
        }
        // Every child runs once, in the order of its side.
        for (side, n) in [
            (true, spec.schedule.root_children()),
            (false, cell.schedule.root_children()),
        ] {
            let mut next = 0;
            for piece in &host.pieces {
                match piece {
                    Piece::Host(r) if side => {
                        next = if r.start == next { r.end } else { usize::MAX }
                    }
                    Piece::Cells(r) if !side => {
                        next = if r.start == next { r.end } else { usize::MAX }
                    }
                    _ => {}
                }
            }
            if next != n {
                return Err(Error::Config(
                    "plan.json: lifts: pieces do not run every node of the schedules once, in their order".into(),
                ));
            }
        }
        for piece in &host.pieces {
            match piece {
                Piece::Host(r) => spec.schedule.check_cut(r.start)?,
                Piece::Cells(r) => cell.schedule.check_cut(r.start)?,
                Piece::ToCells(_) | Piece::ToHost(_) => {}
            }
        }
        check_fixed_parameters(&spec.problem, &start.1)?;
        Ok(Host {
            spec,
            start,
            initial: plan.initial,
            timeline: plan.timeline,
            inputs: host.inputs,
            outputs: host.outputs,
            late: host.late,
            cells: host.cells,
            shared: host.shared,
            pieces: host.pieces,
        })
    }
}

/// The start `plan` of a run of `spec` with `values` as its variables'
/// defaults ([`LiftedSpec::set`]); `ic` holds the values an `ic` equation
/// reads that are not the plan's.
///
/// The elements `started` keep the plan's values unless `values` names them.
fn start_with<T: Scalar>(
    spec: &RunSpec<T>,
    initial: Option<&InitialStates>,
    timeline: &ForcingTimeline,
    plan: (Vec<f64>, Vec<f64>),
    ic: &Map<String, Value>,
    values: &Map<String, Value>,
    started: &[Range<usize>],
) -> Result<Start<T>, Error> {
    let problem = &spec.problem;
    let (mut u, mut p) = plan;
    if let Some(initial) = initial {
        let read = values.iter().filter(|(n, _)| initial.ic_reads.contains(*n));
        let read: Vec<_> = read.map(|(n, v)| (n.clone(), v.clone())).collect();
        if !read.is_empty() {
            let mut defaults = ic.clone();
            defaults.extend(read);
            let plan = std::mem::replace(&mut u, initial.with_defaults(&defaults)?);
            for at in started {
                u[at.clone()].copy_from_slice(&plan[at.clone()]);
            }
        }
    }
    for (name, value) in values {
        let bad = |m: String| Error::Config(format!("{name}: {m}"));
        let x = crate::serve::flatten(value).map_err(bad)?;
        let slots = if let Some((start, ext)) = problem.extents.get(name) {
            &mut u[*start..start + ext.iter().product::<usize>()]
        } else if let Some(i) = problem.param_names.iter().position(|n| n == name) {
            &mut p[i..i + 1]
        } else if let Some(range) = increment_range(&problem.param_names, name, x.len()) {
            if let Some(why) = timeline.fixed(name) {
                return Err(bad(format!(
                    "{why} reads its default when the plan is loaded"
                )));
            }
            &mut p[range]
        } else {
            return Err(bad(format!(
                "no state, scalar parameter or array parameter named at the load has this name and {} values",
                x.len()
            )));
        };
        if slots.len() != x.len() {
            return Err(bad(format!(
                "{} values for {} elements",
                x.len(),
                slots.len()
            )));
        }
        slots.copy_from_slice(&x);
    }
    let u = scalars(&u);
    check_fixed_parameters(&spec.problem, &p)?;
    spec.check_initial_state(&u)?;
    Ok((u, p))
}

impl<T: Scalar> LiftedSpec<T> {
    /// The run of the loaded plan, with outputs at `saveat` as
    /// [`RunSpec::with_problem`] takes them.
    pub fn new(plan: LiftedPlan<T>, saveat: Option<&[f64]>) -> Result<Self, Error> {
        let cell = plan.cell;
        let mut output = plan.output;
        let end = [cell.tspan.1];
        let times = match (&output, saveat) {
            (Some(o), _) if o.stream_only => &end[..],
            (_, Some(times)) => times,
            (Some(o), None) => &o.times,
            (None, None) => &end,
        };
        let mut times = times.to_vec();
        times.sort_by(f64::total_cmp);
        // Both sides land on every time the run writes at, and on those the
        // host's data changes at, so that they take the same macro steps.
        let mut stops = times.clone();
        if let Some(host) = &plan.host {
            stops.extend(host.plan.timeline.refresh_times());
            stops.sort_by(f64::total_cmp);
        }
        stops.dedup();
        if let Some(output) = &mut output {
            crate::output::merge_stops(&mut stops, output, true)?;
        }
        let spec = RunSpec::with_problem(cell.problem, &cell.run_config, cell.tspan, Some(&stops))?;
        check_spec(&spec)?;
        let host = match plan.host {
            Some(host) => Some(Host::new(host, &spec, &stops)?),
            None => None,
        };
        let mut cells: Vec<Cell<T>> = Vec::with_capacity(plan.p.len());
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        for ((u, p), ic) in plan.u0.into_iter().zip(plan.p).zip(plan.ic) {
            let last = cells.last().map(|c| &c.plan);
            let plan = match last.filter(|l| same(&l.0, &u) && same(&l.1, &p)) {
                Some(last) => Arc::clone(last),
                None => Arc::new((u, p)),
            };
            let set = None;
            cells.push(Cell { plan, set, ic });
        }
        let own = host.iter().flat_map(|h| {
            let late = h.cells.iter().flat_map(|c| &c.steps);
            let feeds = late.filter_map(|s| s.inputs.as_ref());
            let feeds = feeds.chain(&h.inputs).chain(&h.late);
            feeds.flat_map(Feed::per_cell)
        });
        let own = apart(own.collect());
        let out = LiftedSpec {
            own,
            spec,
            axes: plan.axes,
            components: plan.components,
            cells,
            initial: cell.initial,
            timeline: cell.timeline,
            chunk: DEFAULT_CHUNK,
            host,
            times,
            output,
        };
        for (c, cell) in out.cells.iter().enumerate() {
            let p = cell.set.as_ref().map_or(&cell.plan.1, |(_, p)| p);
            check_fixed_parameters(&out.spec.problem, p).map_err(|e| out.at_cell(c, e))?;
        }
        Ok(out)
    }

    /// [`set`](Self::set) for every cell, from an array with one object of
    /// values for each.
    pub fn set_all(&mut self, cells: &Value) -> Result<(), Error> {
        let cells = cells.as_array().map(Vec::as_slice).unwrap_or_default();
        if cells.len() != self.cells.len() {
            return Err(Error::Config(format!(
                "values for {} cells, and the lift has {}",
                cells.len(),
                self.cells.len()
            )));
        }
        for (c, values) in cells.iter().enumerate() {
            let values = values.as_object().ok_or_else(|| {
                self.at_cell(c, Error::Config("its values are not an object".into()))
            })?;
            self.set(c, values)?;
        }
        Ok(())
    }

    #[cfg(all(feature = "esio", not(target_arch = "wasm32")))]
    pub(crate) fn clear_starts(&mut self) {
        for cell in &mut self.cells {
            cell.set = None;
        }
    }

    /// Starts the cell `c` (the first lift axis fastest) from the plan with
    /// `values` as its variables' defaults: states, scalar parameters, and
    /// the array parameters named at the load, each a number or nested arrays
    /// with the first index outermost, as a request of [`crate::serve`]
    /// gives them. Values of an earlier call are not kept.
    pub fn set(&mut self, c: usize, values: &Map<String, Value>) -> Result<(), Error> {
        let (u, p) = self.start(c, values).map_err(|e| self.at_cell(c, e))?;
        self.cells[c].set = Some((u, p));
        let params = &self.spec.problem.param_names;
        let places: Vec<_> = (values.keys())
            .filter_map(|name| parameter_place(params, name))
            .filter(|at| {
                !self
                    .own
                    .iter()
                    .any(|o| o.start <= at.start && at.end <= o.end)
            })
            .collect();
        if !places.is_empty() {
            self.own.extend(places);
            self.own = apart(std::mem::take(&mut self.own));
        }
        Ok(())
    }

    /// Refuses the parameter `name` of the cell when the host supplies it: a
    /// run would replace any other value.
    fn check_free(&self, place: &Range<usize>, name: &str) -> Result<(), Error> {
        let supplied = self
            .host
            .iter()
            .flat_map(|h| h.inputs.iter().chain(&h.late));
        let mut supplied = supplied.flat_map(|f| &f.values);
        match supplied.any(|(_, at, _)| at.start < place.end && place.start < at.end) {
            true => Err(Error::Config(format!(
                "{name}: a component that is not lifted supplies it"
            ))),
            false => Ok(()),
        }
    }

    fn start(&self, c: usize, values: &Map<String, Value>) -> Result<Start<T>, Error> {
        let params = &self.spec.problem.param_names;
        for name in values.keys() {
            let first = increment_element(name, 0);
            if let Some(i) = params.iter().position(|n| n == name || *n == first) {
                self.check_free(&(i..i + 1), name)?;
            }
        }
        let cell = &self.cells[c];
        let plan = (*cell.plan).clone();
        let initial = self.initial.as_ref();
        let shared = self.host.iter().flat_map(|h| &h.shared);
        let started: Vec<_> = shared
            .filter(|s| s.started)
            .map(|s| s.cell.clone())
            .collect();
        let timeline = &self.timeline;
        start_with(
            &self.spec, initial, timeline, plan, &cell.ic, values, &started,
        )
    }

    /// [`set`](Self::set) for the components that are not lifted.
    pub fn set_host(&mut self, values: &Map<String, Value>) -> Result<(), Error> {
        let Some(host) = &mut self.host else {
            return Err(Error::Config(
                "the plan has no states of components that are not lifted".into(),
            ));
        };
        if self.cells.iter().any(|c| !c.ic.is_empty()) {
            return Err(Error::Unimplemented(
                "other values of the components that are not lifted, where a cell's initial state reads one of them".into(),
            ));
        }
        let started = host.shared.iter().any(|s| s.started);
        let reads = |n: &&String| {
            let initial = host.initial.as_ref();
            initial.is_some_and(|i| i.ic_reads.contains(*n))
        };
        if let Some(name) = values.keys().find(reads).filter(|_| started) {
            return Err(Error::Unimplemented(format!(
                "another value of {name}, which the start values of the cells may read"
            )));
        }
        let cell = &self.spec.problem.extents;
        if let Some(name) = values.keys().find(|n| cell.contains_key(*n)) {
            return Err(Error::Config(format!(
                "{name}: a state of the cells, which is set in each cell"
            )));
        }
        let problem = &host.spec.problem;
        let plan = (problem.u0.clone(), problem.p.clone());
        let initial = host.initial.as_ref();
        host.start = start_with(
            &host.spec,
            initial,
            &host.timeline,
            plan,
            &Map::new(),
            values,
            &[],
        )?;
        Ok(())
    }

    /// The parameters `steps` holds for each macro step, for
    /// [`forward_with`](Self::forward_with) and [`run_with`](Self::run_with):
    /// for each step an array with one object of parameters for each cell,
    /// every object with the names of the first, as [`set_all`](Self::set_all)
    /// takes them. `null` gives none.
    pub fn step_values<'s>(&self, steps: &'s Value) -> Result<(StepInputs, StepFill<'s>), Error> {
        if steps.is_null() {
            return Ok((self.step_inputs(&[])?, Box::new(|_, _| Ok(()))));
        }
        let given = steps.as_array().map_or(0, Vec::len);
        if given != self.steps() {
            return Err(Error::Config(format!(
                "inputs for {given} steps, and the run has {}",
                self.steps()
            )));
        }
        let first = steps[0][0].as_object();
        let names: Vec<String> = first.into_iter().flat_map(|v| v.keys().cloned()).collect();
        if names.is_empty() {
            // No fill calls will be made for zero-width inputs.
            for k in 0..given {
                let valid = steps[k].as_array().is_some_and(|row| {
                    row.len() == self.cells()
                        && row.iter().all(|v| v.as_object().is_some_and(Map::is_empty))
                });
                if !valid {
                    return Err(Error::Config(format!(
                        "step {k}: expected an empty object for each cell"
                    )));
                }
            }
        }
        let inputs = self.step_inputs(&names)?;
        let (cells, places) = (self.cells(), inputs.clone());
        let fill = move |at: &StepCells, rows: &mut [f64]| {
            let given = steps[at.step].as_array().map_or(0, Vec::len);
            if given != cells {
                return Err(format!("{given} cells, and the lift has {cells}"));
            }
            for (c, mut row) in at.cells.clone().zip(rows.chunks_exact_mut(places.width())) {
                let values = steps[at.step][c].as_object();
                if values.map_or(0, Map::len) != names.len() {
                    return Err(format!("cell {c}: not the parameters of the first cell"));
                }
                for (name, n) in names.iter().zip(places.lens()) {
                    let bad = |m: String| format!("cell {c}: {name}: {m}");
                    let x = crate::serve::flatten(&steps[at.step][c][name]).map_err(bad)?;
                    if x.len() != n {
                        return Err(bad(format!("{} values for {n} elements", x.len())));
                    }
                    let (to, rest) = row.split_at_mut(n);
                    to.copy_from_slice(&x);
                    row = rest;
                }
            }
            Ok(())
        };
        Ok((inputs, Box::new(fill)))
    }

    /// [`forward_with`](Self::forward_with) the values of `steps`
    /// ([`step_values`](Self::step_values)).
    pub fn forward_steps(&self, steps: &Value) -> Result<LiftedRun<T>, Error> {
        let (inputs, fill) = self.step_values(steps)?;
        self.forward_with(&inputs, fill)
    }

    /// The number of cells a macro step takes through the schedule together
    /// (at least one; 1 unless set). It changes no result. The cells of a chunk meet at its
    /// solves and grouped subcycles.
    pub fn set_chunk(&mut self, cells: usize) {
        self.chunk = cells.max(1);
    }

    /// The number of cells of the lift.
    pub fn cells(&self) -> usize {
        self.cells.len()
    }

    /// The lift axes, the first one fastest.
    pub fn axes(&self) -> &[Axis] {
        &self.axes
    }

    /// The number of macro steps of a run.
    pub fn steps(&self) -> usize {
        self.spec.bounds.len() - 1
    }

    /// Every state at every output time of a run, each the whole field, in the
    /// form of [`crate::serve::states_json`].
    pub fn states_json(&self, outputs: &[(f64, Vec<f64>)]) -> Value {
        self.states(outputs).json()
    }

    fn states<'a>(&'a self, outputs: &'a [(f64, Vec<f64>)]) -> States<'a> {
        let cells = self.cells();
        let blocks = self.spec.problem.extents.iter().map(|(v, (start, own))| {
            let n = own.iter().product::<usize>();
            (v.as_str(), start * cells..(start + n) * cells)
        });
        States::of_blocks(blocks, outputs)
    }

    /// Every state at every output time of the run, those of the components
    /// that are not lifted too.
    pub fn run_states<'a>(&'a self, run: &'a LiftedRun<f64>) -> States<'a> {
        let states = self.states(&run.outputs);
        let Some(host) = &self.host else {
            return states;
        };
        let own = host.spec.problem.extents.iter();
        let own = own.filter(|(v, _)| !self.spec.problem.extents.contains_key(*v));
        let blocks = own.map(|(v, (at, ext))| {
            let n = ext.iter().product::<usize>();
            (v.as_str(), *at..at + n)
        });
        states.and(States::of_blocks(blocks, &run.host_outputs))
    }

    /// [`run_states`](Self::run_states) as a JSON value.
    pub fn run_json(&self, run: &LiftedRun<f64>) -> Value {
        self.run_states(run).json()
    }

    /// What writes the states [`run_with`](Self::run_with) hands over.
    pub fn cell_states(&self) -> CellStates {
        let extents = self.spec.problem.extents.iter();
        CellStates {
            states: extents
                .map(|(v, (start, own))| (v.clone(), *start..start + own.iter().product::<usize>()))
                .collect(),
            axes: self.axes.clone(),
        }
    }

    /// The elements of the state `name` in a run's whole field, and its
    /// extents, the lift axes first; `None` for a name that is no state.
    pub fn field(&self, name: &str) -> Option<(std::ops::Range<usize>, Vec<usize>)> {
        let (start, own) = self.spec.problem.extents.get(name)?;
        let (n, cells) = (own.iter().product::<usize>(), self.cells());
        let extents = self.axes.iter().map(|a| a.size).chain(own.iter().copied());
        Some((start * cells..(start + n) * cells, extents.collect()))
    }

    /// `e`, saying in which cell it arose (indices from 1).
    fn at_cell(&self, c: usize, e: Error) -> Error {
        let axes = self.axes.iter().zip(indices(&self.axes, c));
        let at: Vec<String> = axes
            .map(|(a, i)| format!("{} = {i}", a.index_set))
            .collect();
        let at = format!("{} at {}", self.components.join(", "), at.join(", "));
        match e {
            Error::Config(m) => Error::Config(format!("{at}: {m}")),
            Error::Run(m) => Error::Run(format!("{at}: {m}")),
            Error::Unimplemented(m) => Error::Unimplemented(format!("{at}: {m}")),
        }
    }

    /// The parameters `names`, to be given to every cell before each macro
    /// step ([`forward_with`](Self::forward_with)): scalar parameters, and
    /// array parameters named at the load.
    pub fn step_inputs(&self, names: &[String]) -> Result<StepInputs, Error> {
        let params = &self.spec.problem.param_names;
        let mut places: Vec<Range<usize>> = Vec::with_capacity(names.len());
        for name in names {
            let bad = |m: &str| Err(Error::Config(format!("{name}: {m}")));
            let Some(place) = parameter_place(params, name) else {
                return bad(
                    "no scalar parameter or array parameter named at the load has this name",
                );
            };
            if !params.contains(name) {
                if let Some(why) = self.timeline.fixed(name) {
                    return bad(&format!("{why} reads its default when the plan is loaded"));
                }
            }
            self.check_free(&place, name)?;
            if places.contains(&place) {
                return bad("named twice");
            }
            places.push(place);
        }
        let width = places.iter().map(Range::len).sum();
        Ok(StepInputs { places, width })
    }

    /// Runs every cell forward from its initial state.
    pub fn forward(&self) -> Result<LiftedRun<T>, Error> {
        let none = StepInputs {
            places: Vec::new(),
            width: 0,
        };
        self.forward_with(&none, |_, _| Ok(()))
    }

    /// [`forward`](Self::forward) with other values of `inputs` at each macro
    /// step. `fill` is asked for them chunk by chunk, just before the chunk
    /// takes the step, and nothing is kept for the cells outside it: it writes
    /// one row of [`StepInputs::width`] values for each cell of
    /// [`StepCells::cells`], in their order. The values hold for the whole
    /// step.
    pub fn forward_with<F>(&self, inputs: &StepInputs, fill: F) -> Result<LiftedRun<T>, Error>
    where
        F: FnMut(&StepCells, &mut [f64]) -> Result<(), String>,
    {
        let start = self.cells.iter().map(Cell::start).collect();
        let cells = self.cells();
        let mut outputs: Vec<(f64, Vec<T>)> = Vec::new();
        let mut host_outputs = Vec::new();
        let mut run = self.advance(
            start,
            inputs,
            fill,
            |t, u| host_outputs.push((t, u.to_vec())),
            |t, c, u| {
                // The cells reach a time one after another; its field is there
                // once the first has.
                let i = match outputs.binary_search_by(|(x, _)| x.total_cmp(&t)) {
                    Ok(i) => i,
                    Err(i) => {
                        let field = vec![T::from_f64(f64::NAN); u.len() * cells];
                        outputs.insert(i, (t, field));
                        i
                    }
                };
                for (d, x) in u.iter().enumerate() {
                    outputs[i].1[d * cells + c] = *x;
                }
                Ok(())
            },
        )?;
        run.outputs = outputs;
        run.host_outputs = host_outputs;
        Ok(run)
    }

    /// [`forward_with`](Self::forward_with) for a long run of many cells: the
    /// cells' start becomes the state that is advanced, and `save` takes the
    /// state of each cell at each output time, as `(t, cell, state)` in the
    /// cell's canonical order, as soon as the cell's chunk has taken the step.
    /// The run returned holds no outputs, and the cells start from the plan's
    /// values again until others are set.
    pub fn run_with<F, S>(
        &mut self,
        inputs: &StepInputs,
        fill: F,
        save: S,
    ) -> Result<LiftedRun<T>, Error>
    where
        F: FnMut(&StepCells, &mut [f64]) -> Result<(), String>,
        S: FnMut(f64, usize, &[T]) -> Result<(), String>,
    {
        let cells = self.cells.iter_mut();
        let start = cells.map(|cell| cell.set.take().unwrap_or_else(|| cell.start()));
        let start = start.collect();
        self.advance(start, inputs, fill, |_, _| {}, save)
    }

    fn advance<F, S>(
        &self,
        start: Vec<Start<T>>,
        inputs: &StepInputs,
        mut fill: F,
        mut save_host: impl FnMut(f64, &[T]),
        mut save: S,
    ) -> Result<LiftedRun<T>, Error>
    where
        F: FnMut(&StepCells, &mut [f64]) -> Result<(), String>,
        S: FnMut(f64, usize, &[T]) -> Result<(), String>,
    {
        let spec = &self.spec;
        // Resolve once against the running plan, since StepInputs can be
        // reused across runs. Only supplied slots can change here.
        let fixed: Vec<_> = if inputs.width == 0 {
            vec![]
        } else {
            crate::schedule::fixed_parameters(&spec.problem)
                .flat_map(|(_, slots)| slots)
                .filter(|(i, _, _)| inputs.places.iter().any(|r| r.contains(i)))
                .map(|(i, built, _)| (*i, built.to_bits()))
                .collect()
        };
        let mut rows = vec![0.0; inputs.width * self.chunk.min(start.len())];
        let profiled = crate::profile::run(false);
        let nodes = || crate::profile::register_nodes(spec.schedule.profile_nodes());
        let _profile = crate::profile::enter(profiled.as_ref().map(|_| nodes()));
        let t0 = spec.tspan.0;
        // Of its start a cell keeps what its solves take their guesses from.
        let (unknowns, places) = spec.schedule.unknowns(spec.problem.n);
        let guesses = |u: &[T]| -> Vec<T> { unknowns.iter().map(|&j| u[j]).collect() };
        let cells = start.len();
        let initial: Vec<Vec<T>> = start.iter().map(|(u, _)| guesses(u)).collect();
        let mut now: Vec<Checkpoint<T>> = start
            .into_iter()
            .map(|(u, p)| Checkpoint {
                macro_index: 0,
                t: t0,
                u,
                leaves: spec.schedule.initial_persist(),
                p,
                every: HashMap::new(),
            })
            .collect();
        let mut out = LiftedRun {
            outputs: Vec::new(),
            host_outputs: Vec::new(),
            accepted: 0,
            rejected: 0,
            rhs_calls: 0,
        };
        let mut save = |t: f64, c: usize, u: &[T]| {
            let failed = |m| Error::Run(format!("its output at t = {t}: {m}"));
            save(t, c, u).map_err(|m| self.at_cell(c, failed(m)))
        };
        for (c, cell) in now.iter().enumerate() {
            spec.check_initial_state(&cell.u)
                .map_err(|e| self.at_cell(c, e))?;
        }
        for (c, cell) in now.iter().enumerate() {
            save(t0, c, &cell.u)?;
        }
        let wanted = |t: f64| self.times.binary_search_by(|x| x.total_cmp(&t)).is_ok();
        let set = |k: usize,
                   t: f64,
                   first: usize,
                   chunk: &mut [Checkpoint<T>],
                   fill: &mut F,
                   rows: &mut [f64]|
         -> Result<(), Error> {
            if inputs.width == 0 {
                return Ok(());
            }
            let rows = &mut rows[..inputs.width * chunk.len()];
            let asked = StepCells {
                step: k,
                t,
                cells: first..first + chunk.len(),
            };
            fill(&asked, rows)
                .map_err(|m| Error::Run(format!("the inputs of the step at t = {t}: {m}")))?;
            let rows = rows.chunks_exact(inputs.width);
            for (c, (cell, row)) in (first..).zip(chunk.iter_mut().zip(rows)) {
                inputs.set(row, &mut cell.p);
                if fixed.iter().any(|&(i, bits)| cell.p[i].to_bits() != bits) {
                    // Use the full check for its document-specific diagnostic.
                    check_fixed_parameters(&spec.problem, &cell.p)
                        .map_err(|e| self.at_cell(c, e))?;
                }
            }
            Ok(())
        };
        let host = self.host.as_ref();
        let whole = [Piece::Cells(0..spec.schedule.root_children())];
        let pieces = host.map_or(&whole[..], |h| &h.pieces);
        let mut field = host.map(|host| {
            let maps = spec.schedule.maps.iter().flat_map(|m| m.op.param_writes());
            let own = self.own.iter().chain(&inputs.places).cloned();
            let own = own.chain(maps.map(|i| i..i + 1)).collect();
            HostState::new(host, &now, apart(own))
        });
        if let Some(field) = &field {
            field.host.spec.check_initial_state(&field.now[0].u)?;
            save_host(t0, &field.now[0].u);
        }
        let output = self.output.as_ref();
        let place = |name: &str| self.place(name);
        let mut streams = crate::output::Streams::open(output, &place, t0, false)?;
        if output.is_some() {
            streams.sample(t0, &self.whole(&now, field.as_ref()))?;
        }
        for (k, ends) in spec.bounds.windows(2).enumerate() {
            let (ta, tb) = (ends[0], ends[1]);
            // The cells' states at the streams' times within the macro step.
            let mut within: Vec<(f64, Vec<T>)> = Vec::new();
            let mut seen = vec![HashMap::new(); if host.is_some() { now.len() } else { 0 }];
            if let Some(field) = &mut field {
                field.seen = [HashMap::new()];
                for (i, chunk) in now.chunks_mut(self.chunk).enumerate() {
                    set(k, ta, i * self.chunk, chunk, &mut fill, &mut rows)?;
                }
                field.cells_changed |= inputs.width > 0;
            }
            for piece in pieces {
                let children = match (piece, &mut field) {
                    (Piece::Cells(children), None) => children,
                    (Piece::Cells(children), Some(field)) => {
                        field.give_inputs(self, &mut now, ta)?;
                        field.cells_changed = true;
                        children
                    }
                    (Piece::Host(children), Some(field)) => {
                        field.take_outputs(self, &now, ta)?;
                        field.host_changed = true;
                        let step = field.beside(&mut now, |field| {
                            field.advance(k, (ta, tb), children.clone())
                        })?;
                        self.count(&step, &mut out);
                        if let Some(p) = step.p {
                            field.now[0].p = p;
                        }
                        field.give_states(&mut now);
                        continue;
                    }
                    (Piece::ToCells(feed), Some(field)) => {
                        field.take_outputs(self, &now, ta)?;
                        let values = field.beside(&mut now, |field| field.values(feed, ta))?;
                        for (c, cell) in now.iter_mut().enumerate() {
                            feed.scatter(&values, c, cells, &mut cell.u);
                        }
                        field.take_states(&now);
                        field.cells_changed = true;
                        continue;
                    }
                    (Piece::ToHost(feed), Some(field)) => {
                        field.give_inputs(self, &mut now, ta)?;
                        let to = &mut field.now[0].u;
                        self.gather(feed, &field.own, &now, ta, to)?;
                        field.host_changed = true;
                        continue;
                    }
                    (_, None) => unreachable!("a run without a host has one piece"),
                };
                for (i, chunk) in now.chunks_mut(self.chunk).enumerate() {
                    let first = i * self.chunk;
                    // Each cell's own guesses, as in a run of it alone.
                    let initial = (&places[..], &initial[first..first + chunk.len()]);
                    let mut fresh;
                    let seen = if host.is_some() {
                        &mut seen[first..first + chunk.len()]
                    } else {
                        set(k, ta, first, chunk, &mut fill, &mut rows)?;
                        fresh = vec![HashMap::new(); chunk.len()];
                        &mut fresh[..]
                    };
                    let steps = spec
                        .macro_step_columns(
                            k,
                            chunk,
                            initial,
                            (ta, tb, tb - ta),
                            children.clone(),
                            seen,
                        )
                        .map_err(|(c, e)| self.at_cell(first + c, e))?;
                    for (c, (cell, step)) in (first..).zip(chunk.iter_mut().zip(steps)) {
                        self.count(&step, &mut out);
                        if let Some(p) = step.p {
                            cell.p = p;
                        }
                        for (t, u) in &step.stop_states {
                            if wanted(*t) {
                                save(*t, c, u)?;
                            }
                            if streams.takes(*t) {
                                let i = within.partition_point(|(s, _)| s < t);
                                if within.get(i).is_none_or(|(s, _)| s != t) {
                                    let zero = vec![T::from_f64(0.0); spec.problem.n * cells];
                                    within.insert(i, (*t, zero));
                                }
                                self.put(c, u, &mut within[i].1);
                            }
                        }
                        if host.is_none() && wanted(tb) {
                            save(tb, c, &cell.u)?;
                        }
                    }
                }
                if let Some(field) = &mut field {
                    field.take_states(&now);
                }
            }
            if let Some(field) = field.as_ref().filter(|_| wanted(tb)) {
                for (c, cell) in now.iter().enumerate() {
                    save(tb, c, &cell.u)?;
                }
                save_host(tb, &field.now[0].u);
            }
            for (t, u) in within {
                streams.sample(t, &u)?;
            }
            if streams.takes(tb) {
                streams.sample(tb, &self.whole(&now, field.as_ref()))?;
            }
        }
        streams.close(spec.tspan.1)?;
        Ok(out)
    }

    /// Writes the state `u` of the cell `c` into the whole field.
    fn put(&self, c: usize, u: &[T], field: &mut [T]) {
        for (to, x) in field[c..].iter_mut().step_by(self.cells()).zip(u) {
            *to = *x;
        }
    }

    /// Every cell's state in the layout of [`LiftedRun::outputs`], then the
    /// host's.
    fn whole(&self, now: &[Checkpoint<T>], host: Option<&HostState<'_, T>>) -> Vec<T> {
        let mut field = vec![T::from_f64(0.0); self.spec.problem.n * now.len()];
        for (c, cell) in now.iter().enumerate() {
            self.put(c, &cell.u, &mut field);
        }
        field.extend(host.iter().flat_map(|h| &h.now[0].u));
        field
    }

    /// Where the state `name` is in [`whole`](Self::whole).
    fn place(&self, name: &str) -> Range<usize> {
        if let Some((at, _)) = self.field(name) {
            return at;
        }
        let first = self.spec.problem.n * self.cells();
        let host = self.host.as_ref();
        let own = host.and_then(|h| h.spec.problem.extents.get(name));
        own.map_or(0..0, |(at, extents)| {
            first + at..first + at + extents.iter().product::<usize>()
        })
    }

    fn count(&self, step: &crate::schedule::MacroOut<T>, out: &mut LiftedRun<T>) {
        let (accepted, rejected) = crate::tape::step_counts(&step.records);
        out.accepted += accepted;
        out.rejected += rejected;
        out.rhs_calls += step.rhs_calls;
    }

    /// Evaluates `feed` in every cell and writes the values into the host's
    /// `to`; the cells' parameters may differ in the elements `own`.
    fn gather<X: Scalar>(
        &self,
        feed: &Feed,
        own: &[Range<usize>],
        now: &[Checkpoint<T>],
        t: f64,
        to: &mut [X],
    ) -> Result<(), Error> {
        let mut found: Vec<Vec<f64>> = (feed.values.iter())
            .map(|(_, at, _)| vec![0.0; at.len()])
            .collect();
        let taken = feed.values.iter().zip(&mut found);
        let taken = taken.map(|((k, ..), to)| Taken { observed: *k, to });
        let calls = Calls {
            given_u: &[],
            given_p: &[],
            own_p: own,
            arrays: crate::schedule::has_array_parameters(&self.spec.problem.param_names),
        };
        calls
            .evaluate(&*feed.eval, now, t, &mut taken.collect::<Vec<_>>())
            .map_err(|(cell, e)| {
                let text = format!("{} at t = {t}: {}", feed.document, e.text);
                self.at_cell(cell, Error::Run(text))
            })?;
        for ((_, at, _), values) in feed.values.iter().zip(found) {
            for (to, x) in to[at.clone()].iter_mut().zip(values) {
                *to = X::from_f64(x);
            }
        }
        Ok(())
    }
}

/// The state of the components that are not lifted during a run.
struct HostState<'a, T: Scalar> {
    host: &'a Host<T>,
    now: [Checkpoint<T>; 1],
    /// [`LiftedSpec::own`] with those of the run's steps and maps.
    own: Vec<Range<usize>>,
    unknowns: Vec<u32>,
    guesses: [Vec<T>; 1],
    seen: [HashMap<String, usize>; 1],
    /// Whether the cells, or the host, have changed since the other side
    /// took their values.
    cells_changed: bool,
    host_changed: bool,
}

/// Writes the shared states of the cells into the host's vector `u`.
fn take_shared<T: Scalar>(shared: &[Shared], cells: &[Checkpoint<T>], u: &mut [T]) {
    for (c, cell) in cells.iter().enumerate() {
        for state in shared {
            let to = state.of_host(u, c, cells.len());
            for (to, x) in to.zip(&cell.u[state.cell.clone()]) {
                *to = *x;
            }
        }
    }
}

fn numbers<T: Scalar>(u: &[T]) -> Vec<f64> {
    u.iter().map(|x| x.to_f64()).collect()
}

impl<'a, T: Scalar> HostState<'a, T> {
    fn new(host: &'a Host<T>, cells: &[Checkpoint<T>], own: Vec<Range<usize>>) -> Self {
        let (mut u, p) = host.start.clone();
        take_shared(&host.shared, cells, &mut u);
        let (unknowns, places) = host.spec.schedule.unknowns(host.spec.problem.n);
        HostState {
            host,
            own,
            guesses: [unknowns.iter().map(|&j| u[j]).collect()],
            unknowns: places,
            now: [Checkpoint {
                macro_index: 0,
                t: host.spec.tspan.0,
                u,
                leaves: host.spec.schedule.initial_persist(),
                p,
                every: HashMap::new(),
            }],
            seen: [HashMap::new()],
            cells_changed: true,
            host_changed: true,
        }
    }

    fn values(&self, feed: &Feed, t: f64) -> Result<Vec<Vec<f64>>, Error> {
        let now = &self.now[0];
        let _scope = self.host.spec.param_scope(&now.p);
        feed.eval(&numbers(&now.u), &now.p, t)
    }

    /// Takes the shared states of the cells, once those have run.
    fn take_states(&mut self, cells: &[Checkpoint<T>]) {
        take_shared(&self.host.shared, cells, &mut self.now[0].u);
    }

    /// Gives the cells the shared states, once the host has run.
    fn give_states(&mut self, cells: &mut [Checkpoint<T>]) {
        let n = cells.len();
        for (c, cell) in cells.iter_mut().enumerate() {
            for state in &self.host.shared {
                let from = state.of_host(&mut self.now[0].u, c, n);
                for (to, x) in cell.u[state.cell.clone()].iter_mut().zip(from) {
                    *to = *x;
                }
            }
        }
    }

    /// Gives every cell the values it reads of the host.
    fn give_inputs(
        &mut self,
        run: &LiftedSpec<T>,
        cells: &mut Vec<Checkpoint<T>>,
        t: f64,
    ) -> Result<(), Error> {
        let host = self.host;
        if let Some(feed) = self.host.inputs.as_ref().filter(|_| self.host_changed) {
            let values = self.values(feed, t)?;
            let n = cells.len();
            for (c, cell) in cells.iter_mut().enumerate() {
                feed.scatter(&values, c, n, &mut cell.p);
            }
        }
        // These read values that the cells give.
        if let Some(feed) = host.late.as_ref().filter(|_| self.host_changed) {
            self.take_outputs(run, cells, t)?;
            let values = self.beside(cells, |field| field.values(feed, t))?;
            let n = cells.len();
            for (c, cell) in cells.iter_mut().enumerate() {
                feed.scatter(&values, c, n, &mut cell.p);
            }
        }
        self.host_changed = false;
        Ok(())
    }

    /// `f` with the cells where the values that follow the host's state are
    /// evaluated from them.
    fn beside<R>(
        &mut self,
        cells: &mut Vec<Checkpoint<T>>,
        f: impl FnOnce(&mut Self) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let Some(place) = self.host.cells.clone() else {
            return f(self);
        };
        let _guard = place.lending.lock().expect("the host run");
        (place.own.write().expect("the cells' own parameters")).clone_from(&self.own);
        std::mem::swap(cells, &mut *place.cells.write().expect("the cells"));
        let result = f(self);
        std::mem::swap(cells, &mut *place.cells.write().expect("the cells"));
        result
    }

    /// Takes the values the host reads of the cells.
    fn take_outputs(
        &mut self,
        run: &LiftedSpec<T>,
        cells: &[Checkpoint<T>],
        t: f64,
    ) -> Result<(), Error> {
        if let Some(feed) = self.host.outputs.as_ref().filter(|_| self.cells_changed) {
            run.gather(feed, &self.own, cells, t, &mut self.now[0].p)?;
        }
        self.cells_changed = false;
        Ok(())
    }

    fn advance(
        &mut self,
        k: usize,
        (ta, tb): (f64, f64),
        children: Range<usize>,
    ) -> Result<crate::schedule::MacroOut<T>, Error> {
        let step = self.host.spec.macro_step_columns(
            k,
            &mut self.now,
            (&self.unknowns, &self.guesses),
            (ta, tb, tb - ta),
            children,
            &mut self.seen,
        );
        let cells = self.host.cells.as_ref();
        if let Some(text) = cells.and_then(|c| c.disagreed.lock().expect("a fault").take()) {
            return Err(Error::Run(text));
        }
        let mut step = step.map_err(|(_, e)| e)?;
        Ok(step.pop().expect("the step of the one column"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use earthsci_integrator_planner::{astdiff::AstDiffBands, plan, Options};

    struct Probe {
        // As with a host input document, retain the timeline's following values.
        _following: Arc<Following>,
        buffers: Mutex<Vec<(usize, usize)>>,
    }

    impl FrozenEval for Probe {
        fn values(&self, u: &[f64], p: &[f64], _: f64) -> Result<Vec<Vec<f64>>, String> {
            self.buffers
                .lock()
                .unwrap()
                .push((u.as_ptr() as usize, p.as_ptr() as usize));
            Ok(vec![vec![u[0] + p[0]]])
        }

        fn has_jacobian(&self) -> bool {
            false
        }
        fn jacobian(
            &self,
            _: &[f64],
            _: &[f64],
            _: f64,
        ) -> Result<crate::algebraic::Entries, String> {
            unreachable!()
        }
        fn jacobian_at(
            &self,
            _: &[f64],
            _: &[Vec<f64>],
            _: &[f64],
            _: f64,
        ) -> Result<crate::algebraic::Entries, String> {
            unreachable!()
        }
        fn names(&self) -> &[String] {
            &[]
        }
    }

    #[test]
    fn following_borrows_the_cells_reuses_buffers_and_releases_cells() {
        let following = Following::new(Default::default(), Default::default());
        let probe = || {
            Arc::new(Probe {
                _following: following.clone(),
                buffers: Mutex::default(),
            })
        };
        let outputs = probe();
        let step = |name: &str, inputs| Step {
            inputs,
            outputs: outputs.clone(),
            document: name.into(),
            values: vec![(name.into(), 0, 1)],
        };
        let feed = Feed {
            document: "input".into(),
            eval: probe(),
            values: vec![(0, 0..1, false)],
        };
        let cell = |x| Checkpoint {
            macro_index: 0,
            t: 0.0,
            u: vec![x],
            p: vec![x],
            leaves: vec![],
            every: HashMap::new(),
        };
        let cells = vec![cell(1.0), cell(2.0)];
        let states = [0, 1].map(|c: usize| cells[c].u.as_ptr() as usize);
        let params = cells[0].p.as_ptr() as usize;
        let source = Arc::new(CellsAtState {
            steps: vec![step("a", None), step("b", Some(feed))],
            documents: HashMap::from([("host".into(), vec![0, 1])]),
            invariant: HashMap::new(),
            shared: vec![],
            arrays: false,
            disagreed: Mutex::default(),
            own: RwLock::default(),
            lending: Mutex::new(()),
            cells: RwLock::new(cells),
        });
        following.set_source(source.clone(), &BTreeMap::new());
        let fields = source.values("host", &[3.0], &[4.0], 0.0).unwrap();
        assert_eq!(&*fields["a"], &[2.0, 4.0]);
        assert_eq!(&*fields["b"], &[8.0, 9.0]);
        let buffers = outputs.buffers.lock().unwrap();
        assert_eq!(buffers[0].1, params);
        let of = |c: usize| [buffers[c].0, buffers[c + 2].0];
        assert_eq!([of(0), of(1)], states.map(|u| [u, u]));
        assert_eq!(buffers[2].1, buffers[3].1);
        let weak = Arc::downgrade(&source);
        drop(source);
        assert!(weak.upgrade().is_none());
    }

    /// A macro step taken in pieces, every child of the root sequence a piece
    /// of its own, has the bits, the records and the counts of the whole one.
    #[test]
    fn a_macro_step_in_pieces_is_the_whole_one() {
        let config =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/wasm/lifted_steps/run.json");
        let files = plan(&config, &Options::default(), &AstDiffBands).unwrap();
        let files = files.files().unwrap();
        let loaded = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
        let run = LiftedSpec::new(loaded, None).unwrap();
        let spec = &run.spec;
        let n = spec.schedule.root_children();
        assert!(n > 1);
        let (unknowns, places) = spec.schedule.unknowns(spec.problem.n);
        let start: Vec<Start<f64>> = run.cells.iter().map(Cell::start).collect();
        let guesses: Vec<Vec<f64>> = start
            .iter()
            .map(|(u, _)| unknowns.iter().map(|&j| u[j]).collect())
            .collect();
        let (ta, tb) = (spec.bounds[0], spec.bounds[1]);
        let step = |pieces: &[Range<usize>]| {
            let mut now: Vec<Checkpoint<f64>> = start
                .iter()
                .map(|(u, p)| Checkpoint {
                    macro_index: 0,
                    t: ta,
                    u: u.clone(),
                    leaves: spec.schedule.initial_persist(),
                    p: p.clone(),
                    every: HashMap::new(),
                })
                .collect();
            let mut seen = vec![HashMap::new(); now.len()];
            let mut records = vec![Vec::new(); now.len()];
            let mut calls = 0;
            for piece in pieces {
                let out = spec
                    .macro_step_columns(
                        0,
                        &mut now,
                        (&places, &guesses),
                        (ta, tb, tb - ta),
                        piece.clone(),
                        &mut seen,
                    )
                    .map_err(|(_, e)| e)
                    .unwrap();
                for ((step, records), cell) in out.into_iter().zip(&mut records).zip(&mut now) {
                    records.extend(step.records.iter().map(|r| format!("{r:?}")));
                    calls += step.rhs_calls;
                    if let Some(p) = step.p {
                        cell.p = p;
                    }
                }
            }
            let states: Vec<Vec<u64>> = now
                .iter()
                .map(|c| c.u.iter().map(|x| x.to_bits()).collect())
                .collect();
            (states, records, calls, seen)
        };
        let whole = step(std::slice::from_ref(&(0..n)));
        let pieces: Vec<Range<usize>> = (0..n).map(|i| i..i + 1).collect();
        assert_eq!(step(&pieces), whole);
        assert!(whole.3.iter().all(|seen| !seen.is_empty()));
    }
}
