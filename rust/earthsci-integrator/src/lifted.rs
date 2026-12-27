//! Runs of a lifted plan (spec/plan.md §7.8): the plan describes one cell of
//! the lift, and the run holds one such cell for every combination of indices
//! on the lift axes. The cell's documents are built once. Each macro step
//! takes the cells through the schedule in chunks ([`LiftedSpec::set_chunk`]),
//! each cell with its own state, parameters and solver memory (what a
//! checkpoint of the cell alone holds), so a cell has the bits of the plan run
//! for it alone.

use crate::config::{increment_element, increment_range};
use crate::forcing::{DataOptions, ForcingTimeline};
use crate::planned::{InitialStates, LiftedFiles, LoadedPlan};
use crate::schedule::{check_fixed_parameters, RunSpec};
use crate::tape::{Checkpoint, Tape};
use crate::{Error, Scalar};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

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
}

/// A loaded lifted plan: its one cell, and what each cell starts from.
pub struct LiftedPlan<T: Scalar> {
    /// The plan of one cell, at the parameters' defaults.
    pub cell: LoadedPlan<T>,
    /// The lift axes, the first fastest in the order of the cells.
    pub axes: Vec<Axis>,
    /// The lifted components, in document order.
    pub components: Vec<String>,
    /// Each cell's parameters, in the order of the cell's `param_names`.
    pub p: Vec<Vec<f64>>,
    /// Each cell's initial state, in canonical order.
    pub u0: Vec<Vec<f64>>,
    /// Each cell's supplied values that an `ic` equation reads.
    ic: Vec<Map<String, Value>>,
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
    names: &[String],
) -> Result<LiftedPlan<T>, Error> {
    let cfg = |m: String| Error::Config(m);
    let plan = files.plan()?;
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
    let inputs = match &lift.inputs {
        Some(inputs) => evaluate(files, inputs, &lift.axes, data, tspan)?,
        None => BTreeMap::new(),
    };
    let arrays: Vec<String> = inputs
        .iter()
        .filter(|(_, v)| !v.shape.is_empty())
        .map(|(name, _)| name)
        .chain(names)
        .cloned()
        .collect();
    let cell: LoadedPlan<T> = files.cell(data, &arrays)?;
    if !cell.timeline.refresh_times().is_empty() || plan.get("forcing").is_some() {
        return Err(Error::Unimplemented(
            "a lifted component fed by data (spec/plan.md §7.8)".into(),
        ));
    }
    let p = parameters(&cell, &inputs, cells)?;
    let ic = initial_values(&cell, &inputs, cells);
    let u0 = initial_states(&cell, &ic)?;
    Ok(LiftedPlan {
        cell,
        axes: lift.axes,
        components: lift.components,
        p,
        u0,
        ic,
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
    let mut out = BTreeMap::new();
    for (name, input) in &inputs.parameters {
        let (mut shape, values) = states
            .remove(&input.value)
            .ok_or_else(|| cfg(format!("it has no state {} for {name}", input.value)))?;
        if input.per_cell {
            if !shape.starts_with(&lead) {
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
    let names = &cell.problem.param_names;
    let mut out = vec![cell.problem.p.clone(); cells];
    for (name, value) in inputs {
        if let Some(why) = cell
            .timeline
            .fixed(name)
            .filter(|_| !value.shape.is_empty())
        {
            return Err(Error::Unimplemented(format!(
                "{name} is supplied per cell of the lift, and {why} reads its default when the plan is loaded"
            )));
        }
        let n = value.shape.iter().product();
        let range = if value.shape.is_empty() {
            let i = names.iter().position(|x| x == name).ok_or_else(|| {
                Error::Config(format!(
                    "plan.json: lifts supplies {name}, which is no parameter of the cell"
                ))
            })?;
            i..i + 1
        } else if names.contains(&increment_element(name, 0)) {
            increment_range(names, name, n).ok_or_else(|| {
                Error::Config(format!(
                    "plan.json: lifts supplies {name} with {n} elements, not the parameter's"
                ))
            })?
        } else {
            // No document of the cell reads the array.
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
const DEFAULT_CHUNK: usize = 16;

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
    /// Accepted and rejected steps and right-hand-side calls, summed over the
    /// cells.
    pub accepted: u64,
    pub rejected: u64,
    pub rhs_calls: u64,
}

impl<T: Scalar> LiftedSpec<T> {
    /// The run of the loaded plan, with outputs at `saveat` as
    /// [`RunSpec::with_problem`] takes them.
    pub fn new(plan: LiftedPlan<T>, saveat: Option<&[f64]>) -> Result<Self, Error> {
        let cell = plan.cell;
        let spec = RunSpec::with_problem(cell.problem, &cell.run_config, cell.tspan, saveat)?;
        for (what, present) in [
            ("step.limits", spec.limits.is_some()),
            ("output sinks", spec.planned_output.is_some()),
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
        let out = LiftedSpec {
            spec,
            axes: plan.axes,
            components: plan.components,
            cells,
            initial: cell.initial,
            timeline: cell.timeline,
            chunk: DEFAULT_CHUNK,
        };
        for (c, cell) in out.cells.iter().enumerate() {
            let (_, p) = cell.start();
            check_fixed_parameters(&out.spec.problem, &p).map_err(|e| out.at_cell(c, e))?;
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
        Ok(())
    }

    fn start(&self, c: usize, values: &Map<String, Value>) -> Result<(Vec<T>, Vec<f64>), Error> {
        let cell = &self.cells[c];
        let problem = &self.spec.problem;
        let (mut u, mut p) = (*cell.plan).clone();
        if let Some(initial) = &self.initial {
            let read = values.iter().filter(|(n, _)| initial.ic_reads.contains(*n));
            let read: Vec<_> = read.map(|(n, v)| (n.clone(), v.clone())).collect();
            if !read.is_empty() {
                let mut defaults = cell.ic.clone();
                defaults.extend(read);
                u = initial.with_defaults(&defaults)?;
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
                if let Some(why) = self.timeline.fixed(name) {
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
        check_fixed_parameters(problem, &p)?;
        self.spec.check_initial_state(&u)?;
        Ok((u, p))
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
    /// (at least one; 16 unless set). It changes no result. The cells of a chunk meet at its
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
        let states = self.spec.problem.extents.keys();
        let dofs = states
            .filter_map(|v| Some((v.clone(), self.field(v)?.0.collect())))
            .collect();
        crate::serve::states_json(&dofs, outputs)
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
            let first = increment_element(name, 0);
            let place = if let Some(i) = params.iter().position(|n| n == name) {
                i..i + 1
            } else if let Some(start) = params.iter().position(|n| *n == first) {
                if let Some(why) = self.timeline.fixed(name) {
                    return bad(&format!("{why} reads its default when the plan is loaded"));
                }
                let elements = params[start..].iter().enumerate();
                let len = elements
                    .take_while(|(i, n)| **n == increment_element(name, *i))
                    .count();
                start..start + len
            } else {
                return bad(
                    "no scalar parameter or array parameter named at the load has this name",
                );
            };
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
        let mut run = self.advance(start, inputs, fill, |t, c, u| {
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
        })?;
        run.outputs = outputs;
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
        self.advance(start, inputs, fill, save)
    }

    fn advance<F, S>(
        &self,
        start: Vec<Start<T>>,
        inputs: &StepInputs,
        mut fill: F,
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
        for (c, (u, _)) in start.iter().enumerate() {
            spec.check_initial_state(u)
                .map_err(|e| self.at_cell(c, e))?;
        }
        let profiled = crate::profile::run(false);
        let nodes = || crate::profile::register_nodes(spec.schedule.profile_nodes());
        let _profile = crate::profile::enter(profiled.as_ref().map(|_| nodes()));
        let t0 = spec.tspan.0;
        // Of its start a cell keeps what its solves take their guesses from.
        let (unknowns, places) = spec.schedule.unknowns(spec.problem.n);
        let guesses = |u: &[T]| -> Vec<T> { unknowns.iter().map(|&j| u[j]).collect() };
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
            accepted: 0,
            rejected: 0,
            rhs_calls: 0,
        };
        let mut save = |t: f64, c: usize, u: &[T]| {
            let failed = |m| Error::Run(format!("its output at t = {t}: {m}"));
            save(t, c, u).map_err(|m| self.at_cell(c, failed(m)))
        };
        for (c, cell) in now.iter().enumerate() {
            save(t0, c, &cell.u)?;
        }
        let whole = 0..spec.schedule.root_children();
        for (k, ends) in spec.bounds.windows(2).enumerate() {
            let (ta, tb) = (ends[0], ends[1]);
            let wanted = spec
                .output_times
                .binary_search_by(|x| x.total_cmp(&tb))
                .is_ok();
            for (i, chunk) in now.chunks_mut(self.chunk).enumerate() {
                let first = i * self.chunk;
                if inputs.width > 0 {
                    let rows = &mut rows[..inputs.width * chunk.len()];
                    let asked = StepCells {
                        step: k,
                        t: ta,
                        cells: first..first + chunk.len(),
                    };
                    fill(&asked, rows).map_err(|m| {
                        Error::Run(format!("the inputs of the step at t = {ta}: {m}"))
                    })?;
                    let rows = rows.chunks_exact(inputs.width);
                    for (c, (cell, row)) in (first..).zip(chunk.iter_mut().zip(rows)) {
                        inputs.set(row, &mut cell.p);
                        if fixed.iter().any(|&(i, bits)| cell.p[i].to_bits() != bits) {
                            // Use the full check for its document-specific diagnostic.
                            check_fixed_parameters(&spec.problem, &cell.p)
                                .map_err(|e| self.at_cell(c, e))?;
                        }
                    }
                }
                // Each cell's own guesses, as in a run of it alone.
                let initial = (&places[..], &initial[first..first + chunk.len()]);
                let mut seen = vec![HashMap::new(); chunk.len()];
                let steps = spec
                    .macro_step_columns(
                        k,
                        chunk,
                        initial,
                        (ta, tb, tb - ta),
                        whole.clone(),
                        &mut seen,
                    )
                    .map_err(|(c, e)| self.at_cell(first + c, e))?;
                for (c, (cell, step)) in (first..).zip(chunk.iter_mut().zip(steps)) {
                    if let Some(p) = step.p {
                        cell.p = p;
                    }
                    let (accepted, rejected) = Tape {
                        records: step.records,
                        epochs: Vec::new(),
                    }
                    .step_counts();
                    out.accepted += accepted;
                    out.rejected += rejected;
                    out.rhs_calls += step.rhs_calls;
                    for (t, u) in &step.stop_states {
                        save(*t, c, u)?;
                    }
                    if wanted {
                        save(tb, c, &cell.u)?;
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use earthsci_integrator_planner::{astdiff::AstDiffBands, plan, Options};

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
