//! A recorded lift (spec/plan.md §7.8): a component mounted with `lift_over`
//! is planned as one cell of the lift, and the plan says over which axes the
//! run holds such cells and where a cell's parameters come from.

use crate::error::{codes, refuse, PlanError, Result};
use crate::follows::{Follows, Span, Step};
use crate::model::ModelInfo;
use crate::runconfig::RunConfig;
use earthsci_ast::{CellInput, EsmFile, FlattenedSystem};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The path of the inputs document.
pub const INPUTS_DOCUMENT: &str = "derived/lift.1.inputs.esm";

/// The path of the document of the inputs whose sources read values of the
/// cells.
pub const LATE_INPUTS_DOCUMENT: &str = "derived/lift.1.late_inputs.esm";

/// The path of the document of the cell's values the host reads.
pub const OUTPUTS_DOCUMENT: &str = "derived/lift.1.outputs.esm";

/// The kind of the documents of the steps that evaluate the values that
/// follow the host's state.
pub const STEP_KIND: &str = "lift_steps";

/// What the paths of the host's documents start with.
pub const HOST_DOCUMENTS: &str = "derived/host.";

/// The file in the plan directory of the document `path` of the host's plan.
pub fn host_path(path: &str) -> String {
    format!(
        "{HOST_DOCUMENTS}{}",
        path.strip_prefix("derived/").unwrap_or(path)
    )
}

/// What a plan keeps of the model beside the one cell it plans.
#[derive(Debug, Clone)]
pub struct Lift {
    /// The lift axes, in order, with their extents.
    pub axes: Vec<(String, i64)>,
    /// The lifted components, in document order.
    pub components: Vec<String>,
    /// The cell's parameters another component supplies, by code point.
    pub inputs: BTreeMap<String, CellInput>,
    /// The rest of the model, which the inputs' sources read. A lifted
    /// variable it reads is an array parameter of it, in the lifted shape.
    pub host: ModelInfo,
    /// The lifted variables the rest of the model reads, by code point.
    pub outputs: Vec<String>,
    /// The cell's states that a component of the rest of the model adds terms
    /// to, by code point: `host` has each as a state in the lifted shape.
    pub shared: Vec<String>,
    /// The cell's observeds the record leaves out: each reads the derivative of
    /// a state that both sides move, and nothing in the model reads it.
    left_out: Vec<String>,
    /// The inputs a cell reads in its own pieces, once its plan is made; all
    /// of them without a host. The others are read by the steps that evaluate
    /// the values the host's state changes, and by nothing else.
    held: Option<BTreeSet<String>>,
}

/// Whether the run config asks for the recorded form.
pub fn recorded(rc: &RunConfig) -> bool {
    rc.at("/lifts").and_then(Value::as_str) == Some("recorded")
}

fn unsupported(at: &str, message: impl Into<String>) -> PlanError {
    refuse(codes::UNSUPPORTED_LIFT, at, message.into())
}

/// EarthSciAST's refusal of a construct the record of a lift does not accept
/// takes this planner's code; any other failure is `other`.
pub(crate) fn refused(message: String, other: impl FnOnce(String) -> PlanError) -> PlanError {
    if message.contains("lift_over_unsupported") {
        unsupported("/model", message)
    } else {
        other(message)
    }
}

/// The run-config keys a recorded lift does not take yet (§7.8).
pub(crate) fn check_run_config(rc: &RunConfig) -> Result<()> {
    let refused: [(&str, bool, &str); 4] = [
        ("/adjoint", rc.at("/adjoint").is_some(), "the adjoint of a recorded lift is not specified"),
        (
            "/backend",
            rc.at("/backend").is_some_and(|b| b != "host"),
            "the lowered step of a recorded lift is not specified",
        ),
        ("/restart", rc.at("/restart").is_some(), "restart files of the whole field are not written yet"),
        (
            "/step/limits",
            rc.at("/step/limits").is_some(),
            "a step limit read from one cell's state would have to be the smallest over the whole field, which is not computed yet",
        ),
    ];
    match refused.into_iter().find(|(_, present, _)| *present) {
        Some((at, _, why)) => Err(unsupported(at, why)),
        None => Ok(()),
    }
}

/// Takes the one cell out of `flat`: the cell's document and flattened system,
/// without the lift axes among their index sets, and a [`Lift`] of the rest,
/// which `read` turns into a [`ModelInfo`].
pub(crate) fn take_cell(
    file: EsmFile,
    mut flat: FlattenedSystem,
    rc: &RunConfig,
    read: impl FnOnce(EsmFile, FlattenedSystem) -> Result<ModelInfo>,
) -> Result<(EsmFile, FlattenedSystem, Arc<Lift>)> {
    let mut cells = std::mem::take(&mut flat.lifted);
    let cell = match cells.len() {
        1 => cells.remove(0),
        0 => {
            return Err(unsupported(
                "/lifts",
                "the model mounts no component with `lift_over`, so there is no lift to record",
            ))
        }
        _ => {
            let axes: Vec<_> = cells.iter().map(|c| &c.over).collect();
            return Err(unsupported(
                "/model",
                format!("components are lifted over different axes ({axes:?}); one plan holds one list of lift axes"),
            ));
        }
    };
    if let Some(name) = cell.system.loader_fields.first().map(|f| &f.name) {
        return Err(unsupported(
            "/model",
            format!(
                "the lifted parameter {name} is fed by data, whose value per cell is not read yet"
            ),
        ));
    }
    let lifted = cell.components.iter().cloned().collect();
    let mapped = crate::sides::sources_of_host_maps(rc, &lifted);
    let outputs = declare_outputs(&mut flat, &cell, &mapped)?;
    declare_starts(&mut flat, &cell);
    let mut host = read(file, flat)?;
    host.of_cells = outputs.iter().cloned().collect();
    let shared = host
        .states
        .iter()
        .filter(|x| cell.variables.contains_key(*x));
    let shared: Vec<String> = shared.cloned().collect();
    let axes = cell
        .over
        .iter()
        .map(|a| Ok((a.clone(), extent(&host, a)?)))
        .collect::<Result<Vec<_>>>()?;
    let (mut document, mut system) = (*cell.document, *cell.system);
    let kept = |name: &String| !cell.over.contains(name);
    system.index_sets.retain(|name, _| kept(name));
    if let Some(sets) = &mut document.index_sets {
        sets.retain(|name, _| kept(name));
    }
    let lift = Lift {
        axes,
        components: cell.components,
        inputs: cell.inputs.into_iter().collect(),
        host,
        outputs,
        shared,
        left_out: cell.left_out,
        held: None,
    };
    lift.check_sources()?;
    Ok((document, system, Arc::new(lift)))
}

/// Declares each lifted variable that `flat`, the rest of the model, reads as
/// an array parameter of it: its value comes from the cells. Returns them. A
/// state that `flat` adds terms to is a state of it. `mapped` are the sources
/// that its maps take of the cells ([`crate::sides::sources_of_host_maps`]).
fn declare_outputs(
    flat: &mut FlattenedSystem,
    cell: &earthsci_ast::LiftedCell,
    mapped: &BTreeMap<String, String>,
) -> Result<Vec<String>> {
    for (x, at) in mapped {
        if !cell.system.observed_variables.contains_key(x) {
            let (code, what) = if cell.variables.contains_key(x) {
                (codes::NAME_WRONG_KIND, "not an observed")
            } else {
                (codes::NAME_UNRESOLVED, "not a name of the flattened model")
            };
            return Err(refuse(code, at, format!("map source {x} is {what}")));
        }
    }
    let mut read: BTreeSet<String> = mapped.keys().cloned().collect();
    for eq in &flat.equations {
        crate::kept::read_strings(&eq.lhs, &mut read);
        crate::kept::read_strings(&eq.rhs, &mut read);
    }
    let mut start = BTreeSet::new();
    for (_, e) in &flat.field_ics {
        crate::kept::read_strings(e, &mut start);
    }
    if let Some(x) = start.iter().find(|x| cell.variables.contains_key(*x)) {
        return Err(unsupported(
            "/model",
            format!("an initial value of a component that is not lifted reads {x}, a variable of a lifted component"),
        ));
    }
    let outputs: Vec<String> = read
        .into_iter()
        .filter(|x| cell.variables.contains_key(x) && !flat.state_variables.contains_key(x))
        .collect();
    for x in &outputs {
        let mut var = cell.variables[x].clone();
        var.var_type = earthsci_ast::VariableType::Parameter;
        var.update = None;
        // The planner reads it at one number; a run never does.
        let one = var
            .default
            .as_ref()
            .filter(|d| serde_json::to_value(d).is_ok_and(|v| v.is_number()));
        if one.is_none() {
            var.default = serde_json::from_value(json!(0.0)).ok();
        }
        flat.parameters.insert(x.clone(), var);
    }
    Ok(outputs)
}

/// Gives a default to every state that the host shares with the cells and that
/// nothing starts, and to a state that stands for several of them: the cells
/// give the values when a run starts, and without a default the host's
/// documents do not build (esm-spec §11.4).
fn declare_starts(flat: &mut FlattenedSystem, cell: &earthsci_ast::LiftedCell) {
    let started: BTreeSet<&String> = flat.field_ics.iter().map(|(x, _)| x).collect();
    let stands_for = |name: &String| flat.applied.iter().any(|a| a.state == *name);
    for (name, var) in &mut flat.state_variables {
        let of_cells = cell.variables.contains_key(name) || stands_for(name);
        if of_cells && var.default.is_none() && !started.contains(name) {
            var.default = serde_json::from_value(json!(0.0)).ok();
        }
    }
}

fn extent(host: &ModelInfo, axis: &str) -> Result<i64> {
    host.index_sets.get(axis).copied().ok_or_else(|| {
        PlanError::Internal(format!("the lift axis {axis} is no index set of the model"))
    })
}

impl Lift {
    /// Without a host the cells take an input once for the run, so its source
    /// reads no time, no data and no variable of a lifted component. Beside a
    /// host [`Lift::hold`] checks those the cells hold.
    fn check_sources(&self) -> Result<()> {
        if self.has_host() {
            return Ok(());
        }
        let reads = crate::kept::observed_reads(&self.host);
        for (name, input) in &self.inputs {
            for read in Self::reads(input, &reads) {
                let owner = read.split('.').next().unwrap_or_default();
                let why = if read == "t" {
                    "the time"
                } else if self.host.data_fed.contains_key(&read) {
                    "a parameter fed by data"
                } else if self.components.iter().any(|c| c == owner) {
                    "a variable of a lifted component"
                } else {
                    continue;
                };
                return Err(unsupported(
                    "/model",
                    format!("the value of {name} reads {read}, {why}; an input of the cell is evaluated once, at the start"),
                ));
            }
        }
        Ok(())
    }

    /// Every name a source reads, itself or through observeds.
    pub(crate) fn reads(
        input: &CellInput,
        reads: &BTreeMap<String, BTreeSet<String>>,
    ) -> BTreeSet<String> {
        let mut roots = BTreeSet::new();
        crate::kept::read_strings(&input.source, &mut roots);
        Self::closure(roots, reads)
    }

    /// The host's data-fed parameters that the inputs read. Each needs a
    /// default: a program is built with it before the data are known (§6.3).
    pub(crate) fn data_handed_on(&self) -> Result<BTreeSet<String>> {
        let mut names = BTreeSet::new();
        for input in self.inputs.values() {
            crate::kept::read_strings(&input.source, &mut names);
        }
        let data = crate::derived::forcing_of(&self.host, &names);
        let no_default = |n: &&String| self.host.default_column_major(n).is_none();
        match data.iter().find(no_default) {
            Some(n) => Err(refuse(
                codes::FORCING_WITHOUT_SCALE,
                "/model",
                format!("the data-fed parameter {n}, which an input of the cells of a recorded lift reads, has no default that fits its shape"),
            )),
            None => Ok(data),
        }
    }

    /// `names` and every name their definitions read.
    pub(crate) fn closure(
        names: impl IntoIterator<Item = String>,
        reads: &BTreeMap<String, BTreeSet<String>>,
    ) -> BTreeSet<String> {
        let mut todo: Vec<_> = names.into_iter().collect();
        let mut seen = BTreeSet::new();
        while let Some(name) = todo.pop() {
            if seen.insert(name.clone()) {
                if let Some(definition) = reads.get(&name) {
                    todo.extend(definition.iter().cloned());
                }
            }
        }
        seen
    }

    /// The shared states whose start value the rest of the model gives.
    fn started_states(&self) -> BTreeSet<&str> {
        let starts = self.host.flat.field_ics.iter().map(|(x, _)| x.as_str());
        starts.filter(|x| self.shares(x)).collect()
    }

    /// Whether both sides have the state `name`.
    pub fn shares(&self, name: &str) -> bool {
        self.shared
            .binary_search_by(|s| s.as_str().cmp(name))
            .is_ok()
    }

    /// The components of the rest of the model with terms in equations other
    /// than those of the states that stand for several.
    pub fn owners_of_other_terms(&self) -> BTreeSet<String> {
        let flat = &self.host.flat;
        let mut found = BTreeSet::new();
        for (eq, list) in flat.equations.iter().zip(&flat.equation_contributions) {
            // An observed's definition is no term of a state.
            let state = crate::model::differentiated(&eq.lhs);
            let definition =
                crate::model::defined_observed(&eq.lhs).is_some_and(|o| self.host.is_observed(o));
            if definition || state.is_some_and(|x| self.host.stands_for(x).is_some()) {
                continue;
            }
            for origin in list.iter().flat_map(|c| &c.origins) {
                if let earthsci_ast::TermOrigin::Component { component } = origin {
                    let top = component.split('.').next().unwrap_or(component);
                    if !self.components.iter().any(|c| c == top) {
                        found.insert(top.to_string());
                    }
                }
            }
        }
        found
    }

    /// Whether the rest of the model is advanced too.
    pub fn has_host(&self) -> bool {
        !self.host.states.is_empty()
    }

    /// The run config names no observed that the record leaves out.
    pub(crate) fn check_names(&self, rc: &RunConfig) -> Result<()> {
        let named = |s: &str| {
            let name = s.split('[').next().unwrap_or(s);
            self.left_out.iter().find(|x| *x == name).cloned()
        };
        fn search(
            v: &Value,
            at: &str,
            named: &dyn Fn(&str) -> Option<String>,
        ) -> Option<(String, String)> {
            match v {
                Value::String(s) => Some((at.to_string(), named(s)?)),
                Value::Array(a) => {
                    (a.iter().enumerate()).find_map(|(i, x)| search(x, &format!("{at}/{i}"), named))
                }
                Value::Object(o) => o.iter().find_map(|(key, x)| {
                    let at = format!("{at}/{key}");
                    named(key)
                        .map(|x| (at.clone(), x))
                        .or_else(|| search(x, &at, named))
                }),
                _ => None,
            }
        }
        match search(&rc.value, "", &named) {
            Some((at, name)) => Err(unsupported(
                &at,
                format!("{name} reads the derivative of a state that a component which is not lifted also advances; neither side has the whole derivative"),
            )),
            None => Ok(()),
        }
    }

    /// Records the inputs `held` that the cells read in their own pieces. They
    /// take them when a piece begins, so such an input reads nothing that
    /// changes within it.
    pub(crate) fn hold(&mut self, held: BTreeSet<String>, follows: &Follows) -> Result<()> {
        // Every one, so that a model is put right in one pass.
        let moving: Vec<String> = held
            .iter()
            .filter_map(|name| {
                let what = match follows.unsteady.get(name)?.as_str() {
                    "t" => "the time".to_string(),
                    state => format!("{state}, a state that the cells advance"),
                };
                Some(format!("the value of {name} follows {what}"))
            })
            .collect();
        if !moving.is_empty() {
            return Err(unsupported(
                "/model",
                format!("{}; an input that the cells read is evaluated when a piece of the cells begins, and holds through it", moving.join(", ")),
            ));
        }
        self.held = Some(held);
        Ok(())
    }

    /// The values the host reads that follow its state, with the steps that
    /// evaluate them. `cell` is the cell's model, and `set` the parameters
    /// that a node of the schedule sets ([`crate::kept::set_parameters`]).
    pub(crate) fn follows(&self, cell: &ModelInfo, set: &BTreeSet<String>) -> Result<Follows> {
        let reads = crate::model::ic_reads(&self.host.flat);
        if let Some(x) = self.outputs.iter().find(|x| reads.contains(*x)) {
            return Err(unsupported(
                "/model",
                format!("a start value of a component that is not lifted reads {x}, a variable of a lifted component"),
            ));
        }
        let follows = Follows::of(self, cell, set).map_err(|path| {
            unsupported(
                "/model",
                format!(
                    "a lifted value reads itself through the components that are not lifted: {}",
                    path.join(", read by ")
                ),
            )
        })?;
        // The cells start from the host's initial state, at which no value of
        // theirs is known yet.
        let of_host = crate::kept::observed_reads(&self.host);
        let start = crate::model::ic_reads(&cell.flat);
        let waits = |name: &&String| {
            let input = self.inputs.get(*name);
            input.is_some_and(|i| {
                Self::reads(i, &of_host)
                    .iter()
                    .any(|n| self.outputs.contains(n))
            })
        };
        if let Some(name) = start.iter().find(waits) {
            return Err(unsupported(
                "/model",
                format!("a start value of the cell reads {name}, whose value reads a variable of a lifted component"),
            ));
        }
        Ok(follows)
    }

    /// The document of the values the host reads: §6.8's map document of
    /// them, over the cell.
    ///
    /// Those that follow the host's state are evaluated in steps instead.
    pub fn outputs_document(&self, cell: &ModelInfo) -> Option<Value> {
        let settled = self.settled();
        (!settled.is_empty()).then(|| Self::values_document(cell, "lift.1.outputs", &settled))
    }

    /// The values the host reads that change with the cells only.
    fn settled(&self) -> Vec<String> {
        let settled = |x: &&String| !self.host.following.contains(*x);
        self.outputs.iter().filter(settled).cloned().collect()
    }

    /// §6.8's map document `name` of the values of `variables` of `model`.
    fn values_document(model: &ModelInfo, name: &str, variables: &[String]) -> Value {
        let extra: Vec<(String, Value, Value)> = variables
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let shape = if model.is_observed(x) {
                    crate::algebraic::observed_shape(model, x)
                } else {
                    model.array_shapes.get(x).cloned().unwrap_or_default()
                };
                let mut declaration = json!({"type": "unknown", "default": 0.0});
                if !shape.is_empty() {
                    declaration["shape"] = json!(shape);
                }
                let rhs = crate::algebraic::read_cells(&json!(x), &shape);
                (crate::algebraic::frozen_state(i + 1), declaration, rhs)
            })
            .collect();
        let refs = variables.iter().cloned().collect();
        crate::derived::frozen_residual_document(model, name, &extra, &refs)
    }

    /// The document of a map across the line: §6.8's of its sources in the
    /// order of its targets, over the side the sources are on. A target is a
    /// state, its source an observed; of the two, the one on the host's side
    /// has the lift axes in front of the shape of the other.
    pub(crate) fn crossing_document(
        &self,
        c: &crate::sides::Crossing,
        cell: &ModelInfo,
    ) -> Result<Value> {
        use crate::sides::Side;
        let model = |side| if side == Side::Host { &self.host } else { cell };
        let (from, to) = (model(c.from), model(c.to));
        for (target, source) in &c.map {
            let at = format!(
                "/operators/{}/map/{}",
                crate::error::token(&c.operator),
                crate::error::token(target)
            );
            if !to.is_state(target) {
                let (code, what) = if !to.is_name(target) {
                    (codes::NAME_UNRESOLVED, "not a name of the flattened model")
                } else if to.is_parameter(target) {
                    (codes::UNSUPPORTED_LIFT, "a parameter; a map from one side of a recorded lift to the other sets states only")
                } else {
                    (codes::NAME_WRONG_KIND, "not a state")
                };
                return Err(refuse(code, at, format!("map target {target} is {what}")));
            }
            if to.solved.contains(target) {
                return Err(unsupported(
                    &at,
                    format!("map target {target} is a solved unknown; a map from one side of a recorded lift to the other sets differential states only"),
                ));
            }
            if !from.is_observed(source) {
                let (code, what) = if from.is_name(source) {
                    (codes::NAME_WRONG_KIND, "not an observed")
                } else {
                    (codes::NAME_UNRESOLVED, "not a name of the flattened model")
                };
                return Err(refuse(code, at, format!("map source {source} is {what}")));
            }
            let mut have = crate::algebraic::observed_shape(from, source);
            let mut want = to.shapes.get(target).cloned().unwrap_or_default();
            let lift = self.axes.iter().map(|(a, _)| a.clone());
            let inner = if c.to == Side::Host {
                &mut have
            } else {
                &mut want
            };
            inner.splice(0..0, lift);
            if have != want {
                return Err(refuse(
                    codes::MAP_SHAPE_MISMATCH,
                    at,
                    format!(
                        "map source {source} has the shape {have:?}, its target {target} {want:?}"
                    ),
                ));
            }
        }
        let sources: Vec<String> = c.map.values().cloned().collect();
        Ok(Self::values_document(from, &c.operator, &sources))
    }

    /// An input keeps its value for the run, so no node of the schedule may
    /// set it (`changeable`, [`crate::kept::changeable_parameters`]).
    pub(crate) fn check_changeable(&self, changeable: &BTreeSet<String>) -> Result<()> {
        match self.inputs.keys().find(|n| changeable.contains(*n)) {
            Some(n) => Err(unsupported(
                "/model",
                format!("another component supplies {n}, and a node of the schedule sets it too"),
            )),
            None => Ok(()),
        }
    }

    /// The host reads a lifted variable at the cells' value, so no node of
    /// its own may set it.
    pub(crate) fn check_set(&self, changeable: &BTreeSet<String>) -> Result<()> {
        match self.outputs.iter().find(|n| changeable.contains(*n)) {
            Some(n) => Err(unsupported(
                "/model",
                format!("a node of the components that are not lifted sets {n}, a variable of a lifted component"),
            )),
            None => Ok(()),
        }
    }

    /// The plan's entry `lifts`.
    pub fn to_json(&self) -> Value {
        let axes: Vec<Value> = self
            .axes
            .iter()
            .map(|(name, size)| json!({"index_set": name, "size": size}))
            .collect();
        let mut entry = json!({"axes": axes, "components": self.components});
        let (inputs, _) = self.inputs_by_source();
        if !inputs.is_empty() {
            let parameters = self.parameters_json(inputs.iter());
            entry["inputs"] = json!({
                "document": if self.has_host() { host_path(INPUTS_DOCUMENT) } else { INPUTS_DOCUMENT.to_string() },
                "evaluated": if self.has_host() { "piece" } else { "start" },
                "parameters": parameters,
            });
        }
        let settled = self.settled();
        if !settled.is_empty() && self.has_host() {
            entry["outputs"] =
                json!({"document": OUTPUTS_DOCUMENT, "variables": places(settled.iter())});
        }
        if !self.shared.is_empty() {
            entry["shared_states"] = json!(self.shared);
            let started = self.started_states();
            if !started.is_empty() {
                entry["started_states"] = json!(started);
            }
        }
        json!([entry])
    }

    /// The inputs `names` as an entry of the plan gives them: each with the
    /// state of its document that holds it.
    fn parameters_json<'n>(&self, names: impl Iterator<Item = &'n String>) -> Value {
        let parameter = |(name, state): (&String, &Value)| {
            let per_cell = self.inputs[name].per_cell;
            (name.clone(), json!({"per_cell": per_cell, "value": state}))
        };
        let states = places(names);
        states.iter().map(parameter).collect::<Map<_, _>>().into()
    }

    /// The inputs document: §6.8's map document of the sources, over the
    /// host. `cell` gives each parameter's own shape. `None` with no input.
    pub fn inputs_document(&self, cell: &ModelInfo) -> Option<Value> {
        let (inputs, _) = self.inputs_by_source();
        (!inputs.is_empty()).then(|| self.sources_document(cell, "lift.1.inputs", inputs.iter()))
    }

    /// Of the inputs the cells hold, those whose sources read no value of the
    /// cells, and the others: those have no value before the cells have a
    /// state.
    fn inputs_by_source(&self) -> (BTreeSet<String>, BTreeSet<String>) {
        let of_host = crate::kept::observed_reads(&self.host);
        let reads = |name: &String| Self::reads(&self.inputs[name], &of_host);
        let held = |name: &&String| self.held.as_ref().is_none_or(|h| h.contains(*name));
        let names = self.inputs.keys().filter(held).cloned();
        names.partition(|name| reads(name).iter().all(|n| !self.outputs.contains(n)))
    }

    /// The document `document` of the values of the inputs `names`.
    fn sources_document<'n>(
        &self,
        cell: &ModelInfo,
        document: &str,
        names: impl Iterator<Item = &'n String>,
    ) -> Value {
        let reads = crate::kept::observed_reads(&self.host);
        let mut refs = BTreeSet::new();
        let mut extra = Vec::new();
        for (i, name) in names.enumerate() {
            let input = &self.inputs[name];
            refs.extend(
                Self::reads(input, &reads)
                    .into_iter()
                    .filter(|n| self.host.is_name(n)),
            );
            let lifted = self.axes.iter().map(|(a, _)| a.clone());
            let own = cell.array_shapes.get(name).cloned().unwrap_or_default();
            let shape: Vec<String> = lifted.filter(|_| input.per_cell).chain(own).collect();
            let mut declaration = json!({"type": "unknown", "default": 0.0});
            if !shape.is_empty() {
                declaration["shape"] = json!(shape);
            }
            let source = serde_json::to_value(&input.source).unwrap_or(Value::Null);
            // A name is read cell by cell, as §6.8 reads an observed; any
            // other source is an equation's right-hand side already.
            let rhs = match &source {
                Value::String(_) => crate::algebraic::read_cells(&source, &shape),
                _ => source,
            };
            extra.push((crate::algebraic::frozen_state(i + 1), declaration, rhs));
        }
        crate::derived::frozen_residual_document(&self.host, document, &extra, &refs)
    }

    /// The plan's entry `following` for the documents of the host, each with
    /// its path in the host's plan and the values of the cells it reads
    /// (`reads`), and the documents of its steps: those of the host by their
    /// paths in its plan, and those of the cell.
    pub(crate) fn following(
        &self,
        cell: &ModelInfo,
        follows: &Follows,
        reads: &BTreeMap<String, BTreeSet<String>>,
        spans: impl Fn(&String) -> Vec<Span>,
    ) -> Result<Option<Following>> {
        let mut reads = reads.clone();
        let (_, late) = self.inputs_by_source();
        if !late.is_empty() {
            let of_host = crate::kept::observed_reads(&self.host);
            let read = late.iter();
            let read = read.flat_map(|n| Self::reads(&self.inputs[n], &of_host));
            let read = read.filter(|n| self.outputs.contains(n)).collect();
            reads.insert(LATE_INPUTS_DOCUMENT.into(), read);
        }
        let mut steps: Vec<Step> = Vec::new();
        let mut documents = Map::new();
        let mut invariants = Vec::new();
        let of_cell = crate::kept::observed_reads(cell);
        for (path, read) in &reads {
            let mut of = Vec::new();
            let mut given = self.held.clone().unwrap_or_default();
            let spans = spans(path);
            let mut held = vec![Vec::new(); spans.len()];
            for (step, invariant) in follows.steps(read, &spans) {
                // An input that nothing gives would keep the cell's default.
                given.extend(step.inputs.iter().cloned());
                let names = Self::closure(step.outputs.iter().cloned(), &of_cell);
                let missing = |n: &&String| self.inputs.contains_key(*n) && !given.contains(*n);
                if let Some(name) = names.iter().find(missing) {
                    return Err(PlanError::Internal(format!(
                        "a run would leave the coupled input {name} at the cell's default: a value that {path} reads takes it, and nothing in the plan gives it"
                    )));
                }
                let place = steps.iter().position(|s| *s == step);
                let place = place.unwrap_or_else(|| {
                    steps.push(step);
                    steps.len() - 1
                });
                of.push(place);
                invariant.into_iter().for_each(|k| held[k].push(place));
            }
            for (span, steps) in spans.iter().zip(held).filter(|(_, s)| !s.is_empty()) {
                invariants.push(json!({
                    "document": host_path(path), "node": span.node, "steps": steps,
                    "evaluated": if span.states { "states" } else { "visit" }
                }));
            }
            if !of.is_empty() {
                documents.insert(host_path(path), json!(of));
            }
        }
        if documents.is_empty() && late.is_empty() {
            return Ok(None);
        }
        let mut found = Following {
            entry: Value::Null,
            host: Vec::new(),
            cell: Vec::new(),
        };
        let mut entries = Vec::new();
        for (k, step) in steps.iter().enumerate() {
            let mut entry = Map::new();
            if !step.inputs.is_empty() {
                let name = format!("lift.1.step_{}.inputs", k + 1);
                let path = format!("derived/{name}.esm");
                let parameters = self.parameters_json(step.inputs.iter());
                entry.insert(
                    "inputs".into(),
                    json!({"document": host_path(&path), "parameters": parameters}),
                );
                let doc = self.sources_document(cell, &name, step.inputs.iter());
                found.host.push((path, doc));
            }
            let name = format!("lift.1.step_{}.outputs", k + 1);
            let path = format!("derived/{name}.esm");
            entry.insert(
                "outputs".into(),
                json!({"document": path, "variables": places(step.outputs.iter())}),
            );
            let outputs: Vec<String> = step.outputs.iter().cloned().collect();
            let doc = Self::values_document(cell, &name, &outputs);
            found.cell.push((path, doc));
            entries.push(Value::Object(entry));
        }
        found.entry = json!({"steps": entries, "documents": documents});
        if !invariants.is_empty() {
            found.entry["invariant"] = json!(invariants);
        }
        if !late.is_empty() {
            let parameters = self.parameters_json(late.iter());
            found.entry["inputs"] = json!({
                "document": host_path(LATE_INPUTS_DOCUMENT), "parameters": parameters
            });
            let doc = self.sources_document(cell, "lift.1.late_inputs", late.iter());
            found.host.push((LATE_INPUTS_DOCUMENT.into(), doc));
        }
        Ok(Some(found))
    }
}

/// The plan's entry `following` and the documents of its steps.
pub(crate) struct Following {
    pub entry: Value,
    /// The host's documents, by their paths in its plan.
    pub host: Vec<(String, Value)>,
    pub cell: Vec<(String, Value)>,
}

/// Each of `names` with the state of its document that holds it.
fn places<'n>(names: impl Iterator<Item = &'n String>) -> Map<String, Value> {
    let state =
        |(i, x): (usize, &String)| (x.clone(), json!(crate::algebraic::frozen_state(i + 1)));
    names.enumerate().map(state).collect()
}
