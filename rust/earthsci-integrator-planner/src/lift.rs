//! A recorded lift (spec/plan.md §7.8): a component mounted with `lift_over`
//! is planned as one cell of the lift, and the plan says over which axes the
//! run holds such cells and where a cell's parameters come from.

use crate::error::{codes, refuse, PlanError, Result};
use crate::model::ModelInfo;
use crate::runconfig::RunConfig;
use earthsci_ast::{CellInput, EsmFile, FlattenedSystem};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The path of the inputs document.
pub const INPUTS_DOCUMENT: &str = "derived/lift.1.inputs.esm";

/// The path of the document of the cell's values the host reads.
pub const OUTPUTS_DOCUMENT: &str = "derived/lift.1.outputs.esm";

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
    let outputs = declare_outputs(&mut flat, &cell)?;
    let host = read(file, flat)?;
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
    };
    lift.check_sources()?;
    Ok((document, system, Arc::new(lift)))
}

/// Declares each lifted variable that `flat`, the rest of the model, reads as
/// an array parameter of it: its value comes from the cells. Returns them. A
/// state that `flat` adds terms to is a state of it.
fn declare_outputs(
    flat: &mut FlattenedSystem,
    cell: &earthsci_ast::LiftedCell,
) -> Result<Vec<String>> {
    let mut read = BTreeSet::new();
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

fn extent(host: &ModelInfo, axis: &str) -> Result<i64> {
    host.index_sets.get(axis).copied().ok_or_else(|| {
        PlanError::Internal(format!("the lift axis {axis} is no index set of the model"))
    })
}

impl Lift {
    /// Every input's source keeps its value for as long as the cells hold it:
    /// it reads no time and no variable of a lifted component. Cells beside a
    /// host take it at each of their pieces, and a macro step ends where data
    /// change; other cells take it once for the run, so it reads no data.
    fn check_sources(&self) -> Result<()> {
        let reads = crate::kept::observed_reads(&self.host);
        let when = match self.has_host() {
            true => "when a piece of the cells begins, and holds through it",
            false => "once, at the start",
        };
        for (name, input) in &self.inputs {
            for read in Self::reads(input, &reads) {
                let owner = read.split('.').next().unwrap_or_default();
                let why = if read == "t" {
                    "the time"
                } else if self.host.data_fed.contains_key(&read) && !self.has_host() {
                    "a parameter fed by data"
                } else if self.components.iter().any(|c| c == owner) {
                    "a variable of a lifted component"
                } else {
                    continue;
                };
                return Err(unsupported(
                    "/model",
                    format!("the value of {name} reads {read}, {why}; an input of the cell is evaluated {when}"),
                ));
            }
        }
        Ok(())
    }

    /// Every name a source reads, itself or through observeds.
    fn reads(input: &CellInput, reads: &BTreeMap<String, BTreeSet<String>>) -> BTreeSet<String> {
        let mut roots = BTreeSet::new();
        crate::kept::read_strings(&input.source, &mut roots);
        Self::closure(roots, reads)
    }

    /// `names` and every name their definitions read.
    fn closure(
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

    /// Every value the host reads of a cell stays what it is while the host
    /// runs: it reads no time, and no input whose source the host changes.
    /// `cell` is the cell's model.
    pub(crate) fn check_outputs(&self, cell: &ModelInfo) -> Result<()> {
        let reads = crate::model::ic_reads(&self.host.flat);
        if let Some(x) = self.outputs.iter().find(|x| reads.contains(*x)) {
            return Err(unsupported(
                "/model",
                format!("a start value of a component that is not lifted reads {x}, a variable of a lifted component"),
            ));
        }
        let of_cell = crate::kept::observed_reads(cell);
        let of_host = crate::kept::observed_reads(&self.host);
        for x in &self.outputs {
            for read in Self::closure([x.clone()], &of_cell) {
                let moving = self.inputs.get(&read).and_then(|input| {
                    let moves = |n: &String| match self.host.data_fed.contains_key(n) {
                        true => Some(format!("the parameter {n}, which data feed")),
                        false => self
                            .host
                            .is_state(n)
                            .then(|| format!("the state {n} of a component that is not lifted")),
                    };
                    Self::reads(input, &of_host).iter().find_map(moves)
                });
                let why = match moving {
                    Some(what) => format!("{read}, which follows {what}"),
                    None if self.shares(&read) => {
                        format!(
                            "{read}, a state that a component which is not lifted adds terms to"
                        )
                    }
                    None if read == "t" => "the time".into(),
                    None if cell.data_fed.contains_key(&read) => {
                        format!("{read}, a parameter fed by data")
                    }
                    None => continue,
                };
                return Err(unsupported(
                    "/model",
                    format!("a component that is not lifted reads {x}, whose value reads {why}; the value is taken once, before the nodes of the components that are not lifted run"),
                ));
            }
        }
        Ok(())
    }

    /// The document of the values the host reads: §6.8's map document of
    /// them, over the cell.
    pub fn outputs_document(&self, cell: &ModelInfo) -> Option<Value> {
        (!self.outputs.is_empty())
            .then(|| Self::values_document(cell, "lift.1.outputs", &self.outputs))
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
        if !self.inputs.is_empty() {
            let parameters: Map<String, Value> = self
                .inputs
                .iter()
                .enumerate()
                .map(|(i, (name, input))| {
                    (name.clone(), json!({"per_cell": input.per_cell, "value": crate::algebraic::frozen_state(i + 1)}))
                })
                .collect();
            entry["inputs"] = json!({
                "document": if self.has_host() { host_path(INPUTS_DOCUMENT) } else { INPUTS_DOCUMENT.to_string() },
                "evaluated": if self.has_host() { "piece" } else { "start" },
                "parameters": parameters,
            });
        }
        if !self.outputs.is_empty() && self.has_host() {
            let variables = self.outputs.iter().enumerate();
            let variables: Map<String, Value> = variables
                .map(|(i, x)| (x.clone(), json!(crate::algebraic::frozen_state(i + 1))))
                .collect();
            entry["outputs"] = json!({"document": OUTPUTS_DOCUMENT, "variables": variables});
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

    /// The inputs document: §6.8's map document of the sources, over the
    /// host. `cell` gives each parameter's own shape. `None` with no input.
    pub fn inputs_document(&self, cell: &ModelInfo) -> Option<Value> {
        if self.inputs.is_empty() {
            return None;
        }
        let reads = crate::kept::observed_reads(&self.host);
        let mut refs = BTreeSet::new();
        let mut extra = Vec::new();
        for (i, (name, input)) in self.inputs.iter().enumerate() {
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
        Some(crate::derived::frozen_residual_document(
            &self.host,
            "lift.1.inputs",
            &extra,
            &refs,
        ))
    }
}
