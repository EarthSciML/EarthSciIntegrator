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

/// What a plan keeps of the model beside the one cell it plans.
#[derive(Debug, Clone)]
pub struct Lift {
    /// The lift axes, in order, with their extents.
    pub axes: Vec<(String, i64)>,
    /// The lifted components, in document order.
    pub components: Vec<String>,
    /// The cell's parameters another component supplies, by code point.
    pub inputs: BTreeMap<String, CellInput>,
    /// The rest of the model, which the inputs' sources read.
    pub host: ModelInfo,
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
    let refused: [(&str, bool, &str); 5] = [
        ("/adjoint", rc.at("/adjoint").is_some(), "the adjoint of a recorded lift is not specified"),
        (
            "/backend",
            rc.at("/backend").is_some_and(|b| b != "host"),
            "the lowered step of a recorded lift is not specified",
        ),
        ("/output", rc.at("/output").is_some(), "outputs of the whole field are not written yet"),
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
    if let Some(name) = cell.field_terms.keys().next() {
        return Err(unsupported(
            "/model",
            format!("the equation of {name} has a term over the whole field"),
        ));
    }
    let host = read(file, flat)?;
    if let Some(x) = host.states.first() {
        return Err(unsupported(
            "/model",
            format!("{x} is a state of a component that is not lifted; only the lifted components may have states"),
        ));
    }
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
    };
    lift.check_sources()?;
    Ok((document, system, Arc::new(lift)))
}

fn extent(host: &ModelInfo, axis: &str) -> Result<i64> {
    host.index_sets.get(axis).copied().ok_or_else(|| {
        PlanError::Internal(format!("the lift axis {axis} is no index set of the model"))
    })
}

impl Lift {
    /// Every input's source has one value for the whole run: it reads no
    /// time, no data and no variable of a lifted component.
    fn check_sources(&self) -> Result<()> {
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
    fn reads(input: &CellInput, reads: &BTreeMap<String, BTreeSet<String>>) -> BTreeSet<String> {
        let mut roots = BTreeSet::new();
        crate::kept::read_strings(&input.source, &mut roots);
        let mut todo: Vec<_> = roots.into_iter().collect();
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
                "document": INPUTS_DOCUMENT, "evaluated": "start", "parameters": parameters,
            });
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
