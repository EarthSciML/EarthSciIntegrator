//! Runs of one loaded plan with other values (D218): what `run_plan
//! --serve` does with each request line, and the WebAssembly replay
//! (`examples/wasm_replay.rs`) with each request it is given. A request is
//! a JSON object whose `values` map each name to a state (its initial
//! value), a scalar parameter, or an array parameter, a value a number or
//! nested arrays with the first index outermost, as a document's
//! `default`. A run is the run of the plan with those values as the
//! variables' defaults: its initial state is EarthSciAST's, `ic` equations
//! evaluated with them, and the other scalar parameters are the plan's; an
//! array parameter keeps the value last given.
//!
//! Nothing here reads a file or a clock, so it serves `wasm32`.

use crate::forcing::ForcingTimeline;
use crate::planned::{InitialStates, LoadedPlan};
use crate::schedule::{ForwardRun, RunSpec};
use crate::Error;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A loaded plan, ready for runs with other values.
pub struct Server {
    /// The run spec every run uses: set its run-time options (threads,
    /// lanes) on it.
    pub spec: RunSpec<f64>,
    /// The canonical DOFs of each state, by its flattened name.
    pub dofs: BTreeMap<String, Vec<usize>>,
    timeline: Arc<ForcingTimeline>,
    initial: InitialStates,
    u0: Vec<f64>,
    p0: Vec<f64>,
    /// The array parameters given so far, which later runs keep.
    array_defaults: Map<String, Value>,
}

impl Server {
    /// The server of a plan loaded with its array parameters in run-time
    /// slots (`load_plan_with_array_inputs` or
    /// `load_plan_files_with_array_inputs`). The plan must have an initializer.
    pub fn new(lp: LoadedPlan<f64>) -> Result<Self, Error> {
        let initial = lp
            .initial
            .ok_or_else(|| Error::Config("the loaded plan has no initializer".into()))?;
        let mut spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None)?;
        spec.record_recoveries = true;
        let (u0, p0) = (spec.u0(), spec.problem.p.clone());
        Ok(Self {
            spec,
            dofs: lp.state_dofs,
            timeline: lp.timeline,
            initial,
            u0,
            p0,
            array_defaults: Map::new(),
        })
    }

    /// The initial state and parameters of the run with `values`, before
    /// [`apply`](Self::apply): the initial state the plan with these
    /// defaults (and the array parameters given before) starts from, its ic
    /// equations evaluated with them, and the plan's parameters.
    pub fn initial(&self, values: &Map<String, Value>) -> Result<(Vec<f64>, Vec<f64>), String> {
        let mut defaults = self.array_defaults.clone();
        defaults.extend(
            values
                .iter()
                .map(|(name, value)| (name.clone(), value.clone())),
        );
        let u = if defaults.is_empty() {
            self.u0.clone()
        } else {
            self.initial
                .with_defaults(&defaults)
                .map_err(|e| format!("initial state: {e}"))?
        };
        Ok((u, self.p0.clone()))
    }

    /// Puts `values` into the initial state `u` and the parameters `p` of
    /// [`initial`](Self::initial), and sets the array parameters among them
    /// for this run and the later ones after every value passes validation.
    pub fn apply(
        &mut self,
        values: &Map<String, Value>,
        u: &mut [f64],
        p: &mut [f64],
    ) -> Result<(), String> {
        let names = &self.spec.problem.param_names;
        let mut updates = Vec::new();
        let mut defaults = Vec::new();
        for (name, value) in values {
            let x = flatten(value).map_err(|e| format!("{name}: {e}"))?;
            if let Some(js) = self.dofs.get(name) {
                if x.len() != js.len() {
                    return Err(format!(
                        "{name}: {} values for {} elements",
                        x.len(),
                        js.len()
                    ));
                }
                for (&j, &v) in js.iter().zip(&x) {
                    u[j] = v;
                }
            } else if let Some(i) = names.iter().position(|n| n == name) {
                match x[..] {
                    [v] => p[i] = v,
                    _ => {
                        return Err(format!(
                            "{name}: a scalar parameter given {} values",
                            x.len()
                        ))
                    }
                }
            } else {
                let Some(update) = self.timeline.prepare_array_parameter(name, &x)? else {
                    return Err(format!(
                        "{name} is no state, scalar parameter or array parameter a document reads"
                    ));
                };
                updates.push(update);
                defaults.push((name, value));
            }
        }
        if !updates.is_empty() {
            self.timeline.apply_array_parameters(updates);
            self.array_defaults.extend(
                defaults
                    .into_iter()
                    .map(|(name, value)| (name.clone(), value.clone())),
            );
        }
        Ok(())
    }

    /// The forward run from `u` with `p`, an error naming the operators'
    /// faults.
    pub fn run(&self, u: &[f64], p: &[f64]) -> Result<ForwardRun<f64>, String> {
        self.spec.forward_with_initial_defaults(u, p).map_err(|e| {
            let faults: String = self
                .spec
                .problem
                .operators
                .iter()
                .filter_map(|op| op.fault().map(|f| format!("; operator {}: {f}", op.name())))
                .collect();
            format!("forward: {e}{faults}")
        })
    }

    /// Every state at every output time of `outputs`:
    /// `{"t": [...], "states": {name: [[...], ...]}}`.
    pub fn states_json(&self, outputs: &[(f64, Vec<f64>)]) -> Value {
        states_json(&self.dofs, outputs)
    }
}

/// Every state at every output time: `{"t": [...], "states": {name: [[...], ...]}}`.
pub fn states_json(dofs: &BTreeMap<String, Vec<usize>>, outputs: &[(f64, Vec<f64>)]) -> Value {
    let mut states = Map::new();
    for (name, js) in dofs {
        let rows: Vec<Vec<f64>> = outputs
            .iter()
            .map(|(_, u)| js.iter().map(|&j| u[j]).collect())
            .collect();
        states.insert(name.clone(), serde_json::json!(rows));
    }
    let t: Vec<f64> = outputs.iter().map(|(t, _)| *t).collect();
    serde_json::json!({"t": t, "states": states})
}

/// A JSON value flattened column-major: a number, or arrays nested with the
/// first index outermost, as a document's `default`.
pub fn flatten(v: &Value) -> Result<Vec<f64>, String> {
    if !v.is_array() {
        return Ok(vec![v.as_f64().ok_or("neither a number nor an array")?]);
    }
    let mut shape = Vec::new();
    let mut at = v;
    while let Some(a) = at.as_array() {
        shape.push(a.len());
        match a.first() {
            Some(x) => at = x,
            None => break,
        }
    }
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n);
    for f in 0..n {
        // Element f, the first index fastest.
        let (mut rest, mut x) = (f, v);
        for &len in &shape {
            let i = rest % len;
            rest /= len;
            x = x
                .as_array()
                .and_then(|a| a.get(i))
                .ok_or("a ragged array")?;
        }
        out.push(x.as_f64().ok_or("an array of other than numbers")?);
    }
    Ok(out)
}
