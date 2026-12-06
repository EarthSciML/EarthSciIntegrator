//! Reading the model (spec/plan.md §4 steps 2–6) and the facts about the
//! flattened model the passes share: states, their shapes (§6.1.3), the
//! canonical state order, observed definitions and the names an expression
//! references.

use crate::derived::JACOBIAN_MODEL;
use crate::error::{codes, refuse, PlanError, Result};
use crate::operator_refs::OperatorRefs;
use crate::runconfig::RunConfig;
use earthsci_ast::{
    CouplingEntry, EsmFile, Expr, ExpressionNode, FlattenedSystem, HasSubsystems,
    VariableMapTransform, VariableType,
};
use indexmap::IndexMap;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

/// The flattened model and what the passes read from it.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    /// The model's path, resolved against the run config's directory.
    pub path: PathBuf,
    /// The model file's bytes, for `inputs.model.sha256`.
    pub bytes: Vec<u8>,
    /// The loaded document.
    pub file: EsmFile,
    /// The flattened model (§4 step 5).
    pub flat: FlattenedSystem,
    /// Index-set sizes, in the flattened model's `index_sets` order.
    pub index_sets: IndexMap<String, i64>,
    /// The state variables (keys of `state_variables` that an equation
    /// differentiates), in canonical order: sorted by code point (§4).
    pub states: Vec<String>,
    /// Each state's index sets (its declared shape, or for a lifted state
    /// the shape `flatten` records, §6.1.3); empty for a scalar.
    pub shapes: BTreeMap<String, Vec<String>>,
    /// Every array variable's index sets: the states' as in `shapes`, and
    /// the declared shape of every parameter and observed that has a
    /// non-empty one. Pass 2's locality reads it, an argument band's column
    /// being a parameter or observed (spec/plan.md §5.2.2, D105).
    pub array_shapes: BTreeMap<String, Vec<String>>,
    /// The index sets of each observed declared without a shape whose
    /// definition spans named index sets (esm-spec §4.3.4, "An undeclared
    /// result takes the union"), as EarthSciASTDiff's band context infers
    /// them: a 0-D component's coefficients lifted over a column by its
    /// couplings. §5.1.1's cell form reads them (D163).
    pub undeclared_axes: BTreeMap<String, Vec<String>>,
    /// Observed definitions: observed name → its right-hand side.
    pub observed_defs: BTreeMap<String, Expr>,
    /// The merged operator registry the flattened model's references
    /// resolve against, with what is read of each definition
    /// (operator_refs.rs); expressions keep their references (§4 step 5).
    pub operators: OperatorRefs,
    /// The derived documents' `domain` ([`crate::derived::domain_json`] of
    /// the flattened model's), built once; `None` when they have none.
    pub domain: Option<Value>,
    /// The data-fed parameters (spec/plan.md §4.1), by flattened name.
    pub data_fed: BTreeMap<String, DataFed>,
    /// The used data-fed parameters (§4.1): those a term reads, directly or
    /// through observed definitions, or an `ic` equation reads. Set by
    /// [`ModelInfo::set_used`] once the terms are known (pass 1); every
    /// term belongs to some operator, so this is the union of the
    /// operators' `forcing` (§5.3) and the `ic` equations' data-fed reads.
    pub used: BTreeSet<String>,
    /// The flattened model's algebraic equations (spec/plan.md §5.9.1), in
    /// flattened equation order.
    pub residuals: Vec<crate::algebraic::Residual>,
    /// The solved unknowns (§4): the algebraic unknowns some algebraic
    /// equation reads, directly or through observeds. They are among
    /// `states`.
    pub solved: BTreeSet<String>,
    /// The run config's `inline` components (spec/run-config.md §3.5,
    /// D144), in written order; empty when it has none.
    pub inline: Vec<String>,
    /// The held observeds of the operator this view is built for
    /// (spec/plan.md §5.4.1, D165): each is a state with the zero
    /// right-hand side in that operator's documents, and its definition is
    /// not followed. Empty for the model itself ([`ModelInfo::with_held`]).
    pub held: BTreeSet<String>,
}

/// A data-fed parameter (spec/plan.md §4.1): what the plan's `forcing`
/// records about it, and its declared `default`.
#[derive(Debug, Clone, PartialEq)]
pub struct DataFed {
    /// Its declared shape (index-set names; empty for a scalar).
    pub shape: Vec<String>,
    /// The `data_sources` key its `loader_fields` entry names.
    pub source: String,
    /// The source's `kind` as the esm format writes it (`grid`, `points`,
    /// `static`), for the derived documents' stub (§6.3).
    pub source_kind: String,
    /// The `file_variable` its `loader_fields` entry names.
    pub file_variable: String,
    /// `discrete` when its source's `temporal` has a `start` and a
    /// `frequency` or `file_period`, else `const`.
    pub cadence: &'static str,
    /// The effective records per sample EarthSciAST reports (1 or 2).
    pub records_per_sample: u8,
}

impl DataFed {
    /// Its entry in the plan's `forcing` (§3).
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "shape": self.shape,
            "source": self.source,
            "file_variable": self.file_variable,
            "cadence": self.cadence,
            "records_per_sample": self.records_per_sample,
        })
    }
}

impl ModelInfo {
    /// Sets [`ModelInfo::used`] from the terms' names (pass 1) and the `ic`
    /// equations (§4.1).
    pub fn set_used<'a>(&mut self, term_names: impl IntoIterator<Item = &'a BTreeSet<String>>) {
        let mut names = BTreeSet::new();
        for n in term_names {
            names.extend(n.iter().cloned());
        }
        for (_, e) in &self.flat.field_ics {
            names.extend(self.names_in(e));
        }
        self.used = self
            .close_over_observeds(&names)
            .into_iter()
            .filter(|n| self.data_fed.contains_key(n))
            .collect();
    }

    /// The data-fed parameters among `names`.
    pub fn forcing_among<'a>(&self, names: impl IntoIterator<Item = &'a String>) -> Vec<String> {
        names
            .into_iter()
            .filter(|n| self.data_fed.contains_key(*n))
            .cloned()
            .collect()
    }

    /// The extents of parameter `name`'s declared shape (empty for a
    /// scalar).
    pub fn param_extents(&self, name: &str) -> Vec<usize> {
        self.flat.parameters[name]
            .shape
            .iter()
            .flatten()
            .map(|x| self.index_sets.get(x).copied().unwrap_or(0) as usize)
            .collect()
    }

    /// Parameter `name`'s `default` at every element, column-major over its
    /// declared shape (a scalar default broadcast); `None` without a
    /// `default`, or with array data that does not have the shape.
    pub fn default_column_major(&self, name: &str) -> Option<Vec<f64>> {
        let ext = self.param_extents(name);
        let len: usize = ext.iter().product();
        match self.flat.parameters[name].default.as_ref()? {
            earthsci_ast::InlineValue::Scalar(x) => Some(vec![*x; len]),
            d => {
                let (dims, row_major) = d.to_dense().ok()?;
                if dims != ext {
                    return None;
                }
                // Row-major (last index fastest) to column-major (first
                // index fastest).
                let mut out = vec![0.0; len];
                for (k, x) in row_major.into_iter().enumerate() {
                    let mut rem = k;
                    let mut off = 0;
                    let mut stride = 1;
                    let mut idx = vec![0; ext.len()];
                    for d in (0..ext.len()).rev() {
                        idx[d] = rem % ext[d];
                        rem /= ext[d];
                    }
                    for d in 0..ext.len() {
                        off += idx[d] * stride;
                        stride *= ext[d];
                    }
                    out[off] = x;
                }
                Some(out)
            }
        }
    }

    /// The model as an operator with the held observeds `held` sees it
    /// (spec/plan.md §5.4.1, D165): their definitions are dropped, so no
    /// closure over observeds follows them, and the derived documents
    /// built from it declare each as a state with the zero right-hand side
    /// in place of its definition. Its states, shapes and DOFs are the
    /// model's: a held observed is not a state of the plan.
    pub fn with_held(&self, held: &BTreeSet<String>) -> ModelInfo {
        let mut out = self.clone();
        for o in held {
            out.observed_defs.remove(o);
        }
        out.held = held.clone();
        out
    }

    /// Whether `name` is a state of the flattened model.
    pub fn is_state(&self, name: &str) -> bool {
        self.shapes.contains_key(name)
    }

    /// Whether `name` is a parameter of the flattened model.
    pub fn is_parameter(&self, name: &str) -> bool {
        self.flat.parameters.contains_key(name)
    }

    /// Whether `name` is an observed of the flattened model.
    pub fn is_observed(&self, name: &str) -> bool {
        self.flat.observed_variables.contains_key(name)
    }

    /// Whether `name` is a state, parameter or observed: a *name* in the
    /// sense of spec/plan.md §5.3 (`t` and index names are not).
    pub fn is_name(&self, name: &str) -> bool {
        self.is_state(name)
            || self.is_parameter(name)
            || self.is_observed(name)
            || self.flat.state_variables.contains_key(name)
    }

    /// The number of cells of a state (1 for a scalar).
    pub fn cells(&self, state: &str) -> i64 {
        self.shapes
            .get(state)
            .map(|s| s.iter().map(|x| self.index_sets[x]).product())
            .unwrap_or(1)
    }

    /// The names (states, parameters, observeds) `e` references.
    pub fn names_in(&self, e: &Expr) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let v = serde_json::to_value(e).unwrap_or(Value::Null);
        collect_strings(&v, &mut |s| {
            if self.is_name(s) {
                out.insert(s.to_string());
            }
        });
        out
    }

    /// The names `e` references outside the condition of every `ifelse`:
    /// those whose values can move `e` continuously. A name read only in a
    /// condition gives `e` a piecewise-constant dependence, a switching
    /// surface (spec/methods.md §16), whose derivative is zero on each side.
    pub fn names_outside_conditions(&self, e: &Expr) -> BTreeSet<String> {
        // `operator_refs::for_each_read_string`, leaving out every
        // `ifelse`'s first argument.
        fn walk(v: &Value, f: &mut impl FnMut(&str)) {
            match v {
                Value::String(s) => f(s),
                Value::Array(a) => a.iter().for_each(|x| walk(x, f)),
                Value::Object(m) => {
                    let reference = crate::operator_refs::is_reference(m);
                    let ifelse = m.get("op").and_then(Value::as_str) == Some("ifelse");
                    for (k, x) in m {
                        if reference && k == "name" {
                            continue;
                        }
                        match (ifelse && k == "args", x) {
                            (true, Value::Array(a)) => a.iter().skip(1).for_each(|y| walk(y, f)),
                            _ => walk(x, f),
                        }
                    }
                }
                _ => {}
            }
        }
        let mut out = BTreeSet::new();
        let v = serde_json::to_value(e).unwrap_or(Value::Null);
        walk(&v, &mut |s| {
            if self.is_name(s) {
                out.insert(s.to_string());
            }
        });
        out
    }

    /// The states, and every observed whose definition reads a state,
    /// directly or through other observeds. Each definition is read once,
    /// then the set grows until no observed joins it.
    pub fn state_dependent(&self) -> BTreeSet<String> {
        let refs: Vec<(&String, BTreeSet<String>)> = self
            .observed_defs
            .iter()
            .map(|(o, d)| (o, self.names_in(d)))
            .collect();
        let mut out: BTreeSet<String> = self.states.iter().cloned().collect();
        loop {
            let grew = refs
                .iter()
                .filter(|(o, r)| !out.contains(*o) && r.iter().any(|n| out.contains(n)))
                .map(|(o, _)| (*o).clone())
                .collect::<Vec<_>>();
            if grew.is_empty() {
                return out;
            }
            out.extend(grew);
        }
    }

    /// `names` together with every name the definitions of the observeds
    /// among them reference, transitively (spec/plan.md §5.3).
    pub fn close_over_observeds(&self, names: &BTreeSet<String>) -> BTreeSet<String> {
        let mut out = names.clone();
        let mut todo: Vec<String> = names.iter().cloned().collect();
        while let Some(n) = todo.pop() {
            if let Some(def) = self.observed_defs.get(&n) {
                for m in self.names_in(def) {
                    if out.insert(m.clone()) {
                        todo.push(m);
                    }
                }
            }
        }
        out
    }
}

/// The names the `ic` equations of the flattened model `flat` read,
/// directly or through observed definitions, transitively (spec/plan.md
/// §4.1; spec/operator-interface.md §8.4.5).
pub fn ic_reads(flat: &FlattenedSystem) -> BTreeSet<String> {
    let defs: BTreeMap<&str, &Expr> = flat
        .equations
        .iter()
        .filter_map(|eq| defined_observed(&eq.lhs).map(|o| (o, &eq.rhs)))
        .collect();
    let names = |e: &Expr| {
        let mut out = Vec::new();
        collect_strings(&serde_json::to_value(e).unwrap_or(Value::Null), &mut |s| {
            out.push(s.to_string())
        });
        out
    };
    let mut out = BTreeSet::new();
    let mut todo: Vec<String> = flat.field_ics.iter().flat_map(|(_, e)| names(e)).collect();
    while let Some(n) = todo.pop() {
        if out.insert(n.clone()) {
            if let Some(d) = defs.get(n.as_str()) {
                todo.extend(names(d));
            }
        }
    }
    out
}

/// Every string value in a serialized expression that may read a name
/// (object keys excluded, and an operator reference's `name`, which names a
/// definition: [`crate::operator_refs::for_each_read_string`]).
pub(crate) fn collect_strings(v: &Value, f: &mut impl FnMut(&str)) {
    crate::operator_refs::for_each_read_string(v, f)
}

/// The `ranges` of a lifted equation's `faq` in a derived document
/// (spec/plan.md §6.1.2): the d-th name of `output_idx` maps to
/// `{"from": X_d}`, `X_d` the index set of dimension d of the state's shape.
/// Built rather than copied, since the bindings write the flattened ranges
/// differently.
///
/// The two have the same length: [`read`] stops with an internal error
/// when a lifted equation's do not.
pub fn lifted_ranges(output_idx: &[String], shape: &[String]) -> serde_json::Map<String, Value> {
    assert_eq!(
        output_idx.len(),
        shape.len(),
        "lifted_ranges: output_idx {output_idx:?} and shape {shape:?} differ in length"
    );
    output_idx
        .iter()
        .zip(shape)
        .map(|(i, set)| (i.clone(), serde_json::json!({"from": set})))
        .collect()
}

/// The operator node of an expression, if it is one.
pub fn node(e: &Expr) -> Option<&earthsci_ast::ExpressionNode> {
    match e {
        Expr::Operator(n) => Some(n),
        _ => None,
    }
}

/// The state a state equation's left-hand side differentiates: `D(x, t)`,
/// or the pointwise lift's `faq` over `D(index(x, …), t)` (spec/plan.md
/// §5.1.1). `None` for any other left-hand side.
pub fn differentiated(lhs: &Expr) -> Option<&str> {
    let n = node(lhs)?;
    match n.op.as_str() {
        "D" => match n.args.first()? {
            Expr::Variable(x) => Some(x),
            inner => {
                let m = node(inner)?;
                if m.op != "index" {
                    return None;
                }
                match m.args.first()? {
                    Expr::Variable(x) => Some(x),
                    _ => None,
                }
            }
        },
        "faq" => differentiated(n.expr.as_deref()?),
        _ => None,
    }
}

/// The observed an observed definition defines: a bare name, or a `faq`
/// over `index(name, …)`.
pub(crate) fn defined_observed(lhs: &Expr) -> Option<&str> {
    match lhs {
        Expr::Variable(x) => Some(x),
        Expr::Operator(n) if n.op == "faq" => defined_observed(n.expr.as_deref()?),
        Expr::Operator(n) if n.op == "index" => match n.args.first()? {
            Expr::Variable(x) => Some(x),
            _ => None,
        },
        _ => None,
    }
}

/// `path` with `.` and `..` segments removed lexically.
fn lexical_normal(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Steps 2–6 of spec/plan.md §4: resolve, load, check `solver.external`,
/// flatten, and refuse what M2 does not plan.
pub fn read(rc: &RunConfig) -> Result<ModelInfo> {
    // Step 2.
    let model = rc.model();
    if model.starts_with("toy:") {
        return Err(refuse(
            codes::TOY_MODEL_NOT_PLANNABLE,
            "/model",
            format!(
                "{model} names a hand-written toy problem, which only the conformance harness runs"
            ),
        ));
    }
    let path = rc.dir().join(model);

    // Step 3.
    let load_failed = |m: String| refuse(codes::MODEL_LOAD_FAILED, "/model", m);
    let bytes = std::fs::read(&path)
        .map_err(|e| load_failed(format!("cannot read {}: {e}", path.display())))?;
    read_loaded(rc, path, bytes, None)
}

/// [`read`] of the model's `bytes` already in hand, loaded from memory. A
/// model that refers to other files is refused: there are none to read
/// (D149). References to EarthSciAST's bundled standard library (`esm:`)
/// need no file, so they are kept.
pub fn read_bytes(rc: &RunConfig, bytes: Vec<u8>) -> Result<ModelInfo> {
    if rc.model().starts_with("toy:") {
        return read(rc);
    }
    let path = rc.dir().join(rc.model());
    let text = String::from_utf8(bytes.clone()).map_err(|e| {
        refuse(
            codes::MODEL_LOAD_FAILED,
            "/model",
            format!("the model is not UTF-8: {e}"),
        )
    })?;
    read_loaded(rc, path, bytes, Some(text))
}

/// The first reference to another file in the document `doc`, if any: a
/// `ref` (a subsystem, a template import or a coupling import) that does
/// not name EarthSciAST's bundled standard library (`esm:`). A document
/// held in memory has no directory to read such a file from (D149).
pub fn file_reference(doc: &serde_json::Value) -> Option<String> {
    use serde_json::Value;
    match doc {
        Value::Object(m) => {
            if let Some(Value::String(r)) = m.get("ref") {
                if !r.starts_with("esm:") {
                    return Some(r.clone());
                }
            }
            m.values().find_map(file_reference)
        }
        Value::Array(a) => a.iter().find_map(file_reference),
        _ => None,
    }
}

fn declared_parameter(file: &EsmFile, name: &str) -> bool {
    let path: Vec<_> = name.split('.').collect();
    let Some((variable, [root, subsystems @ ..])) = path.split_last() else {
        return false;
    };
    if let Some(model) = file.models.as_ref().and_then(|m| m.get(*root)) {
        return model
            .inline_subsystem_at(subsystems)
            .and_then(|m| m.variables.get(*variable))
            .is_some_and(|v| v.var_type == VariableType::Parameter);
    }
    file.reaction_systems
        .as_ref()
        .and_then(|systems| systems.get(*root))
        .and_then(|system| system.inline_subsystem_at(subsystems))
        .is_some_and(|system| system.parameters.contains_key(*variable))
}

fn parameter_map(entry: &CouplingEntry) -> Option<(&str, &str)> {
    match entry {
        CouplingEntry::VariableMap {
            from,
            to,
            transform: VariableMapTransform::Named(kind),
            factor: None,
            ..
        } if kind == "param_to_var" => Some((from, to)),
        _ => None,
    }
}

/// EarthSciAST 0.18 applies named maps in written order. A later edge can
/// introduce a read of a parameter that an earlier edge has already removed.
/// Use the surviving source before flattening, including for imported edges
/// and the shape of a data-fed source. Keep edge positions for term provenance.
pub fn resolve_parameter_chains(file: &EsmFile) -> Result<Cow<'_, EsmFile>> {
    let Some(authored) = &file.coupling else {
        return Ok(Cow::Borrowed(file));
    };
    let expanded = if authored
        .iter()
        .any(|edge| matches!(edge, CouplingEntry::CouplingImport { .. }))
    {
        earthsci_ast::expand_coupling_imports(file, &Default::default())
            .map_err(|e| refuse(codes::MODEL_FLATTEN_FAILED, "/model", e.to_string()))?
    } else {
        None
    };
    let entries = expanded.as_ref().unwrap_or(authored);
    let mut direct = BTreeMap::new();
    for (from, to) in entries.iter().filter_map(parameter_map) {
        if declared_parameter(file, to) {
            direct.entry(to).or_insert(from);
        }
    }
    let mut resolved = BTreeMap::new();
    for &target in direct.keys() {
        let mut path = BTreeSet::new();
        let mut source = target;
        while let Some(&from) = direct.get(source) {
            if let Some(&known) = resolved.get(source) {
                source = known;
                break;
            }
            if !path.insert(source) {
                return Err(refuse(
                    codes::MODEL_FLATTEN_FAILED,
                    "/model",
                    format!("cyclic param_to_var chain through {source} has no surviving source"),
                ));
            }
            source = from;
        }
        resolved.extend(path.into_iter().map(|name| (name, source)));
    }
    let changes: Vec<_> = entries
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| {
            let (from, to) = parameter_map(entry)?;
            let &source = resolved.get(from)?;
            (direct.contains_key(to) && source != from).then(|| (index, source.to_string()))
        })
        .collect();
    if changes.is_empty() {
        return Ok(Cow::Borrowed(file));
    }
    let mut entries = expanded.unwrap_or_else(|| authored.clone());
    for (index, source) in changes {
        if let CouplingEntry::VariableMap { from, .. } = &mut entries[index] {
            *from = source;
        }
    }
    let mut normalized = file.clone();
    normalized.coupling = Some(entries);
    Ok(Cow::Owned(normalized))
}

/// Steps 3–6 once the model's bytes are read: loaded from `path` (`text`
/// `None`), or from `text`, as EarthSciAST loads the file at `path`.
fn read_loaded(
    rc: &RunConfig,
    path: std::path::PathBuf,
    bytes: Vec<u8>,
    text: Option<String>,
) -> Result<ModelInfo> {
    let load_failed = |m: String| refuse(codes::MODEL_LOAD_FAILED, "/model", m);
    let loaded = match &text {
        None => earthsci_ast::load_path(&path),
        Some(text) => match earthsci_ast::document_json_text(text, &path) {
            Err(e) => Err(e),
            Ok(json) => {
                // Refused before EarthSciAST loads it, which would read the file
                // (from the host's filesystem on a native build).
                if let Some(r) = serde_json::from_str(&json)
                    .ok()
                    .as_ref()
                    .and_then(file_reference)
                {
                    return Err(load_failed(format!(
                    "the model refers to the file {r}, and a model planned from memory cannot refer to other files (D149)"
                )));
                }
                // The base EarthSciAST's `load_path` takes: the model's own
                // directory. Only bundled references remain, which do not read it.
                let base = path.parent().map(Path::to_path_buf);
                earthsci_ast::load_string_with_options(
                    &json,
                    &earthsci_ast::LoadOptions {
                        base_path: base,
                        ..Default::default()
                    },
                )
            }
        },
    };
    let file = loaded.map_err(|e| {
        // A `solver.time_span` EarthSciAST rejects at load takes its rule-14
        // code (spec/plan.md §7.2).
        serde_json::from_slice::<serde_json::Value>(&bytes)
            .ok()
            .and_then(|doc| crate::time::model_span_refusal(&doc))
            .unwrap_or_else(|| load_failed(e.to_string()))
    })?;
    let validation = earthsci_ast::validate(&file);
    if !validation.is_valid {
        return Err(load_failed(format!(
            "the model does not validate: {:?} {:?}",
            validation.schema_errors, validation.structural_errors
        )));
    }

    // Step 4.
    check_external(rc, &file, &path)?;

    // Step 5. EarthSciAST's Rust `load_path` has lowered `enum` nodes; esm
    // 2.0.0 has no `table_lookup` (EarthSciAST 0.11 refuses it at load as a
    // removed op). Operator references are kept, never expanded: they
    // resolve against the merged registry `flatten` carries
    // (operator_refs.rs).
    let flat = earthsci_ast::flatten(resolve_parameter_chains(&file)?.as_ref())
        .map_err(|e| refuse(codes::MODEL_FLATTEN_FAILED, "/model", e.to_string()))?;
    let operators = OperatorRefs::new(&flat.template_registry);

    // Step 6.
    let scope = |code, m: String| Err(refuse(code, "/model", m));
    if !flat.continuous_events.is_empty() || !flat.discrete_events.is_empty() {
        return scope(
            codes::UNSUPPORTED_EVENT,
            "the flattened model has events; condition and map operators arrive at M4b".into(),
        );
    }
    // At the parameter-update place, a `crossing` rule on any parameter
    // takes the more specific code, whatever the parameters' order (§4 step 6).
    let crossing = |v: &earthsci_ast::ModelVariable| {
        v.update.as_ref().is_some_and(|u| {
            u.rules()
                .iter()
                .any(|r| matches!(r, earthsci_ast::ParameterUpdate::Crossing { .. }))
        })
    };
    if let Some((name, _)) = flat.parameters.iter().find(|(_, v)| crossing(v)) {
        return scope(
            codes::UNSUPPORTED_CROSSING_UPDATE,
            format!("parameter {name} has a crossing update rule, which is not in v1 (D22)"),
        );
    }
    // Data-fed parameters (§4.1): those a `loader_fields` entry names. Each
    // one's rule must be a single `data` rule with `from`; any other rule,
    // on any parameter, is refused.
    let fed: BTreeMap<&str, &earthsci_ast::LoaderField> = flat
        .loader_fields
        .iter()
        .map(|f| (f.name.as_str(), f))
        .collect();
    let allowed = |name: &str, v: &earthsci_ast::ModelVariable| match &v.update {
        None => true,
        Some(u) => {
            fed.contains_key(name)
                && matches!(u.rules(), [r @ earthsci_ast::ParameterUpdate::Data { .. }]
                    if r.value().is_some_and(|x| x.from.is_some()))
        }
    };
    if let Some((name, v)) = flat.parameters.iter().find(|(n, v)| !allowed(n, v)) {
        let kinds: Vec<&str> = v
            .update
            .iter()
            .flat_map(|u| u.rules().iter().map(|r| r.kind()))
            .collect();
        return scope(
            codes::UNSUPPORTED_PARAMETER_UPDATE,
            format!(
                "parameter {name} has the update rules {kinds:?}; M2 plans only a data-fed parameter's single data rule (D75, D87)"
            ),
        );
    }
    if let Some(f) = flat
        .loader_fields
        .iter()
        .find(|f| !flat.parameters.contains_key(&f.name))
    {
        return scope(
            codes::UNSUPPORTED_FORCING,
            format!(
                "the loader_fields entry {} (source {}, file variable {}) names no parameter of the flattened model",
                f.name, f.source, f.file_variable
            ),
        );
    }
    let mut data_fed = BTreeMap::new();
    for f in &flat.loader_fields {
        let src = file.data_sources.as_ref().and_then(|d| d.get(&f.source));
        let temporal = src.and_then(|s| s.temporal.as_ref());
        let discrete = temporal.is_some_and(|t| {
            t.start.is_some() && (t.frequency.is_some() || t.file_period.is_some())
        });
        if f.records_per_sample == 2 && !discrete {
            return scope(
                codes::FORCING_RECORDS_INVALID,
                format!(
                    "data-fed parameter {} asks for 2 records per sample, but its source {}'s temporal block is not time-varying (it needs a start and a frequency or file_period), so there is no successor record",
                    f.name, f.source
                ),
            );
        }
        let source_kind = src
            .and_then(|s| serde_json::to_value(&s.kind).ok())
            .and_then(|k| k.as_str().map(str::to_string))
            .ok_or_else(|| {
                PlanError::Internal(format!(
                    "data-fed parameter {} names the source {}, which the loaded model does not hold",
                    f.name, f.source
                ))
            })?;
        data_fed.insert(
            f.name.clone(),
            DataFed {
                shape: flat.parameters[&f.name].shape.clone().unwrap_or_default(),
                source: f.source.clone(),
                source_kind,
                file_variable: f.file_variable.clone(),
                cadence: if discrete { "discrete" } else { "const" },
                records_per_sample: f.records_per_sample,
            },
        );
    }
    let mut index_sets = IndexMap::new();
    for (name, set) in &flat.index_sets {
        match (set.kind.as_str(), set.size) {
            ("interval", Some(n)) => {
                index_sets.insert(name.clone(), n);
            }
            _ => {
                return scope(
                    codes::UNSUPPORTED_INDEX_SET,
                    format!("index set {name} is not an interval with an integer size"),
                )
            }
        }
    }
    // §4 step 7 (§6.1.4, D81).
    let top_level = file
        .models
        .iter()
        .flat_map(|m| m.keys())
        .chain(file.reaction_systems.iter().flat_map(|r| r.keys()));
    let top_level: Vec<&String> = top_level.collect();
    for n in [JACOBIAN_MODEL, crate::derived::FROZEN_COMPONENT] {
        if top_level.iter().any(|k| k.as_str() == n) {
            return scope(
                codes::RESERVED_COMPONENT_NAME,
                format!("the model has a top-level component named {n}, which the derived documents reserve"),
            );
        }
    }

    let mut states = BTreeSet::new();
    let mut observed_defs = BTreeMap::new();
    for eq in &flat.equations {
        if let Some(x) = differentiated(&eq.lhs) {
            if flat.state_variables.contains_key(x) {
                states.insert(x.to_string());
            }
        } else if let Some(o) = defined_observed(&eq.lhs) {
            if flat.observed_variables.contains_key(o) {
                observed_defs.insert(o.to_string(), eq.rhs.clone());
            }
        }
    }
    let mut info = ModelInfo {
        path,
        bytes,
        file,
        flat,
        index_sets,
        states: states.into_iter().collect(),
        shapes: BTreeMap::new(),
        array_shapes: BTreeMap::new(),
        undeclared_axes: BTreeMap::new(),
        observed_defs,
        operators,
        domain: None,
        data_fed,
        used: BTreeSet::new(),
        residuals: Vec::new(),
        solved: BTreeSet::new(),
        inline: rc
            .at("/inline")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        held: BTreeSet::new(),
    };
    // §4: the solved unknowns are states of the plan (D121).
    info.solved = crate::algebraic::solved_unknowns(&info);
    let mut starts = guess_starts(&info.flat, &info.solved);
    rewrite_mapped_guesses(&info.file, &info.flat, &mut starts)?;
    info.flat.field_ics.extend(starts);
    for z in info.solved.clone() {
        if !info.states.contains(&z) {
            info.states.push(z);
        }
    }
    info.states.sort();
    // Every reference resolves, through every body it reaches, against the
    // merged registry (esm-spec §9.6.4 rule 7), so the derived documents'
    // `operators` blocks (§6.1.5) can always be written.
    let mut roots = Vec::new();
    for e in info
        .flat
        .equations
        .iter()
        .flat_map(|eq| [&eq.lhs, &eq.rhs])
        .chain(info.flat.field_ics.iter().map(|(_, e)| e))
    {
        crate::operator_refs::referenced_definitions(
            &serde_json::to_value(e).unwrap_or(Value::Null),
            &mut roots,
        );
    }
    info.operators
        .reachable_definitions(&roots)
        .map_err(PlanError::Internal)?;
    if let Some(d) = &info.flat.domain {
        info.domain = crate::derived::domain_json(d)?;
    }
    // A lifted state's shape is the one `flatten` records on it (§6.1.3).
    for s in info.states.clone() {
        let declared = info.flat.state_variables[&s]
            .shape
            .clone()
            .unwrap_or_default();
        info.shapes.insert(s, declared);
    }
    let declared = |v: &earthsci_ast::ModelVariable| v.shape.clone().filter(|s| !s.is_empty());
    let mut arrays: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (n, v) in info
        .flat
        .parameters
        .iter()
        .chain(info.flat.observed_variables.iter())
    {
        if let Some(s) = declared(v) {
            arrays.insert(n.clone(), s);
        }
    }
    arrays.extend(info.shapes.iter().map(|(k, v)| (k.clone(), v.clone())));
    info.array_shapes = arrays;
    info.undeclared_axes = undeclared_axes(&info.flat)?;
    check_shapes(&info)?;
    info.residuals = crate::algebraic::residuals(&info)?;
    Ok(info)
}

/// [`ModelInfo::undeclared_axes`]: EarthSciASTDiff's band context over the
/// flattened model, restricted to observeds declared without a shape.
fn undeclared_axes(flat: &FlattenedSystem) -> Result<BTreeMap<String, Vec<String>>> {
    if flat.observed_variables.values().all(|v| v.shape.is_some()) {
        return Ok(BTreeMap::new());
    }
    let sv = crate::astdiff::sysview(flat)
        .map_err(|e| PlanError::Internal(format!("sysview_flat: {}", e.0)))?;
    let ctx = earthsci_astdiff::ctx_of(&sv)
        .map_err(|e| PlanError::Internal(format!("ctx_of: {}", e.0)))?;
    Ok(ctx
        .axes
        .into_iter()
        .filter(|(n, _)| {
            flat.observed_variables
                .get(n)
                .is_some_and(|v| v.shape.is_none())
        })
        .collect())
}

/// The shapes the derived documents read hold together (§6.1.2, §6.1.3):
/// every index set of a state's shape is an index set of the flattened
/// model; a lifted state's recorded shape has the lift's extents, index set
/// by index set; and a lifted equation's `output_idx` names one index per
/// dimension of its state's shape. EarthSciAST 0.8's `flatten` guarantees
/// all three, so a failure is an internal error, not a refusal.
fn check_shapes(info: &ModelInfo) -> Result<()> {
    let internal = |m: String| Err(PlanError::Internal(m));
    for (s, shape) in &info.shapes {
        if let Some(set) = shape.iter().find(|set| !info.index_sets.contains_key(*set)) {
            return internal(format!(
                "state {s} has the index set {set} in its shape, which the flattened model does not declare"
            ));
        }
    }
    for (s, extents) in &info.flat.lifted_shapes {
        let Some(shape) = info.shapes.get(s) else {
            continue;
        };
        let sizes: Vec<i64> = shape.iter().map(|set| info.index_sets[set]).collect();
        if &sizes != extents {
            return internal(format!(
                "flatten recorded the shape {shape:?} (extents {sizes:?}) on the lifted state {s}, whose lift has the extents {extents:?}"
            ));
        }
    }
    for (i, eq) in info.flat.equations.iter().enumerate() {
        if !info.flat.equation_lifted.get(i).copied().unwrap_or(false) {
            continue;
        }
        let Some(x) = differentiated(&eq.lhs).filter(|x| info.shapes.contains_key(*x)) else {
            continue;
        };
        let n = node(&eq.rhs)
            .and_then(|n| n.output_idx.as_ref())
            .map_or(0, Vec::len);
        if n != info.shapes[x].len() {
            return internal(format!(
                "the lifted equation {i} of state {x} has {n} output indices, but the state's shape {:?} has {} dimensions",
                info.shapes[x],
                info.shapes[x].len()
            ));
        }
    }
    Ok(())
}

/// The starting value of each solved unknown (§4) that no `field_ics` entry
/// starts but a `guesses` entry does (spec/plan.md §6.1.2, D167): its guess,
/// as the `ic` equation every derived document writes, the solved unknowns
/// in code-point order. A model with no time derivative spells such a guess
/// as an initialization equation (esm-spec §11.4.4: MOSAIC Kelvin's
/// `aw ~ aw0`), and EarthSciAST's `z0` reads it (API_SPEC §5.8); the derived
/// documents carry only `field_ics`, so without it the unknown would have no
/// starting value. An integer guess is written as a number, as Julia's
/// `guesses` hold it.
pub fn guess_starts(flat: &FlattenedSystem, solved: &BTreeSet<String>) -> Vec<(String, Expr)> {
    let started: BTreeSet<&str> = flat.field_ics.iter().map(|(x, _)| x.as_str()).collect();
    solved
        .iter()
        .filter(|z| !started.contains(z.as_str()))
        .filter_map(|z| {
            let g = flat.guesses.get(z)?;
            let g = match g {
                Expr::Integer(i) => Expr::Number(*i as f64),
                other => other.clone(),
            };
            Some((z.clone(), g))
        })
        .collect()
}

/// EarthSciAST 0.17.0 applies named variable maps to equations but skips
/// guesses (EarthSciAST#846). Replay those substitutions in coupling order
/// before a guess becomes an initial condition. Expression transforms
/// retain the target's name as an observed and need no substitution.
fn rewrite_mapped_guesses(
    file: &EsmFile,
    flat: &FlattenedSystem,
    starts: &mut [(String, Expr)],
) -> Result<()> {
    if earthsci_ast::LIBRARY_VERSION != "0.17.0"
        || starts.is_empty()
        || flat.metadata.bound_inputs.is_empty()
    {
        return Ok(());
    }
    let coupling = earthsci_ast::expand_coupling_imports(file, &Default::default())
        .map_err(|e| refuse(codes::MODEL_FLATTEN_FAILED, "/model", e.to_string()))?;
    let merged = &flat.metadata.merged_variable_renames;
    for entry in coupling.iter().flatten() {
        let CouplingEntry::VariableMap {
            from,
            to,
            transform: VariableMapTransform::Named(_),
            factor,
            ..
        } = entry
        else {
            continue;
        };
        let from = merged.get(from).unwrap_or(from);
        let to = merged.get(to).unwrap_or(to);
        let source = Expr::Variable(from.clone());
        let replacement = match factor {
            Some(factor) if *factor != 1.0 => Expr::operator(ExpressionNode {
                op: "*".into(),
                args: vec![Expr::Number(*factor), source],
                ..Default::default()
            }),
            _ => source,
        };
        let substitutions = std::iter::once((to.clone(), replacement)).collect();
        for (_, guess) in starts.iter_mut() {
            *guess =
                rename_guess_join_refs(&earthsci_ast::substitute(guess, &substitutions), to, from);
        }
    }
    Ok(())
}

// Join clauses store references as strings outside the expression children.
fn rename_guess_join_refs(expr: &Expr, to: &str, from: &str) -> Expr {
    let Expr::Operator(node) = expr else {
        return expr.clone();
    };
    let mut out = node.map_children(&mut |child| rename_guess_join_refs(child, to, from));
    let rename = |name: &mut String| {
        if name == to {
            *name = from.into();
        }
    };
    for join in out.join.iter_mut().flatten() {
        join.on.iter_mut().flatten().for_each(rename);
        if let Some(overlap) = &mut join.overlap {
            overlap
                .src_env
                .iter_mut()
                .chain(&mut overlap.tgt_env)
                .for_each(rename);
        }
    }
    Expr::operator(out)
}

/// Step 4 of spec/plan.md §4: the model's `solver.external`, resolved with
/// the model's directory as base, must equal the run config's own location
/// written the same way.
fn check_external(rc: &RunConfig, file: &EsmFile, model_path: &Path) -> Result<()> {
    if file
        .solver
        .as_ref()
        .and_then(|s| s.external.as_ref())
        .is_none()
    {
        return Ok(());
    }
    let model_dir = model_path.parent().unwrap_or(Path::new("."));
    let theirs = earthsci_ast::solver_external_location(file, Some(model_dir))
        .map_err(|e| refuse(codes::MODEL_LOAD_FAILED, "/model", e.to_string()))?;
    // The run config's location, spelled by the same accessor: an absolute,
    // dot-segment-free path given to it as an absolute `external`.
    let abs = if rc.path.is_absolute() {
        rc.path.clone()
    } else {
        std::env::current_dir()
            .map_err(|e| PlanError::Io(e.to_string()))?
            .join(&rc.path)
    };
    let abs = lexical_normal(&abs);
    let mut probe = file.clone();
    if let Some(s) = probe.solver.as_mut() {
        s.external = Some(abs.to_string_lossy().into_owned());
    }
    let ours = earthsci_ast::solver_external_location(&probe, None)
        .map_err(|e| PlanError::Io(e.to_string()))?;
    if theirs != ours {
        return Err(refuse(
            codes::SOLVER_EXTERNAL_MISMATCH,
            "/model",
            format!(
                "the model's solver.external resolves to {}, not to this run config ({})",
                theirs.unwrap_or_default(),
                ours.unwrap_or_default()
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "differ in length")]
    fn lifted_faq_ranges_lengths() {
        lifted_ranges(&["i".into(), "j".into()], &["cell".into()]);
    }

    #[test]
    fn lifted_faq_ranges() {
        let r = lifted_ranges(
            &["i".into(), "j".into(), "k".into()],
            &["lon".into(), "lat".into(), "lev".into()],
        );
        assert_eq!(
            Value::Object(r),
            serde_json::json!({"i": {"from": "lon"}, "j": {"from": "lat"}, "k": {"from": "lev"}})
        );
    }
}
