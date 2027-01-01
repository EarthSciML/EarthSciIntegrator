//! Pass 6, the derived documents (spec/plan.md §6, D68, D69).
//!
//! Both documents are JSON objects written by EarthSciASTDiff's
//! `stable_json` (§2.2). The right-hand-side document (§6.1) declares the
//! flattened model's states, parameters and live observeds in models named
//! after their components and holds one operator's terms; the Jacobian
//! document (§6.2) is EarthSciASTDiff's evaluation document of it, which
//! zeroes every state equation and adds the band fields `JacobianEval.J_k`.

use crate::error::{PlanError, Result};
use crate::model::{defined_observed, differentiated, lifted_ranges, node, ModelInfo};
use crate::terms::{component_of, Term};
use earthsci_ast::{Domain, Expr, ModelVariable, VariableType};
use earthsci_astdiff::{JacEntry, SysView};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The esm version a derived document declares (§6.1).
pub const ESM_VERSION: &str = "2.6.0";

/// The model the Jacobian document adds for its band fields (§6.2), and the
/// top-level component name a model may not use (§6.1.4). EarthSciASTDiff's
/// `evaluation_document` chooses it and exports no constant for it, so
/// [`jacobian_document`] checks the document it writes against this one.
pub const JACOBIAN_MODEL: &str = "JacobianEval";

/// The document `doc` as parsing its bytes ([`to_bytes`]) gives it: every
/// object's keys in code-point order, the order `stable_json` writes them
/// in. EarthSciAST keeps a document's key order, so a document loaded from
/// this form is laid out as one loaded from its bytes. The keys are sorted
/// in place: nothing is copied.
pub fn wire_form(mut doc: Value) -> Value {
    doc.sort_all_objects();
    doc
}

/// A derived document's bytes: EarthSciASTDiff's `stable_json` (§2.2).
pub fn to_bytes(doc: &Value) -> Vec<u8> {
    earthsci_astdiff::stable_json(doc).into_bytes()
}

/// A model or subsystem of the component tree (§6.1.1).
#[derive(Default)]
struct Component {
    variables: Map<String, Value>,
    equations: Vec<Value>,
    subsystems: BTreeMap<String, Component>,
}

impl Component {
    fn to_json(&self) -> Value {
        let mut out = Map::new();
        out.insert("variables".into(), Value::Object(self.variables.clone()));
        out.insert("equations".into(), Value::Array(self.equations.clone()));
        if !self.subsystems.is_empty() {
            let subs: Map<String, Value> = self
                .subsystems
                .iter()
                .map(|(k, c)| (k.clone(), c.to_json()))
                .collect();
            out.insert("subsystems".into(), Value::Object(subs));
        }
        Value::Object(out)
    }
}

/// The component tree: top-level models by name.
#[derive(Default)]
struct Tree(BTreeMap<String, Component>);

impl Tree {
    /// The component at dotted path `path`, created with its ancestors.
    fn at(&mut self, path: &str) -> &mut Component {
        let mut segs = path.split('.');
        let first = segs.next().unwrap_or_default();
        let mut c = self.0.entry(first.to_string()).or_default();
        for s in segs {
            c = c.subsystems.entry(s.to_string()).or_default();
        }
        c
    }

    /// Declares the flattened variable `name` in its component.
    fn declare(&mut self, name: &str, var: Value) {
        let local = name.rsplit_once('.').map(|(_, v)| v).unwrap_or(name);
        self.at(component_of(name))
            .variables
            .insert(local.to_string(), var);
    }

    fn push(&mut self, subject: &str, eq: Value) {
        self.at(component_of(subject)).equations.push(eq);
    }

    fn to_json(&self) -> Value {
        Value::Object(
            self.0
                .iter()
                .map(|(k, c)| (k.clone(), c.to_json()))
                .collect(),
        )
    }
}

pub(crate) fn expr_json(e: &Expr) -> Value {
    serde_json::to_value(e).unwrap_or(Value::Null)
}

/// A variable's declaration (§6.1.1): `{"type": T}` plus `shape` and
/// `default` when present.
fn variable_json(v: &ModelVariable, shape: &[String]) -> Value {
    let mut out = Map::new();
    let t = if v.var_type == VariableType::Parameter {
        "parameter"
    } else {
        "unknown"
    };
    out.insert("type".into(), json!(t));
    if !shape.is_empty() {
        out.insert("shape".into(), json!(shape));
    }
    if let Some(d) = &v.default {
        out.insert(
            "default".into(),
            serde_json::to_value(d).unwrap_or(Value::Null),
        );
    }
    Value::Object(out)
}

/// The zero right-hand side of a state (§6.1.2): `0.0` for a scalar, a
/// `makearray` of `0.0` over the whole array otherwise.
pub fn zero(info: &ModelInfo, state: &str) -> Value {
    let shape = &info.shapes[state];
    if shape.is_empty() {
        return json!(0.0);
    }
    let region: Vec<Value> = shape
        .iter()
        .map(|s| json!([1, info.index_sets[s]]))
        .collect();
    json!({"op": "makearray", "args": [], "regions": [region], "values": [0.0]})
}

/// The sum `t_1 + t_2 + …` of `terms` as one n-ary `+` in term order, or
/// the one term itself (§6.1.2, D164); `None` for no term. One node keeps
/// the document's nesting independent of the number of terms, within what
/// EarthSciAST reads back from text.
fn fold<'a>(terms: impl IntoIterator<Item = &'a Expr>) -> Option<Value> {
    let mut args: Vec<Value> = terms.into_iter().map(expr_json).collect();
    match args.len() {
        0 => None,
        1 => args.pop(),
        _ => Some(json!({"op": "+", "args": args})),
    }
}

/// §6.16: the initial-state document, which a run's initial state is
/// built from when a derived document's own would not be the model's: an
/// `ic` equation reads a data-fed parameter, which a document of an
/// operator that does not read it declares as an ordinary one (§6.3), or
/// the model has an initialization system, which no operator's document
/// carries. `None` otherwise.
///
/// It is the right-hand-side document of no terms, as the state document
/// is (§6.11), with the data-fed parameters the `ic` equations read
/// declared with their `data` rule, and with the equations of the
/// initialization system after the `ic` equations.
pub fn initial_state_document(info: &ModelInfo) -> Option<Value> {
    let fed: BTreeSet<String> = crate::model::ic_reads(&info.flat)
        .into_iter()
        .filter(|p| info.data_fed.contains_key(p))
        .collect();
    if fed.is_empty() && info.flat.initialization_equations.is_empty() {
        return None;
    }
    let mut roots = BTreeSet::new();
    for e in crate::model::start_expressions(&info.flat) {
        roots.extend(info.names_in(e));
    }
    let live = live_observeds(info, &roots);
    let mut tree = tree(
        info,
        &live,
        &fed,
        &|i, x| state_rhs(info, i, x, &[]),
        &BTreeMap::new(),
    );
    for eq in &info.flat.initialization_equations {
        let (lhs, rhs) = (expr_json(&eq.lhs), expr_json(&eq.rhs));
        let mut targets = BTreeSet::new();
        started(&lhs, &mut targets);
        started(&rhs, &mut targets);
        // An equation is an initialization equation because it has an `ic`.
        let x = targets.first().cloned().unwrap_or_default();
        tree.push(&x, json!({"lhs": lhs, "rhs": rhs}));
    }
    let mut models = tree.to_json();
    info.operators
        .attach_operators(&mut models)
        .expect("every reference resolves against the merged registry");
    Some(document(
        info,
        "initial-state",
        models,
        data_sources_stub(info, &fed),
    ))
}

/// The variables whose starting value `ic(x)` the serialized expression `e`
/// names.
fn started(e: &Value, out: &mut BTreeSet<String>) {
    match e {
        Value::Object(o) => {
            if o.get("op").and_then(Value::as_str) == Some("ic") {
                out.extend(
                    o.get("args")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .map(str::to_string),
                );
            }
            o.values().for_each(|v| started(v, out));
        }
        Value::Array(a) => a.iter().for_each(|v| started(v, out)),
        _ => {}
    }
}

/// §6.15 (D287): the initial-condition document of the right-hand-side
/// document `rhs`, the same document with each state's equation `D(x)`
/// set to its `ic` expression, or to its zero right-hand side when it has
/// none, and no `ic` equations. Evaluated at $t_0$, its right-hand side is
/// the initial state the `ic` equations give, so its products with respect
/// to the parameters and the data-fed parameters are those of the initial
/// state.
///
/// The data-fed parameters the `ic` equations read are declared with their
/// `data` rule, with their sources' stubs (§6.3), even when no term of the
/// operator reads them: the document reads them, as the initial state does.
pub fn initial_document(info: &ModelInfo, rhs: &Value) -> Result<Value> {
    let mut doc = rhs.clone();
    let fed: BTreeSet<String> = crate::model::ic_reads(&info.flat)
        .into_iter()
        .filter(|p| info.data_fed.contains_key(p))
        .collect();
    if let Some(Value::Object(models)) = doc.get_mut("models") {
        for m in models.values_mut() {
            initial_model(info, m)?;
        }
        for p in &fed {
            let d = &info.data_fed[p];
            let parts: Vec<&str> = p.split('.').collect();
            let decl = declaration_mut(models, &parts).ok_or_else(|| {
                PlanError::Internal(format!(
                    "the initial-condition document: no declaration of {p}, which an ic equation reads"
                ))
            })?;
            decl["update"] = json!({
                "kind": "data",
                "source": d.source,
                "from": {"file_variable": d.file_variable},
            });
        }
    }
    if let Some(Value::Object(stubs)) = data_sources_stub(info, &fed) {
        let out = doc
            .as_object_mut()
            .ok_or_else(|| {
                PlanError::Internal("the initial-condition document is not an object".into())
            })?
            .entry("data_sources")
            .or_insert_with(|| json!({}));
        if let Value::Object(out) = out {
            for (k, v) in stubs {
                out.entry(k).or_insert(v);
            }
        }
    }
    Ok(doc)
}

fn initial_model(info: &ModelInfo, model: &mut Value) -> Result<()> {
    let is = |e: &Value, op: &str| e["lhs"]["op"] == op;
    if let Some(Value::Array(eqs)) = model.get_mut("equations") {
        let mut ics = BTreeMap::new();
        for e in eqs.iter().filter(|e| is(e, "ic")) {
            let x = e["lhs"]["args"][0].as_str().ok_or_else(|| {
                PlanError::Internal(format!(
                    "the initial-condition document: an ic equation of an element ({})",
                    e["lhs"]
                ))
            })?;
            ics.insert(x.to_string(), e["rhs"].clone());
        }
        eqs.retain(|e| !is(e, "ic"));
        for e in eqs.iter_mut().filter(|e| is(e, "D")) {
            let x = e["lhs"]["args"][0].as_str().unwrap_or_default().to_string();
            e["rhs"] = ics.get(&x).cloned().unwrap_or_else(|| zero(info, &x));
        }
    }
    if let Some(Value::Object(subs)) = model.get_mut("subsystems") {
        for s in subs.values_mut() {
            initial_model(info, s)?;
        }
    }
    Ok(())
}

/// A state equation's left-hand side, `D(x)` on the whole state.
fn d_of(x: &str) -> Value {
    json!({"op": "D", "args": [x], "wrt": "t"})
}

/// The right-hand side of state `x`'s equation `i` holding `terms` (§6.1.2).
fn state_rhs(info: &ModelInfo, i: usize, x: &str, terms: &[&Term]) -> Value {
    state_rhs_of(info, i, x, terms.iter().map(|t| &t.expr))
}

/// [`state_rhs`] of the terms' expressions `exprs`.
fn state_rhs_of<'a>(
    info: &ModelInfo,
    i: usize,
    x: &str,
    exprs: impl IntoIterator<Item = &'a Expr>,
) -> Value {
    let lifted = info.flat.equation_lifted.get(i).copied().unwrap_or(false);
    let Some(f) = fold(exprs) else {
        return zero(info, x);
    };
    if !lifted {
        return f;
    }
    let output_idx: Vec<String> = node(&info.flat.equations[i].rhs)
        .and_then(|n| n.output_idx.clone())
        .unwrap_or_default();
    json!({
        "op": "faq",
        "args": [],
        "output_idx": output_idx,
        "ranges": Value::Object(lifted_ranges(&output_idx, &info.shapes[x])),
        "expr": f,
    })
}

/// The observeds `names` reference, with every observed their definitions
/// reference, transitively: the live observeds (§6.1.1, §6.2 item 2).
pub fn live_observeds(info: &ModelInfo, names: &BTreeSet<String>) -> BTreeSet<String> {
    info.close_over_observeds(names)
        .into_iter()
        .filter(|n| info.is_observed(n) && !info.held.contains(n))
        .collect()
}

/// The right-hand-side document's component tree: every state and parameter, the live
/// observeds, the state equations (right-hand sides from `rhs`), the live
/// observeds' definitions and every `ic` equation (§6.1.1–§6.1.2).
fn tree(
    info: &ModelInfo,
    live: &BTreeSet<String>,
    forcing: &BTreeSet<String>,
    rhs: &dyn Fn(usize, &str) -> Value,
    zrhs: &BTreeMap<String, Value>,
) -> Tree {
    let flat = &info.flat;
    let mut tree = Tree::default();
    let mut held_done: BTreeSet<String> = BTreeSet::new();
    for s in &info.states {
        tree.declare(s, variable_json(&flat.state_variables[s], &info.shapes[s]));
    }
    for (p, v) in &flat.parameters {
        let shape = v.shape.clone().unwrap_or_default();
        // §6.3: an unused data-fed parameter is not declared; one this
        // document reads is declared with its `data` rule; any other is an
        // ordinary parameter.
        if let Some(d) = info.data_fed.get(p) {
            if !info.used.contains(p) && !forcing.contains(p) {
                continue;
            }
            if forcing.contains(p) {
                let mut var = variable_json(v, &shape);
                var["update"] = json!({
                    "kind": "data",
                    "source": d.source,
                    "from": {"file_variable": d.file_variable},
                });
                tree.declare(p, var);
                continue;
            }
        }
        tree.declare(p, variable_json(v, &shape));
    }
    for o in live {
        let v = &flat.observed_variables[o];
        tree.declare(o, variable_json(v, v.shape.as_deref().unwrap_or_default()));
    }
    for (i, eq) in flat.equations.iter().enumerate() {
        if let Some(x) = differentiated(&eq.lhs).filter(|x| info.is_state(x)) {
            tree.push(x, json!({"lhs": d_of(x), "rhs": rhs(i, x)}));
        } else if let Some(o) = defined_observed(&eq.lhs).filter(|o| live.contains(*o)) {
            tree.push(
                o,
                json!({"lhs": expr_json(&eq.lhs), "rhs": expr_json(&eq.rhs)}),
            );
        } else if let Some(o) = defined_observed(&eq.lhs).filter(|o| info.held.contains(*o)) {
            // §5.4.1 (D165): a held observed is a state with the zero
            // right-hand side, in place of its definition.
            if !held_done.contains(o) {
                held_done.insert(o.to_string());
                tree.declare(o, crate::algebraic::frozen_declaration(info, o));
                tree.push(
                    o,
                    json!({"lhs": d_of(o), "rhs": crate::algebraic::frozen_zero(info, o)}),
                );
            }
        }
    }
    // §6.1.2: each solved unknown's state equation, after the flattened
    // model's equations and before the `ic` equations, in code-point order:
    // its residual in its solving operator's residual document (§6.4), zero
    // elsewhere.
    for z in &info.solved {
        let r = zrhs.get(z).cloned().unwrap_or_else(|| zero(info, z));
        tree.push(z, json!({"lhs": d_of(z), "rhs": r}));
    }
    for (x, e) in &flat.field_ics {
        tree.push(x, ic_equation(x, e));
    }
    tree
}

/// The declaration of the variable `name` (its dot-separated parts: a
/// top-level component, the subsystems it is nested in, the variable) in
/// `components`, top-level component name → component as a document writes
/// it: a subsystem is found under its parent's `subsystems`, and the
/// variable among a model's `variables`, or a reaction system's `species` or
/// `parameters`. `None` when no such declaration exists.
pub fn declaration_mut<'a>(
    components: &'a mut Map<String, Value>,
    name: &[&str],
) -> Option<&'a mut Value> {
    let (var, path) = name.split_last()?;
    let (top, subs) = path.split_first()?;
    let mut node = components.get_mut(*top)?;
    for s in subs {
        node = node.get_mut("subsystems")?.get_mut(*s)?;
    }
    let block = ["variables", "species", "parameters"]
        .into_iter()
        .find(|b| node.get(*b).and_then(|m| m.get(*var)).is_some())?;
    node.get_mut(block)?.get_mut(*var)
}

/// The `ic` equation of state `x` whose initial value is `e` (§6.1.1).
fn ic_equation(x: &str, e: &Expr) -> Value {
    json!({"lhs": {"op": "ic", "args": [x]}, "rhs": expr_json(e)})
}

/// The URL template of a derived document's data source stub (§6.3).
pub const FORCING_STUB_URL: &str = "{esm_integrator_forcing}";

/// A derived document's `data_sources` (§6.3): one stub per source named by
/// a data-fed parameter of `forcing`; `None` when `forcing` is empty.
pub fn data_sources_stub(info: &ModelInfo, forcing: &BTreeSet<String>) -> Option<Value> {
    let stubs: BTreeMap<&str, Value> = forcing
        .iter()
        .filter_map(|p| info.data_fed.get(p))
        .map(|d| {
            (
                d.source.as_str(),
                json!({"kind": d.source_kind, "source": {"url_template": FORCING_STUB_URL}}),
            )
        })
        .collect();
    (!stubs.is_empty()).then(|| json!(stubs))
}

/// The data-fed parameters a document of terms with these `names` reads:
/// those among the names and, transitively, the names of the observeds'
/// definitions (§5.3).
pub fn forcing_of(info: &ModelInfo, names: &BTreeSet<String>) -> BTreeSet<String> {
    info.close_over_observeds(names)
        .into_iter()
        .filter(|n| info.data_fed.contains_key(n))
        .collect()
}

/// The top-level keys of a derived document (§6.1).
fn document(info: &ModelInfo, name: &str, models: Value, data_sources: Option<Value>) -> Value {
    let sets: Map<String, Value> = info
        .index_sets
        .iter()
        .map(|(k, n)| (k.clone(), json!({"kind": "interval", "size": n})))
        .collect();
    let mut out = Map::new();
    out.insert("esm".into(), json!(ESM_VERSION));
    out.insert("metadata".into(), json!({"name": name}));
    out.insert("index_sets".into(), Value::Object(sets));
    if let Some(d) = &info.domain {
        out.insert("domain".into(), d.clone());
    }
    out.insert("models".into(), models);
    if let Some(d) = data_sources {
        out.insert("data_sources".into(), d);
    }
    Value::Object(out)
}

/// A derived document's `domain` (§6.1), built as EarthSciASTDiff builds the
/// evaluation document's, so both documents carry the same one: `temporal`
/// holding the `start`, `end` and `reference_time` the source gives, then
/// `element_type` and `array_type` when given, each as EarthSciAST
/// serializes it. No `independent_variable`: the derived equations are
/// written with respect to `t`. `None` when nothing is left; an internal
/// error when EarthSciAST cannot serialize the domain.
pub fn domain_json(domain: &Domain) -> Result<Option<Value>> {
    let src = serde_json::to_value(domain)
        .map_err(|e| PlanError::Internal(format!("serializing the flattened domain: {e}")))?;
    let given = |m: &Map<String, Value>, k: &str| m.get(k).filter(|v| !v.is_null()).cloned();
    let mut out = Map::new();
    if let Some(Value::Object(tmp)) = src.get("temporal") {
        let t: Map<String, Value> = ["start", "end", "reference_time"]
            .iter()
            .filter_map(|k| given(tmp, k).map(|v| (k.to_string(), v)))
            .collect();
        if !t.is_empty() {
            out.insert("temporal".into(), Value::Object(t));
        }
    }
    if let Value::Object(src) = &src {
        for k in ["element_type", "array_type"] {
            if let Some(v) = given(src, k) {
                out.insert(k.into(), v);
            }
        }
    }
    Ok((!out.is_empty()).then_some(Value::Object(out)))
}

/// The right-hand-side document of an operator named `name` whose terms are
/// `terms` (§6.1). Also the document of a single term (§5.2.2).
pub fn rhs_document(info: &ModelInfo, name: &str, terms: &[&Term]) -> Value {
    term_document(info, name, terms, false, &BTreeSet::new(), false)
}

/// The component of the probe document's new states (§5.2.2): the name
/// §6.1.4 reserves for the Jacobian document, so no name of the model can
/// clash with them.
pub const PROBE_COMPONENT: &str = JACOBIAN_MODEL;

/// The model of the frozen documents' frozen states (spec/plan.md §6.5),
/// reserved as `JacobianEval` is (§6.1.4).
pub const FROZEN_COMPONENT: &str = "FrozenEval";

/// The probe document's new state for the term at position `k` (0-based)
/// of the slice passed to [`probe_document`]: `JacobianEval.term_<k+1>`.
pub fn probe_state(k: usize) -> String {
    format!("{PROBE_COMPONENT}.term_{}", k + 1)
}

/// §5.2.2's probe document: §6.1's document of `terms` in which every
/// state of the model has the zero right-hand side (§6.1.2), and the `k`-th
/// term is instead the whole right-hand side of a new state
/// [`probe_state`]`(k)`. That state is declared as its equation's state is
/// (the same index-set names and `default`), its equation is the one that
/// state would have holding the term alone (a lifted term inside the same
/// `faq`), and it has that state's `ic` equations, if any. Its
/// bands with row `probe_state(k)` are the `k`-th term's bands, row renamed.
/// The terms keep their operator references, and the definitions they reach
/// are carried as in every derived document (§6.1.5).
pub fn probe_document(info: &ModelInfo, terms: &[Term]) -> Value {
    let terms: Vec<&Term> = terms.iter().collect();
    term_document(info, "probe", &terms, true, &BTreeSet::new(), false)
}

/// §5.2.2's argument probe: the probe document of `terms`
/// ([`probe_document`]) in which every variable of `args` is instead a
/// state of its own shape with the zero right-hand side: its definition (an
/// observed's equation) and its data rule (a data-fed parameter's) are
/// dropped. Every other state but the probe states is a parameter there
/// (D236). Its bands with row `probe_state(k)` and column in `args` are
/// the `k`-th term's argument bands (D105).
pub fn argument_probe_document(
    info: &ModelInfo,
    terms: &[&Term],
    args: &BTreeSet<String>,
) -> Value {
    term_document(info, "probe", terms, true, args, true)
}

/// The argument probe with the model's states kept as differentiation targets.
pub(crate) fn argument_probe_document_with_states(
    info: &ModelInfo,
    terms: &[&Term],
    args: &BTreeSet<String>,
) -> Value {
    term_document(info, "probe", terms, true, args, false)
}

/// Every name in a binding of an operator reference that term `t`'s
/// expression holds, or that the definition of an observed `t` reads holds,
/// transitively, that is not a state (§5.2.2, D105).
pub fn reference_arguments(info: &ModelInfo, t: &Term) -> BTreeSet<String> {
    fn walk(v: &Value, info: &ModelInfo, out: &mut BTreeSet<String>) {
        match v {
            Value::Object(o) => {
                if o.get("op").and_then(Value::as_str) == Some("apply_operator") {
                    if let Some(Value::Object(bs)) = o.get("bindings") {
                        for b in bs.values() {
                            crate::model::collect_strings(b, &mut |s| {
                                if !info.is_state(s) {
                                    out.insert(s.to_string());
                                }
                            });
                        }
                    }
                }
                for x in o.values() {
                    walk(x, info, out);
                }
            }
            Value::Array(a) => {
                for x in a {
                    walk(x, info, out);
                }
            }
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    walk(&expr_json(&t.expr), info, &mut out);
    for o in live_observeds(info, &t.names) {
        if let Some(d) = info.observed_defs.get(&o) {
            walk(&expr_json(d), info, &mut out);
        }
    }
    out
}

/// The variables term `t` reads as operator-reference arguments (§5.2.2,
/// D105): every name of [`reference_arguments`] that is an observed or a
/// data-fed parameter (D253) with a declared shape that has a dimension on
/// a horizontal axis, the vertical axis, or a declared face set. (A dimension
/// on any other index set reaches nothing, §5.2.3, so an array with only such
/// dimensions is never differentiated.)
pub fn argument_variables(
    info: &ModelInfo,
    axes: &crate::axes::Axes,
    t: &Term,
) -> BTreeSet<String> {
    reference_arguments(info, t)
        .into_iter()
        .filter(|s| {
            (info.is_observed(s) || info.is_data_fed_parameter(s))
                && !info.held.contains(s)
                && info.array_shapes.get(s).is_some_and(|sh| {
                    sh.iter()
                        .any(|x| axes.role(axes.cell_axis(x)) != crate::axes::Role::Other)
                })
        })
        .collect()
}

/// The parameters behind term `t`'s observed argument variables (§5.2.2,
/// D227): every data-fed parameter (D253) with a declared shape that has a
/// dimension on a horizontal axis, the vertical axis, or a declared face
/// set, that the definition of an observed of `args` (the term's
/// [`argument_variables`]) reads, directly or through other observeds'
/// definitions (a held observed's is not followed). The argument probe
/// makes an observed argument a state and drops its definition, so what
/// that definition reads at other cells (a layer thickness formed from the
/// faces around a level) would go unseen; the behind probe keeps the
/// definitions and makes these parameters states instead.
pub fn behind_variables(
    info: &ModelInfo,
    axes: &crate::axes::Axes,
    args: &BTreeSet<String>,
) -> BTreeSet<String> {
    let observed: BTreeSet<String> = args
        .iter()
        .filter(|v| info.is_observed(v))
        .cloned()
        .collect();
    let mut out = BTreeSet::new();
    for o in live_observeds(info, &observed) {
        let Some(def) = info.observed_defs.get(&o) else {
            continue;
        };
        for n in info.names_in(def) {
            if info.is_data_fed_parameter(&n)
                && !info.held.contains(&n)
                && info.array_shapes.get(&n).is_some_and(|sh| {
                    sh.iter()
                        .any(|x| axes.role(axes.cell_axis(x)) != crate::axes::Role::Other)
                })
            {
                out.insert(n);
            }
        }
    }
    out
}

/// The plan report's `unshaped_argument` warnings (§5.2.2): one per
/// observed, in code-point order, that some term passes to an operator
/// reference ([`reference_arguments`]) and that is declared with no `shape`
/// key. Such an observed may be an array by esm-spec §4.3.4's inference,
/// which neither EarthSciAST binding performs when it flattens, so it is
/// never an argument variable and its term's argument bands miss it. The
/// same list as Julia's.
pub fn unshaped_argument_warnings(info: &ModelInfo, terms: &[Term]) -> Vec<Value> {
    let mut names = BTreeSet::new();
    for t in terms {
        for v in reference_arguments(info, t) {
            if info
                .flat
                .observed_variables
                .get(&v)
                .is_some_and(|o| o.shape.is_none())
            {
                names.insert(v);
            }
        }
    }
    names
        .into_iter()
        .map(|v| {
            json!({
                "code": "unshaped_argument",
                "variable": v,
                "message": format!(
                    "observed {v} is passed to an operator reference but declares no shape: if it is an array, declare its shape, or its term's locality does not count what the reference reads in it; declare \"shape\": [] if it is a scalar"
                ),
            })
        })
        .collect()
}

/// Whether the serialized left-hand side `lhs` defines `v` (`v`,
/// `index(v, …)`, or either inside a `faq`).
fn wire_defines(lhs: &Value, v: &str) -> bool {
    let lhs = match lhs {
        Value::Object(o) if o.get("op").and_then(Value::as_str) == Some("faq") => {
            o.get("expr").unwrap_or(lhs)
        }
        _ => lhs,
    };
    match lhs {
        Value::String(s) => s == v,
        Value::Object(o) => {
            o.get("op").and_then(Value::as_str) == Some("index")
                && o.get("args")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(Value::as_str)
                    == Some(v)
        }
        _ => false,
    }
}

/// An argument probe's other states as parameters (§5.2.2): every state
/// of the model, solved unknown and held observed that `tree` declares as a
/// state, other than the variables of `args`, is declared a parameter of
/// its shape and `default` instead, and its state and `ic` equations are
/// dropped. The probe states keep theirs. Only bands with a column in
/// `args` are read from an argument probe, and whether a variable that is
/// not a column is a state or a parameter changes none of them; as
/// parameters these are not EarthSciASTDiff's targets, so it inlines and
/// differentiates only what moves with the variables of `args`, not again
/// everything that moves with the model's states, which the term bands
/// already did.
fn demote_other_states(info: &ModelInfo, tree: &mut Tree, args: &BTreeSet<String>) {
    let others = info
        .states
        .iter()
        .chain(&info.solved)
        .chain(&info.held)
        .filter(|s| !args.contains(*s));
    for s in others {
        let local = s.rsplit_once('.').map_or(s.as_str(), |(_, v)| v);
        let c = tree.at(component_of(s));
        let Some(var) = c.variables.get_mut(local) else {
            continue;
        };
        if var["type"] != "unknown" {
            continue;
        }
        var["type"] = json!("parameter");
        let (d, ic) = (d_of(s), json!({"op": "ic", "args": [s]}));
        c.equations.retain(|eq| eq["lhs"] != d && eq["lhs"] != ic);
    }
}

/// [`rhs_document`] (`probe` false) or [`probe_document`] (`probe` true) of
/// `terms`, so the two documents are built by the same code; with `args`,
/// the argument probe ([`argument_probe_document`]).
fn term_document(
    info: &ModelInfo,
    name: &str,
    terms: &[&Term],
    probe: bool,
    args: &BTreeSet<String>,
    demote_states: bool,
) -> Value {
    let mut by_eq: BTreeMap<usize, Vec<&Term>> = BTreeMap::new();
    let mut names = BTreeSet::new();
    for t in terms {
        by_eq.entry(t.equation).or_default().push(t);
        names.extend(t.names.iter().cloned());
    }
    // §6.1.1: the observeds the terms reference and those every `ic`
    // equation (all are written) references, with their definitions'.
    let mut live_roots = names.clone();
    for (_, e) in &info.flat.field_ics {
        live_roots.extend(info.names_in(e));
    }
    let live = live_observeds(info, &live_roots);
    let forcing = forcing_of(info, &names);
    let rhs = |i: usize, x: &str| {
        let ts = match by_eq.get(&i) {
            Some(ts) if !probe => ts.as_slice(),
            _ => &[],
        };
        state_rhs(info, i, x, ts)
    };
    let mut tree = tree(info, &live, &forcing, &rhs, &BTreeMap::new());
    if probe {
        for (k, t) in terms.iter().enumerate() {
            let x = probe_state(k);
            let v = &info.flat.state_variables[&t.variable];
            tree.declare(&x, variable_json(v, &info.shapes[&t.variable]));
            let rhs = state_rhs_of(info, t.equation, &t.variable, [&t.expr]);
            tree.push(&x, json!({"lhs": d_of(&x), "rhs": rhs}));
            for (_, e) in info.flat.field_ics.iter().filter(|(s, _)| *s == t.variable) {
                tree.push(&x, ic_equation(&x, e));
            }
        }
        for v in args {
            let shape = &info.array_shapes[v];
            tree.declare(v, json!({"type": "unknown", "shape": shape}));
            let c = tree.at(component_of(v));
            c.equations.retain(|eq| !wire_defines(&eq["lhs"], v));
            let region: Vec<Value> = shape
                .iter()
                .map(|s| json!([1, info.index_sets[s]]))
                .collect();
            let rhs = json!({"op": "makearray", "args": [], "regions": [region], "values": [0.0]});
            c.equations.push(json!({"lhs": d_of(v), "rhs": rhs}));
        }
        if demote_states && !args.is_empty() {
            demote_other_states(info, &mut tree, args);
        }
    }
    let mut models = tree.to_json();
    // §6.1.5: the operator definitions the references reach (every one
    // resolves: checked when the model is read).
    info.operators
        .attach_operators(&mut models)
        .expect("every reference resolves against the merged registry");
    document(info, name, models, data_sources_stub(info, &forcing))
}

/// The Jacobian document of an operator (§6.2): EarthSciASTDiff's
/// evaluation document (`evaluation_document`, called with `cse` on and
/// `cse_min_nodes` 12 as in D90, which since EarthSciASTDiff#77 share no
/// subtrees: references are kept and nothing is hoisted) of `sv`, the view of the operator's
/// right-hand-side document flattened, for its band list `entries` (pass
/// 4's, used as given), without its `ic` equations, with a `default` of
/// `1.0` on every state that has none (§6.2 item 4). Band `k`
/// (1-based) is the field `JacobianEval.J_k`; the document's `esm` version
/// and `metadata.name` are EarthSciASTDiff's.
pub fn jacobian_document(sv: &SysView, entries: &[JacEntry]) -> Result<Value> {
    let (mut doc, fields) = earthsci_astdiff::evaluation_document(sv, entries, true, 12)
        .map_err(|e| PlanError::Internal(format!("evaluation_document: {}", e.0)))?;
    // Band `k` is the field `J_k` (§6.2).
    let want: Vec<String> = (1..=entries.len()).map(|k| format!("J_{k}")).collect();
    if fields != want {
        return Err(PlanError::Internal(format!(
            "evaluation_document wrote the band fields {fields:?} for {} bands",
            entries.len()
        )));
    }
    let Some(Value::Object(models)) = doc.get_mut("models") else {
        return Err(PlanError::Internal(
            "evaluation_document wrote no models".into(),
        ));
    };
    // EarthSciASTDiff names the model; §6.1.4 reserves the name it uses.
    if !models.contains_key(JACOBIAN_MODEL) {
        return Err(PlanError::Internal(format!(
            "evaluation_document wrote no model {JACOBIAN_MODEL}: its models are {:?}",
            models.keys().collect::<Vec<_>>()
        )));
    }
    models.values_mut().for_each(drop_ic);
    default_states(models)?;
    Ok(doc)
}

/// §6.6: EarthSciASTDiff's `vjp` product on the parameters axis of the view
/// `sv` (a residual or frozen residual document), written as §6.2 writes
/// the Jacobian document (no `ic` equations, every state a `default`), and
/// its inputs and outputs for the plan entry (`lam`, `vjp`). Built from the
/// view (`vjp_document_view`), as Julia's `vjp_document(flat; wrt =
/// :parameters, parameters)` builds it, so that both planners write the
/// same document: the reverse sweep through the observed graph, with use
/// nodes for operator references.
pub fn parameter_product(sv: &SysView) -> Result<(Value, Value)> {
    product(sv, earthsci_astdiff::Wrt::Parameters, None)
}

/// §6.6: EarthSciASTDiff's `vjp` product on the states axis of the view `sv`
/// of a right-hand-side document (`J(u)ᵀ w`), written as
/// [`parameter_product`] writes its document.
pub fn state_product(sv: &SysView) -> Result<(Value, Value)> {
    product(sv, earthsci_astdiff::Wrt::States, None)
}

/// §6.6 (D286): EarthSciASTDiff's `vjp` product on the forcing axis of the
/// view `sv` of a right-hand-side document, the axis the data-fed
/// parameters `forcing` (code-point order), written as
/// [`parameter_product`] writes its document.
pub fn forcing_product(sv: &SysView, forcing: &[String]) -> Result<(Value, Value)> {
    product(sv, earthsci_astdiff::Wrt::Forcing, Some(forcing))
}

fn product(
    sv: &SysView,
    wrt: earthsci_astdiff::Wrt,
    forcing: Option<&[String]>,
) -> Result<(Value, Value)> {
    let msg =
        |e: earthsci_astdiff::BandError| PlanError::Internal(format!("vjp_document: {}", e.0));
    let opts = earthsci_astdiff::ProductOptions {
        forcing,
        ..Default::default()
    };
    let (mut doc, io) = earthsci_astdiff::vjp_document_view(sv, wrt, &opts).map_err(msg)?;
    let Some(Value::Object(models)) = doc.get_mut("models") else {
        return Err(PlanError::Internal("vjp_document wrote no models".into()));
    };
    models.values_mut().for_each(drop_ic);
    default_states(models)?;
    let map = |m: &earthsci_astdiff::IoMap| -> Value {
        Value::Object(m.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
    };
    let mut entry = json!({"lam": map(&io.lam), "vjp": map(&io.vjp)});
    if forcing.is_some() {
        // §6.6 (D286): each forcing output over its box.
        let outs: Vec<(String, String)> =
            io.vjp.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        entry["boxes"] = crate::forcing_box::box_outputs(&mut doc, &outs)?;
    }
    Ok((doc, entry))
}

/// §6.6 (M4): EarthSciASTDiff's second-order product document (`hvp`,
/// esm-jacobian-spec §9.4) of the right-hand-side document `doc` for the
/// axis pair `wrt` with `stages` stage pairs, written as the Jacobian
/// document is (no `ic` equations, every state a `default`), and its inputs
/// and outputs for the plan entry (`mu`, `w`, `hvp`).
pub fn hvp_product(
    doc: &Value,
    wrt: (earthsci_astdiff::Wrt, earthsci_astdiff::Wrt),
    stages: usize,
    parameters: Option<&[String]>,
    forcing: Option<&[String]>,
) -> std::result::Result<(Value, Value), String> {
    let view = crate::astdiff::FlatView::of_document(doc.clone())?;
    let sv = view.sysview().map_err(|e| e.0)?;
    // The parameters axis is restricted to the parameters adjoint.wrt
    // names, as Julia's `hvp_document(flat; parameters)` restricts it.
    let sv = match parameters {
        Some(ps) if wrt.1 == earthsci_astdiff::Wrt::Parameters => sv.with_parameters(Some(ps)),
        _ => sv,
    };
    // Built from the view, as Julia's `hvp_document(flat; parameters)`
    // builds it: the reverse contraction needs no second-order bands, and
    // EarthSciASTDiff composes them itself only through an active
    // recurrence.
    let (mut out, io) = earthsci_astdiff::hvp_document_view(
        &sv,
        wrt,
        stages,
        earthsci_astdiff::HvpForm::Contract,
        &earthsci_astdiff::ProductOptions {
            forcing,
            ..Default::default()
        },
    )
    .map_err(|e| e.0)?;
    let Some(Value::Object(models)) = out.get_mut("models") else {
        return Err("hvp_document wrote no models".into());
    };
    models.values_mut().for_each(drop_ic);
    default_states(models).map_err(|e| e.to_string())?;
    let map = |m: &earthsci_astdiff::IoMap| -> Value {
        Value::Object(m.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
    };
    let mut entry = json!({
        "mu": io.mu.iter().map(map).collect::<Vec<_>>(),
        "w": io.w.iter().map(map).collect::<Vec<_>>(),
        "hvp": map(&io.hvp),
    });
    if wrt.1 == earthsci_astdiff::Wrt::Forcing {
        // §6.6 (D286): each forcing output over its box.
        let outs: Vec<(String, String)> =
            io.hvp.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        entry["boxes"] =
            crate::forcing_box::box_outputs(&mut out, &outs).map_err(|e| e.to_string())?;
    }
    Ok((out, entry))
}

/// Gives every state of `models` without a `default` the `default` `1.0`
/// (§6.2 item 4). With its `ic` equations dropped, such a state (one only
/// an `ic` equation or `field_ics` entry starts) has no starting value,
/// which EarthSciAST refuses when it builds the document
/// (`E_TREEWALK_MISSING_INITIAL_VALUE`). A `"default": null` in the built
/// document counts as no `default` and is replaced (a model's own
/// `default` is never null: the schema refuses it at load). A state with a `default` keeps
/// it, `0.0` included. One, not zero, so that no coefficient divides by a
/// placeholder zero the planner wrote (D89). A state is a variable a `D`
/// equation defines: by its fully scoped name (§6.2 item 2), or by its name
/// in the equation's own model or subsystem.
fn default_states(models: &mut Map<String, Value>) -> Result<()> {
    fn states(node: &Value, path: &[String], out: &mut Vec<Vec<String>>) {
        for eq in node["equations"].as_array().into_iter().flatten() {
            if eq["lhs"]["op"] == "D" {
                if let Some(x) = eq["lhs"]["args"][0].as_str() {
                    let mut local = path.to_vec();
                    local.push(x.to_string());
                    out.push(local);
                }
            }
        }
        for (k, sub) in node["subsystems"].as_object().into_iter().flatten() {
            let mut p = path.to_vec();
            p.push(k.clone());
            states(sub, &p, out);
        }
    }
    let mut found = Vec::new();
    for (k, m) in models.iter() {
        states(m, std::slice::from_ref(k), &mut found);
    }
    for local in found {
        let x = local.last().expect("pushed above").clone();
        let scoped: Vec<&str> = x.split('.').collect();
        let local: Vec<&str> = local[..local.len() - 1]
            .iter()
            .map(String::as_str)
            .chain(std::iter::once(x.as_str()))
            .collect();
        let decl = if declaration_mut(models, &scoped).is_some() {
            declaration_mut(models, &scoped)
        } else {
            declaration_mut(models, &local)
        };
        let Some(Value::Object(decl)) = decl else {
            return Err(PlanError::Internal(format!(
                "the Jacobian document declares no state {x}"
            )));
        };
        if decl.get("default").is_none_or(Value::is_null) {
            decl.insert("default".to_string(), json!(1.0));
        }
    }
    Ok(())
}

/// Removes the `ic` equations of a model and of its subsystems.
fn drop_ic(model: &mut Value) {
    if let Some(Value::Array(eqs)) = model.get_mut("equations") {
        eqs.retain(|eq| eq["lhs"]["op"] != "ic");
    }
    if let Some(Value::Object(subs)) = model.get_mut("subsystems") {
        subs.values_mut().for_each(drop_ic);
    }
}

/// The document of no terms whose solved unknowns' equations are `zrhs`
/// (zero for the others), with the new `JacobianEval` states `extra`
/// (`(name, declaration, right-hand side)`), keeping the observeds that
/// `refs` reach: §6.4's residual document, or §5.9.4's residual probe.
fn solved_document(
    info: &ModelInfo,
    name: &str,
    zrhs: &BTreeMap<String, Value>,
    extra: &[(String, Value, Value)],
    refs: &BTreeSet<String>,
) -> Value {
    // §6.1.1: the observeds `refs` reach and those every `ic` equation (all
    // are written, a solved unknown's guess among them, D167) references.
    let mut live_roots = refs.clone();
    for (_, e) in &info.flat.field_ics {
        live_roots.extend(info.names_in(e));
    }
    let live = live_observeds(info, &live_roots);
    let forcing = forcing_of(info, refs);
    let rhs = |i: usize, x: &str| state_rhs(info, i, x, &[]);
    let mut tree = tree(info, &live, &forcing, &rhs, zrhs);
    for (x, decl, r) in extra {
        tree.declare(x, decl.clone());
        tree.push(x, json!({"lhs": d_of(x), "rhs": r}));
    }
    let mut models = tree.to_json();
    info.operators
        .attach_operators(&mut models)
        .expect("every reference resolves against the merged registry");
    document(info, name, models, data_sources_stub(info, &forcing))
}

/// §6.4: the residual document of algebraic operator `op`.
pub fn residual_document(
    info: &ModelInfo,
    name: &str,
    op: &crate::operators::Operator,
    at: &str,
) -> Result<Value> {
    let mut zrhs = BTreeMap::new();
    let mut refs = BTreeSet::new();
    for (r, z) in op.residuals.iter().zip(&op.pairing) {
        zrhs.insert(
            z.clone(),
            crate::algebraic::residual_rhs(info, r, &info.shapes[z], at)?,
        );
        refs.extend(r.refs.iter().cloned());
    }
    Ok(solved_document(info, name, &zrhs, &[], &refs))
}

/// §6.5 (D245): the frozen residual document of algebraic operator `op`
/// that a `relax` node solves: §6.4's residual document's state equations
/// of the unknowns, with the frozen states `extra`, keeping the observeds
/// the residuals and `refs` reach.
pub fn frozen_residual_with_residual(
    info: &ModelInfo,
    name: &str,
    op: &crate::operators::Operator,
    at: &str,
    extra: &[(String, Value, Value)],
    refs: &BTreeSet<String>,
) -> Result<Value> {
    let mut zrhs = BTreeMap::new();
    let mut all = refs.clone();
    for (r, z) in op.residuals.iter().zip(&op.pairing) {
        zrhs.insert(
            z.clone(),
            crate::algebraic::residual_rhs(info, r, &info.shapes[z], at)?,
        );
        all.extend(r.refs.iter().cloned());
    }
    Ok(solved_document(info, name, &zrhs, extra, &all))
}

/// §6.5: the frozen residual document of operator `name`, with the frozen
/// states `extra`, keeping the observeds `refs` reach.
pub fn frozen_residual_document(
    info: &ModelInfo,
    name: &str,
    extra: &[(String, Value, Value)],
    refs: &BTreeSet<String>,
) -> Value {
    solved_document(info, name, &BTreeMap::new(), extra, refs)
}

/// §5.9.4: the residual probe with the states `extra`.
pub fn residual_probe_document(
    info: &ModelInfo,
    extra: &[(String, Value, Value)],
    refs: &BTreeSet<String>,
) -> Value {
    solved_document(info, "probe", &BTreeMap::new(), extra, refs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astdiff::FlatView;

    fn domain(v: Value) -> Domain {
        serde_json::from_value(v).unwrap()
    }

    /// A dotted name resolves to its declaration in a model, a nested
    /// subsystem and a reaction system (its `species` and `parameters`, its
    /// subsystems).
    #[test]
    fn dotted_names_resolve_to_declarations() {
        let mut components = json!({
            "M": {"variables": {"x": {"type": "unknown"}},
                  "subsystems": {"S": {"variables": {"o": {"type": "unknown", "shape": ["cell"]}},
                                       "subsystems": {"T": {"variables": {"y": {"type": "parameter"}}}}}}},
            "RS": {"species": {"NO": {"default": 1.0}},
                   "parameters": {"k": {"shape": ["cell"]}},
                   "subsystems": {"Inner": {"species": {}, "parameters": {"j": {}}}}},
        });
        let c = components.as_object_mut().unwrap();
        let mut decl = |n: &str| declaration_mut(c, &n.split('.').collect::<Vec<_>>()).cloned();
        assert_eq!(decl("M.x"), Some(json!({"type": "unknown"})));
        assert_eq!(
            decl("M.S.o"),
            Some(json!({"type": "unknown", "shape": ["cell"]}))
        );
        assert_eq!(decl("M.S.T.y"), Some(json!({"type": "parameter"})));
        assert_eq!(decl("RS.NO"), Some(json!({"default": 1.0})));
        assert_eq!(decl("RS.k"), Some(json!({"shape": ["cell"]})));
        assert_eq!(decl("RS.Inner.j"), Some(json!({})));
        assert_eq!(decl("M.S.missing"), None);
        assert_eq!(decl("M.Nope.x"), None);
        assert_eq!(decl("x"), None);
    }

    /// §6.1.1, §10 item 24: the right-hand-side document declares each
    /// observed with its declared shape, which from EarthSciAST#672 on is
    /// the one `flatten` keeps. An observed declared without a shape whose
    /// definition is an elementwise `ifelse` over an array is declared
    /// without one, in a model, an inline subsystem and a subsystem
    /// included by `ref`; one declared with a shape keeps it.
    #[test]
    fn observeds_take_their_declared_shape() {
        let dir = std::env::temp_dir().join(format!("esi-observed-shapes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sets = json!({"cell": {"kind": "interval", "size": 2}});
        let wet = |w: &str| json!({"op": "ifelse", "args": [{"op": ">", "args": [w, 1]}, 1, 0]});
        let leaf = json!({
            "variables": {"o": {"type": "unknown"}, "v": {"type": "parameter", "shape": ["cell"], "default": [0.5, 1.5]}},
            "equations": [{"lhs": "o", "rhs": wet("v")}],
        });
        let sub = json!({"esm": "1.3.0", "metadata": {"name": "sub"}, "index_sets": sets, "models": {"Sub": leaf}});
        std::fs::write(dir.join("sub.esm"), sub.to_string()).unwrap();
        // Every observed is read by the state's equation, so each is live
        // and declared in the right-hand-side document (§6.1.1).
        let reads = ["wet", "s", "In.o", "Ref.o"]
            .map(|o| json!({"op": "*", "args": ["x", format!("M.{o}")]}));
        let main = json!({"esm": "1.3.0", "metadata": {"name": "main"}, "index_sets": sets, "models": {"M": {
            "variables": {
                "x": {"type": "unknown", "shape": ["cell"], "default": 1.0},
                "w": {"type": "parameter", "shape": ["cell"], "default": [0.5, 1.5]},
                "wet": {"type": "unknown"},
                "s": {"type": "unknown", "shape": ["cell"]},
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": {"op": "-", "args": [{"op": "+", "args": reads}]}},
                {"lhs": "wet", "rhs": wet("w")},
                {"lhs": "s", "rhs": wet("w")},
            ],
            "subsystems": {"In": leaf, "Ref": {"ref": "sub.esm"}},
        }}});
        std::fs::write(dir.join("main.esm"), main.to_string()).unwrap();
        let run = json!({"esm_integrator": crate::runconfig::SPEC_VERSION, "model": "main.esm", "time": {"start": 0, "duration": 1}, "schedule": "auto"});
        std::fs::write(dir.join("run.json"), run.to_string()).unwrap();
        let rc = crate::runconfig::read(&dir.join("run.json")).unwrap();
        let info = crate::model::read(&rc).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let ts = crate::terms::terms(&info).unwrap();
        let doc = rhs_document(&info, "op", &ts.iter().collect::<Vec<_>>());
        let m = &doc["models"]["M"];
        for (o, decl) in [
            ("M.wet", &m["variables"]["wet"]),
            ("M.In.o", &m["subsystems"]["In"]["variables"]["o"]),
            ("M.Ref.o", &m["subsystems"]["Ref"]["variables"]["o"]),
        ] {
            assert_eq!(decl, &json!({"type": "unknown"}), "{o}");
        }
        assert_eq!(
            m["variables"]["s"],
            json!({"type": "unknown", "shape": ["cell"]})
        );
    }

    /// §5.2.2: an observed declared with no `shape` key that a term passes
    /// to an operator reference, directly or through an observed's
    /// definition, is no argument variable and gets one `unshaped_argument`
    /// warning; one declared with `"shape": []`, a parameter, a shaped
    /// observed and an unshaped observed read but not passed get none. The
    /// shaped observed is an argument variable. Julia's test checks the same
    /// model.
    #[test]
    fn unshaped_arguments_warn() {
        let dir = std::env::temp_dir().join(format!("esi-unshaped-args-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let i = |v: &str| json!({"op": "index", "args": [v, "i"]});
        let pick = |f: &str, a: Value| {
            json!({"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, 3]},
                   "expr": {"op": "apply_operator", "args": [], "name": "pick", "bindings": {"F": f, "a": a}}})
        };
        let main = json!({"esm": "2.4.0", "metadata": {"name": "main"},
        "index_sets": {"cell": {"kind": "interval", "size": 3}},
        "models": {"M": {
            "operators": {"pick": {"params": ["F", "a"], "body": {"op": "*", "args": ["a", i("F")]}}},
            "variables": {
                "x": {"type": "unknown", "shape": ["cell"], "default": 1.0},
                "w": {"type": "parameter", "shape": ["cell"], "default": [0.5, 1.5, 2.5]},
                "q": {"type": "parameter", "default": 2.0},
                "g": {"type": "unknown"},
                "g2": {"type": "unknown"},
                "k": {"type": "unknown"},
                "h": {"type": "unknown", "shape": []},
                "s": {"type": "unknown", "shape": ["cell"]},
                "r": {"type": "unknown", "shape": ["cell"]},
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": {"op": "+", "args": [
                    pick("g", json!("h")),
                    pick("s", json!("q")),
                    {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, 3]},
                     "expr": {"op": "*", "args": [-1, "k", i("r"), i("x")]}},
                ]}},
                {"lhs": "g", "rhs": {"op": "*", "args": [2, "w"]}},
                {"lhs": "g2", "rhs": {"op": "*", "args": [3, "w"]}},
                {"lhs": "k", "rhs": {"op": "*", "args": [4, "q"]}},
                {"lhs": "h", "rhs": {"op": "*", "args": [2, "q"]}},
                {"lhs": "s", "rhs": {"op": "*", "args": [2, "w"]}},
                {"lhs": "r", "rhs": pick("g2", json!(1))},
            ],
        }}});
        std::fs::write(dir.join("main.esm"), main.to_string()).unwrap();
        let run = json!({"esm_integrator": crate::runconfig::SPEC_VERSION, "model": "main.esm", "time": {"start": 0, "duration": 1}, "schedule": "auto"});
        std::fs::write(dir.join("run.json"), run.to_string()).unwrap();
        let rc = crate::runconfig::read(&dir.join("run.json")).unwrap();
        let info = crate::model::read(&rc).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let axes = crate::axes::resolve(&rc, &info).unwrap();
        let ts = crate::terms::terms(&info).unwrap();
        assert_eq!(ts.len(), 3);
        let args: Vec<BTreeSet<String>> = ts
            .iter()
            .map(|t| argument_variables(&info, &axes, t))
            .collect();
        assert_eq!(
            args,
            [
                BTreeSet::new(),
                BTreeSet::from(["M.s".to_string()]),
                BTreeSet::new()
            ]
        );
        let w = unshaped_argument_warnings(&info, &ts);
        let names: Vec<&str> = w.iter().map(|x| x["variable"].as_str().unwrap()).collect();
        assert_eq!(names, ["M.g", "M.g2"]);
        assert_eq!(w[0]["code"], "unshaped_argument");
        assert_eq!(
            w[0]["message"],
            "observed M.g is passed to an operator reference but declares no shape: if it is an array, declare its shape, or its term's locality does not count what the reference reads in it; declare \"shape\": [] if it is a scalar"
        );
    }

    #[test]
    fn domain_keeps_what_evaluation_reads() {
        let d = domain(json!({
            "independent_variable": "time",
            "temporal": {"start": "2020-01-01T00:00:00Z", "reference_time": "2019-12-31T00:00:00Z"},
            "element_type": "Float64",
            "array_type": "Array",
        }));
        assert_eq!(
            domain_json(&d).unwrap(),
            Some(json!({
                "temporal": {"start": "2020-01-01T00:00:00Z", "reference_time": "2019-12-31T00:00:00Z"},
                "element_type": "Float64",
                "array_type": "Array",
            }))
        );
        // Nothing left: no `domain`.
        assert_eq!(
            domain_json(&domain(json!({"independent_variable": "t"}))).unwrap(),
            None
        );
        assert_eq!(domain_json(&domain(json!({"temporal": {}}))).unwrap(), None);
    }

    /// The right-hand-side document's `domain` is the Jacobian document's,
    /// EarthSciASTDiff's evaluation document of the same source.
    #[test]
    fn domain_matches_evaluation_document() {
        let src = json!({
            "esm": "1.3.0",
            "metadata": {"name": "d"},
            "domain": {
                "independent_variable": "t",
                "temporal": {"start": "2020-01-01T00:00:00Z", "end": "2020-01-02T00:00:00Z"},
                "element_type": "Float64",
            },
            "models": {"M": {
                "variables": {"x": {"type": "unknown", "default": 1.0}, "k": {"type": "parameter", "default": 2.0}},
                "equations": [{"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                               "rhs": {"op": "*", "args": [{"op": "-", "args": ["k"]}, "x"]}}],
            }},
        });
        let view = FlatView::new(&src.to_string()).unwrap();
        let ours = domain_json(view.flat.domain.as_ref().unwrap()).unwrap();
        assert_eq!(
            ours,
            Some(json!({
                "temporal": {"start": "2020-01-01T00:00:00Z", "end": "2020-01-02T00:00:00Z"},
                "element_type": "Float64",
            }))
        );
        let sv = view.sysview().unwrap();
        let jac = jacobian_document(&sv, &crate::astdiff::bands(&sv).unwrap()).unwrap();
        assert_eq!(jac.get("domain").cloned(), ours);
    }

    /// §6.2 item 4: a state with no `default`, or with `"default": null`,
    /// gets `1.0`; a state's own `default`, `0.0` included, is kept; a
    /// variable no `D` equation defines is left alone. A model document
    /// with a null `default` fails EarthSciAST's schema at load, so the
    /// null case is checked here, on the documents' models directly.
    #[test]
    fn default_states_writes_one_where_a_state_has_none() {
        let equations: Vec<Value> = ["a", "b", "c"]
            .iter()
            .map(
                |x| json!({"lhs": {"op": "D", "args": [format!("M.{x}")], "wrt": "t"}, "rhs": 0.0}),
            )
            .collect();
        let mut models = json!({
            "M": {
                "variables": {
                    "a": {"type": "unknown"},
                    "b": {"type": "unknown", "default": null},
                    "c": {"type": "unknown", "default": 0.0},
                    "k": {"type": "parameter", "default": null},
                },
                "equations": equations,
            }
        });
        default_states(models.as_object_mut().unwrap()).unwrap();
        let v = &models["M"]["variables"];
        assert_eq!(v["a"]["default"], json!(1.0));
        assert_eq!(v["b"]["default"], json!(1.0));
        assert_eq!(v["c"]["default"], json!(0.0));
        assert_eq!(v["k"]["default"], Value::Null);
    }
}
