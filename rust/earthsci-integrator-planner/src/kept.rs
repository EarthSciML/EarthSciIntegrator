//! The kept observeds (spec/plan.md §6.12, D250): the observeds that depend
//! on parameters only are evaluated once, in one document, and every other
//! document reads their values instead of computing them again.
//!
//! The pass runs after validation, on the documents as written. It decides
//! from static information only: which parameters some node may change
//! (`bind_dt`, a map's parameter targets, `uses_increment`, `scale_param`),
//! which observeds read nothing else, and which of those each document
//! reads outside their own definitions. Template and operator references
//! stay references: a document's definitions are removed or kept whole, and
//! its `operators` blocks are written again from what it still references.

use crate::build_time::{Kind, Positions};
use crate::model::{defined_observed, differentiated, ModelInfo};
use crate::operator_refs::for_each_read_string;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The kept document's path in a plan directory (§6.12).
pub const KEPT_DOCUMENT: &str = "derived/kept.esm";

/// The kept document's kind in `derived` (§7.7).
pub const KEPT_KIND: &str = "kept";

/// The data source a document's kept observeds name (§6.12).
pub const KEPT_SOURCE: &str = "esm_integrator_kept";

/// The URL template of the kept data source's stub (§6.12), which, like
/// §6.3's, begins with `{` and so resolves to no path.
pub const KEPT_STUB_URL: &str = "{esm_integrator_kept}";

/// The run config's switch of the pass (spec/run-config.md §7.6).
pub const SWITCH: &str = "/passes/kept_observeds";

/// The kinds of documents whose kept observeds are read from the kept
/// document (§6.12, D267). A derivative document (Jacobian, split
/// Jacobian, time derivative) reads a kept observed's value only: the
/// observed reads no state and no `t`, so its derivative is identically
/// zero and no derivative document holds one ([`apply`] checks it).
/// Parameter products differentiate with respect to the parameters and are
/// not eligible (the pass does not run with `adjoint`); state documents
/// are evaluated once.
pub const ELIGIBLE: [&str; 19] = [
    "handed",
    "rhs",
    "residual",
    "frozen_residual",
    "map",
    "limit",
    "abstol",
    "held",
    "lagged",
    "averaged",
    "step_start",
    "held_once",
    "averaged_once",
    "step_start_once",
    "invariant",
    "jacobian",
    "split_jacobian",
    "time_derivative",
    "switching",
];

/// Whether the pass runs for this run config: the switch is not `false`,
/// and the run config has no `adjoint` (a kept observed would be a
/// constant of the parameter products and of forward sensitivities).
pub fn enabled(run_config: &Value) -> bool {
    run_config.pointer(SWITCH) != Some(&Value::Bool(false)) && run_config.get("adjoint").is_none()
}

/// The changeable parameters (§6.12): those a node may set
/// ([`set_parameters`]), and the lifted values that follow the state of a
/// lift's host (§7.8).
pub fn changeable_parameters(
    info: &ModelInfo,
    run_config: &Value,
    schedule: &Value,
    maps: &BTreeMap<String, Value>,
) -> BTreeSet<String> {
    let mut out = set_parameters(info, run_config, schedule, maps);
    out.extend(info.following.iter().cloned());
    out
}

/// The parameters some node may set to
/// a value other than the run's: every key of a `bind_dt` anywhere in the
/// run config or the resolved schedule, every parameter of a
/// `uses_increment` entry's `states`, every `scale_param` of a `recover`
/// action, and every parameter target of a map operator (D146).
pub fn set_parameters(
    info: &ModelInfo,
    run_config: &Value,
    schedule: &Value,
    maps: &BTreeMap<String, Value>,
) -> BTreeSet<String> {
    fn walk(v: &Value, out: &mut BTreeSet<String>) {
        match v {
            Value::Object(m) => {
                for (k, x) in m {
                    match (k.as_str(), x) {
                        ("bind_dt", Value::Object(b)) => out.extend(b.keys().cloned()),
                        ("uses_increment", Value::Array(a)) => {
                            for e in a {
                                if let Some(s) = e.get("states").and_then(Value::as_object) {
                                    out.extend(s.keys().cloned());
                                }
                            }
                        }
                        ("scale_param", Value::String(s)) => {
                            out.insert(s.clone());
                        }
                        _ => {}
                    }
                    walk(x, out);
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    walk(run_config, &mut out);
    walk(schedule, &mut out);
    for e in maps.values() {
        if let Some(m) = e.get("map").and_then(Value::as_object) {
            out.extend(m.keys().filter(|k| info.is_parameter(k)).cloned());
        }
    }
    out
}

pub(crate) fn read_strings(e: &earthsci_ast::Expr, out: &mut BTreeSet<String>) {
    let v = serde_json::to_value(e).unwrap_or(Value::Null);
    for_each_read_string(&v, &mut |s| {
        out.insert(s.to_string());
    });
}

/// Reads across all definitions, including indices on the left.
pub(crate) fn observed_reads(info: &ModelInfo) -> BTreeMap<String, BTreeSet<String>> {
    let mut reads: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for eq in &info.flat.equations {
        if differentiated(&eq.lhs).is_some() {
            continue;
        }
        let Some(o) = defined_observed(&eq.lhs).filter(|o| info.is_observed(o)) else {
            continue;
        };
        let r = reads.entry(o.to_string()).or_default();
        read_strings(&eq.lhs, r);
        read_strings(&eq.rhs, r);
        r.remove(o);
    }
    reads
}

/// The parameter observeds (§6.12): the observeds of the flattened model
/// whose definitions read, directly or through other observeds'
/// definitions, only parameters that are neither data-fed nor changeable
/// (no state, no `t`), and that no `ic` equation reads, directly or through
/// observeds' definitions. Every definition of an observed counts (an
/// elementwise one's left-hand side too), and so does every string it
/// reads that names a state, parameter or observed of the flattened model.
pub fn parameter_observeds(info: &ModelInfo, changeable: &BTreeSet<String>) -> BTreeSet<String> {
    let reads = observed_reads(info);
    let flat = &info.flat;
    let name = |s: &str| {
        flat.state_variables.contains_key(s)
            || flat.parameters.contains_key(s)
            || flat.observed_variables.contains_key(s)
    };
    let fixed = |s: &str| {
        flat.parameters.contains_key(s) && !changeable.contains(s) && !info.data_fed.contains_key(s)
    };
    // An observed is out when it reads `t`, a name that is neither a fixed
    // parameter nor an observed, an observed with no definition, or an
    // observed that is out.
    let mut out: BTreeSet<String> = reads
        .iter()
        .filter(|(_, r)| {
            r.iter().any(|s| {
                s == "t"
                    || (name(s) && !fixed(s) && !flat.observed_variables.contains_key(s))
                    || (flat.observed_variables.contains_key(s) && !reads.contains_key(s))
            })
        })
        .map(|(o, _)| o.clone())
        .collect();
    loop {
        let grew: Vec<String> = reads
            .iter()
            .filter(|(o, r)| !out.contains(*o) && r.iter().any(|s| out.contains(s)))
            .map(|(o, _)| o.clone())
            .collect();
        if grew.is_empty() {
            break;
        }
        out.extend(grew);
    }
    // The observeds the `ic` equations reach.
    let mut ic = BTreeSet::new();
    let mut todo = BTreeSet::new();
    for e in crate::model::start_expressions(flat) {
        read_strings(e, &mut todo);
    }
    let mut todo: Vec<String> = todo.into_iter().collect();
    while let Some(n) = todo.pop() {
        if ic.insert(n.clone()) {
            todo.extend(reads.get(&n).into_iter().flatten().cloned());
        }
    }
    reads
        .into_keys()
        .filter(|o| !out.contains(o) && !ic.contains(o))
        .collect()
}

/// The name a serialized left-hand side defines: `v`, `index(v, …)`, or
/// either inside a `faq`; `None` for `D(…)`, `ic(…)` and anything else.
pub(crate) fn wire_defined(lhs: &Value) -> Option<&str> {
    let lhs = match lhs {
        Value::Object(o) if o.get("op").and_then(Value::as_str) == Some("faq") => {
            o.get("expr").unwrap_or(lhs)
        }
        _ => lhs,
    };
    match lhs {
        Value::String(s) => Some(s),
        Value::Object(o) if o.get("op").and_then(Value::as_str) == Some("index") => {
            o.get("args")?.as_array()?.first()?.as_str()
        }
        _ => None,
    }
}

/// One equation of a document: its component's path of keys from the
/// document's `models`, its index there, the name it defines (an
/// observed's definition) and the strings it reads.
pub(crate) struct Equation {
    pub(crate) component: Vec<String>,
    pub(crate) index: usize,
    pub(crate) defines: Option<String>,
    pub(crate) is_ic: bool,
    pub(crate) reads: BTreeSet<String>,
}

/// Every equation of the component `c` at `path` and of its subsystems.
pub(crate) fn equations(c: &Value, path: &mut Vec<String>, out: &mut Vec<Equation>) {
    if let Some(eqs) = c.get("equations").and_then(Value::as_array) {
        for (i, eq) in eqs.iter().enumerate() {
            let lhs = &eq["lhs"];
            let mut reads = BTreeSet::new();
            let defines = wire_defined(lhs).map(str::to_string);
            for side in [lhs, &eq["rhs"]] {
                for_each_read_string(side, &mut |s| {
                    if defines.as_deref() != Some(s) {
                        reads.insert(s.to_string());
                    }
                });
            }
            out.push(Equation {
                component: path.clone(),
                index: i,
                defines,
                is_ic: lhs.get("op").and_then(Value::as_str) == Some("ic"),
                reads,
            });
        }
    }
    if let Some(subs) = c.get("subsystems").and_then(Value::as_object) {
        for (k, s) in subs {
            path.push(k.clone());
            equations(s, path, out);
            path.pop();
        }
    }
}

/// The component at `path` (keys from `models`: a model, then subsystems).
pub(crate) fn component_mut<'a>(models: &'a mut Value, path: &[String]) -> Option<&'a mut Value> {
    let mut c = models.get_mut(path.first()?)?;
    for k in &path[1..] {
        c = c.get_mut("subsystems")?.get_mut(k)?;
    }
    Some(c)
}

/// The declaration of the qualified name `name` in `models`: its last
/// segment in the component its other segments name.
pub(crate) fn declaration_mut<'a>(models: &'a mut Value, name: &str) -> Option<&'a mut Value> {
    let (path, local) = name.rsplit_once('.')?;
    let path: Vec<String> = path.split('.').map(str::to_string).collect();
    component_mut(models, &path)?
        .get_mut("variables")?
        .get_mut(local)
}

/// Every equation of `doc` as JSON, in the order [`equations`] lists them.
pub(crate) fn equation_values(doc: &Value) -> Vec<&Value> {
    fn walk<'a>(c: &'a Value, out: &mut Vec<&'a Value>) {
        let eqs = c.get("equations").and_then(Value::as_array);
        out.extend(eqs.into_iter().flatten());
        let subs = c.get("subsystems").and_then(Value::as_object);
        subs.into_iter()
            .flat_map(|s| s.values())
            .for_each(|s| walk(s, out));
    }
    let mut out = Vec::new();
    let models = doc.get("models").and_then(Value::as_object);
    models
        .into_iter()
        .flat_map(|m| m.values())
        .for_each(|m| walk(m, &mut out));
    out
}

/// Whether the build of a document cannot know the value of `n` as a
/// subscript (§6.12): `t`, a state, a data-fed parameter, a scalar
/// parameter (a run may set it), an observed the document does not define,
/// or a name whose definitions there read one.
fn varies(
    info: &ModelInfo,
    by_name: &BTreeMap<&str, Vec<&Equation>>,
    n: &str,
    memo: &mut BTreeMap<String, bool>,
) -> bool {
    if let Some(&v) = memo.get(n) {
        return v;
    }
    memo.insert(n.to_string(), false);
    let v = if let Some(defs) = by_name.get(n) {
        defs.iter()
            .flat_map(|e| e.reads.iter())
            .any(|r| varies(info, by_name, r, memo))
    } else if let Some(p) = info.flat.parameters.get(n) {
        info.data_fed.contains_key(n) || p.shape.as_ref().is_none_or(Vec::is_empty)
    } else {
        n == "t" || info.is_state(n) || info.is_observed(n)
    };
    memo.insert(n.to_string(), v);
    v
}

/// Index the definitions of parameter observeds by the names they read.
fn readers<'a>(eqs: &'a [Equation], params: &BTreeSet<String>) -> BTreeMap<&'a str, Vec<&'a str>> {
    let mut index = BTreeMap::<&str, Vec<&str>>::new();
    for e in eqs {
        if let Some(d) = e.defines.as_deref().filter(|d| params.contains(*d)) {
            for r in &e.reads {
                index.entry(r).or_default().push(d);
            }
        }
    }
    index
}

/// Protect the parameter observeds that read `n`, directly or through one
/// another. Share `seen` across envelopes and frontier rounds.
fn protect_readers<'a>(
    readers: &BTreeMap<&'a str, Vec<&'a str>>,
    seen: &mut BTreeSet<&'a str>,
    n: &'a str,
    todo: &mut Vec<String>,
) {
    if !seen.insert(n) {
        return;
    }
    let mut stack = vec![n];
    while let Some(n) = stack.pop() {
        for &d in readers.get(n).into_iter().flatten() {
            if seen.insert(d) {
                todo.push(d.to_string());
                stack.push(d);
            }
        }
    }
}

/// The observeds `params` of `doc` that it reads outside their own
/// definitions (the frontier, §6.12): read by a state equation or by the
/// definition of an observed that is not one of `params`, and reached,
/// through the definitions `doc` holds, neither from an `ic` equation nor
/// from a build-time position (D280, [`crate::build_time`]) of an equation
/// the document keeps, nor from one of `params` that reads a computed
/// envelope factor at such a position ([`Kind::Envelope`]).
pub(crate) fn frontier(
    info: &ModelInfo,
    doc: &Value,
    params: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut eqs = Vec::new();
    if let Some(models) = doc.get("models").and_then(Value::as_object) {
        for (k, m) in models {
            equations(m, &mut vec![k.clone()], &mut eqs);
        }
    }
    let values = equation_values(doc);
    let defined: BTreeSet<&str> = eqs
        .iter()
        .filter_map(|e| e.defines.as_deref())
        .filter(|o| params.contains(*o))
        .collect();
    let mut by_name: BTreeMap<&str, Vec<&Equation>> = BTreeMap::new();
    for e in &eqs {
        if let Some(d) = &e.defines {
            by_name.entry(d).or_default().push(e);
        }
    }
    // The names some definition gives other than as an array written out.
    let computed: BTreeSet<&str> = eqs
        .iter()
        .zip(&values)
        .filter(|(_, v)| v["rhs"]["op"] != "const")
        .filter_map(|(e, _)| e.defines.as_deref())
        .collect();
    let mut positions = Positions::new(doc);
    let mut read: Vec<bool> = vec![false; eqs.len()];
    let mut known = BTreeMap::new();
    let mut by_read = None;
    let mut readers_seen = BTreeSet::new();
    // What an `ic` equation or a build-time position reaches keeps its
    // definitions.
    let mut protected: BTreeSet<String> = BTreeSet::new();
    let mut todo: Vec<String> = eqs
        .iter()
        .filter(|e| e.is_ic)
        .flat_map(|e| e.reads.iter().cloned())
        .collect();
    loop {
        while let Some(n) = todo.pop() {
            if !protected.contains(&n) {
                for e in by_name.get(n.as_str()).into_iter().flatten() {
                    todo.extend(e.reads.iter().cloned());
                }
                protected.insert(n);
            }
        }
        let out: BTreeSet<String> = eqs
            .iter()
            .filter(|e| !e.is_ic && e.defines.as_deref().is_none_or(|d| !params.contains(d)))
            .flat_map(|e| e.reads.iter())
            .filter(|s| defined.contains(s.as_str()) && !protected.contains(s.as_str()))
            .cloned()
            .collect();
        if out.is_empty() {
            return out;
        }
        // The equations the document keeps when it reads `out` as data: those
        // that define no observed, and the definitions they reach. A position
        // in a definition that goes with `out` holds nothing back.
        let root = |e: &Equation| e.defines.as_deref().is_none_or(|d| !info.is_observed(d));
        let mut reached: BTreeSet<&str> = BTreeSet::new();
        let mut walk: Vec<&str> = eqs
            .iter()
            .filter(|e| root(e))
            .flat_map(|e| e.reads.iter().map(String::as_str))
            .collect();
        while let Some(n) = walk.pop() {
            if out.contains(n) || !reached.insert(n) {
                continue;
            }
            for e in by_name.get(n).into_iter().flatten() {
                walk.extend(e.reads.iter().map(String::as_str));
            }
        }
        for (i, e) in eqs.iter().enumerate() {
            let kept = root(e) || e.defines.as_deref().is_some_and(|d| reached.contains(d));
            if !kept || std::mem::replace(&mut read[i], true) {
                continue;
            }
            for p in positions.of(values[i]) {
                let mut names = p.names.iter();
                let held = match p.kind {
                    Kind::Envelope | Kind::Key => true,
                    Kind::Gated => !names.any(|n| varies(info, &by_name, n, &mut known)),
                    Kind::Subscript => false,
                };
                if !held {
                    continue;
                }
                for n in p.names {
                    if p.kind == Kind::Envelope {
                        if let Some(&envelope) = computed.get(n.as_str()) {
                            protect_readers(
                                by_read.get_or_insert_with(|| readers(&eqs, params)),
                                &mut readers_seen,
                                envelope,
                                &mut todo,
                            );
                        }
                    }
                    if by_name.contains_key(n.as_str()) {
                        todo.push(n);
                    }
                }
            }
        }
        todo.retain(|n| !protected.contains(n));
        if todo.is_empty() {
            return out;
        }
    }
}

/// A derivative document's intermediates (`<scope>._du_<observed>_<k>`,
/// `_df_`, esm-jacobian-spec §4.6) stand for derivatives of observeds; one
/// of a parameter observed would be a derivative of a value that reads no
/// state and no `t`, which is identically zero. Its presence means the
/// observed is not what §6.12 takes it for (a parameter that varies with
/// the state or in time), and reading the observed as data would lose the
/// term, so the plan is refused. Declarations already in the differentiated
/// RHS keep their own meaning.
fn no_kept_derivative(doc: &Value, rhs: &Value, params: &BTreeSet<String>) -> Result<(), String> {
    fn walk(c: &Value, rhs: &Value, path: &str, params: &BTreeSet<String>) -> Result<(), String> {
        if let Some(Value::Object(vars)) = c.get("variables") {
            for v in vars.keys() {
                if rhs["variables"].get(v).is_some() {
                    continue;
                }
                let n = format!("{path}.{v}");
                let o = crate::structure::intermediate_observed(&n);
                if o != n && params.contains(&o) {
                    return Err(format!(
                        "the derivative document holds {n}, a derivative of the parameter observed {o}, which reads no state and no t (spec/plan.md §6.12)"
                    ));
                }
            }
        }
        if let Some(Value::Object(subs)) = c.get("subsystems") {
            for (k, s) in subs {
                walk(s, &rhs["subsystems"][k], &format!("{path}.{k}"), params)?;
            }
        }
        Ok(())
    }
    if let Some(Value::Object(models)) = doc.get("models") {
        for (k, m) in models {
            walk(m, &rhs["models"][k], k, params)?;
        }
    }
    Ok(())
}

/// `doc` reading the kept observeds `kept` (its frontier) from the kept
/// data source (§6.12): each is declared an externally fed parameter of
/// the shape `shapes` gives it, its definitions are removed, then every
/// observed no state or `ic` equation reaches any more through the
/// definitions left is removed with its definitions, the `operators`
/// blocks are written again, and the data source's stub is added.
pub(crate) fn rewrite(
    info: &ModelInfo,
    doc: &mut Value,
    kept: &BTreeSet<String>,
    shapes: &BTreeMap<String, Value>,
    (source, stub): (&str, &str),
) -> Result<(), String> {
    let models = doc.get_mut("models").ok_or("a document without models")?;
    for q in kept {
        let decl = declaration_mut(models, q).ok_or_else(|| format!("no declaration of {q}"))?;
        let mut d = Map::new();
        d.insert("type".into(), json!("parameter"));
        if let Some(s) = shapes
            .get(q)
            .filter(|s| s.as_array().is_some_and(|a| !a.is_empty()))
        {
            d.insert("shape".into(), s.clone());
        }
        d.insert("default".into(), json!(0.0));
        d.insert(
            "update".into(),
            json!({"kind": "data", "source": source, "from": {"file_variable": q}}),
        );
        *decl = Value::Object(d);
    }
    // Which observeds the state and `ic` equations still reach.
    let mut eqs = Vec::new();
    if let Some(m) = models.as_object() {
        for (k, c) in m {
            equations(c, &mut vec![k.clone()], &mut eqs);
        }
    }
    let mut by_name: BTreeMap<&str, Vec<&Equation>> = BTreeMap::new();
    for e in &eqs {
        if let Some(d) = &e.defines {
            by_name.entry(d).or_default().push(e);
        }
    }
    let mut reached: BTreeSet<&str> = BTreeSet::new();
    let mut todo: Vec<&str> = eqs
        .iter()
        .filter(|e| e.defines.is_none())
        .flat_map(|e| e.reads.iter().map(String::as_str))
        .collect();
    while let Some(n) = todo.pop() {
        if kept.contains(n) || !reached.insert(n) {
            continue;
        }
        for e in by_name.get(n).into_iter().flatten() {
            todo.extend(e.reads.iter().map(String::as_str));
        }
    }
    // Remove the definitions of the kept observeds and of every observed
    // no longer reached, from the end of each component so that the
    // indices hold, and the declarations of the latter.
    let mut gone: Vec<(&Vec<String>, usize)> = eqs
        .iter()
        .filter_map(|e| {
            let d = e.defines.as_deref()?;
            (kept.contains(d) || (!reached.contains(d) && info.is_observed(d)))
                .then_some((&e.component, e.index))
        })
        .collect();
    let unreached: BTreeSet<String> = eqs
        .iter()
        .filter_map(|e| e.defines.clone())
        .filter(|d| !kept.contains(d) && !reached.contains(d.as_str()) && info.is_observed(d))
        .collect();
    gone.sort_by(|a, b| a.0.cmp(b.0).then(b.1.cmp(&a.1)));
    let gone: Vec<(Vec<String>, usize)> = gone.into_iter().map(|(c, i)| (c.clone(), i)).collect();
    for (c, i) in gone {
        let comp = component_mut(models, &c).ok_or("a component that vanished")?;
        if let Some(Value::Array(a)) = comp.get_mut("equations") {
            a.remove(i);
        }
    }
    for o in &unreached {
        let Some((path, local)) = o.rsplit_once('.') else {
            continue;
        };
        let path: Vec<String> = path.split('.').map(str::to_string).collect();
        if let Some(Value::Object(vars)) =
            component_mut(models, &path).and_then(|c| c.get_mut("variables"))
        {
            vars.remove(local);
        }
    }
    // A derivative or switching document holds definitions of its own
    // besides the model's (§6.1.5).
    let mut own = Map::new();
    if let Some(m) = models.as_object() {
        for c in m.values() {
            if let Some(Value::Object(ops)) = c.get("operators") {
                own.extend(ops.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
        }
    }
    info.operators.attach_operators_with(models, &own)?;
    let sources = doc
        .as_object_mut()
        .ok_or("a document that is not an object")?
        .entry("data_sources")
        .or_insert_with(|| json!({}));
    let sources = sources
        .as_object_mut()
        .ok_or("data_sources that is not an object")?;
    if sources.contains_key(source) {
        return Err(format!("the document already has a data source {source}"));
    }
    sources.insert(
        source.into(),
        json!({"kind": "static", "source": {"url_template": stub}}),
    );
    Ok(())
}

/// The kept document of the observeds `kept` (§6.12): §6.8's document of
/// the list, `FrozenEval.frozen_m` holding the `m`-th in code-point order.
fn kept_document(info: &ModelInfo, kept: &BTreeSet<String>) -> Value {
    let extra: Vec<(String, Value, Value)> = kept
        .iter()
        .enumerate()
        .map(|(k, o)| {
            (
                crate::algebraic::frozen_state(k + 1),
                crate::algebraic::frozen_declaration(info, o),
                crate::algebraic::frozen_rhs(info, o),
            )
        })
        .collect();
    crate::derived::frozen_residual_document(info, "kept", &extra, kept)
}

/// The defining equations of each of `names` in `doc`, with the path of
/// the component each is in, in document order.
pub(crate) fn definitions(
    doc: &Value,
    names: &BTreeSet<String>,
) -> BTreeMap<String, Vec<(Vec<String>, Value)>> {
    fn walk(
        c: &Value,
        path: &mut Vec<String>,
        names: &BTreeSet<String>,
        out: &mut BTreeMap<String, Vec<(Vec<String>, Value)>>,
    ) {
        for eq in c
            .get("equations")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(d) = wire_defined(&eq["lhs"]).filter(|d| names.contains(*d)) {
                out.entry(d.to_string())
                    .or_default()
                    .push((path.clone(), eq.clone()));
            }
        }
        for (k, s) in c
            .get("subsystems")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            path.push(k.clone());
            walk(s, path, names, out);
            path.pop();
        }
    }
    let mut out = BTreeMap::new();
    for (k, m) in doc
        .get("models")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
    {
        walk(m, &mut vec![k.clone()], names, &mut out);
    }
    out
}

/// The documents of a plan, by kind and bytes, that the pass reads and
/// rewrites in place.
pub struct Doc<'a> {
    pub kind: &'a str,
    pub bytes: &'a mut Vec<u8>,
    /// The differentiated RHS for a Jacobian or time derivative.
    pub derivative_rhs: Option<&'a Value>,
    /// Where the bytes as they were go when the pass rewrites them, if
    /// anywhere.
    pub before: Option<&'a mut Option<Vec<u8>>>,
}

/// The kept observeds in code-point order, with the kept document's bytes.
pub type KeptOutcome = (Vec<String>, Vec<u8>);

/// The pass (§6.12): finds each eligible document's frontier, and when the
/// union `K` is not empty rewrites those documents to read `K` from the
/// kept document and returns `K` with the kept document's bytes. `None`
/// when nothing is kept.
pub fn apply(
    info: &ModelInfo,
    changeable: &BTreeSet<String>,
    docs: &mut [Doc<'_>],
) -> Result<Option<KeptOutcome>, String> {
    if info
        .file
        .data_sources
        .as_ref()
        .is_some_and(|d| d.contains_key(KEPT_SOURCE))
    {
        return Ok(None);
    }
    let params = parameter_observeds(info, changeable);
    if params.is_empty() {
        return Ok(None);
    }
    let mut parsed: Vec<(usize, Value, BTreeSet<String>)> = Vec::new();
    for (i, d) in docs.iter().enumerate() {
        if !ELIGIBLE.contains(&d.kind) {
            continue;
        }
        let doc: Value = serde_json::from_slice(d.bytes).map_err(|e| e.to_string())?;
        if let Some(rhs) = d.derivative_rhs {
            no_kept_derivative(&doc, rhs, &params)?;
        }
        let f = frontier(info, &doc, &params);
        if !f.is_empty() {
            parsed.push((i, doc, f));
        }
    }
    let kept: BTreeSet<String> = parsed
        .iter()
        .flat_map(|(_, _, f)| f.iter().cloned())
        .collect();
    if kept.is_empty() {
        return Ok(None);
    }
    // A document reads a kept observed only where it defines it exactly as
    // the kept document does: the same equations, in the same components.
    let reference: Value =
        serde_json::from_slice(&crate::derived::to_bytes(&kept_document(info, &kept)))
            .map_err(|e| e.to_string())?;
    let reference = definitions(&reference, &kept);
    let mut used = BTreeSet::new();
    for (_, doc, f) in parsed.iter_mut() {
        let own = definitions(doc, f);
        f.retain(|q| own.get(q) == reference.get(q));
        used.extend(f.iter().cloned());
    }
    if used.is_empty() {
        return Ok(None);
    }
    let kept: Vec<String> = used.into_iter().collect();
    let shapes: BTreeMap<String, Value> = kept
        .iter()
        .map(|o| {
            let d = crate::algebraic::frozen_declaration(info, o);
            (o.clone(), d.get("shape").cloned().unwrap_or(json!([])))
        })
        .collect();
    for (i, mut doc, f) in parsed {
        if f.is_empty() {
            continue;
        }
        rewrite(info, &mut doc, &f, &shapes, (KEPT_SOURCE, KEPT_STUB_URL))?;
        let old = std::mem::replace(docs[i].bytes, crate::derived::to_bytes(&doc));
        if let Some(b) = docs[i].before.as_mut() {
            **b = Some(old);
        }
    }
    let refs: BTreeSet<String> = kept.iter().cloned().collect();
    let kept_doc = kept_document(info, &refs);
    Ok(Some((kept, crate::derived::to_bytes(&kept_doc))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn computed_envelopes_share_the_reverse_walk() {
        let doc = json!({"equations": [
            {"lhs": "M.area", "rhs": {"op": "+", "args": ["M.src", "M.tgt"]}},
            {"lhs": "M.weights", "rhs": "M.area"},
            {"lhs": "M.flux", "rhs": "M.weights"},
            {"lhs": "M.other", "rhs": "M.flux"}
        ]});
        let mut eqs = Vec::new();
        equations(&doc, &mut vec!["M".to_string()], &mut eqs);
        let params = ["M.area", "M.weights", "M.other"]
            .map(str::to_string)
            .into();
        let index = readers(&eqs, &params);
        let mut seen = BTreeSet::new();
        let mut todo = Vec::new();
        protect_readers(&index, &mut seen, "M.src", &mut todo);
        assert_eq!(todo, ["M.area", "M.weights"]);
        todo.clear();
        // A later frontier round can discover another envelope with the same readers.
        protect_readers(&index, &mut seen, "M.tgt", &mut todo);
        protect_readers(&index, &mut seen, "M.src", &mut todo);
        assert!(todo.is_empty());
    }

    /// An intermediate of a parameter observed in a derivative document is
    /// refused; one of an observed that is not a parameter observed, and a
    /// plain declaration of the parameter observed, are not.
    #[test]
    fn a_derivative_of_a_kept_observed_is_refused() {
        let params: BTreeSet<String> = ["Fit.k".to_string()].into();
        let doc = |name: &str| {
            json!({"models": {"Fit": {"variables": {
                "k": {"type": "unknown"},
                name: {"type": "unknown"}
            }}}})
        };
        let rhs = doc("h");
        let err = no_kept_derivative(&doc("_du_k_1"), &rhs, &params).unwrap_err();
        assert!(
            err.contains("Fit._du_k_1") && err.contains("Fit.k"),
            "{err}"
        );
        assert!(no_kept_derivative(&doc("_df_k_2"), &rhs, &params).is_err());
        assert!(no_kept_derivative(&doc("_du_h_1"), &rhs, &params).is_ok());
        assert!(no_kept_derivative(&doc("h"), &rhs, &params).is_ok());
        let source_decl = doc("_du_k_1");
        assert!(no_kept_derivative(&source_decl, &source_decl, &params).is_ok());
        let nested = json!({"models": {"Top": {"subsystems": {"Fit": {"variables": {
            "_du_k_3": {"type": "unknown"}
        }}}}}});
        let nested_params: BTreeSet<String> = ["Top.Fit.k".to_string()].into();
        assert!(no_kept_derivative(&nested, &rhs, &nested_params).is_err());
    }
}
