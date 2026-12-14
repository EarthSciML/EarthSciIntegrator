//! Located regime switches of a step-doubling subcycle (spec/plan.md
//! §6.10, spec/methods.md §18.6, D212): the observeds a subcycle's
//! `tolerance.locate` names, checked to be regimes (piecewise constant in
//! the state), and the switching functions of the comparisons their
//! definitions make, found without expanding an operator reference.
//!
//! A comparison inside an operator reference's body is reached through a
//! derived definition: `<definition>__switching_<k>`, with the definition's
//! `params` and as body the difference of the comparison's operands (or a
//! reference to the callee's derived definition, for a comparison in a
//! definition the body references), applied with the reference's own
//! `bindings`. Nothing is inlined: the switching function at the site is a
//! reference, as the observed's own value is.

use crate::error::{codes, ptr, refuse, Result};
use crate::model::ModelInfo;
use crate::operator_refs::APPLY_OPERATOR;
use crate::schedule::Node;
use indexmap::IndexMap;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The comparisons that define switching surfaces (spec/methods.md §16.1).
const COMPARISONS: [&str; 4] = ["<", "<=", ">", ">="];

/// A subcycle's `tolerance.locate` list (D212), with each entry's pointer.
pub fn tolerance_locate(n: &Node) -> Vec<(String, String)> {
    let Some(list) = n
        .value
        .get("tolerance")
        .and_then(|t| t.get("locate"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let at = ptr(&n.key_ptr("tolerance"), "locate");
    list.iter()
        .enumerate()
        .filter_map(|(i, v)| v.as_str().map(|s| (s.to_string(), ptr(&at, i))))
        .collect()
}

/// A subcycle's `tolerance.hold` names.
fn tolerance_hold(n: &Node) -> BTreeSet<String> {
    n.value
        .get("tolerance")
        .and_then(|t| t.get("hold"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

/// The JSON form of every bare definition of observed `o`, in equation
/// order.
fn bare_definitions(info: &ModelInfo, o: &str) -> Vec<Value> {
    info.flat
        .equations
        .iter()
        .filter(|eq| {
            serde_json::to_value(&eq.lhs)
                .ok()
                .and_then(|v| v.as_str().map(|s| s == o))
                .unwrap_or(false)
        })
        .map(|eq| serde_json::to_value(&eq.rhs).unwrap_or(Value::Null))
        .collect()
}

/// The observeds the operators of the leaves under `child` read, directly
/// or through observed definitions, not followed past an entry of `hold`
/// for the primary operators (spec/plan.md §5.4.1's walk). A frozen
/// operator samples its tendency at each step, so follow its definitions
/// without the trial's held stops.
fn leaf_reads(
    child: &Node,
    info: &ModelInfo,
    ops: &BTreeMap<String, crate::operators::Operator>,
    terms: &[crate::terms::Term],
    hold: &BTreeSet<String>,
) -> BTreeSet<String> {
    let defs = crate::held::definitions(info);
    let append_refs = |todo: &mut Vec<String>, name: &str| {
        if let Some(op) = ops.get(name).filter(|op| !op.is_algebraic()) {
            todo.extend(
                op.terms
                    .iter()
                    .flat_map(|&i| terms[i].names.iter().cloned()),
            );
        }
    };
    let mut primary = Vec::new();
    let mut frozen = Vec::new();
    for d in child.preorder() {
        if let crate::schedule::Kind::Leaf { ops: names, .. } = &d.kind {
            for name in names {
                append_refs(&mut primary, name);
            }
            for (name, _) in crate::schedule::frozen_ops(d) {
                append_refs(&mut frozen, &name);
            }
        }
    }
    let mut seen = BTreeSet::new();
    // Visit the frozen operators first, following every observed they read.
    for (mut todo, stops) in [(frozen, None), (primary, Some(hold))] {
        while let Some(n) = todo.pop() {
            if !seen.insert(n.clone()) || stops.is_some_and(|s| s.contains(&n)) {
                continue;
            }
            for d in defs.get(&n).into_iter().flatten() {
                todo.extend(info.names_in(d));
            }
        }
    }
    seen
}

/// Rule 23's `tolerance.locate` checks (D212, D228), for the subcycles in
/// tree order, each list in written order: an entry `tolerance.hold` does
/// not name that an operator of a leaf of the child reads other than
/// through `hold` entries, then one that is not a regime (§6.10), is
/// `subcycle_locate_invalid` at `P/tolerance/locate/<i>`.
pub fn check(
    root: &Node,
    info: &ModelInfo,
    ops: &BTreeMap<String, crate::operators::Operator>,
    terms: &[crate::terms::Term],
    maps: &BTreeMap<String, Value>,
) -> Result<()> {
    for n in root.preorder() {
        let hold = tolerance_hold(n);
        let locate = tolerance_locate(n);
        if locate.is_empty() {
            continue;
        }
        // The states no node of the subcycle writes are constant over its
        // trials.
        let written = match &n.kind {
            crate::schedule::Kind::Subcycle(child) => crate::groups::child_writes(child, ops, maps),
            _ => BTreeSet::new(),
        };
        // D228: a located regime no leaf reads but through held ones (a
        // regime a held regime's definition reads) need not be held.
        let read = match &n.kind {
            crate::schedule::Kind::Subcycle(child) => leaf_reads(child, info, ops, terms, &hold),
            _ => BTreeSet::new(),
        };
        let mut regimes = Regimes::new(info, written);
        for (o, at) in locate {
            if !hold.contains(&o) && read.contains(&o) {
                return Err(refuse(
                    codes::SUBCYCLE_LOCATE_INVALID,
                    at,
                    format!("tolerance.locate names {o}, which tolerance.hold does not name and a leaf of the subcycle reads; a located regime a leaf reads is held over each trial (spec/run-config.md §4.8, D212, D228)"),
                ));
            }
            if let Err(why) = regimes.observed(&o) {
                return Err(refuse(
                    codes::SUBCYCLE_LOCATE_INVALID,
                    at,
                    format!("tolerance.locate names {o}, which is not a regime: {why} (spec/plan.md §6.10, D212)"),
                ));
            }
        }
    }
    Ok(())
}

/// Whether expressions are piecewise constant in the state (spec/plan.md
/// §6.10): memoized per observed and per operator definition.
struct Regimes<'a> {
    info: &'a ModelInfo,
    /// The states the subcycle's nodes write; the others are constant.
    written: BTreeSet<String>,
    observed: BTreeMap<String, std::result::Result<(), String>>,
}

impl<'a> Regimes<'a> {
    fn new(info: &'a ModelInfo, written: BTreeSet<String>) -> Self {
        Regimes {
            info,
            written,
            observed: BTreeMap::new(),
        }
    }

    /// Whether observed `o` is a regime: every definition of it is.
    fn observed(&mut self, o: &str) -> std::result::Result<(), String> {
        if let Some(r) = self.observed.get(o) {
            return r.clone();
        }
        // A cycle is not a regime: entered, it reads as not one.
        self.observed
            .insert(o.to_string(), Err(format!("{o} is defined through itself")));
        let mut r = Ok(());
        let defs: Vec<Value> = self
            .info
            .flat
            .equations
            .iter()
            .filter(|eq| crate::model::defined_observed(&eq.lhs) == Some(o))
            .map(|eq| serde_json::to_value(&eq.rhs).unwrap_or(Value::Null))
            .collect();
        for d in &defs {
            if let Err(e) = self.expr(d, &BTreeMap::new()) {
                r = Err(e);
                break;
            }
        }
        self.observed.insert(o.to_string(), r.clone());
        r
    }

    /// Whether `e` is piecewise constant in the state, with `env` the
    /// names bound to constants (index names) or to the values of a
    /// reference's bindings (an operator definition's `params`).
    fn expr(&mut self, e: &Value, env: &BTreeMap<String, bool>) -> std::result::Result<(), String> {
        match e {
            Value::Number(_) | Value::Bool(_) | Value::Null => Ok(()),
            Value::String(s) => {
                if let Some(&ok) = env.get(s) {
                    return if ok {
                        Ok(())
                    } else {
                        Err(format!(
                            "its value reads {s}, which is not piecewise constant"
                        ))
                    };
                }
                if s == "t" {
                    return Err("its value reads t".into());
                }
                if (self.info.is_state(s)
                    || self.info.flat.state_variables.contains_key(s.as_str()))
                    && self.written.contains(s.as_str())
                {
                    return Err(format!(
                        "its value reads the state {s}, which the subcycle writes"
                    ));
                }
                if self.info.is_observed(s) {
                    return self
                        .observed(s)
                        .map_err(|e| format!("its value reads {s}, and {e}"));
                }
                // Parameters, index set names and integers written as
                // names: constants in the state.
                Ok(())
            }
            Value::Array(a) => {
                for x in a {
                    self.expr(x, env)?;
                }
                Ok(())
            }
            Value::Object(m) => {
                let op = m.get("op").and_then(Value::as_str).unwrap_or("");
                let args: &[Value] = m
                    .get("args")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                match op {
                    "ifelse" => {
                        for x in args.iter().skip(1) {
                            self.expr(x, env)?;
                        }
                        Ok(())
                    }
                    "<" | "<=" | ">" | ">=" | "==" | "!=" | "and" | "or" | "not" | "sign"
                    | "floor" | "ceil" => Ok(()),
                    "index" => match args.first() {
                        Some(x) => self.expr(x, env),
                        None => Ok(()),
                    },
                    "faq" => {
                        let mut inner = env.clone();
                        for k in m
                            .get("ranges")
                            .and_then(Value::as_object)
                            .into_iter()
                            .flat_map(|r| r.keys())
                        {
                            inner.insert(k.clone(), true);
                        }
                        match m.get("expr") {
                            Some(x) => self.expr(x, &inner),
                            None => Ok(()),
                        }
                    }
                    "makearray" => {
                        for x in m
                            .get("values")
                            .and_then(Value::as_array)
                            .into_iter()
                            .flatten()
                        {
                            self.expr(x, env)?;
                        }
                        Ok(())
                    }
                    APPLY_OPERATOR => {
                        let name = m.get("name").and_then(Value::as_str).unwrap_or("");
                        let def = self.info.operators.registry().get(name).cloned();
                        let Some(def) = def else {
                            return Err(format!("it references {name}, which has no definition"));
                        };
                        let bindings = m.get("bindings").and_then(Value::as_object);
                        let mut inner = BTreeMap::new();
                        for p in def
                            .get("params")
                            .and_then(Value::as_array)
                            .into_iter()
                            .flatten()
                        {
                            let Some(p) = p.as_str() else { continue };
                            let ok = match bindings.and_then(|b| b.get(p)) {
                                Some(b) => self.expr(b, env).is_ok(),
                                None => true,
                            };
                            inner.insert(p.to_string(), ok);
                        }
                        match def.get("body") {
                            Some(b) => self
                                .expr(b, &inner)
                                .map_err(|e| format!("in the body of {name}, {e}")),
                            None => Ok(()),
                        }
                    }
                    "+" | "-" | "*" | "/" | "^" | "min" | "max" | "abs" | "neg" => {
                        for x in args {
                            self.expr(x, env)?;
                        }
                        Ok(())
                    }
                    other => Err(format!(
                        "its value applies {other}, which is not piecewise constant"
                    )),
                }
            }
        }
    }
}

/// One switching function of a subcycle's switching document (§6.10): the
/// located observed whose definition makes it, its `FrozenEval` state's
/// declaration and its right-hand side.
#[derive(Debug, Clone)]
pub struct Function {
    pub of: String,
    pub declaration: Value,
    pub rhs: Value,
}

/// The switching functions of a subcycle's located observeds and the
/// derived operator definitions they reference.
#[derive(Debug, Clone, Default)]
pub struct Switching {
    pub functions: Vec<Function>,
    pub definitions: IndexMap<String, Value>,
}

/// The context of a comparison: outside any `faq`, or in one with these
/// ranges (`{"from": X}` each) and index names in their output order.
#[derive(Clone)]
enum Ctx {
    Top,
    Faq {
        order: Vec<String>,
        ranges: Map<String, Value>,
        sets: Vec<String>,
    },
}

/// The switching functions of the observeds `located`, in their order
/// (spec/plan.md §6.10).
pub fn switching(info: &ModelInfo, located: &[String]) -> std::result::Result<Switching, String> {
    let mut w = Walker {
        info,
        varying: info.state_dependent(),
        bodies: BTreeMap::new(),
        out: Switching::default(),
    };
    for o in located {
        let mut found: Vec<(Value, Value)> = Vec::new();
        for d in bare_definitions(info, o) {
            w.walk(&d, &Ctx::Top, &mut found)?;
        }
        let mut seen = BTreeSet::new();
        for (decl, rhs) in found {
            let key = crate::jcs::to_string(&rhs).map_err(|e| e.to_string())?;
            if seen.insert(key) {
                w.out.functions.push(Function {
                    of: o.clone(),
                    declaration: decl,
                    rhs,
                });
            }
        }
    }
    Ok(w.out)
}

struct Walker<'a> {
    info: &'a ModelInfo,
    /// The states and the observeds that read one.
    varying: BTreeSet<String>,
    /// Per operator definition, the names of its derived switching
    /// definitions (memoized).
    bodies: BTreeMap<String, Vec<String>>,
    out: Switching,
}

/// The names (strings) an expression reads, a reference's `name` excluded.
fn strings_in(e: &Value, out: &mut BTreeSet<String>) {
    crate::operator_refs::for_each_read_string(e, &mut |s| {
        out.insert(s.to_string());
    });
}

/// `a - b`.
fn difference(a: &Value, b: &Value) -> Value {
    json!({"op": "-", "args": [a, b]})
}

impl Walker<'_> {
    /// The shape of name `s` (a state, observed or parameter), empty for a
    /// scalar or another string.
    fn shape(&self, s: &str) -> Vec<String> {
        if let Some(sh) = self.info.shapes.get(s) {
            return sh.clone();
        }
        if self.info.is_observed(s) {
            return crate::algebraic::observed_shape(self.info, s);
        }
        if let Some(p) = self.info.flat.parameters.get(s) {
            return p.shape.clone().unwrap_or_default();
        }
        Vec::new()
    }

    /// Whether the expression `e` reads `t` or a state, directly or through
    /// observeds.
    fn varies(&self, e: &Value) -> bool {
        let mut names = BTreeSet::new();
        strings_in(e, &mut names);
        names.iter().any(|n| n == "t" || self.varying.contains(n))
    }

    /// Every comparison of `e` that varies, as `(declaration, rhs)` of its
    /// switching function, in walk order.
    fn walk(
        &mut self,
        e: &Value,
        ctx: &Ctx,
        found: &mut Vec<(Value, Value)>,
    ) -> std::result::Result<(), String> {
        let Value::Object(m) = e else { return Ok(()) };
        let op = m.get("op").and_then(Value::as_str).unwrap_or("");
        let args: &[Value] = m
            .get("args")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        match op {
            "index" => Ok(()),
            // Only a top-level `faq` whose cells a function can have is
            // entered.
            "faq" => {
                let inner = match ctx {
                    Ctx::Top => faq_ctx(m, self.info),
                    Ctx::Faq { .. } => None,
                };
                match (inner, m.get("expr")) {
                    (Some(inner), Some(x)) => self.walk(x, &inner, found),
                    _ => Ok(()),
                }
            }
            "makearray" => {
                for x in m
                    .get("values")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    self.walk(x, ctx, found)?;
                }
                Ok(())
            }
            APPLY_OPERATOR => {
                let name = m
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let bindings = m.get("bindings").cloned().unwrap_or_else(|| json!({}));
                if !self.varies(&bindings) {
                    return Ok(());
                }
                for d in self.body(&name)? {
                    let g =
                        json!({"op": APPLY_OPERATOR, "args": [], "name": d, "bindings": bindings});
                    if let Some(f) = self.lift(&g, ctx) {
                        found.push(f);
                    }
                }
                Ok(())
            }
            _ if COMPARISONS.contains(&op) && args.len() == 2 => {
                let g = difference(&args[0], &args[1]);
                if self.varies(&g) {
                    if let Some(f) = self.lift(&g, ctx) {
                        found.push(f);
                    }
                }
                for x in args {
                    self.walk(x, ctx, found)?;
                }
                Ok(())
            }
            _ => {
                for x in args {
                    self.walk(x, ctx, found)?;
                }
                Ok(())
            }
        }
    }

    /// The derived switching definitions of operator definition `name`
    /// (§6.10), each a function of its `params`: one per comparison of its
    /// body that reads a parameter or `t`, and one per derived definition
    /// of each definition its body references outside a `faq`, in walk
    /// order. Memoized; the derived definitions join `out.definitions`.
    fn body(&mut self, name: &str) -> std::result::Result<Vec<String>, String> {
        if let Some(v) = self.bodies.get(name) {
            return Ok(v.clone());
        }
        // A recursive definition reached again has no comparisons of its
        // own beyond those found the first time.
        self.bodies.insert(name.to_string(), Vec::new());
        let def = self
            .info
            .operators
            .registry()
            .get(name)
            .cloned()
            .ok_or_else(|| {
                format!("an operator reference names {name}, which has no definition")
            })?;
        let params = def.get("params").cloned().unwrap_or_else(|| json!([]));
        let mut bodies: Vec<Value> = Vec::new();
        if let Some(b) = def.get("body") {
            self.body_walk(b, &mut bodies)?;
        }
        let mut names = Vec::new();
        let mut seen = BTreeSet::new();
        for b in bodies {
            let key = crate::jcs::to_string(&b).map_err(|e| e.to_string())?;
            if !seen.insert(key) {
                continue;
            }
            let mut d = format!("{name}__switching_{}", names.len() + 1);
            while self.info.operators.registry().contains_key(&d)
                || self.out.definitions.contains_key(&d)
            {
                d.push('_');
            }
            self.out.definitions.insert(
                d.clone(),
                json!({
                    "params": params,
                    "body": b,
                    "defines": d,
                    "description": format!("A switching function of {name} (spec/plan.md §6.10): the difference of the operands of a comparison its body makes."),
                }),
            );
            names.push(d);
        }
        self.bodies.insert(name.to_string(), names.clone());
        Ok(names)
    }

    /// The switching bodies of an operator definition's body `e`.
    fn body_walk(&mut self, e: &Value, out: &mut Vec<Value>) -> std::result::Result<(), String> {
        let Value::Object(m) = e else { return Ok(()) };
        let op = m.get("op").and_then(Value::as_str).unwrap_or("");
        let args: &[Value] = m
            .get("args")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        match op {
            // A comparison in a body's own `faq` or `makearray` has cells
            // the reference does not give: not monitored.
            "index" | "faq" | "makearray" => Ok(()),
            APPLY_OPERATOR => {
                let name = m
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let bindings = m.get("bindings").cloned().unwrap_or_else(|| json!({}));
                for d in self.body(&name)? {
                    out.push(
                        json!({"op": APPLY_OPERATOR, "args": [], "name": d, "bindings": bindings}),
                    );
                }
                Ok(())
            }
            _ if COMPARISONS.contains(&op) && args.len() == 2 => {
                let g = difference(&args[0], &args[1]);
                let mut names = BTreeSet::new();
                strings_in(&g, &mut names);
                // A body is closed: its free names are its params; a
                // comparison of numbers alone never switches.
                if !names.is_empty() {
                    out.push(g);
                }
                for x in args {
                    self.body_walk(x, out)?;
                }
                Ok(())
            }
            _ => {
                for x in args {
                    self.body_walk(x, out)?;
                }
                Ok(())
            }
        }
    }

    /// The switching function of the per-cell difference `g` in context
    /// `ctx`, as `(declaration, rhs)`; `None` when its cells cannot be
    /// written (not monitored).
    fn lift(&self, g: &Value, ctx: &Ctx) -> Option<(Value, Value)> {
        match ctx {
            Ctx::Faq {
                order,
                ranges,
                sets,
            } => Some((
                json!({"type": "unknown", "default": 0.0, "shape": sets}),
                json!({"op": "faq", "args": [], "output_idx": order, "ranges": ranges, "expr": g}),
            )),
            Ctx::Top => {
                let mut names = BTreeSet::new();
                strings_in(g, &mut names);
                let mut shape: Option<Vec<String>> = None;
                for n in &names {
                    let s = self.shape(n);
                    if s.is_empty() {
                        continue;
                    }
                    match &shape {
                        None => shape = Some(s),
                        Some(t) if *t == s => {}
                        Some(_) => return None,
                    }
                }
                let Some(shape) = shape else {
                    return Some((json!({"type": "unknown", "default": 0.0}), g.clone()));
                };
                if has_op(g, &["index", "faq", "makearray"]) {
                    return None;
                }
                let idx: Vec<String> = (1..=shape.len()).map(|k| format!("_s{k}")).collect();
                let arrays: BTreeSet<String> = names
                    .into_iter()
                    .filter(|n| !self.shape(n).is_empty())
                    .collect();
                let expr = indexed(g, &arrays, &idx);
                let ranges: Map<String, Value> = idx
                    .iter()
                    .zip(&shape)
                    .map(|(i, s)| (i.clone(), json!({"from": s})))
                    .collect();
                Some((
                    json!({"type": "unknown", "default": 0.0, "shape": shape}),
                    json!({"op": "faq", "args": [], "output_idx": idx, "ranges": ranges, "expr": expr}),
                ))
            }
        }
    }
}

/// The context of a top-level `faq`: its index names, its output ones
/// first then the others in code-point order, each over `{"from": X}` with
/// `X` an index set; `None` for any other `faq` (a filter, a range of
/// numbers).
fn faq_ctx(m: &Map<String, Value>, info: &ModelInfo) -> Option<Ctx> {
    let known = ["op", "args", "output_idx", "ranges", "expr", "reduce"];
    if m.keys().any(|k| !known.contains(&k.as_str())) {
        return None;
    }
    let ranges = m.get("ranges").and_then(Value::as_object)?;
    let mut order: Vec<String> = m
        .get("output_idx")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    let mut rest: Vec<String> = ranges
        .keys()
        .filter(|k| !order.contains(k))
        .cloned()
        .collect();
    rest.sort();
    order.extend(rest);
    let mut sets = Vec::new();
    for k in &order {
        match ranges
            .get(k)
            .and_then(|r| r.get("from"))
            .and_then(Value::as_str)
        {
            Some(x)
                if info.index_sets.contains_key(x)
                    && ranges[k].as_object().map(Map::len) == Some(1) =>
            {
                sets.push(x.to_string())
            }
            _ => return None,
        }
    }
    let ranges: Map<String, Value> = order
        .iter()
        .map(|k| (k.clone(), ranges[k].clone()))
        .collect();
    Some(Ctx::Faq {
        order,
        ranges,
        sets,
    })
}

/// Whether `e` applies one of `ops`.
fn has_op(e: &Value, ops: &[&str]) -> bool {
    match e {
        Value::Object(m) => {
            m.get("op")
                .and_then(Value::as_str)
                .is_some_and(|o| ops.contains(&o))
                || m.values().any(|v| has_op(v, ops))
        }
        Value::Array(a) => a.iter().any(|v| has_op(v, ops)),
        _ => false,
    }
}

/// `e` with every name of `arrays` read at the cell `idx`.
fn indexed(e: &Value, arrays: &BTreeSet<String>, idx: &[String]) -> Value {
    match e {
        Value::String(s) if arrays.contains(s) => {
            let mut a = vec![json!(s)];
            a.extend(idx.iter().map(|i| json!(i)));
            json!({"op": "index", "args": a})
        }
        Value::Array(a) => Value::Array(a.iter().map(|x| indexed(x, arrays, idx)).collect()),
        Value::Object(m) => {
            let reference = crate::operator_refs::is_reference(m);
            Value::Object(
                m.iter()
                    .map(|(k, v)| {
                        if reference && k == "name" {
                            (k.clone(), v.clone())
                        } else {
                            (k.clone(), indexed(v, arrays, idx))
                        }
                    })
                    .collect(),
            )
        }
        _ => e.clone(),
    }
}

/// The plan's switching functions of the subcycle `n` (§7.1): the located
/// observed of each, in document order. Empty without `tolerance.locate`.
pub fn functions_of(info: &ModelInfo, n: &Node) -> std::result::Result<Vec<String>, String> {
    let located: Vec<String> = tolerance_locate(n).into_iter().map(|(o, _)| o).collect();
    if located.is_empty() {
        return Ok(Vec::new());
    }
    Ok(switching(info, &located)?
        .functions
        .into_iter()
        .map(|f| f.of)
        .collect())
}
