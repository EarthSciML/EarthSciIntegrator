//! Algebraic equations, solving nodes and their pairing (spec/plan.md §5.9,
//! §6.4; D120, D121, D122).

use crate::error::{codes, ptr, refuse, PlanError, Result};
use crate::locality::{BandEntry, RowIdx};
use crate::model::{defined_observed, differentiated, ModelInfo};
use crate::operators::Operator;
use crate::schedule::{Kind, Node};
use earthsci_ast::{Expr, TermOrigin};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// One algebraic equation of the flattened model (§5.9.1).
#[derive(Debug, Clone, PartialEq)]
pub struct Residual {
    /// `<prefix>.residual[j]`, as EarthSciAST's stripped object names it.
    pub id: String,
    /// The declaring component's path, or `coupling[k]`.
    pub origin: String,
    /// Its owner for `components` selection.
    pub owner: Option<String>,
    /// Its position among the flattened equations.
    pub equation: usize,
    pub lhs: Value,
    pub rhs: Value,
    /// The extents of rhs − lhs (empty for a scalar).
    pub extents: Vec<i64>,
    /// The names it references.
    pub refs: BTreeSet<String>,
    /// The names it reads: `refs` with the observed definitions' names,
    /// transitively.
    pub reads: BTreeSet<String>,
}

/// Whether flattened equation `lhs` is an algebraic (implicit) equation:
/// neither a state equation nor an observed's definition.
pub(crate) fn is_implicit(info: &ModelInfo, lhs: &Expr) -> bool {
    if differentiated(lhs).is_some() {
        return false;
    }
    !defined_observed(lhs).is_some_and(|o| info.flat.observed_variables.contains_key(o))
}

/// The solved unknowns (§4): the algebraic unknowns some algebraic equation
/// reads, directly or through observeds.
pub fn solved_unknowns(info: &ModelInfo) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for eq in &info.flat.equations {
        if !is_implicit(info, &eq.lhs) {
            continue;
        }
        let mut names = info.names_in(&eq.lhs);
        names.extend(info.names_in(&eq.rhs));
        for n in info.close_over_observeds(&names) {
            if info.flat.algebraic_variables.contains_key(&n) {
                out.insert(n);
            }
        }
    }
    out
}

fn as_int(v: &Value) -> Option<i64> {
    v.as_i64().filter(|_| v.is_i64() || v.is_u64())
}

fn range_size(info: &ModelInfo, r: &Value) -> Result<i64> {
    if let Some(from) = r.get("from").and_then(Value::as_str) {
        return Ok(info.index_sets[from]);
    }
    if let Some([lo, hi]) = r.as_array().map(Vec::as_slice) {
        if let (Some(lo), Some(hi)) = (as_int(lo), as_int(hi)) {
            return Ok(hi - lo + 1);
        }
    }
    Err(PlanError::Internal(format!(
        "a faq range {r} the planner does not read"
    )))
}

/// The extents of an expression side (§5.9.1): empty for a scalar.
fn side_extents(info: &ModelInfo, e: &Value) -> Result<Vec<i64>> {
    match e {
        Value::String(n) => Ok(var_extents(info, n)),
        Value::Object(m) => {
            let op = m.get("op").and_then(Value::as_str).unwrap_or_default();
            match op {
                "faq" => {
                    let mut out = Vec::new();
                    for o in m
                        .get("output_idx")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        if let Some(o) = o.as_str() {
                            out.push(range_size(info, &m["ranges"][o])?);
                        }
                    }
                    Ok(out)
                }
                "index" => Ok(vec![]),
                "makearray" => Ok(m["regions"][0]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|r| r[1].as_i64().unwrap_or(0) - r[0].as_i64().unwrap_or(0) + 1)
                    .collect()),
                _ => {
                    for a in m
                        .get("args")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        let x = side_extents(info, a)?;
                        if !x.is_empty() {
                            return Ok(x);
                        }
                    }
                    Ok(vec![])
                }
            }
        }
        _ => Ok(vec![]),
    }
}

/// The extents of variable `x` (empty for a scalar or a name with no shape).
pub fn var_extents(info: &ModelInfo, x: &str) -> Vec<i64> {
    let shape = info
        .shapes
        .get(x)
        .cloned()
        .or_else(|| info.flat.parameters.get(x).and_then(|v| v.shape.clone()))
        .or_else(|| {
            info.flat
                .observed_variables
                .get(x)
                .and_then(|v| v.shape.clone())
        })
        .unwrap_or_default();
    shape.iter().map(|s| info.index_sets[s]).collect()
}

/// The algebraic equations of the model (§5.9.1), in flattened equation order.
pub fn residuals(info: &ModelInfo) -> Result<Vec<Residual>> {
    let flat = &info.flat;
    let mut out = Vec::new();
    let mut count: BTreeMap<String, usize> = BTreeMap::new();
    for (i, eq) in flat.equations.iter().enumerate() {
        if !is_implicit(info, &eq.lhs) {
            continue;
        }
        let origin = flat
            .equation_contributions
            .get(i)
            .and_then(|c| c.first())
            .and_then(|c| c.origins.first())
            .ok_or_else(|| {
                refuse(
                    codes::TERM_ORIGIN_UNKNOWN,
                    "/model",
                    format!(
                        "algebraic equation {} of the flattened model has no origin",
                        i + 1
                    ),
                )
            })?;
        let (prefix, component) = match origin {
            TermOrigin::Component { component } => (component.clone(), Some(component.clone())),
            TermOrigin::Coupling { coupling } => (format!("coupling[{coupling}]"), None),
        };
        let j = {
            let c = count.entry(prefix.clone()).or_default();
            *c += 1;
            *c
        };
        let mut refs = info.names_in(&eq.lhs);
        refs.extend(info.names_in(&eq.rhs));
        let owner = component.or_else(|| {
            let r: BTreeSet<&str> = refs.iter().map(|n| crate::terms::component_of(n)).collect();
            (r.len() == 1).then(|| r.into_iter().next().unwrap_or_default().to_string())
        });
        let lhs = serde_json::to_value(&eq.lhs).unwrap_or(Value::Null);
        let rhs = serde_json::to_value(&eq.rhs).unwrap_or(Value::Null);
        let mut extents = side_extents(info, &rhs)?;
        if extents.is_empty() {
            extents = side_extents(info, &lhs)?;
        }
        out.push(Residual {
            id: format!("{prefix}.residual[{j}]"),
            origin: prefix,
            owner,
            equation: i,
            lhs,
            rhs,
            extents,
            reads: info.close_over_observeds(&refs),
            refs,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The residual written cell by cell (§6.4)

fn cell_names(d: usize) -> Vec<String> {
    (1..=d).map(|k| format!("_r{k}")).collect()
}

fn mentions(v: &Value, n: &str) -> bool {
    match v {
        Value::String(s) => s == n,
        Value::Array(a) => a.iter().any(|x| mentions(x, n)),
        Value::Object(m) => m.keys().any(|k| k == n) || m.values().any(|x| mentions(x, n)),
        _ => false,
    }
}

/// Rename the index names `ren` in a serialized expression; a nested `faq`
/// binding one of them shadows it.
fn rename(x: &Value, ren: &BTreeMap<String, String>) -> Value {
    if ren.is_empty() {
        return x.clone();
    }
    match x {
        Value::String(s) => Value::String(ren.get(s).cloned().unwrap_or_else(|| s.clone())),
        Value::Array(a) => Value::Array(a.iter().map(|v| rename(v, ren)).collect()),
        Value::Object(m) => {
            let mut ren = ren.clone();
            if m.get("op").and_then(Value::as_str) == Some("faq") {
                for k in m
                    .get("ranges")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flat_map(|r| r.keys())
                {
                    ren.remove(k);
                }
                for o in m
                    .get("output_idx")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if let Some(o) = o.as_str() {
                        ren.remove(o);
                    }
                }
            }
            let mut out = Map::new();
            for (k, v) in m {
                let keep = matches!(k.as_str(), "op" | "ranges" | "output_idx" | "units");
                out.insert(k.clone(), if keep { v.clone() } else { rename(v, &ren) });
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// The right-hand side of the state equation of the unknown paired with
/// residual `r`, of shape (index-set names) `shape` (§6.4).
pub fn residual_rhs(info: &ModelInfo, r: &Residual, shape: &[String], at: &str) -> Result<Value> {
    if shape.is_empty() {
        return Ok(json!({"op": "-", "args": [r.rhs, r.lhs]}));
    }
    let names = cell_names(shape.len());
    let cell = |side: &Value| -> Result<Value> {
        if names.iter().any(|n| mentions(side, n)) {
            return Err(refuse(
                codes::UNSUPPORTED_SOLVE_PAIRING,
                at,
                format!("residual {} already uses an index name the cell-by-cell form binds (spec/plan.md §6.4)", r.id),
            ));
        }
        match side {
            Value::Number(_) => return Ok(side.clone()),
            Value::String(n) => {
                if var_extents(info, n).is_empty() {
                    return Ok(side.clone());
                }
                let mut args = vec![json!(n)];
                args.extend(names.iter().map(|x| json!(x)));
                return Ok(json!({"op": "index", "args": args}));
            }
            _ => {}
        }
        if side.get("op").and_then(Value::as_str) == Some("faq") {
            let o: Vec<&Value> = side["output_idx"]
                .as_array()
                .into_iter()
                .flatten()
                .collect();
            if o.len() != names.len() || o.iter().any(|x| !x.is_string()) {
                return Err(refuse(
                    codes::UNSUPPORTED_SOLVE_PAIRING,
                    at,
                    format!("residual {}: a faq side whose output indices are not one name per dimension of its unknown (spec/plan.md §6.4)", r.id),
                ));
            }
            let ren: BTreeMap<String, String> = o
                .iter()
                .zip(&names)
                .map(|(a, b)| (a.as_str().unwrap_or_default().to_string(), b.clone()))
                .collect();
            let body = rename(&side["expr"], &ren);
            let rest: Map<String, Value> = side["ranges"]
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(k, _)| !ren.contains_key(*k))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            if rest.is_empty() {
                return Ok(body);
            }
            if side.get("filter").is_some() {
                return Err(refuse(
                    codes::UNSUPPORTED_SOLVE_PAIRING,
                    at,
                    format!(
                        "residual {}: a filtered reducing faq side (spec/plan.md §6.4)",
                        r.id
                    ),
                ));
            }
            return Ok(
                json!({"op": "faq", "args": [], "output_idx": [], "ranges": rest, "expr": body}),
            );
        }
        if side_extents(info, side)?.is_empty() {
            return Ok(side.clone());
        }
        Err(refuse(
            codes::UNSUPPORTED_SOLVE_PAIRING,
            at,
            format!("residual {} has an array-valued side that is neither a name nor a faq; the planner does not read it at a cell (spec/plan.md §6.4)", r.id),
        ))
    };
    let ranges: Map<String, Value> = names
        .iter()
        .zip(shape)
        .map(|(n, s)| (n.clone(), json!({"from": s})))
        .collect();
    Ok(json!({
        "op": "faq", "args": [], "output_idx": names, "ranges": ranges,
        "expr": {"op": "-", "args": [cell(&r.rhs)?, cell(&r.lhs)?]},
    }))
}

// ---------------------------------------------------------------------------
// Solving nodes (§5.9.2) and the schedule's algebraic checks (rules 18, 20)

/// The stiffly accurate methods a DAE may use (spec/run-config.md §4.3).
pub const DAE_METHODS: [&str; 6] = [
    "Rodas3", "Rodas4", "Rodas5P", "TRBDF2", "Kvaerno3", "Kvaerno4",
];

pub fn is_algebraic(ops: &BTreeMap<String, Operator>, o: &str) -> bool {
    ops.get(o).is_some_and(|op| !op.residuals.is_empty())
}

/// Whether `n` is a solving node: a `solve` node, or a `coupled` node naming
/// an algebraic operator.
pub fn is_solving(n: &Node, ops: &BTreeMap<String, Operator>) -> bool {
    match &n.kind {
        Kind::Solve => true,
        Kind::Leaf {
            ops: names,
            coupled: true,
        } => names.iter().any(|o| is_algebraic(ops, o)),
        _ => false,
    }
}

/// The operator a `solve` node names.
pub fn solve_op(n: &Node) -> String {
    n.value
        .get("solve")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// The algebraic operators a solving node names, in its order.
pub fn node_algebraic_ops(n: &Node, ops: &BTreeMap<String, Operator>) -> Vec<String> {
    match &n.kind {
        Kind::Solve => vec![solve_op(n)],
        Kind::Leaf { ops: names, .. } => names
            .iter()
            .filter(|o| is_algebraic(ops, o))
            .cloned()
            .collect(),
        _ => vec![],
    }
}

/// A `solve` node's `unknowns` as written.
fn written_unknowns(n: &Node) -> Vec<String> {
    n.value
        .get("unknowns")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

/// A solving node's unknowns (§5.9.2), in code-point order.
pub fn node_unknowns(n: &Node, ops: &BTreeMap<String, Operator>, info: &ModelInfo) -> Vec<String> {
    if matches!(n.kind, Kind::Solve) {
        let mut u = written_unknowns(n);
        u.sort();
        return u;
    }
    let mut out = BTreeSet::new();
    for o in node_algebraic_ops(n, ops) {
        for r in &ops[&o].residuals {
            out.extend(r.reads.iter().filter(|z| info.solved.contains(*z)).cloned());
        }
    }
    out.into_iter().collect()
}

/// The method objects of a solving node with their keys.
fn node_methods(n: &Node) -> Vec<(&Value, &'static str)> {
    match &n.kind {
        Kind::Solve => n
            .value
            .get("method")
            .map(|m| vec![(m, "method")])
            .unwrap_or_default(),
        Kind::Leaf { coupled: true, .. } => n
            .value
            .get("initialize")
            .map(|m| vec![(m, "initialize")])
            .unwrap_or_default(),
        _ => vec![],
    }
}

/// The state-free observeds that bound the unknowns of `op` (D125), among
/// its frozen observeds: what its `frozen_vjp` document is for (§6.6).
pub fn bound_observeds(info: &ModelInfo, op: &Operator) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for z in &op.writes {
        let Some(v) = info.flat.state_variables.get(z) else {
            continue;
        };
        for b in [bound_name(&v.lb), bound_name(&v.ub)].into_iter().flatten() {
            if op.frozen.contains(&b) && !out.contains(&b) {
                out.push(b);
            }
        }
    }
    out
}

pub fn is_bounded(info: &ModelInfo, z: &str) -> bool {
    let v = &info.flat.state_variables[z];
    v.lb.is_some() || v.ub.is_some()
}

/// The name a bound refers to, when it is a reference.
fn bound_name(b: &Option<earthsci_ast::VariableBound>) -> Option<String> {
    match b {
        Some(earthsci_ast::VariableBound::Reference(s)) => Some(s.clone()),
        _ => None,
    }
}

fn need_observed(info: &ModelInfo, name: &str, at: String, what: &str) -> Result<()> {
    if !info.is_name(name) {
        return Err(refuse(
            codes::NAME_UNRESOLVED,
            at,
            format!("{what} {name} is not a name of the flattened model"),
        ));
    }
    if !info.is_observed(name) {
        return Err(refuse(
            codes::NAME_WRONG_KIND,
            at,
            format!("{what} {name} is not an observed"),
        ));
    }
    Ok(())
}

/// Rule 19 in spec/plan.md §7.1's order, then rule 2 on the names a solve
/// method gives and rule 18's checks that need no derivative.
pub fn check_schedule(
    root: &Node,
    ops: &BTreeMap<String, Operator>,
    info: &ModelInfo,
    has_adjoint: bool,
    rc: &crate::runconfig::RunConfig,
    maps: &BTreeMap<String, Value>,
) -> Result<()> {
    let nodes = root.preorder();
    for n in &nodes {
        match &n.kind {
            Kind::Solve => {
                let o = solve_op(n);
                if !is_algebraic(ops, &o) {
                    return Err(refuse(
                        codes::OPERATOR_KIND_MISMATCH,
                        n.key_ptr("solve"),
                        format!("solve node {} names operator {o}, which holds right-hand-side terms, not algebraic equations", n.id()),
                    ));
                }
            }
            Kind::Leaf {
                ops: names,
                coupled: false,
            } => {
                for (i, o) in names.iter().enumerate() {
                    if is_algebraic(ops, o) {
                        return Err(refuse(
                            codes::OPERATOR_KIND_MISMATCH,
                            n.op_ptr(i),
                            format!("leaf {} names algebraic operator {o}; a solve node or a coupled node advances it", n.id()),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    // §5.9.8 (D200): the operators' `mapped` lists.
    let mapped = check_mapped(&nodes, ops, info, rc, maps)?;
    for n in &nodes {
        if !matches!(n.kind, Kind::Solve) {
            continue;
        }
        for (i, z) in written_unknowns(n).iter().enumerate() {
            let at = ptr(&n.key_ptr("unknowns"), i);
            if !info.is_name(z) {
                return Err(refuse(
                    codes::NAME_UNRESOLVED,
                    at,
                    format!("solve unknown {z} is not a name of the flattened model"),
                ));
            }
            if !info.solved.contains(z) {
                return Err(refuse(
                    codes::NAME_WRONG_KIND,
                    at,
                    format!(
                        "solve unknown {z} is not an algebraic unknown an algebraic equation reads"
                    ),
                ));
            }
        }
    }
    // An unknown a `mapped` lists is provided by maps (D200).
    let mut solver: BTreeMap<String, String> = mapped
        .iter()
        .map(|(z, o)| (z.clone(), format!("the mapped list of operator {o}")))
        .collect();
    // D201: the first `solve` node of each operator; a later one re-solves
    // the same unknowns.
    let mut first_solve: BTreeMap<String, &Node> = BTreeMap::new();
    for n in &nodes {
        if !is_solving(n, ops) {
            continue;
        }
        if matches!(n.kind, Kind::Solve) {
            let o = solve_op(n);
            if let Some(f) = first_solve.get(&o) {
                if node_unknowns(f, ops, info) != node_unknowns(n, ops, info) {
                    return Err(refuse(
                        codes::SOLVE_NODES_INCONSISTENT,
                        n.key_ptr("unknowns"),
                        format!(
                            "solve node {} lists other unknowns of operator {o} than solve node {} does; every solve node of an operator solves the same unknowns (D201)",
                            n.id(),
                            f.id()
                        ),
                    ));
                }
                continue;
            }
            first_solve.insert(o, n);
        }
        for z in node_unknowns(n, ops, info) {
            if let Some(first) = solver.get(&z) {
                return Err(refuse(
                    codes::ALGEBRAIC_UNKNOWN_SOLVED_TWICE,
                    n.pointer.clone(),
                    format!(
                        "algebraic unknown {z} is solved by {first} and by node {}",
                        n.id()
                    ),
                ));
            }
            solver.insert(z, format!("node {}", n.id()));
        }
    }
    if let Some(z) = info.solved.iter().find(|z| !solver.contains_key(*z)) {
        return Err(refuse(
            codes::ALGEBRAIC_UNKNOWN_UNSOLVED,
            "/model",
            format!("algebraic unknown {z} is read by an algebraic equation, and no solve or coupled node solves it"),
        ));
    }
    // §5.9.9 (D207): the operators' `seeded` lists.
    check_seeded(&nodes, &first_solve, ops, info, rc, maps)?;
    for n in &nodes {
        if !(matches!(n.kind, Kind::Leaf { coupled: true, .. }) && is_solving(n, ops)) {
            continue;
        }
        let alg = n.value.get("alg").and_then(Value::as_str).unwrap_or("auto");
        if alg != "auto" && !DAE_METHODS.contains(&alg) {
            return Err(refuse(
                codes::DAE_METHOD_INVALID,
                n.key_ptr("alg"),
                format!("coupled node {} holds algebraic operators, an index-1 DAE, and {alg} is not one of the stiffly accurate methods {}", n.id(), DAE_METHODS.join(", ")),
            ));
        }
        if n.value.contains_key("imex") {
            return Err(refuse(
                codes::DAE_METHOD_INVALID,
                n.key_ptr("imex"),
                format!(
                    "coupled node {} is an index-1 DAE; imex is not specified for it",
                    n.id()
                ),
            ));
        }
        if let Some(z) = node_unknowns(n, ops, info)
            .iter()
            .find(|z| is_bounded(info, z))
        {
            return Err(refuse(
                codes::UNSUPPORTED_DAE_BOUNDS,
                n.pointer.clone(),
                format!("coupled node {} is an index-1 DAE with the bounded unknown {z}; a complementarity DAE is not specified", n.id()),
            ));
        }
        check_dae_initialize(n, ops)?;
    }
    for n in &nodes {
        for (meth, key) in node_methods(n) {
            if meth.get("linesearch").and_then(Value::as_str) == Some("strong_wolfe") {
                return Err(refuse(
                    codes::UNSUPPORTED_SOLVE_OPTION,
                    ptr(&n.key_ptr(key), "linesearch"),
                    "linesearch strong_wolfe is not specified in v1 (spec/methods.md §15.6)",
                ));
            }
            if meth.get("anderson").and_then(Value::as_i64).unwrap_or(0) > 0 {
                return Err(refuse(
                    codes::UNSUPPORTED_SOLVE_OPTION,
                    ptr(&n.key_ptr(key), "anderson"),
                    "Anderson acceleration is not specified in v1 (spec/methods.md §15.6)",
                ));
            }
        }
    }
    for n in &nodes {
        // The names the node's residuals read: a frozen observed must be
        // among them; a rel_change observed need only be an observed
        // (spec/plan.md §6.5).
        let rd: BTreeSet<&String> = node_algebraic_ops(n, ops)
            .iter()
            .filter_map(|o| ops.get(o))
            .flat_map(|op| op.residuals.iter().flat_map(|r| r.reads.iter()))
            .collect();
        let frozen_name = |o: &str, at: String, what: &str| -> Result<()> {
            need_observed(info, o, at.clone(), what)?;
            if !rd.contains(&o.to_string()) {
                return Err(refuse(
                    codes::NAME_WRONG_KIND,
                    at,
                    format!(
                        "{what} {o} is not read by the residuals of node {} (spec/plan.md §6.5)",
                        n.id()
                    ),
                ));
            }
            Ok(())
        };
        for (meth, key) in node_methods(n) {
            if let Some(fr) = meth
                .get("picard")
                .and_then(|p| p.get("freeze"))
                .and_then(Value::as_array)
            {
                for (i, o) in fr.iter().enumerate() {
                    let at = ptr(&ptr(&ptr(&n.key_ptr(key), "picard"), "freeze"), i);
                    frozen_name(o.as_str().unwrap_or_default(), at, "frozen observed")?;
                }
            }
            // underrelax_frozen names picard.freeze observeds of a picard
            // node (D139).
            for (i, a) in meth
                .get("recover")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .enumerate()
            {
                let Some(uf) = a.get("underrelax_frozen").and_then(Value::as_object) else {
                    continue;
                };
                let at = ptr(
                    &ptr(&ptr(&n.key_ptr(key), "recover"), i),
                    "underrelax_frozen",
                );
                let Some(fr) = meth
                    .get("picard")
                    .and_then(|p| p.get("freeze"))
                    .and_then(Value::as_array)
                else {
                    return Err(refuse(
                        codes::UNSUPPORTED_SOLVE_OPTION,
                        at,
                        format!(
                            "underrelax_frozen under-relaxes picard's frozen observeds; node {} has no picard method (D139)",
                            n.id()
                        ),
                    ));
                };
                let mut names: Vec<&String> = uf.keys().collect();
                names.sort();
                for o in names {
                    if !fr.iter().any(|x| x.as_str() == Some(o.as_str())) {
                        return Err(refuse(
                            codes::NAME_WRONG_KIND,
                            ptr(&at, o),
                            format!(
                                "underrelax_frozen {o} is not one of picard.freeze of node {} (D139)",
                                n.id()
                            ),
                        ));
                    }
                }
            }
            // Scale keys are unknowns of the node; values parameters or
            // observeds (D125).
            if let Some(sc) = meth.get("scale").and_then(Value::as_object) {
                let zs = node_unknowns(n, ops, info);
                let mut keys: Vec<&String> = sc.keys().collect();
                keys.sort();
                for z in keys {
                    let at = ptr(&ptr(&n.key_ptr(key), "scale"), z);
                    if !info.is_name(z) {
                        return Err(refuse(
                            codes::NAME_UNRESOLVED,
                            at,
                            format!("scale key {z} is not a name of the flattened model"),
                        ));
                    }
                    if !zs.contains(z) {
                        return Err(refuse(
                            codes::NAME_WRONG_KIND,
                            at,
                            format!("scale key {z} is not an unknown of node {}", n.id()),
                        ));
                    }
                    let Some(v) = sc[z].as_str() else { continue };
                    if !info.is_name(v) {
                        return Err(refuse(
                            codes::NAME_UNRESOLVED,
                            at,
                            format!("the scale {v} of {z} is not a name of the flattened model"),
                        ));
                    }
                    if !(info.is_parameter(v) || info.is_observed(v)) || info.is_state(v) {
                        return Err(refuse(
                            codes::NAME_WRONG_KIND,
                            at,
                            format!("the scale {v} of {z} is not a parameter or an observed"),
                        ));
                    }
                }
            }
            if let Some(o) = meth
                .get("converged")
                .and_then(|c| c.get("rel_change"))
                .and_then(Value::as_str)
            {
                let at = ptr(&ptr(&n.key_ptr(key), "converged"), "rel_change");
                need_observed(info, o, at, "rel_change observed")?;
                // An l1_by norm names an index set of the observed (D137).
                if let Some(x) = meth["converged"]
                    .get("norm")
                    .and_then(|v| v.get("l1_by"))
                    .and_then(Value::as_str)
                {
                    let at = ptr(&ptr(&ptr(&n.key_ptr(key), "converged"), "norm"), "l1_by");
                    if !info.index_sets.contains_key(x) {
                        return Err(refuse(
                            codes::NAME_UNRESOLVED,
                            at,
                            format!("l1_by {x} is not an index set of the flattened model"),
                        ));
                    }
                    let sh = observed_shape(info, o);
                    if !sh.iter().any(|y| y == x) {
                        return Err(refuse(
                            codes::NAME_WRONG_KIND,
                            at,
                            format!(
                                "l1_by {x} is not an index set of the rel_change observed {o}, of shape {sh:?}"
                            ),
                        ));
                    }
                }
            }
        }
    }
    for n in &nodes {
        if !matches!(n.kind, Kind::Solve) {
            continue;
        }
        let zs = node_unknowns(n, ops, info);
        if !zs.iter().any(|z| is_bounded(info, z)) {
            continue;
        }
        if n.value
            .get("method")
            .and_then(|m| m.get("converged"))
            .and_then(|c| c.get("rel_change"))
            .is_some()
        {
            return Err(refuse(
                codes::SOLVE_BOUNDS_INVALID,
                ptr(&ptr(&n.key_ptr("method"), "converged"), "rel_change"),
                format!("solve node {} has a bounded unknown, which converges on its reformulated residual only (spec/run-config.md §4.10)", n.id()),
            ));
        }
        for (i, z) in written_unknowns(n).iter().enumerate() {
            let v = &info.flat.state_variables[z];
            for b in [bound_name(&v.lb), bound_name(&v.ub)].into_iter().flatten() {
                let reads = info.close_over_observeds(&[b.clone()].into());
                if reads.iter().any(|y| zs.contains(y)) {
                    return Err(refuse(
                        codes::SOLVE_BOUNDS_INVALID,
                        ptr(&n.key_ptr("unknowns"), i),
                        format!("the bound {b} of {z} is, or depends on, an unknown of solve node {}, so it would move during the solve", n.id()),
                    ));
                }
            }
        }
    }
    // §5.9.7 (D125, D171): a bound is a number, a parameter or an observed;
    // an observed that reads states (none of the node's unknowns, rule 18
    // above) is evaluated at the frozen state, and refused under `adjoint`,
    // whose reverse pass sends a bound's cotangent to the parameters only.
    for n in &nodes {
        if !matches!(n.kind, Kind::Solve) {
            continue;
        }
        for (i, z) in written_unknowns(n).iter().enumerate() {
            let v = &info.flat.state_variables[z];
            for b in [bound_name(&v.lb), bound_name(&v.ub)].into_iter().flatten() {
                if state_free(info, &b) {
                    continue;
                }
                if !info.is_observed(&b) {
                    return Err(refuse(
                        codes::UNSUPPORTED_BOUND_REFERENCE,
                        ptr(&n.key_ptr("unknowns"), i),
                        format!("the bound {b} of {z} is a state; a bound names a number, a parameter or an observed (spec/plan.md §5.9.7)"),
                    ));
                }
                if has_adjoint {
                    return Err(refuse(
                        codes::UNSUPPORTED_BOUND_REFERENCE,
                        ptr(&n.key_ptr("unknowns"), i),
                        format!("the bound {b} of {z} depends on a state, and the run has an adjoint; the derivative of a bound with respect to the state is a later addition (spec/plan.md §5.9.7, D171)"),
                    ));
                }
            }
        }
    }
    // Rule 18 (D125, D169): a scale names a parameter or an observed that
    // depends on no unknown of its solve node (a `solve` node's scale may
    // read the frozen states), scalar or of the unknown's shape.
    for n in &nodes {
        let zs = if matches!(n.kind, Kind::Solve) {
            node_unknowns(n, ops, info)
        } else {
            Default::default()
        };
        for (meth, key) in node_methods(n) {
            let Some(sc) = meth.get("scale").and_then(Value::as_object) else {
                continue;
            };
            let mut keys: Vec<&String> = sc.keys().collect();
            keys.sort();
            for z in keys {
                let Some(v) = sc[z].as_str() else { continue };
                let at = ptr(&ptr(&n.key_ptr(key), "scale"), z);
                if info.is_observed(v) {
                    let reads = info.close_over_observeds(&[v.to_string()].into());
                    let moving = if matches!(n.kind, Kind::Solve) {
                        reads.iter().any(|y| zs.contains(y))
                    } else {
                        reads.iter().any(|y| info.is_state(y))
                    };
                    if moving {
                        return Err(refuse(
                            codes::SOLVE_SCALE_INVALID,
                            at,
                            format!("the scale {v} of {z} is an observed that depends on an unknown of node {}; a scale is evaluated once per invocation, from the frozen state (spec/run-config.md §4.10)", n.id()),
                        ));
                    }
                }
                let sh = if info.is_observed(v) {
                    observed_shape(info, v)
                } else {
                    info.array_shapes.get(v).cloned().unwrap_or_default()
                };
                if !sh.is_empty() && Some(&sh) != info.shapes.get(z.as_str()) {
                    return Err(refuse(
                        codes::SOLVE_SCALE_INVALID,
                        at,
                        format!(
                            "the scale {v} of {z} has the shape {sh:?}, neither scalar nor {z}'s"
                        ),
                    ));
                }
            }
        }
    }
    // Rule 18 (D310): `newton.chord: "subcycle"` keeps the Jacobian for an
    // invocation of the subcycle around the solve node, so there must be one.
    for n in &nodes {
        for (meth, key) in node_methods(n) {
            let at = n.key_ptr(key);
            let recover = meth.get("recover").and_then(Value::as_array);
            let steps = recover.into_iter().flatten().enumerate().map(|(i, r)| {
                let at = ptr(&ptr(&ptr(&at, "recover"), i), "method");
                (&r["method"], at, false)
            });
            let own = matches!(n.kind, Kind::Solve) && at.contains("/subcycle/");
            for (m, at, allowed) in std::iter::once((meth, at.clone(), own)).chain(steps) {
                if !allowed && m["newton"]["chord"] == "subcycle" {
                    return Err(refuse(
                        codes::SOLVE_CHORD_INVALID,
                        ptr(&ptr(&at, "newton"), "chord"),
                        format!("newton.chord \"subcycle\" of node {} is not in the method of a solve node inside a subcycle; it keeps the Jacobian for one invocation of that subcycle (spec/run-config.md §4.10)", n.id()),
                    ));
                }
            }
        }
    }
    check_relax(&nodes, ops, info, has_adjoint)?;
    // The solve nodes of one operator share their frozen observeds (D201),
    // apart from each node's last_pass observeds (D221, §6.5).
    let mut first: BTreeMap<String, (&Node, Vec<String>, usize)> = BTreeMap::new();
    for n in &nodes {
        if !matches!(n.kind, Kind::Solve) {
            continue;
        }
        let o = solve_op(n);
        let (frozen, nfreeze) = node_frozen_shared(n, info);
        match first.get(&o) {
            Some((f, ff, fk)) if *ff != frozen || *fk != nfreeze => {
                return Err(refuse(
                    codes::SOLVE_NODES_INCONSISTENT,
                    n.key_ptr("method"),
                    format!(
                        "solve node {}'s method names the frozen observeds {frozen:?} of operator {o}, and solve node {}'s names {ff:?}; every solve node of an operator names the same ones (picard freeze, rel_change, scale, bounds, relax), since its frozen documents serve them all (D201)",
                        n.id(),
                        f.id()
                    ),
                ));
            }
            Some(_) => {}
            None => {
                first.insert(o, (n, frozen, nfreeze));
            }
        }
    }
    Ok(())
}

/// The parts of a `relax` method that name observeds (spec/methods.md §15.9,
/// D173), in the frozen documents' order.
pub const RELAX_PARTS: [&str; 4] = ["capacity", "measure", "snap", "stop"];

/// Rules 2, 16 and 18 on `relax` (D173): its maps take unknowns of its solve
/// node to observeds, scalar or of the unknown's shape, and `capacity` names
/// every unknown; `relax` is a solve node's method, takes no `scale`,
/// `step_scope` or `converged.rel_change`, and no `adjoint`; `on_maxiter`
/// `accept` is relax's alone.
fn check_relax(
    nodes: &[&Node],
    ops: &BTreeMap<String, Operator>,
    info: &ModelInfo,
    has_adjoint: bool,
) -> Result<()> {
    for n in nodes {
        for (meth, key) in node_methods(n) {
            let at_m = n.key_ptr(key);
            let relax = meth.get("relax");
            if meth.get("on_maxiter").and_then(Value::as_str) == Some("accept") && relax.is_none() {
                return Err(refuse(
                    codes::SOLVE_RELAX_INVALID,
                    ptr(&at_m, "on_maxiter"),
                    format!("on_maxiter accept keeps an unconverged iterate, which only a relax method allows; node {} (spec/methods.md §15.9, D173)", n.id()),
                ));
            }
            let Some(rx) = relax else { continue };
            let at_r = ptr(&at_m, "relax");
            if !matches!(n.kind, Kind::Solve) {
                return Err(refuse(
                    codes::SOLVE_RELAX_INVALID,
                    at_r,
                    format!("relax is a solve node's method; node {} is a coupled node's initialize (spec/methods.md §15.9, D173)", n.id()),
                ));
            }
            for k in ["scale", "step_scope"] {
                if meth.get(k).is_some() {
                    return Err(refuse(
                        codes::SOLVE_RELAX_INVALID,
                        ptr(&at_m, k),
                        format!("relax takes no {k}; its steps are fractions of its capacity (spec/methods.md §15.9, D173)"),
                    ));
                }
            }
            if meth
                .get("converged")
                .and_then(|c| c.get("rel_change"))
                .is_some()
            {
                return Err(refuse(
                    codes::SOLVE_RELAX_INVALID,
                    ptr(&ptr(&at_m, "converged"), "rel_change"),
                    "relax converges on its measure, converged.residual (spec/methods.md §15.9, D173)",
                ));
            }
            let zs = node_unknowns(n, ops, info);
            for part in RELAX_PARTS {
                let Some(mp) = rx.get(part).and_then(Value::as_object) else {
                    continue;
                };
                let mut keys: Vec<&String> = mp.keys().collect();
                keys.sort();
                for z in keys {
                    let at = ptr(&ptr(&at_r, part), z);
                    if !info.is_name(z) {
                        return Err(refuse(
                            codes::NAME_UNRESOLVED,
                            at,
                            format!("relax {part} key {z} is not a name of the flattened model"),
                        ));
                    }
                    if !zs.contains(z) {
                        return Err(refuse(
                            codes::NAME_WRONG_KIND,
                            at,
                            format!("relax {part} key {z} is not an unknown of node {}", n.id()),
                        ));
                    }
                    let v = mp[z].as_str().unwrap_or_default();
                    need_observed(info, v, at.clone(), &format!("the relax {part} of {z}"))?;
                    let sh = observed_shape(info, v);
                    if !sh.is_empty() && Some(&sh) != info.shapes.get(z.as_str()) {
                        return Err(refuse(
                            codes::SOLVE_RELAX_INVALID,
                            at,
                            format!("the relax {part} {v} of {z} has the shape {sh:?}, neither scalar nor {z}'s"),
                        ));
                    }
                }
            }
            // D221: last_pass takes states that are no algebraic unknown to
            // observeds of the same shape.
            if let Some(mp) = rx.get("last_pass").and_then(Value::as_object) {
                let mut keys: Vec<&String> = mp.keys().collect();
                keys.sort();
                for y in keys {
                    let at = ptr(&ptr(&at_r, "last_pass"), y);
                    if !info.is_name(y) {
                        return Err(refuse(
                            codes::NAME_UNRESOLVED,
                            at,
                            format!("relax last_pass key {y} is not a name of the flattened model"),
                        ));
                    }
                    if !info.is_state(y) || info.solved.contains(y.as_str()) {
                        return Err(refuse(
                            codes::NAME_WRONG_KIND,
                            at,
                            format!("relax last_pass key {y} of node {} is not a state that no solve has as an unknown (spec/methods.md §15.9, D221)", n.id()),
                        ));
                    }
                    let v = mp[y].as_str().unwrap_or_default();
                    need_observed(info, v, at.clone(), &format!("the relax last_pass of {y}"))?;
                    let sh = observed_shape(info, v);
                    let want = info.shapes.get(y.as_str()).cloned().unwrap_or_default();
                    if sh != want {
                        return Err(refuse(
                            codes::SOLVE_RELAX_INVALID,
                            at,
                            format!("the relax last_pass {v} of {y} has the shape {sh:?}, not {y}'s {want:?} (spec/methods.md §15.9, D221)"),
                        ));
                    }
                }
            }
            let mut sorted: Vec<&String> = zs.iter().collect();
            sorted.sort();
            // D174: the groups' index sets, each in every unknown's shape.
            if let Some(g) = rx.get("group").and_then(Value::as_array) {
                let mut seen = BTreeSet::new();
                for (i, x) in g.iter().enumerate() {
                    let at = ptr(&ptr(&at_r, "group"), i);
                    let x = x.as_str().unwrap_or_default();
                    if !info.index_sets.contains_key(x) {
                        return Err(refuse(
                            codes::NAME_UNRESOLVED,
                            at,
                            format!("relax group {x} is not an index set of the model"),
                        ));
                    }
                    if !seen.insert(x) {
                        return Err(refuse(
                            codes::SOLVE_RELAX_INVALID,
                            at,
                            format!("relax group names the index set {x} twice (spec/methods.md §15.9, D174)"),
                        ));
                    }
                    if let Some(z) = sorted.iter().find(|z| {
                        !info
                            .shapes
                            .get(z.as_str())
                            .is_some_and(|sh| sh.iter().any(|y| y == x))
                    }) {
                        return Err(refuse(
                            codes::SOLVE_RELAX_INVALID,
                            at,
                            format!("relax group {x} is not in the shape of the unknown {z} of node {} (spec/methods.md §15.9, D174)", n.id()),
                        ));
                    }
                }
            }
            let cap = rx.get("capacity").and_then(Value::as_object);
            if let Some(z) = sorted
                .into_iter()
                .find(|z| !cap.is_some_and(|c| c.contains_key(z.as_str())))
            {
                return Err(refuse(
                    codes::SOLVE_RELAX_INVALID,
                    ptr(&at_r, "capacity"),
                    format!("relax capacity names no observed for the unknown {z} of node {} (spec/methods.md §15.9, D173)", n.id()),
                ));
            }
            if has_adjoint {
                return Err(refuse(
                    codes::UNSUPPORTED_RELAX_ADJOINT,
                    at_r,
                    format!("solve node {} relaxes, and the run has an adjoint; a relax iterate need not solve the residual, so the implicit-function adjoint does not apply (spec/methods.md §15.9, D173)", n.id()),
                ));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The pairing (§5.9.3–§5.9.6)

/// A solving node with its residual blocks and unknown blocks.
pub struct SolvingNode<'a> {
    pub node: &'a Node,
    pub ops: Vec<String>,
    pub residuals: Vec<Residual>,
    pub unknowns: Vec<String>,
}

/// The operators whose `mapped` lists name unknowns that map nodes provide
/// instead of a solve (spec/plan.md §5.9.8, D200), with their lists as
/// written, in code-point order of operator.
pub fn mapped_operators(rc: &crate::runconfig::RunConfig) -> BTreeMap<String, Vec<String>> {
    rc.at("/operators")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(o, d)| {
            let list = d.get("mapped")?.as_array()?;
            Some((
                o.clone(),
                list.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect(),
            ))
        })
        .collect()
}

/// §5.9.8's checks (D200), operators in code-point order; returns each
/// mapped unknown with its operator.
fn check_mapped(
    nodes: &[&Node],
    ops: &BTreeMap<String, Operator>,
    info: &ModelInfo,
    rc: &crate::runconfig::RunConfig,
    maps: &BTreeMap<String, Value>,
) -> Result<BTreeMap<String, String>> {
    let written = map_node_targets(nodes, maps);
    let mut out: BTreeMap<String, String> = BTreeMap::new();
    for (o, list) in mapped_operators(rc) {
        let at = ptr(&ptr("/operators", &o), "mapped");
        if !is_algebraic(ops, &o) {
            return Err(refuse(
                codes::MAPPED_UNKNOWN_INVALID,
                at,
                format!("operator {o} holds no algebraic equations; only an algebraic operator's unknowns can be mapped"),
            ));
        }
        for n in nodes {
            let named = match &n.kind {
                Kind::Solve => (solve_op(n) == o).then(|| n.key_ptr("solve")),
                Kind::Leaf {
                    ops: names,
                    coupled: true,
                } => names.iter().position(|x| *x == o).map(|i| n.op_ptr(i)),
                _ => None,
            };
            if let Some(p) = named {
                return Err(refuse(
                    codes::MAPPED_UNKNOWN_INVALID,
                    p,
                    format!(
                        "node {} solves operator {o}, whose unknowns the run config maps (D200)",
                        n.id()
                    ),
                ));
            }
        }
        let reads: BTreeSet<&String> = ops[&o]
            .residuals
            .iter()
            .flat_map(|r| r.reads.iter())
            .collect();
        for (i, z) in list.iter().enumerate() {
            let at = ptr(&at, i);
            if !info.is_name(z) {
                return Err(refuse(
                    codes::NAME_UNRESOLVED,
                    at,
                    format!("mapped unknown {z} is not a name of the flattened model"),
                ));
            }
            if !info.solved.contains(z) {
                return Err(refuse(
                    codes::NAME_WRONG_KIND,
                    at,
                    format!("mapped unknown {z} is not an algebraic unknown an algebraic equation reads"),
                ));
            }
            let why = if !reads.contains(z) {
                Some(format!("the residuals of operator {o} do not read {z}"))
            } else if let Some(first) = out.get(z) {
                Some(format!("{z} is already mapped by operator {first}"))
            } else if !written.contains(z) {
                Some(format!("no map node of the schedule writes {z}"))
            } else {
                None
            };
            if let Some(why) = why {
                return Err(refuse(codes::MAPPED_UNKNOWN_INVALID, at, why));
            }
            out.insert(z.clone(), o.clone());
        }
        let mut zs = list.clone();
        zs.sort();
        structural_test(
            info,
            &ops[&o].residuals,
            &zs,
            &format!("mapped operator {o}"),
            at,
        )?;
    }
    Ok(out)
}

/// The operators whose `seeded` lists name solved unknowns that map nodes
/// may write between their solves (spec/plan.md §5.9.9, D207), with their
/// lists as written, in code-point order of operator.
pub fn seeded_operators(rc: &crate::runconfig::RunConfig) -> BTreeMap<String, Vec<String>> {
    rc.at("/operators")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(o, d)| {
            let list = d.get("seeded")?.as_array()?;
            Some((
                o.clone(),
                list.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect(),
            ))
        })
        .collect()
}

/// The targets of the schedule's map nodes (a `split_explicit` node's
/// `stage_map` does not count: it writes states only).
fn map_node_targets(nodes: &[&Node], maps: &BTreeMap<String, Value>) -> BTreeSet<String> {
    nodes
        .iter()
        .filter(|n| matches!(n.kind, Kind::Map))
        .filter_map(|n| n.value.get("map").and_then(Value::as_str))
        .filter_map(|o| maps.get(o))
        .filter_map(|e| e.get("writes").and_then(Value::as_array))
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

/// §5.9.9's checks (D207), operators in code-point order: a seeded
/// operator is solved by `solve` nodes, not all of them with
/// `warm_start: initial`, and each entry is one of their unknowns, listed
/// once, that some map node writes. Then the map nodes in tree order: a
/// solve node of each operator whose seeded unknowns a map node writes runs
/// after every run of it in the same invocation ([`seed_followed`]).
fn check_seeded(
    nodes: &[&Node],
    first_solve: &BTreeMap<String, &Node>,
    ops: &BTreeMap<String, Operator>,
    info: &ModelInfo,
    rc: &crate::runconfig::RunConfig,
    maps: &BTreeMap<String, Value>,
) -> Result<()> {
    let written = map_node_targets(nodes, maps);
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    for (o, list) in seeded_operators(rc) {
        let at = ptr(&ptr("/operators", &o), "seeded");
        let Some(first) = first_solve.get(&o) else {
            return Err(refuse(
                codes::SEEDED_UNKNOWN_INVALID,
                at,
                format!("no solve node names operator {o}; only the unknowns of an operator solve nodes solve can be seeded (D207)"),
            ));
        };
        let all_initial = nodes
            .iter()
            .filter(|n| matches!(n.kind, Kind::Solve) && solve_op(n) == o)
            .all(|n| n.value.get("warm_start").and_then(Value::as_str) == Some("initial"));
        if all_initial {
            return Err(refuse(
                codes::SEEDED_UNKNOWN_INVALID,
                at,
                format!("every solve node of operator {o} has warm_start initial, so none would start from a map's seed (D207)"),
            ));
        }
        let unknowns = node_unknowns(first, ops, info);
        for (i, z) in list.iter().enumerate() {
            let at = ptr(&at, i);
            if !info.is_name(z) {
                return Err(refuse(
                    codes::NAME_UNRESOLVED,
                    at,
                    format!("seeded unknown {z} is not a name of the flattened model"),
                ));
            }
            if !info.solved.contains(z) {
                return Err(refuse(
                    codes::NAME_WRONG_KIND,
                    at,
                    format!("seeded unknown {z} is not an algebraic unknown an algebraic equation reads"),
                ));
            }
            let why = if !unknowns.contains(z) {
                Some(format!(
                    "{z} is not an unknown of operator {o}'s solve nodes"
                ))
            } else if let Some(prev) = seen.get(z) {
                Some(format!("{z} is already seeded by operator {prev}"))
            } else if !written.contains(z) {
                Some(format!("no map node of the schedule writes {z}"))
            } else {
                None
            };
            if let Some(why) = why {
                return Err(refuse(codes::SEEDED_UNKNOWN_INVALID, at, why));
            }
            seen.insert(z.clone(), o.clone());
        }
    }
    for (i, n) in nodes.iter().enumerate() {
        if !matches!(n.kind, Kind::Map) {
            continue;
        }
        let seeded: BTreeSet<&String> = n
            .value
            .get("map")
            .and_then(Value::as_str)
            .and_then(|m| maps.get(m))
            .and_then(|e| e.get("writes"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter_map(|t| seen.get(t))
            .collect();
        for o in seeded {
            if !seed_followed(nodes, i, o) {
                return Err(refuse(
                    codes::SEEDED_UNKNOWN_INVALID,
                    n.key_ptr("map"),
                    format!(
                        "map node {} writes seeded unknowns of operator {o}, and no solve node of {o} runs after every run of it in the same invocation (D207)",
                        n.id()
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Whether a `solve` node of operator `o` runs after every run of the map
/// node `nodes[i]` in the same invocation (spec/plan.md §5.9.9, D207): one
/// after it in tree order (`nodes` is in tree order), not inside an `every`
/// node that does not hold the map node (it may not fire), and whose nearest
/// common ancestor with the map node is not a `strang` node (the map's child
/// of the strang runs again after the solve's).
fn seed_followed(nodes: &[&Node], i: usize, o: &str) -> bool {
    let m = nodes[i];
    let inside = |a: &Node, n: &Node| n.path.starts_with(&format!("{}.", a.path));
    nodes[i + 1..].iter().any(|s| {
        if !(matches!(s.kind, Kind::Solve) && solve_op(s) == o) {
            return false;
        }
        if nodes
            .iter()
            .any(|a| matches!(a.kind, Kind::Every(_)) && inside(a, s) && !inside(a, m))
        {
            return false;
        }
        let lca = nodes
            .iter()
            .filter(|a| inside(a, s) && inside(a, m))
            .max_by_key(|a| a.path.len());
        !lca.is_some_and(|a| matches!(a.kind, Kind::Strang(_)))
    })
}

/// The maximum flow of §5.9.3's network.
fn block_flow(rcap: &[i64], zcap: &[i64], edges: &[Vec<usize>]) -> i64 {
    let (nr, nz) = (rcap.len(), zcap.len());
    let n = nr + nz + 2;
    let (s, t) = (n - 2, n - 1);
    let mut cap = vec![vec![0i64; n]; n];
    let big = rcap.iter().sum::<i64>() + 1;
    for k in 0..nr {
        cap[s][k] = rcap[k];
        for &j in &edges[k] {
            cap[k][nr + j] = big;
        }
    }
    for j in 0..nz {
        cap[nr + j][t] = zcap[j];
    }
    let mut flow = 0;
    loop {
        let mut prev = vec![usize::MAX; n];
        prev[s] = s;
        let mut q = std::collections::VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            if prev[t] != usize::MAX {
                break;
            }
            for v in 0..n {
                if prev[v] == usize::MAX && cap[u][v] > 0 {
                    prev[v] = u;
                    q.push_back(v);
                }
            }
        }
        if prev[t] == usize::MAX {
            return flow;
        }
        let mut f = i64::MAX;
        let mut v = t;
        while v != s {
            f = f.min(cap[prev[v]][v]);
            v = prev[v];
        }
        let mut v = t;
        while v != s {
            cap[prev[v]][v] -= f;
            cap[v][prev[v]] += f;
            v = prev[v];
        }
        flow += f;
    }
}

fn check_singular(info: &ModelInfo, sn: &SolvingNode) -> Result<()> {
    structural_test(
        info,
        &sn.residuals,
        &sn.unknowns,
        &format!("node {}", sn.node.id()),
        sn.node.pointer.clone(),
    )
}

/// §5.9.3's test of residual blocks against unknown blocks, for a solving
/// node or a mapped operator (§5.9.8, D200), refused at `at`.
fn structural_test(
    info: &ModelInfo,
    residuals: &[Residual],
    unknowns: &[String],
    what: &str,
    at: String,
) -> Result<()> {
    let rcap: Vec<i64> = residuals
        .iter()
        .map(|r| r.extents.iter().product())
        .collect();
    let zcap: Vec<i64> = unknowns
        .iter()
        .map(|z| var_extents(info, z).iter().product())
        .collect();
    let (ne, nz): (i64, i64) = (rcap.iter().sum(), zcap.iter().sum());
    if ne != nz {
        return Err(refuse(
            codes::SOLVE_STRUCTURALLY_SINGULAR,
            at,
            format!(
                "{what} has {ne} residual elements and {nz} unknown elements (spec/plan.md §5.9.3)"
            ),
        ));
    }
    let edges: Vec<Vec<usize>> = residuals
        .iter()
        .map(|r| {
            (0..unknowns.len())
                .filter(|&j| r.reads.contains(&unknowns[j]))
                .collect()
        })
        .collect();
    let f = block_flow(&rcap, &zcap, &edges);
    if f < nz {
        return Err(refuse(
            codes::SOLVE_STRUCTURALLY_SINGULAR,
            at,
            format!("{what}: no matching of its residuals with its unknowns can cover every unknown element (a maximum flow of {f} of {nz}, spec/plan.md §5.9.3)"),
        ));
    }
    Ok(())
}

/// A band's diagonal box (§5.9.4), or `None` when it is empty.
pub fn diagonal_box(b: &BandEntry) -> Option<Vec<(i64, i64)>> {
    if b.row_idx.len() != b.col_idx.len() || b.rows.len() != b.row_idx.len() {
        return None;
    }
    let contracted: BTreeMap<&str, (i64, i64)> = b
        .contracted
        .iter()
        .map(|(n, lo, hi)| (n.as_str(), (*lo, *hi)))
        .collect();
    let mut out = Vec::new();
    for d in 0..b.rows.len() {
        let (mut lo, mut hi) = b.rows[d];
        let c = &b.col_idx[d];
        match (c, &b.row_idx[d]) {
            (Expr::Variable(v), RowIdx::Name(r)) if v == r => {}
            (Expr::Variable(v), _) if contracted.contains_key(v.as_str()) => {
                let (clo, chi) = contracted[v.as_str()];
                lo = lo.max(clo);
                hi = hi.min(chi);
            }
            _ => {
                let k = crate::locality::int_const(c)?;
                match &b.row_idx[d] {
                    RowIdx::Name(_) => {
                        lo = lo.max(k);
                        hi = hi.min(k);
                    }
                    RowIdx::Fixed(rho) => {
                        if *rho != k {
                            return None;
                        }
                    }
                }
            }
        }
        if lo > hi {
            return None;
        }
        out.push((lo, hi));
    }
    Some(out)
}

/// Whether the union of `boxes` covers the block of extents `ext` (§5.9.4).
pub fn covers_block(boxes: &[Vec<(i64, i64)>], ext: &[i64]) -> bool {
    if ext.is_empty() {
        return !boxes.is_empty();
    }
    if boxes.is_empty() {
        return false;
    }
    let dims = ext.len();
    let cuts: Vec<Vec<i64>> = (0..dims)
        .map(|d| {
            let mut c: BTreeSet<i64> = [1, ext[d] + 1].into();
            for b in boxes {
                c.insert(b[d].0);
                c.insert(b[d].1 + 1);
            }
            c.into_iter()
                .filter(|&x| 1 <= x && x <= ext[d] + 1)
                .collect()
        })
        .collect();
    let mut idx = vec![0usize; dims];
    loop {
        let p: Vec<i64> = (0..dims).map(|d| cuts[d][idx[d]]).collect();
        if !boxes
            .iter()
            .any(|b| (0..dims).all(|d| b[d].0 <= p[d] && p[d] <= b[d].1))
        {
            return false;
        }
        // Next cell, first dimension fastest.
        let mut d = 0;
        loop {
            idx[d] += 1;
            if idx[d] + 1 < cuts[d].len() {
                break;
            }
            idx[d] = 0;
            d += 1;
            if d == dims {
                return true;
            }
        }
    }
}

/// The probe's state for residual block `k` (1-based) (§5.9.4).
pub fn residual_probe_state(k: usize) -> String {
    format!("{}.res_{k}", crate::derived::PROBE_COMPONENT)
}

fn diagonal_pairs(info: &ModelInfo, sn: &SolvingNode) -> Result<Vec<Vec<usize>>> {
    let at = sn.node.pointer.clone();
    let mut cand = Vec::new();
    let mut probe: Vec<(usize, String)> = Vec::new();
    for (k, r) in sn.residuals.iter().enumerate() {
        let c: Vec<usize> = (0..sn.unknowns.len())
            .filter(|&j| {
                r.reads.contains(&sn.unknowns[j]) && var_extents(info, &sn.unknowns[j]) == r.extents
            })
            .collect();
        if let Some(&j) = c.first() {
            probe.push((k + 1, sn.unknowns[j].clone()));
        }
        cand.push(c);
    }
    let mut out = vec![Vec::new(); sn.residuals.len()];
    if probe.is_empty() {
        return Ok(out);
    }
    let mut extra = Vec::new();
    let mut refs = BTreeSet::new();
    for (k, z) in &probe {
        let r = &sn.residuals[k - 1];
        let shape = info.shapes[z].clone();
        let mut decl = Map::new();
        decl.insert("type".into(), json!("unknown"));
        decl.insert("default".into(), json!(0.0));
        if !shape.is_empty() {
            decl.insert("shape".into(), json!(shape));
        }
        extra.push((
            residual_probe_state(*k),
            Value::Object(decl),
            residual_rhs(info, r, &shape, &at)?,
        ));
        refs.extend(r.refs.iter().cloned());
    }
    let mut doc = crate::derived::residual_probe_document(info, &extra, &refs);
    // A picard node's probe holds its freeze observeds, as its frozen
    // Jacobian document does (§6.5): the structure the iteration solves
    // (D134).
    let freeze: Vec<String> = if matches!(sn.node.kind, Kind::Solve) {
        sn.node.value["method"]["picard"]["freeze"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    } else {
        Vec::new()
    };
    if !freeze.is_empty() {
        let ren: BTreeMap<String, String> = freeze
            .iter()
            .enumerate()
            .map(|(k, o)| (o.clone(), frozen_state(k + 1)))
            .collect();
        rename_refs(&mut doc["models"], &ren);
        let models = doc["models"].as_object_mut().expect("models");
        let jm = models
            .entry(crate::derived::FROZEN_COMPONENT.to_string())
            .or_insert_with(|| json!({"variables": {}, "equations": []}));
        for (k, o) in freeze.iter().enumerate() {
            let x = frozen_state(k + 1);
            let local = x
                .rsplit_once('.')
                .map_or(x.as_str(), |(_, v)| v)
                .to_string();
            jm["variables"][local] = frozen_declaration(info, o);
            jm["equations"].as_array_mut().expect("equations").push(
                json!({"lhs": {"op": "D", "args": [x], "wrt": "t"}, "rhs": frozen_zero(info, o)}),
            );
        }
    }
    let entries = crate::astdiff::document_structure(doc).map_err(|m| {
        refuse(
            codes::BAND_MODEL_FAILED,
            "/model",
            format!("the residuals of node {}: {m}", sn.node.id()),
        )
    })?;
    let bands: Vec<BandEntry> = entries
        .iter()
        .map(crate::astdiff::structure_entry)
        .collect();
    for (k, _) in &probe {
        let row = residual_probe_state(*k);
        for &j in &cand[k - 1] {
            let boxes: Vec<Vec<(i64, i64)>> = bands
                .iter()
                .filter(|b| b.row == row && b.col == sn.unknowns[j])
                .filter_map(diagonal_box)
                .collect();
            if covers_block(&boxes, &sn.residuals[k - 1].extents) {
                out[k - 1].push(j);
            }
        }
    }
    Ok(out)
}

fn canonical_pairing(sn: &SolvingNode, diag: &[Vec<usize>]) -> Option<Vec<usize>> {
    let order: Vec<Vec<usize>> = (0..sn.residuals.len())
        .map(|k| {
            let own = sn.residuals[k].owner.as_deref();
            let mine =
                |j: &usize| own.is_some_and(|o| crate::terms::component_of(&sn.unknowns[*j]) == o);
            let mut a: Vec<usize> = diag[k].iter().copied().filter(|j| mine(j)).collect();
            let mut b: Vec<usize> = diag[k].iter().copied().filter(|j| !mine(j)).collect();
            a.sort_by(|x, y| sn.unknowns[*x].cmp(&sn.unknowns[*y]));
            b.sort_by(|x, y| sn.unknowns[*x].cmp(&sn.unknowns[*y]));
            a.extend(b);
            a
        })
        .collect();
    let mut partner: Vec<Option<usize>> = vec![None; sn.unknowns.len()];
    fn augment(
        k: usize,
        order: &[Vec<usize>],
        partner: &mut Vec<Option<usize>>,
        seen: &mut BTreeSet<usize>,
    ) -> bool {
        for &j in &order[k] {
            if !seen.insert(j) {
                continue;
            }
            let free = match partner[j] {
                None => true,
                Some(k2) => augment(k2, order, partner, seen),
            };
            if free {
                partner[j] = Some(k);
                return true;
            }
        }
        false
    }
    for k in 0..sn.residuals.len() {
        if !augment(k, &order, &mut partner, &mut BTreeSet::new()) {
            return None;
        }
    }
    let mut pair = vec![0; sn.residuals.len()];
    for (j, k) in partner.iter().enumerate() {
        if let Some(k) = k {
            pair[*k] = j;
        }
    }
    Some(pair)
}

/// The method name of a written `linsolve` (a string or a one-key object).
fn linsolve_name(ls: &Value) -> Option<&str> {
    match ls {
        Value::String(s) => Some(s),
        Value::Object(m) if m.len() == 1 => m.keys().next().map(String::as_str),
        _ => None,
    }
}

/// `unsupported_dae_initialize` (rule 16): the consistent initialization of
/// a `coupled` node with two or more algebraic operators solves their
/// unknowns together, but the frozen documents (spec/plan.md §6.5) and the
/// block structure (§5.4) are per operator, so an `initialize` that needs
/// them is not specified: `picard`, `converged.rel_change`, a `scale` that
/// names a variable, or a block `linsolve`, checked in that order.
fn check_dae_initialize(n: &Node, ops: &BTreeMap<String, Operator>) -> Result<()> {
    if node_algebraic_ops(n, ops).len() < 2 {
        return Ok(());
    }
    let Some(ini) = n.value.get("initialize").and_then(Value::as_object) else {
        return Ok(());
    };
    let at = n.key_ptr("initialize");
    let why = format!(
        "the consistent initialization of coupled node {}, which holds more than one algebraic operator, ",
        n.id()
    );
    if ini.contains_key("picard") {
        return Err(refuse(
            codes::UNSUPPORTED_DAE_INITIALIZE,
            ptr(&at, "picard"),
            format!(
                "{why}uses picard, whose frozen documents are per operator (spec/plan.md §6.5)"
            ),
        ));
    }
    if ini
        .get("converged")
        .and_then(Value::as_object)
        .is_some_and(|c| c.contains_key("rel_change"))
    {
        return Err(refuse(
            codes::UNSUPPORTED_DAE_INITIALIZE,
            ptr(&ptr(&at, "converged"), "rel_change"),
            format!("{why}tests converged.rel_change, whose observed the per-operator frozen documents give (spec/plan.md §6.5)"),
        ));
    }
    if let Some(sc) = ini.get("scale").and_then(Value::as_object) {
        let mut keys: Vec<&String> = sc.keys().collect();
        keys.sort();
        for z in keys {
            if let Some(v) = sc[z].as_str() {
                return Err(refuse(
                    codes::UNSUPPORTED_DAE_INITIALIZE,
                    ptr(&ptr(&at, "scale"), z),
                    format!("{why}scales {z} by the variable {v}; a referenced scale is read from one operator's documents"),
                ));
            }
        }
    }
    if matches!(
        ini.get("linsolve").and_then(linsolve_name),
        Some("block_lu" | "sparse_block_lu")
    ) {
        return Err(refuse(
            codes::UNSUPPORTED_DAE_INITIALIZE,
            ptr(&at, "linsolve"),
            format!("{why}asks for a block linsolve; the block structure is per operator (spec/plan.md §5.4)"),
        ));
    }
    Ok(())
}

/// §5.9.6's uniqueness test on the alternating graph: vertices `0..nr` the
/// residual blocks and `nr + j` the unknown blocks, arcs from each residual
/// block to every diagonal partner it is not paired with and from each
/// unknown block to its paired residual block. The first unknown block `j`,
/// in index (code-point) order, that is bounded (`bounded[j]`) and lies in a
/// strongly connected component of more than one vertex, that is on some
/// alternating cycle, with that component's vertices in increasing order;
/// `None` when there is none.
pub fn ambiguous_bounded(
    nr: usize,
    diag: &[Vec<usize>],
    pair: &[usize],
    bounded: &[bool],
) -> Option<(usize, Vec<usize>)> {
    let nz = bounded.len();
    let n = nr + nz;
    let mut partner: Vec<Option<usize>> = vec![None; nz];
    for (k, &j) in pair.iter().enumerate() {
        partner[j] = Some(k);
    }
    let mut succ = vec![Vec::new(); n];
    let mut pred = vec![Vec::new(); n];
    for k in 0..nr {
        for &j in &diag[k] {
            if j != pair[k] {
                succ[k].push(nr + j);
                pred[nr + j].push(k);
            }
        }
    }
    for (j, k) in partner.iter().enumerate() {
        if let Some(k) = *k {
            succ[nr + j].push(k);
            pred[k].push(nr + j);
        }
    }
    let reach = |v: usize, nbr: &[Vec<usize>]| -> Vec<bool> {
        let mut seen = vec![false; n];
        seen[v] = true;
        let mut stack = vec![v];
        while let Some(x) = stack.pop() {
            for &w in &nbr[x] {
                if !seen[w] {
                    seen[w] = true;
                    stack.push(w);
                }
            }
        }
        seen
    };
    for j in (0..nz).filter(|&j| bounded[j]) {
        let f = reach(nr + j, &succ);
        let b = reach(nr + j, &pred);
        let comp: Vec<usize> = (0..n).filter(|&v| f[v] && b[v]).collect();
        if comp.len() > 1 {
            return Some((j, comp));
        }
    }
    None
}

/// §5.9.3–§5.9.6 for one solving node: the unknown of each residual block.
pub fn pair_node(info: &ModelInfo, sn: &SolvingNode) -> Result<Vec<String>> {
    let at = sn.node.pointer.clone();
    check_singular(info, sn)?;
    let diag = diagonal_pairs(info, sn)?;
    let pair = canonical_pairing(sn, &diag).ok_or_else(|| {
        refuse(
            codes::UNSUPPORTED_SOLVE_PAIRING,
            at.clone(),
            format!("node {} has no diagonal pairing of its residuals with its unknowns; an element-level matching is not yet specified (spec/plan.md §5.9.5)", sn.node.id()),
        )
    })?;
    let nr = sn.residuals.len();
    let bounded: Vec<bool> = sn.unknowns.iter().map(|z| is_bounded(info, z)).collect();
    if let Some((j, comp)) = ambiguous_bounded(nr, &diag, &pair, &bounded) {
        let blocks: Vec<&str> = comp
            .iter()
            .map(|&v| {
                if v < nr {
                    sn.residuals[v].id.as_str()
                } else {
                    sn.unknowns[v - nr].as_str()
                }
            })
            .collect();
        return Err(refuse(
            codes::SOLVE_PAIRING_AMBIGUOUS,
            at,
            format!("node {} can pair its residuals with its bounded unknowns more than one way: the bounded unknown {} lies on an alternating cycle among {}, and the pairing decides the complementarity conditions (spec/plan.md §5.9.6)", sn.node.id(), sn.unknowns[j], blocks.join(", ")),
        ));
    }
    Ok(pair.into_iter().map(|j| sn.unknowns[j].clone()).collect())
}

// ---------------------------------------------------------------------------
// Resolved solve nodes (§7.1)

/// The default consistent initialization of a DAE (spec/run-config.md §4.3).
pub fn default_initialize() -> Value {
    json!({"newton": {}, "linesearch": "backtracking", "converged": {"residual": 1.0e-10}, "maxiter": 100})
}

/// An `l1_by` norm resolved (spec/plan.md §7.1, D137): with `stride` the
/// product of the extents of the observed's index sets before `x` and
/// `count` the extent of `x`, element `i` (0-based, column-major) of the
/// observed lies in slice `(i / stride) % count`.
pub fn resolve_l1_by(info: &ModelInfo, method: &mut Value) {
    let Some(c) = method.get_mut("converged").and_then(Value::as_object_mut) else {
        return;
    };
    let (Some(o), Some(x)) = (
        c.get("rel_change")
            .and_then(Value::as_str)
            .map(str::to_string),
        c.get("norm")
            .and_then(|v| v.get("l1_by"))
            .and_then(Value::as_str)
            .map(str::to_string),
    ) else {
        return;
    };
    let sh = observed_shape(info, &o);
    let stride: i64 = sh
        .iter()
        .take_while(|y| **y != x)
        .map(|y| info.index_sets[y])
        .product();
    let count = info.index_sets[&x];
    c.insert(
        "norm".into(),
        json!({"l1_by": x, "stride": stride, "count": count}),
    );
}

/// A `relax` method's `group_dims` (spec/plan.md §7.1, D174): each unknown's
/// 1-based positions in its shape of the `group` index sets, in `group`'s
/// order. `check_relax` has made sure each set is in each unknown's shape.
pub fn resolve_relax_group(info: &ModelInfo, unknowns: &[String], m: &mut Value) {
    let Some(rx) = m.get_mut("relax").and_then(Value::as_object_mut) else {
        return;
    };
    let Some(sets) = rx.get("group").and_then(Value::as_array).cloned() else {
        return;
    };
    let mut dims = Map::new();
    for z in unknowns {
        let sh = info.shapes.get(z).cloned().unwrap_or_default();
        let pos: Vec<Value> = sets
            .iter()
            .filter_map(Value::as_str)
            .filter_map(|x| sh.iter().position(|y| y == x).map(|i| json!(i + 1)))
            .collect();
        dims.insert(z.clone(), Value::Array(pos));
    }
    rx.insert("group_dims".into(), Value::Object(dims));
}

/// A solve method (or a DAE's `initialize`) with every option defaulted;
/// `linsolve` the resolved linear solver.
pub fn resolve_method(meth: &Value, linsolve: Value) -> Value {
    let mut out = Map::new();
    if let Some(p) = meth.get("ptc") {
        out.insert("ptc".into(), resolve_ptc(p));
    } else if let Some(r) = meth.get("relax") {
        out.insert("relax".into(), r.clone());
    } else if let Some(p) = meth.get("picard") {
        out.insert("picard".into(), json!({"freeze": p["freeze"]}));
    } else {
        out.insert(
            "newton".into(),
            meth.get("newton").cloned().unwrap_or_else(|| json!({})),
        );
    }
    out.insert("linsolve".into(), linsolve);
    if meth.get("ptc").is_none() && meth.get("relax").is_none() {
        out.insert(
            "linesearch".into(),
            meth.get("linesearch")
                .cloned()
                .unwrap_or_else(|| json!("none")),
        );
    }
    out.insert(
        "converged".into(),
        meth.get("converged")
            .cloned()
            .unwrap_or_else(|| json!({"residual": 1.0e-10})),
    );
    out.insert(
        "maxiter".into(),
        meth.get("maxiter").cloned().unwrap_or_else(|| json!(100)),
    );
    if let Some(s) = meth.get("scale") {
        out.insert("scale".into(), s.clone());
    }
    if let Some(s) = meth.get("step_scope") {
        out.insert("step_scope".into(), s.clone());
    }
    if let Some(s) = meth.get("on_maxiter") {
        out.insert("on_maxiter".into(), s.clone());
    }
    if let Some(r) = meth.get("recover").and_then(Value::as_array) {
        out.insert(
            "recover".into(),
            Value::Array(r.iter().map(resolve_recover).collect()),
        );
    }
    Value::Object(out)
}

/// `ptc`'s options defaulted: `dt0` 1e-3, `growth` 2 (a number or
/// "uncapped", D125).
fn resolve_ptc(p: &Value) -> Value {
    let growth = match p.get("growth") {
        Some(Value::String(s)) if s == "uncapped" => json!("uncapped"),
        g => json!(g.and_then(Value::as_f64).unwrap_or(2.0)),
    };
    let mut out = json!({
        "dt0": p.get("dt0").and_then(Value::as_f64).unwrap_or(1.0e-3),
        "growth": growth,
    });
    // D234: the step floor has no default; a plan without it is unchanged.
    if let Some(m) = p.get("dt_min").and_then(Value::as_f64) {
        out["dt_min"] = json!(m);
    }
    // D313: likewise the step limit.
    if let Some(m) = p.get("step_limit").and_then(Value::as_f64) {
        out["step_limit"] = json!(m);
    }
    out
}

/// A `recover` action as written, but a `{"method": M}` step with `M`'s
/// method key, `linesearch` and `maxiter` defaulted (§7.1, D125).
fn resolve_recover(a: &Value) -> Value {
    let Some(mm) = a.get("method") else {
        return a.clone();
    };
    let mut out = Map::new();
    if let Some(p) = mm.get("ptc") {
        out.insert("ptc".into(), resolve_ptc(p));
    } else {
        out.insert(
            "newton".into(),
            mm.get("newton").cloned().unwrap_or_else(|| json!({})),
        );
        out.insert(
            "linesearch".into(),
            mm.get("linesearch")
                .cloned()
                .unwrap_or_else(|| json!("none")),
        );
    }
    out.insert(
        "maxiter".into(),
        mm.get("maxiter").cloned().unwrap_or_else(|| json!(100)),
    );
    json!({"method": out})
}

/// The plan's `bounds` of an algebraic operator (§5.9.7): per bounded paired
/// unknown its `lb` and `ub`; `None` when none is bounded.
pub fn bounds_json(info: &ModelInfo, op: &Operator) -> Option<Value> {
    let mut out = Map::new();
    for z in op.pairing.iter().collect::<BTreeSet<_>>() {
        let v = &info.flat.state_variables[z];
        let mut b = Map::new();
        for (k, x) in [("lb", &v.lb), ("ub", &v.ub)] {
            if let Some(x) = x {
                b.insert(k.into(), serde_json::to_value(x).unwrap_or(Value::Null));
            }
        }
        if !b.is_empty() {
            out.insert(z.clone(), Value::Object(b));
        }
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

// ---------------------------------------------------------------------------
// The frozen documents (spec/plan.md §6.5, D124)

/// A solving node's frozen observeds (§6.5, D124, D125), each once at its
/// first occurrence: picard's freeze (in written order), the rel_change
/// observed, the observeds its method's scale names (keys in code-point
/// order), and the observeds its unknowns' bounds name (unknowns in
/// code-point order, lb before ub), then a relax method's observeds
/// (capacity, measure, snap, stop, keys in code-point order; D173) and its
/// last_pass observeds (targets in code-point order; D221). The second
/// return value counts picard's freeze observeds at the front of the list.
pub fn node_frozen(n: &Node, info: &ModelInfo) -> (Vec<String>, usize) {
    let (mut out, nfreeze) = node_frozen_shared(n, info);
    for observed in node_last_pass(n) {
        if !out.contains(&observed) {
            out.push(observed);
        }
    }
    (out, nfreeze)
}

/// The frozen observeds that solving nodes of one operator must share.
fn node_frozen_shared(n: &Node, info: &ModelInfo) -> (Vec<String>, usize) {
    let meth = match &n.kind {
        Kind::Solve => n.value.get("method"),
        _ => n.value.get("initialize"),
    };
    let Some(meth) = meth else {
        return (vec![], 0);
    };
    let mut out: Vec<String> = Vec::new();
    let mut add = |o: &str| {
        if !out.iter().any(|x| x == o) {
            out.push(o.to_string());
        }
    };
    if let Some(fr) = meth
        .get("picard")
        .and_then(|p| p.get("freeze"))
        .and_then(Value::as_array)
    {
        fr.iter().filter_map(Value::as_str).for_each(&mut add);
    }
    let nfreeze = out.len();
    let mut add = |o: &str| {
        if !out.iter().any(|x| x == o) {
            out.push(o.to_string());
        }
    };
    if let Some(rc) = meth
        .get("converged")
        .and_then(|c| c.get("rel_change"))
        .and_then(Value::as_str)
    {
        add(rc);
    }
    if let Some(sc) = meth.get("scale").and_then(Value::as_object) {
        let mut keys: Vec<&String> = sc.keys().collect();
        keys.sort();
        for z in keys {
            if let Some(v) = sc[z].as_str() {
                if info.is_observed(v) {
                    add(v);
                }
            }
        }
    }
    if matches!(n.kind, Kind::Solve) {
        let mut zs = written_unknowns(n);
        zs.sort();
        for z in zs {
            let Some(v) = info.flat.state_variables.get(&z) else {
                continue;
            };
            for b in [bound_name(&v.lb), bound_name(&v.ub)].into_iter().flatten() {
                if info.is_observed(&b) {
                    add(&b);
                }
            }
        }
    }
    // A relax method's observeds (D173): capacity, measure, snap, stop,
    // each's keys in code-point order.
    if let Some(rx) = meth.get("relax") {
        for part in RELAX_PARTS {
            let Some(mp) = rx.get(part).and_then(Value::as_object) else {
                continue;
            };
            let mut keys: Vec<&String> = mp.keys().collect();
            keys.sort();
            for z in keys {
                if let Some(v) = mp[z].as_str() {
                    add(v);
                }
            }
        }
    }
    (out, nfreeze)
}

/// Whether `n` is a solve node whose method is `relax` (D173).
pub fn is_relax(n: &Node) -> bool {
    matches!(n.kind, Kind::Solve) && n.value.get("method").and_then(|m| m.get("relax")).is_some()
}

/// A `relax` solve node's `last_pass` observeds (D221), targets in
/// code-point order; empty for another node. They are the node's own: an
/// operator solved at several nodes (D201) lists every node's after the
/// observeds the nodes share.
pub fn node_last_pass(n: &Node) -> Vec<String> {
    let Some(mp) = n
        .value
        .get("method")
        .and_then(|m| m.get("relax"))
        .and_then(|r| r.get("last_pass"))
        .and_then(Value::as_object)
    else {
        return vec![];
    };
    let mut keys: Vec<&String> = mp.keys().collect();
    keys.sort();
    keys.into_iter()
        .filter_map(|y| mp[y].as_str().map(str::to_string))
        .collect()
}

/// Whether `name` is a parameter, or an observed that depends on no state
/// directly or through other observeds (D125).
pub fn state_free(info: &ModelInfo, name: &str) -> bool {
    info.is_parameter(name)
        || (info.is_observed(name)
            && !info
                .close_over_observeds(&[name.to_string()].into())
                .iter()
                .any(|y| info.is_state(y)))
}

/// The probe component's frozen state for the k-th observed (1-based).
pub fn frozen_state(k: usize) -> String {
    format!("{}.frozen_{k}", crate::derived::FROZEN_COMPONENT)
}

/// The shape of observed `o`: its declared shape, or for an observed
/// declared without one the index sets its definition spans
/// ([`ModelInfo::undeclared_axes`]: a 0-D component's coefficient lifted
/// over a column by its couplings); empty for a scalar. A held or frozen
/// observed's state is declared with it (§5.4.1, §6.5), so an undeclared
/// array observed is held cell by cell, not as one scalar.
pub fn observed_shape(info: &ModelInfo, o: &str) -> Vec<String> {
    let flat = &info.flat;
    let of_cells = || flat.parameters.get(o).filter(|_| info.of_cells.contains(o));
    (flat.observed_variables.get(o).or_else(of_cells))
        .and_then(|v| v.shape.clone())
        .or_else(|| info.undeclared_axes.get(o).cloned())
        .unwrap_or_default()
}

/// A frozen state's declaration (§6.5): the observed's shape, `default` 0.0.
pub fn frozen_declaration(info: &ModelInfo, o: &str) -> Value {
    let mut d = Map::new();
    d.insert("type".into(), json!("unknown"));
    d.insert("default".into(), json!(0.0));
    let shape = crate::abstol::value_shape(info, o);
    if !shape.is_empty() {
        d.insert("shape".into(), json!(shape));
    }
    Value::Object(d)
}

/// `D(frozen_k) = O_k`, an array observed read cell by cell (§6.5).
pub fn frozen_rhs(info: &ModelInfo, o: &str) -> Value {
    read_cells(&json!(o), &crate::abstol::value_shape(info, o))
}

/// The array variable `o` of shape `shape`, read cell by cell; a scalar as
/// it is.
pub(crate) fn read_cells(o: &Value, shape: &[String]) -> Value {
    if shape.is_empty() {
        return o.clone();
    }
    let names = cell_names(shape.len());
    let ranges: Map<String, Value> = names
        .iter()
        .zip(shape)
        .map(|(n, s)| (n.clone(), json!({"from": s})))
        .collect();
    let mut args = vec![o.clone()];
    args.extend(names.iter().map(|x| json!(x)));
    json!({"op": "faq", "args": [], "output_idx": names, "ranges": ranges, "expr": {"op": "index", "args": args}})
}

/// The zero right-hand side over observed `o`'s shape.
pub fn frozen_zero(info: &ModelInfo, o: &str) -> Value {
    let shape = observed_shape(info, o);
    if shape.is_empty() {
        return json!(0.0);
    }
    let region: Vec<Value> = shape
        .iter()
        .map(|s| json!([1, info.index_sets[s]]))
        .collect();
    json!({"op": "makearray", "args": [], "regions": [region], "values": [0.0]})
}

/// Rename every reference to the names of `ren` in the right-hand sides and
/// operator bindings of a document's equations (`models`, recursively).
pub fn rename_refs(models: &mut Value, ren: &BTreeMap<String, String>) {
    fn rn(x: &Value, ren: &BTreeMap<String, String>) -> Value {
        match x {
            Value::String(s) => Value::String(ren.get(s).cloned().unwrap_or_else(|| s.clone())),
            Value::Array(a) => Value::Array(a.iter().map(|v| rn(v, ren)).collect()),
            Value::Object(m) => Value::Object(
                m.iter()
                    .map(|(k, v)| {
                        let keep = matches!(k.as_str(), "op" | "ranges" | "output_idx" | "units");
                        (k.clone(), if keep { v.clone() } else { rn(v, ren) })
                    })
                    .collect(),
            ),
            other => other.clone(),
        }
    }
    if let Value::Object(top) = models {
        for (_, node) in top.iter_mut() {
            if let Some(Value::Array(eqs)) = node.get_mut("equations") {
                for eq in eqs.iter_mut() {
                    let r = rn(&eq["rhs"], ren);
                    eq["rhs"] = r;
                }
            }
            if let Some(subs) = node.get_mut("subsystems") {
                rename_refs(subs, ren);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ambiguous_bounded;

    /// §5.9.6: every alternating cycle is examined, not only the first a
    /// search meets.
    #[test]
    fn pairing_uniqueness_every_cycle() {
        // Residuals 0, 1 pair with the unbounded a, b; residuals 2, 3 with
        // the bounded c, d.
        let diag = vec![vec![0, 1], vec![0, 1], vec![2, 3], vec![2, 3]];
        let pair = [1, 0, 3, 2];
        assert_eq!(
            ambiguous_bounded(4, &diag, &pair, &[false, false, true, true]),
            Some((2, vec![2, 3, 6, 7]))
        );
        assert_eq!(
            ambiguous_bounded(4, &diag, &pair, &[false, true, false, true]),
            Some((1, vec![0, 1, 4, 5]))
        );
        assert_eq!(ambiguous_bounded(4, &diag, &pair, &[false; 4]), None);
        // A unique pairing.
        assert_eq!(
            ambiguous_bounded(2, &[vec![0], vec![1]], &[0, 1], &[true, true]),
            None
        );
        // A bounded block outside the cycle.
        let diag = vec![vec![0, 1], vec![0, 1], vec![2]];
        assert_eq!(
            ambiguous_bounded(3, &diag, &[0, 1, 2], &[false, false, true]),
            None
        );
        assert_eq!(
            ambiguous_bounded(3, &diag, &[0, 1, 2], &[true, false, true]),
            Some((0, vec![0, 1, 3, 4]))
        );
    }
}
