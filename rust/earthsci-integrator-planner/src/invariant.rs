//! The solve-invariant observeds (spec/plan.md §6.13, D251): the observeds
//! of an algebraic operator's residual and frozen residual documents that
//! read none of its unknowns are evaluated once per invocation of a `solve`
//! node, in the operator's invariant document, and those documents read
//! their values instead of computing them again in every pass.
//!
//! A solve holds every value but its unknowns at the node's start (spec/
//! methods.md §15.1), and its recovery may change only the parameters a
//! `scale_param` action names (§15.7), so an observed that reads, directly
//! or through other observeds, none of the operator's unknowns and none of
//! those parameters has one value over the invocation. The pass decides
//! that from the definitions alone, and moves definitions whole, as the
//! pass of kept observeds does (§6.12), whose helpers it uses.

use crate::kept::{definitions, frontier, rewrite};
use crate::model::{defined_observed, differentiated, ModelInfo};
use crate::operator_refs::for_each_read_string;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The invariant document's kind in `derived` (§7.7); its path is
/// `derived/<operator>.invariant.esm`.
pub const INVARIANT_KIND: &str = "invariant";

/// The data source a document's invariant observeds name (§6.13).
pub const INVARIANT_SOURCE: &str = "esm_integrator_invariant";

/// The URL template of the invariant data source's stub (§6.13), which,
/// like §6.3's, begins with `{` and so resolves to no path.
pub const INVARIANT_STUB_URL: &str = "{esm_integrator_invariant}";

/// The run config's switch of the pass (spec/run-config.md §7.6).
pub const SWITCH: &str = "/passes/solve_invariants";

/// The kinds of an operator's documents that read its invariant observeds
/// from its invariant document (§6.13): the documents a solve's passes
/// evaluate. Its Jacobian documents differentiate their observeds and keep
/// them.
pub const READERS: [&str; 2] = ["residual", "frozen_residual"];

/// Whether the pass runs for this run config: the switch is `true`,
/// and the run config has no `adjoint` (a solve's adjoint differentiates
/// its residual with respect to the states it holds, through the
/// observeds that read them).
pub fn enabled(run_config: &Value) -> bool {
    run_config.pointer(SWITCH) == Some(&Value::Bool(true)) && run_config.get("adjoint").is_none()
}

/// The algebraic operators the pass applies to (§6.13): those `solve`
/// nodes of the resolved schedule `schedule` name outside grouped
/// subcycles and which have no grouped or coupled use. Records the
/// parameters named by their `scale_param` recovery actions.
pub fn solved_operators(schedule: &Value) -> BTreeMap<String, BTreeSet<String>> {
    fn walk(
        v: &Value,
        solved: &mut BTreeMap<String, BTreeSet<String>>,
        excluded: &mut BTreeSet<String>,
        grouped: bool,
    ) {
        match v {
            Value::Object(m) => {
                let grouped = grouped
                    || (m.contains_key("subcycle")
                        && (m.contains_key("group") || m.contains_key("tolerance")));
                if let Some(op) = m.get("solve").and_then(Value::as_str) {
                    // Readers can reach other groups, and each forcing slot holds a full grid.
                    if grouped {
                        excluded.insert(op.to_string());
                    } else {
                        let scaled = solved.entry(op.to_string()).or_default();
                        scale_params(m.get("method").unwrap_or(&Value::Null), scaled);
                    }
                }
                if let Some(c) = m.get("coupled") {
                    match c {
                        Value::String(s) => {
                            excluded.insert(s.clone());
                        }
                        Value::Array(a) => {
                            excluded.extend(a.iter().filter_map(Value::as_str).map(str::to_string))
                        }
                        _ => {}
                    }
                }
                for x in m.values() {
                    walk(x, solved, excluded, grouped);
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, solved, excluded, grouped)),
            _ => {}
        }
    }
    fn scale_params(v: &Value, out: &mut BTreeSet<String>) {
        match v {
            Value::Object(m) => {
                for (k, x) in m {
                    if let ("scale_param", Value::String(s)) = (k.as_str(), x) {
                        out.insert(s.clone());
                    }
                    scale_params(x, out);
                }
            }
            Value::Array(a) => a.iter().for_each(|x| scale_params(x, out)),
            _ => {}
        }
    }
    let mut solved = BTreeMap::new();
    let mut excluded = BTreeSet::new();
    walk(schedule, &mut solved, &mut excluded, false);
    solved.retain(|op, _| !excluded.contains(op));
    solved
}

/// The observeds of the flattened model that hold one value over an
/// invocation of a solve of the unknowns `unknowns` whose recovery may
/// scale the parameters `scaled` (§6.13): those whose definitions read,
/// directly or through other observeds' definitions, none of `unknowns`
/// and `scaled`, and no observed without a definition, and that no `ic`
/// equation reads, directly or through observeds' definitions. Without
/// the parameter observeds `params` (the pass of kept observeds' own).
pub fn invariant_observeds(
    info: &ModelInfo,
    unknowns: &BTreeSet<String>,
    scaled: &BTreeSet<String>,
    params: &BTreeSet<String>,
) -> BTreeSet<String> {
    let strings = |e: &earthsci_ast::Expr, out: &mut BTreeSet<String>| {
        let v = serde_json::to_value(e).unwrap_or(Value::Null);
        for_each_read_string(&v, &mut |s| {
            out.insert(s.to_string());
        });
    };
    let mut reads: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for eq in &info.flat.equations {
        if differentiated(&eq.lhs).is_some() {
            continue;
        }
        let Some(o) = defined_observed(&eq.lhs).filter(|o| info.is_observed(o)) else {
            continue;
        };
        let r = reads.entry(o.to_string()).or_default();
        strings(&eq.lhs, r);
        strings(&eq.rhs, r);
        r.remove(o);
    }
    let flat = &info.flat;
    let mut out: BTreeSet<String> = reads
        .iter()
        .filter(|(_, r)| {
            r.iter().any(|s| {
                unknowns.contains(s)
                    || scaled.contains(s)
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
    let mut ic = BTreeSet::new();
    let mut todo = BTreeSet::new();
    for (_, e) in &flat.field_ics {
        strings(e, &mut todo);
    }
    let mut todo: Vec<String> = todo.into_iter().collect();
    while let Some(n) = todo.pop() {
        if ic.insert(n.clone()) {
            todo.extend(reads.get(&n).into_iter().flatten().cloned());
        }
    }
    reads
        .into_keys()
        .filter(|o| !out.contains(o) && !ic.contains(o) && !params.contains(o))
        .collect()
}

/// The invariant document of `op`'s observeds `names` (§6.13): §6.8's
/// document of the list, `FrozenEval.frozen_m` holding the `m`-th in
/// code-point order.
fn invariant_document(info: &ModelInfo, op: &str, names: &BTreeSet<String>) -> Value {
    let extra: Vec<(String, Value, Value)> = names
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
    crate::derived::frozen_residual_document(info, op, &extra, names)
}

/// The invariant observeds in code-point order, with the invariant
/// document's bytes.
pub type InvariantOutcome = (Vec<String>, Vec<u8>);

/// The pass for the operator `op` (§6.13), on its documents `docs` (kind,
/// bytes): finds the frontier of the candidates `candidates` in each
/// reader, and when the union is not empty rewrites the readers to read it
/// from the invariant document and returns it with that document's bytes.
/// `None` when nothing is read from it.
pub fn apply(
    info: &ModelInfo,
    op: &str,
    candidates: &BTreeSet<String>,
    docs: &mut [(&str, &mut Vec<u8>)],
) -> Result<Option<InvariantOutcome>, String> {
    if candidates.is_empty() {
        return Ok(None);
    }
    let mut parsed: Vec<(usize, Value, BTreeSet<String>)> = Vec::new();
    for (i, (kind, bytes)) in docs.iter().enumerate() {
        if !READERS.contains(kind) {
            continue;
        }
        let doc: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if doc
            .get("data_sources")
            .and_then(Value::as_object)
            .is_some_and(|d| d.contains_key(INVARIANT_SOURCE))
        {
            return Ok(None);
        }
        let f = frontier(&doc, candidates);
        if !f.is_empty() {
            parsed.push((i, doc, f));
        }
    }
    let all: BTreeSet<String> = parsed
        .iter()
        .flat_map(|(_, _, f)| f.iter().cloned())
        .collect();
    if all.is_empty() {
        return Ok(None);
    }
    // A document reads an invariant observed only where it defines it
    // exactly as the invariant document does.
    let reference: Value = serde_json::from_slice(&crate::derived::to_bytes(&invariant_document(
        info, op, &all,
    )))
    .map_err(|e| e.to_string())?;
    let reference = definitions(&reference, &all);
    let mut used = BTreeSet::new();
    for (_, doc, f) in parsed.iter_mut() {
        let own = definitions(doc, f);
        f.retain(|q| own.get(q) == reference.get(q));
        used.extend(f.iter().cloned());
    }
    if used.is_empty() {
        return Ok(None);
    }
    let shapes: BTreeMap<String, Value> = used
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
        rewrite(
            info,
            &mut doc,
            &f,
            &shapes,
            (INVARIANT_SOURCE, INVARIANT_STUB_URL),
        )?;
        *docs[i].1 = crate::derived::to_bytes(&doc);
    }
    let doc = invariant_document(info, op, &used);
    Ok(Some((
        used.into_iter().collect(),
        crate::derived::to_bytes(&doc),
    )))
}
