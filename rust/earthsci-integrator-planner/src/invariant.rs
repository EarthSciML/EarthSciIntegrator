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

use crate::kept::{definitions, equation_values, frontier, wire_defined};
use crate::model::{defined_observed, differentiated, ModelInfo};
use crate::operator_refs::for_each_read_string;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// The invariant document's kind in `derived` (§7.7); its path is
/// `derived/<operator>.invariant.esm`.
pub const INVARIANT_KIND: &str = "invariant";

/// The run config's switch of the pass (spec/run-config.md §7.6).
pub const SWITCH: &str = "/passes/solve_invariants";

/// The kinds of an operator's documents that read its invariant observeds
/// from its invariant document (§6.13): the documents a solve's passes
/// evaluate. Its Jacobian documents differentiate their observeds and keep
/// them.
pub const READERS: [&str; 2] = ["residual", "frozen_residual"];

/// Whether the pass runs for this run config: the switch is not `false`,
/// and the run config has no `adjoint` (a solve's adjoint differentiates
/// its residual with respect to the states it holds, through the
/// observeds that read them).
pub fn enabled(run_config: &Value) -> bool {
    run_config.pointer(SWITCH) != Some(&Value::Bool(false)) && run_config.get("adjoint").is_none()
}

/// A solved operator (§6.13): the parameters its solves' `scale_param`
/// recovery actions name, and the `group` sets of every grouped subcycle
/// one of its `solve` nodes lies in.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Solved {
    pub scaled: BTreeSet<String>,
    pub groups: BTreeSet<Vec<String>>,
}

/// The algebraic operators the pass applies to (§6.13, D269): those `solve`
/// nodes of the resolved schedule `schedule` name and which have no
/// coupled use, with what [`Solved`] records. A solve inside a subcycle
/// with `group` or `tolerance` is solved as any other; the group's sets
/// restrict its invariant observeds ([`local_to_groups`]).
pub fn solved_operators(schedule: &Value) -> BTreeMap<String, Solved> {
    fn walk(
        v: &Value,
        solved: &mut BTreeMap<String, Solved>,
        excluded: &mut BTreeSet<String>,
        groups: &mut Vec<Vec<String>>,
    ) {
        match v {
            Value::Object(m) => {
                let axes = m
                    .get("group")
                    .and_then(Value::as_array)
                    .filter(|axes| m.contains_key("subcycle") && !axes.is_empty());
                if let Some(axes) = axes {
                    groups.push(
                        axes.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect(),
                    );
                }
                if let Some(op) = m.get("solve").and_then(Value::as_str) {
                    let s = solved.entry(op.to_string()).or_default();
                    scale_params(m.get("method").unwrap_or(&Value::Null), &mut s.scaled);
                    s.groups.extend(groups.iter().cloned());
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
                    walk(x, solved, excluded, groups);
                }
                if axes.is_some() {
                    groups.pop();
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, solved, excluded, groups)),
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
    walk(schedule, &mut solved, &mut excluded, &mut Vec::new());
    solved.retain(|op, _| !excluded.contains(op));
    solved
}

/// The candidates of `candidates` whose definitions read no state at
/// another element along a set of `group` (§6.13, D269): from the structure
/// of the invariant document of all of them (§5.2.2), a row `FrozenEval.
/// frozen_m` reading a column that holds a group set at an index that is
/// not the row's own index on that set (shifted, fixed or contracted, or a
/// set the row lacks) leaves out the `m`-th candidate. A definition read
/// through another observed's shows in the reader's row as well. Each
/// candidate is judged by its own row, so leaving one out changes the
/// answer for no other.
///
/// With no group sets every candidate passes.
///
/// ```
/// use earthsci_integrator_planner::{invariant::local_to_groups, model::ModelInfo};
/// use std::collections::BTreeSet;
///
/// fn ungrouped(info: &ModelInfo) {
///     let names = BTreeSet::from(["Box.q".to_string()]);
///     assert_eq!(local_to_groups(info, "eq", &names, &BTreeSet::new()).unwrap(), names);
/// }
/// ```
pub fn local_to_groups(
    info: &ModelInfo,
    op: &str,
    candidates: &BTreeSet<String>,
    group: &BTreeSet<String>,
) -> Result<BTreeSet<String>, String> {
    if group.is_empty() || candidates.is_empty() {
        return Ok(candidates.clone());
    }
    let names: Vec<&String> = candidates.iter().collect();
    #[cfg(test)]
    tests::ASKED.with(|asked| asked.borrow_mut().extend(candidates.iter().cloned()));
    let doc = invariant_document(info, op, candidates);
    let entries = crate::astdiff::document_structure(doc)?;
    let mut out = candidates.clone();
    for en in &entries {
        let b = crate::astdiff::structure_entry(en);
        if b.argument {
            continue;
        }
        let Some(m) = b
            .row
            .strip_prefix(&format!("{}.", crate::derived::FROZEN_COMPONENT))
            .and_then(|r| r.strip_prefix("frozen_"))
            .and_then(|k| k.parse::<usize>().ok())
            .filter(|&k| k >= 1 && k <= names.len())
        else {
            continue;
        };
        let row_shape = crate::algebraic::observed_shape(info, names[m - 1]);
        let col_shape = info.shapes.get(&b.col).cloned().unwrap_or_default();
        if crate::groups::reads_other_element(&b, &row_shape, &col_shape, group) {
            out.remove(names[m - 1]);
        }
    }
    Ok(out)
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
    for e in crate::model::start_expressions(flat) {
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
/// bytes), `groups` being its solves' group sets: of the candidates
/// `candidates`, those a reader defines are tested against the group sets
/// (the rest of the model is never asked about, so the work does not grow
/// with what the solve does not read). It finds the frontier of those that
/// pass in each reader, and when the union is not empty rewrites the readers to read it
/// from the invariant document and returns it with that document's bytes.
/// `None` when nothing is read from it.
pub fn apply(
    info: &ModelInfo,
    op: &str,
    candidates: &BTreeSet<String>,
    groups: &BTreeSet<Vec<String>>,
    tspan: (f64, f64),
    docs: &mut [(&str, &mut Vec<u8>)],
) -> Result<Option<InvariantOutcome>, String> {
    if candidates.is_empty() {
        return Ok(None);
    }
    let mut readers: Vec<(usize, Value)> = Vec::new();
    for (i, (kind, bytes)) in docs.iter().enumerate() {
        if READERS.contains(kind) {
            readers.push((i, serde_json::from_slice(bytes).map_err(|e| e.to_string())?));
        }
    }
    // Not the frontiers alone: when one of them fails the test, its
    // definition stays in the reader, and what that reads joins the frontier.
    let group: BTreeSet<_> = groups.iter().flatten().cloned().collect();
    let local;
    let candidates = if group.is_empty() {
        candidates
    } else {
        let defined = readers
            .iter()
            .flat_map(|(_, doc)| equation_values(doc))
            .filter_map(|eq| wire_defined(&eq["lhs"]))
            .filter_map(|name| candidates.get(name))
            .cloned()
            .collect();
        local = local_to_groups(info, op, &defined, &group)?;
        &local
    };
    let mut parsed: Vec<(usize, Value, BTreeSet<String>)> = Vec::new();
    for (i, doc) in readers {
        let f = frontier(info, &doc, candidates);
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
    // D269: each reader declares its frontier observeds as states with the
    // zero right-hand side, set at every evaluation, as handed values are
    // (§6.14).
    parsed.retain(|(_, _, f)| !f.is_empty());
    for (_, doc, f) in &mut parsed {
        crate::handed::rewrite(info, doc, f)?;
    }
    let doc = invariant_document(info, op, &used);
    for sets in groups {
        let supports = |d: &Value| crate::numeric::Program::supports_cells(info, d, tspan, sets);
        if !supports(&doc) || !parsed.iter().all(|(_, d, _)| supports(d)) {
            return Ok(None);
        }
    }
    for (i, doc, _) in parsed {
        *docs[i].1 = crate::derived::to_bytes(&doc);
    }
    Ok(Some((
        used.into_iter().collect(),
        crate::derived::to_bytes(&doc),
    )))
}

#[cfg(test)]
mod tests {
    use crate::astdiff::AstDiffBands;
    use crate::plan::{plan_in_memory, Options};
    use serde_json::{json, Value};
    use std::cell::RefCell;
    use std::collections::BTreeSet;

    thread_local! {
        /// The observeds whose structure the pass asked for on this thread.
        pub(super) static ASKED: RefCell<BTreeSet<String>> = const { RefCell::new(BTreeSet::new()) };
    }

    /// A solve in a grouped subcycle beside a component with many observeds
    /// that the solve neither changes nor reads: the pass asks for the
    /// structure of those alone that the residual document defines. It
    /// reads `q` and `s`, which fail the test: `q` reads another cell
    /// through `r`, and `s` reads one itself. What those two read, `p` and
    /// `r`, is asked for too, and `p` passes. Nothing is held, because a
    /// residual that reads another cell has no program at cells.
    #[test]
    fn only_observeds_of_the_solve_s_documents_are_tested() {
        let faq = |e: Value| json!({"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "k"}}, "expr": e});
        let ix = |x: &str| json!({"op": "index", "args": [x, "i"]});
        let first = json!({"op": "index", "args": ["x", 1]});
        let d = |x: &str| faq(json!({"op": "D", "args": [ix(x)], "wrt": "t"}));
        let array = json!({"type": "unknown", "shape": ["k"]});
        let box_ = json!({
            "variables": {
                "x": {"type": "unknown", "shape": ["k"], "default": 0.5},
                "z": {"type": "unknown", "shape": ["k"], "default": 0.5},
                "p": array, "q": array, "r": array, "s": array
            },
            "equations": [
                {"lhs": d("x"), "rhs": faq(json!({"op": "*", "args": [-0.5, ix("x")]}))},
                {"lhs": "p", "rhs": faq(json!({"op": "exp", "args": [ix("x")]}))},
                {"lhs": "r", "rhs": faq(json!({"op": "*", "args": [first, ix("x")]}))},
                {"lhs": "q", "rhs": faq(json!({"op": "+", "args": [1.0, ix("r")]}))},
                {"lhs": "s", "rhs": faq(json!({"op": "*", "args": [first, ix("p")]}))},
                {"lhs": faq(json!({"op": "-", "args": [{"op": "*", "args": [ix("q"), ix("z")]}, ix("s")]})), "rhs": 0.0}
            ]
        });
        let unread = 50;
        let mut air = json!({
            "variables": {"a": {"type": "unknown", "shape": ["k"], "default": 1.0}},
            "equations": [{"lhs": d("a"), "rhs": faq(json!({"op": "*", "args": [-0.5, ix("a")]}))}]
        });
        for m in 0..unread {
            air["variables"][format!("o{m}")] = array.clone();
            let eq = json!({"lhs": format!("o{m}"), "rhs": faq(json!({"op": "exp", "args": [ix("a")]}))});
            air["equations"].as_array_mut().unwrap().push(eq);
        }
        let model = json!({
            "esm": "2.1.0", "metadata": {"name": "beside"},
            "index_sets": {"k": {"kind": "interval", "size": 3}},
            "models": {"Box": box_, "Air": air},
            "solver": {"time_span": {"start": 0, "end": 1}}
        });
        let config = json!({
            "esm_integrator": "0.1.0", "model": "beside.esm",
            "operators": {"eq": {"select": {"variables": ["Box.z"]}}},
            "step": {"dt": 0.25},
            "schedule": {"sequence": [
                {"leaf": "default_pointwise", "alg": "ForwardEuler", "dt": "step"},
                {"subcycle": {"solve": "eq", "unknowns": ["Box.z"], "method": {"newton": {}}},
                 "group": ["k"], "limits": [{"max": 0.25}]}
            ]}
        });
        ASKED.with(|asked| asked.borrow_mut().clear());
        let planned = plan_in_memory(
            "beside.run.json",
            config.to_string().as_bytes(),
            model.to_string().as_bytes(),
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        let asked: Vec<String> = ASKED.with(|asked| asked.borrow().iter().cloned().collect());
        assert_eq!(asked, ["Box.p", "Box.q", "Box.r", "Box.s"]);
        let passed = super::local_to_groups(
            &planned.model,
            "eq",
            &asked.into_iter().collect(),
            &BTreeSet::from(["k".to_string()]),
        );
        assert_eq!(passed.unwrap(), BTreeSet::from(["Box.p".to_string()]));
        assert!(planned.plan_json()["operators"]["eq"]
            .get("invariant")
            .is_none());
    }
}
