//! Held inputs (spec/plan.md §5.4.1, D165): the observeds an operator
//! reads that belong to an operator its node does not advance. They are
//! held at their value at the start of the node's step and are constants
//! of the operator's Jacobian.

use crate::error::{codes, ptr, refuse, Result};
use crate::model::ModelInfo;
use crate::operators::{strings, Operator};
use crate::runconfig::RunConfig;
use crate::schedule::{Kind, Node};
use crate::terms::Term;
use std::collections::{BTreeMap, BTreeSet};

/// A component `c` of a selector covers component `p` (§5.1.2).
fn covers(c: &str, p: &str) -> bool {
    p == c || (p.starts_with(c) && p[c.len()..].starts_with('.'))
}

/// The component of a flattened name: the name without its last segment.
fn component_of(name: &str) -> &str {
    name.rsplit_once('.').map_or("", |(c, _)| c)
}

/// The owners of every observed: the term operators whose `components`
/// selector covers the observed's component (§5.4.1).
struct Owners {
    /// (operator, component) for every component of every term operator's
    /// `components` selector.
    pairs: Vec<(String, String)>,
}

impl Owners {
    fn new(rc: &RunConfig, ops: &BTreeMap<String, Operator>) -> Owners {
        let mut pairs = Vec::new();
        for (name, op) in ops {
            if op.is_algebraic() || op.is_default {
                continue;
            }
            let at = format!("{}/select/components", ptr("/operators", name));
            for c in strings(rc.at(&at)).unwrap_or_default() {
                pairs.push((name.clone(), c.to_string()));
            }
        }
        Owners { pairs }
    }

    /// The operators owning observed `o`.
    fn of(&self, o: &str) -> BTreeSet<&str> {
        let p = component_of(o);
        self.pairs
            .iter()
            .filter(|(_, c)| covers(c, p))
            .map(|(n, _)| n.as_str())
            .collect()
    }
}

/// The held observeds of operator `op` in a node advancing `advanced`
/// (§5.4.1): following the names its terms read through observed
/// definitions, each observed owned by some operator and by none of
/// `advanced` is held and not followed further. Code-point order.
fn held_of(
    info: &ModelInfo,
    defs: &BTreeMap<String, Vec<&earthsci_ast::Expr>>,
    owners: &Owners,
    op: &Operator,
    terms: &[Term],
    advanced: &BTreeSet<&str>,
) -> BTreeSet<String> {
    let mut held = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut todo: Vec<String> = op
        .terms
        .iter()
        .flat_map(|&i| terms[i].names.iter().cloned())
        .collect();
    while let Some(n) = todo.pop() {
        if !seen.insert(n.clone()) {
            continue;
        }
        let Some(ds) = defs.get(&n) else {
            continue;
        };
        let own = owners.of(&n);
        if !own.is_empty() && own.iter().all(|o| !advanced.contains(o)) {
            held.insert(n);
            continue;
        }
        for d in ds {
            todo.extend(info.names_in(d));
        }
    }
    held
}

/// Every right-hand side defining each observed, in equation order (any
/// left-hand side spelling: bare, indexed or in a `faq`).
fn definitions(info: &ModelInfo) -> BTreeMap<String, Vec<&earthsci_ast::Expr>> {
    let mut out: BTreeMap<String, Vec<&earthsci_ast::Expr>> = BTreeMap::new();
    for eq in &info.flat.equations {
        if let Some(o) = crate::model::defined_observed(&eq.lhs) {
            if info.is_observed(o) {
                out.entry(o.to_string()).or_default().push(&eq.rhs);
            }
        }
    }
    out
}

/// `names` and every name the definitions of the observeds among them read,
/// transitively, through every definition.
fn closure(
    info: &ModelInfo,
    defs: &BTreeMap<String, Vec<&earthsci_ast::Expr>>,
    names: BTreeSet<String>,
) -> BTreeSet<String> {
    let mut out = names.clone();
    let mut todo: Vec<String> = names.into_iter().collect();
    while let Some(n) = todo.pop() {
        for d in defs.get(&n).into_iter().flatten() {
            for m in info.names_in(d) {
                if out.insert(m.clone()) {
                    todo.push(m);
                }
            }
        }
    }
    out
}

/// Every term operator's held observeds (§5.4.1, D165), for the operators
/// that have some. An operator advanced by two nodes whose held sets
/// differ, and a held observed an `ic` equation reads (directly or through
/// observeds), are `unsupported_held_inputs` (rule 16).
pub fn held_inputs(
    rc: &RunConfig,
    info: &ModelInfo,
    ops: &BTreeMap<String, Operator>,
    terms: &[Term],
    root: &Node,
) -> Result<BTreeMap<String, Vec<String>>> {
    let owners = Owners::new(rc, ops);
    let mut out: BTreeMap<String, (BTreeSet<String>, String)> = BTreeMap::new();
    if owners.pairs.is_empty() {
        return Ok(BTreeMap::new());
    }
    let defs = definitions(info);
    for n in root.preorder() {
        let Kind::Leaf { ops: names, .. } = &n.kind else {
            continue;
        };
        let advanced: BTreeSet<&str> = names.iter().map(String::as_str).collect();
        for name in names {
            let Some(op) = ops.get(name) else { continue };
            if op.is_algebraic() {
                continue;
            }
            let h = held_of(info, &defs, &owners, op, terms, &advanced);
            match out.get(name) {
                Some((prev, at)) if *prev != h => {
                    return Err(refuse(
                        codes::UNSUPPORTED_HELD_INPUTS,
                        &n.pointer,
                        format!(
                            "operator {name} is advanced here and at {at} with different held observeds ({} here, {} there); an operator holds one set (spec/plan.md §5.4.1)",
                            list(&h),
                            list(prev)
                        ),
                    ));
                }
                Some(_) => {}
                None => {
                    out.insert(name.clone(), (h, n.pointer.clone()));
                }
            }
        }
    }
    // A held observed must not start a state: every document builds the
    // same initial state from its `ic` equations (§6.1.2).
    let mut ic_names = BTreeSet::new();
    for (_, e) in &info.flat.field_ics {
        ic_names.extend(info.names_in(e));
    }
    let ic_reach = closure(info, &defs, ic_names);
    for (name, (h, at)) in &out {
        if let Some(o) = h.iter().find(|o| ic_reach.contains(*o)) {
            return Err(refuse(
                codes::UNSUPPORTED_HELD_INPUTS,
                at,
                format!(
                    "operator {name} holds observed {o}, which an ic equation reads; a held observed that starts a state is not specified (spec/plan.md §5.4.1)"
                ),
            ));
        }
    }
    Ok(out
        .into_iter()
        .filter(|(_, (h, _))| !h.is_empty())
        .map(|(n, (h, _))| (n, h.into_iter().collect()))
        .collect())
}

fn list(h: &BTreeSet<String>) -> String {
    if h.is_empty() {
        "none".into()
    } else {
        h.iter().cloned().collect::<Vec<_>>().join(", ")
    }
}
