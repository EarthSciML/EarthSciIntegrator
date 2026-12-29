//! Named absolute tolerances (spec/run-config.md §4.2): a `control.abstol` or
//! a subcycle's `tolerance.abstol` that names a parameter or an observed
//! instead of giving a number.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Map, Value};

use crate::algebraic::observed_shape;
use crate::error::{codes, ptr, refuse, Result};
use crate::groups::group_positions;
use crate::model::ModelInfo;
use crate::operators::Operator;
use crate::schedule::{Kind, Node};

/// The `abstol` entries of a node, a leaf's `control`'s or a subcycle's
/// `tolerance`'s, that name a model value: the entry's pointer, the state it
/// is the tolerance of (`None` for every one) and the name, states in
/// code-point order.
pub fn named(n: &Node) -> Vec<(String, Option<&str>, &str)> {
    let key = match n.kind {
        Kind::Leaf { .. } => "control",
        Kind::Subcycle(_) => "tolerance",
        _ => return Vec::new(),
    };
    let at = ptr(&n.key_ptr(key), "abstol");
    match n.value.get(key).and_then(|c| c.get("abstol")) {
        Some(Value::String(v)) => vec![(at, None, v)],
        Some(Value::Object(m)) => m
            .iter()
            .collect::<BTreeMap<_, _>>()
            .into_iter()
            .filter_map(|(k, v)| Some((ptr(&at, k), Some(k.as_str()), v.as_str()?)))
            .collect(),
        _ => Vec::new(),
    }
}

/// The names of a node's `abstol`, in code-point order.
pub fn node_names(n: &Node) -> BTreeSet<String> {
    named(n).into_iter().map(|(_, _, v)| v.into()).collect()
}

/// Every name an `abstol` of the schedule gives, in code-point order.
pub fn names(root: &Node) -> BTreeSet<String> {
    root.preorder().into_iter().flat_map(node_names).collect()
}

/// Rule 2: each name is a parameter's or an observed's.
pub fn check_names(n: &Node, info: &ModelInfo) -> Result<()> {
    for (at, _, v) in named(n) {
        if !info.is_name(v) {
            return Err(refuse(
                codes::NAME_UNRESOLVED,
                at,
                format!("{v} is not a name of the flattened model"),
            ));
        }
        if !info.is_parameter(v) && !info.is_observed(v) {
            return Err(refuse(
                codes::NAME_WRONG_KIND,
                at,
                format!("{v} is a state; a named abstol is a parameter or an observed"),
            ));
        }
    }
    Ok(())
}

/// The index sets of a parameter or an observed.
pub fn value_shape(info: &ModelInfo, v: &str) -> Vec<String> {
    if info.is_observed(v) {
        observed_shape(info, v)
    } else {
        info.array_shapes.get(v).cloned().unwrap_or_default()
    }
}

/// The states a node's tolerance is measured on: a leaf's, or those a
/// subcycle's child's leaves write.
fn states(n: &Node, ops: &BTreeMap<String, Operator>, info: &ModelInfo) -> BTreeSet<String> {
    n.leaves()
        .into_iter()
        .flat_map(|l| {
            let named = match &l.kind {
                Kind::Leaf { ops, .. } => ops.clone(),
                _ => Vec::new(),
            };
            let frozen = crate::schedule::frozen_ops(l).into_iter().map(|(o, _)| o);
            named.into_iter().chain(frozen).collect::<Vec<_>>()
        })
        .filter_map(|o| ops.get(&o))
        .flat_map(|o| o.writes.iter().cloned())
        .filter(|s| info.is_state(s))
        .collect()
}

/// Each named entry's states with the value's positions in the state's
/// shape, or the state that does not fit it.
type Placed<'a> = (String, &'a str, String, Option<Vec<usize>>);

fn placed<'a>(n: &'a Node, ops: &BTreeMap<String, Operator>, info: &ModelInfo) -> Vec<Placed<'a>> {
    let mut out = Vec::new();
    for (at, state, v) in named(n) {
        let shape = value_shape(info, v);
        let of = match state {
            Some(s) => BTreeSet::from([s.to_string()]),
            None => states(n, ops, info),
        };
        for s in of {
            let dims = info.shapes.get(&s).map_or(&[][..], Vec::as_slice);
            let at_dims = group_positions(dims, &shape);
            out.push((at.clone(), v, s, at_dims));
        }
    }
    out
}

/// Rule 25: every index set of a named value is an index set of each state
/// it is the tolerance of, at exactly one dimension.
pub fn check(root: &Node, ops: &BTreeMap<String, Operator>, info: &ModelInfo) -> Result<()> {
    for n in root.preorder() {
        for (at, v, s, dims) in placed(n, ops, info) {
            if dims.is_none() {
                return Err(refuse(
                    codes::ABSTOL_INVALID,
                    at,
                    format!(
                        "the absolute tolerance {v} is over {:?}, and {s} does not hold each of these index sets at exactly one dimension",
                        value_shape(info, v)
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// `abstol_dims` of a resolved `control` or `tolerance` (spec/plan.md §7.1):
/// each state with a named tolerance to the dimensions (1-based) of its shape
/// that hold the value's index sets, in the value's order. `None` when no
/// entry is a name.
pub fn dims(n: &Node, ops: &BTreeMap<String, Operator>, info: &ModelInfo) -> Option<Value> {
    let m: Map<String, Value> = placed(n, ops, info)
        .into_iter()
        .map(|(_, _, s, d)| (s, json!(d.unwrap_or_default())))
        .collect();
    (!m.is_empty()).then_some(Value::Object(m))
}
