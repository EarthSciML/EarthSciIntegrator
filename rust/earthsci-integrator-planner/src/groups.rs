//! Subcycles with `group` or `tolerance` (spec/run-config.md §4.8 and §8
//! rule 23, spec/plan.md §7.1, D196): the structural checks, the variables
//! a subcycle's child writes and their group dimensions, and the coupling
//! test, which reads only the planner's structure information.

use crate::error::{codes, ptr, refuse, Result};
use crate::locality::{BandEntry, RowIdx};
use crate::model::ModelInfo;
use crate::operators::Operator;
use crate::schedule::{Kind, Node};
use earthsci_ast::Expr;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// Whether `n` is a subcycle with `group` or `tolerance`.
pub fn is_grouped(n: &Node) -> bool {
    matches!(n.kind, Kind::Subcycle(_))
        && (n.value.contains_key("group") || n.value.contains_key("tolerance"))
}

/// A subcycle's `group` index sets, as written; empty without `group`.
pub fn group_sets(n: &Node) -> Vec<String> {
    n.value
        .get("group")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

/// The variables the nodes of `child` write, in code-point order: a leaf's
/// operators' writes, its `frozen` operators' included, a solve's unknowns,
/// a map's targets.
pub fn child_writes(
    child: &Node,
    ops: &BTreeMap<String, Operator>,
    maps: &BTreeMap<String, Value>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for n in child.preorder() {
        match &n.kind {
            Kind::Leaf { ops: names, .. } => {
                let frozen = crate::schedule::frozen_ops(n).into_iter().map(|(o, _)| o);
                for o in names.iter().cloned().chain(frozen) {
                    if let Some(op) = ops.get(&o) {
                        out.extend(op.writes.iter().cloned());
                    }
                }
            }
            Kind::Solve => {
                out.extend(
                    n.value
                        .get("unknowns")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .map(str::to_string),
                );
                // D221: a relax method's last_pass targets.
                if let Some(m) = n
                    .value
                    .get("method")
                    .and_then(|m| m.get("relax"))
                    .and_then(|r| r.get("last_pass"))
                    .and_then(Value::as_object)
                {
                    out.extend(m.keys().cloned());
                }
            }
            Kind::Map => {
                let o = n.value["map"].as_str().unwrap_or_default();
                if let Some(Value::Object(m)) = maps.get(o).and_then(|e| e.get("map")) {
                    out.extend(m.keys().cloned());
                }
            }
            _ => {}
        }
    }
    out
}

/// The shape of a written variable: a state's, else none (a scalar
/// parameter target).
fn written_shape<'a>(info: &'a ModelInfo, v: &str) -> &'a [String] {
    info.shapes.get(v).map(Vec::as_slice).unwrap_or_default()
}

/// The 1-based positions in `shape` of the sets of `group`, in its order;
/// `None` when some set is not at exactly one dimension.
pub fn group_positions(shape: &[String], group: &[String]) -> Option<Vec<usize>> {
    group
        .iter()
        .map(|x| {
            let at: Vec<usize> = shape
                .iter()
                .enumerate()
                .filter(|(_, s)| *s == x)
                .map(|(d, _)| d + 1)
                .collect();
            (at.len() == 1).then(|| at[0])
        })
        .collect()
}

/// `group_dims` of the resolved subcycle (spec/plan.md §7.1): each variable
/// its child writes to the positions of the group sets in its shape.
pub fn group_dims(
    n: &Node,
    info: &ModelInfo,
    ops: &BTreeMap<String, Operator>,
    maps: &BTreeMap<String, Value>,
) -> serde_json::Map<String, Value> {
    let Kind::Subcycle(child) = &n.kind else {
        return serde_json::Map::new();
    };
    let group = group_sets(n);
    child_writes(child, ops, maps)
        .into_iter()
        .map(|v| {
            let pos = group_positions(written_shape(info, &v), &group).unwrap_or_default();
            (v, serde_json::json!(pos))
        })
        .collect()
}

/// Rule 23's structural checks (spec/plan.md §7.1 "Groups and tolerance"),
/// each subcycle with `group` or `tolerance` in tree order.
pub fn check(
    root: &Node,
    info: &ModelInfo,
    ops: &BTreeMap<String, Operator>,
    maps: &BTreeMap<String, Value>,
) -> Result<()> {
    for n in root.preorder() {
        if !is_grouped(n) {
            continue;
        }
        let Kind::Subcycle(child) = &n.kind else {
            continue;
        };
        let group = group_sets(n);
        let mut seen = BTreeSet::new();
        for (i, x) in group.iter().enumerate() {
            let at = ptr(&n.key_ptr("group"), i);
            if !info.index_sets.contains_key(x.as_str()) {
                return Err(refuse(
                    codes::NAME_UNRESOLVED,
                    at,
                    format!("the group entry {x} is not an index set of the model"),
                ));
            }
            if !seen.insert(x) {
                return Err(refuse(
                    codes::SUBCYCLE_GROUP_INVALID,
                    at,
                    format!("the group names the index set {x} twice"),
                ));
            }
        }
        for c in child.preorder() {
            let allowed = match &c.kind {
                Kind::Sequence(_) | Kind::Strang(_) | Kind::Solve | Kind::Map => true,
                Kind::Leaf { coupled, .. } => !coupled,
                Kind::Subcycle(_) => c.value.contains_key("n"),
                Kind::Every(_) | Kind::SplitExplicit => false,
            };
            if !allowed {
                return Err(refuse(
                    codes::SUBCYCLE_GROUP_INVALID,
                    c.pointer.clone(),
                    format!(
                        "node {} in the child of subcycle {}, which has group or tolerance: its child holds only sequence, strang, leaf, solve, map and fixed-n subcycle nodes",
                        c.id(),
                        n.id()
                    ),
                ));
            }
            if !group.is_empty() && c.value.contains_key("uses_increment") {
                return Err(refuse(
                    codes::SUBCYCLE_GROUP_INVALID,
                    c.key_ptr("uses_increment"),
                    "uses_increment may read another group's state through its parameter binding",
                ));
            }
            let scope = c
                .value
                .get("control")
                .and_then(|x| x.get("dt_scope"))
                .and_then(Value::as_str);
            if let Some(s @ ("cell" | "shard")) = scope {
                return Err(refuse(
                    codes::SUBCYCLE_GROUP_INVALID,
                    ptr(&c.key_ptr("control"), "dt_scope"),
                    format!(
                        "leaf {} in the child of subcycle {}, which has group or tolerance, has dt_scope \"{s}\": the subcycle chooses its substeps",
                        c.id(),
                        n.id()
                    ),
                ));
            }
        }
        if !group.is_empty() {
            for v in child_writes(child, ops, maps) {
                if group_positions(written_shape(info, &v), &group).is_none() {
                    return Err(refuse(
                        codes::SUBCYCLE_GROUP_INVALID,
                        n.key_ptr("group"),
                        format!(
                            "{v}, which the child of subcycle {} writes, does not hold each of the group's index sets {group:?} at exactly one dimension",
                            n.id()
                        ),
                    ));
                }
            }
        }
        let Some(tol) = n.value.get("tolerance") else {
            continue;
        };
        if child.leaves().is_empty() {
            return Err(refuse(
                codes::SUBCYCLE_GROUP_INVALID,
                n.key_ptr("tolerance"),
                format!(
                    "subcycle {} has tolerance and no leaf in its child: the error estimate is measured on the states its leaves write",
                    n.id()
                ),
            ));
        }
        if let Some(Value::Object(a)) = tol.get("abstol") {
            for k in a.keys().collect::<BTreeSet<_>>() {
                if !info.is_state(k) {
                    return Err(refuse(
                        codes::NAME_WRONG_KIND,
                        ptr(&ptr(&n.key_ptr("tolerance"), "abstol"), k),
                        format!("the tolerance's abstol key {k} is not a state"),
                    ));
                }
            }
        }
        crate::abstol::check_names(n, info)?;
    }
    Ok(())
}

/// One source of dependence bands of a grouped subcycle: the pointer a
/// coupling refuses at, the bands, and the shape of each row variable that
/// is not a model state (a document's `FrozenEval.frozen_k`).
pub struct Dependence {
    pub pointer: String,
    pub bands: Vec<BandEntry>,
    pub row_shapes: BTreeMap<String, Vec<String>>,
}

/// The coupling test (spec/plan.md §7.1, D196) of one subcycle with group
/// `group` whose child writes `written`: the first band, in the order of
/// `deps`, whose column is a written variable and which reads an element of
/// another group than its row's, refuses at its source's pointer.
pub fn check_coupling(
    subcycle: &str,
    group: &[String],
    written: &BTreeSet<String>,
    deps: &[Dependence],
    info: &ModelInfo,
) -> Result<()> {
    for d in deps {
        for b in &d.bands {
            if b.argument || !written.contains(&b.col) {
                continue;
            }
            let row_shape = d
                .row_shapes
                .get(&b.row)
                .map(Vec::as_slice)
                .unwrap_or_else(|| written_shape(info, &b.row));
            if !same_group(b, row_shape, written_shape(info, &b.col), group) {
                return Err(refuse(
                    codes::SUBCYCLE_GROUP_COUPLED,
                    d.pointer.clone(),
                    format!(
                        "in subcycle {subcycle}, {} reads {} at another element of the group sets {group:?}: this node or limit couples two groups",
                        b.row, b.col
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Whether a band reads its column only at its row's group: for each group
/// set, the row index at the row's dimension holding it and the column
/// index at the column's dimension holding it are the same index name (not
/// contracted) or the same fixed integer.
fn same_group(b: &BandEntry, row_shape: &[String], col_shape: &[String], group: &[String]) -> bool {
    let (Some(rp), Some(cp)) = (
        group_positions(row_shape, group),
        group_positions(col_shape, group),
    ) else {
        return false;
    };
    rp.iter().zip(&cp).all(|(&r, &c)| {
        let (Some(ri), Some(ci)) = (b.row_idx.get(r - 1), b.col_idx.get(c - 1)) else {
            return false;
        };
        match ri {
            RowIdx::Name(name) => {
                matches!(ci, Expr::Variable(v) if v == name)
                    && !b.contracted.iter().any(|(k, _, _)| k == name)
            }
            RowIdx::Fixed(k) => crate::locality::int_const(ci) == Some(*k),
        }
    })
}

/// Whether a band reads its column at another element than its row's along
/// a set of `group` (§6.13, D269): for each set the column holds, the row
/// must hold it at exactly one dimension and read the column there at the
/// same index name (not contracted) or the same fixed integer.
pub fn reads_other_element(
    b: &BandEntry,
    row_shape: &[String],
    col_shape: &[String],
    group: &BTreeSet<String>,
) -> bool {
    group.iter().any(|x| {
        let Some(cp) = group_positions(col_shape, std::slice::from_ref(x)) else {
            // A column without the set reads none of its elements; one with it
            // twice is read along it.
            return col_shape.iter().any(|s| s == x);
        };
        let Some(rp) = group_positions(row_shape, std::slice::from_ref(x)) else {
            return true;
        };
        let (Some(ri), Some(ci)) = (b.row_idx.get(rp[0] - 1), b.col_idx.get(cp[0] - 1)) else {
            return true;
        };
        match ri {
            RowIdx::Name(name) => {
                !(matches!(ci, Expr::Variable(v) if v == name)
                    && !b.contracted.iter().any(|(k, _, _)| k == name))
            }
            RowIdx::Fixed(k) => crate::locality::int_const(ci) != Some(*k),
        }
    })
}
