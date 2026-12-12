//! The run's pure outputs and the states each error-controlled integration
//! leaves out of its error norm (spec/plan.md §7.1, spec/methods.md §7 and
//! §18.3, D213).
//!
//! A **consumer** reads names and, unless it is a root, writes variables:
//! each term (its dependent variable), each map operator (its targets), and
//! the roots: the algebraic equations, the frozen observeds of the
//! algebraic operators, every model name a schedule node of the run config
//! writes outside its children, `control`, `domain` and `tolerance` (but
//! `tolerance.hold` and `tolerance.locate`), and every model name of
//! `step` and `adjoint`. A consumer reads the names it references with the
//! names the referenced observeds' definitions reference, transitively.
//! The **pure outputs** are the largest set of states whose every reader is
//! a non-root consumer that writes only pure outputs: no root reads one,
//! and none is read, directly or through other states, by its own
//! evolution or by a state that is not one. They are found by peeling: a
//! state no root reads and whose readers all write only states already
//! peeled is peeled, until none is.

use crate::model::{collect_strings, ModelInfo};
use crate::plan::Planned;
use crate::schedule::{frozen_ops, Kind, Node};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The model names `v` holds anywhere (states, parameters, observeds and
/// the flattened model's other variables), as strings.
fn names_of(info: &ModelInfo, v: &Value, out: &mut BTreeSet<String>) {
    collect_strings(v, &mut |s| {
        if info.is_name(s) {
            out.insert(s.to_string());
        }
    });
}

/// The model names a schedule node writes outside its children,
/// `control`, `domain` and `tolerance`, and in `tolerance.hold` and
/// `tolerance.locate`: what its limits, held, frozen and solved observeds,
/// increments and switches read.
fn node_names(info: &ModelInfo, n: &Node, out: &mut BTreeSet<String>) {
    for (k, v) in &n.value {
        match k.as_str() {
            "id" | "sequence" | "strang" | "subcycle" | "every" | "control" | "domain" => {}
            "tolerance" => {
                for h in ["hold", "locate"] {
                    if let Some(x) = v.get(h) {
                        names_of(info, x, out);
                    }
                }
            }
            _ => names_of(info, v, out),
        }
    }
}

/// The run's pure outputs, in code-point order (D213).
pub fn pure_outputs(p: &Planned) -> BTreeSet<String> {
    let info = &p.model;
    // Consumers: (writes, reads); a root writes nothing.
    let mut consumers: Vec<(BTreeSet<String>, BTreeSet<String>)> = Vec::new();
    for t in &p.terms {
        consumers.push((
            [t.variable.clone()].into_iter().collect(),
            info.close_over_observeds(&t.names),
        ));
    }
    for m in p.maps.values() {
        if let Some(Value::Object(map)) = m.get("map") {
            let targets: BTreeSet<String> = map.keys().cloned().collect();
            let sources: BTreeSet<String> = map
                .values()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            consumers.push((targets, info.close_over_observeds(&sources)));
        }
    }
    let mut roots = BTreeSet::new();
    for op in p.operators.values() {
        for r in &op.residuals {
            roots.extend(r.reads.iter().cloned());
        }
        roots.extend(op.frozen.iter().cloned());
    }
    for n in p.schedule.preorder() {
        node_names(info, n, &mut roots);
    }
    for k in ["step", "adjoint"] {
        if let Some(v) = p.run_config.value.get(k) {
            names_of(info, v, &mut roots);
        }
    }
    let roots = info.close_over_observeds(&roots);
    // Each state's readers.
    let mut readers: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, (_, reads)) in consumers.iter().enumerate() {
        for r in reads {
            readers.entry(r.as_str()).or_default().push(i);
        }
    }
    let mut dead: BTreeSet<String> = BTreeSet::new();
    loop {
        let mut changed = false;
        for s in &info.states {
            if dead.contains(s) || roots.contains(s) {
                continue;
            }
            let peel = readers.get(s.as_str()).into_iter().flatten().all(|&i| {
                let w = &consumers[i].0;
                !w.is_empty() && w.iter().all(|x| dead.contains(x))
            });
            if peel {
                dead.insert(s.clone());
                changed = true;
            }
        }
        if !changed {
            return dead;
        }
    }
}

/// The states of a leaf (or coupled node) the resolved node `n` advances:
/// its operators' writes and its frozen operators'.
fn leaf_states(p: &Planned, n: &Node) -> BTreeSet<String> {
    let Kind::Leaf { ops, .. } = &n.kind else {
        return BTreeSet::new();
    };
    ops.iter()
        .cloned()
        .chain(frozen_ops(n).into_iter().map(|(o, _)| o))
        .filter_map(|o| p.operators.get(&o))
        .flat_map(|o| o.writes.iter().cloned())
        .collect()
}

/// The pure outputs among `states`, unless they are all of them (then the
/// integration keeps them all) or `states` is empty.
fn left_out(states: &BTreeSet<String>, outputs: &BTreeSet<String>) -> Vec<String> {
    let out: Vec<String> = states.intersection(outputs).cloned().collect();
    if out.len() == states.len() {
        Vec::new()
    } else {
        out
    }
}

/// Whether the run config opts the node's `key` (`control` or
/// `tolerance`) into keeping the pure outputs (`error_outputs: true`).
fn keeps_outputs(n: &Node, key: &str) -> bool {
    n.value
        .get(key)
        .and_then(|c| c.get("error_outputs"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Writes `uncontrolled` (D213) into the resolved schedule `v` of node `n`:
/// on each leaf's and coupled node's `control`, the pure outputs among its
/// states, and on each subcycle's `tolerance`, those among the states the
/// child's leaves advance, unless the node opts out with `error_outputs`
/// or the pure outputs would be all of them.
pub fn mark(p: &Planned, n: &Node, v: &mut Value, outputs: &BTreeSet<String>) {
    let Some(obj) = v.as_object_mut() else {
        return;
    };
    let put = |obj: &mut Map<String, Value>, key: &str, list: Vec<String>| {
        if list.is_empty() {
            return;
        }
        if let Some(Value::Object(c)) = obj.get_mut(key) {
            c.insert("uncontrolled".into(), serde_json::json!(list));
        }
    };
    match &n.kind {
        Kind::Leaf { .. } if !keeps_outputs(n, "control") => {
            put(obj, "control", left_out(&leaf_states(p, n), outputs));
        }
        Kind::Sequence(children) | Kind::Strang(children) => {
            let key = if matches!(n.kind, Kind::Sequence(_)) {
                "sequence"
            } else {
                "strang"
            };
            if let Some(Value::Array(list)) = obj.get_mut(key) {
                for (c, cv) in children.iter().zip(list.iter_mut()) {
                    mark(p, c, cv, outputs);
                }
            }
        }
        Kind::Subcycle(child) | Kind::Every(child) => {
            let key = if matches!(n.kind, Kind::Subcycle(_)) {
                "subcycle"
            } else {
                "every"
            };
            if let Some(cv) = obj.get_mut(key) {
                mark(p, child, cv, outputs);
            }
            if key == "subcycle" && !keeps_outputs(n, "tolerance") {
                let states: BTreeSet<String> = child
                    .leaves()
                    .into_iter()
                    .flat_map(|l| leaf_states(p, l))
                    .collect();
                put(obj, "tolerance", left_out(&states, outputs));
            }
        }
        _ => {}
    }
}
