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
/// `advanced` is held and not followed further, and so is each observed of
/// `frozen`, the node's `freeze` list (D189), whoever owns it. Code-point
/// order.
fn held_of(
    info: &ModelInfo,
    defs: &BTreeMap<String, Vec<&earthsci_ast::Expr>>,
    owners: &Owners,
    op: &Operator,
    terms: &[Term],
    advanced: &BTreeSet<&str>,
    frozen: &BTreeSet<String>,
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
        // D189: an observed the node's `freeze` names is held, whoever owns it.
        if frozen.contains(&n) {
            held.insert(n);
            continue;
        }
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

/// The observeds of `named` that operator `op`'s terms read, directly or
/// through observed definitions, not followed past a named one: a
/// `split_explicit` node's `hold` (D176). Code-point order.
fn named_of(
    info: &ModelInfo,
    defs: &BTreeMap<String, Vec<&earthsci_ast::Expr>>,
    op: &Operator,
    terms: &[Term],
    named: &BTreeSet<String>,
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
        if named.contains(&n) {
            held.insert(n);
            continue;
        }
        for d in defs.get(&n).into_iter().flatten() {
            todo.extend(info.names_in(d));
        }
    }
    held
}

/// The observeds of `named` that the definitions of `from` read, directly
/// or through observed definitions, not followed past a named one: the
/// `hold` entries a `lag` entry's value is computed from (D177).
fn named_from(
    info: &ModelInfo,
    defs: &BTreeMap<String, Vec<&earthsci_ast::Expr>>,
    from: &BTreeSet<String>,
    named: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut held = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut todo: Vec<String> = from
        .iter()
        .flat_map(|o| defs.get(o).into_iter().flatten())
        .flat_map(|d| info.names_in(d))
        .collect();
    while let Some(n) = todo.pop() {
        if !seen.insert(n.clone()) {
            continue;
        }
        if named.contains(&n) {
            held.insert(n);
            continue;
        }
        for d in defs.get(&n).into_iter().flatten() {
            todo.extend(info.names_in(d));
        }
    }
    held
}

/// A `leaf` or `coupled` node's `freeze` list (D189), with each entry's
/// pointer.
fn leaf_freeze(n: &Node) -> Vec<(String, String)> {
    let Some(list) = n.value.get("freeze").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    let at = n.key_ptr("freeze");
    list.iter()
        .enumerate()
        .filter_map(|(i, v)| v.as_str().map(|s| (s.to_string(), ptr(&at, i))))
        .collect()
}

/// A subcycle's `tolerance.hold` list (D209), with each entry's pointer.
fn tolerance_hold(n: &Node) -> Vec<(String, String)> {
    let Some(list) = n
        .value
        .get("tolerance")
        .and_then(|t| t.get("hold"))
        .and_then(serde_json::Value::as_array)
    else {
        return Vec::new();
    };
    let at = ptr(&n.key_ptr("tolerance"), "hold");
    list.iter()
        .enumerate()
        .filter_map(|(i, v)| v.as_str().map(|s| (s.to_string(), ptr(&at, i))))
        .collect()
}

/// Per leaf node (by path), each subcycle it is in that has
/// `tolerance.hold` entries (by path), with those entries (D209).
fn trial_holds(root: &Node) -> BTreeMap<String, Vec<(String, BTreeSet<String>)>> {
    let mut out: BTreeMap<String, Vec<(String, BTreeSet<String>)>> = BTreeMap::new();
    for n in root.preorder() {
        let hold = tolerance_hold(n);
        if hold.is_empty() {
            continue;
        }
        let names: BTreeSet<String> = hold.into_iter().map(|(o, _)| o).collect();
        for d in n.preorder() {
            if matches!(d.kind, Kind::Leaf { .. }) {
                out.entry(d.path.clone())
                    .or_default()
                    .push((n.path.clone(), names.clone()));
            }
        }
    }
    out
}

/// A `split_explicit` node's `hold` list (D176), with each entry's pointer.
fn split_hold(n: &Node) -> Vec<(String, String)> {
    split_list(n, "hold")
}

/// A `split_explicit` node's `hold_first` list (D197), with each entry's
/// pointer.
fn split_hold_first(n: &Node) -> Vec<(String, String)> {
    split_list(n, "hold_first")
}

/// A `split_explicit` node's `lag` list (D177), with each entry's pointer.
fn split_lag(n: &Node) -> Vec<(String, String)> {
    split_list(n, "lag")
}

/// A `split_explicit` node's `carry` list (D177), with each entry's pointer.
fn split_carry(n: &Node) -> Vec<(String, String)> {
    split_list(n, "carry")
}

/// A `split_explicit` node's `average` list (D178), with each entry's
/// pointer.
fn split_average(n: &Node) -> Vec<(String, String)> {
    split_list(n, "average")
}

/// A `split_explicit` node's `step_start` list (D181), with each entry's
/// pointer.
fn split_step_start(n: &Node) -> Vec<(String, String)> {
    split_list(n, "step_start")
}

fn split_list(n: &Node, key: &str) -> Vec<(String, String)> {
    let Some(list) = n
        .value
        .get("split_explicit")
        .and_then(|b| b.get(key))
        .and_then(serde_json::Value::as_array)
    else {
        return Vec::new();
    };
    let at = ptr(&n.key_ptr("split_explicit"), key);
    list.iter()
        .enumerate()
        .filter_map(|(i, v)| v.as_str().map(|s| (s.to_string(), ptr(&at, i))))
        .collect()
}

/// Every right-hand side defining each observed, in equation order (any
/// left-hand side spelling: bare, indexed or in a `faq`).
pub(crate) fn definitions(info: &ModelInfo) -> BTreeMap<String, Vec<&earthsci_ast::Expr>> {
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

#[derive(Default, PartialEq, Eq)]
struct HoldPolicy {
    held: BTreeSet<String>,
    lagged: BTreeSet<String>,
    carried: BTreeSet<String>,
    averaged: BTreeSet<String>,
    step_start: BTreeSet<String>,
}

/// The resolved held observeds and their sampling policies, by operator.
#[derive(Default)]
pub(crate) struct HeldInputs {
    pub held: BTreeMap<String, Vec<String>>,
    pub lagged: BTreeMap<String, Vec<String>>,
    pub carried: BTreeMap<String, Vec<String>>,
    /// A `split_explicit` node's scalar operator's averaged observeds
    /// (D178): every one of its held observeds.
    pub averaged: BTreeMap<String, Vec<String>>,
    /// A `split_explicit` node's scalar operator's observeds taken at the
    /// step's start state (D181).
    pub step_start: BTreeMap<String, Vec<String>>,
}

/// Every term operator's held observeds (§5.4.1, D165).
pub fn held_inputs(
    rc: &RunConfig,
    info: &ModelInfo,
    ops: &BTreeMap<String, Operator>,
    terms: &[Term],
    root: &Node,
) -> Result<BTreeMap<String, Vec<String>>> {
    Ok(held_input_policies(rc, info, ops, terms, root)?.held)
}

/// Held inputs with their lagged and carried subsets (D177).
/// An operator advanced by two nodes with different policies, or an
/// `ic` equation reading a held observed, is `unsupported_held_inputs`.
pub(crate) fn held_input_policies(
    rc: &RunConfig,
    info: &ModelInfo,
    ops: &BTreeMap<String, Operator>,
    terms: &[Term],
    root: &Node,
) -> Result<HeldInputs> {
    let owners = Owners::new(rc, ops);
    let mut out: BTreeMap<String, (HoldPolicy, String)> = BTreeMap::new();
    let has_split_hold = root.preorder().iter().any(|n| {
        !split_hold(n).is_empty()
            || !split_lag(n).is_empty()
            || !split_carry(n).is_empty()
            || !split_average(n).is_empty()
            || !split_step_start(n).is_empty()
            || !leaf_freeze(n).is_empty()
            || !tolerance_hold(n).is_empty()
    });
    if owners.pairs.is_empty() && !has_split_hold {
        return Ok(HeldInputs::default());
    }
    let defs = definitions(info);
    // D209: a subcycle's `tolerance.hold` entries are observeds, each held
    // by the leaves of its child, as a `freeze` entry, and read by some
    // operator one of them advances.
    let trial = trial_holds(root);
    // (subcycle path, entry): an entry read by a leaf of that subcycle.
    let mut trial_used: BTreeSet<(String, String)> = BTreeSet::new();
    for n in root.preorder() {
        if let Some((o, at)) = tolerance_hold(n).iter().find(|(o, _)| !info.is_observed(o)) {
            return Err(refuse(
                codes::SUBCYCLE_HOLD_INVALID,
                at,
                format!("tolerance.hold names {o}, which is not an observed of the model; a subcycle's tolerance.hold names observeds (spec/run-config.md §4.8, D209)"),
            ));
        }
    }
    for n in root.preorder() {
        let mut policies = Vec::new();
        match &n.kind {
            Kind::Leaf { ops: names, .. } => {
                let advanced: BTreeSet<&str> = names.iter().map(String::as_str).collect();
                // D189: the node's `freeze` entries are observeds, each read
                // by some operator the node advances.
                let freeze = leaf_freeze(n);
                if let Some((o, at)) = freeze.iter().find(|(o, _)| !info.is_observed(o)) {
                    return Err(refuse(
                        codes::FREEZE_INVALID,
                        at,
                        format!("freeze names {o}, which is not an observed of the model; a leaf's freeze names observeds (spec/run-config.md §4.2, D189)"),
                    ));
                }
                let mut frozen: BTreeSet<String> = freeze.iter().map(|(o, _)| o.clone()).collect();
                let subcycles = trial.get(&n.path).cloned().unwrap_or_default();
                let held_trial: BTreeSet<String> = subcycles
                    .iter()
                    .flat_map(|(_, h)| h.iter().cloned())
                    .collect();
                frozen.extend(held_trial.iter().cloned());
                let mut used = BTreeSet::new();
                for name in names {
                    let Some(op) = ops.get(name) else { continue };
                    if op.is_algebraic() {
                        continue;
                    }
                    let held = held_of(info, &defs, &owners, op, terms, &advanced, &frozen);
                    used.extend(held.intersection(&frozen).cloned());
                    for o in held.intersection(&held_trial) {
                        for (sub, h) in &subcycles {
                            if h.contains(o) {
                                trial_used.insert((sub.clone(), o.clone()));
                            }
                        }
                    }
                    policies.push((
                        name,
                        HoldPolicy {
                            held,
                            ..HoldPolicy::default()
                        },
                    ));
                }
                if let Some((o, at)) = freeze.iter().find(|(o, _)| !used.contains(o)) {
                    return Err(refuse(
                        codes::FREEZE_INVALID,
                        at,
                        format!("freeze names {o}, which no operator of the node reads (spec/run-config.md §4.2, D189)"),
                    ));
                }
            }
            // D176: a split_explicit node's fast operators hold the
            // observeds its `hold` names, at each stage's predictor; it
            // holds nothing by the ownership rule.
            // D177: and the observeds its `lag` names, at the start of the
            // previous substep, with whatever `hold` entries their values
            // are computed from.
            Kind::SplitExplicit => {
                let hold = split_hold(n);
                let lag = split_lag(n);
                let carry = split_carry(n);
                let average = split_average(n);
                let step_start = split_step_start(n);
                for (key, list) in [
                    ("hold", &hold),
                    ("lag", &lag),
                    ("carry", &carry),
                    ("average", &average),
                    ("step_start", &step_start),
                ] {
                    for (o, at) in list {
                        if !info.is_observed(o) {
                            return Err(refuse(
                                codes::SPLIT_EXPLICIT_INVALID,
                                at,
                                format!("{key} names {o}, which is not an observed of the model; a split_explicit node's {key} names observeds (spec/run-config.md §4.11)"),
                            ));
                        }
                    }
                }
                let hold_set: BTreeSet<String> = hold.iter().map(|(o, _)| o.clone()).collect();
                // D197: `hold_first` marks `hold` entries that the fast
                // operators read as held in the first stage and as zero in
                // the later ones; it adds no held input of its own.
                if let Some((o, at)) = split_hold_first(n)
                    .into_iter()
                    .find(|(o, _)| !hold_set.contains(o))
                {
                    return Err(refuse(
                        codes::SPLIT_EXPLICIT_INVALID,
                        &at,
                        format!("hold_first names {o}, which hold does not name; hold_first marks hold entries read in the first stage only (spec/run-config.md §4.11)"),
                    ));
                }
                let lag_only: BTreeSet<String> = lag.iter().map(|(o, _)| o.clone()).collect();
                let carry_only: BTreeSet<String> = carry.iter().map(|(o, _)| o.clone()).collect();
                let average_set: BTreeSet<String> =
                    average.iter().map(|(o, _)| o.clone()).collect();
                let start_set: BTreeSet<String> =
                    step_start.iter().map(|(o, _)| o.clone()).collect();
                for (key, list, other, other_key) in [
                    ("lag", &lag, &hold_set, "hold"),
                    ("carry", &carry, &hold_set, "hold"),
                    ("carry", &carry, &lag_only, "lag"),
                    ("average", &average, &hold_set, "hold"),
                    ("average", &average, &lag_only, "lag"),
                    ("average", &average, &carry_only, "carry"),
                    ("step_start", &step_start, &hold_set, "hold"),
                    ("step_start", &step_start, &lag_only, "lag"),
                    ("step_start", &step_start, &carry_only, "carry"),
                    ("step_start", &step_start, &average_set, "average"),
                ] {
                    if let Some((o, at)) = list.iter().find(|(o, _)| other.contains(o)) {
                        return Err(refuse(
                            codes::SPLIT_EXPLICIT_INVALID,
                            at,
                            format!("{key} names {o}, which {other_key} also names; an observed is held at the stage's predictor, lagged a substep, carried from the last substep, averaged over the stage's substeps or taken at the step's start, one of the five (spec/run-config.md §4.11)"),
                        ));
                    }
                }
                // D178: an averaged observed is sampled at the end of each
                // substep with nothing held, so its definition reads no
                // `hold`, `lag` or `carry` entry (it would read that entry's
                // current value, not the one the fast operators took).
                for (o, at) in &average {
                    let from = BTreeSet::from([o.clone()]);
                    for (key, set) in [
                        ("hold", &hold_set),
                        ("lag", &lag_only),
                        ("carry", &carry_only),
                    ] {
                        if let Some(r) = named_from(info, &defs, &from, set).first() {
                            return Err(refuse(
                                codes::SPLIT_EXPLICIT_INVALID,
                                at,
                                format!("average names {o}, whose definition reads {r}, which {key} names; an averaged observed is sampled at the end of each substep with nothing held (spec/run-config.md §4.11)"),
                            ));
                        }
                    }
                }
                // The observeds a fast operator takes from an earlier
                // substep: `lag`'s and `carry`'s.
                let lag_set: BTreeSet<String> = lag_only.union(&carry_only).cloned().collect();
                let named: BTreeSet<String> = hold_set.union(&lag_set).cloned().collect();
                let at = n.key_ptr("split_explicit");
                let fast_at = ptr(&at, "fast");
                let scalar_at = ptr(&at, "scalar");
                let last_at = ptr(&at, "scalar_last");
                let mut used = BTreeSet::new();
                let mut averaged_used = BTreeSet::new();
                let mut start_used = BTreeSet::new();
                // The observeds a scalar operator holds: `average`'s (D178)
                // and `step_start`'s (D181).
                let scalar_named: BTreeSet<String> =
                    average_set.union(&start_set).cloned().collect();
                // An operator named in two parts of the node (slow and fast,
                // or scalar and either) keeps its first part's policy here;
                // check_split (schedule.rs) refuses it.
                let mut pushed = BTreeSet::new();
                for (name, path) in crate::schedule::split_ops(n) {
                    let Some((key, op)) = ops.get_key_value(&name) else {
                        continue;
                    };
                    let mut policy = HoldPolicy::default();
                    // D185: an implicit_after operator is advanced inside the
                    // substeps, as a fast operator is, and holds as one.
                    let in_substeps = path.starts_with(&fast_at)
                        || crate::schedule::in_part(&path, &ptr(&at, "implicit_after"));
                    if in_substeps && !named.is_empty() {
                        policy.held = named_of(info, &defs, op, terms, &named);
                        policy.lagged = policy.held.intersection(&lag_only).cloned().collect();
                        policy.carried = policy.held.intersection(&carry_only).cloned().collect();
                        // Prior-substep observeds use the stage's `hold` values.
                        let prior = policy.lagged.union(&policy.carried).cloned().collect();
                        policy
                            .held
                            .extend(named_from(info, &defs, &prior, &hold_set));
                        used.extend(policy.held.iter().cloned());
                    }
                    // D178: a scalar operator reads the `average` entries
                    // at their mean over the stage's substeps; it holds
                    // nothing else (it is evaluated at the predictor).
                    // D181: and the `step_start` entries at the step's start
                    // state. (`scalar_last` operators are scalar operators
                    // too: their pointers start with `scalar`.)
                    if (crate::schedule::in_part(&path, &scalar_at)
                        || crate::schedule::in_part(&path, &last_at))
                        && !scalar_named.is_empty()
                    {
                        policy.held = named_of(info, &defs, op, terms, &scalar_named);
                        policy.averaged = policy.held.intersection(&average_set).cloned().collect();
                        policy.step_start = policy.held.intersection(&start_set).cloned().collect();
                        averaged_used.extend(policy.averaged.iter().cloned());
                        start_used.extend(policy.step_start.iter().cloned());
                    }
                    if pushed.insert(key) {
                        policies.push((key, policy));
                    }
                }
                if let Some((o, at)) = average.iter().find(|(o, _)| !averaged_used.contains(o)) {
                    return Err(refuse(
                        codes::SPLIT_EXPLICIT_INVALID,
                        at,
                        format!("average names {o}, which no scalar operator of the node reads (spec/run-config.md §4.11)"),
                    ));
                }
                if let Some((o, at)) = step_start.iter().find(|(o, _)| !start_used.contains(o)) {
                    return Err(refuse(
                        codes::SPLIT_EXPLICIT_INVALID,
                        at,
                        format!("step_start names {o}, which no scalar operator of the node reads (spec/run-config.md §4.11)"),
                    ));
                }
                for (key, list) in [("hold", &hold), ("lag", &lag), ("carry", &carry)] {
                    if let Some((o, at)) = list.iter().find(|(o, _)| !used.contains(o)) {
                        return Err(refuse(
                            codes::SPLIT_EXPLICIT_INVALID,
                            at,
                            format!("{key} names {o}, which no fast operator of the node reads (spec/run-config.md §4.11)"),
                        ));
                    }
                }
            }
            _ => {}
        }
        for (name, policy) in policies {
            match out.get(name) {
                Some((prev, at)) if *prev != policy => {
                    return Err(refuse(
                        codes::UNSUPPORTED_HELD_INPUTS,
                        &n.pointer,
                        format!(
                            "operator {name} is advanced here and at {at} with different held inputs or sampling policies (spec/plan.md §5.4.1)"
                        ),
                    ));
                }
                Some(_) => {}
                None => {
                    out.insert(name.clone(), (policy, n.pointer.clone()));
                }
            }
        }
    }
    // D209: each `tolerance.hold` entry is read by an operator of its own
    // child's leaves (not only through another entry, which it then is not;
    // nor only by a leaf of another subcycle).
    for n in root.preorder() {
        if let Some((o, at)) = tolerance_hold(n)
            .iter()
            .find(|(o, _)| !trial_used.contains(&(n.path.clone(), o.clone())))
        {
            return Err(refuse(
                codes::SUBCYCLE_HOLD_INVALID,
                at,
                format!("tolerance.hold names {o}, which no operator of the subcycle's leaves reads (spec/run-config.md §4.8, D209)"),
            ));
        }
    }
    // A held observed must not start a state: every document builds the
    // same initial state from its `ic` equations (§6.1.2).
    let mut ic_names = BTreeSet::new();
    for e in crate::model::start_expressions(&info.flat) {
        ic_names.extend(info.names_in(e));
    }
    let ic_reach = closure(info, &defs, ic_names);
    let mut resolved = HeldInputs::default();
    for (name, (policy, at)) in out {
        if let Some(o) = policy.held.iter().find(|o| ic_reach.contains(*o)) {
            return Err(refuse(
                codes::UNSUPPORTED_HELD_INPUTS,
                &at,
                format!(
                    "operator {name} holds observed {o}, which an ic equation reads; a held observed that starts a state is not specified (spec/plan.md §5.4.1)"
                ),
            ));
        }
        for (names, by_operator) in [
            (policy.held, &mut resolved.held),
            (policy.lagged, &mut resolved.lagged),
            (policy.carried, &mut resolved.carried),
            (policy.averaged, &mut resolved.averaged),
            (policy.step_start, &mut resolved.step_start),
        ] {
            if !names.is_empty() {
                by_operator.insert(name.clone(), names.into_iter().collect());
            }
        }
    }
    Ok(resolved)
}
