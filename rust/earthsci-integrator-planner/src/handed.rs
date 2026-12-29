//! Handed-on observeds (spec/plan.md §6.14, D262): an observed that several
//! documents of one `sequence` compute at states that agree on everything
//! it reads is evaluated once, by a planner-built document, at the entry of
//! the first child that reads it, and handed to the others as a state of
//! theirs that the runtime fills.
//!
//! The pass decides from static information only: the documents as
//! written, which states each child of a sequence writes, and at which
//! states each document is evaluated (a map's at its node's entry state, a
//! one-step Forward Euler leaf's at its start state, a limit's at the state
//! its subcycle evaluates it). Observeds are matched across documents by
//! their structural identity (§6.14): the definitions' trees, with each
//! observed they read replaced by its own identity, so two observeds of one
//! name and different definitions never match, and two of different names
//! and one definition do. Template and operator references stay references.

use crate::kept::{component_mut, declaration_mut, equations, Equation};
use crate::model::ModelInfo;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The run config's switch of the pass (spec/run-config.md §7.6).
pub const SWITCH: &str = "/passes/handed_observeds";

/// The handed documents' kind in `derived` (§7.7).
pub const HANDED_KIND: &str = "handed";

/// Whether the pass runs for this run config: the switch is not `false`,
/// and the run config has no `adjoint` (as `kept_observeds`, §6.12).
pub fn enabled(run_config: &Value) -> bool {
    run_config.pointer(SWITCH) != Some(&Value::Bool(false)) && run_config.get("adjoint").is_none()
}

/// The kinds of documents that read handed values (§6.14).
pub const CONSUMERS: [&str; 3] = ["rhs", "map", "limit"];

/// A document of the plan the pass reads and may rewrite: its path, kind
/// and bytes.
pub struct Doc<'a> {
    pub path: String,
    pub kind: &'a str,
    pub bytes: &'a mut Vec<u8>,
}

/// Whether a right-hand-side document may have switching surfaces
/// (spec/methods.md §16.1): it has an `ifelse`, whose condition the runtime
/// takes as a switching site when it reads what varies. An operator with
/// such a document and no held inputs does not read handed values (§6.14):
/// its switching documents are built from its right-hand side.
pub fn may_switch(bytes: &[u8]) -> bool {
    fn has(v: &Value) -> bool {
        match v {
            Value::Object(m) => {
                m.get("op").and_then(Value::as_str) == Some("ifelse") || m.values().any(has)
            }
            Value::Array(a) => a.iter().any(has),
            _ => false,
        }
    }
    serde_json::from_slice::<Value>(bytes).is_ok_and(|v| has(&v))
}

/// The operators an adaptive `leaf` or `coupled` node of the resolved
/// schedule names, its `frozen` and `imex` entries included: only such a
/// leaf locates switching surfaces (spec/methods.md §16.3), so only their
/// right-hand sides have to stay as written.
pub fn adaptive_operators(schedule: &Value) -> BTreeSet<String> {
    fn walk(v: &Value, out: &mut BTreeSet<String>) {
        match v {
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            Value::Object(m) => {
                let leaf = m.contains_key("leaf") || m.contains_key("coupled");
                if leaf && !m.contains_key("dt") {
                    for k in ["leaf", "coupled", "frozen", "imex"] {
                        m.get(k).into_iter().for_each(|x| strings(x, out));
                    }
                }
                m.values().for_each(|x| walk(x, out));
            }
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    walk(schedule, &mut out);
    out
}

/// The identities of the observeds `p` defines that the definitions of its
/// observed `o` read, directly or through other observeds.
fn read_ids(p: &Parsed, o: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut todo = vec![o.to_string()];
    while let Some(n) = todo.pop() {
        for e in p
            .eqs
            .iter()
            .filter(|e| !e.is_ic && e.defines.as_deref() == Some(n.as_str()))
        {
            for r in &e.reads {
                if let Some(x) = p.observeds.get(r) {
                    if seen.insert(r.clone()) {
                        out.insert(x.id.clone());
                        todo.push(r.clone());
                    }
                }
            }
        }
    }
    out
}

/// A handed name a document reads: the span group `(sequence, from)` and the
/// entry's name for it.
type HandedRead = ((String, usize), String);

/// The pass's result: the plan's `handed` list and the handed documents
/// (path, bytes), in the list's order.
pub struct Outcome {
    pub entries: Vec<Value>,
    pub documents: Vec<(String, Vec<u8>)>,
}

/// An observed's identity in a document, and what it reads.
#[derive(Clone)]
struct Observed {
    id: String,
    /// The states of the model its definitions read, through the
    /// observeds of the document they read.
    states: BTreeSet<String>,
    /// Whether it may be handed: it reads, directly or through the
    /// observeds of the document it reads, some state and no `t`, no
    /// data-fed or changeable parameter and no observed the document does
    /// not define; and no `ic` equation reaches it.
    handable: bool,
    /// Whether it, or an observed of the document it reads, reads `t`, a
    /// data-fed or changeable parameter or an observed the document does
    /// not define (what an observed reading it inherits; a missing state
    /// and an `ic` equation are not inherited).
    blocked: bool,
}

/// One document's observeds by name, and its equations.
struct Parsed {
    doc: Value,
    observeds: BTreeMap<String, Observed>,
    eqs: Vec<Equation>,
}

/// The strings `x` reads (a reference's `name` excepted), replaced by
/// `f`'s value where it gives one.
fn map_read_strings(x: &Value, f: &impl Fn(&str) -> Option<String>) -> Value {
    match x {
        Value::String(s) => Value::String(f(s).unwrap_or_else(|| s.clone())),
        Value::Array(a) => Value::Array(a.iter().map(|v| map_read_strings(v, f)).collect()),
        Value::Object(m) => {
            let reference = crate::operator_refs::is_reference(m);
            Value::Object(
                m.iter()
                    .map(|(k, v)| {
                        if reference && k == "name" {
                            (k.clone(), v.clone())
                        } else {
                            (k.clone(), map_read_strings(v, f))
                        }
                    })
                    .collect(),
            )
        }
        other => other.clone(),
    }
}

/// Every equation of `doc` (its `models`, components in key order and
/// subsystems depth first, equations in written order), as JSON.
fn equation_values(doc: &Value) -> Vec<Value> {
    fn walk(c: &Value, out: &mut Vec<Value>) {
        if let Some(eqs) = c.get("equations").and_then(Value::as_array) {
            out.extend(eqs.iter().cloned());
        }
        if let Some(subs) = c.get("subsystems").and_then(Value::as_object) {
            for s in subs.values() {
                walk(s, out);
            }
        }
    }
    let mut out = Vec::new();
    if let Some(models) = doc.get("models").and_then(Value::as_object) {
        for m in models.values() {
            walk(m, &mut out);
        }
    }
    out
}

/// The identities of the observeds `doc` defines (§6.14).
fn parse(info: &ModelInfo, changeable: &BTreeSet<String>, doc: Value) -> Parsed {
    let mut eqs = Vec::new();
    if let Some(models) = doc.get("models").and_then(Value::as_object) {
        for (k, m) in models {
            equations(m, &mut vec![k.clone()], &mut eqs);
        }
    }
    let values = equation_values(&doc);
    // The definitions of each observed of the model the document defines,
    // in document order.
    let mut defs: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, e) in eqs.iter().enumerate() {
        if e.is_ic {
            continue;
        }
        if let Some(d) = e.defines.as_deref().filter(|d| info.is_observed(d)) {
            defs.entry(d.to_string()).or_default().push(i);
        }
    }
    // Observeds an `ic` equation reaches stay where they are.
    let mut protected: BTreeSet<String> = BTreeSet::new();
    let mut todo: Vec<String> = eqs
        .iter()
        .filter(|e| e.is_ic)
        .flat_map(|e| e.reads.iter().cloned())
        .collect();
    while let Some(n) = todo.pop() {
        if protected.insert(n.clone()) {
            for &i in defs.get(&n).into_iter().flatten() {
                todo.extend(eqs[i].reads.iter().cloned());
            }
        }
    }
    let mut observeds: BTreeMap<String, Observed> = BTreeMap::new();
    let mut visiting: BTreeSet<String> = BTreeSet::new();
    #[allow(clippy::too_many_arguments)]
    fn visit(
        o: &str,
        info: &ModelInfo,
        changeable: &BTreeSet<String>,
        eqs: &[Equation],
        values: &[Value],
        defs: &BTreeMap<String, Vec<usize>>,
        protected: &BTreeSet<String>,
        visiting: &mut BTreeSet<String>,
        out: &mut BTreeMap<String, Observed>,
    ) -> Option<Observed> {
        if let Some(x) = out.get(o) {
            return Some(x.clone());
        }
        if !visiting.insert(o.to_string()) {
            return None;
        }
        let mut states = BTreeSet::new();
        let mut blocked = false;
        let mut ids: BTreeMap<String, String> = BTreeMap::new();
        for &i in &defs[o] {
            for s in &eqs[i].reads {
                if defs.contains_key(s) {
                    match visit(
                        s, info, changeable, eqs, values, defs, protected, visiting, out,
                    ) {
                        Some(x) => {
                            blocked |= x.blocked;
                            states.extend(x.states.iter().cloned());
                            ids.insert(s.clone(), x.id);
                        }
                        None => blocked = true,
                    }
                } else if s == "t" {
                    blocked = true;
                } else if info.is_state(s) {
                    states.insert(s.clone());
                } else if info.is_parameter(s) {
                    if info.data_fed.contains_key(s) || changeable.contains(s) {
                        blocked = true;
                    }
                } else if info.is_observed(s) {
                    // An observed the document reads but does not define.
                    blocked = true;
                }
            }
        }
        visiting.remove(o);
        let canonical: Vec<Value> = defs[o]
            .iter()
            .map(|&i| {
                map_read_strings(&values[i], &|s| {
                    if s == o {
                        Some(String::new())
                    } else {
                        ids.get(s).map(|id| format!("#{id}"))
                    }
                })
            })
            .collect();
        let text = crate::jcs::to_string(&Value::Array(canonical)).unwrap_or_default();
        let id = crate::settings::sha256_hex(text.as_bytes());
        let x = Observed {
            id,
            handable: !blocked && !protected.contains(o) && !states.is_empty(),
            blocked,
            states,
        };
        out.insert(o.to_string(), x.clone());
        Some(x)
    }
    for o in defs.keys() {
        visit(
            o,
            info,
            changeable,
            &eqs,
            &values,
            &defs,
            &protected,
            &mut visiting,
            &mut observeds,
        );
    }
    Parsed {
        doc,
        observeds,
        eqs,
    }
}

/// The observeds of `p` whose identities are in `ids`, read outside their
/// own definitions (the document's frontier, §6.14): reached from an
/// equation that defines no observed, through the definitions of observeds
/// not in `ids`, and not reached from an `ic` equation.
fn frontier(p: &Parsed, ids: &BTreeSet<String>) -> BTreeSet<String> {
    let handed = |n: &str| {
        p.observeds
            .get(n)
            .is_some_and(|x| x.handable && ids.contains(&x.id))
    };
    let mut by_name: BTreeMap<&str, Vec<&Equation>> = BTreeMap::new();
    for e in &p.eqs {
        if let Some(d) = &e.defines {
            by_name.entry(d).or_default().push(e);
        }
    }
    let mut out = BTreeSet::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut todo: Vec<&str> = p
        .eqs
        .iter()
        .filter(|e| {
            !e.is_ic
                && e.defines
                    .as_deref()
                    .is_none_or(|d| !p.observeds.contains_key(d))
        })
        .flat_map(|e| e.reads.iter().map(String::as_str))
        .collect();
    while let Some(n) = todo.pop() {
        if !seen.insert(n) {
            continue;
        }
        if handed(n) {
            out.insert(n.to_string());
            continue;
        }
        for e in by_name.get(n).into_iter().flatten() {
            todo.extend(e.reads.iter().map(String::as_str));
        }
    }
    out
}

/// A child of a sequence as the pass sees it: the documents evaluated when
/// it runs (path, and whether only at its entry state) and the states it
/// writes.
struct Position {
    docs: Vec<(String, bool)>,
    writes: BTreeSet<String>,
}

/// Schedule strings except keys and metadata of frozen `every` entries.
fn strings(node: &Value, out: &mut impl Extend<String>) {
    schedule_names(node, out, false, true);
}

fn schedule_names(node: &Value, out: &mut impl Extend<String>, keys: bool, values: bool) {
    match node {
        Value::String(s) if values => out.extend([s.clone()]),
        Value::Array(a) => a.iter().for_each(|v| schedule_names(v, out, keys, values)),
        Value::Object(m) => {
            // Frozen entries contribute only the operator as a value, but
            // write sets still include all keys, even in nested metadata.
            let frozen = m.get("every").is_some_and(Value::is_string);
            for (k, v) in m {
                if keys {
                    out.extend([k.clone()]);
                }
                let read_value = values && (!frozen || k == "every");
                if keys || read_value {
                    schedule_names(v, out, keys, read_value);
                }
            }
        }
        _ => {}
    }
}

/// The states a node may write (§6.14): every state its subtree names, as a
/// value or as a key, and every state an operator or map its subtree names
/// writes.
fn node_writes(
    info: &ModelInfo,
    node: &Value,
    writes_of: &dyn Fn(&str) -> Option<Vec<String>>,
) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    schedule_names(node, &mut names, true, true);
    let mut out = BTreeSet::new();
    for n in &names {
        if info.is_state(n) {
            out.insert(n.clone());
        }
        if let Some(w) = writes_of(n) {
            out.extend(w.into_iter().filter(|s| info.is_state(s)));
        }
    }
    out
}

/// The node's operator names under `key` (a string or a list).
fn names_at(node: &Value, key: &str) -> Vec<String> {
    match node.get(key) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect(),
        _ => vec![],
    }
}

/// The documents a child evaluates that may read handed values (§6.14).
fn node_docs(node: &Value, root: bool) -> Vec<(String, bool)> {
    if let Some(m) = node.get("map").and_then(Value::as_str) {
        return vec![(format!("derived/{m}.map.esm"), true)];
    }
    if node.get("leaf").is_some() {
        // A leaf with frozen operators, frozen inputs, an IMEX split or a
        // cell or shard scope evaluates other documents or lanes.
        let plain = ["frozen", "freeze", "imex"]
            .iter()
            .all(|k| node.get(*k).is_none())
            && node
                .pointer("/control/dt_scope")
                .and_then(Value::as_str)
                .is_none_or(|s| s == "global");
        // A method that forms the Jacobian differentiates the right-hand
        // side: its documents do not read handed values (§6.14).
        let alg = node.get("alg").and_then(Value::as_str).unwrap_or_default();
        let explicit =
            crate::strategy::family(alg).is_some() && !crate::strategy::forms_jacobian(alg);
        if !plain || !explicit {
            return vec![];
        }
        let dt = node.get("dt").and_then(Value::as_str);
        let one_step = matches!(dt, Some("step") | Some("accumulated"));
        let start_only =
            !root && one_step && node.get("alg").and_then(Value::as_str) == Some("ForwardEuler");
        return names_at(node, "leaf")
            .into_iter()
            .map(|op| (format!("derived/{op}.rhs.esm"), start_only))
            .collect();
    }
    vec![]
}

/// The limit documents of `subcycle` and the child (index) at whose entry
/// state they are evaluated (§6.14): after its `after` child, else at 0.
fn limit_docs(subcycle: &Value, children: &[Value]) -> Option<(usize, Vec<String>)> {
    let limits = subcycle.get("limits")?.as_array()?;
    let at = match subcycle.get("after").and_then(Value::as_str) {
        Some(id) => children.iter().position(|c| c["id"].as_str() == Some(id))? + 1,
        None => 0,
    };
    let docs = limits
        .iter()
        .filter_map(|l| match l {
            Value::String(o) => Some(o.clone()),
            Value::Object(m) => m.get("name").and_then(Value::as_str).map(str::to_string),
            _ => None,
        })
        .map(|n| format!("derived/{n}.limit.esm"))
        .collect();
    Some((at, docs))
}

/// Where the schedule evaluates a document: as (part of) the child `.1` of
/// the sequence `.0`, or elsewhere (`None`).
type Occurrence = Option<(String, usize)>;

/// Every place the schedule evaluates each document, in any role (§6.14):
/// a map node's map document, the right-hand-side documents of every
/// operator a node names, a subcycle's limit documents (at the child of its
/// sequence after `after`).
fn occurrences(schedule: &Value, step: &Value) -> BTreeMap<String, Vec<Occurrence>> {
    const CHILDREN: [&str; 4] = ["sequence", "strang", "subcycle", "every"];
    fn walk(node: &Value, at: Occurrence, out: &mut BTreeMap<String, Vec<Occurrence>>) {
        let Some(m) = node.as_object() else { return };
        let mut docs = Vec::new();
        if let Some(mp) = m.get("map").and_then(Value::as_str) {
            docs.push(format!("derived/{mp}.map.esm"));
        }
        // Stage maps run at stage results, outside the sequence's entry-state evaluations.
        for mp in names_at(&node["split_explicit"], "stage_map") {
            out.entry(format!("derived/{mp}.map.esm"))
                .or_default()
                .push(None);
        }
        let mut names = Vec::<String>::new();
        for (k, v) in m {
            if !CHILDREN.contains(&k.as_str()) && !matches!(k.as_str(), "limits" | "id" | "map") {
                strings(v, &mut names);
            }
        }
        docs.extend(names.iter().map(|n| format!("derived/{n}.rhs.esm")));
        for d in docs {
            out.entry(d).or_default().push(at.clone());
        }
        if let Some(children) = m.get("sequence").and_then(Value::as_array) {
            let id = m.get("id").and_then(Value::as_str).unwrap_or_default();
            for (k, c) in children.iter().enumerate() {
                walk(c, Some((id.to_string(), k)), out);
            }
        }
        for c in m
            .get("strang")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            walk(c, None, out);
        }
        if let Some(c) = m.get("subcycle") {
            let seq = c.get("sequence").and_then(Value::as_array);
            let lims = match seq {
                Some(ch) => limit_docs(node, ch).map(|(k, ds)| (Some(k), ds)),
                None => limit_docs(node, &[]).map(|(_, ds)| (None, ds)),
            };
            if let Some((k, ds)) = lims {
                let id = c.get("id").and_then(Value::as_str).unwrap_or_default();
                for d in ds {
                    out.entry(d)
                        .or_default()
                        .push(k.map(|k| (id.to_string(), k)));
                }
            }
            walk(c, None, out);
        }
        if let Some(c) = m.get("every") {
            walk(c, None, out);
        }
    }
    let mut out = BTreeMap::new();
    walk(schedule, None, &mut out);
    let children = schedule["sequence"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    if let Some((_, docs)) = limit_docs(step, children) {
        for d in docs {
            out.entry(d).or_default().push(None);
        }
    }
    out
}

/// One span (§6.14): the sequence's id, the child at whose entry it is
/// evaluated, the last child that reads it, and the consumer documents.
struct Span {
    seq: String,
    from: usize,
    to: usize,
    id: String,
    docs: BTreeSet<String>,
}

/// A sequence of the resolved schedule with its positions.
struct Sequence {
    id: String,
    positions: Vec<Position>,
    /// The limit documents evaluated at the entry of a child, by child.
    limits: BTreeMap<usize, Vec<String>>,
    /// The states the child of the enclosing grouped subcycle writes.
    group_writes: Option<BTreeSet<String>>,
    group_sets: Vec<String>,
    /// The first child after the leading children of an `after` (of the
    /// enclosing subcycle, or `step.after` for the root): no span holds
    /// children on both sides of it.
    /// The same holds of a cut of the root, where the other side of a
    /// recorded lift runs (§7.8).
    boundaries: BTreeSet<usize>,
}

/// The position of the child after the one `after` names among `children`.
fn after_boundary(after: Option<&Value>, children: &[Value]) -> Option<usize> {
    let a = after?.as_str()?;
    children
        .iter()
        .position(|c| c["id"].as_str() == Some(a))
        .map(|i| i + 1)
}

fn sequences(
    info: &ModelInfo,
    schedule: &Value,
    step_after: Option<&Value>,
    writes_of: &dyn Fn(&str) -> Option<Vec<String>>,
) -> Vec<Sequence> {
    #[allow(clippy::too_many_arguments)]
    fn walk(
        info: &ModelInfo,
        node: &Value,
        parent_subcycle: Option<&Value>,
        after: Option<&Value>,
        group: Option<(&BTreeSet<String>, &[String])>,
        writes_of: &dyn Fn(&str) -> Option<Vec<String>>,
        out: &mut Vec<Sequence>,
    ) {
        // Step doubling's trials (a subcycle with `tolerance`) evaluate the
        // child's leaves outside the child's run and hold observeds at a
        // trial's start: nothing under one hands values on.
        if node.get("tolerance").is_some() {
            return;
        }
        if let Some(children) = node.get("sequence").and_then(Value::as_array) {
            let positions = children
                .iter()
                .map(|c| Position {
                    docs: node_docs(c, false),
                    writes: node_writes(info, c, writes_of),
                })
                .collect();
            let mut limits = BTreeMap::new();
            if let Some((at, docs)) = parent_subcycle.and_then(|s| limit_docs(s, children)) {
                limits.insert(at, docs);
            }
            out.push(Sequence {
                id: node["id"].as_str().unwrap_or_default().to_string(),
                positions,
                limits,
                group_writes: group.map(|(writes, _)| writes.clone()),
                group_sets: group.map_or_else(Vec::new, |(_, sets)| sets.to_vec()),
                boundaries: after_boundary(after, children).into_iter().collect(),
            });
        }
        for key in ["sequence", "strang"] {
            for c in node
                .get(key)
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                walk(info, c, None, None, group, writes_of, out);
            }
        }
        for key in ["subcycle", "every"] {
            if let Some(c) = node.get(key) {
                let sub = key == "subcycle";
                let grouped = node.get("group").and_then(Value::as_array).filter(|_| sub);
                let w = grouped.map(|_| node_writes(info, c, writes_of));
                let sets = grouped
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect::<Vec<_>>();
                let g = w.as_ref().map(|w| (w, sets.as_slice())).or(group);
                let after = if sub { node.get("after") } else { None };
                walk(info, c, sub.then_some(node), after, g, writes_of, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(info, schedule, None, step_after, None, writes_of, &mut out);
    out
}

/// The resolved schedule the pass walks.
pub struct Walk<'a> {
    pub schedule: &'a Value,
    pub step: &'a Value,
    pub tspan: (f64, f64),
    /// Children of the root sequence no span may reach across (§7.8).
    pub cuts: &'a [usize],
}

/// The pass (§6.14). `docs` are the plan's documents; the consumer kinds
/// among them are read and, when they read handed values, rewritten.
pub fn apply(
    info: &ModelInfo,
    changeable: &BTreeSet<String>,
    walk: &Walk<'_>,
    writes_of: &dyn Fn(&str) -> Option<Vec<String>>,
    docs: &mut [Doc<'_>],
) -> Result<Option<Outcome>, String> {
    let Walk {
        schedule,
        step,
        tspan,
        cuts,
    } = *walk;
    let mut seqs = sequences(info, schedule, step.get("after"), writes_of);
    if let Some(root) = seqs.first_mut().filter(|_| !cuts.is_empty()) {
        root.boundaries.extend(cuts);
    }
    if seqs.is_empty() {
        return Ok(None);
    }
    let index: BTreeMap<String, usize> = docs
        .iter()
        .enumerate()
        .filter(|(_, d)| CONSUMERS.contains(&d.kind))
        .map(|(i, d)| (d.path.clone(), i))
        .collect();
    fn parse_doc(
        path: &str,
        info: &ModelInfo,
        changeable: &BTreeSet<String>,
        index: &BTreeMap<String, usize>,
        docs: &[Doc<'_>],
        parsed: &mut BTreeMap<String, Parsed>,
    ) -> Result<bool, String> {
        if parsed.contains_key(path) {
            return Ok(true);
        }
        let Some(&i) = index.get(path) else {
            return Ok(false);
        };
        let v: Value = serde_json::from_slice(docs[i].bytes).map_err(|e| e.to_string())?;
        parsed.insert(path.to_string(), parse(info, changeable, v));
        Ok(true)
    }
    let mut parsed: BTreeMap<String, Parsed> = BTreeMap::new();
    // The spans of every identity in every sequence.
    let mut spans: Vec<Span> = Vec::new();
    for s in &seqs {
        // Per position: the consumer documents, with the limits evaluated
        // at its entry first.
        let mut at: Vec<Vec<(String, bool)>> = Vec::new();
        for (k, p) in s.positions.iter().enumerate() {
            let mut v: Vec<(String, bool)> = s
                .limits
                .get(&k)
                .into_iter()
                .flatten()
                .map(|d| (d.clone(), true))
                .collect();
            v.extend(p.docs.iter().cloned());
            let mut kept = Vec::new();
            for (d, start) in v {
                if parse_doc(&d, info, changeable, &index, docs, &mut parsed)? {
                    kept.push((d, start));
                }
            }
            at.push(kept);
        }
        let mut ids: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for docs_at in &at {
            for (d, _) in docs_at {
                for x in parsed[d].observeds.values().filter(|x| x.handable) {
                    ids.entry(x.id.clone())
                        .or_default()
                        .extend(x.states.iter().cloned());
                }
            }
        }
        for (id, reads) in ids {
            if let Some(w) = &s.group_writes {
                if reads.is_disjoint(w) {
                    continue;
                }
            }
            let mut open: Option<Span> = None;
            for (k, docs_at) in at.iter().enumerate() {
                if s.boundaries.contains(&k) {
                    if let Some(sp) = open.take() {
                        spans.push(sp);
                    }
                }
                let writes = &s.positions[k].writes;
                let overlaps = !reads.is_disjoint(writes);
                for (d, start) in docs_at {
                    let reads_it = parsed[d]
                        .observeds
                        .values()
                        .any(|x| x.handable && x.id == id);
                    if reads_it && (*start || !overlaps) {
                        let sp = open.get_or_insert_with(|| Span {
                            seq: s.id.clone(),
                            from: k,
                            to: k,
                            id: id.clone(),
                            docs: BTreeSet::new(),
                        });
                        sp.to = k;
                        sp.docs.insert(d.clone());
                    }
                }
                if overlaps {
                    if let Some(sp) = open.take() {
                        spans.push(sp);
                    }
                }
            }
            if let Some(sp) = open.take() {
                spans.push(sp);
            }
        }
    }
    // A document reads a span's values only when every place the schedule
    // evaluates it is a child of the span (a map named by several nodes, an
    // operator advanced by several leaves).
    let occ = occurrences(schedule, step);
    for sp in &mut spans {
        sp.docs.retain(|d| {
            occ.get(d).is_some_and(|v| {
                v.iter().all(
                    |o| matches!(o, Some((s, k)) if *s == sp.seq && sp.from <= *k && *k <= sp.to),
                )
            })
        });
    }
    spans.retain(|s| s.docs.len() >= 2);
    if spans.is_empty() {
        return Ok(None);
    }
    // Group by (sequence, from); find the frontiers and drop what fewer
    // than two documents take, until nothing changes; then check each
    // against the handed document.
    let mut groups: BTreeMap<(String, usize), Vec<Span>> = BTreeMap::new();
    for sp in spans {
        groups
            .entry((sp.seq.clone(), sp.from))
            .or_default()
            .push(sp);
    }
    let order: Vec<String> = seqs.iter().map(|s| s.id.clone()).collect();
    let mut keys: Vec<(String, usize)> = groups.keys().cloned().collect();
    keys.sort_by_key(|(s, k)| (order.iter().position(|x| x == s), *k));
    // Per document: the handed names it reads, as (its name, the group,
    // the entry's name).
    let mut reads: BTreeMap<String, BTreeMap<String, HandedRead>> = BTreeMap::new();
    let mut entries = Vec::new();
    let mut documents = Vec::new();
    for key in keys {
        let mut group = groups.remove(&key).expect("a key of groups");
        let (doc_path, names, frontiers) = loop {
            // The identities each document takes from this group.
            let mut by_doc: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            for sp in &group {
                for d in &sp.docs {
                    by_doc.entry(d.clone()).or_default().insert(sp.id.clone());
                }
            }
            let frontiers: BTreeMap<String, BTreeSet<String>> = by_doc
                .iter()
                .map(|(d, ids)| (d.clone(), frontier(&parsed[d], ids)))
                .collect();
            // Each identity's documents that take it in their frontier.
            let mut taken: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            for (d, f) in &frontiers {
                for o in f {
                    taken
                        .entry(parsed[d].observeds[o].id.clone())
                        .or_default()
                        .insert(d.clone());
                }
            }
            // An identity two documents take is kept, and so is one that a
            // document takes when a kept identity reads it: the handed
            // document evaluates it anyway.
            let core: BTreeSet<&String> = taken
                .iter()
                .filter(|(_, ds)| ds.len() >= 2)
                .map(|(id, _)| id)
                .collect();
            let mut under: BTreeSet<String> = BTreeSet::new();
            for (d, f) in &frontiers {
                for o in f {
                    if core.contains(&parsed[d].observeds[o].id) {
                        under.extend(read_ids(&parsed[d], o));
                    }
                }
            }
            let before = group.len();
            group.retain(|sp| {
                taken
                    .get(&sp.id)
                    .is_some_and(|ds| ds.len() >= 2 || (!ds.is_empty() && under.contains(&sp.id)))
            });
            if group.len() != before {
                continue;
            }
            if group.is_empty() {
                break (String::new(), BTreeMap::new(), frontiers);
            }
            // Each identity's name in the handed document: the least of the
            // names the documents take it under.
            let mut names: BTreeMap<String, String> = BTreeMap::new();
            for (d, f) in &frontiers {
                for o in f {
                    let id = &parsed[d].observeds[o].id;
                    let n = names.entry(id.clone()).or_insert_with(|| o.clone());
                    if o < n {
                        *n = o.clone();
                    }
                }
            }
            let list: BTreeSet<String> = names.values().cloned().collect();
            let hd = handed_document(info, &key.0, key.1, &list);
            let hp = parse(info, changeable, hd);
            let before = group.len();
            group.retain(|sp| {
                hp.observeds
                    .get(&names[&sp.id])
                    .is_some_and(|x| x.id == sp.id)
            });
            if group.len() != before {
                continue;
            }
            let sets = &seqs
                .iter()
                .find(|s| s.id == key.0)
                .expect("a span's sequence")
                .group_sets;
            if !sets.is_empty() {
                let supports =
                    |d: &Value| crate::numeric::Program::supports_cells(info, d, tspan, sets);
                let mut local = supports(&hp.doc);
                for (d, f) in &frontiers {
                    if !local {
                        break;
                    }
                    if !f.is_empty() {
                        let mut reader = parsed[d].doc.clone();
                        let mut names = f.clone();
                        names.extend(reads.get(d).into_iter().flat_map(|r| r.keys().cloned()));
                        rewrite(info, &mut reader, &names)?;
                        local = supports(&reader);
                    }
                }
                if !local {
                    group.clear();
                    break (String::new(), BTreeMap::new(), frontiers);
                }
            }
            let path = format!("derived/{}.{}.handed.esm", key.0, key.1);
            let by_name: BTreeMap<String, String> = names
                .iter()
                .map(|(id, n)| (n.clone(), id.clone()))
                .collect();
            documents.push((path.clone(), crate::derived::to_bytes(&hp.doc)));
            break (path, by_name, frontiers);
        };
        if group.is_empty() {
            continue;
        }
        let ids: BTreeMap<String, String> = names
            .iter()
            .map(|(n, id)| (id.clone(), n.clone()))
            .collect();
        let mut readers = Map::new();
        for (d, f) in &frontiers {
            let mut r = Map::new();
            for o in f {
                let id = &parsed[d].observeds[o].id;
                if let Some(n) = ids.get(id) {
                    r.insert(o.clone(), json!(n));
                    reads
                        .entry(d.clone())
                        .or_default()
                        .insert(o.clone(), (key.clone(), n.clone()));
                }
            }
            if !r.is_empty() {
                readers.insert(d.clone(), Value::Object(r));
            }
        }
        let to = group.iter().map(|s| s.to).max().unwrap_or(key.1);
        entries.push(json!({
            "node": key.0,
            "from": key.1,
            "to": to,
            "document": doc_path,
            "observeds": names.keys().collect::<Vec<_>>(),
            "readers": readers,
        }));
    }
    if entries.is_empty() {
        return Ok(None);
    }
    for (d, r) in &reads {
        let names: BTreeSet<String> = r.keys().cloned().collect();
        let p = parsed.remove(d).expect("a parsed document");
        let mut doc = p.doc;
        rewrite(info, &mut doc, &names)?;
        *docs[index[d]].bytes = crate::derived::to_bytes(&doc);
    }
    Ok(Some(Outcome { entries, documents }))
}

/// The handed document of sequence `seq`'s span from child `from`
/// (§6.14): §6.8's document of the list `names`, `FrozenEval.frozen_m`
/// holding the `m`-th in code-point order.
fn handed_document(info: &ModelInfo, seq: &str, from: usize, names: &BTreeSet<String>) -> Value {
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
    crate::derived::frozen_residual_document(info, &format!("{seq}.{from}.handed"), &extra, names)
}

/// `doc` reading each of `names` as a state the runtime fills (§6.14):
/// declared as §6.5 declares a frozen state, its definitions replaced by
/// the zero right-hand side at the place of the first, then every observed
/// that no equation reaches any more removed with its definitions and the
/// `operators` blocks written again.
pub(crate) fn rewrite(
    info: &ModelInfo,
    doc: &mut Value,
    names: &BTreeSet<String>,
) -> Result<(), String> {
    let models = doc.get_mut("models").ok_or("a document without models")?;
    for q in names {
        let decl = declaration_mut(models, q).ok_or_else(|| format!("no declaration of {q}"))?;
        *decl = crate::algebraic::frozen_declaration(info, q);
    }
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
        .filter(|e| e.defines.as_deref().is_none_or(|d| !info.is_observed(d)))
        .flat_map(|e| e.reads.iter().map(String::as_str))
        .collect();
    while let Some(n) = todo.pop() {
        if names.contains(n) || !reached.insert(n) {
            continue;
        }
        for e in by_name.get(n).into_iter().flatten() {
            todo.extend(e.reads.iter().map(String::as_str));
        }
    }
    // Each handed name's first definition becomes `D(q) = 0`; its other
    // definitions and those of every observed no longer reached go, from
    // the end of each component so that the indices hold.
    let mut first: BTreeMap<&str, (&Vec<String>, usize)> = BTreeMap::new();
    let mut gone: Vec<(&Vec<String>, usize)> = Vec::new();
    for e in &eqs {
        let Some(d) = e.defines.as_deref() else {
            continue;
        };
        if names.contains(d) && !e.is_ic {
            if first.contains_key(d) {
                gone.push((&e.component, e.index));
            } else {
                first.insert(d, (&e.component, e.index));
            }
        } else if !names.contains(d) && !reached.contains(d) && info.is_observed(d) && !e.is_ic {
            gone.push((&e.component, e.index));
        }
    }
    let unreached: BTreeSet<String> = eqs
        .iter()
        .filter_map(|e| e.defines.clone())
        .filter(|d| !names.contains(d) && !reached.contains(d.as_str()) && info.is_observed(d))
        .collect();
    let first: Vec<(String, Vec<String>, usize)> = first
        .into_iter()
        .map(|(d, (c, i))| (d.to_string(), c.clone(), i))
        .collect();
    let mut gone: Vec<(Vec<String>, usize)> =
        gone.into_iter().map(|(c, i)| (c.clone(), i)).collect();
    for (d, c, i) in &first {
        let comp = component_mut(models, c).ok_or("a component that vanished")?;
        if let Some(Value::Array(a)) = comp.get_mut("equations") {
            a[*i] = json!({"lhs": {"op": "D", "args": [d], "wrt": "t"}, "rhs": crate::algebraic::frozen_zero(info, d)});
        }
    }
    gone.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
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
    // A data source read only by a moved definition belongs to the producer.
    for n in info
        .data_fed
        .keys()
        .filter(|n| !reached.contains(n.as_str()))
    {
        if let Some(Value::Object(decl)) = declaration_mut(models, n) {
            decl.remove("update");
        }
    }
    info.operators.attach_operators(models)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kept::wire_defined;

    #[test]
    fn schedule_keys_only_contribute_to_writes() {
        let node = json!([{"last_pass": {"W": "x"}}, {"every": "op", "meta": {"id": "skip"}}]);
        let mut names = Vec::new();
        strings(&node, &mut names);
        assert_eq!(names, ["x", "op"]);
        names.clear();
        schedule_names(&node, &mut names, true, true);
        names.sort();
        assert_eq!(names, ["W", "every", "id", "last_pass", "meta", "op", "x"]);
    }

    #[test]
    fn read_strings_are_replaced_outside_reference_names() {
        let r = crate::operator_refs::APPLY_OPERATOR;
        let x = json!({"op": "+", "args": ["a", {"op": r, "name": "a", "args": ["a"]}]});
        let y = map_read_strings(&x, &|s| (s == "a").then(|| "#1".to_string()));
        assert_eq!(y["args"][0], json!("#1"));
        assert_eq!(y["args"][1]["args"][0], json!("#1"));
        assert_eq!(y["args"][1]["name"], json!("a"));
    }

    /// The fixture handed_observeds' model.
    fn fixture_info() -> ModelInfo {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/handed_observeds");
        let rc = crate::runconfig::read(&dir.join("handed.run.json")).unwrap();
        crate::model::read(&rc).unwrap()
    }

    /// A document of the component `R` with `equations`.
    fn doc(equations: Value) -> Value {
        json!({"models": {"R": {"variables": {}, "equations": equations}}})
    }

    fn exp_x(k: f64) -> Value {
        json!({"op": "*", "args": [k, {"op": "exp", "args": [{"op": "-", "args": ["X.x"]}]}]})
    }

    #[test]
    fn identity_is_the_definition_not_the_name() {
        let info = fixture_info();
        let none = BTreeSet::new();
        let id = |d: &Value, o: &str| parse(&info, &none, d.clone()).observeds[o].id.clone();
        // One name, two definitions: two identities; and an observed that
        // reads it differs with it.
        let a = doc(json!([
            {"lhs": "R.q", "rhs": exp_x(1.0)},
            {"lhs": "R.q2", "rhs": {"op": "*", "args": [2.0, "R.q"]}},
        ]));
        let b = doc(json!([
            {"lhs": "R.q", "rhs": exp_x(3.0)},
            {"lhs": "R.q2", "rhs": {"op": "*", "args": [2.0, "R.q"]}},
        ]));
        assert_ne!(id(&a, "R.q"), id(&b, "R.q"));
        assert_ne!(id(&a, "R.q2"), id(&b, "R.q2"));
        // Two names, one definition: one identity, also through an
        // observed that reads each.
        let c = doc(json!([
            {"lhs": "R.p", "rhs": exp_x(1.0)},
            {"lhs": "R.r", "rhs": {"op": "*", "args": [2.0, "R.p"]}},
        ]));
        assert_eq!(id(&a, "R.q"), id(&c, "R.p"));
        assert_eq!(id(&a, "R.q2"), id(&c, "R.r"));
        // A definition reading the observed's own name (as a held state
        // would be read) is not one reading an observed of that identity.
        let d = doc(json!([{"lhs": "R.q2", "rhs": {"op": "*", "args": [2.0, "R.q"]}}]));
        assert_ne!(id(&a, "R.q2"), id(&d, "R.q2"));
        // An observed that reads only parameters is not handed, but does not
        // stop an observed reading it from being handed; one reading `t`
        // does.
        let e = doc(json!([
            {"lhs": "R.c", "rhs": {"op": "*", "args": [0.5, "R.a"]}},
            {"lhs": "R.q", "rhs": {"op": "*", "args": ["R.c", {"op": "exp", "args": ["X.x"]}]}},
            {"lhs": "R.q2", "rhs": {"op": "*", "args": [2.0, "t"]}},
            {"lhs": "R.r", "rhs": {"op": "*", "args": ["R.q2", "X.x"]}},
        ]));
        let pe = parse(&info, &none, e);
        assert!(!pe.observeds["R.c"].handable);
        assert!(pe.observeds["R.q"].handable);
        assert!(!pe.observeds["R.r"].handable);
        let p = parse(&info, &none, a);
        assert!(p.observeds["R.q"].handable);
        assert_eq!(
            p.observeds["R.q"].states,
            BTreeSet::from(["X.x".to_string()])
        );
    }

    #[test]
    fn wire_defined_reads_the_defined_name() {
        assert_eq!(wire_defined(&json!("M.o")), Some("M.o"));
        assert_eq!(
            wire_defined(&json!({"op": "index", "args": ["M.o", "i"]})),
            Some("M.o")
        );
    }
}
