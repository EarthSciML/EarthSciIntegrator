//! What the rest of the model reads of the cells of a recorded lift at its
//! own state (spec/plan.md §7.8). A lifted value follows that state when it
//! reads, itself or through inputs of the cell, something the rest of the
//! model changes. Such a value is evaluated with each evaluation that reads
//! it, in steps: a step evaluates inputs of the cells from the host's state,
//! then values of the cells from those inputs. An input that reads a value of
//! an earlier step makes a further step necessary.

use crate::error::{codes, refuse, Result};
use crate::lift::Lift;
use crate::model::ModelInfo;
use crate::plan::Planned;
use crate::runconfig::RunConfig;
use crate::schedule::Node;
use serde_json::{json, Map, Value};
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

/// The names a definition reads, by the name it defines.
type Reads = BTreeMap<String, BTreeSet<String>>;

/// The lifted values that follow the host's state, and the inputs they read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Follows {
    /// Each value the host reads, with the step that evaluates it, from 1.
    pub outputs: BTreeMap<String, usize>,
    /// Each input such a value reads, with the step that evaluates it.
    pub inputs: BTreeMap<String, usize>,
    /// The inputs a value the host reads takes that do not follow the host's
    /// state: no step gives them, so the cells hold them.
    pub steady: BTreeSet<String>,
    /// The inputs whose value reads the time or a state the cells advance,
    /// itself or through other values and inputs, with one such name.
    pub unsteady: BTreeMap<String, String>,
    /// What each value or input placed reads of the other side, of those.
    reads: BTreeMap<Item, BTreeSet<Item>>,
    /// The states of the host each reads with no other item between, and `t`.
    states: BTreeMap<Item, BTreeSet<String>>,
    /// The data and the parameters that a node sets that each reads with no
    /// other item between.
    given: BTreeMap<Item, BTreeSet<String>>,
    /// The components whose observeds each reads with no other item between.
    components: BTreeMap<Item, BTreeSet<String>>,
}

/// Where the schedule evaluates a document of the host more than once with no
/// change between that every value it reads would see.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Span {
    /// The node, and what one run of it changes: states, parameters and data,
    /// and `t`. Empty for `states`.
    pub node: String,
    changes: BTreeSet<String>,
    /// Whether the evaluations are those of an operator held once for several
    /// states, one for each at one state of the host (§7.8), and not all those
    /// of the node's run.
    pub states: bool,
}

/// The spans of a document, by their places, in which a value is invariant.
type Held = BTreeSet<usize>;

/// One step: the inputs the host gives every cell, then the values each cell
/// gives the host.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Step {
    pub inputs: BTreeSet<String>,
    pub outputs: BTreeSet<String>,
}

/// A value the host reads, or an input of the cell: a lifted parameter can be
/// both.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Item {
    Output(String),
    Input(String),
}

impl Item {
    fn name(&self) -> &String {
        match self {
            Item::Output(name) | Item::Input(name) => name,
        }
    }
}

struct Search<'a> {
    lift: &'a Lift,
    cell: &'a ModelInfo,
    /// The parameters that a node of the schedule sets.
    set: &'a BTreeSet<String>,
    of_cell: Reads,
    of_host: Reads,
    /// The items that follow the host's state.
    follows: BTreeSet<Item>,
    /// The step of each item placed; `None` while it is being placed.
    placed: BTreeMap<Item, Option<usize>>,
}

impl Search<'_> {
    /// Every name `item` reads on the side that evaluates it.
    fn reads(&self, item: &Item) -> BTreeSet<String> {
        match item {
            Item::Output(name) => Lift::closure([name.clone()], &self.of_cell),
            Item::Input(name) => Lift::reads(&self.lift.inputs[name], &self.of_host),
        }
    }

    /// What `item` reads of the other side: the inputs a value reads, or the
    /// values an input's source reads.
    fn across(&self, item: &Item) -> BTreeSet<Item> {
        let read = self.reads(item).into_iter();
        match item {
            Item::Output(_) => read
                .filter(|n| self.lift.inputs.contains_key(n))
                .map(Item::Input)
                .collect(),
            Item::Input(_) => read
                .filter(|n| self.lift.outputs.contains(n))
                .map(Item::Output)
                .collect(),
        }
    }

    /// Whether `item` reads what the host changes with no other item between,
    /// or is an input that reads a value of the cells: that value may be one
    /// the cells have only since they ran.
    fn moved(&self, item: &Item) -> bool {
        let host = &self.lift.host;
        self.reads(item).iter().any(|n| {
            n == "t"
                || match item {
                    Item::Output(_) => self.lift.shares(n) || self.cell.data_fed.contains_key(n),
                    Item::Input(_) => {
                        host.is_state(n)
                            || host.data_fed.contains_key(n)
                            || self.set.contains(n)
                            || self.lift.outputs.contains(n)
                    }
                }
        })
    }

    /// The inputs that read the time or a state of the cells.
    fn unsteady(&self, readers: &BTreeMap<Item, Vec<Item>>) -> BTreeMap<String, String> {
        let lift = self.lift;
        let state = |item: &Item| {
            let advanced = |n: &String| {
                n == "t"
                    || match item {
                        Item::Output(_) => self.cell.is_state(n),
                        Item::Input(_) => lift.shares(n),
                    }
            };
            self.reads(item).into_iter().find(advanced)
        };
        let outputs = lift.outputs.iter().cloned().map(Item::Output);
        let inputs = lift.inputs.keys().cloned().map(Item::Input);
        let mut todo: Vec<(Item, String)> = outputs
            .chain(inputs)
            .filter_map(|item| state(&item).map(|x| (item, x)))
            .collect();
        let mut found: BTreeMap<Item, String> = BTreeMap::new();
        while let Some((item, x)) = todo.pop() {
            if let Entry::Vacant(place) = found.entry(item) {
                let next = readers.get(place.key()).into_iter().flatten();
                todo.extend(next.map(|r| (r.clone(), x.clone())));
                place.insert(x);
            }
        }
        let inputs = found.into_iter().filter_map(|(item, x)| match item {
            Item::Input(name) => Some((name, x)),
            Item::Output(_) => None,
        });
        inputs.collect()
    }

    /// The step that evaluates `item`, or the names of a value that reads
    /// itself.
    fn place(&mut self, item: &Item) -> std::result::Result<usize, Vec<String>> {
        match self.placed.get(item) {
            Some(Some(step)) => return Ok(*step),
            Some(None) => return Err(vec![item.name().clone()]),
            None => {}
        }
        self.placed.insert(item.clone(), None);
        // A value is evaluated with its last input, an input after the last
        // value it reads.
        let mut step = 0;
        for read in self.across(item) {
            if self.follows.contains(&read) {
                let of = self.place(&read).map_err(|mut path| {
                    path.push(item.name().clone());
                    path
                })?;
                step = step.max(of);
            }
        }
        step = match item {
            Item::Output(_) => step.max(1),
            Item::Input(_) => step + 1,
        };
        self.placed.insert(item.clone(), Some(step));
        Ok(step)
    }
}

impl Follows {
    /// Those of `lift`, with `cell` the cell's model and `set` the parameters
    /// that a node of the schedule sets, for itself or for those after it. An
    /// error holds the names along which a value reads itself, each read by
    /// the next.
    pub fn of(
        lift: &Lift,
        cell: &ModelInfo,
        set: &BTreeSet<String>,
    ) -> std::result::Result<Follows, Vec<String>> {
        let mut search = Search {
            lift,
            cell,
            set,
            of_cell: crate::kept::observed_reads(cell),
            of_host: crate::kept::observed_reads(&lift.host),
            follows: BTreeSet::new(),
            placed: BTreeMap::new(),
        };
        let outputs = lift.outputs.iter().cloned().map(Item::Output);
        let inputs = lift.inputs.keys().cloned().map(Item::Input);
        let mut readers: BTreeMap<Item, Vec<Item>> = BTreeMap::new();
        let mut todo = Vec::new();
        for item in outputs.clone().chain(inputs) {
            for read in search.across(&item) {
                readers.entry(read).or_default().push(item.clone());
            }
            if search.moved(&item) {
                todo.push(item);
            }
        }
        while let Some(item) = todo.pop() {
            if search.follows.insert(item.clone()) {
                todo.extend(readers.get(&item).into_iter().flatten().cloned());
            }
        }
        let mut steady = BTreeSet::new();
        for item in outputs {
            let read = search.across(&item).into_iter();
            steady.extend(
                read.filter(|r| !search.follows.contains(r))
                    .map(|r| r.name().clone()),
            );
            if search.follows.contains(&item) {
                search.place(&item)?;
            }
        }
        let mut found = Follows {
            steady,
            unsteady: search.unsteady(&readers),
            ..Follows::default()
        };
        for (item, step) in std::mem::take(&mut search.placed) {
            let step = step.expect("placed");
            let mut read = search.across(&item);
            read.retain(|r| search.follows.contains(r));
            found.reads.insert(item.clone(), read);
            let mut states = search.reads(&item);
            let model = match &item {
                Item::Output(_) => cell,
                Item::Input(_) => &lift.host,
            };
            let observeds = states.iter().filter(|n| model.is_observed(n));
            let components = observeds.filter_map(|n| n.split('.').next());
            let components = components.map(str::to_string).collect();
            found.components.insert(item.clone(), components);
            let mut given = states.clone();
            given.retain(|n| model.data_fed.contains_key(n) || set.contains(n));
            found.given.insert(item.clone(), given);
            states.retain(|n| {
                n == "t"
                    || match &item {
                        Item::Output(_) => lift.shares(n),
                        Item::Input(_) => lift.host.is_state(n),
                    }
            });
            found.states.insert(item.clone(), states);
            match item {
                Item::Output(name) => found.outputs.insert(name, step),
                Item::Input(name) => found.inputs.insert(name, step),
            };
        }
        Ok(found)
    }

    /// The states of the host that the value `x` follows, and `t`.
    pub fn states(&self, x: &str) -> BTreeSet<String> {
        self.through(x, &self.states)
    }

    /// The components whose observeds the value `x` reads, itself or through
    /// others.
    fn components(&self, x: &str) -> BTreeSet<String> {
        self.through(x, &self.components)
    }

    /// The names `of` gives for the value `x` and every item it reads.
    fn through(&self, x: &str, of: &BTreeMap<Item, BTreeSet<String>>) -> BTreeSet<String> {
        self.through_item(Item::Output(x.to_string()), of)
    }

    fn through_item(&self, item: Item, of: &BTreeMap<Item, BTreeSet<String>>) -> BTreeSet<String> {
        let mut todo = vec![item];
        let mut seen = BTreeSet::new();
        let mut states = BTreeSet::new();
        while let Some(item) = todo.pop() {
            states.extend(of.get(&item).into_iter().flatten().cloned());
            todo.extend(self.reads.get(&item).into_iter().flatten().cloned());
            if !seen.insert(item) {
                // Its reads are taken already.
                todo.retain(|i| !seen.contains(i));
            }
        }
        states
    }

    /// The places among `spans` of those in which `item` is invariant
    /// (spec/plan.md §6.13): nothing it reads, itself or through others,
    /// changes there.
    fn invariant(&self, item: &Item, spans: &[Span]) -> Held {
        let mut read = self.through_item(item.clone(), &self.states);
        read.extend(self.through_item(item.clone(), &self.given));
        let same = |s: &Span| read.is_disjoint(&s.changes);
        (0..spans.len()).filter(|&k| same(&spans[k])).collect()
    }

    /// The steps that give a document that reads the values `read` those of
    /// them that follow the host's state: only what these need, in order. A
    /// step holds only values that are invariant in the same of the `spans`
    /// in which the document is evaluated, whose places come with it.
    pub(crate) fn steps(&self, read: &BTreeSet<String>, spans: &[Span]) -> Vec<(Step, Held)> {
        let mut todo: Vec<Item> = read
            .iter()
            .filter(|x| self.outputs.contains_key(*x))
            .cloned()
            .map(Item::Output)
            .collect();
        let mut seen = BTreeSet::new();
        // By the place in the order, what is held in more spans first: an
        // invariant value reads invariant ones only.
        let mut steps: BTreeMap<(usize, std::cmp::Reverse<usize>, Held), Step> = BTreeMap::new();
        let mut inputs = Vec::new();
        while let Some(item) = todo.pop() {
            if !seen.insert(item.clone()) {
                continue;
            }
            todo.extend(self.reads.get(&item).into_iter().flatten().cloned());
            let held = self.invariant(&item, spans);
            match item {
                Item::Output(x) => {
                    let key = (self.outputs[&x], std::cmp::Reverse(held.len()), held);
                    steps.entry(key).or_default().outputs.insert(x);
                }
                Item::Input(x) => inputs.push((x, held)),
            };
        }
        // An input comes with the first values that may read it.
        for (x, held) in inputs {
            let from = self.inputs[&x];
            let step = (steps.iter_mut()).find(|(k, _)| k.0 >= from && k.2.is_subset(&held));
            let (_, step) = step.expect("a value reads the input");
            step.inputs.insert(x);
        }
        (steps.into_iter())
            .map(|((_, _, held), step)| (step, held))
            .collect()
    }
}

/// The kinds of an operator's documents that evaluate held inputs, not the
/// operator.
const HELD: [&str; 7] = [
    "held",
    "lagged",
    "averaged",
    "step_start",
    "held_once",
    "averaged_once",
    "step_start_once",
];

/// The names of `names` that the equations of the document `bytes` read.
fn read_of(bytes: &[u8], names: &BTreeSet<String>) -> BTreeSet<String> {
    let doc: Value = serde_json::from_slice(bytes).unwrap_or(Value::Null);
    let mut equations = Vec::new();
    let models = doc["models"].as_object();
    for (name, component) in models.into_iter().flatten() {
        crate::kept::equations(component, &mut vec![name.clone()], &mut equations);
    }
    let read = equations.into_iter().flat_map(|e| e.reads);
    read.filter(|n| names.contains(n)).collect()
}

/// The term operators of `rc` whose `components` selector covers `component`,
/// the owners of its observeds (spec/plan.md §5.4.1).
pub(crate) fn owners<'r>(
    rc: &'r RunConfig,
    component: &'r str,
) -> impl Iterator<Item = &'r String> {
    let operators = rc.at("/operators").and_then(Value::as_object);
    let covers = move |entry: &Value| match &entry["select"]["components"] {
        Value::String(c) => crate::settings::glob(c, component),
        Value::Array(list) => {
            let mut listed = list.iter().filter_map(Value::as_str);
            listed.any(|c| crate::settings::glob(c, component))
        }
        _ => false,
    };
    let operators = operators.into_iter().flatten();
    operators
        .filter(move |(_, e)| covers(e))
        .map(|(name, _)| name)
}

/// The names a node of the schedule holds itself, not through its children.
fn own_names(node: &Node) -> BTreeSet<&str> {
    fn walk<'v>(v: &'v Value, out: &mut BTreeSet<&'v str>) {
        match v {
            Value::String(s) => {
                out.insert(s);
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            Value::Object(o) => o.values().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    let child = |key: &str| matches!(key, "sequence" | "strang" | "subcycle" | "every");
    let nested = !node.children().is_empty();
    for (key, x) in &node.value {
        // The child of an `every` may be a map, which is the node's own work.
        if !(nested && child(key)) && key != "id" {
            walk(x, &mut out);
        }
    }
    out
}

impl Planned {
    /// Each document of this plan that reads a value of `names`, by its path,
    /// with those it reads.
    pub(crate) fn documents_reading(
        &self,
        names: &BTreeSet<String>,
    ) -> BTreeMap<String, BTreeSet<String>> {
        let own = self.documents.iter().flat_map(|(op, d)| {
            let kinds = d.kinds().into_iter();
            kinds.map(|(kind, bytes)| (Planned::derived_path(op, kind), bytes))
        });
        let observed = self.observed_docs.iter();
        own.chain(observed.map(|(path, _, _, bytes)| (path.clone(), bytes)))
            .map(|(path, bytes)| (path, read_of(bytes, names)))
            .filter(|(_, read)| !read.is_empty())
            .collect()
    }

    /// The inputs of `lift` that a cell reads in its own pieces: in a document
    /// of this plan, the cell's, in a node of its schedule, or in a start
    /// value. The values the host reads take the others.
    pub(crate) fn held_inputs(&self, lift: &Lift) -> BTreeSet<String> {
        let names: BTreeSet<String> = lift.inputs.keys().cloned().collect();
        let mut held: BTreeSet<String> = (self.documents_reading(&names).into_values())
            .flatten()
            .collect();
        let nodes = self.schedule.preorder();
        let of_nodes = nodes.into_iter().flat_map(own_names).map(str::to_string);
        let start = crate::model::ic_reads(&self.model.flat);
        held.extend(of_nodes.chain(start).filter(|n| names.contains(n)));
        held
    }

    /// Refuses what the steps of [`Follows`] do not serve: a derivative with
    /// respect to a state that a value follows, which no document of either
    /// side holds, an evaluation at some cells of the field only, and a value
    /// that a node would hold by the owners that `rc`, the run config as
    /// written, gives it.
    pub(crate) fn check_following(&self, follows: &Follows, rc: &RunConfig) -> Result<()> {
        let names: BTreeSet<String> = follows.outputs.keys().cloned().collect();
        let refused = |op: &str, message: String| {
            let at = format!("/operators/{}", crate::error::token(op));
            Err(refuse(codes::UNSUPPORTED_LIFT, at, message))
        };
        let read: BTreeMap<&String, BTreeSet<String>> = self
            .documents
            .iter()
            .map(|(op, d)| {
                let kinds = d
                    .kinds()
                    .into_iter()
                    .filter(|(kind, _)| !HELD.contains(kind));
                (op, kinds.flat_map(|(_, b)| read_of(b, &names)).collect())
            })
            .collect();
        for (op, read) in &read {
            let Some(x) = read.first() else { continue };
            if self.documents[*op].rhs_kind != "rhs" {
                return refused(op, format!("a solve reads {x}, a lifted value that follows the state of the components that are not lifted; a solve does not evaluate it anew"));
            }
        }
        // An operator of an explicit leaf has a Jacobian document, too, which
        // nothing evaluates.
        let differentiated =
            |op: &str| crate::schedule::differentiates(&self.resolved_schedule, op);
        for node in self.schedule.preorder() {
            let own = own_names(node);
            let of_node = || read.iter().filter(|(op, _)| own.contains(op.as_str()));
            let advanced: BTreeSet<&String> = of_node()
                .flat_map(|(op, _)| &self.operators[*op].writes)
                .collect();
            for (op, read) in of_node() {
                let d = &self.documents[*op];
                for x in read {
                    let states = follows.states(x);
                    let moved = states.iter().find(|s| advanced.contains(s));
                    if let (Some(state), true) = (moved, differentiated(op)) {
                        return refused(op, format!("its Jacobian is needed, and it reads {x}, a lifted value that follows {state}, a state the node advances: the derivative through the cells is not specified"));
                    }
                    if let Some((component, owner)) = self.would_hold(node, op, x, follows, rc) {
                        let changes = moved.or_else(|| states.get("t"));
                        if let Some(state) = changes {
                            return refused(op, format!("it reads {x}, a lifted value that follows {state}, which changes within a step of node {}, and that reads {component}, whose operator {owner} the node does not advance: the node would hold it from the start of its step (§5.4.1), and a lifted value is not held yet", node.id()));
                        }
                    }
                    if states.contains("t") && d.time_derivative.is_some() {
                        return refused(op, format!("its derivative with respect to the time is needed, and it reads {x}, a lifted value that follows the time"));
                    }
                }
            }
        }
        let at_cells = |node: &&Node| {
            crate::groups::is_grouped(node)
                || node
                    .value
                    .get("control")
                    .and_then(|c| c.get("dt_scope"))
                    .is_some_and(|s| s != "global")
        };
        for node in self.schedule.preorder().into_iter().filter(at_cells) {
            let inner = node.preorder();
            let own: BTreeSet<&str> = inner.iter().flat_map(|n| own_names(n)).collect();
            let documents = self.documents_reading(&names);
            for path in documents.keys() {
                let name = path.trim_start_matches("derived/");
                let op = name.trim_end_matches(".esm");
                let op = op.rsplit_once('.').map_or(op, |(op, _)| op);
                if own.contains(op) || op == node.id() {
                    return refused(op, format!("node {} advances parts of the field by themselves, and {op} reads a lifted value that follows the state of the components that are not lifted, which is evaluated over the whole field", node.id()));
                }
            }
        }
        Ok(())
    }

    /// Of a leaf or coupled node that takes more than one evaluation a step, a
    /// component whose observeds the value `x` reads and `node`, which advances
    /// `op`, would hold for it: one with owners, none of which `node` advances.
    /// With one of the owners.
    fn would_hold(
        &self,
        node: &Node,
        op: &str,
        x: &str,
        follows: &Follows,
        rc: &RunConfig,
    ) -> Option<(String, String)> {
        let advances = |op: &str| {
            ["leaf", "coupled"]
                .iter()
                .any(|k| lists(&node.value, k, op))
        };
        let once = node.value.get("alg").is_some_and(|a| a == "ForwardEuler");
        if once || !advances(op) {
            return None;
        }
        let components = follows.components(x).into_iter();
        components.into_iter().find_map(|c| {
            let owners: Vec<&String> = owners(rc, &c).collect();
            let held = !owners.is_empty() && !owners.iter().any(|o| advances(o));
            let owner = held.then(|| owners[0].clone())?;
            Some((c, owner))
        })
    }

    /// Where the schedule evaluates each of the `documents`, and when: once
    /// at each `visit` of the node or each `step` it takes, at each `stage`,
    /// at the `last_stage`, at each `substep`, or before each `piece` of the
    /// cells or map across the lift. A document that no run evaluates there has
    /// no entry: the Jacobian of an explicit leaf, and [`Self::sampled`].
    pub(crate) fn evaluations<'p>(&self, documents: impl Iterator<Item = &'p String>) -> Value {
        let mut out = Vec::new();
        for path in documents {
            let name = path.trim_start_matches("derived/").trim_end_matches(".esm");
            let (op, kind) = name.rsplit_once('.').unwrap_or((name, ""));
            let mut found = false;
            for node in self.schedule.preorder() {
                let part = node.value.get("split_explicit");
                let when = match (part, kind) {
                    _ if op == node.id() => "substep",
                    (Some(b), _) => match part_of(b, op, kind) {
                        Some("sampled") => match self.sampled(op, kind) {
                            Some(when) => when,
                            None => {
                                found = true;
                                continue;
                            }
                        },
                        Some(when) => when,
                        None => continue,
                    },
                    _ if !own_names(node).contains(op) => continue,
                    (None, "map") => "visit",
                    (None, "limit") => "substep",
                    (None, "jacobian") if !node.value.contains_key("linsolve") => {
                        found = true;
                        continue;
                    }
                    (None, "rhs") if !lists(&node.value, "frozen", op) => "stage",
                    _ => "step",
                };
                found = true;
                out.push(json!({
                    "document": crate::lift::host_path(path), "node": node.id(), "evaluated": when
                }));
            }
            if !found {
                out.push(json!({"document": crate::lift::host_path(path), "evaluated": "piece"}));
            }
        }
        Value::Array(out)
    }

    /// The spans in which the schedule evaluates the document `path` more than
    /// once, for the values it reads that are invariant there.
    pub(crate) fn spans(&self, path: &String) -> Vec<Span> {
        let name = path.trim_start_matches("derived/").trim_end_matches(".esm");
        let (op, kind) = name.rsplit_once('.').unwrap_or((name, ""));
        let mut out = Vec::new();
        for at in self
            .evaluations([path].into_iter())
            .as_array()
            .into_iter()
            .flatten()
        {
            let (Some(id), Some(when)) = (at["node"].as_str(), at["evaluated"].as_str()) else {
                continue;
            };
            let nodes = self.schedule.preorder();
            let node = nodes.into_iter().find(|n| n.id() == id);
            let Some(node) = node.filter(|n| n.children().is_empty()) else {
                continue;
            };
            let applied = self.applied.get(op).filter(|a| a.states.len() > 1);
            if let Some(a) = applied.filter(|_| !kind.ends_with("_once")) {
                out.push(Span {
                    node: id.to_string(),
                    changes: BTreeSet::from([a.state.clone()]),
                    states: true,
                });
            }
            // A node with no step of its own takes one a run.
            let steps = ["dt", "control", "n"].iter();
            let one = node.value.contains_key("split_explicit")
                && !steps.into_iter().any(|k| node.value.contains_key(*k))
                && matches!(when, "step" | "last_stage");
            if when != "visit" && !one {
                out.push(Span {
                    node: id.to_string(),
                    changes: self.changes(node),
                    states: false,
                });
            }
        }
        out
    }

    /// What a run of `node`, which has no children, changes: the states its
    /// operators and maps write, the parameters they and it set, the time, and
    /// the data, which are read anew as the time goes on.
    fn changes(&self, node: &Node) -> BTreeSet<String> {
        fn names(v: &Value, out: &mut BTreeSet<String>) {
            match v {
                Value::String(s) => {
                    out.insert(s.clone());
                }
                Value::Array(a) => a.iter().for_each(|x| names(x, out)),
                Value::Object(o) => {
                    out.extend(o.keys().cloned());
                    o.values().for_each(|x| names(x, out));
                }
                _ => {}
            }
        }
        fn resolved<'v>(v: &'v Value, id: &str) -> Option<&'v Value> {
            match v {
                Value::Object(o) if o.get("id").is_some_and(|x| x == id) => Some(v),
                Value::Object(o) => o.values().find_map(|x| resolved(x, id)),
                Value::Array(a) => a.iter().find_map(|x| resolved(x, id)),
                _ => None,
            }
        }
        let mut own = BTreeSet::new();
        names(&Value::Object(node.value.clone()), &mut own);
        if let Some(v) = resolved(&self.resolved_schedule, node.id()) {
            names(v, &mut own);
        }
        let mut out = BTreeSet::from(["t".to_string()]);
        out.extend(self.model.data_fed.keys().cloned());
        let operators = self.run_config.at("/operators");
        for op in own.clone() {
            if let Some(entry) = operators.and_then(|o| o.get(&op)) {
                names(entry, &mut own);
            }
            if let Some(o) = self.operators.get(&op) {
                out.extend(o.writes.iter().cloned());
            }
            out.extend(self.applied.get(&op).map(|a| a.state.clone()));
            for entry in [self.maps.get(&op), self.mapped.get(&op)]
                .into_iter()
                .flatten()
            {
                names(entry, &mut own);
            }
        }
        // The states and parameters it names, whatever for: a map's targets,
        // a bound step length, a scaled parameter.
        let model = &self.model;
        out.extend(
            own.into_iter()
                .filter(|n| model.is_state(n) || model.is_parameter(n)),
        );
        out
    }

    /// When a node with averaged inputs evaluates the document `held` or
    /// `held_once` (`kind`) of its scalar operator `op`. The document serves
    /// the only group of samples the operator has; where it has both, each
    /// has a document of its own and this one is not evaluated (§6.9).
    fn sampled(&self, op: &str, kind: &str) -> Option<&'static str> {
        let once = self.held_once.get(op);
        let shared = |x: &String| once.is_some_and(|o| o.contains(x));
        let any = |lists: &BTreeMap<String, Vec<String>>| {
            let mut names = lists.get(op).into_iter().flatten();
            names.any(|x| shared(x) == (kind == "held_once"))
        };
        match (any(&self.averaged), any(&self.step_start)) {
            (true, true) => None,
            (false, true) => Some("step"),
            _ => Some("substep"),
        }
    }
}

/// Whether the list `key` of `node`, or of a part of it, names `op`.
fn lists(node: &Map<String, Value>, key: &str, op: &str) -> bool {
    fn names(v: &Value, op: &str) -> bool {
        match v {
            Value::String(s) => s == op,
            Value::Array(a) => a.iter().any(|x| names(x, op)),
            Value::Object(o) => o.values().any(|x| names(x, op)),
            _ => false,
        }
    }
    node.get(key).is_some_and(|v| names(v, op))
}

/// When a `split_explicit` node evaluates the document `kind` of `op`
/// (spec/run-config.md §4.11): `sampled` where the operator's own groups of
/// inputs decide it ([`Planned::sampled`]).
fn part_of(body: &Value, op: &str, kind: &str) -> Option<&'static str> {
    let body = body.as_object()?;
    let of = |key: &str| lists(body, key, op);
    let fast = of("fast") || of("implicit_after");
    let named = fast
        || [
            "slow",
            "scalar",
            "scalar_last",
            "finish_last",
            "frozen",
            "frozen_first",
            "stage_map",
        ]
        .iter()
        .any(|k| of(k));
    if !named {
        return None;
    }
    Some(match kind {
        "held" | "held_once" if fast => "stage",
        "held" | "held_once" if !body.contains_key("average") => "step",
        "held" | "held_once" => "sampled",
        "lagged" | "averaged" | "averaged_once" => "substep",
        "step_start" | "step_start_once" => "step",
        _ if of("frozen") || of("frozen_first") => "step",
        _ if fast => "substep",
        _ if of("slow") || of("scalar") || of("stage_map") => "stage",
        _ => "last_stage",
    })
}
