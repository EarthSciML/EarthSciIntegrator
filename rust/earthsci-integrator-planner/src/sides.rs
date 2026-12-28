//! The sides of a plan with a recorded lift (spec/plan.md §7.8): the host,
//! every component that is not lifted, and the cell of each lift. Each side
//! is planned from a run config of its own, which holds the operators and
//! the children of the root sequence that belong to it; the children in a
//! row that belong to one side are a piece. A map whose sources are on one
//! side and whose targets on another is a piece of its own, and belongs to
//! neither run config.

use crate::error::{codes, refuse, token, Result};
use crate::runconfig::RunConfig;
use crate::schedule;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// Whom a component, an operator or a child of the schedule belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Side {
    Host,
    /// The cell of the lift with this index in the plan's `lifts`.
    Cell(usize),
}

impl Side {
    fn name(self) -> String {
        match self {
            Side::Host => "the components that are not lifted".into(),
            Side::Cell(i) => format!("the components of lift {}", i + 1),
        }
    }
}

/// What runs in one go between two changes of side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// Children of the root sequence in a row that belong to one side. The
    /// range counts the side's own children, those of its own run config.
    Children { side: Side, range: Range<usize> },
    /// A map from observeds of one side to states of another.
    Map(Crossing),
}

/// A map operator across the line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Crossing {
    pub operator: String,
    pub from: Side,
    pub to: Side,
    /// Each target with its source, by code point of the target.
    pub map: BTreeMap<String, String>,
}

/// Each side's run config, and the pieces in the order they run.
pub struct Split {
    pub configs: BTreeMap<Side, RunConfig>,
    pub pieces: Vec<Piece>,
}

/// The components of each side.
pub type Components = BTreeMap<Side, BTreeSet<String>>;

fn unsupported(at: impl Into<String>, message: impl Into<String>) -> crate::error::PlanError {
    refuse(codes::UNSUPPORTED_LIFT, at, message.into())
}

/// The sides whose components the first segment of `name`, a component or a
/// variable, names or matches.
fn sides_of(name: &str, components: &Components) -> BTreeSet<Side> {
    let owner = name.split('.').next().unwrap_or(name);
    let matches = |set: &BTreeSet<String>| set.iter().any(|c| crate::settings::glob(owner, c));
    let of = components.iter().filter(|(_, set)| matches(set));
    of.map(|(side, _)| *side).collect()
}

fn strings<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
    match v {
        Value::String(s) => out.push(s),
        Value::Array(a) => a.iter().for_each(|x| strings(x, out)),
        Value::Object(o) => o.iter().for_each(|(k, x)| {
            out.push(k);
            strings(x, out);
        }),
        _ => {}
    }
}

/// The one side `found` holds; a refusal at `at` when it is not one.
fn one(found: &BTreeSet<Side>, at: &str, what: &str) -> Result<Side> {
    match found.iter().collect::<Vec<_>>()[..] {
        [side] => Ok(*side),
        [] => Err(unsupported(
            at,
            format!("{what} names no component, so it cannot be said which side of the lift it belongs to"),
        )),
        [a, b, ..] => Err(unsupported(
            at,
            format!("{what} names both {} and {}; each is advanced by operators and nodes of its own", a.name(), b.name()),
        )),
    }
}

/// The side of the operator `entry`: that of the components and variables it
/// names.
fn operator_side(entry: &Value, at: &str, components: &Components) -> Result<Side> {
    let mut names = Vec::new();
    for key in ["components", "variables", "terms"] {
        strings(&entry["select"][key], &mut names);
    }
    for key in ["map", "mapped", "seeded"] {
        strings(&entry[key], &mut names);
    }
    if let Some(bound) = entry["bind_dt"].as_object() {
        names.extend(bound.keys().map(String::as_str));
    }
    let found = names.iter().flat_map(|n| sides_of(n, components)).collect();
    one(&found, at, "the operator")
}

/// Whom an operator of the run config belongs to.
enum Owner {
    One(Side),
    Across(Crossing),
}

fn owner(name: &str, entry: &Value, at: &str, components: &Components) -> Result<Owner> {
    let Some(map) = entry["map"].as_object() else {
        return operator_side(entry, at, components).map(Owner::One);
    };
    let sides = |names: Vec<&str>| -> BTreeSet<Side> {
        names.iter().flat_map(|n| sides_of(n, components)).collect()
    };
    let to = sides(map.keys().map(String::as_str).collect());
    let from = sides(map.values().filter_map(Value::as_str).collect());
    let only = |found: &BTreeSet<Side>| found.first().copied().filter(|_| found.len() == 1);
    let (to, from) = match (only(&to), only(&from)) {
        (Some(to), Some(from)) if to != from => (to, from),
        (Some(_), Some(_)) => return operator_side(entry, at, components).map(Owner::One),
        _ => {
            return Err(unsupported(
                at,
                "the map has targets, or sources, on both sides of a recorded lift, or on none; a map either stays on one side or goes from one to the other",
            ))
        }
    };
    if entry.get("bind_dt").is_some() {
        return Err(unsupported(
            format!("{at}/bind_dt"),
            "a map from one side of a recorded lift to the other binds no step size yet",
        ));
    }
    let source = |v: &Value| v.as_str().unwrap_or_default().to_string();
    Ok(Owner::Across(Crossing {
        operator: name.to_string(),
        from,
        to,
        map: map.iter().map(|(t, s)| (t.clone(), source(s))).collect(),
    }))
}

/// Splits `rc` between the sides that `components` gives.
pub fn split(
    rc: &RunConfig,
    components: &Components,
    lift_axes: &[BTreeSet<String>],
) -> Result<Split> {
    let children = rc.at("/schedule/sequence").and_then(Value::as_array);
    let Some(children) = children else {
        return Err(unsupported(
            "/schedule",
            "a model with states on both sides of a recorded lift is advanced by a `sequence`, whose children each belong to one side",
        ));
    };
    let empty = Map::new();
    let operators = rc
        .at("/operators")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let mut side_of: BTreeMap<&str, Side> = BTreeMap::new();
    let mut across: BTreeMap<&str, Crossing> = BTreeMap::new();
    for (name, entry) in operators {
        match owner(
            name,
            entry,
            &format!("/operators/{}", token(name)),
            components,
        )? {
            Owner::One(side) => {
                side_of.insert(name, side);
            }
            Owner::Across(crossing) => {
                across.insert(name, crossing);
            }
        }
    }
    let mut pieces: Vec<Piece> = Vec::new();
    let mut own: BTreeMap<Side, Vec<Value>> = components.keys().map(|s| (*s, Vec::new())).collect();
    // The ids of the root's children, with the piece each is in.
    let mut ids: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, child) in children.iter().enumerate() {
        let at = format!("/schedule/sequence/{i}");
        let root = schedule::parse(child, format!("root.{i}"), at.clone(), false);
        let mut ops = Vec::new();
        let mut variables = Vec::new();
        for n in root.preorder() {
            ops.extend(schedule::named_ops(n));
            ops.extend(schedule::stage_map_ops(n));
            if let Some(map) = n.value.get("map").and_then(Value::as_str) {
                ops.push((map.to_string(), n.key_ptr("map")));
            }
            for key in ["bind_dt", "limits"] {
                if let Some(v) = n.value.get(key) {
                    strings(v, &mut variables);
                }
            }
            for entry in n
                .value
                .get("uses_increment")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                strings(&entry["states"], &mut variables);
            }
        }
        let names = ops.iter().map(|(name, _)| name.as_str());
        if let Some(name) = names.clone().find(|n| across.contains_key(*n)) {
            let node = child
                .as_object()
                .map_or(0, |o| o.keys().filter(|k| *k != "id").count());
            if node != 1 || child["map"].as_str() != Some(name) {
                return Err(unsupported(
                    at,
                    format!("the map {name} goes from one side of a recorded lift to the other; it runs only as a node of the root sequence"),
                ));
            }
            if let Some(id) = child.get("id").and_then(Value::as_str) {
                ids.insert(id, pieces.len());
            }
            pieces.push(Piece::Map(across[name].clone()));
            continue;
        }
        let found = names.filter_map(|n| side_of.get(n).copied()).chain(
            variables
                .into_iter()
                .filter(|n| n.contains('.'))
                .flat_map(|n| sides_of(n, components)),
        );
        let side = one(&found.collect(), &at, "the node")?;
        let list = own.entry(side).or_default();
        match pieces.last_mut() {
            Some(Piece::Children { side: last, range }) if *last == side => range.end += 1,
            _ => pieces.push(Piece::Children {
                side,
                range: list.len()..list.len() + 1,
            }),
        }
        if let Some(uses) = child.get("uses_increment") {
            let mut from = uses
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|u| u["from"].as_str());
            let other = from.find(|n| {
                n.starts_with("root.") || ids.get(*n).is_some_and(|p| *p + 1 != pieces.len())
            });
            if let Some(n) = other {
                return Err(unsupported(
                    format!("{at}/uses_increment"),
                    format!("the increment of {n} is not kept while the other side of a recorded lift runs"),
                ));
            }
        }
        if let Some(id) = child.get("id").and_then(Value::as_str) {
            ids.insert(id, pieces.len() - 1);
        }
        list.push(child.clone());
    }
    let mut configs = BTreeMap::new();
    for (side, list) in own {
        let mut value = rc.value.clone();
        if let Some(config) = value.as_object_mut().filter(|_| side == Side::Host) {
            config.remove("lifts");
            // The whole field's, which the cell's plan holds.
            config.remove("output");
        }
        let of_side = |n: &str| sides_of(n, components).contains(&side);
        value["schedule"]["sequence"] = Value::Array(list);
        value["operators"] = operators
            .iter()
            .filter(|(n, _)| side_of.get(n.as_str()) == Some(&side))
            .map(|(n, e)| (n.clone(), e.clone()))
            .collect::<Map<_, _>>()
            .into();
        if let Some(inline) = value.get_mut("inline").and_then(Value::as_array_mut) {
            inline.retain(|c| c.as_str().is_some_and(of_side));
        }
        if let Some(scale) = value
            .get_mut("sampling_scale")
            .and_then(Value::as_object_mut)
        {
            scale.retain(|n, _| of_side(n));
        }
        if let Side::Cell(i) = side {
            drop_axes(&mut value, &lift_axes[i]);
        }
        configs.insert(
            side,
            RunConfig {
                value,
                ..rc.clone()
            },
        );
    }
    Ok(Split { configs, pieces })
}

/// The names of the lift's axes mean nothing to its cell.
fn drop_axes(config: &mut Value, axes: &BTreeSet<String>) {
    let lifted = |v: &Value| v.as_str().is_some_and(|a| axes.contains(a));
    let Some(given) = config.get_mut("axes").and_then(Value::as_object_mut) else {
        return;
    };
    if let Some(list) = given.get_mut("horizontal").and_then(Value::as_array_mut) {
        list.retain(|a| !lifted(a));
    }
    if given.get("vertical").is_some_and(lifted) {
        given.remove("vertical");
    }
    if let Some(faces) = given.get_mut("faces").and_then(Value::as_object_mut) {
        faces.retain(|_, cell| !lifted(cell));
    }
}

impl Crossing {
    /// The file of the crossing's document within the plan of its sources'
    /// side.
    pub fn document(&self) -> String {
        format!("derived/{}.{CROSSING_KIND}.esm", self.operator)
    }
}

/// The kind of a crossing's document in `derived`.
pub const CROSSING_KIND: &str = "crossing";

/// The plan's entry `pieces`.
pub fn pieces_json(pieces: &[Piece]) -> Value {
    let of = |side: &Side| match side {
        Side::Host => json!("host"),
        Side::Cell(i) => json!(i),
    };
    let entry = |p: &Piece| match p {
        Piece::Children { side, range } => {
            json!({"of": of(side), "children": [range.start, range.end]})
        }
        Piece::Map(c) => {
            let states: Map<String, Value> = c
                .map
                .keys()
                .enumerate()
                .map(|(i, t)| (t.clone(), json!(crate::algebraic::frozen_state(i + 1))))
                .collect();
            let document = match c.from {
                Side::Host => crate::lift::host_path(&c.document()),
                Side::Cell(_) => c.document(),
            };
            json!({"map": c.operator, "from": of(&c.from), "to": of(&c.to), "document": document, "states": states})
        }
    };
    pieces.iter().map(entry).collect()
}
