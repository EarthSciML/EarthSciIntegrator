//! Pass 1 selection and operators (spec/plan.md §5.1.3–§5.1.4) and pass 3,
//! the DOF sets (§5.3).

use crate::error::{codes, ptr, refuse, Result};
use crate::locality::{Class, Locality};
use crate::model::ModelInfo;
use crate::runconfig::RunConfig;
use crate::terms::Term;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// An operator: a set of terms in term order, with its `bind_dt`.
#[derive(Debug, Clone, PartialEq)]
pub struct Operator {
    pub name: String,
    /// Positions of its terms in the planner's term list.
    pub terms: Vec<usize>,
    /// The run config's `bind_dt` for it, if any.
    pub bind_dt: Option<Value>,
    /// Whether it is a default operator (spec/run-config.md §3.3).
    pub is_default: bool,
    /// Pass 3: the dependent variables of its terms, sorted.
    pub writes: Vec<String>,
    /// Pass 3: the names its terms read, sorted.
    pub reads: Vec<String>,
    /// Pass 3: the data-fed parameters among `reads` (§5.3, D87), sorted.
    pub forcing: Vec<String>,
    /// Pass 2: its class and radius.
    pub locality: Locality,
    /// An algebraic operator's residuals (§5.9.1), in flattened equation
    /// order; empty for a term operator.
    pub residuals: Vec<crate::algebraic::Residual>,
    /// Once its solving node is paired (§5.9.5), each residual's unknown.
    pub pairing: Vec<String>,
    /// The frozen observeds of its solving node (spec/plan.md §6.5:
    /// picard's freeze, then rel_change, scale and bound observeds) and how
    /// many of the first are picard's freeze (0 for a node that is not a
    /// picard solve).
    pub frozen: Vec<String>,
    pub nfreeze: usize,
    /// Whether a `relax` node solves it, so its frozen residual document
    /// also gives the residual (spec/plan.md §6.5, D245).
    pub frozen_gives_residual: bool,
    /// Its solve-invariant observeds (spec/plan.md §6.13, D251), which its
    /// residual and frozen residual documents read from its invariant
    /// document; empty when the pass found none.
    pub invariant: Vec<String>,
}

impl Operator {
    /// Whether it is an algebraic operator (§5.9.1).
    pub fn is_algebraic(&self) -> bool {
        !self.residuals.is_empty()
    }
}

/// A term operator's selector.
struct Selector<'a> {
    name: &'a str,
    components: Option<Vec<&'a str>>,
    variables: Option<Vec<&'a str>>,
    locality: Option<Vec<Class>>,
    terms: Option<Vec<&'a str>>,
}

/// A string or an array of strings, as a list.
pub(crate) fn strings(v: Option<&Value>) -> Option<Vec<&str>> {
    match v? {
        Value::String(s) => Some(vec![s.as_str()]),
        Value::Array(a) => Some(a.iter().filter_map(Value::as_str).collect()),
        _ => None,
    }
}

/// A component `c` in a selector covers a component `p` (§5.1.2).
pub(crate) fn covers(c: &str, p: &str) -> bool {
    p == c || (p.starts_with(c) && p[c.len()..].starts_with('.'))
}

impl Selector<'_> {
    /// `reads` is §5.1.2 rule 2's set R of a term with no owner (empty for a
    /// term with one): such a term matches `components` when every component
    /// of R is covered by a listed one (D162).
    fn matches(&self, t: &Term, loc: Class, reads: &BTreeSet<&str>) -> bool {
        if let Some(cs) = &self.components {
            let covered = match &t.owner {
                Some(owner) => cs.iter().any(|c| covers(c, owner)),
                None => !reads.is_empty() && reads.iter().all(|r| cs.iter().any(|c| covers(c, r))),
            };
            if !covered {
                return false;
            }
        }
        if let Some(vs) = &self.variables {
            if !vs.contains(&t.variable.as_str()) {
                return false;
            }
        }
        if let Some(ls) = &self.locality {
            if !ls.contains(&loc) {
                return false;
            }
        }
        if let Some(ts) = &self.terms {
            if !ts.contains(&t.provenance.as_str()) {
                return false;
            }
        }
        true
    }

    /// spec/run-config.md §3.1 for an algebraic equation: `components`
    /// covers its owner, `variables` lists a name it reads, `terms` lists
    /// its id, and a `locality` key never matches.
    fn matches_residual(&self, r: &crate::algebraic::Residual) -> bool {
        if self.locality.is_some() {
            return false;
        }
        if let Some(cs) = &self.components {
            let Some(owner) = &r.owner else {
                return false;
            };
            if !cs.iter().any(|c| covers(c, owner)) {
                return false;
            }
        }
        if let Some(vs) = &self.variables {
            if !vs.iter().any(|v| r.reads.contains(*v)) {
                return false;
            }
        }
        if let Some(ts) = &self.terms {
            if !ts.contains(&r.id.as_str()) {
                return false;
            }
        }
        true
    }
}

/// Whether some `bind_dt` of the run config (an operator's or a node's)
/// binds the parameter `p`.
fn bound_by_bind_dt(rc: &RunConfig, p: &str) -> bool {
    fn walk(v: &Value, p: &str) -> bool {
        match v {
            Value::Object(m) => {
                m.get("bind_dt")
                    .and_then(Value::as_object)
                    .is_some_and(|b| b.contains_key(p))
                    || m.values().any(|x| walk(x, p))
            }
            Value::Array(a) => a.iter().any(|x| walk(x, p)),
            _ => false,
        }
    }
    rc.at("").is_some_and(|v| walk(v, p))
}

/// The solved unknowns the run config's operators list in `mapped` (D200),
/// as written; spec/plan.md §5.9.8 checks the lists.
pub fn mapped_names(rc: &RunConfig) -> BTreeSet<String> {
    listed_names(rc, "mapped")
}

/// The solved unknowns the run config's operators list in `seeded` (D207),
/// as written; spec/plan.md §5.9.9 checks the lists.
pub fn seeded_names(rc: &RunConfig) -> BTreeSet<String> {
    listed_names(rc, "seeded")
}

fn listed_names(rc: &RunConfig, key: &str) -> BTreeSet<String> {
    rc.at("/operators")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|ops| ops.values())
        .filter_map(|op| op.get(key).and_then(Value::as_array))
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

/// §5.1.5 (D132): each map operator of the run config, operators and then
/// targets in code-point order: the target a state that is not a solved
/// unknown (unless an operator's `mapped` or `seeded` lists it, D200, D207), or a scalar parameter neither data-fed nor bound by a
/// `bind_dt` (D146; `unsupported_map_parameter_target` for an array
/// parameter, `map_parameter_target_invalid` for the others), the source an
/// observed (`name_unresolved`, `name_wrong_kind`) of the target's shape
/// (`map_shape_mismatch`), all at `/operators/<op>/map/<target>`. Each is
/// its plan entry: `kind`, `map`, `writes` and `bind_dt` when given.
pub fn maps(rc: &RunConfig, info: &ModelInfo) -> Result<BTreeMap<String, Value>> {
    let mut out = BTreeMap::new();
    let Some(declared) = rc.at("/operators").and_then(Value::as_object) else {
        return Ok(out);
    };
    let names: BTreeSet<&String> = declared.keys().collect();
    let mut listed = mapped_names(rc);
    listed.extend(seeded_names(rc));
    for name in names {
        let op = &declared[name.as_str()];
        let Some(mp) = op.get("map").and_then(Value::as_object) else {
            continue;
        };
        let targets: BTreeSet<&String> = mp.keys().collect();
        for tg in &targets {
            let at = ptr(&ptr(&ptr("/operators", name), "map"), tg);
            let src = mp[tg.as_str()].as_str().unwrap_or_default();
            if !info.is_name(tg) {
                return Err(refuse(
                    codes::NAME_UNRESOLVED,
                    at,
                    format!("map target {tg} is not a name of the flattened model"),
                ));
            }
            // D146: a scalar parameter, neither data-fed nor bound to a
            // step size, may be a target; an array parameter is not yet.
            let param = info.is_parameter(tg);
            if param {
                let shaped = info
                    .flat
                    .parameters
                    .get(tg.as_str())
                    .and_then(|v| v.shape.as_ref())
                    .is_some_and(|s| !s.is_empty());
                if shaped {
                    return Err(refuse(
                        codes::UNSUPPORTED_MAP_PARAMETER_TARGET,
                        at,
                        format!("map target {tg} is an array parameter; only a scalar parameter may be a map target (D146)"),
                    ));
                }
                if info.data_fed.contains_key(tg.as_str()) || bound_by_bind_dt(rc, tg) {
                    return Err(refuse(
                        codes::MAP_PARAMETER_TARGET_INVALID,
                        at,
                        format!("map target {tg} is a data-fed parameter or one a bind_dt binds; its value comes from elsewhere (D146)"),
                    ));
                }
            }
            let solved = info.solved.contains(tg.as_str());
            if !param && (!info.is_state(tg) || (solved && !listed.contains(tg.as_str()))) {
                let what = if solved {
                    "a solved algebraic unknown that no operator's mapped or seeded lists (D200, D207)"
                } else {
                    "not a state"
                };
                return Err(refuse(
                    codes::NAME_WRONG_KIND,
                    at,
                    format!("map target {tg} is {what}"),
                ));
            }
            if !info.is_name(src) {
                return Err(refuse(
                    codes::NAME_UNRESOLVED,
                    at,
                    format!("map source {src} is not a name of the flattened model"),
                ));
            }
            // §7.8: a value of the cells is an observed there.
            if !info.is_observed(src) && !info.of_cells.contains(src) {
                return Err(refuse(
                    codes::NAME_WRONG_KIND,
                    at,
                    format!("map source {src} is not an observed"),
                ));
            }
            let ss = crate::algebraic::observed_shape(info, src);
            let ts = if param {
                Vec::new()
            } else {
                info.shapes.get(tg.as_str()).cloned().unwrap_or_default()
            };
            if ss != ts {
                return Err(refuse(
                    codes::MAP_SHAPE_MISMATCH,
                    at,
                    format!("map source {src} has the shape {ss:?}, its target {tg} {ts:?}"),
                ));
            }
        }
        let mut e = Map::new();
        e.insert("kind".into(), json!("map"));
        e.insert(
            "map".into(),
            Value::Object(
                targets
                    .iter()
                    .map(|t| ((*t).clone(), mp[t.as_str()].clone()))
                    .collect(),
            ),
        );
        e.insert("writes".into(), json!(targets));
        if let Some(b) = op.get("bind_dt") {
            e.insert("bind_dt".into(), b.clone());
        }
        out.insert(name.clone(), Value::Object(e));
    }
    Ok(out)
}

/// Selection (§5.1.3): every term goes to the one term operator whose
/// selector matches it, or to the default operator of its locality.
/// `localities` are the terms' classes (pass 2), in term order.
pub fn select(
    rc: &RunConfig,
    info: &ModelInfo,
    terms: &[Term],
    localities: &[Locality],
) -> Result<BTreeMap<String, Operator>> {
    // Operators in code-point order of their names.
    let declared: BTreeMap<&str, &Value> = rc
        .at("/operators")
        .and_then(Value::as_object)
        .map(|m| m.iter().map(|(k, v)| (k.as_str(), v)).collect())
        .unwrap_or_default();
    // Map operators take no terms (§5.1.5, D132).
    let declared: BTreeMap<&str, &Value> = declared
        .into_iter()
        .filter(|(_, op)| op.get("map").is_none())
        .collect();
    let mut selectors = Vec::new();
    for (name, op) in &declared {
        let sel = &op["select"];
        let base = ptr(&ptr("/operators", name), "select");
        let variables = strings(sel.get("variables"));
        if let Some(vs) = &variables {
            let list = sel["variables"].is_array();
            for (i, v) in vs.iter().enumerate() {
                let at = if list {
                    ptr(&ptr(&base, "variables"), i)
                } else {
                    ptr(&base, "variables")
                };
                if !info.is_name(v) {
                    return Err(refuse(
                        codes::NAME_UNRESOLVED,
                        at,
                        format!("{v} is not a name of the flattened model"),
                    ));
                }
                if !info.is_state(v) {
                    return Err(refuse(
                        codes::NAME_WRONG_KIND,
                        at,
                        format!("{v} is not a state variable or solved unknown"),
                    ));
                }
            }
        }
        selectors.push(Selector {
            name,
            components: strings(sel.get("components")),
            variables,
            locality: strings(sel.get("locality"))
                .map(|ls| ls.into_iter().filter_map(Class::parse).collect()),
            terms: strings(sel.get("terms")),
        });
    }
    let any_components = selectors.iter().any(|s| s.components.is_some());
    let mut assigned: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut defaults = BTreeSet::new();
    for (i, t) in terms.iter().enumerate() {
        let loc = localities[i].class;
        let owner_names;
        let reads = if t.owner.is_none() {
            owner_names = crate::terms::owner_names(info, &t.names);
            crate::terms::read_components(&t.variable, &owner_names, &info.inline)
        } else {
            BTreeSet::new()
        };
        let matched: Vec<&str> = selectors
            .iter()
            .filter(|s| s.matches(t, loc, &reads))
            .map(|s| s.name)
            .collect();
        match matched.as_slice() {
            [one] => assigned.entry(one.to_string()).or_default().push(i),
            [first, second, ..] => {
                return Err(refuse(
                    codes::TERM_SELECTED_TWICE,
                    ptr("/operators", first),
                    format!(
                        "term ({}, {}, {}) is selected by both {first} and {second}",
                        t.variable, t.contribution, t.summand
                    ),
                ))
            }
            [] if t.owner.is_none() && any_components => {
                return Err(refuse(
                    codes::AMBIGUOUS_TERM_OWNER,
                    "/operators",
                    format!(
                        "term ({}, {}, {}) reads components {} and has no owner; no selector takes it while a selector uses components (select it by terms or variables, or by components covering every one it reads, D162)",
                        t.variable,
                        t.contribution,
                        t.summand,
                        reads.into_iter().collect::<Vec<_>>().join(", ")
                    ),
                ));
            }
            [] => {
                let name = loc.default_operator();
                defaults.insert(name.clone());
                assigned.entry(name).or_default().push(i);
            }
        }
    }
    // §5.9.1: algebraic equations; unmatched ones go to `default_algebraic`.
    let mut rassigned: BTreeMap<String, Vec<crate::algebraic::Residual>> = BTreeMap::new();
    for r in &info.residuals {
        let matched: Vec<&str> = selectors
            .iter()
            .filter(|s| s.matches_residual(r))
            .map(|s| s.name)
            .collect();
        if let [first, second, ..] = matched.as_slice() {
            return Err(refuse(
                codes::TERM_SELECTED_TWICE,
                ptr("/operators", first),
                format!(
                    "algebraic equation {} is selected by both {first} and {second}",
                    r.id
                ),
            ));
        }
        let name = matched
            .first()
            .map_or("default_algebraic", |n| *n)
            .to_string();
        rassigned.entry(name).or_default().push(r.clone());
    }
    for s in &selectors {
        if !assigned.contains_key(s.name) && !rassigned.contains_key(s.name) {
            return Err(refuse(
                codes::SELECTOR_MATCHES_NOTHING,
                ptr(&ptr("/operators", s.name), "select"),
                format!("the selector of {} matches no term", s.name),
            ));
        }
    }
    for s in &selectors {
        if assigned.contains_key(s.name) && rassigned.contains_key(s.name) {
            return Err(refuse(
                codes::OPERATOR_MIXES_KINDS,
                ptr("/operators", s.name),
                format!("the selector of {} matches both right-hand-side terms and algebraic equations (spec/plan.md §5.9.1)", s.name),
            ));
        }
    }
    let mut out = BTreeMap::new();
    for (name, rs) in rassigned {
        let bind_dt = declared
            .get(name.as_str())
            .and_then(|op| op.get("bind_dt"))
            .cloned();
        out.insert(
            name.clone(),
            Operator {
                is_default: name == "default_algebraic",
                name,
                terms: vec![],
                bind_dt,
                writes: vec![],
                reads: vec![],
                forcing: vec![],
                locality: Locality {
                    class: Class::Pointwise,
                    radius: BTreeMap::new(),
                },
                residuals: rs,
                pairing: vec![],
                frozen: vec![],
                nfreeze: 0,
                frozen_gives_residual: false,
                invariant: Vec::new(),
            },
        );
    }
    for (name, idx) in assigned {
        let bind_dt = declared
            .get(name.as_str())
            .and_then(|op| op.get("bind_dt"))
            .cloned();
        let (writes, reads) = dof_sets(info, idx.iter().map(|&i| &terms[i]));
        let forcing = info.forcing_among(&reads);
        out.insert(
            name.clone(),
            Operator {
                is_default: defaults.contains(&name),
                name,
                terms: idx,
                bind_dt,
                writes,
                reads,
                forcing,
                locality: Locality {
                    class: Class::Pointwise,
                    radius: BTreeMap::new(),
                },
                residuals: vec![],
                pairing: vec![],
                frozen: vec![],
                nfreeze: 0,
                frozen_gives_residual: false,
                invariant: Vec::new(),
            },
        );
    }
    Ok(out)
}

/// Pass 3 (§5.3): `writes`, the dependent variables of the terms, and
/// `reads`, every name the terms reference with, transitively, the names
/// the definitions of the observeds among them reference. Both sorted by
/// code point and duplicate-free.
pub fn dof_sets<'a>(
    info: &ModelInfo,
    terms: impl IntoIterator<Item = &'a Term>,
) -> (Vec<String>, Vec<String>) {
    let mut writes = BTreeSet::new();
    let mut names = BTreeSet::new();
    for t in terms {
        writes.insert(t.variable.clone());
        names.extend(t.names.iter().cloned());
    }
    let reads = info.close_over_observeds(&names);
    (writes.into_iter().collect(), reads.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::covers;

    #[test]
    fn component_cover() {
        assert!(covers("Chem", "Chem"));
        assert!(covers("Chem", "Chem.Gas"));
        assert!(!covers("Chem", "Chemistry"));
        assert!(!covers("Chem.Gas", "Chem"));
    }
}
