//! Pass 8's `rhs_sum` (spec/plan.md §8.1, D91): the operators'
//! right-hand-side documents, loaded and flattened from their bytes, sum to
//! the flattened model, compared structurally. Nothing is built or
//! evaluated.

use crate::derived;
use crate::model::{defined_observed, differentiated, node, ModelInfo};
use crate::terms::{additive_terms, is_literal_zero};
use earthsci_ast::{Expr, FlattenedSystem, ModelVariable};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// An expression's canonical form (§8.1): EarthSciAST's serialization as
/// `stable_json` writes it (§2.2).
pub fn canonical(e: &Expr) -> String {
    earthsci_astdiff::stable_json(&serde_json::to_value(e).unwrap_or(Value::Null))
}

/// A JSON value with every number a binary64 value.
fn float_form(v: Value) -> Value {
    match v {
        Value::Number(n) => n.as_f64().map_or(Value::Null, |x| serde_json::json!(x)),
        Value::Array(a) => Value::Array(a.into_iter().map(float_form).collect()),
        Value::Object(o) => Value::Object(o.into_iter().map(|(k, v)| (k, float_form(v))).collect()),
        v => v,
    }
}

/// A declared `default` as §8.1 compares it: its `stable_json` text with
/// every number read as binary64, or `None`.
fn default_form(v: &ModelVariable) -> Option<String> {
    v.default.as_ref().map(|d| {
        earthsci_astdiff::stable_json(&float_form(serde_json::to_value(d).unwrap_or(Value::Null)))
    })
}

/// A declared shape: its index-set names, empty for none.
fn shape_form(v: &ModelVariable) -> Vec<String> {
    v.shape.clone().unwrap_or_default()
}

/// §8.1's summands of a state equation's right-hand side `rhs`, canonical:
/// none when `rhs` is the state's zero right-hand side `zero` (§6.1.2,
/// canonical); else the summands of §5.1.1 (`additive_terms`, literal
/// zeros dropped) of `rhs`, or of the body of its `faq` when `lifted`.
/// `None` when `lifted` and `rhs` is no `faq`.
fn summands(rhs: &Expr, zero: &str, lifted: bool) -> Option<Vec<String>> {
    if canonical(rhs) == zero {
        return Some(Vec::new());
    }
    let body = if lifted {
        node(rhs)
            .filter(|n| n.op == "faq")
            .and_then(|n| n.expr.as_deref())?
    } else {
        rhs
    };
    Some(
        additive_terms(body)
            .iter()
            .filter(|t| !is_literal_zero(t))
            .map(canonical)
            .collect(),
    )
}

/// The `faq` node's `output_idx`, or `None` when `e` is no `faq`.
fn faq_output_idx(e: &Expr) -> Option<Vec<String>> {
    node(e)
        .filter(|n| n.op == "faq")
        .and_then(|n| n.output_idx.clone())
}

type Definitions = BTreeMap<String, Vec<(String, String)>>;

/// The definitions of the model's observeds `obs` in `flat`, canonical, by
/// observed: `(lhs, rhs)` in equation order.
fn observed_forms(flat: &FlattenedSystem, obs: &BTreeSet<&str>) -> Definitions {
    let mut out = Definitions::new();
    for eq in &flat.equations {
        if differentiated(&eq.lhs).is_some() {
            continue;
        }
        if let Some(y) = defined_observed(&eq.lhs).filter(|y| obs.contains(y)) {
            out.entry(y.to_string())
                .or_default()
                .push((canonical(&eq.lhs), canonical(&eq.rhs)));
        }
    }
    out
}

/// The `ic` equations of `flat`, canonical, sorted.
fn ic_forms(flat: &FlattenedSystem) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = flat
        .field_ics
        .iter()
        .map(|(x, e)| (x.clone(), canonical(e)))
        .collect();
    out.sort();
    out
}

/// §8.1's `rhs_sum`: the flattened right-hand-side documents `docs`
/// (operator, flattened document, in code-point order of the operator)
/// sum to the flattened model. Returns the number of summands compared, or
/// the first difference found.
pub fn rhs_sum(
    info: &ModelInfo,
    docs: &[(&str, &FlattenedSystem)],
    held: &BTreeMap<String, Vec<String>>,
) -> Result<usize, String> {
    let mut sum = RhsSum::new(info)?;
    for &(name, doc) in docs {
        sum.add(name, doc, held)?;
    }
    sum.finish()
}

/// The structural comparison keeps only canonical summands from each
/// right-hand side, so each flattened system can be released in pass 4.
pub(crate) struct RhsSum<'a> {
    info: &'a ModelInfo,
    obs: BTreeSet<&'a str>,
    zeros: BTreeMap<&'a str, String>,
    want: BTreeMap<&'a str, Vec<String>>,
    lifted: BTreeMap<&'a str, bool>,
    output_idx: BTreeMap<&'a str, Option<Vec<String>>>,
    observeds: Definitions,
    ics: Vec<(String, String)>,
    declared_params: BTreeSet<&'a str>,
    states: BTreeSet<&'a str>,
    got: BTreeMap<&'a str, Vec<String>>,
}

impl<'a> RhsSum<'a> {
    pub(crate) fn new(info: &'a ModelInfo) -> Result<Self, String> {
        let flat = &info.flat;
        let obs: BTreeSet<&str> = flat.observed_variables.keys().map(String::as_str).collect();
        let mut zeros = BTreeMap::new();
        for x in &info.states {
            let e: Expr = serde_json::from_value(derived::zero(info, x))
                .map_err(|e| format!("the zero right-hand side of {x}: {e}"))?;
            zeros.insert(x.as_str(), canonical(&e));
        }
        // The flattened model: each state's summands, lifted or not.
        let mut want: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        let mut lifted: BTreeMap<&str, bool> = BTreeMap::new();
        let mut output_idx: BTreeMap<&str, Option<Vec<String>>> = BTreeMap::new();
        for (i, eq) in flat.equations.iter().enumerate() {
            let Some(x) = differentiated(&eq.lhs).filter(|x| info.is_state(x)) else {
                continue;
            };
            let l = flat.equation_lifted.get(i).copied().unwrap_or(false);
            let s = summands(&eq.rhs, &zeros[x], l).ok_or_else(|| {
                format!("the flattened model's lifted equation for {x} has no faq right-hand side")
            })?;
            if want.insert(x, s).is_some() {
                return Err(format!("the flattened model has two equations for {x}"));
            }
            lifted.insert(x, l);
            output_idx.insert(x, if l { faq_output_idx(&eq.rhs) } else { None });
        }
        // D144, D163: a non-lifted state's summands are its terms (§5.1.1): the
        // model's own right-hand side, expanded through inline components and
        // with whole-array terms written cell by cell.
        {
            let ts = crate::terms::terms(info).map_err(|e| format!("the terms: {e}"))?;
            for (x, l) in lifted.iter() {
                // Without inline, a state with the zero right-hand side keeps
                // its empty summands.
                if !*l && (!info.inline.is_empty() || !want[x].is_empty()) {
                    want.insert(
                        x,
                        ts.iter()
                            .filter(|t| t.variable == *x)
                            .map(|t| canonical(&t.expr))
                            .collect(),
                    );
                }
            }
        }
        // §6.1.2: a solved unknown has the zero right-hand side in every
        // right-hand-side document (D121).
        for z in &info.solved {
            want.insert(z.as_str(), vec![]);
            lifted.insert(z.as_str(), false);
            output_idx.insert(z.as_str(), None);
        }
        let observeds = observed_forms(flat, &obs);
        let ics = ic_forms(flat);
        let declared_params: BTreeSet<&str> = flat
            .parameters
            .keys()
            .map(String::as_str)
            .filter(|p| !info.data_fed.contains_key(*p) || info.used.contains(*p))
            .collect();
        let states: BTreeSet<&str> = info.states.iter().map(String::as_str).collect();
        let got = states.iter().map(|x| (*x, Vec::new())).collect();
        Ok(Self {
            info,
            obs,
            zeros,
            want,
            lifted,
            output_idx,
            observeds,
            ics,
            declared_params,
            states,
            got,
        })
    }

    pub(crate) fn add(
        &mut self,
        o: &str,
        d: &FlattenedSystem,
        held: &BTreeMap<String, Vec<String>>,
    ) -> Result<(), String> {
        let Self {
            info,
            obs,
            zeros,
            lifted,
            output_idx,
            observeds,
            ics,
            declared_params,
            states,
            got,
            ..
        } = self;
        let flat = &info.flat;
        let mut seen = BTreeSet::new();
        // §5.4.1 (D165): the operator's held observeds, each a state with
        // the zero right-hand side in place of its definition.
        let held_o: BTreeSet<&str> = held
            .get(o)
            .into_iter()
            .flatten()
            .map(String::as_str)
            .collect();
        for eq in &d.equations {
            if let Some(x) = differentiated(&eq.lhs).filter(|x| held_o.contains(x)) {
                let zero: Expr = serde_json::from_value(crate::algebraic::frozen_zero(info, x))
                    .map_err(|e| format!("the zero right-hand side of {x}: {e}"))?;
                if canonical(&eq.rhs) != canonical(&zero) || !seen.insert(x) {
                    return Err(format!(
                        "operator {o}'s right-hand-side document gives its held observed {x} an equation other than the one zero right-hand side"
                    ));
                }
                continue;
            }
            if let Some(x) = differentiated(&eq.lhs) {
                let Some(&l) = lifted.get(x) else {
                    return Err(format!(
                        "operator {o}'s right-hand-side document has an equation for {x}, which is not a state of the model"
                    ));
                };
                if !seen.insert(x) {
                    return Err(format!(
                        "operator {o}'s right-hand-side document has two equations for {x}"
                    ));
                }
                let s = summands(&eq.rhs, &zeros[x], l).ok_or_else(|| {
                    format!("operator {o}'s right-hand-side document writes the lifted state {x} without the lift's faq")
                })?;
                if l && !s.is_empty() && faq_output_idx(&eq.rhs) != output_idx[x] {
                    return Err(format!(
                        "operator {o}'s right-hand-side document writes {x} over the indices {:?}, the model over {:?}",
                        faq_output_idx(&eq.rhs),
                        output_idx[x]
                    ));
                }
                got.get_mut(x).expect("every state").extend(s);
                continue;
            }
            if !defined_observed(&eq.lhs).is_some_and(|y| obs.contains(y)) {
                return Err(format!(
                    "operator {o}'s right-hand-side document has an equation that defines neither a state nor an observed: {}",
                    canonical(&eq.lhs)
                ));
            }
        }
        if let Some(x) = states.iter().find(|x| !seen.contains(*x)) {
            return Err(format!(
                "operator {o}'s right-hand-side document has no equation for the state {x}"
            ));
        }
        // Observeds: the definitions the model gives them, and one for every
        // observed the document declares (§6.1.1 declares the observeds it
        // keeps as unknowns).
        let defined = observed_forms(d, obs);
        for (y, defs) in &defined {
            if observeds.get(y) != Some(defs) {
                return Err(format!(
                    "operator {o}'s right-hand-side document defines the observed {y} otherwise than the model"
                ));
            }
        }
        if let Some(y) = d
            .state_variables
            .keys()
            .chain(d.observed_variables.keys())
            .find(|n| {
                obs.contains(n.as_str())
                    && !defined.contains_key(n.as_str())
                    && !held_o.contains(n.as_str())
            })
        {
            return Err(format!(
                "operator {o}'s right-hand-side document declares the observed {y} without defining it"
            ));
        }
        // Declarations: every state and parameter, with the model's shape
        // and default.
        let dstates: BTreeSet<&str> = d
            .state_variables
            .keys()
            .map(String::as_str)
            .filter(|n| !obs.contains(n))
            .collect();
        if dstates != *states {
            return Err(format!(
                "operator {o}'s right-hand-side document declares the states {dstates:?}, the model has {states:?}"
            ));
        }
        let dparams: BTreeSet<&str> = d.parameters.keys().map(String::as_str).collect();
        if dparams != *declared_params {
            return Err(format!(
                "operator {o}'s right-hand-side document declares the parameters {dparams:?}, not the model's {declared_params:?}"
            ));
        }
        for (dict, mdict) in [
            (&d.state_variables, &flat.state_variables),
            (&d.parameters, &flat.parameters),
        ] {
            for (n, v) in dict {
                if obs.contains(n.as_str()) {
                    continue;
                }
                let w = &mdict[n];
                if shape_form(v) != shape_form(w) {
                    return Err(format!(
                        "operator {o}'s right-hand-side document declares {n} with the shape {:?}, the model with {:?}",
                        shape_form(v),
                        shape_form(w)
                    ));
                }
                if default_form(v) != default_form(w) {
                    return Err(format!(
                        "operator {o}'s right-hand-side document declares {n} with a default other than the model's"
                    ));
                }
            }
        }
        if ic_forms(d) != *ics {
            return Err(format!(
                "operator {o}'s right-hand-side document's ic equations are not the model's"
            ));
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<usize, String> {
        let Self {
            info,
            mut want,
            mut got,
            ..
        } = self;
        let mut n = 0;
        for x in &info.states {
            let mut a = want.remove(x.as_str()).expect("every state");
            let mut b = got.remove(x.as_str()).expect("every state");
            a.sort();
            b.sort();
            if a != b {
                let missing = a.iter().find(|s| !b.contains(s));
                let extra = b.iter().find(|s| !a.contains(s));
                return Err(format!(
                "the operators' right-hand sides of {x} do not sum to the model's: {}{}({} summands in the model, {} in the operators)",
                missing.map_or(String::new(), |s| format!("the model's summand {s} is in no operator's; ")),
                extra.map_or(String::new(), |s| format!("the operators' summand {s} is not the model's; ")),
                a.len(),
                b.len()
            ));
            }
            n += a.len();
        }
        Ok(n)
    }
}
