//! Pass 1, terms (spec/plan.md §5.1.1–§5.1.2, D64, D65).

use crate::error::{codes, refuse, Result};
use crate::model::{differentiated, node, ModelInfo};
use earthsci_ast::{Expr, ExpressionNode, TermOrigin};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// One additive summand of one contribution of a state equation.
#[derive(Debug, Clone)]
pub struct Term {
    /// The dependent variable's flattened name.
    pub variable: String,
    /// The equation's position in the flattened model.
    pub equation: usize,
    /// The contribution's position in the equation's `equation_contributions`.
    pub contribution: usize,
    /// The summand's position in the contribution's decomposition.
    pub summand: usize,
    /// The summand; for a lifted equation, the per-cell body.
    pub expr: Expr,
    /// Whether the equation is a pointwise lift (`equation_lifted`).
    pub lifted: bool,
    /// The contribution's origins.
    pub origins: Vec<TermOrigin>,
    /// The provenance label (§5.1.1).
    pub provenance: String,
    /// The owner (§5.1.2), `None` when the term has none.
    pub owner: Option<String>,
    /// The states, parameters and observeds the summand references.
    pub names: BTreeSet<String>,
}

/// EarthSciASTSplitter's `additive_terms` as spec/plan.md §5.1.1 states it:
/// n-ary `+` concatenates its arguments' decompositions, binary `-` gives
/// the left operand's summands then each of the right operand's negated,
/// unary `-` negates each summand of its operand, anything else is one
/// summand.
pub fn additive_terms(e: &Expr) -> Vec<Expr> {
    let mut out = Vec::new();
    push_terms(e, &mut out);
    out
}

fn negate(t: Expr) -> Expr {
    Expr::operator(ExpressionNode {
        op: "-".into(),
        args: vec![t],
        ..Default::default()
    })
}

fn push_terms(e: &Expr, out: &mut Vec<Expr>) {
    if let Some(n) = node(e) {
        match (n.op.as_str(), n.args.len()) {
            ("+", _) => {
                for a in &n.args {
                    push_terms(a, out);
                }
                return;
            }
            ("-", 2) => {
                push_terms(&n.args[0], out);
                out.extend(additive_terms(&n.args[1]).into_iter().map(negate));
                return;
            }
            ("-", 1) => {
                out.extend(additive_terms(&n.args[0]).into_iter().map(negate));
                return;
            }
            _ => {}
        }
    }
    out.push(e.clone());
}

/// A numeric literal equal to zero.
pub fn is_literal_zero(e: &Expr) -> bool {
    match e {
        Expr::Integer(0) => true,
        Expr::Number(x) => *x == 0.0,
        _ => false,
    }
}

/// The provenance label of a contribution's origins (§5.1.1).
pub fn provenance(origins: &[TermOrigin]) -> String {
    origins
        .iter()
        .map(|o| match o {
            TermOrigin::Component { component } => component.clone(),
            TermOrigin::Coupling { coupling } => format!("coupling:{coupling}"),
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// A name's component: the name without its last dot-separated segment.
pub fn component_of(name: &str) -> &str {
    name.rsplit_once('.').map(|(c, _)| c).unwrap_or("")
}

/// The owner of a term (§5.1.2, D65), without D144.
#[cfg(test)]
fn owner(variable: &str, origins: &[TermOrigin], names: &BTreeSet<String>) -> Option<String> {
    owner_excluding(variable, origins, names, &[], false)
}

/// Whether some component of `inline` covers `component` (§5.1.2).
fn covered(inline: &[String], component: &str) -> bool {
    inline
        .iter()
        .any(|c| component == c || component.starts_with(&format!("{c}.")))
}

/// §5.1.2 with D144: a term that came from an expansion (`expanded`) skips
/// rule 1, and rule 2 leaves out the components `inline` covers as well as
/// the dependent variable's own.
fn owner_excluding(
    variable: &str,
    origins: &[TermOrigin],
    names: &BTreeSet<String>,
    inline: &[String],
    expanded: bool,
) -> Option<String> {
    if let (false, [TermOrigin::Component { component }]) = (expanded, origins) {
        return Some(component.clone());
    }
    let own = component_of(variable);
    let others = read_components(variable, names, inline);
    match others.len() {
        0 => Some(own.to_string()),
        1 => others.into_iter().next().map(str::to_string),
        _ => None,
    }
}

/// §5.1.2 rule 2's set R: the components owning the names a term references,
/// other than its dependent variable's own and those `inline` covers. A
/// term with no owner is selected by a `components` selector that covers
/// every one of them (§5.1.3, D162).
pub(crate) fn read_components<'n>(
    variable: &str,
    names: &'n BTreeSet<String>,
    inline: &[String],
) -> BTreeSet<&'n str> {
    let own = component_of(variable);
    names
        .iter()
        .map(|n| component_of(n))
        .filter(|c| *c != own && !covered(inline, c))
        .collect()
}

/// D144's expansion of the summands of one contribution through the
/// observeds of the `inline` components (spec/plan.md §5.1.1).
struct Inliner<'a> {
    info: &'a ModelInfo,
    inline: &'a [String],
    /// Each inline observed's number of expanded summands.
    counts: BTreeMap<String, usize>,
    /// Whether the expansion of the current contribution replaced an
    /// inline observed by its definition.
    expanded: bool,
}

/// An inline observed read where the term is not linear in it.
struct NotLinear(String);

impl<'a> Inliner<'a> {
    fn is_inline_observed(&self, name: &str) -> bool {
        self.info.observed_defs.contains_key(name) && covered(self.inline, component_of(name))
    }

    /// The number of summands the inline observed `o` expands to.
    fn count(&mut self, o: &str) -> std::result::Result<usize, NotLinear> {
        if let Some(&n) = self.counts.get(o) {
            return Ok(n);
        }
        // A cycle among observeds is not a valid model; guard anyway.
        self.counts.insert(o.to_string(), 1);
        let def = self.info.observed_defs[o].clone();
        let was = self.expanded;
        let n = self.expand(&def)?.len();
        self.expanded = was;
        self.counts.insert(o.to_string(), n);
        Ok(n)
    }

    /// The names a term counts for §5.1.2 rule 2 (D144): an inline
    /// observed it keeps as a reference (one that does not expand) counts
    /// as the names its definition reads, transitively, so the term is
    /// owned by the process the observed reads.
    fn owner_names(&self, names: &BTreeSet<String>) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut stack: Vec<String> = names.iter().cloned().collect();
        while let Some(n) = stack.pop() {
            if !seen.insert(n.clone()) {
                continue;
            }
            if self.is_inline_observed(&n) {
                stack.extend(self.info.names_in(&self.info.observed_defs[n.as_str()]));
            } else {
                out.insert(n);
            }
        }
        out
    }

    /// The first, in code-point order, of the inline observeds `e` reads
    /// anywhere that expand to two or more summands.
    fn carries(&mut self, e: &Expr) -> std::result::Result<Option<String>, NotLinear> {
        let names: BTreeSet<String> = earthsci_ast::free_variables(e).into_iter().collect();
        for n in names {
            if self.is_inline_observed(&n) && self.count(&n)? >= 2 {
                return Ok(Some(n));
            }
        }
        Ok(None)
    }

    /// The expanded summands of `e`: §5.1.1's decomposition, each summand
    /// expanded in turn.
    fn expand(&mut self, e: &Expr) -> std::result::Result<Vec<Expr>, NotLinear> {
        let mut out = Vec::new();
        for s in additive_terms(e) {
            out.extend(self.expand_summand(&s)?);
        }
        Ok(out)
    }

    fn expand_summand(&mut self, s: &Expr) -> std::result::Result<Vec<Expr>, NotLinear> {
        if let Expr::Variable(name) = s {
            if self.is_inline_observed(name) {
                self.expanded = true;
                let def = self.info.observed_defs[name.as_str()].clone();
                return self.expand(&def);
            }
            return Ok(vec![s.clone()]);
        }
        let Some(n) = node(s) else {
            return Ok(vec![s.clone()]);
        };
        match (n.op.as_str(), n.args.len()) {
            ("-", 1) => Ok(self.expand(&n.args[0])?.into_iter().map(negate).collect()),
            ("*", _) => {
                let mut carrying = Vec::new();
                for (k, a) in n.args.iter().enumerate() {
                    if let Some(o) = self.carries(a)? {
                        carrying.push((k, o));
                    }
                }
                match carrying.as_slice() {
                    [] => Ok(vec![s.clone()]),
                    [(k, _)] => {
                        let k = *k;
                        Ok(self
                            .expand(&n.args[k])?
                            .into_iter()
                            .map(|t| {
                                let mut m = n.clone();
                                m.args[k] = t;
                                Expr::operator(m)
                            })
                            .collect())
                    }
                    [_, (_, o), ..] => Err(NotLinear(o.clone())),
                }
            }
            ("/", 2) => {
                if let Some(o) = self.carries(&n.args[1])? {
                    return Err(NotLinear(o));
                }
                if self.carries(&n.args[0])?.is_none() {
                    return Ok(vec![s.clone()]);
                }
                Ok(self
                    .expand(&n.args[0])?
                    .into_iter()
                    .map(|t| {
                        let mut m = n.clone();
                        m.args[0] = t;
                        Expr::operator(m)
                    })
                    .collect())
            }
            // An operator reference is one summand, never entered (§5.1.1).
            ("apply_operator", _) => Ok(vec![s.clone()]),
            _ => match self.carries(s)? {
                Some(o) => Err(NotLinear(o)),
                None => Ok(vec![s.clone()]),
            },
        }
    }
}

/// A name's declared shape (index-set names), or for an observed declared
/// without one its inferred index sets ([`ModelInfo::undeclared_axes`]);
/// empty for a scalar.
fn name_shape(info: &ModelInfo, x: &str) -> Vec<String> {
    info.shapes
        .get(x)
        .cloned()
        .or_else(|| info.flat.parameters.get(x).and_then(|v| v.shape.clone()))
        .or_else(|| {
            info.flat
                .observed_variables
                .get(x)
                .and_then(|v| v.shape.clone())
        })
        .or_else(|| info.undeclared_axes.get(x).cloned())
        .unwrap_or_default()
}

/// D144: an expanded term of an array state written cell by cell (as
/// §6.4 writes a residual): `faq` over the state's index sets, output
/// indices `_r1`, `_r2`, …, of the term with every array name of the
/// state's shape read at the cell. Only a term built of names, numbers and
/// elementwise operations is rewritten; a bare name, or a term with any
/// other array, any index name `_r…`, or a structural node (`faq`, `index`,
/// `makearray`, `apply_operator`, …), is kept as it stands.
fn cell_form(info: &ModelInfo, shape: &[String], e: &Expr) -> Expr {
    if matches!(e, Expr::Variable(_)) {
        return e.clone();
    }
    let names: Vec<String> = (1..=shape.len()).map(|k| format!("_r{k}")).collect();
    let v = serde_json::to_value(e).unwrap_or(Value::Null);
    let Some(body) = at_cell(info, shape, &names, &v) else {
        return e.clone();
    };
    let ranges: Map<String, Value> = names
        .iter()
        .zip(shape)
        .map(|(n, s)| (n.clone(), json!({ "from": s })))
        .collect();
    let faq = json!({"op": "faq", "args": [], "output_idx": names, "ranges": ranges, "expr": body});
    serde_json::from_value(faq).unwrap_or_else(|_| e.clone())
}

/// The elementwise ops `cell_form` reads through.
const ELEMENTWISE: &[&str] = &[
    "+", "-", "*", "/", "^", "pow", "exp", "log", "log10", "sqrt", "abs", "sin", "cos", "tan",
    "tanh", "min", "max", "sign",
];

/// How many name occurrences in `e` have the declared shape `shape`.
fn array_reads(info: &ModelInfo, shape: &[String], e: &Expr) -> usize {
    fn walk(info: &ModelInfo, shape: &[String], v: &Value) -> usize {
        match v {
            Value::String(n) => usize::from(name_shape(info, n) == shape),
            Value::Object(m) => m
                .get("args")
                .and_then(Value::as_array)
                .map_or(0, |a| a.iter().map(|x| walk(info, shape, x)).sum()),
            _ => 0,
        }
    }
    walk(info, shape, &serde_json::to_value(e).unwrap_or(Value::Null))
}

fn at_cell(info: &ModelInfo, shape: &[String], names: &[String], v: &Value) -> Option<Value> {
    match v {
        Value::Number(_) => Some(v.clone()),
        Value::String(n) => {
            if names.contains(n) {
                return None;
            }
            let sh = name_shape(info, n);
            if sh.is_empty() {
                Some(v.clone())
            } else if sh == shape {
                let mut args = vec![json!(n)];
                args.extend(names.iter().map(|x| json!(x)));
                Some(json!({"op": "index", "args": args}))
            } else {
                None
            }
        }
        Value::Object(m) => {
            let op = m.get("op")?.as_str()?;
            // A scalar read of another array at literal subscripts stays as it stands.
            if op == "index" && m.keys().all(|k| k == "op" || k == "args") {
                let a = m.get("args")?.as_array()?;
                let n = a.first()?.as_str()?;
                if !names.iter().any(|x| x == n)
                    && a.len() == 1 + name_shape(info, n).len()
                    && a[1..].iter().all(|x| x.as_i64().is_some())
                {
                    return Some(v.clone());
                }
                return None;
            }
            if !ELEMENTWISE.contains(&op) || m.keys().any(|k| k != "op" && k != "args") {
                return None;
            }
            let args = m
                .get("args")?
                .as_array()?
                .iter()
                .map(|a| at_cell(info, shape, names, a))
                .collect::<Option<Vec<_>>>()?;
            Some(json!({"op": op, "args": args}))
        }
        _ => None,
    }
}

/// The terms of the flattened model, in flattened-equation order, then
/// contribution order, then summand order (§5.1.1, §2.1). An empty
/// `origins` list is `term_origin_unknown`.
pub fn terms(info: &ModelInfo) -> Result<Vec<Term>> {
    let flat = &info.flat;
    let mut out = Vec::new();
    // D144: each inline entry must name a component of the flattened model.
    for (i, c) in info.inline.iter().enumerate() {
        let prefix = format!("{c}.");
        let known = info.states.iter().any(|n| n.starts_with(&prefix))
            || info.observed_defs.keys().any(|n| n.starts_with(&prefix))
            || info.flat.parameters.keys().any(|n| n.starts_with(&prefix));
        if !known {
            return Err(refuse(
                codes::INLINE_COMPONENT_UNRESOLVED,
                format!("/inline/{i}"),
                format!("{c} is no component of the flattened model"),
            ));
        }
    }
    let mut inliner = Inliner {
        info,
        inline: &info.inline,
        counts: BTreeMap::new(),
        expanded: false,
    };
    for (i, eq) in flat.equations.iter().enumerate() {
        let Some(variable) = differentiated(&eq.lhs) else {
            continue;
        };
        if !info.is_state(variable) {
            continue;
        }
        let lifted = flat.equation_lifted.get(i).copied().unwrap_or(false);
        // An equation without a contribution list (a hand-assembled system)
        // is one contribution with no origins.
        let fallback;
        let contributions = match flat.equation_contributions.get(i) {
            Some(c) if !c.is_empty() => c.as_slice(),
            _ => {
                let body = if lifted {
                    node(&eq.rhs)
                        .and_then(|n| n.expr.as_deref())
                        .unwrap_or(&eq.rhs)
                } else {
                    &eq.rhs
                };
                fallback = [earthsci_ast::Contribution {
                    expr: body.clone(),
                    origins: vec![],
                }];
                &fallback
            }
        };
        for (c, contribution) in contributions.iter().enumerate() {
            if contribution.origins.is_empty() {
                return Err(refuse(
                    codes::TERM_ORIGIN_UNKNOWN,
                    "/model",
                    format!("contribution {c} of the equation for {variable} has no origins"),
                ));
            }
            let label = provenance(&contribution.origins);
            inliner.expanded = false;
            let expanded = if info.inline.is_empty() {
                additive_terms(&contribution.expr)
            } else {
                inliner.expand(&contribution.expr).map_err(|NotLinear(o)| {
                    refuse(
                        codes::INLINE_NOT_LINEAR,
                        "/inline",
                        format!(
                            "contribution {c} of the equation for {variable} reads the inline observed {o}, which expands to two or more summands, where it is not linear in it"
                        ),
                    )
                })?
            };
            // A contribution whose summands the expansion changed: its terms
            // skip §5.1.2 rule 1 (D144).
            let changed = inliner.expanded;
            let shape = if !lifted {
                name_shape(info, variable)
            } else {
                Vec::new()
            };
            let summands = expanded
                .into_iter()
                .filter(|s| !is_literal_zero(s))
                .map(|s| {
                    if shape.is_empty() || !(changed || array_reads(info, &shape, &s) >= 2) {
                        s
                    } else {
                        cell_form(info, &shape, &s)
                    }
                });
            for (s, expr) in summands.enumerate() {
                let names = info.names_in(&expr);
                let owner_names = if info.inline.is_empty() {
                    names.clone()
                } else {
                    inliner.owner_names(&names)
                };
                out.push(Term {
                    variable: variable.to_string(),
                    equation: i,
                    contribution: c,
                    summand: s,
                    owner: owner_excluding(
                        variable,
                        &contribution.origins,
                        &owner_names,
                        &info.inline,
                        changed,
                    ),
                    expr,
                    lifted,
                    origins: contribution.origins.clone(),
                    provenance: label.clone(),
                    names,
                });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(s: &str) -> Expr {
        serde_json::from_str(s).unwrap()
    }

    fn js(v: &[Expr]) -> String {
        serde_json::to_string(v).unwrap()
    }

    #[test]
    fn decomposition() {
        // n-ary +, nested.
        let t = additive_terms(&e(
            r#"{"op":"+","args":["a",{"op":"+","args":["b","c"]},"d"]}"#,
        ));
        assert_eq!(js(&t), r#"["a","b","c","d"]"#);
        // Binary -: the right operand's summands negated one by one.
        let t = additive_terms(&e(
            r#"{"op":"-","args":[{"op":"-","args":["a","b"]},{"op":"+","args":["c","d"]}]}"#,
        ));
        assert_eq!(
            js(&t),
            r#"["a",{"op":"-","args":["b"]},{"op":"-","args":["c"]},{"op":"-","args":["d"]}]"#
        );
        // Unary -.
        let t = additive_terms(&e(r#"{"op":"-","args":[{"op":"+","args":["a","b"]}]}"#));
        assert_eq!(
            js(&t),
            r#"[{"op":"-","args":["a"]},{"op":"-","args":["b"]}]"#
        );
        // Double negation is not simplified.
        let t = additive_terms(&e(r#"{"op":"-","args":["a",{"op":"-","args":["b"]}]}"#));
        assert_eq!(
            js(&t),
            r#"["a",{"op":"-","args":[{"op":"-","args":["b"]}]}]"#
        );
        // Anything else is one summand.
        let t = additive_terms(&e(r#"{"op":"*","args":[{"op":"+","args":["a","b"]},"c"]}"#));
        assert_eq!(t.len(), 1);
        assert!(is_literal_zero(&e("0")));
        assert!(is_literal_zero(&e("0.0")));
        assert!(!is_literal_zero(&e("1")));
        // In `a - 0` the second summand is `-(0)`, an operation, and is kept
        // (spec/plan.md §5.1.1).
        let t = additive_terms(&e(r#"{"op":"-","args":["a",0]}"#));
        assert_eq!(js(&t), r#"["a",{"op":"-","args":[0]}]"#);
        assert!(t.iter().all(|s| !is_literal_zero(s)));
    }

    #[test]
    fn owners() {
        let comp = |c: &str| TermOrigin::Component {
            component: c.into(),
        };
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<BTreeSet<_>>();
        // Rule 1.
        assert_eq!(
            owner("Chem.O3", &[comp("Chem")], &names(&["Met.h"])),
            Some("Chem".into())
        );
        let cpl = [TermOrigin::Coupling { coupling: 0 }];
        // Rule 2: no other component, one, two.
        assert_eq!(
            owner("Chem.O3", &cpl, &names(&["Chem.O3"])),
            Some("Chem".into())
        );
        assert_eq!(
            owner("Chem.NO", &cpl, &names(&["Chem.NO", "Dep.kNO"])),
            Some("Dep".into())
        );
        assert_eq!(
            owner("Chem.O3", &cpl, &names(&["Chem.O3", "Dep.vd", "Met.h"])),
            None
        );
        // A collapsed contribution goes by rule 2 too.
        assert_eq!(
            owner(
                "A.B.x",
                &[comp("A.B"), TermOrigin::Coupling { coupling: 4 }],
                &names(&["A.B.x", "A.B.C.y"])
            ),
            Some("A.B.C".into())
        );
        assert_eq!(
            provenance(&[comp("SuperFast"), TermOrigin::Coupling { coupling: 4 }]),
            "SuperFast+coupling:4"
        );
    }
}
