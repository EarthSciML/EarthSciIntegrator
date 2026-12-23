//! Build-time positions (spec/plan.md §6.12, D280): the places of a derived
//! document where EarthSciAST reads a value while it builds the document's
//! program, and which a pass that turns an observed into run-time data (a
//! forcing slot, §6.12; a state, §6.13) must therefore leave alone.
//!
//! - A name in a `join` clause of a `faq`: an `overlap` clause's envelope
//!   factors (EarthSciAST CONFORMANCE_SPEC §5.5.6) and an `on` clause's key
//!   columns (§5.5.8). The candidate pairs are built once, from build-time
//!   data, and a build whose factor is not build-time data is refused.
//! - A subscript of an `index` inside a `faq` with a `join`, when the build
//!   knows its value: the contraction is lowered over the list of its admitted
//!   tuples, and the positions it reads are resolved at build. A subscript
//!   that reads what the build does not know in any case (a state, `t`, a
//!   data-fed or scalar parameter) is not one, and neither is a subscript
//!   outside such a `faq`, which EarthSciAST gathers at run time.
//!
//! The other build-time data of EarthSciAST, a ragged index set's factors
//! and what a value-invention producer reads, belong to index sets the
//! planner refuses (§4 step 6).
//!
//! An operator reference is read through its definition: a position of the
//! body that names a parameter of the definition is a position of what the
//! reference binds to it. Nothing is expanded, and each definition's
//! positions are found once.

use crate::operator_refs::{for_each_read_string, is_reference};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// One position: the names it reads, and what it is.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Position {
    pub(crate) kind: Kind,
    pub(crate) names: BTreeSet<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Kind {
    /// An envelope factor of an `overlap` clause. EarthSciAST.jl has the
    /// values of a computed one only when its build-once stage fills them,
    /// which it does for what the build-once reductions of the same document
    /// read, so the definitions that read the factor stay with it.
    Envelope,
    /// A key column of an `on` clause.
    Key,
    /// A subscript under a `join`, which is build-time data only when every
    /// name it reads is.
    Gated,
    /// A subscript under no `join`: a build-time position only where an
    /// operator reference puts it under one.
    Subscript,
}

/// The positions of a document's expressions, with its operator definitions'
/// memoized by name.
pub(crate) struct Positions<'a> {
    operators: BTreeMap<&'a str, &'a Value>,
    memo: BTreeMap<String, Arc<BTreeSet<Position>>>,
}

fn strings(v: Option<&Value>) -> impl Iterator<Item = &str> {
    v.and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
}

impl<'a> Positions<'a> {
    /// The layer over the definitions `doc`'s components carry (§6.1.5).
    pub(crate) fn new(doc: &'a Value) -> Positions<'a> {
        let models = doc.get("models").and_then(Value::as_object);
        let operators = models
            .into_iter()
            .flat_map(|m| m.values())
            .filter_map(|c| c.get("operators")?.as_object())
            .flat_map(|ops| ops.iter().map(|(n, d)| (n.as_str(), d)))
            .collect();
        Positions {
            operators,
            memo: BTreeMap::new(),
        }
    }

    /// The positions of the expression `x`.
    pub(crate) fn of(&mut self, x: &Value) -> BTreeSet<Position> {
        let mut out = BTreeSet::new();
        self.walk(x, false, &mut Vec::new(), &mut out);
        out
    }

    /// The positions of definition `name`'s body that read its parameters,
    /// each with the parameters it reads.
    fn of_definition(&mut self, name: &str) -> Arc<BTreeSet<Position>> {
        if let Some(p) = self.memo.get(name) {
            return p.clone();
        }
        self.memo.insert(name.to_string(), Arc::default());
        let mut out = BTreeSet::new();
        if let Some(d) = self.operators.get(name).copied() {
            let params: BTreeSet<&str> = strings(d.get("params")).collect();
            if let Some(body) = d.get("body") {
                for mut p in self.of(body) {
                    p.names.retain(|n| params.contains(n.as_str()));
                    if !p.names.is_empty() {
                        out.insert(p);
                    }
                }
            }
        }
        let out = Arc::new(out);
        self.memo.insert(name.to_string(), out.clone());
        out
    }

    /// The names `x` reads, without the index names `bound` around it.
    fn reads(x: &Value, bound: &[String]) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for_each_read_string(x, &mut |s| {
            if !bound.iter().any(|b| b == s) {
                out.insert(s.to_string());
            }
        });
        out
    }

    /// `gated`: whether `x` is inside a `faq` with a `join`.
    fn walk(
        &mut self,
        x: &Value,
        mut gated: bool,
        bound: &mut Vec<String>,
        out: &mut BTreeSet<Position>,
    ) {
        match x {
            Value::Array(a) => a.iter().for_each(|v| self.walk(v, gated, bound, out)),
            Value::Object(m) => {
                let depth = bound.len();
                if is_reference(m) {
                    self.reference(m, gated, bound, out);
                } else if m.get("op").and_then(Value::as_str) == Some("faq") {
                    bound.extend(strings(m.get("output_idx")).map(str::to_string));
                    if let Some(r) = m.get("ranges").and_then(Value::as_object) {
                        bound.extend(r.keys().cloned());
                    }
                    // A name the node binds is its index, not a variable
                    // (CONFORMANCE_SPEC §5.5.6).
                    let own = &bound[depth..];
                    let clauses = m.get("join").and_then(Value::as_array);
                    gated |= clauses.is_some_and(|c| !c.is_empty());
                    for c in clauses.into_iter().flatten() {
                        for (k, kind) in [("on", Kind::Key), ("overlap", Kind::Envelope)] {
                            for n in c.get(k).map(|v| Self::reads(v, own)).unwrap_or_default() {
                                out.insert(Position {
                                    kind,
                                    names: [n].into(),
                                });
                            }
                        }
                    }
                } else if m.get("op").and_then(Value::as_str) == Some("index") {
                    let args = m.get("args").and_then(Value::as_array);
                    for s in args.into_iter().flatten().skip(1) {
                        out.insert(Position {
                            kind: if gated { Kind::Gated } else { Kind::Subscript },
                            names: Self::reads(s, bound),
                        });
                    }
                }
                for (k, v) in m {
                    if k != "join" {
                        self.walk(v, gated, bound, out);
                    }
                }
                bound.truncate(depth);
            }
            _ => {}
        }
    }

    /// The positions an operator reference `m` gives the names it binds.
    fn reference(
        &mut self,
        m: &Map<String, Value>,
        gated: bool,
        bound: &[String],
        out: &mut BTreeSet<Position>,
    ) {
        let Some(name) = m.get("name").and_then(Value::as_str) else {
            return;
        };
        for p in self.of_definition(name).iter() {
            let names = p
                .names
                .iter()
                .filter_map(|n| m.get("bindings")?.get(n))
                .flat_map(|b| Self::reads(b, bound))
                .collect();
            out.insert(Position {
                kind: match p.kind {
                    Kind::Subscript if gated => Kind::Gated,
                    k => k,
                },
                names,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn position(kind: Kind, names: &[&str]) -> Position {
        Position {
            kind,
            names: names.iter().map(|s| s.to_string()).collect(),
        }
    }

    /// Join names and subscripts, through two levels of references whose
    /// parameters are renamed; a name the node binds is an index.
    #[test]
    fn positions_follow_bindings() {
        let doc = json!({"models": {"M": {"operators": {
            "gate": {"params": ["f", "a", "b", "at"], "body": {
                "op": "faq", "args": ["f"], "output_idx": ["j"],
                "ranges": {"i": {"from": "s"}, "j": {"from": "d"}},
                "join": [{"on": [["a", "j"]]}, {"overlap": {"src_env": ["b"], "tgt_env": ["b"]}}],
                "expr": {"op": "index", "args": ["f", {"op": "index", "args": ["at", "i"]}]}}},
            "outer": {"params": ["g", "p", "q"], "body": {
                "op": "apply_operator", "args": [], "name": "gate",
                "bindings": {"f": "g", "a": "p", "b": "q", "at": "p"}}}
        }}}});
        let mut p = Positions::new(&doc);
        let found = p.of(&json!({"op": "apply_operator", "args": [], "name": "outer",
            "bindings": {"g": "M.g", "p": "M.p", "q": "M.q"}}));
        let want = [
            position(Kind::Key, &["M.p"]),
            position(Kind::Envelope, &["M.q"]),
            position(Kind::Gated, &["M.p"]),
        ];
        assert_eq!(found, want.into());
        // The value read is at no position.
        assert!(!found.iter().any(|x| x.names.contains("M.g")));
    }

    /// A subscript in a definition's body is under the `join` around the
    /// reference, and under none where there is none.
    #[test]
    fn a_reference_is_under_the_join_around_it() {
        let doc = json!({"models": {"M": {"operators": {
            "read": {"params": ["f", "at", "i"], "body":
                {"op": "index", "args": ["f", {"op": "index", "args": ["at", "i"]}]}}}
        }}});
        let mut p = Positions::new(&doc);
        let call = json!({"op": "apply_operator", "args": [], "name": "read",
            "bindings": {"f": "M.f", "at": "M.at", "i": "i"}});
        let mut of = |join: Value| {
            let x = json!({"op": "faq", "args": [], "output_idx": ["j"], "join": join,
                "ranges": {"i": {"from": "s"}, "j": {"from": "d"}}, "expr": call});
            let mut found = p.of(&x);
            found.retain(|q| !q.names.is_empty());
            found
        };
        assert_eq!(of(json!([])), [position(Kind::Subscript, &["M.at"])].into());
        assert_eq!(
            of(json!([{"on": [["i", "j"]]}])),
            [position(Kind::Gated, &["M.at"])].into()
        );
    }
}
