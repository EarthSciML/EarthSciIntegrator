//! The box of a forcing product's output (spec/plan.md §6.6, D283): the
//! part of a data-fed parameter's buffer an operator can write its
//! cotangent in, so a forcing product is written, and a runtime adds it,
//! over that box rather than over the whole data grid.
//!
//! The Julia planner's `planner/forcing_box.jl` is the same procedure; both
//! write the same documents and `boxes` entries byte for byte.

use crate::error::{PlanError, Result};
use serde_json::{json, Map, Value};

/// Along one dimension: the 1-based interval an expression can write, as
/// §6.6 defines its support.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Span {
    Empty,
    Iv(i64, i64),
    Full,
}

impl Span {
    fn hull(self, o: Span) -> Span {
        match (self, o) {
            (Span::Empty, x) | (x, Span::Empty) => x,
            (Span::Full, _) | (_, Span::Full) => Span::Full,
            (Span::Iv(a, b), Span::Iv(c, d)) => Span::Iv(a.min(c), b.max(d)),
        }
    }
}

/// A support along each dimension: its span and whether its writes can be
/// moved along it.
type Support = Vec<(Span, bool)>;

fn int(v: &Value) -> Option<i64> {
    v.as_i64()
}

fn is_zero(v: &Value) -> bool {
    v.as_f64() == Some(0.0)
}

fn op(v: &Value) -> Option<&str> {
    v.get("op").and_then(Value::as_str)
}

fn args(v: &Value) -> &[Value] {
    v.get("args")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn full(n: usize, movable: bool) -> Support {
    vec![(Span::Full, movable); n]
}

fn hull(a: Support, b: Support) -> Support {
    a.into_iter()
        .zip(b)
        .map(|((s, m), (t, k))| (s.hull(t), m && k))
        .collect()
}

/// A `faq`'s integer `ranges` pair of `s`.
fn range_of(faq: &Value, s: &str) -> Option<(i64, i64)> {
    let r = faq.get("ranges")?.get(s)?.as_array()?;
    match r.as_slice() {
        [a, b] => Some((int(a)?, int(b)?)),
        _ => None,
    }
}

fn output_idx(faq: &Value) -> &[Value] {
    faq.get("output_idx")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// Whether `e` reads `s` only in ways a shift can rewrite: never as an
/// `apply_operator` binding's value, never bound again by a nested `faq`.
fn shiftable_in(e: &Value, s: &str) -> bool {
    match e {
        Value::Object(o) => {
            if op(e) == Some("faq")
                && (o.get("ranges").and_then(|r| r.get(s)).is_some()
                    || output_idx(e).iter().any(|x| x.as_str() == Some(s)))
            {
                return false;
            }
            if let Some(Value::Object(b)) = o.get("bindings") {
                if b.values().any(|x| x.as_str() == Some(s)) {
                    return false;
                }
            }
            o.values().all(|x| shiftable_in(x, s))
        }
        Value::Array(a) => a.iter().all(|x| shiftable_in(x, s)),
        _ => true,
    }
}

/// Whether the `faq`'s output symbol `s` can be moved (§6.6).
fn movable_symbol(faq: &Value, s: &str) -> bool {
    output_idx(faq)
        .iter()
        .filter(|x| x.as_str() == Some(s))
        .count()
        == 1
        && faq.get("expr").is_none_or(|e| shiftable_in(e, s))
        && faq.get("filter").is_none_or(|e| shiftable_in(e, s))
}

/// The interval of the integer expression `e` over the `faq`'s ranges of
/// symbols that are not output indices, by interval arithmetic.
fn interval(faq: &Value, e: &Value) -> Option<(i64, i64)> {
    match e {
        Value::Number(_) => int(e).map(|k| (k, k)),
        Value::String(s) => {
            if output_idx(faq).iter().any(|x| x.as_str() == Some(s)) {
                return None;
            }
            range_of(faq, s)
        }
        Value::Object(_) => {
            let a = args(e);
            match (op(e)?, a.len()) {
                ("+", n) if n >= 1 => a.iter().try_fold((0i64, 0i64), |(l, h), x| {
                    let (c, d) = interval(faq, x)?;
                    Some((l.checked_add(c)?, h.checked_add(d)?))
                }),
                ("-", 1) => {
                    let (c, d) = interval(faq, &a[0])?;
                    Some((d.checked_neg()?, c.checked_neg()?))
                }
                ("-", 2) => {
                    let (a0, a1) = interval(faq, &a[0])?;
                    let (b0, b1) = interval(faq, &a[1])?;
                    Some((a0.checked_sub(b1)?, a1.checked_sub(b0)?))
                }
                ("*", n) if n >= 1 => a.iter().try_fold((1i64, 1i64), |(l, h), x| {
                    let (c, d) = interval(faq, x)?;
                    let p = [
                        l.checked_mul(c)?,
                        l.checked_mul(d)?,
                        h.checked_mul(c)?,
                        h.checked_mul(d)?,
                    ];
                    Some((*p.iter().min()?, *p.iter().max()?))
                }),
                ("min", n) if n >= 1 => a.iter().try_fold((i64::MAX, i64::MAX), |(l, h), x| {
                    let (c, d) = interval(faq, x)?;
                    Some((l.min(c), h.min(d)))
                }),
                ("max", n) if n >= 1 => a.iter().try_fold((i64::MIN, i64::MIN), |(l, h), x| {
                    let (c, d) = interval(faq, x)?;
                    Some((l.max(c), h.max(d)))
                }),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The integer `k` when `e` is `s + k`: `s`, `s + k`, `k + s` or `s - k`
/// for an integer `k`.
fn plus_constant(e: &Value, s: &str) -> Option<i64> {
    if e.as_str() == Some(s) {
        return Some(0);
    }
    let a = args(e);
    match (op(e)?, a) {
        ("+", [x, y]) if x.as_str() == Some(s) => int(y),
        ("+", [x, y]) if y.as_str() == Some(s) => int(x),
        ("-", [x, y]) if x.as_str() == Some(s) => int(y)?.checked_neg(),
        _ => None,
    }
}

/// The conjuncts of a filter, nested `and`s flattened.
fn conjuncts<'a>(e: &'a Value, out: &mut Vec<&'a Value>) {
    if op(e) == Some("and") {
        for a in args(e) {
            conjuncts(a, out);
        }
    } else {
        out.push(e);
    }
}

/// The span along an output dimension of a `faq` entry, and whether it is
/// movable.
fn faq_entry(faq: &Value, entry: &Value) -> (Span, bool) {
    if let Some(k) = int(entry) {
        return (Span::Iv(k, k), true);
    }
    let Some(s) = entry.as_str() else {
        return (Span::Full, false);
    };
    let Some((mut a, mut b)) = range_of(faq, s) else {
        return (Span::Full, false);
    };
    if let Some(f) = faq.get("filter") {
        let mut cs = Vec::new();
        conjuncts(f, &mut cs);
        for c in cs {
            if op(c) != Some("==") || args(c).len() != 2 {
                continue;
            }
            let (x, y) = (&args(c)[0], &args(c)[1]);
            // `E == s + k` (either way round) bounds s by E - k; E reads no
            // output index, so it cannot read s.
            let bound = match (plus_constant(x, s), plus_constant(y, s)) {
                (None, Some(k)) => interval(faq, x).map(|i| (i, k)),
                (Some(k), None) => interval(faq, y).map(|i| (i, k)),
                _ => None,
            };
            if let Some(((l, h), k)) = bound {
                if let (Some(l), Some(h)) = (l.checked_sub(k), h.checked_sub(k)) {
                    a = a.max(l);
                    b = b.min(h);
                }
            }
        }
    }
    if a > b {
        // An empty intersection: the conservative full extent (§6.6).
        return (Span::Full, false);
    }
    (Span::Iv(a, b), movable_symbol(faq, s))
}

fn faq_support(faq: &Value, n: usize) -> Support {
    let idx = output_idx(faq);
    if idx.len() != n {
        return full(n, false);
    }
    idx.iter().map(|x| faq_entry(faq, x)).collect()
}

/// The support of `e` along the `n` dimensions of the output (§6.6).
fn support(e: &Value, n: usize) -> Support {
    if e.is_number() {
        return if is_zero(e) {
            vec![(Span::Empty, true); n]
        } else {
            full(n, true)
        };
    }
    match op(e) {
        Some("+") => args(e).iter().fold(vec![(Span::Empty, true); n], |acc, a| {
            hull(acc, support(a, n))
        }),
        Some("makearray") => {
            let regions = e.get("regions").and_then(Value::as_array);
            let values = e.get("values").and_then(Value::as_array);
            let (Some(regions), Some(values)) = (regions, values) else {
                return full(n, false);
            };
            if regions.len() != values.len() {
                return full(n, false);
            }
            let mut acc = vec![(Span::Empty, true); n];
            for (r, v) in regions.iter().zip(values) {
                let r = r.as_array().map(Vec::as_slice).unwrap_or(&[]);
                if r.len() != n {
                    return full(n, false);
                }
                let mut ivs = Vec::with_capacity(n);
                for p in r {
                    match p.as_array().map(Vec::as_slice) {
                        Some([a, b]) => match (int(a), int(b)) {
                            (Some(a), Some(b)) => ivs.push((a, b)),
                            _ => return full(n, false),
                        },
                        _ => return full(n, false),
                    }
                }
                if v.is_number() && is_zero(v) {
                    continue;
                }
                let moves: Vec<bool> = if v.is_number() {
                    vec![true; n]
                } else if op(v) == Some("faq") && output_idx(v).len() == n {
                    output_idx(v)
                        .iter()
                        .map(|x| {
                            int(x).is_some()
                                || x.as_str().is_some_and(|s| {
                                    range_of(v, s).is_some() && movable_symbol(v, s)
                                })
                        })
                        .collect()
                } else {
                    vec![false; n]
                };
                let here = ivs
                    .into_iter()
                    .zip(moves)
                    .map(|((a, b), m)| (Span::Iv(a, b), m))
                    .collect();
                acc = hull(acc, here);
            }
            acc
        }
        Some("faq") => faq_support(e, n),
        _ => full(n, false),
    }
}

/// `s + c`, written as §6.6 writes a shifted reading.
fn shifted(s: &str, c: i64) -> Value {
    match c.cmp(&0) {
        std::cmp::Ordering::Equal => Value::from(s),
        std::cmp::Ordering::Greater => json!({"op": "+", "args": [s, c]}),
        std::cmp::Ordering::Less => json!({"op": "-", "args": [s, -c]}),
    }
}

/// Each reading of `s` in `e` becomes `s + o`, folded (§6.6).
fn substitute(e: &Value, s: &str, o: i64) -> Value {
    match e {
        Value::String(x) if x == s => shifted(s, o),
        Value::Object(m) => {
            if let (Some(p @ ("+" | "-")), [a, b]) = (op(e), args(e)) {
                if a.as_str() == Some(s) {
                    if let Some(k) = int(b) {
                        return shifted(s, if p == "+" { k + o } else { o - k });
                    }
                }
                if p == "+" && b.as_str() == Some(s) {
                    if let Some(k) = int(a) {
                        return shifted(s, k + o);
                    }
                }
            }
            let mut out = Map::new();
            for (k, v) in m {
                let v = match k.as_str() {
                    "args" | "expr" | "filter" | "values" => match v {
                        Value::Array(xs) => {
                            Value::Array(xs.iter().map(|x| substitute(x, s, o)).collect())
                        }
                        _ => substitute(v, s, o),
                    },
                    _ => v.clone(),
                };
                out.insert(k.clone(), v);
            }
            Value::Object(out)
        }
        _ => e.clone(),
    }
}

/// The dimensions being boxed: per dimension, `Some((l, h))` with the box.
type Boxed = [Option<(i64, i64)>];

fn rewrite_faq(faq: &Value, b: &Boxed) -> Result<Value> {
    let mut out = faq.clone();
    let idx: Vec<Value> = output_idx(faq).to_vec();
    let mut new_idx = idx.clone();
    for (d, entry) in idx.iter().enumerate() {
        let Some((l, h)) = b[d] else { continue };
        let o = l - 1;
        if let Some(k) = int(entry) {
            new_idx[d] = Value::from(k - o);
            continue;
        }
        let s = entry
            .as_str()
            .ok_or_else(|| PlanError::Internal("forcing box: an unmovable output entry".into()))?;
        let (a, bb) = range_of(faq, s)
            .ok_or_else(|| PlanError::Internal(format!("forcing box: no range of {s}")))?;
        out["ranges"][s] = json!([a.max(l) - o, bb.min(h) - o]);
        if o != 0 {
            for key in ["expr", "filter"] {
                if let Some(v) = out.get(key) {
                    let v = substitute(v, s, o);
                    out[key] = v;
                }
            }
        }
    }
    out["output_idx"] = Value::Array(new_idx);
    Ok(out)
}

fn rewrite(e: &Value, b: &Boxed) -> Result<Value> {
    if e.is_number() {
        return Ok(e.clone());
    }
    match op(e) {
        Some("+") => {
            let mut out = e.clone();
            out["args"] = Value::Array(
                args(e)
                    .iter()
                    .map(|a| rewrite(a, b))
                    .collect::<Result<_>>()?,
            );
            Ok(out)
        }
        Some("makearray") => {
            let mut out = e.clone();
            let regions = e["regions"].as_array().cloned().unwrap_or_default();
            let values = e["values"].as_array().cloned().unwrap_or_default();
            let (mut rs, mut vs) = (Vec::new(), Vec::new());
            for (r, v) in regions.iter().zip(&values) {
                let r = r.as_array().cloned().unwrap_or_default();
                let mut nr = Vec::with_capacity(r.len());
                let mut empty = false;
                for (d, p) in r.iter().enumerate() {
                    let (a, h0) = (int(&p[0]).unwrap_or(0), int(&p[1]).unwrap_or(0));
                    match b[d] {
                        Some((l, h)) => {
                            let (x, y) = (a.max(l) - (l - 1), h0.min(h) - (l - 1));
                            empty |= x > y;
                            nr.push(json!([x, y]));
                        }
                        None => nr.push(json!([a, h0])),
                    }
                }
                if empty {
                    if v.is_number() && is_zero(v) {
                        continue;
                    }
                    return Err(PlanError::Internal(
                        "forcing box: a region that writes outside its box".into(),
                    ));
                }
                rs.push(Value::Array(nr));
                vs.push(if op(v) == Some("faq") {
                    rewrite_faq(v, b)?
                } else {
                    v.clone()
                });
            }
            out["regions"] = Value::Array(rs);
            out["values"] = Value::Array(vs);
            Ok(out)
        }
        Some("faq") => rewrite_faq(e, b),
        _ => Err(PlanError::Internal(
            "forcing box: an expression whose writes cannot be moved".into(),
        )),
    }
}

/// The model (at any depth) declaring `var`, and its equation `D(var)`.
fn find_model<'a>(models: &'a mut Map<String, Value>, var: &str) -> Option<&'a mut Value> {
    for m in models.values_mut() {
        if m.get("variables").and_then(|v| v.get(var)).is_some() {
            return Some(m);
        }
        if let Some(Value::Object(subs)) = m.get_mut("subsystems") {
            if let Some(x) = find_model(subs, var) {
                return Some(x);
            }
        }
    }
    None
}

/// Writes each forcing output of the product document `doc` over its box
/// (§6.6), `outputs` its `(parameter, output variable)` pairs, and returns
/// the entry's `boxes`.
pub fn box_outputs(doc: &mut Value, outputs: &[(String, String)]) -> Result<Value> {
    let sizes: Map<String, Value> = doc
        .get("index_sets")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let size = |s: &Value| -> Result<i64> {
        s.as_str()
            .and_then(|n| sizes.get(n))
            .and_then(|x| x.get("size"))
            .and_then(Value::as_i64)
            .ok_or_else(|| PlanError::Internal(format!("forcing box: index set {s} has no size")))
    };
    let mut boxes = Map::new();
    let mut new_sets: Vec<(String, i64)> = Vec::new();
    for (param, var) in outputs {
        let Some(Value::Object(models)) = doc.get_mut("models") else {
            return Err(PlanError::Internal(
                "forcing box: a document with no models".into(),
            ));
        };
        let model = find_model(models, var)
            .ok_or_else(|| PlanError::Internal(format!("forcing box: no declaration of {var}")))?;
        let shape: Vec<Value> = model["variables"][var]["shape"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let dims: Vec<i64> = shape.iter().map(size).collect::<Result<_>>()?;
        let n = dims.len();
        let eqs = model["equations"]
            .as_array_mut()
            .ok_or_else(|| PlanError::Internal(format!("forcing box: no equations for {var}")))?;
        let is_d = |e: &Value| {
            e["lhs"]["op"] == "D" && args(&e["lhs"]).first().and_then(Value::as_str) == Some(var)
        };
        let eq = eqs
            .iter_mut()
            .find(|e| is_d(e))
            .ok_or_else(|| PlanError::Internal(format!("forcing box: no equation D({var})")))?;
        let sup = if n == 0 {
            Vec::new()
        } else {
            support(&eq["rhs"], n)
        };
        let b: Vec<Option<(i64, i64)>> = sup
            .iter()
            .zip(&dims)
            .map(|(&(s, m), &nd)| match (s, m) {
                (_, false) | (Span::Full, _) => None,
                (Span::Empty, true) => (nd > 1).then_some((1, 1)),
                (Span::Iv(l, h), true) => {
                    let (l, h) = (l.max(1), h.min(nd));
                    (l > 1 || h < nd).then_some((l, h.max(l)))
                }
            })
            .collect();
        let offset: Vec<i64> = b.iter().map(|x| x.map_or(0, |(l, _)| l - 1)).collect();
        let bshape: Vec<i64> = b
            .iter()
            .zip(&dims)
            .map(|(x, &nd)| x.map_or(nd, |(l, h)| h - l + 1))
            .collect();
        if b.iter().any(Option::is_some) {
            let rhs = rewrite(&eq["rhs"], &b)?;
            eq["rhs"] = rhs;
            let mut new_shape = shape.clone();
            for (d, x) in b.iter().enumerate() {
                if let Some((l, h)) = x {
                    let name = format!("{var}_d{}", d + 1);
                    new_shape[d] = Value::from(name.clone());
                    new_sets.push((name, h - l + 1));
                }
            }
            model["variables"][var]["shape"] = Value::Array(new_shape);
        }
        boxes.insert(param.clone(), json!({"offset": offset, "shape": bshape}));
    }
    if !new_sets.is_empty() {
        let sets = doc
            .get_mut("index_sets")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| PlanError::Internal("forcing box: no index_sets".into()))?;
        for (name, size) in new_sets {
            if sets.contains_key(&name) {
                return Err(PlanError::Internal(format!(
                    "forcing box: the index set {name} exists"
                )));
            }
            sets.insert(name, json!({"kind": "interval", "size": size}));
        }
    }
    Ok(Value::Object(boxes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(rhs: Value, shape: &[(&str, i64)]) -> Value {
        let sets: Map<String, Value> = shape
            .iter()
            .map(|(n, s)| (n.to_string(), json!({"kind": "interval", "size": s})))
            .collect();
        json!({
            "index_sets": sets,
            "models": {"VjpEval": {
                "variables": {"_vjp_F": {"type": "unknown", "default": 0.0,
                    "shape": shape.iter().map(|(n, _)| n.to_string()).collect::<Vec<_>>()}},
                "equations": [{"lhs": {"op": "D", "args": ["_vjp_F"], "wrt": "t"}, "rhs": rhs}]
            }}
        })
    }

    fn one(rhs: Value, shape: &[(&str, i64)]) -> (Value, Value) {
        let mut d = doc(rhs, shape);
        let b = box_outputs(&mut d, &[("M.F".into(), "_vjp_F".into())]).unwrap();
        (d, b["M.F"].clone())
    }

    #[test]
    fn region_box_is_moved() {
        let rhs = json!({"op": "makearray", "args": [], "regions": [[[1, 2], [1, 10]], [[1, 2], [4, 6]]],
            "values": [0.0, {"op": "faq", "args": [], "output_idx": ["r", "i"], "ranges": {"r": [1, 2], "i": [4, 6]},
                "expr": {"op": "index", "args": ["lam", {"op": "-", "args": ["i", 3]}]}}]});
        let (d, b) = one(rhs, &[("rec", 2), ("x", 10)]);
        assert_eq!(b, json!({"offset": [0, 3], "shape": [2, 3]}));
        let m = &d["models"]["VjpEval"];
        assert_eq!(
            m["variables"]["_vjp_F"]["shape"],
            json!(["rec", "_vjp_F_d2"])
        );
        assert_eq!(d["index_sets"]["_vjp_F_d2"]["size"], 3);
        let rhs = &m["equations"][0]["rhs"];
        assert_eq!(rhs["regions"], json!([[[1, 2], [1, 3]], [[1, 2], [1, 3]]]));
        assert_eq!(rhs["values"][1]["ranges"]["i"], json!([1, 3]));
        // (i + 3) - 3 is folded to i.
        assert_eq!(rhs["values"][1]["expr"]["args"][1], json!("i"));
    }

    #[test]
    fn edge_of_the_grid() {
        let rhs = json!({"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [8, 10]},
            "expr": {"op": "index", "args": ["lam", {"op": "-", "args": ["i", 7]}]}});
        let (d, b) = one(rhs, &[("x", 10)]);
        assert_eq!(b, json!({"offset": [7], "shape": [3]}));
        let rhs = &d["models"]["VjpEval"]["equations"][0]["rhs"];
        assert_eq!(rhs["ranges"]["i"], json!([1, 3]));
        assert_eq!(rhs["expr"]["args"][1], json!("i"));
    }

    #[test]
    fn filter_bounds_a_scatter() {
        let rhs = json!({"op": "faq", "args": [], "output_idx": ["_j1"], "ranges": {"_j1": [1, 10], "g": [1, 3]},
            "filter": {"op": "and", "args": [{"op": "==", "args": [{"op": "+", "args": [4, "g"]}, "_j1"]}]},
            "expr": {"op": "index", "args": ["lam", "g"]}});
        let (d, b) = one(rhs, &[("x", 10)]);
        assert_eq!(b, json!({"offset": [4], "shape": [3]}));
        let rhs = &d["models"]["VjpEval"]["equations"][0]["rhs"];
        assert_eq!(rhs["ranges"]["_j1"], json!([1, 3]));
        assert_eq!(
            rhs["filter"]["args"][0]["args"][1],
            json!({"op": "+", "args": ["_j1", 4]})
        );
    }

    #[test]
    fn filter_bounds_a_face_scatter() {
        // reseact's GEOS-FP V at cell faces: `29 + min(gje, 7) == _j1` and
        // `11 + gi == _j2 + 11`.
        let rhs = json!({"op": "faq", "args": [], "output_idx": ["_j1", "_j2"],
            "ranges": {"_j1": [1, 46], "_j2": [1, 72], "gje": [1, 8], "gi": [1, 13]},
            "filter": {"op": "and", "args": [
                {"op": "==", "args": [{"op": "+", "args": [29, {"op": "min", "args": ["gje", 7]}]}, "_j1"]},
                {"op": "==", "args": [{"op": "+", "args": [11, "gi"]}, {"op": "+", "args": ["_j2", 11]}]}]},
            "expr": {"op": "index", "args": ["lam", "gje", "gi"]}});
        let (d, b) = one(rhs, &[("y", 46), ("x", 72)]);
        assert_eq!(b, json!({"offset": [29, 0], "shape": [7, 13]}));
        let rhs = &d["models"]["VjpEval"]["equations"][0]["rhs"];
        assert_eq!(rhs["ranges"]["_j1"], json!([1, 7]));
        assert_eq!(rhs["ranges"]["_j2"], json!([1, 13]));
        assert_eq!(
            rhs["filter"]["args"][0]["args"][1],
            json!({"op": "+", "args": ["_j1", 29]})
        );
        assert_eq!(
            rhs["filter"]["args"][1]["args"][1],
            json!({"op": "+", "args": ["_j2", 11]})
        );
    }

    #[test]
    fn unbounded_keeps_the_extent() {
        // A wrapped read: the output index comes from a mod, so no bound.
        let rhs = json!({"op": "faq", "args": [], "output_idx": ["_j1"], "ranges": {"_j1": [1, 10], "g": [1, 3]},
            "filter": {"op": "==", "args": [{"op": "+", "args": [{"op": "mod", "args": [{"op": "+", "args": ["g", 8]}, 10]}, 1]}, "_j1"]},
            "expr": {"op": "index", "args": ["lam", "g"]}});
        let before = doc(rhs.clone(), &[("x", 10)]);
        let (d, b) = one(rhs, &[("x", 10)]);
        assert_eq!(b, json!({"offset": [0], "shape": [10]}));
        assert_eq!(d, before);
    }

    #[test]
    fn all_zero_is_one_element() {
        let rhs =
            json!({"op": "makearray", "args": [], "regions": [[[1, 5], [1, 4]]], "values": [0.0]});
        let (d, b) = one(rhs, &[("x", 5), ("y", 4)]);
        assert_eq!(b, json!({"offset": [0, 0], "shape": [1, 1]}));
        assert_eq!(
            d["models"]["VjpEval"]["equations"][0]["rhs"]["regions"],
            json!([[[1, 1], [1, 1]]])
        );
    }
}
