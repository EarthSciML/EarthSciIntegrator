//! Switching surfaces of `ifelse` predicates (spec/methods.md §16).
//!
//! Two halves:
//! - the documents ([`occurrences`], [`discover`], [`with_shifts`],
//!   [`switching_document`]): a plan's right-hand-side document names its
//!   switching functions in the conditions of its `ifelse`s, a scalar one
//!   or one per cell of an array expression (a comparison *site*). The
//!   runtime finds the sites when it loads the plan, rewrites the
//!   operator's documents so that a shift state per site (an array for an
//!   array site) can hold each comparison on one side, and builds a
//!   document that evaluates the switching functions themselves, an array
//!   per array site;
//! - the leaf ([`Switched`]): an adaptive leaf integrates each smooth piece
//!   with every surface (a site's cell) held on one side, locates the step
//!   on which a switching function changes sign, decides on the surface
//!   whether the trajectory crosses it or slides along it, and integrates
//!   the sliding (Filippov) vector field while both sides point into it.

use crate::leaf::Bound;
use crate::operator::MatrixStorage;
use crate::Scalar;
use earthsci_integrator_solvers::implicit::Part;
use serde_json::{json, Map, Value};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};

/// The model component of the variables the runtime adds to a document:
/// the shift states `shift_K` and the switching functions `g_K`
/// (spec/methods.md §16.2).
pub const SWITCHING_MODEL: &str = "SwitchingEval";

/// The comparisons that define a switching surface.
const COMPARISONS: [&str; 4] = ["<", "<=", ">", ">="];
/// The operators a scalar operand may be built from (spec/methods.md §16.1).
const SCALAR_OPS: [&str; 33] = [
    "+", "-", "*", "/", "^", "exp", "log", "log10", "sqrt", "abs", "min", "max", "sin", "cos",
    "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "sign", "floor", "ceil",
    "ifelse", "<", "<=", ">", ">=", "and", "or", "not",
];

/// A comparison site (spec/methods.md §16.1), or one comparison of a site
/// as a document writes it: the operands `a` and `b` of `g = a − b` as
/// written, and its cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Site {
    pub a: Value,
    pub b: Value,
    /// The index names of the enclosing `faq` the operands read, in its
    /// output order (a `faq` site); empty otherwise.
    pub idx: Vec<String>,
    /// The first value of each of `idx`'s ranges (1 but in a shifted
    /// document's walk, §16.2); all 1 for an elementwise site.
    pub lo: Vec<usize>,
    /// The extents of its cells, column-major (the last value of each of
    /// `idx`'s ranges); empty for a scalar site.
    pub ext: Vec<usize>,
    /// An elementwise site: its operands are arrays of the shape `shape`
    /// (index-set names), written without indices.
    pub shape: Vec<String>,
    pub elementwise: bool,
    /// The comparison per cell with its index names numbered in order of
    /// first appearance (§16.1), and those names by number.
    pub key: String,
    pub cnames: Vec<String>,
    /// The same for `b OP a`.
    pub fkey: String,
    pub fnames: Vec<String>,
    /// The side the comparison takes where `g = 0`, as written: −1 for
    /// `a > b` and `a <= b` (false and true, as on the side `g < 0`), +1
    /// for `a >= b` and `a < b` (spec/methods.md §16.3, D180). A site's is
    /// that of its first comparison.
    pub zero: i8,
    /// Neither operand reads a state of the document, directly or through
    /// observeds: its switching function is a function of `t` and the
    /// parameters alone, whose rates need no field (§16.4, D266).
    pub state_free: bool,
}

impl Site {
    /// The number of its cells (1 for a scalar site).
    pub fn cells(&self) -> usize {
        self.ext.iter().product()
    }

    #[allow(clippy::too_many_arguments)]
    fn make(
        a: &Value,
        b: &Value,
        idx: Vec<String>,
        lo: Vec<usize>,
        ext: Vec<usize>,
        shape: Vec<String>,
        elementwise: bool,
        zero: i8,
        (ca, cb, cidx): (&Value, &Value, &[String]),
    ) -> Site {
        let (key, cnames) = cell_key(ca, cb, cidx);
        let (fkey, fnames) = cell_key(cb, ca, cidx);
        Site {
            a: a.clone(),
            b: b.clone(),
            idx,
            lo,
            ext,
            shape,
            elementwise,
            key,
            cnames,
            fkey,
            fnames,
            zero,
            state_free: false,
        }
    }

    /// The number of each of its cell dimensions among its key's names
    /// (`fnames` when `flipped`).
    fn numbers(&self, flipped: bool) -> Vec<usize> {
        let names = if flipped { &self.fnames } else { &self.cnames };
        let layout = if self.elementwise {
            cell_names(self.ext.len())
        } else {
            self.idx.clone()
        };
        layout
            .iter()
            .map(|x| names.iter().position(|n| n == x).expect("a cell name"))
            .collect()
    }
}

/// The names an elementwise site's cells are read at before numbering.
fn cell_names(d: usize) -> Vec<String> {
    (1..=d).map(|j| format!("#e{j}")).collect()
}

/// The key of the comparison `x OP y` per cell (§16.1): its operands with
/// every name of `idx` replaced by its number in order of first appearance
/// (`x` before `y`, depth first), as JSON, and those names by number.
fn cell_key(x: &Value, y: &Value, idx: &[String]) -> (String, Vec<String>) {
    fn ren(e: &Value, idx: &[String], names: &mut Vec<String>) -> Value {
        match e {
            Value::String(s) if idx.contains(s) => {
                let j = match names.iter().position(|n| n == s) {
                    Some(j) => j,
                    None => {
                        names.push(s.clone());
                        names.len() - 1
                    }
                };
                json!(format!("#{}", j + 1))
            }
            Value::Object(m) => {
                let mut m = m.clone();
                if let Some(Value::Array(a)) = m.get_mut("args") {
                    for z in a.iter_mut() {
                        *z = ren(z, idx, names);
                    }
                }
                Value::Object(m)
            }
            _ => e.clone(),
        }
    }
    let mut names = Vec::new();
    let rx = ren(x, idx, &mut names);
    let ry = ren(y, idx, &mut names);
    let mut key = String::new();
    canon(&json!([rx, ry]), &mut key);
    (key, names)
}

/// A canonical JSON text of `v`, object keys sorted (documents write them
/// in any order).
fn canon(v: &Value, out: &mut String) {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push(':');
                canon(&m[k], out);
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canon(x, out);
            }
            out.push(']');
        }
        _ => out.push_str(&v.to_string()),
    }
}

/// The shift a comparison `occ` of site `s` (plan-wide `k`) reads when its
/// key is `s`'s (`s`'s `b OP a` when `flipped`), spec/methods.md §16.2:
/// `shift_K` for a scalar site or a comparison written elementwise in the
/// site's own shape, `index(shift_K, i…)` in a `faq`, `i…` the `faq`'s
/// names of the site's cell dimensions, when each one's range lies within
/// the site's; `None` when the comparison is not one of the site's cells.
pub fn site_shift(occ: &Site, s: &Site, k: usize, flipped: bool) -> Option<Value> {
    if s.ext.is_empty() {
        return Some(json!(shift_name(k)));
    }
    if occ.elementwise {
        return (s.elementwise && occ.shape == s.shape).then(|| json!(shift_name(k)));
    }
    let mut args = vec![json!(shift_name(k))];
    for (d, m) in s.numbers(flipped).into_iter().enumerate() {
        let x = &occ.cnames[m];
        let j = occ.idx.iter().position(|i| i == x)?;
        if occ.lo[j] < 1 || occ.ext[j] > s.ext[d] {
            return None;
        }
        args.push(json!(x));
    }
    Some(json!({"op": "index", "args": args}))
}

/// Sites by key (spec/methods.md §16.1): each one's key and its `b OP a`
/// key indexed, so that a comparison finds its site without comparing it
/// with every other.
#[derive(Debug, Default)]
pub struct SiteIndex {
    pub sites: Vec<Site>,
    by_key: HashMap<String, Vec<(usize, bool)>>,
}

impl SiteIndex {
    /// Adds site `s` as the index's next; returns its (0-based) number.
    pub fn add(&mut self, s: Site) -> usize {
        let k = self.sites.len();
        self.by_key
            .entry(s.key.clone())
            .or_default()
            .push((k, false));
        self.by_key
            .entry(s.fkey.clone())
            .or_default()
            .push((k, true));
        self.sites.push(s);
        k
    }

    /// The first site (number, flipped, shift with plan-wide number
    /// `knum(k)`) the comparison `occ` is a cell of.
    pub fn find(&self, occ: &Site, knum: impl Fn(usize) -> usize) -> Option<(usize, bool, Value)> {
        self.by_key.get(&occ.key)?.iter().find_map(|&(k, flipped)| {
            site_shift(occ, &self.sites[k], knum(k), flipped).map(|sh| (k, flipped, sh))
        })
    }
}

/// A step into a JSON document.
#[derive(Debug, Clone)]
pub enum Seg {
    Key(String),
    Idx(usize),
}

fn at_mut<'v>(v: &'v mut Value, path: &[Seg]) -> &'v mut Value {
    path.iter().fold(v, |v, s| match s {
        Seg::Key(k) => &mut v[k.as_str()],
        Seg::Idx(i) => &mut v[*i],
    })
}

/// What a document says about its variables: each declared variable's full
/// name (`Model.var`) with its shape (empty for a scalar), the states (left
/// -hand sides of `D`), the observeds' definitions and the index sets'
/// sizes; `unbound`, its declared variables other than parameters with
/// neither a `D` nor an observed equation, which [`Names::reads_state`]
/// counts as states.
struct Names<'a> {
    shapes: BTreeMap<String, Vec<String>>,
    states: BTreeSet<String>,
    observed: HashMap<String, &'a Value>,
    sizes: BTreeMap<String, usize>,
    unbound: BTreeSet<String>,
    state_reads: RefCell<HashMap<String, Option<bool>>>,
}

impl<'a> Names<'a> {
    fn new(doc: &'a Value) -> Names<'a> {
        let mut n = Names {
            shapes: BTreeMap::new(),
            states: BTreeSet::new(),
            observed: HashMap::new(),
            sizes: BTreeMap::new(),
            unbound: BTreeSet::new(),
            state_reads: RefCell::new(HashMap::new()),
        };
        let mut declared: Vec<(String, Option<&str>)> = Vec::new();
        for (x, d) in doc["index_sets"].as_object().into_iter().flatten() {
            if let Some(size) = d["size"].as_u64() {
                n.sizes.insert(x.clone(), size as usize);
            }
        }
        for (mname, m) in doc["models"].as_object().into_iter().flatten() {
            for (v, d) in m["variables"].as_object().into_iter().flatten() {
                let shape = d["shape"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                n.shapes.insert(format!("{mname}.{v}"), shape);
                declared.push((format!("{mname}.{v}"), d["type"].as_str()));
            }
            for eq in m["equations"].as_array().into_iter().flatten() {
                match &eq["lhs"] {
                    Value::String(s) => {
                        n.observed.insert(s.clone(), &eq["rhs"]);
                    }
                    Value::Object(l) if l.get("op").and_then(Value::as_str) == Some("D") => {
                        if let Some(s) = l["args"][0].as_str() {
                            n.states.insert(s.to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
        for (v, ty) in declared {
            if ty != Some("parameter") && !n.states.contains(&v) && !n.observed.contains_key(&v) {
                n.unbound.insert(v);
            }
        }
        n
    }

    /// Whether `e` is a scalar: a number, `t`, an unshaped variable (an
    /// observed only when its definition is a scalar too), or one of the
    /// scalar operators over scalars. In a `faq`, an index name `idx`
    /// names, and an `index` of a declared array at those names or
    /// integers, one per dimension, are scalars too (one per cell).
    fn scalar(&self, e: &Value, idx: &[String], seen: &mut Vec<String>) -> bool {
        match e {
            Value::Number(_) => true,
            Value::String(s) if s == "t" || idx.contains(s) => true,
            Value::String(s) => {
                if self.shapes.get(s).is_none_or(|sh| !sh.is_empty()) || seen.contains(s) {
                    return false;
                }
                match self.observed.get(s) {
                    None => true,
                    Some(d) => {
                        seen.push(s.clone());
                        let r = self.scalar(d, &[], seen);
                        seen.pop();
                        r
                    }
                }
            }
            Value::Object(m) => {
                let Some(op) = m.get("op").and_then(Value::as_str) else {
                    return false;
                };
                if m.keys().any(|k| k != "op" && k != "args") {
                    return false;
                }
                let Some(args) = m["args"].as_array() else {
                    return false;
                };
                if op == "index" && !idx.is_empty() {
                    let Some(v) = args.first().and_then(Value::as_str) else {
                        return false;
                    };
                    let rank = self.shapes.get(v).map_or(0, Vec::len);
                    return rank > 0
                        && args.len() == rank + 1
                        && args[1..].iter().all(|x| {
                            x.as_u64().is_some()
                                || x.as_str().is_some_and(|s| idx.iter().any(|i| i == s))
                        });
                }
                SCALAR_OPS.contains(&op) && args.iter().all(|x| self.scalar(x, idx, seen))
            }
            _ => false,
        }
    }

    /// The shape of an elementwise operand: `Some(None)` for a scalar,
    /// `Some(Some(S))` for an expression of declared arrays of one shape
    /// `S` and scalars, written without indices; `None` otherwise.
    fn elementwise(&self, e: &Value) -> Option<Option<Vec<String>>> {
        if self.scalar(e, &[], &mut Vec::new()) {
            return Some(None);
        }
        match e {
            Value::String(s) => match self.shapes.get(s) {
                Some(sh) if !sh.is_empty() => Some(Some(sh.clone())),
                _ => None,
            },
            Value::Object(m) => {
                let op = m.get("op").and_then(Value::as_str)?;
                if !SCALAR_OPS.contains(&op) || m.keys().any(|k| k != "op" && k != "args") {
                    return None;
                }
                let mut shape: Option<Vec<String>> = None;
                for x in m["args"].as_array()? {
                    if let Some(sh) = self.elementwise(x)? {
                        if shape.as_ref().is_some_and(|s| *s != sh) {
                            return None;
                        }
                        shape = Some(sh);
                    }
                }
                Some(shape)
            }
            _ => None,
        }
    }

    /// Whether `e` can change along a trajectory: it reads `t` or a state,
    /// directly or through observeds.
    fn varies(&self, e: &Value, seen: &mut Vec<String>) -> bool {
        match e {
            Value::String(s) if s == "t" => true,
            Value::String(s) => {
                if self.states.contains(s) {
                    return true;
                }
                if seen.contains(s) {
                    return false;
                }
                match self.observed.get(s) {
                    None => false,
                    Some(d) => {
                        seen.push(s.clone());
                        let r = self.varies(d, seen);
                        seen.pop();
                        r
                    }
                }
            }
            Value::Array(a) => a.iter().any(|x| self.varies(x, seen)),
            Value::Object(m) => m.values().any(|x| self.varies(x, seen)),
            _ => false,
        }
    }

    /// Whether `e` reads a state, directly or through observeds (`t` does
    /// not count): a declared variable with a `D` equation, or one of
    /// `unbound`.
    fn reads_state(&self, e: &Value) -> bool {
        self.state_dependency(e) == Some(true)
    }

    // None means a back edge prevented a definitive negative result.
    // Do not cache that result: the cycle may reach a state via an ancestor.
    fn state_dependency(&self, e: &Value) -> Option<bool> {
        match e {
            Value::String(s) => {
                if self.states.contains(s) || self.unbound.contains(s) {
                    return Some(true);
                }
                if let Some(&r) = self.state_reads.borrow().get(s) {
                    return r;
                }
                let Some(d) = self.observed.get(s) else {
                    return Some(false);
                };
                self.state_reads.borrow_mut().insert(s.clone(), None);
                let r = self.state_dependency(d);
                if r.is_some() {
                    self.state_reads.borrow_mut().insert(s.clone(), r);
                } else {
                    self.state_reads.borrow_mut().remove(s);
                }
                r
            }
            Value::Array(a) => self.any_state_dependency(a.iter()),
            Value::Object(m) => self.any_state_dependency(m.values()),
            _ => Some(false),
        }
    }

    fn any_state_dependency<'b>(&self, values: impl Iterator<Item = &'b Value>) -> Option<bool> {
        let mut result = Some(false);
        for x in values {
            match self.state_dependency(x) {
                Some(true) => return Some(true),
                Some(false) => {}
                None => result = None,
            }
        }
        result
    }

    /// A `faq`'s indices and bounds. Site discovery takes only cell maps.
    /// Product rewriting also needs the indices bound by reductions.
    fn faq_context(
        &self,
        e: &Map<String, Value>,
        offsets: bool,
        reductions: bool,
    ) -> Option<FaqCtx> {
        let ranges = e.get("ranges")?.as_object()?;
        let out: Vec<String> = if reductions {
            let mut indices: Vec<_> = ranges.keys().cloned().collect();
            indices.sort();
            indices
        } else {
            if e.keys()
                .any(|k| !matches!(k.as_str(), "op" | "args" | "output_idx" | "ranges" | "expr"))
                || e.get("args")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty())
            {
                return None;
            }
            let indices = e.get("output_idx")?.as_array()?;
            if ranges.len() != indices.len() {
                return None;
            }
            indices
                .iter()
                .map(|x| x.as_str().map(String::from))
                .collect::<Option<_>>()?
        };
        if out.is_empty() {
            return None;
        }
        let (mut lo, mut ext) = (Vec::new(), Vec::new());
        for o in &out {
            let r = ranges.get(o)?;
            let (m, n) = match r {
                Value::Array(a) if a.len() == 2 => {
                    let (m, n) = (a[0].as_u64()? as usize, a[1].as_u64()? as usize);
                    if !(m == 1 || (offsets && 1 <= m && m <= n)) {
                        return None;
                    }
                    (m, n)
                }
                Value::Object(f) => (1, *self.sizes.get(f.get("from")?.as_str()?)?),
                _ => return None,
            };
            lo.push(m);
            ext.push(n);
        }
        Some((out, lo, ext))
    }
}

/// A `faq`'s index names with the first and last value of each one's range.
type FaqCtx = (Vec<String>, Vec<usize>, Vec<usize>);

/// The equations of `doc`, models in code-point order of their names, each
/// model's in document order, with their paths.
fn equations(doc: &Value) -> Vec<(Vec<Seg>, &Value)> {
    let mut models: Vec<(&String, &Value)> =
        doc["models"].as_object().into_iter().flatten().collect();
    models.sort_by(|a, b| a.0.cmp(b.0));
    let mut out = Vec::new();
    for (name, m) in models {
        for (j, eq) in m["equations"].as_array().into_iter().flatten().enumerate() {
            let path = vec![
                Seg::Key("models".into()),
                Seg::Key(name.clone()),
                Seg::Key("equations".into()),
                Seg::Idx(j),
                Seg::Key("rhs".into()),
            ];
            out.push((path, &eq["rhs"]));
        }
    }
    out
}

/// Every comparison of a switching surface in `doc` (spec/methods.md
/// §16.1), in document order: the path to the comparison and its site.
/// The walk descends from each equation's right-hand side through scalar
/// operators, into each value of a `makearray`, and into the `expr` of a
/// `faq` that maps cells to cells (not inside another); in the condition
/// of each `ifelse` it meets, through `and`, `or` and `not`, a comparison
/// is a site when its operands are scalars (per cell, in a `faq`), or
/// arrays of one declared shape written without indices (an elementwise
/// site), and one of them varies. With `offsets` (§16.2), a `faq`'s ranges
/// may start above 1.
pub fn occurrences(doc: &Value, offsets: bool) -> Vec<(Vec<Seg>, Site)> {
    comparison_occurrences(doc, offsets, false)
}

fn comparison_occurrences(doc: &Value, offsets: bool, reductions: bool) -> Vec<(Vec<Seg>, Site)> {
    let names = Names::new(doc);
    let mut out = Vec::new();
    type Ctx = Option<FaqCtx>;
    fn site(op: &str, a: &Value, b: &Value, ctx: &Ctx, names: &Names) -> Option<Site> {
        let zero = zero_side(op);
        if !(names.varies(a, &mut Vec::new()) || names.varies(b, &mut Vec::new())) {
            return None;
        }
        let scalar = |e: &Value, idx: &[String]| names.scalar(e, idx, &mut Vec::new());
        if scalar(a, &[]) && scalar(b, &[]) {
            return Some(Site::make(
                a,
                b,
                vec![],
                vec![],
                vec![],
                vec![],
                false,
                zero,
                (a, b, &[]),
            ));
        }
        match ctx {
            Some((out, lo, ext)) => {
                if !(scalar(a, out) && scalar(b, out)) {
                    return None;
                }
                // Its cells: the `faq`'s index names the operands read, in
                // output order.
                let (_, read) = cell_key(a, b, out);
                let keep: Vec<usize> = (0..out.len()).filter(|&j| read.contains(&out[j])).collect();
                Some(Site::make(
                    a,
                    b,
                    keep.iter().map(|&j| out[j].clone()).collect(),
                    keep.iter().map(|&j| lo[j]).collect(),
                    keep.iter().map(|&j| ext[j]).collect(),
                    vec![],
                    false,
                    zero,
                    (a, b, out),
                ))
            }
            None => {
                let (sa, sb) = (names.elementwise(a)?, names.elementwise(b)?);
                let shape = match (sa, sb) {
                    (Some(x), Some(y)) if x == y => x,
                    (Some(x), None) | (None, Some(x)) => x,
                    _ => return None,
                };
                let ext = shape
                    .iter()
                    .map(|x| names.sizes.get(x).copied())
                    .collect::<Option<Vec<_>>>()?;
                // Per cell: every array of the shape read at the cell's
                // indices.
                let cn = cell_names(shape.len());
                let (ia, ib) = (
                    indexed(a, names, &shape, &cn),
                    indexed(b, names, &shape, &cn),
                );
                Some(Site::make(
                    a,
                    b,
                    vec![],
                    vec![1; shape.len()],
                    ext,
                    shape,
                    true,
                    zero,
                    (&ia, &ib, &cn),
                ))
            }
        }
    }
    fn conds(c: &Value, path: Vec<Seg>, ctx: &Ctx, names: &Names, out: &mut Vec<(Vec<Seg>, Site)>) {
        let Some(op) = c["op"].as_str() else { return };
        let args = c["args"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
        if COMPARISONS.contains(&op) && args.len() == 2 {
            if let Some(mut s) = site(op, &args[0], &args[1], ctx, names) {
                s.state_free = !(names.reads_state(&args[0]) || names.reads_state(&args[1]));
                out.push((path, s));
            }
        } else if matches!(op, "and" | "or" | "not") {
            for (j, x) in args.iter().enumerate() {
                let mut p = path.clone();
                p.extend([Seg::Key("args".into()), Seg::Idx(j)]);
                conds(x, p, ctx, names, out);
            }
        }
    }
    fn walk(
        e: &Value,
        path: Vec<Seg>,
        ctx: &Ctx,
        w: (&Names, bool, bool),
        out: &mut Vec<(Vec<Seg>, Site)>,
    ) {
        let (names, offsets, reductions) = w;
        let Some(op) = e["op"].as_str() else { return };
        let sub = |k: &str, j: Option<usize>| {
            let mut p = path.clone();
            p.push(Seg::Key(k.into()));
            if let Some(j) = j {
                p.push(Seg::Idx(j));
            }
            p
        };
        if ctx.is_none() && op == "makearray" {
            for (j, v) in e["values"].as_array().into_iter().flatten().enumerate() {
                walk(v, sub("values", Some(j)), ctx, w, out);
            }
            return;
        }
        if (ctx.is_none() || reductions) && op == "faq" {
            if let Some((mut idx, mut lo, mut ext)) = e
                .as_object()
                .and_then(|m| names.faq_context(m, offsets, reductions))
            {
                if let Some((outer_idx, outer_lo, outer_ext)) = ctx {
                    for (j, name) in outer_idx.iter().enumerate() {
                        if !idx.contains(name) {
                            idx.push(name.clone());
                            lo.push(outer_lo[j]);
                            ext.push(outer_ext[j]);
                        }
                    }
                }
                walk(&e["expr"], sub("expr", None), &Some((idx, lo, ext)), w, out);
            }
            return;
        }
        if !SCALAR_OPS.contains(&op) {
            return;
        }
        let args = e["args"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
        for (j, x) in args.iter().enumerate() {
            if op == "ifelse" && args.len() == 3 && j == 0 {
                conds(x, sub("args", Some(0)), ctx, names, out);
            } else {
                walk(x, sub("args", Some(j)), ctx, w, out);
            }
        }
    }
    for (path, rhs) in equations(doc) {
        walk(rhs, path, &None, (&names, offsets, reductions), &mut out);
    }
    out
}

/// The sites of a right-hand-side document, each once, in order of first
/// appearance: a comparison that is a cell of a site found before it
/// ([`SiteIndex::find`]) is that site; `b < a` is the site of `a < b`.
pub fn discover(doc: &Value) -> Vec<Site> {
    let mut x = SiteIndex::default();
    for (_, s) in occurrences(doc, false) {
        if x.find(&s, |k| k).is_none() {
            x.add(s);
        }
    }
    x.sites
}

/// The name of site `k`'s shift state (plan-wide, 0-based `k`).
pub fn shift_name(k: usize) -> String {
    format!("{SWITCHING_MODEL}.shift_{}", k + 1)
}

/// The name of site `k`'s switching function in a switching document.
pub fn function_name(k: usize) -> String {
    format!("{SWITCHING_MODEL}.g_{}", k + 1)
}

/// The index sets of site `k`'s shift and switching function: an
/// elementwise site's own shape, or one new set per dimension.
fn site_sets(k: usize, s: &Site) -> Vec<String> {
    if s.elementwise {
        s.shape.clone()
    } else {
        (0..s.ext.len())
            .map(|d| format!("switching_{}_{}", k + 1, d + 1))
            .collect()
    }
}

/// A zero right-hand side for a state of extents `ext`.
fn zeros(ext: &[usize]) -> Value {
    if ext.is_empty() {
        json!(0.0)
    } else {
        let region: Vec<Value> = ext.iter().map(|&n| json!([1, n])).collect();
        json!({"op": "makearray", "args": [], "regions": [region], "values": [0.0]})
    }
}

/// `e` over the cells of `ext` with index names `idx`.
fn over_cells(e: Value, idx: &[String], ext: &[usize]) -> Value {
    let region: Vec<Value> = ext.iter().map(|&n| json!([1, n])).collect();
    let ranges: Map<String, Value> = idx
        .iter()
        .zip(ext)
        .map(|(i, &n)| (i.clone(), json!([1, n])))
        .collect();
    json!({"op": "makearray", "args": [], "regions": [region], "values": [
        {"op": "faq", "args": [], "output_idx": idx, "ranges": ranges, "expr": e}
    ]})
}

/// Adds to `doc` the component [`SWITCHING_MODEL`] with `vars` and `eqs`,
/// and the new index sets of `sites`.
fn add_component(
    doc: &mut Value,
    sites: &[(usize, &Site)],
    vars: Map<String, Value>,
    eqs: Vec<Value>,
) -> Result<(), String> {
    let models = doc["models"]
        .as_object_mut()
        .ok_or("the document has no models")?;
    if models.contains_key(SWITCHING_MODEL) {
        return Err(format!(
            "the document already has a component {SWITCHING_MODEL}"
        ));
    }
    models.insert(
        SWITCHING_MODEL.into(),
        json!({"variables": vars, "equations": eqs}),
    );
    if !doc["index_sets"].is_object() {
        doc["index_sets"] = json!({});
    }
    let sets = doc["index_sets"].as_object_mut().expect("an object");
    for (k, s) in sites {
        if s.elementwise {
            continue;
        }
        for (x, &n) in site_sets(*k, s).iter().zip(&s.ext) {
            if sets.contains_key(x) {
                return Err(format!("the document already has an index set {x}"));
            }
            sets.insert(x.clone(), json!({"kind": "interval", "size": n}));
        }
    }
    Ok(())
}

/// A state of site `k`'s shape, default 0.
fn state_var(k: usize, s: &Site) -> Value {
    if s.ext.is_empty() {
        json!({"type": "unknown", "default": 0.0})
    } else {
        json!({"type": "unknown", "default": 0.0, "shape": site_sets(k, s)})
    }
}

/// `doc` with every comparison of a site in `sites` (plan-wide index,
/// site) given its shift (spec/methods.md §16.2): `a OP b` becomes
/// `a OP (b + s)` and `b OP a` becomes `b OP (a − s)`, where `s` is the
/// site's shift state `shift_K` (its cell, `index(shift_K, i…)`, in a
/// `faq`; see [`site_shift`]), declared in [`SWITCHING_MODEL`] with the
/// site's shape, its derivative 0. A shift of 0 changes no comparison;
/// `+∞` holds the comparison on the side `g < 0`, `−∞` on the side
/// `g > 0`. The walk takes `faq`s whose ranges start above 1, as a
/// Jacobian's band fields do. `None` when the document has none of the
/// sites' comparisons.
pub fn with_shifts(doc: &Value, sites: &[(usize, Site)]) -> Result<Option<Value>, String> {
    shift_comparisons(doc, sites, false)
}

/// Rewrites comparisons of known sites in products, including reduction bodies.
pub(crate) fn product_with_shifts(
    doc: &Value,
    sites: &[(usize, Site)],
) -> Result<Option<Value>, String> {
    shift_comparisons(doc, sites, true)
}

fn shift_comparisons(
    doc: &Value,
    sites: &[(usize, Site)],
    reductions: bool,
) -> Result<Option<Value>, String> {
    let mut x = SiteIndex::default();
    for (_, s) in sites {
        x.add(s.clone());
    }
    let mut out = doc.clone();
    let mut used = false;
    for (path, s) in comparison_occurrences(doc, true, reductions) {
        let Some((_, reversed, shift)) = x.find(&s, |j| sites[j].0) else {
            continue;
        };
        used = true;
        let node = at_mut(&mut out, &path);
        let second = node["args"][1].take();
        node["args"][1] = json!({"op": if reversed { "-" } else { "+" }, "args": [second, shift]});
    }
    if !used {
        return Ok(None);
    }
    let mut vars = Map::new();
    let mut eqs = Vec::new();
    for (k, s) in sites {
        let name = format!("shift_{}", k + 1);
        vars.insert(name.clone(), state_var(*k, s));
        eqs.push(json!({"lhs": {"op": "D", "args": [name], "wrt": "t"}, "rhs": zeros(&s.ext)}));
    }
    let refs: Vec<(usize, &Site)> = sites.iter().map(|(k, s)| (*k, s)).collect();
    add_component(&mut out, &refs, vars, eqs)?;
    Ok(Some(out))
}

/// `e` with every array variable of `shape` written without indices read
/// at the index names `idx` (an elementwise site's operand, per cell).
fn indexed(e: &Value, names: &Names, shape: &[String], idx: &[String]) -> Value {
    match e {
        Value::String(s) if names.shapes.get(s).is_some_and(|sh| sh == shape) => {
            let mut args = vec![json!(s)];
            args.extend(idx.iter().map(|i| json!(i)));
            json!({"op": "index", "args": args})
        }
        Value::Object(m) if m.contains_key("op") => {
            let mut m = m.clone();
            if let Some(Value::Array(a)) = m.get_mut("args") {
                for x in a.iter_mut() {
                    *x = indexed(x, names, shape, idx);
                }
            }
            Value::Object(m)
        }
        _ => e.clone(),
    }
}

/// The switching document of a right-hand-side document (spec/methods.md
/// §16.2): the document with every state's derivative 0 and, in
/// [`SWITCHING_MODEL`], a state `g_K` per site with the site's shape,
/// whose derivative is `a − b` (per cell for an array site), so the
/// program's output at `g_K` is the switching function. The observed
/// equations stay.
pub fn switching_document(doc: &Value, sites: &[(usize, Site)]) -> Result<Value, String> {
    let names = Names::new(doc);
    let mut out = doc.clone();
    for (_, m) in out["models"]
        .as_object_mut()
        .ok_or("the document has no models")?
        .iter_mut()
    {
        for eq in m["equations"].as_array_mut().into_iter().flatten() {
            if eq["lhs"]["op"].as_str() == Some("D") {
                let state = eq["lhs"]["args"][0].as_str().unwrap_or_default();
                let ext = names.shapes.get(state).map(|sh| {
                    sh.iter()
                        .map(|x| names.sizes.get(x).copied().unwrap_or(0))
                        .collect::<Vec<_>>()
                });
                eq["rhs"] = zeros(&ext.unwrap_or_default());
            }
        }
    }
    let mut vars = Map::new();
    let mut eqs = Vec::new();
    for (k, s) in sites {
        let g = format!("g_{}", k + 1);
        vars.insert(g.clone(), state_var(*k, s));
        let diff = json!({"op": "-", "args": [s.a, s.b]});
        let rhs = if s.ext.is_empty() {
            diff
        } else if s.elementwise {
            let idx: Vec<String> = (0..s.ext.len())
                .map(|d| format!("switching_i{}", d + 1))
                .collect();
            over_cells(indexed(&diff, &names, &s.shape, &idx), &idx, &s.ext)
        } else {
            over_cells(diff, &s.idx, &s.ext)
        };
        eqs.push(json!({"lhs": {"op": "D", "args": [g], "wrt": "t"}, "rhs": rhs}));
    }
    let refs: Vec<(usize, &Site)> = sites.iter().map(|(k, s)| (*k, s)).collect();
    add_component(&mut out, &refs, vars, eqs)?;
    Ok(out)
}

/// A leaf's mode (spec/methods.md §16.3): the side each of its surfaces is
/// held on (−1: `g < 0`, +1: `g > 0`) and the surfaces it slides on,
/// ascending.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Mode {
    pub side: Vec<i8>,
    pub sliding: Vec<usize>,
}

impl Mode {
    fn decide(&mut self, i: usize, decision: Reached) {
        let position = self.sliding.binary_search(&i);
        match decision {
            Reached::Side(side) => {
                self.side[i] = side;
                if let Ok(j) = position {
                    self.sliding.remove(j);
                }
            }
            Reached::Slide => {
                if let Err(j) = position {
                    self.sliding.insert(j, i);
                }
            }
        }
    }
}

/// What a leaf's surface does where the trajectory reaches it.
enum Reached {
    Side(i8),
    Slide,
}

/// The side the comparison `a OP b` takes where `g = a − b = 0`, as
/// written (spec/methods.md §16.3, D180): −1 where it is the value it has
/// on the side `g < 0` (`a > b` false, `a <= b` true), +1 otherwise.
pub fn zero_side(op: &str) -> i8 {
    if matches!(op, ">" | "<=") {
        -1
    } else {
        1
    }
}

/// The cube root of the machine epsilon, the relative size of the central
/// differences of §16.4, as a literal so that both implementations use the
/// same value.
fn cbrt_eps() -> f64 {
    6.055454452393343e-6
}

/// The relative size above which one sliding surface's switch moves
/// another's switching function: the two are coupled (§16.5).
const COUPLED: f64 = 1e-6;

thread_local! {
    /// While the calling thread decides a leaf's sides: the first fault its
    /// operators met since then.
    static DECISION_FAULT: RefCell<Option<Option<String>>> = const { RefCell::new(None) };
}

/// Runs `decide` and returns with its result the first fault an operator met
/// in it. An operator's own record keeps its first fault of the run, which an
/// earlier rejected step may have left, so it does not say this.
pub(crate) fn catching_fault<R>(decide: impl FnOnce() -> R) -> (R, Option<String>) {
    struct Restore(Option<Option<String>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DECISION_FAULT.set(self.0.take());
        }
    }
    let _restore = Restore(DECISION_FAULT.replace(Some(None)));
    let r = decide();
    (r, DECISION_FAULT.take().flatten())
}

/// Notes `fault` if the calling thread is in [`catching_fault`] and met none
/// yet.
pub(crate) fn note_fault(fault: impl FnOnce() -> String) {
    DECISION_FAULT.with(|c| {
        if let Some(first) = c.borrow_mut().as_mut() {
            first.get_or_insert_with(fault);
        }
    });
}

/// Whether the decisions take a state-free surface's rate without its
/// fields (D266). Only tests turn it off, to compare with the fields'
/// rates.
static STATE_FREE_RATES: AtomicBool = AtomicBool::new(true);

/// Turns the state-free surfaces' rates (D266) on or off, for every leaf
/// of the process; for tests that compare them with the fields' rates.
#[doc(hidden)]
pub fn set_state_free_rates(on: bool) {
    STATE_FREE_RATES.store(on, Ordering::Relaxed);
}

/// A sliding mode's fields at one point (§16.5): `f₀` with every sliding
/// surface held on `−1`, and per sliding surface `i`, the field `f_i` with
/// `i` held on `+1` instead, `D₋ = ġ_i(f₀)`, `D₊ = ġ_i(f_i)` and `α_i`.
struct Slide<T> {
    f0: Vec<T>,
    each: Vec<(usize, Vec<T>, f64, f64, f64)>,
}

/// A leaf's evaluations in its mode (spec/methods.md §16.3–§16.6), over a
/// [`Bound`] leaf: the leaf's surfaces (plan-wide slots, ascending), the
/// mode, and the step size the central differences scale with.
pub struct Switched<'b, 'a, T: Scalar> {
    pub b: &'b Bound<'a, T>,
    ks: Vec<usize>,
    /// The length of the parameter vector with every shift slot the leaf's
    /// operators read: the plan's parameters, then one per plan-wide
    /// surface up to the leaf's last.
    np: usize,
    pub mode: RefCell<Mode>,
    /// Whether the leaf's method can integrate a sliding mode (§16.5): not
    /// a Rosenbrock method, which needs the exact Jacobian and time
    /// derivative of the sliding field.
    can_slide: bool,
    /// Per surface, the side its site's first comparison takes where its
    /// switching function is 0, as written (§16.3, D180).
    zero: Vec<i8>,
    /// Per surface, whether its switching function reads no state in any
    /// of the leaf's operators (D266): its rates need no field.
    state_free: Vec<bool>,
    scale: Cell<f64>,
    gbuf: RefCell<Vec<f64>>,
}

impl<'b, 'a, T: Scalar> Switched<'b, 'a, T> {
    /// The leaf's surfaces, or `None` when it has none.
    pub fn new(
        b: &'b Bound<'a, T>,
        n_params: usize,
        can_slide: bool,
    ) -> Option<Switched<'b, 'a, T>> {
        let mut ks: Vec<usize> = b.leaf.ops.iter().flat_map(|o| o.switches()).collect();
        ks.sort_unstable();
        ks.dedup();
        let last = *ks.last()?;
        let n = ks.len();
        let sides: HashMap<usize, i8> = b
            .leaf
            .ops
            .iter()
            .flat_map(|o| o.switch_zero_sides())
            .collect();
        let zero = ks
            .iter()
            .map(|k| sides.get(k).copied().unwrap_or(1))
            .collect();
        // State-free in every operator that has it; unknown reads a state.
        let mut free: HashMap<usize, bool> = HashMap::new();
        for o in &b.leaf.ops {
            let listed: HashMap<usize, bool> = o.switch_state_free().into_iter().collect();
            for k in o.switches() {
                let f = listed.get(&k).copied().unwrap_or(false);
                *free.entry(k).or_insert(true) &= f;
            }
        }
        let state_free = ks
            .iter()
            .map(|k| free.get(k).copied().unwrap_or(false))
            .collect();
        Some(Switched {
            b,
            ks,
            np: n_params + last + 1,
            mode: RefCell::new(Mode {
                side: vec![1; n],
                sliding: Vec::new(),
            }),
            can_slide,
            zero,
            state_free,
            scale: Cell::new(1.0),
            gbuf: RefCell::new(vec![0.0; last + 1]),
        })
    }

    /// The number of the leaf's surfaces.
    pub fn len(&self) -> usize {
        self.ks.len()
    }

    /// Whether the leaf has no surface (never: [`Switched::new`] says `None`).
    pub fn is_empty(&self) -> bool {
        self.ks.is_empty()
    }

    /// Sets the step size `s` the central differences of §16.4 scale with.
    pub fn set_scale(&self, s: f64) {
        self.scale.set(s);
    }

    /// The parameters of a step taken in the current mode (§16.2): `p` with
    /// the shifts that hold each surface on its side, which the adjoint's
    /// products read (§16.7, D254). A sliding mode combines both sides, and
    /// its adjoint is not implemented.
    pub fn held_parameters(&self, p: &[f64]) -> Result<Vec<f64>, String> {
        let mode = self.mode.borrow();
        if !mode.sliding.is_empty() {
            return Err(
                "the adjoint of a step sliding on a switching surface (spec/methods.md §16.7)"
                    .into(),
            );
        }
        Ok(self.ext(p, &mode))
    }

    /// The shifts [`Self::held_parameters`] holds after the `n` parameters:
    /// its entries from `n` on.
    pub fn held_shifts(&self, n: usize) -> Result<Vec<f64>, String> {
        let mode = self.mode.borrow();
        if !mode.sliding.is_empty() {
            return Err(
                "the adjoint of a step sliding on a switching surface (spec/methods.md §16.7)"
                    .into(),
            );
        }
        let mut q = vec![0.0; self.np.max(n) - n];
        for (i, &k) in self.ks.iter().enumerate() {
            q[k] = if mode.side[i] < 0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        Ok(q)
    }

    /// `p` with the shifts of the sides of `mode` (sliding surfaces are
    /// held too: a sliding field is made of held ones).
    fn ext(&self, p: &[f64], mode: &Mode) -> Vec<f64> {
        let n = p.len();
        let mut q = Vec::with_capacity(self.np);
        q.extend_from_slice(p);
        q.resize(self.np.max(n), 0.0);
        for (i, &k) in self.ks.iter().enumerate() {
            q[n + k] = if mode.side[i] < 0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        q
    }

    /// The leaf's switching functions at `(u, t)`, in the order of its
    /// surfaces.
    pub fn g(&self, u: &[T], p: &[f64], t: f64) -> Vec<f64> {
        let mut gb = self.gbuf.borrow_mut();
        gb.iter_mut().for_each(|x| *x = f64::NAN);
        self.b.switching(&mut gb, u, p, t);
        self.ks.iter().map(|&k| gb[k]).collect()
    }

    /// `mode` with surface `i` held on side `s` (and not sliding on it).
    fn held(mode: &Mode, i: usize, s: i8) -> Mode {
        let mut m = mode.clone();
        m.side[i] = s;
        m.sliding.retain(|&j| j != i);
        m
    }

    /// The step of the central differences of §16.4 at `t`.
    fn eps(&self, t: f64) -> f64 {
        cbrt_eps()
            * self
                .scale
                .get()
                .max(1.4901161193847656e-8 * t.abs().max(1.0))
    }

    /// The central difference of §16.4: `∇g_i · v + ∂g_i/∂t` at `(u, t)`.
    fn dg(&self, i: usize, v: &[T], u: &[T], p: &[f64], t: f64) -> f64 {
        let e = self.eps(t);
        let up: Vec<T> = u
            .iter()
            .zip(v)
            .map(|(&x, &y)| T::from_f64(x.to_f64() + e * y.to_f64()))
            .collect();
        let um: Vec<T> = u
            .iter()
            .zip(v)
            .map(|(&x, &y)| T::from_f64(x.to_f64() - e * y.to_f64()))
            .collect();
        let gp = self.g(&up, p, t + e)[i];
        let gm = self.g(&um, p, t - e)[i];
        (gp - gm) / (2.0 * e)
    }

    /// `α` from `D₋` and `D₊` (§16.3).
    fn alpha(dm: f64, dp: f64) -> f64 {
        let den = dm - dp;
        if den > 0.0 {
            (dm / den).clamp(0.0, 1.0)
        } else if dm <= 0.0 {
            0.0
        } else {
            1.0
        }
    }

    /// `mode` with every sliding surface held on `−1` and none sliding.
    fn base(mode: &Mode) -> Mode {
        let mut m = mode.clone();
        for &i in &mode.sliding {
            m.side[i] = -1;
        }
        m.sliding.clear();
        m
    }

    /// The fields of `mode`'s sliding surfaces at `(u, t)` (§16.5).
    fn slide(&self, mode: &Mode, u: &[T], p: &[f64], t: f64) -> Slide<T> {
        let b0 = Self::base(mode);
        let mut f0 = vec![T::zero(); u.len()];
        self.b.rhs_part(Part::All, &mut f0, u, &self.ext(p, &b0), t);
        let mut each = Vec::new();
        for &i in &mode.sliding {
            let mut bi = b0.clone();
            bi.side[i] = 1;
            let mut fi = vec![T::zero(); u.len()];
            self.b.rhs_part(Part::All, &mut fi, u, &self.ext(p, &bi), t);
            let dm = self.dg(i, &f0, u, p, t);
            let dp = self.dg(i, &fi, u, p, t);
            each.push((i, fi, dm, dp, Self::alpha(dm, dp)));
        }
        Slide { f0, each }
    }

    /// `f` in `mode` (§16.3, §16.5): every surface held on its side, and
    /// on the sliding surfaces `f₀ + Σ α_i (f_i − f₀)`.
    fn eval(&self, mode: &Mode, part: Part, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        if mode.sliding.is_empty() {
            return self.b.rhs_part(part, out, u, &self.ext(p, mode), t);
        }
        let s = self.slide(mode, u, p, t);
        let (f0, fs): (Vec<T>, Vec<(f64, Vec<T>)>) = if part == Part::All {
            (
                s.f0,
                s.each.into_iter().map(|(_, fi, _, _, a)| (a, fi)).collect(),
            )
        } else {
            let b0 = Self::base(mode);
            let mut f0 = vec![T::zero(); u.len()];
            self.b.rhs_part(part, &mut f0, u, &self.ext(p, &b0), t);
            let fs = s
                .each
                .into_iter()
                .map(|(i, _, _, _, a)| {
                    let mut bi = b0.clone();
                    bi.side[i] = 1;
                    let mut fi = vec![T::zero(); u.len()];
                    self.b.rhs_part(part, &mut fi, u, &self.ext(p, &bi), t);
                    (a, fi)
                })
                .collect();
            (f0, fs)
        };
        for (j, o) in out.iter_mut().enumerate() {
            let mut x = f0[j];
            for (a, fi) in &fs {
                x += T::from_f64(*a) * (fi[j] - f0[j]);
            }
            *o = x;
        }
    }

    /// `(D₋, D₊)` of surface `i`, not sliding, at `(u, t)` in `mode`
    /// (§16.4): the rates of `g_i` along the fields with `i` held on each
    /// side.
    fn sides(&self, mode: &Mode, i: usize, u: &[T], p: &[f64], t: f64) -> (f64, f64) {
        let mut fm = vec![T::zero(); u.len()];
        let mut fp = vec![T::zero(); u.len()];
        self.eval(&Self::held(mode, i, -1), Part::All, &mut fm, u, p, t);
        self.eval(&Self::held(mode, i, 1), Part::All, &mut fp, u, p, t);
        (self.dg(i, &fm, u, p, t), self.dg(i, &fp, u, p, t))
    }

    /// `out = f_part(u, p, t)` in the leaf's mode.
    pub fn rhs_part(&self, part: Part, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        let mode = self.mode.borrow().clone();
        self.eval(&mode, part, out, u, p, t)
    }

    /// The Jacobian in the leaf's mode (§16.5): of the held sides; while
    /// sliding, each sliding surface held on the side with the larger
    /// weight.
    pub fn jac_part(&self, part: Part, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        let mode = self.mode.borrow().clone();
        let mut m = Self::base(&mode);
        if !mode.sliding.is_empty() {
            for (i, _, _, _, a) in self.slide(&mode, u, p, t).each {
                m.side[i] = if a >= 0.5 { 1 } else { -1 };
            }
        }
        self.b.jac_part(part, out, u, &self.ext(p, &m), t)
    }

    /// `∂f/∂t` in the leaf's mode (§16.5), for a Rosenbrock leaf, which
    /// never slides: of the held sides.
    pub fn ft(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        let mode = self.mode.borrow().clone();
        self.b.ft(out, u, &self.ext(p, &mode), t)
    }

    /// The monitors of §16.6 at `(u, t)`: per surface, `side · g` (`+∞`
    /// for a sliding surface); then per surface `D₋` and `−D₊` while it
    /// slides (`+∞` otherwise). A monitor that starts a step at or above 0
    /// and ends it below 0 is a crossing.
    pub fn monitors(&self, u: &[T], p: &[f64], t: f64) -> Vec<f64> {
        let mode = self.mode.borrow().clone();
        let n = self.ks.len();
        let g = self.g(u, p, t);
        let mut m: Vec<f64> = (0..n)
            .map(|i| {
                if mode.sliding.contains(&i) {
                    f64::INFINITY
                } else {
                    f64::from(mode.side[i]) * g[i]
                }
            })
            .collect();
        m.resize(3 * n, f64::INFINITY);
        if !mode.sliding.is_empty() {
            for (i, _, dm, dp, _) in self.slide(&mode, u, p, t).each {
                m[n + 2 * i] = dm;
                m[n + 2 * i + 1] = -dp;
            }
        }
        m
    }

    /// The rates `∂g_i/∂t` at `(u, t)` of the leaf's surfaces, for those
    /// whose switching functions read no state (§16.4, D266), computed on
    /// first use into `free` and shared by every decision at that point:
    /// such a `g_i` never reads `u`, so its central difference along any
    /// field `v`, `(g_i(u + εv, t + ε) − g_i(u − εv, t − ε)) / 2ε`, is
    /// `(g_i(u, t + ε) − g_i(u, t − ε)) / 2ε` bit for bit, and `D₋ = D₊`.
    fn free_rate(&self, free: &mut Option<Vec<f64>>, i: usize, u: &[T], p: &[f64], t: f64) -> f64 {
        free.get_or_insert_with(|| {
            let e = self.eps(t);
            let gp = self.g(u, p, t + e);
            let gm = self.g(u, p, t - e);
            gp.iter()
                .zip(&gm)
                .map(|(&a, &b)| (a - b) / (2.0 * e))
                .collect()
        })[i]
    }

    fn uses_free_rate(&self, i: usize) -> bool {
        self.state_free[i] && STATE_FREE_RATES.load(Ordering::Relaxed)
    }

    /// The decision of §16.4 for surface `i`, reached at `(u, t)`; `free`
    /// holds the state-free surfaces' rates at that point once computed.
    #[allow(clippy::too_many_arguments)]
    fn reached(
        &self,
        mode: &Mode,
        i: usize,
        side: i8,
        u: &[T],
        p: &[f64],
        t: f64,
        free: &mut Option<Vec<f64>>,
    ) -> Reached {
        let (dm, dp) = if self.uses_free_rate(i) {
            let d = self.free_rate(free, i, u, p, t);
            (d, d)
        } else {
            self.sides(mode, i, u, p, t)
        };
        if dm > 0.0 && dp < 0.0 {
            Reached::Slide
        } else if dm > 0.0 {
            Reached::Side(1)
        } else if dp < 0.0 {
            Reached::Side(-1)
        } else {
            Reached::Side(side)
        }
    }

    /// Sliding surfaces must be supported by the method and independent of
    /// each other (§16.5). At a crossing only pairs with the newly joined
    /// surface need checking. At startup the whole mode is new.
    fn check_sliding(
        &self,
        mode: &Mode,
        joined: Option<usize>,
        u: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let Some(i) = joined.or_else(|| mode.sliding.first().copied()) else {
            return Ok(());
        };
        if !self.can_slide {
            return Err(format!(
                "both sides of switching surface {} point into it, a sliding mode, which a \
                 Rosenbrock method cannot integrate: it needs the exact Jacobian and time \
                 derivative of the sliding vector field (spec/methods.md §16.5); use an \
                 SDIRK or explicit method",
                self.ks[i] + 1
            ));
        }
        if mode.sliding.len() > 1 {
            let s = self.slide(mode, u, p, t);
            for (j, fj, _, _, _) in &s.each {
                for (k, _, dmk, dpk, _) in &s.each {
                    if j == k || joined.is_some_and(|i| *j != i && *k != i) {
                        continue;
                    }
                    let c = self.dg(*k, fj, u, p, t) - dmk;
                    if c.abs() > COUPLED * (dmk.abs() + dpk.abs()) {
                        return Err(format!(
                            "the sliding modes on switching surfaces {} and {} are coupled: \
                             the switch on one moves the other's switching function, a \
                             sliding mode on two surfaces at once, which is not supported \
                             (spec/methods.md §16.7)",
                            self.ks[*j] + 1,
                            self.ks[*k] + 1
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// The mode at the start of an invocation, at `(u, t)` (§16.3).
    pub fn start(&self, u: &[T], p: &[f64], t: f64) -> Result<(), String> {
        self.start_with(u, p, t, &mut || self.b.hold_inputs(u, p, t))
    }

    /// `prepare` evaluates what the first step's fields hold constant, its
    /// held inputs and frozen sum ([`Bound::freeze`]); it is called only when
    /// a decision evaluates the fields.
    pub(crate) fn start_with(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        prepare: &mut dyn FnMut(),
    ) -> Result<(), String> {
        let g = self.g(u, p, t);
        let at_zero: Vec<usize> = (0..g.len()).filter(|&i| g[i] == 0.0).collect();
        if at_zero.iter().any(|&i| !self.uses_free_rate(i)) {
            prepare();
        }
        let mut mode = Mode {
            side: g
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    if x == 0.0 {
                        self.zero[i]
                    } else if x < 0.0 {
                        -1
                    } else {
                        1
                    }
                })
                .collect(),
            sliding: Vec::new(),
        };
        // Another zero surface can change this one's rates as it adopts its
        // outgoing mode. Validate sliding only once those decisions agree.
        let mut seen = HashSet::new();
        let mut free = None;
        loop {
            let before = mode.clone();
            for &i in &at_zero {
                let r = self.reached(&mode, i, self.zero[i], u, p, t, &mut free);
                mode.decide(i, r);
            }
            if at_zero.len() <= 1 || mode == before {
                break;
            }
            if !seen.insert(before) {
                return Err("the switching modes at the start of the invocation cycle (spec/methods.md §16.3)".into());
            }
        }
        self.check_sliding(&mode, None, u, p, t)?;
        *self.mode.borrow_mut() = mode;
        Ok(())
    }

    /// Whether the monitors `end` cross from `start` (§16.6).
    pub fn crossed(start: &[f64], end: &[f64]) -> bool {
        start.iter().zip(end).any(|(&a, &b)| a >= 0.0 && b < 0.0)
    }

    /// `φ`, the smallest monitor among those that start at or above 0: the
    /// step crosses exactly when it ends below 0 (§16.6).
    pub fn phi(start: &[f64], m: &[f64]) -> f64 {
        start
            .iter()
            .zip(m)
            .filter(|(&a, _)| a >= 0.0)
            .map(|(_, &b)| b)
            .fold(f64::INFINITY, f64::min)
    }

    /// The decisions after a step that crossed (§16.4, §16.6), at its end
    /// `(u, t)`: each sliding surface the trajectory leaves is held on the
    /// side it leaves to; then every surface whose monitor crossed is
    /// decided as a surface reached, in order.
    pub fn after(
        &self,
        start: &[f64],
        end: &[f64],
        u: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let n = self.ks.len();
        let cross = |j: usize| start[j] >= 0.0 && end[j] < 0.0;
        let sliding = self.mode.borrow().sliding.clone();
        for i in sliding {
            let up = cross(n + 2 * i + 1);
            if up || cross(n + 2 * i) {
                let mut mode = self.mode.borrow_mut();
                mode.sliding.retain(|&j| j != i);
                mode.side[i] = if up { 1 } else { -1 };
            }
        }
        let g = self.g(u, p, t);
        let mut free = None;
        for (i, &gi) in g.iter().enumerate() {
            if cross(i) {
                let mut mode = self.mode.borrow_mut();
                let side = if gi > 0.0 {
                    1
                } else if gi < 0.0 {
                    -1
                } else {
                    mode.side[i]
                };
                let r = self.reached(&mode, i, side, u, p, t, &mut free);
                let joined = matches!(r, Reached::Slide);
                mode.decide(i, r);
                if joined {
                    self.check_sliding(&mode, Some(i), u, p, t)?;
                }
            }
        }
        Ok(())
    }
}
