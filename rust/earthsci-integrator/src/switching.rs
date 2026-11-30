//! Switching surfaces of `ifelse` predicates (spec/methods.md §16).
//!
//! Two halves:
//! - the documents ([`discover`], [`with_shifts`], [`switching_document`]):
//!   a plan's right-hand-side document names its switching functions in the
//!   conditions of its `ifelse`s. The runtime finds them when it loads the
//!   plan, rewrites the operator's documents so that a parameter per
//!   surface can hold each comparison on one side (the shift), and builds a
//!   document that evaluates the switching functions themselves;
//! - the leaf ([`Switched`]): an adaptive leaf integrates each smooth piece
//!   with its comparisons held on one side, locates the step on which a
//!   switching function changes sign, decides on the surface whether the
//!   trajectory crosses it or slides along it, and integrates the sliding
//!   (Filippov) vector field while both sides point into the surface.

use crate::leaf::Bound;
use crate::operator::MatrixStorage;
use crate::Scalar;
use earthsci_integrator_solvers::implicit::Part;
use serde_json::{json, Map, Value};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The model component of the variables the runtime adds to a document: the
/// shift parameters `shift_K` and the switching functions `g_K`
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

/// A switching surface `g = a − b = 0` (spec/methods.md §16.1): the
/// operands of the comparison, as they are written in the document.
#[derive(Debug, Clone, PartialEq)]
pub struct Surface {
    pub a: Value,
    pub b: Value,
}

impl Surface {
    /// The key two comparisons with the same operands share.
    pub fn key(&self) -> String {
        key(&self.a, &self.b)
    }
}

fn key(a: &Value, b: &Value) -> String {
    serde_json::to_string(&json!([a, b])).expect("JSON")
}

/// What a document says about its variables: each declared variable's
/// full name (`Model.var`), whether it has a shape, whether it is a
/// parameter; the states (left-hand sides of `D`) and the observeds'
/// definitions.
struct Names<'a> {
    shaped: BTreeMap<String, bool>,
    parameters: BTreeSet<String>,
    states: BTreeSet<String>,
    observed: HashMap<String, &'a Value>,
}

impl<'a> Names<'a> {
    fn new(doc: &'a Value) -> Names<'a> {
        let mut n = Names {
            shaped: BTreeMap::new(),
            parameters: BTreeSet::new(),
            states: BTreeSet::new(),
            observed: HashMap::new(),
        };
        for (mname, m) in doc["models"].as_object().into_iter().flatten() {
            for (v, d) in m["variables"].as_object().into_iter().flatten() {
                let full = format!("{mname}.{v}");
                n.shaped.insert(full.clone(), d.get("shape").is_some());
                if d["type"].as_str() == Some("parameter") {
                    n.parameters.insert(full);
                }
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
        n
    }

    /// Whether `e` is a scalar: a number, `t`, an unshaped variable (an
    /// observed only when its definition is a scalar too), or one of the
    /// scalar operators over scalars. `seen` guards a cycle of observeds.
    fn scalar(&self, e: &Value, seen: &mut Vec<String>) -> bool {
        match e {
            Value::Number(_) => true,
            Value::String(s) if s == "t" => true,
            Value::String(s) => {
                if self.shaped.get(s) != Some(&false) || seen.contains(s) {
                    return false;
                }
                match self.observed.get(s) {
                    None => true,
                    Some(d) => {
                        seen.push(s.clone());
                        let r = self.scalar(d, seen);
                        seen.pop();
                        r
                    }
                }
            }
            Value::Object(m) => {
                let Some(op) = m.get("op").and_then(Value::as_str) else {
                    return false;
                };
                if !SCALAR_OPS.contains(&op) || m.keys().any(|k| k != "op" && k != "args") {
                    return false;
                }
                m["args"]
                    .as_array()
                    .is_some_and(|a| a.iter().all(|x| self.scalar(x, seen)))
            }
            _ => false,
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
}

/// The equations of `doc`, models in code-point order of their names, each
/// model's in document order.
fn equations(doc: &Value) -> Vec<&Value> {
    let mut models: Vec<(&String, &Value)> =
        doc["models"].as_object().into_iter().flatten().collect();
    models.sort_by(|a, b| a.0.cmp(b.0));
    models
        .into_iter()
        .flat_map(|(_, m)| m["equations"].as_array().into_iter().flatten())
        .collect()
}

/// The switching surfaces of a right-hand-side document (spec/methods.md
/// §16.1), in order of first appearance: the comparisons `a < b`, `a <= b`,
/// `a > b`, `a >= b` in the conditions of its `ifelse`s (through `and`,
/// `or` and `not`) whose operands are scalars, at least one of which
/// varies along a trajectory. An `ifelse` inside an array construct
/// (`faq`, `makearray`, ...) or an expression template is left out, as is
/// one whose operands are arrays. `b < a` is the surface of `a < b`.
pub fn discover(doc: &Value) -> Vec<Surface> {
    let names = Names::new(doc);
    let mut out: Vec<Surface> = Vec::new();
    let mut keys: BTreeSet<String> = BTreeSet::new();
    fn conds(c: &Value, names: &Names, out: &mut Vec<Surface>, keys: &mut BTreeSet<String>) {
        let Some(op) = c["op"].as_str() else { return };
        let args = c["args"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
        if COMPARISONS.contains(&op) && args.len() == 2 {
            let (a, b) = (&args[0], &args[1]);
            if names.scalar(a, &mut Vec::new())
                && names.scalar(b, &mut Vec::new())
                && (names.varies(a, &mut Vec::new()) || names.varies(b, &mut Vec::new()))
                && !keys.contains(&key(a, b))
                && !keys.contains(&key(b, a))
            {
                keys.insert(key(a, b));
                out.push(Surface {
                    a: a.clone(),
                    b: b.clone(),
                });
            }
        } else if matches!(op, "and" | "or" | "not") {
            args.iter().for_each(|x| conds(x, names, out, keys));
        }
    }
    fn walk(e: &Value, names: &Names, out: &mut Vec<Surface>, keys: &mut BTreeSet<String>) {
        let Some(op) = e["op"].as_str() else { return };
        if !SCALAR_OPS.contains(&op) {
            return;
        }
        let args = e["args"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
        if op == "ifelse" && args.len() == 3 {
            conds(&args[0], names, out, keys);
            walk(&args[1], names, out, keys);
            walk(&args[2], names, out, keys);
        } else {
            args.iter().for_each(|x| walk(x, names, out, keys));
        }
    }
    for eq in equations(doc) {
        walk(&eq["rhs"], &names, &mut out, &mut keys);
    }
    out
}

/// The name of shift parameter `k` (0-based plan-wide index) as a document
/// reads it.
pub fn shift_name(k: usize) -> String {
    format!("{SWITCHING_MODEL}.shift_{}", k + 1)
}

/// The name of switching function `k`'s field in a switching document.
pub fn function_name(k: usize) -> String {
    format!("{SWITCHING_MODEL}.g_{}", k + 1)
}

/// `doc` with every comparison of a surface in `surfaces` (plan-wide index,
/// surface) given its shift (spec/methods.md §16.2): `a OP b` becomes
/// `a OP (b + shift_K)` and `b OP a` becomes `b OP (a − shift_K)`, wherever
/// it appears in the document's equations, and the shift parameters are
/// declared, at default 0, in [`SWITCHING_MODEL`]. A shift of 0 changes no
/// comparison; `+∞` holds every comparison of the surface on the side
/// `g < 0`, `−∞` on the side `g > 0`. `None` when the document has none of
/// the surfaces' comparisons.
pub fn with_shifts(doc: &Value, surfaces: &[(usize, Surface)]) -> Result<Option<Value>, String> {
    let mut by_key: HashMap<String, (usize, bool)> = HashMap::new();
    for (k, s) in surfaces {
        by_key.insert(key(&s.a, &s.b), (*k, false));
        by_key.insert(key(&s.b, &s.a), (*k, true));
    }
    let mut used: BTreeSet<usize> = BTreeSet::new();
    fn rewrite(e: &mut Value, by_key: &HashMap<String, (usize, bool)>, used: &mut BTreeSet<usize>) {
        match e {
            Value::Array(a) => a.iter_mut().for_each(|x| rewrite(x, by_key, used)),
            Value::Object(m) => {
                let op = m.get("op").and_then(Value::as_str).unwrap_or_default();
                if COMPARISONS.contains(&op) {
                    if let Some(Value::Array(args)) = m.get_mut("args") {
                        if args.len() == 2 {
                            if let Some(&(k, reversed)) = by_key.get(&key(&args[0], &args[1])) {
                                used.insert(k);
                                let second = args[1].take();
                                args[1] = json!({
                                    "op": if reversed { "-" } else { "+" },
                                    "args": [second, shift_name(k)],
                                });
                                return;
                            }
                        }
                    }
                }
                m.values_mut().for_each(|x| rewrite(x, by_key, used));
            }
            _ => {}
        }
    }
    let mut out = doc.clone();
    let models = out["models"]
        .as_object_mut()
        .ok_or("the document has no models")?;
    if models.contains_key(SWITCHING_MODEL) {
        return Err(format!(
            "the document already has a component {SWITCHING_MODEL}"
        ));
    }
    for m in models.values_mut() {
        if let Some(eqs) = m.get_mut("equations") {
            rewrite(eqs, &by_key, &mut used);
        }
    }
    if used.is_empty() {
        return Ok(None);
    }
    let vars: Map<String, Value> = used
        .iter()
        .map(|k| {
            (
                format!("shift_{}", k + 1),
                json!({"type": "parameter", "default": 0.0}),
            )
        })
        .collect();
    models.insert(
        SWITCHING_MODEL.into(),
        json!({"variables": vars, "equations": []}),
    );
    Ok(Some(out))
}

/// The switching document of a right-hand-side document (spec/methods.md
/// §16.2): the document with every state's derivative 0 and, in
/// [`SWITCHING_MODEL`], a state `g_K` per surface whose derivative is
/// `a − b`, so the program's output at `g_K` is the switching function.
/// The observed equations stay, so an operand that reads an observed reads
/// it as the right-hand side does.
pub fn switching_document(doc: &Value, surfaces: &[(usize, Surface)]) -> Result<Value, String> {
    let mut out = doc.clone();
    let models = out["models"]
        .as_object_mut()
        .ok_or("the document has no models")?;
    if models.contains_key(SWITCHING_MODEL) {
        return Err(format!(
            "the document already has a component {SWITCHING_MODEL}"
        ));
    }
    for m in models.values_mut() {
        for eq in m["equations"].as_array_mut().into_iter().flatten() {
            if eq["lhs"]["op"].as_str() == Some("D") {
                eq["rhs"] = json!(0.0);
            }
        }
    }
    let mut vars = Map::new();
    let mut eqs = Vec::new();
    for (k, s) in surfaces {
        let g = format!("g_{}", k + 1);
        vars.insert(g.clone(), json!({"type": "unknown", "default": 0.0}));
        eqs.push(json!({
            "lhs": {"op": "D", "args": [g], "wrt": "t"},
            "rhs": {"op": "-", "args": [s.a, s.b]},
        }));
    }
    models.insert(
        SWITCHING_MODEL.into(),
        json!({"variables": vars, "equations": eqs}),
    );
    Ok(out)
}

/// A leaf's mode (spec/methods.md §16.3): the side each of its surfaces is
/// held on (−1: `g < 0`, +1: `g > 0`) and the surface it slides on, if
/// any.
#[derive(Debug, Clone, PartialEq)]
pub struct Mode {
    pub side: Vec<i8>,
    pub sliding: Option<usize>,
}

/// What a leaf's surface does where the trajectory reaches it.
enum Reached {
    Side(i8),
    Slide,
}

/// The cube root of the machine epsilon, the relative size of the central
/// differences of §16.4.
fn cbrt_eps() -> f64 {
    6.055454452393343e-6
}

/// A leaf's evaluations in its mode (spec/methods.md §16.3–§16.5), over a
/// [`Bound`] leaf: the leaf's surfaces (plan-wide indices, ascending), the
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
        Some(Switched {
            b,
            ks,
            np: n_params + last + 1,
            mode: RefCell::new(Mode {
                side: vec![1; n],
                sliding: None,
            }),
            can_slide,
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

    /// `p` with the shifts of `mode`, `force` overriding one surface's side.
    fn ext(&self, p: &[f64], mode: &Mode) -> Vec<f64> {
        let n = p.len();
        let mut q = Vec::with_capacity(self.np);
        q.extend_from_slice(p);
        q.resize(self.np.max(n), 0.0);
        for (i, &k) in self.ks.iter().enumerate() {
            if mode.sliding != Some(i) {
                q[n + k] = if mode.side[i] < 0 {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
            }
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
        if m.sliding == Some(i) {
            m.sliding = None;
        }
        m
    }

    /// The central difference of §16.4: `∇g_i · v + ∂g_i/∂t` at `(u, t)`.
    /// The step of the central differences of §16.4 at `t`.
    fn eps(&self, t: f64) -> f64 {
        cbrt_eps()
            * self
                .scale
                .get()
                .max(1.4901161193847656e-8 * t.abs().max(1.0))
    }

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

    /// `f` in `mode` (§16.3): every surface held on its side, and on the
    /// sliding surface the Filippov combination of its two sides.
    fn eval(&self, mode: &Mode, part: Part, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        match mode.sliding {
            None => self.b.rhs_part(part, out, u, &self.ext(p, mode), t),
            Some(i) => {
                let (alpha, fm, fp) = self.alpha(mode, i, u, p, t);
                let (fm, fp) = if part == Part::All {
                    (fm, fp)
                } else {
                    let mut a = vec![T::zero(); u.len()];
                    let mut b = vec![T::zero(); u.len()];
                    self.b
                        .rhs_part(part, &mut a, u, &self.ext(p, &Self::held(mode, i, -1)), t);
                    self.b
                        .rhs_part(part, &mut b, u, &self.ext(p, &Self::held(mode, i, 1)), t);
                    (a, b)
                };
                let (wm, wp) = (T::from_f64(1.0 - alpha), T::from_f64(alpha));
                for ((o, &a), &b) in out.iter_mut().zip(&fm).zip(&fp) {
                    *o = wm * a + wp * b;
                }
            }
        }
    }

    /// The weight `α` of the side `g > 0` on sliding surface `i` (§16.5),
    /// and the two sides' fields.
    fn alpha(&self, mode: &Mode, i: usize, u: &[T], p: &[f64], t: f64) -> (f64, Vec<T>, Vec<T>) {
        let (dm, dp, fm, fp) = self.sides(mode, i, u, p, t);
        let den = dm - dp;
        let a = if den > 0.0 {
            (dm / den).clamp(0.0, 1.0)
        } else if dm <= 0.0 {
            0.0
        } else {
            1.0
        };
        (a, fm, fp)
    }

    /// `(D₋, D₊, f₋, f₊)` of surface `i` at `(u, t)` in `mode` (§16.4): the
    /// fields with the surface held on each side and the rate of change of
    /// `g_i` along each.
    fn sides(
        &self,
        mode: &Mode,
        i: usize,
        u: &[T],
        p: &[f64],
        t: f64,
    ) -> (f64, f64, Vec<T>, Vec<T>) {
        let mut fm = vec![T::zero(); u.len()];
        let mut fp = vec![T::zero(); u.len()];
        self.eval(&Self::held(mode, i, -1), Part::All, &mut fm, u, p, t);
        self.eval(&Self::held(mode, i, 1), Part::All, &mut fp, u, p, t);
        let dm = self.dg(i, &fm, u, p, t);
        let dp = self.dg(i, &fp, u, p, t);
        (dm, dp, fm, fp)
    }

    /// `out = f_part(u, p, t)` in the leaf's mode.
    pub fn rhs_part(&self, part: Part, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        let mode = self.mode.borrow().clone();
        self.eval(&mode, part, out, u, p, t)
    }

    /// The Jacobian in the leaf's mode (§16.5): of the held sides; while
    /// sliding, of the side with the larger weight.
    pub fn jac_part(&self, part: Part, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        let mode = self.mode.borrow().clone();
        let m = match mode.sliding {
            None => mode,
            Some(i) => {
                let (a, _, _) = self.alpha(&mode, i, u, p, t);
                Self::held(&mode, i, if a >= 0.5 { 1 } else { -1 })
            }
        };
        self.b.jac_part(part, out, u, &self.ext(p, &m), t)
    }

    /// `∂f/∂t` in the leaf's mode (§16.5), for a Rosenbrock leaf, which
    /// never slides: of the held sides.
    pub fn ft(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        let mode = self.mode.borrow().clone();
        self.b.ft(out, u, &self.ext(p, &mode), t)
    }

    /// The monitors of §16.6 at `(u, t)`: per surface, `side · g` (`+∞` for
    /// the sliding surface), then, while sliding, `D₋` and `−D₊` of the
    /// sliding surface (`+∞` otherwise). A monitor that starts a step at or
    /// above 0 and ends it below 0 is a crossing.
    pub fn monitors(&self, u: &[T], p: &[f64], t: f64) -> Vec<f64> {
        let mode = self.mode.borrow().clone();
        let g = self.g(u, p, t);
        let mut m: Vec<f64> = (0..self.ks.len())
            .map(|i| {
                if mode.sliding == Some(i) {
                    f64::INFINITY
                } else {
                    f64::from(mode.side[i]) * g[i]
                }
            })
            .collect();
        match mode.sliding {
            Some(i) => {
                let (dm, dp, _, _) = self.sides(&mode, i, u, p, t);
                m.push(dm);
                m.push(-dp);
            }
            None => m.extend([f64::INFINITY, f64::INFINITY]),
        }
        m
    }

    /// The decision of §16.4 for surface `i`, reached at `(u, t)`.
    fn reached(&self, mode: &Mode, i: usize, g: f64, u: &[T], p: &[f64], t: f64) -> Reached {
        let (dm, dp, _, _) = self.sides(mode, i, u, p, t);
        if dm > 0.0 && dp < 0.0 {
            Reached::Slide
        } else if dm > 0.0 {
            Reached::Side(1)
        } else if dp < 0.0 {
            Reached::Side(-1)
        } else if g > 0.0 {
            Reached::Side(1)
        } else if g < 0.0 {
            Reached::Side(-1)
        } else {
            Reached::Side(mode.side[i])
        }
    }

    /// Applies a decision to the leaf's mode.
    fn apply(&self, i: usize, r: Reached) -> Result<(), String> {
        let mut mode = self.mode.borrow_mut();
        match r {
            Reached::Side(s) => mode.side[i] = s,
            Reached::Slide => {
                if !self.can_slide {
                    return Err(format!(
                        "both sides of switching surface {} point into it, a sliding mode, which \
                         a Rosenbrock method cannot integrate: it needs the exact Jacobian and \
                         time derivative of the sliding vector field (spec/methods.md §16.5); \
                         use an SDIRK or explicit method",
                        self.ks[i] + 1
                    ));
                }
                if let Some(j) = mode.sliding {
                    if j != i {
                        return Err(format!(
                            "the trajectory slides on two switching surfaces at once ({} and {}), \
                             which is not supported (spec/methods.md §16.7)",
                            self.ks[j] + 1,
                            self.ks[i] + 1
                        ));
                    }
                }
                mode.sliding = Some(i);
            }
        }
        Ok(())
    }

    /// The mode at the start of an invocation, at `(u, t)` (§16.3): each
    /// surface on the side of the sign of its function; a surface on which
    /// the state lies exactly is decided as a surface reached.
    pub fn start(&self, u: &[T], p: &[f64], t: f64) -> Result<(), String> {
        let g = self.g(u, p, t);
        {
            let mut mode = self.mode.borrow_mut();
            mode.sliding = None;
            for (i, &x) in g.iter().enumerate() {
                mode.side[i] = if x < 0.0 { -1 } else { 1 };
            }
        }
        for (i, &x) in g.iter().enumerate() {
            if x == 0.0 {
                let mode = self.mode.borrow().clone();
                let r = self.reached(&mode, i, x, u, p, t);
                self.apply(i, r)?;
            }
        }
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
    /// `(u, t)`: a sliding surface the trajectory leaves is held on the side
    /// it leaves to; every other surface whose monitor crossed is decided
    /// as a surface reached.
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
        let sliding = self.mode.borrow().sliding;
        if let Some(i) = sliding {
            if cross(n + 1) || cross(n) {
                let mut mode = self.mode.borrow_mut();
                mode.sliding = None;
                mode.side[i] = if cross(n + 1) { 1 } else { -1 };
            }
        }
        let g = self.g(u, p, t);
        for (i, &gi) in g.iter().enumerate() {
            if cross(i) {
                let mode = self.mode.borrow().clone();
                let r = self.reached(&mode, i, gi, u, p, t);
                self.apply(i, r)?;
            }
        }
        Ok(())
    }
}
