//! The initial state of a loaded plan's runs with other values of its
//! variables' defaults (D218, spec/operator-interface.md §8.2).
//!
//! What a start computes from the run's values is the `ic` equations. They
//! are one program, compiled once for the loaded plan when a run first gives
//! a value one of them reads, and each start evaluates it. A start the
//! program does not give (an initialization system, a value fixed in the
//! program's build) is a build of the document with the values as its
//! defaults: [`InitialStates::rebuilt`], which is also what a start means.

use crate::passes::Builds;
use crate::planned::{
    baked_parameters, build_native_problem, declared_array_parameters, index_set_sizes,
    initial_state, native_options,
};
use crate::Error;
use earthsci_ast::{ForcingSet, ProblemInput, RhsProgram, RhsWorkspace, RuntimeArrayParameters};
use earthsci_integrator_planner::derived::declaration_mut;
use earthsci_integrator_planner::numeric::Dofs;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// A loaded plan's initial state with other `default`s of its variables
/// (D218): EarthSciAST's initial state of the initial-state document, or
/// in a plan without one of the first operator's right-hand-side document
/// (its defaults and `ic` equations, spec/operator-interface.md §8.2,
/// §8.4.5), with those defaults replaced, as a plan whose documents'
/// defaults were edited would start.
#[derive(Clone)]
pub struct InitialStates {
    /// The document's file, or for a plan held in memory its path relative
    /// to the plan directory.
    path: PathBuf,
    /// The document's text, for a plan held in memory; `None` reads `path`.
    text: Option<Arc<[u8]>>,
    tspan: (f64, f64),
    dofs: Arc<Dofs>,
    /// The plan's own initial state, with the document's defaults.
    u0: Arc<[f64]>,
    /// Why it is refused: an `ic` equation reads data (§8.4.5).
    refused: Option<String>,
    /// The names the `ic` equations read, themselves or through observeds.
    pub(crate) ic_reads: Arc<BTreeSet<String>>,
    /// The document parsed, kept for the starts that build it.
    doc: Arc<OnceLock<Arc<Value>>>,
    /// The document's `ic` equations where a program can hold them, else why
    /// not.
    equations: Arc<OnceLock<Result<InitialEquations, String>>>,
    /// Their program, else why there is none.
    program: Arc<OnceLock<Result<InitialProgram, String>>>,
    /// The plan's builds: the run's pass switches, and the tally the
    /// builds here add to (D249).
    builds: Builds,
}

impl InitialStates {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        path: PathBuf,
        text: Option<Arc<[u8]>>,
        tspan: (f64, f64),
        dofs: &Dofs,
        u0: &[f64],
        ic_reads: &BTreeSet<String>,
        refused: Option<String>,
        builds: &Builds,
    ) -> Self {
        InitialStates {
            path,
            text,
            tspan,
            dofs: Arc::new(dofs.clone()),
            u0: u0.into(),
            refused,
            ic_reads: Arc::new(ic_reads.clone()),
            doc: Arc::default(),
            equations: Arc::default(),
            program: Arc::default(),
            builds: builds.native(),
        }
    }

    /// The initial state in canonical order with each variable `"M.x"` of
    /// `defaults` at the given `default` (a number, or nested arrays with
    /// the first index outermost, as a document writes it). A name the
    /// document declares as no state or parameter, and with no default, is
    /// passed over; a state or parameter with no default takes the one
    /// given (D229).
    pub fn with_defaults(&self, defaults: &Map<String, Value>) -> Result<Vec<f64>, Error> {
        self.check()?;
        // A stateless plan has no initial values to recompute. Its on-disk
        // state document has no RHS for EarthSciAST to compile.
        if self.dofs.n == 0 {
            return Ok(Vec::new());
        }
        if defaults.is_empty() {
            return Ok(self.u0.to_vec());
        }
        match self.evaluated(defaults) {
            Some(Ok(u)) => Ok(u),
            None => self.rebuilt(defaults),
            // A build's own error names the equation.
            Some(Err(e)) => Err(match self.rebuilt(defaults) {
                Err(e) => e,
                Ok(_) => self.config(format!(
                    "the program of the `ic` equations failed ({e}), and a build of the document with the run's values gave a state; the run does not take it"
                )),
            }),
        }
    }

    /// [`with_defaults`](Self::with_defaults) by a build of the document
    /// with those defaults: what the program's values equal, bit for bit.
    pub fn rebuilt(&self, defaults: &Map<String, Value>) -> Result<Vec<f64>, Error> {
        self.check()?;
        if self.dofs.n == 0 {
            return Ok(Vec::new());
        }
        let doc = match self.doc.get() {
            Some(d) => d.clone(),
            None => {
                let d = self.document()?;
                self.doc.get_or_init(|| Arc::new(d)).clone()
            }
        };
        let mut doc = Arc::unwrap_or_clone(doc);
        for (name, value) in defaults {
            if let Some(var) = declaration(&mut doc, name) {
                if var.get("default").is_some()
                    || matches!(
                        var["type"].as_str(),
                        Some("unknown" | "state" | "parameter")
                    )
                {
                    var["default"] = value.clone();
                }
            }
        }
        let prob = build_native_problem(
            "initial state",
            ProblemInput::Json(&doc),
            self.tspan,
            RuntimeArrayParameters::None,
            self.base_path(),
            &self.builds,
        )
        .map_err(|m| self.config(m))?;
        initial_state(&prob, &self.dofs).map_err(|m| self.config(m))
    }

    /// Why every start that gives a value an `ic` equation reads is a build
    /// of the document, or `None` where the `ic` equations' program gives it.
    pub fn no_program(&self) -> Option<&str> {
        if let Some(why) = &self.refused {
            return Some(why);
        }
        match (self.equations(), self.program()) {
            (Err(why), _) | (_, Err(why)) => Some(why),
            _ => None,
        }
    }

    fn config(&self, m: String) -> Error {
        Error::Config(format!("{}: {m}", self.path.display()))
    }

    fn check(&self) -> Result<(), Error> {
        match &self.refused {
            Some(why) => Err(Error::Unimplemented(why.clone())),
            None => Ok(()),
        }
    }

    fn document(&self) -> Result<Value, Error> {
        match &self.text {
            Some(text) => serde_json::from_slice(text),
            None => {
                let text =
                    std::fs::read_to_string(&self.path).map_err(|e| self.config(e.to_string()))?;
                serde_json::from_str(&text)
            }
        }
        .map_err(|e| self.config(e.to_string()))
    }

    /// The directory of the document's references; a plan held in memory has
    /// none.
    fn base_path(&self) -> Option<PathBuf> {
        match self.text {
            Some(_) => None,
            None => self.path.parent().map(Path::to_path_buf),
        }
    }

    fn equations(&self) -> &Result<InitialEquations, String> {
        self.equations.get_or_init(|| {
            let doc = self.document().map_err(|e| e.to_string())?;
            InitialEquations::new(&doc, &self.dofs)
        })
    }

    fn program(&self) -> &Result<InitialProgram, String> {
        self.program.get_or_init(|| {
            let equations = self.equations().as_ref().map_err(String::clone)?;
            let doc = self.document().map_err(|e| e.to_string())?;
            InitialProgram::new(self, doc, equations)
        })
    }

    /// The start with `defaults` from the plan's initial state and, where an
    /// `ic` equation reads one of them, the equations' program; `None` where
    /// only a build gives it.
    fn evaluated(&self, defaults: &Map<String, Value>) -> Option<Result<Vec<f64>, String>> {
        let equations = self.equations().as_ref().ok()?;
        let mut u = self.u0.to_vec();
        let mut read = Vec::new();
        for (name, value) in defaults {
            let state = self.dofs.states.get(name);
            let state = state.filter(|_| !equations.of.contains_key(name));
            let given = state.is_some() || self.ic_reads.contains(name);
            // A value the document cannot take is the build's error.
            let x = match given.then(|| crate::serve::flatten(value)) {
                Some(x) => x.ok()?,
                None => continue,
            };
            if let Some((at, ext)) = state {
                let out = &mut u[*at..*at + ext.iter().product::<usize>()];
                out.copy_from_slice(&sized(&x, out.len())?);
            }
            if self.ic_reads.contains(name) {
                read.push((name.as_str(), x));
            }
        }
        if read.is_empty() && !equations.single {
            return Some(Ok(u));
        }
        let program = self.program().as_ref().ok()?;
        program.evaluate(&read, self.tspan.0, u)
    }
}

/// The `n` elements of a variable given as `x`, one number for all of them or
/// one for each.
fn sized(x: &[f64], n: usize) -> Option<Vec<f64>> {
    match x {
        [x] => Some(vec![*x; n]),
        _ => (x.len() == n).then(|| x.to_vec()),
    }
}

/// The declaration of the variable `name` (`"M.x"`) in `doc`.
fn declaration<'a>(doc: &'a mut Value, name: &str) -> Option<&'a mut Value> {
    let parts: Vec<_> = name.split('.').collect();
    declaration_mut(doc["models"].as_object_mut()?, &parts)
}

/// The `ic` equations of a start's document that a program can hold.
struct InitialEquations {
    /// The right-hand side of each, by its state.
    of: BTreeMap<String, Value>,
    /// Whether the document has values of single precision, which a start
    /// rounds.
    single: bool,
}

impl InitialEquations {
    /// The `ic` equations of `doc`, or why only a build gives its start: one
    /// is of an initialization system (esm-spec §11.4.3), gives some of a
    /// state's cells only, or is of a state with no equation `D(x)`.
    fn new(doc: &Value, dofs: &Dofs) -> Result<Self, String> {
        let sizes = index_set_sizes(doc);
        let mut of = BTreeMap::new();
        let mut derived = BTreeSet::new();
        for eq in models(doc).into_iter().flat_map(equations) {
            let (lhs, rhs) = (&eq["lhs"], &eq["rhs"]);
            let state = lhs["args"][0]
                .as_str()
                .filter(|x| dofs.states.contains_key(*x));
            match (lhs["op"].as_str(), state) {
                (Some("ic"), Some(x)) if !has_ic(rhs) => {
                    if !whole(rhs, &dofs.states[x].1, &sizes) {
                        return Err(format!(
                            "the ic equation of {x} is of no form known to give all its cells"
                        ));
                    }
                    if of.insert(x.to_string(), rhs.clone()).is_some() {
                        return Err(format!("{x} has two ic equations"));
                    }
                }
                (Some("D"), Some(x)) => {
                    derived.insert(x);
                }
                _ if has_ic(eq) => {
                    return Err("the document has an initialization system".into());
                }
                _ => {}
            }
        }
        if let Some(x) = of.keys().find(|x| !derived.contains(x.as_str())) {
            return Err(format!("the document has no equation D({x})"));
        }
        let single = has_single(&doc["domain"])
            || models(doc).into_iter().any(|m| has_single(&m["variables"]));
        Ok(InitialEquations { of, single })
    }
}

/// The models of `doc` and their subsystems.
fn models(doc: &Value) -> Vec<&Value> {
    let mut out: Vec<&Value> = doc["models"]
        .as_object()
        .into_iter()
        .flat_map(Map::values)
        .collect();
    let mut at = 0;
    while let Some(&m) = out.get(at) {
        out.extend(
            m["subsystems"]
                .as_object()
                .into_iter()
                .flat_map(Map::values),
        );
        at += 1;
    }
    out
}

fn equations(model: &Value) -> impl Iterator<Item = &Value> {
    let lists = ["equations", "initialization_equations"];
    lists
        .into_iter()
        .flat_map(|k| model[k].as_array().into_iter().flatten())
}

/// Whether `e` holds the starting value of a state.
fn has_ic(e: &Value) -> bool {
    match e {
        Value::Object(o) => o.get("op").is_some_and(|op| op == "ic") || o.values().any(has_ic),
        Value::Array(a) => a.iter().any(has_ic),
        _ => false,
    }
}

fn has_single(v: &Value) -> bool {
    match v {
        Value::Object(o) => o.values().any(has_single),
        Value::Array(a) => a.iter().any(has_single),
        Value::String(s) => s.eq_ignore_ascii_case("float32"),
        _ => false,
    }
}

/// The operators whose value has every cell their arguments have.
const ELEMENTWISE: &[&str] = &[
    "+", "-", "*", "/", "^", "min", "max", "abs", "sign", "floor", "ceil", "sqrt", "exp", "log",
    "log10", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "==",
    "!=", "<", "<=", ">", ">=", "and", "or", "not", "ifelse",
];

/// Whether `rhs` is of a form known to give every cell of a state of the
/// extents `ext`: a name, a number, an element of an array, a `faq` or a
/// `makearray` over the whole range, and an elementwise operator of these. An
/// `ic` equation leaves the cells it does not give at the state's `default`,
/// where an equation `D(x)` writes zero, so any other form is a build's.
fn whole(rhs: &Value, ext: &[usize], sizes: &BTreeMap<String, usize>) -> bool {
    let args = || rhs["args"].as_array().map_or(&[][..], Vec::as_slice);
    match rhs["op"].as_str() {
        None => rhs.is_string() || rhs.is_number(),
        Some("index") => (args().first()).is_some_and(Value::is_string),
        Some("faq") => {
            let out = rhs["output_idx"].as_array().map_or(&[][..], Vec::as_slice);
            let full = |(i, &n): (&Value, &usize)| {
                let r = &rhs["ranges"][i.as_str().unwrap_or_default()];
                let set = r["from"].as_str().and_then(|s| sizes.get(s));
                set == Some(&n) || *r == json!([1, n]) || *r == json!([1, 1, n])
            };
            rhs["filter"].is_null() && out.len() == ext.len() && out.iter().zip(ext).all(full)
        }
        Some("makearray") => {
            let all: Vec<Value> = ext.iter().map(|n| json!([1, n])).collect();
            rhs["regions"]
                .as_array()
                .is_some_and(|r| r.contains(&Value::Array(all)))
        }
        Some(op) => ELEMENTWISE.contains(&op) && args().iter().all(|a| whole(a, ext, sizes)),
    }
}

/// The `ic` equations as one program: the document with each equation `D(x)`
/// set to the state's `ic` right-hand side, or to zero where it has none (the
/// initial-condition document of spec/plan.md §6.15), so that its value at
/// the start of the run is the initial state they give.
struct InitialProgram {
    prog: RhsProgram,
    /// The scalar parameters at their defaults, and the index of each.
    p: Vec<f64>,
    params: HashMap<String, usize>,
    /// The parameters whose values the build holds.
    fixed: BTreeSet<String>,
    /// The array parameters' slots.
    slots: HashMap<String, usize>,
    /// Per state: its offsets in the program and in canonical order, its
    /// length, and whether an `ic` equation gives it.
    blocks: Vec<(usize, usize, usize, bool)>,
    seeds: (Vec<f64>, Vec<f64>),
    work: Mutex<RhsWorkspace>,
}

impl InitialProgram {
    fn new(
        of: &InitialStates,
        mut doc: Value,
        equations: &InitialEquations,
    ) -> Result<Self, String> {
        let dofs = &of.dofs;
        if let Some(models) = doc["models"].as_object_mut() {
            models
                .values_mut()
                .for_each(|m| start_model(m, dofs, &equations.of));
        }
        let mut arrays = declared_array_parameters(&doc);
        arrays.retain(|n| of.ic_reads.contains(n));
        let (prob, prog) = of.builds.program(
            "initial state",
            ProblemInput::Json(&doc),
            of.tspan,
            native_options(RuntimeArrayParameters::Named(arrays), of.base_path()),
            Some(f64::NAN),
        )?;
        let fixed = baked_parameters(&prob, &prog)?
            .into_iter()
            .map(|b| b.0)
            .collect();
        let p = prog
            .parameter_vector(&HashMap::new())
            .map_err(|e| format!("parameters: {e}"))?;
        let indexed = |(i, name): (usize, &String)| (name.clone(), i);
        let params = prog
            .parameters()
            .iter()
            .map(|s| &s.name)
            .enumerate()
            .map(indexed)
            .collect();
        let slots = prog
            .forcing_slots()
            .iter()
            .map(|s| &s.name)
            .enumerate()
            .map(indexed)
            .collect();
        let mut blocks = Vec::new();
        for (name, (at, ext)) in &dofs.states {
            let own = prog.state_layout().iter().find(|b| &b.name == name);
            let own = own.filter(|b| b.shape == *ext);
            let own = own.ok_or_else(|| format!("the program has no state {name}"))?;
            let len = ext.iter().product();
            blocks.push((own.flat_offset, *at, len, equations.of.contains_key(name)));
        }
        Ok(InitialProgram {
            params,
            slots,
            seeds: prog.default_state(),
            work: Mutex::new(prog.new_workspace()),
            prog,
            p,
            fixed,
            blocks,
        })
    }

    /// The start whose other states `u` holds, with the states the `ic`
    /// equations give at `t` with the values `read`; `None` where a value is
    /// one the program does not take at a call.
    fn evaluate(
        &self,
        read: &[(&str, Vec<f64>)],
        t: f64,
        mut u: Vec<f64>,
    ) -> Option<Result<Vec<f64>, String>> {
        let mut p = self.p.clone();
        let defaults = self.prog.default_forcing();
        let mut bufs: Vec<Arc<[f64]>> = Vec::new();
        for (name, x) in read {
            if let Some(&k) = self.slots.get(*name) {
                let x = sized(x, defaults.buffer(k).len())?;
                if bufs.is_empty() {
                    bufs = (0..self.slots.len())
                        .map(|k| defaults.buffer(k).into())
                        .collect();
                }
                bufs[k] = x.into();
            } else {
                let i = *self.params.get(*name)?;
                let [x] = x[..] else { return None };
                if self.fixed.contains(*name) && p[i].to_bits() != x.to_bits() {
                    return None;
                }
                p[i] = x;
            }
        }
        let run = || -> Result<Vec<f64>, String> {
            let forcing = match bufs.is_empty() {
                true => defaults,
                false => ForcingSet::new(&self.prog, bufs).map_err(|e| e.to_string())?,
            };
            let (seed, aux) = &self.seeds;
            let mut v = vec![0.0; seed.len()];
            let mut work = self.work.lock().unwrap_or_else(|e| e.into_inner());
            self.prog
                .eval_into(seed, aux, &p, t, &forcing, &mut v, &mut work)
                .map_err(|e| e.to_string())?;
            for &(own, at, len, given) in &self.blocks {
                if !given {
                    v[own..own + len].copy_from_slice(&u[at..at + len]);
                }
            }
            self.prog.round_state(&mut v).map_err(|e| e.to_string())?;
            for &(own, at, len, _) in &self.blocks {
                u[at..at + len].copy_from_slice(&v[own..own + len]);
            }
            Ok(u)
        };
        Some(run())
    }
}

/// Sets each equation `D(x)` of `model` and its subsystems to `x`'s right-hand
/// side in `ics`, or to zero, and takes the `ic` equations out.
fn start_model(model: &mut Value, dofs: &Dofs, ics: &BTreeMap<String, Value>) {
    if let Some(eqs) = model["equations"].as_array_mut() {
        eqs.retain(|e| e["lhs"]["op"] != "ic");
        for e in eqs.iter_mut().filter(|e| e["lhs"]["op"] == "D") {
            let x = e["lhs"]["args"][0].as_str().unwrap_or_default();
            let zero = || match dofs.states.get(x) {
                Some((_, ext)) if !ext.is_empty() => {
                    let all: Vec<Value> = ext.iter().map(|n| json!([1, n])).collect();
                    json!({"op": "makearray", "args": [], "regions": [all], "values": [0.0]})
                }
                _ => json!(0.0),
            };
            let rhs = ics.get(x).cloned().unwrap_or_else(zero);
            e["rhs"] = rhs;
        }
    }
    if let Some(subs) = model.get_mut("subsystems").and_then(Value::as_object_mut) {
        subs.values_mut().for_each(|m| start_model(m, dofs, ics));
    }
}
