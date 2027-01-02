//! The planner's pipeline (spec/plan.md §4 "Order of refusals").
//!
//! [`plan`] runs §4, passes 1–8 and the resolutions of §7 and returns a
//! [`Planned`], whose [`Planned::write`] writes the plan directory:
//! `plan.json`, `derived/*.esm` and `plan.report.json` (§1).

use crate::astdiff;
use crate::axes::{self, Axes};
use crate::derived;
use crate::error::{codes, refuse, PlanError, Result};
use crate::locality::{self, BandEntry, BandSource, BandSourceError, Class, Locality};
use crate::model::{self, ModelInfo};
use crate::numeric::{self, Dofs, Program, Sample, Sparse};
use crate::operators::{self, Operator};
use crate::runconfig::{self, RunConfig};
use crate::schedule::{self, CheckContext, Kind, Node};
use crate::settings;
use crate::strategy::{self, LeafFacts, LeafStrategy, Stiffness, StiffnessSource};
use crate::structure::{self, Structure};
use crate::sumcheck;
use crate::terms::{self, Term};
use crate::time::{self, Interval};
use crate::validation;
use earthsci_ast::TermOrigin;
use earthsci_integrator_solvers::tableau::Family;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read};
use std::path::Path;

/// Whether the run config's `adjoint.wrt` names a parameter: an entry with
/// the prefix `params:` or `fields:` (§6.6, M4).
pub fn wrt_names_parameters(rc: &RunConfig) -> bool {
    rc.at("/adjoint/wrt")
        .and_then(Value::as_array)
        .is_some_and(|ws| {
            ws.iter()
                .filter_map(Value::as_str)
                .any(|w| w.starts_with("params:") || w.starts_with("fields:"))
        })
}

/// What the caller may give besides the run config.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// The caller's run interval, in the run config's `time` form
    /// (spec/run-config.md §1.1); it overrides every other source.
    pub time: Option<Value>,
    /// Which of pass 8's checks run (spec/plan.md §8.1, D188).
    pub validate: Validate,
}

/// Which of pass 8's checks the planner runs (spec/plan.md §8.1, D188).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Validate {
    /// The structural checks, `rhs_sum` and `non_empty`: production
    /// planning.
    #[default]
    Structural,
    /// `validate: "full"`: the structural checks and `band_model`, the band
    /// Jacobian against central finite differences of the right-hand side
    /// (§8.2), a debugging aid. Its outcome goes to `plan.report.json`; the
    /// plan is the same.
    Full,
}

impl Validate {
    /// `"structural"` or `"full"`, the option's spelling.
    pub fn parse(s: &str) -> Option<Validate> {
        match s {
            "structural" => Some(Validate::Structural),
            "full" => Some(Validate::Full),
            _ => None,
        }
    }
}

/// The path of the state document (§6.11, D226) in a plan directory.
pub const STATE_DOCUMENT: &str = "derived/state.esm";

/// The document a run's initial state is built from (§6.16), relative to
/// the plan directory.
pub const INITIAL_STATE_DOCUMENT: &str = "derived/initial-state.esm";

/// An operator's derived documents (§6), as written.
#[derive(Debug, Clone)]
pub struct Documents {
    /// `<op>.rhs.esm`'s bytes.
    pub rhs: Vec<u8>,
    /// The Jacobian document's bytes, when the schedule requires one.
    pub jacobian: Option<Vec<u8>>,
    pub jacobian_kind: &'static str,
    /// `<op>.time_derivative.esm`'s bytes, when §6.7 emits one.
    pub time_derivative: Option<Vec<u8>>,
    /// The first document's kind: `rhs`, or `residual` for an algebraic
    /// operator (§6.4).
    pub rhs_kind: &'static str,
    /// An algebraic operator's frozen documents (§6.5): (kind, bytes).
    pub extra: Vec<(&'static str, Vec<u8>)>,
}

impl Documents {
    /// Each document by kind, in the order they are written.
    pub fn kinds(&self) -> Vec<(&'static str, &Vec<u8>)> {
        let mut out = vec![(self.rhs_kind, &self.rhs)];
        if let Some(j) = &self.jacobian {
            out.push((self.jacobian_kind, j));
        }
        if let Some(t) = &self.time_derivative {
            out.push(("time_derivative", t));
        }
        out.extend(self.extra.iter().map(|(k, b)| (*k, b)));
        out
    }
}

/// An operator's Jacobian and time-derivative documents before §6.12
/// rewrote them ([`Planned::unkept`]).
pub type Unkept = (Option<Vec<u8>>, Option<Vec<u8>>);

/// Everything the planner computes for a run config.
#[derive(Debug, Clone)]
pub struct Planned {
    /// Each operator's held observeds (§5.4.1, D165), for those that have
    /// some, in code-point order.
    pub held: BTreeMap<String, Vec<String>>,
    /// A split_explicit node's fast operator's lagged observeds (D177): its
    /// held observeds that the node's `lag` names, in code-point order.
    pub lagged: BTreeMap<String, Vec<String>>,
    /// Its carried observeds (D177): its held observeds that the node's
    /// `carry` names, in code-point order.
    pub carried: BTreeMap<String, Vec<String>>,
    /// A split_explicit node's scalar operator's averaged observeds (D178):
    /// its held observeds, which the node's `average` names, in code-point
    /// order.
    pub averaged: BTreeMap<String, Vec<String>>,
    /// Its observeds taken at the step's start state (D181): its held
    /// observeds that the node's `step_start` names, in code-point order.
    pub step_start: BTreeMap<String, Vec<String>>,
    /// A picard operator's frozen Jacobian band list (§6.5), by operator.
    pub frozen_bands: BTreeMap<String, Vec<Value>>,
    /// An algebraic operator's parameter products' inputs and outputs
    /// (§6.6, D127), by operator and kind (`vjp`, `frozen_vjp`).
    pub products: BTreeMap<String, Map<String, Value>>,
    pub run_config: RunConfig,
    pub model: ModelInfo,
    pub axes: Axes,
    pub interval: Interval,
    /// Pass 1's terms, in term order.
    pub terms: Vec<Term>,
    /// Pass 2's class and radius of each term, in term order.
    pub term_localities: Vec<Locality>,
    /// The operators whose documents are written once for several states
    /// (§7.8), by name; their `writes` are those states.
    pub applied: BTreeMap<String, earthsci_ast::AppliedOperators>,
    /// Those of an operator's `held` that no state of its `applied` changes.
    pub held_once: BTreeMap<String, Vec<String>>,
    /// The operators by name (passes 1–3).
    pub operators: BTreeMap<String, Operator>,
    /// The map operators' plan entries (§5.1.5, D132).
    pub maps: BTreeMap<String, Value>,
    /// The mapped algebraic operators' plan entries (§5.9.8, D200); they
    /// are not in `operators`.
    pub mapped: BTreeMap<String, Value>,
    /// The map and limit documents (§6.8, D132), and the state document
    /// (§6.11, D226), whose operator is empty: (path, kind, operator, bytes).
    pub observed_docs: Vec<(String, &'static str, String, Vec<u8>)>,
    /// Pass 4: each operator's structure.
    pub structures: BTreeMap<String, Structure>,
    /// The schedule tree (ids assigned, checks passed).
    pub schedule: Node,
    /// §7.3.
    pub step: Value,
    pub output: Option<crate::output::Output>,
    /// §7.3 "Restart" (D198): the resolved restart store, times and start.
    pub restart: Option<crate::output::Restart>,
    /// §7.4.
    pub partition: Value,
    /// §7.5.
    pub precision: Value,
    /// §7.6: present exactly when the run config has `adjoint`.
    pub checkpoint_schedule: Option<Value>,
    /// `gradient_output` (§7.6, D286), when the run config has
    /// `adjoint.output`.
    pub gradient_output: Option<Value>,
    /// `initial_condition` (§6.15, D287), when an `ic` equation reads
    /// something of `adjoint.wrt`.
    pub initial_condition: Option<Value>,
    /// §7.7.
    pub inputs: Value,
    /// §5.5.4: each leaf's reference step, by node id.
    pub reference_steps: BTreeMap<String, f64>,
    /// §5.5.2: every operator's stiffness.
    pub stiffness: BTreeMap<String, Stiffness>,
    /// What §5.5.3 reads from structure and stiffness.
    pub facts: StructureFacts,
    /// The resolved schedule (§7.1, §5.5.3).
    pub resolved_schedule: Value,
    /// Pass 6: each operator's documents.
    pub documents: BTreeMap<String, Documents>,
    /// Pass 8: the checks that ran, in the plan's order (§8.1).
    pub validation: Vec<Value>,
    /// §6.12 (D250): the kept observeds, in code-point order, when the
    /// pass kept some; their document is among `observed_docs`.
    pub kept: Option<Vec<String>>,
    /// §6.14 (D262): the handed-on observeds' spans, when the pass handed
    /// some on; their documents are among `observed_docs`.
    pub handed: Option<Vec<Value>>,
    /// Each operator's Jacobian and time-derivative documents as §6.2 and
    /// §6.7 write them, when §6.12 rewrote them to read the kept document
    /// (D267): [`Planned::band_jacobian_at`] and
    /// [`Planned::time_derivative_at`] evaluate these, which need no kept
    /// values.
    pub unkept: BTreeMap<String, Unkept>,
    /// The children of the root sequence before which the other side of a
    /// recorded lift runs (§7.8).
    pub cuts: Vec<usize>,
    /// §7.8: the plan of the components that are not lifted, when they have
    /// states.
    pub host: Option<HostPlan>,
    /// `plan.report.json` (§1): what differs between implementations.
    pub report: Value,
}

/// Facts from structure and stiffness that resolving the schedule needs.
#[derive(Debug, Clone, Default)]
pub struct StructureFacts {
    /// Each operator's `structure.block.vars`, or `None` when it has no
    /// `structure.block`.
    pub block_vars: BTreeMap<String, Option<Vec<String>>>,
    /// Each operator's `structure.block.cell_axes` (a `cell_block` block,
    /// D179), or `None` when it has none.
    pub cell_axes: BTreeMap<String, Option<Vec<String>>>,
}

/// A block's `cell_axes` (a `cell_block` block, D179), `None` for a
/// `block_diagonal` one.
fn block_cell_axes(b: &crate::structure::Block) -> Option<Vec<String>> {
    b.json.get("cell_axes")?.as_array().map(|a| {
        a.iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect()
    })
}

/// The numbers passes 5 and 8 evaluate, built on first use.
struct Numbers<'a> {
    info: &'a ModelInfo,
    interval: Interval,
    dofs: Dofs,
    names: Vec<String>,
    /// Each operator's right-hand-side document, by operator name.
    rhs_docs: &'a BTreeMap<String, Value>,
    /// The run config's `sampling_scale` (§5.5.1, D152), by state.
    scales: BTreeMap<String, f64>,
    /// `u_0` (§4), from the first right-hand-side document built: every one
    /// builds the same, which [`Numbers::rhs`] checks.
    u0: Option<Vec<f64>>,
    /// The sampling base and the sampled states (§5.5.1).
    states: Option<(Vec<f64>, Vec<Sample>)>,
    /// Each operator's right-hand-side program, built on first use.
    rhs: BTreeMap<String, Program>,
    /// Per operator: its band pattern, rows and band Jacobians.
    ops: BTreeMap<String, OperatorNumbers>,
    /// Each held operator's held-values document and held observeds
    /// (§5.4.1, §6.9).
    held_docs: BTreeMap<String, (Value, Vec<String>)>,
}

struct OperatorNumbers {
    pattern: Sparse,
    /// Whether each DOF is a row of the operator's `writes`.
    rows: Vec<bool>,
    /// The band Jacobian at each sampled state.
    jb: Vec<Sparse>,
    /// A held operator (§5.4.1): its held values at each sampled state,
    /// and its held states' offsets in its right-hand-side program.
    held: Vec<Vec<Vec<f64>>>,
    rhs_held: Vec<usize>,
}

fn internal(m: impl std::fmt::Display) -> PlanError {
    PlanError::Internal(m.to_string())
}

/// `band_model_failed` against the term `t`, with its own document's
/// message `m` (§5.2.2): pass 2's refusal and pass 4's both.
fn term_failed(t: &Term, m: &str) -> PlanError {
    refuse(
        codes::BAND_MODEL_FAILED,
        "/model",
        format!(
            "term ({}, {}, {}): {m}",
            t.variable, t.contribution, t.summand
        ),
    )
}

/// Turns a band source's failure into the plan's error: a term's failure
/// is `band_model_failed` against it, `other` when it names no term.
fn band_source_error(
    e: BandSourceError,
    terms: &[&Term],
    other: impl FnOnce(String) -> PlanError,
) -> PlanError {
    match e {
        BandSourceError::Internal(m) => PlanError::Internal(m),
        BandSourceError::Failed(f) => match terms.get(f.term) {
            Some(t) => term_failed(t, &f.message),
            None => other(f.message),
        },
    }
}

impl<'a> Numbers<'a> {
    fn new(
        info: &'a ModelInfo,
        interval: Interval,
        rhs_docs: &'a BTreeMap<String, Value>,
        scales: BTreeMap<String, f64>,
    ) -> Self {
        let dofs = Dofs::new(info);
        let names = dofs.element_names();
        Numbers {
            info,
            interval,
            dofs,
            names,
            rhs_docs,
            scales,
            u0: None,
            states: None,
            rhs: BTreeMap::new(),
            ops: BTreeMap::new(),
            held_docs: BTreeMap::new(),
        }
    }

    fn tspan(&self) -> (f64, f64) {
        (self.interval.start, self.interval.end)
    }

    /// Builds the operator's right-hand-side program on first use. Its
    /// initial state must be the one every other right-hand-side document
    /// builds, bit for bit (§4, §6.1.2); a difference is an internal
    /// planner error. The first one built sets `u_0`: with that check,
    /// which one is first does not matter.
    fn rhs(&mut self, name: &str) -> Result<()> {
        if self.rhs.contains_key(name) {
            return Ok(());
        }
        let doc = self
            .rhs_docs
            .get(name)
            .ok_or_else(|| internal(format!("no right-hand-side document for {name}")))?;
        let (prog, u0) = Program::with_initial_state(self.info, doc, self.tspan(), &self.dofs)
            .map_err(internal)?;
        match &self.u0 {
            None => self.u0 = Some(u0),
            Some(want) => {
                if let Some(n) = (0..u0.len()).find(|&n| u0[n].to_bits() != want[n].to_bits()) {
                    return Err(internal(format!(
                        "operator {name}'s right-hand-side document builds an initial state other than the other operators': {} is {:e}, not {:e} (spec/plan.md §4, §6.1.2)",
                        self.names[n], u0[n], want[n]
                    )));
                }
            }
        }
        self.rhs.insert(name.to_string(), prog);
        Ok(())
    }

    /// The sampling base and the sampled states of §5.5.1, around `u_0`
    /// (§4): the initial state of the first operator's right-hand-side
    /// document in code-point order. The flattened model is never built
    /// (D91).
    fn states(&mut self) -> Result<&(Vec<f64>, Vec<Sample>)> {
        if self.states.is_none() {
            if self.u0.is_none() {
                let first = self.rhs_docs.keys().next().cloned().ok_or_else(|| {
                    internal("the initial state is taken from an operator's right-hand-side document, and the plan has no operator (spec/plan.md §4)")
                })?;
                self.rhs(&first)?;
            }
            let u0 = self.u0.as_ref().expect("set above");
            // D152: the run config's per-state sampling scales.
            let base = numeric::scaled_sampling_base(u0, &self.dofs, &self.scales);
            let samples = numeric::sampled_states_around(
                self.info,
                &base,
                self.interval.start,
                self.interval.end,
            )
            .map_err(internal)?;
            for sample in &samples {
                if let Some(i) = sample.u.iter().position(|x| !x.is_finite()) {
                    return Err(refuse(
                        codes::VALIDATION_BAND_MODEL_FAILED,
                        "/model",
                        format!(
                            "sampled state {} at t = {} is non-finite ({})",
                            self.names[i], sample.t, sample.u[i]
                        ),
                    ));
                }
            }
            self.states = Some((base, samples));
        }
        Ok(self.states.as_ref().expect("set above"))
    }

    /// The operator's numbers: `jacobian` is its Jacobian document. Its
    /// right-hand-side program is built here too ([`Numbers::rhs`]).
    fn op(
        &mut self,
        name: &str,
        op: &Operator,
        st: &Structure,
        jacobian: &Value,
    ) -> Result<&OperatorNumbers> {
        if !self.ops.contains_key(name) {
            self.states()?;
            self.rhs(name)?;
            let samples = &self.states.as_ref().expect("set above").1;
            let tspan = self.tspan();
            let jac_prog = Program::new(jacobian, tspan, &self.dofs).map_err(internal)?;
            let pattern = numeric::pattern(&self.dofs, st.jacobian_bands(), &st.operators)
                .map_err(internal)?;
            let owners = self.dofs.owners();
            let rows = owners
                .iter()
                .map(|s| op.writes.iter().any(|w| w == s))
                .collect();
            // §5.4.1: a held operator's held values at each sampled state,
            // from its held-values document, set in its documents' held
            // states.
            let (held, jac_held, rhs_held) = match self.held_docs.get(name) {
                None => (vec![Vec::new(); samples.len()], Vec::new(), Vec::new()),
                Some((doc, names)) => {
                    let h = numeric::Held::new(doc, tspan, &self.dofs, names.clone())
                        .map_err(internal)?;
                    let vals = samples
                        .iter()
                        .map(|s| h.values(&s.u, s.t, &s.forcing))
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .map_err(internal)?;
                    let jo = h.offsets_in(&jac_prog).map_err(|e| {
                        internal(format!("operator {name}'s Jacobian document: {e}"))
                    })?;
                    let ro = h.offsets_in(&self.rhs[name]).map_err(|e| {
                        internal(format!("operator {name}'s right-hand-side document: {e}"))
                    })?;
                    (vals, jo, ro)
                }
            };
            let jb = samples
                .iter()
                .zip(&held)
                .map(|(s, hv)| {
                    numeric::band_jacobian(
                        &jac_prog,
                        &self.dofs,
                        st.jacobian_bands(),
                        &st.operators,
                        &s.u,
                        s.t,
                        &s.forcing,
                        &numeric::held_extra(&jac_held, hv),
                    )
                })
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(internal)?;
            self.ops.insert(
                name.to_string(),
                OperatorNumbers {
                    pattern,
                    rows,
                    jb,
                    held,
                    rhs_held,
                },
            );
        }
        Ok(&self.ops[name])
    }
}

/// `ESI_PLAN_TRACE=1`: the planner prints each pass's elapsed time and
/// resident memory to stderr (diagnostics only; no output changes).
fn trace(what: &str) {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Option<Instant>> = OnceLock::new();
    let start = START.get_or_init(|| std::env::var_os("ESI_PLAN_TRACE").map(|_| Instant::now()));
    if let Some(t0) = start {
        let rss_mb = std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| {
                s.split_whitespace()
                    .nth(1)
                    .and_then(|x| x.parse::<f64>().ok())
            })
            .map_or(f64::NAN, |pages| pages * 4096.0 / 1e6);
        eprintln!(
            "[plan {:8.1} s {:8.0} MB] {what}",
            t0.elapsed().as_secs_f64(),
            rss_mb
        );
    }
}

/// Plans the run config at `path`. `bands` gives each term's band list
/// (§5.2.2); [`astdiff::AstDiffBands`] is EarthSciASTDiff's.
pub fn plan(path: &Path, options: &Options, bands: &dyn BandSource) -> Result<Planned> {
    // §4 steps 1–7.
    trace("start");
    let rc = runconfig::read(path)?;
    let info = model::read(&rc)?;
    plan_read(rc, info, options, bands)
}

/// Plans the run config at `path` and writes its plan directory `out`, as
/// [`plan`] with [`astdiff::AstDiffBands`] then [`Planned::write`] do.
/// Uses the cache in `cache_dir`, or `ESI_PLAN_CACHE` when none is given.
/// An empty path disables the cache (spec/plan.md §11, D195).
#[cfg(not(target_arch = "wasm32"))]
pub fn plan_into(
    path: &Path,
    out: &Path,
    options: &Options,
    cache_dir: Option<&Path>,
) -> Result<crate::cache::CacheUse> {
    use crate::cache::{self, CacheUse};
    trace("start");
    let rc = runconfig::read(path)?;
    let bands = &astdiff::AstDiffBands;
    let Some(dir) = cache::directory(cache_dir) else {
        let info = model::read(&rc)?;
        plan_read(rc, info, options, bands)?.write(out)?;
        return Ok(CacheUse::Off);
    };
    let (snapshot, key) = match cache::snapshot(&rc, options).and_then(|s| s.key().map(|k| (s, k)))
    {
        Ok(entry) => entry,
        Err(reason) => {
            let info = model::read(&rc)?;
            plan_read(rc, info, options, bands)?.write(out)?;
            return Ok(CacheUse::Uncacheable { reason });
        }
    };
    trace("cache key");
    if let Some(files) = cache::lookup(&dir, &key, &snapshot.manifest) {
        write_files(out, files)?;
        trace("written from the cache");
        return Ok(CacheUse::Hit { key });
    }
    let info = model::read(&rc)?;
    let planned = plan_read(rc, info, options, bands)?;
    let checked = planned.inputs["model"]["sha256"].as_str() == Some(snapshot.model_hash.as_str())
        && cache::snapshot(&planned.run_config, options).is_ok_and(|after| after == snapshot);
    let files = planned.files()?;
    drop(planned);
    write_files(out, files.clone())?;
    let store_error = if checked {
        cache::store(&dir, &key, &snapshot.manifest, &files)
            .err()
            .map(|e| format!("{}: {e}", dir.display()))
    } else {
        Some("planner inputs changed or could not be checked after planning".into())
    };
    Ok(CacheUse::Miss { key, store_error })
}

/// [`plan`] of a run config and its model held in memory: needs no
/// filesystem, so it serves wasm32. The run config is read as if it were
/// the file `run_config_name` (say `decay.run.json`) in the directory `/`,
/// so its `model` is placed beside it, the plan's `inputs` name it, and a
/// model's `solver.external` naming it matches. A model that refers to
/// other files cannot be planned this way. Write the result with
/// [`Planned::files`].
pub fn plan_in_memory(
    run_config_name: &str,
    run_config: &[u8],
    model: &[u8],
    options: &Options,
    bands: &dyn BandSource,
) -> Result<Planned> {
    trace("start");
    let name = Path::new(run_config_name);
    if run_config_name.is_empty()
        || name.is_absolute()
        || name.components().count() != 1
        || name.file_name().is_none()
    {
        return Err(refuse(
            codes::RUN_CONFIG_INVALID,
            "",
            format!("the run config's name {run_config_name:?} is not a file name"),
        ));
    }
    let rc = runconfig::from_bytes(&Path::new("/").join(name), run_config.to_vec())?;
    let info = model::read_bytes(&rc, model.to_vec())?;
    plan_read(rc, info, options, bands)
}

/// The plan of the components that are not lifted, beside a recorded lift
/// (spec/plan.md §7.8).
#[derive(Debug, Clone)]
pub struct HostPlan {
    pub plan: Box<Planned>,
    /// The order in which the host and the cells run.
    pub pieces: Vec<crate::sides::Piece>,
    /// The entry `following`: the values of the cells that follow the host's
    /// state, and the steps that evaluate them.
    pub following: Option<Value>,
}

/// §4 from step 8, once the run config and the model are read. Beside a
/// recorded lift with states on both sides, the cell and the rest of the
/// model are planned each on its own (spec/plan.md §7.8).
fn plan_read(
    rc: RunConfig,
    mut info: ModelInfo,
    options: &Options,
    bands: &dyn BandSource,
) -> Result<Planned> {
    use crate::sides::{Piece, Side};
    let Some(mut lift) = info.lift.clone().filter(|l| l.has_host()) else {
        return plan_side(rc, info, options, bands, Vec::new(), BTreeSet::new());
    };
    lift.check_names(&rc)?;
    let operators = rc.at("/operators").and_then(Value::as_object);
    let operators = operators.into_iter().flatten();
    let set = crate::kept::set_parameters(
        &lift.host,
        &rc.value,
        &Value::Null,
        &operators.map(|(n, e)| (n.clone(), e.clone())).collect(),
    );
    let follows = lift.follows(&info, &set)?;
    std::sync::Arc::make_mut(&mut lift).host.following = follows.outputs.keys().cloned().collect();
    let owners = |model: &ModelInfo| -> BTreeSet<String> {
        let flat = &model.flat;
        let names = flat
            .state_variables
            .keys()
            .chain(flat.observed_variables.keys());
        let names = names.chain(flat.parameters.keys());
        let owner = names.filter_map(|n| n.split('.').next().map(str::to_string));
        owner.collect()
    };
    let cell: BTreeSet<String> = lift.components.iter().cloned().collect();
    let host = owners(&lift.host).difference(&cell).cloned().collect();
    let components = BTreeMap::from([(Side::Host, host), (Side::Cell(0), cell)]);
    let axes: BTreeSet<String> = lift.axes.iter().map(|(a, _)| a.clone()).collect();
    // Each side's model has the inline components of its own.
    let own = |side: Side| {
        let components = &components[&side];
        move |c: &String| components.contains(c.split('.').next().unwrap_or(c))
    };
    info.inline.retain(own(Side::Cell(0)));
    let lift_mut = std::sync::Arc::make_mut(&mut lift);
    lift_mut.host.inline.retain(own(Side::Host));
    let mut terms = crate::sides::Terms::new();
    for (side, model) in [(Side::Host, &lift.host), (Side::Cell(0), &info)] {
        let of = terms::terms(model)?.into_iter().map(|t| match t.owner {
            Some(owner) => BTreeSet::from([owner]),
            None => {
                let names = terms::owner_names(model, &t.names);
                let read = terms::read_components(&t.variable, &names, &model.inline);
                read.into_iter().map(str::to_string).collect()
            }
        });
        terms.insert(side, of.collect());
    }
    let mut split = crate::sides::split(&rc, &components, &terms, &[axes])?;
    for (side, component, operator) in &split.given_up {
        let model = if *side == Side::Host {
            &lift.host
        } else {
            &info
        };
        check_given_up(&split.configs[side], model, component, operator)?;
    }
    let mut config = |side| split.configs.remove(&side).expect("a config per side");
    let (cell_config, mut host_config) = (config(Side::Cell(0)), config(Side::Host));
    crate::sides::split_applied(
        &mut host_config,
        &lift.host.applied,
        &lift.owners_of_other_terms(),
    );
    let cuts = |of| -> Vec<usize> {
        let start = |p: &Piece| match p {
            Piece::Children { side, range } if *side == of => Some(range.start),
            _ => None,
        };
        split
            .pieces
            .iter()
            .filter_map(start)
            .filter(|c| *c > 0)
            .collect()
    };
    let sources = |side| {
        split
            .pieces
            .iter()
            .filter_map(|piece| match piece {
                Piece::Map(m) if m.from == side => Some(m.map.values()),
                _ => None,
            })
            .flatten()
            .cloned()
            .collect()
    };
    let mut host = plan_side(
        host_config,
        lift.host.clone(),
        options,
        bands,
        cuts(Side::Host),
        sources(Side::Host),
    )?;
    lift.check_set(&crate::kept::set_parameters(
        &host.model,
        &host.run_config.value,
        &host.resolved_schedule,
        &host.maps,
    ))?;
    // The host's plan lists the data that only an input of the cells reads
    // too (§7.8), so that a run supplies it.
    let handed = lift.data_handed_on()?;
    schedule::crossing_refresh_hit(&rc, &host.model, &handed)?;
    host.model.used.extend(handed);
    // The documents the host evaluates for the cells declare the data its
    // `ic` equations read, which its plan has found (§4.1, §6.3).
    std::sync::Arc::make_mut(&mut lift).host.used = host.model.used.clone();
    info.lift = Some(lift.clone());
    let mut planned = plan_side(
        cell_config,
        info,
        options,
        bands,
        cuts(Side::Cell(0)),
        sources(Side::Cell(0)),
    )?;
    for piece in &split.pieces {
        let Piece::Map(crossing) = piece else {
            continue;
        };
        let document = lift.crossing_document(crossing, &planned.model)?;
        let side = if crossing.from == Side::Host {
            &mut host
        } else {
            &mut planned
        };
        let path = crossing.document();
        // A map may be a node of the root more than once.
        if side.observed_docs.iter().all(|(p, ..)| *p != path) {
            side.observed_docs.push((
                path,
                crate::sides::CROSSING_KIND,
                String::new(),
                derived::to_bytes(&document),
            ));
        }
    }
    let mut held = planned.held_inputs(&lift);
    held.extend(follows.steady.iter().cloned());
    std::sync::Arc::make_mut(&mut lift).hold(held, &follows)?;
    planned.model.lift = Some(lift.clone());
    if let Some(doc) = lift.inputs_document(&planned.model) {
        // The host evaluates it, at its own state.
        host.observed_docs.push((
            crate::lift::INPUTS_DOCUMENT.to_string(),
            "lift_inputs",
            String::new(),
            derived::to_bytes(&doc),
        ));
    }
    host.check_following(&follows, &rc)?;
    let reads = host.documents_reading(&lift.host.following);
    let mut following =
        lift.following(&planned.model, &follows, &reads, |path| host.spans(path))?;
    for (side, documents) in [
        (
            &mut host,
            following.as_mut().map(|f| std::mem::take(&mut f.host)),
        ),
        (
            &mut planned,
            following.as_mut().map(|f| std::mem::take(&mut f.cell)),
        ),
    ] {
        for (path, document) in documents.into_iter().flatten() {
            let bytes = derived::to_bytes(&document);
            side.observed_docs
                .push((path, crate::lift::STEP_KIND, String::new(), bytes));
        }
    }
    let following = following.map(|f| {
        let mut entry = f.entry;
        entry["evaluations"] = host.evaluations(reads.keys());
        entry
    });
    planned.output = crate::output::resolve(&rc, &planned.model, planned.interval)?;
    planned.host = Some(HostPlan {
        plan: Box::new(host),
        pieces: split.pieces,
        following,
    });
    Ok(planned)
}

/// Refuses the operator `operator` of the other side that names `component`, a
/// component of `model`, where that decides a value: an observed of it that no
/// operator of its own side names is held within a node by nobody (§5.4.1), so
/// it must not change within one.
fn check_given_up(
    config: &RunConfig,
    model: &ModelInfo,
    component: &str,
    operator: &str,
) -> Result<()> {
    if crate::follows::owners(config, component).next().is_some() {
        return Ok(());
    }
    let own = |x: &&String| x.split('.').next() == Some(component);
    let own = model.flat.observed_variables.keys().filter(own).cloned();
    let read = crate::lift::Lift::closure(own, &crate::kept::observed_reads(model));
    match read.iter().find(|n| *n == "t" || model.is_state(n)) {
        None => Ok(()),
        Some(x) => Err(refuse(
            codes::UNSUPPORTED_LIFT,
            format!("/operators/{}/select/components", crate::error::token(operator)),
            format!("the operator names {component}, a component on the other side of a recorded lift, and a variable of {component} reads {x}: whether a node holds that variable depends on the operators that name it, and only those of its own side are known there"),
        )),
    }
}

/// [`plan_read`] of one side of a model, or of a model without sides.
fn plan_side(
    mut rc: RunConfig,
    info: ModelInfo,
    options: &Options,
    bands: &dyn BandSource,
    cuts: Vec<usize>,
    crossing_sources: BTreeSet<String>,
) -> Result<Planned> {
    let recorded = &info.flat.metadata.placeholder_instances;
    let written = crate::instances::name_instances(&mut rc, &|name| recorded.get(name));
    plan_named(rc, info, options, bands, cuts, crossing_sources).map_err(|e| written.at(e))
}

/// [`plan_side`], every observed of the schedule by its name in the model.
fn plan_named(
    rc: RunConfig,
    mut info: ModelInfo,
    options: &Options,
    bands: &dyn BandSource,
    cuts: Vec<usize>,
    crossing_sources: BTreeSet<String>,
) -> Result<Planned> {
    trace("model read and flattened");
    // §4 step 8: the axes, then the time.
    let axes = axes::resolve(&rc, &info)?;
    // §5.2.1: the report's `likely_face_set` warnings (D105).
    let mut warnings = axes::face_set_warnings(&info, &axes);
    let interval = time::resolve(&rc, &info, options.time.as_ref())?;

    // Pass 1: terms.
    let terms = terms::terms(&info)?;
    trace(&format!("{} terms", terms.len()));
    // The used data-fed parameters (§4.1) include reads by both kinds of
    // operator and by initial conditions. Derived documents, including
    // probes, use this set for their declarations (§6.3).
    info.set_used(terms.iter().map(|t| &t.names).chain([&crossing_sources]));
    if !info.data_fed.is_empty() {
        let root = schedule::tree(&rc, &info, &BTreeMap::new());
        let limit_forcing = schedule::limit_forcing(&root, &rc, &info);
        info.used.extend(limit_forcing);
        // D193: and those a map operator's source observeds read, which no
        // term reads when the map is their only reader (an initial state
        // taken from the input file).
        let map_forcing = schedule::map_forcing(&rc, &info);
        info.used.extend(map_forcing);
    }
    // EarthSciAST has no data providers on wasm32, so there a model with
    // data-fed parameters cannot be planned (D149): refused here, with its
    // code, before any document is built.
    #[cfg(target_arch = "wasm32")]
    if let Some(name) = info.used.iter().next() {
        return Err(refuse(
            codes::UNSUPPORTED_FORCING,
            "/model",
            format!(
                "the data-fed parameter {name} needs a data provider, which EarthSciAST does not have on wasm32 (D149)"
            ),
        ));
    }
    // §5.2.2: then the report's `unshaped_argument` warnings.
    warnings.extend(crate::derived::unshaped_argument_warnings(&info, &terms));

    // Each term's locality, before selection, which reads it (§4 "Order of
    // refusals" item 2, D81).
    let source = bands;
    let mut bands = match source.term_bands(&info, &terms) {
        Ok(Some(b)) => b,
        Ok(None) => {
            return Err(PlanError::NotYetImplemented(
                "this band source gives no term bands (spec/plan.md §5.2.2)".into(),
            ))
        }
        Err(e) => {
            let all: Vec<&Term> = terms.iter().collect();
            return Err(band_source_error(e, &all, |m| {
                refuse(codes::BAND_MODEL_FAILED, "/model", m)
            }));
        }
    };
    trace("term bands");
    // §5.2.2: each term's band list, then its argument bands (D105).
    match source.argument_bands(&info, &axes, &terms) {
        Ok(arg) => {
            for (b, a) in bands.iter_mut().zip(arg) {
                b.extend(a);
            }
        }
        Err(e) => {
            let all: Vec<&Term> = terms.iter().collect();
            return Err(band_source_error(e, &all, |m| {
                refuse(codes::BAND_MODEL_FAILED, "/model", m)
            }));
        }
    }
    let term_localities: Vec<Locality> = bands
        .iter()
        .map(|b| locality::classify(b, &info.array_shapes, &info.index_sets, &axes))
        .collect();

    // Pass 1 selection, then pass 2 per operator; pass 3 is in `select`.
    // §5.1.5 (D132): map operators, before selection's refusals.
    trace("argument bands, localities");
    let maps = operators::maps(&rc, &info)?;
    let mut ops = operators::select(&rc, &info, &terms, &term_localities)?;
    for op in ops.values_mut() {
        op.locality =
            locality::operator_locality(op.terms.iter().map(|&i| &term_localities[i]), &axes);
    }
    // The scale of the used data-fed parameters, after pass 3 (§4.1).
    check_forcing_scale(&info)?;
    let scales = check_sampling_scale(&rc, &info)?;

    // D151: an operator the schedule runs only frozen gets no Jacobian
    // document and no band numbers; nothing reads them. (An `"auto"`
    // schedule has no `frozen` entry.)
    let root = schedule::tree(&rc, &info, &ops);
    let frozen_only = schedule::frozen_only(&root);
    // The operators split_explicit nodes advance (D175).
    let split_advanced: std::collections::BTreeSet<String> = root
        .preorder()
        .into_iter()
        .flat_map(|n| schedule::split_ops(n).into_iter().map(|(o, _)| o))
        .collect();
    // §5.4.1 (D165): each operator's held observeds, then, for an operator
    // that has some, its terms' band lists, locality and DOF sets again on
    // the model as it sees it (`ModelInfo::with_held`).
    // Preserve this tree when holds narrow a leaf's locality. Regrouping
    // operators could put an observed back in the leaf that holds it.
    let crate::held::HeldInputs {
        held,
        lagged,
        carried,
        averaged,
        step_start,
    } = crate::held::held_input_policies(&rc, &info, &ops, &terms, &root)?;
    // D212: each subcycle's located regimes, after its held ones.
    crate::locate::check(&root, &info, &ops, &terms, &maps)?;
    let mut held_infos: BTreeMap<String, ModelInfo> = BTreeMap::new();
    let mut held_term_bands: BTreeMap<String, Vec<Vec<BandEntry>>> = BTreeMap::new();
    for (name, h) in &held {
        let set: BTreeSet<String> = h.iter().cloned().collect();
        let hinfo = info.with_held(&set);
        let op_terms: Vec<Term> = ops[name].terms.iter().map(|&i| terms[i].clone()).collect();
        let failed = |e: BandSourceError| {
            let all: Vec<&Term> = op_terms.iter().collect();
            band_source_error(e, &all, |m| refuse(codes::BAND_MODEL_FAILED, "/model", m))
        };
        let mut tb = match source.term_bands(&hinfo, &op_terms).map_err(failed)? {
            Some(b) => b,
            None => {
                return Err(PlanError::NotYetImplemented(
                    "this band source gives no term bands (spec/plan.md §5.2.2)".into(),
                ))
            }
        };
        for (b, a) in tb.iter_mut().zip(
            source
                .argument_bands(&hinfo, &axes, &op_terms)
                .map_err(failed)?,
        ) {
            b.extend(a);
        }
        // A band into a held observed is not a coupling: it is a constant
        // of the step.
        for b in tb.iter_mut() {
            b.retain(|e| !set.contains(&e.col));
        }
        let locs: Vec<Locality> = tb
            .iter()
            .map(|b| locality::classify(b, &info.array_shapes, &info.index_sets, &axes))
            .collect();
        let op = ops.get_mut(name).expect("held operators are operators");
        op.locality = locality::operator_locality(locs.iter(), &axes);
        let (_, reads) = operators::dof_sets(&hinfo, op.terms.iter().map(|&i| &terms[i]));
        // Keep forcing from the original model: the held-values document
        // still reads data through the definitions omitted from these reads.
        op.reads = reads;
        let mut all = vec![Vec::new(); terms.len()];
        for (&i, b) in op.terms.iter().zip(tb) {
            all[i] = b;
        }
        held_term_bands.insert(name.clone(), all);
        held_infos.insert(name.clone(), hinfo);
    }

    // Pass 4: each operator's band list, from its right-hand-side document,
    // and its structure.
    // Each operator's view is built once (`sysview_flat` checks the lifted
    // shapes) and read by its bands, its structure and its Jacobian
    // document (§6.2), which is built here: the Gershgorin bound evaluates
    // it, and it is written with the other derived documents.
    let mut rhs_docs = BTreeMap::new();
    let mut held_docs: BTreeMap<String, Value> = BTreeMap::new();
    let mut lagged_docs: BTreeMap<String, Value> = BTreeMap::new();
    let mut rhs_sum = sumcheck::RhsSum::new(&info);
    let mut jac_docs = BTreeMap::new();
    // §6.2, D257: whether every Jacobian use of operator `name` reads only
    // the columns of its own writes. An adjoint reads every column.
    let schedule_tree = Value::Object(root.value.clone());
    let own_columns_only = |name: &str, writes: &[String]| {
        rc.at("/adjoint").is_none() && schedule::own_columns_only(&schedule_tree, name, writes)
    };
    let mut structures = BTreeMap::new();
    let model_state_dependent = info.state_dependent();
    for (name, op) in &ops {
        if op.is_algebraic() {
            continue;
        }
        let ts: Vec<&Term> = op.terms.iter().map(|&i| &terms[i]).collect();
        trace(&format!("operator {name}: {} terms", ts.len()));
        // §5.4.1: an operator with held observeds sees the model with them
        // as states.
        let oinfo = held_infos.get(name).unwrap_or(&info);
        let held_set: BTreeSet<String> = held.get(name).into_iter().flatten().cloned().collect();
        let doc = derived::rhs_document(oinfo, name, &ts);
        let band_model_failed = |m: String| {
            refuse(
                codes::BAND_MODEL_FAILED,
                "/model",
                format!("operator {name}: {m}"),
            )
        };
        // The document is kept as built: the numbers below build it again
        // (`Program::new`) and pass 6 writes it.
        let view = astdiff::FlatView::of_document(doc.clone()).map_err(band_model_failed)?;
        let sv = view
            .sysview()
            .map_err(|e| band_model_failed(astdiff::astdiff_message(e)))?;
        let usage = rc
            .at("/schedule")
            .and_then(|n| schedule::jacobian_use(n, name));
        // §7.8: an operator held once is evaluated for each of its states, and
        // has no Jacobian document.
        let usage = match op.writes.iter().find(|x| info.stands_for(x).is_some()) {
            None => usage,
            Some(_)
                if rc.at("/adjoint").is_none()
                    && !rc
                        .at("/schedule")
                        .is_some_and(|n| schedule::differentiates(n, name)) =>
            {
                Some(schedule::JacobianUse::RhsOnly)
            }
            Some(x) => {
                return Err(refuse(
                    codes::UNSUPPORTED_LIFT,
                    format!("/operators/{}", crate::error::token(name)),
                    format!("the operator is written once for every state that {x} stands for, and a node of the schedule needs its Jacobian; only its right-hand side is evaluated for each of them yet, so a leaf that advances it names an explicit alg"),
                ));
            }
        };
        let frozen = frozen_only.contains(name);
        let own_column = |b: &earthsci_astdiff::JacEntry| op.writes.contains(&b.v);
        let held_dependent;
        let state_dependent = if held_set.is_empty() {
            &model_state_dependent
        } else {
            held_dependent = oinfo.state_dependent();
            &held_dependent
        };
        let read_bands = || {
            if frozen || usage.is_some_and(|u| u.rhs_only(false)) {
                let pattern = astdiff::structure(&sv)?
                    .into_iter()
                    .filter(|en| !held_set.contains(&en.v))
                    .map(astdiff::pattern_entry)
                    .collect::<Vec<_>>();
                // A structural self-coupling can cancel. In that case the
                // exact bands decide whether an implicit split needs a solve.
                if frozen || usage.is_some_and(|u| u.rhs_only(pattern.iter().any(own_column))) {
                    let linear = astdiff::pattern_linearity(&sv, &held_set, state_dependent)?;
                    return Ok((pattern, Some(linear)));
                }
            }
            let mut entries = astdiff::bands(&sv)?;
            entries.retain(|en| !held_set.contains(&en.v));
            Ok((entries, None))
        };
        let (band_list, pattern_linearity) = match read_bands() {
            Ok(b) => b,
            Err(e) => {
                // Pass 2 read the terms' structure only, which takes no
                // derivative; a term whose derivative fails is reported
                // here, against the first such term of the operator, in
                // term order, with its own document's message (§5.2.2).
                // The search probes halves of the operator's terms in full
                // mode rather than differentiating each term's document.
                let owned: Vec<Term> = ts.iter().map(|t| (*t).clone()).collect();
                // When no term's own document fails, or the search meets
                // a failure that is not EarthSciASTDiff's, the operator is
                // refused with its own message.
                return Err(match astdiff::first_failing_term(oinfo, &owned) {
                    None => band_model_failed(astdiff::astdiff_message(e)),
                    Some(f) => {
                        band_source_error(BandSourceError::Failed(f), &ts, band_model_failed)
                    }
                });
            }
        };
        // Pass 2 classified the terms from structure-only entries, whose
        // points include the full mode's (§5.2.2): the full band list must
        // then imply no class or radius wider than the operator's, which
        // `structure::structure` reads for its block decision. A wider one
        // means the two modes disagree. The column bandwidth and the
        // footprint read the terms' structure-only bands themselves (§5.4).
        if pattern_linearity.is_none() {
            let full: Vec<BandEntry> = band_list.iter().map(astdiff::band_entry).collect();
            let full = locality::classify(&full, &info.array_shapes, &info.index_sets, &axes);
            if locality::operator_locality([&op.locality, &full], &axes) != op.locality {
                return Err(internal(format!(
                    "operator {name}: its full band list implies locality {full:?}, wider than {:?} from its terms' structure-only entries (spec/plan.md §5.2.2: the full mode's points are a subset of the structure-only mode's)",
                    op.locality
                )));
            }
        }
        let mut st = structure::structure(
            oinfo,
            &axes,
            op,
            &terms,
            held_term_bands.get(name).unwrap_or(&bands),
            &sv,
            band_list,
            view.flat.operators(),
            state_dependent,
            frozen,
        )?;
        if let Some(linear) = pattern_linearity {
            st.linear_in_u = linear;
        }
        trace(&format!("operator {name}: bands and structure"));
        let rhs_only = usage.is_some_and(|u| u.rhs_only(st.bands.iter().any(own_column)));
        if !frozen && !rhs_only {
            // §6.2, D257: the bands an implicit split's fast stage, or every
            // Jacobian use of the schedule without an adjoint, reads.
            if (usage == Some(schedule::JacobianUse::ImplicitSplit)
                || own_columns_only(name, &op.writes))
                && st.bands.iter().any(|b| !own_column(b))
            {
                st.split_bands = Some(st.bands.iter().filter(|b| own_column(b)).cloned().collect());
            }
            jac_docs.insert(
                name.clone(),
                derived::jacobian_document(&sv, st.jacobian_bands())?,
            );
            trace(&format!("operator {name}: jacobian document"));
        } else {
            // An implicit split whose self-coupling canceled may have used
            // exact bands to decide. Keep its pattern without the coefficients.
            for en in &mut st.bands {
                en.band.coef = earthsci_ast::Expr::Integer(0);
            }
        }
        if let Some(h) = held.get(name) {
            held_docs.insert(name.clone(), held_values_document(&info, name, h));
            // D177: the lagged observeds' values with the operator's other
            // held observeds as states, which the runtime sets to their
            // held values.
            // Its lagged observeds, then its carried ones.
            let mut l: Vec<String> = lagged.get(name).cloned().unwrap_or_default();
            l.extend(carried.get(name).cloned().unwrap_or_default());
            if !l.is_empty() {
                let rest: BTreeSet<String> =
                    h.iter().filter(|o| !l.contains(*o)).cloned().collect();
                lagged_docs.insert(
                    name.clone(),
                    held_values_document(&info.with_held(&rest), name, &l),
                );
            }
        }
        rhs_docs.insert(name.clone(), doc);
        // Compare while the flattened document is available. Defer a
        // refusal to pass 8 to preserve the order in §4.
        rhs_sum = rhs_sum.and_then(|mut sum| {
            sum.add(name, &view.flat, &held)?;
            Ok(sum)
        });
        structures.insert(name.clone(), st);
    }
    let rhs_sum = rhs_sum.and_then(sumcheck::RhsSum::finish);

    // §7.1–§7.6 checks.
    if rc.at("/schedule").and_then(Value::as_str) == Some("auto")
        && ops.values().any(Operator::is_algebraic)
    {
        return Err(refuse(
            codes::AUTO_STRATEGY_UNAVAILABLE,
            "/schedule",
            "the model has algebraic equations; the \"auto\" schedule has no solve node or DAE (name one, spec/run-config.md §4.3, §4.10)",
        ));
    }
    // Rule 19's block_diagonal storage: blocks of class block_diagonal,
    // which name no cell axes (D179).
    let blocks: BTreeSet<String> = structures
        .iter()
        .filter(|(_, st)| {
            st.block
                .as_ref()
                .is_some_and(|b| block_cell_axes(b).is_none())
        })
        .map(|(n, _)| n.clone())
        .collect();
    // §7.8: from here on, an operator held once is known by the states it is
    // evaluated for, and no longer by the one its documents are written for.
    let mut applied: BTreeMap<String, earthsci_ast::AppliedOperators> = BTreeMap::new();
    for (name, op) in ops.iter_mut() {
        let states = |names: &[String]| -> Vec<String> {
            let mut out = BTreeSet::new();
            for x in names {
                match info.stands_for(x) {
                    Some(a) => out.extend(a.states.iter().cloned()),
                    None => {
                        out.insert(x.clone());
                    }
                }
            }
            out.into_iter().collect()
        };
        let of = op.writes.iter().find_map(|x| info.stands_for(x));
        if let Some(a) = of {
            applied.insert(name.clone(), a.clone());
            op.writes = states(&op.writes);
        }
        op.reads = states(&op.reads);
    }
    schedule::check(
        &root,
        &CheckContext {
            crossing_sources: &crossing_sources,
            rc: &rc,
            info: &info,
            ops: &ops,
            interval,
            blocks: &blocks,
            maps: &maps,
            held: &held,
        },
    )?;
    // §5.9.8 (D200): a mapped operator is not solved; it leaves the
    // operators and keeps only its plan entry.
    let mut mapped: BTreeMap<String, Value> = BTreeMap::new();
    for (o, list) in crate::algebraic::mapped_operators(&rc) {
        let Some(op) = ops.remove(&o) else { continue };
        let mut zs = list;
        zs.sort();
        let rs: Vec<Value> = op
            .residuals
            .iter()
            .map(|r| json!({"id": r.id, "origin": r.origin}))
            .collect();
        mapped.insert(o, json!({"kind": "mapped", "mapped": zs, "residuals": rs}));
    }
    // §5.9: each solving node's pairing, in tree order, then each algebraic
    // operator's passes 2–4 on its residual document, in code-point order.
    // Ungrouped relaxation uses the operator's original blocks for stop,
    // also when Newton or PTC shares the operator.
    let mut ungrouped_relax = BTreeSet::new();
    for n in root.preorder() {
        if !crate::algebraic::is_solving(n, &ops) {
            continue;
        }
        let names = crate::algebraic::node_algebraic_ops(n, &ops);
        if crate::algebraic::is_relax(n) && n.value["method"]["relax"].get("group").is_none() {
            ungrouped_relax.extend(names.iter().cloned());
        }
        let sn = crate::algebraic::SolvingNode {
            node: n,
            ops: names.clone(),
            residuals: names
                .iter()
                .flat_map(|o| ops[o].residuals.clone())
                .collect(),
            unknowns: crate::algebraic::node_unknowns(n, &ops, &info),
        };
        let pairing = crate::algebraic::pair_node(&info, &sn)?;
        let (frozen, nfreeze) = crate::algebraic::node_frozen(n, &info);
        let mut i = 0;
        for o in &names {
            let k = ops[o].residuals.len();
            let op = ops.get_mut(o).expect("named");
            op.pairing = pairing[i..i + k].to_vec();
            // The first node supplies the shared observeds, followed by
            // last_pass observeds in schedule order (D221).
            for observed in &frozen {
                if !op.frozen.contains(observed) {
                    op.frozen.push(observed.clone());
                }
            }
            op.nfreeze = nfreeze;
            // D245: a relax pass reads the residual and the frozen
            // observeds at one iterate, from one document.
            op.frozen_gives_residual |= crate::algebraic::is_relax(n);
            i += k;
        }
    }
    let mut frozen_docs: BTreeMap<String, Vec<(&'static str, Vec<u8>)>> = BTreeMap::new();
    let mut frozen_bands: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut products: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    let has_adjoint = rc.at("/adjoint").is_some();
    let algebraic_names: Vec<String> = ops
        .values()
        .filter(|o| o.is_algebraic())
        .map(|o| o.name.clone())
        .collect();
    for name in &algebraic_names {
        if ops[name].pairing.is_empty() {
            continue;
        }
        let at = if ops[name].is_default {
            "/schedule".to_string()
        } else {
            crate::error::ptr("/operators", name)
        };
        let doc = derived::residual_document(&info, name, &ops[name], &at)?;
        let band_model_failed = |m: String| {
            refuse(
                codes::BAND_MODEL_FAILED,
                "/model",
                format!("operator {name}: {m}"),
            )
        };
        let view = astdiff::FlatView::of_document(doc.clone()).map_err(band_model_failed)?;
        let sv = view
            .sysview()
            .map_err(|e| band_model_failed(astdiff::astdiff_message(e)))?;
        let band_list =
            astdiff::bands(&sv).map_err(|e| band_model_failed(astdiff::astdiff_message(e)))?;
        let full: Vec<BandEntry> = band_list.iter().map(astdiff::band_entry).collect();
        let loc = locality::classify(&full, &info.shapes, &info.index_sets, &axes);
        {
            let op = ops.get_mut(name).expect("named");
            op.locality = locality::operator_locality([&loc], &axes);
            let writes: BTreeSet<String> = op.pairing.iter().cloned().collect();
            op.writes = writes.into_iter().collect();
            let mut refs = BTreeSet::new();
            for r in &op.residuals {
                refs.extend(r.refs.iter().cloned());
            }
            op.reads = info.close_over_observeds(&refs).into_iter().collect();
            op.forcing = info.forcing_among(&op.reads);
        }
        let mut st = structure::algebraic_structure_with_refinement(
            &info,
            &axes,
            &ops[name],
            &sv,
            band_list,
            view.flat.operators(),
            &model_state_dependent,
            !ungrouped_relax.contains(name),
        )?;
        // §6.2, D257: a solve reads the columns of its unknowns.
        if own_columns_only(name, &ops[name].writes)
            && st.bands.iter().any(|b| !ops[name].writes.contains(&b.v))
        {
            let writes = &ops[name].writes;
            st.split_bands = Some(
                st.bands
                    .iter()
                    .filter(|b| writes.contains(&b.v))
                    .cloned()
                    .collect(),
            );
        }
        jac_docs.insert(
            name.clone(),
            derived::jacobian_document(&sv, st.jacobian_bands())?,
        );
        // §6.5: the frozen documents.
        let op = &ops[name];
        let mut frozen_doc: Option<Value> = None;
        if !op.frozen.is_empty() {
            let mut extra = Vec::new();
            let mut refs = BTreeSet::new();
            for (k, o) in op.frozen.iter().enumerate() {
                extra.push((
                    crate::algebraic::frozen_state(k + 1),
                    crate::algebraic::frozen_declaration(&info, o),
                    crate::algebraic::frozen_rhs(&info, o),
                ));
                refs.insert(o.clone());
            }
            let fr = derived::frozen_residual_document(&info, name, &extra, &refs);
            // D245: under a relax node the emitted document also gives the
            // residual; the parameter product (§6.6) is of the observeds'
            // document alone.
            let emitted = if op.frozen_gives_residual {
                derived::frozen_residual_with_residual(&info, name, op, &at, &extra, &refs)?
            } else {
                fr.clone()
            };
            let mut docs = vec![("frozen_residual", derived::to_bytes(&emitted))];
            frozen_doc = Some(fr);
            if op.nfreeze > 0 {
                let mut fdoc = doc.clone();
                let ren: BTreeMap<String, String> = op
                    .frozen
                    .iter()
                    .enumerate()
                    // Only picard's freeze observeds are held (§6.5).
                    .take(op.nfreeze)
                    .map(|(k, o)| (o.clone(), crate::algebraic::frozen_state(k + 1)))
                    .collect();
                crate::algebraic::rename_refs(&mut fdoc["models"], &ren);
                let models = fdoc["models"].as_object_mut().expect("models");
                let jm = models
                    .entry(derived::FROZEN_COMPONENT.to_string())
                    .or_insert_with(|| json!({"variables": {}, "equations": []}));
                for (k, o) in op.frozen.iter().enumerate() {
                    let x = crate::algebraic::frozen_state(k + 1);
                    let local = x
                        .rsplit_once('.')
                        .map_or(x.as_str(), |(_, v)| v)
                        .to_string();
                    jm["variables"][local] = crate::algebraic::frozen_declaration(&info, o);
                    jm["equations"].as_array_mut().expect("equations").push(
                        json!({"lhs": {"op": "D", "args": [x], "wrt": "t"}, "rhs": crate::algebraic::frozen_zero(&info, o)}),
                    );
                }
                let fview = astdiff::FlatView::of_document(fdoc).map_err(band_model_failed)?;
                let fsv = fview
                    .sysview()
                    .map_err(|e| band_model_failed(astdiff::astdiff_message(e)))?;
                let fbands = astdiff::bands(&fsv)
                    .map_err(|e| band_model_failed(astdiff::astdiff_message(e)))?;
                frozen_bands.insert(
                    name.clone(),
                    fbands.iter().map(structure::band_json).collect::<Vec<_>>(),
                );
                docs.push((
                    "frozen_jacobian",
                    derived::to_bytes(&derived::jacobian_document(&fsv, &fbands)?),
                ));
            }
            frozen_docs.insert(name.clone(), docs);
        }
        // §6.6: the parameter products, when the run config has `adjoint`.
        if has_adjoint {
            let mut ios = Map::new();
            let (d, io) = derived::parameter_product(&sv)?;
            let mut docs = vec![("vjp", derived::to_bytes(&d))];
            ios.insert("vjp".into(), io);
            if !crate::algebraic::bound_observeds(&info, op).is_empty() {
                let fr = frozen_doc
                    .take()
                    .expect("a bound observed is a frozen observed");
                let fview = astdiff::FlatView::of_document(fr).map_err(band_model_failed)?;
                let fsv = fview
                    .sysview()
                    .map_err(|e| band_model_failed(astdiff::astdiff_message(e)))?;
                let (d2, io2) = derived::parameter_product(&fsv)?;
                docs.push(("frozen_vjp", derived::to_bytes(&d2)));
                ios.insert("frozen_vjp".into(), io2);
            }
            frozen_docs.entry(name.clone()).or_default().extend(docs);
            products.insert(name.clone(), ios);
        }
        rhs_docs.insert(name.clone(), doc);
        structures.insert(name.clone(), st);
    }
    // Rule 18's sign check (§5.9.7), at the sampled states.
    trace("numbers");
    let mut numbers = Numbers::new(&info, interval, &rhs_docs, scales);
    numbers.held_docs = held_docs
        .iter()
        .map(|(n, d)| (n.clone(), (d.clone(), held[n].clone())))
        .collect();
    // D201: an operator's solve nodes share its pairing, so it is checked
    // at the first.
    let mut checked: BTreeSet<String> = BTreeSet::new();
    for n in root.preorder() {
        if !matches!(n.kind, Kind::Solve) || !checked.insert(crate::algebraic::solve_op(n)) {
            continue;
        }
        let written: Vec<String> = n
            .value
            .get("unknowns")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        let o = crate::algebraic::solve_op(n);
        let op = &ops[&o];
        if !op
            .pairing
            .iter()
            .any(|z| crate::algebraic::is_bounded(&info, z))
        {
            continue;
        }
        numbers.op(&o, op, &structures[&o], &jac_docs[&o])?;
        numbers.states()?;
        let (_, samples) = numbers.states.as_ref().expect("set above");
        let on = &numbers.ops[&o];
        for (s, jb) in samples.iter().zip(&on.jb) {
            for z in &op.pairing {
                if !crate::algebraic::is_bounded(&info, z) {
                    continue;
                }
                let Some((first, ext)) = numbers.dofs.states.get(z) else {
                    continue;
                };
                let len: usize = ext.iter().product();
                for (offset, name) in numbers.names[*first..*first + len].iter().enumerate() {
                    let d = *first + offset;
                    let v = jb.get(&(d, d)).copied().unwrap_or(0.0);
                    if v > 0.0 {
                        let i = written.iter().position(|w| w == z).unwrap_or(0);
                        return Err(refuse(
                            codes::SOLVE_BOUNDS_SIGN,
                            crate::error::ptr(&n.key_ptr("unknowns"), i),
                            format!("the residual paired with {name} has the positive diagonal derivative {v} at t = {}; the residual of lhs ~ rhs is rhs - lhs, the pseudo-time rate of its unknown (spec/run-config.md §4.10)", s.t),
                        ));
                    }
                }
            }
        }
    }
    trace("settings");
    let step = settings::step(&rc, &info)?;
    let partition = settings::partition(&rc, &info, &axes, &ops, &root)?;
    // §7.5's classical-Rosenbrock check runs here for the methods the run
    // config gives, and for an `"auto"` method once §5.5.3 resolves it (§4
    // "Order of refusals" item 6).
    let given_algs = given_algs(&root);
    let precision = settings::precision(&rc, &info, &ops, &root, &given_algs)?;
    let checkpoint_schedule = settings::checkpoint(&rc, &info, &root)?;
    let gradient_output = crate::output::gradient_output(&rc, &info)?;

    // Pass 5: stiffness, rules 1–3, then rule 4.
    let reference_steps = schedule::reference_steps(&root, &rc, &info, interval)?;
    let reaction_systems: BTreeSet<&str> = info
        .file
        .reaction_systems
        .iter()
        .flat_map(|r| r.keys())
        .map(String::as_str)
        .collect();
    let solver_stiffness = info
        .file
        .solver
        .as_ref()
        .and_then(|s| s.stiffness.as_deref());
    let mut stiffness = BTreeMap::new();
    let mut gershgorin_report = Map::new();
    let mut facts = StructureFacts::default();
    for (name, op) in &ops {
        if op.is_algebraic() {
            continue; // an algebraic operator has no stiffness (§5.5.2)
        }
        // The leaf that advances the operator, or the leaf it is frozen
        // into if there is no advancing use (D145).
        let frozen_in = |n: &&Node| {
            n.value
                .get("frozen")
                .and_then(Value::as_array)
                .is_some_and(|fz| {
                    fz.iter().any(|e| {
                        e.as_str() == Some(name.as_str())
                            || e.get("every").and_then(Value::as_str) == Some(name.as_str())
                    })
                })
        };
        let leaf = root
            .leaves()
            .into_iter()
            .find(|n| matches!(&n.kind, Kind::Leaf { ops, .. } if ops.contains(name)))
            .or_else(|| {
                if frozen_only.contains(name) {
                    root.leaves().into_iter().find(frozen_in)
                } else {
                    None
                }
            });
        let leaf_alg = leaf.and_then(|n| n.value.get("alg").and_then(Value::as_str));
        let rs_term = op.terms.iter().any(|&i| {
            matches!(terms[i].origins.as_slice(),
                [TermOrigin::Component { component }] if reaction_systems.contains(component.as_str()))
        });
        let s = match strategy::stiffness_rules_1_to_3(
            leaf_alg,
            rs_term,
            op.locality.class,
            solver_stiffness,
        ) {
            Some(s) => s,
            // D151: an operator run only frozen has no Jacobian, so no
            // Gershgorin bound; its tendency is an explicit constant of each
            // step, and no leaf's strategy reads its stiffness.
            // D175: a split_explicit node's method is fixed (WRF_RK3 with
            // its forward–backward substeps), so no strategy reads the
            // stiffness of an operator only such a node advances.
            None if leaf.is_none() && split_advanced.contains(name.as_str()) => Stiffness {
                stiff: false,
                source: StiffnessSource::SplitExplicit,
            },
            None if frozen_only.contains(name) => Stiffness {
                stiff: false,
                source: StiffnessSource::Frozen,
            },
            None => {
                // Rule 4: max_s ρ(u_s, p, t_s) · Δ ≥ 10, except for an
                // operator whose Jacobian document reads a data-fed
                // parameter (§5.5.2, D87).
                if let Some(f) =
                    jacobian_forcing(held_infos.get(name).unwrap_or(&info), &structures[name])
                        .first()
                {
                    return Err(refuse(
                        codes::AUTO_STIFFNESS_READS_FORCING,
                        leaf.map_or("/schedule", |n| n.pointer.as_str()),
                        format!(
                            "operator {name}'s stiffness would be classified by its Gershgorin bound, but its Jacobian reads the data-fed parameter {f}, whose sampled values are synthetic; name the leaf's alg"
                        ),
                    ));
                }
                let delta = leaf
                    .and_then(|n| reference_steps.get(n.id()).copied())
                    .ok_or_else(|| internal(format!("no leaf advances {name}")))?;
                let on = numbers.op(name, op, &structures[name], &jac_docs[name])?;
                let rhos: Vec<f64> = on
                    .jb
                    .iter()
                    .map(|jb| validation::gershgorin(jb, &on.rows))
                    .collect();
                let rho = rhos.iter().copied().fold(0.0, f64::max);
                gershgorin_report.insert(
                    name.clone(),
                    json!({"rho": rhos, "delta": delta, "rho_delta": rho * delta}),
                );
                Stiffness {
                    stiff: rho * delta >= 10.0,
                    source: StiffnessSource::Gershgorin,
                }
            }
        };
        stiffness.insert(name.clone(), s);
    }
    for (name, st) in &structures {
        facts
            .block_vars
            .insert(name.clone(), st.block.as_ref().map(|b| b.vars.clone()));
        facts
            .cell_axes
            .insert(name.clone(), st.block.as_ref().and_then(block_cell_axes));
    }
    trace("inputs");
    let inputs = settings::inputs(&rc, &info);

    // The cell of a lift with a host knows neither the run config's lift axes
    // nor the order of the sides: [`plan_read`] resolves its output.
    let output = match &info.lift {
        Some(lift) if lift.has_host() => None,
        _ => crate::output::resolve(&rc, &info, interval)?,
    };
    let restart = crate::output::resolve_restart(&rc, &info, interval)?;
    let mut planned = Planned {
        held_once: applied
            .iter()
            .filter_map(|(name, a)| Some((name.clone(), held_once(&info, a, held.get(name)?))))
            .collect(),
        applied,
        held: held.clone(),
        lagged: lagged.clone(),
        carried: carried.clone(),
        averaged: averaged.clone(),
        step_start: step_start.clone(),
        frozen_bands: std::mem::take(&mut frozen_bands),
        products: std::mem::take(&mut products),
        run_config: rc,
        model: info.clone(),
        axes,
        interval,
        terms,
        term_localities,
        operators: ops,
        maps,
        mapped,
        observed_docs: Vec::new(),
        kept: None,
        handed: None,
        unkept: BTreeMap::new(),
        structures,
        schedule: root,
        step,
        output,
        restart,
        partition,
        precision,
        checkpoint_schedule,
        gradient_output,
        initial_condition: None,
        inputs,
        reference_steps,
        stiffness,
        facts,
        resolved_schedule: Value::Null,
        documents: BTreeMap::new(),
        validation: Vec::new(),
        cuts,
        host: None,
        report: Value::Null,
    };
    // §5.5.3 for every leaf, in tree order, then §7.5's check for the
    // methods it resolved (§4 "Order of refusals" item 6).
    planned.resolved_schedule = planned.resolve_schedule(Some(&planned.facts))?;

    // §6.7 (D102): a time-derivative document for every operator that
    // depends on t and that a Rosenbrock leaf advances.
    let mut time_docs: BTreeMap<String, (Value, Vec<earthsci_astdiff::JacEntry>)> = BTreeMap::new();
    for name in planned.rosenbrock_time_operators() {
        let failed = |m: String| {
            refuse(
                codes::BAND_MODEL_FAILED,
                "/model",
                format!("operator {name}'s time bands: {m}"),
            )
        };
        let view = astdiff::FlatView::of_document(rhs_docs[&name].clone()).map_err(failed)?;
        let sv = view
            .sysview()
            .map_err(|e| failed(astdiff::astdiff_message(e)))?;
        let tb = astdiff::time_bands(&sv).map_err(|e| failed(astdiff::astdiff_message(e)))?;
        let doc = derived::jacobian_document(&sv, &tb)?;
        if let Some(st) = planned.structures.get_mut(&name) {
            st.time_bands = Some(tb.clone());
        }
        time_docs.insert(name, (doc, tb));
    }

    // Pass 6: the derived documents.
    // §7.6 (D286): the data-fed parameters a `forcing:` entry matches, and
    // the refusal of a reader the author's schedule or equations call for
    // that has no forcing product.
    let wrt_forcing = settings::wrt_forcing_list(&planned.run_config, &planned.model);
    if !wrt_forcing.is_empty() {
        forcing_readers(&planned, &wrt_forcing)?;
    }
    // §6.6 (M4): a right-hand-side operator's parameter product, when the
    // run config's `adjoint.wrt` names a parameter.
    let wp = wrt_names_parameters(&planned.run_config);
    let wrt_params = if wp {
        settings::wrt_parameter_list(&planned.run_config, &planned.model, &planned.schedule)
    } else {
        Vec::new()
    };
    if wp {
        for (name, doc) in &rhs_docs {
            if planned.operators[name].is_algebraic() {
                continue;
            }
            let view = astdiff::FlatView::of_document(doc.clone())
                .map_err(|m| internal(format!("operator {name}: {m}")))?;
            let sv = view.sysview().map_err(|e| {
                internal(format!("operator {name}: {}", astdiff::astdiff_message(e)))
            })?;
            let sv = sv.with_parameters(Some(&wrt_params));
            let (d, io) = derived::parameter_product(&sv)?;
            frozen_docs
                .entry(name.clone())
                .or_default()
                .push(("vjp", derived::to_bytes(&d)));
            let mut ios = Map::new();
            ios.insert("vjp".into(), io);
            planned.products.insert(name.clone(), ios);
        }
    }
    // §6.6 (D286): a right-hand-side operator's forcing product, when a
    // `forcing:` entry matches a data-fed parameter it reads.
    let op_forcing = |name: &str| -> Vec<String> {
        planned.operators[name]
            .forcing
            .iter()
            .filter(|f| wrt_forcing.binary_search(f).is_ok())
            .cloned()
            .collect()
    };
    for (name, doc) in &rhs_docs {
        if planned.operators[name].is_algebraic() {
            continue;
        }
        let forcing = op_forcing(name);
        if forcing.is_empty() {
            continue;
        }
        let view = astdiff::FlatView::of_document(doc.clone())
            .map_err(|m| internal(format!("operator {name}: {m}")))?;
        let sv = view
            .sysview()
            .map_err(|e| internal(format!("operator {name}: {}", astdiff::astdiff_message(e))))?;
        let (d, io) = derived::forcing_product(&sv, &forcing)?;
        frozen_docs
            .entry(name.clone())
            .or_default()
            .push(("vjp_forcing", derived::to_bytes(&d)));
        planned
            .products
            .entry(name.clone())
            .or_default()
            .insert("vjp_forcing".into(), io);
    }
    // §6.6: the state product of an operator whose reverse step takes
    // `J(u)ᵀ w` where it forms no Jacobian, when the run config has `adjoint`.
    if planned.run_config.at("/adjoint").is_some() {
        for name in planned.state_product_operators() {
            let Some(doc) = rhs_docs.get(&name) else {
                continue;
            };
            if planned.operators[&name].is_algebraic() {
                continue;
            }
            let failed = |m: String| {
                refuse(
                    codes::BAND_MODEL_FAILED,
                    "/model",
                    format!("EarthSciASTDiff refused operator {name}'s vjp_u product: {m}"),
                )
            };
            let view = astdiff::FlatView::of_document(doc.clone()).map_err(failed)?;
            let sv = view
                .sysview()
                .map_err(|e| failed(astdiff::astdiff_message(e)))?;
            let (d, io) = derived::state_product(&sv).map_err(|e| failed(e.to_string()))?;
            frozen_docs
                .entry(name.clone())
                .or_default()
                .push(("vjp_u", derived::to_bytes(&d)));
            planned
                .products
                .entry(name.clone())
                .or_default()
                .insert("vjp_u".into(), io);
        }
    }
    // §6.6 (M4): the second-order products of an operator a Rosenbrock leaf
    // or a linearized implicit step advances, when the run config has
    // `adjoint`.
    if planned.run_config.at("/adjoint").is_some() {
        for (name, stages) in planned.second_order_stages() {
            let Some(doc) = rhs_docs.get(&name) else {
                continue;
            };
            if planned.operators[&name].is_algebraic() {
                continue;
            }
            let mut want: Vec<(
                &'static str,
                (earthsci_astdiff::Wrt, earthsci_astdiff::Wrt),
                usize,
            )> = Vec::new();
            if !planned.structures[&name].linear_in_u {
                want.push((
                    "hess_u",
                    (earthsci_astdiff::Wrt::States, earthsci_astdiff::Wrt::States),
                    stages,
                ));
            }
            if wp {
                want.push((
                    "hess_p",
                    (
                        earthsci_astdiff::Wrt::States,
                        earthsci_astdiff::Wrt::Parameters,
                    ),
                    stages,
                ));
            }
            let forcing = op_forcing(&name);
            if !forcing.is_empty() {
                want.push((
                    "hess_forcing",
                    (
                        earthsci_astdiff::Wrt::States,
                        earthsci_astdiff::Wrt::Forcing,
                    ),
                    stages,
                ));
            }
            if time_docs.contains_key(&name) {
                want.push((
                    "ft_vjp_u",
                    (earthsci_astdiff::Wrt::Time, earthsci_astdiff::Wrt::States),
                    1,
                ));
                if wp {
                    want.push((
                        "ft_vjp_p",
                        (
                            earthsci_astdiff::Wrt::Time,
                            earthsci_astdiff::Wrt::Parameters,
                        ),
                        1,
                    ));
                }
                if !forcing.is_empty() {
                    want.push((
                        "ft_vjp_forcing",
                        (earthsci_astdiff::Wrt::Time, earthsci_astdiff::Wrt::Forcing),
                        1,
                    ));
                }
            }
            for (kind, wrt, n) in want {
                let failed = |m: String| {
                    refuse(
                        codes::BAND_MODEL_FAILED,
                        "/model",
                        format!("EarthSciASTDiff refused operator {name}'s {kind} product: {m}"),
                    )
                };
                let (d, io) = derived::hvp_product(doc, wrt, n, Some(&wrt_params), {
                    (wrt.1 == earthsci_astdiff::Wrt::Forcing).then_some(forcing.as_slice())
                })
                .map_err(failed)?;
                frozen_docs
                    .entry(name.clone())
                    .or_default()
                    .push((kind, derived::to_bytes(&d)));
                planned
                    .products
                    .entry(name.clone())
                    .or_default()
                    .insert(kind.into(), io);
            }
        }
    }
    // §6.15 (D287): the initial condition's products, when an `ic` equation
    // reads a parameter, field or data-fed parameter of `adjoint.wrt`.
    initial_condition(&mut planned, &rhs_docs, &wrt_params, &wrt_forcing)?;
    for (name, doc) in &rhs_docs {
        planned.documents.insert(
            name.clone(),
            Documents {
                rhs: derived::to_bytes(doc),
                jacobian_kind: if planned.structures[name].split_bands.is_some() {
                    "split_jacobian"
                } else {
                    "jacobian"
                },
                jacobian: jac_docs.get(name).map(derived::to_bytes),
                time_derivative: time_docs.get(name).map(|(d, _)| derived::to_bytes(d)),
                rhs_kind: if planned.operators[name].is_algebraic() {
                    "residual"
                } else {
                    "rhs"
                },
                extra: {
                    let mut e = frozen_docs.remove(name).unwrap_or_default();
                    // §6.9 (D165): the held-values document.
                    let applied = planned.applied.get(name);
                    if let Some(a) = applied {
                        e.extend(held_for_several(
                            &info,
                            name,
                            a,
                            &held,
                            &averaged,
                            &step_start,
                        ));
                    } else if let Some(d) = held_docs.get(name) {
                        e.push(("held", derived::to_bytes(d)));
                    }
                    // D177: the lagged-values document.
                    if let Some(d) = lagged_docs.get(name) {
                        e.push(("lagged", derived::to_bytes(d)));
                    }
                    // Different sample times need separate evaluation cones.
                    if let (Some(avg), Some(start), None) =
                        (averaged.get(name), step_start.get(name), applied)
                    {
                        for (kind, obs) in [("averaged", avg), ("step_start", start)] {
                            let doc = held_values_document(&info, name, obs);
                            e.push((kind, derived::to_bytes(&doc)));
                        }
                    }
                    e
                },
            },
        );
    }

    // §6.8 (D132): each map operator's document, of its sources in target
    // order, and each observed step limit's.
    let mut observed: Vec<(&'static str, String, Vec<String>)> = planned
        .maps
        .iter()
        .map(|(o, e)| {
            let srcs = e["map"]
                .as_object()
                .map(|m| {
                    m.values()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            ("map", o.clone(), srcs)
        })
        .collect();
    for l in schedule::observed_limits(&planned.schedule, &planned.run_config) {
        observed.push(("limit", l.clone(), vec![l]));
    }
    // §6.8: each named absolute tolerance's.
    for v in crate::abstol::names(&planned.schedule) {
        observed.push(("abstol", v.clone(), vec![v]));
    }
    for (kind, o, obs) in observed {
        let extra: Vec<(String, Value, Value)> = obs
            .iter()
            .enumerate()
            .map(|(k, x)| {
                (
                    crate::algebraic::frozen_state(k + 1),
                    crate::algebraic::frozen_declaration(&info, x),
                    crate::algebraic::frozen_rhs(&info, x),
                )
            })
            .collect();
        let refs: BTreeSet<String> = obs.iter().cloned().collect();
        let doc = derived::frozen_residual_document(&info, &o, &extra, &refs);
        planned.observed_docs.push((
            Planned::derived_path(&o, kind),
            kind,
            o.clone(),
            derived::to_bytes(&doc),
        ));
    }
    // §6.8 (D182): each expression limit's document, `D(frozen_1)` its
    // expression (the minimum over its cells for an array one).
    for (n, e, group) in schedule::expr_limits(&planned.schedule, &planned.run_config) {
        let mut refs = BTreeSet::new();
        let _ = schedule::limit_shape(&e, &info, &mut refs);
        let extra = vec![(
            crate::algebraic::frozen_state(1),
            schedule::expr_limit_declaration(&e, &info, &group),
            schedule::expr_limit_rhs(&e, &info, &group),
        )];
        let doc = derived::frozen_residual_document(&info, &n, &extra, &refs);
        planned.observed_docs.push((
            Planned::derived_path(&n, "limit"),
            "limit",
            n.clone(),
            derived::to_bytes(&doc),
        ));
    }

    // §6.10 (D212): each subcycle's switching document, of its located
    // regimes and then their switching functions, in tree order.
    for n in planned.schedule.preorder() {
        let located: Vec<String> = crate::locate::tolerance_locate(n)
            .into_iter()
            .map(|(o, _)| o)
            .collect();
        if located.is_empty() {
            continue;
        }
        let id = n.id().to_string();
        let sw = crate::locate::switching(&info, &located)
            .map_err(|m| internal(format!("subcycle {id}: {m}")))?;
        let mut extra: Vec<(String, Value, Value)> = located
            .iter()
            .map(|o| {
                (
                    String::new(),
                    crate::algebraic::frozen_declaration(&info, o),
                    crate::algebraic::frozen_rhs(&info, o),
                )
            })
            .collect();
        extra.extend(
            sw.functions
                .iter()
                .map(|f| (String::new(), f.declaration.clone(), f.rhs.clone())),
        );
        for (k, e) in extra.iter_mut().enumerate() {
            e.0 = crate::algebraic::frozen_state(k + 1);
        }
        let mut refs: BTreeSet<String> = located.iter().cloned().collect();
        for f in &sw.functions {
            crate::operator_refs::for_each_read_string(&f.rhs, &mut |s| {
                if info.is_name(s) {
                    refs.insert(s.to_string());
                }
            });
        }
        let doc = if sw.definitions.is_empty() {
            derived::frozen_residual_document(&info, &id, &extra, &refs)
        } else {
            let mut registry = info.operators.registry().clone();
            registry.extend(sw.definitions.clone());
            let mut sinfo = info.clone();
            sinfo.operators = crate::operator_refs::OperatorRefs::new(&registry);
            derived::frozen_residual_document(&sinfo, &id, &extra, &refs)
        };
        planned.observed_docs.push((
            Planned::derived_path(&id, "switching"),
            "switching",
            id,
            derived::to_bytes(&doc),
        ));
    }

    // §6.11 (D226): with no right-hand-side or residual document, the state
    // document, from which a runtime takes the layout, u0 and parameters.
    if planned.documents.is_empty() {
        let doc = derived::rhs_document(&info, "state", &[]);
        planned.observed_docs.push((
            STATE_DOCUMENT.to_string(),
            "state",
            String::new(),
            derived::to_bytes(&doc),
        ));
    }

    // D196: the coupling test of each subcycle with `group`, in tree order.
    check_group_coupling(&planned, &bands)?;

    // Pass 8: validation. `rhs_sum` is structural: it builds and evaluates
    // nothing (§8.1, D91).
    let mut report = Map::new();
    trace("rhs_sum");
    let summands = rhs_sum.map_err(|m| refuse(codes::VALIDATION_RHS_SUM_FAILED, "/model", m))?;
    report.insert("rhs_sum".into(), json!({"summands": summands}));
    planned
        .validation
        .push(json!({"check": "rhs_sum", "passed": true}));
    let mut per_op = Map::new();
    for (name, op) in &planned.operators {
        // non_empty: a term, and a band when some term reads a state outside
        // the condition of an `ifelse` (a state read only there gives a
        // piecewise-constant term, with no band). It needs no numbers, so it
        // is checked first: an operator with no band would otherwise fail
        // band_model (§8.1).
        let reads_state = op.terms.iter().any(|&i| {
            info.names_outside_conditions(&planned.terms[i].expr)
                .iter()
                .any(|n| info.is_state(n))
        });
        let empty = if op.is_algebraic() {
            planned.structures[name].bands.is_empty()
        } else {
            op.terms.is_empty() || (reads_state && planned.structures[name].bands.is_empty())
        };
        if empty {
            return Err(refuse(
                codes::VALIDATION_EMPTY_OPERATOR,
                "/model",
                format!(
                    "operator {name} has {} terms and {} bands",
                    op.terms.len(),
                    planned.structures[name].bands.len()
                ),
            ));
        }
        planned
            .validation
            .push(json!({"check": "non_empty", "operator": name, "passed": true}));
        // D188: `band_model` runs only under `validate: "full"`, and the
        // plan's `validation` never lists it. D151: an operator run only
        // frozen has no Jacobian to check.
        let Some(jac_doc) = jac_docs
            .get(name)
            .filter(|_| options.validate == Validate::Full)
        else {
            continue;
        };
        trace(&format!("band_model {name}"));
        numbers.op(name, op, &planned.structures[name], jac_doc)?;
        numbers.states()?;
        let (base, samples) = numbers.states.as_ref().expect("set above");
        let on = &numbers.ops[name];
        let rhs = &numbers.rhs[name];
        // S_r, the floor's scale (§8.2, D106): probe the terms of an ODE.
        // Algebraic operators have residual equations and no ODE terms.
        // Their rounding floor uses the residual values being differenced.
        let scales = if op.is_algebraic() {
            None
        } else {
            let op_terms: Vec<Term> = op.terms.iter().map(|&i| planned.terms[i].clone()).collect();
            let vars: Vec<&str> = op_terms.iter().map(|t| t.variable.as_str()).collect();
            let terms_prog = Program::new(
                &derived::probe_document(&info, &op_terms),
                (interval.start, interval.end),
                &numbers.dofs,
            )
            .map_err(internal)?;
            let scales = samples
                .iter()
                .map(|s| terms_prog.summand_magnitudes(&numbers.dofs, &vars, &s.u, s.t, &s.forcing))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(internal)?;
            Some(scales)
        };
        let mut measured = Vec::new();
        for (i, ((s, jb), hv)) in samples.iter().zip(&on.jb).zip(&on.held).enumerate() {
            let at = validation::At {
                dofs: &numbers.dofs,
                sample: s,
                base,
                names: &numbers.names,
                scale: scales.as_ref().map(|scales| scales[i].as_slice()),
            };
            // §5.4.1: the held values stay those of the sampled state.
            let extra = numeric::held_extra(&on.rhs_held, hv);
            let columns = planned.structures[name]
                .split_bands
                .as_ref()
                .map(|_| on.rows.as_slice());
            let r =
                validation::band_model_over(rhs, &at, jb, &on.pattern, &on.rows, &extra, columns)
                    .map_err(|m| {
                    refuse(
                        codes::VALIDATION_BAND_MODEL_FAILED,
                        "/model",
                        format!("operator {name} at t = {}: {m}", s.t),
                    )
                })?;
            measured.push(r.to_json());
        }
        // No `time_band_model` here: the check of the time-derivative
        // document is made by planners that differentiate exactly in t
        // (Julia's ForwardDiff); a planner without that skips it (§8.1, D107).
        let entry = json!({"band_model": measured});
        per_op.insert(name.clone(), entry);
    }
    report.insert("operators".into(), Value::Object(per_op));
    report.insert("gershgorin".into(), Value::Object(gershgorin_report));
    // The planner's optimization passes (spec/run-config.md §7.6), after
    // validation, which checked the documents as §6.1–§6.11 write them,
    // in this order: §6.14 (D262) the handed-on observeds, §6.13 (D251)
    // the solve-invariant observeds, then §6.12 (D250) the kept observeds,
    // which also rewrites the handed and invariant documents.
    for (_, pass) in PASSES {
        pass(&mut planned, &rhs_docs).map_err(internal)?;
    }
    // §6.16: the initial-state document. The passes do not rewrite it: a
    // runtime builds it once, before the first step.
    if let Some(doc) = derived::initial_state_document(&planned.model) {
        planned.observed_docs.push((
            INITIAL_STATE_DOCUMENT.to_string(),
            "initial_state",
            String::new(),
            derived::to_bytes(&doc),
        ));
    }
    // §7.8: the inputs document of a recorded lift. The passes do not
    // rewrite it: a runtime evaluates it once, before the cells start.
    if let Some(lift) = planned.model.lift.clone() {
        lift.check_changeable(&crate::kept::changeable_parameters(
            &planned.model,
            &planned.run_config.value,
            &planned.resolved_schedule,
            &planned.maps,
        ))?;
        // Beside a host the plan of both sides gives it ([`plan_read`]).
        let doc = lift.inputs_document(&planned.model);
        if let Some(doc) = doc.filter(|_| !lift.has_host()) {
            planned.observed_docs.push((
                crate::lift::INPUTS_DOCUMENT.to_string(),
                "lift_inputs",
                String::new(),
                derived::to_bytes(&doc),
            ));
        }
        if let Some(doc) = lift
            .outputs_document(&planned.model)
            .filter(|_| lift.has_host())
        {
            planned.observed_docs.push((
                crate::lift::OUTPUTS_DOCUMENT.to_string(),
                "lift_outputs",
                String::new(),
                derived::to_bytes(&doc),
            ));
        }
    }
    planned.report = json!({
        "planner": "earthsci-integrator-planner (Rust)",
        "version": env!("CARGO_PKG_VERSION"),
        // The versions this build was compiled against (spec/plan.md §0.2):
        // earthsci-ast's own constant, and earthsci-astdiff's from the
        // Cargo.lock the build resolved (build.rs; "unknown" without one).
        "upstream": {
            "earthsci-ast": earthsci_ast::LIBRARY_VERSION,
            "earthsci-astdiff": env!("ESI_EARTHSCI_ASTDIFF_VERSION"),
        },
        "validation": Value::Object(report),
        // §5.2.1: the same list, in the same order, in every planner's report.
        "warnings": warnings,
    });
    Ok(planned)
}

/// The coupling test (spec/plan.md §7.1, D196) of each subcycle with
/// `group`, in tree order: its dependence bands are its child's nodes' in
/// tree order (a leaf's operators' and then its frozen operators' term
/// bands from pass 2 on the model as written, `term_bands`; a solve's band
/// list, then its frozen residual document's structure; a map's map
/// document's structure), then its limits' documents' structure in
/// written order.
fn check_group_coupling(planned: &Planned, term_bands: &[Vec<BandEntry>]) -> Result<()> {
    use crate::groups::{check_coupling, child_writes, group_sets, Dependence};
    let info = &planned.model;
    let frozen_prefix = format!("{}.", derived::FROZEN_COMPONENT);
    let doc_bands = |bytes: &[u8], what: &str| -> Result<Vec<BandEntry>> {
        let doc: Value = serde_json::from_slice(bytes).map_err(internal)?;
        let entries = astdiff::document_structure(doc)
            .map_err(|m| refuse(codes::BAND_MODEL_FAILED, "/model", format!("{what}: {m}")))?;
        Ok(entries
            .iter()
            .map(astdiff::structure_entry)
            .filter(|b| b.row.starts_with(&frozen_prefix))
            .collect())
    };
    let frozen_shapes = |obs: &[String]| -> BTreeMap<String, Vec<String>> {
        obs.iter()
            .enumerate()
            .map(|(k, o)| {
                (
                    crate::algebraic::frozen_state(k + 1),
                    crate::algebraic::observed_shape(info, o),
                )
            })
            .collect()
    };
    let observed_doc = |kind: &str, o: &str| {
        planned
            .observed_docs
            .iter()
            .find(|(_, k, n, _)| *k == kind && n == o)
            .map(|(_, _, _, b)| b.as_slice())
    };
    for n in planned.schedule.preorder() {
        let Kind::Subcycle(child) = &n.kind else {
            continue;
        };
        let group = group_sets(n);
        if group.is_empty() {
            continue;
        }
        let written = child_writes(child, &planned.operators, &planned.maps);
        let mut deps = Vec::new();
        for c in child.preorder() {
            match &c.kind {
                Kind::Leaf { ops, .. } => {
                    let frozen = schedule::frozen_ops(c).into_iter().map(|(o, _)| o);
                    let mut bands = Vec::new();
                    for o in ops.iter().cloned().chain(frozen) {
                        for &t in &planned.operators[&o].terms {
                            bands.extend(term_bands[t].iter().filter(|b| !b.argument).cloned());
                        }
                    }
                    deps.push(Dependence {
                        pointer: c.pointer.clone(),
                        bands,
                        row_shapes: BTreeMap::new(),
                    });
                }
                Kind::Solve => {
                    let o = crate::algebraic::solve_op(c);
                    let mut bands: Vec<BandEntry> = planned.structures[&o]
                        .bands
                        .iter()
                        .map(astdiff::band_entry)
                        .collect();
                    if let Some((_, bytes)) = planned
                        .documents
                        .get(&o)
                        .and_then(|d| d.extra.iter().find(|(k, _)| *k == "frozen_residual"))
                    {
                        bands.extend(doc_bands(
                            bytes,
                            &format!("operator {o}'s frozen residual document"),
                        )?);
                    }
                    deps.push(Dependence {
                        pointer: c.pointer.clone(),
                        bands,
                        row_shapes: frozen_shapes(&planned.operators[&o].frozen),
                    });
                }
                Kind::Map => {
                    let o = c.value["map"].as_str().unwrap_or_default();
                    let sources: Vec<String> = planned.maps[o]["map"]
                        .as_object()
                        .map(|m| {
                            m.values()
                                .filter_map(Value::as_str)
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    let bands = match observed_doc("map", o) {
                        Some(b) => doc_bands(b, &format!("map {o}'s document"))?,
                        None => vec![],
                    };
                    deps.push(Dependence {
                        pointer: c.pointer.clone(),
                        bands,
                        row_shapes: frozen_shapes(&sources),
                    });
                }
                _ => {}
            }
        }
        for (i, l) in n
            .value
            .get("limits")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            let pointer = crate::error::ptr(&n.key_ptr("limits"), i);
            let (name, row_shapes) = if let Some(o) = l.as_str() {
                (o.to_string(), frozen_shapes(&[o.to_string()]))
            } else if let (Some(name), Some(e)) =
                (l.get("name").and_then(Value::as_str), l.get("expr"))
            {
                let shape =
                    schedule::limit_shape(e, info, &mut BTreeSet::new()).unwrap_or_default();
                let row = if shape.is_empty() {
                    vec![]
                } else {
                    group.clone()
                };
                (
                    name.to_string(),
                    [(crate::algebraic::frozen_state(1), row)]
                        .into_iter()
                        .collect(),
                )
            } else {
                continue;
            };
            let bands = match observed_doc("limit", &name) {
                Some(b) => doc_bands(b, &format!("limit {name}'s document"))?,
                None => vec![],
            };
            deps.push(Dependence {
                pointer,
                bands,
                row_shapes,
            });
        }
        // The named absolute tolerances: the subcycle's own, then its child's
        // leaves'. A name's document is over its own index sets, so a value
        // without a group set reads a written state only at every group.
        for c in std::iter::once(n).chain(child.leaves()) {
            let mut seen = BTreeSet::new();
            for (pointer, _, v) in crate::abstol::named(c) {
                if !seen.insert(v) {
                    continue;
                }
                let bands = match observed_doc("abstol", v) {
                    Some(b) => doc_bands(b, &format!("the absolute tolerance {v}'s document"))?,
                    None => vec![],
                };
                let row_shapes = BTreeMap::from([(
                    crate::algebraic::frozen_state(1),
                    crate::abstol::value_shape(info, v),
                )]);
                deps.push(Dependence {
                    pointer,
                    bands,
                    row_shapes,
                });
            }
        }
        check_coupling(n.id(), &group, &written, &deps, info)?;
    }
    Ok(())
}

/// The run config's `sampling_scale` (§5.5.1, D152): each key must be a
/// state of the flattened model, in code-point order (`name_unresolved`,
/// `name_wrong_kind` at `/sampling_scale/<key>`). The schema makes each
/// value a positive number.
fn check_sampling_scale(rc: &RunConfig, info: &ModelInfo) -> Result<BTreeMap<String, f64>> {
    let mut out = BTreeMap::new();
    let Some(m) = rc.at("/sampling_scale").and_then(Value::as_object) else {
        return Ok(out);
    };
    let mut keys: Vec<&String> = m.keys().collect();
    keys.sort();
    for k in keys {
        let at = crate::error::ptr("/sampling_scale", k);
        if !info.is_name(k) {
            return Err(refuse(
                codes::NAME_UNRESOLVED,
                at,
                format!("sampling_scale key {k} is not a name of the flattened model"),
            ));
        }
        if !info.is_state(k) {
            return Err(refuse(
                codes::NAME_WRONG_KIND,
                at,
                format!("sampling_scale key {k} is not a state of the flattened model"),
            ));
        }
        let s = m[k]
            .as_f64()
            .ok_or_else(|| internal(format!("sampling_scale {k} is not a number")))?;
        out.insert(k.clone(), s);
    }
    Ok(out)
}

/// `forcing_without_scale` (§4.1): every used data-fed parameter needs a
/// `default` that is nonzero at every element; the first that has none, in
/// code-point order, is refused.
fn check_forcing_scale(info: &ModelInfo) -> Result<()> {
    for name in &info.used {
        let why = match info.default_column_major(name) {
            None if info.flat.parameters[name].default.is_none() => "has no default",
            None => "has a default that does not fit its shape",
            Some(d) if d.contains(&0.0) => "has a default with a zero element",
            Some(_) => continue,
        };
        return Err(refuse(
            codes::FORCING_WITHOUT_SCALE,
            "/model",
            format!(
                "the used data-fed parameter {name} {why}, so the planner's checks have no scale to sample it around"
            ),
        ));
    }
    Ok(())
}

/// The data-fed parameters an operator's Jacobian document reads: those a
/// band coefficient references, directly or through observed definitions
/// (§5.5.2), sorted.
pub fn jacobian_forcing(info: &ModelInfo, st: &Structure) -> Vec<String> {
    let mut names = BTreeSet::new();
    for en in &st.bands {
        names.extend(info.names_in(&en.band.coef));
    }
    info.close_over_observeds(&names)
        .into_iter()
        .filter(|n| info.data_fed.contains_key(n))
        .collect()
}

/// The `alg` each leaf gives, when it is not `"auto"`, by node id.
fn given_algs(root: &Node) -> BTreeMap<String, String> {
    root.leaves()
        .into_iter()
        .filter_map(|n| {
            let a = n.value.get("alg").and_then(Value::as_str)?;
            (a != "auto").then(|| (n.id().to_string(), a.to_string()))
        })
        .collect()
}

impl Planned {
    /// The plan's `time` (§7.2).
    pub fn time_json(&self) -> Value {
        json!({"start": self.interval.start, "end": self.interval.end})
    }

    /// An operator's `terms` (§5.1.4).
    pub fn terms_json(&self, op: &Operator) -> Value {
        Value::Array(
            op.terms
                .iter()
                .map(|&i| {
                    let t = &self.terms[i];
                    json!({
                        "variable": t.variable,
                        "contribution": t.contribution,
                        "summand": t.summand,
                        "provenance": t.provenance,
                        "locality": self.term_localities[i].class.as_str(),
                    })
                })
                .collect(),
        )
    }

    /// An operator's `locality` (§5.2.4): the class, with `radius` on every
    /// horizontal axis for a stencil operator.
    pub fn locality_json(&self, op: &Operator) -> Value {
        let mut out = Map::new();
        out.insert("class".into(), json!(op.locality.class.as_str()));
        if op.locality.class == Class::Stencil {
            let radius: Map<String, Value> = op
                .locality
                .radius
                .iter()
                .map(|(k, (lo, up))| (k.clone(), json!([lo, up])))
                .collect();
            out.insert("radius".into(), Value::Object(radius));
        }
        Value::Object(out)
    }

    /// An operator's entry in `operators` (§3): `kind`, `locality`,
    /// `writes`, `reads`, `terms`, `structure` and `stiffness`.
    pub fn operator_json(&self, name: &str) -> Value {
        let op = &self.operators[name];
        let mut out = Map::new();
        if op.is_algebraic() {
            out.insert("kind".into(), json!("algebraic"));
            out.insert("locality".into(), self.locality_json(op));
            out.insert("writes".into(), json!(op.writes));
            out.insert("reads".into(), json!(op.reads));
            if !op.forcing.is_empty() {
                out.insert("forcing".into(), json!(op.forcing));
            }
            let rs: Vec<Value> = op
                .residuals
                .iter()
                .zip(&op.pairing)
                .map(|(r, z)| json!({"id": r.id, "origin": r.origin, "unknown": z}))
                .collect();
            out.insert("residuals".into(), Value::Array(rs));
            if let Some(b) = crate::algebraic::bounds_json(&self.model, op) {
                out.insert("bounds".into(), b);
            }
            // §6.5: the frozen observeds, in order (D125).
            if !op.frozen.is_empty() {
                out.insert("frozen".into(), json!(op.frozen));
                // D245: the frozen residual document also gives G.
                if op.frozen_gives_residual {
                    out.insert("frozen_gives_residual".into(), json!(true));
                }
            }
            // §6.13 (D251): the solve-invariant observeds.
            if !op.invariant.is_empty() {
                out.insert("invariant".into(), json!(op.invariant));
            }
            out.insert("structure".into(), self.structures[name].to_json());
            if let Some(fb) = self.frozen_bands.get(name) {
                out.insert("frozen_bands".into(), Value::Array(fb.clone()));
            }
            // §6.6: the parameter products' inputs and outputs (D127).
            if let Some(ios) = self.products.get(name) {
                for (k, io) in ios {
                    out.insert(k.clone(), io.clone());
                }
            }
            return Value::Object(out);
        }
        out.insert("kind".into(), json!("rhs"));
        out.insert("locality".into(), self.locality_json(op));
        out.insert("writes".into(), json!(op.writes));
        out.insert("reads".into(), json!(op.reads));
        // §7.8: the states its documents are evaluated for, one at a time.
        if let Some(a) = self.applied.get(name) {
            out.insert(
                "applied".into(),
                json!({"state": a.state, "states": a.states}),
            );
            let once = self.held_once.get(name).filter(|x| !x.is_empty());
            if let Some(once) = once {
                out["applied"]["held_once"] = json!(once);
            }
        }
        if !op.forcing.is_empty() {
            out.insert("forcing".into(), json!(op.forcing));
        }
        // §5.4.1 (D165): the held observeds, in order.
        if let Some(h) = self.held.get(name) {
            out.insert("held".into(), json!(h));
        }
        // D177: the held observeds it takes a substep late.
        if let Some(l) = self.lagged.get(name) {
            out.insert("lagged".into(), json!(l));
        }
        // D177: and those it takes from the end of the last substep.
        if let Some(c) = self.carried.get(name) {
            out.insert("carried".into(), json!(c));
        }
        // D178: the held observeds it takes at their mean over the stage's
        // substeps.
        if let Some(a) = self.averaged.get(name) {
            out.insert("averaged".into(), json!(a));
        }
        // D181: and those it takes at the step's start state.
        if let Some(a) = self.step_start.get(name) {
            out.insert("step_start".into(), json!(a));
        }
        out.insert("terms".into(), self.terms_json(op));
        out.insert("structure".into(), self.structures[name].to_json());
        out.insert("stiffness".into(), self.stiffness[name].to_json());
        // §6.6 (M4): a right-hand-side operator's parameter product.
        if let Some(ios) = self.products.get(name) {
            for (k, io) in ios {
                out.insert(k.clone(), io.clone());
            }
        }
        Value::Object(out)
    }

    /// An operator's stiffness: rules 1–3, else the Gershgorin bound, which
    /// is known only with the structure `facts`.
    fn stiffness_of(&self, name: &str, facts: Option<&StructureFacts>) -> Option<bool> {
        self.stiffness
            .get(name)
            .filter(|s| s.source != StiffnessSource::Gershgorin || facts.is_some())
            .map(|s| s.stiff)
    }

    /// What §5.5.3 needs to know about a leaf.
    pub fn leaf_facts(&self, n: &Node, facts: Option<&StructureFacts>) -> LeafFacts {
        let names: Vec<String> = match &n.kind {
            Kind::Leaf { ops, .. } => ops.clone(),
            _ => vec![],
        };
        let ops: Vec<(String, Class)> = names
            .iter()
            .map(|o| (o.clone(), self.operators[o].locality.class))
            .collect();
        let stiffs: Option<Vec<bool>> = names.iter().map(|o| self.stiffness_of(o, facts)).collect();
        let stiff_column_ops: Option<Vec<String>> = ops
            .iter()
            .filter(|(_, c)| *c == Class::Column)
            .map(|(o, _)| self.stiffness_of(o, facts).map(|s| (o.clone(), s)))
            .collect::<Option<Vec<_>>>()
            .map(|v| v.into_iter().filter(|(_, s)| *s).map(|(o, _)| o).collect());
        // The iteration matrix also has diagonal entries for frozen-only states.
        let mut states = settings::leaf_states(n, &self.operators);
        for (op, _) in schedule::frozen_ops(n) {
            states.extend(self.operators[&op].writes.iter().cloned());
        }
        states.sort_unstable();
        states.dedup();
        let shapes: BTreeSet<&Vec<String>> = states.iter().map(|s| &self.model.shapes[s]).collect();
        let uniform_shapes = shapes.len() <= 1;
        // D179: the cell axes the operators' cell blocks name, and whether
        // every leaf state holds each of them at one dimension, with the
        // same extents.
        let named: BTreeSet<&Vec<String>> = names
            .iter()
            .filter_map(|o| {
                facts
                    .and_then(|f| f.cell_axes.get(o))
                    .and_then(Option::as_ref)
            })
            .collect();
        let blocks_diagonal = named.is_empty();
        let cell_block_shapes = facts.is_some()
            && named.len() == 1
            && named.first().is_some_and(|axes| {
                let exts: BTreeSet<Option<Vec<i64>>> = states
                    .iter()
                    .map(|s| {
                        let sh = &self.model.shapes[s];
                        axes.iter()
                            .map(|a| {
                                (sh.iter().filter(|x| *x == a).count() == 1)
                                    .then(|| self.model.index_sets[a])
                            })
                            .collect()
                    })
                    .collect();
                exts.len() == 1 && !exts.contains(&None)
            });
        let block_size = facts.map(|f| {
            if !names
                .iter()
                .all(|o| f.block_vars.get(o).is_some_and(Option::is_some))
            {
                return None;
            }
            if cell_block_shapes {
                let axes = named.first().expect("one set of cell axes");
                Some(states.iter().fold(0usize, |size, s| {
                    let elements = self.model.shapes[s]
                        .iter()
                        .filter(|a| !axes.contains(a))
                        .fold(1usize, |n, a| {
                            n.saturating_mul(self.model.index_sets[a] as usize)
                        });
                    size.saturating_add(elements)
                }))
            } else {
                Some(states.len())
            }
        });
        LeafFacts {
            class: schedule::leaf_class(n, &self.operators),
            stiff: stiffs.map(|v| v.into_iter().any(|s| s)),
            stiff_column_ops,
            ops,
            reltol: schedule::reltol(n),
            dt_given: n.dt_given(),
            uniform_shapes,
            blocks_diagonal,
            cell_block_shapes,
            block_size,
            depends_on_t: names.iter().any(|o| self.structures[o].depends_on_t),
            coupled: matches!(&n.kind, Kind::Leaf { coupled: true, .. }),
            binds_leaf_dt: schedule::binds_leaf_step(n, &self.operators),
            in_grouped_subcycle: self.schedule.preorder().into_iter().any(|s| {
                crate::groups::is_grouped(s) && n.path.starts_with(&format!("{}.", s.path))
            }),
            lanes_cover: schedule::lanes_uncovered(n, &self.operators, &self.model).is_none(),
            has_cells: crate::settings::leaf_states(n, &self.operators)
                .iter()
                .any(|x| self.model.shapes.get(x).is_some_and(|sh| !sh.is_empty())),
            imex_implicit_columns: n.value.get("alg").and_then(Value::as_str) == Some("IMEXEuler")
                && n.value
                    .get("imex")
                    .and_then(|imex| schedule::imex_partition(imex, &names, &self.operators))
                    .is_some_and(|(_, implicit)| {
                        let cls: Vec<Class> = implicit
                            .iter()
                            .map(|o| self.operators[o].locality.class)
                            .collect();
                        cls.contains(&Class::Column)
                            && cls
                                .iter()
                                .all(|c| matches!(c, Class::Column | Class::Pointwise))
                    }),
        }
    }

    /// The operators whose terms read, themselves or through observeds, a
    /// value of the cells that follows the host's state (§7.8).
    fn reads_following(&self) -> BTreeSet<&String> {
        let following = &self.model.following;
        if following.is_empty() {
            return BTreeSet::new();
        }
        let of = crate::kept::observed_reads(&self.model);
        let reads = |op: &&String| {
            let terms = self.operators[*op].terms.iter();
            let names = terms.flat_map(|i| self.terms[*i].names.iter().cloned());
            !crate::lift::Lift::closure(names, &of).is_disjoint(following)
        };
        self.operators.keys().filter(reads).collect()
    }

    /// A leaf's resolved method (§5.5.3), where the operators `following` read
    /// a value that only a whole field has.
    fn leaf_strategy(
        &self,
        n: &Node,
        facts: Option<&StructureFacts>,
        following: &BTreeSet<&String>,
    ) -> Result<LeafStrategy> {
        let mut value = n.value.clone();
        // A DAE's "auto" method is Rodas4 (spec/run-config.md §4.3).
        if crate::algebraic::is_solving(n, &self.operators)
            && value.get("alg").and_then(Value::as_str).unwrap_or("auto") == "auto"
        {
            value.insert("alg".into(), json!("Rodas4"));
        }
        let mut resolved = strategy::resolve_leaf(
            &Value::Object(value),
            &self.leaf_facts(n, facts),
            &n.pointer,
        )?;
        let scope = n
            .value
            .get("control")
            .and_then(|c| c.get("dt_scope"))
            .and_then(Value::as_str);
        let of_leaf = |of: &dyn Fn(&String) -> bool| {
            matches!(&n.kind, Kind::Leaf { ops, .. } if
                ops.iter().any(of) || schedule::frozen_ops(n).iter().any(|(o, _)| of(o))
            )
        };
        let open = scope.is_none_or(|s| s == "auto");
        if open && of_leaf(&|o| self.held.contains_key(o)) {
            resolved.dt_scope = "global".into();
        }
        if open && resolved.dt_scope == "cell" && of_leaf(&|o| following.contains(o)) {
            // Cells that take the same steps by an explicit method have the
            // same values whether they step alone or not; others do not.
            if !(n.dt_given() && strategy::is_explicit(Some(&resolved.alg))) {
                return Err(refuse(
                    codes::UNSUPPORTED_LIFT,
                    crate::error::ptr(&n.key_ptr("control"), "dt_scope"),
                    format!("each cell of leaf {} would take its own steps, and the leaf reads a lifted value that follows the state of the components that are not lifted, which is evaluated for the whole field at one state; dt_scope \"global\" gives the leaf one step size and one error norm for the field", n.id()),
                ));
            }
            resolved.dt_scope = "global".into();
        }
        Ok(resolved)
    }

    /// The resolved schedule (§7.1) with every leaf's method resolved
    /// (§5.5.3) from `facts`. Every leaf's method, in tree order, and §7.5's
    /// classical-Rosenbrock check for those methods come before anything
    /// else writing the schedule can refuse.
    pub fn resolve_schedule(&self, facts: Option<&StructureFacts>) -> Result<Value> {
        let following = self.reads_following();
        let strategy = |n: &Node| self.leaf_strategy(n, facts, &following);
        let mut algs = BTreeMap::new();
        for n in self.schedule.leaves() {
            algs.insert(n.id().to_string(), strategy(n)?.alg);
        }
        settings::precision(
            &self.run_config,
            &self.model,
            &self.operators,
            &self.schedule,
            &algs,
        )?;
        let algebraic = self.resolved_algebraic()?;
        let mut out = schedule::write(
            &self.schedule,
            &self.model,
            &self.operators,
            &self.maps,
            &strategy,
            &algebraic,
        )?;
        // D213: the states each error-controlled integration leaves out of
        // its error norm, the run's pure outputs.
        let outputs = crate::outputs::pure_outputs(self);
        if !outputs.is_empty() {
            crate::outputs::mark(self, &self.schedule, &mut out, &outputs);
        }
        Ok(out)
    }

    /// The resolved `solve` nodes and DAE `initialize` methods (§7.1), by
    /// node id.
    fn resolved_algebraic(&self) -> Result<BTreeMap<String, Value>> {
        let mut out = BTreeMap::new();
        for n in self.schedule.preorder() {
            if !crate::algebraic::is_solving(n, &self.operators) {
                continue;
            }
            let algs = crate::algebraic::node_algebraic_ops(n, &self.operators);
            let o = algs[0].clone();
            let (meth, solve) = match &n.kind {
                Kind::Solve => (n.value["method"].clone(), true),
                _ => (
                    n.value
                        .get("initialize")
                        .cloned()
                        .unwrap_or_else(crate::algebraic::default_initialize),
                    false,
                ),
            };
            let ls = match meth.get("linsolve").filter(|v| v.as_str() != Some("auto")) {
                Some(g) => strategy::linsolve_object(g),
                // With several algebraic operators no one operator's
                // structure describes the initialization's system: "auto" is
                // dense_lu (§7.1).
                None if algs.len() > 1 => json!({"dense_lu": {}}),
                None => {
                    let st = &self.structures[&o];
                    match (&self.operators[&o].locality.class, &st.block) {
                        (Class::Pointwise, Some(b)) => {
                            // A cell block's size is its element count (D123).
                            let size = b
                                .json
                                .get("elements")
                                .and_then(Value::as_array)
                                .map_or(b.vars.len(), Vec::len);
                            if size <= 16 {
                                json!({"block_lu": {"pivot": true, "refine": 0}})
                            } else {
                                json!({"sparse_block_lu": {"refine": 0}})
                            }
                        }
                        _ => json!({"dense_lu": {}}),
                    }
                }
            };
            let mut resolved = crate::algebraic::resolve_method(&meth, ls);
            crate::algebraic::resolve_l1_by(&self.model, &mut resolved);
            if solve {
                let mut unknowns: Vec<String> = n.value["unknowns"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect();
                unknowns.sort();
                crate::algebraic::resolve_relax_group(&self.model, &unknowns, &mut resolved);
                out.insert(n.id().to_string(), json!({
                    "id": n.id(), "solve": o, "unknowns": unknowns,
                    "warm_start": n.value.get("warm_start").cloned().unwrap_or_else(|| json!("previous")),
                    "method": resolved,
                }));
            } else {
                out.insert(n.id().to_string(), resolved);
            }
        }
        Ok(out)
    }

    /// The operators a Rosenbrock leaf (or `coupled` node) advances, each
    /// with the largest stage count of those methods (§6.6, M4).
    pub fn rosenbrock_stages(&self) -> BTreeMap<String, usize> {
        self.stage_counts(false)
    }

    /// The operators whose reverse step takes second-order products
    /// (§6.6, M4): those a Rosenbrock leaf (or `coupled` node) advances,
    /// with the method's stage count, and those a linearized implicit step
    /// advances, one stage (spec/adjoint.md §4.5: a `BackwardEuler` node
    /// with `implicit_solve: "linearized"`, every operator; an `IMEXEuler`
    /// node with it, the operators of its implicit part). Each has the
    /// largest count.
    pub fn second_order_stages(&self) -> BTreeMap<String, usize> {
        self.stage_counts(true)
    }

    /// The operators that get a state product `vjp_u` (§6.6): those whose
    /// Jacobian no reverse step forms, though it takes `Jᵀw`.
    pub fn state_product_operators(&self) -> BTreeSet<String> {
        fn walk(n: &Value, out: &mut BTreeSet<String>) {
            for k in ["leaf", "coupled"] {
                let Some(ops) = n.get(k) else { continue };
                let Some(alg) = n.get("alg").and_then(Value::as_str) else {
                    continue;
                };
                let names = match ops {
                    Value::String(s) => vec![s.as_str()],
                    Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
                    _ => vec![],
                };
                let implicit: Vec<&str> = n
                    .pointer("/imex/implicit")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect();
                let explicit = |o: &str| match strategy::family(alg) {
                    Some(Family::ExplicitRk) => true,
                    Some(Family::Imex) => !implicit.contains(&o),
                    Some(Family::Theta) => n["theta"].as_f64() == Some(0.0),
                    _ => false,
                };
                out.extend((names.into_iter().filter(|o| explicit(o))).map(str::to_string));
            }
            for k in ["sequence", "strang"] {
                for c in n.get(k).and_then(Value::as_array).into_iter().flatten() {
                    walk(c, out);
                }
            }
            for k in ["subcycle", "every"] {
                if let Some(c) = n.get(k) {
                    walk(c, out);
                }
            }
        }
        let mut out = BTreeSet::new();
        walk(&self.resolved_schedule, &mut out);
        out
    }

    fn stage_counts(&self, include_linearized: bool) -> BTreeMap<String, usize> {
        let mut out = BTreeMap::new();
        fn list(ops: Option<&Value>) -> Vec<String> {
            match ops {
                Some(Value::String(s)) => vec![s.clone()],
                Some(Value::Array(a)) => a
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect(),
                _ => vec![],
            }
        }
        fn walk(n: &Value, include_linearized: bool, out: &mut BTreeMap<String, usize>) {
            for k in ["leaf", "coupled"] {
                let Some(ops) = n.get(k) else { continue };
                let Some(alg) = n.get("alg").and_then(Value::as_str) else {
                    continue;
                };
                let linearized = include_linearized
                    && n.get("implicit_solve").and_then(Value::as_str) == Some("linearized");
                let (names, stages) = if matches!(strategy::family(alg), Some(Family::Rosenbrock)) {
                    let Some(tab) = earthsci_integrator_solvers::tableau::tableau(alg) else {
                        continue;
                    };
                    (list(Some(ops)), tab.stages)
                } else if alg == "BackwardEuler" && linearized {
                    (list(Some(ops)), 1)
                } else if alg == "IMEXEuler" && linearized {
                    (list(n.pointer("/imex/implicit")), 1)
                } else {
                    continue;
                };
                for o in names {
                    let e = out.entry(o).or_insert(0);
                    *e = (*e).max(stages);
                }
            }
            for k in ["sequence", "strang"] {
                for c in n.get(k).and_then(Value::as_array).into_iter().flatten() {
                    walk(c, include_linearized, out);
                }
            }
            for k in ["subcycle", "every"] {
                if let Some(c) = n.get(k) {
                    walk(c, include_linearized, out);
                }
            }
        }
        walk(&self.resolved_schedule, include_linearized, &mut out);
        out
    }

    /// The operators §6.7 gives a time-derivative document: those whose
    /// `structure.depends_on_t` is true that a `leaf` or `coupled` node
    /// whose resolved method is a Rosenbrock method advances (not through
    /// its `frozen` entries alone), in code-point order (D102). The walk is
    /// the schedule's: `sequence` and `strang` children, the `subcycle` and
    /// `every` child.
    pub fn rosenbrock_time_operators(&self) -> Vec<String> {
        let mut out = BTreeSet::new();
        fn walk(n: &Value, out: &mut Vec<(String, Vec<String>)>) {
            for k in ["leaf", "coupled"] {
                let Some(ops) = n.get(k) else { continue };
                let Some(alg) = n.get("alg").and_then(Value::as_str) else {
                    continue;
                };
                let names = match ops {
                    Value::String(s) => vec![s.clone()],
                    Value::Array(a) => a
                        .iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect(),
                    _ => vec![],
                };
                out.push((alg.to_string(), names));
            }
            for k in ["sequence", "strang"] {
                for c in n.get(k).and_then(Value::as_array).into_iter().flatten() {
                    walk(c, out);
                }
            }
            for k in ["subcycle", "every"] {
                if let Some(c) = n.get(k) {
                    walk(c, out);
                }
            }
        }
        let mut nodes = Vec::new();
        walk(&self.resolved_schedule, &mut nodes);
        for (alg, ops) in nodes {
            if matches!(strategy::family(&alg), Some(Family::Rosenbrock)) {
                for o in ops {
                    if self.structures.get(&o).is_some_and(|s| s.depends_on_t) {
                        out.insert(o);
                    }
                }
            }
        }
        out.into_iter().collect()
    }

    /// The canonical DOF order of the flattened model (§4).
    pub fn dofs(&self) -> Dofs {
        Dofs::new(&self.model)
    }

    /// Operator `op`'s band Jacobian at `(u, t)` with the forcing `forcing`,
    /// `u` in canonical order:
    /// its Jacobian document evaluated and scattered with
    /// `structure.bands`, keyed by EarthSciAST's element names (`X[i,j]`).
    /// Every band point is a key, whatever its value: the keys are the band
    /// pattern. For the conformance harness's comparison with the Julia
    /// planner's band values (§8.2).
    /// A held operator's held values at `(u, t)` (§5.4.1), from its
    /// held-values document, with its held states' offsets in `prog`, one of
    /// its documents' programs; empty for an operator without held inputs.
    fn held_at(
        &self,
        op: &str,
        prog: &Program,
        u: &[f64],
        t: f64,
        forcing: &numeric::Forcing,
    ) -> Result<(Vec<usize>, Vec<Vec<f64>>)> {
        let Some(names) = self.held.get(op) else {
            return Ok((Vec::new(), Vec::new()));
        };
        let bytes = self.documents[op]
            .extra
            .iter()
            .find(|(k, _)| *k == "held")
            .map(|(_, b)| b)
            .ok_or_else(|| internal(format!("operator {op} has no held-values document")))?;
        let doc: Value = serde_json::from_slice(bytes).map_err(internal)?;
        let h = numeric::Held::new(
            &doc,
            (self.interval.start, self.interval.end),
            &self.dofs(),
            names.clone(),
        )
        .map_err(internal)?;
        let vals = h.values(u, t, forcing).map_err(internal)?;
        let offs = h.offsets_in(prog).map_err(internal)?;
        Ok((offs, vals))
    }

    pub fn band_jacobian_at(
        &self,
        op: &str,
        u: &[f64],
        t: f64,
        forcing: &numeric::Forcing,
    ) -> Result<BTreeMap<(String, String), f64>> {
        let docs = self
            .documents
            .get(op)
            .ok_or_else(|| internal(format!("no operator {op}")))?;
        let bytes = self
            .unkept
            .get(op)
            .and_then(|(j, _)| j.as_ref())
            .or(docs.jacobian.as_ref())
            .ok_or_else(|| {
                internal(format!(
                    "operator {op} runs only frozen and has no Jacobian document (D151)"
                ))
            })?;
        let doc: Value = serde_json::from_slice(bytes).map_err(internal)?;
        let dofs = self.dofs();
        let prog = Program::new(&doc, (self.interval.start, self.interval.end), &dofs)
            .map_err(internal)?;
        let names = dofs.element_names();
        let st = &self.structures[op];
        let (bands, ops) = (st.jacobian_bands(), &st.operators);
        let mut out: BTreeMap<(String, String), f64> = numeric::pattern(&dofs, bands, ops)
            .map_err(internal)?
            .keys()
            .map(|(r, c)| ((names[*r].clone(), names[*c].clone()), 0.0))
            .collect();
        let (offs, vals) = self.held_at(op, &prog, u, t, forcing)?;
        let jb = numeric::band_jacobian(
            &prog,
            &dofs,
            bands,
            ops,
            u,
            t,
            forcing,
            &numeric::held_extra(&offs, &vals),
        )
        .map_err(internal)?;
        for ((r, c), v) in jb {
            out.insert((names[r].clone(), names[c].clone()), v);
        }
        Ok(out)
    }

    /// The planner's `f_t` of operator `op` from its time-derivative
    /// document at `(u, t)` with forcing `forcing`, by row element name, for
    /// every row a time band writes (the cells of its `rows` region): the
    /// rows a band-value file's `time_entries` list (§8.1, §8.2). Empty for an
    /// operator without a time-derivative document.
    pub fn time_derivative_at(
        &self,
        op: &str,
        u: &[f64],
        t: f64,
        forcing: &numeric::Forcing,
    ) -> Result<BTreeMap<String, f64>> {
        let docs = self
            .documents
            .get(op)
            .ok_or_else(|| internal(format!("no operator {op}")))?;
        let unkept = self.unkept.get(op).and_then(|(_, t)| t.as_ref());
        let (Some(bytes), Some(tb)) = (
            unkept.or(docs.time_derivative.as_ref()),
            &self.structures[op].time_bands,
        ) else {
            return Ok(BTreeMap::new());
        };
        let doc: Value = serde_json::from_slice(bytes).map_err(internal)?;
        let dofs = self.dofs();
        let prog = Program::new(&doc, (self.interval.start, self.interval.end), &dofs)
            .map_err(internal)?;
        let (offs, vals) = self.held_at(op, &prog, u, t, forcing)?;
        let ft = numeric::time_derivative(
            &prog,
            &dofs,
            tb,
            u,
            t,
            forcing,
            &numeric::held_extra(&offs, &vals),
        )
        .map_err(internal)?;
        let names = dofs.element_names();
        let mut out = BTreeMap::new();
        for en in tb {
            let mut rows = Vec::new();
            numeric::band_points(en, &self.structures[op].operators, &mut |cell, _, _| {
                rows.push(cell.to_vec())
            })
            .map_err(internal)?;
            for cell in rows {
                if let Some(r) = dofs.dof(&en.u, &cell) {
                    out.insert(names[r].clone(), ft[r]);
                }
            }
        }
        Ok(out)
    }

    /// The path of a derived document relative to the plan directory.
    pub fn derived_path(op: &str, kind: &str) -> String {
        format!("derived/{op}.{kind}.esm")
    }

    /// `derived` (§7.7): every document by path, with its kind, operator
    /// and the hash of the bytes written.
    pub fn derived_json(&self) -> Value {
        let mut out = Map::new();
        for (path, kind, op, bytes) in &self.observed_docs {
            let mut entry = json!({"kind": kind, "sha256": settings::sha256_hex(bytes)});
            // The state document belongs to no operator (§6.11).
            if !op.is_empty() {
                entry["operator"] = json!(op);
            }
            out.insert(path.clone(), entry);
        }
        for (op, d) in &self.documents {
            for (kind, bytes) in d.kinds() {
                out.insert(
                    Self::derived_path(op, kind),
                    json!({"kind": kind, "operator": op, "sha256": settings::sha256_hex(bytes)}),
                );
            }
        }
        Value::Object(out)
    }

    /// The whole `plan.json` (§3).
    pub fn plan_json(&self) -> Value {
        let mut out = Map::new();
        // Only a plan of a recorded lift is of the later version (§7.8).
        let version = match &self.model.lift {
            Some(_) => crate::runconfig::LIFTS_VERSION,
            None => crate::runconfig::SPEC_VERSION,
        };
        out.insert("esm_integrator".into(), json!(version));
        out.insert("inputs".into(), self.inputs.clone());
        out.insert("time".into(), self.time_json());
        let mut ops: Map<String, Value> = self
            .operators
            .keys()
            .map(|n| (n.clone(), self.operator_json(n)))
            .collect();
        ops.extend(self.maps.iter().map(|(n, e)| (n.clone(), e.clone())));
        ops.extend(self.mapped.iter().map(|(n, e)| (n.clone(), e.clone())));
        out.insert("operators".into(), Value::Object(ops));
        if !self.model.used.is_empty() {
            let forcing: Map<String, Value> = self
                .model
                .used
                .iter()
                .map(|n| (n.clone(), self.model.data_fed[n].to_json()))
                .collect();
            out.insert("forcing".into(), Value::Object(forcing));
        }
        out.insert("schedule".into(), self.resolved_schedule.clone());
        out.insert("step".into(), self.step.clone());
        if let Some(output) = &self.output {
            out.insert("output".into(), json!(output));
        }
        if let Some(restart) = &self.restart {
            out.insert("restart".into(), json!(restart));
        }
        out.insert("partition".into(), self.partition.clone());
        out.insert("precision".into(), self.precision.clone());
        // The stepper (run-config §7.5, D202), copied when the run config
        // names one, so a plan without it is unchanged.
        if let Some(b) = self.run_config.at("/backend") {
            out.insert("backend".into(), b.clone());
        }
        if let Some(c) = &self.checkpoint_schedule {
            out.insert("checkpoint_schedule".into(), c.clone());
        }
        if let Some(g) = &self.gradient_output {
            out.insert("gradient_output".into(), g.clone());
        }
        if let Some(ic) = &self.initial_condition {
            out.insert("initial_condition".into(), ic.clone());
        }
        if let Some(kept) = &self.kept {
            out.insert("kept".into(), json!(kept));
        }
        if let Some(handed) = &self.handed {
            out.insert("handed".into(), json!(handed));
        }
        if let Some(lift) = &self.model.lift {
            let mut lifts = lift.to_json();
            if let Some(host) = &self.host {
                lifts[0]["pieces"] = crate::sides::pieces_json(&host.pieces);
                if let Some(following) = &host.following {
                    lifts[0]["following"] = following.clone();
                }
                lifts[0]["host"] = host.plan.plan_json();
            }
            out.insert("lifts".into(), lifts);
        }
        out.insert("derived".into(), self.derived_json());
        out.insert("validation".into(), Value::Array(self.validation.clone()));
        Value::Object(out)
    }

    /// `plan.json`'s bytes: RFC 8785 (§2.1).
    pub fn plan_bytes(&self) -> Result<Vec<u8>> {
        crate::jcs::to_string(&self.plan_json())
            .map(String::into_bytes)
            .map_err(PlanError::Internal)
    }

    /// Writes the plan directory `dir` (§1): `plan.json`, `derived/*.esm`
    /// and `plan.report.json`. Removes obsolete derived documents whose
    /// contents still match the previous plan's manifest.
    pub fn write(&self, dir: &Path) -> Result<()> {
        write_files(dir, self.files()?)
    }

    /// The plan directory's files (§1), by their paths relative to it:
    /// `plan.json`, `derived/*.esm` and `plan.report.json`, the bytes
    /// [`write`](Self::write) writes.
    pub fn files(&self) -> Result<BTreeMap<String, Vec<u8>>> {
        let mut out = BTreeMap::new();
        out.insert("plan.json".to_string(), self.plan_bytes()?);
        for (op, d) in &self.documents {
            for (kind, bytes) in d.kinds() {
                out.insert(Self::derived_path(op, kind), bytes.to_vec());
            }
        }
        for (path, _, _, bytes) in &self.observed_docs {
            out.insert(path.clone(), bytes.clone());
        }
        if let Some(host) = &self.host {
            for (path, bytes) in host.plan.files()? {
                if !path.starts_with("derived/") {
                    continue;
                }
                let path = crate::lift::host_path(&path);
                if out.insert(path.clone(), bytes).is_some() {
                    return Err(internal(format!(
                        "two documents of the plan are named {path}"
                    )));
                }
            }
        }
        let report = serde_json::to_vec_pretty(&self.report).map_err(internal)?;
        out.insert("plan.report.json".to_string(), report);
        Ok(out)
    }
}

/// A planner pass (spec/run-config.md §7.6): it rewrites the planned
/// documents in place and may add documents; each decides from the run
/// config whether it runs (its `passes` switch and what it is refused
/// with).
type Pass = fn(&mut Planned, &BTreeMap<String, Value>) -> std::result::Result<(), String>;

/// The planner's optimization passes, by their `passes` name, in the order
/// they run.
pub const PASSES: [(&str, Pass); 3] = [
    ("handed_observeds", hand_on_observeds),
    ("solve_invariants", solve_invariants),
    ("kept_observeds", keep_observeds),
];

/// §6.14 (D262): rewrites the documents that read an observed another
/// document of their sequence computes at a state that agrees on what it
/// reads, to read it from the span's handed document, which joins
/// `observed_docs`.
fn hand_on_observeds(
    planned: &mut Planned,
    _: &BTreeMap<String, Value>,
) -> std::result::Result<(), String> {
    if !crate::handed::enabled(&planned.run_config.value) {
        return Ok(());
    }
    let changeable = crate::kept::changeable_parameters(
        &planned.model,
        &planned.run_config.value,
        &planned.resolved_schedule,
        &planned.maps,
    );
    let mut writes: BTreeMap<String, Vec<String>> = planned
        .operators
        .iter()
        .map(|(n, o)| (n.clone(), o.writes.clone()))
        .collect();
    for (n, e) in planned.maps.iter().chain(planned.mapped.iter()) {
        let w = e["writes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        writes.insert(n.clone(), w);
    }
    let writes_of = |n: &str| writes.get(n).cloned();
    let adaptive = crate::handed::adaptive_operators(&planned.resolved_schedule);
    let mut docs: Vec<crate::handed::Doc<'_>> = Vec::new();
    for (op, d) in planned.documents.iter_mut() {
        // §6.14: only a right-hand-side document reads handed values. Its
        // Jacobian and time-derivative documents were built from it before
        // the pass and keep their own observeds; a leaf whose method uses
        // its Jacobian does not read them (handed::node_docs).
        if d.rhs_kind != "rhs" {
            continue;
        }
        // One document for several states (§7.8): what it reads differs
        // between them.
        if planned.applied.contains_key(op) {
            continue;
        }
        // An operator of an adaptive leaf with switching surfaces and no
        // held inputs has switching documents built from its right-hand side.
        if adaptive.contains(op)
            && !planned.held.contains_key(op)
            && crate::handed::may_switch(&d.rhs)
        {
            continue;
        }
        docs.push(crate::handed::Doc {
            path: Planned::derived_path(op, d.rhs_kind),
            kind: d.rhs_kind,
            bytes: &mut d.rhs,
        });
    }
    for (path, kind, _, bytes) in planned.observed_docs.iter_mut() {
        docs.push(crate::handed::Doc {
            path: path.clone(),
            kind,
            bytes,
        });
    }
    let schedule = planned.resolved_schedule.clone();
    let outcome = crate::handed::apply(
        &planned.model,
        &changeable,
        &crate::handed::Walk {
            schedule: &schedule,
            step: &planned.step,
            tspan: (planned.interval.start, planned.interval.end),
            cuts: &planned.cuts,
        },
        &writes_of,
        &mut docs,
    )?;
    if let Some(o) = outcome {
        for (path, bytes) in o.documents {
            planned
                .observed_docs
                .push((path, crate::handed::HANDED_KIND, String::new(), bytes));
        }
        planned.handed = Some(o.entries);
    }
    Ok(())
}

/// §6.13 (D251): rewrites each solved algebraic operator's residual and
/// frozen residual documents to read its solve-invariant observeds from its
/// invariant document, which joins its documents.
fn solve_invariants(
    planned: &mut Planned,
    _: &BTreeMap<String, Value>,
) -> std::result::Result<(), String> {
    if !crate::invariant::enabled(&planned.run_config.value) {
        return Ok(());
    }
    // The kept observeds are the pass of kept observeds' when it runs.
    let params = if crate::kept::enabled(&planned.run_config.value) {
        let changeable = crate::kept::changeable_parameters(
            &planned.model,
            &planned.run_config.value,
            &planned.resolved_schedule,
            &planned.maps,
        );
        crate::kept::parameter_observeds(&planned.model, &changeable)
    } else {
        BTreeSet::new()
    };
    let solved = crate::invariant::solved_operators(&planned.resolved_schedule);
    for (name, solved) in &solved {
        let Some(op) = planned.operators.get(name).filter(|o| o.is_algebraic()) else {
            continue;
        };
        let Some(d) = planned.documents.get_mut(name) else {
            continue;
        };
        let unknowns: BTreeSet<String> = op.writes.iter().cloned().collect();
        let candidates = crate::invariant::invariant_observeds(
            &planned.model,
            &unknowns,
            &solved.scaled,
            &params,
        );
        // D269: inside a grouped subcycle, only observeds read at their own
        // group's elements.
        let group = solved.groups.iter().flatten().cloned().collect();
        let candidates =
            crate::invariant::local_to_groups(&planned.model, name, &candidates, &group)?;
        let mut docs: Vec<(&str, &mut Vec<u8>)> = vec![(d.rhs_kind, &mut d.rhs)];
        for (kind, bytes) in d.extra.iter_mut() {
            docs.push((kind, bytes));
        }
        if let Some((names, bytes)) = crate::invariant::apply(
            &planned.model,
            name,
            &candidates,
            &solved.groups,
            (planned.interval.start, planned.interval.end),
            &mut docs,
        )? {
            d.extra.push((crate::invariant::INVARIANT_KIND, bytes));
            planned
                .operators
                .get_mut(name)
                .expect("found above")
                .invariant = names;
        }
    }
    Ok(())
}

/// §6.12 (D250): rewrites the eligible documents of `planned` to read the
/// kept observeds from the kept document, which joins `observed_docs`.
fn keep_observeds(
    planned: &mut Planned,
    rhs_docs: &BTreeMap<String, Value>,
) -> std::result::Result<(), String> {
    if !crate::kept::enabled(&planned.run_config.value) {
        return Ok(());
    }
    let changeable = crate::kept::changeable_parameters(
        &planned.model,
        &planned.run_config.value,
        &planned.resolved_schedule,
        &planned.maps,
    );
    let mut unkept: BTreeMap<String, Unkept> = planned
        .documents
        .keys()
        .map(|op| (op.clone(), (None, None)))
        .collect();
    let mut docs: Vec<crate::kept::Doc<'_>> = Vec::new();
    for ((name, d), (bj, bt)) in planned.documents.iter_mut().zip(unkept.values_mut()) {
        let rhs = &rhs_docs[name];
        docs.push(crate::kept::Doc {
            kind: d.rhs_kind,
            bytes: &mut d.rhs,
            derivative_rhs: None,
            before: None,
        });
        if let Some(j) = d.jacobian.as_mut() {
            docs.push(crate::kept::Doc {
                kind: d.jacobian_kind,
                bytes: j,
                derivative_rhs: Some(rhs),
                before: Some(bj),
            });
        }
        if let Some(t) = d.time_derivative.as_mut() {
            docs.push(crate::kept::Doc {
                kind: "time_derivative",
                bytes: t,
                derivative_rhs: Some(rhs),
                before: Some(bt),
            });
        }
        for (kind, bytes) in d.extra.iter_mut() {
            docs.push(crate::kept::Doc {
                kind,
                bytes,
                derivative_rhs: None,
                before: None,
            });
        }
    }
    for (_, kind, _, bytes) in planned.observed_docs.iter_mut() {
        docs.push(crate::kept::Doc {
            kind,
            bytes,
            derivative_rhs: None,
            before: None,
        });
    }
    if let Some((kept, bytes)) = crate::kept::apply(&planned.model, &changeable, &mut docs)? {
        planned.observed_docs.push((
            crate::kept::KEPT_DOCUMENT.to_string(),
            crate::kept::KEPT_KIND,
            String::new(),
            bytes,
        ));
        planned.kept = Some(kept);
        unkept.retain(|_, (j, t)| j.is_some() || t.is_some());
        planned.unkept = unkept;
    }
    Ok(())
}

/// §6.9 (D165): the held-values document of operator `name` holding the
/// observeds `held`: §6.5's frozen residual document of them, `FrozenEval.
/// frozen_k` the `k`-th held observed.
fn held_values_document(info: &ModelInfo, name: &str, held: &[String]) -> Value {
    let extra: Vec<(String, Value, Value)> = held
        .iter()
        .enumerate()
        .map(|(k, o)| {
            (
                crate::algebraic::frozen_state(k + 1),
                crate::algebraic::frozen_declaration(info, o),
                crate::algebraic::frozen_rhs(info, o),
            )
        })
        .collect();
    let refs: BTreeSet<String> = held.iter().cloned().collect();
    derived::frozen_residual_document(info, name, &extra, &refs)
}

/// The observeds of `held` that are the same for every state `a` stands for.
fn held_once(info: &ModelInfo, a: &earthsci_ast::AppliedOperators, held: &[String]) -> Vec<String> {
    let reads = |x: &String| {
        crate::model::reads_through(&info.flat, &[], std::slice::from_ref(x)).contains(&a.state)
    };
    held.iter().filter(|x| !reads(x)).cloned().collect()
}

/// The held-values documents of an operator evaluated for several states: of
/// the inputs that depend on the state, and of the others (§7.8).
fn held_for_several(
    info: &ModelInfo,
    name: &str,
    a: &earthsci_ast::AppliedOperators,
    held: &BTreeMap<String, Vec<String>>,
    averaged: &BTreeMap<String, Vec<String>>,
    step_start: &BTreeMap<String, Vec<String>>,
) -> Vec<(&'static str, Vec<u8>)> {
    let mut out = Vec::new();
    let Some(all) = held.get(name) else {
        return out;
    };
    let once = held_once(info, a, all);
    let parts = [
        (false, ["held", "averaged", "step_start"]),
        (true, ["held_once", "averaged_once", "step_start_once"]),
    ];
    for (shared, kinds) in parts {
        let [all, avg, start] = [held, averaged, step_start].map(|lists| {
            let mut mine = lists.get(name).cloned().unwrap_or_default();
            mine.retain(|x| once.contains(x) == shared);
            mine
        });
        let mixed = !avg.is_empty() && !start.is_empty();
        for (kind, names) in kinds.into_iter().zip([all, avg, start]) {
            if !names.is_empty() && (mixed || kind == kinds[0]) {
                let doc = held_values_document(info, name, &names);
                out.push((kind, derived::to_bytes(&doc)));
            }
        }
    }
    out
}

/// Writes a plan directory's `files` ([`Planned::files`]) into `dir`:
/// each file, then `plan.json` last, removing the derived files of the plan
/// it replaces that this one does not write.
fn write_files(dir: &Path, mut files: BTreeMap<String, Vec<u8>>) -> Result<()> {
    let io = |e: io::Error| PlanError::Io(format!("{}: {e}", dir.display()));
    let manifest = files
        .remove("plan.json")
        .ok_or_else(|| internal("a plan directory without plan.json"))?;
    let manifest_path = dir.join("plan.json");
    let previous: Value = match fs::read(&manifest_path) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Value::Null,
        Err(e) => return Err(io(e)),
    };
    fs::create_dir_all(dir.join("derived")).map_err(io)?;
    for (path, bytes) in &files {
        fs::write(dir.join(path), bytes).map_err(io)?;
    }
    remove_stale_derived(dir, &previous, &files).map_err(io)?;
    fs::write(manifest_path, manifest).map_err(io)?;
    Ok(())
}

/// Remove only direct, unmodified derived files owned by the old manifest.
fn remove_stale_derived(
    dir: &Path,
    previous: &Value,
    current: &BTreeMap<String, Vec<u8>>,
) -> io::Result<()> {
    let own = previous["derived"].as_object().into_iter().flatten();
    let own = own.map(|(path, entry)| (path.clone(), entry));
    // §7.8: the documents of a lift's host.
    let host = previous["lifts"][0]["host"]["derived"].as_object();
    let host = host.into_iter().flatten();
    let host = host
        .filter(|(path, _)| path.starts_with("derived/"))
        .map(|(path, entry)| (crate::lift::host_path(path), entry));
    let derived: Vec<(String, &Value)> = own.chain(host).collect();
    if !fs::symlink_metadata(dir.join("derived"))?.is_dir() {
        return Ok(());
    }
    let mut buffer = [0; 8192];
    for (path, entry) in derived {
        let Some(name) = path.strip_prefix("derived/") else {
            continue;
        };
        if name.contains(['/', '\\']) || !name.ends_with(".esm") || current.contains_key(&path) {
            continue;
        }
        let Some(expected) = entry["sha256"].as_str() else {
            continue;
        };
        let path = dir.join(&path);
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => continue,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        }
        let mut source = fs::File::open(&path)?;
        let mut hash = Sha256::new();
        loop {
            let length = source.read(&mut buffer)?;
            if length == 0 {
                break;
            }
            hash.update(&buffer[..length]);
        }
        let actual: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if actual == expected {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

/// §7.6, spec/run-config.md §8 rule 11 (D286): refuses a data-fed parameter
/// `forcing` (a `forcing:` entry's match) that a reader without a forcing
/// product reads, as the author's schedule or equations call for it: an
/// `ic` equation, an algebraic operator's residual (a `solve` node's), or
/// an operator's held-values document (held inputs of the author's
/// splitting, §5.4.1). The optimization passes that move a reader into
/// another document (kept, handed) do not run with `adjoint`, so they
/// never decide this. The pointer is the first `wrt` entry that matches
/// the parameter.
/// The derived documents of the initial condition (§6.15, D287).
pub const INITIAL_DOCUMENT: &str = "derived/initial-condition.rhs.esm";
pub const INITIAL_VJP_DOCUMENT: &str = "derived/initial-condition.vjp.esm";
pub const INITIAL_VJP_FORCING_DOCUMENT: &str = "derived/initial-condition.vjp_forcing.esm";

/// §6.15 (D287): when an `ic` equation reads (through observeds, as D280
/// follows build-time reads) a parameter, field or data-fed parameter of
/// `adjoint.wrt`, the initial-condition document, built from the first
/// right-hand-side operator's document, and its `vjp` products on the
/// parameters axis (the parameters and fields it reads) and on the forcing
/// axis (the data-fed parameters it reads), with the plan's
/// `initial_condition` entry. A plan whose `ic` equations read nothing of
/// `wrt` gets none, so it is unchanged. An `ic` equation that reads a state
/// whose own `ic` equation reads something of `wrt` is refused
/// (`unsupported_ic_adjoint`): its initial value's dependence would pass
/// through that state.
fn initial_condition(
    planned: &mut Planned,
    rhs_docs: &BTreeMap<String, Value>,
    wrt_params: &[String],
    wrt_forcing: &[String],
) -> Result<()> {
    let info = &planned.model;
    let ic_all = crate::model::ic_reads(&info.flat);
    let params: Vec<String> = wrt_params
        .iter()
        .filter(|p| ic_all.contains(*p))
        .cloned()
        .collect();
    let forcing: Vec<String> = wrt_forcing
        .iter()
        .filter(|p| ic_all.contains(*p))
        .cloned()
        .collect();
    if params.is_empty() && forcing.is_empty() {
        return Ok(());
    }
    if let (Some(w), false) = (
        params.iter().chain(&forcing).next(),
        info.flat.initialization_equations.is_empty(),
    ) {
        return Err(refuse(
            codes::UNSUPPORTED_IC_ADJOINT,
            "/adjoint/wrt",
            format!(
                "{w} is read where the model's states start, and the model has an initialization system (esm-spec §11.4.3): the gradient through the initial condition is not implemented for it (spec/adjoint.md §6.2)"
            ),
        ));
    }
    // Per state with an `ic` equation, what it reads.
    let per: BTreeMap<String, BTreeSet<String>> = info
        .flat
        .field_ics
        .iter()
        .map(|(x, e)| {
            (
                x.clone(),
                crate::model::reads_through(&info.flat, &[e], &[]),
            )
        })
        .collect();
    let wanted = |r: &BTreeSet<String>| -> Option<String> {
        params
            .iter()
            .chain(&forcing)
            .find(|p| r.contains(*p))
            .cloned()
    };
    for (x, r) in &per {
        for y in r.iter().filter(|y| *y != x) {
            if let Some(w) = per.get(y).and_then(wanted) {
                return Err(refuse(
                    codes::UNSUPPORTED_IC_ADJOINT,
                    "/adjoint/wrt",
                    format!(
                        "{w} is read by the ic equation of {y}, whose initial value the ic equation of {x} reads: the gradient through the initial condition is not implemented for it (spec/adjoint.md §6.2)"
                    ),
                ));
            }
        }
    }
    // The first right-hand-side operator's document, or, with none, the
    // right-hand-side document of no terms (as the state document, §6.11).
    let empty;
    let (name, rhs) = match rhs_docs
        .iter()
        .find(|(n, _)| !planned.operators[*n].is_algebraic())
    {
        Some((n, d)) => (n.as_str(), d),
        None => {
            empty = derived::rhs_document(info, "state", &[]);
            ("state", &empty)
        }
    };
    let doc = derived::initial_document(info, rhs)?;
    let failed = |w: &str, m: String| {
        refuse(
            codes::UNSUPPORTED_IC_ADJOINT,
            "/adjoint/wrt",
            format!("{w} is read by an ic equation, whose product could not be built from operator {name}'s document: {m}"),
        )
    };
    let first = params
        .iter()
        .chain(&forcing)
        .next()
        .cloned()
        .unwrap_or_default();
    let view = astdiff::FlatView::of_document(doc.clone()).map_err(|m| failed(&first, m))?;
    let sysview = || {
        view.sysview()
            .map_err(|e| failed(&first, astdiff::astdiff_message(e)))
    };
    let mut entry = Map::new();
    if !params.is_empty() {
        let (d, io) = derived::parameter_product(&sysview()?.with_parameters(Some(&params)))
            .map_err(|e| failed(&params[0], e.to_string()))?;
        planned.observed_docs.push((
            INITIAL_VJP_DOCUMENT.to_string(),
            "initial_vjp",
            String::new(),
            derived::to_bytes(&d),
        ));
        entry.insert("vjp".into(), io);
    }
    if !forcing.is_empty() {
        let (d, io) = derived::forcing_product(&sysview()?, &forcing)
            .map_err(|e| failed(&forcing[0], e.to_string()))?;
        planned.observed_docs.push((
            INITIAL_VJP_FORCING_DOCUMENT.to_string(),
            "initial_vjp_forcing",
            String::new(),
            derived::to_bytes(&d),
        ));
        entry.insert("vjp_forcing".into(), io);
    }
    planned.observed_docs.push((
        INITIAL_DOCUMENT.to_string(),
        "initial",
        String::new(),
        derived::to_bytes(&doc),
    ));
    planned.initial_condition = Some(Value::Object(entry));
    Ok(())
}

fn forcing_readers(planned: &Planned, forcing: &[String]) -> Result<()> {
    let info = &planned.model;
    let mut readers: Vec<(String, String)> = Vec::new();
    for (name, op) in &planned.operators {
        if op.is_algebraic() {
            for f in op
                .forcing
                .iter()
                .filter(|f| forcing.binary_search(f).is_ok())
            {
                readers.push((
                    f.clone(),
                    format!("the residual of algebraic operator {name}"),
                ));
            }
        }
    }
    for (name, held) in &planned.held {
        let reads = crate::model::reads_through(&info.flat, &[], held);
        for f in forcing.iter().filter(|f| reads.contains(*f)) {
            readers.push((f.clone(), format!("the held inputs of operator {name}")));
        }
    }
    let Some((param, reader)) = readers.into_iter().min() else {
        return Ok(());
    };
    let at = planned
        .run_config
        .at("/adjoint/wrt")
        .and_then(Value::as_array)
        .and_then(|ws| {
            ws.iter().position(|w| {
                w.as_str()
                    .and_then(|w| w.strip_prefix("forcing:"))
                    .is_some_and(|p| settings::glob(p, &param))
            })
        })
        .map(|i| format!("/adjoint/wrt/{i}"))
        .unwrap_or_else(|| "/adjoint/wrt".into());
    Err(refuse(
        codes::UNSUPPORTED_FORCING_ADJOINT,
        at,
        format!(
            "{param} is read by {reader}, which has no forcing product: its gradient is not implemented (spec/adjoint.md §6.3)"
        ),
    ))
}
