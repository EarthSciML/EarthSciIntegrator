//! Whole-step XLA (milestones M1 and M2 of `design_whole_step_xla.md`): a
//! schedule of fixed-step explicit Runge–Kutta leaves, plan maps and
//! `split_explicit` nodes, and `sequence` / `strang` nodes of them, run as
//! ONE XLA program per run of steps, with every operator's documents
//! emitted into it as EarthSciAST emission fragments.
//!
//! # What is here
//!
//! - [`StepBackend`]: which stepper a [`RunSpec`] runs, the host's
//!   ([`StepBackend::Host`], the default) or the lowered one
//!   ([`StepBackend::XlaStep`]), chosen by the run config's top-level
//!   `backend` (spec/run-config.md §7.5, D202), which the planner copies into
//!   the plan; a planned run (`esm run`) takes it from there.
//! - [`StepExec`] and [`erk_step`]: the method kernel, written ONCE against
//!   a small backend trait and instantiated twice, on the host
//!   ([`HostExec`], vectors are `Vec<f64>`) and in XLA (vectors are
//!   `XlaOp`s). The kernel reproduces `earthsci_integrator_solvers::erk`'s
//!   arithmetic order term for term (sums over ascending `j`, each term
//!   `(h·a_ij)·K_j` with the scalar product first, zero coefficients
//!   skipped), so the two backends can agree bit for bit. They do when
//!   XLA:CPU is kept off FMA3 (`XLA_FLAGS=--xla_cpu_max_isa=AVX`): by
//!   default it contracts `y + c·k` into a fused multiply-add (the lib test
//!   `fma_probe`: a quarter of random triples differ, every one by exactly
//!   the fused result), and the run then differs from the host's by
//!   rounding (≤ 6e-14 relative on the conformance toys).
//! - [`plan_steps`]: the run's steps, found on the host exactly as the
//!   schedule interpreter takes them (macro steps, the stop rule,
//!   first-same-as-last reuse, the stops a root leaf lands on), as a flat
//!   list of [`Step`]s. Times never enter XLA as arithmetic: every stage
//!   time is computed here, in f64, as the host computes it, and handed to
//!   the program as data. Only `h·a_ij` (a product) and the stage sums are
//!   formed in XLA.
//! - [`forward`] (feature `xla`): the driver. It compiles one program that
//!   takes the state, the parameters and up to `K_max` steps as data and
//!   advances `K` of them in an XLA `while` (`K` a run-time input, so a
//!   different `K` never recompiles), and calls it once per run of steps
//!   between two times someone observes (output times, stream records,
//!   the end; not macro-step boundaries). The state stays in XLA for the
//!   whole call, and between calls: a call's output buffer `[fault, u]` is
//!   the next call's input as it is, and the host copies nothing but the
//!   one-element fault flag. M1 does not alias input to output
//!   (`setup_alias` aliases an element of a tuple root, and this program's
//!   root is a flat array so that `execute_b` returns a buffer the next call
//!   can take): each CALL allocates one `n + 1` device buffer, no step does.
//!
//! # Faults
//!
//! A fixed-step explicit leaf fails (`Unstable`) when a step's new state is
//! not finite. The program checks that after every step, over the leaf's
//! DOFs, and stops at the first one that fails; the driver then replays
//! the call's steps on the host ([`run_host`], the same kernel) from the
//! state the call started from, which gives the host path's error (or its
//! result, if the host disagrees and succeeds). Every replay is reported
//! on stderr, a warning line per replayed call and their number at the
//! run's end, and counted by [`host_replays`].
//!
//! # Environment
//!
//! `ESI_XLA_STEP_KMAX` (default 4096) is the most steps one call of the
//! program takes: it sets how the run's steps are batched into calls,
//! which costs device memory for the per-step inputs, and not what they
//! compute (D202).
//!
//! # Milestone M2: `split_explicit` and plan maps
//!
//! A `split_explicit` node's step and a plan map's application are
//! branches of the same program ([`StepKind::Split`], [`StepKind::Map`];
//! the emission is in `xla_split.rs`, D203). A split step reproduces
//! [`crate::split`] in its arithmetic order: the frozen and `frozen_first`
//! sums once at `y^n`, an XLA `while` over the three RK stages, each with
//! its slow tendency, its held inputs (D176) and an inner `while` over its
//! substeps, in which the lagged and carried inputs (D177), each fast
//! leaf's step and the averaged inputs' sums (D178) are formed; then the
//! scalar operators, the slow-only update and, after the last stage, the
//! `finish_last` increment (D183). A fast leaf takes a forward step, or a
//! linearized θ-step (D199) whose block system is assembled into the
//! leaf's certified [`BlockReduction`] slots from its Jacobian document and
//! row-equilibrated, factored and solved in XLA in the reduction's own
//! elimination order, with the host's acceptance tests. A step whose final
//! state is not finite where it advances, or whose factorization the host
//! would not accept as it stands (it would retry without equilibration or
//! with pivoted dense LU), raises the call's fault, and the call is
//! replayed on the host. Every stage and substep time is computed on the
//! host ([`split_times`]).
//!
//! [`BlockReduction`]: earthsci_integrator_solvers::reduction::BlockReduction
//!
//! # What is refused, with the construct named
//!
//! Adaptive or implicit leaves (outside a split's fast θ-steps), solves,
//! subcycles, `every`, `bind_dt` and frozen operators on a leaf, domains,
//! DAEs, `dt_scope` units, integrands, switching surfaces, documents that
//! load forcing that changes over the run (held arrays and constant
//! forcing are lowered) or carry a fail-closed check with no device form (a
//! fault scan; a gather's subscript check is lowered, and a failing one
//! faults the call), step limits, a tape or history, restart files or a
//! start from a checkpoint (D198), and precision other than f64. In a
//! `split_explicit` node: `scalar_last`, stage maps,
//! `implicit_after`, a per-stage Jacobian, step-start inputs, held slow,
//! frozen or finishing operators, a frozen `every` entry, a converged
//! (Newton) θ-step, and a θ-step without a certified block reduction (M3
//! lowers general implicit solves). A map with parameter targets or
//! restricted to a group. Later milestones lower more of these (M3
//! implicit solves, M4 Newton and adaptive control).

use crate::leaf::{stop_rule, DtMode, LeafMethod, LeafSpec};
use crate::operator::Operator;
use crate::schedule::{RunSpec, SNode};
use crate::Error;
use earthsci_integrator_solvers::erk::{ErkForm, ExplicitRk};
use earthsci_integrator_solvers::scalar::eps_f64;
use std::collections::HashMap;
use std::sync::Arc;

thread_local! {
    static HOST_REPLAYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Calls of the lowered program that raised a fault and were replayed on
/// the host, by runs on this thread (a run's driver loop runs on the thread
/// that called it): a diagnostic for tests.
pub fn host_replays() -> usize {
    HOST_REPLAYS.with(|c| c.get())
}

/// Which stepper a run uses: the run config's `backend` (spec/run-config.md
/// §7.5, D202).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StepBackend {
    /// The schedule interpreter on the host (every document evaluated by
    /// the compiler the plan was loaded with).
    #[default]
    Host,
    /// The whole step lowered to one XLA program (`forward`, feature
    /// `xla`); needs operators built with the `xla` compiler.
    XlaStep,
}

// ---------------------------------------------------------------------------
// The method kernel.
// ---------------------------------------------------------------------------

/// The operations a method kernel needs from a backend. A vector is the
/// whole model state; a leaf's stage algebra changes only the leaf's DOFs.
pub trait StepExec {
    /// A model-state vector.
    type V: Clone;
    /// A scalar.
    type S: Clone;

    /// The step's stage time `i`: Butcher stage `i`'s, or (Shu–Osher) the
    /// time `f(u^(i))` is evaluated at. Stage 0 of a step that reuses its
    /// first-same-as-last value is the time that value was evaluated at.
    fn time(&mut self, i: usize) -> Result<Self::S, String>;
    /// The step size `h`.
    fn h(&mut self) -> Result<Self::S, String>;
    /// `h·a`, rounded once.
    fn coef(&mut self, h: &Self::S, a: f64) -> Result<Self::S, String>;
    /// The constant `a`.
    fn constant(&mut self, a: f64) -> Result<Self::S, String>;
    /// The leaf's right-hand side at the model state `u`: `Σ_k f_k(u, p, t)`
    /// over its operators in declared order, from `+0.0`, at the leaf's
    /// DOFs; zero elsewhere.
    fn rhs(&mut self, u: &Self::V, t: &Self::S) -> Result<Self::V, String>;
    /// A stage sum: at the leaf's DOFs, `start` (or `+0.0`) plus each
    /// `c·v` of `terms` in order, each product rounded before it is added;
    /// at every other DOF, `background`.
    fn stage(
        &mut self,
        background: &Self::V,
        start: Option<&Self::V>,
        terms: &[(Self::S, &Self::V)],
    ) -> Result<Self::V, String>;
}

/// One fixed step of the explicit Runge–Kutta method `m` from the model
/// state `u`, in `earthsci_integrator_solvers::erk::ExplicitRk::step`'s
/// arithmetic order. The stage times come from [`StepExec::time`]. Returns
/// the new model state.
pub fn erk_step<E: StepExec>(e: &mut E, m: &ExplicitRk, u: &E::V) -> Result<E::V, String> {
    let h = e.h()?;
    match &m.form {
        ErkForm::Butcher { a, b, .. } => {
            let s = m.stages;
            let mut k: Vec<E::V> = Vec::with_capacity(s);
            for (i, ai) in a.iter().enumerate().take(s) {
                // U_i = u_n + Σ_{j<i} (h a_ij) K_j.
                let mut cs = Vec::new();
                for (j, &aij) in ai.iter().enumerate().take(i) {
                    if aij != 0.0 {
                        cs.push((e.coef(&h, aij)?, j));
                    }
                }
                let terms: Vec<(E::S, &E::V)> = cs.into_iter().map(|(c, j)| (c, &k[j])).collect();
                let yi = if terms.is_empty() {
                    u.clone()
                } else {
                    e.stage(u, Some(u), &terms)?
                };
                let ti = e.time(i)?;
                let ki = e.rhs(&yi, &ti)?;
                k.push(ki);
            }
            // u_{n+1} = u_n + Σ_i (h b_i) K_i.
            let mut cs = Vec::new();
            for (i, &bi) in b.iter().enumerate() {
                if bi != 0.0 {
                    cs.push((e.coef(&h, bi)?, i));
                }
            }
            let terms: Vec<(E::S, &E::V)> = cs.into_iter().map(|(c, i)| (c, &k[i])).collect();
            e.stage(u, Some(u), &terms)
        }
        ErkForm::ShuOsher { alpha, beta, .. } => {
            let s = m.stages;
            let mut y: Vec<E::V> = vec![u.clone()];
            let mut k: Vec<E::V> = Vec::with_capacity(s);
            for i in 1..=s {
                // f(u^(i-1)), the only new evaluation stage i needs.
                let tj = e.time(i - 1)?;
                let kj = e.rhs(&y[i - 1], &tj)?;
                k.push(kj);
                // u^(i) = Σ_{j<i} (α_ij u^(j) + (h β_ij) f(u^(j))), ascending
                // j, the α term before the β term for each j.
                let mut cs: Vec<(E::S, bool, usize)> = Vec::new();
                for j in 0..i {
                    let aij = alpha[i - 1][j];
                    let bij = beta[i - 1][j];
                    if aij != 0.0 {
                        cs.push((e.constant(aij)?, false, j));
                    }
                    if bij != 0.0 {
                        cs.push((e.coef(&h, bij)?, true, j));
                    }
                }
                let terms: Vec<(E::S, &E::V)> = cs
                    .into_iter()
                    .map(|(c, is_k, j)| (c, if is_k { &k[j] } else { &y[j] }))
                    .collect();
                let yi = e.stage(u, None, &terms)?;
                y.push(yi);
            }
            Ok(y.pop().expect("s >= 1 stages"))
        }
    }
}

// ---------------------------------------------------------------------------
// The steps of a run.
// ---------------------------------------------------------------------------

/// One leaf of a lowered schedule.
#[derive(Clone)]
pub struct LoweredLeaf {
    /// Its index in the schedule's leaves.
    pub idx: usize,
    pub id: String,
    pub alg: String,
    pub method: ExplicitRk,
    /// Its DOFs as contiguous runs `(start, len)` of the model state.
    pub runs: Vec<(usize, usize)>,
    /// Its `reject` domain's DOFs as runs: a step whose new state is
    /// negative at one fails (`DomainViolation`; spec/methods.md §11).
    pub domain: Vec<(usize, usize)>,
    pub ops: Vec<Arc<dyn Operator<f64>>>,
    /// Its DOFs, ascending, and the names an `Unstable` failure gives
    /// them, as the schedule interpreter's leaf has them
    /// ([`crate::leaf::DofNames::nonfinite`]).
    pub dofs: Vec<usize>,
    pub dof_names: Arc<crate::leaf::DofNames>,
}

/// What one entry of the step list does.
#[derive(Debug, Clone, PartialEq)]
pub enum StepKind {
    /// One step of leaf `leaf` (an index into [`StepPlan::leaves`]).
    Compute {
        leaf: usize,
        /// Its stage times ([`StepExec::time`]).
        times: Vec<f64>,
    },
    /// A stop step shorter than `eps(t)`: accepted without computing it
    /// (spec/methods.md §10).
    Skip,
    /// One step of `split_explicit` node `split` (an index into
    /// [`StepPlan::splits`]) over `[t, t + h]`, its times laid out as
    /// [`split_times`] lays them out.
    Split { split: usize, times: Vec<f64> },
    /// One application of map node `map` (an index into [`StepPlan::maps`]):
    /// `times` is `[evaluation time, the node's Δ, the macro step]`.
    Map { map: usize, times: Vec<f64> },
}

/// A `split_explicit` node of a lowered schedule.
#[derive(Debug, Clone)]
pub struct LoweredSplit {
    /// Its index in the schedule's split nodes.
    pub idx: usize,
    pub id: String,
    /// `ns`.
    pub substeps: usize,
}

/// A map node of a lowered schedule.
#[derive(Debug, Clone)]
pub struct LoweredMap {
    /// Its index in the schedule's maps.
    pub idx: usize,
    pub id: String,
}

/// The length of a split step's times ([`split_times`]) for `ns` substeps.
pub fn split_times_len(ns: usize) -> usize {
    3 + 3 * (3 + 2 * ns)
}

/// A split step's times from `t0` with step `delta` and `ns` substeps,
/// each computed as [`crate::split`] computes it: `[t0, Δ, macro step]`,
/// then per stage `k` its `[t_k, Δ_k, the first substep's τ as the held
/// inputs bind it, ta_0..ta_{ns-1}, tb_0..tb_{ns-1}]` (the substeps past
/// `m_k` zero), `ta_s` and `tb_s` a substep's start and end.
pub fn split_times(t0: f64, delta: f64, macro_dt: f64, ns: usize) -> Vec<f64> {
    let mut v = vec![t0, delta, macro_dt];
    for (dk, mk, tau, ck) in crate::split::stages(delta, ns) {
        v.push(t0 + ck);
        v.push(dk);
        v.push((t0 + tau) - t0);
        let mut ta = vec![0.0; ns];
        let mut tb = vec![0.0; ns];
        for s in 0..mk {
            ta[s] = t0 + s as f64 * tau;
            tb[s] = if s + 1 == mk {
                t0 + dk
            } else {
                t0 + (s + 1) as f64 * tau
            };
        }
        v.extend(ta);
        v.extend(tb);
    }
    v
}

/// One step of the run.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub kind: StepKind,
    pub t: f64,
    pub h: f64,
    /// Its invocation, an index into [`StepPlan::paths`].
    pub path: usize,
    /// Its number within the invocation, from 1, skipped stop steps
    /// counted: the host's step count, which an `Unstable` failure names.
    pub n: u64,
}

/// A time the run's state is observed at, after the first `after` steps.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub after: usize,
    pub t: f64,
    /// A macro-step boundary (`true`) or a root leaf's interior stop.
    pub boundary: bool,
}

/// A run's steps, found on the host.
pub struct StepPlan {
    pub leaves: Vec<LoweredLeaf>,
    pub splits: Vec<LoweredSplit>,
    pub maps: Vec<LoweredMap>,
    pub steps: Vec<Step>,
    pub samples: Vec<Sample>,
    /// Invocation paths, for errors.
    pub paths: Vec<String>,
    /// Right-hand-side calls the host stepper would count.
    pub rhs_calls: u64,
}

impl StepPlan {
    /// The most times a step has: a leaf's stage times, a split step's
    /// [`split_times`], a map's three.
    pub fn max_stages(&self) -> usize {
        let leaves = self.leaves.iter().map(|l| l.method.stages);
        let splits = self.splits.iter().map(|s| split_times_len(s.substeps));
        let maps = (!self.maps.is_empty()).then_some(3);
        leaves.chain(splits).chain(maps).max().unwrap_or(1).max(1)
    }
}

fn refuse(what: impl std::fmt::Display) -> Error {
    Error::Unimplemented(format!(
        "the xla_step backend does not lower {what} (whole-step XLA M2: fixed-step explicit leaves, sequence, strang, plan maps and split_explicit)"
    ))
}

/// Contiguous runs of an ascending DOF list.
fn runs_of(dofs: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &d in dofs {
        match out.last_mut() {
            Some((s, n)) if *s + *n == d => *n += 1,
            _ => out.push((d, 1)),
        }
    }
    out
}

/// Checks that a leaf can be lowered and describes it.
fn lower_leaf(idx: usize, leaf: &LeafSpec<f64>) -> Result<LoweredLeaf, Error> {
    let who = format!("leaf {}", leaf.id);
    let method = match &leaf.method {
        LeafMethod::Erk(m) => m.clone(),
        _ => {
            return Err(refuse(format!(
                "{who}: its method {}, which is not explicit",
                leaf.alg
            )))
        }
    };
    match leaf.dt_mode {
        DtMode::Fixed(_) | DtMode::Step => {}
        DtMode::Adaptive => return Err(refuse(format!("{who}: an adaptive step"))),
        DtMode::Accumulated => return Err(refuse(format!("{who}: an accumulated step"))),
    }
    let checks: [(bool, &str); 9] = [
        (!leaf.binds.is_empty(), "bind_dt"),
        (!leaf.frozen.is_empty(), "frozen operators"),
        (
            leaf.domain
                .as_ref()
                .is_some_and(|d| !d.dofs.is_empty() && (d.clip || d.check_stages)),
            "a clip domain",
        ),
        (
            leaf.integrand.is_some() || !leaf.integrand_const.is_empty(),
            "an integrand",
        ),
        (leaf.dae.is_some(), "a DAE"),
        (
            leaf.scope.is_some() || leaf.unit.is_some(),
            "dt_scope cell or shard",
        ),
        (!leaf.imex_implicit.is_empty(), "an IMEX split"),
        (leaf.maxiters.is_some(), "maxiters"),
        (leaf.ops.is_empty(), "a leaf without operators"),
    ];
    if let Some((_, what)) = checks.iter().find(|c| c.0) {
        return Err(refuse(format!("{who}: {what}")));
    }
    for op in &leaf.ops {
        let w = format!("{who}: operator {}", op.name());
        if op.holds() || op.lags() || op.carries() {
            return Err(refuse(format!("{w}: held, lagged or carried inputs")));
        }
        if !op.averaged().is_empty() || !op.started().is_empty() {
            return Err(refuse(format!("{w}: averaged or started inputs")));
        }
        if !op.switches().is_empty() {
            return Err(refuse(format!("{w}: switching surfaces")));
        }
    }
    Ok(LoweredLeaf {
        idx,
        id: leaf.id.clone(),
        alg: leaf.alg.clone(),
        method,
        runs: runs_of(&leaf.dofs),
        domain: runs_of(leaf.domain.as_ref().map_or(&[][..], |d| &d.dofs[..])),
        ops: leaf.ops.clone(),
        dofs: leaf.dofs.to_vec(),
        dof_names: leaf.dof_names.clone(),
    })
}

/// Checks that split node `idx` uses only what the lowering lowers.
fn check_split(spec: &RunSpec<f64>, idx: usize) -> Result<(), Error> {
    let sp = &spec.schedule.splits[idx];
    let who = format!("split_explicit {}", sp.id);
    let node: [(bool, &str); 4] = [
        (sp.scalar_last.is_some(), "scalar_last operators (D181)"),
        (!sp.stage_maps.is_empty(), "stage maps (D184)"),
        (
            !sp.implicit_after.is_empty(),
            "implicit_after operators (D185)",
        ),
        (
            sp.stage_jacobian,
            "a per-stage Jacobian (D199, jacobian \"stage\")",
        ),
    ];
    if let Some((_, what)) = node.iter().find(|c| c.0) {
        return Err(refuse(format!("{who}: {what}")));
    }
    let plain = |what: &str, ops: &[Arc<dyn Operator<f64>>]| -> Result<(), Error> {
        for op in ops {
            if op.holds() || !op.switches().is_empty() {
                return Err(refuse(format!(
                    "{who}: {what} operator {}: held inputs or switching surfaces",
                    op.name()
                )));
            }
        }
        Ok(())
    };
    if !sp.slow.binds.is_empty() {
        return Err(refuse(format!("{who}: bind_dt on the slow operators")));
    }
    if sp.slow.frozen_every.iter().any(Option::is_some) {
        return Err(refuse(format!("{who}: a frozen every entry")));
    }
    plain("slow", &sp.slow.ops)?;
    plain("frozen", &sp.slow.frozen)?;
    if let Some(ff) = &sp.frozen_first {
        plain("frozen_first", &ff.ops)?;
    }
    if let Some(fl) = &sp.finish_last {
        plain("finish_last", &fl.ops)?;
    }
    for f in &sp.fast {
        let w = format!("{who}: fast leaf {}", f.id);
        let forward = match &f.method {
            LeafMethod::Erk(m) => {
                m.stages == 1 && matches!(&m.form, ErkForm::Butcher { b, .. } if b[..] == [1.0])
            }
            LeafMethod::Imp(m, _) => matches!(
                m.form,
                earthsci_integrator_solvers::implicit::ImplicitForm::Theta { theta, .. } if theta == 0.0
            ),
            _ => false,
        };
        let linearized = matches!(
            &f.method,
            LeafMethod::Imp(m, _) if matches!(
                m.form,
                earthsci_integrator_solvers::implicit::ImplicitForm::Theta { linearized: true, .. }
            )
        );
        if !forward && !linearized {
            return Err(refuse(format!(
                "{w}: its method {}, neither a forward step nor a linearized θ-step",
                f.alg
            )));
        }
        let checks: [(bool, &str); 6] = [
            (
                f.domain.as_ref().is_some_and(|d| !d.dofs.is_empty()),
                "a domain",
            ),
            (f.dae.is_some(), "a DAE"),
            (
                f.scope.is_some() || f.unit.is_some(),
                "dt_scope cell or shard",
            ),
            (!f.imex_implicit.is_empty(), "an IMEX split"),
            (!f.frozen.is_empty(), "frozen operators"),
            (
                f.integrand.is_some() || !f.integrand_const.is_empty(),
                "an integrand",
            ),
        ];
        if let Some((_, what)) = checks.iter().find(|c| c.0) {
            return Err(refuse(format!("{w}: {what}")));
        }
        for op in &f.ops {
            if !op.switches().is_empty() {
                return Err(refuse(format!(
                    "{w}: operator {}: switching surfaces",
                    op.name()
                )));
            }
        }
    }
    if let Some(sc) = &sp.scalar {
        for op in &sc.ops {
            if !op.started().is_empty() {
                return Err(refuse(format!(
                    "{who}: scalar operator {}: step-start inputs (D181)",
                    op.name()
                )));
            }
            if !op.switches().is_empty() {
                return Err(refuse(format!(
                    "{who}: scalar operator {}: switching surfaces",
                    op.name()
                )));
            }
        }
    }
    Ok(())
}

/// The invocation path the schedule interpreter names an invocation by.
fn invocation_path(macro_index: usize, id: &str, occurrence: usize) -> String {
    if occurrence == 0 {
        format!("{macro_index}/{id}")
    } else {
        format!("{macro_index}/{id}#{occurrence}")
    }
}

struct Planner<'a> {
    spec: &'a RunSpec<f64>,
    leaves: Vec<LoweredLeaf>,
    /// Schedule leaf index → index into `leaves`.
    by_idx: HashMap<usize, usize>,
    splits: Vec<LoweredSplit>,
    maps: Vec<LoweredMap>,
    /// The macro step being planned: `[start, end]`.
    macro_span: (f64, f64),
    steps: Vec<Step>,
    samples: Vec<Sample>,
    paths: Vec<String>,
    rhs_calls: u64,
}

impl Planner<'_> {
    fn node(
        &mut self,
        node: &SNode,
        t0: f64,
        t1: f64,
        is_root: bool,
        k: usize,
        occ: &mut HashMap<String, usize>,
    ) -> Result<(), Error> {
        match node {
            SNode::Leaf { id, idx } => {
                let o = occ.entry(id.clone()).or_insert(0);
                let path = invocation_path(k, id, *o);
                *o += 1;
                self.leaf(*idx, path, t0, t1, is_root)
            }
            SNode::Sequence {
                children,
                increments,
                id,
            } => {
                if increments.is_some() {
                    return Err(refuse(format!("sequence {id}: uses_increment")));
                }
                for c in children {
                    self.node(c, t0, t1, false, k, occ)?;
                }
                Ok(())
            }
            SNode::Strang { children, .. } => {
                // c₁(Δ/2) … cₙ₋₁(Δ/2) cₙ(Δ) cₙ₋₁(Δ/2) … c₁(Δ/2), as the
                // interpreter runs it (run-config §4.7).
                let tm = t0 + (t1 - t0) / 2.0;
                let n = children.len();
                for c in &children[..n - 1] {
                    self.node(c, t0, tm, false, k, occ)?;
                }
                self.node(&children[n - 1], t0, t1, false, k, occ)?;
                for c in children[..n - 1].iter().rev() {
                    self.node(c, tm, t1, false, k, occ)?;
                }
                Ok(())
            }
            SNode::Map { id, idx } => {
                let o = occ.entry(id.clone()).or_insert(0);
                let path = invocation_path(k, id, *o);
                *o += 1;
                self.map(*idx, id, path, t0, t1)
            }
            SNode::Solve { id, .. } => Err(refuse(format!("solve {id}"))),
            SNode::SplitExplicit { id, idx } => {
                let o = occ.entry(id.clone()).or_insert(0);
                let path = invocation_path(k, id, *o);
                *o += 1;
                self.split(*idx, id, path, t0, t1)
            }
            SNode::Every { id, .. } => Err(refuse(format!("every {id}"))),
            SNode::Subcycle { id, .. }
            | SNode::AdaptiveSubcycle { id, .. }
            | SNode::GroupedSubcycle { id, .. } => Err(refuse(format!("subcycle {id}"))),
        }
    }

    /// One application of map `idx` over `[t0, t1]`, as the interpreter
    /// applies it.
    fn map(&mut self, idx: usize, id: &str, path: String, t0: f64, t1: f64) -> Result<(), Error> {
        let m = &self.spec.schedule.maps[idx];
        if m.only.is_some() {
            return Err(refuse(format!("map {id}: a map restricted to a group")));
        }
        if !m.op.param_writes().is_empty() {
            return Err(refuse(format!("map {id}: parameter targets (D146)")));
        }
        let mi = match self.maps.iter().position(|x| x.idx == idx) {
            Some(i) => i,
            None => {
                self.maps.push(LoweredMap {
                    idx,
                    id: id.to_string(),
                });
                self.maps.len() - 1
            }
        };
        let pi = self.paths.len();
        self.paths.push(path);
        let macro_dt = self.macro_span.1 - self.macro_span.0;
        let dt = match m.bind {
            crate::leaf::BindKind::Macro => macro_dt,
            _ => t1 - t0,
        };
        self.steps.push(Step {
            // The interpreter evaluates a map at `max(t0, min_map_time)`,
            // which is `t0` outside an `every` node (refused).
            kind: StepKind::Map {
                map: mi,
                times: vec![t0, dt, macro_dt],
            },
            t: t0,
            h: t1 - t0,
            path: pi,
            n: 1,
        });
        Ok(())
    }

    /// One step of split node `idx` over `[t0, t1]`.
    fn split(&mut self, idx: usize, id: &str, path: String, t0: f64, t1: f64) -> Result<(), Error> {
        let sp = &self.spec.schedule.splits[idx];
        let si = match self.splits.iter().position(|x| x.idx == idx) {
            Some(i) => i,
            None => {
                check_split(self.spec, idx)?;
                self.splits.push(LoweredSplit {
                    idx,
                    id: id.to_string(),
                    substeps: sp.substeps,
                });
                self.splits.len() - 1
            }
        };
        let pi = self.paths.len();
        self.paths.push(path);
        let macro_dt = self.macro_span.1 - self.macro_span.0;
        // The calls the host counts: the frozen_first sum, then per stage
        // the slow tendency, one per fast leaf and substep, the scalar
        // operators; the finishing operators once.
        let mut calls = u64::from(sp.frozen_first.is_some());
        for (_, mk, _, _) in crate::split::stages(t1 - t0, sp.substeps) {
            calls += 1 + (mk * sp.fast.len()) as u64 + u64::from(sp.scalar.is_some());
        }
        calls += u64::from(sp.finish_last.is_some());
        self.rhs_calls += calls;
        self.steps.push(Step {
            kind: StepKind::Split {
                split: si,
                times: split_times(t0, t1 - t0, macro_dt, sp.substeps),
            },
            t: t0,
            h: t1 - t0,
            path: pi,
            n: 1,
        });
        Ok(())
    }

    /// The steps of one invocation of leaf `idx` over `[t0, t1]`, as
    /// `LeafSpec`'s step loop takes them at a fixed step.
    fn leaf(
        &mut self,
        idx: usize,
        path: String,
        t0: f64,
        t1: f64,
        is_root: bool,
    ) -> Result<(), Error> {
        let li = match self.by_idx.get(&idx) {
            Some(&li) => li,
            None => {
                let leaf = lower_leaf(idx, &self.spec.schedule.leaves[idx])?;
                self.leaves.push(leaf);
                self.by_idx.insert(idx, self.leaves.len() - 1);
                self.leaves.len() - 1
            }
        };
        let spec = &self.spec.schedule.leaves[idx];
        let m = self.leaves[li].method.clone();
        let pi = self.paths.len();
        self.paths.push(path);
        let stops: Vec<f64> = if is_root {
            let ot = &self.spec.stop_times;
            ot[ot.partition_point(|&x| x <= t0)..ot.partition_point(|&x| x < t1)].to_vec()
        } else {
            Vec::new()
        };
        let no_reuse: &[f64] = if is_root {
            &self.spec.refresh_times
        } else {
            &[]
        };
        let fixed_dt = match spec.dt_mode {
            DtMode::Fixed(dt) => dt,
            _ => t1 - t0,
        };
        let (c, butcher) = match &m.form {
            ErkForm::Butcher { c, .. } => (c.clone(), true),
            ErkForm::ShuOsher { c, .. } => (c.clone(), false),
        };
        let has_fend = butcher && (m.last_stage_is_end || m.end_eval);
        // The stored first-same-as-last value's time, valid within the
        // invocation (spec/methods.md §3.3).
        let mut cache: Option<f64> = None;
        let mut next = 0usize;
        let mut t = t0;
        let mut n = 0u64;
        loop {
            if t >= t1 {
                break;
            }
            while next < stops.len() && stops[next] <= t {
                next += 1;
            }
            let (ts, interior) = match stops.get(next) {
                Some(&s) => (s, true),
                None => (t1, false),
            };
            let (h, is_stop) = stop_rule(t, fixed_dt, ts);
            if h.is_nan() {
                return Err(Error::Run(format!(
                    "leaf {} ({}) returned DtNaN at {}",
                    spec.id, spec.alg, self.paths[pi]
                )));
            }
            let tnew = if is_stop { ts } else { t + h };
            let stop = (is_stop && interior).then_some(tnew);
            n += 1;
            if is_stop && h < eps_f64(t) {
                self.steps.push(Step {
                    kind: StepKind::Skip,
                    t,
                    h,
                    path: pi,
                    n,
                });
                cache = None;
            } else {
                let reuse = cache;
                let mut times: Vec<f64> = c.iter().map(|&ci| t + ci * h).collect();
                if let Some(tk1) = reuse {
                    times[0] = tk1;
                }
                // The host counts its evaluations: every stage but a reused
                // first, and the end-of-step evaluation.
                self.rhs_calls += (m.stages - usize::from(reuse.is_some())) as u64;
                if butcher && m.end_eval {
                    self.rhs_calls += 1;
                }
                self.steps.push(Step {
                    kind: StepKind::Compute { leaf: li, times },
                    t,
                    h,
                    path: pi,
                    n,
                });
                cache = has_fend.then_some(t + h);
            }
            if stop.is_some_and(|ts| no_reuse.binary_search_by(|x| x.total_cmp(&ts)).is_ok()) {
                cache = None;
            }
            if let Some(ts) = stop {
                self.samples.push(Sample {
                    after: self.steps.len(),
                    t: ts,
                    boundary: false,
                });
            }
            t = tnew;
        }
        Ok(())
    }
}

/// The steps of the whole run of `spec`, or the construct that cannot be
/// lowered.
pub fn plan_steps(spec: &RunSpec<f64>) -> Result<StepPlan, Error> {
    if spec.limits.is_some() {
        return Err(refuse("step.limits"));
    }
    if spec.functional.is_some() {
        return Err(refuse("a functional (adjoint)"));
    }
    let mut pl = Planner {
        spec,
        leaves: Vec::new(),
        by_idx: HashMap::new(),
        splits: Vec::new(),
        maps: Vec::new(),
        macro_span: (0.0, 0.0),
        steps: Vec::new(),
        samples: Vec::new(),
        paths: Vec::new(),
        rhs_calls: 0,
    };
    for k in 0..spec.bounds.len().saturating_sub(1) {
        let (ta, tb) = (spec.bounds[k], spec.bounds[k + 1]);
        pl.macro_span = (ta, tb);
        let mut occ = HashMap::new();
        pl.node(&spec.schedule.root, ta, tb, true, k, &mut occ)?;
        pl.samples.push(Sample {
            after: pl.steps.len(),
            t: tb,
            boundary: true,
        });
    }
    Ok(StepPlan {
        leaves: pl.leaves,
        splits: pl.splits,
        maps: pl.maps,
        steps: pl.steps,
        samples: pl.samples,
        paths: pl.paths,
        rhs_calls: pl.rhs_calls,
    })
}

// ---------------------------------------------------------------------------
// The host backend.
// ---------------------------------------------------------------------------

/// [`StepExec`] on the host, for one step of one leaf.
pub struct HostExec<'a> {
    pub leaf: &'a LoweredLeaf,
    pub p: &'a [f64],
    pub times: &'a [f64],
    pub h: f64,
}

impl StepExec for HostExec<'_> {
    type V = Vec<f64>;
    type S = f64;

    fn time(&mut self, i: usize) -> Result<f64, String> {
        Ok(self.times[i])
    }
    fn h(&mut self) -> Result<f64, String> {
        Ok(self.h)
    }
    fn coef(&mut self, h: &f64, a: f64) -> Result<f64, String> {
        Ok(h * a)
    }
    fn constant(&mut self, a: f64) -> Result<f64, String> {
        Ok(a)
    }
    fn rhs(&mut self, u: &Vec<f64>, t: &f64) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0; u.len()];
        for op in &self.leaf.ops {
            op.rhs(&mut out, u, self.p, *t);
        }
        Ok(out)
    }
    fn stage(
        &mut self,
        background: &Vec<f64>,
        start: Option<&Vec<f64>>,
        terms: &[(f64, &Vec<f64>)],
    ) -> Result<Vec<f64>, String> {
        let mut y = background.clone();
        for &(s, n) in &self.leaf.runs {
            for j in s..s + n {
                let mut acc = start.map_or(0.0, |v| v[j]);
                for (c, v) in terms {
                    acc += c * v[j];
                }
                y[j] = acc;
            }
        }
        Ok(y)
    }
}

/// Whether `u` is finite at the leaf's DOFs.
fn finite_at(leaf: &LoweredLeaf, u: &[f64]) -> bool {
    leaf.runs
        .iter()
        .all(|&(s, n)| u[s..s + n].iter().all(|x| x.is_finite()))
}

/// Whether `u` is negative at a DOF of the leaf's domain.
fn violates(leaf: &LoweredLeaf, u: &[f64]) -> bool {
    leaf.domain
        .iter()
        .any(|&(s, n)| u[s..s + n].iter().any(|&x| x < 0.0))
}

/// Runs `steps` on the host from `u` with the same kernel: the reference
/// the lowered program is checked against, and the replay of a call whose
/// program raised a fault. Fails as the schedule interpreter fails, with
/// `Unstable` at the first step whose new state is not finite.
pub fn run_host(
    spec: &RunSpec<f64>,
    plan: &StepPlan,
    steps: &[Step],
    u: &mut Vec<f64>,
    p: &[f64],
) -> Result<(), Error> {
    run_host_with_progress(spec, plan, steps, u, p, &mut 0)
}

fn run_host_with_progress(
    spec: &RunSpec<f64>,
    plan: &StepPlan,
    steps: &[Step],
    u: &mut Vec<f64>,
    p: &[f64],
    completed: &mut usize,
) -> Result<(), Error> {
    // Each split node's persistent state, carried from step to step as the
    // schedule interpreter carries it. A lowered split keeps none across
    // steps (its frozen `every` entries are refused), so a call replayed
    // from its start state starts from the initial one.
    let mut split_persist: Vec<_> = plan
        .splits
        .iter()
        .map(|ls| spec.schedule.splits[ls.idx].slow.initial_persist())
        .collect();
    for (i, st) in steps.iter().enumerate() {
        *completed = i;
        let (leaf, times) = match &st.kind {
            StepKind::Compute { leaf, times } => (leaf, times),
            StepKind::Skip => continue,
            StepKind::Split { split, times } => {
                // The schedule interpreter's own step.
                let sp = &spec.schedule.splits[plan.splits[*split].idx];
                // The macro step the split step is in: the last bound at
                // or before its start.
                let macro_step = spec
                    .bounds
                    .partition_point(|&b| b <= st.t)
                    .saturating_sub(1);
                let cx = crate::split::StepCtx {
                    p,
                    macro_dt: times[2],
                    macro_step,
                    tight_newton: false,
                };
                let persist = &mut split_persist[*split];
                let hold_first = spec.schedule.split_hold_first(plan.splits[*split].idx);
                sp.step_with_hold_first(u, st.t, st.t + st.h, &cx, persist, hold_first)?;
                continue;
            }
            StepKind::Map { map, times } => {
                let m = &spec.schedule.maps[plan.maps[*map].idx];
                let mut q = p.to_vec();
                for &(i, k) in &m.binds {
                    q[i] = match k {
                        crate::leaf::BindKind::Macro => times[2],
                        _ => st.h,
                    };
                }
                let mut out = u.clone();
                let mut mask = Vec::new();
                m.op.apply(&mut out, u, &q, times[0], times[1], &mut mask);
                for &j in &m.writes {
                    u[j] = out[j];
                }
                continue;
            }
        };
        let leaf = &plan.leaves[*leaf];
        let mut e = HostExec {
            leaf,
            p,
            times,
            h: st.h,
        };
        let unew = erk_step(&mut e, &leaf.method, u).map_err(Error::Run)?;
        let code = if !finite_at(leaf, &unew) {
            Some("Unstable")
        } else if violates(leaf, &unew) {
            Some("DomainViolation")
        } else {
            None
        };
        if let Some(code) = code {
            // The first non-finite state, named as the host's leaf names it.
            let at = if code == "Unstable" {
                let gather = |v: &[f64]| leaf.dofs.iter().map(|&j| v[j]).collect::<Vec<_>>();
                leaf.dof_names
                    .nonfinite(&leaf.dofs, &gather(u), &gather(&unew), (st.n, st.t, st.h))
                    .map(|m| format!(", at {m}"))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let faults: String = leaf
                .ops
                .iter()
                .filter_map(|o| o.fault().map(|f| format!("; operator {}: {f}", o.name())))
                .collect();
            return Err(Error::Run(format!(
                "leaf {} ({}) returned {code} at {}{at}{faults}",
                leaf.id, leaf.alg, plan.paths[st.path]
            )));
        }
        *u = unew;
    }
    *completed = steps.len();
    Ok(())
}

#[cfg(feature = "xla")]
pub(crate) use lowered::{
    ForcingSlice, HeldLowering, LagLowering, MapLowering, OpLowering, SampleLowering,
};
#[cfg(feature = "xla")]
#[path = "xla_split.rs"]
mod xla_split;
#[cfg(feature = "xla")]
pub use lowered::{forward, StepProgram};
#[cfg(feature = "xla")]
#[doc(hidden)]
pub use xla_split::{set_split_layout_probe, set_theta_call_work};

#[cfg(feature = "xla")]
mod lowered {
    use super::*;
    use crate::schedule::ForwardRun;
    use crate::tape::{Checkpoint, Tape};
    use crate::Scalar;
    use earthsci_ast::simulate_array::tape::xla_emit::{FragmentArgs, StateBinding, XlaFragment};
    use earthsci_ast::xla_runtime::client;
    use std::time::Instant;
    use xla::{
        ElementType, PjRtBuffer, PjRtLoadedExecutable, PrimitiveType, Shape, XlaBuilder,
        XlaComputation, XlaOp,
    };

    pub(crate) fn xe(e: xla::Error) -> String {
        e.to_string()
    }

    /// One document as a fragment, its states bound to three slots: the
    /// model state (0), the operator's held values (1, concatenated in
    /// their order) and a zero vector (2, `zero_len` long).
    #[derive(Clone)]
    pub(crate) struct OpLowering {
        pub name: String,
        /// The document's program; built with the `xla` compiler, so it has
        /// a fragment.
        pub prog: Arc<earthsci_integrator_planner::numeric::Program>,
        pub binding: StateBinding,
        /// The fragment's `p`, entry by entry: the plan's `p[k]` (`Ok`) or
        /// a fixed value (`Err`).
        pub params: Vec<Result<usize, f64>>,
        /// `(canonical start, program offset, length)` of what the operator
        /// adds into the model's tendency.
        pub writes: Vec<(usize, usize, usize)>,
        /// Held arrays it loads as forcing.
        pub forcing: Vec<ForcingSlice>,
        /// The forcing input before the held arrays are placed in it: the
        /// forcing that is constant over the run, zero elsewhere.
        pub forcing_base: Vec<f64>,
        pub zero_len: usize,
        /// Kept observeds it loads as forcing (spec/plan.md §6.12): `(offset
        /// in the kept document's output, length, offset in its forcing
        /// input)`, computed in the step program from the parameters by
        /// [`Self::kept_doc`] (spec/operator-interface.md §8.7), with the
        /// shape the fragment reads it row-major over, if it does.
        pub kept: Vec<(usize, usize, usize, Option<Vec<i64>>)>,
        /// The plan's kept document, every state bound to the zero slot.
        pub kept_doc: Option<Arc<OpLowering>>,
    }

    /// A held array copied from the held (or lagged) values into forcing.
    #[derive(Clone)]
    pub(crate) struct ForcingSlice {
        pub src: usize,
        pub len: usize,
        pub dst: usize,
        /// Shape of an array the fragment reads in row-major order.
        pub row_major_shape: Option<Vec<i64>>,
    }

    impl OpLowering {
        pub fn fragment(&self) -> &XlaFragment {
            self.prog
                .program()
                .xla_fragment()
                .expect("checked when the lowering was built")
        }
    }

    /// A held operator's documents (spec/plan.md §5.4.1, D176-D178).
    pub(crate) struct HeldLowering {
        pub names: Vec<String>,
        pub lens: Vec<usize>,
        /// The held-values document and each held observed's output block.
        pub values: OpLowering,
        pub value_slots: Vec<(usize, usize)>,
        pub lag: Option<LagLowering>,
        pub averaged: Option<SampleLowering>,
        /// Whether it has step-start inputs (D181), which are not lowered.
        pub started: bool,
    }

    /// The lagged-values document (D177): per lagged or carried observed,
    /// its index among the held ones, its output block, and whether it is
    /// carried.
    pub(crate) struct LagLowering {
        pub doc: OpLowering,
        pub entries: Vec<(usize, (usize, usize), bool)>,
    }

    /// A sampled policy's document (D178): per sampled observed, its index
    /// among the held ones and its output block.
    pub(crate) struct SampleLowering {
        pub doc: OpLowering,
        pub entries: Vec<(usize, (usize, usize))>,
    }

    /// A plan map's document over the frozen layout, its frozen states
    /// zero, and each target's `(canonical start, output offset, length)`.
    pub(crate) struct MapLowering {
        pub doc: OpLowering,
        pub targets: Vec<(usize, usize, usize)>,
    }

    /// The model state `y`, the held values `held` (or a placeholder) and a
    /// zero vector: the three slots an [`OpLowering`] binds.
    pub(crate) fn emit_doc(
        b: &XlaBuilder,
        op: &OpLowering,
        y: &XlaOp,
        held: Option<&XlaOp>,
        p: &XlaOp,
        t: &XlaOp,
    ) -> Result<Vec<earthsci_ast::simulate_array::tape::xla_emit::DuBlock>, String> {
        let h = match held {
            Some(h) => h.clone(),
            None => placeholder(b)?,
        };
        let forcing = forcing_input(b, op, &op.forcing, &h, p, t)?;
        let zero = zero_slot(b, op)?;
        emit_slots(b, op, vec![y.clone(), h, zero], forcing, p, t)
    }

    /// A one-element slot for a binding that places nothing in it.
    pub(crate) fn placeholder(b: &XlaBuilder) -> Result<XlaOp, String> {
        b.c1(&[0.0f64]).map_err(xe)
    }

    /// The zero slot (2) of `op`.
    pub(crate) fn zero_slot(b: &XlaBuilder, op: &OpLowering) -> Result<XlaOp, String> {
        b.c0(0.0f64)
            .and_then(|z| z.broadcast(&[op.zero_len.max(1) as i64]))
            .map_err(xe)
    }

    /// `op`'s forcing input: its constant base with `pieces` placed from
    /// `src` ([`place`]), and its kept observeds placed from the kept
    /// document evaluated here at the parameters `p` (it reads no state and
    /// no time); `None` when its document loads no forcing.
    pub(crate) fn forcing_input(
        b: &XlaBuilder,
        op: &OpLowering,
        pieces: &[ForcingSlice],
        src: &XlaOp,
        p: &XlaOp,
        t: &XlaOp,
    ) -> Result<Option<XlaOp>, String> {
        let Some(len) = op.fragment().forcing_len() else {
            return Ok(None);
        };
        let base = if op.forcing_base.iter().any(|&x| x != 0.0) {
            b.c1(&op.forcing_base).map_err(xe)?
        } else {
            b.c0(0.0f64)
                .and_then(|z| z.broadcast(&[len as i64]))
                .map_err(xe)?
        };
        let mut f = place(b, base, pieces, src)?;
        if let Some(kd) = &op.kept_doc {
            let ph = placeholder(b)?;
            let zero = zero_slot(b, kd)?;
            let blocks = emit_slots(b, kd, vec![ph.clone(), ph, zero], None, p, t)?;
            for (ko, n, fo, shape) in &op.kept {
                let (ko, n, fo) = (*ko, *n, *fo);
                let mut v = du_region(b, &blocks, ko, n)?;
                if let Some(shape) = shape {
                    v = row_major(v, shape, n)?;
                }
                let at = b.c0(fo as i32).map_err(xe)?;
                f = f.dynamic_update_slice(&v, &[at]).map_err(xe)?;
            }
        }
        Ok(Some(f))
    }

    /// The column-major values `v` (`len` of them) over the box `shape`, in
    /// row-major order.
    fn row_major(v: XlaOp, shape: &[i64], len: usize) -> Result<XlaOp, String> {
        // Reshape the column-major vector as a row-major array with
        // reversed axes, then restore the document's axis order.
        let reversed_shape: Vec<_> = shape.iter().rev().copied().collect();
        let reversed_axes: Vec<_> = (0..shape.len() as i64).rev().collect();
        v.reshape(&reversed_shape)
            .and_then(|v| v.transpose(&reversed_axes))
            .and_then(|v| v.reshape(&[len as i64]))
            .map_err(xe)
    }

    /// `f` with each held array placed from `src` in the fragment's order.
    pub(crate) fn place(
        b: &XlaBuilder,
        mut f: XlaOp,
        pieces: &[ForcingSlice],
        src: &XlaOp,
    ) -> Result<XlaOp, String> {
        for piece in pieces {
            let mut v = src
                .slice_in_dim1(piece.src as i64, (piece.src + piece.len) as i64, 0)
                .map_err(xe)?;
            if let Some(shape) = &piece.row_major_shape {
                v = row_major(v, shape, piece.len)?;
            }
            let at = b.c0(piece.dst as i32).map_err(xe)?;
            f = f.dynamic_update_slice(&v, &[at]).map_err(xe)?;
        }
        Ok(f)
    }

    /// `op`'s document emitted with its binding's slots `slots` and its
    /// forcing input `forcing`; its checks go to the open fault frame.
    pub(crate) fn emit_slots(
        b: &XlaBuilder,
        op: &OpLowering,
        slots: Vec<XlaOp>,
        forcing: Option<XlaOp>,
        p: &XlaOp,
        t: &XlaOp,
    ) -> Result<Vec<earthsci_ast::simulate_array::tape::xla_emit::DuBlock>, String> {
        let frag = op.fragment();
        let p = frag_params(b, p, op)?;
        let fo = frag
            .emit(
                b,
                &op.binding,
                FragmentArgs {
                    slots: &slots,
                    p,
                    t: t.clone(),
                    forcing,
                },
            )
            .map_err(|e| format!("document {}: {e}", op.name))?;
        for c in &fo.checks {
            let f = c.fault().ok_or_else(|| {
                format!(
                    "document {}: its fail-closed check of rule {} has no device form (a fault scan)",
                    op.name,
                    c.rule()
                )
            })?;
            let f = f.map_err(|e| format!("document {}: its check: {e}", op.name))?;
            FAULTS.with(|fr| match fr.borrow_mut().last_mut() {
                Some(top) => {
                    top.push(f);
                    Ok(())
                }
                None => Err(format!(
                    "document {}: its checks are emitted outside a fault frame",
                    op.name
                )),
            })?;
        }
        Ok(fo.blocks)
    }

    thread_local! {
        /// Per computation being built, the fault predicates of the
        /// documents' fail-closed checks emitted into it.
        static FAULTS: std::cell::RefCell<Vec<Vec<XlaOp>>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// The fault predicates of the checks the documents emitted into one
    /// computation carry ([`emit_doc`]). Open one before emitting documents
    /// into a computation, and [`Self::close`] it into the computation's
    /// fault flag: a check that fails faults the call, which is then
    /// replayed on the host, where the check raises its own error.
    pub(crate) struct FaultFrame {
        depth: usize,
        open: bool,
    }

    impl FaultFrame {
        pub(crate) fn open() -> FaultFrame {
            let depth = FAULTS.with(|fr| {
                let mut fr = fr.borrow_mut();
                fr.push(Vec::new());
                fr.len()
            });
            FaultFrame { depth, open: true }
        }

        /// `bad` or any fault emitted into the frame.
        pub(crate) fn close(mut self, bad: &XlaOp) -> Result<XlaOp, String> {
            self.open = false;
            let faults = FAULTS.with(|fr| {
                let mut fr = fr.borrow_mut();
                assert_eq!(fr.len(), self.depth, "fault frames close in order");
                fr.pop().expect("an open frame")
            });
            let mut bad = bad.clone();
            for f in faults {
                bad = bad.or(&f).map_err(xe)?;
            }
            Ok(bad)
        }
    }

    impl Drop for FaultFrame {
        fn drop(&mut self) {
            if self.open {
                // An error path: drop the frame and what it collected.
                FAULTS.with(|fr| fr.borrow_mut().truncate(self.depth - 1));
            }
        }
    }

    /// The output region `[off, off + len)` of a fragment's blocks: zero
    /// where no block writes it.
    pub(crate) fn du_region(
        b: &XlaBuilder,
        blocks: &[earthsci_ast::simulate_array::tape::xla_emit::DuBlock],
        off: usize,
        len: usize,
    ) -> Result<XlaOp, String> {
        let zero = b.c0(0.0f64).map_err(xe)?;
        let mut parts: Vec<XlaOp> = Vec::new();
        let mut at = off;
        let end = off + len;
        let mut bs: Vec<_> = blocks
            .iter()
            .filter(|blk| blk.offset < end && blk.offset + blk.len > off)
            .collect();
        bs.sort_by_key(|blk| blk.offset);
        for blk in bs {
            let lo = blk.offset.max(at);
            let hi = (blk.offset + blk.len).min(end);
            if lo >= hi {
                continue;
            }
            if lo > at {
                parts.push(zero.broadcast(&[(lo - at) as i64]).map_err(xe)?);
            }
            let v = if lo == blk.offset && hi == blk.offset + blk.len {
                blk.value.clone()
            } else {
                blk.value
                    .slice_in_dim1((lo - blk.offset) as i64, (hi - blk.offset) as i64, 0)
                    .map_err(xe)?
            };
            parts.push(v);
            at = hi;
        }
        if at < end {
            parts.push(zero.broadcast(&[(end - at) as i64]).map_err(xe)?);
        }
        if parts.len() == 1 {
            Ok(parts.pop().expect("one part"))
        } else {
            parts[0].concat_in_dim(&parts[1..], 0).map_err(xe)
        }
    }

    /// What an operator adds into the model's tendency, as a model-sized
    /// vector with zeros between its writes; `None` when it writes nothing
    /// but literal zeros.
    pub(crate) fn contribution(
        b: &XlaBuilder,
        n: usize,
        op: &OpLowering,
        blocks: &[earthsci_ast::simulate_array::tape::xla_emit::DuBlock],
    ) -> Result<Option<XlaOp>, String> {
        let zero = b.c0(0.0f64).map_err(xe)?;
        // The operator's writes in canonical order, zeros between them.
        let mut pieces: Vec<(usize, XlaOp)> = Vec::new();
        for &(cs, po, len) in &op.writes {
            // A block's offset is its program offset, the layout `writes`
            // index.
            let block = blocks
                .iter()
                .find(|blk| blk.offset <= po && po + len <= blk.offset + blk.len);
            let Some(block) = block else {
                continue; // written as a literal zero
            };
            let bo = block.offset;
            let v = if bo == po && len == block.len {
                block.value.clone()
            } else {
                block
                    .value
                    .slice_in_dim1((po - bo) as i64, (po - bo + len) as i64, 0)
                    .map_err(xe)?
            };
            pieces.push((cs, v));
        }
        if pieces.is_empty() {
            return Ok(None);
        }
        pieces.sort_by_key(|x| x.0);
        let mut parts: Vec<XlaOp> = Vec::new();
        let mut at = 0usize;
        for (cs, v) in pieces {
            if cs > at {
                parts.push(zero.broadcast(&[(cs - at) as i64]).map_err(xe)?);
            }
            let len = v.dims().map_err(xe)?[0];
            at = cs + len;
            parts.push(v);
        }
        if at < n {
            parts.push(zero.broadcast(&[(n - at) as i64]).map_err(xe)?);
        }
        Ok(Some(if parts.len() == 1 {
            parts.pop().expect("one part")
        } else {
            parts[0].concat_in_dim(&parts[1..], 0).map_err(xe)?
        }))
    }

    /// `Σ_k f_k` over `ops` in order, from a zero vector (`+0.0 + du`, as
    /// the host's zeroed output), each with its held values and
    /// parameters.
    pub(crate) fn sum_ops<'o>(
        b: &XlaBuilder,
        n: usize,
        ops: impl IntoIterator<Item = (&'o OpLowering, Option<XlaOp>, XlaOp)>,
        y: &XlaOp,
        t: &XlaOp,
    ) -> Result<XlaOp, String> {
        let zero = b.c0(0.0f64).map_err(xe)?;
        let mut out = zero.broadcast(&[n as i64]).map_err(xe)?;
        for (op, held, p) in ops {
            let blocks = emit_doc(b, op, y, held.as_ref(), &p, t)?;
            if let Some(c) = contribution(b, n, op, &blocks)? {
                out = (out + c).map_err(xe)?;
            }
        }
        Ok(out)
    }

    /// [`StepExec`] in XLA: one step of one leaf, emitted into a builder.
    struct XlaExec<'a> {
        b: &'a XlaBuilder,
        n: usize,
        ops: &'a [OpLowering],
        /// The leaf's DOFs as a predicate over the model state; `None`
        /// when the leaf advances every DOF.
        mask: Option<XlaOp>,
        times: XlaOp,
        h: XlaOp,
        p: XlaOp,
    }

    impl XlaExec<'_> {
        fn bcast(&self, s: &XlaOp) -> Result<XlaOp, String> {
            s.broadcast(&[self.n as i64]).map_err(xe)
        }
    }

    impl StepExec for XlaExec<'_> {
        type V = XlaOp;
        type S = XlaOp;

        fn time(&mut self, i: usize) -> Result<XlaOp, String> {
            self.times
                .slice_in_dim1(i as i64, i as i64 + 1, 0)
                .and_then(|x| x.reshape(&[]))
                .map_err(xe)
        }
        fn h(&mut self) -> Result<XlaOp, String> {
            Ok(self.h.clone())
        }
        fn coef(&mut self, h: &XlaOp, a: f64) -> Result<XlaOp, String> {
            let a = self.b.c0(a).map_err(xe)?;
            (h * a).map_err(xe)
        }
        fn constant(&mut self, a: f64) -> Result<XlaOp, String> {
            self.b.c0(a).map_err(xe)
        }
        fn rhs(&mut self, u: &XlaOp, t: &XlaOp) -> Result<XlaOp, String> {
            let p = &self.p;
            sum_ops(
                self.b,
                self.n,
                self.ops.iter().map(|op| (op, None, p.clone())),
                u,
                t,
            )
        }
        fn stage(
            &mut self,
            background: &XlaOp,
            start: Option<&XlaOp>,
            terms: &[(XlaOp, &XlaOp)],
        ) -> Result<XlaOp, String> {
            let mut y = match start {
                Some(s) => s.clone(),
                None => self.bcast(&self.b.c0(0.0f64).map_err(xe)?)?,
            };
            for (c, v) in terms {
                let cv = (self.bcast(c)? * *v).map_err(xe)?;
                y = (y + cv).map_err(xe)?;
            }
            match &self.mask {
                Some(m) => m.select(&y, background).map_err(xe),
                None => Ok(y),
            }
        }
    }

    /// The fragment's `p`: the plan's entries and fixed values, zero-padded
    /// to its length.
    pub(crate) fn frag_params(b: &XlaBuilder, p: &XlaOp, op: &OpLowering) -> Result<XlaOp, String> {
        let len = op.fragment().params_len();
        let np = p.dims().map_err(xe)?[0];
        // ext = [p, fixed values..., 0]; the fragment's p gathers from it.
        let fixed: Vec<f64> = op
            .params
            .iter()
            .filter_map(|x| x.err())
            .chain(std::iter::once(0.0))
            .collect();
        let mut idx: Vec<i32> = Vec::with_capacity(len);
        let mut f = 0usize;
        for x in &op.params {
            match x {
                Ok(k) => idx.push(*k as i32),
                Err(_) => {
                    idx.push((np + f) as i32);
                    f += 1;
                }
            }
        }
        let zero_at = (np + fixed.len() - 1) as i32;
        while idx.len() < len {
            idx.push(zero_at);
        }
        let ext = p
            .concat_in_dim(&[b.c1(&fixed).map_err(xe)?], 0)
            .map_err(xe)?;
        let ix = b.c1(&idx).map_err(xe)?;
        ext.take(&ix, 0).map_err(xe)
    }

    /// The compiled program of a [`StepPlan`].
    pub struct StepProgram {
        exe: PjRtLoadedExecutable,
        /// Branches: the leaves', then the split nodes', then the maps'.
        leaves: usize,
        splits: usize,
        n: usize,
        np: usize,
        kmax: usize,
        smax: usize,
        /// Seconds spent building and compiling it.
        pub compile_secs: f64,
    }

    pub(crate) fn leaf_mask(
        b: &XlaBuilder,
        n: usize,
        runs: &[(usize, usize)],
    ) -> Result<Option<XlaOp>, String> {
        if runs.is_empty() || (runs.len() == 1 && runs[0] == (0, n)) {
            return Ok(None);
        }
        let iota = b.iota(ElementType::S32, &[n as i64], 0).map_err(xe)?;
        let mut m: Option<XlaOp> = None;
        for &(s, len) in runs {
            let lo = b
                .c0(s as i32)
                .and_then(|x| x.broadcast(&[n as i64]))
                .map_err(xe)?;
            let hi = b
                .c0((s + len) as i32)
                .and_then(|x| x.broadcast(&[n as i64]))
                .map_err(xe)?;
            let r = iota
                .ge(&lo)
                .and_then(|a| a.and(&iota.lt(&hi)?))
                .map_err(xe)?;
            m = Some(match m {
                None => r,
                Some(x) => x.or(&r).map_err(xe)?,
            });
        }
        Ok(m)
    }

    /// One leaf's step as a computation of `(u, h, times, p, leaf)` →
    /// `(u_new, bad)`, `bad` when the new state is not finite at its DOFs.
    fn leaf_branch(
        leaf: &LoweredLeaf,
        lowered: &[OpLowering],
        shape: &Shape,
        n: usize,
    ) -> Result<XlaComputation, String> {
        let b = XlaBuilder::new(&format!("leaf_{}", leaf.id));
        let arg = b.parameter_s(0, shape, "arg").map_err(xe)?;
        let faults = FaultFrame::open();
        let u = arg.get_tuple_element(0).map_err(xe)?;
        let h = arg.get_tuple_element(1).map_err(xe)?;
        let times = arg.get_tuple_element(2).map_err(xe)?;
        let p = arg.get_tuple_element(3).map_err(xe)?;
        let mask = leaf_mask(&b, n, &leaf.runs)?;
        let mut e = XlaExec {
            b: &b,
            n,
            ops: lowered,
            mask: mask.clone(),
            times,
            h,
            p,
        };
        let unew = erk_step(&mut e, &leaf.method, &u)?;
        let fin = unew.is_finite().map_err(xe)?;
        let fin = match &mask {
            Some(m) => {
                let t = pred(&b, true)
                    .and_then(|x| x.broadcast(&[n as i64]))
                    .map_err(xe)?;
                m.select(&fin, &t).map_err(xe)?
            }
            None => fin,
        };
        let all = fin
            .convert(PrimitiveType::S32)
            .and_then(|x| x.reduce_min(&[0], false))
            .map_err(xe)?;
        let mut bad = all.eq(&b.c0(0i32).map_err(xe)?).map_err(xe)?;
        if !leaf.domain.is_empty() {
            // Negative at a domain DOF (a NaN is not negative).
            let zero = b
                .c0(0.0f64)
                .and_then(|z| z.broadcast(&[n as i64]))
                .map_err(xe)?;
            let mut neg = unew.lt(&zero).map_err(xe)?;
            if let Some(dm) = leaf_mask(&b, n, &leaf.domain)? {
                neg = neg.and(&dm).map_err(xe)?;
            }
            let neg = neg
                .convert(PrimitiveType::S32)
                .and_then(|x| x.reduce_max(&[0], false))
                .and_then(|x| x.eq(&b.c0(1i32)?))
                .map_err(xe)?;
            bad = bad.or(&neg).map_err(xe)?;
        }
        let bad = faults.close(&bad)?;
        let root = b.tuple(&[unew, bad]).map_err(xe)?;
        b.build(&root).map_err(xe)
    }

    /// `(u, h, times, p, leaf)` → `(u, false)`: a skipped step.
    fn identity_branch(shape: &Shape) -> Result<XlaComputation, String> {
        let b = XlaBuilder::new("skip");
        let arg = b.parameter_s(0, shape, "arg").map_err(xe)?;
        let u = arg.get_tuple_element(0).map_err(xe)?;
        let root = b.tuple(&[u, pred(&b, false).map_err(xe)?]).map_err(xe)?;
        b.build(&root).map_err(xe)
    }

    /// A `PRED` constant.
    pub(crate) fn pred(b: &XlaBuilder, v: bool) -> xla::Result<XlaOp> {
        b.c0(i32::from(v))?.convert(PrimitiveType::Pred)
    }

    /// Emits into `b` the step of the leaf `leaf` names, branches `j..` of
    /// `branches` on: a chain of two-way conditionals ending in the skipped
    /// step. Each computation is consumed by the conditional it enters.
    fn dispatch_op(
        b: &XlaBuilder,
        operand: &XlaOp,
        leaf: &XlaOp,
        mut branches: std::vec::IntoIter<XlaComputation>,
        j: usize,
        shape: &Shape,
    ) -> Result<XlaOp, String> {
        let Some(this) = branches.next() else {
            // No leaf left: the skipped step, through a conditional that is
            // always taken (xla-rs has no `call`).
            let yes = pred(b, true).map_err(xe)?;
            return yes
                .conditional(
                    operand.clone(),
                    identity_branch(shape)?,
                    operand.clone(),
                    identity_branch(shape)?,
                )
                .map_err(xe);
        };
        let rest = if branches.len() == 0 {
            identity_branch(shape)?
        } else {
            let sb = XlaBuilder::new(&format!("dispatch_{}", j + 1));
            let arg = sb.parameter_s(0, shape, "arg").map_err(xe)?;
            let l = arg.get_tuple_element(4).map_err(xe)?;
            let out = dispatch_op(&sb, &arg, &l, branches, j + 1, shape)?;
            sb.build(&out).map_err(xe)?
        };
        let is = leaf.eq(&b.c0(j as i32).map_err(xe)?).map_err(xe)?;
        is.conditional(operand.clone(), this, operand.clone(), rest)
            .map_err(xe)
    }

    impl StepProgram {
        /// Builds and compiles the program of `plan` for `n` DOFs, `np`
        /// parameters and up to `kmax` steps per call.
        pub(crate) fn build(
            plan: &StepPlan,
            lowered: &[Vec<OpLowering>],
            splits: &[super::xla_split::SplitLowering],
            maps: &[(MapLowering, Vec<(usize, crate::leaf::BindKind)>)],
            n: usize,
            np: usize,
            kmax: usize,
        ) -> Result<StepProgram, String> {
            let start = Instant::now();
            let smax = plan.max_stages();
            let np = np.max(1);
            let f64s = |d: Vec<i64>| Shape::array::<f64>(d);
            let op_shape = Shape::tuple(vec![
                f64s(vec![n as i64]),
                f64s(vec![]),
                f64s(vec![smax as i64]),
                f64s(vec![np as i64]),
                Shape::array::<i32>(vec![]),
            ]);
            let mut branches = plan
                .leaves
                .iter()
                .zip(lowered)
                .map(|(l, ops)| leaf_branch(l, ops, &op_shape, n))
                .collect::<Result<Vec<_>, _>>()?;
            for s in splits {
                branches.push(super::xla_split::split_branch(s, &op_shape, n)?);
            }
            for (m, lm) in maps.iter().zip(&plan.maps) {
                branches.push(super::xla_split::map_branch(m, &op_shape, n, &lm.id)?);
            }
            // (i, K, fault, u, p, h[kmax], times[kmax·smax], leaf[kmax])
            let carry_shape = Shape::tuple(vec![
                Shape::array::<i32>(vec![]),
                Shape::array::<i32>(vec![]),
                Shape::array::<i32>(vec![]),
                f64s(vec![n as i64]),
                f64s(vec![np as i64]),
                f64s(vec![kmax as i64]),
                f64s(vec![(kmax * smax) as i64]),
                Shape::array::<i32>(vec![kmax as i64]),
            ]);
            let cond = {
                let b = XlaBuilder::new("cond");
                let c = b.parameter_s(0, &carry_shape, "c").map_err(xe)?;
                let i = c.get_tuple_element(0).map_err(xe)?;
                let k = c.get_tuple_element(1).map_err(xe)?;
                let fault = c.get_tuple_element(2).map_err(xe)?;
                let go = i
                    .lt(&k)
                    .and_then(|a| a.and(&fault.lt(&b.c0(0i32)?)?))
                    .map_err(xe)?;
                b.build(&go).map_err(xe)?
            };
            let body = {
                let b = XlaBuilder::new("body");
                let c = b.parameter_s(0, &carry_shape, "c").map_err(xe)?;
                let g = |i: i64| c.get_tuple_element(i).map_err(xe);
                let (i, k, fault, u, p) = (g(0)?, g(1)?, g(2)?, g(3)?, g(4)?);
                let (hs, ts, ls) = (g(5)?, g(6)?, g(7)?);
                let h = hs
                    .dynamic_slice(&[&i], &[1])
                    .and_then(|x| x.reshape(&[]))
                    .map_err(xe)?;
                let leaf = ls
                    .dynamic_slice(&[&i], &[1])
                    .and_then(|x| x.reshape(&[]))
                    .map_err(xe)?;
                let at = (&i * b.c0(smax as i32).map_err(xe)?).map_err(xe)?;
                let times = ts.dynamic_slice(&[&at], &[smax as i64]).map_err(xe)?;
                let operand = b
                    .tuple(&[u, h, times, p.clone(), leaf.clone()])
                    .map_err(xe)?;
                let out = dispatch_op(&b, &operand, &leaf, branches.into_iter(), 0, &op_shape)?;
                let unew = out.get_tuple_element(0).map_err(xe)?;
                let bad = out.get_tuple_element(1).map_err(xe)?;
                let fault = bad.select(&i, &fault).map_err(xe)?;
                let i1 = (i + b.c0(1i32).map_err(xe)?).map_err(xe)?;
                let root = b.tuple(&[i1, k, fault, unew, p, hs, ts, ls]).map_err(xe)?;
                b.build(&root).map_err(xe)?
            };
            let b = XlaBuilder::new("xla_step");
            let state = b
                .parameter(0, ElementType::F64, &[(n + 1) as i64], "state")
                .map_err(xe)?;
            let p = b
                .parameter(1, ElementType::F64, &[np as i64], "p")
                .map_err(xe)?;
            let hs = b
                .parameter(2, ElementType::F64, &[kmax as i64], "h")
                .map_err(xe)?;
            let ts = b
                .parameter(3, ElementType::F64, &[(kmax * smax) as i64], "times")
                .map_err(xe)?;
            let ls = b
                .parameter(4, ElementType::S32, &[kmax as i64], "leaf")
                .map_err(xe)?;
            let k = b.parameter(5, ElementType::S32, &[], "K").map_err(xe)?;
            // state = [fault, u]: the fault first, so the host reads it alone
            // (xla 0.5's `copy_raw_to_host_sync` takes its offset as bytes but
            // bounds-checks it as elements, so only offset 0 is usable).
            let u = state.slice_in_dim1(1, n as i64 + 1, 0).map_err(xe)?;
            let init = b
                .tuple(&[
                    b.c0(0i32).map_err(xe)?,
                    k,
                    b.c0(-1i32).map_err(xe)?,
                    u,
                    p,
                    hs,
                    ts,
                    ls,
                ])
                .map_err(xe)?;
            let w = XlaOp::while_(cond, body, init).map_err(xe)?;
            let u = w.get_tuple_element(3).map_err(xe)?;
            let fault = w
                .get_tuple_element(2)
                .and_then(|f| f.convert(PrimitiveType::F64))
                .and_then(|f| f.reshape(&[1]))
                .map_err(xe)?;
            let root = fault.concat_in_dim(&[u], 0).map_err(xe)?;
            let comp = b.build(&root).map_err(xe)?;
            let exe = client()?.compile(&comp).map_err(xe)?;
            Ok(StepProgram {
                exe,
                leaves: plan.leaves.len(),
                splits: plan.splits.len(),
                n,
                np,
                kmax,
                smax,
                compile_secs: start.elapsed().as_secs_f64(),
            })
        }

        /// Uploads a model state for [`Self::call`].
        pub fn upload(&self, u: &[f64]) -> Result<PjRtBuffer, String> {
            let mut v = Vec::with_capacity(self.n + 1);
            v.push(-1.0);
            v.extend_from_slice(u);
            client()?
                .buffer_from_host_buffer(&v, &[self.n + 1], None)
                .map_err(xe)
        }

        /// Uploads the parameters.
        pub fn params(&self, p: &[f64]) -> Result<PjRtBuffer, String> {
            let mut v = p.to_vec();
            v.resize(self.np, 0.0);
            client()?
                .buffer_from_host_buffer(&v, &[self.np], None)
                .map_err(xe)
        }

        /// The most steps one call takes.
        pub fn kmax(&self) -> usize {
            self.kmax
        }

        /// Advances `state` over `steps` (at most [`Self::kmax`]) with the
        /// parameters `p`. Returns the new state's buffer, which a next call
        /// takes as it is, and the index of the first step that failed.
        pub fn call(
            &self,
            state: &PjRtBuffer,
            p: &PjRtBuffer,
            steps: &[Step],
        ) -> Result<(PjRtBuffer, Option<usize>), String> {
            let (nl, ns) = (self.leaves, self.splits);
            let k = steps.len();
            if k > self.kmax {
                return Err(format!("{k} steps for a program of at most {}", self.kmax));
            }
            let mut hs = vec![0.0; self.kmax];
            let mut ts = vec![0.0; self.kmax * self.smax];
            let mut ls = vec![-1i32; self.kmax];
            for (i, st) in steps.iter().enumerate() {
                hs[i] = st.h;
                let (branch, times) = match &st.kind {
                    StepKind::Compute { leaf, times } => (*leaf, times),
                    StepKind::Split { split, times } => (nl + split, times),
                    StepKind::Map { map, times } => (nl + ns + map, times),
                    StepKind::Skip => continue,
                };
                ls[i] = branch as i32;
                ts[i * self.smax..i * self.smax + times.len()].copy_from_slice(times);
            }
            let cl = client()?;
            let hb = cl
                .buffer_from_host_buffer(&hs, &[self.kmax], None)
                .map_err(xe)?;
            let tb = cl
                .buffer_from_host_buffer(&ts, &[self.kmax * self.smax], None)
                .map_err(xe)?;
            let lb = cl
                .buffer_from_host_buffer(&ls, &[self.kmax], None)
                .map_err(xe)?;
            let kb = cl
                .buffer_from_host_buffer(&[k as i32], &[], None)
                .map_err(xe)?;
            let out = self
                .exe
                .execute_b(&[state, p, &hb, &tb, &lb, &kb])
                .map_err(xe)?;
            let buf = out
                .into_iter()
                .next()
                .and_then(|r| r.into_iter().next())
                .ok_or("the step program returned no buffer")?;
            let mut f = [0.0f64];
            buf.copy_raw_to_host_sync(&mut f, 0).map_err(xe)?;
            let fault = (f[0] >= 0.0).then_some(f[0] as usize);
            Ok((buf, fault))
        }

        /// The model state of a buffer [`Self::call`] returned.
        pub fn download(&self, buf: &PjRtBuffer) -> Result<Vec<f64>, String> {
            let mut u = vec![0.0; self.n + 1];
            buf.copy_raw_to_host_sync(&mut u, 0).map_err(xe)?;
            u.remove(0);
            Ok(u)
        }
    }

    /// Each leaf's operators as fragments.
    pub(crate) fn lower_ops(plan: &StepPlan) -> Result<Vec<Vec<OpLowering>>, Error> {
        plan.leaves
            .iter()
            .map(|l| {
                l.ops
                    .iter()
                    .map(|op| {
                        let planned = op
                            .as_any()
                            .and_then(|a| a.downcast_ref::<crate::planned::PlannedOperator>())
                            .ok_or_else(|| {
                                refuse(format!(
                                    "leaf {}: operator {}, which is not built from a plan",
                                    l.id,
                                    op.name()
                                ))
                            })?;
                        planned.rhs_lowering().map_err(|e| {
                            refuse(format!("leaf {}: operator {}: {e}", l.id, op.name()))
                        })
                    })
                    .collect()
            })
            .collect()
    }

    /// The most steps one call takes: `ESI_XLA_STEP_KMAX`, default 4096.
    fn kmax_env() -> usize {
        std::env::var("ESI_XLA_STEP_KMAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&k: &usize| k > 0)
            .unwrap_or(4096)
    }

    /// Which of `plan`'s samples the run has to observe: an output time, a
    /// stream's record time or the end. The others (macro-step boundaries,
    /// stops no one records) the program runs through.
    pub fn needed_samples(spec: &RunSpec<f64>, plan: &StepPlan) -> Vec<bool> {
        let mut need: Vec<f64> = spec.output_times.clone();
        if let Some(o) = &spec.planned_output {
            need.extend(o.times.iter().copied());
            for s in &o.sinks {
                need.extend(s.times.iter().copied());
            }
        }
        need.sort_by(f64::total_cmp);
        plan.samples
            .iter()
            .map(|s| {
                (s.boundary && s.t == spec.tspan.1)
                    || need.binary_search_by(|x| x.total_cmp(&s.t)).is_ok()
            })
            .collect()
    }

    /// Builds the program of `spec`'s run for parameters of length `np`,
    /// taking at most `kmax` steps per call (default: the longest run of
    /// steps between two needed samples, capped at `ESI_XLA_STEP_KMAX`).
    pub fn compile(
        spec: &RunSpec<f64>,
        np: usize,
        kmax: Option<usize>,
    ) -> Result<(StepPlan, StepProgram), Error> {
        let plan = plan_steps(spec)?;
        let lowered = lower_ops(&plan)?;
        let splits = plan
            .splits
            .iter()
            .map(|s| super::xla_split::lower_split(spec, s))
            .collect::<Result<Vec<_>, _>>()?;
        let maps = plan
            .maps
            .iter()
            .map(|m| super::xla_split::lower_map(spec, m))
            .collect::<Result<Vec<_>, _>>()?;
        let need = needed_samples(spec, &plan);
        let mut longest = 0usize;
        let mut prev = 0usize;
        for (s, &n) in plan.samples.iter().zip(&need) {
            if n {
                longest = longest.max(s.after - prev);
                prev = s.after;
            }
        }
        let kmax = kmax.unwrap_or_else(|| longest.clamp(1, kmax_env())).max(1);
        let prog = StepProgram::build(&plan, &lowered, &splits, &maps, spec.problem.n, np, kmax)
            .map_err(|e| {
                if e.contains("fail-closed runtime checks") {
                    refuse(e)
                } else {
                    Error::Run(format!("xla_step: {e}"))
                }
            })?;
        Ok((plan, prog))
    }

    /// Runs `spec` forward from `u0` with parameters `p` on the lowered
    /// stepper. [`RunSpec::forward`] comes here when the run's backend is
    /// [`StepBackend::XlaStep`].
    pub fn forward<T: Scalar>(
        spec: &RunSpec<T>,
        u0: &[T],
        p: &[f64],
    ) -> Result<ForwardRun<T>, Error> {
        let _profile = crate::profile::enter(None);
        let profiled = crate::profile::run(true);
        let spec64 = (spec as &dyn std::any::Any)
            .downcast_ref::<RunSpec<f64>>()
            .ok_or_else(|| refuse(format!("precision {}", T::NAME)))?;
        let u0: Vec<f64> = u0.iter().map(|x| x.to_f64()).collect();
        let fwd = forward_f64(spec64, &u0, p, profiled.is_some())?;
        let conv = |u: Vec<f64>| u.into_iter().map(T::from_f64).collect::<Vec<T>>();
        let outputs = fwd.outputs.into_iter().map(|(t, u)| (t, conv(u))).collect();
        let checkpoints = fwd
            .checkpoints
            .into_iter()
            .map(|c| Checkpoint {
                macro_index: c.macro_index,
                t: c.t,
                u: conv(c.u),
                leaves: c.leaves,
                p: c.p,
                every: c.every,
            })
            .collect();
        ForwardRun::from_memory(
            outputs,
            fwd.tape,
            checkpoints,
            fwd.accepted,
            fwd.rejected,
            fwd.rhs_calls,
            fwd.integral,
        )
    }

    fn forward_f64(
        spec: &RunSpec<f64>,
        u0: &[f64],
        p: &[f64],
        profiled: bool,
    ) -> Result<ForwardRun<f64>, Error> {
        let (plan, prog) = compile(spec, p.len(), None)?;
        let need = needed_samples(spec, &plan);
        let profile = crate::profile::enabled();
        if profile {
            eprintln!(
                "xla_step: {} steps, {} samples, K_max {}, built and compiled in {:.2} s",
                plan.steps.len(),
                plan.samples.len(),
                prog.kmax(),
                prog.compile_secs
            );
        }
        let run_start = Instant::now();
        let output = spec.planned_output.as_ref();
        let stream_only = output.is_some_and(|o| o.stream_only);
        let t0 = spec.tspan.0;
        // A fresh start at t0: restart files, the one case that overwrites
        // its own streams (D198), are refused before this.
        let mut streams = crate::output::Streams::open(output, &spec.problem.variables, t0, false)?;
        streams.sample(t0, u0)?;
        let mut outputs = vec![(t0, u0.to_vec())];
        let pb = prog.params(p).map_err(Error::Run)?;
        let mut u = u0.to_vec();
        let mut buf = prog.upload(&u).map_err(Error::Run)?;
        let mut done = 0usize;
        let mut calls = 0usize;
        // With the profile on and one step per call, the time per kind of
        // step.
        let mut by_kind: std::collections::BTreeMap<String, (usize, f64)> = Default::default();
        let mut replays = 0usize;
        let mut next_sample = 0;
        let mut record_progress = |done, through| {
            if profiled {
                let samples = &plan.samples[next_sample..through];
                let reached = samples.partition_point(|s| s.after <= done);
                next_sample += reached;
                let boundaries = samples[..reached].iter().filter(|s| s.boundary).count();
                if boundaries > 0 {
                    crate::profile::macro_steps(boundaries);
                }
            }
        };
        for (i, s) in plan.samples.iter().enumerate().filter(|(i, _)| need[*i]) {
            loop {
                record_progress(done, i + 1);
                if done == s.after {
                    break;
                }
                let end = (done + prog.kmax()).min(s.after);
                let steps = &plan.steps[done..end];
                let call_start = Instant::now();
                let (nb, fault) = prog.call(&buf, &pb, steps).map_err(Error::Run)?;
                calls += 1;
                if profile && steps.len() == 1 {
                    let kind = match &steps[0].kind {
                        StepKind::Compute { leaf, .. } => format!("leaf {}", plan.leaves[*leaf].id),
                        StepKind::Skip => "skip".into(),
                        StepKind::Split { split, .. } => {
                            format!("split {}", plan.splits[*split].id)
                        }
                        StepKind::Map { map, .. } => format!("map {}", plan.maps[*map].id),
                    };
                    let e = by_kind.entry(kind).or_default();
                    e.0 += 1;
                    e.1 += call_start.elapsed().as_secs_f64();
                }
                if let Some(f) = fault {
                    // Replay the call on the host from where it started: the
                    // host path's error, or its result. Said on stderr
                    // whether or not the profile is on: the run's result is
                    // the host's for these steps, and the replay costs.
                    HOST_REPLAYS.with(|c| c.set(c.get() + 1));
                    replays += 1;
                    eprintln!(
                        "xla_step: warning: a device fault at step {} of a call of {} steps from t = {}; replaying the call on the host",
                        f,
                        steps.len(),
                        steps[0].t
                    );
                    let mut v = prog.download(&buf).map_err(Error::Run).inspect_err(|_| {
                        record_progress(done + f, i + 1);
                    })?;
                    let mut completed = 0;
                    let result =
                        run_host_with_progress(spec, &plan, steps, &mut v, p, &mut completed);
                    record_progress(done + completed, i + 1);
                    result?;
                    buf = prog.upload(&v).map_err(Error::Run)?;
                } else {
                    buf = nb;
                }
                done = end;
            }
            u = prog.download(&buf).map_err(Error::Run)?;
            streams.sample(s.t, &u)?;
            let is_out = spec
                .output_times
                .binary_search_by(|x| x.total_cmp(&s.t))
                .is_ok();
            let last = s.boundary && s.t == spec.tspan.1;
            if (!stream_only && is_out) || (stream_only && last) {
                outputs.push((s.t, u.clone()));
            }
        }
        if profile {
            eprintln!(
                "xla_step: {calls} calls, {replays} replayed on the host, integration {:.3} s",
                run_start.elapsed().as_secs_f64()
            );
            for (kind, (n, secs)) in &by_kind {
                eprintln!(
                    "  {kind:40} {n:6} calls {secs:10.3} s {:10.3} ms/call",
                    1e3 * secs / *n as f64
                );
            }
        } else if replays > 0 {
            eprintln!("xla_step: {replays} of {calls} calls replayed on the host");
        }
        outputs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        if !stream_only && outputs.len() != spec.output_times.len() + 1 {
            return Err(Error::Run(format!(
                "outputs at {:?}, expected t0 and {:?}",
                outputs.iter().map(|o| o.0).collect::<Vec<_>>(),
                spec.output_times
            )));
        }
        streams.close(spec.tspan.1)?;
        let persist = spec.schedule.initial_persist();
        let cp = |macro_index, t, u: Vec<f64>| Checkpoint {
            macro_index,
            t,
            u,
            leaves: persist.clone(),
            p: p.to_vec(),
            every: HashMap::new(),
        };
        let nmacro = spec.bounds.len().saturating_sub(1);
        ForwardRun::from_memory(
            outputs,
            Tape::default(),
            vec![cp(0, t0, u0.to_vec()), cp(nmacro, spec.tspan.1, u)],
            plan.steps.len() as u64,
            0,
            plan.rhs_calls,
            0.0,
        )
    }
}

#[cfg(feature = "xla")]
pub use lowered::{compile, needed_samples};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_of_dofs() {
        assert_eq!(runs_of(&[0, 1, 2, 5, 6, 9]), vec![(0, 3), (5, 2), (9, 1)]);
        assert!(runs_of(&[]).is_empty());
    }

    #[cfg(feature = "xla")]
    mod xla_probe {
        use earthsci_ast::xla_runtime::client;
        use xla::{ElementType, XlaBuilder};

        /// Whether XLA:CPU contracts `y + c·k` into a fused multiply-add
        /// (the host's stage algebra rounds the product first). It does, on
        /// a CPU with FMA3, unless `XLA_FLAGS=--xla_cpu_max_isa=AVX` (or
        /// lower) takes FMA out of the instruction set it targets: every
        /// difference is then the fused result. Reports the count; asserts
        /// only that each difference is a fused multiply-add, and that there
        /// are none under a capped ISA.
        #[test]
        fn fma_probe() {
            let n = 4096usize;
            let mut s = 0x9e3779b97f4a7c15u64;
            let mut r = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            };
            let y: Vec<f64> = (0..n).map(|_| r()).collect();
            let k: Vec<f64> = (0..n).map(|_| r() * 1e3).collect();
            let c = 0.123456789012345_f64;
            let b = XlaBuilder::new("fma");
            let yp = b.parameter(0, ElementType::F64, &[n as i64], "y").unwrap();
            let kp = b.parameter(1, ElementType::F64, &[n as i64], "k").unwrap();
            let cp = b.parameter(2, ElementType::F64, &[], "c").unwrap();
            let out = (yp + (kp * cp.broadcast(&[n as i64]).unwrap()).unwrap()).unwrap();
            let comp = b.build(&out).unwrap();
            let cl = client().unwrap();
            let exe = cl.compile(&comp).unwrap();
            let yb = cl.buffer_from_host_buffer(&y, &[n], None).unwrap();
            let kb = cl.buffer_from_host_buffer(&k, &[n], None).unwrap();
            let cb = cl.buffer_from_host_buffer(&[c], &[], None).unwrap();
            let o = exe.execute_b(&[&yb, &kb, &cb]).unwrap();
            let mut host = vec![0.0f64; n];
            o[0][0].copy_raw_to_host_sync(&mut host, 0).unwrap();
            let mut diff = 0;
            let mut fma_match = 0;
            for i in 0..n {
                let h = y[i] + c * k[i];
                if h.to_bits() != host[i].to_bits() {
                    diff += 1;
                    if c.mul_add(k[i], y[i]).to_bits() == host[i].to_bits() {
                        fma_match += 1;
                    }
                }
            }
            eprintln!(
                "fma_probe: {diff} of {n} differ from the rounded product; {fma_match} of those equal the fused result"
            );
            assert_eq!(
                diff, fma_match,
                "a difference that is not a fused multiply-add"
            );
            let capped = std::env::var("XLA_FLAGS").is_ok_and(|f| {
                f.contains("xla_cpu_max_isa=AVX ")
                    || f.ends_with("xla_cpu_max_isa=AVX")
                    || f.contains("xla_cpu_max_isa=SSE")
            });
            if capped {
                assert_eq!(
                    diff,
                    0,
                    "XLA:CPU contracts y + c*k under {:?}",
                    std::env::var("XLA_FLAGS")
                );
            }
        }
    }
}
