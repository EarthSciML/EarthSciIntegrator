//! `dt_scope: cell` and `shard` (spec/partitioning.md §2.3, §2.4).
//!
//! A scoped leaf integrates **units**, each an independent initial-value
//! problem with its own controller: one cell under `cell`, one shard (a set
//! of cells) under `shard`. A unit is integrated by an ordinary
//! [`LeafSpec`] over the unit's own state vector (species-major over its
//! cells), whose operators ([`UnitOperator`]) evaluate the leaf's operators
//! at the unit's cells only, with the rest of the model state the leaf's
//! constants. So every method, controller, stop rule and domain check is the
//! one a whole leaf uses (spec/methods.md), applied per unit.
//!
//! Executors (§4) are threads: each takes units from a shared counter, in
//! unit order, and integrates each with a unit leaf it owns; units share
//! nothing while they run, so the thread count, the order in which units
//! are taken and the lane capacity change no result (§9.1). Under `cell`
//! the shards only group cells into work; under `shard` they are the units,
//! and re-sharding (§6.2) changes them at macro-step boundaries from each
//! cell's share of its shard's squared error sums.
//!
//! *Lane pools.* Under `cell` each executor runs a pool of `lanes` lanes, one
//! thread per lane, each integrating the cells it takes from the shared
//! queue; their evaluations are served together through lane programs that
//! take a time per lane ([`crate::lanes::Batcher`], U19). A lane's value
//! depends only on its own inputs, so the pool's grouping changes nothing.

use crate::forcing_adjoint::{ForcingAdjoint, ShardShare};
use crate::lanes::LaneOps;
use crate::leaf::{
    CompactStepData, DomainSpec, DtMode, LeafCall, LeafMethod, LeafOutcome, LeafSpec, StopSample,
};
use crate::operator::{
    Call, ForcingKind, JacOverScratch, MatrixStorage, MuPair, Operator, Structure,
};
use crate::planned::ScopedArrayInputs;
use crate::tape::Retcode;
use crate::tape::{LeafPersist, ShardRecord, UnitCounts};
use crate::{Error, Scalar};
use earthsci_integrator_solvers::controller::Controller;
use earthsci_integrator_solvers::norm::Tolerances;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Which DOFs share a controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeKind {
    Cell,
    Shard,
}

/// How a unit evaluates one of the leaf's operators.
pub enum UnitSource<T: Scalar> {
    /// A plan's operator, through its lane programs.
    Lanes(Arc<LaneOps>),
    /// Any other operator: evaluated over the whole model state, with the
    /// unit's cells set, and read at the unit's rows. Exact for a pointwise
    /// operator, whose rows at a cell read that cell only; used for
    /// hand-written operators and as the lane programs' oracle in tests.
    Whole,
    #[doc(hidden)]
    _T(std::marker::PhantomData<T>),
}

/// What a unit leaf copies from the scoped leaf.
pub struct Template<T: Scalar> {
    pub alg: String,
    pub method: LeafMethod,
    pub(crate) ros_end_value: bool,
    pub dt_mode: DtMode,
    /// `abstol` per species (equal over a species' cells).
    pub abstol: Vec<f64>,
    /// Per species, whether it is left out of the error norm (D213); empty
    /// when none is.
    pub skip: Vec<bool>,
    pub reltol: f64,
    pub controller: Option<Controller>,
    pub dt0: Option<f64>,
    pub dtmin: f64,
    pub dtmax: Option<f64>,
    pub maxiters: Option<u64>,
    /// `domain`: the species listed (each with every cell), clip, stages.
    pub domain: Option<(Vec<usize>, bool, bool)>,
    pub imex_implicit: Vec<bool>,
    /// The leaf's storage is `dense` (a `dense_lu` leaf).
    pub dense: bool,
    /// `static_block_lu`'s block pattern (D246), the same for every unit.
    pub static_pattern: Option<Arc<earthsci_integrator_solvers::static_block::StaticBlockPattern>>,
    pub ops: Vec<Arc<dyn Operator<T>>>,
    pub sources: Vec<UnitSource<T>>,
}

/// Unit leaves not in use, by unit size and evaluation mode.
type UnitPool<T> = HashMap<(usize, bool), Vec<LeafSpec<T>>>;

/// A scoped leaf's plan: its units and how to build a unit's leaf.
pub struct ScopePlan<T: Scalar> {
    pub kind: ScopeKind,
    /// The leaf's cells and species.
    pub ncells: usize,
    pub n: usize,
    /// The plan's shard count (§6.1).
    pub nshards: usize,
    /// `reshard: {"every": k}` (§6.2), under `shard`.
    pub reshard_every: Option<usize>,
    /// Lanes per lane-program call.
    pub capacity: usize,
    /// Executor threads (a run-time option, §4).
    pub threads: AtomicUsize,
    /// Evaluate every operator over the whole model state instead of its
    /// lane programs: the oracle the lane programs are tested against
    /// (§9.3). Tests only.
    pub whole_state: std::sync::atomic::AtomicBool,
    pub template: Template<T>,
    /// Unit leaves not in use, by unit size and by whether they evaluate
    /// over the whole model state ([`Self::whole_state`] when they were
    /// made): a unit leaf's operators are fixed when it is made, so a run
    /// after the oracle is switched takes only leaves made for its mode.
    pool: Mutex<UnitPool<T>>,
    /// Tests only: panic in the lane that takes this unit, before it
    /// integrates it, or (with `test_panic_in_serve`) in the lane pool
    /// while serving an evaluation of this cell. `usize::MAX`: never.
    #[doc(hidden)]
    pub test_panic_unit: AtomicUsize,
    #[doc(hidden)]
    pub test_panic_in_serve: std::sync::atomic::AtomicBool,
    /// Tests only: the integration of this unit returns an error.
    /// `usize::MAX`: never.
    #[doc(hidden)]
    pub test_error_unit: AtomicUsize,
}

/// The cells a unit advances, and the model state at the invocation's
/// start: the leaf's constants.
struct Target<T> {
    cells: Vec<usize>,
    /// The unit's state index `i·m + k` is model DOF `model_dofs[i·m + k]`.
    model_dofs: Vec<usize>,
    bg: Arc<Vec<T>>,
    /// The lane pool this unit's cell is evaluated in, and its lane
    /// (spec/partitioning.md §3.2); `None` outside a pool.
    batch: Option<(Arc<crate::lanes::Batcher>, usize)>,
    /// Why the unit's operators failed, in the order they did, at most
    /// once per operator: cleared when the target is set to a new unit.
    faults: Vec<(String, String)>,
}

/// One of the leaf's operators over a unit's state vector.
struct UnitOperator<T: Scalar> {
    base: Arc<dyn Operator<T>>,
    lanes: Option<Arc<LaneOps>>,
    target: Arc<Mutex<Target<T>>>,
    n: usize,
    m: usize,
    dense: bool,
}

impl<T: Scalar> UnitOperator<T> {
    /// Records why an evaluation of this operator failed, on the unit.
    fn record(&self, tg: &mut Target<T>, e: String) {
        let name = self.base.name();
        if !tg.faults.iter().any(|(o, _)| o == name) {
            tg.faults.push((name.to_string(), e));
        }
    }

    /// The model state with the unit's state `u` at its DOFs.
    fn full(tg: &Target<T>, u: &[T]) -> Vec<T> {
        let mut full = tg.bg.as_ref().clone();
        for (k, &d) in tg.model_dofs.iter().enumerate() {
            full[d] = u[k];
        }
        full
    }

    /// `out += g(model)` at the unit's rows, for a call `g` over the whole
    /// model state.
    fn whole(&self, out: &mut [T], u: &[T], g: impl FnOnce(&mut [T], &[T])) {
        let tg = self.target.lock().expect("unit target");
        let full = Self::full(&tg, u);
        let mut fo = vec![T::zero(); full.len()];
        g(&mut fo, &full);
        for (k, &d) in tg.model_dofs.iter().enumerate() {
            out[k] += fo[d];
        }
    }

    /// `g(model, vs)` for a call over the whole model state that adds into a
    /// parameter vector, `vs` the unit's vectors `v` over the model state,
    /// zero outside the unit: its result is the unit's part of the total.
    fn whole_with(&self, u: &[T], v: &[&[T]], g: impl FnOnce(&[T], &[Vec<T>])) {
        let (full, vs) = {
            let tg = self.target.lock().expect("unit target");
            let spread = |v: &&[T]| {
                let mut f = vec![T::zero(); tg.bg.len()];
                for (k, &d) in tg.model_dofs.iter().enumerate() {
                    f[d] = v[k];
                }
                f
            };
            (Self::full(&tg, u), v.iter().map(spread).collect::<Vec<_>>())
        };
        g(&full, &vs)
    }

    /// As [`whole_with`](Self::whole_with), for a call that adds into the
    /// parameter totals `out` of a shard, which hold the scalars only.
    fn whole_totals(
        &self,
        out: &mut [f64],
        u: &[T],
        p: &[f64],
        v: &[&[T]],
        g: impl FnOnce(&mut [f64], &[T], &[Vec<T>]),
    ) {
        if out.len() == p.len() {
            return self.whole_with(u, v, |full, v| g(out, full, v));
        }
        let mut all = vec![0.0; p.len()];
        self.whole_with(u, v, |full, v| g(&mut all, full, v));
        ShardShare::totals(out, |add| {
            for (q, x) in all.into_iter().enumerate() {
                add(q, x);
            }
        });
    }

    /// As [`whole_with`](Self::whole_with), for a call that adds into a
    /// state vector: its values at the unit's rows, added into `out`.
    fn whole_rows(
        &self,
        out: &mut [T],
        u: &[T],
        v: &[&[T]],
        g: impl FnOnce(&mut [T], &[T], &[Vec<T>]),
    ) {
        let mut fo = Vec::new();
        self.whole_with(u, v, |full, vs| {
            fo.resize(full.len(), T::zero());
            g(&mut fo, full, vs)
        });
        let tg = self.target.lock().expect("unit target");
        for (k, &d) in tg.model_dofs.iter().enumerate() {
            out[k] += fo[d];
        }
    }

    /// The reverse product `kind` at the unit's cells by its lanes, each value
    /// handed to `add` (see [`LaneOps::product`]): `None` when it has none,
    /// `false` after a failure, which is recorded on the unit.
    fn by_lanes(
        &self,
        kind: &str,
        u: &[T],
        p: &[f64],
        t: f64,
        pairs: &[MuPair<'_, T>],
        add: &mut dyn FnMut(usize, usize, f64),
    ) -> Option<bool> {
        let l = self.lanes.as_ref().filter(|l| l.has_product(kind))?;
        let mut tg = self.target.lock().expect("unit target");
        match l.product(kind, &tg.cells, u, &tg.bg, pairs, p, t, add) {
            Ok(()) => Some(true),
            Err(e) => {
                self.record(&mut tg, e);
                Some(false)
            }
        }
    }

    /// [`by_lanes`](Self::by_lanes) into the unit's rows; whether it has lanes.
    fn rows_by_lanes(
        &self,
        kind: &str,
        out: &mut [T],
        u: &[T],
        p: &[f64],
        t: f64,
        pairs: &[MuPair<'_, T>],
    ) -> bool {
        let m = self.m;
        let ok = self.by_lanes(kind, u, p, t, pairs, &mut |i, k, v| {
            out[i * m + k] += T::from_f64(v);
        });
        if ok == Some(false) {
            out.iter_mut().for_each(|o| *o = T::from_f64(f64::NAN));
        }
        ok.is_some()
    }

    /// [`by_lanes`](Self::by_lanes) into the parameters, each the sum of the
    /// unit's cells' shares in their order; whether it has lanes.
    fn totals_by_lanes(
        &self,
        kind: &str,
        out: &mut [f64],
        u: &[T],
        p: &[f64],
        t: f64,
        pairs: &[MuPair<'_, T>],
    ) -> bool {
        let ok = ShardShare::totals(out, |add| {
            self.by_lanes(kind, u, p, t, pairs, &mut |q, _, v| add(q, v))
        });
        if ok == Some(false) {
            out.fill(f64::NAN);
        }
        ok.is_some()
    }

    /// The key of this operator's Jacobian values among those a step keeps.
    fn bands_key(l: &Arc<LaneOps>) -> usize {
        Arc::as_ptr(l) as usize
    }

    /// `out += Jᵀw` with the unit's Jacobian `values`, each row's term in
    /// ascending row order.
    fn transposed_product(&self, out: &mut [T], values: &MatrixStorage<T>, w: &[T]) {
        let (n, m) = (self.n, self.m);
        for j in 0..n {
            for i in 0..n {
                for k in 0..m {
                    out[j * m + k] += values.get(i * m + k, j * m + k) * w[i * m + k];
                }
            }
        }
    }
}

/// The pairs' vectors, one after another.
fn flat<'a, T>(mu: &[MuPair<'a, T>]) -> Vec<&'a [T]> {
    mu.iter().flat_map(|&(a, b)| [a, b]).collect()
}

/// The pairs of the vectors [`flat`] lists.
fn paired<T>(vs: &[Vec<T>]) -> Vec<MuPair<'_, T>> {
    vs.as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| (&a[..], &b[..]))
        .collect()
}

impl<T: Scalar> Operator<T> for UnitOperator<T> {
    fn name(&self) -> &str {
        self.base.name()
    }
    fn structure(&self) -> Structure {
        if self.dense {
            Structure::Dense
        } else {
            Structure::BlockDiagonal {
                ncells: self.m,
                n: self.n,
            }
        }
    }
    fn depends_on_t(&self) -> bool {
        self.base.depends_on_t()
    }
    fn linear_in_u(&self) -> bool {
        self.base.linear_in_u()
    }
    fn writes(&self) -> Vec<usize> {
        (0..self.n * self.m).collect()
    }
    fn structure_over(&self, _dofs: &[usize], _n_model: usize) -> Result<Structure, String> {
        Ok(self.structure())
    }
    fn forcing_refresh_times(&self) -> Vec<f64> {
        self.base.forcing_refresh_times()
    }
    fn provides(&self, call: Call) -> bool {
        // A unit's DOFs are among its leaf's, which an operator whose
        // document gives only its own columns (spec/plan.md §6.2, D257)
        // advances alone: its writes.
        self.base.provides(call)
            || (call == Call::Jac && self.base.provides_jac_over(&self.base.writes()))
    }
    fn fault(&self) -> Option<String> {
        let tg = self.target.lock().expect("unit target");
        tg.faults
            .iter()
            .find(|(o, _)| o == self.base.name())
            .map(|(_, e)| e.clone())
            .or_else(|| self.base.fault())
    }
    fn rhs(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        match &self.lanes {
            Some(l) => {
                let mut tg = self.target.lock().expect("unit target");
                let r = match &tg.batch {
                    Some((b, lane)) => l.rhs_pooled(b, *lane, out, tg.cells[0], u, &tg.bg, p, t),
                    None => l.rhs(out, &tg.cells, u, &tg.bg, p, t),
                };
                if let Err(e) = r {
                    self.record(&mut tg, e);
                    out.iter_mut().for_each(|o| *o = T::from_f64(f64::NAN));
                }
            }
            None => self.whole(out, u, |o, full| self.base.rhs(o, full, p, t)),
        }
    }
    fn jvp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, v: &[T]) {
        let vt = {
            let tg = self.target.lock().expect("unit target");
            let mut vf = vec![T::zero(); tg.bg.len()];
            for (k, &d) in tg.model_dofs.iter().enumerate() {
                vf[d] = v[k];
            }
            vf
        };
        self.whole(out, u, |o, full| self.base.jvp_u(o, full, p, t, &vt))
    }
    fn vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        let Some(l) = &self.lanes else {
            return self.whole_rows(out, u, &[w], |o, full, v| {
                self.base.vjp_u(o, full, p, t, &v[0])
            });
        };
        let mut j = MatrixStorage::zeros(self.structure(), self.n * self.m);
        let kept = crate::kept_steps::given(Self::bands_key(l), |v| {
            for (a, &x) in j.data_mut().iter_mut().zip(v) {
                *a = T::from_f64(x);
            }
        });
        if kept.is_none() {
            self.jac(&mut j, u, p, t);
        }
        self.transposed_product(out, &j, w);
    }
    fn state_product(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        if self.lanes.is_some() {
            return self.vjp_u(out, u, p, t, w);
        }
        self.whole_rows(out, u, &[w], |o, full, v| {
            self.base.state_product(o, full, p, t, &v[0])
        })
    }
    fn vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, w: &[T]) {
        if !self.totals_by_lanes("vjp", out, u, p, t, &[(w, &[])]) {
            self.whole_totals(out, u, p, &[w], |out, full, v| {
                self.base.vjp_p(out, full, p, t, &v[0])
            })
        }
    }
    fn hess_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]) {
        if self.rows_by_lanes("hess_u", out, u, p, t, mu) {
            return;
        }
        self.whole_rows(out, u, &flat(mu), |o, full, v| {
            self.base.hess_u(o, full, p, t, &paired(v))
        })
    }
    fn hess_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]) {
        if self.totals_by_lanes("hess_p", out, u, p, t, mu) {
            return;
        }
        self.whole_totals(out, u, p, &flat(mu), |out, full, v| {
            self.base.hess_p(out, full, p, t, &paired(v))
        })
    }
    fn ft_vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, nu: &[T]) {
        if self.rows_by_lanes("ft_vjp_u", out, u, p, t, &[(nu, &[T::from_f64(1.0)])]) {
            return;
        }
        self.whole_rows(out, u, &[nu], |o, full, v| {
            self.base.ft_vjp_u(o, full, p, t, &v[0])
        })
    }
    fn ft_vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, nu: &[T]) {
        if self.totals_by_lanes("ft_vjp_p", out, u, p, t, &[(nu, &[T::from_f64(1.0)])]) {
            return;
        }
        self.whole_totals(out, u, p, &[nu], |out, full, v| {
            self.base.ft_vjp_p(out, full, p, t, &v[0])
        })
    }
    fn forcing_active(&self) -> bool {
        self.base.forcing_active()
    }
    fn forcing_cotangent(&self, kind: ForcingKind, u: &[T], p: &[f64], t: f64, x: &[&[T]]) {
        let name = kind.document();
        let Some(l) = self.lanes.as_ref().filter(|l| l.has_product(name)) else {
            return self.whole_with(u, x, |full, v| {
                let v: Vec<&[T]> = v.iter().map(Vec::as_slice).collect();
                self.base.forcing_cotangent(kind, full, p, t, &v)
            });
        };
        let Some(a) = l.timeline.adjoint.current() else {
            return;
        };
        let one = [T::from_f64(1.0)];
        let pairs: Vec<MuPair<'_, T>> = match kind {
            ForcingKind::Vjp => vec![(x[0], &[])],
            ForcingKind::Ft => vec![(x[0], &one)],
            ForcingKind::Hess => x.chunks(2).map(|c| (c[0], c[1])).collect(),
        };
        // A failure is recorded on the unit, which then fails the gradient.
        a.add_contributions(
            l.forcing_outputs(name),
            |two| l.timeline.epoch_taken(two, t),
            |add| self.by_lanes(name, u, p, t, &pairs, add),
        );
    }
    fn jac(&self, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        let mut tg = self.target.lock().expect("unit target");
        match &self.lanes {
            Some(l) => {
                // The leaf's first operator fills empty storage, so the
                // storage then holds its values alone. Another operator's
                // are formed again: taking them apart would change the sum.
                let alone = crate::kept_steps::collecting()
                    && out.data().iter().all(|x| x.to_f64().to_bits() == 0);
                let r = match &tg.batch {
                    Some((b, lane)) => l.jac_pooled(b, *lane, out, tg.cells[0], u, &tg.bg, p, t),
                    None => l.jac(out, &tg.cells, u, &tg.bg, p, t),
                };
                if let Err(e) = r {
                    self.record(&mut tg, e);
                    for i in 0..self.n * self.m {
                        out.add(i, i, T::from_f64(f64::NAN));
                    }
                } else if alone {
                    crate::kept_steps::note_bands(Self::bands_key(l), || {
                        out.data().iter().map(|x| x.to_f64()).collect()
                    });
                }
            }
            None => {
                // The unit's DOFs ascend in the model (cells ascending,
                // species in canonical order), so `jac_over` places them at
                // the unit's indices.
                let full = Self::full(&tg, u);
                let mut scratch = JacOverScratch::default();
                self.base
                    .jac_over(out, &tg.model_dofs, &full, p, t, &mut scratch);
            }
        }
    }
    fn ft(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        match &self.lanes {
            Some(l) => {
                let mut tg = self.target.lock().expect("unit target");
                let r = match &tg.batch {
                    Some((b, lane)) => l.ft_pooled(b, *lane, out, tg.cells[0], u, &tg.bg, p, t),
                    None => l.ft(out, &tg.cells, u, &tg.bg, p, t),
                };
                if let Err(e) = r {
                    self.record(&mut tg, e);
                    out.iter_mut().for_each(|o| *o = T::from_f64(f64::NAN));
                }
            }
            None => self.whole(out, u, |o, full| self.base.ft(o, full, p, t)),
        }
    }
}

impl<T: Scalar> ScopePlan<T> {
    /// A scoped leaf's plan.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: ScopeKind,
        ncells: usize,
        n: usize,
        nshards: usize,
        reshard_every: Option<usize>,
        capacity: usize,
        template: Template<T>,
    ) -> ScopePlan<T> {
        ScopePlan {
            kind,
            ncells,
            n,
            nshards: nshards.max(1),
            reshard_every,
            capacity: capacity.max(1),
            threads: AtomicUsize::new(1),
            whole_state: std::sync::atomic::AtomicBool::new(false),
            template,
            pool: Mutex::new(HashMap::new()),
            test_panic_unit: AtomicUsize::new(usize::MAX),
            test_panic_in_serve: std::sync::atomic::AtomicBool::new(false),
            test_error_unit: AtomicUsize::new(usize::MAX),
        }
    }

    /// The initial composition (§6.1): contiguous runs of the canonical
    /// cell order, empty shards dropped.
    pub fn initial_shards(&self) -> Vec<Vec<usize>> {
        let (c, s) = (self.ncells, self.nshards);
        (0..s)
            .map(|k| (k * c / s..(k + 1) * c / s).collect::<Vec<_>>())
            .filter(|v| !v.is_empty())
            .collect()
    }

    /// A unit leaf for `m` cells evaluating through lane programs, or over
    /// the whole model state when `whole`: one from the pool, or a new one.
    fn take_unit(&self, leaf: &LeafSpec<T>, m: usize, whole: bool) -> LeafSpec<T> {
        if let Some(u) = self
            .pool
            .lock()
            .ok()
            .and_then(|mut p| p.get_mut(&(m, whole)).and_then(Vec::pop))
        {
            return u;
        }
        let tp = &self.template;
        let n = self.n;
        let target = Arc::new(Mutex::new(Target {
            cells: Vec::new(),
            model_dofs: Vec::new(),
            bg: Arc::new(Vec::new()),
            batch: None,
            faults: Vec::new(),
        }));
        let ops: Vec<Arc<dyn Operator<T>>> = tp
            .ops
            .iter()
            .zip(&tp.sources)
            .map(|(base, src)| {
                let o: Arc<dyn Operator<T>> = Arc::new(UnitOperator {
                    base: base.clone(),
                    lanes: match src {
                        UnitSource::Lanes(l) if !whole => Some(l.clone()),
                        _ => None,
                    },
                    target: target.clone(),
                    n,
                    m,
                    dense: tp.dense,
                });
                o
            })
            .collect();
        let abstol = (0..n * m).map(|k| tp.abstol[k / m]).collect();
        let domain = tp
            .domain
            .as_ref()
            .map(|(species, clip, stages)| DomainSpec {
                dofs: species
                    .iter()
                    .flat_map(|&i| (0..m).map(move |k| i * m + k))
                    .collect(),
                clip: *clip,
                check_stages: *stages,
            });
        let mut u = LeafSpec {
            id: leaf.id.clone(),
            ops,
            dofs: (0..n * m).collect(),
            n_model: n * m,
            structure: if tp.dense {
                Structure::Dense
            } else {
                Structure::BlockDiagonal { ncells: m, n }
            },
            column_layout: None,
            cell_layout: None,
            block_reduction: None,
            static_pattern: tp.static_pattern.clone(),
            alg: tp.alg.clone(),
            method: tp.method.clone(),
            ros_end_value: tp.ros_end_value,
            dt_mode: tp.dt_mode,
            tol: Tolerances {
                abstol,
                reltol: tp.reltol,
                skip: if tp.skip.is_empty() {
                    Vec::new()
                } else {
                    (0..n * m).map(|k| tp.skip[k / m]).collect()
                },
            },
            named_abstol: None,
            controller: tp.controller.clone(),
            dt0: tp.dt0,
            dtmin: tp.dtmin,
            dtmax: tp.dtmax,
            maxiters: tp.maxiters,
            domain,
            binds: Vec::new(),
            // Set for each unit by `invoke`, from the leaf's.
            integrand: None,
            integrand_const: Vec::new(),
            imex_implicit: tp.imex_implicit.clone(),
            // No operator of a scoped leaf has held inputs.
            calls: Vec::new(),
            work: Default::default(),
            bound_work: Default::default(),
            scope: None,
            unit: None,
            // A DAE is a coupled node, which is always global.
            dae: None,
            frozen: Vec::new(),
            frozen_every: Vec::new(),
            dof_names: leaf.dof_names.clone(),
        };
        u.unit = Some(crate::leaf::UnitState {
            target: Box::new(UnitTargetHandle { target }),
            signal: Mutex::new(crate::leaf::UnitSignal::new(
                if self.kind == ScopeKind::Shard { m } else { 0 },
            )),
            ncells: m,
        });
        u
    }

    fn put_unit(&self, m: usize, whole: bool, u: LeafSpec<T>) {
        if let Ok(mut p) = self.pool.lock() {
            p.entry((m, whole)).or_default().push(u);
        }
    }
}

/// The handle a unit leaf keeps on its operators' target.
struct UnitTargetHandle<T> {
    target: Arc<Mutex<Target<T>>>,
}

/// Points a unit leaf's operators at a unit.
pub trait UnitTarget<T>: Send + Sync {
    fn set(
        &self,
        cells: Vec<usize>,
        model_dofs: Vec<usize>,
        bg: Arc<Vec<T>>,
        batch: Option<(Arc<crate::lanes::Batcher>, usize)>,
    );
    /// Why the unit's operators failed since it was set, as
    /// `operator <name>: <reason>`.
    fn faults(&self) -> Vec<String>;
    /// The model DOF of each of the unit's state indices, as last set.
    fn model_dofs(&self) -> Vec<usize>;
}

impl<T: Send + Sync> UnitTarget<T> for UnitTargetHandle<T> {
    fn set(
        &self,
        cells: Vec<usize>,
        model_dofs: Vec<usize>,
        bg: Arc<Vec<T>>,
        batch: Option<(Arc<crate::lanes::Batcher>, usize)>,
    ) {
        let mut tg = self.target.lock().expect("unit target");
        tg.cells = cells;
        tg.model_dofs = model_dofs;
        tg.bg = bg;
        tg.batch = batch;
        tg.faults.clear();
    }
    fn faults(&self) -> Vec<String> {
        let tg = self.target.lock().expect("unit target");
        tg.faults
            .iter()
            .map(|(o, e)| format!("operator {o}: {e}"))
            .collect()
    }
    fn model_dofs(&self) -> Vec<usize> {
        self.target.lock().expect("unit target").model_dofs.clone()
    }
}

/// What one unit's integration returned.
struct UnitResult<T> {
    x: Vec<T>,
    persist: LeafPersist,
    out: Result<LeafOutcome<T>, Error>,
    /// `R_c` of each of the unit's cells (§6.2) after the unit's attempts,
    /// under `shard`.
    signal: Vec<f64>,
    /// Why the unit's operators failed (§2.3).
    faults: Vec<String>,
    /// The stage values of its accepted steps, when the adjoint needs them.
    steps: Vec<CompactStepData<T>>,
    /// The bytes they keep for it.
    kept: usize,
}

/// How an error names the unit it happened in: its cell, or its shard.
fn unit_name(kind: ScopeKind, i: usize, cells: &[usize]) -> String {
    match kind {
        ScopeKind::Cell => format!("cell {}", cells[0]),
        ScopeKind::Shard => format!("shard {i} (cells {cells:?})"),
    }
}

/// `e`, naming the unit it happened in.
fn at_unit(e: Error, name: &str) -> Error {
    match e {
        Error::Config(s) => Error::Config(format!("{s} (at {name})")),
        Error::Unimplemented(s) => Error::Unimplemented(format!("{s} (at {name})")),
        Error::Run(s) => Error::Run(format!("{s} (at {name})")),
    }
}

/// Before a `shard` leaf's first invocation of a macro step: re-shards when
/// the macro step is one `reshard: {"every": k}` names, from the signal of
/// the previous macro step, then starts the macro step's signal at zero
/// (§6.2). The signal lives in the leaf's persistent state, so a resumed run
/// sees the one the uninterrupted run had.
fn start_macro_step<T: Scalar>(plan: &ScopePlan<T>, persist: &mut LeafPersist, k: usize) {
    let nc = plan.ncells;
    if persist.signal.len() != nc {
        persist.signal = vec![0.0; nc];
    }
    if persist.signal_step == Some(k) {
        return;
    }
    if let Some(every) = plan.reshard_every {
        if every > 0 && k > 0 && k.is_multiple_of(every) && !persist.units.is_empty() {
            // R_c of the previous macro step; zero when the leaf was not
            // invoked in it.
            let r = if persist.signal_step == Some(k - 1) {
                persist.signal.clone()
            } else {
                vec![0.0; nc]
            };
            reshard(plan, persist, &r);
        }
    }
    persist.signal.iter_mut().for_each(|x| *x = 0.0);
    persist.signal_step = Some(k);
}

/// Units can reach stops out of order relative to one another. Save their slices
/// on disk and assemble one model state when the last unit reaches each stop.
struct ScopedSamples<'a, 's, T> {
    file: std::fs::File,
    sample: &'a mut StopSample<'s, T>,
    counts: Vec<usize>,
    nc: usize,
    offsets: Vec<usize>,
    state: Vec<T>,
    bytes: Vec<u8>,
    failed: bool,
}

fn spool_error(e: std::io::Error) -> Error {
    Error::Run(format!("scoped output spool: {e}"))
}

#[cfg(all(feature = "zarr-output", not(target_arch = "wasm32")))]
fn output_spool() -> Result<std::fs::File, Error> {
    tempfile::tempfile().map_err(spool_error)
}

#[cfg(not(all(feature = "zarr-output", not(target_arch = "wasm32"))))]
fn output_spool() -> Result<std::fs::File, Error> {
    Err(Error::Unimplemented(
        "scoped streaming requires native Zarr output".into(),
    ))
}

impl<'a, 's, T: Scalar> ScopedSamples<'a, 's, T> {
    fn new(
        sample: &'a mut StopSample<'s, T>,
        bg: &[T],
        units: &[Vec<usize>],
        n: usize,
        nstops: usize,
    ) -> Result<Self, Error> {
        let mut offsets = vec![0];
        for cells in units {
            offsets.push(offsets.last().unwrap() + 8 * n * cells.len());
        }
        Ok(Self {
            file: output_spool()?,
            sample,
            counts: vec![0; nstops],
            nc: units.iter().map(Vec::len).sum(),
            offsets,
            state: bg.to_vec(),
            bytes: Vec::new(),
            failed: false,
        })
    }

    fn accept(
        &mut self,
        unit: usize,
        t: f64,
        x: &[T],
        stops: &[f64],
        units: &[Vec<usize>],
        dofs: &[usize],
    ) -> Result<(), Error> {
        if self.failed {
            return Ok(());
        }
        let result = self.write_sample(unit, t, x, stops, units, dofs);
        self.failed = result.is_err();
        result
    }

    fn write_sample(
        &mut self,
        unit: usize,
        t: f64,
        x: &[T],
        stops: &[f64],
        units: &[Vec<usize>],
        dofs: &[usize],
    ) -> Result<(), Error> {
        use std::io::{Read, Seek, SeekFrom, Write};
        let record = stops
            .binary_search_by(|stop| stop.total_cmp(&t))
            .map_err(|_| Error::Run(format!("unexpected scoped output stop at t={t}")))?;
        let stride = *self.offsets.last().unwrap();
        let base = stride
            .checked_mul(record)
            .and_then(|start| start.checked_add(stride).map(|_| start))
            .ok_or_else(|| Error::Run("scoped output spool exceeds the file size limit".into()))?;
        self.bytes.clear();
        self.bytes
            .extend(x.iter().flat_map(|v| v.to_f64().to_le_bytes()));
        self.file
            .seek(SeekFrom::Start((base + self.offsets[unit]) as u64))
            .map_err(spool_error)?;
        self.file.write_all(&self.bytes).map_err(spool_error)?;
        self.counts[record] += 1;
        if self.counts[record] == units.len() {
            self.file
                .seek(SeekFrom::Start(base as u64))
                .map_err(spool_error)?;
            for (i, cells) in units.iter().enumerate() {
                self.bytes.resize(self.offsets[i + 1] - self.offsets[i], 0);
                self.file.read_exact(&mut self.bytes).map_err(spool_error)?;
                for (j, bytes) in self.bytes.as_chunks::<8>().0.iter().enumerate() {
                    let dof = dofs[(j / cells.len()) * self.nc + cells[j % cells.len()]];
                    self.state[dof] = T::from_f64(f64::from_le_bytes(*bytes));
                }
            }
            (self.sample)(t, &self.state)?;
        }
        Ok(())
    }
}

/// One shard's accepted steps of an invocation, for the adjoint.
#[derive(Debug, Clone)]
pub(crate) struct UnitSteps<T> {
    pub(crate) cells: Vec<usize>,
    pub(crate) steps: Vec<CompactStepData<T>>,
}

/// What a replay gives one shard: its recorded steps and its clips.
struct UnitReplay {
    steps: Vec<[f64; 2]>,
    clips: Vec<(usize, Vec<usize>)>,
}

/// The composition of a recorded invocation: a record lists a shard's cells
/// only when they changed, so the others are the last ones listed
/// (spec/partitioning.md §11).
fn recorded_composition<T: Scalar>(
    leaf: &LeafSpec<T>,
    plan: &ScopePlan<T>,
    persist: &LeafPersist,
    shards: &[ShardRecord],
) -> Result<Vec<Vec<usize>>, Error> {
    let bad = |why: &str| Error::Run(format!("replay: leaf {}: {why}", leaf.id));
    let units = shards
        .iter()
        .enumerate()
        .map(|(i, r)| {
            r.cells
                .as_ref()
                .or_else(|| persist.recorded.get(i))
                .cloned()
                .ok_or_else(|| bad("the tape does not list the cells of every shard"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut seen = vec![false; plan.ncells];
    for &c in units.iter().flatten() {
        if c >= plan.ncells || std::mem::replace(&mut seen[c], true) {
            return Err(bad("the recorded shards are not a partition of its cells"));
        }
    }
    if seen.contains(&false) {
        return Err(bad("the recorded shards leave out a cell"));
    }
    Ok(units)
}

/// Each shard's part of the recorded invocation (spec/partitioning.md §11).
fn unit_replays<T: Scalar>(
    leaf: &LeafSpec<T>,
    plan: &ScopePlan<T>,
    units: &[Vec<usize>],
    call: &LeafCall<'_>,
    clips: &[(usize, Vec<usize>)],
) -> Result<Vec<UnitReplay>, Error> {
    let bad = |why: String| Error::Run(format!("replay: leaf {}: {why}", leaf.id));
    let shards = call
        .replay_shards
        .ok_or_else(|| bad("its record has no shards".into()))?;
    if shards.len() != units.len() {
        return Err(bad(format!(
            "its record has {} shards, the run {}",
            shards.len(),
            units.len()
        )));
    }
    let nc = plan.ncells;
    // Each cell's shard and position in it.
    let mut at = vec![(0, 0); nc];
    for (i, cells) in units.iter().enumerate() {
        for (k, &c) in cells.iter().enumerate() {
            at[c] = (i, k);
        }
    }
    let mut out = Vec::with_capacity(units.len());
    for r in shards {
        out.push(UnitReplay {
            steps: r.steps.clone(),
            clips: Vec::new(),
        });
    }
    // The record merges the shards' clips by the step index in a shard.
    for (step, dofs) in clips {
        for &d in dofs {
            let (i, k) = at[d % nc];
            let j = d / nc * units[i].len() + k;
            match out[i].clips.last_mut() {
                Some((s, v)) if s == step => v.push(j),
                _ => out[i].clips.push((*step, vec![j])),
            }
        }
    }
    for r in &mut out {
        for (_, v) in &mut r.clips {
            v.sort_unstable();
        }
    }
    Ok(out)
}

/// The adjoint of one invocation of a `dt_scope: shard` leaf
/// (spec/adjoint.md §5.1, §6.4): every shard's steps reversed over its own
/// state vector, on the executor threads, then merged. `lam` and `pbar` are
/// the model's cotangents, `np` the number of scalar parameters. Each shard sums
/// its own cotangents of those, and its contributions to array parameters and
/// to forcing ([`ShardShare`]); they are added in shard order, so the thread
/// count changes no bit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjoint<T: Scalar>(
    leaf: &LeafSpec<T>,
    plan: &ScopePlan<T>,
    units: Vec<UnitSteps<T>>,
    background: Vec<T>,
    lam: &mut [f64],
    pbar: &mut [f64],
    bound: &[bool],
    np: usize,
    forcing: Option<&ForcingAdjoint>,
) -> Result<(), Error> {
    let (n, nc) = (plan.n, plan.ncells);
    let whole = plan.whole_state.load(Ordering::Relaxed);
    let bg = Arc::new(background);
    let mut in_integrand = vec![false; n * nc];
    for &j in leaf.integrand.iter().flat_map(|(local, _)| local) {
        in_integrand[j] = true;
    }
    let threads = if cfg!(target_arch = "wasm32") {
        1
    } else {
        plan.threads
            .load(Ordering::Relaxed)
            .clamp(1, units.len().max(1))
    };
    type Reversed = Result<(Vec<f64>, Vec<f64>, ShardShare), Error>;
    let results: Vec<Mutex<Option<Reversed>>> = units.iter().map(|_| Mutex::new(None)).collect();
    let cells: Vec<Vec<usize>> = units.iter().map(|s| s.cells.clone()).collect();
    // Each shard's steps, taken by the thread that reverses it, which frees
    // them when it is done.
    let units: Vec<Mutex<Option<UnitSteps<T>>>> =
        units.into_iter().map(|s| Mutex::new(Some(s))).collect();
    let next = AtomicUsize::new(0);
    let array_inputs = ScopedArrayInputs::default();
    let lam_in: &[f64] = lam;
    let work = || {
        let _arrays = array_inputs.enter();
        let mut held: HashMap<usize, LeafSpec<T>> = HashMap::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = units.get(i) else { break };
            let UnitSteps { cells, steps } = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .expect("a shard is reversed once");
            let m = cells.len();
            let unit = held
                .entry(m)
                .or_insert_with(|| plan.take_unit(leaf, m, whole));
            let dofs: Vec<usize> = (0..n)
                .flat_map(|s| cells.iter().map(move |&c| leaf.dofs[s * nc + c]))
                .collect();
            unit.integrand = unit_integrand(leaf, &in_integrand, &cells, n, nc);
            let mut l: Vec<f64> = dofs.iter().map(|&d| lam_in[d]).collect();
            let mut pb = vec![0.0; np];
            let name = unit_name(plan.kind, i, &cells);
            let st = unit.unit.as_ref().expect("a unit leaf");
            st.target.set(cells, dofs, bg.clone(), None);
            let (out, share) = ShardShare::collect(|| {
                crate::adjoint::leaf_adjoint(unit, &steps, None, &mut l, &mut pb, bound)
            });
            let fault = st.target.faults().into_iter().next();
            let out = match (out, fault) {
                (Err(e), _) => Err(at_unit(e, &name)),
                (Ok(()), Some(f)) => Err(Error::Run(format!(
                    "adjoint: leaf {}: at {name}: {f}",
                    leaf.id
                ))),
                (Ok(()), None) => Ok((l, pb, share)),
            };
            *results[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(out);
        }
        for (m, u) in held {
            plan.put_unit(m, whole, u);
        }
    };
    if threads == 1 {
        work();
    } else {
        let profile = crate::profile::context();
        let params = crate::planned::ParamScope::context();
        std::thread::scope(|s| {
            for _ in 0..threads {
                let w = &work;
                let profile = profile.clone();
                let params = params.clone();
                crate::count_thread_start();
                s.spawn(move || {
                    let _profile = crate::profile::enter(profile);
                    let _params = params.enter();
                    w()
                });
            }
        });
    }
    for (r, cells) in results.into_iter().zip(&cells) {
        let (l, pb, share) = r
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .expect("every shard was reversed")?;
        let m = cells.len();
        for s in 0..n {
            for (k, &c) in cells.iter().enumerate() {
                lam[leaf.dofs[s * nc + c]] = l[s * m + k];
            }
        }
        for (a, b) in pbar.iter_mut().zip(pb) {
            *a += b;
        }
        share.merge_fields(pbar, bound);
        if let Some(a) = forcing {
            a.merge(share);
        }
    }
    Ok(())
}

/// The integrand's DOFs among a unit's, ascending.
fn unit_integrand<T: Scalar>(
    leaf: &LeafSpec<T>,
    in_integrand: &[bool],
    cells: &[usize],
    n: usize,
    nc: usize,
) -> Option<(Vec<usize>, f64)> {
    let m = cells.len();
    leaf.integrand.as_ref().map(|(_, w)| {
        let local = (0..n)
            .flat_map(|s| (0..m).map(move |k| (s, k)))
            .filter(|&(s, k)| in_integrand[s * nc + cells[k]])
            .map(|(s, k)| s * m + k)
            .collect();
        (local, *w)
    })
}

/// One invocation of a scoped leaf: every unit integrated over
/// `[call.t0, call.t1]` on the executor threads, then merged.
pub fn invoke<T: Scalar>(
    leaf: &LeafSpec<T>,
    plan: &ScopePlan<T>,
    u: &mut [T],
    persist: &mut LeafPersist,
    call: &LeafCall<'_>,
) -> Result<LeafOutcome<T>, Error> {
    invoke_sampled(leaf, plan, u, persist, call, None, None)
}

pub(crate) fn invoke_sampled<T: Scalar>(
    leaf: &LeafSpec<T>,
    plan: &ScopePlan<T>,
    u: &mut [T],
    persist: &mut LeafPersist,
    call: &LeafCall<'_>,
    sample: Option<&mut StopSample<'_, T>>,
    keep: Option<&mut Vec<UnitSteps<T>>>,
) -> Result<LeafOutcome<T>, Error> {
    if plan.kind == ScopeKind::Cell && (call.replay.is_some() || keep.is_some()) {
        return Err(Error::Unimplemented(format!(
            "leaf {}: replay with a recorded step sequence and the adjoint of a dt_scope cell leaf are not implemented (spec/partitioning.md §11)",
            leaf.id
        )));
    }
    let (n, nc) = (plan.n, plan.ncells);
    // The units: cells, or the shards of the current composition.
    if plan.kind == ScopeKind::Shard {
        if let Some(shards) = call.replay_shards {
            // The composition is the tape's: a replay runs no controller, so
            // it has no signal to re-compose the shards from.
            persist.shards = recorded_composition(leaf, plan, persist, shards)?;
        } else {
            if persist.shards.is_empty() {
                persist.shards = plan.initial_shards();
            }
            start_macro_step(plan, persist, call.macro_step);
        }
    }
    let units: Vec<Vec<usize>> = match plan.kind {
        ScopeKind::Cell => (0..nc).map(|c| vec![c]).collect(),
        ScopeKind::Shard => persist.shards.clone(),
    };
    if persist.units.len() != units.len() {
        persist.units = units.iter().map(|_| leaf.initial_persist()).collect();
    }
    let recorded = match call.replay {
        Some((_, clips)) => Some(unit_replays(leaf, plan, &units, call, clips)?),
        None => None,
    };
    // Each shard's steps are kept within its cells' part of the room left.
    let room = crate::kept_steps::room();
    let keeps = keep.is_some();
    // One evaluation for every unit, whose cells take their own values.
    let tol = leaf.tolerances(&|j| u[j].to_f64(), u.len(), call)?;
    let bg = Arc::new(u.to_vec());
    let samples = sample
        .filter(|_| !call.stops.is_empty())
        .map(|sample| ScopedSamples::new(sample, &bg, &units, n, call.stops.len()))
        .transpose()?
        .map(Mutex::new);
    let results: Vec<Mutex<Option<UnitResult<T>>>> =
        units.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    // Set when a lane panics: the others take no more units.
    let abort = std::sync::atomic::AtomicBool::new(false);
    // wasm32 has no threads: one executor and no lane pool (below), whose
    // lanes wait for each other. Results do not depend on either (§3), so
    // they are the same.
    let threads = if cfg!(target_arch = "wasm32") {
        1
    } else {
        plan.threads
            .load(Ordering::Relaxed)
            .clamp(1, units.len().max(1))
    };
    // Under `cell` with lane programs, each executor runs a lane pool of
    // `capacity` lanes (§3.2): one thread per lane, each integrating the
    // cells it takes, their evaluations served together (U19).
    let whole = plan.whole_state.load(Ordering::Relaxed);
    let pooled = !cfg!(target_arch = "wasm32")
        && plan.kind == ScopeKind::Cell
        && plan.capacity > 1
        && !whole
        && plan
            .template
            .sources
            .iter()
            .all(|s| matches!(s, UnitSource::Lanes(_)));
    let lanes_per = if pooled { plan.capacity } else { 1 };
    let panic_unit = plan.test_panic_unit.load(Ordering::Relaxed);
    let error_unit = plan.test_error_unit.load(Ordering::Relaxed);
    let panic_cell = (panic_unit != usize::MAX && plan.test_panic_in_serve.load(Ordering::Relaxed))
        .then_some(panic_unit);
    let batchers: Vec<Option<Arc<crate::lanes::Batcher>>> = (0..threads)
        .map(|_| pooled.then(|| Arc::new(crate::lanes::Batcher::new(lanes_per, panic_cell))))
        .collect();
    let persist_units = &persist.units;
    let signal_in = &persist.signal;
    // The leaf state's DOFs in the integrand of a functional over time
    // (spec/adjoint.md §2.1): each unit integrates its own part of it.
    let mut in_integrand = vec![false; n * nc];
    if let Some((local, _)) = &leaf.integrand {
        for &j in local {
            in_integrand[j] = true;
        }
    }
    let in_integrand = &in_integrand;
    let array_inputs = ScopedArrayInputs::default();
    let work = |k: usize| {
        let _arrays = array_inputs.enter();
        let batch = batchers[k / lanes_per]
            .as_ref()
            .map(|b| (Arc::clone(b), k % lanes_per));
        // Leaves the pool on every exit, a panic included, so no other lane
        // waits for this one; a panic also stops the other lanes.
        struct Abort<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Abort<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.store(true, Ordering::Relaxed);
                }
            }
        }
        let _abort = Abort(&abort);
        let _lane = crate::lanes::LaneGuard(batch.as_ref().map(|(b, _)| Arc::clone(b)));
        let mut held: HashMap<usize, LeafSpec<T>> = HashMap::new();
        loop {
            if abort.load(Ordering::Relaxed) {
                break;
            }
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= units.len() {
                break;
            }
            if panic_cell.is_none() && i == panic_unit {
                panic!("test: a panic in the lane integrating unit {i}");
            }
            let cells = &units[i];
            let m = cells.len();
            let unit = held
                .entry(m)
                .or_insert_with(|| plan.take_unit(leaf, m, whole));
            let model_dofs: Vec<usize> = (0..n)
                .flat_map(|s| cells.iter().map(move |&c| leaf.dofs[s * nc + c]))
                .collect();
            let mut x: Vec<T> = model_dofs.iter().map(|&d| bg[d]).collect();
            if leaf.named_abstol.is_some() {
                for (k, a) in unit.tol.abstol.iter_mut().enumerate() {
                    *a = tol.abstol[k / m * nc + cells[k % m]];
                }
            }
            // The integrand's DOFs among the unit's, ascending.
            unit.integrand = unit_integrand(leaf, in_integrand, cells, n, nc);
            let st = unit.unit.as_ref().expect("a unit leaf");
            st.target
                .set(cells.clone(), model_dofs, bg.clone(), batch.clone());
            // The unit's cells' R_c so far: its attempts add to it in order.
            if let Ok(mut sg) = st.signal.lock() {
                for (r, &c) in sg.r.iter_mut().zip(cells) {
                    *r = signal_in.get(c).copied().unwrap_or(0.0);
                }
            }
            let mut p = persist_units[i].clone();
            let mine = room / nc * m;
            let _room = (mine > 0).then(|| crate::kept_steps::Room::of(mine));
            let mut steps = Vec::new();
            let ucall = LeafCall {
                replay: recorded
                    .as_ref()
                    .map(|r| (r[i].steps.as_slice(), r[i].clips.as_slice())),
                replay_shards: None,
                record_stages: keeps,
                ..*call
            };
            let call = &ucall;
            let out = if i == error_unit {
                Err(Error::Run(format!("test: an error integrating unit {i}")))
            } else if let Some(samples) = &samples {
                let mut visit = |t, x: &[T]| {
                    samples
                        .lock()
                        .unwrap()
                        .accept(i, t, x, call.stops, &units, &leaf.dofs)
                };
                unit.invoke_sampled(&mut x, &mut p, call, Some(&mut visit), None)
            } else {
                unit.invoke_sampled(&mut x, &mut p, call, None, keeps.then_some(&mut steps))
            };
            let kept = if mine > 0 {
                mine - crate::kept_steps::room()
            } else {
                0
            };
            let signal = st.signal.lock().map(|s| s.r.clone()).unwrap_or_default();
            let faults = st.target.faults();
            *results[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(UnitResult {
                x,
                persist: p,
                out,
                signal,
                faults,
                steps,
                kept,
            });
        }
        for (m, u) in held {
            plan.put_unit(m, whole, u);
        }
    };
    let total = threads * lanes_per;
    if total == 1 {
        work(0);
    } else {
        // A panic in any lane ends every lane (above) and is re-raised here.
        let profile = crate::profile::context();
        // D260: the lanes' threads end with this `std::thread::scope`,
        // inside the caller's parameter scopes.
        let params = crate::planned::ParamScope::context();
        std::thread::scope(|s| {
            for k in 0..total {
                let w = &work;
                let profile = profile.clone();
                let params = params.clone();
                crate::count_thread_start();
                s.spawn(move || {
                    let _profile = crate::profile::enter(profile);
                    let _params = params.enter();
                    w(k)
                });
            }
        });
    }

    // Merge, units in order (§2.3, §2.4). Every unit was integrated, and
    // every unit that returned contributes, in unit order, whatever came
    // before it: its state, its counts to the sums and its record (so the
    // tape's per-cell counts are indexed by cell), and its part of the
    // integral. The leaf's code is the first non-success code in unit
    // order, naming its unit; an error a unit returned is returned after
    // the merge, the first in unit order. None of this depends on the
    // thread count.
    let mut merged = LeafOutcome {
        steps: Vec::new(),
        accepted: 0,
        rejected: 0,
        retcode: Retcode::Success,
        clips: Vec::new(),
        rhs_calls: 0,
        integral: 0.0,
        stage_data: Vec::new(),
        stop_states: Vec::new(),
        background: None,
        units: None,
        failure: None,
    };
    let mut counts = UnitCounts {
        accepted: Vec::new(),
        rejected: Vec::new(),
    };
    let mut shard_records = Vec::new();
    let mut unit_steps = Vec::new();
    let mut kept = 0;
    let mut first_error: Option<Error> = None;
    let mut stop_states: Vec<(f64, Vec<T>)> = Vec::new();
    // Clips by step index, as the leaf's state-vector indices (spec/tape.md §2).
    let mut clips: std::collections::BTreeMap<usize, std::collections::BTreeSet<usize>> =
        Default::default();
    for (i, r) in results.into_iter().enumerate() {
        let r = r
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .expect("every unit ran");
        let cells = &units[i];
        let m = cells.len();
        kept += r.kept;
        let out = match r.out {
            Ok(o) => o,
            Err(e) => {
                if first_error.is_none() {
                    first_error = Some(at_unit(e, &unit_name(plan.kind, i, cells)));
                }
                continue;
            }
        };
        for s in 0..n {
            for (k, &c) in cells.iter().enumerate() {
                u[leaf.dofs[s * nc + c]] = r.x[s * m + k];
            }
        }
        // The model state at each interior stop: the start state with every
        // unit's state at that stop.
        for (j, (ts, xs)) in out.stop_states.iter().enumerate() {
            if stop_states.len() <= j {
                stop_states.push((*ts, bg.as_ref().clone()));
            }
            for s in 0..n {
                for (k, &c) in cells.iter().enumerate() {
                    stop_states[j].1[leaf.dofs[s * nc + c]] = xs[s * m + k];
                }
            }
        }
        for (step, dofs) in &out.clips {
            let e = clips.entry(*step).or_default();
            e.extend(dofs.iter().map(|&j| (j / m) * nc + cells[j % m]));
        }
        persist.units[i] = r.persist;
        if keeps {
            unit_steps.push(UnitSteps {
                cells: cells.clone(),
                steps: r.steps,
            });
        }
        merged.accepted += out.accepted;
        merged.rejected += out.rejected;
        merged.rhs_calls += out.rhs_calls;
        merged.integral += out.integral;
        if merged.failure.is_none() && out.retcode != Retcode::Success {
            merged.retcode = out.retcode;
            let mut why = unit_name(plan.kind, i, cells);
            // The unit leaf's own reason, its states named by model DOF.
            if let Some(f) = &out.failure {
                why.push_str(": ");
                why.push_str(f);
            }
            for f in &r.faults {
                why.push_str("; ");
                why.push_str(f);
            }
            merged.failure = Some(why);
        }
        match plan.kind {
            ScopeKind::Cell => {
                counts.accepted.push(out.accepted);
                counts.rejected.push(out.rejected);
            }
            ScopeKind::Shard => {
                // A replay attempts no step, so it has no signal.
                if call.replay.is_none() {
                    for (k, &c) in cells.iter().enumerate() {
                        if let Some(&v) = r.signal.get(k) {
                            persist.signal[c] = v;
                        }
                    }
                }
                // A shard's cells on its first record and when they changed
                // since its last (§11).
                if persist.recorded.len() <= i {
                    persist.recorded.resize(i + 1, Vec::new());
                }
                let listed = (persist.recorded[i] != *cells).then(|| cells.clone());
                persist.recorded[i] = cells.clone();
                shard_records.push(ShardRecord {
                    cells: listed,
                    steps: out.steps.clone(),
                    accepted: out.accepted,
                    // A replay attempts no rejected step and reproduces the
                    // recorded count (spec/tape.md §2).
                    rejected: call
                        .replay_shards
                        .map_or(out.rejected, |recorded| recorded[i].rejected),
                });
            }
        }
    }
    if let Some(e) = first_error {
        return Err(e);
    }
    if room > 0 {
        crate::kept_steps::take_room(kept);
    }
    if let Some(keep) = keep {
        *keep = unit_steps;
        merged.background = Some(bg.to_vec());
    }
    // The integrand's constant part, constant over [t0, t1], as an
    // unscoped leaf adds it.
    merged.integral += leaf.psi_const(&bg) * (call.t1 - call.t0);
    merged.stop_states = stop_states;
    merged.clips = clips
        .into_iter()
        .map(|(k, d)| (k, d.into_iter().collect()))
        .collect();
    merged.units = Some(match plan.kind {
        ScopeKind::Cell => crate::leaf::UnitOutcome::Cells(counts),
        ScopeKind::Shard => crate::leaf::UnitOutcome::Shards(shard_records),
    });
    Ok(merged)
}

/// Re-composes a `shard` leaf's shards from the signal of the previous
/// macro step (§6.2). The new shards are kept in shard order, by their
/// smallest cell (§2.4).
fn reshard<T: Scalar>(plan: &ScopePlan<T>, persist: &mut LeafPersist, r: &[f64]) {
    let mut order: Vec<usize> = (0..plan.ncells).collect();
    // R_c descending, ties (equal bits) by cell index.
    order.sort_by(|&a, &b| {
        if r[a].to_bits() == r[b].to_bits() {
            a.cmp(&b)
        } else {
            r[b].total_cmp(&r[a]).then(a.cmp(&b))
        }
    });
    let (c, s) = (plan.ncells, persist.shards.len().max(1));
    let mut shards: Vec<Vec<usize>> = (0..s)
        .map(|k| {
            let mut v: Vec<usize> = order[k * c / s..(k + 1) * c / s].to_vec();
            v.sort_unstable();
            v
        })
        .filter(|v| !v.is_empty())
        .collect();
    shards.sort_by_key(|sh| sh[0]);
    // Each new shard's controller starts from the old shard that held its
    // smallest cell.
    let owner = |cell: usize| {
        persist
            .shards
            .iter()
            .position(|sh| sh.binary_search(&cell).is_ok())
            .unwrap_or(0)
    };
    let units: Vec<LeafPersist> = shards
        .iter()
        .map(|sh| persist.units[owner(sh[0])].clone())
        .collect();
    persist.shards = shards;
    persist.units = units;
}
