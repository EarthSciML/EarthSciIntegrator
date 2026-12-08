//! Whole-step XLA, milestone M2: a `split_explicit` node's step and a plan
//! map's application as branches of the step program ([`super::lowered`]).
//!
//! A split step is emitted as [`crate::split`] takes it, in the same
//! arithmetic order:
//!
//! - the frozen sum once at `y^n`, and the `frozen_first` tendency;
//! - an XLA `while` over the three RK stages (so every document is emitted
//!   once), each evaluating the slow tendency at its predictor, holding the
//!   fast operators' held inputs there (zeroing the `hold_first` ones after
//!   the first stage), and running its substeps in an inner `while`;
//! - per substep, the lagged inputs (D177), each fast leaf's step (a forward
//!   step, or a linearized θ-step whose block system is factored and solved
//!   in XLA with the leaf's own [`BlockReduction`] elimination order, row
//!   equilibration and acceptance tests included), the carried inputs, and
//!   the sums of the averaged inputs (D178);
//! - after the substeps, the scalar operators with their averaged inputs,
//!   and the slow-only update `y^n + Δ_k R`;
//! - after the last stage, the `finish_last` increment (D183).
//!
//! Every stage and substep time comes from the step's times
//! ([`super::split_times`]), computed on the host as the host computes them.
//!
//! A step raises a fault, and the driver replays the call on the host, when
//! its final state is not finite at a DOF it advances, or when a θ-step's
//! factorization is one the host would not accept as it is (a zero or
//! non-finite pivot, a multiplier or growth past the reduction's bounds, a
//! row scaling that is not exact): the host then retries without
//! equilibration or with pivoted dense LU, which this lowering does not
//! reproduce.

use super::lowered::{
    contribution, du_region, emit_doc, pred, sum_ops, xe, FaultFrame, OpLowering,
};
use super::lowered::{HeldLowering, MapLowering, SampleLowering};
use super::{refuse, LoweredMap, LoweredSplit};
use crate::leaf::{BindKind, LeafMethod, LeafSpec};
use crate::operator::Operator;
use crate::planned::PlannedOperator;
use crate::schedule::RunSpec;
use crate::Error;
use earthsci_integrator_solvers::implicit::ImplicitForm;
use earthsci_integrator_solvers::reduction::{BlockReduction, GROWTH, MULTIPLIER};
use std::sync::Arc;
use xla::{PrimitiveType, Shape, XlaBuilder, XlaComputation, XlaOp};

type Binds = Vec<(usize, BindKind)>;
type Runs = Vec<(usize, usize)>;

/// A held fast operator: its documents and where its values live in the
/// step's concatenated held values (`hall`) and lagged values (`lall`).
struct HeldOp {
    held: HeldLowering,
    binds: Binds,
    /// Its held values' offset in `hall`, and each observed's within them.
    base: usize,
    offs: Vec<usize>,
    len: usize,
    /// Its lagged-values document's entries' offsets in `lall`.
    lag_offs: Vec<usize>,
    lag_base: usize,
    carries: bool,
    /// The held observeds zeroed after the first stage (D197).
    zero_after_first: Vec<usize>,
}

/// A linearized θ-step's block system.
struct Theta {
    theta: f64,
    /// Blocks and lanes: leaf DOF `i` is row `i / nc` of lane `i % nc`.
    nb: usize,
    nc: usize,
    red: Arc<BlockReduction>,
    jac: OpLowering,
    jac_len: usize,
    /// Per layer, for each original entry slot and lane, the Jacobian
    /// output that adds into it, or `jac_len` (a zero).
    layers: Vec<Vec<i32>>,
}

enum FastKind {
    Forward,
    Theta(Box<Theta>),
}

struct Fast {
    id: String,
    runs: Runs,
    op: OpLowering,
    held: Option<usize>,
    binds: Binds,
    kind: FastKind,
}

/// A scalar operator, with its averaged inputs' place in `havg`.
struct Scalar {
    op: OpLowering,
    binds: Binds,
    avg: Option<Averaged>,
}

struct Averaged {
    sample: SampleLowering,
    base: usize,
    offs: Vec<usize>,
    len: usize,
}

/// A `split_explicit` node, lowered.
pub(crate) struct SplitLowering {
    id: String,
    ns: usize,
    slow: Vec<OpLowering>,
    slow_runs: Runs,
    frozen: Vec<OpLowering>,
    first: Option<(Vec<OpLowering>, Runs)>,
    held: Vec<HeldOp>,
    hall_len: usize,
    lall_len: usize,
    fast: Vec<Fast>,
    fast_runs: Runs,
    scalar: Vec<Scalar>,
    scalar_runs: Runs,
    avg_len: usize,
    finish: Vec<(OpLowering, Binds)>,
    finish_runs: Runs,
    slow_only: Runs,
    /// Every DOF the step advances: its final state is checked there.
    advanced: Runs,
}

fn planned<'o>(op: &'o Arc<dyn Operator<f64>>, who: &str) -> Result<&'o PlannedOperator, Error> {
    op.as_any()
        .and_then(|a| a.downcast_ref::<PlannedOperator>())
        .ok_or_else(|| {
            refuse(format!(
                "{who}: operator {}, which is not built from a plan",
                op.name()
            ))
        })
}

fn runs(dofs: &[usize]) -> Runs {
    super::runs_of(dofs)
}

fn union_runs(sets: &[&[usize]]) -> Runs {
    let mut all: Vec<usize> = sets.iter().flat_map(|s| s.iter().copied()).collect();
    all.sort_unstable();
    all.dedup();
    runs(&all)
}

/// The right-hand-side documents of `ops`, none of them held.
fn plain_docs(ops: &[Arc<dyn Operator<f64>>], who: &str) -> Result<Vec<OpLowering>, Error> {
    ops.iter()
        .map(|op| {
            planned(op, who)?
                .rhs_lowering()
                .map_err(|e| refuse(format!("{who}: operator {}: {e}", op.name())))
        })
        .collect()
}

/// Lowers split node `ls` of `spec`.
pub(crate) fn lower_split(spec: &RunSpec<f64>, ls: &LoweredSplit) -> Result<SplitLowering, Error> {
    let sp = &spec.schedule.splits[ls.idx];
    let who = format!("split_explicit {}", sp.id);
    let hold_first = spec.schedule.split_hold_first(ls.idx);
    let slow = plain_docs(&sp.slow.ops, &who)?;
    let frozen = plain_docs(&sp.slow.frozen, &who)?;
    let first = match &sp.frozen_first {
        None => None,
        Some(ff) => Some((plain_docs(&ff.ops, &who)?, runs(&ff.dofs))),
    };
    let mut held: Vec<HeldOp> = Vec::new();
    let (mut hall_len, mut lall_len) = (0usize, 0usize);
    let mut fast = Vec::new();
    for f in &sp.fast {
        let w = format!("{who}: fast leaf {}", f.id);
        let [op] = f.ops.as_slice() else {
            return Err(refuse(format!("{w}: more than one operator")));
        };
        let po = planned(op, &w)?;
        let rhs = po
            .rhs_lowering()
            .map_err(|e| refuse(format!("{w}: operator {}: {e}", op.name())))?;
        let hi = match po
            .held_lowering()
            .map_err(|e| refuse(format!("{w}: operator {}: {e}", op.name())))?
        {
            None => None,
            Some(h) => {
                if h.started || h.averaged.is_some() {
                    return Err(refuse(format!(
                        "{w}: operator {}: averaged or step-start inputs on a fast operator",
                        op.name()
                    )));
                }
                let (offs, len) = crate::planned::held_offsets(&h.lens);
                let (lag_offs, lag_len, carries) = match &h.lag {
                    None => (Vec::new(), 0, false),
                    Some(l) => {
                        let lens: Vec<usize> = l.entries.iter().map(|e| e.1 .1).collect();
                        let (o, n) = crate::planned::held_offsets(&lens);
                        (o, n, l.entries.iter().any(|e| e.2))
                    }
                };
                let zero_after_first = h
                    .names
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| hold_first.contains(n))
                    .map(|(i, _)| i)
                    .collect();
                held.push(HeldOp {
                    binds: f.binds.clone(),
                    base: hall_len,
                    offs,
                    len,
                    lag_offs,
                    lag_base: lall_len,
                    carries,
                    zero_after_first,
                    held: h,
                });
                hall_len += len;
                lall_len += lag_len;
                Some(held.len() - 1)
            }
        };
        let kind = fast_kind(f, po, &w)?;
        fast.push(Fast {
            id: f.id.clone(),
            runs: runs(&f.dofs),
            op: rhs,
            held: hi,
            binds: f.binds.clone(),
            kind,
        });
    }
    let mut scalar = Vec::new();
    let mut avg_len = 0usize;
    if let Some(sc) = &sp.scalar {
        for op in &sc.ops {
            let w = format!("{who}: scalar operator {}", op.name());
            let po = planned(op, &w)?;
            let rhs = po.rhs_lowering().map_err(|e| refuse(format!("{w}: {e}")))?;
            let avg = match po
                .held_lowering()
                .map_err(|e| refuse(format!("{w}: {e}")))?
            {
                None => None,
                Some(h) => {
                    let Some(sample) = h.averaged else {
                        return Err(refuse(format!("{w}: held inputs that are not averaged")));
                    };
                    let mut covered: Vec<usize> = sample.entries.iter().map(|e| e.0).collect();
                    covered.sort_unstable();
                    if covered != (0..h.names.len()).collect::<Vec<_>>() {
                        return Err(refuse(format!(
                            "{w}: held inputs that are not all averaged"
                        )));
                    }
                    let (offs, len) = crate::planned::held_offsets(&h.lens);
                    let a = Averaged {
                        sample,
                        base: avg_len,
                        offs,
                        len,
                    };
                    avg_len += len;
                    Some(a)
                }
            };
            scalar.push(Scalar {
                op: rhs,
                binds: sp.scalar_binds.get(op.name()).cloned().unwrap_or_default(),
                avg,
            });
        }
    }
    let mut finish = Vec::new();
    if let Some(fl) = &sp.finish_last {
        for (op, l) in fl.ops.iter().zip(plain_docs(&fl.ops, &who)?) {
            finish.push((
                l,
                sp.finish_binds.get(op.name()).cloned().unwrap_or_default(),
            ));
        }
    }
    let fast_dofs: Vec<usize> = sp
        .fast
        .iter()
        .flat_map(|f| f.dofs.iter().copied())
        .collect();
    let mut sets: Vec<&[usize]> = vec![&sp.slow_only, &fast_dofs];
    if let Some(sc) = &sp.scalar {
        sets.push(&sc.dofs);
    }
    if let Some(fl) = &sp.finish_last {
        sets.push(&fl.dofs);
    }
    Ok(SplitLowering {
        id: sp.id.clone(),
        ns: sp.substeps,
        slow,
        slow_runs: runs(&sp.slow.dofs),
        frozen,
        first,
        held,
        hall_len,
        lall_len,
        fast,
        fast_runs: union_runs(&[&fast_dofs]),
        scalar,
        scalar_runs: sp.scalar.as_ref().map_or_else(Vec::new, |s| runs(&s.dofs)),
        avg_len,
        finish,
        finish_runs: sp
            .finish_last
            .as_ref()
            .map_or_else(Vec::new, |s| runs(&s.dofs)),
        slow_only: runs(&sp.slow_only),
        advanced: union_runs(&sets),
    })
}

/// How fast leaf `f` steps: a forward step, or a linearized θ-step over the
/// leaf's certified block reduction.
fn fast_kind(f: &LeafSpec<f64>, po: &PlannedOperator, w: &str) -> Result<FastKind, Error> {
    let theta = match &f.method {
        LeafMethod::Erk(_) => return Ok(FastKind::Forward),
        LeafMethod::Imp(m, _) => match m.form {
            ImplicitForm::Theta { theta, .. } if theta == 0.0 => return Ok(FastKind::Forward),
            ImplicitForm::Theta {
                theta,
                linearized: true,
            } => theta,
            _ => return Err(refuse(format!("{w}: its method {}", f.alg))),
        },
        _ => return Err(refuse(format!("{w}: its method {}", f.alg))),
    };
    let LeafMethod::Imp(_, ls) = &f.method else {
        unreachable!("an implicit method")
    };
    let red = match (&f.block_reduction, &f.column_layout, &f.cell_layout) {
        (Some(r), None, None)
            if matches!(ls, earthsci_integrator_solvers::linalg::LinsolveKind::BlockLu { .. }) =>
        {
            r.clone()
        }
        _ => {
            return Err(refuse(format!(
                "{w}: a θ-step whose block system has no certified block reduction (block_lu over interleaved blocks); the general implicit solve is milestone M3"
            )))
        }
    };
    let earthsci_integrator_solvers::linalg::Structure::BlockDiagonal { ncells: nc, n: nb } =
        f.structure
    else {
        return Err(refuse(format!(
            "{w}: a θ-step over a structure that is not block diagonal"
        )));
    };
    if red.size() != nb || nb * nc != f.dofs.len() {
        return Err(refuse(format!(
            "{w}: a block reduction that does not cover the leaf"
        )));
    }
    let (jac, points) = po
        .jac_lowering()
        .map_err(|e| refuse(format!("{w}: its Jacobian: {e}")))?;
    let jac_len = jac.fragment().n_states();
    let ne = red.entries().len();
    let mut layers: Vec<Vec<i32>> = Vec::new();
    let dofs: &[usize] = &f.dofs;
    for &(k, row, col) in &points {
        let (Ok(lr), Ok(lc)) = (dofs.binary_search(&row), dofs.binary_search(&col)) else {
            continue;
        };
        if lr % nc != lc % nc {
            return Err(refuse(format!(
                "{w}: a Jacobian entry that crosses cell blocks"
            )));
        }
        let Some(slot) = red.entry_slot(lr / nc, lc / nc) else {
            return Err(refuse(format!(
                "{w}: a Jacobian entry outside its block reduction's pattern"
            )));
        };
        let at = slot * nc + lr % nc;
        match layers.iter_mut().find(|l| l[at] == jac_len as i32) {
            Some(l) => l[at] = k as i32,
            None => {
                let mut l = vec![jac_len as i32; ne * nc];
                l[at] = k as i32;
                layers.push(l);
            }
        }
    }
    Ok(FastKind::Theta(Box::new(Theta {
        theta,
        nb,
        nc,
        red,
        jac,
        jac_len,
        layers,
    })))
}

/// Lowers map node `lm` of `spec`.
pub(crate) fn lower_map(
    spec: &RunSpec<f64>,
    lm: &LoweredMap,
) -> Result<(MapLowering, Binds), Error> {
    let m = &spec.schedule.maps[lm.idx];
    let l =
        crate::planned::map_lowering(&*m.op).map_err(|e| refuse(format!("map {}: {e}", lm.id)))?;
    Ok((l, m.binds.clone()))
}

// ---------------------------------------------------------------------------
// Emission helpers.
// ---------------------------------------------------------------------------

fn c0(b: &XlaBuilder, v: f64) -> Result<XlaOp, String> {
    b.c0(v).map_err(xe)
}

fn zeros(b: &XlaBuilder, n: usize) -> Result<XlaOp, String> {
    b.c0(0.0f64)
        .and_then(|z| z.broadcast(&[n.max(1) as i64]))
        .map_err(xe)
}

fn scalar_at(v: &XlaOp, i: usize) -> Result<XlaOp, String> {
    v.slice_in_dim1(i as i64, i as i64 + 1, 0)
        .and_then(|x| x.reshape(&[]))
        .map_err(xe)
}

fn dyn_scalar(b: &XlaBuilder, v: &XlaOp, i: &XlaOp) -> Result<XlaOp, String> {
    let _ = b;
    v.dynamic_slice(&[i], &[1])
        .and_then(|x| x.reshape(&[]))
        .map_err(xe)
}

fn bcast(s: &XlaOp, n: usize) -> Result<XlaOp, String> {
    s.broadcast(&[n as i64]).map_err(xe)
}

fn segment(v: &XlaOp, at: usize, len: usize) -> Result<XlaOp, String> {
    v.slice_in_dim1(at as i64, (at + len) as i64, 0).map_err(xe)
}

fn put(b: &XlaBuilder, v: &XlaOp, at: usize, x: &XlaOp) -> Result<XlaOp, String> {
    let i = b.c0(at as i32).map_err(xe)?;
    v.dynamic_update_slice(x, &[i]).map_err(xe)
}

/// A constant predicate over the model state, true on `runs`; `None` when
/// it is true everywhere.
fn mask(b: &XlaBuilder, n: usize, runs: &[(usize, usize)]) -> Result<Option<XlaOp>, String> {
    if runs.len() == 1 && runs[0] == (0, n) {
        return Ok(None);
    }
    if runs.len() <= 32 {
        // A few runs: compares against an iota, no model-sized constant.
        return super::lowered::leaf_mask(b, n, runs);
    }
    let mut m = vec![0i32; n];
    for &(s, l) in runs {
        m[s..s + l].fill(1);
    }
    let c = b.c1(&m).map_err(xe)?;
    let z = b
        .c0(0i32)
        .and_then(|z| z.broadcast(&[n as i64]))
        .map_err(xe)?;
    Ok(Some(c.ne(&z).map_err(xe)?))
}

/// `on` where `m` holds, `off` elsewhere (everywhere when `m` is `None`).
fn select(m: &Option<XlaOp>, on: &XlaOp, off: &XlaOp) -> Result<XlaOp, String> {
    match m {
        Some(m) => m.select(on, off).map_err(xe),
        None => Ok(on.clone()),
    }
}

/// `p` with each bound entry set: `h` for a leaf or node binding, the macro
/// step for a macro one.
fn bind(
    b: &XlaBuilder,
    p: &XlaOp,
    binds: &[(usize, BindKind)],
    h: &XlaOp,
    macro_dt: &XlaOp,
) -> Result<XlaOp, String> {
    let mut p = p.clone();
    for &(i, k) in binds {
        let v = match k {
            BindKind::Macro => macro_dt,
            _ => h,
        };
        p = put(b, &p, i, &v.reshape(&[1]).map_err(xe)?)?;
    }
    Ok(p)
}

/// The values of `runs` of `y`, concatenated.
fn gather_runs(y: &XlaOp, runs: &[(usize, usize)]) -> Result<XlaOp, String> {
    let parts = runs
        .iter()
        .map(|&(s, l)| segment(y, s, l))
        .collect::<Result<Vec<_>, _>>()?;
    if parts.len() == 1 {
        return Ok(parts[0].clone());
    }
    parts[0].concat_in_dim(&parts[1..], 0).map_err(xe)
}

/// `y` with `runs` set from the concatenated `v`.
fn scatter_runs(
    b: &XlaBuilder,
    y: &XlaOp,
    runs: &[(usize, usize)],
    v: &XlaOp,
) -> Result<XlaOp, String> {
    let mut y = y.clone();
    let mut at = 0usize;
    for &(s, l) in runs {
        y = put(b, &y, s, &segment(v, at, l)?)?;
        at += l;
    }
    Ok(y)
}

fn any(p: &XlaOp) -> Result<XlaOp, String> {
    p.convert(PrimitiveType::S32)
        .and_then(|x| x.reduce_max(&[0], false))
        .and_then(|x| x.gt(&x.builder().c0(0i32)?))
        .map_err(xe)
}

fn not_finite_any(v: &XlaOp) -> Result<XlaOp, String> {
    any(&v.is_finite().and_then(|f| f.not()).map_err(xe)?)
}

fn or(a: &XlaOp, b: &XlaOp) -> Result<XlaOp, String> {
    a.or(b).map_err(xe)
}

/// The tuple `t`'s element `i`.
fn gte(t: &XlaOp, i: usize) -> Result<XlaOp, String> {
    t.get_tuple_element(i as i64).map_err(xe)
}

// ---------------------------------------------------------------------------
// Maps.
// ---------------------------------------------------------------------------

/// A map's application as a computation of `(u, h, times, p, branch)` →
/// `(u_new, bad)`, never bad (the interpreter checks nothing either).
pub(crate) fn map_branch(
    m: &(MapLowering, Binds),
    shape: &Shape,
    n: usize,
    name: &str,
) -> Result<XlaComputation, String> {
    let (ml, binds) = m;
    let b = XlaBuilder::new(&format!("map_{name}"));
    let faults = FaultFrame::open();
    let arg = b.parameter_s(0, shape, "arg").map_err(xe)?;
    let (u, h, times, p) = (gte(&arg, 0)?, gte(&arg, 1)?, gte(&arg, 2)?, gte(&arg, 3)?);
    let t = scalar_at(&times, 0)?;
    let macro_dt = scalar_at(&times, 2)?;
    let p = bind(&b, &p, binds, &h, &macro_dt)?;
    let blocks = emit_doc(&b, &ml.doc, &u, None, &p, &t)?;
    let mut y = u;
    for &(start, off, len) in &ml.targets {
        let v = du_region(&b, &blocks, off, len)?;
        y = put(&b, &y, start, &v)?;
    }
    let _ = n;
    let bad = faults.close(&pred(&b, false).map_err(xe)?)?;
    let root = b.tuple(&[y, bad]).map_err(xe)?;
    b.build(&root).map_err(xe)
}

// ---------------------------------------------------------------------------
// The split step.
// ---------------------------------------------------------------------------

/// Everything the substeps read from their stage, as one emission context.
struct Ctx<'a> {
    b: &'a XlaBuilder,
    n: usize,
    sl: &'a SplitLowering,
}

impl Ctx<'_> {
    /// The held values of held operator `i` in `hall`.
    fn held_of(&self, hall: &XlaOp, i: usize) -> Result<XlaOp, String> {
        let h = &self.sl.held[i];
        segment(hall, h.base, h.len)
    }

    /// The lagged-values document of held operator `i` at `(y, p, t)`, its
    /// entries concatenated (the op's segment of `lall`).
    fn lagged(
        &self,
        i: usize,
        y: &XlaOp,
        hall: &XlaOp,
        p: &XlaOp,
        t: &XlaOp,
    ) -> Result<Vec<XlaOp>, String> {
        let h = &self.sl.held[i];
        let lag = h.held.lag.as_ref().expect("a lagged operator");
        let held = self.held_of(hall, i)?;
        let blocks = emit_doc(self.b, &lag.doc, y, Some(&held), p, t)?;
        lag.entries
            .iter()
            .map(|&(_, (off, len), _)| du_region(self.b, &blocks, off, len))
            .collect()
    }

    /// One forward step of fast leaf `f` from `y` over `[ta, ta + hs]`.
    fn forward(
        &self,
        f: &Fast,
        y: &XlaOp,
        r: &XlaOp,
        held: Option<XlaOp>,
        p: &XlaOp,
        ta: &XlaOp,
        hs: &XlaOp,
    ) -> Result<XlaOp, String> {
        let b = self.b;
        let fx = sum_ops(b, self.n, [(&f.op, held, p.clone())], y, ta)?;
        let fx = (fx + r).map_err(xe)?;
        let m = mask(b, self.n, &f.runs)?;
        let unew = (y + (bcast(hs, self.n)? * fx).map_err(xe)?).map_err(xe)?;
        select(&m, &unew, y)
    }

    /// One linearized θ-step of fast leaf `f` from `y` over `[ta, ta + hs]`
    /// (`earthsci_integrator_solvers::implicit`, D198): `(σI − J(u_n)) Δ =
    /// f(u_n)/θ`, `σ = 1/(hθ)`, in the leaf's block reduction. Returns the
    /// new state and whether the host would not have accepted the solve as
    /// it is.
    #[allow(clippy::too_many_arguments)]
    fn theta(
        &self,
        f: &Fast,
        th: &Theta,
        y: &XlaOp,
        r: &XlaOp,
        held: Option<XlaOp>,
        p: &XlaOp,
        ta: &XlaOp,
        hs: &XlaOp,
    ) -> Result<(XlaOp, XlaOp), String> {
        let b = self.b;
        let (nb, nc) = (th.nb, th.nc);
        let red = &th.red;
        let nl = nb * nc;
        // f(u_n) over the leaf, divided by θ.
        let fx = sum_ops(b, self.n, [(&f.op, held.clone(), p.clone())], y, ta)?;
        let fx = (fx + r).map_err(xe)?;
        let inv = c0(b, 1.0 / th.theta)?;
        let rhs = (gather_runs(&fx, &f.runs)? * bcast(&inv, nl)?).map_err(xe)?;
        // J(u_n) into the reduction's entry slots: [entries, lanes].
        let blocks = emit_doc(b, &th.jac, y, held.as_ref(), p, ta)?;
        let du = du_region(b, &blocks, 0, th.jac_len)?;
        let du = du.concat_in_dim(&[zeros(b, 1)?], 0).map_err(xe)?;
        let ne = red.entries().len();
        let mut data = zeros(b, ne * nc)?;
        for l in &th.layers {
            let ix = b.c1(l).map_err(xe)?;
            data = (data + du.take(&ix, 0).map_err(xe)?).map_err(xe)?;
        }
        let data = data.reshape(&[ne as i64, nc as i64]).map_err(xe)?;
        // W = σI − J; the fill reads −0, as the host's implicit zero.
        let sigma = (c0(b, 1.0)? / (hs * c0(b, th.theta)?).map_err(xe)?).map_err(xe)?;
        let diag: Vec<i32> = red
            .entries()
            .iter()
            .map(|&k| i32::from(k / nb == k % nb))
            .collect();
        let dm = b
            .c1(&diag)
            .and_then(|d| d.ne(&b.c0(0i32)?.broadcast(&[ne as i64])?))
            .and_then(|d| d.broadcast_in_dim(&[ne as i64, nc as i64], &[0]))
            .map_err(xe)?;
        let sig = sigma.broadcast(&[ne as i64, nc as i64]).map_err(xe)?;
        let neg = data.neg().map_err(xe)?;
        let w_ent = dm.select(&(sig - &data).map_err(xe)?, &neg).map_err(xe)?;
        let np = red.positions().len();
        let mut a: Vec<XlaOp> = Vec::with_capacity(np);
        for s in 0..ne {
            a.push(
                w_ent
                    .slice_in_dim1(s as i64, s as i64 + 1, 0)
                    .and_then(|x| x.reshape(&[nc as i64]))
                    .map_err(xe)?,
            );
        }
        let negzero = c0(b, -0.0)?.broadcast(&[nc as i64]).map_err(xe)?;
        a.resize(np, negzero);
        let at = |i: usize, j: usize| red.slot(i, j).expect("a position of the factorization");
        // Row equilibration (D194): each row scaled by a power of two from
        // its largest and smallest nonzero magnitude.
        let one = c0(b, 1.0)?.broadcast(&[nc as i64]).map_err(xe)?;
        let mut rs: Vec<XlaOp> = vec![one.clone(); nb];
        let mut bad = pred(b, false).map_err(xe)?;
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (slot, &k) in red.positions().iter().enumerate() {
            rows[k / nb].push(slot);
        }
        let inf = c0(b, f64::INFINITY)?.broadcast(&[nc as i64]).map_err(xe)?;
        let zero = c0(b, 0.0)?.broadcast(&[nc as i64]).map_err(xe)?;
        for (i, slots) in rows.iter().enumerate() {
            let mut mx = zero.clone();
            let mut mn = inf.clone();
            for &s in slots {
                let v = a[s].abs().map_err(xe)?;
                // NaN never compares greater: as the host's `a > m`.
                mx = v.gt(&mx).and_then(|g| g.select(&v, &mx)).map_err(xe)?;
                let nz = v.gt(&zero).and_then(|g| g.and(&v.lt(&mn)?)).map_err(xe)?;
                mn = nz.select(&v, &mn).map_err(xe)?;
            }
            let s = row_scale(b, &mx, &mn, nc)?;
            for &q in slots {
                a[q] = (&a[q] * &s).map_err(xe)?;
            }
            rs[i] = s;
        }
        // The factorization, pivot by pivot, with the host's tests.
        let mut scale = zero.clone();
        for v in a.iter().take(ne) {
            let v = v.abs().map_err(xe)?;
            scale = v
                .gt(&scale)
                .and_then(|g| g.select(&v, &scale))
                .map_err(xe)?;
        }
        let mut grown = zero.clone();
        // The tests per lane, reduced once at the end: a reduction per test
        // would be a kernel per entry of the factorization.
        let no = pred(b, false)
            .and_then(|f| f.broadcast(&[nc as i64]))
            .map_err(xe)?;
        let mut bad_l = no.clone();
        let mut weak_l = no;
        let nonfinite = |v: &XlaOp| v.is_finite().and_then(|f| f.not()).map_err(xe);
        let mult = c0(b, MULTIPLIER)?.broadcast(&[nc as i64]).map_err(xe)?;
        for (prow, next, below) in red.pivots() {
            let d = a[at(prow, prow)].clone();
            let dbad = d
                .eq(&zero)
                .and_then(|z| z.or(&d.is_finite()?.not()?))
                .map_err(xe)?;
            bad_l = or(&bad_l, &dbad)?;
            for &q in next {
                bad_l = or(&bad_l, &nonfinite(&a[at(prow, q)])?)?;
            }
            for &i in below {
                let ip = at(i, prow);
                let z = a[ip].clone();
                bad_l = or(&bad_l, &nonfinite(&z)?)?;
                let weak = z.abs().and_then(|za| za.gt(&d.abs()?)).map_err(xe)?;
                weak_l = or(&weak_l, &weak)?;
                let m = (&z / &d).map_err(xe)?;
                let lost = z
                    .ne(&zero)
                    .and_then(|nz| nz.and(&m.eq(&zero)?))
                    .map_err(xe)?;
                let big = weak
                    .and(&m.abs().map_err(xe)?.gt(&mult).map_err(xe)?)
                    .map_err(xe)?;
                bad_l = or(&bad_l, &lost.or(&big).map_err(xe)?)?;
                a[ip] = m;
                for &q in next {
                    let (iq, pq) = (at(i, q), at(prow, q));
                    let prod = (&a[ip] * &a[pq]).map_err(xe)?;
                    let pa = prod.abs().map_err(xe)?;
                    grown = pa
                        .gt(&grown)
                        .and_then(|g| g.select(&pa, &grown))
                        .map_err(xe)?;
                    a[iq] = (&a[iq] - prod).map_err(xe)?;
                }
            }
        }
        // Accepted when partial pivoting would have taken every pivot, or
        // its growth is bounded.
        let bound = (&scale * c0(b, GROWTH)?.broadcast(&[nc as i64]).map_err(xe)?).map_err(xe)?;
        let over = any(&grown.gt(&bound).map_err(xe)?)?;
        bad = or(&bad, &any(&weak_l)?.and(&over).map_err(xe)?)?;
        // The scaled right-hand side, exact or retried by the host.
        let rows_b = rhs.reshape(&[nb as i64, nc as i64]).map_err(xe)?;
        let min_normal = c0(b, f64::MIN_POSITIVE)?
            .broadcast(&[nc as i64])
            .map_err(xe)?;
        let mut x: Vec<XlaOp> = Vec::with_capacity(nb);
        for (i, s) in rs.iter().enumerate() {
            let o = rows_b
                .slice_in_dim1(i as i64, i as i64 + 1, 0)
                .and_then(|v| v.reshape(&[nc as i64]))
                .map_err(xe)?;
            let v = (&o * s).map_err(xe)?;
            let scaled = s.ne(&one).and_then(|c| c.and(&o.ne(&zero)?)).map_err(xe)?;
            let inexact = v
                .is_finite()
                .and_then(|fin| fin.and(&v.abs()?.ge(&min_normal)?))
                .and_then(|ok| ok.not())
                .map_err(xe)?;
            bad_l = or(&bad_l, &scaled.and(&inexact).map_err(xe)?)?;
            x.push(v);
        }
        bad = or(&bad, &any(&bad_l)?)?;
        for (prow, _, below) in red.pivots() {
            for &i in below {
                let c = (&a[at(i, prow)] * &x[prow]).map_err(xe)?;
                x[i] = (&x[i] - c).map_err(xe)?;
            }
        }
        let piv: Vec<_> = red.pivots().collect();
        for &(prow, next, _) in piv.iter().rev() {
            for &q in next {
                let c = (&a[at(prow, q)] * &x[q]).map_err(xe)?;
                x[prow] = (&x[prow] - c).map_err(xe)?;
            }
            x[prow] = (&x[prow] / &a[at(prow, prow)]).map_err(xe)?;
        }
        let dx = x[0].concat_in_dim(&x[1..], 0).map_err(xe)?;
        bad = or(&bad, &not_finite_any(&dx)?)?;
        // Rows are lane vectors: row i, lane c is leaf DOF i·nc + c.
        let un = gather_runs(y, &f.runs)?;
        let unew = (un + dx).map_err(xe)?;
        Ok((scatter_runs(b, y, &f.runs, &unew)?, bad))
    }
}

/// `linalg::row_scale` per lane: `2^s` with `s` from the exponents of the
/// row's largest and smallest nonzero magnitudes, 1 for a row whose largest
/// is not positive and finite. Exponents and powers of two are formed by
/// exact scalings.
fn row_scale(b: &XlaBuilder, mx: &XlaOp, mn: &XlaOp, nc: usize) -> Result<XlaOp, String> {
    let k = |v: f64| -> Result<XlaOp, String> { c0(b, v)?.broadcast(&[nc as i64]).map_err(xe) };
    let emax = exponent(b, mx, nc)?;
    // A row with a positive finite max has a finite nonzero min.
    let safe_mn = mn.is_finite().and_then(|f| f.select(mn, mx)).map_err(xe)?;
    let emin = exponent(b, &safe_mn, nc)?;
    let (lo, hi) = (k(-1022.0)?, k(1023.0)?);
    let (clo, chi) = (c0(b, -1022.0)?, c0(b, 1023.0)?);
    let s = emax
        .neg()
        .and_then(|ne| ne.max(&(&lo - &emin)?))
        .and_then(|v| v.min(&(&hi - &emax)?))
        .and_then(|v| v.clamp(&clo, &chi))
        .map_err(xe)?;
    let p = pow2(b, &s, nc)?;
    let ok = mx
        .gt(&k(0.0)?)
        .and_then(|g| g.and(&mx.is_finite()?))
        .map_err(xe)?;
    ok.select(&p, &k(1.0)?).map_err(xe)
}

/// `⌊log2 x⌋` of a positive finite `x`, normal or subnormal, as an `f64`.
fn exponent(b: &XlaBuilder, x: &XlaOp, nc: usize) -> Result<XlaOp, String> {
    let k = |v: f64| -> Result<XlaOp, String> { c0(b, v)?.broadcast(&[nc as i64]).map_err(xe) };
    let mut m = x.clone();
    let mut e = k(0.0)?;
    // Down to [1, 2): x ≥ 2^step scales by 2^-step.
    for step in [512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
        let c = m.ge(&k(2f64.powi(step))?).map_err(xe)?;
        m = c
            .select(&(&m * k(2f64.powi(-step))?).map_err(xe)?, &m)
            .map_err(xe)?;
        e = c
            .select(&(&e + k(step as f64)?).map_err(xe)?, &e)
            .map_err(xe)?;
    }
    // Up to [1, 2): x < 2^(1-step) scales by 2^step (subnormals included).
    for step in [64, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
        let c = m.lt(&k(2f64.powi(1 - step))?).map_err(xe)?;
        m = c
            .select(&(&m * k(2f64.powi(step))?).map_err(xe)?, &m)
            .map_err(xe)?;
        e = c
            .select(&(&e - k(step as f64)?).map_err(xe)?, &e)
            .map_err(xe)?;
    }
    Ok(e)
}

/// `2^s` for an integer `s` in `[−1022, 1023]`, by exact scalings.
fn pow2(b: &XlaBuilder, s: &XlaOp, nc: usize) -> Result<XlaOp, String> {
    let k = |v: f64| -> Result<XlaOp, String> { c0(b, v)?.broadcast(&[nc as i64]).map_err(xe) };
    let mut r = s.clone();
    let mut v = k(1.0)?;
    for step in [512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
        let up = r.ge(&k(step as f64)?).map_err(xe)?;
        v = up
            .select(&(&v * k(2f64.powi(step))?).map_err(xe)?, &v)
            .map_err(xe)?;
        r = up
            .select(&(&r - k(step as f64)?).map_err(xe)?, &r)
            .map_err(xe)?;
        let down = r.le(&k(-(step as f64))?).map_err(xe)?;
        v = down
            .select(&(&v * k(2f64.powi(-step))?).map_err(xe)?, &v)
            .map_err(xe)?;
        r = down
            .select(&(&r + k(step as f64)?).map_err(xe)?, &r)
            .map_err(xe)?;
    }
    Ok(v)
}

/// A split step as a computation of `(u, h, times, p, branch)` →
/// `(u_new, bad)`.
pub(crate) fn split_branch(
    sl: &SplitLowering,
    shape: &Shape,
    n: usize,
) -> Result<XlaComputation, String> {
    let b = XlaBuilder::new(&format!("split_{}", sl.id));
    let faults = FaultFrame::open();
    let arg = b.parameter_s(0, shape, "arg").map_err(xe)?;
    let (u, times, p) = (gte(&arg, 0)?, gte(&arg, 2)?, gte(&arg, 3)?);
    let t0 = scalar_at(&times, 0)?;
    let ns = sl.ns;
    let stage_len = 3 + 2 * ns;
    // The frozen sum and the frozen_first tendency, once at y^n.
    let yn = u.clone();
    let frozen = sum_ops(
        &b,
        n,
        sl.frozen.iter().map(|o| (o, None, p.clone())),
        &yn,
        &t0,
    )?;
    let first = match &sl.first {
        Some((ops, _)) => sum_ops(&b, n, ops.iter().map(|o| (o, None, p.clone())), &yn, &t0)?,
        None => zeros(&b, 1)?,
    };
    let hall0 = zeros(&b, sl.hall_len)?;
    let lall0 = zeros(&b, sl.lall_len)?;
    let avg0 = zeros(&b, sl.avg_len)?;
    // Outer carry: (k, y, ystar, ystar_last, yn, frozen, first, C, p,
    // times, bad).
    let outer_init = b
        .tuple(&[
            b.c0(0i32).map_err(xe)?,
            yn.clone(),
            yn.clone(),
            yn.clone(),
            yn.clone(),
            frozen,
            first,
            lall0.clone(),
            p.clone(),
            times.clone(),
            pred(&b, false).map_err(xe)?,
        ])
        .map_err(xe)?;
    let outer_shape = outer_init.builder().get_shape(&outer_init).map_err(xe)?;
    let outer_cond = {
        let cb = XlaBuilder::new("stages_cond");
        let c = cb.parameter_s(0, &outer_shape, "c").map_err(xe)?;
        let go = gte(&c, 0)?.lt(&cb.c0(3i32).map_err(xe)?).map_err(xe)?;
        cb.build(&go).map_err(xe)?
    };
    let outer_body = stage_body(sl, &outer_shape, n, stage_len, &hall0, &avg0)?;
    let w = XlaOp::while_(outer_cond, outer_body, outer_init).map_err(xe)?;
    let mut y = gte(&w, 1)?;
    let ystar_last = gte(&w, 3)?;
    let mut bad = gte(&w, 10)?;
    // D183: the finishing operators at the last stage's predictor.
    if !sl.finish.is_empty() {
        let last = 3 + 2 * stage_len;
        let (tk, dk) = (scalar_at(&times, last)?, scalar_at(&times, last + 1)?);
        let macro_dt = scalar_at(&times, 2)?;
        let ops = sl
            .finish
            .iter()
            .map(|(o, bs)| Ok((o, None, bind(&b, &p, bs, &dk, &macro_dt)?)))
            .collect::<Result<Vec<_>, String>>()?;
        let fx = sum_ops(&b, n, ops, &ystar_last, &tk)?;
        let m = mask(&b, n, &sl.finish_runs)?;
        let yf = (&y + (bcast(&dk, n)? * fx).map_err(xe)?).map_err(xe)?;
        y = select(&m, &yf, &y)?;
    }
    let adv = gather_runs(&y, &sl.advanced)?;
    bad = or(&bad, &not_finite_any(&adv)?)?;
    let bad = faults.close(&bad)?;
    let root = b.tuple(&[y, bad]).map_err(xe)?;
    b.build(&root).map_err(xe)
}

/// One RK stage: the slow tendency, the holds, the substeps, the scalar
/// operators and the slow-only update.
fn stage_body(
    sl: &SplitLowering,
    shape: &Shape,
    n: usize,
    stage_len: usize,
    hall0: &XlaOp,
    avg0: &XlaOp,
) -> Result<XlaComputation, String> {
    let _ = (hall0, avg0);
    let b = XlaBuilder::new("stage");
    let faults = FaultFrame::open();
    let c = b.parameter_s(0, shape, "c").map_err(xe)?;
    let k = gte(&c, 0)?;
    let ystar = gte(&c, 2)?;
    let yn = gte(&c, 4)?;
    let frozen = gte(&c, 5)?;
    let first = gte(&c, 6)?;
    let carried = gte(&c, 7)?;
    let p = gte(&c, 8)?;
    let times = gte(&c, 9)?;
    let bad = gte(&c, 10)?;
    let ns = sl.ns;
    let base = (b.c0(3i32).map_err(xe)?
        + (&k * b.c0(stage_len as i32).map_err(xe)?).map_err(xe)?)
    .map_err(xe)?;
    let sv = times
        .dynamic_slice(&[&base], &[stage_len as i64])
        .map_err(xe)?;
    let (tk, dk, first_h) = (scalar_at(&sv, 0)?, scalar_at(&sv, 1)?, scalar_at(&sv, 2)?);
    let macro_dt = scalar_at(&times, 2)?;
    let cx = Ctx { b: &b, n, sl };
    // R = slow(y*) + frozen over the slow DOFs, zero elsewhere.
    let rs = sum_ops(
        &b,
        n,
        sl.slow.iter().map(|o| (o, None, p.clone())),
        &ystar,
        &tk,
    )?;
    let zn = zeros(&b, n)?;
    let mut r = select(
        &mask(&b, n, &sl.slow_runs)?,
        &(rs + &frozen).map_err(xe)?,
        &zn,
    )?;
    if let Some((_, fr)) = &sl.first {
        let is0 = k.eq(&b.c0(0i32).map_err(xe)?).map_err(xe)?;
        let rf = (&r + &first).map_err(xe)?;
        let m = mask(&b, n, fr)?;
        let rf = select(&m, &rf, &r)?;
        r = is0.select(&rf, &r).map_err(xe)?;
    }
    // The held inputs at y* (D176), the hold_first ones zero after the
    // first stage (D197).
    let mut hall = zeros(&b, sl.hall_len)?;
    let later = k.gt(&b.c0(0i32).map_err(xe)?).map_err(xe)?;
    for h in &sl.held {
        let pb = bind(&b, &p, &h.binds, &first_h, &macro_dt)?;
        let blocks = emit_doc(&b, &h.held.values, &ystar, None, &pb, &tk)?;
        for (i, &(off, len)) in h.held.value_slots.iter().enumerate() {
            let mut v = du_region(&b, &blocks, off, len)?;
            if h.zero_after_first.contains(&i) {
                v = later.select(&zeros(&b, len)?, &v).map_err(xe)?;
            }
            hall = put(&b, &hall, h.base + h.offs[i], &v)?;
        }
    }
    // The substeps.
    let mk = {
        let ks = [1i32, (ns / 2) as i32, ns as i32];
        let kv = b.c1(&ks).map_err(xe)?;
        kv.dynamic_slice(&[&k], &[1])
            .and_then(|x| x.reshape(&[]))
            .map_err(xe)?
    };
    // Inner carry: (s, mk, y, ystar, r, hall, last, C, sums, p, sv,
    // macro_dt, bad).
    let inner_init = b
        .tuple(&[
            b.c0(0i32).map_err(xe)?,
            mk.clone(),
            yn.clone(),
            ystar.clone(),
            r.clone(),
            hall,
            zeros(&b, sl.lall_len)?,
            carried,
            zeros(&b, sl.avg_len)?,
            p.clone(),
            sv.clone(),
            macro_dt.clone(),
            bad,
        ])
        .map_err(xe)?;
    let inner_shape = b.get_shape(&inner_init).map_err(xe)?;
    let inner_cond = {
        let cb = XlaBuilder::new("substeps_cond");
        let c = cb.parameter_s(0, &inner_shape, "c").map_err(xe)?;
        let go = gte(&c, 0)?.lt(&gte(&c, 1)?).map_err(xe)?;
        cb.build(&go).map_err(xe)?
    };
    let inner_body = substep_body(sl, &inner_shape, n)?;
    let w = XlaOp::while_(inner_cond, inner_body, inner_init).map_err(xe)?;
    let mut y = gte(&w, 2)?;
    let carried = gte(&w, 7)?;
    let sums = gte(&w, 8)?;
    let bad = gte(&w, 12)?;
    // D178: the scalar operators at y*, their averaged inputs the mean
    // over the substeps.
    if !sl.scalar.is_empty() {
        let mf = mk.convert(PrimitiveType::F64).map_err(xe)?;
        let havg = (&sums / bcast(&mf, sl.avg_len.max(1))?).map_err(xe)?;
        let ops = sl
            .scalar
            .iter()
            .map(|s| {
                let held = match &s.avg {
                    Some(a) => Some(segment(&havg, a.base, a.len)?),
                    None => None,
                };
                Ok((&s.op, held, bind(&b, &p, &s.binds, &dk, &macro_dt)?))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let rsc = sum_ops(&b, n, ops, &ystar, &tk)?;
        r = select(&mask(&b, n, &sl.scalar_runs)?, &(&r + rsc).map_err(xe)?, &r)?;
    }
    let _ = cx;
    // The slow-only states: y^n + Δ_k R.
    let ys = (&yn + (bcast(&dk, n)? * &r).map_err(xe)?).map_err(xe)?;
    if !sl.slow_only.is_empty() {
        y = select(&mask(&b, n, &sl.slow_only)?, &ys, &y)?;
    }
    let k1 = (&k + b.c0(1i32).map_err(xe)?).map_err(xe)?;
    let bad = faults.close(&bad)?;
    let root = b
        .tuple(&[
            k1,
            y.clone(),
            y,
            ystar,
            yn,
            frozen,
            first,
            carried,
            p,
            times,
            bad,
        ])
        .map_err(xe)?;
    b.build(&root).map_err(xe)
}

/// One substep: the lagged inputs, each fast leaf in order, the carried
/// inputs and the averaged inputs' sums.
fn substep_body(sl: &SplitLowering, shape: &Shape, n: usize) -> Result<XlaComputation, String> {
    let b = XlaBuilder::new("substep");
    let faults = FaultFrame::open();
    let c = b.parameter_s(0, shape, "c").map_err(xe)?;
    let s = gte(&c, 0)?;
    let mk = gte(&c, 1)?;
    let mut y = gte(&c, 2)?;
    let ystar = gte(&c, 3)?;
    let r = gte(&c, 4)?;
    let mut hall = gte(&c, 5)?;
    let mut lall = gte(&c, 6)?;
    let mut carried = gte(&c, 7)?;
    let mut sums = gte(&c, 8)?;
    let p = gte(&c, 9)?;
    let sv = gte(&c, 10)?;
    let macro_dt = gte(&c, 11)?;
    let mut bad = gte(&c, 12)?;
    let ns = sl.ns;
    let three = b.c0(3i32).map_err(xe)?;
    let ia = (&s + &three).map_err(xe)?;
    let ib = (&ia + b.c0(ns as i32).map_err(xe)?).map_err(xe)?;
    let ta = dyn_scalar(&b, &sv, &ia)?;
    let tb = dyn_scalar(&b, &sv, &ib)?;
    let dk = scalar_at(&sv, 1)?;
    let hs = (&tb - &ta).map_err(xe)?;
    let first = s.eq(&b.c0(0i32).map_err(xe)?).map_err(xe)?;
    let cx = Ctx { b: &b, n, sl };
    // D177: the lagged inputs, this substep's start state for the next,
    // the last substep's for this one (this one's own in the first); the
    // carried ones from the step's last substep end.
    for (i, h) in sl.held.iter().enumerate() {
        let Some(lag) = &h.held.lag else { continue };
        let pb = bind(&b, &p, &h.binds, &hs, &macro_dt)?;
        let now = cx.lagged(i, &y, &hall, &pb, &ta)?;
        for (j, &(hi, (_, len), is_carried)) in lag.entries.iter().enumerate() {
            let at = h.lag_base + h.lag_offs[j];
            let v = if is_carried {
                segment(&carried, at, len)?
            } else {
                let last = segment(&lall, at, len)?;
                first.select(&now[j], &last).map_err(xe)?
            };
            hall = put(&b, &hall, h.base + h.offs[hi], &v)?;
        }
        for (j, v) in now.iter().enumerate() {
            lall = put(&b, &lall, h.lag_base + h.lag_offs[j], v)?;
        }
    }
    // The fast leaves, each from the state the ones before it left.
    for f in &sl.fast {
        let held = match f.held {
            Some(i) => Some(cx.held_of(&hall, i)?),
            None => None,
        };
        let pb = bind(&b, &p, &f.binds, &hs, &macro_dt)?;
        match &f.kind {
            FastKind::Forward => {
                y = cx.forward(f, &y, &r, held, &pb, &ta, &hs)?;
            }
            FastKind::Theta(th) => {
                let (yn, fbad) = cx.theta(f, th, &y, &r, held, &pb, &ta, &hs)?;
                y = yn;
                bad = or(&bad, &fbad)?;
            }
        }
        let _ = &f.id;
    }
    // D177: the carried inputs at the substep's end state.
    for (i, h) in sl.held.iter().enumerate() {
        if !h.carries {
            continue;
        }
        let pb = bind(&b, &p, &h.binds, &hs, &macro_dt)?;
        let now = cx.lagged(i, &y, &hall, &pb, &tb)?;
        for (j, v) in now.iter().enumerate() {
            carried = put(&b, &carried, h.lag_base + h.lag_offs[j], v)?;
        }
    }
    // D178: the averaged inputs at the substep's end, the fast states as it
    // left them and every other state at the predictor.
    if sl.avg_len > 0 {
        let z = select(&mask(&b, n, &sl.fast_runs)?, &y, &ystar)?;
        for sc in &sl.scalar {
            let Some(a) = &sc.avg else { continue };
            let pb = bind(&b, &p, &sc.binds, &dk, &macro_dt)?;
            let blocks = emit_doc(&b, &a.sample.doc, &z, None, &pb, &tb)?;
            for &(hi, (off, len)) in &a.sample.entries {
                let v = du_region(&b, &blocks, off, len)?;
                let at = a.base + a.offs[hi];
                let acc = (segment(&sums, at, len)? + &v).map_err(xe)?;
                let v = first.select(&v, &acc).map_err(xe)?;
                sums = put(&b, &sums, at, &v)?;
            }
        }
    }
    let _ = contribution;
    let s1 = (&s + b.c0(1i32).map_err(xe)?).map_err(xe)?;
    let bad = faults.close(&bad)?;
    let root = b
        .tuple(&[
            s1, mk, y, ystar, r, hall, lall, carried, sums, p, sv, macro_dt, bad,
        ])
        .map_err(xe)?;
    b.build(&root).map_err(xe)
}
