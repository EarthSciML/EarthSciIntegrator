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
//! # The substep loop's data (D204)
//!
//! A substep changes only the fast states, so the loop carries only them:
//! each group of fast leaves that share DOFs (each leaf alone, when they
//! are disjoint) as the compact vector of its DOFs ([`FastLayout`]). Every
//! other state is read from the stage's `y^n` (`y*` for the averaged
//! inputs), which the loop never writes. Each document the loop emits is
//! rebound ([`SubOp`]): a state block that is a run of one group is read
//! from that group, any other from the full state, and a document with a
//! block that is partly fast reads the full state assembled from both. A
//! leaf's tendency is formed over its own DOFs only. The held values are
//! built once per stage and the lagged ones are their own input, never
//! written into the held values; forcing inputs that load held arrays are
//! placed once per stage. A θ-step's elimination runs in [`call`]s (one-trip
//! `while` loops), which XLA cannot fuse across: as straight-line code in one
//! computation, XLA fused every entry's dependency cone into each of its
//! consumers and recomputed the factorization hundreds of times over. Its
//! Jacobian enters as strided slices of the Jacobian document's blocks.
//!
//! A step raises a fault, and the driver replays the call on the host, when
//! its final state is not finite at a DOF it advances, or when a θ-step's
//! factorization is one the host would not accept as it is (a zero or
//! non-finite pivot, a multiplier or growth past the reduction's bounds, a
//! row scaling that is not exact): the host then retries without
//! equilibration or with pivoted dense LU, which this lowering does not
//! reproduce.

use super::lowered::{
    du_region, emit_doc, emit_slots, forcing_input, place, placeholder, pred, sum_ops, xe,
    zero_slot, FaultFrame, ForcingSlice, OpLowering,
};
use super::lowered::{HeldLowering, MapLowering, SampleLowering};
use super::{refuse, LoweredMap, LoweredSplit};
use crate::leaf::{BindKind, LeafMethod, LeafSpec};
use crate::operator::Operator;
use crate::planned::PlannedOperator;
use crate::schedule::RunSpec;
use crate::Error;
use earthsci_ast::simulate_array::tape::xla_emit::DuBlock;
use earthsci_integrator_solvers::implicit::ImplicitForm;
use earthsci_integrator_solvers::reduction::{BlockReduction, GROWTH, MULTIPLIER};
use std::sync::Arc;
use xla::{PrimitiveType, Shape, XlaBuilder, XlaComputation, XlaOp};

type Binds = Vec<(usize, BindKind)>;
type Runs = Vec<(usize, usize)>;

/// A held fast operator: its documents and where its values live.
struct HeldOp {
    held: HeldLowering,
    binds: Binds,
    /// Its lagged-values document's entries' offsets in its lagged values,
    /// and their offset in the step's concatenated lagged values (`lall`).
    lag_offs: Vec<usize>,
    lag_base: usize,
    lag_len: usize,
    carries: bool,
    /// The held observeds zeroed after the first stage (D197).
    zero_after_first: Vec<usize>,
    /// Each lagged or carried observed's `(offset in the held values,
    /// length, offset in the lagged values)`: a document of this operator
    /// reads it from the lagged values, never from the held ones.
    lag_ranges: Vec<(usize, usize, usize)>,
    /// The lagged-values document, inside the substep loop.
    lag_doc: Option<SubOp>,
}

/// A linearized θ-step's block system.
struct Theta {
    theta: f64,
    /// Blocks and lanes: leaf DOF `i` is row `i / nc` of lane `i % nc`.
    nb: usize,
    nc: usize,
    red: Arc<BlockReduction>,
    jac: SubOp,
    jac_len: usize,
    /// Per layer, for each original entry slot and lane, the Jacobian
    /// output that adds into it, or `jac_len` (a zero).
    layers: Vec<Vec<i32>>,
    /// The same, when every slot of every layer reads its lanes as an
    /// arithmetic run of outputs `(first, stride)` (or none of them,
    /// `None`): the layers are then strided slices of the Jacobian's
    /// blocks, never a gather from its whole assembled output.
    runs: Option<Vec<Vec<Option<(usize, usize)>>>>,
}

enum FastKind {
    Forward,
    Theta(Box<Theta>),
}

struct Fast {
    runs: Runs,
    /// Its len, its group of the substep loop's fast states and where its
    /// DOFs are in the group's vector; `whole` when they are all of it.
    len: usize,
    group: usize,
    in_group: Runs,
    whole: bool,
    op: SubOp,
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
    /// The sampled document, inside the substep loop.
    doc: SubOp,
    base: usize,
    offs: Vec<usize>,
    len: usize,
}

/// A document emitted inside the substep loop, its binding moved onto the
/// loop's slots: the loop-invariant full state (0, `y^n`, or `y*` for the
/// averaged inputs), the operator's held values (1), the zero vector (2),
/// the operator's lagged values (3, [`SLOT_LAG`]) and each group of fast
/// states (from [`SLOT_GROUP0`]). A state block that is a run of one group
/// is read from that group; one outside every fast DOF from slot 0. A
/// document with a block that is partly fast reads the whole state,
/// assembled, from slot 0 (`full`).
#[derive(Clone)]
struct SubOp {
    op: OpLowering,
    full: bool,
    /// The held arrays it loads as forcing: from the held values, placed
    /// once per stage (`site`, its index among the loop's hoisted forcing
    /// inputs), and from the lagged values, placed per substep.
    held_forcing: Vec<ForcingSlice>,
    lag_forcing: Vec<ForcingSlice>,
    site: Option<usize>,
    /// The held operator whose held values it reads.
    held_src: Option<usize>,
}

const SLOT_LAG: usize = 3;
const SLOT_GROUP0: usize = 4;

thread_local! {
    /// Debugging switches of the substep loop's layout, for tests: bit 0
    /// puts every fast leaf in one group, bit 1 reads every document's
    /// state from the assembled full state, bit 2 gathers a θ-step's
    /// Jacobian layers from its assembled output. None changes a result.
    ///
    /// Per thread: a test sets it for the programs it compiles on its own
    /// thread, and tests running in parallel on other threads never see it.
    static LAYOUT_PROBE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Sets [`LAYOUT_PROBE`] for programs compiled on this thread; for tests
/// only.
#[doc(hidden)]
pub fn set_split_layout_probe(bits: u8) {
    LAYOUT_PROBE.with(|c| c.set(bits));
}

fn probe(bit: u8) -> bool {
    LAYOUT_PROBE.with(|c| c.get()) & bit != 0
}

/// Where a state block lives in the substep loop.
enum Loc {
    Rest,
    Group(usize, usize),
    Mixed,
}

/// The substep loop's fast states: the fast leaves grouped so that no DOF
/// is in two groups (each leaf alone when they are disjoint), each group
/// carried as the compact vector of its DOFs, ascending.
struct FastLayout {
    groups: Vec<Runs>,
    glens: Vec<usize>,
    /// `[0, n)` in order: `(start, len, None)` outside every fast DOF,
    /// `(start, len, Some((g, off)))` a run of group `g` at its offset
    /// `off`.
    segs: Vec<(usize, usize, Option<(usize, usize)>)>,
}

impl FastLayout {
    /// The layout of fast leaves with DOFs `leaves` (each ascending) in a
    /// state of `n`, and each leaf's group.
    fn new(n: usize, leaves: &[&[usize]]) -> (FastLayout, Vec<usize>) {
        // Leaves that share a DOF share a group (union-find).
        let mut parent: Vec<usize> = (0..leaves.len()).collect();
        fn root(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        let mut owner = vec![usize::MAX; n];
        for (li, dofs) in leaves.iter().enumerate() {
            for &d in dofs.iter() {
                if owner[d] == usize::MAX {
                    owner[d] = li;
                } else {
                    let (a, b) = (root(&mut parent, owner[d]), root(&mut parent, li));
                    parent[a] = b;
                }
            }
        }
        if probe(1) {
            parent.iter_mut().for_each(|p| *p = 0);
        }
        let mut gid: Vec<usize> = vec![usize::MAX; leaves.len()];
        let mut of_leaf = Vec::with_capacity(leaves.len());
        let mut ng = 0usize;
        for li in 0..leaves.len() {
            let r = root(&mut parent, li);
            if gid[r] == usize::MAX {
                gid[r] = ng;
                ng += 1;
            }
            of_leaf.push(gid[r]);
        }
        let mut gdofs: Vec<Vec<usize>> = vec![Vec::new(); ng];
        for (li, dofs) in leaves.iter().enumerate() {
            gdofs[of_leaf[li]].extend_from_slice(dofs);
        }
        let mut groups = Vec::with_capacity(ng);
        let mut glens = Vec::with_capacity(ng);
        for d in gdofs.iter_mut() {
            d.sort_unstable();
            d.dedup();
            groups.push(runs(d));
            glens.push(d.len());
        }
        // The segments of [0, n).
        let mut segs: Vec<(usize, usize, Option<(usize, usize)>)> = Vec::new();
        let mut gat = vec![0usize; ng];
        let mut at = 0usize;
        let mut cuts: Vec<(usize, usize, usize)> = groups
            .iter()
            .enumerate()
            .flat_map(|(g, rs)| rs.iter().map(move |&(s, l)| (s, l, g)))
            .collect();
        cuts.sort_unstable();
        for (s, l, g) in cuts {
            if s > at {
                segs.push((at, s - at, None));
            }
            segs.push((s, l, Some((g, gat[g]))));
            gat[g] += l;
            at = s + l;
        }
        if at < n {
            segs.push((at, n - at, None));
        }
        (
            FastLayout {
                groups,
                glens,
                segs,
            },
            of_leaf,
        )
    }

    /// Where the block `[s, s + l)` is read from in the loop.
    fn locate(&self, s: usize, l: usize) -> Loc {
        if l == 0 {
            return Loc::Rest;
        }
        let i = self.segs.partition_point(|&(a, n, _)| a + n <= s);
        let (a, n, g) = self.segs[i];
        if s + l <= a + n {
            return match g {
                None => Loc::Rest,
                Some((g, off)) => Loc::Group(g, off + (s - a)),
            };
        }
        // Several segments: all outside the fast DOFs, or Mixed.
        let all_rest = self.segs[i..]
            .iter()
            .take_while(|&&(a, _, _)| a < s + l)
            .all(|x| x.2.is_none());
        if all_rest {
            Loc::Rest
        } else {
            Loc::Mixed
        }
    }

    /// Group `g`'s vector, gathered from the full state `y`.
    fn gather(&self, y: &XlaOp, g: usize) -> Result<XlaOp, String> {
        gather_runs(y, &self.groups[g])
    }

    /// The full state: `rest` outside the fast DOFs, the groups on them.
    fn assemble(&self, rest: &XlaOp, groups: &[XlaOp]) -> Result<XlaOp, String> {
        let parts = self
            .segs
            .iter()
            .map(|&(s, l, g)| match g {
                None => segment(rest, s, l),
                Some((g, off)) => segment(&groups[g], off, l),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if parts.len() == 1 {
            return Ok(parts[0].clone());
        }
        parts[0].concat_in_dim(&parts[1..], 0).map_err(xe)
    }

    /// `op`'s document rebound onto the substep loop's slots, the held
    /// observeds of `lag` (`(offset in the held values, length, offset in
    /// the lagged values)`) read from the lagged values.
    fn sub_op(
        &self,
        op: &OpLowering,
        lag: &[(usize, usize, usize)],
        held_src: Option<usize>,
    ) -> Result<SubOp, String> {
        let in_lag = |o: usize, l: usize| -> Result<Option<usize>, String> {
            for &(hs, hl, lo) in lag {
                if o >= hs && o + l <= hs + hl {
                    return Ok(Some(lo + (o - hs)));
                }
                if o < hs + hl && hs < o + l {
                    return Err(format!(
                        "document {}: a held state that is partly a lagged value",
                        op.name
                    ));
                }
            }
            Ok(None)
        };
        let mut binding = op.binding.clone();
        let mut full = probe(2);
        let mut moved = Vec::new();
        for blk in op.prog.program().state_layout() {
            let Some((slot, off)) = op.binding.get(&blk.name) else {
                continue;
            };
            let len = blk.shape.iter().product::<usize>();
            match slot {
                0 => match self.locate(off, len) {
                    Loc::Rest => {}
                    Loc::Group(g, o) => moved.push((blk.name.clone(), SLOT_GROUP0 + g, o)),
                    Loc::Mixed => full = true,
                },
                1 => {
                    if let Some(o) = in_lag(off, len)? {
                        binding.bind(blk.name.clone(), SLOT_LAG, o);
                    }
                }
                _ => {}
            }
        }
        if !full {
            for (name, s, o) in moved {
                binding.bind(name, s, o);
            }
        }
        let mut held_forcing = Vec::new();
        let mut lag_forcing = Vec::new();
        for mut piece in op.forcing.iter().cloned() {
            match in_lag(piece.src, piece.len)? {
                Some(lo) => {
                    piece.src = lo;
                    lag_forcing.push(piece);
                }
                None => held_forcing.push(piece),
            }
        }
        if !held_forcing.is_empty() && held_src.is_none() {
            return Err(format!(
                "document {}: held arrays as forcing with no held values",
                op.name
            ));
        }
        let mut op = op.clone();
        op.binding = binding;
        Ok(SubOp {
            op,
            full,
            held_forcing,
            lag_forcing,
            site: None,
            held_src,
        })
    }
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
    lall_len: usize,
    fl: FastLayout,
    fast: Vec<Fast>,
    scalar: Vec<Scalar>,
    scalar_runs: Runs,
    avg_len: usize,
    finish: Vec<(OpLowering, Binds)>,
    finish_runs: Runs,
    slow_only: Runs,
    /// Every DOF the step advances: its final state is checked there.
    advanced: Runs,
    /// How many forcing inputs the substep loop takes from its stage.
    sites: usize,
}

impl SplitLowering {
    /// Every document of the substep loop, in a fixed order.
    fn subs_mut(&mut self) -> Vec<&mut SubOp> {
        let mut v: Vec<&mut SubOp> = Vec::new();
        for h in &mut self.held {
            if let Some(d) = &mut h.lag_doc {
                v.push(d);
            }
        }
        for f in &mut self.fast {
            v.push(&mut f.op);
            if let FastKind::Theta(th) = &mut f.kind {
                v.push(&mut th.jac);
            }
        }
        for s in &mut self.scalar {
            if let Some(a) = &mut s.avg {
                v.push(&mut a.doc);
            }
        }
        v
    }

    fn subs(&self) -> Vec<&SubOp> {
        let mut v: Vec<&SubOp> = Vec::new();
        for h in &self.held {
            if let Some(d) = &h.lag_doc {
                v.push(d);
            }
        }
        for f in &self.fast {
            v.push(&f.op);
            if let FastKind::Theta(th) = &f.kind {
                v.push(&th.jac);
            }
        }
        for s in &self.scalar {
            if let Some(a) = &s.avg {
                v.push(&a.doc);
            }
        }
        v
    }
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
    let n = spec.problem.u0.len();
    let hold_first = spec.schedule.split_hold_first(ls.idx);
    let slow = plain_docs(&sp.slow.ops, &who)?;
    let frozen = plain_docs(&sp.slow.frozen, &who)?;
    let first = match &sp.frozen_first {
        None => None,
        Some(ff) => Some((plain_docs(&ff.ops, &who)?, runs(&ff.dofs))),
    };
    for f in &sp.fast {
        if f.dofs.windows(2).any(|w| w[0] >= w[1]) || f.dofs.last().is_some_and(|&d| d >= n) {
            return Err(refuse(format!(
                "{who}: fast leaf {}: DOFs that are not ascending",
                f.id
            )));
        }
    }
    let leaf_dofs: Vec<&[usize]> = sp.fast.iter().map(|f| &f.dofs[..]).collect();
    let (fl, of_leaf) = FastLayout::new(n, &leaf_dofs);
    let mut held: Vec<HeldOp> = Vec::new();
    let mut lall_len = 0usize;
    let mut fast = Vec::new();
    for (fi, f) in sp.fast.iter().enumerate() {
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
                let (offs, _) = crate::planned::held_offsets(&h.lens);
                let (lag_offs, lag_len, carries) = match &h.lag {
                    None => (Vec::new(), 0, false),
                    Some(l) => {
                        let lens: Vec<usize> = l.entries.iter().map(|e| e.1 .1).collect();
                        let (o, n) = crate::planned::held_offsets(&lens);
                        (o, n, l.entries.iter().any(|e| e.2))
                    }
                };
                let lag_ranges: Vec<(usize, usize, usize)> = match &h.lag {
                    None => Vec::new(),
                    Some(l) => l
                        .entries
                        .iter()
                        .zip(&lag_offs)
                        .map(|(&(hi, (_, len), _), &lo)| (offs[hi], len, lo))
                        .collect(),
                };
                let zero_after_first = h
                    .names
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| hold_first.contains(n))
                    .map(|(i, _)| i)
                    .collect();
                let hidx = held.len();
                let lag_doc = match &h.lag {
                    None => None,
                    Some(l) => Some(
                        fl.sub_op(&l.doc, &[], Some(hidx))
                            .map_err(|e| refuse(format!("{w}: {e}")))?,
                    ),
                };
                held.push(HeldOp {
                    binds: f.binds.clone(),
                    lag_offs,
                    lag_base: lall_len,
                    lag_len,
                    carries,
                    zero_after_first,
                    lag_ranges,
                    lag_doc,
                    held: h,
                });
                lall_len += lag_len;
                Some(hidx)
            }
        };
        let lag: &[(usize, usize, usize)] = hi.map_or(&[], |i| &held[i].lag_ranges);
        let rebind = |o: &OpLowering| {
            fl.sub_op(o, lag, hi)
                .map_err(|e| refuse(format!("{w}: {e}")))
        };
        let kind = fast_kind(f, po, &w, &rebind)?;
        let op = rebind(&rhs)?;
        // Where the leaf's DOFs are in its group's vector.
        let g = of_leaf[fi];
        let mut gd: Vec<usize> = Vec::with_capacity(fl.glens[g]);
        for &(s, l) in &fl.groups[g] {
            gd.extend(s..s + l);
        }
        let pos: Vec<usize> = f
            .dofs
            .iter()
            .map(|d| gd.binary_search(d).expect("a DOF of its group"))
            .collect();
        let in_group = runs(&pos);
        let whole = in_group.len() == 1 && in_group[0] == (0, fl.glens[g]);
        fast.push(Fast {
            runs: runs(&f.dofs),
            len: f.dofs.len(),
            group: g,
            in_group,
            whole,
            op,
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
                    let doc = fl
                        .sub_op(&sample.doc, &[], None)
                        .map_err(|e| refuse(format!("{w}: {e}")))?;
                    let a = Averaged {
                        sample,
                        doc,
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
    let mut sl = SplitLowering {
        id: sp.id.clone(),
        ns: sp.substeps,
        slow,
        slow_runs: runs(&sp.slow.dofs),
        frozen,
        first,
        held,
        lall_len,
        fl,
        fast,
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
        sites: 0,
    };
    // The forcing inputs placed once per stage.
    let mut sites = 0usize;
    for so in sl.subs_mut() {
        if !so.held_forcing.is_empty() {
            so.site = Some(sites);
            sites += 1;
        }
    }
    sl.sites = sites;
    if std::env::var_os("ESI_XLA_SPLIT_LAYOUT").is_some() {
        eprintln!(
            "split {}: n {n}, {} fast groups of {:?} DOFs in {:?} runs; {} stage forcing inputs",
            sl.id,
            sl.fl.groups.len(),
            sl.fl.glens,
            sl.fl.groups.iter().map(Vec::len).collect::<Vec<_>>(),
            sl.sites
        );
        for f in &sl.fast {
            if let FastKind::Theta(th) = &f.kind {
                let r = &th.red;
                let piv: Vec<_> = r.pivots().collect();
                eprintln!(
                    "  theta: nb {} nc {} entries {} positions {} cost {} pivots {} max below {} max next {} max below*next {} layers {} strided {}",
                    th.nb,
                    th.nc,
                    r.entries().len(),
                    r.positions().len(),
                    r.cost(),
                    piv.len(),
                    piv.iter().map(|p| p.2.len()).max().unwrap_or(0),
                    piv.iter().map(|p| p.1.len()).max().unwrap_or(0),
                    piv.iter().map(|p| p.1.len() * p.2.len()).max().unwrap_or(0),
                    th.layers.len(),
                    th.runs.is_some()
                );
                let mut hist = std::collections::BTreeMap::new();
                for p in &piv {
                    *hist.entry((p.2.len(), p.1.len())).or_insert(0usize) += 1;
                }
                eprintln!("  (below, next) -> pivots: {hist:?}");
            }
        }
        for so in sl.subs() {
            eprintln!(
                "  {}: full {}, held forcing {}, lagged forcing {}",
                so.op.name,
                so.full,
                so.held_forcing.len(),
                so.lag_forcing.len()
            );
        }
    }
    Ok(sl)
}

/// How fast leaf `f` steps: a forward step, or a linearized θ-step over the
/// leaf's certified block reduction.
fn fast_kind(
    f: &LeafSpec<f64>,
    po: &PlannedOperator,
    w: &str,
    rebind: &dyn Fn(&OpLowering) -> Result<SubOp, Error>,
) -> Result<FastKind, Error> {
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
    let jac_len = jac.fragment().du_len();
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
    let jac = rebind(&jac)?;
    let lane_runs = |l: &Vec<i32>| -> Option<Vec<Option<(usize, usize)>>> {
        (0..ne)
            .map(|slot| {
                let k = &l[slot * nc..(slot + 1) * nc];
                if k.iter().all(|&x| x == jac_len as i32) {
                    return Some(None);
                }
                let k0 = usize::try_from(k[0]).ok()?;
                let s = if nc > 1 {
                    usize::try_from(k[1] - k[0]).ok()?
                } else {
                    1
                };
                (k.iter()
                    .enumerate()
                    .all(|(c, &x)| x as usize == k0 + c * s && x != jac_len as i32))
                .then_some(Some((k0, s)))
            })
            .collect()
    };
    let runs = if probe(4) {
        None
    } else {
        layers.iter().map(lane_runs).collect::<Option<Vec<_>>>()
    };
    Ok(FastKind::Theta(Box::new(Theta {
        theta,
        nb,
        nc,
        red,
        jac,
        jac_len,
        layers,
        runs,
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

/// What the substep loop's documents read from their stage: each held
/// operator's held values and the forcing inputs placed once per stage.
struct Loop<'a> {
    b: &'a XlaBuilder,
    sl: &'a SplitLowering,
    hv: &'a [XlaOp],
    forcing: &'a [XlaOp],
    /// A run-time `1` (s32) that XLA cannot fold, for [`call`].
    one: XlaOp,
}

impl Loop<'_> {
    /// `so`'s document at the state `rest` outside the fast DOFs and
    /// `groups` on them, with its operator's lagged values `lagv`.
    fn emit(
        &self,
        so: &SubOp,
        rest: &XlaOp,
        groups: &[XlaOp],
        lagv: Option<&XlaOp>,
        p: &XlaOp,
        t: &XlaOp,
    ) -> Result<Vec<DuBlock>, String> {
        let b = self.b;
        let slot0 = if so.full {
            self.sl.fl.assemble(rest, groups)?
        } else {
            rest.clone()
        };
        let ph = placeholder(b)?;
        let held = match so.held_src {
            Some(i) => self.hv[i].clone(),
            None => ph.clone(),
        };
        let mut slots = vec![
            slot0,
            held,
            zero_slot(b, &so.op)?,
            lagv.cloned().unwrap_or_else(|| ph.clone()),
        ];
        slots.extend(groups.iter().cloned());
        let forcing = match so.op.fragment().forcing_len() {
            None => None,
            Some(_) => {
                let base = match so.site {
                    Some(k) => self.forcing[k].clone(),
                    None => forcing_input(b, &so.op, &[], &ph, p, t)?.expect("a forcing input"),
                };
                if so.lag_forcing.is_empty() {
                    Some(base)
                } else {
                    let l = lagv.ok_or_else(|| {
                        format!(
                            "document {}: lagged forcing without lagged values",
                            so.op.name
                        )
                    })?;
                    Some(place(b, base, &so.lag_forcing, l)?)
                }
            }
        };
        emit_slots(b, &so.op, slots, forcing, p, t)
    }

    /// One linearized θ-step of a fast leaf from its values `un`, `fx` its
    /// tendency there (`f(u_n)` plus the slow tendency) over its DOFs
    /// (`earthsci_integrator_solvers::implicit`, D199): `(σI − J(u_n)) Δ =
    /// f(u_n)/θ`, `σ = 1/(hθ)`, in the leaf's block reduction. Returns the
    /// new values and whether the host would not have accepted the solve as
    /// it is.
    #[allow(clippy::too_many_arguments)]
    fn theta(
        &self,
        th: &Theta,
        fx: &XlaOp,
        un: &XlaOp,
        rest: &XlaOp,
        groups: &[XlaOp],
        lagv: Option<&XlaOp>,
        p: &XlaOp,
        ta: &XlaOp,
        hs: &XlaOp,
    ) -> Result<(XlaOp, XlaOp), String> {
        let b = self.b;
        let (nb, nc) = (th.nb, th.nc);
        let red = &th.red;
        let nl = nb * nc;
        // f(u_n) over the leaf, divided by θ.
        let inv = c0(b, 1.0 / th.theta)?;
        let rhs = (fx * bcast(&inv, nl)?).map_err(xe)?;
        // J(u_n) into the reduction's entry slots: [entries, lanes].
        let blocks = self.emit(&th.jac, rest, groups, lagv, p, ta)?;
        let ne = red.entries().len();
        let mut data = zeros(b, ne * nc)?
            .reshape(&[ne as i64, nc as i64])
            .map_err(xe)?;
        // Each layer from the Jacobian's blocks: strided slices when its
        // slots read arithmetic runs that lie in one block, else a gather
        // from its assembled output (with a zero appended for `jac_len`).
        let mut du: Option<XlaOp> = None;
        for (li, l) in th.layers.iter().enumerate() {
            let rows = th.runs.as_ref().map(|r| &r[li]);
            let sliced = match rows {
                None => None,
                Some(rows) => {
                    let mut parts = Vec::with_capacity(ne);
                    for r in rows {
                        let v = match *r {
                            None => Some(zeros(b, nc)?),
                            Some((k0, st)) => {
                                let last = k0 + st * (nc - 1);
                                blocks
                                    .iter()
                                    .find(|blk| blk.offset <= k0 && last < blk.offset + blk.len)
                                    .map(|blk| {
                                        let a = (k0 - blk.offset) as i64;
                                        blk.value
                                            .slice_in_dim(
                                                a,
                                                a + (st * (nc - 1)) as i64 + 1,
                                                st as i64,
                                                0,
                                            )
                                            .map_err(xe)
                                    })
                                    .transpose()?
                            }
                        };
                        match v {
                            Some(v) => parts.push(v.reshape(&[1, nc as i64]).map_err(xe)?),
                            None => break,
                        }
                    }
                    (parts.len() == ne).then(|| concat(&parts)).transpose()?
                }
            };
            let layer = match sliced {
                Some(m) => m,
                None => {
                    if du.is_none() {
                        let d = du_region(b, &blocks, 0, th.jac_len)?;
                        du = Some(d.concat_in_dim(&[zeros(b, 1)?], 0).map_err(xe)?);
                    }
                    let ix = b.c1(l).map_err(xe)?;
                    du.as_ref()
                        .expect("assembled above")
                        .take(&ix, 0)
                        .and_then(|x| x.reshape(&[ne as i64, nc as i64]))
                        .map_err(xe)?
                }
            };
            data = (data + layer).map_err(xe)?;
        }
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
        let at = |i: usize, j: usize| red.slot(i, j).expect("a position of the factorization");
        let one_v = |bb: &XlaBuilder| -> Result<XlaOp, String> {
            c0(bb, 1.0)?.broadcast(&[nc as i64]).map_err(xe)
        };
        let zero_v = |bb: &XlaBuilder| -> Result<XlaOp, String> {
            c0(bb, 0.0)?.broadcast(&[nc as i64]).map_err(xe)
        };
        let row = |m: &XlaOp, i: usize| -> Result<XlaOp, String> {
            m.slice_in_dim1(i as i64, i as i64 + 1, 0)
                .and_then(|x| x.reshape(&[nc as i64]))
                .map_err(xe)
        };
        let stack = |v: &[XlaOp]| -> Result<XlaOp, String> {
            let rows = v
                .iter()
                .map(|x| x.reshape(&[1, nc as i64]).map_err(xe))
                .collect::<Result<Vec<_>, _>>()?;
            concat(&rows)
        };
        // Every phase below runs behind a `call` (one XLA `while` trip):
        // straight-line elimination code in one computation lets XLA fuse
        // each entry's whole dependency cone into every consumer, which
        // recomputes it hundreds of times.
        let mut rows_of: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (slot, &k) in red.positions().iter().enumerate() {
            rows_of[k / nb].push(slot);
        }
        // The positions: the entries, then the fill, −0 as the host's
        // implicit zero.
        let w_full = if np > ne {
            let fill = c0(b, -0.0)?
                .broadcast(&[(np - ne) as i64, nc as i64])
                .map_err(xe)?;
            w_ent.concat_in_dim(&[fill], 0).map_err(xe)?
        } else {
            w_ent
        };
        let entries = |_bb: &XlaBuilder, w: &XlaOp| -> Result<Vec<XlaOp>, String> {
            (0..np).map(|s| row(w, s)).collect::<Result<Vec<_>, _>>()
        };
        // Row equilibration (D194): each row scaled by a power of two from
        // its largest and smallest nonzero magnitude.
        let rs = {
            let init = vec![
                w_full.clone(),
                zeros(b, nb * nc)?
                    .reshape(&[nb as i64, nc as i64])
                    .map_err(xe)?,
            ];
            let out = call(b, &self.one, "theta_scales", init, |bb, v| {
                let a = entries(bb, &v[0])?;
                let zero = zero_v(bb)?;
                let inf = c0(bb, f64::INFINITY)?.broadcast(&[nc as i64]).map_err(xe)?;
                let mut rs = Vec::with_capacity(nb);
                for slots in &rows_of {
                    let mut mx = zero.clone();
                    let mut mn = inf.clone();
                    for &s in slots {
                        let v = a[s].abs().map_err(xe)?;
                        // NaN never compares greater: as the host's `a > m`.
                        mx = v.gt(&mx).and_then(|g| g.select(&v, &mx)).map_err(xe)?;
                        let nz = v.gt(&zero).and_then(|g| g.and(&v.lt(&mn)?)).map_err(xe)?;
                        mn = nz.select(&v, &mn).map_err(xe)?;
                    }
                    rs.push(row_scale(bb, &mx, &mn, nc)?);
                }
                Ok(vec![v[0].clone(), stack(&rs)?])
            })?;
            out[1].clone()
        };
        // The scaled entries, their largest magnitude, and the scaled
        // right-hand side, exact or retried by the host.
        let rows_b = rhs.reshape(&[nb as i64, nc as i64]).map_err(xe)?;
        let no = pred(b, false)
            .and_then(|f| f.broadcast(&[nc as i64]))
            .map_err(xe)?;
        let (amat, x0, scale, bad_l) = {
            // In place: the positions become the scaled ones, the
            // right-hand side the scaled one.
            let init = vec![w_full, rs, rows_b, zeros(b, nc)?, no.clone()];
            let out = call(b, &self.one, "theta_scaled", init, |bb, v| {
                let mut a = entries(bb, &v[0])?;
                let s: Vec<XlaOp> = (0..nb).map(|i| row(&v[1], i)).collect::<Result<_, _>>()?;
                for (i, slots) in rows_of.iter().enumerate() {
                    for &q in slots {
                        a[q] = (&a[q] * &s[i]).map_err(xe)?;
                    }
                }
                let zero = zero_v(bb)?;
                let one = one_v(bb)?;
                let mut scale = zero.clone();
                for v in a.iter().take(ne) {
                    let v = v.abs().map_err(xe)?;
                    scale = v
                        .gt(&scale)
                        .and_then(|g| g.select(&v, &scale))
                        .map_err(xe)?;
                }
                let min_normal = c0(bb, f64::MIN_POSITIVE)?
                    .broadcast(&[nc as i64])
                    .map_err(xe)?;
                let mut bad_l = pred(bb, false)
                    .and_then(|f| f.broadcast(&[nc as i64]))
                    .map_err(xe)?;
                let mut x = Vec::with_capacity(nb);
                for (i, si) in s.iter().enumerate() {
                    let o = row(&v[2], i)?;
                    let xv = (&o * si).map_err(xe)?;
                    let scaled = si.ne(&one).and_then(|c| c.and(&o.ne(&zero)?)).map_err(xe)?;
                    let inexact = xv
                        .is_finite()
                        .and_then(|fin| fin.and(&xv.abs()?.ge(&min_normal)?))
                        .and_then(|ok| ok.not())
                        .map_err(xe)?;
                    bad_l = or(&bad_l, &scaled.and(&inexact).map_err(xe)?)?;
                    x.push(xv);
                }
                Ok(vec![stack(&a)?, v[1].clone(), stack(&x)?, scale, bad_l])
            })?;
            (
                out[0].clone(),
                out[2].clone(),
                out[3].clone(),
                out[4].clone(),
            )
        };
        let mut a: Vec<XlaOp> = (0..np).map(|s| row(&amat, s)).collect::<Result<_, _>>()?;
        let mut x: Vec<XlaOp> = (0..nb).map(|i| row(&x0, i)).collect::<Result<_, _>>()?;
        // The factorization, pivot by pivot, with the host's tests, and the
        // forward elimination of the right-hand side, which at pivot `prow`
        // reads only what the factorization has finished with: in groups of
        // pivots, each group one call over the entries and rows it touches.
        let piv: Vec<(usize, &[usize], &[usize])> = red.pivots().collect();
        let cuts = pivot_groups(&piv);
        let mut acc = vec![zeros(b, nc)?, bad_l, no];
        for grp in cuts.iter().map(|r| &piv[r.clone()]) {
            let mut slots: Vec<usize> = Vec::new();
            let mut xr: Vec<usize> = Vec::new();
            for &(prow, next, below) in grp {
                slots.push(at(prow, prow));
                xr.push(prow);
                for &q in next {
                    slots.push(at(prow, q));
                }
                for &i in below {
                    slots.push(at(i, prow));
                    xr.push(i);
                    for &q in next {
                        slots.push(at(i, q));
                    }
                }
            }
            slots.sort_unstable();
            slots.dedup();
            xr.sort_unstable();
            xr.dedup();
            let mut init: Vec<XlaOp> = slots.iter().map(|&s| a[s].clone()).collect();
            init.extend(xr.iter().map(|&r| x[r].clone()));
            init.extend(acc.iter().cloned());
            let (ns_, nx) = (slots.len(), xr.len());
            let out = call(b, &self.one, "theta_pivots", init, |bb, v| {
                let ls = |s: usize| slots.binary_search(&s).expect("a touched slot");
                let lx = |r: usize| ns_ + xr.binary_search(&r).expect("a touched row");
                let mut v = v;
                let zero = zero_v(bb)?;
                let mult = c0(bb, MULTIPLIER)?.broadcast(&[nc as i64]).map_err(xe)?;
                let nonfinite = |v: &XlaOp| v.is_finite().and_then(|f| f.not()).map_err(xe);
                let (ig, ib, iw) = (ns_ + nx, ns_ + nx + 1, ns_ + nx + 2);
                for &(prow, next, below) in grp {
                    let d = v[ls(at(prow, prow))].clone();
                    let dbad = d
                        .eq(&zero)
                        .and_then(|z| z.or(&d.is_finite()?.not()?))
                        .map_err(xe)?;
                    v[ib] = or(&v[ib], &dbad)?;
                    for &q in next {
                        v[ib] = or(&v[ib], &nonfinite(&v[ls(at(prow, q))])?)?;
                    }
                    for &i in below {
                        let ip = ls(at(i, prow));
                        let z = v[ip].clone();
                        v[ib] = or(&v[ib], &nonfinite(&z)?)?;
                        let weak = z.abs().and_then(|za| za.gt(&d.abs()?)).map_err(xe)?;
                        v[iw] = or(&v[iw], &weak)?;
                        let m = (&z / &d).map_err(xe)?;
                        let lost = z
                            .ne(&zero)
                            .and_then(|nz| nz.and(&m.eq(&zero)?))
                            .map_err(xe)?;
                        let big = weak
                            .and(&m.abs().map_err(xe)?.gt(&mult).map_err(xe)?)
                            .map_err(xe)?;
                        v[ib] = or(&v[ib], &lost.or(&big).map_err(xe)?)?;
                        v[ip] = m;
                        for &q in next {
                            let (iq, pq) = (ls(at(i, q)), ls(at(prow, q)));
                            let prod = (&v[ip] * &v[pq]).map_err(xe)?;
                            let pa = prod.abs().map_err(xe)?;
                            v[ig] = pa
                                .gt(&v[ig])
                                .and_then(|g| g.select(&pa, &v[ig]))
                                .map_err(xe)?;
                            v[iq] = (&v[iq] - prod).map_err(xe)?;
                        }
                        // The forward elimination: x[i] −= m·x[prow].
                        let c = (&v[ip] * &v[lx(prow)]).map_err(xe)?;
                        v[lx(i)] = (&v[lx(i)] - c).map_err(xe)?;
                    }
                }
                Ok(v)
            })?;
            for (k, &s) in slots.iter().enumerate() {
                a[s] = out[k].clone();
            }
            for (k, &r) in xr.iter().enumerate() {
                x[r] = out[ns_ + k].clone();
            }
            acc = out[ns_ + nx..].to_vec();
        }
        let (grown, bad_l, weak_l) = (&acc[0], &acc[1], &acc[2]);
        // Accepted when partial pivoting would have taken every pivot, or
        // its growth is bounded.
        let bound = (&scale * c0(b, GROWTH)?.broadcast(&[nc as i64]).map_err(xe)?).map_err(xe)?;
        let over = any(&grown.gt(&bound).map_err(xe)?)?;
        let mut bad = pred(b, false).map_err(xe)?;
        bad = or(&bad, &any(weak_l)?.and(&over).map_err(xe)?)?;
        bad = or(&bad, &any(bad_l)?)?;
        // The back substitution, pivot by pivot in reverse, in the same
        // groups taken in reverse.
        for r in cuts.iter().rev() {
            let grp: Vec<_> = piv[r.clone()].iter().rev().copied().collect();
            let grp = &grp[..];
            let mut slots: Vec<usize> = Vec::new();
            let mut xr: Vec<usize> = Vec::new();
            for &(prow, next, _) in grp {
                slots.push(at(prow, prow));
                xr.push(prow);
                for &q in next {
                    slots.push(at(prow, q));
                    xr.push(q);
                }
            }
            slots.sort_unstable();
            slots.dedup();
            xr.sort_unstable();
            xr.dedup();
            let mut init: Vec<XlaOp> = slots.iter().map(|&s| a[s].clone()).collect();
            init.extend(xr.iter().map(|&r| x[r].clone()));
            let ns_ = slots.len();
            let out = call(b, &self.one, "theta_back", init, |_bb, v| {
                let ls = |s: usize| slots.binary_search(&s).expect("a touched slot");
                let lx = |r: usize| ns_ + xr.binary_search(&r).expect("a touched row");
                let mut v = v;
                for &(prow, next, _) in grp {
                    for &q in next {
                        let c = (&v[ls(at(prow, q))] * &v[lx(q)]).map_err(xe)?;
                        v[lx(prow)] = (&v[lx(prow)] - c).map_err(xe)?;
                    }
                    v[lx(prow)] = (&v[lx(prow)] / &v[ls(at(prow, prow))]).map_err(xe)?;
                }
                Ok(v)
            })?;
            for (k, &r) in xr.iter().enumerate() {
                x[r] = out[ns_ + k].clone();
            }
        }
        let dx = x[0].concat_in_dim(&x[1..], 0).map_err(xe)?;
        bad = or(&bad, &not_finite_any(&dx)?)?;
        // Rows are lane vectors: row i, lane c is leaf DOF i·nc + c.
        let unew = (un + dx).map_err(xe)?;
        Ok((unew, bad))
    }
}

/// What `op` adds into the model's tendency on the DOFs `runs`, as their
/// compact vector with zeros between its writes (the model-sized
/// [`super::lowered::contribution`] gathered over `runs`); `None` when it
/// writes nothing there but literal zeros.
fn leaf_contribution(
    b: &XlaBuilder,
    op: &OpLowering,
    blocks: &[DuBlock],
    runs: &[(usize, usize)],
) -> Result<Option<XlaOp>, String> {
    let mut parts: Vec<XlaOp> = Vec::new();
    let mut written = false;
    for &(s, l) in runs {
        let e = s + l;
        let mut ws: Vec<(usize, usize, usize)> = op
            .writes
            .iter()
            .filter(|w| w.0 < e && w.0 + w.2 > s)
            .copied()
            .collect();
        ws.sort_by_key(|w| w.0);
        let mut at = s;
        for (cs, po, len) in ws {
            let Some(block) = blocks
                .iter()
                .find(|blk| blk.offset <= po && po + len <= blk.offset + blk.len)
            else {
                continue; // written as a literal zero
            };
            let (lo, hi) = (cs.max(at), (cs + len).min(e));
            if lo >= hi {
                continue;
            }
            if lo > at {
                parts.push(zeros(b, lo - at)?);
            }
            let a = po + (lo - cs) - block.offset;
            parts.push(if a == 0 && hi - lo == block.len {
                block.value.clone()
            } else {
                segment(&block.value, a, hi - lo)?
            });
            written = true;
            at = hi;
        }
        if at < e {
            parts.push(zeros(b, e - at)?);
        }
    }
    if !written {
        return Ok(None);
    }
    if parts.len() == 1 {
        return Ok(parts.pop());
    }
    parts[0].concat_in_dim(&parts[1..], 0).map(Some).map_err(xe)
}

/// `f` applied to `inputs` inside an XLA `while` that runs once, `one`
/// being a run-time 1 that XLA cannot fold. xla-rs has no `call`; this is
/// one, and like a call it is a fusion boundary: XLA fuses an elementwise
/// producer into each of its consumers, so straight-line code with long
/// dependency chains and many consumers per value (an elimination) would
/// recompute each value's whole cone once per consumer. `f` returns values
/// of the inputs' shapes, in their order.
fn call(
    b: &XlaBuilder,
    one: &XlaOp,
    name: &str,
    inputs: Vec<XlaOp>,
    f: impl FnOnce(&XlaBuilder, Vec<XlaOp>) -> Result<Vec<XlaOp>, String>,
) -> Result<Vec<XlaOp>, String> {
    let k = inputs.len();
    let mut init = vec![b.c0(0i32).map_err(xe)?, one.clone()];
    init.extend(inputs);
    let t = b.tuple(&init).map_err(xe)?;
    let shape = b.get_shape(&t).map_err(xe)?;
    let cond = {
        let cb = XlaBuilder::new(&format!("{name}_cond"));
        let c = cb.parameter_s(0, &shape, "c").map_err(xe)?;
        let go = gte(&c, 0)?.lt(&gte(&c, 1)?).map_err(xe)?;
        cb.build(&go).map_err(xe)?
    };
    let body = {
        let bb = XlaBuilder::new(name);
        let c = bb.parameter_s(0, &shape, "c").map_err(xe)?;
        let vals = (0..k)
            .map(|i| gte(&c, 2 + i))
            .collect::<Result<Vec<_>, _>>()?;
        let out = f(&bb, vals)?;
        if out.len() != k {
            return Err(format!("call {name}: {} outputs for {k} inputs", out.len()));
        }
        let i1 = (gte(&c, 0)? + bb.c0(1i32).map_err(xe)?).map_err(xe)?;
        let mut root = vec![i1, gte(&c, 1)?];
        root.extend(out);
        let r = bb.tuple(&root).map_err(xe)?;
        bb.build(&r).map_err(xe)?
    };
    let w = XlaOp::while_(cond, body, t).map_err(xe)?;
    (0..k).map(|i| gte(&w, 2 + i)).collect()
}

/// About how much work one [`call`] of a θ-step's elimination takes: a
/// pivot counts one plus its `below·(next + 1)` updates (the count
/// [`BlockReduction::cost`] sums). Inside a call XLA still fuses each value
/// into its consumers and recomputes its dependency cone (D204), so the work
/// per call bounds that recomputation, while fewer calls cost less loop
/// overhead. 32 is about 8 pivots of a 40-level column's acoustic reduction
/// (cost 358 over 123 pivots), the fastest there of 1, 8 and 1000 pivots per
/// call; a pivot with more work than this takes a call alone. Grouping
/// changes no result: every update is the same operation in the same order.
const THETA_CALL_WORK: usize = 32;

thread_local! {
    /// Overrides [`THETA_CALL_WORK`] when nonzero, for programs compiled on
    /// this thread; for tests only.
    static THETA_WORK_PROBE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Sets [`THETA_WORK_PROBE`] (0 restores [`THETA_CALL_WORK`]) for programs
/// compiled on this thread; for tests only.
#[doc(hidden)]
pub fn set_theta_call_work(work: usize) {
    THETA_WORK_PROBE.with(|c| c.set(work));
}

/// The pivots `piv` cut into consecutive runs of about
/// [`THETA_CALL_WORK`] work each.
fn pivot_groups(piv: &[(usize, &[usize], &[usize])]) -> Vec<std::ops::Range<usize>> {
    let budget = match THETA_WORK_PROBE.with(|c| c.get()) {
        0 => THETA_CALL_WORK,
        w => w,
    };
    let mut out = Vec::new();
    let (mut start, mut work) = (0, 0usize);
    for (k, &(_, next, below)) in piv.iter().enumerate() {
        let w = 1 + below.len() * (next.len() + 1);
        if k > start && work + w > budget {
            out.push(start..k);
            (start, work) = (k, 0);
        }
        work += w;
    }
    if start < piv.len() {
        out.push(start..piv.len());
    }
    out
}

/// `parts` concatenated (one part as it is).
fn concat(parts: &[XlaOp]) -> Result<XlaOp, String> {
    match parts {
        [] => Err("nothing to concatenate".into()),
        [one] => Ok(one.clone()),
        _ => parts[0].concat_in_dim(&parts[1..], 0).map_err(xe),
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
    // Outer carry: (k, y*, y^n, frozen, first, C, p, times, bad[, the
    // previous stage's y*]). After a stage its result is the next one's
    // predictor, so the stage's state is not carried apart from y*.
    let mut init = vec![
        b.c0(0i32).map_err(xe)?,
        yn.clone(),
        yn.clone(),
        frozen,
        first,
        zeros(&b, sl.lall_len)?,
        p.clone(),
        times.clone(),
        pred(&b, false).map_err(xe)?,
    ];
    let keep_last = !sl.finish.is_empty();
    if keep_last {
        init.push(yn.clone());
    }
    let outer_init = b.tuple(&init).map_err(xe)?;
    let outer_shape = b.get_shape(&outer_init).map_err(xe)?;
    let outer_cond = {
        let cb = XlaBuilder::new("stages_cond");
        let c = cb.parameter_s(0, &outer_shape, "c").map_err(xe)?;
        let go = gte(&c, 0)?.lt(&cb.c0(3i32).map_err(xe)?).map_err(xe)?;
        cb.build(&go).map_err(xe)?
    };
    let outer_body = stage_body(sl, &outer_shape, n, stage_len, keep_last)?;
    let w = XlaOp::while_(outer_cond, outer_body, outer_init).map_err(xe)?;
    let mut y = gte(&w, 1)?;
    let mut bad = gte(&w, 8)?;
    // D183: the finishing operators at the last stage's predictor.
    if keep_last {
        let ystar_last = gte(&w, 9)?;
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

/// Where the substep loop's carry keeps what is not in its fixed part:
/// the fast groups, each fast leaf's slow tendency, each held operator's
/// held values and the stage's forcing inputs.
struct InnerIx {
    groups: usize,
    r: usize,
    hv: usize,
    forcing: usize,
}

impl InnerIx {
    /// After `(s, mk, y*, y^n, last, C, sums, p, sv, macro_dt, bad)`.
    fn of(sl: &SplitLowering) -> InnerIx {
        let groups = 11;
        let r = groups + sl.fl.groups.len();
        let hv = r + sl.fast.len();
        let forcing = hv + sl.held.len();
        InnerIx {
            groups,
            r,
            hv,
            forcing,
        }
    }
}

/// One RK stage: the slow tendency, the holds, the substeps, the scalar
/// operators and the slow-only update.
fn stage_body(
    sl: &SplitLowering,
    shape: &Shape,
    n: usize,
    stage_len: usize,
    keep_last: bool,
) -> Result<XlaComputation, String> {
    let b = XlaBuilder::new("stage");
    let faults = FaultFrame::open();
    let c = b.parameter_s(0, shape, "c").map_err(xe)?;
    let k = gte(&c, 0)?;
    let ystar = gte(&c, 1)?;
    let yn = gte(&c, 2)?;
    let frozen = gte(&c, 3)?;
    let first = gte(&c, 4)?;
    let carried = gte(&c, 5)?;
    let p = gte(&c, 6)?;
    let times = gte(&c, 7)?;
    let bad = gte(&c, 8)?;
    let ns = sl.ns;
    let base = (b.c0(3i32).map_err(xe)?
        + (&k * b.c0(stage_len as i32).map_err(xe)?).map_err(xe)?)
    .map_err(xe)?;
    let sv = times
        .dynamic_slice(&[&base], &[stage_len as i64])
        .map_err(xe)?;
    let (tk, dk, first_h) = (scalar_at(&sv, 0)?, scalar_at(&sv, 1)?, scalar_at(&sv, 2)?);
    let macro_dt = scalar_at(&times, 2)?;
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
    // first stage (D197), each operator's concatenated in its order.
    let later = k.gt(&b.c0(0i32).map_err(xe)?).map_err(xe)?;
    let mut hv = Vec::with_capacity(sl.held.len());
    for h in &sl.held {
        let pb = bind(&b, &p, &h.binds, &first_h, &macro_dt)?;
        let blocks = emit_doc(&b, &h.held.values, &ystar, None, &pb, &tk)?;
        let mut parts = Vec::with_capacity(h.held.value_slots.len());
        for (i, &(off, len)) in h.held.value_slots.iter().enumerate() {
            let mut v = du_region(&b, &blocks, off, len)?;
            if h.zero_after_first.contains(&i) {
                v = later.select(&zeros(&b, len)?, &v).map_err(xe)?;
            }
            parts.push(v);
        }
        hv.push(if parts.is_empty() {
            zeros(&b, 1)?
        } else {
            concat(&parts)?
        });
    }
    // The forcing inputs the substeps' documents load held arrays into,
    // placed here once: they do not change over the substeps.
    let mut forcing = Vec::with_capacity(sl.sites);
    for so in sl.subs() {
        if so.site.is_some() {
            let src = &hv[so.held_src.expect("checked when lowered")];
            forcing.push(
                forcing_input(&b, &so.op, &so.held_forcing, src, &p, &tk)?
                    .expect("a forcing input"),
            );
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
    let ix = InnerIx::of(sl);
    let mut init = vec![
        b.c0(0i32).map_err(xe)?,
        mk.clone(),
        ystar.clone(),
        yn.clone(),
        zeros(&b, sl.lall_len)?,
        carried,
        zeros(&b, sl.avg_len)?,
        p.clone(),
        sv.clone(),
        macro_dt.clone(),
        bad,
    ];
    debug_assert_eq!(init.len(), ix.groups);
    for g in 0..sl.fl.groups.len() {
        init.push(sl.fl.gather(&yn, g)?);
    }
    for f in &sl.fast {
        init.push(gather_runs(&r, &f.runs)?);
    }
    init.extend(hv.iter().cloned());
    init.extend(forcing);
    let inner_init = b.tuple(&init).map_err(xe)?;
    let inner_shape = b.get_shape(&inner_init).map_err(xe)?;
    let inner_cond = {
        let cb = XlaBuilder::new("substeps_cond");
        let c = cb.parameter_s(0, &inner_shape, "c").map_err(xe)?;
        let go = gte(&c, 0)?.lt(&gte(&c, 1)?).map_err(xe)?;
        cb.build(&go).map_err(xe)?
    };
    let inner_body = substep_body(sl, &inner_shape, &ix)?;
    let w = XlaOp::while_(inner_cond, inner_body, inner_init).map_err(xe)?;
    let groups = (0..sl.fl.groups.len())
        .map(|g| gte(&w, ix.groups + g))
        .collect::<Result<Vec<_>, _>>()?;
    // The fast states as the substeps left them, every other state at y^n.
    let mut y = sl.fl.assemble(&yn, &groups)?;
    let carried = gte(&w, 5)?;
    let sums = gte(&w, 6)?;
    let bad = gte(&w, 10)?;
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
    // The slow-only states: y^n + Δ_k R.
    if !sl.slow_only.is_empty() {
        let ys = (&yn + (bcast(&dk, n)? * &r).map_err(xe)?).map_err(xe)?;
        y = select(&mask(&b, n, &sl.slow_only)?, &ys, &y)?;
    }
    let k1 = (&k + b.c0(1i32).map_err(xe)?).map_err(xe)?;
    let bad = faults.close(&bad)?;
    let mut out = vec![k1, y, yn, frozen, first, carried, p, times, bad];
    if keep_last {
        out.push(ystar);
    }
    let root = b.tuple(&out).map_err(xe)?;
    b.build(&root).map_err(xe)
}

/// One substep: the lagged inputs, each fast leaf in order, the carried
/// inputs and the averaged inputs' sums. Only the fast states change in
/// it, each group as its own vector.
fn substep_body(sl: &SplitLowering, shape: &Shape, ix: &InnerIx) -> Result<XlaComputation, String> {
    let b = XlaBuilder::new("substep");
    let faults = FaultFrame::open();
    let c = b.parameter_s(0, shape, "c").map_err(xe)?;
    let s = gte(&c, 0)?;
    let mk = gte(&c, 1)?;
    let ystar = gte(&c, 2)?;
    let yn = gte(&c, 3)?;
    let mut lall = gte(&c, 4)?;
    let mut carried = gte(&c, 5)?;
    let mut sums = gte(&c, 6)?;
    let p = gte(&c, 7)?;
    let sv = gte(&c, 8)?;
    let macro_dt = gte(&c, 9)?;
    let mut bad = gte(&c, 10)?;
    let ng = sl.fl.groups.len();
    let mut groups = (0..ng)
        .map(|g| gte(&c, ix.groups + g))
        .collect::<Result<Vec<_>, _>>()?;
    let rl = (0..sl.fast.len())
        .map(|i| gte(&c, ix.r + i))
        .collect::<Result<Vec<_>, _>>()?;
    let hv = (0..sl.held.len())
        .map(|i| gte(&c, ix.hv + i))
        .collect::<Result<Vec<_>, _>>()?;
    let forcing = (0..sl.sites)
        .map(|i| gte(&c, ix.forcing + i))
        .collect::<Result<Vec<_>, _>>()?;
    let ns = sl.ns;
    let three = b.c0(3i32).map_err(xe)?;
    let ia = (&s + &three).map_err(xe)?;
    let ib = (&ia + b.c0(ns as i32).map_err(xe)?).map_err(xe)?;
    let ta = dyn_scalar(&b, &sv, &ia)?;
    let tb = dyn_scalar(&b, &sv, &ib)?;
    let dk = scalar_at(&sv, 1)?;
    let hs = (&tb - &ta).map_err(xe)?;
    let first = s.eq(&b.c0(0i32).map_err(xe)?).map_err(xe)?;
    // `ta == ta` is true at any time that is not NaN, which a time never
    // is; XLA does not fold it.
    let one = ta
        .eq(&ta)
        .and_then(|t| t.convert(PrimitiveType::S32))
        .map_err(xe)?;
    let lp = Loop {
        b: &b,
        sl,
        hv: &hv,
        forcing: &forcing,
        one,
    };
    // D177: the lagged inputs, this substep's start state for the next,
    // the last substep's for this one (this one's own in the first); the
    // carried ones from the step's last substep end. Each operator reads
    // them from its own lagged values.
    let mut lagv: Vec<Option<XlaOp>> = vec![None; sl.held.len()];
    let mut now_all: Vec<XlaOp> = Vec::new();
    for (i, h) in sl.held.iter().enumerate() {
        let (Some(lag), Some(doc)) = (&h.held.lag, &h.lag_doc) else {
            continue;
        };
        let pb = bind(&b, &p, &h.binds, &hs, &macro_dt)?;
        let blocks = lp.emit(doc, &yn, &groups, None, &pb, &ta)?;
        let mut parts = Vec::with_capacity(lag.entries.len());
        for (j, &(_, (off, len), is_carried)) in lag.entries.iter().enumerate() {
            let now = du_region(&b, &blocks, off, len)?;
            let at = h.lag_base + h.lag_offs[j];
            parts.push(if is_carried {
                segment(&carried, at, len)?
            } else {
                first.select(&now, &segment(&lall, at, len)?).map_err(xe)?
            });
            now_all.push(now);
        }
        lagv[i] = Some(concat(&parts)?);
    }
    if sl.lall_len > 0 {
        lall = concat(&now_all)?;
    }
    // The fast leaves, each from the state the ones before it left.
    for (fi, f) in sl.fast.iter().enumerate() {
        let lag = f.held.and_then(|i| lagv[i].as_ref());
        let pb = bind(&b, &p, &f.binds, &hs, &macro_dt)?;
        let blocks = lp.emit(&f.op, &yn, &groups, lag, &pb, &ta)?;
        // f(u_n) + R over the leaf's DOFs, as the host sums them.
        let mut fx = zeros(&b, f.len)?;
        if let Some(cf) = leaf_contribution(&b, &f.op.op, &blocks, &f.runs)? {
            fx = (fx + cf).map_err(xe)?;
        }
        let fx = (fx + &rl[fi]).map_err(xe)?;
        let g = f.group;
        let un = if f.whole {
            groups[g].clone()
        } else {
            gather_runs(&groups[g], &f.in_group)?
        };
        let unew = match &f.kind {
            FastKind::Forward => (&un + (bcast(&hs, f.len)? * fx).map_err(xe)?).map_err(xe)?,
            FastKind::Theta(th) => {
                let (unew, fbad) = lp.theta(th, &fx, &un, &yn, &groups, lag, &pb, &ta, &hs)?;
                bad = or(&bad, &fbad)?;
                unew
            }
        };
        groups[g] = if f.whole {
            unew
        } else {
            // The group's vector with the leaf's DOFs replaced.
            let glen = sl.fl.glens[g];
            let mut parts = Vec::new();
            let (mut at, mut li) = (0usize, 0usize);
            for &(s, l) in &f.in_group {
                if s > at {
                    parts.push(segment(&groups[g], at, s - at)?);
                }
                parts.push(segment(&unew, li, l)?);
                li += l;
                at = s + l;
            }
            if at < glen {
                parts.push(segment(&groups[g], at, glen - at)?);
            }
            concat(&parts)?
        };
    }
    // D177: the carried inputs at the substep's end state.
    if sl.held.iter().any(|h| h.carries) {
        let mut parts = Vec::new();
        for h in &sl.held {
            let (Some(lag), Some(doc)) = (&h.held.lag, &h.lag_doc) else {
                continue;
            };
            if !h.carries {
                parts.push(segment(&carried, h.lag_base, h.lag_len)?);
                continue;
            }
            let pb = bind(&b, &p, &h.binds, &hs, &macro_dt)?;
            let blocks = lp.emit(doc, &yn, &groups, None, &pb, &tb)?;
            for &(_, (off, len), _) in &lag.entries {
                parts.push(du_region(&b, &blocks, off, len)?);
            }
        }
        carried = concat(&parts)?;
    }
    // D178: the averaged inputs at the substep's end, the fast states as it
    // left them and every other state at the predictor.
    if sl.avg_len > 0 {
        let mut parts: Vec<(usize, XlaOp)> = Vec::new();
        for sc in &sl.scalar {
            let Some(a) = &sc.avg else { continue };
            let pb = bind(&b, &p, &sc.binds, &dk, &macro_dt)?;
            let blocks = lp.emit(&a.doc, &ystar, &groups, None, &pb, &tb)?;
            for &(hi, (off, len)) in &a.sample.entries {
                let v = du_region(&b, &blocks, off, len)?;
                let at = a.base + a.offs[hi];
                let acc = (segment(&sums, at, len)? + &v).map_err(xe)?;
                parts.push((at, first.select(&v, &acc).map_err(xe)?));
            }
        }
        parts.sort_by_key(|x| x.0);
        sums = concat(&parts.into_iter().map(|x| x.1).collect::<Vec<_>>())?;
    }
    let s1 = (&s + b.c0(1i32).map_err(xe)?).map_err(xe)?;
    let bad = faults.close(&bad)?;
    let mut out = vec![s1, mk, ystar, yn, lall, carried, sums, p, sv, macro_dt, bad];
    out.extend(groups);
    out.extend(rl);
    out.extend(hv);
    out.extend(forcing);
    let root = b.tuple(&out).map_err(xe)?;
    b.build(&root).map_err(xe)
}

#[cfg(test)]
mod tests {
    use super::*;
    use earthsci_ast::xla_runtime::client;
    use earthsci_integrator_solvers::linalg::{row_scale as host_row_scale, RowRange};
    use xla::ElementType;

    /// [`row_scale`] equals the host's `linalg::row_scale` bit for bit over
    /// magnitudes spanning every normal binade, zero, infinity and NaN.
    /// Subnormals are left out: XLA:CPU flushes them to zero, so an emitted
    /// program never sees one (a difference from the host, which keeps
    /// them, in every document and not only here).
    #[test]
    fn row_scale_matches_host() {
        let mut vals = vec![
            0.0,
            1.0,
            2.0,
            1.999_999_999_999_999_8,
            0.5,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ];
        for e in -1022..=1023 {
            let p = 2f64.powi(e);
            vals.extend([p, p * 1.5, p * (2.0 - f64::EPSILON)]);
        }
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut r = |n: usize| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s as usize) % n
        };
        let (mut mx, mut mn) = (Vec::new(), Vec::new());
        for _ in 0..20000 {
            let (a, b) = (vals[r(vals.len())], vals[r(vals.len())]);
            let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
            mx.push(hi);
            // The row's smallest nonzero magnitude, infinite when none.
            mn.push(if lo > 0.0 { lo } else { f64::INFINITY });
        }
        let nc = mx.len();
        let b = XlaBuilder::new("row_scale");
        let xp = b
            .parameter(0, ElementType::F64, &[nc as i64], "mx")
            .unwrap();
        let np = b
            .parameter(1, ElementType::F64, &[nc as i64], "mn")
            .unwrap();
        let comp = b.build(&row_scale(&b, &xp, &np, nc).unwrap()).unwrap();
        let cl = client().unwrap();
        let exe = cl.compile(&comp).unwrap();
        let xb = cl.buffer_from_host_buffer(&mx, &[nc], None).unwrap();
        let nb = cl.buffer_from_host_buffer(&mn, &[nc], None).unwrap();
        let o = exe.execute_b(&[&xb, &nb]).unwrap();
        let mut got = vec![0.0f64; nc];
        o[0][0].copy_raw_to_host_sync(&mut got, 0).unwrap();
        for i in 0..nc {
            let want = host_row_scale::<f64>(RowRange {
                max: mx[i],
                min: mn[i],
            });
            assert_eq!(
                want.to_bits(),
                got[i].to_bits(),
                "row_scale(max {:e}, min {:e}): host {want:e}, xla {:e}",
                mx[i],
                mn[i],
                got[i]
            );
        }
    }
}
