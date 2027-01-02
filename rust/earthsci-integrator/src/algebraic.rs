//! The runtime of algebraic equations: `solve` nodes and the consistent
//! initialization of index-1 DAEs (spec/methods.md §14, §15;
//! spec/run-config.md §4.3, §4.10; D95, D120–D122). The Julia
//! implementation is `algebraic_runtime.jl`; this follows it.

mod relax_batch;

use crate::config::{increment_element, increment_range_at};
use crate::operator::Operator;
use crate::solve_lanes::{run_lanes, LaneRequests, LaneRun};
use crate::tape::ActiveSet;
use crate::{Error, Scalar};
use earthsci_integrator_solvers::linalg::DenseLu;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

/// A Jacobian over a solve's unknowns: `(row, column)` positions to values.
pub type Entries = BTreeMap<(usize, usize), f64>;
/// A residual's Jacobian at the values of its frozen observeds.
type JacobianAt<'a> = dyn Fn(&[Vec<f64>]) -> Result<FormedEntries, String> + 'a;
use std::sync::{Arc, Mutex, OnceLock};

/// Where a bound's value comes from (spec/plan.md §5.9.7).
#[derive(Debug, Clone, PartialEq)]
pub enum Bound {
    Const(f64),
    /// Index into the parameter vector.
    Param(usize),
    /// A state-free observed (D125) and the element's position in it (a
    /// scalar observed has one value for every element).
    Obs(String, usize),
}

/// The values of the frozen observeds by name, evaluated once per
/// invocation (D125).
pub type Observed = BTreeMap<String, Vec<f64>>;

/// The frozen observeds (each column-major, in order) and, when the frozen
/// residual document gives it (D245), the residual `G` at the unknowns.
pub type ValuesWithResidual = (Vec<Vec<f64>>, Option<Vec<f64>>);

#[doc(hidden)]
pub enum FrozenJacobian<'a> {
    Full(&'a [f64], Option<&'a [Vec<f64>]>),
    Held(&'a dyn Fn(usize) -> f64, &'a HeldElements, &'a [Vec<f64>]),
}

/// Values that take the place of a column's own.
pub struct Given<'a> {
    /// The elements they are, in the column's vector.
    pub at: Range<usize>,
    /// The element `d` of the column `c` of `n` at `d * n + c`, or one value
    /// of each element for all columns.
    pub values: &'a [f64],
    pub per_column: bool,
}

/// Consecutive columns of a field, at which one model is evaluated: each has
/// its own state and parameters, and over them what another model gives it.
/// Neither is copied for a column.
pub struct Columns<'a> {
    /// The field's number of columns, and the first of these.
    pub of: usize,
    pub first: usize,
    pub u: Vec<Cow<'a, [f64]>>,
    pub p: Vec<&'a [f64]>,
    pub given_u: &'a [Given<'a>],
    pub given_p: &'a [Given<'a>],
    /// The elements of the parameter vector that may differ between the
    /// columns, in order and apart: found by name before the run, never by
    /// comparing values. The columns have the same bits in every other.
    pub own_p: &'a [Range<usize>],
    /// Whether the parameter vector holds arrays.
    pub arrays: bool,
    /// The most columns a call takes.
    pub capacity: usize,
}

impl Columns<'_> {
    /// The state and the parameters of the column `k` of these, written into
    /// `buf` where something is given in place of its own.
    pub fn at<'b>(&'b self, k: usize, buf: &'b mut (Vec<f64>, Vec<f64>)) -> (&'b [f64], &'b [f64]) {
        let c = self.first + k;
        let laid = |own: &'b [f64], given: &[Given<'_>], buf: &'b mut Vec<f64>| -> &'b [f64] {
            if given.is_empty() {
                return own;
            }
            buf.clear();
            buf.extend_from_slice(own);
            for g in given {
                let (first, step) = if g.per_column { (c, self.of) } else { (0, 1) };
                let from = g.values.iter().skip(first).step_by(step);
                for (x, y) in buf[g.at.clone()].iter_mut().zip(from) {
                    *x = *y;
                }
            }
            buf
        };
        (
            laid(&self.u[k], self.given_u, &mut buf.0),
            laid(self.p[k], self.given_p, &mut buf.1),
        )
    }

    /// Writes the values of the column `k` of these where they are taken.
    pub fn put(&self, k: usize, values: &[Vec<f64>], to: &mut [Taken<'_>]) {
        for Taken { observed, to } in to {
            let to = to[self.first + k..].iter_mut().step_by(self.of);
            to.zip(&values[*observed]).for_each(|(to, x)| *to = *x);
        }
    }
}

/// A frozen observed whose values at several columns are taken.
pub struct Taken<'a> {
    /// Its place among the document's.
    pub observed: usize,
    /// Its values over the whole field, the element `d` of the column `c` of
    /// `n` at `d * n + c`.
    pub to: &'a mut [f64],
}

/// Why one of several columns has no values.
pub struct PointFault {
    /// Its place among them.
    pub place: usize,
    pub text: String,
    /// Whether it has values alone, and only a call shared with others fails:
    /// a fault of the evaluation, after which no run goes on.
    pub disagrees: bool,
}

impl PointFault {
    /// The column at `place` has no values, alone as in a shared call.
    pub fn alone(place: usize, text: String) -> PointFault {
        PointFault {
            place,
            text,
            disagrees: false,
        }
    }
}

/// An algebraic operator's frozen documents (spec/plan.md §6.5), evaluated
/// at a model state `x`.
pub trait FrozenEval: Send + Sync {
    #[doc(hidden)]
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// A planned evaluator's whole-domain document budget (D270).
    #[doc(hidden)]
    fn document_threads(&self) -> Option<&earthsci_integrator_planner::numeric::DocumentThreads> {
        None
    }

    /// The forcing refresh boundaries when used as a step-limit evaluator.
    fn forcing_refresh_times(&self) -> &[f64] {
        &[]
    }
    /// Parameters fixed at build time when used as a step-limit evaluator.
    fn fixed_parameters(&self) -> &[(usize, f64, String)] {
        &[]
    }

    /// The values of the frozen observeds `O_m` at `x`, each column-major.
    fn values(&self, x: &[f64], p: &[f64], t: f64) -> Result<Vec<Vec<f64>>, String>;
    /// [`values`](Self::values) at each of `columns` into `to`, with the same
    /// bits: in shared calls where the evaluator has them. An error is that
    /// of the first column that has one, with its place.
    fn values_at(
        &self,
        columns: &Columns<'_>,
        t: f64,
        to: &mut [Taken<'_>],
    ) -> Result<(), PointFault> {
        let mut buf = Default::default();
        for k in 0..columns.p.len() {
            let (u, p) = columns.at(k, &mut buf);
            let _scope = crate::planned::ParamScope::enter_with_binding_buffers(p, columns.arrays);
            let values = self.values(u, p, t);
            columns.put(k, &values.map_err(|e| PointFault::alone(k, e))?, to);
        }
        Ok(())
    }
    /// Whether [`values_by`](Self::values_by) evaluates here at the current
    /// cell scope's cells only (its values elsewhere are not specified).
    fn at_cells(&self) -> bool {
        false
    }
    /// [`values`](Self::values) at the model state read through `x`, of
    /// length `n`: an evaluator that reads only what it needs (at a group's
    /// cells, spec/methods.md §18.5) does not form the whole state.
    fn values_by(
        &self,
        x: &dyn Fn(usize) -> f64,
        n: usize,
        p: &[f64],
        t: f64,
    ) -> Result<Vec<Vec<f64>>, String> {
        let xs: Vec<f64> = (0..n).map(x).collect();
        self.values(&xs, p, t)
    }
    /// Gather only the requested elements of the first frozen value.
    fn selected_values(
        &self,
        x: &dyn Fn(usize) -> f64,
        n: usize,
        p: &[f64],
        t: f64,
        elements: &[usize],
    ) -> Result<Vec<f64>, String> {
        let values = self.values_by(x, n, p, t)?;
        let slots = values.first().map(Vec::as_slice).unwrap_or_default();
        elements
            .iter()
            .map(|&e| {
                slots
                    .get(e)
                    .copied()
                    .ok_or_else(|| format!("missing frozen element {e}"))
            })
            .collect()
    }

    /// A step limit's value (spec/run-config.md §3.4): the first frozen
    /// observed at the model state read through `x`, of length `n`, at its
    /// only element or else at its element `g` (a grouped subcycle's group),
    /// with its number of elements. An evaluator that reads only what it
    /// needs (at a group's cells) does not form the whole state.
    fn limit_value(
        &self,
        x: &dyn Fn(usize) -> f64,
        n: usize,
        p: &[f64],
        t: f64,
        g: usize,
    ) -> Result<(usize, Option<f64>), String> {
        let v = self.values_by(x, n, p, t)?;
        let vals = v.first().map(Vec::as_slice).unwrap_or_default();
        let at = match vals {
            [one] => Some(*one),
            _ => vals.get(g).copied(),
        };
        Ok((vals.len(), at))
    }
    /// Which elements of a convergence observed belong to the active subcycle group.
    fn convergence_elements(&self, _observed: usize) -> Option<Vec<bool>> {
        None
    }
    /// Whether the frozen Jacobian document is loaded (a `picard` node).
    fn has_jacobian(&self) -> bool;
    /// The Jacobian over the `nz` unknowns with the frozen observeds held at
    /// their values at `x` (spec/methods.md §15.5), by position.
    fn jacobian(&self, x: &[f64], p: &[f64], t: f64) -> Result<Entries, String>;
    /// [`FrozenEval::jacobian`] with the frozen observeds held at `frozen`
    /// (each column-major, in order) instead of their values at `x`.
    fn jacobian_at(
        &self,
        x: &[f64],
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
    ) -> Result<Entries, String>;
    /// Fill a solve's buffers directly when the evaluator emits individual terms.
    #[doc(hidden)]
    fn jacobian_into(
        &self,
        at: FrozenJacobian<'_>,
        p: &[f64],
        t: f64,
        out: &mut JacobianEntries,
    ) -> Result<(), String> {
        let tree = match at {
            FrozenJacobian::Full(x, None) => self.jacobian(x, p, t)?,
            FrozenJacobian::Full(x, Some(o)) => self.jacobian_at(x, o, p, t)?,
            FrozenJacobian::Held(x, held, o) => self.jacobian_held(x, held, o, p, t)?,
        };
        out.sorted.extend(tree);
        Ok(())
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn jacobian_selected_into(
        &self,
        x: &dyn Fn(usize) -> f64,
        held: &HeldElements,
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
        points: &[(usize, usize, usize)],
        out: &mut JacobianEntries,
    ) -> Result<(), String> {
        out.sorted
            .extend(self.jacobian_selected(x, held, frozen, p, t, points)?);
        Ok(())
    }

    #[doc(hidden)]
    fn select_jacobian(
        &self,
        _positions: &[usize],
        _new_of: &[Option<usize>],
    ) -> Option<Vec<(usize, usize, usize)>> {
        None
    }

    #[doc(hidden)]
    fn jacobian_at_cells(&self) -> bool {
        false
    }

    /// The selected Jacobian points at the group's frozen values and model state.
    #[doc(hidden)]
    fn jacobian_held(
        &self,
        _x: &dyn Fn(usize) -> f64,
        _held: &HeldElements,
        _frozen: &[Vec<f64>],
        _p: &[f64],
        _t: f64,
    ) -> Result<Entries, String> {
        Err("the frozen Jacobian has no evaluation at the group's elements".into())
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn jacobian_selected(
        &self,
        _x: &dyn Fn(usize) -> f64,
        _held: &HeldElements,
        _frozen: &[Vec<f64>],
        _p: &[f64],
        _t: f64,
        _points: &[(usize, usize, usize)],
    ) -> Result<Entries, String> {
        Err("the frozen Jacobian has no selected points".into())
    }

    /// The frozen observeds `O_m`, in order (the plan entry's `frozen`).
    fn names(&self) -> &[String];
    /// Whether the frozen residual document also gives the residual `G`
    /// (the plan entry's `frozen_gives_residual`, spec/plan.md §6.5, D245).
    fn gives_residual(&self) -> bool {
        false
    }
    /// [`values`](Self::values) at `x` and, when the frozen residual
    /// document gives the residual (D245), `G` at the model DOFs `dofs` from
    /// the same evaluation, each row as the residual operator accumulates
    /// it; `None` for `G` otherwise.
    fn values_with_residual(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        dofs: &[usize],
    ) -> Result<ValuesWithResidual, String> {
        let _ = dofs;
        Ok((self.values(x, p, t)?, None))
    }
    /// Inside a cell scope where these documents are evaluated at the
    /// scope's cells: the elements of each frozen observed an evaluation
    /// gives there. `None` where an evaluation gives every element.
    fn held_elements(&self) -> Option<Arc<HeldElements>> {
        None
    }
    /// In a cell scope, for a switching document whose first `reads.len()`
    /// entries are located regimes and whose entry `reads.len() + j` is a
    /// switching function of the regime `of[j]`: the elements of the
    /// regimes that `reads` asks for and of their switching functions at
    /// the same cells. `cells` of the result are the cells to evaluate the
    /// document at; the flag is false where it is evaluated whole.
    fn regime_elements(
        &self,
        _reads: &[RegimeReads],
        _of: &[usize],
    ) -> Option<(Arc<HeldElements>, bool)> {
        None
    }
    /// The frozen observeds at the elements `held`
    /// ([`held_elements`](Self::held_elements)) and at the model state read
    /// through `x`, with `G` at the model DOFs `residual` when they are
    /// given and the frozen residual document gives it, as
    /// [`values_with_residual`](Self::values_with_residual) gives them: bit
    /// for bit the elements of the whole-domain values, with nothing the
    /// length of the domain formed.
    fn values_held(
        &self,
        held: &HeldElements,
        x: &dyn Fn(usize) -> f64,
        residual: Option<&[usize]>,
        p: &[f64],
        t: f64,
    ) -> Result<ValuesWithResidual, String> {
        let _ = (held, x, residual, p, t);
        Err("the frozen documents have no evaluation at a group's elements".into())
    }
    /// [`values_held`](Self::values_held) into `vals`, whose lists are
    /// reused whatever they hold, and with `G` into `g`: whether it was
    /// given. Both contents are unspecified after an error.
    #[allow(clippy::too_many_arguments)]
    #[doc(hidden)]
    fn values_held_into(
        &self,
        held: &HeldElements,
        x: &dyn Fn(usize) -> f64,
        residual: Option<&[usize]>,
        p: &[f64],
        t: f64,
        vals: &mut Vec<Vec<f64>>,
        g: &mut Vec<f64>,
    ) -> Result<bool, String> {
        let (v, given) = self.values_held(held, x, residual, p, t)?;
        *vals = v;
        Ok(given.map(|v| *g = v).is_some())
    }
    /// The evaluation of a `relax` node's residual (the operator `residual`,
    /// as [`crate::operator::Operator::as_any`] gives it) and of these
    /// frozen observeds at some of the cells of the index sets `sets`
    /// (spec/methods.md §15.9, D190), for the unknowns `dofs` (canonical,
    /// named `names`, each its variable's element `elems`): `Ok(None)` when the documents have no such
    /// evaluation, and the node evaluates them over the whole domain.
    fn relax_cells(
        &self,
        residual: Option<&dyn std::any::Any>,
        dofs: &[usize],
        names: &[String],
        elems: &[usize],
        sets: &[String],
    ) -> Result<Option<Arc<dyn RelaxCells>>, String> {
        let _ = (residual, dofs, names, elems, sets);
        Ok(None)
    }
}

/// What a group's leaves read of a located regime (spec/methods.md §18.6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegimeReads {
    /// These elements, ascending, as a held input.
    At(Vec<usize>),
    /// Every element, or it is not known which.
    Every,
    /// No leaf holds it: they read it only through the definitions of held
    /// regimes (D228).
    NotHeld,
}

/// The elements of each frozen observed that a solve in a subcycle's group
/// holds: those at the group's cells. The solve keeps its frozen observeds
/// at these only, in this order, so what it holds has the size of the group
/// and not of the domain (spec/methods.md §18.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeldElements {
    /// The scope's cells these are the elements of.
    pub cells: Arc<[i32]>,
    /// Each frozen observed's number of elements over the whole domain.
    pub sizes: Vec<usize>,
    /// Per frozen observed, the elements held, ascending.
    pub elements: Vec<Vec<usize>>,
}

impl HeldElements {
    /// Where the element `e` of the frozen observed `k` is held.
    pub(crate) fn position(&self, k: usize, e: usize) -> Option<usize> {
        self.elements[k].binary_search(&e).ok()
    }
}

/// The frozen observeds a solve holds, by name and element: every element,
/// or those [`HeldElements`] lists.
struct FrozenValues<'a> {
    names: &'a [String],
    vals: &'a [Vec<f64>],
    held: Option<&'a HeldElements>,
}

impl FrozenValues<'_> {
    fn find(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// The number of elements of the observed `k` over the whole domain.
    fn size(&self, k: usize) -> usize {
        self.held.map_or(self.vals[k].len(), |h| h.sizes[k])
    }

    /// Its element `e`, or its only one.
    fn at(&self, k: usize, e: usize) -> f64 {
        let e = if self.size(k) == 1 { 0 } else { e };
        match self.held {
            None => self.vals[k][e],
            Some(h) => {
                let at = h.position(k, e).unwrap_or_else(|| {
                    panic!(
                        "element {e} of the frozen observed {} is outside the solve's group",
                        self.names[k]
                    )
                });
                self.vals[k][at]
            }
        }
    }
}

/// A `relax` node's residual and frozen observeds evaluated at a list of
/// cells (spec/methods.md §15.9, D190): each value at an unknown on a listed
/// cell equal bit for bit to the whole-domain evaluation's. A pass evaluates
/// only the cells of the blocks still taking passes.
pub trait RelaxCells: Send + Sync {
    /// The number of cells.
    fn n_cells(&self) -> usize;
    /// The cell of each unknown, by position.
    fn cell_of(&self) -> &[usize];
    /// `G` at the model state `x`, written into `g` at each unknown on the
    /// cells `cells` (ascending, no repeats); `g`'s other entries are left as
    /// they were. A failed evaluation writes NaN there, as the residual
    /// operator does.
    fn residual(&self, x: &[f64], p: &[f64], t: f64, cells: &[usize], g: &mut [f64]);
    /// The frozen observeds at `x`, written into `vals` (each column-major,
    /// in the frozen documents' order, every element or those `held` lists)
    /// at each element on the cells `cells`; the other elements are left as
    /// they were.
    #[allow(clippy::too_many_arguments)]
    fn frozen(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        cells: &[usize],
        vals: &mut [Vec<f64>],
        held: Option<&HeldElements>,
    ) -> Result<(), String>;
    /// A selected-cell evaluation with separate state readers for the frozen
    /// document and the residual, whose state may be rounded.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn eval_cells_by(
        &self,
        _x: &dyn Fn(usize) -> f64,
        _rounded: &dyn Fn(usize) -> f64,
        _p: &[f64],
        _t: f64,
        _cells: &[usize],
        _g: Option<&mut [f64]>,
        _vals: &mut [Vec<f64>],
        _held: Option<&HeldElements>,
    ) -> Option<Result<(), String>> {
        None
    }

    /// Every cell's evaluation at `x` as a lane of the document's lane
    /// programs, when one document gives both the residual and the frozen
    /// observeds and has such programs over the cells' sets.
    #[doc(hidden)]
    fn columns(&self, _x: &[f64], _p: &[f64], _t: f64) -> Result<Option<RelaxColumns>, String> {
        Ok(None)
    }

    /// Whether [`both`](Self::both) evaluates one document: the frozen
    /// residual document gives the residual (D245).
    fn gives_residual(&self) -> bool {
        false
    }
    /// `G` into `g` and the frozen observeds into `vals` at `x` on the
    /// cells `cells`, as [`residual`](Self::residual) and
    /// [`frozen`](Self::frozen) give them; from one evaluation of the
    /// frozen residual document when it gives the residual (D245).
    #[allow(clippy::too_many_arguments)]
    fn both(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        cells: &[usize],
        g: &mut [f64],
        vals: &mut [Vec<f64>],
        held: Option<&HeldElements>,
    ) -> Result<(), String> {
        self.frozen(x, p, t, cells, vals, held)?;
        self.residual(x, p, t, cells, g);
        Ok(())
    }
}

/// A `relax` node's evaluation at cells, when it has one.
#[derive(Clone)]
pub struct RelaxCellsRef(pub Arc<dyn RelaxCells>);

impl std::fmt::Debug for RelaxCellsRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RelaxCells")
    }
}

/// The frozen documents of an algebraic operator, when the plan has them.
#[derive(Clone)]
pub struct Frozen(pub Arc<dyn FrozenEval>);

/// A parameter product document of an algebraic operator (spec/plan.md
/// §6.6, D127), evaluated at a model state `x`.
pub trait ProductEval: Send + Sync {
    /// Adds the product to `pbar` (each scalar parameter of the run): `w` is
    /// the cotangent of each model DOF (for a residual document's product),
    /// `wf` the cotangent of frozen state `m`'s element `e` as `(m, e, v)`
    /// (for a frozen residual document's product).
    fn add(
        &self,
        pbar: &mut [f64],
        x: &[f64],
        p: &[f64],
        t: f64,
        w: &[f64],
        wf: &[(usize, usize, f64)],
    ) -> Result<(), String>;
}

/// A parameter product document, when the plan has it.
#[derive(Clone)]
pub struct Product(pub Arc<dyn ProductEval>);

impl std::fmt::Debug for Product {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Product")
    }
}

impl std::fmt::Debug for Frozen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Frozen")
    }
}

/// The cells of a solve's blocks (D256): the cell axes of the plan's
/// `cell_block` structure, and each block's cell, its 1-based indices on
/// them in their order.
#[derive(Debug, Clone)]
pub struct BlockCells {
    pub sets: Arc<[String]>,
    pub cells: Vec<Vec<i32>>,
    /// Whether the operator's residual and Jacobian documents have an
    /// evaluation at cells over `sets` (set by the schedule for a node that
    /// converges per block); without it every evaluation is over the node's
    /// whole domain, and so is any evaluation while every block iterates.
    pub evaluable: bool,
}

/// An algebraic operator's unknowns (canonical DOFs, ascending by variable
/// then element), per DOF its bound sources, and its frozen documents.
#[derive(Debug, Clone)]
pub struct AlgebraicInfo {
    pub dofs: Vec<usize>,
    /// The unknown variable of each DOF.
    pub names: Vec<String>,
    pub lower: Vec<Option<Bound>>,
    pub upper: Vec<Option<Bound>>,
    pub frozen: Option<Frozen>,
    /// The blocks, when the plan gives the structure a `block` (spec/plan.md
    /// §5.4): per cell, the positions among the unknowns of the block's
    /// elements, in the block's order.
    pub blocks: Option<Vec<Vec<usize>>>,
    /// The residual document's JSON (an array parameter's default), when
    /// loaded from a plan.
    pub doc: Option<Arc<Value>>,
    /// Each unknown variable's extents.
    pub extents: BTreeMap<String, Vec<usize>>,
    /// The residual documents' parameter products (spec/plan.md §6.6).
    pub vjp: Vec<Product>,
    /// The frozen residual document's parameter product.
    pub fvjp: Vec<Product>,
    /// A `relax` node's evaluation of the residual and the frozen
    /// observeds at cells (D190), set by the schedule for the node's
    /// cell sets; `None` evaluates them over the whole domain.
    pub relax_cells: Option<RelaxCellsRef>,
    /// The cell of each block of [`blocks`](Self::blocks) on the cell
    /// axes of the plan's `cell_block` structure (spec/plan.md §5.4), when
    /// it has them: a solve that converges per block evaluates its
    /// documents at the cells of the blocks still iterating (D256).
    pub block_cells: Option<BlockCells>,
    /// Each unknown's element index in its variable (column-major), when
    /// the unknowns are not every element of their variables (a solve
    /// restricted to a subcycle's group, D196); `None` when they are, and
    /// the index is the position among the variable's unknowns.
    pub elems: Option<Vec<usize>>,
}

impl AlgebraicInfo {
    /// The bounds at the parameters `p` and the frozen observeds' values
    /// `obs` (`±∞` for an unbounded side).
    pub fn values(&self, p: &[f64], obs: &Observed) -> (Vec<f64>, Vec<f64>) {
        self.values_by(p, &|name, e| {
            let o = &obs[name];
            if o.len() == 1 {
                o[0]
            } else {
                o[e]
            }
        })
    }

    /// [`values`](Self::values) with an observed's element read by `obs`.
    fn values_by(&self, p: &[f64], obs: &dyn Fn(&str, usize) -> f64) -> (Vec<f64>, Vec<f64>) {
        let (mut l, mut h) = (Vec::new(), Vec::new());
        self.values_into(p, obs, &mut l, &mut h);
        (l, h)
    }

    fn values_into(
        &self,
        p: &[f64],
        obs: &dyn Fn(&str, usize) -> f64,
        l: &mut Vec<f64>,
        h: &mut Vec<f64>,
    ) {
        let v = |b: &Option<Bound>, inf: f64| match b {
            None => inf,
            Some(Bound::Const(x)) => *x,
            Some(Bound::Param(i)) => p[*i],
            Some(Bound::Obs(name, e)) => obs(name, *e),
        };
        refill(l, self.lower.iter().map(|b| v(b, f64::NEG_INFINITY)));
        refill(h, self.upper.iter().map(|b| v(b, f64::INFINITY)));
    }

    /// Each unknown's element index in its variable: [`AlgebraicInfo::elems`],
    /// or its position among its variable's unknowns.
    pub fn elems(&self) -> Vec<usize> {
        if let Some(e) = &self.elems {
            return e.clone();
        }
        let mut first: BTreeMap<&str, usize> = BTreeMap::new();
        self.names
            .iter()
            .enumerate()
            .map(|(i, z)| i - *first.entry(z.as_str()).or_insert(i))
            .collect()
    }

    /// Whether any DOF has a bound.
    pub fn bounded(&self) -> bool {
        self.lower.iter().chain(&self.upper).any(Option::is_some)
    }

    /// Concatenates several operators' unknowns (a DAE's). One operator's
    /// frozen documents serve a picard or rel_change initialization, and its
    /// blocks a block linsolve; with two or more the planner refuses an
    /// `initialize` that needs them (`unsupported_dae_initialize`,
    /// spec/plan.md §7.1).
    pub fn concat(infos: &[&AlgebraicInfo]) -> AlgebraicInfo {
        let mut out = AlgebraicInfo {
            dofs: vec![],
            names: vec![],
            lower: vec![],
            upper: vec![],
            frozen: match infos {
                [one] => one.frozen.clone(),
                _ => None,
            },
            blocks: match infos {
                [one] => one.blocks.clone(),
                _ => None,
            },
            doc: match infos {
                [one] => one.doc.clone(),
                _ => None,
            },
            extents: BTreeMap::new(),
            vjp: infos.iter().flat_map(|i| i.vjp.iter().cloned()).collect(),
            fvjp: vec![],
            relax_cells: None,
            block_cells: match infos {
                [one] => one.block_cells.clone(),
                _ => None,
            },
            elems: None,
        };
        for i in infos {
            out.dofs.extend(&i.dofs);
            out.names.extend(i.names.iter().cloned());
            out.lower.extend(i.lower.iter().cloned());
            out.upper.extend(i.upper.iter().cloned());
            out.extents
                .extend(i.extents.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        out
    }

    /// The values of the frozen observeds at the model state `x` (D125), by
    /// name: what a referenced bound or scale reads, once per invocation.
    pub fn observed(&self, x: &[f64], p: &[f64], t: f64) -> Result<Observed, Error> {
        let Some(Frozen(f)) = &self.frozen else {
            return Ok(Observed::new());
        };
        let vals = f
            .values(x, p, t)
            .map_err(|e| Error::Run(format!("solve: the frozen documents: {e}")))?;
        Ok(f.names().iter().cloned().zip(vals).collect())
    }

    /// The scale of each unknown DOF under method `m` (spec/methods.md §15.1,
    /// D125): 1 where `scale` names no unknown, else a number, a parameter,
    /// an array parameter, or a frozen observed (scalar or one per
    /// element). A scale that is not positive and finite fails the
    /// invocation.
    pub fn scale(
        &self,
        m: &SolveMethod,
        p: &[f64],
        pnames: &[String],
        obs: &Observed,
        id: &str,
    ) -> Result<Vec<f64>, Error> {
        let size = |name: &str| obs.get(name).map(Vec::len);
        let at = |name: &str, e: usize| obs[name][e];
        let mut d = Vec::new();
        self.scale_into(m, p, pnames, &size, &at, id, None, &mut d)?;
        Ok(d)
    }

    /// [`scale`](Self::scale) with an observed's number of elements (`None`
    /// for a name that is no observed) and its elements read by `size` and
    /// `at`, into `d`.
    #[allow(clippy::too_many_arguments)]
    fn scale_into(
        &self,
        m: &SolveMethod,
        p: &[f64],
        pnames: &[String],
        size: &dyn Fn(&str) -> Option<usize>,
        at: &dyn Fn(&str, usize) -> f64,
        id: &str,
        sources: Option<&ResolvedScales>,
        d: &mut Vec<f64>,
    ) -> Result<(), Error> {
        d.clear();
        d.resize(self.dofs.len(), 1.0);
        if m.scale.is_empty() {
            return Ok(());
        }
        for (z, v) in &m.scale {
            let Some(f) = self.names.iter().position(|x| x == z) else {
                continue;
            };
            let count = self.names.iter().filter(|x| *x == z).count();
            let n = if self.elems.is_some() {
                self.extents[z].iter().product()
            } else {
                count
            };
            // Only the elements the solve has are read, so that a group's
            // scales take nothing the length of the domain.
            let mut set = |len: usize, value: &dyn Fn(usize) -> f64| -> Result<(), Error> {
                if len != n {
                    return Err(Error::Config(format!(
                        "solve node {id}: the scale {v} of {z} has {len} elements, {z} {n}"
                    )));
                }
                for i in f..f + count {
                    d[i] = value(self.elems.as_ref().map_or(i - f, |e| e[i]));
                }
                Ok(())
            };
            let resolved;
            let cached = sources
                .and_then(|sources| sources.get(z))
                .filter(|(value, _)| value == v);
            let source = if let Some((_, source)) = cached {
                source
            } else {
                resolved = self.resolve_scale(
                    z,
                    v,
                    n,
                    pnames,
                    |name| pnames.iter().position(|q| q == name),
                    |name| size(name).is_some(),
                    scale_default,
                    id,
                );
                &resolved
            };
            match source.as_ref().map_err(|e| Error::Config(e.clone()))? {
                ScaleSource::Constant(x) => set(n, &|_| *x)?,
                ScaleSource::Parameter(k) => set(n, &|_| p[*k])?,
                ScaleSource::Observed(name) => match size(name) {
                    Some(1) => set(n, &|_| at(name, 0))?,
                    Some(len) => set(len, &|e| at(name, e))?,
                    None => unreachable!("the resolved frozen observed is missing"),
                },
                ScaleSource::RuntimeArray(start) => set(n, &|e| p[*start + e])?,
                ScaleSource::BroadcastDefault(x, len) => set(*len, &|_| *x)?,
                ScaleSource::DefaultArray(vals) => set(vals.len(), &|e| vals[e])?,
            }
        }
        if let Some(bad) = d.iter().position(|x| !(x.is_finite() && *x > 0.0)) {
            let z = &self.names[bad];
            return Err(Error::Run(format!(
                "solve node {id}: the scale of {z} element {} is {}, not positive and finite (spec/methods.md §15.1) (SolveFailure)",
                self.elems()[bad] + 1,
                d[bad]
            )));
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn resolve_scale(
        &self,
        z: &str,
        v: &Value,
        n: usize,
        pnames: &[String],
        param: impl Fn(&str) -> Option<usize>,
        observed: impl Fn(&str) -> bool,
        default: impl FnOnce(&Arc<Value>, &str, &[usize]) -> Result<ScaleSource, String>,
        id: &str,
    ) -> Result<ScaleSource, String> {
        if let Some(x) = v.as_f64() {
            return Ok(ScaleSource::Constant(x));
        }
        let name = v.as_str().unwrap_or_default();
        if let Some(k) = param(name) {
            Ok(ScaleSource::Parameter(k))
        } else if observed(name) {
            Ok(ScaleSource::Observed(name.to_owned()))
        } else if let Some(range) = param(&increment_element(name, 0))
            .and_then(|start| increment_range_at(pnames, name, n, start))
        {
            Ok(ScaleSource::RuntimeArray(range.start))
        } else {
            let doc = self
                .doc
                .as_ref()
                .ok_or_else(|| format!("solve node {id}: the scale {name} of {z} has no value"))?;
            default(doc, name, &self.extents[z])
        }
    }
}

#[derive(Clone)]
enum ScaleSource {
    Constant(f64),
    Parameter(usize),
    Observed(String),
    RuntimeArray(usize),
    DefaultArray(Arc<Vec<f64>>),
    BroadcastDefault(f64, usize),
}

type ResolvedScales = BTreeMap<String, (Value, Result<ScaleSource, String>)>;
type ScaleDefaultKey = (usize, String, Vec<usize>);

/// Shared during schedule construction so each default and the runtime
/// parameter name index are read once across all the groups of a solve.
#[derive(Default)]
pub(crate) struct ScaleInputs {
    params: Option<HashMap<String, usize>>,
    defaults: HashMap<ScaleDefaultKey, Result<ScaleSource, String>>,
}

impl ScaleInputs {
    fn resolve(
        &mut self,
        info: &AlgebraicInfo,
        m: &SolveMethod,
        pnames: &[String],
        id: &str,
    ) -> ResolvedScales {
        let observed = |name: &str| {
            info.frozen
                .as_ref()
                .is_some_and(|Frozen(f)| f.names().iter().any(|q| q == name))
        };
        let mut scales = ResolvedScales::new();
        for (z, v) in &m.scale {
            let count = info.names.iter().filter(|&q| q == z).count();
            if count == 0 {
                continue;
            }
            let n = if info.elems.is_some() {
                info.extents[z].iter().product()
            } else {
                count
            };

            if v.as_f64().is_none() && self.params.is_none() {
                let mut params = HashMap::new();
                for (i, name) in pnames.iter().enumerate() {
                    params.entry(name.clone()).or_insert(i);
                }
                self.params = Some(params);
            }
            let param = |name: &str| self.params.as_ref().and_then(|p| p.get(name).copied());
            let source = info.resolve_scale(
                z,
                v,
                n,
                pnames,
                param,
                observed,
                |doc, name, ext| {
                    let key = (Arc::as_ptr(doc) as usize, name.to_owned(), ext.to_vec());
                    self.defaults
                        .entry(key)
                        .or_insert_with(|| scale_default(doc, name, ext))
                        .clone()
                },
                id,
            );
            scales.insert(z.clone(), (v.clone(), source));
        }
        scales
    }
}

fn scale_default(doc: &Arc<Value>, name: &str, ext: &[usize]) -> Result<ScaleSource, String> {
    match parameter_default(doc, name).as_f64() {
        Some(x) => Ok(ScaleSource::BroadcastDefault(x, ext.iter().product())),
        None => array_default(doc, name, ext).map(|vals| ScaleSource::DefaultArray(Arc::new(vals))),
    }
}

fn parameter_default<'a>(doc: &'a Value, name: &str) -> &'a Value {
    let segs: Vec<&str> = name.split('.').collect();
    let mut node = &doc["models"][segs[0]];
    for s in &segs[1..segs.len() - 1] {
        node = &node["subsystems"][*s];
    }
    &node["variables"][segs[segs.len() - 1]]["default"]
}

/// The `default` of the parameter `name` declared in a derived document's
/// JSON, at each element of extents `ext`, column-major (nested lists are
/// outermost index first).
pub fn array_default(doc: &Value, name: &str, ext: &[usize]) -> Result<Vec<f64>, String> {
    let d = parameter_default(doc, name);
    let n: usize = ext.iter().product();
    crate::profile::domain_copy("a scale or bound parameter default", n);
    if let Some(x) = d.as_f64() {
        return Ok(vec![x; n]);
    }
    if !d.is_array() {
        return Err(format!(
            "the bound parameter {name} has no default in its residual document"
        ));
    }
    let mut out = Vec::with_capacity(n);
    let mut idx = vec![0usize; ext.len()];
    for _ in 0..n {
        let mut x = d;
        for &i in &idx {
            x = &x[i];
        }
        out.push(
            x.as_f64()
                .ok_or_else(|| format!("the default of {name} is not numeric at {idx:?}"))?,
        );
        // Next index, first dimension fastest (column-major).
        for (k, v) in idx.iter_mut().enumerate() {
            *v += 1;
            if *v < ext[k] {
                break;
            }
            *v = 0;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The method (spec/methods.md §15)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MethodKind {
    Newton,
    Ptc,
    /// Newton's iteration on the frozen Jacobian (§15.5).
    Picard,
    /// Explicit relaxation by per-unknown steps (§15.9, D173).
    Relax,
}

/// A `relax` method's observeds (§15.9, D173): per part, unknown to observed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RelaxOpts {
    pub capacity: BTreeMap<String, String>,
    pub measure: BTreeMap<String, String>,
    pub snap: BTreeMap<String, String>,
    pub stop: BTreeMap<String, String>,
    /// D221: target state to observed, the observed's value at the iterate
    /// each block's last pass started from, written to the target after
    /// the solve; in the targets' code-point order.
    pub last_pass: BTreeMap<String, String>,
    /// D174: each unknown's 1-based positions of the `group` index sets in
    /// its shape (the plan's `group_dims`); empty without `group`.
    pub group_dims: BTreeMap<String, Vec<usize>>,
    /// D174: the `group` index sets, in order; empty without `group`.
    pub group: Vec<String>,
}

impl RelaxOpts {
    fn parse(r: &Value) -> RelaxOpts {
        let part = |k: &str| -> BTreeMap<String, String> {
            r.get(k)
                .and_then(Value::as_object)
                .map(|o| {
                    o.iter()
                        .filter_map(|(z, v)| v.as_str().map(|v| (z.clone(), v.to_string())))
                        .collect()
                })
                .unwrap_or_default()
        };
        RelaxOpts {
            capacity: part("capacity"),
            measure: part("measure"),
            snap: part("snap"),
            stop: part("stop"),
            last_pass: part("last_pass"),
            group: r
                .get("group")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect(),
            group_dims: r
                .get("group_dims")
                .and_then(Value::as_object)
                .map(|o| {
                    o.iter()
                        .map(|(z, v)| {
                            let d = v
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(Value::as_u64)
                                .map(|x| x as usize)
                                .collect();
                            (z.clone(), d)
                        })
                        .collect()
                })
                .unwrap_or_default(),
        }
    }
}

/// The blocks of a `relax` method with `group` (spec/methods.md §15.9,
/// D174): the elements of every unknown that share their indices on the
/// group's sets, one block per combination, in order of first appearance
/// over the unknowns' positions. An unknown's elements are laid out first
/// index fastest.
fn relax_groups(
    info: &AlgebraicInfo,
    dims: &BTreeMap<String, Vec<usize>>,
) -> Result<Vec<Vec<usize>>, Error> {
    let mut first: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, z) in info.names.iter().enumerate() {
        first.entry(z.as_str()).or_insert(i);
    }
    let mut key_of: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for (i, z) in info.names.iter().enumerate() {
        let d = dims.get(z).ok_or_else(|| {
            Error::Config(format!(
                "solve: relax group_dims gives no positions for the unknown {z}"
            ))
        })?;
        let ext = info.extents.get(z).cloned().unwrap_or_default();
        let mut rem = match &info.elems {
            Some(e) => e[i],
            None => i - first[z.as_str()],
        };
        let mut idx = Vec::with_capacity(ext.len());
        for &e in &ext {
            idx.push(rem % e.max(1));
            rem /= e.max(1);
        }
        let mut key = Vec::with_capacity(d.len());
        for &p in d {
            let v = idx.get(p.wrapping_sub(1)).copied().ok_or_else(|| {
                Error::Config(format!(
                    "solve: relax group_dims position {p} is outside the shape of {z}"
                ))
            })?;
            key.push(v);
        }
        let b = *key_of.entry(key).or_insert_with(|| {
            blocks.push(Vec::new());
            blocks.len() - 1
        });
        blocks[b].push(i);
    }
    Ok(blocks)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Recover {
    Underrelax(f64),
    /// `underrelax_frozen` (D139): an attempt whose picard iteration holds
    /// each listed frozen observed (its position among the frozen
    /// observeds) at ω O(z_k) + (1 − ω) Ō_{k−1}.
    UnderrelaxFrozen(Vec<(usize, f64)>),
    ScaleParam {
        param: String,
        by: f64,
        max: usize,
    },
    RevertWarmStart,
    /// An attempt with another method (D125): the step's method object.
    Method(Value),
}

/// A solve method as the resolved plan gives it (spec/plan.md §7.1).
#[derive(Debug, Clone)]
pub struct SolveMethod {
    pub kind: MethodKind,
    pub dt0: f64,
    pub growth: f64,
    /// `ptc.dt_min`: the least pseudo-time step the step control may
    /// leave (D234); 0 without it.
    pub dt_min: f64,
    /// `ptc.step_limit`: the largest share of its box a step may move an
    /// unknown, `None` without it (§15.4, D313).
    pub step_limit: Option<f64>,
    pub backtracking: bool,
    /// `converged.residual`; infinite when only `rel_change` is given.
    pub tol: f64,
    /// The `rel_change` observed's position among the frozen observeds
    /// (spec/plan.md §6.5).
    pub rel_change: Option<usize>,
    pub rel_tol: f64,
    /// `converged.norm` `l1_by` as the plan resolves it (D137): `(stride,
    /// count)`; `None` for the 2-norm.
    pub rel_norm: Option<(usize, usize)>,
    pub maxiter: usize,
    pub recover: Vec<Recover>,
    /// `linsolve` `block_lu` or `sparse_block_lu`: one LU per block of the
    /// plan's structure (dense within a block).
    pub block: bool,
    /// The method's `scale`: unknown to a number or a name (D125).
    pub scale: BTreeMap<String, Value>,
    /// `newton.inexact`: a Newton–Krylov step with Eisenstat–Walker forcing
    /// (D126).
    pub inexact: bool,
    /// `newton.chord` (D220): the Jacobian of the last iteration that
    /// formed one, while the iteration contracts.
    pub chord: bool,
    /// `newton.chord: "subcycle"` (D310): that Jacobian outlives the solve,
    /// for one invocation of the subcycle around it.
    pub chord_subcycle: bool,
    /// `newton.shift` (D235): the factor `c` of the residual-tied diagonal
    /// shift of the Newton system; `None` without it.
    pub shift: Option<f64>,
    /// `linsolve` `gmres` (D136).
    pub gmres: Option<GmresOpts>,
    /// `step_scope` `block` (D172): each block of the linsolve takes its own
    /// line search or pseudo-time step.
    pub per_block: bool,
    /// `relax`'s observeds (D173).
    pub relax: Option<Arc<RelaxOpts>>,
    /// `on_maxiter` `accept` (D173): an attempt that reaches `maxiter`
    /// keeps its last iterate.
    pub accept: bool,
}

/// A solve node's `gmres` linsolve options (spec/methods.md §15.3, D136):
/// ILU(0) or no preconditioner, the restart length and total iterations (0:
/// the number of unknowns), the tolerance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GmresOpts {
    pub ilu0: bool,
    pub restart: usize,
    pub rtol: f64,
    pub maxiter: usize,
}

impl GmresOpts {
    fn parse(ls: Option<&Value>) -> Result<Option<GmresOpts>, Error> {
        let Some(o) = ls.and_then(|l| l.get("gmres")) else {
            return Ok(None);
        };
        if let Some(k) = o
            .as_object()
            .into_iter()
            .flat_map(|m| m.keys())
            .find(|k| !["precond", "restart", "rtol", "maxiter"].contains(&k.as_str()))
        {
            return Err(Error::Unimplemented(format!(
                "solve: gmres option {k:?} is not implemented (spec/methods.md §15.3)"
            )));
        }
        let pc = o
            .get("precond")
            .and_then(Value::as_str)
            .unwrap_or("bjacobi_ilu0");
        if pc != "bjacobi_ilu0" && pc != "none" {
            return Err(Error::Unimplemented(format!(
                "solve: gmres precond {pc:?} is not implemented (bjacobi_ilu0, none)"
            )));
        }
        Ok(Some(GmresOpts {
            ilu0: pc == "bjacobi_ilu0",
            restart: o.get("restart").and_then(Value::as_u64).unwrap_or(0) as usize,
            rtol: o.get("rtol").and_then(Value::as_f64).unwrap_or(1e-12),
            maxiter: o.get("maxiter").and_then(Value::as_u64).unwrap_or(0) as usize,
        }))
    }
}

/// The diagonal shift σ of position `i`: one for every position, or one per
/// position (a per-block pseudo-time step, D172).
fn sig(sigma: &[f64], i: usize) -> f64 {
    if sigma.len() == 1 {
        sigma[0]
    } else {
        sigma[i]
    }
}

/// The compressed rows of `M = σI − A`, the rows `held` the identity's
/// (spec/methods.md §15.3, D136): per row, its pattern (the columns of its
/// entries and its diagonal, ascending) and values.
fn csr(
    a: &[((usize, usize), f64)],
    sigma: &[f64],
    held: &[bool],
    n: usize,
) -> (Vec<Vec<usize>>, Vec<Vec<f64>>) {
    let mut cols: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    for &((r, c), _) in a {
        if !held[r] && c != r {
            cols[r].push(c);
        }
    }
    for c in cols.iter_mut() {
        c.sort_unstable();
    }
    let mut vals: Vec<Vec<f64>> = cols.iter().map(|c| vec![0.0; c.len()]).collect();
    for &((r, c), v) in a {
        if held[r] {
            continue;
        }
        let k = cols[r].binary_search(&c).expect("in the pattern");
        vals[r][k] = -v;
    }
    for i in 0..n {
        let k = cols[i].binary_search(&i).expect("the diagonal");
        vals[i][k] = if held[i] {
            1.0
        } else {
            vals[i][k] + sig(sigma, i)
        };
    }
    (cols, vals)
}

/// ILU(0) of compressed rows in place (spec/methods.md §15.3); `false` on a
/// zero or non-finite pivot.
fn ilu0(cols: &[Vec<usize>], vals: &mut [Vec<f64>]) -> bool {
    let n = cols.len();
    let diag: Vec<usize> = (0..n)
        .map(|i| cols[i].binary_search(&i).expect("the diagonal"))
        .collect();
    for i in 0..n {
        for p in 0..cols[i].len() {
            let k = cols[i][p];
            if k >= i {
                break;
            }
            let piv = vals[k][diag[k]];
            if piv == 0.0 || !piv.is_finite() {
                return false;
            }
            vals[i][p] *= 1.0 / piv;
            let lik = vals[i][p];
            for q in p + 1..cols[i].len() {
                let j = cols[i][q];
                if j <= k {
                    continue;
                }
                if let Ok(r) = cols[k].binary_search(&j) {
                    let d = lik * vals[k][r];
                    vals[i][q] -= d;
                }
            }
        }
        let piv = vals[i][diag[i]];
        if piv == 0.0 || !piv.is_finite() {
            return false;
        }
    }
    true
}

/// `P⁻¹ v` with ILU(0) factors (spec/methods.md §15.3).
fn ilu0_solve(cols: &[Vec<usize>], vals: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut y = v.to_vec();
    for i in 0..n {
        let mut acc = y[i];
        for (p, &k) in cols[i].iter().enumerate() {
            if k >= i {
                break;
            }
            acc -= vals[i][p] * y[k];
        }
        y[i] = acc;
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut acc = y[i];
        let mut d = 0.0;
        for (p, &j) in cols[i].iter().enumerate() {
            if j > i {
                acc -= vals[i][p] * x[j];
            } else if j == i {
                d = vals[i][p];
            }
        }
        x[i] = acc / d;
    }
    x
}

/// `M s = b`, `M = σI − A` with the rows `held` the identity's, by
/// restarted right-preconditioned GMRES (spec/methods.md §15.3, D136), to
/// `eta ‖original_rhs‖₂`. `None` when the ILU(0) preconditioner meets a zero pivot.
fn gmres(
    a: &[((usize, usize), f64)],
    sigma: &[f64],
    held: &[bool],
    b: &[f64],
    o: &GmresOpts,
    eta: f64,
    original_rhs: &[f64],
) -> Option<Vec<f64>> {
    let n = b.len();
    let (cols, vals) = csr(a, sigma, held, n);
    // Every sum left to right, in a fixed order (both runtimes alike).
    let mv = |v: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| {
                let mut acc = 0.0;
                for (p, &j) in cols[i].iter().enumerate() {
                    acc += vals[i][p] * v[j];
                }
                acc
            })
            .collect()
    };
    let dot = |x: &[f64], y: &[f64]| -> f64 {
        let mut acc = 0.0;
        for i in 0..x.len() {
            acc += x[i] * y[i];
        }
        acc
    };
    let nrm = |x: &[f64]| dot(x, x).sqrt();
    let factors = if o.ilu0 {
        let mut fv = vals.clone();
        if !ilu0(&cols, &mut fv) {
            return None;
        }
        Some(fv)
    } else {
        None
    };
    let prec = |v: &[f64]| -> Vec<f64> {
        match &factors {
            Some(fv) => ilu0_solve(&cols, fv, v),
            None => v.to_vec(),
        }
    };
    let m = if o.restart > 0 { o.restart } else { n };
    let maxit = if o.maxiter > 0 { o.maxiter } else { n };
    let tolerance = eta * nrm(original_rhs);
    let mut s = vec![0.0; n];
    if b.iter().all(|&x| x == 0.0) {
        return Some(s);
    }
    let mut its = 0;
    while its < maxit {
        let r: Vec<f64> = if its == 0 {
            b.to_vec()
        } else {
            let ms = mv(&s);
            b.iter().zip(&ms).map(|(x, y)| x - y).collect()
        };
        let beta = nrm(&r);
        if beta <= tolerance {
            break;
        }
        let mut vs: Vec<Vec<f64>> = vec![r.iter().map(|x| x / beta).collect()];
        let mut zs: Vec<Vec<f64>> = Vec::new();
        let mut h = vec![vec![0.0; m]; m + 1];
        let (mut cs, mut sn) = (vec![0.0; m], vec![0.0; m]);
        let mut g = vec![0.0; m + 1];
        g[0] = beta;
        let mut k = 0;
        let mut done = false;
        for j in 0..m.min(maxit - its) {
            let z = prec(&vs[j]);
            let mut w = mv(&z);
            zs.push(z);
            for i in 0..=j {
                h[i][j] = dot(&w, &vs[i]);
                let hij = h[i][j];
                w.iter_mut().zip(&vs[i]).for_each(|(x, y)| *x -= hij * y);
            }
            let hnext = nrm(&w);
            h[j + 1][j] = hnext;
            for i in 0..j {
                let t = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = t;
            }
            // Not hypot: the same bits in both runtimes.
            let dj = (h[j][j] * h[j][j] + h[j + 1][j] * h[j + 1][j]).sqrt();
            (cs[j], sn[j]) = if dj == 0.0 {
                (1.0, 0.0)
            } else {
                (h[j][j] / dj, h[j + 1][j] / dj)
            };
            h[j][j] = dj;
            h[j + 1][j] = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j] *= cs[j];
            k = j + 1;
            its += 1;
            if g[j + 1].abs() <= tolerance || hnext == 0.0 {
                done = true;
                break;
            }
            vs.push(w.iter().map(|x| x / hnext).collect());
        }
        let mut y = vec![0.0; k];
        for i in (0..k).rev() {
            let mut acc = g[i];
            for c in (i + 1)..k {
                acc -= h[i][c] * y[c];
            }
            y[i] = if h[i][i] == 0.0 { 0.0 } else { acc / h[i][i] };
        }
        for (yi, z) in y.iter().zip(&zs) {
            s.iter_mut().zip(z).for_each(|(x, zz)| *x += yi * zz);
        }
        if done {
            break;
        }
    }
    Some(s)
}

/// `ptc.growth`: a number, or infinite for "uncapped" (switched evolution
/// relaxation, D125).
fn growth_of(ptc: Option<&Value>) -> f64 {
    match ptc.and_then(|p| p.get("growth")) {
        Some(Value::String(s)) if s == "uncapped" => f64::INFINITY,
        g => g.and_then(Value::as_f64).unwrap_or(2.0),
    }
}

/// `ptc.step_limit` (D313).
fn step_limit_of(ptc: Option<&Value>) -> Option<f64> {
    ptc.and_then(|p| p.get("step_limit"))
        .and_then(Value::as_f64)
}

/// `ptc.dt_min` (D234): 0 when absent, so the step control is unchanged.
fn dt_min_of(ptc: Option<&Value>) -> f64 {
    ptc.and_then(|p| p.get("dt_min"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

/// How long `newton.chord` keeps a formed Jacobian.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChordLife {
    /// `true` (D220): one solve.
    Solve,
    /// `"subcycle"` (D310): one invocation of the subcycle around the solve.
    Subcycle,
}

/// `newton.chord`: `None` without it or with `false`.
fn chord_of(m: &Value) -> Result<Option<ChordLife>, Error> {
    match m.get("newton").and_then(|n| n.get("chord")) {
        None | Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(ChordLife::Solve)),
        Some(Value::String(s)) if s == "subcycle" => Ok(Some(ChordLife::Subcycle)),
        Some(v) => Err(Error::Config(format!(
            "solve: newton.chord {v} is not true, false or \"subcycle\""
        ))),
    }
}

/// `newton.shift` (D235): its factor, a positive number; refused with
/// `newton.inexact`, whose Krylov step solves the unshifted system.
fn shift_of(m: &Value) -> Result<Option<f64>, Error> {
    let Some(v) = m.get("newton").and_then(|n| n.get("shift")) else {
        return Ok(None);
    };
    let c = v
        .as_f64()
        .filter(|c| *c > 0.0 && c.is_finite())
        .ok_or_else(|| {
            Error::Config(format!(
                "solve: newton.shift {v} is not a positive number (spec/methods.md §15.3)"
            ))
        })?;
    if m["newton"]["inexact"].as_bool() == Some(true) {
        return Err(Error::Unimplemented(
            "solve: newton.shift with newton.inexact is not implemented (spec/methods.md §15.3, D235)".into(),
        ));
    }
    Ok(Some(c))
}

/// The diagonal shift of `newton.shift` (spec/methods.md §15.3, D235), per
/// position: in each block of the linear solve, `c ρ_b`, `ρ_b` the block's
/// largest `|R̃_i| / (u_i − l_i)` over its DOFs with a finite, nonempty box,
/// or its largest `|R̃_i|` when the relative maximum is zero or absent.
/// With LU and a zero relative maximum, defer the absolute shift until
/// factorization fails or backtracking rejects the unshifted step. The
/// shift goes into `sigma`, the deferred one per block into `fallback`.
#[allow(clippy::too_many_arguments)]
fn shift_sigma(
    c: f64,
    rr: &[f64],
    l: &[f64],
    h: &[f64],
    bl: &Blocks<'_>,
    direct: bool,
    sigma: &mut Vec<f64>,
    fallback: &mut Vec<f64>,
) {
    sigma.clear();
    sigma.resize(rr.len(), 0.0);
    fallback.clear();
    for (k, blk) in bl.blocks.iter().enumerate() {
        let mut rel = f64::NEG_INFINITY;
        let mut abs = 0.0f64;
        for &i in blk.iter() {
            let w = h[i] - l[i];
            if w.is_finite() && w > 0.0 {
                rel = rel.max(rr[i].abs() / w);
            }
            abs = abs.max(rr[i].abs());
        }
        let mu = c * if rel > 0.0 { rel } else { abs };
        if direct && rel == 0.0 && mu != 0.0 {
            fallback.resize(k + 1, 0.0);
            fallback[k] = mu;
            continue;
        }
        for &i in blk.iter() {
            sigma[i] = mu;
        }
    }
}

impl SolveMethod {
    /// Whether the method allows independent blocks to converge separately
    /// (spec/methods.md §15.2, D256): Newton or pseudo-time with `step_scope` `block`
    /// whose step is a direct solve of the blocks (no Krylov step) and whose
    /// test is the residual alone. Each block then stops when its own
    /// residual norm meets the test.
    pub fn converges_per_block(&self) -> bool {
        self.per_block
            && matches!(self.kind, MethodKind::Newton | MethodKind::Ptc)
            && !self.inexact
            && self.gmres.is_none()
            && self.rel_change.is_none()
    }

    pub fn from_json(m: &Value, id: &str) -> Result<SolveMethod, Error> {
        let _ = id;
        for a in m
            .get("recover")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(mm) = a.get("method") {
                shift_of(mm)?;
            }
        }
        let conv = m.get("converged");
        // The frozen observeds, in the frozen documents' order (spec/plan.md
        // §6.5): picard's freeze list, then the rel_change observed if not
        // among them.
        let mut frozen: Vec<&str> = m["picard"]["freeze"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let rel_change = conv
            .and_then(|c| c.get("rel_change"))
            .and_then(Value::as_str)
            .map(|o| {
                frozen.iter().position(|x| *x == o).unwrap_or_else(|| {
                    frozen.push(o);
                    frozen.len() - 1
                })
            });
        let ptc = m.get("ptc");
        let mut recover = Vec::new();
        for a in m
            .get("recover")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(w) = a.get("underrelax").and_then(Value::as_f64) {
                recover.push(Recover::Underrelax(w));
            } else if let Some(o) = a.get("underrelax_frozen").and_then(Value::as_object) {
                let mut v = Vec::new();
                for (name, w) in o {
                    let i = frozen.iter().position(|x| x == name).ok_or_else(|| {
                        Error::Config(format!(
                            "solve: recover underrelax_frozen {name} is not a picard.freeze observed"
                        ))
                    })?;
                    let w = w.as_f64().filter(|w| *w > 0.0 && *w < 1.0).ok_or_else(|| {
                        Error::Config(format!(
                            "solve: recover underrelax_frozen {name}: factor {w} is not a number strictly between 0 and 1"
                        ))
                    })?;
                    v.push((i, w));
                }
                recover.push(Recover::UnderrelaxFrozen(v));
            } else if let Some(p) = a.get("scale_param").and_then(Value::as_str) {
                recover.push(Recover::ScaleParam {
                    param: p.to_string(),
                    by: a["by"].as_f64().unwrap_or(1.0),
                    max: a.get("max").and_then(Value::as_u64).unwrap_or(1) as usize,
                });
            } else if a.get("revert_warm_start").is_some()
                || a.as_str() == Some("revert_warm_start")
            {
                recover.push(Recover::RevertWarmStart);
            } else if let Some(mm) = a.get("method") {
                recover.push(Recover::Method(mm.clone()));
            }
        }
        // D246: static_block_lu factors a leaf's W; a solve node's blocks
        // are factored by block_lu, sparse_block_lu or dense_lu.
        if m.get("linsolve").is_some_and(|l| {
            l.as_str() == Some("static_block_lu") || l.get("static_block_lu").is_some()
        }) {
            return Err(Error::Unimplemented(
                "solve: linsolve static_block_lu factors a leaf's W only (spec/methods.md §4.2, D246)"
                    .into(),
            ));
        }
        Ok(SolveMethod {
            kind: if ptc.is_some() {
                MethodKind::Ptc
            } else if m.get("relax").is_some() {
                MethodKind::Relax
            } else if m.get("picard").is_some() {
                MethodKind::Picard
            } else {
                MethodKind::Newton
            },
            dt0: ptc
                .and_then(|p| p.get("dt0"))
                .and_then(Value::as_f64)
                .unwrap_or(1e-3),
            growth: growth_of(ptc),
            dt_min: dt_min_of(ptc),
            step_limit: step_limit_of(ptc),
            backtracking: m.get("linesearch").and_then(Value::as_str) == Some("backtracking"),
            tol: match conv {
                None => 1e-10,
                Some(c) => c
                    .get("residual")
                    .and_then(Value::as_f64)
                    .unwrap_or(f64::INFINITY),
            },
            rel_change,
            block: m
                .get("linsolve")
                .is_some_and(|l| l.get("block_lu").is_some() || l.get("sparse_block_lu").is_some()),
            rel_tol: conv
                .and_then(|c| c.get("tol"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            rel_norm: conv
                .and_then(|c| c.get("norm"))
                .filter(|n| n.is_object())
                .map(|n| {
                    // stride and count are written by the planner
                    // (spec/plan.md §7.1); they are not defaulted.
                    let pos = |k: &str| {
                        n[k].as_u64().filter(|&v| v >= 1).map(|v| v as usize).ok_or_else(|| {
                            Error::Config(format!(
                                "solve: converged.norm {n}: {k} is missing or not a positive integer (the planner writes it)"
                            ))
                        })
                    };
                    Ok::<_, Error>((pos("stride")?, pos("count")?))
                })
                .transpose()?,
            maxiter: m.get("maxiter").and_then(Value::as_u64).unwrap_or(100) as usize,
            recover,
            inexact: m["newton"]["inexact"].as_bool().unwrap_or(false),
            chord: chord_of(m)?.is_some(),
            chord_subcycle: chord_of(m)? == Some(ChordLife::Subcycle),
            shift: shift_of(m)?,
            gmres: GmresOpts::parse(m.get("linsolve"))?,
            scale: m
                .get("scale")
                .and_then(Value::as_object)
                .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default(),
            per_block: m.get("step_scope").and_then(Value::as_str) == Some("block"),
            relax: m.get("relax").map(RelaxOpts::parse).map(Arc::new),
            accept: m.get("on_maxiter").and_then(Value::as_str) == Some("accept"),
        })
    }

    /// The method of a `recover` step `{"method": M}` (spec/methods.md
    /// §15.7): `M`'s kind, options, `linesearch` and `maxiter`, with this
    /// node's `converged`, `linsolve` and `scale`.
    pub fn recover_method(&self, mm: &Value) -> SolveMethod {
        let ptc = mm.get("ptc");
        SolveMethod {
            kind: if ptc.is_some() {
                MethodKind::Ptc
            } else {
                MethodKind::Newton
            },
            dt0: ptc
                .and_then(|p| p.get("dt0"))
                .and_then(Value::as_f64)
                .unwrap_or(1e-3),
            growth: growth_of(ptc),
            dt_min: dt_min_of(ptc),
            step_limit: step_limit_of(ptc),
            backtracking: mm.get("linesearch").and_then(Value::as_str) == Some("backtracking"),
            maxiter: mm.get("maxiter").and_then(Value::as_u64).unwrap_or(100) as usize,
            recover: vec![],
            inexact: mm["newton"]["inexact"].as_bool().unwrap_or(false),
            // Checked with the node's method (`from_json`). A recover step
            // forms its own Jacobian and keeps it for its attempt.
            chord: chord_of(mm).ok().flatten().is_some(),
            chord_subcycle: false,
            shift: shift_of(mm).ok().flatten(),
            relax: None,
            accept: false,
            ..self.clone()
        }
    }

    /// The default consistent initialization of a DAE (spec/run-config.md §4.3).
    pub fn default_initialize() -> SolveMethod {
        SolveMethod {
            kind: MethodKind::Newton,
            dt0: 1e-3,
            growth: 2.0,
            dt_min: 0.0,
            step_limit: None,
            backtracking: true,
            tol: 1e-10,
            rel_change: None,
            rel_tol: 0.0,
            rel_norm: None,
            block: false,
            maxiter: 100,
            recover: vec![],
            scale: BTreeMap::new(),
            inexact: false,
            chord: false,
            chord_subcycle: false,
            shift: None,
            gmres: None,
            per_block: false,
            relax: None,
            accept: false,
        }
    }
}

/// The process's counts of `newton` and `picard` work (D220): attempts,
/// iterations, and the Jacobians they formed.
static NEWTON_STATS: [std::sync::atomic::AtomicU64; 3] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// [`NEWTON_STATS`]: (attempts, iterations, Jacobians formed).
pub fn newton_stats() -> (u64, u64, u64) {
    let l = |k: usize| NEWTON_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    (l(0), l(1), l(2))
}

fn count(k: usize) {
    // A lane's run of a node round that is discarded counts nothing (D252).
    crate::lanes::count(&NEWTON_STATS[k], 1);
}

/// The outcome of a solve.
#[derive(Debug, Clone, Default)]
pub struct SolveOutcome {
    pub z: Vec<f64>,
    pub ok: bool,
    pub iterations: usize,
    pub recover: Vec<String>,
    /// Positions (0-based) into the unknowns.
    pub lower: Vec<usize>,
    pub upper: Vec<usize>,
    pub degenerate: Vec<usize>,
    /// A relax method's `last_pass` observeds (D221), in its targets'
    /// order: each observed's elements (column-major) at the iterate each
    /// block's last pass started from; empty without `last_pass`.
    pub last_pass: Vec<Vec<f64>>,
    /// The elements `last_pass` gives of each target's observed, ascending,
    /// when the solve held only its group's ([`HeldElements`]); `None` when
    /// it gives every element.
    pub last_pass_elements: Option<Vec<Vec<usize>>>,
}

impl SolveOutcome {
    /// The element `e` of the `k`th `last_pass` target's observed, when the
    /// solve gives it.
    pub(crate) fn last_pass_at(&self, k: usize, e: usize) -> Option<f64> {
        let at = match &self.last_pass_elements {
            Some(held) => held.get(k)?.binary_search(&e).ok()?,
            None => e,
        };
        self.last_pass.get(k)?.get(at).copied()
    }
}

/// The model state a residual problem is solved on.
pub(crate) enum SolveState<'a, T: Scalar> {
    /// Its values in f64: every evaluation forms the state from them.
    Values(&'a [f64]),
    /// The state itself: an evaluation writes its unknowns into it and
    /// forms nothing the length of the state. No other element changes, and
    /// the caller restores the unknowns' start values when the solve is
    /// done ([`InPlace`]).
    InPlace(&'a InPlace<'a, T>),
}

/// A model state a solve evaluates in place, and what makes that safe.
///
/// Between the solve's entry and its end the unknowns' elements of `model`
/// hold trial values. So nothing the solve keeps from before an evaluation
/// may refer to them: its warm start, initial values and frozen observeds
/// are its own copies, of its unknowns' and its group's size, and the
/// `RefCell` refuses a borrow held from one evaluation into the next. The
/// caller restores the start values whatever the solve returns, an error
/// and a stopped lane's return included.
pub(crate) struct InPlace<'a, T: Scalar> {
    model: std::cell::RefCell<&'a mut [T]>,
    /// Where the residual operators' output is taken from.
    outputs: &'a OutputPool<T>,
    dofs: &'a [usize],
    start: std::cell::Cell<Vec<T>>,
    /// Trial positions for the frozen reader, built only if it needs them.
    trial_positions: std::cell::OnceCell<HashMap<usize, usize>>,
}

impl<'a, T: Scalar> InPlace<'a, T> {
    /// The state `model`, whose elements `dofs` a solve will write.
    pub(crate) fn new(model: &'a mut [T], dofs: &'a [usize], outputs: &'a OutputPool<T>) -> Self {
        let mut start = outputs.starts.take();
        refill(&mut start, dofs.iter().map(|&d| model[d]));
        InPlace {
            model: std::cell::RefCell::new(model),
            outputs,
            dofs,
            start: start.into(),
            trial_positions: std::cell::OnceCell::new(),
        }
    }

    /// Writes the start values back at the unknowns.
    pub(crate) fn restore(&self) {
        let mut model = self.model.borrow_mut();
        let start = self.start.take();
        for (&d, &v) in self.dofs.iter().zip(&start) {
            model[d] = v;
        }
        self.outputs.starts.give(start);
    }
}

/// The residual problem: the operators on the model state `u` with the
/// unknowns `dofs`.
pub struct Residual<'a, T: Scalar> {
    pub ops: &'a [Arc<dyn Operator<T>>],
    pub dofs: &'a [usize],
    pub u: &'a [f64],
    pub t: f64,
    /// Evaluate `G` and `G_z` on threads, a part of the cells each (D217).
    pub team: Option<Team<'a>>,
}

pub(crate) struct SolveResidual<'a, T: Scalar> {
    pub(crate) ops: &'a [Arc<dyn Operator<T>>],
    pub(crate) dofs: &'a [usize],
    pub(crate) u: SolveState<'a, T>,
    pub(crate) t: f64,
    pub(crate) team: Option<Team<'a>>,
}

impl<T: Scalar> Residual<'_, T> {
    fn execution(&self) -> SolveResidual<'_, T> {
        SolveResidual {
            ops: self.ops,
            dofs: self.dofs,
            u: SolveState::Values(self.u),
            t: self.t,
            team: self.team,
        }
    }

    pub fn state(&self, z: &[f64]) -> Vec<T> {
        self.execution().state(z)
    }

    pub fn state_f64(&self, z: &[f64]) -> Vec<f64> {
        self.execution().state_f64(z)
    }

    pub fn g(&self, z: &[f64], p: &[f64]) -> Vec<f64> {
        self.execution().g(z, p)
    }

    pub fn gz(&self, z: &[f64], p: &[f64]) -> Entries {
        self.execution().gz(z, p)
    }
}

/// A solve node's Jacobian entries among its unknowns, per operator
/// ([`EntrySelection`](crate::operator::EntrySelection)), found at the first
/// evaluation and kept: the unknowns are fixed when the node is built, and
/// so are a team's parts for a number of threads (D217).
#[derive(Default)]
pub struct SolveEntries {
    whole: Vec<crate::operator::EntrySelection>,
    scales: Option<ResolvedScales>,
    /// Compact slices for the last group and convergence norm used here.
    group_slices: Mutex<Option<CachedSliceBuckets>>,
    /// By (threads, part).
    parts: Mutex<HashMap<(usize, usize), PartEntries>>,
    /// The blocks of the node's `relax` method.
    relax_blocks: OnceLock<RelaxBlocks>,
    /// Those of its method when it is another.
    direct_blocks: OnceLock<DirectBlocks>,
    relax_slots: Mutex<Option<KeptRelaxSlots>>,
    /// The Jacobians no solve holds, refilled by the next that forms one.
    jacobians: Arc<Spare<JacobianEntries>>,
    /// The frozen observeds' lists no solve holds ([`Values`]).
    values: Arc<SpareLists>,
    /// What the solves under way work in ([`Lent`]).
    starts: Arc<Spare<Vec<f64>>>,
    bounds: Arc<Spare<BoxScale>>,
    evals: Arc<Spare<Evals>>,
    runs: Arc<Spare<Box<RelaxRun>>>,
    newton: Arc<Spare<Box<NewtonWork>>>,
    outcomes: Arc<Spare<SolveOutcome>>,
}

/// Buffers a node's solves have let go of, which its next solves take: as
/// many as were ever in use at once.
#[derive(Debug)]
struct Spare<B>(Mutex<Vec<B>>);

impl<B> Default for Spare<B> {
    fn default() -> Self {
        Spare(Mutex::default())
    }
}

impl<B: Default> Spare<B> {
    fn take(&self) -> B {
        let spare = self.0.lock().unwrap_or_else(|e| e.into_inner()).pop();
        spare.unwrap_or_default()
    }

    fn give(&self, buffer: B) {
        let mut spare = self.0.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(buffer);
    }
}

/// What a solve fills again each time and a node keeps between solves.
pub(crate) trait Refilled: Default {
    /// Lets go of what it shares with others, before it is kept.
    fn let_go(&mut self) {}
}

impl<T> Refilled for Vec<T> {}
impl Refilled for BoxScale {}
impl Refilled for SolveOutcome {}

/// A node's spare `B` while a solve has it, as the solve before left it. It
/// goes back when it is dropped, so on every way out of a solve, a failure's
/// too. Without a node it is a new one.
pub(crate) struct Lent<B: Refilled> {
    /// `None` only while it is dropped.
    of: Option<B>,
    home: Option<Arc<Spare<B>>>,
}

impl<B: Refilled> Lent<B> {
    fn of(home: Option<&Arc<Spare<B>>>) -> Self {
        Lent {
            of: Some(home.map(|h| h.take()).unwrap_or_default()),
            home: home.cloned(),
        }
    }

    /// Takes it from the node for good.
    fn keep(mut self) -> B {
        self.of.take().expect("held until it is dropped")
    }
}

impl<B: Refilled> std::ops::Deref for Lent<B> {
    type Target = B;
    fn deref(&self) -> &B {
        self.of.as_ref().expect("held until it is dropped")
    }
}

impl<B: Refilled> std::ops::DerefMut for Lent<B> {
    fn deref_mut(&mut self) -> &mut B {
        self.of.as_mut().expect("held until it is dropped")
    }
}

impl<B: Refilled + Clone> Clone for Lent<B> {
    fn clone(&self) -> Self {
        Lent {
            of: self.of.clone(),
            home: self.home.clone(),
        }
    }
}

impl<B: Refilled> Drop for Lent<B> {
    fn drop(&mut self) {
        if let (Some(mut of), Some(home)) = (self.of.take(), self.home.take()) {
            of.let_go();
            home.give(of);
        }
    }
}

/// Fills `v` with `values`, in the memory it has when that is enough.
fn refill<T>(v: &mut Vec<T>, values: impl IntoIterator<Item = T>) {
    v.clear();
    v.extend(values);
}

/// [`refill`] of several vectors, each in its own memory.
fn refill_each<'a, T: Clone + 'a>(
    v: &mut Vec<Vec<T>>,
    values: impl ExactSizeIterator<Item = &'a Vec<T>>,
) {
    v.resize_with(values.len(), Vec::new);
    for (kept, value) in v.iter_mut().zip(values) {
        kept.clone_from(value);
    }
}

/// A Jacobian's entries in the order of their keys, `(row, column)`, each
/// key once.
type EntryList = Vec<((usize, usize), f64)>;

/// The buffers of a solve's Jacobian. An evaluation hands the entries over
/// in the operators' order, one key several times where several terms or
/// operators meet; where each belongs in the sorted list is kept, and found
/// anew only when the keys handed over are others.
#[derive(Default)]
#[doc(hidden)]
pub struct JacobianEntries {
    /// The entries as handed over.
    terms: EntryList,
    /// The keys `slots` was found for.
    keys: Vec<(usize, usize)>,
    /// Each term's place among the sorted keys.
    slots: Vec<usize>,
    /// The terms by key, which finds `slots`.
    order: Vec<usize>,
    sorted: EntryList,
}

impl JacobianEntries {
    pub(crate) fn points(&mut self, points: &[(usize, usize, usize)], du: &[f64]) {
        self.terms.clear();
        self.terms
            .extend(points.iter().map(|&(s, r, c)| ((r, c), du[s])));
        self.sum();
    }

    /// Sums `terms` by key into `sorted`, each sum from zero in the order
    /// handed over.
    fn sum(&mut self) {
        let JacobianEntries {
            terms,
            keys,
            slots,
            order,
            sorted,
        } = self;
        let same = keys.len() == terms.len() && keys.iter().zip(&*terms).all(|(k, e)| *k == e.0);
        if !same {
            keys.clear();
            keys.extend(terms.iter().map(|e| e.0));
            order.clear();
            order.extend(0..keys.len());
            slots.clear();
            slots.resize(keys.len(), 0);
            // Stable byte passes, column before row. Reuse slots as
            // scratch until the order is known, even when active cells change.
            if !keys.is_sorted() {
                for column in [true, false] {
                    let part = |i: usize| if column { keys[i].1 } else { keys[i].0 };
                    let mut high = order.iter().map(|&i| part(i)).max().unwrap_or(0);
                    let mut shift = 0;
                    while high != 0 {
                        let byte = |i| (part(i) >> shift) & 255usize;
                        let mut next = [0; 256];
                        for &i in order.iter() {
                            next[byte(i)] += 1;
                        }
                        let mut start = 0;
                        for count in &mut next {
                            let n = *count;
                            *count = start;
                            start += n;
                        }
                        for &i in order.iter() {
                            let at = &mut next[byte(i)];
                            slots[*at] = i;
                            *at += 1;
                        }
                        std::mem::swap(order, slots);
                        high >>= 8;
                        shift += 8;
                    }
                }
            }
            let mut slot = 0;
            for (n, &i) in order.iter().enumerate() {
                if n > 0 && keys[order[n - 1]] != keys[i] {
                    slot += 1;
                }
                slots[i] = slot;
            }
        }
        // `order` still holds the kept keys' order.
        sorted.clear();
        for &i in &*order {
            if sorted.len() == slots[i] {
                sorted.push((keys[i], 0.0));
            }
        }
        for (&slot, &(_, v)) in slots.iter().zip(&*terms) {
            sorted[slot].1 += v;
        }
    }
}

/// A Jacobian's entries as a solve holds them: its buffers go back to the
/// node's spare ones when it lets go.
struct FormedEntries {
    of: JacobianEntries,
    home: Option<Arc<Spare<JacobianEntries>>>,
}

impl FormedEntries {
    /// No entries, in spare buffers of `node`.
    fn empty(node: Option<&SolveEntries>) -> Self {
        let home = node.map(|e| Arc::clone(&e.jacobians));
        let mut of = home.as_ref().map(|h| h.take()).unwrap_or_default();
        of.sorted.clear();
        FormedEntries { of, home }
    }

    fn listed(
        node: Option<&SolveEntries>,
        entries: impl IntoIterator<Item = ((usize, usize), f64)>,
    ) -> Self {
        let mut out = Self::empty(node);
        out.extend(entries);
        out
    }

    fn copy(&self, node: Option<&SolveEntries>) -> Self {
        Self::listed(node, self.iter().copied())
    }
}

impl std::ops::Deref for FormedEntries {
    type Target = EntryList;
    fn deref(&self) -> &EntryList {
        &self.of.sorted
    }
}

impl std::ops::DerefMut for FormedEntries {
    fn deref_mut(&mut self) -> &mut EntryList {
        &mut self.of.sorted
    }
}

impl Drop for FormedEntries {
    fn drop(&mut self) {
        if let Some(home) = self.home.take() {
            home.give(std::mem::take(&mut self.of));
        }
    }
}

/// The blocks of a `relax` method and where each unknown lies in them
/// ([`Blocks`]): the plan's, whatever state the node runs from.
struct RelaxBlocks {
    options: Arc<RelaxOpts>,
    blocks: Arc<[Vec<usize>]>,
    of: Vec<(usize, usize)>,
    elems: Vec<usize>,
    sizes: BTreeMap<String, usize>,
}

/// What [`RelaxBlocks`] is, of a method that solves linear systems: it
/// depends on two of the method's options beside the plan.
struct DirectBlocks {
    /// The method's `block` and `per_block`.
    options: (bool, bool),
    /// The one block of every unknown, where the plan's are not used.
    one: Option<[Vec<usize>; 1]>,
    of: Vec<(usize, usize)>,
    elems: Vec<usize>,
    sizes: BTreeMap<String, usize>,
    independent: bool,
}

/// The [`RelaxSlots`] of the last `relax` method, group cells and sizes of
/// the frozen observeds used here, which they depend on and nothing else.
struct KeptRelaxSlots {
    options: Arc<RelaxOpts>,
    cells: Option<Arc<[i32]>>,
    sizes: Vec<usize>,
    slots: Arc<RelaxSlots>,
}

/// A team part's selections, one per operator.
type PartEntries = Arc<[crate::operator::EntrySelection]>;

struct CachedSliceBuckets {
    held: Arc<HeldElements>,
    observed: usize,
    norm: (usize, usize),
    buckets: Arc<SliceBuckets>,
}

impl SolveEntries {
    /// `values` as a solve's initial guess, in the memory of one before.
    pub(crate) fn start_values(&self, values: impl Iterator<Item = f64>) -> Lent<Vec<f64>> {
        let mut out = Lent::of(Some(&self.starts));
        refill(&mut out, values);
        out
    }

    /// Empty selections for `n` operators.
    pub fn new(n: usize) -> Self {
        SolveEntries {
            whole: (0..n).map(|_| Default::default()).collect(),
            parts: Mutex::default(),
            scales: None,
            group_slices: Mutex::default(),
            relax_blocks: OnceLock::new(),
            direct_blocks: OnceLock::new(),
            relax_slots: Mutex::default(),
            jacobians: Arc::default(),
            values: Arc::default(),
            starts: Arc::default(),
            bounds: Arc::default(),
            evals: Arc::default(),
            runs: Arc::default(),
            newton: Arc::default(),
            outcomes: Arc::default(),
        }
    }

    /// The slots of the relax method `rx`, from `build` when those kept are
    /// others'.
    fn relax_slots(
        &self,
        rx: &Arc<RelaxOpts>,
        held: Option<&HeldElements>,
        sizes: &[usize],
        build: impl FnOnce() -> Result<RelaxSlots, Error>,
    ) -> Result<Arc<RelaxSlots>, Error> {
        let same = |k: &&KeptRelaxSlots| {
            let cells = match (&k.cells, held) {
                (None, None) => true,
                (Some(a), Some(h)) => Arc::ptr_eq(a, &h.cells) || a == &h.cells,
                _ => false,
            };
            cells && k.sizes == sizes && Arc::ptr_eq(&k.options, rx)
        };
        let mut kept = self.relax_slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = kept.as_ref().filter(same) {
            return Ok(Arc::clone(&k.slots));
        }
        let slots = Arc::new(build()?);
        *kept = Some(KeptRelaxSlots {
            options: rx.clone(),
            cells: held.map(|h| Arc::clone(&h.cells)),
            sizes: sizes.to_vec(),
            slots: Arc::clone(&slots),
        });
        Ok(slots)
    }

    fn group_slices(
        &self,
        held: &Arc<HeldElements>,
        observed: usize,
        norm: (usize, usize),
    ) -> Arc<SliceBuckets> {
        let mut cached = self.group_slices.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(layout) = cached.as_ref().filter(|layout| {
            Arc::ptr_eq(&layout.held, held) && layout.observed == observed && layout.norm == norm
        }) {
            return Arc::clone(&layout.buckets);
        }
        let buckets = Arc::new(SliceBuckets::new(&held.elements[observed], norm));
        *cached = Some(CachedSliceBuckets {
            held: Arc::clone(held),
            observed,
            norm,
            buckets: Arc::clone(&buckets),
        });
        buckets
    }

    pub(crate) fn resolve_scales(
        &mut self,
        inputs: &mut ScaleInputs,
        info: &AlgebraicInfo,
        method: &SolveMethod,
        pnames: &[String],
        id: &str,
    ) {
        self.scales = Some(inputs.resolve(info, method, pnames, id));
    }

    fn part(&self, threads: usize, part: usize) -> PartEntries {
        let mut parts = self.parts.lock().unwrap_or_else(|e| e.into_inner());
        parts
            .entry((threads, part))
            .or_insert_with(|| (0..self.whole.len()).map(|_| Default::default()).collect())
            .clone()
    }
}

/// Each operator's entries among `dofs`, through the kept `selections` when
/// there are, handed to `add` in the operators' order.
fn add_entries<T: Scalar>(
    ops: &[Arc<dyn Operator<T>>],
    selections: Option<&[crate::operator::EntrySelection]>,
    dofs: &[usize],
    x: &[T],
    p: &[f64],
    t: f64,
    mut add: impl FnMut((usize, usize), f64),
) {
    for (k, op) in ops.iter().enumerate() {
        let mut add = |r, c, v: T| add((r, c), v.to_f64());
        match selections.and_then(|e| e.get(k)) {
            Some(selection) => op.jac_entries_in(dofs, selection, x, p, t, &mut add),
            None => op.jac_entries(dofs, x, p, t, &mut add),
        }
    }
}

/// A pointwise solve's unknowns by cell along one of its operators' cell
/// axes (D217): its residual and Jacobian at a cell read only that cell, so
/// each part of the cells can be evaluated at its cells on its own thread,
/// as a subcycle's group is (D196, D208), and the results put together.
#[derive(Debug, Clone)]
pub struct SolveTeam {
    /// The axis, as a cell scope's sets.
    pub sets: Arc<[String]>,
    /// Per cell along the axis, in order: its 1-based index, and its
    /// unknowns' positions and DOFs, ascending.
    pub cells: Vec<(i32, Vec<usize>, Vec<usize>)>,
}

/// A [`SolveTeam`] and the threads it runs on.
#[derive(Clone, Copy)]
pub struct Team<'a> {
    pub team: &'a SolveTeam,
    pub threads: usize,
}

impl Team<'_> {
    /// The cells cut into `threads` runs of consecutive cells: each run's
    /// cells, unknowns' positions and DOFs.
    #[allow(clippy::type_complexity)]
    fn parts(&self) -> Vec<(Arc<[i32]>, Vec<usize>, Vec<usize>)> {
        let cells = &self.team.cells;
        let n = self.threads.min(cells.len()).max(1);
        (0..n)
            .map(|k| {
                let run = &cells[k * cells.len() / n..(k + 1) * cells.len() / n];
                let at: Arc<[i32]> = run.iter().map(|c| c.0).collect();
                // The part's unknowns in DOF order, as a solve's are.
                let mut both: Vec<(usize, usize)> = run
                    .iter()
                    .flat_map(|c| c.2.iter().copied().zip(c.1.iter().copied()))
                    .collect();
                both.sort_unstable();
                let (dofs, pos) = both.into_iter().unzip();
                (at, pos, dofs)
            })
            .collect()
    }

    /// `f` of each part on its own thread, in a scope of the part's cells;
    /// the results in part order.
    fn run<R: Send>(
        &self,
        f: impl Fn(usize, &[usize], &[usize]) -> R + Sync,
    ) -> Vec<(Vec<usize>, R)> {
        let parts = self.parts();
        let sets = &self.team.sets;
        let f = &f;
        let profile = crate::profile::context();
        // D260: the parts' threads end with this `std::thread::scope`,
        // inside the caller's parameter scopes.
        let params = crate::planned::ParamScope::context();
        // D251: the invocation's invariant values on every thread.
        let invariants = crate::planned::InvariantScope::current();
        let invariants = &invariants;
        std::thread::scope(|s| {
            let handles: Vec<_> = parts
                .into_iter()
                .enumerate()
                .map(|(k, (at, pos, dofs))| {
                    let profile = profile.clone();
                    let params = params.clone();
                    crate::count_thread_start();
                    s.spawn(move || {
                        let _profile = crate::profile::enter(profile);
                        let _params = params.enter();
                        let _invariants = invariants.as_ref().map(|i| i.enter());
                        let _scope = crate::planned::CellScope::enter(sets.clone(), at);
                        let r = f(k, &pos, &dofs);
                        (pos, r)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        })
    }
}

impl<T: Scalar> SolveResidual<'_, T> {
    pub fn state(&self, z: &[f64]) -> Vec<T> {
        let mut x: Vec<T> = match &self.u {
            SolveState::Values(u) => u.iter().map(|&v| T::from_f64(v)).collect(),
            SolveState::InPlace(at) => at.model.borrow().to_vec(),
        };
        crate::profile::domain_copy("a solve's state", x.len());
        for (&d, &v) in self.dofs.iter().zip(z) {
            x[d] = T::from_f64(v);
        }
        x
    }

    /// `f` of the model state with the unknowns set to `z`: in place where
    /// the state is solved on in place, else formed.
    fn at_state<R>(&self, z: &[f64], f: impl FnOnce(&[T]) -> R) -> R {
        match &self.u {
            SolveState::Values(_) => f(&self.state(z)),
            SolveState::InPlace(at) => {
                {
                    let mut x = at.model.borrow_mut();
                    for (&d, &v) in self.dofs.iter().zip(z) {
                        x[d] = T::from_f64(v);
                    }
                }
                f(&at.model.borrow())
            }
        }
    }

    /// Read the trial state without rounding its unknowns for the frozen
    /// documents. The residual operator still receives the scalar type T.
    fn read_state<R>(&self, z: &[f64], f: impl FnOnce(&dyn Fn(usize) -> f64) -> R) -> R {
        match &self.u {
            SolveState::Values(_) => {
                let x = self.state_f64(z);
                f(&|j| x[j])
            }
            SolveState::InPlace(_) if T::NAME == "f64" => {
                self.at_state(z, |x| f(&|j| x[j].to_f64()))
            }
            SolveState::InPlace(at) => {
                let positions = at
                    .trial_positions
                    .get_or_init(|| at.dofs.iter().enumerate().map(|(i, &j)| (j, i)).collect());
                let x = at.model.borrow();
                f(&|j| match positions.get(&j).and_then(|&i| z.get(i)) {
                    Some(&value) => value,
                    None => x[j].to_f64(),
                })
            }
        }
    }

    /// The model state with the unknowns set to `z`, in f64.
    pub fn state_f64(&self, z: &[f64]) -> Vec<f64> {
        let mut x: Vec<f64> = match &self.u {
            SolveState::Values(u) => u.to_vec(),
            SolveState::InPlace(at) => at.model.borrow().iter().map(|v| v.to_f64()).collect(),
        };
        crate::profile::domain_copy("a solve's state", x.len());
        for (&d, &v) in self.dofs.iter().zip(z) {
            x[d] = v;
        }
        x
    }

    /// [`state_f64`](Self::state_f64) into the relaxation buffer. For f64
    /// only the unknowns change. For other scalars the residual can round
    /// every entry in place, so restore the fixed entries before reuse.
    fn state_f64_into(&self, z: &[f64], x: &mut Vec<f64>) {
        let SolveState::Values(u) = &self.u else {
            *x = self.state_f64(z);
            return;
        };
        if x.len() != u.len() {
            *x = self.state_f64(z);
            return;
        }
        if T::NAME != "f64" {
            x.copy_from_slice(u);
        }
        for (&d, &v) in self.dofs.iter().zip(z) {
            x[d] = v;
        }
    }

    pub(crate) fn enter_invariants(
        &self,
        p: &[f64],
    ) -> Result<Option<crate::planned::InvariantGuard>, Error> {
        match &self.u {
            SolveState::Values(u) => {
                crate::planned::enter_invariants(self.ops, &|j| u[j], p, self.t)
            }
            SolveState::InPlace(at) => {
                let u = at.model.borrow();
                crate::planned::enter_invariants(self.ops, &|j| u[j].to_f64(), p, self.t)
            }
        }
        .map_err(|e| Error::Run(format!("solve: the invariant documents: {e}")))
    }

    /// `G(z)` (§15.1).
    pub fn g(&self, z: &[f64], p: &[f64]) -> Vec<f64> {
        let mut g = Vec::new();
        self.g_into(z, p, &mut g);
        g
    }

    fn g_into(&self, z: &[f64], p: &[f64], g: &mut Vec<f64>) {
        if let (SolveState::InPlace(at), None) = (&self.u, self.team) {
            // The operators add into their rows, and only the unknowns' are
            // read: only those need start at zero.
            return self.at_state(z, |x| {
                let mut out = at.outputs.outputs.take();
                out.resize(x.len(), T::zero());
                for &d in self.dofs {
                    out[d] = T::zero();
                }
                for op in self.ops {
                    op.rhs(&mut out, x, p, self.t);
                }
                refill(g, self.dofs.iter().map(|&d| out[d].to_f64()));
                at.outputs.outputs.give(out);
            });
        }
        let x = self.state(z);
        if let Some(team) = self.team {
            let (ops, t) = (self.ops, self.t);
            // D217: each part's elements from an evaluation at its cells.
            g.clear();
            g.resize(z.len(), 0.0);
            for (pos, vals) in team.run(|_, _, dofs| {
                let mut out = vec![T::zero(); x.len()];
                for op in ops {
                    op.rhs(&mut out, &x, p, t);
                }
                dofs.iter().map(|&d| out[d].to_f64()).collect::<Vec<f64>>()
            }) {
                for (&i, v) in pos.iter().zip(vals) {
                    g[i] = v;
                }
            }
            return;
        }
        let mut out = vec![T::zero(); x.len()];
        for op in self.ops {
            op.rhs(&mut out, &x, p, self.t);
        }
        refill(g, self.dofs.iter().map(|&d| out[d].to_f64()));
    }

    /// The residual at selected cells, with the same state and output
    /// conversions as `g`. The frozen observeds use the original f64 state.
    fn g_at_cells(
        &self,
        c: &dyn RelaxCells,
        x: &mut [f64],
        p: &[f64],
        active: &[usize],
        out: &mut [f64],
    ) {
        if T::NAME != "f64" {
            for value in x.iter_mut() {
                *value = T::from_f64(*value).to_f64();
            }
        }
        c.residual(x, p, self.t, active, out);
        if T::NAME != "f64" {
            Self::round_rates(out);
        }
    }

    fn round_rates(out: &mut [f64]) {
        for value in out {
            *value = (T::zero() + T::from_f64(*value)).to_f64();
        }
    }

    /// The frozen observeds at the cells `active` into `vals`, held at
    /// `held`, and `G` there into `g` when it is given, at the unknowns `z`.
    /// A state solved on in place is read where it is; else `x` holds it.
    #[allow(clippy::too_many_arguments)]
    fn at_cells(
        &self,
        c: &dyn RelaxCells,
        z: &[f64],
        x: &mut Vec<f64>,
        p: &[f64],
        active: &[usize],
        g: Option<&mut [f64]>,
        vals: &mut [Vec<f64>],
        held: Option<&HeldElements>,
    ) -> Result<(), String> {
        let t = self.t;
        let one = T::NAME == "f64" && c.gives_residual();
        if matches!(self.u, SolveState::InPlace(_)) && T::NAME == "f64" {
            return self.at_state(z, |x| {
                let x = crate::planned::as_f64s(x).expect("an f64 state");
                match g {
                    Some(g) if one => c.both(x, p, t, active, g, vals, held),
                    g => {
                        c.frozen(x, p, t, active, vals, held)?;
                        if let Some(g) = g {
                            c.residual(x, p, t, active, g);
                        }
                        Ok(())
                    }
                }
            });
        }
        let mut g = g;
        if matches!(self.u, SolveState::InPlace(_)) {
            let served = self.read_state(z, |read| {
                c.eval_cells_by(
                    read,
                    &|j| T::from_f64(read(j)).to_f64(),
                    p,
                    t,
                    active,
                    g.as_deref_mut(),
                    vals,
                    held,
                )
            });
            if let Some(result) = served {
                result?;
                if let Some(g) = g {
                    Self::round_rates(g);
                }
                return Ok(());
            }
        }
        self.state_f64_into(z, x);
        match g {
            Some(g) if one => c.both(x, p, t, active, g, vals, held),
            g => {
                c.frozen(x, p, t, active, vals, held)?;
                if let Some(g) = g {
                    self.g_at_cells(c, x, p, active, g);
                }
                Ok(())
            }
        }
    }

    /// The evaluations of `at_cells` at every cell as lanes, for an f64 state
    /// solved on in place ([`RelaxCells::columns`]).
    fn relax_columns(
        &self,
        c: &dyn RelaxCells,
        z: &[f64],
        p: &[f64],
    ) -> Result<Option<RelaxColumns>, String> {
        if T::NAME != "f64" || !matches!(self.u, SolveState::InPlace(_)) {
            return Ok(None);
        }
        self.at_state(z, |x| {
            let x = crate::planned::as_f64s(x).expect("an f64 state");
            c.columns(x, p, self.t)
        })
    }

    /// `G_z` over the unknowns, by position (the unknowns' DOFs ascending).
    pub fn gz(&self, z: &[f64], p: &[f64]) -> Entries {
        let a = self.gz_with_entries(z, p, None);
        a.iter().copied().collect()
    }

    fn gz_with_entries(
        &self,
        z: &[f64],
        p: &[f64],
        entries: Option<&SolveEntries>,
    ) -> FormedEntries {
        if self.team.is_none() {
            let mut a = FormedEntries::empty(entries);
            let kept = entries.map(|e| &e.whole[..]);
            let terms = &mut a.of.terms;
            terms.clear();
            self.at_state(z, |x| {
                add_entries(self.ops, kept, self.dofs, x, p, self.t, |at, v| {
                    terms.push((at, v))
                })
            });
            a.of.sum();
            return a;
        }
        let x = self.state(z);
        if let Some(team) = self.team {
            let (ops, t) = (self.ops, self.t);
            // D217: each part's block of entries from an evaluation at its
            // cells, the part's own positions renumbered.
            let mut a = Entries::new();
            for (pos, part) in team.run(|k, _, dofs| {
                let mut a = Entries::new();
                let kept = entries.map(|e| e.part(team.threads, k));
                add_entries(ops, kept.as_deref(), dofs, &x, p, t, |at, v| {
                    *a.entry(at).or_insert(0.0) += v
                });
                a
            }) {
                a.extend(part.into_iter().map(|((r, c), v)| ((pos[r], pos[c]), v)));
            }
            return FormedEntries::listed(entries, a);
        }
        unreachable!("evaluated above without a team")
    }
}

/// Whether two vectors hold the same values bit for bit.
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Keep the smallest distinct eligible lengths in increasing order.
fn keep_breakpoint(lengths: &mut Vec<f64>, length: f64, limit: usize) {
    if let Err(i) = lengths.binary_search_by(|x| x.total_cmp(&length)) {
        if i < limit {
            if lengths.len() == limit {
                lengths.pop();
            }
            lengths.insert(i, length);
        }
    }
}

#[cfg(test)]
mod breakpoint_tests {
    use super::keep_breakpoint;

    #[test]
    fn keeps_only_the_first_eleven_distinct_breakpoints() {
        let mut lengths = Vec::new();
        for i in (1..=20).rev().chain(1..=20) {
            keep_breakpoint(&mut lengths, f64::from(i) / 32.0, 11);
            assert!(lengths.len() <= 11);
        }
        assert_eq!(
            lengths,
            (1..=11).map(|i| f64::from(i) / 32.0).collect::<Vec<_>>()
        );
    }
}

/// The last whole-domain evaluation of a solve invocation (spec/methods.md
/// §15.10, D245): the unknowns and parameters it was made at, and what it
/// gave, `G`, the frozen observeds or both.
#[derive(Clone, Default)]
struct LastEval {
    z: Vec<f64>,
    /// The parameters' version ([`Evals::version`]).
    version: u64,
    /// `G`, when `has_g`; `vals` may hold it instead.
    g: Vec<f64>,
    has_g: bool,
    vals: Option<Values>,
}

impl LastEval {
    fn g(&self) -> Option<&[f64]> {
        let of_vals = || self.vals.as_ref()?.g();
        self.has_g.then_some(&self.g[..]).or_else(of_vals)
    }

    fn keep_g(&mut self, g: Option<&[f64]>) {
        self.has_g = g.is_some();
        refill(&mut self.g, g.into_iter().flatten().copied());
    }
}

/// The frozen observeds of one evaluation, shared by all that hold them: a
/// holder that writes some of them (an evaluation at cells) takes its own
/// first, so no write reaches another holder. The lists go back to the
/// node's spare ones when the last holder lets go.
#[derive(Clone, Default)]
struct Values {
    /// `None` for no observeds.
    at: Option<Arc<Lists>>,
    home: Option<Arc<SpareLists>>,
}

/// What one evaluation gives.
#[derive(Default)]
struct Lists {
    observeds: Vec<Vec<f64>>,
    /// `G`, when `gives_g`.
    g: Vec<f64>,
    gives_g: bool,
}

type SpareLists = Spare<Arc<Lists>>;

impl Values {
    /// Values in spare lists of `home`, which `fill` gives their contents.
    fn filled<E>(
        home: Option<&Arc<SpareLists>>,
        fill: impl FnOnce(&mut Lists) -> Result<(), E>,
    ) -> Result<Self, E> {
        let mut out = Values {
            at: None,
            home: home.cloned(),
        };
        let lists = out.own();
        lists.gives_g = false;
        fill(lists)?;
        Ok(out)
    }

    /// The lists, in spare ones whose contents are unspecified unless this
    /// is their only holder.
    fn own(&mut self) -> &mut Lists {
        if self.at.as_mut().and_then(Arc::get_mut).is_none() {
            self.at = Some(self.home.as_ref().map(|h| h.take()).unwrap_or_default());
        }
        let lists = self.at.as_mut().and_then(Arc::get_mut);
        lists.expect("no one else holds spare lists")
    }

    /// The values to write on: a copy of its own when another holds them.
    fn writable(&mut self) -> &mut Vec<Vec<f64>> {
        if self.at.as_mut().and_then(Arc::get_mut).is_some() {
            return &mut self.own().observeds;
        }
        let shared = self.clone();
        let lists = self.own();
        lists.gives_g = false;
        lists.observeds.clone_from(&shared);
        &mut lists.observeds
    }

    /// `G`, when the evaluation gave it.
    fn g(&self) -> Option<&[f64]> {
        let lists = self.at.as_ref().filter(|l| l.gives_g)?;
        Some(&lists.g)
    }
}

#[cfg(test)]
impl From<Vec<Vec<f64>>> for Values {
    fn from(observeds: Vec<Vec<f64>>) -> Self {
        let lists = Lists {
            observeds,
            ..Lists::default()
        };
        Values {
            at: Some(Arc::new(lists)),
            home: None,
        }
    }
}

impl std::ops::Deref for Values {
    type Target = Vec<Vec<f64>>;
    fn deref(&self) -> &Vec<Vec<f64>> {
        static NONE: Vec<Vec<f64>> = Vec::new();
        self.at.as_ref().map_or(&NONE, |lists| &lists.observeds)
    }
}

impl Drop for Values {
    fn drop(&mut self) {
        if let (Some(mut lists), Some(home)) = (self.at.take(), self.home.take()) {
            if Arc::get_mut(&mut lists).is_some() {
                home.give(lists);
            }
        }
    }
}

/// A solve invocation's whole-domain evaluations of `G` and of the frozen
/// observeds (spec/methods.md §15.10, D245): an evaluation at the unknowns
/// and parameters of the last one takes its values, and the frozen residual
/// document gives both when it gives the residual.
#[derive(Default, Clone)]
struct Evals {
    last: Option<LastEval>,
    /// A former `last`, whose memory the next takes.
    former: Option<LastEval>,
    /// The memory of an attempt's iterate, of `G` at the solution and of the
    /// `last_pass` observeds.
    z: Vec<f64>,
    g: Vec<f64>,
    last_pass: Vec<Vec<f64>>,
    /// Counts the changes `recover` made to the invocation's parameters
    /// (§15.7), which nothing else changes while it runs: an evaluation is
    /// at the current parameters exactly when it was made at this version.
    version: u64,
    /// The elements the frozen observeds are held at, in a group.
    held: Option<Arc<HeldElements>>,
    /// The node's spare lists, for the values of an evaluation.
    spare: Option<Arc<SpareLists>>,
    slice_buckets: Option<Arc<SliceBuckets>>,
    slice_sums: Vec<(f64, f64)>,
    stage: Stage,
}

/// Where a solve whose first attempt's passes another makes
/// ([`start_solve`]) stands. A copy of the evaluations has none.
#[derive(Default)]
struct Stage {
    /// Stop at the attempt's first evaluation after the start's.
    pause: bool,
    paused: Option<RelaxJob>,
    made: Option<(Lent<Box<RelaxRun>>, RelaxEnd)>,
}

impl Clone for Stage {
    fn clone(&self) -> Self {
        Stage::default()
    }
}

/// A solve up to the passes of its first attempt, `job`, which
/// [`relax_lanes`] makes with those of other solves.
pub(crate) struct SolvePause {
    evals: Lent<Evals>,
    bounds: Lent<BoxScale>,
    /// Its invariant observeds' values, evaluated once for the invocation.
    invariants: Option<crate::planned::InvariantScope>,
    job: RelaxJob,
}

/// A solve another call has begun ([`start_solve`]).
// Moved a few times in a solve, where a box is an allocation in each.
#[allow(clippy::large_enum_variant)]
pub(crate) enum SolveStart {
    Paused(SolvePause),
    /// It took no pass, or cannot hand its passes over, and ran to its end.
    Ended(Result<Lent<SolveOutcome>, Error>),
}

impl SolveStart {
    pub(crate) fn job(&mut self) -> Option<&mut RelaxJob> {
        match self {
            Self::Paused(p) => Some(&mut p.job),
            Self::Ended(_) => None,
        }
    }
}

impl Refilled for Evals {
    fn let_go(&mut self) {
        self.forget();
        self.version = 0;
        (self.held, self.spare, self.slice_buckets) = (None, None, None);
        self.stage = Stage::default();
    }
}

impl Evals {
    /// Forgets the last evaluation.
    fn forget(&mut self) {
        if let Some(mut last) = self.last.take() {
            last.vals = None;
            self.former = Some(last);
        }
    }

    fn rel_met(
        &mut self,
        entries: Option<&SolveEntries>,
        m: &SolveMethod,
        o: &[f64],
        prev: &[f64],
    ) -> bool {
        if let (Some(held), Some(observed), Some(norm)) = (&self.held, m.rel_change, m.rel_norm) {
            let slices = self.slice_buckets.get_or_insert_with(|| match entries {
                Some(entries) => entries.group_slices(held, observed, norm),
                None => Arc::new(SliceBuckets::new(&held.elements[observed], norm)),
            });
            slices.rel_met(o, prev, m.rel_tol, &mut self.slice_sums)
        } else {
            rel_met(o, prev, m.rel_tol, m.rel_norm)
        }
    }

    /// `recover` changed the parameters.
    fn parameters_changed(&mut self) {
        self.version += 1;
    }

    fn profile_frozen_eval(&self, counter: crate::profile::Counter, z: &[f64]) {
        if crate::profile::enabled() && !self.has_vals(z) {
            crate::profile::solve_count(counter, 1);
        }
    }

    /// The last evaluation, when it was at `z` and the current parameters.
    fn at(&mut self, z: &[f64]) -> Option<&mut LastEval> {
        let version = self.version;
        self.last
            .as_mut()
            .filter(|e| e.version == version && same_bits(&e.z, z))
    }

    fn has_vals(&self, z: &[f64]) -> bool {
        self.last
            .as_ref()
            .is_some_and(|e| e.vals.is_some() && e.version == self.version && same_bits(&e.z, z))
    }

    /// Records what an evaluation at `z` and the current parameters gave,
    /// beside what the last evaluation gave there.
    fn keep(&mut self, z: &[f64], g: Option<&[f64]>, vals: Option<Values>) {
        match self.at(z) {
            Some(e) => {
                if !e.has_g {
                    e.keep_g(g);
                }
                if e.vals.is_none() {
                    e.vals = vals;
                }
            }
            None => {
                let mut e = (self.last.take().or_else(|| self.former.take())).unwrap_or_default();
                refill(&mut e.z, z.iter().copied());
                (e.version, e.vals) = (self.version, vals);
                e.keep_g(g);
                self.last = Some(e);
            }
        }
    }

    /// `G(z)`, into `out`.
    fn g_into<T: Scalar>(
        &mut self,
        r: &SolveResidual<'_, T>,
        z: &[f64],
        p: &[f64],
        out: &mut Vec<f64>,
    ) {
        if let Some(e) = self.at(z) {
            if let Some(g) = e.g() {
                return refill(out, g.iter().copied());
            }
        }
        r.g_into(z, p, out);
        self.keep(z, Some(out), None);
    }

    /// The frozen observeds at `z`, with `G` when the frozen residual
    /// document gives it in the same evaluation.
    fn vals<T: Scalar>(
        &mut self,
        r: &SolveResidual<'_, T>,
        f: &dyn FrozenEval,
        z: &[f64],
        p: &[f64],
    ) -> Result<Values, String> {
        if let Some(v) = self.at(z).and_then(|e| e.vals.clone()) {
            return Ok(v);
        }
        let (v, g) = if let Some(held) = &self.held {
            let residual = one_document(r, f).then_some(r.dofs);
            let v = Values::filled(self.spare.as_ref(), |v| {
                let (vals, g) = (&mut v.observeds, &mut v.g);
                v.gives_g = r.read_state(z, |x| {
                    f.values_held_into(held, x, residual, p, r.t, vals, g)
                })?;
                Ok::<_, String>(())
            })?;
            (v, None)
        } else {
            let (vals, g) = if one_document(r, f) {
                f.values_with_residual(&r.state_f64(z), p, r.t, r.dofs)?
            } else {
                (f.values(&r.state_f64(z), p, r.t)?, None)
            };
            let v = Values::filled(self.spare.as_ref(), |v| {
                v.observeds.clone_from(&vals);
                Ok::<_, String>(())
            })?;
            (v, g)
        };
        self.keep(z, g.as_deref(), Some(v.clone()));
        Ok(v)
    }

    /// The frozen observeds at `z`, and `G` there into `g`: one evaluation of
    /// the frozen residual document when it gives the residual, else one of
    /// each document.
    fn both<T: Scalar>(
        &mut self,
        r: &SolveResidual<'_, T>,
        f: &dyn FrozenEval,
        z: &[f64],
        p: &[f64],
        g: &mut Vec<f64>,
    ) -> Result<Values, String> {
        let v = self.vals(r, f, z, p)?;
        self.g_into(r, z, p, g);
        Ok(v)
    }
}

/// Whether the frozen residual document gives `G` as the residual operator
/// does (D245): it gives the residual, the state is f64 (the frozen
/// documents read the f64 state), and one operator is evaluated over the
/// whole domain on this thread.
fn one_document<T: Scalar>(r: &SolveResidual<'_, T>, f: &dyn FrozenEval) -> bool {
    f.gives_residual() && T::NAME == "f64" && r.team.is_none() && r.ops.len() == 1
}

fn mid(l: f64, x: f64, h: f64) -> f64 {
    x.max(l).min(h)
}

fn projected<'a>(z: &'a [f64], l: &'a [f64], h: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
    z.iter()
        .zip(l.iter().zip(h))
        .map(|(&x, (&a, &b))| mid(a, x, b))
}

/// The residual of the bounded problem at `z`, whose `G` is `g`, one value
/// per unknown.
fn reformed<'a>(
    z: &'a [f64],
    g: impl Fn(usize) -> f64 + 'a,
    l: &'a [f64],
    h: &'a [f64],
) -> impl Iterator<Item = f64> + 'a {
    (0..z.len()).map(move |i| {
        let g = g(i);
        // min/max can hide a NaN rate by clamping it to a bound.
        if g.is_nan() {
            f64::INFINITY
        } else {
            z[i] - mid(l[i], z[i] + g, h[i])
        }
    })
}

fn reform(z: &[f64], g: &[f64], l: &[f64], h: &[f64]) -> Vec<f64> {
    reformed(z, |i| g[i], l, h).collect()
}

fn ninf(v: &[f64]) -> f64 {
    largest(v.iter().copied())
}

/// The largest magnitude in `v`.
fn largest(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(0.0f64, |m, x| m.max(x.abs()))
}

/// The blocks of a solve's linear systems (spec/methods.md §15.3): with a
/// block linsolve the plan's blocks, else one block of every unknown;
/// `of[i]` is the block and place of position `i`.
struct Blocks<'a> {
    blocks: std::borrow::Cow<'a, [Vec<usize>]>,
    of: std::borrow::Cow<'a, [(usize, usize)]>,
    /// The unknown variable of each position (a relax method's observeds
    /// are named per unknown).
    names: &'a [String],
    /// Each position's element of its unknown variable (column-major), and
    /// each unknown variable's element count: a relax observed over the
    /// whole variable is read at the element, also when the solve is
    /// restricted to a subcycle's group (D196).
    elems: std::borrow::Cow<'a, [usize]>,
    sizes: std::borrow::Cow<'a, BTreeMap<String, usize>>,
    /// A relax node's evaluation at cells (D190).
    cells: Option<&'a dyn RelaxCells>,
    /// The cell of each block, when the blocks are the plan's `cell_block`
    /// blocks and the operator evaluates at their cells (D256).
    block_cells: Option<&'a BlockCells>,
    independent: bool,
}

impl<'a> Blocks<'a> {
    /// The blocks of the method `m`; with the node's `entries`, they are
    /// built once.
    fn new<T: Scalar>(
        info: &'a AlgebraicInfo,
        m: &SolveMethod,
        ops: &[Arc<dyn Operator<T>>],
        entries: Option<&'a SolveEntries>,
    ) -> Result<Blocks<'a>, Error> {
        use std::borrow::Cow;
        let Some(e) = entries else {
            return Blocks::build(info, m, ops);
        };
        let Some(rx) = m.relax.as_ref() else {
            return Blocks::direct(info, m, ops, e);
        };
        if e.relax_blocks.get().is_none() {
            let b = Blocks::build(info, m, ops)?;
            let _ = e.relax_blocks.set(RelaxBlocks {
                options: Arc::clone(rx),
                blocks: b.blocks.into_owned().into(),
                of: b.of.into_owned(),
                elems: b.elems.into_owned(),
                sizes: b.sizes.into_owned(),
            });
        }
        match e.relax_blocks.get() {
            Some(k) if Arc::ptr_eq(&k.options, rx) || k.options.group_dims == rx.group_dims => {
                Ok(Blocks {
                    blocks: Cow::Borrowed(&k.blocks),
                    of: Cow::Borrowed(&k.of),
                    names: &info.names,
                    elems: Cow::Borrowed(&k.elems),
                    sizes: Cow::Borrowed(&k.sizes),
                    cells: Blocks::relax_cells(info, m),
                    block_cells: None,
                    independent: false,
                })
            }
            _ => Blocks::build(info, m, ops),
        }
    }

    /// The blocks of a method that is no `relax`, kept in `e`.
    fn direct<T: Scalar>(
        info: &'a AlgebraicInfo,
        m: &SolveMethod,
        ops: &[Arc<dyn Operator<T>>],
        e: &'a SolveEntries,
    ) -> Result<Blocks<'a>, Error> {
        use std::borrow::Cow;
        let options = (m.block, m.per_block);
        if e.direct_blocks.get().is_none() {
            let b = Blocks::build(info, m, ops)?;
            let one = match b.blocks {
                Cow::Borrowed(_) => None,
                Cow::Owned(all) => all.try_into().ok(),
            };
            let _ = e.direct_blocks.set(DirectBlocks {
                options,
                one,
                of: b.of.into_owned(),
                elems: b.elems.into_owned(),
                sizes: b.sizes.into_owned(),
                independent: b.independent,
            });
        }
        let kept = e.direct_blocks.get().filter(|k| k.options == options);
        let Some(k) = kept else {
            return Blocks::build(info, m, ops);
        };
        let plans = || {
            info.blocks
                .as_deref()
                .expect("the blocks it was built from")
        };
        Ok(Blocks {
            blocks: Cow::Borrowed(k.one.as_ref().map_or_else(plans, |one| &one[..])),
            of: Cow::Borrowed(&k.of),
            names: &info.names,
            elems: Cow::Borrowed(&k.elems),
            sizes: Cow::Borrowed(&k.sizes),
            cells: None,
            block_cells: Blocks::block_cells(info, m),
            independent: k.independent,
        })
    }

    /// The cells of the plan's blocks, when the linear solves of `m` are by
    /// those blocks and the operator evaluates at their cells.
    fn block_cells(info: &'a AlgebraicInfo, m: &SolveMethod) -> Option<&'a BlockCells> {
        info.block_cells.as_ref().filter(|c| {
            c.evaluable
                && m.kind != MethodKind::Relax
                && m.block
                && info
                    .blocks
                    .as_ref()
                    .is_some_and(|b| b.len() == c.cells.len())
        })
    }

    /// The node's evaluation at cells, when `m` is a relax method it serves.
    fn relax_cells(info: &'a AlgebraicInfo, m: &SolveMethod) -> Option<&'a dyn RelaxCells> {
        (info.relax_cells.as_ref())
            .filter(|c| m.kind == MethodKind::Relax && c.0.cell_of().len() == info.dofs.len())
            .map(|c| c.0.as_ref())
    }

    fn build<T: Scalar>(
        info: &'a AlgebraicInfo,
        m: &SolveMethod,
        ops: &[Arc<dyn Operator<T>>],
    ) -> Result<Blocks<'a>, Error> {
        let nz = info.dofs.len();
        let groups = m.relax.as_ref().filter(|r| !r.group_dims.is_empty());
        let blocks: std::borrow::Cow<'a, [Vec<usize>]> = if let Some(r) = groups {
            // relax with group (D174): the groups of the named index sets.
            std::borrow::Cow::Owned(relax_groups(info, &r.group_dims)?)
        } else if m.kind == MethodKind::Relax {
            // relax stops block by block (§15.9): the plan's blocks, else
            // one block of every unknown.
            match &info.blocks {
                Some(b) => std::borrow::Cow::Borrowed(b.as_slice()),
                None => std::borrow::Cow::Owned(vec![(0..nz).collect()]),
            }
        } else if m.block {
            match &info.blocks {
                Some(b) => std::borrow::Cow::Borrowed(b.as_slice()),
                None => {
                    return Err(Error::Unimplemented(
                        "solve: a block linsolve, but the operator's plan entry gives no block structure (spec/plan.md §5.4)".into(),
                    ))
                }
            }
        } else {
            std::borrow::Cow::Owned(vec![(0..nz).collect()])
        };
        let mut of = vec![(usize::MAX, 0); nz];
        for (k, b) in blocks.iter().enumerate() {
            for (i, &q) in b.iter().enumerate() {
                of[q] = (k, i);
            }
        }
        if of.iter().any(|x| x.0 == usize::MAX) {
            return Err(Error::Config(
                "solve: the plan's blocks do not cover every unknown".into(),
            ));
        }
        let cells = Blocks::relax_cells(info, m);
        let block_cells = Blocks::block_cells(info, m);
        let independent = if let [op] = ops {
            m.per_block
                && m.block
                && blocks.len() > 1
                && match &info.block_cells {
                    Some(c) => op.residual_is_cell_local(&c.sets),
                    None => crate::planned::diagonal_block_axes(info)
                        .is_some_and(|axes| op.residual_is_cell_local(&axes)),
                }
        } else {
            false
        };
        Ok(Blocks {
            blocks,
            of: of.into(),
            names: &info.names,
            elems: info.elems().into(),
            sizes: std::borrow::Cow::Owned(unknown_sizes(info)),
            cells,
            block_cells,
            independent,
        })
    }
}

enum BlockJacobian<'a> {
    Entries(&'a [((usize, usize), f64)]),
    Chord(&'a [EntryList]),
}

impl<'a> From<&'a [((usize, usize), f64)]> for BlockJacobian<'a> {
    fn from(a: &'a [((usize, usize), f64)]) -> Self {
        Self::Entries(a)
    }
}

/// The matrix `σI − A` with the rows `held` replaced by the identity's, one
/// column-major dense matrix per block.
fn block_matrices(
    a: BlockJacobian<'_>,
    sigma: &[f64],
    held: &[bool],
    bl: &Blocks<'_>,
    on: Option<&[bool]>,
) -> Result<Vec<Vec<f64>>, Error> {
    let mut ms = Vec::new();
    block_matrices_into(a, sigma, held, bl, on, &mut ms)?;
    Ok(ms)
}

/// [`block_matrices`] into the first of `ms`, one per block; that of a block
/// that is not `on` is empty.
fn block_matrices_into(
    a: BlockJacobian<'_>,
    sigma: &[f64],
    held: &[bool],
    bl: &Blocks<'_>,
    on: Option<&[bool]>,
    ms: &mut Vec<Vec<f64>>,
) -> Result<(), Error> {
    let is_on = |k: usize| on.is_none_or(|o| o[k]);
    if ms.len() < bl.blocks.len() {
        ms.resize_with(bl.blocks.len(), Vec::new);
    }
    for (k, (p, mm)) in bl.blocks.iter().zip(ms.iter_mut()).enumerate() {
        mm.clear();
        if is_on(k) {
            mm.resize(p.len() * p.len(), 0.0);
        }
    }
    let mut add = |r: usize, c: usize, v: f64| {
        let ((kr, ir), (kc, ic)) = (bl.of[r], bl.of[c]);
        if kr != kc {
            return Err(Error::Config(format!(
                "solve: the Jacobian couples unknowns {r} and {c} of two blocks of the plan's block structure"
            )));
        }
        if is_on(kr) {
            let n = bl.blocks[kr].len();
            ms[kr][ic * n + ir] -= v;
        }
        Ok(())
    };
    match a {
        BlockJacobian::Entries(a) => {
            for &((r, c), v) in a {
                add(r, c, v)?;
            }
        }
        BlockJacobian::Chord(blocks) => {
            for (k, entries) in blocks.iter().enumerate() {
                if is_on(k) {
                    for &((r, c), v) in entries {
                        add(r, c, v)?;
                    }
                }
            }
        }
    }
    for (k, (blk, mm)) in bl.blocks.iter().zip(ms.iter_mut()).enumerate() {
        if !is_on(k) {
            continue;
        }
        let n = blk.len();
        for (i, &q) in blk.iter().enumerate() {
            mm[i * n + i] += sig(sigma, q);
            if held[q] {
                for c in 0..n {
                    mm[c * n + i] = 0.0;
                }
                mm[i * n + i] = 1.0;
            }
        }
    }
    Ok(())
}

/// Solves `(σI − A) x = b` with the rows `held` replaced by the identity's,
/// one LU per block (partial pivoting), retrying singular blocks with their
/// fallback shift when supplied; `None` when a block remains singular.
/// Records any fallback shift used in `sigma`.
/// Shifted block solves can take a zero step on a block with an exactly zero RHS.
#[allow(clippy::too_many_arguments)]
fn linsolve<'a>(
    a: impl Into<BlockJacobian<'a>>,
    sigma: &mut [f64],
    held: &[bool],
    b: &[f64],
    bl: &Blocks<'_>,
    skip_zero_rhs: bool,
    fallback: &[f64],
    limit: &[f64],
    on: Option<&[bool]>,
) -> Result<Option<Vec<f64>>, Error> {
    let (mut work, mut x) = (LinearWork::default(), Vec::new());
    let (work, out) = (&mut work, &mut x);
    let solved = linsolve_into(
        a,
        sigma,
        held,
        b,
        bl,
        skip_zero_rhs,
        fallback,
        limit,
        on,
        work,
        out,
    )?;
    Ok(solved.then_some(x))
}

/// What a linear solve of blocks works in: a matrix per block, and a block's
/// factors and right-hand side.
#[derive(Default)]
struct LinearWork {
    ms: Vec<Vec<f64>>,
    lu: Option<DenseLu<f64>>,
    xb: Vec<f64>,
}

/// [`linsolve`] into `x`, and whether it solved.
#[allow(clippy::too_many_arguments)]
fn linsolve_into<'a>(
    a: impl Into<BlockJacobian<'a>>,
    sigma: &mut [f64],
    held: &[bool],
    b: &[f64],
    bl: &Blocks<'_>,
    skip_zero_rhs: bool,
    fallback: &[f64],
    limit: &[f64],
    on: Option<&[bool]>,
    work: &mut LinearWork,
    x: &mut Vec<f64>,
) -> Result<bool, Error> {
    let LinearWork { ms, lu, xb } = work;
    block_matrices_into(a.into(), sigma, held, bl, on, ms)?;
    x.clear();
    x.resize(b.len(), 0.0);
    for (k, (blk, mm)) in bl.blocks.iter().zip(ms).enumerate() {
        // D256: a block that has converged takes no step.
        if on.is_some_and(|o| !o[k]) {
            continue;
        }
        if skip_zero_rhs && blk.iter().all(|&q| b[q] == 0.0) {
            continue;
        }
        let n = blk.len();
        let lu = lu.get_or_insert_with(|| DenseLu::new(n));
        lu.reset(n);
        crate::profile::solve_count(crate::profile::Counter::Factorizations, 1);
        if !lu.factor(mm) {
            // A zero step triggers the flow fallback for the whole group.
            if !limit.is_empty() && mm.iter().all(|v| v.is_finite()) {
                if limit.len() == 1 && limit[0] > 0.0 {
                    x.fill(0.0);
                    return Ok(true);
                }
                if limit.len() > 1 && limit[k] > 0.0 {
                    continue;
                }
            }
            let shift = fallback.get(k).copied().unwrap_or(0.0);
            if shift == 0.0 {
                return Ok(false);
            }
            for (i, &q) in blk.iter().enumerate() {
                sigma[q] = shift;
                if !held[q] {
                    mm[i * n + i] += shift;
                }
            }
            crate::profile::solve_count(crate::profile::Counter::Factorizations, 1);
            if !lu.factor(mm) {
                return Ok(false);
            }
        }
        refill(xb, blk.iter().map(|&q| b[q]));
        lu.solve(xb);
        for (&q, &v) in blk.iter().zip(&*xb) {
            x[q] = v;
        }
    }
    Ok(true)
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// For Krylov iteration, substitute the exact held steps into the free rows
/// and solve for a correction that is zero on the held rows. Keeping the
/// identity rows while removing their columns from the free rows also
/// decouples the held components in the preconditioner.
fn held_krylov_rhs(a: &mut EntryList, held: &[bool], b: &[f64]) -> Option<Vec<f64>> {
    if !held.iter().any(|&is_held| is_held) {
        return None;
    }
    let mut rhs = b.to_vec();
    a.retain(|&((r, c), v)| {
        if held[r] {
            false
        } else if held[c] {
            // D = -A on a free row, so b - D * s_held adds this entry.
            rhs[r] += v * b[c];
            false
        } else {
            true
        }
    });
    for (x, &is_held) in rhs.iter_mut().zip(held) {
        if is_held {
            *x = 0.0;
        }
    }
    Some(rhs)
}

/// The inexact Newton–Krylov step of spec/methods.md §15.3 (D126): GMRES on
/// `D P⁻¹ y = b`, `s = P⁻¹ y`, with `D = −A` and the rows `held` the
/// identity's; right-preconditioned, unrestarted, at most N iterations, zero
/// initial guess, modified Gram–Schmidt with Givens rotations, stopping at
/// `‖D s − b‖₂ ≤ tolerance`. `P` is the per-cell block LU with a block
/// linsolve, else the diagonal of `D`. `None` when `P` is singular.
fn krylov_step(
    a: &[((usize, usize), f64)],
    held: &[bool],
    b: &[f64],
    bl: &Blocks<'_>,
    m: &SolveMethod,
    tolerance: f64,
) -> Result<Option<Vec<f64>>, Error> {
    let n = b.len();
    let dv = |v: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for &((r, c), x) in a {
            out[r] -= x * v[c];
        }
        for i in 0..n {
            if held[i] {
                out[i] = v[i];
            }
        }
        out
    };
    let lus: Option<Vec<DenseLu<f64>>> = if m.block {
        let ms = block_matrices(a.into(), &[0.0], held, bl, None)?;
        let mut lus = Vec::new();
        for (blk, mm) in bl.blocks.iter().zip(&ms) {
            let mut lu = DenseLu::<f64>::new(blk.len());
            crate::profile::solve_count(crate::profile::Counter::Factorizations, 1);
            if !lu.factor(mm) {
                return Ok(None);
            }
            lus.push(lu);
        }
        Some(lus)
    } else {
        None
    };
    // Jacobi: the diagonal of D, −A_ii (1 on a held row; a zero taken as 1).
    let mut d = vec![0.0; n];
    for &((r, c), x) in a {
        if r == c {
            d[r] -= x;
        }
    }
    for i in 0..n {
        if held[i] || d[i] == 0.0 {
            d[i] = 1.0;
        }
    }
    let prec = |v: &[f64]| -> Vec<f64> {
        match &lus {
            Some(lus) => {
                let mut out = vec![0.0; n];
                for (blk, lu) in bl.blocks.iter().zip(lus) {
                    let mut xb: Vec<f64> = blk.iter().map(|&q| v[q]).collect();
                    lu.solve(&mut xb);
                    for (&q, x) in blk.iter().zip(xb) {
                        out[q] = x;
                    }
                }
                out
            }
            None => v.iter().zip(&d).map(|(x, y)| x / y).collect(),
        }
    };
    let beta = norm2(b);
    if beta == 0.0 || beta <= tolerance {
        return Ok(Some(vec![0.0; n]));
    }
    let mut vs: Vec<Vec<f64>> = vec![b.iter().map(|x| x / beta).collect()];
    let mut zs: Vec<Vec<f64>> = Vec::new();
    let mut h = vec![vec![0.0; n]; n + 1];
    let (mut cs, mut sn) = (vec![0.0; n], vec![0.0; n]);
    let mut g = vec![0.0; n + 1];
    g[0] = beta;
    let mut k = 0;
    for j in 0..n {
        let z = prec(&vs[j]);
        let mut w = dv(&z);
        zs.push(z);
        for i in 0..=j {
            h[i][j] = w.iter().zip(&vs[i]).map(|(x, y)| x * y).sum();
            let hij = h[i][j];
            w.iter_mut().zip(&vs[i]).for_each(|(x, y)| *x -= hij * y);
        }
        let hnext = norm2(&w);
        h[j + 1][j] = hnext;
        for i in 0..j {
            let t = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
            h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
            h[i][j] = t;
        }
        let dj = h[j][j].hypot(h[j + 1][j]);
        (cs[j], sn[j]) = if dj == 0.0 {
            (1.0, 0.0)
        } else {
            (h[j][j] / dj, h[j + 1][j] / dj)
        };
        h[j][j] = dj;
        h[j + 1][j] = 0.0;
        g[j + 1] = -sn[j] * g[j];
        g[j] *= cs[j];
        k = j + 1;
        if g[j + 1].abs() <= tolerance || hnext == 0.0 {
            break;
        }
        vs.push(w.iter().map(|x| x / hnext).collect());
    }
    let mut y = vec![0.0; k];
    for i in (0..k).rev() {
        let mut acc = g[i];
        for c in (i + 1)..k {
            acc -= h[i][c] * y[c];
        }
        y[i] = if h[i][i] == 0.0 { 0.0 } else { acc / h[i][i] };
    }
    let mut s = vec![0.0; n];
    for (yi, z) in y.iter().zip(&zs) {
        s.iter_mut().zip(z).for_each(|(x, zz)| *x += yi * zz);
    }
    Ok(Some(s))
}

/// Eisenstat–Walker choice 2 (spec/methods.md §15.3, D126): the forcing
/// term from the last two residual 2-norms and the previous term.
fn forcing(nr: f64, prev: Option<(f64, f64)>) -> f64 {
    let Some((nr_prev, eta_prev)) = prev else {
        return 0.5;
    };
    let mut eta = 0.9 * (nr / nr_prev).powi(2);
    let s = 0.9 * eta_prev * eta_prev;
    if s > 0.1 {
        eta = eta.max(s);
    }
    eta.min(0.9)
}

/// The frozen documents a picard method or `converged.rel_change` needs
/// (spec/plan.md §6.5).
fn frozen_of<'a>(
    info: &'a AlgebraicInfo,
    m: &SolveMethod,
) -> Result<Option<&'a dyn FrozenEval>, Error> {
    if m.kind != MethodKind::Picard && m.kind != MethodKind::Relax && m.rel_change.is_none() {
        return Ok(None);
    }
    let Some(Frozen(f)) = &info.frozen else {
        return Err(Error::Config(
            "solve: a picard or relax method or converged.rel_change needs the operator's frozen documents (spec/plan.md §6.5), which the plan does not have".into(),
        ));
    };
    if m.kind == MethodKind::Picard && !f.has_jacobian() {
        return Err(Error::Config(
            "solve: a picard method needs the operator's frozen Jacobian document (spec/plan.md §6.5), which the plan does not have".into(),
        ));
    }
    Ok(Some(f.as_ref()))
}

/// `converged.rel_change` (§15.2): `‖O_k − O_{k-1}‖ ≤ tol ‖O_k‖`, the
/// 2-norm over O's elements, or under an `l1_by` norm `(stride, count)`
/// (D137) the 2-norm over the slices of each slice's 1-norm.
fn rel_met(o: &[f64], prev: &[f64], tol: f64, norm: Option<(usize, usize)>) -> bool {
    let Some((stride, count)) = norm else {
        let d: f64 = o.iter().zip(prev).map(|(a, b)| (a - b) * (a - b)).sum();
        let n: f64 = o.iter().map(|a| a * a).sum();
        return d.sqrt() <= tol * n.sqrt();
    };
    let mut d = vec![0.0; count];
    let mut a = vec![0.0; count];
    for (i, (x, y)) in o.iter().zip(prev).enumerate() {
        let b = (i / stride) % count;
        d[b] += (x - y).abs();
        a[b] += x.abs();
    }
    let n2 = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    n2(&d) <= tol * n2(&a)
}

/// A grouped `l1_by` norm's bucket per held element, numbered in global
/// slice order with empty slices omitted.
struct SliceBuckets {
    indices: Vec<usize>,
    count: usize,
}

impl SliceBuckets {
    fn new(elements: &[usize], (stride, count): (usize, usize)) -> Self {
        const SMALL_GROUP: usize = 32;
        let positions = elements
            .iter()
            .enumerate()
            .map(|(position, &e)| ((e / stride) % count, position));
        // Bound the comparison sort and keep tiny groups' scratch on the stack.
        let mut small = [(0, 0); SMALL_GROUP];
        let mut large;
        let by_slice: &[(usize, usize)] = if elements.len() <= SMALL_GROUP {
            let small = &mut small[..elements.len()];
            for (entry, pair) in small.iter_mut().zip(positions) {
                *entry = pair;
            }
            small.sort_unstable_by_key(|&(slice, _)| slice);
            small
        } else {
            large = positions.collect::<Vec<_>>();
            if !large.is_sorted_by_key(|&(slice, _)| slice) {
                Self::radix_sort(&mut large);
            }
            &large
        };
        let mut indices = vec![0; by_slice.len()];
        let mut previous = None;
        let mut occupied = 0;
        for &(slice, position) in by_slice {
            if previous != Some(slice) {
                occupied += 1;
                previous = Some(slice);
            }
            indices[position] = occupied - 1;
        }
        Self {
            indices,
            count: occupied,
        }
    }

    /// Stable counting passes starting with the low byte sort sparse slice
    /// IDs in linear time with a fixed-size count table.
    fn radix_sort(by_slice: &mut Vec<(usize, usize)>) {
        const RADIX: usize = 256;
        let max_slice = by_slice.iter().map(|&(slice, _)| slice).max().unwrap();
        let bits = usize::BITS - max_slice.leading_zeros();
        let mut scratch = vec![(0, 0); by_slice.len()];
        for shift in (0..bits).step_by(8) {
            let digit = |slice| (slice >> shift) & (RADIX - 1);
            let mut offsets = [0; RADIX];
            for &(slice, _) in by_slice.iter() {
                offsets[digit(slice)] += 1;
            }
            let mut start = 0;
            for offset in &mut offsets {
                let len = *offset;
                *offset = start;
                start += len;
            }
            for &entry in by_slice.iter() {
                let offset = &mut offsets[digit(entry.0)];
                scratch[*offset] = entry;
                *offset += 1;
            }
            std::mem::swap(by_slice, &mut scratch);
        }
    }

    fn rel_met(&self, o: &[f64], prev: &[f64], tol: f64, sums: &mut Vec<(f64, f64)>) -> bool {
        sums.resize(self.count, (0.0, 0.0));
        sums.fill((0.0, 0.0));
        for (&i, (x, y)) in self.indices.iter().zip(o.iter().zip(prev)) {
            let (d, a) = &mut sums[i];
            *d += (x - y).abs();
            *a += x.abs();
        }
        let d = sums.iter().map(|(d, _)| d * d).sum::<f64>().sqrt();
        let a = sums.iter().map(|(_, a)| a * a).sum::<f64>().sqrt();
        d <= tol * a
    }
}

/// The least contraction of `‖R‖∞` per iteration for which `newton.chord`
/// keeps its Jacobian (D220).
const CHORD_RATE: f64 = 0.5;

/// The step control of `ptc.step_limit` (§15.4, D313): per group, the share
/// of its box a step may move an unknown. Every rule is a comparison and a
/// choice over arrays of fixed size.
struct StepLimit<'a> {
    share: Vec<f64>,
    /// Per DOF, its group and the width of its box, infinite where the box
    /// is empty or not finite (such an unknown sets no limit).
    grp: &'a [usize],
    width: Vec<f64>,
    sigma: Vec<f64>,
    along: Vec<f64>,
    long: Vec<f64>,
}

impl<'a> StepLimit<'a> {
    fn new(limit: f64, grp: &'a [usize], groups: usize, l: &[f64], h: &[f64]) -> Self {
        let width = l.iter().zip(h).map(|(l, h)| {
            let w = h - l;
            if w > 0.0 {
                w
            } else {
                f64::INFINITY
            }
        });
        StepLimit {
            share: vec![limit; groups],
            grp,
            width: width.collect(),
            sigma: vec![0.0; groups],
            along: vec![0.0; groups],
            long: vec![1.0; groups],
        }
    }

    /// Per group, the inverse pseudo-time step with which the flow alone
    /// (`s = G/σ`) moves the unknown it moves farthest by its group's share;
    /// 0 for a group whose free unknowns have no finite box or no rate.
    fn sigma(&mut self, g: &[f64], held: &[bool]) -> &[f64] {
        self.sigma.fill(0.0);
        for (i, &q) in self.grp.iter().enumerate() {
            if !held[i] {
                self.sigma[q] = self.sigma[q].max(g[i].abs() / (self.share[q] * self.width[i]));
            }
        }
        &self.sigma
    }

    /// Replace a step that runs against the residual by the flow's own, then
    /// shorten each group's step to its share of the box.
    fn limit(&mut self, s: &mut [f64], g: &[f64], d: &[f64], held: &[bool]) {
        self.along.fill(0.0);
        for (i, &q) in self.grp.iter().enumerate() {
            self.along[q] += s[i] * g[i] / d[i];
        }
        self.long.fill(1.0);
        for (i, &q) in self.grp.iter().enumerate() {
            if self.sigma[q] > 0.0 && self.along[q] <= 0.0 {
                s[i] = if held[i] { 0.0 } else { g[i] / self.sigma[q] };
            }
            self.long[q] = self.long[q].max(s[i].abs() / (self.share[q] * self.width[i]));
        }
        for (x, &q) in s.iter_mut().zip(self.grp) {
            *x /= self.long[q];
        }
    }

    /// Halve the share of each group whose residual at the new iterate points
    /// back along the step it took.
    fn turn(&mut self, z: &[f64], znew: &[f64], gnew: &[f64], d: &[f64]) {
        self.along.fill(0.0);
        for (i, &q) in self.grp.iter().enumerate() {
            self.along[q] += (znew[i] - z[i]) * gnew[i] / d[i];
        }
        for (share, &along) in self.share.iter_mut().zip(&self.along) {
            if along < 0.0 {
                *share *= 0.5;
            }
        }
    }
}

/// What an attempt does with the Jacobians kept over a subcycle's
/// invocation (`newton.chord: "subcycle"`, D310), by the solve node's id.
#[derive(Clone, Copy)]
enum HeldChord<'a> {
    /// Nothing.
    No,
    /// Starts with them, and keeps those it forms.
    Start(&'a str),
    /// Forms its own at its first iteration, and keeps them.
    Fresh(&'a str),
}

impl<'a> HeldChord<'a> {
    fn node(self) -> Option<&'a str> {
        match self {
            HeldChord::No => None,
            HeldChord::Start(id) | HeldChord::Fresh(id) => Some(id),
        }
    }
}

#[test]
fn step_limit_singular_scalar_uses_flow_only_in_its_group() {
    // G = 1 + 2z at zero gives σ = 2, exactly the Jacobian.
    let bl = Blocks {
        blocks: vec![vec![0], vec![1]].into(),
        of: vec![(0, 0), (1, 0)].into(),
        names: &[],
        elems: vec![].into(),
        sizes: std::borrow::Cow::Owned(BTreeMap::new()),
        cells: None,
        block_cells: None,
        independent: true,
    };
    let a = [((0, 0), 2.0), ((1, 1), -2.0)];
    let mut c = StepLimit::new(0.5, &[0, 1], 2, &[0.0; 2], &[1.0; 2]);
    let g = [1.0; 2];
    let held = [false; 2];
    let limit = c.sigma(&g, &held);
    let mut s = linsolve(
        &a[..],
        &mut limit.to_vec(),
        &held,
        &g,
        &bl,
        false,
        &[],
        limit,
        None,
    )
    .unwrap()
    .unwrap();
    c.limit(&mut s, &g, &[1.0; 2], &held);
    assert_eq!(s, [0.5, 0.25]);
}

#[test]
fn step_limit_caps_coupled_motion_at_zero_rate() {
    let mut c = StepLimit::new(0.1, &[0, 0], 1, &[0.0; 2], &[1.0, f64::INFINITY]);
    let g = [0.0, 1.0];
    let held = [false; 2];
    assert_eq!(c.sigma(&g, &held), &[0.0]);
    // Ordinary shifted step for G = (y - x + 0.5, 1 - y) at (0.5, 0).
    let mut s = [0.25, 0.5];
    c.limit(&mut s, &g, &[1.0; 2], &held);
    assert_eq!(s, [0.1, 0.2]);
}

/// What an attempt of Newton's method or of pseudo-time works in. An attempt
/// fills each again before it reads it; the names are those of its text.
#[derive(Default)]
struct NewtonWork {
    /// The iterate, its scaled `G` and its residual; `next` holds the three
    /// of the step being made.
    z: Vec<f64>,
    g: Vec<f64>,
    rr: Vec<f64>,
    next: [Vec<f64>; 3],
    /// Each unknown's step group, and per group its pseudo-time step,
    /// whether it iterates and whether it forms a Jacobian next.
    grp: Vec<usize>,
    delta: Vec<f64>,
    on: Vec<bool>,
    fresh_b: Vec<bool>,
    /// The unscaled `G` at the iterate, and of an evaluation.
    graw: Vec<f64>,
    raw: Vec<f64>,
    /// Per block, the Jacobian a chord keeps.
    kept_blocks: Vec<EntryList>,
    /// The cells of an evaluation at some blocks.
    cells: ScopeCells,
    /// Per block, its rows of a Jacobian formed for the subcycle's chord.
    rows: Vec<EntryList>,
    /// The linear system: the rows held, the right-hand side, the shifts,
    /// and its solutions without and with the deferred shift.
    fixed: Vec<bool>,
    b: Vec<f64>,
    sigma: Vec<f64>,
    fallback: Vec<f64>,
    s: Vec<f64>,
    shifted: Vec<f64>,
    linear: LinearWork,
    /// The line search: each group's length, the retained trial's iterate
    /// and its unscaled and scaled `G`, the merit at the iterate, a trial's
    /// iterate, `G`, residual and merit, and the groups decided, asked and
    /// taken from a trial.
    alpha: Vec<f64>,
    seen: [Vec<f64>; 3],
    phi: Vec<f64>,
    zt: Vec<f64>,
    gt: Vec<f64>,
    rt: Vec<f64>,
    pt: Vec<f64>,
    done: Vec<bool>,
    asked: Vec<bool>,
    taken: Vec<bool>,
    breaks: Vec<Vec<f64>>,
    /// Residual norms by group, now and before the step.
    norms: Vec<f64>,
    before: Vec<f64>,
}

impl Refilled for Box<NewtonWork> {}

/// The cells of evaluations at some blocks, as a scope holds them: one list
/// for each length met, filled again once no scope has it.
#[derive(Default)]
struct ScopeCells {
    flat: Vec<i32>,
    shared: Vec<Arc<[i32]>>,
}

impl ScopeCells {
    fn of(&mut self, cells: impl Iterator<Item = i32>) -> Arc<[i32]> {
        refill(&mut self.flat, cells);
        let flat = &self.flat[..];
        let at = self.shared.iter().position(|c| c.len() == flat.len());
        let at = at.unwrap_or_else(|| {
            self.shared.push(Arc::from(flat));
            self.shared.len() - 1
        });
        let kept = &mut self.shared[at];
        if kept[..] != *flat {
            match Arc::get_mut(kept) {
                Some(own) => own.copy_from_slice(flat),
                None => *kept = Arc::from(flat),
            }
        }
        Arc::clone(kept)
    }
}

/// Puts a step that was found into `s`, and says whether one was.
fn taken_into(s: &mut Vec<f64>, step: Option<Vec<f64>>) -> bool {
    step.map(|found| *s = found).is_some()
}

/// One attempt from `z0` with under-relaxation `omega` (§15.2–§15.5). With
/// `converged.rel_change` it converges when every criterion given is met;
/// the change is measured from the previous iterate, so the starting
/// iterate cannot meet it.
#[allow(clippy::too_many_arguments)]
fn attempt<T: Scalar>(
    r: &SolveResidual<'_, T>,
    entries: Option<&SolveEntries>,
    fz: Option<&dyn FrozenEval>,
    bl: &Blocks<'_>,
    z0: &[f64],
    p: &[f64],
    m: &SolveMethod,
    l: &[f64],
    h: &[f64],
    omega: f64,
    d: &[f64],
    frelax: &[(usize, f64)],
    last_pass: &mut Vec<Vec<f64>>,
    ev: &mut Evals,
    held_chord: HeldChord<'_>,
) -> Result<(Vec<f64>, bool, usize), Error> {
    let fail = |e: String| Error::Run(format!("solve: the frozen documents: {e}"));
    // An attempt that goes on with its passes made was counted at its start.
    if ev.stage.made.is_none() {
        crate::profile::solve_count(crate::profile::Counter::Attempts, 1);
    }
    if m.kind == MethodKind::Relax {
        return relax_attempt(r, entries, fz, bl, z0, p, m, l, h, last_pass, ev);
    }
    // The iteration works on the scaled residual D·G (§15.1, D125); the
    // convergence test on the unscaled one. An evaluation at the iterate of
    // the last one takes its values (D245).
    let gs = |ev: &mut Evals, z: &[f64], p: &[f64], out: &mut Vec<f64>| {
        ev.g_into(r, z, p, out);
        for (a, b) in out.iter_mut().zip(d) {
            *a *= b;
        }
    };
    let conv = |z: &[f64], g: &[f64]| -> f64 { largest(reformed(z, |i| g[i] / d[i], l, h)) };
    let mut work = Lent::of(entries.map(|e| &e.newton));
    let NewtonWork {
        z,
        g,
        rr,
        next,
        grp,
        delta,
        on,
        fresh_b,
        graw,
        raw,
        kept_blocks,
        cells,
        rows,
        fixed,
        b,
        sigma,
        fallback,
        s,
        shifted,
        linear,
        alpha,
        seen,
        phi,
        zt,
        gt,
        rt,
        pt,
        done,
        asked,
        taken,
        breaks,
        norms,
        before,
    } = &mut **work;
    // The iterate for the caller, in exchange for the memory it gave back.
    let handed = |ev: &mut Evals, z: &mut Vec<f64>| std::mem::replace(z, std::mem::take(&mut ev.z));
    let at_bound = |i: usize, z: &[f64], g: &[f64]| {
        let trial = z[i] + g[i];
        trial <= l[i] || trial >= h[i]
    };
    let held = ev.held.clone();
    let active = if held.is_none() {
        fz.zip(m.rel_change)
            .and_then(|(f, i)| f.convergence_elements(i))
    } else {
        None
    };
    let observed = |ev: &mut Evals, z: &[f64]| -> Result<Vec<f64>, Error> {
        let (Some(f), Some(i)) = (fz, m.rel_change) else {
            return Ok(vec![]);
        };
        let mut values = ev.vals(r, f, z, p).map_err(fail)?[i].clone();
        if ev.held.is_some() {
            // The group's elements already.
            return Ok(values);
        }
        if let Some(active) = &active {
            // Keep the array indexing used by the l1_by norm.
            for (x, &in_group) in values.iter_mut().zip(active) {
                if !in_group {
                    *x = 0.0;
                }
            }
        }
        Ok(values)
    };
    let nz = z0.len();
    refill(z, projected(z0, l, h));
    gs(ev, z, p, g);
    refill(rr, reformed(z, |i| g[i], l, h));
    let mut n = ninf(rr);
    if !n.is_finite() {
        return Ok((handed(ev, z), false, 0));
    }
    if m.rel_change.is_none() && conv(z, g) <= m.tol {
        return Ok((handed(ev, z), true, 0));
    }
    if fz.is_some() && m.rel_change.is_some() {
        ev.profile_frozen_eval(crate::profile::Counter::StartEvaluations, z);
    }
    let mut o = observed(ev, z)?;
    // The step's groups (D172): the linsolve's blocks under `step_scope`
    // `block`, else one group of every unknown.
    refill(grp, bl.of.iter().map(|x| if m.per_block { x.0 } else { 0 }));
    let grp = &*grp;
    let ng = if m.per_block { bl.blocks.len() } else { 1 };
    let gmax = |v: &mut dyn Iterator<Item = f64>, out: &mut Vec<f64>| {
        refill(out, (0..ng).map(|_| 0.0));
        for (i, x) in v.enumerate() {
            out[grp[i]] = out[grp[i]].max(x.abs());
        }
    };
    refill(delta, (0..ng).map(|_| m.dt0));
    let mut ew: Option<(f64, f64)> = None;
    // D220: under `newton.chord`, the Jacobian (scaled) the last formed,
    // and whether the next iteration forms a new one.
    let chord = m.chord && m.kind == MethodKind::Newton;
    let mut kept: Option<FormedEntries> = None;
    let mut fresh = true;
    // D256: under `step_scope` `block` each block converges on its own: it
    // stops when its own residual norm meets the test, keeps its iterate,
    // and takes no further Jacobian, linear solve or evaluation. `on` is the
    // mask of the blocks still iterating, over every block; under `chord`
    // each block decides on its own when to form a new Jacobian. A block's
    // residual must read only its own block, including in branch conditions,
    // so its iterates are those it takes solved alone.
    let blockwise = m.converges_per_block() && ng > 1 && bl.independent;
    let gconv = |z: &[f64], g: &[f64], out: &mut Vec<f64>| {
        gmax(&mut reformed(z, |i| g[i] / d[i], l, h), out);
    };
    refill(on, (0..ng).map(|_| true));
    refill(fresh_b, (0..ng).map(|_| true));
    let mut limiter = m
        .step_limit
        .filter(|_| m.kind == MethodKind::Ptc)
        .map(|c| StepLimit::new(c, grp, ng, l, h));
    if blockwise && chord {
        if kept_blocks.len() < ng {
            kept_blocks.resize_with(ng, EntryList::new);
        }
        kept_blocks.iter_mut().for_each(Vec::clear);
    }
    // The unscaled G beside `g`, block by block (blockwise only).
    if blockwise {
        gconv(z, g, norms);
        for (o, &cb) in on.iter_mut().zip(&*norms) {
            *o = cb > m.tol;
        }
        ev.g_into(r, z, p, graw);
    }
    // D310: the Jacobians the subcycle holds, scaled by this solve's `d`.
    let node = held_chord.node().filter(|_| chord);
    if let (true, HeldChord::Start(id)) = (chord, held_chord) {
        let scaled = |&((r, c), v): &((usize, usize), f64)| ((r, c), v * d[r]);
        crate::kept_chord::held(id, ng, |b, rows| {
            if !blockwise {
                kept = Some(FormedEntries::listed(entries, rows.iter().map(scaled)));
                fresh = false;
            } else if on[b] {
                refill(&mut kept_blocks[b], rows.iter().map(scaled));
                fresh_b[b] = false;
            }
        });
    }
    // The evaluations at the cells of the blocks `mask` selects, when the
    // blocks have cells the operator evaluates at and some block is left
    // out: a scope of those cells (crate::planned::CellScope), else none,
    // and the evaluation is the node's whole one. Every value at a listed
    // cell is the whole evaluation's, bit for bit, so a backend that
    // evaluates every block and keeps the selected ones gives the same
    // iterates.
    let scope = |mask: &dyn Fn(usize) -> bool,
                 cells: &mut ScopeCells|
     -> Option<crate::planned::CellScope> {
        let bc = bl.block_cells.filter(|_| blockwise)?;
        if r.team.is_some()
            || crate::lanes::node_stopped().is_some()
            || crate::lanes::in_round()
            || (0..ng).all(mask)
        {
            return None;
        }
        let of_blocks = (0..ng).filter(|&b| mask(b));
        let flat = cells.of(of_blocks.flat_map(|b| bc.cells[b].iter().copied()));
        Some(crate::planned::CellScope::enter(Arc::clone(&bc.sets), flat))
    };
    // The unscaled G at `zz` on the blocks `mask` selects; its other
    // entries are unspecified. An evaluation at some cells is not kept
    // (§15.10).
    let g_at = |ev: &mut Evals,
                zz: &[f64],
                mask: &dyn Fn(usize) -> bool,
                cells: &mut ScopeCells,
                out: &mut Vec<f64>| match scope(mask, cells) {
        Some(sc) => {
            r.g_into(zz, p, out);
            drop(sc);
        }
        None => ev.g_into(r, zz, p, out),
    };
    if m.kind != MethodKind::Ptc {
        count(0);
    }
    // underrelax_frozen (D139): the relaxed frozen observeds Ō_{k−1}.
    let picard_cells = held
        .as_deref()
        .filter(|_| m.kind == MethodKind::Picard && fz.is_some_and(FrozenEval::jacobian_at_cells));
    let mut obar: Option<Vec<Vec<f64>>> = None;
    for k in 1..=m.maxiter {
        crate::profile::solve_count(crate::profile::Counter::Iterations, 1);
        if blockwise && crate::profile::enabled() {
            let iterating = on.iter().filter(|&&x| x).count();
            crate::profile::solve_count(crate::profile::Counter::BlocksIterated, iterating as u64);
        }
        let trial = |i: usize, step: f64| {
            if on[grp[i]] {
                mid(l[i], z[i] + step, h[i])
            } else {
                z[i]
            }
        };
        // With relaxed frozen observeds, the picard step solves the frozen
        // system at Ō_k = ω O(z_k) + (1 − ω) Ō_{k−1} (Ō_1 = O(z_1)): its
        // Jacobian at Ō_k, and the residual at Ō_k, G + (J(Ō_k) − J(O)) z,
        // which is exact when the residual is affine in the unknowns with
        // the frozen observeds held, as a picard iteration presumes.
        let mut shift: Option<Vec<f64>> = None;
        let mut a = match (m.kind, fz) {
            (MethodKind::Picard, Some(f)) => {
                let evaluate = |at: FrozenJacobian<'_>| {
                    let mut a = FormedEntries::empty(entries);
                    f.jacobian_into(at, p, r.t, &mut a.of)?;
                    Ok::<_, String>(a)
                };
                let mut form =
                    |values: &[Vec<f64>], jac: &JacobianAt| -> Result<FormedEntries, String> {
                        if frelax.is_empty() {
                            crate::profile::solve_count(crate::profile::Counter::Jacobians, 1);
                            return jac(values);
                        }
                        let mut ob = values.to_vec();
                        if let Some(prev) = &obar {
                            for &(i, w) in frelax {
                                for (e, (a, b)) in values[i].iter().zip(&prev[i]).enumerate() {
                                    ob[i][e] = w * a + (1.0 - w) * b;
                                }
                            }
                        }
                        let jo = jac(values)?;
                        let jb = jac(&ob)?;
                        crate::profile::solve_count(crate::profile::Counter::Jacobians, 2);
                        let mut sh = vec![0.0; nz];
                        for &((row, col), v) in jb.iter() {
                            sh[row] += v * z[col];
                        }
                        for &((row, col), v) in jo.iter() {
                            sh[row] -= v * z[col];
                        }
                        shift = Some(sh);
                        obar = Some(ob);
                        Ok(jb)
                    };
                if let Some(held) = picard_cells {
                    r.read_state(z, |x| {
                        let values = Values::filled(entries.map(|e| &e.values), |v| {
                            let (vals, g) = (&mut v.observeds, &mut v.g);
                            (f.values_held_into(held, x, None, p, r.t, vals, g)).map(drop)
                        })?;
                        form(&values, &|o| evaluate(FrozenJacobian::Held(x, held, o)))
                    })
                } else {
                    let x = r.state_f64(z);
                    if frelax.is_empty() {
                        crate::profile::solve_count(crate::profile::Counter::Jacobians, 1);
                        evaluate(FrozenJacobian::Full(&x, None))
                    } else {
                        form(&f.values(&x, p, r.t).map_err(fail)?, &|o| {
                            evaluate(FrozenJacobian::Full(&x, Some(o)))
                        })
                    }
                }
                .map_err(fail)?
            }
            _ if blockwise => {
                // D256: the Jacobian at the blocks still iterating that
                // form one (under `chord`, those whose own test asks for
                // it); every other block keeps its entries, which no step
                // reads once it has converged.
                let need = |b: usize| on[b] && (!chord || fresh_b[b]);
                if (0..ng).any(need) {
                    crate::profile::solve_count(crate::profile::Counter::Jacobians, 1);
                    if m.kind != MethodKind::Ptc {
                        count(2);
                    }
                    let sc = scope(&need, cells);
                    let mut formed = r.gz_with_entries(z, p, entries);
                    drop(sc);
                    formed.retain(|&((row, _), _)| need(grp[row]));
                    if let Some(id) = node {
                        if rows.len() < ng {
                            rows.resize_with(ng, EntryList::new);
                        }
                        rows.iter_mut().for_each(Vec::clear);
                        for &(rc, v) in formed.iter() {
                            rows[grp[rc.0]].push((rc, v));
                        }
                        for b in (0..ng).filter(|&b| need(b)) {
                            crate::kept_chord::formed(id, ng, b, &rows[b]);
                        }
                    }
                    for ((row, _), v) in formed.iter_mut() {
                        *v *= d[*row];
                    }
                    if chord {
                        for (b, entries) in kept_blocks.iter_mut().enumerate() {
                            if need(b) {
                                entries.clear();
                            }
                        }
                        for &(rc, v) in formed.iter() {
                            kept_blocks[grp[rc.0]].push((rc, v));
                        }
                        FormedEntries::empty(None)
                    } else {
                        // Direct Newton and PTC use this evaluation once.
                        formed
                    }
                } else {
                    FormedEntries::empty(None)
                }
            }
            _ if chord && !fresh => kept.as_ref().expect("a formed Jacobian").copy(entries),
            _ => {
                crate::profile::solve_count(crate::profile::Counter::Jacobians, 1);
                r.gz_with_entries(z, p, entries)
            }
        };
        if m.kind != MethodKind::Ptc {
            count(1);
        }
        if !blockwise && (!chord || fresh) {
            if m.kind != MethodKind::Ptc {
                count(2);
            }
            if let Some(id) = node {
                crate::kept_chord::formed(id, ng, 0, &a);
            }
            for ((row, _), v) in a.iter_mut() {
                *v *= d[*row];
            }
            if chord {
                kept = Some(a.copy(entries));
            }
        }
        // The residual the step solves: G, or G at the relaxed frozen
        // observeds (scaled as G is).
        let of_shift: (Vec<f64>, Vec<f64>);
        let (gk, rk) = match &shift {
            None => (&g[..], &rr[..]),
            Some(sh) => {
                let gt: Vec<f64> = (0..nz).map(|i| g[i] + d[i] * sh[i]).collect();
                let rt = reform(z, &gt, l, h);
                of_shift = (gt, rt);
                (&of_shift.0[..], &of_shift.1[..])
            }
        };
        let held = &mut *fixed;
        let direct_jacobian = |a| {
            if blockwise && chord {
                BlockJacobian::Chord(&kept_blocks[..ng])
            } else {
                BlockJacobian::Entries(a)
            }
        };
        match m.kind {
            MethodKind::Ptc => {
                // (δ⁻¹I − G_z) s = G; a component held at a bound by an
                // outward rate does not move (§15.4).
                let outward =
                    |i: usize| (z[i] <= l[i] && g[i] <= 0.0) || (z[i] >= h[i] && g[i] >= 0.0);
                refill(held, (0..nz).map(outward));
                refill(b, (0..nz).map(|i| if held[i] { 0.0 } else { g[i] }));
                // D313: under `step_limit` a group with a finite box takes
                // its σ from the limit, not from δ.
                let limit = limiter.as_mut().map_or(&[][..], |c| c.sigma(g, held));
                let inverse = |q: usize| match limit.get(q) {
                    Some(&v) if v > 0.0 => v,
                    _ => 1.0 / delta[q],
                };
                let shifts = if m.per_block { &grp[..] } else { &[0] };
                refill(sigma, shifts.iter().map(|&q| inverse(q)));
                let mask = blockwise.then_some(&on[..]);
                let solved = match &m.gmres {
                    Some(o) => taken_into(s, gmres(&a, sigma, held, b, o, o.rtol, b)),
                    None => linsolve_into(
                        direct_jacobian(&a),
                        sigma,
                        held,
                        b,
                        bl,
                        false,
                        &[],
                        limit,
                        mask,
                        linear,
                        s,
                    )?,
                };
                if !solved {
                    return Ok((handed(ev, z), false, k));
                }
                // A step that is not finite (a NaN or infinite Jacobian entry)
                // fails the attempt (§15.7).
                if !s.iter().all(|x| x.is_finite()) {
                    return Ok((handed(ev, z), false, k));
                }
                // A held component takes s_i = 0 exactly (D225): the pivoted,
                // row-scaled LU leaves a roundoff step on its identity row.
                for (x, &hi) in s.iter_mut().zip(&*held) {
                    if hi {
                        *x = 0.0;
                    }
                }
                if let Some(c) = &mut limiter {
                    c.limit(s, g, d, held);
                }
                let [znew, gnew, rnew] = &mut *next;
                refill(znew, (0..nz).map(|i| trial(i, omega * s[i])));
                if blockwise {
                    // D256: the blocks still iterating; the others keep
                    // their iterate and their values.
                    g_at(ev, znew, &|b| on[b], cells, raw);
                    gnew.clone_from(g);
                    for i in 0..nz {
                        if on[grp[i]] {
                            graw[i] = raw[i];
                            gnew[i] = raw[i] * d[i];
                        }
                    }
                } else {
                    gs(ev, znew, p, gnew);
                }
                refill(rnew, reformed(znew, |i| gnew[i], l, h));
                let nnew = ninf(rnew);
                if !nnew.is_finite() {
                    return Ok((handed(ev, z), false, k));
                }
                if let Some(c) = &mut limiter {
                    c.turn(z, znew, gnew, d);
                }
                // Each group's step grows with its own residual (D172).
                gmax(&mut rr.iter().copied(), before);
                gmax(&mut rnew.iter().copied(), norms);
                let (go, gn) = (&*before, &*norms);
                for k in 0..ng {
                    if !on[k] {
                        continue;
                    }
                    // Keep the shift for a zero-residual block while other blocks iterate.
                    if m.per_block && m.growth.is_infinite() && gn[k] == 0.0 {
                        continue;
                    }
                    delta[k] *= if gn[k] == 0.0 {
                        m.growth
                    } else {
                        m.growth.min(go[k] / gn[k])
                    };
                    // D234: the step never falls below `dt_min`, so a
                    // pseudo-time flow keeps moving where the residual
                    // stalls on a plateau.
                    delta[k] = delta[k].max(m.dt_min);
                }
                for (old, new) in [(&mut *z, znew), (&mut *g, gnew), (&mut *rr, rnew)] {
                    std::mem::swap(old, new);
                }
            }
            MethodKind::Newton | MethodKind::Picard | MethodKind::Relax => {
                // The generalized Jacobian of R (§15.3); relax returned
                // above.
                refill(held, (0..nz).map(|i| at_bound(i, z, gk)));
                refill(b, rk.iter().map(|x| -x));
                // D235: (D + σ I) s = −R on the free rows, σ tied to the
                // residual; 0 without `newton.shift`.
                match m.shift {
                    Some(c) => shift_sigma(c, rk, l, h, bl, m.gmres.is_none(), sigma, fallback),
                    None => {
                        refill(sigma, [0.0]);
                        fallback.clear();
                    }
                }
                let eta = if m.inexact {
                    // Newton–Krylov with Eisenstat–Walker forcing (§15.3, D126).
                    let nr = norm2(rk);
                    let eta = forcing(nr, ew);
                    ew = Some((nr, eta));
                    Some(eta)
                } else {
                    m.gmres.as_ref().map(|o| o.rtol)
                };
                let skip_zero_rhs = m.block && m.shift.is_some();
                let mask = blockwise.then_some(&on[..]);
                let solved = if let Some(eta) = eta {
                    let of_held = held_krylov_rhs(&mut a, held, b);
                    let rhs = of_held.as_deref().unwrap_or(b);
                    if !rhs.iter().all(|x| x.is_finite()) {
                        return Ok((handed(ev, z), false, k));
                    }
                    let step = match &m.gmres {
                        Some(o) => gmres(&a, sigma, held, rhs, o, eta, b),
                        None => krylov_step(&a, held, rhs, bl, m, eta * norm2(b))?,
                    };
                    taken_into(s, step)
                } else {
                    linsolve_into(
                        direct_jacobian(&a),
                        sigma,
                        held,
                        b,
                        bl,
                        skip_zero_rhs,
                        fallback,
                        &[],
                        mask,
                        linear,
                        s,
                    )?
                };
                if !solved {
                    return Ok((handed(ev, z), false, k));
                }
                if !s.iter().all(|x| x.is_finite()) {
                    return Ok((handed(ev, z), false, k));
                }
                // A held row is the identity's: s_i = -R_i exactly (D225).
                let prepare = |s: &mut [f64]| {
                    for (i, x) in s.iter_mut().enumerate() {
                        if on[grp[i]] {
                            *x = if held[i] { b[i] } else { *x } * omega;
                        }
                    }
                };
                prepare(s);
                // Each group's step length (D172): the first of 1, 1/2, …,
                // 2^-10 that decreases its own merit, else the first of the
                // step's breakpoints that does (D271), else 2^-10.
                refill(alpha, (0..ng).map(|_| 1.0));
                // D256: per element, the retained trial's iterate and its
                // unscaled and scaled G.
                let [seen_z, seen_raw, seen_g] = &mut *seen;
                if blockwise {
                    refill(seen_z, (0..nz).map(|_| f64::NAN));
                    refill(seen_raw, (0..nz).map(|_| 0.0));
                    refill(seen_g, (0..nz).map(|_| 0.0));
                }
                let mut minimum_eval = None;
                if m.backtracking {
                    let half_sq = |v: &[f64], out: &mut Vec<f64>| {
                        refill(out, (0..ng).map(|_| 0.0));
                        for (i, x) in v.iter().enumerate() {
                            out[grp[i]] += x * x;
                        }
                        out.iter_mut().for_each(|x| *x *= 0.5);
                    };
                    half_sq(rr, phi);
                    // Only independent blocks can keep their residuals from
                    // different trials. Keep the original ladder's residual
                    // until a later trial is accepted.
                    let mut evaluate_trial =
                        |ev: &mut Evals,
                         zt: &[f64],
                         deciding: &[bool],
                         done: &mut [bool],
                         alpha: &mut [f64],
                         length: &dyn Fn(usize) -> f64,
                         original: bool| {
                            let mut remember = |i: usize, raw: f64, scaled: f64| {
                                seen_z[i] = zt[i];
                                seen_raw[i] = raw;
                                seen_g[i] = scaled;
                            };
                            if blockwise {
                                g_at(ev, zt, &|b| deciding[b], cells, raw);
                                gt.clone_from(g);
                                for i in 0..nz {
                                    if deciding[grp[i]] {
                                        gt[i] = raw[i] * d[i];
                                        if original {
                                            remember(i, raw[i], gt[i]);
                                        }
                                    }
                                }
                            } else {
                                // Save the original minimum only when a later
                                // trial would replace it in the whole-domain cache.
                                if !original && minimum_eval.is_none() && ev.at(zt).is_none() {
                                    minimum_eval = ev.last.take();
                                }
                                gs(ev, zt, p, gt);
                            }
                            refill(rt, reformed(zt, |i| gt[i], l, h));
                            half_sq(rt, pt);
                            for k in 0..ng {
                                if !deciding[k] {
                                    continue;
                                }
                                let a = length(k);
                                if pt[k] <= (1.0 - 1e-4 * a) * phi[k] {
                                    alpha[k] = a;
                                    done[k] = true;
                                    if blockwise && !original {
                                        for &i in &bl.blocks[k] {
                                            remember(i, raw[i], gt[i]);
                                        }
                                    }
                                }
                            }
                        };
                    // D256: a block that has converged takes no trial.
                    refill(done, on.iter().map(|&o| !o));
                    let mut has_shifted = false;
                    const TRIALS: usize = 11;
                    for j in 0..2 * TRIALS {
                        if j == TRIALS {
                            let mut retry = false;
                            for (k, &shift) in fallback.iter().enumerate() {
                                let blk = &bl.blocks[k];
                                let group = if m.per_block { k } else { 0 };
                                if shift != 0.0 && sigma[blk[0]] == 0.0 && !done[group] {
                                    for &q in blk {
                                        sigma[q] = shift;
                                    }
                                    retry = true;
                                }
                            }
                            if !retry {
                                break;
                            }
                            has_shifted = linsolve_into(
                                direct_jacobian(&a),
                                sigma,
                                held,
                                b,
                                bl,
                                skip_zero_rhs,
                                &[],
                                &[],
                                mask,
                                linear,
                                shifted,
                            )? && shifted.iter().all(|x| x.is_finite());
                            if !has_shifted {
                                break;
                            }
                            prepare(shifted);
                            for i in 0..nz {
                                if done[grp[i]] {
                                    shifted[i] = s[i];
                                }
                            }
                        }
                        let step = if has_shifted { &*shifted } else { &*s };
                        let aj = 2f64.powi(-((j % TRIALS) as i32));
                        let at = |i: usize| {
                            let ai = if done[grp[i]] { alpha[grp[i]] } else { aj };
                            trial(i, ai * step[i])
                        };
                        refill(zt, (0..nz).map(at));
                        refill(asked, done.iter().map(|&x| !x));
                        evaluate_trial(ev, zt, asked, done, alpha, &|_| aj, j < TRIALS);
                        if done.iter().all(|&x| x) {
                            break;
                        }
                    }
                    if has_shifted {
                        for i in 0..nz {
                            if done[grp[i]] {
                                s[i] = shifted[i];
                            }
                        }
                    }
                    // D271: a group the ladder left undecided tries the
                    // breakpoints of its projected path Π(z + α s): the
                    // lengths α in (2^-10, 1) at which a free unknown
                    // reaches its bound along s, nearest first, at most
                    // TRIALS of them, each by the ladder's test. The path's
                    // merit has a kink at each and can fall there although
                    // its slope at 0 is flat (a valley whose root is on a
                    // face). A group the ladder decided takes no trial, so
                    // its iterates are unchanged.
                    if done.contains(&false) {
                        let smallest = 2f64.powi(-((TRIALS - 1) as i32));
                        if breaks.len() < ng {
                            breaks.resize_with(ng, Vec::new);
                        }
                        breaks.iter_mut().for_each(Vec::clear);
                        for i in 0..nz {
                            if done[grp[i]] || held[i] || s[i] == 0.0 {
                                continue;
                            }
                            let t = if s[i] > 0.0 {
                                (h[i] - z[i]) / s[i]
                            } else {
                                (l[i] - z[i]) / s[i]
                            };
                            if t > smallest && t < 1.0 {
                                keep_breakpoint(&mut breaks[grp[i]], t, TRIALS);
                            }
                        }
                        for j in 0..TRIALS {
                            refill(asked, (0..ng).map(|k| !done[k] && j < breaks[k].len()));
                            if !asked.contains(&true) {
                                break;
                            }
                            let at = |i: usize| {
                                let k = grp[i];
                                let ai = if done[k] {
                                    alpha[k]
                                } else if asked[k] {
                                    breaks[k][j]
                                } else {
                                    0.0
                                };
                                trial(i, ai * s[i])
                            };
                            refill(zt, (0..nz).map(at));
                            evaluate_trial(ev, zt, asked, done, alpha, &|k| breaks[k][j], false);
                        }
                        for k in 0..ng {
                            if !done[k] {
                                alpha[k] = smallest;
                            }
                        }
                    }
                }
                let stepped = (0..nz).map(|i| trial(i, alpha[grp[i]] * s[i]));
                refill(&mut next[0], stepped);
                std::mem::swap(z, &mut next[0]);
                if let Some(mut saved) = minimum_eval {
                    if same_bits(&saved.z, z) && ev.at(z).is_none() {
                        ev.forget();
                        ev.last = Some(saved);
                    } else {
                        saved.vals = None;
                        ev.former = Some(saved);
                    }
                }
                if blockwise {
                    gmax(&mut rr.iter().copied(), before);
                    // D256: reuse each block's retained G when the trial
                    // was at the new iterate (D245). Evaluate the others
                    // together.
                    let at_trial = |b: usize| {
                        let same = |&i: &usize| seen_z[i].to_bits() == z[i].to_bits();
                        on[b] && bl.blocks[b].iter().all(same)
                    };
                    refill(taken, (0..ng).map(at_trial));
                    let left = &mut *asked;
                    refill(left, (0..ng).map(|b| on[b] && !taken[b]));
                    if left.contains(&true) {
                        g_at(ev, z, &|b| left[b], cells, raw);
                    }
                    for i in 0..nz {
                        let b = grp[i];
                        if taken[b] {
                            graw[i] = seen_raw[i];
                            g[i] = seen_g[i];
                        } else if left[b] {
                            graw[i] = raw[i];
                            g[i] = raw[i] * d[i];
                        }
                    }
                } else {
                    // D245: at the last trial's iterate, that trial's G.
                    gs(ev, z, p, g);
                }
                refill(rr, reformed(z, |i| g[i], l, h));
                let n_prev = n;
                n = ninf(rr);
                if !n.is_finite() {
                    return Ok((handed(ev, z), false, k));
                }
                // Changing the held rows changes the free-row submatrix,
                // which can be singular with the cached Jacobian.
                if blockwise {
                    // D256: each block's own step length, contraction and
                    // held rows.
                    gmax(&mut rr.iter().copied(), norms);
                    let (nb, nb_prev, moved) = (&*norms, &*before, &mut *taken);
                    refill(moved, (0..ng).map(|_| false));
                    for (i, &was_held) in held.iter().enumerate() {
                        if was_held != at_bound(i, z, g) {
                            moved[grp[i]] = true;
                        }
                    }
                    for b in 0..ng {
                        fresh_b[b] = chord
                            && on[b]
                            && (alpha[b] != 1.0 || nb[b] > CHORD_RATE * nb_prev[b] || moved[b]);
                    }
                } else {
                    let contracted = n <= CHORD_RATE * n_prev;
                    fresh = chord
                        && (alpha.iter().any(|&x| x != 1.0)
                            || !contracted
                            || held
                                .iter()
                                .enumerate()
                                .any(|(i, &was_held)| was_held != at_bound(i, z, g)));
                }
            }
        }
        if blockwise {
            // D256: each block's own test; the attempt converges when every
            // block has.
            gconv(z, g, norms);
            for (b, (o, &cb)) in on.iter_mut().zip(&*norms).enumerate() {
                if *o && cb <= m.tol {
                    *o = false;
                    if chord {
                        kept_blocks[b].clear();
                    }
                }
            }
            if on.iter().all(|&x| !x) {
                // §15.10: G at the solution is each block's last evaluation.
                ev.keep(z, Some(graw), None);
                return Ok((handed(ev, z), true, k));
            }
        } else if m.rel_change.is_none() {
            if conv(z, g) <= m.tol {
                return Ok((handed(ev, z), true, k));
            }
        } else {
            let onew = observed(ev, z)?;
            let met = conv(z, g) <= m.tol && ev.rel_met(entries, m, &onew, &o);
            o = onew;
            if met {
                return Ok((handed(ev, z), true, k));
            }
        }
    }
    Ok((handed(ev, z), false, m.maxiter))
}

/// Each unknown variable's element count, from its extents.
fn unknown_sizes(info: &AlgebraicInfo) -> BTreeMap<String, usize> {
    info.extents
        .iter()
        .map(|(z, e)| (z.clone(), e.iter().product()))
        .collect()
}

#[cfg(test)]
thread_local! {
    pub(crate) static RELAX_SLOT_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Per DOF, the frozen observed and element a `relax` part names for its
/// unknown (§15.9), `None` where the part names none. An observed of the
/// unknown's shape is read at the DOF's element of its variable.
fn relax_slots(
    bl: &Blocks<'_>,
    names: &[String],
    part: &BTreeMap<String, String>,
    sizes: &[usize],
    held: Option<&HeldElements>,
) -> Result<Vec<Option<(usize, usize)>>, Error> {
    #[cfg(test)]
    RELAX_SLOT_BUILDS.set(RELAX_SLOT_BUILDS.get() + 1);
    let unknowns = bl.names;
    let mut out = Vec::with_capacity(unknowns.len());
    let mut spans: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for (i, z) in unknowns.iter().enumerate() {
        spans.entry(z.as_str()).or_insert((i, 0)).1 += 1;
    }
    for (i, z) in unknowns.iter().enumerate() {
        let Some(o) = part.get(z) else {
            out.push(None);
            continue;
        };
        let k = names.iter().position(|x| x == o).ok_or_else(|| {
            Error::Config(format!(
                "solve: the relax observed {o} is not among the operator's frozen observeds (spec/plan.md §6.5)"
            ))
        })?;
        let (first, count) = spans[z.as_str()];
        let e = match sizes[k] {
            1 => 0,
            size if bl.sizes.get(z.as_str()) == Some(&size) => bl.elems[i],
            size if size == count => i - first,
            size => {
                return Err(Error::Config(format!(
                    "solve: the relax observed {o} of {z} has {size} elements, expected 1 or {count}"
                )));
            }
        };
        // Where the solve holds the element, in a group.
        let e = match held {
            None => e,
            Some(h) => h.position(k, e).ok_or_else(|| {
                Error::Config(format!(
                    "solve: the element {e} of the relax observed {o} of {z} lies outside the solve's group"
                ))
            })?,
        };
        out.push(Some((k, e)));
    }
    Ok(out)
}

/// One `relax` attempt (spec/methods.md §15.9, D173): MOSAIC's mesa_ptc.
/// Every pass evaluates the rate G and the relax observeds at the iterate,
/// sets the snapped elements to their lower bound, stops the blocks whose
/// stop observed is nonzero or whose measure is within `converged.residual`,
/// and steps each element of the others by a fraction of its capacity, the
/// fraction adapted from the measure's last two values. With an evaluation
/// at cells (D190) a pass evaluates the documents only at the cells of the
/// blocks still taking passes, to the same values. A pass evaluates the
/// frozen residual document once when it gives the residual (D245).
#[allow(clippy::too_many_arguments)]
fn relax_attempt<T: Scalar>(
    r: &SolveResidual<'_, T>,
    entries: Option<&SolveEntries>,
    fz: Option<&dyn FrozenEval>,
    bl: &Blocks<'_>,
    z0: &[f64],
    p: &[f64],
    m: &SolveMethod,
    l: &[f64],
    h: &[f64],
    last_pass: &mut Vec<Vec<f64>>,
    ev: &mut Evals,
) -> Result<(Vec<f64>, bool, usize), Error> {
    let fail = |e: String| Error::Run(format!("solve: the frozen documents: {e}"));
    let f = fz.expect("frozen_of gives a relax method its frozen documents");
    let held = ev.held.clone();
    let held = held.as_deref();
    let mut run;
    // D252: a lane of a lock-step batch goes on where its last run stopped,
    // or with what the lanes' kernel made of its passes.
    let resume = crate::lanes::node_loop::<RelaxSaved>();
    let id = resume.as_ref().map(|(id, _)| *id);
    let mut next = match resume {
        _ if ev.stage.made.is_some() => {
            let (made, end) = ev.stage.made.take().expect("checked");
            run = made;
            crate::profile::solve_count(crate::profile::Counter::KernelSolves, 1);
            if run.whole {
                ev.forget();
            }
            RelaxNext::Done(end)
        }
        Some((_, Some(RelaxSaved::At(at)))) => {
            let (at_run, snapped, at_ev) = *at;
            run = at_run;
            *ev = at_ev;
            RelaxNext::Evaluate { snapped }
        }
        Some((_, Some(RelaxSaved::Done(at_run, ok)))) => {
            run = at_run;
            crate::profile::solve_count(crate::profile::Counter::KernelSolves, 1);
            if run.whole {
                // The last whole evaluation is no longer the warm start's.
                ev.forget();
            }
            RelaxNext::Done(ok)
        }
        _ => {
            let rx = m.relax.as_ref().expect("a relax method has its options");
            let names = f.names();
            run = Lent::of(entries.map(|e| &e.runs));
            let begun: &mut RelaxRun = &mut run;
            refill(&mut begun.z, projected(z0, l, h));
            // Step 1 of the first pass, over the whole domain: the invocation's
            // evaluation at the warm start when the projection changed nothing.
            ev.profile_frozen_eval(crate::profile::Counter::StartEvaluations, &begun.z);
            let vals = ev.both(r, f, &begun.z, p, &mut begun.g).map_err(fail)?;
            let sizes: std::borrow::Cow<'_, [usize]> = match held {
                Some(h) => (&h.sizes[..]).into(),
                None => vals.iter().map(Vec::len).collect(),
            };
            let slots = RelaxSlots::resolve(entries, bl, rx, names, &sizes, held)?;
            begun.begin(m, slots, bl.blocks.len(), (l, h), vals);
            run.evaluated(false)
        }
    };
    let one_block_per_cell = run.slots.one_block_per_cell;
    let snaps_kept = one_block_per_cell || run.slots.reported.is_empty();
    // The model state at the current unknowns for the evaluations at cells.
    let mut xbuf: Vec<f64> = Vec::new();
    // The `last_pass` observeds at `z_start`.
    let report = |run: &RelaxRun, ev: &mut Evals, out: &mut Vec<Vec<f64>>| -> Result<(), Error> {
        let reported = &run.slots.reported;
        let z_start = &run.z_start;
        let kept = |ev: &mut Evals, out: &mut Vec<Vec<f64>>| {
            if out.is_empty() {
                *out = std::mem::take(&mut ev.last_pass);
            }
        };
        if reported.is_empty() || one_block_per_cell {
            kept(ev, out);
            refill_each(out, reported.iter().map(|&k| &run.vals[k]));
            return Ok(());
        }
        // One more evaluation of the frozen documents.
        ev.profile_frozen_eval(crate::profile::Counter::ObservedEvaluations, z_start);
        let vals = ev.vals(r, f, z_start, p).map_err(fail)?;
        kept(ev, out);
        refill_each(out, reported.iter().map(|&k| &vals[k]));
        Ok(())
    };
    let iterate = |run: &RelaxRun, ev: &mut Evals| {
        let mut z = std::mem::take(&mut ev.z);
        refill(&mut z, run.z.iter().copied());
        z
    };
    loop {
        run.count_passes();
        let snapped = match next {
            RelaxNext::Evaluate { snapped } => snapped,
            RelaxNext::Done(RelaxEnd::Stopped) => {
                report(&run, ev, last_pass)?;
                return Ok((iterate(&run, ev), true, run.k));
            }
            RelaxNext::Done(RelaxEnd::NotFinite) => {
                return Ok((iterate(&run, ev), false, run.k));
            }
            RelaxNext::Done(RelaxEnd::Passes) => {
                if m.accept {
                    report(&run, ev, last_pass)?;
                }
                return Ok((iterate(&run, ev), m.accept, m.maxiter));
            }
        };
        let checkpoint = crate::lanes::node_effect_checkpoint();
        if let (true, Some(c), true) = (ev.stage.pause, bl.cells, snaps_kept) {
            ev.stage.pause = false;
            if let Some(columns) = r.relax_columns(c, &run.z, p).map_err(fail)? {
                ev.stage.paused = Some(RelaxJob::new(run, snapped, columns, held));
                // The caller takes the job and reads none of this.
                return Ok((Vec::new(), true, 0));
            }
        }
        // The rest of a lane's passes, together with the other lanes'.
        if let (Some(id), Some(c), true) = (id, bl.cells, snaps_kept) {
            if crate::lanes::node_kernels() {
                if let Some(columns) = r.relax_columns(c, &run.z, p).map_err(fail)? {
                    let job = RelaxJob::new(run, snapped, columns, held);
                    crate::lanes::node_kernel(id, checkpoint, Box::new(job));
                    return Err(fail(crate::lanes::STOPPED.to_string()));
                }
            }
        }
        // D190: a pass evaluates the documents at the cells of the blocks
        // still taking passes, when that is not every cell; a stopped block's
        // values are never read again. Its snapped iterate differs, and is
        // evaluated, only at the cells it snapped in.
        let at_cells = (bl.cells).filter(|_| run.cells(snapped).len() < run.slots.n_cells);
        let done = match (at_cells, snapped) {
            (Some(c), false) => {
                let run: &mut RelaxRun = &mut run;
                let vals = &mut run.vals.writable()[..];
                let g = Some(&mut run.g[..]);
                r.at_cells(c, &run.z, &mut xbuf, p, &run.active, g, vals, held)
            }
            // The capacity and stop observeds at the snapped iterate.
            (Some(c), true) => {
                let run: &mut RelaxRun = &mut run;
                if run.snapped_vals.is_empty() {
                    run.snapped_vals = run.vals.clone();
                }
                let vals = &mut run.snapped_vals.writable()[..];
                r.at_cells(
                    c,
                    &run.z,
                    &mut xbuf,
                    p,
                    &run.snapped_cells,
                    None,
                    vals,
                    held,
                )
            }
            (None, false) => {
                let run: &mut RelaxRun = &mut run;
                (ev.both(r, f, &run.z, p, &mut run.g)).map(|vals| run.vals = vals)
            }
            (None, true) => ev.vals(r, f, &run.z, p).map(|vals| run.snapped_vals = vals),
        };
        if let Err(e) = done {
            // D252: a run that stopped at the evaluation wrote nothing of it
            // but a residual the resumed run writes again.
            if let (Some(id), Some(true)) = (id, crate::lanes::node_stopped()) {
                let at = Box::new((run, snapped, std::mem::take(ev)));
                crate::lanes::node_loop_save(id, checkpoint, RelaxSaved::At(at));
            }
            return Err(fail(e));
        }
        next = run.evaluated(snapped);
    }
}

/// Where a `relax` attempt reads its observeds, and its blocks and cells:
/// what its passes do not change.
#[derive(Default)]
struct RelaxSlots {
    reported: Vec<usize>,
    one_block_per_cell: bool,
    cap: Vec<Option<(usize, usize)>>,
    meas: Vec<Option<(usize, usize)>>,
    snap: Vec<Option<(usize, usize)>>,
    stop: Vec<Option<(usize, usize)>>,
    /// The block of each unknown.
    of: Vec<usize>,
    blocks: Arc<[Vec<usize>]>,
    /// The cell of each unknown, with an evaluation at cells.
    cell_of: Vec<usize>,
    n_cells: usize,
    /// Where the lanes' results hold the observeds read, by the places in
    /// the cells' columns they were found from ([`RelaxJob::new`]).
    read: OnceLock<(Arc<Vec<ColumnSlots>>, Arc<ReadSlots>)>,
    /// Where the lanes of a batch hold them ([`relax_batch`]).
    batch: OnceLock<Option<relax_batch::BatchCells>>,
}

impl RelaxSlots {
    fn resolve(
        entries: Option<&SolveEntries>,
        bl: &Blocks<'_>,
        rx: &Arc<RelaxOpts>,
        names: &[String],
        sizes: &[usize],
        held: Option<&HeldElements>,
    ) -> Result<Arc<Self>, Error> {
        let build = || -> Result<RelaxSlots, Error> {
            // D221: the frozen observed of each `last_pass` target.
            let reported: Vec<usize> = rx
                    .last_pass
                    .values()
                    .map(|o| {
                        names.iter().position(|x| x == o).ok_or_else(|| {
                            Error::Config(format!(
                                "solve: the relax last_pass observed {o} is not among the operator's frozen observeds (spec/plan.md §6.5)"
                            ))
                        })
                    })
                    .collect::<Result<_, _>>()?;
            let cap = relax_slots(bl, names, &rx.capacity, sizes, held)?;
            let meas = relax_slots(bl, names, &rx.measure, sizes, held)?;
            let snap = relax_slots(bl, names, &rx.snap, sizes, held)?;
            let stop = relax_slots(bl, names, &rx.stop, sizes, held)?;
            // D245: step 1's values at each cell are those at the start of its
            // block's last pass when every cell holds one block's elements (or
            // there is one block), so they serve the `last_pass` observeds.
            let one_block_per_cell = match bl.cells {
                Some(c) => {
                    let mut block_of: Vec<Option<usize>> = vec![None; c.n_cells()];
                    c.cell_of().iter().enumerate().all(|(i, &cell)| {
                        let b = bl.of[i].0;
                        *block_of[cell].get_or_insert(b) == b
                    })
                }
                None => bl.blocks.len() == 1,
            };
            Ok(RelaxSlots {
                reported,
                one_block_per_cell,
                cap,
                meas,
                snap,
                stop,
                of: bl.of.iter().map(|&(b, _)| b).collect(),
                blocks: entries
                    .and_then(|e| e.relax_blocks.get())
                    .filter(|k| std::ptr::eq(k.blocks.as_ref(), bl.blocks.as_ref()))
                    .map_or_else(|| Arc::from(bl.blocks.as_ref()), |k| Arc::clone(&k.blocks)),
                cell_of: bl.cells.map(|c| c.cell_of().to_vec()).unwrap_or_default(),
                n_cells: bl.cells.map_or(0, |c| c.n_cells()),
                read: OnceLock::new(),
                batch: OnceLock::new(),
            })
        };
        match entries {
            Some(e) => e.relax_slots(rx, held, sizes, build),
            None => build().map(Arc::new),
        }
    }

    /// The elements of the `observeds` frozen observeds that the passes read
    /// or report, at the places of the cells' `columns`.
    fn read_slots(
        &self,
        columns: &[ColumnSlots],
        observeds: usize,
        held: Option<&HeldElements>,
    ) -> ReadSlots {
        let mut read = vec![false; observeds];
        for &(k, _) in [&self.cap, &self.meas, &self.snap, &self.stop]
            .into_iter()
            .flat_map(|v| v.iter().flatten())
        {
            read[k] = true;
        }
        for &k in &self.reported {
            read[k] = true;
        }
        columns
            .iter()
            .map(|c| {
                c.frozen
                    .iter()
                    .filter(|&&(m, _, _)| read[m])
                    .filter_map(|&(m, e, o)| {
                        Some((m, held.map_or(Some(e), |h| h.position(m, e))?, o))
                    })
                    .collect()
            })
            .collect()
    }
}

/// Per cell, the frozen elements the passes read or report: the observed,
/// where the solve holds the element, and the element of the result.
type ReadSlots = Vec<Vec<(usize, usize, usize)>>;

/// How a `relax` attempt's passes ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RelaxEnd {
    /// Every block stopped.
    Stopped,
    /// A rate, measure or step is not finite.
    NotFinite,
    /// `maxiter` passes.
    Passes,
}

/// What a `relax` attempt does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RelaxNext {
    /// Evaluate at the iterate: the residual and the observeds of a pass, or
    /// the observeds at a pass's snapped iterate.
    Evaluate {
        snapped: bool,
    },
    Done(RelaxEnd),
}

/// A `relax` attempt between two evaluations: everything its passes read and
/// change, so that a lane of a lock-step batch can stop at any of them and
/// go on later, by itself or with the other lanes ([`relax_lanes`]).
#[derive(Clone, Default)]
struct RelaxRun {
    /// The pass, from 1.
    k: usize,
    maxiter: usize,
    tol: f64,
    l: Vec<f64>,
    h: Vec<f64>,
    slots: Arc<RelaxSlots>,
    z: Vec<f64>,
    vals: Values,
    g: Vec<f64>,
    /// The iterate each block's last pass started from, before its snaps.
    z_start: Vec<f64>,
    rate: Vec<f64>,
    phi: Vec<f64>,
    /// The mask over the blocks (§15.9, D190): what a pass leaves as it is.
    stopped: Vec<bool>,
    /// The blocks not stopped and their unknowns, both ascending: all a pass
    /// goes over.
    running: Vec<usize>,
    on: Vec<usize>,
    phi_old: Vec<f64>,
    a_old: Vec<f64>,
    /// The observeds at a snapped iterate (step 2), read only in the blocks
    /// still taking passes and, with cells, only at `snapped_cells`; `vals`
    /// keeps step 1's.
    snapped_vals: Values,
    /// The cells in which the pass snapped an unknown, ascending, and whether
    /// each cell is one of them: elsewhere the snapped iterate is step 1's,
    /// and so are its observeds.
    snapped_cells: Vec<usize>,
    in_snapped: Vec<bool>,
    /// The cells of the blocks still taking passes, ascending.
    active: Vec<usize>,
    /// Running unknowns in each cell, including those in different blocks.
    cell_counts: Vec<usize>,
    /// Whether an evaluation after the first was at every cell.
    whole: bool,
    /// The passes begun and the blocks in them not yet in the profile.
    passes: (u64, u64),
}

impl Refilled for Box<RelaxRun> {
    fn let_go(&mut self) {
        (self.vals, self.snapped_vals) = Default::default();
    }
}

impl RelaxRun {
    /// Begins an attempt at the iterate and residual that `z` and `g` hold,
    /// with the observeds `vals` there: fills again all else a former attempt
    /// left.
    fn begin(
        &mut self,
        m: &SolveMethod,
        slots: Arc<RelaxSlots>,
        blocks: usize,
        (l, h): (&[f64], &[f64]),
        vals: Values,
    ) {
        let nz = self.z.len();
        self.k = 1;
        self.maxiter = m.maxiter;
        self.tol = if m.tol.is_finite() { m.tol } else { 0.0 };
        refill(&mut self.l, l.iter().copied());
        refill(&mut self.h, h.iter().copied());
        self.slots = slots;
        self.z_start.clone_from(&self.z);
        (self.vals, self.snapped_vals) = (vals, Values::default());
        let zeros = [
            &mut self.rate,
            &mut self.phi,
            &mut self.phi_old,
            &mut self.a_old,
        ];
        for v in zeros {
            v.clear();
            v.resize(nz, 0.0);
        }
        self.stopped.clear();
        self.stopped.resize(blocks, false);
        refill(&mut self.running, 0..blocks);
        refill(&mut self.on, 0..nz);
        self.snapped_cells.clear();
        self.whole = false;
        self.passes = (0, 0);
        self.init_active();
        self.begin_pass();
    }

    /// The cells of the blocks still taking passes.
    fn init_active(&mut self) {
        let s = &self.slots;
        self.cell_counts.clear();
        self.cell_counts.resize(s.n_cells, 0);
        self.in_snapped.clear();
        self.in_snapped.resize(s.n_cells, false);
        self.active.clear();
        for &cell in self.on.iter().filter_map(|&i| s.cell_of.get(i)) {
            self.cell_counts[cell] += 1;
        }
        self.active
            .extend((0..s.n_cells).filter(|&j| self.cell_counts[j] != 0));
    }

    /// Starts pass `k`.
    fn begin_pass(&mut self) {
        self.passes.0 += 1;
        self.passes.1 += self.running.len() as u64;
    }

    /// Adds the passes begun to the profile of the solve on this thread.
    fn count_passes(&mut self) {
        let (passes, blocks) = std::mem::take(&mut self.passes);
        if passes > 0 && crate::profile::enabled() {
            crate::profile::solve_count(crate::profile::Counter::Iterations, passes);
            crate::profile::solve_count(crate::profile::Counter::BlocksIterated, blocks);
        }
    }

    /// Goes on from the evaluation just made to the next one or the end.
    fn evaluated(&mut self, snapped: bool) -> RelaxNext {
        if !snapped {
            match self.rates() {
                None => return RelaxNext::Done(RelaxEnd::NotFinite),
                Some(true) => return self.evaluate(true),
                Some(false) => {}
            }
        }
        let running = self.running.len();
        if let Some(end) = self.step(snapped) {
            return RelaxNext::Done(end);
        }
        if self.k >= self.maxiter {
            return RelaxNext::Done(RelaxEnd::Passes);
        }
        if self.running.len() < running {
            self.active.retain(|&cell| self.cell_counts[cell] != 0);
        }
        self.k += 1;
        self.begin_pass();
        self.evaluate(false)
    }

    fn evaluate(&mut self, snapped: bool) -> RelaxNext {
        self.whole |= self.cells(snapped).len() == self.slots.n_cells;
        RelaxNext::Evaluate { snapped }
    }

    /// The cells an evaluation at the pass's iterate, or at its snapped one,
    /// is needed at.
    fn cells(&self, snapped: bool) -> &[usize] {
        if snapped {
            &self.snapped_cells
        } else {
            &self.active
        }
    }

    /// A pass's rates and measures and its snaps; whether an element was
    /// snapped, or `None` when a value is not finite.
    fn rates(&mut self) -> Option<bool> {
        let s = Arc::clone(&self.slots);
        let at = |s: Option<(usize, usize)>| s.map(|(k, e)| self.vals[k][e]);
        for &i in &self.on {
            // The rate: G, zero where it points out of the box at a bound.
            let (z, g) = (self.z[i], self.g[i]);
            let out = (z <= self.l[i] && g < 0.0) || (z >= self.h[i] && g > 0.0);
            self.rate[i] = if out { 0.0 } else { g };
            self.phi[i] = at(s.meas[i]).unwrap_or(self.rate[i]);
        }
        if !(self.on.iter()).all(|&i| self.rate[i].is_finite() && self.phi[i].is_finite()) {
            return None;
        }
        let mut snapped = false;
        for &c in &self.snapped_cells {
            self.in_snapped[c] = false;
        }
        for &i in &self.on {
            self.z_start[i] = self.z[i];
            if at(s.snap[i]).is_some_and(|v| v != 0.0) && self.z[i] > self.l[i] {
                self.z[i] = self.l[i];
                self.rate[i] = 0.0;
                self.phi[i] = 0.0;
                snapped = true;
                if let Some(&c) = s.cell_of.get(i) {
                    self.in_snapped[c] = true;
                }
            }
        }
        self.snapped_cells.clear();
        if snapped {
            let hit = self.active.iter().filter(|&&c| self.in_snapped[c]);
            self.snapped_cells.extend(hit);
        }
        Some(snapped)
    }

    /// Stops the blocks that are done and steps the others, with the
    /// capacity and stop observeds at the snapped iterate when an element
    /// was snapped; how the attempt ends, if it does.
    fn step(&mut self, snapped: bool) -> Option<RelaxEnd> {
        let s = Arc::clone(&self.slots);
        // An observed of unknown `i` at the pass's iterate after its snaps.
        let (vals, snapped_vals, in_snapped) = (&self.vals, &self.snapped_vals, &self.in_snapped);
        let at = |i: usize, v: Option<(usize, usize)>| {
            let moved = snapped && s.cell_of.get(i).is_none_or(|&c| in_snapped[c]);
            let cs = if moved { snapped_vals } else { vals };
            v.map(|(k, e)| cs[k][e])
        };
        for &b in &self.running {
            let blk = &s.blocks[b];
            let halt = blk
                .iter()
                .any(|&i| at(i, s.stop[i]).is_some_and(|v| v != 0.0));
            if halt || blk.iter().all(|&i| self.phi[i].abs() <= self.tol) {
                self.stopped[b] = true;
            }
        }
        if self.running.iter().any(|&b| self.stopped[b]) {
            self.running.retain(|&b| !self.stopped[b]);
            self.on.retain(|&i| {
                let keep = !self.stopped[s.of[i]];
                if !keep && self.k < self.maxiter {
                    if let Some(&cell) = s.cell_of.get(i) {
                        self.cell_counts[cell] -= 1;
                    }
                }
                keep
            });
        }
        if self.running.is_empty() {
            return Some(RelaxEnd::Stopped);
        }
        for &i in &self.on {
            // The step fraction from the measure's last two values.
            let ph = self.phi[i];
            let bar = if self.k > 1 && ph * self.phi_old[i] > 0.0 {
                (ph.abs() - self.phi_old[i].abs()) / self.a_old[i]
            } else {
                0.0
            };
            let alpha = if bar < 0.0 {
                (3.0 * bar.max(-10.0).exp() * ph.abs()).min(0.9)
            } else if bar > 0.0 {
                ph.abs().min(0.5)
            } else {
                (ph.abs() / 3.0).min(0.5)
            };
            self.phi_old[i] = ph;
            self.a_old[i] = alpha;
            let fi = self.rate[i];
            let c = at(i, s.cap[i]).expect("capacity names every unknown");
            let step = if fi > 0.0 {
                let tau = c / fi;
                if tau == 0.0 {
                    0.0
                } else {
                    alpha * tau * fi
                }
            } else if fi < 0.0 {
                let tau_p = -c / fi;
                let tau_d = -(self.z[i] - self.l[i]) / fi;
                let hs = if tau_p == 0.0 {
                    alpha * tau_d
                } else {
                    alpha * tau_p.min(tau_d)
                };
                hs * fi
            } else {
                0.0
            };
            if !step.is_finite() {
                return Some(RelaxEnd::NotFinite);
            }
            self.z[i] = mid(self.l[i], self.z[i] + step, self.h[i]);
        }
        None
    }
}

/// What a lane of a lock-step batch keeps of a `relax` attempt between two
/// runs of its node (D252).
#[derive(Clone)]
enum RelaxSaved {
    /// At an evaluation (at a snapped iterate or not) the run stopped at.
    At(Box<(Lent<Box<RelaxRun>>, bool, Evals)>),
    /// After its passes, made by [`relax_lanes`].
    Done(Lent<Box<RelaxRun>>, RelaxEnd),
}

/// Where a cell's column of a document's lane programs holds the unknowns
/// on the cell and, in the result, their residuals and the frozen observeds'
/// elements there.
#[derive(Default)]
pub(crate) struct ColumnSlots {
    /// `(position in the column, unknown)`.
    pub(crate) unknowns: Vec<(usize, usize)>,
    /// `(unknown, element of the result)`.
    pub(crate) residual: Vec<(usize, usize)>,
    /// `(frozen observed, its element, element of the result)`.
    pub(crate) frozen: Vec<(usize, usize, usize)>,
}

/// A solve's evaluations at its cells as lanes: per cell, the request of its
/// evaluation, whose column holds everything the document reads there.
#[doc(hidden)]
pub struct RelaxColumns {
    pub(crate) lanes: Arc<crate::lanes::CellLanes>,
    pub(crate) requests: Vec<crate::lanes::Request>,
    pub(crate) slots: Arc<Vec<ColumnSlots>>,
}

/// A lane's `relax` attempt handed to [`relax_lanes`] at an evaluation.
pub(crate) struct RelaxJob {
    run: Lent<Box<RelaxRun>>,
    next: RelaxNext,
    columns: RelaxColumns,
    frozen: Arc<ReadSlots>,
    /// An evaluation failed in a call of its own too: the lane runs its node
    /// alone, which fails, or recovers, as it does without lanes.
    failed: bool,
    /// A shared call failed and none of its lanes alone.
    broken: Option<String>,
    /// Its passes are made by [`run_lanes`], not in a batch.
    alone: bool,
}

impl RelaxJob {
    fn waits(&self) -> bool {
        !self.failed && matches!(self.next, RelaxNext::Evaluate { .. })
    }

    fn new(
        run: Lent<Box<RelaxRun>>,
        snapped: bool,
        columns: RelaxColumns,
        held: Option<&HeldElements>,
    ) -> RelaxJob {
        // Found once for the places in the cells' columns, which with the
        // solve's own slots decide them.
        let s = &run.slots;
        let find = || Arc::new(s.read_slots(&columns.slots, run.vals.len(), held));
        let (of, kept) = (s.read).get_or_init(|| (Arc::clone(&columns.slots), find()));
        let frozen = if Arc::ptr_eq(of, &columns.slots) {
            Arc::clone(kept)
        } else {
            find()
        };
        RelaxJob {
            run,
            next: RelaxNext::Evaluate { snapped },
            columns,
            frozen,
            failed: false,
            broken: None,
            alone: false,
        }
    }

    pub(crate) fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// The attempt after its passes and how it ended; `None` when an
    /// evaluation failed.
    fn made(self) -> Option<(Lent<Box<RelaxRun>>, RelaxEnd)> {
        match self.next {
            RelaxNext::Done(end) if !self.failed => Some((self.run, end)),
            _ => None,
        }
    }

    /// The attempt after its passes, for its lane's next run; `None` when an
    /// evaluation failed.
    pub(crate) fn saved(self) -> Option<Box<dyn std::any::Any>> {
        match self.next {
            RelaxNext::Done(end) if !self.failed => Some(Box::new(RelaxSaved::Done(self.run, end))),
            _ => None,
        }
    }
}

impl LaneRun for RelaxJob {
    const DOCUMENTS: usize = 1;
    const WHAT: &'static str = "a relaxation pass";

    fn requests(&mut self, _: usize) -> Option<LaneRequests> {
        // A pass changes the unknowns alone ([`Self::post`]).
        let mut requests = std::mem::take(&mut self.columns.requests);
        for (r, slots) in requests.iter_mut().zip(self.columns.slots.iter()) {
            r.keep_but(slots.unknowns.iter().map(|&(at, _)| at).collect());
        }
        Some(LaneRequests {
            lanes: Arc::clone(&self.columns.lanes),
            requests,
        })
    }

    fn waits_for(&self) -> Option<usize> {
        self.waits().then_some(0)
    }

    /// The iterate at each of the cells still taking passes, or the snapped
    /// iterate at each cell it snapped in.
    fn post(&mut self, requests: &mut [crate::lanes::Request], cell: &mut dyn FnMut(usize)) {
        let run: &mut RelaxRun = &mut self.run;
        let snapped = self.next == RelaxNext::Evaluate { snapped: true };
        if snapped && run.snapped_vals.is_empty() {
            run.snapped_vals = run.vals.clone();
        }
        for &c in run.cells(snapped) {
            for &(at, i) in &self.columns.slots[c].unknowns {
                requests[c].set(at, run.z[i]);
            }
            cell(c);
        }
    }

    fn take(&mut self, cell: usize, (du, stride, lane): crate::lanes::LaneColumn<'_>) {
        let value = |o: usize| du[o * stride + lane];
        let snapped = self.next == RelaxNext::Evaluate { snapped: true };
        let run: &mut RelaxRun = &mut self.run;
        let vals = if snapped {
            run.snapped_vals.writable()
        } else {
            run.vals.writable()
        };
        for &(m, at, o) in &self.frozen[cell] {
            vals[m][at] = value(o);
        }
        if !snapped {
            for &(i, o) in &self.columns.slots[cell].residual {
                // As the residual operator accumulates its rows.
                run.g[i] = 0.0 + value(o);
            }
        }
    }

    fn go_on(&mut self) {
        if let RelaxNext::Evaluate { snapped } = self.next {
            self.next = self.run.evaluated(snapped);
        }
    }

    fn fail(&mut self, shared: Option<String>) {
        self.failed = true;
        self.broken = shared.or(self.broken.take());
    }
}

/// Makes the passes of several lanes' `relax` attempts, each from the
/// evaluation it stopped at to its end, in shared calls: those whose cells
/// hold one block each, all alike, over the calls' lanes ([`relax_batch`]),
/// the others, and an attempt that meets a value that is not finite or a
/// call that fails, one by one between the calls ([`run_lanes`]).
pub(crate) fn relax_lanes(jobs: &mut [&mut RelaxJob], batch: Option<usize>) {
    crate::lanes::RELAX_KERNEL_SOLVES.fetch_add(jobs.len(), std::sync::atomic::Ordering::Relaxed);
    for first in 0..jobs.len() {
        if jobs[first].waits() && !jobs[first].alone {
            relax_batch::relax_batch(jobs, first, batch);
        }
    }
    if !jobs.iter().any(|j| j.alone) {
        return;
    }
    let mut jobs: Vec<&mut RelaxJob> = (jobs.iter_mut())
        .filter(|j| j.alone)
        .map(|j| &mut **j)
        .collect();
    run_lanes(&mut jobs, batch);
}

/// A solve's lower and upper bounds and scales, per unknown DOF.
type BoxScale = (Vec<f64>, Vec<f64>, Vec<f64>);

/// The elements a solve holds its frozen observeds at: its group's, when it
/// runs in a subcycle's group whose cells its frozen documents are evaluated
/// at. A solve on a team's threads needs the observeds whole and holds every
/// element.
fn held_of<T: Scalar>(r: &SolveResidual<'_, T>, info: &AlgebraicInfo) -> Option<Arc<HeldElements>> {
    let Frozen(f) = info.frozen.as_ref()?;
    if r.team.is_some() {
        return None;
    }
    f.held_elements()
}

/// A solve with its `recover` ladder (§15.7) and, at convergence, the
/// active set (spec/run-config.md §4.10).
#[allow(clippy::too_many_arguments)]
pub fn run_solve<T: Scalar>(
    r: &Residual<'_, T>,
    info: &AlgebraicInfo,
    p: &[f64],
    pnames: &[String],
    m: &SolveMethod,
    warm: &[f64],
    initial: &[f64],
    id: &str,
) -> Result<SolveOutcome, Error> {
    run_solve_with_entries(
        &r.execution(),
        None,
        info,
        p,
        pnames,
        m,
        warm,
        initial,
        id,
        None,
    )
    .map(Lent::keep)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_solve_with_entries<T: Scalar>(
    r: &SolveResidual<'_, T>,
    entries: Option<&SolveEntries>,
    info: &AlgebraicInfo,
    p: &[f64],
    pnames: &[String],
    m: &SolveMethod,
    warm: &[f64],
    initial: &[f64],
    id: &str,
    started: Option<SolveStart>,
) -> Result<Lent<SolveOutcome>, Error> {
    let fresh = || Lent::of(entries.map(|e| &e.evals));
    let (evals, bounds, invariants) = match started {
        None => (fresh(), None, None),
        Some(SolveStart::Ended(o)) => return o,
        Some(SolveStart::Paused(p)) => {
            let SolvePause {
                mut evals,
                bounds,
                invariants,
                job,
            } = p;
            match job.made() {
                Some(made) => {
                    evals.stage.made = Some(made);
                    (evals, Some(bounds), invariants)
                }
                // An evaluation of a pass failed: the solve as without lanes.
                None => (fresh(), None, None),
            }
        }
    };
    match solve_from(
        r, entries, info, p, pnames, m, warm, initial, id, evals, bounds, invariants,
    )? {
        SolveStart::Ended(o) => o,
        SolveStart::Paused(_) => unreachable!("not asked to pause"),
    }
}

/// Begins a solve: runs it up to the passes of its first attempt, for
/// [`relax_lanes`], or to its end where it has none to hand over.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start_solve<T: Scalar>(
    r: &SolveResidual<'_, T>,
    entries: Option<&SolveEntries>,
    info: &AlgebraicInfo,
    p: &[f64],
    pnames: &[String],
    m: &SolveMethod,
    warm: &[f64],
    initial: &[f64],
    id: &str,
) -> SolveStart {
    let mut evals = Lent::of(entries.map(|e| &e.evals));
    evals.stage.pause = m.kind == MethodKind::Relax;
    solve_from(
        r, entries, info, p, pnames, m, warm, initial, id, evals, None, None,
    )
    .unwrap_or_else(|e| SolveStart::Ended(Err(e)))
}

/// A solve from its start, or with the `begun` bounds and the `invariants` of
/// a paused one from where it stopped.
#[allow(clippy::too_many_arguments)]
fn solve_from<T: Scalar>(
    r: &SolveResidual<'_, T>,
    entries: Option<&SolveEntries>,
    info: &AlgebraicInfo,
    p: &[f64],
    pnames: &[String],
    m: &SolveMethod,
    warm: &[f64],
    initial: &[f64],
    id: &str,
    mut evals: Lent<Evals>,
    begun: Option<Lent<BoxScale>>,
    invariants: Option<crate::planned::InvariantScope>,
) -> Result<SolveStart, Error> {
    let _profiled = crate::profile::solve(id);
    // Referenced bounds and scales are evaluated once per invocation (D125),
    // and again from the scaled parameters after a scale_param action
    // (§15.7).
    // D245: the invocation's whole-domain evaluations; the one at the warm
    // start serves an attempt's first iterate when projecting it onto the
    // box changes nothing.
    if begun.is_none() {
        evals.held = held_of(r, info);
        evals.spare = entries.map(|e| Arc::clone(&e.values));
    }
    // D251: the invariant observeds of the operators' documents, once per
    // invocation, at the state the invocation holds.
    let invariants = match invariants {
        Some(evaluated) => Some(evaluated.enter()),
        None => r.enter_invariants(p)?,
    };
    let bounds = |pv: &[f64], evals: &mut Evals, out: &mut BoxScale| -> Result<(), Error> {
        let vals = match &info.frozen {
            Some(Frozen(f)) => {
                evals.profile_frozen_eval(crate::profile::Counter::StartEvaluations, warm);
                evals
                    .vals(r, f.as_ref(), warm, pv)
                    .map_err(|e| Error::Run(format!("solve: the frozen documents: {e}")))?
            }
            None => Values::default(),
        };
        let obs = FrozenValues {
            names: info.frozen.as_ref().map_or(&[], |Frozen(f)| f.names()),
            vals: &vals,
            held: evals.held.as_deref(),
        };
        let at = |name: &str, e: usize| {
            let k = obs
                .find(name)
                .unwrap_or_else(|| panic!("{name} is not a frozen observed"));
            obs.at(k, e)
        };
        let size = |name: &str| obs.find(name).map(|k| obs.size(k));
        let (l, h, d) = out;
        info.values_into(pv, &at, l, h);
        info.scale_into(
            m,
            pv,
            pnames,
            &size,
            &at,
            id,
            entries.and_then(|e| e.scales.as_ref()),
            d,
        )?;
        if let Some(i) = (0..l.len()).find(|&i| l[i] > h[i]) {
            return Err(Error::Run(format!(
                "solve: the lower bound of {} exceeds its upper bound",
                info.names[i]
            )));
        }
        let bad_snap = m.relax.as_ref().and_then(|relax| {
            (0..l.len()).find(|&i| relax.snap.contains_key(&info.names[i]) && !l[i].is_finite())
        });
        if let Some(i) = bad_snap {
            return Err(Error::Run(format!(
                "solve node {id}: relax.snap requires a finite lower bound for {}",
                info.names[i]
            )));
        }
        Ok(())
    };
    let mut lhd = match begun {
        Some(b) => b,
        None => {
            let mut b = Lent::of(entries.map(|e| &e.bounds));
            bounds(p, &mut evals, &mut b)?;
            b
        }
    };
    let fz = frozen_of(info, m)?;
    let bl = Blocks::new(info, m, r.ops, entries)?;
    let mut actions = Vec::new();
    let mut last = Vec::new();
    let ev: &mut Evals = &mut evals;
    let mut first = |ev: &mut Evals, held: HeldChord<'_>| {
        attempt(
            r,
            entries,
            fz,
            &bl,
            warm,
            p,
            m,
            &lhd.0,
            &lhd.1,
            1.0,
            &lhd.2,
            &[],
            &mut last,
            ev,
            held,
        )
    };
    let (mut z, mut ok, mut it) = if m.chord_subcycle {
        let started = first(ev, HeldChord::Start(id))?;
        if !started.1 && crate::kept_chord::any(id) {
            // D310: an attempt that failed on a kept Jacobian is taken once
            // more with its own, before any recover step.
            first(ev, HeldChord::Fresh(id))?
        } else {
            started
        }
    } else {
        first(ev, HeldChord::No)?
    };
    if let Some(job) = evals.stage.paused.take() {
        return Ok(SolveStart::Paused(SolvePause {
            evals,
            bounds: lhd,
            invariants: (invariants.as_ref())
                .and_then(|_| crate::planned::InvariantScope::current()),
            job,
        }));
    }
    let ev: &mut Evals = &mut evals;
    // Copied only when an action scales a parameter.
    let mut pp = std::borrow::Cow::Borrowed(p);
    for a in &m.recover {
        if ok {
            break;
        }
        ev.z = std::mem::take(&mut z);
        match a {
            Recover::Underrelax(w) => {
                actions.push("underrelax".to_string());
                (z, ok, it) = attempt(
                    r,
                    entries,
                    fz,
                    &bl,
                    warm,
                    &pp,
                    m,
                    &lhd.0,
                    &lhd.1,
                    *w,
                    &lhd.2,
                    &[],
                    &mut last,
                    ev,
                    HeldChord::No,
                )?;
            }
            Recover::UnderrelaxFrozen(fr) => {
                actions.push("underrelax_frozen".to_string());
                (z, ok, it) = attempt(
                    r,
                    entries,
                    fz,
                    &bl,
                    warm,
                    &pp,
                    m,
                    &lhd.0,
                    &lhd.1,
                    1.0,
                    &lhd.2,
                    fr,
                    &mut last,
                    ev,
                    HeldChord::No,
                )?;
            }
            Recover::ScaleParam { param, by, max } => {
                let i = pnames.iter().position(|x| x == param).ok_or_else(|| {
                    Error::Config(format!(
                        "solve: recover scale_param {param} is not a scalar parameter"
                    ))
                })?;
                for _ in 0..*max {
                    if ok {
                        break;
                    }
                    if !z.is_empty() {
                        ev.z = std::mem::take(&mut z);
                    }
                    pp.to_mut()[i] *= by;
                    ev.parameters_changed();
                    bounds(&pp, ev, &mut lhd)?;
                    actions.push("scale_param".to_string());
                    (z, ok, it) = attempt(
                        r,
                        entries,
                        fz,
                        &bl,
                        warm,
                        &pp,
                        m,
                        &lhd.0,
                        &lhd.1,
                        1.0,
                        &lhd.2,
                        &[],
                        &mut last,
                        ev,
                        HeldChord::No,
                    )?;
                }
            }
            Recover::RevertWarmStart => {
                actions.push("revert_warm_start".to_string());
                (z, ok, it) = attempt(
                    r,
                    entries,
                    fz,
                    &bl,
                    initial,
                    &pp,
                    m,
                    &lhd.0,
                    &lhd.1,
                    1.0,
                    &lhd.2,
                    &[],
                    &mut last,
                    ev,
                    HeldChord::No,
                )?;
            }
            Recover::Method(mm) => {
                // An attempt with another method from the warm start (D125).
                actions.push("method".to_string());
                let m2 = m.recover_method(mm);
                // The Newton shift uses the linear solver's blocks, even
                // when the primary relaxation used a different partition.
                let recovery_blocks = if m2.shift.is_some() && m.kind == MethodKind::Relax {
                    Some(Blocks::new(info, &m2, r.ops, None)?)
                } else {
                    None
                };
                let bl = recovery_blocks.as_ref().unwrap_or(&bl);
                (z, ok, it) = attempt(
                    r,
                    entries,
                    fz,
                    bl,
                    warm,
                    &pp,
                    &m2,
                    &lhd.0,
                    &lhd.1,
                    1.0,
                    &lhd.2,
                    &[],
                    &mut last,
                    ev,
                    HeldChord::No,
                )?;
            }
        }
    }
    // D221: a `recover` attempt by another method has no passes; its
    // `last_pass` observeds are at its solution.
    if let (true, true, Some(rx), Some(f)) = (ok, last.is_empty(), m.relax.as_ref(), fz) {
        if !rx.last_pass.is_empty() {
            ev.profile_frozen_eval(crate::profile::Counter::ObservedEvaluations, &z);
            let vals = match ev.vals(r, f, &z, &pp) {
                Ok(vals) => vals,
                Err(e) => {
                    ev.z = z;
                    return Err(Error::Run(format!("solve: the frozen documents: {e}")));
                }
            };
            for o in rx.last_pass.values() {
                let k = f.names().iter().position(|x| x == o).ok_or_else(|| {
                    Error::Config(format!(
                        "solve: the relax last_pass observed {o} is not among the operator's frozen observeds (spec/plan.md §6.5)"
                    ))
                })?;
                last.push(vals[k].clone());
            }
        }
    }
    let mut o = Lent::of(entries.map(|e| &e.outcomes));
    let (l, h, _) = &*lhd;
    let SolveOutcome {
        lower,
        upper,
        degenerate,
        ..
    } = &mut *o;
    for set in [&mut *lower, &mut *upper, &mut *degenerate] {
        set.clear();
    }
    if ok && m.kind == MethodKind::Relax {
        // A relax iterate is not moved: its active set is the elements at a
        // bound, none degenerate (§15.9).
        for i in 0..z.len() {
            if l[i].is_finite() && z[i] <= l[i] {
                lower.push(i);
            } else if h[i].is_finite() && z[i] >= h[i] {
                upper.push(i);
            }
        }
    } else if ok {
        // D245: G at the solution is the attempt's last evaluation.
        let mut g = std::mem::take(&mut ev.g);
        ev.g_into(r, &z, &pp, &mut g);
        let eps = if m.tol.is_finite() { m.tol } else { 0.0 };
        for i in 0..z.len() {
            if !(l[i].is_finite() || h[i].is_finite()) {
                continue;
            }
            let atl = l[i].is_finite()
                && (z[i] + g[i] <= l[i] || (z[i] - l[i] <= eps && g[i].abs() <= eps));
            let atu = !atl
                && h[i].is_finite()
                && (z[i] + g[i] >= h[i] || (h[i] - z[i] <= eps && g[i].abs() <= eps));
            if atl {
                z[i] = l[i];
                lower.push(i);
            } else if atu {
                z[i] = h[i];
                upper.push(i);
            }
            if (atl || atu) && g[i].abs() <= eps {
                degenerate.push(i);
            }
        }
        ev.g = g;
    }
    (o.ok, o.iterations, o.recover) = (ok, it, actions);
    refill(&mut o.z, z.iter().copied());
    ev.z = z;
    if ok {
        refill_each(&mut o.last_pass, last.iter());
        match (&ev.held, m.relax.as_ref(), fz) {
            (Some(held), Some(rx), Some(f)) => {
                let out = o.last_pass_elements.get_or_insert_default();
                out.resize_with(rx.last_pass.len(), Vec::new);
                let targets =
                    (rx.last_pass.values()).filter_map(|o| f.names().iter().position(|x| x == o));
                let mut n = 0;
                for k in targets {
                    out[n].clone_from(&held.elements[k]);
                    n += 1;
                }
                out.truncate(n);
            }
            _ => o.last_pass_elements = None,
        }
    } else {
        // Nothing of the solve before: a failed one has no last pass.
        let SolveOutcome {
            last_pass,
            last_pass_elements,
            ..
        } = &mut *o;
        last_pass.iter_mut().for_each(Vec::clear);
        last_pass_elements.iter_mut().flatten().for_each(Vec::clear);
    }
    if !last.is_empty() {
        ev.last_pass = last;
    }
    Ok(SolveStart::Ended(Ok(o)))
}

/// The active set per bounded unknown variable, element positions 0-based
/// within the variable (spec/tape.md §2).
pub fn active_sets(info: &AlgebraicInfo, o: &SolveOutcome) -> BTreeMap<String, ActiveSet> {
    let mut first: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, z) in info.names.iter().enumerate() {
        first.entry(z.as_str()).or_insert(i);
    }
    let mut out: BTreeMap<String, ActiveSet> = BTreeMap::new();
    for (set, k) in [(&o.lower, 0), (&o.upper, 1), (&o.degenerate, 2)] {
        for &i in set {
            let z = info.names[i].as_str();
            let pos = i - first[z];
            // The name is copied once for an unknown, not for each element.
            let e = match out.get_mut(z) {
                Some(e) => e,
                None => out.entry(z.to_owned()).or_default(),
            };
            match k {
                0 => e.lower.push(pos),
                1 => e.upper.push(pos),
                _ => e.degenerate.push(pos),
            }
        }
    }
    out
}

/// A built `solve` node.
pub struct SolveSpec<T: Scalar> {
    pub id: String,
    pub ops: Vec<Arc<dyn Operator<T>>>,
    pub info: AlgebraicInfo,
    pub method: SolveMethod,
    pub warm_initial: bool,
    /// The model's initial value of the unknowns (`warm_start: initial`,
    /// `revert_warm_start`).
    pub initial: Vec<f64>,
    /// The parameter names (`recover` `scale_param`).
    pub pnames: Arc<[String]>,
    /// A relax method's `last_pass` targets (D221), in its order: each
    /// target's element count and the (element, DOF) pairs the node
    /// writes, at a subcycle's group (D196) only the group's.
    pub last_pass: Vec<(usize, Vec<(usize, usize)>)>,
    /// Its unknowns by cell, when its residual is evaluated on threads at
    /// the top level (D217).
    pub team: Option<SolveTeam>,
    /// Its Jacobian's entries among the unknowns, found at the first
    /// evaluation and kept.
    pub entries: SolveEntries,
}

/// Buffers for the output of residuals evaluated on a state in place
/// ([`InPlace`]), each the length of the state, shared by every solve of a
/// schedule: as many as threads solve at once, and none until a solve
/// evaluates its residual operator.
pub(crate) struct OutputPool<T> {
    outputs: Spare<Vec<T>>,
    /// The unknowns' start values of the solves under way.
    starts: Spare<Vec<T>>,
}

impl<T> Default for OutputPool<T> {
    fn default() -> Self {
        OutputPool {
            outputs: Spare::default(),
            starts: Spare::default(),
        }
    }
}

impl SolveTeam {
    /// The cells along the cell axis of `ops` with the most cells, when
    /// every operator is pointwise over cell axes that include it, uses a
    /// compiler with cell programs, and `dofs` span at least two cells.
    pub fn of<T: Scalar>(ops: &[Arc<dyn Operator<T>>], dofs: &[usize]) -> Option<SolveTeam> {
        let mut axes: Option<Vec<String>> = None;
        for op in ops {
            // All documents of a planned operator use the same compiler.
            if op
                .as_any()
                .and_then(|a| a.downcast_ref::<crate::planned::PlannedOperator>())
                .is_some_and(|p| p.rhs.prog.program().compiler() != earthsci_ast::Compiler::Native)
            {
                return None;
            }
            let Some(Some(a)) = op.cell_axes() else {
                return None;
            };
            axes = Some(match axes {
                None => a,
                Some(b) => b.into_iter().filter(|x| a.contains(x)).collect(),
            });
        }
        let mut best: Option<(usize, String, Vec<usize>)> = None;
        for axis in axes? {
            let Some(cell) = ops
                .iter()
                .map(|op| op.cells_over(dofs, std::slice::from_ref(&axis)))
                .reduce(|a, b| if a == b { a } else { None })
                .flatten()
            else {
                continue;
            };
            let n = cell.iter().max().map_or(0, |&c| c + 1);
            if best.as_ref().is_none_or(|b| n > b.0) {
                best = Some((n, axis, cell));
            }
        }
        let (n, axis, cell) = best?;
        let mut cells: Vec<(i32, Vec<usize>, Vec<usize>)> = (0..n)
            .map(|c| {
                (
                    i32::try_from(c + 1).unwrap_or(i32::MAX),
                    Vec::new(),
                    Vec::new(),
                )
            })
            .collect();
        for (i, (&c, &d)) in cell.iter().zip(dofs).enumerate() {
            cells[c].1.push(i);
            cells[c].2.push(d);
        }
        cells.retain(|c| !c.1.is_empty());
        (cells.len() > 1).then(|| SolveTeam {
            sets: Arc::from([axis]),
            cells,
        })
    }
}

/// A `coupled` node with algebraic operators (spec/methods.md §14).
pub struct DaeSpec<T: Scalar> {
    /// The algebraic rows over the leaf's state vector.
    pub mass: Vec<bool>,
    pub ops: Vec<Arc<dyn Operator<T>>>,
    pub info: AlgebraicInfo,
    pub init: SolveMethod,
    pub initial: Vec<f64>,
    pub pnames: Arc<[String]>,
}

// ---------------------------------------------------------------------------
// Adjoints (spec/adjoint.md §4.6, §5.10; D127)

/// The held positions of a solve record's active set (per unknown variable,
/// element positions), and which of them are at their upper bound.
pub fn held_set(
    info: &AlgebraicInfo,
    active: &BTreeMap<String, ActiveSet>,
) -> (Vec<bool>, Vec<bool>) {
    let nz = info.dofs.len();
    let (mut held, mut up) = (vec![false; nz], vec![false; nz]);
    let mut first: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, z) in info.names.iter().enumerate() {
        first.entry(z.as_str()).or_insert(i);
    }
    for (z, a) in active {
        let f = first[z.as_str()];
        for &e in &a.lower {
            held[f + e] = true;
        }
        for &e in &a.upper {
            held[f + e] = true;
            up[f + e] = true;
        }
    }
    (held, up)
}

impl<'a> Blocks<'a> {
    /// The adjoint's blocks: the plan's, else one block of every unknown.
    fn adjoint(info: &'a AlgebraicInfo) -> Blocks<'a> {
        let nz = info.dofs.len();
        let blocks: std::borrow::Cow<'a, [Vec<usize>]> = match &info.blocks {
            Some(b) => std::borrow::Cow::Borrowed(b.as_slice()),
            None => std::borrow::Cow::Owned(vec![(0..nz).collect()]),
        };
        let mut of = vec![(0, 0); nz];
        for (k, b) in blocks.iter().enumerate() {
            for (i, &q) in b.iter().enumerate() {
                of[q] = (k, i);
            }
        }
        Blocks {
            blocks,
            of: of.into(),
            names: &info.names,
            elems: info.elems().into(),
            sizes: std::borrow::Cow::Owned(unknown_sizes(info)),
            cells: None,
            block_cells: None,
            independent: false,
        }
    }
}

/// The parameters a solve's residual was evaluated with: `p` with each
/// `scale_param` action the tape records applied (spec/adjoint.md §4.6),
/// and the factor of each parameter.
pub fn recorded_scaling(
    m: &SolveMethod,
    actions: &[String],
    pnames: &[String],
    p: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut s = vec![1.0; p.len()];
    let mut k = 0;
    for a in &m.recover {
        if k >= actions.len() {
            break;
        }
        match a {
            Recover::ScaleParam { param, by, max } => {
                let Some(i) = pnames.iter().position(|x| x == param) else {
                    continue;
                };
                for _ in 0..*max {
                    if actions.get(k).map(String::as_str) != Some("scale_param") {
                        break;
                    }
                    s[i] *= by;
                    k += 1;
                }
            }
            _ => k += 1,
        }
    }
    (p.iter().zip(&s).map(|(a, b)| a * b).collect(), s)
}

/// The frozen cotangent `(m, e)` of an observed bound `name` at element `e`.
fn obs_slot(info: &AlgebraicInfo, name: &str, e: usize) -> Result<(usize, usize), Error> {
    let Some(Frozen(f)) = &info.frozen else {
        return Err(Error::Run(format!(
            "solve adjoint: the bound {name} needs the frozen documents"
        )));
    };
    let m = f
        .names()
        .iter()
        .position(|x| x == name)
        .ok_or_else(|| Error::Run(format!("solve adjoint: {name} is not a frozen observed")))?;
    Ok((m, e))
}

/// The reverse of a solve (spec/adjoint.md §4.6, D127) at its converged `z`
/// with the active set `held` (`up`: at the upper bound). One transposed
/// solve with `g_z`'s held rows the identity's gives `−μ_I` and `b̄_A`;
/// `lam` has the unknowns' cotangents zeroed (the warm start is not
/// differentiated) and `−g_uᵀμ` added on the other states; `pbar` gains
/// `−g_pᵀμ` (times `s`, the recorded scale of each parameter) and each
/// referenced bound's cotangent (times `s` likewise, since a bound is read
/// at the scaled parameters).
#[allow(clippy::too_many_arguments)]
pub fn solve_adjoint<T: Scalar>(
    r: &Residual<'_, T>,
    info: &AlgebraicInfo,
    z: &[f64],
    p: &[f64],
    held: &[bool],
    up: &[bool],
    lam: &mut [f64],
    pbar: &mut [f64],
    s: Option<&[f64]>,
) -> Result<(), Error> {
    let nz = info.dofs.len();
    let n = lam.len();
    let a = r.execution().gz_with_entries(z, p, None);
    let bl = Blocks::adjoint(info);
    let ms = block_matrices((&a[..]).into(), &[0.0], held, &bl, None)?;
    let mut nu = vec![0.0; nz];
    for (blk, mm) in bl.blocks.iter().zip(&ms) {
        let k = blk.len();
        // The transpose, column-major.
        let mut mt = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                mt[j * k + i] = mm[i * k + j];
            }
        }
        let mut lu = DenseLu::<f64>::new(k);
        if !lu.factor(&mt) {
            return Err(Error::Run(format!(
                "solve adjoint: the free block of the residual's Jacobian is singular at t = {}",
                r.t
            )));
        }
        let mut xb: Vec<f64> = blk.iter().map(|&q| lam[info.dofs[q]]).collect();
        lu.solve(&mut xb);
        for (&q, v) in blk.iter().zip(xb) {
            nu[q] = v;
        }
    }
    let mut w = vec![0.0; n];
    for i in 0..nz {
        if !held[i] {
            w[info.dofs[i]] = nu[i];
        }
    }
    let x = r.state(z);
    let wt: Vec<T> = w.iter().map(|&v| T::from_f64(v)).collect();
    let mut gx = vec![T::zero(); n];
    for op in r.ops {
        op.vjp_u(&mut gx, &x, p, r.t, &wt);
    }
    let mut zset = vec![false; n];
    for &d in &info.dofs {
        zset[d] = true;
    }
    for j in 0..n {
        if zset[j] {
            lam[j] = 0.0;
        } else {
            lam[j] += gx[j].to_f64();
        }
    }
    let xf = r.state_f64(z);
    let mut pc = vec![0.0; pbar.len()];
    for Product(v) in &info.vjp {
        v.add(&mut pc, &xf, p, r.t, &w, &[])
            .map_err(|e| Error::Run(format!("solve adjoint: the parameter product: {e}")))?;
    }
    for (k, v) in pc.into_iter().enumerate() {
        pbar[k] += s.map_or(v, |s| v * s[k]);
    }
    let mut wf = Vec::new();
    for i in 0..nz {
        if !held[i] {
            continue;
        }
        let b = if up[i] {
            &info.upper[i]
        } else {
            &info.lower[i]
        };
        match b {
            // A bound read at a scaled parameter (§15.7) carries its factor.
            Some(Bound::Param(k)) => pbar[*k] += s.map_or(nu[i], |s| nu[i] * s[*k]),
            Some(Bound::Obs(name, e)) => {
                let (m, e) = obs_slot(info, name, *e)?;
                wf.push((m, e, nu[i]));
            }
            Some(Bound::Const(_)) => {}
            None => {
                return Err(Error::Run(format!(
                    "solve adjoint: {} is recorded at a bound it does not have",
                    info.names[i]
                )));
            }
        }
    }
    if !wf.is_empty() {
        let mut pf = vec![0.0; pbar.len()];
        for Product(v) in &info.fvjp {
            v.add(&mut pf, &xf, p, r.t, &[], &wf).map_err(|e| {
                Error::Run(format!("solve adjoint: the frozen parameter product: {e}"))
            })?;
        }
        for (k, v) in pf.into_iter().enumerate() {
            pbar[k] += s.map_or(v, |s| v * s[k]);
        }
    }
    Ok(())
}

/// The implicit-function tangent of a solve (spec/adjoint.md §4.6, D127):
/// `dz_A = db_A`, `g_{I,z_I} dz_I = −(g_{I,u} du + g_{I,z_A} dz_A + g_{I,p} dp)`.
/// `g_p dp` (and an observed bound's `db`) is formed from the parameter
/// products, one evaluation per unknown, which suits the tests it is for.
#[allow(clippy::too_many_arguments)]
pub fn solve_tangent<T: Scalar>(
    r: &Residual<'_, T>,
    info: &AlgebraicInfo,
    z: &[f64],
    p: &[f64],
    held: &[bool],
    up: &[bool],
    du: &[f64],
    dp: &[f64],
) -> Result<Vec<f64>, Error> {
    let nz = info.dofs.len();
    let n = du.len();
    let xf = r.state_f64(z);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut v: Vec<f64> = du.to_vec();
    for &d in &info.dofs {
        v[d] = 0.0;
    }
    let x = r.state(z);
    let vt: Vec<T> = v.iter().map(|&a| T::from_f64(a)).collect();
    let mut jv = vec![T::zero(); n];
    for op in r.ops {
        op.jvp_u(&mut jv, &x, p, r.t, &vt);
    }
    // (−g_z with the held rows the identity's) dz = (g_u du + g_p dp on the
    // free rows, dz_A on the held ones).
    let mut rhs: Vec<f64> = info.dofs.iter().map(|&d| jv[d].to_f64()).collect();
    for i in 0..nz {
        let mut row = vec![0.0; p.len()];
        if held[i] {
            let b = if up[i] {
                &info.upper[i]
            } else {
                &info.lower[i]
            };
            rhs[i] = match b {
                Some(Bound::Param(k)) => dp[*k],
                Some(Bound::Obs(name, e)) => {
                    let (m, e) = obs_slot(info, name, *e)?;
                    for Product(f) in &info.fvjp {
                        f.add(&mut row, &xf, p, r.t, &[], &[(m, e, 1.0)])
                            .map_err(|e| Error::Run(format!("solve tangent: {e}")))?;
                    }
                    dot(&row, dp)
                }
                _ => 0.0,
            };
            continue;
        }
        let mut e = vec![0.0; n];
        e[info.dofs[i]] = 1.0;
        for Product(f) in &info.vjp {
            f.add(&mut row, &xf, p, r.t, &e, &[])
                .map_err(|e| Error::Run(format!("solve tangent: {e}")))?;
        }
        rhs[i] += dot(&row, dp);
    }
    let a = r.execution().gz_with_entries(z, p, None);
    let bl = Blocks::adjoint(info);
    linsolve(&a[..], &mut [0.0], held, &rhs, &bl, false, &[], &[], None)?
        .ok_or_else(|| Error::Run("solve tangent: the free block is singular".into()))
}

/// The frozen-tape replay of a solve at perturbed inputs (spec/adjoint.md
/// §4.6, D127): the active set held (`z_A = b_A` at `p`), Newton on the
/// free rows from `z0`, increments applied while they shrink.
pub fn replay_held<T: Scalar>(
    r: &Residual<'_, T>,
    info: &AlgebraicInfo,
    z0: &[f64],
    p: &[f64],
    held: &[bool],
    up: &[bool],
) -> Result<Vec<f64>, Error> {
    replay_held_with_entries(r, None, info, z0, p, held, up)
}

pub(crate) fn replay_held_with_entries<T: Scalar>(
    r: &Residual<'_, T>,
    entries: Option<&SolveEntries>,
    info: &AlgebraicInfo,
    z0: &[f64],
    p: &[f64],
    held: &[bool],
    up: &[bool],
) -> Result<Vec<f64>, Error> {
    let r = r.execution();
    let _invariants = r.enter_invariants(p)?;
    let obs = info.observed(&r.state_f64(z0), p, r.t)?;
    let (l, h) = info.values(p, &obs);
    let mut z = z0.to_vec();
    for i in 0..z.len() {
        if held[i] {
            z[i] = if up[i] { h[i] } else { l[i] };
        }
    }
    let bl = Blocks::adjoint(info);
    let mut prev = f64::INFINITY;
    for _ in 0..100 {
        let mut g = r.g(&z, p);
        for i in 0..g.len() {
            if held[i] {
                g[i] = 0.0;
            }
        }
        let a = r.gz_with_entries(&z, p, entries);
        let s = linsolve(&a[..], &mut [0.0], held, &g, &bl, false, &[], &[], None)?.ok_or_else(
            || {
                Error::Run(format!(
                    "solve replay: the free block is singular at t = {}",
                    r.t
                ))
            },
        )?;
        let ns = ninf(&s);
        if ns >= prev {
            break;
        }
        for (a, b) in z.iter_mut().zip(&s) {
            *a += b;
        }
        prev = ns;
        if ns == 0.0 {
            break;
        }
    }
    Ok(z)
}

#[cfg(test)]
mod rel_norm_tests {
    use super::{rel_met, Evals, HeldElements, SliceBuckets, SolveEntries, SolveMethod};
    use std::sync::Arc;

    #[test]
    fn l1_by_slices() {
        // Two slices of stride 2 (elements 0, 1 | 2, 3): change (3, 4 | 0, 0)
        // has slice 1-norms (7, 0), the value (1, 2 | 3, 4) has (3, 7):
        // 7 / √58 ≈ 0.919, against the 2-norm's 5 / √30 ≈ 0.913.
        let o = [1.0, 2.0, 3.0, 4.0];
        let prev = [-2.0, -2.0, 3.0, 4.0];
        let r = 7.0 / 58f64.sqrt();
        assert!(rel_met(&o, &prev, r * 1.000001, Some((2, 2))));
        assert!(!rel_met(&o, &prev, r * 0.999999, Some((2, 2))));
        let r2 = 5.0 / 30f64.sqrt();
        assert!(rel_met(&o, &prev, r2 * 1.000001, None));
        assert!(!rel_met(&o, &prev, r2 * 0.999999, None));
        // stride 1, count 2: slices (0, 2 | 1, 3), change 1-norms (3, 4).
        let r = 5.0 / (16f64 + 36.0).sqrt();
        assert!(rel_met(&o, &prev, r * 1.000001, Some((1, 2))));
        assert!(!rel_met(&o, &prev, r * 0.999999, Some((1, 2))));
    }

    #[test]
    fn grouped_l1_by_compacts_many_sparse_slices() {
        const SLICES: usize = 1024;
        let ordered: Vec<_> = (0..SLICES).collect();
        let mixed: Vec<_> = (0..SLICES)
            .step_by(2)
            .chain((1..SLICES).step_by(2).rev())
            .chain([0, SLICES - 1])
            .collect();
        for expected in [ordered, mixed] {
            // Sparse slice IDs spanning several radix digits, at stride 2.
            let elements: Vec<_> = expected.iter().map(|&i| 2 * (257 * i + 1)).collect();
            let buckets = SliceBuckets::new(&elements, (2, 257 * SLICES));
            assert_eq!(buckets.count, SLICES);
            assert_eq!(buckets.indices, expected);
        }
    }

    #[test]
    fn grouped_l1_by_reuses_buckets_in_global_slice_order() {
        let entries = SolveEntries::new(0);
        let held = Arc::new(HeldElements {
            cells: Arc::from([1]),
            sizes: vec![16],
            // Global slices (3, 0, 2, 3), with slice 1 unoccupied.
            elements: vec![vec![6, 9, 12, 15]],
        });
        let mut m = SolveMethod::default_initialize();
        m.rel_change = Some(0);
        m.rel_norm = Some((2, 4));
        m.rel_tol = 0.5;
        let mut ev = Evals {
            held: Some(Arc::clone(&held)),
            ..Evals::default()
        };
        let o = [1.0, 2.0, 3.0, 4.0];
        assert!(!ev.rel_met(Some(&entries), &m, &o, &[0.0; 4]));
        let layout = Arc::clone(ev.slice_buckets.as_ref().unwrap());
        assert_eq!(layout.indices, [2, 0, 1, 2]);
        assert_eq!(ev.slice_sums, [(2.0, 2.0), (3.0, 3.0), (5.0, 5.0)]);
        let buffer = ev.slice_sums.as_ptr();
        assert!(ev.rel_met(Some(&entries), &m, &o, &o));
        assert_eq!(ev.slice_sums.as_ptr(), buffer);
        assert_eq!(ev.slice_sums, [(0.0, 2.0), (0.0, 3.0), (0.0, 5.0)]);

        let mut next = Evals {
            held: Some(held),
            ..Evals::default()
        };
        assert!(next.rel_met(Some(&entries), &m, &o, &o));
        assert!(Arc::ptr_eq(next.slice_buckets.as_ref().unwrap(), &layout));
    }
}

#[cfg(test)]
mod relax_cell_tests {
    use super::{
        mid, relax_attempt, Blocks, Entries, Evals, FrozenEval, RelaxCells, RelaxEnd, RelaxNext,
        RelaxRun, RelaxSlots, SolveMethod, SolveResidual, SolveState, Values,
    };
    use std::sync::{Arc, Mutex, OnceLock};

    struct Cell;

    impl RelaxCells for Cell {
        fn n_cells(&self) -> usize {
            1
        }

        fn cell_of(&self) -> &[usize] {
            &[0, 0]
        }

        fn residual(&self, x: &[f64], _: &[f64], _: f64, cells: &[usize], g: &mut [f64]) {
            assert_eq!(cells, &[0]);
            assert_eq!(x, &[1.0, 2.0, 3.0]);
            g[0] = 1.0 + f64::from(f32::EPSILON) / 4.0;
            g[1] = -f64::from(f32::from_bits(1)) / 4.0;
        }

        fn frozen(
            &self,
            _: &[f64],
            _: &[f64],
            _: f64,
            _: &[usize],
            _: &mut [Vec<f64>],
            _: Option<&super::HeldElements>,
        ) -> Result<(), String> {
            unreachable!()
        }
    }

    #[test]
    fn residual_at_cells_uses_f32_state_and_accumulation() {
        let eps = f64::from(f32::EPSILON);
        let r = SolveResidual::<f32> {
            ops: &[],
            dofs: &[0, 2],
            u: SolveState::Values(&[0.0, 2.0 + eps / 4.0, 0.0]),
            t: 0.0,
            team: None,
        };
        let mut x = r.state_f64(&[1.0 + eps / 4.0, 3.0 + eps / 4.0]);
        let mut g = [f64::NAN; 2];
        r.g_at_cells(&Cell, &mut x, &[], &[0], &mut g);
        assert_eq!(g.map(f64::to_bits), [1.0f64.to_bits(), 0.0f64.to_bits()]);
    }

    const FIXED: f64 = 1.0 + f32::EPSILON as f64 / 4.0;

    struct TwoCells {
        names: [String; 1],
        frozen_buffers: Mutex<Vec<usize>>,
        residual_buffers: Mutex<Vec<usize>>,
    }

    impl RelaxCells for TwoCells {
        fn n_cells(&self) -> usize {
            2
        }

        fn cell_of(&self) -> &[usize] {
            &[0, 1]
        }

        fn residual(&self, x: &[f64], p: &[f64], _: f64, cells: &[usize], g: &mut [f64]) {
            assert_eq!(cells, &[0]);
            assert_eq!(x[2].to_bits(), 1.0f64.to_bits());
            self.residual_buffers
                .lock()
                .unwrap()
                .push(x.as_ptr().addr());
            g[0] = p[0];
        }

        fn frozen(
            &self,
            x: &[f64],
            _: &[f64],
            _: f64,
            cells: &[usize],
            _: &mut [Vec<f64>],
            _: Option<&super::HeldElements>,
        ) -> Result<(), String> {
            assert_eq!(cells, &[0]);
            assert_eq!(x[2].to_bits(), FIXED.to_bits());
            self.frozen_buffers.lock().unwrap().push(x.as_ptr().addr());
            // The capacity is constant and already set by the whole-domain pass.
            Ok(())
        }
    }

    impl FrozenEval for TwoCells {
        fn values(&self, x: &[f64], _: &[f64], _: f64) -> Result<Vec<Vec<f64>>, String> {
            assert_eq!(x[2].to_bits(), FIXED.to_bits());
            Ok(vec![vec![3.0]])
        }

        fn has_jacobian(&self) -> bool {
            false
        }

        fn jacobian(&self, _: &[f64], _: &[f64], _: f64) -> Result<Entries, String> {
            unreachable!()
        }

        fn jacobian_at(
            &self,
            _: &[f64],
            _: &[Vec<f64>],
            _: &[f64],
            _: f64,
        ) -> Result<Entries, String> {
            unreachable!()
        }

        fn names(&self) -> &[String] {
            &self.names
        }
    }

    /// A pass as spec/methods.md §15.9 states it over the fixed set of
    /// blocks: every one is gone over, and the mask `stopped` says whose
    /// values are kept.
    fn masked_pass(run: &mut RelaxRun, snapped: Option<bool>) -> (Option<RelaxEnd>, bool) {
        let s = Arc::clone(&run.slots);
        let nz = run.z.len();
        let off = |run: &RelaxRun, i: usize| run.stopped[s.of[i]];
        let Some(snapped) = snapped else {
            let on: Vec<usize> = (0..nz).filter(|&i| !off(run, i)).collect();
            for &i in &on {
                let (z, g) = (run.z[i], run.g[i]);
                let out = (z <= run.l[i] && g < 0.0) || (z >= run.h[i] && g > 0.0);
                run.rate[i] = if out { 0.0 } else { g };
                run.phi[i] = s.meas[i].map_or(run.rate[i], |(k, e)| run.vals[k][e]);
            }
            if !(on.iter()).all(|&i| run.rate[i].is_finite() && run.phi[i].is_finite()) {
                return (Some(RelaxEnd::NotFinite), false);
            }
            let mut any = false;
            for &i in &on {
                run.z_start[i] = run.z[i];
                if s.snap[i].is_some_and(|(k, e)| run.vals[k][e] != 0.0) && run.z[i] > run.l[i] {
                    (run.z[i], run.rate[i], run.phi[i]) = (run.l[i], 0.0, 0.0);
                    any = true;
                }
            }
            return (None, any);
        };
        let cs = if snapped {
            &run.snapped_vals
        } else {
            &run.vals
        }
        .clone();
        for (b, blk) in s.blocks.iter().enumerate() {
            let halt = (blk.iter()).any(|&i| s.stop[i].is_some_and(|(k, e)| cs[k][e] != 0.0));
            run.stopped[b] |= halt || blk.iter().all(|&i| run.phi[i].abs() <= run.tol);
        }
        if run.stopped.iter().all(|&x| x) {
            return (Some(RelaxEnd::Stopped), false);
        }
        for i in (0..nz).filter(|&i| !off(run, i)).collect::<Vec<_>>() {
            let (ph, old, f) = (run.phi[i], run.phi_old[i], run.rate[i]);
            let bar: f64 = if run.k > 1 && ph * old > 0.0 {
                (ph.abs() - old.abs()) / run.a_old[i]
            } else {
                0.0
            };
            let alpha = if bar < 0.0 {
                (3.0 * bar.max(-10.0).exp() * ph.abs()).min(0.9)
            } else if bar > 0.0 {
                ph.abs().min(0.5)
            } else {
                (ph.abs() / 3.0).min(0.5)
            };
            (run.phi_old[i], run.a_old[i]) = (ph, alpha);
            let c = s.cap[i].map(|(k, e)| cs[k][e]).unwrap();
            let step = if f > 0.0 {
                let tau = c / f;
                if tau == 0.0 {
                    0.0
                } else {
                    alpha * tau * f
                }
            } else if f < 0.0 {
                let (tau_p, tau_d) = (-c / f, -(run.z[i] - run.l[i]) / f);
                let h = if tau_p == 0.0 {
                    alpha * tau_d
                } else {
                    alpha * tau_p.min(tau_d)
                };
                h * f
            } else {
                0.0
            };
            if !step.is_finite() {
                return (Some(RelaxEnd::NotFinite), false);
            }
            run.z[i] = mid(run.l[i], run.z[i] + step, run.h[i]);
        }
        (None, false)
    }

    #[test]
    fn passes_over_the_running_blocks_are_the_masked_passes() {
        const BLOCKS: usize = 7;
        const PER: usize = 3;
        let nz = BLOCKS * PER;
        // The blocks' unknowns lie apart, two blocks to a cell but the last.
        let of: Vec<usize> = (0..nz).map(|i| i % BLOCKS).collect();
        let at = |k: usize| (0..nz).map(|i| Some((k, i))).collect::<Vec<_>>();
        for case in 0..60u64 {
            let mut x = case * 7919 + 1;
            let mut next = || {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (x >> 33) as f64 / (1u64 << 31) as f64
            };
            let slots = RelaxSlots {
                reported: vec![],
                one_block_per_cell: false,
                cap: at(0),
                meas: if case % 2 == 0 { at(1) } else { vec![None; nz] },
                snap: at(2),
                stop: at(3),
                blocks: (0..BLOCKS)
                    .map(|b| (0..nz).filter(|&i| of[i] == b).collect())
                    .collect(),
                cell_of: of.iter().map(|b| b / 2).collect(),
                of: of.clone(),
                n_cells: BLOCKS.div_ceil(2),
                read: OnceLock::new(),
                batch: OnceLock::new(),
            };
            let mut run = RelaxRun {
                k: 1,
                maxiter: 40,
                tol: 0.05,
                l: vec![0.0; nz],
                h: vec![2.0; nz],
                slots: Arc::new(slots),
                z: (0..nz).map(|_| next()).collect(),
                vals: vec![vec![0.0; nz]; 4].into(),
                g: vec![0.0; nz],
                z_start: vec![0.0; nz],
                rate: vec![0.0; nz],
                phi: vec![0.0; nz],
                stopped: vec![false; BLOCKS],
                running: (0..BLOCKS).collect(),
                on: (0..nz).collect(),
                phi_old: vec![0.0; nz],
                a_old: vec![0.0; nz],
                snapped_vals: Values::default(),
                snapped_cells: Vec::new(),
                in_snapped: Vec::new(),
                active: Vec::new(),
                cell_counts: Vec::new(),
                whole: false,
                passes: (0, 0),
            };
            run.init_active();
            run.begin_pass();
            if case == 0 {
                // A snap-free pass clears previous hits without consulting active cells.
                let mut probe = run.clone();
                probe.snapped_cells.push(0);
                probe.in_snapped[0] = true;
                probe.active.push(usize::MAX); // trap any lookup
                assert_eq!(probe.rates(), Some(false));
                assert!(probe.snapped_cells.is_empty());
                assert!(!probe.in_snapped[0]);
            }
            let mut masked = run.clone();
            let mut blocks = 0;
            loop {
                blocks += masked.stopped.iter().filter(|&&s| !s).count() as u64;
                // The cells a pass evaluates hold a block still taking passes.
                let cells: Vec<usize> = (0..BLOCKS.div_ceil(2))
                    .filter(|&c| (0..nz).any(|i| of[i] / 2 == c && !masked.stopped[of[i]]))
                    .collect();
                assert_eq!(run.active, cells);
                for &cell in &cells {
                    assert_eq!(
                        run.cell_counts[cell],
                        run.on.iter().filter(|&&i| of[i] / 2 == cell).count()
                    );
                }
                let shrink = 0.8f64.powi(run.k as i32);
                let g: Vec<f64> = (0..nz).map(|_| (2.0 * next() - 1.0) * shrink).collect();
                let vals: Vec<Vec<f64>> = vec![
                    (0..nz).map(|_| next()).collect(),
                    (0..nz).map(|_| (2.0 * next() - 1.0) * shrink).collect(),
                    (0..nz).map(|_| f64::from(next() < 0.02)).collect(),
                    (0..nz).map(|_| f64::from(next() < 0.02)).collect(),
                ];
                for r in [&mut run, &mut masked] {
                    (r.g, r.vals) = (g.clone(), vals.clone().into());
                    if case % 10 == 9 && r.k == 4 {
                        // Fails the attempt, or lies in a stopped block.
                        r.g[case as usize % nz] = f64::NAN;
                    }
                }
                let before = masked.z.clone();
                let mut next_is = run.evaluated(false);
                let (mut end, snapped) = masked_pass(&mut masked, None);
                if snapped {
                    assert_eq!(next_is, RelaxNext::Evaluate { snapped: true });
                    // Only the cells with a snapped unknown are evaluated
                    // again; the others keep the pass's values, and what
                    // `snapped_vals` holds there is not read.
                    let hit: Vec<usize> = (0..BLOCKS.div_ceil(2))
                        .filter(|&c| {
                            (0..nz).any(|i| {
                                of[i] / 2 == c && masked.z[i].to_bits() != before[i].to_bits()
                            })
                        })
                        .collect();
                    assert_eq!(run.cells(true), hit);
                    let at_snapped = |elsewhere: &dyn Fn(f64) -> f64| {
                        let of_unknown = |(i, &x): (usize, &f64)| {
                            if hit.contains(&(of[i] / 2)) {
                                x * 0.5
                            } else {
                                elsewhere(x)
                            }
                        };
                        let all = vals.iter();
                        let lists: Vec<Vec<f64>> = all
                            .map(|v| v.iter().enumerate().map(of_unknown).collect())
                            .collect();
                        Values::from(lists)
                    };
                    run.snapped_vals = at_snapped(&|_| f64::NAN);
                    masked.snapped_vals = at_snapped(&|x| x);
                    next_is = run.evaluated(true);
                }
                if end.is_none() {
                    end = masked_pass(&mut masked, Some(snapped)).0;
                }
                if end.is_none() && masked.k >= masked.maxiter {
                    end = Some(RelaxEnd::Passes);
                }
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&run.z), bits(&masked.z), "case {case} pass {}", run.k);
                assert_eq!(bits(&run.z_start), bits(&masked.z_start), "case {case}");
                assert_eq!(run.stopped, masked.stopped, "case {case}");
                match end {
                    Some(end) => {
                        assert_eq!(next_is, RelaxNext::Done(end), "case {case}");
                        assert_eq!(run.passes, (run.k as u64, blocks));
                        break;
                    }
                    None => assert_eq!(next_is, RelaxNext::Evaluate { snapped: false }),
                }
                masked.k += 1;
                assert_eq!(run.k, masked.k);
            }
        }
    }

    #[test]
    fn relax_slots_follow_options_cells_and_sizes() {
        use super::{HeldElements, RelaxBlocks, RelaxOpts, SolveEntries};
        let entries = SolveEntries::new(0);
        let mut rx = Arc::new(RelaxOpts::default());
        Arc::make_mut(&mut rx)
            .capacity
            .insert("z".into(), "a".into());
        let partition = entries.relax_blocks.get_or_init(|| RelaxBlocks {
            options: rx.clone(),
            blocks: vec![vec![0]].into(),
            of: vec![(0, 0)],
            elems: vec![1],
            sizes: [("z".into(), 2)].into(),
        });
        let bl = Blocks {
            blocks: std::borrow::Cow::Borrowed(&partition.blocks),
            of: std::borrow::Cow::Borrowed(&partition.of),
            names: &["z".into()],
            elems: std::borrow::Cow::Borrowed(&partition.elems),
            sizes: std::borrow::Cow::Borrowed(&partition.sizes),
            cells: None,
            block_cells: None,
            independent: false,
        };
        let names = ["a".into(), "b".into()];
        let mut held = HeldElements {
            cells: vec![0, 1].into(),
            sizes: vec![2, 2],
            elements: vec![vec![0, 1]; 2],
        };
        let resolve = |rx: &Arc<RelaxOpts>, held: &HeldElements| {
            let build = |entries| {
                RelaxSlots::resolve(entries, &bl, rx, &names, &held.sizes, Some(held)).unwrap()
            };
            let cached = build(Some(&entries));
            assert_eq!(cached.cap, build(None).cap);
            assert!(Arc::ptr_eq(&cached.blocks, &partition.blocks));
            cached
        };
        let first = resolve(&rx, &held);
        assert_eq!(first.cap, [Some((0, 1))]);
        held.cells = vec![0, 1].into();
        assert!(Arc::ptr_eq(&first, &resolve(&rx, &held)));
        Arc::make_mut(&mut rx)
            .capacity
            .insert("z".into(), "b".into());
        assert_eq!(resolve(&rx, &held).cap, [Some((1, 1))]);
        held.cells = vec![1].into();
        held.elements = vec![vec![1]; 2];
        assert_eq!(resolve(&rx, &held).cap, [Some((1, 0))]);
        held.sizes[1] = 3;
        for cache in [Some(&entries), None] {
            assert!(
                matches!(RelaxSlots::resolve(cache, &bl, &rx, &names, &held.sizes, Some(&held)),
                Err(super::Error::Config(e)) if e.contains("has 3 elements"))
            );
        }
    }

    #[test]
    fn relax_f32_preserves_fixed_state_across_selected_cell_passes() {
        let cells = TwoCells {
            names: ["capacity".into()],
            frozen_buffers: Mutex::default(),
            residual_buffers: Mutex::default(),
        };
        let bl = Blocks {
            blocks: vec![vec![0], vec![1]].into(),
            of: vec![(0, 0), (1, 0)].into(),
            names: &["z".into(), "z".into()],
            elems: vec![0, 1].into(),
            sizes: std::borrow::Cow::Owned([("z".into(), 2)].into()),
            cells: Some(&cells),
            block_cells: None,
            independent: false,
        };
        let r = SolveResidual::<f32> {
            ops: &[Arc::new(crate::toy::Source)],
            dofs: &[0, 1],
            u: SolveState::Values(&[0.0, 0.0, FIXED]),
            t: 0.0,
            team: None,
        };
        let m = SolveMethod::from_json(
            &serde_json::json!({"relax": {"capacity": {"z": "capacity"}}, "maxiter": 3}),
            "relax_f32",
        )
        .unwrap();
        // Source drives cell 0 to its upper bound in two steps. Cell 1
        // has zero residual and stops on the whole-domain pass.
        let result = relax_attempt(
            &r,
            None,
            Some(&cells),
            &bl,
            &[0.0, 0.0],
            &[1.0],
            &m,
            &[0.0, 0.0],
            &[2.0, 2.0],
            &mut Vec::new(),
            &mut Evals::default(),
        )
        .unwrap();
        assert_eq!(result, (vec![2.0, 0.0], true, 3));
        let frozen_buffers = cells.frozen_buffers.lock().unwrap();
        let residual_buffers = cells.residual_buffers.lock().unwrap();
        assert_eq!(frozen_buffers.len(), 2);
        assert_eq!(*residual_buffers, *frozen_buffers);
        assert_eq!(frozen_buffers[0], frozen_buffers[1]);
    }
}

/// Built once per grouped operator. The reverse Jacobian lookup has the
/// original operator's length, but only the group's entries are touched.
pub(crate) struct RestrictionIndex {
    positions: HashMap<usize, Vec<usize>>,
    blocks: Vec<Vec<usize>>,
    elems: Vec<usize>,
    new_of: Vec<Option<usize>>,
}

impl RestrictionIndex {
    pub(crate) fn new(info: &AlgebraicInfo) -> Self {
        let mut positions = HashMap::<usize, Vec<usize>>::with_capacity(info.dofs.len());
        for (i, &d) in info.dofs.iter().enumerate() {
            positions.entry(d).or_default().push(i);
        }
        let mut blocks = Vec::new();
        if let Some(bs) = &info.blocks {
            blocks.resize_with(info.dofs.len(), Vec::new);
            for (k, block) in bs.iter().enumerate() {
                for &i in block {
                    if let Some(adjacent) = blocks.get_mut(i) {
                        adjacent.push(k);
                    }
                }
            }
        }
        Self {
            positions,
            blocks,
            elems: info.elems(),
            new_of: vec![None; info.dofs.len()],
        }
    }
}

#[test]
fn restriction_indexes_sparse_dofs_and_overlapping_blocks() {
    let info = AlgebraicInfo {
        dofs: vec![90, 4, 90, 20],
        names: vec!["x".into(); 4],
        lower: vec![None; 4],
        upper: vec![None; 4],
        blocks: Some(vec![vec![2, 3], vec![1], vec![3, 0]]),
        ..AlgebraicInfo::concat(&[])
    };
    let mut index = RestrictionIndex::new(&info);
    // Check the lookup structures directly since allocation counts miss tree searches.
    let positions: &HashMap<_, _> = &index.positions;
    assert_eq!(positions[&90], [0, 2]);
    assert_eq!(index.blocks[3], [0, 2]);
    let group = index.restrict(&info, &[20, 90].into()).unwrap();
    assert_eq!(group.dofs, [90, 90, 20]);
    assert_eq!(group.blocks.unwrap(), [vec![1, 2], vec![2, 0]]);
}

/// An operator's unknowns restricted to a subcycle's group (spec/methods.md
/// §18.1, D196): the unknowns at the DOFs `keep`, in their order, with
/// their bounds, element indices and the blocks among them (a block the
/// group splits is refused), and the frozen documents with their
/// Jacobian's positions renumbered. The parameter products are dropped: a
/// run with an adjoint refuses the subcycle.
pub fn restrict_info(
    info: &AlgebraicInfo,
    keep: &std::collections::BTreeSet<usize>,
) -> Result<AlgebraicInfo, String> {
    RestrictionIndex::new(info).restrict(info, keep)
}

impl RestrictionIndex {
    pub(crate) fn restrict(
        &mut self,
        info: &AlgebraicInfo,
        keep: &std::collections::BTreeSet<usize>,
    ) -> Result<AlgebraicInfo, String> {
        let mut pos: Vec<_> = keep
            .iter()
            .filter_map(|d| self.positions.get(d))
            .flatten()
            .copied()
            .collect();
        if pos.is_empty() {
            return Err("the group holds none of its unknowns".into());
        }
        pos.sort_unstable();
        let mut block_cells = None;
        let blocks = if let Some(bs) = &info.blocks {
            let selected: std::collections::BTreeSet<_> = pos
                .iter()
                .flat_map(|&i| self.blocks[i].iter().copied())
                .collect();
            let mut out = Vec::with_capacity(selected.len());
            for &k in &selected {
                let block = bs[k]
                    .iter()
                    .map(|i| pos.binary_search(i).ok())
                    .collect::<Option<Vec<_>>>()
                    .ok_or("one of its blocks lies in two groups")?;
                out.push(block);
            }
            block_cells = info.block_cells.as_ref().map(|bc| BlockCells {
                sets: Arc::clone(&bc.sets),
                cells: selected
                    .iter()
                    .filter_map(|&k| bc.cells.get(k).cloned())
                    .collect(),
                evaluable: bc.evaluable,
            });
            Some(out)
        } else {
            None
        };
        let frozen = info.frozen.as_ref().map(|Frozen(f)| {
            for (k, &i) in pos.iter().enumerate() {
                self.new_of[i] = Some(k);
            }
            let points = f.select_jacobian(&pos, &self.new_of);
            for &i in &pos {
                self.new_of[i] = None;
            }
            Frozen(Arc::new(RestrictedFrozen {
                inner: Arc::clone(f),
                points,
                pos: pos.clone(),
                local: OnceLock::new(),
                held: OnceLock::new(),
            }) as Arc<dyn FrozenEval>)
        });
        let pick = |v: &[Option<Bound>]| pos.iter().map(|&i| v[i].clone()).collect();
        Ok(AlgebraicInfo {
            dofs: pos.iter().map(|&i| info.dofs[i]).collect(),
            names: pos.iter().map(|&i| info.names[i].clone()).collect(),
            lower: pick(&info.lower),
            upper: pick(&info.upper),
            frozen,
            blocks,
            doc: info.doc.clone(),
            extents: info.extents.clone(),
            vjp: Vec::new(),
            fvjp: Vec::new(),
            relax_cells: None,
            block_cells,
            elems: Some(pos.iter().map(|&i| self.elems[i]).collect()),
        })
    }
}

/// Frozen documents whose Jacobian is over a group's unknowns: those at the
/// positions `pos` (entries at other positions dropped).
struct RestrictedFrozen {
    inner: Arc<dyn FrozenEval>,
    /// Ascending; as long as the group, not as the domain.
    pos: Vec<usize>,
    /// Only full evaluations need to translate global Jacobian entries.
    local: OnceLock<HashMap<usize, usize>>,
    points: Option<Vec<(usize, usize, usize)>>,
    /// The elements held at the group's cells, found by its first solve.
    held: OnceLock<Arc<HeldElements>>,
}

impl RestrictedFrozen {
    fn local(&self) -> &HashMap<usize, usize> {
        self.local.get_or_init(|| {
            self.pos
                .iter()
                .enumerate()
                .map(|(i, &old)| (old, i))
                .collect()
        })
    }

    fn renumber(&self, a: Entries) -> Entries {
        let local = self.local();
        let new = |i| local.get(&i).copied();
        a.into_iter()
            .filter_map(|((r, c), v)| Some(((new(r)?, new(c)?), v)))
            .collect()
    }
}

impl FrozenEval for RestrictedFrozen {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        self.inner.as_any()
    }

    fn forcing_refresh_times(&self) -> &[f64] {
        self.inner.forcing_refresh_times()
    }

    fn values(&self, x: &[f64], p: &[f64], t: f64) -> Result<Vec<Vec<f64>>, String> {
        self.inner.values(x, p, t)
    }

    fn limit_value(
        &self,
        x: &dyn Fn(usize) -> f64,
        n: usize,
        p: &[f64],
        t: f64,
        g: usize,
    ) -> Result<(usize, Option<f64>), String> {
        self.inner.limit_value(x, n, p, t, g)
    }

    fn values_by(
        &self,
        x: &dyn Fn(usize) -> f64,
        n: usize,
        p: &[f64],
        t: f64,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.inner.values_by(x, n, p, t)
    }

    fn convergence_elements(&self, observed: usize) -> Option<Vec<bool>> {
        self.inner.convergence_elements(observed)
    }

    fn held_elements(&self) -> Option<Arc<HeldElements>> {
        if let Some(h) = self.held.get() {
            if crate::planned::scope_is(&h.cells) {
                return Some(Arc::clone(h));
            }
        }
        let h = self.inner.held_elements()?;
        let _ = self.held.set(Arc::clone(&h));
        Some(h)
    }

    fn values_held(
        &self,
        held: &HeldElements,
        x: &dyn Fn(usize) -> f64,
        residual: Option<&[usize]>,
        p: &[f64],
        t: f64,
    ) -> Result<ValuesWithResidual, String> {
        self.inner.values_held(held, x, residual, p, t)
    }

    fn values_held_into(
        &self,
        held: &HeldElements,
        x: &dyn Fn(usize) -> f64,
        residual: Option<&[usize]>,
        p: &[f64],
        t: f64,
        vals: &mut Vec<Vec<f64>>,
        g: &mut Vec<f64>,
    ) -> Result<bool, String> {
        (self.inner).values_held_into(held, x, residual, p, t, vals, g)
    }

    fn has_jacobian(&self) -> bool {
        self.inner.has_jacobian()
    }

    fn jacobian(&self, x: &[f64], p: &[f64], t: f64) -> Result<Entries, String> {
        Ok(self.renumber(self.inner.jacobian(x, p, t)?))
    }

    fn jacobian_at(
        &self,
        x: &[f64],
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
    ) -> Result<Entries, String> {
        Ok(self.renumber(self.inner.jacobian_at(x, frozen, p, t)?))
    }

    fn jacobian_into(
        &self,
        at: FrozenJacobian<'_>,
        p: &[f64],
        t: f64,
        out: &mut JacobianEntries,
    ) -> Result<(), String> {
        match at {
            FrozenJacobian::Held(x, held, o) => self.inner.jacobian_selected_into(
                x,
                held,
                o,
                p,
                t,
                self.points.as_deref().expect("selected points"),
                out,
            ),
            FrozenJacobian::Full(..) => {
                self.inner.jacobian_into(at, p, t, out)?;
                let local = self.local();
                out.sorted.retain_mut(|((row, col), _)| {
                    let (Some(&r), Some(&c)) = (local.get(row), local.get(col)) else {
                        return false;
                    };
                    (*row, *col) = (r, c);
                    true
                });
                Ok(())
            }
        }
    }

    fn jacobian_at_cells(&self) -> bool {
        self.points.is_some() && self.inner.jacobian_at_cells()
    }

    fn jacobian_held(
        &self,
        x: &dyn Fn(usize) -> f64,
        held: &HeldElements,
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
    ) -> Result<Entries, String> {
        self.inner.jacobian_selected(
            x,
            held,
            frozen,
            p,
            t,
            self.points.as_deref().expect("selected points"),
        )
    }

    fn names(&self) -> &[String] {
        self.inner.names()
    }

    fn gives_residual(&self) -> bool {
        self.inner.gives_residual()
    }

    fn values_with_residual(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        dofs: &[usize],
    ) -> Result<ValuesWithResidual, String> {
        self.inner.values_with_residual(x, p, t, dofs)
    }

    fn relax_cells(
        &self,
        residual: Option<&dyn std::any::Any>,
        dofs: &[usize],
        names: &[String],
        elems: &[usize],
        sets: &[String],
    ) -> Result<Option<Arc<dyn RelaxCells>>, String> {
        self.inner.relax_cells(residual, dofs, names, elems, sets)
    }
}

/// What a solve holds by reference while its evaluations write (the state in
/// place, the shared frozen observeds, the parameters' version): each test
/// fails if a write reaches a value held from before it.
#[cfg(test)]
mod held_references {
    use super::*;

    #[test]
    fn a_write_into_a_holders_values_leaves_the_kept_evaluation() {
        let mut ev = Evals::default();
        ev.keep(&[1.0], None, Some(vec![vec![1.0, 2.0]].into()));
        let mut taken = ev.at(&[1.0]).unwrap().vals.clone().unwrap();
        // As a pass at cells writes its cells' elements.
        taken.writable()[0][1] = 9.0;
        assert_eq!(
            **ev.at(&[1.0]).unwrap().vals.as_ref().unwrap(),
            [vec![1.0, 2.0]]
        );
        assert_eq!(*taken, [vec![1.0, 9.0]]);
    }

    #[test]
    fn changed_parameters_are_not_served_the_evaluation_before() {
        let mut ev = Evals::default();
        ev.keep(&[1.0], Some(&[3.0]), Some(Values::default()));
        assert!(ev.has_vals(&[1.0]) && !ev.has_vals(&[2.0]));
        // -0.0 and 0.0 are different iterates.
        assert!(!ev.has_vals(&[-1.0]));
        ev.parameters_changed();
        assert!(!ev.has_vals(&[1.0]));
        assert!(ev.at(&[1.0]).is_none());
        // What is kept now replaces it.
        ev.keep(&[1.0], Some(&[4.0]), None);
        assert_eq!(ev.at(&[1.0]).unwrap().g(), Some(&[4.0][..]));
        assert!(!ev.has_vals(&[1.0]));
    }

    #[test]
    fn a_state_in_place_changes_only_at_the_unknowns_and_is_restored() {
        let outputs = OutputPool::default();
        let mut model = vec![1.0, 2.0, 3.0, 4.0];
        let at = InPlace::new(&mut model, &[1, 3], &outputs);
        let r = SolveResidual::<f64> {
            ops: &[],
            dofs: &[1, 3],
            u: SolveState::InPlace(&at),
            t: 0.0,
            team: None,
        };
        r.at_state(&[20.0, 40.0], |x| assert_eq!(x, [1.0, 20.0, 3.0, 40.0]));
        // A second evaluation sees its own unknowns only.
        r.at_state(&[21.0, 41.0], |x| assert_eq!(x, [1.0, 21.0, 3.0, 41.0]));
        assert_eq!(r.state_f64(&[5.0, 6.0]), [1.0, 5.0, 3.0, 6.0]);
        // The residual starts at zero at the unknowns whatever the shared
        // buffer held.
        outputs.outputs.give(vec![7.0; 4]);
        assert_eq!(r.g(&[21.0, 41.0], &[]), [0.0, 0.0]);
        at.restore();
        assert_eq!(model, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn in_place_f32_frozen_reader_preserves_trial_precision() {
        let mut model = [1.0f32, 2.0];
        let outputs = OutputPool::default();
        let at = InPlace::new(&mut model, &[1], &outputs);
        let r = SolveResidual {
            ops: &[],
            dofs: &[1],
            u: SolveState::InPlace(&at),
            t: 0.0,
            team: None,
        };
        let trial = 3.0 + f64::from(f32::EPSILON) / 4.0;
        r.at_state(&[trial], |x| assert_eq!(x, [1.0, 3.0]));
        r.read_state(&[trial], |read| {
            assert_eq!([read(0), read(1)], [1.0, trial])
        });
        at.restore();
        assert_eq!(model, [1.0, 2.0]);
    }

    #[test]
    fn in_place_f32_frozen_reader_reuses_sparse_trial_positions() {
        let mut model = [1.0f32; 257];
        let outputs = OutputPool::default();
        let dofs = [2, 130, 256];
        let at = InPlace::new(&mut model, &dofs, &outputs);
        let r = SolveResidual {
            ops: &[],
            dofs: &dofs,
            u: SolveState::InPlace(&at),
            t: 0.0,
            team: None,
        };
        assert!(at.trial_positions.get().is_none());
        let precise = 3.0 + f64::from(f32::EPSILON) / 4.0;
        r.read_state(&[4.0, precise, 5.0], |read| {
            assert_eq!(
                [read(256), read(130), read(129), read(2)],
                [5.0, precise, 1.0, 4.0]
            );
        });
        let positions = at.trial_positions.get().unwrap();
        assert_eq!(positions.len(), dofs.len());
        r.read_state(&[6.0, 7.0], |read| {
            assert_eq!(
                [read(256), read(130), read(129), read(2)],
                [1.0, 7.0, 1.0, 6.0]
            );
        });
        assert!(std::ptr::eq(at.trial_positions.get().unwrap(), positions));
    }

    #[test]
    #[should_panic(expected = "outside the solve's group")]
    fn an_element_outside_the_group_is_refused() {
        let held = HeldElements {
            cells: Arc::from([2]),
            sizes: vec![3],
            elements: vec![vec![1]],
        };
        let (names, vals) = (["o".to_string()], [vec![5.0]]);
        let v = FrozenValues {
            names: &names,
            vals: &vals,
            held: Some(&held),
        };
        assert_eq!((v.size(0), v.at(0, 1)), (3, 5.0));
        v.at(0, 0);
    }
}

/// The buffers a node's solves take and give back hold what fresh ones would.
#[cfg(test)]
mod kept_buffers {
    use super::*;

    #[test]
    fn restricted_full_jacobians_reuse_local_positions() {
        struct Full;
        impl FrozenEval for Full {
            fn names(&self) -> &[String] {
                &[]
            }

            fn values(&self, _: &[f64], _: &[f64], _: f64) -> Result<Vec<Vec<f64>>, String> {
                Ok(vec![])
            }

            fn has_jacobian(&self) -> bool {
                true
            }

            fn jacobian(&self, x: &[f64], p: &[f64], t: f64) -> Result<Entries, String> {
                self.jacobian_at(x, &[], p, t)
            }

            fn jacobian_at(
                &self,
                x: &[f64],
                _: &[Vec<f64>],
                _: &[f64],
                _: f64,
            ) -> Result<Entries, String> {
                Ok(Entries::from([
                    ((0, 1), 1.0),
                    ((1, 2), 2.0),
                    ((3, 1), x[3]),
                ]))
            }
        }

        let group = RestrictedFrozen {
            inner: Arc::new(Full),
            pos: vec![1, 3],
            local: OnceLock::new(),
            points: None,
            held: OnceLock::new(),
        };
        let mut out = JacobianEntries::default();
        for (v, frozen) in [(4.0, None), (5.0, Some(&[][..]))] {
            out.sorted.clear();
            let x = [0.0, 0.0, 0.0, v];
            group
                .jacobian_into(FrozenJacobian::Full(&x, frozen), &[], 0.0, &mut out)
                .unwrap();
            assert_eq!(out.sorted, [((1, 0), v)]);
            assert_eq!(group.local.get().unwrap().len(), 2);
        }
    }

    #[test]
    fn a_refilled_jacobian_holds_the_sums_of_a_tree() {
        let node = SolveEntries::new(0);
        // Keys out of order and repeated; values whose sum depends on the
        // order, and a lone -0.0, which a sum from zero makes 0.0.
        let first = [
            ((1, 0), 1e16),
            ((0, 2), -0.0),
            ((1, 0), 1.0),
            ((0, 0), 0.1),
            ((1, 0), -1e16),
        ];
        let changed = [
            ((256, 1), 0.5),
            ((1, 256), 1e16),
            ((1, 1), -0.0),
            ((1, 256), -1e16),
            ((1, 256), 1.0),
        ];
        let other = [((2, 2), 3.0), ((0, 2), 0.5), ((2, 2), 0.25)];
        let bits = |e: &[((usize, usize), f64)]| -> Vec<_> {
            e.iter().map(|&(k, v)| (k, v.to_bits())).collect()
        };
        let mut buffer = std::ptr::null();
        // The same keys with other values, other keys, and the first again.
        for (case, terms) in [&first[..], &first[..], &changed[..], &other[..], &first[..]]
            .into_iter()
            .enumerate()
        {
            let scale = 1.0 + case as f64;
            let mut a = FormedEntries::empty(Some(&node));
            a.of.terms.clear();
            let mut tree = Entries::new();
            for &(k, v) in terms {
                a.of.terms.push((k, v * scale));
                *tree.entry(k).or_insert(0.0) += v * scale;
            }
            a.of.sum();
            let tree: EntryList = tree.into_iter().collect();
            assert_eq!(bits(&a), bits(&tree), "case {case}");
            if case > 0 {
                assert_eq!(a.as_ptr(), buffer, "case {case} took another buffer");
            }
            buffer = a.as_ptr();
            // What a solve drops from its copy does not reach the next.
            a.retain(|&((row, _), _)| row == 0);
        }
        assert_eq!(node.jacobians.0.lock().unwrap().len(), 1);
    }

    #[test]
    fn relaxed_picard_reuses_two_independent_point_buffers() {
        let node = SolveEntries::new(0);
        let points = [(0, 1, 1), (1, 0, 0), (2, 1, 1)];
        let form = |du: &[f64]| {
            let mut a = FormedEntries::empty(Some(&node));
            a.of.points(&points, du);
            a
        };
        let mut previous = None;
        for x in [1.0, 2.0] {
            let current = form(&[x, 3.0, 4.0]);
            let relaxed = form(&[5.0, x, 6.0]);
            assert_eq!(current[..], [((0, 0), 3.0), ((1, 1), x + 4.0)]);
            assert_eq!(relaxed[..], [((0, 0), x), ((1, 1), 11.0)]);
            let mut buffers = [current.of.terms.as_ptr(), relaxed.of.terms.as_ptr()];
            buffers.sort();
            if let Some(old) = previous {
                assert_eq!(buffers, old);
            }
            previous = Some(buffers);
        }
    }

    #[test]
    fn value_lists_return_when_the_last_holder_lets_go() {
        let node = SolveEntries::new(0);
        let spare = || node.values.0.lock().unwrap().len();
        let fill = |x: f64| {
            Values::filled(Some(&node.values), |v| {
                v.observeds.resize_with(1, Vec::new);
                v.observeds[0].clear();
                v.observeds[0].push(x);
                Ok::<_, String>(())
            })
            .unwrap()
        };
        let kept = fill(1.0);
        let mut written = kept.clone();
        written.writable()[0][0] = 2.0;
        assert_eq!((kept[0][0], written[0][0]), (1.0, 2.0));
        let second = kept.clone();
        drop(kept);
        assert_eq!(spare(), 0);
        drop(second);
        drop(written);
        assert_eq!(spare(), 2);
        // Two are never more than were in use at once.
        drop((fill(3.0), fill(4.0)));
        assert_eq!(spare(), 2);
    }

    /// A capacity of 3 for the one unknown, except beyond `p[1]`, where the
    /// evaluation fails.
    struct Capacity([String; 1]);

    impl FrozenEval for Capacity {
        fn values(&self, x: &[f64], p: &[f64], _: f64) -> Result<Vec<Vec<f64>>, String> {
            (x[0] <= p[1])
                .then(|| vec![vec![3.0]])
                .ok_or_else(|| "beyond".to_string())
        }

        fn has_jacobian(&self) -> bool {
            false
        }

        fn jacobian(&self, _: &[f64], _: &[f64], _: f64) -> Result<Entries, String> {
            unreachable!()
        }

        fn jacobian_at(
            &self,
            _: &[f64],
            _: &[Vec<f64>],
            _: &[f64],
            _: f64,
        ) -> Result<Entries, String> {
            unreachable!()
        }

        fn names(&self) -> &[String] {
            &self.0
        }
    }

    #[test]
    fn what_a_solve_works_in_returns_to_the_node_however_it_ends() {
        let info = AlgebraicInfo {
            dofs: vec![0],
            names: vec!["z".into()],
            lower: vec![Some(Bound::Const(0.0))],
            upper: vec![Some(Bound::Const(2.0))],
            frozen: Some(Frozen(Arc::new(Capacity(["capacity".into()])))),
            extents: [("z".to_string(), vec![1])].into(),
            ..AlgebraicInfo::concat(&[])
        };
        let method = |maxiter: usize, recover: Value| {
            let m = serde_json::json!({"relax": {"capacity": {"z": "capacity"}},
                "maxiter": maxiter, "recover": recover});
            SolveMethod::from_json(&m, "kept").unwrap()
        };
        let none = || serde_json::json!([]);
        let back = || serde_json::json!(["revert_warm_start"]);
        let r = SolveResidual::<f64> {
            ops: &[Arc::new(crate::toy::Source)],
            dofs: &[0],
            u: SolveState::Values(&[0.0]),
            t: 0.0,
            team: None,
        };
        let node = SolveEntries::new(1);
        let solve = |m: &SolveMethod, beyond: f64| {
            let p = [1.0, beyond];
            let start = [2.0];
            run_solve_with_entries(
                &r,
                Some(&node),
                &info,
                &p,
                &[],
                m,
                &[0.0],
                &start,
                "kept",
                None,
            )
            .map(|o| (o.ok, o.z.clone(), o.recover.len()))
        };
        // The first solve makes what the later ones work in.
        assert_eq!(
            solve(&method(9, none()), 9.0).unwrap(),
            (true, vec![2.0], 0)
        );
        fn one<B>(spare: &Spare<B>) -> usize {
            spare.0.lock().unwrap().len()
        }
        let run = || &*node.runs.0.lock().unwrap()[0] as *const RelaxRun;
        let first = run();
        let check = |how: &str| {
            let kept = [
                one(&node.bounds),
                one(&node.evals),
                one(&node.runs),
                one(&node.outcomes),
            ];
            assert_eq!((kept, run()), ([1; 4], first), "{how}");
        };
        check("solved");
        assert!(!solve(&method(1, none()), 9.0).unwrap().0);
        check("not converged");
        assert!(solve(&method(9, none()), 1.0).is_err());
        check("an evaluation of a pass failed");
        assert!(solve(&method(9, none()), -1.0).is_err());
        check("the evaluation of the bounds failed");
        assert_eq!(
            solve(&method(1, back()), 9.0).unwrap(),
            (true, vec![2.0], 1)
        );
        check("recovered");
        // The values of an evaluation return too, and no more than were taken.
        let lists = one(&node.values);
        for _ in 0..3 {
            solve(&method(9, none()), 9.0).unwrap();
        }
        assert!(lists > 0 && one(&node.values) == lists);
    }
}
