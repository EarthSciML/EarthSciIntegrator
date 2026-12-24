//! The operator interface (spec/operator-interface.md).
//!
//! Binding of the spec's names (§5): the spec's call `rhs(out, u, p, t)` is
//! [`Operator::rhs`], and likewise `jvp_u`, `vjp_u`, `vjp_p`, `jac`, `ft`,
//! `hess_u`, `hess_p`, `ft_vjp_u`, `ft_vjp_p`; a map's `apply`, `map_vjp`
//! and `map_jvp` are [`MapOperator::apply`], [`MapOperator::map_vjp`] and
//! [`MapOperator::map_jvp`]. `u`-shaped arguments and outputs have the state
//! element type `T`; `p`-shaped ones are `f64`; `t` and `Δ` are `f64`.
//!
//! Every call except `apply` **accumulates** into its output (§3). An
//! operator holds no state between calls, so it is `Send + Sync` and one
//! object may serve several threads at once (U4).
//!
//! Every operator is defined over the full model state vector (its length
//! is the problem's `N`); [`Operator::writes`] says which DOFs it writes. A
//! leaf's state vector is the union of its operators' writes (§1, §8.2;
//! architecture §3.2 pass 3): the leaf advances only those DOFs, and every
//! other state is a constant of the leaf ([`crate::leaf::Bound`]).

use crate::{Error, Scalar};

/// The layout and Jacobian structure (§2) and the matrix storage `jac`
/// accumulates into (§4) live in the solvers crate, beside the linear
/// solvers that read them.
use earthsci_integrator_solvers::linalg::ColumnVar;
pub use earthsci_integrator_solvers::linalg::{MatrixStorage, Structure};

/// An operator's entries among a fixed set of DOFs, as `(entry, row
/// position, column position)`, found at the first
/// [`jac_entries_in`](Operator::jac_entries_in) call over that set and kept
/// by its owner (a solve node, one per operator) for every later call: the
/// DOFs of a solve node are fixed when the schedule is built. Inside a
/// cell scope (`crate::planned::CellScope`) a call visits only the entries
/// whose row lies at one of the scope's cells, through the entries by cell
/// over the scope's sets, kept here too.
#[derive(Debug, Default)]
pub struct EntrySelection {
    /// Every entry among the DOFs, in the operator's order.
    pub whole: std::sync::OnceLock<Vec<(usize, usize, usize)>>,
    /// Per set of cell axes a scope gave: the entries by their row's cell,
    /// or `None` when the operator has no cells over those axes.
    pub by_cell: std::sync::Mutex<Vec<ByCell>>,
}

/// A set of cell axes and the entries by cell over them, if the operator
/// has cells over those axes ([`EntrySelection::by_cell`]).
pub type ByCell = (
    std::sync::Arc<[String]>,
    Option<std::sync::Arc<CellEntries>>,
);

/// An operator's entries among a solve's DOFs by their row's cell over some
/// cell axes ([`EntrySelection::by_cell`]).
#[derive(Debug)]
pub struct CellEntries {
    /// The axes' extents.
    pub extents: Vec<usize>,
    /// By cell (column-major position over the axes), the entries whose row
    /// lies there, in the operator's order.
    pub cells: std::collections::HashMap<usize, Vec<(usize, usize, usize)>>,
}

/// What an operator's [`jac_over`](Operator::jac_over) keeps between calls
/// for one leaf. The leaf owns it, one per operator, and passes the same
/// one to every call, so an operator, which holds no state of its own,
/// computes what depends only on the leaf's DOFs once (§4, §8.3). It
/// starts empty.
#[derive(Debug, Default)]
pub struct JacOverScratch<T> {
    /// The default `jac_over`'s storage of the operator's structure over
    /// the model state, cleared and refilled at each call.
    pub model: Option<MatrixStorage<T>>,
    /// An operator's entries at the leaf's rows and columns, as
    /// `(entry, leaf row, leaf column)`, for one that knows them (a plan's).
    pub points: Option<Vec<(usize, usize, usize)>>,
}

/// Adds the entries of `m`, storage over the model state, at the rows and
/// columns `dofs` (ascending) into `out`, storage over the state vector the
/// model state at `dofs` makes: leaf index `i` is model DOF `dofs[i]`. Only
/// the entries `out` can hold are read, so a `block_diagonal` `out` takes
/// each of its cells' blocks.
pub fn add_restricted<T: crate::Scalar>(
    out: &mut MatrixStorage<T>,
    m: &MatrixStorage<T>,
    d: &[usize],
) {
    match out {
        MatrixStorage::SparseBlock(a) => {
            a.add_structural_block_entries(|r, c| m.get_stored(d[r], d[c]));
        }
        MatrixStorage::Dense { n, .. } => {
            let n = *n;
            for b in 0..n {
                for a in 0..n {
                    let v = m.get(d[a], d[b]);
                    if v != T::zero() {
                        out.add(a, b, v);
                    }
                }
            }
        }
        MatrixStorage::Banded { layout, .. } => {
            // Only each column's band and border blocks, the couplings and
            // the decoupled diagonal: O(N·(kl + ku + 1 + b)) reads, not N².
            let layout = layout.clone();
            let (mloc, kl, ku) = (layout.m(), layout.kl(), layout.ku());
            let mut put = |a: usize, b: usize| {
                let v = m.get(d[a], d[b]);
                if v != T::zero() {
                    out.add(a, b, v);
                }
            };
            for col in 0..layout.ncols() {
                for c in 0..mloc {
                    let b = layout.dof(col, c);
                    for r in c.saturating_sub(ku)..(c + kl + 1).min(mloc) {
                        put(layout.dof(col, r), b);
                    }
                }
            }
            // Each column's border blocks (D191), dense.
            for col in 0..layout.ncols() {
                for i in 0..layout.border() {
                    let a = layout.border_dof(col, i);
                    for l in 0..mloc {
                        let b = layout.dof(col, l);
                        put(b, a);
                        put(a, b);
                    }
                    for j in 0..layout.border() {
                        put(a, layout.border_dof(col, j));
                    }
                }
            }
            for &(a, b) in layout.couplings() {
                put(a, b);
            }
            for &a in layout.decoupled() {
                put(a, a);
            }
        }
        MatrixStorage::CellBlock { layout, .. } => {
            // Only the cell blocks' entries (D179).
            let layout = layout.clone();
            for blk in layout.blocks() {
                for &b in blk {
                    for &a in blk {
                        let v = m.get(d[a], d[b]);
                        if v != T::zero() {
                            out.add(a, b, v);
                        }
                    }
                }
            }
        }
        MatrixStorage::StaticBlock {
            ncells,
            pattern,
            data,
        } => {
            let nc = *ncells;
            for (slot, (i, j)) in pattern.entries().enumerate() {
                for c in 0..nc {
                    let v = m.get(d[i * nc + c], d[j * nc + c]);
                    if v != T::zero() {
                        data[slot * nc + c] += v;
                    }
                }
            }
        }
        MatrixStorage::BlockDiagonal { ncells, n, .. } => {
            let (nc, n) = (*ncells, *n);
            for i in 0..n {
                for j in 0..n {
                    for c in 0..nc {
                        let v = m.get(d[i * nc + c], d[j * nc + c]);
                        if v != T::zero() {
                            out.add(i * nc + c, j * nc + c, v);
                        }
                    }
                }
            }
        }
    }
}

/// A column operator's uniform columns over a leaf's state vector (D131).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnOver {
    pub axis: String,
    pub ncols: usize,
    pub n: usize,
    pub nv: usize,
    pub stride: usize,
}

/// A column operator's variables over a leaf's state (D153, D191): each
/// starts at a model DOF and spans every column; a column variable has
/// levels, a border variable none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnVariables {
    pub axis: String,
    pub ncols: usize,
    pub vars: Vec<ColumnVar>,
}

/// A call of §3, for refusals that name the missing call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Call {
    Rhs,
    JvpU,
    VjpU,
    VjpP,
    Jac,
    Ft,
    HessU,
    HessP,
    FtVjpU,
    FtVjpP,
}

impl Call {
    /// The spec's name of the call.
    pub fn name(self) -> &'static str {
        match self {
            Call::Rhs => "rhs",
            Call::JvpU => "jvp_u",
            Call::VjpU => "vjp_u",
            Call::VjpP => "vjp_p",
            Call::Jac => "jac",
            Call::Ft => "ft",
            Call::HessU => "hess_u",
            Call::HessP => "hess_p",
            Call::FtVjpU => "ft_vjp_u",
            Call::FtVjpP => "ft_vjp_p",
        }
    }
}

/// A pair `(μ_i, w_i)` of the second-order calls.
pub type MuPair<'a, T> = (&'a [T], &'a [T]);

/// An additive term operator `f_k(u, p, t)` (§1, §3).
///
/// `rhs`, `jvp_u` and `vjp_u` are required. The others have default bodies
/// that panic; an operator that implements one says so in
/// [`provides`](Operator::provides), and a leaf that needs a call its
/// operators do not provide is refused when it is built.
#[allow(unused_variables)]
pub trait Operator<T: Scalar>: Send + Sync {
    /// The operator's name in the schedule.
    fn name(&self) -> &str;
    /// Its structure (§2).
    fn structure(&self) -> Structure;
    /// Whether `f_k` depends on `t` explicitly. When false, `ft` and
    /// `ft_vjp_*` are zero.
    fn depends_on_t(&self) -> bool;
    /// Whether `J_k` is independent of `u`. When true, `hess_u` is zero.
    fn linear_in_u(&self) -> bool;
    /// The DOFs (full-state indices, ascending) the operator writes.
    fn writes(&self) -> Vec<usize>;
    /// The DOFs among `dofs` (ascending) the operator writes, ascending: a
    /// grouped subcycle's leaf at a group (spec/methods.md §18.1) takes its
    /// share without a list of every DOF the operator writes.
    fn writes_among(&self, dofs: &[usize]) -> Vec<usize> {
        let w = self.writes();
        dofs.iter()
            .copied()
            .filter(|j| w.binary_search(j).is_ok())
            .collect()
    }
    /// The DOFs (full-state indices, ascending) `f_k` may depend on, when the
    /// operator knows them; `None` when it does not. A leaf that advances
    /// part of the state needs them for its adjoint: the states it does not
    /// advance are its constants (§1), and their cotangents pass through it
    /// unchanged only when no operator reads them.
    fn reads(&self) -> Option<Vec<usize>> {
        None
    }
    /// The operator's locality class (spec/plan.md §5.2), when a plan gives it.
    fn locality_class(&self) -> Option<&str> {
        None
    }
    /// A column operator's uniform columns over ascending model DOFs (D131).
    fn column_over(&self, dofs: &[usize]) -> Option<ColumnOver> {
        None
    }
    /// A column operator's variable layout over ascending model DOFs (D153).
    /// The default adapts operators that declare a uniform layout with `column_over`.
    fn column_variables(&self, dofs: &[usize]) -> Option<ColumnVariables> {
        let ColumnOver {
            axis,
            ncols,
            n,
            nv,
            stride,
        } = self.column_over(dofs)?;
        let len = ncols.checked_mul(nv)?;
        if len == 0 || len.checked_mul(n)? != dofs.len() {
            return None;
        }
        let vars = dofs
            .chunks_exact(len)
            .map(|d| ColumnVar::levels(d[0], nv, stride, ncols))
            .collect();
        Some(ColumnVariables { axis, ncols, vars })
    }
    /// Whether the operator is pointwise with a `structure.block` (§8.3,
    /// D179): `None` when it is not, `Some(None)` for a `block_diagonal`
    /// block, `Some(Some(axes))` for a `cell_block` block over the cell
    /// axes `axes`.
    fn cell_axes(&self) -> Option<Option<Vec<String>>> {
        None
    }
    /// Whether each residual row reads only its own cell over these sets,
    /// including reads in branch conditions.
    fn residual_is_cell_local(&self, _sets: &[String]) -> bool {
        false
    }
    /// Whether the documents a solve evaluates (the residual and its
    /// Jacobian) have an evaluation at cells over the index sets `sets`, so
    /// that inside a [`crate::planned::CellScope`] of those sets they are
    /// evaluated at its cells alone (D256).
    fn evaluates_at_cells(&self, sets: &[String]) -> bool {
        let _ = sets;
        false
    }
    /// The cell of each index of a leaf's state vector, the model state at
    /// `dofs` (ascending), over the cell axes `axes` (§8.3, D179): its
    /// position in column-major order of the axes' extents. `None` when a
    /// state variable of the leaf does not hold each axis at
    /// exactly one dimension, or holds them with other extents than the
    /// others, or when the operator cannot tell.
    fn cells_over(&self, dofs: &[usize], axes: &[String]) -> Option<Vec<usize>> {
        let _ = (dofs, axes);
        None
    }
    /// The `(row, column)` model DOFs of the entries `jac` may add, when the
    /// operator knows them (a plan's band points, §8.3).
    fn band_entries(&self) -> Vec<(usize, usize)> {
        Vec::new()
    }
    /// The operator's structure over a leaf's state vector, the model state
    /// at `dofs` (ascending) of the `n_model` DOFs (§2, §8.3); the leaf's
    /// structure is the coarsest its operators share. The default restricts
    /// [`structure`](Operator::structure), which is over the model state: a
    /// leaf that writes every DOF has it, one that writes whole species of a
    /// `block_diagonal` structure is `block_diagonal` over its own species,
    /// and any other is `dense`. An operator a plan supplies decides from
    /// the leaf's own state variables instead (§8.3). An error refuses the
    /// leaf.
    fn structure_over(&self, dofs: &[usize], n_model: usize) -> Result<Structure, String> {
        Ok(crate::schedule::leaf_structure(
            self.structure(),
            dofs,
            n_model,
        ))
    }
    /// The times inside the problem's interval at which the forcing the
    /// operator reads changes, ascending: a plan's `forcing_refresh` times
    /// for an operator that reads data (operator-interface.md §8.4.3),
    /// none for one that reads none. Every run of the operator stops at
    /// each ([`crate::schedule::RunSpec::with_problem`]), so no step crosses
    /// one.
    fn forcing_refresh_times(&self) -> Vec<f64> {
        Vec::new()
    }
    /// Whether this operator can assemble the Jacobian restricted to these
    /// rows and columns. A split plan may compile just this submatrix.
    fn provides_jac_over(&self, _dofs: &[usize]) -> bool {
        self.provides(Call::Jac)
    }

    /// Whether the operator implements `call`.
    fn provides(&self, call: Call) -> bool {
        matches!(call, Call::Rhs | Call::JvpU | Call::VjpU)
    }
    /// The first fault the operator met evaluating a call, if any: an
    /// operator built from external code (a plan's, §8) returns NaN where
    /// that code fails, and this says why. A leaf that fails reports it.
    fn fault(&self) -> Option<String> {
        None
    }
    /// The parameters whose values the operator's documents fixed when
    /// they were built, by index in the parameter vector, each with its build
    /// value and the reason: EarthSciAST computes with the built value, so a
    /// run whose parameter vector holds another value there is refused
    /// (spec/operator-interface.md §8.2, D229). Empty for every operator
    /// that reads its parameters from the vector, the toys' included.
    fn fixed_parameters(&self) -> &[(usize, f64, String)] {
        &[]
    }
    /// The operator as `Any`, for a runtime that evaluates operators it built
    /// itself in another way (spec/partitioning.md §3: a plan's operators
    /// over lists of cells). `None` for every other operator.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// The switching surfaces of `f_k` (spec/methods.md §16): the
    /// plan-wide index `K` of each, ascending. Their shifts are read from
    /// `p[n + K]`, `n` the plan's number of parameters, and are 0 when `p`
    /// is shorter. Empty for an operator without any.
    fn switches(&self) -> Vec<usize> {
        Vec::new()
    }
    /// Per switching surface of [`switches`](Self::switches), `(K, side)`:
    /// the side, −1 or +1, its site's first comparison takes where its
    /// switching function is 0, as written (spec/methods.md §16.3, D180).
    /// A surface not listed starts there on +1.
    fn switch_zero_sides(&self) -> Vec<(usize, i8)> {
        Vec::new()
    }
    /// Per switching surface of [`switches`](Self::switches), `(K,
    /// state_free)`: whether its switching function, as the operator's
    /// documents write it, reads no state, directly or through observeds
    /// (spec/methods.md §16.4, D266). A surface not listed is taken to read
    /// one.
    fn switch_state_free(&self) -> Vec<(usize, bool)> {
        Vec::new()
    }
    /// `out[K] = g_K(u, p, t)` for each of its switching surfaces `K`
    /// (spec/methods.md §16.2); `out` is long enough for every one.
    fn switching(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64) {}

    /// `out += f_k(u, p, t)`.
    /// Whether it has held inputs (spec/plan.md §5.4.1, D165): observeds
    /// held at the start of each step of the node that advances it.
    fn holds(&self) -> bool {
        false
    }
    /// Evaluates its held inputs at the model state `u` and holds them for
    /// the calls that follow; a no-op without held inputs. A leaf calls it
    /// at the start of each of its steps, before its frozen operators.
    fn hold(&self, _u: &[T], _p: &[f64], _t: f64) {}
    /// [`Self::hold`] for leaves that make the calls `calls` alone: in a
    /// cell scope only what those calls read has to be held
    /// (spec/methods.md §18.5).
    fn hold_for(&self, _calls: &[Call], u: &[T], p: &[f64], t: f64) {
        self.hold(u, p, t);
    }
    #[deprecated(note = "use visit_held_key_for")]
    fn visit_held_key(&self, _visit: &mut dyn FnMut(&[f64]) -> bool) -> bool {
        !self.holds()
    }
    #[deprecated(note = "use held_reads")]
    fn held_in_group(&self) -> bool {
        !self.holds()
    }
    #[deprecated(note = "use held_reads")]
    fn visit_held_reads(&self, _visit: &mut dyn FnMut(&str, Option<&[usize]>)) -> bool {
        false
    }
    /// Visits the held slices the rows of `calls` read, to key a kept
    /// Jacobian (D219, D284): in a cell scope the elements the sample is
    /// defined at. Returns false if the inputs cannot be keyed or the visitor
    /// stops.
    #[allow(deprecated)]
    fn visit_held_key_for(&self, _calls: &[Call], visit: &mut dyn FnMut(&[f64]) -> bool) -> bool {
        self.visit_held_key(visit)
    }
    /// The elements of each held input that the rows of `calls` at the
    /// calling thread's cell scope read, by name; `None` for every element.
    /// False when the operator cannot say.
    fn held_reads(&self, _calls: &[Call], _visit: &mut dyn FnMut(&str, Option<&[usize]>)) -> bool {
        !self.holds()
    }
    /// Prepares [`Self::hold_for`] of `calls` inside groups of the sets
    /// `sets`.
    fn prepare_held(&self, _sets: &[String], _calls: &[Call]) {}
    /// The held input names, when the operator supports `hold_first` (D197).
    /// Return all held input names and implement [`Self::zero_held`] to opt
    /// into this policy. Operators that do not hold inputs need neither hook.
    fn hold_first_inputs(&self) -> Option<&[String]> {
        None
    }
    /// Sets the operator's held inputs named in `names` to zero for the
    /// calls that follow, after `hold` in each split stage after the first.
    /// The list may also include inputs held by other operators.
    fn zero_held(&self, _names: &[String]) -> Result<(), Error> {
        Err(Error::Config(format!(
            "operator {} does not implement hold_first",
            self.name()
        )))
    }
    /// Whether any held input is lagged or carried into a substep (D177).
    fn lags(&self) -> bool {
        false
    }
    /// Whether any held input needs sampling at the end of a substep (D177).
    fn carries(&self) -> bool {
        false
    }
    /// Evaluates its lagged inputs at the model state `u`, the start of a
    /// `split_explicit` substep, with its other held inputs at their held
    /// values; sets each lagged input, for the substep's calls, to its
    /// value at the start of the previous substep of the stage, or, when
    /// `first`, at `u` (spec/methods.md §17, D177). A no-op without lagged
    /// inputs. Call it after [`hold`](Operator::hold) has held the stage's.
    ///
    /// Its carried inputs (D177) it sets, for the substep's calls, to the
    /// values [`carry`](Operator::carry) kept at the end of the step's
    /// previous substep, or to 0 at the step's first substep.
    fn lag(&self, _u: &[T], _p: &[f64], _t: f64, _first: bool) {}
    /// Evaluates its carried inputs (D177) at the model state `u`, the end
    /// of a `split_explicit` substep, with its other held inputs at their
    /// held values, and keeps them for the step's next substep. A no-op
    /// without carried inputs.
    fn carry(&self, _u: &[T], _p: &[f64], _t: f64) {}
    /// Its averaged inputs (D178), by qualified observed name, if it is a
    /// `split_explicit` scalar operator that averages some; empty otherwise.
    fn averaged(&self) -> &[String] {
        &[]
    }
    /// Evaluates its averaged inputs (D178) at the model state `u`, the end
    /// of a `split_explicit` substep, and adds them to the stage's sums. A
    /// no-op without averaged inputs.
    fn accumulate(&self, _u: &[T], _p: &[f64], _t: f64) {}
    /// Sets the held inputs for the scalar tendency: the stage's averages
    /// over its `m` substeps (D178) and the step-start values (D181).
    fn average(&self, _m: usize) {}
    /// Inputs taken at the split step's start, by qualified observed name.
    fn started(&self) -> &[String] {
        &[]
    }
    /// Evaluates its step-start inputs (D181) at the model state `u`, the
    /// state the step starts from, and keeps them for the step's stages. A
    /// no-op without step-start inputs.
    fn start_step(&self, _u: &[T], _p: &[f64], _t: f64) {}
    /// Whether its right-hand side has switching surfaces that are not
    /// located (an operator with held inputs, spec/plan.md §5.4.1): an
    /// adaptive leaf that advances it is refused.
    fn unlocated_switching(&self) -> bool {
        false
    }
    fn rhs(&self, out: &mut [T], u: &[T], p: &[f64], t: f64);
    /// `out += J_k(u) v`.
    fn jvp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, v: &[T]);
    /// `out += J_k(u)ᵀ w`.
    fn vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]);
    /// `out += f_{k,p}(u)ᵀ w`.
    fn vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, w: &[T]) {
        unimplemented!("{}: vjp_p", self.name())
    }
    /// `J_k(u)` into the leaf's matrix storage (§4): the operators' common
    /// structure, or `dense` for a `dense_lu` leaf whatever the structure
    /// (an operator that adds through [`MatrixStorage::add`] fills either).
    fn jac(&self, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        unimplemented!("{}: jac", self.name())
    }
    /// [`jac_entries`](Operator::jac_entries) over a set of DOFs that does
    /// not change between calls, with the entries among them kept in
    /// `selection` (empty at the first call over the set, filled by it):
    /// an operator that knows its entries finds them once, and each later
    /// call visits only those. The default ignores `selection`.
    fn jac_entries_in(
        &self,
        dofs: &[usize],
        selection: &EntrySelection,
        u: &[T],
        p: &[f64],
        t: f64,
        f: &mut dyn FnMut(usize, usize, T),
    ) {
        let _ = selection;
        self.jac_entries(dofs, u, p, t, f)
    }
    /// Each nonzero entry of `J_k(u)` whose row and column are both among
    /// `dofs` (ascending), handed to `f` as `(row position, column
    /// position, value)`, positions into `dofs`; `u` is the model state. A
    /// solve's Jacobian over its unknowns (spec/methods.md §15) is made of
    /// these, so it never forms a matrix over the model state when the
    /// operator knows its entries (a plan's, §8). The default fills a dense
    /// model-sized matrix with [`jac`](Operator::jac).
    fn jac_entries(
        &self,
        dofs: &[usize],
        u: &[T],
        p: &[f64],
        t: f64,
        f: &mut dyn FnMut(usize, usize, T),
    ) {
        let mut m = MatrixStorage::<T>::zeros(Structure::Dense, u.len());
        self.jac(&mut m, u, p, t);
        for (b, &c) in dofs.iter().enumerate() {
            for (a, &r) in dofs.iter().enumerate() {
                let v = m.get(r, c);
                if v != T::zero() {
                    f(a, b, v);
                }
            }
        }
    }
    /// `J_k(u)` at a leaf's rows and columns, added into the leaf's storage
    /// over its state vector (§4, §8.3): leaf index `i` is model DOF
    /// `dofs[i]` (ascending), and `u` is the model state. Entries in columns
    /// outside `dofs` (the leaf's constants) are left out. `out` has the
    /// structure the leaf's operators share over `dofs`
    /// ([`structure_over`](Operator::structure_over)), or is dense.
    ///
    /// `scratch` is the leaf's for this operator, kept across calls
    /// ([`JacOverScratch`]): `dofs` is the same at every call with it.
    ///
    /// The default fills storage of [`structure`](Operator::structure) over
    /// the whole model state with [`jac`](Operator::jac) and takes the
    /// leaf's entries from it, so it fills a model-sized matrix, though it
    /// allocates it only once per leaf (in `scratch.model`); an operator
    /// that knows its entries (a plan's, §8) adds them directly.
    fn jac_over(
        &self,
        out: &mut MatrixStorage<T>,
        dofs: &[usize],
        u: &[T],
        p: &[f64],
        t: f64,
        scratch: &mut JacOverScratch<T>,
    ) {
        let m = scratch
            .model
            .get_or_insert_with(|| MatrixStorage::zeros(self.structure(), u.len()));
        m.clear();
        self.jac(m, u, p, t);
        add_restricted(out, m, dofs);
    }
    /// `out += ∂f_k/∂t`.
    fn ft(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        unimplemented!("{}: ft", self.name())
    }
    /// `out += ∇_u Σ_i μ_iᵀ J_k(u) w_i`.
    fn hess_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]) {
        unimplemented!("{}: hess_u", self.name())
    }
    /// `out += ∇_p Σ_i μ_iᵀ J_k(u) w_i`.
    fn hess_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]) {
        unimplemented!("{}: hess_p", self.name())
    }
    /// `out += ∇_u (νᵀ ∂f_k/∂t)`.
    fn ft_vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, nu: &[T]) {
        unimplemented!("{}: ft_vjp_u", self.name())
    }
    /// `out += ∇_p (νᵀ ∂f_k/∂t)`.
    fn ft_vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, nu: &[T]) {
        unimplemented!("{}: ft_vjp_p", self.name())
    }
}

/// A map operator `u ← M(u, p, t, Δ)` (§7).
///
/// The mask records the discrete decisions `apply` takes, as one byte per
/// decision; the adjoint holds them fixed (spec/adjoint.md §5.7).
pub trait MapOperator<T: Scalar>: Send + Sync {
    /// The operator's name in the schedule.
    fn name(&self) -> &str;
    /// The operator as `Any`, for a backend that lowers the maps it knows
    /// (the whole-step XLA backend, [`crate::xla_step`]); `None` by default.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }
    /// Discrete forcing refresh times, empty for a map without data.
    fn forcing_refresh_times(&self) -> &[f64] {
        &[]
    }
    /// See [`Operator::fixed_parameters`].
    fn fixed_parameters(&self) -> &[(usize, f64, String)] {
        &[]
    }
    /// The DOFs (full-state indices, ascending) the map writes. The caller
    /// fills `out` with `u` before `apply`, so every other DOF passes
    /// through unchanged, and `map_vjp` covers only the written rows.
    fn writes(&self) -> Vec<usize>;
    /// Writes `M(u, p, t, Δ)` into `out` (overwrites) and the decisions into `mask`.
    fn apply(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, dt: f64, mask: &mut Vec<u8>);
    /// The scalar parameters (indices into `p`) the map writes (D146); none
    /// by default.
    fn param_writes(&self) -> Vec<usize> {
        Vec::new()
    }
    /// Writes the new values of [`param_writes`](MapOperator::param_writes)
    /// into `p_out` (a copy of the parameters), evaluated at the pre-map
    /// state `u` and parameters `p` (D146).
    fn apply_params(&self, _p_out: &mut [f64], _u: &[T], _p: &[f64], _t: f64, _dt: f64) {}
    /// Like `apply`, with the decisions held at `mask` (the frozen-tape map).
    fn apply_frozen(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, dt: f64, mask: &[u8]);
    /// `out_u += (∂M/∂u)ᵀ w`, `out_p += (∂M/∂p)ᵀ w` at the pre-map state `u`.
    #[allow(clippy::too_many_arguments)]
    fn map_vjp(
        &self,
        out_u: &mut [T],
        out_p: &mut [f64],
        u: &[T],
        p: &[f64],
        t: f64,
        dt: f64,
        mask: &[u8],
        w: &[T],
    );
    /// `out += (∂M/∂u) v_u + (∂M/∂p) v_p`.
    #[allow(clippy::too_many_arguments)]
    fn map_jvp(
        &self,
        out: &mut [T],
        u: &[T],
        p: &[f64],
        t: f64,
        dt: f64,
        mask: &[u8],
        v_u: &[T],
        v_p: &[f64],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use earthsci_integrator_solvers::{
        linalg::CellBlockLayout, rosenbrock::Rosenbrock, tableau::tableau,
    };
    use std::sync::Arc;

    #[test]
    fn legacy_held_hooks_key_call_aware_visits() {
        struct Legacy;
        impl Operator<f64> for Legacy {
            fn name(&self) -> &str {
                "legacy"
            }
            fn structure(&self) -> Structure {
                Structure::Dense
            }
            fn depends_on_t(&self) -> bool {
                false
            }
            fn linear_in_u(&self) -> bool {
                true
            }
            fn writes(&self) -> Vec<usize> {
                vec![]
            }
            fn rhs(&self, _: &mut [f64], _: &[f64], _: &[f64], _: f64) {}
            fn jvp_u(&self, _: &mut [f64], _: &[f64], _: &[f64], _: f64, _: &[f64]) {}
            fn vjp_u(&self, _: &mut [f64], _: &[f64], _: &[f64], _: f64, _: &[f64]) {}
            fn holds(&self) -> bool {
                true
            }
            fn visit_held_key(&self, visit: &mut dyn FnMut(&[f64]) -> bool) -> bool {
                visit(&[3.0])
            }
            fn held_in_group(&self) -> bool {
                true
            }
            fn visit_held_reads(&self, _: &mut dyn FnMut(&str, Option<&[usize]>)) -> bool {
                false
            }
        }
        let mut key = Vec::new();
        assert!(Legacy.visit_held_key_for(&[Call::Jac], &mut |v| {
            key.extend_from_slice(v);
            true
        }));
        assert_eq!(key, [3.0]);
    }

    #[test]
    fn sparse_restriction_keeps_structural_zeros() {
        let ros = Rosenbrock::from_tableau(tableau("Rodas4").unwrap()).unwrap();
        let layout = Arc::new(CellBlockLayout::new(3, vec![vec![0, 1, 2]]).unwrap());
        let mut fresh = ros.sparse_block_workspace::<f64>(layout.clone()).jac;
        let mut reused = ros.sparse_block_workspace::<f64>(layout).jac;
        let mut model = MatrixStorage::zeros(Structure::BlockDiagonal { ncells: 2, n: 2 }, 4);
        let dofs = [0, 1, 2];

        model.add(0, 2, 1.0);
        add_restricted(&mut reused, &model, &dofs);
        reused.clear();
        model.clear();
        add_restricted(&mut reused, &model, &dofs);
        add_restricted(&mut fresh, &model, &dofs);

        assert_eq!(fresh, reused);
        assert_eq!(fresh.get_stored(0, 2), Some(0.0));
        assert_eq!(fresh.get_stored(0, 1), None);
    }
}
