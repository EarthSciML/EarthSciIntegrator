//! Matrix storage and the direct linear solvers of the `linsolve` option
//! (spec/run-config.md §4.2, spec/operator-interface.md §4, architecture §6.1):
//! `dense_lu`, an LU of a column-major `N × N` matrix, and `block_lu`, a
//! batched LU of `ncells` independent `n × n` blocks stored lane-innermost.
//!
//! **Arithmetic.** Both follow Julia's `LinearAlgebra.generic_lufact!` (the
//! LU that LinearSolve's `GenericLUFactorization` and EarthSciMLBase's
//! `BlockDiagonal` use, the oracle architecture §6.1 names), so the two
//! implementations can agree bitwise:
//! - right-looking elimination, column `k = 0, 1, …`;
//! - with pivoting, the pivot row is the first `i ≥ k` of largest `|a_ik|`
//!   (strict `>`, so ties keep the earliest row), and whole rows are swapped;
//! - the multipliers are `a_ik · (1/a_kk)`, the reciprocal formed once;
//! - the trailing update is `a_ij ← a_ij − a_ik·a_kj`, no fused multiply-add;
//! - a zero pivot (after pivoting) is a failed factorization (`info ≠ 0`,
//!   which OrdinaryDiffEq's `issuccess_W` treats as a singular `W`,
//!   spec/methods.md §4.2).
//!
//! The triangular solves are column-oriented, as Julia's generic `naivesub!`
//! (and BLAS `trsv`) write them, so each entry is updated by sequential
//! subtraction: `L y = Pb` over ascending columns, then `U x = y` over
//! descending columns with `x_j = y_j / u_jj`. The transposed solve
//! `Aᵀx = b` is `Uᵀz = b` (ascending columns, divide first), then `Lᵀy = z`
//! (descending columns), then the row interchanges undone in reverse order.
//!
//! The dense path of `block_lu` performs the arithmetic of `dense_lu` on
//! each lane's block, one operation across all lanes at a time. When a
//! reduction is available, it stores only structural entries and their fill.
//!
//! **Row equilibration (D194).** Every factorization first scales each row
//! of the matrix by the power of two [`row_scale`] gives for the row's
//! magnitudes, so the scaled row's largest magnitude lies in `[1, 2)`
//! (unless its smallest nonzero one would leave the normal range), and the
//! pivots are chosen on the scaled matrix: `D A = L U`
//! with `D` diagonal. `solve` scales `b` by `D` first; `solve_t` scales its
//! result by `D` last (`Aᵀ x = b` is `(LU)ᵀ (D⁻¹ x) = b`). The scales are
//! powers of two, so the scaling itself is exact.

// Index loops mirror the elimination and stage formulas.
#![allow(clippy::needless_range_loop)]

use crate::reduction::{AcceptedReduction, BlockReduction};
use crate::scalar::Scalar;
pub use crate::sparse_block::{PreparedScatter, ReducedScatter, SparseBlockLu, SparseBlockMatrix};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The layout and Jacobian structure an operator declares
/// (spec/operator-interface.md §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Structure {
    /// No structure; DOF order is the operator set's own.
    Dense,
    /// `ncells` cells of `n` DOFs each, species-major: DOF `i` of cell `c`
    /// is at index `i·ncells + c`. The Jacobian is zero between cells.
    BlockDiagonal { ncells: usize, n: usize },
    /// Uniform `column` storage (spec/operator-interface.md §4, D131).
    /// The `n` variables have `nv` levels and the same `ncols` horizontal
    /// positions, with product `stride` before the vertical dimension.
    /// `kl` and `ku` are the half-bandwidths in level-major order.
    Column {
        ncols: usize,
        n: usize,
        nv: usize,
        stride: usize,
        kl: usize,
        ku: usize,
    },
}

/// `(column, local index)` of an index in uniform column storage.
#[inline]
pub fn column_local(ncols: usize, n: usize, nv: usize, stride: usize, d: usize) -> (usize, usize) {
    let ncells = ncols * nv;
    let (v, c) = (d / ncells, d % ncells);
    let (q, r) = (c / stride, c % stride);
    let (q, k) = (q / nv, q % nv);
    (r + stride * q, k * n + v)
}

/// The leaf DOF of local index `l` of column `col` in uniform column storage.
#[inline]
pub fn column_dof(ncols: usize, n: usize, nv: usize, stride: usize, col: usize, l: usize) -> usize {
    let (k, v) = (l / n, l % n);
    let (q, r) = (col / stride, col % stride);
    v * ncols * nv + r + stride * (k + nv * q)
}

/// The role of one dimension of a [`ColumnVar`]'s shape (D153, D191).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnAxis {
    /// A horizontal index set: with the variable's other horizontal
    /// dimensions it gives the column.
    Horizontal,
    /// The column axis or a face set of it: the level.
    Vertical,
    /// An other axis (spec/plan.md §5.2.1, `structure.column.other`): its
    /// elements share a level of a column, or a column's border.
    Other,
}

/// One state variable of a [`ColumnLayout`] (D153, D191): its DOFs are
/// contiguous in the leaf's state vector from `start`, column-major over its
/// shape, whose dimensions have the extents and roles `dims`. A variable with
/// a vertical dimension (at most one) is a **column variable**; one without
/// is a **border variable**. The horizontal dimensions, in order, give the
/// column, the same for every variable of a layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnVar {
    pub start: usize,
    pub dims: Vec<(usize, ColumnAxis)>,
}

impl ColumnVar {
    /// A column variable without other axes (D153): its vertical dimension
    /// has extent `nv` and is preceded by horizontal dimensions whose
    /// extents multiply to `stride`, with `ncols` horizontal positions in
    /// all.
    pub fn levels(start: usize, nv: usize, stride: usize, ncols: usize) -> Self {
        ColumnVar {
            start,
            dims: vec![
                (stride, ColumnAxis::Horizontal),
                (nv, ColumnAxis::Vertical),
                (ncols / stride.max(1), ColumnAxis::Horizontal),
            ],
        }
    }

    /// The extent of its vertical dimension, `None` for a border variable.
    pub fn nv(&self) -> Option<usize> {
        self.dims
            .iter()
            .find(|d| d.1 == ColumnAxis::Vertical)
            .map(|d| d.0)
    }

    /// Its elements in a level of a column (or in a column's border): the
    /// product of its other axes' extents.
    pub fn width(&self) -> usize {
        self.product(ColumnAxis::Other)
    }

    /// Its horizontal positions: the product of its horizontal extents.
    pub fn ncols(&self) -> usize {
        self.product(ColumnAxis::Horizontal)
    }

    fn product(&self, role: ColumnAxis) -> usize {
        self.dims
            .iter()
            .filter(|d| d.1 == role)
            .map(|d| d.0)
            .product()
    }

    /// The number of its DOFs.
    fn len(&self) -> usize {
        self.dims.iter().map(|d| d.0).product()
    }

    /// The DOF at column `col`, level `k` (ignored for a border variable)
    /// and element `e` (column-major over its other axes).
    fn dof(&self, col: usize, k: usize, e: usize) -> usize {
        let (mut col, mut e) = (col, e);
        let (mut d, mut stride) = (self.start, 1);
        for &(n, role) in &self.dims {
            let i = match role {
                ColumnAxis::Horizontal => {
                    let i = col % n;
                    col /= n;
                    i
                }
                ColumnAxis::Vertical => k,
                ColumnAxis::Other => {
                    let i = e % n;
                    e /= n;
                    i
                }
            };
            d += i * stride;
            stride *= n;
        }
        d
    }
}

/// A column order's half-bandwidths `(kl, ku)` and its couplings.
type Widths = (usize, usize, Vec<(usize, usize)>);

/// The order of a column's banded DOFs in a [`ColumnLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Order {
    /// Level by level, each level's variables in turn, each its elements.
    Level,
    /// Variable by variable, each its levels in turn, each level's elements.
    Variable,
    /// Variable by variable, each its elements in turn, each element's
    /// levels.
    Element,
}

/// Where a leaf DOF is in a [`ColumnLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Local index `l` of column `col`'s band.
    Band(usize, usize),
    /// Entry `j` of column `col`'s border.
    Border(usize, usize),
    /// The `k`-th decoupled DOF.
    Decoupled(usize),
}

/// The `column` storage of a leaf (spec/operator-interface.md §4, D131,
/// D153, D191). The leaf's state is `ncols` columns, each of `m` banded
/// DOFs and `b` border DOFs, plus some **decoupled** DOFs.
///
/// - **Columns.** Each column [`ColumnVar`] has `nv_i` levels in every
///   column and `w_i` elements in each (its other axes); `m = Σ nv_i·w_i`.
///   Inside a column the DOFs are level-major: level `k` holds, in the
///   variables' order, every variable with more than `k` levels, each its
///   `w_i` elements in turn, so a variable on a face set (one level more
///   than its axis) adds its elements at the top. Each column's `m × m`
///   matrix `A` is a band with half-bandwidths `kl`, `ku`. A column
///   without a border uses variable-major order (each variable's levels in
///   turn) when it gives a smaller `ld = 2kl + ku + 1`, and element-major
///   order (each variable's elements in turn, each over its levels) when
///   that gives a smaller one still without increasing estimated LU work:
///   a variable whose elements the bands never join, such as particle
///   species mixed one by one, is then a tridiagonal system per element.
///   Ties keep the earlier order
///   (level-major, then variable-major). Columns with a border keep
///   level-major order to preserve the order of the sums in the bordered
///   solve.
/// - **Border.** The border variables' elements at the column's horizontal
///   position, `b = Σ w_i` of them in the variables' order. The column's
///   matrix is `[[A, B], [C, D]]`, `B` (`m × b`), `C` (`b × m`) and `D`
///   (`b × b`) dense.
/// - **Decoupled DOFs.** Every leaf DOF no variable holds: the states only
///   frozen operators write (D145), whose rows of `J` are zero, so their
///   rows of `W` are diagonal. Only the diagonal and the **couplings**, the
///   entries `(row, col)` with `row` in a column and `col` decoupled, are
///   stored, so `W` is solved block triangularly: `x_D = D⁻¹ b_D`, then the
///   columns.
///
/// The tables are built once per leaf; storage offsets are lookups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnLayout {
    ncols: usize,
    m: usize,
    /// The border DOFs of each column.
    nbd: usize,
    kl: usize,
    ku: usize,
    /// The half-bandwidths the level-major order gives (D131's uniform
    /// structure is stated in them), whichever order the bands use.
    level_major: (usize, usize),
    /// The leaf DOF of local index `l` of column `col` at `col·m + l`, then
    /// of border entry `j` of column `col` at `ncols·m + col·nbd + j`.
    dof: Vec<usize>,
    /// Per leaf DOF: its index in `dof`, or `ncols·(m + nbd) + k` for the
    /// `k`-th decoupled DOF.
    slot: Vec<usize>,
    /// The decoupled DOFs, ascending.
    decoupled: Vec<usize>,
    /// The couplings `(row, col)`, ascending.
    couplings: Vec<(usize, usize)>,
}

impl ColumnLayout {
    fn from_structure(structure: Structure) -> Self {
        let Structure::Column {
            ncols,
            n,
            nv,
            stride,
            kl,
            ku,
        } = structure
        else {
            panic!("banded storage needs a column structure");
        };
        Self::uniform(ncols, n, nv, stride, kl, ku)
    }

    /// The layout of a leaf of `n` DOFs whose columns hold `vars` (in the
    /// leaf's order: column and border variables), `ncols` columns each;
    /// every other DOF is decoupled. `entries` are the `(row, col)` leaf
    /// indices the leaf's Jacobian may add: those inside the columns' bands
    /// set `kl` and `ku`, those from a column's row into a decoupled column
    /// are the couplings. An entry that couples two columns, or whose row is
    /// decoupled (other than its diagonal), is refused.
    pub fn new(
        n: usize,
        ncols: usize,
        vars: &[ColumnVar],
        entries: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, String> {
        let vars: Vec<&ColumnVar> = vars.iter().filter(|v| v.len() > 0).collect();
        if let Some(v) = vars.iter().find(|v| v.ncols() != ncols) {
            return Err(format!(
                "the variable at DOF {} has {} horizontal positions, not the columns' {ncols}",
                v.start,
                v.ncols()
            ));
        }
        let column: Vec<(&ColumnVar, usize)> = vars
            .iter()
            .filter_map(|v| v.nv().map(|nv| (*v, nv)))
            .collect();
        let border: Vec<&ColumnVar> = vars.iter().filter(|v| v.nv().is_none()).copied().collect();
        let m: usize = column.iter().map(|(v, nv)| nv * v.width()).sum();
        let nbd: usize = border.iter().map(|v| v.width()).sum();
        let nmax = column.iter().map(|c| c.1).max().unwrap_or(0);
        let order = |o: Order| Self::ordered(n, ncols, m, nbd, nmax, &column, &border, o);
        let mut s = order(Order::Level)?;
        let variable = column.len() > 1;
        let element = column.iter().any(|(v, _)| v.width() > 1);
        let try_others = nbd == 0 && (variable || element);
        let mut band_entries = Vec::new();
        let (kl, ku, couplings) = s.widths(entries, try_others.then_some(&mut band_entries))?;
        (s.kl, s.ku, s.level_major) = (kl, ku, (kl, ku));
        // Keep the order of the sums in a bordered solve. A diagonal band
        // is already as narrow as possible.
        if try_others && (kl != 0 || ku != 0) {
            // Each saved pair is in the same column, so differences in
            // slots give local distances. Couplings keep their leaf indices.
            // The element order differs from the variable order only when
            // a variable has other axes; ties keep the earlier order.
            for (o, useful) in [(Order::Variable, variable), (Order::Element, element)] {
                if !useful {
                    continue;
                }
                let mut v = order(o)?;
                let (mut vkl, mut vku) = (0, 0);
                for &(r, c) in &band_entries {
                    let (a, b) = (v.slot[r], v.slot[c]);
                    vkl = vkl.max(a.saturating_sub(b));
                    vku = vku.max(b.saturating_sub(a));
                }
                // The elimination loop updates kl * (kl + ku) entries per
                // interior pivot. Keep the D230 variable-major rule.
                let work = |kl: usize, ku: usize| kl as u128 * (kl as u128 + ku as u128);
                if 2 * vkl + vku < 2 * s.kl + s.ku
                    && (o != Order::Element || work(vkl, vku) <= work(s.kl, s.ku))
                {
                    (v.kl, v.ku, v.level_major) = (vkl, vku, (kl, ku));
                    s = v;
                }
            }
        }
        s.couplings = couplings;
        Ok(s)
    }

    /// The layout's tables in the level-major order, or in the
    /// variable-major or the element-major one, with no bandwidths or
    /// couplings yet.
    #[allow(clippy::too_many_arguments)]
    fn ordered(
        n: usize,
        ncols: usize,
        m: usize,
        nbd: usize,
        nmax: usize,
        column: &[(&ColumnVar, usize)],
        border: &[&ColumnVar],
        order: Order,
    ) -> Result<Self, String> {
        let nb = ncols * m;
        let ncol = ncols * (m + nbd);
        let mut dof = vec![0; ncol];
        let mut slot = vec![usize::MAX; n];
        let mut put = |d: usize, s: usize, dof: &mut [usize]| {
            if d >= n || slot[d] != usize::MAX {
                return Err(format!(
                    "the column variables overlap or leave the leaf's state at DOF {d}"
                ));
            }
            dof[s] = d;
            slot[d] = s;
            Ok(())
        };
        for col in 0..ncols {
            let mut l = 0;
            match order {
                Order::Variable => {
                    for &(v, nv) in column {
                        for k in 0..nv {
                            for e in 0..v.width() {
                                put(v.dof(col, k, e), col * m + l, &mut dof)?;
                                l += 1;
                            }
                        }
                    }
                }
                Order::Element => {
                    for &(v, nv) in column {
                        for e in 0..v.width() {
                            for k in 0..nv {
                                put(v.dof(col, k, e), col * m + l, &mut dof)?;
                                l += 1;
                            }
                        }
                    }
                }
                Order::Level => {
                    for k in 0..nmax {
                        for &(v, _) in column.iter().filter(|c| k < c.1) {
                            for e in 0..v.width() {
                                put(v.dof(col, k, e), col * m + l, &mut dof)?;
                                l += 1;
                            }
                        }
                    }
                }
            }
            let mut j = 0;
            for v in border {
                for e in 0..v.width() {
                    put(v.dof(col, 0, e), nb + col * nbd + j, &mut dof)?;
                    j += 1;
                }
            }
        }
        let mut decoupled = Vec::new();
        for (d, s) in slot.iter_mut().enumerate() {
            if *s == usize::MAX {
                *s = ncol + decoupled.len();
                decoupled.push(d);
            }
        }
        Ok(ColumnLayout {
            ncols,
            m,
            nbd,
            kl: 0,
            ku: 0,
            level_major: (0, 0),
            dof,
            slot,
            decoupled,
            couplings: Vec::new(),
        })
    }

    /// The half-bandwidths and the couplings `entries` need in this
    /// layout's order; an entry the layout cannot hold is refused. Save
    /// off-diagonal band entries if another order will be scored.
    fn widths(
        &self,
        entries: impl IntoIterator<Item = (usize, usize)>,
        mut band_entries: Option<&mut Vec<(usize, usize)>>,
    ) -> Result<Widths, String> {
        let (mut kl, mut ku) = (0usize, 0usize);
        let mut couplings = Vec::new();
        for (r, c) in entries {
            match (self.place(r), self.place(c)) {
                (Place::Decoupled(_), _) => {
                    if r != c {
                        return Err(format!(
                            "entry ({r}, {c}) is in the row of a DOF only frozen operators write"
                        ));
                    }
                }
                (_, Place::Decoupled(_)) => couplings.push((r, c)),
                (Place::Band(ci, a), Place::Band(cj, b)) => {
                    if ci != cj {
                        return Err(format!("entry ({r}, {c}) couples columns {ci} and {cj}"));
                    }
                    kl = kl.max(a.saturating_sub(b));
                    ku = ku.max(b.saturating_sub(a));
                    if let (true, Some(entries)) = (r != c, &mut band_entries) {
                        entries.push((r, c));
                    }
                }
                (pr, pc) => {
                    let (ci, cj) = (self.column_of(pr), self.column_of(pc));
                    if ci != cj {
                        return Err(format!("entry ({r}, {c}) couples columns {ci} and {cj}"));
                    }
                }
            }
        }
        couplings.sort_unstable();
        couplings.dedup();
        Ok((kl, ku, couplings))
    }

    /// `n` variables of one shape (vertical extent `nv`, `stride` before
    /// it), `ncols` columns, no decoupled DOFs, half-bandwidths `kl`, `ku`:
    /// DOF `i·ncols·nv + c` is variable `i` at cell `c`, local index
    /// `level·n + i`.
    pub fn uniform(ncols: usize, n: usize, nv: usize, stride: usize, kl: usize, ku: usize) -> Self {
        let vars: Vec<ColumnVar> = (0..n)
            .map(|i| ColumnVar::levels(i * ncols * nv, nv, stride, ncols))
            .collect();
        let mut s = ColumnLayout::new(ncols * n * nv, ncols, &vars, std::iter::empty())
            .expect("a uniform column layout");
        (s.kl, s.ku, s.level_major) = (kl, ku, (kl, ku));
        s
    }

    fn place(&self, d: usize) -> Place {
        let s = self.slot[d];
        let nb = self.ncols * self.m;
        if s < nb {
            Place::Band(s / self.m, s % self.m)
        } else if s < nb + self.ncols * self.nbd {
            let s = s - nb;
            Place::Border(s / self.nbd, s % self.nbd)
        } else {
            Place::Decoupled(s - nb - self.ncols * self.nbd)
        }
    }

    fn column_of(&self, p: Place) -> usize {
        match p {
            Place::Band(c, _) | Place::Border(c, _) => c,
            Place::Decoupled(_) => usize::MAX,
        }
    }

    /// The number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }
    /// The banded DOFs of each column.
    pub fn m(&self) -> usize {
        self.m
    }
    /// The border DOFs of each column.
    pub fn border(&self) -> usize {
        self.nbd
    }
    /// The lower half-bandwidth.
    pub fn kl(&self) -> usize {
        self.kl
    }
    /// The upper half-bandwidth.
    pub fn ku(&self) -> usize {
        self.ku
    }
    /// The half-bandwidths of the level-major order, `(kl, ku)`: those of
    /// D131's uniform structure. The same as [`ColumnLayout::kl`] and
    /// [`ColumnLayout::ku`] unless the layout uses another order.
    pub fn level_major_widths(&self) -> (usize, usize) {
        self.level_major
    }
    /// The rows of each column's band storage, `2kl + ku + 1`.
    pub fn ld(&self) -> usize {
        2 * self.kl + self.ku + 1
    }
    /// The leaf's number of DOFs.
    pub fn n(&self) -> usize {
        self.slot.len()
    }
    /// The leaf DOF of local index `l` of column `col`.
    #[inline]
    pub fn dof(&self, col: usize, l: usize) -> usize {
        self.dof[col * self.m + l]
    }
    /// The leaf DOF of border entry `j` of column `col`.
    #[inline]
    pub fn border_dof(&self, col: usize, j: usize) -> usize {
        self.dof[self.ncols * self.m + col * self.nbd + j]
    }
    /// `(column, local index)` of leaf DOF `d` in its column's band, `None`
    /// when it is in a border or decoupled.
    #[inline]
    pub fn local(&self, d: usize) -> Option<(usize, usize)> {
        match self.place(d) {
            Place::Band(c, l) => Some((c, l)),
            _ => None,
        }
    }
    /// `(column, border entry)` of leaf DOF `d`, `None` when it is not in a
    /// border.
    #[inline]
    pub fn border_local(&self, d: usize) -> Option<(usize, usize)> {
        match self.place(d) {
            Place::Border(c, j) => Some((c, j)),
            _ => None,
        }
    }
    /// The decoupled DOFs, ascending.
    pub fn decoupled(&self) -> &[usize] {
        &self.decoupled
    }
    /// The couplings `(row, col)`, ascending.
    pub fn couplings(&self) -> &[(usize, usize)] {
        &self.couplings
    }
    /// The length of the band part of the storage.
    fn nband(&self) -> usize {
        self.ncols * self.m * self.ld()
    }
    /// Where the border blocks start in the storage.
    fn border_base(&self) -> usize {
        self.nband() + self.decoupled.len() + self.couplings.len()
    }
    /// The length of one column's border blocks, `B`, `C` and `D`.
    fn border_block(&self) -> usize {
        self.nbd * (2 * self.m + self.nbd)
    }
    /// The length of the whole storage: the bands, the decoupled diagonal,
    /// the couplings, the border blocks.
    pub fn storage_len(&self) -> usize {
        self.border_base() + self.ncols * self.border_block()
    }
    /// The offset of local entry `(r, c)` of column `col` in band storage.
    #[inline]
    fn band_at(&self, col: usize, r: usize, c: usize) -> usize {
        let ld = self.ld();
        col * ld * self.m + c * ld + self.kl + self.ku + r - c
    }
    /// The offset of `B[r, j]` (band row `r`, border column `j`) of column
    /// `col`: `B` is `m × b`, column-major.
    #[inline]
    fn b_at(&self, col: usize, r: usize, j: usize) -> usize {
        self.border_base() + col * self.border_block() + j * self.m + r
    }
    /// The offset of `C[i, c]` (border row `i`, band column `c`) of column
    /// `col`: `C` is `b × m`, column-major, after `B`.
    #[inline]
    fn c_at(&self, col: usize, i: usize, c: usize) -> usize {
        self.border_base() + col * self.border_block() + self.m * self.nbd + c * self.nbd + i
    }
    /// The offset of `D[i, j]` of column `col`: `D` is `b × b`,
    /// column-major, after `C`.
    #[inline]
    fn d_at(&self, col: usize, i: usize, j: usize) -> usize {
        self.border_base() + col * self.border_block() + 2 * self.m * self.nbd + j * self.nbd + i
    }
    /// The storage offset of the entry at leaf indices `(row, col)`, or why
    /// it has none.
    pub fn offset(&self, row: usize, col: usize) -> Result<usize, String> {
        let (pr, pc) = (self.place(row), self.place(col));
        match (pr, pc) {
            (Place::Decoupled(k), _) => {
                if row == col {
                    Ok(self.nband() + k)
                } else {
                    Err(format!(
                        "entry ({row}, {col}) is in the row of a DOF only frozen operators write"
                    ))
                }
            }
            (_, Place::Decoupled(_)) => match self.couplings.binary_search(&(row, col)) {
                Ok(j) => Ok(self.nband() + self.decoupled.len() + j),
                Err(_) => Err(format!(
                    "entry ({row}, {col}) is not a coupling the leaf's operators declared"
                )),
            },
            _ if self.column_of(pr) != self.column_of(pc) => Err(format!(
                "entry ({row}, {col}) couples columns {} and {}",
                self.column_of(pr),
                self.column_of(pc)
            )),
            (Place::Band(ci, r), Place::Band(_, c)) => {
                if r + self.ku < c || c + self.kl < r {
                    Err(format!(
                        "entry ({row}, {col}) lies outside its column's band (kl = {}, ku = {})",
                        self.kl, self.ku
                    ))
                } else {
                    Ok(self.band_at(ci, r, c))
                }
            }
            (Place::Band(ci, r), Place::Border(_, j)) => Ok(self.b_at(ci, r, j)),
            (Place::Border(ci, i), Place::Band(_, c)) => Ok(self.c_at(ci, i, c)),
            (Place::Border(ci, i), Place::Border(_, j)) => Ok(self.d_at(ci, i, j)),
        }
    }
}

/// `cell_block` storage's layout (spec/operator-interface.md §4, D179): the
/// leaf's DOFs partitioned into independent blocks, one per cell of its
/// operators' cell axes, each block's DOFs in ascending leaf order. Block `k`
/// is a dense, column-major `m_k × m_k` matrix; the blocks are stored one
/// after another. An entry between two blocks has no place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellBlockLayout {
    blocks: Vec<Vec<usize>>,
    /// Per leaf DOF: its block and its place in that block.
    of: Vec<(usize, usize)>,
    /// Each block's first storage offset.
    offset: Vec<usize>,
    /// Each block's first place among all blocks' DOFs (the pivots' base).
    start: Vec<usize>,
    len: usize,
}

impl CellBlockLayout {
    /// The layout of a leaf of `n` DOFs with `blocks` (each ascending). Every
    /// DOF must be in exactly one block.
    pub fn new(n: usize, blocks: Vec<Vec<usize>>) -> Result<Self, String> {
        let mut of = vec![(usize::MAX, 0); n];
        let mut offset = Vec::with_capacity(blocks.len());
        let mut start = Vec::with_capacity(blocks.len());
        let (mut len, mut at) = (0, 0);
        for (k, b) in blocks.iter().enumerate() {
            offset.push(len);
            start.push(at);
            len += b.len() * b.len();
            at += b.len();
            for (i, &d) in b.iter().enumerate() {
                if d >= n || of[d].0 != usize::MAX {
                    return Err(format!(
                        "leaf DOF {d} is in two cell blocks or outside the leaf"
                    ));
                }
                if i > 0 && b[i - 1] > d {
                    return Err(format!("cell block {k} is not in ascending order"));
                }
                of[d] = (k, i);
            }
        }
        if let Some(d) = of.iter().position(|x| x.0 == usize::MAX) {
            return Err(format!("leaf DOF {d} is in no cell block"));
        }
        Ok(CellBlockLayout {
            blocks,
            of,
            offset,
            start,
            len,
        })
    }

    /// The number of leaf DOFs.
    pub fn n(&self) -> usize {
        self.of.len()
    }

    /// The blocks' leaf DOFs.
    pub fn blocks(&self) -> &[Vec<usize>] {
        &self.blocks
    }

    /// The storage's length: the sum of the blocks' squared sizes.
    pub fn storage_len(&self) -> usize {
        self.len
    }

    /// Where block `k`'s storage starts.
    pub fn block_offset(&self, k: usize) -> usize {
        self.offset[k]
    }

    pub(crate) fn same_block(&self, row: usize, col: usize) -> bool {
        self.of[row].0 == self.of[col].0
    }

    /// The storage offset of entry `(row, col)` (leaf indices), or why it
    /// has none.
    pub fn offset(&self, row: usize, col: usize) -> Result<usize, String> {
        let ((kr, i), (kc, j)) = (self.of[row], self.of[col]);
        if kr != kc {
            return Err(format!(
                "entry ({row}, {col}) couples cell blocks {kr} and {kc}"
            ));
        }
        Ok(self.offset[kr] + j * self.blocks[kr].len() + i)
    }
}

impl Structure {
    /// The coarsest structure all of `structures` share (§2): equal
    /// `block_diagonal` structures stay block diagonal; any other mix is dense.
    pub fn common(structures: impl IntoIterator<Item = Structure>) -> Structure {
        let mut it = structures.into_iter();
        let Some(first) = it.next() else {
            return Structure::Dense;
        };
        if it.all(|s| s == first) {
            first
        } else {
            Structure::Dense
        }
    }
}

/// Storage `jac` accumulates into (spec/operator-interface.md §4).
#[derive(Debug, PartialEq)]
pub enum MatrixStorage<T> {
    /// An `N × N` column-major matrix: entry `(i, j)` at `j·N + i`.
    Dense { n: usize, data: Vec<T> },
    /// `ncells` dense `n × n` blocks, lane-innermost: entry `(i, j)` of cell
    /// `c` at `(i·n + j)·ncells + c`.
    BlockDiagonal {
        ncells: usize,
        n: usize,
        data: Vec<T>,
    },
    /// `column` storage (D131, D153) of `layout`: per column, LAPACK band
    /// storage of its `m × m` matrix with room for pivoting's fill,
    /// `ld = 2kl + ku + 1` rows by `m` columns, column-major, local entry
    /// `(r, c)` of column `col` at `col·ld·m + c·ld + kl + ku + r − c`; then
    /// the diagonal of the decoupled DOFs, in their order; then the
    /// couplings, in theirs; then each column's border blocks `B`, `C` and
    /// `D` (D191), each dense and column-major.
    Banded {
        layout: Arc<ColumnLayout>,
        data: Vec<T>,
    },
    /// `cell_block` storage (D179) of `layout`: each cell block's dense
    /// `m × m` matrix, column-major, the blocks one after another.
    CellBlock {
        layout: Arc<CellBlockLayout>,
        data: Vec<T>,
    },
    /// Independent cell blocks in the fixed factor slot order (D246).
    StaticBlock {
        ncells: usize,
        pattern: Arc<crate::static_block::StaticBlockPattern>,
        data: Vec<T>,
    },
    /// Sparse independent cell blocks, including lane-innermost storage for a
    /// certified pattern.
    SparseBlock(SparseBlockMatrix<T>),
}

impl<T: Clone> Clone for MatrixStorage<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Dense { n, data } => Self::Dense {
                n: *n,
                data: data.clone(),
            },
            Self::BlockDiagonal { ncells, n, data } => Self::BlockDiagonal {
                ncells: *ncells,
                n: *n,
                data: data.clone(),
            },
            Self::Banded { layout, data } => Self::Banded {
                layout: Arc::clone(layout),
                data: data.clone(),
            },
            Self::CellBlock { layout, data } => Self::CellBlock {
                layout: Arc::clone(layout),
                data: data.clone(),
            },
            Self::StaticBlock {
                ncells,
                pattern,
                data,
            } => Self::StaticBlock {
                ncells: *ncells,
                pattern: Arc::clone(pattern),
                data: data.clone(),
            },
            Self::SparseBlock(a) => Self::SparseBlock(a.clone()),
        }
    }

    /// `of`, in the memory this matrix has where it is of the same kind and
    /// that is enough: a solve that takes a kept matrix back in every step
    /// asks the allocator for nothing. A new kind of storage needs its line
    /// here.
    fn clone_from(&mut self, of: &Self) {
        match (&mut *self, of) {
            (Self::Dense { n, data }, Self::Dense { n: m, data: from }) => {
                *n = *m;
                data.clone_from(from);
            }
            (
                Self::BlockDiagonal { ncells, n, data },
                Self::BlockDiagonal {
                    ncells: cells,
                    n: m,
                    data: from,
                },
            ) => {
                (*ncells, *n) = (*cells, *m);
                data.clone_from(from);
            }
            (
                Self::Banded { layout, data },
                Self::Banded {
                    layout: l,
                    data: from,
                },
            ) => {
                layout.clone_from(l);
                data.clone_from(from);
            }
            (
                Self::CellBlock { layout, data },
                Self::CellBlock {
                    layout: l,
                    data: from,
                },
            ) => {
                layout.clone_from(l);
                data.clone_from(from);
            }
            (
                Self::StaticBlock {
                    ncells,
                    pattern,
                    data,
                },
                Self::StaticBlock {
                    ncells: cells,
                    pattern: p,
                    data: from,
                },
            ) => {
                *ncells = *cells;
                pattern.clone_from(p);
                data.clone_from(from);
            }
            (Self::SparseBlock(a), Self::SparseBlock(b)) => a.clone_from(b),
            (to, _) => *to = of.clone(),
        }
    }
}

impl<T: Scalar> MatrixStorage<T> {
    /// Zeroed storage for a structure over a state of length `n_state`.
    pub fn zeros(structure: Structure, n_state: usize) -> Self {
        match structure {
            Structure::Dense => MatrixStorage::Dense {
                n: n_state,
                data: vec![T::zero(); n_state * n_state],
            },
            Structure::BlockDiagonal { ncells, n } => MatrixStorage::BlockDiagonal {
                ncells,
                n,
                data: vec![T::zero(); ncells * n * n],
            },
            Structure::Column { .. } => {
                Self::banded(Arc::new(ColumnLayout::from_structure(structure)))
            }
        }
    }

    pub(crate) fn for_solver(structure: Structure, n: usize, kind: LinsolveKind) -> Self {
        match (structure, kind) {
            // The lanes partition all `n` DOFs of the state, not the
            // structure's `n` DOFs per cell.
            (Structure::BlockDiagonal { ncells, .. }, LinsolveKind::SparseBlockLu) => {
                Self::SparseBlock(SparseBlockMatrix::uniform(ncells, n))
            }
            _ => Self::zeros(structure, n),
        }
    }

    pub(crate) fn sparse_cell_block(layout: Arc<CellBlockLayout>) -> Self {
        Self::SparseBlock(SparseBlockMatrix::mixed(layout))
    }

    pub(crate) fn static_block(
        ncells: usize,
        pattern: Arc<crate::static_block::StaticBlockPattern>,
    ) -> Self {
        Self::StaticBlock {
            ncells,
            data: vec![T::zero(); ncells * pattern.len()],
            pattern,
        }
    }

    pub(crate) fn reduced_block(ncells: usize, pattern: Arc<BlockReduction>) -> Self {
        Self::SparseBlock(SparseBlockMatrix::reduced(ncells, pattern))
    }

    /// Zeroed banded storage for an explicit, possibly mixed column layout.
    pub fn banded(layout: Arc<ColumnLayout>) -> Self {
        Self::Banded {
            data: vec![T::zero(); layout.storage_len()],
            layout,
        }
    }

    /// Zeroed `cell_block` storage of `layout` (D179).
    pub fn cell_block(layout: Arc<CellBlockLayout>) -> Self {
        Self::CellBlock {
            data: vec![T::zero(); layout.storage_len()],
            layout,
        }
    }

    /// Sets every entry to zero.
    pub fn clear(&mut self) {
        match self {
            MatrixStorage::SparseBlock(a) => a.clear(),
            _ => self.data_mut().fill(T::zero()),
        }
    }

    /// The stored entries.
    pub fn data(&self) -> &[T] {
        match self {
            MatrixStorage::SparseBlock(a) => &a.data,
            MatrixStorage::Dense { data, .. }
            | MatrixStorage::BlockDiagonal { data, .. }
            | MatrixStorage::StaticBlock { data, .. }
            | MatrixStorage::Banded { data, .. }
            | MatrixStorage::CellBlock { data, .. } => data,
        }
    }

    /// The stored entries, mutably.
    pub fn data_mut(&mut self) -> &mut [T] {
        match self {
            MatrixStorage::SparseBlock(a) => &mut a.data,
            MatrixStorage::Dense { data, .. }
            | MatrixStorage::BlockDiagonal { data, .. }
            | MatrixStorage::StaticBlock { data, .. }
            | MatrixStorage::Banded { data, .. }
            | MatrixStorage::CellBlock { data, .. } => data,
        }
    }

    /// Adds `v` to the entry at state indices `(row, col)`. For block-diagonal
    /// storage both indices must be in the same cell. With a certified
    /// pattern, nonzero values must also belong to that pattern.
    pub fn add(&mut self, row: usize, col: usize, v: T) {
        match self {
            MatrixStorage::SparseBlock(a) => a.add(row, col, v),
            MatrixStorage::Dense { n, data } => data[col * *n + row] += v,
            MatrixStorage::BlockDiagonal { ncells, n, data } => {
                let (i, c) = (row / *ncells, row % *ncells);
                let (j, c2) = (col / *ncells, col % *ncells);
                assert_eq!(c, c2, "block-diagonal entry ({row}, {col}) crosses cells");
                data[(i * *n + j) * *ncells + c] += v;
            }
            MatrixStorage::StaticBlock {
                ncells,
                pattern,
                data,
            } => {
                let (i, c) = (row / *ncells, row % *ncells);
                let (j, c2) = (col / *ncells, col % *ncells);
                assert_eq!(c, c2, "block-diagonal entry ({row}, {col}) crosses cells");
                if let Some(slot) = pattern.slot(i, j) {
                    data[slot * *ncells + c] += v;
                } else {
                    assert!(
                        v == T::zero() && i < pattern.size() && j < pattern.size(),
                        "block-diagonal entry ({row}, {col}) is outside its pattern"
                    );
                }
            }
            MatrixStorage::Banded { layout, data } => {
                let k = layout
                    .offset(row, col)
                    .unwrap_or_else(|e| panic!("column Jacobian: {e}"));
                data[k] += v;
            }
            MatrixStorage::CellBlock { layout, data } => {
                let k = layout
                    .offset(row, col)
                    .unwrap_or_else(|e| panic!("cell block Jacobian: {e}"));
                data[k] += v;
            }
        }
    }

    /// The entry at state indices `(row, col)` (zero off the blocks).
    pub fn get(&self, row: usize, col: usize) -> T {
        if let MatrixStorage::SparseBlock(a) = self {
            return a.get(row, col);
        }
        self.get_stored(row, col).unwrap_or_else(T::zero)
    }

    /// The entry at state indices `(row, col)` if it belongs to the storage
    /// pattern, including stored zeros.
    pub fn get_stored(&self, row: usize, col: usize) -> Option<T> {
        match self {
            MatrixStorage::SparseBlock(a) => a.get_stored(row, col),
            MatrixStorage::Dense { n, data } => Some(data[col * *n + row]),
            MatrixStorage::BlockDiagonal { ncells, n, data } => {
                let (i, c) = (row / *ncells, row % *ncells);
                let (j, c2) = (col / *ncells, col % *ncells);
                if c != c2 {
                    None
                } else {
                    Some(data[(i * *n + j) * *ncells + c])
                }
            }
            MatrixStorage::StaticBlock {
                ncells,
                pattern,
                data,
            } => {
                let (i, c) = (row / *ncells, row % *ncells);
                let (j, c2) = (col / *ncells, col % *ncells);
                if c != c2 {
                    None
                } else {
                    pattern.slot(i, j).map(|slot| data[slot * *ncells + c])
                }
            }
            MatrixStorage::Banded { layout, data } => layout.offset(row, col).ok().map(|k| data[k]),
            MatrixStorage::CellBlock { layout, data } => {
                layout.offset(row, col).ok().map(|k| data[k])
            }
        }
    }

    /// Writes `σ I − J` into `self`, with `J` in `jac` (same shape): each
    /// diagonal entry is `σ − J_ii`, rounded once, and each other entry
    /// `−J_ij`. This is the `Ŵ = I/(hγ) − J` of spec/methods.md §4.1 with
    /// `σ = 1/(hγ)`, the exact negation of OrdinaryDiffEq's stored
    /// `W = J − I/(hγ)` (OrdinaryDiffEqDifferentiation `calc_W`).
    pub fn shifted_negation(&mut self, jac: &MatrixStorage<T>, sigma: T) {
        self.shifted_negation_masked(jac, sigma, None)
    }

    /// [`Self::shifted_negation`] with a mass mask (an index-1 DAE,
    /// spec/methods.md §14): `σM − J`, whose diagonal entry on an algebraic
    /// row (`mass[i]` true) is `−J_ii`.
    pub fn shifted_negation_masked(
        &mut self,
        jac: &MatrixStorage<T>,
        sigma: T,
        mass: Option<&[bool]>,
    ) {
        let alg = |i: usize| mass.is_some_and(|m| m[i]);
        match (self, jac) {
            (MatrixStorage::SparseBlock(a), MatrixStorage::SparseBlock(j)) => {
                a.shift(j, sigma, mass)
            }
            (MatrixStorage::Dense { n, data }, MatrixStorage::Dense { n: n2, data: j }) => {
                assert_eq!(n, n2);
                for col in 0..*n {
                    for row in 0..*n {
                        let k = col * *n + row;
                        data[k] = if row == col && !alg(row) {
                            sigma - j[k]
                        } else {
                            -j[k]
                        };
                    }
                }
            }
            (
                MatrixStorage::BlockDiagonal { ncells, n, data },
                MatrixStorage::BlockDiagonal {
                    ncells: c2,
                    n: n2,
                    data: j,
                },
            ) => {
                assert_eq!((*ncells, *n), (*c2, *n2));
                let nc = *ncells;
                for i in 0..*n {
                    for jj in 0..*n {
                        let base = (i * *n + jj) * nc;
                        for c in 0..nc {
                            data[base + c] = if i == jj && !alg(i * nc + c) {
                                sigma - j[base + c]
                            } else {
                                -j[base + c]
                            };
                        }
                    }
                }
            }
            (
                MatrixStorage::Banded { layout, data },
                MatrixStorage::Banded {
                    layout: l2,
                    data: j,
                },
            ) => {
                assert_eq!(layout, l2);
                for (x, jx) in data.iter_mut().zip(j.iter()) {
                    *x = -*jx;
                }
                for col in 0..layout.ncols() {
                    for c in 0..layout.m() {
                        if !alg(layout.dof(col, c)) {
                            let k = layout.band_at(col, c, c);
                            data[k] = sigma - j[k];
                        }
                    }
                }
                for col in 0..layout.ncols() {
                    for i in 0..layout.border() {
                        if !alg(layout.border_dof(col, i)) {
                            let k = layout.d_at(col, i, i);
                            data[k] = sigma - j[k];
                        }
                    }
                }
                let nb = layout.nband();
                for (k, &d) in layout.decoupled().iter().enumerate() {
                    if !alg(d) {
                        data[nb + k] = sigma - j[nb + k];
                    }
                }
            }
            (
                MatrixStorage::CellBlock { layout, data },
                MatrixStorage::CellBlock {
                    layout: l2,
                    data: j,
                },
            ) => {
                assert_eq!(layout, l2);
                for (x, jx) in data.iter_mut().zip(j.iter()) {
                    *x = -*jx;
                }
                for d in 0..layout.n() {
                    if !alg(d) {
                        let k = layout.offset(d, d).expect("a diagonal entry");
                        data[k] = sigma - j[k];
                    }
                }
            }
            (
                MatrixStorage::StaticBlock {
                    ncells,
                    pattern,
                    data,
                },
                MatrixStorage::StaticBlock {
                    ncells: c2,
                    pattern: p2,
                    data: j,
                },
            ) => {
                assert_eq!(ncells, c2);
                assert!(Arc::ptr_eq(pattern, p2) || pattern == p2);
                pattern.shift(*ncells, data, j, sigma, mass);
            }
            _ => panic!("shifted_negation: storage shapes differ"),
        }
    }
}

/// The exponent `e` of `x = m·2^e`, `1 ≤ m < 2`, for a positive finite `x`
/// (Julia's `exponent`).
fn exponent(x: f64) -> i32 {
    let f = ((x.to_bits() >> 52) & 0x7ff) as i32;
    if f == 0 {
        exponent(x * 2f64.powi(64)) - 64
    } else {
        f - 1023
    }
}

/// The largest and the smallest nonzero magnitude of a row's entries.
#[derive(Debug, Clone, Copy)]
pub struct RowRange {
    pub max: f64,
    pub min: f64,
}

impl Default for RowRange {
    fn default() -> Self {
        RowRange {
            max: 0.0,
            min: f64::INFINITY,
        }
    }
}

impl RowRange {
    /// Takes in an entry; a NaN changes neither bound.
    #[inline]
    pub fn add<T: Scalar>(&mut self, v: T) {
        let a = v.to_f64().abs();
        if a > self.max {
            self.max = a;
        }
        if a > 0.0 && a < self.min {
            self.min = a;
        }
    }
}

/// Row equilibration's scale (D194, spec/methods.md §4.2) for a row of
/// magnitudes `r`: `2^s` with `s = −e(max)`, `e` the binary exponent, so the
/// scaled row's largest magnitude lies in `[1, 2)`; but `s` is raised so
/// that the row's smallest nonzero magnitude stays a normal number of `T`,
/// then lowered so that its largest does not overflow, then clamped so that
/// the scale itself is normal, so the scaling is exact. A row that is zero
/// or whose largest magnitude is not finite keeps the scale 1.
pub fn row_scale<T: Scalar>(r: RowRange) -> T {
    if !(r.max > 0.0 && r.max.is_finite()) {
        return T::from_f64(1.0);
    }
    let (lo, hi) = if T::NAME == "f32" {
        (-126, 127)
    } else {
        (-1022, 1023)
    };
    let (emax, emin) = (exponent(r.max), exponent(r.min));
    let s = (-emax).max(lo - emin).min(hi - emax).clamp(lo, hi);
    T::from_f64(pow2(s))
}

/// `2^s` for `−1022 ≤ s ≤ 1023`, built from its bits: exact, as `powi` is
/// for a normal power of two, without its loop.
#[inline]
fn pow2(s: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&s));
    f64::from_bits(((s + 1023) as u64) << 52)
}

pub(crate) fn lu_multiple<T: Scalar>(entry: T, pivot: T, inverse: T) -> T {
    if inverse.is_finite() {
        entry * inverse
    } else {
        entry / pivot
    }
}

pub(crate) fn lost_division<T: Scalar>(entry: T, multiple: T) -> bool {
    entry != T::zero() && multiple.to_f64().abs() < min_normal::<T>()
}

fn min_normal<T: Scalar>() -> f64 {
    if T::NAME == "f32" {
        f64::from(f32::MIN_POSITIVE)
    } else {
        f64::MIN_POSITIVE
    }
}

/// Scale a leaf-order vector, and report whether the operation leaves the
/// normal range. A subnormal transpose intermediate can already be rounded
/// even when multiplying it by the row scale would give a normal result.
fn scale_by<T: Scalar>(b: &mut [T], d: &[T], transpose: bool) -> bool {
    let min_normal = min_normal::<T>();
    let mut exact = true;
    for (x, &s) in b.iter_mut().zip(d) {
        let original = *x;
        *x *= s;
        if s != T::from_f64(1.0) && original != T::zero() {
            let intermediate = if transpose { original } else { *x };
            exact &= x.is_finite() && intermediate.to_f64().abs() >= min_normal;
        }
    }
    exact
}

pub(crate) fn has_row_scaling<T: Scalar>(scales: &[T]) -> bool {
    scales.iter().any(|&s| s != T::from_f64(1.0))
}

/// Scratch for preserving the RHS during the fast solve. Factorizations can
/// be shared by read-only callers, so each one leases this buffer in turn.
#[derive(Debug)]
pub(crate) struct SolveBuffer<T>(std::sync::Mutex<Vec<T>>);

impl<T> Default for SolveBuffer<T> {
    fn default() -> Self {
        Self(std::sync::Mutex::new(Vec::new()))
    }
}

impl<T> Clone for SolveBuffer<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T: Scalar> SolveBuffer<T> {
    pub(crate) fn bytes(&self) -> usize {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .capacity()
            * std::mem::size_of::<T>()
    }

    pub(crate) fn solve(
        &self,
        b: &mut [T],
        equilibrated: bool,
        solve: impl Fn(&mut [T], bool) -> bool,
        retry: impl FnOnce(&[T], bool) -> Option<Vec<T>>,
        scales: &[T],
        transpose: bool,
    ) -> bool {
        if !equilibrated {
            return solve(b, transpose);
        }
        let mut scaled = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        scaled.clear();
        scaled.extend_from_slice(b);
        let exact = if transpose {
            let min_normal = min_normal::<T>();
            let normal_rhs = b
                .iter()
                .all(|&v| v == T::zero() || v.to_f64().abs() >= min_normal);
            let exact = solve(&mut scaled, true);
            scale_by(&mut scaled, scales, true) && normal_rhs && exact
        } else {
            let exact = scale_by(&mut scaled, scales, false);
            solve(&mut scaled, false);
            exact
        };
        let exact = exact && scaled.iter().all(|v| v.is_finite());
        if !exact {
            if let Some(result) = retry(b, transpose) {
                if result.iter().all(|v| v.is_finite()) {
                    b.copy_from_slice(&result);
                    return true;
                }
            }
        }
        b.copy_from_slice(&scaled);
        exact
    }
}

/// A dense LU factorization with partial pivoting (`dense_lu`).
#[derive(Debug, Clone)]
pub struct DenseLu<T> {
    n: usize,
    /// `L` (unit, below the diagonal) and `U` of the row-scaled matrix,
    /// column-major.
    lu: Vec<T>,
    /// The row scales (D194).
    rs: Vec<T>,
    original: Vec<T>,
    /// What the row scales are found from.
    ranges: Vec<RowRange>,
    solve_buffer: SolveBuffer<T>,
    /// Row interchanges: row `k` was swapped with row `piv[k] ≥ k`.
    piv: Vec<usize>,
    /// Whether the last factorization succeeded.
    ok: bool,
}

impl<T: Scalar> DenseLu<T> {
    /// An empty factorization for `n × n` matrices.
    pub fn new(n: usize) -> Self {
        DenseLu {
            n,
            lu: vec![T::zero(); n * n],
            rs: vec![T::from_f64(1.0); n],
            original: Vec::new(),
            ranges: Vec::new(),
            solve_buffer: SolveBuffer::default(),
            piv: (0..n).collect(),
            ok: false,
        }
    }

    /// Makes this an empty factorization for `n × n` matrices, in the memory
    /// it has when that is enough.
    pub fn reset(&mut self, n: usize) {
        self.n = n;
        self.lu.clear();
        self.lu.resize(n * n, T::zero());
        self.rs.clear();
        self.rs.resize(n, T::from_f64(1.0));
        self.original.clear();
        self.piv.clear();
        self.piv.extend(0..n);
        self.ok = false;
    }

    /// Factors the column-major `n × n` matrix `a`. Returns `false` (and the
    /// factorization is unusable) when a pivot is zero.
    pub fn factor(&mut self, a: &[T]) -> bool {
        self.original.clear();
        if !self.factor_impl(a, true) {
            return has_row_scaling(&self.rs) && self.factor_impl(a, false);
        }
        if has_row_scaling(&self.rs) {
            self.original.extend_from_slice(a);
        }
        true
    }

    fn factor_impl(&mut self, a: &[T], equilibrate: bool) -> bool {
        let n = self.n;
        assert_eq!(a.len(), n * n);
        self.lu.copy_from_slice(a);
        let m = &mut self.lu;
        self.ok = false;
        // Row equilibration (D194).
        self.rs.fill(T::from_f64(1.0));
        if equilibrate {
            let amax = &mut self.ranges;
            amax.clear();
            amax.resize(n, RowRange::default());
            for j in 0..n {
                for i in 0..n {
                    amax[i].add(m[j * n + i]);
                }
            }
            for (r, &x) in self.rs.iter_mut().zip(&*amax) {
                *r = row_scale(x);
            }
            for j in 0..n {
                for i in 0..n {
                    m[j * n + i] *= self.rs[i];
                }
            }
        }
        let scaled = has_row_scaling(&self.rs);
        for k in 0..n {
            // Pivot: the first row i ≥ k of largest |a_ik|.
            let mut kp = k;
            let mut amax = m[k * n + k].to_f64().abs();
            for i in k + 1..n {
                let ai = m[k * n + i].to_f64().abs();
                if ai > amax {
                    kp = i;
                    amax = ai;
                }
            }
            self.piv[k] = kp;
            if m[k * n + kp] == T::zero() {
                return false;
            }
            if kp != k {
                for j in 0..n {
                    m.swap(j * n + k, j * n + kp);
                }
            }
            let pivot = m[k * n + k];
            let inv = T::from_f64(1.0) / pivot;
            for i in k + 1..n {
                let entry = m[k * n + i];
                let multiple = lu_multiple(entry, pivot, inv);
                if scaled && entry != T::zero() && multiple == T::zero() {
                    return false;
                }
                m[k * n + i] = multiple;
            }
            for j in k + 1..n {
                let akj = m[j * n + k];
                for i in k + 1..n {
                    let lik = m[k * n + i];
                    m[j * n + i] -= lik * akj;
                }
            }
        }
        if has_row_scaling(&self.rs) && self.lu.iter().any(|v| !v.is_finite()) {
            return false;
        }
        self.ok = true;
        true
    }

    /// Solves `A x = b` in place.
    pub fn solve(&self, b: &mut [T]) {
        self.solve_impl(b, false);
    }

    /// Solves the transposed system in place.
    pub fn solve_t(&self, b: &mut [T]) {
        self.solve_impl(b, true);
    }

    fn solve_impl(&self, b: &mut [T], transpose: bool) -> bool {
        let b = &mut b[..self.n];
        self.solve_buffer.solve(
            b,
            !self.original.is_empty(),
            |b, transpose| {
                if transpose {
                    self.solve_t_scaled(b)
                } else {
                    self.solve_scaled(b);
                    true
                }
            },
            |b, transpose| {
                let mut original = Self::new(self.n);
                if !original.factor_impl(&self.original, false) {
                    return None;
                }
                let mut result = b.to_vec();
                if transpose {
                    original.solve_t_scaled(&mut result);
                } else {
                    original.solve_scaled(&mut result);
                }
                Some(result)
            },
            &self.rs,
            transpose,
        )
    }

    fn solve_scaled(&self, b: &mut [T]) {
        debug_assert!(self.ok);
        let (n, m) = (self.n, &self.lu);
        for k in 0..n {
            b.swap(k, self.piv[k]);
        }
        for j in 0..n {
            let bj = b[j];
            for i in j + 1..n {
                b[i] -= m[j * n + i] * bj;
            }
        }
        for j in (0..n).rev() {
            let xj = b[j] / m[j * n + j];
            b[j] = xj;
            for i in 0..j {
                b[i] -= m[j * n + i] * xj;
            }
        }
    }

    /// Solves `Aᵀ x = b` in place.
    fn solve_t_scaled(&self, b: &mut [T]) -> bool {
        debug_assert!(self.ok);
        let mut exact = true;
        let (n, m) = (self.n, &self.lu);
        // Uᵀ z = b: column j of Uᵀ is row j of U.
        for j in 0..n {
            let zj = b[j] / m[j * n + j];
            exact &= !lost_division(b[j], zj);
            b[j] = zj;
            for i in j + 1..n {
                b[i] -= m[i * n + j] * zj;
            }
        }
        // Lᵀ y = z.
        for j in (0..n).rev() {
            let yj = b[j];
            for i in 0..j {
                b[i] -= m[i * n + j] * yj;
            }
        }
        for k in (0..n).rev() {
            b.swap(k, self.piv[k]);
        }
        exact
    }
}

/// A batched LU of `ncells` independent `n × n` blocks, lane-innermost (`block_lu`).
#[derive(Debug, Clone)]
pub struct BlockLu<T> {
    ncells: usize,
    n: usize,
    pivot: bool,
    reduction: Option<Arc<BlockReduction>>,
    reduced: bool,
    /// Original structural entries, saved only when accepting a weak pivot.
    weak_matrix: Vec<T>,
    /// Value of unstored entries in a saved compact matrix.
    weak_implicit_zero: T,
    /// Factors, lane-innermost in the reduction's slots or in dense order.
    lu: Vec<T>,
    /// Row interchanges per lane: `piv[k·ncells + c]`.
    piv: Vec<usize>,
    /// The row scales (D194), species-major: row `i` of lane `c` at
    /// `i·ncells + c`.
    rs: Vec<T>,
    original: Vec<T>,
    solve_buffer: SolveBuffer<T>,
    original_implicit_zero: Option<T>,
    /// Scratch per lane for one pivot column: its largest magnitude, and the
    /// pivot's reciprocal.
    amax: Vec<f64>,
    inv: Vec<T>,
    /// Scratch per lane for row equilibration: the row's largest and
    /// smallest nonzero magnitudes.
    row_max: Vec<f64>,
    row_min: Vec<f64>,
    /// The reduction's slots grouped by row (CSR: row `i`'s slots are
    /// `row_slots[row_start[i]..row_start[i + 1]]`), built once per
    /// reduction for [`equilibrate`](Self::equilibrate).
    row_start: Vec<usize>,
    row_slots: Vec<usize>,
    ok: bool,
}

impl<T: Scalar> BlockLu<T> {
    /// An empty factorization; `pivot` is `block_lu.pivot`.
    pub fn new(ncells: usize, n: usize, pivot: bool) -> Self {
        BlockLu {
            ncells,
            n,
            pivot,
            reduction: None,
            reduced: false,
            weak_matrix: Vec::new(),
            weak_implicit_zero: T::zero(),
            lu: Vec::new(),
            piv: (0..n)
                .flat_map(|k| std::iter::repeat_n(k, ncells))
                .collect(),
            rs: vec![T::from_f64(1.0); ncells * n],
            original: Vec::new(),
            solve_buffer: SolveBuffer::default(),
            original_implicit_zero: None,
            amax: vec![0.0; ncells],
            inv: vec![T::zero(); ncells],
            row_max: Vec::new(),
            row_min: Vec::new(),
            row_start: Vec::new(),
            row_slots: Vec::new(),
            ok: false,
        }
    }

    /// Install a reduction certified from the union of the structural
    /// nonzeros of all matrices this workspace will factor.
    pub fn set_reduction(&mut self, reduction: Arc<BlockReduction>) {
        assert_eq!(self.n, reduction.size());
        self.reduced = false;
        self.weak_matrix.clear();
        self.original.clear();
        self.ok = false;
        // The slots of each row, for equilibration.
        let n = self.n;
        let mut count = vec![0usize; n + 1];
        for &k in reduction.positions() {
            count[k / n + 1] += 1;
        }
        for i in 0..n {
            count[i + 1] += count[i];
        }
        let mut next = count.clone();
        let mut slots = vec![0usize; reduction.positions().len()];
        for (slot, &k) in reduction.positions().iter().enumerate() {
            let i = k / n;
            slots[next[i]] = slot;
            next[i] += 1;
        }
        self.row_start = count;
        self.row_slots = slots;
        self.reduction = Some(reduction);
    }

    /// Factors every block of `a` (lane-innermost). Returns `false` when any
    /// lane has a zero pivot.
    pub fn factor(&mut self, a: &[T]) -> bool {
        assert_eq!(a.len(), self.ncells * self.n * self.n);
        self.factor_with_retry(a, None)
    }

    fn factor_with_retry(&mut self, a: &[T], implicit_zero: Option<T>) -> bool {
        self.original.clear();
        if !self.factor_impl(a, implicit_zero, true) {
            return has_row_scaling(&self.rs) && self.factor_impl(a, implicit_zero, false);
        }
        if has_row_scaling(&self.rs) {
            self.original.extend_from_slice(a);
            self.original_implicit_zero = implicit_zero;
        }
        true
    }

    fn factor_impl(&mut self, a: &[T], implicit_zero: Option<T>, equilibrate: bool) -> bool {
        self.rs.fill(T::from_f64(1.0));
        if self.try_reduction(a, implicit_zero, equilibrate) {
            return true;
        }
        if let Some(zero) = implicit_zero {
            let reduction = self.reduction.clone().expect("a block reduction");
            self.expand_pattern(reduction.entries(), a, zero);
        } else {
            self.lu.clear();
            self.lu.extend_from_slice(a);
        }
        if equilibrate {
            self.equilibrate(None);
        }
        if !self.factor_dense()
            || (has_row_scaling(&self.rs) && self.lu.iter().any(|v| !v.is_finite()))
        {
            self.ok = false;
            return false;
        }
        true
    }

    /// Row equilibration (D194) of the matrix in the workspace: dense
    /// (`positions` `None`), or compact in the slots of the reduction
    /// (slot `s` holds flat position `positions[s] = i·n + j`).
    ///
    /// One pass over the matrix, row by row: each row's range over its
    /// entries, per lane, then its scale and the scaling of the row while
    /// it is still in cache. A row's range does not depend on the order its
    /// entries are taken in, so the scales are those of a column-ordered
    /// pass.
    fn equilibrate(&mut self, positions: Option<&[usize]>) {
        let (nc, n) = (self.ncells, self.n);
        self.row_max.resize(nc, 0.0);
        self.row_min.resize(nc, 0.0);
        let compact = positions.is_some();
        debug_assert!(!compact || self.row_start.len() == n + 1);
        for i in 0..n {
            let slots: &[usize] = if compact {
                &self.row_slots[self.row_start[i]..self.row_start[i + 1]]
            } else {
                &[]
            };
            let nslots = if compact { slots.len() } else { n };
            let slot_at = |q: usize| if compact { slots[q] } else { i * n + q };
            let (mx, mn) = (&mut self.row_max, &mut self.row_min);
            mx.fill(0.0);
            mn.fill(f64::INFINITY);
            for q in 0..nslots {
                let base = slot_at(q) * nc;
                let row = &self.lu[base..base + nc];
                for ((m, l), v) in mx.iter_mut().zip(mn.iter_mut()).zip(row) {
                    let a = v.to_f64().abs();
                    if a > *m {
                        *m = a;
                    }
                    if a > 0.0 && a < *l {
                        *l = a;
                    }
                }
            }
            let rs = &mut self.rs[i * nc..(i + 1) * nc];
            for ((r, &max), &min) in rs.iter_mut().zip(mx.iter()).zip(mn.iter()) {
                *r = row_scale(RowRange { max, min });
            }
            if rs.iter().all(|&r| r == T::from_f64(1.0)) {
                continue;
            }
            for q in 0..nslots {
                let base = slot_at(q) * nc;
                for (v, &r) in self.lu[base..base + nc].iter_mut().zip(rs.iter()) {
                    *v *= r;
                }
            }
        }
    }

    fn factor_reduced_matrix(&mut self, a: &SparseBlockMatrix<T>) -> bool {
        let (ncells, pattern, zero) = a.reduction().expect("a reduced block matrix");
        assert_eq!(self.ncells, ncells);
        let reduction = self.reduction.as_ref().expect("a block reduction");
        assert!(Arc::ptr_eq(reduction, pattern) || reduction == pattern);
        self.factor_with_retry(&a.data, Some(zero))
    }

    /// With compact input, `implicit_zero` supplies the value of unstored
    /// entries. Dense input already contains the fill positions.
    fn try_reduction(&mut self, a: &[T], implicit_zero: Option<T>, equilibrate: bool) -> bool {
        self.reduced = false;
        self.weak_matrix.clear();
        let Some(pattern) = self.reduction.clone() else {
            return false;
        };
        let nc = self.ncells;
        let len = pattern.positions().len() * nc;
        let was_dense = self.lu.len() > len;
        self.lu.resize(len, T::zero());
        if let Some(zero) = implicit_zero {
            let (entries, fill) = self.lu.split_at_mut(a.len());
            entries.copy_from_slice(a);
            fill.fill(zero);
        } else {
            for (slot, &k) in pattern.positions().iter().enumerate() {
                self.lu[slot * nc..(slot + 1) * nc].copy_from_slice(&a[k * nc..(k + 1) * nc]);
            }
        }
        if equilibrate {
            self.equilibrate(Some(pattern.positions()));
        }
        let Some(accepted) = pattern.factor(&mut self.lu, nc) else {
            return false;
        };
        // Keep the allocation across successive dense retries, then give it
        // back once reduced factors can take over.
        if was_dense {
            self.lu.shrink_to_fit();
        }
        if accepted == AcceptedReduction::BoundedGrowth {
            self.weak_implicit_zero = implicit_zero.unwrap_or_else(T::zero);
            if implicit_zero.is_some() {
                self.weak_matrix.extend_from_slice(a);
            } else {
                self.weak_matrix.reserve(pattern.entries().len() * nc);
                for &k in pattern.entries() {
                    self.weak_matrix.extend_from_slice(&a[k * nc..(k + 1) * nc]);
                }
            }
            // The saved matrix is row-scaled as the factors are, so its
            // fallback factorization solves the same scaled system.
            let n = self.n;
            for (slot, &k) in pattern.entries().iter().enumerate() {
                for c in 0..nc {
                    self.weak_matrix[slot * nc + c] *= self.rs[(k / n) * nc + c];
                }
            }
        }
        self.ok = true;
        self.reduced = true;
        true
    }

    fn expand_pattern(&mut self, positions: &[usize], data: &[T], zero: T) {
        let nc = self.ncells;
        self.lu.clear();
        self.lu.resize(nc * self.n * self.n, zero);
        for (slot, &k) in positions.iter().enumerate() {
            self.lu[k * nc..(k + 1) * nc].copy_from_slice(&data[slot * nc..(slot + 1) * nc]);
        }
    }

    /// Factors the dense matrix already in the workspace.
    fn factor_dense(&mut self) -> bool {
        let (nc, n) = (self.ncells, self.n);
        self.ok = false;
        let at = |i: usize, j: usize| (i * n + j) * nc;
        let scaled = has_row_scaling(&self.rs);
        for k in 0..n {
            let pk = k * nc;
            if self.pivot {
                // Per lane: the first row i ≥ k of largest |a_ik|.
                for c in 0..nc {
                    self.piv[pk + c] = k;
                }
                let amax = &mut self.amax;
                for (c, m) in amax.iter_mut().enumerate() {
                    *m = self.lu[at(k, k) + c].to_f64().abs();
                }
                for i in k + 1..n {
                    let ai = at(i, k);
                    for c in 0..nc {
                        let v = self.lu[ai + c].to_f64().abs();
                        if v > amax[c] {
                            amax[c] = v;
                            self.piv[pk + c] = i;
                        }
                    }
                }
                for c in 0..nc {
                    let kp = self.piv[pk + c];
                    if self.lu[at(kp, k) + c] == T::zero() {
                        return false;
                    }
                }
                for j in 0..n {
                    for c in 0..nc {
                        let kp = self.piv[pk + c];
                        if kp != k {
                            self.lu.swap(at(k, j) + c, at(kp, j) + c);
                        }
                    }
                }
            } else if (0..nc).any(|c| self.lu[at(k, k) + c] == T::zero()) {
                return false;
            }
            let inv = &mut self.inv;
            for (c, v) in inv.iter_mut().enumerate() {
                *v = T::from_f64(1.0) / self.lu[at(k, k) + c];
            }
            for i in k + 1..n {
                let ai = at(i, k);
                for c in 0..nc {
                    let entry = self.lu[ai + c];
                    let pivot = self.lu[at(k, k) + c];
                    let multiple = lu_multiple(entry, pivot, inv[c]);
                    if scaled && entry != T::zero() && multiple == T::zero() {
                        return false;
                    }
                    self.lu[ai + c] = multiple;
                }
            }
            for i in k + 1..n {
                for j in k + 1..n {
                    let (aij, aik, akj) = (at(i, j), at(i, k), at(k, j));
                    for c in 0..nc {
                        let d = self.lu[aik + c] * self.lu[akj + c];
                        self.lu[aij + c] -= d;
                    }
                }
            }
        }
        self.ok = true;
        true
    }

    fn solve_reduced(&self, b: &mut [T], transpose: bool) -> bool {
        let nc = self.ncells;
        let b = &mut b[..nc * self.n];
        let pattern = self.reduction.as_ref().expect("reduced factorization");
        let original_rhs = (!self.weak_matrix.is_empty()).then(|| b.to_vec());
        let exact = if transpose {
            pattern.solve_t(&self.lu, nc, b)
        } else {
            pattern.solve(&self.lu, nc, b);
            true
        };
        let Some(original_rhs) = original_rhs else {
            return exact;
        };
        if b.iter().all(|v| v.is_finite()) {
            return exact;
        }
        // A weak pivot can overflow substitution for this RHS even though
        // its factors are finite. Reconstruct the matrix only on that path.
        let mut dense = Self::new(nc, self.n, self.pivot);
        dense.expand_pattern(
            pattern.entries(),
            &self.weak_matrix,
            self.weak_implicit_zero,
        );
        if dense.factor_dense() {
            b.copy_from_slice(&original_rhs);
            if transpose {
                return dense.solve_t_scaled(b);
            } else {
                dense.solve_scaled(b);
                return true;
            }
        }
        exact
    }

    /// Solves every block's system in place; `b` is species-major (DOF `i` of
    /// cell `c` at `i·ncells + c`), which is lane-innermost.
    pub fn solve(&self, b: &mut [T]) {
        self.solve_impl(b, false);
    }

    /// Solves every block's transposed system in place.
    pub fn solve_t(&self, b: &mut [T]) {
        self.solve_impl(b, true);
    }

    fn solve_impl(&self, b: &mut [T], transpose: bool) {
        let b = &mut b[..self.ncells * self.n];
        self.solve_buffer.solve(
            b,
            !self.original.is_empty(),
            |b, transpose| {
                if transpose {
                    self.solve_t_scaled(b)
                } else {
                    self.solve_scaled(b);
                    true
                }
            },
            |b, transpose| {
                let mut original = Self::new(self.ncells, self.n, self.pivot);
                if let Some(reduction) = &self.reduction {
                    original.set_reduction(reduction.clone());
                }
                if !original.factor_impl(&self.original, self.original_implicit_zero, false) {
                    return None;
                }
                let mut result = b.to_vec();
                if transpose {
                    original.solve_t_scaled(&mut result);
                } else {
                    original.solve_scaled(&mut result);
                }
                Some(result)
            },
            &self.rs,
            transpose,
        );
    }

    /// The solve of the row-scaled system `(D A) x = b`.
    fn solve_scaled(&self, b: &mut [T]) {
        debug_assert!(self.ok);
        if self.reduced {
            self.solve_reduced(b, false);
            return;
        }
        let (nc, n, m) = (self.ncells, self.n, &self.lu);
        let at = |i: usize, j: usize| (i * n + j) * nc;
        if self.pivot {
            for k in 0..n {
                for c in 0..nc {
                    b.swap(k * nc + c, self.piv[k * nc + c] * nc + c);
                }
            }
        }
        for j in 0..n {
            for i in j + 1..n {
                let l = at(i, j);
                for c in 0..nc {
                    let d = m[l + c] * b[j * nc + c];
                    b[i * nc + c] -= d;
                }
            }
        }
        for j in (0..n).rev() {
            let d = at(j, j);
            for c in 0..nc {
                b[j * nc + c] = b[j * nc + c] / m[d + c];
            }
            for i in 0..j {
                let u = at(i, j);
                for c in 0..nc {
                    let d = m[u + c] * b[j * nc + c];
                    b[i * nc + c] -= d;
                }
            }
        }
    }

    /// The transposed solve of the row-scaled system, `(D A)ᵀ y = b`.
    fn solve_t_scaled(&self, b: &mut [T]) -> bool {
        debug_assert!(self.ok);
        let mut exact = true;
        if self.reduced {
            return self.solve_reduced(b, true);
        }
        let (nc, n, m) = (self.ncells, self.n, &self.lu);
        let at = |i: usize, j: usize| (i * n + j) * nc;
        for j in 0..n {
            let d = at(j, j);
            for c in 0..nc {
                let entry = b[j * nc + c];
                let result = entry / m[d + c];
                exact &= !lost_division(entry, result);
                b[j * nc + c] = result;
            }
            for i in j + 1..n {
                let u = at(j, i);
                for c in 0..nc {
                    let d = m[u + c] * b[j * nc + c];
                    b[i * nc + c] -= d;
                }
            }
        }
        for j in (0..n).rev() {
            for i in 0..j {
                let l = at(j, i);
                for c in 0..nc {
                    let d = m[l + c] * b[j * nc + c];
                    b[i * nc + c] -= d;
                }
            }
        }
        if self.pivot {
            for k in (0..n).rev() {
                for c in 0..nc {
                    b.swap(k * nc + c, self.piv[k * nc + c] * nc + c);
                }
            }
        }
        exact
    }
}

/// A per-column banded LU with partial pivoting (`banded`, D131;
/// spec/methods.md §4.2): `dense_lu`'s arithmetic on each column's
/// matrix in its layout order, restricted to the band. As in LAPACK's
/// `gbtrf`, exchanging rows `k` and `p` swaps their entries in columns `k`
/// onward only. The forward solve applies exchange `k` just before eliminating
/// column `k`, which gives each entry `dense_lu`'s operations in its order.
/// The transposed solve is `Uᵀ` by ascending columns, then for
/// `j = m−1, …, 0`: `y_j ← y_j − l_ij y_i` over ascending `i`, then exchange
/// `j` undone.
///
/// A column with a border (D191) is `[[A, B], [C, D]]`, solved through the
/// Schur complement of `A`: the factorization replaces `B` by
/// `Z = A⁻¹B` (one banded solve per border column) and factors
/// `S = D − C Z` (each entry `D_ij − Σ_l C_il Z_lj`, `l` ascending) by
/// `dense_lu`; `solve` takes `y = A⁻¹ b_A`, solves
/// `S x_B = b_B − C y` and sets `x_A = y − Z x_B`; `solve_t` solves
/// `Sᵀ y_B = b_B − Zᵀ b_A`, then `Aᵀ y_A = b_A − Cᵀ y_B`.
/// If either factorization fails, partial pivoting on the original full
/// column can use a border row as a pivot instead.
///
/// The decoupled DOFs of the layout (D153) make `W = [[W_c, B], [0, D]]`,
/// `D` diagonal: `solve` divides the decoupled entries by `D`, subtracts
/// each coupling's `B_rc x_c` from its row in ascending coupling order, then
/// solves the columns; `solve_t` solves the columns transposed, subtracts
/// each coupling's `B_rc y_r` from `c`'s entry, then divides by `D`.
#[derive(Debug, Clone)]
pub struct BandedLu<T> {
    layout: Arc<ColumnLayout>,
    lu: Vec<T>,
    /// Row interchanges: local row `k` of column `col` was swapped with row
    /// `piv[col·m + k] ≥ k`.
    piv: Vec<usize>,
    /// Each column's factored Schur complement, when the columns have a
    /// border.
    schur: Vec<DenseLu<T>>,
    /// Full factors for the columns that could not use the Schur complement.
    dense_columns: BTreeMap<usize, DenseLu<T>>,
    /// Row scales in leaf order.
    rs: Vec<T>,
    original: Vec<T>,
    solve_buffer: SolveBuffer<T>,
    ok: bool,
}

impl<T: Scalar> BandedLu<T> {
    /// An empty factorization for a uniform [`Structure::Column`].
    pub fn new(structure: Structure) -> Self {
        Self::with_layout(Arc::new(ColumnLayout::from_structure(structure)))
    }

    /// An empty factorization for an explicit, possibly mixed column layout.
    pub fn with_layout(layout: Arc<ColumnLayout>) -> Self {
        let nbd = layout.border();
        BandedLu {
            lu: vec![T::zero(); layout.storage_len()],
            piv: vec![0; layout.ncols() * layout.m()],
            schur: if nbd > 0 {
                (0..layout.ncols()).map(|_| DenseLu::new(nbd)).collect()
            } else {
                Vec::new()
            },
            dense_columns: BTreeMap::new(),
            rs: vec![T::from_f64(1.0); layout.n()],
            original: Vec::new(),
            solve_buffer: SolveBuffer::default(),
            layout,
            ok: false,
        }
    }

    /// Factors the banded storage `a`, returning `false` if a column or
    /// decoupled diagonal cannot be factored.
    pub fn factor(&mut self, a: &[T]) -> bool {
        self.original.clear();
        if !self.factor_impl(a, true) {
            return has_row_scaling(&self.rs) && self.factor_impl(a, false);
        }
        if has_row_scaling(&self.rs) {
            self.original.extend_from_slice(a);
        }
        true
    }

    fn factor_impl(&mut self, a: &[T], equilibrate: bool) -> bool {
        let lay = self.layout.clone();
        let (m, nbd) = (lay.m(), lay.border());
        assert_eq!(a.len(), lay.storage_len());
        self.lu.copy_from_slice(a);
        self.dense_columns.clear();
        self.ok = false;
        let nb = lay.nband();
        self.rs.fill(T::from_f64(1.0));
        if equilibrate {
            let mut ranges = vec![RowRange::default(); lay.n()];
            column_row_entries(&lay, |offset, row| ranges[row].add(a[offset]));
            for (scale, range) in self.rs.iter_mut().zip(ranges) {
                *scale = row_scale(range);
            }
            column_row_entries(&lay, |offset, row| self.lu[offset] *= self.rs[row]);
        }
        let scaled = has_row_scaling(&self.rs);
        if scaled && self.lu.iter().any(|v| !v.is_finite()) {
            return false;
        }
        for &d in &self.lu[nb..nb + lay.decoupled().len()] {
            if d == T::zero() || d.to_f64().is_nan() {
                return false;
            }
        }
        let mut y = vec![T::zero(); if nbd > 0 { m } else { 0 }];
        let mut s = vec![T::zero(); nbd * nbd];
        for col in 0..lay.ncols() {
            if factor_band(&lay, &mut self.lu, &mut self.piv, col, scaled)
                && (nbd == 0 || self.factor_schur(col, &mut y, &mut s, equilibrate))
            {
                continue;
            }
            if nbd == 0 {
                return false;
            }
            let Some(factor) = factor_dense_column(&lay, a, &self.rs, col, equilibrate) else {
                return false;
            };
            self.dense_columns.insert(col, factor);
        }
        self.ok = true;
        true
    }

    fn factor_schur(&mut self, col: usize, y: &mut [T], s: &mut [T], equilibrate: bool) -> bool {
        let lay = &self.layout;
        let (m, nbd) = (lay.m(), lay.border());
        // Z = A⁻¹ B, in place of B.
        for j in 0..nbd {
            for (l, yl) in y.iter_mut().enumerate() {
                *yl = self.lu[lay.b_at(col, l, j)];
            }
            band_solve(lay, &self.lu, &self.piv, col, y);
            if y.iter().any(|yl| !yl.is_finite()) {
                return false;
            }
            for (l, &yl) in y.iter().enumerate() {
                self.lu[lay.b_at(col, l, j)] = yl;
            }
        }
        // S = D − C Z.
        for j in 0..nbd {
            for i in 0..nbd {
                let mut v = self.lu[lay.d_at(col, i, j)];
                for l in 0..m {
                    v -= self.lu[lay.c_at(col, i, l)] * self.lu[lay.b_at(col, l, j)];
                }
                s[j * nbd + i] = v;
            }
        }
        let factors = &mut self.schur[col];
        s.iter().all(|v| v.is_finite()) && factor_column_dense(factors, s, equilibrate)
    }

    /// Solves `A x = b` in place (`b` in leaf order).
    pub fn solve(&self, b: &mut [T]) {
        self.solve_impl(b, false);
    }

    /// Solves `Aᵀ x = b` in place (`b` in leaf order).
    pub fn solve_t(&self, b: &mut [T]) {
        self.solve_impl(b, true);
    }

    fn solve_impl(&self, b: &mut [T], transpose: bool) {
        let b = &mut b[..self.layout.n()];
        self.solve_buffer.solve(
            b,
            !self.original.is_empty(),
            |b, transpose| {
                if transpose {
                    self.solve_t_scaled(b)
                } else {
                    self.solve_scaled(b);
                    true
                }
            },
            |b, transpose| {
                let mut original = Self::with_layout(self.layout.clone());
                if !original.factor_impl(&self.original, false) {
                    return None;
                }
                let mut result = b.to_vec();
                if transpose {
                    original.solve_t_scaled(&mut result);
                } else {
                    original.solve_scaled(&mut result);
                }
                Some(result)
            },
            &self.rs,
            transpose,
        );
    }

    fn solve_scaled(&self, b: &mut [T]) {
        debug_assert!(self.ok);
        let lay = &*self.layout;
        let (ncols, m, nbd) = (lay.ncols(), lay.m(), lay.border());
        let w = &self.lu;
        let (nb, nd) = (lay.nband(), lay.decoupled().len());
        for (k, &d) in lay.decoupled().iter().enumerate() {
            b[d] = b[d] / w[nb + k];
        }
        for (j, &(r, c)) in lay.couplings().iter().enumerate() {
            let d = w[nb + nd + j] * b[c];
            b[r] -= d;
        }
        let mut y = vec![T::zero(); m];
        let mut z = vec![T::zero(); nbd];
        for col in 0..ncols {
            if let Some(factor) = self.dense_columns.get(&col) {
                solve_dense_column(lay, col, factor, b, false);
                continue;
            }
            for (l, yl) in y.iter_mut().enumerate() {
                *yl = b[lay.dof(col, l)];
            }
            band_solve(lay, w, &self.piv, col, &mut y);
            if nbd > 0 {
                for (i, zi) in z.iter_mut().enumerate() {
                    let mut v = b[lay.border_dof(col, i)];
                    for (l, &yl) in y.iter().enumerate() {
                        v -= w[lay.c_at(col, i, l)] * yl;
                    }
                    *zi = v;
                }
                self.schur[col].solve(&mut z);
                for (l, yl) in y.iter_mut().enumerate() {
                    for (j, &zj) in z.iter().enumerate() {
                        *yl -= w[lay.b_at(col, l, j)] * zj;
                    }
                }
                for (i, &zi) in z.iter().enumerate() {
                    b[lay.border_dof(col, i)] = zi;
                }
            }
            for (l, &yl) in y.iter().enumerate() {
                b[lay.dof(col, l)] = yl;
            }
        }
    }

    fn solve_t_scaled(&self, b: &mut [T]) -> bool {
        debug_assert!(self.ok);
        let mut exact = true;
        let lay = &*self.layout;
        let (ncols, m, nbd) = (lay.ncols(), lay.m(), lay.border());
        let w = &self.lu;
        let mut y = vec![T::zero(); m];
        let mut z = vec![T::zero(); nbd];
        for col in 0..ncols {
            if let Some(factor) = self.dense_columns.get(&col) {
                exact &= solve_dense_column(lay, col, factor, b, true);
                continue;
            }
            for (l, yl) in y.iter_mut().enumerate() {
                *yl = b[lay.dof(col, l)];
            }
            if nbd > 0 {
                for (j, zj) in z.iter_mut().enumerate() {
                    let mut v = b[lay.border_dof(col, j)];
                    for (l, &yl) in y.iter().enumerate() {
                        v -= w[lay.b_at(col, l, j)] * yl;
                    }
                    *zj = v;
                }
                exact &= self.schur[col].solve_impl(&mut z, true);
                for (l, yl) in y.iter_mut().enumerate() {
                    for (i, &zi) in z.iter().enumerate() {
                        *yl -= w[lay.c_at(col, i, l)] * zi;
                    }
                }
                for (j, &zj) in z.iter().enumerate() {
                    b[lay.border_dof(col, j)] = zj;
                }
            }
            exact &= band_solve_t(lay, w, &self.piv, col, &mut y);
            for (l, &yl) in y.iter().enumerate() {
                b[lay.dof(col, l)] = yl;
            }
        }
        let (nb, nd) = (lay.nband(), lay.decoupled().len());
        for (j, &(r, c)) in lay.couplings().iter().enumerate() {
            let d = w[nb + nd + j] * b[r];
            b[c] -= d;
        }
        for (k, &d) in lay.decoupled().iter().enumerate() {
            let value = b[d] / w[nb + k];
            exact &= !lost_division(b[d], value);
            b[d] = value;
        }
        exact
    }
}

/// Visit each stored matrix entry with its row in leaf order.
fn column_row_entries(lay: &ColumnLayout, mut visit: impl FnMut(usize, usize)) {
    let (m, kl, ku, nbd) = (lay.m(), lay.kl(), lay.ku(), lay.border());
    for col in 0..lay.ncols() {
        for c in 0..m {
            for r in c.saturating_sub(ku)..(c + kl + 1).min(m) {
                visit(lay.band_at(col, r, c), lay.dof(col, r));
            }
        }
        for j in 0..nbd {
            for l in 0..m {
                visit(lay.b_at(col, l, j), lay.dof(col, l));
                visit(lay.c_at(col, j, l), lay.border_dof(col, j));
            }
            for i in 0..nbd {
                visit(lay.d_at(col, i, j), lay.border_dof(col, i));
            }
        }
    }
    let nb = lay.nband();
    for (k, &d) in lay.decoupled().iter().enumerate() {
        visit(nb + k, d);
    }
    let nd = lay.decoupled().len();
    for (j, &(row, _)) in lay.couplings().iter().enumerate() {
        visit(nb + nd + j, row);
    }
}

fn factor_band<T: Scalar>(
    lay: &ColumnLayout,
    w: &mut [T],
    pivots: &mut [usize],
    col: usize,
    scaled: bool,
) -> bool {
    let (kl, ku, m) = (lay.kl(), lay.ku(), lay.m());
    let at = |r: usize, c: usize| lay.band_at(col, r, c);
    for k in 0..m {
        let (rmax, cmax) = ((k + kl).min(m - 1), (k + kl + ku).min(m - 1));
        let mut p = k;
        let mut amax = w[at(k, k)].to_f64().abs();
        for i in k + 1..=rmax {
            let v = w[at(i, k)].to_f64().abs();
            if v > amax {
                amax = v;
                p = i;
            }
        }
        pivots[col * m + k] = p;
        if p != k {
            for j in k..=cmax {
                w.swap(at(k, j), at(p, j));
            }
        }
        let pivot = w[at(k, k)];
        if pivot == T::zero() || pivot.to_f64().is_nan() {
            return false;
        }
        let inv = T::from_f64(1.0) / pivot;
        for i in k + 1..=rmax {
            let entry = w[at(i, k)];
            let multiple = lu_multiple(entry, pivot, inv);
            if scaled && entry != T::zero() && multiple == T::zero() {
                return false;
            }
            w[at(i, k)] = multiple;
        }
        for j in k + 1..=cmax {
            let akj = w[at(k, j)];
            for i in k + 1..=rmax {
                let d = w[at(i, k)] * akj;
                w[at(i, j)] -= d;
            }
        }
    }
    let width = lay.ld() * m;
    !scaled
        || w[col * width..(col + 1) * width]
            .iter()
            .all(|v| v.is_finite())
}

fn factor_column_dense<T: Scalar>(factors: &mut DenseLu<T>, a: &[T], equilibrate: bool) -> bool {
    if equilibrate {
        factors.factor(a)
    } else {
        factors.original.clear();
        factors.factor_impl(a, false)
    }
}

fn factor_dense_column<T: Scalar>(
    lay: &ColumnLayout,
    a: &[T],
    rs: &[T],
    col: usize,
    equilibrate: bool,
) -> Option<DenseLu<T>> {
    let (m, nbd) = (lay.m(), lay.border());
    let n = m + nbd;
    let mut dense = vec![T::zero(); n * n];
    for c in 0..m {
        for r in c.saturating_sub(lay.ku())..(c + lay.kl() + 1).min(m) {
            dense[c * n + r] = a[lay.band_at(col, r, c)] * rs[lay.dof(col, r)];
        }
        for i in 0..nbd {
            dense[c * n + m + i] = a[lay.c_at(col, i, c)] * rs[lay.border_dof(col, i)];
        }
    }
    for j in 0..nbd {
        for r in 0..m {
            dense[(m + j) * n + r] = a[lay.b_at(col, r, j)] * rs[lay.dof(col, r)];
        }
        for i in 0..nbd {
            dense[(m + j) * n + m + i] = a[lay.d_at(col, i, j)] * rs[lay.border_dof(col, i)];
        }
    }
    let mut factor = DenseLu::new(n);
    (dense.iter().all(|v| v.is_finite())
        && factor_column_dense(&mut factor, &dense, equilibrate)
        && factor.lu.iter().all(|v| v.is_finite()))
    .then_some(factor)
}

fn solve_dense_column<T: Scalar>(
    lay: &ColumnLayout,
    col: usize,
    factor: &DenseLu<T>,
    b: &mut [T],
    transpose: bool,
) -> bool {
    let dofs = (0..lay.m())
        .map(|l| lay.dof(col, l))
        .chain((0..lay.border()).map(|j| lay.border_dof(col, j)));
    let mut rhs: Vec<_> = dofs.clone().map(|d| b[d]).collect();
    let exact = factor.solve_impl(&mut rhs, transpose);
    for (d, x) in dofs.zip(rhs) {
        b[d] = x;
    }
    exact
}

/// Solves column `col`'s banded `A y = y` in place with the factors `w` and
/// row interchanges `piv` (local order).
fn band_solve<T: Scalar>(lay: &ColumnLayout, w: &[T], piv: &[usize], col: usize, y: &mut [T]) {
    let (kl, ku, m) = (lay.kl(), lay.ku(), lay.m());
    let at = |r: usize, c: usize| lay.band_at(col, r, c);
    for k in 0..m {
        y.swap(k, piv[col * m + k]);
        let yk = y[k];
        for i in k + 1..=(k + kl).min(m - 1) {
            y[i] -= w[at(i, k)] * yk;
        }
    }
    for j in (0..m).rev() {
        let yj = y[j] / w[at(j, j)];
        y[j] = yj;
        for i in j.saturating_sub(kl + ku)..j {
            y[i] -= w[at(i, j)] * yj;
        }
    }
}

/// Solves column `col`'s banded `Aᵀ y = y` in place, as [`band_solve`].
fn band_solve_t<T: Scalar>(
    lay: &ColumnLayout,
    w: &[T],
    piv: &[usize],
    col: usize,
    y: &mut [T],
) -> bool {
    let (kl, ku, m) = (lay.kl(), lay.ku(), lay.m());
    let at = |r: usize, c: usize| lay.band_at(col, r, c);
    let mut exact = true;
    for j in 0..m {
        let yj = y[j] / w[at(j, j)];
        exact &= !lost_division(y[j], yj);
        y[j] = yj;
        for i in j + 1..=(j + kl + ku).min(m - 1) {
            y[i] -= w[at(j, i)] * yj;
        }
    }
    for j in (0..m).rev() {
        for i in j + 1..=(j + kl).min(m - 1) {
            let d = w[at(i, j)] * y[i];
            y[j] -= d;
        }
        y.swap(j, piv[col * m + j]);
    }
    exact
}

/// `block_lu` on `cell_block` storage (D179): `dense_lu`'s arithmetic on
/// each cell block's matrix in turn (spec/methods.md §4.2), with partial
/// pivoting unless `pivot` is false, in which case the rows are never
/// exchanged.
#[derive(Debug, Clone)]
pub struct CellBlockLu<T> {
    layout: Arc<CellBlockLayout>,
    pivot: bool,
    /// The blocks' factors, as the storage lays out the blocks.
    lu: Vec<T>,
    /// Row interchanges: row `k` of block `b` was swapped with its row
    /// `piv[start_b + k] ≥ k`.
    piv: Vec<usize>,
    /// The row scales (D194), in leaf order.
    rs: Vec<T>,
    original: Vec<T>,
    solve_buffer: SolveBuffer<T>,
    ok: bool,
}

impl<T: Scalar> CellBlockLu<T> {
    /// An empty factorization over `layout`; `pivot` is `block_lu.pivot`.
    pub fn new(layout: Arc<CellBlockLayout>, pivot: bool) -> Self {
        let piv = layout.blocks().iter().flat_map(|b| 0..b.len()).collect();
        CellBlockLu {
            lu: vec![T::zero(); layout.storage_len()],
            rs: vec![T::from_f64(1.0); layout.n()],
            original: Vec::new(),
            solve_buffer: SolveBuffer::default(),
            layout,
            pivot,
            piv,
            ok: false,
        }
    }

    /// Factors every block of `a` (`cell_block` storage). Returns `false`
    /// when a pivot of any block is zero.
    pub fn factor(&mut self, a: &[T]) -> bool {
        self.original.clear();
        if !self.factor_impl(a, true) {
            return has_row_scaling(&self.rs) && self.factor_impl(a, false);
        }
        if has_row_scaling(&self.rs) {
            self.original.extend_from_slice(a);
        }
        true
    }

    fn factor_impl(&mut self, a: &[T], equilibrate: bool) -> bool {
        assert_eq!(a.len(), self.lu.len());
        self.lu.copy_from_slice(a);
        self.ok = false;
        let lay = &self.layout;
        // Row equilibration (D194), block by block.
        self.rs.fill(T::from_f64(1.0));
        if equilibrate {
            for (b, blk) in lay.blocks().iter().enumerate() {
                let n = blk.len();
                let o = lay.offset[b];
                let m = &mut self.lu[o..o + n * n];
                for (i, &d) in blk.iter().enumerate() {
                    let mut range = RowRange::default();
                    for j in 0..n {
                        range.add(m[j * n + i]);
                    }
                    self.rs[d] = row_scale(range);
                }
                for j in 0..n {
                    for (i, &d) in blk.iter().enumerate() {
                        m[j * n + i] *= self.rs[d];
                    }
                }
            }
        }
        let scaled = has_row_scaling(&self.rs);
        for (b, blk) in lay.blocks().iter().enumerate() {
            let n = blk.len();
            let o = lay.offset[b];
            let m = &mut self.lu[o..o + n * n];
            let piv = &mut self.piv[lay.start[b]..lay.start[b] + n];
            for k in 0..n {
                let mut kp = k;
                if self.pivot {
                    // The first row i ≥ k of largest |a_ik|.
                    let mut amax = m[k * n + k].to_f64().abs();
                    for i in k + 1..n {
                        let ai = m[k * n + i].to_f64().abs();
                        if ai > amax {
                            kp = i;
                            amax = ai;
                        }
                    }
                }
                piv[k] = kp;
                if m[k * n + kp] == T::zero() {
                    return false;
                }
                if kp != k {
                    for j in 0..n {
                        m.swap(j * n + k, j * n + kp);
                    }
                }
                let pivot = m[k * n + k];
                let inv = T::from_f64(1.0) / pivot;
                for i in k + 1..n {
                    let entry = m[k * n + i];
                    let multiple = lu_multiple(entry, pivot, inv);
                    if scaled && entry != T::zero() && multiple == T::zero() {
                        return false;
                    }
                    m[k * n + i] = multiple;
                }
                for j in k + 1..n {
                    let akj = m[j * n + k];
                    for i in k + 1..n {
                        let lik = m[k * n + i];
                        m[j * n + i] -= lik * akj;
                    }
                }
            }
        }
        if has_row_scaling(&self.rs) && self.lu.iter().any(|v| !v.is_finite()) {
            return false;
        }
        self.ok = true;
        true
    }

    /// Solves `A x = b` in place, `b` in leaf order. Each block is solved
    /// where its entries of `b` lie, through the block's leaf indices, so a
    /// solve allocates nothing.
    pub fn solve(&self, b: &mut [T]) {
        self.solve_impl(b, false);
    }

    /// Solves the transposed system in place.
    pub fn solve_t(&self, b: &mut [T]) {
        self.solve_impl(b, true);
    }

    fn solve_impl(&self, b: &mut [T], transpose: bool) {
        let b = &mut b[..self.layout.n()];
        self.solve_buffer.solve(
            b,
            !self.original.is_empty(),
            |b, transpose| {
                if transpose {
                    self.solve_t_scaled(b)
                } else {
                    self.solve_scaled(b);
                    true
                }
            },
            |b, transpose| {
                let mut original = Self::new(self.layout.clone(), self.pivot);
                if !original.factor_impl(&self.original, false) {
                    return None;
                }
                let mut result = b.to_vec();
                if transpose {
                    original.solve_t_scaled(&mut result);
                } else {
                    original.solve_scaled(&mut result);
                }
                Some(result)
            },
            &self.rs,
            transpose,
        );
    }

    fn solve_scaled(&self, b: &mut [T]) {
        debug_assert!(self.ok);
        let lay = &self.layout;
        for (k, blk) in lay.blocks().iter().enumerate() {
            let n = blk.len();
            let m = &self.lu[lay.offset[k]..lay.offset[k] + n * n];
            let piv = &self.piv[lay.start[k]..lay.start[k] + n];
            for (k, &p) in piv.iter().enumerate() {
                b.swap(blk[k], blk[p]);
            }
            for j in 0..n {
                let xj = b[blk[j]];
                for i in j + 1..n {
                    b[blk[i]] -= m[j * n + i] * xj;
                }
            }
            for j in (0..n).rev() {
                let xj = b[blk[j]] / m[j * n + j];
                b[blk[j]] = xj;
                for i in 0..j {
                    b[blk[i]] -= m[j * n + i] * xj;
                }
            }
        }
    }

    /// Solves `Aᵀ x = b` in place, `b` in leaf order, as [`Self::solve`]
    /// does, allocating nothing.
    fn solve_t_scaled(&self, b: &mut [T]) -> bool {
        debug_assert!(self.ok);
        let mut exact = true;
        let lay = &self.layout;
        for (k, blk) in lay.blocks().iter().enumerate() {
            let n = blk.len();
            let m = &self.lu[lay.offset[k]..lay.offset[k] + n * n];
            let piv = &self.piv[lay.start[k]..lay.start[k] + n];
            // Uᵀ z = b: column j of Uᵀ is row j of U.
            for j in 0..n {
                let zj = b[blk[j]] / m[j * n + j];
                exact &= !lost_division(b[blk[j]], zj);
                b[blk[j]] = zj;
                for i in j + 1..n {
                    b[blk[i]] -= m[i * n + j] * zj;
                }
            }
            // Lᵀ y = z.
            for j in (0..n).rev() {
                let yj = b[blk[j]];
                for i in 0..j {
                    b[blk[i]] -= m[i * n + j] * yj;
                }
            }
            for k in (0..n).rev() {
                b.swap(blk[k], blk[piv[k]]);
            }
        }
        exact
    }
}

/// The leaf's linear solver (`linsolve`), sized for its matrix storage.
#[derive(Debug, Clone)]
pub enum LinearSolver<T> {
    Dense(DenseLu<T>),
    Block(BlockLu<T>),
    Banded(BandedLu<T>),
    /// `block_lu` on `cell_block` storage (D179).
    CellBlock(CellBlockLu<T>),
    SparseBlock(SparseBlockLu<T>),
    /// `static_block_lu` on `block_diagonal` storage (D246).
    StaticBlock(crate::static_block::StaticBlockLu<T>),
}

/// Which direct solver a leaf uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinsolveKind {
    /// `dense_lu`, with partial pivoting.
    DenseLu,
    /// `block_lu`, with `pivot`.
    BlockLu { pivot: bool },
    /// `sparse_block_lu`, with partial pivoting confined to each block.
    SparseBlockLu,
    /// `banded`, per column with partial pivoting (D131).
    Banded,
    /// `static_block_lu` (D246): each cell's block over the fixed pattern
    /// and elimination order of the leaf's operators, without pivoting.
    /// Built with its pattern ([`LinearSolver::static_block`]).
    StaticBlockLu,
}

impl<T: Scalar> LinearSolver<T> {
    /// A solver of `kind` for matrices of `structure` over a state of length `n`.
    pub fn new(kind: LinsolveKind, structure: Structure, n: usize) -> Result<Self, String> {
        match (kind, structure) {
            (LinsolveKind::DenseLu, Structure::Dense) => Ok(LinearSolver::Dense(DenseLu::new(n))),
            (LinsolveKind::BlockLu { pivot }, Structure::BlockDiagonal { ncells, n: nb }) => {
                Ok(LinearSolver::Block(BlockLu::new(ncells, nb, pivot)))
            }
            (LinsolveKind::DenseLu, Structure::BlockDiagonal { .. }) => Err(
                "dense_lu with block_diagonal matrix storage: the leaf's storage is per block"
                    .into(),
            ),
            (LinsolveKind::BlockLu { .. }, _) => Err("block_lu needs a block_diagonal leaf".into()),
            (LinsolveKind::SparseBlockLu, Structure::BlockDiagonal { .. }) => {
                Ok(LinearSolver::SparseBlock(SparseBlockLu::new()))
            }
            (LinsolveKind::SparseBlockLu, _) => Err("sparse_block_lu needs block storage".into()),
            (LinsolveKind::Banded, Structure::Column { .. }) => {
                Ok(LinearSolver::Banded(BandedLu::new(structure)))
            }
            (LinsolveKind::Banded, _) => {
                Err("banded needs column storage (operator-interface.md §4, §8.3)".into())
            }
            (LinsolveKind::DenseLu, Structure::Column { .. }) => {
                Err("dense_lu with column matrix storage: the leaf's storage is per column".into())
            }
            (LinsolveKind::StaticBlockLu, _) => {
                Err("static_block_lu needs its block pattern (LinearSolver::static_block)".into())
            }
        }
    }

    /// `static_block_lu` (D246) for `ncells` blocks of `pattern` in
    /// `block_diagonal` storage.
    pub fn static_block(
        ncells: usize,
        pattern: Arc<crate::static_block::StaticBlockPattern>,
    ) -> Self {
        LinearSolver::StaticBlock(crate::static_block::StaticBlockLu::new(ncells, pattern))
    }

    /// Allocate compatible factor storage without copying numerical factors.
    pub(crate) fn empty_like(&self) -> Self {
        match self {
            Self::Dense(lu) => Self::Dense(DenseLu::new(lu.n)),
            Self::Block(lu) => {
                let mut empty = BlockLu::new(lu.ncells, lu.n, lu.pivot);
                if let Some(pattern) = &lu.reduction {
                    empty.set_reduction(pattern.clone());
                }
                Self::Block(empty)
            }
            Self::Banded(lu) => Self::Banded(BandedLu::with_layout(lu.layout.clone())),
            Self::CellBlock(lu) => Self::CellBlock(CellBlockLu::new(lu.layout.clone(), lu.pivot)),
            Self::SparseBlock(_) => Self::SparseBlock(SparseBlockLu::new()),
            Self::StaticBlock(lu) => Self::StaticBlock(lu.empty_like()),
        }
    }

    /// The bytes of the factors, their pivots and scales, and the matrix kept
    /// for refinement.
    pub fn bytes(&self) -> usize {
        fn of<A>(v: &[A]) -> usize {
            std::mem::size_of_val(v)
        }
        fn dense<T>(lu: &DenseLu<T>) -> usize {
            of(&lu.lu) + of(&lu.rs) + of(&lu.original) + of(&lu.piv) + of(&lu.ranges)
        }
        match self {
            Self::Dense(lu) => dense(lu),
            Self::Block(lu) => {
                of(&lu.weak_matrix) + of(&lu.lu) + of(&lu.piv) + of(&lu.rs) + of(&lu.original)
            }
            Self::Banded(lu) => {
                of(&lu.lu)
                    + of(&lu.piv)
                    + of(&lu.rs)
                    + of(&lu.original)
                    + lu.schur.iter().map(dense).sum::<usize>()
                    + lu.dense_columns.values().map(dense).sum::<usize>()
            }
            Self::CellBlock(lu) => of(&lu.lu) + of(&lu.piv) + of(&lu.rs) + of(&lu.original),
            Self::SparseBlock(lu) => lu.bytes(),
            Self::StaticBlock(lu) => lu.bytes(),
        }
    }

    /// Factors `a`; `false` when it is singular.
    pub fn factor(&mut self, a: &MatrixStorage<T>) -> bool {
        match self {
            LinearSolver::Dense(lu) => lu.factor(a.data()),
            LinearSolver::Block(lu) => match a {
                MatrixStorage::SparseBlock(a) if a.reduction().is_some() => {
                    lu.factor_reduced_matrix(a)
                }
                _ => lu.factor(a.data()),
            },
            LinearSolver::Banded(lu) => lu.factor(a.data()),
            LinearSolver::CellBlock(lu) => lu.factor(a.data()),
            LinearSolver::SparseBlock(lu) => {
                let MatrixStorage::SparseBlock(a) = a else {
                    panic!("sparse_block_lu needs sparse storage");
                };
                lu.factor(a)
            }
            LinearSolver::StaticBlock(lu) => match a {
                MatrixStorage::BlockDiagonal { data, .. } => lu.factor(data),
                MatrixStorage::StaticBlock { pattern, data, .. } => {
                    assert!(Arc::ptr_eq(lu.pattern(), pattern) || lu.pattern() == pattern);
                    lu.factor_slots(data)
                }
                _ => panic!("static_block_lu needs block_diagonal storage"),
            },
        }
    }

    /// Factors σM − J, forming it directly in the static solver's factor slots.
    pub(crate) fn factor_shifted(
        &mut self,
        jac: &MatrixStorage<T>,
        w: Option<&mut MatrixStorage<T>>,
        sigma: T,
        mass: Option<&[bool]>,
    ) -> bool {
        if let (LinearSolver::StaticBlock(lu), MatrixStorage::StaticBlock { pattern, data, .. }) =
            (&mut *self, jac)
        {
            assert!(Arc::ptr_eq(lu.pattern(), pattern) || lu.pattern() == pattern);
            lu.factor_shifted(data, sigma, mass)
        } else {
            let w = w.expect("iteration matrix workspace");
            w.shifted_negation_masked(jac, sigma, mass);
            self.factor(w)
        }
    }

    /// `x = A⁻¹ b` in place.
    pub fn solve(&self, b: &mut [T]) {
        match self {
            LinearSolver::Dense(lu) => lu.solve(b),
            LinearSolver::Block(lu) => lu.solve(b),
            LinearSolver::Banded(lu) => lu.solve(b),
            LinearSolver::CellBlock(lu) => lu.solve(b),
            LinearSolver::SparseBlock(lu) => lu.solve(b),
            LinearSolver::StaticBlock(lu) => lu.solve(b),
        }
    }

    /// `x = A⁻ᵀ b` in place.
    pub fn solve_t(&self, b: &mut [T]) {
        match self {
            LinearSolver::Dense(lu) => lu.solve_t(b),
            LinearSolver::Block(lu) => lu.solve_t(b),
            LinearSolver::Banded(lu) => lu.solve_t(b),
            LinearSolver::CellBlock(lu) => lu.solve_t(b),
            LinearSolver::SparseBlock(lu) => lu.solve_t(b),
            LinearSolver::StaticBlock(lu) => lu.solve_t(b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Jacobian (6 × 6) of one level of EqWeFiC's ASTEM leaf with the
    /// mass-transfer coefficient frozen (D189), at the first linearized
    /// step, `h` = 35.6 s: particulate nitrate of sections 7 and 8 and
    /// chloride of section 8 (about 1e-11), then gaseous HCl, HNO3 and NH3
    /// (about 1e11). `W = I/h − J`. Partial pivoting on the unscaled `W`
    /// picks the gas rows' 1e17 entries as pivots for the particle columns
    /// and loses the solution: a residual of about 4e4 in units of the
    /// states' scales, against a right-hand side of 8.
    const ASTEM_H: f64 = 35.61938432419775;
    const ASTEM_J: [[f64; 6]; 6] = [
        [
            -0.043504948594975744,
            0.0,
            0.0,
            -4.097332095657873e-26,
            1.883882040953221e-26,
            5.830476610950344e-26,
        ],
        [
            0.0,
            -0.0005799325060119857,
            0.010323678719465457,
            -1.3444688696596941e-26,
            1.3352625158270894e-26,
            1.894608057426792e-26,
        ],
        [
            0.0,
            7.53674845026795e-05,
            -0.021089915436578652,
            2.7465727613909696e-26,
            -1.7352946407616464e-27,
            2.9513159436413845e-27,
        ],
        [
            0.0,
            -1730036948392662.0,
            4.841123885786668e17,
            -0.0011994909576799407,
            3.983314375788523e-08,
            -6.774653104812624e-08,
        ],
        [
            9.98642438498204e17,
            1.33121686307444e16,
            -2.369768043323153e17,
            1.2491483294050415e-06,
            -0.0009167710685150423,
            -1.7732689360594185e-06,
        ],
        [
            9.986424384982036e17,
            1.1582131682351736e16,
            2.471355842463515e17,
            -8.554908259887874e-07,
            -6.99111384137172e-07,
            -0.0017519955492881667,
        ],
    ];
    const ASTEM_F: [f64; 6] = [
        4.212418649395754e-15,
        -3.146819609047049e-15,
        -8.200739134587435e-16,
        -8759106.81600366,
        -131191973.67393093,
        21305482.176278774,
    ];
    /// `W⁻¹ f` from 50-digit arithmetic on the f64 `W`, rounded to f64.
    const ASTEM_X: [f64; 6] = [
        5.8413838693782e-14,
        -1.1737458360901347e-13,
        -1.682479845546632e-14,
        -299489308.6633241,
        -4523168434.967892,
        716196958.2939742,
    ];

    /// Row equilibration (D194): every linear solver solves the badly
    /// scaled ASTEM system to round-off, forward and transposed, where
    /// unscaled partial pivoting does not.
    #[test]
    fn row_equilibration_solves_the_badly_scaled_astem_step() {
        let sigma = 1.0 / ASTEM_H;
        let w = |i: usize, j: usize| {
            if i == j {
                sigma - ASTEM_J[i][j]
            } else {
                -ASTEM_J[i][j]
            }
        };
        // Componentwise: |r_i| <= tol (sum_j |a_ij x_j| + |b_i|).
        let check = |name: &str, x: &[f64], b: &[f64], a: &dyn Fn(usize, usize) -> f64| {
            for i in 0..6 {
                let (mut r, mut s) = (-b[i], b[i].abs());
                for j in 0..6 {
                    r += a(i, j) * x[j];
                    s += (a(i, j) * x[j]).abs();
                }
                assert!(
                    r.abs() <= 1e-13 * s,
                    "{name}: row {i} residual {r:e} of {s:e}"
                );
            }
        };
        let run = |name: &str,
                   mut jac: MatrixStorage<f64>,
                   mut lu: LinearSolver<f64>,
                   lanes: usize,
                   at: &dyn Fn(usize, usize) -> usize| {
            for i in 0..6 {
                for j in 0..6 {
                    if ASTEM_J[i][j] != 0.0 || i == j {
                        for c in 0..lanes {
                            jac.add(at(i, c), at(j, c), ASTEM_J[i][j]);
                        }
                    }
                }
            }
            let mut m = jac.clone();
            m.shifted_negation(&jac, sigma);
            assert!(lu.factor(&m), "{name}: singular");
            let n = 6 * lanes;
            let mut b = vec![0.0; n];
            for i in 0..6 {
                for c in 0..lanes {
                    b[at(i, c)] = ASTEM_F[i];
                }
            }
            let mut x = b.clone();
            lu.solve(&mut x);
            let mut xt = b.clone();
            lu.solve_t(&mut xt);
            for c in 0..lanes {
                let xc: Vec<f64> = (0..6).map(|i| x[at(i, c)]).collect();
                let xtc: Vec<f64> = (0..6).map(|i| xt[at(i, c)]).collect();
                check(name, &xc, &ASTEM_F, &w);
                check(&format!("{name}, transposed"), &xtc, &ASTEM_F, &|i, j| {
                    w(j, i)
                });
                for i in 0..6 {
                    let e = (xc[i] - ASTEM_X[i]).abs() / ASTEM_X[i].abs();
                    assert!(
                        e < 1e-12,
                        "{name}: x[{i}] = {:e}, want {:e}",
                        xc[i],
                        ASTEM_X[i]
                    );
                }
            }
        };
        let one = |i: usize, _c: usize| i;
        run(
            "dense_lu",
            MatrixStorage::zeros(Structure::Dense, 6),
            LinearSolver::new(LinsolveKind::DenseLu, Structure::Dense, 6).unwrap(),
            1,
            &one,
        );
        let block = Structure::BlockDiagonal { ncells: 2, n: 6 };
        run(
            "block_lu",
            MatrixStorage::zeros(block, 12),
            LinearSolver::new(LinsolveKind::BlockLu { pivot: true }, block, 12).unwrap(),
            2,
            &|i, c| i * 2 + c,
        );
        run(
            "sparse_block_lu",
            MatrixStorage::for_solver(
                Structure::BlockDiagonal { ncells: 1, n: 6 },
                6,
                LinsolveKind::SparseBlockLu,
            ),
            LinearSolver::new(
                LinsolveKind::SparseBlockLu,
                Structure::BlockDiagonal { ncells: 1, n: 6 },
                6,
            )
            .unwrap(),
            1,
            &one,
        );
        run(
            "sparse_block_lu, two lanes",
            MatrixStorage::for_solver(block, 12, LinsolveKind::SparseBlockLu),
            LinearSolver::new(LinsolveKind::SparseBlockLu, block, 12).unwrap(),
            2,
            &|i, c| i * 2 + c,
        );
        let cells = Arc::new(CellBlockLayout::new(6, vec![(0..6).collect()]).unwrap());
        run(
            "block_lu on cell_block storage",
            MatrixStorage::cell_block(cells.clone()),
            LinearSolver::CellBlock(CellBlockLu::new(cells, true)),
            1,
            &one,
        );
        let column = Structure::Column {
            ncols: 1,
            n: 6,
            nv: 1,
            stride: 1,
            kl: 5,
            ku: 5,
        };
        run(
            "banded",
            MatrixStorage::zeros(column, 6),
            LinearSolver::new(LinsolveKind::Banded, column, 6).unwrap(),
            1,
            &one,
        );
    }

    #[test]
    fn equilibration_retries_when_factorization_or_solves_leave_range() {
        let run = |a: [[f64; 2]; 2], rhs: [f64; 2], expected: [f64; 2], transpose: bool| {
            let dense = Structure::Dense;
            let block = Structure::BlockDiagonal { ncells: 1, n: 2 };
            let column = Structure::Column {
                ncols: 1,
                n: 2,
                nv: 1,
                stride: 1,
                kl: 1,
                ku: 1,
            };
            let cases = [
                (dense, LinsolveKind::DenseLu),
                (block, LinsolveKind::BlockLu { pivot: true }),
                (block, LinsolveKind::BlockLu { pivot: false }),
                (block, LinsolveKind::SparseBlockLu),
                (column, LinsolveKind::Banded),
            ];
            let check = |mut matrix: MatrixStorage<f64>, mut solver: LinearSolver<f64>| {
                for (i, row) in a.iter().enumerate() {
                    for (j, &entry) in row.iter().enumerate() {
                        matrix.add(i, j, entry);
                    }
                }
                assert!(solver.factor(&matrix));
                let mut b = rhs;
                if transpose {
                    solver.solve_t(&mut b);
                } else {
                    solver.solve(&mut b);
                }
                for (actual, expected) in b.into_iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() <= expected.abs() * 1e-15,
                        "got {actual:e}, expected {expected:e}"
                    );
                }
            };
            for (structure, kind) in cases {
                check(
                    MatrixStorage::for_solver(structure, 2, kind),
                    LinearSolver::new(kind, structure, 2).unwrap(),
                );
            }
            let cells = Arc::new(CellBlockLayout::new(2, vec![vec![0, 1]]).unwrap());
            check(
                MatrixStorage::cell_block(cells.clone()),
                LinearSolver::CellBlock(CellBlockLu::new(cells, true)),
            );
        };
        let p = |e| 2f64.powi(e);
        let tiny = f64::from_bits(1);
        let m = p(1022);
        // Elimination rounds the scaled Schur complement to zero.
        run([[m, 1.0 - p(-53)], [m, 1.0]], [m, m], [1.0, 0.0], false);
        // A rounded-away multiplier can corrupt a representable solution.
        run(
            [[2.0, tiny], [f64::MIN_POSITIVE, 1.0]],
            [p(100), 0.0],
            [p(99), -p(-923)],
            false,
        );
        // The extra D*b step can overflow or erase an otherwise usable RHS.
        let a = 1.5 * p(-1022) * 0.5;
        run([[a, 0.0], [0.0, 1.0]], [2.0, 0.0], [2.0 / a, 0.0], false);
        run(
            [[1.0, p(1000)], [0.0, 1.0]],
            [p(-100), 0.0],
            [p(-100), 0.0],
            false,
        );
        // U^T substitution can overflow, or round to zero, before the final D.
        run(
            [[p(1023), 1.0], [p(1023), 2.0]],
            [0.0, 4.0],
            [-4.0, 4.0],
            true,
        );
        let a = 1.5 * p(-1000);
        run(
            [[a, a], [a, -a]],
            [0.0, tiny],
            [p(-74) / 3.0, -p(-74) / 3.0],
            true,
        );
        let min = f64::MIN_POSITIVE;
        run(
            [[1.5, 1.5], [a, -a]],
            [min, min + tiny],
            [min / 1.5, -p(-74) / 3.0],
            true,
        );
    }

    /// The row scales are the powers of two that put each row's largest
    /// magnitude in `[1, 2)`, unless that would take the row's smallest
    /// nonzero magnitude below the normal range; a zero or non-finite row
    /// keeps 1, and the scale is a normal number of the element type.
    #[test]
    fn row_scales_are_powers_of_two() {
        assert_eq!(row_scale::<f64>(RowRange { max: 1.0, min: 1.0 }), 1.0);
        assert_eq!(
            row_scale::<f64>(RowRange {
                max: 1.999,
                min: 1.999
            }),
            1.0
        );
        assert_eq!(row_scale::<f64>(RowRange { max: 2.0, min: 2.0 }), 0.5);
        assert_eq!(
            row_scale::<f64>(RowRange {
                max: 9.986424384982036e17,
                min: 9.986424384982036e17
            }),
            2f64.powi(-59)
        );
        assert_eq!(
            row_scale::<f64>(RowRange {
                max: 1e-300,
                min: 1e-300
            }),
            2f64.powi(997)
        );
        assert_eq!(
            row_scale::<f64>(RowRange {
                max: 5e-324,
                min: 5e-324
            }),
            2f64.powi(1023)
        );
        assert_eq!(
            row_scale::<f64>(RowRange {
                max: f64::MAX,
                min: f64::MAX
            }),
            2f64.powi(-1022)
        );
        for m in [0.0, f64::INFINITY, f64::NAN] {
            assert_eq!(row_scale::<f64>(RowRange { max: m, min: m }), 1.0);
        }
        assert_eq!(
            row_scale::<f32>(RowRange {
                max: 1e-40,
                min: 1e-40
            }),
            2f32.powi(127)
        );
        assert_eq!(
            row_scale::<f32>(RowRange {
                max: 3.0e38,
                min: 3.0e38
            }),
            2f32.powi(-126)
        );
        // The smallest nonzero entry stays normal, and the largest finite.
        let r = RowRange {
            max: 2f64.powi(300),
            min: 2f64.powi(-780),
        };
        assert_eq!(row_scale::<f64>(r), 2f64.powi(-242));
        let r = RowRange {
            max: 2f64.powi(1023),
            min: 5e-324,
        };
        assert_eq!(row_scale::<f64>(r), 1.0);
    }

    /// `block_lu` on `cell_block` storage (D179) is `dense_lu`'s arithmetic
    /// on each block, bitwise, with and without pivoting, and agrees with
    /// `dense_lu` over the whole matrix to roundoff.
    #[test]
    fn cell_blocks_are_dense_lu_per_block() {
        let blocks = vec![vec![0, 3, 5], vec![1], vec![2, 4, 6, 7]];
        let lay = Arc::new(CellBlockLayout::new(8, blocks.clone()).unwrap());
        assert!(CellBlockLayout::new(8, vec![vec![0, 1], vec![1, 2]]).is_err());
        assert!(CellBlockLayout::new(8, vec![vec![0, 1]]).is_err());
        assert!(lay.offset(0, 1).is_err());
        let mut x = 0.37_f64;
        let mut next = || {
            x = (x * 997.0 + 0.123).fract();
            2.0 * x - 1.0
        };
        for pivot in [true, false] {
            let mut j = MatrixStorage::<f64>::cell_block(lay.clone());
            let mut dense = MatrixStorage::<f64>::zeros(Structure::Dense, 8);
            for b in &blocks {
                for &r in b {
                    for &c in b {
                        let v = next() + if r == c { 3.0 } else { 0.0 };
                        j.add(r, c, v);
                        dense.add(r, c, v);
                    }
                }
            }
            let mut w = j.clone();
            w.shifted_negation(&j, 0.7);
            let mut wd = dense.clone();
            wd.shifted_negation(&dense, 0.7);
            let mut lu = CellBlockLu::new(lay.clone(), pivot);
            assert!(lu.factor(w.data()));
            let b: Vec<f64> = (0..8).map(|_| next()).collect();
            let (mut xs, mut xt) = (b.clone(), b.clone());
            lu.solve(&mut xs);
            lu.solve_t(&mut xt);
            for blk in &blocks {
                let n = blk.len();
                let a: Vec<f64> = (0..n * n).map(|k| wd.get(blk[k % n], blk[k / n])).collect();
                let mut d = DenseLu::new(n);
                assert!(d.factor(&a));
                let (mut y, mut yt): (Vec<f64>, Vec<f64>) = (
                    blk.iter().map(|&i| b[i]).collect(),
                    blk.iter().map(|&i| b[i]).collect(),
                );
                if pivot {
                    d.solve(&mut y);
                    d.solve_t(&mut yt);
                    for (k, &i) in blk.iter().enumerate() {
                        assert_eq!(xs[i], y[k]);
                        assert_eq!(xt[i], yt[k]);
                    }
                }
            }
            let mut whole = DenseLu::new(8);
            assert!(whole.factor(wd.data()));
            let mut xd = b.clone();
            whole.solve(&mut xd);
            for (a, e) in xs.iter().zip(&xd) {
                assert!((a - e).abs() <= 1e-12 * e.abs().max(1.0), "{a} vs {e}");
            }
        }
        // A singular block makes W singular.
        let zero = MatrixStorage::<f64>::cell_block(lay.clone());
        assert!(!CellBlockLu::new(lay, true).factor(zero.data()));
    }

    #[test]
    fn reduced_blocks_solve_both_directions_and_retry_with_pivoting() {
        // Row 0 substitutes into row 2, creating its tridiagonal neighbor.
        let edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 2)];
        let n = 4;
        let lanes = 2;
        let mut matrix = vec![0.0; n * n * lanes];
        for c in 0..lanes {
            for i in 0..n {
                matrix[(i * n + i) * lanes + c] = 4.0 + c as f64;
            }
            for (k, &(i, j)) in edges.iter().enumerate() {
                matrix[(i * n + j) * lanes + c] = (k as f64 + 1.0) * 0.125;
            }
        }
        let mut solver = BlockLu::new(lanes, n, true);
        solver.set_reduction(std::sync::Arc::new(
            BlockReduction::from_pattern(n, edges).unwrap(),
        ));
        for diag in [5.0, 1e-12, 0.0, 5.0] {
            // Lane 1 needs an interchange after the pivot in row zero.
            matrix[(n + 1) * lanes + 1] = diag;
            assert!(solver.factor(&matrix));
            assert_eq!(solver.reduced, diag == 5.0);
            for transpose in [false, true] {
                let x: Vec<f64> = (1..=n * lanes).map(|i| i as f64).collect();
                let mut b = vec![0.0; n * lanes];
                for i in 0..n {
                    for j in 0..n {
                        let (r, k) = if transpose { (j, i) } else { (i, j) };
                        for c in 0..lanes {
                            b[i * lanes + c] += matrix[(r * n + k) * lanes + c] * x[j * lanes + c];
                        }
                    }
                }
                if transpose {
                    solver.solve_t(&mut b);
                } else {
                    solver.solve(&mut b);
                }
                for (got, want) in b.iter().zip(x) {
                    assert!((got - want).abs() < 1e-11);
                }
            }
        }
        assert!(
            BlockReduction::from_pattern(3, (0..3).flat_map(|i| (0..3).map(move |j| (i, j))))
                .is_none()
        );
    }

    #[test]
    fn compact_block_storage_shifts_and_refactors_like_dense_input() {
        let edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 2)];
        let (n, lanes) = (4, 2);
        let pattern = Arc::new(BlockReduction::from_pattern(n, edges).unwrap());
        let mut jac = MatrixStorage::<f64>::reduced_block(lanes, pattern.clone());
        let mut shifted = jac.clone();
        assert_eq!(jac.data().len(), (n + edges.len()) * lanes);
        assert!(pattern.positions().len() > n + edges.len());
        let mut dense_jac =
            MatrixStorage::zeros(Structure::BlockDiagonal { ncells: lanes, n }, n * lanes);
        let mut dense_shifted = dense_jac.clone();
        let mut compact_lu = BlockLu::new(lanes, n, true);
        compact_lu.set_reduction(pattern.clone());
        let mut dense_input_lu = BlockLu::new(lanes, n, true);
        dense_input_lu.set_reduction(pattern);
        let mut mass = vec![false; n * lanes];
        mass[0] = true;

        for diag in [5.0, 0.0, 5.0] {
            jac.clear();
            dense_jac.clear();
            for matrix in [&mut jac, &mut dense_jac] {
                matrix.add(0, 3 * lanes, -0.0);
                for c in 0..lanes {
                    for i in 0..n {
                        let at = i * lanes + c;
                        let d = if i == 1 && c == 1 { diag } else { 5.0 };
                        matrix.add(at, at, if mass[at] { -d } else { 8.0 - d });
                    }
                    for (k, &(i, j)) in edges.iter().enumerate() {
                        matrix.add(i * lanes + c, j * lanes + c, -(k as f64 + 1.0) / 8.0);
                    }
                }
            }
            shifted.shifted_negation_masked(&jac, 8.0, Some(&mass));
            dense_shifted.shifted_negation_masked(&dense_jac, 8.0, Some(&mass));
            for i in 0..n * lanes {
                for j in 0..n * lanes {
                    assert_eq!(
                        shifted.get(i, j).to_bits(),
                        dense_shifted.get(i, j).to_bits()
                    );
                }
            }
            let MatrixStorage::SparseBlock(matrix) = &shifted else {
                unreachable!();
            };
            assert!(compact_lu.factor_reduced_matrix(matrix));
            assert!(dense_input_lu.factor(dense_shifted.data()));
            assert_eq!(compact_lu.reduced, diag != 0.0);
            if compact_lu.reduced {
                assert_eq!(compact_lu.lu.len(), (n + edges.len() + 1) * lanes);
                assert!(compact_lu.lu.capacity() < n * n * lanes);
            } else {
                assert_eq!(compact_lu.lu.len(), n * n * lanes);
            }
            for solve in [BlockLu::solve, BlockLu::solve_t] {
                let mut x = [1.0; 8];
                let mut y = x;
                solve(&compact_lu, &mut x);
                solve(&dense_input_lu, &mut y);
                assert_eq!(x.map(f64::to_bits), y.map(f64::to_bits));
            }
        }
    }

    #[test]
    fn bordered_banded_blocks_reduce_and_match_pivoted_lu() {
        use crate::reduction::BlockReduction;
        // A column of three variables per level, coupled to the levels above
        // and below, with one column-wide unknown (the last) bordering every
        // row and column: no path order exists, but a Markowitz one does, and
        // its fill stays in the band and the border.
        let (levels, per): (usize, usize) = (12, 3);
        let n = levels * per + 1;
        let mut edges = Vec::new();
        for k in 0..levels {
            for a in 0..per {
                for l in k.saturating_sub(1)..(k + 2).min(levels) {
                    for b in 0..per {
                        edges.push((k * per + a, l * per + b));
                    }
                }
                edges.push((k * per + a, n - 1));
                edges.push((n - 1, k * per + a));
            }
        }
        let reduction = BlockReduction::from_pattern(n, edges.iter().copied()).unwrap();
        assert!(reduction.cost() * 10 < n * n * n / 3);
        let lanes = 3;
        let mut matrix = vec![0.0; n * n * lanes];
        for c in 0..lanes {
            for (k, &(i, j)) in edges.iter().enumerate() {
                // deterministic off-diagonals in [-0.5, 0.5)
                let v = ((k * 7919 + c * 104729) % 1000) as f64 / 1000.0 - 0.5;
                matrix[(i * n + j) * lanes + c] = v;
            }
            for i in 0..n {
                matrix[(i * n + i) * lanes + c] = 12.0 + c as f64;
            }
        }
        let mut reduced = BlockLu::new(lanes, n, true);
        reduced.set_reduction(std::sync::Arc::new(reduction));
        let mut dense = BlockLu::new(lanes, n, true);
        assert!(reduced.factor(&matrix));
        assert!(reduced.reduced);
        assert!(dense.factor(&matrix));
        for transpose in [false, true] {
            let b0: Vec<f64> = (0..n * lanes).map(|i| (i as f64 * 0.37).sin()).collect();
            let (mut x, mut y) = (b0.clone(), b0);
            if transpose {
                reduced.solve_t(&mut x);
                dense.solve_t(&mut y);
            } else {
                reduced.solve(&mut x);
                dense.solve(&mut y);
            }
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < 1e-13 * (1.0 + b.abs()), "{a} vs {b}");
            }
        }
        // A pivot partial pivoting would not take is kept while the factors
        // stay small (here |l u| / max|a| ~ 20) and agrees with pivoted LU ...
        let mut weak = matrix.clone();
        for c in 0..lanes {
            weak[c] = 1e-3;
        }
        assert!(reduced.factor(&weak));
        assert!(reduced.reduced);
        assert!(dense.factor(&weak));
        let b0: Vec<f64> = (0..n * lanes).map(|i| (i as f64 * 0.37).cos()).collect();
        let (mut x, mut y) = (b0.clone(), b0);
        reduced.solve(&mut x);
        dense.solve(&mut y);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-11 * (1.0 + b.abs()), "{a} vs {b}");
        }
        // ... and one whose factors would grow past GROWTH falls back to dense.
        for c in 0..lanes {
            weak[c] = 1e-9;
        }
        assert!(reduced.factor(&weak));
        assert!(!reduced.reduced);
    }

    #[test]
    fn acoustic_columns_reduce_despite_large_multipliers() {
        use crate::reduction::BlockReduction;
        // sigma I - J of a vertically implicit acoustic column: phi_k reads
        // w_k (d phi/dt = g w), w_k reads phi_k and phi_{k+1} (the vertical
        // pressure gradient). The couplings are hundreds of times sigma, so
        // partial pivoting would interchange rows, yet eliminating phi into
        // the w equations (WRF's own solve) forms small products.
        let (levels, lanes) = (40, 2);
        let n = 2 * levels + 1; // w_0..w_L, phi_0..phi_{L-1}
        let (w, ph) = (|k: usize| k, |k: usize| levels + 1 + k);
        let mut edges = Vec::new();
        for k in 0..levels {
            edges.push((ph(k), w(k)));
            edges.push((w(k), ph(k)));
            if k + 1 < levels {
                edges.push((w(k + 1), ph(k + 1)));
                edges.push((w(k + 1), ph(k)));
            }
        }
        let reduction = BlockReduction::from_pattern(n, edges.iter().copied()).unwrap();
        let mut matrix = vec![0.0; n * n * lanes];
        for c in 0..lanes {
            let sigma = 0.45 + 0.1 * c as f64;
            for i in 0..n {
                matrix[(i * n + i) * lanes + c] = sigma;
            }
            for k in 0..levels {
                // -g w_k in phi_k's row, scaled as WRF's are
                matrix[(ph(k) * n + w(k)) * lanes + c] = -310.0;
                // the pressure gradient (phi_{k} - phi_{k-1}) in w_k's row
                matrix[(w(k) * n + ph(k)) * lanes + c] = 3e-3;
                if k + 1 < levels {
                    matrix[(w(k + 1) * n + ph(k + 1)) * lanes + c] = 3e-3;
                    matrix[(w(k + 1) * n + ph(k)) * lanes + c] = -3e-3;
                }
            }
        }
        let mut reduced = BlockLu::new(lanes, n, true);
        reduced.set_reduction(std::sync::Arc::new(reduction));
        let mut dense = BlockLu::new(lanes, n, true);
        assert!(reduced.factor(&matrix));
        assert!(reduced.reduced);
        assert!(dense.factor(&matrix));
        for transpose in [false, true] {
            let b0: Vec<f64> = (0..n * lanes).map(|i| (i as f64 * 0.61).sin()).collect();
            let (mut x, mut y) = (b0.clone(), b0);
            if transpose {
                reduced.solve_t(&mut x);
                dense.solve_t(&mut y);
            } else {
                reduced.solve(&mut x);
                dense.solve(&mut y);
            }
            let scale = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < 1e-13 * scale, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn weak_reduced_pivot_retries_overflowing_substitution() {
        let pattern = Arc::new(BlockReduction::from_pattern(3, [(0, 1), (1, 0)]).unwrap());
        let mut jac = MatrixStorage::reduced_block(1, pattern.clone());
        let mut dense_jac = MatrixStorage::zeros(Structure::BlockDiagonal { ncells: 1, n: 3 }, 3);
        for (i, j, value) in [(0, 0, 0.5), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0)] {
            jac.add(i, j, value);
            dense_jac.add(i, j, value);
        }
        let mut matrix = jac.clone();
        matrix.shifted_negation(&jac, 1.0);
        let mut dense_matrix = dense_jac.clone();
        dense_matrix.shifted_negation(&dense_jac, 1.0);

        let mut solver = BlockLu::new(1, 3, true);
        solver.set_reduction(pattern);
        let mut solver = LinearSolver::Block(solver);
        assert!(solver.factor(&matrix));
        assert!(matches!(&solver, LinearSolver::Block(lu) if lu.reduced));
        let mut dense = LinearSolver::Block(BlockLu::new(1, 3, true));
        assert!(dense.factor(&dense_matrix));
        for solve in [LinearSolver::solve, LinearSolver::solve_t] {
            let mut b = [1e308, 0.0, -0.0];
            let mut expected = b;
            solve(&dense, &mut expected);
            solve(&solver, &mut b);
            assert_eq!(b, [0.0, 1e308, 0.0]);
            assert_eq!(b.map(f64::to_bits), expected.map(f64::to_bits));
        }
        let mut b = [1.0, 0.0, 1.0];
        solver.solve(&mut b);
        assert_eq!(b, [0.0, 1.0, 1.0]);
    }

    #[test]
    fn weak_float32_pivot_keeps_pivoted_precision() {
        use crate::reduction::BlockReduction;

        let mut solver = BlockLu::new(1, 3, true);
        solver.set_reduction(std::sync::Arc::new(
            BlockReduction::from_pattern(3, [(0, 1), (1, 0)]).unwrap(),
        ));

        let d = 2.0_f32.powi(-9);
        let delta = 2.0_f32.powi(-17);
        assert!(solver.factor(&[d, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]));
        assert!(!solver.reduced);
        let mut b = [1.0, 1.0 + delta, 1.0];
        solver.solve(&mut b);
        assert_eq!(b, [delta, 1.0, 1.0]);
    }

    #[test]
    fn reduced_blocks_preserve_numerical_range() {
        use crate::reduction::BlockReduction;

        let mut solver = BlockLu::new(1, 3, true);
        solver.set_reduction(std::sync::Arc::new(
            BlockReduction::from_pattern(3, [(0, 1), (1, 0)]).unwrap(),
        ));

        // Dividing the first RHS by d before back substitution would overflow.
        let d = 2.0_f64.powi(-300);
        let v = 2.0_f64.powi(700);
        assert!(solver.factor(&[d, v, 0.0, d / 2.0, v, 0.0, 0.0, 0.0, 1.0]));
        assert!(solver.reduced);
        let mut b = [2.0_f64.powi(750), 2.0_f64.powi(750), 1.0];
        solver.solve(&mut b);
        assert_eq!(b, [0.0, 2.0_f64.powi(50), 1.0]);

        // Normalizing the upper entry by the first pivot would erase the fill.
        // Unscaled, the larger lower entry called for a row interchange; with
        // the rows equilibrated (D194) the first column is [2^58, 2^57], its
        // pivot is largest in its column, and the reduction is accepted with
        // the same, exact, result.
        let d = 2.0_f64.powi(300);
        let v = 2.0_f64.powi(-780);
        let z = 2.0_f64.powi(500);
        let e = 2.0_f64.powi(-579);
        assert!(solver.factor(&[d, v, 0.0, z, e, 0.0, 0.0, 0.0, 1.0]));
        assert!(solver.reduced);
        let mut b = [-2.0_f64.powi(-680), 0.0, 1.0];
        solver.solve(&mut b);
        assert_eq!(b, [-2.0_f64.powi(-979), 2.0_f64.powi(100), 1.0]);
        let mut b = [d, v, 1.0];
        solver.solve_t(&mut b);
        assert_eq!(b, [1.0, 0.0, 1.0]);

        // A first pivot that is largest only in its row can cause overflow
        // in the transposed solve with an unscaled upper factor. The rows
        // equilibrated (D194), the first column is [1, 1] and the reduction
        // is accepted; the result is the same.
        let d = 2.0_f64.powi(-300);
        assert!(solver.factor(&[d, d, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0]));
        assert!(solver.reduced);
        let mut b = [2.0_f64.powi(750), 2.0_f64.powi(749), 1.0];
        solver.solve_t(&mut b);
        assert_eq!(b, [0.0, 2.0_f64.powi(750), 1.0]);
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    fn matvec(a: &[f64], n: usize, x: &[f64], transpose: bool) -> Vec<f64> {
        let mut y = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                let aij = a[j * n + i];
                if transpose {
                    y[j] += aij * x[i];
                } else {
                    y[i] += aij * x[j];
                }
            }
        }
        y
    }

    #[test]
    fn dense_lu_solves_and_transposes() {
        let mut r = Lcg(7);
        for n in [1usize, 2, 3, 5, 8] {
            let a: Vec<f64> = (0..n * n).map(|_| r.next()).collect();
            let x: Vec<f64> = (0..n).map(|_| r.next()).collect();
            let mut lu = DenseLu::new(n);
            assert!(lu.factor(&a));
            for tr in [false, true] {
                let mut b = matvec(&a, n, &x, tr);
                if tr {
                    lu.solve_t(&mut b);
                } else {
                    lu.solve(&mut b);
                }
                for (bi, xi) in b.iter().zip(&x) {
                    assert!(
                        (bi - xi).abs() < 1e-10,
                        "n {n} transpose {tr}: {bi} vs {xi}"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_lu_pivots_and_detects_singularity() {
        // A zero leading entry needs a row interchange.
        let a = [0.0, 1.0, 2.0, 3.0]; // [[0, 2], [1, 3]] column-major
        let mut lu = DenseLu::new(2);
        assert!(lu.factor(&a));
        let mut b = [4.0, 7.0]; // x = (1, 2)
        lu.solve(&mut b);
        assert_eq!(b, [1.0, 2.0]);
        let sing = [1.0, 2.0, 2.0, 4.0];
        assert!(!lu.factor(&sing));
        assert!(!DenseLu::<f64>::new(1).factor(&[0.0]));
    }

    /// Every lane of block_lu does dense_lu's arithmetic on its block, bit for bit.
    #[test]
    fn block_lu_matches_dense_lu_per_lane() {
        let mut r = Lcg(11);
        let (nc, n) = (5usize, 4usize);
        for pivot in [true, false] {
            let mut a = vec![0.0; nc * n * n];
            for v in a.iter_mut() {
                *v = r.next();
            }
            // Diagonally dominant without pivoting, so no zero pivots.
            if !pivot {
                for i in 0..n {
                    for c in 0..nc {
                        a[(i * n + i) * nc + c] += 4.0;
                    }
                }
            }
            let mut blu = BlockLu::new(nc, n, pivot);
            assert!(blu.factor(&a));
            let b0: Vec<f64> = (0..nc * n).map(|_| r.next()).collect();
            let (mut b, mut bt) = (b0.clone(), b0.clone());
            blu.solve(&mut b);
            blu.solve_t(&mut bt);
            for c in 0..nc {
                let mut dense = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..n {
                        dense[j * n + i] = a[(i * n + j) * nc + c];
                    }
                }
                let lane_b: Vec<f64> = (0..n).map(|i| b0[i * nc + c]).collect();
                let x_true = {
                    let mut lu = DenseLu::new(n);
                    assert!(lu.factor(&dense));
                    let (mut x, mut xt) = (lane_b.clone(), lane_b.clone());
                    lu.solve(&mut x);
                    lu.solve_t(&mut xt);
                    (x, xt)
                };
                for i in 0..n {
                    if pivot {
                        assert_eq!(b[i * nc + c].to_bits(), x_true.0[i].to_bits());
                        assert_eq!(bt[i * nc + c].to_bits(), x_true.1[i].to_bits());
                    } else {
                        assert!((b[i * nc + c] - x_true.0[i]).abs() < 1e-12);
                        assert!((bt[i * nc + c] - x_true.1[i]).abs() < 1e-12);
                    }
                }
                // And the residual.
                let ax = matvec(
                    &dense,
                    n,
                    &(0..n).map(|i| b[i * nc + c]).collect::<Vec<_>>(),
                    false,
                );
                for i in 0..n {
                    assert!((ax[i] - lane_b[i]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn block_lu_singular_lane_fails() {
        let (nc, n) = (3usize, 2usize);
        let mut a = vec![0.0; nc * n * n];
        for c in 0..nc {
            a[c] = 1.0; // (0,0)
            a[3 * nc + c] = 1.0; // (1,1)
        }
        a[3 * nc + 1] = 0.0; // lane 1 singular
        assert!(!BlockLu::<f64>::new(nc, n, true).factor(&a));
        assert!(!BlockLu::<f64>::new(nc, n, false).factor(&a));
        a[3 * nc + 1] = 2.0;
        assert!(BlockLu::<f64>::new(nc, n, false).factor(&a));
    }

    #[test]
    fn shifted_negation_forms_w() {
        let mut j = MatrixStorage::<f64>::zeros(Structure::Dense, 2);
        j.add(0, 0, 1.0);
        j.add(0, 1, 2.0);
        j.add(1, 0, 3.0);
        j.add(1, 1, 4.0);
        let mut w = j.clone();
        w.shifted_negation(&j, 10.0);
        assert_eq!(w.data(), &[9.0, -3.0, -2.0, 6.0]);
        let s = Structure::BlockDiagonal { ncells: 2, n: 2 };
        let mut jb = MatrixStorage::<f64>::zeros(s, 4);
        jb.add(0, 0, 1.0); // cell 0, (0,0)
        jb.add(3, 1, 5.0); // cell 1, (1,0)
        let mut wb = jb.clone();
        wb.shifted_negation(&jb, 2.0);
        assert_eq!(wb.get(0, 0), 1.0);
        assert_eq!(wb.get(1, 1), 2.0);
        assert_eq!(wb.get(3, 1), -5.0);
        assert_eq!(wb.get(3, 3), 2.0);
    }

    /// `banded` (D131) against `dense_lu` on the same matrix: the leaf's
    /// species-major state permuted to each column's level-major order. The
    /// factorization and the forward solve agree bitwise (methods.md §4.2),
    /// the transposed solve to roundoff.
    #[test]
    fn banded_lu_matches_dense_lu() {
        let mut r = Lcg(11);
        let mut swaps = 0;
        for &(ncols, n, nv, stride, kl, ku) in &[
            (1usize, 1usize, 7usize, 1usize, 1usize, 1usize),
            (3, 1, 6, 3, 2, 0),
            (2, 2, 5, 1, 3, 1),
            (4, 3, 4, 2, 5, 2),
            (2, 2, 6, 2, 1, 4),
        ] {
            let lay = Arc::new(ColumnLayout::uniform(ncols, n, nv, stride, kl, ku));
            let layout = Structure::Column {
                ncols,
                n,
                nv,
                stride,
                kl,
                ku,
            };
            let nn = ncols * n * nv;
            let m = n * nv;
            assert_eq!(lay.m(), m);
            let mut jb = MatrixStorage::<f64>::zeros(layout, nn);
            let mut jd = MatrixStorage::<f64>::zeros(Structure::Dense, nn);
            for col in 0..ncols {
                for a in 0..m {
                    for b in 0..m {
                        if a <= b + kl && b <= a + ku {
                            let v = r.next();
                            let (ra, cb) = (lay.dof(col, a), lay.dof(col, b));
                            assert_eq!(lay.local(ra), Some((col, a)));
                            // The one-shape formula of D131: variable i at
                            // level k is local index k·n + i.
                            assert_eq!(column_local(ncols, n, nv, stride, ra), (col, a));
                            assert_eq!(column_dof(ncols, n, nv, stride, col, a), ra);
                            jb.add(ra, cb, v);
                            jd.add(ra, cb, v);
                        }
                    }
                }
            }
            let mut wb = jb.clone();
            wb.shifted_negation(&jb, 0.3);
            let mut wd = jd.clone();
            wd.shifted_negation(&jd, 0.3);
            let mut blu = BandedLu::new(layout);
            assert!(blu.factor(wb.data()));
            swaps += blu
                .piv
                .iter()
                .enumerate()
                .filter(|(k, p)| k % m != **p)
                .count();
            let b: Vec<f64> = (0..nn).map(|_| r.next()).collect();
            for col in 0..ncols {
                // The column's matrix alone, level-major, under dense_lu.
                let mut a = vec![0.0; m * m];
                for i in 0..m {
                    for j in 0..m {
                        a[j * m + i] = wd.get(lay.dof(col, i), lay.dof(col, j));
                    }
                }
                let mut dlu = DenseLu::new(m);
                assert!(dlu.factor(&a));
                assert_eq!(&blu.piv[col * m..(col + 1) * m], &dlu.piv[..]);
                let col_b: Vec<f64> = (0..m).map(|l| b[lay.dof(col, l)]).collect();
                let mut xb = b.clone();
                blu.solve(&mut xb);
                let mut xd = col_b.clone();
                dlu.solve(&mut xd);
                for l in 0..m {
                    assert_eq!(xb[lay.dof(col, l)], xd[l], "solve");
                }
                let mut tb = b.clone();
                blu.solve_t(&mut tb);
                let mut td = col_b.clone();
                dlu.solve_t(&mut td);
                for l in 0..m {
                    let v = tb[lay.dof(col, l)];
                    assert!((v - td[l]).abs() <= 1e-12 * (1.0 + td[l].abs()), "solve_t");
                }
            }
        }
        assert!(swaps > 0, "the cases exercise pivoting");
    }

    /// Mixed shapes (D153): `th` on 4 levels and `w` on its 5 faces in 3
    /// columns (shape `[x, lev]` and `[x, lev_nodes]`, so stride 3), and a
    /// decoupled scalar `s` and a decoupled `[x, soil]` state that the
    /// columns read. Against `dense_lu` on the whole leaf, to roundoff.
    #[test]
    fn banded_lu_mixed_shapes_and_decoupled() {
        let (ncols, nl) = (3usize, 4usize);
        // Leaf order: s (1), soil (ncols·2), th (ncols·nl), w (ncols·(nl+1)).
        let s0 = 0;
        let soil = 1;
        let th = soil + ncols * 2;
        let w = th + ncols * nl;
        let n = w + ncols * (nl + 1);
        let vars = [
            ColumnVar::levels(th, nl, ncols, ncols),
            ColumnVar::levels(w, nl + 1, ncols, ncols),
        ];
        let thd = |i: usize, k: usize| th + i + ncols * k;
        let wd = |i: usize, k: usize| w + i + ncols * k;
        let mut entries = Vec::new();
        for i in 0..ncols {
            for k in 0..nl {
                entries.push((thd(i, k), thd(i, k)));
                entries.push((thd(i, k), wd(i, k)));
                entries.push((thd(i, k), wd(i, k + 1)));
                entries.push((thd(i, k), s0));
            }
            for k in 0..=nl {
                entries.push((wd(i, k), wd(i, k)));
                if k > 0 {
                    entries.push((wd(i, k), thd(i, k - 1)));
                }
                if k < nl {
                    entries.push((wd(i, k), thd(i, k)));
                }
            }
            entries.push((thd(i, 0), soil + i));
            entries.push((wd(i, 0), soil + ncols + i));
        }
        let lay = Arc::new(ColumnLayout::new(n, ncols, &vars, entries.iter().copied()).unwrap());
        assert_eq!(lay.m(), 2 * nl + 1);
        assert_eq!(lay.decoupled(), &(0..th).collect::<Vec<_>>()[..]);
        // Level-major: level k holds th_k then w_k; the top face last.
        assert_eq!(lay.local(thd(1, 2)), Some((1, 4)));
        assert_eq!(lay.local(wd(1, 2)), Some((1, 5)));
        assert_eq!(lay.local(wd(2, nl)), Some((2, 2 * nl)));
        assert_eq!(lay.local(s0), None);
        assert_eq!((lay.kl(), lay.ku()), (3, 3));
        assert_eq!(lay.couplings().len(), ncols * (nl + 2));
        // Refusals: across columns, and into a decoupled row.
        assert!(ColumnLayout::new(n, ncols, &vars, [(thd(0, 0), thd(1, 0))]).is_err());
        assert!(ColumnLayout::new(n, ncols, &vars, [(s0, thd(1, 0))]).is_err());

        let mut r = Lcg(5);
        let mut jb = MatrixStorage::<f64>::banded(lay.clone());
        let mut jd = MatrixStorage::<f64>::zeros(Structure::Dense, n);
        for &(a, b) in &entries {
            let v = r.next();
            jb.add(a, b, v);
            jd.add(a, b, v);
        }
        // A frozen-only state's diagonal may be stored (it is zero in J).
        jb.add(s0, s0, 0.0);
        for a in 0..n {
            for b in 0..n {
                assert_eq!(jb.get(a, b), jd.get(a, b), "({a}, {b})");
            }
        }
        for sigma in [0.3, 7.0] {
            let mut wb = jb.clone();
            wb.shifted_negation(&jb, sigma);
            let mut wdn = jd.clone();
            wdn.shifted_negation(&jd, sigma);
            let mut blu = BandedLu::with_layout(lay.clone());
            assert!(blu.factor(wb.data()));
            let mut dlu = DenseLu::new(n);
            assert!(dlu.factor(wdn.data()));
            let b: Vec<f64> = (0..n).map(|_| r.next()).collect();
            let (mut xb, mut xd) = (b.clone(), b.clone());
            blu.solve(&mut xb);
            dlu.solve(&mut xd);
            let (mut tb, mut td) = (b.clone(), b.clone());
            blu.solve_t(&mut tb);
            dlu.solve_t(&mut td);
            for i in 0..n {
                assert!(
                    (xb[i] - xd[i]).abs() <= 1e-12 * (1.0 + xd[i].abs()),
                    "solve {i}"
                );
                assert!(
                    (tb[i] - td[i]).abs() <= 1e-12 * (1.0 + td[i].abs()),
                    "solve_t {i}"
                );
            }
        }
        // An algebraic decoupled row (mass 0) is singular.
        let mut mask = vec![false; n];
        mask[s0] = true;
        let mut wb = jb.clone();
        wb.shifted_negation_masked(&jb, 1.0, Some(&mask));
        assert!(!BandedLu::with_layout(lay.clone()).factor(wb.data()));
    }

    /// Other axes inside a level and a bordered column (D191): `n` on
    /// `x × lev × bin`, `r` on `lev × bin × comp × x` (the horizontal axis
    /// last) and `w` on `x × lev_nodes` in the bands, the per-column scalar
    /// `Tsk` on `x` and `Ts` on `x × soil` in the border, and a decoupled
    /// `q` on `x × lev`. Against `dense_lu` on the whole leaf, to roundoff,
    /// with and without a mass mask on a border DOF.
    #[test]
    fn banded_lu_other_axes_and_border() {
        use ColumnAxis::{Horizontal as H, Other as O, Vertical as V};
        let ncols = 2;
        let vars = [
            ColumnVar {
                start: 0,
                dims: vec![(2, H)],
            },
            ColumnVar {
                start: 2,
                dims: vec![(2, H), (2, O)],
            },
            ColumnVar {
                start: 6,
                dims: vec![(2, H), (3, V), (2, O)],
            },
            ColumnVar {
                start: 24,
                dims: vec![(3, V), (2, O), (3, O), (2, H)],
            },
            ColumnVar {
                start: 60,
                dims: vec![(2, H), (4, V)],
            },
        ];
        let (q, n) = (18usize, 68usize);
        let probe = ColumnLayout::new(n, ncols, &vars, std::iter::empty()).unwrap();
        assert_eq!((probe.m(), probe.border()), (28, 3));
        assert_eq!(probe.decoupled(), &(q..q + 6).collect::<Vec<_>>()[..]);
        // Level 0 of column 0: n's two bins, r's six elements, w's face.
        assert_eq!(probe.local(12), Some((0, 1)));
        assert_eq!(probe.local(24 + 3), Some((0, 3)));
        assert_eq!(probe.local(60), Some((0, 8)));
        // Level 1 of column 1 starts with n at bin 0; the top face is last.
        assert_eq!(probe.local(6 + 1 + 2), Some((1, 9)));
        assert_eq!(probe.local(60 + 1 + 2 * 3), Some((1, 27)));
        assert_eq!(probe.border_local(1), Some((1, 0)));
        assert_eq!(probe.border_local(2 + 1 + 2), Some((1, 2)));
        assert_eq!(probe.local(1), None);
        // Entries: a band of local half-width 7, the border dense against
        // its column's band and itself, and couplings into q.
        let mut entries = Vec::new();
        for col in 0..ncols {
            let (m, b) = (probe.m(), probe.border());
            for a in 0..m {
                for c in a.saturating_sub(7)..(a + 8).min(m) {
                    entries.push((probe.dof(col, a), probe.dof(col, c)));
                }
                for j in 0..b {
                    entries.push((probe.dof(col, a), probe.border_dof(col, j)));
                    entries.push((probe.border_dof(col, j), probe.dof(col, a)));
                }
            }
            for i in 0..b {
                for j in 0..b {
                    entries.push((probe.border_dof(col, i), probe.border_dof(col, j)));
                }
                entries.push((probe.border_dof(col, i), q + col));
            }
            entries.push((probe.dof(col, 0), q + col + 2));
        }
        let lay = Arc::new(ColumnLayout::new(n, ncols, &vars, entries.iter().copied()).unwrap());
        assert_eq!((lay.kl(), lay.ku()), (7, 7));
        assert_eq!(lay.couplings().len(), ncols * 4);
        // Refusals: a border entry across columns, and a variable over other
        // horizontal positions.
        let across = (probe.border_dof(0, 0), probe.dof(1, 0));
        assert!(ColumnLayout::new(n, ncols, &vars, [across]).is_err());
        let mut bad = vars.clone();
        bad[1].dims = vec![(4, H)];
        assert!(ColumnLayout::new(n, ncols, &bad, std::iter::empty()).is_err());

        let mut r = Lcg(17);
        let mut jb = MatrixStorage::<f64>::banded(lay.clone());
        let mut jd = MatrixStorage::<f64>::zeros(Structure::Dense, n);
        for &(a, b) in &entries {
            let v = r.next();
            jb.add(a, b, v);
            jd.add(a, b, v);
        }
        for a in 0..n {
            for b in 0..n {
                assert_eq!(jb.get(a, b), jd.get(a, b), "({a}, {b})");
            }
        }
        let mut mask = vec![false; n];
        mask[lay.border_dof(1, 1)] = true;
        for (sigma, mass) in [(2.0, None), (7.0, None), (7.0, Some(&mask[..]))] {
            let mut wb = jb.clone();
            wb.shifted_negation_masked(&jb, sigma, mass);
            let mut wdn = jd.clone();
            wdn.shifted_negation_masked(&jd, sigma, mass);
            let mut blu = BandedLu::with_layout(lay.clone());
            assert!(blu.factor(wb.data()));
            let mut dlu = DenseLu::new(n);
            assert!(dlu.factor(wdn.data()));
            let b: Vec<f64> = (0..n).map(|_| r.next()).collect();
            let (mut xb, mut xd) = (b.clone(), b.clone());
            blu.solve(&mut xb);
            dlu.solve(&mut xd);
            let (mut tb, mut td) = (b.clone(), b.clone());
            blu.solve_t(&mut tb);
            dlu.solve_t(&mut td);
            for i in 0..n {
                assert!(
                    (xb[i] - xd[i]).abs() <= 1e-11 * (1.0 + xd[i].abs()),
                    "solve {i}: {} vs {}",
                    xb[i],
                    xd[i]
                );
                assert!(
                    (tb[i] - td[i]).abs() <= 1e-11 * (1.0 + td[i].abs()),
                    "solve_t {i}: {} vs {}",
                    tb[i],
                    td[i]
                );
            }
        }
    }

    /// Three variables on `x × lev` that do not couple, each tridiagonal in
    /// its own column plus a full first column (every level reads level 0,
    /// as a surface flux does). Level-major interleaving multiplies each
    /// variable's reach by the number of variables (`kl` = 3·(nv − 1)); the
    /// variable-major order keeps it at `nv − 1`, and the layout takes it.
    /// The solve agrees with `dense_lu` on the whole leaf to roundoff, and
    /// with the level-major layout's bit for bit.
    #[test]
    fn banded_layout_takes_the_variable_major_order_when_narrower() {
        let (ncols, nv, nvar) = (3usize, 6usize, 3usize);
        let n = ncols * nv * nvar;
        let vars: Vec<ColumnVar> = (0..nvar)
            .map(|i| ColumnVar::levels(i * ncols * nv, nv, ncols, ncols))
            .collect();
        // DOF of variable i, level k, column c (x fastest).
        let d = |i: usize, k: usize, c: usize| i * ncols * nv + k * ncols + c;
        let mut entries = Vec::new();
        for i in 0..nvar {
            for c in 0..ncols {
                for k in 0..nv {
                    for kk in k.saturating_sub(1)..(k + 2).min(nv) {
                        entries.push((d(i, k, c), d(i, kk, c)));
                    }
                    entries.push((d(i, k, c), d(i, 0, c)));
                }
            }
        }
        let lay = Arc::new(ColumnLayout::new(n, ncols, &vars, entries.iter().copied()).unwrap());
        assert_eq!((lay.kl(), lay.ku()), (nv - 1, 1));
        assert_eq!(lay.level_major_widths(), (nvar * (nv - 1), nvar));
        // The level-major layout of the same leaf, for the bitwise check.
        let lm = Arc::new(ColumnLayout::uniform(
            ncols,
            nvar,
            nv,
            ncols,
            nvar * (nv - 1),
            nvar,
        ));
        assert!(lay.ld() * lay.m() < lm.ld() * lm.m());

        let mut r = Lcg(23);
        let mut jb = MatrixStorage::<f64>::banded(lay.clone());
        let mut jl = MatrixStorage::<f64>::banded(lm.clone());
        let mut jd = MatrixStorage::<f64>::zeros(Structure::Dense, n);
        for &(a, b) in &entries {
            let v = r.next();
            jb.add(a, b, v);
            jl.add(a, b, v);
            jd.add(a, b, v);
        }
        for a in 0..n {
            for b in 0..n {
                assert_eq!(jb.get(a, b), jd.get(a, b), "({a}, {b})");
            }
        }
        for sigma in [2.0, 7.0] {
            let (mut wb, mut wl, mut wd) = (jb.clone(), jl.clone(), jd.clone());
            wb.shifted_negation_masked(&jb, sigma, None);
            wl.shifted_negation_masked(&jl, sigma, None);
            wd.shifted_negation_masked(&jd, sigma, None);
            let mut blu = BandedLu::with_layout(lay.clone());
            let mut llu = BandedLu::with_layout(lm.clone());
            let mut dlu = DenseLu::new(n);
            assert!(blu.factor(wb.data()));
            assert!(llu.factor(wl.data()));
            assert!(dlu.factor(wd.data()));
            let b: Vec<f64> = (0..n).map(|_| r.next()).collect();
            let (mut xb, mut xl, mut xd) = (b.clone(), b.clone(), b.clone());
            blu.solve(&mut xb);
            llu.solve(&mut xl);
            dlu.solve(&mut xd);
            let (mut tb, mut tl) = (b.clone(), b.clone());
            blu.solve_t(&mut tb);
            llu.solve_t(&mut tl);
            for i in 0..n {
                assert_eq!(xb[i].to_bits(), xl[i].to_bits(), "solve {i}");
                assert_eq!(tb[i].to_bits(), tl[i].to_bits(), "solve_t {i}");
                assert!(
                    (xb[i] - xd[i]).abs() <= 1e-11 * (1.0 + xd[i].abs()),
                    "dense {i}"
                );
            }
        }
    }

    /// A layout of `vars` in the given order, with the widths `entries`
    /// need: the orders [`ColumnLayout::new`] would not choose, for
    /// bitwise checks against the one it does.
    fn layout_in_order(
        n: usize,
        ncols: usize,
        vars: &[ColumnVar],
        entries: &[(usize, usize)],
        order: Order,
    ) -> ColumnLayout {
        let column: Vec<(&ColumnVar, usize)> = vars.iter().map(|v| (v, v.nv().unwrap())).collect();
        let m = column.iter().map(|(v, nv)| nv * v.width()).sum();
        let nmax = column.iter().map(|c| c.1).max().unwrap();
        let mut s = ColumnLayout::ordered(n, ncols, m, 0, nmax, &column, &[], order).unwrap();
        let (kl, ku, couplings) = s.widths(entries.iter().copied(), None).unwrap();
        (s.kl, s.ku, s.couplings, s.level_major) = (kl, ku, couplings, (kl, ku));
        s
    }

    /// D268: a particle state over `x × lev × comp` beside a number over
    /// `x × lev`, every element mixed on its own (tridiagonal over its
    /// levels, no entry between two elements): level-major gives
    /// `kl = ku = w + 1`, variable-major `w`, element-major 1. The layout
    /// takes element-major, and its factors and solves equal the
    /// level-major layout's bitwise (the wider band only adds exact zeros,
    /// never chosen as pivots). The Julia counterpart is
    /// column_runtime.jl's "element-major order when narrower".
    #[test]
    fn banded_layout_takes_the_element_major_order_when_narrower() {
        let (ncols, nv, w) = (2usize, 7usize, 4usize);
        let r_len = ncols * nv * w;
        let vars = [
            ColumnVar {
                start: 0,
                dims: vec![
                    (ncols, ColumnAxis::Horizontal),
                    (nv, ColumnAxis::Vertical),
                    (w, ColumnAxis::Other),
                ],
            },
            ColumnVar::levels(r_len, nv, ncols, ncols),
        ];
        let frozen = r_len + ncols * nv;
        let n = frozen + 1;
        // DOF of element e (w for the number), level k, column c.
        let d = |e: usize, k: usize, c: usize| e * ncols * nv + k * ncols + c;
        let mut entries = Vec::new();
        for e in 0..=w {
            for c in 0..ncols {
                for k in 0..nv {
                    for kk in k.saturating_sub(1)..(k + 2).min(nv) {
                        entries.push((d(e, k, c), d(e, kk, c)));
                    }
                }
            }
        }
        // A frozen DOF's couplings use leaf indices in every order.
        entries.extend([(frozen - 1, frozen), (0, frozen), (frozen - 1, frozen)]);
        let lay = Arc::new(ColumnLayout::new(n, ncols, &vars, entries.iter().copied()).unwrap());
        assert_eq!((lay.kl(), lay.ku()), (1, 1));
        assert_eq!(lay.couplings(), &[(0, frozen), (frozen - 1, frozen)]);
        assert_eq!(lay.level_major_widths(), (w + 1, w + 1));
        let vm = layout_in_order(n, ncols, &vars, &entries, Order::Variable);
        assert_eq!((vm.kl(), vm.ku()), (w, w));
        let lm = Arc::new(layout_in_order(n, ncols, &vars, &entries, Order::Level));
        assert_eq!((lm.kl(), lm.ku()), (w + 1, w + 1));

        let mut r = Lcg(31);
        let mut jb = MatrixStorage::<f64>::banded(lay.clone());
        let mut jl = MatrixStorage::<f64>::banded(lm.clone());
        for &(a, b) in &entries {
            let v = r.next();
            jb.add(a, b, v);
            jl.add(a, b, v);
        }
        for sigma in [0.5, 2.0, 7.0] {
            let (mut wb, mut wl) = (jb.clone(), jl.clone());
            wb.shifted_negation_masked(&jb, sigma, None);
            wl.shifted_negation_masked(&jl, sigma, None);
            let mut blu = BandedLu::with_layout(lay.clone());
            let mut llu = BandedLu::with_layout(lm.clone());
            assert!(blu.factor(wb.data()));
            assert!(llu.factor(wl.data()));
            let b: Vec<f64> = (0..n).map(|_| r.next()).collect();
            let (mut xb, mut xl) = (b.clone(), b.clone());
            blu.solve(&mut xb);
            llu.solve(&mut xl);
            let (mut tb, mut tl) = (b.clone(), b.clone());
            blu.solve_t(&mut tb);
            llu.solve_t(&mut tl);
            for i in 0..n {
                assert_eq!(xb[i].to_bits(), xl[i].to_bits(), "solve {i}");
                assert_eq!(tb[i].to_bits(), tl[i].to_bits(), "solve_t {i}");
            }
        }
    }

    #[test]
    fn banded_layout_keeps_level_major_when_element_major_increases_lu_work() {
        let (nv, w) = (59, 128);
        let vars = [ColumnVar {
            start: 0,
            dims: vec![(w, ColumnAxis::Other), (nv, ColumnAxis::Vertical)],
        }];
        let mut entries = Vec::new();
        for k in 0..nv {
            for e in 0..w {
                let r = k * w + e;
                if k + 1 < nv {
                    entries.push((r, r + w));
                }
                if e > 0 {
                    entries.push((r, r - 1));
                }
            }
        }
        let element = layout_in_order(nv * w, 1, &vars, &entries, Order::Element);
        assert_eq!((element.kl(), element.ku()), (nv, 1));
        let layout = ColumnLayout::new(nv * w, 1, &vars, entries).unwrap();
        assert_eq!((layout.kl(), layout.ku()), (1, w));
        assert!(element.ld() < layout.ld());
    }

    #[test]
    fn bordered_banded_lu_preserves_the_order_of_schur_sums() {
        let vars = [
            ColumnVar::levels(0, 2, 1, 1),
            ColumnVar::levels(2, 2, 1, 1),
            ColumnVar {
                start: 4,
                dims: vec![(1, ColumnAxis::Horizontal)],
            },
        ];
        let large = (1_u64 << 54) as f64;
        let entries = [
            (0, 0, 1.0),
            (1, 1, 1.0),
            (2, 2, 1.0),
            (3, 3, 1.0),
            (3, 2, 1.0),
            (0, 4, large),
            (1, 4, 1.0),
            (2, 4, -large),
            (3, 4, -large),
            (4, 0, 1.0),
            (4, 1, 1.0),
            (4, 2, 1.0),
        ];
        let layout =
            Arc::new(ColumnLayout::new(5, 1, &vars, entries.map(|(r, c, _)| (r, c))).unwrap());
        // Level-major sums `large - large + 1`. Variable-major saves two
        // storage rows but rounds `large + 1 - large` to zero.
        assert_eq!((layout.kl(), layout.ku()), (2, 0));
        let mut banded = MatrixStorage::<f64>::banded(layout.clone());
        for (r, c, value) in entries {
            banded.add(r, c, value);
        }
        let mut factors = BandedLu::with_layout(layout);
        assert!(factors.factor(banded.data()));
        let mut rhs = [0.0, 0.0, 0.0, 0.0, 1.0];
        factors.solve(&mut rhs);
        assert_eq!(rhs, [large, 1.0, -large, 0.0, -1.0]);
    }

    #[test]
    fn bordered_banded_lu_pivots_into_the_border_when_the_band_is_singular() {
        let vars = [
            ColumnVar::levels(0, 2, 2, 2),
            ColumnVar {
                start: 4,
                dims: vec![(2, ColumnAxis::Horizontal)],
            },
        ];
        // The first column needs a border pivot after eliminating its first
        // band column. The second uses the Schur complement. Both also read
        // a decoupled DOF.
        let mut entries = vec![(6, 6, 2.0), (4, 6, -12.0), (1, 6, 1.0)];
        for (dofs, block) in [
            (
                [0, 2, 4],
                [[1.0, 1.0, 2.0], [2.0, 2.0, 5.0], [3.0, 6.0, 4.0]],
            ),
            (
                [1, 3, 5],
                [[4.0, 1.0, 2.0], [1.0, 5.0, 1.0], [3.0, 2.0, 6.0]],
            ),
        ] {
            for (i, &r) in dofs.iter().enumerate() {
                for (j, &c) in dofs.iter().enumerate() {
                    entries.push((r, c, block[i][j]));
                }
            }
        }
        let layout = Arc::new(
            ColumnLayout::new(7, 2, &vars, entries.iter().map(|&(r, c, _)| (r, c))).unwrap(),
        );
        let mut banded = MatrixStorage::<f64>::banded(layout.clone());
        let mut dense = MatrixStorage::zeros(Structure::Dense, 7);
        let mut factors = BandedLu::with_layout(layout);
        let mut dense_factors = DenseLu::new(7);
        let rhs = [2.0, 7.0, -1.0, 3.0, 5.0, -2.0, 4.0];
        for shift in [0.0, 3.0] {
            banded.clear();
            dense.clear();
            for &(r, c, v) in &entries {
                let v = if r == c { v + shift } else { v };
                banded.add(r, c, v);
                dense.add(r, c, v);
            }
            assert!(factors.factor(banded.data()));
            assert!(dense_factors.factor(dense.data()));
            assert_eq!(factors.rs, dense_factors.rs);
            assert_eq!(factors.dense_columns.contains_key(&0), shift == 0.0);
            assert!(!factors.dense_columns.contains_key(&1));

            let (mut xb, mut xd) = (rhs, rhs);
            factors.solve(&mut xb);
            dense_factors.solve(&mut xd);
            assert!(xb.iter().zip(xd).all(|(&x, y)| (x - y).abs() <= 1e-12));

            let (mut xb, mut xd) = (rhs, rhs);
            factors.solve_t(&mut xb);
            dense_factors.solve_t(&mut xd);
            assert!(xb.iter().zip(xd).all(|(&x, y)| (x - y).abs() <= 1e-12));
        }
    }
}
