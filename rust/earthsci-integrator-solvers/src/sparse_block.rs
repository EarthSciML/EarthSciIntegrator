//! Sparse Jacobian storage and pivoted LU for independent leaf blocks.

use crate::linalg::{
    has_row_scaling, lost_division, row_scale, CellBlockLayout, RowRange, SolveBuffer,
};
use crate::reduction::BlockReduction;
use crate::Scalar;
use std::collections::HashMap;
use std::sync::Arc;

// Bound the total dense allocation per matrix, including when many cells
// contain independent blocks. Larger layouts use columns that store only
// assembled entries and factorization fill.
const DENSE_ENTRY_LIMIT: usize = 1 << 20;

#[derive(Debug, Clone, PartialEq)]
enum Blocks {
    Uniform(usize),
    Mixed(Arc<CellBlockLayout>),
    Reduced(usize, Arc<BlockReduction>),
}

/// Source and destination runs for one fixed contributor to a reduced Jacobian.
/// The contributor must use the same points, in the same order, on every call.
#[derive(Debug, Default)]
pub struct ReducedScatter {
    layout: Option<(usize, Arc<BlockReduction>)>,
    runs: Option<Vec<ScatterRun>>,
}

#[derive(Debug)]
struct ScatterRun {
    source: usize,
    target: usize,
    len: usize,
}

/// Access to a matrix using a validated, ordered set of scatter runs.
pub struct PreparedScatter<'a, T> {
    runs: &'a [ScatterRun],
    data: &'a mut [T],
}

impl<T> PreparedScatter<'_, T> {
    /// Visits each contiguous destination in contribution order with its starting
    /// source index. Repeated contributions to a slot are visited separately.
    pub fn for_each_run(&mut self, mut apply: impl FnMut(usize, &mut [T])) {
        for run in self.runs {
            apply(run.source, &mut self.data[run.target..run.target + run.len]);
        }
    }
}

/// Sparse storage for independent blocks, with dense storage for small
/// layouts, sparse columns for large layouts, or slots from a certified
/// pattern shared by all lanes.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseBlockMatrix<T> {
    blocks: Blocks,
    /// Uniform and mixed blocks: where each block's dense, column-major
    /// storage starts (the layout's offsets); `None` for a reduction.
    layout: Option<Arc<CellBlockLayout>>,
    /// For dense layouts, which entries are present. The diagonal is stored
    /// from the start and an entry added once stays stored after `clear`.
    stored: Vec<bool>,
    /// For large layouts, the stored rows and their offsets for each column.
    columns: Option<Vec<HashMap<usize, usize>>>,
    pub(crate) data: Vec<T>,
    /// Off-pattern entries within a reduced block become negative zero after -J.
    implicit_zero: T,
}

impl<T: Scalar> SparseBlockMatrix<T> {
    pub(crate) fn uniform(ncells: usize, n: usize) -> Self {
        // Lane `c`'s block holds the DOFs `c, c + ncells, ...`.
        let blocks = (0..ncells.min(n))
            .map(|c| (c..n).step_by(ncells).collect())
            .collect();
        let layout = CellBlockLayout::new(n, blocks).expect("uniform lanes partition the DOFs");
        Self::new(Blocks::Uniform(ncells), Arc::new(layout))
    }

    pub(crate) fn mixed(layout: Arc<CellBlockLayout>) -> Self {
        Self::new(Blocks::Mixed(Arc::clone(&layout)), layout)
    }

    pub(crate) fn reduced(ncells: usize, pattern: Arc<BlockReduction>) -> Self {
        let len = ncells * pattern.entries().len();
        Self {
            blocks: Blocks::Reduced(ncells, pattern),
            layout: None,
            stored: Vec::new(),
            columns: None,
            data: vec![T::zero(); len],
            implicit_zero: T::zero(),
        }
    }

    fn new(blocks: Blocks, layout: Arc<CellBlockLayout>) -> Self {
        let len = layout.storage_len();
        if len > DENSE_ENTRY_LIMIT {
            return Self::with_sparse_columns(blocks, layout);
        }
        let mut stored = vec![false; len];
        for d in 0..layout.n() {
            stored[layout.offset(d, d).expect("a DOF's diagonal")] = true;
        }
        Self {
            blocks,
            layout: Some(layout),
            stored,
            columns: None,
            data: vec![T::zero(); len],
            implicit_zero: T::zero(),
        }
    }

    fn with_sparse_columns(blocks: Blocks, layout: Arc<CellBlockLayout>) -> Self {
        let n = layout.n();
        Self {
            blocks,
            layout: Some(layout),
            stored: Vec::new(),
            columns: Some((0..n).map(|i| HashMap::from([(i, i)])).collect()),
            data: vec![T::zero(); n],
            implicit_zero: T::zero(),
        }
    }

    /// The number of DOFs of uniform or mixed blocks.
    fn n(&self) -> usize {
        self.layout.as_ref().map_or(0, |l| l.n())
    }

    pub(crate) fn reduction(&self) -> Option<(usize, &Arc<BlockReduction>, T)> {
        match &self.blocks {
            Blocks::Reduced(ncells, pattern) => Some((*ncells, pattern, self.implicit_zero)),
            _ => None,
        }
    }

    /// Resolve a fixed contributor's (source, row, column) points into runs
    /// over a certified reduction. A different lane count or reduction rebuilds
    /// the offsets. Uncertified layouts or points outside their pattern use the
    /// caller's indexed assembly, which preserves value-dependent zero checks.
    pub fn prepare_scatter<'a, I>(
        &'a mut self,
        cache: &'a mut ReducedScatter,
        points: impl FnOnce() -> I,
    ) -> Option<PreparedScatter<'a, T>>
    where
        I: Iterator<Item = (usize, usize, usize)>,
    {
        let (ncells, pattern, _) = self.reduction()?;
        if !cache
            .layout
            .as_ref()
            .is_some_and(|(n, p)| *n == ncells && Arc::ptr_eq(p, pattern))
        {
            let mut runs: Vec<ScatterRun> = Vec::new();
            let covered = points().all(|(source, row, col)| {
                if ncells == 0 || row % ncells != col % ncells {
                    return false;
                }
                let Some(slot) = pattern.entry_slot(row / ncells, col / ncells) else {
                    return false;
                };
                let target = slot * ncells + row % ncells;
                if let Some(last) = runs.last_mut() {
                    if source.checked_sub(last.source) == Some(last.len)
                        && target.checked_sub(last.target) == Some(last.len)
                    {
                        last.len += 1;
                        return true;
                    }
                }
                runs.push(ScatterRun {
                    source,
                    target,
                    len: 1,
                });
                true
            });
            cache.layout = Some((ncells, Arc::clone(pattern)));
            cache.runs = covered.then_some(runs);
        }
        Some(PreparedScatter {
            runs: cache.runs.as_deref()?,
            data: &mut self.data,
        })
    }

    pub(crate) fn clear(&mut self) {
        self.data.fill(T::zero());
        self.implicit_zero = T::zero();
    }

    /// The layout of uniform or mixed blocks, `None` for a reduction.
    pub fn block_layout(&self) -> Option<&Arc<CellBlockLayout>> {
        self.layout.as_ref()
    }

    /// The storage offset of each of `points` (`(entry, row, column)`, leaf
    /// indices) as `(entry, offset)`, for blocks with dense storage, so a
    /// scatter can add at them without looking each entry up again;
    /// `None` for sparse columns or a reduction, whose places
    /// [`add`](Self::add) finds. A point that crosses two blocks is refused
    /// as `add` refuses it.
    pub fn dense_offsets(&self, points: &[(usize, usize, usize)]) -> Option<Vec<(usize, usize)>> {
        if self.columns.is_some() {
            return None;
        }
        let layout = self.layout.as_ref()?;
        Some(
            points
                .iter()
                .map(|&(k, row, col)| {
                    let same_block = match &self.blocks {
                        Blocks::Uniform(ncells) => row % ncells == col % ncells,
                        Blocks::Mixed(layout) => layout.same_block(row, col),
                        Blocks::Reduced(..) => unreachable!("a reduction has no layout"),
                    };
                    assert!(
                        same_block,
                        "sparse Jacobian entry ({row}, {col}) crosses cell blocks"
                    );
                    (
                        k,
                        layout.offset(row, col).expect("an entry within its block"),
                    )
                })
                .collect(),
        )
    }

    /// Adds `value` at a storage offset [`dense_offsets`](Self::dense_offsets)
    /// gave: what [`add`](Self::add) does at that entry.
    pub fn add_at(&mut self, k: usize, value: T) {
        if !self.stored[k] {
            self.stored[k] = true;
            self.data[k] = T::zero();
        }
        self.data[k] += value;
    }

    pub(crate) fn add(&mut self, row: usize, col: usize, value: T) {
        let same_block = match &self.blocks {
            Blocks::Uniform(ncells) => row % ncells == col % ncells,
            Blocks::Mixed(layout) => layout.same_block(row, col),
            Blocks::Reduced(ncells, pattern) => {
                let lane = row % ncells;
                assert_eq!(
                    lane,
                    col % ncells,
                    "entry ({row}, {col}) crosses cell blocks"
                );
                let (i, j) = (row / ncells, col / ncells);
                if let Some(slot) = pattern.entry_slot(i, j) {
                    self.data[slot * ncells + lane] += value;
                } else {
                    assert!(
                        value == T::zero() && i < pattern.size() && j < pattern.size(),
                        "block-diagonal entry ({row}, {col}) is outside its pattern"
                    );
                }
                return;
            }
        };
        assert!(
            same_block,
            "sparse Jacobian entry ({row}, {col}) crosses cell blocks"
        );
        let k = if let Some(columns) = &mut self.columns {
            *columns[col].entry(row).or_insert_with(|| {
                let slot = self.data.len();
                self.data.push(T::zero());
                slot
            })
        } else {
            let layout = self.layout.as_ref().expect("block storage");
            let k = layout.offset(row, col).expect("an entry within its block");
            if !self.stored[k] {
                self.stored[k] = true;
                self.data[k] = T::zero();
            }
            k
        };
        self.data[k] += value;
    }

    /// Accumulate the restriction of another matrix to the independent blocks.
    pub fn add_block_entries(&mut self, entry: impl Fn(usize, usize) -> T) {
        let blocks = self.blocks.clone();
        let n = self.n();
        let mut put = |r, c| {
            let value = entry(r, c);
            if value != T::zero() {
                self.add(r, c, value);
            }
        };
        match blocks {
            Blocks::Uniform(ncells) => {
                for c in 0..n {
                    for r in (c % ncells..n).step_by(ncells) {
                        put(r, c);
                    }
                }
            }
            Blocks::Mixed(layout) => {
                for block in layout.blocks() {
                    for &c in block {
                        for &r in block {
                            put(r, c);
                        }
                    }
                }
            }
            Blocks::Reduced(ncells, pattern) => {
                let width = pattern.size();
                for (slot, &k) in pattern.entries().iter().enumerate() {
                    let (row, col) = (k / width * ncells, k % width * ncells);
                    for lane in 0..ncells {
                        self.data[slot * ncells + lane] += entry(row + lane, col + lane);
                    }
                }
            }
        }
    }

    pub(crate) fn get(&self, row: usize, col: usize) -> T {
        if let Some((ncells, pattern, zero)) = self.reduction() {
            if row % ncells != col % ncells {
                return T::zero();
            }
            return pattern
                .entry_slot(row / ncells, col / ncells)
                .map_or(zero, |slot| self.data[slot * ncells + row % ncells]);
        }
        if let Some(columns) = &self.columns {
            return columns[col].get(&row).map_or(T::zero(), |&k| self.data[k]);
        }
        let layout = self.layout.as_ref().expect("block storage");
        match layout.offset(row, col) {
            Ok(k) if self.stored[k] => self.data[k],
            _ => T::zero(),
        }
    }

    pub(crate) fn shift(&mut self, jac: &Self, sigma: T, mass: Option<&[bool]>) {
        if let (Blocks::Reduced(ncells, pattern), Blocks::Reduced(jcells, jpattern)) =
            (&self.blocks, &jac.blocks)
        {
            assert_eq!(ncells, jcells);
            assert!(Arc::ptr_eq(pattern, jpattern) || pattern == jpattern);
            self.implicit_zero = -jac.implicit_zero;
            for (dst, &src) in self.data.iter_mut().zip(&jac.data) {
                *dst = -src;
            }
            let ncells = *ncells;
            let width = pattern.size();
            for (slot, &k) in pattern.entries().iter().enumerate() {
                let row = k / width;
                if row == k % width {
                    for lane in 0..ncells {
                        if !mass.is_some_and(|m| m[row * ncells + lane]) {
                            let at = slot * ncells + lane;
                            self.data[at] = sigma - jac.data[at];
                        }
                    }
                }
            }
            return;
        }
        assert_eq!(self.blocks, jac.blocks);
        self.stored.clone_from(&jac.stored);
        self.columns.clone_from(&jac.columns);
        self.data.resize(jac.data.len(), T::zero());
        for (a, &j) in self.data.iter_mut().zip(&jac.data) {
            *a = -j;
        }
        let layout = jac.layout.as_ref().expect("block storage");
        for d in 0..layout.n() {
            if !mass.is_some_and(|m| m[d]) {
                let k = if jac.columns.is_some() {
                    d
                } else {
                    layout.offset(d, d).expect("a DOF's diagonal")
                };
                self.data[k] = sigma - jac.data[k];
            }
        }
    }
}

/// Sparse factors of `P W = L U`. Rows pivot within their original cell block.
#[derive(Debug, Clone)]
pub struct SparseBlockLu<T> {
    /// The row scales (D194), in leaf order.
    rs: Vec<T>,
    original: Option<SparseBlockMatrix<T>>,
    solve_buffer: SolveBuffer<T>,
    perm: Vec<usize>,
    diag: Vec<T>,
    lower: Vec<Vec<(usize, T)>>,
    upper: Vec<Vec<(usize, T)>>,
    /// A block's working matrix and its live entries.
    work: Vec<T>,
    live: Vec<bool>,
}

impl<T: Scalar> SparseBlockLu<T> {
    pub(crate) fn new() -> Self {
        Self {
            rs: Vec::new(),
            original: None,
            solve_buffer: SolveBuffer::default(),
            perm: Vec::new(),
            diag: Vec::new(),
            lower: Vec::new(),
            upper: Vec::new(),
            work: Vec::new(),
            live: Vec::new(),
        }
    }

    pub(crate) fn factor(&mut self, matrix: &SparseBlockMatrix<T>) -> bool {
        if !self.factor_impl(matrix, true) {
            self.original = None;
            return has_row_scaling(&self.rs) && self.factor_impl(matrix, false);
        }
        if has_row_scaling(&self.rs) {
            if let Some(original) = &mut self.original {
                original.data.clone_from(&matrix.data);
                original.stored.clone_from(&matrix.stored);
                original.columns.clone_from(&matrix.columns);
                original.layout.clone_from(&matrix.layout);
                original.blocks.clone_from(&matrix.blocks);
                original.implicit_zero = matrix.implicit_zero;
            } else {
                self.original = Some(matrix.clone());
            }
        } else {
            self.original = None;
        }
        true
    }

    fn factor_impl(&mut self, matrix: &SparseBlockMatrix<T>, equilibrate: bool) -> bool {
        assert!(
            matrix.reduction().is_none(),
            "sparse_block_lu needs assembled blocks"
        );
        let layout = matrix.layout.as_ref().expect("block storage");
        let n = layout.n();
        // Row equilibration (D194, crate::linalg), over the stored entries.
        self.rs.clear();
        self.rs.resize(n, T::from_f64(1.0));
        if equilibrate {
            let mut amax = vec![RowRange::default(); n];
            if let Some(columns) = &matrix.columns {
                for col in columns {
                    for (&r, &k) in col {
                        amax[r].add(matrix.data[k]);
                    }
                }
            } else {
                for (blk, dofs) in layout.blocks().iter().enumerate() {
                    let (m, base) = (dofs.len(), layout.block_offset(blk));
                    for j in 0..m {
                        for (i, &r) in dofs.iter().enumerate() {
                            let k = base + j * m + i;
                            if matrix.stored[k] {
                                amax[r].add(matrix.data[k]);
                            }
                        }
                    }
                }
            }
            for (r, range) in self.rs.iter_mut().zip(amax) {
                *r = row_scale(range);
            }
        }
        let scaled = has_row_scaling(&self.rs);
        self.perm.clear();
        self.perm.extend(0..n);
        self.diag.resize(n, T::zero());
        self.lower.resize_with(n, Vec::new);
        self.upper.resize_with(n, Vec::new);
        if let Some(columns) = &matrix.columns {
            return self.factor_sparse_columns(columns, &matrix.data, scaled);
        }
        // Each block is eliminated in a dense workspace that records which
        // entries a sparse elimination would hold: the stored entries, then
        // the fill. Only those are pivot candidates and updated, in the same
        // order, so the factors are those of the sparse elimination over the
        // whole leaf, whose steps in one block never touch another.
        for (blk, dofs) in layout.blocks().iter().enumerate() {
            let (m, base) = (dofs.len(), layout.block_offset(blk));
            let (work, live) = (&mut self.work, &mut self.live);
            work.clear();
            live.clear();
            work.extend((0..m * m).map(|k| matrix.data[base + k] * self.rs[dofs[k % m]]));
            live.extend_from_slice(&matrix.stored[base..base + m * m]);
            // The block's rows by position, and each row's position.
            let mut perm: Vec<usize> = (0..m).collect();
            let mut position = perm.clone();
            let mut upper: Vec<(usize, T)> = Vec::new();
            for k in 0..m {
                // Column k holds only rows not yet pivoted.
                let col = k * m;
                let (mut pivot, mut best) = (perm[k], 0.0);
                for i in 0..m {
                    if !live[col + i] {
                        continue;
                    }
                    let magnitude = work[col + i].to_f64().abs();
                    if !magnitude.is_finite() {
                        return false;
                    }
                    if magnitude > best || (magnitude == best && position[i] < position[pivot]) {
                        (pivot, best) = (i, magnitude);
                    }
                }
                if best == 0.0 {
                    return false;
                }
                let displaced = perm[k];
                perm.swap(k, position[pivot]);
                position.swap(pivot, displaced);
                let diagonal = work[col + pivot];
                live[col + pivot] = false;
                self.diag[dofs[k]] = diagonal;
                let inverse = T::from_f64(1.0) / diagonal;
                let use_inverse = inverse.is_finite();
                // The pivot row leaves the trailing columns.
                upper.clear();
                for j in k + 1..m {
                    if live[j * m + pivot] {
                        live[j * m + pivot] = false;
                        upper.push((j, work[j * m + pivot]));
                    }
                }
                let lower = &mut self.lower[dofs[k]];
                lower.clear();
                for i in 0..m {
                    if !live[col + i] {
                        continue;
                    }
                    live[col + i] = false;
                    let value = work[col + i];
                    let multiple = if use_inverse {
                        value * inverse
                    } else {
                        value / diagonal
                    };
                    if scaled && value != T::zero() && multiple == T::zero() {
                        return false;
                    }
                    lower.push((i, multiple));
                    for &(j, entry) in &upper {
                        let at = j * m + i;
                        if !live[at] {
                            live[at] = true;
                            work[at] = T::zero();
                        }
                        work[at] -= multiple * entry;
                    }
                }
                let row = &mut self.upper[dofs[k]];
                row.clear();
                row.extend(upper.iter().map(|&(j, u)| (dofs[j], u)));
            }
            // Triangular solves work in the final pivoted row order.
            for (k, &d) in dofs.iter().enumerate() {
                self.perm[d] = dofs[perm[k]];
                let col = &mut self.lower[d];
                for (i, _) in col.iter_mut() {
                    *i = dofs[position[*i]];
                }
                col.sort_unstable_by_key(|&(i, _)| i);
            }
        }
        true
    }

    /// Factor the assembled entries, adding storage only when fill occurs.
    fn factor_sparse_columns(
        &mut self,
        entries: &[HashMap<usize, usize>],
        data: &[T],
        scaled: bool,
    ) -> bool {
        let mut columns: Vec<HashMap<usize, T>> = entries
            .iter()
            .map(|col| {
                col.iter()
                    .map(|(&r, &i)| (r, data[i] * self.rs[r]))
                    .collect()
            })
            .collect();
        let mut row_columns = vec![Vec::new(); entries.len()];
        for (j, col) in columns.iter().enumerate() {
            for &i in col.keys() {
                row_columns[i].push(j);
            }
        }
        let mut position = self.perm.clone();
        for k in 0..entries.len() {
            // Remove the pivot row from all trailing columns, so only rows
            // still eligible for pivoting remain in the next column.
            let mut col = std::mem::take(&mut columns[k]);
            let (mut pivot, mut best) = (self.perm[k], 0.0);
            for (&i, &value) in &col {
                let magnitude = value.to_f64().abs();
                if !magnitude.is_finite() {
                    return false;
                }
                if magnitude > best || (magnitude == best && position[i] < position[pivot]) {
                    (pivot, best) = (i, magnitude);
                }
            }
            if best == 0.0 {
                return false;
            }
            let displaced = self.perm[k];
            self.perm.swap(k, position[pivot]);
            position.swap(pivot, displaced);
            let diagonal = col.remove(&pivot).expect("nonzero pivot");
            self.diag[k] = diagonal;
            let inverse = T::from_f64(1.0) / diagonal;
            let use_inverse = inverse.is_finite();

            let upper = &mut self.upper[k];
            upper.clear();
            for &j in &row_columns[pivot] {
                if j > k {
                    upper.push((j, columns[j].remove(&pivot).expect("row entry")));
                }
            }
            upper.sort_unstable_by_key(|&(j, _)| j);

            let lower = &mut self.lower[k];
            lower.clear();
            for (i, value) in col {
                let multiple = if use_inverse {
                    value * inverse
                } else {
                    value / diagonal
                };
                if scaled && value != T::zero() && multiple == T::zero() {
                    return false;
                }
                lower.push((i, multiple));
                for &(j, entry) in upper.iter() {
                    let a = columns[j].entry(i).or_insert_with(|| {
                        row_columns[i].push(j);
                        T::zero()
                    });
                    *a -= multiple * entry;
                }
            }
        }
        for col in &mut self.lower {
            for (i, _) in col.iter_mut() {
                *i = position[*i];
            }
            col.sort_unstable_by_key(|&(i, _)| i);
        }
        true
    }

    pub(crate) fn solve(&self, b: &mut [T]) {
        self.solve_impl(b, false);
    }

    pub(crate) fn solve_t(&self, b: &mut [T]) {
        self.solve_impl(b, true);
    }

    fn solve_impl(&self, b: &mut [T], transpose: bool) {
        self.solve_buffer.solve(
            b,
            self.original.is_some(),
            |b, transpose| {
                if transpose {
                    self.solve_t_scaled(b)
                } else {
                    self.solve_scaled(b);
                    true
                }
            },
            |b, transpose| {
                let mut original = Self::new();
                if !original.factor_impl(self.original.as_ref().unwrap(), false) {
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
        let mut x: Vec<T> = self.perm.iter().map(|&i| b[i]).collect();
        for (k, col) in self.lower.iter().enumerate() {
            let y = x[k];
            for &(i, l) in col {
                x[i] -= l * y;
            }
        }
        for (k, row) in self.upper.iter().enumerate().rev() {
            let mut y = x[k];
            for &(j, u) in row.iter().rev() {
                y -= u * x[j];
            }
            x[k] = y / self.diag[k];
        }
        b.copy_from_slice(&x);
    }

    fn solve_t_scaled(&self, b: &mut [T]) -> bool {
        let mut exact = true;
        for (k, row) in self.upper.iter().enumerate() {
            let result = b[k] / self.diag[k];
            exact &= !lost_division(b[k], result);
            b[k] = result;
            let y = b[k];
            for &(j, u) in row {
                b[j] -= u * y;
            }
        }
        for (k, col) in self.lower.iter().enumerate().rev() {
            let mut y = b[k];
            for &(i, l) in col.iter().rev() {
                y -= l * b[i];
            }
            b[k] = y;
        }
        let x = b.to_vec();
        for (&i, &value) in self.perm.iter().zip(&x) {
            b[i] = value;
        }
        exact
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{LinearSolver, MatrixStorage, Structure};

    #[test]
    fn reduced_scatter_retains_addition_order_and_rebinds_layout() {
        fn check<T: Scalar>() {
            // Three adjacent lanes, then a duplicate and a discontinuous source.
            let points = [
                (1, 0, 0),
                (2, 1, 1),
                (3, 2, 2),
                (5, 0, 0),
                (0, 0, 0),
                (6, 3, 0),
            ];
            let mut cache = ReducedScatter::default();
            let pattern = Arc::new(BlockReduction::from_pattern(3, [(1, 0), (2, 0)]).unwrap());
            for (lanes, layout) in [
                (3, Arc::clone(&pattern)), // fresh
                (3, Arc::clone(&pattern)), // same layout on a different matrix
                (1, Arc::clone(&pattern)), // different lane count; row 3 is outside
                (
                    3,
                    Arc::new(BlockReduction::from_pattern(3, [(1, 0), (0, 1)]).unwrap()),
                ),
            ] {
                let mut expected = SparseBlockMatrix::<T>::reduced(lanes, Arc::clone(&layout));
                let mut actual = expected.clone();
                let build = cache
                    .layout
                    .as_ref()
                    .is_none_or(|(n, p)| *n != lanes || !Arc::ptr_eq(&layout, p));
                let mut called = false;
                let prepared = actual.prepare_scatter(&mut cache, || {
                    called = true;
                    points.into_iter()
                });
                assert_eq!(called, build);
                if lanes == 1 {
                    assert!(prepared.is_none());
                    assert!(actual
                        .prepare_scatter(&mut cache, unreachable_points)
                        .is_none());
                    continue;
                }
                let mut prepared = prepared.unwrap();
                let v = [3.0, 1e30, -0.0, 0.5, 0.0, -1e30, 9.0];
                let mut lengths = Vec::new();
                prepared.for_each_run(|src, dst| {
                    lengths.push(dst.len());
                    for (d, &x) in dst.iter_mut().zip(&v[src..]) {
                        *d += T::from_f64(x);
                    }
                });
                assert_eq!(lengths, [3, 1, 1, 1]);
                for (k, r, c) in points {
                    expected.add(r, c, T::from_f64(v[k]));
                }
                for (&a, &b) in actual.data.iter().zip(&expected.data) {
                    assert_eq!(a.to_f64().to_bits(), b.to_f64().to_bits());
                }
                assert_eq!(actual.get(0, 0).to_f64(), 3.0);
            }
        }
        fn unreachable_points() -> std::iter::Empty<(usize, usize, usize)> {
            panic!("the same layout must reuse its offsets or indexed fallback");
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn dense_offsets_add_what_add_adds() {
        fn check<T: Scalar>() {
            // Two mixed blocks; a repeated entry, an off-diagonal entry
            // stored only by the scatter, and a value of negative zero.
            let layout =
                Arc::new(CellBlockLayout::new(5, vec![vec![0, 2, 4], vec![1, 3]]).unwrap());
            let points = [
                (0, 0, 0),
                (1, 2, 0),
                (2, 4, 2),
                (3, 2, 0),
                (4, 3, 1),
                (5, 1, 3),
            ];
            let v = [3.0, -0.0, 0.5, 1e30, -2.0, 7.0];
            let mut expected = SparseBlockMatrix::<T>::mixed(Arc::clone(&layout));
            let mut actual = expected.clone();
            let offsets = actual.dense_offsets(&points).unwrap();
            for _ in 0..2 {
                expected.clear();
                actual.clear();
                for &(k, r, c) in &points {
                    expected.add(r, c, T::from_f64(v[k]));
                }
                for &(k, at) in &offsets {
                    actual.add_at(at, T::from_f64(v[k]));
                }
                assert_eq!(actual.stored, expected.stored);
                for (&a, &b) in actual.data.iter().zip(&expected.data) {
                    assert_eq!(a.to_f64().to_bits(), b.to_f64().to_bits());
                }
            }
            // A reduction has no offsets of its own.
            let pattern = Arc::new(BlockReduction::from_pattern(3, [(1, 0)]).unwrap());
            assert!(SparseBlockMatrix::<T>::reduced(2, pattern)
                .dense_offsets(&points)
                .is_none());
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    #[should_panic(expected = "crosses cell blocks")]
    fn dense_offsets_refuse_an_entry_between_blocks() {
        let layout = Arc::new(CellBlockLayout::new(4, vec![vec![0, 2], vec![1, 3]]).unwrap());
        SparseBlockMatrix::<f64>::mixed(layout).dense_offsets(&[(0, 0, 1)]);
    }

    #[test]
    fn unsupported_sparse_scatter_keeps_indexed_validation() {
        let pattern = Arc::new(BlockReduction::from_pattern(3, [(1, 0)]).unwrap());
        for point in [(0, 1, 0), (0, 0, 4), (0, 8, 8)] {
            let mut cache = ReducedScatter::default();
            let mut m = SparseBlockMatrix::<f64>::reduced(2, Arc::clone(&pattern));
            assert!(m
                .prepare_scatter(&mut cache, || std::iter::once(point))
                .is_none());
        }
        let mut cache = ReducedScatter::default();
        let mut uncertified = SparseBlockMatrix::<f32>::uniform(2, 6);
        assert!(uncertified
            .prepare_scatter(&mut cache, panic_points)
            .is_none());
        fn panic_points() -> std::iter::Empty<(usize, usize, usize)> {
            panic!("no fixed layout")
        }
    }

    #[test]
    fn subnormal_pivot_keeps_elimination_finite() {
        fn check<T: Scalar>(s: T) {
            let one = T::from_f64(1.0);
            let mut matrix = SparseBlockMatrix::uniform(1, 2);
            matrix.add(0, 0, s + s);
            matrix.add(1, 0, s);
            matrix.add(1, 1, one);

            let mut lu = SparseBlockLu::new();
            assert!(lu.factor(&matrix));
            let mut x = [s + s, one];
            let mut xt = x;
            lu.solve(&mut x);
            lu.solve_t(&mut xt);
            assert_eq!(x, [one, one]);
            assert_eq!(xt, [T::from_f64(0.5), one]);
        }

        check(1e-310_f64);
        check(1e-40_f32);
    }

    #[test]
    fn sparse_pivot_fill_mass_and_transpose() {
        let layout = Arc::new(CellBlockLayout::new(5, vec![vec![0, 2, 4], vec![1, 3]]).unwrap());
        let mut jac = MatrixStorage::sparse_cell_block(layout);
        let mut dense = MatrixStorage::zeros(Structure::Dense, 5);
        for (i, j, value) in [
            (2, 0, 2.0),
            (2, 4, -3.0),
            (4, 0, 1.0),
            (4, 2, -1.0),
            (0, 2, 2.0),
            (0, 4, 1.0),
            (1, 3, 0.5),
        ] {
            jac.add(i, j, value);
            dense.add(i, j, value);
        }
        // Two dense blocks, 3 × 3 and 2 × 2.
        assert_eq!(jac.data().len(), 13);
        let mut w = jac.clone();
        let mass = [true, false, false, false, false];
        w.shifted_negation_masked(&jac, 0.5, Some(&mass));
        let mut wd = dense.clone();
        wd.shifted_negation_masked(&dense, 0.5, Some(&mass));
        let mut lu = LinearSolver::SparseBlock(SparseBlockLu::new());
        assert!(lu.factor(&w));
        let b = [5.0, 4.0, 3.0, 2.0, 1.0];
        let mut x = b;
        let mut xt = b;
        lu.solve(&mut x);
        lu.solve_t(&mut xt);
        for (i, &rhs) in b.iter().enumerate() {
            let y: f64 = (0..5).map(|j| wd.get(i, j) * x[j]).sum();
            let yt: f64 = (0..5).map(|j| wd.get(j, i) * xt[j]).sum();
            assert!((y - rhs).abs() < 1e-12);
            assert!((yt - rhs).abs() < 1e-12);
        }
        jac.clear();
        w.shifted_negation(&jac, 0.0);
        assert!(!lu.factor(&w));
        w.shifted_negation(&jac, 1.0);
        assert!(lu.factor(&w));
        let mut identity = b;
        lu.solve(&mut identity);
        assert_eq!(identity, b);
    }

    #[test]
    fn large_sparse_block_does_not_allocate_dense_storage() {
        let n = 10_000;
        let mut matrix = SparseBlockMatrix::<f64>::uniform(1, n);
        for i in 0..n - 1 {
            matrix.add(i + 1, i, -2.0);
        }
        let mut w = matrix.clone();
        w.shift(&matrix, 2.0, None);
        assert_eq!(w.data.len(), 2 * n - 1);
        let mut lu = SparseBlockLu::new();
        assert!(lu.factor(&w));
        assert!(lu.work.is_empty());
        let mut rhs = vec![4.0; n];
        rhs[0] = 2.0;
        lu.solve(&mut rhs);
        assert!(rhs.iter().all(|&x| x == 1.0));
        rhs.fill(4.0);
        rhs[n - 1] = 2.0;
        lu.solve_t(&mut rhs);
        assert!(rhs.iter().all(|&x| x == 1.0));
    }

    #[test]
    fn blocked_elimination_is_the_hashed_one_bit_for_bit() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for trial in 0..200 {
            let n = 3 + (next() % 30) as usize;
            let nblocks = 1 + (next() % 4) as usize;
            // Interleaved blocks of mixed sizes.
            let mut blocks = vec![Vec::new(); nblocks];
            for d in 0..n {
                blocks[(next() % nblocks as u64) as usize].push(d);
            }
            blocks.retain(|b| !b.is_empty());
            let layout = Arc::new(CellBlockLayout::new(n, blocks.clone()).unwrap());
            let mut matrix = SparseBlockMatrix::<f64>::mixed(Arc::clone(&layout));
            let mut sparse =
                SparseBlockMatrix::with_sparse_columns(Blocks::Mixed(Arc::clone(&layout)), layout);
            for b in &blocks {
                for &r in b {
                    for &c in b {
                        if next() % 3 == 0 {
                            // Values of several magnitudes, some ties and zeros.
                            let v = match next() % 5 {
                                0 => 0.0,
                                1 => 1.0,
                                2 => -1.0,
                                _ => (next() % 2001) as f64 / 7.0 - 140.0,
                            } * 10f64.powi((next() % 9) as i32 - 4);
                            matrix.add(r, c, v);
                            sparse.add(r, c, v);
                        }
                    }
                }
            }
            let mut lu = SparseBlockLu::new();
            let mut reference = SparseBlockLu::new();
            let ok = lu.factor(&matrix);
            assert_eq!(ok, reference.factor(&sparse), "trial {trial}");
            if !ok {
                continue;
            }
            let bits = |v: &[(usize, f64)]| -> Vec<(usize, u64)> {
                v.iter().map(|&(i, x)| (i, x.to_bits())).collect()
            };
            assert_eq!(lu.perm, reference.perm, "trial {trial}");
            for k in 0..n {
                assert_eq!(
                    lu.diag[k].to_bits(),
                    reference.diag[k].to_bits(),
                    "trial {trial}"
                );
                assert_eq!(
                    bits(&lu.lower[k]),
                    bits(&reference.lower[k]),
                    "trial {trial}"
                );
                assert_eq!(
                    bits(&lu.upper[k]),
                    bits(&reference.upper[k]),
                    "trial {trial}"
                );
            }
        }
    }
}
