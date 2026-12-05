//! Sparse Jacobian storage and pivoted LU for independent leaf blocks.

use crate::linalg::{
    has_row_scaling, lost_division, row_scale, CellBlockLayout, RowRange, SolveBuffer,
};
use crate::reduction::BlockReduction;
use crate::Scalar;
use std::collections::HashMap;
use std::sync::Arc;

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

/// Sparse storage for independent blocks, assembled by column or in slots
/// from a certified pattern shared by all lanes.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseBlockMatrix<T> {
    blocks: Blocks,
    columns: Vec<HashMap<usize, usize>>,
    pub(crate) data: Vec<T>,
    /// Off-pattern entries within a reduced block become negative zero after -J.
    implicit_zero: T,
}

impl<T: Scalar> SparseBlockMatrix<T> {
    pub(crate) fn uniform(ncells: usize, n: usize) -> Self {
        Self::new(Blocks::Uniform(ncells), ncells * n)
    }

    pub(crate) fn mixed(layout: Arc<CellBlockLayout>) -> Self {
        let n = layout.n();
        Self::new(Blocks::Mixed(layout), n)
    }

    pub(crate) fn reduced(ncells: usize, pattern: Arc<BlockReduction>) -> Self {
        let len = ncells * pattern.entries().len();
        Self {
            blocks: Blocks::Reduced(ncells, pattern),
            columns: Vec::new(),
            data: vec![T::zero(); len],
            implicit_zero: T::zero(),
        }
    }

    fn new(blocks: Blocks, n: usize) -> Self {
        Self {
            blocks,
            columns: (0..n).map(|i| HashMap::from([(i, i)])).collect(),
            data: vec![T::zero(); n],
            implicit_zero: T::zero(),
        }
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
        let slot = *self.columns[col].entry(row).or_insert_with(|| {
            self.data.push(T::zero());
            self.data.len() - 1
        });
        self.data[slot] += value;
    }

    /// Accumulate the restriction of another matrix to the independent blocks.
    pub fn add_block_entries(&mut self, entry: impl Fn(usize, usize) -> T) {
        let blocks = self.blocks.clone();
        let n = self.columns.len();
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
        self.columns[col]
            .get(&row)
            .map_or(T::zero(), |&i| self.data[i])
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
        self.columns.clone_from(&jac.columns);
        self.data.resize(jac.data.len(), T::zero());
        for (i, (a, &j)) in self.data.iter_mut().zip(&jac.data).enumerate() {
            *a = if i < jac.columns.len() && !mass.is_some_and(|m| m[i]) {
                sigma - j
            } else {
                -j
            };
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
                original.columns.clone_from(&matrix.columns);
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
            "sparse_block_lu needs assembled columns"
        );
        let n = matrix.columns.len();
        // Row equilibration (D194, crate::linalg).
        self.rs.clear();
        self.rs.resize(n, T::from_f64(1.0));
        if equilibrate {
            let mut amax = vec![RowRange::default(); n];
            for col in &matrix.columns {
                for (&r, &i) in col {
                    amax[r].add(matrix.data[i]);
                }
            }
            for (r, range) in self.rs.iter_mut().zip(amax) {
                *r = row_scale(range);
            }
        }
        let rs = &self.rs;
        let scaled = has_row_scaling(rs);
        let mut columns: Vec<HashMap<usize, T>> = matrix
            .columns
            .iter()
            .map(|col| {
                col.iter()
                    .map(|(&r, &i)| (r, matrix.data[i] * rs[r]))
                    .collect()
            })
            .collect();
        let mut row_columns = vec![Vec::new(); n];
        for (j, col) in columns.iter().enumerate() {
            for &i in col.keys() {
                row_columns[i].push(j);
            }
        }
        self.perm.clear();
        self.perm.extend(0..n);
        let mut position = self.perm.clone();
        self.diag.resize(n, T::zero());
        self.lower.resize_with(n, Vec::new);
        self.upper.resize_with(n, Vec::new);

        for k in 0..n {
            // Active columns use physical row indices. Remove each pivot row
            // from the trailing columns so the next search sees only live rows.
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

        // Triangular solves work in the final pivoted row order.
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
                        .prepare_scatter(&mut cache, || unreachable_points())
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
            .prepare_scatter(&mut cache, || panic_points())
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
        assert_eq!(jac.data().len(), 12);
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
}
