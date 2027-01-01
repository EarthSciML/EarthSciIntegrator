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

type ColumnSlots = Vec<HashMap<usize, usize>>;

/// Sparse storage for independent blocks, with dense storage for small
/// layouts, sparse columns for large layouts, or slots from a certified
/// pattern shared by all lanes.
#[derive(Debug, PartialEq)]
pub struct SparseBlockMatrix<T> {
    blocks: Blocks,
    /// Uniform and mixed blocks: where each block's dense, column-major
    /// storage starts (the layout's offsets); `None` for a reduction.
    layout: Option<Arc<CellBlockLayout>>,
    /// For dense layouts, which entries are present. The diagonal is stored
    /// from the start and an entry added once stays stored after `clear`.
    stored: Vec<bool>,
    /// For large layouts, the stored rows and their offsets for each column.
    columns: Option<Arc<ColumnSlots>>,
    pub(crate) data: Vec<T>,
    /// Off-pattern entries within a reduced block become negative zero after -J.
    implicit_zero: T,
}

impl<T: Clone> Clone for SparseBlockMatrix<T> {
    fn clone(&self) -> Self {
        Self {
            blocks: self.blocks.clone(),
            layout: self.layout.clone(),
            stored: self.stored.clone(),
            columns: self.columns.clone(),
            data: self.data.clone(),
            implicit_zero: self.implicit_zero.clone(),
        }
    }

    /// `of`, in the memory this matrix has where that is enough.
    fn clone_from(&mut self, of: &Self) {
        let Self {
            blocks,
            layout,
            stored,
            columns,
            data,
            implicit_zero,
        } = self;
        blocks.clone_from(&of.blocks);
        layout.clone_from(&of.layout);
        stored.clone_from(&of.stored);
        columns.clone_from(&of.columns);
        data.clone_from(&of.data);
        implicit_zero.clone_from(&of.implicit_zero);
    }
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
            columns: Some(Arc::new((0..n).map(|i| HashMap::from([(i, i)])).collect())),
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

    /// Resolve each `(entry, row, column)` point to `(entry, offset)` for
    /// blocks with dense storage. For sparse columns or a reduction, return
    /// `None` without calling `points`. Reject points that cross blocks, as
    /// [`add`](Self::add) does for dense storage.
    pub fn dense_offsets<I: Iterator<Item = (usize, usize, usize)>>(
        &self,
        points: impl FnOnce() -> I,
    ) -> Option<Vec<(usize, usize)>> {
        if self.columns.is_some() {
            return None;
        }
        let layout = self.layout.as_ref()?;
        Some(
            points()
                .map(|(k, row, col)| {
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
            if let Some(&slot) = columns[col].get(&row) {
                slot
            } else {
                let slot = self.data.len();
                Arc::make_mut(columns)[col].insert(row, slot);
                self.data.push(T::zero());
                slot
            }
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
        let reduced = self.reduction().is_some();
        self.add_structural_block_entries(|r, c| {
            let value = entry(r, c);
            (reduced || value != T::zero()).then_some(value)
        });
    }

    /// Accumulate entries of a structural pattern restricted to the independent
    /// blocks. `Some` marks a stored entry even when its value is zero.
    pub fn add_structural_block_entries(&mut self, entry: impl Fn(usize, usize) -> Option<T>) {
        let blocks = self.blocks.clone();
        let n = self.n();
        let mut put = |r, c| {
            if let Some(value) = entry(r, c) {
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
                        self.data[slot * ncells + lane] +=
                            entry(row + lane, col + lane).unwrap_or_else(T::zero);
                    }
                }
            }
        }
    }

    pub(crate) fn get(&self, row: usize, col: usize) -> T {
        self.get_stored(row, col)
            .unwrap_or_else(|| match self.reduction() {
                Some((ncells, _, zero)) if row % ncells == col % ncells => zero,
                _ => T::zero(),
            })
    }

    pub(crate) fn get_stored(&self, row: usize, col: usize) -> Option<T> {
        if let Some((ncells, pattern, _)) = self.reduction() {
            if row % ncells != col % ncells {
                return None;
            }
            return pattern
                .entry_slot(row / ncells, col / ncells)
                .map(|slot| self.data[slot * ncells + row % ncells]);
        }
        if let Some(columns) = &self.columns {
            return columns[col].get(&row).map(|&k| self.data[k]);
        }
        let layout = self.layout.as_ref().expect("block storage");
        match layout.offset(row, col) {
            Ok(k) if self.stored[k] => Some(self.data[k]),
            _ => None,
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
    /// The blocks' orders of elimination (D276), from the pattern
    /// `orders_of`; and the places in that order, block after block, which
    /// the solves follow.
    orders: Vec<BlockOrder>,
    orders_of: Vec<bool>,
    column_order: Option<ColumnOrder>,
    elim: Vec<usize>,
    /// Tests: the sparse elimination where the dense kernel would run.
    #[cfg(test)]
    no_dense: bool,
}

/// D276 order for a large layout. Column slots are shared by J and W and
/// copied on structural changes, so their identity also identifies the order.
#[derive(Debug, Clone)]
struct ColumnOrder {
    slots: Arc<ColumnSlots>,
    seq: Vec<usize>,
    rank: Vec<usize>,
    reordered: bool,
}

impl ColumnOrder {
    fn new(slots: &Arc<ColumnSlots>) -> Self {
        let n = slots.len();
        let mut row_count = vec![0; n];
        for col in slots.iter() {
            for &r in col.keys() {
                row_count[r] += 1;
            }
        }
        // Column storage always includes every diagonal.
        let single = |a: usize| slots[a].len() == 1 || row_count[a] == 1;
        let mut seq: Vec<_> = (0..n).filter(|&a| single(a)).collect();
        seq.extend((0..n).filter(|&a| !single(a)));
        let mut rank = vec![0; n];
        for (e, &a) in seq.iter().enumerate() {
            rank[a] = e;
        }
        Self {
            slots: Arc::clone(slots),
            reordered: seq.iter().copied().ne(0..n),
            seq,
            rank,
        }
    }
}

/// A block's order of elimination, fixed by its pattern alone (D276): its
/// places (positions in leaf order) whose row or column of the pattern
/// holds the diagonal alone, in leaf order, then the others in leaf order;
/// how many of the first; and whether the others go through the dense
/// kernel.
#[derive(Debug, Clone)]
struct BlockOrder {
    order: Vec<usize>,
    single: usize,
    dense: bool,
}

/// The dense kernel's threshold (D276): the places after the single-entry
/// ones number at least this many and fill at least half of their square
/// by symbolic elimination in their order.
const DENSE_MIN_ORDER: usize = 32;

impl BlockOrder {
    /// The order of the block of `m` places whose stored entries (column
    /// major) are `stored`.
    fn of(stored: &[bool], m: usize) -> Self {
        let single = |a: usize| {
            (0..m).all(|i| i == a || !stored[a * m + i])
                || (0..m).all(|j| j == a || !stored[j * m + a])
        };
        let mut order: Vec<usize> = (0..m).filter(|&a| single(a)).collect();
        let nsingle = order.len();
        order.extend((0..m).filter(|&a| !single(a)));
        let rest = &order[nsingle..];
        let r = rest.len();
        let dense = r >= DENSE_MIN_ORDER && {
            let mut p: Vec<bool> = (0..r * r)
                .map(|k| stored[rest[k / r] * m + rest[k % r]])
                .collect();
            for k in 0..r {
                let rows: Vec<usize> = (k + 1..r).filter(|&i| p[k * r + i]).collect();
                for j in k + 1..r {
                    if p[j * r + k] {
                        for &i in &rows {
                            p[j * r + i] = true;
                        }
                    }
                }
            }
            2 * p.iter().filter(|&&b| b).count() >= r * r
        };
        BlockOrder {
            order,
            single: nsingle,
            dense,
        }
    }
}

impl<T: Scalar> SparseBlockLu<T> {
    /// Allocations moved with the factors. Layouts and column slots are
    /// shared with the workspace matrices.
    pub(crate) fn bytes(&self) -> usize {
        fn of<A>(v: &Vec<A>) -> usize {
            v.capacity() * std::mem::size_of::<A>()
        }
        let rows = |v: &Vec<Vec<(usize, T)>>| of(v) + v.iter().map(of).sum::<usize>();
        of(&self.rs)
            + self
                .original
                .as_ref()
                .map_or(0, |m| of(&m.data) + of(&m.stored))
            + self.solve_buffer.bytes()
            + of(&self.perm)
            + of(&self.diag)
            + rows(&self.lower)
            + rows(&self.upper)
            + of(&self.work)
            + of(&self.live)
            + of(&self.orders)
            + self.orders.iter().map(|b| of(&b.order)).sum::<usize>()
            + of(&self.orders_of)
            + self
                .column_order
                .as_ref()
                .map_or(0, |c| of(&c.seq) + of(&c.rank))
            + of(&self.elim)
    }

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
            orders: Vec::new(),
            orders_of: Vec::new(),
            column_order: None,
            elim: Vec::new(),
            #[cfg(test)]
            no_dense: false,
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
                for col in columns.iter() {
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
        self.elim.clear();
        if let Some(columns) = &matrix.columns {
            return self.factor_sparse_columns(columns, &matrix.data, scaled);
        }
        // D276: the blocks' orders, from the pattern alone.
        if self.orders_of != matrix.stored
            || !self
                .orders
                .iter()
                .map(|o| o.order.len())
                .eq(layout.blocks().iter().map(Vec::len))
        {
            self.orders = layout
                .blocks()
                .iter()
                .enumerate()
                .map(|(blk, dofs)| {
                    let (m, base) = (dofs.len(), layout.block_offset(blk));
                    BlockOrder::of(&matrix.stored[base..base + m * m], m)
                })
                .collect();
            self.orders_of.clone_from(&matrix.stored);
        }
        // Each block is eliminated in a dense workspace that records which
        // entries a sparse elimination would hold: the stored entries, then
        // the fill. Only those are pivot candidates and updated, in the same
        // order, so the factors are those of the sparse elimination over the
        // whole leaf, whose steps in one block never touch another.
        let mut lows: Vec<(usize, T)> = Vec::new();
        for (blk, leaf_dofs) in layout.blocks().iter().enumerate() {
            let (m, base) = (leaf_dofs.len(), layout.block_offset(blk));
            let order = &self.orders[blk];
            let (single, dense) = (order.single, order.dense);
            #[cfg(test)]
            let dense = dense && !self.no_dense;
            // The block in its order of elimination.
            let order = order.order.clone();
            let dofs: Vec<usize> = order.iter().map(|&a| leaf_dofs[a]).collect();
            let (work, live) = (&mut self.work, &mut self.live);
            work.clear();
            live.clear();
            for &b in &order {
                for &a in &order {
                    let k = base + b * m + a;
                    work.push(matrix.data[k] * self.rs[leaf_dofs[a]]);
                    live.push(matrix.stored[k]);
                }
            }
            self.elim.extend_from_slice(&dofs);
            // The block's rows by position, and each row's position.
            let mut perm: Vec<usize> = (0..m).collect();
            let mut position = perm.clone();
            let mut upper: Vec<(usize, T)> = Vec::new();
            let sparse_end = if dense { single } else { m };
            for k in 0..sparse_end {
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
                        let entry = work[j * m + pivot];
                        if !entry.to_f64().is_finite() {
                            return false;
                        }
                        upper.push((j, entry));
                    }
                }
                lows.clear();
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
                    lows.push((i, multiple));
                }
                // Column by column of the trailing block: each entry's
                // updates come in the same sequence as row by row.
                for &(j, entry) in &upper {
                    let (wj, lj) = (&mut work[j * m..j * m + m], &mut live[j * m..j * m + m]);
                    for &(i, multiple) in &lows {
                        if !lj[i] {
                            lj[i] = true;
                            wj[i] = T::zero();
                        }
                        wj[i] -= multiple * entry;
                    }
                }
                // Exact zeros are left out of the factors (D276).
                let lower = &mut self.lower[dofs[k]];
                lower.clear();
                lower.extend(lows.iter().filter(|&&(_, l)| l != T::zero()));
                let row = &mut self.upper[dofs[k]];
                row.clear();
                row.extend(
                    upper
                        .iter()
                        .filter(|&&(_, u)| u != T::zero())
                        .map(|&(j, u)| (dofs[j], u)),
                );
            }
            if sparse_end < m
                && !self.factor_dense_rest(sparse_end, m, &dofs, &mut perm, &mut position, scaled)
            {
                return false;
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

    /// D276: eliminates the block's places `kd..m` (in its order) in a dense
    /// matrix: the live entries of the work matrix, rows in their pivoting
    /// positions, the others exact zeros. Its pivots, multiples and updates
    /// are the sparse elimination's, plus updates of exact zeros by exact
    /// zeros where the sparse elimination has no entry: the factors are
    /// equal where nonzero, only the sign of an exact zero can differ, and
    /// both leave exact zeros out of the factors, so they are the same. A
    /// nonfinite entry of `U` fails both, so that no `0 · ∞` here makes a
    /// NaN the sparse elimination would not have.
    fn factor_dense_rest(
        &mut self,
        kd: usize,
        m: usize,
        dofs: &[usize],
        perm: &mut [usize],
        position: &mut [usize],
        scaled: bool,
    ) -> bool {
        let (work, live) = (&self.work, &self.live);
        let r = m - kd;
        let mut rowid: Vec<usize> = perm[kd..].to_vec();
        let mut d = vec![T::zero(); r * r];
        for c in 0..r {
            for (rr, &row) in rowid.iter().enumerate() {
                let at = (kd + c) * m + row;
                if live[at] {
                    d[c * r + rr] = work[at];
                }
            }
        }
        let mut upper: Vec<(usize, T)> = Vec::new();
        for c in 0..r {
            let k = kd + c;
            // Rows are in position order, so the first of equal magnitudes
            // is the sparse elimination's choice.
            let (mut p, mut best) = (c, 0.0);
            for rr in c..r {
                let magnitude = d[c * r + rr].to_f64().abs();
                if !magnitude.is_finite() {
                    return false;
                }
                if magnitude > best {
                    (p, best) = (rr, magnitude);
                }
            }
            if best == 0.0 {
                return false;
            }
            let pivot = rowid[p];
            let displaced = perm[k];
            perm.swap(k, position[pivot]);
            position.swap(pivot, displaced);
            if p != c {
                rowid.swap(c, p);
                for c2 in c..r {
                    d.swap(c2 * r + c, c2 * r + p);
                }
            }
            let diagonal = d[c * r + c];
            self.diag[dofs[k]] = diagonal;
            let inverse = T::from_f64(1.0) / diagonal;
            let use_inverse = inverse.is_finite();
            upper.clear();
            for c2 in c + 1..r {
                let u = d[c2 * r + c];
                if !u.to_f64().is_finite() {
                    return false;
                }
                if u != T::zero() {
                    upper.push((kd + c2, u));
                }
            }
            let lower = &mut self.lower[dofs[k]];
            lower.clear();
            for rr in c + 1..r {
                let value = d[c * r + rr];
                let multiple = if use_inverse {
                    value * inverse
                } else {
                    value / diagonal
                };
                if scaled && value != T::zero() && multiple == T::zero() {
                    return false;
                }
                d[c * r + rr] = multiple;
                if multiple != T::zero() {
                    lower.push((rowid[rr], multiple));
                }
            }
            let (head, tail) = d.split_at_mut((c + 1) * r);
            let multiples = &head[c * r + c + 1..c * r + r];
            for &(j, u) in &upper {
                let cj = &mut tail[(j - kd - c - 1) * r..(j - kd - c) * r];
                for (w, &l) in cj[c + 1..].iter_mut().zip(multiples) {
                    *w -= l * u;
                }
            }
            let row = &mut self.upper[dofs[k]];
            row.clear();
            row.extend(upper.iter().map(|&(j, u)| (dofs[j], u)));
        }
        true
    }

    /// Factor the assembled entries, adding storage only when fill occurs.
    fn factor_sparse_columns(
        &mut self,
        entries: &Arc<ColumnSlots>,
        data: &[T],
        scaled: bool,
    ) -> bool {
        if !self
            .column_order
            .as_ref()
            .is_some_and(|order| Arc::ptr_eq(&order.slots, entries))
        {
            self.column_order = Some(ColumnOrder::new(entries));
        }
        let ColumnOrder {
            seq,
            rank,
            reordered,
            ..
        } = self.column_order.as_ref().unwrap();
        if *reordered {
            self.elim.extend_from_slice(seq);
        }
        let mut row_columns = vec![Vec::new(); entries.len()];
        let mut columns: Vec<HashMap<usize, T>> = entries
            .iter()
            .enumerate()
            .map(|(j, col)| {
                col.iter()
                    .map(|(&r, &i)| {
                        row_columns[r].push(j);
                        (r, data[i] * self.rs[r])
                    })
                    .collect()
            })
            .collect();
        let mut position = rank.clone();
        for (e, &k) in seq.iter().enumerate() {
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
            self.perm.swap(k, seq[position[pivot]]);
            position.swap(pivot, displaced);
            let diagonal = col.remove(&pivot).expect("nonzero pivot");
            self.diag[k] = diagonal;
            let inverse = T::from_f64(1.0) / diagonal;
            let use_inverse = inverse.is_finite();

            let upper = &mut self.upper[k];
            upper.clear();
            for &j in &row_columns[pivot] {
                if rank[j] > e {
                    let entry = columns[j].remove(&pivot).expect("row entry");
                    if !entry.to_f64().is_finite() {
                        return false;
                    }
                    upper.push((j, entry));
                }
            }
            upper.sort_unstable_by_key(|&(j, _)| rank[j]);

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
                if multiple != T::zero() {
                    lower.push((i, multiple));
                }
                for &(j, entry) in upper.iter() {
                    let a = columns[j].entry(i).or_insert_with(|| {
                        row_columns[i].push(j);
                        T::zero()
                    });
                    *a -= multiple * entry;
                }
            }
            // Exact zeros are left out of the factors (D276).
            self.upper[k].retain(|&(_, u)| u != T::zero());
        }
        for col in &mut self.lower {
            for (i, _) in col.iter_mut() {
                *i = seq[position[*i]];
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
        if !self.elim.is_empty() {
            // D276: in the order of elimination.
            for &k in &self.elim {
                let y = x[k];
                for &(i, l) in &self.lower[k] {
                    x[i] -= l * y;
                }
            }
            for &k in self.elim.iter().rev() {
                let mut y = x[k];
                for &(j, u) in self.upper[k].iter().rev() {
                    y -= u * x[j];
                }
                x[k] = y / self.diag[k];
            }
            b.copy_from_slice(&x);
            return;
        }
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
        if !self.elim.is_empty() {
            // D276: in the order of elimination.
            for &k in &self.elim {
                let result = b[k] / self.diag[k];
                exact &= !lost_division(b[k], result);
                b[k] = result;
                let y = b[k];
                for &(j, u) in &self.upper[k] {
                    b[j] -= u * y;
                }
            }
            for &k in self.elim.iter().rev() {
                let mut y = b[k];
                for &(i, l) in self.lower[k].iter().rev() {
                    y -= l * b[i];
                }
                b[k] = y;
            }
            let x = b.to_vec();
            for (&i, &value) in self.perm.iter().zip(&x) {
                b[i] = value;
            }
            return exact;
        }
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
    fn diagonal_factor_budget_includes_empty_rows() {
        let n = 256;
        let mut matrix = SparseBlockMatrix::uniform(n, n);
        for i in 0..n {
            matrix.add(i, i, 1.0_f64);
        }
        let mut lu = SparseBlockLu::new();
        assert!(lu.factor(&matrix));
        let headers = 2 * n * std::mem::size_of::<Vec<(usize, f64)>>();
        assert!(lu.bytes() >= headers + std::mem::size_of_val(&lu.diag[..]));
    }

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
            let offsets = actual.dense_offsets(|| points.into_iter()).unwrap();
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
                .dense_offsets(|| points.into_iter())
                .is_none());
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    #[should_panic(expected = "crosses cell blocks")]
    fn dense_offsets_refuse_an_entry_between_blocks() {
        let layout = Arc::new(CellBlockLayout::new(4, vec![vec![0, 2], vec![1, 3]]).unwrap());
        SparseBlockMatrix::<f64>::mixed(layout).dense_offsets(|| [(0, 0, 1)].into_iter());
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
            // Exact zeros are left out of the factors (D276).
            let bits = |v: &[(usize, f64)]| -> Vec<(usize, u64)> {
                assert!(v.iter().all(|&(_, x)| x != 0.0));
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

    /// D276: the block's single-entry places come first, fixed by the
    /// pattern: other values on the same pattern keep the order.
    #[test]
    fn single_entry_places_are_eliminated_first() {
        // Place 0's row holds the diagonal alone, place 3's column too.
        let layout = Arc::new(CellBlockLayout::new(4, vec![vec![0, 1, 2, 3]]).unwrap());
        for scale in [1.0, 1e3] {
            let mut a = SparseBlockMatrix::<f64>::mixed(Arc::clone(&layout));
            for (r, c, v) in [
                (0, 0, 1.0),
                (1, 0, 5.0 * scale),
                (2, 0, 1.0),
                (1, 1, 4.0),
                (2, 1, 1.0),
                (1, 2, 1.0),
                (2, 2, 3.0),
                (3, 3, 2.0),
                (3, 1, 1.0),
                (3, 2, 1.0),
            ] {
                a.add(r, c, v);
            }
            let mut lu = SparseBlockLu::new();
            assert!(lu.factor(&a));
            assert_eq!(lu.elim, [0, 3, 1, 2], "scale {scale}");
            let x0 = [1.0, -2.0, 0.5, 3.0];
            let mut b: Vec<f64> = (0..4)
                .map(|r| (0..4).map(|c| a.get(r, c) * x0[c]).sum())
                .collect();
            lu.solve(&mut b);
            for (x, y) in b.iter().zip(&x0) {
                assert!((x - y).abs() <= 1e-12 * scale, "scale {scale}: {b:?}");
            }
        }
    }

    #[test]
    fn order_cache_distinguishes_block_widths() {
        let mut lu = SparseBlockLu::<f64>::new();
        for widths in [[1, 4, 4], [2, 2, 5]] {
            let mut start = 0;
            let blocks = widths
                .into_iter()
                .map(|width| {
                    let block = (start..start + width).collect();
                    start += width;
                    block
                })
                .collect();
            let layout = Arc::new(CellBlockLayout::new(9, blocks).unwrap());
            let mut a = SparseBlockMatrix::mixed(layout);
            a.add_block_entries(|r, c| if r == c { 8.0 } else { 1.0 });
            assert!(lu.factor(&a));
            assert!(lu.orders.iter().map(|o| o.order.len()).eq(widths));
            let mut rhs = widths
                .into_iter()
                .flat_map(|width| std::iter::repeat_n(7.0 + width as f64, width))
                .collect::<Vec<_>>();
            lu.solve(&mut rhs);
            assert!(rhs.iter().all(|x| (x - 1.0).abs() < 1e-14));
        }
    }

    #[test]
    fn column_storage_reuses_order_and_factors() {
        let layout = Arc::new(CellBlockLayout::new(4, vec![vec![0, 1, 2, 3]]).unwrap());
        let mut dense = SparseBlockMatrix::<f64>::mixed(Arc::clone(&layout));
        // Force column storage to compare both paths on the same small block.
        let mut jac = SparseBlockMatrix::with_sparse_columns(Blocks::Mixed(layout.clone()), layout);
        for (r, c, v) in [
            (0, 0, 1.0),
            (1, 0, 5.0),
            (2, 0, 1.0),
            (1, 1, 4.0),
            (2, 1, 1.0),
            (1, 2, 1.0),
            (2, 2, 3.0),
            (3, 3, 2.0),
            (3, 1, 1.0),
            (3, 2, 1.0),
        ] {
            jac.add(r, c, v);
            dense.add(r, c, -v);
        }
        let mut w = jac.clone();
        w.shift(&jac, 0.0, None);
        let mut lu = SparseBlockLu::new();
        let mut reference = SparseBlockLu::new();
        assert!(reference.factor_impl(&dense, false));
        assert!(lu.factor_impl(&w, false));
        assert_eq!(lu.elim, [0, 3, 1, 2]);
        assert_eq!(lu.perm, reference.perm);
        assert_eq!(lu.diag, reference.diag);
        assert_eq!(lu.lower, reference.lower);
        assert_eq!(lu.upper, reference.upper);
        for solve in [SparseBlockLu::solve, SparseBlockLu::solve_t] {
            let (mut x, mut y) = ([1.0, -2.0, 0.5, 3.0], [1.0, -2.0, 0.5, 3.0]);
            solve(&lu, &mut x);
            solve(&reference, &mut y);
            assert_eq!(x.map(f64::to_bits), y.map(f64::to_bits));
        }
        assert!(!lu.lower[0].is_empty() && !lu.upper[0].is_empty());
        let buffers = (lu.lower[0].as_ptr(), lu.upper[0].as_ptr());
        let order = lu.column_order.as_ref().unwrap().seq.as_ptr();
        jac.add(1, 0, 1.0);
        w.shift(&jac, 0.0, None);
        assert!(lu.factor_impl(&w, false));
        assert_eq!(buffers, (lu.lower[0].as_ptr(), lu.upper[0].as_ptr()));
        assert_eq!(order, lu.column_order.as_ref().unwrap().seq.as_ptr());

        jac.add(0, 1, 0.0);
        w.shift(&jac, 0.0, None);
        assert!(lu.factor_impl(&w, false));
        assert_eq!(lu.elim, [3, 0, 1, 2]);
    }

    #[test]
    fn dense_kernel_omits_multipliers_that_underflow() {
        let n = 151;
        let mut a = SparseBlockMatrix::<f32>::uniform(1, n);
        for c in 0..n {
            for r in 0..n {
                let value = if r == c {
                    if c == n - 2 {
                        4.0
                    } else {
                        1.0
                    }
                } else if r + 1 == c && r < n - 2 {
                    0.5
                } else if r == n - 1 && c == 0 {
                    1.0
                } else {
                    0.0
                };
                a.add(r, c, value);
            }
        }
        // Successive half-size updates create a value of magnitude 2^-149
        // in the last row, then the penultimate pivot divides it by four.
        let mut dense = SparseBlockLu::new();
        let mut sparse = SparseBlockLu::new();
        sparse.no_dense = true;
        assert!(dense.factor_impl(&a, false));
        assert!(dense.orders[0].dense);
        assert!(sparse.factor_impl(&a, false));
        assert_eq!(dense.lower, sparse.lower);
        assert!(dense.lower[n - 2].is_empty());
    }

    /// D276: on blocks above the threshold, the dense kernel and the
    /// sparse elimination in the same order give the same factors, exact
    /// zeros left out of both, so the same solves bit for bit.
    #[test]
    fn the_dense_kernel_is_the_sparse_elimination() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut dense_blocks = 0;
        for trial in 0..25 {
            let handoff = trial == 0;
            let m = if handoff {
                34
            } else {
                32 + (next() % 40) as usize
            };
            let ncells = 1 + (next() % 3) as usize;
            let n = m * ncells;
            let blocks: Vec<Vec<usize>> = (0..ncells)
                .map(|c| (0..m).map(|k| c + k * ncells).collect())
                .collect();
            let layout = Arc::new(CellBlockLayout::new(n, blocks.clone()).unwrap());
            let mut a = SparseBlockMatrix::<f64>::mixed(Arc::clone(&layout));
            // Some rows and columns with the diagonal alone; the rest of
            // density between a third and all.
            let density = 3 + next() % 4;
            let lone: Vec<bool> = (0..m).map(|_| next() % 5 == 0).collect();
            for b in &blocks {
                if handoff {
                    // Place 1 has only its diagonal in its row. It pivots on
                    // row 0, whose upper entries update the dense remainder.
                    for (r, &dr) in b.iter().enumerate() {
                        for (c, &dc) in b.iter().enumerate() {
                            match (r, c) {
                                (1, 1) => a.add(dr, dc, 1.0),
                                (1, _) => {}
                                (0, 1) => a.add(dr, dc, 5.0),
                                _ => a.add(dr, dc, if r == c { 4.0 } else { 0.125 }),
                            }
                        }
                    }
                    continue;
                }
                for (r, &dr) in b.iter().enumerate() {
                    for (c, &dc) in b.iter().enumerate() {
                        let keep = r == c || (!lone[r] && !lone[c] && next() % density != 0);
                        if keep {
                            let v = match next() % 6 {
                                0 => 0.0,
                                1 => 1.0,
                                _ => (next() % 2001) as f64 / 7.0 - 140.0,
                            } + if r == c { 50.0 } else { 0.0 };
                            a.add(dr, dc, v * 10f64.powi((next() % 5) as i32 - 2));
                        }
                    }
                }
            }
            let mut dense = SparseBlockLu::new();
            let mut sparse = SparseBlockLu::new();
            sparse.no_dense = true;
            let ok = dense.factor(&a);
            assert_eq!(ok, sparse.factor(&a), "trial {trial}");
            if handoff {
                assert!(ok);
                assert!(dense.orders.iter().all(|o| o.dense && o.single == 1));
                for b in &blocks {
                    assert_eq!(dense.perm[b[1]], b[0]);
                    assert!(!dense.lower[b[1]].is_empty() && !dense.upper[b[1]].is_empty());
                }
            }
            if !ok {
                continue;
            }
            dense_blocks += dense.orders.iter().filter(|o| o.dense).count();
            assert_eq!(dense.elim, sparse.elim, "trial {trial}");
            assert_eq!(dense.perm, sparse.perm, "trial {trial}");
            let nonzero = |v: &[(usize, f64)]| -> Vec<(usize, u64)> {
                assert!(v.iter().all(|&(_, x)| x != 0.0));
                v.iter().map(|&(i, x)| (i, x.to_bits())).collect()
            };
            for k in 0..n {
                assert_eq!(
                    dense.diag[k].to_bits(),
                    sparse.diag[k].to_bits(),
                    "trial {trial}"
                );
                assert_eq!(
                    nonzero(&dense.lower[k]),
                    nonzero(&sparse.lower[k]),
                    "trial {trial}"
                );
                assert_eq!(
                    nonzero(&dense.upper[k]),
                    nonzero(&sparse.upper[k]),
                    "trial {trial}"
                );
            }
            for transpose in [false, true] {
                let mut x: Vec<f64> = (0..n).map(|k| 1.0 + (k % 7) as f64 - 3.0).collect();
                let mut y = x.clone();
                if transpose {
                    dense.solve_t(&mut x);
                    sparse.solve_t(&mut y);
                } else {
                    dense.solve(&mut x);
                    sparse.solve(&mut y);
                }
                for (p, q) in x.iter().zip(&y) {
                    assert_eq!(p.to_bits(), q.to_bits(), "trial {trial}");
                }
            }
        }
        assert!(dense_blocks > 0, "no block reached the dense kernel");
    }
}
