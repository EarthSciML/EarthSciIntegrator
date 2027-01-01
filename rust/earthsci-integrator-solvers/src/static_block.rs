//! `static_block_lu` (D246, spec/methods.md §4.2): the LU factorization of
//! independent per-cell blocks over a fixed sparsity pattern, in a fixed
//! elimination order, without pivoting.
//!
//! Every cell's block has the same structural nonzeros (the union over the
//! leaf's operators of the entries their Jacobians can fill, plus the
//! diagonal) and is eliminated in the same order (the one the plan records
//! for the operators' `structure.block`, spec/plan.md §5.4). The fill that
//! elimination creates is worked out once, symbolically, when the pattern is
//! built, so a factorization is the same sequence of operations for every
//! cell and every call: nothing in it depends on the values but the decision
//! that the factorization failed. That is what lets cells be batched, here
//! one operation across all cells at a time (cell index innermost, as
//! `block_lu`), and on a device as one program over the whole batch.
//!
//! The arithmetic is `block_lu`'s with `pivot: false` applied to the block
//! with its rows and columns taken in the elimination order, restricted to
//! the entries of the factors' pattern: multipliers `l_ik = a_ik · (1/a_kk)`
//! (direct division when the reciprocal is not finite), updates
//! `a_ij ← a_ij − l_ik·a_kj` in ascending `k` for each entry, and
//! column-oriented triangular solves. Every skipped operation would subtract
//! a product with an exact zero, so with finite values the factors and the
//! solution equal that dense elimination's bit for bit (a zero may differ in
//! sign). The rows are not equilibrated (D194): without pivoting, scaling a
//! row by a power of two scales its factors exactly and leaves the solution
//! unchanged, so it would only add work.

use crate::linalg::lu_multiple;
use crate::static_lanes::Spares;
use crate::Scalar;
use std::collections::{BTreeSet, HashMap};

/// The symbolic factorization of one block: its elimination order and the
/// pattern of its factors, laid out for the numerical factorization and the
/// solves. Indices are the block's variables in leaf order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticBlockPattern {
    n: usize,
    /// `order[p]`: the variable eliminated `p`-th.
    order: Vec<usize>,
    /// Each slot's entry `(row, col)` as `row·n + col`, the offset of the
    /// entry in a row-major `n × n` block.
    entries: Vec<usize>,
    /// Factor slot for a row-major entry, shared by all cells.
    slots: HashMap<usize, usize>,
    /// The slot of pivot `p`'s diagonal.
    diag: Vec<usize>,
    /// Column `p` of `L`: the rows eliminated after `p` with an entry in
    /// pivot `p`'s column, in elimination order, and their slots
    /// (`lower_start[p]..lower_start[p + 1]`).
    lower_start: Vec<usize>,
    lower_row: Vec<usize>,
    lower_slot: Vec<usize>,
    /// Row `p` of `U` beyond the diagonal: the columns eliminated after `p`,
    /// in elimination order, and their slots.
    upper_start: Vec<usize>,
    upper_col: Vec<usize>,
    upper_slot: Vec<usize>,
    /// The slot each update `a_ij ← a_ij − l_ip·u_pj` writes, for pivot `p`
    /// in order, then each row `i` of column `p` of `L`, then each column
    /// `j` of row `p` of `U`.
    update: Vec<usize>,
    /// The same updates as `(target, l_ip, u_pj)` slots, for one cell
    /// (`update_end[p]`: the end of pivot `p`'s).
    triples: Vec<[u32; 3]>,
    update_end: Vec<usize>,
    /// Column `q` of `U` above the diagonal: the rows eliminated before `q`
    /// with an entry in it, and their slots (`ucol_start[q]..`).
    ucol_start: Vec<usize>,
    ucol_row: Vec<usize>,
    ucol_slot: Vec<usize>,
    /// Row `q` of `L`: the columns eliminated before `q` with an entry in
    /// it, and their slots (`lrow_start[q]..`).
    lrow_start: Vec<usize>,
    lrow_col: Vec<usize>,
    lrow_slot: Vec<usize>,
    /// Storage for the factors of batches over this pattern.
    pub(crate) spares: Spares,
}

impl StaticBlockPattern {
    /// The symbolic factorization of an `n × n` block whose structural
    /// nonzeros are `edges` (pairs `(row, col)`; the diagonal is always
    /// included), eliminated in `order` (each variable `0..n` once).
    pub fn new(
        n: usize,
        order: &[usize],
        edges: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, String> {
        if order.len() != n {
            return Err(format!(
                "the elimination order has {} entries, the block {n} variables",
                order.len()
            ));
        }
        // position[v]: when variable v is eliminated.
        let mut position = vec![usize::MAX; n];
        for (p, &v) in order.iter().enumerate() {
            if v >= n || position[v] != usize::MAX {
                return Err(format!(
                    "the elimination order is not a permutation of 0..{n}"
                ));
            }
            position[v] = p;
        }
        // The pattern in elimination positions, by row.
        let mut rows = vec![BTreeSet::new(); n];
        for (p, row) in rows.iter_mut().enumerate() {
            row.insert(p);
        }
        for (i, j) in edges {
            if i >= n || j >= n {
                return Err(format!(
                    "the entry ({i}, {j}) is outside the {n} × {n} block"
                ));
            }
            rows[position[i]].insert(position[j]);
        }
        // Symbolic elimination: row i takes pivot p's row beyond p whenever
        // it has an entry in column p (p < i), in ascending p.
        for i in 0..n {
            let mut p = 0;
            while let Some(&k) = rows[i].range(p..i).next() {
                let (done, rest) = rows.split_at_mut(i);
                rest[0].extend(done[k].range(k + 1..).copied());
                p = k + 1;
            }
        }
        // Slots: one per entry of the factors, row by row in elimination
        // positions.
        let mut slot_of = HashMap::new();
        let mut entries = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            for &j in row {
                slot_of.insert((i, j), entries.len());
                entries.push(order[i] * n + order[j]);
            }
        }
        let slot = |i: usize, j: usize| slot_of[&(i, j)];
        let mut columns = vec![Vec::new(); n];
        for (i, row) in rows.iter().enumerate() {
            for &j in row.range(..i) {
                columns[j].push(i);
            }
        }
        let mut s = Self {
            spares: Spares::default(),
            n,
            order: order.to_vec(),
            entries: Vec::new(),
            slots: HashMap::new(),
            diag: (0..n).map(|p| slot(p, p)).collect(),
            lower_start: vec![0],
            lower_row: Vec::new(),
            lower_slot: Vec::new(),
            upper_start: vec![0],
            upper_col: Vec::new(),
            upper_slot: Vec::new(),
            update: Vec::new(),
            triples: Vec::new(),
            update_end: Vec::new(),
            ucol_start: vec![0],
            ucol_row: Vec::new(),
            ucol_slot: Vec::new(),
            lrow_start: vec![0],
            lrow_col: Vec::new(),
            lrow_slot: Vec::new(),
        };
        for p in 0..n {
            for &i in &columns[p] {
                s.lower_row.push(order[i]);
                s.lower_slot.push(slot(i, p));
            }
            s.lower_start.push(s.lower_row.len());
            for &j in rows[p].range(p + 1..) {
                s.upper_col.push(order[j]);
                s.upper_slot.push(slot(p, j));
            }
            s.upper_start.push(s.upper_col.len());
            for &i in &columns[p] {
                for &j in rows[p].range(p + 1..) {
                    s.update.push(slot(i, j));
                    s.triples
                        .push([slot(i, j), slot(i, p), slot(p, j)].map(|x| x as u32));
                }
            }
            s.update_end.push(s.update.len());
            // Column p of U above the diagonal, row p of L.
            for (i, row) in rows.iter().enumerate().take(p) {
                if row.contains(&p) {
                    s.ucol_row.push(order[i]);
                    s.ucol_slot.push(slot(i, p));
                }
            }
            s.ucol_start.push(s.ucol_row.len());
            for &j in rows[p].range(..p) {
                s.lrow_col.push(order[j]);
                s.lrow_slot.push(slot(p, j));
            }
            s.lrow_start.push(s.lrow_col.len());
        }
        if entries.len() > u32::MAX as usize {
            return Err(format!(
                "the factors of the {n} × {n} block have too many entries"
            ));
        }
        s.slots = entries
            .iter()
            .enumerate()
            .map(|(slot, &e)| (e, slot))
            .collect();
        s.entries = entries;
        Ok(s)
    }

    /// The block size `n`.
    pub fn size(&self) -> usize {
        self.n
    }

    /// The elimination order: the variable eliminated at each position.
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// The number of entries of the factors, fill included.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the factors hold no entry (an empty block).
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Each entry of the factors as `(row, col)` in leaf order, in slot
    /// order.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.entries.iter().map(|&k| (k / self.n, k % self.n))
    }

    pub(crate) fn slot(&self, row: usize, col: usize) -> Option<usize> {
        if row >= self.n || col >= self.n {
            return None;
        }
        self.slots.get(&(row * self.n + col)).copied()
    }

    /// Resolves each `(entry, row, column)` point of `ncells` blocks to
    /// `(entry, offset)` in their storage, the cells innermost
    /// ([`crate::linalg::MatrixStorage::StaticBlock`]). `None` when a point
    /// is no entry of the pattern: such a point may only add zero, which
    /// [`crate::linalg::MatrixStorage::add`] checks at each value.
    pub fn offsets(
        &self,
        ncells: usize,
        points: impl Iterator<Item = (usize, usize, usize)>,
    ) -> Option<Vec<(usize, usize)>> {
        points
            .map(|(k, row, col)| {
                let c = row % ncells;
                if c != col % ncells {
                    return None;
                }
                let slot = self.slot(row / ncells, col / ncells)?;
                Some((k, slot * ncells + c))
            })
            .collect()
    }

    /// The slot of each pivot's diagonal.
    pub(crate) fn diagonal(&self) -> &[usize] {
        &self.diag
    }

    /// Forms σM − J in slot order, rounding each diagonal subtraction once.
    pub(crate) fn shift<T: Scalar>(
        &self,
        nc: usize,
        out: &mut [T],
        jac: &[T],
        sigma: T,
        mass: Option<&[bool]>,
    ) {
        assert_eq!(out.len(), jac.len());
        for (v, &j) in out.iter_mut().zip(jac) {
            *v = -j;
        }
        for (&slot, &row) in self.diag.iter().zip(&self.order) {
            for c in 0..nc {
                if mass.is_none_or(|m| !m[row * nc + c]) {
                    let k = slot * nc + c;
                    out[k] = sigma - jac[k];
                }
            }
        }
    }

    /// [`StaticBlockLu::factor_single`] over the lanes of a block at once;
    /// whether each succeeded. The operations are the same whatever the
    /// values are.
    pub(crate) fn factor_block<T: Scalar, const W: usize>(&self, lu: &mut [[T; W]]) -> [bool; W] {
        let lu = &mut lu[..self.entries.len()];
        let mut ok = [true; W];
        let mut u = 0;
        for p in 0..self.n {
            let piv = lu[self.diag[p]];
            let mut inv = piv;
            let mut plain = true;
            for l in 0..W {
                ok[l] &= piv[l] != T::zero() && piv[l].is_finite();
                inv[l] = T::from_f64(1.0) / piv[l];
                plain &= inv[l].is_finite();
            }
            for &l in &self.lower_slot[self.lower_start[p]..self.lower_start[p + 1]] {
                let v = &mut lu[l];
                if plain {
                    (0..W).for_each(|l| v[l] *= inv[l]);
                } else {
                    (0..W).for_each(|l| v[l] = lu_multiple(v[l], piv[l], inv[l]));
                }
            }
            let end = self.update_end[p];
            for &[t, l, r] in &self.triples[u..end] {
                let (a, b) = (lu[l as usize], lu[r as usize]);
                let t = &mut lu[t as usize];
                (0..W).for_each(|l| t[l] -= a[l] * b[l]);
            }
            u = end;
        }
        // Zero in a lane whose factors are all finite, else not a number.
        let mut lost = [T::zero(); W];
        for v in lu.iter() {
            (0..W).for_each(|l| lost[l] += v[l] * T::zero());
        }
        (0..W).for_each(|l| ok[l] &= lost[l] == T::zero());
        ok
    }

    /// [`StaticBlockLu::solve`] over the lanes of a block at once; `b` by
    /// variable in leaf order.
    pub(crate) fn solve_block<T: Scalar, const W: usize>(&self, lu: &[[T; W]], b: &mut [[T; W]]) {
        let (lu, b) = (&lu[..self.entries.len()], &mut b[..self.n]);
        for p in 0..self.n {
            let x = b[self.order[p]];
            let at = self.lower_start[p]..self.lower_start[p + 1];
            for (&i, &s) in self.lower_row[at.clone()].iter().zip(&self.lower_slot[at]) {
                let (a, y) = (&lu[s], &mut b[i]);
                (0..W).for_each(|l| y[l] -= a[l] * x[l]);
            }
        }
        for q in (0..self.n).rev() {
            let d = &lu[self.diag[q]];
            let y = &mut b[self.order[q]];
            (0..W).for_each(|l| y[l] = y[l] / d[l]);
            let x = *y;
            let at = self.ucol_start[q]..self.ucol_start[q + 1];
            for (&i, &s) in self.ucol_row[at.clone()].iter().zip(&self.ucol_slot[at]) {
                let (a, y) = (&lu[s], &mut b[i]);
                (0..W).for_each(|l| y[l] -= a[l] * x[l]);
            }
        }
    }

    /// The multiply-adds of one block's factorization (the divisions not
    /// counted).
    pub fn update_count(&self) -> usize {
        self.update.len()
    }
}

/// `static_block_lu`'s factors of `ncells` blocks over one pattern, cell
/// index innermost: slot `s` of cell `c` at `s·ncells + c`.
#[derive(Debug, Clone)]
pub struct StaticBlockLu<T> {
    ncells: usize,
    pattern: std::sync::Arc<StaticBlockPattern>,
    lu: Vec<T>,
    /// Scratch per cell: the pivot's reciprocal.
    inv: Vec<T>,
    ok: bool,
}

impl<T: Scalar> StaticBlockLu<T> {
    /// An empty factorization of `ncells` blocks of `pattern`.
    pub fn new(ncells: usize, pattern: std::sync::Arc<StaticBlockPattern>) -> Self {
        StaticBlockLu {
            ncells,
            lu: vec![T::zero(); pattern.len() * ncells],
            inv: vec![T::zero(); ncells],
            pattern,
            ok: false,
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.lu[..]) + std::mem::size_of_val(&self.inv[..])
    }

    /// The factors' storage in slot order, for factors made over several lanes
    /// at once, and whether those are regular.
    pub(crate) fn set_factors(&mut self, ok: bool) -> &mut [T] {
        self.ok = ok;
        &mut self.lu
    }

    pub(crate) fn empty_like(&self) -> Self {
        Self::new(self.ncells, self.pattern.clone())
    }

    /// The pattern the factors follow.
    pub fn pattern(&self) -> &std::sync::Arc<StaticBlockPattern> {
        &self.pattern
    }

    /// Factors the blocks of `a`, in `block_diagonal` storage (entry
    /// `(i, j)` of cell `c` at `(i·n + j)·ncells + c`). Entries of `a`
    /// outside the pattern are not read. Returns `false`, and the factors
    /// are unusable, when a pivot of any cell is zero or not finite, or any
    /// entry of the factors is not finite (a tiny pivot whose multipliers
    /// overflow).
    pub fn factor(&mut self, a: &[T]) -> bool {
        let nc = self.ncells;
        let s = &*self.pattern;
        assert_eq!(a.len(), nc * s.n * s.n);
        if nc == 1 {
            for (v, &e) in self.lu.iter_mut().zip(&s.entries) {
                *v = a[e];
            }
        } else {
            for (k, &e) in s.entries.iter().enumerate() {
                self.lu[k * nc..(k + 1) * nc].copy_from_slice(&a[e * nc..(e + 1) * nc]);
            }
        }
        self.factor_loaded()
    }

    pub(crate) fn factor_slots(&mut self, a: &[T]) -> bool {
        self.lu.copy_from_slice(a);
        self.factor_loaded()
    }

    pub(crate) fn factor_shifted(&mut self, jac: &[T], sigma: T, mass: Option<&[bool]>) -> bool {
        self.pattern
            .shift(self.ncells, &mut self.lu, jac, sigma, mass);
        self.factor_loaded()
    }

    fn factor_loaded(&mut self) -> bool {
        let (nc, s) = (self.ncells, &*self.pattern);
        self.ok = false;
        if nc == 1 {
            self.ok = self.factor_single();
            return self.ok;
        }
        let lu = &mut self.lu;
        let mut u = 0;
        for p in 0..s.n {
            let d = s.diag[p] * nc;
            for (inv, &piv) in self.inv.iter_mut().zip(&lu[d..d + nc]) {
                if piv == T::zero() || !piv.is_finite() {
                    return false;
                }
                *inv = T::from_f64(1.0) / piv;
            }
            let below = s.lower_start[p]..s.lower_start[p + 1];
            for &ls in &s.lower_slot[below.clone()] {
                let l = ls * nc;
                for c in 0..nc {
                    lu[l + c] = lu_multiple(lu[l + c], lu[d + c], self.inv[c]);
                }
            }
            let right = &s.upper_slot[s.upper_start[p]..s.upper_start[p + 1]];
            for &ls in &s.lower_slot[below] {
                let l = ls * nc;
                for &us in right {
                    let (t, r) = (s.update[u] * nc, us * nc);
                    u += 1;
                    for c in 0..nc {
                        let product = lu[l + c] * lu[r + c];
                        lu[t + c] -= product;
                    }
                }
            }
        }
        debug_assert_eq!(u, s.update.len());
        self.ok = lu.iter().all(|v| v.is_finite());
        self.ok
    }

    /// [`factor_loaded`](Self::factor_loaded) for one cell: the same operations in the
    /// same order, without the loops over cells.
    fn factor_single(&mut self) -> bool {
        let s = &*self.pattern;
        let lu = &mut self.lu;
        let mut u = 0;
        for p in 0..s.n {
            let piv = lu[s.diag[p]];
            if piv == T::zero() || !piv.is_finite() {
                return false;
            }
            let inv = T::from_f64(1.0) / piv;
            for &l in &s.lower_slot[s.lower_start[p]..s.lower_start[p + 1]] {
                lu[l] = lu_multiple(lu[l], piv, inv);
            }
            let end = s.update_end[p];
            for &[t, l, r] in &s.triples[u..end] {
                let product = lu[l as usize] * lu[r as usize];
                lu[t as usize] -= product;
            }
            u = end;
        }
        lu.iter().all(|v| v.is_finite())
    }

    /// Solves `A x = b` in place; `b` is species-major (`b[i·ncells + c]`).
    pub fn solve(&self, b: &mut [T]) {
        debug_assert!(self.ok);
        let (nc, s, lu) = (self.ncells, &*self.pattern, &self.lu);
        if nc == 1 {
            for p in 0..s.n {
                let x = b[s.order[p]];
                for k in s.lower_start[p]..s.lower_start[p + 1] {
                    let change = lu[s.lower_slot[k]] * x;
                    b[s.lower_row[k]] -= change;
                }
            }
            for q in (0..s.n).rev() {
                let j = s.order[q];
                let x = b[j] / lu[s.diag[q]];
                b[j] = x;
                for k in s.ucol_start[q]..s.ucol_start[q + 1] {
                    let change = lu[s.ucol_slot[k]] * x;
                    b[s.ucol_row[k]] -= change;
                }
            }
            return;
        }
        // L y = b, over ascending pivot columns.
        for p in 0..s.n {
            let j = s.order[p] * nc;
            for k in s.lower_start[p]..s.lower_start[p + 1] {
                let (i, l) = (s.lower_row[k] * nc, s.lower_slot[k] * nc);
                for c in 0..nc {
                    let change = lu[l + c] * b[j + c];
                    b[i + c] -= change;
                }
            }
        }
        // U x = y, over descending pivot columns.
        for q in (0..s.n).rev() {
            let (j, d) = (s.order[q] * nc, s.diag[q] * nc);
            for c in 0..nc {
                b[j + c] = b[j + c] / lu[d + c];
            }
            for k in s.ucol_start[q]..s.ucol_start[q + 1] {
                let (i, us) = (s.ucol_row[k] * nc, s.ucol_slot[k] * nc);
                for c in 0..nc {
                    let change = lu[us + c] * b[j + c];
                    b[i + c] -= change;
                }
            }
        }
    }

    /// Solves `Aᵀ x = b` in place with the same factors: `Uᵀ` over
    /// ascending pivot columns, then `Lᵀ` over descending ones, as
    /// `dense_lu`'s transposed solve.
    pub fn solve_t(&self, b: &mut [T]) {
        debug_assert!(self.ok);
        let (nc, s, lu) = (self.ncells, &*self.pattern, &self.lu);
        for p in 0..s.n {
            let (j, d) = (s.order[p] * nc, s.diag[p] * nc);
            for c in 0..nc {
                b[j + c] = b[j + c] / lu[d + c];
            }
            for k in s.upper_start[p]..s.upper_start[p + 1] {
                let (i, us) = (s.upper_col[k] * nc, s.upper_slot[k] * nc);
                for c in 0..nc {
                    let change = lu[us + c] * b[j + c];
                    b[i + c] -= change;
                }
            }
        }
        for q in (0..s.n).rev() {
            let j = s.order[q] * nc;
            for k in s.lrow_start[q]..s.lrow_start[q + 1] {
                let (i, l) = (s.lrow_col[k] * nc, s.lrow_slot[k] * nc);
                for c in 0..nc {
                    let change = lu[l + c] * b[j + c];
                    b[i + c] -= change;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::BlockLu;
    use std::sync::Arc;

    /// A deterministic pseudo-random number in [-1, 1).
    fn rand(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// A sparse pattern of `n` variables with about `per_row` off-diagonals
    /// a row, and an elimination order that is not the leaf order.
    fn case(n: usize, per_row: usize, seed: u64) -> (Vec<(usize, usize)>, Vec<usize>) {
        let mut st = seed;
        let mut edges = Vec::new();
        for i in 0..n {
            for _ in 0..per_row {
                let j = ((rand(&mut st) + 1.0) / 2.0 * n as f64) as usize % n;
                edges.push((i, j));
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            let j = ((rand(&mut st) + 1.0) / 2.0 * (k + 1) as f64) as usize % (k + 1);
            order.swap(k, j);
        }
        (edges, order)
    }

    /// `ncells` blocks in `block_diagonal` storage with values on `edges`
    /// and a dominant diagonal.
    fn blocks(n: usize, ncells: usize, edges: &[(usize, usize)], seed: u64) -> Vec<f64> {
        let mut st = seed;
        let mut a = vec![0.0; ncells * n * n];
        for c in 0..ncells {
            for &(i, j) in edges {
                a[(i * n + j) * ncells + c] = rand(&mut st) * 10f64.powf(rand(&mut st));
            }
            for i in 0..n {
                a[(i * n + i) * ncells + c] = 8.0 + rand(&mut st);
            }
        }
        a
    }

    /// The blocks of `a` with rows and columns taken in `order`.
    fn permuted(a: &[f64], n: usize, ncells: usize, order: &[usize]) -> Vec<f64> {
        let mut out = vec![0.0; a.len()];
        for p in 0..n {
            for q in 0..n {
                for c in 0..ncells {
                    out[(p * n + q) * ncells + c] = a[(order[p] * n + order[q]) * ncells + c];
                }
            }
        }
        out
    }

    #[test]
    fn symbolic_fill_matches_a_boolean_dense_elimination() {
        let n = 30;
        let (edges, order) = case(n, 3, 7);
        let pattern = StaticBlockPattern::new(n, &order, edges.iter().copied()).unwrap();
        // A dense elimination of the nonzero structure, in elimination
        // positions: entry (i, j) is nonzero after pivot p when it was, or
        // when (i, p) and (p, j) both were.
        let mut position = vec![0; n];
        for (p, &v) in order.iter().enumerate() {
            position[v] = p;
        }
        let mut nz = vec![vec![false; n]; n];
        for (i, row) in nz.iter_mut().enumerate() {
            row[i] = true;
        }
        for &(i, j) in &edges {
            nz[position[i]][position[j]] = true;
        }
        for p in 0..n {
            for i in p + 1..n {
                for j in p + 1..n {
                    if nz[i][p] && nz[p][j] {
                        nz[i][j] = true;
                    }
                }
            }
        }
        let expected: BTreeSet<_> = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .filter(|&(i, j)| nz[i][j])
            .map(|(i, j)| (order[i], order[j]))
            .collect();
        let stored: BTreeSet<_> = pattern.entries().collect();
        assert_eq!(stored, expected);
        assert_eq!(pattern.len(), stored.len());
        assert!(pattern.len() < n * n);
    }

    /// The factorization and both solves equal `block_lu` with
    /// `pivot: false` on the permuted blocks, bit for bit.
    #[test]
    fn equals_block_lu_without_pivoting_in_the_same_order() {
        for (n, ncells, per_row, seed) in [
            (12, 1, 2, 1),
            (40, 3, 3, 2),
            (64, 5, 12, 3),
            (64, 1, 12, 5),
            (5, 2, 5, 4),
        ] {
            let (edges, order) = case(n, per_row, seed);
            let pattern =
                Arc::new(StaticBlockPattern::new(n, &order, edges.iter().copied()).unwrap());
            let a = blocks(n, ncells, &edges, seed + 10);
            let mut lu = StaticBlockLu::new(ncells, pattern.clone());
            assert!(lu.factor(&a));
            let mut dense = BlockLu::new(ncells, n, false);
            assert!(dense.factor(&permuted(&a, n, ncells, &order)));
            let mut st = seed;
            let b: Vec<f64> = (0..n * ncells).map(|_| rand(&mut st)).collect();
            // b in elimination order for the dense solve.
            let to_perm = |v: &[f64]| {
                let mut out = vec![0.0; v.len()];
                for p in 0..n {
                    out[p * ncells..(p + 1) * ncells]
                        .copy_from_slice(&v[order[p] * ncells..(order[p] + 1) * ncells]);
                }
                out
            };
            for transpose in [false, true] {
                let mut x = b.clone();
                let mut y = to_perm(&b);
                if transpose {
                    lu.solve_t(&mut x);
                    dense.solve_t(&mut y);
                } else {
                    lu.solve(&mut x);
                    dense.solve(&mut y);
                }
                let x = to_perm(&x);
                for k in 0..x.len() {
                    assert_eq!(
                        x[k].to_bits(),
                        y[k].to_bits(),
                        "n {n} transpose {transpose} entry {k}"
                    );
                }
            }
            // And the solution solves the system.
            let mut x = b.clone();
            lu.solve(&mut x);
            for c in 0..ncells {
                for i in 0..n {
                    let terms = (0..n).map(|j| a[(i * n + j) * ncells + c] * x[j * ncells + c]);
                    let size: f64 = terms.clone().map(f64::abs).sum();
                    let r: f64 = terms.sum::<f64>() - b[i * ncells + c];
                    assert!(r.abs() <= 1e-10 * size.max(1.0), "residual {r}");
                }
            }
        }
    }

    #[test]
    fn shifted_jacobian_uses_only_factor_slots() {
        use crate::linalg::{LinearSolver, MatrixStorage, Structure};
        let order = [1, 0, 2];
        let edges = [(0, 1), (1, 2)];
        let pattern = Arc::new(StaticBlockPattern::new(3, &order, edges).unwrap());
        for nc in [1, 4] {
            let mut j = MatrixStorage::static_block(nc, pattern.clone());
            let mut dense_j =
                MatrixStorage::zeros(Structure::BlockDiagonal { ncells: nc, n: 3 }, nc * 3);
            let mut mass = vec![false; nc * 3];
            mass[nc - 1] = true;
            for (i, k) in edges.into_iter().chain((0..3).map(|i| (i, i))) {
                for c in 0..nc {
                    let v = -((i + k + c + 1) as f64);
                    j.add(i * nc + c, k * nc + c, v);
                    dense_j.add(i * nc + c, k * nc + c, v);
                }
            }
            assert_eq!(j.data().len(), nc * pattern.len());
            assert!(j.data().len() < dense_j.data().len());
            let mut lu = LinearSolver::static_block(nc, pattern.clone());
            assert!(lu.factor_shifted(&j, None, 0.25, Some(&mass)));
            let mut dense_w = dense_j.clone();
            dense_w.shifted_negation_masked(&dense_j, 0.25, Some(&mass));
            let mut reference = LinearSolver::static_block(nc, pattern.clone());
            assert!(reference.factor(&dense_w));
            for transpose in [false, true] {
                let mut b = vec![1.0; nc * 3];
                let mut expected = b.clone();
                if transpose {
                    lu.solve_t(&mut b);
                    reference.solve_t(&mut expected);
                } else {
                    lu.solve(&mut b);
                    reference.solve(&mut expected);
                }
                assert!(b
                    .iter()
                    .zip(expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
    }

    #[test]
    fn finite_factors_can_give_an_inaccurate_solution() {
        let pattern = Arc::new(StaticBlockPattern::new(2, &[0, 1], [(0, 1), (1, 0)]).unwrap());
        let a = [2f64.powi(-54), 1.0, 1.0, 1.0];
        let mut lu = StaticBlockLu::new(1, pattern);
        assert!(lu.factor(&a));
        let mut x = [1.0, 0.0];
        lu.solve(&mut x);
        assert_eq!(x, [0.0, 1.0]);

        let mut pivoted = BlockLu::new(1, 2, true);
        assert!(pivoted.factor(&a));
        let mut x = [1.0, 0.0];
        pivoted.solve(&mut x);
        assert!((x[0] + 1.0).abs() < f64::EPSILON);
        assert!((x[1] - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn a_zero_or_nonfinite_pivot_fails() {
        let n = 4;
        let edges = [(0, 1), (1, 0), (2, 3), (3, 2), (1, 2)];
        let order = [3, 2, 1, 0];
        let pattern = Arc::new(StaticBlockPattern::new(n, &order, edges).unwrap());
        let mut a = blocks(n, 2, &edges, 5);
        let mut lu = StaticBlockLu::new(2, pattern);
        assert!(lu.factor(&a));
        // Cell 1's first pivot (variable 3) zero: the whole factorization fails.
        a[(3 * n + 3) * 2 + 1] = 0.0;
        assert!(!lu.factor(&a));
        a[(3 * n + 3) * 2 + 1] = f64::NAN;
        assert!(!lu.factor(&a));
        // A pivot that becomes zero by elimination: (2,2) − l·u = 0.
        let mut b = vec![0.0; n * n];
        for i in 0..n {
            b[i * n + i] = 1.0;
        }
        b[3 * n + 3] = 2.0;
        b[3 * n + 2] = 1.0;
        b[2 * n + 3] = 2.0;
        assert!(!lu.factor_one(&b));
        // A tiny pivot whose multiplier overflows.
        b[3 * n + 3] = 1e-300;
        b[2 * n + 3] = 1e300;
        b[3 * n + 2] = 1e300;
        assert!(!lu.factor_one(&b));
    }

    #[test]
    fn offsets_are_those_add_writes_to() {
        let pattern = Arc::new(StaticBlockPattern::new(3, &[2, 0, 1], [(0, 2), (1, 0)]).unwrap());
        let points = [(5, 0, 0), (4, 1, 5), (3, 2, 0), (7, 3, 3), (4, 1, 5)];
        let offsets = pattern.offsets(2, points.into_iter()).unwrap();
        for (&(k, row, col), &(source, at)) in points.iter().zip(&offsets) {
            let mut m = crate::linalg::MatrixStorage::<f64>::static_block(2, pattern.clone());
            m.add(row, col, 1.0);
            assert_eq!(source, k);
            assert_eq!(m.data().iter().position(|&v| v != 0.0), Some(at));
        }
        // Between two cells, and outside the pattern.
        assert!(pattern.offsets(2, [(0, 0, 1)].into_iter()).is_none());
        assert!(pattern.offsets(2, [(0, 2, 4)].into_iter()).is_none());
    }

    #[test]
    fn rejects_a_bad_order_or_entry() {
        assert!(StaticBlockPattern::new(3, &[0, 1], []).is_err());
        assert!(StaticBlockPattern::new(3, &[0, 1, 1], []).is_err());
        assert!(StaticBlockPattern::new(3, &[0, 1, 2], [(0, 3)]).is_err());
    }

    impl StaticBlockLu<f64> {
        /// Factors one block (row-major) into every cell.
        fn factor_one(&mut self, b: &[f64]) -> bool {
            let a: Vec<f64> = b
                .iter()
                .flat_map(|&v| std::iter::repeat_n(v, self.ncells))
                .collect();
            self.factor(&a)
        }
    }
}
