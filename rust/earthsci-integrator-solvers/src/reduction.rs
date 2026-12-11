//! Sparse elimination for independent blocks with a known structural pattern.
//!
//! The pattern is the union of all blocks' possible nonzero positions, fixed
//! for the life of the workspace, so the elimination order and the fill it
//! creates are worked out once, symbolically, and every factorization then
//! touches only those entries.
//!
//! Two orders are tried. First the original one: rows reducible with at most
//! one remaining off-diagonal, which covers a tridiagonal path and a path
//! obtained by substituting diagnostic variables into its equations; a block
//! that admits it is eliminated exactly as before. Otherwise a Markowitz
//! order, the pivot with the fewest (row × column) off-diagonals first, which
//! covers banded and bordered column blocks (a column's vertical velocity,
//! geopotential and temperature by level, with its column mass coupled to
//! every level), whose fill stays inside the band and the border. It is used
//! only when its arithmetic is well below a dense LU's.
//!
//! A factorization is accepted when partial pivoting would have taken every
//! pivot (no remaining entry below a pivot in its column is larger), the
//! stability of the pivoted dense LU it stands in for. Otherwise it is
//! accepted in double precision while its growth stays small: every product
//! `|l_ik · u_kj|` it formed within [`GROWTH`] times the block's largest entry.
//! A vertically implicit acoustic column needs that. Its geopotential,
//! eliminated into the vertical-velocity equation as WRF's own solver does,
//! is a pivot partial pivoting would swap away, yet its products stay
//! within a few tens of the block. When neither holds, the caller retries with
//! pivoted dense LU. A solve with weaker pivots also retries with dense LU
//! if its substitutions overflow.

use crate::linalg::lost_division;
use crate::scalar::Scalar;
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Debug, PartialEq, Eq)]
struct Pivot {
    row: usize,
    /// The columns of the pivot's row in U, beyond its diagonal, ascending.
    next: Vec<usize>,
    /// The rows below the pivot with an entry in its column, ascending.
    below: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockReduction {
    order: Vec<Pivot>,
    /// Flat positions `i·n + j`, with the original entries (including the
    /// diagonal) first, followed by the fill needed only by the factors.
    positions: Vec<usize>,
    entry_count: usize,
    /// Original entries form one run per row: diagonal first, then sorted
    /// off-diagonals. The last offset is the end of the original entries.
    entry_rows: Vec<usize>,
    slots: HashMap<usize, usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AcceptedReduction {
    PartialPivot,
    BoundedGrowth,
}

/// The largest `|l_ik · u_kj| / max|a|` accepted from a factorization whose
/// pivots partial pivoting would not all have taken. Gaussian elimination's
/// backward error is bounded by `γ_n |L||U|` (Higham, Accuracy and Stability
/// of Numerical Algorithms, 2nd ed., Thm 9.3). Bounding individual products
/// limits their contribution to each sum in that bound. The pivots can be far
/// smaller than their column: a column's geopotential eliminated into its
/// vertical-velocity equation, as WRF's acoustic solver does, has
/// multipliers of several hundred but products within a few tens of the
/// block's largest entry.
pub const GROWTH: f64 = 1e3;

/// The largest `|l_ik|` accepted from such a factorization. Bounding the
/// multiplier limits amplification in substitutions even when the products
/// in the factorization are small. A 40-level acoustic column's
/// multipliers reach about 2e4.
pub const MULTIPLIER: f64 = 1e8;

/// Divisions and multiply-adds of one pivot's elimination, per lane.
fn pivot_cost(below: usize, next: usize) -> u128 {
    below as u128 * (next as u128 + 1)
}

impl BlockReduction {
    /// The block size `n`.
    pub fn size(&self) -> usize {
        self.order.len()
    }

    /// Operations of one block's factorization, saturated at `usize::MAX`.
    pub fn cost(&self) -> usize {
        let count = self
            .order
            .iter()
            .map(|p| pivot_cost(p.below.len(), p.next.len()))
            .sum::<u128>();
        usize::try_from(count).unwrap_or(usize::MAX)
    }

    /// The flat positions of the original matrix's structural entries.
    pub fn entries(&self) -> &[usize] {
        &self.positions[..self.entry_count]
    }

    /// The flat positions `i·n + j` the factorization reads or writes.
    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// The slot of the original entry `(row, col)`, the diagonal included.
    pub fn entry_slot(&self, row: usize, col: usize) -> Option<usize> {
        let n = self.size();
        if row >= n || col >= n {
            return None;
        }
        let first = self.entry_rows[row];
        if row == col {
            return Some(first);
        }
        let start = first + 1;
        self.positions[start..self.entry_rows[row + 1]]
            .binary_search(&(row * n + col))
            .ok()
            .map(|offset| start + offset)
    }

    /// The slot of any position the factorization reads or writes, fill
    /// included.
    pub fn slot(&self, row: usize, col: usize) -> Option<usize> {
        self.slots.get(&(row * self.size() + col)).copied()
    }

    /// The elimination, in order: each pivot's row, the columns of its row
    /// in U beyond the diagonal, and the rows below it with an entry in its
    /// column (both ascending). [`Self::factor`] and [`Self::solve`] take
    /// them in this order, a backend that reproduces them can too.
    pub fn pivots(&self) -> impl Iterator<Item = (usize, &[usize], &[usize])> {
        self.order
            .iter()
            .map(|p| (p.row, p.next.as_slice(), p.below.as_slice()))
    }

    fn new(n: usize, order: Vec<Pivot>, mut positions: Vec<usize>, entry_rows: Vec<usize>) -> Self {
        let entry_count = positions.len();
        let mut fill = BTreeSet::new();
        for p in &order {
            for &i in &p.below {
                fill.extend(p.next.iter().map(|&q| i * n + q));
            }
        }
        for k in &positions {
            fill.remove(k);
        }
        positions.extend(fill);
        let slots = positions
            .iter()
            .enumerate()
            .map(|(slot, &k)| (k, slot))
            .collect();
        Self {
            order,
            positions,
            entry_count,
            entry_rows,
            slots,
        }
    }

    /// Construct from the union of all blocks' possible nonzero positions.
    /// Shifting by a diagonal leaves this off-diagonal pattern unchanged.
    pub fn from_pattern(n: usize, edges: impl IntoIterator<Item = (usize, usize)>) -> Option<Self> {
        if n < 3 {
            return None;
        }
        n.checked_mul(n)?;
        let mut rows = vec![BTreeSet::new(); n];
        let mut columns = vec![BTreeSet::new(); n];
        for (i, j) in edges {
            if i >= n || j >= n {
                return None;
            }
            if i != j {
                rows[i].insert(j);
                columns[j].insert(i);
            }
        }
        let mut entries = Vec::new();
        let mut entry_rows = Vec::with_capacity(n + 1);
        for (i, row) in rows.iter().enumerate() {
            entry_rows.push(entries.len());
            entries.push(i * n + i);
            entries.extend(row.iter().map(|&j| i * n + j));
        }
        entry_rows.push(entries.len());
        if rows.iter().any(|row| row.len() <= 1) {
            if let Some(order) = Self::path_order(n, rows.clone(), columns.clone()) {
                return Some(Self::new(n, order, entries, entry_rows));
            }
        }
        Self::markowitz_order(n, rows, columns)
            .map(|order| Self::new(n, order, entries, entry_rows))
    }

    /// The order of rows with at most one remaining off-diagonal, or `None`
    /// when the block does not reduce that way.
    fn path_order(
        n: usize,
        mut rows: Vec<BTreeSet<usize>>,
        mut columns: Vec<BTreeSet<usize>>,
    ) -> Option<Vec<Pivot>> {
        let mut ready: BTreeSet<_> = rows
            .iter()
            .enumerate()
            .filter(|(_, cols)| cols.len() <= 1)
            .map(|(i, cols)| (cols.len(), i))
            .collect();
        let mut order = Vec::with_capacity(n);
        while let Some((_, p)) = ready.pop_first() {
            let next = rows[p].first().copied();
            if let Some(q) = next {
                columns[q].remove(&p);
            }
            let below: Vec<_> = std::mem::take(&mut columns[p]).into_iter().collect();
            for &i in &below {
                ready.remove(&(rows[i].len(), i));
                rows[i].remove(&p);
                if let Some(q) = next.filter(|&q| q != i) {
                    rows[i].insert(q);
                    columns[q].insert(i);
                }
                if rows[i].len() <= 1 {
                    ready.insert((rows[i].len(), i));
                }
            }
            order.push(Pivot {
                row: p,
                next: next.into_iter().collect(),
                below,
            });
        }
        (order.len() == n).then_some(order)
    }

    /// Diagonal pivots in Markowitz order: at each step the remaining row
    /// `p` with the least `|row p| · |column p|` (off-diagonals of the
    /// active submatrix), then the fewer row entries, then the lower index.
    /// Eliminating `p` adds `p`'s row pattern to every row below it in `p`'s
    /// column (the fill).
    fn markowitz_order(
        n: usize,
        mut rows: Vec<BTreeSet<usize>>,
        mut columns: Vec<BTreeSet<usize>>,
    ) -> Option<Vec<Pivot>> {
        let width = n as u128;
        let mut budget = width.pow(3) / 6;
        let dense_cost = (width - 1) * width * (width + 1) / 3;
        let missing = width * (width - 1) - rows.iter().map(|row| row.len() as u128).sum::<u128>();
        // An absent entry can save at most n operations at the pivot that
        // removes its row or column. Elimination can add, but not remove,
        // entries of the remaining pattern. Reject dense patterns up front.
        if dense_cost.saturating_sub(missing * width) > budget {
            return None;
        }
        let mut done = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for _ in 0..n {
            let p = (0..n)
                .filter(|&i| !done[i])
                .min_by_key(|&i| (rows[i].len() * columns[i].len(), rows[i].len(), i))
                .expect("a remaining row");
            budget = budget.checked_sub(pivot_cost(columns[p].len(), rows[p].len()))?;
            done[p] = true;
            let next: Vec<_> = std::mem::take(&mut rows[p]).into_iter().collect();
            for &q in &next {
                columns[q].remove(&p);
            }
            let below: Vec<_> = std::mem::take(&mut columns[p]).into_iter().collect();
            for &i in &below {
                rows[i].remove(&p);
                for &q in next.iter().filter(|&&q| q != i) {
                    if rows[i].insert(q) {
                        columns[q].insert(i);
                    }
                }
            }
            order.push(Pivot {
                row: p,
                next,
                below,
            });
        }
        Some(order)
    }

    /// A = L U, with a unit diagonal in L. Keep the upper entries unscaled
    /// so their contribution can be subtracted before division in the solve.
    /// The factorization is accepted when partial pivoting would have taken
    /// every pivot, or, in double precision, when products `|l_ik · u_kj|`
    /// stay within [`GROWTH`] times the block's largest entry, lane by lane,
    /// and its multipliers within [`MULTIPLIER`]; neither test changes the
    /// arithmetic. Otherwise it returns `None` and the caller
    /// retries the original matrix with pivoted dense LU.
    ///
    /// Every entry of the active matrix is checked once, when it is a
    /// pivot's diagonal, one of its upper entries, or an entry below it, so
    /// a non-finite value anywhere in the factors returns `None`.
    pub(crate) fn factor<T: Scalar>(&self, a: &mut [T], lanes: usize) -> Option<AcceptedReduction> {
        let at = |i: usize, j: usize| self.slots[&(i * self.size() + j)] * lanes;
        let allow_growth = T::EPSILON <= f64::EPSILON;
        let mut scale = Vec::new();
        if allow_growth {
            scale.resize(lanes, 0.0f64);
            for k in 0..self.entry_count {
                for (lane, s) in scale.iter_mut().enumerate() {
                    *s = s.max(a[k * lanes + lane].to_f64().abs());
                }
            }
        }
        let mut grown = vec![0.0f64; scale.len()];
        let mut partial = true;
        for pivot in &self.order {
            let p = pivot.row;
            let diag = at(p, p);
            if a[diag..diag + lanes]
                .iter()
                .any(|&d| d == T::zero() || !d.is_finite())
                || pivot
                    .next
                    .iter()
                    .any(|&q| a[at(p, q)..at(p, q) + lanes].iter().any(|v| !v.is_finite()))
            {
                return None;
            }
            for &i in &pivot.below {
                let ip = at(i, p);
                for lane in 0..lanes {
                    let d = a[diag + lane];
                    let z = a[ip + lane];
                    if !z.is_finite() {
                        return None;
                    }
                    let weak = z.to_f64().abs() > d.to_f64().abs();
                    if weak {
                        if !allow_growth {
                            return None;
                        }
                        partial = false;
                    }
                    let multiplier = z / d;
                    if (z != T::zero() && multiplier == T::zero())
                        || (weak && multiplier.to_f64().abs() > MULTIPLIER)
                    {
                        return None;
                    }
                    a[ip + lane] = multiplier;
                }
                // q == i is row i's diagonal: updated, though the pattern
                // leaves diagonals implicit.
                for &q in &pivot.next {
                    let (iq, pq) = (at(i, q), at(p, q));
                    for lane in 0..lanes {
                        let d = a[ip + lane] * a[pq + lane];
                        if allow_growth {
                            grown[lane] = grown[lane].max(d.to_f64().abs());
                        }
                        a[iq + lane] -= d;
                    }
                }
            }
        }
        if partial {
            Some(AcceptedReduction::PartialPivot)
        } else if grown.iter().zip(&scale).all(|(g, s)| *g <= GROWTH * s) {
            Some(AcceptedReduction::BoundedGrowth)
        } else {
            None
        }
    }

    pub(crate) fn solve<T: Scalar>(&self, a: &[T], lanes: usize, b: &mut [T]) {
        let at = |i: usize, j: usize| self.slots[&(i * self.size() + j)] * lanes;
        for pivot in &self.order {
            let p = pivot.row;
            for &i in &pivot.below {
                let ip = at(i, p);
                for c in 0..lanes {
                    let change = a[ip + c] * b[p * lanes + c];
                    b[i * lanes + c] -= change;
                }
            }
        }
        for pivot in self.order.iter().rev() {
            let p = pivot.row;
            for &q in &pivot.next {
                let pq = at(p, q);
                for c in 0..lanes {
                    let change = a[pq + c] * b[q * lanes + c];
                    b[p * lanes + c] -= change;
                }
            }
            let diag = at(p, p);
            for c in 0..lanes {
                b[p * lanes + c] = b[p * lanes + c] / a[diag + c];
            }
        }
    }

    pub(crate) fn solve_t<T: Scalar>(&self, a: &[T], lanes: usize, b: &mut [T]) -> bool {
        let mut exact = true;
        let at = |i: usize, j: usize| self.slots[&(i * self.size() + j)] * lanes;
        for pivot in &self.order {
            let p = pivot.row;
            let diag = at(p, p);
            for c in 0..lanes {
                let entry = b[p * lanes + c];
                let result = entry / a[diag + c];
                exact &= !lost_division(entry, result);
                b[p * lanes + c] = result;
            }
            for &q in &pivot.next {
                let pq = at(p, q);
                for c in 0..lanes {
                    let change = a[pq + c] * b[p * lanes + c];
                    b[q * lanes + c] -= change;
                }
            }
        }
        for pivot in self.order.iter().rev() {
            let p = pivot.row;
            for &i in &pivot.below {
                let ip = at(i, p);
                for c in 0..lanes {
                    let change = a[ip + c] * b[i * lanes + c];
                    b[p * lanes + c] -= change;
                }
            }
        }
        exact
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_slots_exclude_elimination_fill_and_missing_entries() {
        let n = 8;
        let edges = (0..n).flat_map(|i| [(i, (i + 1) % n), (i, (i + n - 1) % n)]);
        let pattern = BlockReduction::from_pattern(n, edges).unwrap();
        assert!(pattern.positions().len() > pattern.entries().len());
        for i in 0..n {
            for j in 0..n {
                let slot = pattern.entries().iter().position(|&p| p == i * n + j);
                assert_eq!(pattern.entry_slot(i, j), slot);
            }
        }
        assert_eq!(pattern.entry_slot(n, 0), None);
        assert_eq!(pattern.entry_slot(0, n), None);
    }

    #[test]
    fn markowitz_budget_accepts_a_large_sparse_ring() {
        // The path order cannot begin. n³ is 2³³, so this width also
        // exercises the budget when built for a 32-bit target.
        let n = 2048;
        let edges = (0..n).flat_map(|i| [(i, (i + n - 1) % n), (i, (i + 1) % n)]);
        let reduction = BlockReduction::from_pattern(n, edges).unwrap();
        assert!(reduction.cost() < 6 * n);
    }

    #[test]
    fn markowitz_budget_rejects_a_nearly_dense_pattern() {
        let n = 64;
        let edges = (0..n).flat_map(|i| {
            (0..n)
                .filter(move |&j| j != (i + 1) % n)
                .map(move |j| (i, j))
        });
        assert!(BlockReduction::from_pattern(n, edges).is_none());
    }
}
