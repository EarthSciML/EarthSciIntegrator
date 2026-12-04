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
//! accepted while its growth stays small: every product `|l_ik · u_kj|` it
//! formed within [`GROWTH`] times the block's largest entry, which bounds
//! its backward error. A vertically implicit acoustic column needs that: its
//! geopotential, eliminated into the vertical-velocity equation as WRF's
//! own solver does, is a pivot partial pivoting would swap away, yet its
//! products stay within a few tens of the block. When neither holds,
//! `factor` returns `false` and the caller retries the original matrix with
//! pivoted dense LU.

use crate::scalar::Scalar;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
struct Pivot {
    row: usize,
    /// The columns of the pivot's row in U, beyond its diagonal, ascending.
    next: Vec<usize>,
    /// The rows below the pivot with an entry in its column, ascending.
    below: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct BlockReduction {
    order: Vec<Pivot>,
    /// The flat positions `i·n + j` of the pattern, diagonal included: where
    /// a block's largest entry is found.
    entries: Vec<usize>,
    /// The flat positions the factorization reads or writes (the pattern and
    /// its fill), ascending: all a factorization needs copied in.
    touched: Vec<usize>,
}

/// The largest `|l_ik · u_kj| / max|a|` accepted from a factorization whose
/// pivots partial pivoting would not all have taken. Gaussian elimination's
/// backward error is bounded by `γ_n |L||U|` (Higham, Accuracy and Stability
/// of Numerical Algorithms, 2nd ed., Thm 9.3), so bounding the products
/// bounds the backward error relative to the block by about `n·ε·GROWTH`,
/// 1e-11 for a 120-unknown column. The pivots such an order takes can be far
/// smaller than their column: a column's geopotential eliminated into its
/// vertical-velocity equation, as WRF's acoustic solver does, has
/// multipliers of several hundred but products within a few tens of the
/// block's largest entry.
pub const GROWTH: f64 = 1e3;

/// The largest `|l_ik|` accepted from such a factorization, which keeps its
/// substitutions within range: the transposed solve divides by a pivot
/// before it subtracts, so a pivot far smaller than its column can overflow
/// there even when its products are small. A 40-level acoustic column's
/// multipliers reach about 2e4.
pub const MULTIPLIER: f64 = 1e8;

/// Multiply-adds of the elimination, per lane: what a dense LU of an
/// `n × n` block needs is about `n³ / 3`.
fn cost(order: &[Pivot]) -> usize {
    order
        .iter()
        .map(|p| p.below.len() * (p.next.len() + 1))
        .sum()
}

impl BlockReduction {
    pub(crate) fn size(&self) -> usize {
        self.order.len()
    }

    /// Multiply-adds of one block's factorization (diagnostics).
    pub fn cost(&self) -> usize {
        cost(&self.order)
    }

    /// The flat positions `i·n + j` the factorization reads or writes.
    pub(crate) fn touched(&self) -> &[usize] {
        &self.touched
    }

    fn new(n: usize, order: Vec<Pivot>, entries: Vec<usize>) -> Self {
        let mut touched: BTreeSet<usize> = entries.iter().copied().collect();
        for p in &order {
            touched.extend(p.next.iter().map(|&q| p.row * n + q));
            for &i in &p.below {
                touched.insert(i * n + p.row);
                touched.extend(p.next.iter().map(|&q| i * n + q));
            }
        }
        Self {
            order,
            entries,
            touched: touched.into_iter().collect(),
        }
    }

    /// Construct from the union of all blocks' possible nonzero positions.
    /// Shifting by a diagonal leaves this off-diagonal pattern unchanged.
    pub fn from_pattern(n: usize, edges: impl IntoIterator<Item = (usize, usize)>) -> Option<Self> {
        if n < 3 {
            return None;
        }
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
        let entries = (0..n)
            .flat_map(|i| {
                let row = &rows[i];
                std::iter::once(i * n + i).chain(row.iter().map(move |&j| i * n + j))
            })
            .collect();
        if let Some(order) = Self::path_order(n, rows.clone(), columns.clone()) {
            return Some(Self::new(n, order, entries));
        }
        let order = Self::markowitz_order(n, rows, columns);
        // A banded or bordered block costs O(n·band²); a pattern that fills
        // in towards dense is left to the dense LU, which is no slower.
        (cost(&order) * 6 <= n * n * n).then(|| Self::new(n, order, entries))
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
    ) -> Vec<Pivot> {
        let mut done = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for _ in 0..n {
            let p = (0..n)
                .filter(|&i| !done[i])
                .min_by_key(|&i| (rows[i].len() * columns[i].len(), rows[i].len(), i))
                .expect("a remaining row");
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
        order
    }

    /// A = L U, with a unit diagonal in L. Keep the upper entries unscaled
    /// so their contribution can be subtracted before division in the solve.
    /// The factorization is accepted when partial pivoting would have taken
    /// every pivot, or else when its products `|l_ik · u_kj|` stay within
    /// [`GROWTH`] times the block's largest entry, lane by lane, and its
    /// multipliers within [`MULTIPLIER`]; neither test changes the
    /// arithmetic. Otherwise it returns `false` and the caller
    /// retries the original matrix with pivoted dense LU.
    ///
    /// Every entry of the active matrix is checked once, when it is a
    /// pivot's diagonal, one of its upper entries, or an entry below it, so
    /// a non-finite value anywhere in the factors returns `false`.
    pub(crate) fn factor<T: Scalar>(&self, a: &mut [T], lanes: usize) -> bool {
        let n = self.order.len();
        let at = |i: usize, j: usize| (i * n + j) * lanes;
        let mut scale = vec![0.0f64; lanes];
        for &k in &self.entries {
            for (lane, s) in scale.iter_mut().enumerate() {
                *s = s.max(a[k * lanes + lane].to_f64().abs());
            }
        }
        let mut grown = vec![0.0f64; lanes];
        let mut partial = true;
        let mut largest = 0.0f64;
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
                return false;
            }
            for &i in &pivot.below {
                let ip = at(i, p);
                for lane in 0..lanes {
                    let d = a[diag + lane];
                    let z = a[ip + lane];
                    if !z.is_finite() {
                        return false;
                    }
                    if z.to_f64().abs() > d.to_f64().abs() {
                        partial = false;
                    }
                    let multiplier = z / d;
                    if z != T::zero() && multiplier == T::zero() {
                        return false;
                    }
                    largest = largest.max(multiplier.to_f64().abs());
                    a[ip + lane] = multiplier;
                }
                // q == i is row i's diagonal: updated, though the pattern
                // leaves diagonals implicit.
                for &q in &pivot.next {
                    let (iq, pq) = (at(i, q), at(p, q));
                    for lane in 0..lanes {
                        let d = a[ip + lane] * a[pq + lane];
                        grown[lane] = grown[lane].max(d.to_f64().abs());
                        a[iq + lane] -= d;
                    }
                }
            }
        }
        partial
            || (largest <= MULTIPLIER && grown.iter().zip(&scale).all(|(g, s)| *g <= GROWTH * s))
    }

    pub(crate) fn solve<T: Scalar>(&self, a: &[T], lanes: usize, b: &mut [T]) {
        let at = |i: usize, j: usize| (i * self.order.len() + j) * lanes;
        for pivot in &self.order {
            let p = pivot.row;
            for &i in &pivot.below {
                for c in 0..lanes {
                    let change = a[at(i, p) + c] * b[p * lanes + c];
                    b[i * lanes + c] -= change;
                }
            }
        }
        for pivot in self.order.iter().rev() {
            let p = pivot.row;
            for &q in &pivot.next {
                for c in 0..lanes {
                    let change = a[at(p, q) + c] * b[q * lanes + c];
                    b[p * lanes + c] -= change;
                }
            }
            for c in 0..lanes {
                b[p * lanes + c] = b[p * lanes + c] / a[at(p, p) + c];
            }
        }
    }

    pub(crate) fn solve_t<T: Scalar>(&self, a: &[T], lanes: usize, b: &mut [T]) {
        let at = |i: usize, j: usize| (i * self.order.len() + j) * lanes;
        for pivot in &self.order {
            let p = pivot.row;
            for c in 0..lanes {
                b[p * lanes + c] = b[p * lanes + c] / a[at(p, p) + c];
            }
            for &q in &pivot.next {
                for c in 0..lanes {
                    let change = a[at(p, q) + c] * b[p * lanes + c];
                    b[q * lanes + c] -= change;
                }
            }
        }
        for pivot in self.order.iter().rev() {
            let p = pivot.row;
            for &i in &pivot.below {
                for c in 0..lanes {
                    let change = a[at(i, p) + c] * b[i * lanes + c];
                    b[p * lanes + c] -= change;
                }
            }
        }
    }
}
