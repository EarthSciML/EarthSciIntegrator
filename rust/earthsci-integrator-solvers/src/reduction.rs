//! Sparse elimination for independent blocks reducible by rows with at most
//! one remaining off-diagonal. This includes a tridiagonal path, as well as
//! a path obtained by substituting diagnostic variables into its equations.

use crate::scalar::Scalar;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
struct Pivot {
    row: usize,
    next: Option<usize>,
    below: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct BlockReduction {
    order: Vec<Pivot>,
}

impl BlockReduction {
    pub(crate) fn size(&self) -> usize {
        self.order.len()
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
                next,
                below,
            });
        }
        (order.len() == n).then_some(Self { order })
    }

    /// A = L U, with a unit diagonal in U. Each pivot row has at most one
    /// remaining off-diagonal. Accept the diagonal if it is a largest entry in its
    /// remaining row or column. The caller can retry the original
    /// matrix with pivoted dense LU on any unsuccessful factorization.
    pub(crate) fn factor<T: Scalar>(&self, a: &mut [T], lanes: usize) -> bool {
        let n = self.order.len();
        let at = |i: usize, j: usize| (i * n + j) * lanes;
        for pivot in &self.order {
            let p = pivot.row;
            let diag = at(p, p);
            let Some(q) = pivot.next else {
                if a[diag..diag + lanes]
                    .iter()
                    .any(|&d| d == T::zero() || !d.is_finite())
                {
                    return false;
                }
                continue;
            };
            let upper = at(p, q);
            for lane in 0..lanes {
                let d = a[diag + lane];
                let v = a[upper + lane];
                if d == T::zero() || !d.is_finite() || !v.is_finite() {
                    return false;
                }
                let mag = d.to_f64().abs();
                if v.to_f64().abs() > mag
                    && pivot.below.iter().any(|&i| {
                        let z = a[at(i, p) + lane];
                        !z.is_finite() || z.to_f64().abs() > mag
                    })
                {
                    return false;
                }
                let ratio = v / d;
                if !ratio.is_finite() {
                    return false;
                }
                a[upper + lane] = ratio;
            }
            for &i in &pivot.below {
                let (ij, ip) = (at(i, q), at(i, p));
                for lane in 0..lanes {
                    let change = a[ip + lane] * a[upper + lane];
                    a[ij + lane] -= change;
                }
            }
        }
        true
    }

    pub(crate) fn solve<T: Scalar>(&self, a: &[T], lanes: usize, b: &mut [T]) {
        let at = |i: usize, j: usize| (i * self.order.len() + j) * lanes;
        for pivot in &self.order {
            let p = pivot.row;
            for c in 0..lanes {
                b[p * lanes + c] = b[p * lanes + c] / a[at(p, p) + c];
            }
            for &i in &pivot.below {
                for c in 0..lanes {
                    let change = a[at(i, p) + c] * b[p * lanes + c];
                    b[i * lanes + c] -= change;
                }
            }
        }
        for pivot in self.order.iter().rev() {
            let p = pivot.row;
            if let Some(q) = pivot.next {
                for c in 0..lanes {
                    let change = a[at(p, q) + c] * b[q * lanes + c];
                    b[p * lanes + c] -= change;
                }
            }
        }
    }

    pub(crate) fn solve_t<T: Scalar>(&self, a: &[T], lanes: usize, b: &mut [T]) {
        let at = |i: usize, j: usize| (i * self.order.len() + j) * lanes;
        for pivot in &self.order {
            let p = pivot.row;
            if let Some(q) = pivot.next {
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
            for c in 0..lanes {
                b[p * lanes + c] = b[p * lanes + c] / a[at(p, p) + c];
            }
        }
    }
}
