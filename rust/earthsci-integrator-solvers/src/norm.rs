//! The error norm (spec/methods.md §7).

use crate::scalar::Scalar;

/// Error tolerances of a leaf, per entry of its state vector.
#[derive(Debug, Clone)]
pub struct Tolerances {
    /// `abstol_j`, indexed by the leaf's state vector.
    pub abstol: Vec<f64>,
    /// `reltol`.
    pub reltol: f64,
    /// The entries left out of the norm (spec/methods.md §7, D213): the
    /// pure outputs of the leaf, `true` at each; empty when none is. A
    /// left-out entry takes no part in the sum or in its count `N`.
    pub skip: Vec<bool>,
}

impl Tolerances {
    /// Tolerances over every entry.
    pub fn new(abstol: Vec<f64>, reltol: f64) -> Tolerances {
        Tolerances {
            abstol,
            reltol,
            skip: Vec::new(),
        }
    }

    /// Whether entry `j` is in the norm.
    #[inline]
    pub fn counts(&self, j: usize) -> bool {
        !self.skip.get(j).copied().unwrap_or(false)
    }

    /// The number of entries in the norm, of `n`.
    pub fn count(&self, n: usize) -> usize {
        (0..n).filter(|&j| self.counts(j)).count()
    }
}

/// The scaled RMS error norm of spec/methods.md §7:
/// `sc_j = abstol_j + reltol·max(|u_{n,j}|, |u_{n+1,j}|)`,
/// `E = sqrt((1/N) Σ_j (e_j/sc_j)^2)`, over every entry of the leaf's
/// state vector in ascending order but those `tol.skip` leaves out (D213),
/// `N` their number: the sum and `N` are those of the leaf without them.
/// A non-finite error or new value at a left-out entry makes the norm NaN.
///
/// Everything is computed in f64 (D13), summed sequentially in DOF order
/// with no reordering or fused multiply-add (D10). `e`, `un`, `unew` and the
/// tolerances are indexed alike, by the leaf's state vector.
pub fn error_norm<T: Scalar>(e: &[f64], un: &[T], unew: &[T], tol: &Tolerances) -> f64 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    let mut finite = true;
    for (j, (((&ej, u0), u1), &at)) in e.iter().zip(un).zip(unew).zip(&tol.abstol).enumerate() {
        if !tol.counts(j) {
            // Left out of the sum, but a non-finite error or new value
            // still makes the norm NaN, which rejects the step (§7).
            finite &= ej.is_finite() && u1.to_f64().is_finite();
            continue;
        }
        let m = u0.to_f64().abs().max(u1.to_f64().abs());
        let sc = at + tol.reltol * m;
        let r = ej / sc;
        sum += r * r;
        n += 1;
    }
    if !finite {
        return f64::NAN;
    }
    (sum / n.max(1) as f64).sqrt()
}

/// The plain RMS norm `sqrt((1/N) Σ x_j^2)` over `dofs`, used by the first-step
/// algorithm (spec/methods.md §9).
pub fn rms_norm(x: impl Iterator<Item = f64>, n: usize) -> f64 {
    let mut sum = 0.0f64;
    for v in x {
        sum += v * v;
    }
    (sum / n.max(1) as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_of_two_components() {
        let tol = Tolerances::new(vec![1e-6, 1.0], 1e-3);
        let un = [1.0f64, 5.0];
        let unew = [2.0f64, 5.0];
        let e = [1e-3, 0.5];
        let n = error_norm(&e, &un, &unew, &tol);
        let sc0 = 1e-6 + 1e-3 * 2.0;
        let sc1 = 1.0 + 1e-3 * 5.0;
        let sum = (1e-3 / sc0) * (1e-3 / sc0) + (0.5 / sc1) * (0.5 / sc1);
        assert_eq!(n, (sum / 2.0f64).sqrt());
    }

    #[test]
    fn skipped_entries_leave_the_norm_as_without_them() {
        let mut tol = Tolerances::new(vec![1e-6, 1e-9, 1.0], 1e-3);
        tol.skip = vec![false, true, false];
        let n = error_norm(
            &[1e-3, 7.0, 0.5],
            &[1.0f64, 3.0, 5.0],
            &[2.0f64, 4.0, 5.0],
            &tol,
        );
        let without = error_norm(
            &[1e-3, 0.5],
            &[1.0f64, 5.0],
            &[2.0f64, 5.0],
            &Tolerances::new(vec![1e-6, 1.0], 1e-3),
        );
        assert_eq!(n.to_bits(), without.to_bits());
    }

    #[test]
    fn a_non_finite_skipped_entry_makes_the_norm_nan() {
        let mut tol = Tolerances::new(vec![1e-6, 1e-9, 1.0], 1e-3);
        tol.skip = vec![false, true, false];
        for (e1, u1) in [(f64::NAN, 4.0), (1.0, f64::INFINITY), (f64::INFINITY, 4.0)] {
            let n = error_norm(
                &[1e-3, e1, 0.5],
                &[1.0f64, 3.0, 5.0],
                &[2.0f64, u1, 5.0],
                &tol,
            );
            assert!(n.is_nan(), "{e1} {u1}: {n}");
        }
    }
}
