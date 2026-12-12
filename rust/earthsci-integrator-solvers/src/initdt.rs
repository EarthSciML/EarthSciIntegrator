//! The first step (spec/methods.md §9): OrdinaryDiffEqCore's
//! `_ode_initdt_oop` (`src/initdt.jl:354-468`), computed in f64.

use crate::norm::{rms_norm, Tolerances};
use crate::scalar::{eps_f64, next_up, Scalar};
use crate::RhsFn;

/// Inputs of the first-step algorithm.
pub struct InitDtInput<'a, T> {
    pub u0: &'a [T],
    pub t0: f64,
    pub dtmin: f64,
    pub dtmax: f64,
    pub tol: &'a Tolerances,
    /// The method's `order`.
    pub order: u32,
    /// The size below which the estimate does not trust `d0/d1` (steps 2
    /// and 6 of spec/methods.md §9): `1e-6`, a time, for a leaf, as in
    /// OrdinaryDiffEqCore; a grouped subcycle's first pair scales it by its
    /// interval (§18.3, D211).
    pub small: f64,
}

/// Computes the first step, its norms over the entries of the leaf's state
/// vector `u0` that `tol` counts (all but its pure outputs, D213).
/// `f(out, u, t)` overwrites `out` with the leaf's right-hand side. Returns
/// the step and the number of `f` evaluations (2, or 1 when the first
/// evaluation has a NaN). The step is NaN when the second evaluation has a
/// NaN, as OrdinaryDiffEqCore's `max` and `min` propagate it
/// (spec/methods.md §9 step 6).
pub fn initial_dt<T: Scalar>(inp: &InitDtInput<'_, T>, f: &mut RhsFn<'_, T>) -> (f64, usize) {
    let n = inp.u0.len();
    let u0 = inp.u0;
    // The entries of the norms, ascending.
    let d: Vec<usize> = (0..n).filter(|&j| inp.tol.counts(j)).collect();
    let nd = d.len();
    // 1. sk_j = abstol_j + |u0_j| reltol.
    let sk: Vec<f64> = (0..n)
        .map(|j| inp.tol.abstol[j] + u0[j].to_f64().abs() * inp.tol.reltol)
        .collect();
    let d0 = rms_norm(d.iter().map(|&j| u0[j].to_f64() / sk[j]), nd);
    let mut f0 = vec![T::zero(); n];
    f(&mut f0, u0, inp.t0);
    let d1 = rms_norm(d.iter().map(|&j| f0[j].to_f64() / sk[j]), nd);
    // 2.
    let dtmin = next_up(inp.dtmin.max(eps_f64(inp.t0)));
    let smalldt = dtmin.max(inp.small);
    // 3.
    if d.iter().any(|&j| f0[j].to_f64().is_nan()) || d1.is_nan() {
        return (dtmin, 1);
    }
    // 4. OrdinaryDiffEq computes (d0/d1)/100; spec/methods.md §9 writes
    // d0/(100 d1). We follow OrdinaryDiffEq's arithmetic order.
    let mut dt0 = if d0 < 1e-5 || d1 < 1e-5 {
        smalldt
    } else {
        (d0 / d1) / 100.0
    };
    dt0 = dt0.min(inp.dtmax);
    // 5.
    let h0 = T::from_f64(dt0);
    let u1: Vec<T> = (0..n).map(|j| u0[j] + h0 * f0[j]).collect();
    let mut f1 = vec![T::zero(); n];
    f(&mut f1, &u1, inp.t0 + dt0);
    if d.iter().all(|&j| f0[j] == f1[j]) {
        return (dtmin.max(100.0 * dt0), 2);
    }
    // 6.
    let d2 = rms_norm(
        d.iter().map(|&j| (f1[j].to_f64() - f0[j].to_f64()) / sk[j]),
        nd,
    ) / dt0;
    // Julia's `max` propagates a NaN, where `f64::max` would drop it; a
    // NaN step then comes out of step 7's `min` and `max` too.
    if d2.is_nan() {
        return (f64::NAN, 2);
    }
    let m = d1.max(d2);
    let dt1 = if m <= 1e-15 {
        smalldt.max(dt0 * 1e-3)
    } else {
        10.0f64.powf(-(2.0 + m.log10()) / inp.order as f64)
    };
    // 7.
    (dtmin.max((100.0 * dt0).min(dt1).min(inp.dtmax)), 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_first_step_is_reasonable() {
        let tol = Tolerances::new(vec![1e-8], 1e-6);
        let u0 = [1.0f64];
        let inp = InitDtInput {
            u0: &u0,
            t0: 0.0,
            dtmin: 0.0,
            dtmax: 10.0,
            tol: &tol,
            order: 5,
            small: 1e-6,
        };
        let (h, nf) = initial_dt(&inp, &mut |out: &mut [f64], u: &[f64], _t| out[0] = -u[0]);
        assert_eq!(nf, 2);
        assert!(h > 1e-4 && h < 1.0, "{h}");
    }

    #[test]
    fn a_skipped_entry_leaves_the_first_step_as_without_it() {
        // Entry 1 integrates entry 0 (a pure output): the first step is the
        // one of entry 0 alone, bit for bit.
        let mut tol = Tolerances::new(vec![1e-8, 1e-12], 1e-6);
        tol.skip = vec![false, true];
        let u0 = [1.0f64, 0.0];
        let inp = InitDtInput {
            u0: &u0,
            t0: 0.0,
            dtmin: 0.0,
            dtmax: 10.0,
            tol: &tol,
            order: 5,
            small: 1e-6,
        };
        let two = initial_dt(&inp, &mut |out: &mut [f64], u: &[f64], _t| {
            out[0] = -u[0];
            out[1] = 3.0 * u[0] * u[0];
        });
        let one_tol = Tolerances::new(vec![1e-8], 1e-6);
        let u1 = [1.0f64];
        let one = initial_dt(
            &InitDtInput {
                u0: &u1,
                tol: &one_tol,
                ..inp
            },
            &mut |out: &mut [f64], u: &[f64], _t| out[0] = -u[0],
        );
        assert_eq!(two.0.to_bits(), one.0.to_bits());
    }

    /// A NaN in the second evaluation makes the estimate NaN, as in Julia
    /// and OrdinaryDiffEqCore; one in the first returns the least step.
    #[test]
    fn nan_evaluations() {
        let tol = Tolerances::new(vec![1e-8], 1e-6);
        let u0 = [1.0f64];
        let inp = InitDtInput {
            u0: &u0,
            t0: 2.0,
            dtmin: 0.0,
            dtmax: 10.0,
            tol: &tol,
            order: 2,
            small: 1e-6,
        };
        let (h, nf) = initial_dt(&inp, &mut |out: &mut [f64], u: &[f64], _t| {
            out[0] = if u[0] == 1.0 { -u[0] } else { f64::NAN }
        });
        assert_eq!(nf, 2);
        assert!(h.is_nan(), "{h}");
        let (h, nf) = initial_dt(&inp, &mut |out: &mut [f64], _u: &[f64], _t| {
            out[0] = f64::NAN
        });
        assert_eq!(nf, 1);
        assert_eq!(h, next_up(eps_f64(2.0)));
    }

    /// `small` scales the near-steady estimate (steps 2 and 6).
    #[test]
    fn small_scales_the_near_steady_estimate() {
        let tol = Tolerances::new(vec![1e-8], 1e-6);
        let u0 = [0.0f64];
        let est = |small: f64| {
            let inp = InitDtInput {
                u0: &u0,
                t0: 0.0,
                dtmin: 0.0,
                dtmax: 1e9,
                tol: &tol,
                order: 1,
                small,
            };
            initial_dt(&inp, &mut |out: &mut [f64], u: &[f64], _t| {
                out[0] = 1e-20 * (1.0 + u[0])
            })
            .0
        };
        assert!((est(1e-6) / 1e-4 - 1.0).abs() < 1e-12);
        assert!((est(1.0) / 100.0 - 1.0).abs() < 1e-12);
    }
}
