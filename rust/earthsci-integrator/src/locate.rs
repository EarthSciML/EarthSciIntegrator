//! The root finding of a located regime switch (spec/methods.md §18.6,
//! D212, D214): which trial size to try next, from the bracket and the
//! values of `φ` at the sizes tried. The trials themselves are run by the
//! schedule; this is the iteration alone.

/// `a` where `c`, else `b`; both are computed.
#[inline]
pub(crate) fn sel<V>(c: bool, a: V, b: V) -> V {
    if c {
        a
    } else {
        b
    }
}

/// A size tried, with its `φ`: positive at a size that has not switched,
/// negative at one that has, and NaN where it is not usable.
#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    f: f64,
}

const NONE: Point = Point {
    x: f64::NAN,
    f: f64::NAN,
};

/// The bracket `(lo, hi]` of a location and the rule that picks its
/// iterates (spec/methods.md §18.6). Its state has one size and its rule
/// computes every candidate and selects, so that locations of many groups
/// can be taken together.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SwitchLocator {
    tol: f64,
    monitors: bool,
    lo: Point,
    hi: Point,
    /// On each side, unswitched and switched, the latest point with a
    /// usable `φ` before the bracket's end there.
    before: [Point; 2],
    /// The iterates taken so far, and the bracket's width after the latest
    /// and the two before it.
    n: usize,
    widths: [f64; 3],
    /// A `φ` of the other side's sign was seen: the monitors do not
    /// predict this switch, and the rest of the iterates are splits.
    misled: bool,
    /// The next iterate is the location tolerance itself.
    at_start: bool,
}

/// A size's `φ` where it is usable: finite, nonzero and of its side's
/// sign; and whether it has the other side's sign.
fn usable(f: f64, switched: bool) -> (f64, bool) {
    let signed = f.is_finite() && f != 0.0;
    let own = (f < 0.0) == switched;
    (sel(signed && own, f, f64::NAN), signed && !own)
}

impl SwitchLocator {
    /// The location of a trial of size `h` that crossed, with the location
    /// tolerance `tol` and `φ` at the trial's start and end; `monitors`
    /// when the crossing has some.
    pub(crate) fn new(h: f64, tol: f64, phi_a: f64, phi_b: f64, monitors: bool) -> Self {
        let at = |x, phi, switched| Point {
            x,
            f: sel(monitors, usable(phi, switched).0, f64::NAN),
        };
        SwitchLocator {
            tol,
            monitors,
            lo: at(0.0, phi_a, false),
            hi: at(h, phi_b, true),
            before: [NONE; 2],
            n: 0,
            widths: [h, f64::NAN, f64::NAN],
            misled: false,
            at_start: !monitors,
        }
    }

    /// Goes on to a smaller location tolerance. While no size is known not
    /// to switch, the next iterate is that tolerance: a switch at the
    /// trial's start.
    pub(crate) fn tighten(&mut self, tol: f64) {
        self.tol = tol;
        self.at_start = self.lo.x == 0.0;
    }

    /// The iterates taken so far.
    pub(crate) fn iterates(&self) -> usize {
        self.n
    }

    /// The bracket's upper end: the smallest size known to switch.
    pub(crate) fn hi(&self) -> f64 {
        self.hi.x
    }

    /// The bracket's lower end: the largest size known not to switch.
    pub(crate) fn lo(&self) -> f64 {
        self.lo.x
    }

    /// The next size to try, `None` once the bracket is at most `tol`
    /// wide or after 200 iterates.
    pub(crate) fn next(&self) -> Option<f64> {
        let (lo, hi, tol, n) = (self.lo.x, self.hi.x, self.tol, self.n);
        let stalled = n >= 2 && self.widths[0] > 0.5 * self.widths[2];
        let secant = sel(
            self.monitors && !self.misled && !stalled,
            self.secant(),
            f64::NAN,
        );
        let split = sel(lo > 0.0 && hi > 4.0 * lo, (lo * hi).sqrt(), 0.5 * (lo + hi));
        let x = sel(secant.is_nan(), split, secant);
        // Without monitors, a switch at the trial's end; or, at its start.
        let x = sel(!self.monitors && n == 1 && lo > 0.0, hi - tol, x);
        let x = sel(self.at_start, tol, x);
        let x = x.max(lo + 0.25 * tol).min(hi - 0.25 * tol);
        (hi - lo > tol && n < 200).then_some(x)
    }

    /// The secant estimate (spec/methods.md §18.6): through the bracket's
    /// end `b` with the smaller `|φ|` and the latest point before it on its
    /// side with a usable `φ`, or the other end `c` without one, when it
    /// lies from `b` toward the other end `c` (`c` itself included), at
    /// least `tol/2` from each end of the bracket; NaN when there is none.
    fn secant(&self) -> f64 {
        let (lo, hi) = (self.lo, self.hi);
        let at_hi = lo.f.is_nan() || hi.f.abs() < lo.f.abs();
        let (b, c) = sel(at_hi, (hi, lo), (lo, hi));
        let before = self.before[usize::from(at_hi)];
        let a = sel(before.f.is_nan(), c, before);
        let some = !a.f.is_nan() && !b.f.is_nan() && a.x != b.x && a.f != b.f;
        let s = b.x - b.f * (b.x - a.x) / (b.f - a.f);
        // Toward `c`, as far as `c` itself (a switch at `c`).
        let dir = sel(c.x > b.x, 1.0, -1.0);
        let toward = dir * (s - b.x) > 0.0 && dir * (c.x - s) >= 0.0;
        let t1 = 0.5 * self.tol;
        let s = sel(dir * (s - b.x) < t1, b.x + dir * t1, s);
        let s = sel(dir * (c.x - s) < t1, c.x - dir * t1, s);
        sel(some && toward, s, f64::NAN)
    }

    /// Takes the iterate at `x`: whether it has switched, and its `φ`.
    pub(crate) fn update(&mut self, x: f64, switched: bool, phi: f64) {
        let (f, other) = usable(phi, switched);
        let p = Point {
            x,
            f: sel(self.monitors, f, f64::NAN),
        };
        self.misled |= self.monitors && other;
        let [unsw, sw] = self.before;
        let (lo, hi) = (self.lo, self.hi);
        self.before = [
            sel(!switched && !lo.f.is_nan(), lo, unsw),
            sel(switched && !hi.f.is_nan(), hi, sw),
        ];
        self.lo = sel(switched, lo, p);
        self.hi = sel(switched, p, hi);
        self.n += 1;
        self.widths = [self.hi.x - self.lo.x, self.widths[0], self.widths[1]];
        self.at_start = false;
    }
}

#[cfg(test)]
mod tests {
    use super::SwitchLocator;

    /// `φ` at a size, and whether it has switched.
    type Phi<'a> = &'a dyn Fn(f64, bool) -> f64;

    use crate::schedule::fine_location_tol as tol;

    #[test]
    #[allow(deprecated)]
    fn location_tolerances() {
        use crate::schedule::{location_tol, relative_location_tol};
        assert_eq!(relative_location_tol(1.0, 1.5, 1e-3), 5e-4);
        assert_eq!(relative_location_tol(-3.0, -1.0, 1e-6), 2e-6);
        assert_eq!(relative_location_tol(1.0, 2.0, 1e-18), 8.0 * f64::EPSILON);
        assert_eq!(location_tol(1.0, 2.0), 200.0 * f64::EPSILON);
    }

    /// Locates a switch at `r` of a trial `[a, a + h]`, the switched test
    /// `x ≥ r` and `φ` from `phi(x, switched)`: the iterates taken and
    /// the bracket, checked to hold the switch and to be at most `tol`
    /// wide.
    fn locate(a: f64, h: f64, r: f64, phi: Option<Phi>) -> usize {
        let tol = tol(a, a + h);
        let mut l = match phi {
            Some(p) => SwitchLocator::new(h, tol, p(0.0, false), p(h, true), true),
            None => SwitchLocator::new(h, tol, f64::INFINITY, f64::INFINITY, false),
        };
        let mut lo = 0.0;
        while let Some(x) = l.next() {
            assert!(x > lo && x < l.hi(), "{x} outside ({lo}, {}]", l.hi());
            let s = x >= r;
            l.update(x, s, phi.map_or(f64::INFINITY, |p| p(x, s)));
            if !s {
                lo = x;
            }
        }
        assert!(
            l.hi() - lo <= tol,
            "bracket ({lo}, {}] wider than {tol}",
            l.hi()
        );
        assert!(
            lo < r && r <= l.hi(),
            "switch {r} outside ({lo}, {}]",
            l.hi()
        );
        l.iterates()
    }

    /// Bisection from the trial's size to the location tolerance.
    fn bisections(a: f64, h: f64) -> usize {
        (h / tol(a, a + h)).log2().ceil() as usize
    }

    /// Without monitors, a switch within the first location tolerance of
    /// the trial is found by the first iterate, one within the last by
    /// the second.
    #[test]
    fn switches_at_the_trial_ends() {
        let h = 3.4e-5;
        assert_eq!(locate(0.0, h, 1e-20, None), 1);
        assert_eq!(locate(40.0, 2.2, 2.2, None), 2);
        assert_eq!(locate(40.0, 2.2, 2.2 - 1e-14, None), 2);
    }

    /// Without monitors, a switch near the start costs the logarithm of
    /// its distance in location tolerances, not of the trial's size; one
    /// in the middle costs a few more than bisection.
    #[test]
    fn switches_without_monitors() {
        let (a, h) = (0.0, 3.4e-5);
        let t = tol(a, a + h);
        let near = locate(a, h, 300.0 * t, None);
        assert!(near <= 16, "{near}");
        let n = bisections(a, h);
        assert!(n >= 45, "{n}");
        let mid = locate(40.0, 2.2, 2.1095343, None);
        assert!(mid <= bisections(40.0, 2.2) + 7, "{mid}");
    }

    /// Continuous switching functions: a few iterates, fewer than
    /// bisection's tens.
    #[test]
    fn continuous_switching_functions() {
        let r = 2.1095343;
        let cases: [(&str, Phi, usize); 5] = [
            ("linear", &|x, _| r - x, 3),
            ("convex", &|x, _| (-3.0 * x).exp() - (-3.0 * r).exp(), 10),
            ("concave", &|x, _| r * r - x * x, 8),
            ("steep", &|x, _| (40.0 * (r - x)).exp() - 1.0, 18),
            ("two monitors", &|x, _| (r - x).min(3.0 * (r + 0.05 - x)), 4),
        ];
        for (name, phi, most) in cases {
            let n = locate(40.0, 2.2, r, Some(phi));
            assert!(n <= most, "{name}: {n} iterates");
        }
    }

    /// A switching function that jumps where the regime switches, to a
    /// value far from zero or pinned at zero: the iterates are steered by
    /// the side where it is continuous.
    #[test]
    fn switching_functions_that_jump() {
        let r = 2.1095343;
        let cases: [(&str, Phi, usize); 3] = [
            (
                "jump with a continuous monitor",
                &|x, s| {
                    let c = (r - x) * 1e-4;
                    if s {
                        c.min(-1e-4)
                    } else {
                        c
                    }
                },
                4,
            ),
            (
                "jump far from zero",
                &|x, s| if s { -5.0 } else { (r - x) * 1e-8 },
                10,
            ),
            (
                "pinned at zero",
                &|x, s| if s { 0.0 } else { (r - x) * 1e-4 },
                4,
            ),
        ];
        for (name, phi, most) in cases {
            let n = locate(40.0, 2.2, r, Some(phi));
            assert!(n <= most, "{name}: {n} iterates");
        }
    }

    /// Monitors that mislead (a function of the wrong sign, or none
    /// predicting the switch) cost no more than a few times bisection.
    #[test]
    fn misleading_monitors_are_bounded() {
        let r = 2.1095343;
        let n = bisections(40.0, 2.2);
        let cases: [(&str, Phi); 3] = [
            ("early", &|x, _| r - 1e-6 - x),
            ("late", &|x, _| r + 1e-6 - x),
            ("cubic", &|x, _| (r - x).powi(3)),
        ];
        for (name, phi) in cases {
            let k = locate(40.0, 2.2, r, Some(phi));
            assert!(k <= 3 * n, "{name}: {k} iterates");
        }
    }
}
