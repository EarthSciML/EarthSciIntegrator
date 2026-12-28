//! The root finding of a located regime switch (spec/methods.md §18.6,
//! D212, D214): which trial size to try next, from the bracket and the
//! values of `φ` at the sizes tried. The trials themselves are run by the
//! schedule; this is the iteration alone.

/// A size tried, with its `φ` where usable: positive at a size that has
/// not switched, negative at one that has.
#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    f: Option<f64>,
}

/// The bracket `(lo, hi]` of a location and the rule that picks its
/// iterates (spec/methods.md §18.6).
#[derive(Clone, Debug)]
pub(crate) struct SwitchLocator {
    tol: f64,
    monitors: bool,
    lo: Point,
    hi: Point,
    /// On each side, unswitched and switched, the latest point with a
    /// usable `φ` before the bracket's end there.
    before: [Option<Point>; 2],
    /// The bracket's width before each iterate, and after the latest.
    widths: Vec<f64>,
    /// A `φ` of the other side's sign was seen: the monitors do not
    /// predict this switch, and the rest of the iterates are splits.
    misled: bool,
    /// The next iterate is the location tolerance itself.
    at_start: bool,
}

/// A size's `φ` where it is usable: finite, nonzero and of its side's
/// sign. `Err(())` where it has the other side's sign.
fn usable(f: f64, switched: bool) -> Result<Option<f64>, ()> {
    if !f.is_finite() || f == 0.0 {
        Ok(None)
    } else if (f < 0.0) == switched {
        Ok(Some(f))
    } else {
        Err(())
    }
}

impl SwitchLocator {
    /// The location of a trial of size `h` that crossed, with the location
    /// tolerance `tol` and `φ` at the trial's start and end; `monitors`
    /// when the crossing has some.
    pub(crate) fn new(h: f64, tol: f64, phi_a: f64, phi_b: f64, monitors: bool) -> Self {
        let lo = Point {
            x: 0.0,
            f: if monitors {
                usable(phi_a, false).ok().flatten()
            } else {
                None
            },
        };
        let hi = Point {
            x: h,
            f: if monitors {
                usable(phi_b, true).ok().flatten()
            } else {
                None
            },
        };
        SwitchLocator {
            tol,
            monitors,
            lo,
            hi,
            before: [None, None],
            widths: vec![h],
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
        self.widths.len() - 1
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
        let (lo, hi, tol) = (self.lo.x, self.hi.x, self.tol);
        let n = self.iterates();
        if hi - lo <= tol || n >= 200 {
            return None;
        }
        let x = if self.at_start {
            // A switch at the trial's start.
            tol
        } else if !self.monitors && n == 1 && lo > 0.0 {
            // A switch at the trial's end.
            hi - tol
        } else {
            let stalled = n >= 2 && self.widths[n] > 0.5 * self.widths[n - 2];
            match (self.monitors && !self.misled && !stalled)
                .then(|| self.secant())
                .flatten()
            {
                Some(x) => x,
                None if lo > 0.0 && hi > 4.0 * lo => (lo * hi).sqrt(),
                None => 0.5 * (lo + hi),
            }
        };
        Some(x.max(lo + 0.25 * tol).min(hi - 0.25 * tol))
    }

    /// The secant estimate (spec/methods.md §18.6): through the bracket's
    /// end `b` with the smaller `|φ|` and the latest point before it on its
    /// side with a usable `φ`, or the other end `c` without one, when it lies from `b` toward the other end `c` (`c` itself
    /// included), at least `tol/2` from each end of the bracket.
    fn secant(&self) -> Option<f64> {
        let (b, c) = match (self.lo.f, self.hi.f) {
            (Some(fl), Some(fh)) if fh.abs() < fl.abs() => (self.hi, self.lo),
            (Some(_), _) => (self.lo, self.hi),
            (None, Some(_)) => (self.hi, self.lo),
            (None, None) => return None,
        };
        let side = usize::from(b.x == self.hi.x);
        let a = self.before[side].unwrap_or(c);
        let (fa, fb) = (a.f?, b.f?);
        if a.x == b.x || fa == fb {
            return None;
        }
        let mut s = b.x - fb * (b.x - a.x) / (fb - fa);
        // Toward `c`, as far as `c` itself (a switch at `c`).
        let dir = if c.x > b.x { 1.0 } else { -1.0 };
        if !(dir * (s - b.x) > 0.0 && dir * (c.x - s) >= 0.0) {
            return None;
        }
        let t1 = 0.5 * self.tol;
        if dir * (s - b.x) < t1 {
            s = b.x + dir * t1;
        }
        if dir * (c.x - s) < t1 {
            s = c.x - dir * t1;
        }
        Some(s)
    }

    /// Takes the iterate at `x`: whether it has switched, and its `φ`.
    pub(crate) fn update(&mut self, x: f64, switched: bool, phi: f64) {
        let f = if self.monitors {
            usable(phi, switched).unwrap_or_else(|()| {
                self.misled = true;
                None
            })
        } else {
            None
        };
        let p = Point { x, f };
        let side = usize::from(switched);
        let end = if switched { &mut self.hi } else { &mut self.lo };
        if end.f.is_some() {
            self.before[side] = Some(*end);
        }
        *end = p;
        self.widths.push(self.hi.x - self.lo.x);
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
