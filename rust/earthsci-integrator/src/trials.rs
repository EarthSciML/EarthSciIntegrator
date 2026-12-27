//! The control of a grouped subcycle's step-doubling trials (spec/methods.md
//! §18.3, §18.6) as a state machine over scalars: which run a group makes
//! next, over which interval, and what a run's outcome changes. The runs
//! themselves, and the values they leave, are the schedule's.
//!
//! Every update is one expression over the group's scalars, with selects
//! ([`sel`]) in place of branches on them, so that it is the same for every
//! group of a batch, whatever each is doing; the location's next size
//! ([`crate::locate::SwitchLocator`]) too.

use crate::locate::sel;

const GAMMA: f64 = 0.9;
const QMIN: f64 = 0.2;
const QMAX: f64 = 10.0;

/// What a group does next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Phase {
    /// The leading nodes and the limits at `a`.
    Start,
    /// The short run, of size `x`, that finds the regimes an invocation
    /// starting on a threshold enters (D315).
    Enter,
    /// The trial's one substep over `[a, b]`.
    Whole,
    /// Its two halves.
    First,
    Second,
    /// The leading nodes at `b` from the one substep's state (D223).
    WholeEnd,
    /// Quarter `k` of the four (D223).
    Quarter,
    /// The leading nodes at `b` from the halves' state (D212).
    End,
    /// The halves of a location iterate or of the run past the switch
    /// (D303), of size `x`.
    TryFirst,
    TrySecond,
    Done,
    /// The trial cannot be made shorter.
    TooShort,
}

/// One group's trials over an invocation `[_, t1]`. A time that is not set
/// is NaN, which every comparison takes for "no".
#[derive(Clone, Copy, Debug)]
pub(crate) struct Trials {
    pub(crate) phase: Phase,
    pub(crate) a: f64,
    pub(crate) b: f64,
    /// The trial's midpoint.
    pub(crate) m: f64,
    pub(crate) h: f64,
    t1: f64,
    /// The start's limit.
    lim: f64,
    /// The next trial's size, as the last accepted one proposes it.
    proposal: f64,
    /// `1 / (order + 1)`.
    expo: f64,
    /// Whether trials are tested for crossing a switch.
    locates: bool,
    /// The end of the last rejected trial from this start.
    rejected: f64,
    /// An event trial's end and, until the error before the switch has been
    /// checked, the end of the trial that checks it.
    end: f64,
    probe: f64,
    /// The size of the trial that crossed.
    crossed: f64,
    /// The error of the trial in progress.
    pub(crate) e: f64,
    /// The quarter in progress.
    pub(crate) k: usize,
    /// The size of the location iterate in progress.
    pub(crate) x: f64,
}

impl Trials {
    pub(crate) fn new(t0: f64, t1: f64, order: u32, locates: bool) -> Trials {
        Trials {
            phase: sel(t0 == t1, Phase::Done, Phase::Start),
            a: t0,
            b: t0,
            m: t0,
            h: f64::NAN,
            t1,
            lim: f64::INFINITY,
            proposal: f64::NAN,
            expo: 1.0 / (f64::from(order) + 1.0),
            locates,
            rejected: f64::NAN,
            end: f64::NAN,
            probe: f64::NAN,
            crossed: f64::NAN,
            e: f64::NAN,
            k: 0,
            x: f64::NAN,
        }
    }

    /// Whether the trial in progress ends at a located switch.
    pub(crate) fn event(&self) -> bool {
        !self.end.is_nan()
    }

    /// Whether it checks the error just before one.
    pub(crate) fn probing(&self) -> bool {
        !self.probe.is_nan()
    }

    /// Whether the next run is a trial's first.
    pub(crate) fn opens(&self) -> bool {
        self.phase == Phase::Whole
            || (self.phase == Phase::First && self.event() && !self.probing())
    }

    /// Whether the first pair's size must be estimated at this start.
    pub(crate) fn unsized_pair(&self) -> bool {
        self.proposal.is_nan()
    }

    /// The most a trial from `a` may take under the limit `lim`.
    pub(crate) fn room(&self, lim: f64) -> f64 {
        lim.min(self.t1 - self.a)
    }

    /// The interval of the run in progress.
    pub(crate) fn span(&self) -> (f64, f64) {
        let (a, b, m) = (self.a, self.b, self.m);
        // The times of a trial that ends there.
        let tried = a + (a + self.x - a) / 2.0;
        let q = [a, a + (m - a) / 2.0, m, m + (b - m) / 2.0, b];
        match self.phase {
            Phase::First => (a, m),
            Phase::Second => (m, b),
            Phase::Quarter => (q[self.k], q[self.k + 1]),
            Phase::Enter => (a, a + self.x),
            Phase::TryFirst => (a, tried),
            Phase::TrySecond => (tried, a + self.x),
            _ => (a, b),
        }
    }

    /// Whether the trial has four quarters its times resolve.
    fn quarters(&self) -> bool {
        let (a, b, m) = (self.a, self.b, self.m);
        let (l, r) = (a + (m - a) / 2.0, m + (b - m) / 2.0);
        a < l && l < m && m < r && r < b
    }

    /// The leading nodes ran at `a`, with the limit `lim`; `pair` is the
    /// first pair's size where [`Trials::unsized_pair`].
    pub(crate) fn started(&mut self, lim: f64, pair: f64) {
        self.lim = lim;
        self.proposal = sel(self.proposal.is_nan(), pair, self.proposal);
        self.h = self.proposal.min(lim).min(self.t1 - self.a);
        self.rejected = f64::NAN;
        self.end = f64::NAN;
        self.probe = f64::NAN;
        self.begin();
    }

    /// The run of size `x` from a start on a threshold goes first, where it
    /// is shorter than the first trial.
    pub(crate) fn enter(&mut self, x: f64) {
        let shorter = self.a + x < self.a + self.h;
        self.x = x;
        self.phase = sel(shorter, Phase::Enter, self.phase);
    }

    pub(crate) fn entered(&mut self) {
        self.begin();
    }

    /// A run of the trial left no finite state: rejected.
    pub(crate) fn failed(&mut self) {
        self.e = f64::NAN;
        self.judge();
    }

    /// A trial of size `h` from `a`, or to where the location put it. Once
    /// one is rejected, the landing tolerance must not take its shorter
    /// retry back to the same end.
    fn begin(&mut self) {
        let lands = self.rejected.is_nan() && crate::leaf::stop_rule(self.a, self.h, self.t1).1;
        let ordinary = sel(lands, self.t1, self.a + self.h);
        let b = sel(
            self.probing(),
            self.probe,
            sel(self.event(), self.end, ordinary),
        );
        let m = self.a + (b - self.a) / 2.0;
        let short = !(self.a < m && m < b) || b >= self.rejected;
        self.b = b;
        self.m = m;
        self.phase = sel(
            short,
            Phase::TooShort,
            sel(!self.event() || self.probing(), Phase::Whole, Phase::First),
        );
    }

    pub(crate) fn ran_whole(&mut self) {
        self.phase = Phase::First;
    }

    pub(crate) fn ran_first(&mut self) {
        self.phase = Phase::Second;
    }

    /// The halves ran, with the error `e`. A failed check before a switch
    /// is looked at again, since the comparison can span a jump (D223).
    pub(crate) fn compared(&mut self, e: f64) {
        let again = e.is_finite() && e > 1.0 && self.probing() && self.locates;
        self.e = e;
        self.phase = Phase::WholeEnd;
        if !again {
            self.judge();
        }
    }

    /// The one substep ended in another regime than the trial's start, or
    /// not.
    pub(crate) fn whole_ended(&mut self, crossed: bool) {
        self.k = 0;
        self.phase = Phase::Quarter;
        if !(crossed && self.quarters()) {
            self.judge();
        }
    }

    /// Quarter `k` ran; `left` when it failed or left the regime, so that
    /// the quarters say nothing.
    pub(crate) fn ran_quarter(&mut self, left: bool, error: impl FnOnce() -> f64) {
        if !left && self.k < 3 {
            self.k += 1;
            return;
        }
        if !left {
            self.e = 2.0 * error();
        }
        self.judge();
    }

    fn q(&self) -> f64 {
        sel(
            self.e == 0.0,
            1.0 / QMAX,
            (self.e.powf(self.expo) / GAMMA).clamp(1.0 / QMAX, 1.0 / QMIN),
        )
    }

    /// The trial's error is known: it is taken, tested for crossing, made
    /// again up to its switch, or rejected.
    fn judge(&mut self) {
        let ok = self.e <= 1.0;
        let with = |f: fn(&mut Trials)| {
            let mut to = *self;
            f(&mut to);
            to
        };
        let checked = with(|d| {
            d.probe = f64::NAN;
            d.begin();
        });
        let tested = with(|d| d.phase = Phase::End);
        let taken = with(Trials::take);
        let again = with(|d| {
            let size = d.b - d.a;
            let h = sel(d.e.is_finite(), size / d.q(), size * QMIN);
            d.rejected = d.b;
            d.end = f64::NAN;
            d.probe = f64::NAN;
            d.h = h.min(d.lim).min(d.t1 - d.a);
            d.begin();
        });
        *self = sel(
            ok && self.probing(),
            checked,
            sel(
                ok && !self.event() && self.locates,
                tested,
                sel(ok, taken, again),
            ),
        );
    }

    /// The trial is accepted.
    fn take(&mut self) {
        self.proposal = sel(self.event(), self.crossed, (self.b - self.a) / self.q());
        self.a = self.b;
        self.phase = sel(self.b == self.t1, Phase::Done, Phase::Start);
    }

    /// The leading nodes ran at the end of a trial tested for crossing. One
    /// that crossed waits for its location ([`Trials::try_size`]).
    pub(crate) fn ended(&mut self, crossed: bool) {
        if crossed {
            self.phase = Phase::TryFirst;
        } else {
            self.take();
        }
    }

    /// The next location run has the size `x`.
    pub(crate) fn try_size(&mut self, x: f64) {
        self.x = x;
        self.phase = Phase::TryFirst;
    }

    pub(crate) fn tried_first(&mut self) {
        self.phase = Phase::TrySecond;
    }

    /// The switch lies past the size `lo`, and the event trial has the size
    /// `hi`: the trial before the switch is checked first, where the times
    /// resolve it.
    pub(crate) fn located(&mut self, lo: f64, hi: f64) {
        let size = self.b - self.a;
        let end = sel(hi == size, self.b, self.a + hi);
        let left = self.a + lo;
        let mid = self.a + (left - self.a) / 2.0;
        self.end = end;
        self.probe = sel(self.a < mid && mid < left, left, f64::NAN);
        self.crossed = size;
        self.h = end - self.a;
        self.begin();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halves(t: &mut Trials, e: f64) {
        if t.phase == Phase::Whole {
            t.ran_whole();
        }
        assert_eq!(t.phase, Phase::First);
        t.ran_first();
        t.compared(e);
    }

    #[test]
    fn a_rejected_trial_is_made_again_shorter_and_the_last_ends_at_t1() {
        let mut t = Trials::new(0.0, 1.0, 1, false);
        assert!(t.unsized_pair());
        t.started(f64::INFINITY, 5.0);
        assert_eq!((t.phase, t.b), (Phase::Whole, 1.0));
        halves(&mut t, 4.0);
        assert_eq!(t.phase, Phase::Whole);
        assert!((t.b - 0.45).abs() < 1e-15);
        halves(&mut t, f64::NAN);
        assert!((t.b - 0.09).abs() < 1e-15);
        halves(&mut t, 0.0);
        assert_eq!((t.phase, t.a), (Phase::Start, t.b));
        assert!(!t.unsized_pair());
        t.started(0.5, f64::NAN);
        assert!((t.b - 0.59).abs() < 1e-15);
        halves(&mut t, 1.0);
        t.started(f64::INFINITY, f64::NAN);
        assert_eq!(t.b, 1.0);
        halves(&mut t, 0.5);
        assert_eq!(t.phase, Phase::Done);
    }

    #[test]
    fn a_crossing_is_located_checked_and_taken_with_the_two_halves_alone() {
        let mut t = Trials::new(0.0, 1.0, 1, true);
        t.started(f64::INFINITY, 0.5);
        halves(&mut t, 0.5);
        assert_eq!(t.phase, Phase::End);
        t.ended(true);
        t.try_size(0.25);
        assert_eq!(t.span(), (0.0, 0.125));
        t.tried_first();
        assert_eq!(t.span(), (0.125, 0.25));
        t.located(0.2, 0.25);
        assert_eq!((t.phase, t.b), (Phase::Whole, 0.2));
        assert!(t.opens() && t.probing());
        halves(&mut t, 0.1);
        assert_eq!((t.phase, t.b), (Phase::First, 0.25));
        assert!(t.opens());
        halves(&mut t, 0.0);
        assert_eq!((t.phase, t.a), (Phase::Start, 0.25));
        t.started(f64::INFINITY, f64::NAN);
        assert_eq!(t.b, 0.75, "the size of the trial that crossed");
    }

    #[test]
    fn a_failed_check_is_judged_by_the_quarters() {
        let mut t = Trials::new(0.0, 1.0, 1, true);
        t.started(f64::INFINITY, 1.0);
        halves(&mut t, 0.5);
        t.ended(true);
        t.located(0.5, 0.6);
        halves(&mut t, 9.0);
        assert_eq!(t.phase, Phase::WholeEnd);
        t.whole_ended(true);
        for k in 0..4 {
            assert_eq!((t.phase, t.k), (Phase::Quarter, k));
            assert_eq!(t.span().0, 0.125 * k as f64);
            t.ran_quarter(false, || 0.25);
        }
        assert_eq!((t.phase, t.b), (Phase::First, 0.6));
        // Without quarters in the regime the first error stands.
        t.located(0.5, 0.6);
        halves(&mut t, 4.0);
        t.whole_ended(false);
        assert_eq!((t.phase, t.event()), (Phase::Whole, false));
        assert!((t.b - 0.225).abs() < 1e-15);
    }

    #[test]
    fn a_trial_its_times_cannot_halve_is_too_short() {
        let mut t = Trials::new(1.0, 2.0, 1, false);
        t.started(f64::INFINITY, 1e-16);
        assert_eq!(t.phase, Phase::TooShort);
    }
}
