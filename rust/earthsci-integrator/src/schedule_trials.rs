//! A group of a grouped subcycle under `tolerance` (spec/methods.md §18.3,
//! §18.6): the runs that [`Trials`] asks for, one at a time, and the values
//! they leave. Every run is one or two passes of the same two pieces, the
//! rest of the child over an interval and then its leading nodes at the
//! interval's end.

use super::*;
use crate::trials::{Phase, Trials};

/// What a group's trials over one invocation read and never change.
pub(super) struct TrialSetup<'t> {
    pub(super) gr: &'t GroupRun,
    pub(super) after: usize,
    /// Whether the child is run as one node, not one child of its sequence
    /// after another.
    whole: bool,
    pub(super) spec: Option<&'t LimitSpec>,
    pub(super) g: usize,
    pub(super) tol: &'t GroupTolerance,
    loc: Option<ActiveGroupLocate<'t>>,
    /// The DOFs the group's child writes (every DOF when it may write
    /// anywhere).
    writes: &'t [usize],
    fixed: &'t GroupFixed,
}

/// What is the same in all trials of a group, found at its first.
#[derive(Debug)]
pub(super) struct GroupFixed {
    /// What [`ActiveGroupLocate`] holds of the located regimes.
    regimes: Option<(Option<Arc<crate::algebraic::HeldElements>>, bool)>,
    /// Every DOF, for a child that may write anywhere.
    every: Option<Vec<usize>>,
    /// The positions of the error elements and of the pure outputs among
    /// the DOFs written.
    err_at: Vec<usize>,
    skipped_at: Vec<usize>,
    varies: Option<Arc<crate::leaf::GroupVaries>>,
    /// The error elements' tolerances, but for those documents give.
    scales: Arc<Tolerances>,
}

impl GroupFixed {
    /// Of the group `gr`, in the calling thread's cell scope, in a run `ex`
    /// of `n` DOFs.
    fn new<T: Scalar>(ex: &Exec<'_, '_, T>, gr: &GroupRun, tol: &GroupTolerance, n: usize) -> Self {
        let every = gr.writes.is_none().then(|| (0..n).collect::<Vec<_>>());
        let writes = gr.writes.as_ref().or(every.as_ref()).expect("one of them");
        let at = |j: &usize| writes.binary_search(j).expect("a written DOF");
        // D289: what a kept Jacobian's key holds of the state and the
        // parameters. A child that may write anywhere may change them all.
        let varies = group_varies(tol.jacobian_reuse_mode(), || crate::leaf::GroupVaries {
            state: writes.clone(),
            params: match gr.writes {
                Some(_) => increment_params(&gr.child),
                None => (0..ex.p.len()).collect(),
            },
        });
        GroupFixed {
            regimes: tol.locate.as_ref().map(|l| {
                let leaves = gr.leaves.iter().map(|&k| &ex.sched.leaves[k]);
                ActiveGroupLocate::elements(l, leaves)
            }),
            err_at: gr.err.iter().map(at).collect(),
            skipped_at: gr.skipped.iter().map(at).collect(),
            varies,
            scales: Arc::new(Tolerances::new(gr.abstol.clone(), tol.reltol)),
            every,
        }
    }
}

impl<'t> TrialSetup<'t> {
    #[allow(clippy::too_many_arguments)]
    fn new<'p: 't, T: Scalar>(
        ex: &Exec<'p, '_, T>,
        gr: &'t GroupRun,
        after: usize,
        spec: Option<&'t LimitSpec>,
        g: usize,
        tol: &'t GroupTolerance,
        n: usize,
        lanes: bool,
    ) -> Self {
        let fixed = tol.fixed[g].get_or_init(|| GroupFixed::new(ex, gr, tol, n));
        let writes = gr.writes.as_ref().or(fixed.every.as_ref());
        let located = tol.locate.as_ref().zip(fixed.regimes.as_ref());
        TrialSetup {
            gr,
            after,
            whole: after == 0 && !lanes,
            spec,
            g,
            tol,
            loc: located.map(|(locate, (held, at_cells))| ActiveGroupLocate {
                locate,
                held: held.clone(),
                at_cells: *at_cells,
                spare: &tol.regimes,
            }),
            writes: writes.expect("one of them"),
            fixed,
        }
    }

    /// The child's nodes, in the order a run takes them.
    pub(super) fn nodes(&self) -> (&'t [SNode], Option<&'t SequenceIncrements>) {
        match &self.gr.child {
            SNode::Sequence {
                children,
                increments,
                ..
            } if !self.whole => (children.as_slice(), increments.as_ref()),
            c => (std::slice::from_ref(c), None),
        }
    }

    /// The group's values of `u`, in `to`.
    fn own<T: Scalar>(&self, u: &[T], to: &mut Vec<T>) {
        to.clear();
        to.extend(self.writes.iter().map(|&j| u[j]));
    }

    fn keep_jacobians<T: Scalar>(&self, a: f64) -> Option<crate::leaf::JacReuseScope> {
        let mode = self.tol.jacobian_reuse_mode();
        (self.fixed.varies.clone()).map(|v| crate::leaf::JacReuseScope::enter::<T>(a, mode, v))
    }

    /// Makes `to` what every leaf holds of the located regimes `regime` in a
    /// trial (D212), in its memory when no trial holds it any more.
    fn preset(&self, regime: &Option<Regime>, to: &mut Arc<crate::forcing::Preset>) {
        let (Some(l), Some(r)) = (&self.loc, regime) else {
            debug_assert!(to.values.is_empty(), "a trial whose regimes are gone");
            return;
        };
        let n = l.located.len();
        r.copied("switching values pinned for a trial", n);
        if Arc::get_mut(to).is_none() {
            *to = Arc::default();
        }
        let to = Arc::get_mut(to).expect("nothing else holds it");
        to.values.resize_with(n, Vec::new);
        for (to, v) in to.values.iter_mut().zip(r.values.iter()) {
            to.clone_from(v);
        }
        to.held.clone_from(&r.held);
    }

    /// The error of `fine` against `coarse` in the trial that starts at `from`, over
    /// the group's values.
    fn error<T: Scalar>(&self, from: &Start<'_, T>, coarse: Option<&[T]>, fine: &[T]) -> f64 {
        let y = &from.y;
        // D213: non-finite pure outputs reject the trial even though they
        // do not contribute to the norm.
        if self.fixed.skipped_at.iter().any(|&j| {
            coarse.is_some_and(|v| !v[j].to_f64().is_finite()) || !fine[j].to_f64().is_finite()
        }) {
            return f64::NAN;
        }
        match coarse {
            None if self
                .fixed
                .err_at
                .iter()
                .all(|&j| fine[j].to_f64().is_finite()) =>
            {
                0.0
            }
            None => f64::NAN,
            Some(v) if !self.fixed.err_at.is_empty() => {
                let mut sum = 0.0;
                for (&j, &at) in self.fixed.err_at.iter().zip(&from.scales.abstol) {
                    let (u0, v1, v2) = (y[j].to_f64(), v[j].to_f64(), fine[j].to_f64());
                    let sc = at + self.tol.reltol * u0.abs().max(v2.abs());
                    let r = (v2 - v1) / sc;
                    sum += r * r;
                }
                (sum / self.fixed.err_at.len() as f64).sqrt()
            }
            Some(_) => 0.0,
        }
    }
}

/// The leading nodes' run at the end of an accepted trial that was tested
/// for crossing, which the next trial starts from (D212): their history,
/// their records' range and the regime they leave.
struct Carried {
    history: Vec<Vec<f64>>,
    records: std::ops::Range<usize>,
    regime: Regime,
}

/// A trial's start: what every run of the trial begins from and what a
/// discarded one gives back.
struct Start<'p, T> {
    y: Vec<T>,
    /// The tolerances of the trials from here (spec/run-config.md §4.2): a
    /// repeated trial starts from the same state.
    scales: Arc<Tolerances>,
    history: Vec<Vec<f64>>,
    /// The leading nodes' records there, and where the runs' records begin.
    records: std::ops::Range<usize>,
    mark: usize,
    persist: Vec<LeafPersist>,
    occ: Occurrences,
    p: ExecParams<'p>,
    regime: Option<Regime>,
    /// D212: every leaf holds the located regimes at their values here.
    preset: Arc<crate::forcing::Preset>,
}

/// A location in progress (spec/methods.md §18.6).
struct Locating {
    locator: crate::locate::SwitchLocator,
    /// The location tolerance (D312): `coarse`, or `fine` once `tol` is it,
    /// where several elements have switched at the bracket's end or the run
    /// past it found another switch.
    coarse: f64,
    fine: f64,
    several: bool,
    close: bool,
    masks: Vec<Option<Vec<bool>>>,
    monitors: Vec<(usize, usize, f64)>,
    tol: f64,
    /// The regimes at the midpoint and the end of the crossed trial, and of
    /// the last switched iterate.
    crossed: (Regime, Regime),
    switched: Option<(Regime, Regime)>,
    /// The run in progress is the one past the switch (D303).
    margin: bool,
}

/// Where a run stands: at child `i` of the rest of the subcycle's child
/// over the run's interval, or of its leading nodes at the interval's end;
/// at the located regimes after them; at a trial's start, at the limits and
/// the first pair's size; or at its end. A node is at one position only, so
/// groups at the same position run it together.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum At {
    Rest(usize),
    Lead(usize),
    Regime,
    Limits,
    Pair,
    Close,
}

/// One group's trials: their control and the values their runs leave.
pub(super) struct TrialLane<'t, 'p: 't, T: Scalar> {
    pub(super) d: Trials,
    pub(super) set: TrialSetup<'t>,
    pub(super) progress: crate::profile::GroupProgress,
    masks: Vec<Option<Vec<bool>>>,
    start: Option<Start<'p, T>>,
    carried: Option<Carried>,
    /// The one substep's values and, before a switch, its parameters.
    y1: Option<(Vec<T>, Option<ExecParams<'p>>)>,
    /// The memory of `y1` while it has none.
    spare: Vec<T>,
    y2: Vec<T>,
    /// The history a run's second half goes on with.
    history: Vec<Vec<f64>>,
    /// The regime at the trial's, or the iterate's, midpoint.
    middle: Option<Regime>,
    locating: Option<Locating>,
    /// The regimes at the start and the end of the trial that crossed: of
    /// the event trial in progress, and of the one just accepted.
    event_from: Option<(Regime, Regime)>,
    pre_event: Option<(Regime, Regime)>,
    /// Where the run in progress stands, and what its evaluations gave: the
    /// leading nodes' history, the regime after them, the limit and the
    /// first pair's size.
    pub(super) at: At,
    led: Vec<Vec<f64>>,
    regime: Option<Regime>,
    lim: f64,
    pair: f64,
    pair_scales: Option<Arc<Tolerances>>,
    /// The run in progress ended without a finite state, and why the
    /// last trial did, when it did.
    failed: Option<Error>,
    unstable: Option<Error>,
    /// Where the leading nodes' records start.
    r0: usize,
    /// The counts and the parameters before the leading nodes at a trial's
    /// end.
    before_end: (Occurrences, Option<ExecParams<'p>>),
    /// Counts before the quarters, which leave none.
    counts: (u64, f64, usize),
    // The thread's scopes while the group runs, innermost first.
    role: Option<crate::leaf::TrialRunScope<T>>,
    trial: Option<TrialHoldScope>,
    quarters: Option<crate::leaf::JacReuseScope>,
    reuse: Option<crate::leaf::JacReuseScope>,
    /// D310: a trial's solves start with the matrices its start holds.
    chords: crate::kept_chord::KeptChordScope,
}

impl<'t, 'p: 't, T: Scalar> TrialLane<'t, 'p, T> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        ex: &Exec<'p, '_, T>,
        gr: &'t GroupRun,
        after: usize,
        spec: Option<&'t LimitSpec>,
        g: usize,
        tol: &'t GroupTolerance,
        n: usize,
        t0: f64,
        t1: f64,
        lanes: bool,
    ) -> Self {
        let set = TrialSetup::new(ex, gr, after, spec, g, tol, n, lanes);
        TrialLane {
            d: Trials::new(t0, t1, tol.order, set.loc.is_some()),
            masks: set.loc.as_ref().map(|l| l.masks()).unwrap_or_default(),
            set,
            progress: crate::profile::GroupProgress::new(g),
            start: None,
            carried: None,
            y1: None,
            spare: Vec::new(),
            y2: Vec::new(),
            history: Vec::new(),
            middle: None,
            locating: None,
            event_from: None,
            pre_event: None,
            at: At::Close,
            led: Vec::new(),
            regime: None,
            lim: f64::INFINITY,
            pair: f64::NAN,
            pair_scales: None,
            failed: None,
            unstable: None,
            r0: 0,
            before_end: Default::default(),
            counts: (0, 0.0, 0),
            role: None,
            trial: None,
            quarters: None,
            reuse: None,
            chords: crate::kept_chord::KeptChordScope::enter(),
        }
    }

    fn at(&self) -> &Start<'p, T> {
        self.start.as_ref().expect("a trial has its start")
    }

    /// The time of what the lane evaluates where it stands, other than a
    /// leaf's.
    pub(super) fn time(&self) -> f64 {
        let (from, to) = self.d.span();
        match self.at {
            At::Lead(_) | At::Regime if self.d.phase != Phase::Start => to,
            _ => from,
        }
    }

    /// The document of the located regimes, and the cells it is evaluated
    /// at when they are not the group's own.
    pub(super) fn regime_doc(&self) -> Option<&'t crate::planned::PlannedFrozen> {
        let l = self.set.loc.as_ref()?;
        (l.held.is_some() && l.at_cells)
            .then(|| crate::planned::PlannedFrozen::of(l.locate.doc.as_ref()))
            .flatten()
    }

    pub(super) fn regime_cells(&self) -> Option<&[i32]> {
        let held = self.set.loc.as_ref()?.held.as_ref()?;
        Some(&held.cells)
    }

    /// Whether the located regimes are evaluated after the leading nodes.
    fn wants_regime(&self) -> bool {
        self.set.loc.is_some()
            && match self.d.phase {
                // After an event the regime past the switch stands.
                Phase::Start => self.pre_event.is_none(),
                Phase::First => !self.d.event(),
                // Only the bracket search needs the midpoint's regime.
                Phase::TryFirst => !self.locating.as_ref().is_some_and(|w| w.margin),
                _ => true,
            }
    }

    /// Enters the trial's holds (D209), from its first run on.
    fn hold(&mut self) {
        self.trial = None;
        let tol = self.set.tol;
        self.trial = (!tol.hold.is_empty())
            .then(|| TrialHoldScope::enter_with(tol.masks.clone(), self.at().preset.clone()));
    }

    /// The group's values are the trial's start's, and a run begins.
    fn rewind(&mut self, u: &mut [T]) {
        let start = self.start.as_ref().expect("a trial has its start");
        put_own(u, self.set.writes, &start.y);
        self.history.clone_from(&start.history);
    }

    /// Keeps the group's values of `u`, those of the one substep, with the
    /// parameters `p` there.
    fn keep_y1(&mut self, u: &[T], p: Option<ExecParams<'p>>) {
        self.drop_y1();
        let mut y1 = std::mem::take(&mut self.spare);
        self.set.own(u, &mut y1);
        self.y1 = Some((y1, p));
    }

    fn drop_y1(&mut self) {
        if let Some((y1, _)) = self.y1.take() {
            self.spare = y1;
        }
    }

    /// The leading nodes' history is that of the run that goes on.
    fn history_from_led(&mut self) {
        std::mem::swap(&mut self.history, &mut self.led);
        self.led.clear();
    }

    /// The group's values are the trial's start's.
    pub(super) fn to_start(&self, u: &mut [T]) {
        put_own(u, self.set.writes, &self.at().y);
    }

    /// A run is discarded: the records, the leaves' persistent state, the
    /// occurrence counts and the parameters (which a map with parameter
    /// targets changes, D146) are the start's.
    fn discard(&self, ex: &mut Exec<'p, '_, T>) {
        let s = self.at();
        ex.tape_out.truncate(s.mark);
        for (&k, p) in self.set.gr.leaves.iter().zip(&s.persist) {
            let at = k - ex.persist_start;
            ex.persist[at] = p.clone();
        }
        ex.occ.clone_from(&s.occ);
        ex.p = s.p.clone();
        self.chords.discard();
    }
}

impl<'p, T: Scalar> Exec<'p, '_, T> {
    /// Group `g`'s substeps under `tolerance` (spec/methods.md §18.3): step
    /// doubling, each pair of half substeps compared with one whole one on
    /// the group's error elements, sized by an I controller of the child's
    /// order (D210; γ 0.9, qmin 0.2, qmax 10) from a first pair estimated
    /// from the child's leaves (D211), and capped by the limits at the
    /// group. Each trial holds the observeds `tolerance.hold` names at
    /// their first values in it (D209). A discarded run leaves no record on
    /// the tape and the persistent state of the group's leaves as it found
    /// it. The runs are made in `u` itself, and the group keeps only its
    /// own values, at the DOFs its child writes: the rest of `u` is the
    /// same in every trial (spec/methods.md §18.5). Returns the number of
    /// substeps, two per accepted pair.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn group_doubling(
        &mut self,
        gr: &GroupRun,
        after: usize,
        spec: Option<&LimitSpec>,
        g: usize,
        tol: &GroupTolerance,
        u: &mut [T],
        t0: f64,
        t1: f64,
    ) -> Result<usize, Error> {
        let mut lane = TrialLane::new(self, gr, after, spec, g, tol, u.len(), t0, t1, false);
        while lane.d.phase != Phase::Done {
            let begun = lane.d.phase != Phase::Start;
            let run = self.trial_open(&mut lane, u).and_then(|()| {
                while lane.at != At::Close {
                    self.trial_step(&mut lane, u)?;
                }
                self.trial_close(&mut lane, u)
            });
            if let Err(e) = run {
                // A trial's error leaves `u` at the trial's start.
                if begun {
                    put_own(u, lane.set.writes, &lane.at().y);
                }
                return Err(e);
            }
        }
        Ok(lane.progress.substeps)
    }

    /// Begins the run the group's trials ask for next: what precedes its
    /// first node.
    pub(super) fn trial_open(
        &mut self,
        lane: &mut TrialLane<'_, 'p, T>,
        u: &mut [T],
    ) -> Result<(), Error> {
        lane.regime = None;
        lane.led.clear();
        if lane.d.opens() {
            self.check_stop()?;
            lane.progress.trials += 1;
            lane.hold();
        }
        let phase = lane.d.phase;
        // D273: the second run of a pair takes the first's factors. The
        // guard before is dropped first.
        lane.role = None;
        lane.role = match (phase, &lane.reuse) {
            (Phase::First | Phase::TryFirst, Some(r)) => r.first_run::<T>(),
            (Phase::Second | Phase::TrySecond, Some(r)) => r.second_run::<T>(),
            _ => None,
        };
        match phase {
            Phase::Start => {
                self.check_stop()?;
                // The start's Jacobians are kept through retries and the
                // locator, and dropped when an accepted pair moves the
                // start.
                lane.reuse = None;
                lane.reuse = lane.set.keep_jacobians::<T>(lane.d.a);
                lane.r0 = self.tape_out.len();
            }
            Phase::Whole | Phase::First => lane.rewind(u),
            Phase::TryFirst | Phase::Enter => {
                lane.hold();
                lane.rewind(u);
            }
            Phase::WholeEnd => {
                // D223: a failed comparison across regimes can include a
                // jump. The error of the two halves is then estimated
                // against four quarters in the starting regime.
                lane.discard(self);
                let (y1, p1) = lane.y1.take().expect("the one substep ran");
                self.p = p1.expect("kept before a switch");
                put_own(u, lane.set.writes, &y1);
                lane.spare = y1;
            }
            Phase::End => {
                // What the leading nodes at b change besides the state, to
                // drop their run when no trial follows.
                lane.before_end.0.clone_from(&self.occ);
                lane.before_end.1 = Some(self.p.clone());
                lane.r0 = self.tape_out.len();
                put_own(u, lane.set.writes, &lane.y2);
            }
            Phase::TooShort => {
                if let Some(e) = lane.unstable.take() {
                    return Err(e);
                }
                return Err(Error::Run(format!(
                    "DtLessThanMin: cannot bisect a shorter subcycle trial at t = {} with h = {}",
                    lane.d.a, lane.d.h
                )));
            }
            Phase::Second | Phase::Quarter | Phase::TrySecond | Phase::Done => {}
        }
        lane.at = match phase {
            Phase::Start if lane.carried.is_some() => At::Limits,
            Phase::Start | Phase::WholeEnd | Phase::End => At::Lead(0),
            Phase::Done => At::Close,
            _ => At::Rest(lane.set.after),
        };
        self.trial_settle(lane, u);
        Ok(())
    }

    /// Whether the last record since `mark` is one of the group's `leaves`
    /// with fixed steps that left no finite state. An adaptive leaf has
    /// shortened its step already.
    fn ended_unstable(&self, mark: usize, leaves: &[usize]) -> bool {
        matches!(
            self.tape_out[mark..].last(),
            Some(TapeRecord::Leaf {
                path,
                retcode: Retcode::Unstable,
                ..
            }) if leaves.iter().any(|&k| {
                let leaf = &self.sched.leaves[k];
                leaf.dt_mode != crate::leaf::DtMode::Adaptive && path.node().is_some_and(|id| **id == *leaf.id)
            })
        )
    }

    /// Moves a run past the positions that have nothing to evaluate.
    fn trial_settle(&mut self, lane: &mut TrialLane<'_, 'p, T>, u: &mut [T]) {
        loop {
            let phase = lane.d.phase;
            lane.at = match lane.at {
                At::Rest(i) if i == lane.set.nodes().0.len() => {
                    self.trial_rested(lane, u);
                    match phase {
                        Phase::Whole | Phase::Second => At::Close,
                        _ => At::Lead(0),
                    }
                }
                At::Lead(i) if i == lane.set.after => {
                    if phase == Phase::Start {
                        lane.chords.accept();
                    }
                    At::Regime
                }
                At::Regime if !lane.wants_regime() => match phase {
                    Phase::Start => At::Limits,
                    _ => At::Close,
                },
                At::Limits if lane.set.spec.is_none() => {
                    lane.lim = f64::INFINITY;
                    At::Pair
                }
                At::Pair if !lane.d.unsized_pair() => {
                    lane.pair = f64::NAN;
                    At::Close
                }
                // The run config gives the first pair's size.
                At::Pair if lane.set.tol.first_step.is_some() => {
                    let most = lane.d.room(lane.lim);
                    let h = lane.set.tol.first_step.expect("checked");
                    lane.pair = first_pair_size(lane.d.a, h.min(most), most);
                    At::Close
                }
                _ => return,
            };
        }
    }

    /// The nodes of the rest of the child ran.
    fn trial_rested(&mut self, lane: &mut TrialLane<'_, 'p, T>, u: &mut [T]) {
        lane.role = None;
        match lane.d.phase {
            Phase::First => lane.r0 = self.tape_out.len(),
            Phase::TrySecond | Phase::Enter => lane.trial = None,
            Phase::Quarter if lane.d.k == 3 => {
                lane.trial = None;
                lane.keep_y1(u, None);
            }
            _ => {}
        }
    }

    /// Runs what the lane stands at, and moves it on.
    pub(super) fn trial_step(
        &mut self,
        lane: &mut TrialLane<'_, 'p, T>,
        u: &mut [T],
    ) -> Result<(), Error> {
        let r = self.trial_node(lane, u);
        self.trial_moved(lane, u, r)
    }

    /// Runs what the lane stands at.
    pub(super) fn trial_node(
        &mut self,
        lane: &mut TrialLane<'_, 'p, T>,
        u: &mut [T],
    ) -> Result<(), Error> {
        let (from, to) = lane.d.span();
        let (children, increments) = lane.set.nodes();
        let to = if lane.d.phase == Phase::Start {
            from
        } else {
            to
        };
        match lane.at {
            At::Rest(i) if lane.set.whole => {
                debug_assert_eq!(i, 0);
                self.exec(&lane.set.gr.child, u, from, to, false)
            }
            At::Rest(i) => self.exec_child(children, increments, i, &mut lane.history, u, from, to),
            At::Lead(i) => self.exec_child(children, increments, i, &mut lane.led, u, to, to),
            At::Regime => {
                let l = lane.set.loc.as_ref().expect("located regimes");
                lane.regime = Some(l.eval(u, &self.p, to)?);
                Ok(())
            }
            At::Limits => {
                let s = lane.set.spec.expect("limits");
                lane.lim = s.limit_at(u, &self.p, from, lane.set.g)?.0;
                Ok(())
            }
            At::Pair => {
                // D211: the first pair's size is estimated from the child's
                // leaves at the state the leading nodes leave.
                let (gr, tol) = (lane.set.gr, lane.set.tol);
                let room = lane.d.room(lane.lim);
                let scales = self.trial_scales(lane, u)?;
                lane.pair = self.first_pair(gr, u, from, room, &scales, tol.order);
                lane.pair_scales = Some(scales);
                Ok(())
            }
            At::Close => Ok(()),
        }
    }

    /// The lane's evaluation gave `r`: it moves on, or, where a failure
    /// only leaves a question open, ends the run there.
    pub(super) fn trial_moved(
        &mut self,
        lane: &mut TrialLane<'_, 'p, T>,
        u: &mut [T],
        r: Result<(), Error>,
    ) -> Result<(), Error> {
        if let Err(e) = r {
            match lane.d.phase {
                Phase::WholeEnd | Phase::Quarter => {}
                // A leaf's step that gives a non-finite state rejects the
                // trial, as a non-finite error does (spec/methods.md §18.3).
                Phase::Whole | Phase::First | Phase::Second
                    if matches!(lane.at, At::Rest(_))
                        && self.ended_unstable(lane.at().mark, &lane.set.gr.leaves) =>
                {
                    lane.failed = Some(e);
                }
                _ => return Err(e),
            }
            lane.at = At::Close;
            return Ok(());
        }
        lane.at = match lane.at {
            At::Rest(i) => At::Rest(i + 1),
            At::Lead(i) => At::Lead(i + 1),
            At::Regime if lane.d.phase == Phase::Start => At::Limits,
            At::Limits => At::Pair,
            At::Regime | At::Pair | At::Close => At::Close,
        };
        self.trial_settle(lane, u);
        Ok(())
    }

    /// Ends the run in progress: its outcome, and what the group's trials
    /// ask for next.
    pub(super) fn trial_close(
        &mut self,
        lane: &mut TrialLane<'_, 'p, T>,
        u: &mut [T],
    ) -> Result<(), Error> {
        let regime = lane.regime.take();
        if let Some(e) = lane.failed.take() {
            let was = lane.d;
            lane.d.failed();
            self.trial_judged(lane, was, u);
            lane.unstable = Some(e);
            return Ok(());
        }
        match lane.d.phase {
            Phase::Start => self.trial_started(lane, u, regime)?,
            Phase::Enter => {
                lane.discard(self);
                lane.to_start(u);
                let entered = regime.filter(|r| lane.changed(&lane.masks, r));
                if entered.is_some() {
                    let start = lane.start.as_mut().expect("a trial has its start");
                    lane.set.preset(&entered, &mut start.preset);
                    start.regime = entered;
                    // The Jacobians of the run are those of the regimes
                    // left, and so are the solves' kept ones (D310).
                    lane.chords.clear();
                    lane.reuse = None;
                    lane.reuse = lane.set.keep_jacobians::<T>(lane.d.a);
                }
                lane.d.entered();
            }
            Phase::Whole => {
                // Compared with the halves and then discarded. Before a
                // switch the error is that of the trial up to it, and the
                // event trial itself takes its halves alone.
                let p1 = lane.d.probing().then(|| self.p.clone());
                lane.keep_y1(u, p1);
                lane.discard(self);
                lane.d.ran_whole();
            }
            Phase::First => {
                lane.history_from_led();
                // D215: a trial tested for crossing is tested at its
                // midpoint too, after the leading nodes there, whose
                // records belong to the second half.
                lane.middle = regime;
                let r1 = self.tape_out.len();
                self.stamp_solves(lane.r0..r1, lane.d.b - lane.d.m);
                lane.d.ran_first();
            }
            Phase::Second => {
                lane.set.own(u, &mut lane.y2);
                lane.trial = None;
                let y1 = lane.y1.as_ref().map(|(y1, _)| &y1[..]);
                let e = lane.set.error(lane.at(), y1, &lane.y2);
                let was = lane.d;
                lane.d.compared(e);
                self.trial_judged(lane, was, u);
            }
            Phase::WholeEnd => {
                lane.discard(self);
                let crossed = regime.is_some_and(|rb| lane.changed(&lane.masks, &rb));
                let was = lane.d;
                lane.d.whole_ended(crossed);
                if lane.d.phase == Phase::Quarter {
                    lane.counts = (self.rhs_calls, self.integral, self.stop_states.len());
                    // D219 uses a separate point cache for the quarters;
                    // D273 keeps the trial's matrix, with no pair role.
                    let mode = lane.set.tol.jacobian_reuse_mode();
                    lane.quarters = (mode == crate::leaf::JacobianReuse::Start)
                        .then(|| lane.set.keep_jacobians::<T>(lane.d.a))
                        .flatten();
                    lane.hold();
                    lane.rewind(u);
                }
                self.trial_judged(lane, was, u);
            }
            Phase::Quarter => {
                lane.history_from_led();
                let last = lane.d.k == 3;
                let was = lane.d;
                let left = !regime.is_some_and(|r| !lane.changed(&lane.masks, &r));
                let TrialLane { d, set, y2, .. } = lane;
                let start = lane.start.as_ref().expect("a trial has its start");
                let y4 = lane.y1.as_ref().map(|(y4, _)| &y4[..]);
                d.ran_quarter(left, || set.error(start, y4, y2));
                if left || last {
                    lane.trial = None;
                    lane.quarters = None;
                    lane.discard(self);
                    self.rhs_calls = lane.counts.0;
                    self.integral = lane.counts.1;
                    self.stop_states.truncate(lane.counts.2);
                    self.trial_judged(lane, was, u);
                }
            }
            Phase::End => return self.trial_ended(lane, u, regime.expect("tested for crossing")),
            Phase::TryFirst => {
                lane.history_from_led();
                lane.middle = regime;
                lane.d.tried_first();
            }
            Phase::TrySecond => {
                lane.discard(self);
                return self.trial_tried(lane, regime.expect("a location"));
            }
            Phase::TooShort | Phase::Done => {}
        }
        Ok(())
    }

    /// The leading nodes ran at a trial's start, unless the accepted trial
    /// that ended there ran them: what a trial from there begins with.
    fn trial_started(
        &mut self,
        lane: &mut TrialLane<'_, 'p, T>,
        u: &mut [T],
        regime: Option<Regime>,
    ) -> Result<(), Error> {
        let scales = match lane.pair_scales.take() {
            Some(scales) => scales,
            None => self.trial_scales(lane, u)?,
        };
        // The start before gives its memory.
        let mut start = lane.start.take().unwrap_or_else(|| Start {
            y: Vec::new(),
            scales: scales.clone(),
            history: Vec::new(),
            records: 0..0,
            mark: 0,
            persist: Vec::new(),
            occ: Occurrences::default(),
            p: self.p.clone(),
            regime: None,
            preset: Arc::default(),
        });
        let (records, regime) = match lane.carried.take() {
            Some(c) => {
                start.history = c.history;
                (c.records, Some(c.regime))
            }
            None => {
                // After an event, the regime of the switched iterate the
                // event trial repeats: its end is in it by construction,
                // which a fresh evaluation need not confirm where the
                // regime comes of a solve converged only to its tolerance.
                let post = lane.pre_event.as_ref().map(|(_, post)| post.clone());
                let regime = regime.or(post.filter(|_| lane.set.loc.is_some()));
                let records = lane.r0..self.tape_out.len();
                std::mem::swap(&mut start.history, &mut lane.led);
                lane.led.clear();
                (records, regime)
            }
        };
        lane.set.own(u, &mut start.y);
        lane.set.preset(&regime, &mut start.preset);
        start.occ.clone_from(&self.occ);
        start.persist.clear();
        let persist = |&k: &usize| self.persist[k - self.persist_start].clone();
        (start.persist).extend(lane.set.gr.leaves.iter().map(persist));
        start.p = self.p.clone();
        (start.scales, start.records, start.regime) = (scales, records, regime);
        start.mark = self.tape_out.len();
        lane.start = Some(start);
        let first = lane.d.unsized_pair();
        lane.d.started(lane.lim, lane.pair);
        // D315: an invocation that starts on a threshold takes the regimes
        // the solution enters, those after a short run.
        let regime = &lane.at().regime;
        if let (true, Some(l), Some(ra)) = (first, &lane.set.loc, regime) {
            if l.on_threshold(&lane.masks, ra) {
                lane.d.enter(start_run_size(lane.d.a, lane.d.h));
            }
        }
        lane.unstable = None;
        lane.drop_y1();
        lane.event_from = None;
        Ok(())
    }

    /// The tolerances of the trials from the state `u` the leading nodes
    /// left at their start.
    fn trial_scales(&self, lane: &TrialLane<'_, 'p, T>, u: &[T]) -> Result<Arc<Tolerances>, Error> {
        let (gr, tol) = (lane.set.gr, &lane.set.fixed.scales);
        let scales = crate::abstol::NamedAbstol::at(
            gr.named_abstol.as_deref(),
            tol,
            &|j| u[j].to_f64(),
            u.len(),
            &self.p,
            lane.d.a,
            &|j| self.sched.leaves[gr.leaves[0]].dof_names.describe(j),
        )?;
        Ok(match scales {
            std::borrow::Cow::Borrowed(_) => tol.clone(),
            std::borrow::Cow::Owned(at) => Arc::new(at),
        })
    }

    /// A trial was judged: what the outcome changes besides its control.
    /// `was` is the control before.
    fn trial_judged(&mut self, lane: &mut TrialLane<'_, 'p, T>, was: Trials, u: &mut [T]) {
        match lane.d.phase {
            // Accepted, without a test for crossing.
            Phase::Start | Phase::Done => {
                put_own(u, lane.set.writes, &lane.y2);
                self.stamp_solves(lane.at().records.clone(), was.b - was.a);
                lane.pre_event = lane.event_from.take();
                if lane.pre_event.is_some() {
                    lane.chords.clear();
                } else {
                    lane.chords.accept();
                }
                lane.progress.substeps += 2;
            }
            // Its error is looked at again, or its end is tested.
            Phase::WholeEnd | Phase::Quarter | Phase::End => {}
            // Rejected, or the check before a switch passed.
            _ => {
                lane.discard(self);
                lane.drop_y1();
                if !lane.d.event() {
                    lane.progress.rejected += 1;
                    lane.unstable = None;
                    lane.event_from = None;
                }
            }
        }
    }

    /// D212: a trial not located is tested for crossing at its end, after
    /// the leading nodes the next trial starts from, and (D215) at its
    /// midpoint: a trial whose midpoint is past a switch can end in the
    /// regime it started in, its maps and solves having taken the new one
    /// at the midpoint and its leaves the held one after it.
    fn trial_ended(
        &mut self,
        lane: &mut TrialLane<'_, 'p, T>,
        u: &mut [T],
        rb: Regime,
    ) -> Result<(), Error> {
        let (a, b) = (lane.d.a, lane.d.b);
        let p_b = lane.before_end.1.take().expect("kept before the run");
        let (r0, r1) = (lane.r0, self.tape_out.len());
        let history = std::mem::take(&mut lane.led);
        let l = lane.set.loc.as_ref().expect("tested for crossing");
        let start = lane.start.as_ref().expect("a trial has its start");
        let ra = start.regime.as_ref().expect("a located regime");
        let middle = lane.middle.take().expect("tested at the midpoint");
        // Right after an event, the elements it changed that change again
        // are taken held, for the rest of the invocation.
        let either_changed = |masks: &[Option<Vec<bool>>]| {
            l.any_changed(masks, ra, &rb) || l.any_changed(masks, ra, &middle)
        };
        let all = either_changed(&lane.masks);
        if let Some((pre, post)) = &lane.pre_event {
            lane.masks = l.without_repeats(&lane.masks, (pre, post), ra, &rb);
            lane.masks = l.without_repeats(&lane.masks, (pre, post), ra, &middle);
        }
        let crossed = either_changed(&lane.masks);
        lane.d.ended(crossed);
        if crossed {
            // It crossed: located, neither accepted nor rejected.
            let changed = either(
                l.changed(&lane.masks, ra, &rb),
                &l.changed(&lane.masks, ra, &middle),
            );
            let mut monitors = l.monitors(&lane.masks, &changed, ra, &rb);
            for x in l.monitors(&lane.masks, &changed, ra, &middle) {
                if !monitors.iter().any(|y| (y.0, y.1) == (x.0, x.1)) {
                    monitors.push(x);
                }
            }
            let tol = relative_location_tol(a, b, lane.set.tol.reltol);
            let several = l.several(&lane.masks, ra, &[&middle, &rb]);
            let locator = crate::locate::SwitchLocator::new(
                b - a,
                tol,
                located_phi(&monitors, ra),
                run_phi(&monitors, &middle, &rb),
                !monitors.is_empty(),
            );
            lane.discard(self);
            lane.locating = Some(Locating {
                locator,
                masks: lane.masks.clone(),
                monitors,
                tol,
                coarse: tol,
                fine: fine_location_tol(a, b).min(tol),
                several,
                close: false,
                crossed: (middle, rb),
                switched: None,
                margin: false,
            });
            return self.trial_locate(lane);
        }
        // Not crossed, or, right after an event, crossed only the switches
        // it took again: back (a sliding surface, where both regimes drive
        // the state to the switch) or once more (a switch the event did not
        // take, as where the regime comes of a solve converged only to its
        // tolerance). That trial is taken held, as without `locate` (D209).
        if all {
            crate::lanes::count(&LOCATE_STATS[1], 1);
        }
        self.stamp_solves(lane.at().records.clone(), b - a);
        if lane.d.phase == Phase::Done {
            // No trial follows in this invocation: the state at t1 is the
            // halves', as without `locate`, and the run of the leading
            // nodes there is dropped (the next invocation runs them at its
            // own start).
            self.tape_out.truncate(r0);
            self.occ.clone_from(&lane.before_end.0);
            self.p = p_b;
            put_own(u, lane.set.writes, &lane.y2);
        } else {
            // `u` holds the state the leading nodes left.
            lane.carried = Some(Carried {
                history,
                records: r0..r1,
                regime: rb,
            });
        }
        lane.chords.accept();
        lane.progress.substeps += 2;
        lane.pre_event = None;
        Ok(())
    }

    /// The next run of a location (spec/methods.md §18.6, D212, D214, D215,
    /// D312): an iterate of the bracket `(lo, hi]` of trial sizes such that
    /// the second run of a trial of size `lo` is in the regime of its start
    /// at its midpoint and its end and that of size `hi` is not, until it
    /// is at most the location tolerance wide; then one more,
    /// [`LOCATION_SHARE`] of the trial (the fine tolerance, where that is
    /// more) past `hi`, which resolves the switches that rounding splits at
    /// `hi` (D303). A bracket still wider than the tolerance after 200
    /// iterates ends the run with `LocationFailure` (spec/methods.md §12).
    fn trial_locate(&mut self, lane: &mut TrialLane<'_, 'p, T>) -> Result<(), Error> {
        let (a, b) = (lane.d.a, lane.d.b);
        let h = b - a;
        loop {
            let w = lane.locating.as_mut().expect("a location");
            let width = w.locator.hi() - w.locator.lo();
            let finer = w.several || w.close;
            if finer || width > w.coarse {
                if let Some(x) = w.locator.next() {
                    crate::lanes::count(&LOCATE_STATS[2], 1);
                    w.margin = false;
                    lane.d.try_size(x);
                    return Ok(());
                }
            }
            if width > if finer { w.tol } else { w.coarse } {
                return Err(Error::Run(format!(
                    "LocationFailure: the switch of a trial from t = {a} to {b} is bracketed in ({}, {}] after {} iterates, wider than {} (spec/methods.md §18.6)",
                    a + w.locator.lo(),
                    a + w.locator.hi(),
                    w.locator.iterates(),
                    w.tol
                )));
            }
            // Under the old rates a trial can cross a second threshold that
            // the first switch would have kept it from: where several
            // elements have switched, location goes on at the fine tolerance
            // until the bracket's end holds one.
            if !w.several || width <= w.fine {
                // At `hi` rounding decides which of the switches of one
                // quantity have switched. Past it by the margin all have,
                // and the event trial ends there.
                let x = w.locator.hi() + (LOCATION_SHARE * h).max(w.fine);
                if x < h {
                    w.margin = true;
                    lane.d.try_size(x);
                    return Ok(());
                }
                let past = w.crossed.1.clone();
                if self.trial_past(lane, h, past) {
                    return Ok(());
                }
            }
            let w = lane.locating.as_mut().expect("a location");
            w.tol = w.fine;
            w.locator.tighten(w.fine);
        }
    }

    /// The trial past the switch, of size `x`, ends in the regime `past`:
    /// located, or, where that is another switch right after the first and
    /// the bracket is not at the fine tolerance, which alone tells whether
    /// rounding separates them, not yet.
    fn trial_past(&mut self, lane: &mut TrialLane<'_, 'p, T>, x: f64, past: Regime) -> bool {
        let l = lane.set.loc.as_ref().expect("a location");
        let ra = lane.at().regime.as_ref().expect("a located regime");
        let w = lane.locating.as_ref().expect("a location");
        let width = w.locator.hi() - w.locator.lo();
        // The margin can replace the first switch with another.
        let (middle, end) = w.switched.as_ref().unwrap_or(&w.crossed);
        let done = width <= w.fine || !l.several(&w.masks, ra, &[middle, end, &past]);
        if done {
            self.trial_located(lane, x, past);
        } else {
            lane.locating.as_mut().expect("a location").close = true;
        }
        done
    }

    /// A location run ended in the regime `r`.
    fn trial_tried(&mut self, lane: &mut TrialLane<'_, 'p, T>, r: Regime) -> Result<(), Error> {
        let x = lane.d.x;
        if lane.locating.as_ref().expect("a location").margin {
            let done = self.trial_past(lane, x, r);
            crate::lanes::count(&LOCATE_STATS[if done { 3 } else { 2 }], 1);
            if done {
                return Ok(());
            }
            let w = lane.locating.as_mut().expect("a location");
            w.tol = w.fine;
            w.locator.tighten(w.fine);
            return self.trial_locate(lane);
        }
        // D215: switched at its midpoint or its end.
        let middle = lane.middle.take().expect("an iterate's midpoint");
        let w = lane.locating.as_ref().expect("a location");
        let switched = lane.changed(&w.masks, &middle) || lane.changed(&w.masks, &r);
        let several = switched.then(|| {
            let l = lane.set.loc.as_ref().expect("a location");
            let ra = lane.at().regime.as_ref().expect("a located regime");
            l.several(&w.masks, ra, &[&middle, &r])
        });
        let w = lane.locating.as_mut().expect("a location");
        w.locator
            .update(x, switched, run_phi(&w.monitors, &middle, &r));
        if let Some(several) = several {
            w.several = several;
            w.switched = Some((middle, r));
        }
        self.trial_locate(lane)
    }

    /// The run past the switch, of size `x`, ended in the regime `past`:
    /// the event trial takes its size, or, back in the start's regime
    /// there, that of the switched iterate.
    fn trial_located(&mut self, lane: &mut TrialLane<'_, 'p, T>, x: f64, past: Regime) {
        let w = lane.locating.take().expect("a location");
        let (hi, regime) = if lane.changed(&w.masks, &past) {
            (x, past)
        } else {
            (w.locator.hi(), w.switched.unwrap_or(w.crossed).1)
        };
        lane.d.located(w.locator.lo(), hi);
        crate::lanes::count(&LOCATE_STATS[0], 1);
        let from = lane.at().regime.clone().expect("a located regime");
        lane.event_from = Some((from, regime));
        lane.drop_y1();
    }
}

impl<T: Scalar> TrialLane<'_, '_, T> {
    /// Whether `r` differs from the trial start's regime where `masks`
    /// compare them.
    fn changed(&self, masks: &[Option<Vec<bool>>], r: &Regime) -> bool {
        let l = self.set.loc.as_ref().expect("a located regime");
        let ra = self.at().regime.as_ref().expect("a located regime");
        l.any_changed(masks, ra, r)
    }
}
