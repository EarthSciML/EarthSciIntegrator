//! Lock-step Rosenbrock attempts over a batch of lanes (D232,
//! docs/design_lane_batching.md §7.2 tier B).
//!
//! Every lane of a batch is one independent integration (a grouped
//! subcycle's group, for instance) with its own state, time, step size and
//! controller. [`attempt`] runs one step attempt of the transformed form
//! for all the given lanes together, stage by stage: the Jacobian of every
//! lane, then every lane's `W` factored, then each stage's right-hand side
//! for every lane, and so on. The kernel is written once against
//! [`RosLanes`], the operations it needs from a backend over a set of
//! lanes, as `xla_step.rs`'s `erk_step` is against its `StepExec` (D202):
//! the host instantiates it with each lane's own [`RosWork`] and
//! [`Rosenbrock`]'s phase functions (the ones its scalar `step` calls, so
//! each lane's arithmetic is the scalar step's, bit for bit), and its
//! evaluations as one batched call per document; a device backend would
//! instantiate it with lane-vector operations, masked chunks and a live
//! count.
//!
//! Lanes whose `W` is singular leave the attempt after the
//! factorization, as the scalar step returns there (spec/methods.md §4.2):
//! only the remaining lanes are evaluated further. The lane sets passed to
//! the backend are always compacted: a lane that has left is never in
//! them.
//!
//! [`RosWork`]: crate::rosenbrock::RosWork

use crate::linalg::{LinearSolver, MatrixStorage};
use crate::rosenbrock::{RosForm, RosWork, Rosenbrock};
use crate::static_block::StaticBlockPattern;
use crate::static_lanes::StaticBlockLanes;
use crate::Scalar;
use std::sync::Arc;

/// The operations a lock-step Rosenbrock attempt needs from a backend,
/// each over the lanes `lanes` (indices into the backend's batch,
/// ascending, every one active). A lane's `u_n`, `t_n` and `h` are its own.
pub trait RosLanes {
    /// The attempt's start: its forcing step and held inputs.
    fn begin(&mut self, lanes: &[usize]);
    /// `J(u_n, t_n)` of each lane.
    fn jac(&mut self, lanes: &[usize]);
    /// `σI − J`, `σ = 1/(h·γ)`, factored per lane; whether each succeeded.
    fn factor(&mut self, lanes: &[usize]) -> Vec<bool>;
    /// These lanes' `W` was singular: their attempt ends here.
    fn singular(&mut self, lanes: &[usize]);
    /// `f_t(u_n, t_n)` of each lane that forms it (spec/methods.md §4.2).
    fn ft(&mut self, lanes: &[usize]);
    /// `U_0 = u_n`.
    fn stage_start(&mut self, lanes: &[usize]);
    /// Stage `i`'s state ([`Rosenbrock::stage_state`]), `i > 0`.
    fn stage_state(&mut self, lanes: &[usize], i: usize);
    /// `f(U_i, t_n + c_i·h)` of each lane, counted.
    fn rhs(&mut self, lanes: &[usize], i: usize);
    /// Stage `i`'s solve ([`Rosenbrock::stage_solve`]).
    fn stage_solve(&mut self, lanes: &[usize], i: usize);
    /// The step's end and error norm ([`Rosenbrock::finish`]).
    fn finish(&mut self, lanes: &[usize]);
}

/// The linear algebra of a batch whose lanes all solve one block each over the
/// same `static_block_lu` pattern (spec/methods.md §4.2): every lane's
/// factorization, and every lane's stage solve, as one pass over the pattern
/// with the lanes innermost ([`StaticBlockLanes`]). Each lane's result is that
/// of [`Rosenbrock::factor_formed`] and [`Rosenbrock::stage_solve`] bit for
/// bit. Keep one from batch to batch: its buffers, one set for each pattern it
/// has met, are used again.
#[derive(Debug)]
pub struct StaticLanes<T> {
    /// The factors' storage, by pattern.
    lu: Vec<StaticBlockLanes<T>>,
    /// The place in `lu` of the last factorization.
    at: usize,
    /// The lanes of the last factorization, ascending.
    lanes: Vec<usize>,
    /// Whether that factorization served its lanes.
    serves: bool,
}

impl<T> Default for StaticLanes<T> {
    fn default() -> Self {
        StaticLanes {
            lu: Vec::new(),
            at: 0,
            lanes: Vec::new(),
            serves: false,
        }
    }
}

/// The pattern and the Jacobian's slots of a lane [`StaticLanes`] serves.
fn static_lane<T: Scalar>(w: &RosWork<T>) -> Option<(&Arc<StaticBlockPattern>, &[T])> {
    match (&w.lu, &w.jac) {
        (
            LinearSolver::StaticBlock(_),
            MatrixStorage::StaticBlock {
                ncells: 1,
                pattern,
                data,
            },
        ) if w.mass.is_none() => Some((pattern, data)),
        _ => None,
    }
}

impl<T: Scalar> StaticLanes<T> {
    /// Factors `σI − J`, `σ = 1/(h·γ)`, of every lane from the Jacobian in its
    /// workspace; `works` gives each lane's index, workspace and `h`, the
    /// indices ascending. Returns whether each succeeded, or `None`, with
    /// nothing done, when a lane has another solver, several cells or another
    /// pattern.
    pub fn factor<'w>(
        &mut self,
        m: &Rosenbrock,
        works: impl Iterator<Item = (usize, &'w RosWork<T>, f64)> + Clone,
    ) -> Option<&[bool]> {
        self.serves = false;
        self.lanes.clear();
        let mut pattern: Option<&Arc<StaticBlockPattern>> = None;
        for (l, w, _) in works.clone() {
            let (p, _) = static_lane(w)?;
            if !pattern.is_none_or(|q| Arc::ptr_eq(p, q)) {
                return None;
            }
            pattern = Some(p);
            self.lanes.push(l);
        }
        let pattern = pattern?;
        let met = |lu: &StaticBlockLanes<T>| Arc::ptr_eq(lu.pattern(), pattern);
        self.at = self.lu.iter().position(met).unwrap_or_else(|| {
            self.lu.push(StaticBlockLanes::new(pattern.clone()));
            self.lu.len() - 1
        });
        let lu = &mut self.lu[self.at];
        lu.factor_iter(
            self.lanes.len(),
            works.map(|(_, w, h)| {
                let (_, jac) = static_lane(w).expect("validated above");
                (jac, T::from_f64(1.0 / (h * m.w_gamma())))
            }),
        );
        self.lanes.iter().for_each(|_| crate::counters::factored());
        self.serves = true;
        Some(lu.ok())
    }

    /// Copies the factors of the `i`-th lane of the last
    /// [`StaticLanes::factor`], which served it, into its own workspace.
    pub fn give(&self, i: usize, w: &mut RosWork<T>) {
        if let (Some(lu), LinearSolver::StaticBlock(own)) = (self.lu.get(self.at), &mut w.lu) {
            lu.lane_into(i, own);
        }
    }

    /// Drops the storage of patterns that nothing else holds: those of runs
    /// that have ended.
    pub fn drop_ended(&mut self) {
        self.lu.retain(|lu| Arc::strong_count(lu.pattern()) > 1);
        self.serves = false;
    }

    /// The lanes' next factorizations are their own.
    pub fn leave(&mut self) {
        self.serves = false;
    }

    /// Stage `i`'s solve ([`Rosenbrock::stage_solve`]) of lanes the last
    /// [`StaticLanes::factor`] served and found regular: `works` gives each
    /// lane's index, workspace, `h` and whether it formed `f_t`, the indices
    /// ascending. `false`, with nothing done, when it served none.
    pub fn stage_solve<'w>(
        &mut self,
        m: &Rosenbrock,
        i: usize,
        works: impl Iterator<Item = (usize, &'w mut RosWork<T>, f64, bool)>,
    ) -> bool {
        let (true, Some(lu)) = (self.serves, self.lu.get_mut(self.at)) else {
            return false;
        };
        // By place in the factorization; a lane that has left has none.
        let mut works = works.peekable();
        lu.solve_iter(self.lanes.iter().map(|l| {
            let (_, w, h, has_ft) = works.next_if(|(index, ..)| index == l)?;
            m.stage_rhs(w, i, h, has_ft);
            // Solve directly in the destination stage.
            w.k[i].copy_from_slice(&w.r);
            Some(&mut w.k[i][..])
        }));
        true
    }
}

/// Whether [`attempt`] runs the method: the transformed form.
pub fn serves(m: &Rosenbrock) -> bool {
    matches!(m.form, RosForm::Transformed { .. })
}

/// One step attempt of the transformed-form method `m` for every lane of
/// `lanes`, in [`Rosenbrock::step`]'s order of operations per lane.
pub fn attempt<E: RosLanes>(m: &Rosenbrock, e: &mut E, lanes: &[usize]) {
    assert!(
        serves(m),
        "{}: a lock-step attempt of the transformed form",
        m.name
    );
    if lanes.is_empty() {
        return;
    }
    e.begin(lanes);
    e.jac(lanes);
    let ok = e.factor(lanes);
    let (live, singular): (Vec<usize>, Vec<usize>) = {
        let mut live = Vec::with_capacity(lanes.len());
        let mut singular = Vec::new();
        for (&l, &o) in lanes.iter().zip(&ok) {
            if o {
                live.push(l);
            } else {
                singular.push(l);
            }
        }
        (live, singular)
    };
    if !singular.is_empty() {
        e.singular(&singular);
    }
    if live.is_empty() {
        return;
    }
    e.ft(&live);
    e.stage_start(&live);
    for i in 0..m.stages {
        if i > 0 {
            e.stage_state(&live, i);
        }
        if m.stage_evaluates(i) {
            e.rhs(&live, i);
        }
        e.stage_solve(&live, i);
    }
    e.finish(&live);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{LinsolveKind, MatrixStorage, Structure};
    use crate::rosenbrock::{RosOutcome, RosWork};
    use crate::tableau::{all_tableaus, Family};

    /// Lane `l` integrates `u' = −k_l u + sin(3t)·u₂, u₂' = −u₂` from its
    /// own state and time.
    struct Toy<'m> {
        m: &'m Rosenbrock,
        w: Vec<RosWork<f64>>,
        u: Vec<Vec<f64>>,
        t: Vec<f64>,
        h: Vec<f64>,
        k: Vec<f64>,
        out: Vec<Option<RosOutcome>>,
        has_ft: Vec<bool>,
    }

    fn f(k: f64, o: &mut [f64], u: &[f64], t: f64) {
        o[0] = -k * u[0] + (3.0 * t).sin() * u[1];
        o[1] = -u[1];
    }
    fn jac(k: f64, m: &mut MatrixStorage<f64>, _u: &[f64], t: f64) {
        m.clear();
        m.add(0, 0, -k);
        m.add(0, 1, (3.0 * t).sin());
        m.add(1, 1, -1.0);
    }
    fn ft(o: &mut [f64], u: &[f64], t: f64) {
        o[0] = 3.0 * (3.0 * t).cos() * u[1];
        o[1] = 0.0;
    }
    fn norm(e: &[f64], _a: &[f64], _b: &[f64]) -> f64 {
        e.iter().map(|x| x.abs()).fold(0.0, f64::max)
    }

    impl RosLanes for Toy<'_> {
        fn begin(&mut self, _lanes: &[usize]) {}
        fn jac(&mut self, lanes: &[usize]) {
            for &l in lanes {
                jac(self.k[l], &mut self.w[l].jac, &self.u[l], self.t[l]);
            }
        }
        fn factor(&mut self, lanes: &[usize]) -> Vec<bool> {
            lanes
                .iter()
                .map(|&l| self.m.factor_formed(&mut self.w[l], self.h[l]).is_some())
                .collect()
        }
        fn singular(&mut self, lanes: &[usize]) {
            for &l in lanes {
                self.out[l] = Some(RosOutcome::Singular);
            }
        }
        fn ft(&mut self, lanes: &[usize]) {
            for &l in lanes {
                ft(self.w[l].ft_mut(), &self.u[l], self.t[l]);
                self.has_ft[l] = true;
            }
        }
        fn stage_start(&mut self, lanes: &[usize]) {
            for &l in lanes {
                self.w[l].y[0].copy_from_slice(&self.u[l]);
            }
        }
        fn stage_state(&mut self, lanes: &[usize], i: usize) {
            for &l in lanes {
                self.m.stage_state(&mut self.w[l], i);
            }
        }
        fn rhs(&mut self, lanes: &[usize], i: usize) {
            for &l in lanes {
                let ti = self.m.stage_time(i, self.t[l], self.h[l]);
                let (o, y) = self.w[l].stage_rhs_io(i);
                f(self.k[l], o, y, ti);
                self.w[l].nf += 1;
            }
        }
        fn stage_solve(&mut self, lanes: &[usize], i: usize) {
            for &l in lanes {
                self.m
                    .stage_solve(&mut self.w[l], i, self.h[l], self.has_ft[l]);
            }
        }
        fn finish(&mut self, lanes: &[usize]) {
            for &l in lanes {
                let mut n = norm;
                self.out[l] = Some(self.m.finish(&mut self.w[l], &self.u[l], Some(&mut n)));
            }
        }
    }

    #[test]
    fn a_lock_step_attempt_is_each_lanes_scalar_step_bit_for_bit() {
        for t in all_tableaus().filter(|t| t.family == Family::Rosenbrock) {
            let m = Rosenbrock::from_tableau(t).unwrap();
            if !serves(&m) {
                continue;
            }
            let lanes = 5;
            let ws = |_| {
                m.workspace::<f64>(2, Structure::Dense, LinsolveKind::DenseLu)
                    .unwrap()
            };
            let mut toy = Toy {
                m: &m,
                w: (0..lanes).map(ws).collect(),
                u: (0..lanes)
                    .map(|l| vec![1.0 + l as f64 * 0.1, 0.5 - l as f64 * 0.05])
                    .collect(),
                t: (0..lanes).map(|l| 0.3 * l as f64).collect(),
                h: (0..lanes).map(|l| 0.01 * (l + 1) as f64).collect(),
                k: (0..lanes).map(|l| 2.0 + l as f64).collect(),
                out: vec![None; lanes],
                has_ft: vec![false; lanes],
            };
            // Lane 2's W is singular: σ = J_00 makes σ − J_00 = 0.
            let gamma = m.w_gamma();
            toy.k[2] = -1.0 / (toy.h[2] * gamma);
            // Every lane but 3, in a compacted set.
            let set = [0, 1, 2, 4];
            attempt(&m, &mut toy, &set);
            for &l in &set {
                let mut w = ws(l);
                let k = toy.k[l];
                let mut ff = |o: &mut [f64], u: &[f64], t: f64| f(k, o, u, t);
                let mut jj = |mm: &mut MatrixStorage<f64>, u: &[f64], t: f64| jac(k, mm, u, t);
                let mut tt = |o: &mut [f64], u: &[f64], t: f64| ft(o, u, t);
                let mut n = norm;
                let o = m.step(
                    &mut w,
                    &mut ff,
                    &mut jj,
                    Some(&mut tt),
                    &toy.u[l],
                    toy.t[l],
                    toy.h[l],
                    None,
                    Some(&mut n),
                );
                let got = toy.out[l].expect("every lane of the set ran");
                match (o, got) {
                    (RosOutcome::Done(Some(a)), RosOutcome::Done(Some(b))) => {
                        assert_eq!(a.to_bits(), b.to_bits(), "{} lane {l}", m.name);
                        for (x, y) in w.unew.iter().zip(&toy.w[l].unew) {
                            assert_eq!(x.to_bits(), y.to_bits(), "{} lane {l}", m.name);
                        }
                        assert_eq!(w.nf, toy.w[l].nf, "{} lane {l}", m.name);
                    }
                    (RosOutcome::Singular, RosOutcome::Singular) => assert_eq!(l, 2),
                    (a, b) => panic!("{} lane {l}: scalar {a:?}, lock-step {b:?}", m.name),
                }
            }
            assert!(
                toy.out[3].is_none(),
                "a lane outside the set is not touched"
            );
        }
    }

    /// Batches over two patterns by turns keep the storage of both, and a
    /// pattern that nothing else holds is dropped.
    #[test]
    fn each_pattern_keeps_its_storage() {
        let t = all_tableaus().find(|t| t.family == Family::Rosenbrock);
        let m = Rosenbrock::from_tableau(t.unwrap()).unwrap();
        let pattern = |edges: &[(usize, usize)]| {
            Arc::new(StaticBlockPattern::new(2, &[0, 1], edges.iter().copied()).unwrap())
        };
        let works = |p: &Arc<StaticBlockPattern>, n: usize| -> Vec<RosWork<f64>> {
            (0..n)
                .map(|_| m.static_block_workspace(2, 1, p.clone()))
                .collect()
        };
        let (a, b) = (pattern(&[(0, 1)]), pattern(&[(1, 0)]));
        let (wa, wb) = (works(&a, 20), works(&b, 3));
        let mut lanes = StaticLanes::default();
        let of = |w: &'_ [RosWork<f64>], lanes: &mut StaticLanes<f64>| {
            let works = w.iter().enumerate().map(|(l, w)| (l, w, 0.1));
            assert_eq!(lanes.factor(&m, works).unwrap(), vec![true; w.len()]);
            lanes.lu[lanes.at].storage()
        };
        let (first, other) = (of(&wa, &mut lanes), of(&wb, &mut lanes));
        assert_ne!(first, other);
        assert_eq!(of(&wa[..17], &mut lanes), first);
        assert_eq!(of(&wb, &mut lanes), other);
        assert_eq!(of(&wa, &mut lanes), first);
        drop((a, wa));
        lanes.drop_ended();
        assert_eq!(lanes.lu.len(), 1);
        assert_eq!(of(&wb, &mut lanes), other);
    }
}
