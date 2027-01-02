//! `static_block_lu` for the lanes of a lock-step batch (spec/methods.md
//! §4.2, spec/partitioning.md §3.5): [`StaticBlockLu`]'s operations in the
//! same order, each over several lanes before the next, the lane innermost.
//!
//! The lanes are held sixteen at a time, one block of factors after the other,
//! so that what a factorization touches stays small however many lanes there
//! are, and every inner loop has a length the compiler knows. What is left
//! over is held in blocks of eight, four, two and one. A lane's result depends on no
//! other lane nor on the block it is in: a lane whose pivot is zero or not
//! finite fails alone, by a comparison per lane and not by a branch.
//!
//! [`StaticBlockLu`]: crate::static_block::StaticBlockLu

use crate::static_block::{StaticBlockLu, StaticBlockPattern};
use crate::Scalar;
use std::any::{Any, TypeId};
use std::sync::{Arc, Mutex, PoisonError};

/// Storage of factors over a pattern, for the batches that take it in turn. It
/// is the pattern's, not a thread's: it serves the next batch on any thread,
/// and ends with the run that built the pattern.
#[derive(Default)]
pub(crate) struct Spares(Mutex<Vec<Spare>>);

/// The storage for one scalar type.
struct Spare {
    scalar: TypeId,
    /// How many there are, in use or not.
    made: usize,
    /// Smallest capacity first, so a wider batch reuses the largest.
    unused: Vec<Box<dyn Any + Send>>,
}

impl Spare {
    fn insert<T: Scalar>(&mut self, factors: Box<Factors<T>>) {
        let fits = |f: &(dyn Any + Send)| {
            f.downcast_ref::<Factors<T>>()
                .expect("of its scalar type")
                .lanes
                <= factors.lanes
        };
        if self.unused.last().is_none_or(|f| fits(f.as_ref())) {
            self.unused.push(factors);
            return;
        }
        let at = self.unused.partition_point(|f| fits(f.as_ref()));
        self.unused.insert(at, factors);
    }
}

impl Spares {
    /// Storage nothing is using, with room for `lanes` lanes. The first call
    /// makes as much as `batches` batches at once need.
    fn take<T: Scalar>(
        &self,
        pattern: &StaticBlockPattern,
        batches: usize,
        lanes: usize,
    ) -> Box<Factors<T>> {
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let scalar = TypeId::of::<T>();
        let at = all
            .iter()
            .position(|s| s.scalar == scalar)
            .unwrap_or_else(|| {
                all.push(Spare {
                    scalar,
                    made: 0,
                    unused: Vec::new(),
                });
                all.len() - 1
            });
        let s = &mut all[at];
        fn of<T: Scalar>(f: &mut Box<dyn Any + Send>) -> &mut Factors<T> {
            f.downcast_mut().expect("of its scalar type")
        }
        let busy = s.made - s.unused.len();
        let needed = batches.saturating_sub(busy).max(1);
        let first = s.unused.len().saturating_sub(needed);
        for f in &mut s.unused[first..] {
            let f = of::<T>(f);
            if f.lanes >= lanes {
                break;
            }
            f.reserve(pattern, lanes);
        }
        while s.unused.len() < needed {
            let f = Box::new(Factors::<T>::new(pattern, lanes));
            s.insert(f);
            s.made += 1;
        }
        // Room for every one to come back.
        s.unused.reserve(s.made - s.unused.len());
        let f = s.unused.pop().expect("just made");
        let mut f = f.downcast::<Factors<T>>().expect("of its scalar type");
        f.ok.clear();
        f.index.clear();
        f
    }

    fn give_back<T: Scalar>(&self, factors: Box<Factors<T>>) {
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let of = |s: &&mut Spare| s.scalar == TypeId::of::<T>();
        if let Some(s) = all.iter_mut().find(of) {
            s.insert(factors);
        }
    }
}

/// A copy of a pattern has storage of its own.
impl Clone for Spares {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Storage is no part of what a pattern is.
impl PartialEq for Spares {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for Spares {}

impl std::fmt::Debug for Spares {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Spares")
    }
}

/// The factors of any number of lanes' blocks over one pattern. Their storage
/// is taken from the pattern and given back at the end.
#[derive(Debug)]
pub struct StaticBlockLanes<T: Scalar> {
    pattern: Arc<StaticBlockPattern>,
    /// `None` only while this is dropped.
    factors: Option<Box<Factors<T>>>,
}

/// The storage of [`StaticBlockLanes`].
#[derive(Debug)]
struct Factors<T> {
    lanes: usize,
    sixteens: Blocks<T, 16>,
    eight: Blocks<T, 8>,
    four: Blocks<T, 4>,
    two: Blocks<T, 2>,
    one: Blocks<T, 1>,
    /// Per lane, whether its factorization succeeded.
    ok: Vec<bool>,
    /// The caller's index of each lane.
    index: Vec<usize>,
}

impl<T: Scalar> Factors<T> {
    fn new(pattern: &StaticBlockPattern, lanes: usize) -> Self {
        let mut f = Factors {
            lanes: 0,
            sixteens: Blocks::new(pattern),
            eight: Blocks::new(pattern),
            four: Blocks::new(pattern),
            two: Blocks::new(pattern),
            one: Blocks::new(pattern),
            ok: Vec::new(),
            index: Vec::new(),
        };
        f.reserve(pattern, lanes);
        f
    }

    /// Room for `lanes` lanes and for any fewer, which can need smaller
    /// blocks.
    fn reserve(&mut self, pattern: &StaticBlockPattern, lanes: usize) {
        if lanes <= self.lanes {
            return;
        }
        self.sixteens.reserve(pattern, lanes / 16);
        self.eight.reserve(pattern, (lanes / 8).min(1));
        self.four.reserve(pattern, (lanes / 4).min(1));
        self.two.reserve(pattern, (lanes / 2).min(1));
        self.one.reserve(pattern, lanes.min(1));
        self.ok.reserve(lanes.saturating_sub(self.ok.len()));
        self.index.reserve(lanes.saturating_sub(self.index.len()));
        self.lanes = lanes;
    }
}

/// Blocks of `W` lanes each.
#[derive(Debug, Clone)]
struct Blocks<T, const W: usize> {
    /// Slot `s` of lane `l` of block `b` at `[b·len + s][l]`.
    lu: Vec<[T; W]>,
    x: Vec<[T; W]>,
}

impl<T: Scalar, const W: usize> Blocks<T, W> {
    fn new(pattern: &StaticBlockPattern) -> Self {
        Blocks {
            lu: Vec::new(),
            x: vec![[T::zero(); W]; pattern.size()],
        }
    }

    fn reserve(&mut self, pattern: &StaticBlockPattern, blocks: usize) {
        let more = (blocks * pattern.len()).saturating_sub(self.lu.len());
        self.lu.reserve_exact(more);
    }

    fn factor<'a>(
        &mut self,
        pattern: &StaticBlockPattern,
        count: usize,
        lanes: &mut impl Iterator<Item = (&'a [T], T)>,
        ok: &mut Vec<bool>,
    ) {
        let len = pattern.len();
        self.lu.resize(count / W * len, [T::zero(); W]);
        if len == 0 {
            ok.extend(lanes.take(count).map(|_| true));
            return;
        }
        for lu in self.lu.chunks_exact_mut(len) {
            let lanes: [_; W] = std::array::from_fn(|_| lanes.next().unwrap());
            let jac: [&[T]; W] = std::array::from_fn(|l| &lanes[l].0[..len]);
            for (s, v) in lu.iter_mut().enumerate() {
                (0..W).for_each(|l| v[l] = -jac[l][s]);
            }
            for &s in pattern.diagonal() {
                (0..W).for_each(|l| lu[s][l] = lanes[l].1 - jac[l][s]);
            }
            ok.extend(pattern.factor_block(lu));
        }
    }

    /// The factors of the block's lane `i` in slot order.
    fn lane(&self, len: usize, i: usize, out: &mut [T]) {
        let lu = &self.lu[i / W * len..][..len];
        out.iter_mut().zip(lu).for_each(|(o, v)| *o = v[i % W]);
    }

    fn solve<'a>(
        &mut self,
        pattern: &StaticBlockPattern,
        rhs: &mut impl Iterator<Item = Option<&'a mut [T]>>,
    ) {
        let (len, n) = (pattern.len(), pattern.size());
        if len == 0 || self.lu.is_empty() {
            return;
        }
        for lu in self.lu.chunks_exact(len) {
            let mut b: [_; W] = std::array::from_fn(|_| rhs.next().unwrap());
            let x = &mut self.x[..n];
            for (l, b) in b.iter().enumerate() {
                match b {
                    Some(b) => (x.iter_mut().zip(&b[..n])).for_each(|(x, &b)| x[l] = b),
                    None => x.iter_mut().for_each(|x| x[l] = T::zero()),
                }
            }
            pattern.solve_block(lu, x);
            for (l, b) in b.iter_mut().enumerate() {
                if let Some(b) = b {
                    (b[..n].iter_mut().zip(&*x)).for_each(|(b, x)| *b = x[l]);
                }
            }
        }
    }
}

impl<T: Scalar> StaticBlockLanes<T> {
    pub fn new(pattern: Arc<StaticBlockPattern>) -> Self {
        Self::for_batches(pattern, 1, 0)
    }

    /// For one of up to `batches` batches at once, of up to `lanes` lanes:
    /// the first makes the storage of them all.
    pub fn for_batches(pattern: Arc<StaticBlockPattern>, batches: usize, lanes: usize) -> Self {
        let factors = Some(pattern.spares.take(&pattern, batches, lanes));
        StaticBlockLanes { pattern, factors }
    }

    fn parts(&mut self) -> (&StaticBlockPattern, &mut Factors<T>) {
        let factors = self.factors.as_mut().expect("held until dropped");
        (&self.pattern, factors)
    }

    /// The caller's index of each lane, kept with the factors.
    pub(crate) fn index(&mut self) -> &mut Vec<usize> {
        &mut self.parts().1.index
    }

    /// The pattern the factors follow.
    pub fn pattern(&self) -> &Arc<StaticBlockPattern> {
        &self.pattern
    }

    /// Factors `σI − J` of each lane, from its Jacobian in slot order and its
    /// `σ`, each entry rounded once. A lane fails when a pivot of it is zero
    /// or not finite, or a factor is not finite ([`Self::ok`]).
    pub fn factor(&mut self, lanes: &[(&[T], T)]) {
        self.factor_iter(lanes.len(), lanes.iter().copied());
    }

    pub(crate) fn factor_iter<'a>(
        &mut self,
        n: usize,
        mut lanes: impl Iterator<Item = (&'a [T], T)>,
    ) {
        let (p, f) = self.parts();
        f.reserve(p, n);
        let ok = &mut f.ok;
        ok.clear();
        f.sixteens.factor(p, n / 16 * 16, &mut lanes, ok);
        f.eight.factor(p, n & 8, &mut lanes, ok);
        f.four.factor(p, n & 4, &mut lanes, ok);
        f.two.factor(p, n & 2, &mut lanes, ok);
        f.one.factor(p, n & 1, &mut lanes, ok);
    }

    /// Copies lane `i`'s factors of the last factorization into `out`, over the
    /// same pattern: what `out` would hold had it factored the lane itself.
    pub fn lane_into(&self, i: usize, out: &mut StaticBlockLu<T>) {
        let f = self.factors.as_ref().expect("held until dropped");
        let (n, len) = (f.ok.len(), self.pattern.len());
        let lu = out.set_factors(f.ok[i]);
        assert_eq!(lu.len(), len, "one block over the same pattern");
        // The lanes lie in order in sixteens, then an eight, a four, a two
        // and a one, each present when the count has that bit.
        let after = |w: usize| i - n / (2 * w) * (2 * w);
        match i {
            _ if i < n / 16 * 16 => f.sixteens.lane(len, i, lu),
            _ if i < n / 8 * 8 => f.eight.lane(len, after(8), lu),
            _ if i < n / 4 * 4 => f.four.lane(len, after(4), lu),
            _ if i < n / 2 * 2 => f.two.lane(len, after(2), lu),
            _ => f.one.lane(len, 0, lu),
        }
    }

    /// Per lane, whether its factorization succeeded.
    pub fn ok(&self) -> &[bool] {
        &self.factors.as_ref().expect("held until dropped").ok
    }

    /// Solves the systems of the lanes given, `b` holding for every lane of
    /// the last factorization its right-hand side in leaf order, or `None`
    /// for one that has left. A failed lane's result is unspecified.
    pub fn solve(&mut self, b: &mut [Option<&mut [T]>]) {
        assert_eq!(b.len(), self.ok().len());
        self.solve_iter(b.iter_mut().map(Option::as_deref_mut));
    }

    pub(crate) fn solve_iter<'a>(&mut self, mut b: impl Iterator<Item = Option<&'a mut [T]>>) {
        let (p, f) = self.parts();
        // Keep LU lengths across checkouts to avoid zero-filling them again.
        // Only a nonempty result makes those entries live.
        if f.ok.is_empty() {
            return;
        }
        f.sixteens.solve(p, &mut b);
        f.eight.solve(p, &mut b);
        f.four.solve(p, &mut b);
        f.two.solve(p, &mut b);
        f.one.solve(p, &mut b);
    }
}

impl<T: Scalar> Clone for StaticBlockLanes<T> {
    fn clone(&self) -> Self {
        let src = self.factors.as_ref().expect("held until dropped");
        let mut copy = Self::for_batches(self.pattern.clone(), 1, src.ok.len());
        if src.ok.is_empty() {
            return copy;
        }
        let dst = copy.parts().1;
        dst.ok.clone_from(&src.ok);
        dst.index.clone_from(&src.index);
        dst.sixteens.lu.clone_from(&src.sixteens.lu);
        dst.eight.lu.clone_from(&src.eight.lu);
        dst.four.lu.clone_from(&src.four.lu);
        dst.two.lu.clone_from(&src.two.lu);
        dst.one.lu.clone_from(&src.one.lu);
        copy
    }
}

impl<T: Scalar> Drop for StaticBlockLanes<T> {
    fn drop(&mut self) {
        if let Some(factors) = self.factors.take() {
            self.pattern.spares.give_back(factors);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_workers_only_retains_one_wide_buffer() {
        for configs in [[(1, 1024), (64, 16)], [(64, 16), (1, 1024)]] {
            let p = Arc::new(StaticBlockPattern::new(1, &[0], []).unwrap());
            for (workers, lanes) in configs.into_iter().cycle().take(4) {
                let _held: Vec<_> = (0..workers)
                    .map(|_| StaticBlockLanes::<f64>::for_batches(p.clone(), workers, lanes))
                    .collect();
            }
            let pool = p.spares.0.lock().unwrap();
            let bytes: usize = pool[0]
                .unused
                .iter()
                .map(|f| {
                    let f = f.downcast_ref::<Factors<f64>>().unwrap();
                    f.sixteens.lu.capacity() * size_of::<[f64; 16]>()
                })
                .sum();
            assert_eq!(bytes, (1024 + 63 * 16) * size_of::<f64>());
        }
    }

    #[test]
    fn a_fresh_borrower_has_no_factored_lanes() {
        let p = Arc::new(StaticBlockPattern::new(1, &[0], []).unwrap());
        let mut first = StaticBlockLanes::new(p.clone());
        first.factor(&[(&[0.0], 2.0)]);
        assert_eq!(first.ok(), &[true]);
        drop(first);
        let mut next = StaticBlockLanes::<f64>::new(p);
        assert!(next.ok().is_empty());
        next.solve(&mut []);
    }

    #[test]
    fn a_clone_keeps_its_own_factors() {
        let p = Arc::new(StaticBlockPattern::new(1, &[0], []).unwrap());
        let mut first = StaticBlockLanes::new(p.clone());
        first.factor(&[(&[0.0], 2.0)]);
        let mut copy = first.clone();
        first.factor(&[(&[0.0], 0.0)]);
        let mut rhs = [6.0];
        copy.solve(&mut [Some(&mut rhs)]);
        assert_eq!(rhs, [3.0]);
        assert_eq!(p.spares.0.lock().unwrap()[0].made, 2);
    }

    /// Any number of lanes gives each lane the bits it has alone, and a lane
    /// with a zero pivot or an infinite entry fails alone.
    #[test]
    fn lanes_have_the_bits_of_each_alone() {
        let n = 9;
        let edges = [
            (0, 3),
            (3, 0),
            (1, 4),
            (4, 1),
            (2, 8),
            (8, 2),
            (5, 6),
            (6, 0),
            (7, 5),
            (8, 7),
            (0, 8),
        ];
        let order = [2, 0, 1, 4, 3, 6, 5, 7, 8];
        let p = Arc::new(StaticBlockPattern::new(n, &order, edges).unwrap());
        let value = |l: usize, i: usize, j: usize| {
            let known = i == j || edges.contains(&(i, j));
            let x = ((l * 37 + i * 13 + j * 7) % 101) as f64 / 101.0 - 0.4;
            match (l, i == j) {
                _ if !known => 0.0,
                // The first pivot.
                (3, true) if i == 2 => 0.0,
                (5, true) if i == 7 => f64::INFINITY,
                (_, true) => 4.0 + x,
                _ => x,
            }
        };
        for lanes in [0, 1, 2, 3, 7, 8, 9, 14, 23, 31, 40] {
            let mut w = StaticBlockLanes::<f64>::new(p.clone());
            // Buffers of another number of lanes before.
            let ones = vec![1.0; p.len()];
            w.factor(&[(&ones[..], 5.0); 17]);
            // σI − J is `value`, with σ the lane's own.
            let sigma = |l: usize| (l % 4) as f64;
            let jac: Vec<Vec<f64>> = (0..lanes)
                .map(|l| {
                    let e = p.entries();
                    let j = |(i, j)| if i == j { sigma(l) } else { 0.0 } - value(l, i, j);
                    e.map(j).collect()
                })
                .collect();
            let given: Vec<_> = (0..lanes).map(|l| (&jac[l][..], sigma(l))).collect();
            w.factor(&given);
            let rhs = |l: usize, i: usize| (l + 3 * i) as f64 - 5.5;
            let mut b: Vec<Vec<f64>> = (0..lanes)
                .map(|l| (0..n).map(|i| rhs(l, i)).collect())
                .collect();
            // Lane 6 has left.
            let mut at: Vec<Option<&mut [f64]>> = (b.iter_mut().enumerate())
                .map(|(l, b)| (l != 6).then_some(&mut b[..]))
                .collect();
            w.solve(&mut at);
            assert_eq!(w.ok().len(), lanes);
            for l in 0..lanes {
                let mut a = vec![0.0; n * n];
                for (s, (i, j)) in p.entries().enumerate() {
                    a[i * n + j] = if i == j {
                        sigma(l) - jac[l][s]
                    } else {
                        -jac[l][s]
                    };
                }
                let mut one = StaticBlockLu::<f64>::new(1, p.clone());
                let mut own = one.clone();
                w.lane_into(l, &mut own);
                assert_eq!(one.factor(&a), l != 3 && l != 5, "lane {l}");
                assert_eq!(w.ok()[l], l != 3 && l != 5, "lane {l} of {lanes}");
                if l == 6 {
                    assert!((0..n).all(|i| b[l][i] == rhs(l, i)), "untouched");
                } else if w.ok()[l] {
                    let mut x: Vec<f64> = (0..n).map(|i| rhs(l, i)).collect();
                    one.solve(&mut x);
                    let mut y: Vec<f64> = (0..n).map(|i| rhs(l, i)).collect();
                    own.solve(&mut y);
                    assert!(x == y, "lane {l}'s own factors");
                    for i in 0..n {
                        assert_eq!(b[l][i].to_bits(), x[i].to_bits(), "{l} of {lanes}");
                    }
                }
            }
        }
    }
}
