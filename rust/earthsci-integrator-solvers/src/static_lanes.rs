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

use crate::static_block::StaticBlockPattern;
use crate::Scalar;
use std::sync::Arc;

/// The factors of any number of lanes' blocks over one pattern.
#[derive(Debug, Clone)]
pub struct StaticBlockLanes<T> {
    pattern: Arc<StaticBlockPattern>,
    factors: Factors<T>,
}

/// Numerical storage can outlive the pattern in a batch cache.
#[derive(Debug, Clone)]
pub(crate) struct Factors<T> {
    sixteens: Blocks<T, 16>,
    eight: Blocks<T, 8>,
    four: Blocks<T, 4>,
    two: Blocks<T, 2>,
    one: Blocks<T, 1>,
    /// Per lane, whether its factorization succeeded.
    ok: Vec<bool>,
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

    fn reserve(&mut self, pattern: &StaticBlockPattern, n: usize) {
        if n >= W && self.lu.capacity() == 0 {
            self.lu.reserve_exact(pattern.len());
        }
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
        Self {
            factors: Factors::new(&pattern),
            pattern,
        }
    }

    /// The pattern the factors follow.
    pub fn pattern(&self) -> &Arc<StaticBlockPattern> {
        &self.pattern
    }

    /// Factors `σI − J` of each lane, from its Jacobian in slot order and its
    /// `σ`, each entry rounded once. A lane fails when a pivot of it is zero
    /// or not finite, or a factor is not finite ([`Self::ok`]).
    pub fn factor(&mut self, lanes: &[(&[T], T)]) {
        self.factors
            .factor_iter(&self.pattern, lanes.len(), lanes.iter().copied());
    }

    /// Per lane, whether its factorization succeeded.
    pub fn ok(&self) -> &[bool] {
        self.factors.ok()
    }

    /// Solves the systems of the lanes given, `b` holding for every lane of
    /// the last factorization its right-hand side in leaf order, or `None`
    /// for one that has left. A failed lane's result is unspecified.
    pub fn solve(&mut self, b: &mut [Option<&mut [T]>]) {
        assert_eq!(b.len(), self.ok().len());
        self.factors
            .solve_iter(&self.pattern, b.iter_mut().map(Option::as_deref_mut));
    }
}

impl<T: Scalar> Factors<T> {
    pub(crate) fn new(pattern: &StaticBlockPattern) -> Self {
        Self {
            sixteens: Blocks::new(pattern),
            eight: Blocks::new(pattern),
            four: Blocks::new(pattern),
            two: Blocks::new(pattern),
            one: Blocks::new(pattern),
            ok: Vec::new(),
        }
    }

    pub(crate) fn factor_iter<'a>(
        &mut self,
        p: &StaticBlockPattern,
        n: usize,
        mut lanes: impl Iterator<Item = (&'a [T], T)>,
    ) {
        // A smaller active set may need any of the remainder widths.
        self.eight.reserve(p, n);
        self.four.reserve(p, n);
        self.two.reserve(p, n);
        self.one.reserve(p, n);
        let ok = &mut self.ok;
        ok.clear();
        self.sixteens.factor(p, n / 16 * 16, &mut lanes, ok);
        self.eight.factor(p, n & 8, &mut lanes, ok);
        self.four.factor(p, n & 4, &mut lanes, ok);
        self.two.factor(p, n & 2, &mut lanes, ok);
        self.one.factor(p, n & 1, &mut lanes, ok);
    }

    /// Where the factors lie, for tests of their reuse.
    #[cfg(test)]
    pub(crate) fn storage(&self) -> [usize; 2] {
        let (a, b) = (self.sixteens.lu.as_ptr(), self.two.x.as_ptr());
        [a as usize, b as usize]
    }

    /// Per lane, whether its factorization succeeded.
    pub(crate) fn ok(&self) -> &[bool] {
        &self.ok
    }

    pub(crate) fn solve_iter<'a>(
        &mut self,
        p: &StaticBlockPattern,
        mut b: impl Iterator<Item = Option<&'a mut [T]>>,
    ) {
        self.sixteens.solve(p, &mut b);
        self.eight.solve(p, &mut b);
        self.four.solve(p, &mut b);
        self.two.solve(p, &mut b);
        self.one.solve(p, &mut b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::static_block::StaticBlockLu;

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
                assert_eq!(one.factor(&a), l != 3 && l != 5, "lane {l}");
                assert_eq!(w.ok()[l], l != 3 && l != 5, "lane {l} of {lanes}");
                if l == 6 {
                    assert!((0..n).all(|i| b[l][i] == rhs(l, i)), "untouched");
                } else if w.ok()[l] {
                    let mut x: Vec<f64> = (0..n).map(|i| rhs(l, i)).collect();
                    one.solve(&mut x);
                    for i in 0..n {
                        assert_eq!(b[l][i].to_bits(), x[i].to_bits(), "{l} of {lanes}");
                    }
                }
            }
        }
    }
}
