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
    sixteens: Blocks<T, 16>,
    eight: Blocks<T, 8>,
    four: Blocks<T, 4>,
    two: Blocks<T, 2>,
    one: Blocks<T, 1>,
    /// Per lane, whether its factorization succeeded.
    ok: Vec<bool>,
}

/// Blocks of `W` lanes each, from lane `first` on.
#[derive(Debug, Clone)]
struct Blocks<T, const W: usize> {
    first: usize,
    /// Slot `s` of lane `l` of block `b` at `[b·len + s][l]`.
    lu: Vec<[T; W]>,
    x: Vec<[T; W]>,
}

impl<T: Scalar, const W: usize> Blocks<T, W> {
    fn new(pattern: &StaticBlockPattern) -> Self {
        Blocks {
            first: 0,
            lu: Vec::new(),
            x: vec![[T::zero(); W]; pattern.size()],
        }
    }

    fn factor(
        &mut self,
        pattern: &StaticBlockPattern,
        first: usize,
        lanes: &[(&[T], T)],
        ok: &mut Vec<bool>,
    ) {
        self.first = first;
        let len = pattern.len();
        self.lu.resize(lanes.len() / W * len, [T::zero(); W]);
        if len == 0 {
            ok.extend(lanes.iter().map(|_| true));
            return;
        }
        for (lu, lanes) in (self.lu.chunks_exact_mut(len)).zip(lanes.chunks_exact(W)) {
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

    fn solve(&mut self, pattern: &StaticBlockPattern, b: &mut [Option<&mut [T]>]) {
        let (len, n) = (pattern.len(), pattern.size());
        if len == 0 || self.lu.is_empty() {
            return;
        }
        let b = b[self.first..].chunks_exact_mut(W);
        for (lu, b) in self.lu.chunks_exact(len).zip(b) {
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
        StaticBlockLanes {
            sixteens: Blocks::new(&pattern),
            eight: Blocks::new(&pattern),
            four: Blocks::new(&pattern),
            two: Blocks::new(&pattern),
            one: Blocks::new(&pattern),
            ok: Vec::new(),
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
        let (p, ok) = (&*self.pattern, &mut self.ok);
        ok.clear();
        let mut at = 0;
        let mut next = |n: usize| {
            at += n;
            (at - n, &lanes[at - n..at])
        };
        let n = lanes.len();
        let (first, l) = next(n / 16 * 16);
        self.sixteens.factor(p, first, l, ok);
        let (first, l) = next(n & 8);
        self.eight.factor(p, first, l, ok);
        let (first, l) = next(n & 4);
        self.four.factor(p, first, l, ok);
        let (first, l) = next(n & 2);
        self.two.factor(p, first, l, ok);
        let (first, l) = next(n & 1);
        self.one.factor(p, first, l, ok);
    }

    /// Per lane, whether its factorization succeeded.
    pub fn ok(&self) -> &[bool] {
        &self.ok
    }

    /// Solves the systems of the lanes given, `b` holding for every lane of
    /// the last factorization its right-hand side in leaf order, or `None`
    /// for one that has left. A failed lane's result is unspecified.
    pub fn solve(&mut self, b: &mut [Option<&mut [T]>]) {
        assert_eq!(b.len(), self.ok.len());
        let p = &*self.pattern;
        self.sixteens.solve(p, b);
        self.eight.solve(p, b);
        self.four.solve(p, b);
        self.two.solve(p, b);
        self.one.solve(p, b);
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
