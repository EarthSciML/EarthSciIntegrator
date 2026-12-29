//! One Rosenbrock attempt's linear algebra (a factorization and three solves)
//! for a batch of lanes, by the dense factorization with pivoting, by
//! `static_block_lu` a lane at a time, and by its form over the lanes.
//!
//! `static_lanes <pattern file> <dense|single|lanes> <lanes> <solves> <attempts>`
//! prints the time per lane and attempt and a sum of the results' bits. The
//! file holds the block's size, its elimination order, and a `row col` pair
//! per line.
use earthsci_integrator_solvers::linalg::DenseLu;
use earthsci_integrator_solvers::static_block::{StaticBlockLu, StaticBlockPattern};
use earthsci_integrator_solvers::static_lanes::StaticBlockLanes;
use std::{hint::black_box, sync::Arc, time::Instant};

fn main() {
    let args: Vec<String> = std::env::args().filter(|a| a != "--bench").collect();
    let [_, file, kind, rest @ ..] = &args[..] else {
        eprintln!("static_lanes <pattern> <dense|single|lanes> <lanes> <solves> <attempts>");
        return;
    };
    let n: Vec<usize> = rest.iter().map(|x| x.parse().expect("a number")).collect();
    let (lanes, solves, attempts) = (n[0], n[1], n[2]);
    let text = std::fs::read_to_string(file).expect("the pattern");
    let mut lines = text
        .lines()
        .map(|l| (l.split_whitespace().map(|x| x.parse().unwrap())).collect::<Vec<usize>>());
    let n = lines.next().unwrap()[0];
    let order = lines.next().unwrap();
    let edges: Vec<_> = lines.map(|l| (l[0], l[1])).collect();
    let pattern = Arc::new(StaticBlockPattern::new(n, &order, edges.iter().copied()).unwrap());
    // Every lane has a matrix of its own.
    let value = |l: usize, i: usize, j: usize| {
        let x = ((l * 7919 + i * 131 + j * 17) % 1009) as f64 / 1009.0 - 0.5;
        if i == j {
            30.0 + x
        } else {
            x
        }
    };
    let mut dense = vec![vec![0.0; n * n]; lanes];
    for (l, a) in dense.iter_mut().enumerate() {
        for i in 0..n {
            a[i * n + i] = value(l, i, i);
        }
        for &(i, j) in &edges {
            a[j * n + i] = value(l, i, j);
        }
    }
    // As a leaf's lanes hold them, each lane in a workspace of its own.
    let slots: Vec<Vec<f64>> = (dense.iter())
        .map(|a| pattern.entries().map(|(i, j)| -a[j * n + i]).collect())
        .collect();
    let jacs: Vec<(&[f64], f64)> = slots.iter().map(|a| (&a[..], 0.0)).collect();
    let rows: Vec<Vec<f64>> = (dense.iter())
        .map(|a| (0..n * n).map(|k| a[(k % n) * n + k / n]).collect())
        .collect();
    let b0: Vec<Vec<f64>> = (0..lanes)
        .map(|l| (0..n).map(|i| value(l, i, 0)).collect())
        .collect();
    let mut b = b0.clone();
    let mut d: Vec<_> = (0..lanes).map(|_| DenseLu::<f64>::new(n)).collect();
    let mut s: Vec<_> = (0..lanes)
        .map(|_| StaticBlockLu::<f64>::new(1, pattern.clone()))
        .collect();
    let mut w = StaticBlockLanes::<f64>::new(pattern.clone());
    let start = Instant::now();
    for _ in 0..attempts {
        match kind.as_str() {
            "dense" => {
                for (d, a) in d.iter_mut().zip(black_box(&dense)) {
                    assert!(d.factor(a));
                }
            }
            "single" => {
                for (s, a) in s.iter_mut().zip(black_box(&rows)) {
                    assert!(s.factor(a));
                }
            }
            _ => {
                w.factor(black_box(&jacs));
                assert!(w.ok().iter().all(|&ok| ok));
            }
        }
        (b.iter_mut().zip(&b0)).for_each(|(b, b0)| b.copy_from_slice(b0));
        for _ in 0..solves {
            match kind.as_str() {
                "dense" => (d.iter().zip(&mut b)).for_each(|(d, b)| d.solve(b)),
                "single" => (s.iter().zip(&mut b)).for_each(|(s, b)| s.solve(b)),
                _ => {
                    let mut at: Vec<_> = b.iter_mut().map(|b| Some(&mut b[..])).collect();
                    w.solve(&mut at);
                }
            }
        }
        black_box(&b);
    }
    let us = start.elapsed().as_secs_f64() * 1e6 / (attempts.max(1) * lanes) as f64;
    let sum = (b.iter().flatten()).fold(0u64, |h, x| h.wrapping_mul(31).wrapping_add(x.to_bits()));
    println!("{kind} {lanes} lanes, {solves} solves: {us:.3} us per lane and attempt; {sum:016x}; {} entries, {} multiply-adds", pattern.len(), pattern.update_count());
}
