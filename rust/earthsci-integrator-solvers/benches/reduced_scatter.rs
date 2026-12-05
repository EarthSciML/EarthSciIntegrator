//! Time ordered scatter on a reduced matrix with the 13-field, staggered
//! vertical column pattern of EqWeFiC's 2 km idealized thunderstorm.
//! The default fields contain deterministic synthetic values. Two optional
//! little-endian f64 files may supply full Jacobian field outputs instead.
use earthsci_integrator_solvers::{
    implicit::Implicit,
    linalg::{MatrixStorage, ReducedScatter},
    reduction::BlockReduction,
    tableau::tableau,
};
use std::{hint::black_box, sync::Arc, time::Instant};

const LANES: usize = 40 * 40;
const LEVELS: usize = 40;
const NODES: usize = LEVELS + 1;

fn coordinates() -> Vec<(usize, usize, usize)> {
    // Restricted variables, in leaf order: theta[40], w[41], mu, phi[41].
    let (w, mu, phi) = (LEVELS, LEVELS + NODES, LEVELS + NODES + 1);
    let mut points = Vec::new();
    let mut add = |field: usize, level: usize, row: usize, col: usize| {
        // The native program lays out J_1, J_10, ..., J_13, J_2, ..., J_9.
        let plane = match field {
            1 => 0,
            10..=13 => field - 9,
            _ => field + 3,
        } * NODES
            + level;
        points.extend((0..LANES).map(|i| (plane * LANES + i, row * LANES + i, col * LANES + i)));
    };
    for k in 1..LEVELS {
        add(1, k, w + k, k);
    }
    add(2, LEVELS, w + LEVELS, LEVELS - 1);
    for k in 1..LEVELS {
        add(3, k, w + k, k - 1);
    }
    for k in 0..NODES {
        add(4, k, w + k, mu);
    }
    for k in 1..LEVELS {
        add(5, k, w + k, mu);
    }
    add(6, LEVELS, w + LEVELS, mu);
    for k in 1..LEVELS {
        add(7, k, w + k, phi + k);
    }
    add(8, LEVELS, w + LEVELS, phi + LEVELS - 1);
    add(9, LEVELS, w + LEVELS, phi + LEVELS);
    for (field, delta) in [(10, 1), (11, -1), (12, 0)] {
        for k in 1..LEVELS {
            add(
                field,
                k,
                w + k,
                (phi + k).checked_add_signed(delta).unwrap(),
            );
        }
    }
    for k in 0..NODES {
        add(13, k, phi + k, w + k);
    }
    points
}

fn add_indexed(matrix: &mut MatrixStorage<f64>, points: &[(usize, usize, usize)], field: &[f64]) {
    for &(k, r, c) in points {
        matrix.add(r, c, field[k]);
    }
}

fn add_prepared(
    matrix: &mut MatrixStorage<f64>,
    points: &[(usize, usize, usize)],
    cache: &mut ReducedScatter,
    field: &[f64],
) {
    let MatrixStorage::SparseBlock(matrix) = matrix else {
        unreachable!()
    };
    let mut run = matrix
        .prepare_scatter(cache, || points.iter().copied())
        .unwrap();
    run.for_each_run(|source, dst| {
        for (out, k) in dst.iter_mut().zip(source..) {
            *out += field[k];
        }
    });
}

fn main() {
    let points = coordinates();
    let nfields = LEVELS + 2 * NODES + 1;
    let reduction = Arc::new(
        BlockReduction::from_pattern(
            nfields,
            points
                .iter()
                .step_by(LANES)
                .map(|&(_, r, c)| (r / LANES, c / LANES)),
        )
        .unwrap(),
    );
    let count = 13 * NODES * LANES;
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|s| s != "--bench")
        .collect();
    let values: Vec<Vec<f64>> = if args.is_empty() {
        (0..2)
            .map(|v| {
                (0..count)
                    .map(|k| ((k % 199) as f64 - 99.) * 0.125 + v as f64)
                    .collect()
            })
            .collect()
    } else {
        assert_eq!(args.len(), 2, "expected two field files");
        args.iter()
            .map(|p| {
                let b = std::fs::read(p).unwrap();
                assert_eq!(b.len(), count * 8);
                b.chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            })
            .collect()
    };
    let method =
        Implicit::from_tableau(tableau("Theta").unwrap(), Some(0.55), false, false).unwrap();
    let mut indexed: MatrixStorage<f64> = method
        .reduced_block_workspace(nfields * LANES, reduction, false)
        .jac;
    let mut prepared = indexed.clone();
    let mut cache = ReducedScatter::default();
    let start = Instant::now();
    let MatrixStorage::SparseBlock(matrix) = &mut prepared else {
        unreachable!()
    };
    let mut runs = 0;
    matrix
        .prepare_scatter(&mut cache, || points.iter().copied())
        .unwrap()
        .for_each_run(|_, _| runs += 1);
    println!(
        "{} contributions, {runs} runs, setup {:.3} ms",
        points.len(),
        start.elapsed().as_secs_f64() * 1e3
    );

    // Check each input against zeroed matrices while reusing the prepared offsets.
    for (i, field) in values.iter().enumerate() {
        indexed.clear();
        prepared.clear();
        add_indexed(&mut indexed, &points, field);
        add_prepared(&mut prepared, &points, &mut cache, field);
        assert_eq!(indexed.data().len(), prepared.data().len());
        for (slot, (a, b)) in indexed.data().iter().zip(prepared.data()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "input {i}, matrix slot {slot}");
        }
    }

    let repeats = 24;
    println!("pair indexed_ms prepared_ms speedup");
    for round in 0..7 {
        let mut times = [0.; 2];
        for variant in [round % 2, 1 - round % 2] {
            let m = if variant == 0 {
                &mut indexed
            } else {
                &mut prepared
            };
            m.clear();
            let start = Instant::now();
            for j in 0..repeats {
                let field = &values[j % 2];
                if variant == 0 {
                    add_indexed(m, black_box(points.as_slice()), field);
                } else {
                    add_prepared(m, &points, &mut cache, field);
                }
                black_box(m.data());
            }
            times[variant] = start.elapsed().as_secs_f64() * 1e3 / repeats as f64;
        }
        println!(
            "{round} {:.4} {:.4} {:.2}",
            times[0],
            times[1],
            times[0] / times[1]
        );
    }
}
