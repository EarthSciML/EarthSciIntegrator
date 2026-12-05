//! Time repeated serial assembly of fixed Jacobian points into column storage,
//! alternating the two orders in the same process. Both variants must finish
//! with bitwise-identical matrices. Run with
//! `cargo bench -p earthsci-integrator-solvers --bench column_scatter`.
use earthsci_integrator_solvers::linalg::{ColumnLayout, MatrixStorage};
use std::{hint::black_box, sync::Arc, time::Instant};

fn main() {
    let ncols = 40 * 40;
    let levels = 40;
    let species = 3;
    let width = species;
    let n = ncols * levels * species;
    let layout = Arc::new(ColumnLayout::uniform(
        ncols, species, levels, ncols, width, width,
    ));
    let mut coords = Vec::new();
    for offset in -(width as isize)..=width as isize {
        for row in 0..n {
            let (column, local) = layout.local(row).unwrap();
            let Some(other) = local.checked_add_signed(offset).filter(|j| *j < layout.m()) else {
                continue;
            };
            let col = layout.dof(column, other);
            coords.push((coords.len(), row, col));
        }
    }
    let setup = Instant::now();
    let pairs: Vec<_> = coords
        .iter()
        .map(|&(k, r, c)| (k, layout.offset(r, c).unwrap()))
        .collect();
    eprintln!(
        "n={} entries={} setup_ms={:.3} original_MiB={:.2} prepared_MiB={:.2}",
        n,
        coords.len(),
        setup.elapsed().as_secs_f64() * 1000.,
        std::mem::size_of_val(coords.as_slice()) as f64 / 1048576.,
        std::mem::size_of_val(pairs.as_slice()) as f64 / 1048576.
    );
    let values: Vec<f64> = (0..coords.len())
        .map(|k| ((k % 129) as f64 - 64.) / 64.)
        .collect();
    let mut old = MatrixStorage::banded(layout.clone());
    let mut new = MatrixStorage::banded(layout);
    let repeat = 16;
    println!("pair indexed_seconds prepared_seconds speedup");
    for round in 0..5 {
        let mut times = [0.; 2];
        for variant in [round % 2, 1 - round % 2] {
            let matrix = if variant == 0 { &mut old } else { &mut new };
            matrix.clear();
            let start = Instant::now();
            if variant == 0 {
                for _ in 0..repeat {
                    for &(k, r, c) in black_box(coords.as_slice()) {
                        matrix.add(r, c, values[k]);
                    }
                    black_box(matrix.data());
                }
            } else {
                let data = matrix.data_mut();
                for _ in 0..repeat {
                    for &(k, off) in black_box(pairs.as_slice()) {
                        data[off] += values[k];
                    }
                    black_box(&data);
                }
            }
            times[variant] = start.elapsed().as_secs_f64() / repeat as f64;
        }
        assert!(old
            .data()
            .iter()
            .zip(new.data())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        println!(
            "{} {:.6} {:.6} {:.3}",
            round,
            times[0],
            times[1],
            times[0] / times[1]
        );
    }
}
