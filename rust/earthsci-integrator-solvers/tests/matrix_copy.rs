//! A matrix copied over another of its kind and size takes the other's
//! memory (EarthSciML/EarthSciIntegrator#547): a solve that takes a kept
//! Jacobian back in every step asks the allocator for nothing.

use earthsci_integrator_solvers::implicit::Implicit;
use earthsci_integrator_solvers::linalg::{CellBlockLayout, MatrixStorage, Structure};
use earthsci_integrator_solvers::reduction::BlockReduction;
use earthsci_integrator_solvers::rosenbrock::Rosenbrock;
use earthsci_integrator_solvers::static_block::StaticBlockPattern;
use earthsci_integrator_solvers::tableau::tableau;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

struct Counting;

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    CALLS.with(|c| c.set(c.get() + 1));
}

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        System.realloc(at, layout, size)
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        System.dealloc(at, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The allocator calls this thread makes in `f`.
fn calls(f: impl FnOnce()) -> usize {
    let before = CALLS.with(Cell::get);
    f();
    CALLS.with(Cell::get) - before
}

/// A matrix of every kind of storage, of two blocks of `n` unknowns.
fn kinds(n: usize) -> Vec<(&'static str, MatrixStorage<f64>)> {
    let method = Rosenbrock::from_tableau(tableau("ROS2").unwrap()).unwrap();
    let implicit =
        Implicit::from_tableau(tableau("Theta").unwrap(), Some(1.0), false, false).unwrap();
    let blocks = |n: usize| {
        let of = |b: usize| (b * n..(b + 1) * n).collect();
        Arc::new(CellBlockLayout::new(2 * n, vec![of(0), of(1)]).unwrap())
    };
    let edges = || (1..n).flat_map(|i| [(i, 0), (0, i)]);
    let order: Vec<usize> = (0..n).rev().collect();
    let pattern = Arc::new(StaticBlockPattern::new(n, &order, edges()).unwrap());
    let reduced = Arc::new(BlockReduction::from_pattern(n, (1..n).map(|i| (i, 0))).unwrap());
    let column = Structure::Column {
        ncols: 2,
        n: 1,
        nv: n,
        stride: 2,
        kl: 1,
        ku: 1,
    };
    let mut kinds = vec![
        ("dense", MatrixStorage::zeros(Structure::Dense, 2 * n)),
        (
            "block diagonal",
            MatrixStorage::zeros(Structure::BlockDiagonal { ncells: 2, n }, 2 * n),
        ),
        ("banded", MatrixStorage::zeros(column, 2 * n)),
        ("cell blocks", MatrixStorage::cell_block(blocks(n))),
        (
            "fixed order",
            method.static_block_workspace(2 * n, 2, pattern).jac,
        ),
        ("sparse", method.sparse_block_workspace(blocks(n)).jac),
        (
            "sparse by columns",
            method.sparse_block_workspace(blocks(200 * n)).jac,
        ),
        (
            "sparse, reduced",
            (implicit.reduced_block_workspace(2 * n, reduced, false)).jac,
        ),
    ];
    // An entry off the diagonal, which the sparse kinds store from now on.
    for (kind, m) in &mut kinds {
        if kind.starts_with("sparse") {
            let (row, col) = if *kind == "sparse, reduced" {
                (2, 0)
            } else {
                (1, 0)
            };
            m.add(row, col, 1.0);
        }
    }
    kinds
}

fn filled(mut m: MatrixStorage<f64>, from: f64) -> MatrixStorage<f64> {
    for (k, x) in m.data_mut().iter_mut().enumerate() {
        *x = -(from + k as f64).recip();
    }
    m
}

fn same(a: &MatrixStorage<f64>, b: &MatrixStorage<f64>) -> bool {
    let bits = |m: &MatrixStorage<f64>| m.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    a == b && bits(a) == bits(b)
}

#[test]
fn a_copy_over_a_matrix_of_its_kind_and_size_allocates_nothing() {
    for ((kind, a), (_, b)) in kinds(4).into_iter().zip(kinds(4)) {
        let (mut a, b) = (filled(a, 1.0), filled(b, 7.0));
        assert!(!same(&a, &b), "{kind}");
        assert_eq!(calls(|| a.clone_from(&b)), 0, "{kind}");
        assert!(same(&a, &b), "{kind}");
        assert!(same(&a, &b.clone()), "{kind}");
    }
}

#[test]
fn a_copy_over_any_other_matrix_is_a_clone() {
    let small: Vec<_> = kinds(4);
    let large: Vec<_> = kinds(5);
    for (to, a) in small.iter().chain(&large) {
        for (from, b) in small.iter().chain(&large) {
            let (mut a, b) = (filled(a.clone(), 1.0), filled(b.clone(), 7.0));
            a.clone_from(&b);
            assert!(same(&a, &b), "{from} over {to}");
        }
    }
}
