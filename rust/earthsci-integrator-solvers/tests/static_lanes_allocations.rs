//! The shared factors of `static_block_lu` ([`StaticLanes`]) kept from batch
//! to batch: once each pattern and batch size has come, a batch factors
//! without a call of the allocator.

use earthsci_integrator_solvers::ros_lanes::StaticLanes;
use earthsci_integrator_solvers::rosenbrock::{RosWork, Rosenbrock};
use earthsci_integrator_solvers::static_block::StaticBlockPattern;
use earthsci_integrator_solvers::tableau::{all_tableaus, Family};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: every call goes on to the system's allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let _ = CALLS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let _ = CALLS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn a_later_batch_allocates_no_factors() {
    let t = all_tableaus().find(|t| t.family == Family::Rosenbrock);
    let m = Rosenbrock::from_tableau(t.unwrap()).unwrap();
    let works = |edge: (usize, usize), n: usize| -> Vec<RosWork<f64>> {
        let pattern = Arc::new(StaticBlockPattern::new(2, &[0, 1], [edge]).unwrap());
        (0..n)
            .map(|_| m.static_block_workspace(2, 1, pattern.clone()))
            .collect()
    };
    let (a, b) = (works((0, 1), 31), works((1, 0), 3));
    let mut lanes = StaticLanes::default();
    let mut batch = |w: &[RosWork<f64>]| {
        let before = CALLS.get();
        lanes.drop_ended();
        let works = w.iter().enumerate().map(|(l, w)| (l, w, 0.1));
        let ok = lanes.factor(&m, works).expect("one pattern");
        assert!(ok.len() == w.len() && ok.iter().all(|&ok| ok));
        CALLS.get() - before
    };
    assert!(batch(&a[..16]) > 0);
    assert_eq!(batch(&a[..15]), 0);
    assert!(
        batch(&a) > 0 && batch(&b) > 0,
        "the first makes the storage"
    );
    // Other sizes of batch, and the patterns by turns.
    for w in [&a[..], &b, &a[..20], &b[..1], &a] {
        assert_eq!(batch(w), 0, "{} lanes", w.len());
    }
}
