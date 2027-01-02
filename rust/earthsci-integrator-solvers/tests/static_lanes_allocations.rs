//! The storage of the shared factors of `static_block_lu` ([`StaticLanes`]) is
//! the pattern's: the first batch makes it, no later one calls the allocator,
//! and it ends with the pattern.

use earthsci_integrator_solvers::ros_lanes::StaticLanes;
use earthsci_integrator_solvers::rosenbrock::{RosWork, Rosenbrock};
use earthsci_integrator_solvers::static_block::StaticBlockPattern;
use earthsci_integrator_solvers::tableau::{all_tableaus, Family};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Arc, Barrier};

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

/// A run's method and pattern, with the lanes of its largest batch.
struct Run {
    m: Rosenbrock,
    pattern: Arc<StaticBlockPattern>,
    batches: usize,
    lanes: usize,
}

impl Run {
    fn new(batches: usize, lanes: usize) -> Self {
        let t = all_tableaus().find(|t| t.family == Family::Rosenbrock);
        Run {
            m: Rosenbrock::from_tableau(t.unwrap()).unwrap(),
            pattern: Arc::new(StaticBlockPattern::new(2, &[0, 1], [(0, 1)]).unwrap()),
            batches,
            lanes,
        }
    }

    /// The allocator's calls in a batch of `n` lanes on this thread, which
    /// runs `during` while it holds its storage.
    fn batch(&self, n: usize, during: impl Fn()) -> usize {
        let mut works: Vec<RosWork<f64>> = (0..n)
            .map(|_| self.m.static_block_workspace(2, 1, self.pattern.clone()))
            .collect();
        let before = CALLS.get();
        let mut lanes = StaticLanes::for_batches(self.batches, self.lanes);
        let input = works.iter().enumerate().map(|(l, w)| (l, w, 0.1));
        let ok = lanes.factor(&self.m, input).expect("one pattern");
        assert!(ok.len() == n && ok.iter().all(|&ok| ok));
        during();
        let rhs = works.iter_mut().enumerate();
        assert!(lanes.stage_solve(&self.m, 0, rhs.map(|(l, w)| (l, w, 0.1, false))));
        drop(lanes);
        CALLS.get() - before
    }
}

#[test]
fn a_later_batch_of_any_size_allocates_nothing() {
    let run = Run::new(1, 0);
    assert!(run.batch(16, || ()) > 0, "the first makes the storage");
    for n in (1..=16).rev() {
        assert_eq!(run.batch(n, || ()), 0, "{n} lanes");
    }
    // The most lanes are known before they come.
    let run = Run::new(1, 31);
    assert!(run.batch(3, || ()) > 0);
    assert_eq!(run.batch(31, || ()), 0);
}

#[test]
fn threads_that_end_with_a_call_leave_the_storage() {
    let run = Run::new(1, 16);
    let call = || std::thread::scope(|s| s.spawn(|| run.batch(16, || ())).join().unwrap());
    assert!(call() > 0);
    assert_eq!([call(), call()], [0, 0]);
}

#[test]
fn the_first_batch_makes_storage_for_all_at_once() {
    let workers = 4;
    let run = Run::new(workers, 16);
    // One worker alone took every batch of the first step, and none was as
    // large as the scheduler allows.
    assert!(run.batch(3, || ()) > 0);
    assert_eq!(run.batch(2, || ()), 0);
    // In a later step every worker has the largest batch at the same time.
    let all = Barrier::new(workers);
    std::thread::scope(|s| {
        let batch = || {
            run.batch(16, || {
                all.wait();
            })
        };
        let ran: Vec<_> = (0..workers).map(|_| s.spawn(batch)).collect();
        for r in ran {
            assert_eq!(r.join().unwrap(), 0);
        }
    });
}

#[test]
fn the_storage_ends_with_the_run() {
    let run = Run::new(2, 16);
    let pattern = Arc::downgrade(&run.pattern);
    let (served, ended) = (Barrier::new(3), Barrier::new(3));
    std::thread::scope(|s| {
        let both = Arc::new(run);
        for _ in 0..2 {
            let run = both.clone();
            let (served, ended) = (&served, &ended);
            s.spawn(move || {
                run.batch(16, || ());
                drop(run);
                served.wait();
                // The thread lives on after the run.
                ended.wait();
            });
        }
        drop(both);
        served.wait();
        let held = pattern.strong_count();
        ended.wait();
        assert_eq!(held, 0, "a living thread keeps the storage");
    });
}

#[test]
fn factor_visits_each_lane_only_for_validation_and_factorization() {
    let run = Run::new(1, 3);
    let w = run
        .m
        .static_block_workspace::<f64>(2, 1, run.pattern.clone());
    let visits = Cell::new(0);
    let input = (0..3).map(|l| {
        visits.set(visits.get() + 1);
        (l, &w, 0.1)
    });
    let mut lanes = StaticLanes::default();
    assert_eq!(lanes.factor(&run.m, input).unwrap(), &[true; 3]);
    assert_eq!(visits.get(), 6);
}
