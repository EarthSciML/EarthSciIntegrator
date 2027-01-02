//! What the replay of a macro step keeps for the reverse pass (docs/architecture.md §10).
//!
//! The reverse pass replays each macro step from its checkpoint and then runs
//! the adjoint of each recorded step. A Rosenbrock step's adjoint needs the
//! factors of `W` and the Jacobian values at the step's start, which the
//! replay just formed. They are kept with the step's record instead of being
//! formed again, up to a limit on their total size per macro step; a step past
//! the limit forms them again, to the same bits.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use earthsci_integrator_solvers::linalg::LinearSolver;

use crate::Scalar;

/// The most the replay of one macro step keeps for its adjoint, in bytes.
static LIMIT: AtomicUsize = AtomicUsize::new(2 << 30);

/// Sets the limit, for the tests that compare gradients with and without
/// what the replay keeps. Returns the one before.
#[doc(hidden)]
pub fn set_limit(bytes: usize) -> usize {
    LIMIT.swap(bytes, Ordering::Relaxed)
}

// Per-thread counts keep concurrent gradient tests independent.
thread_local! {
    static USED: Cell<usize> = const { Cell::new(0) };
    static BAND_HITS: Cell<usize> = const { Cell::new(0) };
}

#[doc(hidden)]
pub fn band_hits() -> usize {
    BAND_HITS.get()
}

#[doc(hidden)]
pub fn used() -> usize {
    USED.get()
}

pub(crate) fn count_used() {
    USED.set(USED.get() + 1);
}

/// Planned operators' Jacobian values at one point, each with the operator's
/// address: one value per band point.
pub(crate) type Bands = Vec<(usize, Arc<Vec<f64>>)>;

/// A Rosenbrock step's factors of `W` at its start, and the Jacobian values
/// they were formed from.
#[derive(Debug, Clone)]
pub struct KeptStep<T> {
    pub(crate) lu: LinearSolver<T>,
    pub(crate) sigma: f64,
    pub(crate) bands: Bands,
}

thread_local! {
    /// The bytes left for the steps of the macro step being replayed on this thread.
    static ROOM: Cell<usize> = const { Cell::new(0) };
    static FULL: Cell<bool> = const { Cell::new(false) };
    /// The values collected since [`collect`], while it is on.
    static COLLECTED: RefCell<Option<Bands>> = const { RefCell::new(None) };
    /// The values the products of [`with_bands`] take.
    static GIVEN: RefCell<Bands> = const { RefCell::new(Vec::new()) };
}

/// While it lives, the steps replayed on this thread are kept, within the limit.
pub(crate) struct Room {
    remaining: usize,
    full: bool,
}

impl Room {
    pub(crate) fn open() -> Room {
        Room::of(LIMIT.load(Ordering::Relaxed))
    }
}

/// The bytes this thread's room has left.
pub(crate) fn room() -> usize {
    ROOM.get()
}

impl Room {
    /// Room for `bytes`: a shard's part of its macro step's, on the thread
    /// that replays it.
    pub(crate) fn of(bytes: usize) -> Room {
        Room {
            remaining: ROOM.replace(bytes),
            full: FULL.replace(false),
        }
    }
}

/// Takes what the shards of an invocation kept from this thread's room.
pub(crate) fn take_room(bytes: usize) {
    ROOM.set(ROOM.get().saturating_sub(bytes));
}

impl Drop for Room {
    fn drop(&mut self) {
        ROOM.set(self.remaining);
        FULL.set(self.full);
        COLLECTED.take();
    }
}

/// A smaller leaf may still fit after another ran out of room.
pub(crate) fn begin_invocation() {
    FULL.set(false);
}

/// Whether steps replayed on this thread may be kept.
pub(crate) fn open() -> bool {
    ROOM.get() > 0 && !FULL.get()
}

/// `f()`, collecting the Jacobian values planned operators form in it.
pub(crate) fn collect<R>(f: impl FnOnce() -> R) -> R {
    COLLECTED.set(Some(Vec::new()));
    f()
}

/// Whether Jacobian values are being collected on this thread.
pub(crate) fn collecting() -> bool {
    COLLECTED.with_borrow(Option::is_some)
}

/// The values collected since the last [`collect`]; collecting ends.
pub(crate) fn collected() -> Bands {
    COLLECTED.take().unwrap_or_default()
}

/// The operator at `op` formed its Jacobian with these values.
pub(crate) fn note_bands(op: usize, values: impl FnOnce() -> Vec<f64>) {
    COLLECTED.with_borrow_mut(|c| {
        if let Some(c) = c {
            c.push((op, Arc::new(values())));
        }
    });
}

/// Whether a step's factors and values fit in the room left, which they then
/// take from.
pub(crate) fn fit<T: Scalar>(lu: &LinearSolver<T>, bands: &Bands) -> bool {
    let values = bands.iter().map(|(_, v)| std::mem::size_of_val(&v[..]));
    match ROOM.get().checked_sub(lu.bytes() + values.sum::<usize>()) {
        Some(left) => {
            ROOM.set(left);
            true
        }
        None => {
            FULL.set(true);
            false
        }
    }
}

/// `f()`, in which the transposed Jacobian product of an operator in `bands`
/// takes its values from there. The caller's point is the one they were
/// formed at.
pub(crate) fn with_bands<R>(bands: &mut Bands, f: impl FnOnce() -> R) -> R {
    struct Back<'a>(&'a mut Bands);
    impl Drop for Back<'_> {
        fn drop(&mut self) {
            *self.0 = GIVEN.take();
        }
    }
    GIVEN.set(std::mem::take(bands));
    let _back = Back(bands);
    f()
}

/// `f(values)` with the given values of the operator at `op`, if any.
pub(crate) fn given<R>(op: usize, f: impl FnOnce(&[f64]) -> R) -> Option<R> {
    let result = GIVEN.with_borrow(|g| g.iter().find(|(o, _)| *o == op).map(|(_, v)| f(v)));
    if result.is_some() {
        BAND_HITS.set(BAND_HITS.get() + 1);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use earthsci_integrator_solvers::linalg::DenseLu;

    #[test]
    fn single_thread_shards_leave_room_for_the_next_leaf() {
        let lu = LinearSolver::Dense(DenseLu::<f64>::new(2));
        let _parent = Room::of(2 * lu.bytes());
        {
            let _shard = Room::of(lu.bytes());
            assert!(fit(&lu, &vec![]));
            assert!(!fit(&lu, &vec![]));
        }
        take_room(lu.bytes());
        assert!(open());
        begin_invocation();
        assert!(fit(&lu, &vec![]));
        assert!(!open());
    }

    #[test]
    fn failed_fit_stops_collection_only_for_this_invocation() {
        let _room = Room::open();
        let lu = LinearSolver::Dense(DenseLu::<f64>::new(2));
        ROOM.set(lu.bytes());
        begin_invocation();
        assert!(!fit(&lu, &vec![(0, Arc::new(vec![1.0]))]));
        assert!(!open());
        begin_invocation();
        assert!(open());
        assert!(fit(&lu, &vec![]));
        assert!(!open());
    }
}
