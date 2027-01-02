//! Work that only a debug build does, to check another result: the marks that
//! let a test leave it out of what it counts.

use std::cell::Cell;

thread_local! {
    static RUNNING: Cell<bool> = const { Cell::new(false) };
}

/// Runs `check`, for which [`running`] holds on this thread.
pub(crate) fn run<R>(check: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            RUNNING.with(|r| r.set(self.0));
        }
    }
    let _restore = Restore(RUNNING.with(|r| r.replace(true)));
    check()
}

/// Whether this thread is inside a check that only a debug build makes.
pub fn running() -> bool {
    RUNNING.try_with(Cell::get).unwrap_or(false)
}
