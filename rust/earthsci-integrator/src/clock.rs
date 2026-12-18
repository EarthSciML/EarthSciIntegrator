//! Wall-clock time for what only orders or reports work: the cost order of
//! a grouped subcycle's groups (D216) and the opt-in profile. No result
//! depends on it. `wasm32-unknown-unknown` has no clock
//! (`std::time::Instant::now()` panics there), so there every interval is
//! zero (D248).

/// A started interval.
#[derive(Clone, Copy)]
pub(crate) struct Stopwatch {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl Stopwatch {
    pub(crate) fn start() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    /// The time since [`start`](Self::start): zero without a clock.
    pub(crate) fn elapsed(&self) -> std::time::Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed()
        }
        #[cfg(target_arch = "wasm32")]
        {
            std::time::Duration::ZERO
        }
    }
}
