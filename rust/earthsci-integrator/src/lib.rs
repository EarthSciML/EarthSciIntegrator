//! Rust implementation of the EarthSciIntegrator spec (`spec/` at the
//! repository root).
//!
//! Crate layout (M1: explicit Runge–Kutta, Rosenbrock, SDIRK/ESDIRK, θ-method
//! and IMEX Euler methods):
//! - this crate: the operator interface ([`operator`]), the toy problems
//!   ([`toy`]), run-config parsing ([`config`]), the leaf ([`leaf`]), the
//!   schedule interpreter ([`schedule`]), the tape and checkpoints
//!   ([`tape`]) and the discrete adjoint ([`adjoint`]); from M2, operators
//!   built from a plan directory ([`planned`], spec/operator-interface.md
//!   §8) and the M2 end-to-end cases ([`conformance_m2`]);
//! - `earthsci-integrator-solvers`: coefficient tables, method steps, error
//!   norm, controllers, first step and the direct linear solvers,
//!   independent of the operator interface.

pub mod abstol;
pub mod adjoint;
pub mod algebraic;
mod applied;
#[cfg(all(feature = "esio", not(target_arch = "wasm32")))]
pub mod cell_file;
pub(crate) mod clock;
pub mod config;
pub mod conformance;
pub mod conformance_m2;
pub mod conformance_m3;
#[doc(hidden)]
pub mod debug_checks;
pub mod forcing;
pub mod forcing_adjoint;
pub mod handed;
mod initial_states;
pub(crate) mod kept_chord;
pub mod kept_steps;
pub mod lanes;
pub mod leaf;
pub mod lifted;
mod locate;
pub mod operator;
mod output;
pub mod passes;
pub mod planned;
pub mod profile;
pub mod restart;
pub mod schedule;
pub mod scope;
pub mod serve;
pub(crate) mod solve_lanes;
pub mod split;
pub mod switching;
pub mod tape;
pub mod toy;
mod trials;
pub mod xla_step;

pub use earthsci_integrator_solvers::Scalar;

/// Version of the integrator spec (the run config's `esm_integrator` key)
/// this crate implements.
pub const SPEC_VERSION: &str = "0.1.0";

/// The number of threads this crate's runtime has started in this process,
/// including `dt_scope` executors, grouped subcycles, pooled lanes and
/// solves (spec/partitioning.md §4).
///
/// With one executor and grouped-subcycle pooling off, groups and lock-step
/// batches run on the calling thread (D248). Native `dt_scope: cell` lane
/// pools and opt-in grouped-subcycle pools can start one thread per lane
/// even with one executor.
/// On `wasm32`, the runtime uses one executor and disables both pools.
pub fn threads_started() -> usize {
    THREADS_STARTED.load(std::sync::atomic::Ordering::Relaxed)
}

static THREADS_STARTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Counts a thread the runtime is about to start ([`threads_started`]).
pub(crate) fn count_thread_start() {
    THREADS_STARTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Errors: refusals of a run config or schedule, and failed runs.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The run config is invalid or uses something this implementation refuses.
    Config(String),
    /// A leaf's method is in the catalogue but not implemented yet.
    Unimplemented(String),
    /// The run ended with a non-success return code.
    Run(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(s) => write!(f, "run config refused: {s}"),
            Error::Unimplemented(s) => write!(f, "not implemented: {s}"),
            Error::Run(s) => write!(f, "run failed: {s}"),
        }
    }
}

impl std::error::Error for Error {}

/// What every refusal of another precision says of the runtime
/// (spec/plan.md §7.5, D307).
pub(crate) const F64_ONLY: &str = "plans are executed in f64 only in this stage";
