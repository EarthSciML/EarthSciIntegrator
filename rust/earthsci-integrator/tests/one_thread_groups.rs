//! D248: with one thread, a grouped subcycle's groups and lock-step batches
//! run on the calling thread, and the runtime starts no thread, so the
//! same run works where threads cannot be started (`wasm32-unknown-unknown`,
//! tests/wasm/check.sh). A test binary of its own: the count of threads
//! started is the process's, and no other test may start any meanwhile.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;

/// The outputs of a run of the plan at `dir` on `threads` threads, as bits.
fn run(dir: &Path, threads: usize) -> Vec<(u64, Vec<u64>)> {
    let lp = load_plan::<f64>(dir).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.set_threads(threads);
    let out = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    out.outputs
        .iter()
        .map(|(t, u)| (t.to_bits(), u.iter().map(|x| x.to_bits()).collect()))
        .collect()
}

#[test]
fn one_thread_starts_no_thread() {
    let rc = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/wasm/lockstep_boxes/run.json");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("one_thread_groups");
    let _ = std::fs::remove_dir_all(&dir);
    plan(&rc, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap();

    let served = earthsci_integrator::lanes::ROUND_LANES_SERVED.load(Relaxed);
    let started = earthsci_integrator::threads_started();
    let one = run(&dir, 1);
    assert_eq!(
        earthsci_integrator::threads_started(),
        started,
        "a run on one thread started a thread"
    );
    // The groups ran in lock-step batches (D232), not alone.
    assert!(earthsci_integrator::lanes::ROUND_LANES_SERVED.load(Relaxed) > served);

    // More threads start threads (the count sees them), and give the same
    // bits.
    let four = run(&dir, 4);
    assert!(earthsci_integrator::threads_started() > started);
    assert!(one == four, "the run on four threads differs");
}
