//! What a schedule holds for each of a subcycle's groups does not grow with
//! the domain (spec/methods.md §18): a copy as long as the domain in every
//! group makes the memory of the whole run grow with the square of the
//! number of cells.
//!
//! The bytes are counted by this program's allocator, so this file holds one
//! test.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicIsize, Ordering};

struct Counting;

static ALLOCATED: AtomicIsize = AtomicIsize::new(0);
static HELD: AtomicIsize = AtomicIsize::new(0);
static FACTOR_ALLOCS: AtomicIsize = AtomicIsize::new(0);
// One remainder lane keeps the full blocks distinct in size from
// other arrays sized to the entire batch.
const CELLS: usize = 98;
const FACTOR_BYTES: usize = CELLS / 2 / 16 * 16 * 9 * size_of::<f64>();

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == FACTOR_BYTES {
            FACTOR_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        ALLOCATED.fetch_add(layout.size() as isize, Ordering::Relaxed);
        HELD.fetch_add(layout.size() as isize, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        System.dealloc(at, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The bytes held and allocated per group by the schedule of the `box_relax_last` solve in
/// a subcycle with one group per cell, over `cells` cells (a multiple of the
/// fixture's 3).
fn bytes_per_group(cells: usize) -> (f64, f64) {
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax_last");
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(from.join(name)).unwrap()).unwrap()
    };
    let mut model = read("model.esm");
    model["index_sets"]["cell"]["size"] = json!(cells);
    let variables = model["models"]["Salt"]["variables"].as_object_mut();
    for v in variables.unwrap().values_mut() {
        if let Some(Value::Array(a)) = v.get_mut("default") {
            *a = a.iter().cycle().take(cells).cloned().collect();
        }
    }
    let mut rc = read("last.run.json");
    rc["axes"] = json!({"horizontal": [], "vertical": "cell"});
    rc["schedule"] = json!({
        "subcycle": rc["schedule"].clone(),
        "group": ["cell"],
        "limits": [{"max": 1}],
    });

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("group_memory")
        .join(cells.to_string());
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap();

    // With a field held in `p`, each cell also has a parameter name.
    let data = DataOptions {
        fields: vec!["Salt.K".into()],
        ..DataOptions::default()
    };
    let lp = load_plan_with::<f64>(&dir.join("plan"), &data).unwrap();
    assert!(lp.problem.param_names.len() >= cells);
    let start = ALLOCATED.load(Ordering::Relaxed);
    let before = HELD.load(Ordering::Relaxed);
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let held = HELD.load(Ordering::Relaxed) - before;
    assert_eq!(spec.schedule.solves.len(), cells, "one solve per group");
    let allocated = ALLOCATED.load(Ordering::Relaxed) - start;
    (held as f64 / cells as f64, allocated as f64 / cells as f64)
}

#[test]
fn what_a_group_holds_does_not_grow_with_the_domain() {
    static_lanes_reuse_storage();
    scoped_workers_reuse_factors();
    state_product_reuses_storage();
    let ((small, built_small), (large, built_large)) = (bytes_per_group(30), bytes_per_group(120));
    println!("bytes per group: {small} over 30 cells, {large} over 120");
    // One number more for each cell of the domain would be 720 bytes more.
    assert!(
        large < small + 360.0,
        "a group holds {small} bytes over 30 cells and {large} over 120"
    );
    assert!(
        built_large < built_small + 1024.0,
        "construction allocated {built_small} and {built_large} bytes per group"
    );
    split_leaves_share_parameter_names();
}

// Measure in the same test so no other test runs under the allocator.
fn split_leaves_share_parameter_names() {
    use earthsci_integrator::schedule::Schedule;
    let mut pb = earthsci_integrator::toy::toy_problem::<f64>("toy:advection_reaction").unwrap();
    let node = json!({"split_explicit": {
        "slow": ["transport"], "fast": ["reaction"],
        "alg": "WRF_RK3", "substeps": 2,
        "fast_alg": {"forward_backward": {"vertical": "explicit"}}
    }});
    let allocated = |pb: &_| {
        let start = ALLOCATED.load(Ordering::Relaxed);
        let _schedule = Schedule::<f64>::from_value(&node, pb, Default::default()).unwrap();
        ALLOCATED.load(Ordering::Relaxed) - start
    };
    let short = allocated(&pb);
    // Increasing the name by 4 KiB should cost just one copy across both leaves.
    pb.param_names[0].push_str(&"x".repeat(4096));
    let extra = allocated(&pb) - short;
    assert!(extra < 8192, "split allocated {extra} extra bytes");
}

/// A repeated factorization and stage solve need no temporary lane vectors.
fn static_lanes_reuse_storage() {
    use earthsci_integrator_solvers::ros_lanes::StaticLanes;
    use earthsci_integrator_solvers::rosenbrock::Rosenbrock;
    use earthsci_integrator_solvers::static_block::StaticBlockPattern;
    use earthsci_integrator_solvers::tableau::tableau;
    use std::sync::Arc;

    let m = Rosenbrock::from_tableau(tableau("Rodas4").unwrap()).unwrap();
    let pattern = Arc::new(StaticBlockPattern::new(1, &[0], []).unwrap());
    let mut works: Vec<_> = (0..19)
        .map(|_| m.static_block_workspace::<f64>(1, 1, pattern.clone()))
        .collect();
    let mut lanes = StaticLanes::default();
    let mut attempt = || {
        let input = works.iter().enumerate().map(|(l, w)| (l, w, 1.0));
        assert!(lanes.factor(&m, input).unwrap().iter().all(|&ok| ok));
        let rhs = works
            .iter_mut()
            .enumerate()
            .map(|(l, w)| (l, w, 1.0, false));
        assert!(lanes.stage_solve(&m, 0, rhs));
    };
    attempt();
    let before = ALLOCATED.load(Ordering::Relaxed);
    attempt();
    assert_eq!(ALLOCATED.load(Ordering::Relaxed), before);
}

/// Two equal batches of three-species cells, each with nine LU slots.
/// Count the full-width LU allocations across all worker threads.
fn scoped_workers_reuse_factors() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("group_memory/photo");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut model: Value = serde_json::from_str(include_str!(
        "../../../tests/conformance/toys/photostationary_cells.esm"
    ))
    .unwrap();
    model["index_sets"]["cell"]["size"] = json!(CELLS);
    model["solver"]["time_span"]["end"] = json!(1);
    let rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "operators": {"chem": {"select": {"components": "Photo"}}},
        "step": {"dt": 1},
        "schedule": {"subcycle": {
            "leaf": "chem", "alg": "KPP_Rodas3", "jacobian": "symbolic",
            "linsolve": "static_block_lu",
            "control": {"controller": "KPP", "dt0": 0.01, "reltol": 1e-4,
                "abstol": 1e-9, "dt_scope": "global"}
        }, "group": ["cell"], "limits": [{"max": 1}], "resolution": "none"}
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap();
    let lp = load_plan_with::<f64>(&dir.join("plan"), &DataOptions::default()).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.set_threads(2);
    spec.set_lanes(CELLS / 2);
    spec.set_min_lockstep_lanes(2);
    spec.set_lockstep_nodes(false);
    let run = || {
        FACTOR_ALLOCS.store(0, Ordering::Relaxed);
        spec.forward_with_history(&spec.u0(), &spec.problem.p)
            .unwrap();
        FACTOR_ALLOCS.load(Ordering::Relaxed)
    };
    // A worker may finish both batches before the other starts. Only
    // the first overlap can require a second set of factors.
    let first = run();
    assert!((1..=2).contains(&first));
    assert!(first + run() + run() <= 2);
}

fn state_product_reuses_storage() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("product_memory");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut model: Value = serde_json::from_str(include_str!(
        "../../../tests/conformance/toys/photostationary_cells.esm"
    ))
    .unwrap();
    model["index_sets"]["cell"]["size"] = json!(512);
    let rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "operators": {"photo": {"select": {"components": "Photo"}}},
        "schedule": {"leaf": "photo", "alg": "RK4", "dt": 1},
        "step": {"dt": 1},
        "adjoint": {"functional": {"sum": "Photo.O3", "over": "final"}, "wrt": ["u0"]}
    });
    std::fs::write(dir.join("model.esm"), model.to_string()).unwrap();
    std::fs::write(dir.join("run.json"), rc.to_string()).unwrap();
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap();
    let lp = load_plan_with::<f64>(&dir.join("plan"), &DataOptions::default()).unwrap();
    let op = &lp.problem.operators[0];
    let u = &lp.problem.u0;
    let mut out = vec![0.0; u.len()];
    let mut product = || op.state_product(&mut out, u, &lp.problem.p, 0.0, u);
    product();
    let start = ALLOCATED.load(Ordering::Relaxed);
    product();
    let bytes = ALLOCATED.load(Ordering::Relaxed) - start;
    assert!(op.fault().is_none(), "{:?}", op.fault());
    assert!(bytes < (u.len() * 8) as isize, "allocated {bytes} bytes");
}
