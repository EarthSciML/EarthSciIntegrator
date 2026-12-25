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

static HELD: AtomicIsize = AtomicIsize::new(0);

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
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

/// The bytes held per group by the schedule of the `box_relax_last` solve in
/// a subcycle with one group per cell, over `cells` cells (a multiple of the
/// fixture's 3).
fn held_per_group(cells: usize) -> f64 {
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
    let before = HELD.load(Ordering::Relaxed);
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let held = HELD.load(Ordering::Relaxed) - before;
    assert_eq!(spec.schedule.solves.len(), cells, "one solve per group");
    held as f64 / cells as f64
}

#[test]
fn what_a_group_holds_does_not_grow_with_the_domain() {
    let (small, large) = (held_per_group(30), held_per_group(120));
    println!("bytes per group: {small} over 30 cells, {large} over 120");
    // One number more for each cell of the domain would be 720 bytes more.
    assert!(
        large < small + 360.0,
        "a group holds {small} bytes over 30 cells and {large} over 120"
    );
}
