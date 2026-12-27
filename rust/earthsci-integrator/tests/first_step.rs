//! A given size of an invocation's first pair (`tolerance.first_step`,
//! spec/methods.md §18.3), on toy_regime_switch (spec/toy-problems.md
//! §1.18) with a 1 s macro step. One cell (k = 50) cannot take
//! the whole step: its trial is rejected and shrunk, and the result meets
//! the tolerance as the one from the estimated size does.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

/// The plan's own `first_step`, `y` at the end, the substeps of each cell
/// and the number of macro steps.
fn run(test: &str, first: Option<Value>, max: f64) -> (Value, Vec<f64>, Vec<usize>, usize) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_regime_switch");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("first_step")
        .join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rc: Value =
        serde_json::from_slice(&std::fs::read(fixture.join("hold.run.json")).unwrap()).unwrap();
    std::fs::copy(
        fixture.join(rc["model"].as_str().unwrap()),
        dir.join("model.esm"),
    )
    .unwrap();
    rc["model"] = json!("model.esm");
    let node = &mut rc["schedule"]["sequence"][0];
    node["limits"] = json!([{"max": max}]);
    if let Some(first) = first {
        node["tolerance"]["first_step"] = first;
    }
    let path = dir.join("run.json");
    std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(&path, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap();
    let lp = load_plan::<f64>(&dir.join("plan")).unwrap();
    let doc: Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan/plan.json")).unwrap()).unwrap();
    let written = doc["schedule"]["sequence"][0]["tolerance"]["first_step"].clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    let u = &out.outputs.last().unwrap().1;
    let y = (0..u.len())
        .filter(|&j| spec.problem.variables[j] == "Box.y")
        .map(|j| u[j])
        .collect();
    let (mut n, mut steps) = (vec![0; 2], 0);
    for r in &out.tape.records {
        if let TapeRecord::Subcycle {
            groups: Some(g), ..
        } = r
        {
            n.iter_mut().zip(g).for_each(|(n, g)| *n += g);
            steps += 1;
        }
    }
    (written, y, n, steps)
}

#[test]
fn a_given_first_step_is_shrunk_where_it_is_too_large() {
    let near = |y: &[f64], test: &str| {
        for (y, k) in y.iter().zip([2.0f64, 50.0]) {
            let exact = (-2.0 * k).exp();
            assert!(
                (y - exact).abs() <= 1e-2 * exact + 1e-7,
                "{test}: y {y} vs {exact}"
            );
        }
    };
    let (written, y, estimated, _) = run("estimated", None, 1.0);
    assert_eq!(written, Value::Null);
    near(&y, "estimated");
    let (written, y, limit, steps) = run("limit", Some(json!(1.0)), 1.0);
    assert_eq!(written, json!(1));
    near(&y, "limit");
    // Accepted at the limit, a macro step of the stiff cell would be one
    // pair: more substeps show that the trial was rejected.
    assert!(limit[1] > 2 * steps, "{limit:?} over {steps} steps");
    // A duration above the limit is the limit; the plan has it in seconds.
    let (written, y, long, _) = run("long", Some(json!("1 min")), 1.0);
    assert_eq!((written, &long), (json!(60), &limit));
    near(&y, "long");
    // A short one takes more substeps than the limit.
    let (written, y, short, _) = run("short", Some(json!(1e-6)), 1.0);
    assert_eq!(written, json!(1e-6));
    near(&y, "short");
    assert!(short[0] > limit[0], "{short:?} vs {limit:?}");
    println!("substeps: estimated {estimated:?}, limit {limit:?}, 1e-6 s {short:?}");
}

#[test]
fn first_step_is_capped_before_the_interval_ends() {
    // The slow cell accepts either size. At the cap it takes 128 pairs per second.
    let cap = 1.0 / 128.0;
    let (_, y, counts, steps) = run("capped", Some(json!(cap)), cap);
    assert_eq!(counts[0], 2 * 128 * steps);
    let (_, larger_y, larger_counts, _) = run("oversized", Some(json!(2.0 * cap)), cap);
    assert_eq!((larger_y, larger_counts), (y, counts));
}
