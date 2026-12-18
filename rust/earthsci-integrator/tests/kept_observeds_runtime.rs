//! The kept observeds (spec/plan.md §6.12, spec/operator-interface.md §8.7,
//! D250) on the plan fixture kept_observeds: the plan made with the pass and
//! the plan made without it give the same bits, with the run's parameters
//! and with others given to a later run, which the kept values follow. The
//! observed that reads the map's parameter target is not kept. The Julia
//! counterpart is julia/EarthSciIntegrator.jl/test/kept_observeds_runtime.jl.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn planned(case: &str) -> PathBuf {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/kept_observeds");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("kept_observeds_{case}"));
    let _ = std::fs::remove_dir_all(&dir);
    plan(
        &fx.join(format!("{case}.run.json")),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir))
    .unwrap_or_else(|e| panic!("plan {case}: {e}"));
    dir
}

/// Every output of a run of the plan in `dir` with the parameters `set` changed by name.
fn outputs(dir: &Path, set: &[(&str, f64)]) -> Vec<(f64, Vec<f64>)> {
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let mut p = spec.problem.p.clone();
    for (name, v) in set {
        let i = spec
            .problem
            .param_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("{name}"));
        p[i] = *v;
    }
    let first = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    // A later run with other parameters: the kept values are evaluated again.
    let run = spec.forward(&spec.u0(), &p).unwrap();
    if set.is_empty() {
        assert_eq!(first.outputs, run.outputs);
    }
    // And once more with the first ones.
    let again = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    assert_eq!(first.outputs, again.outputs);
    run.outputs
}

#[test]
fn kept_observeds_give_the_same_bits() {
    let shared = planned("shared");
    let unshared = planned("unshared");
    let plan_json = |d: &Path| -> Value {
        serde_json::from_slice(&std::fs::read(d.join("plan.json")).unwrap()).unwrap()
    };
    let (ps, pu) = (plan_json(&shared), plan_json(&unshared));
    assert_eq!(ps["kept"], serde_json::json!(["Params.k", "Params.m"]));
    assert_eq!(ps["derived"]["derived/kept.esm"]["kind"], "kept");
    assert!(pu.get("kept").is_none());
    assert!(pu["derived"].get("derived/kept.esm").is_none());
    // The readers declare the kept observeds as data and keep Params.g,
    // which reads the map target Params.s.
    let dv = std::fs::read_to_string(shared.join("derived/dv.rhs.esm")).unwrap();
    assert!(dv.contains("esm_integrator_kept"));
    let dv: Value = serde_json::from_str(&dv).unwrap();
    let vars = &dv["models"]["Params"]["variables"];
    assert_eq!(vars["k"]["type"], "parameter");
    assert_eq!(vars["g"]["type"], "unknown");

    let base = outputs(&shared, &[]);
    assert_eq!(base, outputs(&unshared, &[]));
    assert!(base.len() > 1);
    // Another value of a parameter the kept observeds read.
    let other = outputs(&shared, &[("Params.a", 0.7), ("Params.c", 0.25)]);
    assert_eq!(
        other,
        outputs(&unshared, &[("Params.a", 0.7), ("Params.c", 0.25)])
    );
    assert_ne!(other, base);
}
