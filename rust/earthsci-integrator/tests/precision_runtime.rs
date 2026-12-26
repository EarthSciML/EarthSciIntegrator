//! The precision roles of a plan (spec/plan.md §7.5, D307): a plan with a
//! role other than f64 is refused at the load, never run in f64 instead.
//! The run configs are Julia's too (test/precision_runtime.jl).

use earthsci_integrator::planned::{load_plan, load_plan_files};
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::Error;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use std::path::{Path, PathBuf};

fn plans() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/plans")
}

fn planned(case: &str) -> std::collections::BTreeMap<String, Vec<u8>> {
    let rc = plans().join(format!("runtime/precision/{case}.run.json"));
    plan(&rc, &Options::default(), &AstDiffBands)
        .unwrap_or_else(|e| panic!("{case}: {e}"))
        .files()
        .unwrap()
}

fn message(e: Option<Error>) -> String {
    match e.expect("the load refuses the plan") {
        Error::Unimplemented(m) => m,
        e => panic!("{e}"),
    }
}

#[test]
fn a_plan_in_f64_runs() {
    let lp = load_plan_files::<f64>(&planned("f64")).unwrap();
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    assert!(run.outputs.last().unwrap().1.iter().all(|x| x.is_finite()));
}

#[test]
fn f32_loaders_refuse_an_f64_plan() {
    let files = planned("f64");
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in &files {
        let path = dir.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
    let expected = "state scalar f32: plans are executed in f64 only in this stage";
    assert_eq!(message(load_plan_files::<f32>(&files).err()), expected);
    assert_eq!(message(load_plan::<f32>(dir.path()).err()), expected);
}

#[test]
fn each_precision_role_is_checked_independently() {
    let mut files = planned("f64");
    let original: serde_json::Value = serde_json::from_slice(&files["plan.json"]).unwrap();
    // Edit the resolved roles since the planner forbids rhs below state.
    for role in ["state", "rhs", "jacobian", "factors", "tables"] {
        let mut plan = original.clone();
        plan["precision"]["root"][role] = "f32".into();
        files.insert("plan.json".into(), serde_json::to_vec(&plan).unwrap());
        assert_eq!(
            message(load_plan_files::<f64>(&files).err()),
            format!(
                "precision {role} = f32 on node root: plans are executed in f64 only in this stage"
            )
        );
    }
}

#[test]
fn a_plan_in_another_precision_is_refused() {
    for case in ["factors", "state"] {
        assert_eq!(
            message(load_plan_files::<f64>(&planned(case)).err()),
            "precision factors = f32 on node root: plans are executed in f64 only in this stage",
            "{case}"
        );
    }
    // A stored plan of several leaves, one with factors in f32.
    let dir = plans().join("fixtures/reseact_shaped/named.golden");
    assert_eq!(
        message(load_plan::<f64>(&dir).err()),
        "precision factors = f32 on node chem: plans are executed in f64 only in this stage"
    );
}
