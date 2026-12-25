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
