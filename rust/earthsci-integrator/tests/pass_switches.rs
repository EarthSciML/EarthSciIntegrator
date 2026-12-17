//! EarthSciAST's optimization-pass switches as a run-time option of a plan's
//! load (spec/operator-interface.md §8.1, D249): every document of the plan
//! is built with them, the summary says which passes ran, and a backend pass
//! switched off changes no result.

use earthsci_ast::{PassLevel, PassSwitchError, PassSwitches};
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::{load_plan_files_with, load_plan_with, LoadedPlan};
use earthsci_integrator::schedule::RunSpec;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn plan_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_advection_reaction/strang.golden")
}

fn with_passes(text: &str) -> DataOptions {
    DataOptions {
        passes: PassSwitches::parse(text).unwrap(),
        ..Default::default()
    }
}

/// The end state of a forward run, as bits.
fn end_state(lp: LoadedPlan<f64>) -> Vec<u64> {
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    run.final_state().iter().map(|x| x.to_bits()).collect()
}

/// A plan loaded with `fuse` off builds every document without it: the
/// summary's record of `fuse` says it is off and ran for no document, while
/// with the defaults it ran for every document. The run is bit for bit the
/// default run, as a backend pass changes no result.
#[test]
fn a_backend_pass_switched_off_runs_for_no_document() {
    let default = load_plan_with::<f64>(&plan_dir(), &DataOptions::default()).unwrap();
    let off = load_plan_with::<f64>(&plan_dir(), &with_passes("fuse=off")).unwrap();
    let (d, o) = (default.passes.summary(), off.passes.summary());
    // Two operators, each with a right-hand-side and a Jacobian document.
    assert_eq!(d.documents, 4, "{d}");
    assert_eq!(o.documents, 4, "{o}");
    let fuse = |s: &earthsci_integrator::passes::PassSummary| {
        s.passes
            .iter()
            .find(|p| p.name == "fuse" && p.backend == Some("tape"))
            .cloned()
            .unwrap_or_else(|| panic!("no tape record of fuse in\n{s}"))
    };
    let (fd, fo) = (fuse(&d), fuse(&o));
    assert!(fd.on && fd.documents == d.documents, "{d}");
    assert!(!fo.on && fo.documents == 0 && fo.fired == 0, "{o}");
    // The other backend passes are untouched.
    for (a, b) in d.passes.iter().zip(&o.passes) {
        assert_eq!(a.name, b.name);
        if a.name != "fuse" && a.level == PassLevel::Backend {
            assert_eq!((a.on, a.documents), (b.on, b.documents), "{}", a.name);
        }
    }
    assert!(d.measuring().is_empty() && o.measuring().is_empty());
    assert_eq!(o.to_json()["switches"], "fuse=off");
    assert_eq!(end_state(default), end_state(off));
}

/// Every backend pass off at once: none ran for any document, and the run
/// is still the default run, bit for bit. A plan held in memory takes the
/// same switches (the load wasm32 uses).
#[test]
fn every_backend_pass_off_changes_no_result() {
    let mut files = BTreeMap::new();
    let root = plan_dir();
    for rel in [
        "plan.json",
        "derived/reaction.rhs.esm",
        "derived/reaction.jacobian.esm",
        "derived/transport.rhs.esm",
        "derived/transport.jacobian.esm",
    ] {
        files.insert(rel.to_string(), std::fs::read(root.join(rel)).unwrap());
    }
    let data = DataOptions {
        passes: PassSwitches::new().all_off(PassLevel::Backend),
        ..Default::default()
    };
    let off = load_plan_files_with::<f64>(&files, &data).unwrap();
    let s = off.passes.summary();
    assert_eq!(s.documents, 4, "{s}");
    for p in s.passes.iter().filter(|p| p.level == PassLevel::Backend) {
        assert!(!p.on && p.documents == 0 && p.fired == 0, "{s}");
    }
    let default = load_plan_with::<f64>(&plan_dir(), &DataOptions::default()).unwrap();
    assert_eq!(end_state(default), end_state(off));
}

/// A pass name EarthSciAST does not know is refused when the switches are
/// made, never ignored, so it never reaches a load; so is a switch that is
/// not `name=on` or `name=off`.
#[test]
fn an_unknown_pass_name_is_refused() {
    match PassSwitches::parse("fusion=off") {
        Err(e @ PassSwitchError::Unknown(_)) => {
            let m = e.to_string();
            assert!(m.contains("fusion") && m.contains("fuse"), "{m}");
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        PassSwitches::parse("fuse"),
        Err(PassSwitchError::Malformed(_))
    ));
}
