//! EarthSciAST's optimization-pass switches as a run-time option of a plan's
//! load (spec/operator-interface.md §8.1, D249): every document of the plan
//! is built with them, every program's pass records are at hand, the summary
//! says which passes ran, a backend pass switched off changes no result, and
//! switches that would do nothing are refused.

use earthsci_ast::{PassLevel, PassSwitchError, PassSwitches};
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::{load_plan_files_with, load_plan_with, LoadedPlan};
use earthsci_integrator::schedule::RunSpec;
use serde_json::{json, Value};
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

#[test]
fn simplification_preserves_the_shape_of_a_reshaped_conditional() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/nested_default/auto.golden");
    let mut files = BTreeMap::new();
    for rel in [
        "plan.json",
        "derived/default_pointwise.rhs.esm",
        "derived/default_pointwise.jacobian.esm",
    ] {
        files.insert(rel.to_string(), std::fs::read(dir.join(rel)).unwrap());
    }
    // The reshape reads a whole array, so run the leaf over the whole domain.
    let mut plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
    plan["schedule"]["control"]["dt_scope"] = json!("global");
    files.insert("plan.json".to_string(), serde_json::to_vec(&plan).unwrap());
    let expected = end_state(load_plan_files_with::<f64>(&files, &DataOptions::default()).unwrap());

    let path = "derived/default_pointwise.rhs.esm";
    let mut rhs: Value = serde_json::from_slice(&files[path]).unwrap();
    // The two-cell condition supplies the element count for the reshape.
    // Multiplying by its values leaves the original RHS and Jacobian valid.
    // The factor of one is a rewrite the pass makes, so its record shows
    // whether it ran.
    let expr = &mut rhs["models"]["M"]["equations"][0]["rhs"]["expr"];
    *expr = json!({
        "op": "*", "args": [expr.take(), 1, {
            "op": "index", "args": [{
                "op": "reshape", "shape": [2, 1], "args": [{
                    "op": "ifelse", "args": [{"op": ">", "args": ["M.u", 0]}, 1, 1]
                }]
            }, "i", 1]
        }]
    });
    files.insert(path.to_string(), serde_json::to_vec(&rhs).unwrap());

    for (switch, on) in [("simplification=off", false), ("simplification=on", true)] {
        let loaded = load_plan_files_with::<f64>(&files, &with_passes(switch))
            .unwrap_or_else(|err| panic!("{switch}: {err}"));
        let builds = loaded.passes.builds();
        let build = builds
            .iter()
            .find(|b| b.label == path)
            .unwrap_or_else(|| panic!("{switch}: no build of {path}"));
        let record = build
            .records
            .iter()
            .find(|r| r.name == "simplification")
            .unwrap_or_else(|| panic!("{switch}: no simplification record"));
        assert_eq!(record.ran, on, "{switch}");
        if on {
            assert!(record.fired > 0, "{switch}: fired {}", record.fired);
        } else {
            assert_eq!(record.fired, 0, "{switch}");
        }
        assert_eq!(end_state(loaded), expected, "{switch}");
    }
}

/// A plan loaded with `fuse` off builds every document without it: each
/// program's records, and the summary's, say it is off and ran in no build,
/// while with the defaults it ran in every program. The run is bit for bit the
/// default run, as a backend pass changes no result.
#[test]
fn a_backend_pass_switched_off_runs_for_no_document() {
    let default = load_plan_with::<f64>(&plan_dir(), &DataOptions::default()).unwrap();
    let off = load_plan_with::<f64>(&plan_dir(), &with_passes("fuse=off")).unwrap();
    let (d, o) = (default.passes.summary(), off.passes.summary());
    // Two operators, each with a right-hand-side and a Jacobian document,
    // each built as a program.
    assert_eq!((d.builds, d.programs), (4, 4), "{d}");
    assert_eq!((o.builds, o.programs), (4, 4), "{o}");
    let builds = off.passes.builds();
    let mut labels: Vec<_> = builds.iter().map(|b| b.label.as_str()).collect();
    labels.sort();
    assert_eq!(
        labels,
        [
            "derived/reaction.jacobian.esm",
            "derived/reaction.rhs.esm",
            "derived/transport.jacobian.esm",
            "derived/transport.rhs.esm"
        ]
    );
    for b in &builds {
        let r = b.records.iter().find(|r| r.name == "fuse").unwrap();
        assert!(b.program && !r.ran && r.fired == 0, "{}", b.label);
    }
    let tape_pass = |s: &earthsci_integrator::passes::PassSummary, name: &str| {
        s.passes
            .iter()
            .find(|p| p.name == name && p.backend == Some("tape"))
            .cloned()
            .unwrap_or_else(|| panic!("no tape record of {name} in\n{s}"))
    };
    let (fd, fo) = (tape_pass(&d, "fuse"), tape_pass(&o, "fuse"));
    assert!(fd.on && fd.builds == d.builds, "{d}");
    assert!(!fo.on && fo.builds == 0 && fo.fired == 0, "{o}");
    // Tape's read_axes relies on fusion to absorb broadcast gathers.
    // Its switch stays on, but it cannot run with fuse off.
    let (rd, ro) = (tape_pass(&d, "read_axes"), tape_pass(&o, "read_axes"));
    assert!(rd.on && rd.builds == d.builds, "{d}");
    assert!(ro.on && ro.builds == 0 && ro.fired == 0, "{o}");
    // The other backend passes are unaffected.
    for (a, b) in d.passes.iter().zip(&o.passes) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.backend, b.backend);
        let affected = a.backend == Some("tape") && matches!(a.name, "fuse" | "read_axes");
        if a.level == PassLevel::Backend && !affected {
            assert_eq!((a.on, a.builds), (b.on, b.builds), "{}", a.name);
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
    assert_eq!(s.builds, 4, "{s}");
    for p in s.passes.iter().filter(|p| p.level == PassLevel::Backend) {
        assert!(!p.on && p.builds == 0 && p.fired == 0, "{s}");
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

/// Switches that would do nothing are refused with a reason that says where
/// they belong: a planner pass (the run config's `passes`), and, at the
/// load, a pass of a backend the run's compiler does not use (D249).
#[test]
fn switches_that_would_do_nothing_are_refused() {
    use earthsci_ast::Compiler;
    use earthsci_integrator::passes::parse_switches;
    let e = parse_switches("kept_observeds=off", Compiler::Native).unwrap_err();
    assert!(e.contains("run config"), "{e}");
    let e = parse_switches("fuse=off", Compiler::Xla).unwrap_err();
    assert!(e.contains("tape"), "{e}");
    // A load given such switches directly refuses them before it builds.
    let data = DataOptions {
        compiler: Some(Compiler::Xla),
        ..with_passes("fuse=off")
    };
    let e = load_plan_with::<f64>(&plan_dir(), &data)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("passes:") && e.contains("tape"), "{e}");
}

#[test]
fn frozen_observeds_report_their_backend_without_recounting_projection() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax_last/last.golden");
    let loaded = load_plan_with::<f64>(&dir, &with_passes("projection_pushdown=on")).unwrap();
    let builds = loaded.passes.builds();
    let label = "derived/salt.frozen_residual.esm";
    let selected = format!("{label} (frozen observeds)");
    for name in [label, &selected] {
        let b = builds.iter().find(|b| b.label == name).unwrap();
        assert!(b.program);
        assert!(b
            .records
            .iter()
            .any(|r| r.name == "projection_pushdown" && r.ran));
        assert!(b.records.iter().any(|r| r.backend == Some("tape") && r.ran));
    }

    let summary = loaded.passes.summary();
    let projection = summary
        .passes
        .iter()
        .find(|r| r.name == "projection_pushdown")
        .unwrap();
    let original_records = builds
        .iter()
        .filter(|b| b.label != selected)
        .flat_map(|b| &b.records)
        .filter(|r| r.name == "projection_pushdown");
    assert_eq!(
        projection.builds,
        original_records.clone().filter(|r| r.ran).count()
    );
    assert_eq!(
        projection.fired,
        original_records.map(|r| r.fired).sum::<u64>()
    );
    let tape = summary
        .passes
        .iter()
        .find(|r| r.name == "value_numbering")
        .unwrap();
    assert_eq!(tape.builds, builds.len());
    assert_eq!(summary.programs, builds.len());
}
