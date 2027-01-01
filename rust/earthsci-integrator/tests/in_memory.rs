//! `load_plan_files`, the runtime with no filesystem (for wasm32): every
//! planner golden without data, loaded from its files in memory, runs
//! bitwise the same as loaded from its directory; one with data is refused.

use earthsci_integrator::planned::{load_plan, load_plan_files};
use earthsci_integrator::schedule::RunSpec;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/plans/fixtures")
}

/// Every `<case>.golden/` plan directory under the fixtures.
fn goldens() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in std::fs::read_dir(fixtures()).unwrap() {
        let dir = dir.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        for f in std::fs::read_dir(&dir).unwrap() {
            let f = f.unwrap().path();
            if f.is_dir() && f.to_string_lossy().ends_with(".golden") {
                out.push(f);
            }
        }
    }
    out.sort();
    out
}

/// A plan directory's files by their paths relative to it.
fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(root, &p, out);
            } else {
                let rel = p
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, std::fs::read(&p).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

/// The outputs of a forward run, as bits.
fn run(lp: earthsci_integrator::planned::LoadedPlan<f64>) -> Result<Vec<(u64, Vec<u64>)>, String> {
    let spec = RunSpec::<f64>::with_problem_and_tstops(
        lp.problem,
        &lp.run_config,
        lp.tspan,
        None,
        lp.timeline.refresh_times(),
    )
    .map_err(|e| e.to_string())?;
    let fwd = spec
        .forward(&spec.u0(), &spec.problem.p)
        .map_err(|e| e.to_string())?;
    Ok(fwd
        .outputs
        .iter()
        .map(|(t, u)| (t.to_bits(), u.iter().map(|x| x.to_bits()).collect()))
        .collect())
}

/// The goldens without data that the runtime does not run from their
/// directories either, by their paths under the fixtures: each has a step
/// without `dt` or limits, which the runtime does not run yet (D49), except
/// `box_state_scale/late_scale`, whose solve fails by design (its scale is
/// negative at the solve's state, D169), and `reseact_shaped/named`, which
/// asks for f32 factors (D307).
const NOT_RUN_FROM_DISK: &[&str] = &[
    "box_state_scale/late_scale.golden",
    "emission_compose/named.golden",
    "interp_slope/named.golden",
    "inverse_decay/auto.golden",
    "periodic_stencil/auto.golden",
    "pointwise_chemistry/auto.golden",
    "pointwise_chemistry/named.golden",
    "reseact_shaped/named.golden",
    "unnamed_lift/auto.golden",
];

#[test]
fn every_golden_without_data_runs_the_same_from_memory() {
    let (mut ran, mut refused) = (0, 0);
    let mut skipped = Vec::new();
    for dir in goldens() {
        let name = dir.strip_prefix(fixtures()).unwrap().display().to_string();
        let files = files(&dir);
        let plan: serde_json::Value = serde_json::from_slice(&files["plan.json"]).unwrap();
        if plan.get("forcing").is_some() {
            let Err(err) = load_plan_files::<f64>(&files) else {
                panic!("{name}: an in-memory plan with data was not refused")
            };
            assert!(
                err.to_string().contains("cannot read data"),
                "{name}: {err}"
            );
            refused += 1;
            continue;
        }
        // A golden the runtime does not run from its directory either (a
        // planner-only fixture) is not this test's concern, but only those
        // listed are skipped: any other failure from disk is a failure here.
        let disk = match load_plan::<f64>(&dir)
            .map_err(|e| e.to_string())
            .and_then(run)
        {
            Ok(d) => d,
            Err(e) => {
                skipped.push((name, e));
                continue;
            }
        };
        let memory = load_plan_files::<f64>(&files)
            .map_err(|e| e.to_string())
            .and_then(run)
            .unwrap_or_else(|e| panic!("{name} from memory: {e}"));
        assert!(disk == memory, "{name}: the runs differ");
        ran += 1;
    }
    let unexpected: Vec<_> = skipped
        .iter()
        .filter(|(n, _)| !NOT_RUN_FROM_DISK.contains(&n.as_str()))
        .collect();
    assert!(
        unexpected.is_empty(),
        "goldens that do not run from their directory: {unexpected:#?}"
    );
    let stale: Vec<_> = NOT_RUN_FROM_DISK
        .iter()
        .filter(|n| !skipped.iter().any(|(s, _)| s == *n))
        .collect();
    assert!(
        stale.is_empty(),
        "listed as not running from disk, but they run: {stale:?}"
    );
    assert!(ran >= 20, "only {ran} goldens ran");
    assert!(refused >= 1, "no golden with data");
}

/// D218, D248: a plan held in memory has its initial state with other
/// defaults, and a run of it with other values (`serve::Server`) is the run
/// loaded from its directory, bit for bit.
#[test]
fn a_plan_in_memory_runs_with_other_values() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::{
        load_plan_files_with_array_inputs, load_plan_files_with_array_inputs_and_options,
        load_plan_with_array_inputs,
    };
    use earthsci_integrator::serve::Server;
    let dir = fixtures().join("toy_subcycle_groups/limits.golden");
    let values = serde_json::json!({"Box.m": 0.75, "Box.x": [2.0, 0.5], "Box.s": [3.0, 20.0]});
    let values = values.as_object().unwrap();
    let run = |lp, values: &serde_json::Map<String, serde_json::Value>| {
        let lp: earthsci_integrator::planned::LoadedPlan<f64> = lp;
        let passes = lp.passes.clone();
        let builds = passes.summary().builds;
        let initial = lp.initial.clone().unwrap();
        let mut server = Server::new(lp).unwrap();
        let (mut u, mut p) = server.initial(values).unwrap();
        // No `ic` equation reads the values, so the start is the plan's with
        // the given states and builds nothing; a build of it gives the same.
        assert_eq!(passes.summary().builds, builds);
        assert_eq!(u, initial.rebuilt(values).unwrap());
        assert_eq!(passes.summary().builds, builds + 1);
        server.apply(values, &mut u, &mut p).unwrap();
        let out = server.run(&u, &p).unwrap();
        server.states_json(&out.outputs).to_string()
    };
    let disk = run(
        load_plan_with_array_inputs::<f64, _>(&dir, &DataOptions::default(), ["Box.s"]).unwrap(),
        values,
    );
    let memory = || load_plan_files_with_array_inputs::<f64, _>(&files(&dir), ["Box.s"]).unwrap();
    assert_eq!(disk, run(memory(), values));
    let data = DataOptions {
        passes: earthsci_ast::PassSwitches::parse("fuse=off").unwrap(),
        ..Default::default()
    };
    let switched =
        load_plan_files_with_array_inputs_and_options(&files(&dir), &data, ["Box.s"]).unwrap();
    let passes = switched.passes.clone();
    assert_eq!(disk, run(switched, values));
    let summary = passes.summary();
    let fuse = summary.passes.iter().find(|p| p.name == "fuse").unwrap();
    assert!(!fuse.on && fuse.builds == 0, "{summary}");
    // The values took effect.
    assert_ne!(disk, run(memory(), &serde_json::Map::new()));

    let mut lp = memory();
    assert!(lp.initial.take().is_some());
    assert!(matches!(
        Server::new(lp),
        Err(earthsci_integrator::Error::Config(_))
    ));
}
