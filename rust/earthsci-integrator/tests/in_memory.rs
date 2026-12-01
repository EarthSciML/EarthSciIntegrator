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

#[test]
fn every_golden_without_data_runs_the_same_from_memory() {
    let (mut ran, mut refused) = (0, 0);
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
        // planner-only fixture) is not this test's concern.
        let Ok(disk) = load_plan::<f64>(&dir)
            .map_err(|e| e.to_string())
            .and_then(run)
        else {
            continue;
        };
        let memory = load_plan_files::<f64>(&files)
            .map_err(|e| e.to_string())
            .and_then(run)
            .unwrap_or_else(|e| panic!("{name} from memory: {e}"));
        assert!(disk == memory, "{name}: the runs differ");
        ran += 1;
    }
    assert!(ran >= 20, "only {ran} goldens ran");
    assert!(refused >= 1, "no golden with data");
}
