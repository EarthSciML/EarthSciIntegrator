//! `plan_in_memory`, the planner with no filesystem (for wasm32): for every
//! plan fixture case, planning the run config's and the model's bytes gives
//! the files `plan` of the run config on disk gives, byte for byte.

use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, plan_in_memory, Options};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/plans/fixtures")
}

/// Every `<case>.run.json` under the fixtures.
fn cases() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in std::fs::read_dir(fixtures()).unwrap() {
        let dir = dir.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        for f in std::fs::read_dir(&dir).unwrap() {
            let f = f.unwrap().path();
            if f.to_string_lossy().ends_with(".run.json") {
                out.push(f);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn every_case_plans_the_same_in_memory() {
    let cases = cases();
    assert!(cases.len() > 50, "{} cases", cases.len());
    for rc_path in cases {
        let name = rc_path
            .strip_prefix(fixtures())
            .unwrap()
            .display()
            .to_string();
        let rc = std::fs::read(&rc_path).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&rc).unwrap();
        let model =
            std::fs::read(rc_path.parent().unwrap().join(v["model"].as_str().unwrap())).unwrap();
        let disk = plan(&rc_path, &Options::default(), &AstDiffBands)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .files()
            .unwrap();
        let memory = plan_in_memory(&rc, &model, &Options::default(), &AstDiffBands)
            .unwrap_or_else(|e| panic!("{name} in memory: {e}"))
            .files()
            .unwrap();
        // The report names the run config by its file name, which differs.
        let keys =
            |f: &std::collections::BTreeMap<String, Vec<u8>>| f.keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&disk), keys(&memory), "{name}");
        for (path, bytes) in &disk {
            if path == "plan.json" || path == "plan.report.json" {
                continue;
            }
            assert!(memory[path] == *bytes, "{name}: {path} differs");
        }
        let plan_json = |f: &std::collections::BTreeMap<String, Vec<u8>>| {
            let mut v: serde_json::Value = serde_json::from_slice(&f["plan.json"]).unwrap();
            v["inputs"]["run_config"]["path"] = serde_json::Value::Null;
            v
        };
        assert_eq!(plan_json(&disk), plan_json(&memory), "{name}: plan.json");
    }
}

/// The run config is read as `/run.json`, and the plan's `inputs` say so.
#[test]
fn the_plan_names_the_run_config_run_json() {
    let rc_path = fixtures().join("inverse_decay/auto.run.json");
    let rc = std::fs::read(&rc_path).unwrap();
    let v: serde_json::Value = serde_json::from_slice(&rc).unwrap();
    let model =
        std::fs::read(rc_path.parent().unwrap().join(v["model"].as_str().unwrap())).unwrap();
    let files = plan_in_memory(&rc, &model, &Options::default(), &AstDiffBands)
        .unwrap()
        .files()
        .unwrap();
    let p: serde_json::Value = serde_json::from_slice(&files["plan.json"]).unwrap();
    assert_eq!(p["inputs"]["run_config"]["path"], "run.json");
    assert_eq!(p["inputs"]["model"]["path"], v["model"]);
}

/// A model that is not JSON is refused as a model load failure.
#[test]
fn a_model_that_does_not_load_is_refused() {
    let rc = br#"{"esm_integrator": "0.1.0", "model": "m.esm", "schedule": "auto"}"#;
    let Err(err) = plan_in_memory(rc, b"not json", &Options::default(), &AstDiffBands) else {
        panic!("a model that is not JSON was planned");
    };
    assert!(err.to_string().contains("model_load_failed"), "{err}");
}
