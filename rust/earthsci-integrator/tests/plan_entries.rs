//! The top-level entries of a plan (spec/plan.md §3, D305): a runtime refuses
//! a plan with one it does not know, and every stored plan has only known ones.

use earthsci_integrator::planned::{load_plan_files, PLAN_ENTRIES};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn repo(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

/// The files of the plan directory `dir`, by their paths relative to it.
fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let read = |p: &Path| std::fs::read(p).unwrap();
    let mut out = BTreeMap::from([("plan.json".to_string(), read(&dir.join("plan.json")))]);
    for f in std::fs::read_dir(dir.join("derived")).unwrap() {
        let f = f.unwrap();
        out.insert(
            format!("derived/{}", f.file_name().to_string_lossy()),
            read(&f.path()),
        );
    }
    out
}

/// Every stored plan directory under `dir`.
fn stored(dir: &Path, out: &mut Vec<PathBuf>) {
    for f in std::fs::read_dir(dir).unwrap() {
        let f = f.unwrap().path();
        if f.is_dir() {
            stored(&f, out);
        } else if f.file_name().is_some_and(|n| n == "plan.json") {
            out.push(dir.to_path_buf());
        }
    }
}

fn error(files: &BTreeMap<String, Vec<u8>>) -> Option<String> {
    load_plan_files::<f64>(files).err().map(|e| e.to_string())
}

#[test]
fn the_runtime_decides_on_every_entry_of_the_format() {
    let schema: Value =
        serde_json::from_slice(&std::fs::read(repo("spec/schemas/plan.schema.json")).unwrap())
            .unwrap();
    let mut entries: Vec<&str> = schema["properties"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    entries.sort_unstable();
    assert_eq!(entries, PLAN_ENTRIES);
}

#[test]
fn a_non_object_plan_is_refused_before_checking_the_version() {
    let files = BTreeMap::from([("plan.json".into(), b"[]".to_vec())]);
    let message = error(&files).unwrap();
    assert!(
        message.contains("plan.json is not a JSON object"),
        "{message}"
    );
}

#[test]
fn an_entry_it_does_not_know_is_refused_by_name() {
    let plan = files(&repo(
        "tests/conformance/plans/fixtures/no_operators/auto.golden",
    ));
    assert_eq!(error(&plan), None);
    let with = |added: &[(&str, Value)]| {
        let mut json: Value = serde_json::from_slice(&plan["plan.json"]).unwrap();
        for (k, v) in added {
            json[*k] = v.clone();
        }
        let mut files = plan.clone();
        files.insert("plan.json".into(), serde_json::to_vec(&json).unwrap());
        error(&files).unwrap()
    };
    for (added, named) in [
        (vec![("invented", json!(1))], "`invented`"),
        (vec![("zeta", json!(1)), ("alpha", json!(1))], "`alpha`"),
    ] {
        let message = with(&added);
        assert!(
            message.contains("plan_entry_unknown") && message.contains(named),
            "{message}"
        );
    }
    // Another version is the first thing said about a plan.
    let message = with(&[("invented", json!(1)), ("esm_integrator", json!("9.0.0"))]);
    assert!(message.contains("9.0.0"), "{message}");
}

/// No stored plan is refused for its entries.
#[test]
fn stored_plans_have_only_known_entries() {
    let mut dirs = Vec::new();
    stored(&repo("tests/conformance"), &mut dirs);
    assert!(dirs.len() > 100, "{}", dirs.len());
    let mut loaded = 0;
    for dir in &dirs {
        match error(&files(dir)) {
            None => loaded += 1,
            Some(e) => {
                assert!(!e.contains("plan_entry_unknown"), "{}: {e}", dir.display());
                eprintln!("not loaded: {}: {e}", dir.display());
            }
        }
    }
    eprintln!("{loaded} of {} stored plans loaded", dirs.len());
    assert!(loaded > 0);
}
