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
#[cfg(feature = "esio")]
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
    assert_eq!(
        entries, PLAN_ENTRIES,
        "spec/schemas/plan.schema.json (left) and this runtime's PLAN_ENTRIES (right) differ. \
         A plan with an entry missing from the list is refused (D305): make the runtime read \
         the entry, or refuse the plans that ask for it, then add it to PLAN_ENTRIES in \
         src/planned.rs, and do the same in the Julia runtime's src/plan_runtime.jl"
    );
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
    assert!(with(&[("lifts", json!(null))]).contains("lifts"));
    // Another version is the first thing said about a plan.
    let message = with(&[("invented", json!(1)), ("esm_integrator", json!("9.0.0"))]);
    assert!(message.contains("9.0.0"), "{message}");
}

#[test]
fn a_recorded_lift_is_refused_before_loading_derived_documents() {
    let path = repo("tests/conformance/plans/valid/recorded-lift.plan.json");
    let files = BTreeMap::from([("plan.json".into(), std::fs::read(path).unwrap())]);
    let message = error(&files).unwrap();
    assert!(
        message.contains(r#"esm_integrator "0.2.0" is not"#)
            || message.contains("plan.json: lifts"),
        "{message}"
    );
}

/// Four plans lack local files and one starts before its data. All five
/// must reach data loading after their entries are checked.
#[test]
#[cfg(feature = "esio")]
fn stored_plans_load() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::load_plan_with;

    let mut dirs = Vec::new();
    stored(&repo("tests/conformance"), &mut dirs);
    let missing = "(os error 2)";
    let mut expected = BTreeMap::from([
        ("argument_bands/faces.golden", ("fluxes.nc", missing)),
        ("argument_bands/nofaces.golden", ("fluxes.nc", missing)),
        (
            "argument_behind_observed/reach.golden",
            ("faces.nc", missing),
        ),
        ("forced_column/named.golden", ("surface.nc", missing)),
        (
            "kept_observeds/derivatives.golden",
            ("provider Met.T", "esm_window_uncovered"),
        ),
    ]);
    for dir in &dirs {
        let plan: Value =
            serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
        // The model's path is relative to the run config's directory, where
        // the golden directory lies.
        let model = plan["inputs"]["model"]["path"].as_str().unwrap();
        let data = DataOptions {
            model: Some(dir.parent().unwrap().join(model)),
            cache_dir: Some(Path::new(env!("CARGO_TARGET_TMPDIR")).join("plan-entries-cache")),
            ..Default::default()
        };
        if let Err(e) = load_plan_with::<f64>(dir, &data) {
            let e = e.to_string();
            let name = dir
                .strip_prefix(repo("tests/conformance/plans/fixtures"))
                .unwrap_or(dir)
                .to_string_lossy()
                .replace('\\', "/");
            // Its run config asks for f32 factors (D307).
            if name == "reseact_shaped/named.golden" {
                assert!(e.contains("precision factors = f32"), "{name}: {e}");
                continue;
            }
            let Some((source, diagnostic)) = expected.remove(name.as_str()) else {
                panic!("{name}: {e}");
            };
            assert!(
                plan.get("forcing").is_some()
                    && !e.contains("plan_entry_unknown")
                    && e.contains("the data:")
                    && e.contains(source)
                    && e.contains(diagnostic),
                "{name}: {e}"
            );
        }
    }
    assert!(expected.is_empty(), "unexpectedly loaded: {expected:?}");
}
