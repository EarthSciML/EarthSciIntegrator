//! The plan cache (spec/plan.md §11, D195): a hit writes the files a plan
//! writes, any change to an input misses, and a damaged entry is replaced.

#![cfg(not(target_arch = "wasm32"))]

mod common;

use common::conformance;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, plan_into, CacheUse, Options, Validate};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Every file under `dir`, by its path relative to it.
fn tree(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                todo.push(p);
            } else {
                let rel = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
                out.insert(rel, fs::read(&p).unwrap());
            }
        }
    }
    out
}

fn scratch(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn hit_writes_the_planned_files() {
    let work = scratch("plan-cache-hit");
    let case = work.join("case");
    fs::create_dir_all(&case).unwrap();
    let fixture = conformance().join("plans/fixtures/assembly_inline");
    for f in ["model.esm", "frozen.run.json"] {
        fs::copy(fixture.join(f), case.join(f)).unwrap();
    }
    let rc = case.join("frozen.run.json");
    let options = Options::default();
    let cache_dir = work.join("cache");
    let cache = Some(cache_dir.as_path());
    let want = plan(&rc, &Options::default(), &AstDiffBands)
        .unwrap()
        .files()
        .unwrap();

    let miss = plan_into(&rc, &work.join("a"), &options, cache).unwrap();
    let CacheUse::Miss {
        key,
        store_error: None,
    } = miss
    else {
        panic!("first plan: {miss:?}")
    };
    assert_eq!(tree(&work.join("a")), want);
    let hit = plan_into(&rc, &work.join("b"), &options, cache).unwrap();
    assert_eq!(hit, CacheUse::Hit { key: key.clone() });
    assert_eq!(tree(&work.join("b")), want);

    // A damaged entry misses and is replaced.
    let entry = cache_dir.join("v1").join(&key);
    fs::write(entry.join("files/plan.json"), b"{}").unwrap();
    let again = plan_into(&rc, &work.join("c"), &options, cache).unwrap();
    assert!(matches!(again, CacheUse::Miss { .. }), "{again:?}");
    assert_eq!(tree(&work.join("c")), want);
    let hit = plan_into(&rc, &work.join("c"), &options, cache).unwrap();
    assert_eq!(hit, CacheUse::Hit { key: key.clone() });

    // An entry that omits a required file also misses and is repaired.
    let record = entry.join("entry.json");
    let mut contents: serde_json::Value =
        serde_json::from_slice(&fs::read(&record).unwrap()).unwrap();
    contents["files"]
        .as_object_mut()
        .unwrap()
        .remove("plan.report.json");
    fs::write(record, contents.to_string()).unwrap();
    let repaired = plan_into(&rc, &work.join("repaired"), &options, cache).unwrap();
    assert_eq!(
        repaired,
        CacheUse::Miss {
            key: key.clone(),
            store_error: None,
        }
    );
    assert_eq!(tree(&work.join("repaired")), want);

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        // A dangling symlink at the destination is still a damaged entry.
        fs::remove_dir_all(&entry).unwrap();
        symlink(work.join("missing"), &entry).unwrap();
        let repaired = plan_into(&rc, &work.join("replaced-link"), &options, cache).unwrap();
        assert_eq!(
            repaired,
            CacheUse::Miss {
                key: key.clone(),
                store_error: None,
            }
        );
        assert!(entry.is_dir());
        assert_eq!(tree(&work.join("replaced-link")), want);
    }

    // Any change to the run config or the model is a new key.
    let mut bytes = fs::read(&rc).unwrap();
    bytes.push(b'\n');
    fs::write(&rc, &bytes).unwrap();
    let changed = plan_into(&rc, &work.join("d"), &options, cache).unwrap();
    let CacheUse::Miss { key: k2, .. } = changed else {
        panic!("changed run config: {changed:?}")
    };
    assert_ne!(k2, key);
    let mut model = fs::read(case.join("model.esm")).unwrap();
    model.push(b'\n');
    fs::write(case.join("model.esm"), &model).unwrap();
    let changed = plan_into(&rc, &work.join("e"), &options, cache).unwrap();
    let CacheUse::Miss { key: k3, .. } = changed else {
        panic!("changed model: {changed:?}")
    };
    assert_ne!(k3, k2);

    // The options are part of the key.
    let full = Options {
        validate: Validate::Full,
        ..options
    };
    let changed = plan_into(&rc, &work.join("f"), &full, cache).unwrap();
    assert!(matches!(changed, CacheUse::Miss { .. }), "{changed:?}");
    // Only the entries and their staging are in the cache directory.
    for e in fs::read_dir(work.join("cache/v1")).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().into_owned();
        assert_eq!(name.len(), 64, "{name}");
    }
}

#[test]
fn invalid_time_override_is_refused_with_warm_cache() {
    let work = scratch("plan-cache-invalid-time");
    let rc = conformance().join("plans/fixtures/assembly_inline/frozen.run.json");
    let cache_dir = work.join("cache");
    let cache = Some(cache_dir.as_path());
    plan_into(&rc, &work.join("valid"), &Options::default(), cache).unwrap();
    let invalid = Options {
        time: Some(serde_json::Value::Null),
        validate: Validate::Structural,
    };
    let ordinary = plan(&rc, &invalid, &AstDiffBands).unwrap_err();
    let cached = plan_into(&rc, &work.join("invalid"), &invalid, cache).unwrap_err();
    assert_eq!(ordinary.to_string(), cached.to_string());
    assert!(!work.join("invalid").exists());
}

#[cfg(unix)]
#[test]
fn run_config_aliases_write_their_own_plan_inputs() {
    use std::os::unix::fs::symlink;

    let work = scratch("plan-cache-config-alias");
    let fixture = conformance().join("plans/fixtures/assembly_inline");
    for file in ["model.esm", "frozen.run.json"] {
        fs::copy(fixture.join(file), work.join(file)).unwrap();
    }
    let rc = work.join("frozen.run.json");
    let alias = work.join("alias.run.json");
    symlink(&rc, &alias).unwrap();
    let options = Options::default();
    let cache_dir = work.join("cache");
    let cache = Some(cache_dir.as_path());
    let original = plan_into(&rc, &work.join("original"), &options, cache).unwrap();
    let alternate = plan_into(&alias, &work.join("alternate"), &options, cache).unwrap();
    assert!(matches!(
        original,
        CacheUse::Miss {
            store_error: None,
            ..
        }
    ));
    assert!(matches!(
        alternate,
        CacheUse::Miss {
            store_error: None,
            ..
        }
    ));
    let expected = plan(&alias, &options, &AstDiffBands)
        .unwrap()
        .files()
        .unwrap();
    assert_eq!(tree(&work.join("alternate")), expected);
}
