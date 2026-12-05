//! The plan cache (spec/plan.md §11, D195): a hit writes the files a plan
//! writes, any change to an input misses, and a damaged entry is replaced.

mod common;

use common::conformance;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, plan_into, CacheUse, Options};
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
    let options = Options {
        cache: Some(work.join("cache")),
        ..Options::default()
    };
    let want = plan(&rc, &Options::default(), &AstDiffBands)
        .unwrap()
        .files()
        .unwrap();

    let miss = plan_into(&rc, &work.join("a"), &options, &AstDiffBands).unwrap();
    let CacheUse::Miss {
        key,
        store_error: None,
    } = miss
    else {
        panic!("first plan: {miss:?}")
    };
    assert_eq!(tree(&work.join("a")), want);
    let hit = plan_into(&rc, &work.join("b"), &options, &AstDiffBands).unwrap();
    assert_eq!(hit, CacheUse::Hit { key: key.clone() });
    assert_eq!(tree(&work.join("b")), want);

    // A damaged entry misses and is replaced.
    let entry = work.join("cache/v1").join(&key);
    fs::write(entry.join("files/plan.json"), b"{}").unwrap();
    let again = plan_into(&rc, &work.join("c"), &options, &AstDiffBands).unwrap();
    assert!(matches!(again, CacheUse::Miss { .. }), "{again:?}");
    assert_eq!(tree(&work.join("c")), want);
    let hit = plan_into(&rc, &work.join("c"), &options, &AstDiffBands).unwrap();
    assert_eq!(hit, CacheUse::Hit { key: key.clone() });

    // Any change to the run config or the model is a new key.
    let mut bytes = fs::read(&rc).unwrap();
    bytes.push(b'\n');
    fs::write(&rc, &bytes).unwrap();
    let changed = plan_into(&rc, &work.join("d"), &options, &AstDiffBands).unwrap();
    let CacheUse::Miss { key: k2, .. } = changed else {
        panic!("changed run config: {changed:?}")
    };
    assert_ne!(k2, key);
    let mut model = fs::read(case.join("model.esm")).unwrap();
    model.push(b'\n');
    fs::write(case.join("model.esm"), &model).unwrap();
    let changed = plan_into(&rc, &work.join("e"), &options, &AstDiffBands).unwrap();
    let CacheUse::Miss { key: k3, .. } = changed else {
        panic!("changed model: {changed:?}")
    };
    assert_ne!(k3, k2);

    // The options are part of the key.
    let full = Options {
        validate: earthsci_integrator_planner::Validate::Full,
        ..options.clone()
    };
    let changed = plan_into(&rc, &work.join("f"), &full, &AstDiffBands).unwrap();
    assert!(matches!(changed, CacheUse::Miss { .. }), "{changed:?}");
    // Only the entries and their staging are in the cache directory.
    for e in fs::read_dir(work.join("cache/v1")).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().into_owned();
        assert_eq!(name.len(), 64, "{name}");
    }
}
