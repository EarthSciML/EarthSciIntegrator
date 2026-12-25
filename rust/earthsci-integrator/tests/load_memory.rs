//! A loaded plan holds no workspace of the whole-domain evaluations that
//! loading makes to check its documents. A run keeps the ones it makes; in a
//! grouped subcycle many documents are evaluated at cells only, and theirs
//! are never made again.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::serve::Server;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Map, Value};
use std::path::Path;

/// `box_relax_last` over `cells` cells (a multiple of the fixture's 3), in a
/// subcycle with one group per cell when `grouped`: how many whole-domain
/// workspaces the plan's programs hold once loaded, after a run and after a
/// second one.
fn workspaces(cells: usize, grouped: bool) -> [usize; 3] {
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax_last");
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(from.join(name)).unwrap()).unwrap()
    };
    let mut model = read("model.esm");
    model["index_sets"]["cell"]["size"] = json!(cells);
    let variables = model["models"]["Salt"]["variables"].as_object_mut();
    for v in variables.unwrap().values_mut() {
        if let Some(Value::Array(a)) = v.get_mut("default") {
            *a = a.iter().cycle().take(cells).cloned().collect();
        }
    }
    let mut rc = read("last.run.json");
    if grouped {
        rc["axes"] = json!({"horizontal": [], "vertical": "cell"});
        rc["schedule"] = json!({
            "subcycle": rc["schedule"].clone(),
            "group": ["cell"],
            "limits": [{"max": 1}],
        });
    }

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("load_memory")
        .join(format!("{cells}_{grouped}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap();

    let lp = load_plan::<f64>(&dir.join("plan")).unwrap();
    let timeline = lp.timeline.clone();
    let held = || -> usize {
        let programs = timeline.document_programs();
        assert!(!programs.is_empty());
        let held = programs.iter().map(|p| p.pooled_workspace_threads().len());
        held.sum()
    };
    let loaded = held();
    let server = Server::new(lp).unwrap();
    let (u, p) = server.initial(&Map::new()).unwrap();
    let after = [(); 2].map(|()| {
        server.run(&u, &p).unwrap();
        held()
    });
    [loaded, after[0], after[1]]
}

#[test]
fn a_loaded_plan_holds_no_workspace_of_its_checks() {
    for cells in [30, 300] {
        assert_eq!(workspaces(cells, true), [0, 0, 0], "{cells} groups");
        let [loaded, first, second] = workspaces(cells, false);
        assert_eq!(loaded, 0, "{cells} cells, no groups");
        assert!(first > 0, "a run keeps the workspaces it makes");
        assert_eq!(first, second, "the next run leaves the pool size unchanged");
    }
}
