//! An invocation that starts exactly on a located regime's threshold
//! (spec/methods.md §18.6, D315), on toy regime_threshold_start: the first
//! trial takes the regimes the solution enters. The located switches are
//! counted by the process, so this file holds one test.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{locate_stats, RunSpec};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::json;
use std::path::Path;

#[test]
fn a_start_on_a_threshold_takes_the_regime_entered() {
    let toy = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/toys/regime_threshold_start.esm");
    let flags = json!(["Box.on", "Box.along", "Box.back"]);
    for (first_pair, reuse) in [
        (false, None),
        (false, Some("trial")),
        (true, None),
        (true, Some("trial")),
    ] {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("regime_threshold_start")
            .join(reuse.unwrap_or("off"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut rc = json!({
            "esm_integrator": "0.1.0",
            "model": "model.esm",
            "operators": {"dyn": {"select": {"variables":
                ["Box.s", "Box.r", "Box.z", "Box.c", "Box.q", "Box.v", "Box.w"]}}},
            "step": {"dt": 0.1},
            "schedule": {"id": "trials",
                "subcycle": {"leaf": "dyn", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu"},
                "limits": [{"max": 0.05}],
                "tolerance": {"reltol": 1e-6, "abstol": 1e-8, "hold": flags, "locate": flags}}
        });
        // With r(0) = 1 and large absolute scales, both D211 estimates
        // exceed the 0.05 cap, putting q's return inside the first pair.
        if first_pair {
            let mut model: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&toy).unwrap()).unwrap();
            model["models"]["Box"]["variables"]["r"]["default"] = json!(1);
            std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
            rc["schedule"]["tolerance"]["abstol"] = json!(1000);
        } else {
            std::fs::copy(&toy, dir.join("model.esm")).unwrap();
        }
        if let Some(mode) = reuse {
            rc["schedule"]["tolerance"]["reuse_jacobian"] = json!(mode);
        }
        std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
        plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&dir.join("plan")))
            .unwrap();
        let lp = load_plan::<f64>(&dir.join("plan")).unwrap();
        let spec =
            RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let before = locate_stats().0;
        let run = spec
            .forward_with_history(&spec.u0(), &spec.problem.p)
            .unwrap();
        let located = locate_stats().0 - before;
        let u = &run.outputs.last().unwrap().1;
        let value = |name: &str| {
            u[spec
                .problem
                .variables
                .iter()
                .position(|v| v == name)
                .unwrap()]
        };
        // s leaves its threshold at once and z never does; only q's return
        // to its threshold is located.
        assert_eq!(located, 1, "{reuse:?}");
        if first_pair {
            let dt = run
                .tape
                .records
                .iter()
                .find_map(|record| match record {
                    TapeRecord::Leaf { dt, .. } => Some(*dt),
                    _ => None,
                })
                .unwrap();
            assert!((2.0 * dt - 0.04).abs() < 1e-8, "{reuse:?}: first half {dt}");
        }
        for (name, exact) in [
            ("Box.s", 0.2),
            ("Box.c", 0.1),
            ("Box.z", 0.0),
            ("Box.r", if first_pair { 1.1 } else { 0.1 }),
            ("Box.w", 0.04),
        ] {
            let v = value(name);
            assert!(
                (v - exact).abs() < 1e-8,
                "{reuse:?}: {name} = {v}, not {exact}"
            );
        }
    }
}
