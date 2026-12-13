//! A located switch at a jump (spec/methods.md §18.6, D228) on
//! toy_regime_fold (spec/toy-problems.md §1.21): `path`'s comparison reads
//! the regime `code`, so its switching function jumps where `x` crosses
//! `xc`, and `late` switches `eps` past it, the same threshold written
//! another way. Bisection brackets the jump to the location tolerance, and
//! the switched iterate there has `path` switched but not `late`, a regime
//! whose rate carries `x` back across. The location takes the regime past
//! the jump instead, so `x = t` whatever the trial sizes. The counts are
//! the process's (`locate_stats`, `located_jumps`), so the runs are in one
//! test.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{locate_stats, located_jumps, ForwardRun, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

const T: f64 = 2.0;

/// spec/toy-problems.md §1.21's run config.
fn config(max: f64, reltol: f64, hold: &[&str], locate: &[&str]) -> Value {
    json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {"dyn": {"select": {"variables": ["Box.x"]}}},
        "step": {"dt": 1},
        "schedule": {"sequence": [{
            "id": "trials",
            "subcycle": {"leaf": "dyn", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
                         "control": {"dt_scope": "global"}},
            "group": ["cell"],
            "limits": [{"max": max}],
            "resolution": "none",
            "tolerance": {"reltol": reltol, "abstol": 1e-8, "hold": hold, "locate": locate}
        }]}
    })
}

fn planned(test: &str, rc: &Value) -> Result<std::path::PathBuf, String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("regime_fold")
        .join(test);
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys/regime_fold.esm");
    std::fs::copy(fixture, src.join("model.esm")).unwrap();
    std::fs::write(src.join("run.json"), serde_json::to_vec(rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&src.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .map_err(|e| match e {
            earthsci_integrator_planner::PlanError::Refused(r) => {
                format!("{}: {}", r.code, r.message)
            }
            e => format!("{e:?}"),
        })?;
    Ok(out)
}

fn run(test: &str, rc: &Value) -> (ForwardRun<f64>, RunSpec<f64>) {
    let out = planned(test, rc).unwrap_or_else(|e| panic!("{test}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{test}: load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{test}: run spec: {e}"));
    spec.set_threads(1);
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{test}: forward: {e}"));
    (out, spec)
}

fn last(run: &ForwardRun<f64>, spec: &RunSpec<f64>, name: &str) -> Vec<f64> {
    let u = &run.outputs.last().unwrap().1;
    spec.problem
        .variables
        .iter()
        .enumerate()
        .filter(|(_, v)| *v == name)
        .map(|(j, _)| u[j])
        .collect()
}

#[test]
fn a_switch_at_a_jump_takes_the_regime_past_it() {
    let mut bad = Vec::new();
    for (i, &max) in [0.5, 0.37, 0.23].iter().enumerate() {
        for reltol in [1e-3f64, 1e-4] {
            let test = format!("max{i}_rel{}", -reltol.log10().round() as i32);
            let ((l0, _, _), j0) = (locate_stats(), located_jumps());
            let rc = config(
                max,
                reltol,
                &["Box.path", "Box.late"],
                &["Box.path", "Box.late"],
            );
            let (out, spec) = run(&test, &rc);
            let ((l1, _, _), j1) = (locate_stats(), located_jumps());
            let x = last(&out, &spec, "Box.x");
            for (c, &xi) in x.iter().enumerate() {
                if (xi - T).abs() > 1e-9 {
                    bad.push(format!("{test}: cell {c}: x {xi} vs {T}"));
                }
            }
            if l1 - l0 != 2 || j1 - j0 != 2 {
                bad.push(format!(
                    "{test}: {} located switches, {} at a jump, for two cells",
                    l1 - l0,
                    j1 - j0
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn a_located_regime_that_only_held_ones_read_need_not_be_held() {
    // `code` is read by `path`'s definition alone, which is held.
    let rc = config(
        0.5,
        1e-4,
        &["Box.path", "Box.late"],
        &["Box.path", "Box.late", "Box.code"],
    );
    let out = planned("code_located", &rc).unwrap_or_else(|e| panic!("code_located: {e}"));
    let p: Value = serde_json::from_slice(&std::fs::read(out.join("plan.json")).unwrap()).unwrap();
    // `code`'s comparison has a switching function of its own.
    fn switching(v: &Value) -> Option<&Value> {
        match v {
            Value::Object(m) => m
                .get("switching")
                .or_else(|| m.values().find_map(switching)),
            Value::Array(a) => a.iter().find_map(switching),
            _ => None,
        }
    }
    let sw = switching(&p["schedule"]).expect("no switching list");
    assert!(
        sw.as_array().unwrap().iter().any(|v| v == "Box.code"),
        "switching {sw}"
    );
    // `late` is read by the leaf: located, it must be held.
    let rc = config(0.5, 1e-4, &["Box.path"], &["Box.path", "Box.late"]);
    let err = planned("late_unheld", &rc).expect_err("late_unheld planned");
    assert!(err.starts_with("subcycle_locate_invalid"), "{err}");
}
