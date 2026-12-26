//! A located switch at a jump (spec/methods.md §18.6, D228) on
//! toy_regime_fold (spec/toy-problems.md §1.21): `path`'s comparison reads
//! the regime `code`, so its switching function jumps where `x` crosses
//! `xc`, and `late` switches within a location tolerance of it. The run past
//! the switch (D303) sees both, giving `x = t` across trial sizes.
//! A separated threshold stays inactive if the first switch stalls `x`.
//! The counts are the process's (`locate_stats`, `located_margins`), so the
//! runs are in one test.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{locate_stats, located_margins, ForwardRun, RunSpec};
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

fn fixture_model() -> Value {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys/regime_fold.esm");
    serde_json::from_slice(&std::fs::read(fixture).unwrap()).unwrap()
}

fn planned(test: &str, rc: &Value, model: &Value) -> Result<std::path::PathBuf, String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("regime_fold")
        .join(test);
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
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

fn run(test: &str, rc: &Value, model: &Value) -> (ForwardRun<f64>, RunSpec<f64>) {
    let out = planned(test, rc, model).unwrap_or_else(|e| panic!("{test}: plan: {e}"));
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
fn a_switch_takes_the_regime_past_it() {
    let mut bad = Vec::new();
    let mut model = fixture_model();
    for (i, &max) in [0.5, 0.37, 0.23].iter().enumerate() {
        for reltol in [1e-3f64, 1e-4] {
            let test = format!("max{i}_rel{}", -reltol.log10().round() as i32);
            let ((l0, _, _), j0) = (locate_stats(), located_margins());
            let rc = config(
                max,
                reltol,
                &["Box.path", "Box.late"],
                &["Box.path", "Box.late"],
            );
            let (out, spec) = run(&test, &rc, &model);
            let ((l1, _, _), j1) = (locate_stats(), located_margins());
            let x = last(&out, &spec, "Box.x");
            for (c, &xi) in x.iter().enumerate() {
                if (xi - T).abs() > 1e-9 {
                    bad.push(format!("{test}: cell {c}: x {xi} vs {T}"));
                }
            }
            if l1 - l0 != 2 || j1 - j0 != 2 {
                bad.push(format!(
                    "{test}: {} located switches, {} runs past them, for two cells",
                    l1 - l0,
                    j1 - j0
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));

    // An isolated jump without a continuous monitor should stop at
    // the relative tolerance, well before a time-resolution search.
    let rc = config(
        0.37,
        1e-4,
        &["Box.path", "Box.late"],
        &["Box.path", "Box.late"],
    );
    model["models"]["Box"]["variables"]["eps"]["default"] = json!(10.0);
    model["models"]["Box"]["variables"]["rate_drop"]["default"] = json!(0.0);
    let (n, _, it) = locate_stats();
    run("isolated_jump", &rc, &model);
    let (n1, _, it1) = locate_stats();
    assert_eq!(n1 - n, 2);
    assert!(it1 - it <= 40, "{} iterates", it1 - it);

    // The first switch stalls x before the nearby second threshold.
    let variables = &mut model["models"]["Box"]["variables"];
    variables["eps"]["default"] = json!(1e-8);
    variables["rate_drop"]["default"] = json!(1.0);
    variables["xc"]["default"] = json!([0.7, 1.4]);
    let (out, spec) = run("separate_threshold", &rc, &model);
    let x = last(&out, &spec, "Box.x");
    assert_eq!(x.len(), 2);
    for (&xi, xc) in x.iter().zip([0.7, 1.4]) {
        assert!((xi - xc).abs() < 1e-8, "x {xi} vs {xc}");
    }

    // The two thresholds in one regime, 0, 1 and 2, with x stalled at 1:
    // one element switches, and two of its switching functions.
    let at = |v: &str| json!({"op": "index", "args": [v, "i"]});
    for e in model["models"]["Box"]["equations"].as_array_mut().unwrap() {
        if e["lhs"] == json!("path") {
            let past = json!({"op": "*", "args": [at("xc"), {"op": "+", "args": [1, "eps"]}]});
            e["rhs"]["expr"] = json!({"op": "ifelse", "args": [
                {"op": ">", "args": [at("x"), past]}, 2,
                {"op": "ifelse", "args": [{"op": ">", "args": [at("x"), at("xc")]}, 1, 0]}]});
        } else if e["lhs"]["op"] == json!("D") {
            e["rhs"]["expr"] = json!({"op": "-", "args": [1, {"op": "*", "args": [
                at("path"), {"op": "-", "args": [2, at("path")]}]}]});
        }
    }
    let rc = config(0.37, 1e-4, &["Box.path"], &["Box.path"]);
    let (out, spec) = run("one_regime", &rc, &model);
    for (&xi, xc) in last(&out, &spec, "Box.x").iter().zip([0.7, 1.4]) {
        assert!((xi - xc).abs() < 1e-8, "one regime: x {xi} vs {xc}");
    }

    // With no monitor (late's comparison starts at zero), the first
    // probe at 1e-4 sees path alone and the margin sees late alone.
    let mut model = fixture_model();
    let vars = &mut model["models"]["Box"]["variables"];
    vars["x"]["default"] = json!(1.0);
    vars["xc"]["default"] = json!([1.00005, 1.00005]);
    vars["rate_drop"]["default"] = json!(1.0);
    for e in model["models"]["Box"]["equations"].as_array_mut().unwrap() {
        if e["lhs"] == "path" {
            e["rhs"]["expr"]["args"][0]["args"][0] =
                json!({"op": "-", "args": [at("code"), at("late")]});
        } else if e["lhs"] == "late" {
            e["rhs"]["expr"]["args"][0] = json!({"op": ">", "args": [
                {"op": "*", "args": [{"op": "-", "args": [at("x"), 1]},
                                     {"op": "-", "args": [at("x"), 1.000100005]}]}, 0]});
        }
    }
    let flags = &["Box.path", "Box.late"];
    let (out, spec) = run("replacement", &config(1.0, 1e-4, flags, flags), &model);
    for xi in last(&out, &spec, "Box.x") {
        assert!((xi - 1.00005).abs() < 2e-8, "replacement: x {xi}");
    }

    // `path` alone at that probe's midpoint, neither at its end, `late` alone
    // at the margin: `code` is 1 for x - 1 in (4e-5, 6e-5], 2 past 1.00005e-4
    // and else 0, and an `==` has no switching function to narrow the bracket.
    let past = |o: f64, a: Value, b: Value| json!({"op": "ifelse", "args": [{"op": ">", "args": [at("x"), 1.0 + o]}, a, b]});
    let is =
        |v: i32| json!({"op": "ifelse", "args": [{"op": "==", "args": [at("code"), v]}, 1, 0]});
    for e in model["models"]["Box"]["equations"].as_array_mut().unwrap() {
        if e["lhs"] == "code" {
            let band = past(6e-5, json!(0), past(4e-5, json!(1), json!(0)));
            e["rhs"]["expr"] = past(1.00005e-4, json!(2), band);
        } else if e["lhs"] == "path" {
            e["rhs"]["expr"] = is(1);
        } else if e["lhs"] == "late" {
            e["rhs"]["expr"] = is(2);
        }
    }
    let (out, spec) = run("midpoint", &config(1.0, 1e-4, flags, flags), &model);
    for xi in last(&out, &spec, "Box.x") {
        assert!((xi - 1.00004).abs() < 2e-8, "midpoint: x {xi}");
    }
}

#[test]
fn a_located_regime_that_only_held_ones_read_need_not_be_held() {
    let mut model = fixture_model();
    // `code` is read by `path`'s definition alone, which is held.
    let mut rc = config(
        0.5,
        1e-4,
        &["Box.path", "Box.late"],
        &["Box.path", "Box.late", "Box.code"],
    );
    let out = planned("code_located", &rc, &model).unwrap_or_else(|e| panic!("code_located: {e}"));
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
    // A frozen RHS is also a leaf read. Its sampled tendency can vary
    // from step to step, even when the primary leaf holds path.
    rc["operators"]["frozen_dyn"] = json!({"select": {"variables": ["Box.y"]}});
    rc["schedule"]["sequence"][0]["subcycle"]["frozen"] = json!(["frozen_dyn"]);
    let box_model = &mut model["models"]["Box"];
    box_model["variables"]["y"] = json!({"type": "unknown", "shape": ["cell"], "default": 0.0});
    let equations = box_model["equations"].as_array_mut().unwrap();
    equations.push(json!({
        "lhs": {"op": "D", "args": ["y"], "wrt": "t"},
        "rhs": {"op": "faq", "output_idx": ["i"], "args": [],
                "ranges": {"i": {"from": "cell"}},
                "expr": {"op": "index", "args": ["code", "i"]}}
    }));
    let err = planned("frozen_code_read", &rc, &model).expect_err("frozen_code_read planned");
    assert!(err.starts_with("subcycle_locate_invalid"), "{err}");

    // `late` is read by the leaf: located, it must be held.
    let rc = config(0.5, 1e-4, &["Box.path"], &["Box.path", "Box.late"]);
    let err = planned("late_unheld", &rc, &fixture_model()).expect_err("late_unheld planned");
    assert!(err.starts_with("subcycle_locate_invalid"), "{err}");
}
