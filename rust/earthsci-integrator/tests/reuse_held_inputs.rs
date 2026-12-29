//! The held inputs in the key of a kept Jacobian (`tolerance.reuse_jacobian`,
//! spec/methods.md §18.3, D219, D284). One test, because the counts are the
//! process's.

use earthsci_integrator::leaf::jacobian_reuse_stats;
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

/// `x[i]' = -k[i] x[i]` over four boxes, one group per box, `k[i] = c[i] (1 +
/// by)` held for each step of the leaf: the end state's bits and the
/// Jacobians formed and reused. `h` is the leaf's step size.
fn run(case: &str, by: Value, reuse: bool, threads: usize) -> (Vec<u64>, (u64, u64)) {
    run_at(case, by, json!(reuse), 1e-6, threads)
}

/// [`run`] with any `reuse_jacobian`, at the relative tolerance `reltol` and
/// a thousandth of it as the absolute one.
fn run_at(
    case: &str,
    by: Value,
    reuse: Value,
    reltol: f64,
    threads: usize,
) -> (Vec<u64>, (u64, u64)) {
    let ix = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let faq = |expr: Value| {
        json!({"op": "faq", "args": [], "output_idx": ["i"],
            "ranges": {"i": {"from": "cell"}}, "expr": expr})
    };
    let mut model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "reuse_held_inputs"},
        "index_sets": {"cell": {"kind": "interval", "size": 4}},
        "models": {"Box": {
            "variables": {
                "x": {"type": "unknown", "shape": ["cell"], "default": [1.0, 2.0, 3.0, 4.0]},
                "c": {"type": "parameter", "shape": ["cell"], "default": [0.5, 1.0, 2.0, 4.0]},
                "h": {"type": "parameter", "default": 0.0},
                "k": {"type": "unknown", "shape": ["cell"], "description": "a held rate"}
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                 "rhs": faq(json!({"op": "*", "args": [-1, ix("k"), ix("x")]}))},
                {"lhs": "k", "rhs": faq(json!({"op": "*",
                    "args": [ix("c"), {"op": "+", "args": [1, by]}]}))}
            ]
        }},
        "solver": {"time_span": {"start": 0, "end": 0.05}}
    });
    let mut config = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {"decay": {"select": {"components": "Box"}}},
        // Two short outer steps still exercise many adaptive trials per group.
        "step": {"dt": 0.025},
        "schedule": {"sequence": [{
            "id": "groups",
            "subcycle": {"leaf": "decay", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
                "freeze": ["Box.k"], "bind_dt": {"Box.h": "leaf"},
                "control": {"dt_scope": "global"}},
            "group": ["cell"],
            "tolerance": {"reltol": reltol, "abstol": reltol * 1e-3, "reuse_jacobian": reuse}
        }]}
    });
    let bx = &mut model["models"]["Box"];
    let leaf = &mut config["schedule"]["sequence"][0]["subcycle"];
    if case.starts_with("two fields") {
        bx["variables"]["extra"] = json!({"type": "unknown", "shape": ["cell"]});
        bx["equations"].as_array_mut().unwrap().push(json!({
            "lhs": "extra", "rhs": faq(if by == 0 { json!("h") } else { json!(1) })
        }));
        bx["equations"][0]["rhs"]["expr"]["args"][1] =
            json!({"op": "+", "args": [ix("k"), ix("extra")]});
        if case == "two fields, one cell" {
            bx["variables"]["x"]["default"] = json!([1.0]);
            bx["variables"]["c"]["default"] = json!([0.5]);
            model["index_sets"]["cell"]["size"] = json!(1);
        }
        leaf["freeze"] = json!(["Box.k", "Box.extra"]);
    } else if case == "whole domain" {
        bx["variables"]["q"] =
            json!({"type": "unknown", "shape": ["cell"], "default": [1.0, 2.0, 3.0, 4.0]});
        bx["equations"].as_array_mut().unwrap().push(json!({
            "lhs": {"op": "D", "args": ["q"], "wrt": "t"}, "rhs": faq(json!(0))
        }));
        config["operators"]["decay"]["select"] = json!({"variables": "Box.x"});
        config["operators"]["keep"] = json!({"select": {"variables": "Box.q"}});
        config["schedule"]["sequence"]
            .as_array_mut()
            .unwrap()
            .insert(
                0,
                json!({"leaf": "keep", "alg": "ForwardEuler", "dt": "step"}),
            );
    }
    if case.starts_with("two levels") {
        // Two rates per cell, of which the leaf reads the first; the one at
        // the level `case` names depends on the step size.
        let on = if case.ends_with("read") {
            [1.0, 0.0]
        } else {
            [0.0, 1.0]
        };
        model["index_sets"]["level"] = json!({"kind": "interval", "size": 2});
        let bx = &mut model["models"]["Box"];
        bx["variables"]["k"]["shape"] = json!(["cell", "level"]);
        bx["variables"]["w"] = json!({"type": "parameter", "shape": ["level"], "default": on});
        bx["equations"][0]["rhs"]["expr"]["args"][1] =
            json!({"op": "index", "args": ["k", "i", 1]});
        bx["equations"][1]["rhs"]["output_idx"] = json!(["i", "l"]);
        bx["equations"][1]["rhs"]["ranges"]["l"] = json!({"from": "level"});
    }
    if case == "next cell" {
        let bx = &mut model["models"]["Box"];
        bx["variables"]["w"] =
            json!({"type": "parameter", "shape": ["cell"], "default": [0.0, 1.0, 0.0, 1.0]});
        let next = json!({"op": "min", "args": [{"op": "+", "args": ["i", 1]}, 4]});
        bx["equations"][0]["rhs"]["expr"]["args"][1] = json!({"op": "index", "args": ["k", next]});
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("reuse_held_inputs")
        .join(format!("{case}-{reuse}-{reltol}-{threads}").replace('"', ""));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.set_threads(threads);
    let before = jacobian_reuse_stats();
    let run = spec
        .forward(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{case}: {e}"));
    let after = jacobian_reuse_stats();
    let end = &run.outputs.last().unwrap().1;
    (
        end.iter().map(|x| x.to_bits()).collect(),
        (after.0 - before.0, after.1 - before.1),
    )
}

#[test]
fn a_kept_jacobian_serves_only_the_held_inputs_it_was_formed_with() {
    // The held rate depends on the step size, which the key leaves out: the
    // trial's whole step and first half start at one point with two rates.
    let changing = || json!("h");
    let (without, _) = run("changing", changing(), false, 1);
    let (with, (formed, reused)) = run("changing", changing(), true, 1);
    println!("changing: {formed} formed, {reused} reused");
    let largest = without
        .iter()
        .zip(&with)
        .map(|(a, b)| (f64::from_bits(*a) / f64::from_bits(*b) - 1.0).abs())
        .fold(0.0, f64::max);
    assert_eq!(with, without, "largest relative difference {largest:e}");
    assert!(
        formed > 0 && reused == 0,
        "{formed} formed, {reused} reused"
    );

    // The held rate depends on the group's state at the step's start: the
    // whole step's Jacobian serves the first half, however the groups are
    // scheduled, since a group compares its own elements only.
    let state = || json!({"op": "index", "args": ["x", "i"]});
    let (without, _) = run("state", state(), false, 1);
    let (with, counts) = run("state", state(), true, 1);
    println!("state: {counts:?}");
    assert_eq!(with, without);
    assert!(counts.1 > 0 && counts.0 < 3 * counts.1, "{counts:?}");
    for _ in 0..5 {
        assert_eq!(run("state", state(), true, 4), (with.clone(), counts));
    }

    // Two held fields, of which only one, each in turn, changes between the
    // whole step and the first half. With one cell they are adjacent in the
    // program's layout.
    for case in ["two fields", "two fields, one cell"] {
        for by in [json!(0), json!("h")] {
            let (without, _) = run(case, by.clone(), false, 1);
            let (with, (formed, reused)) = run(case, by, true, 1);
            assert_eq!(with, without, "{case}");
            assert!(
                formed > 0 && reused == 0,
                "{case}: {formed} formed, {reused} reused"
            );
        }
    }

    // Reading cell 1 of immutable q for every group forces a whole-domain
    // held sample. Form a new Jacobian even when the sample is unchanged.
    let nonlocal = || json!({"op": "index", "args": ["q", 1]});
    let (without, _) = run("whole domain", nonlocal(), false, 1);
    let (with, (formed, reused)) = run("whole domain", nonlocal(), true, 1);
    assert_eq!(with, without);
    assert!(
        formed > 0 && reused == 0,
        "{formed} formed, {reused} reused"
    );

    // Each group reads the next cell's rate, which depends on the step size
    // at cells 2 and 4 only: at groups 1 and 3 the group's own rate is the
    // same in both steps and the one the leaf reads is not.
    let odd = || json!({"op": "*", "args": ["h", {"op": "index", "args": ["w", "i"]}]});
    let (without, _) = run("next cell", odd(), false, 1);
    for threads in [1, 4] {
        let (with, (formed, reused)) = run("next cell", odd(), true, threads);
        assert_eq!(with, without);
        assert!(
            formed > 0 && reused == 0,
            "{formed} formed, {reused} reused"
        );
    }

    // There `true` forms every Jacobian, while "trial" (D273) still uses the
    // one of the trial's start, an approximation: its result is within the
    // tolerance of the others' and nears it faster than the tolerance falls.
    let mut distances = Vec::new();
    for reltol in [1e-6, 1e-8] {
        let at = |reuse: Value| run_at("next cell", odd(), reuse, reltol, 1);
        let (none, _) = at(json!(false));
        let (same_point, (_, reused)) = at(json!(true));
        assert_eq!(same_point, none);
        assert_eq!(reused, 0);
        let (trial, (formed, reused)) = at(json!("trial"));
        assert!(reused > formed, "{formed} formed, {reused} reused");
        let distance = none
            .iter()
            .zip(&trial)
            .map(|(a, b)| (f64::from_bits(*a) / f64::from_bits(*b) - 1.0).abs())
            .fold(0.0, f64::max);
        println!("trial at {reltol:e}: {distance:e}, {formed} formed, {reused} reused");
        assert!(distance <= reltol, "{distance:e} at {reltol:e}");
        distances.push(distance);
    }
    assert!(distances[1] / 1e-8 < distances[0] / 1e-6, "{distances:?}");

    // Of its cell's two rates the leaf reads one: the sample is defined there
    // alone (§18.5), so the other's change refuses no Jacobian (D290).
    let by_level = || json!({"op": "*", "args": ["h", {"op": "index", "args": ["w", "l"]}]});
    for (case, reuses) in [("two levels, other", true), ("two levels, read", false)] {
        let (without, _) = run(case, by_level(), false, 1);
        let (with, counts) = run(case, by_level(), true, 1);
        println!("{case}: {counts:?}");
        assert_eq!(with, without, "{case}");
        assert!(
            counts.0 > 0 && (counts.1 > 0) == reuses,
            "{case}: {counts:?}"
        );
        assert_eq!(run(case, by_level(), true, 4), (with, counts), "{case}");
    }
}
