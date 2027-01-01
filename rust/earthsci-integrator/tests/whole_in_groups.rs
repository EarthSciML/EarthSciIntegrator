//! A document that a subcycle's groups evaluate over the whole domain,
//! because it has no evaluation at a group's cells, says so with the refusal
//! in the plan's record and the run profile (spec/methods.md §18.5,
//! spec/profile.md §3.5).
//!
//! The profile is the process's, so this file holds one test.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::profile;
use earthsci_integrator::schedule::{NodeRounds, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

/// Three levels, one group a level, and two leaves in each group: `own`
/// reads `a` at its level inside an operator's body, `other` at the level
/// below, which is no evaluation at the group's cells.
#[test]
fn a_group_says_why_a_document_covers_the_whole_domain() {
    check(false);
    check(true);
}

fn check(tolerance: bool) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("whole_in_groups");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ix = |v: &str, k: &str| json!({"op": "index", "args": [v, k]});
    let d = |v: &str, rate: Value| {
        json!({"lhs": {"op": "D", "args": [v], "wrt": "t"},
            "rhs": {"op": "faq", "args": [], "output_idx": ["k"],
                "ranges": {"k": {"from": "lev"}}, "expr": rate}})
    };
    let inverse = |level: Value| {
        json!({"op": "apply_operator", "args": [], "name": "inverse",
            "bindings": {"x": "a", "k": level}})
    };
    let below = json!({"op": "max", "args": [{"op": "-", "args": ["k", 1]}, 1]});
    let state = json!({"type": "unknown", "units": "1", "shape": ["lev"], "default": 0.7});
    let model = json!({
        "esm": "2.1.0",
        "metadata": {"name": "whole_in_groups"},
        "index_sets": {"lev": {"kind": "interval", "size": 3}},
        "models": {"M": {
            "operators": {"inverse": {"params": ["x", "k"],
                "body": {"op": "/", "args": [1.0, ix("x", "k")]}}},
            "variables": {"a": state, "own": state, "other": state,
                "tol": {"type": "parameter", "units": "1", "shape": ["lev"], "default": 1.0}},
            "equations": [
                d("a", json!({"op": "*", "args": [-0.1, ix("a", "k")]})),
                d("own", inverse(json!("k"))),
                d("other", inverse(below))
            ]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    std::fs::write(dir.join("model.esm"), model.to_string()).unwrap();
    let leaf = |name: &str| json!({"leaf": name, "alg": "ForwardEuler", "dt": "step"});
    let select = |name: &str| json!({"select": {"variables": format!("M.{name}")}});
    let mut config = json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "operators": {"a": select("a"), "own": select("own"), "other": select("other")},
        "step": {"dt": 0.5},
        "schedule": {"sequence": [
            leaf("a"),
            {"id": "levels", "group": ["lev"], "limits": [{"max": 0.25}],
             "subcycle": {"sequence": [leaf("own"), leaf("other")]}}
        ]}
    });
    if tolerance {
        let node = &mut config["schedule"]["sequence"][1];
        node["tolerance"] = json!({"reltol": 1e-3, "abstol": {"M.own": "M.tol", "M.other": 1.0}});
        for leaf in node["subcycle"]["sequence"].as_array_mut().unwrap() {
            leaf["alg"] = json!("ROS2");
            leaf["linsolve"] = json!("dense_lu");
            leaf["control"] = json!({"dt_scope": "global"});
        }
    }
    std::fs::write(dir.join("run.json"), config.to_string()).unwrap();
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .unwrap_or_else(|e| panic!("plan: {e}"))
        .write(&dir.join("plan"))
        .unwrap();
    let lp = load_plan::<f64>(&dir.join("plan")).unwrap();
    let passes = lp.passes.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("run spec: {e}"));
    if tolerance {
        spec.set_node_rounds(NodeRounds::Direct);
        spec.set_min_lockstep_lanes(2);
        spec.set_lanes(3);
        spec.set_threads(1);
    }
    profile::reset();
    profile::set_enabled(true);
    let done = spec.forward(&spec.u0(), &spec.problem.p);
    profile::set_enabled(false);
    done.unwrap_or_else(|e| panic!("forward: {e}"));

    // The record lists the one document, once, with EarthSciAST's refusal.
    let whole = passes.whole_in_groups();
    let [refused] = &whole[..] else {
        panic!("one document, once: {whole:?}")
    };
    assert_eq!(refused.document, "other.rhs");
    assert_eq!(refused.sets, ["lev"]);
    let why = &refused.reason;
    assert!(why.contains("off its own lane's cell"), "{why}");
    let summary = passes.summary();
    let listed = json!([{"document": "other.rhs", "sets": ["lev"], "reason": why}]);
    assert_eq!(summary.to_json()["whole_in_groups"], listed);
    assert_eq!(summary.to_string().matches(why.as_str()).count(), 1);

    let report = profile::report();
    let row = |name: &str| {
        let rows = report["documents"].as_array().unwrap().iter();
        let rows: Vec<&Value> = rows.filter(|r| r["document"] == name).collect();
        assert_eq!(rows.len(), 1, "{rows:?}");
        rows[0]
    };
    let count = if tolerance {
        // Six invocations take two pairs each. Each pair evaluates the
        // named tolerance once and shares three runs of two ROS2 stages.
        assert!(report["documents"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["document"] == "own.rhs" && r["at"] == "lanes" && r["served"] == 72));
        assert_eq!(row("M.tol.abstol")["evaluations"], 12);
        // Two more RHS evaluations per invocation estimate the first pair.
        72 + 2 * 6
    } else {
        let own = row("own.rhs");
        assert_eq!((&own["at"], own.get("reason")), (&json!("cells"), None));
        12
    };
    let other = row("other.rhs");
    assert_eq!(other["at"], "domain");
    assert_eq!(other["reason"], json!(why));
    assert_eq!(
        (&other["in_groups"], &other["evaluations"]),
        (&json!(count), &json!(count))
    );
    let table = profile::format_table(&report);
    assert!(
        table.contains(&format!("{count} inside groups: {why}")),
        "{table}"
    );
}
