//! The direct driver of groups under `tolerance` (spec/partitioning.md §3.5)
//! on more forms of the toy of `trial_lanes_runtime.rs`: both factorizations
//! with each way of keeping a trial's Jacobians, steps taken again with their
//! own Jacobian, and solves that freeze an observed. Every number of places,
//! masked or not, gives each group's run alone, bit for bit, with its counts.

use earthsci_integrator::leaf::{jacobian_reuse_stats, trial_factor_refusals, trial_factor_stats};
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{NodeRounds, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

#[path = "common/trial_toy.rs"]
mod trial_toy;
use trial_toy::{config, toy};

const CELLS: usize = 7;

/// Checks the run as lanes, and returns the plan.
fn lanes_as_alone(name: &str, model: &Value, rc: &Value) -> Value {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("trial_lanes_forms")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
    std::fs::write(dir.join("run.json"), serde_json::to_vec(rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{name}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{name}: load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.set_min_lockstep_lanes(2);
    let run = |rounds: NodeRounds, places: usize| {
        spec.set_node_rounds(rounds);
        spec.set_lanes(places);
        spec.set_threads(1);
        let (j, f, a) = (
            jacobian_reuse_stats(),
            trial_factor_stats(),
            trial_factor_refusals(),
        );
        let r = spec
            .forward_with_history(&spec.u0(), &spec.problem.p)
            .unwrap_or_else(|e| panic!("{name}, {rounds:?}, {places} places: {e}"));
        let bits: Vec<Vec<u64>> = (r.outputs.iter())
            .map(|(t, u)| std::iter::once(t).chain(u).map(|x| x.to_bits()).collect())
            .collect();
        let (j1, f1, a1) = (
            jacobian_reuse_stats(),
            trial_factor_stats(),
            trial_factor_refusals(),
        );
        let counts = [
            j1.0 - j.0,
            j1.1 - j.1,
            f1.0 - f.0,
            f1.1 - f.1,
            f1.2 - f.2,
            a1.0 - a.0,
            a1.1 - a.1,
        ];
        (bits, format!("{:?}", r.tape.records), r.rhs_calls, counts)
    };
    let alone = run(NodeRounds::Off, 1);
    for places in [3, CELLS] {
        for rounds in [NodeRounds::Direct, NodeRounds::DirectMasked] {
            let lanes = run(rounds, places);
            let what = format!("{name}, {rounds:?}, {places} places");
            assert_eq!(lanes.0, alone.0, "{what}: outputs");
            assert_eq!(lanes.1, alone.1, "{what}: tape");
            assert_eq!((lanes.2, lanes.3), (alone.2, alone.3), "{what}: counts");
        }
    }
    serde_json::from_slice(&std::fs::read(out.join("plan.json")).unwrap()).unwrap()
}

fn leaf_of(rc: &mut Value) -> &mut Value {
    (rc["schedule"]["sequence"][0]["subcycle"]["sequence"]
        .as_array_mut()
        .unwrap()
        .iter_mut())
    .find(|n| n["id"] == "leaf")
    .unwrap()
}

fn static_factors() {
    for (n, reuse) in [
        ("static_own", json!(false)),
        ("static_start", json!(true)),
        ("static_trial", json!("trial")),
    ] {
        let mut rc = config(json!("subcycle"), reuse, false, false);
        leaf_of(&mut rc)["linsolve"] = json!("static_block_lu");
        lanes_as_alone(n, &toy(CELLS), &rc);
    }
}

fn solve_invariants() {
    for (n, lead) in [("invariants", false), ("invariants_lead", true)] {
        let mut rc = config(json!("subcycle"), json!("trial"), lead, false);
        rc["passes"] = json!({"solve_invariants": true});
        lanes_as_alone(n, &toy(CELLS), &rc);
    }
}

fn retaken_steps() {
    // The trial start's Jacobian is 0 and the halves' rate 1e200 in every
    // other cell, whose first half is taken again with its own Jacobian.
    let mut model = toy(CELLS);
    let b = &mut model["models"]["Box"];
    b["variables"]["h"] = json!({"type": "parameter", "units": "s", "default": 1.0});
    b["variables"]["x"]["default"] = json!(2.0);
    let big: Vec<f64> = (0..CELLS)
        .map(|i| if i % 2 == 0 { 1e200 } else { 0.3 })
        .collect();
    b["variables"]["k"]["default"] = json!(big);
    let at = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let rate = json!({"op": "ifelse", "args": [{"op": ">", "args": ["h", 0.75e-4]}, 0, at("k")]});
    b["equations"][2]["rhs"]["expr"] =
        json!({"op": "*", "args": [-1, rate, {"op": "-", "args": [at("x"), 1]}]});
    for (n, lu) in [
        ("retaken", "dense_lu"),
        ("retaken_static", "static_block_lu"),
    ] {
        let mut rc = config(json!("subcycle"), json!("trial"), false, true);
        leaf_of(&mut rc)["linsolve"] = json!(lu);
        leaf_of(&mut rc)["bind_dt"] = json!({"Box.h": "leaf"});
        rc["schedule"]["sequence"][0]["tolerance"]["first_step"] = json!(1e-4);
        rc["schedule"]["sequence"][0]["tolerance"]
            .as_object_mut()
            .unwrap()
            .remove("locate");
        rc["schedule"]["sequence"][0]["tolerance"]
            .as_object_mut()
            .unwrap()
            .remove("hold");
        let before = trial_factor_refusals().1;
        lanes_as_alone(n, &model, &rc);
        assert!(
            trial_factor_refusals().1 > before,
            "{n}: no step was taken again"
        );
    }
}

/// The observeds a solve freezes, which its first shared evaluation gives,
/// read an invariant observed of the solve (spec/plan.md §6.13).
fn a_solves_first_evaluation_reads_its_invariant_observeds() {
    let mut model = toy(CELLS);
    let b = &mut model["models"]["Box"];
    let at = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let faq = |e: Value| json!({"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}}, "expr": e});
    b["variables"]["w"] = json!({"type": "unknown", "shape": ["cell"]});
    let w = json!({"op": "+", "args": [at("c"), {"op": "^", "args": [at("z"), 2]}]});
    let eqs = b["equations"].as_array_mut().unwrap();
    eqs[4]["lhs"] = faq(json!({"op": "-", "args": [{"op": "*", "args": [at("w"), at("z")]}, 1]}));
    eqs.push(json!({"lhs": "w", "rhs": faq(w)}));
    for (n, on) in [("frozen_without", false), ("frozen_with", true)] {
        let mut rc = config(json!(false), json!("trial"), false, false);
        rc["passes"] = json!({"solve_invariants": on});
        for node in rc["schedule"]["sequence"][0]["subcycle"]["sequence"]
            .as_array_mut()
            .unwrap()
        {
            if node["id"] == "solve" {
                node["method"] = json!({"picard": {"freeze": ["Box.w"]}, "converged": {"residual": 1e-12}, "maxiter": 200});
            }
        }
        let plan = lanes_as_alone(n, &model, &rc);
        let invariant = plan["operators"]["alg"].get("invariant");
        assert_eq!(invariant.is_some(), on, "{n}: {invariant:?}");
    }
}

/// One test, because the counts compared are the process's.
#[test]
fn every_form_gives_each_group_alone() {
    static_factors();
    solve_invariants();
    retaken_steps();
    a_solves_first_evaluation_reads_its_invariant_observeds();
}
