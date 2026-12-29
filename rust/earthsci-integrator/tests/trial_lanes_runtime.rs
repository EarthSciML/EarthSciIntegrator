//! The direct driver of groups under `tolerance`
//! (spec/partitioning.md §3.5): on the toy of
//! spec/toy-problems.md §1.22 with seven cells of different rates, each of
//! which crosses its switch at its own time, every number of places, with
//! masked lanes and without, gives the run of each group alone, bit for
//! bit: its outputs, its tape and its counts of right-hand sides and of
//! Jacobians formed and reused. In one
//! case the leaf reads the length of its own step, so the lanes of its calls
//! differ in a parameter.

use earthsci_integrator::lanes::{
    GROUP_CALL_OBSERVER, LANES_DIFFERED, OWN_PARAMETER_LANES, ROUND_LANES_SERVED, TEST_REFUSE_CELL,
};
use earthsci_integrator::leaf::jacobian_reuse_stats;
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{direct_served, NodeRounds, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::Ordering;

const CELLS: usize = 7;

thread_local! {
    /// The widths of the calling thread's shared calls.
    static WIDTHS: std::cell::RefCell<std::collections::BTreeSet<usize>> =
        const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

fn record(width: usize, _: usize, _: usize) {
    WIDTHS.with_borrow_mut(|w| w.insert(width));
}

fn config(chord: Value, reuse: Value, lead: bool, bound: bool) -> Value {
    let mut leaf = json!({"id": "leaf", "leaf": "dyn", "alg": "ROS2", "dt": "step",
        "linsolve": "dense_lu", "control": {"dt_scope": "global"}});
    if bound {
        leaf["bind_dt"] = json!({"Box.h": "node"});
    }
    let solve = json!({"id": "solve", "solve": "alg", "unknowns": ["Box.z"], "method": {
        "newton": {"chord": chord}, "converged": {"residual": 1e-12}, "maxiter": 20}});
    let sequence = if lead { [solve, leaf] } else { [leaf, solve] };
    let mut node = json!({
        "id": "sub", "group": ["cell"], "subcycle": {"sequence": sequence},
        "limits": [{"max": 2.5}], "resolution": "none",
        "tolerance": {"reltol": 1e-3, "abstol": 1e-5, "locate": ["Box.poor"],
                      "hold": ["Box.poor"], "reuse_jacobian": reuse}
    });
    if lead {
        node["after"] = json!("solve");
    }
    json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {
            "dyn": {"select": {"variables": ["Box.x", "Box.s"], "locality": "pointwise"}},
            "alg": {"select": {"variables": ["Box.z"]}}
        },
        "time": {"start": 0, "end": 10},
        "step": {"dt": 5},
        "schedule": {"sequence": [node]}
    })
}

#[test]
fn every_number_of_places_gives_each_group_alone() {
    let toy =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys/kept_chord.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(toy).unwrap()).unwrap();
    model["index_sets"]["cell"]["size"] = json!(CELLS);
    let k: Vec<f64> = (0..CELLS).map(|i| 0.05 + 0.06 * i as f64).collect();
    model["models"]["Box"]["variables"]["k"]["default"] = json!(k);
    // The leaf reads the regime, which its trials hold: x' = -k x (1 + poor).
    let factors = &mut model["models"]["Box"]["equations"][2]["rhs"]["expr"]["args"];
    let poor = json!({"op": "index", "args": ["poor", "i"]});
    let factor = json!({"op": "+", "args": [1, poor]});
    factors.as_array_mut().unwrap().push(factor);
    // A cubic residual, c z + z^3 = 1, whose solves take different numbers of
    // iterations.
    let sum = &mut model["models"]["Box"]["equations"][4]["lhs"]["expr"]["args"][0];
    let z = json!({"op": "index", "args": ["z", "i"]});
    *sum = json!({"op": "+", "args": [sum.take(), {"op": "^", "args": [z, 3]}]});
    // The same with a rate that depends on the length of the leaf's step.
    let mut stepped = model.clone();
    stepped["models"]["Box"]["variables"]["h"] =
        json!({"type": "parameter", "units": "s", "default": 1.0});
    let factors = &mut stepped["models"]["Box"]["equations"][2]["rhs"]["expr"]["args"];
    let scaled = json!({"op": "*", "args": [0.01, "h"]});
    let factor = json!({"op": "+", "args": [1, scaled]});
    factors.as_array_mut().unwrap().push(factor);
    let cases = [
        ("own", json!(true), json!(false), false, false),
        ("start", json!(true), json!(true), false, false),
        ("trial", json!("subcycle"), json!("trial"), false, false),
        ("lead", json!("subcycle"), json!("trial"), true, false),
        ("step", json!("subcycle"), json!("trial"), false, true),
    ];
    for (name, chord, reuse, lead, bound) in cases {
        let model = if bound { &stepped } else { &model };
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("trial_lanes")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
        let rc = serde_json::to_vec(&config(chord, reuse, lead, bound)).unwrap();
        std::fs::write(dir.join("run.json"), rc).unwrap();
        let out = dir.join("plan");
        plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&out))
            .unwrap_or_else(|e| panic!("{name}: plan: {e}"));
        let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{name}: load: {e}"));
        let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
            .unwrap_or_else(|e| panic!("{name}: run spec: {e}"));
        spec.set_min_lockstep_lanes(2);
        let run = |rounds: NodeRounds, places: usize, threads: usize| {
            spec.set_node_rounds(rounds);
            spec.set_lanes(places);
            spec.set_threads(threads);
            let from = jacobian_reuse_stats();
            let r = spec
                .forward_with_history(&spec.u0(), &spec.problem.p)
                .unwrap_or_else(|e| panic!("{name}, {places} places: {e}"));
            let bits: Vec<Vec<u64>> = r
                .outputs
                .iter()
                .map(|(t, u)| std::iter::once(t).chain(u).map(|x| x.to_bits()).collect())
                .collect();
            let to = jacobian_reuse_stats();
            let jacobians = (to.0 - from.0, to.1 - from.1);
            (
                bits,
                format!("{:?}", r.tape.records),
                r.rhs_calls,
                jacobians,
            )
        };
        let served = || [direct_served(), ROUND_LANES_SERVED.load(Ordering::Relaxed)];
        let alone = run(NodeRounds::Off, 1, 1);
        for (places, threads) in [(3, 1), (CELLS, 1), (2, 2)] {
            for rounds in [NodeRounds::Direct, NodeRounds::DirectMasked] {
                let before = served();
                GROUP_CALL_OBSERVER.set(Some(record));
                let lanes = run(rounds, places, threads);
                GROUP_CALL_OBSERVER.set(None);
                let widths = WIDTHS.take();
                let what = format!("{name}, {rounds:?}, {places} places, {threads} threads");
                assert_eq!(lanes.0, alone.0, "{what}: outputs");
                assert_eq!(lanes.1, alone.1, "{what}: tape");
                assert_eq!(lanes.2, alone.2, "{what}: right-hand sides");
                assert_eq!(lanes.3, alone.3, "{what}: Jacobians formed and reused");
                // A masked call is as wide as its batch, of `places` groups or
                // the rest of them, when lanes have ended or stand
                // elsewhere.
                if threads == 1 && rounds == NodeRounds::DirectMasked {
                    let batches = (0..CELLS).step_by(places);
                    let batches = batches.map(|g| places.min(CELLS - g)).collect();
                    assert_eq!(widths, batches, "{what}: widths of the calls");
                } else if threads == 1 {
                    assert!(widths.len() > 1, "{what}: {widths:?}");
                }
                let after = served();
                assert!(
                    // The first count is the calling thread's.
                    (threads > 1 || after[0] > before[0]) && after[1] > before[1],
                    "{what}: nothing was served to a batch: {before:?} {after:?}"
                );
            }
        }
        // A call that fails where none of its lanes fails alone ends the run.
        if bound {
            // Debug builds count them.
            if cfg!(debug_assertions) {
                assert!(OWN_PARAMETER_LANES.load(Ordering::Relaxed) > 2, "{name}");
            }
            // They hold their lengths, in which alone they differ.
            assert_eq!(LANES_DIFFERED.load(Ordering::Relaxed), 0, "{name}");
            spec.set_node_rounds(NodeRounds::Direct);
            spec.set_lanes(CELLS);
            spec.set_threads(1);
            TEST_REFUSE_CELL.store(3, Ordering::Relaxed);
            let failed = spec.forward_with_history(&spec.u0(), &spec.problem.p);
            TEST_REFUSE_CELL.store(0, Ordering::Relaxed);
            let e = failed.expect_err("a refused call").to_string();
            assert!(e.contains("succeeded alone"), "{name}: {e}");
        }
    }
}
