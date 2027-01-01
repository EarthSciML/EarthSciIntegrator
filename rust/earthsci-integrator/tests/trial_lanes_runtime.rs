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
use earthsci_integrator::schedule::{direct_served, ForwardRun, NodeRounds, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::json;
use std::path::Path;
use std::sync::atomic::Ordering;

#[path = "common/trial_toy.rs"]
mod trial_toy;
use trial_toy::{config, toy};

// TEST_REFUSE_CELL affects every run in this process.
static RUN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const CELLS: usize = 7;

thread_local! {
    /// The widths of the calling thread's shared calls.
    static WIDTHS: std::cell::RefCell<std::collections::BTreeSet<usize>> =
        const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

fn record(width: usize, _: usize, _: usize) {
    WIDTHS.with_borrow_mut(|w| w.insert(width));
}

#[test]
fn every_number_of_places_gives_each_group_alone() {
    let _guard = RUN_LOCK.lock().unwrap();
    let model = toy(CELLS);
    // The same with a rate that depends on the length of the leaf's step.
    let mut stepped = model.clone();
    stepped["models"]["Box"]["variables"]["h"] =
        json!({"type": "parameter", "units": "s", "default": 1.0});
    let factors = &mut stepped["models"]["Box"]["equations"][2]["rhs"]["expr"]["args"];
    let scaled = json!({"op": "*", "args": [0.01, "h"]});
    let factor = json!({"op": "+", "args": [1, scaled]});
    factors.as_array_mut().unwrap().push(factor);
    let mut bounded = model.clone();
    let boxed = &mut bounded["models"]["Box"];
    boxed["variables"]["z"]["ub"] = json!("top");
    boxed["variables"]["top"] = json!({"type": "unknown", "shape": ["cell"]});
    let top = json!({"op": "+", "args": [1, {"op": "index", "args": ["x", "i"]}]});
    let top = json!({"op": "faq", "output_idx": ["i"], "args": [],
        "ranges": {"i": {"from": "cell"}}, "expr": top});
    let equations = boxed["equations"].as_array_mut().unwrap();
    equations.push(json!({"lhs": "top", "rhs": top}));
    let cases = [
        ("own", json!(true), json!(false), false, false),
        ("start", json!(true), json!(true), false, false),
        ("trial", json!("subcycle"), json!("trial"), false, false),
        ("lead", json!("subcycle"), json!("trial"), true, false),
        ("step", json!("subcycle"), json!("trial"), false, true),
        // A solve whose upper bound is an observed of the cell's state, which
        // its first evaluation reads; and with its invariant observeds, that
        // one and the residual's coefficient, evaluated once per invocation:
        // the first evaluation stays one call for all lanes.
        ("bounded", json!(true), json!(false), false, false),
        (
            "bounded_invariants",
            json!(true),
            json!(false),
            false,
            false,
        ),
        (
            "lead_bounded",
            json!("subcycle"),
            json!("trial"),
            true,
            false,
        ),
        (
            "lead_bounded_invariants",
            json!("subcycle"),
            json!("trial"),
            true,
            false,
        ),
    ];
    // The evaluations served to lanes on one thread, by case.
    let mut taken = std::collections::BTreeMap::new();
    for (name, chord, reuse, lead, bound) in cases {
        let model = match name {
            _ if name.contains("bounded") => &bounded,
            _ if bound => &stepped,
            _ => &model,
        };
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("trial_lanes")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
        let mut rc = config(chord, reuse, lead, bound);
        let invariants = name.ends_with("_invariants");
        rc["passes"] = json!({"solve_invariants": invariants});
        std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
        let out = dir.join("plan");
        plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&out))
            .unwrap_or_else(|e| panic!("{name}: plan: {e}"));
        let planned: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out.join("plan.json")).unwrap()).unwrap();
        let invariant = planned["operators"]["alg"].get("invariant");
        assert_eq!(invariant.is_some(), invariants, "{name}: {invariant:?}");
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
                if threads == 1 {
                    let n = after[0] - before[0];
                    taken.insert((name, format!("{rounds:?}"), places), n);
                }
                assert!(
                    // The first count is the calling thread's.
                    (threads > 1 || after[0] > before[0]) && after[1] > before[1],
                    "{what}: nothing was served to a batch: {before:?} {after:?}"
                );
            }
        }
        // Resumed from the checkpoint between its macro steps, the run ends in
        // the same state.
        spec.set_node_rounds(NodeRounds::Direct);
        spec.set_lanes(CELLS);
        spec.set_threads(1);
        let whole = spec
            .forward_with_history(&spec.u0(), &spec.problem.p)
            .unwrap();
        assert_eq!(whole.checkpoints.len(), 3, "{name}");
        let rest = spec
            .forward_from_with_history(&whole.checkpoints[1])
            .unwrap();
        let bits = |u: &[f64]| u.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let end = |r: &ForwardRun<f64>| bits(&r.checkpoints.last().unwrap().u);
        assert_eq!(end(&rest), end(&whole), "{name}: resumed");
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
    // Shared with the invariant values are the evaluations shared without
    // them, and those of the invariant observeds.
    for ((name, rounds, places), &with) in &taken {
        let Some(without) = name.strip_suffix("_invariants") else {
            continue;
        };
        let without = taken[&(without, rounds.clone(), *places)];
        assert!(
            with > without,
            "{name}, {rounds}, {places} places: {with} evaluations shared, {without} without invariants"
        );
    }
}

/// A run's error is the one of the first failing group in their order, with
/// why that group's own evaluation failed, also where a later group of the
/// batch failed earlier in time.
#[test]
fn the_first_groups_own_fault_is_reported() {
    let _guard = RUN_LOCK.lock().unwrap();
    let mut model = toy(CELLS);
    model["index_sets"]["class"] = json!({"kind": "interval", "size": 2});
    let b = &mut model["models"]["Box"];
    let cells = |third: f64, sixth: f64, other: f64| {
        let mut of = [other; CELLS];
        (of[2], of[5]) = (third, sixth);
        json!({"type": "parameter", "shape": ["cell"], "default": of.to_vec()})
    };
    // Cell 6 looks up the index 4 from its first stage on, and cell 3 the
    // index 3 once the time is past 2.
    b["variables"]["table"] =
        json!({"type": "parameter", "shape": ["class"], "default": [0.0, 1.0]});
    b["variables"]["selector"] = cells(3.0, 4.0, 1.0);
    b["variables"]["from"] = cells(2.0, 0.0, 0.0);
    let cell = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let rhs = &mut b["equations"][2]["rhs"]["expr"];
    let rate = rhs.take();
    *rhs = json!({"op": "+", "args": [rate, {"op": "index", "args": ["table",
        {"op": "floor", "args": [{"op": "ifelse", "args": [
            {"op": ">", "args": ["t", cell("from")]}, cell("selector"), 1
        ]}]}
    ]}]});
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("trial_lanes_fault");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let rc = config(json!(false), json!(false), false, false);
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap();
    // An operator keeps its first fault, so each run has its own.
    let failure = |rounds: NodeRounds, places: usize| {
        let lp = load_plan::<f64>(&dir.join("plan")).unwrap();
        let spec =
            RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        spec.set_min_lockstep_lanes(2);
        spec.set_node_rounds(rounds);
        spec.set_lanes(places);
        spec.set_threads(1);
        let r = spec.forward_with_history(&spec.u0(), &spec.problem.p);
        r.expect_err("the table lookup must fail").to_string()
    };
    let alone = failure(NodeRounds::Off, 1);
    assert!(alone.contains("index 3 out of range"), "{alone}");
    for places in [3, CELLS] {
        let lanes = failure(NodeRounds::Direct, places);
        assert!(lanes.contains("index 3 out of range"), "{places}: {lanes}");
        assert!(!lanes.contains("index 4"), "{places}: {lanes}");
    }
}
