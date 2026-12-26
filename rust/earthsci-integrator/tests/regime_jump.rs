//! A located switch whose map jumps the state (spec/methods.md §18.6,
//! D215) on toy_regime_jump (spec/toy-problems.md §1.20): where `poor`
//! switches, the map after the leaf sets `z` to 0, and in the trial's held
//! regime with `z` at 0 the state moves back across the switch. A trial or
//! location iterate whose midpoint lies past the switch so ends in the
//! regime it started in; it counts as crossed all the same, so the outcome
//! is the exact one whatever the trial sizes. The event trial ends at the
//! switch, where its single substep and its two halves fall on either side
//! of it and their difference is the jump of `z`. Error is tested just
//! before the switch, so each cell's switch is located once. The located
//! switches are counted by the process (`locate_stats`), so this file
//! holds one test.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{
    locate_stats, located_margins, located_reused, ForwardRun, RunSpec,
};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

const K: [f64; 2] = [1.0e-3, 1.3e-3];
const XC: f64 = 0.99;
const T: f64 = 20.0;

/// spec/toy-problems.md §1.20's run config, with the subcycle's `limits`
/// and `reltol`.
fn config(max: f64, reltol: f64) -> Value {
    json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {
            "dyn": {"select": {"variables": ["Box.x", "Box.z"]}},
            "expel": {"map": {"Box.z": "Box.z_kept"}}
        },
        "step": {"dt": 4},
        "schedule": {"sequence": [{
            "id": "trials",
            "subcycle": {"sequence": [
                {"leaf": "dyn", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
                 "control": {"dt_scope": "global"}},
                {"map": "expel"}
            ]},
            "group": ["cell"],
            "limits": [{"max": max}],
            "resolution": "none",
            "tolerance": {"reltol": reltol, "abstol": 1e-8, "hold": ["Box.poor"], "locate": ["Box.poor"]}
        }]}
    })
}

fn fixture(model: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/toys")
        .join(model);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn run(test: &str, rc: &Value, model: &str) -> (ForwardRun<f64>, RunSpec<f64>) {
    run_model(test, rc, &fixture(model))
}

fn run_model(test: &str, rc: &Value, model: &Value) -> (ForwardRun<f64>, RunSpec<f64>) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("regime_jump")
        .join(test);
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
    std::fs::write(src.join("run.json"), serde_json::to_vec(rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&src.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{test}: plan: {e}"));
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
fn a_map_that_jumps_at_the_switch() {
    // The switch at t* = ln(1/xc)/k: 10.05 and 7.73. With each `max` the
    // trials before it are `max` long (their error is far within the
    // tolerance), so t* falls in the first half of a trial for some and in
    // the second for others.
    let mut first: Option<Vec<f64>> = None;
    let mut bad = Vec::new();
    for (i, &max) in [0.5, 0.45, 0.37, 0.3, 0.23, 0.17].iter().enumerate() {
        for reltol in [1e-3f64, 1e-4] {
            let test = format!("max{i}_rel{}", -reltol.log10().round() as i32);
            let (l0, _, _) = locate_stats();
            let (out, spec) = run(&test, &config(max, reltol), "regime_jump.esm");
            let (l1, _, _) = locate_stats();
            let x = last(&out, &spec, "Box.x");
            let z = last(&out, &spec, "Box.z");
            for (c, (&xi, &k)) in x.iter().zip(&K).enumerate() {
                let ts = (1.0 / XC).ln() / k;
                let exact = XC * (-k * (T - ts) / 2.0).exp();
                // In the regime poor = 0 with z = 0, x grows. The event
                // trial passes the switch by up to 2 reltol of the trial
                // that crossed (D312, D303), at a rate off by 3/2 k x.
                if (xi - exact).abs() > 3.0 * reltol * max * k {
                    bad.push(format!("{test}: cell {c}: x {xi} vs {exact}"));
                }
            }
            if z != [0.0, 0.0] {
                bad.push(format!("{test}: z {z:?}"));
            }
            if l1 - l0 != 2 {
                bad.push(format!(
                    "{test}: {} located switches for two cells",
                    l1 - l0
                ));
            }
            // The outcome does not depend on the trial sizes beyond that.
            match &first {
                None => first = Some(x),
                Some(x0) => {
                    for ((a, b), k) in x.iter().zip(x0).zip(&K) {
                        if (a - b).abs() > 3.0 * (reltol * max + 1e-3 * 0.5) * k {
                            bad.push(format!("{test}: x {a} vs the first case's {b}"));
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));

    let first_x = first.unwrap();
    let mut rc = config(0.5, 1e-3);
    rc["schedule"]["sequence"][0]["tolerance"]["reuse_jacobian"] = json!(true);
    let (formed_before, reused_before) = earthsci_integrator::leaf::jacobian_reuse_stats();
    let factored_before = earthsci_integrator_solvers::counters::factorizations();
    let (located_before, _, _) = locate_stats();
    let (out, spec) = run("jacobian_reuse", &rc, "regime_jump.esm");
    let (formed_start, reused_after) = earthsci_integrator::leaf::jacobian_reuse_stats();
    let factored_start = earthsci_integrator_solvers::counters::factorizations() - factored_before;
    let formed_start = formed_start - formed_before;
    assert!(reused_after > reused_before, "expected cached Jacobians");
    assert_eq!(locate_stats().0 - located_before, 2);
    assert_eq!(last(&out, &spec, "Box.x"), first_x);
    assert_eq!(last(&out, &spec, "Box.z"), [0.0, 0.0]);

    // D273: every step of a trial uses its start's Jacobian, and the second
    // half of a trial or of a location iterate takes the first half's
    // factors. The leaf takes one step per run, so a trial factors once for
    // its whole substep and once for its halves, an iterate once: every
    // second half takes a factorization and forms none. The leaf's
    // Jacobian is constant, so only the first half's step size in the
    // second half's W moves the result.
    rc["schedule"]["sequence"][0]["tolerance"]["reuse_jacobian"] = json!("trial");
    let (formed_before, _) = earthsci_integrator::leaf::jacobian_reuse_stats();
    let factored_before = earthsci_integrator_solvers::counters::factorizations();
    let (first_before, taken_before, own_before) = earthsci_integrator::leaf::trial_factor_stats();
    let (located_before, _, iterates_before) = locate_stats();
    let (out, spec) = run("jacobian_trial", &rc, "regime_jump.esm");
    let (formed_trial, _) = earthsci_integrator::leaf::jacobian_reuse_stats();
    let factored_trial = earthsci_integrator_solvers::counters::factorizations() - factored_before;
    let formed_trial = formed_trial - formed_before;
    let (first, taken, own) = earthsci_integrator::leaf::trial_factor_stats();
    let (first, taken, own) = (first - first_before, taken - taken_before, own - own_before);
    let (located, _, iterates) = locate_stats();
    assert_eq!(located - located_before, 2);
    assert!(
        formed_trial < formed_start && factored_trial < factored_start,
        "trial: {formed_trial} Jacobians and {factored_trial} factorizations; start point: {formed_start} and {factored_start}"
    );
    assert_eq!(
        (taken, own),
        (first, 0),
        "pairs' factors: first runs {first}, taken {taken}, second runs' own {own}"
    );
    assert!(
        first >= iterates - iterates_before,
        "{first} pairs, {} iterates",
        iterates - iterates_before
    );
    for (a, b) in last(&out, &spec, "Box.x").iter().zip(&first_x) {
        assert!((a - b).abs() <= 1e-12, "trial: x {a} vs {b}");
    }
    assert_eq!(last(&out, &spec, "Box.z"), [0.0, 0.0]);

    event_error_is_controlled_after_a_cancelling_trial();
    whole_substep_past_the_switch_at_the_pre_switch_check();
    quarter_probe_keeps_the_trial_jacobian();
    an_amount_at_its_limit_after_a_switch();
}

/// D223: with Forward Euler, which decays faster than the solution, the
/// single substep of the check before the switch reaches the switch ahead
/// of the two halves the location followed, and the map after the leaf
/// takes the new regime there: its difference from the halves is the jump
/// of `z`, not an error of the smooth piece. Each cell's switch is still
/// located once, and the outcome is the solution to the tolerance.
fn whole_substep_past_the_switch_at_the_pre_switch_check() {
    for (i, &max) in [0.5, 0.37, 0.23].iter().enumerate() {
        let mut rc = config(max, 1e-4);
        rc["schedule"]["sequence"][0]["subcycle"]["sequence"][0] =
            json!({"leaf": "dyn", "alg": "ForwardEuler", "dt": "step"});
        let test = format!("forward_euler_{i}");
        let (l0, _, _) = locate_stats();
        let (out, spec) = run(&test, &rc, "regime_jump.esm");
        let (l1, _, _) = locate_stats();
        assert_eq!(l1 - l0, 2, "{test}: located switches for two cells");
        assert_eq!(last(&out, &spec, "Box.z"), [0.0, 0.0], "{test}");
        for (c, (&xi, &k)) in last(&out, &spec, "Box.x").iter().zip(&K).enumerate() {
            let ts = (1.0 / XC).ln() / k;
            let exact = XC * (-k * (T - ts) / 2.0).exp();
            assert!(
                (xi - exact).abs() < 1e-5,
                "{test}: cell {c}: x {xi} vs {exact}"
            );
        }
    }
}

fn quarter_probe_keeps_the_trial_jacobian() {
    use earthsci_integrator::leaf::{jacobian_reuse_stats, trial_factor_stats};
    use earthsci_integrator::tape::TapeRecord;
    use earthsci_integrator_solvers::counters::factorizations;

    let mut model = fixture("regime_jump.esm");
    let bx = &mut model["models"]["Box"];
    bx["variables"]["h"] = json!({"type": "parameter", "default": 0.0});
    // Multiply the decay rate by 1 + h so the coarse probe crosses first
    // and its Jacobian differs from the one a quarter would form.
    bx["equations"][2]["rhs"]["expr"]["args"][0] = json!({"op": "-", "args": [-1, "h"]});
    let mut rc = config(0.5, 1e-3);
    rc["schedule"]["sequence"][0]["subcycle"]["sequence"][0]["bind_dt"] = json!({"Box.h": "leaf"});
    rc["schedule"]["sequence"][0]["tolerance"]["reuse_jacobian"] = json!("trial");
    let (formed, reused) = jacobian_reuse_stats();
    let (located, _, iterates) = locate_stats();
    let jumps = located_margins();
    let again = located_reused();
    let (first, taken, own) = trial_factor_stats();
    let factored = factorizations();
    let (out, spec) = run_model("trial_quarter_probe", &rc, &model);
    let factored = factorizations() - factored;
    let located = locate_stats().0 - located;
    let iterates = locate_stats().2 - iterates + located_margins() - jumps;
    let again = located_reused() - again;
    // One per cell: without the probe the jump rejects trial after trial
    // and 71 are located.
    assert_eq!(located, 2);
    let substeps: usize = out
        .tape
        .records
        .iter()
        .filter_map(|record| match record {
            TapeRecord::Subcycle {
                groups: Some(groups),
                ..
            } => Some(groups.iter().sum::<usize>()),
            _ => None,
        })
        .sum();
    assert_eq!(last(&out, &spec, "Box.z"), [0.0, 0.0]);
    // Every trial and every location iterate is a pair of halves, whose
    // second half takes the first's factors. A location takes one more
    // pair, just past the switch, where its event trial ends (D303); it is
    // counted apart from the iterates. The probe before a switch and the
    // event trial take the halves of two of those runs and make none.
    assert_eq!(again, 2 * located);
    // Every trial but the one that crosses a located switch also takes the
    // whole substep. What is left is the two probes' eight quarters: each
    // factors its own matrix, and each uses the Jacobian its accepted pair
    // formed.
    let after = trial_factor_stats();
    let pairs = after.0 - first;
    assert_eq!((after.1 - taken, after.2 - own), (pairs, 0));
    let wholes = pairs + again - iterates - located;
    assert_eq!(factored, pairs + wholes + 8);
    let steps = 2 * pairs + wholes + 8;
    assert_eq!(
        jacobian_reuse_stats().1 - reused,
        steps - substeps as u64 / 2
    );
    assert_eq!(2 * (jacobian_reuse_stats().0 - formed), substeps as u64);
}

fn event_error_is_controlled_after_a_cancelling_trial() {
    let mut rc = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {"dyn": {"select": {"variables": ["Box.x", "Box.z"]}}},
        "step": {"dt": 1},
        "schedule": {"subcycle": {"leaf": "dyn", "alg": "ForwardEuler", "dt": "step"},
            "tolerance": {"reltol": 1e-7, "abstol": 1e-7, "error_outputs": true,
                "hold": ["Box.before"], "locate": ["Box.before"]}}
    });
    let (out, spec) = run("cancelled_error", &rc, "regime_event_error.esm");
    // The first trial spans [0, 1], where both estimates are zero. An
    // unchecked event trial would give z = 3/256 instead of 1/64.
    let z = last(&out, &spec, "Box.z")[0];
    assert!((z - 1.0 / 64.0).abs() < 5e-4, "z = {z}");

    // With x' = 1 - g(t), the coarse probe crosses ahead of its halves.
    // There is no map jump. The passing first trial still cancels the
    // error of z, which is about 0.0037 on the unchecked event pair.
    let (out, spec) = run("smooth_error", &rc, "regime_event_smooth_error.esm");
    let exact = 0.015594615780424856;
    let z = last(&out, &spec, "Box.z")[0];
    assert!((z - exact).abs() < 5e-4, "z = {z}");

    // The leading solve has no solution at the initial coarse probe's
    // endpoint. Passing probes need no such solve, and a failed diagnostic
    // on a rejected probe must leave the retry free to proceed.
    rc["operators"]["dyn"] = json!({"select": {"terms": ["Box"]}});
    rc["operators"]["alg"] = json!({"select": {"terms": ["Box.residual[1]"]}});
    rc["schedule"]["subcycle"] = json!({"sequence": [
        {"id": "q_solve", "solve": "alg", "unknowns": ["Box.q"],
         "method": {"newton": {}, "converged": {"residual": 1e-12}, "maxiter": 8}},
        {"leaf": "dyn", "alg": "ForwardEuler", "dt": "step"}
    ]});
    rc["schedule"]["after"] = json!("q_solve");
    rc["schedule"]["limits"] = json!([{"max": 1}]);
    let (out, spec) = run("tight_probe_solve", &rc, "regime_event_probe_solve.esm");
    let z = last(&out, &spec, "Box.z")[0];
    assert!((z - exact).abs() < 5e-4, "z = {z}");
    rc["schedule"]["tolerance"]["abstol"] = json!(0.1);
    let (out, spec) = run("loose_probe_solve", &rc, "regime_event_probe_solve.esm");
    let z = last(&out, &spec, "Box.z")[0];
    assert!((z - 0.011895671726826151).abs() < 1e-8, "z = {z}");
}

/// D303: the event trial ends a margin past the switch, where rounding no
/// longer decides which regimes have switched. In `regime_used_up` the
/// amount rises above its threshold by 5e-13 after the switch, which points
/// tried while `late` is located would show as a switch back. In
/// `regime_two_tests` a second test of the same limit switches 1e-12 after
/// the first, and between them `on` is 1; held from there, it lets `s` fall
/// for the whole next trial.
fn an_amount_at_its_limit_after_a_switch() {
    let end = |test: &str, model: &str, states: Value, flags: Value, reltol: f64| {
        let rc = json!({
            "esm_integrator": "0.1.0",
            "model": "model.esm",
            "operators": {"dyn": {"select": {"variables": states}}},
            "step": {"dt": 0.1},
            "schedule": {"id": "trials",
                "subcycle": {"leaf": "dyn", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu"},
                "limits": [{"max": 0.05}],
                "tolerance": {"reltol": reltol, "abstol": 1e-8, "hold": flags, "locate": flags}}
        });
        let (l0, _, _) = locate_stats();
        let (out, spec) = run(test, &rc, model);
        let located = locate_stats().0 - l0;
        let (s, r) = (last(&out, &spec, "Box.s")[0], last(&out, &spec, "Box.r")[0]);
        (s, r, located)
    };
    let (s, r, located) = end(
        "used_up",
        "regime_used_up.esm",
        json!(["Box.s", "Box.z", "Box.q", "Box.r"]),
        json!(["Box.on", "Box.late"]),
        1e-6,
    );
    let exact = 0.01 + 0.01 * (1e-5 * 0.08 - 0.08 * 0.08 / 2.0);
    assert!(
        (s - exact).abs() < 2e-8 && (r - 0.04).abs() < 1e-7 && located == 2,
        "used_up: s = {s} vs {exact}, r = {r}, {located} located switches"
    );
    let (s, r, located) = end(
        "two_tests",
        "regime_two_tests.esm",
        json!(["Box.s", "Box.r"]),
        json!(["Box.dry", "Box.on"]),
        1e-6,
    );
    assert!(
        (s - 0.01).abs() < 1.1e-8 && (r - 0.08).abs() < 1.1e-7 && located == 1,
        "two_tests: s = {s} vs 0.01, r = {r}, {located} located switches"
    );

    // The first midpoint catches the pulse, but the margin misses it: a
    // `reltol` below the location share brackets the switch more closely
    // (D312) than the margin passes it.
    // At hi the pulse is on, and its immediate reversal is held for the
    // next 0.05 trial. Advancing past it would give r = 0.
    let (_, r, located) = end(
        "pulse",
        "regime_pulse.esm",
        json!(["Box.s", "Box.r"]),
        json!(["Box.on"]),
        1e-14,
    );
    assert!(
        (r - 0.05).abs() < 1e-12 && located == 1,
        "r = {r}, {located} switches"
    );
}
