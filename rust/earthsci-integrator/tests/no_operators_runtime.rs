//! A model with no operator (D226): its schedule is the empty `sequence`
//! (spec/run-config.md §4.1, §4.7), and its plan's state document gives the
//! layout, initial state and parameters (spec/plan.md §6.11). The run
//! records its outputs, every state keeps its initial value, a model with no
//! state has the empty state vector, and the gradient is that of the
//! functional of the constant state.

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::numeric::{Dofs, Program};
use earthsci_integrator_planner::{plan, Options, Planned};
use std::path::{Path, PathBuf};

const FIXTURES: &str = "../../tests/conformance/plans/fixtures";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURES)
        .join(name)
}

/// Plans `fixture/case` and writes the plan to a directory of its own,
/// named by `test` too, since tests run in parallel.
fn planned(test: &str, name: &str, case: &str) -> (Planned, PathBuf) {
    let p = plan(
        &fixture(name).join(format!("{case}.run.json")),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap();
    let dir =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("no_operators_{test}_{name}_{case}"));
    p.write(&dir).unwrap();
    (p, dir)
}

const OUTPUTS: [f64; 3] = [0.25, 0.5, 0.75];

#[test]
fn constant_states_keep_their_initial_values() {
    for case in ["auto", "empty"] {
        let (p, dir) = planned("constant", "no_operators", case);
        assert!(p.operators.is_empty(), "{case}");
        assert_eq!(p.resolved_schedule["sequence"], serde_json::json!([]));
        let lp = load_plan::<f64>(&dir).unwrap();
        let dofs = lp.state_dofs.clone();
        let (x, y) = (dofs["M.x"][0], dofs["M.y"][0]);
        assert_eq!(lp.problem.n, 2, "{case}");
        let spec =
            RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, Some(&OUTPUTS)).unwrap();
        let u0 = spec.u0();
        // `x` from its default, `y` from its `ic` equation, 2 k.
        assert_eq!((u0[x], u0[y]), (2.0, 3.0), "{case}");
        let pv = spec.problem.p.clone();
        let run = spec.forward_with_history(&u0, &pv).unwrap();
        let times: Vec<f64> = run.outputs.iter().map(|(t, _)| *t).collect();
        assert_eq!(times, [0.0, 0.25, 0.5, 0.75], "{case}");
        for (_, u) in &run.outputs {
            assert_eq!(u, &u0, "{case}");
        }
        let replayed = spec.replay(&u0, &pv, &run.tape).unwrap();
        assert_eq!(replayed.outputs, run.outputs, "{case}");
        if case == "empty" {
            // J = M.x at t_f: dJ/du0 picks out x, and no parameter moves it.
            // The plan does not carry the functional: the run config gives it.
            let plan_json: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap())
                    .unwrap();
            let rc_json: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(fixture("no_operators").join("empty.run.json")).unwrap(),
            )
            .unwrap();
            let rc = RunConfig::from_value(&serde_json::json!({
                "esm_integrator": "0.1.0", "model": "model.esm",
                "schedule": plan_json["schedule"], "step": plan_json["step"],
                "adjoint": rc_json["adjoint"],
            }))
            .unwrap();
            let lp = load_plan::<f64>(&dir).unwrap();
            let spec = RunSpec::with_problem(lp.problem, &rc, lp.tspan, None).unwrap();
            let run = spec.forward(&u0, &pv).unwrap();
            let g = spec.gradient(&run, &pv).unwrap();
            assert_eq!(g.functional, 2.0);
            assert_eq!(g.u0[x], 1.0);
            assert_eq!(g.u0[y], 0.0);
            // Zero for the parameters of wrt, NaN outside it (spec/adjoint.md §6.1).
            for (&v, &w) in g.p.iter().zip(&spec.wrt_p) {
                assert!(if w { v == 0.0 } else { v.is_nan() }, "{:?}", g.p);
            }
        }
    }
}

#[test]
fn a_model_with_no_state_runs_over_the_empty_state() {
    let (p, dir) = planned("empty", "no_states", "auto");
    assert!(p.operators.is_empty());
    let lp = load_plan::<f64>(&dir).unwrap();
    assert_eq!(lp.problem.n, 0);
    assert!(lp.state_dofs.is_empty());
    let defaults = serde_json::json!({"S.a": 3.0});
    assert!(lp
        .initial
        .as_ref()
        .unwrap()
        .with_defaults(defaults.as_object().unwrap())
        .unwrap()
        .is_empty());
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, Some(&[0.5])).unwrap();
    let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    let times: Vec<f64> = run.outputs.iter().map(|(t, _)| *t).collect();
    assert_eq!(times, [0.0, 0.5]);
    assert!(run.outputs.iter().all(|(_, u)| u.is_empty()));
}

/// The observeds of such a model are read through the observed document
/// (spec/operator-interface.md §8.5) over the plan's layout, the empty one
/// for a model with no state.
#[test]
fn observeds_of_a_model_with_no_operator() {
    let model = |name: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(fixture(name).join("model.esm")).unwrap())
            .unwrap()
    };
    let (p, _) = planned("observeds", "no_states", "auto");
    let dofs = Dofs::new(&p.model);
    assert_eq!(dofs.n, 0);
    let prog = Program::with_observed(&model("no_states"), (0.0, 1.0), &dofs).unwrap();
    let obs = prog
        .observed(&[], prog.default_parameters(), 0.5, None)
        .unwrap();
    assert_eq!(obs["S.b"], vec![4.5]);

    let (p, _) = planned("observeds", "no_operators", "auto");
    let dofs = Dofs::new(&p.model);
    let prog = Program::with_observed(&model("no_operators"), (0.0, 1.0), &dofs).unwrap();
    let names = dofs.element_names();
    let u: Vec<f64> = names
        .iter()
        .map(|n| if n == "M.x" { 2.0 } else { 3.0 })
        .collect();
    let obs = prog
        .observed(&u, prog.default_parameters(), 0.0, None)
        .unwrap();
    assert_eq!(obs["M.z"], vec![9.0]);
}
