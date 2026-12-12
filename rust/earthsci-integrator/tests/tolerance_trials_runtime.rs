//! A grouped subcycle's step-doubling trials (spec/methods.md §18.3) on
//! toy_regime_switch (spec/toy-problems.md §1.18): `tolerance.hold` holds
//! an observed over each trial (D209), the controller takes the child's
//! order (D210), and the first pair is estimated from the child's leaves
//! (D211).

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options, PlanError};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_regime_switch")
}

fn scratch(parts: &[&str]) -> PathBuf {
    let mut d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("tolerance_trials_runtime");
    for p in parts {
        d = d.join(p);
    }
    d
}

fn inputs(case: &str) -> (Value, Value) {
    let rc: Value =
        serde_json::from_slice(&std::fs::read(fixture().join(format!("{case}.run.json"))).unwrap())
            .unwrap();
    let model = serde_json::from_slice(
        &std::fs::read(fixture().join(rc["model"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    (rc, model)
}

fn write_inputs(dir: &Path, mut rc: Value, model: &Value) -> PathBuf {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    rc["model"] = json!("model.esm");
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
    let path = dir.join("run.json");
    std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
    path
}

fn run(rc: &Path, dir: &Path, threads: usize) -> (ForwardRun<f64>, RunSpec<f64>, Value) {
    let _ = std::fs::remove_dir_all(dir);
    plan(rc, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir))
        .unwrap_or_else(|e| panic!("{}: plan: {e}", rc.display()));
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("{}: load: {e}", dir.display()));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{}: run spec: {e}", dir.display()));
    spec.set_threads(threads);
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{}: forward: {e}", dir.display()));
    (out, spec, plan_json)
}

fn run_case(test: &str, rc: Value, model: &Value) -> (ForwardRun<f64>, RunSpec<f64>, Value) {
    let dir = scratch(&[test]);
    let path = write_inputs(&dir.join("src"), rc, model);
    run(&path, &dir.join("plan"), 1)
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

fn counts(run: &ForwardRun<f64>) -> Vec<Vec<usize>> {
    run.tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Subcycle { groups, .. } => groups.clone(),
            _ => None,
        })
        .collect()
}

/// The plan carries `tolerance.hold`, and the leaf's operator holds the
/// regime as a held input (D209).
#[test]
fn hold_is_planned_as_a_held_input() {
    let (rc, model) = inputs("hold");
    let (_, _, p) = run_case("planned", rc, &model);
    let sub = &p["schedule"]["sequence"][0];
    assert_eq!(sub["tolerance"]["hold"], json!(["Box.on"]), "{sub}");
    assert_eq!(p["operators"]["dyn"]["held"], json!(["Box.on"]));
}

/// A hold entry that is not an observed, or that no leaf of the child
/// reads, is refused at the entry (rule 23).
#[test]
fn hold_entries_are_checked() {
    for (name, test) in [("Box.x", "not_observed"), ("Box.nobody", "unread")] {
        let (mut rc, mut model) = inputs("hold");
        if name == "Box.nobody" {
            let bx = &mut model["models"]["Box"];
            bx["variables"]["nobody"] = json!({"type": "unknown", "shape": ["cell"]});
            bx["equations"].as_array_mut().unwrap().push(json!({
                "lhs": "nobody",
                "rhs": {"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}},
                        "expr": {"op": "*", "args": [2, {"op": "index", "args": ["x", "i"]}]}}
            }));
        }
        rc["schedule"]["sequence"][0]["tolerance"]["hold"] = json!(["Box.on", name]);
        let dir = scratch(&["refusal", test]);
        let path = write_inputs(&dir, rc, &model);
        let result = plan(&path, &Options::default(), &AstDiffBands);
        let Err(PlanError::Refused(err)) = result else {
            panic!("{test}: expected a refusal, got {:?}", result.err());
        };
        assert_eq!(err.code, "subcycle_hold_invalid", "{test}: {}", err.message);
        assert_eq!(
            err.pointer, "/schedule/sequence/0/tolerance/hold/1",
            "{test}"
        );
    }
}

/// With the regime held over each trial, both halves of a trial and its
/// whole substep see the same right-hand side, so a trial that crosses the
/// switch is not rejected for it: fewer substeps and right-hand-side calls
/// than without the hold, and x off the exact (5, 7) by at most one
/// substep's change of slope (the limit 0.5 times r = 3).
#[test]
fn held_regime_steps_across_the_switch() {
    let (rc, model) = inputs("hold");
    let (held, spec, _) = run_case("held", rc, &model);
    let (rc, model) = inputs("nohold");
    let (free, fspec, _) = run_case("free", rc, &model);
    let n = |c: &[Vec<usize>]| c.iter().flatten().sum::<usize>();
    let (nh, nf) = (n(&counts(&held)), n(&counts(&free)));
    assert!(nh < nf, "held {nh} substeps, free {nf}");
    assert!(held.rhs_calls < free.rhs_calls);
    for (x, exact) in last(&held, &spec, "Box.x").into_iter().zip([5.0, 7.0]) {
        assert!((x - exact).abs() <= 1.5, "x {x} vs {exact}");
    }
    for (x, exact) in last(&free, &fspec, "Box.x").into_iter().zip([5.0, 7.0]) {
        assert!((x - exact).abs() <= 1e-2, "free x {x} vs {exact}");
    }
    // y is untouched by the hold: e^{-2k} within the local tolerance's
    // accumulation over the substeps.
    for (y, k) in last(&held, &spec, "Box.y").into_iter().zip([2.0f64, 50.0]) {
        let exact = (-2.0 * k).exp();
        assert!((y - exact).abs() <= 1e-2 * exact + 1e-7, "y {y} vs {exact}");
    }
}

/// The held run on several threads gives the run on one, bit for bit.
#[test]
fn held_trials_on_threads_match_one_thread() {
    let (rc, model) = inputs("hold");
    let dir = scratch(&["threads"]);
    let path = write_inputs(&dir.join("src"), rc, &model);
    let (one, _, _) = run(&path, &dir.join("one"), 1);
    let (many, _, _) = run(&path, &dir.join("many"), 2);
    for ((ta, ua), (tb, ub)) in one.outputs.iter().zip(&many.outputs) {
        assert_eq!(ta.to_bits(), tb.to_bits());
        assert!(ua.iter().zip(ub).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert_eq!(one.rhs_calls, many.rhs_calls);
}

/// D210: the controller takes the child's order. Under a tight reltol the
/// ROS2 child (order 2) is more accurate on y in far fewer substeps than
/// the BackwardEuler one (order 1).
#[test]
fn order_two_child_takes_fewer_substeps() {
    let (mut n, mut e) = (Vec::new(), Vec::new());
    for alg in ["ROS2", "BackwardEuler"] {
        let (mut rc, model) = inputs("hold");
        let leaf = &mut rc["schedule"]["sequence"][0]["subcycle"]["sequence"][0];
        leaf["alg"] = json!(alg);
        if alg == "BackwardEuler" {
            leaf["implicit_solve"] = json!("linearized");
        }
        rc["schedule"]["sequence"][0]["tolerance"]["reltol"] = json!(1e-6);
        let (out, spec, _) = run_case(&format!("order_{alg}"), rc, &model);
        let y = last(&out, &spec, "Box.y")[0];
        e.push((y - (-4.0f64).exp()).abs() / (-4.0f64).exp());
        n.push(counts(&out).iter().map(|c| c[0]).sum::<usize>());
    }
    // The order-1 child's local errors, each within the tolerance, add up
    // to a global error near the square root of reltol.
    assert!(e[0] <= 1e-3 && e[0] < e[1], "errors {e:?}");
    assert!(4 * n[0] < n[1], "ROS2 {} vs BackwardEuler {}", n[0], n[1]);
}

/// D211: the first pair is estimated from the child's leaves. With the
/// limit raised to the whole step, both cells meet the tolerance on y, the
/// stiff one (k = 50) from a first pair near its own time scale.
#[test]
fn first_pair_is_estimated() {
    let (mut rc, model) = inputs("hold");
    rc["schedule"]["sequence"][0]["limits"] = json!([{"max": 1.0}]);
    let (out, spec, _) = run_case("first_pair", rc, &model);
    let y = last(&out, &spec, "Box.y");
    let exact = (-100.0f64).exp();
    assert!((y[1] - exact).abs() <= 1e-7, "y {y:?}");
    let c = counts(&out);
    assert!(c[0][1] >= 2 && c[0][1].is_multiple_of(2), "{c:?}");
}

#[test]
fn reused_singular_ros2_half_step_retries_with_a_fresh_jacobian() {
    use earthsci_integrator::config::RunConfig;
    use earthsci_integrator::operator::{Call, MatrixStorage, Operator, Structure};
    use earthsci_integrator::toy::ToyProblem;
    use earthsci_integrator_solvers::rosenbrock::Rosenbrock;
    use earthsci_integrator_solvers::tableau::tableau;
    use std::sync::Arc;

    // J(h) = 2/(gamma*h). The exact W is always nonsingular, but using
    // J(h) at the first half-step gives W = 1/(gamma*h/2) - J(h) = 0.
    struct Rate(f64);
    impl Operator<f64> for Rate {
        fn name(&self) -> &str {
            "rate"
        }
        fn structure(&self) -> Structure {
            Structure::Dense
        }
        fn depends_on_t(&self) -> bool {
            false
        }
        fn linear_in_u(&self) -> bool {
            true
        }
        fn writes(&self) -> Vec<usize> {
            vec![0]
        }
        fn provides(&self, call: Call) -> bool {
            matches!(call, Call::Rhs | Call::Jac | Call::JvpU | Call::VjpU)
        }
        fn rhs(&self, out: &mut [f64], u: &[f64], p: &[f64], _: f64) {
            out[0] += (2.0 / (self.0 * p[0])) * (u[0] - 1.0);
        }
        fn jac(&self, out: &mut MatrixStorage<f64>, _: &[f64], p: &[f64], _: f64) {
            out.add(0, 0, 2.0 / (self.0 * p[0]));
        }
        fn jvp_u(&self, out: &mut [f64], _: &[f64], p: &[f64], _: f64, v: &[f64]) {
            out[0] += (2.0 / (self.0 * p[0])) * v[0];
        }
        fn vjp_u(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64, v: &[f64]) {
            self.jvp_u(out, u, p, t, v);
        }
    }

    let gamma = Rosenbrock::from_tableau(tableau("ROS2").unwrap())
        .unwrap()
        .w_gamma();
    let problem = ToyProblem {
        name: "dt_bound_rate".into(),
        n: 1,
        param_names: vec!["h".into()],
        p: vec![1.0],
        u0: vec![1.0],
        tspan: (0.0, 1.0),
        variables: vec!["x".into()],
        cells: None,
        operators: vec![Arc::new(Rate(gamma))],
        maps: vec![],
        invariants: vec![],
        extents: Default::default(),
        algebraic: Default::default(),
        limits: Default::default(),
        switching: Default::default(),
    };
    let config = RunConfig::from_value(&json!({
        "esm_integrator": "0.1.0", "model": "toy:dt_bound_rate", "step": {"dt": 1.0},
        "schedule": {
            "subcycle": {"leaf": "rate", "alg": "ROS2", "dt": "step", "bind_dt": {"h": "leaf"}},
            "tolerance": {"reltol": 1e-4, "abstol": 1e-8, "reuse_jacobian": true}
        }
    }))
    .unwrap();
    let spec = RunSpec::with_problem(problem, &config, (0.0, 1.0), None).unwrap();
    let out = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    assert_eq!(out.outputs.last().unwrap().1, [1.0]);
}
