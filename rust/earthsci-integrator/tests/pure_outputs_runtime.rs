//! The run's pure outputs take no part in error control (D213;
//! spec/methods.md §7 and §18.3, spec/plan.md §7.1): on
//! toy_regime_switch (spec/toy-problems.md §1.17) with states added that
//! nothing but outputs reads, the other states' trajectories are bit for
//! bit those without them, under a step-doubling subcycle and under
//! adaptive leaves; a state that reads itself is still controlled, and
//! `error_outputs` keeps the pure outputs in the norm.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_regime_switch")
}

fn config() -> Value {
    serde_json::from_slice(&std::fs::read(fixture().join("hold.run.json")).unwrap()).unwrap()
}

fn base_model() -> Value {
    let rc = config();
    serde_json::from_slice(&std::fs::read(fixture().join(rc["model"].as_str().unwrap())).unwrap())
        .unwrap()
}

/// Adds state `Box.<name>` over `cell`, starting at zero, with
/// `D(name)[i] = expr` (`expr` reads the cell's elements as
/// `index(v, i)`), and selects it into operator `dyn` of `rc`.
fn add_state(model: &mut Value, rc: &mut Value, name: &str, expr: Value) {
    let bx = &mut model["models"]["Box"];
    bx["variables"][name] = json!({"type": "unknown", "shape": ["cell"], "default": 0.0});
    bx["equations"].as_array_mut().unwrap().push(json!({
        "lhs": {"op": "D", "args": [name], "wrt": "t"},
        "rhs": {"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}}, "expr": expr}
    }));
    rc["operators"]["dyn"]["select"]["variables"]
        .as_array_mut()
        .unwrap()
        .push(json!(format!("Box.{name}")));
}

fn at(v: &str) -> Value {
    json!({"op": "index", "args": [v, "i"]})
}

/// The base model with `avg`, a running mean of `y` that reads itself
/// (`avg' = y - avg`): a state no other state reads, but not a pure output.
fn with_avg() -> (Value, Value) {
    let (mut m, mut rc) = (base_model(), config());
    add_state(
        &mut m,
        &mut rc,
        "avg",
        json!({"op": "-", "args": [at("y"), at("avg")]}),
    );
    (m, rc)
}

/// [`with_avg`] plus two pure outputs: `acc' = x·y`, and `acc2' = acc`,
/// read only by the first.
fn with_outputs() -> (Value, Value) {
    let (mut m, mut rc) = with_avg();
    add_state(
        &mut m,
        &mut rc,
        "acc",
        json!({"op": "*", "args": [at("x"), at("y")]}),
    );
    add_state(&mut m, &mut rc, "acc2", at("acc"));
    (m, rc)
}

fn scratch(test: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("pure_outputs_runtime")
        .join(test)
}

fn run(test: &str, model: &Value, mut rc: Value) -> (ForwardRun<f64>, RunSpec<f64>, Value) {
    let dir = scratch(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("src")).unwrap();
    rc["model"] = json!("model.esm");
    std::fs::write(
        dir.join("src/model.esm"),
        serde_json::to_vec(model).unwrap(),
    )
    .unwrap();
    let path = dir.join("src/run.json");
    std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&path, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{test}: plan: {e}"));
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(out.join("plan.json")).unwrap()).unwrap();
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{test}: load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{test}: run spec: {e}"));
    let fwd = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{test}: forward: {e}"));
    (fwd, spec, plan_json)
}

/// The bits of state `name` at every output time.
fn history(run: &ForwardRun<f64>, spec: &RunSpec<f64>, name: &str) -> Vec<u64> {
    let dofs: Vec<usize> = spec
        .problem
        .variables
        .iter()
        .enumerate()
        .filter(|(_, v)| *v == name)
        .map(|(j, _)| j)
        .collect();
    assert!(!dofs.is_empty(), "{name}");
    run.outputs
        .iter()
        .flat_map(|(_, u)| dofs.iter().map(move |&j| u[j].to_bits()))
        .collect()
}

/// The schedule's first node.
fn first(plan: &Value) -> &Value {
    &plan["schedule"]["sequence"][0]
}

/// `rc` with its subcycle replaced by an adaptive leaf of `alg`, with the
/// given `dt_scope`.
fn adaptive(mut rc: Value, alg: &str, scope: &str) -> Value {
    let mut leaf = json!({
        "id": "adaptive",
        "leaf": "dyn",
        "alg": alg,
        "control": {"reltol": 1e-5, "abstol": 1e-8, "dt_scope": scope}
    });
    if alg != "Tsit5" {
        leaf["linsolve"] = json!("dense_lu");
    }
    rc["schedule"]["sequence"][0] = leaf;
    rc
}

fn same_trajectories(test: &str, a: (Value, Value), b: (Value, Value)) {
    let (ra, sa, _) = run(&format!("{test}_without"), &a.0, a.1);
    let (rb, sb, _) = run(&format!("{test}_with"), &b.0, b.1);
    assert_eq!(ra.outputs.len(), rb.outputs.len(), "{test}");
    for v in ["Box.x", "Box.y", "Box.avg"] {
        assert_eq!(history(&ra, &sa, v), history(&rb, &sb, v), "{test}: {v}");
    }
    assert_eq!(
        format!("{:?}", ra.tape.records),
        format!("{:?}", rb.tape.records),
        "{test}: tape"
    );
}

#[test]
fn the_planner_names_the_pure_outputs() {
    let (m, rc) = with_outputs();
    let (_, _, p) = run("names", &m, rc.clone());
    assert_eq!(
        first(&p)["tolerance"]["uncontrolled"],
        json!(["Box.acc", "Box.acc2"])
    );
    // The leaf at fixed dt with ROS2 is controlled by nothing, but its
    // control still names them.
    assert_eq!(
        first(&p)["subcycle"]["sequence"][0]["control"]["uncontrolled"],
        json!(["Box.acc", "Box.acc2"])
    );
    // Without pure outputs the key is absent.
    let (m, rc) = with_avg();
    let (_, _, p) = run("names_none", &m, rc);
    assert!(first(&p)["tolerance"].get("uncontrolled").is_none());
}

#[test]
fn error_outputs_keeps_them() {
    let (m, mut rc) = with_outputs();
    rc["schedule"]["sequence"][0]["tolerance"]["error_outputs"] = json!(true);
    let (_, _, p) = run("error_outputs", &m, rc);
    assert!(first(&p)["tolerance"].get("uncontrolled").is_none());
    assert!(first(&p)["tolerance"].get("error_outputs").is_none());
}

#[test]
fn step_doubling_is_bit_for_bit_without_them() {
    same_trajectories("doubling", with_avg(), with_outputs());
}

#[test]
fn included_outputs_change_the_steps() {
    // With error_outputs the pure outputs enter the norm, and the steps
    // are no longer those without them: the exclusion is what keeps them.
    let (ma, ra) = with_avg();
    let (mb, mut rb) = with_outputs();
    rb["schedule"]["sequence"][0]["tolerance"]["error_outputs"] = json!(true);
    let (xa, sa, _) = run("included_without", &ma, ra);
    let (xb, sb, _) = run("included_with", &mb, rb);
    assert_ne!(history(&xa, &sa, "Box.y"), history(&xb, &sb, "Box.y"));
}

#[test]
fn adaptive_leaves_are_bit_for_bit_without_them() {
    for (alg, scope) in [
        ("Tsit5", "global"),
        ("Rodas4", "global"),
        ("Kvaerno3", "global"),
        ("Tsit5", "cell"),
    ] {
        let test = format!("adaptive_{alg}_{scope}");
        let (ma, ra) = with_avg();
        let (mb, rb) = with_outputs();
        let (_, _, p) = run(
            &format!("{test}_plan"),
            &mb,
            adaptive(rb.clone(), alg, scope),
        );
        assert_eq!(
            first(&p)["control"]["uncontrolled"],
            json!(["Box.acc", "Box.acc2"]),
            "{test}"
        );
        same_trajectories(
            &test,
            (ma, adaptive(ra, alg, scope)),
            (mb, adaptive(rb, alg, scope)),
        );
    }
}

/// `∫₀ᵗ w(s) x(s) y(s) ds` for the toy's exact solution at cell `c`, by
/// Simpson's rule on each smooth piece (x has a kink where it crosses xc).
fn exact_integral(c: usize, t: f64, w: impl Fn(f64) -> f64) -> f64 {
    let (x0, k) = ([0.0, 0.5][c], [2.0, 50.0][c]);
    let ts = 1.0 - x0;
    let f = |s: f64| {
        let x = if s < ts { x0 + s } else { 1.0 + 4.0 * (s - ts) };
        w(s) * x * (-k * s).exp()
    };
    let simpson = |a: f64, b: f64| {
        let n = 20_000;
        let h = (b - a) / n as f64;
        (0..n)
            .map(|i| {
                let s = a + i as f64 * h;
                (f(s) + 4.0 * f(s + h / 2.0) + f(s + h)) * h / 6.0
            })
            .sum::<f64>()
    };
    if t <= ts {
        simpson(0.0, t)
    } else {
        simpson(0.0, ts) + simpson(ts, t)
    }
}

/// The pure outputs are integrated, not only left out: at every output
/// time `acc = ∫ x·y` and `acc2 = ∫ acc = ∫ (t − s) x(s) y(s) ds`, against
/// the integrals of the toy's exact solution, under step doubling and an
/// adaptive leaf. The regime is sampled at every step (case `nohold`), so
/// x is within 1e-2 of its exact value (spec/toy-problems.md §1.17).
#[test]
fn pure_outputs_integrate_x_times_y() {
    let nohold: Value =
        serde_json::from_slice(&std::fs::read(fixture().join("nohold.run.json")).unwrap()).unwrap();
    let (m, mut rc) = with_outputs();
    rc["schedule"] = nohold["schedule"].clone();
    for (case, rc) in [
        ("doubling", rc.clone()),
        ("rodas4", adaptive(rc, "Rodas4", "global")),
    ] {
        let (out, spec, _) = run(&format!("integrals_{case}"), &m, rc);
        let dofs = |name: &str| -> Vec<usize> {
            spec.problem
                .variables
                .iter()
                .enumerate()
                .filter(|(_, v)| *v == name)
                .map(|(j, _)| j)
                .collect()
        };
        let (acc, acc2) = (dofs("Box.acc"), dofs("Box.acc2"));
        for (t, u) in &out.outputs {
            for c in 0..2 {
                let ea = exact_integral(c, *t, |_| 1.0);
                let e2 = exact_integral(c, *t, |s| t - s);
                let (ga, g2) = (u[acc[c]], u[acc2[c]]);
                assert!(
                    (ga - ea).abs() <= 1e-2 * ea.abs() + 1e-9,
                    "{case}: acc at t = {t}, cell {c}: {ga} (exact {ea})"
                );
                assert!(
                    (g2 - e2).abs() <= 1e-2 * e2.abs() + 1e-9,
                    "{case}: acc2 at t = {t}, cell {c}: {g2} (exact {e2})"
                );
            }
        }
    }
}
