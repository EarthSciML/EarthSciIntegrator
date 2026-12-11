//! Held inputs (spec/plan.md §5.4.1, D165) in the Rust runtime: the
//! fixture `held_inputs`, whose boundary layer reads radiation's heating,
//! planned and run, against the same steps written out by hand. The
//! boundary layer's BackwardEuler leaf holds `Rad.heat` at its step's start,
//! so its step is linear in `T` and its Newton iteration converges at once.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use std::path::Path;

const K: f64 = 0.0002;
const C: f64 = 0.001;
const F: f64 = 0.5;
const DT: f64 = 60.0;

/// `Rad.heat` at `T`.
fn heat(t: f64) -> f64 {
    -K * (t - 250.0) * (t / 290.0)
}

/// The final `(q, T)` (canonical order: `Asm.T`, `Asm.q`) of a case run.
fn run(case: &str) -> (Vec<f64>, (f64, f64)) {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/held_inputs");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("held_planned")
        .join(case);
    let _ = std::fs::remove_dir_all(&dir);
    plan(
        &fx.join(format!("{case}.run.json")),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir))
    .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let tspan = lp.tspan;
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec
        .forward(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{case}: {e}"));
    (out.outputs.last().unwrap().1.clone(), tspan)
}

fn steps(tspan: (f64, f64)) -> usize {
    let n = ((tspan.1 - tspan.0) / DT).round() as usize;
    assert!(n >= 1 && (n as f64 * DT - (tspan.1 - tspan.0)).abs() < 1e-9);
    n
}

fn close(got: &[f64], want: [f64; 2], what: &str) {
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs(),
            "{what}: {got:?} vs {want:?}"
        );
    }
}

/// `split`: the boundary layer's BackwardEuler step with `Rad.heat` held at
/// its start, then radiation's ForwardEuler step.
#[test]
fn split_holds_radiation_heating() {
    let (u, tspan) = run("split");
    let (mut t, mut q) = (290.0, 0.01);
    for _ in 0..steps(tspan) {
        let h = heat(t);
        t = (t + DT * (C * 295.0 + F * h)) / (1.0 + DT * C);
        q = (q + DT * C * 0.015) / (1.0 + DT * C);
        t += DT * heat(t);
    }
    close(&u, [t, q], "split");
}

/// `frozen`: radiation frozen into the boundary layer's leaf, which holds
/// `Rad.heat` too: the frozen tendency and the held input are both
/// `Rad.heat` at the step's start.
#[test]
fn frozen_holds_radiation_heating() {
    let (u, tspan) = run("frozen");
    let (mut t, mut q) = (290.0, 0.01);
    for _ in 0..steps(tspan) {
        let h = heat(t);
        t = (t + DT * (C * 295.0 + F * h + h)) / (1.0 + DT * C);
        q = (q + DT * C * 0.015) / (1.0 + DT * C);
    }
    close(&u, [t, q], "frozen");
}

/// `split_linearized` (D166 with D165): the boundary layer's BackwardEuler
/// step as one linearly implicit step, `Rad.heat` held; the step is linear
/// in `T` given the held value, so it is `split`'s step.
#[test]
fn split_linearized_holds_radiation_heating() {
    let (u, tspan) = run("split_linearized");
    let (mut t, mut q) = (290.0, 0.01);
    for _ in 0..steps(tspan) {
        let h = heat(t);
        t += DT * (C * (295.0 - t) + F * h) / (1.0 + DT * C);
        q += DT * C * (0.015 - q) / (1.0 + DT * C);
        t += DT * heat(t);
    }
    close(&u, [t, q], "split_linearized");
}

/// `together_linearized` (D166): radiation and the boundary layer in one
/// BackwardEuler leaf solved as one linearly implicit step, `(1 - Δ J(T)) δ =
/// Δ f(T)` with `J` through `Rad.heat`, which converged BackwardEuler would
/// iterate on.
#[test]
fn together_linearized_is_one_linearly_implicit_step() {
    let (u, tspan) = run("together_linearized");
    let (mut t, mut q) = (290.0, 0.01);
    for _ in 0..steps(tspan) {
        let f = C * (295.0 - t) + (F + 1.0) * heat(t);
        let j = -C - (F + 1.0) * K * (2.0 * t - 250.0) / 290.0;
        t += DT * f / (1.0 - DT * j);
        q += DT * C * (0.015 - q) / (1.0 + DT * C);
    }
    close(&u, [t, q], "together_linearized");
}

#[test]
fn held_regression_euler_fsal() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/held_inputs");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("held_fsal_review");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(fx.join("model.esm"), dir.join("model.esm")).unwrap();
    let mut rc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fx.join("split.run.json")).unwrap()).unwrap();
    rc["step"]["dt"] = 120.into();
    rc["schedule"]["sequence"][0]["alg"] = "ForwardEuler".into();
    rc["schedule"]["sequence"][0]["dt"] = 60.into();
    rc["schedule"]["sequence"][0]
        .as_object_mut()
        .unwrap()
        .remove("linsolve");
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    let plan_path = dir.join("plan");
    plan(&input, &Options::default(), &AstDiffBands)
        .unwrap()
        .write(&plan_path)
        .unwrap();
    let lp = load_plan::<f64>(&plan_path).unwrap();
    let span = lp.tspan;
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, span, None).unwrap();
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    earthsci_integrator::conformance::check_resume(&spec, &out).unwrap();
    let mut expected = 290.0;
    for _ in 0..steps(span) / 2 {
        for _ in 0..2 {
            expected += DT * (C * (295.0 - expected) + F * heat(expected));
        }
        expected += 2.0 * DT * heat(expected);
    }
    assert!((out.final_state()[0] - expected).abs() <= 1e-10);
    let replay = spec.replay(&spec.u0(), &spec.problem.p, &out.tape).unwrap();
    assert_eq!(out.final_state(), replay.final_state());
}

#[test]
fn held_regression_concurrent_runs() {
    let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/held_inputs/split.golden");
    let lp = load_plan::<f64>(&golden).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let p = &spec.problem.p;
    let u = (0..16)
        .map(|j| vec![270.0 + 3.0 * j as f64, 0.01])
        .collect::<Vec<_>>();
    let alone = u
        .iter()
        .map(|x| spec.forward(x, p).unwrap().final_state()[0])
        .collect::<Vec<_>>();
    let gate = std::sync::Barrier::new(u.len());
    let parallel = std::thread::scope(|s| {
        u.iter()
            .map(|x| {
                s.spawn(|| {
                    gate.wait();
                    spec.forward(x, p).unwrap().final_state()[0]
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(alone, parallel);
}

#[test]
fn held_regression_auto_schedule() {
    use serde_json::json;
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("held_auto_review");
    std::fs::create_dir_all(&dir).unwrap();
    let faq =
        |expr| json!({"op":"faq","args":[],"output_idx":["i"],"ranges":{"i":[1,3]},"expr":expr});
    let index = |name, idx| json!({"op":"index","args":[name,idx]});
    let dx = |name| json!({"op":"D","args":[name],"wrt":"t"});
    let u = json!({"type":"unknown","shape":["x"],"default":1.0});
    let model = json!({
        "esm":"1.3.0","metadata":{"name":"auto-held"},
        "solver":{"time_span":{"start":0,"end":1}},
        "index_sets":{"x":{"kind":"interval","size":3}},
        "models":{
            "A":{"variables":{"u":u,"obs":{"type":"unknown","shape":["x"]}},"equations":[
                {"lhs":dx("u"),"rhs":faq(json!({"op":"*","args":[-1,index("u",json!("i"))]}))},
                {"lhs":"obs","rhs":faq(index("u",json!({"op":"min","args":[3,{"op":"+","args":["i",1]}]})))}
            ]},
            "B":{"variables":{"v":u},"equations":[
                {"lhs":dx("v"),"rhs":faq(json!({"op":"+","args":[index("A.obs",json!("i")),{"op":"*","args":[-1,index("v",json!("i"))]}]}))}
            ]}
        }
    });
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let rc = json!({"esm_integrator":"0.1.0","model":"model.esm","axes":{"horizontal":["x"]},"operators":{"a":{"select":{"components":"A"}},"b":{"select":{"components":"B"}}},"schedule":"auto","step":{"dt":0.1}});
    let input = dir.join("case.run.json");
    std::fs::write(&input, serde_json::to_vec(&rc).unwrap()).unwrap();
    let p = plan(&input, &Options::default(), &AstDiffBands).unwrap();
    p.write(&dir).unwrap();
    let result: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    assert_eq!(result["schedule"]["sequence"][0]["leaf"], json!(["b"]));
    assert_eq!(
        result["schedule"]["sequence"][0]["control"]["dt_scope"],
        "global"
    );
    assert_eq!(result["schedule"]["sequence"][1]["leaf"], json!(["a"]));
    assert_eq!(result["operators"]["b"]["held"], json!(["A.obs"]));
}

/// The fixture `held_lifted_observed`: the leaf `transfer` holds `Mtc.kg`,
/// an observed declared without a shape whose couplings lift it over x by
/// y, at its step's start. Its held state is that array, not one scalar.
/// Given the held `K = c0 (1 + a)`, the step is linear, so the linearized
/// BackwardEuler step is backward Euler of each cell's relaxation, then
/// Mtc's ForwardEuler step.
#[test]
fn held_lifted_observed_holds_each_cell() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/held_lifted_observed");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("held_lifted_observed");
    let _ = std::fs::remove_dir_all(&dir);
    let planned = plan(
        &fx.join("split.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap_or_else(|e| panic!("plan: {e}"));
    planned.write(&dir).unwrap();
    let p: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(
        p["operators"]["transfer"]["held"],
        serde_json::json!(["Mtc.kg"])
    );
    let lp = load_plan::<f64>(&dir).unwrap();
    let (t0, t1) = lp.tspan;
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let out = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    let u = out.final_state();
    // Host.a[x, y] (column-major), Host.g[x], Mtc.age.
    let (c0, dt) = (0.5, 1.0);
    let mut a = [[1.0, 0.5], [2.0, 1.5], [0.25, 3.0]];
    let mut g = [3.0, 1.0, 2.0];
    let mut age = 1.0;
    for _ in 0..((t1 - t0) / dt).round() as usize {
        for i in 0..3 {
            let w = a[i].map(|aj| {
                let k = c0 * (1.0 + aj);
                dt * k / (1.0 + dt * k)
            });
            let gi = (g[i] + w[0] * a[i][0] + w[1] * a[i][1]) / (1.0 + w[0] + w[1]);
            for j in 0..2 {
                a[i][j] = (1.0 - w[j]) * a[i][j] + w[j] * gi;
            }
            g[i] = gi;
        }
        age += dt * (-c0 * age);
    }
    let want: Vec<f64> = (0..2)
        .flat_map(|j| (0..3).map(move |i| (i, j)))
        .map(|(i, j)| a[i][j])
        .chain(g)
        .chain([age])
        .collect();
    assert_eq!(u.len(), want.len());
    for (k, (x, y)) in u.iter().zip(&want).enumerate() {
        assert!((x - y).abs() <= 1e-12 * y.abs(), "dof {k}: {x} vs {y}");
    }
}
