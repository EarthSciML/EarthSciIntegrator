//! M4 stage A: gradients with respect to parameters through planned
//! operators (spec/plan.md §6.6, spec/operator-interface.md §8.3). Each M2
//! case below is planned with its M1 case's `adjoint` (the functional's
//! variable qualified by the model), run, and checked: the gradient equals
//! the hand-written M1 gradient, central differences of the frozen-tape map
//! agree (spec/adjoint.md §7.2), and the tape replays bitwise (§7.4).

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::conformance::{check_fd, check_replay, Outcome};
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn cases(path: &Path) -> Vec<Value> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    v["cases"].as_array().unwrap().clone()
}

fn pass(o: Outcome, what: &str) {
    match o {
        Outcome::Pass(m) => println!("{what}: {m}"),
        other => panic!("{what}: {other:?}"),
    }
}

fn close(a: f64, b: f64, rtol: f64) -> bool {
    (a - b).abs() <= rtol * a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
}

/// The limit on kept steps is the process's, so one test at a time sets it.
static KEPT_LIMIT: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// What the replay keeps for the adjoint steps changes no bit of the
/// gradient `g`: without any of it, and with room for only some steps, it is
/// `g`. A Rosenbrock leaf's adjoint (`rosenbrock`) does take it.
fn check_kept_steps(
    spec: &RunSpec<f64>,
    run: &earthsci_integrator::schedule::ForwardRun<f64>,
    p: &[f64],
    g: &earthsci_integrator::adjoint::Gradient,
    rosenbrock: bool,
) {
    use earthsci_integrator::kept_steps::{band_hits, set_limit, used};
    let _one = KEPT_LIMIT.lock().unwrap_or_else(|e| e.into_inner());
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let hits = band_hits();
    let before = used();
    let again = spec.gradient(run, p).unwrap();
    assert_eq!(bits(&again.u0), bits(&g.u0));
    let all = used() - before;
    if rosenbrock {
        assert!(all > 0);
        assert!(band_hits() > hits);
    }
    let whole = set_limit(0);
    for bytes in [0, 64 * g.u0.len() * 8] {
        set_limit(bytes);
        let before = used();
        let h = spec.gradient(run, p).unwrap();
        let kept = used() - before;
        if bytes == 0 {
            assert_eq!(kept, 0);
        } else if rosenbrock {
            assert!(kept > 0 && kept < all, "kept {kept} of {all}");
        }
        assert_eq!(bits(&h.u0), bits(&g.u0), "u0, {bytes} bytes kept");
        assert_eq!(bits(&h.p), bits(&g.p), "p, {bytes} bytes kept");
    }
    set_limit(whole);
}

/// The M2 case `id` with its M1 case's adjoint: planned, loaded and run
/// forward; then its gradient checks.
fn planned_gradient(id: &str, rtol: f64) {
    let m2_dir = repo().join("tests/conformance/m2");
    let m2 = cases(&m2_dir.join("cases.json"));
    let m1 = cases(&repo().join("tests/conformance/m1/cases.json"));
    let c2 = m2.iter().find(|c| c["id"] == id).unwrap();
    let c1 = m1.iter().find(|c| c["id"] == id[3..]).unwrap();
    let model = c2["layout"][0].as_str().unwrap().split('.').next().unwrap();
    let mut adj = c1["run_config"]["adjoint"].clone();
    for k in ["sum", "mean"] {
        if let Some(v) = adj["functional"].get(k).and_then(Value::as_str) {
            adj["functional"][k] = Value::from(format!("{model}.{v}"));
        }
    }
    let mut rc = c2["run_config"].clone();
    rc["adjoint"] = adj.clone();
    // Resolve the model relative to the cases file (spec/toy-problems.md §4.2)
    // before writing the scratch config.
    let model_path = m2_dir
        .join(rc["model"].as_str().unwrap())
        .canonicalize()
        .unwrap();
    rc["model"] = Value::from(model_path.to_str().expect("fixture path must be UTF-8"));
    let base = Path::new(env!("CARGO_TARGET_TMPDIR")).join("adjoint_m4");
    std::fs::create_dir_all(&base).unwrap();
    let rcpath = base.join(format!("{id}.json"));
    std::fs::write(&rcpath, serde_json::to_string(&rc).unwrap()).unwrap();
    let dir = base.join(id);
    let _ = std::fs::remove_dir_all(&dir);
    let opts = Options {
        time: Some(serde_json::json!({"start": c2["tspan"][0], "end": c2["tspan"][1]})),
        ..Options::default()
    };
    plan(&rcpath, &opts, &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("{id}: plan: {e}"));
    assert!(dir.join("derived").read_dir().unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .ends_with(".vjp.esm")));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("{id}: load: {e}"));
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    let rcrun = RunConfig::from_value(&serde_json::json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": adj,
    }))
    .unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &rcrun, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{id}: run spec: {e}"));
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let run = spec
        .forward(&u0, &p)
        .unwrap_or_else(|e| panic!("{id}: forward: {e}"));
    let g = spec.gradient(&run, &p).unwrap();
    // The hand-written M1 case.
    let rc1 = RunConfig::from_value(&c1["run_config"]).unwrap();
    let t1 = c1["tspan"].as_array().unwrap();
    let spec1 = RunSpec::<f64>::new(
        &rc1,
        (t1[0].as_f64().unwrap(), t1[1].as_f64().unwrap()),
        None,
    )
    .unwrap();
    let (u01, p1) = (spec1.u0(), spec1.problem.p.clone());
    let run1 = spec1.forward(&u01, &p1).unwrap();
    let g1 = spec1.gradient(&run1, &p1).unwrap();
    for (k, n) in spec.problem.param_names.iter().enumerate() {
        let short = n.split_once('.').map_or(n.as_str(), |x| x.1);
        let k1 = spec1
            .problem
            .param_names
            .iter()
            .position(|x| x == short)
            .unwrap_or_else(|| panic!("{id}: M1 has no parameter {short}"));
        assert!(
            close(g.p[k], g1.p[k1], rtol),
            "{id}: dJ/d{n} = {} planned, {} hand-written",
            g.p[k],
            g1.p[k1]
        );
    }
    for (a, b) in g.u0.iter().zip(&g1.u0) {
        assert!(
            close(*a, *b, rtol),
            "{id}: u0 gradient {:?} vs {:?}",
            g.u0,
            g1.u0
        );
    }
    pass(
        check_fd(&spec, &run, &g, 1e-6, &[1e-3, 1e-4, 1e-5]),
        &format!("{id} fd"),
    );
    pass(check_replay(&spec, &run, &u0, &p), &format!("{id} replay"));
}

#[test]
fn planned_parameter_gradients() {
    for (id, rtol) in [
        ("m2.forced_decay.Tsit5.gradient", 1e-12),
        ("m2.forced_decay.Kvaerno3.gradient", 1e-10),
        ("m2.forced_decay.Theta.gradient", 1e-12),
        ("m2.forced_decay.IMEXEuler.gradient", 1e-12),
        ("m2.van_der_pol.stiff.TRBDF2.adaptive", 1e-6),
        ("m2.van_der_pol.stiff.Kvaerno4.adaptive", 1e-6),
    ] {
        planned_gradient(id, rtol);
    }
}

#[test]
fn planned_parameter_axis_respects_bind_dt_and_refuses_widening() {
    use serde_json::json;

    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("adjoint_m4_parameter_axis");
    std::fs::create_dir_all(&work).unwrap();
    let model = json!({
        "esm": "2.6.0",
        "metadata": {"name": "adjoint_parameter_axis"},
        "models": {"Box": {
            "variables": {
                "x": {"type": "unknown", "default": 1.0},
                "k": {"type": "parameter", "default": 0.5},
                "e": {"type": "parameter", "default": 0.2},
                "h": {"type": "parameter", "default": 1.0}
            },
            "equations": [{
                "lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                "rhs": {"op": "+", "args": [
                    {"op": "*", "args": ["k", "x"]},
                    "e",
                    {"op": "loggamma", "args": ["h"]}
                ]}
            }]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    std::fs::write(work.join("model.esm"), model.to_string()).unwrap();
    let mut rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "operators": {"source": {"select": {"components": "Box"}}},
        "schedule": {
            "leaf": "source", "alg": "ForwardEuler", "dt": "step",
            "bind_dt": {"Box.h": "macro"}
        },
        "step": {"dt": 1},
        "adjoint": {"functional": {"sum": "Box.x", "over": "final"}, "wrt": ["params:numeric"]}
    });
    let rc_path = work.join("run.json");
    let write_plan = |rc: &Value, name: &str| {
        std::fs::write(&rc_path, rc.to_string()).unwrap();
        let dir = work.join(name);
        let _ = std::fs::remove_dir_all(&dir);
        plan(&rc_path, &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&dir))
            .unwrap();
        let pj: Value =
            serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
        (dir, pj)
    };
    let (_, pj) = write_plan(&rc, "numeric");
    let axis = pj["operators"]["source"]["vjp"]["vjp"].as_object().unwrap();
    assert_eq!(
        axis.keys().map(String::as_str).collect::<Vec<_>>(),
        ["Box.e", "Box.k"]
    );

    rc["adjoint"]["wrt"] = json!(["params:Box.k"]);
    let (dir, pj) = write_plan(&rc, "named");
    let lp = load_plan::<f64>(&dir).unwrap();
    rc["schedule"] = pj["schedule"].clone();
    rc["step"] = pj["step"].clone();
    let run_config = RunConfig::from_value(&rc).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &run_config, lp.tspan, None).unwrap();
    let p = spec.problem.p.clone();
    let run = spec.forward(&spec.u0(), &p).unwrap();
    let gradient = spec.gradient(&run, &p).unwrap();
    let k = spec
        .problem
        .param_names
        .iter()
        .position(|n| n == "Box.k")
        .unwrap();
    assert_eq!(gradient.p[k], 1.0);

    rc["adjoint"]["wrt"] = json!(["params:Box.e"]);
    let widened = RunConfig::from_value(&rc).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let Err(e) = RunSpec::<f64>::with_problem(lp.problem, &widened, lp.tspan, None) else {
        panic!("accepted a parameter omitted from the compiled axis");
    };
    assert!(e
        .to_string()
        .contains("parameter \"Box.e\" is outside the plan's adjoint parameter axis"));
}

/// A functional's `where` on a planned array state selects its cells by the
/// state's named index sets (spec/run-config.md §7.2). A whole-valued range
/// and single index select two cells of `M.b(x, lev)`, with `x` fastest.
/// A set the state does not have, and an index outside the set, are refused.
#[test]
fn planned_functional_where_selects_named_index_sets() {
    use serde_json::json;

    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("adjoint_m4_functional_where");
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let ix = |v: &str, a: &[&str]| {
        let mut args = vec![json!(v)];
        args.extend(a.iter().map(|x| json!(x)));
        json!({"op": "index", "args": args})
    };
    let model = json!({
        "esm": "2.1.0",
        "metadata": {"name": "functional_where"},
        "index_sets": {"x": {"kind": "interval", "size": 8}, "lev": {"kind": "interval", "size": 2}},
        "models": {"M": {
            "variables": {
                "a": {"type": "unknown", "shape": ["x"], "default": 1.0},
                "b": {"type": "unknown", "shape": ["x", "lev"], "default": 2.0},
                "k": {"type": "parameter", "default": 0.5}
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["a"], "wrt": "t"},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": {"from": "x"}},
                         "expr": {"op": "*", "args": [-1, "k", ix("a", &["i"])]}}},
                {"lhs": {"op": "D", "args": ["b"], "wrt": "t"},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["i", "j"], "ranges": {"i": {"from": "x"}, "j": {"from": "lev"}},
                         "expr": {"op": "*", "args": [-1, ix("b", &["i", "j"])]}}}
            ]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    std::fs::write(work.join("model.esm"), model.to_string()).unwrap();
    let mut rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "axes": {"horizontal": ["x"], "vertical": "lev"},
        "operators": {"all": {"select": {"components": "M"}}},
        "schedule": {"leaf": "all", "alg": "ForwardEuler", "dt": "step"},
        "step": {"dt": 0.25},
        "adjoint": {"functional": {"mean": "M.b", "where": {"x": [1.0, 2.0], "lev": 2.0}, "over": "final"}, "wrt": ["u0"]}
    });
    let rc_path = work.join("run.json");
    std::fs::write(&rc_path, rc.to_string()).unwrap();
    let dir = work.join("plan");
    plan(&rc_path, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap();
    let pj: Value = serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    // The runtime's run config is the plan's resolved one: no `axes`.
    rc.as_object_mut().unwrap().remove("axes");
    rc["schedule"] = pj["schedule"].clone();
    rc["step"] = pj["step"].clone();
    let spec_for = |rc: &Value| {
        let lp = load_plan::<f64>(&dir).unwrap();
        RunSpec::<f64>::with_problem(
            lp.problem,
            &RunConfig::from_value(rc).unwrap(),
            lp.tspan,
            None,
        )
    };
    let spec = spec_for(&rc).unwrap_or_else(|e| panic!("run spec: {e}"));
    let lp = load_plan::<f64>(&dir).unwrap();
    let (a, b) = (lp.state_dofs["M.a"].clone(), lp.state_dofs["M.b"].clone());
    let functional = spec.functional.as_ref().unwrap();
    assert_eq!(functional.dofs, b[8..10]);
    assert!(functional.dofs.capacity() < b.len());
    let p = spec.problem.p.clone();
    let run = spec.forward(&spec.u0(), &p).unwrap();
    let g = spec.gradient(&run, &p).unwrap();
    // Forward Euler, four steps of 0.25: b(1) = 2 (3/4)^4 at every cell.
    let decay = 0.75f64.powi(4);
    assert!(
        (g.functional - 2.0 * decay).abs() < 1e-14,
        "J = {}",
        g.functional
    );
    for &j in &a {
        assert_eq!(g.u0[j], 0.0);
    }
    for (c, &j) in b.iter().enumerate() {
        // Column-major over (x, lev): cells 8 and 9 are x = 1, 2 at lev = 2.
        let want = if (8..10).contains(&c) {
            decay / 2.0
        } else {
            0.0
        };
        assert!(
            (g.u0[j] - want).abs() < 1e-15,
            "cell {c}: {} vs {want}",
            g.u0[j]
        );
    }

    rc["adjoint"]["functional"]["where"] = json!({"y": 1});
    let Err(e) = spec_for(&rc) else {
        panic!("accepted an index set M.b does not have")
    };
    assert!(
        e.to_string()
            .contains("functional variable M.b has no index set \"y\" (its sets: x, lev)"),
        "{e}"
    );
    rc["adjoint"]["functional"]["where"] = json!({"lev": [2, 3]});
    let Err(e) = spec_for(&rc) else {
        panic!("accepted an index outside lev")
    };
    assert!(
        e.to_string().contains("where lev = [2,3] is out of range"),
        "{e}"
    );
}

/// reseact_mini (spec/toy-problems.md §5.1) with an adjoint with respect to
/// the initial state and every scalar parameter: the planner fixture
/// `reseact_mini/adjoint_params` over [79200, 84600] s (18 macro steps, one
/// forcing epoch boundary), a data-fed chemistry leaf (TRBDF2) after an
/// SSPRK43 transport leaf. Frozen-tape finite differences and bitwise replay;
/// the gradient is written for the comparison with Julia.
#[test]
fn reseact_mini_parameter_gradient() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::load_plan_with;
    let fx = repo().join("tests/conformance/plans/fixtures/reseact_mini");
    let mut rc: Value =
        serde_json::from_str(&std::fs::read_to_string(fx.join("adjoint_params.run.json")).unwrap())
            .unwrap();
    let model = fx
        .join(rc["model"].as_str().unwrap())
        .canonicalize()
        .unwrap();
    rc["model"] = Value::from(model.to_string_lossy().to_string());
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("adjoint_m4");
    std::fs::create_dir_all(&work).unwrap();
    let rcpath = work.join("reseact_mini.adjoint_params.run.json");
    std::fs::write(&rcpath, rc.to_string()).unwrap();
    let dir = work.join("reseact_mini.adjoint_params");
    let _ = std::fs::remove_dir_all(&dir);
    let tspan = (79200.0, 84600.0);
    let opts = Options {
        time: Some(serde_json::json!({"start": tspan.0, "end": tspan.1})),
        ..Options::default()
    };
    plan(&rcpath, &opts, &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("plan: {e}"));
    let data = DataOptions {
        model: Some(model.clone()),
        cache_dir: Some(work.join("esio-cache")),
        ..Default::default()
    };
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    // The run is with respect to every scalar parameter but the record
    // interval `Mini.dtrec`: it sets where the blend weight frac(t/dtrec)
    // returns to 0, and moving that point off the fixed forcing epoch
    // boundary puts a jump in the frozen-tape map, so its central
    // differences do not converge (the adjoint gives the branch-wise
    // derivative, spec/adjoint.md §2.4). Nor `Mini.omega`: the adjoint of
    // an implicit step is exact only up to the forward Newton tolerance
    // (§7.2), and the photolysis phase ωt (t ≈ 8e4 s) makes ω's gradient the
    // most sensitive to it (Julia: central differences plateau at 5.1e-4 at
    // the chemistry's reltol 1e-4, 4.9e-6 at 1e-8).
    let mut adj = rc["adjoint"].clone();
    adj["wrt"] = serde_json::json!([
        "u0",
        "params:Mini.dx",
        "params:Mini.e0",
        "params:Mini.j0",
        "params:Mini.k0",
        "params:Mini.kmix",
        "params:Mini.u",
        "params:Mini.vd"
    ]);
    let rcrun = RunConfig::from_value(&serde_json::json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": adj,
    }))
    .unwrap();
    let spec = RunSpec::<f64>::with_problem_and_tstops(
        lp.problem,
        &rcrun,
        tspan,
        None,
        lp.timeline.refresh_times(),
    )
    .unwrap_or_else(|e| panic!("run spec: {e}"));
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let run = spec
        .forward(&u0, &p)
        .unwrap_or_else(|e| panic!("forward: {e}"));
    let g = spec.gradient(&run, &p).unwrap();
    check_kept_steps(&spec, &run, &p, &g, false);
    println!("J = {:.17e}, accepted {}", g.functional, run.accepted);
    let doc = gradient_json(&spec, &g);
    println!("p̄ = {}", doc["p"]);
    std::fs::write(
        work.join("reseact_mini.adjoint_params.gradient.json"),
        doc.to_string(),
    )
    .unwrap();
    assert_wrt_entries(&spec, &g);
    pass(
        check_fd(&spec, &run, &g, 1e-6, &[1e-4, 1e-5, 1e-6]),
        "reseact_mini fd",
    );
    pass(check_replay(&spec, &run, &u0, &p), "reseact_mini replay");
}

/// Copies directory `from` into `to`, recursively.
fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &to.join(e.file_name()));
        } else {
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }
}

/// Rosenbrock adjoints through the second-order products (spec/plan.md
/// §6.6, D130), run on the goldens of the planner fixtures `toy_robertson/adjoint_rodas4` (hess_u, hess_p)
/// and `reseact_mini/adjoint_rosenbrock` (also ft_vjp_u, ft_vjp_p, data):
/// frozen-tape central differences and bitwise replay; robertson's gradient
/// also against the hand-written M1 case's.
#[test]
fn rosenbrock_second_order_products() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::load_plan_with;
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("adjoint_m4_rosenbrock");
    for (fixture, case, model, wrt, tspan) in [
        (
            "toy_robertson",
            "adjoint_rodas4",
            "../../../toys/robertson.esm",
            serde_json::json!(["u0", "params:numeric"]),
            None,
        ),
        (
            "reseact_mini",
            "adjoint_rosenbrock",
            "../../../toys/reseact_mini.esm",
            // Not Mini.dtrec: a kink of the frozen-tape map (see above).
            serde_json::json!([
                "u0",
                "params:Mini.dx",
                "params:Mini.e0",
                "params:Mini.j0",
                "params:Mini.k0",
                "params:Mini.kmix",
                "params:Mini.omega",
                "params:Mini.u",
                "params:Mini.vd"
            ]),
            Some((79200.0, 84600.0)),
        ),
    ] {
        let fx = repo()
            .join("tests/conformance/plans/fixtures")
            .join(fixture);
        let dir = work.join(format!("{fixture}.{case}"));
        let _ = std::fs::remove_dir_all(&dir);
        copy_dir(&fx.join(format!("{case}.golden")), &dir);
        let rc: Value = serde_json::from_str(
            &std::fs::read_to_string(fx.join(format!("{case}.run.json"))).unwrap(),
        )
        .unwrap();
        let data = DataOptions {
            model: Some(fx.join(model).canonicalize().unwrap()),
            cache_dir: Some(work.join("esio-cache")),
            ..Default::default()
        };
        let lp = load_plan_with::<f64>(&dir, &data)
            .unwrap_or_else(|e| panic!("{fixture}/{case}: load: {e}"));
        let pj: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
        let mut adj = rc["adjoint"].clone();
        adj["wrt"] = wrt;
        let rcrun = RunConfig::from_value(&serde_json::json!({
            "esm_integrator": "0.1.0", "model": "model.esm",
            "schedule": pj["schedule"], "step": pj["step"], "adjoint": adj,
        }))
        .unwrap();
        let spec = RunSpec::<f64>::with_problem_and_tstops(
            lp.problem,
            &rcrun,
            tspan.unwrap_or(lp.tspan),
            None,
            lp.timeline.refresh_times(),
        )
        .unwrap_or_else(|e| panic!("{fixture}/{case}: run spec: {e}"));
        let (u0, p) = (spec.u0(), spec.problem.p.clone());
        let run = spec
            .forward(&u0, &p)
            .unwrap_or_else(|e| panic!("{fixture}/{case}: forward: {e}"));
        let g = spec.gradient(&run, &p).unwrap();
        check_kept_steps(&spec, &run, &p, &g, true);
        println!(
            "{fixture}/{case}: J = {:.17e}, p̄ = {:?}",
            g.functional,
            spec.problem
                .param_names
                .iter()
                .zip(&g.p)
                .collect::<Vec<_>>()
        );
        assert_wrt_entries(&spec, &g);
        pass(
            check_fd(&spec, &run, &g, 1e-6, &[1e-4, 1e-5, 1e-6]),
            &format!("{fixture}/{case} fd"),
        );
        pass(
            check_replay(&spec, &run, &u0, &p),
            &format!("{fixture}/{case} replay"),
        );
    }
}

/// The adjoint of a `dt_scope: shard` leaf (spec/partitioning.md §11,
/// spec/adjoint.md §5.1): reseact_mini's chemistry in shards of their own step
/// sequences, re-composed every two macro steps, under Rosenbrock23 and
/// TRBDF2. Central differences of the frozen tape, bitwise replay, the same
/// bits for every thread count and whatever the replay keeps, and agreement
/// with the evaluation of every shard over the whole model state.
fn shard_scope_gradient(case: &str) {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::kept_steps::set_limit;
    use earthsci_integrator::planned::load_plan_with;
    use serde_json::json;
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("adjoint_m4_shard");
    let fx = repo().join("tests/conformance/plans/fixtures/reseact_mini");
    let dir = work.join(case);
    let _ = std::fs::remove_dir_all(&dir);
    copy_dir(&fx.join(format!("{case}.golden")), &dir);
    let read = |p: PathBuf| -> Value {
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    };
    let pj = read(dir.join("plan.json"));
    let mut adj = read(fx.join(format!("{case}.run.json")))["adjoint"].clone();
    // Neither Mini.dtrec nor, under TRBDF2, Mini.omega (see above).
    adj["wrt"] = json!([
        "u0",
        "params:Mini.dx",
        "params:Mini.e0",
        "params:Mini.j0",
        "params:Mini.k0",
        "params:Mini.kmix",
        "params:Mini.u",
        "params:Mini.vd"
    ]);
    let fields: &[&str] = if case == "adjoint_fields" {
        &["Mini.escale"]
    } else {
        &[]
    };
    for f in fields {
        let wrt = adj["wrt"].as_array_mut().unwrap();
        wrt.push(json!(format!("fields:{f}")));
    }
    let forcing = case == "adjoint_forcing_rosenbrock";
    if forcing {
        let wrt = adj["wrt"].as_array_mut().unwrap();
        wrt.push(json!("forcing:Mini.TS"));
        adj.as_object_mut().unwrap().remove("output");
    }
    let toy = if fields.is_empty() {
        "reseact_mini"
    } else {
        "reseact_mini_fields"
    };
    let mut schedule = pj["schedule"].clone();
    let leaf = &mut schedule["sequence"][1];
    leaf["control"]["dt_scope"] = json!("shard");
    leaf["partition"] = json!({"shards": 7, "reshard": {"every": 2}});
    let data = DataOptions {
        model: Some(
            fx.join(format!("../../../toys/{toy}.esm"))
                .canonicalize()
                .unwrap(),
        ),
        cache_dir: Some(work.join("esio-cache")),
        fields: fields.iter().map(|f| f.to_string()).collect(),
        ..Default::default()
    };
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let rcrun = RunConfig::from_value(&json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": schedule, "step": pj["step"], "adjoint": adj,
    }))
    .unwrap();
    let spec = RunSpec::<f64>::with_problem_and_tstops(
        lp.problem,
        &rcrun,
        (79200.0, 84600.0),
        None,
        lp.timeline.refresh_times(),
    )
    .unwrap_or_else(|e| panic!("{case}: run spec: {e}"));
    assert_eq!(
        spec.unit_products_over_state(),
        Vec::<String>::new(),
        "{case}: reverse products without lanes"
    );
    // A full record would hold a copy of every field for each step.
    if fields.is_empty() {
        let mut records = Vec::new();
        spec.macro_step(
            0,
            &mut spec.u0(),
            &mut spec.schedule.initial_persist(),
            &spec.problem.p,
            79200.0,
            79500.0,
            300.0,
            None,
            Some(&mut records),
            &mut Default::default(),
        )
        .unwrap();
        let Some(earthsci_integrator::schedule::AdjRecord::Units { units, .. }) = records.last()
        else {
            panic!("missing shard record");
        };
        assert_eq!(units.len(), 7);
        assert!(units
            .iter()
            .all(|(cells, steps)| !cells.is_empty() && !steps.is_empty()));
    }
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let run = spec
        .forward(&u0, &p)
        .unwrap_or_else(|e| panic!("{case}: forward: {e}"));
    use earthsci_integrator::planned::field_work::{counts, set_enabled};
    // Only the case with a field counts elements, so the cases may run together.
    set_enabled(true);
    let before = counts();
    let g = spec.gradient(&run, &p).unwrap();
    if !fields.is_empty() {
        // Together the shards hold each element once in an invocation.
        let held = counts().since(before).shard_elements;
        assert!(held > 0 && held <= 24 * 18, "{held}");
    }
    assert_wrt_entries(&spec, &g);
    if !fields.is_empty() {
        // The source is e0·escale with escale ≡ 1.
        let names = &spec.problem.param_names;
        let e0 = names.iter().position(|n| n == "Mini.e0").unwrap();
        let field: Vec<f64> = (0..names.len())
            .filter(|&k| names[k].starts_with("Mini.escale["))
            .map(|k| g.p[k])
            .collect();
        assert_eq!(field.len(), 24);
        let total: f64 = field.iter().sum();
        assert!(
            close(total, p[e0] * g.p[e0], 1e-10),
            "{total} {}",
            p[e0] * g.p[e0]
        );
    }
    let bits = |g: &earthsci_integrator::adjoint::Gradient| -> Vec<u64> {
        let forcing = g.forcing.values().flatten().flat_map(|(_, v)| v);
        let all = g.u0.iter().chain(&g.p).chain(forcing);
        all.map(|x| x.to_bits()).collect()
    };
    for threads in [2, 5] {
        spec.set_threads(threads);
        let again = spec.forward(&u0, &p).unwrap();
        assert_eq!(
            bits(&spec.gradient(&again, &p).unwrap()),
            bits(&g),
            "{case}: {threads} threads"
        );
    }
    spec.set_threads(1);
    let one = KEPT_LIMIT.lock().unwrap_or_else(|e| e.into_inner());
    for bytes in [0, 1 << 16] {
        let limit = set_limit(bytes);
        let h = spec.gradient(&run, &p);
        set_limit(limit);
        assert_eq!(bits(&h.unwrap()), bits(&g), "{case}: {bytes} bytes kept");
    }
    drop(one);
    spec.set_whole_state_units(true);
    let h = spec.gradient(&run, &p).unwrap();
    spec.set_whole_state_units(false);
    for (a, b) in g.u0.iter().chain(&g.p).zip(h.u0.iter().chain(&h.p)) {
        assert!(
            a.is_nan() && b.is_nan() || close(*a, *b, 1e-11),
            "{case}: {a} by lanes, {b} whole"
        );
    }
    assert_eq!(g.forcing.len(), usize::from(forcing), "{case}");
    for (name, records) in &g.forcing {
        let other = &h.forcing[name];
        let times = |r: &[(f64, Vec<f64>)]| r.iter().map(|r| r.0).collect::<Vec<_>>();
        assert_eq!(times(records), times(other), "{case}: {name}");
        assert!(records.iter().any(|(_, v)| v.iter().any(|&x| x != 0.0)));
        for ((t, a), (_, b)) in records.iter().zip(other) {
            let size = b.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
            for (a, b) in a.iter().zip(b) {
                assert!(
                    (a - b).abs() <= 1e-11 * size,
                    "{case}: {name} at {t}: {a} {b}"
                );
            }
        }
    }
    pass(
        check_fd(&spec, &run, &g, 1e-6, &[1e-4, 1e-5, 1e-6]),
        &format!("{case} by shard fd"),
    );
    pass(
        check_replay(&spec, &run, &u0, &p),
        &format!("{case} by shard replay"),
    );
}

#[test]
fn shard_scope_gradient_rosenbrock() {
    shard_scope_gradient("adjoint_rosenbrock");
}

#[test]
fn shard_scope_gradient_trbdf2() {
    shard_scope_gradient("adjoint_params");
}

#[test]
fn shard_scope_gradient_field() {
    shard_scope_gradient("adjoint_fields");
}

#[test]
fn shard_scope_gradient_forcing() {
    shard_scope_gradient("adjoint_forcing_rosenbrock");
}

/// The gradient of a run as JSON by parameter name, for the comparison with
/// Julia's.
fn gradient_json(spec: &RunSpec<f64>, g: &earthsci_integrator::adjoint::Gradient) -> Value {
    let named: serde_json::Map<String, Value> = spec
        .problem
        .param_names
        .iter()
        .zip(&g.p)
        .zip(&spec.wrt_p)
        .filter(|(_, &w)| w)
        .map(|((n, v), _)| (n.clone(), Value::from(*v)))
        .collect();
    serde_json::json!({"J": g.functional, "p": named, "u0": g.u0})
}

/// The entries of `wrt` are finite, every other entry is NaN
/// (spec/adjoint.md §6.1).
fn assert_wrt_entries(spec: &RunSpec<f64>, g: &earthsci_integrator::adjoint::Gradient) {
    for ((n, &v), &w) in spec.problem.param_names.iter().zip(&g.p).zip(&spec.wrt_p) {
        assert!(
            if w { v.is_finite() } else { v.is_nan() },
            "{n}: {v} (in wrt: {w})"
        );
    }
}

/// A gridded field (spec/adjoint.md §6.3, D279): reseact_mini with its NO
/// source scaled by the emission-scale field `Mini.escale[lon, lat]` (the
/// planner fixture `reseact_mini/adjoint_fields`), loaded with the field
/// held in the parameter vector, over the three macro steps around the
/// hourly forcing record at 82800 s that Julia's test takes. With escale ≡ 1
/// the source is e0·escale[i,j]·max(0, 2 - k), so Σ_ij ∂J/∂escale[i,j] =
/// e0 ∂J/∂e0 up to roundoff. Frozen-tape central differences (the field's
/// elements among the directions) and bitwise replay; the gradient is
/// written for the comparison with Julia's.
#[test]
fn reseact_mini_emission_scale_field() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::load_plan_with;
    let fx = repo().join("tests/conformance/plans/fixtures/reseact_mini");
    let mut rc: Value =
        serde_json::from_str(&std::fs::read_to_string(fx.join("adjoint_fields.run.json")).unwrap())
            .unwrap();
    let model = fx
        .join(rc["model"].as_str().unwrap())
        .canonicalize()
        .unwrap();
    rc["model"] = Value::from(model.to_string_lossy().to_string());
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("adjoint_m4");
    std::fs::create_dir_all(&work).unwrap();
    let rcpath = work.join("reseact_mini.adjoint_fields.run.json");
    std::fs::write(&rcpath, rc.to_string()).unwrap();
    let dir = work.join("reseact_mini.adjoint_fields");
    let _ = std::fs::remove_dir_all(&dir);
    let tspan = (82500.0, 83400.0);
    let opts = Options {
        time: Some(serde_json::json!({"start": tspan.0, "end": tspan.1})),
        ..Options::default()
    };
    plan(&rcpath, &opts, &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("plan: {e}"));
    let mut data = DataOptions {
        model: Some(model.clone()),
        cache_dir: Some(work.join("esio-cache")),
        ..Default::default()
    };
    // Without the field, the documents bake it in and a run cannot take
    // its gradient.
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
    assert!(!lp.problem.param_names.iter().any(|n| n.contains('[')));
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    let mut adj = rc["adjoint"].clone();
    adj["wrt"] = serde_json::json!([
        "u0",
        "params:Mini.e0",
        "params:Mini.k0",
        "fields:Mini.escale"
    ]);
    let rcrun = RunConfig::from_value(&serde_json::json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": adj,
    }))
    .unwrap();
    let err = RunSpec::<f64>::with_problem_and_tstops(
        lp.problem,
        &rcrun,
        tspan,
        None,
        lp.timeline.refresh_times(),
    )
    .err()
    .expect("fields:Mini.escale of a plan loaded without the field");
    assert!(err.to_string().contains("matches no field"), "{err}");

    data.fields = vec!["Mini.escale".into()];
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
    assert!(lp.timeline.refresh_times().contains(&82800.0));
    let names = &lp.problem.param_names;
    let field: Vec<usize> = (0..names.len())
        .filter(|&k| names[k].starts_with("Mini.escale["))
        .collect();
    assert_eq!(field.len(), 24);
    let spec = RunSpec::<f64>::with_problem_and_tstops(
        lp.problem,
        &rcrun,
        tspan,
        None,
        lp.timeline.refresh_times(),
    )
    .unwrap_or_else(|e| panic!("run spec: {e}"));
    let at = |n: &str| {
        spec.problem
            .param_names
            .iter()
            .position(|x| x == n)
            .unwrap()
    };
    let (ke0, kk0) = (at("Mini.e0"), at("Mini.k0"));
    let mut wrt: Vec<usize> = field.clone();
    wrt.extend([ke0, kk0]);
    wrt.sort_unstable();
    let selected: Vec<usize> = (0..spec.problem.p.len())
        .filter(|&k| spec.wrt_p[k])
        .collect();
    assert_eq!(selected, wrt);
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let run = spec
        .forward(&u0, &p)
        .unwrap_or_else(|e| panic!("forward: {e}"));
    let g = spec.gradient(&run, &p).unwrap();
    let doc = gradient_json(&spec, &g);
    println!("J = {:.17e}, p̄ = {}", g.functional, doc["p"]);
    std::fs::write(
        work.join("reseact_mini.adjoint_fields.gradient.json"),
        doc.to_string(),
    )
    .unwrap();
    assert_wrt_entries(&spec, &g);
    let total: f64 = field.iter().map(|&k| g.p[k]).sum();
    assert!(
        close(total, p[ke0] * g.p[ke0], 1e-10),
        "Σ ∂J/∂escale = {total}, e0 ∂J/∂e0 = {}",
        p[ke0] * g.p[ke0]
    );
    // The field's gradient varies over the grid (the photolysis phase is
    // per longitude).
    let distinct: BTreeSet<String> = field.iter().map(|&k| format!("{:.7e}", g.p[k])).collect();
    assert!(distinct.len() > 1, "{distinct:?}");
    pass(
        check_fd(&spec, &run, &g, 1e-6, &[1e-4, 1e-5, 1e-6]),
        "reseact_mini field fd",
    );
    pass(
        check_replay(&spec, &run, &u0, &p),
        "reseact_mini field replay",
    );

    // The field held but not in wrt: its entries are NaN, as a scalar's
    // outside wrt (spec/adjoint.md §6.1).
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
    let mut adj = rc["adjoint"].clone();
    adj["wrt"] = serde_json::json!(["u0", "params:Mini.e0"]);
    let rcrun = RunConfig::from_value(&serde_json::json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": adj,
    }))
    .unwrap();
    let spec2 = RunSpec::<f64>::with_problem_and_tstops(
        lp.problem,
        &rcrun,
        tspan,
        None,
        lp.timeline.refresh_times(),
    )
    .unwrap_or_else(|e| panic!("run spec: {e}"));
    let run2 = spec2.forward(&u0, &p).unwrap();
    let g2 = spec2.gradient(&run2, &p).unwrap();
    assert_wrt_entries(&spec2, &g2);
    assert!(field.iter().all(|&k| g2.p[k].is_nan()));
    assert!(g2.p[kk0].is_nan());
    assert!(
        close(g2.p[ke0], g.p[ke0], 1e-12),
        "{} {}",
        g2.p[ke0],
        g.p[ke0]
    );
}

/// A gridded field on a toy (the planner fixture `field_source`): u_i' =
/// -k u_i + e s_i c_i, c_i = 1 + (i-1)/4, J = Σ_i u_i(2), so ∂J/∂s_i = e c_i
/// (1 - e^{-2k})/k; the source is linear in e·s_i, so Σ_i s_i ∂J/∂s_i =
/// e ∂J/∂e. The field is the one the run config's `fields:` names, given
/// to the loader. Central differences and bitwise replay, as Julia's test.
#[test]
fn toy_gridded_field() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::load_plan_with;
    let fx = repo().join("tests/conformance/plans/fixtures/field_source");
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("adjoint_m4_fields");
    let dir = work.join("field_source.auto");
    let _ = std::fs::remove_dir_all(&dir);
    copy_dir(&fx.join("auto.golden"), &dir);
    let rc: Value =
        serde_json::from_str(&std::fs::read_to_string(fx.join("auto.run.json")).unwrap()).unwrap();
    let fields: Vec<String> = rc["adjoint"]["wrt"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w.as_str()?.strip_prefix("fields:").map(str::to_string))
        .collect();
    assert_eq!(fields, ["Box.s"]);
    let data = DataOptions {
        fields,
        ..Default::default()
    };
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    let rcrun = RunConfig::from_value(&serde_json::json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": rc["adjoint"],
    }))
    .unwrap();
    let mut config = serde_json::json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"],
    });
    config["schedule"]["control"]["dt_scope"] = "shard".into();
    // Explicit recording is possible even without an adjoint in the run config.
    let loaded = load_plan_with::<f64>(&dir, &data).unwrap();
    let shard = RunConfig::from_value(&config).unwrap();
    let forward = RunSpec::with_problem(loaded.problem, &shard, lp.tspan, None).unwrap();
    let mut u = forward.u0();
    let err = forward
        .macro_step(
            0,
            &mut u,
            &mut forward.schedule.initial_persist(),
            &forward.problem.p,
            lp.tspan.0,
            lp.tspan.1,
            2.0,
            None,
            Some(&mut Vec::new()),
            &mut Default::default(),
        )
        .err()
        .unwrap();
    assert!(err.to_string().contains("gridded parameters"), "{err}");
    assert_eq!(u, forward.u0());

    // The gradient itself keeps each shard's own elements only.
    config["adjoint"] = rc["adjoint"].clone();
    let shard = RunConfig::from_value(&config).unwrap();
    let loaded = load_plan_with::<f64>(&dir, &data).unwrap();
    RunSpec::with_problem(loaded.problem, &shard, lp.tspan, None).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &rcrun, lp.tspan, None)
        .unwrap_or_else(|e| panic!("run spec: {e}"));
    let at = |n: &str| {
        spec.problem
            .param_names
            .iter()
            .position(|x| x == n)
            .unwrap_or_else(|| panic!("no parameter {n}: {:?}", spec.problem.param_names))
    };
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let run = spec
        .forward(&u0, &p)
        .unwrap_or_else(|e| panic!("forward: {e}"));
    let g = spec.gradient(&run, &p).unwrap();
    let doc = gradient_json(&spec, &g);
    println!("field_source: J = {:.17e}, p̄ = {}", g.functional, doc["p"]);
    std::fs::write(work.join("field_source.gradient.json"), doc.to_string()).unwrap();
    let (k, e) = (p[at("Box.k")], p[at("Box.e")]);
    let mut total = 0.0;
    for i in 1..=4 {
        let s = g.p[at(&format!("Box.s[{i}]"))];
        let c = 1.0 + (i as f64 - 1.0) / 4.0;
        let exact = e * c * (1.0 - (-2.0 * k).exp()) / k;
        assert!(close(s, exact, 1e-8), "∂J/∂s[{i}] = {s}, exactly {exact}");
        total += s;
    }
    assert!(
        close(total, e * g.p[at("Box.e")], 1e-12),
        "Σ ∂J/∂s = {total}, e ∂J/∂e = {}",
        e * g.p[at("Box.e")]
    );
    pass(
        check_fd(&spec, &run, &g, 1e-6, &[1e-3, 1e-4, 1e-5]),
        "field_source fd",
    );
    pass(check_replay(&spec, &run, &u0, &p), "field_source replay");

    // A forcing: entry must match a data-fed parameter the run reads (the
    // model has none); a field named exactly must be one.
    let mut adj = rc["adjoint"].clone();
    adj["wrt"] = serde_json::json!(["u0", "forcing:Box.*"]);
    let rcf = RunConfig::from_value(&serde_json::json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": adj,
    }))
    .unwrap();
    let lp = load_plan_with::<f64>(&dir, &data).unwrap();
    assert!(matches!(
        RunSpec::<f64>::with_problem(lp.problem, &rcf, lp.tspan, None),
        Err(earthsci_integrator::Error::Config(e)) if e.contains("matches no data-fed parameter")
    ));
    let bad = DataOptions {
        fields: vec!["Box.k".into()],
        ..Default::default()
    };
    let err = load_plan_with::<f64>(&dir, &bad)
        .err()
        .expect("Box.k is no field");
    assert!(err.to_string().contains("Box.k"), "{err}");
}

fn plan_field_source(rc: &Value, model: &Value) -> std::collections::BTreeMap<String, Vec<u8>> {
    earthsci_integrator_planner::plan_in_memory(
        "field_source.run.json",
        &serde_json::to_vec(rc).unwrap(),
        &serde_json::to_vec(model).unwrap(),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap()
    .files()
    .unwrap()
}

fn field_source_inputs() -> (Value, Value) {
    let fixture = repo().join("tests/conformance/plans/fixtures/field_source");
    let read = |name| serde_json::from_slice(&std::fs::read(fixture.join(name)).unwrap()).unwrap();
    (read("auto.run.json"), read("model.esm"))
}

#[test]
fn gridded_field_requires_parameter_products_and_coverage() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::load_plan_files_with;
    use serde_json::json;

    let (mut rc, model) = field_source_inputs();
    let mut adjoint = rc.as_object_mut().unwrap().remove("adjoint").unwrap();
    let data = DataOptions {
        fields: vec!["Box.s".into()],
        ..Default::default()
    };
    for (products, message) in [
        (Value::Null, "does not provide vjp_p"),
        (
            json!({"functional": adjoint["functional"], "wrt": ["params:Box.e"]}),
            r#"parameter "Box.s[1]" is outside the plan's adjoint parameter axis"#,
        ),
    ] {
        if !products.is_null() {
            rc["adjoint"] = products;
        }
        let files = plan_field_source(&rc, &model);
        let lp = load_plan_files_with::<f64>(&files, &data).unwrap();
        adjoint["wrt"] = json!(["fields:Box.s"]);
        let config = RunConfig::from_value(&json!({
            "esm_integrator": rc["esm_integrator"], "model": "model.esm",
            "schedule": lp.run_config.schedule, "step": rc["step"], "adjoint": adjoint,
        }))
        .unwrap();
        let err = RunSpec::with_problem(lp.problem, &config, lp.tspan, None)
            .err()
            .expect("a field-only adjoint needs compiled products for its field");
        assert!(err.to_string().contains(message), "{err}");
    }
}

#[test]
fn gridded_field_cannot_also_be_a_host_array() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::load_plan_with_array_inputs;

    let fixture = repo().join("tests/conformance/plans/fixtures/field_source/auto.golden");
    let data = DataOptions {
        fields: vec!["Box.*".into()],
        ..Default::default()
    };
    let err = load_plan_with_array_inputs::<f64, _>(&fixture, &data, ["Box.s"])
        .err()
        .expect("the same field cannot be bound through p and the host setter");
    assert!(
        err.to_string().contains("field Box.s is held in p"),
        "{err}"
    );
}

#[test]
fn gridded_field_rosenbrock_parameter_products() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::load_plan_files_with;
    use serde_json::json;

    // f_i = s_i (3t - u_i), so both J and f_t depend on each s_i.
    let (mut rc, mut model) = field_source_inputs();
    model["models"]["Box"]["variables"]["s"]["default"] = json!([0.75, 1.0, 1.25, 1.5]);
    model["models"]["Box"]["equations"][0]["rhs"]["expr"] = json!({
        "op": "*", "args": [
            {"op": "index", "args": ["s", "i"]},
            {"op": "-", "args": [
                {"op": "*", "args": [3.0, "t"]}, {"op": "index", "args": ["u", "i"]}
            ]}
        ]
    });
    rc["step"]["dt"] = json!(0.5);
    rc["schedule"]["alg"] = json!("Rodas4");
    rc["schedule"]["dt"] = json!("step");
    rc["adjoint"]["wrt"] = json!(["fields:Box.s"]);
    let files = plan_field_source(&rc, &model);
    for product in ["hess_p", "ft_vjp_p"] {
        assert!(files.contains_key(&format!("derived/source.{product}.esm")));
    }
    let data = DataOptions {
        fields: vec!["Box.s".into()],
        ..Default::default()
    };
    let lp = load_plan_files_with::<f64>(&files, &data).unwrap();
    let config = RunConfig::from_value(&json!({
        "esm_integrator": rc["esm_integrator"], "model": "model.esm",
        "schedule": lp.run_config.schedule, "step": rc["step"], "adjoint": rc["adjoint"],
    }))
    .unwrap();
    let spec = RunSpec::with_problem(lp.problem, &config, lp.tspan, None).unwrap();
    assert_eq!(spec.wrt_p.iter().filter(|&&selected| selected).count(), 4);
    let p = &spec.problem.p;
    let run = spec.forward(&spec.u0(), p).unwrap();
    let g = spec.gradient(&run, p).unwrap();
    pass(
        check_fd(&spec, &run, &g, 1e-7, &[1e-4, 1e-5]),
        "Rodas4 gridded field frozen-tape differences",
    );
}
