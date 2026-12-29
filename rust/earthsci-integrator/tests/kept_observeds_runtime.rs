//! The kept observeds (spec/plan.md §6.12, spec/operator-interface.md §8.7,
//! D250) on the plan fixture kept_observeds: the plan made with the pass and
//! the plan made without it give the same bits, with the run's parameters
//! and with others given to a later run, which the kept values follow. The
//! observed that reads the map's parameter target is not kept. The Julia
//! counterpart is julia/EarthSciIntegrator.jl/test/kept_observeds_runtime.jl.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::{load_plan, load_plan_with_array_inputs};
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::serve::Server;
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn planned(case: &str) -> PathBuf {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/kept_observeds");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("kept_observeds_{case}"));
    let _ = std::fs::remove_dir_all(&dir);
    plan(
        &fx.join(format!("{case}.run.json")),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir))
    .unwrap_or_else(|e| panic!("plan {case}: {e}"));
    dir
}

/// Every output of a run of the plan in `dir` with the parameters `set` changed by name.
fn outputs(dir: &Path, set: &[(&str, f64)]) -> Vec<(f64, Vec<f64>)> {
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let mut p = spec.problem.p.clone();
    for (name, v) in set {
        let i = spec
            .problem
            .param_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("{name}"));
        p[i] = *v;
    }
    let first = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    // A later run with other parameters: the kept values are evaluated again.
    let run = spec.forward(&spec.u0(), &p).unwrap();
    if set.is_empty() {
        assert_eq!(first.outputs, run.outputs);
    }
    // And once more with the first ones.
    let again = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    assert_eq!(first.outputs, again.outputs);
    run.outputs
}

#[test]
fn kept_observeds_give_the_same_bits() {
    let shared = planned("shared");
    let unshared = planned("unshared");
    let plan_json = |d: &Path| -> Value {
        serde_json::from_slice(&std::fs::read(d.join("plan.json")).unwrap()).unwrap()
    };
    let (ps, pu) = (plan_json(&shared), plan_json(&unshared));
    assert_eq!(ps["kept"], serde_json::json!(["Params.k", "Params.m"]));
    assert_eq!(ps["derived"]["derived/kept.esm"]["kind"], "kept");
    assert!(pu.get("kept").is_none());
    assert!(pu["derived"].get("derived/kept.esm").is_none());
    // The readers declare the kept observeds as data and keep Params.g,
    // which reads the map target Params.s.
    let dv = std::fs::read_to_string(shared.join("derived/dv.rhs.esm")).unwrap();
    assert!(dv.contains("esm_integrator_kept"));
    let dv: Value = serde_json::from_str(&dv).unwrap();
    let vars = &dv["models"]["Params"]["variables"];
    assert_eq!(vars["k"]["type"], "parameter");
    assert_eq!(vars["g"]["type"], "unknown");

    let base = outputs(&shared, &[]);
    assert_eq!(base, outputs(&unshared, &[]));
    assert!(base.len() > 1);
    // Another value of a parameter the kept observeds read.
    let other = outputs(&shared, &[("Params.a", 0.7), ("Params.c", 0.25)]);
    assert_eq!(
        other,
        outputs(&unshared, &[("Params.a", 0.7), ("Params.c", 0.25)])
    );
    assert_ne!(other, base);
}

/// Plans `model` with `config` twice, the pass of kept observeds on and
/// off, under `dir`; returns each plan's `kept` and its run.
fn both(name: &str, model: &Value, config: &Value) -> Vec<(Value, ForwardRun<f64>)> {
    [true, false]
        .iter()
        .map(|&on| {
            let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
                .join("kept_observeds_runtime")
                .join(format!("{name}_{on}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
            let mut rc = config.clone();
            rc["model"] = json!("model.esm");
            rc["passes"] = json!({"kept_observeds": on});
            std::fs::write(dir.join("case.run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
            plan(
                &dir.join("case.run.json"),
                &Options::default(),
                &AstDiffBands,
            )
            .and_then(|p| p.write(&dir.join("plan")))
            .unwrap_or_else(|e| panic!("{name}: plan: {e}"));
            let pj: Value =
                serde_json::from_slice(&std::fs::read(dir.join("plan/plan.json")).unwrap())
                    .unwrap();
            let lp = load_plan::<f64>(&dir.join("plan")).unwrap_or_else(|e| panic!("load: {e}"));
            let spec =
                RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
            let run = spec
                .forward_with_history(&spec.u0(), &spec.problem.p)
                .unwrap_or_else(|e| panic!("{name}: forward: {e}"));
            (pj.get("kept").cloned().unwrap_or(Value::Null), run)
        })
        .collect()
}

fn recover_of(run: &ForwardRun<f64>) -> Vec<String> {
    run.tape
        .records
        .iter()
        .find_map(|r| match r {
            TapeRecord::Solve { recover, .. } => Some(recover.clone()),
            _ => None,
        })
        .expect("a solve record")
}

fn box_scaled(file: &str) -> Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_scaled")
        .join(file);
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

/// A solve whose first method fails and whose recovery fires: its
/// observed upper bound Box.zcap is kept, and the plan with the pass gives
/// the bits of the plan without it.
#[test]
fn a_recovery_fires_with_kept_observeds() {
    let runs = both(
        "recover_method",
        &box_scaled("model.esm"),
        &box_scaled("recover_method.run.json"),
    );
    assert_eq!(runs[0].0, json!(["Box.zcap"]));
    assert_eq!(runs[1].0, Value::Null);
    assert_eq!(recover_of(&runs[0].1), ["method"]);
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
}

/// A recovery that scales a parameter in place (`scale_param`): the bound
/// that reads it is not kept and is evaluated from the scaled value; the
/// scale observed Box.zscale, which does not read it, is kept.
#[test]
fn a_scale_param_recovery_with_kept_observeds() {
    let mut model = box_scaled("model.esm");
    let bx = &mut model["models"]["Box"];
    bx["variables"]["cap"] = json!({"type": "parameter", "default": 1.0});
    bx["equations"][1]["rhs"]["expr"]["args"][0] = json!({"op": "*", "args": [1.5, "cap"]});
    let mut config = box_scaled("scaled_ptc.run.json");
    config["schedule"]["method"] = json!({
        "ptc": {"dt0": 1e-6}, "scale": {"Box.z": "Box.zscale"}, "converged": {"residual": 1e-12},
        "maxiter": 2,
        "recover": [{"scale_param": "Box.cap", "by": 1.5, "max": 1}, {"method": {"newton": {}, "linesearch": "backtracking", "maxiter": 50}}]
    });
    let runs = both("scale_param", &model, &config);
    assert_eq!(runs[0].0, json!(["Box.zscale"]));
    assert_eq!(recover_of(&runs[0].1), ["scale_param", "method"]);
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
}

/// The restricted Jacobian (spec/plan.md §6.2, D257) drops the `U.u` column
/// but still needs `Params.m` for the `V.v` coefficient. With the pass, it
/// reads `Params.m` as data, as the right-hand side does (D267).
#[test]
fn a_restricted_jacobian_reads_a_kept_observed() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/kept_observeds");
    let mut model: Value =
        serde_json::from_slice(&std::fs::read(fx.join("model.esm")).unwrap()).unwrap();
    model["models"]["V"]["equations"][0]["rhs"] = json!({"op": "-", "args": [
        {"op": "-", "args": ["Params.k", {"op": "*", "args": ["Params.m", "v"]}]},
        {"op": "*", "args": ["Params.m", "U.u"]}
    ]});
    let mut config: Value =
        serde_json::from_slice(&std::fs::read(fx.join("shared.run.json")).unwrap()).unwrap();
    for leaf in config["schedule"]["sequence"].as_array_mut().unwrap() {
        if leaf.get("leaf").is_some() {
            leaf["alg"] = json!("ROS2");
            leaf["linsolve"] = json!("dense_lu");
        }
    }
    let runs = both("restricted", &model, &config);
    assert_eq!(runs[0].0, json!(["Params.k", "Params.m"]));
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("kept_observeds_runtime");
    for on in [true, false] {
        let derived = dir.join(format!("restricted_{on}/plan/derived"));
        assert!(derived.join("dv.split_jacobian.esm").exists(), "{on}");
        assert!(!derived.join("dv.jacobian.esm").exists(), "{on}");
        let split = std::fs::read_to_string(derived.join("dv.split_jacobian.esm")).unwrap();
        assert_eq!(split.contains("esm_integrator_kept"), on, "{on}");
        let split: Value = serde_json::from_str(&split).unwrap();
        assert_eq!(
            split["models"]["Params"]["variables"]["m"]["type"],
            if on { "parameter" } else { "unknown" }
        );
    }
    let rhs = std::fs::read_to_string(dir.join("restricted_true/plan/derived/dv.rhs.esm")).unwrap();
    assert!(rhs.contains("esm_integrator_kept"));
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
}

fn array_parameter_plan(id: &str) -> earthsci_integrator::planned::LoadedPlan<f64> {
    let model = json!({
        "esm": "2.1.0",
        "metadata": {"name": "kept_serve"},
        "index_sets": {"k": {"kind": "interval", "size": 3}},
        "models": {"Box": {
            "variables": {
                "x": {"type": "unknown", "shape": ["k"], "default": 1.0},
                "w": {"type": "parameter", "shape": ["k"], "default": [1.0, 2.0, 3.0]},
                "a": {"type": "parameter", "default": 0.5},
                "q": {"type": "unknown", "shape": ["k"]}
            },
            "equations": [
                {"lhs": "q", "rhs": {"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "k"}},
                    "expr": {"op": "*", "args": ["a", {"op": "index", "args": ["w", "i"]}]}}},
                {"lhs": {"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "k"}},
                    "expr": {"op": "D", "args": [{"op": "index", "args": ["x", "i"]}], "wrt": "t"}},
                 "rhs": {"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "k"}},
                    "expr": {"op": "-", "args": [{"op": "*", "args": [{"op": "index", "args": ["q", "i"]}, {"op": "index", "args": ["x", "i"]}]}]}}}
            ]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    let config = json!({
        "esm_integrator": "0.1.0",
        "operators": {"decay": {"select": {"components": "Box"}}},
        "step": {"dt": 0.25},
        "schedule": {"leaf": "decay", "alg": "ForwardEuler", "dt": "step"}
    });
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("kept_observeds_runtime")
        .join(id);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let mut rc = config.clone();
    rc["model"] = json!("model.esm");
    std::fs::write(dir.join("case.run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(
        &dir.join("case.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir.join("plan")))
    .unwrap_or_else(|e| panic!("plan: {e}"));
    let pj: Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan/plan.json")).unwrap()).unwrap();
    assert_eq!(pj["kept"], json!(["Box.q"]));
    load_plan_with_array_inputs::<f64, _>(&dir.join("plan"), &DataOptions::default(), ["Box.w"])
        .unwrap_or_else(|e| panic!("load: {e}"))
}

/// Serve mode (D218): the kept document is evaluated once per change of
/// what it reads, however often a request sets the array parameters.
#[test]
fn serve_evaluates_kept_values_once_per_change() {
    let lp = array_parameter_plan("serve");
    let timeline = lp.timeline.clone();
    let mut server = Server::new(lp).unwrap();
    let mut request = |values: Value| -> Vec<f64> {
        let values = values.as_object().cloned().unwrap();
        let (mut u, mut p) = server.initial(&values).unwrap();
        server.apply(&values, &mut u, &mut p).unwrap();
        // The same values set again within the request change nothing.
        server.apply(&values, &mut u, &mut p).unwrap();
        server
            .run(&u, &p)
            .unwrap()
            .outputs
            .last()
            .unwrap()
            .1
            .clone()
    };
    let first = request(json!({"Box.w": [2.0, 3.0, 4.0]}));
    let n1 = timeline.kept_evaluations().unwrap();
    assert!(n1 >= 1);
    let again = request(json!({"Box.w": [2.0, 3.0, 4.0]}));
    assert_eq!(first, again);
    assert_eq!(timeline.kept_evaluations().unwrap(), n1, "the same values");
    let other = request(json!({"Box.w": [1.0, 3.0, 4.0]}));
    assert_ne!(first, other);
    assert_eq!(timeline.kept_evaluations().unwrap(), n1 + 1, "one change");
    let scalar = request(json!({"Box.w": [1.0, 3.0, 4.0], "Box.a": 0.25}));
    assert_ne!(other, scalar);
    assert_eq!(timeline.kept_evaluations().unwrap(), n1 + 2, "one change");
}

#[test]
fn kept_values_refresh_recency_on_a_hit() {
    let lp = array_parameter_plan("recency");
    let timeline = lp.timeline.clone();
    let mut server = Server::new(lp).unwrap();
    let mut run = |a: f64| {
        let values = json!({"Box.a": a});
        let values = values.as_object().unwrap();
        let (mut u, mut p) = server.initial(values).unwrap();
        server.apply(values, &mut u, &mut p).unwrap();
        server.run(&u, &p).unwrap();
        timeline.kept_evaluations().unwrap()
    };
    for a in [0.1, 0.2, 0.3, 0.4] {
        run(a);
    }
    let before = run(0.1);
    assert_eq!(run(0.6), before + 1);
    assert_eq!(run(0.1), before + 1);
    assert_eq!(run(0.2), before + 2);
}

#[test]
fn kept_array_setters_publish_buffers_with_their_versions() {
    let lp = array_parameter_plan("array_setters");
    let timeline = lp.timeline.clone();
    let server = Server::new(lp).unwrap();
    let (u, p) = server.initial(&Default::default()).unwrap();
    let run = || server.run(&u, &p).unwrap().outputs.pop().unwrap().1;
    let fields = [[2.0, 3.0, 4.0], [1.0, 3.0, 4.0]];
    let expected = fields.map(|field| {
        assert!(timeline.set_array_parameter("Box.w", &field).unwrap() > 0);
        run()
    });
    assert_ne!(expected[0], expected[1]);

    let evaluations = timeline.kept_evaluations();
    assert!(timeline.set_array_parameter("Box.w", &[1.0]).is_err());
    assert_eq!(run(), expected[1]);
    assert_eq!(timeline.kept_evaluations(), evaluations);

    for _ in 0..32 {
        let start = std::sync::Barrier::new(fields.len());
        let start = &start;
        let timeline = &timeline;
        std::thread::scope(|scope| {
            for field in &fields {
                scope.spawn(move || {
                    start.wait();
                    assert!(timeline.set_array_parameter("Box.w", field).unwrap() > 0);
                });
            }
        });
        let winner = run();
        let i = expected.iter().position(|v| *v == winner).unwrap();
        // Set the other field first so a mismatch between the buffers and
        // version of the winning field would reuse the stale cache entry.
        for j in [1 - i, i] {
            timeline.set_array_parameter("Box.w", &fields[j]).unwrap();
            assert_eq!(run(), expected[j]);
        }
    }
}

fn derivatives_fixture(file: &str) -> Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/kept_observeds")
        .join(file);
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

/// The parameter names a derived document declares as fed from the kept
/// document, and the observeds it still defines.
fn kept_reads(doc: &Path) -> (Vec<String>, Vec<String>) {
    let d: Value = serde_json::from_slice(&std::fs::read(doc).unwrap()).unwrap();
    let (mut fed, mut defined) = (Vec::new(), Vec::new());
    for (m, model) in d["models"].as_object().unwrap() {
        for (n, v) in model["variables"].as_object().unwrap() {
            if v["update"]["source"] == "esm_integrator_kept" {
                fed.push(format!("{m}.{n}"));
            }
        }
        for e in model["equations"].as_array().into_iter().flatten() {
            if let Some(l) = e["lhs"].as_str() {
                defined.push(l.to_string());
            }
        }
    }
    (fed, defined)
}

/// D267: a Rosenbrock leaf's Jacobian and time-derivative documents read
/// the kept observed `Fit.k` as data, and the plans with and without the
/// pass give the same bits. `Met.T` is made a constant parameter here, so
/// the run needs no data, and `Fit.h` is kept too.
#[test]
fn derivative_documents_read_kept_observeds() {
    let mut model = derivatives_fixture("derivatives.esm");
    model["models"]["Met"]["variables"]["T"] = json!({"type": "parameter", "default": 280.0});
    model.as_object_mut().unwrap().remove("data_sources");
    let mut config = derivatives_fixture("derivatives.run.json");
    config["step"] = json!({"dt": 0.25});
    let runs = both("derivatives", &model, &config);
    assert_eq!(runs[0].0, json!(["Fit.h", "Fit.k"]));
    assert_eq!(runs[1].0, Value::Null);
    let derived = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("kept_observeds_runtime/derivatives_true/plan/derived");
    for doc in ["du.jacobian.esm", "du.time_derivative.esm"] {
        let (fed, defined) = kept_reads(&derived.join(doc));
        assert!(fed.contains(&"Fit.k".to_string()), "{doc}: {fed:?}");
        assert!(
            !defined.iter().any(|d| d == "Fit.k" || d == "Fit.h"),
            "{doc}: {defined:?}"
        );
    }
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
    assert!(runs[0].1.outputs.len() > 1);
}

/// The fixture as written: `Met.T` is fed from data that change in time, so
/// `Fit.h` is not kept and the right-hand-side and Jacobian documents still
/// define it, while `Fit.k` is read from the kept document by all three.
#[test]
fn an_observed_of_time_varying_data_is_not_kept() {
    let dir = planned("derivatives");
    let pj: Value = serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(pj["kept"], json!(["Fit.k"]));
    for doc in ["du.rhs.esm", "du.jacobian.esm", "du.time_derivative.esm"] {
        let (fed, defined) = kept_reads(&dir.join("derived").join(doc));
        assert_eq!(fed, ["Fit.k"], "{doc}");
        assert!(!fed.contains(&"Fit.h".to_string()), "{doc}");
        assert!(!defined.contains(&"Fit.k".to_string()), "{doc}");
    }
    for doc in ["du.rhs.esm", "du.jacobian.esm"] {
        assert!(
            kept_reads(&dir.join("derived").join(doc))
                .1
                .contains(&"Fit.h".to_string()),
            "{doc}"
        );
    }
}

/// D280: an observed of parameters that a document reads as build-time data
/// (an overlap envelope factor through two operator references, a join key,
/// a subscript under a join) keeps its definitions there, with what they
/// read and, for a computed envelope factor, the observeds that read it. It
/// is still kept for the document that reads it as a value.
#[test]
fn build_time_reads_keep_their_definitions() {
    let model = derivatives_fixture("build_time.esm");
    let runs = both(
        "build_time",
        &model,
        &derivatives_fixture("build_time.run.json"),
    );
    assert_eq!(runs[0].0, json!(["Grid.rate", "Grid.raw"]));
    assert_eq!(runs[1].0, Value::Null);
    let derived = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("kept_observeds_runtime/build_time_true/plan/derived");
    let (fed, defined) = kept_reads(&derived.join("du.rhs.esm"));
    assert_eq!(fed, ["Grid.rate"]);
    for n in ["raw", "px", "py", "west", "south", "east", "north", "area"] {
        assert!(defined.contains(&format!("Grid.{n}")), "{n}: {defined:?}");
    }
    let (fed, defined) = kept_reads(&derived.join("dv.rhs.esm"));
    assert_eq!(fed, ["Grid.rate", "Grid.raw"]);
    for n in ["key_src", "key_tgt", "pos"] {
        assert!(defined.contains(&format!("Grid.{n}")), "{n}: {defined:?}");
    }
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
    assert!(runs[0].1.outputs.len() > 1);
}

#[test]
fn build_time_subscript_in_operator_binding() {
    let mut model = derivatives_fixture("build_time.esm");
    let v = &mut model["models"]["V"];
    let rhs = &mut v["equations"][1]["rhs"];
    let gather = std::mem::replace(&mut rhs["expr"], json!("sample"));
    rhs["args"] = json!(["sample", "src_key", "tgt_key"]);
    rhs["join"] = json!([{"on": [["src_key", "tgt_key"]]}]);
    let body = std::mem::replace(
        rhs,
        json!({"op": "apply_operator", "args": [], "name": "gather_sum",
            "bindings": {"sample": gather, "src_key": "Grid.key_src", "tgt_key": "Grid.key_tgt"}}),
    );
    v["operators"]["gather_sum"] = json!({"defines": "gather_sum",
        "params": ["sample", "src_key", "tgt_key"], "body": body});

    let runs = both(
        "build_time_binding",
        &model,
        &derivatives_fixture("build_time.run.json"),
    );
    assert_eq!(runs[0].0, json!(["Grid.rate", "Grid.raw"]));
    let rhs = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("kept_observeds_runtime/build_time_binding_true/plan/derived/dv.rhs.esm");
    let (fed, defined) = kept_reads(&rhs);
    assert_eq!(fed, ["Grid.rate", "Grid.raw"]);
    assert!(defined.iter().any(|n| n == "Grid.pos"));
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
}
