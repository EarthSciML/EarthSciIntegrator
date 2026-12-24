//! Gradients with respect to forcing data (spec/adjoint.md §6.3, D286):
//! reseact_mini's two-record surface temperature `Mini.TS`, planned by the
//! Rust planner from the planner fixtures, run, and differentiated per
//! provider record. The records are the hourly ones whose blend the run
//! reads, the tape records them, the gradients are written for the
//! comparison with Julia's, and, with Zarr output, the stores hold the
//! in-memory gradients bit for bit. The `initial_condition` fixture's
//! `ic` equation reads a parameter, a field and data, whose gradients then
//! include the initial condition's part (spec/adjoint.md §6.2, D287).
//!
//! The record times come from EarthSciAST's `DataProvider::sample_times`,
//! which only the `sample-record-times` feature uses.
#![cfg(feature = "sample-record-times")]

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::tape::Tape;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const TSPAN: (f64, f64) = (82500.0, 83400.0);

type Ran = (
    RunSpec<f64>,
    earthsci_integrator::adjoint::Gradient,
    Tape,
    Value,
);

/// Plans fixture `case` of reseact_mini (with `output` as `adjoint.output`
/// when given) into `work`, loads it with its data, runs it forward and
/// takes its gradient.
fn forcing_run(work: &Path, case: &str, output: Option<&Path>) -> Ran {
    let r = fixture_run(work, "reseact_mini", case, TSPAN, output, |_, p| p);
    assert!(r.0.wrt_forcing.contains(&"Mini.TS".to_string()));
    r
}

/// [`forcing_run`] of fixture `fixture`, over `tspan`, with the parameters
/// `params` gives from the run spec and the plan's.
fn fixture_run(
    work: &Path,
    fixture: &str,
    case: &str,
    tspan: (f64, f64),
    output: Option<&Path>,
    params: impl Fn(&RunSpec<f64>, Vec<f64>) -> Vec<f64>,
) -> Ran {
    let fx = repo()
        .join("tests/conformance/plans/fixtures")
        .join(fixture);
    let mut rc: Value = serde_json::from_str(
        &std::fs::read_to_string(fx.join(format!("{case}.run.json"))).unwrap(),
    )
    .unwrap();
    let model = fx
        .join(rc["model"].as_str().unwrap())
        .canonicalize()
        .unwrap();
    rc["model"] = Value::from(model.to_string_lossy().to_string());
    plan_run(work, fixture, case, rc, model, tspan, output, params)
}

/// Plans run config `rc` (its model at `model`) into `work`, loads it with
/// its data, runs it forward and takes its gradient, as [`fixture_run`].
#[allow(clippy::too_many_arguments)]
fn plan_run(
    work: &Path,
    fixture: &str,
    case: &str,
    mut rc: Value,
    model: PathBuf,
    tspan: (f64, f64),
    output: Option<&Path>,
    params: impl Fn(&RunSpec<f64>, Vec<f64>) -> Vec<f64>,
) -> Ran {
    let tag = if output.is_some() { "files" } else { "memory" };
    if let Some(out) = output {
        rc["adjoint"]["output"] = serde_json::json!({"path": out.to_string_lossy()});
    }
    let rcpath = work.join(format!("{fixture}.{case}.{tag}.run.json"));
    std::fs::write(&rcpath, rc.to_string()).unwrap();
    let dir = work.join(format!("{fixture}.{case}.{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    let opts = Options {
        time: Some(serde_json::json!({"start": tspan.0, "end": tspan.1})),
        ..Options::default()
    };
    plan(&rcpath, &opts, &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    // The fields `wrt` names, held in the problem's parameters.
    let fields: Vec<String> = rc["adjoint"]["wrt"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w.as_str()?.strip_prefix("fields:").map(String::from))
        .collect();
    let data = DataOptions {
        model: Some(model),
        cache_dir: Some(work.join("esio-cache")),
        fields,
        ..Default::default()
    };
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    let mut adj = rc["adjoint"].clone();
    adj.as_object_mut().unwrap().remove("output");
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
    .unwrap_or_else(|e| panic!("{case}: run spec: {e}"));
    let u0 = spec.u0();
    let p = params(&spec, spec.problem.p.clone());
    let run = spec
        .forward(&u0, &p)
        .unwrap_or_else(|e| panic!("{case}: forward: {e}"));
    let g = spec
        .gradient(&run, &p)
        .unwrap_or_else(|e| panic!("{case}: gradient: {e}"));
    (spec, g, run.tape.clone(), pj)
}

/// The comparison document of gradient `g` (tools/compare_forcing.py).
fn compare_doc(spec: &RunSpec<f64>, g: &earthsci_integrator::adjoint::Gradient) -> Value {
    serde_json::json!({
        "J": g.functional,
        "u0": g.u0,
        "p": spec.problem.param_names.iter().zip(&g.p).zip(&spec.wrt_p)
            .filter(|(_, &w)| w)
            .map(|((n, v), _)| (n.clone(), Value::from(*v)))
            .collect::<serde_json::Map<_, _>>(),
        "forcing": g.forcing.iter().map(|(n, recs)| {
            (n.clone(), Value::from(recs.iter().map(|(t, v)| serde_json::json!({"t": t, "values": v})).collect::<Vec<_>>()))
        }).collect::<serde_json::Map<_, _>>(),
    })
}

fn write_compare(work: &Path, name: &str, doc: &Value) {
    let out = std::env::var_os("FORCING_COMPARE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| work.to_path_buf());
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join(format!("rust.{name}.json")), doc.to_string()).unwrap();
}

#[test]
fn reseact_mini_surface_temperature_records() {
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_adjoint");
    std::fs::create_dir_all(&work).unwrap();
    for case in ["adjoint_forcing", "adjoint_forcing_rosenbrock"] {
        let (spec, g, tape, _) = forcing_run(&work, case, None);
        let recs = &g.forcing["Mini.TS"];
        let times: Vec<f64> = recs.iter().map(|r| r.0).collect();
        // The blend of 22:00–23:00 at t₀ = 22:55 and 23:00–24:00 after the
        // 23:00 refresh: three hourly records.
        assert_eq!(times, [79200.0, 82800.0, 86400.0], "{case}");
        for (t, v) in recs {
            assert_eq!(v.len(), 24, "{case}: record {t}");
            assert!(v.iter().all(|x| x.is_finite()), "{case}: record {t}");
        }
        assert!(
            recs.iter().any(|(_, v)| v.iter().any(|&x| x != 0.0)),
            "{case}: every record is zero"
        );
        // The tape records the epochs, and they read back.
        assert!(!tape.epochs.is_empty(), "{case}");
        assert_eq!(tape.epochs[0].t, TSPAN.0);
        assert_eq!(tape.epochs[0].records["Mini.TS"], [79200.0, 82800.0]);
        let back = Tape::from_jsonl(&tape.to_jsonl()).unwrap();
        assert_eq!(back.epochs, tape.epochs);
        // For the comparison with Julia's (tools/compare_forcing.py).
        write_compare(&work, case, &compare_doc(&spec, &g));
    }
}

/// spec/adjoint.md §6.2 (D287): `ic(u) = c s + g + 1e4 F_k[1]` reads the
/// scalar parameter `Decay.c`, the field `Decay.g` and both data-fed
/// parameters; the gradients include the initial condition's part, except
/// from a caller's parameters, which the run takes as given.
#[test]
fn initial_condition_reads_the_gradient() {
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_adjoint_ic");
    std::fs::create_dir_all(&work).unwrap();
    const IC_TSPAN: (f64, f64) = (81000.0, 91800.0);
    for case in ["auto", "fields_only"] {
        let (spec, g, _, pj) =
            fixture_run(&work, "initial_condition", case, IC_TSPAN, None, |_, p| p);
        assert!(pj["initial_condition"]["vjp"].is_object(), "{case}");
        assert!(spec.problem.initial_condition.is_some(), "{case}");
        let at = |n: &str| {
            spec.problem
                .param_names
                .iter()
                .position(|x| x == n)
                .unwrap()
        };
        let field: Vec<f64> = (1..=3).map(|i| g.p[at(&format!("Decay.g[{i}]"))]).collect();
        // ∂u₀/∂g = I: the field's gradient is the initial state's.
        for (a, b) in field.iter().zip(&g.u0) {
            assert!(
                (a - b).abs() <= 1e-14 * b.abs(),
                "{case}: {field:?} against {:?}",
                g.u0
            );
        }
        if case == "auto" {
            let times: Vec<f64> = g.forcing["Decay.F_k"].iter().map(|r| r.0).collect();
            assert_eq!(times, [79200.0, 82800.0, 86400.0, 90000.0, 93600.0]);
            assert!(g.p[at("Decay.c")] != 0.0);
        } else {
            assert!(g.forcing.is_empty());
        }
        write_compare(
            &work,
            &format!("initial_condition.{case}"),
            &compare_doc(&spec, &g),
        );
        // From a caller's parameters the run takes its initial state as
        // given: the field, which only the ic equation reads, gets nothing.
        let (spec, g, _, _) = fixture_run(
            &work,
            "initial_condition",
            case,
            IC_TSPAN,
            None,
            |s, mut p| {
                let k = s
                    .problem
                    .param_names
                    .iter()
                    .position(|x| x == "Decay.g[1]")
                    .unwrap();
                p[k] += 1e-3;
                p
            },
        );
        let k = spec
            .problem
            .param_names
            .iter()
            .position(|x| x == "Decay.g[1]")
            .unwrap();
        assert_eq!(g.p[k], 0.0, "{case}: from a caller's parameters");
    }
}

/// An operator with switching surfaces, `u' = -s F u (1 + 2 [u < 0.6])` per
/// cell on data_decay: the step that ends on a surface takes its mode's
/// shifted forcing products (spec/methods.md §16.7, D254). The gradients
/// are written for the comparison with Julia's.
#[test]
fn switching_surfaces_take_shifted_forcing_products() {
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_adjoint_switching");
    std::fs::create_dir_all(&work).unwrap();
    let toys = repo()
        .join("tests/conformance/toys")
        .canonicalize()
        .unwrap();
    let mut doc: Value =
        serde_json::from_str(&std::fs::read_to_string(toys.join("data_decay.esm")).unwrap())
            .unwrap();
    for src in doc["data_sources"].as_object_mut().unwrap().values_mut() {
        let u = src["source"]["url_template"].as_str().unwrap();
        src["source"]["url_template"] = Value::from(toys.join(u).to_string_lossy().to_string());
    }
    let eq = &mut doc["models"]["Decay"]["equations"][1]["rhs"]["values"][0];
    let mode = serde_json::json!({"op": "ifelse", "args": [
        {"op": "<", "args": [{"op": "index", "args": ["Decay.u", "i"]}, 0.6]}, 3, 1]});
    eq["expr"] = serde_json::json!({"op": "*", "args": [mode, eq["expr"].clone()]});
    let model = work.join("data_decay_switching.esm");
    std::fs::write(&model, doc.to_string()).unwrap();
    for alg in ["Tsit5", "Rosenbrock23"] {
        let rc = serde_json::json!({
            "esm_integrator": "0.1.0", "model": model.to_string_lossy(),
            "operators": {"decay": {"select": {"components": "Decay"}}},
            "schedule": {"leaf": "decay", "alg": alg,
                "control": {"reltol": 1e-8, "abstol": 1e-12, "dt_scope": "global"}},
            "step": {"dt": 3600, "hit": ["forcing_refresh", "output"]},
            "adjoint": {"functional": {"sum": "Decay.u", "over": "final"},
                "wrt": ["u0", "forcing:Decay.*"]},
        });
        let (spec, g, _, _) = plan_run(
            &work,
            "switching",
            alg,
            rc,
            model.clone(),
            (81000.0, 91800.0),
            None,
            |_, p| p,
        );
        let times: Vec<f64> = g.forcing["Decay.F_k"].iter().map(|r| r.0).collect();
        assert_eq!(
            times,
            [79200.0, 82800.0, 86400.0, 90000.0, 93600.0],
            "{alg}"
        );
        write_compare(&work, &format!("switching.{alg}"), &compare_doc(&spec, &g));
    }
}

/// data_decay (`u' = -s F u`, linear in the state) on a linearized
/// implicit step (spec/adjoint.md §4.2 with one stage, D166, D43): its
/// reverse step takes the operator's second-order products, the forcing
/// one too, with a parameter in `wrt` `hess_p`, and for `u' = -s F u²`
/// `hess_u`. The forcing gradient matches a central difference of the
/// forward run, so it fails without the forcing Hessian. Each case is planned
/// by the Rust planner, run and differentiated; the plan has the forcing
/// Hessian and every record's gradient lowers `J`.
#[test]
fn linearized_implicit_steps_take_second_order_forcing_products() {
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_adjoint_linearized");
    std::fs::create_dir_all(&work).unwrap();
    let toys = repo()
        .join("tests/conformance/toys")
        .canonicalize()
        .unwrap();
    let mut doc: Value =
        serde_json::from_str(&std::fs::read_to_string(toys.join("data_decay.esm")).unwrap())
            .unwrap();
    for src in doc["data_sources"].as_object_mut().unwrap().values_mut() {
        let u = src["source"]["url_template"].as_str().unwrap();
        src["source"]["url_template"] = Value::from(toys.join(u).to_string_lossy().to_string());
    }
    // The rate is the records' blend plus a parameter b, 0: since the
    // blend's weights sum to 1, b moves every record by the same amount,
    // so dJ/db, by central differences of the forward run, is the sum of
    // every record's gradient.
    doc["models"]["Decay"]["variables"]["b"] =
        serde_json::json!({"type": "parameter", "units": "1/s", "default": 0.0});
    let prod = &mut doc["models"]["Decay"]["equations"][1]["rhs"]["values"][0]["expr"]["args"][0];
    let blend = prod["args"][1].clone();
    assert_eq!(blend["op"], "+");
    prod["args"][1] = serde_json::json!({"op": "+", "args": [blend, "Decay.b"]});
    let linear = work.join("data_decay.esm");
    std::fs::write(&linear, doc.to_string()).unwrap();
    // u' = -s F u²: not linear in the state, so also hess_u.
    let prod = &mut doc["models"]["Decay"]["equations"][1]["rhs"]["values"][0]["expr"]["args"][0];
    let u = serde_json::json!({"op": "index", "args": ["Decay.u", "i"]});
    assert_eq!(prod["args"].as_array().unwrap().last(), Some(&u));
    prod["args"].as_array_mut().unwrap().push(u);
    let square = work.join("data_decay_square.esm");
    std::fs::write(&square, doc.to_string()).unwrap();
    let wrts = [
        serde_json::json!(["u0", "forcing:Decay.*"]),
        serde_json::json!(["forcing:Decay.F_k"]),
        serde_json::json!(["u0", "params:Decay.dtrec", "forcing:Decay.*"]),
    ];
    for alg in ["BackwardEuler", "IMEXEuler"] {
        for (k, wrt) in wrts.iter().enumerate() {
            for (model, nonlinear) in [(&linear, false), (&square, true)] {
                let mut schedule = serde_json::json!({"leaf": "decay", "alg": alg, "dt": 900,
                    "implicit_solve": "linearized", "control": {"dt_scope": "global"}});
                if alg == "IMEXEuler" {
                    schedule["imex"] = serde_json::json!({"implicit": ["decay"]});
                }
                let rc = serde_json::json!({
                    "esm_integrator": "0.1.0", "model": model.to_string_lossy(),
                    "operators": {"decay": {"select": {"components": "Decay"}}},
                    "schedule": schedule,
                    "step": {"dt": 3600, "hit": ["forcing_refresh", "output"]},
                    "adjoint": {"functional": {"sum": "Decay.u", "over": "final"}, "wrt": wrt},
                });
                let case = format!("{alg}.{k}.{}", if nonlinear { "square" } else { "linear" });
                let run = |tag: &str, db: f64| {
                    plan_run(
                        &work,
                        "linearized",
                        &format!("{case}{tag}"),
                        rc.clone(),
                        model.clone(),
                        (81000.0, 91800.0),
                        None,
                        move |spec, mut p| {
                            let ib = spec
                                .problem
                                .param_names
                                .iter()
                                .position(|n| n == "Decay.b")
                                .unwrap();
                            p[ib] += db;
                            p
                        },
                    )
                };
                let (_, g, _, pj) = run("", 0.0);
                let op = &pj["operators"]["decay"];
                assert!(op["hess_forcing"].is_object(), "{case}");
                // One stage pair: a linearized step is one stage.
                assert_eq!(
                    op["hess_forcing"]["mu"].as_array().map(Vec::len),
                    Some(1),
                    "{case}"
                );
                assert_eq!(op["hess_u"].is_object(), nonlinear, "{case}");
                assert_eq!(op["hess_p"].is_object(), k == 2, "{case}");
                assert!(op["ft_vjp_forcing"].is_null(), "{case}");
                let recs = &g.forcing["Decay.F_k"];
                let times: Vec<f64> = recs.iter().map(|r| r.0).collect();
                assert_eq!(
                    times,
                    [79200.0, 82800.0, 86400.0, 90000.0, 93600.0],
                    "{case}"
                );
                assert!(
                    recs.iter().all(|r| r.1.iter().all(|&x| x < 0.0)),
                    "{case}: {recs:?}"
                );
                // The forcing gradient against the directional derivative.
                let eps = 1e-8;
                let jp = run(".plus", eps).1.functional;
                let jm = run(".minus", -eps).1.functional;
                let fd = (jp - jm) / (2.0 * eps);
                let adj: f64 = recs.iter().flat_map(|r| r.1.iter()).sum();
                assert!(
                    (adj - fd).abs() <= 1e-6 * fd.abs(),
                    "{case}: records' sum {adj} against central difference {fd}"
                );
            }
        }
    }
}

/// Data that only an `ic` equation reads (D287): the initial_condition
/// fixture with the right-hand side's `s` replaced by 1, so only
/// `ic(u) = c s + g + 1e4 F_k[1]` reads `s`. `forcing:` in `wrt` takes it,
/// and its one record's gradient is `c ū0`, the initial condition's term
/// alone.
#[test]
fn data_only_the_initial_condition_reads() {
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_adjoint_ic_only");
    std::fs::create_dir_all(&work).unwrap();
    let fx = repo().join("tests/conformance/plans/fixtures/initial_condition");
    let mut doc: Value =
        serde_json::from_str(&std::fs::read_to_string(fx.join("model.esm")).unwrap()).unwrap();
    for src in doc["data_sources"].as_object_mut().unwrap().values_mut() {
        let u = src["source"]["url_template"].as_str().unwrap();
        // The template's directory: its file name is a pattern.
        let (dir, file) = u.rsplit_once('/').unwrap();
        let dir = fx.join(dir).canonicalize().unwrap();
        src["source"]["url_template"] = Value::from(format!("{}/{file}", dir.display()));
    }
    let eq = &mut doc["models"]["Decay"]["equations"][1]["rhs"]["values"][0]["expr"]["args"][0];
    assert_eq!(
        eq["args"][0],
        serde_json::json!({"op": "index", "args": ["Decay.s", "i"]})
    );
    eq["args"][0] = Value::from(1.0);
    let model = work.join("model.esm");
    std::fs::write(&model, doc.to_string()).unwrap();
    let mut rc: Value =
        serde_json::from_str(&std::fs::read_to_string(fx.join("auto.run.json")).unwrap()).unwrap();
    rc["model"] = Value::from(model.to_string_lossy().to_string());
    rc["adjoint"]["wrt"] = serde_json::json!(["u0", "params:Decay.c", "forcing:Decay.s"]);
    let (spec, g, _, _) = plan_run(
        &work,
        "initial_condition",
        "ic_only",
        rc.clone(),
        model.clone(),
        (81000.0, 91800.0),
        None,
        |_, p| p,
    );
    let c = spec.problem.p[spec
        .problem
        .param_names
        .iter()
        .position(|x| x == "Decay.c")
        .unwrap()];
    // The initial-condition document reads `s` as data (§6.15), as the
    // initial state does, though no operator reads it.
    let initial: Value = serde_json::from_str(
        &std::fs::read_to_string(
            work.join("initial_condition.ic_only.memory/derived/initial-condition.rhs.esm"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        initial["models"]["Decay"]["variables"]["s"]["update"]["source"],
        "Scale"
    );
    assert!(initial["data_sources"].get("Scale").is_some());
    let recs = &g.forcing["Decay.s"];
    assert_eq!(recs.len(), 1);
    for (got, u0bar) in recs[0].1.iter().zip(&g.u0) {
        assert!(
            (got - c * u0bar).abs() <= 1e-14 * (c * u0bar).abs(),
            "{recs:?}"
        );
    }
    write_compare(&work, "initial_condition.ic_only", &compare_doc(&spec, &g));
    // The same run with respect to c alone: no forcing product reads s, and
    // ∂u0/∂c is still s as the provider gives it, (1, 1.25, 1.5), not its
    // declared default 1.
    rc["adjoint"]["wrt"] = serde_json::json!(["u0", "params:Decay.c"]);
    let (spec2, g2, _, _) = plan_run(
        &work,
        "initial_condition",
        "ic_only_params",
        rc.clone(),
        model.clone(),
        (81000.0, 91800.0),
        None,
        |_, p| p,
    );
    assert_eq!(spec2.u0(), spec.u0());
    assert_eq!(g2.functional, g.functional);
    assert_eq!(g2.u0, g.u0);
    let ic = spec
        .problem
        .param_names
        .iter()
        .position(|x| x == "Decay.c")
        .unwrap();
    let want: f64 = [1.0, 1.25, 1.5].iter().zip(&g.u0).map(|(s, u)| s * u).sum();
    assert!(
        (g2.p[ic] - want).abs() <= 1e-14 * want.abs(),
        "{} against {want}",
        g2.p[ic]
    );
    assert!((g2.p[ic] - g.p[ic]).abs() <= 1e-14 * want.abs());

    // With respect to c alone, as the review's case: the parameter product
    // still needs Scale's samples, though no forcing output reads them.
    rc["adjoint"]["wrt"] = serde_json::json!(["params:Decay.c"]);
    let (params, grad, _, _) = plan_run(
        &work,
        "initial_condition",
        "params_only",
        rc.clone(),
        model.clone(),
        (81000.0, 91800.0),
        None,
        |_, p| p,
    );
    let k = params
        .problem
        .param_names
        .iter()
        .position(|n| n == "Decay.c")
        .unwrap();
    let expected: f64 = g.u0.iter().zip([1.0, 1.25, 1.5]).map(|(a, s)| a * s).sum();
    assert!((grad.p[k] - expected).abs() <= 1e-14 * expected.abs());

    // With no evolution equations the IC owns the run's only timeline.
    let decay = &mut doc["models"]["Decay"];
    decay["equations"][1]["rhs"] = Value::from(0);
    let empty = work.join("empty.esm");
    std::fs::write(&empty, doc.to_string()).unwrap();
    rc["model"] = Value::from(empty.to_string_lossy().to_string());
    rc.as_object_mut().unwrap().remove("operators");
    rc["step"]["dt"] = Value::from(1800);
    rc["schedule"] = serde_json::json!({"sequence": []});
    rc["adjoint"]["wrt"] = serde_json::json!(["forcing:Decay.s"]);
    let (_, grad, tape, _) = plan_run(
        &work,
        "initial_condition",
        "empty",
        rc,
        empty,
        (81000.0, 91800.0),
        None,
        |_, p| p,
    );
    assert!(!tape.epochs.is_empty());
    assert_eq!(grad.forcing["Decay.s"][0].1, vec![c; 3]);
}

/// The planner fixture `initial_data` (D226, D287): no operator, and
/// `ic(u[i]) = c s[i] g[i]` with `s` fed by data (1, 1.25, 1.5; default
/// 1), `c` = 2, `g` = 0.5. `J = Σ u(t_f) = Σ c s g`, so `∂J/∂c = Σ s g =
/// 1.875`, `∂J/∂g = c s` and `∂J/∂s = c g`, each with the provider's `s`,
/// whichever of them `wrt` names. The gradients are written for the
/// comparison with Julia's.
#[test]
fn initial_data_without_operators() {
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_adjoint_initial_data");
    std::fs::create_dir_all(&work).unwrap();
    let (s, c, gv) = ([1.0, 1.25, 1.5], 2.0, 0.5);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-15 * b.abs().max(1.0);
    for case in ["all", "params_only", "fields_only"] {
        let (spec, g, _, _) =
            fixture_run(&work, "initial_data", case, (0.0, 3600.0), None, |_, p| p);
        let u0 = spec.u0();
        assert_eq!(u0.len(), 3, "{case}");
        for (x, si) in u0.iter().zip(&s) {
            assert!(close(*x, c * si * gv), "{case}: u0 {u0:?}");
        }
        let want_j: f64 = s.iter().map(|x| c * x * gv).sum();
        assert!(close(g.functional, want_j), "{case}: J {}", g.functional);
        let at = |n: &str| {
            spec.problem
                .param_names
                .iter()
                .position(|x| x == n)
                .unwrap()
        };
        let names: Vec<String> = serde_json::from_str::<Value>(
            &std::fs::read_to_string(
                repo()
                    .join("tests/conformance/plans/fixtures/initial_data")
                    .join(format!("{case}.run.json")),
            )
            .unwrap(),
        )
        .unwrap()["adjoint"]["wrt"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        if names.iter().any(|x| x == "params:Store.c") {
            let want: f64 = s.iter().map(|x| x * gv).sum();
            assert!(
                close(g.p[at("Store.c")], want),
                "{case}: {}",
                g.p[at("Store.c")]
            );
        }
        if names.iter().any(|x| x == "fields:Store.g") {
            for (i, si) in s.iter().enumerate() {
                let got = g.p[at(&format!("Store.g[{}]", i + 1))];
                assert!(close(got, c * si), "{case}: g[{}] {got}", i + 1);
            }
        }
        if names.iter().any(|x| x == "forcing:Store.s") {
            let recs = &g.forcing["Store.s"];
            assert_eq!(recs.len(), 1, "{case}");
            for &x in &recs[0].1 {
                assert!(close(x, c * gv), "{case}: {recs:?}");
            }
        }
        write_compare(
            &work,
            &format!("initial_data.{case}"),
            &compare_doc(&spec, &g),
        );
    }
}

/// The stores of `adjoint.output` hold the in-memory gradients bit for bit,
/// and an existing store is refused.
#[cfg(feature = "zarr-output")]
#[test]
fn reseact_mini_gradient_stores() {
    use earthsciio::{read_output_manifest, read_record, Region, TypedVec};
    use std::sync::Arc;
    use zarrs::filesystem::FilesystemStore;
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_adjoint_stores");
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let out = work.join("grads");
    let (_, files, _, pj) = forcing_run(&work, "adjoint_forcing", Some(&out));
    assert!(files.forcing.is_empty());
    let (_, mem, _, _) = forcing_run(&work, "adjoint_forcing", None);
    let go = &pj["gradient_output"];
    let stores = go["stores"].as_object().unwrap();
    assert_eq!(stores.len(), 1);
    let (_, st) = stores.iter().next().unwrap();
    let path = Path::new(go["path"].as_str().unwrap()).join(st["path"].as_str().unwrap());
    let store = Arc::new(FilesystemStore::new(&path).unwrap());
    let manifest = read_output_manifest(store.as_ref()).unwrap();
    let recs = &mem.forcing["Mini.TS"];
    assert_eq!(manifest["n_records"].as_u64().unwrap() as usize, recs.len());
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(path.join("Mini.TS").join("zarr.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(meta["attributes"]["absent_record_fill"], "NaN");
    assert_eq!(meta["attributes"]["model_variable"], "Mini.TS");
    assert_eq!(meta["attributes"]["records_per_sample"], 2);
    let shape: Vec<usize> = meta["shape"].as_array().unwrap()[1..]
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    for (i, (t, v)) in recs.iter().enumerate() {
        let time = read_record(store.clone(), "time", i as u64, &Region::default()).unwrap();
        assert!(matches!(time, TypedVec::F64(x) if x == [*t]));
        let TypedVec::F64(data) =
            read_record(store.clone(), "Mini.TS", i as u64, &Region::default()).unwrap()
        else {
            panic!("a float64 record")
        };
        // The file is row-major over the record's index sets; the memory
        // result column-major.
        let col: Vec<f64> = ndarray::ArrayViewD::from_shape(ndarray::IxDyn(&shape), &data)
            .unwrap()
            .t()
            .iter()
            .copied()
            .collect();
        assert!(
            col.iter().zip(v).all(|(a, b)| a.to_bits() == b.to_bits()),
            "record {t}"
        );
    }
}
