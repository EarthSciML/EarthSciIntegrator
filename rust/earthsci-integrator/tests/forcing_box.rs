//! The boxes of forcing products (spec/plan.md §6.6, D286): the planner
//! writes each forcing output over the box of the buffer the operator can
//! write, and the runtime adds it there. The `forcing_box` fixture reads an
//! hourly field at cells 3–5 (operator `a`), at the grid's last cells
//! 10–12 (`b`) and through a wrapped index (`c`, whose box is the whole
//! grid); the records keep the data's full shape, zero where no operator
//! reads. The elements a call adds do not grow with the data grid.
//!
//! The record times come from EarthSciAST's `DataProvider::sample_times`,
//! which only the `sample-record-times` feature uses.
#![cfg(feature = "sample-record-times")]

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::field_work::{counts, set_enabled};
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const TSPAN: (f64, f64) = (79200.0, 90000.0);

/// The work counts are process-wide, so the tests of this file run one at
/// a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/forcing_box")
        .canonicalize()
        .unwrap()
}

/// The fixture's model, its data template made absolute.
fn model() -> Value {
    let fx = fixture();
    let mut doc: Value =
        serde_json::from_str(&std::fs::read_to_string(fx.join("model.esm")).unwrap()).unwrap();
    for src in doc["data_sources"].as_object_mut().unwrap().values_mut() {
        let u = src["source"]["url_template"].as_str().unwrap();
        let (dir, file) = u.rsplit_once('/').unwrap();
        let dir = fx.join(dir).canonicalize().unwrap();
        src["source"]["url_template"] = Value::from(format!("{}/{file}", dir.display()));
    }
    doc
}

fn rc(case: &str) -> Value {
    serde_json::from_str(
        &std::fs::read_to_string(fixture().join(format!("{case}.run.json"))).unwrap(),
    )
    .unwrap()
}

struct Ran {
    spec: RunSpec<f64>,
    g: earthsci_integrator::adjoint::Gradient,
    plan: Value,
    /// The work counted while the gradient was taken.
    work: earthsci_integrator::planned::field_work::Counts,
}

/// Plans `rc` on `model` into `work/<tag>`, loads it with its data, runs it
/// forward and takes its gradient.
fn run(work: &Path, tag: &str, model: &Value, rc: Value) -> Ran {
    run_over(work, tag, model, rc, TSPAN)
}

/// [`run`] over `tspan`.
fn run_over(work: &Path, tag: &str, model: &Value, mut rc: Value, tspan: (f64, f64)) -> Ran {
    let dir = work.join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mpath = dir.join("model.esm");
    std::fs::write(&mpath, model.to_string()).unwrap();
    rc["model"] = Value::from(mpath.to_string_lossy().to_string());
    let rcpath = dir.join("run.json");
    std::fs::write(&rcpath, rc.to_string()).unwrap();
    let pdir = dir.join("plan");
    let opts = Options {
        time: Some(json!({"start": tspan.0, "end": tspan.1})),
        ..Options::default()
    };
    plan(&rcpath, &opts, &AstDiffBands)
        .and_then(|p| p.write(&pdir))
        .unwrap_or_else(|e| panic!("{tag}: plan: {e}"));
    let data = DataOptions {
        model: Some(mpath),
        cache_dir: Some(work.join("esio-cache")),
        ..Default::default()
    };
    let lp = load_plan_with::<f64>(&pdir, &data).unwrap_or_else(|e| panic!("{tag}: load: {e}"));
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(pdir.join("plan.json")).unwrap()).unwrap();
    let rcrun = RunConfig::from_value(&json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": rc["adjoint"],
    }))
    .unwrap();
    let spec = RunSpec::<f64>::with_problem_and_tstops(
        lp.problem,
        &rcrun,
        tspan,
        None,
        lp.timeline.refresh_times(),
    )
    .unwrap_or_else(|e| panic!("{tag}: run spec: {e}"));
    let u0 = spec.u0();
    let p = spec.problem.p.clone();
    let fw = spec
        .forward(&u0, &p)
        .unwrap_or_else(|e| panic!("{tag}: forward: {e}"));
    let before = counts();
    let g = spec
        .gradient(&fw, &p)
        .unwrap_or_else(|e| panic!("{tag}: gradient: {e}"));
    let work = counts().since(before);
    Ran {
        spec,
        g,
        plan: pj,
        work,
    }
}

fn write_compare(work: &Path, name: &str, r: &Ran) {
    let doc = json!({
        "J": r.g.functional,
        "u0": r.g.u0,
        "p": r.spec.problem.param_names.iter().zip(&r.g.p).zip(&r.spec.wrt_p)
            .filter(|(_, &w)| w)
            .map(|((n, v), _)| (n.clone(), Value::from(*v)))
            .collect::<serde_json::Map<_, _>>(),
        "forcing": r.g.forcing.iter().map(|(n, recs)| {
            (n.clone(), Value::from(recs.iter().map(|(t, v)| json!({"t": t, "values": v})).collect::<Vec<_>>()))
        }).collect::<serde_json::Map<_, _>>(),
    });
    let out = std::env::var_os("FORCING_COMPARE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| work.to_path_buf());
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join(format!("rust.{name}.json")), doc.to_string()).unwrap();
}

/// The boxes the plan gives and the records' shape: operator `a` at cells
/// 3–5, `b` at the grid's last cells 10–12, `c` (a wrapped index) over the
/// whole grid; the cells no operator reads, 6–9, are zero.
#[test]
fn boxes_at_the_edge_and_unbounded() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_box");
    std::fs::create_dir_all(&work).unwrap();
    for case in ["tsit5", "rosenbrock"] {
        let r = run(&work, case, &model(), rc(case));
        let ops = &r.plan["operators"];
        let want = [
            ("a", json!({"offset": [0, 2], "shape": [2, 3]})),
            ("b", json!({"offset": [0, 9], "shape": [2, 3]})),
            ("c", json!({"offset": [0, 0], "shape": [2, 12]})),
        ];
        for (op, b) in &want {
            assert_eq!(ops[op]["vjp_forcing"]["boxes"]["Met.F"], *b, "{case}: {op}");
        }
        if case == "rosenbrock" {
            for (op, b) in &want {
                for kind in ["hess_forcing", "ft_vjp_forcing"] {
                    assert_eq!(ops[op][kind]["boxes"]["Met.F"], *b, "{case}: {op} {kind}");
                }
            }
        }
        let recs = &r.g.forcing["Met.F"];
        assert!(!recs.is_empty(), "{case}");
        for (t, v) in recs {
            assert_eq!(v.len(), 12, "{case}: record {t}");
            assert!(
                v[5..9].iter().all(|&x| x == 0.0),
                "{case}: record {t}: {v:?}"
            );
            assert!(v.iter().all(|x| x.is_finite()), "{case}: record {t}");
        }
        for cells in [2..5, 9..12, 0..2] {
            assert!(
                recs.iter()
                    .any(|(_, v)| v[cells.clone()].iter().any(|&x| x != 0.0)),
                "{case}: cells {cells:?} are zero"
            );
        }
        write_compare(&work, &format!("forcing_box.{case}"), &r);
    }
}

/// The fixture with operators `a` and `b` alone on a data grid of `n`
/// cells: both read three cells, whatever the grid.
fn on_grid(n: usize) -> (Value, Value) {
    let mut m = model();
    m["index_sets"]["gx"]["size"] = json!(n);
    let src = &mut m["data_sources"]["Field"]["source"]["url_template"];
    *src = Value::from(
        src.as_str()
            .unwrap()
            .replace("field12_", &format!("field{n}_")),
    );
    m["models"].as_object_mut().unwrap().remove("C");
    let e = &mut m["models"]["A"]["equations"][0]["rhs"]["values"][0]["expr"]["args"][1]["args"][1];
    assert_eq!(e["op"], "+");
    *e = json!({"op": "index", "args": ["B.b", "i"]});
    let mut r = rc("tsit5");
    r["operators"].as_object_mut().unwrap().remove("c");
    r["schedule"]["sequence"][0]["leaf"] = json!(["a", "b"]);
    (m, r)
}

/// The elements a reverse pass adds into the records, per output, are its
/// box's (2 records × 3 cells), not the data grid's: the same on a grid of
/// 12 cells as on one of 48.
#[test]
fn work_per_call_does_not_grow_with_the_grid() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_box_work");
    std::fs::create_dir_all(&work).unwrap();
    set_enabled(true);
    let mut seen = Vec::new();
    for n in [12, 48] {
        let (m, r) = on_grid(n);
        let before = counts();
        let ran = run(&work, &format!("grid{n}"), &m, r);
        let c = counts().since(before);
        assert!(c.forcing_outputs > 0, "grid {n}");
        assert_eq!(c.forcing_elements, 6 * c.forcing_outputs, "grid {n}: {c:?}");
        assert_eq!(ran.g.forcing["Met.F"][0].1.len(), n);
        seen.push((c.forcing_outputs, c.forcing_elements));
    }
    set_enabled(false);
    assert_eq!(seen[0], seen[1]);
}

/// A forcing output's box is checked and laid out once, when its product
/// is bound (spec/plan.md §6.6): the reverse pass adds outputs into the
/// records without checking a box again.
#[test]
fn boxes_are_checked_when_bound() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_box_bound");
    std::fs::create_dir_all(&work).unwrap();
    set_enabled(true);
    let r = run(&work, "tsit5", &model(), rc("tsit5"));
    set_enabled(false);
    assert!(r.work.forcing_outputs > 0, "{:?}", r.work);
    assert_eq!(r.work.forcing_box_checks, 0, "{:?}", r.work);
}

/// The records complete as the reverse pass passes their earliest epoch
/// (spec/adjoint.md §6.3): over 46 hours of data_decay, 47 records, each
/// record is compared with the pass's time once when it completes and
/// each completion compares at most one record that is not yet complete,
/// so the comparisons are at most the records plus the completions, not
/// the unfinished records at every completion.
#[test]
fn records_complete_without_rescanning() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("forcing_complete");
    std::fs::create_dir_all(&work).unwrap();
    let toys = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/toys")
        .canonicalize()
        .unwrap();
    let mut doc: Value =
        serde_json::from_str(&std::fs::read_to_string(toys.join("data_decay.esm")).unwrap())
            .unwrap();
    for src in doc["data_sources"].as_object_mut().unwrap().values_mut() {
        let u = src["source"]["url_template"].as_str().unwrap();
        src["source"]["url_template"] = Value::from(toys.join(u).to_string_lossy().to_string());
    }
    let rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "operators": {"decay": {"select": {"components": "Decay"}}},
        "schedule": {"leaf": "decay", "alg": "Tsit5",
            "control": {"reltol": 1e-8, "abstol": 1e-12, "dt_scope": "global"}},
        "step": {"dt": 3600, "hit": ["forcing_refresh", "output"]},
        "adjoint": {"functional": {"sum": "Decay.u", "over": "final"},
            "wrt": ["forcing:Decay.F_k"]},
    });
    set_enabled(true);
    let r = run_over(&work, "long", &doc, rc, (3600.0, 165600.0));
    set_enabled(false);
    let records = r.g.forcing["Decay.F_k"].len() as u64;
    assert_eq!(records, 47);
    assert!(r.work.forcing_completions >= 46, "{:?}", r.work);
    assert!(
        r.work.forcing_record_checks <= records + r.work.forcing_completions,
        "{:?}",
        r.work
    );
}
