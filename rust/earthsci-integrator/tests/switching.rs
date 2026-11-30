//! Switching surfaces of `ifelse` predicates (spec/methods.md §16) on the
//! toy problems of spec/toy-problems.md §1.12, as
//! julia/EarthSciIntegrator.jl/test/switching.jl tests them: issue #81's
//! sliding mode, its control that crosses once, and a trajectory that
//! leaves the surface it slides on.

use earthsci_integrator::conformance::{check_replay, Outcome};
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn conformance() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance")
}

/// `x` at each output time of the case's run config with its method
/// replaced by `alg`, and the run's replay outcome.
fn run(case: &str, alg: &str) -> (Vec<(f64, f64)>, Outcome) {
    let (xs, rep) = run_cells(case, alg);
    (xs.into_iter().map(|(t, x)| (t, x[0])).collect(), rep)
}

/// Every cell of `x` at each output time, as [`run`].
fn run_cells(case: &str, alg: &str) -> (Vec<(f64, Vec<f64>)>, Outcome) {
    let src = conformance()
        .join("switching")
        .join(format!("{case}.TRBDF2.run.json"));
    let mut rc: Value = serde_json::from_str(&std::fs::read_to_string(&src).unwrap()).unwrap();
    rc["schedule"]["alg"] = alg.into();
    let model = conformance()
        .join("switching")
        .join(rc["model"].as_str().unwrap());
    rc["model"] = model.to_str().unwrap().into();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("switching")
        .join(format!("{case}__{alg}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rcp = dir.join("run.json");
    std::fs::write(&rcp, serde_json::to_string(&rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&rcp, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{case}/{alg}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{case}/{alg}: load: {e}"));
    let js = lp.state_dofs["M.x"].clone();
    let spec = RunSpec::<f64>::with_problem(
        lp.problem,
        &lp.run_config,
        lp.tspan,
        Some(&(0..=40).map(|k| 5.0 * k as f64).collect::<Vec<_>>()),
    )
    .unwrap_or_else(|e| panic!("{case}/{alg}: run spec: {e}"));
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let fwd = spec
        .forward(&u0, &p)
        .unwrap_or_else(|e| panic!("{case}/{alg}: forward: {e}"));
    let xs: Vec<(f64, Vec<f64>)> = fwd
        .outputs
        .iter()
        .map(|(t, u)| (*t, js.iter().map(|&j| u[j]).collect()))
        .collect();
    // The outputs bit for bit, one line per output, for comparing with the
    // Julia implementation's (julia/EarthSciIntegrator.jl/test/switching.jl
    // writes the same lines). Run with `--test-threads=1`, or the lines of
    // tests running at once interleave.
    if let Ok(path) = std::env::var("SWITCHING_DUMP") {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        for (t, x) in &xs {
            let bits: Vec<String> = x.iter().map(|v| format!("{:016x}", v.to_bits())).collect();
            writeln!(f, "{case} {alg} {t:?} {}", bits.join(" ")).unwrap();
        }
    }
    if std::env::var("SWDBG").is_ok() {
        eprintln!("{case}/{alg}: {xs:?}");
        for r in &fwd.tape.records {
            eprintln!("{r:?}");
        }
    }
    let rep = check_replay(&spec, &fwd, &u0, &p);
    (xs, rep)
}

fn at(xs: &[(f64, f64)], t: f64) -> f64 {
    xs.iter()
        .find(|(s, _)| *s == t)
        .unwrap_or_else(|| panic!("no output at {t}: {xs:?}"))
        .1
}

/// The exact solutions (spec/toy-problems.md §1.12).
fn exact(case: &str, t: f64) -> f64 {
    let (a, xc) = (0.01, 1.0);
    if t <= 100.0 {
        return a * t;
    }
    match case {
        "slide" => xc,
        "cross" => xc + 10.0 * a * (t - 100.0),
        "leave" if t <= 150.0 => xc,
        "leave" => xc + 1e-4 * (t - 150.0) * (t - 150.0) / 2.0,
        _ => unreachable!(),
    }
}

/// Methods that integrate a sliding mode; a Rosenbrock method locates
/// crossings but refuses to slide (spec/methods.md §16.5). BackwardEuler
/// slides too (issue_81_slides), but accepts the first step of every
/// invocation untested (spec/methods.md §5.5), so it is left out of the
/// accuracy checks.
const METHODS: [&str; 3] = ["TRBDF2", "Kvaerno4", "Tsit5"];

#[test]
fn issue_81_slides() {
    for alg in METHODS.into_iter().chain(["BackwardEuler"]) {
        let (xs, rep) = run("slide", alg);
        // Issue #81's assertions.
        assert!((at(&xs, 50.0) - 0.5).abs() <= 1e-6 * 0.5, "{alg}: {xs:?}");
        assert!((at(&xs, 200.0) - 1.0).abs() <= 1e-3, "{alg}: {xs:?}");
        // The sliding solution stays on the surface.
        for t in [100.0, 150.0, 200.0] {
            assert!((at(&xs, t) - 1.0).abs() <= 1e-8, "{alg} at {t}: {xs:?}");
        }
        assert!(matches!(rep, Outcome::Pass(_)), "{alg}: replay {rep:?}");
    }
}

#[test]
fn control_crosses_once() {
    for alg in METHODS {
        let (xs, rep) = run("cross", alg);
        for (t, x) in &xs {
            let want = exact("cross", *t);
            assert!(
                (x - want).abs() <= 1e-7 * want.max(1.0),
                "{alg} at {t}: {x} vs {want}"
            );
        }
        assert!(matches!(rep, Outcome::Pass(_)), "{alg}: replay {rep:?}");
    }
}

#[test]
fn leaves_the_surface() {
    for alg in METHODS {
        let (xs, rep) = run("leave", alg);
        for (t, x) in &xs {
            let want = exact("leave", *t);
            assert!(
                (x - want).abs() <= 1e-7 * want.max(1.0),
                "{alg} at {t}: {x} vs {want}"
            );
        }
        assert!(matches!(rep, Outcome::Pass(_)), "{alg}: replay {rep:?}");
    }
}

/// A Rosenbrock leaf locates a crossing, and refuses a sliding mode: it
/// would need the exact Jacobian and time derivative of the sliding field
/// (spec/methods.md §16.5).
#[test]
fn rosenbrock_crosses_and_refuses_to_slide() {
    let (xs, rep) = run("cross", "Rodas4");
    for (t, x) in &xs {
        let want = exact("cross", *t);
        assert!(
            (x - want).abs() <= 1e-7 * want.max(1.0),
            "Rodas4 at {t}: {x} vs {want}"
        );
    }
    assert!(matches!(rep, Outcome::Pass(_)), "Rodas4: replay {rep:?}");
    let err =
        std::panic::catch_unwind(|| run("slide", "Rodas4")).expect_err("a sliding mode on Rodas4");
    let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(
        msg.contains("sliding mode") && msg.contains("Rosenbrock"),
        "{msg}"
    );
}

/// The exact solution of cell `c` of `switch_cells` (spec/toy-problems.md
/// §1.13).
fn exact_cell(c: usize, t: f64) -> f64 {
    match c {
        0 if t <= 100.0 => 0.01 * t,
        0 => 1.0,
        1 if t <= 125.0 => 0.008 * t,
        1 => 1.0 + 0.1 * (t - 125.0),
        2 if t <= 80.0 => 0.0125 * t,
        2 if t <= 150.0 => 1.0,
        2 => 1.0 + 5e-5 * (t - 150.0) * (t - 150.0),
        3 if t <= 175.0 => 0.02 * t,
        _ => 3.5,
    }
}

/// One switching surface per cell (spec/methods.md §16.1): the cells reach
/// their surfaces at different times; two slide at once while another
/// crosses, one leaves its surface while another slides. The switch is
/// written per cell in a `faq` and elementwise in an observed.
#[test]
fn cells_slide_cross_and_leave() {
    for case in ["cells", "cells_elementwise"] {
        for alg in METHODS {
            let (xs, rep) = run_cells(case, alg);
            for (t, x) in &xs {
                assert_eq!(x.len(), 4);
                for (c, &v) in x.iter().enumerate() {
                    let want = exact_cell(c, *t);
                    assert!(
                        (v - want).abs() <= 1e-7 * want.max(1.0),
                        "{case}/{alg} cell {c} at {t}: {v} vs {want}"
                    );
                }
            }
            assert!(
                matches!(rep, Outcome::Pass(_)),
                "{case}/{alg}: replay {rep:?}"
            );
        }
    }
}

/// Two surfaces whose sliding modes are coupled, `x = 1` and `y = x`: the
/// switch on the first moves the second's switching function. Refused
/// (spec/methods.md §16.7).
#[test]
fn coupled_sliding_is_refused() {
    let err = std::panic::catch_unwind(|| run("coupled", "TRBDF2")).expect_err("coupled sliding");
    let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(msg.contains("coupled"), "{msg}");
}
