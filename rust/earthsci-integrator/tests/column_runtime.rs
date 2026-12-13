//! The banded column solve (D131) on the column toy (spec/toy-problems.md
//! §1.12), as julia/EarthSciIntegrator.jl/test/column_runtime.jl tests it.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures")
        .join(name)
}

/// Plans `case` of toy_column_imex (its column leaf's `linsolve` replaced
/// when given), runs it.
fn run_case(case: &str, linsolve: Option<Value>) -> ForwardRun<f64> {
    run_fixture("toy_column_imex", case, linsolve)
}

/// Plans `case` of `fx` (its column leaf's `linsolve` replaced when given),
/// runs it.
fn run_fixture(fx: &str, case: &str, linsolve: Option<Value>) -> ForwardRun<f64> {
    let tag = if linsolve.is_some() {
        "dense"
    } else {
        "banded"
    };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("column_runtime")
        .join(format!("{fx}__{case}__{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(fixture(fx).join("model.esm"), dir.join("model.esm")).unwrap();
    let mut rc: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(fx).join(format!("{case}.run.json"))).unwrap(),
    )
    .unwrap();
    if let Some(ls) = linsolve {
        let sch = &mut rc["schedule"];
        let leaf = if sch.get("sequence").is_some() {
            sch["sequence"].as_array_mut().unwrap().last_mut().unwrap()
        } else {
            sch
        };
        leaf["linsolve"] = ls;
    }
    let rcpath = dir.join(format!("{case}.run.json"));
    std::fs::write(&rcpath, serde_json::to_string(&rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&rcpath, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{case}: run spec: {e}"));
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{case}: forward: {e}"));
    earthsci_integrator::conformance::check_resume(&spec, &run)
        .unwrap_or_else(|e| panic!("{case}: resume: {e}"));
    run
}

/// Runtime-created Theta leaves can leave linsolve to the default. The
/// column fixture also has a horizontal operator whose stencil crosses columns.
#[test]
fn theta_selects_blocks_from_the_restricted_jacobian() {
    use earthsci_integrator::operator::Structure;

    let run = |op: &str, solver: Option<&str>| {
        let mut plan = load_plan::<f64>(&fixture("toy_column_imex").join("rodas4.golden")).unwrap();
        let mut leaf = json!({"leaf": op, "alg": "Theta", "theta": 0.55, "dt": "step"});
        if let Some(s) = solver {
            leaf["linsolve"] = json!(s);
        }
        plan.run_config.schedule = leaf;
        let spec = RunSpec::with_problem(plan.problem, &plan.run_config, plan.tspan, None).unwrap();
        let leaf = &spec.schedule.leaves[0];
        if let Structure::BlockDiagonal { ncells, n } = leaf.structure {
            let mut work = leaf.take_work(ncells * n).unwrap();
            let jac = &work.imp().unwrap().jac;
            assert!(matches!(
                jac,
                earthsci_integrator::operator::MatrixStorage::SparseBlock(_)
            ));
            assert!(jac.data().len() < ncells * n * n);
            leaf.put_work(work);
        }
        let mut u = spec.u0();
        // Give each level a distinct value so vertical diffusion affects the solution.
        for (i, value) in u.iter_mut().enumerate() {
            *value += (i * i) as f64 / 100.0;
        }
        let outputs = spec.forward(&u, &spec.problem.p).unwrap().outputs;
        (spec.schedule.leaves[0].structure, outputs)
    };

    let (blocks, automatic) = run("vertical", None);
    let (dense, reference) = run("vertical", Some("dense_lu"));
    assert_eq!(blocks, Structure::BlockDiagonal { ncells: 4, n: 6 });
    assert_eq!(dense, Structure::Dense);
    assert_ne!(automatic.first().unwrap().1, automatic.last().unwrap().1);
    // Sparse substitution and dense LU use different elimination orders.
    assert_eq!(automatic.len(), reference.len());
    for ((t, u), (tr, ur)) in automatic.iter().zip(&reference) {
        assert_eq!(t, tr);
        assert_eq!(u.len(), ur.len());
        for (value, expected) in u.iter().zip(ur) {
            assert!((value - expected).abs() <= 8.0 * f64::EPSILON * expected.abs().max(1.0));
        }
    }
    assert_eq!(run("horizontal", Some("auto")).0, Structure::Dense);
}

#[test]
fn column_imex() {
    for case in ["rodas4", "trbdf2", "imex"] {
        let run = run_case(case, None);
        let reference = run_case(case, Some(json!({"dense_lu": {}})));
        let (u, ur) = (
            &run.outputs.last().unwrap().1,
            &reference.outputs.last().unwrap().1,
        );
        let u0 = &run.outputs[0].1;
        assert_eq!(
            run.tape.records.len(),
            reference.tape.records.len(),
            "{case}"
        );
        for (a, b) in u.iter().zip(ur) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                "{case}: {a} vs {b}"
            );
        }
        let (s, s0): (f64, f64) = (u.iter().sum(), u0.iter().sum());
        assert!(
            (s - s0).abs() <= 1e-12 * s0,
            "{case}: invariant {s} vs {s0}"
        );
    }
}

/// A column leaf whose states are not one shape (D153;
/// toy_column_staggered): `th` on `x × lev` and `w` on its faces
/// `x × lev_nodes` share each column's level-major order, and `q`, `Ts` and
/// `Tsk`, which only the frozen operator `phys` writes, are decoupled, `q`
/// coupled into `th`'s rows. Banded against dense_lu, as
/// julia/EarthSciIntegrator.jl/test/column_runtime.jl tests it.
#[test]
fn column_staggered() {
    for case in ["trbdf2", "rodas4", "linearized"] {
        let run = run_fixture("toy_column_staggered", case, None);
        let reference = run_fixture("toy_column_staggered", case, Some(json!({"dense_lu": {}})));
        let (u, ur) = (
            &run.outputs.last().unwrap().1,
            &reference.outputs.last().unwrap().1,
        );
        assert_eq!(
            run.tape.records.len(),
            reference.tape.records.len(),
            "{case}"
        );
        for (a, b) in u.iter().zip(ur) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                "{case}: {a} vs {b}"
            );
        }
        // The frozen-only states moved: their rows are solved, not dropped.
        assert_ne!(u, &run.outputs[0].1, "{case}");
    }
}

/// Plans `case` of `fx` and returns its first leaf's column layout.
fn layout_of(
    fx: &str,
    case: &str,
) -> std::sync::Arc<earthsci_integrator_solvers::linalg::ColumnLayout> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("column_runtime")
        .join(format!("{fx}__{case}__layout"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(fixture(fx).join("model.esm"), dir.join("model.esm")).unwrap();
    let rcpath = dir.join(format!("{case}.run.json"));
    std::fs::copy(fixture(fx).join(format!("{case}.run.json")), &rcpath).unwrap();
    let out = dir.join("plan");
    plan(&rcpath, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{case}: run spec: {e}"));
    spec.schedule.leaves[0]
        .column_layout
        .clone()
        .unwrap_or_else(|| panic!("{case}: no column storage"))
}

/// A column leaf whose states have other axes inside a level and states
/// without a vertical axis in a border (D191; toy_column_mixed): `n` on
/// `x × lev × bin`, `r` on `x × lev × bin × comp` and `w` on
/// `x × lev_nodes` share each column's level-major order; `Ts` on
/// `x × soil` and `Tsk` on `x` are frozen-only and decoupled in `mixed`,
/// and in each column's border when `land` is in the leaf. With no
/// horizontal axis (`single`) `x` is an other axis and the leaf one column.
/// Banded against dense_lu, as julia/EarthSciIntegrator.jl/test/column_runtime.jl
/// tests it.
#[test]
fn column_mixed_and_bordered() {
    // (case, ncols, m, border, kl, ku, decoupled, couplings): a level holds
    // n's 2 bins, r's 4 bins × comps and w, the top face w alone; r's rows
    // read q, n's read Tsk.
    for (case, layout) in [
        ("mixed", (2, 22, 0, 13, 13, 12, 36)),
        ("linearized", (2, 22, 0, 13, 13, 12, 36)),
        ("bordered", (2, 22, 3, 13, 13, 6, 24)),
        ("auto", (2, 22, 3, 13, 13, 6, 24)),
        ("single", (1, 44, 6, 26, 26, 6, 24)),
    ] {
        let lay = layout_of("toy_column_mixed", case);
        assert_eq!(
            (
                lay.ncols(),
                lay.m(),
                lay.border(),
                lay.kl(),
                lay.ku(),
                lay.decoupled().len(),
                lay.couplings().len()
            ),
            layout,
            "{case}"
        );
        let run = run_fixture("toy_column_mixed", case, None);
        let reference = run_fixture("toy_column_mixed", case, Some(json!({"dense_lu": {}})));
        let (u, ur) = (
            &run.outputs.last().unwrap().1,
            &reference.outputs.last().unwrap().1,
        );
        assert_eq!(
            run.tape.records.len(),
            reference.tape.records.len(),
            "{case}"
        );
        for (a, b) in u.iter().zip(ur) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                "{case}: {a} vs {b}"
            );
        }
        assert_ne!(u, &run.outputs[0].1, "{case}");
    }
}
