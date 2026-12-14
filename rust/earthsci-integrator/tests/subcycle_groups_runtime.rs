//! Subcycles with `group` and `tolerance` (D196; spec/run-config.md §4.8,
//! spec/methods.md §18) on toy_subcycle_groups (spec/toy-problems.md
//! §1.16), as julia/EarthSciIntegrator.jl/test/subcycle_groups_runtime.jl
//! tests them: each cell's substeps are its own, and each cell's result is
//! the one a model of that cell alone gives under the same run config.

use earthsci_integrator::leaf::stop_rule;
use earthsci_integrator::planned::{load_plan, CellScope};
use earthsci_integrator::schedule::{ForwardRun, GroupRun, RunSpec, SNode};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options, PlanError};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/plans/fixtures")
}

fn scratch(parts: &[&str]) -> PathBuf {
    let mut d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("subcycle_groups_runtime");
    for p in parts {
        d = d.join(p);
    }
    d
}

fn fixture_inputs(case: &str) -> (Value, Value) {
    let dir = fixtures().join("toy_subcycle_groups");
    let rc: Value =
        serde_json::from_slice(&std::fs::read(dir.join(format!("{case}.run.json"))).unwrap())
            .unwrap();
    let model =
        serde_json::from_slice(&std::fs::read(dir.join(rc["model"].as_str().unwrap())).unwrap())
            .unwrap();
    (rc, model)
}

fn write_inputs(test: &str, mut rc: Value, model: Value) -> PathBuf {
    let dir = scratch(&[test]);
    std::fs::create_dir_all(&dir).unwrap();
    rc["model"] = json!("model.esm");
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let path = dir.join("run.json");
    std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
    path
}

/// Plans the run config at `rc` into `dir`, loads the plan and runs it.
fn run(rc: &Path, dir: &Path) -> (ForwardRun<f64>, RunSpec<f64>) {
    let _ = std::fs::remove_dir_all(dir);
    plan(rc, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir))
        .unwrap_or_else(|e| panic!("{}: plan: {e}", rc.display()));
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("{}: load: {e}", dir.display()));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{}: run spec: {e}", dir.display()));
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{}: forward: {e}", dir.display()));
    earthsci_integrator::conformance::check_resume(&spec, &out)
        .unwrap_or_else(|e| panic!("{}: resume: {e}", dir.display()));
    (out, spec)
}

/// The fixture's run config `case`, planned under the test `test`'s own
/// scratch directory (tests run in parallel).
fn run_case(test: &str, case: &str) -> (ForwardRun<f64>, RunSpec<f64>) {
    let rc = fixtures()
        .join("toy_subcycle_groups")
        .join(format!("{case}.run.json"));
    run(&rc, &scratch(&[test, case, "both"]))
}

/// The fixture's run config `case` on a model of cell `g` alone: the toy
/// with one cell, `c` and `s` that cell's.
fn run_one_cell(test: &str, case: &str, g: usize) -> (ForwardRun<f64>, RunSpec<f64>) {
    let fx = fixtures().join("toy_subcycle_groups");
    let dir = scratch(&[test, case, &format!("cell{}", g + 1)]);
    let src = dir.join("src");
    let _ = std::fs::remove_dir_all(&src);
    std::fs::create_dir_all(&src).unwrap();
    let mut rc: Value =
        serde_json::from_slice(&std::fs::read(fx.join(format!("{case}.run.json"))).unwrap())
            .unwrap();
    let model_path = fx.join(rc["model"].as_str().unwrap());
    let mut model: Value = serde_json::from_slice(&std::fs::read(model_path).unwrap()).unwrap();
    model["index_sets"]["cell"]["size"] = 1.into();
    let vars = &mut model["models"]["Box"]["variables"];
    for p in ["c", "s"] {
        let x = vars[p]["default"][g].clone();
        vars[p]["default"] = Value::Array(vec![x]);
    }
    std::fs::write(src.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    rc["model"] = "model.esm".into();
    let path = src.join("run.json");
    std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
    run(&path, &dir.join("plan"))
}

/// The final value of each element of variable `name`.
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

/// The subcycle records' per-group substep counts.
fn groups(run: &ForwardRun<f64>) -> Vec<Vec<usize>> {
    run.tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Subcycle { n, groups, .. } => {
                let g = groups
                    .clone()
                    .expect("a grouped subcycle records its groups");
                assert_eq!(*n, g.iter().sum::<usize>());
                Some(g)
            }
            _ => None,
        })
        .collect()
}

/// Each cell's x and z, and its substep count, are those of the cell alone.
fn check_against_cells(test: &str, case: &str) -> (Vec<usize>, Vec<f64>) {
    let (both, spec) = run_case(test, case);
    let counts = groups(&both);
    assert_eq!(counts.len(), 1, "{case}: one macro step");
    let counts = counts[0].clone();
    assert_eq!(counts.len(), 2, "{case}: two groups");
    let (x, z) = (last(&both, &spec, "Box.x"), last(&both, &spec, "Box.z"));
    for g in 0..2 {
        let (one, ospec) = run_one_cell(test, case, g);
        assert_eq!(
            groups(&one),
            vec![vec![counts[g]]],
            "{case}: cell {}",
            g + 1
        );
        let (xo, zo) = (last(&one, &ospec, "Box.x"), last(&one, &ospec, "Box.z"));
        assert_eq!(
            x[g].to_bits(),
            xo[0].to_bits(),
            "{case}: x at cell {}",
            g + 1
        );
        assert_eq!(
            z[g].to_bits(),
            zo[0].to_bits(),
            "{case}: z at cell {}",
            g + 1
        );
    }
    (counts, x)
}

#[test]
fn scoped_rhs_adds_repeated_cells_once() {
    let (run, spec) = run_case("scoped_rhs_duplicates", "limits");
    let op = spec
        .problem
        .operators
        .iter()
        .find(|op| op.name() == "decay")
        .unwrap();
    let (t, u) = run.outputs.last().unwrap();
    let mut full = vec![0.0; u.len()];
    op.rhs(&mut full, u, &spec.problem.p, *t);
    let writes = op.writes();
    let [first, second] = writes[..] else {
        panic!("expected one written DOF per cell, got {writes:?}");
    };
    assert_ne!(full[first], 0.0);
    assert_ne!(full[second], 0.0);

    let _scope = CellScope::enter(Arc::from(["cell".into()]), Arc::from([2, 2]));
    let mut scoped = vec![0.0; u.len()];
    op.rhs(&mut scoped, u, &spec.problem.p, *t);
    full[first] = 0.0;
    assert_eq!(scoped, full);
}

/// spec/methods.md §18.2 by hand: cell g's substeps are 0.1/k_g with
/// k_g = s_g z_g, z_g the root of z + z³ = c_g, forward Euler on x.
fn by_hand(s: f64, z: f64) -> (usize, f64) {
    let k = s * z;
    let (mut a, mut n, mut x) = (0.0f64, 0usize, 1.0f64);
    while a != 1.0 {
        let l = 0.1 / k;
        let h = if l <= 1.0 - a { l } else { 1.0 - a };
        let (h, isstop) = stop_rule(a, h, 1.0);
        let b = if isstop { 1.0 } else { a + h };
        x += (b - a) * (-k * x);
        a = b;
        n += 1;
    }
    (n, x)
}

#[test]
fn limits_per_group() {
    let (counts, x) = check_against_cells("limits", "limits");
    let (both, spec) = run_case("limits", "limits");
    let z = last(&both, &spec, "Box.z");
    for (g, s) in [1.0, 40.0].into_iter().enumerate() {
        let (n, xh) = by_hand(s, z[g]);
        assert_eq!(counts[g], n, "cell {}", g + 1);
        assert!((x[g] - xh).abs() <= 1e-12 * xh.abs(), "cell {}", g + 1);
    }
    assert!(counts[1] > 100 * counts[0], "{counts:?}");
}

#[test]
fn faq_limit_per_group() {
    // The limit written as a faq over the cells with output indices gives
    // the same substeps as the cell-by-cell form.
    let (counts, x) = check_against_cells("faq", "faq");
    let (lc, lx) = check_against_cells("faq", "limits");
    assert_eq!(counts, lc);
    assert_eq!(x, lx);
}

#[test]
fn tolerance_per_group() {
    let (counts, x) = check_against_cells("tolerance", "tolerance");
    // Step doubling: two substeps per accepted pair; the stiff cell takes
    // more.
    assert!(counts.iter().all(|n| n.is_multiple_of(2)), "{counts:?}");
    assert!(counts[1] > counts[0], "{counts:?}");
    // Within the tolerance of the exact solution e^{-k t} at t = 1, by a
    // margin for the accumulation of local errors.
    let (both, spec) = run_case("tolerance", "tolerance");
    let z = last(&both, &spec, "Box.z");
    for (g, s) in [1.0, 40.0].into_iter().enumerate() {
        let exact = (-s * z[g]).exp();
        assert!(
            (x[g] - exact).abs() <= 0.05 * exact + 1e-6,
            "cell {}: {} vs {exact}",
            g + 1,
            x[g]
        );
    }
}

#[test]
fn tolerance_without_group() {
    // The whole model is one group: one count, of pairs of substeps.
    let (both, spec) = run_case("tolerance_whole", "tolerance_whole");
    let counts = groups(&both);
    assert_eq!(counts.len(), 1);
    assert_eq!(counts[0].len(), 1);
    assert!(
        counts[0][0] >= 2 && counts[0][0].is_multiple_of(2),
        "{counts:?}"
    );
    let x = last(&both, &spec, "Box.x");
    let z = last(&both, &spec, "Box.z");
    for (g, s) in [1.0, 40.0].into_iter().enumerate() {
        let exact = (-s * z[g]).exp();
        assert!(
            (x[g] - exact).abs() <= 0.05 * exact + 1e-6,
            "cell {}: {} vs {exact}",
            g + 1,
            x[g]
        );
    }
}

#[test]
fn retry_inside_stop_landing_tolerance() {
    let (mut rc, mut model) = fixture_inputs("tolerance_whole");
    let start = 1e9_f64;
    let end = f64::from_bits(start.to_bits() + 32);
    model["solver"]["time_span"] = json!({"start": start, "end": end});
    model["models"]["Box"]["variables"]["s"]["default"] = json!([1e6, 1e6]);
    rc["step"]["dt"] = json!(end - start);
    rc["schedule"]["sequence"][0]["tolerance"]["reltol"] = json!(0.05);
    let path = write_inputs("close_stop", rc, model);
    let (out, _) = run(&path, &path.with_file_name("plan"));
    assert!(groups(&out)[0][0] > 2);
    assert_eq!(out.outputs.last().unwrap().0, end);
}

#[test]
fn parent_subcycle_keeps_its_limit() {
    let (mut rc, model) = fixture_inputs("limits");
    let inner = &mut rc["schedule"]["sequence"][0];
    inner["limits"] = json!([{"max": 1.0}]);
    let inner = inner.take();
    rc["schedule"]["sequence"][0] = json!({
        "id": "outer", "subcycle": inner, "limits": [{"max": 0.25}], "resolution": "none"
    });
    let path = write_inputs("parent_limit", rc, model);
    let (out, _) = run(&path, &path.with_file_name("plan"));
    assert!(out.tape.records.iter().any(|r| matches!(
        r,
        TapeRecord::Subcycle {
            n: 4,
            groups: None,
            ..
        }
    )));
}

#[test]
fn convergence_and_scale_use_the_active_group() {
    let (mut rc, mut model) = fixture_inputs("limits");
    let bx = &mut model["models"]["Box"];
    bx["variables"]["w"]["default"] = json!(1e8);
    bx["variables"]["convergence"] = json!({"type": "unknown", "shape": ["cell"]});
    bx["equations"].as_array_mut().unwrap().push(json!({
        "lhs": "convergence",
        "rhs": {
            "op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": {"from": "cell"}},
            "expr": {"op": "+", "args": [
                {"op": "index", "args": ["z", "i"]},
                {"op": "*", "args": [
                    {"op": "-", "args": ["i", 1]},
                    {"op": "index", "args": ["w", 1]}
                ]}
            ]}
        }
    }));
    let sub = &mut rc["schedule"]["sequence"][0];
    sub["limits"] = json!([{"max": 1.0}]);
    let method = &mut sub["subcycle"]["sequence"][0]["method"];
    method["scale"] = json!({"Box.z": "Box.s"});
    method["converged"] = json!({"rel_change": "Box.convergence", "tol": 1e-4});
    let path = write_inputs("convergence", rc, model);
    let (out, spec) = run(&path, &path.with_file_name("plan"));
    let z = last(&out, &spec, "Box.z")[0];
    assert!((z + z.powi(3) - 0.25).abs() < 1e-8);
}

#[test]
fn grouped_subcycle_refuses_increment_bindings() {
    let (mut rc, model) = fixture_inputs("limits");
    rc["schedule"]["sequence"][0]["subcycle"]["sequence"][1]["uses_increment"] =
        json!([{"from": "z_solve", "states": {"Box.s": "Box.z"}}]);
    let path = write_inputs("increment", rc, model);
    let result = plan(&path, &Options::default(), &AstDiffBands);
    let Err(PlanError::Refused(err)) = result else {
        panic!(
            "expected a grouped subcycle refusal, got {:?}",
            result.err()
        );
    };
    assert_eq!(err.code, "subcycle_group_invalid");
    assert!(err.pointer.ends_with("/uses_increment"));
}

/// A grouped subcycle's leaf with `cell_block` storage (D179) on
/// cell_block_leaf: each level's restricted leaf holds that level's
/// elements, one block, and the grouped run under a fixed maximum gives
/// what the same subcycle without `group` gives.
#[test]
fn cell_block_leaf_per_group() {
    let fx = fixtures().join("cell_block_leaf");
    let base: Value =
        serde_json::from_slice(&std::fs::read(fx.join("linearized.run.json")).unwrap()).unwrap();
    let mut out = Vec::new();
    for grouped in [false, true] {
        let dir = scratch(&["cell_block", if grouped { "grouped" } else { "whole" }]);
        let src = dir.join("src");
        let _ = std::fs::remove_dir_all(&src);
        std::fs::create_dir_all(&src).unwrap();
        let mut rc = base.clone();
        rc["model"] = fx.join("model.esm").to_str().unwrap().into();
        let leaf = rc["schedule"].clone();
        rc["schedule"] = serde_json::json!({
            "subcycle": leaf, "limits": [{"max": 0.25}], "resolution": "none"
        });
        if grouped {
            rc["schedule"]["group"] = serde_json::json!(["lev"]);
        }
        let path = src.join("run.json");
        std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
        let (r, spec) = run(&path, &dir.join("plan"));
        let u = r.outputs.last().unwrap().1.clone();
        let subs: Vec<_> = r
            .tape
            .records
            .iter()
            .filter_map(|x| match x {
                TapeRecord::Subcycle { n, groups, .. } => Some((*n, groups.clone())),
                _ => None,
            })
            .collect();
        out.push((u, subs, spec.problem.variables.len()));
    }
    let (whole, grouped) = (&out[0], &out[1]);
    // Each macro step of 1 s: four substeps, in each of the three levels.
    assert!(!whole.1.is_empty());
    assert!(whole.1.iter().all(|s| *s == (4, None)), "{:?}", whole.1);
    assert_eq!(grouped.1.len(), whole.1.len());
    assert!(
        grouped.1.iter().all(|s| *s == (12, Some(vec![4, 4, 4]))),
        "{:?}",
        grouped.1
    );
    for (j, (a, b)) in whole.0.iter().zip(&grouped.0).enumerate() {
        assert!(
            (a - b).abs() <= 1e-14 * a.abs().max(1.0),
            "DOF {j}: {a} {b}"
        );
    }
}

/// Plans `rc` into `dir` and runs it with the groups on `threads` threads.
fn try_run_threads(
    rc: &Path,
    dir: &Path,
    threads: usize,
) -> (
    Result<ForwardRun<f64>, earthsci_integrator::Error>,
    RunSpec<f64>,
) {
    let _ = std::fs::remove_dir_all(dir);
    plan(rc, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir))
        .unwrap_or_else(|e| panic!("{}: plan: {e}", rc.display()));
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("{}: load: {e}", dir.display()));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{}: run spec: {e}", dir.display()));
    spec.set_threads(threads);
    let out = spec.forward_with_history(&spec.u0(), &spec.problem.p);
    (out, spec)
}

fn run_threads(rc: &Path, dir: &Path, threads: usize) -> (ForwardRun<f64>, RunSpec<f64>) {
    let (out, spec) = try_run_threads(rc, dir, threads);
    let out = out.unwrap_or_else(|e| panic!("{}: forward: {e}", dir.display()));
    (out, spec)
}

/// The grouped subcycles of `n`, depth first.
fn grouped_subcycles(n: &SNode) -> Vec<&[GroupRun]> {
    match n {
        SNode::GroupedSubcycle { groups, .. } => vec![groups.as_slice()],
        SNode::Sequence { children, .. } | SNode::Strang { children, .. } => {
            children.iter().flat_map(grouped_subcycles).collect()
        }
        SNode::Subcycle { child, .. }
        | SNode::AdaptiveSubcycle { child, .. }
        | SNode::Every { child, .. } => grouped_subcycles(child),
        _ => Vec::new(),
    }
}

/// The groups of every grouped subcycle of `spec` have a write set, so a
/// run on several threads takes the threaded path rather than running
/// them one after another (D208).
fn assert_threaded(spec: &RunSpec<f64>, case: &str) {
    let subs = grouped_subcycles(&spec.schedule.root);
    assert!(!subs.is_empty(), "{case}: no grouped subcycle");
    for groups in subs {
        assert!(groups.len() > 1, "{case}: one group");
        for (g, gr) in groups.iter().enumerate() {
            assert!(
                gr.writes.is_some(),
                "{case}: group {g} has no write set, so its groups would run one after another"
            );
        }
    }
}

/// D208: the groups on several threads give the run on one, bit for bit:
/// every output state and every tape record, its invocation path included.
#[test]
fn groups_on_threads_match_one_thread() {
    for case in ["limits", "faq", "tolerance", "tolerance_whole"] {
        let rc = fixtures()
            .join("toy_subcycle_groups")
            .join(format!("{case}.run.json"));
        let (one, spec) = run_threads(&rc, &scratch(&["threads", case, "1"]), 1);
        if case != "tolerance_whole" {
            assert_threaded(&spec, case);
        }
        for threads in [2, 3] {
            let (many, _) = run_threads(
                &rc,
                &scratch(&["threads", case, &threads.to_string()]),
                threads,
            );
            assert_eq!(one.outputs.len(), many.outputs.len(), "{case}");
            for ((ta, ua), (tb, ub)) in one.outputs.iter().zip(&many.outputs) {
                assert_eq!(ta.to_bits(), tb.to_bits(), "{case}");
                assert!(
                    ua.iter().zip(ub).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{case}, {threads} threads: the state at t = {ta} differs"
                );
            }
            assert_eq!(one.tape.records.len(), many.tape.records.len(), "{case}");
            for (a, b) in one.tape.records.iter().zip(&many.tape.records) {
                assert!(a.bitwise_eq(b), "{case}, {threads} threads:\n{a:?}\n{b:?}");
            }
            assert_eq!(one.rhs_calls, many.rhs_calls, "{case}");
        }
    }
}

/// D208: when a group fails, the run on threads returns the error the run
/// on one thread returns (the first failed group's, in group order), and
/// the groups after it stop. Four cells, the second with a negative decay
/// rate, so its limit 0.1/k is negative at its first substep.
#[test]
fn groups_on_threads_fail_as_on_one_thread() {
    let (rc, mut model) = fixture_inputs("limits");
    model["index_sets"]["cell"]["size"] = 4.into();
    let vars = &mut model["models"]["Box"]["variables"];
    vars["c"]["default"] = json!([0.25, 2.0, 0.25, 2.0]);
    vars["s"]["default"] = json!([1.0, -40.0, 1.0, 40.0]);
    let path = write_inputs("threads_fail", rc, model);
    let (one, spec) = try_run_threads(&path, &scratch(&["threads_fail", "plan1"]), 1);
    assert_threaded(&spec, "threads_fail");
    let err = one.expect_err("the second group fails");
    assert!(err.to_string().contains("DtLessThanMin"), "{err}");
    for threads in [2, 3, 4] {
        let (many, _) = try_run_threads(
            &path,
            &scratch(&["threads_fail", &format!("plan{threads}")]),
            threads,
        );
        assert_eq!(many.err(), Some(err.clone()), "{threads} threads");
    }
}
