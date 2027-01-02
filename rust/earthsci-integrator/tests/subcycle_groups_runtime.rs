//! Subcycles with `group` and `tolerance` (D196; spec/run-config.md §4.8,
//! spec/methods.md §18) on toy_subcycle_groups (spec/toy-problems.md
//! §1.16), as julia/EarthSciIntegrator.jl/test/subcycle_groups_runtime.jl
//! tests them: each cell's substeps are its own, and each cell's result is
//! the one a model of that cell alone gives under the same run config.

use earthsci_integrator::leaf::stop_rule;
use earthsci_integrator::planned::{load_plan, CellScope};
use earthsci_integrator::profile;
use earthsci_integrator::schedule::{
    direct_served, ForwardRun, GroupRun, NodeRounds, RunSpec, SNode, DEFAULT_MIN_LOCKSTEP_LANES,
};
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
    // The operator is evaluated here outside the run, so the plan hands no
    // observeds on (its right-hand side would read `Box.k` from the span
    // the limit opens, spec/plan.md §6.14).
    let (mut rc, model) = fixture_inputs("limits");
    rc["passes"] = json!({"handed_observeds": false});
    let path = write_inputs("scoped_rhs_duplicates", rc, model);
    let (run, spec) = run(&path, &path.parent().unwrap().join("plan"));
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

/// The toy with an adaptive decay leaf in the group, over four macro steps.
fn adaptive_leaf_inputs() -> (Value, Value) {
    let (mut rc, model) = fixture_inputs("limits");
    rc["step"]["dt"] = json!(0.25);
    let node = &mut rc["schedule"]["sequence"][0];
    node["limits"] = json!([{"max": 0.25}]);
    node.as_object_mut().unwrap().remove("after");
    node["subcycle"]["sequence"][1] = json!({
        "id": "x_decay", "leaf": "decay", "alg": "KPP_Rodas3", "linsolve": "dense_lu",
        "control": {"reltol": 1e-3, "abstol": 1e-9, "dt0": 0.01, "dt_scope": "global"}
    });
    (rc, model)
}

/// The tape's file where groups are merged: two groups of two substeps in two
/// macro steps, each group counting its invocations from those before it
/// (spec/tape.md §1). The expected text is the one written when a record held
/// its path as text.
#[test]
fn merged_groups_write_the_same_tape() {
    let (mut rc, model) = fixture_inputs("limits");
    rc["step"]["dt"] = json!(0.5);
    let node = &mut rc["schedule"]["sequence"][0];
    node["limits"] = json!([{"max": 0.25}]);
    node.as_object_mut().unwrap().remove("after");
    let path = write_inputs("merged_tape", rc, model);
    let (run, _) = run(&path, &path.with_file_name("plan"));
    let text = run.tape.to_jsonl();
    assert_eq!(text, include_str!("data/merged_groups.tape.jsonl"));
    let back = earthsci_integrator::tape::Tape::from_jsonl(&text).unwrap();
    assert_eq!(back, run.tape);
}

/// An adaptive leaf in a group sizes its steps from its own cell's error,
/// and the step size and error it carries into the next macro step are its
/// own too: over several macro steps each cell takes the steps, and has the
/// bits, of a model of that cell alone.
#[test]
fn an_adaptive_leaf_keeps_its_groups_step_control() {
    let test = "adaptive_leaf";
    let steps = |run: &ForwardRun<f64>| -> Vec<Vec<[f64; 2]>> {
        run.tape
            .records
            .iter()
            .filter_map(|r| match r {
                TapeRecord::Leaf { path, steps, .. }
                    if path.node().is_some_and(|id| id.as_str() == "x_decay") =>
                {
                    Some(steps.clone())
                }
                _ => None,
            })
            .collect()
    };
    let (rc, model) = adaptive_leaf_inputs();
    let path = write_inputs(&format!("{test}_both"), rc.clone(), model.clone());
    let (both, spec) = run(&path, &path.with_file_name("plan"));
    let (x, taken) = (last(&both, &spec, "Box.x"), steps(&both));
    assert_eq!(taken.len(), 8, "two groups in four macro steps");
    // With one substep per macro step, an ungrouped run gives an independent
    // reference for the PI error history carried across macro steps.
    let mut reference = rc;
    reference["schedule"]["sequence"][0]
        .as_object_mut()
        .unwrap()
        .remove("group");
    for g in 0..2 {
        let mut cell = model.clone();
        cell["index_sets"]["cell"]["size"] = 1.into();
        let vars = &mut cell["models"]["Box"]["variables"];
        for p in ["c", "s"] {
            vars[p]["default"] = json!([vars[p]["default"][g].clone()]);
        }
        let path = write_inputs(&format!("{test}_{g}"), reference.clone(), cell);
        let (one, ospec) = run(&path, &path.with_file_name("plan"));
        let own: Vec<_> = taken.iter().skip(g).step_by(2).cloned().collect();
        assert_eq!(steps(&one), own, "cell {}", g + 1);
        // The first macro step starts from dt0, the second from the size
        // the first one left.
        let ratio = own[1][0][1] / own[0][0][1];
        assert!((ratio - 1.0).abs() > 0.2, "cell {}: {ratio}", g + 1);
        assert_eq!(
            x[g].to_bits(),
            last(&one, &ospec, "Box.x")[0].to_bits(),
            "x at cell {}",
            g + 1
        );
    }
    assert_ne!(taken[0], taken[1], "the cells need different steps");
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
fn grouped_maps_keep_only_their_targets() {
    for (case, offset) in [
        ("cell", json!(0.0)),
        ("whole", json!({"op": "index", "args": ["v", 1]})),
    ] {
        let (mut rc, mut model) = fixture_inputs("limits");
        let box_model = &mut model["models"]["Box"];
        box_model["variables"]["v"]["default"] = json!([1.0, 3.0]);
        box_model["variables"]["mapped"] = json!({"type": "unknown", "shape": ["cell"]});
        box_model["equations"].as_array_mut().unwrap().push(json!({
            "lhs": "mapped",
            "rhs": {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": {"from": "cell"}},
                    "expr": {"op": "+", "args": [{"op": "index", "args": ["k", "i"]}, offset]}}
        }));
        rc["operators"]["update_x"] = json!({"map": {"Box.x": "Box.mapped"}});
        let sub = &mut rc["schedule"]["sequence"][0];
        sub["limits"] = json!([{"max": 0.25}]);
        sub["subcycle"]["sequence"]
            .as_array_mut()
            .unwrap()
            .push(json!({"map": "update_x"}));
        let path = write_inputs(&format!("map_{case}"), rc, model);
        let dir = path.parent().unwrap();
        let (serial, spec) = run(&path, &dir.join("plan"));
        let (threaded, _) = run_threads(&path, &dir.join("threaded"), 2);
        assert_threaded(&spec, case);
        assert_bitwise(&serial, &threaded, case);
        let x = last(&serial, &spec, "Box.x");
        let z = last(&serial, &spec, "Box.z");
        let offset = f64::from(case == "whole");
        assert_eq!(x, [z[0] + offset, 40.0 * z[1] + offset]);
        assert_eq!(spec.schedule.maps.len(), 2);
        let x_first = spec.problem.extents["Box.x"].0;
        for (g, map) in spec.schedule.maps.iter().enumerate() {
            assert_eq!(map.writes, [x_first + g]);
            let out = map.out.lock().unwrap();
            assert_eq!(out.as_slice(), [x[g]]);
            assert!(out.capacity() < spec.problem.n);
        }
    }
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
        let mut leaf = rc["schedule"].clone();
        leaf["control"] = json!({"abstol": {"Cond.r": 1e-5}});
        rc["schedule"] = serde_json::json!({
            "subcycle": leaf, "limits": [{"max": 0.25}], "resolution": "none"
        });
        if grouped {
            rc["schedule"]["group"] = serde_json::json!(["lev"]);
        }
        let path = src.join("run.json");
        std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
        let (r, spec) = run(&path, &dir.join("plan"));
        for leaf in &spec.schedule.leaves {
            let want: Vec<_> = leaf
                .dofs
                .iter()
                .map(|&j| {
                    if spec.problem.variables[j] == "Cond.r" {
                        1e-5
                    } else {
                        1e-6
                    }
                })
                .collect();
            assert_eq!(leaf.tol.abstol, want);
        }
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
    try_run_lanes(rc, dir, threads, None)
}

/// [`try_run_threads`] with `lanes` groups per batch, the default when
/// `None`, in pooled batches (D231) where lock-step batches (D232) do not
/// serve the groups.
fn try_run_lanes(
    rc: &Path,
    dir: &Path,
    threads: usize,
    lanes: Option<usize>,
) -> (
    Result<ForwardRun<f64>, earthsci_integrator::Error>,
    RunSpec<f64>,
) {
    try_run_batches(rc, dir, threads, lanes, true)
}

/// [`try_run_threads`] with `lanes` groups per batch, the default when
/// `None`; `pooled` sets [`RunSpec::set_pooled_lanes`].
fn try_run_batches(
    rc: &Path,
    dir: &Path,
    threads: usize,
    lanes: Option<usize>,
    pooled: bool,
) -> (
    Result<ForwardRun<f64>, earthsci_integrator::Error>,
    RunSpec<f64>,
) {
    try_run_lockstep(rc, dir, threads, lanes, pooled, None)
}

/// [`try_run_batches`] with the fewest groups of a lock-step batch,
/// [`RunSpec::set_min_lockstep_lanes`], the default when `None`, and
/// lock-step batches of nodes when `nodes` ([`RunSpec::set_lockstep_nodes`]).
#[allow(clippy::too_many_arguments)]
fn try_run_lockstep_with(
    rc: &Path,
    dir: &Path,
    threads: usize,
    lanes: Option<usize>,
    pooled: bool,
    min: Option<usize>,
    nodes: bool,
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
    if let Some(n) = lanes {
        spec.set_lanes(n);
    }
    spec.set_pooled_lanes(pooled);
    spec.set_lockstep_nodes(nodes);
    if let Some(n) = min {
        spec.set_min_lockstep_lanes(n);
    }
    let out = spec.forward_with_history(&spec.u0(), &spec.problem.p);
    (out, spec)
}

/// [`try_run_lockstep_with`] without lock-step batches of nodes.
fn try_run_lockstep(
    rc: &Path,
    dir: &Path,
    threads: usize,
    lanes: Option<usize>,
    pooled: bool,
    min: Option<usize>,
) -> (
    Result<ForwardRun<f64>, earthsci_integrator::Error>,
    RunSpec<f64>,
) {
    try_run_lockstep_with(rc, dir, threads, lanes, pooled, min, false)
}

/// [`try_run_lockstep_with`] with lock-step batches of nodes (D252).
fn try_run_nodes(
    rc: &Path,
    dir: &Path,
    threads: usize,
    lanes: Option<usize>,
    min: Option<usize>,
) -> (
    Result<ForwardRun<f64>, earthsci_integrator::Error>,
    RunSpec<f64>,
) {
    try_run_lockstep_with(rc, dir, threads, lanes, false, min, true)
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

/// D233: no group's leaf keeps a buffer of the model state's size between
/// invocations: the groups share one copy of the state per thread, each
/// group keeping only its own values.
fn assert_group_local(spec: &RunSpec<f64>, what: &str) {
    for groups in grouped_subcycles(&spec.schedule.root) {
        for (g, gr) in groups.iter().enumerate() {
            for &k in &gr.leaves {
                let leaf = &spec.schedule.leaves[k];
                assert!(leaf.is_partial(), "{what}: group {g}");
                assert_eq!(
                    leaf.model_sized_buffers(),
                    0,
                    "{what}: group {g}'s leaf {} keeps a model-sized buffer",
                    leaf.id
                );
            }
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
            assert_group_local(&spec, case);
        }
        for threads in [2, 3] {
            let (many, many_spec) = run_threads(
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
            if case != "tolerance_whole" {
                assert_group_local(&many_spec, case);
            }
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

/// The refusal hook (`lanes::TEST_REFUSE_CELL`) is one for the whole process,
/// and a run in lane batches fails while it is set. So every test that sets it,
/// and every test that runs lane batches, holds this lock.
static REFUSE_HOOK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Whether two runs agree bit for bit: every output state, every tape
/// record (its invocation path included) and the evaluation count.
fn assert_bitwise(a: &ForwardRun<f64>, b: &ForwardRun<f64>, what: &str) {
    assert_eq!(a.outputs.len(), b.outputs.len(), "{what}");
    for ((ta, ua), (tb, ub)) in a.outputs.iter().zip(&b.outputs) {
        assert_eq!(ta.to_bits(), tb.to_bits(), "{what}");
        assert!(
            ua.iter().zip(ub).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{what}: the state at t = {ta} differs"
        );
    }
    assert_eq!(a.tape.records.len(), b.tape.records.len(), "{what}");
    for (x, y) in a.tape.records.iter().zip(&b.tape.records) {
        assert!(x.bitwise_eq(y), "{what}:\n{x:?}\n{y:?}");
    }
    assert_eq!(a.rhs_calls, b.rhs_calls, "{what}");
    assert_eq!(a.checkpoint_count(), b.checkpoint_count(), "{what}");
    for k in 0..a.checkpoint_count() {
        let a_leaves = rmp_serde::to_vec(&a.checkpoint(k).unwrap().leaves).unwrap();
        let b_leaves = rmp_serde::to_vec(&b.checkpoint(k).unwrap().leaves).unwrap();
        assert_eq!(
            a_leaves, b_leaves,
            "{what}: checkpoint {k} persistent leaves"
        );
    }
}

/// D231: a grouped subcycle's groups run as lanes of a batch, their
/// evaluations at their cells served together in lane-program calls, give
/// the run of every group alone, bit for bit, at every batch size and
/// thread count (spec/partitioning.md §3.1), and groups do share calls.
#[test]
fn groups_as_lanes_match_groups_alone() {
    for case in ["limits", "faq", "tolerance", "tolerance_whole"] {
        let (rc, mut model) = fixture_inputs(case);
        // Twenty cells, so that calls of 8 lanes and of one lane are both
        // made, and a batch of 3 or 8 has a remainder.
        let n = 20;
        model["index_sets"]["cell"]["size"] = n.into();
        let vars = &mut model["models"]["Box"]["variables"];
        vars["c"]["default"] = json!((0..n).map(|i| 0.25 + 0.1 * i as f64).collect::<Vec<_>>());
        vars["s"]["default"] = json!((0..n).map(|i| 1.0 + 2.0 * i as f64).collect::<Vec<_>>());
        let path = write_inputs(&format!("lanes_{case}"), rc, model);
        let (alone, spec) = try_run_lanes(&path, &scratch(&["lanes", case, "alone"]), 1, Some(1));
        let alone = alone.unwrap_or_else(|e| panic!("{case}: {e}"));
        // Thread and lane counts are run-time settings on the loaded plan.
        let u0 = spec.u0();
        let variants: &[(usize, usize)] = if case == "tolerance_whole" {
            let subcycles = grouped_subcycles(&spec.schedule.root);
            assert_eq!(subcycles.len(), 1, "{case}");
            assert_eq!(subcycles[0].len(), 1, "{case}");
            // Both limits are capped at one group.
            &[(16, 64)]
        } else {
            &[(1, 3), (1, 8), (1, 64), (16, 1), (16, 3), (16, 8), (16, 64)]
        };
        for &(threads, lanes) in variants {
            spec.set_threads(threads);
            spec.set_lanes(lanes);
            let what = format!("{case}, {lanes} lanes, {threads} threads");
            let run = spec
                .forward_with_history(&u0, &spec.problem.p)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_bitwise(&alone, &run, &what);
        }
    }
    let (calls, lanes) = (
        earthsci_integrator::lanes::GROUP_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        earthsci_integrator::lanes::GROUP_LANES_SERVED.load(std::sync::atomic::Ordering::Relaxed),
    );
    assert!(
        lanes > calls,
        "no lane-program call served more than one group ({calls} calls, {lanes} lanes)"
    );
}

/// Held by a test that turns the process-wide profile on.
static PROFILE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The counts of the solves inside the subcycle `group` that a run of `spec`
/// on one thread adds to the profile, by path and field.
fn solve_counts(spec: &RunSpec<f64>, group: &str) -> std::collections::BTreeMap<String, u64> {
    let _profile = PROFILE.lock().unwrap_or_else(|e| e.into_inner());
    let counts = || {
        let mut all = std::collections::BTreeMap::new();
        for row in profile::report()["solves"].as_array().unwrap() {
            let path = row["path"].as_str().unwrap();
            if path.split('/').any(|id| id == group) {
                for (field, v) in row.as_object().unwrap() {
                    // How many the kernel served is what differs between runs.
                    if let Some(v) = v.as_u64().filter(|_| field != "kernel_solves") {
                        *all.entry(format!("{path} {field}")).or_insert(0) += v;
                    }
                }
            }
        }
        all
    };
    spec.set_threads(1);
    let enabled = profile::enabled();
    profile::set_enabled(true);
    let before = counts();
    let run = spec.forward_with_history(&spec.u0(), &spec.problem.p);
    let after = counts();
    profile::set_enabled(enabled);
    run.unwrap_or_else(|e| panic!("{group}: {e}"));
    after
        .into_iter()
        .map(|(k, v)| (k.clone(), v - before.get(&k).unwrap_or(&0)))
        .collect()
}

/// Reuse the loaded plan while varying its run-time executor settings.
fn check_lockstep_variants(spec: &RunSpec<f64>, alone: &ForwardRun<f64>, case: &str, group: &str) {
    let u0 = spec.u0();
    let path = format!("{}/{group}", spec.schedule.root.id());
    // Each fixture has a distinct group id, so concurrent runs of other
    // fixtures cannot contribute to this row of the process-wide profile.
    let rounds = || {
        profile::report()["subcycles"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["path"] == path)
            .map(|row| row["rounds"].as_u64().unwrap())
    };
    // With 20 groups and 16 threads, the per-thread cap is two groups,
    // so lane limits of 3, 8 and 64 all give the same batch sizes. Use
    // one such limit to exercise both threaded fallback and threading
    // with lock-step enabled. On one thread, vary the width to exercise
    // fallback, partial batches and a single batch.
    for (threads, lanes, min) in [
        (1, 3, None),
        (1, 8, None),
        (1, 64, None),
        (16, 64, None),
        (1, 3, Some(2)),
        (1, 8, Some(2)),
        (16, 64, Some(2)),
    ] {
        spec.set_min_lockstep_lanes(min.unwrap_or(DEFAULT_MIN_LOCKSTEP_LANES));
        spec.set_threads(threads);
        spec.set_lanes(lanes);
        let what = format!("{case}, {lanes} lanes, {threads} threads, minimum {min:?}");
        let forward = || spec.forward_with_history(&u0, &spec.problem.p);
        let run = if threads > 1 {
            let _profile = PROFILE.lock().unwrap_or_else(|e| e.into_inner());
            let before = rounds().unwrap_or(0);
            let enabled = profile::enabled();
            profile::set_enabled(true);
            let run = forward();
            profile::set_enabled(enabled);
            let after = rounds().unwrap_or_else(|| panic!("{what}: missing group profile"));
            assert_eq!(
                after > before,
                min.is_some(),
                "{what}: lock-step rounds in this run: {}",
                after - before
            );
            run
        } else {
            forward()
        }
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_bitwise(alone, &run, &what);
        assert_group_local(spec, &what);
    }
}

/// D231, spec/partitioning.md §3.1 rule 5: a group whose integration
/// fails ends its lane alone; the run in batches returns the error of the
/// run of every group alone (the first failed group's, in group order).
#[test]
fn a_failing_group_in_a_batch_fails_as_alone() {
    let (rc, mut model) = fixture_inputs("limits");
    model["index_sets"]["cell"]["size"] = 4.into();
    let vars = &mut model["models"]["Box"]["variables"];
    vars["c"]["default"] = json!([0.25, 2.0, 0.25, 2.0]);
    vars["s"]["default"] = json!([1.0, -40.0, 1.0, 40.0]);
    let path = write_inputs("lanes_fail", rc, model);
    let (alone, _) = try_run_lanes(&path, &scratch(&["lanes_fail", "alone"]), 1, Some(1));
    let err = alone.expect_err("the second group fails");
    assert!(err.to_string().contains("DtLessThanMin"), "{err}");
    for threads in [1, 3] {
        for lanes in [2, 3, 8] {
            let (r, _) = try_run_lanes(
                &path,
                &scratch(&["lanes_fail", &format!("{lanes}x{threads}")]),
                threads,
                Some(lanes),
            );
            assert_eq!(
                r.err(),
                Some(err.clone()),
                "{lanes} lanes, {threads} threads"
            );
        }
    }
}

#[test]
fn a_failing_leaf_has_the_same_invocation_path_in_pooled_groups() {
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "group_domain_failure"},
        "index_sets": {"cell": {"kind": "interval", "size": 2}},
        "models": {"Box": {
            "variables": {
                "u": {"type": "unknown", "shape": ["cell"], "default": [2.0, 0.5]}
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                         "ranges": {"i": {"from": "cell"}}, "expr": -1.0}}
            ]
        }},
        "solver": {"stiffness": "low", "time_span": {"start": 0, "end": 1}}
    });
    let rc = json!({
        "esm_integrator": "0.1.0",
        "operators": {"decay": {"select": {"components": "Box"}}},
        "step": {"dt": 1},
        "schedule": {"sequence": [{
            "id": "groups",
            "subcycle": {"sequence": [{
                "id": "fixed",
                "leaf": "decay",
                "alg": "ForwardEuler",
                "dt": "step",
                "domain": {"nonnegative": "all"}
            }]},
            "group": ["cell"],
            "limits": [{"max": 1}],
            "resolution": "none"
        }]}
    });
    let path = write_inputs("lane_leaf_error_path", rc, model);
    let run = |name, lanes| {
        try_run_lanes(
            &path,
            &scratch(&["lane_leaf_error_path", name]),
            1,
            Some(lanes),
        )
        .0
        .expect_err("the second group's updated state violates the domain")
    };
    let standalone = run("alone", 1);
    assert!(
        standalone
            .to_string()
            .contains("DomainViolation at 0/fixed#1"),
        "{standalone}"
    );
    assert_eq!(standalone, run("pooled", 2));
}

/// D231, spec/partitioning.md §3.1 rule 5, §3.3: groups at different times
/// share a call, and when a batched call fails (here a test hook refuses
/// every call over more than one lane that holds the third cell, as a lane
/// program refuses some batches) its lanes are served again by groups at
/// one time and then alone, with the results of every group alone, bit for
/// bit.
#[test]
fn a_refused_batched_call_is_served_again_lane_by_lane() {
    use std::sync::atomic::Ordering::Relaxed;
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let r: Vec<f64> = (0..20).map(|i| 0.05 * 1.2f64.powi(i)).collect();
    let idx = |v: &str, i: &str| json!({"op": "index", "args": [v, i]});
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "mixed_time_groups"},
        "index_sets": {"cell": {"kind": "interval", "size": r.len()}},
        "models": {"Mix": {
            "variables": {
                "u": {"type": "unknown", "shape": ["cell"], "default": 1.5},
                "r": {"type": "parameter", "shape": ["cell"], "default": r}
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                    "ranges": {"i": {"from": "cell"}},
                    "expr": {"op": "*", "args": [idx("r", "i"), "t",
                        {"op": "-", "args": [0.25, idx("u", "i")]}]}}}
            ]
        }},
        "solver": {"stiffness": "low", "time_span": {"start": 0, "end": 4}}
    });
    let rc = json!({
        "esm_integrator": "0.1.0",
        "operators": {"decay": {"select": {"components": "Mix"}}},
        "step": {"dt": 2},
        "schedule": {"sequence": [{
            "id": "groups",
            "subcycle": {"sequence": [{
                "leaf": "decay",
                "alg": "ForwardEuler",
                "dt": "step",
                "control": {"dt_scope": "global"}
            }]},
            "group": ["cell"],
            "limits": [{"name": "lim", "expr": {"op": "/", "args": [0.05, "Mix.r"]}}],
            "resolution": "none"
        }]}
    });
    let path = write_inputs("lanes_refused", rc, model);
    let (alone, _) = try_run_lanes(&path, &scratch(&["lanes_refused", "alone"]), 1, Some(1));
    let alone = alone.unwrap_or_else(|e| panic!("{e}"));
    let before = earthsci_integrator::lanes::LANES_EVALUATED_ALONE.load(Relaxed)
        + earthsci_integrator::lanes::LANES_REGROUPED_BY_TIME.load(Relaxed);
    earthsci_integrator::lanes::TEST_REFUSE_CELL.store(3, Relaxed);
    let runs: Vec<_> = [1, 16]
        .into_iter()
        .flat_map(|threads| [3, 8, 64].map(|lanes| (threads, lanes)))
        .map(|(threads, lanes)| {
            let (r, _) = try_run_lanes(
                &path,
                &scratch(&["lanes_refused", &format!("{lanes}x{threads}")]),
                threads,
                Some(lanes),
            );
            (threads, lanes, r)
        })
        .collect();
    earthsci_integrator::lanes::TEST_REFUSE_CELL.store(0, Relaxed);
    for (threads, lanes, r) in runs {
        let r = r.unwrap_or_else(|e| panic!("{lanes} lanes, {threads} threads: {e}"));
        assert_bitwise(&alone, &r, &format!("{lanes} lanes, {threads} threads"));
    }
    let after = earthsci_integrator::lanes::LANES_EVALUATED_ALONE.load(Relaxed)
        + earthsci_integrator::lanes::LANES_REGROUPED_BY_TIME.load(Relaxed);
    assert!(
        after > before,
        "no batched call of groups failed: the case does not exercise the retry"
    );
    let mixed = earthsci_integrator::lanes::MIXED_TIME_LANES.load(Relaxed);
    assert!(
        mixed > 1,
        "no call served groups at different times ({mixed})"
    );
}

/// A box per cell with two species, stiff by each cell's own rate `r`:
/// `u' = −r (u − v) + t/100`, `v' = r (u − v) − v²/2`, its run config a
/// grouped subcycle over the cells whose child is one adaptive Rosenbrock
/// leaf (`alg` with `control`), under the limit `limit` (D232).
fn lockstep_inputs(test: &str, r: &[f64], alg: &str, control: Value, limit: Value) -> PathBuf {
    let n = r.len();
    let idx = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let faq = |expr: Value| {
        json!({"op": "faq", "args": [], "output_idx": ["i"],
            "ranges": {"i": {"from": "cell"}}, "expr": expr})
    };
    let diff = json!({"op": "-", "args": [idx("u"), idx("v")]});
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "lockstep_boxes"},
        "index_sets": {"cell": {"kind": "interval", "size": n}},
        "models": {"Box": {
            "variables": {
                "u": {"type": "unknown", "shape": ["cell"],
                      "default": (0..n).map(|i| 1.0 + 0.05 * i as f64).collect::<Vec<_>>()},
                "v": {"type": "unknown", "shape": ["cell"], "default": 0.2},
                "r": {"type": "parameter", "shape": ["cell"], "default": r}
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                 "rhs": faq(json!({"op": "+", "args": [
                    {"op": "*", "args": [{"op": "-", "args": [idx("r")]}, diff]},
                    {"op": "/", "args": ["t", 100]}]}))},
                {"lhs": {"op": "D", "args": ["v"], "wrt": "t"},
                 "rhs": faq(json!({"op": "-", "args": [
                    {"op": "*", "args": [idx("r"), diff]},
                    {"op": "/", "args": [{"op": "*", "args": [idx("v"), idx("v")]}, 2]}]}))}
            ]
        }},
        "solver": {"stiffness": "high", "time_span": {"start": 0, "end": 8}}
    });
    let rc = json!({
        "esm_integrator": "0.1.0",
        "operators": {"chem": {"select": {"components": "Box"}}},
        "step": {"dt": 4},
        "schedule": {"sequence": [{
            "id": test,
            "subcycle": {
                "leaf": "chem",
                "alg": alg,
                "jacobian": "symbolic",
                "linsolve": {"dense_lu": {}},
                "control": control
            },
            "group": ["cell"],
            "limits": [limit],
            "resolution": "none"
        }]}
    });
    write_inputs(test, rc, model)
}

/// Rates over five decades, so that the cells take different numbers of
/// steps, and reject different attempts.
fn lockstep_rates(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.3 * 10f64.powf(5.0 * i as f64 / (n - 1) as f64))
        .collect()
}

/// The accepted and rejected steps of each group's leaf invocations.
fn leaf_counts(run: &ForwardRun<f64>) -> Vec<(u64, u64)> {
    run.tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Leaf {
                accepted, rejected, ..
            } => Some((*accepted, *rejected)),
            _ => None,
        })
        .collect()
}

/// D232: a grouped subcycle whose groups' children are adaptive Rosenbrock
/// leaves runs them as lanes of lock-step batches, every lane through the
/// same stages together on one thread with its own time, step size,
/// controller and decisions, its evaluations served together in
/// lane-program calls; the run is that of every group alone, bit for bit,
/// across batch sizes and thread counts (spec/partitioning.md §3.1, §3.5),
/// with KPP's controller (D222) and the default one, under one limit for
/// every group and under a limit of each group's own (so that lanes start
/// their substeps at different times).
#[test]
fn lockstep_lanes_match_groups_alone() {
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    use std::sync::atomic::Ordering::Relaxed;
    let r = lockstep_rates(20);
    let kpp = json!({"controller": "KPP", "dt0": 0.6, "reltol": 1e-3, "abstol": 1e-6,
        "dt_scope": "global"});
    let pi = json!({"reltol": 1e-4, "abstol": 1e-8, "dt_scope": "global"});
    let mut rodas3 = pi.clone();
    rodas3["dt0"] = json!(0.6);
    let max = json!({"max": 1.5});
    // Keep different start times but limit the fastest group to 60 substeps.
    let own = json!({"name": "lim", "expr": {"op": "/", "args": [4000, "Box.r"]}});
    let cases = [
        ("kpp_max", "KPP_Rodas3", kpp.clone(), max.clone()),
        ("kpp_own", "KPP_Rodas3", kpp, own.clone()),
        ("rodas3_max", "Rodas3", rodas3, max.clone()),
        ("rodas4_max", "Rodas4", pi.clone(), max),
        ("ros3p_own", "ROS3P", pi, own),
    ];
    let served = earthsci_integrator::lanes::ROUND_LANES_SERVED.load(Relaxed);
    for (case, alg, control, limit) in cases {
        let group = format!("lockstep_{case}");
        let path = lockstep_inputs(&group, &r, alg, control, limit);
        let (alone, spec) = try_run_batches(
            &path,
            &scratch(&["lockstep", case, "alone"]),
            1,
            Some(1),
            false,
        );
        let alone = alone.unwrap_or_else(|e| panic!("{case}: {e}"));
        // The groups diverge: their step and rejection counts differ.
        let counts = leaf_counts(&alone);
        assert!(
            counts.iter().any(|c| c.0 != counts[0].0),
            "{case}: every group took the same steps: {counts:?}"
        );
        assert!(
            counts.iter().any(|c| c.1 > 0),
            "{case}: no group rejected a step: {counts:?}"
        );
        // Both Rodas3 variants reuse stage one's RHS at stage two (D264).
        // Count error-rejected attempts too, since they evaluate the stages.
        if matches!(alg, "Rodas3" | "KPP_Rodas3") {
            let attempts: u64 = counts
                .iter()
                .map(|(accepted, rejected)| accepted + rejected)
                .sum();
            assert_eq!(alone.rhs_calls, 3 * attempts, "{case}: RHS calls");
        }
        let subcycles = grouped_subcycles(&spec.schedule.root);
        assert_eq!(subcycles.len(), 1, "{case}");
        check_lockstep_variants(&spec, &alone, case, &group);
    }
    assert!(
        earthsci_integrator::lanes::ROUND_LANES_SERVED.load(Relaxed) > served,
        "no lock-step round served an evaluation"
    );
    assert!(
        earthsci_integrator::lanes::MAX_GROUP_LANES.load(Relaxed) > 1,
        "no lane-program call served more than one group"
    );
}

/// The sizes of the calls that serve lanes together change no bit, padded
/// calls (every size but 1) included.
#[test]
fn call_sizes_change_no_result() {
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    use earthsci_integrator::lanes::{CallSizes, DEFAULT_CALL_SIZES, GROUP_CALL_OBSERVER};
    thread_local! {
        static CALLS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    fn record(total: usize, take: usize, capacity: usize) {
        if total == 20 {
            CALLS.with_borrow_mut(|calls| calls.push((take, capacity)));
        }
    }
    use earthsci_integrator::{forcing::DataOptions, planned::load_plan_with};
    let r = lockstep_rates(20);
    let control = json!({"controller": "KPP", "dt0": 0.6, "reltol": 1e-3, "abstol": 1e-6,
        "dt_scope": "global"});
    let path = lockstep_inputs("sizes", &r, "KPP_Rodas3", control, json!({"max": 1.5}));
    let dir = scratch(&["sizes", "alone"]);
    let (alone, _) = try_run_batches(&path, &dir, 1, Some(1), false);
    let alone = alone.unwrap();
    for sizes in [&[1][..], &[3, 5], &[64], &DEFAULT_CALL_SIZES] {
        let data = DataOptions {
            call_sizes: CallSizes::new(sizes).unwrap(),
            ..Default::default()
        };
        let lp = load_plan_with::<f64>(&dir, &data).unwrap();
        let spec =
            RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        spec.set_threads(1);
        GROUP_CALL_OBSERVER.set(Some(record));
        spec.set_lanes(64);
        let run = spec
            .forward_with_history(&spec.u0(), &spec.problem.p)
            .unwrap_or_else(|e| panic!("{sizes:?}: {e}"));
        GROUP_CALL_OBSERVER.set(None);
        let calls = CALLS.take();
        match sizes {
            [64] => assert!(calls.starts_with(&[(20, 64)])),
            [3, 5] => assert!(calls.starts_with(&[(5, 5); 4])),
            _ => {}
        }
        assert_bitwise(&alone, &run, &format!("call sizes {sizes:?}"));
    }
}

/// D232, spec/partitioning.md §3.1 rule 5: a group whose leaf fails (here
/// the stiffest cells need more steps than `maxiters` allows) ends its lane
/// alone, and the run of lock-step batches returns the error of the run of
/// every group alone: the first failed group's, in group order.
#[test]
fn a_failing_lane_of_a_lockstep_batch_fails_as_alone() {
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let r = lockstep_rates(12);
    let control = json!({"controller": "KPP", "dt0": 0.6, "reltol": 1e-3, "abstol": 1e-6,
        "maxiters": 9, "dt_scope": "global"});
    let path = lockstep_inputs(
        "lockstep_fail",
        &r,
        "KPP_Rodas3",
        control,
        json!({"max": 4}),
    );
    let (alone, _) = try_run_batches(
        &path,
        &scratch(&["lockstep_fail", "alone"]),
        1,
        Some(1),
        false,
    );
    let err = alone.expect_err("a stiff group fails");
    assert!(err.to_string().contains("MaxIters"), "{err}");
    for threads in [1, 3] {
        for lanes in [2, 5, 12] {
            let (run, _) = try_run_lockstep(
                &path,
                &scratch(&["lockstep_fail", &format!("{lanes}x{threads}")]),
                threads,
                Some(lanes),
                false,
                Some(2),
            );
            assert_eq!(
                run.err(),
                Some(err.clone()),
                "{lanes} lanes, {threads} threads"
            );
        }
    }
}

#[test]
fn a_threaded_leaf_failure_renumbers_the_entire_invocation_path() {
    let r = lockstep_rates(12);
    let control = json!({"controller": "KPP", "dt0": 0.6, "reltol": 1e-3, "abstol": 1e-6,
        "maxiters": 9, "dt_scope": "global"});
    let test = "threaded_failure_prefix";
    let path = lockstep_inputs(test, &r, "KPP_Rodas3", control, json!({"max": 4}));
    let mut rc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut model: Value =
        serde_json::from_slice(&std::fs::read(path.with_file_name("model.esm")).unwrap()).unwrap();
    model["models"]["Tracer"] = json!({
        "variables": {"q": {"type": "unknown", "shape": ["cell"], "default": 1.0}},
        "equations": [{"lhs": {"op": "D", "args": ["q"], "wrt": "t"},
            "rhs": {"op": "-", "args": ["q"]}}]
    });
    rc["operators"]["tracer"] = json!({"select": {"components": "Tracer"}});
    let child = &mut rc["schedule"]["sequence"][0]["subcycle"];
    let mut chem = child.take();
    chem["id"] = json!("chem_fast");
    *child = json!({"sequence": [
        {"id": "chem", "leaf": "tracer", "alg": "RK4", "dt": "step"},
        chem
    ]});
    let path = write_inputs(test, rc, model);
    let failure = |threads, label| {
        let (result, _) = try_run_batches(&path, &scratch(&[test, label]), threads, Some(1), false);
        result.expect_err("a stiff group fails")
    };
    let alone = failure(1, "alone");
    assert!(alone.to_string().contains("/chem_fast#"), "{alone}");
    assert_eq!(failure(3, "threads"), alone);
}

#[test]
fn lockstep_reports_the_first_rhs_document_failure() {
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let test = "lockstep_rhs_fault";
    let control = json!({"controller": "KPP", "dt0": 0.6, "reltol": 1e-3, "abstol": 1e-6,
        "dt_scope": "global"});
    let path = lockstep_inputs(
        test,
        &lockstep_rates(12),
        "KPP_Rodas3",
        control,
        json!({"max": 4}),
    );
    let file = path.with_file_name("model.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    model["index_sets"]["class"] = json!({"kind": "interval", "size": 2});
    let vars = &mut model["models"]["Box"]["variables"];
    vars["table"] = json!({"type": "parameter", "shape": ["class"], "default": [0.0, 1.0]});
    // Plan loading evaluates the RHS at t = 0. At the first positive stage
    // time, two groups fault at different indices, so the first failure matters.
    vars["selector"] = json!({"type": "parameter", "shape": ["cell"],
        "default": [1,1,3,1,1,1,1,4,1,1,1,1]});
    let rhs = &mut model["models"]["Box"]["equations"][0]["rhs"]["expr"];
    let rate = rhs.take();
    *rhs = json!({"op": "+", "args": [rate, {"op": "index", "args": ["table",
        {"op": "floor", "args": [{"op": "ifelse", "args": [
            {"op": ">", "args": ["t", 0]}, {"op": "index", "args": ["selector", "i"]}, 1
        ]}]}
    ]}]});
    std::fs::write(file, serde_json::to_vec(&model).unwrap()).unwrap();
    let failure = |threads, lanes| {
        let dir = scratch(&[test, &format!("{lanes}x{threads}")]);
        try_run_lockstep(&path, &dir, threads, Some(lanes), false, Some(2))
            .0
            .expect_err("the table lookup must fail")
    };
    let alone = failure(1, 1);
    assert!(
        alone.to_string().contains("its right-hand-side document"),
        "{alone}"
    );
    for threads in [1, 3] {
        for lanes in [2, 5, 12] {
            assert_eq!(
                failure(threads, lanes),
                alone,
                "{lanes} lanes, {threads} threads"
            );
        }
    }
}

/// The run's error is the one of the first failing group in their order, with
/// why that group's own evaluation failed, also where a later group of the
/// batch, or of another thread's, failed earlier in time
/// (spec/partitioning.md §3.5).
#[test]
fn lockstep_reports_the_first_groups_own_fault() {
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let test = "lockstep_own_fault";
    let control = json!({"controller": "KPP", "dt0": 0.6, "reltol": 1e-3, "abstol": 1e-6,
        "dt_scope": "global"});
    let path = lockstep_inputs(
        test,
        &lockstep_rates(12),
        "KPP_Rodas3",
        control,
        json!({"max": 4}),
    );
    let file = path.with_file_name("model.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    model["index_sets"]["class"] = json!({"kind": "interval", "size": 2});
    let vars = &mut model["models"]["Box"]["variables"];
    vars["table"] = json!({"type": "parameter", "shape": ["class"], "default": [0.0, 1.0]});
    // Cell 8 looks up the index 4 from its first stage on, and cell 3 the
    // index 3 once the time is past 2.
    let at = |v: [f64; 2], other: f64| -> Vec<f64> {
        (1..=12)
            .map(|i| {
                if i == 3 {
                    v[0]
                } else if i == 8 {
                    v[1]
                } else {
                    other
                }
            })
            .collect()
    };
    vars["selector"] =
        json!({"type": "parameter", "shape": ["cell"], "default": at([3.0, 4.0], 1.0)});
    vars["from"] = json!({"type": "parameter", "shape": ["cell"], "default": at([2.0, 0.0], 0.0)});
    let rhs = &mut model["models"]["Box"]["equations"][0]["rhs"]["expr"];
    let rate = rhs.take();
    let cell = |v: &str| json!({"op": "index", "args": [v, "i"]});
    *rhs = json!({"op": "+", "args": [rate, {"op": "index", "args": ["table",
        {"op": "floor", "args": [{"op": "ifelse", "args": [
            {"op": ">", "args": ["t", cell("from")]}, cell("selector"), 1
        ]}]}
    ]}]});
    std::fs::write(file, serde_json::to_vec(&model).unwrap()).unwrap();
    let failure = |threads, lanes| {
        let dir = scratch(&[test, &format!("{lanes}x{threads}")]);
        try_run_lockstep(&path, &dir, threads, Some(lanes), false, Some(2))
            .0
            .expect_err("the table lookup must fail")
    };
    let alone = failure(1, 1);
    assert!(
        alone.to_string().contains("its right-hand-side document"),
        "{alone}"
    );
    for threads in [1, 3] {
        for lanes in [2, 5, 12] {
            assert_eq!(
                failure(threads, lanes),
                alone,
                "{lanes} lanes, {threads} threads"
            );
        }
    }
}

/// D232, spec/partitioning.md §3.5: a shared call for the right-hand sides or
/// Jacobians of a lock-step batch that fails where every group's own
/// evaluation succeeds (the test hook refuses every call over more than one
/// lane that holds the third cell) ends the run in an error that names both
/// outcomes. The groups' own evaluations are never the result.
#[test]
fn a_shared_call_of_a_lockstep_batch_that_fails_alone_nowhere_is_an_error() {
    use std::sync::atomic::Ordering::Relaxed;
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let r = lockstep_rates(10);
    let control = json!({"controller": "KPP", "dt0": 0.6, "reltol": 1e-3, "abstol": 1e-6,
        "dt_scope": "global"});
    let path = lockstep_inputs(
        "lockstep_refused",
        &r,
        "KPP_Rodas3",
        control,
        json!({"max": 4}),
    );
    let run = |threads, lanes| {
        let dir = scratch(&["lockstep_refused", &format!("{lanes}x{threads}")]);
        try_run_lockstep(&path, &dir, threads, Some(lanes), false, Some(2)).0
    };
    run(1, 10).unwrap_or_else(|e| panic!("{e}"));
    earthsci_integrator::lanes::TEST_REFUSE_CELL.store(3, Relaxed);
    let runs = [(1, 4), (1, 10), (3, 10)].map(|(threads, lanes)| run(threads, lanes));
    earthsci_integrator::lanes::TEST_REFUSE_CELL.store(0, Relaxed);
    for run in runs {
        let e = run.expect_err("the shared call failed").to_string();
        assert!(
            e.contains("failed in a call shared with other groups")
                && e.contains("cell 3 refused")
                && e.contains("succeeded alone"),
            "{e}"
        );
    }
}

/// D232: a grouped subcycle runs in lock-step batches only when a batch,
/// at most the lane count and `ceil(groups / threads)` groups, would hold
/// at least the minimum (default 8; never fewer than 2), since a smaller
/// batch's calls are of one lane each.
#[test]
fn lockstep_batches_hold_at_least_the_minimum() {
    use earthsci_integrator::schedule::{lockstep_batch, DEFAULT_MIN_LOCKSTEP_LANES};
    let d = DEFAULT_MIN_LOCKSTEP_LANES;
    assert_eq!(d, 8);
    // EqWeFiC's column: 59 levels.
    assert_eq!(lockstep_batch(64, 59, 1, d), Some(59));
    assert_eq!(lockstep_batch(8, 59, 1, d), Some(8));
    assert_eq!(lockstep_batch(64, 59, 16, d), None, "4 levels per thread");
    assert_eq!(lockstep_batch(3, 59, 1, d), None);
    assert_eq!(lockstep_batch(64, 59, 7, d), Some(9));
    assert_eq!(lockstep_batch(64, 59, 8, d), Some(8));
    assert_eq!(lockstep_batch(64, 59, 9, d), None, "7 levels per thread");
    assert_eq!(lockstep_batch(64, 59, 16, 2), Some(4));
    assert_eq!(lockstep_batch(64, 59, 16, 0), Some(4), "below 2 means 2");
    assert_eq!(lockstep_batch(1, 59, 1, 0), None, "one lane is no batch");
    assert_eq!(lockstep_batch(64, 59 * 300, 16, d), Some(64));
}

/// Salt boxes over `n` cells and two salts, one group per cell (D252): the
/// total `T` relaxes towards its inflow `Tin` at the cell's own rate `r`
/// (a forward Euler leaf), a map takes a tenth of the solid `E` out of the
/// total, and a solve finds the solid, `0 = 1 - (T - E)/K` with `E ≥ 0`, by
/// MOSAIC's relaxation over each cell and salt (box_relax_group's
/// observeds) or by Newton's method, warm started from the substep before.
/// The cells' substeps are `0.3/r` under the limits, over two decades of
/// `r`, so the groups take different numbers of substeps and passes.
/// `wrap` changes the subcycle's child before it is written.
fn node_inputs(test: &str, n: usize, solve: Value, wrap: impl Fn(Value) -> Value) -> PathBuf {
    let ix = |v: &str| json!({"op": "index", "args": [v, "i", "j"]});
    let faq2 = |expr: Value| {
        json!({"op": "faq", "args": [], "output_idx": ["i", "j"],
            "ranges": {"i": {"from": "cell"}, "j": {"from": "salt"}}, "expr": expr})
    };
    let grid = |f: &dyn Fn(usize, usize) -> f64| -> Value {
        json!((0..n)
            .map(|i| (0..2).map(|j| f(i, j)).collect::<Vec<_>>())
            .collect::<Vec<_>>())
    };
    let x = n.max(2) as f64 - 1.0;
    let cell = |i: usize| i as f64 / x;
    let obs =
        |name: &str| json!({"type": "unknown", "shape": ["cell", "salt"], "description": name});
    let model = json!({
        "esm": "2.1.0",
        "metadata": {"name": "lockstep_salts"},
        "index_sets": {"cell": {"kind": "interval", "size": n},
                       "salt": {"kind": "interval", "size": 2}},
        "models": {"Salt": {
            "variables": {
                "E": {"type": "unknown", "shape": ["cell", "salt"], "lb": 0.0},
                "E0": {"type": "parameter", "shape": ["cell", "salt"],
                       "default": grid(&|i, j| if j == 0 && i % 3 == 1 { 0.005 } else { 0.0 })},
                "T": {"type": "unknown", "shape": ["cell", "salt"],
                      "default": grid(&|i, j| if j == 0 { 10.0 - 8.0 * cell(i) } else { 10.0 - 5.0 * cell(i) })},
                "Tin": {"type": "parameter", "shape": ["cell", "salt"],
                        "default": grid(&|i, j| if j == 0 { 12.0 - 9.0 * cell(i) } else { 4.0 + 3.0 * cell(i) })},
                "K": {"type": "parameter", "shape": ["cell", "salt"],
                      "default": grid(&|i, j| if j == 0 { 4.0 - 2.0 * cell(i) } else { 0.1 + 1.9 * cell(i) })},
                "r": {"type": "parameter", "shape": ["cell"],
                      "default": (0..n).map(|i| 0.3 * 10f64.powf(2.0 * cell(i))).collect::<Vec<_>>()},
                "L": obs("the liquid, T - E: relax's capacity"),
                "S": obs("the saturation ratio L/K"),
                "g": obs("S - 1"),
                "phi": obs("relax's measure"),
                "small": obs("relax's snap"),
                "full": obs("relax's stop"),
                "T_taken": obs("the total after the map takes a tenth of the solid")
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["T"], "wrt": "t"},
                 "rhs": faq2(json!({"op": "*", "args": [{"op": "index", "args": ["r", "i"]},
                    {"op": "-", "args": [ix("Tin"), ix("T")]}]}))},
                {"lhs": "T_taken", "rhs": faq2(json!({"op": "-", "args": [ix("T"),
                    {"op": "*", "args": [0.1, ix("E")]}]}))},
                {"lhs": "L", "rhs": faq2(json!({"op": "-", "args": [ix("T"), ix("E")]}))},
                {"lhs": "S", "rhs": faq2(json!({"op": "/", "args": [ix("L"), ix("K")]}))},
                {"lhs": "g", "rhs": faq2(json!({"op": "-", "args": [ix("S"), 1.0]}))},
                {"lhs": "phi", "rhs": faq2(json!({"op": "ifelse", "args": [
                    {"op": "and", "args": [{"op": "<=", "args": [ix("E"), 0.0]},
                                           {"op": "<", "args": [ix("S"), 1.0]}]},
                    0.0,
                    {"op": "/", "args": [ix("g"), {"op": "max", "args": [ix("S"), 1.0]}]}]}))},
                {"lhs": "small", "rhs": faq2(json!({"op": "ifelse", "args": [
                    {"op": "and", "args": [{"op": ">", "args": [ix("E"), 0.0]},
                                           {"op": "<", "args": [ix("S"), 1.0]},
                                           {"op": "<", "args": [ix("E"), {"op": "*", "args": [0.01, ix("T")]}]}]},
                    1.0, 0.0]}))},
                {"lhs": "full", "rhs": faq2(json!({"op": "ifelse", "args": [
                    {"op": ">=", "args": [ix("E"), {"op": "*", "args": [0.98, ix("T")]}]}, 1.0, 0.0]}))},
                {"lhs": faq2(json!({"op": "-", "args": [1.0,
                    {"op": "/", "args": [{"op": "-", "args": [ix("T"), ix("E")]}, ix("K")]}]})),
                 "rhs": 0.0}
            ],
            "guesses": {"E": "E0"}
        }},
        "solver": {"time_span": {"start": 0, "end": 0.2}}
    });
    let child = json!({"sequence": [
        {"id": "take", "map": "take"},
        {"id": "inflow", "leaf": "flow", "alg": "ForwardEuler", "dt": "step",
         "control": {"dt_scope": "global"}},
        solve
    ]});
    let rc = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {
            "flow": {"select": {"terms": ["Salt"]}},
            "salt": {"select": {"variables": "Salt.E"}},
            "take": {"map": {"Salt.T": "Salt.T_taken"}}
        },
        // Two steps with 1 to 10 substeps per group (limit 0.3 / r).
        "step": {"dt": 0.1},
        "schedule": {"sequence": [{
            "id": test,
            "subcycle": wrap(child),
            "group": ["cell"],
            "limits": [{"name": "lim", "expr": {"op": "/", "args": [0.3, "Salt.r"]}}],
            "resolution": "none"
        }]}
    });
    write_inputs(test, rc, model)
}

/// The salt boxes of [`node_inputs`] at `path` with a saturation point
/// that reads the state `T` and not the solve's unknown `E`: an invariant
/// observed of the solve (spec/plan.md §6.13, D251).
fn invariant_saturation(path: &std::path::Path) {
    let model_path = path.with_file_name("model.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    fn read_kt(v: &mut Value) -> usize {
        match v {
            Value::Object(o) => {
                let mut n = 0;
                if o.get("op") == Some(&json!("index")) {
                    if let Some(a) = o.get_mut("args").and_then(|a| a.get_mut(0)) {
                        if *a == json!("K") {
                            *a = json!("Kt");
                            n += 1;
                        }
                    }
                }
                n + o.values_mut().map(read_kt).sum::<usize>()
            }
            Value::Array(a) => a.iter_mut().map(read_kt).sum(),
            _ => 0,
        }
    }
    let salt = &mut model["models"]["Salt"];
    assert!(
        read_kt(&mut salt["equations"]) > 0,
        "the model reads K through no index"
    );
    salt["variables"]["Kt"] =
        json!({"type": "unknown", "shape": ["cell", "salt"], "description": "K, raised by T"});
    let ix = |v: &str| json!({"op": "index", "args": [v, "i", "j"]});
    salt["equations"].as_array_mut().unwrap().push(json!({"lhs": "Kt", "rhs": {
        "op": "faq", "args": [], "output_idx": ["i", "j"],
        "ranges": {"i": {"from": "cell"}, "j": {"from": "salt"}},
        "expr": {"op": "*", "args": [ix("K"), {"op": "+", "args": [1.0, {"op": "*", "args": [0.01, ix("T")]}]}]}}}));
    let text = serde_json::to_vec(&model).unwrap();
    std::fs::write(&model_path, text).unwrap();
}

/// The salt boxes of [`node_inputs`] at `path` with both salts of a cell one
/// block, which stops once its salt 1 is 0: a pass that snaps salt 1 to 0
/// stops the cell's salt 2 where it is, at the observeds of the snapped iterate.
fn stop_at_the_snap(path: &std::path::Path) {
    let model_path = path.with_file_name("model.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    // Every third cell starts with a little of salt 1 (`E0`), undersaturated.
    let k = model["models"]["Salt"]["variables"]["K"]["default"]
        .as_array_mut()
        .unwrap();
    for of_cell in k.iter_mut().skip(1).step_by(3) {
        of_cell[0] = json!(20.0);
    }
    let full = model["models"]["Salt"]["equations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|e| e["lhs"] == "full")
        .unwrap();
    let expr = full["rhs"]["expr"].take();
    full["rhs"]["expr"] = json!({"op": "ifelse", "args": [
        {"op": "==", "args": [{"op": "index", "args": ["E", "i", 1]}, 0.0]}, 1.0, expr]});
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
}

/// The salt boxes' solve by MOSAIC's relaxation, each cell and salt a block.
fn relax_solve(maxiter: usize) -> Value {
    json!({"id": "salt_solve", "solve": "salt", "unknowns": ["Salt.E"],
        "method": {"relax": {"capacity": {"Salt.E": "Salt.L"}, "measure": {"Salt.E": "Salt.phi"},
                             "snap": {"Salt.E": "Salt.small"}, "stop": {"Salt.E": "Salt.full"},
                             "group": ["cell", "salt"]},
                   "converged": {"residual": 0.01}, "maxiter": maxiter},
        "warm_start": "previous"})
}

#[test]
fn lifted_direct_uses_each_columns_initial_guesses() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::lifted::{load_lifted_plan_files, LiftedSpec};
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let mut solve = relax_solve(80);
    solve["warm_start"] = json!("initial");
    let path = node_inputs("lifted_salts", 8, solve, |v| v);
    let host = json!({
        "esm": "2.6.0", "metadata": {"name": "Host"},
        "index_sets": {"x": {"kind":"interval", "size": 4},
            "cell": {"kind":"interval", "size": 8}, "salt": {"kind":"interval", "size": 2}},
        "models": {"Salt": {"ref":"./model.esm", "model":"Salt", "lift_over":["x"]}}
    });
    std::fs::write(path.with_file_name("host.esm"), host.to_string()).unwrap();
    let mut rc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    rc["model"] = json!("host.esm");
    rc["esm_integrator"] = json!("0.2.0");
    rc["lifts"] = json!("recorded");
    rc["time"] = json!({"start":0,"duration":1});
    rc["step"]["dt"] = json!(1);
    std::fs::write(&path, rc.to_string()).unwrap();
    let files = plan(&path, &Options::default(), &AstDiffBands)
        .unwrap()
        .files()
        .unwrap();
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let mut spec = LiftedSpec::new(plan, Some(&[1.0])).unwrap();
    assert_eq!(spec.spec.bounds.len(), 2, "one outer step");
    for c in 0..spec.cells() {
        let values = json!({"Salt.E": vec![[0.1 * c as f64; 2]; 8]});
        spec.set(c, values.as_object().unwrap()).unwrap();
    }
    spec.spec.set_lanes(8);
    spec.spec.set_min_lockstep_lanes(2);
    let bits = |s: &LiftedSpec<f64>| {
        s.forward()
            .unwrap()
            .outputs
            .last()
            .unwrap()
            .1
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    spec.spec.set_node_rounds(NodeRounds::Off);
    let want = bits(&spec);
    assert!(want.as_chunks::<4>().0.iter().any(|v| v[0] != v[1]));
    spec.spec.set_node_rounds(NodeRounds::Direct);
    for chunk in [1, 2, 4] {
        spec.set_chunk(chunk);
        let before = direct_served();
        assert_eq!(bits(&spec), want);
        assert!(direct_served() > before);
    }
}

/// The salt boxes' solve by Newton's method.
fn newton_solve() -> Value {
    json!({"id": "salt_solve", "solve": "salt", "unknowns": ["Salt.E"],
        "method": {"newton": {}, "converged": {"residual": 1e-12}, "maxiter": 50},
        "warm_start": "previous"})
}

/// D252: a grouped subcycle whose groups' children are sequences of a map,
/// an explicit leaf and a solve (relaxation or Newton's method), with and
/// without the map as a leading node and with the leaf in a fixed
/// subcycle, runs as lanes of lock-step batches of nodes; the run is that
/// of every group alone, bit for bit, across batch sizes and thread counts,
/// and the groups do share calls.
#[test]
fn lockstep_nodes_match_groups_alone() {
    // The direct driver reports a shared call that another test's hook refuses.
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    use std::sync::atomic::Ordering::Relaxed;
    let same = |c: Value| c;
    let subcycled = |mut c: Value| {
        let leaf = c["sequence"][1].take();
        c["sequence"][1] = json!({"id": "inflow_twice", "subcycle": leaf, "n": 2});
        c
    };
    let served = earthsci_integrator::lanes::NODE_LANES_SERVED.load(Relaxed);
    type Wrap<'a> = &'a dyn Fn(Value) -> Value;
    let mut cell_blocks = relax_solve(80);
    cell_blocks["method"]["relax"]["group"] = json!(["cell"]);
    let cases: Vec<(&str, Value, Wrap, bool)> = vec![
        ("relax", relax_solve(80), &same, false),
        ("relax_after", relax_solve(80), &same, true),
        ("newton", newton_solve(), &same, false),
        ("unrelated_chord", newton_solve(), &same, false),
        ("relax_subcycled", relax_solve(80), &subcycled, false),
        ("relax_invariant", relax_solve(80), &same, false),
        ("relax_snap", cell_blocks, &same, false),
        ("newton_invariant", newton_solve(), &same, false),
    ];
    let mut relax_taken = 0;
    for (case, solve, wrap, after) in cases {
        let group = format!("nodes_{case}");
        let path = node_inputs(&group, 20, solve, wrap);
        if case == "unrelated_chord" {
            let mut rc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let mut other = newton_solve();
            other["id"] = json!("other_solve");
            other["method"]["newton"]["chord"] = json!("subcycle");
            rc["schedule"]["sequence"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": "other", "subcycle": other, "n": 2}));
            std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
        }
        if after {
            let mut rc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            rc["schedule"]["sequence"][0]["after"] = json!("take");
            std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
        }
        if case == "relax_snap" {
            stop_at_the_snap(&path);
        }
        if case.ends_with("_invariant") {
            invariant_saturation(&path);
            let mut rc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            rc["passes"] = json!({"solve_invariants": true});
            std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
        }
        let (alone, spec) = try_run_batches(
            &path,
            &scratch(&["nodes", case, "alone"]),
            1,
            Some(1),
            false,
        );
        let alone = alone.unwrap_or_else(|e| panic!("{case}: {e}"));
        if case.ends_with("_invariant") {
            // D269: a grouped solve reads its invariant observeds too, and
            // the lanes below give the bits of the groups run alone.
            let dir = scratch(&["nodes", case, "alone"]);
            let plan: Value =
                serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
            assert!(
                plan["operators"]["salt"].get("invariant").is_some(),
                "{case}"
            );
        }
        let counts: Vec<Vec<usize>> = alone
            .tape
            .records
            .iter()
            .filter_map(|r| match r {
                TapeRecord::Subcycle {
                    groups: Some(g), ..
                } => Some(g.clone()),
                _ => None,
            })
            .collect();
        assert!(!counts.is_empty(), "{case}: no grouped subcycle record");
        assert!(
            counts.iter().flatten().any(|&c| c != counts[0][0]),
            "{case}: every group took the same substeps: {counts:?}"
        );
        assert_eq!(grouped_subcycles(&spec.schedule.root).len(), 1, "{case}");
        let case_served = earthsci_integrator::lanes::NODE_LANES_SERVED.load(Relaxed);
        spec.set_lockstep_nodes(true);
        let kernel = earthsci_integrator::lanes::RELAX_KERNEL_SOLVES.load(Relaxed);
        let kept = earthsci_integrator::lanes::LANES_KEPT.load(Relaxed);
        check_lockstep_variants(&spec, &alone, case, &group);
        let made = earthsci_integrator::lanes::RELAX_KERNEL_SOLVES.load(Relaxed) - kernel;
        eprintln!("{case}: {made} solves' passes made by the kernel");
        if case.starts_with("relax") {
            assert!(made > 0, "{case}: the lanes' kernel made no solve's passes");
            // Its solves stop at their first snapped iterate, the one
            // evaluation they make in shared calls: none follows to keep for.
            assert!(
                case == "relax_snap" || earthsci_integrator::lanes::LANES_KEPT.load(Relaxed) > kept,
                "{case}: no lane kept what a pass does not change"
            );
        }
        let n = earthsci_integrator::lanes::NODE_LANES_SERVED.load(Relaxed) - case_served;
        eprintln!("{case}: {n} evaluations served by node rounds");
        assert!(n > 0, "{case}: no node round served an evaluation");
        spec.set_node_rounds(NodeRounds::Off);
        let own = solve_counts(&spec, &group);
        assert!(own.values().any(|&n| n > 0), "{case}: no solve counted");
        for rounds in [NodeRounds::Direct, NodeRounds::DirectMasked] {
            spec.set_node_rounds(rounds);
            spec.set_lanes(64);
            spec.set_min_lockstep_lanes(2);
            let before = direct_served();
            let counts = solve_counts(&spec, &group);
            assert_eq!(own, counts, "{case}, {rounds:?}: the solves' counts");
            let taken = direct_served() - before;
            if case == "relax" {
                relax_taken = taken;
            } else if case == "relax_invariant" {
                // A solve takes its invariant observeds, and its first
                // evaluation as well, which reads them.
                let solves: u64 = (own.iter())
                    .filter(|(field, _)| field.ends_with(" invocations"))
                    .map(|(_, n)| n)
                    .sum();
                assert_eq!(taken, relax_taken + solves as usize, "{rounds:?}");
            }
            let before = direct_served();
            let kernel = earthsci_integrator::lanes::RELAX_KERNEL_SOLVES.load(Relaxed);
            check_lockstep_variants(&spec, &alone, &format!("{case}, {rounds:?}"), &group);
            let made = earthsci_integrator::lanes::RELAX_KERNEL_SOLVES.load(Relaxed) - kernel;
            assert_eq!(
                made > 0,
                case.starts_with("relax"),
                "{case}, {rounds:?}: solves whose passes the lanes share"
            );
            assert!(
                direct_served() > before,
                "{case}, {rounds:?}: no node took a value from a shared call"
            );
        }
    }
    assert!(
        earthsci_integrator::lanes::NODE_LANES_SERVED.load(Relaxed) > served,
        "no node round served an evaluation"
    );
    assert!(
        earthsci_integrator::lanes::MAX_GROUP_LANES.load(Relaxed) > 1,
        "no lane-program call served more than one group"
    );
}

/// The columns of a lifted run whose groups the direct driver takes in one
/// batch have the bits of each column run alone with every group alone, the
/// columns' parameters and run-time arrays unlike. Lanes of several columns
/// share calls: a call holds more lanes than a column has groups. So has a
/// relaxation over the whole column, without a grouped subcycle, whose passes
/// the columns make together. With the finished lanes masked, every call is as
/// wide as the batch, though the columns take unlike numbers of passes. A
/// shared call that fails is an error of the run.
#[test]
fn groups_of_several_columns_share_calls() {
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    use earthsci_integrator::lanes::{COLUMN_BUFFER_OBSERVER, GROUP_CALL_OBSERVER};
    use earthsci_integrator::lifted::{load_lifted_plan_files_with_array_inputs, LiftedSpec};
    thread_local! {
        static BUFFERS: std::cell::RefCell<std::collections::BTreeSet<(String, bool)>> =
            const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
        static WIDTHS: std::cell::RefCell<std::collections::BTreeSet<usize>> =
            const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
    }
    use std::sync::atomic::Ordering::Relaxed;
    const X: usize = 4;
    const N: usize = 12;
    for (case, solve) in [
        ("relax", relax_solve(80)),
        ("owned", relax_solve(80)),
        ("newton", newton_solve()),
        ("whole", relax_solve(80)),
    ] {
        let path = node_inputs(&format!("columns_{case}"), N, solve, |c| c);
        let dir = path.parent().unwrap();
        let read = |name: &str| -> Value {
            serde_json::from_slice(&std::fs::read(dir.join(name)).unwrap()).unwrap()
        };
        let mut column = read("model.esm");
        let vars = &mut column["models"]["Salt"]["variables"];
        // A scalar beside the arrays: the total's inflow, scaled.
        vars["gain"] = json!({"type": "parameter", "default": 1.0});
        // An array with the same values in every column, summed over with a
        // state, so that the lanes of a call read one buffer of it.
        vars["w"] = json!({"type": "parameter", "shape": ["salt"], "default": [0.25, 0.75]});
        let by_x = |v: &Value, f: &dyn Fn(usize, f64) -> f64| -> Value {
            fn each(v: &Value, f: &dyn Fn(f64) -> f64) -> Value {
                match v {
                    Value::Array(a) => a.iter().map(|v| each(v, f)).collect(),
                    v => json!(f(v.as_f64().unwrap())),
                }
            }
            (0..X).map(|x| each(v, &|v| f(x, v))).collect()
        };
        let mut surface = json!({"gain": {"type": "parameter", "shape": ["x"],
            "default": (0..X).map(|x| 1.0 + 0.1 * x as f64).collect::<Vec<_>>()},
            "w": {"type": "parameter", "shape": ["x", "salt"], "default": vec![[0.25, 0.75]; X]}});
        for (name, shape) in [
            ("Tin", json!(["x", "cell", "salt"])),
            ("r", json!(["x", "cell"])),
        ] {
            let f: &dyn Fn(usize, f64) -> f64 = if name == "r" {
                &|x, v| v * (1.0 + 0.2 * x as f64)
            } else {
                &|x, v| v + 0.3 * x as f64
            };
            surface[name] = json!({"type": "parameter", "shape": shape,
                "default": by_x(&vars[name]["default"], f)});
        }
        if case == "owned" {
            vars["next_gain"] = json!({"type": "unknown"});
            column["models"]["Salt"]["equations"]
                .as_array_mut()
                .unwrap()
                .push(json!({"lhs": "next_gain", "rhs": {"op": "*", "args": ["gain", 0.99]}}));
        }
        let flow = &mut column["models"]["Salt"]["equations"][0]["rhs"]["expr"];
        *flow = json!({"op": "*", "args": ["gain", flow.take()]});
        let taken = &mut column["models"]["Salt"]["equations"][1]["rhs"]["expr"];
        let index = |args: Value| json!({"op": "index", "args": args});
        *taken = json!({"op": "-", "args": [taken.take(), {"op": "*", "args": [0.01, {"op": "faq",
            "args": [], "output_idx": [], "ranges": {"k": {"from": "salt"}},
            "expr": {"op": "*", "args": [index(json!(["w", "k"])), index(json!(["T", "i", "k"]))]}}]}]});
        column.as_object_mut().unwrap().remove("solver");
        let mut sets = column["index_sets"].clone();
        sets["x"] = json!({"kind": "interval", "size": X});
        let couple = |name: &str| {
            json!({"type": "variable_map", "transform": "param_to_var",
                "from": format!("Surface.{name}"), "to": format!("Salt.{name}")})
        };
        let mut host = json!({
            "esm": "2.6.0", "metadata": {"name": "Host"}, "index_sets": sets,
            "models": {
                "Salt": {"ref": "./column.esm", "model": "Salt", "lift_over": ["x"]},
                "Surface": {"variables": surface, "equations": []}
            },
            "coupling": [couple("gain"), couple("Tin"), couple("r"), couple("w")]
        });
        let mut rc = read("run.json");
        rc["esm_integrator"] = json!("0.2.0");
        rc["model"] = json!("host.esm");
        rc["lifts"] = json!("recorded");
        rc["time"] = json!({"start": 0, "duration": 2});
        // The map of the groups, first over each whole column alone: what it
        // builds for a column's arrays then is what the shared calls find.
        let children = rc["schedule"]["sequence"].as_array_mut().unwrap();
        children.insert(0, json!({"id": "take_alone", "map": "take"}));
        if case == "owned" {
            // Each lane now enters the shared groups with its own changed parameters.
            host["coupling"].as_array_mut().unwrap().remove(0);
            rc["operators"]["update"] = json!({"map": {"Salt.gain": "Salt.next_gain"}});
            rc["schedule"]["sequence"][0]["map"] = json!("update");
        }
        rc["step"]["dt"] = json!(1);
        if case == "whole" {
            rc["schedule"] = rc["schedule"]["sequence"][1]["subcycle"].take();
            rc["time"]["duration"] = json!(0.25);
            rc["step"]["dt"] = json!(0.0125);
        }
        for (name, v) in [
            ("column.esm", &column),
            ("host.esm", &host),
            ("lifted.json", &rc),
        ] {
            std::fs::write(dir.join(name), serde_json::to_vec(v).unwrap()).unwrap();
        }
        let files = plan(&dir.join("lifted.json"), &Options::default(), &AstDiffBands)
            .unwrap_or_else(|e| panic!("{case}: {e}"))
            .files()
            .unwrap();
        let arrays = ["Salt.Tin", "Salt.r", "Salt.w"].map(String::from);
        let loaded =
            load_lifted_plan_files_with_array_inputs::<f64>(&files, &Default::default(), &arrays)
                .unwrap();
        let mut spec = LiftedSpec::new(loaded, None).unwrap();
        if case != "whole" {
            assert_eq!(spec.spec.bounds.len(), 3, "two outer steps");
        }
        spec.spec.set_min_lockstep_lanes(2);
        spec.spec.set_node_rounds(NodeRounds::Off);
        let bits = |spec: &LiftedSpec<f64>| -> Vec<Vec<u64>> {
            let run = spec.forward().unwrap_or_else(|e| panic!("{case}: {e}"));
            (run.outputs.iter())
                .map(|(_, u)| u.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        let alone = bits(&spec);
        // No increment bindings. The last column runs alone even with rounds off.
        spec.set_chunk(X - 1);
        assert_eq!(bits(&spec), alone);
        if case == "relax" {
            spec.set_chunk(X);
            spec.spec.set_node_rounds(NodeRounds::DirectMasked);
            spec.spec.set_lanes(4);
            GROUP_CALL_OBSERVER.set(Some(|width, _, _| {
                WIDTHS.with_borrow_mut(|w| _ = w.insert(width))
            }));
            let limited = bits(&spec);
            GROUP_CALL_OBSERVER.set(None);
            assert_eq!(limited, alone);
            // Four groups per column, each with at most two salt lanes.
            let widths = WIDTHS.take();
            assert!(matches!(widths.last(), Some(1..=8)), "{widths:?}");
            spec.spec.set_lanes(N);
        }
        for rounds in [NodeRounds::Direct, NodeRounds::DirectMasked] {
            spec.spec.set_node_rounds(rounds);
            for chunk in [1, 3, X] {
                spec.set_chunk(chunk);
                GROUP_CALL_OBSERVER.set(Some(|width, _, _| {
                    WIDTHS.with_borrow_mut(|w| _ = w.insert(width))
                }));
                let check_buffers = case == "relax" && chunk == X;
                if check_buffers {
                    COLUMN_BUFFER_OBSERVER.set(Some(|name, shared| {
                        BUFFERS.with_borrow_mut(|b| _ = b.insert((name.to_owned(), shared)));
                    }));
                }
                let run = bits(&spec);
                if check_buffers {
                    COLUMN_BUFFER_OBSERVER.set(None);
                    let buffers = BUFFERS.take();
                    assert!(buffers.contains(&("Salt.w".into(), true)), "{buffers:?}");
                    assert!(!buffers.contains(&("Salt.w".into(), false)), "{buffers:?}");
                    assert!(buffers.contains(&("Salt.r".into(), false)), "{buffers:?}");
                }
                GROUP_CALL_OBSERVER.set(None);
                assert_eq!(run, alone, "{case}, {rounds:?}, {chunk} columns");
                let widths = WIDTHS.take();
                let what =
                    format!("{case}, {rounds:?}, {chunk} columns: calls of {widths:?} lanes");
                // Each cell of a column has two salts.
                let one = if case == "whole" { 2 * N } else { N };
                assert!(chunk == 1 || widths.last() > Some(&one), "{what}");
                // A solve over a column that runs by itself makes shared calls too.
                assert!(case != "whole" || !widths.is_empty(), "{what}");
                // The last chunk may hold fewer columns.
                let batches = [chunk, X - X / chunk * chunk];
                let full = |w: &usize| batches.iter().any(|n| *w == n * N || *w == 2 * n * N);
                match rounds {
                    NodeRounds::DirectMasked => assert!(widths.iter().all(full), "{what}"),
                    _ => assert!(case == "newton" || !widths.iter().all(full), "{what}"),
                }
            }
            // A shared call that fails where every lane's own succeeds is an
            // error of the run, not a reason for the lanes' own results.
            earthsci_integrator::lanes::TEST_REFUSE_CELL.store(3, Relaxed);
            let refused = spec.forward().map(|_| ());
            earthsci_integrator::lanes::TEST_REFUSE_CELL.store(0, Relaxed);
            let e = refused.expect_err("the shared call failed").to_string();
            assert!(
                e.contains("cell 3 refused") && e.contains("succeeded alone"),
                "{case}, {rounds:?}: {e}"
            );
        }
    }
}

/// A forward Euler leaf that binds its step's length, and holds an input:
/// its documents are evaluated for the lanes together, each lane at its own
/// length, which the groups' limits make all unlike, with the bits of every
/// group alone. Every step takes its right-hand side from a shared call, and
/// its held input's value where it has one.
#[test]
fn lanes_of_a_leaf_have_their_own_step_length() {
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let mut plain = 0;
    for (case, held) in [("plain", false), ("held", true)] {
        let group = format!("nodes_step_{case}");
        let path = node_inputs(&group, 20, relax_solve(80), |mut c: Value| {
            c["sequence"][1]["bind_dt"] = json!({"Salt.h": "leaf"});
            if held {
                c["sequence"][1]["freeze"] = json!(["Salt.Q"]);
            }
            c
        });
        let model_path = path.with_file_name("model.esm");
        let mut model: Value =
            serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
        let salt = &mut model["models"]["Salt"];
        // Keep every 0.3 / r distinct and below the outer step.
        let rates: Vec<_> = (4..24).map(f64::from).collect();
        salt["variables"]["r"]["default"] = json!(rates);
        salt["variables"]["h"] = json!({"type": "parameter", "default": 1.0});
        let equations = salt["equations"].as_array_mut().unwrap();
        // The inflow over a step of its length: implicit in the total.
        let mut inflow = equations[0]["rhs"].clone();
        let rate = inflow["expr"].take();
        inflow["expr"] = json!({"op": "/", "args": [rate, {"op": "+", "args": [1.0,
            {"op": "*", "args": ["h", {"op": "index", "args": ["r", "i"]}]}]}]});
        if held {
            let mut read = inflow.clone();
            read["expr"] = json!({"op": "*", "args": [
                {"op": "index", "args": ["Q", "i", "j"]},
                {"op": "+", "args": [1.0, {"op": "*", "args": [0.01, "h"]}]}]});
            equations[0]["rhs"] = read;
            salt["variables"]["Q"] = json!({"type": "unknown", "shape": ["cell", "salt"],
                "description": "the inflow"});
            salt["equations"]
                .as_array_mut()
                .unwrap()
                .push(json!({"lhs": "Q", "rhs": inflow}));
        } else {
            equations[0]["rhs"] = inflow;
        }
        std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();
        let dir = scratch(&["nodes", "step", case]);
        let (alone, spec) = try_run_batches(&path, &dir, 1, Some(1), false);
        let alone = alone.unwrap_or_else(|e| panic!("{case}: {e}"));
        assert!(0.3 / rates[0] < spec.macro_dt);
        let steps: usize = (alone.tape.records.iter())
            .filter_map(|r| match r {
                TapeRecord::Subcycle { groups, .. } => groups.as_ref(),
                _ => None,
            })
            .flatten()
            .sum();
        for rounds in [NodeRounds::Direct, NodeRounds::DirectMasked] {
            spec.set_node_rounds(rounds);
            spec.set_lanes(64);
            spec.set_min_lockstep_lanes(2);
            spec.set_threads(1);
            let before = direct_served();
            let run = spec.forward_with_history(&spec.u0(), &spec.problem.p);
            let run = run.unwrap_or_else(|e| panic!("{case}, {rounds:?}: {e}"));
            let taken = direct_served() - before;
            assert_bitwise(&alone, &run, &format!("{case}, {rounds:?}"));
            if held {
                assert_eq!(taken, plain + steps, "{rounds:?}: the held inputs' values");
            } else {
                plain = taken;
                assert!(
                    taken > steps,
                    "{rounds:?}: {taken} values for {steps} steps"
                );
            }
            check_lockstep_variants(&spec, &alone, &format!("{case}, {rounds:?}"), &group);
        }
    }
}

/// Inside a group, a held sample is defined where its leaf reads it
/// (spec/methods.md §18.5, D283): with the leaf's inflow held, whatever the
/// sample holds at the other groups' elements, the run is the same bit for
/// bit, every group alone and as lanes of lock-step batches, whose requests
/// are compared by value, on one thread and on several.
#[test]
fn lockstep_nodes_ignore_what_a_held_sample_holds_outside_the_group() {
    // The direct driver reports a shared call that another test's hook refuses.
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    use earthsci_integrator::planned::set_unspecified;
    let group = "nodes_held";
    let path = node_inputs(group, 20, relax_solve(80), |mut c: Value| {
        c["sequence"][1]["freeze"] = json!(["Salt.Q"]);
        c
    });
    let model_path = path.with_file_name("model.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    let salt = &mut model["models"]["Salt"];
    salt["variables"]["Q"] = json!({"type": "unknown", "shape": ["cell", "salt"],
        "description": "the inflow"});
    let equations = salt["equations"].as_array_mut().unwrap();
    let inflow = equations[0]["rhs"].clone();
    let mut read = inflow.clone();
    read["expr"] = json!({"op": "index", "args": ["Q", "i", "j"]});
    equations[0]["rhs"] = read;
    equations.push(json!({"lhs": "Q", "rhs": inflow}));
    std::fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();

    for left in [f64::NAN, 1e300, -3.5] {
        set_unspecified(0.0);
        let (alone, spec) = try_run_batches(&path, &scratch(&["nodes", "held"]), 1, Some(1), false);
        let alone = alone.unwrap_or_else(|e| panic!("held: {e}"));
        set_unspecified(left);
        spec.set_lockstep_nodes(false);
        for threads in [1, 4] {
            spec.set_threads(threads);
            let run = spec
                .forward_with_history(&spec.u0(), &spec.problem.p)
                .unwrap_or_else(|e| panic!("leftovers {left}, {threads} threads: {e}"));
            assert_bitwise(
                &alone,
                &run,
                &format!("leftovers {left}, {threads} threads"),
            );
        }
        spec.set_lockstep_nodes(true);
        check_lockstep_variants(&spec, &alone, &format!("held, leftovers {left}"), group);
        for rounds in [NodeRounds::Direct, NodeRounds::DirectMasked] {
            spec.set_node_rounds(rounds);
            let case = format!("held, leftovers {left}, {rounds:?}");
            check_lockstep_variants(&spec, &alone, &case, group);
        }
    }
}

/// D252, spec/partitioning.md §3.1 rule 5: a group whose solve fails (a
/// relaxation allowed too few passes) ends its lane alone, and the run of
/// lock-step batches of nodes returns the error of the run of every group
/// alone: the first failed group's, in group order.
#[test]
fn a_failing_lane_of_a_node_batch_fails_as_alone() {
    // The kernel reports a shared call that another test's hook refuses.
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let path = node_inputs("nodes_fail", 12, relax_solve(3), |c| c);
    let (alone, _) = try_run_batches(&path, &scratch(&["nodes_fail", "alone"]), 1, Some(1), false);
    let err = alone.expect_err("a slow group's relaxation fails");
    assert!(err.to_string().contains("SolveFailure"), "{err}");
    for threads in [1, 3] {
        for lanes in [2, 5, 12] {
            let (run, _) = try_run_nodes(
                &path,
                &scratch(&["nodes_fail", &format!("{lanes}x{threads}")]),
                threads,
                Some(lanes),
                Some(2),
            );
            assert_eq!(
                run.err(),
                Some(err.clone()),
                "{lanes} lanes, {threads} threads"
            );
        }
    }
}

/// The run of the plan at `rc` by the direct driver, lanes and threads
/// given, batches from two groups on.
fn try_run_direct(
    rc: &Path,
    dir: &Path,
    rounds: NodeRounds,
    threads: usize,
    lanes: usize,
) -> Result<ForwardRun<f64>, earthsci_integrator::Error> {
    let _ = std::fs::remove_dir_all(dir);
    plan(rc, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir))
        .unwrap_or_else(|e| panic!("{}: plan: {e}", rc.display()));
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("{}: load: {e}", dir.display()));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{}: run spec: {e}", dir.display()));
    spec.set_threads(threads);
    spec.set_lanes(lanes);
    spec.set_min_lockstep_lanes(2);
    spec.set_node_rounds(rounds);
    spec.forward_with_history(&spec.u0(), &spec.problem.p)
}

#[test]
fn masked_relaxation_keeps_finished_groups_in_calls() {
    use earthsci_integrator::lanes::GROUP_CALL_OBSERVER;
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    thread_local! {
        static WIDTHS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    fn record(total: usize, _: usize, _: usize) {
        WIDTHS.with_borrow_mut(|w| w.push(total));
    }
    // Rates span two orders of magnitude, so groups finish at different substeps.
    let path = node_inputs("masked_width", 9, relax_solve(80), |c| c);
    let run = |mode| {
        let dir = scratch(&["masked_width", &format!("{mode:?}")]);
        try_run_direct(&path, &dir, mode, 1, 9).unwrap()
    };
    let alone = run(NodeRounds::Off);
    GROUP_CALL_OBSERVER.set(Some(record));
    let masked = run(NodeRounds::DirectMasked);
    GROUP_CALL_OBSERVER.set(None);
    assert_bitwise(&alone, &masked, "masked relaxation");
    let widths = WIDTHS.take();
    // Ordinary nodes have nine lanes. Only relaxation has two salts
    // per group, so its width must always be eighteen.
    assert!(widths.contains(&18));
    assert!(
        widths.iter().all(|&n| matches!(n, 9 | 18)),
        "{:?}",
        widths.iter().find(|&&n| !matches!(n, 9 | 18))
    );
}

const DIRECT: [NodeRounds; 2] = [NodeRounds::Direct, NodeRounds::DirectMasked];

/// The direct driver returns the error of the groups run one after another:
/// where a solve fails, and where a map's document fails at one group in a
/// call shared with others (a table read outside its range).
#[test]
fn a_failing_lane_of_the_direct_driver_fails_as_alone() {
    // The direct driver reports a shared call that another test's hook refuses.
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let solve = node_inputs("direct_fail", 12, relax_solve(3), |c| c);
    let map = node_inputs("direct_map_fail", 12, relax_solve(80), |c| c);
    let model_path = map.with_file_name("model.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    model["index_sets"]["class"] = json!({"kind": "interval", "size": 2});
    let salt = &mut model["models"]["Salt"];
    salt["variables"]["table"] =
        json!({"type": "parameter", "shape": ["class"], "default": [0.0, 1.0]});
    // The map takes from the table, outside it at the cells whose T has
    // fallen below 3.4: the last ones.
    let taken = &mut salt["equations"][1]["rhs"]["expr"];
    let value = taken.take();
    *taken = json!({"op": "+", "args": [value, {"op": "index", "args": ["table",
        {"op": "floor", "args": [{"op": "ifelse", "args": [
            {"op": "<", "args": [{"op": "index", "args": ["T", "i", "j"]}, 3.4]}, 3, 1
        ]}]}
    ]}]});
    std::fs::write(model_path, serde_json::to_vec(&model).unwrap()).unwrap();
    for (case, path) in [("direct_fail", solve), ("direct_map_fail", map)] {
        let (alone, _) = try_run_batches(&path, &scratch(&[case, "alone"]), 1, Some(1), false);
        let err = alone.expect_err("a group fails");
        for (rounds, threads, lanes) in DIRECT
            .into_iter()
            .flat_map(|r| [(r, 1, 5), (r, 1, 12), (r, 3, 12)])
        {
            let dir = scratch(&[case, &format!("{rounds:?}{lanes}x{threads}")]);
            let run = try_run_direct(&path, &dir, rounds, threads, lanes);
            assert_eq!(
                run.err(),
                Some(err.clone()),
                "{case}, {rounds:?}, {lanes} lanes, {threads} threads"
            );
        }
    }
}

/// A shared call of the direct driver that fails where every group's own
/// evaluation succeeds (the test hook refuses every call over more than one
/// lane that holds the third cell) ends the run in an error that names both
/// outcomes. The groups' own evaluations are never the result.
#[test]
fn a_shared_call_that_fails_alone_nowhere_is_an_error() {
    use std::sync::atomic::Ordering::Relaxed;
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let path = node_inputs("direct_refused", 10, relax_solve(80), |c| c);
    let (alone, _) = try_run_batches(
        &path,
        &scratch(&["direct_refused", "alone"]),
        1,
        Some(1),
        false,
    );
    alone.unwrap_or_else(|e| panic!("{e}"));
    earthsci_integrator::lanes::TEST_REFUSE_CELL.store(3, Relaxed);
    // In a node batch the relaxation's passes are such calls.
    let all = [
        NodeRounds::Direct,
        NodeRounds::DirectMasked,
        NodeRounds::Rerun,
    ];
    let runs = all.map(|rounds| {
        let dir = scratch(&["direct_refused", &format!("{rounds:?}")]);
        try_run_direct(&path, &dir, rounds, 1, 10)
    });
    earthsci_integrator::lanes::TEST_REFUSE_CELL.store(0, Relaxed);
    for run in runs {
        let e = run.expect_err("the shared call failed").to_string();
        assert!(
            e.contains("failed in a call shared with other groups")
                && e.contains("cell 3 refused")
                && e.contains("succeeded alone"),
            "{e}"
        );
    }
}

#[test]
fn node_round_leaf_reports_the_rhs_fault() {
    // The kernel reports a shared call that another test's hook refuses.
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let path = node_inputs("nodes_rhs_fault", 4, relax_solve(80), |c| c);
    let model_path = path.with_file_name("model.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(&model_path).unwrap()).unwrap();
    model["index_sets"]["class"] = json!({"kind": "interval", "size": 2});
    let salt = &mut model["models"]["Salt"];
    salt["variables"]["table"] =
        json!({"type": "parameter", "shape": ["class"], "default": [0.0, 1.0]});
    let rhs = &mut salt["equations"][0]["rhs"]["expr"];
    let rate = rhs.take();
    // Only the first cell's first salt has Tin > 11. Its solve on the
    // first substep raises E above 1, so the next RHS faults.
    *rhs = json!({"op": "+", "args": [rate, {"op": "index", "args": ["table",
        {"op": "floor", "args": [{"op": "ifelse", "args": [
            {"op": "and", "args": [
                {"op": ">", "args": [{"op": "index", "args": ["Tin", "i", "j"]}, 11.0]},
                {"op": ">", "args": [{"op": "index", "args": ["E", "i", "j"]}, 1.0]}
            ]}, 3, 1
        ]}]}
    ]}]});
    std::fs::write(model_path, serde_json::to_vec(&model).unwrap()).unwrap();

    let (alone, _) = try_run_batches(
        &path,
        &scratch(&["nodes_rhs_fault", "alone"]),
        1,
        Some(1),
        false,
    );
    let expected = alone.expect_err("the table lookup must fail");
    assert!(
        expected
            .to_string()
            .contains("its right-hand-side document"),
        "{expected}"
    );
    let (batched, _) = try_run_nodes(
        &path,
        &scratch(&["nodes_rhs_fault", "batched"]),
        1,
        Some(4),
        Some(2),
    );
    assert_eq!(batched.expect_err("the batched lookup must fail"), expected);
}

/// D252, spec/partitioning.md §3.1 rule 5: when a batched call of a node
/// round fails (the test hook refuses every call over more than one lane
/// that holds the third cell), its lanes are served again by groups at one
/// time and then alone, and the run is that of every group alone, bit for
/// bit.
#[test]
fn a_refused_node_round_call_is_served_again_lane_by_lane() {
    use std::sync::atomic::Ordering::Relaxed;
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let path = node_inputs("nodes_refused", 10, newton_solve(), |c| c);
    let (alone, _) = try_run_batches(
        &path,
        &scratch(&["nodes_refused", "alone"]),
        1,
        Some(1),
        false,
    );
    let alone = alone.unwrap_or_else(|e| panic!("{e}"));
    let before = earthsci_integrator::lanes::LANES_EVALUATED_ALONE.load(Relaxed)
        + earthsci_integrator::lanes::LANES_REGROUPED_BY_TIME.load(Relaxed);
    earthsci_integrator::lanes::TEST_REFUSE_CELL.store(3, Relaxed);
    let runs: Vec<_> = [(1, 4), (1, 10), (3, 10)]
        .into_iter()
        .map(|(threads, lanes)| {
            let (run, _) = try_run_nodes(
                &path,
                &scratch(&["nodes_refused", &format!("{lanes}x{threads}")]),
                threads,
                Some(lanes),
                Some(2),
            );
            (threads, lanes, run)
        })
        .collect();
    earthsci_integrator::lanes::TEST_REFUSE_CELL.store(0, Relaxed);
    for (threads, lanes, run) in runs {
        let run = run.unwrap_or_else(|e| panic!("{lanes} lanes, {threads} threads: {e}"));
        assert_bitwise(&alone, &run, &format!("{lanes} lanes, {threads} threads"));
    }
    let after = earthsci_integrator::lanes::LANES_EVALUATED_ALONE.load(Relaxed)
        + earthsci_integrator::lanes::LANES_REGROUPED_BY_TIME.load(Relaxed);
    assert!(after > before, "no batched call of a node round failed");
}

/// A box per cell with six species reacting (a stiff, nonlinear network
/// whose Jacobian block is sparse and fills when eliminated), each cell
/// with its own rate `r`. With `grouped`, the run config is a grouped
/// subcycle over the cells whose child is one adaptive Rosenbrock leaf
/// (D232); otherwise the leaf runs over every cell at once.
fn network_inputs(test: &str, r: &[f64], linsolve: Value, grouped: bool) -> PathBuf {
    let n = r.len();
    let x = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let mul = |a: Value, b: Value| json!({"op": "*", "args": [a, b]});
    let add = |a: Value, b: Value| json!({"op": "+", "args": [a, b]});
    let sub = |a: Value, b: Value| json!({"op": "-", "args": [a, b]});
    let faq = |expr: Value| {
        json!({"op": "faq", "args": [], "output_idx": ["i"],
            "ranges": {"i": {"from": "cell"}}, "expr": expr})
    };
    let eq =
        |s: &str, rhs: Value| json!({"lhs": {"op": "D", "args": [s], "wrt": "t"}, "rhs": faq(rhs)});
    // a + b -> c (r), c -> a (1), c + e -> d (r/10), d -> b + f (2),
    // f -> e (r), e -> (0.1).
    let r1 = mul(x("r"), mul(x("a"), x("b")));
    let r2 = x("c");
    let r3 = mul(mul(x("r"), json!(0.1)), mul(x("c"), x("e")));
    let r4 = mul(json!(2), x("d"));
    let r5 = mul(x("r"), x("f"));
    let r6 = mul(json!(0.1), x("e"));
    let state = |v: f64| json!({"type": "unknown", "shape": ["cell"], "default": v});
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "static_block_network"},
        "index_sets": {"cell": {"kind": "interval", "size": n}},
        "models": {"Box": {
            "variables": {
                "a": state(1.0), "b": state(0.8), "c": state(0.1),
                "d": state(0.05), "e": state(0.5), "f": state(0.2),
                "r": {"type": "parameter", "shape": ["cell"], "default": r}
            },
            "equations": [
                eq("a", sub(r2.clone(), r1.clone())),
                eq("b", add(sub(json!(0), r1.clone()), r4.clone())),
                eq("c", sub(sub(r1, r2), r3.clone())),
                eq("d", sub(r3.clone(), r4.clone())),
                eq("e", sub(sub(r5.clone(), r3), r6)),
                eq("f", sub(r4, r5)),
            ]
        }},
        "solver": {"stiffness": "high", "time_span": {"start": 0, "end": 8}}
    });
    let leaf = json!({
        "leaf": "chem",
        "alg": "KPP_Rodas3",
        "jacobian": "symbolic",
        "linsolve": linsolve,
        "control": {"controller": "KPP", "dt0": 0.01, "reltol": 1e-4, "abstol": 1e-9,
            "dt_scope": "global"}
    });
    let node = if grouped {
        json!({"id": "groups", "subcycle": leaf, "group": ["cell"],
            "limits": [{"max": 2}], "resolution": "none"})
    } else {
        let mut l = leaf;
        l["id"] = json!("chem_all");
        l
    };
    let rc = json!({
        "esm_integrator": "0.1.0",
        "operators": {"chem": {"select": {"components": "Box"}}},
        "step": {"dt": 4},
        "schedule": {"sequence": [node]}
    });
    write_inputs(test, rc, model)
}

/// The largest difference of two runs' outputs relative to the larger
/// magnitude (at least 1e-12).
fn largest_relative_difference(a: &ForwardRun<f64>, b: &ForwardRun<f64>) -> f64 {
    assert_eq!(a.outputs.len(), b.outputs.len());
    a.outputs
        .iter()
        .zip(&b.outputs)
        .flat_map(|((_, ua), (_, ub))| ua.iter().zip(ub))
        .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1e-12))
        .fold(0.0, f64::max)
}

/// D246: `static_block_lu` factors each cell's block over the pattern and
/// elimination order the plan records, without pivoting. On a whole-domain
/// leaf and on a grouped subcycle run in lock-step batches (D232), it
/// agrees with `dense_lu` and `block_lu` to roundoff; the lock-step run is
/// that of every group alone, bit for bit.
#[test]
fn static_block_lu_agrees_with_dense_and_batches() {
    let _hook = REFUSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let r = lockstep_rates(12);
    // Whole-domain leaf: block_diagonal storage over 12 cells of 6 species.
    let whole = |solver: Value, name: &str| {
        let path = network_inputs(&format!("static_whole_{name}"), &r, solver, false);
        run(&path, &scratch(&["static_whole", name]))
    };
    let (statik, spec) = whole(json!("static_block_lu"), "static");
    let pattern = spec.schedule.leaves[0]
        .static_pattern
        .as_ref()
        .expect("static_block_lu's pattern");
    assert_eq!(pattern.size(), 6);
    assert_ne!(
        pattern.order(),
        &[0, 1, 2, 3, 4, 5],
        "the recorded order is not the leaf order"
    );
    assert!(pattern.len() < 36, "the block is sparse: {}", pattern.len());
    // The order is the one the plan's own fill belongs to: eliminating in it
    // fills the plan's `lu_pattern` and nothing else.
    let plan = scratch(&["static_whole", "static"]).join("plan.json");
    let plan: Value = serde_json::from_slice(&std::fs::read(plan).unwrap()).unwrap();
    let block = &plan["operators"]["chem"]["structure"]["block"];
    let mut place = [0; 6];
    for (p, &v) in pattern.order().iter().enumerate() {
        place[v] = p + 1;
    }
    let mut fill: Vec<_> = (pattern.entries())
        .map(|(i, j)| json!([place[i], place[j]]))
        .collect();
    fill.sort_by_key(|p| (p[0].as_u64(), p[1].as_u64()));
    assert_eq!(json!(fill), block["lu_pattern"]);
    let (dense, _) = whole(json!({"dense_lu": {}}), "dense");
    let (block, _) = whole(json!({"block_lu": {"pivot": false}}), "block");
    for (what, reference) in [("dense_lu", &dense), ("block_lu", &block)] {
        let d = largest_relative_difference(&statik, reference);
        assert!(d < 1e-9, "against {what}: {d}");
    }

    // Grouped, in lock-step batches and alone.
    let path = network_inputs("static_grouped", &r, json!("static_block_lu"), true);
    let (alone, grouped) = try_run_batches(
        &path,
        &scratch(&["static_grouped", "alone"]),
        1,
        Some(1),
        false,
    );
    let leaves = &grouped.schedule.leaves;
    assert_eq!(leaves.len(), r.len());
    let pattern = leaves[0].static_pattern.as_ref().unwrap();
    assert!(leaves
        .iter()
        .all(|l| Arc::ptr_eq(l.static_pattern.as_ref().unwrap(), pattern)));
    let alone = alone.unwrap();
    for lanes in [3, 8, 64] {
        let (run, _) = try_run_lockstep(
            &path,
            &scratch(&["static_grouped", &format!("{lanes}")]),
            1,
            Some(lanes),
            false,
            Some(2),
        );
        assert_bitwise(
            &alone,
            &run.unwrap(),
            &format!("static_block_lu, {lanes} lanes"),
        );
    }
    let path = network_inputs("static_grouped_dense", &r, json!({"dense_lu": {}}), true);
    let (dense, _) = try_run_batches(
        &path,
        &scratch(&["static_grouped", "dense"]),
        1,
        Some(1),
        false,
    );
    let d = largest_relative_difference(&alone, &dense.unwrap());
    assert!(d < 1e-9, "grouped, against dense_lu: {d}");
}

#[test]
fn static_block_lu_theta_at_zero_skips_the_jacobian() {
    let run_theta = |theta, solver, name: &str| {
        let path = network_inputs(name, &[0.3, 0.7], json!(solver), false);
        let mut rc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let leaf = &mut rc["schedule"]["sequence"][0];
        leaf["alg"] = json!("Theta");
        leaf["theta"] = json!(theta);
        leaf["dt"] = json!(0.25);
        leaf.as_object_mut().unwrap().remove("control");
        std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
        run(&path, &scratch(&[name, "plan"]))
    };

    let (statik, spec) = run_theta(0.0, "static_block_lu", "theta_zero_static");
    let leaf = &spec.schedule.leaves[0];
    assert!(leaf.static_pattern.is_none());
    assert!(leaf
        .take_work(leaf.dofs.len())
        .unwrap()
        .imp()
        .unwrap()
        .jac
        .data()
        .is_empty());
    let (dense, _) = run_theta(0.0, "dense_lu", "theta_zero_dense");
    assert_bitwise(&statik, &dense, "Theta at zero");

    let (statik, spec) = run_theta(0.5, "static_block_lu", "theta_half_static");
    let leaf = &spec.schedule.leaves[0];
    let pattern = leaf.static_pattern.as_ref().unwrap();
    let mut work = leaf.take_work(leaf.dofs.len()).unwrap();
    assert_eq!(work.imp().unwrap().jac.data().len(), 2 * pattern.len());
    let (dense, _) = run_theta(0.5, "dense_lu", "theta_half_dense");
    assert!(largest_relative_difference(&statik, &dense) < 1.0e-10);
}

/// D246: `static_block_lu` needs `block_diagonal` storage and a recorded
/// elimination order, and factors a leaf's W only, not a solve node's.
#[test]
fn static_block_lu_refusals() {
    let r = lockstep_rates(4);
    let path = network_inputs(
        "static_options",
        &r,
        json!({"static_block_lu": {"pivot": true}}),
        false,
    );
    let dir = scratch(&["static_options"]);
    let _ = std::fs::remove_dir_all(&dir);
    // The run-config schema refuses an option.
    assert!(plan(&path, &Options::default(), &AstDiffBands).is_err());
}
