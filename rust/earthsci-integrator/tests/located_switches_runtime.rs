//! Located regime switches (spec/methods.md §18.6, D212) on
//! toy_regime_locate (spec/toy-problems.md §1.19): a grouped subcycle's
//! step-doubling trials hold the regimes `tolerance.locate` names at their
//! trial-start values, and a trial whose end is in another regime is
//! located: the switch is found by root finding on the switching
//! functions, a trial ends there and the next starts in the new regime.
//! `Box.on` is written through an operator definition, `Box.fast`
//! elementwise.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_regime_locate")
}

fn scratch(parts: &[&str]) -> PathBuf {
    let mut d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("located_switches_runtime");
    for p in parts {
        d = d.join(p);
    }
    d
}

fn inputs(case: &str) -> (Value, Value) {
    let rc: Value =
        serde_json::from_slice(&std::fs::read(fixture().join(format!("{case}.run.json"))).unwrap())
            .unwrap();
    let model = serde_json::from_slice(
        &std::fs::read(fixture().join(rc["model"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    (rc, model)
}

fn write_inputs(dir: &Path, mut rc: Value, model: &Value) -> PathBuf {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    rc["model"] = json!("model.esm");
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
    let path = dir.join("run.json");
    std::fs::write(&path, serde_json::to_vec(&rc).unwrap()).unwrap();
    path
}

fn run(rc: &Path, dir: &Path, threads: usize) -> (ForwardRun<f64>, RunSpec<f64>, Value) {
    let _ = std::fs::remove_dir_all(dir);
    plan(rc, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir))
        .unwrap_or_else(|e| panic!("{}: plan: {e}", rc.display()));
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan.json")).unwrap()).unwrap();
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("{}: load: {e}", dir.display()));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{}: run spec: {e}", dir.display()));
    spec.set_threads(threads);
    let out = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{}: forward: {e}", dir.display()));
    (out, spec, plan_json)
}

fn run_case(test: &str, rc: Value, model: &Value) -> (ForwardRun<f64>, RunSpec<f64>, Value) {
    let dir = scratch(&[test]);
    let path = write_inputs(&dir.join("src"), rc, model);
    run(&path, &dir.join("plan"), 1)
}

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

/// The switching document reads the kept threshold through a derived
/// definition of `above` and finds the same crossings with either plan.
#[test]
fn switching_document_is_planned() {
    let (mut rc, mut model) = inputs("locate");
    let bx = &mut model["models"]["Box"];
    bx["variables"]["xc"] = json!({"type": "unknown"});
    bx["variables"]["base_xc"] = json!({"type": "parameter", "default": 0.5});
    bx["equations"].as_array_mut().unwrap().push(json!({
        "lhs": "xc", "rhs": {"op": "*", "args": [2, "base_xc"]}
    }));
    let dir = scratch(&["planned"]);
    let path = write_inputs(&dir.join("src"), rc.clone(), &model);
    let out = dir.join("plan");
    let (located, spec, p) = run(&path, &out, 1);
    let tol = &p["schedule"]["sequence"][0]["tolerance"];
    assert_eq!(tol["locate"], json!(["Box.on", "Box.fast"]), "{tol}");
    assert_eq!(tol["switching"], json!(["Box.on", "Box.fast"]), "{tol}");
    let d = p["derived"]["derived/trials.switching.esm"].clone();
    assert_eq!(d["kind"], json!("switching"), "{d}");
    let doc = std::fs::read_to_string(out.join("derived/trials.switching.esm")).unwrap();
    assert!(doc.contains("above__switching_1"), "{doc}");
    // The switching function refers to the derived definition by name.
    let v: Value = serde_json::from_str(&doc).unwrap();
    assert_eq!(
        v["models"]["Box"]["variables"]["xc"]["update"],
        json!({"kind": "data", "source": "esm_integrator_kept", "from": {"file_variable": "Box.xc"}})
    );
    let ops = &v["models"]["FrozenEval"]["operators"]["above__switching_1"];
    assert_eq!(ops["params"], json!(["v", "c"]), "{ops}");
    assert_eq!(ops["body"], json!({"op": "-", "args": ["v", "c"]}), "{ops}");

    rc["passes"] = json!({"kept_observeds": false});
    let (unshared, _, _) = run_case("planned_unshared", rc, &model);
    assert_eq!(located.tape.records, unshared.tape.records);
    assert_eq!(located.outputs, unshared.outputs);
    for (x, exact) in last(&located, &spec, "Box.x").into_iter().zip([5.0, 7.0]) {
        assert!((x - exact).abs() <= 6e-4, "x {x} vs {exact}");
    }
}

/// Located, x reaches the exact (5, 7) within the bracket and the margin
/// past the switch (D312, D303: 2e-4 of a trial of at most 1, times the
/// slope's change, 3): each
/// trial's slope is that of its regime, and the trial that crosses ends
/// just past the switch. Held only, x is
/// off by up to a substep's change of slope.
#[test]
fn located_switch_is_exact() {
    let (rc, model) = inputs("locate");
    let (out, spec, _) = run_case("locate", rc, &model);
    for (x, exact) in last(&out, &spec, "Box.x").into_iter().zip([5.0, 7.0]) {
        assert!((x - exact).abs() <= 6e-4, "x {x} vs {exact}");
    }
    // y: e^{-kt} until y = yc = 1/2 at t* = ln 2 / k, then twice as fast.
    for (y, k) in last(&out, &spec, "Box.y").into_iter().zip([2.0f64, 50.0]) {
        let ts = std::f64::consts::LN_2 / k;
        let exact = 0.5 * (-2.0 * k * (2.0 - ts)).exp();
        assert!(
            (y - exact).abs() <= 1e-2 * exact + 1e-7,
            "y {y} vs {exact} (k {k})"
        );
    }
    let (rc, model) = inputs("hold");
    let (held, hspec, _) = run_case("hold", rc, &model);
    let err = |o: &ForwardRun<f64>, s: &RunSpec<f64>| {
        last(o, s, "Box.x")
            .into_iter()
            .zip([5.0, 7.0])
            .map(|(x, e): (f64, f64)| (x - e).abs())
            .fold(0.0, f64::max)
    };
    assert!(
        err(&held, &hspec) > 1e2 * err(&out, &spec),
        "held {}",
        err(&held, &hspec)
    );
}

/// Tighter tolerances converge on y: each tenfold tightening of reltol
/// takes the error down.
#[test]
fn located_runs_converge() {
    let mut e = Vec::new();
    for reltol in [1e-3, 1e-4, 1e-5] {
        let (mut rc, model) = inputs("locate");
        rc["schedule"]["sequence"][0]["tolerance"]["reltol"] = json!(reltol);
        let (out, spec, _) = run_case(&format!("conv_{reltol}"), rc, &model);
        let y = last(&out, &spec, "Box.y")[0];
        let ts = std::f64::consts::LN_2 / 2.0;
        let exact = 0.5 * (-4.0 * (2.0 - ts)).exp();
        e.push((y - exact).abs() / exact);
    }
    assert!(e[0] > e[1] && e[1] > e[2], "errors {e:?}");
}

/// The located run on several threads gives the run on one, bit for bit.
#[test]
fn located_trials_on_threads_match_one_thread() {
    let (rc, model) = inputs("locate");
    let dir = scratch(&["threads"]);
    let path = write_inputs(&dir.join("src"), rc, &model);
    let (one, _, _) = run(&path, &dir.join("one"), 1);
    let (many, _, _) = run(&path, &dir.join("many"), 2);
    for ((ta, ua), (tb, ub)) in one.outputs.iter().zip(&many.outputs) {
        assert_eq!(ta.to_bits(), tb.to_bits());
        assert!(ua.iter().zip(ub).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert_eq!(one.rhs_calls, many.rhs_calls);
}

/// Restart files (D198): the located regimes, a pending event and the
/// elements taken held after one last one invocation of the subcycle, and
/// the leading nodes are not left run at its end, so a checkpoint holds all
/// a resumed run needs. Resumed from its macro steps' checkpoints, on one
/// thread and on two, with and without a leading solve, the located run is
/// the uninterrupted one bit for bit.
#[test]
fn located_trials_resume_from_a_checkpoint() {
    for lead in [false, true] {
        let (rc, model) = if lead {
            with_leading_solve("locate")
        } else {
            inputs("locate")
        };
        let dir = scratch(&["resume", if lead { "lead" } else { "plain" }]);
        let path = write_inputs(&dir.join("src"), rc, &model);
        for threads in [1, 2] {
            let (out, spec, _) = run(&path, &dir.join(format!("t{threads}")), threads);
            let resumed = earthsci_integrator::conformance::check_resume(&spec, &out)
                .unwrap_or_else(|e| panic!("lead {lead}, {threads} threads: {e}"));
            assert!(resumed > 0, "no interior checkpoint to resume from");
        }
    }
}

/// `case` with a leading solve: the algebraic `z`, `z + z³ = x` per cell,
/// solved at each substep's start (`after`).
fn with_leading_solve(case: &str) -> (Value, Value) {
    let (mut rc, mut model) = inputs(case);
    let bx = &mut model["models"]["Box"];
    bx["variables"]["z"] = json!({"type": "unknown", "shape": ["cell"], "default": 0.0});
    let zi = json!({"op": "index", "args": ["z", "i"]});
    bx["equations"].as_array_mut().unwrap().push(json!({
        "lhs": {
            "op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}},
            "expr": {"op": "-", "args": [
                {"op": "+", "args": [zi, {"op": "^", "args": [zi, 3]}]},
                {"op": "index", "args": ["x", "i"]}
            ]}
        },
        "rhs": 0.0
    }));
    // The residual reads x, so `dyn` keeps to the differential terms (their
    // provenance label is the component, the residual's its id).
    rc["operators"]["dyn"]["select"]["terms"] = json!(["Box"]);
    rc["operators"]["alg"] = json!({"select": {"terms": ["Box.residual[1]"]}});
    let sub = &mut rc["schedule"]["sequence"][0];
    let leaf = sub["subcycle"]["sequence"][0].clone();
    sub["subcycle"]["sequence"] = json!([
        {"id": "z_solve", "solve": "alg", "unknowns": ["Box.z"],
         "method": {"newton": {}, "converged": {"residual": 1e-12}, "maxiter": 50}},
        leaf
    ]);
    sub["after"] = json!("z_solve");
    (rc, model)
}

/// A trial accepted at the end of the subcycle's interval leaves the state
/// of its second run, as without `locate`: the leading nodes are not run
/// at the interval's end (the next invocation runs them at its start), and
/// every record of theirs is a substep's start, stamped with its length.
#[test]
fn leading_nodes_at_the_interval_end() {
    for case in ["locate", "hold"] {
        let (rc, model) = with_leading_solve(case);
        let (out, spec, _) = run_case(&format!("lead_{case}"), rc, &model);
        let substeps: usize = out
            .tape
            .records
            .iter()
            .filter_map(|r| match r {
                TapeRecord::Subcycle { n, .. } => Some(*n),
                _ => None,
            })
            .sum();
        let mut solves = 0;
        for r in &out.tape.records {
            let TapeRecord::Solve { path, t, dt, .. } = r else {
                continue;
            };
            solves += 1;
            let k: f64 = path.split('/').next().unwrap().parse().unwrap();
            assert!(
                *t < k + 1.0 && *dt > 0.0 && *t + *dt <= k + 1.0 + 1e-12,
                "{case}: {path} at t = {t} with dt = {dt}"
            );
        }
        // One run of the leading nodes per substep: each pair's start and
        // midpoint.
        assert_eq!(solves, substeps, "{case}");
        // At each output time z is the value solved at the last substep's
        // start, not re-solved at the output's x.
        let x = last(&out, &spec, "Box.x");
        let z = last(&out, &spec, "Box.z");
        for (x, z) in x.iter().zip(&z) {
            assert!(
                (z + z * z * z - x).abs() > 1e-6,
                "{case}: z {z} solved at x {x}"
            );
        }
    }
}
