//! A plan's maps and step limits (D132; spec/plan.md §6.8, spec/run-config.md
//! §3.2, §4.8, §5) on toy_source_decay_map (spec/toy-problems.md §1.6), as
//! julia/EarthSciIntegrator.jl/test/map_limit_runtime.jl tests them.

use earthsci_integrator::leaf::stop_rule;
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::tape::{Tape, TapeRecord};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use std::path::Path;

fn run_case(case: &str) -> (ForwardRun<f64>, RunSpec<f64>) {
    run_fixture("toy_source_decay_map", case)
}

fn run_fixture(fixture: &str, case: &str) -> (ForwardRun<f64>, RunSpec<f64>) {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures")
        .join(fixture);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("map_limit_runtime")
        .join(fixture)
        .join(case);
    run_config(&fx.join(format!("{case}.run.json")), &dir)
}

fn run_config(rc: &Path, dir: &Path) -> (ForwardRun<f64>, RunSpec<f64>) {
    let _ = std::fs::remove_dir_all(dir);
    plan(rc, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir))
        .unwrap_or_else(|e| panic!("{}: plan: {e}", rc.display()));
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("{}: load: {e}", rc.display()));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{}: run spec: {e}", rc.display()));
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{}: forward: {e}", rc.display()));
    earthsci_integrator::conformance::check_resume(&spec, &run)
        .unwrap_or_else(|e| panic!("{}: resume: {e}", rc.display()));
    (run, spec)
}

/// a = 1, r = 0.5: ForwardEuler u + aΔ, then the map u ← u e^{-rΔ}.
fn sdm_step(u: f64, d: f64) -> f64 {
    (u + 1.0 * d) * (-0.5 * d).exp()
}

fn macros(run: &ForwardRun<f64>) -> Vec<(f64, f64, String)> {
    run.tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Macro { t, dt, reason, .. } => Some((*t, *dt, reason.clone())),
            _ => None,
        })
        .collect()
}

fn check_without_history(mut spec: RunSpec<f64>, run: &ForwardRun<f64>) {
    spec.history = false;
    let limited = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    assert!(limited.tape.records.is_empty());
    assert_eq!(limited.checkpoints.len(), 2);
    assert_eq!(limited.outputs, run.outputs);
    assert_eq!(
        (limited.accepted, limited.rejected),
        (run.accepted, run.rejected)
    );
    let (end, expected) = (
        limited.checkpoints.last().unwrap(),
        run.checkpoints.last().unwrap(),
    );
    assert_eq!(end.macro_index, expected.macro_index);
    assert_eq!(end.t.to_bits(), expected.t.to_bits());
    assert_eq!(end.u, expected.u);

    // A supplied tape still selects replay and retains the whole history.
    let replayed = spec.replay(&spec.u0(), &spec.problem.p, &run.tape).unwrap();
    assert_eq!(replayed.outputs, run.outputs);
    assert_eq!(replayed.checkpoints.len(), run.checkpoints.len());
    assert_eq!(replayed.tape.records.len(), run.tape.records.len());
    for (actual, expected) in replayed.tape.records.iter().zip(&run.tape.records) {
        assert!(actual.bitwise_eq(expected), "{actual:?} != {expected:?}");
    }
}

#[test]
fn planned_map() {
    let (run, _) = run_case("map");
    let mut u = 0.0;
    for _ in 0..8 {
        u = sdm_step(u, 0.5);
    }
    let (t, x) = run.outputs.last().unwrap();
    assert_eq!(*t, 4.0);
    assert!((x[0] - u).abs() <= 1e-14 * u, "{} vs {u}", x[0]);
}

#[test]
fn planned_limits() {
    let (run, spec) = run_case("limits");
    // spec/run-config.md §5 by hand: min(cfl/(1+u), 0.3), floored at 0.01.
    let (mut u, mut t) = (0.0f64, 0.0f64);
    let mut want = Vec::new();
    while t != 4.0 {
        let (mut l, mut src) = (0.5 / (1.0 + u), "Box.dtcap");
        if 0.3 < l {
            (l, src) = (0.3, "max");
        }
        l = 0.01f64.max(0.01 * (l / 0.01).floor());
        let (h, reason) = if l <= 4.0 - t {
            (l, src)
        } else {
            (4.0 - t, "tstop")
        };
        let (h, isstop) = stop_rule(t, h, 4.0);
        let tb = if isstop { 4.0 } else { t + h };
        u = sdm_step(u, tb - t);
        want.push((t, tb - t, reason.to_string()));
        t = tb;
    }
    assert_eq!(macros(&run), want);
    assert!(want.iter().any(|w| w.2 == "max") && want.iter().any(|w| w.2 == "Box.dtcap"));
    assert_eq!(run.outputs.last().unwrap().1[0], u);
    // The tape replays the run exactly.
    let rep = spec.replay(&spec.u0(), &spec.problem.p, &run.tape).unwrap();
    assert_eq!(rep.outputs.last().unwrap().1, run.outputs.last().unwrap().1);
    check_without_history(spec, &run);
}

#[test]
fn planned_subcycle() {
    let (run, _) = run_case("subcycle");
    let mut u = 0.0f64;
    let mut nsub = Vec::new();
    for k in 0..4 {
        let (mut a, mut n, end) = (k as f64, 0usize, k as f64 + 1.0);
        while a != end {
            let (h, isstop) = stop_rule(a, (0.5 / (1.0 + u)).min(end - a), end);
            let b = if isstop { end } else { a + h };
            u += 1.0 * (b - a);
            a = b;
            n += 1;
        }
        nsub.push(n);
        u *= (-0.5f64).exp();
    }
    assert_eq!(run.outputs.last().unwrap().1[0], u);
    let got: Vec<usize> = run
        .tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Subcycle { n, .. } => Some(*n),
            _ => None,
        })
        .collect();
    assert_eq!(got, nsub);
}

/// spec/run-config.md §4.9: the map under `every`, period 1 s, on 0.5 s macro
/// steps: it fires on [0, 0.5), [1, 1.5), [2, 2.5), [3, 3.5), each time over
/// the time since its previous firing ended (D48).
#[test]
fn every_node() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_source_decay_map");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("map_limit_runtime/every");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fx.join("map.run.json")).unwrap()).unwrap();
    rc["model"] = serde_json::json!(fx.join(rc["model"].as_str().unwrap()));
    rc["schedule"]["sequence"][1] = serde_json::json!({"every": {"map": "decay"}, "period": 1});
    let rcp = dir.join("every.run.json");
    std::fs::write(&rcp, serde_json::to_string(&rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&rcp, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap();
    let lp = load_plan::<f64>(&out).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    earthsci_integrator::conformance::check_resume(&spec, &run).unwrap();
    let (mut u, mut last) = (0.0f64, 0.0f64);
    for k in 0..8 {
        let tb = 0.5 * (k + 1) as f64;
        u += 0.5;
        if k % 2 == 0 {
            u *= (-0.5 * (tb - last)).exp();
            last = tb;
        }
    }
    let got = run.outputs.last().unwrap().1[0];
    assert!((got - u).abs() <= 1e-14 * u, "{got} vs {u}");
    let rep = spec.replay(&spec.u0(), &spec.problem.p, &run.tape).unwrap();
    assert_eq!(rep.outputs.last().unwrap().1, run.outputs.last().unwrap().1);
}

#[test]
fn every_map_samples_at_the_current_firing() {
    let rc = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/run-configs/valid/every-map-clock.run.json");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("map_limit_runtime/every_map_clock");
    let (run, spec) = run_config(&rc, &dir);
    let (t, u) = run.outputs.last().unwrap();
    assert_eq!(*t, 96.0);
    let index = |name: &str| {
        spec.problem
            .variables
            .iter()
            .position(|v| v == name)
            .unwrap()
    };
    // The last periodic firing is at 77, in the step starting at 72.
    // The previous firing's step ended at 60, giving an accumulated dt of 24.
    for (name, expected) in [
        ("Box.clock_time", 72.0),
        ("Box.duration", 24.0),
        ("Box.state_sample", 72.0),
        ("Box.step_time", 84.0),
        ("Box.subcycle_time", 78.0),
        ("Box.wrapped_time", 72.0),
    ] {
        assert_eq!(u[index(name)], expected, "{name}");
    }
    let tape = Tape::from_jsonl(&run.tape.to_jsonl()).unwrap();
    let substeps: Vec<_> = tape
        .records
        .iter()
        .filter_map(|record| match record {
            TapeRecord::Map {
                path,
                t,
                dt,
                eval_time,
                ..
            } if path.to_string().starts_with("6/capture_substep_time") => {
                Some((*t, *dt, *eval_time))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        substeps,
        [
            (60.0, 6.0, Some(72.0)),
            (66.0, 6.0, Some(72.0)),
            (72.0, 6.0, None),
            (78.0, 6.0, None),
        ]
    );
    let replay = spec.replay(&spec.u0(), &spec.problem.p, &tape).unwrap();
    assert_eq!(replay.outputs, run.outputs);
    assert_eq!(replay.tape, tape);

    let mut legacy = tape;
    for record in &mut legacy.records {
        if let TapeRecord::Map { eval_time, .. } = record {
            *eval_time = None;
        }
    }
    let legacy = Tape::from_jsonl(&legacy.to_jsonl()).unwrap();
    let replay = spec.replay(&spec.u0(), &spec.problem.p, &legacy).unwrap();
    let (_, u) = replay.outputs.last().unwrap();
    assert_eq!(u[index("Box.clock_time")], 60.0);
    assert_eq!(u[index("Box.wrapped_time")], 60.0);
}

/// step.after (D138) on toy_solve_limit (spec/toy-problems.md §1.13): the
/// limit lim = 0.1/(z + 0.01) is evaluated after the solve of z + z³ = 1.
#[test]
fn limits_after_solve() {
    let z = 0.6823278038280195;
    let (run, spec) = run_fixture("toy_solve_limit", "after");
    let m = macros(&run);
    // 0.1/(z + 0.01) = 0.1444, floored to 0.14: seven steps, then 0.02.
    assert_eq!(m.len(), 8, "{m:?}");
    for (k, (_, dt, reason)) in m.iter().enumerate() {
        if k < 7 {
            assert!(
                (dt - 0.14).abs() < 1e-12 && reason == "Box.lim",
                "{k}: {dt} {reason}"
            );
        } else {
            assert!(
                (dt - 0.02).abs() < 1e-12 && reason == "tstop",
                "{k}: {dt} {reason}"
            );
        }
    }
    // The solve's record carries its macro step's Δ.
    let solve_dts: Vec<f64> = run
        .tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Solve { dt, .. } => Some(*dt),
            _ => None,
        })
        .collect();
    let macro_dts: Vec<f64> = m.iter().map(|x| x.1).collect();
    assert_eq!(solve_dts, macro_dts);
    let (t, x) = run.outputs.last().unwrap();
    assert_eq!(*t, 1.0);
    let mut want = 1.0;
    for (_, dt, _) in &m {
        want *= 1.0 - z * dt;
    }
    assert!((x[0] - want).abs() < 1e-12, "{x:?} {want}");
    check_without_history(spec, &run);
    // Before the solve (the default), the first step sees z = 0: lim = 10,
    // so the maximum 1 s is the whole run.
    let (run, _) = run_fixture("toy_solve_limit", "before");
    let m = macros(&run);
    assert_eq!(m.len(), 1, "{m:?}");
    assert_eq!((m[0].1, m[0].2.as_str()), (1.0, "max"));
    let x = &run.outputs.last().unwrap().1;
    assert!((x[0] - (1.0 - z)).abs() < 1e-12, "{x:?}");
}

/// One algebraic operator solved at several nodes (D201) on
/// toy_resolve_decay (spec/toy-problems.md §1.17): 2z = x, x' = -z by
/// ForwardEuler, each solve setting z = x/2 from the x it finds.
#[test]
fn algebraic_operator_solved_at_several_nodes() {
    for (case, x1, nsolve) in [("resolve", 0.5625, 4), ("subcycle", 0.586181640625, 8)] {
        let (run, spec) = run_fixture("toy_resolve_decay", case);
        let index = |name: &str| {
            spec.problem
                .variables
                .iter()
                .position(|v| v == name)
                .unwrap()
        };
        let (t, u) = run.outputs.last().unwrap();
        assert_eq!(*t, 1.0);
        assert!((u[index("Box.x")] - x1).abs() < 1e-14, "{case}: {u:?}");
        // The last solve saw the x the last leaf left.
        assert!(
            (u[index("Box.z")] - x1 / 2.0).abs() < 1e-12,
            "{case}: {u:?}"
        );
        let solves = run
            .tape
            .records
            .iter()
            .filter(|r| matches!(r, TapeRecord::Solve { .. }))
            .count();
        assert_eq!(solves, nsolve, "{case}");
        let replayed = spec.replay(&spec.u0(), &spec.problem.p, &run.tape).unwrap();
        assert_eq!(replayed.outputs, run.outputs, "{case}");
    }
}

/// A subcycle's own resolution (D142): 0.05 s floors its substeps, not
/// step.resolution's 0.1 s; "none" leaves them unfloored, as case
/// subcycle does without a step.resolution.
#[test]
fn subcycle_resolution() {
    let sub = |res: Option<f64>| -> (f64, Vec<usize>) {
        let mut u = 0.0f64;
        let mut nsub = Vec::new();
        for k in 0..4 {
            let (mut a, mut n, end) = (k as f64, 0usize, k as f64 + 1.0);
            while a != end {
                let mut l = 0.5 / (1.0 + u);
                if let Some(r) = res {
                    l = r.max(r * (l / r).floor());
                }
                let (h, isstop) = stop_rule(a, l.min(end - a), end);
                let b = if isstop { end } else { a + h };
                u += 1.0 * (b - a);
                a = b;
                n += 1;
            }
            nsub.push(n);
            u *= (-0.5f64).exp();
        }
        (u, nsub)
    };
    let subs = |run: &ForwardRun<f64>| -> Vec<usize> {
        run.tape
            .records
            .iter()
            .filter_map(|r| match r {
                TapeRecord::Subcycle { n, .. } => Some(*n),
                _ => None,
            })
            .collect()
    };
    let (run, _) = run_case("subcycle_own_resolution");
    let (u, n) = sub(Some(0.05));
    assert_eq!(run.outputs.last().unwrap().1[0], u);
    assert_eq!(subs(&run), n);
    // The substeps differ from step.resolution's (the state does not: a
    // constant source is exact under ForwardEuler at any substep).
    assert_eq!(n, [3, 5, 6, 6]);
    assert_eq!(sub(Some(0.1)).1, [3, 5, 7, 8]);
    let (run, _) = run_case("subcycle_no_resolution");
    let (u, n) = sub(None);
    assert_eq!(run.outputs.last().unwrap().1[0], u);
    assert_eq!(subs(&run), n);
    assert_eq!(n, [3, 4, 5, 6]);
}

/// An adaptive subcycle sized by an expression limit after its leading solve
/// (D182) on toy_subcycle_limit (spec/toy-problems.md §1.14): zlim =
/// 0.1/(z + 0.01), its minimum over the cells, evaluated after the solve of
/// z + z³ = c on each substep.
#[test]
fn subcycle_expression_limit_after_solve() {
    let z: [f64; 3] = [0.2367329038645632, 0.6823278038280195, 1.0];
    let subs = |run: &ForwardRun<f64>| -> Vec<usize> {
        run.tape
            .records
            .iter()
            .filter_map(|r| match r {
                TapeRecord::Subcycle { n, .. } => Some(*n),
                _ => None,
            })
            .collect()
    };
    let solve_dts = |run: &ForwardRun<f64>| -> Vec<f64> {
        run.tape
            .records
            .iter()
            .filter_map(|r| match r {
                TapeRecord::Solve { dt, .. } => Some(*dt),
                _ => None,
            })
            .collect()
    };
    for case in ["after", "scalar"] {
        let (run, spec) = run_fixture("toy_subcycle_limit", case);
        // 0.1/1.01 floored to 0.09: eleven substeps, then 0.01.
        assert_eq!(subs(&run), vec![12], "{case}");
        let d = solve_dts(&run);
        assert_eq!(d.len(), 12, "{case}: {d:?}");
        for (k, dt) in d.iter().enumerate() {
            let want = if k < 11 { 0.09 } else { 0.01 };
            assert!((dt - want).abs() < 1e-12, "{case} {k}: {dt}");
        }
        let x = &run.outputs.last().unwrap().1;
        for (i, zi) in z.iter().enumerate() {
            let want = (1.0 - 0.09 * zi).powi(11) * (1.0 - 0.01 * zi);
            assert!(
                (x[i] - want).abs() < 1e-12,
                "{case} cell {i}: {} {want}",
                x[i]
            );
        }
        let rep = spec.replay(&spec.u0(), &spec.problem.p, &run.tape).unwrap();
        assert_eq!(rep.outputs.last().unwrap().1, run.outputs.last().unwrap().1);
    }
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/toy_subcycle_limit");
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("map_limit_runtime/perturbed_after");
    std::fs::create_dir_all(&work).unwrap();
    let mut rc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fx.join("after.run.json")).unwrap()).unwrap();
    let model = fx.join(rc["model"].as_str().unwrap());
    let mut doc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model).unwrap()).unwrap();
    let component = &mut doc["models"]["Box"];
    component["operators"] = serde_json::json!({"limit_identity": {"params": ["v"], "body": "v"}});
    component["variables"]["cap"] = serde_json::json!({"type": "unknown"});
    component["equations"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "lhs": "cap", "rhs": {"op": "+", "args": ["x", 0.0]}
        }));
    let model = work.join("cap.esm");
    std::fs::write(&model, doc.to_string()).unwrap();
    rc["model"] = serde_json::json!(model);
    rc["schedule"]["limits"] = serde_json::json!([{"name": "cap", "expr": {
        "op": "apply_operator", "args": [], "name": "limit_identity", "bindings": {"v": "Box.cap"}
    }}]);
    let rcp = work.join("after.run.json");
    std::fs::write(&rcp, rc.to_string()).unwrap();
    let out = work.join("plan");
    plan(&rcp, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap();
    let lp = load_plan::<f64>(&out).unwrap();
    let x = lp.state_dofs["Box.x"].clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    earthsci_integrator::conformance::check_resume(&spec, &run).unwrap();
    assert_eq!(subs(&run), vec![1]);
    let mut perturbed = spec.u0();
    for i in &x {
        // Re-evaluating the limit would halve the first substep.
        perturbed[*i] = 0.5;
    }
    let replay = spec
        .replay_frozen(&perturbed, &spec.problem.p, &run.tape)
        .unwrap();
    for (&i, z) in x.iter().zip(z) {
        assert!((replay.outputs.last().unwrap().1[i] - 0.5 * (1.0 - z)).abs() < 1e-12);
    }

    // Without after the first substep sees the warm start z = 0: zlim = 10,
    // so the maximum 1 s is the whole step.
    let (run, _) = run_fixture("toy_subcycle_limit", "before");
    assert_eq!(subs(&run), vec![1]);
    let x = &run.outputs.last().unwrap().1;
    for (i, zi) in z.iter().enumerate() {
        assert!((x[i] - (1.0 - zi)).abs() < 1e-12, "cell {i}: {}", x[i]);
    }
}

/// A map node among a subcycle's leading nodes (D196) on toy_subcycle_limit:
/// each substep solves z, the map sets x to k = z + 0.01, and the limit
/// xlim = 0.1/x, its minimum over the cells, is formed on the state the map
/// leaves, so every substep but the last is 0.1/1.01 (the cell with z = 1);
/// formed before the map it would read the decayed x instead.
#[test]
fn subcycle_limit_after_map() {
    let z: [f64; 3] = [0.2367329038645632, 0.6823278038280195, 1.0];
    let (run, spec) = run_fixture("toy_subcycle_limit", "after_map");
    let l = 0.1 / (1.0 + 0.01);
    let (mut a, mut dts) = (0.0f64, Vec::new());
    while a != 1.0 {
        let h = if l <= 1.0 - a { l } else { 1.0 - a };
        let (h, isstop) = stop_rule(a, h, 1.0);
        let b = if isstop { 1.0 } else { a + h };
        dts.push(b - a);
        a = b;
    }
    let mut leaf = Vec::new();
    let mut map = Vec::new();
    for r in &run.tape.records {
        match r {
            TapeRecord::Leaf { dt, .. } => leaf.push(*dt),
            TapeRecord::Map { dt, .. } => map.push(*dt),
            TapeRecord::Subcycle { n, .. } => assert_eq!(*n, dts.len()),
            _ => {}
        }
    }
    assert_eq!(leaf.len(), dts.len(), "{leaf:?}");
    for (k, (got, want)) in leaf.iter().zip(&dts).enumerate() {
        assert!((got - want).abs() < 1e-12, "substep {k}: {got} {want}");
    }
    // The map's records carry the substep it leads.
    assert_eq!(map, leaf);
    let x = &run.outputs.last().unwrap().1;
    let h = *dts.last().unwrap();
    for (i, zi) in z.iter().enumerate() {
        let want = (zi + 0.01) * (1.0 - h * zi);
        assert!((x[i] - want).abs() < 1e-12, "cell {i}: {} {want}", x[i]);
    }
    let rep = spec.replay(&spec.u0(), &spec.problem.p, &run.tape).unwrap();
    assert_eq!(rep.outputs.last().unwrap().1, run.outputs.last().unwrap().1);
}

/// A leaf's `freeze` (D189) on toy_freeze_relax (spec/toy-problems.md §1.15):
/// with the effective Henry's constant frozen, each linearized BackwardEuler
/// step is backward Euler of the linear relaxation with heff at the step's
/// start, in closed form (MOSAIC's ASTEM_semi_volatiles with one section);
/// without it the linearized step differentiates through heff and differs.
#[test]
fn frozen_observed_is_backward_euler_of_the_frozen_relaxation() {
    let (k, h0, c, h) = (0.5f64, 2.0f64, 0.3f64, 1.0f64);
    let (mut a, mut g) = (1.0f64, 3.0f64);
    for _ in 0..2 {
        let x = 1.0 + h * k * h0 * (1.0 + c * a);
        let t = a + g;
        let g1 = (t - a / x) / (1.0 + h * k / x);
        a = (a + h * k * g1) / x;
        g = g1;
    }
    let (run, spec) = run_fixture("toy_freeze_relax", "frozen");
    let dof = |n: &str| spec.problem.variables.iter().position(|v| v == n).unwrap();
    let (ja, jg) = (dof("Box.a"), dof("Box.g"));
    let (t, x) = run.outputs.last().unwrap();
    assert_eq!(*t, 2.0);
    assert!((x[ja] - a).abs() < 1e-14, "a {} {a}", x[ja]);
    assert!((x[jg] - g).abs() < 1e-14, "g {} {g}", x[jg]);
    let (run, _) = run_fixture("toy_freeze_relax", "unfrozen");
    let x = &run.outputs.last().unwrap().1;
    assert!((x[ja] - a).abs() > 1e-3, "without freeze: a {} {a}", x[ja]);
    // Mass is conserved either way.
    assert!((x[ja] + x[jg] - 4.0).abs() < 1e-13);
}
