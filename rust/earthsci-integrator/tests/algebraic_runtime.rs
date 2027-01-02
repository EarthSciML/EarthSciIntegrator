//! The runtime of algebraic equations on the toy problems with exact answers
//! (spec/toy-problems.md §1.7–§1.11; spec/methods.md §14, §15), as
//! julia/EarthSciIntegrator.jl/test/algebraic_runtime.jl tests them.

use earthsci_integrator::algebraic::{held_set, run_solve, solve_adjoint, solve_tangent, Residual};
use earthsci_integrator::config::RunConfig;
use earthsci_integrator::conformance::{check_fd, check_replay, Outcome};
use earthsci_integrator::planned::{load_plan, LoadedPlan};
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::tape::{ActiveSet, Tape, TapeRecord};
use earthsci_integrator::Error;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/plans/fixtures")
}

/// Plans the fixture case, loads the plan, and runs it forward.
type Dofs = BTreeMap<String, Vec<usize>>;

fn run_case(fixture: &str, case: &str) -> (ForwardRun<f64>, Dofs) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("algebraic_runtime")
        .join(format!("{fixture}__{case}"));
    let _ = std::fs::remove_dir_all(&dir);
    run_config(
        &fixtures().join(fixture).join(format!("{case}.run.json")),
        &dir,
    )
    .unwrap_or_else(|e| panic!("{fixture}/{case}: forward: {e}"))
}

fn plan_config(config: &Path, dir: &Path) -> LoadedPlan<f64> {
    plan(config, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir))
        .unwrap_or_else(|e| panic!("{}: plan: {e}", config.display()));
    load_plan(dir).unwrap()
}

fn run_config(config: &Path, dir: &Path) -> Result<(ForwardRun<f64>, Dofs), Error> {
    let lp = plan_config(config, dir);
    let dofs = lp.state_dofs.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec.forward_with_history(&spec.u0(), &spec.problem.p)?;
    Ok((run, dofs))
}

fn run_variant(
    fixture: &str,
    case: &str,
    name: &str,
    change: impl FnOnce(&mut Value, &mut Value),
) -> Result<(ForwardRun<f64>, Dofs), Error> {
    let config = variant_config(fixture, case, name, change);
    run_config(&config, &config.with_file_name("plan"))
}

fn variant_config(
    fixture: &str,
    case: &str,
    name: &str,
    change: impl FnOnce(&mut Value, &mut Value),
) -> PathBuf {
    let input = fixtures().join(fixture);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("algebraic_runtime")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let config_name = format!("{case}.run.json");
    let read =
        |path: &str| serde_json::from_slice(&std::fs::read(input.join(path)).unwrap()).unwrap();
    let (mut model, mut config) = (read("model.esm"), read(&config_name));
    change(&mut model, &mut config);
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let config_path = dir.join(config_name);
    std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    config_path
}

fn at_end(run: &ForwardRun<f64>, lp: &Dofs, v: &str) -> Vec<f64> {
    let u = &run.outputs.last().unwrap().1;
    lp[v].iter().map(|&j| u[j]).collect()
}

fn solve_record(tape: &Tape) -> &TapeRecord {
    let mut it = tape
        .records
        .iter()
        .filter(|r| matches!(r, TapeRecord::Solve { .. }));
    let r = it.next().expect("a solve record");
    assert!(it.next().is_none());
    r
}

fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

#[test]
fn public_residual_literal_matches_scheduled_solve() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("public_residual");
    let lp = plan_config(&fixtures().join("toy_cubic_roots/newton.run.json"), &dir);
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let solve = &spec.schedule.solves[0];
    let u = spec.u0();
    let p = &spec.problem.p;
    let r = Residual {
        ops: &solve.ops,
        dofs: &solve.info.dofs,
        u: &u,
        t: spec.tspan.0,
        team: None,
    };
    let warm: Vec<_> = r.dofs.iter().map(|&d| u[d]).collect();
    let direct = run_solve(
        &r,
        &solve.info,
        p,
        &solve.pnames,
        &solve.method,
        &warm,
        &solve.initial,
        "public",
    )
    .unwrap();
    assert!(direct.ok);
    let scheduled = spec.forward_with_history(&u, p).unwrap();
    let TapeRecord::Solve { z, .. } = solve_record(&scheduled.tape) else {
        unreachable!()
    };
    assert_eq!(&direct.z, z);
}

#[test]
fn cubic_roots() {
    for case in ["newton", "newton_inexact", "ptc"] {
        let (run, lp) = run_case("toy_cubic_roots", case);
        assert_eq!(run.outputs.last().unwrap().0, 1.0);
        let z = at_end(&run, &lp, "Cubic.z");
        let want = [
            0.6823278038280193,
            1.0,
            1.2134116627622296,
            1.378796700129551,
        ];
        assert!(close(&z, &want, 1e-11), "{case}: {z:?}");
        let TapeRecord::Solve { active, .. } = solve_record(&run.tape) else {
            unreachable!()
        };
        assert!(active.is_empty());
    }
}

/// The blocks a plan's structure gives a solve (spec/plan.md §5.4).
#[test]
fn solve_blocks() {
    for (fixture, case, op, want) in [
        (
            "toy_cubic_roots",
            "newton",
            "cubic",
            vec![vec![0], vec![1], vec![2], vec![3]],
        ),
        // One 3 × 3 block per cell: s[c, 1], s[c, 2], w[c] (positions among
        // the unknowns s then w, column-major).
        (
            "toy_phase_joint",
            "per_cell",
            "phase",
            vec![vec![0, 2, 4], vec![1, 3, 5]],
        ),
    ] {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("algebraic_runtime")
            .join(format!("{fixture}__{case}__blocks"));
        let _ = std::fs::remove_dir_all(&dir);
        plan(
            &fixtures().join(fixture).join(format!("{case}.run.json")),
            &Options::default(),
            &AstDiffBands,
        )
        .and_then(|p| p.write(&dir))
        .unwrap();
        let lp = load_plan::<f64>(&dir).unwrap();
        assert_eq!(
            lp.problem.algebraic[op].blocks,
            Some(want),
            "{fixture}/{case}"
        );
    }
}

#[test]
fn box_scaled() {
    for case in ["scaled_ptc", "recover_method"] {
        let (run, lp) = run_case("box_scaled", case);
        // z[1] at the state-free observed upper bound 1.5 zmax[1] = 0.375,
        // z[2] at 0 (D125).
        assert_eq!(at_end(&run, &lp, "Box.z"), vec![0.375, 0.0], "{case}");
        let TapeRecord::Solve {
            active, recover, ..
        } = solve_record(&run.tape)
        else {
            unreachable!()
        };
        assert_eq!(active["Box.z"].upper, vec![0], "{case}");
        assert_eq!(active["Box.z"].lower, vec![1], "{case}");
        let want: Vec<String> = if case == "recover_method" {
            vec!["method".into()]
        } else {
            vec![]
        };
        assert_eq!(recover, &want, "{case}");
    }
}

#[test]
fn chord_refreshes_the_jacobian_when_a_bound_releases() {
    let (run, dofs) = run_variant(
        "box_scaled",
        "recover_method",
        "chord_release",
        |model, cfg| {
            let bx = &mut model["models"]["Box"];
            bx["variables"]["z"]["default"] = json!(1.0);
            bx["variables"]["zmax"]["default"] = json!([10.0, 10.0]);
            let dz = json!({"op": "-", "args": [{"op": "index", "args": ["z", "i"]}, 1.0]});
            bx["equations"][0]["lhs"]["expr"] = json!({"op": "+", "args": [
                2.0,
                {"op": "*", "args": [2.25, dz.clone(), dz.clone(), dz]}
            ]});
            cfg["schedule"]["method"] = json!({
                "newton": {"chord": true},
                "converged": {"residual": 1e-12}
            });
        },
    )
    .unwrap();
    // The first step moves the held row to zero, reducing the residual norm
    // from 1 to 0.25. The derivative at the old iterate is zero.
    let root = 1.0 - (8.0_f64 / 9.0).cbrt();
    assert!(close(&at_end(&run, &dofs, "Box.z"), &[root, root], 1e-12));
}

/// A scale that is not positive fails the invocation (spec/methods.md §15.1).
#[test]
fn a_scale_that_is_not_positive_fails() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("algebraic_runtime")
        .join("box_scaled__negative_scale");
    let _ = std::fs::remove_dir_all(&dir);
    plan(
        &fixtures()
            .join("box_scaled")
            .join("recover_method.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir))
    .unwrap();
    let f = dir.join("plan.json");
    let mut pj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
    pj["schedule"]["method"]["scale"]["Box.z"] = serde_json::json!(-1.0);
    std::fs::write(&f, serde_json::to_vec(&pj).unwrap()).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let Err(err) = spec.forward(&spec.u0(), &spec.problem.p) else {
        panic!("a scale of -1 was accepted")
    };
    assert!(err.to_string().contains("not positive"), "{err}");
}

/// A guess that is an observed the residual does not read (D167, D170): the
/// residual document declares it, the solve starts there and finds the roots.
#[test]
fn guess_start_observed() {
    let (run, lp) = run_case("guess_start", "observed");
    let z = at_end(&run, &lp, "Cubic.z");
    for (zi, c) in z.iter().zip([1.0, 2.0, 3.0, 4.0]) {
        assert!((zi + zi.powi(3) - c).abs() <= 1e-12, "z {zi} for c {c}");
    }
}

/// A scale that reads a state the solve node does not solve is evaluated at
/// the node's frozen state (D169): after the forward-Euler leaf moves x from 1
/// to 0, 0.5 + x scales the residual by 0.5 and the box converges; x - 0.5 is
/// -0.5 there, which fails the invocation although it was 0.5 at the start.
#[test]
fn box_state_scale() {
    let (run, lp) = run_case("box_state_scale", "state_scale");
    assert_eq!(at_end(&run, &lp, "Box.x"), vec![0.0]);
    assert!(close(&at_end(&run, &lp, "Box.z"), &[0.5, 0.0], 1e-12));
    let TapeRecord::Solve { active, .. } = solve_record(&run.tape) else {
        unreachable!()
    };
    assert_eq!(active["Box.z"].lower, vec![1]);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("algebraic_runtime")
        .join("box_state_scale__late_scale");
    let _ = std::fs::remove_dir_all(&dir);
    plan(
        &fixtures()
            .join("box_state_scale")
            .join("late_scale.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir))
    .unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let Err(err) = spec.forward(&spec.u0(), &spec.problem.p) else {
        panic!("a scale of -0.5 at the solve's state was accepted")
    };
    assert!(err.to_string().contains("not positive"), "{err}");
}

/// An upper bound that reads a state the solve node does not solve is
/// evaluated at the node's frozen state (D171): after the forward-Euler leaf
/// moves x from 1 to 0, zmax (1 + x) caps z at (0.25, 10), so z[1] ends at its
/// upper bound 0.25 (at the run's start the cap would be 0.5, the unbounded
/// solution's z[1]).
#[test]
fn box_state_bound() {
    let (run, lp) = run_case("box_state_bound", "state_bound");
    assert_eq!(at_end(&run, &lp, "Box.x"), vec![0.0]);
    assert!(close(&at_end(&run, &lp, "Box.z"), &[0.25, 0.0], 1e-12));
    let TapeRecord::Solve { active, .. } = solve_record(&run.tape) else {
        unreachable!()
    };
    assert_eq!(active["Box.z"].upper, vec![0]);
    assert_eq!(active["Box.z"].lower, vec![1]);
}

/// A component held at its bound by an outward rate takes a zero pseudo-time
/// step exactly (D225), here beside an upper bound that reads a state (D171).
/// z[1] is held at 0 at every step and the LU pivots on row 2; at the seventh
/// step the solved s_1 is 4.6e-18. Kept, it moved z[1] off its bound and the
/// next step, with z[1] free, threw the iterate to (10, 0), where the attempt
/// stalled. With s_1 = 0, z[2] reaches its cap zmax[2] (1 + x) = 0.18 at step 8.
#[test]
fn box_held_step() {
    let (run, lp) = run_case("box_held_step", "held_step");
    assert_eq!(at_end(&run, &lp, "Box.x"), vec![0.0]);
    assert_eq!(at_end(&run, &lp, "Box.z"), vec![0.0, 0.18]);
    let TapeRecord::Solve {
        active, iterations, ..
    } = solve_record(&run.tape)
    else {
        unreachable!()
    };
    assert_eq!(*iterations, 8);
    assert_eq!(active["Box.z"].lower, vec![0]);
    assert_eq!(active["Box.z"].upper, vec![1]);
}

/// A nonzero held step must enter the free right-hand side before GMRES.
/// Otherwise replacing the approximate held step changes the free row's
/// residual from below the tolerance to about 9e-5.
#[test]
fn held_step_newton_krylov() {
    for (case, newton, linsolve) in [
        (
            "held_newton_inexact",
            json!({"inexact": true}),
            json!({"dense_lu": {}}),
        ),
        (
            "held_newton_gmres",
            json!({}),
            json!({"gmres": {"precond": "none", "rtol": 0.1}}),
        ),
    ] {
        let (run, lp) = run_variant("box_held_step", "held_step", case, |model, rc| {
            let vars = &mut model["models"]["Box"]["variables"];
            vars["z"]["lb"] = json!(-1.0);
            vars["zmax"]["default"] = json!([1e-6, 1.0]);
            vars["a"]["default"] = json!([[1.0, 0.0], [100.0, 1.0]]);
            vars["b"]["default"] = json!([2e-6, 1e-5]);
            rc["schedule"]["sequence"][1]["method"] = json!({
                "newton": newton, "linsolve": linsolve, "linesearch": "none",
                "converged": {"residual": 9.5e-7}, "maxiter": 1
            });
        })
        .unwrap_or_else(|e| panic!("{case}: {e}"));
        let z = at_end(&run, &lp, "Box.z");
        assert_eq!(z[0], 1e-6, "{case}");
        assert!((z[1] + 9e-5).abs() < 1e-16, "{case}: {z:?}");
    }
}

/// Per-block step control (D172): the arctangent cell's backtracking does not
/// shorten the exponential cell's Newton steps, so the solve takes fewer
/// iterations; pseudo-time steps per block likewise. Same roots.
#[test]
fn block_steps() {
    let want = [0.0, 100f64.ln()];
    let mut iters = BTreeMap::new();
    for case in ["newton_global", "newton_block", "ptc_block"] {
        let (run, lp) = run_case("block_steps", case);
        assert!(close(&at_end(&run, &lp, "Pair.z"), &want, 1e-11), "{case}");
        let TapeRecord::Solve { iterations, .. } = solve_record(&run.tape) else {
            unreachable!()
        };
        iters.insert(case, *iterations);
    }
    assert_eq!(iters["newton_global"], 11);
    assert_eq!(iters["newton_block"], 6);
    assert_eq!(iters["ptc_block"], 70);
}

/// D313: two traced aerosol sections' residuals. Newton stays in cell 2's
/// local minimum, which holds no root; steps limited to a share of the box
/// reach each cell's first stable root, whatever the share and with no solve
/// near `maxiter`. Cell 1's unstable root is a start they leave.
#[test]
fn step_limit_reaches_the_first_stable_root() {
    let want = [0.12722830699125282, 0.14639355366290574];
    let failed = run_variant("salt_dip", "step_limit", "salt_dip_newton", |_, cfg| {
        let method = cfg["schedule"]["method"].as_object_mut().unwrap();
        method.remove("ptc");
        method.insert("newton".into(), json!({}));
        method.insert("linesearch".into(), json!("backtracking"));
    });
    assert!(matches!(failed, Err(Error::Run(ref m)) if m.contains("SolveFailure")));
    for (n, most) in [(8, 25), (16, 35), (64, 80)] {
        let (run, lp) = run_variant(
            "salt_dip",
            "step_limit",
            &format!("salt_dip_{n}"),
            |_, cfg| {
                cfg["schedule"]["method"]["ptc"]["step_limit"] = json!(1.0 / n as f64);
            },
        )
        .unwrap();
        assert!(close(&at_end(&run, &lp, "Salt.z"), &want, 1e-9), "1/{n}");
        let TapeRecord::Solve { iterations, .. } = solve_record(&run.tape) else {
            unreachable!()
        };
        assert!(*iterations <= most, "1/{n}: {iterations} iterations");
    }
    // Just below the unstable root the flow falls back to the first root.
    let (run, lp) = run_variant("salt_dip", "step_limit", "salt_dip_below", |model, _| {
        model["models"]["Salt"]["variables"]["z"]["default"] = json!(0.136);
    })
    .unwrap();
    assert!(close(&at_end(&run, &lp, "Salt.z"), &want, 1e-9));
}

#[test]
fn uncapped_ptc_keeps_shift_for_converged_block() {
    let (run, lp) = run_variant(
        "block_steps",
        "ptc_block",
        "uncapped_zero_block",
        |model, cfg| {
            let pair = &mut model["models"]["Pair"];
            pair["variables"]["z0"]["default"][0] = json!(0.0);
            let expr = &mut pair["equations"][0]["lhs"]["expr"];
            let z = json!({"op": "index", "args": ["z", "i"]});
            expr["args"][0]["args"][1] = json!({"op": "*", "args": [z, z, z]});
            expr["args"][1]["args"][1]["args"][0] = z;
            cfg["schedule"]["method"]["ptc"]["growth"] = json!("uncapped");
        },
    )
    .unwrap();
    assert!(close(&at_end(&run, &lp, "Pair.z"), &[0.0, 100.0], 1e-12));
}

#[test]
fn newton_shift_skips_converged_singular_block() {
    let (run, lp) = run_variant(
        "block_steps",
        "newton_block",
        "newton_shift_zero_block",
        |model, cfg| {
            let pair = &mut model["models"]["Pair"];
            pair["variables"]["z0"]["default"][0] = json!(0.0);
            pair["variables"]["c"]["default"][1] = json!(1.0);
            let expr = &mut pair["equations"][0]["lhs"]["expr"];
            let z = json!({"op": "index", "args": ["z", "i"]});
            expr["args"][0]["args"][1] = json!({"op": "*", "args": [z, z, z]});
            expr["args"][1]["args"][1]["args"][0] = z;
            cfg["schedule"]["method"]["linsolve"] = json!({"block_lu": {}});
            cfg["schedule"]["method"]["newton"] = json!({"shift": 1.0});
        },
    )
    .unwrap();
    // At the warm start, cell 1 has G = G_z = 0, and cell 2 has G = 1.
    let z = at_end(&run, &lp, "Pair.z");
    assert_eq!(z[0], 0.0);
    assert!((z[1] - 1.0).abs() <= 1e-12);
}

#[test]
fn newton_shift_rejects_nan_rate_at_lower_bound() {
    let run = run_variant(
        "block_steps",
        "newton_block",
        "newton_shift_nan_rate",
        |model, cfg| {
            let pair = &mut model["models"]["Pair"];
            pair["variables"]["z"]["lb"] = json!(0.0);
            pair["variables"]["z0"]["default"] = json!([0.0, 0.0]);
            pair["variables"]["c"]["default"] = json!([-0.25, 0.25]);
            pair["equations"][0]["lhs"]["expr"] = json!({"op": "sqrt", "args": [
                {"op": "+", "args": [
                    {"op": "index", "args": ["z", "i"]},
                    {"op": "index", "args": ["c", "i"]}
                ]}
            ]});
            pair["equations"][0]["rhs"] = json!(1.0);
            cfg["schedule"]["method"]["linsolve"] = json!({"block_lu": {}});
            cfg["schedule"]["method"]["newton"] = json!({"shift": 1.0});
        },
    );
    // G is undefined in cell 1, while cell 2 can reach z = 0.75.
    assert!(matches!(run, Err(Error::Run(ref msg)) if msg.contains("SolveFailure")));
}

#[test]
fn newton_shift_recovery_uses_one_gmres_block() {
    let config = variant_config(
        "block_steps",
        "newton_block",
        "newton_shift_gmres_recovery",
        |model, cfg| {
            let pair = &mut model["models"]["Pair"];
            pair["variables"]["z"]["lb"] = json!(0.0);
            pair["variables"]["z"]["ub"] = json!(1.0);
            pair["variables"]["z0"]["default"] = json!([0.5, 0.5]);
            pair["variables"]["a"] = json!({"type": "parameter", "default": 0.125});
            pair["variables"]["c"]["default"] = json!([0.0625, 0.75]);
            pair["variables"]["capacity"] = json!({"type": "unknown", "shape": ["cell"]});
            let at = |v: &str| json!({"op": "index", "args": [v, "i"]});
            let slope = json!({"op": "ifelse", "args": [
                {"op": "==", "args": ["i", 1]}, "a", 1.0
            ]});
            pair["equations"][0]["lhs"]["expr"] = json!({"op": "-", "args": [
                {"op": "*", "args": [slope, at("z")]}, at("c")
            ]});
            pair["equations"].as_array_mut().unwrap().push(json!({
                "lhs": "capacity", "rhs": "z0"
            }));
            cfg["schedule"]["method"] = json!({
                "relax": {"capacity": {"Pair.z": "Pair.capacity"}, "group": ["cell"]},
                "linsolve": {"gmres": {}}, "converged": {"residual": 1e-12}, "maxiter": 1,
                "recover": [{"method": {"newton": {"shift": 1.0}}}]
            });
        },
    );
    let lp = plan_config(&config, &config.with_file_name("plan"));
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let mut p = spec.problem.p.clone();
    // The planner checks the default rate's sign. Supply the positive rate
    // derivative in the first cell through the runtime parameter instead.
    let a = spec
        .problem
        .param_names
        .iter()
        .position(|n| n == "Pair.a")
        .unwrap();
    p[a] = -0.125;
    let run = spec.forward_with_history(&spec.u0(), &p).unwrap();
    // Recovery restarts at (0.5, 0.5). The shared shift is 1/4. A shift of
    // 1/8 for the first cell would cancel its −1/8 diagonal in ILU.
    let TapeRecord::Solve { recover, .. } = solve_record(&run.tape) else {
        unreachable!();
    };
    assert_eq!(recover, &["method"]);
    assert!(close(
        &at_end(&run, &lp.state_dofs, "Pair.z"),
        &[1.0, 0.75],
        1e-12
    ));
}

#[test]
fn newton_shift_mixed_bounds_retries_unusable_newton_steps() {
    let dy = json!({"op": "-", "args": ["y", 1.0]});
    let singular = json!({
        "lhs": {"op": "*", "args": [dy, dy, dy]},
        "rhs": {"op": "+", "args": [1.0, "x"]}
    });
    let linear = json!({"lhs": dy, "rhs": 1000.0});
    let small_pivot = json!({
        "lhs": {"op": "+", "args": [
            {"op": "*", "args": [1e-4, "y"]},
            {"op": "*", "args": ["y", "y", "y"]}
        ]},
        "rhs": 1.0
    });
    for (name, equation, root) in [
        ("singular", singular, Some(2.0)),
        ("linear", linear, Some(1001.0)),
        ("small_pivot", small_pivot, None),
    ] {
        let (run, lp) = run_variant(
            "adjoint_box",
            "newton",
            &format!("newton_shift_mixed_bounds_{name}"),
            |model, cfg| {
                model.as_object_mut().unwrap().remove("index_sets");
                model["models"]["Box"] = json!({
                    "variables": {
                        "x": {"type": "unknown", "default": 0.0, "lb": 0.0, "ub": 1.0},
                        "y": {"type": "unknown", "default": if root.is_some() { 1.0 } else { 0.0 }, "lb": 0.0}
                    },
                    "equations": [
                        {"lhs": {"op": "+", "args": [1.0, "x"]}, "rhs": 0.0},
                        equation
                    ]
                });
                cfg.as_object_mut().unwrap().remove("adjoint");
                cfg["schedule"]["unknowns"] = json!(["Box.x", "Box.y"]);
                cfg["schedule"]["method"] = json!({
                    "newton": {"shift": 1.0}, "linsolve": {"dense_lu": {}}, "maxiter": if root.is_some() { 1 } else { 4 },
                    "linesearch": if root.is_some() { "none" } else { "backtracking" }
                });
            },
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(at_end(&run, &lp, "Box.x"), [0.0]);
        let [y]: [f64; 1] = at_end(&run, &lp, "Box.y").try_into().unwrap();
        if let Some(root) = root {
            assert_eq!(y, root);
        } else {
            assert!((1e-4 * y + y * y * y - 1.0).abs() <= 1e-10);
        }
    }
}

/// D235's degenerate triple, a toy of MOSAIC's MESA with letovicite: salts
/// A (ion P), B (ion Q) and C = A + B in [0, 1] exchange with a liquid
/// p = 1 − a − c, q = 1 − b − c, rates g = (p − 0.7, q − 0.8, p + q − 1.3).
/// g_C − g_A − g_B = 0.2 everywhere, so the three rows have no interior
/// solution and with all three free (the start, all supersaturated) the
/// Newton system is exactly singular along (+1, +1, −1), which leaves the
/// liquid unchanged. The solution is C = 0.35 alone (p = q = 0.65, A and B
/// undersaturated). Plain Newton fails at its first linear solve; with
/// `newton.shift` the shifted step moves along the null direction and the
/// iteration converges, quadratically at the end.
fn degenerate_triple(name: &str, newton: Value) -> Result<(ForwardRun<f64>, Dofs), Error> {
    run_variant("adjoint_box", "newton", name, |model, cfg| {
        let e = |k: usize| json!({"op": "index", "args": ["z", k]});
        let liquid =
            |s: usize| json!({"op": "-", "args": [{"op": "-", "args": [1.0, e(s)]}, e(3)]});
        let at = |v: &str| json!({"op": "index", "args": [v, "i"]});
        let g = json!({"op": "-", "args": [
            {"op": "+", "args": [
                {"op": "*", "args": [at("alpha"), liquid(1)]},
                {"op": "*", "args": [at("beta"), liquid(2)]}]},
            at("K")]});
        *model = json!({
            "esm": "2.1.0",
            "metadata": {"name": "degenerate_triple", "description": "D235: three salts, one the sum of the other two"},
            "index_sets": {"salt": {"kind": "interval", "size": 3}},
            "models": {"Box": {
                "variables": {
                    "z": {"type": "unknown", "shape": ["salt"], "default": 0.0, "lb": 0.0, "ub": 1.0},
                    "K": {"type": "parameter", "shape": ["salt"], "default": [0.7, 0.8, 1.3]},
                    "alpha": {"type": "parameter", "shape": ["salt"], "default": [1.0, 0.0, 1.0]},
                    "beta": {"type": "parameter", "shape": ["salt"], "default": [0.0, 1.0, 1.0]}
                },
                "equations": [
                    // The equation is -g ~ 0, so its residual 0 - (-g) is the rate g.
                    {"lhs": {"op": "faq", "output_idx": ["i"], "args": [],
                        "ranges": {"i": {"from": "salt"}},
                        "expr": {"op": "-", "args": [g]}}, "rhs": 0.0}
                ]
            }},
            "solver": {"time_span": {"start": 0, "end": 1}}
        });
        cfg.as_object_mut().unwrap().remove("adjoint");
        cfg["schedule"]["method"] = json!({
            "newton": newton, "linesearch": "backtracking",
            "converged": {"residual": 1e-12}, "maxiter": 50
        });
    })
}

#[test]
fn newton_shift_solves_a_degenerate_triple() {
    let plain = degenerate_triple("degenerate_triple", json!({}));
    assert!(
        matches!(plain, Err(Error::Run(ref m)) if m.contains("SolveFailure")),
        "{plain:?}"
    );
    for c in [0.1, 1.0, 10.0] {
        let (run, lp) =
            degenerate_triple(&format!("degenerate_triple_shift_{c}"), json!({"shift": c}))
                .unwrap_or_else(|e| panic!("shift {c}: {e}"));
        let TapeRecord::Solve {
            iterations,
            recover,
            ..
        } = solve_record(&run.tape)
        else {
            unreachable!()
        };
        assert!(recover.is_empty());
        assert!(*iterations <= 12, "shift {c}: {iterations} iterations");
        let z = at_end(&run, &lp, "Box.z");
        assert!(close(&z, &[0.0, 0.0, 0.35], 1e-12), "shift {c}: {z:?}");
    }
}

/// D235: on a nonsingular problem the shift changes the iterates but not the
/// solution beyond the tolerance.
#[test]
fn newton_shift_keeps_the_solution() {
    let (plain, lp) =
        run_variant("adjoint_box", "newton", "adjoint_box_no_shift", |_, _| {}).unwrap();
    let (shifted, lq) = run_variant("adjoint_box", "newton", "adjoint_box_shift", |_, cfg| {
        cfg["schedule"]["method"]["newton"] = json!({"shift": 1.0});
    })
    .unwrap();
    let (a, b) = (at_end(&plain, &lp, "Box.z"), at_end(&shifted, &lq, "Box.z"));
    assert!(close(&a, &b, 1e-12), "{a:?} vs {b:?}");
}

/// D271's valley, a toy of a MOSAIC MESA cell rich in sulfate: two salts a
/// (letovicite) and b (ammonium bisulfate) in [0, 1] whose rates depend
/// almost only on one combination of them, g_i = α_i (0.5 − (0.3 a + b)) −
/// K_i − 10⁻³ z_i with α = (4.62, 1) and K = (0.3, 0). The Jacobian's rows
/// are nearly proportional, so the shifted Newton step runs along the
/// near-null direction, on which the merit is flat; the root, a = 0 and
/// b = 0.5 / 1.001, is on the face where a is absent. On the halving ladder
/// alone the iteration creeps along the valley at the forced 2^-10 and does
/// not converge in 50 iterations; the breakpoint where a reaches 0 crosses it
/// at once.
fn valley(name: &str, cells: &[bool]) -> Result<(ForwardRun<f64>, Dofs), Error> {
    run_variant("adjoint_box", "newton", name, |model, cfg| {
        let index = |v: &str, salt: Value| {
            if cells.is_empty() {
                json!({"op": "index", "args": [v, salt]})
            } else {
                json!({"op": "index", "args": [v, "c", salt]})
            }
        };
        let e = |k: usize| index("z", json!(k));
        let at = |v: &str| index(v, json!("i"));
        let decay = if cells.is_empty() {
            json!(0.001)
        } else {
            json!({"op": "index", "args": ["decay", "c"]})
        };
        let u = json!({"op": "+", "args": [{"op": "*", "args": [0.3, e(1)]}, e(2)]});
        let g = json!({"op": "-", "args": [
            {"op": "-", "args": [
                {"op": "*", "args": [at("alpha"), {"op": "-", "args": [0.5, u]}]},
                at("K")]},
            {"op": "*", "args": [decay, at("z")]}]});
        *model = json!({
            "esm": "2.1.0",
            "metadata": {"name": "valley", "description": "D271: two salts with nearly proportional rates, the root on a face"},
            "index_sets": {"salt": {"kind": "interval", "size": 2}},
            "models": {"Box": {
                "variables": {
                    "z": {"type": "unknown", "shape": ["salt"], "default": 0.1, "lb": 0.0, "ub": 1.0},
                    "K": {"type": "parameter", "shape": ["salt"], "default": [0.3, 0.0]},
                    "alpha": {"type": "parameter", "shape": ["salt"], "default": [4.62, 1.0]}
                },
                "equations": [
                    // The equation is -g ~ 0, so its residual 0 - (-g) is the rate g.
                    {"lhs": {"op": "faq", "output_idx": ["i"], "args": [],
                        "ranges": {"i": {"from": "salt"}},
                        "expr": {"op": "-", "args": [g]}}, "rhs": 0.0}
                ]
            }},
            "solver": {"time_span": {"start": 0, "end": 1}}
        });
        cfg.as_object_mut().unwrap().remove("adjoint");
        cfg["schedule"]["method"] = json!({
            "newton": {"shift": 1.0}, "linesearch": "backtracking",
            "converged": {"residual": 1e-12}, "maxiter": 50
        });
        if !cells.is_empty() {
            model["index_sets"]["cell"] = json!({"kind": "interval", "size": cells.len()});
            let b = &mut model["models"]["Box"];
            for v in ["z", "K", "alpha"] {
                b["variables"][v]["shape"] = json!(["cell", "salt"]);
            }
            // The other cell has two linear residuals and takes ladder steps.
            b["variables"]["K"]["default"] = json!(cells
                .iter()
                .map(|&valley| if valley { [0.3, 0.0] } else { [-0.25, -0.75] })
                .collect::<Vec<_>>());
            b["variables"]["alpha"]["default"] = json!(cells
                .iter()
                .map(|&valley| if valley { [4.62, 1.0] } else { [0.0, 0.0] })
                .collect::<Vec<_>>());
            b["variables"]["decay"] = json!({"type": "parameter", "shape": ["cell"],
                "default": cells.iter().map(|&valley| if valley { 0.001 } else { 1.0 }).collect::<Vec<_>>()});
            let eq = &mut b["equations"][0]["lhs"];
            eq["output_idx"] = json!(["c", "i"]);
            eq["ranges"]["c"] = json!({"from": "cell"});
            cfg["axes"] = json!({"horizontal": ["cell"]});
            cfg["schedule"]["method"]["step_scope"] = json!("block");
        }
    })
}

/// D271: a search the halving ladder leaves undecided tries the step's
/// breakpoints, and the one where letovicite reaches its face is taken. The
/// iterates are pinned bit for bit, as the Julia runtime's test pins them.
#[test]
fn line_search_breakpoints_cross_a_flat_valley() {
    let (run, lp) = valley("valley", &[]).unwrap_or_else(|e| panic!("{e}"));
    let TapeRecord::Solve {
        iterations,
        recover,
        ..
    } = solve_record(&run.tape)
    else {
        unreachable!()
    };
    assert!(recover.is_empty());
    let z = at_end(&run, &lp, "Box.z");
    assert_eq!(z[0], 0.0);
    assert!((z[1] - 0.5 / 1.001).abs() <= 1e-12, "{z:?}");
    assert_eq!(
        (*iterations, z[1].to_bits()),
        (VALLEY_ITERATIONS, VALLEY_B_BITS),
        "{:e}",
        z[1]
    );
}

#[test]
fn line_search_breakpoints_preserve_ladder_blocks() {
    let (mixed, dofs) = valley("valley_mixed_blocks", &[true, false]).unwrap();
    let mixed_z = at_end(&mixed, &dofs, "Box.z");
    let mut iterations = 0;
    for (cell, (name, is_valley)) in [("valley_only", true), ("ladder_only", false)]
        .into_iter()
        .enumerate()
    {
        let (single, dofs) = valley(name, &[is_valley]).unwrap();
        let z = at_end(&single, &dofs, "Box.z");
        for salt in 0..2 {
            assert_eq!(mixed_z[cell + 2 * salt].to_bits(), z[salt].to_bits());
        }
        let TapeRecord::Solve { iterations: n, .. } = solve_record(&single.tape) else {
            unreachable!()
        };
        iterations = iterations.max(*n);
    }
    let TapeRecord::Solve { iterations: n, .. } = solve_record(&mixed.tape) else {
        unreachable!()
    };
    assert_eq!(*n, iterations);
}

#[test]
fn line_search_reuses_the_minimum_after_a_rejected_breakpoint() {
    use earthsci_integrator::algebraic::{AlgebraicInfo, Bound, SolveMethod};
    use earthsci_integrator::operator::{MatrixStorage, Operator, Structure};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct CurvedResidual(Mutex<Vec<f64>>);
    impl Operator<f64> for CurvedResidual {
        fn name(&self) -> &str {
            "curved"
        }
        fn structure(&self) -> Structure {
            Structure::Dense
        }
        fn depends_on_t(&self) -> bool {
            false
        }
        fn linear_in_u(&self) -> bool {
            false
        }
        fn writes(&self) -> Vec<usize> {
            vec![0]
        }
        fn rhs(&self, out: &mut [f64], u: &[f64], _: &[f64], _: f64) {
            self.0.lock().unwrap().push(u[0]);
            let x = u[0] - 0.5;
            out[0] += 0.25 + x + 4096.0 * x * x;
        }
        fn jac(&self, out: &mut MatrixStorage<f64>, u: &[f64], _: &[f64], _: f64) {
            out.add(0, 0, 1.0 + 8192.0 * (u[0] - 0.5));
        }
        fn jvp_u(&self, _: &mut [f64], _: &[f64], _: &[f64], _: f64, _: &[f64]) {
            unreachable!()
        }
        fn vjp_u(&self, _: &mut [f64], _: &[f64], _: &[f64], _: f64, _: &[f64]) {
            unreachable!()
        }
    }

    let op = Arc::new(CurvedResidual::default());
    let info = AlgebraicInfo {
        dofs: vec![0],
        names: vec!["z".into()],
        lower: vec![Some(Bound::Const(0.4))],
        upper: vec![Some(Bound::Const(1.0))],
        frozen: None,
        blocks: None,
        doc: None,
        extents: BTreeMap::new(),
        vjp: vec![],
        fvjp: vec![],
        relax_cells: None,
        block_cells: None,
        elems: None,
    };
    let m = SolveMethod::from_json(
        &json!({"newton": {}, "linesearch": "backtracking", "maxiter": 1}),
        "curved",
    )
    .unwrap();
    let u = [0.5];
    let ops: [Arc<dyn Operator<f64>>; 1] = [op.clone()];
    let r = Residual {
        ops: &ops,
        dofs: &info.dofs,
        u: &u[..],
        t: 0.0,
        team: None,
    };
    let result = run_solve(&r, &info, &[], &[], &m, &u, &u, "curved").unwrap();
    let minimum = 0.5 - 0.25 / 1024.0;
    assert!(!result.ok);
    assert_eq!(result.z, [minimum]);
    let calls = op.0.lock().unwrap();
    assert_eq!(calls.last(), Some(&0.4));
    assert_eq!(calls.iter().filter(|&&z| z == minimum).count(), 1);
}

const VALLEY_ITERATIONS: usize = 6;
const VALLEY_B_BITS: u64 = 4602669820971593224;

/// D271: a search the halving ladder decides takes no breakpoint trial, so
/// its iterates are those it took before the breakpoints, bit for bit (the
/// values are pinned from the runtime before D271).
#[test]
fn line_search_satisfied_by_the_ladder_is_unchanged() {
    let (run, lp) =
        degenerate_triple("degenerate_triple_unchanged", json!({"shift": 1.0})).unwrap();
    let z: Vec<u64> = at_end(&run, &lp, "Box.z")
        .iter()
        .map(|x| x.to_bits())
        .collect();
    let TapeRecord::Solve { iterations, .. } = solve_record(&run.tape) else {
        unreachable!()
    };
    assert_eq!(
        (*iterations, z),
        (TRIPLE_ITERATIONS, TRIPLE_BITS.to_vec()),
        "{:?}",
        at_end(&run, &lp, "Box.z")
    );
}

const TRIPLE_ITERATIONS: usize = 5;
const TRIPLE_BITS: [u64; 3] = [0, 0, 4599976659396225696];

#[test]
fn newton_shift_with_inexact_is_refused() {
    let config = variant_config(
        "adjoint_box",
        "newton",
        "adjoint_box_shift_inexact",
        |_, cfg| {
            cfg["schedule"]["method"]["newton"] = json!({"shift": 1.0, "inexact": true});
        },
    );
    let lp = plan_config(&config, &config.with_file_name("plan"));
    let r = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None);
    assert!(
        matches!(r, Err(Error::Unimplemented(ref m)) if m.contains("newton.shift")),
        "{:?}",
        r.err()
    );
}

/// D234: after Newton fails, the first PTC step crosses the rise in G from
/// 0.003 to 0.3. Switched evolution relaxation then shrinks the step from
/// 0.1 to 0.001 and keeps it there on the plateau, too small to reach the
/// final descent in 200 iterations. The floor prevents that shrink.
#[test]
fn ptc_dt_min_crosses_a_plateau() {
    let plateau = |dt_min: Option<f64>| {
        let name = match dt_min {
            Some(_) => "ptc_plateau_dt_min",
            None => "ptc_plateau",
        };
        let config = variant_config("adjoint_box", "newton", name, |model, cfg| {
            let z = json!({"op": "index", "args": ["z", "i"]});
            let edge = |amplitude, center, width| {
                let x = json!({"op": "/", "args": [{"op": "-", "args": [z, center]}, width]});
                json!({"op": "*", "args": [amplitude,
                    {"op": "+", "args": [1.0, {"op": "tanh", "args": [x]}]}
                ]})
            };
            let rise = json!({"op": "+", "args": [0.003, edge(0.1485, 0.00015, 0.00001)]});
            // The equation is -G ~ 0, so its residual 0 - (-G) is the rate G.
            let minus_g = json!({"op": "-", "args": [edge(0.65, 0.95, 0.02), rise]});
            *model = json!({
                "esm": "2.1.0",
                "metadata": {"name": "ptc_plateau", "description": "D234: a rate with a plateau"},
                "index_sets": {"k": {"kind": "interval", "size": 2}},
                "models": {"Box": {
                    "variables": {"z": {"type": "unknown", "shape": ["k"], "default": 0.0, "lb": 0.0}},
                    "equations": [{"lhs": {"op": "faq", "output_idx": ["i"], "args": [],
                        "ranges": {"i": {"from": "k"}}, "expr": minus_g}, "rhs": 0.0}]
                }},
                "solver": {"time_span": {"start": 0, "end": 1}}
            });
            cfg.as_object_mut().unwrap().remove("adjoint");
            let mut ptc = json!({"dt0": 0.1});
            if let Some(m) = dt_min {
                ptc["dt_min"] = json!(m);
            }
            cfg["schedule"]["method"] = json!({
                "newton": {}, "converged": {"residual": 1e-12}, "maxiter": 1,
                "recover": [{"method": {"ptc": ptc, "maxiter": 200}}]
            });
        });
        let lp = plan_config(&config, &config.with_file_name("plan"));
        RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap()
    };
    let spec = plateau(None);
    let solve = &spec.schedule.solves[0];
    let u0 = spec.u0();
    let p = &spec.problem.p;
    let residual = Residual {
        ops: &solve.ops,
        dofs: &solve.info.dofs,
        u: &u0,
        t: 0.0,
        team: None,
    };
    let failed = run_solve(
        &residual,
        &solve.info,
        p,
        &solve.pnames,
        &solve.method,
        &solve.initial,
        &solve.initial,
        &solve.id,
    )
    .unwrap();
    assert!(!failed.ok);
    assert_eq!(failed.recover, ["method"]);
    assert_eq!(failed.iterations, 200);
    assert!(matches!(spec.forward(&u0, p), Err(Error::Run(ref m)) if m.contains("SolveFailure")));
    let spec = plateau(Some(0.1));
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    let TapeRecord::Solve { recover, .. } = solve_record(&run.tape) else {
        unreachable!()
    };
    assert_eq!(recover, &["method"]);
    let want = 0.95 + 0.02 * (0.3f64 / 0.65 - 1.0).atanh();
    let z = run.final_state();
    assert!(close(z, &[want, want], 1e-10), "{z:?} vs {want}");
}

#[test]
fn relax_snap_requires_a_finite_lower_bound() {
    let result = run_variant("box_relax", "relax", "unbounded_relax_snap", |model, _| {
        model["models"]["Salt"]["variables"]["E"]
            .as_object_mut()
            .unwrap()
            .remove("lb");
    });
    assert!(matches!(result, Err(Error::Run(ref message))
        if message.contains("relax.snap requires a finite lower bound for Salt.E")));
}

#[test]
fn relax_ignores_nonfinite_measure_after_block_stops() {
    let (run, lp) = run_variant("box_relax", "relax", "stopped_relax_measure", |model, _| {
        let expr = &mut model["models"]["Salt"]["equations"][3]["rhs"]["expr"];
        // Cell 2 snaps to zero and stops on pass one. Its measure is infinite
        // on the remaining passes, while the other two cells keep stepping.
        *expr = json!({"op": "ifelse", "args": [
            {"op": "==", "args": ["i", 2]},
            {"op": "/", "args": [1.0, {"op": "index", "args": ["E", "i"]}]},
            expr
        ]});
    })
    .unwrap();
    assert!(close(
        &at_end(&run, &lp, "Salt.E"),
        &[6.0232220185800935, 0.0, 9.933],
        1e-12
    ));
}

/// MOSAIC's relaxation (D173): cell 2 snaps to 0 on the first pass, cell 3
/// stops when its solid passes 98% of its total (pass 4), cell 1 when its
/// measure is within 0.01 (pass 9). With 3 passes and `on_maxiter`
/// `accept` the solve keeps the third pass's iterate.
#[test]
fn box_relax() {
    let (run, lp) = run_case("box_relax", "relax");
    let e = at_end(&run, &lp, "Salt.E");
    assert!(close(&e, &[6.0232220185800935, 0.0, 9.933], 1e-12), "{e:?}");
    let TapeRecord::Solve {
        iterations, active, ..
    } = solve_record(&run.tape)
    else {
        unreachable!()
    };
    assert_eq!(*iterations, 9);
    assert_eq!(active["Salt.E"].lower, vec![1]);
    assert!(active["Salt.E"].degenerate.is_empty());
    let (run, lp) = run_case("box_relax", "relax_accept");
    let e = at_end(&run, &lp, "Salt.E");
    assert!(close(&e, &[8.986666666666666, 0.0, 9.933], 1e-12), "{e:?}");
    let TapeRecord::Solve { iterations, .. } = solve_record(&run.tape) else {
        unreachable!()
    };
    assert_eq!(*iterations, 3);
}

/// `relax` with `group` (D174): E[cell, salt], column-major. Grouped by
/// cell, salt 2 of cell 1 reaching 98% solid (pass 4) stops salt 1 of
/// cell 1 too, at 8.99 instead of 6.02; cell 2 stops when salt 2 is within
/// 0.01 (pass 9), salt 1 having snapped to 0. Ungrouped, the blocks are the
/// plan's, one per element, and salt 1 of cell 1 relaxes on to 6.02.
#[test]
fn box_relax_group() {
    let (run, lp) = run_case("box_relax_group", "grouped");
    let e = at_end(&run, &lp, "Salt.E");
    let want = [8.986666666666666, 0.0, 9.933, 3.0116110092900468];
    assert!(close(&e, &want, 1e-12), "{e:?}");
    let TapeRecord::Solve {
        iterations, active, ..
    } = solve_record(&run.tape)
    else {
        unreachable!()
    };
    assert_eq!(*iterations, 9);
    assert_eq!(active["Salt.E"].lower, vec![1]);
    let (run, lp) = run_case("box_relax_group", "ungrouped");
    let e = at_end(&run, &lp, "Salt.E");
    let want = [6.0232220185800935, 0.0, 9.933, 3.0116110092900468];
    assert!(close(&e, &want, 1e-12), "{e:?}");
    let TapeRecord::Solve { iterations, .. } = solve_record(&run.tape) else {
        unreachable!()
    };
    assert_eq!(*iterations, 9);
}

/// The stop observed of a pass is read at its snapped iterate: here cell 2
/// stops once its salt 1 is 0, which the first pass's snap makes it, so its
/// salt 2 never leaves 0. Cell 1 snaps nothing and goes on as without that.
#[test]
fn relax_evaluates_a_snapped_cell_again() {
    let (run, lp) = run_variant(
        "box_relax_group",
        "grouped",
        "relax_stop_at_the_snap",
        |model, _| {
            let expr = &mut model["models"]["Salt"]["equations"][5]["rhs"]["expr"];
            *expr = json!({"op": "ifelse", "args": [
                {"op": "and", "args": [{"op": "==", "args": ["i", 2]},
                    {"op": "==", "args": [{"op": "index", "args": ["E", "i", 1]}, 0.0]}]},
                1.0,
                expr
            ]});
        },
    )
    .unwrap();
    let e = at_end(&run, &lp, "Salt.E");
    assert!(
        close(&e, &[8.986666666666666, 0.0, 9.933, 0.0], 1e-12),
        "{e:?}"
    );
    let TapeRecord::Solve { iterations, .. } = solve_record(&run.tape) else {
        unreachable!()
    };
    assert_eq!(*iterations, 4);
}

/// A cell that a pass does not snap keeps that pass's own values, whatever an
/// earlier snap left for it: cell 2 snaps salt 1 on pass 1 and salt 2 on pass
/// 3 or 4, and cell 1 never snaps. On pass 3 cell 1 still steps by its
/// liquid, which every pass changes, and on pass 4 its salt 2 has just
/// reached 98% solid, which stops the cell. The node is solved in a group, so
/// that its document is evaluated at cells.
#[test]
fn relax_steps_with_its_own_pass_beside_a_later_snap() {
    for start in [0.03, 0.3] {
        let (run, lp) = run_variant(
            "box_relax_group",
            "grouped",
            &format!("relax_later_snap_{start}"),
            |model, _| {
                let variables = &mut model["models"]["Salt"]["variables"];
                variables["T"]["default"][1] = json!([1.0, 1.0]);
                variables["E0"]["default"][1] = json!([0.005, start]);
            },
        )
        .unwrap();
        let e = at_end(&run, &lp, "Salt.E");
        assert!(
            close(&e, &[8.986666666666666, 0.0, 9.933, 0.0], 1e-12),
            "{start}: {e:?}"
        );
        let TapeRecord::Solve { iterations, .. } = solve_record(&run.tape) else {
            unreachable!()
        };
        assert_eq!(*iterations, 4, "{start}");
    }
}

/// `last_pass` (D221): Salt.W is set to the liquid L = T - E at the iterate
/// each cell's last pass started from. Cell 2 snaps on its first pass, so its
/// liquid is the one before the snap, 1 - 0.005; cell 3 stops on pass 4 and
/// cell 1 on pass 9, at the iterate they keep. With 3 passes and `on_maxiter`
/// `accept`, cells 1 and 3 report the liquid after two passes, one step
/// behind the iterate kept; the tape records the values. The solids are
/// box_relax's.
#[test]
fn box_relax_last() {
    let (run, lp) = run_case("box_relax_last", "last");
    let e = at_end(&run, &lp, "Salt.E");
    assert!(close(&e, &[6.0232220185800935, 0.0, 9.933], 1e-12), "{e:?}");
    let w = at_end(&run, &lp, "Salt.W");
    let want = [10.0 - 6.0232220185800935, 0.995, 10.0 - 9.933];
    assert!(close(&w, &want, 1e-12), "{w:?}");
    let TapeRecord::Solve {
        iterations,
        last_pass,
        ..
    } = solve_record(&run.tape)
    else {
        unreachable!()
    };
    assert_eq!(*iterations, 9);
    assert_eq!(last_pass, &w);
    let (run, lp) = run_case("box_relax_last", "last_accept");
    let e = at_end(&run, &lp, "Salt.E");
    assert!(close(&e, &[8.986666666666666, 0.0, 9.933], 1e-12), "{e:?}");
    let w = at_end(&run, &lp, "Salt.W");
    assert!(close(&w, &[0.8, 0.995, 0.67], 1e-12), "{w:?}");
}

/// The schedule of the fixture case's plan, with `change` applied to its
/// run config first.
fn spec_of(fixture: &str, case: &str, name: &str, change: impl FnOnce(&mut Value)) -> RunSpec<f64> {
    let input = fixtures().join(fixture);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("algebraic_runtime")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(input.join("model.esm"), dir.join("model.esm")).unwrap();
    let mut config: Value =
        serde_json::from_slice(&std::fs::read(input.join(format!("{case}.run.json"))).unwrap())
            .unwrap();
    change(&mut config);
    let path = dir.join(format!("{case}.run.json"));
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    plan(&path, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap();
    let lp = load_plan::<f64>(&dir.join("plan")).unwrap();
    RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap()
}

#[test]
fn grouped_relax_last_pass_merges_targets() {
    let spec = spec_of(
        "box_relax_last",
        "last",
        "grouped_relax_last_pass",
        |config| {
            config["schedule"] = json!({
                "subcycle": config["schedule"].clone(),
                "group": ["cell"],
                "limits": [{"max": 1}],
            });
        },
    );
    let u0 = spec.u0();
    let p = &spec.problem.p;
    let serial = spec.forward(&u0, p).unwrap();
    let (water, _) = &spec.problem.extents["Salt.W"];
    assert_eq!(serial.outputs.last().unwrap().1[*water + 1], 0.995);

    spec.set_threads(2);
    let parallel = spec.forward(&u0, p).unwrap();
    assert_eq!(serial.outputs, parallel.outputs);
}

/// The schedule's one solve run by default and with forced whole-domain
/// evaluation (D190): the same iterate, iterations and outcome.
fn relax_at_cells_and_whole(spec: &RunSpec<f64>) -> (Vec<f64>, usize, bool) {
    let s = &spec.schedule.solves[0];
    let u0 = spec.u0();
    let p = spec.problem.p.clone();
    let r = Residual {
        ops: &s.ops,
        dofs: &s.info.dofs,
        u: &u0,
        t: 0.0,
        team: None,
    };
    let cells = run_solve(
        &r, &s.info, &p, &s.pnames, &s.method, &s.initial, &s.initial, "x",
    )
    .unwrap();
    let mut whole_info = s.info.clone();
    whole_info.relax_cells = None;
    let whole = run_solve(
        &r,
        &whole_info,
        &p,
        &s.pnames,
        &s.method,
        &s.initial,
        &s.initial,
        "x",
    )
    .unwrap();
    let bits = |z: &[f64]| z.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&cells.z),
        bits(&whole.z),
        "{:?} vs {:?}",
        cells.z,
        whole.z
    );
    assert_eq!(cells.iterations, whole.iterations);
    assert_eq!(cells.ok, whole.ok);
    assert_eq!(cells.lower, whole.lower);
    (cells.z, cells.iterations, cells.ok)
}

/// D190: when EarthSciAST supports a cell program, the solve evaluates only
/// cell 2's documents after cell 1 stops (pass 4).
#[test]
fn relax_evaluates_only_the_groups_still_iterating() {
    let spec = spec_of("box_relax_group", "grouped", "relax_cells_grouped", |_| {});
    let (z, it, ok) = relax_at_cells_and_whole(&spec);
    assert!(ok);
    assert_eq!(it, 9);
    let want = [8.986666666666666, 0.0, 9.933, 3.0116110092900468];
    assert!(close(&z, &want, 1e-12), "{z:?}");
}

/// D190 with `on_maxiter: "accept"`: six passes leave cell 2 unstopped, and
/// the last iterate is kept as without the evaluation at cells.
#[test]
fn relax_at_cells_keeps_the_last_iterate_at_the_pass_cap() {
    let spec = spec_of("box_relax_group", "grouped", "relax_cells_accept", |c| {
        c["schedule"]["method"]["maxiter"] = json!(6);
        c["schedule"]["method"]["on_maxiter"] = json!("accept");
    });
    let (z, it, ok) = relax_at_cells_and_whole(&spec);
    assert!(ok);
    assert_eq!(it, 6);
    let want = [8.986666666666666, 0.0, 9.933, 2.881127485005571];
    assert!(close(&z, &want, 1e-12), "{z:?}");
}

#[test]
fn picard_roots() {
    // The roots of z + z³ = c, c = i/4 (spec/toy-problems.md §1.11).
    let want = [
        0.2367329038645632,
        0.4238537990697833,
        0.5673642266809228,
        0.6823278038280195,
    ];
    for (case, tol) in [
        ("picard", 1e-12),
        ("rel_change", 1e-11),
        ("newton_rel_change", 1e-11),
    ] {
        let (run, lp) = run_case("toy_picard_roots", case);
        let z = at_end(&run, &lp, "Picard.z");
        assert!(close(&z, &want, tol), "{case}: {z:?}");
        let TapeRecord::Solve { iterations, .. } = solve_record(&run.tape) else {
            unreachable!()
        };
        // Picard with ν frozen is the fixed point z ← c/ν(z): linear
        // convergence, at rate 0.64 in the slowest cell; Newton is quadratic.
        if case == "newton_rel_change" {
            assert!(*iterations <= 8, "{case}: {iterations}");
        } else {
            assert!((30..=100).contains(iterations), "{case}: {iterations}");
        }
    }
}

#[test]
fn picard_faces_l1_by() {
    // §1.11 over cell × face under PISM's norm (D137): the same four roots,
    // column-major over (cell, face), c = ((0.25, 0.5), (0.75, 1.0)).
    let want = [
        0.2367329038645632,
        0.5673642266809228,
        0.4238537990697833,
        0.6823278038280195,
    ];
    let (run, lp) = run_case("toy_picard_roots", "l1_by_face");
    let z = at_end(&run, &lp, "Picard.z");
    assert!(close(&z, &want, 1e-11), "{z:?}");
    let TapeRecord::Solve { iterations, .. } = solve_record(&run.tape) else {
        unreachable!()
    };
    assert!((30..=100).contains(iterations), "{iterations}");
}

#[test]
fn picard_underrelax_frozen() {
    // §1.11 with c = 2.5 i: plain Picard z ← c/ν(z) diverges; the recover
    // ladder's underrelax_frozen holds ν at 0.5 ν(z_k) + 0.5 ν̄_{k−1} (D139).
    let want = [
        1.1147471097045167,
        1.5159802276928207,
        1.787609408374904,
        2.0,
    ];
    let (run, lp) = run_case("toy_picard_roots", "underrelax_frozen");
    let z = at_end(&run, &lp, "Picard.z");
    assert!(close(&z, &want, 1e-11), "{z:?}");
    let TapeRecord::Solve {
        recover,
        iterations,
        ..
    } = solve_record(&run.tape)
    else {
        unreachable!()
    };
    assert_eq!(recover, &vec!["underrelax_frozen".to_string()]);
    assert!(*iterations <= 60, "{iterations}");
}

#[test]
fn box_lcp() {
    for case in ["newton", "newton_inexact", "ptc"] {
        let (run, lp) = run_case("toy_box_lcp", case);
        // Both bounds active: z₁ at its referenced upper bound, z₂ at 0 (§1.8).
        assert_eq!(at_end(&run, &lp, "Box.z"), vec![0.25, 0.0], "{case}");
        let TapeRecord::Solve { active, .. } = solve_record(&run.tape) else {
            unreachable!()
        };
        let want = ActiveSet {
            lower: vec![1],
            upper: vec![0],
            degenerate: vec![],
        };
        assert_eq!(active.get("Box.z"), Some(&want), "{case}");
        // The tape's JSON Lines form reads back the same record (spec/tape.md §5).
        let back = Tape::from_jsonl(&run.tape.to_jsonl()).unwrap();
        assert!(solve_record(&back).bitwise_eq(solve_record(&run.tape)));
    }
}

#[test]
fn phase_joint() {
    // `per_cell` names cell the only horizontal axis (salt inside the cell, D123).
    for case in ["ptc", "per_cell"] {
        let (run, lp) = run_case("toy_phase_joint", case);
        // s column-major over cell × salt; cell 1 saturates salt 1 (§1.9).
        assert!(close(
            &at_end(&run, &lp, "Phase.s"),
            &[1.0, 0.0, 0.0, 0.0],
            1e-11
        ));
        assert!(close(&at_end(&run, &lp, "Phase.w"), &[1.0, 0.75], 1e-11));
    }
}

#[test]
fn robertson_dae() {
    let (ode, olp) = run_case("toy_robertson", "rodas4");
    let y1 = at_end(&ode, &olp, "Kinetics.y1")[0];
    let y2 = at_end(&ode, &olp, "Kinetics.y2")[0];
    for (case, rtol) in [
        ("rodas4", 1e-8),
        ("kvaerno4", 1e-6),
        ("trbdf2", 1e-4),
        ("inconsistent", 1e-8),
    ] {
        let (run, lp) = run_case("toy_robertson_dae", case);
        assert_eq!(run.outputs.last().unwrap().0, 40.0, "{case}");
        let y: Vec<f64> = ["Rober.y1", "Rober.y2", "Rober.y3"]
            .iter()
            .map(|v| at_end(&run, &lp, v)[0])
            .collect();
        assert!(
            (y[0] - y1).abs() <= rtol * y1.abs(),
            "{case}: y1 {} vs {y1}",
            y[0]
        );
        assert!(
            (y[1] - y2).abs() <= rtol * y2.abs(),
            "{case}: y2 {} vs {y2}",
            y[1]
        );
        // The algebraic equation holds at the step ends (stiffly accurate methods).
        assert!(
            (1.0 - y.iter().sum::<f64>()).abs() <= 1e-14,
            "{case}: {y:?}"
        );
    }
}

/// Plans the fixture case and runs it forward with its run config's
/// `adjoint`: the run spec, the forward run and the state DOFs.
fn adjoint_case(fixture: &str, case: &str) -> (RunSpec<f64>, ForwardRun<f64>, Dofs) {
    let rcpath = fixtures().join(fixture).join(format!("{case}.run.json"));
    adjoint_at(&rcpath, fixture, case)
}

/// Plans the run config at `rcpath`, loads the plan, and runs it forward
/// with the run config's `adjoint`.
fn adjoint_at(rcpath: &Path, fixture: &str, case: &str) -> (RunSpec<f64>, ForwardRun<f64>, Dofs) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("algebraic_runtime")
        .join(format!("{fixture}__{case}"));
    let _ = std::fs::remove_dir_all(&dir);
    plan(rcpath, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("{fixture}/{case}: plan: {e}"));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("{fixture}/{case}: load: {e}"));
    let dofs = lp.state_dofs.clone();
    let pj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    let rj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(rcpath).unwrap()).unwrap();
    let rc = RunConfig::from_value(&serde_json::json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": rj["adjoint"],
    }))
    .unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &rc, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{fixture}/{case}: run spec: {e}"));
    let run = spec
        .forward(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{fixture}/{case}: forward: {e}"));
    (spec, run, dofs)
}

fn pass(o: Outcome, what: &str) {
    match o {
        Outcome::Pass(m) => println!("{what}: {m}"),
        other => panic!("{what}: {other:?}"),
    }
}

/// A pseudo-random number in [−1, 1].
fn rnd(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// The per-invocation dot-product identity of a solve (spec/adjoint.md
/// §7.1, §4.6): ⟨λ, dz⟩ against ⟨λₙ, δu⟩ + ⟨p̄, δp⟩ for the implicit-function
/// tangent and the adjoint at the same converged `z`, relative to the terms'
/// magnitude.
#[allow(clippy::too_many_arguments)]
fn node_dot(
    r: &Residual<'_, f64>,
    info: &earthsci_integrator::algebraic::AlgebraicInfo,
    z: &[f64],
    p: &[f64],
    held: &[bool],
    up: &[bool],
    wrt_p: &[bool],
) -> f64 {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let n = r.state_f64(z).len();
    let du: Vec<f64> = (0..n).map(|_| rnd(&mut seed)).collect();
    let dp: Vec<f64> = wrt_p
        .iter()
        .map(|&w| if w { rnd(&mut seed) } else { 0.0 })
        .collect();
    let dz = solve_tangent(r, info, z, p, held, up, &du, &dp).unwrap();
    let mut lam = vec![0.0; n];
    let lz: Vec<f64> = info.dofs.iter().map(|_| rnd(&mut seed)).collect();
    for (&d, &v) in info.dofs.iter().zip(&lz) {
        lam[d] = v;
    }
    let mut pbar = vec![0.0; p.len()];
    solve_adjoint(r, info, z, p, held, up, &mut lam, &mut pbar, None).unwrap();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let abs_dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x * y).abs()).sum::<f64>();
    let (lhs, rhs) = (dot(&lz, &dz), dot(&lam, &du) + dot(&pbar, &dp));
    let scale = abs_dot(&lz, &dz).max(abs_dot(&lam, &du) + abs_dot(&pbar, &dp));
    (lhs - rhs).abs() / scale.max(f64::MIN_POSITIVE)
}

#[test]
fn adjoint_refuses_restricted_solve() {
    let dir = tempfile::tempdir().unwrap();
    let input = fixtures().join("toy_resolve_decay/resolve.run.json");
    let read =
        |path: &Path| serde_json::from_slice::<Value>(&std::fs::read(path).unwrap()).unwrap();
    let mut config = read(&input);
    let mut model = read(
        &input
            .parent()
            .unwrap()
            .join(config["model"].as_str().unwrap()),
    );
    // The differential leaf can take an adjoint. Only the solve reads an
    // external state, through the residual 2z = x.
    model["models"]["Box"]["equations"][1]["rhs"]["args"][1] = json!("x");
    config["model"] = json!("model.esm");
    config["schedule"]["sequence"]
        .as_array_mut()
        .unwrap()
        .remove(0);
    std::fs::write(
        dir.path().join("model.esm"),
        serde_json::to_vec(&model).unwrap(),
    )
    .unwrap();
    let path = dir.path().join("run.json");
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    let out = dir.path().join("plan");
    let lp = plan_config(&path, &out);
    assert!(out.join("derived/alg.split_jacobian.esm").is_file());
    let manifest = read(&out.join("plan.json"));
    let rc = RunConfig::from_value(&json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": manifest["schedule"], "step": manifest["step"],
        "adjoint": {"functional": {"sum": "Box.z", "over": "final"}, "wrt": ["u0"]}
    }))
    .unwrap();
    let err = RunSpec::<f64>::with_problem(lp.problem, &rc, lp.tspan, None)
        .err()
        .expect("the solve's state product is unavailable");
    assert!(
        err.to_string()
            .contains("solve node z_after: operator alg does not provide vjp_u"),
        "{err}"
    );
}

/// The adjoint of a solve (spec/adjoint.md §4.6, D127): the parameter
/// products, a parameter and an observed bound, the per-invocation identity,
/// finite differences of the frozen-tape map (the active set held) and the
/// exact replay.
#[test]
fn solve_adjoint_toys() {
    for (fixture, case) in [
        ("adjoint_cubic", "newton"),
        ("adjoint_box", "newton"),
        ("toy_phase_joint", "adjoint"),
    ] {
        let what = format!("{fixture}/{case}");
        let (spec, run, dofs) = adjoint_case(fixture, case);
        let p = spec.problem.p.clone();
        let u0 = spec.u0();
        let TapeRecord::Solve { z, active, t, .. } = solve_record(&run.tape) else {
            unreachable!()
        };
        let s = &spec.schedule.solves[0];
        let (held, up) = held_set(&s.info, active);
        let r = Residual {
            ops: &s.ops,
            dofs: &s.info.dofs,
            u: &u0,
            t: *t,
            team: None,
        };
        let mis = node_dot(&r, &s.info, z, &p, &held, &up, &spec.wrt_p);
        assert!(mis <= 1e-12, "{what}: per-invocation identity {mis:e}");
        let g = spec.gradient(&run, &p).unwrap();
        assert!(g.p.iter().any(|&x| x != 0.0), "{what}: a zero gradient");
        pass(
            check_fd(&spec, &run, &g, 1e-6, &[1e-3, 1e-4, 1e-5]),
            &format!("{what} fd"),
        );
        pass(
            check_replay(&spec, &run, &u0, &p),
            &format!("{what} replay"),
        );
        let at = |n: &str| {
            spec.problem
                .param_names
                .iter()
                .position(|x| x == n)
                .unwrap()
        };
        if fixture == "adjoint_box" {
            // Both bounds active: dz₁/dcap = zmax₁ through the frozen
            // residual's product, dz₂/dzlo = 1 through the parameter bound,
            // and b does not move an unknown held at a bound.
            assert!((g.p[at("Box.cap")] - 0.25).abs() <= 1e-14, "{:?}", g.p);
            assert!((g.p[at("Box.zlo")] - 1.0).abs() <= 1e-14, "{:?}", g.p);
            assert_eq!(g.p[at("Box.beta")], 0.0);
        } else if fixture == "adjoint_cubic" {
            // Σ dz/da = Σ cᵢ / (1 + 3zᵢ²).
            let z = at_end(&run, &dofs, "Cubic.z");
            let want: f64 = [1.0, 2.0, 3.0, 4.0]
                .iter()
                .zip(&z)
                .map(|(c, z)| c / (1.0 + 3.0 * z * z))
                .sum();
            assert!(
                (g.p[at("Cubic.a")] - want).abs() <= 1e-12 * want,
                "{} {want}",
                g.p[0]
            );
        }
    }
}

/// spec/methods.md §15.7: a scale_param action rescales a parameter, and a
/// bound that reads it (adjoint_box's observed upper bound zcap = cap zmax)
/// is evaluated again from the scaled value; the adjoint carries the
/// recorded factor on the bound's cotangent.
#[test]
fn scale_param_reevaluates_a_bound() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("algebraic_runtime")
        .join("scale_param_bound_input");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        fixtures().join("adjoint_box/model.esm"),
        dir.join("model.esm"),
    )
    .unwrap();
    let mut rc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("adjoint_box/newton.run.json")).unwrap(),
    )
    .unwrap();
    rc["schedule"]["method"] = serde_json::json!({
        "ptc": {"dt0": 1e-6}, "converged": {"residual": 1e-12}, "maxiter": 1,
        "recover": [{"scale_param": "Box.cap", "by": 1.5, "max": 1}, {"method": {"newton": {}, "maxiter": 50}}]
    });
    let rcpath = dir.join("scaled.run.json");
    std::fs::write(&rcpath, serde_json::to_vec_pretty(&rc).unwrap()).unwrap();
    let (spec, run, dofs) = adjoint_at(&rcpath, "adjoint_box", "scaled");
    let TapeRecord::Solve { recover, .. } = solve_record(&run.tape) else {
        unreachable!()
    };
    assert_eq!(recover, &["scale_param".to_string(), "method".to_string()]);
    // z₁ at 1.5 cap zmax₁ = 0.375, not at the unscaled 0.25.
    assert_eq!(at_end(&run, &dofs, "Box.z"), vec![0.375, 0.0]);
    let p = spec.problem.p.clone();
    let g = spec.gradient(&run, &p).unwrap();
    let cap = spec
        .problem
        .param_names
        .iter()
        .position(|x| x == "Box.cap")
        .unwrap();
    assert!((g.p[cap] - 0.375).abs() <= 1e-14, "{:?}", g.p);
    pass(
        check_fd(&spec, &run, &g, 1e-6, &[1e-3, 1e-4, 1e-5]),
        "scale_param bound fd",
    );
}

/// The adjoint of an index-1 DAE (spec/adjoint.md §5.10, D127) with respect
/// to the initial state: ESDIRK steps with σM − J and the consistent
/// initialization as a §4.6 solve; finite differences of the frozen-tape
/// map, the initialization's per-invocation identity, the exact replay.
#[test]
fn dae_adjoint_robertson() {
    for case in ["kvaerno4_adjoint", "trbdf2_adjoint"] {
        let (spec, run, dofs) = adjoint_case("toy_robertson_dae", case);
        let p = spec.problem.p.clone();
        let u0 = spec.u0();
        let g = spec.gradient(&run, &p).unwrap();
        assert_eq!(
            g.u0[dofs["Rober.y3"][0]], 0.0,
            "{case}: y3 only starts the initialization"
        );
        pass(
            check_fd(&spec, &run, &g, 1e-5, &[1e-3, 1e-4, 1e-5]),
            &format!("{case} fd"),
        );
        pass(
            check_replay(&spec, &run, &u0, &p),
            &format!("{case} replay"),
        );
        let d = spec.schedule.leaves[0].dae.as_ref().unwrap();
        let r = Residual {
            ops: &d.ops,
            dofs: &d.info.dofs,
            u: &u0,
            t: 0.0,
            team: None,
        };
        let warm: Vec<f64> = d.info.dofs.iter().map(|&j| u0[j]).collect();
        let o = run_solve(&r, &d.info, &p, &d.pnames, &d.init, &warm, &warm, case).unwrap();
        let nz = o.z.len();
        let mis = node_dot(
            &r,
            &d.info,
            &o.z,
            &p,
            &vec![false; nz],
            &vec![false; nz],
            &vec![false; p.len()],
        );
        assert!(mis <= 1e-12, "{case}: initialization identity {mis:e}");
    }
}

/// Counts of the evaluations a solve makes through its frozen documents
/// (D245): whole-domain evaluations of the frozen observeds alone and with
/// the residual, and evaluations at cells of both, of the frozen observeds
/// alone and of the residual alone.
#[derive(Default, Debug)]
struct Counts {
    values: std::sync::atomic::AtomicUsize,
    with_residual: std::sync::atomic::AtomicUsize,
    cells_both: std::sync::atomic::AtomicUsize,
    cells_frozen: std::sync::atomic::AtomicUsize,
    cells_residual: std::sync::atomic::AtomicUsize,
}

impl Counts {
    fn get(&self) -> [usize; 5] {
        use std::sync::atomic::Ordering::Relaxed;
        [
            self.values.load(Relaxed),
            self.with_residual.load(Relaxed),
            self.cells_both.load(Relaxed),
            self.cells_frozen.load(Relaxed),
            self.cells_residual.load(Relaxed),
        ]
    }
}

fn bump(c: &std::sync::atomic::AtomicUsize) {
    c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

struct CountingFrozen {
    inner: std::sync::Arc<dyn earthsci_integrator::algebraic::FrozenEval>,
    n: std::sync::Arc<Counts>,
}

impl earthsci_integrator::algebraic::FrozenEval for CountingFrozen {
    fn values(&self, x: &[f64], p: &[f64], t: f64) -> Result<Vec<Vec<f64>>, String> {
        bump(&self.n.values);
        self.inner.values(x, p, t)
    }
    fn has_jacobian(&self) -> bool {
        self.inner.has_jacobian()
    }
    fn jacobian(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
    ) -> Result<earthsci_integrator::algebraic::Entries, String> {
        self.inner.jacobian(x, p, t)
    }
    fn jacobian_at(
        &self,
        x: &[f64],
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
    ) -> Result<earthsci_integrator::algebraic::Entries, String> {
        self.inner.jacobian_at(x, frozen, p, t)
    }
    fn names(&self) -> &[String] {
        self.inner.names()
    }
    fn gives_residual(&self) -> bool {
        self.inner.gives_residual()
    }
    fn values_with_residual(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        dofs: &[usize],
    ) -> Result<earthsci_integrator::algebraic::ValuesWithResidual, String> {
        bump(&self.n.with_residual);
        self.inner.values_with_residual(x, p, t, dofs)
    }
}

struct CountingCells {
    inner: std::sync::Arc<dyn earthsci_integrator::algebraic::RelaxCells>,
    n: std::sync::Arc<Counts>,
}

impl earthsci_integrator::algebraic::RelaxCells for CountingCells {
    fn n_cells(&self) -> usize {
        self.inner.n_cells()
    }
    fn cell_of(&self) -> &[usize] {
        self.inner.cell_of()
    }
    fn residual(&self, x: &[f64], p: &[f64], t: f64, cells: &[usize], g: &mut [f64]) {
        bump(&self.n.cells_residual);
        self.inner.residual(x, p, t, cells, g)
    }
    fn frozen(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        cells: &[usize],
        vals: &mut [Vec<f64>],
        held: Option<&earthsci_integrator::algebraic::HeldElements>,
    ) -> Result<(), String> {
        bump(&self.n.cells_frozen);
        self.inner.frozen(x, p, t, cells, vals, held)
    }
    fn gives_residual(&self) -> bool {
        self.inner.gives_residual()
    }
    fn both(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        cells: &[usize],
        g: &mut [f64],
        vals: &mut [Vec<f64>],
        held: Option<&earthsci_integrator::algebraic::HeldElements>,
    ) -> Result<(), String> {
        if self.inner.gives_residual() {
            bump(&self.n.cells_both);
            return self.inner.both(x, p, t, cells, g, vals, held);
        }
        // Through the counted calls.
        self.frozen(x, p, t, cells, vals, held)?;
        self.residual(x, p, t, cells, g);
        Ok(())
    }
}

/// The schedule's one solve run with its frozen documents and evaluation at
/// cells counted, at cells (`at_cells`) or over the whole domain: the
/// outcome and the counts.
fn counted_solve(
    spec: &RunSpec<f64>,
    at_cells: bool,
) -> (earthsci_integrator::algebraic::SolveOutcome, [usize; 5]) {
    use earthsci_integrator::algebraic::{Frozen, RelaxCellsRef};
    use std::sync::Arc;
    let s = &spec.schedule.solves[0];
    let u0 = spec.u0();
    let p = spec.problem.p.clone();
    let n = Arc::new(Counts::default());
    let mut info = s.info.clone();
    let Some(Frozen(f)) = &info.frozen else {
        panic!("the solve has frozen documents")
    };
    info.frozen = Some(Frozen(Arc::new(CountingFrozen {
        inner: f.clone(),
        n: n.clone(),
    })));
    info.relax_cells = match (&info.relax_cells, at_cells) {
        (Some(RelaxCellsRef(c)), true) => Some(RelaxCellsRef(Arc::new(CountingCells {
            inner: c.clone(),
            n: n.clone(),
        }))),
        (None, true) => panic!("the solve has an evaluation at cells"),
        (_, false) => None,
    };
    let r = Residual {
        ops: &s.ops,
        dofs: &s.info.dofs,
        u: &u0,
        t: 0.0,
        team: None,
    };
    let o = run_solve(
        &r, &info, &p, &s.pnames, &s.method, &s.initial, &s.initial, "x",
    )
    .unwrap();
    let counts = n.get();
    (o, counts)
}

/// The fixture case's plan as planned (its frozen residual document gives
/// the residual, D245) and the same plan without `frozen_gives_residual`,
/// whose runtime evaluates the two documents.
fn one_and_two_documents(
    fixture: &str,
    case: &str,
    name: &str,
    change: impl FnOnce(&mut Value),
) -> (RunSpec<f64>, RunSpec<f64>) {
    let one = spec_of(fixture, case, name, change);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("algebraic_runtime")
        .join(name)
        .join("plan");
    let path = dir.join("plan.json");
    let mut plan: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut found = false;
    for (_, entry) in plan["operators"].as_object_mut().unwrap() {
        if let Some(e) = entry.as_object_mut() {
            found |= e.remove("frozen_gives_residual") == Some(json!(true));
        }
    }
    assert!(
        found,
        "{fixture}/{case}: the plan has frozen_gives_residual"
    );
    std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let two = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    (one, two)
}

fn same_outcome(
    a: &earthsci_integrator::algebraic::SolveOutcome,
    b: &earthsci_integrator::algebraic::SolveOutcome,
) {
    let bits = |z: &[f64]| z.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.z), bits(&b.z), "{:?} vs {:?}", a.z, b.z);
    assert_eq!((a.ok, a.iterations), (b.ok, b.iterations));
    assert_eq!((&a.lower, &a.upper), (&b.lower, &b.upper));
    let lp = |o: &earthsci_integrator::algebraic::SolveOutcome| {
        o.last_pass.iter().map(|v| bits(v)).collect::<Vec<_>>()
    };
    assert_eq!(lp(a), lp(b));
}

/// D245: with the frozen residual document giving the residual, a relax pass
/// evaluates one document, the start's evaluation serves the first pass, and
/// the last-pass observeds come from the passes; the iterate, the passes and
/// the last-pass values are the two documents' bit for bit. box_relax_last
/// grouped by cell, so that it evaluates at cells: nine passes; cell 2
/// snaps on the first and stops, cell 3 stops on pass 4.
#[test]
fn relax_evaluates_one_document_per_pass() {
    let (one, two) = one_and_two_documents("box_relax_last", "last", "relax_one_document", |c| {
        c["schedule"]["method"]["relax"]["group"] = json!(["cell"]);
    });
    for at_cells in [true, false] {
        let (o1, n1) = counted_solve(&one, at_cells);
        let (o2, n2) = counted_solve(&two, at_cells);
        same_outcome(&o1, &o2);
        assert!(o1.ok);
        assert_eq!(o1.iterations, 9);
        assert_eq!(o1.last_pass.len(), 1);
        // [whole-domain frozen observeds alone, whole-domain both, at cells
        // both, at cells frozen alone, at cells residual alone]. At cells:
        // the bounds' evaluation at the warm start, which serves pass 1, and
        // pass 1's snap re-evaluation at cell 2 alone, then one
        // evaluation of the frozen residual document per pass at cells where
        // the two documents take two; the last-pass values come from the
        // passes (one block per cell). Over the whole domain: the same two,
        // one per pass from pass 2, and the last-pass values at the iterate
        // the blocks' last passes started from (three blocks, no cells), each
        // also giving G, which the two documents evaluate apart.
        let want = if at_cells {
            ([0, 1, 8, 1, 0], [1, 0, 0, 9, 8])
        } else {
            ([0, 11, 0, 0, 0], [11, 0, 0, 0, 0])
        };
        assert_eq!((n1, n2), want, "at cells {at_cells}");
    }
}

#[test]
fn relax_recovers_from_combined_residual_faults() {
    let (reference, dofs) =
        run_variant("box_relax_last", "last", "relax_fault_reference", |_, _| {}).unwrap();
    for (name, grouped, index, recover) in [
        ("bounds", false, json!("class"), true),
        (
            "cell_pass",
            true,
            json!({"op": "ifelse", "args": [
                {"op": ">=", "args": [{"op": "index", "args": ["E", "i"]}, 1.0]}, "class", 1
            ]}),
            true,
        ),
        (
            "snap",
            true,
            json!({"op": "ifelse", "args": [
                {"op": "and", "args": [{"op": "==", "args": [{"op": "index", "args": ["T", "i"]}, 1.0]},
                    {"op": "==", "args": [{"op": "index", "args": ["E", "i"]}, 0.0]}]}, "class", 1
            ]}),
            false,
        ),
    ] {
        let config = variant_config(
            "box_relax_last",
            "last",
            &format!("relax_fault_{name}"),
            |m, c| {
                m["index_sets"]["class"] = json!({"kind": "interval", "size": 2});
                let salt = &mut m["models"]["Salt"];
                salt["variables"]["class"] = json!({"type": "parameter", "default": 2.0});
                salt["variables"]["table"] =
                    json!({"type": "parameter", "shape": ["class"], "default": [0.0, 0.0]});
                let eq = salt["equations"]
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|eq| eq["lhs"]["op"] == "faq")
                    .unwrap();
                let expr = eq["lhs"]["expr"].take();
                eq["lhs"]["expr"] = json!({"op": "+", "args": [expr,
                    {"op": "index", "args": ["table", {"op": "floor", "args": [index]}]}
                ]});
                let method = &mut c["schedule"]["method"];
                if grouped {
                    method["relax"]["group"] = json!(["cell"]);
                }
                if recover {
                    method["recover"] = json!([{"scale_param": "Salt.class", "by": 0.5, "max": 1}]);
                }
            },
        );
        let lp = plan_config(&config, &config.with_file_name("plan"));
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        assert_eq!(
            spec.schedule.solves[0].info.relax_cells.is_some(),
            grouped,
            "{name}"
        );
        let mut p = spec.problem.p.clone();
        let class = spec
            .problem
            .param_names
            .iter()
            .position(|n| n == "Salt.class")
            .unwrap();
        // The plan validates its documents at their defaults. Supply the
        // out-of-range class for the solve itself.
        p[class] = 4.0;
        let run = spec
            .forward_with_history(&spec.u0(), &p)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let TapeRecord::Solve {
            recover: actions, ..
        } = solve_record(&run.tape)
        else {
            unreachable!()
        };
        assert_eq!(
            actions.as_slice(),
            if recover { &["scale_param"] } else { &[][..] },
            "{name}"
        );
        for field in ["Salt.E", "Salt.W"] {
            assert_eq!(
                at_end(&run, &dofs, field),
                at_end(&reference, &dofs, field),
                "{name}: {field}"
            );
        }
    }
}

/// `section_blocks`' solution (spec/toy-problems.md §1.9 in each of three
/// sections of each of two cells): `w[cell, sec]`, then `s[cell, sec,
/// salt]`, column-major.
fn section_blocks_solution() -> (Vec<f64>, Vec<f64>) {
    let t1 = [[2.0, 3.0, 0.4, 0.2], [0.5, 4.0, 1.5, 5.0]];
    let t2 = [[1.0, 1.0, 1.0, 0.3], [1.0, 2.0, 0.5, 1.0]];
    let (mut w, mut s) = (vec![0.0; 8], vec![0.0; 16]);
    for q in 0..4 {
        for c in 0..2 {
            let (a, b) = (t1[c][q], t2[c][q]);
            if a > b {
                w[c + 2 * q] = b;
                s[c + 2 * q] = a - b;
            } else {
                w[c + 2 * q] = (a + b) / 2.0;
            }
        }
    }
    (w, s)
}

/// D256: the planner's blocks are one per cell and section (the cell axes go
/// on with `sec`, along which nothing couples), and every case reaches the
/// solution.
#[test]
fn section_blocks() {
    let (w, s) = section_blocks_solution();
    for case in ["newton_block", "newton_global", "ptc_block"] {
        let (run, lp) = run_case("section_blocks", case);
        assert!(close(&at_end(&run, &lp, "Phase.w"), &w, 1e-10), "{case}");
        assert!(close(&at_end(&run, &lp, "Phase.s"), &s, 1e-10), "{case}");
        let spec = spec_of(
            "section_blocks",
            case,
            &format!("section_blocks_{case}"),
            |_| {},
        );
        let info = &spec.schedule.solves[0].info;
        assert_eq!(info.blocks.as_ref().map(Vec::len), Some(8), "{case}");
        assert!(info.blocks.as_ref().unwrap().iter().all(|b| b.len() == 3));
        let bc = info.block_cells.as_ref().expect("the blocks' cells");
        assert_eq!(&bc.sets[..], &["cell".to_string(), "sec".to_string()]);
        // The documents are evaluated at the blocks' cells only where the
        // node converges per block.
        assert_eq!(bc.evaluable, case != "newton_global", "{case}");
    }
}

/// D256: under `step_scope: "block"` a block's iterates do not depend on the
/// other blocks: changing another section's totals leaves the bits of
/// section (1, 1) unchanged, and evaluating the documents at the cells of
/// the blocks still iterating gives the bits of whole-domain evaluation.
#[test]
fn section_blocks_converge_on_their_own() {
    for (case, chord) in [
        ("newton_block", false),
        ("newton_block", true),
        ("ptc_block", false),
    ] {
        let run = |name: &str, t1: f64| {
            let config = variant_config("section_blocks", case, name, |model, c| {
                if chord {
                    c["schedule"]["method"]["newton"]["chord"] = json!(true);
                }
                if t1 != 0.0 {
                    // T1[2, 4]
                    model["models"]["Phase"]["variables"]["T1"]["default"][1][3] = json!(t1);
                }
            });
            let lp = plan_config(&config, &config.with_file_name("plan"));
            let spec =
                RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
            let s = &spec.schedule.solves[0];
            let p = spec.problem.p.clone();
            let u0 = spec.u0();
            let r = Residual {
                ops: &s.ops,
                dofs: &s.info.dofs,
                u: &u0,
                t: 0.0,
                team: None,
            };
            let cells = run_solve(
                &r, &s.info, &p, &s.pnames, &s.method, &s.initial, &s.initial, "x",
            )
            .unwrap();
            let mut whole_info = s.info.clone();
            whole_info.block_cells.as_mut().unwrap().evaluable = false;
            let whole = run_solve(
                &r,
                &whole_info,
                &p,
                &s.pnames,
                &s.method,
                &s.initial,
                &s.initial,
                "x",
            )
            .unwrap();
            let bits = |z: &[f64]| z.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&cells.z), bits(&whole.z), "{case}");
            assert_eq!(cells.iterations, whole.iterations, "{case}");
            assert!(cells.ok, "{case}");
            if t1 == 0.0 {
                let (w, solids) = section_blocks_solution();
                let want: Vec<f64> = s
                    .info
                    .names
                    .iter()
                    .zip(s.info.elems())
                    .map(|(name, e)| if name == "Phase.w" { w[e] } else { solids[e] })
                    .collect();
                assert!(close(&cells.z, &want, 1e-10), "{case} chord={chord}");
            }
            (cells.z, s.info.blocks.clone().expect("blocks"))
        };
        let (a, blocks) = run(&format!("section_blocks_own_{case}_{chord}_a"), 0.0);
        let (b, _) = run(&format!("section_blocks_own_{case}_{chord}_b"), 9.0);
        // The blocks in column-major order of their cells: the first is
        // cell 1, section 1, the last cell 2, section 4.
        assert_eq!(blocks.len(), 8);
        for &i in &blocks[0] {
            assert_eq!(a[i].to_bits(), b[i].to_bits(), "{case}: position {i}");
        }
        assert!(
            blocks[7].iter().any(|&i| a[i].to_bits() != b[i].to_bits()),
            "{case}"
        );
    }
}

#[test]
fn block_probe_is_not_a_group_evaluation() {
    let config = variant_config("section_blocks", "newton_block", "block_probe", |_, _| {});
    let dir = config.with_file_name("plan");
    plan(&config, &Options::default(), &AstDiffBands)
        .unwrap()
        .write(&dir)
        .unwrap();
    // Keep the section blocks, but spell the section index equivalently
    // in a form the cell compiler cannot prove is local.
    let path = dir.join("derived/phase.residual.esm");
    let doc = std::fs::read_to_string(&path).unwrap();
    let doc = doc.replace(
        r#"["Phase.w","_r1","_r2"]"#,
        r#"["Phase.w","_r1",{"op":"max","args":[1,"_r2"]}]"#,
    );
    std::fs::write(path, doc).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let info = &spec.schedule.solves[0].info;
    assert!(!info.block_cells.as_ref().unwrap().evaluable);
    assert!(lp.passes.whole_in_groups().is_empty());
}

#[test]
fn section_blocks_with_restricted_jacobian() {
    let config = variant_config(
        "section_blocks",
        "newton_block",
        "section_blocks_restricted",
        |model, config| {
            let phase = &mut model["models"]["Phase"];
            phase["variables"]["T1"]["type"] = json!("unknown");
            // Cell 1, section 1 starts at equilibrium after the leaf doubles
            // T1, so Newton can omit that block from its first Jacobian call.
            phase["variables"]["T1"]["default"][0][0] = json!(1.0);
            let total = json!({"op": "index", "args": ["T1", "c", "q"]});
            let mut rate = phase["equations"][0]["lhs"].clone();
            rate["expr"] = total.clone();
            let mut lhs = rate.clone();
            lhs["expr"] = json!({"op": "D", "args": [total], "wrt": "t"});
            phase["equations"]
                .as_array_mut()
                .unwrap()
                .push(json!({"lhs": lhs, "rhs": rate}));
            config["operators"] = json!({
                "phase": {"select": {"variables": ["Phase.w", "Phase.s"]}},
                "totals": {"select": {"terms": ["Phase"]}}
            });
            let solve = config["schedule"].take();
            config["schedule"] = json!({"sequence": [
                {"leaf": "totals", "alg": "ForwardEuler", "dt": "step"},
                solve
            ]});
        },
    );
    let dir = config.with_file_name("plan");
    let lp = plan_config(&config, &dir);
    assert!(dir.join("derived/phase.split_jacobian.esm").is_file());

    let dofs = lp.state_dofs;
    let mut spec =
        RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let info = &spec.schedule.solves[0].info;
    let blocks = info.blocks.as_ref().unwrap();
    assert_eq!(blocks.len(), 8);
    assert!(blocks.iter().all(|b| b.len() == 3));
    let cells = info.block_cells.as_ref().unwrap();
    assert_eq!(&*cells.sets, &["cell", "sec"]);
    assert!(cells.evaluable);

    let mut u0 = spec.u0();
    for &dof in &dofs["Phase.T1"] {
        u0[dof] *= 0.5;
    }
    let scoped = spec.forward(&u0, &spec.problem.p).unwrap();
    // Keep per-block Newton enabled and change only the document evaluation.
    spec.schedule.solves[0]
        .info
        .block_cells
        .as_mut()
        .unwrap()
        .evaluable = false;
    let whole = spec.forward(&u0, &spec.problem.p).unwrap();

    let (w, mut s) = section_blocks_solution();
    s[0] = 0.0;
    for (field, expected) in [("Phase.w", w), ("Phase.s", s)] {
        let scoped = at_end(&scoped, &dofs, field);
        let whole = at_end(&whole, &dofs, field);
        assert!(close(&scoped, &expected, 1e-10), "{field}: {scoped:?}");
        assert_eq!(scoped, whole, "{field}");
    }
}

/// A scaled held row can belong to a block already inside the unscaled
/// tolerance. A branch condition can instead tie two diagonal rows together.
#[test]
fn stopped_blocks_require_independent_residuals_and_keep_their_iterate() {
    for (name, initial, target, expected) in [
        ("held", 0.001, json!(0.0009999), [0.001_f64, 1.0]),
        (
            "branch",
            0.0,
            json!({"op": "ifelse", "args": [
                {"op": ">", "args": [{"op": "index", "args": ["w", 2]}, 0.5]}, 2.0, 0.0
            ]}),
            [2.0, 1.0],
        ),
    ] {
        let (run, dofs) = run_variant("section_blocks", "newton_block", name, |model, config| {
            model["models"]["Phase"] = json!({
                "variables": {
                    "w": {"type": "unknown", "shape": ["cell"], "default": initial, "lb": 0.0},
                    "scale": {"type": "parameter", "default": 20000.0}
                },
                "equations": [{
                    "lhs": {"op": "faq", "output_idx": ["c"], "args": [],
                        "ranges": {"c": {"from": "cell"}}, "expr": {"op": "-", "args": [
                            {"op": "index", "args": ["w", "c"]},
                            {"op": "ifelse", "args": [{"op": "==", "args": ["c", 1]}, target, 1.0]}
                        ]}},
                    "rhs": 0.0
                }]
            });
            config["schedule"]["unknowns"] = json!(["Phase.w"]);
            config["schedule"]["method"] = json!({
                "newton": {}, "step_scope": "block", "converged": {"residual": 1e-6},
                "scale": if name == "held" { json!({"Phase.w": "Phase.scale"}) } else { json!({}) }
            });
        })
        .unwrap();
        let w = at_end(&run, &dofs, "Phase.w");
        assert_eq!(w[0].to_bits(), expected[0].to_bits(), "{name}");
        assert!((w[1] - expected[1]).abs() < 1e-6, "{name}: {w:?}");
    }
}

#[test]
fn section_blocks_keep_ungrouped_relax_cells_for_shared_operator() {
    let config = variant_config(
        "section_blocks",
        "newton_block",
        "mixed_relax",
        |model, config| {
            let phase = &mut model["models"]["Phase"];
            phase["variables"]["capacity"] = json!({"type": "unknown"});
            phase["equations"]
                .as_array_mut()
                .unwrap()
                .push(json!({"lhs": "capacity", "rhs": 1.0}));
            let mut newton = config["schedule"].take();
            newton["method"]["scale"] = json!({"Phase.w": "Phase.capacity"});
            let mut relax = newton.clone();
            relax["method"] = json!({"relax": {"capacity": {
                "Phase.w": "Phase.capacity", "Phase.s": "Phase.capacity"
            }}});
            config["schedule"] = json!({"sequence": [newton, relax]});
        },
    );
    let lp = plan_config(&config, &config.with_file_name("plan"));
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    assert_eq!(spec.schedule.solves.len(), 2);
    for solve in &spec.schedule.solves {
        let info = &solve.info;
        let blocks = info.blocks.as_ref().unwrap();
        assert_eq!(blocks.len(), 2);
        assert!(blocks.iter().all(|b| b.len() == 12));
        assert_eq!(&*info.block_cells.as_ref().unwrap().sets, &["cell"]);
    }
}
