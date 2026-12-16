//! Whole-step XLA, milestone M1 (`xla_step`): fixed-step explicit leaves
//! and `sequence` / `strang` nodes of them, lowered to one XLA program,
//! against the schedule interpreter on the same plan built with the same
//! (`xla`) compiler.
//!
//! Each case plans a conformance toy (spec/toy-problems.md) with the Rust
//! planner, its run config naming `"backend": "xla_step"` (run-config §7.5,
//! D202), loads it with `DataOptions::compiler = xla`, and runs it twice:
//! with the backend the plan gives, and on the host for comparison. Plans
//! go to `$CARGO_TARGET_TMPDIR/xla_step_m1`.
//!
//! The timing case is `#[ignore]`d: run it single-threaded on a pinned core,
//! `taskset -c <core> cargo test ... --features xla --test xla_step_m1 -- --ignored --nocapture timing`.
#![cfg(feature = "xla")]

use earthsci_ast::Compiler;
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::restart::RestartSpec;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::xla_step::{
    compile, host_replays, needed_samples, plan_steps, run_host, StepBackend,
};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn work() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("xla_step_m1")
}

#[test]
fn host_compiler_whole_domain_solve_has_no_team() {
    let dir = tempfile::tempdir().unwrap();
    let config = repo().join("tests/conformance/plans/fixtures/toy_phase_joint/per_cell.run.json");
    plan(&config, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir.path()))
        .unwrap();
    for compiler in [Compiler::Native, Compiler::Xla] {
        let data = DataOptions {
            compiler: Some(compiler),
            ..DataOptions::default()
        };
        let lp = load_plan_with::<f64>(dir.path(), &data).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        assert_eq!(
            spec.schedule.solves[0].team.is_some(),
            compiler == Compiler::Native
        );
        let forward = || spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        let serial = forward();
        spec.set_threads(16);
        assert_eq!(forward().outputs, serial.outputs);
    }
}

#[test]
fn host_compiler_restart_requires_the_same_compiler() {
    use earthsci_integrator::restart;

    let dir = tempfile::tempdir().unwrap();
    let options = Options {
        time: Some(json!({"start": 0.0, "end": 0.2})),
        ..Options::default()
    };
    let config = json!({
        "esm_integrator": earthsci_integrator::SPEC_VERSION,
        "model": repo().join("tests/conformance/toys/forced_decay.esm"),
        "operators": operators("forced_decay.esm"),
        "schedule": {"leaf": "decay", "alg": "ForwardEuler", "dt": 0.1},
        "step": {"dt": 0.1},
        "restart": {"path": "restart", "from": "latest"},
    });
    let config_path = dir.path().join("case.run.json");
    std::fs::write(&config_path, config.to_string()).unwrap();
    let plan_dir = dir.path().join("plan");
    plan(&config_path, &options, &AstDiffBands)
        .and_then(|p| p.write(&plan_dir))
        .unwrap();
    let run = |compiler| {
        let data = DataOptions {
            compiler,
            ..DataOptions::default()
        };
        let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        spec.forward(&spec.u0(), &spec.problem.p)
    };
    let restarts = dir.path().join("restart");
    run(Some(Compiler::Xla)).unwrap();
    let path = restarts.join(restart::file_name(2));
    assert_eq!(
        restart::read::<f64>(&path).unwrap().compiler.as_deref(),
        Some("xla")
    );
    let err = run(None).unwrap_err().to_string();
    assert!(
        err.contains("written with compiler xla, this run uses native"),
        "{err}"
    );
    assert_eq!(run(Some(Compiler::Xla)).unwrap().outputs[0].0, 0.2);

    std::fs::remove_dir_all(&restarts).unwrap();
    run(None).unwrap();
    let mut legacy = restart::read::<f64>(&path).unwrap();
    legacy.compiler = None;
    restart::write(&restarts, &legacy).unwrap();
    assert_eq!(run(None).unwrap().outputs[0].0, 0.2);
    let err = run(Some(Compiler::Xla)).unwrap_err().to_string();
    assert!(
        err.contains("written with compiler native, this run uses xla"),
        "{err}"
    );
}

/// The toys, copied once, and a scaled advection_reaction with `n` cells.
fn toys() -> PathBuf {
    static ONCE: Mutex<bool> = Mutex::new(false);
    let dir = work().join("toys");
    let mut done = ONCE.lock().unwrap();
    if !*done {
        std::fs::create_dir_all(&dir).unwrap();
        for e in std::fs::read_dir(repo().join("tests/conformance/toys")).unwrap() {
            let e = e.unwrap();
            if e.file_type().unwrap().is_file() {
                std::fs::copy(e.path(), dir.join(e.file_name())).unwrap();
            }
        }
        *done = true;
    }
    dir
}

/// `advection_reaction` (§1.5) with `n` cells instead of 64: the size, the
/// periodic boundary's index, the cell width and the initial wave's
/// wavenumber scaled together.
fn scaled_advection(n: usize) -> String {
    let name = format!("advection_reaction_{n}.esm");
    let path = toys().join(&name);
    if !path.exists() {
        let src = std::fs::read_to_string(toys().join("advection_reaction.esm")).unwrap();
        let s = src
            .replace("\"size\": 64", &format!("\"size\": {n}"))
            .replace("[[2, 64]]", &format!("[[2, {n}]]"))
            .replace("\"i\": [2, 64]", &format!("\"i\": [2, {n}]"))
            .replace("\"Reaction.A\", 64]", &format!("\"Reaction.A\", {n}]"))
            .replace(
                "\"default\": 0.015625",
                &format!("\"default\": {}", 1.0 / n as f64),
            )
            .replace(
                "0.09817477042468103",
                &format!("{}", 2.0 * std::f64::consts::PI / n as f64),
            );
        assert_ne!(s, src);
        std::fs::write(&path, s).unwrap();
    }
    name
}

/// Plans `schedule` on the toy `model` over `tspan` with macro step
/// `macro_dt` and `"backend": "xla_step"`, and loads it with the `xla`
/// compiler (or `compiler`). The spec's backend is the plan's.
fn load(
    id: &str,
    model: &str,
    schedule: Value,
    macro_dt: f64,
    tspan: (f64, f64),
    saveat: Option<&[f64]>,
    compiler: Compiler,
) -> Result<RunSpec<f64>, String> {
    let spec = load_with(
        id,
        model,
        schedule,
        macro_dt,
        tspan,
        saveat,
        compiler,
        Some("xla_step"),
    )?;
    assert_eq!(
        spec.backend,
        StepBackend::XlaStep,
        "{id}: the run config's backend"
    );
    Ok(spec)
}

/// [`load`] with the run config's `backend` given (or omitted, `None`).
#[allow(clippy::too_many_arguments)]
fn load_with(
    id: &str,
    model: &str,
    schedule: Value,
    macro_dt: f64,
    tspan: (f64, f64),
    saveat: Option<&[f64]>,
    compiler: Compiler,
    backend: Option<&str>,
) -> Result<RunSpec<f64>, String> {
    toys();
    let cases = work().join("cases");
    std::fs::create_dir_all(&cases).unwrap();
    let mut rc = json!({
        "esm_integrator": earthsci_integrator::SPEC_VERSION,
        "model": format!("../toys/{model}"),
        "schedule": schedule,
        "step": {"dt": macro_dt},
        "operators": operators(model),
    });
    if let Some(b) = backend {
        rc["backend"] = json!(b);
    }
    let rc_path = cases.join(format!("{id}.run.json"));
    std::fs::write(&rc_path, serde_json::to_vec_pretty(&rc).unwrap()).unwrap();
    let plan_dir = work().join("plans").join(id);
    let _ = std::fs::remove_dir_all(&plan_dir);
    let options = Options {
        time: Some(json!({"start": tspan.0, "end": tspan.1})),
        ..Options::default()
    };
    plan(&rc_path, &options, &AstDiffBands)
        .and_then(|p| p.write(&plan_dir))
        .map_err(|e| format!("planning {id}: {e}"))?;
    let data = DataOptions {
        compiler: Some(compiler),
        ..Default::default()
    };
    let lp = load_plan_with::<f64>(&plan_dir, &data).map_err(|e| e.to_string())?;
    RunSpec::<f64>::with_problem_and_tstops(
        lp.problem,
        &lp.run_config,
        tspan,
        saveat,
        lp.timeline.refresh_times(),
    )
    .map_err(|e| e.to_string())
}

/// The toys' operators, as the M2 cases select them.
fn operators(model: &str) -> Value {
    if model.starts_with("forced_decay") {
        json!({"decay": {"select": {"components": "Decay"}}})
    } else if model.starts_with("van_der_pol") {
        json!({"oscillator": {"select": {"components": "Oscillator"}}})
    } else if model.starts_with("advection_reaction") {
        json!({"transport": {"select": {"components": "Transport"}},
               "reaction": {"select": {"components": "Reaction"}}})
    } else {
        panic!("no operators for {model}")
    }
}

/// Runs `spec` with `backend`: `XlaStep` is the backend its run config
/// gave ([`load`]); `Host` overrides it for this run only, the comparison.
fn run(
    spec: &mut RunSpec<f64>,
    backend: StepBackend,
    p: &[f64],
) -> Result<ForwardRun<f64>, String> {
    let planned = spec.backend;
    if backend == StepBackend::XlaStep {
        assert_eq!(planned, StepBackend::XlaStep, "the run config's backend");
    }
    spec.backend = backend;
    let u0 = spec.u0();
    let out = spec.forward(&u0, p).map_err(|e| e.to_string());
    spec.backend = planned;
    out
}

/// The largest difference between two runs' outputs, in units in the last
/// place, and whether they are bitwise equal.
fn compare(a: &ForwardRun<f64>, b: &ForwardRun<f64>) -> (u64, bool) {
    assert_eq!(a.outputs.len(), b.outputs.len(), "output count");
    let mut ulps = 0u64;
    let mut bitwise = true;
    for ((ta, ua), (tb, ub)) in a.outputs.iter().zip(&b.outputs) {
        assert_eq!(ta.to_bits(), tb.to_bits(), "output times");
        for (x, y) in ua.iter().zip(ub) {
            if x.to_bits() != y.to_bits() {
                bitwise = false;
                let d = (x.to_bits() as i64 - y.to_bits() as i64).unsigned_abs();
                ulps = ulps.max(d);
            }
        }
    }
    (ulps, bitwise)
}

/// Whether XLA:CPU is kept off FMA3 (`XLA_FLAGS=--xla_cpu_max_isa=AVX`
/// or lower), so that it does not contract `y + c·k` into a fused
/// multiply-add (the lib test `fma_probe`). Then xla_step is bitwise the
/// host's; otherwise within [`REL_BOUND`].
fn strict() -> bool {
    std::env::var("XLA_FLAGS").is_ok_and(|f| {
        f.split_whitespace()
            .any(|a| a == "--xla_cpu_max_isa=AVX" || a.starts_with("--xla_cpu_max_isa=SSE"))
    })
}

/// With fused multiply-adds, the largest `|a − b| / max(|a|, |b|, 1)`
/// between host and xla_step outputs these cases allow.
const REL_BOUND: f64 = 1e-11;

fn rel_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1.0))
        .fold(0.0, f64::max)
}

/// Host and xla_step on one spec: equal statistics, and outputs bitwise
/// equal under [`strict`] (the kernel reproduces the host's arithmetic
/// order) or within [`REL_BOUND`].
fn check_case(id: &str, mut spec: RunSpec<f64>) {
    let p = spec.problem.p.clone();
    let host = run(&mut spec, StepBackend::Host, &p).unwrap();
    let t = Instant::now();
    let replays = host_replays();
    let xla = run(&mut spec, StepBackend::XlaStep, &p).unwrap();
    let secs = t.elapsed().as_secs_f64();
    assert_eq!(
        host_replays(),
        replays,
        "{id}: a call was replayed on the host"
    );
    let (ulps, bitwise) = compare(&host, &xla);
    let rel = host
        .outputs
        .iter()
        .zip(&xla.outputs)
        .map(|(a, b)| rel_diff(&a.1, &b.1))
        .fold(0.0, f64::max);
    eprintln!(
        "{id}: {} outputs, {} steps, {} rhs calls; bitwise {bitwise} (max {ulps} ulp, rel {rel:.1e}); xla_step {secs:.2} s with compile",
        host.outputs.len(),
        host.accepted,
        host.rhs_calls
    );
    assert_eq!(host.accepted, xla.accepted, "{id}: accepted steps");
    assert_eq!(host.rejected, xla.rejected, "{id}: rejected steps");
    assert_eq!(host.rhs_calls, xla.rhs_calls, "{id}: rhs calls");
    if strict() {
        assert!(
            bitwise,
            "{id}: xla_step differs from the host by up to {ulps} ulp"
        );
    } else {
        assert!(
            rel <= REL_BOUND,
            "{id}: xla_step differs from the host by {rel:e}"
        );
    }
    // The kernel on the host takes the same steps.
    let plan = plan_steps(&spec).unwrap();
    let mut u = spec.u0();
    run_host(&spec, &plan, &plan.steps, &mut u, &p).unwrap();
    let last = &host.outputs.last().unwrap().1;
    assert!(
        u.iter().zip(last).all(|(a, b)| a.to_bits() == b.to_bits()),
        "{id}: the host kernel differs from the schedule interpreter"
    );
}

const EXPLICIT: &[&str] = &[
    "ForwardEuler",
    "Heun",
    "SSPRK33",
    "SSPRK43",
    "RK4",
    "Tsit5",
    "BS3",
    "SSPRK104",
    "WRF_RK3",
];

/// Every explicit method on forced_decay (the M2 conformance cases' dt 0.1
/// in one macro step of 2), and on a grid with interior output times and a
/// dt that does not divide the macro step (stop steps, and the
/// first-same-as-last value carried across output times).
#[test]
fn explicit_methods_on_forced_decay() {
    for alg in EXPLICIT {
        let leaf = |dt: f64| json!({"leaf": "decay", "alg": alg, "dt": dt, "control": {"dt_scope": "global"}});
        let id = format!("forced_decay.{alg}.fixed");
        let spec = load(
            &id,
            "forced_decay.esm",
            leaf(0.1),
            2.0,
            (0.0, 2.0),
            None,
            Compiler::Xla,
        )
        .unwrap();
        check_case(&id, spec);
        let id = format!("forced_decay.{alg}.stops");
        let saveat = [0.25, 0.55, 1.0, 1.3, 2.0];
        let spec = load(
            &id,
            "forced_decay.esm",
            leaf(0.07),
            0.5,
            (0.0, 2.0),
            Some(&saveat),
            Compiler::Xla,
        )
        .unwrap();
        check_case(&id, spec);
    }
}

/// The M2 van_der_pol nonstiff fixed cases, and the other explicit methods.
#[test]
fn explicit_methods_on_van_der_pol() {
    for alg in EXPLICIT {
        let id = format!("van_der_pol.{alg}.fixed");
        let leaf = json!({"leaf": "oscillator", "alg": alg, "dt": 0.01, "control": {"dt_scope": "global"}});
        let spec = load(
            &id,
            "van_der_pol_nonstiff.esm",
            leaf,
            6.3,
            (0.0, 6.3),
            Some(&[1.0, 3.0, 6.3]),
            Compiler::Xla,
        )
        .unwrap();
        check_case(&id, spec);
    }
}

fn transport(alg: &str, dt: Value) -> Value {
    json!({"leaf": "transport", "alg": alg, "dt": dt, "control": {"dt_scope": "global"}})
}

fn reaction(alg: &str, dt: Value) -> Value {
    json!({"leaf": "reaction", "alg": alg, "dt": dt, "control": {"dt_scope": "global"}})
}

/// `sequence` and `strang` of explicit leaves on advection_reaction: two
/// leaves over different DOFs (transport advances A only), a "step" leaf
/// and fixed sub-steps that do not divide the half step.
#[test]
fn sequence_and_strang() {
    let cases = [
        (
            "advection_reaction.sequence",
            json!({"sequence": [transport("SSPRK33", json!(0.004)), reaction("Tsit5", json!(0.003))]}),
        ),
        (
            "advection_reaction.strang",
            json!({"strang": [transport("SSPRK43", json!(0.003)), reaction("RK4", json!(0.004))]}),
        ),
        (
            "advection_reaction.strang_step",
            json!({"strang": [transport("WRF_RK3", json!("step")), reaction("Heun", json!(0.002))]}),
        ),
    ];
    for (id, sched) in cases {
        let spec = load(
            id,
            "advection_reaction.esm",
            sched,
            0.01,
            (0.0, 0.2),
            Some(&[0.05, 0.2]),
            Compiler::Xla,
        )
        .unwrap();
        check_case(id, spec);
    }
}

/// One program, called with K = 1 step at a time and with every step in
/// one call: the same state, bitwise, and no new compile (K is an input).
#[test]
fn k_independence() {
    let sched =
        json!({"strang": [transport("SSPRK33", json!(0.004)), reaction("Tsit5", json!(0.003))]});
    let spec = load(
        "k_independence",
        "advection_reaction.esm",
        sched,
        0.01,
        (0.0, 0.1),
        None,
        Compiler::Xla,
    )
    .unwrap();
    let p = spec.problem.p.clone();
    let nsteps = plan_steps(&spec).unwrap().steps.len();
    let (plan, prog) = compile(&spec, p.len(), Some(nsteps)).unwrap();
    let steps = &plan.steps;
    assert!(
        steps.len() <= prog.kmax(),
        "{} steps, K_max {}",
        steps.len(),
        prog.kmax()
    );
    let pb = prog.params(&p).unwrap();
    let u0 = spec.u0();
    // Every step in one call.
    let (all, fault) = prog.call(&prog.upload(&u0).unwrap(), &pb, steps).unwrap();
    assert_eq!(fault, None);
    let all = prog.download(&all).unwrap();
    // One step per call, the state never leaving the device.
    let mut buf = prog.upload(&u0).unwrap();
    for st in steps.iter() {
        let (b, fault) = prog.call(&buf, &pb, std::slice::from_ref(st)).unwrap();
        assert_eq!(fault, None);
        buf = b;
    }
    let one = prog.download(&buf).unwrap();
    // Uneven chunks.
    let mut buf = prog.upload(&u0).unwrap();
    for chunk in steps.chunks(7) {
        buf = prog.call(&buf, &pb, chunk).unwrap().0;
    }
    let seven = prog.download(&buf).unwrap();
    let mut host = u0.clone();
    run_host(&spec, &plan, steps, &mut host, &p).unwrap();
    for (name, v) in [("K=1", &one), ("K=7", &seven), ("host kernel", &host)] {
        if name == "host kernel" && !strict() {
            assert!(
                rel_diff(v, &all) <= REL_BOUND,
                "host kernel: {:e}",
                rel_diff(v, &all)
            );
            continue;
        }
        assert!(
            v.iter().zip(&all).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name} differs from K={}",
            steps.len()
        );
    }
    eprintln!(
        "k_independence: {} steps, K = 1, 7 and {} on one program compiled once in {:.2} s",
        steps.len(),
        steps.len(),
        prog.compile_secs
    );
}

/// A run whose state stops being finite fails as the host's does: the
/// program raises its fault, the driver replays the call on the host, and
/// the error is the schedule interpreter's, word for word. Injected two
/// ways: a NaN parameter (the first step), and an unstable step size that
/// overflows after many steps (a fault deep inside a call).
#[test]
fn injected_fault() {
    let leaf = json!({"leaf": "decay", "alg": "RK4", "dt": 0.1, "control": {"dt_scope": "global"}});
    let mut spec = load(
        "fault",
        "forced_decay.esm",
        leaf,
        2.0,
        (0.0, 2.0),
        None,
        Compiler::Xla,
    )
    .unwrap();
    let ik = spec
        .problem
        .param_names
        .iter()
        .position(|n| n.ends_with('k'))
        .unwrap();
    let mut p = spec.problem.p.clone();
    p[ik] = f64::NAN;
    let host = run(&mut spec, StepBackend::Host, &p).unwrap_err();
    let before = host_replays();
    let xla = run(&mut spec, StepBackend::XlaStep, &p).unwrap_err();
    assert_eq!(host_replays(), before + 1, "the program raised no fault");
    eprintln!("injected_fault (NaN k): {xla}");
    assert!(host.contains("returned Unstable at 0/root"), "{host}");
    assert_eq!(host, xla);

    let leaf = json!({"leaf": "decay", "alg": "ForwardEuler", "dt": 0.1, "control": {"dt_scope": "global"}});
    let mut spec = load(
        "fault_overflow",
        "forced_decay.esm",
        leaf,
        50.0,
        (0.0, 100.0),
        None,
        Compiler::Xla,
    )
    .unwrap();
    let mut p = spec.problem.p.clone();
    p[ik] = 1.0e4; // |1 − k·dt| = 999: overflows after ~103 steps
    let host = run(&mut spec, StepBackend::Host, &p).unwrap_err();
    let before = host_replays();
    let xla = run(&mut spec, StepBackend::XlaStep, &p).unwrap_err();
    assert_eq!(host_replays(), before + 1, "the program raised no fault");
    eprintln!("injected_fault (overflow): {xla}");
    assert!(host.contains("returned Unstable at 0/root"), "{host}");
    assert_eq!(host, xla);
}

/// What M1 does not lower is refused before anything runs, naming the
/// construct.
#[test]
fn refusals() {
    let cases: [(&str, &str, Value, Compiler, &str); 4] = [
        (
            "refuse.adaptive",
            "forced_decay.esm",
            json!({"leaf": "decay", "alg": "Tsit5", "control": {"reltol": 1e-6, "abstol": 1e-8, "dt_scope": "global"}}),
            Compiler::Xla,
            "leaf root: an adaptive step",
        ),
        (
            "refuse.implicit",
            "forced_decay.esm",
            json!({"leaf": "decay", "alg": "BackwardEuler", "jacobian": "symbolic", "linsolve": "dense_lu", "dt": 0.1, "control": {"dt_scope": "global"}}),
            Compiler::Xla,
            "leaf root: its method BackwardEuler, which is not explicit",
        ),
        (
            "refuse.subcycle",
            "advection_reaction.esm",
            json!({"sequence": [{"subcycle": transport("SSPRK33", json!("step")), "n": 4}, reaction("RK4", json!(0.002))]}),
            Compiler::Xla,
            "subcycle",
        ),
        (
            "refuse.native",
            "forced_decay.esm",
            json!({"leaf": "decay", "alg": "RK4", "dt": 0.1, "control": {"dt_scope": "global"}}),
            Compiler::Native,
            "not built by the xla compiler",
        ),
    ];
    for (id, model, sched, compiler, want) in cases {
        let mut spec = load(id, model, sched, 0.1, (0.0, 0.2), None, compiler).unwrap();
        let p = spec.problem.p.clone();
        let e = run(&mut spec, StepBackend::XlaStep, &p).unwrap_err();
        eprintln!("{id}: {e}");
        assert!(
            e.contains("the xla_step backend does not lower"),
            "{id}: {e}"
        );
        assert!(e.contains(want), "{id}: {e}");
    }
    // A history run is refused too.
    let leaf = json!({"leaf": "decay", "alg": "RK4", "dt": 0.1, "control": {"dt_scope": "global"}});
    let spec = load(
        "refuse.history",
        "forced_decay.esm",
        leaf,
        0.1,
        (0.0, 0.2),
        None,
        Compiler::Xla,
    )
    .unwrap();
    let u0 = spec.u0();
    let p = spec.problem.p.clone();
    let e = spec.forward_with_history(&u0, &p).unwrap_err().to_string();
    assert!(e.contains("forward only"), "{e}");
    // So is a forward run from a checkpoint (here one of a host run of the
    // same spec): the program starts only at t0.
    let mut spec = spec;
    spec.backend = StepBackend::Host;
    let h = spec.forward_with_history(&u0, &p).unwrap();
    spec.backend = StepBackend::XlaStep;
    let cp = h.checkpoint(1).unwrap().into_owned();
    let e = spec.forward_from(&cp).unwrap_err().to_string();
    assert!(e.contains("starts only at t0"), "{e}");
    // And restart files (D198), before any is written.
    let dir = work().join("refuse.restart");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    spec.restart = Some(RestartSpec {
        path: dir.clone(),
        times: vec![0.1, 0.2],
        from: None,
        plan_sha256: None,
    });
    let e = spec.forward(&u0, &p).unwrap_err().to_string();
    assert!(e.contains("restart files"), "{e}");
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        0,
        "a restart file was written"
    );
}

/// The run config's `backend` (run-config §7.5, D202) reaches the plan and
/// the spec: omitted, it is not in the plan and the spec steps on the host;
/// given, the plan copies it; an unknown value is refused by the schema.
#[test]
fn backend_key_reaches_the_plan_and_the_spec() {
    let leaf = json!({"leaf": "decay", "alg": "RK4", "dt": 0.1, "control": {"dt_scope": "global"}});
    for (id, backend, want) in [
        ("backend.omitted", None, StepBackend::Host),
        ("backend.host", Some("host"), StepBackend::Host),
        ("backend.xla_step", Some("xla_step"), StepBackend::XlaStep),
    ] {
        let spec = load_with(
            id,
            "forced_decay.esm",
            leaf.clone(),
            0.1,
            (0.0, 0.2),
            None,
            Compiler::Xla,
            backend,
        )
        .unwrap();
        assert_eq!(spec.backend, want, "{id}");
        let plan: Value = serde_json::from_slice(
            &std::fs::read(work().join("plans").join(id).join("plan.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            plan.get("backend").and_then(Value::as_str),
            backend,
            "{id}: plan.json"
        );
    }
    let Err(e) = load_with(
        "backend.unknown",
        "forced_decay.esm",
        leaf,
        0.1,
        (0.0, 0.2),
        None,
        Compiler::Xla,
        Some("gpu"),
    ) else {
        panic!("backend \"gpu\" was not refused");
    };
    assert!(e.contains("run_config_invalid"), "{e}");
}

/// Host against xla_step on a scaled advection_reaction (`ESI_M1_CELLS`
/// cells, default 4096; `2·cells` DOFs), a strang of SSPRK33 transport and
/// RK4 reaction. Prints compile time and per-step times.
#[test]
#[ignore]
fn timing() {
    let n: usize = std::env::var("ESI_M1_CELLS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let model = scaled_advection(n);
    // CFL v·dt/dx ≤ 0.5 and k1·dt ≤ 0.1.
    let dx = 1.0 / n as f64;
    let dt_t = (0.5 * dx).min(0.002);
    let sched =
        json!({"strang": [transport("SSPRK33", json!(dt_t)), reaction("RK4", json!(0.002))]});
    let tend: f64 = std::env::var("ESI_M1_TEND")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.05);
    let mut spec = load(
        &format!("timing_{n}"),
        &model,
        sched,
        0.01,
        (0.0, tend),
        None,
        Compiler::Xla,
    )
    .unwrap();
    let p = spec.problem.p.clone();
    // Warm the host's programs, then time.
    let reps = 3;
    let mut host_best = f64::INFINITY;
    let mut host = None;
    for _ in 0..reps {
        let t = Instant::now();
        host = Some(run(&mut spec, StepBackend::Host, &p).unwrap());
        host_best = host_best.min(t.elapsed().as_secs_f64());
    }
    let host = host.unwrap();
    let t = Instant::now();
    let (plan, prog) = compile(&spec, p.len(), None).unwrap();
    let need = needed_samples(&spec, &plan);
    let build = t.elapsed().as_secs_f64();
    let pb = prog.params(&p).unwrap();
    let u0 = spec.u0();
    let mut xla_best = f64::INFINITY;
    let mut last = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        let mut buf = prog.upload(&u0).unwrap();
        let mut done = 0;
        for (s, _) in plan.samples.iter().zip(&need).filter(|x| *x.1) {
            while done < s.after {
                let end = (done + prog.kmax()).min(s.after);
                buf = prog.call(&buf, &pb, &plan.steps[done..end]).unwrap().0;
                done = end;
            }
        }
        last = prog.download(&buf).unwrap();
        xla_best = xla_best.min(t.elapsed().as_secs_f64());
    }
    let hlast = &host.outputs.last().unwrap().1;
    let bitwise = last
        .iter()
        .zip(hlast)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let rel = rel_diff(&last, hlast);
    let steps = plan.steps.len();
    eprintln!(
        "timing: {} DOFs, {steps} leaf steps, {} rhs calls, {} macro steps",
        spec.problem.n,
        host.rhs_calls,
        spec.bounds.len() - 1
    );
    eprintln!(
        "timing: host {host_best:.4} s ({:.2} us/step); xla_step {xla_best:.4} s ({:.2} us/step), {:.2}x; build+compile {build:.2} s (compile_secs {:.2}); bitwise {bitwise}, rel {rel:.1e}",
        host_best / steps as f64 * 1e6,
        xla_best / steps as f64 * 1e6,
        host_best / xla_best,
        prog.compile_secs
    );
    assert!(if strict() { bitwise } else { rel <= REL_BOUND });
}
