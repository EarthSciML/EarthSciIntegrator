//! Tests of the explicit Runge–Kutta leaf, the combinators, the tape and the
//! adjoint beyond what cases.json covers: every explicit method's adjoint,
//! the combinators with explicit leaves, controllers, domain enforcement,
//! return codes, refusals and f32 state.

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::conformance::{check_fd, check_invariant, check_replay, Outcome};
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator::Error;
use serde_json::{json, Value};

const EXPLICIT: [&str; 9] = [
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
const ADAPTIVE: [&str; 5] = ["Heun", "SSPRK43", "RK4", "Tsit5", "BS3"];

fn rc(model: &str, schedule: Value, dt: f64, adjoint: Option<Value>) -> RunConfig {
    let mut v = json!({"esm_integrator": "0.1.0", "model": model, "schedule": schedule, "step": {"dt": dt}});
    if let Some(a) = adjoint {
        v["adjoint"] = a;
    }
    RunConfig::from_value(&v).unwrap()
}

fn spec(rc: &RunConfig, tspan: (f64, f64), saveat: Option<&[f64]>) -> RunSpec<f64> {
    RunSpec::new(rc, tspan, saveat).unwrap()
}

fn assert_pass(o: Outcome, what: &str) {
    match o {
        Outcome::Pass(m) => println!("{what}: {m}"),
        other => panic!("{what}: {other:?}"),
    }
}

fn grad_all(quantity: &str, over: &str) -> Value {
    json!({"functional": {"sum": quantity, "over": over}, "wrt": ["u0", "params:numeric"]})
}

/// Adjoint against finite differences of the frozen tape and bitwise replay,
/// for one run config.
fn check_gradient(rc: &RunConfig, tspan: (f64, f64), saveat: Option<&[f64]>, what: &str) {
    let s = spec(rc, tspan, saveat);
    let u0 = s.u0();
    let p = s.problem.p.clone();
    let fwd = s.forward(&u0, &p).unwrap();
    let g = s.gradient(&fwd, &p).unwrap();
    assert_pass(
        check_fd(&s, &fwd, &g, 1e-6, &[1e-3, 1e-4, 1e-5]),
        &format!("{what} fd"),
    );
    assert_pass(check_replay(&s, &fwd, &u0, &p), &format!("{what} replay"));
}

#[test]
fn every_explicit_method_adjoint_fixed_dt() {
    for alg in EXPLICIT {
        let r = rc(
            "toy:van_der_pol/nonstiff",
            json!({"leaf": "oscillator", "alg": alg, "dt": 0.05}),
            3.0,
            Some(grad_all("y", "final")),
        );
        check_gradient(&r, (0.0, 3.0), None, alg);
        // Non-autonomous: the stage times enter the parameter gradient.
        let r = rc(
            "toy:forced_decay",
            json!({"leaf": "decay", "alg": alg, "dt": 0.1}),
            1.0,
            Some(grad_all("u", "saveat")),
        );
        check_gradient(&r, (0.0, 2.0), Some(&[1.0, 2.0]), alg);
    }
}

#[test]
fn every_adaptive_method_adjoint_and_controller() {
    for alg in ADAPTIVE {
        for ctl in ["PI", "I", "PID"] {
            let r = rc(
                "toy:van_der_pol/nonstiff",
                json!({"leaf": "oscillator", "alg": alg,
                       "control": {"reltol": 1e-6, "abstol": 1e-8, "controller": ctl}}),
                2.0,
                Some(grad_all("z", "final")),
            );
            let s = spec(&r, (0.0, 6.0), None);
            let fwd = s.forward(&s.u0(), &s.problem.p).unwrap();
            // A reference by Tsit5 at a tight tolerance.
            let rr = rc(
                "toy:van_der_pol/nonstiff",
                json!({"leaf": "oscillator", "alg": "Tsit5", "control": {"reltol": 1e-12, "abstol": 1e-14}}),
                6.0,
                None,
            );
            let sr = spec(&rr, (0.0, 6.0), None);
            let refu = sr.forward(&sr.u0(), &sr.problem.p).unwrap();
            let err = fwd
                .final_state()
                .iter()
                .zip(refu.final_state())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            println!(
                "{alg} {ctl}: {} accepted, {} rejected, error {err:e}",
                fwd.accepted, fwd.rejected
            );
            assert!(err < 1e-3, "{alg} {ctl}: error {err}");
            check_gradient(&r, (0.0, 6.0), None, &format!("{alg} {ctl}"));
        }
    }
}

fn advection(schedule: Value, dt: f64, adjoint: Option<Value>) -> RunConfig {
    rc("toy:advection_reaction", schedule, dt, adjoint)
}

#[test]
fn combinators_with_explicit_leaves() {
    let transport = json!({"leaf": "transport", "alg": "SSPRK43", "control": {"reltol": 1e-8, "abstol": 1e-10}});
    let reaction = json!({"leaf": "reaction", "alg": "RK4", "dt": 0.002});
    let schedules = [
        ("sequence", json!({"sequence": [transport, reaction]})),
        ("strang", json!({"strang": [transport, reaction]})),
        (
            "subcycle",
            json!({"sequence": [{"subcycle": {"leaf": "transport", "alg": "SSPRK33", "dt": "step"}, "n": 4},
                                {"leaf": "reaction", "alg": "Heun", "dt": "step"}]}),
        ),
        (
            "nested",
            json!({"strang": [{"subcycle": {"leaf": "transport", "alg": "SSPRK104", "dt": "step"}, "n": 2},
                              {"sequence": [reaction, {"leaf": "reaction", "alg": "WRF_RK3", "dt": 0.003}]}]}),
        ),
    ];
    for (name, sched) in schedules {
        let dt = if name == "sequence" || name == "strang" {
            0.025
        } else {
            0.005
        };
        let r = advection(
            sched,
            dt,
            Some(
                json!({"functional": {"mean": "B", "over": "saveat", "where": {"cell": [3, 40]}},
                        "wrt": ["u0", "params:numeric"]}),
            ),
        );
        let s = spec(&r, (0.0, 0.1), Some(&[0.05, 0.1]));
        let fwd = s.forward(&s.u0(), &s.problem.p).unwrap();
        assert_pass(
            check_invariant(&s, &fwd, 1e-12),
            &format!("{name} invariant"),
        );
        check_gradient(&r, (0.0, 0.1), Some(&[0.05, 0.1]), name);
    }
}

#[test]
fn tape_paths_follow_the_schedule() {
    let r = advection(
        json!({"strang": [{"subcycle": {"leaf": "transport", "alg": "SSPRK33", "dt": "step"}, "n": 2},
                          {"leaf": "reaction", "alg": "Heun", "dt": "step", "id": "chem"}]}),
        0.01,
        None,
    );
    let s = spec(&r, (0.0, 0.02), None);
    let fwd = s.forward_with_history(&s.u0(), &s.problem.p).unwrap();
    let paths = fwd.tape.records.iter().map(|r| r.path().to_string());
    let paths: Vec<String> = paths.collect();
    assert_eq!(
        &paths[..7],
        &[
            "0/root.0.subcycle",
            "0/root.0.subcycle#1",
            "0/root.0",
            "0/chem",
            "0/root.0.subcycle#2",
            "0/root.0.subcycle#3",
            "0/root.0#1"
        ]
    );
    assert_eq!(paths[7], "0");
    assert_eq!(paths[8], "1/root.0.subcycle");
    // Strang halves cover [t, t+Δ/2] and [t+Δ/2, t+Δ]; the middle child [t, t+Δ].
    match &fwd.tape.records[0] {
        TapeRecord::Leaf { t, dt, steps, .. } => {
            assert_eq!((*t, *dt), (0.0, 0.0025));
            assert_eq!(steps, &vec![[0.0, 0.0025]]);
        }
        r => panic!("{r:?}"),
    }
    match &fwd.tape.records[3] {
        TapeRecord::Leaf { t, dt, .. } => assert_eq!((*t, *dt), (0.0, 0.01)),
        r => panic!("{r:?}"),
    }
    match &fwd.tape.records[6] {
        TapeRecord::Subcycle { t, dt, n, .. } => assert_eq!((*t, *dt, *n), (0.005, 0.005, 2)),
        r => panic!("{r:?}"),
    }
}

#[test]
fn splitting_orders_with_explicit_leaves() {
    // Reference: both operators in one leaf, tight tolerance.
    let reference = advection(
        json!({"leaf": ["transport", "reaction"], "alg": "Tsit5", "control": {"reltol": 1e-12, "abstol": 1e-14}}),
        0.2,
        None,
    );
    let sr = spec(&reference, (0.0, 0.2), None);
    let uref = sr
        .forward(&sr.u0(), &sr.problem.p)
        .unwrap()
        .final_state()
        .to_vec();
    let transport =
        json!({"leaf": "transport", "alg": "Tsit5", "control": {"reltol": 1e-12, "abstol": 1e-14}});
    let reaction =
        json!({"leaf": "reaction", "alg": "Tsit5", "control": {"reltol": 1e-12, "abstol": 1e-14}});
    for (name, sched, expected) in [
        ("lie", json!({"sequence": [transport, reaction]}), 1.0),
        ("strang", json!({"strang": [transport, reaction]}), 2.0),
    ] {
        let mut errs = Vec::new();
        for dt in [0.02, 0.01, 0.005] {
            let r = advection(sched.clone(), dt, None);
            let s = spec(&r, (0.0, 0.2), None);
            let u = s
                .forward(&s.u0(), &s.problem.p)
                .unwrap()
                .final_state()
                .to_vec();
            errs.push(
                u.iter()
                    .zip(&uref)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max),
            );
        }
        let order = (errs[0] / errs[2]).log2() / 2.0;
        println!("{name}: errors {errs:?}, order {order}");
        assert!((order - expected).abs() < 0.2, "{name}: order {order}");
    }
}

#[test]
fn fixed_step_unstable_names_the_first_nonfinite_state() {
    // Forward Euler at dt = 1 on Robertson's kinetics (k2 = 3e7) overflows
    // within a few steps; the fixed-step leaf returns Unstable and names
    // the first non-finite state.
    let r = rc(
        "toy:robertson",
        json!({"leaf": "kinetics", "alg": "ForwardEuler", "dt": 1.0}),
        1.0,
        None,
    );
    let s = spec(&r, (0.0, 40.0), None);
    let e = s.forward(&s.u0(), &s.problem.p).unwrap_err();
    assert!(
        matches!(&e, Error::Run(m) if m.contains("returned Unstable")
            && m.contains("first non-finite state y")
            && m.contains("at the step's start")
            && m.contains("of the invocation, from t = ")),
        "{e}"
    );
}

#[test]
fn domain_reject_clip_and_return_codes() {
    // forced_decay crosses zero near t = 1.3; the exact solution is negative at 2.
    let adaptive = |domain: Value| {
        rc(
            "toy:forced_decay",
            json!({"leaf": "decay", "alg": "Tsit5", "control": {"reltol": 1e-6, "abstol": 1e-8}, "domain": domain}),
            2.0,
            Some(grad_all("u", "final")),
        )
    };
    // reject: the leaf cannot pass zero and shrinks to a return code.
    let s = spec(&adaptive(json!({"nonnegative": "all"})), (0.0, 2.0), None);
    let e = s.forward(&s.u0(), &s.problem.p).unwrap_err();
    assert!(
        matches!(&e, Error::Run(m) if m.contains("Unstable") || m.contains("MaxIters")),
        "{e}"
    );
    // fixed dt: DomainViolation.
    let r = rc(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "RK4", "dt": 0.1, "domain": {"nonnegative": ["u"]}}),
        2.0,
        None,
    );
    let s = spec(&r, (0.0, 2.0), None);
    let e = s.forward(&s.u0(), &s.problem.p).unwrap_err();
    assert!(
        matches!(&e, Error::Run(m) if m.contains("DomainViolation")),
        "{e}"
    );
    // clip: the state stays at zero, the masks are on the tape, and the
    // adjoint (masked) agrees with frozen-tape finite differences.
    for alg in ["RK4", "SSPRK43"] {
        let r = rc(
            "toy:forced_decay",
            json!({"leaf": "decay", "alg": alg, "dt": 0.05, "domain": {"nonnegative": "all", "on_violation": "clip"}}),
            0.5,
            Some(grad_all("u", "saveat")),
        );
        let s = spec(&r, (0.0, 2.0), Some(&[1.0, 1.5, 2.0]));
        let fwd = s.forward_with_history(&s.u0(), &s.problem.p).unwrap();
        assert!(fwd.final_state()[0] >= 0.0);
        let clips: usize = fwd
            .tape
            .records
            .iter()
            .map(|r| match r {
                TapeRecord::Leaf { clips, .. } => clips.len(),
                _ => 0,
            })
            .sum();
        assert!(clips > 0, "{alg}: no clips recorded");
        check_gradient(
            &r,
            (0.0, 2.0),
            Some(&[1.0, 1.5, 2.0]),
            &format!("{alg} clip"),
        );
    }
    // MaxIters.
    let r = rc(
        "toy:van_der_pol/nonstiff",
        json!({"leaf": "oscillator", "alg": "Tsit5", "control": {"reltol": 1e-10, "abstol": 1e-12, "maxiters": 5}}),
        6.3,
        None,
    );
    let s = spec(&r, (0.0, 6.3), None);
    let e = s.forward(&s.u0(), &s.problem.p).unwrap_err();
    assert!(matches!(&e, Error::Run(m) if m.contains("MaxIters")), "{e}");
    // dtmin above what the tolerance needs: DtLessThanMin.
    let r = rc(
        "toy:van_der_pol/nonstiff",
        json!({"leaf": "oscillator", "alg": "Heun", "control": {"reltol": 1e-12, "abstol": 1e-14, "dtmin": 0.01}}),
        6.3,
        None,
    );
    let s = spec(&r, (0.0, 6.3), None);
    let e = s.forward(&s.u0(), &s.problem.p).unwrap_err();
    assert!(
        matches!(&e, Error::Run(m) if m.contains("DtLessThanMin")),
        "{e}"
    );
}

#[test]
fn refusals() {
    let build = |sched: Value| {
        let v = json!({"esm_integrator": "0.1.0", "model": "toy:forced_decay", "schedule": sched, "step": {"dt": 1}});
        RunConfig::from_value(&v).and_then(|r| RunSpec::<f64>::new(&r, (0.0, 2.0), None))
    };
    let err = |sched: Value| match build(sched) {
        Err(e) => e,
        Ok(_) => panic!("accepted"),
    };
    assert!(
        matches!(err(json!({"leaf": "decay", "alg": "ForwardEuler"})), Error::Config(m) if m.contains("D52"))
    );
    assert!(matches!(
        err(json!({"leaf": "nope", "alg": "Heun", "dt": 0.1})),
        Error::Config(_)
    ));
    assert!(
        matches!(err(json!({"leaf": "decay", "alg": "auto", "dt": 0.1})), Error::Unimplemented(m) if m.contains("planner"))
    );
    // forced_decay's one scalar state has no cells (spec/partitioning.md
    // §2.1): dt_scope cell is refused.
    assert!(matches!(
        err(json!({"leaf": "decay", "alg": "Tsit5", "control": {"dt_scope": "cell"}})),
        Error::Config(m) if m.contains("dt_scope")
    ));
    assert!(matches!(
        err(json!({"leaf": "decay", "alg": "Tsit5", "theta": 0.5})),
        Error::Config(_)
    ));
    assert!(matches!(
        err(json!({"leaf": "decay", "alg": "Tsit5", "bogus": 1})),
        Error::Config(_)
    ));
    let v = json!({"esm_integrator": "9.9.9", "model": "toy:forced_decay", "schedule": {"leaf": "decay", "alg": "Heun", "dt": 0.1}});
    assert!(RunConfig::from_value(&v).is_err());
    // An operator that lacks a call the adjoint needs is refused at build;
    // every toy operator provides all of them, so a functional over "time"
    // on a schedule of several nodes (which invocations integrate q is not
    // settled, D39) is the remaining refusal here.
    let v = json!({"esm_integrator": "0.1.0", "model": "toy:forced_decay",
                   "schedule": {"sequence": [{"leaf": "decay", "alg": "Heun", "dt": 0.1}]},
                   "step": {"dt": 1}, "adjoint": {"functional": {"sum": "u", "over": "time"}, "wrt": ["u0"]}});
    let r = RunConfig::from_value(&v).unwrap();
    assert!(matches!(
        RunSpec::<f64>::new(&r, (0.0, 2.0), None),
        Err(Error::Unimplemented(_))
    ));
}

#[test]
fn bind_dt_parameters_are_tape_constants() {
    // Bind ω to the leaf's step: the run changes and ω gets no cotangent.
    let r = rc(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "Heun", "dt": 0.1, "bind_dt": {"omega": "leaf"}}),
        1.0,
        Some(grad_all("u", "final")),
    );
    let s = spec(&r, (0.0, 2.0), None);
    let fwd = s.forward(&s.u0(), &s.problem.p).unwrap();
    let g = s.gradient(&fwd, &s.problem.p).unwrap();
    // Bound, so outside wrt: NaN (spec/adjoint.md §6.1).
    assert!(g.p[1].is_nan());
    let plain = rc(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "Heun", "dt": 0.1}),
        1.0,
        None,
    );
    let sp = spec(&plain, (0.0, 2.0), None);
    let fp = sp.forward(&sp.u0(), &sp.problem.p).unwrap();
    assert_ne!(fp.final_state()[0], fwd.final_state()[0]);
    // With ω = h = 0.1 the forcing is sin(0.1 t).
    let mut u = 1.0f64;
    let (h, k) = (0.1f64, 2.0f64);
    for n in 0..20 {
        let t = n as f64 * h;
        let f = |u: f64, t: f64| -k * u + (h * t).sin();
        let k1 = f(u, t);
        let k2 = f(u + h * k1, t + h);
        u = u + (h * 0.5) * k1 + (h * 0.5) * k2;
    }
    assert!(
        (u - fwd.final_state()[0]).abs() < 1e-12,
        "{u} {}",
        fwd.final_state()[0]
    );
}

#[test]
fn f32_state() {
    let r = rc(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "Tsit5", "dt": 0.05}),
        2.0,
        None,
    );
    let s32: RunSpec<f32> = RunSpec::new(&r, (0.0, 2.0), None).unwrap();
    let s64: RunSpec<f64> = RunSpec::new(&r, (0.0, 2.0), None).unwrap();
    let u32 = s32
        .forward(&s32.u0(), &s32.problem.p)
        .unwrap()
        .final_state()[0];
    let u64 = s64
        .forward(&s64.u0(), &s64.problem.p)
        .unwrap()
        .final_state()[0];
    assert!((u32 as f64 - u64).abs() < 1e-5, "{u32} {u64}");
    // Adaptive in f32: the norm is f64, the state f32.
    let r = rc(
        "toy:van_der_pol/nonstiff",
        json!({"leaf": "oscillator", "alg": "BS3", "control": {"reltol": 1e-4, "abstol": 1e-6}}),
        6.3,
        Some(grad_all("y", "final")),
    );
    let s: RunSpec<f32> = RunSpec::new(&r, (0.0, 6.3), None).unwrap();
    let fwd = s.forward(&s.u0(), &s.problem.p).unwrap();
    let g = s.gradient(&fwd, &s.problem.p).unwrap();
    assert!(g.u0.iter().all(|x| x.is_finite()));
}

/// D61: after a step shortened to land on a stop that followed an accepted
/// step, the proposal comes from the shortened size, as in OrdinaryDiffEqCore
/// 4.19.0. OrdinaryDiffEq's Tsit5 on
/// van_der_pol/nonstiff at reltol 1e-8, abstol 1e-10 with tstops at 1 and 3
/// takes 170 accepted and 2 rejected steps with 1035 f evaluations.
#[test]
fn tsit5_step_counts_match_ordinarydiffeq() {
    let r = rc(
        "toy:van_der_pol/nonstiff",
        json!({"leaf": "oscillator", "alg": "Tsit5", "control": {"reltol": 1e-8, "abstol": 1e-10}}),
        6.3,
        None,
    );
    let s = spec(&r, (0.0, 6.3), Some(&[1.0, 3.0, 6.3]));
    let f = s.forward(&s.u0(), &s.problem.p).unwrap();
    assert_eq!((f.accepted, f.rejected, f.rhs_calls), (170, 2, 1035));
    // OrdinaryDiffEq's end state, to roundoff.
    let ode = [1.832135188281472, 1.1618990754779062];
    for (a, b) in f.final_state().iter().zip(ode) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
}

/// D61 when the shortened stop step is the leaf's first attempt of the run:
/// the proposal comes from the unshortened size. OrdinaryDiffEqCore 4.19.0's
/// Tsit5 on van_der_pol/nonstiff (out-of-place problem, reltol 1e-8, abstol
/// 1e-10; the `tools/tableaus` project) takes, with `dt = 0.01` and tstops at
/// 1e-5, 1 and 3, 166 accepted and 5 rejected steps with 1027 f evaluations;
/// with `dt = 0.1` and tstops at 0.002, 1 and 3, 161, 6 and 1003. Its first
/// step lands on the first tstop in both. (OrdinaryDiffEq caps the automatic
/// first step at the first tstop, so these cases give `dt0`.)
#[test]
fn tsit5_step_counts_match_ordinarydiffeq_first_step_on_a_stop() {
    #[allow(clippy::type_complexity)]
    let cases: [(f64, &[f64], (u64, u64, u64), [f64; 2]); 3] = [
        (
            0.1,
            &[0.002, 1.0, 3.0, 6.3],
            (161, 6, 1003),
            [1.832135188412958, 1.161899074957998],
        ),
        (
            0.05,
            &[0.01, 1.0, 3.0, 6.3],
            (162, 4, 997),
            [1.8321351883177492, 1.161899075326617],
        ),
        (
            0.5,
            &[0.02, 1.0, 3.0, 6.3],
            (159, 5, 985),
            [1.832135188369107, 1.161899075127413],
        ),
    ];
    for (dt0, saveat, counts, ode) in cases {
        let r = rc(
            "toy:van_der_pol/nonstiff",
            json!({"leaf": "oscillator", "alg": "Tsit5",
                   "control": {"reltol": 1e-8, "abstol": 1e-10, "dt0": dt0}}),
            6.3,
            None,
        );
        let s = spec(&r, (0.0, 6.3), Some(saveat));
        let f = s.forward_with_history(&s.u0(), &s.problem.p).unwrap();
        // The first attempt is accepted and lands on the first stop.
        match &f.tape.records[0] {
            TapeRecord::Leaf { steps, .. } => assert_eq!(steps[0], [0.0, saveat[0]]),
            r => panic!("{r:?}"),
        }
        assert_eq!((f.accepted, f.rejected, f.rhs_calls), counts, "{saveat:?}");
        for (a, b) in f.final_state().iter().zip(ode) {
            assert!((a - b).abs() < 1e-12, "{saveat:?}: {a} vs {b}");
        }
    }
}

/// spec/methods.md §9: without dt0 the automatic first step is capped at the
/// first stop, as OrdinaryDiffEqCore 4.19.0's `_determine_initdt` caps it.
/// References are OrdinaryDiffEq's Tsit5 with these tstops; the last case's
/// first step (about 0.003) is below its stop, so the cap does not bind. A
/// first stop much closer (1e-4) is not compared: there Tsit5's error estimate
/// is rounding noise, so the counts depend on the order of summation.
#[test]
fn tsit5_automatic_first_step_capped_at_first_stop() {
    #[allow(clippy::type_complexity)]
    let cases: [(&[f64], (u64, u64, u64), [f64; 2]); 2] = [
        (
            &[0.002, 1.0, 3.0, 6.3],
            (165, 3, 1011),
            [1.8321351883562347, 1.1618990751839322],
        ),
        (
            &[0.01, 1.0, 3.0, 6.3],
            (165, 2, 1005),
            [1.832135188414688, 1.1618990749463005],
        ),
    ];
    for (saveat, counts, ode) in cases {
        let r = rc(
            "toy:van_der_pol/nonstiff",
            json!({"leaf": "oscillator", "alg": "Tsit5",
                   "control": {"reltol": 1e-8, "abstol": 1e-10}}),
            6.3,
            None,
        );
        let s = spec(&r, (0.0, 6.3), Some(saveat));
        let f = s.forward(&s.u0(), &s.problem.p).unwrap();
        assert_eq!((f.accepted, f.rejected, f.rhs_calls), counts, "{saveat:?}");
        for (a, b) in f.final_state().iter().zip(ode) {
            assert!((a - b).abs() < 1e-12, "{saveat:?}: {a} vs {b}");
        }
    }
}

/// spec/methods.md §12 with SciMLBase `check_error`: a step at or below dtmin
/// ends the leaf unless the previous attempt was accepted and the step lands
/// on a stop; the first attempt of the run follows no accepted step. Matches
/// OrdinaryDiffEqCore 4.19.0 (DtLessThanMin with the stop at 1e-4; Success
/// with 12 accepted steps with the stop at 0.1001).
#[test]
fn dtmin_and_stop_steps() {
    let r = rc(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "Tsit5",
               "control": {"reltol": 1e-3, "abstol": 1e-6, "dt0": 0.1, "dtmin": 1e-3}}),
        2.0,
        None,
    );
    let s = spec(&r, (0.0, 2.0), Some(&[1e-4, 2.0]));
    let e = s.forward(&s.u0(), &s.problem.p).unwrap_err();
    assert!(
        matches!(&e, Error::Run(m) if m.contains("DtLessThanMin")),
        "{e}"
    );
    let s = spec(&r, (0.0, 2.0), Some(&[0.1001, 2.0]));
    let f = s.forward_with_history(&s.u0(), &s.problem.p).unwrap();
    assert_eq!((f.accepted, f.rejected), (12, 0));
    match &f.tape.records[0] {
        TapeRecord::Leaf { steps, .. } => assert!(steps[1][1] < 1e-3, "{steps:?}"),
        r => panic!("{r:?}"),
    }
}

/// spec/methods.md §3.3: a first-same-as-last value computed with a
/// `bind_dt: "leaf"` parameter is not reused by a step of another size.
#[test]
fn bind_dt_leaf_invalidates_first_same_as_last() {
    // Heun with dt 0.3 over macro steps of 1: steps 0.3, 0.3, 0.3, 0.1. The
    // last step must evaluate its first stage with ω = 0.1, not 0.3.
    let r = rc(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "Heun", "dt": 0.3, "bind_dt": {"omega": "leaf"}}),
        1.0,
        Some(grad_all("u", "final")),
    );
    let s = spec(&r, (0.0, 2.0), None);
    let fwd = s.forward(&s.u0(), &s.problem.p).unwrap();
    let k = 2.0f64;
    let mut u = 1.0f64;
    for m in 0..2 {
        let mut t = m as f64;
        for i in 0..4 {
            let h = if i < 3 { 0.3 } else { (m + 1) as f64 - t };
            let f = |u: f64, t: f64| -k * u + (h * t).sin();
            let k1 = f(u, t);
            let k2 = f(u + h * k1, t + h);
            u = u + (h * 0.5) * k1 + (h * 0.5) * k2;
            t += h;
        }
    }
    assert!(
        (u - fwd.final_state()[0]).abs() < 1e-12,
        "{u} {}",
        fwd.final_state()[0]
    );
    check_gradient(&r, (0.0, 2.0), None, "Heun bind_dt leaf, dt 0.3");
    // Adaptive: every step size differs, and rejections retry at new sizes.
    let r = rc(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "Tsit5", "bind_dt": {"omega": "leaf"},
               "control": {"reltol": 1e-6, "abstol": 1e-8, "dt0": 0.5}}),
        1.0,
        Some(grad_all("u", "saveat")),
    );
    let s = spec(&r, (0.0, 2.0), Some(&[1.0, 2.0]));
    let fwd = s.forward(&s.u0(), &s.problem.p).unwrap();
    assert!(fwd.rejected > 0);
    check_gradient(&r, (0.0, 2.0), Some(&[1.0, 2.0]), "Tsit5 bind_dt leaf");
}

#[test]
fn more_refusals() {
    let build = |sched: Value, adjoint: Option<Value>, saveat: Option<&[f64]>| {
        let mut v = json!({"esm_integrator": "0.1.0", "model": "toy:forced_decay", "schedule": sched, "step": {"dt": 1}});
        if let Some(a) = adjoint {
            v["adjoint"] = a;
        }
        RunConfig::from_value(&v).and_then(|r| RunSpec::<f64>::new(&r, (0.0, 2.0), saveat))
    };
    let refused = |r: Result<RunSpec<f64>, Error>, what: &str| match r {
        Err(Error::Config(m)) => println!("{what}: {m}"),
        Err(e) => panic!("{what}: {e}"),
        Ok(_) => panic!("{what}: accepted"),
    };
    let bound = json!({"leaf": "decay", "alg": "Heun", "dt": 0.1, "bind_dt": {"omega": "leaf"}});
    // run-config §8 rule 11: a wrt naming a bound parameter.
    let adj = |wrt: Value| Some(json!({"functional": {"sum": "u", "over": "final"}, "wrt": wrt}));
    refused(
        build(bound.clone(), adj(json!(["params:omega"])), None),
        "wrt bound",
    );
    // A pattern skips the bound parameter, or matches nothing.
    let s = build(bound.clone(), adj(json!(["params:*"])), None).unwrap();
    assert_eq!(s.wrt_p, vec![true, false]);
    refused(
        build(bound.clone(), adj(json!(["params:om*"])), None),
        "pattern matching only bound",
    );
    // spec/methods.md §9: adaptive, bound to the leaf's step, no dt0.
    refused(
        build(
            json!({"leaf": "decay", "alg": "Tsit5", "bind_dt": {"omega": "leaf"}}),
            None,
            None,
        ),
        "adaptive bind_dt leaf without dt0",
    );
    assert!(build(
        json!({"leaf": "decay", "alg": "Tsit5", "bind_dt": {"omega": "leaf"}, "control": {"dt0": 0.1}}),
        None,
        None
    )
    .is_ok());
    // An output time inside a macro step needs a root leaf that substeps.
    for dt in ["step", "accumulated"] {
        refused(
            build(
                json!({"leaf": "decay", "alg": "ForwardEuler", "dt": dt}),
                None,
                Some(&[0.5, 2.0]),
            ),
            dt,
        );
    }
    assert!(build(
        json!({"leaf": "decay", "alg": "ForwardEuler", "dt": 0.1}),
        None,
        Some(&[0.5, 2.0])
    )
    .is_ok());
    // subcycle n = 0.
    refused(
        build(
            json!({"subcycle": {"leaf": "decay", "alg": "Heun", "dt": 0.1}, "n": 0}),
            None,
            None,
        ),
        "subcycle n = 0",
    );
}

/// spec/run-config.md §5 "Fixed boundaries": a tstop within the landing
/// tolerance of `t0 + k·dt` falls on that boundary, which becomes the tstop
/// exactly; here 3 × 0.1 = 0.30000000000000004 becomes 0.3.
#[test]
fn fixed_boundaries_snap_to_tstops() {
    assert_ne!(3.0 * 0.1, 0.3);
    let r = rc(
        "toy:forced_decay",
        json!({"sequence": [{"leaf": "decay", "alg": "RK4", "dt": "step"}]}),
        0.1,
        Some(grad_all("u", "saveat")),
    );
    let s = spec(&r, (0.0, 1.0), Some(&[0.3]));
    assert_eq!(s.bounds.len(), 11);
    assert_eq!(s.bounds[3].to_bits(), 0.3f64.to_bits());
    assert_eq!(s.bounds[4].to_bits(), (4.0 * 0.1f64).to_bits());
    assert_eq!(s.bounds[10], 1.0);
    let fwd = s.forward_with_history(&s.u0(), &s.problem.p).unwrap();
    let ts: Vec<f64> = fwd.outputs.iter().map(|o| o.0).collect();
    assert_eq!(ts, vec![0.0, 0.3]);
    assert_eq!(fwd.outputs[1].1, fwd.checkpoints[3].u);
    match fwd
        .tape
        .index()
        .get(&earthsci_integrator::tape::Invocation::macro_step(2))
    {
        Some(TapeRecord::Macro { t, dt, .. }) => {
            assert_eq!(
                (t.to_bits(), dt.to_bits()),
                (0.2f64.to_bits(), (0.3 - 0.2f64).to_bits())
            )
        }
        r => panic!("{r:?}"),
    }
    check_gradient(&r, (0.0, 1.0), Some(&[0.3]), "snapped boundary");
}

/// spec/run-config.md §7.3: output times are exactly the listed ones, the
/// end alone by default; a listed t0 adds nothing; times outside [t0, t_f]
/// are refused. A functional over `saveat` has no term at t0 (§7.2).
#[test]
fn output_times_as_listed() {
    let r = rc(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "RK4", "dt": 0.05}),
        0.5,
        Some(grad_all("u", "saveat")),
    );
    let times = |saveat: Option<&[f64]>| {
        let s = spec(&r, (0.0, 2.0), saveat);
        let fwd = s.forward(&s.u0(), &s.problem.p).unwrap();
        let ts: Vec<f64> = fwd.outputs.iter().map(|o| o.0).collect();
        (s, fwd, ts)
    };
    assert_eq!(times(None).2, vec![0.0, 2.0]);
    assert_eq!(times(Some(&[1.0])).2, vec![0.0, 1.0]);
    let (s, fwd, ts) = times(Some(&[0.0, 1.0, 0.5]));
    assert_eq!(ts, vec![0.0, 0.5, 1.0]);
    assert_eq!(s.functional.as_ref().unwrap().times, vec![0.5, 1.0]);
    let j = s.functional_value(&fwd).unwrap();
    assert_eq!(j, fwd.outputs[1].1[0] + fwd.outputs[2].1[0]);
    check_gradient(&r, (0.0, 2.0), Some(&[0.0, 1.0, 0.5]), "saveat with t0");
    for bad in [-0.5, 2.5, f64::NAN] {
        match RunSpec::<f64>::new(&r, (0.0, 2.0), Some(&[bad, 1.0])) {
            Err(Error::Config(m)) => println!("output time {bad}: {m}"),
            Err(e) => panic!("{bad}: {e}"),
            Ok(_) => panic!("output time {bad} accepted"),
        }
    }
}

/// spec/plan.md: unnamed nodes are named by their position path from the
/// root, whatever ids their ancestors have.
#[test]
fn unnamed_node_paths_are_positional() {
    let r = advection(
        json!({"sequence": [
            {"sequence": [{"leaf": "transport", "alg": "SSPRK33", "dt": "step"}], "id": "transport"},
            {"subcycle": {"leaf": "reaction", "alg": "Heun", "dt": "step"}, "n": 2, "id": "chem"}]}),
        0.01,
        None,
    );
    let s = spec(&r, (0.0, 0.01), None);
    let ids: Vec<String> = s.schedule.algs().into_iter().map(|a| a.0).collect();
    assert_eq!(ids, vec!["root.0.0", "root.1.subcycle"]);
    let fwd = s.forward_with_history(&s.u0(), &s.problem.p).unwrap();
    let paths = fwd.tape.records.iter().map(|r| r.path().to_string());
    let paths: Vec<String> = paths.collect();
    assert_eq!(
        paths,
        vec![
            "0/root.0.0",
            "0/root.1.subcycle",
            "0/root.1.subcycle#1",
            "0/chem",
            "0"
        ]
    );
}

/// A tape that does not match the run is a replay mismatch, not a panic:
/// recorded clips outside the leaf's clip domain, macro steps or invocations
/// over other intervals, and steps that do not start at the invocation.
#[test]
#[allow(clippy::type_complexity)]
fn replay_mismatches_are_errors() {
    let mismatch = |s: &RunSpec<f64>, tape: &earthsci_integrator::tape::Tape, what: &str| match s
        .replay(&s.u0(), &s.problem.p, tape)
    {
        Err(Error::Run(m)) if m.contains("replay") => println!("{what}: {m}"),
        Err(e) => panic!("{what}: {e}"),
        Ok(_) => panic!("{what}: replayed"),
    };
    // Edits the first leaf record of a copy of `tape`.
    let edit_leaf = |tape: &earthsci_integrator::tape::Tape,
                     f: &dyn Fn(
        &mut f64,
        &mut f64,
        &mut Vec<[f64; 2]>,
        &mut Vec<(usize, Vec<usize>)>,
    )| {
        let mut tp = tape.clone();
        for r in &mut tp.records {
            if let TapeRecord::Leaf {
                t,
                dt,
                steps,
                clips,
                ..
            } = r
            {
                f(t, dt, steps, clips);
                break;
            }
        }
        tp
    };
    // van_der_pol has DOFs y and z; the clip domain is y alone.
    let r = rc(
        "toy:van_der_pol/nonstiff",
        json!({"leaf": "oscillator", "alg": "RK4", "dt": 0.05, "domain": {"nonnegative": ["y"], "on_violation": "clip"}}),
        0.5,
        None,
    );
    let s = spec(&r, (0.0, 1.0), None);
    let fwd = s.forward_with_history(&s.u0(), &s.problem.p).unwrap();
    s.replay(&s.u0(), &s.problem.p, &fwd.tape).unwrap();
    let set_clip =
        |k: usize, j: usize| edit_leaf(&fwd.tape, &move |_, _, _, c| *c = vec![(k, vec![j])]);
    mismatch(&s, &set_clip(0, 2), "clip index past the state");
    mismatch(&s, &set_clip(0, 1), "clip outside the clip domain");
    mismatch(&s, &set_clip(99, 0), "clip past the steps");
    mismatch(
        &s,
        &edit_leaf(&fwd.tape, &|_, _, _, c| {
            *c = vec![(1, vec![0]), (0, vec![0])]
        }),
        "clips out of order",
    );
    // A leaf without a clip domain.
    let r = rc(
        "toy:van_der_pol/nonstiff",
        json!({"leaf": "oscillator", "alg": "RK4", "dt": 0.05}),
        0.5,
        None,
    );
    let s = spec(&r, (0.0, 1.0), None);
    let fwd = s.forward_with_history(&s.u0(), &s.problem.p).unwrap();
    mismatch(
        &s,
        &edit_leaf(&fwd.tape, &|_, _, _, c| *c = vec![(0, vec![0])]),
        "clip without a clip domain",
    );
    // Invocation interval and first step.
    mismatch(
        &s,
        &edit_leaf(&fwd.tape, &|t, _, _, _| {
            *t = f64::from_bits(t.to_bits() + 1)
        }),
        "leaf record t",
    );
    mismatch(
        &s,
        &edit_leaf(&fwd.tape, &|_, dt, _, _| *dt *= 2.0),
        "leaf record dt",
    );
    mismatch(
        &s,
        &edit_leaf(&fwd.tape, &|_, _, st, _| st[0][0] = 1e-3),
        "first step start",
    );
    // A macro record over another interval: same records, other step.dt.
    let mut tp = fwd.tape.clone();
    for r in &mut tp.records {
        if let TapeRecord::Macro { dt, .. } = r {
            *dt = f64::from_bits(dt.to_bits() + 1);
        }
    }
    mismatch(&s, &tp, "macro record dt");
    let other = spec(
        &rc(
            "toy:van_der_pol/nonstiff",
            json!({"leaf": "oscillator", "alg": "RK4", "dt": 0.05}),
            0.25,
            None,
        ),
        (0.0, 1.0),
        None,
    );
    let fo = other
        .forward_with_history(&other.u0(), &other.problem.p)
        .unwrap();
    mismatch(&s, &fo.tape, "another step.dt's tape");
}

/// D192: a forward run without history keeps the initial and the latest
/// checkpoint and no tape records, and reports the same steps and end state
/// as one with history. An adjoint run keeps its history regardless.
#[test]
fn forward_defaults_to_no_history_except_for_an_adjoint() {
    let leaf =
        json!({"leaf": "decay", "alg": "Tsit5", "control": {"reltol": 1e-6, "abstol": 1e-8}});
    let r = rc("toy:forced_decay", leaf.clone(), 0.1, None);
    let full = spec(&r, (0.0, 1.0), None);
    let a = full
        .forward_with_history(&full.u0(), &full.problem.p)
        .unwrap();
    let b = full.forward(&full.u0(), &full.problem.p).unwrap();
    assert_eq!(a.checkpoints.len(), 11);
    assert!(a.accepted > 10);
    assert_eq!(
        b.checkpoints.iter().map(|c| c.t).collect::<Vec<_>>(),
        vec![0.0, 1.0]
    );
    assert!(b.tape.records.is_empty());
    assert_eq!((b.accepted, b.rejected), (a.accepted, a.rejected));
    assert_eq!(b.final_state(), a.final_state());
    assert_eq!(b.outputs, a.outputs);
    assert!(b.checkpoints[1].bitwise_eq(a.checkpoints.last().unwrap()));

    let r = rc("toy:forced_decay", leaf, 0.1, Some(grad_all("u", "saveat")));
    let adj = spec(&r, (0.0, 1.0), None);
    let c = adj.forward(&adj.u0(), &adj.problem.p).unwrap();
    assert_eq!(c.checkpoints.len(), 11);
    assert!(!c.tape.records.is_empty());
    adj.gradient(&c, &adj.problem.p).unwrap();
}

#[test]
fn construct_forward_run_from_memory() {
    let leaf = json!({"leaf": "decay", "alg": "RK4", "dt": "step"});
    let r = rc(
        "toy:forced_decay",
        leaf,
        0.25,
        Some(grad_all("u", "saveat")),
    );
    let adj = spec(&r, (0.0, 1.0), Some(&[0.5, 1.0]));
    let p = &adj.problem.p;
    let original = adj.forward(&adj.u0(), p).unwrap();
    let from_memory = |checkpoints| {
        ForwardRun::from_memory(
            original.outputs.clone(),
            original.tape.clone(),
            checkpoints,
            original.accepted,
            original.rejected,
            original.rhs_calls,
            original.integral,
        )
    };
    let restored = from_memory(original.checkpoints.clone()).unwrap();
    assert_eq!(restored.checkpoint_count(), original.checkpoint_count());
    assert_eq!(restored.final_state(), original.final_state());
    let expected = adj.gradient(&original, p).unwrap();
    let restored = adj.gradient(&restored, p).unwrap();
    assert_eq!(restored.functional, expected.functional);
    assert_eq!(restored.u0, expected.u0);
    assert_eq!(restored.p, expected.p);

    assert!(from_memory(Vec::new()).is_err());
    let mut checkpoints = original.checkpoints;
    checkpoints.reverse();
    assert!(from_memory(checkpoints).is_err());
}

#[test]
fn disk_backed_checkpoints_produce_the_same_adjoint_and_replay() {
    let leaf =
        json!({"leaf": "decay", "alg": "Tsit5", "control": {"reltol": 1e-6, "abstol": 1e-8}});
    let r = rc("toy:forced_decay", leaf, 0.1, Some(grad_all("u", "saveat")));
    let mut adj = spec(&r, (0.0, 1.0), Some(&[0.2, 0.7, 1.0]));
    let u0 = adj.u0();
    let p = adj.problem.p.clone();
    let memory = adj.forward(&u0, &p).unwrap();
    let dir = tempfile::tempdir().unwrap();
    adj.checkpoint_dir = Some(dir.path().join("missing"));
    let err = adj.forward(&u0, &p).unwrap_err();
    assert!(err.to_string().contains("cannot create checkpoints"));

    adj.checkpoint_dir = Some(dir.path().into());
    let disk = adj.forward(&u0, &p).unwrap();
    assert_eq!(disk.checkpoints.len(), 2);
    assert_eq!(disk.checkpoint_count(), memory.checkpoints.len());
    assert!(disk.checkpoint(disk.checkpoint_count()).is_err());
    for (i, cp) in memory.checkpoints.iter().enumerate().rev() {
        assert!(disk.checkpoint(i).unwrap().bitwise_eq(cp));
    }
    assert_eq!(disk.outputs, memory.outputs);
    assert_eq!(disk.tape, memory.tape);
    assert_eq!(disk.final_state(), memory.final_state());

    let replay = adj.replay(&u0, &p, &disk.tape).unwrap();
    assert_eq!(replay.checkpoint_count(), disk.checkpoint_count());
    assert_eq!(replay.final_state(), memory.final_state());
    let expected = adj.gradient(&memory, &p).unwrap();
    let copy = disk.clone();
    drop(disk);
    let actual = adj.gradient(&copy, &p).unwrap();
    assert_eq!(actual.functional, expected.functional);
    assert_eq!(actual.u0, expected.u0);
    assert_eq!(actual.p, expected.p);
}

/// spec/methods.md §3.3 (D263): a leaf with `dt: "step"` that is not the
/// schedule's root takes one step per invocation and evaluates no
/// end-of-step value; the same leaf with a numeric `dt` of the macro step
/// (one substep, but a leaf that could take more) evaluates it once per
/// invocation. Results are the same bits, and only the counts differ.
#[test]
fn one_step_leaves_skip_the_end_of_step_value() {
    // A power of two makes every macro interval Δ equal to H exactly.
    // At H = 0.005 the third interval is an ulp shorter than H, so the
    // numeric dt's stop step of min(dt, Δ) (§10 of spec/methods.md) matches
    // "step". The fourth interval is an ulp longer, so numeric dt keeps H
    // while "step" takes the full Δ, which can change the result's bits.
    const H: f64 = 1.0 / 256.0;
    for (alg, stages) in [
        ("ForwardEuler", 1u64),
        ("Heun", 2),
        ("RK4", 4),
        ("Rosenbrock23", 2),
    ] {
        let leaves = |dt: Value| {
            json!({"sequence": [{"leaf": "transport", "alg": "SSPRK33", "dt": "step"},
                                {"leaf": "reaction", "alg": alg, "dt": dt}]})
        };
        let run = |dt: Value| {
            let r = advection(leaves(dt), H, None);
            let s = spec(&r, (0.0, 4.0 * H), Some(&[2.0 * H, 4.0 * H]));
            s.forward(&s.u0(), &s.problem.p).unwrap()
        };
        let one = run(json!("step"));
        let fixed = run(json!(H));
        assert_eq!(
            one.final_state()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            fixed
                .final_state()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "{alg}"
        );
        // Four macro steps: SSPRK33's three stages each, and the reaction
        // leaf's stages, plus its end-of-step value only with a numeric dt.
        assert_eq!(one.rhs_calls, 4 * (3 + stages), "{alg}");
        assert_eq!(fixed.rhs_calls, 4 * (3 + stages + 1), "{alg}");
    }
    // The root leaf is given interior stops, so it keeps the value.
    let r = rc(
        "toy:advection_reaction",
        json!({"leaf": "reaction", "alg": "Heun", "dt": "step"}),
        H,
        None,
    );
    let s = spec(&r, (0.0, 4.0 * H), Some(&[2.0 * H, 4.0 * H]));
    let f = s.forward(&s.u0(), &s.problem.p).unwrap();
    assert_eq!(f.rhs_calls, 4 * 3);
}

#[test]
fn scoped_one_step_leaves_skip_the_end_of_step_value() {
    const H: f64 = 1.0 / 256.0;
    for (scope, units) in [("cell", 64), ("shard", 2)] {
        let r = advection(
            json!({"sequence": [
                {"leaf": "transport", "alg": "SSPRK33", "dt": "step"},
                {"leaf": "reaction", "alg": "Heun", "dt": "step",
                 "control": {"dt_scope": scope}, "partition": {"shards": 2}}
            ]}),
            H,
            None,
        );
        let s = spec(&r, (0.0, H), None);
        let f = s.forward(&s.u0(), &s.problem.p).unwrap();
        assert_eq!(f.accepted, 1 + units, "{scope}");
        assert_eq!(f.rhs_calls, 3 + 2 * units, "{scope}");
    }
}

#[test]
fn accumulated_leaves_skip_the_end_of_step_value() {
    const H: f64 = 1.0 / 256.0;
    let r = rc(
        "toy:forced_decay",
        json!({"every": {"leaf": "decay", "alg": "Heun", "dt": "accumulated"},
               "period": 2.0 * H, "phase": H}),
        H,
        None,
    );
    // Check the totals through each firing and the step recorded for each invocation.
    for firings in 1..=2 {
        let s = spec(&r, (0.0, firings as f64 * 2.0 * H), None);
        let f = s.forward_with_history(&s.u0(), &s.problem.p).unwrap();
        assert_eq!(f.rhs_calls, 2 * firings);
        let invocations: Vec<_> = f
            .tape
            .records
            .iter()
            .filter_map(|record| match record {
                TapeRecord::Leaf {
                    accepted, steps, ..
                } => Some((*accepted, steps.as_slice())),
                _ => None,
            })
            .collect();
        assert_eq!(invocations.len(), firings as usize);
        for (i, (accepted, steps)) in invocations.into_iter().enumerate() {
            assert_eq!(accepted, 1);
            assert_eq!(steps, &[[i as f64 * 2.0 * H, 2.0 * H]]);
        }
    }
}
