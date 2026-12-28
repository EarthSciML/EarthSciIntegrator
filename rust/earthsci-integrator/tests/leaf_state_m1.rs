//! A leaf advances only its own state, the union of its operators' writes
//! (spec/operator-interface.md §1, §8.2): every other state is a constant of
//! the leaf over its interval and comes out unchanged bit for bit.
//! advection_reaction's transport leaf writes `A` only; `B` is set nonzero
//! here so that a leaf carrying it through its stage combinations would
//! round it.

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::conformance::{check_fd, check_replay, Outcome};
use earthsci_integrator::operator::{Call, MatrixStorage, Operator, Structure};
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator::toy::ToyProblem;
use earthsci_integrator::Error;
use serde_json::{json, Value};
use std::sync::Arc;

const NC: usize = 64;

fn rc(schedule: Value, dt: f64) -> RunConfig {
    rc_model("toy:advection_reaction", schedule, dt, None)
}

fn rc_model(model: &str, schedule: Value, dt: f64, adjoint: Option<Value>) -> RunConfig {
    let mut v = json!({"esm_integrator": "0.1.0", "model": model, "schedule": schedule, "step": {"dt": dt}});
    if let Some(a) = adjoint {
        v["adjoint"] = a;
    }
    RunConfig::from_value(&v).unwrap()
}

#[test]
fn kpp_starts_each_invocation_at_dtmin() {
    let rc = rc_model(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "KPP_Rodas3",
               "control": {"controller": "KPP", "dtmin": 0.001}}),
        1.0,
        None,
    );
    let s = RunSpec::<f64>::new(&rc, (0.0, 2.0), None).unwrap();
    let run = s.forward_with_history(&[0.0], &[0.0, 0.0]).unwrap();
    let starts: Vec<_> = run
        .tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Leaf { steps, .. } => Some(steps[0]),
            _ => None,
        })
        .collect();
    assert_eq!(starts, vec![[0.0, 0.001], [1.0, 0.001]]);
}

#[test]
fn kpp_can_grow_after_a_singular_attempt() {
    let rc = rc_model(
        "toy:forced_decay",
        json!({"leaf": "decay", "alg": "KPP_Rodas3",
               "control": {"controller": "KPP", "dt0": 1.0}}),
        2.0,
        None,
    );
    let s = RunSpec::<f64>::new(&rc, (0.0, 2.0), None).unwrap();
    // With h = 1 and gamma = 1/2, the first iteration matrix is zero.
    // At shorter steps the equilibrium u = 0 has zero estimated error.
    let run = s.forward_with_history(&[0.0], &[-2.0, 0.0]).unwrap();
    let Some(TapeRecord::Leaf {
        accepted, rejected, ..
    }) = run.tape.records.first()
    else {
        panic!("expected a leaf record");
    };
    assert_eq!((*accepted, *rejected), (2, 1));
}

/// The initial state with `B` nonzero: positive, negative and signed zeros.
fn u0_with_b(s: &RunSpec<f64>) -> Vec<f64> {
    let mut u = s.u0();
    for c in 0..NC {
        u[NC + c] = match c % 8 {
            0 => 0.0,
            1 => -0.0,
            2 => -0.3 - 1e-3 * c as f64,
            _ => 0.1 + 0.37 * ((c as f64) * 0.71).sin().abs() + 1e-17 * c as f64,
        };
    }
    u
}

/// Leaves of transport alone, one per method family and dt mode.
fn transport_leaves() -> Vec<(String, Value)> {
    let ctl = json!({"reltol": 1e-8, "abstol": 1e-10});
    let mut v = Vec::new();
    for alg in [
        "ForwardEuler",
        "Heun",
        "SSPRK33",
        "SSPRK43",
        "RK4",
        "Tsit5",
        "BS3",
        "SSPRK104",
        "WRF_RK3",
    ] {
        v.push((
            format!("{alg} fixed"),
            json!({"leaf": "transport", "alg": alg, "dt": 0.001}),
        ));
    }
    for alg in ["Heun", "SSPRK43", "RK4", "Tsit5", "BS3"] {
        v.push((
            format!("{alg} adaptive"),
            json!({"leaf": "transport", "alg": alg, "control": ctl}),
        ));
    }
    for alg in [
        "Rosenbrock23",
        "Rodas3",
        "Rodas4",
        "Rodas5P",
        "ROS2",
        "ROS3P",
        "KPP_Ros4",
        "KPP_Rodas3",
    ] {
        v.push((
            format!("{alg} adaptive"),
            json!({"leaf": "transport", "alg": alg, "control": ctl}),
        ));
        v.push((
            format!("{alg} fixed"),
            json!({"leaf": "transport", "alg": alg, "dt": 0.005}),
        ));
    }
    for alg in ["TRBDF2", "SDIRK2", "Kvaerno3", "Kvaerno4", "BackwardEuler"] {
        v.push((
            format!("{alg} adaptive"),
            json!({"leaf": "transport", "alg": alg, "control": ctl}),
        ));
        v.push((
            format!("{alg} fixed"),
            json!({"leaf": "transport", "alg": alg, "dt": 0.01}),
        ));
    }
    for th in [0.5, 0.7] {
        v.push((
            format!("Theta {th}"),
            json!({"leaf": "transport", "alg": "Theta", "theta": th, "dt": 0.01}),
        ));
    }
    for solve in ["converged", "linearized"] {
        v.push((
            format!("IMEXEuler {solve}"),
            json!({"leaf": "transport", "alg": "IMEXEuler", "imex": {"implicit": "transport"},
                   "implicit_solve": solve, "dt": 0.01}),
        ));
    }
    v.push((
        "subcycle SSPRK33".into(),
        json!({"subcycle": {"leaf": "transport", "alg": "SSPRK33", "dt": "step"}, "n": 4}),
    ));
    v.push((
        "sequence of two transport leaves".into(),
        json!({"sequence": [{"leaf": "transport", "alg": "SSPRK43", "control": ctl},
                            {"leaf": "transport", "alg": "Rodas4", "dt": 0.01}]}),
    ));
    v.push((
        "strang of transport leaves".into(),
        json!({"strang": [{"leaf": "transport", "alg": "SSPRK43", "control": ctl},
                          {"leaf": "transport", "alg": "Kvaerno4", "control": ctl}]}),
    ));
    v
}

/// The largest change of `B` over a run of `schedule`, and whether `B` came
/// out bit for bit as it went in.
fn b_change(schedule: Value) -> (f64, bool, bool) {
    let s = RunSpec::<f64>::new(&rc(schedule, 0.01), (0.0, 0.02), None).unwrap();
    let u0 = u0_with_b(&s);
    let fwd = s.forward(&u0, &s.problem.p).unwrap();
    let u1 = fwd.final_state();
    let mut d = 0.0f64;
    let mut same = true;
    for c in NC..2 * NC {
        d = d.max((u1[c] - u0[c]).abs());
        same &= u1[c].to_bits() == u0[c].to_bits();
    }
    let moved = (0..NC).any(|c| u1[c] != u0[c]);
    (d, same, moved)
}

#[test]
fn a_leaf_leaves_states_it_does_not_write_unchanged() {
    let mut bad = Vec::new();
    for (what, sch) in transport_leaves() {
        let (d, same, moved) = b_change(sch);
        println!("{what}: max |ΔB| = {d:e}, bitwise unchanged: {same}");
        assert!(moved, "{what}: A did not move");
        if !same {
            bad.push(format!("{what} ({d:e})"));
        }
    }
    assert!(bad.is_empty(), "B changed under: {}", bad.join(", "));
}

/// The transport leaf's state vector is `A`: its tolerances, error norm and
/// structure are over 64 DOFs, not the model's 128.
#[test]
fn the_transport_leaf_is_sized_to_its_own_state() {
    let ctl = json!({"reltol": 1e-8, "abstol": 1e-10});
    let s = RunSpec::<f64>::new(
        &rc(
            json!({"sequence": [{"leaf": "transport", "alg": "Rodas4", "control": ctl},
                                {"leaf": "reaction", "alg": "Rodas4", "control": ctl}]}),
            0.01,
        ),
        (0.0, 0.02),
        None,
    )
    .unwrap();
    let (tr, re) = (&s.schedule.leaves[0], &s.schedule.leaves[1]);
    assert_eq!(tr.dofs, (0..NC).collect::<Vec<_>>());
    assert!(tr.is_partial());
    assert_eq!(tr.tol.abstol.len(), NC);
    assert_eq!(tr.structure, Structure::Dense);
    assert_eq!(re.dofs.len(), 2 * NC);
    assert!(!re.is_partial());
    assert_eq!(re.structure, Structure::BlockDiagonal { ncells: NC, n: 2 });
}

/// The adjoint through the partial transport leaf: the cotangent of `B`
/// passes through it unchanged, and the gradient agrees with finite differences of the frozen tape and
/// replays bitwise.
#[test]
fn adjoint_through_a_partial_leaf() {
    let ctl = json!({"reltol": 1e-8, "abstol": 1e-10});
    for (what, sch) in [
        (
            "SSPRK43",
            json!({"leaf": "transport", "alg": "SSPRK43", "control": ctl}),
        ),
        (
            "Rodas4",
            json!({"leaf": "transport", "alg": "Rodas4", "dt": 0.005}),
        ),
        (
            "Kvaerno4",
            json!({"leaf": "transport", "alg": "Kvaerno4", "dt": 0.005}),
        ),
        (
            "strang",
            json!({"strang": [{"leaf": "transport", "alg": "SSPRK43", "control": ctl},
                              {"leaf": "reaction", "alg": "Rodas4", "control": ctl}]}),
        ),
    ] {
        let r = rc_model(
            "toy:advection_reaction",
            sch,
            0.01,
            Some(
                json!({"functional": {"sum": "B", "over": "final"}, "wrt": ["u0", "params:numeric"]}),
            ),
        );
        let s = RunSpec::<f64>::new(&r, (0.0, 0.02), None).unwrap();
        // check_fd perturbs the problem's own initial state.
        let u0 = s.u0();
        let p = s.problem.p.clone();
        let fwd = s.forward(&u0, &p).unwrap();
        let g = s.gradient(&fwd, &p).unwrap();
        if what != "strang" {
            // Σ B is untouched by transport: dJ/dB0 = 1, dJ/dA0 = 0, exactly.
            assert!(g.u0[..NC].iter().all(|&x| x == 0.0), "{what}: dJ/dA0");
            assert!(g.u0[NC..].iter().all(|&x| x == 1.0), "{what}: dJ/dB0");
        }
        for (o, k) in [
            (check_fd(&s, &fwd, &g, 1e-6, &[1e-3, 1e-4, 1e-5]), "fd"),
            (check_replay(&s, &fwd, &u0, &p), "replay"),
        ] {
            match o {
                Outcome::Pass(m) => println!("{what} {k}: {m}"),
                other => panic!("{what} {k}: {other:?}"),
            }
        }
    }
}

/// A two-state problem whose operator `push` writes `x` and reads `y`
/// (`x' = −y`), and whose `relax` writes `y` (`y' = −y`): a leaf of `push`
/// alone reads `y` as a constant of the leaf.
struct Push;
struct Relax;

impl Operator<f64> for Push {
    fn name(&self) -> &str {
        "push"
    }
    fn structure(&self) -> Structure {
        Structure::Dense
    }
    fn depends_on_t(&self) -> bool {
        false
    }
    fn linear_in_u(&self) -> bool {
        true
    }
    fn writes(&self) -> Vec<usize> {
        vec![0]
    }
    fn reads(&self) -> Option<Vec<usize>> {
        Some(vec![1])
    }
    fn provides(&self, call: Call) -> bool {
        matches!(call, Call::Rhs | Call::JvpU | Call::VjpU | Call::Jac)
    }
    fn rhs(&self, out: &mut [f64], u: &[f64], _p: &[f64], _t: f64) {
        out[0] += -u[1];
    }
    fn jvp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, v: &[f64]) {
        out[0] += -v[1];
    }
    fn vjp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, w: &[f64]) {
        out[1] += -w[0];
    }
    fn jac(&self, out: &mut MatrixStorage<f64>, _u: &[f64], _p: &[f64], _t: f64) {
        out.add(0, 1, -1.0);
    }
}

impl Operator<f64> for Relax {
    fn name(&self) -> &str {
        "relax"
    }
    fn structure(&self) -> Structure {
        Structure::Dense
    }
    fn depends_on_t(&self) -> bool {
        false
    }
    fn linear_in_u(&self) -> bool {
        true
    }
    fn writes(&self) -> Vec<usize> {
        vec![1]
    }
    fn reads(&self) -> Option<Vec<usize>> {
        Some(vec![1])
    }
    fn rhs(&self, out: &mut [f64], u: &[f64], _p: &[f64], _t: f64) {
        out[1] += -u[1];
    }
    fn jvp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, v: &[f64]) {
        out[1] += -v[1];
    }
    fn vjp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, w: &[f64]) {
        out[1] += -w[1];
    }
}

fn push_relax() -> ToyProblem<f64> {
    ToyProblem {
        name: "push_relax".into(),
        n: 2,
        param_names: vec![],
        p: vec![],
        u0: vec![1.0, 0.75],
        tspan: (0.0, 1.0),
        variables: vec!["x".into(), "y".into()],
        cells: None,
        operators: vec![Arc::new(Push), Arc::new(Relax)],
        maps: vec![],
        invariants: vec![],
        extents: Default::default(),
        algebraic: Default::default(),
        limits: Default::default(),
        abstols: Default::default(),
        switching: Default::default(),
        handed: Default::default(),
        shapes: Default::default(),
        initial_condition: None,
    }
}

/// A leaf reads the states it does not advance as constants (from the model
/// state at the start of its invocation) and leaves them unchanged; its
/// Jacobian drops their columns. An adjoint through it is refused, since the
/// cotangent of those constants is not implemented.
#[test]
fn a_partial_leaf_reads_its_constants() {
    for sch in [
        json!({"leaf": "push", "alg": "RK4", "dt": 0.125}),
        json!({"leaf": "push", "alg": "Rodas4", "dt": 0.125}),
        json!({"leaf": "push", "alg": "BackwardEuler", "dt": 0.125}),
    ] {
        let r = rc_model("toy:push_relax", sch.clone(), 0.5, None);
        let s = RunSpec::with_problem(push_relax(), &r, (0.0, 1.0), None).unwrap();
        let fwd = s.forward(&s.u0(), &[]).unwrap();
        let u1 = fwd.final_state();
        // x' = −0.75 exactly over each macro step, y fixed.
        assert_eq!(u1[1].to_bits(), 0.75f64.to_bits(), "{sch}");
        assert!((u1[0] - 0.25).abs() < 1e-14, "{sch}: x = {}", u1[0]);
    }
    // Split with relax, push reads y at the start of each of its invocations.
    let r = rc_model(
        "toy:push_relax",
        json!({"sequence": [{"leaf": "relax", "alg": "RK4", "dt": 0.5}, {"leaf": "push", "alg": "RK4", "dt": 0.5}]}),
        0.5,
        None,
    );
    let s = RunSpec::with_problem(push_relax(), &r, (0.0, 0.5), None).unwrap();
    let u1 = s.forward(&s.u0(), &[]).unwrap().final_state().to_vec();
    assert!((u1[0] - (1.0 - 0.5 * u1[1])).abs() < 1e-15, "x = {}", u1[0]);
    assert!(u1[1] < 0.75);
    // The adjoint is refused.
    let r = rc_model(
        "toy:push_relax",
        json!({"leaf": "push", "alg": "RK4", "dt": 0.125}),
        0.5,
        Some(json!({"functional": {"sum": "x", "over": "final"}, "wrt": ["u0"]})),
    );
    match RunSpec::with_problem(push_relax(), &r, (0.0, 1.0), None) {
        Err(Error::Unimplemented(m)) => assert!(m.contains("push"), "{m}"),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("an adjoint through a leaf that reads its constants was accepted"),
    }
}

/// An operator that says it is `block_diagonal` over 4 cells of 2 species
/// on a 12-DOF state, which does not cover the state (§2).
struct Short;

impl Operator<f64> for Short {
    fn name(&self) -> &str {
        "short"
    }
    fn structure(&self) -> Structure {
        Structure::BlockDiagonal { ncells: 4, n: 2 }
    }
    fn depends_on_t(&self) -> bool {
        false
    }
    fn linear_in_u(&self) -> bool {
        true
    }
    fn writes(&self) -> Vec<usize> {
        (0..8).collect()
    }
    fn provides(&self, call: Call) -> bool {
        matches!(call, Call::Rhs | Call::JvpU | Call::VjpU | Call::Jac)
    }
    fn rhs(&self, out: &mut [f64], u: &[f64], _p: &[f64], _t: f64) {
        for j in 0..8 {
            out[j] += -u[j];
        }
    }
    fn jvp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, v: &[f64]) {
        for j in 0..8 {
            out[j] += -v[j];
        }
    }
    fn vjp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, w: &[f64]) {
        for j in 0..8 {
            out[j] += -w[j];
        }
    }
    fn jac(&self, out: &mut MatrixStorage<f64>, _u: &[f64], _p: &[f64], _t: f64) {
        for j in 0..8 {
            out.add(j, j, -1.0);
        }
    }
}

/// §2: a leaf whose operator's `block_diagonal` structure does not cover
/// the model state is refused when it builds, before its Jacobian storage
/// is filled, even though the leaf writes only the DOFs the structure
/// covers; an explicit leaf, which never forms the Jacobian, runs.
#[test]
fn a_block_structure_short_of_the_model_state_is_refused() {
    let problem = || ToyProblem {
        name: "short".into(),
        n: 12,
        param_names: vec![],
        p: vec![],
        u0: vec![1.0; 12],
        tspan: (0.0, 1.0),
        variables: (0..12).map(|j| format!("x{j}")).collect(),
        cells: None,
        operators: vec![Arc::new(Short) as Arc<dyn Operator<f64>>],
        maps: vec![],
        invariants: vec![],
        extents: Default::default(),
        algebraic: Default::default(),
        limits: Default::default(),
        abstols: Default::default(),
        switching: Default::default(),
        handed: Default::default(),
        shapes: Default::default(),
        initial_condition: None,
    };
    let rc = |leaf: Value| rc_model("short", leaf, 0.25, None);
    match RunSpec::with_problem(
        problem(),
        &rc(json!({"leaf": "short", "alg": "Rodas4", "dt": 0.05})),
        (0.0, 1.0),
        None,
    ) {
        Err(Error::Config(m)) => assert_eq!(
            m,
            "leaf root: operator short's block_diagonal structure covers 4·2 DOFs, but the \
             model state has 12 (operator-interface.md §2)"
        ),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("a block structure short of the model state was accepted"),
    }
    let s = RunSpec::with_problem(
        problem(),
        &rc(json!({"leaf": "short", "alg": "RK4", "dt": 0.05})),
        (0.0, 1.0),
        None,
    )
    .unwrap();
    let u1 = s
        .forward(&s.u0(), &s.problem.p)
        .unwrap()
        .final_state()
        .to_vec();
    assert!((u1[0] - (-1.0f64).exp()).abs() < 1e-6);
    assert_eq!(u1[8], 1.0);
}

/// A functional over `time` of a state the root leaf does not advance:
/// `B` is a constant of the transport leaf, so its part of the integral is
/// `Σ B·(t1 − t0)` per invocation, and its cotangent gains `t1 − t0`
/// (spec/adjoint.md §2.1; operator-interface.md §1).
#[test]
fn a_functional_over_time_of_states_the_leaf_does_not_advance() {
    let ctl = json!({"reltol": 1e-8, "abstol": 1e-10});
    for (what, sch) in [
        (
            "SSPRK43",
            json!({"leaf": "transport", "alg": "SSPRK43", "control": ctl}),
        ),
        (
            "Rodas4",
            json!({"leaf": "transport", "alg": "Rodas4", "dt": 0.005}),
        ),
    ] {
        let r = rc_model(
            "toy:advection_reaction",
            sch,
            0.01,
            Some(
                json!({"functional": {"sum": "B", "over": "time"}, "wrt": ["u0", "params:numeric"]}),
            ),
        );
        let s = RunSpec::<f64>::new(&r, (0.0, 0.02), None).unwrap();
        let u0 = s.u0();
        let p = s.problem.p.clone();
        let fwd = s.forward(&u0, &p).unwrap();
        let sum_b: f64 = u0[NC..].iter().sum();
        let j = s.functional_value(&fwd).unwrap();
        assert!(
            (j - 0.02 * sum_b).abs() <= 1e-14 * sum_b.abs().max(1.0),
            "{what}: J = {j}"
        );
        let g = s.gradient(&fwd, &p).unwrap();
        assert!(g.u0[..NC].iter().all(|&x| x == 0.0), "{what}: dJ/dA0");
        assert!(
            g.u0[NC..].iter().all(|&x| (x - 0.02).abs() < 1e-15),
            "{what}: dJ/dB0 = {:?}",
            &g.u0[NC..NC + 2]
        );
        for (o, k) in [
            (check_fd(&s, &fwd, &g, 1e-6, &[1e-3, 1e-4, 1e-5]), "fd"),
            (check_replay(&s, &fwd, &u0, &p), "replay"),
        ] {
            match o {
                Outcome::Pass(m) => println!("{what} {k}: {m}"),
                other => panic!("{what} {k}: {other:?}"),
            }
        }
    }
}

/// An operator over the four DOFs 8..12 of the 12-DOF `short` state,
/// `dense`: `x' = −2x`.
struct DenseTail;

impl Operator<f64> for DenseTail {
    fn name(&self) -> &str {
        "tail"
    }
    fn structure(&self) -> Structure {
        Structure::Dense
    }
    fn depends_on_t(&self) -> bool {
        false
    }
    fn linear_in_u(&self) -> bool {
        true
    }
    fn writes(&self) -> Vec<usize> {
        (8..12).collect()
    }
    fn provides(&self, call: Call) -> bool {
        matches!(call, Call::Rhs | Call::JvpU | Call::VjpU | Call::Jac)
    }
    fn rhs(&self, out: &mut [f64], u: &[f64], _p: &[f64], _t: f64) {
        for j in 8..12 {
            out[j] += -2.0 * u[j];
        }
    }
    fn jvp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, v: &[f64]) {
        for j in 8..12 {
            out[j] += -2.0 * v[j];
        }
    }
    fn vjp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, w: &[f64]) {
        for j in 8..12 {
            out[j] += -2.0 * w[j];
        }
    }
    fn jac(&self, out: &mut MatrixStorage<f64>, _u: &[f64], _p: &[f64], _t: f64) {
        for j in 8..12 {
            out.add(j, j, -2.0);
        }
    }
}

/// §2: a leaf that writes every DOF stores its Jacobian in its own
/// storage, the operators' common structure, so an operator whose
/// `block_diagonal` structure covers part of the state is not refused
/// there: with a `dense` operator the leaf is dense and runs.
#[test]
fn a_short_block_structure_runs_in_a_leaf_that_writes_every_dof() {
    let problem = ToyProblem {
        name: "short".into(),
        n: 12,
        param_names: vec![],
        p: vec![],
        u0: vec![1.0; 12],
        tspan: (0.0, 1.0),
        variables: (0..12).map(|j| format!("x{j}")).collect(),
        cells: None,
        operators: vec![
            Arc::new(Short) as Arc<dyn Operator<f64>>,
            Arc::new(DenseTail) as Arc<dyn Operator<f64>>,
        ],
        maps: vec![],
        invariants: vec![],
        extents: Default::default(),
        algebraic: Default::default(),
        limits: Default::default(),
        abstols: Default::default(),
        switching: Default::default(),
        handed: Default::default(),
        shapes: Default::default(),
        initial_condition: None,
    };
    let r = rc_model(
        "short",
        json!({"leaf": ["short", "tail"], "alg": "Rodas4", "dt": 0.05}),
        0.25,
        None,
    );
    let s = RunSpec::with_problem(problem, &r, (0.0, 1.0), None).unwrap();
    assert_eq!(s.schedule.leaves[0].structure, Structure::Dense);
    let u1 = s
        .forward(&s.u0(), &s.problem.p)
        .unwrap()
        .final_state()
        .to_vec();
    assert!((u1[0] - (-1.0f64).exp()).abs() < 1e-6, "{}", u1[0]);
    assert!((u1[8] - (-2.0f64).exp()).abs() < 1e-6, "{}", u1[8]);
}

/// An operator whose `structure_over` says the leaf is `block_diagonal`
/// with blocks that do not cover its state vector.
struct OverShort;

impl Operator<f64> for OverShort {
    fn name(&self) -> &str {
        "overshort"
    }
    fn structure(&self) -> Structure {
        Structure::Dense
    }
    fn structure_over(&self, _dofs: &[usize], _n_model: usize) -> Result<Structure, String> {
        Ok(Structure::BlockDiagonal { ncells: 1, n: 2 })
    }
    fn depends_on_t(&self) -> bool {
        false
    }
    fn linear_in_u(&self) -> bool {
        true
    }
    fn writes(&self) -> Vec<usize> {
        (0..4).collect()
    }
    fn provides(&self, call: Call) -> bool {
        matches!(call, Call::Rhs | Call::JvpU | Call::VjpU | Call::Jac)
    }
    fn rhs(&self, out: &mut [f64], u: &[f64], _p: &[f64], _t: f64) {
        for j in 0..4 {
            out[j] += -u[j];
        }
    }
    fn jvp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, v: &[f64]) {
        for j in 0..4 {
            out[j] += -v[j];
        }
    }
    fn vjp_u(&self, out: &mut [f64], _u: &[f64], _p: &[f64], _t: f64, w: &[f64]) {
        for j in 0..4 {
            out[j] += -w[j];
        }
    }
    fn jac(&self, out: &mut MatrixStorage<f64>, _u: &[f64], _p: &[f64], _t: f64) {
        for j in 0..4 {
            out.add(j, j, -1.0);
        }
    }
}

/// §2, §8.3: a leaf whose structure is `block_diagonal` with blocks that
/// do not cover its state vector is refused when it builds.
#[test]
fn a_block_leaf_structure_short_of_the_leaf_state_is_refused() {
    let problem = ToyProblem {
        name: "overshort".into(),
        n: 4,
        param_names: vec![],
        p: vec![],
        u0: vec![1.0; 4],
        tspan: (0.0, 1.0),
        variables: (0..4).map(|j| format!("x{j}")).collect(),
        cells: None,
        operators: vec![Arc::new(OverShort) as Arc<dyn Operator<f64>>],
        maps: vec![],
        invariants: vec![],
        extents: Default::default(),
        algebraic: Default::default(),
        limits: Default::default(),
        abstols: Default::default(),
        switching: Default::default(),
        handed: Default::default(),
        shapes: Default::default(),
        initial_condition: None,
    };
    let r = rc_model(
        "overshort",
        json!({"leaf": "overshort", "alg": "Rodas4", "dt": 0.05}),
        0.25,
        None,
    );
    match RunSpec::with_problem(problem, &r, (0.0, 1.0), None) {
        Err(Error::Config(m)) => assert_eq!(
            m,
            "leaf root: its operators' block_diagonal structure covers 1·2 DOFs, but the \
             leaf's state vector has 4 (operator-interface.md §2, §8.3)"
        ),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("a block leaf structure short of the leaf's state was accepted"),
    }
}
