//! Switching surfaces of `ifelse` predicates (spec/methods.md §16) on the
//! toy problems of spec/toy-problems.md §1.12, as
//! julia/EarthSciIntegrator.jl/test/switching.jl tests them: issue #81's
//! sliding mode, its control that crosses once, and a trajectory that
//! leaves the surface it slides on.

use earthsci_integrator::conformance::{check_fd, check_replay, Outcome};
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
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
    run_with(case, alg, "", |_| {})
}

/// The plan of the case's run config with its method replaced by `alg`
/// and `edit` applied, in a directory named for the case, `alg` and `tag`.
fn plan_case(case: &str, alg: &str, tag: &str, edit: impl Fn(&mut Value)) -> PathBuf {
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
        .join(format!("{case}__{alg}{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    edit(&mut rc);
    if let Some(m) = rc.get("model_json").cloned() {
        let p = dir.join("model.esm");
        std::fs::write(&p, serde_json::to_string(&m).unwrap()).unwrap();
        rc["model"] = p.to_str().unwrap().into();
        rc.as_object_mut().unwrap().remove("model_json");
    }
    let rcp = dir.join("run.json");
    std::fs::write(&rcp, serde_json::to_string(&rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&rcp, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{case}/{alg}: plan: {e}"));
    out
}

/// As [`run_cells`], with `edit` applied to the run config.
fn run_with(
    case: &str,
    alg: &str,
    tag: &str,
    edit: impl Fn(&mut Value),
) -> (Vec<(f64, Vec<f64>)>, Outcome) {
    let out = plan_case(case, alg, tag, edit);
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
        .forward_with_history(&u0, &p)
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
            writeln!(f, "{case}{tag} {alg} {t:?} {}", bits.join(" ")).unwrap();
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
        // The sliding solution stays on the surface (spec/toy-problems.md
        // §1.12: BackwardEuler has the issue's checks only).
        if METHODS.contains(&alg) {
            for t in [100.0, 150.0, 200.0] {
                assert!((at(&xs, t) - 1.0).abs() <= 1e-8, "{alg} at {t}: {xs:?}");
            }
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

/// A located crossing's event step is sized by its bracket, not the
/// controller, and is not held to `dtmin` (spec/methods.md §16.6): issue
/// #81's sliding mode with `dtmin` set, over invocations that start on the
/// surface, slides as without it.
#[test]
fn event_steps_ignore_dtmin() {
    for alg in METHODS {
        let (xs, rep) = run_with("slide", alg, "_dtmin", |rc| {
            rc["step"]["dt"] = 10.into();
            rc["schedule"]["control"]["dtmin"] = 1e-6.into();
        });
        for (t, x) in &xs {
            let want = exact("slide", *t);
            assert!(
                (x[0] - want).abs() <= 1e-7 * want.max(1.0),
                "{alg} at {t}: {x:?} vs {want}"
            );
        }
        assert!(matches!(rep, Outcome::Pass(_)), "{alg}: replay {rep:?}");
    }
}

/// `switch_cells` (written per cell in a `faq`, or elementwise) with arms
/// that read the state, `a − k x` below the threshold and `c t − b − 2k x`
/// above it, so that its Jacobian and time-derivative documents keep the
/// comparison, in the planner's own forms.
fn with_state_arms(case: &str) -> impl Fn(&mut Value) {
    let src = conformance()
        .join("toys")
        .join(format!("switch_{case}.esm"));
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(src).unwrap()).unwrap();
    let elementwise = case == "cells_elementwise";
    let x = if elementwise {
        json!("x")
    } else {
        json!({"op": "index", "args": ["x", "i"]})
    };
    let e = if elementwise {
        &mut doc["models"]["M"]["equations"][0]["rhs"]
    } else {
        &mut doc["models"]["M"]["equations"][0]["rhs"]["values"][0]["expr"]
    };
    assert_eq!(e["op"], "ifelse");
    let a1 = e["args"][1].take();
    e["args"][1] = json!({"op": "-", "args": [a1, {"op": "*", "args": ["k", x]}]});
    let a2 = e["args"][2].take();
    e["args"][2] =
        json!({"op": "-", "args": [a2, {"op": "*", "args": [2, {"op": "*", "args": ["k", x]}]}]});
    doc["models"]["M"]["variables"]["k"] =
        json!({"type": "parameter", "units": "1/s", "default": 1e-4});
    move |rc: &mut Value| rc["model_json"] = doc.clone()
}

/// The Jacobian and time derivative a Rosenbrock leaf evaluates follow the
/// held side of each surface (spec/methods.md §16.2), whichever side the
/// state is on, with the comparison written per cell in a `faq` or
/// elementwise (which the planner's derived documents write as a `faq`).
#[test]
fn derivatives_follow_the_held_side() {
    use earthsci_integrator::operator::MatrixStorage;
    for case in ["cells", "cells_elementwise"] {
        let out = plan_case(case, "Rodas4", "_arms", with_state_arms(case));
        let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{case}: load: {e}"));
        let js = lp.state_dofs["M.x"].clone();
        let pb = &lp.problem;
        let op = &pb.operators[0];
        let n = pb.n;
        let (k, c) = (1e-4, [0.0, 0.0, 1e-4, 0.0]);
        // x = 0, below every threshold: g < 0.
        let u = vec![0.0; n];
        for (shift, below) in [
            (None, true),
            (Some(f64::INFINITY), true),
            (Some(f64::NEG_INFINITY), false),
        ] {
            let mut p = pb.p.clone();
            if let Some(s) = shift {
                p.extend([s; 4]);
            }
            let mut jm = MatrixStorage::Dense {
                n,
                data: vec![0.0; n * n],
            };
            op.jac(&mut jm, &u, &p, 50.0);
            let MatrixStorage::Dense { data, .. } = &jm else {
                unreachable!()
            };
            let mut ft = vec![0.0; n];
            op.ft(&mut ft, &u, &p, 50.0);
            for (cell, &j) in js.iter().enumerate() {
                let want_j = if below { -k } else { -2.0 * k };
                let want_t = if below { 0.0 } else { c[cell] };
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
                assert!(
                    close(data[j * n + j], want_j),
                    "{case} {shift:?} cell {cell}: J {} vs {want_j}",
                    data[j * n + j]
                );
                assert!(
                    close(ft[j], want_t),
                    "{case} {shift:?} cell {cell}: f_t {} vs {want_t}",
                    ft[j]
                );
            }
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

/// The end values of `M.c`, `M.d`, `M.e` and `M.f` of the `zero_side`
/// plan fixture's case `case` (issue #136, D180), its method replaced by
/// `alg` when given, and its replay's outcome.
fn zero_side(case: &str, alg: Option<&str>) -> (Vec<f64>, Outcome) {
    let src = conformance().join("plans/fixtures/zero_side");
    let mut rc: Value = serde_json::from_str(
        &std::fs::read_to_string(src.join(format!("{case}.run.json"))).unwrap(),
    )
    .unwrap();
    rc["model"] = src.join("model.esm").to_str().unwrap().into();
    if let Some(alg) = alg {
        rc["schedule"]["alg"] = alg.into();
        if alg != "Tsit5" {
            rc["schedule"]["jacobian"] = "symbolic".into();
            rc["schedule"]["linsolve"] = "dense_lu".into();
        }
    }
    let tag = alg.unwrap_or("");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("switching")
        .join(format!("zero_side__{case}{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rcp = dir.join("run.json");
    std::fs::write(&rcp, serde_json::to_string(&rc).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&rcp, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("zero_side/{case}{tag}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("zero_side/{case}{tag}: load: {e}"));
    let js: Vec<usize> = ["M.c", "M.d", "M.e", "M.f"]
        .iter()
        .map(|v| lp.state_dofs[*v][0])
        .collect();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("zero_side/{case}{tag}: run spec: {e}"));
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let fwd = spec
        .forward_with_history(&u0, &p)
        .unwrap_or_else(|e| panic!("zero_side/{case}{tag}: forward: {e}"));
    let end = &fwd.outputs.last().unwrap().1;
    let xs = js.iter().map(|&j| end[j]).collect();
    (xs, check_replay(&spec, &fwd, &u0, &p))
}

/// Issue #136 (D180): a comparison exactly at 0 starts on the side it
/// takes there as written. `s > 0` and its flipped form `0 < s` are false
/// at `s = 0` and `q >= 0` true, as a fixed-step leaf, which locates no
/// surfaces, evaluates them; `s >= 0` is a cell of the site of `s > 0` and
/// takes that site's side.
#[test]
fn zero_starts_on_the_side_as_written() {
    let close = |x: &[f64], want: [f64; 4]| x.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12);
    let (x, _) = zero_side("forward_euler", None);
    assert!(close(&x, [1.0, 2.0, 1.0, 2.0]), "ForwardEuler: {x:?}");
    for alg in ["Tsit5", "TRBDF2", "Kvaerno4", "Rodas4", "BackwardEuler"] {
        let (x, rep) = zero_side("tsit5", Some(alg));
        assert!(close(&x, [1.0, 2.0, 1.0, 1.0]), "{alg}: {x:?}");
        assert!(matches!(rep, Outcome::Pass(_)), "{alg}: replay {rep:?}");
    }
}

/// A site's zero side is its first comparison's (D180): `0 < M.s` and
/// `M.s >= 0` are cells of the site of `M.s > 0`.
#[test]
fn zero_side_of_a_site_is_its_first_comparisons() {
    use earthsci_integrator::switching::{discover, zero_side};
    let eq = |x: &str, op: &str, a: Value, b: Value| {
        json!({"lhs": {"op": "D", "args": [x], "wrt": "t"},
               "rhs": {"op": "ifelse", "args": [{"op": op, "args": [a, b]}, 1.0, 0.0]}})
    };
    let var = json!({"type": "unknown", "default": 0.0});
    let vars: serde_json::Map<String, Value> = ["s", "q", "c", "d", "e", "f", "h"]
        .iter()
        .map(|v| (v.to_string(), var.clone()))
        .collect();
    // `M.s` and `M.q` are states that stay 0.
    let still = |x: &str| json!({"lhs": {"op": "D", "args": [x], "wrt": "t"}, "rhs": 0.0});
    let doc = json!({"models": {"M": {"variables": vars, "equations": [
        still("M.s"),
        still("M.q"),
        eq("M.c", ">", json!("M.s"), json!(0.0)),
        eq("M.d", ">=", json!("M.q"), json!(0.0)),
        eq("M.e", "<", json!(0.0), json!("M.s")),
        eq("M.f", ">=", json!("M.s"), json!(0.0)),
        eq("M.h", "<=", json!("M.h"), json!(1.0)),
    ]}}});
    let found: Vec<(Value, i8)> = discover(&doc).into_iter().map(|s| (s.a, s.zero)).collect();
    assert_eq!(
        found,
        vec![(json!("M.s"), -1), (json!("M.q"), 1), (json!("M.h"), -1)]
    );
    assert_eq!([">", "<=", ">=", "<"].map(zero_side), [-1, -1, 1, 1]);
}

/// D266: a site whose operands read no state, directly or through
/// observeds, is state-free; `t` alone does not make it read one, and a
/// declared variable that is neither a parameter nor given by an equation
/// is taken to be a state.
#[test]
fn a_site_reads_a_state_or_is_a_function_of_t_and_data() {
    use earthsci_integrator::switching::discover;
    let eq = |x: &str, op: &str, a: Value, b: Value| {
        json!({"lhs": {"op": "D", "args": [x], "wrt": "t"},
               "rhs": {"op": "ifelse", "args": [{"op": op, "args": [a, b]}, 1.0, 0.0]}})
    };
    let mut vars: serde_json::Map<String, Value> =
        ["s", "o", "r", "a", "b", "c", "d", "e", "f", "g", "u"]
            .iter()
            .map(|v| (v.to_string(), json!({"type": "unknown", "default": 0.0})))
            .collect();
    vars.insert("k".into(), json!({"type": "parameter", "default": 0.0}));
    let mul = |a: &str, b: &str| json!({"op": "*", "args": [a, b]});
    let doc = json!({"models": {"M": {"variables": vars, "equations": [
        {"lhs": {"op": "D", "args": ["M.s"], "wrt": "t"}, "rhs": 1.0},
        // `M.o` is fed by a parameter and `t`, `M.r` by a state.
        {"lhs": "M.o", "rhs": mul("M.k", "t")},
        {"lhs": "M.r", "rhs": mul("M.s", "t")},
        eq("M.a", ">", json!("M.o"), json!(0.0)),
        eq("M.b", ">=", json!("t"), json!(1.0)),
        eq("M.c", "<", json!("M.k"), json!("t")),
        eq("M.d", ">", json!("M.r"), json!(0.0)),
        eq("M.e", ">", json!("M.s"), json!("M.o")),
        // `M.u` is declared, not a parameter, and has no equation.
        eq("M.f", ">", json!({"op": "+", "args": ["M.u", "t"]}), json!(0.0)),
    ]}}});
    let found: Vec<(Value, bool)> = discover(&doc)
        .into_iter()
        .map(|s| (s.a, s.state_free))
        .collect();
    assert_eq!(
        found,
        vec![
            (json!("M.o"), true),
            (json!("t"), true),
            (json!("M.k"), true),
            (json!("M.r"), false),
            (json!("M.s"), false),
            (json!({"op": "+", "args": ["M.u", "t"]}), false),
        ]
    );
}

#[test]
fn state_free_discovery_reuses_shared_observed_dependencies() {
    use earthsci_integrator::switching::discover;

    let mut vars = serde_json::Map::new();
    let mut eqs = Vec::new();
    for i in 0..=35 {
        let name = format!("q{i}");
        vars.insert(name.clone(), json!({"type": "unknown", "shape": ["cell"]}));
        let rhs = if i == 0 {
            json!("t")
        } else {
            let prev = format!("M.q{}", i - 1);
            json!({"op": "+", "args": [prev, prev]})
        };
        eqs.push(json!({"lhs": format!("M.{name}"), "rhs": rhs}));
    }
    for i in 0..2 {
        let name = format!("x{i}");
        vars.insert(name.clone(), json!({"type": "unknown", "shape": ["cell"]}));
        let operand = json!({"op": "+", "args": ["t", {"op": "index", "args": ["M.q35", "i"]}]});
        eqs.push(json!({
            "lhs": {"op": "D", "args": [format!("M.{name}")], "wrt": "t"},
            "rhs": {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, 2]},
                "expr": {"op": "ifelse", "args": [{"op": ">", "args": [operand, i]}, 1, 0]}}
        }));
    }
    let doc = json!({"models": {"M": {"variables": vars, "equations": eqs}}});
    let sites = discover(&doc);
    assert_eq!(sites.len(), 2);
    assert!(sites.iter().all(|s| s.cells() == 2 && s.state_free));
}

#[test]
fn zero_start_resolves_outgoing_modes_before_checking_sliding() {
    let out = plan_case("slide", "Rodas4", "_zero_start", |rc| {
        rc["model"] = conformance()
            .join("toys/switch_zero_start.esm")
            .to_str()
            .unwrap()
            .into();
        rc["operators"]["f"] = json!({"select": {"components": "F"}});
        rc["schedule"]["frozen"] = json!(["f"]);
        rc["step"]["dt"] = 1.into();
    });
    let lp = load_plan::<f64>(&out).unwrap();
    let names = ["M.x", "M.y", "M.c", "M.n", "F.d"];
    let dofs = names.map(|name| lp.state_dofs[name][0]);
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let fwd = spec.forward_with_history(&u0, &p).unwrap();
    let u = &fwd.outputs.last().unwrap().1;
    // The outgoing y mode makes x cross rather than slide. The active
    // comparison of s wins over the frozen one. NaN keeps its old side.
    for ((name, j), want) in names.into_iter().zip(dofs).zip([2.0, 2.0, 0.0, 2.0, 2.0]) {
        assert!((u[j] - want).abs() <= 1e-12, "{name}: {}", u[j]);
    }
    assert!(matches!(
        check_replay(&spec, &fwd, &u0, &p),
        Outcome::Pass(_)
    ));
}

/// The gradient of the case's run config with its method replaced by `alg`
/// and the adjoint `J = mean(x(200))` with respect to `u0` and `M`'s
/// parameters, the model replaced by `model` when given: `(J, ∂J/∂u0,
/// ∂J/∂p by name)`, after the frozen-tape central differences (when `fd`)
/// and the replay check pass.
#[allow(clippy::type_complexity)]
fn switching_gradient(
    case: &str,
    alg: &str,
    model: Option<Value>,
    fd: bool,
) -> Result<(f64, Vec<f64>, std::collections::BTreeMap<String, f64>), String> {
    let tag = if model.is_some() {
        "_time_adjoint"
    } else {
        "_adjoint"
    };
    let out = plan_case(case, alg, tag, |rc| {
        rc["adjoint"] =
            json!({"functional": {"mean": "M.x", "over": "final"}, "wrt": ["u0", "params:M.*"]});
        if alg == "Rodas4" {
            rc["schedule"]["linsolve"] = "dense_lu".into();
        }
        if case == "cells" {
            rc["schedule"]["control"]["reltol"] = json!(1e-10);
            rc["schedule"]["control"]["abstol"] = json!(1e-12);
        }
        if let Some(m) = &model {
            rc["model_json"] = m.clone();
        }
    });
    let spec = switching_adjoint_spec(&out)?;
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let run = spec.forward(&u0, &p).map_err(|e| e.to_string())?;
    let g = spec.gradient(&run, &p).map_err(|e| e.to_string())?;
    if std::env::var("SWDBG").is_ok() {
        eprintln!(
            "{case}/{alg}: J {} u0 {:?} p {:?} {:?}",
            g.functional, g.u0, spec.problem.param_names, g.p
        );
        for r in &run.tape.records {
            eprintln!("{r:?}");
        }
    }
    if fd && std::env::var("SWDBG").is_err() {
        let o = check_fd(&spec, &run, &g, 1e-6, &[1e-3, 1e-4, 1e-5]);
        assert!(matches!(o, Outcome::Pass(_)), "{case}/{alg} fd: {o:?}");
    }
    let o = check_replay(&spec, &run, &u0, &p);
    assert!(matches!(o, Outcome::Pass(_)), "{case}/{alg} replay: {o:?}");
    let names = spec.problem.param_names.clone();
    Ok((g.functional, g.u0, names.into_iter().zip(g.p).collect()))
}

fn switching_adjoint_spec(out: &Path) -> Result<RunSpec<f64>, String> {
    let lp = load_plan::<f64>(out).map_err(|e| e.to_string())?;
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    let rcrun = earthsci_integrator::config::RunConfig::from_value(&json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"],
        "adjoint": {"functional": {"mean": "M.x", "over": "final"}, "wrt": ["u0", "params:M.*"]},
    }))
    .map_err(|e| e.to_string())?;
    RunSpec::<f64>::with_problem(lp.problem, &rcrun, lp.tspan, None).map_err(|e| e.to_string())
}

/// The adjoint of a switching leaf holds each step's mode
/// (spec/methods.md §16.7, D254), as julia/EarthSciIntegrator.jl/test/
/// switching.jl tests it.
#[test]
fn adjoint_holds_each_steps_mode() {
    // A switch on time alone, x' = -a x before t = 75 and -10 a x after:
    // the crossing depends on neither the state nor the parameters, so the
    // frozen-tape gradient is the gradient, J = x(200) = exp(-1325 a).
    let mut model: Value = serde_json::from_str(
        &std::fs::read_to_string(conformance().join("toys/switch_cross.esm")).unwrap(),
    )
    .unwrap();
    let m = &mut model["models"]["M"];
    m["variables"]["x"]["default"] = 1.0.into();
    m["variables"]["a"]["default"] = 0.001.into();
    m["equations"][0]["rhs"] = json!({"op": "ifelse", "args": [
        {"op": "<", "args": ["t", 75]},
        {"op": "*", "args": [-1, "a", "x"]},
        {"op": "*", "args": [-10, "a", "x"]}
    ]});
    for alg in ["TRBDF2", "Rodas4"] {
        let (j, u0, p) = switching_gradient("cross", alg, Some(model.clone()), true)
            .unwrap_or_else(|e| panic!("time/{alg}: {e}"));
        let want = (-1325.0f64 * 0.001).exp();
        assert!(
            ((j - want) / want).abs() < 1e-5,
            "time/{alg}: J {j} vs {want}"
        );
        assert!(
            ((p["M.a"] + 1325.0 * j) / (1325.0 * j)).abs() < 1e-5,
            "time/{alg}: {p:?}"
        );
        assert!(((u0[0] - j) / j).abs() < 1e-6, "time/{alg}: {u0:?}");
        assert_eq!(p["M.x_c"], 0.0);
    }
    // A crossing of the state, x' = a below x_c and 10 a above, from 0:
    // the located step is held, so ∂J/∂a = 1100 (t* = 100 held), ∂J/∂x_c
    // = 0 and ∂J/∂x0 = 1.
    for alg in ["TRBDF2", "Rodas4"] {
        let (_, u0, p) = switching_gradient("cross", alg, None, false)
            .unwrap_or_else(|e| panic!("cross/{alg}: {e}"));
        assert!(
            ((p["M.a"] - 1100.0) / 1100.0).abs() < 1e-6,
            "cross/{alg}: {p:?}"
        );
        assert_eq!(p["M.x_c"], 0.0);
        assert_eq!(u0[0], 1.0);
    }
    // A step sliding on the surface combines both sides: refused.
    let e = switching_gradient("slide", "TRBDF2", None, false).expect_err("sliding adjoint");
    assert!(e.contains("sliding"), "{e}");
}

/// Scalar parameter products sum the derivatives of all cells, using the
/// pre-crossing coefficients at the crossing step's endpoint.
#[test]
fn adjoint_holds_mode_inside_parameter_reduction() {
    let mut model: Value = serde_json::from_str(
        &std::fs::read_to_string(conformance().join("toys/switch_cross.esm")).unwrap(),
    )
    .unwrap();
    model["index_sets"] = json!({"cell": {"kind": "interval", "size": 4}});
    let m = &mut model["models"]["M"];
    m["variables"]["x"]["shape"] = json!(["cell"]);
    m["variables"]["x"]["default"] = json!([1.0, 2.0, 3.0, 4.0]);
    m["variables"]["a"]["default"] = json!(0.001);
    m["variables"]["b"]["default"] = json!(0.002);
    m["equations"][0]["rhs"] = json!({
        "op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, 4]},
        "expr": {"op": "ifelse", "args": [
            {"op": "<", "args": ["t", 75]},
            {"op": "*", "args": [-1, "a", {"op": "index", "args": ["x", "i"]}]},
            {"op": "*", "args": [-1, "b", {"op": "index", "args": ["x", "i"]}]}
        ]}
    });
    let (j, _, p) = switching_gradient("cells", "TRBDF2", Some(model), true).unwrap();
    assert!((p["M.a"] / j + 75.0).abs() < 1e-4, "{p:?}");
    assert!((p["M.b"] / j + 125.0).abs() < 1e-4, "{p:?}");
}

#[test]
fn switching_adjoint_keeps_loaded_products() {
    let out = plan_case("cross", "Rodas4", "_removed_plan", |rc| {
        rc["adjoint"] =
            json!({"functional": {"mean": "M.x", "over": "final"}, "wrt": ["u0", "params:M.*"]});
    });
    let spec = switching_adjoint_spec(&out).unwrap();
    std::fs::remove_dir_all(out).unwrap();
    let p = &spec.problem.p;
    let run = spec.forward(&spec.u0(), p).unwrap();
    let g = spec.gradient(&run, p).unwrap();
    let a = spec
        .problem
        .param_names
        .iter()
        .position(|n| n == "M.a")
        .unwrap();
    assert!((g.p[a] - 1100.0).abs() < 1e-3, "{:?}", g.p);
}
