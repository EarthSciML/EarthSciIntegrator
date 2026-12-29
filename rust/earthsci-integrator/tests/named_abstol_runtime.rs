//! Named absolute tolerances (spec/run-config.md §4.2) on toy_scaled_decay
//! (spec/toy-problems.md §1.23): `x` is `y` divided by a power of two at each
//! level and its tolerance is `y`'s divided by the same number, so every step
//! of `x` is `y`'s, bit for bit.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const CASES: [&str; 4] = ["leaf", "leaf_cell", "group_limits", "group_tolerance"];

fn conformance() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance")
}

/// The run of `case`, its config and model changed by `edit`.
fn load(case: &str, tag: &str, edit: impl Fn(&mut Value, &mut Value)) -> RunSpec<f64> {
    let read =
        |p: PathBuf| -> Value { serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap() };
    let mut run =
        read(conformance().join(format!("plans/fixtures/toy_scaled_decay/{case}.run.json")));
    let mut model = read(conformance().join("toys/scaled_decay.esm"));
    edit(&mut run, &mut model);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("named_abstol_runtime")
        .join(format!("{case}-{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    run["model"] = json!("model.esm");
    std::fs::write(dir.join("model.esm"), model.to_string()).unwrap();
    std::fs::write(dir.join("run.json"), run.to_string()).unwrap();
    let out = dir.join("plan");
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{case} {tag}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{case} {tag}: load: {e}"));
    RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{case} {tag}: {e}"))
}

/// `y` and `x·m` at every macro step's end, as bits, and the steps taken.
fn run(spec: &RunSpec<f64>) -> (Vec<u64>, Vec<u64>, (u64, u64)) {
    let r = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    let at = |name: &str| spec.problem.extents[name].0;
    let (x, y) = (at("Box.x"), at("Box.y"));
    let m = [1.0, 4.0, 1024.0];
    let (mut ys, mut xs) = (Vec::new(), Vec::new());
    for c in &r.checkpoints {
        for i in 0..6 {
            ys.push(c.u[y + i].to_bits());
            xs.push((c.u[x + i] * m[i / 2]).to_bits());
        }
    }
    (ys, xs, (r.accepted, r.rejected))
}

/// Every node's `abstol`, wherever the case gives it.
fn abstols(run: &mut Value, f: &mut dyn FnMut(&mut Value)) {
    for k in 0..2 {
        let node = &mut run["schedule"]["sequence"][k];
        for at in [
            "/control/abstol",
            "/subcycle/control/abstol",
            "/tolerance/abstol",
        ] {
            if let Some(v) = node.pointer_mut(at) {
                f(v);
            }
        }
    }
}

#[test]
fn a_scaled_state_takes_the_unscaled_steps() {
    for case in CASES {
        let (y, x, steps) = run(&load(case, "named", |_, _| {}));
        assert_eq!(y, x, "{case}");
        // One number for every level is another criterion.
        let (y1, x1, other) = run(&load(case, "number", |r, _| {
            abstols(r, &mut |v| {
                if !v.is_number() {
                    *v = json!(1e-6);
                }
            })
        }));
        assert_eq!(y, y1, "{case}");
        assert!(x1 != x && other != steps, "{case}: {steps:?} {other:?}");
    }
}

/// `Box.tol` made a multiple of the state, so its value differs at each
/// invocation and between the two rows' levels.
fn of_state(model: &mut Value, state: &str, less: f64) {
    let eqs = model["models"]["Box"]["equations"].as_array_mut().unwrap();
    let eq = eqs.iter_mut().find(|e| e["lhs"] == json!("tol")).unwrap();
    eq["rhs"]["expr"] = json!({"op": "-", "args": [
        {"op": "*", "args": ["a", {"op": "index", "args": [state, 1, "l"]}]}, less]});
}

#[test]
fn a_tolerance_may_depend_on_the_state() {
    for case in CASES {
        // Each of the two leaves in turn, with a tolerance that is `a` times
        // the state it is of: equal steps of `y` and of `x·m`.
        let of = |state: &'static str, node: usize| {
            let full = format!("Box.{state}");
            run(&load(case, state, move |r, m| {
                of_state(m, state, 0.0);
                let mut k = 0;
                abstols(r, &mut |v| {
                    *v = if k == node {
                        json!({ full.clone(): "Box.tol" })
                    } else {
                        // Tight enough for the smallest level of `x`: a
                        // looser one lets a step cross to where the exact
                        // solution leaves every bound.
                        json!([0.001, 1e-6][k])
                    };
                    k += 1;
                });
            }))
        };
        assert_eq!(of("y", 0).0, of("x", 1).1, "{case}");
    }
}

#[test]
fn a_value_that_is_not_positive_ends_the_run() {
    for case in CASES {
        let mut spec = load(case, "zero", |_, _| {});
        let a = spec
            .problem
            .param_names
            .iter()
            .position(|p| p == "Box.a")
            .unwrap();
        for bad in [0.0, f64::NAN, f64::INFINITY] {
            spec.problem.p[a] = bad;
            let e = spec
                .forward(&spec.u0(), &spec.problem.p)
                .err()
                .unwrap_or_else(|| panic!("{case}: {bad} ran"))
                .to_string();
            assert!(
                e.contains("InvalidTolerance")
                    && (case != "group_tolerance" || e.contains("subcycle scaled_groups"))
                    && e.contains("absolute tolerance Box.tol")
                    && e.contains("at Box.x[1, 1]"),
                "{case}: {e}"
            );
        }
        // `y[1, l]` falls through 0.9 within the first macro step: its first
        // value holds until then, and the next invocation refuses the other.
        let spec = load(case, "falls", |r, m| {
            of_state(m, "y", 0.0009);
            abstols(r, &mut |v| {
                if !v.is_number() {
                    *v = json!({ "Box.x": "Box.tol" });
                }
            });
            // `x` first, so that its tolerance reads `y` at the step's start.
            r["schedule"]["sequence"].as_array_mut().unwrap().reverse();
        });
        let e = spec
            .forward(&spec.u0(), &spec.problem.p)
            .err()
            .unwrap_or_else(|| panic!("{case}: ran"))
            .to_string();
        assert!(e.contains("at t = 0.5"), "{case}: {e}");
    }
}

#[test]
fn tolerance_reads_invocation_bindings() {
    for case in ["leaf", "leaf_cell", "group_limits"] {
        for kind in ["node", "macro"] {
            let spec = load(case, kind, |r, m| {
                m["models"]["Box"]["variables"]["a"]["default"] = json!(0.0);
                let node = &mut r["schedule"]["sequence"][1];
                let leaf = if case == "group_limits" {
                    &mut node["subcycle"]
                } else {
                    node
                };
                leaf["bind_dt"] = json!({"Box.a": kind});
            });
            run(&spec);
        }
    }
}

#[test]
fn gather_only_the_selected_tolerance_levels() {
    let spec = load("group_tolerance", "selection", |_, _| {});
    let u = spec.u0();
    let values = spec.problem.abstols["Box.tol"]
        .selected_values(&|j| u[j], u.len(), &spec.problem.p, 0.0, &[2, 0])
        .unwrap();
    assert_eq!(values, [0.001 / 1024.0, 0.001]);
}
