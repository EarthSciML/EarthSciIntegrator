//! A loaded plan run with the caller's values (D218, D229): a model may leave
//! a state's starting value to each run, and a run is refused a value for a
//! parameter the documents baked into their build.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Plan `model` under `name` with one adaptive leaf over every term and
/// fixed macro steps of 0.5 over [0, 1], and return the plan's directory.
fn planned(name: &str, model: &Value, configure: impl FnOnce(&mut Value)) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("run_values_{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
    let mut rc = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "time": {"start": 0, "end": 1},
        "step": {"dt": 0.5},
        "operators": {"terms": {"select": {"locality": ["pointwise"]}}},
        "schedule": {"leaf": "terms", "alg": "auto",
                     "control": {"reltol": 1e-10, "abstol": 1e-14}},
    });
    configure(&mut rc);
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap_or_else(|e| panic!("plan {name}: {e}"));
    dir.join("plan")
}

/// `x' = -k x`, `y' = x`, `y` with no `default`.
#[test]
fn a_state_with_no_default_starts_from_each_runs_value() {
    let model = json!({
        "esm": "2.3.0",
        "metadata": {"name": "unset"},
        "models": {"M": {
            "variables": {
                "x": {"type": "unknown", "default": 1.0},
                "y": {"type": "unknown"},
                "k": {"type": "parameter", "default": 2.0},
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                 "rhs": {"op": "*", "args": [-1, "k", "x"]}},
                {"lhs": {"op": "D", "args": ["y"], "wrt": "t"}, "rhs": "x"},
            ],
        }},
    });
    let lp = load_plan::<f64>(&planned("unset", &model, |_| {})).unwrap();
    let (ix, iy) = (lp.state_dofs["M.x"][0], lp.state_dofs["M.y"][0]);
    // The runtime's own initial state leaves it unset.
    assert_eq!(lp.problem.u0[ix], 1.0);
    assert!(lp.problem.u0[iy].is_nan(), "{:?}", lp.problem.u0);
    // A run's defaults give it.
    let defaults = json!({"M.y": 3.0}).as_object().unwrap().clone();
    let u0 = lp
        .initial
        .as_ref()
        .unwrap()
        .with_defaults(&defaults)
        .unwrap();
    assert_eq!((u0[ix], u0[iy]), (1.0, 3.0));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let fwd = spec.forward(&u0, &spec.problem.p).unwrap();
    let (t, u) = fwd.outputs.last().unwrap();
    assert_eq!(*t, 1.0);
    let want = 3.0 + (1.0 - (-2.0f64).exp()) / 2.0;
    assert!((u[iy] - want).abs() < 1e-8, "{} vs {want}", u[iy]);
}

#[test]
fn a_run_supplies_nested_array_defaults_and_requires_even_held_states() {
    let model = json!({
        "esm": "2.3.0",
        "metadata": {"name": "unset_nested_array"},
        "index_sets": {"cell": {"kind": "interval", "size": 2}},
        "models": {"M": {
            "variables": {"held": {"type": "unknown"}},
            "equations": [{"lhs": {"op": "D", "args": ["held"], "wrt": "t"}, "rhs": 0.0}],
            "subsystems": {"S": {
                "variables": {"x": {"type": "unknown", "shape": ["cell"]}},
                "equations": [{
                    "lhs": {"op": "faq", "args": [], "output_idx": ["i"],
                        "ranges": {"i": {"from": "cell"}},
                        "expr": {"op": "D", "args": [{"op": "index", "args": ["x", "i"]}], "wrt": "t"}},
                    "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                        "ranges": {"i": {"from": "cell"}}, "expr": 1.0}
                }],
            }},
        }},
    });
    let lp = load_plan::<f64>(&planned("unset_nested_array", &model, |rc| {
        rc["schedule"] = json!({"leaf": "terms", "alg": "ForwardEuler", "dt": "step"});
    }))
    .unwrap();
    let x = lp.state_dofs["M.S.x"].clone();
    let held = lp.state_dofs["M.held"][0];
    assert!(x.iter().all(|&i| lp.problem.u0[i].is_nan()));
    let defaults = json!({"M.S.x": [2.0, 4.0]});
    let mut u0 = lp
        .initial
        .as_ref()
        .unwrap()
        .with_defaults(defaults.as_object().unwrap())
        .unwrap();
    assert_eq!([u0[x[0]], u0[x[1]]], [2.0, 4.0]);
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let Err(err) = spec.forward(&u0, &spec.problem.p).map(|_| ()) else {
        panic!("the held state still needs an initial value");
    };
    assert!(
        err.to_string().contains("no starting value for M.held"),
        "{err}"
    );
    u0[held] = 7.0;
    let run = spec.forward(&u0, &spec.problem.p).unwrap();
    let y = &run.outputs.last().unwrap().1;
    assert_eq!([y[x[0]], y[x[1]], y[held]], [3.0, 5.0, 7.0]);
}

/// A join keyed on `offset + k`: EarthSciAST bakes `offset` into the build,
/// so a run given another `offset` is refused, naming it, and a run given
/// another value of a parameter no key reads runs.
#[test]
fn a_run_is_refused_another_value_of_a_baked_parameter() {
    let model = json!({
        "esm": "2.3.0",
        "metadata": {"name": "baked"},
        "index_sets": {"rows": {"kind": "interval", "size": 4},
                       "keys": {"kind": "interval", "size": 2}},
        "models": {"M": {
            "variables": {
                "offset": {"type": "parameter", "default": 0.0},
                "rate": {"type": "parameter", "default": 1.0},
                "row_key": {"type": "parameter", "shape": ["rows"],
                            "default": [1.0, 2.0, 1.0, 2.0]},
                "want": {"type": "unknown", "shape": ["keys"]},
                "total": {"type": "unknown", "shape": ["keys"]},
                "acc": {"type": "unknown", "shape": ["keys"], "default": 0.0},
                "next_offset": {"type": "unknown"},
            },
            "equations": [
                {"lhs": "next_offset", "rhs": 1.0},
                {"lhs": "want", "rhs": {"op": "faq", "args": [], "output_idx": ["k"],
                    "ranges": {"k": {"from": "keys"}}, "expr": {"op": "+", "args": ["k", "offset"]}}},
                {"lhs": "total", "rhs": {"op": "faq", "args": [], "semiring": "sum_product",
                    "output_idx": ["k"], "ranges": {"k": {"from": "keys"}, "r": {"from": "rows"}},
                    "join": [{"on": [["want", "row_key"]]}], "expr": "rate"}},
                {"lhs": {"op": "faq", "args": [], "output_idx": ["k"], "ranges": {"k": {"from": "keys"}},
                         "expr": {"op": "D", "args": [{"op": "index", "args": ["acc", "k"]}], "wrt": "t"}},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["k"], "ranges": {"k": {"from": "keys"}},
                         "expr": {"op": "index", "args": ["total", "k"]}}},
            ],
        }},
    });
    // Step forcing can update rate but must preserve the baked join key.
    let host = json!({
        "esm": "2.6.0", "metadata": {"name":"Host"},
        "index_sets": {"x":{"kind":"interval","size":2}},
        "models": {"M":{"ref":"./cell.esm","model":"M","lift_over":["x"]}}
    });
    let dir = planned("lifted_baked", &host, |rc| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("run_values_lifted_baked");
        std::fs::write(dir.join("cell.esm"), model.to_string()).unwrap();
        rc["esm_integrator"] = json!("0.2.0");
        rc["lifts"] = json!("recorded");
    });
    use earthsci_integrator::lifted::{load_lifted_plan, LiftedSpec};
    let lifted = load_lifted_plan::<f64>(&dir, &Default::default()).unwrap();
    let lifted = LiftedSpec::new(lifted, None).unwrap();
    let mut steps = json!(vec![vec![json!({"M.rate":2,"M.offset":0}); 2]; 2]);
    lifted.forward_steps(&steps).unwrap();
    steps[1][1]["M.offset"] = json!(1);
    let err = lifted.forward_steps(&steps).err().unwrap().to_string();
    assert!(err.contains("M.offset"), "{err}");

    let lp = load_plan::<f64>(&planned("baked", &model, |_| {})).unwrap();
    let names: Vec<String> = lp.problem.param_names.clone();
    let at = |n: &str| {
        names
            .iter()
            .position(|x| x == n)
            .unwrap_or_else(|| panic!("{n} in {names:?}"))
    };
    let (offset, rate) = (at("M.offset"), at("M.rate"));
    let mut spec =
        RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let u0 = spec.u0();

    let mut p = spec.problem.p.clone();
    p[rate] = 2.0;
    assert!(
        spec.forward(&u0, &p).is_ok(),
        "a parameter no key reads runs"
    );

    let mut p = spec.problem.p.clone();
    p[offset] = 1.0;
    let Err(err) = spec.forward(&u0, &p).map(|_| ()) else {
        panic!("a run with another baked value must be refused");
    };
    let err = err.to_string();
    assert!(err.contains("M.offset") && err.contains("D229"), "{err}");

    spec.problem.p[offset] = 1.0;
    let Err(err) = spec.forward(&u0, &spec.problem.p).map(|_| ()) else {
        panic!("editing the default vector cannot change the build value");
    };
    assert!(err.to_string().contains("M.offset"), "{err}");

    let lp = load_plan::<f64>(&planned("baked_map", &model, |rc| {
        rc["operators"]["set_offset"] = json!({"map": {"M.offset": "M.next_offset"}});
        let leaf = rc["schedule"].clone();
        rc["schedule"] = json!({"sequence": [{"map": "set_offset"}, leaf]});
    }))
    .unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let Err(err) = spec.forward(&spec.u0(), &spec.problem.p).map(|_| ()) else {
        panic!("a map cannot substitute a baked value");
    };
    assert!(err.to_string().contains("M.offset"), "{err}");

    // The kept document can also be used by a plan with only a map.
    let mut model = model;
    model["models"]["M"]["equations"][3]["rhs"] = json!(0.0);
    let lp = load_plan::<f64>(&planned("baked_map_only", &model, |rc| {
        rc["operators"] = json!({"set_acc": {"map": {"M.acc": "M.total"}}});
        rc["schedule"] = json!({"map": "set_acc"});
    }))
    .unwrap();
    assert!(lp.problem.operators.is_empty());
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let u0 = spec.u0();
    spec.forward(&u0, &spec.problem.p).unwrap();
    let mut p = spec.problem.p.clone();
    assert_eq!(spec.problem.param_names[offset], "M.offset");
    p[offset] = 1.0;
    let Err(err) = spec.forward(&u0, &p).map(|_| ()) else {
        panic!("a map-only plan must check the kept document's baked values");
    };
    let err = err.to_string();
    assert!(
        err.contains("M.offset") && err.contains("derived/kept.esm"),
        "{err}"
    );
}
