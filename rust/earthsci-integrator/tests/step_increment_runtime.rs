use earthsci_integrator::algebraic::SolveMethod;
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::{load_plan, load_plan_with_array_inputs};
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::serve::Server;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options, PlanError};
use serde_json::{json, Value};
use std::path::Path;

const FIXTURE: &str = "../../tests/conformance/plans/fixtures/step_increment";

#[test]
fn served_increment_bindings_need_no_host_array_names() {
    for array in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let mut model = json!({
            "esm": "2.4.0",
            "metadata": {"name": "increments"},
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "default": 1},
                    "y": {"type": "unknown", "default": 3},
                    "a": {"type": "parameter", "default": 0}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "x"},
                    {"lhs": {"op": "D", "args": ["y"], "wrt": "t"}, "rhs": "a"}
                ]
            }},
            "solver": {"time_span": {"start": 0, "end": 1}}
        });
        if array {
            model["index_sets"] = json!({"cell": {"kind": "interval", "size": 2}});
            for name in ["x", "y", "a"] {
                model["models"]["M"]["variables"][name]["shape"] = json!(["cell"]);
            }
        }
        let config = json!({
            "esm_integrator": "0.1.0",
            "model": "model.esm",
            "operators": {
                "grow": {"select": {"variables": "M.x"}},
                "read": {"select": {"variables": "M.y"}}
            },
            "step": {"dt": 1},
            "schedule": {"sequence": [
                {"leaf": "grow", "id": "growth", "alg": "ForwardEuler", "dt": "step"},
                {"leaf": "read", "alg": "ForwardEuler", "dt": "step",
                 "uses_increment": [{"from": "growth", "states": {"M.a": "M.x"}}]}
            ]}
        });
        let input = dir.path().join("run.json");
        std::fs::write(dir.path().join("model.esm"), model.to_string()).unwrap();
        std::fs::write(&input, config.to_string()).unwrap();
        let plan_dir = dir.path().join("plan");
        plan(&input, &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&plan_dir))
            .unwrap();
        let lp = load_plan_with_array_inputs::<f64, &str>(&plan_dir, &DataOptions::default(), [])
            .unwrap();
        let mut server = Server::new(lp).unwrap();
        if array {
            let request = json!({"M.a": [4, 5]});
            let values = request.as_object().unwrap();
            let (mut u, mut p) = server.initial(values).unwrap();
            let error = server.apply(values, &mut u, &mut p).unwrap_err();
            assert!(
                error.contains("M.a") && error.contains("--array-parameters"),
                "{error}"
            );
        }
        let (u, p) = server.initial(&Default::default()).unwrap();
        let run = server.run(&u, &p).unwrap();
        let states = server.states_json(&run.outputs);
        let want = if array {
            json!([4.0, 4.0])
        } else {
            json!([4.0])
        };
        assert_eq!(states["states"]["M.y"][1], want);
    }
}

/// A plan loaded without names holds in run-time slots only the arrays the
/// integrator itself changes (D309): the target of `uses_increment`, not the
/// model's other array parameter, which is baked in and cannot be set.
#[test]
fn a_plan_loaded_without_names_bakes_in_the_arrays_nothing_changes() {
    for increment in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let shape = json!(["cell"]);
        let model = json!({
            "esm": "2.4.0",
            "metadata": {"name": "slots"},
            "index_sets": {"cell": {"kind": "interval", "size": 2}},
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "default": 1, "shape": shape},
                    "y": {"type": "unknown", "default": 3, "shape": shape},
                    "a": {"type": "parameter", "default": 0, "shape": shape},
                    "b": {"type": "parameter", "default": 2, "shape": shape}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "x"},
                    {"lhs": {"op": "D", "args": ["y"], "wrt": "t"},
                     "rhs": {"op": "+", "args": ["a", "b"]}}
                ]
            }},
            "solver": {"time_span": {"start": 0, "end": 1}}
        });
        let mut read = json!({"leaf": "read", "alg": "ForwardEuler", "dt": "step"});
        if increment {
            read["uses_increment"] = json!([{"from": "growth", "states": {"M.a": "M.x"}}]);
        }
        let config = json!({
            "esm_integrator": "0.1.0",
            "model": "model.esm",
            "operators": {
                "grow": {"select": {"variables": "M.x"}},
                "read": {"select": {"variables": "M.y"}}
            },
            "step": {"dt": 1},
            "schedule": {"sequence": [
                {"leaf": "grow", "id": "growth", "alg": "ForwardEuler", "dt": "step"},
                read
            ]}
        });
        let input = dir.path().join("run.json");
        std::fs::write(dir.path().join("model.esm"), model.to_string()).unwrap();
        std::fs::write(&input, config.to_string()).unwrap();
        let plan_dir = dir.path().join("plan");
        plan(&input, &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&plan_dir))
            .unwrap();
        let lp = load_plan::<f64>(&plan_dir).unwrap();
        let mut slots: Vec<String> = Vec::new();
        for program in lp.timeline.document_programs() {
            slots.extend(program.forcing_slot_names().iter().map(|s| s.to_string()));
        }
        slots.sort();
        slots.dedup();
        assert_eq!(slots, if increment { vec!["M.a"] } else { vec![] });
        for name in ["M.a", "M.b"] {
            let error = lp.timeline.set_array_parameter(name, &[4.0, 5.0]);
            let error = error.unwrap_err();
            assert!(
                error.contains(name) && error.contains("load_plan_with_array_inputs"),
                "{error}"
            );
        }
        let server = Server::new(lp).unwrap();
        let (u, p) = server.initial(&Default::default()).unwrap();
        let run = server.run(&u, &p).unwrap();
        let y = if increment { 6.0 } else { 5.0 };
        let states = server.states_json(&run.outputs);
        assert_eq!(states["states"]["M.y"][1], json!([y, y]));
    }
}

#[test]
fn remap_reads_the_net_change_of_each_cell() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    let planned = plan(
        &fixture.join("remap.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("step_increment_runtime");
    planned.write(&dir).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let dofs = lp.state_dofs.clone();
    let spec = RunSpec::with_problem(
        lp.problem,
        &lp.run_config,
        lp.tspan,
        Some(&[0.25, 0.5, 0.625]),
    )
    .unwrap();
    let p = &spec.problem.p;
    let result = spec.forward_with_history(&spec.u0(), p).unwrap();
    earthsci_integrator::conformance::check_resume(&spec, &result).unwrap();
    let mut mass = [1.0; 4];
    let mut count = [3.0; 4];
    for ((_, output), h) in result.outputs.iter().skip(1).zip([0.25, 0.25, 0.125]) {
        let before = mass;
        for _ in 0..2 {
            for (i, (m, c)) in mass.iter_mut().zip(&mut count).enumerate() {
                *m += (h / 2.0) * (0.125 * (i + 1) as f64 * *m);
                *c += (h / 2.0) * (-0.125 * *c);
            }
        }
        for (i, c) in count.iter_mut().enumerate() {
            *c *= 1.0 + (mass[i] - before[i]);
            assert_eq!(output[dofs["Box.mass"][i]], mass[i]);
            assert_eq!(output[dofs["Box.count"][i]], *c);
        }
    }
    assert_eq!(result.outputs.len(), 4);
    assert!(result.checkpoints.iter().all(|cp| cp.p == *p));
    let replayed = spec.replay(&spec.u0(), p, &result.tape).unwrap();
    assert_eq!(replayed.outputs, result.outputs);
}

#[test]
fn invalid_increment_bindings_are_refused() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    let base: Value =
        serde_json::from_slice(&std::fs::read(fixture.join("remap.run.json")).unwrap()).unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("step_increment_refusals");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(fixture.join("model.esm"), dir.join("model.esm")).unwrap();
    let path = dir.join("case.json");
    for (key, value, code, pointer) in [
        (
            "/schedule/sequence/1/uses_increment/0/from",
            json!("root.1"),
            "increment_source_invalid",
            "/schedule/sequence/1/uses_increment/0/from",
        ),
        (
            "/schedule/sequence/1/uses_increment/0/states/Box.growth",
            json!("Box.remapped"),
            "name_wrong_kind",
            "/schedule/sequence/1/uses_increment/0/states/Box.growth",
        ),
        (
            "/schedule/sequence/1/uses_increment",
            json!([
                {"from": "growth", "states": {"Box.growth": "Box.mass"}},
                {"from": "growth", "states": {"Box.growth": "Box.count"}}
            ]),
            "increment_binding_invalid",
            "/schedule/sequence/1/uses_increment/1/states/Box.growth",
        ),
    ] {
        let mut config = base.clone();
        *config.pointer_mut(key).unwrap() = value;
        std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
        let error = plan(&path, &Options::default(), &AstDiffBands)
            .err()
            .unwrap();
        let PlanError::Refused(r) = error else {
            panic!("{error}")
        };
        assert_eq!((r.code, r.pointer.as_str()), (code, pointer));
    }
    let mut config = base;
    config["adjoint"] = json!({"functional": {"sum": "Box.count", "over": "final"}, "wrt": ["u0"]});
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    let error = plan(&path, &Options::default(), &AstDiffBands)
        .err()
        .unwrap();
    let PlanError::Refused(r) = error else {
        panic!("{error}")
    };
    assert_eq!(r.code, "unsupported_increment_adjoint");
}

#[test]
fn cell_scoped_leaf_uses_the_increment_in_its_rhs() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    let planned = plan(
        &fixture.join("leaf.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("step_increment_leaf");
    planned.write(&dir).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let dofs = lp.state_dofs.clone();
    let spec = RunSpec::with_problem(
        lp.problem,
        &lp.run_config,
        lp.tspan,
        Some(&[0.25, 0.5, 0.625]),
    )
    .unwrap();
    let result = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    let mut mass = [1.0; 4];
    let mut count = [3.0; 4];
    assert_eq!(result.outputs.len(), 4);
    for ((_, output), h) in result.outputs.iter().skip(1).zip([0.25, 0.25, 0.125]) {
        for i in 0..mass.len() {
            let before = mass[i];
            mass[i] += h * (0.125 * (i + 1) as f64 * mass[i]);
            count[i] += h * ((-0.25 + (mass[i] - before)) * count[i]);
            assert_eq!(output[dofs["Box.mass"][i]], mass[i]);
            assert_eq!(output[dofs["Box.count"][i]], count[i]);
        }
    }
}

#[test]
fn solve_uses_increment_bounds_and_scales_and_refuses_rescaling() {
    let input: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/conformance/plans/fixtures/step_increment/solve-input.json"
    )))
    .unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("step_increment_solve");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("case.json");
    let write = |path: &Path, value: &Value| {
        std::fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
    };
    write(&dir.join("model.esm"), &input["model"]);
    let mut config = input["config"].clone();
    write(&path, &config);
    let planned = plan(&path, &Options::default(), &AstDiffBands).unwrap();
    planned.write(&dir).unwrap();
    let lp = load_plan::<f64>(&dir).unwrap();
    let dofs = lp.state_dofs["Box.z"].clone();
    let method =
        SolveMethod::from_json(&config["schedule"]["sequence"][2]["method"], "box").unwrap();
    let mut p = lp.problem.p.clone();
    for (i, name) in lp.problem.param_names.iter().enumerate() {
        match name.as_str() {
            "Box.cap[1]" => p[i] = 0.25,
            "Box.cap[2]" => p[i] = 0.5,
            _ => {}
        }
    }
    let scale = lp.problem.algebraic["box"]
        .scale(
            &method,
            &p,
            &lp.problem.param_names,
            &Default::default(),
            "box",
        )
        .unwrap();
    assert_eq!(scale, [0.25, 0.5]);

    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    let u = &run.outputs.last().unwrap().1;
    assert_eq!([u[dofs[0]], u[dofs[1]]], [0.25, 0.5]);

    config["schedule"]["sequence"][2]["method"]["recover"] =
        json!([{"scale_param": "Box.factor", "by": 2}]);
    write(&path, &config);
    let Err(PlanError::Refused(r)) = plan(&path, &Options::default(), &AstDiffBands) else {
        panic!("the planner accepted recovery that scales an increment")
    };
    assert_eq!(r.code, "increment_binding_invalid");
    assert_eq!(
        r.pointer,
        "/schedule/sequence/2/uses_increment/1/states/Box.factor"
    );
}
