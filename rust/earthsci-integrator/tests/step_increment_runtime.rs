use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options, PlanError};
use serde_json::{json, Value};
use std::path::Path;

const FIXTURE: &str = "../../tests/conformance/plans/fixtures/step_increment";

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
    let result = spec.forward(&spec.u0(), p).unwrap();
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
