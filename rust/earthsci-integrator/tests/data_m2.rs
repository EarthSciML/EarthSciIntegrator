//! The runtimes' own checks on the data-input toy `data_decay`
//! (spec/toy-problems.md §4.4, spec/operator-interface.md §8.4): the forcing
//! buffers at `t0` equal, bit for bit, those of EarthSciAST's `esm_problem`
//! of the model with the same providers (§8.4.2 item 3), and a run of the
//! variant whose initial condition reads data starts from the data, `S_i`,
//! not the default 1.0, and ends at its reference (§8.4.5).

// These models read data, which needs EarthSciIO (the `esio` feature).
#![cfg(feature = "esio")]

use earthsci_integrator::conformance::Outcome;
use earthsci_integrator::conformance_m2::{check_reference, run_plan_with, Case};
use earthsci_integrator::forcing::{plan_forcing, DataOptions, ModelData};
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Plans `m2.data_decay.tsit5`'s run config with the toy `model` in place
/// of its own into a directory of the target's.
fn planned(name: &str, model: &str) -> (Case, PathBuf, DataOptions) {
    planned_at(name, &repo().join("tests/conformance/toys").join(model))
}

/// [`planned`] for the model at `model`, any path.
fn planned_at(name: &str, model: &Path) -> (Case, PathBuf, DataOptions) {
    planned_with(name, model, |_| {})
}

/// [`planned_at`] with the run config edited by `edit`.
fn planned_with(
    name: &str,
    model: &Path,
    edit: impl FnOnce(&mut Value),
) -> (Case, PathBuf, DataOptions) {
    let cases: Value = serde_json::from_str(
        &std::fs::read_to_string(repo().join("tests/conformance/m2/cases.json")).unwrap(),
    )
    .unwrap();
    let mut case = cases["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == "m2.data_decay.tsit5")
        .unwrap()
        .clone();
    case["id"] = json!(name);
    case["checks"] = json!([]);
    let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("data_m2");
    std::fs::create_dir_all(&work).unwrap();
    // The run config names the toy by its absolute path; the plan goes to
    // the target's directory.
    let mut run_config = case["run_config"].clone();
    run_config["model"] = json!(model.to_string_lossy());
    edit(&mut run_config);
    let rc_path = work.join(format!("{name}.run.json"));
    std::fs::write(&rc_path, run_config.to_string()).unwrap();
    let plan_dir = work.join(name);
    let _ = std::fs::remove_dir_all(&plan_dir);
    let tspan = &case["tspan"];
    let options = Options {
        time: Some(json!({"start": tspan[0], "end": tspan[1]})),
        ..Options::default()
    };
    plan(&rc_path, &options, &AstDiffBands)
        .and_then(|p| p.write(&plan_dir))
        .unwrap();
    let data = DataOptions {
        model: Some(model.to_path_buf()),
        cache_dir: Some(work.join("esio-cache")),
        ..Default::default()
    };
    (serde_json::from_value(case).unwrap(), plan_dir, data)
}

#[test]
fn buffers_at_t0_are_esm_problems() {
    let (case, plan_dir, data) = planned("data_decay_buffers", "data_decay.esm");
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(plan_dir.join("plan.json")).unwrap()).unwrap();
    let md = ModelData::load(data.model.as_ref().unwrap()).unwrap();
    let tspan = (case.tspan[0], case.tspan[1]);
    let prob = md
        .problem(&plan_forcing(&plan_json).unwrap(), tspan, &data)
        .unwrap();
    let prog = earthsci_ast::rhs_program(&prob).unwrap();
    let theirs = prog.default_forcing();
    let ours = lp.timeline.epoch(0).bufs();
    assert_eq!(theirs.slots().len(), ours.len());
    for (k, slot) in theirs.slots().iter().enumerate() {
        let bits = |b: &[f64]| b.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&ours[&slot.name]),
            bits(theirs.buffer(k)),
            "{}",
            slot.name
        );
    }
    // The epochs: t0, each hour, and t_f (§8.4.3).
    assert_eq!(
        lp.timeline.boundaries(),
        [79200.0, 82800.0, 86400.0, 90000.0, 93600.0]
    );
}

#[test]
fn frozen_observed_reads_data_at_each_step_start() {
    use earthsci_integrator::schedule::RunSpec;

    let toys = repo().join("tests/conformance/toys");
    let mut doc: Value =
        serde_json::from_slice(&std::fs::read(toys.join("data_decay.esm")).unwrap()).unwrap();
    for (_, src) in doc["data_sources"].as_object_mut().unwrap() {
        let url = src["source"]["url_template"].as_str().unwrap();
        src["source"]["url_template"] = json!(toys.join(url).to_string_lossy());
    }
    let decay = &mut doc["models"]["Decay"];
    decay["variables"]["G"] = json!({"type": "unknown", "units": "1/s", "shape": ["x"]});
    decay["equations"][1]["rhs"]["values"][0]["expr"] = json!({
        "op": "-", "args": [{"op": "*", "args": [
            {"op": "index", "args": ["Decay.G", "i"]},
            {"op": "index", "args": ["Decay.u", "i"]}
        ]}]
    });
    decay["equations"].as_array_mut().unwrap().push(json!({
        "lhs": "G",
        "rhs": {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, 3]},
            "expr": {"op": "*", "args": [
                {"op": "index", "args": ["Decay.s", "i"]},
                {"op": "index", "args": ["Decay.F_k", 1, "i"]}
            ]}
        }
    }));
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("data_m2");
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("data_decay_frozen.esm");
    std::fs::write(&model, doc.to_string()).unwrap();
    let (_, plan_dir, data) = planned_with("data_decay_frozen", &model, |rc| {
        rc["step"] = json!({"dt": 3600, "hit": ["forcing_refresh"]});
        rc["schedule"] = json!({
            "leaf": "decay", "alg": "BackwardEuler", "implicit_solve": "linearized",
            "dt": "step", "control": {"dt_scope": "global"}, "freeze": ["Decay.G"]
        });
    });
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    assert_eq!(spec.refresh_times, [82800.0, 86400.0, 90000.0, 93600.0]);
    let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    let final_state = &run.checkpoints.last().unwrap().u;
    for (i, &s) in [1.0, 1.25, 1.5].iter().enumerate() {
        let expected = (22..26).fold(1.0, |u, h| {
            let k = 1e-4 * (1.0 + i as f64 / 2.0 + (h % 5) as f64 / 4.0);
            u / (1.0 + 3600.0 * s * k)
        });
        assert!((final_state[i] - expected).abs() < 1e-12);
    }
}

#[test]
fn expression_limit_reads_the_current_forcing_record() {
    use earthsci_integrator::schedule::RunSpec;
    use earthsci_integrator::tape::TapeRecord;

    let model = repo().join("tests/conformance/toys/data_decay.esm");
    let (_, dir, data) = planned_with("data_decay_expression_limit", &model, |rc| {
        rc["step"] = json!({
            "hit": ["forcing_refresh"],
            "limits": [{"name": "forcing_cap", "expr": {"op": "/", "args": [
                0.09, {"op": "index", "args": ["Decay.F_k", 1, 1]}
            ]}}]
        });
    });
    let lp = load_plan_with::<f64>(&dir, &data).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    let first = run
        .tape
        .records
        .iter()
        .find_map(|r| match r {
            TapeRecord::Macro { dt, reason, .. } => Some((*dt, reason.as_str())),
            _ => None,
        })
        .unwrap();
    // The first record is 0.00015. Its default 0.0001 would give 900 s.
    assert_eq!(first.1, "forcing_cap");
    assert!((first.0 - 600.0).abs() < 1e-10, "{first:?}");
}

#[test]
fn initial_state_reads_data() {
    let (case, plan_dir, data) = planned("data_decay_ic", "data_decay_ic.esm");
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    // S_i = 1 + i/4, not the default 1.0.
    assert_eq!(lp.problem.u0, [1.0, 1.25, 1.5]);
    let r = run_plan_with(&case, &plan_dir, &data).unwrap();
    let reference = repo().join("tests/conformance/m2/reference/data_decay_ic.json");
    match check_reference(&r, &reference, 1e-6) {
        Outcome::Pass(_) => {}
        o => panic!("{o:?}"),
    }
}

#[test]
fn mapped_guess_reads_data_at_start() {
    let fixture = repo().join("tests/conformance/plans/fixtures/guess_start");
    let toys = repo().join("tests/conformance/toys");
    let read =
        |path: &Path| serde_json::from_slice::<Value>(&std::fs::read(path).unwrap()).unwrap();
    let mut doc = read(&fixture.join("model.esm"));
    let decay = read(&toys.join("data_decay_ic.esm"));
    doc["domain"] = decay["domain"].clone();
    doc["data_sources"]["Scale"] = decay["data_sources"]["Scale"].clone();
    doc["data_sources"]["Scale"]["source"]["url_template"] =
        json!(toys.join("data/data_decay/scale.nc"));
    doc["index_sets"]["cell"]["size"] = json!(3);
    doc["models"]["Cubic"]["variables"]["c"]["default"] = json!(1.0);
    doc["models"]["Cubic"]["variables"]["z0"]["default"] = json!(0.5);
    doc["models"]["Seed"] = json!({
        "variables": {"z0": {
            "type": "parameter", "shape": ["cell"], "default": 0.5,
            "update": decay["models"]["Decay"]["variables"]["s"]["update"],
        }},
        "equations": [],
    });
    doc["coupling"] = json!([
        {"type": "variable_map", "from": "Seed.z0", "to": "Cubic.z0", "transform": "param_to_var"}
    ]);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("data_m2");
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("mapped_guess.esm");
    std::fs::write(&model, doc.to_string()).unwrap();
    let (_, plan_dir, data) = planned_with("mapped_guess", &model, |rc| {
        *rc = read(&fixture.join("newton.run.json"));
        rc["model"] = json!(model);
    });
    let loaded = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    assert_eq!(loaded.problem.u0, [1.0, 1.25, 1.5]);
}

/// spec/plan.md §6.2 item 4: `data_decay_ic` with its state's `default`
/// removed, so only the `ic` equation, which reads data, starts it. The
/// planner gives the state the `default` 1.0 in the Jacobian document; the
/// plan builds, loads and starts from the data.
#[test]
fn initial_state_reads_data_without_default() {
    let toys = repo().join("tests/conformance/toys");
    let mut doc: Value =
        serde_json::from_slice(&std::fs::read(toys.join("data_decay_ic.esm")).unwrap()).unwrap();
    assert!(doc["models"]["Decay"]["variables"]["u"]
        .as_object_mut()
        .unwrap()
        .remove("default")
        .is_some());
    // The data by absolute path, so the model can live outside the toys.
    for (_, src) in doc["data_sources"].as_object_mut().unwrap() {
        let t = src["source"]["url_template"].as_str().unwrap();
        src["source"]["url_template"] = json!(toys.join(t).to_string_lossy());
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("data_m2");
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("data_decay_ic_nodefault.esm");
    std::fs::write(&model, doc.to_string()).unwrap();
    let (_, plan_dir, data) = planned_at("data_decay_ic_nodefault", &model);
    let jac: Value = serde_json::from_slice(
        &std::fs::read(plan_dir.join("derived/decay.jacobian.esm")).unwrap(),
    )
    .unwrap();
    assert_eq!(jac["models"]["Decay"]["variables"]["u"]["default"], 1.0);
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    assert_eq!(lp.problem.u0, [1.0, 1.25, 1.5]);
}

/// §8.4.5 with an algebraic equation in the model (D140): the initial state
/// with data comes from a derived document, which carries the model's `ic`
/// equations and builds whatever the model's implicit equations are, not
/// from the model itself.
#[test]
fn initial_state_reads_data_with_algebraic_equation() {
    let toys = repo().join("tests/conformance/toys");
    let mut doc: Value =
        serde_json::from_slice(&std::fs::read(toys.join("data_decay_ic.esm")).unwrap()).unwrap();
    let decay = &mut doc["models"]["Decay"];
    decay["variables"]["y"] = json!({"type": "unknown", "units": "1"});
    decay["equations"].as_array_mut().unwrap().push(json!({
        "lhs": {"op": "D", "args": ["y"], "wrt": "t"}, "rhs": 0.0
    }));
    for (_, src) in doc["data_sources"].as_object_mut().unwrap() {
        let t = src["source"]["url_template"].as_str().unwrap();
        src["source"]["url_template"] = json!(toys.join(t).to_string_lossy());
    }
    doc["models"]["Alg"] = json!({
        "variables": {"z": {"type": "unknown", "default": 0.0}, "c": {"type": "parameter", "default": 1.0}},
        "equations": [{"lhs": {"op": "+", "args": ["z", {"op": "^", "args": ["z", 3]}]}, "rhs": "c"}]
    });
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("data_m2");
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("data_decay_ic_alg.esm");
    std::fs::write(&model, doc.to_string()).unwrap();
    let (case, plan_dir, data) = planned_with("data_decay_ic_alg", &model, |rc| {
        rc["operators"]["alg"] = json!({"select": {"components": "Alg"}});
        let leaf = rc["schedule"].clone();
        rc["schedule"] = json!({"sequence": [
            {"solve": "alg", "unknowns": ["Alg.z"], "method": {"newton": {}, "converged": {"residual": 1e-12}}},
            leaf
        ]});
    });
    let md = ModelData::load(&model).unwrap();
    let tspan = (case.tspan[0], case.tspan[1]);
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(plan_dir.join("plan.json")).unwrap()).unwrap();
    if let Err(e) = md.problem(&plan_forcing(&plan_json).unwrap(), tspan, &data) {
        eprintln!("the model itself does not build: {e}");
    }
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    // Decay.u uses data, Alg.z keeps its default, and Decay.y is for the run.
    assert_eq!(&lp.problem.u0[..4], [0.0, 1.0, 1.25, 1.5]);
    assert!(lp.problem.u0[lp.state_dofs["Decay.y"][0]].is_nan());
}

/// A data-fed parameter read only by a map operator's source (spec/plan.md
/// §4.1, D193) is on the run's forcing timeline. The step limits would take
/// two-hour steps without the map's refresh times. At each hourly boundary
/// the map takes the new one-record forcing value.
#[test]
fn map_source_reads_data() {
    let toys = repo().join("tests/conformance/toys");
    let mut doc: Value =
        serde_json::from_slice(&std::fs::read(toys.join("data_decay.esm")).unwrap()).unwrap();
    doc["data_sources"]["Scale"]["source"]["url_template"] =
        json!(toys.join("data/data_decay/scale.nc"));
    doc["data_sources"]["Rate"]["source"]["url_template"] =
        json!(toys.join("data/data_decay/rate_{date:%Y%m%d}.nc"));
    doc["index_sets"].as_object_mut().unwrap().remove("rec");
    let v = &mut doc["models"]["Decay"]["variables"];
    v["F_k"]["shape"] = json!(["x"]);
    v["F_k"]["update"]["from"]
        .as_object_mut()
        .unwrap()
        .remove("records_per_sample");
    v.as_object_mut().unwrap().remove("w");
    v["so"] = json!({"type": "unknown", "units": "1", "shape": ["x"]});
    v["z"] = json!({"type": "unknown", "units": "1", "shape": ["x"], "default": 0.0});
    let eqs = doc["models"]["Decay"]["equations"].as_array_mut().unwrap();
    eqs.retain(|eq| eq["lhs"] != "w");
    eqs[0]["rhs"]["values"][0]["expr"] = json!({"op": "/", "args": [
        {"op": "-", "args": [{"op": "index", "args": ["Decay.u", "i"]}]}, "Decay.dtrec"
    ]});
    eqs.push(json!({"lhs": "so", "rhs": {"op": "*", "args": ["Decay.F_k", "Decay.dtrec"]}}));
    eqs.push(json!({"lhs": {"op": "D", "args": ["z"], "wrt": "t"},
                    "rhs": {"op": "/", "args": [{"op": "*", "args": [0.0, "Decay.z"]}, "Decay.dtrec"]}}));
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("data_m2");
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("map_source.esm");
    std::fs::write(&model, doc.to_string()).unwrap();
    let (_, plan_dir, data) = planned_with("map_source_reads_data", &model, |rc| {
        rc["operators"]["init_z"] = json!({"map": {"Decay.z": "Decay.so"}});
        let leaf = rc["schedule"].clone();
        rc["schedule"] = json!({"sequence": [{"map": "init_z"}, leaf]});
        rc["step"] = json!({"limits": [{"max": 7200}], "hit": ["forcing_refresh"]});
    });
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(plan_dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan_json["forcing"]["Decay.F_k"]["cadence"], "discrete");
    assert_eq!(plan_json["forcing"].as_object().unwrap().len(), 1);
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    let spec = earthsci_integrator::schedule::RunSpec::<f64>::with_problem(
        lp.problem,
        &lp.run_config,
        lp.tspan,
        None,
    )
    .unwrap();
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    assert_eq!(
        run.checkpoints.iter().map(|cp| cp.t).collect::<Vec<_>>(),
        [79200.0, 82800.0, 86400.0, 90000.0, 93600.0]
    );
    // The states in canonical order, Decay.u then Decay.z; z is held.
    for interval in run.checkpoints.windows(2) {
        let hour = (interval[0].t / 3600.0) as u64;
        let phase = (hour % 5) as f64 / 4.0;
        let expected = [0.0, 1.0, 2.0].map(|i| (1.0e-4 * (1.0 + i / 2.0 + phase)) * 3600.0);
        assert_eq!(&interval[1].u[3..], expected, "record at hour {hour}");
    }
}

/// The initial condition and switching monitor read hourly data, while the
/// RHS reads a kept rate. Trials must still end at the hourly boundaries.
#[test]
fn switching_monitor_reads_data() {
    let toys = repo().join("tests/conformance/toys");
    let mut doc: Value =
        serde_json::from_slice(&std::fs::read(toys.join("data_decay.esm")).unwrap()).unwrap();
    doc["data_sources"]["Rate"]["source"]["url_template"] =
        json!(toys.join("data/data_decay/rate_{date:%Y%m%d}.nc"));
    doc["data_sources"].as_object_mut().unwrap().remove("Scale");
    doc["index_sets"].as_object_mut().unwrap().remove("rec");
    let decay = &mut doc["models"]["Decay"];
    let vars = &mut decay["variables"];
    vars.as_object_mut().unwrap().remove("s");
    vars.as_object_mut().unwrap().remove("w");
    vars["F_k"]["shape"] = json!(["x"]);
    vars["rate"] = json!({"type": "unknown", "units": "1/s"});
    vars["below"] = json!({"type": "unknown", "units": "1", "shape": ["x"]});
    let field = json!({"op": "*", "args": ["F_k", "dtrec"]});
    decay["equations"] = json!([
        {"lhs": {"op": "ic", "args": ["u"]}, "rhs": {"op": "*", "args": [1.03, field]}},
        {"lhs": "rate", "rhs": {"op": "/", "args": [0.01, "dtrec"]}},
        {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
         "rhs": {"op": "*", "args": [-1, "rate", "u"]}},
        {"lhs": "below", "rhs": {"op": "ifelse", "args": [
            {"op": "<", "args": ["u", field]}, 1, 0
        ]}}
    ]);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("data_m2");
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("switching_monitor.esm");
    std::fs::write(&model, doc.to_string()).unwrap();
    let (_, plan_dir, data) = planned_with("switching_monitor_reads_data", &model, |rc| {
        rc["schedule"] = json!({
            "id": "trials",
            "subcycle": {"leaf": "decay", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu"},
            "group": ["x"],
            "limits": [{"max": 7200}],
            "resolution": "none",
            "tolerance": {
                "reltol": 1e-4, "abstol": 1e-8,
                "locate": ["Decay.below"]
            }
        });
        rc["step"] = json!({"limits": [{"max": 7200}], "hit": ["forcing_refresh"]});
    });
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(plan_dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan_json["kept"], json!(["Decay.rate"]));
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    assert!(lp.problem.operators[0].forcing_refresh_times().is_empty());
    let spec = earthsci_integrator::schedule::RunSpec::<f64>::with_problem(
        lp.problem,
        &lp.run_config,
        lp.tspan,
        None,
    )
    .unwrap();
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    assert_eq!(
        run.checkpoints.iter().map(|cp| cp.t).collect::<Vec<_>>(),
        [79200.0, 82800.0, 86400.0, 90000.0, 93600.0]
    );
}

/// The planner fixture `initial_state` (spec/plan.md §6.16): states that
/// start from data no operator reads, directly, through an observed and
/// through a `param_to_var` coupling, and from an initialization system
/// (esm-spec §11.4.3), with data and without. No operator's document gives
/// these values.
#[test]
fn initial_state_document() {
    let fixture = repo().join("tests/conformance/plans/fixtures/initial_state");
    let s = [1.0, 1.25, 1.5];
    let twice = s.map(|x| 2.0 * x);
    let next = s.map(|x| x + 1.0);
    for (case, want) in [
        ("data", vec![s, twice, s]),
        ("system_only", vec![[2.0; 3], [3.0, 3.25, 3.5]]),
        ("system", vec![s, next]),
        ("system_no_data", vec![[2.0; 3], [3.0; 3]]),
    ] {
        let config = fixture.join(format!("{case}.run.json"));
        let planned = plan(&config, &Options::default(), &AstDiffBands).unwrap();
        let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("data_m2");
        let dir = work.join(format!("initial_state_{case}"));
        planned.write(&dir).unwrap();
        if case == "system_only" {
            let doc: Value = serde_json::from_slice(
                &std::fs::read(dir.join("derived/initial-state.esm")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                doc["models"]["Store"]["variables"]["s"]["update"]["kind"],
                "data"
            );
        }
        let rc: Value = serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
        let data = DataOptions {
            model: Some(fixture.join(rc["model"].as_str().unwrap())),
            cache_dir: Some(work.join("esio-cache")),
            ..DataOptions::default()
        };
        let lp = load_plan_with::<f64>(&dir, &data).unwrap();
        // The states in code-point order, each over its three cells.
        assert_eq!(lp.problem.u0, want.concat(), "{case}");
        // The same through the defaults a server edits (D218).
        let again = lp
            .initial
            .as_ref()
            .unwrap()
            .with_defaults(&serde_json::Map::new());
        match (case, again) {
            ("system_no_data", Ok(u)) => assert_eq!(u, want.concat()),
            ("system_no_data", Err(e)) => panic!("{e}"),
            // Defaults alone do not give a start that reads data (§8.4.5).
            (_, r) => assert!(r.is_err(), "{case}"),
        }
    }
}

/// `plan.json` of the plan in `dir` as an older planner wrote it, without the
/// initial-state document.
fn without_initial_state(dir: &Path) {
    let path = dir.join("plan.json");
    let mut p: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let derived = p["derived"].as_object_mut().unwrap();
    assert!(derived.remove("derived/initial-state.esm").is_some());
    std::fs::write(&path, p.to_string()).unwrap();
}

/// A plan of an older planner whose `ic` equations read data is refused by
/// name, whether an operator reads the data too (`data_decay_ic`) or none
/// does (the fixture `initial_state`): it would start from the defaults.
#[test]
fn older_plan_whose_start_reads_data_is_refused() {
    let refused = |dir: &Path, data: &DataOptions, name: &str| {
        without_initial_state(dir);
        let e = load_plan_with::<f64>(dir, data).err().unwrap().to_string();
        assert!(
            e.contains(name)
                && e.contains("no initial-state document (spec/plan.md §6.16)")
                && e.contains("has to be planned again"),
            "{e}"
        );
    };
    let toy = repo().join("tests/conformance/toys/data_decay_ic.esm");
    let (_, dir, data) = planned_at("data_decay_ic_older", &toy);
    refused(&dir, &data, "Decay.s");
    let fixture = repo().join("tests/conformance/plans/fixtures/initial_state");
    let config = fixture.join("data.run.json");
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("data_m2/initial_state_older");
    plan(&config, &Options::default(), &AstDiffBands)
        .unwrap()
        .write(&dir)
        .unwrap();
    let data = DataOptions {
        model: Some(fixture.join("model.esm")),
        ..DataOptions::default()
    };
    refused(&dir, &data, "File.s");
}

/// A plan that reads data, but not in an `ic` equation, has no initial-state
/// document and loads: it is the plan an older planner wrote.
#[test]
fn plan_whose_start_reads_no_data_loads() {
    let (_, dir, data) = planned("data_decay_older", "data_decay.esm");
    assert!(!dir.join("derived/initial-state.esm").exists());
    let lp = load_plan_with::<f64>(&dir, &data).unwrap();
    assert_eq!(lp.problem.u0, [1.0; 3]);
}
