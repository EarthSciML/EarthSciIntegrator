//! The shared planner and native Zarr output fixture.

use earthsci_integrator_planner::{astdiff::AstDiffBands, plan, Options};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::{fs, time::SystemTime};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("esi-zarr-{}-{now}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        for name in ["model.esm", "zarr.run.json", "expected.json"] {
            fs::copy(fixture_dir().join(name), dir.join(name)).unwrap();
        }
        Self(dir)
    }

    fn plan(&self) -> PathBuf {
        let dir = self.0.join("moved/plan");
        let planned = plan(
            &self.0.join("zarr.run.json"),
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        planned.write(&dir).unwrap();
        dir
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/output")
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn plans_two_grids_and_validates_destinations_and_stops() {
    let f = Fixture::new();
    let p = f.plan();
    let mut output = read(&p.join("plan.json"))["output"].clone();
    for sink in output["sinks"].as_array_mut().unwrap() {
        assert_eq!(
            Path::new(sink["path"].as_str().unwrap()),
            f.0.canonicalize().unwrap().join("results.zarr")
        );
        sink["path"] = "/RUN_CONFIG_DIR/results.zarr".into();
    }
    assert_eq!(output, read(&f.0.join("expected.json"))["plan_output"]);

    let rc = f.0.join("zarr.run.json");
    let config = read(&rc);
    for (pointer, value, message) in [
        (
            "/output/sinks/1/group",
            serde_json::json!("grids/air"),
            "duplicate stream",
        ),
        (
            "/output/sinks/1/group",
            serde_json::json!("../sea"),
            "invalid relative Zarr group",
        ),
        (
            "/output/sinks/0/variables",
            serde_json::json!(["Air.T", "Sea.height"]),
            "multiple grids",
        ),
        (
            "/output/sinks/0/variables",
            serde_json::json!(["Air.unknown"]),
            "not a prognostic state",
        ),
        ("/step/hit", serde_json::json!([]), "require output"),
        (
            "/schedule/dt",
            serde_json::json!("step"),
            "tstop_off_fixed_step",
        ),
    ] {
        let mut case = config.clone();
        *case.pointer_mut(pointer).unwrap() = value;
        fs::write(&rc, case.to_string()).unwrap();
        let Err(error) = plan(&rc, &Options::default(), &AstDiffBands) else {
            panic!("accepted bad value at {pointer}")
        };
        assert!(error.to_string().contains(message), "{error}");
    }
    assert!(!f.0.join("results.zarr").exists());
}

#[test]
fn rejects_a_cadence_finer_than_the_landing_tolerance() {
    let f = Fixture::new();
    let rc = f.0.join("zarr.run.json");
    let mut config = read(&rc);
    let start = 2.0_f64.powi(20);
    let cadence = 2.0_f64.powi(-26);
    config["time"] = serde_json::json!({"start": start, "end": start + 8.0 * cadence});
    config["step"]["dt"] = (8.0 * cadence).into();
    config["output"].as_object_mut().unwrap().remove("saveat");
    config["output"]["sinks"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    config["output"]["sinks"][0]["saveat"] = cadence.into();
    fs::write(&rc, config.to_string()).unwrap();
    let error = plan(&rc, &Options::default(), &AstDiffBands).err().unwrap();
    assert!(error.to_string().contains("landing tolerance"), "{error}");
    assert!(!f.0.join("results.zarr").exists());
}

/// The fixture with restart files every 0.1 (D198), on a macro step of 0.1.
fn restart_config(rc: &Path) -> Value {
    let mut config = read(rc);
    config["step"] = serde_json::json!({"dt": 0.1, "hit": ["output", "restart"]});
    config["restart"] = serde_json::json!({"path": "restart", "every": 0.1, "from": "latest"});
    fs::write(rc, config.to_string()).unwrap();
    config
}

#[test]
fn plans_restart_times_and_refuses_them_off_the_step() {
    let f = Fixture::new();
    let rc = f.0.join("zarr.run.json");
    let config = restart_config(&rc);
    let restart = read(&f.plan().join("plan.json"))["restart"].clone();
    assert_eq!(
        restart,
        serde_json::json!({
            "path": f.0.canonicalize().unwrap().join("restart"),
            "times": [0.1, 0.2, 0.3],
            "from": "latest"
        })
    );
    for (pointer, value, message) in [
        (
            "/step/hit",
            serde_json::json!(["output"]),
            "require restart in step.hit",
        ),
        (
            "/restart/every",
            serde_json::json!(0.15),
            "tstop_off_fixed_step",
        ),
    ] {
        let mut case = config.clone();
        *case.pointer_mut(pointer).unwrap() = value;
        fs::write(&rc, case.to_string()).unwrap();
        let Err(error) = plan(&rc, &Options::default(), &AstDiffBands) else {
            panic!("accepted bad value at {pointer}")
        };
        assert!(error.to_string().contains(message), "{error}");
    }
    let mut case = config.clone();
    case["adjoint"] =
        serde_json::json!({"functional": {"sum": "Air.T", "over": "final"}, "wrt": ["u0"]});
    fs::write(&rc, case.to_string()).unwrap();
    let error = plan(&rc, &Options::default(), &AstDiffBands).err().unwrap();
    assert!(error.to_string().contains("adjoint"), "{error}");
    // Without every, the restart time is t_f alone and needs no hit.
    let mut case = config.clone();
    case["restart"] = serde_json::json!({"path": "r", "from": "r/restart_0000000002.msgpack"});
    case["step"] = serde_json::json!({"dt": 0.1, "hit": ["output"]});
    fs::write(&rc, case.to_string()).unwrap();
    let restart = read(&f.plan().join("plan.json"))["restart"].clone();
    let dir = f.0.canonicalize().unwrap().join("r");
    assert_eq!(restart["times"], serde_json::json!([0.3]));
    assert_eq!(
        restart["from"],
        serde_json::json!(dir.join("restart_0000000002.msgpack"))
    );
}

#[cfg(not(feature = "zarr-output"))]
#[test]
fn load_refuses_unavailable_zarr_feature() {
    let f = Fixture::new();
    let error = earthsci_integrator::planned::load_plan::<f64>(&f.plan())
        .err()
        .unwrap();
    assert!(
        matches!(error, earthsci_integrator::Error::Unimplemented(s) if s.contains("zarr-output"))
    );
    assert!(!f.0.join("results.zarr").exists());
}

#[cfg(feature = "zarr-output")]
mod zarr {
    use super::*;
    use earthsci_integrator::operator::Operator;
    use earthsci_integrator::planned::{load_plan, load_plan_with};
    use earthsci_integrator::schedule::RunSpec;
    use earthsci_integrator_solvers::linalg::Structure;
    use earthsciio::{read_output_manifest, read_record, Region, TypedVec, ZarrGroupStore};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    use zarrs::{array::Array, filesystem::FilesystemStore};

    fn group(path: &Path, name: &str) -> Arc<ZarrGroupStore<FilesystemStore>> {
        ZarrGroupStore::open(Arc::new(FilesystemStore::new(path).unwrap()), name).unwrap()
    }

    fn prefix(path: &Path, name: &str) -> u64 {
        read_output_manifest(group(path, name).as_ref()).unwrap()["n_records"]
            .as_u64()
            .unwrap()
    }

    struct Observe {
        op: Arc<dyn Operator<f64>>,
        store: PathBuf,
        saw_interior: Arc<AtomicBool>,
        inject: bool,
        injected: AtomicBool,
    }

    impl Operator<f64> for Observe {
        fn name(&self) -> &str {
            self.op.name()
        }
        fn structure(&self) -> Structure {
            self.op.structure()
        }
        fn depends_on_t(&self) -> bool {
            self.op.depends_on_t()
        }
        fn linear_in_u(&self) -> bool {
            self.op.linear_in_u()
        }
        fn writes(&self) -> Vec<usize> {
            self.op.writes()
        }
        fn rhs(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64) {
            if (0.12..0.15).contains(&t) {
                assert_eq!(prefix(&self.store, "grids/air"), 2);
                assert_eq!(prefix(&self.store, "grids/sea"), 1);
                self.saw_interior.store(true, Ordering::Relaxed);
            }
            if self.inject && t > 0.2 && !self.injected.swap(true, Ordering::Relaxed) {
                // The next sea record needs this pathname to be a regular file.
                fs::create_dir_all(self.store.join("grids/sea/Sea.height/c/2/0")).unwrap();
            }
            self.op.rhs(out, u, p, t);
        }
        fn jvp_u(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64, v: &[f64]) {
            self.op.jvp_u(out, u, p, t, v);
        }
        fn vjp_u(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64, v: &[f64]) {
            self.op.vjp_u(out, u, p, t, v);
        }
    }

    fn verify_records(path: &Path, expected: &Value, plan: &Value) {
        for sink in plan["sinks"].as_array().unwrap() {
            let name = sink["group"].as_str().unwrap();
            let store = group(path, name);
            let record_times = std::iter::once(0.0).chain(
                sink["times"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap()),
            );
            assert_eq!(prefix(path, name) as usize, record_times.clone().count());
            let (variable, v) = sink["variables"]
                .as_object()
                .unwrap()
                .iter()
                .next()
                .unwrap();
            let manifest = read_output_manifest(store.as_ref()).unwrap();
            assert_eq!(manifest["vars"].as_array().unwrap().len(), 1);
            let dims = std::iter::once("time")
                .chain(
                    v["axes"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|a| a.as_str().unwrap()),
                )
                .collect::<Vec<_>>();
            let varmeta = read(&path.join(name).join(variable).join("zarr.json"));
            assert_eq!(varmeta["dimension_names"], serde_json::json!(dims));
            assert_eq!(varmeta["data_type"], "float64");
            assert_eq!(varmeta["attributes"]["units"], v["units"]);
            assert_eq!(
                read(&path.join(name).join("time/zarr.json"))["attributes"]["units"],
                plan["time_units"]
            );
            let shape = std::iter::once(prefix(path, name))
                .chain(
                    dims.iter()
                        .skip(1)
                        .map(|&a| sink["axes"][a]["length"].as_u64().unwrap()),
                )
                .collect::<Vec<_>>();
            assert_eq!(varmeta["shape"], serde_json::json!(shape));
            for (i, t) in record_times.enumerate() {
                let region = Region::default();
                let time = read_record(store.clone(), "time", i as u64, &region).unwrap();
                assert!(matches!(time, TypedVec::F64(v) if v == [t]));
                let data = read_record(store.clone(), variable, i as u64, &region).unwrap();
                let TypedVec::F64(data) = data else {
                    panic!("unexpected record dtype")
                };
                let base = expected[name]["base"].as_array().unwrap();
                let rate = expected[name]["rate"].as_array().unwrap();
                assert_eq!(data.len(), base.len());
                for ((x, b), k) in data.iter().zip(base).zip(rate) {
                    assert!((x - (b.as_f64().unwrap() + t * k.as_f64().unwrap())).abs() < 1e-12);
                }
            }
            for (axis, metadata) in sink["axes"].as_object().unwrap() {
                let array = Array::open(store.clone(), &format!("/{axis}")).unwrap();
                let data: Vec<f64> = array.retrieve_array_subset(&array.subset_all()).unwrap();
                assert_eq!(
                    data,
                    serde_json::from_value::<Vec<f64>>(metadata["values"].clone()).unwrap()
                );
                let actual = read(&path.join(name).join(axis).join("zarr.json"));
                if let Some(attrs) = metadata["attrs"].as_object() {
                    for (key, value) in attrs {
                        assert_eq!(&actual["attributes"][key], value);
                    }
                }
            }
        }
    }

    #[test]
    fn accepted_records_are_visible_and_replay_does_not_write() {
        let f = Fixture::new();
        let p = f.plan();
        let path = f.0.join("results.zarr");
        let mut lp = load_plan::<f64>(&p).unwrap();
        let saw = Arc::new(AtomicBool::new(false));
        lp.problem.operators[0] = Arc::new(Observe {
            op: lp.problem.operators[0].clone(),
            store: path.clone(),
            saw_interior: saw.clone(),
            inject: false,
            injected: AtomicBool::new(false),
        });
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let result = spec
            .forward_with_history(&spec.u0(), &spec.problem.p)
            .unwrap();
        assert!(saw.load(Ordering::Relaxed));
        assert_eq!(
            result.outputs.iter().map(|x| x.0).collect::<Vec<_>>(),
            [0.0, 0.3]
        );
        assert_eq!(
            result.checkpoints.iter().map(|x| x.t).collect::<Vec<_>>(),
            [0.0, 0.2, 0.3]
        );
        let expected = read(&f.0.join("expected.json"));
        verify_records(&path, &expected["records"], &expected["plan_output"]);
        let manifest = path.join("grids/air/output_manifest.json");
        let before = fs::read(&manifest).unwrap();
        // Use the regular operators to replay, without the in-run observer.
        let lp = load_plan_with::<f64>(&p, &Default::default()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let replay = spec
            .replay(&spec.u0(), &spec.problem.p, &result.tape)
            .unwrap();
        assert_eq!(replay.outputs, result.outputs);
        assert_eq!(before, fs::read(&manifest).unwrap());
        let err = spec
            .forward(&spec.u0(), &spec.problem.p)
            .unwrap_err()
            .to_string();
        assert!(err.contains("existing output stream"), "{err}");
        assert_eq!(before, fs::read(&manifest).unwrap());
    }

    #[test]
    fn normal_trajectory_keeps_only_global_output_times() {
        let f = Fixture::new();
        let rc = f.0.join("zarr.run.json");
        let mut config = read(&rc);
        config["output"]["stream_only"] = false.into();
        fs::write(&rc, config.to_string()).unwrap();
        let lp = load_plan::<f64>(&f.plan()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let result = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        assert_eq!(
            result.outputs.iter().map(|x| x.0).collect::<Vec<_>>(),
            [0.0, 0.1, 0.2, 0.3]
        );
        assert_eq!(prefix(&f.0.join("results.zarr"), "grids/sea"), 3);
    }

    #[test]
    fn root_stream_without_cadence_writes_initial_and_final_records() {
        let f = Fixture::new();
        let rc = f.0.join("zarr.run.json");
        let mut config = read(&rc);
        config["step"].as_object_mut().unwrap().remove("hit");
        config["output"] = serde_json::json!({"sinks": [
            {"path": "results.zarr", "variables": ["Air.T"]}
        ]});
        fs::write(&rc, config.to_string()).unwrap();
        let lp = load_plan::<f64>(&f.plan()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let result = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        assert_eq!(
            result.outputs.iter().map(|x| x.0).collect::<Vec<_>>(),
            [0.0, 0.3]
        );
        let store = Arc::new(FilesystemStore::new(f.0.join("results.zarr")).unwrap());
        assert_eq!(
            read_output_manifest(store.as_ref()).unwrap()["n_records"],
            2
        );
        let err = spec
            .forward(&spec.u0(), &spec.problem.p)
            .unwrap_err()
            .to_string();
        assert!(err.contains("existing output stream"), "{err}");
    }

    #[test]
    fn nearby_hit_multiple_supplies_the_sink_stop() {
        let f = Fixture::new();
        let rc = f.0.join("zarr.run.json");
        let mut config = read(&rc);
        config["schedule"]["dt"] = "step".into();
        config["step"]["dt"] = 0.1.into();
        config["step"]["hit_multiples"] = 0.1.into();
        config["output"].as_object_mut().unwrap().remove("saveat");
        config["output"]["sinks"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
        config["output"]["sinks"][0]["saveat"] = 0.10000000000000002.into();
        fs::write(&rc, config.to_string()).unwrap();
        let lp = load_plan::<f64>(&f.plan()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        let store = group(&f.0.join("results.zarr"), "grids/air");
        let time = read_record(store, "time", 1, &Region::default()).unwrap();
        assert!(matches!(time, TypedVec::F64(v) if v == [0.1]));
    }

    #[test]
    fn scoped_leaf_streams_merged_records() {
        let f = Fixture::new();
        let rc = f.0.join("zarr.run.json");
        let mut config = read(&rc);
        let model = f.0.join("model.esm");
        let mut air_model = read(&model);
        air_model["models"].as_object_mut().unwrap().remove("Sea");
        air_model["models"]["Air"]["equations"][1]["rhs"] =
            serde_json::json!({"op": "*", "args": [-0.125, "tracer"]});
        fs::write(&model, air_model.to_string()).unwrap();
        config["operators"]["trend"]["select"]["components"] = serde_json::json!(["Air"]);
        config["schedule"]["control"] = serde_json::json!({"dt_scope": "cell"});
        config["output"]["sinks"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
        fs::write(&rc, config.to_string()).unwrap();
        let p = f.plan();
        let lp = load_plan::<f64>(&p).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let result = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        assert!(result.tape.records.is_empty());
        assert_eq!(result.checkpoint_count(), 2);
        let expected = read(&f.0.join("expected.json"));
        let output = &read(&p.join("plan.json"))["output"];
        verify_records(&f.0.join("results.zarr"), &expected["records"], output);
    }

    #[test]
    fn stream_only_keeps_the_planned_adjoint_cadence() {
        let f = Fixture::new();
        let rc = f.0.join("zarr.run.json");
        let mut config = read(&rc);
        config["step"]["dt"] = 0.1.into();
        config["output"]["sinks"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
        config["adjoint"] =
            serde_json::json!({"functional": {"sum": "Air.T", "over": "saveat"}, "wrt": ["u0"]});
        fs::write(&rc, config.to_string()).unwrap();
        let lp = load_plan::<f64>(&f.plan()).unwrap();
        let dofs = lp.state_dofs["Air.T"].clone();
        let spec =
            RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, Some(&[0.3])).unwrap();
        let result = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        assert_eq!(
            result.outputs.iter().map(|o| o.0).collect::<Vec<_>>(),
            [0.0, 0.3]
        );
        let grad = spec.gradient(&result, &spec.problem.p).unwrap();
        assert!((grad.functional - 1938.6).abs() < 1.0e-10);
        assert!(dofs.iter().all(|&i| grad.u0[i] == 3.0));
    }

    #[test]
    fn failed_record_keeps_its_group_prefix_and_reports_other_commits() {
        let f = Fixture::new();
        let path = f.0.join("results.zarr");
        let mut lp = load_plan::<f64>(&f.plan()).unwrap();
        lp.problem.operators[0] = Arc::new(Observe {
            op: lp.problem.operators[0].clone(),
            store: path.clone(),
            saw_interior: Arc::new(AtomicBool::new(false)),
            inject: true,
            injected: AtomicBool::new(false),
        });
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let error = spec
            .forward(&spec.u0(), &spec.problem.p)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("grids/sea") && error.contains("t=0.3"),
            "{error}"
        );
        assert!(error.contains("grids/air\": 4"), "{error}");
        assert_eq!(prefix(&path, "grids/air"), 4);
        assert_eq!(prefix(&path, "grids/sea"), 2);
        let sea = group(&path, "grids/sea");
        let region = Region::default();
        assert!(read_record(sea.clone(), "Sea.height", 1, &region).is_ok());
        assert!(read_record(sea, "Sea.height", 2, &region).is_err());
    }

    /// Every file under `root`, by relative path, with its bytes. An output
    /// manifest's `created_at` is the wall-clock second of its last write
    /// (EarthSciIO), which two uninterrupted runs differ in too: it is
    /// blanked, and every other byte compared.
    fn tree(root: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
        let mut out = std::collections::BTreeMap::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    let mut bytes = fs::read(&p).unwrap();
                    if p.file_name().is_some_and(|n| n == "output_manifest.json") {
                        let s = String::from_utf8(bytes).unwrap();
                        let key = "\"created_at\":";
                        let k = s.find(key).expect("a manifest's created_at") + key.len();
                        let open = k + s[k..].find('"').unwrap() + 1;
                        let close = open + s[open..].find('"').unwrap();
                        bytes = format!("{}{}", &s[..open], &s[close..]).into_bytes();
                    }
                    out.insert(p.strip_prefix(root).unwrap().to_path_buf(), bytes);
                }
            }
        }
        out
    }

    /// An operator whose tendency doubles after `after`: a run that goes
    /// wrong after a restart, whose later records must go.
    struct PoisonAfter {
        op: Arc<dyn Operator<f64>>,
        after: f64,
    }

    impl Operator<f64> for PoisonAfter {
        fn name(&self) -> &str {
            self.op.name()
        }
        fn structure(&self) -> Structure {
            self.op.structure()
        }
        fn depends_on_t(&self) -> bool {
            self.op.depends_on_t()
        }
        fn linear_in_u(&self) -> bool {
            self.op.linear_in_u()
        }
        fn writes(&self) -> Vec<usize> {
            self.op.writes()
        }
        fn rhs(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64) {
            self.op.rhs(out, u, p, t);
            if t > self.after {
                out.iter_mut().for_each(|x| *x *= 2.0);
            }
        }
        fn jvp_u(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64, v: &[f64]) {
            self.op.jvp_u(out, u, p, t, v);
        }
        fn vjp_u(&self, out: &mut [f64], u: &[f64], p: &[f64], t: f64, v: &[f64]) {
            self.op.vjp_u(out, u, p, t, v);
        }
    }

    fn restart_files(dir: &Path) -> Vec<usize> {
        earthsci_integrator::restart::list(dir)
            .unwrap()
            .into_iter()
            .map(|x| x.0)
            .collect()
    }

    #[test]
    fn a_resumed_run_writes_the_uninterrupted_store_byte_for_byte() {
        // Straight through, then moved aside: the second run writes the
        // same paths, which the stores' manifests record.
        let b = Fixture::new();
        restart_config(&b.0.join("zarr.run.json"));
        let plan_dir = b.plan();
        let lp = load_plan::<f64>(&plan_dir).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let straight = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        let restart = b.0.join("restart");
        assert_eq!(restart_files(&restart), [1, 2, 3]);
        fs::rename(b.0.join("results.zarr"), b.0.join("straight.zarr")).unwrap();
        fs::rename(&restart, b.0.join("straight_restart")).unwrap();

        // A job that goes wrong after the restart at 0.2 and is killed
        // before its next restart: its wrong records at 0.3 are in the store.
        let mut lp = load_plan::<f64>(&plan_dir).unwrap();
        lp.problem.operators[0] = Arc::new(PoisonAfter {
            op: lp.problem.operators[0].clone(),
            after: 0.2,
        });
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        fs::remove_file(restart.join(earthsci_integrator::restart::file_name(3))).unwrap();
        assert_eq!(prefix(&b.0.join("results.zarr"), "grids/air"), 4);
        assert_ne!(
            tree(&b.0.join("straight.zarr")),
            tree(&b.0.join("results.zarr"))
        );

        // The next job, the same plan: from the latest restart, 0.2.
        let lp = load_plan::<f64>(&plan_dir).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let resumed = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        assert_eq!(resumed.outputs.first().unwrap().0, 0.2);
        let bits = |u: &[f64]| u.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(resumed.final_state()), bits(straight.final_state()));
        assert_eq!(
            (resumed.accepted, resumed.rejected, resumed.rhs_calls),
            (straight.accepted, straight.rejected, straight.rhs_calls)
        );
        let (ta, tb) = (
            tree(&b.0.join("straight.zarr")),
            tree(&b.0.join("results.zarr")),
        );
        let differ: Vec<_> = ta
            .keys()
            .chain(tb.keys())
            .filter(|k| ta.get(*k) != tb.get(*k))
            .map(|k| {
                let s = |m: &std::collections::BTreeMap<PathBuf, Vec<u8>>| {
                    m.get(k).map(|b| String::from_utf8_lossy(b).into_owned())
                };
                format!("{}:\n  {:?}\n  {:?}", k.display(), s(&ta), s(&tb))
            })
            .collect();
        assert!(
            differ.is_empty(),
            "the stores differ:\n{}",
            differ.join("\n")
        );
        // The restart files too: two from the job that went wrong, one from
        // the job that resumed.
        assert_eq!(restart_files(&restart), [1, 2, 3]);
        assert_eq!(tree(&b.0.join("straight_restart")), tree(&restart));
        let expected = read(&b.0.join("expected.json"));
        let output = &read(&plan_dir.join("plan.json"))["output"];
        verify_records(&b.0.join("results.zarr"), &expected["records"], output);

        // A fresh run refuses a directory that holds restart files.
        let rc = b.0.join("zarr.run.json");
        let mut config = read(&rc);
        config["restart"].as_object_mut().unwrap().remove("from");
        fs::write(&rc, config.to_string()).unwrap();
        let lp = load_plan::<f64>(&b.plan()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let err = spec
            .forward(&spec.u0(), &spec.problem.p)
            .unwrap_err()
            .to_string();
        assert!(err.contains("already holds restart files"), "{err}");
    }

    #[test]
    fn a_restart_file_of_another_run_is_refused() {
        let a = Fixture::new();
        let rc = a.0.join("zarr.run.json");
        let mut config = restart_config(&rc);
        config["output"]["sinks"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
        fs::write(&rc, config.to_string()).unwrap();
        let lp = load_plan::<f64>(&a.plan()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        // The same model on a longer interval, from the first run's file.
        let file =
            a.0.join("restart")
                .join(earthsci_integrator::restart::file_name(1));
        config["time"] = serde_json::json!({"start": 0, "end": 0.4});
        config["restart"] = serde_json::json!({"path": "restart2", "every": 0.1, "from": file});
        config["output"]["sinks"][0]["path"] = "results2.zarr".into();
        fs::write(&rc, config.to_string()).unwrap();
        let lp = load_plan::<f64>(&a.plan()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let err = spec
            .forward(&spec.u0(), &spec.problem.p)
            .unwrap_err()
            .to_string();
        assert!(err.contains("written for the interval"), "{err}");
    }

    /// A job under `from: "latest"` killed before its first restart file
    /// leaves streams and no restart: the next job, the same plan, starts
    /// over at t0 and writes the uninterrupted run's stores (D198). Without
    /// `every` the only restart is at the end of the run.
    #[test]
    fn a_job_killed_before_its_first_restart_is_resubmitted_unchanged() {
        for every in [true, false] {
            let b = Fixture::new();
            let rc = b.0.join("zarr.run.json");
            let mut config = restart_config(&rc);
            if !every {
                config["step"] = serde_json::json!({"dt": 0.1, "hit": ["output"]});
                config["restart"] = serde_json::json!({"path": "restart", "from": "latest"});
                fs::write(&rc, config.to_string()).unwrap();
            }
            let plan_dir = b.plan();
            let run = |poison: bool| {
                let mut lp = load_plan::<f64>(&plan_dir).unwrap();
                if poison {
                    lp.problem.operators[0] = Arc::new(PoisonAfter {
                        op: lp.problem.operators[0].clone(),
                        after: 0.0,
                    });
                }
                let spec =
                    RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
                spec.forward(&spec.u0(), &spec.problem.p).unwrap()
            };
            let restart = b.0.join("restart");
            run(false);
            fs::rename(b.0.join("results.zarr"), b.0.join("straight.zarr")).unwrap();
            fs::rename(&restart, b.0.join("straight_restart")).unwrap();
            // The killed job: wrong records in the stores, no restart file.
            run(true);
            fs::remove_dir_all(&restart).unwrap();
            assert_ne!(
                tree(&b.0.join("straight.zarr")),
                tree(&b.0.join("results.zarr"))
            );
            run(false);
            assert_eq!(
                tree(&b.0.join("straight.zarr")),
                tree(&b.0.join("results.zarr")),
                "every: {every}"
            );
            assert_eq!(tree(&b.0.join("straight_restart")), tree(&restart));
        }
    }

    /// A restart file whose plan or start differs only where the earlier
    /// checks do not look, another leaf step or another initial state, is
    /// refused (`restart_run_mismatch`, spec/tape.md §6).
    #[test]
    fn a_restart_file_of_another_plan_or_start_is_refused() {
        let a = Fixture::new();
        let rc = a.0.join("zarr.run.json");
        let mut config = restart_config(&rc);
        let lp = load_plan::<f64>(&a.plan()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        let files = tree(&a.0.join("restart"));

        // The leaf's step, which the interval, macro step and methods
        // do not show.
        config["schedule"]["dt"] = 0.025.into();
        fs::write(&rc, config.to_string()).unwrap();
        let lp = load_plan::<f64>(&a.plan()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let err = spec
            .forward(&spec.u0(), &spec.problem.p)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("restart_run_mismatch") && err.contains("another plan"),
            "{err}"
        );

        // The same plan from another initial state.
        config["schedule"]["dt"] = 0.04.into();
        fs::write(&rc, config.to_string()).unwrap();
        let lp = load_plan::<f64>(&a.plan()).unwrap();
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let mut u0 = spec.u0();
        u0[0] += 1.0;
        let err = spec.forward(&u0, &spec.problem.p).unwrap_err().to_string();
        assert!(
            err.contains("restart_run_mismatch") && err.contains("initial state"),
            "{err}"
        );
        // Neither refusal touched the restart files.
        assert_eq!(files, tree(&a.0.join("restart")));
        // The same plan and start resumes.
        spec.forward(&spec.u0(), &spec.problem.p).unwrap();
    }

    /// Stores behind the newest restart files, as a machine that crashed
    /// before its writes reached the disk can leave them: `from: "latest"`
    /// falls back to the newest restart file they reach (D198).
    #[test]
    fn a_store_behind_the_latest_restart_falls_back_to_an_older_one() {
        use earthsciio::{Role, ZarrStreamWriter};
        let b = Fixture::new();
        restart_config(&b.0.join("zarr.run.json"));
        let plan_dir = b.plan();
        let run = || {
            let lp = load_plan::<f64>(&plan_dir).unwrap();
            let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
            spec.forward(&spec.u0(), &spec.problem.p)
        };
        run().unwrap();
        let restart = b.0.join("restart");
        let (store0, restart0) = (tree(&b.0.join("results.zarr")), tree(&restart));
        // Keep only the records up to 0.1.
        for name in ["grids/air", "grids/sea"] {
            let dest = b.0.join("results.zarr").join(name);
            let w = ZarrStreamWriter::resume(
                group(&b.0.join("results.zarr"), name),
                &dest.to_string_lossy(),
                Role::Single,
                Region::default(),
                Some(0.1),
            )
            .unwrap();
            w.close(&[]).unwrap();
        }
        assert_eq!(prefix(&b.0.join("results.zarr"), "grids/air"), 2);
        let resumed = run().unwrap();
        assert_eq!(resumed.outputs.first().unwrap().0, 0.1);
        assert_eq!(store0, tree(&b.0.join("results.zarr")));
        assert_eq!(restart0, tree(&restart));

        // A store behind every restart file is refused.
        for name in ["grids/air", "grids/sea"] {
            let dest = b.0.join("results.zarr").join(name);
            let w = ZarrStreamWriter::resume(
                group(&b.0.join("results.zarr"), name),
                &dest.to_string_lossy(),
                Role::Single,
                Region::default(),
                Some(0.0),
            )
            .unwrap();
            w.close(&[]).unwrap();
        }
        let err = run().unwrap_err().to_string();
        assert!(err.contains("the store holds 1 records"), "{err}");
    }
}
