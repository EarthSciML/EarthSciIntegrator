//! The work a grouped subcycle does on a gridded field held in the
//! parameter vector (spec/adjoint.md §6.3, D279) does not grow with its
//! number of groups: one group per cell, step bindings (`bind_dt`), a
//! post-map parameter vector, pooled lanes, and a macro step that ends at a
//! forcing refresh, whose last stages read the other forcing set. The
//! RK4 case uses a Float32 model and field. An adjoint's tape holds the
//! parameter vector once per macro step, not once per step. The counts are
//! the process's, so the tests take turns ([`SERIAL`]).
//!
//! The data are the monthly inventory files of the `data_monthly` toy
//! (spec/toy-problems.md §4.5), read as two-record brackets so the
//! first record changes at the refresh boundary on 2016-02-01.

// These models read data, which needs EarthSciIO (the `esio` feature).
#![cfg(feature = "esio")]

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lanes::NODE_LANES_SERVED;
use earthsci_integrator::leaf::{LeafCall, StepData};
use earthsci_integrator::planned::field_work::{counts, set_enabled, Counts};
use earthsci_integrator::planned::{load_field_work_plan, load_plan_with};
use earthsci_integrator::schedule::{AdjRecord, RunSpec};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator::threads_started;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use earthsci_integrator_solvers::Scalar;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;

/// The counts are the process's: one test counts at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const DAY: f64 = 86400.0;
const HOUR: f64 = 3600.0;
const LEAF_STEP: f64 = HOUR / 2.0;
/// The adjoint case's leaf step.
const STEP: f64 = 320.0;
// Keep the January-to-February change visible beside the bound value of e.
const INVENTORY_SCALE: f64 = 1e12;

fn inventory_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/toys/data_monthly")
        .canonicalize()
        .unwrap()
}

/// `n` cells of `u_i' = -k u_i + s_i (e + E_1)`, with the field `s` and the
/// monthly inventory's first record `E`; with `map`, a map sets `k` from `new_k`
/// first, so the group runs at a parameter vector of its own; with `f32`, in
/// Float32.
fn model(n: usize, map: bool, f32: bool) -> Value {
    let ix = |v: &str, i: Value| json!({"op": "index", "args": [v, i]});
    let mut doc = json!({
        "esm": "1.3.0", "metadata": {"name": "field_work"},
        "domain": {"temporal": {"reference_time": "2016-01-01T00:00:00Z"}},
        "index_sets": {
            "cell": {"kind": "interval", "size": n},
            "rec": {"kind": "interval", "size": 2, "records": true},
            "x": {"kind": "interval", "size": 3},
        },
        "data_sources": {"Inventory": {
            "kind": "grid",
            "source": {"url_template": format!("{}/inv_point_2016{{date:%m}}.nc", inventory_dir().display())},
            "temporal": {
                "start": "2016-01-01T00:00:00Z", "frequency": "P1M", "file_period": "P1M",
                "records_per_file": 1, "time_variable": "time",
            },
            "metadata": {"esio_format": "netcdf"},
        }},
        "models": {"Box": {
            "variables": {
                "u": {"type": "unknown", "units": "1", "shape": ["cell"], "default": 1.0},
                "k": {"type": "parameter", "units": "1/s", "default": 1e-4},
                "e": {"type": "parameter", "units": "1/s", "default": 1e-5},
                "s": {"type": "parameter", "units": "1", "shape": ["cell"], "default": 1.0},
                "E": {
                    "type": "parameter", "units": "1/s", "shape": ["rec", "x"], "default": 1e-11,
                    "update": {"kind": "data", "source": "Inventory", "from": {
                        "file_variable": "E_day",
                        "unit_conversion": {"op": "/", "args": [INVENTORY_SCALE, DAY]},
                        "select": {"axes": [{"range": {"start": 1, "stop": 4}}]},
                    }},
                },
            },
            "equations": [{
                "lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                        "ranges": {"i": {"from": "cell"}},
                        "expr": {"op": "+", "args": [
                            {"op": "*", "args": [-1, "k", ix("u", json!("i"))]},
                            {"op": "*", "args": [ix("s", json!("i")),
                                {"op": "+", "args": ["e", {"op": "index", "args": ["E", 1, 1]}]}]},
                        ]}},
            }],
        }},
    });
    if f32 {
        doc["domain"]["element_type"] = json!("Float32");
    }
    if map {
        let b = &mut doc["models"]["Box"];
        b["variables"]["new_k"] = json!({"type": "unknown", "units": "1/s"});
        b["equations"]
            .as_array_mut()
            .unwrap()
            .push(json!({"lhs": "new_k", "rhs": {"op": "*", "args": [0.5, "k"]}}));
    }
    doc
}

/// A run of `n` cells, one group per cell, of the leaf `alg` with `e` bound
/// to the leaf's step; with `map`, after a map that writes `k`. Two macro
/// steps of an hour with two substeps each, the second ending at the refresh.
/// With `adjoint`, the leaf over every cell instead (a grouped subcycle has
/// no adjoint), in Float64, with the gradient of the final `u`'s sum.
fn run<T: Scalar>(n: usize, alg: &str, map: bool, adjoint: bool) -> RunSpec<T> {
    let name = format!("field_work_{n}_{alg}_{map}_{adjoint}");
    let f32 = !map && !adjoint;
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("field_work");
    std::fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join(format!("{name}.esm"));
    std::fs::write(
        &model_path,
        serde_json::to_vec(&model(n, map, f32)).unwrap(),
    )
    .unwrap();
    let group = json!({
        "group": ["cell"], "limits": [{"max": LEAF_STEP}], "resolution": "none",
        "subcycle": {"leaf": "source", "alg": alg, "dt": "step", "bind_dt": {"Box.e": "leaf"}},
    });
    let mut operators = json!({"source": {"select": {"components": "Box"}}});
    let schedule = if adjoint {
        json!({"leaf": "source", "alg": alg, "dt": STEP, "bind_dt": {"Box.e": "leaf"}})
    } else if map {
        operators["update"] = json!({"map": {"Box.k": "Box.new_k"}});
        json!({"sequence": [{"map": "update"}, group]})
    } else {
        group
    };
    let mut rc = json!({
        "esm_integrator": "0.1.0", "model": format!("{name}.esm"),
        "operators": operators,
        "schedule": schedule,
        "step": {"dt": HOUR, "hit": ["forcing_refresh"]},
    });
    if adjoint {
        rc["adjoint"] = json!({
            "functional": {"sum": "Box.u", "over": "final"},
            "wrt": ["u0", "params:Box.k", "fields:Box.s"],
        });
    }
    let rc_path = dir.join(format!("{name}.run.json"));
    std::fs::write(&rc_path, serde_json::to_vec(&rc).unwrap()).unwrap();
    let plan_dir = dir.join(format!("{name}.plan"));
    let _ = std::fs::remove_dir_all(&plan_dir);
    let tspan = (31.0 * DAY - 2.0 * HOUR, 31.0 * DAY);
    let options = Options {
        time: Some(json!({"start": tspan.0, "end": tspan.1})),
        ..Options::default()
    };
    plan(&rc_path, &options, &AstDiffBands)
        .and_then(|p| p.write(&plan_dir))
        .unwrap();
    let data = DataOptions {
        model: Some(model_path),
        cache_dir: Some(dir.join("esio-cache")),
        fields: vec!["Box.s".into()],
        ..Default::default()
    };
    let lp = if f32 {
        load_field_work_plan::<T>(&plan_dir, &data)
    } else {
        load_plan_with::<T>(&plan_dir, &data)
    }
    .unwrap();
    assert_eq!(lp.timeline.refresh_times(), [tspan.1]);
    if f32 {
        assert!(lp.timeline.document_programs().iter().any(|prog| {
            prog.program().precision().is_f32()
                && prog
                    .program()
                    .forcing_slots()
                    .iter()
                    .any(|s| s.name == "Box.s")
        }));
    }
    assert_eq!(
        lp.problem
            .param_names
            .iter()
            .filter(|p| p.starts_with("Box.s["))
            .count(),
        n,
        "the field is held in p"
    );
    if !adjoint {
        return RunSpec::with_problem(lp.problem, &lp.run_config, tspan, None).unwrap();
    }
    // The plan's resolved schedule and step, with the run's adjoint.
    let pj: Value =
        serde_json::from_slice(&std::fs::read(plan_dir.join("plan.json")).unwrap()).unwrap();
    let rc = RunConfig::from_value(&json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": rc["adjoint"],
    }))
    .unwrap();
    let refresh = lp.timeline.refresh_times();
    RunSpec::with_problem_and_tstops(lp.problem, &rc, tspan, None, refresh).unwrap()
}

/// How the groups run.
#[derive(Debug, Clone, Copy)]
enum Mode {
    /// One after another on the calling thread.
    Serial,
    /// On threads, each group alone.
    Threads,
    /// In lock-step batches of lanes (D232), which pooled lanes allow.
    Lockstep,
    /// As lanes of pooled batches, each lane on a fresh thread (D231).
    Pooled,
}

const THREADS: usize = 4;
const LANES: usize = 4;
const MACRO_STEPS: u64 = 2;

fn field_value(cell: usize) -> f64 {
    0.75 + (cell + 1) as f64 / 1000.0
}

fn inventory() -> (f64, f64) {
    // make_data.py writes E(m, i) = 1e-6 * (m + i) per day.
    // E[1, 1] reads file cell 2 of the bracket's first record.
    (
        (INVENTORY_SCALE / DAY) * 3e-6,
        (INVENTORY_SCALE / DAY) * 4e-6,
    )
}

fn reference(cell: usize, map: bool) -> f64 {
    let (january, february) = inventory();
    let mut u = 1.0;
    let mut k = 1e-4;
    let s = if map {
        field_value(cell)
    } else {
        f64::from(field_value(cell) as f32)
    };
    for step in 0..MACRO_STEPS {
        if map {
            k *= 0.5;
        }
        let rhs = |v, inventory| -k * v + s * (LEAF_STEP + inventory);
        for substep in 0..2 {
            let a = rhs(u, january);
            if map {
                u += LEAF_STEP * a;
            } else {
                let b = rhs(u + LEAF_STEP / 2.0 * a, january);
                let c = rhs(u + LEAF_STEP / 2.0 * b, january);
                let final_forcing = if step == MACRO_STEPS - 1 && substep == 1 {
                    february
                } else {
                    january
                };
                let d = rhs(u + LEAF_STEP * c, final_forcing);
                u += LEAF_STEP / 6.0 * (a + 2.0 * b + 2.0 * c + d);
            }
        }
    }
    u
}

/// Forward sensitivity of one cell to its field element on the frozen tape.
/// Differentiating the linear RHS gives v' = -k v + h + E, with v(0) = 0.
fn reference_field_cotangent(steps: &[[f64; 2]], k: f64, refresh: f64) -> f64 {
    let (january, february) = inventory();
    let mut v = 0.0;
    for &[t, h] in steps {
        let rhs = |v, inventory| -k * v + h + inventory;
        let a = rhs(v, january);
        let b = rhs(v + h / 2.0 * a, january);
        let c = rhs(v + h / 2.0 * b, january);
        let d = rhs(v + h * c, if t + h == refresh { february } else { january });
        v += h / 6.0 * (a + 2.0 * b + 2.0 * c + d);
    }
    v
}

#[test]
fn field_work_does_not_grow_with_the_number_of_groups() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_enabled(true);
    // The Float32 model is loaded as f32: as f64 it is refused (D307).
    let mut failed = grows::<f32>(&[("RK4", false)]);
    failed.extend(grows::<f64>(&[("ForwardEuler", true)]));
    assert!(failed.is_empty(), "work grows with the groups: {failed:#?}");
}

/// The cases and modes whose field work grows with the number of groups.
fn grows<T: Scalar>(cases: &[(&str, bool)]) -> Vec<String> {
    let modes = [Mode::Serial, Mode::Threads, Mode::Lockstep, Mode::Pooled];
    let sizes = [16, 64, 256];
    let mut failed = Vec::new();
    for &(alg, map) in cases {
        for mode in modes {
            let mut per_size: Vec<(usize, Counts)> = Vec::new();
            for n in sizes {
                let spec = run::<T>(n, alg, map, false);
                spec.set_lanes(LANES);
                match mode {
                    Mode::Serial => spec.set_threads(1),
                    Mode::Threads => spec.set_threads(THREADS),
                    Mode::Lockstep => {
                        spec.set_threads(THREADS);
                        spec.set_pooled_lanes(true);
                        spec.set_min_lockstep_lanes(2);
                        spec.set_lockstep_nodes(true);
                    }
                    Mode::Pooled => {
                        spec.set_threads(THREADS);
                        spec.set_pooled_lanes(true);
                        spec.set_min_lockstep_lanes(usize::MAX);
                    }
                }
                let mut p = spec.problem.p.clone();
                let start = p.len() - n;
                for (cell, value) in p[start..].iter_mut().enumerate() {
                    *value = field_value(cell);
                }
                let before = counts();
                let node_lanes_before = NODE_LANES_SERVED.load(Relaxed);
                let threads_before = threads_started();
                let out = spec.forward(&spec.u0(), &p).unwrap();
                let work = counts().since(before);
                if matches!(mode, Mode::Lockstep) {
                    assert!(
                        NODE_LANES_SERVED.load(Relaxed) > node_lanes_before,
                        "{alg}, {n} cells"
                    );
                } else if matches!(mode, Mode::Pooled) {
                    assert!(threads_started() - threads_before >= n);
                }
                assert_eq!(out.final_state().len(), n);
                let rtol = if map { 1e-12 } else { 2e-6 };
                for (cell, &actual) in out.final_state().iter().enumerate() {
                    let (actual, expected) = (actual.to_f64(), reference(cell, map));
                    assert!(
                        (actual - expected).abs() <= rtol * expected.abs(),
                        "{alg} {mode:?}, {n} cells, cell {cell}: {actual} != {expected}"
                    );
                }
                per_size.push((n, work));
            }
            // Field work is bounded by scopes and forcing refreshes. A
            // step binding's copy of p is taken once per active binding,
            // at most one per lane of each thread, in each macro step.
            let (_, first) = per_size[0];
            let grows = per_size.iter().any(|(_, w)| {
                w.field_copies != first.field_copies
                    || w.field_comparisons != first.field_comparisons
                    || w.field_comparisons > 2 * MACRO_STEPS
                    || w.parameter_vectors > MACRO_STEPS * (THREADS * LANES) as u64
            });
            if grows {
                failed.push(format!("{alg} map={map} {mode:?}: {per_size:?}"));
            }
        }
    }
    failed
}

/// The adjoint of an RK4 leaf over every cell, with its step size bound
/// (a grouped subcycle has no adjoint): its tape holds the parameter vector
/// once per macro step and, per step, only the bound step size, and its
/// reverse pass reads them without copying the vector per step (D279). So
/// the copies of the vector do not grow with the steps or the cells, and
/// the taped parameter bytes are one vector per macro step.
#[test]
fn adjoint_tape_holds_the_parameter_vector_once_per_macro_step() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_enabled(true);
    let mut per_size: Vec<(usize, Counts)> = Vec::new();
    for n in [16, 64, 256] {
        let spec = run::<f64>(n, "RK4", false, true);
        let p = spec.problem.p.clone();
        let before = counts();
        let started = std::time::Instant::now();
        let out = spec.forward(&spec.u0(), &p).unwrap();
        let g = spec.gradient(&out, &p).unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let work = counts().since(before);
        assert!(g
            .p
            .iter()
            .zip(&spec.wrt_p)
            .all(|(x, &w)| !w || x.is_finite()));
        let steps: Vec<_> = out
            .tape
            .records
            .iter()
            .filter_map(|rec| match rec {
                TapeRecord::Leaf { steps, .. } => Some(steps.as_slice()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect();
        assert!(steps.iter().any(|&[_, h]| h == STEP));
        assert!(steps.iter().any(|&[_, h]| h < STEP));
        let k = spec
            .problem
            .param_names
            .iter()
            .position(|name| name == "Box.k")
            .unwrap();
        let expected = reference_field_cotangent(&steps, p[k], spec.tspan.1);
        for (cell, &actual) in g.p[p.len() - n..].iter().enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-12 * expected.abs(),
                "{n} cells, cell {cell}: field cotangent {actual} != {expected}"
            );
        }
        eprintln!(
            "adjoint RK4 cells={n} steps={}: parameter vectors {}, field copies {}, \
             field comparisons {}, taped parameter bytes {} ({seconds:.3} s)",
            steps.len(),
            work.parameter_vectors,
            work.field_copies,
            work.field_comparisons,
            work.taped_parameter_bytes
        );
        // Per macro step: the step-binding buffer of the forward run and of
        // the gradient's replay, the vector the tape holds, and the reverse
        // pass's buffer for its bound steps.
        // A scope compares the field with the last forcing set's, at most
        // once per macro step of the forward run and of the replay.
        let vector = (8 * p.len()) as u64;
        let bound = 16 * steps.len() as u64;
        if work.parameter_vectors > 4 * MACRO_STEPS
            || work.field_comparisons > 2 * MACRO_STEPS
            || work.taped_parameter_bytes > MACRO_STEPS * vector + bound
        {
            per_size.push((n, work));
        }
    }
    assert!(
        per_size.is_empty(),
        "the tape grows with the steps: {per_size:?}"
    );
}

#[test]
fn public_leaf_steps_expose_owned_parameter_vectors() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let spec = run::<f64>(16, "RK4", false, true);
    let leaf = &spec.schedule.leaves[0];
    let p = &spec.problem.p;
    let t0 = spec.tspan.0;
    let call = LeafCall {
        p,
        t0,
        t1: t0 + HOUR,
        delta: HOUR,
        macro_dt: HOUR,
        stops: &[],
        no_reuse: &[],
        replay: None,
        replay_shards: None,
        record_stages: true,
        tight_newton: false,
        macro_step: 0,
        reuse_factor: None,
    };
    let out = leaf
        .invoke(&mut spec.u0(), &mut leaf.initial_persist(), &call)
        .unwrap();
    assert!(!out.stage_data.is_empty());
    let mut records = Vec::new();
    spec.macro_step(
        0,
        &mut spec.u0(),
        &mut [leaf.initial_persist()],
        p,
        t0,
        t0 + HOUR,
        HOUR,
        None,
        Some(&mut records),
        &mut Default::default(),
    )
    .unwrap();
    let [AdjRecord::Leaf { steps, .. }] = records.as_slice() else {
        panic!("expected one leaf record");
    };
    assert_eq!(steps.len(), out.stage_data.len());
    let e = spec
        .problem
        .param_names
        .iter()
        .position(|name| name == "Box.e")
        .unwrap();
    for (step, recorded) in out.stage_data.into_iter().zip(steps) {
        let params: &[f64] = &step.p;
        let mut expected = p.clone();
        expected[e] = step.h;
        assert_eq!(params, expected.as_slice());
        assert_eq!(params, recorded.p.as_slice());
        let owned: StepData<f64> = StepData {
            p: expected,
            ..step
        };
        assert_eq!(owned.p[e], owned.h);
    }
}
