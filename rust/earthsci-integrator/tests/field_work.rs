//! The work a grouped subcycle does on a gridded field held in the
//! parameter vector (spec/adjoint.md §6.3, D279) does not grow with its
//! number of groups: one group per cell, step bindings (`bind_dt`), a
//! post-map parameter vector, pooled lanes, and a macro step that ends at a
//! forcing refresh, whose last stages read the other forcing set. The
//! counts are the process's, so this file holds one test.
//! The RK4 case uses a Float32 model and field.
//!
//! The data are the monthly inventory files of the `data_monthly` toy
//! (spec/toy-problems.md §4.5), read as two-record brackets so the
//! first record changes at the refresh boundary on 2016-02-01.

// These models read data, which needs EarthSciIO (the `esio` feature).
#![cfg(feature = "esio")]

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lanes::NODE_LANES_SERVED;
use earthsci_integrator::planned::field_work::{counts, set_enabled, Counts};
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::threads_started;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;

const DAY: f64 = 86400.0;
const HOUR: f64 = 3600.0;
const LEAF_STEP: f64 = HOUR / 2.0;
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
/// first, so the group runs at a parameter vector of its own.
fn model(n: usize, map: bool) -> Value {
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
    if !map {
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
fn run(n: usize, alg: &str, map: bool) -> RunSpec<f64> {
    let name = format!("field_work_{n}_{alg}_{map}");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("field_work");
    std::fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join(format!("{name}.esm"));
    std::fs::write(&model_path, serde_json::to_vec(&model(n, map)).unwrap()).unwrap();
    let group = json!({
        "group": ["cell"], "limits": [{"max": LEAF_STEP}], "resolution": "none",
        "subcycle": {"leaf": "source", "alg": alg, "dt": "step", "bind_dt": {"Box.e": "leaf"}},
    });
    let mut operators = json!({"source": {"select": {"components": "Box"}}});
    let schedule = if map {
        operators["update"] = json!({"map": {"Box.k": "Box.new_k"}});
        json!({"sequence": [{"map": "update"}, group]})
    } else {
        group
    };
    let rc = json!({
        "esm_integrator": "0.1.0", "model": format!("{name}.esm"),
        "operators": operators,
        "schedule": schedule,
        "step": {"dt": HOUR, "hit": ["forcing_refresh"]},
    });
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
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    assert_eq!(lp.timeline.refresh_times(), [tspan.1]);
    if !map {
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
    RunSpec::with_problem(lp.problem, &lp.run_config, tspan, None).unwrap()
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

fn reference(cell: usize, map: bool) -> f64 {
    // make_data.py writes E(m, i) = 1e-6 * (m + i) per day.
    // E[1, 1] reads file cell 2 of the bracket's first record.
    let january = (INVENTORY_SCALE / DAY) * 3e-6;
    let february = (INVENTORY_SCALE / DAY) * 4e-6;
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

#[test]
fn field_work_does_not_grow_with_the_number_of_groups() {
    set_enabled(true);
    let cases = [("RK4", false), ("ForwardEuler", true)];
    let modes = [Mode::Serial, Mode::Threads, Mode::Lockstep, Mode::Pooled];
    let sizes = [16, 64, 256];
    let mut failed = Vec::new();
    for (alg, map) in cases {
        for mode in modes {
            let mut per_size: Vec<(usize, Counts)> = Vec::new();
            for n in sizes {
                let spec = run(n, alg, map);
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
                    let expected = reference(cell, map);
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
    assert!(failed.is_empty(), "work grows with the groups: {failed:#?}");
}
