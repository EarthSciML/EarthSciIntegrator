//! The M3 cases (spec/toy-problems.md §5; spec/partitioning.md §9): each
//! case is planned by the Rust planner once per `invariance` variant and
//! run, and the runs must be the same bit for bit; `scope_agreement`
//! compares a case with the one that differs only in `dt_scope`.
//! `cross_language` runs in CI on both implementations' result files.

// These models read data, which needs EarthSciIO (the `esio` feature).
#![cfg(feature = "esio")]

use earthsci_integrator::conformance::Outcome;
use earthsci_integrator::conformance_m2::{write_result, Case, Check, RunResult};
use earthsci_integrator::conformance_m3::{
    bitwise_same, resume_and_concurrent_runs, run_plan_configured, scope_agreement, unit_counts,
    Variant,
};
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn cases() -> &'static [Value] {
    static CASES: OnceLock<Vec<Value>> = OnceLock::new();
    CASES.get_or_init(|| {
        let v: Value = serde_json::from_str(
            &std::fs::read_to_string(repo().join("tests/conformance/m3/cases.json")).unwrap(),
        )
        .unwrap();
        v["cases"].as_array().unwrap().clone()
    })
}

fn case_json(id: &str) -> Value {
    cases()
        .iter()
        .find(|c| c["id"] == id)
        .unwrap_or_else(|| panic!("no M3 case {id}"))
        .clone()
}

/// Plain result used by the case, scope and lane comparisons. Serialize only
/// the first build of each case so parallel tests never rewrite its plan.
fn baseline(c: &Value) -> &'static RunResult {
    static BASELINES: OnceLock<HashMap<String, OnceLock<RunResult>>> = OnceLock::new();
    let baselines = BASELINES.get_or_init(|| {
        cases()
            .iter()
            .map(|case| (case["id"].as_str().unwrap().to_owned(), OnceLock::new()))
            .collect()
    });
    baselines[c["id"].as_str().unwrap()].get_or_init(|| run(c, Variant::default(), "base"))
}

fn lane_result(c: &Value, variant: Variant, tag: &str) -> Cow<'static, RunResult> {
    let config = &c["run_config"];
    if variant.threads.unwrap_or(1) == 1 && variant.run_config(config) == *config {
        Cow::Borrowed(baseline(c))
    } else {
        Cow::Owned(run(c, variant, tag))
    }
}

/// Plans case `c` with variant `v`'s partition into the target's directory
/// and runs it on the variant's threads.
fn run(c: &Value, v: Variant, tag: &str) -> RunResult {
    run_as(c, v, tag, false)
}

/// [`run`], with the whole-state oracle in place of lane programs when
/// `whole` is set.
fn run_as(c: &Value, v: Variant, tag: &str, whole: bool) -> RunResult {
    run_configured(c, v, tag, whole, &|_| {})
}

/// [`run_as`], with `configure` applied to the run before it starts.
fn run_configured(
    c: &Value,
    v: Variant,
    tag: &str,
    whole: bool,
    configure: &dyn Fn(&RunSpec<f64>),
) -> RunResult {
    let id = c["id"].as_str().unwrap();
    let (plan_dir, data) = plan_case(c, v, tag);
    let case: Case = serde_json::from_value(c.clone()).unwrap();
    run_plan_configured(
        &case,
        &plan_dir,
        &data,
        v.threads.unwrap_or(1),
        whole,
        configure,
    )
    .unwrap_or_else(|e| panic!("{id} ({tag}): {e}"))
}

fn work_dir() -> PathBuf {
    let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("conformance_m3");
    std::fs::create_dir_all(&work).unwrap();
    work
}

/// Plans case `c` with variant `v`'s partition into the target's
/// directory: the plan directory and the data options to load it with.
fn plan_case(c: &Value, v: Variant, tag: &str) -> (PathBuf, DataOptions) {
    let id = c["id"].as_str().unwrap();
    let work = work_dir();
    let cases_dir = repo().join("tests/conformance/m3");
    let model = cases_dir
        .join(c["run_config"]["model"].as_str().unwrap())
        .canonicalize()
        .unwrap();
    let mut rc = v.run_config(&c["run_config"]);
    rc["model"] = json!(model.to_string_lossy());
    let rc_path = work.join(format!("{id}.{tag}.run.json"));
    std::fs::write(&rc_path, rc.to_string()).unwrap();
    let plan_dir = work.join(format!("{id}.{tag}"));
    let _ = std::fs::remove_dir_all(&plan_dir);
    let tspan = &c["tspan"];
    let options = Options {
        time: Some(json!({"start": tspan[0], "end": tspan[1]})),
        ..Options::default()
    };
    plan(&rc_path, &options, &AstDiffBands)
        .and_then(|p| p.write(&plan_dir))
        .unwrap_or_else(|e| panic!("{id} ({tag}): planning: {e:?}"));
    let data = DataOptions {
        model: Some(model.clone()),
        cache_dir: Some(work.join("esio-cache")),
        ..Default::default()
    };
    (plan_dir, data)
}

/// Case `c` planned with variant `v` and loaded as a [`RunSpec`] on the
/// variant's threads.
fn run_spec(c: &Value, v: Variant, tag: &str) -> RunSpec<f64> {
    let (plan_dir, data) = plan_case(c, v, tag);
    let lp = load_plan_with::<f64>(&plan_dir, &data).unwrap();
    let saveat: Option<Vec<f64>> = serde_json::from_value(c["saveat"].clone()).unwrap();
    let spec = RunSpec::<f64>::with_problem_and_tstops(
        lp.problem,
        &lp.run_config,
        (
            c["tspan"][0].as_f64().unwrap(),
            c["tspan"][1].as_f64().unwrap(),
        ),
        saveat.as_deref(),
        lp.timeline.refresh_times(),
    )
    .unwrap();
    spec.set_threads(v.threads.unwrap_or(1));
    spec
}

/// Runs every check of case `id` the Rust side runs on its own.
fn check_case(id: &str) {
    let c = case_json(id);
    let case: Case = serde_json::from_value(c.clone()).unwrap();
    let base = baseline(&c);
    // Result files for `cross_language`, beside M2's.
    let result_dir = std::env::var_os("ESI_RESULT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("results-m3"));
    let paths = earthsci_integrator::conformance::default_paths(&repo(), result_dir);
    write_result(base, &paths).unwrap();
    let mut notes = Vec::new();
    for check in &case.checks {
        match check {
            Check::Invariance { variants } => {
                let runs: Vec<_> = variants
                    .iter()
                    .enumerate()
                    .map(|(k, v)| {
                        let v = Variant::from_json(v);
                        (v, lane_result(&c, v, &format!("v{k}")))
                    })
                    .collect();
                for (v, r) in &runs[1..] {
                    if let Err(e) = bitwise_same(&runs[0].1, r) {
                        panic!("{id}: invariance: {v:?} differs from {:?}: {e}", runs[0].0);
                    }
                }
                notes.push(format!("invariance over {} variants", runs.len()));
            }
            Check::ScopeAgreement { against, rtol } => {
                let other = baseline(&case_json(against));
                match scope_agreement(base, other, *rtol) {
                    Outcome::Pass(m) => notes.push(format!("scope_agreement with {against}: {m}")),
                    o => panic!("{id}: scope_agreement with {against}: {o:?}"),
                }
            }
            Check::CrossLanguage { .. } => {}
            other => panic!("{id}: unexpected check {other:?}"),
        }
    }
    eprintln!("{id}: {}", notes.join("; "));
}

#[test]
fn reseact_mini_global() {
    check_case("m3.reseact_mini.global");
}

#[test]
fn reseact_mini_cell() {
    check_case("m3.reseact_mini.cell");
}

#[test]
fn reseact_mini_global_trbdf2() {
    check_case("m3.reseact_mini.global_trbdf2");
}

#[test]
fn reseact_mini_cell_trbdf2() {
    check_case("m3.reseact_mini.cell_trbdf2");
}

#[test]
fn reseact_mini_shard() {
    check_case("m3.reseact_mini.shard");
}

#[test]
fn photostationary_cells_global() {
    check_case("m3.photostationary_cells.global");
}

#[test]
fn photostationary_cells_cell() {
    check_case("m3.photostationary_cells.cell");
}

/// spec/partitioning.md §3.1 rule 4, §9.3: lane programs give each cell the
/// whole-domain program's value bit for bit, so a `cell` run through them
/// equals the same run evaluating every operator over the whole model state.
/// The Rosenbrock case calls `rhs`, `jac` and `ft`; the shard case runs
/// several cells per lane call.
#[test]
fn lanes_equal_the_whole_domain_program() {
    for (id, v) in [
        ("m3.reseact_mini.cell", Variant::default()),
        (
            "m3.reseact_mini.shard",
            Variant {
                lanes: Some(3),
                ..Default::default()
            },
        ),
    ] {
        let mut c = case_json(id);
        // Five macro steps cross the midnight forcing file boundary and let
        // the shard case reshard and use the new partition. The invariance
        // and scope-agreement tests still use the full conformance interval.
        c["tspan"] = json!([85800.0, 87300.0]);
        c["saveat"] = json!([86400.0, 87300.0]);
        let spec = run_spec(&c, v, "lanes-whole");
        let u0 = spec.u0();
        let forward = |mode| {
            spec.forward_with_history(&u0, &spec.problem.p)
                .unwrap_or_else(|e| panic!("{id} ({mode}): {e}"))
        };
        let lanes = forward("lanes");
        spec.set_whole_state_units(true);
        let whole = forward("whole");
        assert_eq!(lanes.outputs.len(), whole.outputs.len(), "{id}");
        for ((ta, ua), (tb, ub)) in lanes.outputs.iter().zip(&whole.outputs) {
            assert_eq!(ta.to_bits(), tb.to_bits(), "{id}: output time");
            assert_eq!(ua.len(), ub.len(), "{id}: state size at {ta}");
            for (j, (a, b)) in ua.iter().zip(ub).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{id}: state {j} at {ta}");
            }
        }
        assert_eq!(unit_counts(&lanes.tape), unit_counts(&whole.tape), "{id}");
    }
}

/// spec/partitioning.md §3.2, U19: under `dt_scope: cell` a lane pool
/// serves cells at different times in one lane-program call, even when
/// there is one executor.
#[test]
fn a_lane_pool_batches_cells_at_different_times() {
    let c = case_json("m3.reseact_mini.cell");
    let started = earthsci_integrator::threads_started();
    let _ = run(
        &c,
        Variant {
            lanes: Some(8),
            threads: Some(1),
            ..Default::default()
        },
        "pooled",
    );
    assert!(earthsci_integrator::threads_started() > started);
    let mixed =
        earthsci_integrator::lanes::MIXED_TIME_LANES.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        mixed > 1,
        "the pool never served cells at different times together ({mixed})"
    );
}

/// spec/partitioning.md §3.2, §4: a panic in a lane of a lane pool, outside
/// the pool's evaluations or while serving one, fails the run (a panic or an
/// error) instead of leaving the pool's other lanes waiting for it.
#[test]
fn a_panicking_lane_fails_the_run_instead_of_hanging() {
    for in_serve in [false, true] {
        let c = case_json("m3.reseact_mini.cell");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(|| {
                run_configured(
                    &c,
                    Variant {
                        lanes: Some(4),
                        threads: Some(2),
                        ..Default::default()
                    },
                    if in_serve {
                        "panic-serve"
                    } else {
                        "panic-lane"
                    },
                    false,
                    &|s| s.set_test_panic(Some(1), in_serve),
                )
            });
            let _ = tx.send(r.is_err());
        });
        match rx.recv_timeout(std::time::Duration::from_secs(600)) {
            Ok(failed) => assert!(failed, "the run with a panicking lane succeeded"),
            Err(_) => panic!("a panicking lane (in_serve = {in_serve}) left the run hanging"),
        }
    }
}

/// spec/partitioning.md §6.2, §11: the re-sharding signal is the run's own
/// persistent state. A run resumed from any checkpoint re-shards and steps
/// as the uninterrupted run, concurrent runs of one RunSpec do not mix, and
/// a shard's tape record lists its cells only on its first record or after
/// its composition changed.
#[test]
fn resharding_resumes_and_does_not_leak_between_runs() {
    let c = case_json("m3.reseact_mini.shard");
    let _ = run(&c, Variant::default(), "resume");
    let plan_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("conformance_m3")
        .join("m3.reseact_mini.shard.resume");
    let data = DataOptions {
        model: Some(
            repo()
                .join("tests/conformance/m3")
                .join(c["run_config"]["model"].as_str().unwrap())
                .canonicalize()
                .unwrap(),
        ),
        cache_dir: Some(
            PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
                .join("conformance_m3")
                .join("esio-cache"),
        ),
        ..Default::default()
    };
    let case: Case = serde_json::from_value(c.clone()).unwrap();
    let relisted = resume_and_concurrent_runs(&case, &plan_dir, &data)
        .unwrap_or_else(|e| panic!("m3.reseact_mini.shard: {e}"));
    eprintln!("m3.reseact_mini.shard: {relisted} shard records list re-sharded cells");
}

/// A case over a model written into the target's directory: `model` saved
/// as `<id>.esm`, planned with `run_config` (whose `model` key is set).
fn written_case(
    id: &str,
    model: &Value,
    run_config: Value,
    tspan: [f64; 2],
    saveat: &[f64],
) -> Value {
    let path = work_dir().join(format!("{id}.esm"));
    std::fs::write(&path, serde_json::to_string_pretty(model).unwrap()).unwrap();
    let mut rc = run_config;
    rc["esm_integrator"] = json!("0.1.0");
    rc["model"] = json!(path.to_string_lossy());
    json!({
        "id": id,
        "run_config": rc,
        "tspan": tspan,
        "saveat": saveat,
        "layout": ["Mix.u"],
        "checks": [],
    })
}

/// `Mix.u` over 6 cells, decaying toward a source at a rate per cell `r`
/// times `Σ_m f[m]`, where the observed `f[m] = 0.01·m·t` is over an index
/// set that is not the lane set: an observed of `t` with no per-lane form,
/// which a lane program computes once per call, so it refuses lanes at
/// different times (EarthSciAST `RhsError::MixedTimes`).
fn mixed_time_model(r: &[f64]) -> Value {
    let idx = |v: &str, i: &str| json!({"op": "index", "args": [v, i]});
    json!({
        "esm": "1.3.0",
        "metadata": {"name": "mixed_time_cells"},
        "index_sets": {
            "cell": {"kind": "interval", "size": r.len()},
            "band": {"kind": "interval", "size": 3}
        },
        "models": {"Mix": {
            "variables": {
                "u": {"type": "unknown", "shape": ["cell"], "default": 1.5},
                "f": {"type": "unknown", "shape": ["band"]},
                "r": {"type": "parameter", "shape": ["cell"], "default": r}
            },
            "equations": [
                {"lhs": "f", "rhs": {"op": "faq", "args": [], "output_idx": ["m"],
                    "ranges": {"m": {"from": "band"}},
                    "expr": {"op": "*", "args": [0.01, "m", "t"]}}},
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                    "ranges": {"i": {"from": "cell"}, "m": {"from": "band"}},
                    "expr": {"op": "*", "args": [idx("r", "i"), idx("f", "m"),
                        {"op": "-", "args": [0.25, idx("u", "i")]}]}}}
            ]
        }},
        "solver": {"stiffness": "high", "time_span": {"start": 0, "end": 600}}
    })
}

fn mixed_time_case() -> Value {
    written_case(
        "m3.mixed_time_cells",
        &mixed_time_model(&[0.05, 0.1, 0.2, 0.4, 0.8, 1.6]),
        json!({
            "operators": {"mixed_decay": {"select": {"components": "Mix"}}},
            "schedule": {
                "leaf": "mixed_decay",
                "alg": "Rosenbrock23",
                "control": {"reltol": 1e-6, "abstol": 1e-9, "dt0": 0.5, "dt_scope": "cell"},
                "partition": {"shards": 2, "lanes": 3}
            },
            "step": {"dt": 300, "hit": ["output"]},
            "output": {"saveat": 300}
        }),
        [0.0, 600.0],
        &[300.0, 600.0],
    )
}

fn lanes_threads(lanes: u64, threads: usize) -> Variant {
    Variant {
        lanes: Some(lanes),
        threads: Some(threads),
        ..Default::default()
    }
}

/// spec/partitioning.md §3.2: which cells share a lane-program call depends
/// on scheduling, so when a batched call fails each of its lanes is
/// evaluated again alone, and a lane fails only if its own call fails. A
/// model whose lane program refuses lanes at different times runs, and its
/// results are the same bit for bit over lane capacities and threads, and
/// equal to the whole-domain program's.
#[test]
fn a_failing_batched_call_is_served_again_lane_by_lane() {
    use earthsci_integrator::profile;

    let c = mixed_time_case();
    let run_profiled = |v, tag: &str| {
        profile::reset();
        profile::set_enabled(true);
        let run = run(&c, v, tag);
        profile::set_enabled(false);
        let profile = profile::report();
        let served = |doc| {
            profile["documents"]
                .as_array()
                .unwrap()
                .iter()
                .find(|d| d["document"] == doc && d["at"] == "lanes")
                .unwrap_or_else(|| panic!("missing {doc} lane evaluations"))["served"]
                .as_u64()
                .unwrap()
        };
        (
            run,
            [served("mixed_decay.rhs"), served("mixed_decay.jacobian")],
        )
    };
    let (base, base_served) = run_profiled(lanes_threads(1, 1), "l1");
    let before = earthsci_integrator::lanes::LANES_EVALUATED_ALONE
        .load(std::sync::atomic::Ordering::Relaxed);
    for (k, v) in [
        lanes_threads(3, 1),
        lanes_threads(4, 2),
        lanes_threads(6, 1),
        lanes_threads(2, 3),
    ]
    .into_iter()
    .enumerate()
    {
        let (r, served) = run_profiled(v, &format!("v{k}"));
        assert_eq!(served, base_served, "{v:?}");
        if let Err(e) = bitwise_same(&base, &r) {
            panic!("{v:?} differs from one lane on one thread: {e}");
        }
    }
    let alone = earthsci_integrator::lanes::LANES_EVALUATED_ALONE
        .load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        alone > before,
        "no batched call failed: the case does not exercise the retry"
    );
    let whole = run_as(&c, lanes_threads(3, 1), "whole", true);
    if let Err(e) = bitwise_same(&base, &whole) {
        panic!("lane programs differ from the whole-domain program: {e}");
    }
}

/// A `dt_scope: cell` leaf of 6 cells under an explicit method with a
/// small `maxiters`: cell 4 is stiff and stops at it, the others finish.
fn stiff_cell_case(lanes: u64) -> Value {
    let idx = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "stiff_cell"},
        "index_sets": {"cell": {"kind": "interval", "size": 6}},
        "models": {"Mix": {
            "variables": {
                "u": {"type": "unknown", "shape": ["cell"], "default": 1.5},
                "r": {"type": "parameter", "shape": ["cell"],
                      "default": [0.01, 0.02, 0.03, 0.04, 1000.0, 0.05]}
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                    "ranges": {"i": {"from": "cell"}},
                    "expr": {"op": "*", "args": [-1, idx("r"), idx("u")]}}}
            ]
        }},
        "solver": {"time_span": {"start": 0, "end": 100}}
    });
    written_case(
        "m3.stiff_cell",
        &model,
        json!({
            "operators": {"decay": {"select": {"components": "Mix"}}},
            "schedule": {
                "leaf": "decay",
                "alg": "Tsit5",
                "control": {"reltol": 1e-6, "abstol": 1e-9, "dt0": 0.01,
                            "maxiters": 200, "dt_scope": "cell"},
                "partition": {"shards": 2, "lanes": lanes}
            },
            "step": {"dt": 100, "hit": ["output"]},
            "output": {"saveat": 100}
        }),
        [0.0, 100.0],
        &[100.0],
    )
}

/// One invocation of the root leaf of `spec` over its first macro step.
fn invoke_root(
    spec: &RunSpec<f64>,
) -> Result<earthsci_integrator::leaf::LeafOutcome<f64>, earthsci_integrator::Error> {
    let leaf = &spec.schedule.leaves[0];
    let mut u = spec.u0();
    let mut persist = leaf.initial_persist();
    let (t0, t1) = spec.tspan;
    let call = earthsci_integrator::leaf::LeafCall {
        p: &spec.problem.p,
        t0,
        t1,
        delta: t1 - t0,
        macro_dt: t1 - t0,
        stops: &[],
        no_reuse: &[],
        replay: None,
        replay_shards: None,
        record_stages: false,
        tight_newton: false,
        macro_step: 0,
        reuse_factor: None,
    };
    leaf.invoke(&mut u, &mut persist, &call)
}

/// spec/partitioning.md §2.3, §11: every unit is integrated and merged in
/// unit order whatever failed before it. A cell that fails leaves every
/// cell's counts on the record, indexed by cell, and the totals, the same
/// over threads and lane capacities; an error a later unit returns is the
/// invocation's error, the first in unit order, whatever the threads.
#[test]
fn a_failed_unit_leaves_the_merge_aligned_and_thread_independent() {
    // Totals, per-cell counts and the failure, of the first variant.
    type Merged = (u64, u64, Vec<u64>, Vec<u64>, String);
    let mut reference: Option<Merged> = None;
    for (lanes, threads) in [(1, 1), (1, 3), (3, 1), (3, 2), (2, 4)] {
        let c = stiff_cell_case(lanes);
        let spec = run_spec(
            &c,
            lanes_threads(lanes, threads),
            &format!("l{lanes}t{threads}"),
        );
        let out = invoke_root(&spec).expect("an invocation with a failed cell returns");
        assert_ne!(out.retcode, earthsci_integrator::tape::Retcode::Success);
        let Some(earthsci_integrator::leaf::UnitOutcome::Cells(counts)) = &out.units else {
            panic!("no per-cell counts");
        };
        assert_eq!(counts.accepted.len(), 6, "a count per cell");
        assert_eq!(counts.rejected.len(), 6, "a count per cell");
        let failure = out.failure.clone().unwrap_or_default();
        assert!(failure.starts_with("cell 4"), "{failure}");
        let got = (
            out.accepted,
            out.rejected,
            counts.accepted.clone(),
            counts.rejected.clone(),
            failure,
        );
        match &reference {
            None => reference = Some(got),
            Some(r) => assert_eq!(r, &got, "lanes {lanes}, threads {threads}"),
        }
        // An error in a unit after the failed cell, and in one before it:
        // the invocation's error is that unit's.
        for unit in [5, 1] {
            spec.set_test_error(Some(unit));
            match invoke_root(&spec) {
                Err(e) => {
                    let e = e.to_string();
                    assert!(
                        e.contains(&format!("unit {unit}")) && e.contains(&format!("at cell {unit}")),
                        "{e}"
                    );
                }
                Ok(o) => panic!(
                    "an error in unit {unit} was dropped (retcode {:?}, lanes {lanes}, threads {threads})",
                    o.retcode
                ),
            }
        }
        spec.set_test_error(None);
    }
}

/// A fixed-step scoped leaf that goes Unstable names the model's state:
/// a unit's leaf indices are local, its model DOFs those its unit holds.
/// `Mix.a` and `Mix.u` over 6 cells (`Mix.u` at model DOFs 6..12), and
/// Forward Euler at dt 1 overflows `Mix.u` at cell 5 (rate 1000).
#[test]
fn a_scoped_fixed_step_leaf_names_the_model_state_on_unstable() {
    let idx = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let decay = |rate: Value, v: &str| {
        json!({"lhs": {"op": "D", "args": [v], "wrt": "t"},
               "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                  "ranges": {"i": {"from": "cell"}},
                  "expr": {"op": "*", "args": [-1, rate, idx(v)]}}})
    };
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "unstable_cell"},
        "index_sets": {"cell": {"kind": "interval", "size": 6}},
        "models": {"Mix": {
            "variables": {
                "a": {"type": "unknown", "shape": ["cell"], "default": 1.0},
                "u": {"type": "unknown", "shape": ["cell"], "default": 1.5},
                "r": {"type": "parameter", "shape": ["cell"],
                      "default": [0.01, 0.02, 0.03, 0.04, 1000.0, 0.05]}
            },
            "equations": [decay(json!(0.1), "a"), decay(idx("r"), "u")]
        }},
        "solver": {"time_span": {"start": 0, "end": 200}}
    });
    for scope in ["cell", "shard"] {
        let c = written_case(
            &format!("m3.unstable_{scope}"),
            &model,
            json!({
                "operators": {"decay": {"select": {"components": "Mix"}}},
                "schedule": {
                    "leaf": "decay",
                    "alg": "ForwardEuler",
                    "dt": 1,
                    "control": {"dt_scope": scope},
                    "partition": {"shards": 2}
                },
                "step": {"dt": 200, "hit": ["output"]},
                "output": {"saveat": 200}
            }),
            [0.0, 200.0],
            &[200.0],
        );
        let spec = run_spec(&c, lanes_threads(1, 1), &format!("unstable_{scope}"));
        let out = invoke_root(&spec).expect("an invocation with a failed unit returns");
        assert_eq!(out.retcode, earthsci_integrator::tape::Retcode::Unstable);
        let failure = out.failure.unwrap_or_default();
        assert!(
            failure.contains("first non-finite state Mix.u[5] = ")
                && failure.contains("(model DOF 10;"),
            "{scope}: {failure}"
        );
    }
}

/// spec/adjoint.md §2.1 on a `dt_scope: cell` leaf: each cell integrates
/// its part of a functional over time, summed in cell order. The integral
/// is the same bit for bit over lane capacities and threads, and agrees
/// with the `global` leaf's. (A run config asks for this integral only
/// with `adjoint`, which a scoped leaf refuses until M4; the integrand is
/// set here as the run config would set it.)
#[test]
fn a_scoped_leaf_integrates_a_functional_over_time() {
    let integral_over = |id: &str, v: Variant, tag: &str, cells: std::ops::Range<usize>| {
        let c = case_json(id);
        let mut spec = run_spec(&c, v, tag);
        let leaf = &mut spec.schedule.leaves[0];
        let nc = 16;
        // `Photo.NO` (species 0 in canonical order) at cells 3..=7.
        leaf.integrand = Some((cells.collect(), 0.5));
        assert!(leaf.dofs.len() == 3 * nc);
        let u0 = spec.u0();
        let p = spec.problem.p.clone();
        spec.forward(&u0, &p).unwrap().integral
    };
    let integral = |id: &str, v: Variant, tag: &str| integral_over(id, v, tag, 3..8);
    let (g, c) = (
        "m3.photostationary_cells.global",
        "m3.photostationary_cells.cell",
    );
    let global = integral(g, Variant::default(), "integral");
    let cell = integral(c, lanes_threads(1, 1), "integral");
    assert!(cell != 0.0, "the scoped leaf dropped the integral");
    // The integral is not error-controlled, so the two step sequences give
    // it to about the tolerance's size. Cells 3 and 11, half a photolysis
    // period apart, each agree, and differ from each other far more: the
    // integrand is placed at its own cells.
    let rel = |a: f64, b: f64| ((a - b) / b).abs();
    assert!(
        rel(cell, global) < 1e-3,
        "cell {cell} against global {global}"
    );
    let one = |id: &str, k: usize| {
        integral_over(id, lanes_threads(1, 1), &format!("integral-c{k}"), k..k + 1)
    };
    let (g3, g11, c3, c11) = (one(g, 3), one(g, 11), one(c, 3), one(c, 11));
    assert!(rel(c3, g3) < 1e-3, "cell 3: {c3} against {g3}");
    assert!(rel(c11, g11) < 1e-3, "cell 11: {c11} against {g11}");
    assert!(
        rel(g3, g11) > 1e-2,
        "cells 3 and 11 agree: {g3} against {g11}"
    );
    for (k, v) in [lanes_threads(4, 2), lanes_threads(5, 3)]
        .into_iter()
        .enumerate()
    {
        let x = integral("m3.photostationary_cells.cell", v, &format!("integral{k}"));
        assert_eq!(x.to_bits(), cell.to_bits(), "{v:?}: {x} against {cell}");
    }
}

/// spec/partitioning.md §9.3: switching the whole-state oracle on after a
/// run through lane programs takes effect: the pooled unit leaves of the
/// earlier run, made for lane programs, are not reused by the oracle's run,
/// and switching back uses lane programs again.
#[test]
fn switching_the_whole_state_oracle_reaches_pooled_unit_leaves() {
    let c = case_json("m3.photostationary_cells.cell");
    let spec = run_spec(&c, lanes_threads(1, 1), "oracle");
    let calls = || -> usize {
        spec.schedule.leaves[0]
            .scope
            .as_ref()
            .expect("a scoped leaf")
            .template
            .sources
            .iter()
            .map(|s| match s {
                earthsci_integrator::scope::UnitSource::Lanes(l) => l.calls(),
                _ => 0,
            })
            .sum()
    };
    let u0 = spec.u0();
    let p = spec.problem.p.clone();
    let lanes = spec.forward(&u0, &p).unwrap();
    let after_lanes = calls();
    assert!(after_lanes > 0, "the run did not use lane programs");
    spec.set_whole_state_units(true);
    let whole = spec.forward(&u0, &p).unwrap();
    assert_eq!(calls(), after_lanes, "the oracle's run used lane programs");
    spec.set_whole_state_units(false);
    let again = spec.forward(&u0, &p).unwrap();
    assert!(
        calls() > after_lanes,
        "switching back did not use lane programs"
    );
    for r in [&whole, &again] {
        assert_eq!(r.outputs.len(), lanes.outputs.len());
        for (a, b) in r.outputs.iter().zip(&lanes.outputs) {
            assert!(a
                .1
                .iter()
                .zip(&b.1)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}

/// spec/plan.md §6.7: a `coupled` node advanced with a Rosenbrock method
/// over an operator that depends on `t` gets the operator's time-derivative
/// document, and runs (globally) with `f_t` from it, agreeing with the
/// `global` leaf.
#[test]
fn a_coupled_rosenbrock_node_runs_with_its_time_derivative() {
    let mut c = case_json("m3.reseact_mini.global");
    c["id"] = json!("m3.reseact_mini.coupled_rosenbrock");
    let chem = &mut c["run_config"]["schedule"]["sequence"][1];
    let o = chem.as_object_mut().unwrap();
    o.remove("leaf");
    o.remove("partition");
    o.remove("linsolve");
    o.insert("coupled".into(), json!("chemistry"));
    o["control"].as_object_mut().unwrap().remove("dt_scope");
    let (plan_dir, _) = plan_case(&c, Variant::default(), "plan");
    assert!(plan_dir
        .join("derived/chemistry.time_derivative.esm")
        .is_file());
    let coupled = run(&c, Variant::default(), "base");
    let global = run(
        &case_json("m3.reseact_mini.global"),
        Variant::default(),
        "coupled-reference",
    );
    match scope_agreement(&coupled, &global, 1e-3) {
        Outcome::Pass(_) => {}
        o => panic!("the coupled Rosenbrock node against the global leaf: {o:?}"),
    }
}
