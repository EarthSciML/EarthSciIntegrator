//! The run profile (spec/profile.md, D247) on toy plans, as
//! julia/EarthSciIntegrator.jl/test/profile_runtime.jl tests it: the counts
//! agree with the tape, are the same with lock-step batches as with the
//! groups run alone, and are the ones the Julia runtime counts.
//!
//! The profile is the process's, so this file holds one test.

use earthsci_integrator::algebraic::{Entries, FrozenEval};
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::profile;
use earthsci_integrator::schedule::{ForwardRun, LimitEntry, NodeRounds, RunSpec, SNode};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/plans/fixtures")
}

fn scratch(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("profile_runtime")
        .join(name)
}

fn build_spec(rc: &Path, dir: &Path) -> RunSpec<f64> {
    let _ = std::fs::remove_dir_all(dir);
    plan(rc, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(dir))
        .unwrap_or_else(|e| panic!("{}: plan: {e}", rc.display()));
    let mut lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("{}: load: {e}", dir.display()));
    let source: Value = serde_json::from_slice(&std::fs::read(rc).unwrap()).unwrap();
    if let Some(adjoint) = source.get("adjoint") {
        lp.run_config.adjoint = serde_json::from_value(adjoint.clone()).unwrap();
    }
    RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap()
}

/// Plans `rc` into `dir`, runs it forward with `lanes` groups per batch
/// (the default when `None`), and returns the run and the profile's report
/// of that run alone.
fn profiled(
    rc: &Path,
    dir: &Path,
    lanes: Option<usize>,
    threads: usize,
) -> (ForwardRun<f64>, Value) {
    let spec = build_spec(rc, dir);
    spec.set_threads(threads);
    if let Some(n) = lanes {
        spec.set_lanes(n);
        spec.set_min_lockstep_lanes(2);
    }
    profile_forward(&spec)
}

fn profile_forward(spec: &RunSpec<f64>) -> (ForwardRun<f64>, Value) {
    profile::reset();
    profile::set_enabled(true);
    let run = spec.forward_with_history(&spec.u0(), &spec.problem.p);
    profile::set_enabled(false);
    let run = run.expect("profiled forward run");
    (run, profile::report())
}

fn row<'a>(r: &'a Value, section: &str, path: &str) -> &'a Value {
    r[section]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["path"] == path)
        .unwrap_or_else(|| panic!("no {section} row {path}: {r:#}"))
}

/// The invocations of each node id on the tape, and the leaves' steps.
fn from_tape(run: &ForwardRun<f64>) -> (BTreeMap<String, u64>, BTreeMap<String, (u64, u64)>) {
    let mut invocations = BTreeMap::new();
    let mut steps = BTreeMap::new();
    for r in &run.tape.records {
        let path = match r {
            TapeRecord::Leaf { path, .. }
            | TapeRecord::Map { path, .. }
            | TapeRecord::Solve { path, .. }
            | TapeRecord::Subcycle { path, .. } => path,
            _ => continue,
        };
        // `<macro step>/<id>` or `<macro step>/<id>#<occurrence>`.
        let id = path.split_once('/').unwrap().1;
        let id = id.split('#').next().unwrap().to_string();
        *invocations.entry(id.clone()).or_insert(0) += 1;
        if let TapeRecord::Leaf {
            accepted, rejected, ..
        } = r
        {
            let e = steps.entry(id).or_insert((0, 0));
            e.0 += accepted;
            e.1 += rejected;
        }
    }
    (invocations, steps)
}

/// Every node the tape records was invoked as often as the profile counts,
/// and every leaf took the steps the profile counts, but under `trials`, the
/// path of a subcycle with `tolerance`: the tape keeps its accepted substeps
/// only, the profile counts every trial's.
fn agrees_with_tape(run: &ForwardRun<f64>, r: &Value, what: &str, trials: Option<&str>) {
    let (invocations, steps) = from_tape(run);
    let skipped = |path: &str| trials.is_some_and(|t| path.starts_with(&format!("{t}/")));
    for n in r["nodes"].as_array().unwrap() {
        let path = n["path"].as_str().unwrap();
        let id = path.rsplit('/').next().unwrap();
        if skipped(path) {
            continue;
        }
        if let Some(&k) = invocations.get(id) {
            assert_eq!(n["invocations"], json!(k), "{what}: {path}");
        }
    }
    for (id, (accepted, rejected)) in steps {
        let l = r["leaves"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["path"].as_str().unwrap().ends_with(&id))
            .unwrap();
        if skipped(l["path"].as_str().unwrap()) {
            continue;
        }
        assert_eq!(l["steps"], json!(accepted), "{what}: {id}");
        assert_eq!(l["rejected"], json!(rejected), "{what}: {id}");
    }
}

/// A box per cell with two species, stiff by each cell's own rate, under a
/// grouped subcycle whose child is one adaptive Rosenbrock leaf (D232), as
/// subcycle_groups_runtime.rs builds it.
fn lockstep_inputs(n: usize) -> PathBuf {
    let r: Vec<f64> = (0..n)
        .map(|i| 0.3 * 10f64.powf(5.0 * i as f64 / (n - 1) as f64))
        .collect();
    let idx = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let faq = |expr: Value| {
        json!({"op": "faq", "args": [], "output_idx": ["i"],
            "ranges": {"i": {"from": "cell"}}, "expr": expr})
    };
    let diff = json!({"op": "-", "args": [idx("u"), idx("v")]});
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "lockstep_boxes"},
        "index_sets": {"cell": {"kind": "interval", "size": n}},
        "models": {"Box": {
            "variables": {
                "u": {"type": "unknown", "shape": ["cell"],
                      "default": (0..n).map(|i| 1.0 + 0.05 * i as f64).collect::<Vec<_>>()},
                "v": {"type": "unknown", "shape": ["cell"], "default": 0.2},
                "r": {"type": "parameter", "shape": ["cell"], "default": r},
                "rate_scale": {"type": "parameter", "default": 1.0},
                "rate": {"type": "unknown", "shape": ["cell"]}
            },
            "equations": [
                {"lhs": "rate", "rhs": faq(json!({"op": "*", "args": ["rate_scale", idx("r")]}))},
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                 "rhs": faq(json!({"op": "+", "args": [
                    {"op": "*", "args": [{"op": "-", "args": [idx("rate")]}, diff]},
                    {"op": "/", "args": ["t", 100]}]}))},
                {"lhs": {"op": "D", "args": ["v"], "wrt": "t"},
                 "rhs": faq(json!({"op": "-", "args": [
                    {"op": "*", "args": [idx("rate"), diff]},
                    {"op": "/", "args": [{"op": "*", "args": [idx("v"), idx("v")]}, 2]}]}))}
            ]
        }},
        "solver": {"stiffness": "high", "time_span": {"start": 0, "end": 8}}
    });
    let rc = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {"chem": {"select": {"components": "Box"}}},
        "step": {"dt": 4},
        "schedule": {"sequence": [{
            "id": "groups",
            "subcycle": {
                "id": "chem_leaf",
                "leaf": "chem",
                "alg": "Rodas4",
                "jacobian": "symbolic",
                "linsolve": {"dense_lu": {}},
                "control": {"reltol": 1e-4, "abstol": 1e-8, "dt_scope": "global"}
            },
            "group": ["cell"],
            "limits": [{"max": 1.5}],
            "resolution": "none"
        }]}
    });
    let dir = scratch("lockstep_inputs");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    dir.join("run.json")
}

/// Lets one grouped run accept a pair and then fail while other work runs.
struct InterruptedLimit {
    started: std::sync::mpsc::Sender<()>,
    resume: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl FrozenEval for InterruptedLimit {
    fn values(&self, _: &[f64], _: &[f64], t: f64) -> Result<Vec<Vec<f64>>, String> {
        if t == 0.0 {
            return Ok(vec![vec![0.01]]);
        }
        self.started.send(()).unwrap();
        let _ = self.resume.lock().unwrap().recv();
        Ok(vec![vec![0.0]])
    }

    fn has_jacobian(&self) -> bool {
        false
    }
    fn jacobian(&self, _: &[f64], _: &[f64], _: f64) -> Result<Entries, String> {
        unreachable!()
    }
    fn jacobian_at(&self, _: &[f64], _: &[Vec<f64>], _: &[f64], _: f64) -> Result<Entries, String> {
        unreachable!()
    }
    fn names(&self) -> &[String] {
        &[]
    }
}

fn overlapping_profiles(expected_groups: &Value) {
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::Duration;

    let path = fixtures().join("toy_robertson/adjoint_rodas4.run.json");
    let sensitivity = build_spec(&path, &scratch("profile_replay"));
    let path = fixtures().join("toy_subcycle_groups/tolerance.run.json");
    let mut failed = build_spec(&path, &scratch("profile_interrupted"));
    let healthy = build_spec(&path, &scratch("profile_overlap"));
    healthy.set_threads(2);

    let SNode::Sequence { id, children, .. } = &mut failed.schedule.root else {
        unreachable!()
    };
    *id = "interrupted".into();
    let SNode::GroupedSubcycle {
        limits: Some(limits),
        ..
    } = &children[0]
    else {
        unreachable!()
    };
    let (started, running) = mpsc::channel();
    let (resume, waiting) = mpsc::channel();
    failed.schedule.limits[*limits].entries = vec![LimitEntry::Observed(
        "cutoff".into(),
        Arc::new(InterruptedLimit {
            started,
            resume: Mutex::new(waiting),
        }),
    )];

    profile::reset();
    profile::set_enabled(true);
    let (u0, p) = (sensitivity.u0(), &sensitivity.problem.p);
    let history = sensitivity.forward_with_history(&u0, p).unwrap();
    let snapshot = profile::report();
    sensitivity.replay(&u0, p, &history.tape).unwrap();
    sensitivity.replay_frozen(&u0, p, &history.tape).unwrap();
    sensitivity.gradient(&history, p).unwrap();
    assert_eq!(snapshot, profile::report());

    std::thread::scope(|scope| {
        let worker = scope.spawn(|| failed.forward_with_history(&failed.u0(), &failed.problem.p));
        // Drop the sender even if an assertion fails, so the worker can finish.
        let resume = resume;
        running.recv_timeout(Duration::from_secs(10)).unwrap();
        let snapshot = profile::report();
        sensitivity.replay(&u0, p, &history.tape).unwrap();
        sensitivity.gradient(&history, p).unwrap();
        assert_eq!(snapshot, profile::report());

        healthy
            .forward_with_history(&healthy.u0(), &healthy.problem.p)
            .unwrap();
        drop(resume);
        assert!(worker
            .join()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("DtLessThanMin"));
    });
    healthy
        .forward_with_history(&healthy.u0(), &healthy.problem.p)
        .unwrap();
    profile::set_enabled(false);

    let report = profile::report();
    let failed = row(&report, "subcycles", "interrupted/groups");
    let healthy = row(&report, "subcycles", "root/groups");
    assert_eq!(failed["trials_by_group"], json!([1, 0]));
    assert_eq!(failed["substeps_by_group"], json!([2, 0]));
    let expected = expected_groups["trials_by_group"].as_array().unwrap();
    assert_eq!(
        healthy["trials_by_group"],
        json!(expected
            .iter()
            .map(|n| n.as_u64().unwrap() * 2)
            .collect::<Vec<_>>())
    );

    let roots: Vec<_> = report["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|n| n["path"] == "root")
        .collect();
    assert_eq!(roots.len(), 2);
    assert_eq!(
        roots[0]["layout"],
        "b4ef9f69e4719cc542bffbdd75b3889ed7cde9f9727f8445f001a32bedfd07b9"
    );
    assert_ne!(roots[0]["layout"], roots[1]["layout"]);
    assert_eq!(roots[0]["self_seconds"], roots[0]["seconds"]);
    assert_eq!(
        (roots[0]["kind"].as_str(), roots[0]["invocations"].as_u64()),
        (Some("leaf"), Some(1))
    );
    assert_eq!(
        (roots[1]["kind"].as_str(), roots[1]["invocations"].as_u64()),
        (Some("sequence"), Some(2))
    );
    assert!(profile::format_table(&report).contains("  layout "));
}

#[test]
fn profile_counts() {
    // Off, nothing is counted.
    profile::reset();
    let r = profile::report();
    assert_eq!(r["run"]["runs"], json!(0));
    assert_eq!(r["format"], json!("earthsci-integrator profile"));

    // A relax solve at cells (D190): cell 1 stops after pass 4, cell 2
    // after pass 9.
    let rc = fixtures().join("box_relax_group").join("grouped.run.json");
    let spec = build_spec(&rc, &scratch("box_relax_group"));
    // In calls shared by its cells the solve takes the same passes, and all
    // of them are made there.
    let (run, shared) = profile_forward(&spec);
    agrees_with_tape(&run, &shared, "box_relax_group in lanes", None);
    spec.set_node_rounds(NodeRounds::Off);
    let (run, r) = profile_forward(&spec);
    agrees_with_tape(&run, &r, "box_relax_group", None);
    assert_eq!(r["run"]["runs"], json!(1));
    let path = r["nodes"][0]["path"].as_str().unwrap().to_string();
    let s = row(&r, "solves", &path);
    let want = json!({
        "layout": r["nodes"][0]["layout"], "path": path, "invocations": 1, "attempts": 1, "iterations": 9, "blocks_iterated": 13,
        "jacobians": 0, "factorizations": 0, "start_evaluations": 1, "observed_evaluations": 0,
    });
    assert_eq!(s, &want, "{r:#}");
    let mut in_lanes = want.clone();
    in_lanes["kernel_solves"] = json!(1);
    assert_eq!(row(&shared, "solves", &path), &in_lanes, "{shared:#}");
    let documents = shared["documents"].as_array().unwrap();
    let at = |at: &str| {
        (documents.iter()).any(|d| d["document"] == "salt.frozen_residual" && d["at"] == at)
    };
    assert!(at("lanes") && !at("cells"), "{shared:#}");
    let docs: BTreeMap<String, (u64, u64)> = r["documents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            (
                format!(
                    "{}@{}",
                    d["document"].as_str().unwrap(),
                    d["at"].as_str().unwrap()
                ),
                (
                    d["evaluations"].as_u64().unwrap(),
                    d["served"].as_u64().unwrap(),
                ),
            )
        })
        .collect();
    eprintln!("box_relax_group documents: {docs:?}");
    // The frozen residual document gives the residual (D245): the bounds'
    // evaluation at the warm start serves pass 1 (one start evaluation),
    // pass 1's snap evaluates it at the cell that snapped, passes 2 to 4
    // over the whole domain, and passes 5 to 9 at cell 2 alone, once per
    // pass; the residual document is not evaluated.
    assert_eq!(docs.get("salt.residual@cells"), None, "{docs:?}");
    assert_eq!(docs.get("salt.residual@domain"), None, "{docs:?}");
    assert_eq!(docs.get("salt.frozen_residual@cells"), Some(&(6, 6)));
    assert_eq!(
        docs.get("salt.frozen_residual@domain").map(|x| x.0),
        Some(4),
        "{docs:?}"
    );
    let table = profile::format_table(&r);
    assert!(table.contains("schedule nodes account for"), "{table}");

    // D256: later Jacobians and residuals omit sections that have stopped.
    let rc = fixtures()
        .join("section_blocks")
        .join("newton_block.run.json");
    let (_, r) = profiled(&rc, &scratch("section_blocks"), None, 1);
    let documents = r["documents"].as_array().unwrap();
    let counts = |document: &str, at: &str| {
        documents
            .iter()
            .find(|d| d["document"] == document && d["at"] == at)
            .map(|d| {
                (
                    d["evaluations"].as_u64().unwrap(),
                    d["served"].as_u64().unwrap(),
                )
            })
            .unwrap_or_default()
    };
    let (j_calls, j_cells) = counts("phase.jacobian", "cells");
    let (g_calls, g_cells) = counts("phase.residual", "cells");
    assert!(j_calls > 0 && j_cells < 8 * j_calls, "{r:#}");
    assert!(g_calls > 0 && g_cells < 8 * g_calls, "{r:#}");
    let (j_domain, _) = counts("phase.jacobian", "domain");
    assert_eq!(
        j_cells + 8 * j_domain,
        r["solves"][0]["blocks_iterated"].as_u64().unwrap(),
        "{r:#}"
    );

    // Step doubling of grouped trials, with a Newton solve and a leaf.
    let rc = fixtures()
        .join("toy_subcycle_groups")
        .join("tolerance.run.json");
    let (run, r) = profiled(&rc, &scratch("toy_subcycle_groups"), None, 1);
    agrees_with_tape(&run, &r, "toy_subcycle_groups", Some("root/groups"));
    let sub = row(&r, "subcycles", "root/groups");
    eprintln!("toy_subcycle_groups: {sub:#} {:#}", r["solves"]);
    let groups = sub["groups"].as_u64().unwrap() as usize;
    let by_group = |k: &str| -> Vec<u64> {
        sub[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect()
    };
    let (acc, rej, tri) = (
        by_group("substeps_by_group"),
        by_group("rejected_by_group"),
        by_group("trials_by_group"),
    );
    assert_eq!(acc.len(), groups);
    let tape_counts = run
        .tape
        .records
        .iter()
        .find_map(|x| match x {
            TapeRecord::Subcycle {
                groups: Some(g), ..
            } => Some(g.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        acc,
        tape_counts.iter().map(|&x| x as u64).collect::<Vec<_>>()
    );
    for g in 0..groups {
        // Each accepted pair is two substeps of one accepted trial.
        assert_eq!(tri[g], acc[g] / 2 + rej[g], "group {g}");
    }
    // The same counts as the Julia runtime's (profile_runtime.jl): each
    // trial runs the leaf three times, a whole substep and two halves; the
    // subcycle runs its child sequence's children itself.
    assert_eq!(tri, [8, 504]);
    assert_eq!(rej, [0, 0]);
    let invoked = |p: &str| row(&r, "nodes", &format!("root/groups/{p}"))["invocations"].clone();
    assert_eq!(invoked("root.0.subcycle"), json!(0));
    assert_eq!(invoked("root.0.subcycle/z_solve"), json!(1024));
    assert_eq!(invoked("root.0.subcycle/root.0.subcycle.1"), json!(1536));
    let leaf = row(
        &r,
        "leaves",
        "root/groups/root.0.subcycle/root.0.subcycle.1",
    );
    assert_eq!(leaf["steps"], json!(1536));
    let solve = row(&r, "solves", "root/groups/root.0.subcycle/z_solve");
    let want = json!({
        "layout": r["nodes"][0]["layout"], "path": "root/groups/root.0.subcycle/z_solve", "invocations": 1024, "attempts": 1024,
        "iterations": 11, "blocks_iterated": 0, "jacobians": 11, "factorizations": 11,
        "start_evaluations": 0, "observed_evaluations": 0,
    });
    assert_eq!(solve, &want);

    overlapping_profiles(sub);

    // A node round replays a solve and a leaf. Discarded runs must not
    // inflate logical invocations, iterations or group progress.
    let rc = fixtures()
        .join("toy_subcycle_groups")
        .join("limits.run.json");
    let spec = build_spec(&rc, &scratch("lockstep_nodes"));
    spec.set_lanes(8);
    spec.set_min_lockstep_lanes(2);
    spec.set_threads(1);
    let (alone, ra) = profile_forward(&spec);
    spec.set_lockstep_nodes(true);
    let (batched, rb) = profile_forward(&spec);
    agrees_with_tape(&alone, &ra, "nodes alone", None);
    agrees_with_tape(&batched, &rb, "node rounds", None);
    assert_eq!(ra["solves"], rb["solves"]);
    assert_eq!(ra["leaves"], rb["leaves"]);
    let sa = row(&ra, "subcycles", "root/groups");
    let sb = row(&rb, "subcycles", "root/groups");
    assert_eq!(sa["substeps_by_group"], sb["substeps_by_group"]);
    assert!(sb["rounds"].as_u64().unwrap() > 0);

    // Lock-step batches (D232) count the leaves' work as the groups run
    // alone do.
    let rc = lockstep_inputs(6);
    let (alone, ra) = profiled(&rc, &scratch("lockstep_alone"), Some(1), 1);
    let (batched, rb) = profiled(&rc, &scratch("lockstep_batched"), Some(64), 1);
    agrees_with_tape(&alone, &ra, "alone", None);
    agrees_with_tape(&batched, &rb, "batched", None);
    let la = row(&ra, "leaves", "root/groups/chem_leaf");
    let lb = row(&rb, "leaves", "root/groups/chem_leaf");
    eprintln!("lock-step leaves: {la:#} {lb:#}");
    for k in [
        "steps",
        "rejected",
        "singular",
        "jacobians",
        "jacobian_reuses",
        "factorizations",
    ] {
        assert_eq!(la[k], lb[k], "{k}");
    }
    assert!(la["rejected"].as_u64().unwrap() > 0);
    // An attempt after a rejection takes the rejected one's Jacobian.
    assert_eq!(la["jacobians"], la["steps"]);
    assert_eq!(
        la["factorizations"].as_u64().unwrap(),
        la["steps"].as_u64().unwrap() + la["rejected"].as_u64().unwrap()
    );
    let (sa, sb) = (
        row(&ra, "subcycles", "root/groups"),
        row(&rb, "subcycles", "root/groups"),
    );
    assert_eq!(sa["substeps"], sb["substeps"]);
    assert_eq!(sa["rounds"], json!(0));
    assert!(sb["rounds"].as_u64().unwrap() > 0);
    assert!(sb["round_lanes"].as_u64().unwrap() > sb["rounds"].as_u64().unwrap());
    assert!(rb["documents"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["at"] == "lanes"));

    // The first node-round reader computes the kept array. The result and
    // its evaluation count survive when that lane's execution is replayed.
    let mut config: Value = serde_json::from_slice(&std::fs::read(&rc).unwrap()).unwrap();
    let child = &mut config["schedule"]["sequence"][0]["subcycle"];
    *child = json!({"subcycle": child.take(), "n": 1});
    let node_rc = rc.with_file_name("kept_nodes.run.json");
    std::fs::write(&node_rc, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut spec = build_spec(&node_rc, &scratch("lockstep_kept"));
    // Loading validates the RHS at the default parameter values.
    let scale = spec
        .problem
        .param_names
        .iter()
        .position(|name| name == "Box.rate_scale")
        .unwrap();
    spec.problem.p[scale] = 0.75;
    spec.set_lanes(64);
    spec.set_min_lockstep_lanes(2);
    spec.set_lockstep_nodes(true);
    let served =
        earthsci_integrator::lanes::NODE_LANES_SERVED.load(std::sync::atomic::Ordering::Relaxed);
    let (replayed, report) = profile_forward(&spec);
    assert!(
        earthsci_integrator::lanes::NODE_LANES_SERVED.load(std::sync::atomic::Ordering::Relaxed)
            > served
    );
    spec.set_lanes(1);
    let serial = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap();
    assert_eq!(replayed.outputs, serial.outputs);
    let kept = report["documents"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["document"] == "kept" && d["at"] == "domain")
        .expect("the kept array evaluation is profiled");
    assert_eq!(kept["evaluations"], json!(1));

    // Run the same Rosenbrock leaf over independent cells, both on the caller
    // and through pooled lane workers.
    let mut config: Value = serde_json::from_slice(&std::fs::read(&rc).unwrap()).unwrap();
    let mut leaf = config["schedule"]["sequence"][0]["subcycle"].take();
    leaf["control"]["dt_scope"] = json!("cell");
    for (threads, lanes) in [(1, 1), (2, 2)] {
        leaf["partition"] = json!({"lanes": lanes});
        config["schedule"] = leaf.clone();
        let dir = scratch(&format!("scoped_{threads}"));
        let scoped = rc.with_file_name(format!("scoped_{threads}.json"));
        std::fs::write(&scoped, serde_json::to_vec(&config).unwrap()).unwrap();
        let (run, r) = profiled(&scoped, &dir, None, threads);
        agrees_with_tape(&run, &r, "scoped", None);
        let l = row(&r, "leaves", "chem_leaf");
        let attempts = l["steps"].as_u64().unwrap() + l["rejected"].as_u64().unwrap();
        assert!(attempts > 0);
        assert_eq!(l["factorizations"], json!(attempts));
        // One Jacobian a step: an attempt after a rejection keeps it.
        assert!(l["rejected"].as_u64().unwrap() > 0);
        assert_eq!(l["jacobians"], l["steps"]);
        let lanes_served = |name| {
            r["documents"]
                .as_array()
                .unwrap()
                .iter()
                .find(|d| d["document"] == name && d["at"] == "lanes")
                .unwrap_or_else(|| panic!("no lane evaluations of {name}: {r:#}"))["served"]
                .as_u64()
                .unwrap()
        };
        assert!(lanes_served("chem.rhs") > 0);
        assert_eq!(json!(lanes_served("chem.jacobian")), l["steps"]);
    }

    // Rodas4 has gamma = 1/4. At h = 1 only the first cell has W = 4 - 4.
    // Both states stay zero, so the shortened step and the remainder pass.
    let rc = fixtures().join("../../../profile/singular.run.json");
    let (run, r) = profiled(&rc, &scratch("singular"), Some(2), 1);
    agrees_with_tape(&run, &r, "singular", None);
    let l = row(&r, "leaves", "chem_leaf");
    assert_eq!(l["singular"], 1);
    assert_eq!(l["rejected"], 1);
    assert_eq!(l["steps"], 3);
    assert_eq!(l["jacobians"], 3);
    assert_eq!(l["factorizations"], 4);

    #[cfg(feature = "xla")]
    xla_profile();
}

#[cfg(feature = "xla")]
fn xla_profile() {
    use earthsci_integrator::forcing::DataOptions;
    use earthsci_integrator::planned::load_plan_with;
    use earthsci_integrator::xla_step::{host_replays, StepBackend};

    let rc = fixtures().join("toy_source_decay_map/map.run.json");
    let dir = scratch("xla_profile");
    let _ = std::fs::remove_dir_all(&dir);
    plan(&rc, &Options::default(), &AstDiffBands)
        .unwrap()
        .write(&dir)
        .unwrap();
    let data = DataOptions {
        compiler: Some(earthsci_ast::Compiler::Xla),
        ..Default::default()
    };
    let lp = load_plan_with::<f64>(&dir, &data).unwrap();
    let mut spec =
        RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.backend = StepBackend::XlaStep;
    profile::reset();
    profile::set_enabled(true);
    let run = spec.forward(&spec.u0(), &spec.problem.p);
    profile::set_enabled(false);
    assert!(run.unwrap().accepted > 8);
    let r = profile::report();
    assert_eq!(r["run"]["runs"], json!(1));
    assert_eq!(r["run"]["macro_steps"], json!(8));
    assert_eq!(r["run"]["xla_step_runs"], json!(1));
    assert!(r["run"]["seconds"].as_f64().unwrap() > 0.0);
    for section in ["nodes", "leaves", "solves", "subcycles", "documents"] {
        assert_eq!(r[section], json!([]), "{section}");
    }
    assert!(profile::format_table(&r).contains("detailed counters unavailable"));

    // With only the final output requested, the source overflows on the
    // third macro step, after two unobserved boundaries in the same call.
    spec.output_times = vec![spec.tspan.1];
    let mut p = spec.problem.p.clone();
    let a = spec
        .problem
        .param_names
        .iter()
        .position(|n| n == "Box.a")
        .unwrap();
    p[a] = 1.55e308;
    let before = host_replays();
    profile::reset();
    profile::set_enabled(true);
    let run = spec.forward(&spec.u0(), &p);
    profile::set_enabled(false);
    let error = run.unwrap_err().to_string();
    assert!(error.contains("returned Unstable at 2/"), "{error}");
    assert_eq!(host_replays(), before + 1);
    assert_eq!(profile::report()["run"]["macro_steps"], json!(2));
}
