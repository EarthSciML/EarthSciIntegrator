//! The run's thread count is the thread budget of every whole-domain
//! evaluation of a plan's documents (spec/partitioning.md §4, D270): the
//! right-hand side, Jacobian, time-derivative, adjoint-product,
//! switching and shifted documents' programs all share the loaded plan's
//! budget, `RunSpec::set_threads` sets it, and a budget of 1 keeps every
//! workspace serial. The results do not depend on it.

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::forcing::ForcingTimeline;
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
#[cfg(feature = "esio")]
use earthsci_integrator::{forcing::DataOptions, planned::load_plan_with};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
#[cfg(feature = "esio")]
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixtures() -> PathBuf {
    repo().join("tests/conformance/plans/fixtures")
}

#[cfg(feature = "esio")]
fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &to.join(e.file_name()));
        } else {
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Every program of the plan's documents shares the timeline's budget and
/// holds `threads`; returns how many programs there are and how many made a
/// workspace with that budget during the run.
fn check_budget(timeline: &ForcingTimeline, threads: usize, what: &str) -> (usize, usize) {
    let budget = timeline.document_threads();
    assert_eq!(budget.get(), threads, "{what}");
    let progs = timeline.document_programs();
    for p in &progs {
        assert!(
            p.document_threads().same(budget),
            "{what}: a document's program has its own budget"
        );
        if threads == 1 {
            assert!(
                p.pooled_workspace_threads().iter().all(|&t| t == 1),
                "{what}: a threaded workspace under a budget of 1"
            );
        }
    }
    let made = progs
        .iter()
        .filter(|p| p.pooled_workspace_threads().contains(&threads))
        .count();
    (progs.len(), made)
}

/// Rosenbrock adjoint of `reseact_mini` (its plan holds the right-hand-side,
/// Jacobian, time-derivative, vector-Jacobian, Hessian and frozen-tape
/// vector-Jacobian product documents): the gradient at one and at three
/// threads, bit for bit, with the budget reaching every document.
#[test]
#[cfg(feature = "esio")]
fn adjoint_documents_share_the_run_budget() {
    let fx = fixtures().join("reseact_mini");
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("document_threads");
    let rc: Value = serde_json::from_str(
        &std::fs::read_to_string(fx.join("adjoint_rosenbrock.run.json")).unwrap(),
    )
    .unwrap();
    let mut results = Vec::new();
    for threads in [1, 3] {
        let dir = work.join(format!("adjoint_rosenbrock.{threads}"));
        let _ = std::fs::remove_dir_all(&dir);
        copy_dir(&fx.join("adjoint_rosenbrock.golden"), &dir);
        let data = DataOptions {
            model: Some(
                fx.join("../../../toys/reseact_mini.esm")
                    .canonicalize()
                    .unwrap(),
            ),
            cache_dir: Some(work.join("esio-cache")),
            ..Default::default()
        };
        let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
        let pj: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
        let kinds: BTreeSet<&str> = pj["derived"]
            .as_object()
            .unwrap()
            .values()
            .filter_map(|d| d["kind"].as_str())
            .collect();
        for k in [
            "rhs",
            "jacobian",
            "time_derivative",
            "vjp",
            "hess_u",
            "hess_p",
            "ft_vjp_u",
            "ft_vjp_p",
        ] {
            assert!(kinds.contains(k), "the plan has no {k} document");
        }
        let mut adj = rc["adjoint"].clone();
        adj["wrt"] = json!(["u0", "params:Mini.k0", "params:Mini.vd"]);
        let rcrun = RunConfig::from_value(&json!({
            "esm_integrator": "0.1.0", "model": "model.esm",
            "schedule": pj["schedule"], "step": pj["step"], "adjoint": adj,
        }))
        .unwrap();
        let timeline = Arc::clone(&lp.timeline);
        let spec = RunSpec::<f64>::with_problem_and_tstops(
            lp.problem,
            &rcrun,
            (79200.0, 84600.0),
            None,
            timeline.refresh_times(),
        )
        .unwrap_or_else(|e| panic!("run spec: {e}"));
        spec.set_threads(threads);
        let (u0, p) = (spec.u0(), spec.problem.p.clone());
        let run = spec
            .forward(&u0, &p)
            .unwrap_or_else(|e| panic!("forward: {e}"));
        let g = spec.gradient(&run, &p).unwrap();
        let (n, made) = check_budget(&timeline, threads, "reseact_mini adjoint");
        println!("threads {threads}: {n} document programs, {made} with workspaces on the budget");
        // One program per derived document at least (each product document
        // is built by the gradient).
        let derived = pj["derived"]
            .as_object()
            .unwrap()
            .values()
            .filter(|d| d["kind"].as_str() != Some("state"))
            .count();
        assert!(n >= derived, "{n} programs for {derived} documents");
        assert!(made > 0, "no whole-domain evaluation on the budget");
        results.push((
            bits(&run.outputs.last().unwrap().1),
            g.functional.to_bits(),
            bits(&g.p),
            bits(&g.u0),
        ));
    }
    assert!(
        results[0] == results[1],
        "the gradient at three threads is not the one-thread gradient"
    );
}

/// `toy_regime_locate`'s located switches (a subcycle's switching
/// document, beside the right-hand-side, Jacobian and held documents):
/// their programs share the plan's budget, and the run is the one-thread
/// run bit for bit.
#[test]
fn located_switching_documents_share_the_run_budget() {
    let fx = fixtures().join("toy_regime_locate");
    let mut rc: Value =
        serde_json::from_slice(&std::fs::read(fx.join("locate.run.json")).unwrap()).unwrap();
    let model: Value =
        serde_json::from_slice(&std::fs::read(fx.join(rc["model"].as_str().unwrap())).unwrap())
            .unwrap();
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("document_threads_locate");
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(work.join("src")).unwrap();
    rc["model"] = json!("model.esm");
    std::fs::write(
        work.join("src/model.esm"),
        serde_json::to_vec(&model).unwrap(),
    )
    .unwrap();
    let rcpath = work.join("src/run.json");
    std::fs::write(&rcpath, serde_json::to_vec(&rc).unwrap()).unwrap();
    let dir = work.join("plan");
    plan(&rcpath, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("plan: {e}"));
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    assert!(
        pj["derived"]
            .as_object()
            .unwrap()
            .values()
            .any(|d| d["kind"] == "switching"),
        "no switching document"
    );
    let mut outs = Vec::new();
    for threads in [1, 2] {
        let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("load: {e}"));
        let timeline = Arc::clone(&lp.timeline);
        let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
            .unwrap_or_else(|e| panic!("run spec: {e}"));
        spec.set_threads(threads);
        let run = spec
            .forward(&spec.u0(), &spec.problem.p)
            .unwrap_or_else(|e| panic!("forward: {e}"));
        let (n, made) = check_budget(&timeline, threads, "toy_regime_locate");
        println!("threads {threads}: {n} document programs, {made} with workspaces on the budget");
        // The right-hand-side, Jacobian, held and switching documents.
        assert_eq!(n, pj["derived"].as_object().unwrap().len());
        // On more than one thread the subcycle's groups run on the executor
        // threads (D208) and evaluate at their cells, serially: no
        // whole-domain evaluation makes a workspace on the budget during the
        // run (the ones at load were made before the run set it).
        if threads == 1 {
            assert!(made > 0, "no whole-domain evaluation");
        } else {
            assert_eq!(made, 0, "a group evaluated a whole-domain workspace");
        }
        outs.push(bits(&run.outputs.last().unwrap().1));
    }
    assert!(outs[0] == outs[1], "the run at two threads differs");
}

/// A Rodas4 leaf whose right-hand side switches at a state crossing
/// (spec/methods.md §16), with its adjoint: the switching surfaces'
/// document, the right-hand-side, Jacobian and time-derivative documents
/// shifted to the switching sites, and the shifted adjoint products built
/// on first use (D254) all share the plan's budget; the gradient at two
/// threads is the one-thread gradient bit for bit.
#[test]
fn switching_and_shifted_documents_share_the_run_budget() {
    let sw = repo().join("tests/conformance/switching");
    let mut rc: Value =
        serde_json::from_str(&std::fs::read_to_string(sw.join("cross.TRBDF2.run.json")).unwrap())
            .unwrap();
    rc["schedule"]["alg"] = "Rodas4".into();
    rc["schedule"]["linsolve"] = "dense_lu".into();
    let model = sw
        .join(rc["model"].as_str().unwrap())
        .canonicalize()
        .unwrap();
    rc["model"] = model.to_str().unwrap().into();
    let adjoint =
        json!({"functional": {"mean": "M.x", "over": "final"}, "wrt": ["u0", "params:M.*"]});
    rc["adjoint"] = adjoint.clone();
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("document_threads_switching");
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let rcpath = work.join("run.json");
    std::fs::write(&rcpath, rc.to_string()).unwrap();
    let dir = work.join("plan");
    plan(&rcpath, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("plan: {e}"));
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    let derived = pj["derived"].as_object().unwrap().len();
    let mut results = Vec::new();
    for threads in [1, 2] {
        let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("load: {e}"));
        let timeline = Arc::clone(&lp.timeline);
        let rcrun = RunConfig::from_value(&json!({
            "esm_integrator": "0.1.0", "model": "model.esm",
            "schedule": pj["schedule"], "step": pj["step"], "adjoint": adjoint,
        }))
        .unwrap();
        let spec = RunSpec::<f64>::with_problem(lp.problem, &rcrun, lp.tspan, None)
            .unwrap_or_else(|e| panic!("run spec: {e}"));
        spec.set_threads(threads);
        let (u0, p) = (spec.u0(), spec.problem.p.clone());
        let run = spec
            .forward(&u0, &p)
            .unwrap_or_else(|e| panic!("forward: {e}"));
        let g = spec
            .gradient(&run, &p)
            .unwrap_or_else(|e| panic!("gradient: {e}"));
        let (n, made) = check_budget(&timeline, threads, "switching cross");
        println!(
            "threads {threads}: {n} document programs for {derived} derived documents, \
             {made} with workspaces on the budget"
        );
        // The derived documents' programs, the switching surfaces' and the
        // shifted documents' beside them.
        assert!(n >= derived + 2, "{n} programs for {derived} documents");
        assert!(made > 0, "no whole-domain evaluation on the budget");
        results.push((g.functional.to_bits(), bits(&g.p), bits(&g.u0)));
        if threads > 1 {
            // A new schedule using the same problem starts at one thread
            // even after the first run built threaded workspaces.
            let reused = RunSpec::<f64>::with_problem(spec.problem, &rcrun, lp.tspan, None)
                .unwrap_or_else(|e| panic!("reused run spec: {e}"));
            assert_eq!(timeline.document_threads().get(), 1);
            let rerun = reused.forward(&u0, &p).unwrap();
            assert_eq!(
                bits(&rerun.outputs.last().unwrap().1),
                bits(&run.outputs.last().unwrap().1),
            );
        }
    }
    assert!(
        results[0] == results[1],
        "the gradient at two threads differs"
    );
}
