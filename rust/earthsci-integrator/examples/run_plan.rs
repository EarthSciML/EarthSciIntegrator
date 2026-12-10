//! Loads a plan directory, runs it forward and prints the named variables at
//! the end. Pass `--history` to print the solve records.
//!
//! ```text
//! cargo run --release -p earthsci-integrator --features zarr-output --example run_plan -- [options] <plan dir> <variable>...
//! ```
//!
//! A plan that reads data (its `forcing`, spec/operator-interface.md §8.4)
//! needs its model: `--model <path>` (default: the plan's `inputs.model.path`
//! relative to the plan directory, when that file exists), and optionally
//! `--cache-dir <dir>` and `--url <source>=<template>` (EarthSciAST's URL
//! overrides, repeatable). `--threads <n>` runs a `dt_scope` leaf's units
//! and a grouped subcycle's groups on `n` threads (D99, D208), which
//! changes no result.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::tape::TapeRecord;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let usage = "usage: run_plan [--model <path>] [--cache-dir <dir>] [--url <source>=<template>]... [--json <file>] [--history] [--threads <n>] <plan dir> <variable>...";
    let mut json_out: Option<PathBuf> = None;
    let mut data = DataOptions::default();
    let mut history = false;
    let mut threads = 1usize;
    let mut rest = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => data.model = Some(PathBuf::from(args.next().expect(usage))),
            "--json" => json_out = Some(PathBuf::from(args.next().expect(usage))),
            "--history" => history = true,
            "--threads" => threads = args.next().and_then(|n| n.parse().ok()).expect(usage),
            "--cache-dir" => data.cache_dir = Some(PathBuf::from(args.next().expect(usage))),
            "--url" => {
                let kv = args.next().expect(usage);
                let (k, v) = kv.split_once('=').expect(usage);
                data.url_overrides.insert(k.to_string(), v.to_string());
            }
            _ => rest.push(a),
        }
    }
    let mut rest = rest.into_iter();
    let dir = PathBuf::from(rest.next().expect(usage));
    let vars: Vec<String> = rest.collect();
    if data.model.is_none() {
        // The plan's model, as the Julia runtime finds it by default.
        let plan: serde_json::Value = std::fs::read_to_string(dir.join("plan.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        if plan.get("forcing").is_some() {
            if let Some(p) = plan["inputs"]["model"]["path"].as_str() {
                let m = dir.join(p);
                if m.exists() {
                    data.model = Some(m);
                }
            }
        }
    }
    let t0 = Instant::now();
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
    let dofs = lp.state_dofs.clone();
    let mut spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("run spec: {e}"));
    spec.history = history;
    spec.set_threads(threads);
    let tl = t0.elapsed().as_secs_f64();
    let run = match spec.forward(&spec.u0(), &spec.problem.p) {
        Ok(r) => r,
        Err(e) => {
            for op in &spec.problem.operators {
                if let Some(f) = op.fault() {
                    eprintln!("operator {}: {f}", op.name());
                }
            }
            panic!("forward: {e}")
        }
    };
    let u = run.final_state();
    for v in &vars {
        let x: Vec<f64> = dofs[v].iter().map(|&j| u[j]).collect();
        println!("{v} = {x:?}");
    }
    if let Some(path) = &json_out {
        // Every state at every output time: {"t": [...], "states": {name: [[...], ...]}}.
        let mut states = serde_json::Map::new();
        for (name, js) in &dofs {
            let rows: Vec<Vec<f64>> = run
                .outputs
                .iter()
                .map(|(_, u)| js.iter().map(|&j| u[j]).collect())
                .collect();
            states.insert(name.clone(), serde_json::json!(rows));
        }
        let t: Vec<f64> = run.outputs.iter().map(|(t, _)| *t).collect();
        let doc = serde_json::json!({"t": t, "states": states});
        std::fs::write(path, doc.to_string()).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    for r in &run.tape.records {
        if let TapeRecord::Solve { .. } = r {
            println!("{r:?}");
        }
    }
    println!("load {tl:.2} s, total {:.2} s", t0.elapsed().as_secs_f64());
    let (na, ni, nj) = earthsci_integrator::algebraic::newton_stats();
    if na > 0 {
        println!("newton: {na} attempts, {ni} iterations, {nj} Jacobians");
    }
}
