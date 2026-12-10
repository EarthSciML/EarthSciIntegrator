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
//! overrides, repeatable). `--threads <n>` runs a `dt_scope` leaf's units,
//! a grouped subcycle's groups and a top-level pointwise solve's cells on
//! `n` threads (D99, D208, D217), which changes no result.
//!
//! `--serve` loads the plan once and runs it once per line of standard
//! input (D218), each line a JSON object `{"values": {name: value, ...},
//! "json": <file>}`: each name a state (its initial value), a scalar
//! parameter, or an array parameter, a value a number or an array, nested
//! arrays with the first index outermost, as a document's `default`.
//! A run is the run of the plan with those values as the variables'
//! defaults: its initial state is EarthSciAST's, `ic` equations evaluated
//! with them, and the other scalar parameters are the plan's; an array
//! parameter keeps the value last given. Every state at every
//! output time goes to the `json` file as with `--json`, and one JSON line
//! `{"ok": true, "seconds": s}` or `{"ok": false, "error": "..."}` answers
//! each request on standard output.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::{load_plan_with, load_plan_with_array_inputs, LoadedPlan};
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::tape::TapeRecord;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let usage = "usage: run_plan [--model <path>] [--cache-dir <dir>] [--url <source>=<template>]... [--json <file>] [--history] [--threads <n>] [--serve] <plan dir> <variable>...";
    let mut json_out: Option<PathBuf> = None;
    let mut data = DataOptions::default();
    let mut history = false;
    let mut threads = 1usize;
    let mut serve = false;
    let mut rest = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => data.model = Some(PathBuf::from(args.next().expect(usage))),
            "--json" => json_out = Some(PathBuf::from(args.next().expect(usage))),
            "--history" => history = true,
            "--serve" => serve = true,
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
    if serve {
        let lp =
            load_plan_with_array_inputs::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
        eprintln!("load {:.2} s", t0.elapsed().as_secs_f64());
        serve_runs(lp, threads);
        return;
    }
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
        write_json(path, &dofs, &run.outputs).unwrap_or_else(|e| panic!("{e}"));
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

/// Every state at every output time: `{"t": [...], "states": {name: [[...], ...]}}`.
fn write_json(
    path: &std::path::Path,
    dofs: &std::collections::BTreeMap<String, Vec<usize>>,
    outputs: &[(f64, Vec<f64>)],
) -> Result<(), String> {
    let mut states = serde_json::Map::new();
    for (name, js) in dofs {
        let rows: Vec<Vec<f64>> = outputs
            .iter()
            .map(|(_, u)| js.iter().map(|&j| u[j]).collect())
            .collect();
        states.insert(name.clone(), serde_json::json!(rows));
    }
    let t: Vec<f64> = outputs.iter().map(|(t, _)| *t).collect();
    let doc = serde_json::json!({"t": t, "states": states});
    std::fs::write(path, doc.to_string()).map_err(|e| format!("{}: {e}", path.display()))
}

/// A JSON value flattened column-major: a number, or arrays nested with the
/// first index outermost, as a document's `default`.
fn flatten(v: &serde_json::Value) -> Result<Vec<f64>, String> {
    if !v.is_array() {
        return Ok(vec![v.as_f64().ok_or("neither a number nor an array")?]);
    }
    let mut shape = Vec::new();
    let mut at = v;
    while let Some(a) = at.as_array() {
        shape.push(a.len());
        match a.first() {
            Some(x) => at = x,
            None => break,
        }
    }
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n);
    for f in 0..n {
        // Element f, the first index fastest.
        let (mut rest, mut x) = (f, v);
        for &len in &shape {
            let i = rest % len;
            rest /= len;
            x = x
                .as_array()
                .and_then(|a| a.get(i))
                .ok_or("a ragged array")?;
        }
        out.push(x.as_f64().ok_or("an array of other than numbers")?);
    }
    Ok(out)
}

/// `--serve` (D218): one run of the loaded plan per request line.
fn serve_runs(lp: LoadedPlan<f64>, threads: usize) {
    use std::io::{BufRead, Write};
    let dofs = lp.state_dofs.clone();
    let timeline = lp.timeline.clone();
    let initial = lp.initial.clone().expect("a plan read from its directory");
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("run spec: {e}"));
    spec.set_threads(threads);
    let (u0, p0) = (spec.u0(), spec.problem.p.clone());
    let names = spec.problem.param_names.clone();
    let run = |req: &serde_json::Value| -> Result<f64, String> {
        let t = Instant::now();
        let values = req["values"].as_object().cloned().unwrap_or_default();
        // The initial state the plan with these defaults starts from, its
        // ic equations evaluated with them.
        let mut u = if values.is_empty() {
            u0.clone()
        } else {
            initial
                .with_defaults(&values)
                .map_err(|e| format!("initial state: {e}"))?
        };
        let mut p = p0.clone();
        let ti = t.elapsed().as_secs_f64();
        for (name, value) in &values {
            let x = flatten(value).map_err(|e| format!("{name}: {e}"))?;
            if let Some(js) = dofs.get(name) {
                if x.len() != js.len() {
                    return Err(format!(
                        "{name}: {} values for {} elements",
                        x.len(),
                        js.len()
                    ));
                }
                for (&j, &v) in js.iter().zip(&x) {
                    u[j] = v;
                }
            } else if let Some(i) = names.iter().position(|n| n == name) {
                match x[..] {
                    [v] => p[i] = v,
                    _ => {
                        return Err(format!(
                            "{name}: a scalar parameter given {} values",
                            x.len()
                        ))
                    }
                }
            } else if timeline.set_array_parameter(name, &x)? == 0 {
                return Err(format!(
                    "{name} is no state, scalar parameter or array parameter a document reads"
                ));
            }
        }
        let out = spec.forward(&u, &p).map_err(|e| {
            let faults: Vec<String> = spec
                .problem
                .operators
                .iter()
                .filter_map(|op| op.fault().map(|f| format!("operator {}: {f}", op.name())))
                .collect();
            format!(
                "forward: {e}{}",
                faults.iter().map(|f| format!("; {f}")).collect::<String>()
            )
        })?;
        if let Some(path) = req["json"].as_str() {
            write_json(std::path::Path::new(path), &dofs, &out.outputs)?;
        }
        eprintln!(
            "initial state {ti:.2} s, run {:.2} s",
            t.elapsed().as_secs_f64() - ti
        );
        Ok(t.elapsed().as_secs_f64())
    };
    let stdout = std::io::stdout();
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap_or_else(|e| panic!("stdin: {e}"));
        if line.trim().is_empty() {
            continue;
        }
        let answer = match serde_json::from_str::<serde_json::Value>(&line)
            .map_err(|e| format!("request: {e}"))
            .and_then(|req| run(&req))
        {
            Ok(s) => serde_json::json!({"ok": true, "seconds": s}),
            Err(e) => serde_json::json!({"ok": false, "error": e}),
        };
        let mut out = stdout.lock();
        writeln!(out, "{answer}")
            .and_then(|()| out.flush())
            .unwrap_or_else(|e| panic!("stdout: {e}"));
    }
}
