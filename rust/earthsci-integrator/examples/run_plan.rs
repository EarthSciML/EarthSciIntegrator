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
//! overrides, repeatable). `--lanes <n>` runs up to `n` groups of a grouped
//! subcycle as lanes of one lock-step batch where its groups' children are
//! leaves the lane kernel serves (D232; `--lanes 1` runs every group
//! alone; a batch of fewer than `--min-lockstep-lanes <n>` groups, default
//! 8, runs its groups alone). `--node-rounds` says how the groups of grouped
//! subcycles whose children are made of sequences, leaves, maps and solves
//! run: `direct`, the default, by the direct driver, every node once for all
//! groups before the next (D318); `masked` the same with the groups that have
//! ended kept in the calls; `off` every group alone; `rerun`, also
//! `--lockstep-nodes`, in the older lock-step batches of nodes (D252).
//! `--pooled-lanes` runs the
//! groups of other grouped subcycles as lanes of pooled batches (D231);
//! none changes a result. `--call-sizes <n>,<n>,...` gives the sizes, in
//! lanes, of the calls that serve such lanes together (default
//! 1,2,4,8,16,32,64,128), which changes no result either.
//! `--threads <n>` runs a `dt_scope` leaf's units,
//! a grouped subcycle's groups and a top-level pointwise solve's cells on
//! `n` threads (D99, D208, D217), which changes no result.
//! `--compiler <name>` names the EarthSciAST compiler that builds every
//! document of the plan ([`DataOptions::compiler`]): `native` (the default)
//! or `xla`, which needs this crate's `xla` feature (and its prebuilt
//! `xla_extension`). The host stepper runs either; a document the named
//! compiler cannot build is a load error, never another compiler's.
//! `--passes <name>=on|off,...` switches EarthSciAST's optimization passes
//! for every document of the plan ([`DataOptions::passes`], D249), by this
//! binding's names (`earthsci_ast::optimization_passes`): a backend pass
//! (`fuse`, say) changes no result; a document pass that may change the
//! last bits, switched from its default, makes the run a measuring run,
//! which standard error says. Refused: a name EarthSciAST does not know, a
//! pass of a backend the run's compiler does not use (`fuse`, a tape pass,
//! with `--compiler xla`), and a pass of the planner (`kept_observeds`),
//! which the run config switches before the plan is made
//! ([`earthsci_integrator::passes::parse_switches`]).
//! `--pass-summary` prints, after the runs, per pass whether it is on, the
//! number of builds (programs, and Problems built for no program) it ran
//! in and its total count of changes ([`LoadedPlan::passes`]), to standard
//! error.
//!
//! A lifted plan (its entry `lifts`, spec/plan.md §7.8) is run for every cell
//! of the lift. A variable is then the whole field, column-major over the lift
//! axes followed by the variable's own, on standard output and in the `json`
//! file. With `--serve` a request is `{"cells": [{name: value, ...}, ...],
//! "json": <file>}`, the values of every cell, the first lift axis fastest.
//! With `"steps"`, a list with such a list of cells for each macro step, the
//! cells take these parameters at that step. In place of both, `"files":
//! {"record": <dimension>, "axes": [<dimension of each lift axis>, ...],
//! "start": [{"path", "names", "first"}, ...], "steps": {"path", "names",
//! "first"}}` reads the variables `names` from NetCDF files
//! ([`earthsci_integrator::cell_file`]), from the record `first` on.
//! `"cells_json": <file>` in place of `json` (`--cells-json <file>` for a
//! single run) writes each cell's states when its chunk has taken the step,
//! one line of JSON per cell and output time, `{"t": t, "cell": [index on each
//! lift axis, from 1], "states": {name: [...], ...}}`; the whole field is then
//! never in memory.
//! `--history` does not take one. `--chunk <n>` takes `n` cells at a time
//! through a macro step's schedule, meeting at its solves and grouped subcycles
//! (default 16); it changes no result.
//!
//! `--serve` loads the plan once and runs it once per line of standard
//! input (D218), each line a JSON object `{"values": {name: value, ...},
//! "json": <file>}`: each name a state (its initial value), a scalar
//! parameter, or an array parameter, a value a number or an array, nested
//! arrays with the first index outermost, as a document's `default`.
//! A run is the run of the plan with those values as the variables'
//! defaults: its initial state is EarthSciAST's, `ic` equations evaluated
//! with them, and the other scalar parameters are the plan's; an array
//! parameter keeps the value last given. The array parameters a request
//! may set are named when the plan is loaded, `--array-parameters
//! <name>,<name>,...` (D265): the documents read those from run-time slots
//! and bake every other one, and a request that sets another is refused
//! with an error that names it. Every state at every
//! output time goes to the `json` file as with `--json`, and one JSON line
//! `{"ok": true, "seconds": s}` or `{"ok": false, "error": "..."}` answers
//! each request on standard output. A solve that converged only after its
//! `recover` ladder (spec/methods.md §15.7) is reported on standard error.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lifted::{
    is_lifted, load_lifted_plan_with_array_inputs, LiftedRun, LiftedSpec, StepCells, StepInputs,
};
use earthsci_integrator::planned::{load_plan_with, load_plan_with_array_inputs, LoadedPlan};
use earthsci_integrator::schedule::{NodeRounds, RunSpec};
use earthsci_integrator::serve::Server;
use earthsci_integrator::tape::TapeRecord;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let usage = "usage: run_plan [--model <path>] [--cache-dir <dir>] [--url <source>=<template>]... [--json <file>] [--history] [--threads <n>] [--compiler native|xla] [--passes <name>=on|off,...] [--pass-summary] [--lanes <n>] [--pooled-lanes] [--lockstep-nodes] [--node-rounds off|rerun|direct|masked] [--min-lockstep-lanes <n>] [--call-sizes <n>,...] [--chunk <n>] [--cells-json <file>] [--serve [--array-parameters <name>,...]] <plan dir> <variable>...";
    let mut json_out: Option<PathBuf> = None;
    let mut data = DataOptions::default();
    let mut history = false;
    let mut threads = 1usize;
    let mut lanes: Option<usize> = None;
    let mut chunk = None;
    let mut cells_json: Option<PathBuf> = None;
    let mut pooled = false;
    let mut nodes = NodeRounds::default();
    let mut min_lockstep: Option<usize> = None;
    let mut serve = false;
    let mut array_parameters: Vec<String> = Vec::new();
    let mut pass_summary = false;
    let mut passes: Option<String> = None;
    let mut rest = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => data.model = Some(PathBuf::from(args.next().expect(usage))),
            "--json" => json_out = Some(PathBuf::from(args.next().expect(usage))),
            "--history" => history = true,
            "--serve" => serve = true,
            "--array-parameters" => array_parameters.extend(
                args.next()
                    .expect(usage)
                    .split(',')
                    .filter(|n| !n.is_empty())
                    .map(str::to_string),
            ),
            "--threads" => threads = args.next().and_then(|n| n.parse().ok()).expect(usage),
            "--compiler" => {
                let name = args.next().expect(usage);
                let c =
                    earthsci_ast::Compiler::parse_named(&name).unwrap_or_else(|e| panic!("{e}"));
                data.compiler = Some(c);
            }
            "--passes" => passes = Some(args.next().expect(usage)),
            "--pass-summary" => pass_summary = true,
            "--lanes" => lanes = Some(args.next().and_then(|n| n.parse().ok()).expect(usage)),
            "--chunk" => chunk = Some(args.next().and_then(|n| n.parse().ok()).expect(usage)),
            "--cells-json" => cells_json = Some(PathBuf::from(args.next().expect(usage))),
            "--pooled-lanes" => pooled = true,
            "--lockstep-nodes" => nodes = NodeRounds::Rerun,
            "--node-rounds" => {
                nodes = match args.next().expect(usage).as_str() {
                    "off" => NodeRounds::Off,
                    "rerun" => NodeRounds::Rerun,
                    "direct" => NodeRounds::Direct,
                    "masked" => NodeRounds::DirectMasked,
                    n => panic!("--node-rounds {n}: off, rerun, direct or masked"),
                }
            }
            "--min-lockstep-lanes" => {
                min_lockstep = Some(args.next().and_then(|n| n.parse().ok()).expect(usage))
            }
            "--call-sizes" => {
                let sizes: Option<Vec<usize>> = args
                    .next()
                    .and_then(|t| t.split(',').map(|n| n.parse().ok()).collect());
                data.call_sizes = earthsci_integrator::lanes::CallSizes::new(&sizes.expect(usage))
                    .unwrap_or_else(|e| panic!("{e}"));
            }
            "--cache-dir" => data.cache_dir = Some(PathBuf::from(args.next().expect(usage))),
            "--url" => {
                let kv = args.next().expect(usage);
                let (k, v) = kv.split_once('=').expect(usage);
                data.url_overrides.insert(k.to_string(), v.to_string());
            }
            _ => rest.push(a),
        }
    }
    if let Some(text) = passes {
        let compiler = data.compiler.unwrap_or(earthsci_ast::Compiler::Native);
        data.passes = parse_passes(&text, compiler).unwrap_or_else(|e| panic!("{e}"));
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
    let set_options = |spec: &RunSpec<f64>| {
        spec.set_threads(threads);
        if let Some(n) = lanes {
            spec.set_lanes(n);
        }
        spec.set_pooled_lanes(pooled);
        spec.set_node_rounds(nodes);
        if let Some(n) = min_lockstep {
            spec.set_min_lockstep_lanes(n);
        }
    };
    if is_lifted(&dir).unwrap_or_else(|e| panic!("load: {e}")) {
        assert!(!history, "--history does not take a lifted plan");
        let lp = load_lifted_plan_with_array_inputs::<f64>(&dir, &data, &array_parameters)
            .unwrap_or_else(|e| panic!("load: {e}"));
        report_passes(&lp.cell, &data);
        let tally = lp.cell.passes.clone();
        let mut spec = LiftedSpec::new(lp, None).unwrap_or_else(|e| panic!("run spec: {e}"));
        set_options(&spec.spec);
        if let Some(n) = chunk {
            spec.set_chunk(n);
        }
        if serve {
            eprintln!("load {:.2} s", t0.elapsed().as_secs_f64());
            serve_lifted(&mut spec);
            if pass_summary {
                eprint!("{}", tally.summary());
            }
            return;
        }
        let tl = t0.elapsed().as_secs_f64();
        if let Some(path) = &cells_json {
            assert!(
                json_out.is_none() && vars.is_empty(),
                "--cells-json writes every state; it takes no --json and no variable"
            );
            let (inputs, fill) = (spec.step_values(&serde_json::Value::Null))
                .unwrap_or_else(|e| panic!("forward: {e}"));
            run_lifted(&mut spec, &inputs, fill, Some(path))
                .unwrap_or_else(|e| panic!("forward: {e}"));
            if pass_summary {
                eprint!("{}", tally.summary());
            }
            let total = t0.elapsed().as_secs_f64();
            println!("{} cells, load {tl:.2} s, total {total:.2} s", spec.cells());
            return;
        }
        let run = spec.forward().unwrap_or_else(|e| panic!("forward: {e}"));
        let total = t0.elapsed().as_secs_f64();
        let field = |v: &str| spec.field(v).unwrap_or_else(|| panic!("no state {v}")).0;
        let (_, u) = run.outputs.last().expect("an output");
        for v in &vars {
            println!("{v} = {:?}", &u[field(v)]);
        }
        if let Some(path) = &json_out {
            std::fs::write(path, spec.states_json(&run.outputs).to_string())
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        if pass_summary {
            eprint!("{}", tally.summary());
        }
        println!("{} cells, load {tl:.2} s, total {total:.2} s", spec.cells());
        return;
    }
    assert!(cells_json.is_none(), "--cells-json is for a lifted plan");
    if serve {
        let lp = load_plan_with_array_inputs::<f64, _>(&dir, &data, &array_parameters)
            .unwrap_or_else(|e| panic!("load: {e}"));
        eprintln!("load {:.2} s", t0.elapsed().as_secs_f64());
        report_passes(&lp, &data);
        let tally = lp.passes.clone();
        serve_runs(
            lp,
            threads,
            lanes,
            (pooled, nodes),
            min_lockstep,
            std::io::stdin().lock(),
            (std::io::stdout(), std::io::stderr()),
        );
        if pass_summary {
            eprint!("{}", tally.summary());
        }
        return;
    }
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
    report_passes(&lp, &data);
    let tally = lp.passes.clone();
    let dofs = lp.state_dofs.clone();
    let mut spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("run spec: {e}"));
    spec.history = history;
    set_options(&spec);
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
    if pass_summary {
        eprint!("{}", tally.summary());
    }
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
    let (jf, jr) = earthsci_integrator::leaf::jacobian_reuse_stats();
    if jf + jr > 0 {
        println!("trial Jacobians: {jf} formed, {jr} reused");
    }
    let (first, taken, own) = earthsci_integrator::leaf::trial_factor_stats();
    if first + taken + own > 0 {
        let (refused, retaken) = earthsci_integrator::leaf::trial_factor_refusals();
        println!("trial factorizations: {first} by first halves, {taken} taken by second halves, {own} second halves' own, {refused} refused for size, {retaken} steps retaken after a non-finite state");
    }
}

/// The switches of `--passes <text>` for a run whose programs `compiler`
/// builds: EarthSciAST's text form, refused, with the option named, where
/// [`earthsci_integrator::passes::parse_switches`] refuses it (a planner
/// pass, an unknown name, a part that is not `name=on` or `name=off`, a
/// pass of a backend the run does not use), never ignored (D249).
fn parse_passes(
    text: &str,
    compiler: earthsci_ast::Compiler,
) -> Result<earthsci_ast::PassSwitches, String> {
    earthsci_integrator::passes::parse_switches(text, compiler)
        .map_err(|e| format!("--passes {text}: {e}"))
}

/// Says on standard error which pass switches the run was loaded with, and
/// that it is a measuring run when a pass that may change the last bits is
/// off its default (D249). With `--pass-summary`, the summary of the passes
/// over the plan's builds follows the runs, so that it holds the programs
/// the first step finishes (a program's tiling).
fn report_passes(lp: &LoadedPlan<f64>, data: &DataOptions) {
    if data.passes != earthsci_ast::PassSwitches::DEFAULT {
        eprintln!("passes {}", data.passes);
    }
    let measuring = lp.passes.summary().measuring();
    if !measuring.is_empty() {
        eprintln!(
            "a measuring run: {} switched from EarthSciAST's default, so results may differ from the plan's in the last bits",
            measuring.join(", ")
        );
    }
}

/// Every state at every output time: `{"t": [...], "states": {name: [[...], ...]}}`.
fn write_json(
    path: &std::path::Path,
    dofs: &std::collections::BTreeMap<String, Vec<usize>>,
    outputs: &[(f64, Vec<f64>)],
) -> Result<(), String> {
    let doc = earthsci_integrator::serve::states_json(dofs, outputs);
    std::fs::write(path, doc.to_string()).map_err(|e| format!("{}: {e}", path.display()))
}

/// A run of the lifted plan, its outputs written to `cells_json` cell by cell
/// as they are made, or returned whole.
fn run_lifted(
    spec: &mut LiftedSpec<f64>,
    inputs: &StepInputs,
    fill: impl FnMut(&StepCells, &mut [f64]) -> Result<(), String>,
    cells_json: Option<&std::path::Path>,
) -> Result<LiftedRun<f64>, String> {
    let Some(path) = cells_json else {
        return spec.forward_with(inputs, fill).map_err(|e| e.to_string());
    };
    let failed = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).map_err(failed)?);
    let states = spec.cell_states();
    let run = spec.run_with(inputs, fill, |t, c, u| {
        writeln!(file, "{}", states.json(t, c, u)).map_err(failed)
    });
    let run = run.map_err(|e| e.to_string())?;
    file.flush().map_err(failed)?;
    Ok(run)
}

#[cfg(feature = "esio")]
fn first_record(part: &serde_json::Value) -> Result<usize, String> {
    part.get("first").map_or(Ok(0), |v| {
        v.as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .ok_or_else(|| format!("files: invalid first record {v}"))
    })
}

/// A run of the lifted plan with its cells' values from files, as the request's
/// `files` says.
#[cfg(feature = "esio")]
fn from_files(
    spec: &mut LiftedSpec<f64>,
    files: &serde_json::Value,
    cells_json: Option<&std::path::Path>,
) -> Result<LiftedRun<f64>, String> {
    use earthsci_integrator::cell_file::{start, CellFile, Start};
    let names = |v: &serde_json::Value| -> Result<Vec<String>, String> {
        serde_json::from_value(v.clone()).map_err(|e| format!("files: {e}"))
    };
    let axes = names(&files["axes"])?;
    let record = files["record"].as_str().ok_or("files: no record")?;
    let open = |spec: &LiftedSpec<f64>, v: &serde_json::Value| {
        let path = v["path"].as_str().ok_or("files: no path")?;
        CellFile::open(std::path::Path::new(path), record, &axes, spec).map_err(|e| e.to_string())
    };
    let mut parts = Vec::new();
    for part in files["start"].as_array().into_iter().flatten() {
        parts.push(Start {
            file: open(spec, part)?,
            names: names(&part["names"])?,
            record: first_record(part)?,
        });
    }
    start(spec, &parts).map_err(|e| e.to_string())?;
    let part = &files["steps"];
    if part.is_null() {
        let none = spec.step_inputs(&[]).map_err(|e| e.to_string())?;
        return run_lifted(spec, &none, |_, _| Ok(()), cells_json);
    }
    let file = open(spec, part)?;
    let mut steps = file
        .steps(spec, &names(&part["names"])?, first_record(part)?)
        .map_err(|e| e.to_string())?;
    let inputs = steps.inputs().clone();
    let mut reading = std::time::Duration::ZERO;
    let fill = |at: &StepCells, values: &mut [f64]| {
        let t = Instant::now();
        let filled = steps.fill(at, values);
        reading += t.elapsed();
        filled
    };
    let run = run_lifted(spec, &inputs, fill, cells_json);
    eprintln!("read the steps' inputs in {:.3} s", reading.as_secs_f64());
    run
}

#[cfg(not(feature = "esio"))]
fn from_files(
    _: &mut LiftedSpec<f64>,
    _: &serde_json::Value,
    _: Option<&std::path::Path>,
) -> Result<LiftedRun<f64>, String> {
    Err("files are read with the feature esio".into())
}

/// `--serve` of a lifted plan: one run of every cell per request line.
fn serve_lifted(spec: &mut LiftedSpec<f64>) {
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap_or_else(|e| panic!("stdin: {e}"));
        if line.trim().is_empty() {
            continue;
        }
        let mut run = || -> Result<f64, String> {
            let req: serde_json::Value =
                serde_json::from_str(&line).map_err(|e| format!("request: {e}"))?;
            let cells_json = req["cells_json"].as_str().map(std::path::Path::new);
            if cells_json.is_some() && !req["json"].is_null() {
                return Err("a request takes json or cells_json, not both".into());
            }
            let mut t = Instant::now();
            let out = if req["files"].is_null() {
                spec.set_all(&req["cells"]).map_err(|e| e.to_string())?;
                t = Instant::now();
                let (inputs, fill) = spec.step_values(&req["steps"]).map_err(|e| e.to_string())?;
                run_lifted(spec, &inputs, fill, cells_json)?
            } else {
                from_files(spec, &req["files"], cells_json)?
            };
            let seconds = t.elapsed().as_secs_f64();
            eprintln!("run {seconds:.2} s");
            if let Some(path) = req["json"].as_str() {
                std::fs::write(path, spec.states_json(&out.outputs).to_string())
                    .map_err(|e| format!("{path}: {e}"))?;
            }
            Ok(seconds)
        };
        let answer = match run() {
            Ok(s) => serde_json::json!({"ok": true, "seconds": s}),
            Err(e) => serde_json::json!({"ok": false, "error": e}),
        };
        println!("{answer}");
    }
}

/// `--serve` (D218): one run of the loaded plan per request line.
fn serve_runs(
    lp: LoadedPlan<f64>,
    threads: usize,
    lanes: Option<usize>,
    (pooled, nodes): (bool, NodeRounds),
    min_lockstep: Option<usize>,
    input: impl BufRead,
    (mut output, mut diagnostics): (impl Write, impl Write),
) {
    let mut server = Server::new(lp).unwrap_or_else(|e| panic!("run spec: {e}"));
    let spec = &server.spec;
    spec.set_threads(threads);
    if let Some(n) = lanes {
        spec.set_lanes(n);
    }
    spec.set_pooled_lanes(pooled);
    spec.set_node_rounds(nodes);
    if let Some(n) = min_lockstep {
        spec.set_min_lockstep_lanes(n);
    }
    let mut run = |req: &serde_json::Value| -> Result<f64, String> {
        let t = Instant::now();
        let values = req["values"].as_object().cloned().unwrap_or_default();
        let (mut u, mut p) = server.initial(&values)?;
        let ti = t.elapsed().as_secs_f64();
        server.apply(&values, &mut u, &mut p)?;
        let out = server.run(&u, &p)?;
        if let Some(path) = req["json"].as_str() {
            write_json(std::path::Path::new(path), &server.dofs, &out.outputs)?;
        }
        for r in &out.recoveries {
            writeln!(
                diagnostics,
                "solve {} at t = {}: converged after recover {:?}, {} iterations in the last attempt",
                r.path, r.t, r.recover, r.iterations
            )
            .expect("stderr");
        }
        eprintln!(
            "initial state {ti:.2} s, run {:.2} s",
            t.elapsed().as_secs_f64() - ti
        );
        let (first, taken, own) = earthsci_integrator::leaf::trial_factor_stats();
        if first + taken + own > 0 {
            let (refused, retaken) = earthsci_integrator::leaf::trial_factor_refusals();
            eprintln!(
                "trial factorizations so far: {first} by first halves, {taken} taken by second halves, {own} second halves' own, {refused} refused for size, {retaken} steps retaken after a non-finite state"
            );
        }
        Ok(t.elapsed().as_secs_f64())
    };
    for line in input.lines() {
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
        writeln!(output, "{answer}")
            .and_then(|()| output.flush())
            .unwrap_or_else(|e| panic!("stdout: {e}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use earthsci_integrator_planner::{astdiff::AstDiffBands, plan, Options};
    use serde_json::{json, Value};
    use std::path::Path;

    #[cfg(feature = "esio")]
    #[test]
    fn file_request_record_defaults_only_when_omitted() {
        assert_eq!(first_record(&json!({})).unwrap(), 0);
        assert_eq!(first_record(&json!({"first": 2})).unwrap(), 2);
        for first in [json!(-1), json!("2"), Value::Null, json!(1.5)] {
            assert!(first_record(&json!({"first": first})).is_err());
        }
    }

    /// `--passes` passes EarthSciAST's refusal of a name it does not know
    /// on, naming the option, and takes this binding's names.
    #[test]
    fn passes_option_refuses_an_unknown_name() {
        let native = earthsci_ast::Compiler::Native;
        let e = parse_passes("fusion=off", native).unwrap_err();
        assert!(
            e.starts_with("--passes fusion=off: ")
                && e.contains("no optimization pass is named `fusion`"),
            "{e}"
        );
        // A Julia backend pass is not this binding's.
        assert!(parse_passes("cadence_tiers=off", native).is_err());
        // A planner pass is switched in the run config.
        let e = parse_passes("kept_observeds=off", native).unwrap_err();
        assert!(e.contains("run config"), "{e}");
        let s = parse_passes("fuse=off, narrow=off", native).unwrap();
        assert!(!s.is_on("fuse").unwrap() && !s.is_on("narrow").unwrap());
    }

    #[test]
    fn resident_requests_use_retained_arrays_for_initial_equations() {
        let dir = tempfile::tempdir().unwrap();
        let model = json!({
            "esm": "2.1.0",
            "metadata": {"name": "resident_initial"},
            "index_sets": {"cell": {"kind": "interval", "size": 2}},
            "models": {
                "M": {
                    "variables": {
                        "x": {"type": "unknown", "shape": ["cell"]},
                        "a": {"type": "parameter", "shape": ["cell"], "default": [1, 2]},
                        "b": {"type": "parameter", "shape": ["cell"], "default": [0, 0]}
                    },
                    "equations": [
                        {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": {"op": "+", "args": ["a", "b"]}},
                        {"lhs": {"op": "ic", "args": ["x"]}, "rhs": "a"}
                    ]
                }
            },
            "solver": {"time_span": {"start": 0, "end": 1}}
        });
        let config = json!({
            "esm_integrator": "0.1.0",
            "model": "model.esm",
            "operators": {"main": {"select": {"components": "M"}}},
            "step": {"dt": 1},
            "schedule": {"leaf": "main", "alg": "ForwardEuler", "dt": "step"}
        });
        let input = dir.path().join("run.json");
        std::fs::write(dir.path().join("model.esm"), model.to_string()).unwrap();
        std::fs::write(&input, config.to_string()).unwrap();
        let plan_dir = dir.path().join("plan");
        plan(&input, &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&plan_dir))
            .unwrap();
        let lp = load_plan_with_array_inputs::<f64, _>(&plan_dir, &DataOptions::default(), ["M.a"])
            .unwrap();

        let first = dir.path().join("first.json");
        let second = dir.path().join("second.json");
        let input = format!(
            "{}
{}
",
            json!({"values": {"M.a": [3, 5]}, "json": first}),
            json!({"json": second}),
        );
        let mut reply = Vec::new();
        serve_runs(
            lp,
            1,
            None,
            (false, NodeRounds::default()),
            None,
            input.as_bytes(),
            (&mut reply, std::io::sink()),
        );
        let reply = String::from_utf8(reply).unwrap();
        for line in reply.lines() {
            let response: Value = serde_json::from_str(line).unwrap();
            assert_eq!(response["ok"], true, "{response}");
        }
        for path in [first, second] {
            let run: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            assert_eq!(run["states"]["M.x"], json!([[3.0, 5.0], [6.0, 10.0]]));
        }

        // D265: an array parameter not named at load is baked, and a
        // request that sets it is refused by name, never ignored.
        let lp = load_plan_with_array_inputs::<f64, _>(&plan_dir, &DataOptions::default(), ["M.a"])
            .unwrap();
        let after_rejection = dir.path().join("after_rejection.json");
        let input = format!(
            "{}\n{}\n",
            json!({"values": {"M.a": [3, 5], "M.b": [7, 9]}}),
            json!({"json": after_rejection}),
        );
        let mut reply = Vec::new();
        serve_runs(
            lp,
            1,
            None,
            (false, NodeRounds::default()),
            None,
            input.as_bytes(),
            (&mut reply, std::io::sink()),
        );
        let reply = String::from_utf8(reply).unwrap();
        let mut lines = reply.lines();
        let response: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert_eq!(response["ok"], false, "{response}");
        let error = response["error"].as_str().unwrap();
        assert!(
            error.contains("M.b") && error.contains("--array-parameters"),
            "{error}"
        );
        let response: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert_eq!(response["ok"], true, "{response}");
        let run: Value = serde_json::from_slice(&std::fs::read(after_rejection).unwrap()).unwrap();
        assert_eq!(run["states"]["M.x"], json!([[1.0, 2.0], [2.0, 4.0]]));
        // A name no document declares is refused at load.
        let err =
            load_plan_with_array_inputs::<f64, _>(&plan_dir, &DataOptions::default(), ["M.nope"])
                .err()
                .expect("refused")
                .to_string();
        assert!(err.contains("M.nope"), "{err}");
    }

    #[test]
    fn resident_solves_use_the_requests_initial_guess() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/toy_cubic_roots/newton.golden");
        let mut lp =
            load_plan_with_array_inputs::<f64, &str>(&dir, &DataOptions::default(), []).unwrap();
        lp.run_config.schedule["warm_start"] = json!("initial");
        lp.run_config.schedule["method"]["maxiter"] = json!(1);
        // These four roots meet the initial residual test. The plan's
        // original guess of zero cannot converge in a single iteration.
        let input = json!({"values": {"Cubic.z": [
            0.6823278038280193, 1.0, 1.2134116627622296, 1.378796700129551
        ]}});
        let mut reply = Vec::new();
        serve_runs(
            lp,
            1,
            None,
            (false, NodeRounds::default()),
            None,
            input.to_string().as_bytes(),
            (&mut reply, std::io::sink()),
        );
        let response: Value = serde_json::from_slice(&reply).unwrap();
        assert_eq!(response["ok"], true, "{response}");
    }

    #[test]
    fn resident_forward_reports_recovery() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/box_scaled/recover_method.golden");
        let lp =
            load_plan_with_array_inputs::<f64, &str>(&dir, &DataOptions::default(), []).unwrap();
        assert!(lp.run_config.adjoint.is_none());
        let mut reply = Vec::new();
        let mut diagnostics = Vec::new();
        serve_runs(
            lp,
            1,
            None,
            (false, NodeRounds::default()),
            None,
            &b"{}\n"[..],
            (&mut reply, &mut diagnostics),
        );
        let response: Value = serde_json::from_slice(&reply).unwrap();
        assert_eq!(response["ok"], true, "{response}");
        let message = String::from_utf8(diagnostics).unwrap();
        assert!(
            message.contains("solve 0/root at t = 0: converged after recover [\"method\"]"),
            "{message}"
        );
    }
}
