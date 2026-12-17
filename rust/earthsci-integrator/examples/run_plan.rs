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
//! 8, runs its groups alone), and `--pooled-lanes` also runs the groups of
//! other grouped subcycles as lanes of pooled batches (D231); none changes
//! a result.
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
//! which standard error says. A name EarthSciAST does not know is refused.
//! `--pass-summary` prints, after the load, per pass whether it is on, the
//! number of documents it ran for and its total count of changes
//! ([`LoadedPlan::passes`]), to standard error.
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
//! each request on standard output. A solve that converged only after its
//! `recover` ladder (spec/methods.md §15.7) is reported on standard error.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::{load_plan_with, load_plan_with_array_inputs, LoadedPlan};
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator::tape::TapeRecord;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let usage = "usage: run_plan [--model <path>] [--cache-dir <dir>] [--url <source>=<template>]... [--json <file>] [--history] [--threads <n>] [--compiler native|xla] [--passes <name>=on|off,...] [--pass-summary] [--lanes <n>] [--pooled-lanes] [--min-lockstep-lanes <n>] [--serve] <plan dir> <variable>...";
    let mut json_out: Option<PathBuf> = None;
    let mut data = DataOptions::default();
    let mut history = false;
    let mut threads = 1usize;
    let mut lanes: Option<usize> = None;
    let mut pooled = false;
    let mut min_lockstep: Option<usize> = None;
    let mut serve = false;
    let mut pass_summary = false;
    let mut rest = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => data.model = Some(PathBuf::from(args.next().expect(usage))),
            "--json" => json_out = Some(PathBuf::from(args.next().expect(usage))),
            "--history" => history = true,
            "--serve" => serve = true,
            "--threads" => threads = args.next().and_then(|n| n.parse().ok()).expect(usage),
            "--compiler" => {
                let name = args.next().expect(usage);
                let c =
                    earthsci_ast::Compiler::parse_named(&name).unwrap_or_else(|e| panic!("{e}"));
                data.compiler = Some(c);
            }
            "--passes" => {
                let text = args.next().expect(usage);
                data.passes = parse_passes(&text).unwrap_or_else(|e| panic!("{e}"));
            }
            "--pass-summary" => pass_summary = true,
            "--lanes" => lanes = Some(args.next().and_then(|n| n.parse().ok()).expect(usage)),
            "--pooled-lanes" => pooled = true,
            "--min-lockstep-lanes" => {
                min_lockstep = Some(args.next().and_then(|n| n.parse().ok()).expect(usage))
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
        report_passes(&lp, &data, pass_summary);
        serve_runs(
            lp,
            threads,
            lanes,
            pooled,
            min_lockstep,
            std::io::stdin().lock(),
            (std::io::stdout(), std::io::stderr()),
        );
        return;
    }
    let lp = load_plan_with::<f64>(&dir, &data).unwrap_or_else(|e| panic!("load: {e}"));
    report_passes(&lp, &data, pass_summary);
    let dofs = lp.state_dofs.clone();
    let mut spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("run spec: {e}"));
    spec.history = history;
    spec.set_threads(threads);
    if let Some(n) = lanes {
        spec.set_lanes(n);
    }
    spec.set_pooled_lanes(pooled);
    if let Some(n) = min_lockstep {
        spec.set_min_lockstep_lanes(n);
    }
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
    let (jf, jr) = earthsci_integrator::leaf::jacobian_reuse_stats();
    if jf + jr > 0 {
        println!("trial Jacobians: {jf} formed, {jr} reused");
    }
}

/// The switches of `--passes <text>`: EarthSciAST's text form, refused,
/// with the option named, where EarthSciAST refuses it (an unknown name, a
/// part that is not `name=on` or `name=off`), never ignored (D249).
fn parse_passes(text: &str) -> Result<earthsci_ast::PassSwitches, String> {
    earthsci_ast::PassSwitches::parse(text).map_err(|e| format!("--passes {text}: {e}"))
}

/// Says on standard error which pass switches the run was loaded with, and
/// that it is a measuring run when a pass that may change the last bits is
/// off its default (D249); with `summary`, the summary of the passes over
/// the plan's documents.
fn report_passes(lp: &LoadedPlan<f64>, data: &DataOptions, summary: bool) {
    let s = lp.passes.summary();
    if data.passes != earthsci_ast::PassSwitches::DEFAULT {
        eprintln!("passes {}", data.passes);
    }
    let measuring = s.measuring();
    if summary {
        // The summary says it too.
        eprint!("{s}");
    } else if !measuring.is_empty() {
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
fn serve_runs(
    lp: LoadedPlan<f64>,
    threads: usize,
    lanes: Option<usize>,
    pooled: bool,
    min_lockstep: Option<usize>,
    input: impl BufRead,
    (mut output, mut diagnostics): (impl Write, impl Write),
) {
    let dofs = lp.state_dofs.clone();
    let timeline = lp.timeline.clone();
    let initial = lp.initial.clone().expect("a plan read from its directory");
    let mut spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("run spec: {e}"));
    spec.record_recoveries = true;
    spec.set_threads(threads);
    if let Some(n) = lanes {
        spec.set_lanes(n);
    }
    spec.set_pooled_lanes(pooled);
    if let Some(n) = min_lockstep {
        spec.set_min_lockstep_lanes(n);
    }
    let (u0, p0) = (spec.u0(), spec.problem.p.clone());
    let names = spec.problem.param_names.clone();
    let mut array_defaults = serde_json::Map::new();
    let mut run = |req: &serde_json::Value| -> Result<f64, String> {
        let t = Instant::now();
        let values = req["values"].as_object().cloned().unwrap_or_default();
        // The initial state the plan with these defaults starts from, its
        // ic equations evaluated with them.
        let mut defaults = array_defaults.clone();
        defaults.extend(
            values
                .iter()
                .map(|(name, value)| (name.clone(), value.clone())),
        );
        let mut u = if defaults.is_empty() {
            u0.clone()
        } else {
            initial
                .with_defaults(&defaults)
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
            } else {
                if timeline.set_array_parameter(name, &x)? == 0 {
                    return Err(format!(
                        "{name} is no state, scalar parameter or array parameter a document reads"
                    ));
                }
                array_defaults.insert(name.clone(), value.clone());
            }
        }
        let out = spec.forward_with_initial_defaults(&u, &p).map_err(|e| {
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

    /// `--passes` passes EarthSciAST's refusal of a name it does not know
    /// on, naming the option, and takes this binding's names.
    #[test]
    fn passes_option_refuses_an_unknown_name() {
        let e = parse_passes("fusion=off").unwrap_err();
        assert!(
            e.starts_with("--passes fusion=off: ")
                && e.contains("no optimization pass is named `fusion`"),
            "{e}"
        );
        // A Julia backend pass is not this binding's.
        assert!(parse_passes("cadence_tiers=off").is_err());
        let s = parse_passes("fuse=off, narrow=off").unwrap();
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
                        "a": {"type": "parameter", "shape": ["cell"], "default": [1, 2]}
                    },
                    "equations": [
                        {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "a"},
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
        let lp = load_plan_with_array_inputs::<f64>(&plan_dir, &DataOptions::default()).unwrap();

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
            false,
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
    }

    #[test]
    fn resident_solves_use_the_requests_initial_guess() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/toy_cubic_roots/newton.golden");
        let mut lp = load_plan_with_array_inputs::<f64>(&dir, &DataOptions::default()).unwrap();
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
            false,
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
        let lp = load_plan_with_array_inputs::<f64>(&dir, &DataOptions::default()).unwrap();
        assert!(lp.run_config.adjoint.is_none());
        let mut reply = Vec::new();
        let mut diagnostics = Vec::new();
        serve_runs(
            lp,
            1,
            None,
            false,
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
