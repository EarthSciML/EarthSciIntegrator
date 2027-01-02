//! Runs of a lifted plan (spec/plan.md §7.8): every cell has the bits of the
//! column planned and run alone with that cell's parameters.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lifted::{
    load_lifted_plan_files, load_lifted_plan_files_with_array_inputs, LiftedRun, LiftedSpec,
    StepCells,
};
use earthsci_integrator::planned::{load_plan_files, load_plan_files_with_array_inputs};
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

fn op(name: &str, args: Value) -> Value {
    json!({"op": name, "args": args})
}

fn d(x: &str) -> Value {
    json!({"op": "D", "args": [x], "wrt": "t"})
}

/// A column of three levels: a stiff loss whose rate is an observed of
/// parameters (kept), mixing along `lev`, an unknown solved at every macro
/// step, and an initial value that reads a parameter.
fn column(values: &[(&str, Value)]) -> Value {
    let read = |k: Value| op("index", json!(["q", k]));
    let below = json!({"op": "ifelse", "args": [
        op("==", json!(["k", 1])),
        read(json!("k")),
        read(op("max", json!([op("-", json!(["k", 1])), 1])))
    ]});
    let mixing = json!({
        "op": "faq", "args": ["q"], "output_idx": ["k"], "ranges": {"k": {"from": "lev"}},
        "expr": op("*", json!(["mix", op("-", json!([below, read(json!("k"))]))]))
    });
    let w = op("index", json!(["w", "k"]));
    let mut doc = json!({
        "esm": "2.6.0", "metadata": {"name": "Column"},
        "index_sets": {"lev": {"kind": "interval", "size": 3}},
        "models": {"Column": {
            "variables": {
                "T": {"type": "unknown", "shape": ["lev"], "default": 1.0},
                "q": {"type": "unknown", "shape": ["lev"], "default": 0.5},
                "w": {"type": "unknown", "shape": ["lev"], "default": 1.0},
                "rate": {"type": "parameter", "default": 2.0},
                "flux": {"type": "parameter", "default": 0.25},
                "start": {"type": "parameter", "default": 0.5},
                "profile": {"type": "parameter", "shape": ["lev"], "default": [0.1, 0.2, 0.3]},
                "mix": {"type": "parameter", "default": 0.125},
                "scaled": {"type": "unknown", "shape": ["lev"]}
            },
            "equations": [
                {"lhs": "scaled", "rhs": op("*", json!([op("exp", json!(["rate"])), "profile"]))},
                {"lhs": d("T"), "rhs": op("+", json!([
                    op("*", json!([op("-", json!(["scaled"])), "T", "T"])), "flux", "w"
                ]))},
                {"lhs": d("q"), "rhs": op("+", json!([mixing, "profile"]))},
                {"lhs": 0.0, "rhs": {
                    "op": "faq", "args": ["w"], "output_idx": ["k"], "ranges": {"k": {"from": "lev"}},
                    "expr": op("-", json!([op("*", json!([w, w, w])), op("+", json!(["rate", "flux"]))]))
                }},
                {"lhs": {"op": "ic", "args": ["q"]}, "rhs": op("*", json!(["start", "profile"]))}
            ]
        }}
    });
    for (name, value) in values {
        doc["models"]["Column"]["variables"][*name]["default"] = value.clone();
    }
    doc
}

const X: usize = 3;
const Y: usize = 2;

/// The value a surface supplies at the cell `(x, y)`: `flux` spans four
/// orders of magnitude, so the cells' adaptive steps differ.
fn flux(x: usize, y: usize) -> f64 {
    0.01 * 7.0f64.powi((x + X * y) as i32)
}

fn profile(x: usize, y: usize, k: usize) -> f64 {
    0.1 + 0.07 * x as f64 + 0.3 * y as f64 + 0.01 * (k * k) as f64
}

fn start(x: usize) -> f64 {
    0.4 + 0.1 * x as f64
}

const RATE: f64 = 1.75;

/// The column lifted over `x` and `y`, a surface supplying `flux` and
/// `profile` per cell, `start` per cell and `rate` once.
fn host() -> Value {
    let grid = |f: &dyn Fn(usize, usize) -> Value| -> Value {
        (0..X)
            .map(|x| (0..Y).map(|y| f(x, y)).collect::<Value>())
            .collect()
    };
    let levels = |x, y| (0..3).map(|k| json!(profile(x, y, k))).collect::<Value>();
    let map = |from: &str, to: &str| json!({"type": "variable_map", "from": from, "to": to, "transform": "param_to_var"});
    json!({
        "esm": "2.6.0", "metadata": {"name": "Host"},
        "index_sets": {
            "lev": {"kind": "interval", "size": 3},
            "x": {"kind": "interval", "size": X}, "y": {"kind": "interval", "size": Y}
        },
        "models": {
            "Column": {"ref": "./column.esm", "model": "Column", "lift_over": ["x", "y"]},
            "Surface": {
                "variables": {
                    "flux": {"type": "parameter", "shape": ["x", "y"], "default": grid(&|x, y| json!(flux(x, y)))},
                    "half": {"type": "parameter", "shape": ["x", "y", "lev"], "default": grid(&levels)},
                    "start": {"type": "parameter", "shape": ["x", "y"], "default": grid(&|x, _| json!(start(x)))},
                    "rate": {"type": "parameter", "default": RATE}
                },
                "equations": []
            }
        },
        "coupling": [
            map("Surface.flux", "Column.flux"), map("Surface.half", "Column.profile"),
            map("Surface.start", "Column.start"), map("Surface.rate", "Column.rate")
        ]
    })
}

fn run_config(lifted: bool) -> Value {
    let mut rc = json!({
        "esm_integrator": "0.1.0", "model": "host.esm",
        "time": {"start": 0, "duration": 1},
        "axes": {"vertical": "lev"},
        "operators": {
            "chem": {"select": {"variables": "Column.T"}},
            "mixing": {"select": {"variables": "Column.q"}},
            "balance": {"select": {"variables": "Column.w"}}
        },
        "schedule": {"sequence": [
            {"solve": "balance", "unknowns": ["Column.w"], "method": {"newton": {}, "converged": {"residual": 1e-12}, "maxiter": 50}},
            {"leaf": "chem", "alg": "Rodas4", "control": {"dt0": 0.01, "abstol": 1e-8, "reltol": 1e-8}},
            {"leaf": "mixing", "alg": "SSPRK33", "dt": 0.05}
        ]},
        "step": {"dt": 0.25}
    });
    if lifted {
        rc["esm_integrator"] = json!("0.2.0");
        rc["lifts"] = json!("recorded");
    }
    rc
}

fn planned(case: &str, column: &Value, host: &Value, rc: &Value) -> BTreeMap<String, Vec<u8>> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("lifted-runtime")
        .join(case);
    std::fs::create_dir_all(&dir).unwrap();
    for (name, v) in [("column.esm", column), ("host.esm", host), ("run.json", rc)] {
        std::fs::write(dir.join(name), serde_json::to_vec(v).unwrap()).unwrap();
    }
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .unwrap_or_else(|e| panic!("{case}: {e}"))
        .files()
        .unwrap()
}

fn lifted_files(case: &str) -> BTreeMap<String, Vec<u8>> {
    planned(case, &column(&[]), &host(), &run_config(true))
}

const SAVE: [f64; 2] = [0.5, 1.0];

#[test]
fn every_cell_has_the_bits_of_the_column_alone() {
    let plan =
        load_lifted_plan_files::<f64>(&lifted_files("run"), &DataOptions::default()).unwrap();
    let mut spec = LiftedSpec::new(plan, Some(&SAVE)).unwrap();
    assert_eq!(spec.cells(), X * Y);
    let run = spec.forward().unwrap();
    // However many cells go through the schedule together.
    let bits = |run: &LiftedRun<f64>| -> Vec<Vec<u64>> {
        let bits = |u: &Vec<f64>| u.iter().map(|x| x.to_bits()).collect();
        run.outputs.iter().map(|(_, u)| bits(u)).collect()
    };
    for chunk in [1, 2, 4, X * Y, 100] {
        spec.set_chunk(chunk);
        let other = spec.forward().unwrap();
        assert_eq!(bits(&other), bits(&run), "{chunk} cells at a time");
        assert_eq!(other.accepted, run.accepted);
    }
    let times: Vec<f64> = run.outputs.iter().map(|(t, _)| *t).collect();
    assert_eq!(times, [0.0, 0.5, 1.0]);

    let mut accepted = Vec::new();
    for (c, (x, y)) in (0..Y).flat_map(|y| (0..X).map(move |x| (x, y))).enumerate() {
        let levels: Vec<f64> = (0..3).map(|k| profile(x, y, k)).collect();
        let mut alone = host();
        let column = column(&[
            ("flux", json!(flux(x, y))),
            ("profile", json!(levels)),
            ("start", json!(start(x))),
            ("rate", json!(RATE)),
        ]);
        let models = alone["models"].as_object_mut().unwrap();
        models.remove("Surface");
        models["Column"]
            .as_object_mut()
            .unwrap()
            .remove("lift_over");
        alone["coupling"] = json!([]);
        let files = planned(&format!("alone-{c}"), &column, &alone, &run_config(false));
        let lp = load_plan_files::<f64>(&files).unwrap();
        let one = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, Some(&SAVE)).unwrap();
        let want = one.forward(&one.u0(), &one.problem.p).unwrap();
        assert_eq!(want.outputs.len(), run.outputs.len());
        for ((t, whole), (_, u)) in run.outputs.iter().zip(&want.outputs) {
            for (name, (start, ext)) in &one.problem.extents {
                let n: usize = ext.iter().product();
                let (at, extents) = spec.field(name).unwrap();
                assert_eq!(extents, [&[X, Y], ext.as_slice()].concat());
                let field = &whole[at];
                for e in 0..n {
                    assert_eq!(
                        field[e * X * Y + c].to_bits(),
                        u[start + e].to_bits(),
                        "{name}[{e}] at x = {x}, y = {y}, t = {t}"
                    );
                }
            }
        }
        accepted.push(want.accepted);
    }
    // The cells took steps of their own.
    assert_eq!(run.accepted, accepted.iter().sum::<u64>());
    assert!(accepted.iter().any(|a| *a != accepted[0]), "{accepted:?}");
}

/// The store of kept values has room for the cells that go through the
/// schedule together, so none evicts another's: with chunks of two cells or
/// more it holds the sets of all six here, and each is computed once in a
/// run. (With one cell at a time it holds four sets, and the next macro step
/// computes them again.)
#[test]
fn cells_of_a_chunk_do_not_evict_each_others_kept_values() {
    let files = lifted_files("kept");
    for chunk in [X * Y, 2] {
        let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
        let timeline = plan.cell.timeline.clone();
        let mut spec = LiftedSpec::new(plan, None).unwrap();
        spec.set_chunk(chunk);
        let before = timeline.kept_evaluations().unwrap();
        spec.forward().unwrap();
        let made = timeline.kept_evaluations().unwrap() - before;
        assert_eq!(made, X * Y, "{chunk} cells at a time");
    }
}

/// A caller's values for one cell change that cell only, and every cell has
/// the bits of the column alone started from the same values.
#[test]
fn a_cell_starts_from_the_values_set_for_it() {
    let options = DataOptions::default();
    let names = ["Column.profile".to_string()];
    let files = lifted_files("set");
    let load =
        || load_lifted_plan_files_with_array_inputs::<f64>(&files, &options, &names).unwrap();
    let plain = LiftedSpec::new(load(), Some(&SAVE)).unwrap();
    let plain = plain.forward().unwrap();
    let mut spec = LiftedSpec::new(load(), Some(&SAVE)).unwrap();
    // Every cell in one chunk, against one cell at a time.
    spec.set_chunk(X * Y);
    let values = json!({
        "Column.T": [1.5, 0.75, 1.25], "Column.flux": 0.375, "Column.mix": 0.25,
        "Column.start": 0.8, "Column.profile": [0.3, 0.1, 0.2]
    });
    let set = |spec: &mut LiftedSpec<f64>, v: Value| spec.set(4, v.as_object().unwrap());
    set(&mut spec, json!({"Column.mix": 7.0})).unwrap();
    set(&mut spec, values).unwrap();
    let run = spec.forward().unwrap();

    let mut one = host();
    let mut alone = column(&[
        ("T", json!([1.5, 0.75, 1.25])),
        ("flux", json!(0.375)),
        ("mix", json!(0.25)),
        ("start", json!(0.8)),
        ("profile", json!([0.3, 0.1, 0.2])),
        ("rate", json!(RATE)),
    ]);
    alone["metadata"]["name"] = json!("Alone");
    let models = one["models"].as_object_mut().unwrap();
    models.remove("Surface");
    models["Column"]
        .as_object_mut()
        .unwrap()
        .remove("lift_over");
    one["coupling"] = json!([]);
    let lp = load_plan_files::<f64>(&planned("set-alone", &alone, &one, &run_config(false)));
    let lp = lp.unwrap();
    let one = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, Some(&SAVE)).unwrap();
    let want = one.forward(&one.u0(), &one.problem.p).unwrap();
    let cells = X * Y;
    for (((_, whole), (_, before)), (_, u)) in
        run.outputs.iter().zip(&plain.outputs).zip(&want.outputs)
    {
        for (i, x) in whole.iter().enumerate() {
            let alone = if i % cells == 4 {
                u[i / cells]
            } else {
                before[i]
            };
            assert_eq!(x.to_bits(), alone.to_bits(), "element {i}");
        }
    }

    for (values, message) in [
        (json!({"Column.nothing": 1.0}), "Column.nothing"),
        (json!({"Column.T": [1.0]}), "1 values for 3 elements"),
        (json!({"Column.rate": "fast"}), "Column.rate"),
    ] {
        let e = set(&mut spec, values).unwrap_err().to_string();
        assert!(e.contains(message) && e.contains("x = 2, y = 2"), "{e}");
    }
    let e = spec.set_all(&json!([{}])).unwrap_err().to_string();
    assert!(e.contains("the lift has 6"), "{e}");
}

/// The inputs of cell `c` at step `k`: the array `profile`, then `flux`.
fn forcing(k: usize, c: usize) -> [f64; 4] {
    let a = |i: usize| 0.2 + 0.01 * ((7 * k + 3 * c + i) % 11) as f64;
    [a(0), a(1), a(2), 0.05 * (1 + (k + c) % 5) as f64]
}

#[test]
fn empty_first_cell_does_not_hide_later_forcing() {
    let plan = load_lifted_plan_files::<f64>(&lifted_files("empty_steps"), &DataOptions::default())
        .unwrap();
    let spec = LiftedSpec::new(plan, None).unwrap();
    let mut steps = json!(vec![vec![json!({}); spec.cells()]; spec.steps()]);
    assert!(spec.step_values(&steps).is_ok());
    steps[1][1] = json!({"Column.flux": 1});
    assert!(spec.forward_steps(&steps).is_err());
}

/// Inputs given before every macro step reach the cells they are for, whatever
/// the chunk: a cell has the bits of the column alone, stepped by hand with the
/// same parameters.
#[test]
fn a_cell_takes_the_inputs_of_each_step() {
    const STEPS: usize = 300;
    let names = ["Column.profile".to_string()];
    let long = |lifted: bool| {
        let mut rc = run_config(lifted);
        rc["time"]["duration"] = json!(0.25 * STEPS as f64);
        rc
    };
    let end = [0.25 * STEPS as f64];
    let files = planned("inputs", &column(&[]), &host(), &long(true));
    let options = DataOptions::default();
    let plan = load_lifted_plan_files_with_array_inputs::<f64>(&files, &options, &names).unwrap();
    let mut spec = LiftedSpec::new(plan, Some(&end)).unwrap();
    let fed = ["Column.profile".to_string(), "Column.flux".to_string()];
    let inputs = spec.step_inputs(&fed).unwrap();
    assert_eq!((inputs.width(), inputs.lens().collect()), (4, vec![3, 1]));
    let mut runs = Vec::new();
    for chunk in [None, Some(1), Some(4), Some(X * Y)] {
        if let Some(size) = chunk {
            spec.set_chunk(size);
        }
        let mut next = (0, 0);
        let run = spec.forward_with(&inputs, |at: &StepCells, rows| {
            if chunk.is_none() {
                assert_eq!(at.cells.len(), 1);
            }
            // The chunks of a step one after another, then the next step.
            assert_eq!((at.step, at.cells.start), next);
            assert_eq!(at.t, 0.25 * at.step as f64);
            next = match at.cells.end {
                n if n == X * Y => (at.step + 1, 0),
                n => (at.step, n),
            };
            assert_eq!(rows.len(), 4 * at.cells.len());
            for (c, row) in at.cells.clone().zip(rows.as_chunks_mut::<4>().0) {
                row.copy_from_slice(&forcing(at.step, c));
            }
            Ok(())
        });
        runs.push(run.unwrap().outputs.pop().unwrap().1);
        assert_eq!(next, (STEPS, 0));
    }

    for (c, x, y) in [(1, 1, 0), (5, 2, 1)] {
        let mut alone = host();
        let levels: Vec<f64> = (0..3).map(|k| profile(x, y, k)).collect();
        let column = column(&[
            ("flux", json!(flux(x, y))),
            ("profile", json!(levels)),
            ("start", json!(start(x))),
            ("rate", json!(RATE)),
        ]);
        let models = alone["models"].as_object_mut().unwrap();
        models.remove("Surface");
        let lifted = models["Column"].as_object_mut().unwrap();
        lifted.remove("lift_over");
        alone["coupling"] = json!([]);
        let files = planned(&format!("inputs-{c}"), &column, &alone, &long(false));
        let lp = load_plan_files_with_array_inputs::<f64, _>(&files, &names).unwrap();
        let one = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let names = &one.problem.param_names;
        let flux = names.iter().position(|n| n == "Column.flux").unwrap();
        let (mut u, mut p) = (one.u0(), one.problem.p.clone());
        let mut leaves = one.schedule.initial_persist();
        let mut every = Default::default();
        for k in 0..STEPS {
            let f = forcing(k, c);
            lp.timeline
                .set_array_parameter("Column.profile", &f[..3])
                .unwrap();
            p[flux] = f[3];
            let (a, b) = (0.25 * k as f64, 0.25 * (k + 1) as f64);
            one.macro_step(
                k,
                &mut u,
                &mut leaves,
                &p,
                a,
                b,
                b - a,
                None,
                None,
                &mut every,
            )
            .unwrap();
        }
        for run in &runs {
            let cell: Vec<u64> = run[c..]
                .iter()
                .step_by(X * Y)
                .map(|x| x.to_bits())
                .collect();
            assert_eq!(cell, u.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
    }

    for (names, message) in [
        (
            vec!["Column.nothing"],
            "no scalar parameter or array parameter",
        ),
        (vec!["Column.T"], "no scalar parameter or array parameter"),
        (vec!["Column.flux", "Column.flux"], "named twice"),
    ] {
        let names: Vec<String> = names.into_iter().map(String::from).collect();
        let e = spec.step_inputs(&names).unwrap_err().to_string();
        assert!(e.contains(message), "{e}");
    }
    // The same values as a request gives them.
    let of = |k: usize, c: usize| {
        let f = forcing(k, c);
        json!({"Column.profile": f[..3], "Column.flux": f[3]})
    };
    let cells = |k: usize| (0..X * Y).map(|c| of(k, c)).collect::<Value>();
    let mut steps: Value = (0..STEPS).map(cells).collect();
    let run = spec.forward_steps(&steps).unwrap().outputs.pop().unwrap();
    assert!(run
        .1
        .iter()
        .zip(&runs[0])
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    steps[1][2] = json!({"Column.flux": 1.0, "Column.mix": 1.0});
    let e = spec.forward_steps(&steps).unwrap_err().to_string();
    assert!(e.contains("cell 2: Column.profile"), "{e}");
    let e = spec.forward_steps(&json!([[{}]])).unwrap_err().to_string();
    assert!(e.contains("inputs for 1 steps, and the run has 300"), "{e}");

    let failed = spec.forward_with(&inputs, |at, _| match at.step {
        2 => Err("no such record".into()),
        _ => Ok(()),
    });
    let e = failed.unwrap_err().to_string();
    assert!(e.contains("t = 0.5: no such record"), "{e}");
}

/// A NetCDF file (the classic format with 64-bit offsets) of `f64` variables:
/// each with its name, its dimensions as places in `dims`, and its values.
#[cfg(feature = "esio")]
fn netcdf(dims: &[(&str, usize)], vars: &[(&str, &[usize], Vec<f64>)]) -> Vec<u8> {
    let word = |out: &mut Vec<u8>, n: usize| out.extend((n as u32).to_be_bytes());
    let name = |out: &mut Vec<u8>, s: &str| {
        word(out, s.len());
        out.extend(s.as_bytes());
        out.resize(out.len().next_multiple_of(4), 0);
    };
    let header = |begins: &[usize]| {
        let mut out = b"CDF\x02\0\0\0\0".to_vec();
        word(&mut out, 10);
        word(&mut out, dims.len());
        for (d, n) in dims {
            name(&mut out, d);
            word(&mut out, *n);
        }
        (0..2).for_each(|_| word(&mut out, 0));
        word(&mut out, 11);
        word(&mut out, vars.len());
        for ((v, on, values), begin) in vars.iter().zip(begins) {
            name(&mut out, v);
            word(&mut out, on.len());
            on.iter().for_each(|d| word(&mut out, *d));
            (0..2).for_each(|_| word(&mut out, 0));
            word(&mut out, 6);
            word(&mut out, 8 * values.len());
            out.extend((*begin as u64).to_be_bytes());
        }
        out
    };
    let mut at = header(&vec![0; vars.len()]).len();
    let mut begins = Vec::new();
    for (_, on, values) in vars {
        assert_eq!(
            values.len(),
            on.iter().map(|d| dims[*d].1).product::<usize>()
        );
        begins.push(at);
        at += 8 * values.len();
    }
    let mut out = header(&begins);
    for (_, _, values) in vars {
        out.extend(values.iter().flat_map(|x| x.to_be_bytes()));
    }
    out
}

/// A file supplies what `set` and `forward_with` are given by hand: the start
/// of every cell, and its parameters at each step, from the record named.
#[cfg(feature = "esio")]
#[test]
fn a_file_supplies_the_cells() {
    use earthsci_integrator::cell_file::{self, CellFile, Start};
    const RECORDS: usize = 7;
    let names = ["Column.profile".to_string()];
    let files = lifted_files("cell-file");
    let options = DataOptions::default();
    let load = || {
        let plan = load_lifted_plan_files_with_array_inputs::<f64>(&files, &options, &names);
        LiftedSpec::new(plan.unwrap(), Some(&SAVE)).unwrap()
    };
    let mut spec = load();
    let begin = |k: usize, c: usize, l: usize| 0.5 + 0.1 * ((k + 2 * c + l) % 7) as f64;
    let cells = X * Y;
    let all = |f: &dyn Fn(usize, usize, usize) -> f64| -> Vec<f64> {
        let each = |k| (0..cells).flat_map(move |c| (0..3).map(move |l| (k, c, l)));
        (0..RECORDS)
            .flat_map(each)
            .map(|(k, c, l)| f(k, c, l))
            .collect()
    };
    // The record, `y`, `x`, then the levels; `flux` is the same everywhere.
    let dims = [
        ("step", RECORDS),
        ("south_north", Y),
        ("west_east", X),
        ("lev", 3),
        ("other", 4),
    ];
    let flux: Vec<f64> = (0..RECORDS).map(|k| forcing(k, 0)[3]).collect();
    let mix: Vec<f64> = (0..cells).map(|c| 0.1 + 0.02 * c as f64).collect();
    let file = netcdf(
        &dims,
        &[
            ("Column.T", &[0, 1, 2, 3], all(&begin)),
            ("Column.mix", &[1, 2], mix.clone()),
            (
                "Column.profile",
                &[0, 1, 2, 3],
                all(&|k, c, l| forcing(k, c)[l]),
            ),
            ("Column.flux", &[0], flux),
            ("Column.rate", &[0, 2, 1], vec![1.0; RECORDS * cells]),
            ("Column.start", &[0, 1, 2], vec![f64::NAN; RECORDS * cells]),
        ],
    );
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("lifted-runtime/cells.nc");
    std::fs::write(&path, file).unwrap();
    let names = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    let axes = names(&["west_east", "south_north"]);
    let fed = names(&["Column.profile", "Column.flux"]);

    let first = 2;
    let mut by_hand = load();
    for (c, mix) in mix.iter().enumerate() {
        let levels: Vec<f64> = (0..3).map(|l| begin(first, c, l)).collect();
        let values = json!({"Column.T": levels, "Column.mix": mix});
        by_hand.set(c, values.as_object().unwrap()).unwrap();
    }
    let inputs = by_hand.step_inputs(&fed).unwrap();
    let want = by_hand.forward_with(&inputs, |at, rows| {
        for (c, row) in at.cells.clone().zip(rows.as_chunks_mut::<4>().0) {
            row.copy_from_slice(&forcing(first + at.step, c));
            row[3] = forcing(first + at.step, 0)[3];
        }
        Ok(())
    });
    let want = want.unwrap().outputs;

    let open = |spec: &LiftedSpec<f64>, axes: &[String]| CellFile::open(&path, "step", axes, spec);
    let file = open(&spec, &axes).unwrap();
    assert_eq!(file.records(), RECORDS);
    let part = |name: &str| Start {
        file: file.clone(),
        names: vec![name.to_string()],
        record: first,
    };
    cell_file::start(&mut spec, &[part("Column.T"), part("Column.mix")]).unwrap();
    // Chunks that end inside a row of the file, and that span several.
    for chunk in [1, 2, 4, cells] {
        spec.set_chunk(chunk);
        let mut steps = file.clone().steps(&spec, &fed, first).unwrap();
        let inputs = steps.inputs().clone();
        let run = spec.forward_with(&inputs, |at, rows| steps.fill(at, rows));
        for ((_, a), (_, b)) in run.unwrap().outputs.iter().zip(&want) {
            assert!(
                a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{chunk}"
            );
        }
    }

    // A steps-only request after a non-streaming run starts from the plan.
    cell_file::start(&mut spec, &[]).unwrap();
    let forced = |s: &LiftedSpec<f64>| {
        let mut steps = file.clone().steps(s, &fed, first).unwrap();
        s.forward_with(&inputs, |at, rows| steps.fill(at, rows))
            .unwrap()
            .outputs
    };
    assert_eq!(forced(&spec), forced(&load()));
    assert_ne!(forced(&spec), want);
    assert!(file.clone().steps(&spec, &fed, usize::MAX).is_err());

    // A run that hands its outputs over as they are made, cell by cell.
    let mut last = load();
    let part = |name: &str| Start {
        file: file.clone(),
        names: vec![name.to_string()],
        record: first,
    };
    cell_file::start(&mut last, &[part("Column.T"), part("Column.mix")]).unwrap();
    last.set_chunk(4);
    let mut steps = file.clone().steps(&last, &fed, first).unwrap();
    let inputs = steps.inputs().clone();
    let mut seen = 0;
    let states = last.cell_states();
    let whole = last.states_json(&want);
    let save = |t: f64, c: usize, u: &[f64]| {
        // As JSON, a cell's states are its elements of the whole field's.
        let line = states.json(t, c, u);
        let i = want.iter().position(|(at, _)| *at == t).unwrap();
        for (name, own) in line["states"].as_object().unwrap() {
            let field = whole["states"][name][i].as_array().unwrap();
            let own = own.as_array().unwrap();
            assert_eq!(own.len() * cells, field.len(), "{name}");
            assert!(own.iter().eq(field[c..].iter().step_by(cells)), "{name}");
        }
        assert_eq!(line["cell"], serde_json::json!([c % 3 + 1, c / 3 + 1]));
        let (_, whole) = want.iter().find(|(at, _)| *at == t).unwrap();
        let cell = whole[c..].iter().step_by(cells);
        assert!(
            cell.zip(u).all(|(a, b)| a.to_bits() == b.to_bits()),
            "cell {c} at {t}"
        );
        seen += 1;
        Ok(())
    };
    let run = last.run_with(&inputs, |at, rows| steps.fill(at, rows), save);
    assert!(run.unwrap().outputs.is_empty());
    assert_eq!(seen, want.len() * cells);
    // The start was handed over: the next run is the plan's own.
    let same = |a: LiftedRun<f64>, b: LiftedRun<f64>| a.outputs == b.outputs;
    assert!(same(last.forward().unwrap(), load().forward().unwrap()));

    let refused = |e: Option<earthsci_integrator::Error>, message: &str| {
        let e = e.expect(message).to_string();
        assert!(e.contains(message), "{e}");
    };
    refused(
        open(&spec, &names(&["south_north", "west_east"])).err(),
        "has 2 elements",
    );
    refused(open(&spec, &names(&["west_east"])).err(), "2 lift axes");
    refused(open(&spec, &names(&["x", "y"])).err(), "no dimension x");
    refused(file.clone().steps(&spec, &fed, 4).err(), "it has 7 records");
    let twice = cell_file::start(&mut spec, &[part("Column.T"), part("Column.T")]);
    refused(twice.err(), "given by two files");
    let run = |name: &str| {
        let mut steps = file.clone().steps(&spec, &names(&[name]), 0).unwrap();
        let inputs = steps.inputs().clone();
        spec.forward_with(&inputs, |at, rows| steps.fill(at, rows))
            .err()
    };
    refused(run("Column.rate"), "belongs in the order");
    refused(run("Column.start"), "missing value");
}

/// A lifted plan is not run as one column, and an ordinary one has no lift.
#[test]
fn each_loader_refuses_the_other_plans() {
    let files = lifted_files("refused");
    let e = load_plan_files::<f64>(&files).err().unwrap().to_string();
    assert!(e.contains("one cell of a lifted component"), "{e}");
    let mut one = host();
    one["models"]["Column"]
        .as_object_mut()
        .unwrap()
        .remove("lift_over");
    one["models"].as_object_mut().unwrap().remove("Surface");
    one["coupling"] = json!([]);
    let plain = planned("plain", &column(&[]), &one, &run_config(false));
    let options = DataOptions::default();
    let e = load_lifted_plan_files::<f64>(&plain, &options)
        .err()
        .unwrap();
    assert!(e.to_string().contains("no entry lifts"), "{e}");

    // An entry of a form this runtime does not know is refused, not passed over.
    let edited = |edit: &dyn Fn(&mut Value)| {
        let mut plan: Value = serde_json::from_slice(&files["plan.json"]).unwrap();
        edit(&mut plan["lifts"][0]);
        let mut files = files.clone();
        files.insert("plan.json".into(), serde_json::to_vec(&plan).unwrap());
        let e = load_lifted_plan_files::<f64>(&files, &options).err();
        e.unwrap().to_string()
    };
    let e = edited(&|l| l["inputs"]["evaluated"] = json!("step"));
    assert!(e.contains("\"step\""), "{e}");
    let e = edited(&|l| l["order"] = json!("any"));
    assert!(e.contains("order"), "{e}");
    let e = edited(&|l| l["axes"][0]["size"] = json!(4));
    assert!(e.contains("lift axes"), "{e}");
}

/// A name given as an array parameter that no document declares as one, a
/// state's too, is refused as it is for an ordinary plan.
#[test]
fn a_name_that_is_no_array_parameter_is_refused() {
    let files = lifted_files("names");
    let load = |names: &[&str]| {
        let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        load_lifted_plan_files_with_array_inputs::<f64>(&files, &DataOptions::default(), &names)
    };
    assert!(load(&["Column.profile"]).is_ok());
    let e = load(&["Column.profile", "Column.T", "Column.none"]);
    let e = e.err().unwrap().to_string();
    assert!(
        e.contains("array parameters Column.T, Column.none are named"),
        "{e}"
    );
}

/// A solve reads the array its scale names when the plan is loaded, so it
/// cannot be one value per cell.
#[test]
fn a_scale_supplied_per_cell_is_refused() {
    let mut rc = run_config(true);
    rc["schedule"]["sequence"][0]["method"]["scale"] = json!({"Column.w": "Column.profile"});
    let files = planned("scale", &column(&[]), &host(), &rc);
    let e = load_lifted_plan_files::<f64>(&files, &DataOptions::default())
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("Column.profile") && e.contains("the scale of Column.w"),
        "{e}"
    );
}

/// An error in one cell says which.
#[test]
fn a_failure_names_its_cell() {
    let mut host = host();
    host["models"]["Surface"]["variables"]["flux"]["default"][1][1] = json!(1e300);
    let files = planned("failure", &column(&[]), &host, &run_config(true));
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let mut spec = LiftedSpec::new(plan, None).unwrap();
    for chunk in [1, X * Y] {
        spec.set_chunk(chunk);
        let e = spec.forward().unwrap_err();
        assert!(e.to_string().contains("Column at x = 2, y = 2: "), "{e}");
    }
}

#[test]
fn a_request_can_supply_missing_initial_states() {
    let mut column = column(&[]);
    column["models"]["Column"]["variables"]["T"]
        .as_object_mut()
        .unwrap()
        .remove("default");
    let files = planned("missing", &column, &host(), &run_config(true));
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let mut spec = LiftedSpec::new(plan, None).unwrap();
    let e = spec.forward().unwrap_err();
    assert!(
        e.to_string().contains("no starting value for Column.T"),
        "{e}"
    );
    spec.set_all(&Value::Array(vec![json!({"Column.T": [1,2,3]}); X * Y]))
        .unwrap();
    spec.forward().unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
#[path = "common/counting.rs"]
mod counting;

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn lifted_states_allocate_only_the_same_descriptors_as_plain_states() {
    use counting::BYTES;
    use earthsci_integrator::serve::States;

    let files = lifted_files("state_blocks");
    let plan = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let spec = LiftedSpec::new(plan, None).unwrap();
    let run = spec.forward().unwrap();
    let dofs = ["Column.T", "Column.q", "Column.w"]
        .into_iter()
        .map(|v| (v.to_string(), spec.field(v).unwrap().0.collect()))
        .collect();
    let before = BYTES.get();
    let plain = States::of(&dofs, &run.outputs);
    let middle = BYTES.get();
    let lifted = spec.run_states(&run);
    let after = BYTES.get();
    assert_eq!(lifted.json(), plain.json());
    assert_eq!(after - middle, middle - before);
}
