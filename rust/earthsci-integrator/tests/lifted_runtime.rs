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
    for chunk in [2, 4, X * Y, 100] {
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
    for chunk in [1, 4, X * Y] {
        spec.set_chunk(chunk);
        let mut next = (0, 0);
        let run = spec.forward_with(&inputs, &mut |at: &StepCells, rows| {
            // The chunks of a step one after another, then the next step.
            assert_eq!((at.step, at.cells.start), next);
            assert_eq!(at.t, 0.25 * at.step as f64);
            next = match at.cells.end {
                n if n == X * Y => (at.step + 1, 0),
                n => (at.step, n),
            };
            assert_eq!(rows.len(), 4 * at.cells.len());
            for (c, row) in at.cells.clone().zip(rows.chunks_exact_mut(4)) {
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
    let failed = spec.forward_with(&inputs, &mut |at, _| match at.step {
        2 => Err("no such record".into()),
        _ => Ok(()),
    });
    let e = failed.unwrap_err().to_string();
    assert!(e.contains("t = 0.5: no such record"), "{e}");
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
