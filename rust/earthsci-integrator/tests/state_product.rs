//! The state product `vjp_u` (spec/plan.md §6.6): `J(u)ᵀ w` from its own
//! document where a reverse step forms no Jacobian. Each test plans a model
//! of tests/conformance/toys, compares the document's product with the
//! Jacobian's transposed one, and the gradient with that of the same plan
//! without the document (a plan written before the kind existed) and with
//! central differences of the frozen-tape map (spec/adjoint.md §7.2).
#![cfg(feature = "esio")]

use earthsci_integrator::adjoint::Gradient;
use earthsci_integrator::config::RunConfig;
use earthsci_integrator::conformance::{check_fd, Outcome};
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::load_plan_with;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn toys() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/toys")
        .canonicalize()
        .unwrap()
}

fn read(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A planned run config: where it is, and what running it needs.
struct Case {
    dir: PathBuf,
    model: PathBuf,
    adjoint: Value,
    tspan: (f64, f64),
}

type Ran = (RunSpec<f64>, ForwardRun<f64>, Gradient);

impl Case {
    /// Plans the config `rc` on `model` over `tspan` into a directory named `tag`.
    fn plan(tag: &str, model: PathBuf, mut rc: Value, tspan: (f64, f64)) -> Case {
        let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("state_product");
        std::fs::create_dir_all(&work).unwrap();
        rc["esm_integrator"] = "0.1.0".into();
        rc["model"] = model.to_str().unwrap().into();
        let file = work.join(format!("{tag}.run.json"));
        std::fs::write(&file, rc.to_string()).unwrap();
        let dir = work.join(tag);
        let _ = std::fs::remove_dir_all(&dir);
        let opts = Options {
            time: Some(json!({"start": tspan.0, "end": tspan.1})),
            ..Options::default()
        };
        plan(&file, &opts, &AstDiffBands)
            .and_then(|p| p.write(&dir))
            .unwrap_or_else(|e| panic!("{tag}: plan: {e}"));
        Case {
            dir,
            model,
            adjoint: rc["adjoint"].clone(),
            tspan,
        }
    }

    /// The operators whose plan entry has a state product.
    fn products(&self) -> Vec<String> {
        let plan = read(&self.dir.join("plan.json"));
        let ops = plan["operators"].as_object().unwrap();
        let with: Vec<String> = ops
            .iter()
            .filter(|(_, e)| e.get("vjp_u").is_some())
            .map(|(n, _)| n.clone())
            .collect();
        for n in ops.keys() {
            let file = format!("derived/{n}.vjp_u.esm");
            assert_eq!(with.contains(n), self.dir.join(&file).exists());
            assert_eq!(with.contains(n), plan["derived"].get(&file).is_some());
        }
        with
    }

    /// The plan as it was before the kind existed, beside this one.
    fn without_products(&self) -> Case {
        let dir = self.dir.with_extension("old");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("derived")).unwrap();
        for e in std::fs::read_dir(self.dir.join("derived")).unwrap() {
            let e = e.unwrap();
            if !e.file_name().to_string_lossy().ends_with(".vjp_u.esm") {
                std::fs::copy(e.path(), dir.join("derived").join(e.file_name())).unwrap();
            }
        }
        let mut plan = read(&self.dir.join("plan.json"));
        plan["derived"]
            .as_object_mut()
            .unwrap()
            .retain(|_, d| d["kind"] != "vjp_u");
        for e in plan["operators"].as_object_mut().unwrap().values_mut() {
            e.as_object_mut().unwrap().remove("vjp_u");
        }
        std::fs::write(dir.join("plan.json"), plan.to_string()).unwrap();
        Case {
            dir,
            model: self.model.clone(),
            adjoint: self.adjoint.clone(),
            tspan: self.tspan,
        }
    }

    fn spec(&self) -> Result<RunSpec<f64>, String> {
        let data = DataOptions {
            model: Some(self.model.clone()),
            cache_dir: Some(self.dir.with_file_name("esio-cache")),
            ..Default::default()
        };
        let lp = load_plan_with::<f64>(&self.dir, &data).map_err(|e| e.to_string())?;
        let plan = read(&self.dir.join("plan.json"));
        let rc = RunConfig::from_value(&json!({
            "esm_integrator": "0.1.0", "model": "model.esm",
            "schedule": plan["schedule"], "step": plan["step"], "adjoint": self.adjoint,
        }))
        .map_err(|e| e.to_string())?;
        let stops = lp.timeline.refresh_times();
        RunSpec::with_problem_and_tstops(lp.problem, &rc, self.tspan, None, stops)
            .map_err(|e| e.to_string())
    }

    fn run(&self) -> Ran {
        let spec = self.spec().unwrap();
        let p = spec.problem.p.clone();
        let run = spec.forward(&spec.u0(), &p).unwrap();
        let g = spec.gradient(&run, &p).unwrap();
        (spec, run, g)
    }
}

/// The largest difference of `a` and `b`, relative to the largest entry of
/// `b`, over the entries that either has (a gradient is NaN at a parameter
/// not in `wrt`).
fn mismatch(a: &[f64], b: &[f64]) -> f64 {
    let (a, b): (Vec<f64>, Vec<f64>) = (a.iter().zip(b))
        .filter(|(x, y)| !(x.is_nan() && y.is_nan()))
        .unzip();
    let scale = b.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    assert!(scale > 0.0 && scale.is_finite(), "{b:?}");
    let far = a.iter().zip(&b).map(|(x, y)| (x - y).abs());
    far.fold(0.0, |m: f64, x| if x > m || x.is_nan() { x } else { m }) / scale
}

/// Each document of `spec` against the Jacobian it stands for, at states
/// around the initial one and times over the run.
fn check_products(spec: &RunSpec<f64>, names: &[String], tspan: (f64, f64)) {
    let p = &spec.problem.p;
    let n = spec.u0().len();
    let draw = |i: usize, k: usize| ((i * 7919 + 104_729 * k) % 1009) as f64 / 1009.0 - 0.5;
    for op in &spec.problem.operators {
        if !names.iter().any(|x| x == op.name()) {
            continue;
        }
        for k in 0..4 {
            let t = tspan.0 + (tspan.1 - tspan.0) * k as f64 / 4.0;
            let u: Vec<f64> = (spec.u0().iter().enumerate())
                .map(|(i, x)| x * (1.0 + 0.3 * draw(i, k)) + 1e-3 * draw(i, k + 7))
                .collect();
            let w: Vec<f64> = (0..n).map(|i| draw(i, k + 13)).collect();
            // Both add into what is there.
            let (mut a, mut b) = (vec![0.25; n], vec![0.25; n]);
            op.state_product(&mut a, &u, p, t, &w);
            op.vjp_u(&mut b, &u, p, t, &w);
            assert!(op.fault().is_none(), "{:?}", op.fault());
            let m = mismatch(&a, &b);
            assert!(m < 1e-12, "{} at t = {t}: {m:e}", op.name());
        }
    }
}

/// The documents of the case are those of the operators `names`; they give
/// the Jacobian's products; and the gradient is that of the plan without
/// them, to `rtol`, and of central differences.
fn check(case: &Case, names: &[&str], rtol: f64) -> Ran {
    let tag = case.dir.file_name().unwrap().to_string_lossy().to_string();
    assert_eq!(case.products(), names, "{tag}");
    let (spec, run, g) = case.run();
    check_products(&spec, &case.products(), case.tspan);
    let (_, old_run, old) = case.without_products().run();
    assert_eq!(run.accepted, old_run.accepted);
    assert_eq!(g.functional.to_bits(), old.functional.to_bits());
    let (mu, mp) = (mismatch(&g.u0, &old.u0), mismatch(&g.p, &old.p));
    println!("{tag}: u0 {mu:.1e}, p {mp:.1e} from the gradient through the Jacobian");
    assert!(mu < rtol && mp < rtol, "{tag}: u0 {mu:e}, p {mp:e}");
    let o = check_fd(&spec, &run, &g, 1e-6, &[1e-3, 1e-4, 1e-5]);
    assert!(matches!(o, Outcome::Pass(_)), "{tag}: {o:?}");
    (spec, run, g)
}

const EXPLICIT: [&str; 10] = [
    "ForwardEuler",
    "Heun",
    "SSPRK33",
    "SSPRK43",
    "RK4",
    "Tsit5",
    "BS3",
    "SSPRK104",
    "WRF_RK3",
    // Forward Euler: at `theta` 0.
    "Theta",
];

#[test]
fn every_explicit_method_takes_the_document() {
    for alg in EXPLICIT {
        let mut rc = json!({
            "operators": {"oscillator": {"select": {"components": "Oscillator"}}},
            "schedule": {"leaf": "oscillator", "alg": alg, "dt": 0.05, "control": {"dt_scope": "global"}},
            "step": {"dt": 0.5},
            "adjoint": {"functional": {"sum": "Oscillator.y", "over": "final"}, "wrt": ["u0", "params:Oscillator.*"]},
        });
        if alg == "Theta" {
            rc["schedule"]["theta"] = 0.into();
        }
        let model = toys().join("van_der_pol_nonstiff.esm");
        let case = Case::plan(&format!("vdp_{alg}"), model, rc, (0.0, 2.0));
        check(&case, &["oscillator"], 1e-12);
    }
}

/// A subcycle's explicit leaf inside a Strang split with a Rosenbrock leaf.
#[test]
fn subcycled_and_split_leaves() {
    let leaf = json!({"leaf": "transport", "alg": "SSPRK33", "dt": "step", "control": {"dt_scope": "global"}});
    let reaction = json!({
        "leaf": "reaction", "alg": "Rodas4", "jacobian": "symbolic",
        "linsolve": {"block_lu": {"pivot": false}}, "dt": "step", "control": {"dt_scope": "global"}
    });
    let rc = json!({
        "operators": {
            "transport": {"select": {"components": "Transport"}},
            "reaction": {"select": {"components": "Reaction"}}
        },
        "schedule": {"strang": [{"subcycle": leaf, "n": 4}, reaction]},
        "step": {"dt": 0.01},
        "adjoint": {"functional": {"sum": "Reaction.A", "over": "final"}, "wrt": ["u0", "params:Reaction.*"]},
    });
    let model = toys().join("advection_reaction.esm");
    let case = Case::plan("strang", model, rc, (0.0, 0.1));
    check(&case, &["transport"], 1e-11);
}

// Keep one 15 s IMEX step on either side of the hourly forcing refresh.
const TSPAN: (f64, f64) = (82785.0, 82815.0);

/// `leaf` on reseact_mini's transport and mixing, then its chemistry.
fn mini(leaf: Value, wrt: Value) -> Value {
    let chemistry = json!({
        "leaf": "chemistry", "alg": "TRBDF2",
        "control": {"reltol": 1e-8, "abstol": 1e-12, "dt0": 0.5, "dt_scope": "global"}
    });
    json!({
        "axes": {"horizontal": ["lon", "lat"], "vertical": "lev"},
        "operators": {
            "transport": {"select": {"locality": "stencil"}},
            "mixing": {"select": {"locality": "column"}},
            "chemistry": {"select": {"locality": "pointwise"}}
        },
        "schedule": {"sequence": [leaf, chemistry]},
        "step": {"dt": 15, "hit": ["forcing_refresh"]},
        "adjoint": {"functional": {"mean": "Mini.O3", "over": "final"}, "wrt": wrt},
    })
}

/// Transport that reads hourly data, across a record time (82800 s), by an
/// explicit leaf and as the explicit part of an IMEX step of both kinds,
/// whose implicit part mixes the columns.
#[test]
fn data_and_the_explicit_part_of_an_imex_step() {
    let wrt = json!([
        "u0",
        "params:Mini.e0",
        "params:Mini.kmix",
        "params:Mini.u",
        "params:Mini.vd"
    ]);
    let split = json!({
        "leaf": ["transport", "mixing"], "alg": "SSPRK43",
        "control": {"reltol": 1e-4, "abstol": 1e-6, "dt0": 15}
    });
    let model = toys().join("reseact_mini.esm");
    let case = Case::plan("mini_split", model.clone(), mini(split, wrt.clone()), TSPAN);
    let (spec, run, g) = check(&case, &["mixing", "transport"], 1e-11);
    // The thread budget changes no bit.
    spec.set_threads(4);
    let four = spec.gradient(&run, &spec.problem.p).unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&four.u0), bits(&g.u0));
    assert_eq!(bits(&four.p), bits(&g.p));
    for solve in ["converged", "linearized"] {
        let imex = json!({
            "leaf": ["transport", "mixing"], "alg": "IMEXEuler", "dt": 15, "implicit_solve": solve,
            "imex": {"explicit": ["transport"], "implicit": ["mixing"]}
        });
        let tag = format!("mini_imex_{solve}");
        let case = Case::plan(&tag, model.clone(), mini(imex, wrt.clone()), TSPAN);
        check(&case, &["transport"], 1e-11);
    }
}

/// A step that a switching surface ends holds its mode, and so does the
/// document (spec/methods.md §16.7).
#[test]
fn a_switching_surface_shifts_the_document() {
    let mut model = read(&toys().join("switch_cross.esm"));
    let m = &mut model["models"]["M"];
    m["variables"]["x"]["default"] = 1.0.into();
    m["variables"]["a"]["default"] = 0.001.into();
    m["equations"][0]["rhs"] = json!({"op": "ifelse", "args": [
        {"op": "<", "args": ["t", 75]},
        {"op": "*", "args": [-1, "a", "x"]},
        {"op": "*", "args": [-10, "a", "x"]}
    ]});
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("state_product");
    std::fs::create_dir_all(&work).unwrap();
    let file = work.join("switch_time.esm");
    std::fs::write(&file, model.to_string()).unwrap();
    for alg in ["SSPRK43", "Tsit5"] {
        let rc = json!({
            "operators": {"m": {"select": {"components": "M"}}},
            "schedule": {"leaf": "m", "alg": alg, "control": {"reltol": 1e-10, "abstol": 1e-12, "dt0": 1}},
            "step": {"dt": 200},
            "adjoint": {"functional": {"mean": "M.x", "over": "final"}, "wrt": ["u0", "params:M.*"]},
        });
        let case = Case::plan(&format!("switch_{alg}"), file.clone(), rc, (0.0, 200.0));
        let (spec, _, g) = check(&case, &["m"], 1e-12);
        let a = spec
            .problem
            .param_names
            .iter()
            .position(|n| n == "M.a")
            .unwrap();
        // x(200) = exp(-1325 a).
        let want = -1325.0 * (-1.325f64).exp();
        assert!(
            (g.p[a] / want - 1.0).abs() < 1e-6,
            "{alg}: {} vs {want}",
            g.p[a]
        );
    }
}

/// A document the plan has and the runtime cannot use is refused, not
/// replaced by the Jacobian.
#[test]
fn an_unusable_document_is_refused() {
    let rc = json!({
        "operators": {"oscillator": {"select": {"components": "Oscillator"}}},
        "schedule": {"leaf": "oscillator", "alg": "RK4", "dt": 0.05, "control": {"dt_scope": "global"}},
        "step": {"dt": 0.5},
        "adjoint": {"functional": {"sum": "Oscillator.y", "over": "final"}, "wrt": ["u0"]},
    });
    let model = toys().join("van_der_pol_nonstiff.esm");
    let case = Case::plan("unusable", model, rc, (0.0, 2.0));
    assert_eq!(case.products(), ["oscillator"]);
    let file = case.dir.join("plan.json");
    let good = read(&file);
    // The gradient does come from the document: with its outputs exchanged it
    // is another one.
    let (_, _, right) = case.run();
    let mut swapped = good.clone();
    let io = &mut swapped["operators"]["oscillator"]["vjp_u"]["vjp"];
    let (z, y) = (io["Oscillator.z"].take(), io["Oscillator.y"].take());
    (io["Oscillator.z"], io["Oscillator.y"]) = (y, z);
    std::fs::write(&file, swapped.to_string()).unwrap();
    let (_, _, other) = case.run();
    assert!(mismatch(&other.u0, &right.u0) > 1e-3);
    let mut bad = good.clone();
    bad["operators"]["oscillator"]["vjp_u"]["vjp"]["Oscillator.y"] = "no_such_output".into();
    std::fs::write(&file, bad.to_string()).unwrap();
    let e = case.spec().err().expect("a wrong output name");
    assert!(
        e.contains("oscillator.vjp_u.esm") && e.contains("no_such_output"),
        "{e}"
    );
    let mut bad = good.clone();
    bad["operators"]["oscillator"]
        .as_object_mut()
        .unwrap()
        .remove("vjp_u");
    std::fs::write(&file, bad.to_string()).unwrap();
    let e = case.spec().err().expect("a document without its entry");
    assert!(e.contains("vjp_u"), "{e}");
    // An entry without its document.
    let mut bad = good;
    bad["derived"]
        .as_object_mut()
        .unwrap()
        .remove("derived/oscillator.vjp_u.esm");
    std::fs::write(&file, bad.to_string()).unwrap();
    let e = case.spec().err().expect("an entry without its document");
    assert!(e.contains("vjp_u"), "{e}");
}

#[test]
fn incompatible_product_blocks_are_refused() {
    let mut model = read(&toys().join("photostationary_cells.esm"));
    let photo = &mut model["models"]["Photo"];
    photo["variables"]["x"] = json!({"type": "unknown", "default": 1});
    photo["equations"].as_array_mut().unwrap().push(json!({
        "lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "x"
    }));
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("mixed.esm");
    std::fs::write(&path, model.to_string()).unwrap();
    let rc = json!({
        "operators": {"photo": {"select": {"components": "Photo"}}},
        "schedule": {"leaf": "photo", "alg": "RK4", "dt": 1},
        "step": {"dt": 1},
        "adjoint": {"functional": {"sum": "Photo.O3", "over": "final"}, "wrt": ["u0"]}
    });
    let case = Case::plan("mixed", path, rc, (0.0, 1.0));
    let file = case.dir.join("plan.json");
    let good = read(&file);
    for key in ["lam", "vjp"] {
        let mut bad = good.clone();
        let map = &mut bad["operators"]["photo"]["vjp_u"][key];
        map["Photo.O3"] = map["Photo.x"].clone();
        std::fs::write(&file, bad.to_string()).unwrap();
        let e = case.spec().err().expect("a scalar block for an array");
        assert!(e.contains("wrong length") && e.contains("Photo.O3"), "{e}");
    }
}
