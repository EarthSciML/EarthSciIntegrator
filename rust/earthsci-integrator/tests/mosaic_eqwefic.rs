//! EqWeFiC's MOSAIC solves through the planner and runtime, opt-in: set
//! `EQWEFIC_DIR` to an EqWeFiC checkout (M4b, Q6). Without it the test
//! passes without running anything.
//!
//! Kelvin (5 cases): the `kelvin_root_*` tests of
//! `components/aerosol/mosaic/aerosol_phase_state.esm`, each test's
//! parameter overrides (all but the unknown `ah2o_a`) written as the
//! component's defaults, planned with `couplings/mosaic_kelvin_equilibrium.run.json`;
//! the root `Kelvin.aw` against the test's `ah2o_a`.
//!
//! MESA (12 cases): the `converged_*` tests of
//! `couplings/mosaic_mesa_salt_rates.esm`, their `MesaRates.<x>` overrides as
//! `Mesa.<x>` defaults of `couplings/mosaic_mesa_equilibrium.esm`
//! (`elec_s_fixed` = `elec_s` with electrolytes 1–15 zeroed, those being the
//! unknown `e_salt`), planned with `couplings/mosaic_mesa_equilibrium.run.json`;
//! `Mesa.e_salt` against `elec_s[.., .., 1:15]`.
//! Julia's counterpart is `julia/EarthSciIntegrator.jl/test/mosaic_eqwefic.jl`.
//!
//! ASTEM's Jacobian at zero nitrate and chloride (`astem_jacobian_at_zero_nitrate`,
//! Rust only): `couplings/mosaic_column.esm` at its `column_s918` state, with
//! each section's NO3, Cl and NH4 made a state (`Box.x`) and ASTEM's
//! condensation (`Rates.daer`) its tendency. In every all-liquid section
//! (`Ps.state` 2) that holds no nitrate and no chloride, the planned symbolic
//! Jacobian's d(daer_HNO3)/d(NO3) and d(daer_HCl)/d(Cl) must be negative: the
//! Henry's-law back-pressure a linearized step needs. EqWeFiC's
//! `Column.aer_c` once read those ions as `max(0, aer_t)`, whose derivative
//! at 0 is 0 (EarthSciASTDiff takes the first argument's derivative at a
//! tie), and the linearized ASTEM step then dissolved HNO3 and HCl without
//! limit.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn read(p: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
        .unwrap()
}

fn copy_dir(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for e in std::fs::read_dir(src).unwrap() {
        let e = e.unwrap();
        let to = dst.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &to);
        } else {
            std::fs::copy(e.path(), to).unwrap();
        }
    }
}

fn flat(v: &Value, out: &mut Vec<f64>) {
    match v {
        Value::Array(a) => a.iter().for_each(|x| flat(x, out)),
        x => out.push(x.as_f64().unwrap()),
    }
}

/// A case directory with EqWeFiC's `components/` and `couplings/`, the
/// document at `rel` replaced by `doc`.
fn case_dir(src: &Path, kind: &str, id: &str, rel: &str, doc: &Value) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("mosaic_eqwefic")
        .join(kind)
        .join(id);
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["components", "couplings", "lib"] {
        if src.join(d).is_dir() {
            copy_dir(&src.join(d), &dir.join(d));
        }
    }
    std::fs::write(dir.join(rel), doc.to_string()).unwrap();
    dir
}

/// Plans `run_config`, runs it, and returns `var` at the end.
fn solve(run_config: &Path, var: &str) -> Result<Vec<f64>, String> {
    let out = run_config.parent().unwrap().parent().unwrap().join("plan");
    let _ = std::fs::remove_dir_all(&out);
    plan(run_config, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .map_err(|e| format!("plan: {e}"))?;
    let lp = load_plan::<f64>(&out).map_err(|e| format!("load: {e}"))?;
    let dofs = lp.state_dofs.clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .map_err(|e| format!("run spec: {e}"))?;
    let run = spec
        .forward(&spec.u0(), &spec.problem.p)
        .map_err(|e| format!("forward: {e}"))?;
    let u = &run.outputs.last().unwrap().1;
    Ok(dofs[var].iter().map(|&j| u[j]).collect())
}

#[test]
fn mosaic_eqwefic() {
    let Ok(src) = std::env::var("EQWEFIC_DIR") else {
        eprintln!("EQWEFIC_DIR is not set: the MOSAIC cases are skipped");
        return;
    };
    let src = PathBuf::from(src);
    let mut failures = Vec::new();
    let mut ran = 0;

    // Kelvin.
    let rel = "components/aerosol/mosaic/aerosol_phase_state.esm";
    let ps = read(&src.join(rel));
    for t in ps["models"]["MosaicAerosolPhaseState"]["tests"]
        .as_array()
        .unwrap()
    {
        let id = t["id"].as_str().unwrap();
        if !id.starts_with("kelvin_root") {
            continue;
        }
        let mut doc = ps.clone();
        let ov = t["parameter_overrides"].as_object().unwrap();
        for (k, v) in ov {
            if k != "ah2o_a" {
                doc["models"]["MosaicAerosolPhaseState"]["variables"][k]["default"] = v.clone();
            }
        }
        let dir = case_dir(&src, "kelvin", id, rel, &doc);
        let mut want = Vec::new();
        flat(&ov["ah2o_a"], &mut want);
        ran += 1;
        match solve(
            &dir.join("couplings/mosaic_kelvin_equilibrium.run.json"),
            "Kelvin.aw",
        ) {
            Ok(z) => {
                let err = z
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                if err > 1e-10 {
                    failures.push(format!("kelvin {id}: error {err:e}"));
                }
            }
            Err(e) => failures.push(format!("kelvin {id}: {e}")),
        }
    }

    // MESA.
    let rates = read(&src.join("couplings/mosaic_mesa_salt_rates.esm"));
    let rel = "couplings/mosaic_mesa_equilibrium.esm";
    let eq = read(&src.join(rel));
    for t in rates["models"]["MesaRates"]["tests"].as_array().unwrap() {
        let id = t["id"].as_str().unwrap();
        if !id.starts_with("converged") {
            continue;
        }
        let mut doc = eq.clone();
        let mut want = Vec::new();
        for (k, v) in t["parameter_overrides"].as_object().unwrap() {
            let name = k.split_once('.').map_or(k.as_str(), |x| x.1);
            if name == "elec_s" {
                // elec_s[lev][row][e]: e < 15 are the unknown e_salt.
                let fixed: Value = v
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|lev| {
                        lev.as_array()
                            .unwrap()
                            .iter()
                            .map(|row| {
                                row.as_array()
                                    .unwrap()
                                    .iter()
                                    .enumerate()
                                    .map(|(e, x)| if e < 15 { Value::from(0.0) } else { x.clone() })
                                    .collect::<Vec<_>>()
                                    .into()
                            })
                            .collect::<Vec<Value>>()
                            .into()
                    })
                    .collect::<Vec<Value>>()
                    .into();
                doc["models"]["Mesa"]["variables"]["elec_s_fixed"]["default"] = fixed;
                for lev in v.as_array().unwrap() {
                    for row in lev.as_array().unwrap() {
                        for x in &row.as_array().unwrap()[..15] {
                            want.push(x.as_f64().unwrap());
                        }
                    }
                }
            } else {
                doc["models"]["Mesa"]["variables"][name]["default"] = v.clone();
            }
        }
        let dir = case_dir(&src, "mesa", id, rel, &doc);
        ran += 1;
        match solve(
            &dir.join("couplings/mosaic_mesa_equilibrium.run.json"),
            "Mesa.e_salt",
        ) {
            Ok(z) => {
                let scale = want.iter().fold(1.0f64, |m, x| m.max(x.abs()));
                let err = z
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                if z.len() != want.len() || err > 1e-7 * scale {
                    failures.push(format!("mesa {id}: error {err:e} (scale {scale:e})"));
                }
            }
            Err(e) => failures.push(format!("mesa {id}: {e}")),
        }
    }
    assert_eq!(ran, 17, "expected 5 Kelvin and 12 MESA cases");
    assert!(failures.is_empty(), "{failures:#?}");
}

/// `couplings/mosaic_column.esm` with the `column_s918` test's inputs as
/// defaults and a state model `Box`: `x[lev, bin, 1:3]` is each section's
/// NO3, Cl and NH4 (aer 2, 3, 4), `Box.aer` is `Column.aer_t` with those
/// read from `x` and every other species fixed, and `D(x)` is `Rates.daer`
/// for HNO3, HCl and NH3 (gas 2, 3, 4). Returns the document and the test.
fn astem_box(src: &Path) -> (Value, Value) {
    let mut doc = read(&src.join("couplings/mosaic_column.esm"));
    let test = doc["models"]["Column"]["tests"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == "column_s918")
        .expect("mosaic_column.esm has no column_s918 test")
        .clone();
    let ov = test["parameter_overrides"].as_object().unwrap();
    for (k, v) in ov {
        let (m, n) = k.split_once('.').unwrap();
        if n != "aer_t" {
            doc["models"][m]["variables"][n]["default"] = v.clone();
        }
    }
    let aer = &ov["Column.aer_t"];
    let x: Value = aer
        .as_array()
        .unwrap()
        .iter()
        .map(|lev| {
            lev.as_array()
                .unwrap()
                .iter()
                .map(|bin| Value::from(bin.as_array().unwrap()[1..4].to_vec()))
                .collect::<Vec<_>>()
                .into()
        })
        .collect::<Vec<Value>>()
        .into();
    let idx = |a: Value, b: Value| json!({"op": "index", "args": [a, "k", "b", b]});
    let pick = |a: i64, then: Value, els: Value| json!({"op": "ifelse", "args": [{"op": "==", "args": ["a", a]}, then, els]});
    doc["index_sets"]["ion3"] = json!({"kind": "interval", "size": 3});
    doc["models"]["Box"] = json!({
        "variables": {
            "x": {"type": "unknown", "units": "nmol/m^3", "shape": ["lev", "bin", "ion3"], "default": x,
                  "description": "each section's NO3, Cl, NH4"},
            "aer0": {"type": "parameter", "units": "nmol/m^3", "shape": ["lev", "bin", "aer"], "default": aer.clone(),
                     "description": "every other species"},
            "daer": {"type": "parameter", "units": "nmol/(m^3*s)", "shape": ["lev", "bin", "gas"], "default": 0.0,
                     "description": "Rates.daer"},
            "aer": {"type": "unknown", "units": "nmol/m^3", "shape": ["lev", "bin", "aer"],
                    "description": "Column.aer_t"},
            "dx": {"type": "unknown", "units": "nmol/(m^3*s)", "shape": ["lev", "bin", "ion3"],
                   "description": "the condensation of HNO3, HCl, NH3"}
        },
        "equations": [
            {"lhs": "aer", "rhs": {"op": "faq", "output_idx": ["k", "b", "a"], "args": [],
              "ranges": {"k": {"from": "lev"}, "b": {"from": "bin"}, "a": {"from": "aer"}},
              "expr": pick(2, idx("x".into(), 1.into()),
                       pick(3, idx("x".into(), 2.into()),
                        pick(4, idx("x".into(), 3.into()), idx("aer0".into(), "a".into()))))}},
            {"lhs": "dx", "rhs": {"op": "faq", "output_idx": ["k", "b", "i"], "args": [],
              "ranges": {"k": {"from": "lev"}, "b": {"from": "bin"}, "i": {"from": "ion3"}},
              "expr": {"op": "index", "args": ["daer", "k", "b", {"op": "+", "args": ["i", 1]}]}}},
            {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "dx"}
        ]
    });
    let coupling = doc["coupling"].as_array_mut().unwrap();
    coupling.push(json!({"type": "variable_map", "from": "Box.aer", "to": "Column.aer_t", "transform": "param_to_var"}));
    coupling.push(json!({"type": "variable_map", "from": "Rates.daer", "to": "Box.daer", "transform": "param_to_var"}));
    doc["models"]["Column"]["tests"] = json!([]);
    (doc, test)
}

#[test]
fn astem_jacobian_at_zero_nitrate() {
    let Ok(src) = std::env::var("EQWEFIC_DIR") else {
        eprintln!("EQWEFIC_DIR is not set: the ASTEM Jacobian case is skipped");
        return;
    };
    let src = PathBuf::from(src);
    let rel = "couplings/mosaic_column.esm";
    let (doc, test) = astem_box(&src);
    let dir = case_dir(&src, "astem_jacobian", "column_s918", rel, &doc);
    let rc = json!({
        "esm_integrator": "0.1.0",
        "model": "mosaic_column.esm",
        "time": {"start": 0, "end": 1},
        "axes": {"horizontal": [], "vertical": "lev"},
        "step": {"dt": 1},
        "operators": {"astem": {"select": {"components": ["Box", "Rates"]}}},
        "schedule": {"leaf": "astem", "alg": "BackwardEuler", "dt": "step",
                     "implicit_solve": "linearized", "jacobian": "symbolic", "linsolve": "dense_lu"}
    });
    let rc_path = dir.join("couplings/astem_jacobian.run.json");
    std::fs::write(&rc_path, rc.to_string()).unwrap();
    let out = dir.join("plan");
    let _ = std::fs::remove_dir_all(&out);
    plan(&rc_path, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("load: {e}"));
    let dofs = &lp.state_dofs["Box.x"];
    let op = lp.problem.operator("astem").expect("operator astem");
    let (nlev, nbin) = (59, 8);
    // A state's canonical DOFs run over its shape [lev, bin, ion3] first
    // index fastest.
    let at = |k: usize, b: usize, i: usize| dofs[k + nlev * (b + nbin * i)];

    // The cells to check: all liquid (Ps.state 2) with no nitrate or chloride.
    let mut liquid = vec![false; nlev * nbin];
    for a in test["assertions"].as_array().unwrap() {
        if a["variable"] == "Ps.state" && a["expected"].as_f64() == Some(2.0) {
            let k = a["coords"]["lev"].as_u64().unwrap() as usize - 1;
            let b = a["coords"]["bin"].as_u64().unwrap() as usize - 1;
            liquid[k * nbin + b] = true;
        }
    }
    let u = &lp.problem.u0;
    let cells: Vec<(usize, usize)> = (0..nlev)
        .flat_map(|k| (0..nbin).map(move |b| (k, b)))
        .filter(|&(k, b)| liquid[k * nbin + b] && u[at(k, b, 0)] == 0.0 && u[at(k, b, 1)] == 0.0)
        .collect();
    assert!(
        cells.len() >= 10,
        "only {} all-liquid cells without nitrate and chloride",
        cells.len()
    );

    let mut cols: Vec<usize> = cells
        .iter()
        .flat_map(|&(k, b)| [at(k, b, 0), at(k, b, 1)])
        .collect();
    cols.sort_unstable();
    let mut diag = std::collections::HashMap::new();
    op.jac_entries(&cols, u, &lp.problem.p, 0.0, &mut |r, c, v| {
        if r == c {
            diag.insert(cols[r], v);
        }
    });
    let mut zero = Vec::new();
    for &(k, b) in &cells {
        for (i, ion) in [(0, "NO3"), (1, "Cl")] {
            let j = at(k, b, i);
            let d = diag.get(&j).copied().unwrap_or(0.0);
            if d >= 0.0 || d.is_nan() {
                zero.push(format!(
                    "lev {} bin {} d(d{ion}/dt)/d{ion} = {d:e}",
                    k + 1,
                    b + 1
                ));
            }
        }
    }
    assert!(
        zero.is_empty(),
        "{} of {} entries are not negative: {zero:#?}",
        zero.len(),
        2 * cells.len()
    );
}
