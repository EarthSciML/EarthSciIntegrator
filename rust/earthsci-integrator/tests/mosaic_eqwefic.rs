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

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::Value;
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
    for d in ["components", "couplings"] {
        copy_dir(&src.join(d), &dir.join(d));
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
