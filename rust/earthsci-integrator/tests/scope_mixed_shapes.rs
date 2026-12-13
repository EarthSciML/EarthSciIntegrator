//! A pointwise leaf over 2-D cells in a model that also has a 3-D state
//! (D135): its derived documents write the 3-D state, which cell lanes cannot
//! hold, so an omitted `dt_scope` resolves to `global` and runs, and an
//! explicit `cell` is refused (`dt_scope_not_local`).

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::json;
use std::path::Path;

#[test]
fn cell_scope_beside_a_3d_state() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("scope_mixed_shapes");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ix = |v: &str, a: &[&str]| {
        let mut args = vec![json!(v)];
        args.extend(a.iter().map(|x| json!(x)));
        json!({"op": "index", "args": args})
    };
    let model = json!({
        "esm": "2.1.0",
        "metadata": {"name": "mixed"},
        "index_sets": {"x": {"kind": "interval", "size": 3}, "lev": {"kind": "interval", "size": 2}},
        "models": {"M": {
            "variables": {
                "a": {"type": "unknown", "shape": ["x"], "default": 1.0},
                "b": {"type": "unknown", "shape": ["x", "lev"], "default": 2.0},
                "k": {"type": "parameter", "default": 0.5}
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["a"], "wrt": "t"},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": {"from": "x"}},
                         "expr": {"op": "*", "args": [-1, "k", ix("a", &["i"])]}}},
                {"lhs": {"op": "D", "args": ["b"], "wrt": "t"},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["i", "j"], "ranges": {"i": {"from": "x"}, "j": {"from": "lev"}},
                         "expr": {"op": "*", "args": [-1, ix("b", &["i", "j"])]}}}
            ]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    std::fs::write(dir.join("model.esm"), model.to_string()).unwrap();
    let rc = json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "axes": {"horizontal": ["x"], "vertical": "lev"},
        "operators": {"fa": {"select": {"variables": "M.a"}}, "fb": {"select": {"variables": "M.b"}}},
        "step": {"dt": 0.5},
        "schedule": {"sequence": [
            {"leaf": "fa", "alg": "Tsit5", "control": {"reltol": 1e-10, "abstol": 1e-12}},
            {"leaf": "fb", "alg": "Tsit5", "control": {"reltol": 1e-10, "abstol": 1e-12}}
        ]}
    });
    let mut cell = rc.clone();
    cell["schedule"]["sequence"][0]["control"]["dt_scope"] = json!("cell");
    std::fs::write(dir.join("cell.json"), cell.to_string()).unwrap();
    let e = plan(&dir.join("cell.json"), &Options::default(), &AstDiffBands).unwrap_err();
    assert!(e.to_string().contains("dt_scope_not_local"), "{e}");
    std::fs::write(dir.join("run.json"), rc.to_string()).unwrap();
    let p = plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .unwrap_or_else(|e| panic!("plan: {e}"));
    assert_eq!(
        p.resolved_schedule["sequence"][0]["control"]["dt_scope"],
        "global"
    );
    p.write(&dir.join("plan")).unwrap();
    let lp = load_plan::<f64>(&dir.join("plan")).unwrap();
    let a = lp.state_dofs["M.a"].clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("run spec: {e}"));
    let run = spec
        .forward(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("forward: {e}"));
    let u = &run.outputs.last().unwrap().1;
    for &j in &a {
        assert!((u[j] - (-0.5f64).exp()).abs() < 1e-8, "{}", u[j]);
    }
}
