//! A liquid ASTEM section at zero nitrate and chloride. The state feeds
//! `Column.aer_c`, then the liquid-ion clip and the Henry's-law back-pressure
//! in the condensation rate. The downstream clip `max(aer_c, 0)` retains
//! the positive-side slope at zero. An upstream `max(0, amount)` would
//! erase it because EarthSciASTDiff differentiates the first arm at a tie.

use earthsci_integrator::operator::{JacOverScratch, MatrixStorage, Structure};
use earthsci_integrator::planned::load_plan_files;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan_in_memory, Options};
use serde_json::{json, Value};

fn ion_field(expr: Value) -> Value {
    json!({
        "op": "faq", "args": [], "output_idx": ["i"],
        "ranges": {"i": {"from": "ion"}}, "expr": expr
    })
}

#[test]
fn astem_keeps_back_pressure_at_zero_nitrate_and_chloride() {
    let amount = json!({"op": "index", "args": ["amount", "i"]});
    let clipped = json!({"op": "max", "args": [0, amount]});
    for (case, aer_c, expected_diagonal, expected_after_step) in [
        ("unclipped", amount, [-2.0, -4.0], [1.0 / 3.0, 1.0 / 5.0]),
        ("clipped", clipped, [0.0, 0.0], [1.0, 1.0]),
    ] {
        let document = json!({
            "esm": "1.3.0",
            "metadata": {"name": "ASTEM zero-ion box"},
            "index_sets": {"ion": {"kind": "interval", "size": 2}},
            "models": {"Column": {
                "variables": {
                    "amount": {"type": "unknown", "shape": ["ion"], "default": [0, 0]},
                    "aer_c": {"type": "unknown", "shape": ["ion"]},
                    "liquid": {"type": "unknown", "shape": ["ion"]},
                    "henry": {"type": "parameter", "shape": ["ion"], "default": [2, 4]}
                },
                "equations": [
                    {"lhs": "aer_c", "rhs": ion_field(aer_c)},
                    {"lhs": "liquid", "rhs": ion_field(json!({
                        "op": "max", "args": [{"op": "index", "args": ["aer_c", "i"]}, 0]
                    }))},
                    {"lhs": {"op": "D", "args": ["amount"], "wrt": "t"},
                     "rhs": ion_field(json!({
                         "op": "-", "args": [1, {"op": "*", "args": [
                             {"op": "index", "args": ["henry", "i"]},
                             {"op": "index", "args": ["liquid", "i"]}
                         ]}]
                     }))}
                ]
            }}
        });
        let config = json!({
            "esm_integrator": "0.1.0",
            "model": "model.esm",
            "time": {"start": 0, "end": 1},
            "axes": {"horizontal": []},
            "step": {"dt": 1},
            "operators": {"astem": {"select": {"components": ["Column"]}}},
            "schedule": {"leaf": "astem", "alg": "BackwardEuler", "dt": "step",
                         "implicit_solve": "linearized", "jacobian": "symbolic", "linsolve": "dense_lu"}
        });
        let files = plan_in_memory(
            "astem.run.json",
            &serde_json::to_vec(&config).unwrap(),
            &serde_json::to_vec(&document).unwrap(),
            &Options::default(),
            &AstDiffBands,
        )
        .and_then(|p| p.files())
        .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
        let lp = load_plan_files::<f64>(&files).unwrap_or_else(|e| panic!("{case}: load: {e}"));
        let dofs = &lp.state_dofs["Column.amount"];
        assert_eq!(dofs.len(), 2);
        assert_eq!(lp.problem.u0, [0.0, 0.0]);

        let op = lp.problem.operator("astem").expect("operator astem");
        let mut jacobian = MatrixStorage::zeros(Structure::Dense, dofs.len());
        op.jac_over(
            &mut jacobian,
            dofs,
            &lp.problem.u0,
            &lp.problem.p,
            0.0,
            &mut JacOverScratch::default(),
        );
        for (i, ion) in ["nitrate", "chloride"].into_iter().enumerate() {
            assert_eq!(jacobian.get(i, i), expected_diagonal[i], "{case}: {ion}");
        }

        // At zero amount the source is 1 in both cases. The linearized step
        // damps that source by 1/(1 - J_ii), so the clip changes the uptake.
        let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
        let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        let (_, state) = run.outputs.last().expect("final state");
        for (i, expected) in expected_after_step.into_iter().enumerate() {
            let actual = state[dofs[i]];
            assert!(
                (actual - expected).abs() < 1e-14,
                "{case}: {actual} != {expected}"
            );
        }
    }
}
