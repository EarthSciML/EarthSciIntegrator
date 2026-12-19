//! A solve's Jacobian entries among its unknowns (spec/methods.md §15): a
//! planned operator's entries through a kept selection
//! (`Operator::jac_entries_in`) are, call after call, those of
//! `Operator::jac_entries` and of the dense Jacobian at the same rows and
//! columns, in the same order.

use earthsci_integrator::operator::{EntrySelection, MatrixStorage, Structure};
use earthsci_integrator::planned::load_plan_files;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan_in_memory, Options};
use serde_json::json;

#[test]
fn kept_entries_are_the_entries_of_every_call() {
    let x = |i: &str| json!({"op": "index", "args": ["x", i]});
    let document = json!({
        "esm": "1.3.0",
        "metadata": {"name": "kept entries"},
        "index_sets": {"k": {"kind": "interval", "size": 3}},
        "models": {"Box": {
            "variables": {
                "x": {"type": "unknown", "shape": ["k"], "default": [1.0, 2.0, 3.0]},
                "y": {"type": "unknown", "default": 0.5}
            },
            "equations": [
                {"lhs": {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": {"from": "k"}},
                         "expr": {"op": "D", "args": [x("i")], "wrt": "t"}},
                 "rhs": {"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": {"from": "k"}},
                         "expr": {"op": "*", "args": [-1.5, x("i"), "y"]}}},
                {"lhs": {"op": "D", "args": ["y"], "wrt": "t"},
                 "rhs": {"op": "*", "args": [-1, "y", "y"]}}
            ]
        }}
    });
    let config = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "time": {"start": 0, "end": 1},
        "step": {"dt": 1},
        "operators": {"box": {"select": {"components": ["Box"]}}},
        "schedule": {"leaf": "box", "alg": "BackwardEuler", "dt": "step",
                     "implicit_solve": "linearized", "jacobian": "symbolic", "linsolve": "dense_lu"}
    });
    let files = plan_in_memory(
        "box.run.json",
        &serde_json::to_vec(&config).unwrap(),
        &serde_json::to_vec(&document).unwrap(),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.files())
    .unwrap_or_else(|e| panic!("plan: {e}"));
    let lp = load_plan_files::<f64>(&files).unwrap_or_else(|e| panic!("load: {e}"));
    let op = lp.problem.operator("box").expect("operator box");
    let n = lp.problem.u0.len();
    assert_eq!(n, 4);
    let p = &lp.problem.p;
    let mut dense = MatrixStorage::zeros(Structure::Dense, n);
    let states = [
        lp.problem.u0.clone(),
        vec![0.25, -1.0, 4.0, 2.0],
        vec![3.0, 0.0, -2.0, -0.75],
    ];
    for dofs in [vec![0, 1, 2, 3], vec![1, 3], vec![0, 2], vec![2]] {
        let selection = EntrySelection::new();
        for u in &states {
            let mut all = Vec::new();
            op.jac_entries(&dofs, u, p, 0.0, &mut |r, c, v| all.push((r, c, v)));
            let mut kept = Vec::new();
            op.jac_entries_in(&dofs, &selection, u, p, 0.0, &mut |r, c, v| {
                kept.push((r, c, v))
            });
            assert_eq!(kept, all, "{dofs:?}");
            assert_eq!(selection.get().map(Vec::len), Some(all.len()), "{dofs:?}");
            // Each entry is the dense Jacobian's at its row and column (the
            // dense one adds into zero, so a -0.0 entry reads 0.0 there), and
            // every nonzero there is among them.
            dense.clear();
            op.jac(&mut dense, u, p, 0.0);
            for &(r, c, v) in &all {
                assert_eq!(v, dense.get(dofs[r], dofs[c]), "{dofs:?}");
            }
            for (a, &r) in dofs.iter().enumerate() {
                for (b, &c) in dofs.iter().enumerate() {
                    if dense.get(r, c) != 0.0 {
                        assert!(all.iter().any(|&(i, j, _)| (i, j) == (a, b)), "{dofs:?}");
                    }
                }
            }
        }
    }
}
