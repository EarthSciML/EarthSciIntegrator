//! The toy of the tests of groups under `tolerance` run as lanes: the model
//! of spec/toy-problems.md §1.22 with more cells, and its run configuration.

use serde_json::{json, Value};
use std::path::Path;

pub fn config(chord: Value, reuse: Value, lead: bool, bound: bool) -> Value {
    let mut leaf = json!({"id": "leaf", "leaf": "dyn", "alg": "ROS2", "dt": "step",
        "linsolve": "dense_lu", "control": {"dt_scope": "global"}});
    if bound {
        leaf["bind_dt"] = json!({"Box.h": "node"});
    }
    let solve = json!({"id": "solve", "solve": "alg", "unknowns": ["Box.z"], "method": {
        "newton": {"chord": chord}, "converged": {"residual": 1e-12}, "maxiter": 20}});
    let sequence = if lead { [solve, leaf] } else { [leaf, solve] };
    let mut node = json!({
        "id": "sub", "group": ["cell"], "subcycle": {"sequence": sequence},
        "limits": [{"max": 2.5}], "resolution": "none",
        "tolerance": {"reltol": 1e-3, "abstol": 1e-5, "locate": ["Box.poor"],
                      "hold": ["Box.poor"], "reuse_jacobian": reuse}
    });
    if lead {
        node["after"] = json!("solve");
    }
    json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {
            "dyn": {"select": {"variables": ["Box.x", "Box.s"], "locality": "pointwise"}},
            "alg": {"select": {"variables": ["Box.z"]}}
        },
        "time": {"start": 0, "end": 10},
        "step": {"dt": 5},
        "schedule": {"sequence": [node]}
    })
}

/// The toy of `cells` cells: x' = -k x (1 + poor), and c z + z^3 = 1.
pub fn toy(cells: usize) -> Value {
    let toy =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys/kept_chord.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(toy).unwrap()).unwrap();
    model["index_sets"]["cell"]["size"] = json!(cells);
    let k: Vec<f64> = (0..cells).map(|i| 0.05 + 0.06 * i as f64).collect();
    model["models"]["Box"]["variables"]["k"]["default"] = json!(k);
    // The leaf reads the regime, which its trials hold.
    let factors = &mut model["models"]["Box"]["equations"][2]["rhs"]["expr"]["args"];
    let poor = json!({"op": "index", "args": ["poor", "i"]});
    let factor = json!({"op": "+", "args": [1, poor]});
    factors.as_array_mut().unwrap().push(factor);
    // A cubic residual, whose solves take different numbers of iterations.
    let sum = &mut model["models"]["Box"]["equations"][4]["lhs"]["expr"]["args"][0];
    let z = json!({"op": "index", "args": ["z", "i"]});
    *sum = json!({"op": "+", "args": [sum.take(), {"op": "^", "args": [z, 3]}]});
    model
}
