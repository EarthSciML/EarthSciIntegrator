//! The columns of a lifted plan with a subcycle under `tolerance`, whose
//! groups run as lanes (spec/partitioning.md §3.5).

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lifted::{load_lifted_plan_files, LiftedSpec};
use earthsci_integrator::schedule::{direct_served, NodeRounds};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

#[path = "common/trial_toy.rs"]
mod trial_toy;
use trial_toy::{config, toy};

const CELLS: usize = 7;

/// A lifted plan's columns under `tolerance`, each with rates of its own: the
/// outputs and the counts of steps are the same however many columns go
/// through the schedule together, whether or not the groups are lanes, and
/// also from the state a run ended in.
#[test]
fn the_columns_of_a_lifted_plan_do_not_depend_on_their_number_per_call() {
    const COLUMNS: usize = 5;
    let model = toy(CELLS);
    let mut host = json!({
        "esm": "2.6.0", "metadata": {"name": "Host"},
        "index_sets": model["index_sets"].clone(),
        "models": {
            "Box": {"ref": "./box.esm", "model": "Box", "lift_over": ["x"]},
            "Rates": {"variables": {}, "equations": []}
        },
        "coupling": [{"type": "variable_map", "from": "Rates.k", "to": "Box.k",
                      "transform": "param_to_var"}]
    });
    host["index_sets"]["x"] = json!({"kind": "interval", "size": COLUMNS});
    let k = |x: usize, i: usize| 0.05 + 0.02 * ((3 * x + 2 * i) % 17) as f64;
    let rates: Vec<Vec<f64>> = (0..COLUMNS)
        .map(|x| (0..CELLS).map(|i| k(x, i)).collect())
        .collect();
    host["models"]["Rates"]["variables"]["k"] =
        json!({"type": "parameter", "shape": ["x", "cell"], "default": rates});
    let mut rc = config(json!("subcycle"), json!("trial"), false, false);
    rc["esm_integrator"] = json!("0.2.0");
    rc["lifts"] = json!("recorded");
    rc["model"] = json!("host.esm");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("trial_lanes/lifted");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (name, v) in [("box.esm", &model), ("host.esm", &host), ("run.json", &rc)] {
        std::fs::write(dir.join(name), serde_json::to_vec(v).unwrap()).unwrap();
    }
    let files = plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .unwrap_or_else(|e| panic!("plan: {e}"))
        .files()
        .unwrap();
    let lifted = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
    let mut spec = LiftedSpec::new(lifted, None).unwrap();
    assert_eq!(spec.cells(), COLUMNS);
    spec.spec.set_min_lockstep_lanes(2);
    let mut run = |columns: usize, rounds: NodeRounds, lanes: usize| {
        spec.set_chunk(columns);
        spec.spec.set_node_rounds(rounds);
        spec.spec.set_lanes(lanes);
        let mut seen = Vec::new();
        spec.set_all(&Value::Array(vec![json!({}); COLUMNS]))
            .unwrap();
        for _ in 0..2 {
            let r = spec.forward().unwrap();
            let bits = |u: &Vec<f64>| u.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let outputs: Vec<_> = r
                .outputs
                .iter()
                .map(|(t, u)| (t.to_bits(), bits(u)))
                .collect();
            seen.push((outputs, r.accepted, r.rejected, r.rhs_calls));
            // The next run starts from where this one ended.
            let end = &r.outputs.last().unwrap().1;
            let states = ["Box.x", "Box.s", "Box.z"].map(|n| (n, spec.field(n).unwrap().0));
            let cell = |c: usize| {
                let of = |at: &std::ops::Range<usize>| -> Value {
                    end[at.clone()]
                        .iter()
                        .skip(c)
                        .step_by(COLUMNS)
                        .copied()
                        .collect()
                };
                states
                    .iter()
                    .map(|(n, at)| (n.to_string(), of(at)))
                    .collect::<Value>()
            };
            let cells: Vec<Value> = (0..COLUMNS).map(cell).collect();
            spec.set_all(&Value::Array(cells)).unwrap();
        }
        seen
    };
    let alone = run(1, NodeRounds::Off, 1);
    assert_ne!(alone[0].0.last(), alone[1].0.last());
    for columns in [1, 2, COLUMNS] {
        for rounds in [NodeRounds::Direct, NodeRounds::DirectMasked] {
            let before = direct_served();
            let lanes = run(columns, rounds, CELLS);
            assert!(direct_served() > before, "{columns} columns, {rounds:?}");
            assert_eq!(lanes, alone, "{columns} columns, {rounds:?}");
        }
    }
}
