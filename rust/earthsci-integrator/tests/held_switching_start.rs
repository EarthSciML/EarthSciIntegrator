//! The start of an adaptive leaf that has both a held input and a switching
//! surface: the held inputs are taken first, then the side on which each
//! surface starts is decided (spec/plan.md §5.4.1, spec/methods.md §16.3),
//! since that decision evaluates the right-hand side. The shared fixture
//! `plans/fixtures/held_switching_start`.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/held_switching_start")
}

fn json_of(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The forward run of the fixture's run config `case` on `model` from
/// `M.x = 1`, and the model's states' positions.
fn run(
    tag: &str,
    case: &str,
    model: &Value,
) -> (Result<ForwardRun<f64>, String>, HashMap<String, usize>) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("held_switching_start")
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rc = json_of(&fixture().join(format!("{case}.run.json")));
    rc["model"] = "model.esm".into();
    std::fs::write(dir.join("model.esm"), model.to_string()).unwrap();
    std::fs::write(dir.join("run.json"), rc.to_string()).unwrap();
    let out = dir.join("plan");
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{tag}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{tag}: load: {e}"));
    let at = ["M.x", "S.c", "Rad.y"].map(|v| (v.to_string(), lp.state_dofs[v][0]));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{tag}: run spec: {e}"));
    let at: HashMap<String, usize> = at.into();
    let (mut u0, p) = (spec.u0(), spec.problem.p.clone());
    u0[at["M.x"]] = 1.0;
    let fwd = spec
        .forward_with_history(&u0, &p)
        .map_err(|e| e.to_string());
    (fwd, at)
}

/// `x` starts exactly on the surface `x > 1` and its rate, the held value
/// 0.5, carries it upward on either side, so the leaf starts on the side
/// above, not on the one the comparison takes there as written. Started on
/// the other, its first step is the crossing located within rounding of the
/// start.
#[test]
fn a_leaf_starts_on_the_side_its_held_value_carries_it_to() {
    let model = json_of(&fixture().join("model.esm"));
    for case in ["rodas4", "tsit5"] {
        let (fwd, at) = run(case, case, &model);
        let fwd = fwd.unwrap_or_else(|e| panic!("{case}: {e}"));
        let end = &fwd.outputs.last().unwrap().1;
        for (v, want) in [("M.x", 1.5), ("S.c", 2.0), ("Rad.y", 0.5)] {
            let got = end[at[v]];
            assert!((got - want).abs() <= 1e-12, "{case}: {v} = {got:?}");
        }
        let TapeRecord::Leaf { steps, .. } = &fwd.tape.records[0] else {
            panic!("{case}: {:?}", fwd.tape.records[0]);
        };
        let first = steps[0][1];
        assert!(first > 1e-6, "{case}: a first step of {first:e}");
    }
}

/// A fault in the decision's own evaluation, with the held value there,
/// stops the run with its message.
#[test]
fn a_fault_while_the_side_is_decided_stops_the_run() {
    let mut model = json_of(&fixture().join("model.esm"));
    model["index_sets"] = json!({"k": {"kind": "interval", "size": 2}});
    model["models"]["M"]["variables"]["x"]["default"] = 0.0.into();
    let s = &mut model["models"]["S"];
    s["variables"]["T"] = json!({"type": "parameter", "shape": ["k"], "default": [1.0, 1.0]});
    // At x = 1, where the run starts, the comparison is false as written and
    // element 3 of T does not exist. The load evaluates the document at the
    // model's own initial state, x = 0.
    let third = json!({"op": "index", "args": ["T", {"op": "+", "args": ["M.x", 2]}]});
    let rhs = &mut s["equations"][0]["rhs"];
    rhs["args"][2] = third;
    // The decay gives the operator a band, which the planner asks for.
    *rhs = json!({"op": "-", "args": [rhs.take(), "c"]});
    for case in ["rodas4", "tsit5"] {
        let (fwd, _) = run(&format!("fault_{case}"), case, &model);
        let e = fwd
            .err()
            .unwrap_or_else(|| panic!("{case}: the fault was not raised"));
        for part in [
            "deciding the sides of its switching surfaces at t = 0.0",
            "operator s: its right-hand-side document",
        ] {
            assert!(e.contains(part), "{case}: {e}");
        }
    }
}

#[test]
fn a_failed_hold_reports_the_original_document() {
    let mut model = json_of(&fixture().join("model.esm"));
    model["index_sets"] = json!({"k": {"kind": "interval", "size": 2}});
    model["models"]["M"]["variables"]["x"]["default"] = 0.0.into();
    let rad = &mut model["models"]["Rad"];
    rad["variables"]["T"] = json!({"type": "parameter", "shape": ["k"], "default": [0.5, 0.5]});
    rad["equations"][0]["rhs"] =
        json!({"op": "index", "args": ["T", {"op": "+", "args": ["M.x", 2]}]});
    let (fwd, _) = run("hold_fault", "tsit5", &model);
    let e = fwd.err().expect("the hold should fail");
    assert!(e.contains("operator m: its held-values document"), "{e}");
    assert!(e.contains("deciding the sides"), "{e}");
}

#[test]
fn a_fault_on_the_opposite_side_at_a_crossing_stops_the_run() {
    let mut model = json_of(&fixture().join("model.esm"));
    model["index_sets"] = json!({"k": {"kind": "interval", "size": 2}});
    let s = &mut model["models"]["S"];
    s["variables"]["T"] = json!({"type": "parameter", "shape": ["k"], "default": [1.0, 1.0]});
    let rhs = &mut s["equations"][0]["rhs"];
    // x reaches 1.25 at t = 0.5. Only the upper side reads T[y + 2],
    // where y remains 1 throughout this leaf.
    rhs["args"][0]["args"][1] = 1.25.into();
    rhs["args"][1] = json!({"op":"index","args":["T", {"op":"+","args":["Rad.y",2]}]});
    *rhs = json!({"op":"-", "args":[rhs.take(),"c"]});
    let (fwd, _) = run("cross_fault", "tsit5", &model);
    let e = fwd.err().expect("the crossing should fail");
    assert!(
        e.contains("deciding the sides of its switching surfaces at t = 0.5"),
        "{e}"
    );
    assert!(
        e.contains("operator s: its right-hand-side document"),
        "{e}"
    );
}
