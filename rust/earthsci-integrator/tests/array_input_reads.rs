//! What a program does with elements of its array inputs that no output
//! reads: an arrayed intermediate is evaluated over its whole range, so the
//! record of what a program needs is not the record of what its outputs read
//! (`RhsProgram::element_reads`).

// The test builds a document on its own, outside any plan's load, so not
// through the runtime's `passes::Builds` (D249).
#![allow(clippy::disallowed_methods)]

use earthsci_ast::{
    esm_problem, rhs_program, Compiler, ProblemInput, ProblemOptions, RhsProgram,
    RuntimeArrayParameters,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

fn index(x: Value, i: Value) -> Value {
    json!({"op": "index", "args": [x, i]})
}

/// `x' = mid[1] + cut[1]`, with `mid[i] = a[i] table[pick[i]]` and `cut` equal
/// to `b[1]` at 1 and to `rest` after it; `spare` is in no equation.
fn program() -> RhsProgram {
    let table = json!({"op": "const", "args": [], "value": [10.0, 20.0, 30.0, 40.0]});
    let over = |expr: Value| json!({"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": {"from": "cell"}}, "expr": expr});
    let array = |v: [f64; 4]| json!({"type": "parameter", "shape": ["cell"], "default": v});
    let mid = json!({"op": "*", "args": [
        index(json!("a"), json!("i")), index(table, index(json!("pick"), json!("i")))]});
    let cut = json!({"op": "ifelse", "args": [
        {"op": "==", "args": ["i", 1]}, index(json!("b"), json!("i")), index(json!("rest"), json!("i"))]});
    let doc = json!({
        "esm": "2.0.0",
        "metadata": {"name": "Reads"},
        "index_sets": {"cell": {"kind": "interval", "size": 4}},
        "models": {"M": {
            "variables": {
                "x": {"type": "unknown", "default": 1.0},
                "mid": {"type": "unknown", "shape": ["cell"]},
                "cut": {"type": "unknown", "shape": ["cell"]},
                "a": array([1.0, 2.0, 3.0, 4.0]),
                "pick": array([1.0, 2.0, 3.0, 4.0]),
                "b": array([5.0, 6.0, 7.0, 8.0]),
                "rest": array([9.0, 9.0, 9.0, 9.0]),
                "spare": array([0.0, 0.0, 0.0, 0.0]),
            },
            "equations": [
                {"lhs": "mid", "rhs": over(mid)},
                {"lhs": "cut", "rhs": over(cut)},
                {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                 "rhs": {"op": "+", "args": [index(json!("mid"), json!(1)), index(json!("cut"), json!(1))]}},
            ],
        }},
    });
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("array_input_reads.esm");
    std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
    let options = ProblemOptions {
        compiler: Some(Compiler::Native),
        runtime_array_parameters: RuntimeArrayParameters::All,
        ..Default::default()
    };
    let problem = esm_problem(ProblemInput::Path(&path), (0.0, 1.0), options)
        .unwrap_or_else(|e| panic!("{e}"));
    rhs_program(&problem).unwrap_or_else(|e| panic!("{e}"))
}

/// The derivative with element `at` of the array `name` set to `value`.
fn with(prog: &RhsProgram, name: &str, at: usize, value: f64) -> Result<f64, String> {
    let slot = (prog.forcing_slots().iter())
        .position(|s| s.name.ends_with(name))
        .unwrap();
    let mut forcing = prog.default_forcing();
    let mut values = forcing.buffer(slot).to_vec();
    values[at] = value;
    forcing = forcing.replace(slot, Arc::from(values)).unwrap();
    let (u, aux) = prog.default_state();
    let p = prog.parameter_vector(&HashMap::new()).unwrap();
    let mut du = vec![f64::NAN; u.len()];
    let mut ws = prog.new_workspace();
    prog.eval_into(&u, &aux, &p, 0.0, &forcing, &mut du, &mut ws)
        .map_err(|e| e.to_string())?;
    Ok(du[0])
}

/// `element_reads` says which elements the derivative's value depends on, not
/// which ones an evaluation needs: `pick[3]` is not among them, and a call
/// that is given no valid index there fails.
#[test]
fn an_element_no_output_reads_can_still_fault() {
    let prog = program();
    let reads: BTreeMap<_, _> = prog.element_reads().unwrap().at_cells(&[], &[]);
    let first = |name: &str| reads[name].at.as_deref() == Some(&[0][..]);
    assert!(
        ["M.a", "M.b", "M.pick", "M.rest"].into_iter().all(first),
        "{reads:?}"
    );
    assert!(!reads.contains_key("M.spare"), "{reads:?}");
    // An element it lists changes the value.
    assert!(with(&prog, "a", 0, f64::NAN).unwrap().is_nan());
    // One it does not list does not.
    for name in ["a", "b", "rest", "spare"] {
        assert_eq!(with(&prog, name, 2, f64::NAN), Ok(15.0), "{name}");
    }
    // But it can be needed for the evaluation to succeed.
    for value in [99.0, f64::NAN] {
        let e = with(&prog, "pick", 2, value).unwrap_err();
        assert!(e.contains("E_TREEWALK_CONSTARRAY_OOB"), "{value}: {e}");
    }
}
