//! The start of a loaded plan's runs with other values (D218,
//! spec/operator-interface.md §8.2): the program of the `ic` equations, made
//! once for the plan, gives every bit of a build with the values.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::{load_plan_with, InitialStates};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

struct Start {
    initial: InitialStates,
    dofs: BTreeMap<String, Vec<usize>>,
    u0: Vec<f64>,
    builds: earthsci_integrator::passes::PassTally,
}

fn start(name: &str, variables: Value, equations: Value) -> Start {
    start_with(name, variables, equations, &DataOptions::default())
}

fn start_with(name: &str, variables: Value, equations: Value, data: &DataOptions) -> Start {
    let model = json!({
        "esm": "2.3.0",
        "metadata": {"name": name},
        "index_sets": {"lev": {"kind": "interval", "size": 3},
                       "rows": {"kind": "interval", "size": 4}},
        "models": {"M": {
            "expression_templates": {"some_cells": {"params": ["v"], "body": {
                "op": "faq", "args": [], "output_idx": ["k"], "ranges": {"k": [2, 3]},
                "expr": {"op": "*", "args": ["v", "k"]}}}},
            "variables": variables, "equations": equations}},
    });
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("initial_states_{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    let rc = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "time": {"start": 0.25, "end": 1.25},
        "step": {"dt": 0.5},
        "operators": {"terms": {"select": {"locality": ["pointwise"]}}},
        "schedule": {"leaf": "terms", "alg": "ForwardEuler", "dt": "step"},
    });
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&dir.join("plan")))
        .unwrap_or_else(|e| panic!("plan {name}: {e}"));
    let lp = load_plan_with::<f64>(&dir.join("plan"), data).unwrap();
    Start {
        initial: lp.initial.unwrap(),
        dofs: lp.state_dofs,
        u0: lp.problem.u0,
        builds: lp.passes,
    }
}

impl Start {
    /// The state `name` of the start with `values`, which is a build's.
    fn check(&self, values: &Value, want: &[(&str, &[f64])]) {
        let values = values.as_object().unwrap();
        let u = self.initial.with_defaults(values).unwrap();
        let built = self.initial.rebuilt(values).unwrap();
        let bits = |u: &[f64]| u.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&u),
            bits(&built),
            "{values:?}: {u:?}, a build {built:?}"
        );
        for (name, want) in want {
            let got: Vec<f64> = self.dofs[*name].iter().map(|&i| u[i]).collect();
            assert_eq!(got, *want, "{values:?}: {name}");
        }
    }

    fn count(&self) -> usize {
        self.builds.builds().len()
    }
}

fn decay(x: &str) -> Value {
    json!({"lhs": {"op": "D", "args": [x], "wrt": "t"},
           "rhs": {"op": "*", "args": [-0.1, x]}})
}

fn ic(x: &str, rhs: Value) -> Value {
    json!({"lhs": {"op": "ic", "args": [x]}, "rhs": rhs})
}

fn faq(expr: Value) -> Value {
    json!({"op": "faq", "args": [], "output_idx": ["k"],
           "ranges": {"k": {"from": "lev"}}, "expr": expr})
}

/// States with no `ic` equation, with one that reads a scalar, the start time
/// or an element of an array, and with one that reads arrays through an
/// observed.
fn columns(name: &str, data: &DataOptions) -> Start {
    let at = |x: &str, k: Value| json!({"op": "index", "args": [x, k]});
    start_with(
        name,
        json!({
            "plain": {"type": "unknown", "shape": ["lev"], "default": [1.0, 2.0, 3.0]},
            "one": {"type": "unknown", "default": 4.0},
            "scaled": {"type": "unknown"},
            "element": {"type": "unknown", "default": 9.0},
            "water": {"type": "unknown", "shape": ["lev"]},
            "given": {"type": "unknown"},
            "a": {"type": "parameter", "default": 0.1},
            "per_s": {"type": "parameter", "units": "1/s", "default": 1.0},
            "need": {"type": "parameter", "default": 1.0},
            "other": {"type": "parameter", "default": 5.0},
            "rh": {"type": "parameter", "shape": ["lev"], "default": [0.1, 0.2, 0.3]},
            "pc": {"type": "parameter", "default": 0.01},
            "frac": {"type": "unknown", "shape": ["lev"]},
        }),
        json!([
            {"lhs": "frac", "rhs": faq(json!({"op": "*", "args": [at("rh", json!("k")), "pc"]}))},
            decay("one"), decay("scaled"), decay("element"), decay("given"),
            {"lhs": {"op": "D", "args": ["plain"], "wrt": "t"},
             "rhs": faq(json!({"op": "*", "args": [-0.1, "other", at("plain", json!("k"))]}))},
            {"lhs": {"op": "D", "args": ["water"], "wrt": "t"},
             "rhs": faq(json!({"op": "*", "args": [-0.1, at("water", json!("k"))]}))},
            ic("scaled", json!({"op": "+", "args": [{"op": "exp", "args": ["a"]}, {"op": "*", "args": ["per_s", "t"]}]})),
            ic("element", at("rh", json!(2))),
            ic("water", json!("frac")),
            ic("given", json!({"op": "/", "args": ["need", 3.0]})),
        ]),
        data,
    )
}

#[test]
fn a_program_gives_the_start_of_a_build() {
    let s = columns(
        "a_program_gives_the_start_of_a_build",
        &DataOptions::default(),
    );
    assert_eq!(s.initial.no_program(), None);
    let rh = [0.7, 0.123456789, 1.0 / 3.0];
    let water = rh.map(|x| x * 0.01);
    s.check(&json!({}), &[("M.one", &[4.0]), ("M.element", &[0.2])]);
    // No `ic` equation reads these.
    s.check(
        &json!({"M.plain": [7.0, 8.0, 9.0], "M.other": 2.0}),
        &[("M.plain", &[7.0, 8.0, 9.0])],
    );
    s.check(&json!({"M.plain": 6.0}), &[("M.plain", &[6.0; 3])]);
    // A scalar, a whole array and one of its elements.
    s.check(
        &json!({"M.a": 0.7}),
        &[("M.scaled", &[0.7f64.exp() + 0.25])],
    );
    s.check(
        &json!({"M.rh": rh, "M.need": 2.0, "M.one": 3.5}),
        &[
            ("M.water", &water),
            ("M.element", &[rh[1]]),
            ("M.one", &[3.5]),
            ("M.given", &[2.0 / 3.0]),
        ],
    );
    // An `ic` equation is over the default a run gives its state.
    s.check(
        &json!({"M.element": 77.0, "M.pc": 0.5}),
        &[("M.element", &[0.2]), ("M.water", &[0.05, 0.1, 0.15])],
    );
    s.check(&json!({"M.element": 77.0}), &[("M.element", &[0.2])]);
    // An earlier start's values are not kept.
    s.check(
        &json!({"M.a": 0.1}),
        &[("M.water", &[0.1 * 0.01, 0.2 * 0.01, 0.3 * 0.01])],
    );
    let u: Vec<f64> = s.initial.with_defaults(&serde_json::Map::new()).unwrap();
    assert_eq!(u, s.u0);
}

/// One build for the plan, however many starts.
#[test]
fn the_program_is_built_once() {
    let s = columns("the_program_is_built_once", &DataOptions::default());
    let loaded = s.count();
    let with = |v: Value| s.initial.with_defaults(v.as_object().unwrap()).unwrap();
    with(json!({"M.plain": 1.0, "M.other": 3.0}));
    assert_eq!(s.count(), loaded, "no `ic` equation reads a value given");
    for i in 0..5 {
        with(json!({"M.a": f64::from(i), "M.rh": [1.0, 2.0, 3.0]}));
    }
    assert_eq!(s.count(), loaded + 1);
}

/// The program's build is one of the plan's: with the run's pass switches,
/// and in the plan's tally (D249).
#[test]
fn the_program_takes_the_pass_switches() {
    let data = DataOptions {
        passes: earthsci_ast::PassSwitches::parse("fuse=off").unwrap(),
        ..DataOptions::default()
    };
    let s = columns("switched", &data);
    s.check(&json!({"M.rh": [0.7, 0.8, 0.9]}), &[("M.element", &[0.8])]);
    let builds = s.builds.builds();
    let program = builds
        .iter()
        .find(|b| b.program && b.label == "initial state")
        .unwrap();
    assert!(!program.records.is_empty());
    let summary = s.builds.summary();
    let fuse = summary.passes.iter().find(|p| p.name == "fuse").unwrap();
    assert!(!fuse.on && fuse.builds == 0, "{summary}");
}

/// A value of another size is a build's error.
#[test]
fn a_value_of_another_size_is_refused() {
    let s = columns(
        "a_value_of_another_size_is_refused",
        &DataOptions::default(),
    );
    for values in [
        json!({"M.rh": [1.0, 2.0]}),
        json!({"M.plain": [1.0, 2.0]}),
        json!({"M.a": [1.0, 2.0]}),
    ] {
        let values = values.as_object().unwrap();
        let of = |r: Result<Vec<f64>, _>| -> String {
            let e: earthsci_integrator::Error = r.expect_err("a value of another size");
            e.to_string()
        };
        assert_eq!(
            of(s.initial.with_defaults(values)),
            of(s.initial.rebuilt(values))
        );
    }
}

/// `ic(x)` is a sum over a join of `k + offset` and the array `row_key`, a
/// constant or a parameter.
fn joined(name: &str, constant: bool) -> Start {
    let keys = json!([1.0, 2.0, 1.0, 3.0]);
    let row_key = match constant {
        true => json!({"type": "unknown", "shape": ["rows"]}),
        false => json!({"type": "parameter", "shape": ["rows"], "default": keys}),
    };
    let mut equations = vec![
        json!({"lhs": "want", "rhs": faq(json!({"op": "+", "args": ["k", "offset"]}))}),
        json!({"lhs": "total", "rhs": {"op": "faq", "args": [], "semiring": "sum_product",
            "output_idx": ["k"], "ranges": {"k": {"from": "lev"}, "r": {"from": "rows"}},
            "join": [{"on": [["want", "row_key"]]}], "expr": "rate"}}),
        json!({"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
            "rhs": faq(json!({"op": "*", "args": [-0.1, {"op": "index", "args": ["x", "k"]}]}))}),
        ic("x", json!("total")),
    ];
    if constant {
        let value = json!({"op": "const", "args": [], "value": keys});
        equations.push(json!({"lhs": "row_key", "rhs": value}));
    }
    start(
        name,
        json!({
            "x": {"type": "unknown", "shape": ["lev"]},
            "offset": {"type": "parameter", "default": 0.0},
            "rate": {"type": "parameter", "default": 1.5},
            "row_key": row_key,
            "want": {"type": "unknown", "shape": ["lev"]},
            "total": {"type": "unknown", "shape": ["lev"]},
        }),
        Value::Array(equations),
    )
}

/// A parameter that a join's key reads is fixed in the program's build: a run
/// that gives its own value takes the program, another one a build.
#[test]
fn a_value_the_program_holds_is_a_build() {
    let s = joined("fixed", true);
    assert_eq!(s.initial.no_program(), None);
    s.check(
        &json!({"M.rate": 2.0, "M.offset": 0.0}),
        &[("M.x", &[4.0, 2.0, 2.0])],
    );
    let before = s.count();
    let given = json!({"M.offset": 1.0});
    let u = s.initial.with_defaults(given.as_object().unwrap()).unwrap();
    assert_eq!(s.count(), before + 1, "a build");
    assert_eq!(u, [1.5, 1.5, 0.0]);

    // An array that is itself the key is no run-time input of a program.
    let s = joined("fixed_array", false);
    let why = s.initial.no_program().unwrap();
    assert!(why.contains("M.row_key"), "{why}");
    s.check(
        &json!({"M.row_key": [1.0, 1.0, 1.0, 2.0]}),
        &[("M.x", &[4.5, 1.5, 0.0])],
    );
}

/// The starts a program does not give are builds: an initialization system
/// (`ic(z) = ic(q) + 1`), where a run gives the state `q` another equation
/// reads, and an equation that gives some of a state's cells.
#[test]
fn other_starts_are_builds() {
    let s = start(
        "system",
        json!({
            "q": {"type": "unknown", "default": 2.0},
            "z": {"type": "unknown"},
        }),
        json!([
            decay("q"),
            decay("z"),
            ic(
                "z",
                json!({"op": "+", "args": [{"op": "ic", "args": ["q"]}, 1.0]})
            ),
        ]),
    );
    let why = s.initial.no_program().unwrap();
    assert!(why.contains("initialization system"), "{why}");
    s.check(&json!({"M.q": 5.0}), &[("M.q", &[5.0]), ("M.z", &[6.0])]);

    // A build leaves the cell an equation does not give at its default.
    let mut some = faq(json!({"op": "*", "args": ["a", "k"]}));
    some["ranges"]["k"] = json!([2, 3]);
    let template = json!({"op": "apply_expression_template", "args": [],
        "name": "some_cells", "bindings": {"v": "a"}});
    for (name, rhs) in [("some_cells", some), ("template", template)] {
        let s = start(
            name,
            json!({
                "x": {"type": "unknown", "shape": ["lev"], "default": 7.0},
                "a": {"type": "parameter", "default": 1.0},
            }),
            json!([
                {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                 "rhs": faq(json!({"op": "*", "args": [-0.1, {"op": "index", "args": ["x", "k"]}]}))},
                ic("x", rhs),
            ]),
        );
        let why = s.initial.no_program().unwrap();
        assert!(why.contains("no form known"), "{name}: {why}");
        s.check(&json!({"M.a": 2.0}), &[("M.x", &[7.0, 4.0, 6.0])]);
    }
}

/// An `ic` equation that reads a state's trajectory has no start: the same
/// refusal as before, when the model is planned or its plan loaded.
#[test]
fn an_equation_that_reads_a_state_is_refused() {
    let refused = std::panic::catch_unwind(|| {
        start(
            "reads_state",
            json!({
                "q": {"type": "unknown", "default": 2.0},
                "z": {"type": "unknown"},
            }),
            json!([decay("q"), decay("z"), ic("z", json!("q"))]),
        )
    });
    let e = refused.err().expect("refused");
    let e = e.downcast_ref::<String>().unwrap();
    assert!(e.contains("ic_reads_state"), "{e}");
}
