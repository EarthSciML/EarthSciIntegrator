//! What the key of a kept Jacobian holds in a grouped subcycle's group
//! (`tolerance.reuse_jacobian`, spec/methods.md §18.3, D219, D289): the
//! elements the group's nodes write and the parameters its sequences set or
//! its maps write. One test runs models because the counts are process-wide.

use earthsci_integrator::leaf::jacobian_reuse_stats;
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::profile;
use earthsci_integrator::schedule::{GroupRun, RunSpec, SNode};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options, PlanError};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[test]
fn group_run_can_be_constructed_outside_the_crate() {
    let _ = GroupRun {
        child: SNode::Leaf {
            id: "x".into(),
            idx: 0,
        },
        cells: vec![1].into(),
        err: vec![0],
        abstol: vec![],
        named_abstol: None,
        skipped: vec![],
        leaves: vec![0],
        writes: Some(vec![0]),
        cost: Default::default(),
    };
}

/// The two ways a parameter changes inside a subcycle, both refused with
/// `group`: the key then holds no parameter (D289).
const NOT_IN_GROUPS: [&str; 2] = ["increment", "parameter"];

/// The end state's bits, the Jacobians formed and reused, and the copies of
/// the domain's length made for keys: how many and their bytes.
type Outcome = (Vec<u64>, (u64, u64), (u64, u64));

/// `x[i]' = -(c[i] + <by>) x[i]` over `n` boxes by a Rosenbrock leaf after
/// the nodes `before` of the subcycle's child, one group per box with
/// `group`. Other variables: `y' = 1 - 1`, its terms two operators;
/// `far[i]' = 1`, advanced outside the subcycle; `w[i]`, constant between
/// maps; and the parameters `dy` and `r`. `h` is the length of a map's node.
fn inputs(case: &str, by: Value, before: &Value, n: usize, reuse: bool, group: bool) -> PathBuf {
    let ix = |v: &str| json!({"op": "index", "args": [v, "i"]});
    let faq = |expr: Value| {
        json!({"op": "faq", "args": [], "output_idx": ["i"],
            "ranges": {"i": {"from": "cell"}}, "expr": expr})
    };
    let d = |v: &str| json!({"op": "D", "args": [v], "wrt": "t"});
    let field =
        |value: f64| json!({"type": "unknown", "shape": ["cell"], "default": vec![value; n]});
    let model = json!({
        "esm": "1.3.0",
        "metadata": {"name": "reuse_key_at_group"},
        "index_sets": {"cell": {"kind": "interval", "size": n}},
        "models": {"Back": {
            "variables": {"one": {"type": "parameter", "default": 1.0}}, "equations": []
        }, "Box": {
            "variables": {
                "x": field(1.0), "y": {"type": "unknown", "default": 0.0}, "w": field(0.0), "far": field(0.0),
                "c": {"type": "parameter", "shape": ["cell"],
                    "default": (1..=n).map(|i| 0.5 * i as f64).collect::<Vec<_>>()},
                "dy": {"type": "parameter", "default": 0.0},
                "r": {"type": "parameter", "default": 0.0},
                "h": {"type": "parameter", "default": 0.0},
                "length": {"type": "unknown", "shape": ["cell"]},
                "rate": {"type": "unknown"}
            },
            "equations": [
                {"lhs": d("x"), "rhs": faq(json!({"op": "*", "args": [-1,
                    {"op": "+", "args": [ix("c"), by]}, ix("x")]}))},
                {"lhs": d("y"), "rhs": 1},
                {"lhs": d("w"), "rhs": faq(json!(0))},
                {"lhs": d("far"), "rhs": faq(json!(1))},
                {"lhs": "length", "rhs": faq(json!("h"))},
                {"lhs": "rate", "rhs": {"op": "*", "args": [2, "h"]}}
            ]
        }},
        "coupling": [{"type": "couple", "systems": ["Back", "Box"], "connector": {"equations": [
            {"from": "Back.one", "to": "Box.y", "transform": "additive",
             "expression": {"op": "*", "args": [-1, "Back.one"]}}
        ]}}],
        "solver": {"time_span": {"start": 0, "end": 2}}
    });
    let mut decay = json!({"leaf": "decay", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
        "control": {"dt_scope": "global"}});
    if case == "increment" {
        decay["uses_increment"] = json!([{"from": "growth", "states": {"Box.dy": "Box.y"}}]);
    }
    let mut child = before.as_array().unwrap().clone();
    child.push(decay);
    let map =
        |target: &str, source: &str| json!({"map": {target: source}, "bind_dt": {"Box.h": "node"}});
    let mut operators = json!({
        "decay": {"select": {"variables": "Box.x"}},
        "grow": {"select": {"variables": "Box.y", "terms": ["Box"]}},
        "shrink": {"select": {"terms": ["coupling:0"]}},
        "keep": {"select": {"variables": ["Box.w", "Box.far"]}}
    });
    match case {
        "own map" => operators["set"] = map("Box.w", "Box.length"),
        "parameter" => operators["set"] = map("Box.r", "Box.rate"),
        _ => {}
    }
    let leaf = |op: &str| json!({"leaf": op, "alg": "ForwardEuler", "dt": "step"});
    let mut config = json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": operators,
        "step": {"dt": 1},
        "schedule": {"sequence": [
            leaf("keep"),
            {"id": "groups", "subcycle": {"sequence": child},
             "tolerance": {"reltol": 1e-4, "abstol": 1e-7, "reuse_jacobian": reuse}}
        ]}
    });
    let nodes = config["schedule"]["sequence"].as_array_mut().unwrap();
    if group {
        nodes[1]["group"] = json!(["cell"]);
    }
    if case != "increment" {
        nodes.insert(0, leaf("grow"));
        nodes.insert(1, leaf("shrink"));
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("reuse_key_at_group")
        .join(format!("{case}-{n}-{reuse}-{group}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model).unwrap()).unwrap();
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    dir
}

/// Plans and runs [`inputs`], one group per box where that is allowed.
fn run(case: &str, by: Value, before: &Value, n: usize, reuse: bool) -> Outcome {
    let group = !NOT_IN_GROUPS.contains(&case);
    let dir = inputs(case, by, before, n, reuse, group);
    let out = dir.join("plan");
    plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.set_threads(1);
    let from = jacobian_reuse_stats();
    profile::reset();
    profile::set_enabled(true);
    let run = spec
        .forward(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{case}: {e}"));
    profile::set_enabled(false);
    let to = jacobian_reuse_stats();
    if case == "constant" && reuse {
        // Each formation copies just this cell's x and no parameters.
        assert_eq!(profile::jacobian_key_elements(), to.0 - from.0, "{n} boxes");
    }
    let copies = profile::domain_copies()
        .into_iter()
        .find(|c| c.0 == "a kept Jacobian's key")
        .map_or((0, 0), |c| (c.1, c.2));
    let end = &run.outputs.last().unwrap().1;
    (
        end.iter().map(|x| x.to_bits()).collect(),
        (to.0 - from.0, to.1 - from.1),
        copies,
    )
}

#[test]
fn the_key_holds_what_can_differ_in_the_group_and_no_more() {
    let ix = |v: &str| json!({"op": "index", "args": [v, "i"]});
    // The whole step and the first half of a trial start at one point, so
    // the first reuses the second's Jacobian. In each of these a node before
    // the leaf writes something that depends on the step's length, so the
    // two differ, by that alone, and nothing may be reused.
    let step = |id: &str, op: &str| {
        json!({"leaf": op, "id": id, "alg": "ForwardEuler", "dt": "step",
            "control": {"dt_scope": "global"}})
    };
    let there_and_back = json!([step("growth", "grow"), step("decline", "shrink")]);
    let changing = [
        // An increment of a state that another leaf has taken back since.
        ("increment", json!("dy"), there_and_back),
        // The group's element of a state the leaf does not solve.
        ("own map", ix("w"), json!([{"map": "set"}])),
        // A parameter a map writes.
        ("parameter", json!("r"), json!([{"map": "set"}])),
    ];
    for (case, by, before) in changing {
        if NOT_IN_GROUPS.contains(&case) {
            let dir = inputs(case, by.clone(), &before, 4, true, true);
            let planned = plan(&dir.join("run.json"), &Options::default(), &AstDiffBands);
            let Err(PlanError::Refused(refusal)) = planned else {
                panic!("{case}: allowed with `group`: {:?}", planned.err());
            };
            assert_eq!(refusal.code, "subcycle_group_invalid", "{case}");
        }
        let (without, ..) = run(case, by.clone(), &before, 4, false);
        let (with, (formed, reused), _) = run(case, by, &before, 4, true);
        println!("{case}: {formed} formed, {reused} reused");
        assert_eq!(with, without, "{case}");
        assert!(formed > 0 && reused == 0, "{case}: {reused} reused");
    }

    // A state the group only reads is a constant of it: it changes between
    // the subcycle's invocations, and is no part of the key.
    for n in [4, 16] {
        let (without, ..) = run("constant", ix("far"), &json!([]), n, false);
        let (with, (formed, reused), copies) = run("constant", ix("far"), &json!([]), n, true);
        println!("constant, {n} boxes: {formed} formed, {reused} reused");
        assert_eq!(with, without);
        assert!(reused > 0 && formed < 3 * reused, "{formed}, {reused}");
        assert_eq!(copies, (0, 0), "{n} boxes");
    }
}
