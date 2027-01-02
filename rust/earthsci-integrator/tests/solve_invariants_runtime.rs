//! The solve-invariant observeds (spec/plan.md §6.13, D251): a plan whose
//! solves read observeds that read none of their unknowns gives the bits of
//! the same plan without the pass, and evaluates the invariant document
//! once per invocation of a solve.

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::planned::{invariant_evaluations, load_plan_with};
use earthsci_integrator::schedule::{ForwardRun, NodeRounds, RunSpec};
use earthsci_integrator::tape::TapeRecord;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::plan::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;

static PROFILE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn faq(expr: Value) -> Value {
    json!({"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "k"}}, "expr": expr})
}

fn ix(x: &str) -> Value {
    json!({"op": "index", "args": [x, "i"]})
}

/// A column of three cells: `x` decays, and the unknown `z` solves
/// `q z + z^3 - s b = 0` with `q = exp(x) c` (invariant: it reads `x` and a
/// parameter) and `s = cap x` (not invariant when a recovery scales `cap`).
fn model() -> Value {
    json!({
        "esm": "2.1.0",
        "metadata": {"name": "solve_invariants"},
        "index_sets": {"k": {"kind": "interval", "size": 3}},
        "models": {"Box": {
            "variables": {
                "x": {"type": "unknown", "shape": ["k"], "default": [0.1, 0.5, 1.0]},
                "z": {"type": "unknown", "shape": ["k"], "default": 0.5},
                "c": {"type": "parameter", "default": 1.25},
                "cap": {"type": "parameter", "default": 1.0},
                "b": {"type": "parameter", "shape": ["k"], "default": [1.0, 2.0, 3.0]},
                "q": {"type": "unknown", "shape": ["k"]},
                "s": {"type": "unknown", "shape": ["k"]}
            },
            "equations": [
                {"lhs": faq(json!({"op": "D", "args": [ix("x")], "wrt": "t"})),
                 "rhs": faq(json!({"op": "*", "args": [-0.5, ix("x")]}))},
                {"lhs": "q", "rhs": faq(json!({"op": "*", "args": [{"op": "exp", "args": [ix("x")]}, "c"]}))},
                {"lhs": "s", "rhs": faq(json!({"op": "*", "args": ["cap", {"op": "+", "args": [1.0, ix("x")]}]}))},
                {"lhs": faq(json!({"op": "-", "args": [
                    {"op": "+", "args": [{"op": "*", "args": [ix("q"), ix("z")]}, {"op": "^", "args": [ix("z"), 3]}]},
                    {"op": "*", "args": [ix("s"), ix("b")]}]})),
                 "rhs": 0.0}
            ]
        }},
        "solver": {"time_span": {"start": 0, "end": 1}}
    })
}

fn config(method: Value) -> Value {
    json!({
        "esm_integrator": "0.1.0",
        "operators": {"eq": {"select": {"variables": ["Box.z"]}}},
        "step": {"dt": 0.25},
        "schedule": {"sequence": [
            {"leaf": "default_pointwise", "alg": "ForwardEuler", "dt": "step"},
            {"solve": "eq", "unknowns": ["Box.z"], "method": method}
        ]}
    })
}

/// Plans `model` with `config`, the pass on and off; each plan's operator
/// `eq` entry and its run.
fn both(name: &str, model: &Value, config: &Value) -> Vec<(Value, ForwardRun<f64>, usize)> {
    both_with(name, model, config, &DataOptions::default())
}

/// [`both`], the plans loaded with `data`.
fn both_with(
    name: &str,
    model: &Value,
    config: &Value,
    data: &DataOptions,
) -> Vec<(Value, ForwardRun<f64>, usize)> {
    both_of(name, model, config, data, "eq")
}

/// [`both_with`], each plan's operator `op` entry.
fn both_of(
    name: &str,
    model: &Value,
    config: &Value,
    data: &DataOptions,
    op: &str,
) -> Vec<(Value, ForwardRun<f64>, usize)> {
    [true, false]
        .into_iter()
        .map(|on| run_case(name, model, config, data, op, on))
        .collect()
}

fn run_case(
    name: &str,
    model: &Value,
    config: &Value,
    data: &DataOptions,
    op: &str,
    on: bool,
) -> (Value, ForwardRun<f64>, usize) {
    run_case_by(
        name,
        model,
        config,
        data,
        op,
        Some(on),
        NodeRounds::default(),
    )
}

/// [`run_case`] with the pass's switch as given: `None` leaves it out.
fn run_case_by(
    name: &str,
    model: &Value,
    config: &Value,
    data: &DataOptions,
    op: &str,
    on: Option<bool>,
    rounds: NodeRounds,
) -> (Value, ForwardRun<f64>, usize) {
    try_case(name, model, config, data, op, on, rounds)
        .unwrap_or_else(|e| panic!("{name}: forward: {e}"))
}

/// [`run_case_by`], or the error the run ends with.
fn try_case(
    name: &str,
    model: &Value,
    config: &Value,
    data: &DataOptions,
    op: &str,
    on: Option<bool>,
    rounds: NodeRounds,
) -> Result<(Value, ForwardRun<f64>, usize), String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("solve_invariants_runtime")
        .join(format!("{name}_{on:?}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
    let mut rc = config.clone();
    rc["model"] = json!("model.esm");
    if let Some(on) = on {
        rc["passes"]["solve_invariants"] = json!(on);
    }
    std::fs::write(dir.join("case.run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(
        &dir.join("case.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir.join("plan")))
    .unwrap_or_else(|e| panic!("{name}: plan: {e}"));
    let pj: Value =
        serde_json::from_slice(&std::fs::read(dir.join("plan/plan.json")).unwrap()).unwrap();
    let data = DataOptions {
        model: Some(dir.join("model.esm")),
        ..data.clone()
    };
    let lp =
        load_plan_with::<f64>(&dir.join("plan"), &data).unwrap_or_else(|e| panic!("load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.set_node_rounds(rounds);
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .map_err(|e| e.to_string())?;
    let n = invariant_evaluations(&spec.problem.operators);
    Ok((pj["operators"][op].clone(), run, n))
}

fn recover_of(run: &ForwardRun<f64>) -> Vec<Vec<String>> {
    run.tape
        .records
        .iter()
        .filter_map(|r| match r {
            TapeRecord::Solve { recover, .. } => Some(recover.clone()),
            _ => None,
        })
        .collect()
}

/// Newton: `Box.q` is invariant, `Box.s` too (no recovery scales `cap`);
/// the bits are the plan's without the pass. The pass is on when the run
/// config leaves its switch out (spec/run-config.md §7.6).
#[test]
fn newton_reads_invariant_observeds() {
    let config = config(json!({"newton": {}, "converged": {"residual": 1e-13}, "maxiter": 50}));
    let runs = both("newton", &model(), &config);
    let by_default = run_case_by(
        "newton",
        &model(),
        &config,
        &DataOptions::default(),
        "eq",
        None,
        NodeRounds::default(),
    );
    assert_eq!(by_default.0, runs[0].0);
    assert_eq!(by_default.1.outputs, runs[0].1.outputs);
    assert_eq!(by_default.2, runs[0].2);
    assert_eq!(runs[0].0["invariant"], json!(["Box.q", "Box.s"]));
    assert!(runs[1].0.get("invariant").is_none());
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
    assert!(!runs[0].1.outputs.is_empty());
    // One evaluation per invocation: four steps, one solve each.
    let solves = recover_of(&runs[0].1).len();
    assert_eq!(solves, 4);
    assert_eq!(runs[0].2, solves);
    assert_eq!(runs[1].2, 0);
}

/// Reading q[1] in every group would evaluate the invariant producer over
/// the whole domain once per group. Check the producer's cell count on two
/// grids, alongside a local read that evaluates exactly one cell per group.
#[test]
fn grouped_invariants_only_produce_at_cells() {
    use earthsci_integrator::profile;

    let _profile = PROFILE.lock().unwrap();
    let mut cfg = config(json!({"newton": {}, "converged": {"residual": 1e-13}}));
    cfg["operators"]["counted"] = cfg["operators"]["eq"].take();
    cfg["operators"].as_object_mut().unwrap().remove("eq");
    let mut solve = cfg["schedule"]["sequence"][1].take();
    solve["solve"] = json!("counted");
    cfg["schedule"]["sequence"][1] = json!({
        "subcycle": solve, "group": ["k"], "limits": [{"max": 0.25}]
    });
    for n in [3, 6] {
        for local in [true, false] {
            let mut m = model();
            m["index_sets"]["k"]["size"] = json!(n);
            let b = &mut m["models"]["Box"];
            b["variables"]["x"]["default"] = json!(0.1);
            b["variables"]["b"]["default"] = json!(1.0);
            let q = if local {
                ix("q")
            } else {
                json!({"op": "index", "args": ["q", 1]})
            };
            b["equations"][3] = json!({
                "lhs": faq(json!({"op": "-", "args": [ix("z"), q]})), "rhs": 0.0
            });
            profile::reset();
            profile::set_enabled(true);
            let runs = both_of(
                &format!("grouped_{local}_{n}"),
                &m,
                &cfg,
                &DataOptions::default(),
                "counted",
            );
            profile::set_enabled(false);
            let report = profile::report();
            let cells: u64 = report["documents"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|d| d["document"] == "counted.invariant")
                .map(|d| {
                    if d["at"] == "domain" {
                        d["evaluations"].as_u64().unwrap() * n
                    } else {
                        d["served"].as_u64().unwrap()
                    }
                })
                .sum();
            assert_eq!(cells, if local { 4 * n } else { 0 });
            assert_eq!(runs[0].0.get("invariant").is_some(), local);
            assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
            assert_eq!(runs[0].1.final_state(), runs[1].1.final_state());
        }
    }
}

#[cfg(feature = "esio")]
#[test]
fn grouped_invariant_is_the_only_reader_of_forcing() {
    let inventory =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys/data_monthly");
    let source: Value =
        serde_json::from_slice(&std::fs::read(inventory.join("inventory.esm")).unwrap()).unwrap();
    let mut m = model();
    m["data_sources"] = source["data_sources"].clone();
    m["data_sources"]["Inventory"]["source"] = json!({
        "url_template": format!("{}/inv_point_{{date:%Y%m}}.nc", inventory.display())
    });
    m["domain"] = json!({"temporal": {"reference_time": "2016-01-01T00:00:00Z"}});
    let end = 32 * 86400;
    m["solver"]["time_span"]["end"] = json!(end);
    let b = &mut m["models"]["Box"];
    b["variables"]["temperature"] = source["models"]["Inv"]["variables"]["E"].clone();
    b["variables"]["temperature"]["shape"] = json!(["k"]);
    b["equations"][0]["rhs"] = faq(json!(0.0));
    b["equations"][1]["rhs"] = faq(ix("temperature"));
    b["equations"][3] = json!({
        "lhs": faq(json!({"op": "-", "args": [ix("z"), ix("q")]})), "rhs": 0.0
    });

    let mut cfg = config(json!({"newton": {}, "converged": {"residual": 1e-13}}));
    cfg["step"] = json!({"limits": [{"max": end}], "hit": ["forcing_refresh"]});
    let solve = cfg["schedule"]["sequence"][1].take();
    cfg["schedule"]["sequence"][1] = json!({
        "subcycle": solve, "group": ["k"], "limits": [{"max": end}]
    });
    let data = DataOptions {
        cache_dir: Some(Path::new(env!("CARGO_TARGET_TMPDIR")).join("invariant-forcing-cache")),
        ..Default::default()
    };
    let runs = both_with("invariant_only_forcing", &m, &cfg, &data);
    assert_eq!(runs[0].0["invariant"], json!(["Box.q"]));
    assert_eq!(runs[0].1.final_state(), runs[1].1.final_state());
    for (_, run, _) in runs {
        assert!(run.tape.records.iter().any(|r| matches!(
            r, TapeRecord::Macro { t, .. } if *t == 31.0 * 86400.0
        )));
    }
}

/// The rule of D269: an observed whose definition reads another cell along
/// a set of the group is not invariant for a solve in that group: `q`
/// reads `x` at the first cell. Without the group it is; both give the
/// plan's bits without the pass.
#[test]
fn a_definition_reading_another_cell_is_not_invariant_in_a_group() {
    let mut m = model();
    m["models"]["Box"]["equations"][1] = json!({
        "lhs": "q",
        "rhs": faq(json!({"op": "*", "args": [
            {"op": "exp", "args": [{"op": "index", "args": ["x", 1]}]}, ix("x"), "c"]}))
    });
    let method = json!({"newton": {}, "converged": {"residual": 1e-13}, "maxiter": 50});
    let plain = both("rule_plain", &m, &config(method.clone()));
    assert_eq!(plain[0].0["invariant"], json!(["Box.q", "Box.s"]));
    assert_eq!(plain[0].1.outputs, plain[1].1.outputs);
    let mut cfg = config(method);
    let solve = cfg["schedule"]["sequence"][1].take();
    cfg["schedule"]["sequence"][1] = json!({
        "subcycle": solve, "group": ["k"], "limits": [{"max": 0.25}]
    });
    let grouped = both("rule_grouped", &m, &cfg);
    assert!(grouped[0].0.get("invariant").is_none());
    assert_eq!(grouped[0].1.outputs, grouped[1].1.outputs);
}

/// A read of another cell counts also through a second observed's
/// definition: `q` reads `x` at the first cell through `r`, and `s` reads it
/// itself beside `p`, which reads its own cell. Without the group the solve
/// holds `q` and `s`. In it neither may be held, and the residual that still
/// reads another cell has no program at cells, so `p` is not held either.
/// All give the plan's bits without the pass.
#[test]
fn a_definition_reading_another_cell_through_a_second_is_not_invariant_in_a_group() {
    let mut m = model();
    let first = json!({"op": "index", "args": ["x", 1]});
    let b = &mut m["models"]["Box"];
    for name in ["p", "r"] {
        b["variables"][name] = json!({"type": "unknown", "shape": ["k"]});
    }
    b["equations"][1]["rhs"] = faq(json!({"op": "+", "args": ["c", ix("r")]}));
    b["equations"][2]["rhs"] = faq(json!({"op": "*", "args": [first, ix("p")]}));
    for (name, args) in [("p", json!(["c", ix("x")])), ("r", json!([first, ix("x")]))] {
        let eq = json!({"lhs": name, "rhs": faq(json!({"op": "*", "args": args}))});
        b["equations"].as_array_mut().unwrap().push(eq);
    }
    let method = json!({"newton": {}, "converged": {"residual": 1e-13}, "maxiter": 50});
    let plain = both("below_plain", &m, &config(method.clone()));
    assert_eq!(plain[0].0["invariant"], json!(["Box.q", "Box.s"]));
    assert_eq!(plain[0].1.outputs, plain[1].1.outputs);
    let mut cfg = config(method);
    let solve = cfg["schedule"]["sequence"][1].take();
    cfg["schedule"]["sequence"][1] = json!({
        "subcycle": solve, "group": ["k"], "limits": [{"max": 0.25}]
    });
    let grouped = both("below_grouped", &m, &cfg);
    assert!(grouped[0].0.get("invariant").is_none());
    assert_eq!(grouped[0].1.outputs, grouped[1].1.outputs);
}

/// `toy_subcycle_groups` (spec/toy-problems.md), its residual reading an
/// observed of its own cell (of a parameter and `t`: one that read a state
/// would put the residual in that state's operator's selection), under
/// limits and under a tolerance: the solve
/// in each group reads its invariant observed, evaluated at the group's
/// cells once per invocation, and the bits are the plan's without the
/// pass (D269).
#[test]
fn toy_subcycle_groups_with_invariant_observeds() {
    let toys = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance");
    let mut m: Value =
        serde_json::from_slice(&std::fs::read(toys.join("toys/subcycle_groups.esm")).unwrap())
            .unwrap();
    let b = &mut m["models"]["Box"];
    b["variables"]["r"] = json!({"type": "unknown", "shape": ["cell"]});
    b["equations"][0]["lhs"]["expr"]["args"][1] = ix("r");
    b["equations"].as_array_mut().unwrap().push(json!({
        "lhs": "r",
        "rhs": {"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}},
                "expr": {"op": "*", "args": [ix("c"),
                    {"op": "+", "args": [1.0, {"op": "*", "args": [0.01, "t"]}]}]}}
    }));
    for case in ["limits", "tolerance"] {
        let mut rc: Value = serde_json::from_slice(
            &std::fs::read(toys.join(format!(
                "plans/fixtures/toy_subcycle_groups/{case}.run.json"
            )))
            .unwrap(),
        )
        .unwrap();
        rc.as_object_mut().unwrap().remove("description");
        let runs = both_of(
            &format!("toy_subcycle_groups_{case}"),
            &m,
            &rc,
            &DataOptions::default(),
            "alg",
        );
        assert_eq!(runs[0].0["invariant"], json!(["Box.r"]), "{case}");
        assert!(runs[0].2 > 0, "{case}");
        assert_eq!(runs[0].1.outputs, runs[1].1.outputs, "{case}");
        assert_eq!(runs[0].1.final_state(), runs[1].1.final_state(), "{case}");
    }
}

/// The crash the chem column met with the pass on (D269). A relaxation
/// whose frozen residual gives its residual (D245) takes its frozen
/// observeds alone from a program cut from the residual down to them; with
/// `relax.group`, a pass after some block has stopped evaluates that
/// program at the cells of the blocks still taking passes (D190), and a
/// snap there evaluates it again for the capacity and stop observeds. Here
/// the snap observed `Salt.small` reads the invariant observed `Salt.Kt`,
/// which nothing else the cut keeps reads; cell 3 stops on pass 4 and cell
/// 2, which starts with 80% of its total as solid, snaps later. The cut
/// program must hold `Salt.Kt` as a state the runtime fills, not as an
/// input that an evaluation at cells has no values for ("`aux` does not
/// fit the program" before the fix).
#[test]
fn a_snap_at_cells_reads_an_invariant_observed_through_the_cut() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax");
    let mut m: Value =
        serde_json::from_slice(&std::fs::read(fixture.join("model.esm")).unwrap()).unwrap();
    let cell = |e: Value| json!({"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}}, "expr": e});
    let salt = &mut m["models"]["Salt"];
    salt["variables"]["E0"]["default"] = json!([0.0, 0.8, 0.0]);
    salt["variables"]["Kt"] = json!({"type": "unknown", "shape": ["cell"]});
    // `small`'s "under 1% of the total" reads Kt = T (1 + 0.001 t).
    let under = &mut salt["equations"][4]["rhs"]["expr"]["args"][0]["args"][2]["args"][1];
    assert_eq!(under["args"][1], json!({"op": "index", "args": ["T", "i"]}));
    under["args"][1] = json!({"op": "index", "args": ["Kt", "i"]});
    salt["equations"].as_array_mut().unwrap().push(
        json!({"lhs": "Kt", "rhs": cell(json!({"op": "*", "args": [
        {"op": "index", "args": ["T", "i"]},
        {"op": "+", "args": [1.0, {"op": "*", "args": [0.001, "t"]}]}]}))}),
    );
    let mut rc: Value =
        serde_json::from_slice(&std::fs::read(fixture.join("relax.run.json")).unwrap()).unwrap();
    rc.as_object_mut().unwrap().remove("description");
    rc["schedule"]["method"]["relax"]["group"] = json!(["cell"]);
    let runs = both_of("snap_at_cells", &m, &rc, &DataOptions::default(), "salt");
    assert_eq!(runs[0].0["invariant"], json!(["Salt.Kt"]));
    assert_eq!(runs[0].0["frozen_gives_residual"], json!(true));
    assert!(runs[0].2 > 0);
    // Cell 2 snapped to its lower bound.
    assert_eq!(runs[0].1.final_state()[1], 0.0);
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
    assert_eq!(runs[0].1.final_state(), runs[1].1.final_state());
}

/// `regime_jump` (spec/toy-problems.md) with a solve leading its grouped
/// subcycle with a tolerance, whose residual reads an observed of its own
/// cell: the bits are the plan's without the pass (D269).
#[test]
fn regime_jump_with_a_grouped_tolerance_solve() {
    let toys = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys");
    let mut m: Value =
        serde_json::from_slice(&std::fs::read(toys.join("regime_jump.esm")).unwrap()).unwrap();
    let b = &mut m["models"]["Box"];
    b["variables"]["y"] = json!({"type": "unknown", "shape": ["cell"], "default": 0.5});
    b["variables"]["ky"] = json!({"type": "unknown", "shape": ["cell"]});
    let cell = |e: Value| json!({"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}}, "expr": e});
    let eqs = b["equations"].as_array_mut().unwrap();
    eqs.push(
        json!({"lhs": "ky", "rhs": cell(json!({"op": "*", "args": [ix("k"),
        {"op": "+", "args": [1.0, {"op": "*", "args": [0.01, "t"]}]}]}))}),
    );
    eqs.push(json!({
        "lhs": cell(json!({"op": "-", "args": [
            {"op": "+", "args": [ix("y"), {"op": "^", "args": [ix("y"), 3]}]}, ix("ky")]})),
        "rhs": 0.0
    }));
    let rc = json!({
        "esm_integrator": "0.1.0",
        "operators": {
            "dyn": {"select": {"variables": ["Box.x", "Box.z"]}},
            "alg": {"select": {"variables": ["Box.y"]}},
            "expel": {"map": {"Box.z": "Box.z_kept"}}
        },
        "step": {"dt": 4},
        "schedule": {"sequence": [{
            "id": "trials",
            "subcycle": {"sequence": [
                {"id": "y_solve", "solve": "alg", "unknowns": ["Box.y"],
                 "method": {"newton": {}, "converged": {"residual": 1e-12}, "maxiter": 50}},
                {"leaf": "dyn", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu",
                 "control": {"dt_scope": "global"}},
                {"map": "expel"}
            ]},
            "group": ["cell"],
            "after": "y_solve",
            "limits": [{"max": 1.0}],
            "resolution": "none",
            "tolerance": {"reltol": 1e-4, "abstol": 1e-8, "hold": ["Box.poor"], "locate": ["Box.poor"]}
        }]}
    });
    let runs = both_of("regime_jump", &m, &rc, &DataOptions::default(), "alg");
    assert_eq!(runs[0].0["invariant"], json!(["Box.ky"]));
    assert!(runs[0].2 > 0);
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
    assert_eq!(runs[0].1.final_state(), runs[1].1.final_state());
}

/// D269: a plan whose readers read their invariant observeds from the data
/// source of D251's plans was written by an older planner; it is refused
/// at load, never run with the values unfilled.
#[test]
fn a_plan_with_the_former_invariant_source_is_refused() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("solve_invariants_runtime")
        .join("former_source");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&model()).unwrap()).unwrap();
    let mut rc = config(json!({"newton": {}, "converged": {"residual": 1e-13}, "maxiter": 50}));
    rc["model"] = json!("model.esm");
    rc["passes"] = json!({"solve_invariants": true});
    std::fs::write(dir.join("case.run.json"), serde_json::to_vec(&rc).unwrap()).unwrap();
    plan(
        &dir.join("case.run.json"),
        &Options::default(),
        &AstDiffBands,
    )
    .and_then(|p| p.write(&dir.join("plan")))
    .unwrap();
    load_plan_with::<f64>(&dir.join("plan"), &DataOptions::default()).unwrap();
    let path = dir.join("plan/derived/eq.residual.esm");
    let mut doc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    doc["data_sources"] = json!({"esm_integrator_invariant": {
        "kind": "static", "source": {"url_template": "{esm_integrator_invariant}"}}});
    std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
    let err = load_plan_with::<f64>(&dir.join("plan"), &DataOptions::default())
        .err()
        .expect("a plan of an older planner is refused")
        .to_string();
    assert!(
        err.contains("older planner") && err.contains("planned again"),
        "{err}"
    );
}

/// A relax solve evaluated at cells (by `relax.group`, and inside a grouped
/// subcycle, where its bounds' observeds are evaluated at the group's cells
/// too), whose frozen residual
/// gives the residual (D245) and reads an invariant observed: the cut
/// program of the frozen observeds writes the invariant states, so its
/// evaluation at cells takes them (D269), and the bits are the plan's
/// without the pass, both where every solve is evaluated by itself and where
/// its cells are lanes of shared calls. `box_relax`, its saturation amount `Kt = K (1 + t/1000)`.
#[test]
fn relax_at_cells_reads_invariant_observeds() {
    use earthsci_integrator::profile;

    let _profile = PROFILE.lock().unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax");
    let mut m: Value =
        serde_json::from_slice(&std::fs::read(fixture.join("model.esm")).unwrap()).unwrap();
    let cell = |e: Value| json!({"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}}, "expr": e});
    let salt = &mut m["models"]["Salt"];
    salt["variables"]["Kt"] = json!({"type": "unknown", "shape": ["cell"]});
    salt["equations"][1]["rhs"]["expr"]["args"][1] = json!({"op": "index", "args": ["Kt", "i"]});
    salt["equations"].as_array_mut().unwrap().push(
        json!({"lhs": "Kt", "rhs": cell(json!({"op": "*", "args": [
        {"op": "index", "args": ["K", "i"]},
        {"op": "+", "args": [1.0, {"op": "*", "args": [0.001, "t"]}]}]}))}),
    );
    let mut rc: Value =
        serde_json::from_slice(&std::fs::read(fixture.join("relax.run.json")).unwrap()).unwrap();
    rc.as_object_mut().unwrap().remove("description");
    let mut by_relax = rc.clone();
    by_relax["schedule"]["method"]["relax"]["group"] = json!(["cell"]);
    let mut grouped = rc.clone();
    let solve = grouped["schedule"].take();
    grouped["schedule"] = json!({"subcycle": solve, "group": ["cell"], "limits": [{"max": 1.0}]});
    // Cell 1 starts at equilibrium. Cell 2 starts just above the snap
    // threshold and crosses it on the first pass. At the resulting snap,
    // cell 3 still takes a step with a capacity that reads Kt.
    let mut late_snap = m.clone();
    late_snap["models"]["Salt"]["equations"].as_array_mut().unwrap().push(
        json!({"lhs": "capacity", "rhs": cell(json!({"op": "+", "args": [ix("L"), ix("Kt")]}))}),
    );
    late_snap["models"]["Salt"]["variables"]["capacity"] =
        json!({"type": "unknown", "shape": ["cell"]});
    by_relax["schedule"]["method"]["relax"]["capacity"]["Salt.E"] = json!("Salt.capacity");
    late_snap["models"]["Salt"]["variables"]["E0"]["default"] = json!([6.0, 0.011, 0.0]);
    for (name, rc, m, rounds, at) in [
        (
            "relax_cells",
            &by_relax,
            &late_snap,
            NodeRounds::Off,
            "cells",
        ),
        (
            "relax_lanes",
            &by_relax,
            &late_snap,
            NodeRounds::Direct,
            "lanes",
        ),
        ("relax_grouped", &grouped, &m, NodeRounds::Off, ""),
        ("relax_grouped_lanes", &grouped, &m, NodeRounds::Direct, ""),
    ] {
        let data = DataOptions::default();
        profile::reset();
        profile::set_enabled(true);
        let on = run_case_by(name, m, rc, &data, "salt", Some(true), rounds);
        profile::set_enabled(false);
        if !at.is_empty() {
            assert!(profile::report()["documents"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["document"] == "salt.frozen_residual" && d["at"] == at));
        }
        let runs = [
            on,
            run_case_by(name, m, rc, &data, "salt", Some(false), rounds),
        ];
        assert_eq!(runs[0].0["invariant"], json!(["Salt.Kt"]), "{name}");
        assert_eq!(runs[0].0["frozen_gives_residual"], json!(true), "{name}");
        assert!(runs[0].2 > 0, "{name}");
        assert_eq!(runs[0].1.outputs, runs[1].1.outputs, "{name}");
        assert_eq!(runs[0].1.final_state(), runs[1].1.final_state(), "{name}");
    }
}

/// An invariant observed that is not a number in one cell, and one that reads
/// past its table there, end the run as they do without the pass: each cell's
/// solve is a group of its own, evaluated by itself or as a lane of shared
/// calls, and the values the others are handed are not that cell's.
#[test]
fn a_fault_of_an_invariant_observed_is_the_run_s_without_the_pass() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax");
    let mut m: Value =
        serde_json::from_slice(&std::fs::read(fixture.join("model.esm")).unwrap()).unwrap();
    let salt = &mut m["models"]["Salt"];
    salt["variables"]["Kt"] = json!({"type": "unknown", "shape": ["cell"]});
    salt["equations"][1]["rhs"]["expr"]["args"][1] = ix("Kt");
    let mut rc: Value =
        serde_json::from_slice(&std::fs::read(fixture.join("relax.run.json")).unwrap()).unwrap();
    rc.as_object_mut().unwrap().remove("description");
    let solve = rc["schedule"].take();
    rc["schedule"] = json!({"subcycle": solve, "group": ["cell"], "limits": [{"max": 1.0}]});
    m["solver"]["time_span"]["end"] = json!(2);
    // Sound in the first step, and in cells 1 and 3 in the second.
    let w = json!({"op": "ifelse", "args": [{"op": ">", "args": ["t", 0.5]}, ix("w"), 1.0]});
    let table = json!({"op": "const", "args": [], "value": [1.0, 1.0, 1.0]});
    for (name, factor, w) in [
        ("nan", json!({"op": "sqrt", "args": [w]}), [1.0, -1.0, 1.0]),
        (
            "table",
            json!({"op": "index", "args": [table, w]}),
            [1.0, 9.0, 1.0],
        ),
    ] {
        let mut m = m.clone();
        let salt = &mut m["models"]["Salt"];
        salt["equations"]
            .as_array_mut()
            .unwrap()
            .push(json!({"lhs": "Kt", "rhs": {
            "op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "cell"}},
            "expr": {"op": "*", "args": [ix("K"), factor,
                {"op": "+", "args": [1.0, {"op": "*", "args": [0.001, "t"]}]}]}}}));
        for rounds in [NodeRounds::Off, NodeRounds::Direct] {
            let run = |w: [f64; 3], on: bool| {
                let mut m = m.clone();
                m["models"]["Salt"]["variables"]["w"] =
                    json!({"type": "parameter", "shape": ["cell"], "default": w});
                let data = DataOptions::default();
                try_case(
                    &format!("fault_{name}"),
                    &m,
                    &rc,
                    &data,
                    "salt",
                    Some(on),
                    rounds,
                )
            };
            assert_eq!(
                run([1.0; 3], true).unwrap().0["invariant"],
                json!(["Salt.Kt"])
            );
            // The document named before the code is the one that holds the
            // observed: the invariant one with the pass, the solve's without.
            let fault = |on: bool| {
                let Err(e) = run(w, on) else {
                    panic!("{name}: the run ended without a fault")
                };
                e.find("E_TREEWALK")
                    .map_or(e.clone(), |at| e[at..].to_string())
            };
            let with = fault(true);
            let code = ["SolveFailure", "E_TREEWALK_CONSTARRAY_OOB"][usize::from(name == "table")];
            assert!(with.contains(code), "{name} {rounds:?}: {with}");
            assert_eq!(with, fault(false), "{name} {rounds:?}");
        }
    }
}

/// The bounds evaluated during frozen replay read the perturbed held state.
#[test]
fn frozen_replay_recomputes_invariant_bound() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_state_bound");
    let models = fixture.join("model.esm");
    let mut m: Value = serde_json::from_slice(&std::fs::read(models).unwrap()).unwrap();
    // Preserve part of the perturbation in x through the Euler step.
    let equations = m["models"]["Box"]["equations"].as_array_mut().unwrap();
    let decay = equations
        .iter_mut()
        .find(|eq| eq["lhs"]["op"] == "D" && eq["lhs"]["args"][0] == "x")
        .unwrap();
    decay["rhs"] = json!({"op": "*", "args": [-0.5, "x"]});
    let mut cfg: Value =
        serde_json::from_slice(&std::fs::read(fixture.join("state_bound.run.json")).unwrap())
            .unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("invariant_bound_replay");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), serde_json::to_vec(&m).unwrap()).unwrap();
    cfg["passes"] = json!({"solve_invariants": true});
    let config = dir.join("case.run.json");
    std::fs::write(&config, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let out = dir.join("plan");
    plan(&config, &Options::default(), &AstDiffBands)
        .and_then(|p| p.write(&out))
        .unwrap();
    let lp = load_plan_with::<f64>(&out, &DataOptions::default()).unwrap();
    let spec = RunSpec::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    let p = &spec.problem.p;
    let mut u = spec.u0();
    let forward = spec.forward_with_history(&u, p).unwrap();
    let z = spec.problem.algebraic["box"].dofs[0];
    assert_eq!(forward.final_state()[z], 0.375);
    // This fixture has only x and the two unknowns z.
    let x = (0..u.len())
        .find(|i| !spec.problem.algebraic["box"].dofs.contains(i))
        .unwrap();
    u[x] = 2.0;
    let replay = spec.replay_frozen(&u, p, &forward.tape).unwrap();
    assert_eq!(replay.final_state()[z], 0.5);
}

/// A recovery that scales `cap` fires: `Box.s` reads it and is not
/// invariant, `Box.q` is; the bits and the recoveries are the plan's
/// without the pass.
#[test]
fn a_scale_param_recovery_with_invariant_observeds() {
    let runs = both(
        "scale_param",
        &model(),
        &config(json!({
            "ptc": {"dt0": 1e-6}, "converged": {"residual": 1e-13}, "maxiter": 2,
            "recover": [
                {"scale_param": "Box.cap", "by": 1.5, "max": 1},
                {"method": {"newton": {}, "linesearch": "backtracking", "maxiter": 50}}
            ]
        })),
    );
    assert_eq!(runs[0].0["invariant"], json!(["Box.q"]));
    let rec = recover_of(&runs[0].1);
    assert!(
        rec.iter().any(|r| r.iter().any(|a| a == "method")),
        "{rec:?}"
    );
    assert_eq!(rec, recover_of(&runs[1].1));
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
}

/// The per-document `xla` compiler: the plan with invariant observeds gives
/// the bits of the plan without them (under `XLA_FLAGS=
/// --xla_cpu_max_isa=AVX`; otherwise within 1e-11, as XLA:CPU contracts
/// into fused multiply-adds). The whole-step lowering (`xla_step`) does not
/// lower solve nodes, with or without the pass.
#[cfg(feature = "xla")]
#[test]
fn xla_compiler_reads_invariant_observeds() {
    let data = DataOptions {
        compiler: Some(earthsci_ast::Compiler::Xla),
        ..Default::default()
    };
    // Scalars (a leaf with a cell program runs over lanes, which take the
    // native compiler only), `x` in a component of its own.
    let op = |o: &str, a: Vec<Value>| json!({"op": o, "args": a});
    let m = json!({
        "esm": "2.1.0",
        "metadata": {"name": "solve_invariants_xla"},
        "models": {
            "Src": {
                "variables": {"x": {"type": "unknown", "default": 0.5}},
                "equations": [{"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": op("*", vec![json!(-0.5), json!("x")])}]
            },
            "Box": {
                "variables": {
                    "z": {"type": "unknown", "default": 0.5},
                    "c": {"type": "parameter", "default": 1.25},
                    "cap": {"type": "parameter", "default": 1.0},
                    "b": {"type": "parameter", "default": 2.0},
                    "q": {"type": "unknown"},
                    "s": {"type": "unknown"}
                },
                "equations": [
                    {"lhs": "q", "rhs": op("*", vec![op("exp", vec![json!("Src.x")]), json!("c")])},
                    {"lhs": "s", "rhs": op("*", vec![json!("cap"), op("+", vec![json!(1.0), json!("Src.x")])])},
                    {"lhs": op("-", vec![
                        op("+", vec![op("*", vec![json!("q"), json!("z")]), op("^", vec![json!("z"), json!(3)])]),
                        op("*", vec![json!("s"), json!("b")])]),
                     "rhs": 0.0}
                ]
            }
        },
        "solver": {"time_span": {"start": 0, "end": 1}}
    });
    let mut cfg = config(json!({"newton": {}, "converged": {"residual": 1e-13}, "maxiter": 50}));
    cfg["operators"]["dx"] = json!({"select": {"components": "Src"}});
    cfg["schedule"]["sequence"][0]["leaf"] = json!("dx");
    let runs = both_with("xla", &m, &cfg, &data);
    assert_eq!(runs[0].0["invariant"], json!(["Box.q", "Box.s"]));
    assert_eq!(runs[0].2, 4);
    assert!(!runs[0].1.outputs.is_empty());
    let strict = std::env::var("XLA_FLAGS").is_ok_and(|f| {
        f.split_whitespace()
            .any(|a| a == "--xla_cpu_max_isa=AVX" || a.starts_with("--xla_cpu_max_isa=SSE"))
    });
    let (r, a) = (&runs[1].1.outputs, &runs[0].1.outputs);
    assert_eq!(r.len(), a.len());
    for ((tr, xr), (ta, xa)) in r.iter().zip(a) {
        assert_eq!(tr.to_bits(), ta.to_bits());
        for (x, y) in xr.iter().zip(xa) {
            if strict {
                assert_eq!(x.to_bits(), y.to_bits(), "{x} {y}");
            } else {
                assert!(
                    (x - y).abs() <= 1e-11 * x.abs().max(y.abs()).max(1.0),
                    "{x} {y}"
                );
            }
        }
    }
}

/// D280: with the pass of kept observeds off, an observed of parameters is
/// invariant, and one the residual reads as a join key or as a subscript
/// under a join keeps its definition there. `V.flux` reads `V.cap`, which a
/// recovery scales, so it is not itself invariant.
#[test]
fn build_time_reads_are_not_invariant() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/kept_observeds/build_time.esm");
    let mut m: Value = serde_json::from_slice(&std::fs::read(fx).unwrap()).unwrap();
    let at = |x: &str, i: &str| json!({"op": "index", "args": [x, i]});
    let op = |o: &str, a: Vec<Value>| json!({"op": o, "args": a});
    let v = &mut m["models"]["V"];
    v["variables"]["cap"] = json!({"type": "parameter", "default": 1.0});
    let source = v["equations"][0]["rhs"]["expr"].take();
    v["equations"][0]["rhs"]["expr"] = op("*", vec![json!("cap"), source]);
    let balance = op(
        "-",
        vec![
            op(
                "+",
                vec![
                    op("*", vec![at("Grid.rate", "j"), at("v", "j")]),
                    op("^", vec![at("v", "j"), json!(3)]),
                ],
            ),
            at("flux", "j"),
        ],
    );
    v["equations"][2] = json!({
        "lhs": {"op": "faq", "args": [], "output_idx": ["j"], "ranges": {"j": {"from": "tgt"}}, "expr": balance},
        "rhs": 0.0
    });
    let config = json!({
        "esm_integrator": "0.1.0",
        "passes": {"kept_observeds": false},
        "operators": {"du": {"select": {"components": "U"}}, "eq": {"select": {"variables": ["V.v"]}}},
        "step": {"dt": 0.25},
        "schedule": {"sequence": [
            {"leaf": "du", "alg": "ForwardEuler", "dt": "step", "control": {"dt_scope": "global"}},
            {"solve": "eq", "unknowns": ["V.v"], "method": {
                "newton": {}, "converged": {"residual": 1e-12}, "maxiter": 50,
                "recover": [{"scale_param": "V.cap", "by": 0.5, "max": 1}]}}
        ]}
    });
    let runs = both("build_time", &m, &config);
    assert_eq!(
        runs[0].0["invariant"],
        json!(["Grid.factor", "Grid.rate", "Grid.raw"])
    );
    assert!(runs[1].0.get("invariant").is_none());
    assert_eq!(runs[0].1.outputs, runs[1].1.outputs);
    assert!(runs[0].1.outputs.len() > 1);
}
