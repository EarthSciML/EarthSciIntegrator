//! `block_lu` on `cell_block` storage (D179; spec/operator-interface.md §4,
//! §8.3): a leaf whose states have mixed shapes factors one dense block per
//! cell of its operators' cell axes, as
//! julia/EarthSciIntegrator.jl/test/cell_block_runtime.jl tests it.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{ForwardRun, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures")
        .join(name)
}

/// Plans and runs `case` of fixture `name`; returns the run and the leaf's
/// cell blocks, when it has them.
fn run_case(name: &str, case: &str) -> (ForwardRun<f64>, Option<Vec<Vec<usize>>>) {
    let fx = fixture(name);
    let model = read_json(&fx.join("model.esm"));
    let config = read_json(&fx.join(format!("{case}.run.json")));
    let (run, blocks, _) = run_config(&format!("{name}/{case}"), &model, &config);
    (run, blocks)
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn write_inputs(case: &str, model: &Value, config: &Value) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("cell_block_runtime")
        .join(case);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.esm"), model.to_string()).unwrap();
    let input = dir.join("case.run.json");
    std::fs::write(&input, config.to_string()).unwrap();
    input
}

fn run_config(
    case: &str,
    model: &Value,
    config: &Value,
) -> (ForwardRun<f64>, Option<Vec<Vec<usize>>>, Value) {
    let input = write_inputs(case, model, config);
    let planned = plan(&input, &Options::default(), &AstDiffBands)
        .unwrap_or_else(|e| panic!("{case}: plan: {e}"));
    let out = input.with_file_name("plan");
    planned.write(&out).unwrap();
    let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{case}: load: {e}"));
    let schedule = &lp.run_config.schedule;
    let first_leaf = schedule.get("sequence").map_or(schedule, |s| &s[0]);
    let linsolve = first_leaf["linsolve"].clone();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{case}: run spec: {e}"));
    let blocks = spec.schedule.leaves[0]
        .cell_layout
        .as_ref()
        .map(|l| l.blocks().to_vec());
    let run = spec
        .forward_with_history(&spec.u0(), &spec.problem.p)
        .unwrap_or_else(|e| panic!("{case}: forward: {e}"));
    earthsci_integrator::conformance::check_resume(&spec, &run)
        .unwrap_or_else(|e| panic!("{case}: resume: {e}"));
    (run, blocks, linsolve)
}

/// cell_block_leaf: `Cond.g` over lev (3) and `Cond.r` over lev × bin
/// (3 × 2), one 3 × 3 block per level (`g[l]`, `r[l, 1]`, `r[l, 2]` in
/// leaf order, 0-based leaf indices). cell_block_wide: 16 gases over lev
/// and `Cond.r`, one 18 × 18 block per level, with `linsolve` omitted
/// (18 unknowns resolve to sparse_block_lu). Against the same
/// leaf with dense_lu, to roundoff, with the same steps.
#[test]
fn cell_block_leaf() {
    let wide: Vec<Vec<usize>> = (0..3)
        .map(|l| (0..16).map(|g| 3 * g + l).chain([48 + l, 51 + l]).collect())
        .collect();
    for (fixture, case, dense, want) in [
        (
            "cell_block_leaf",
            "linearized",
            "linearized_dense",
            vec![vec![0, 3, 6], vec![1, 4, 7], vec![2, 5, 8]],
        ),
        (
            "cell_block_leaf",
            "rodas4",
            "rodas4_dense",
            vec![vec![0, 3, 6], vec![1, 4, 7], vec![2, 5, 8]],
        ),
        (
            "cell_block_leaf",
            "trbdf2_nopivot",
            "trbdf2_dense",
            vec![vec![0, 3, 6], vec![1, 4, 7], vec![2, 5, 8]],
        ),
        ("cell_block_wide", "rodas4", "rodas4_dense", wide),
    ] {
        let (run, blocks) = run_case(fixture, case);
        assert_eq!(blocks, Some(want), "{fixture}/{case}");
        let (reference, none) = run_case(fixture, dense);
        assert_eq!(none, None, "{dense}");
        assert_eq!(
            run.tape.records.len(),
            reference.tape.records.len(),
            "{case}"
        );
        let (u, ur) = (
            &run.outputs.last().unwrap().1,
            &reference.outputs.last().unwrap().1,
        );
        assert_ne!(u, &run.outputs[0].1, "{case}");
        for (a, b) in u.iter().zip(ur) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                "{case}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn land_cell_blocks_use_horizontal_axes_with_atmospheric_vertical_axis() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/runtime/land_cell_block");
    let model = read_json(&fx.join("model.esm"));
    let config = read_json(&fx.join("case.run.json"));
    let (run, blocks, chosen) = run_config("land-cell-block", &model, &config);
    assert_eq!(chosen, json!({"block_lu": {"pivot": true, "refine": 0}}));
    let expected: Vec<_> = (0..6).map(|cell| vec![cell, cell + 6]).collect();
    assert_eq!(blocks, Some(expected));
    // The two soil layers start equal and halve at each backward Euler step.
    assert!(run.final_state()[..12]
        .iter()
        .all(|s| (s - 0.25).abs() < 1e-12));
}

#[test]
fn wide_explicit_land_operator_and_horizontal_coupling() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/runtime/land_cell_block");
    let mut model = read_json(&fx.join("model.esm"));
    let mut config = read_json(&fx.join("case.run.json"));
    let layers = 2048;
    model["index_sets"]["soil"]["size"] = json!(layers);
    config["schedule"]["sequence"][0]["alg"] = json!("ForwardEuler");

    let input = write_inputs("wide-explicit-land", &model, &config);
    let plan_land = |input: &Path| {
        plan(input, &Options::default(), &AstDiffBands)
            .unwrap()
            .structures["land"]
            .clone()
    };
    let structure = plan_land(&input);
    assert_eq!(structure.class, "cell_block");
    let block = structure.block.unwrap().json;
    let pattern = block["pattern"].as_array().unwrap();
    assert_eq!(pattern.len(), 2 * layers - 1);
    assert_eq!(block["lu_pattern"], block["pattern"]);
    assert_eq!(block["ordering"], json!((1..=layers).collect::<Vec<_>>()));

    model["models"]["M"]["equations"][0]["rhs"]["expr"] = json!({
        "op": "index",
        "args": ["s", {"op": "min", "args": [{"op": "+", "args": ["i", 1]}, 3]}, "j", "k"]
    });
    let input = write_inputs("wide-explicit-horizontal", &model, &config);
    let structure = plan_land(&input);
    assert_eq!(structure.class, "general");
    assert!(structure.block.is_none());
}

#[test]
fn sparse_leaf_uses_scalar_unknowns_for_auto_selection() {
    let fx = fixture("cell_block_leaf");
    let mut model = read_json(&fx.join("model.esm"));
    let config = read_json(&fx.join("rodas4.run.json"));

    for (bins, linsolve) in [
        (15, json!({"block_lu": {"pivot": true, "refine": 0}})),
        (16, json!({"sparse_block_lu": {"refine": 0}})),
    ] {
        model["index_sets"]["bin"]["size"] = json!(bins);
        model["models"]["Cond"]["variables"]["k"]["default"] = json!(vec![5.0; bins]);
        model["models"]["Cond"]["variables"]["K"]["default"] = json!(vec![1.0; bins]);
        let (run, blocks, chosen) = run_config(&format!("bins-{bins}"), &model, &config);
        assert_eq!(chosen, linsolve);
        assert_eq!(blocks.unwrap()[0].len(), bins + 1);
        if bins == 16 {
            let mut dense = config.clone();
            dense["schedule"]["linsolve"] = json!("dense_lu");
            let (reference, _, _) = run_config("bins-dense", &model, &dense);
            assert_close(&run, &reference);
        }
    }
}

#[test]
fn frozen_only_states_participate_in_cell_block_selection() {
    let fx = fixture("cell_block_leaf");
    let mut model = read_json(&fx.join("model.esm"));
    let mut config = read_json(&fx.join("rodas4.run.json"));
    model["index_sets"]["bin"]["size"] = json!(15);
    model["models"]["Cond"]["variables"]["k"]["default"] = json!(vec![5.0; 15]);
    model["models"]["Cond"]["variables"]["K"]["default"] = json!(vec![1.0; 15]);
    model["models"]["Frozen"] = json!({
        "variables": {"q": {"type": "unknown", "shape": ["lev"], "default": 0.1}},
        "equations": [{"lhs": {"op": "D", "args": ["q"], "wrt": "t"}, "rhs": "q"}]
    });
    config["operators"]["extra"] = json!({"select": {"components": "Frozen"}});
    config["schedule"]["frozen"] = json!(["extra"]);

    let (_, blocks, chosen) = run_config("frozen-shared-axis", &model, &config);
    assert_eq!(chosen, json!({"sparse_block_lu": {"refine": 0}}));
    assert_eq!(blocks.unwrap()[0].len(), 17);

    model["models"]["Frozen"]["variables"]["q"]["shape"] = json!([]);
    let input = write_inputs("frozen-missing-axis", &model, &config);
    let result = plan(&input, &Options::default(), &AstDiffBands);
    assert!(matches!(
        result,
        Err(earthsci_integrator_planner::PlanError::Refused(refusal))
            if refusal.code == "auto_strategy_unavailable"
    ));
}

#[test]
fn sparse_leaf_linearized_backward_euler() {
    let fx = fixture("cell_block_leaf");
    let model = read_json(&fx.join("model.esm"));
    let mut config = read_json(&fx.join("linearized.run.json"));
    config["schedule"]["linsolve"] = json!({"sparse_block_lu": {"refine": 0}});
    let (run, _, _) = run_config("linearized-sparse", &model, &config);
    config["schedule"]["linsolve"] = json!("dense_lu");
    let (reference, _, _) = run_config("linearized-sparse-reference", &model, &config);
    assert_close(&run, &reference);
}

#[test]
fn sparse_leaf_with_cell_scoped_steps() {
    let fx = fixture("pointwise_chemistry");
    let model = read_json(&fx.join("model.esm"));
    let mut config = read_json(&fx.join("named.run.json"));
    config["step"] = json!({"dt": 600});
    // This fixture resolves to cell scope, with one Rosenbrock solve per cell.
    let (reference, _, _) = run_config("uniform-block", &model, &config);
    config["schedule"]["linsolve"] = json!("sparse_block_lu");
    let (run, _, chosen) = run_config("uniform-sparse", &model, &config);
    assert_eq!(chosen, json!({"sparse_block_lu": {"refine": 0}}));
    assert_close(&run, &reference);
}

/// D246: `static_block_lu` on the same cell-scoped leaf: every unit of
/// cells factors its blocks over the leaf's one pattern.
#[test]
fn static_leaf_with_cell_scoped_steps() {
    let fx = fixture("pointwise_chemistry");
    let model = read_json(&fx.join("model.esm"));
    let mut config = read_json(&fx.join("named.run.json"));
    config["step"] = json!({"dt": 600});
    let (reference, _, _) = run_config("uniform-block-reference", &model, &config);
    config["schedule"]["linsolve"] = json!("static_block_lu");
    let (run, _, chosen) = run_config("uniform-static", &model, &config);
    assert_eq!(chosen, json!({"static_block_lu": {}}));
    assert_close(&run, &reference);
}

/// D224: `vert`'s one term, `-c * divz(M = Mz)`, is column by its argument
/// band (the reference reads `Mz` at the faces above and below each level)
/// and pointwise by its state bands. Its coupling is pointwise, so the plan
/// gives it `structure.block` while its locality stays column, and
/// `block_lu` factors it per cell, to roundoff of `dense_lu`.
#[test]
fn parameter_stencil_keeps_a_block() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/runtime/parameter_stencil_block");
    let model = read_json(&fx.join("model.esm"));
    let config = read_json(&fx.join("block.run.json"));
    let input = write_inputs("parameter-stencil-plan", &model, &config);
    let planned = plan(&input, &Options::default(), &AstDiffBands).unwrap();
    let vert = &planned.structures["vert"];
    assert_eq!(vert.class, "block_diagonal");
    assert!(
        vert.block.is_some(),
        "a column operator with pointwise coupling has a block"
    );
    assert!(vert.column.is_some(), "its locality is still column");

    let out = input.with_file_name("plan");
    planned.write(&out).unwrap();
    let lp = load_plan::<f64>(&out).unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    assert!(matches!(
        spec.schedule.leaves[0].structure,
        earthsci_integrator::operator::Structure::BlockDiagonal { ncells: 60, n: 1 }
    ));

    let (run, _, chosen) = run_config("parameter-stencil-block", &model, &config);
    assert!(
        chosen == json!("block_lu") || chosen.get("block_lu").is_some(),
        "{chosen}"
    );
    let dense = read_json(&fx.join("dense.run.json"));
    let (reference, _, _) = run_config("parameter-stencil-dense", &model, &dense);
    assert_close(&run, &reference);
}

#[test]
fn grouped_parameter_stencil_keeps_a_block() {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/runtime/parameter_stencil_block");
    let model = read_json(&fx.join("model.esm"));
    let mut config = read_json(&fx.join("block.run.json"));
    config["time"]["end"] = json!(300);

    // Each group's vert leaf holds one level, a proper subset of Col.c.
    let mut leaf = config["schedule"]["sequence"][0].take();
    leaf["dt"] = json!("step");
    leaf["control"]["dt_scope"] = json!("global");
    leaf["linsolve"] = json!("dense_lu");
    config["schedule"]["sequence"][0] = json!({
        "subcycle": leaf,
        "group": ["lev"],
        "tolerance": {"reltol": 1e-3}
    });
    let (reference, _, _) = run_config("parameter-stencil-grouped-dense", &model, &config);
    for solver in ["block_lu", "sparse_block_lu"] {
        config["schedule"]["sequence"][0]["subcycle"]["linsolve"] = json!(solver);
        let (run, _, _) = run_config(
            &format!("parameter-stencil-grouped-{solver}"),
            &model,
            &config,
        );
        assert_close(&run, &reference);
    }
}

/// `static_block_lu` on `cell_block` storage: every cell's block holds the
/// same elements, so the blocks are factored over one pattern in the order the
/// plan records for the block's elements (spec/methods.md §4.2), to roundoff
/// of `dense_lu`.
#[test]
fn static_leaf_over_cell_blocks() {
    for (name, case, dense) in [
        ("cell_block_leaf", "rodas4", "rodas4_dense"),
        ("cell_block_leaf", "trbdf2_nopivot", "trbdf2_dense"),
        ("cell_block_wide", "rodas4", "rodas4_dense"),
    ] {
        let fx = fixture(name);
        let model = read_json(&fx.join("model.esm"));
        let mut config = read_json(&fx.join(format!("{case}.run.json")));
        config["schedule"]["linsolve"] = json!("static_block_lu");
        let (run, _, chosen) = run_config(&format!("{name}/{case}-static"), &model, &config);
        assert_eq!(chosen, json!({"static_block_lu": {}}));
        let (reference, _) = run_case(name, dense);
        assert_eq!(run.tape.records.len(), reference.tape.records.len());
        assert_close(&run, &reference);
    }
}

/// A state that holds the cell axis after another one has its cells apart, so
/// the blocks share no pattern with the cell innermost: refused, with the
/// reason, and never factored in a guessed order.
#[test]
fn static_leaf_refuses_cells_that_are_not_innermost() {
    let fx = fixture("cell_block_leaf");
    let text = std::fs::read_to_string(fx.join("model.esm")).unwrap();
    let mut model: Value = serde_json::from_str(&text).unwrap();
    model["models"]["Cond"]["variables"]["r"]["shape"] = json!(["bin", "lev"]);
    fn swap(v: &mut Value) {
        match v {
            Value::Array(a) if *a == [json!("r"), json!("l"), json!("b")] => a.swap(1, 2),
            Value::Array(a) if *a == [json!("l"), json!("b")] => a.swap(0, 1),
            Value::Array(a) => a.iter_mut().for_each(swap),
            Value::Object(o) => o.values_mut().for_each(swap),
            _ => {}
        }
    }
    swap(&mut model["models"]["Cond"]["equations"]);
    let mut config = read_json(&fx.join("rodas4.run.json"));
    config["schedule"]["linsolve"] = json!("static_block_lu");
    let input = write_inputs("static-cells-outer", &model, &config);
    let planned = plan(&input, &Options::default(), &AstDiffBands).unwrap();
    let out = input.with_file_name("plan");
    planned.write(&out).unwrap();
    let lp = load_plan::<f64>(&out).unwrap();
    let Err(e) = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None) else {
        panic!("static_block_lu took blocks whose cells are not innermost");
    };
    let e = e.to_string();
    assert!(e.contains("cell axes as its first axes"), "{e}");
}

fn assert_close(run: &ForwardRun<f64>, reference: &ForwardRun<f64>) {
    let solution = run.final_state();
    assert_eq!(solution.len(), reference.final_state().len());
    assert_ne!(solution, run.outputs[0].1);
    for (&actual, &expected) in solution.iter().zip(reference.final_state()) {
        assert!((actual - expected).abs() <= 1e-12 * expected.abs().max(1.0));
    }
}
